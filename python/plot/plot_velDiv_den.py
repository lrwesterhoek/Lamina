"""Velocity divergence vs density contrast analysis across snapshots. The numbers (the slopes, the Pearson
coefficient, the residual spread, linear theory's slope, the scatter sample and the middle planes) come from
'lamina veldiv'; this script draws its table. lamina finds and reads the grids, so the script is
method- (DTFE / PS-DTFE), simulation- and snapshot-agnostic. Snapshots without fields on disk are skipped."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import tempfile
from pathlib import Path

import numpy as np
from dtfelib import lamina
from dtfelib.cli import make_parser, snapdir_path, add_ps_gradient_arg
from dtfelib.cli import snapshot_series, run_series, report_series
from dtfelib import config
from dtfelib import figures as style

style.apply()

OUTPUT_DIR = config.figures_path('veldiv')

LINEAR_REGIME_RANGE = (-0.5, 1.0)

SAMPLE_SIZE = 100000
THRESHOLD = 1e-3

SLICE_PLANES_TO_PLOT = [0, 1, 2]

SLICE_PLANES = config.SLICE_PLANES


def veldiv_table(snapdir, redshift, args, work):
    """'lamina veldiv' for the snapshot folder's grids (--estimator/--prefix/--raw as given), with this script's
    settings (smoothing, threshold, linear regime, linear theory at 'redshift' in the snapshot header's cosmology
    (Planck 2015 for what the header lacks), the scatter sample of SAMPLE_SIZE drawn with the seed CORRELATION_SEED):
    its table, the planes and the sample in the grids' own precision."""
    out = Path(work) / "veldiv.h5"
    lamina.run("veldiv", snapdir, "-o", out, "--estimator", args.method,
               *(["--prefix", args.prefix.rstrip(".")] if args.prefix else []),
               *(["--raw"] if args.raw else []), "--ps-gradient", args.ps_gradient,
               "--smooth", repr(float(args.smooth)), "--threshold", repr(float(THRESHOLD)),
               "--linear-lo", repr(float(LINEAR_REGIME_RANGE[0])), "--linear-hi", repr(float(LINEAR_REGIME_RANGE[1])),
               "--redshift", repr(float(redshift)), "--sample", str(int(SAMPLE_SIZE)),
               "--seed", str(int(config.CORRELATION_SEED)), say=None)
    t = lamina.read_table(out)
    dtype = np.float32 if t["@grid_bytes"] == 4 else np.float64
    for k, v in t.items():
        if not k.startswith("@"):
            t[k] = np.asarray(v, dtype=dtype)      # (exact: the table holds the grids' values)
    return t, dtype


def plot_slices(t, d, box_size, redshift, plane_dir):
    """The middle slice of the density contrast, the divergence and what the linear fit leaves of it, each file a map; the
    last two share one colour range."""
    plane = SLICE_PLANES[d]['name']
    delta, divergence, residual = (t[f'{k}_slice{d}'].T for k in ('delta', 'divergence', 'residual'))
    style.slice_map(delta, box_size, d, 'delta', plane_dir / f"density_contrast_{plane}_z{redshift:.2f}.png",
                    norm=style.norm_signed_linear(data=delta), redshift=redshift)
    norm = style.norm_signed_linear(data=divergence)
    style.slice_map(divergence, box_size, d, 'divergence', plane_dir / f"velocity_divergence_{plane}_z{redshift:.2f}.png",
                    norm=norm, redshift=redshift)
    style.slice_map(residual, box_size, d, 'divergence', plane_dir / f"residual_field_{plane}_z{redshift:.2f}.png",
                    norm=norm, redshift=redshift, name="velocity divergence, linear fit taken off", label="∇·v − slope × δ [km/s/Mpc]")


def create_linear_fit_plot(delta_sample, velDiv_sample, slope_reg, slope_theory, delta_range, redshift, output_path):
    fig, ax = style.line_figure()
    ax.scatter(delta_sample, velDiv_sample, s=1, color='0.75', linewidths=0, rasterized=True)
    x = np.array(delta_range)
    ax.plot(x, slope_reg * x, lw=1.8, label=f"linear fit, slope {slope_reg:.1f}")
    ax.plot(x, slope_theory * x, "--", lw=1.8, label=f"linear theory, slope {slope_theory:.1f}")
    top = max(abs(slope_reg), abs(slope_theory)) * max(abs(x)) * 1.5
    ax.set(xlabel=style.MAP_LABELS['delta'], ylabel=style.MAP_LABELS['divergence'], xlim=delta_range, ylim=(-top, top))
    style.legend(ax)
    style.title(ax, "velocity divergence against density", style.at_redshift(redshift))
    style.save_figure(fig, output_path / f"linear_fit_z{redshift:.2f}.png")


def process_snapshot(snapshot, redshift, args):
    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")

    snapdir = snapdir_path(args.sim, snapshot, args.data_root)   # flat or per-family layout

    print("Loading fields, computing the regression slopes and linear theory (lamina veldiv)")
    try:
        with tempfile.TemporaryDirectory(prefix="veldiv_") as work:
            t, dtype = veldiv_table(snapdir, redshift, args, work)
    except RuntimeError as e:                 # lamina's own message: no folder, no density or divergence grid...
        print(f"skipping snapshot {snapshot} (no {args.method} fields): {e}")
        return None

    output_path = Path(OUTPUT_DIR) / f'snapshot_{snapshot}_z{redshift:.2f}'
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        box_size, method = float(t['@box_mpc']), str(t['@method'])
        if method == 'ps':
            print(f"  PS divergence: {t['@divergence_source']}")
        a_scale = t['@a']
        H_z = t['@H_z']
        f_growth = t['@f_growth']
        slope_theory = t['@slope_theory']
        # the slopes in the grids' precision, as numpy's sums gave them
        full_slope_reg = dtype(t['@slope_full'])
        slope_reg = dtype(t['@slope'])
        pearson_r = t['@pearson_r']
        residual_rms = t['@residual_rms']

        print(f"  Theoretical slope: {slope_theory:.2f} km/s/Mpc")
        print(f"  Measured slope: {slope_reg:.2f} km/s/Mpc")
        print(f"  Difference: {(slope_reg - slope_theory) / slope_theory * 100:.1f}%")
        print(f"  Linear-regime Pearson r: {pearson_r:.4f}, "
              f"residual RMS: {residual_rms:.1f} km/s/Mpc")

        delta_sample, velDiv_sample = t['sample_delta'], t['sample_divergence']

        print("Creating plots for all planes")
        for slice_dim in SLICE_PLANES_TO_PLOT:
            plane_name = SLICE_PLANES[slice_dim]['name']
            print(f"  Creating {plane_name} visualizations...")
            plot_slices(t, slice_dim, box_size, redshift, output_path / plane_name)

        create_linear_fit_plot(delta_sample, velDiv_sample, slope_reg, slope_theory,
                             LINEAR_REGIME_RANGE, redshift, output_path)

        summary_file = output_path / f'analysis_summary_z{redshift:.2f}.txt'
        with open(summary_file, 'w') as f:
            f.write("Velocity Divergence-Density Analysis Summary\n")
            f.write(f"Snapshot: {snapshot}, Redshift: {redshift:.2f}\n")
            # what the numbers were made from: the folder is shared by every simulation and estimator
            f.write(f"Simulation: {args.sim}, estimator: {method}, grids: {str(t['@prefix']).rstrip('.')}*"
                    f"{', raw' if args.raw else ''}\n")
            if method == 'ps':                      # (a standard-DTFE summary is unchanged: its grid is the mean field)
                f.write(f"Divergence: {t['@divergence_source']}\n")
            f.write(f"{'='*50}\n\n")
            f.write("Cosmological Parameters:\n")
            f.write(f"  Scale factor a = {a_scale:.4f}\n")
            f.write(f"  H(z) = {H_z:.2f} km/s/Mpc\n")
            f.write(f"  f(z) = {f_growth:.3f}\n")
            f.write(f"  Theoretical slope = {slope_theory:.2f} km/s/Mpc\n\n")
            f.write("Regression Results:\n")
            f.write(f"  Full-range slope = {full_slope_reg:.2f} km/s/Mpc\n")
            f.write(f"  Linear regime slope = {slope_reg:.2f} km/s/Mpc\n")
            f.write(f"  Difference from theory = {(slope_reg - slope_theory) / slope_theory * 100:.1f}%\n")
            f.write(f"  Linear-regime Pearson r = {pearson_r:.4f}\n")
            f.write(f"  Residual RMS (linear regime) = {residual_rms:.2f} km/s/Mpc\n\n")
            f.write("Field Statistics (from YZ plane slice):\n")
            f.write(f"  Delta range: [{t['@delta_slice0_min']:.3f}, {t['@delta_slice0_max']:.3f}]\n")
            f.write(f"  VelDiv range: [{t['@divergence_slice0_min']:.1f}, {t['@divergence_slice0_max']:.1f}] km/s/Mpc\n")
            f.write(f"  Residual range: [{t['@residual_slice0_min']:.1f}, {t['@residual_slice0_max']:.1f}] km/s/Mpc\n")
        
        print(f"Completed snapshot {snapshot}")
        # this snapshot's numbers for the evolution summary, at the precision its summary file carries (the
        # same figures and table as a summary rebuilt from those files)
        return {"redshift": redshift, "theory": float(f"{slope_theory:.2f}"), "measured": float(f"{slope_reg:.2f}"),
                "diff": float(f"{(slope_reg - slope_theory) / slope_theory * 100:.1f}"),
                "pearson_r": float(f"{pearson_r:.4f}"), "rms": float(f"{residual_rms:.2f}")}

    except Exception as e:
        print(f"Error processing snapshot {snapshot}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def create_evolution_summary(results):
    """The redshift evolution from THIS run's snapshots (process_snapshot's numbers), not from the
    snapshot_*/analysis_summary_z*.txt files of a folder shared by all simulations and estimators, where a snapshot
    this run skipped (no grids) or another simulation's older run would fill in points of another box."""
    print("\nCreating evolution summary")

    redshifts = [r["redshift"] for r in results]
    theoretical_slopes = [r["theory"] for r in results]
    measured_slopes = [r["measured"] for r in results]
    differences = [r["diff"] for r in results]
    pearson_rs = [r["pearson_r"] for r in results]
    residual_rmss = [r["rms"] for r in results]

    output_path = Path(OUTPUT_DIR)

    if len(redshifts) > 0:
        sorted_idx = np.argsort(redshifts)
        redshifts = np.array(redshifts)[sorted_idx]
        theoretical_slopes = np.array(theoretical_slopes)[sorted_idx]
        measured_slopes = np.array(measured_slopes)[sorted_idx]
        differences = np.array(differences)[sorted_idx]
        pearson_rs = np.array(pearson_rs)[sorted_idx]
        residual_rmss = np.array(residual_rmss)[sorted_idx]

        fig, ax = style.line_figure()
        style.line(ax, 1 + redshifts, measured_slopes, label='measured')
        style.line(ax, 1 + redshifts, theoretical_slopes, label='linear theory', ls="--", marker=None)
        style.redshift_axis(ax, redshifts)
        ax.set_ylabel('slope of ∇·v against δ [km/s/Mpc]')
        style.legend(ax)
        style.title(ax, "velocity divergence against density")
        style.save_figure(fig, output_path / 'slope_evolution.png')

        fig, ax = style.line_figure()
        style.line(ax, 1 + redshifts, differences / 100)
        style.level(ax, 0)
        style.redshift_axis(ax, redshifts)
        style.percent(ax.yaxis)
        ax.set_ylabel('slope, difference from linear theory')
        style.title(ax, "velocity divergence against density")
        style.save_figure(fig, output_path / 'slope_deviation_evolution.png')

        evolution_data_file = output_path / 'evolution_data.txt'
        with open(evolution_data_file, 'w') as f:
            f.write("Redshift Evolution of Velocity Divergence-Density Relationship\n")
            f.write("=" * 72 + "\n")
            f.write(f"{'Redshift':>8} {'Theory':>10} {'Measured':>10} {'Diff(%)':>8} "
                    f"{'Pearson r':>10} {'RMS':>9}\n")
            f.write("-" * 60 + "\n")
            for z, th, meas, diff, r, rms in zip(redshifts, theoretical_slopes,
                                                 measured_slopes, differences,
                                                 pearson_rs, residual_rmss):
                f.write(f"{z:8.2f} {th:10.2f} {meas:10.2f} {diff:8.1f} "
                        f"{r:10.4f} {rms:9.2f}\n")

        print("Evolution summary created")
    else:
        print("  Warning: No valid summary data found")

def main():
    parser = make_parser("Velocity divergence vs density contrast analysis across snapshots.")
    # this script iterates ALL snapshots by default; --snap restricts to one.
    # --smooth defaults to the configured raw-maps sigma (behavior-preserving).
    parser.set_defaults(snap=None, smooth=config.RAW_MAPS_SIGMA)
    add_ps_gradient_arg(parser)
    args = parser.parse_args()

    snapshot_items = snapshot_series(args)
    if args.snap is not None and snapshot_items[0][0] not in config.SNAPSHOT_TO_REDSHIFT:
        parser.error(f"snapshot {snapshot_items[0][0]} not in config.SNAPSHOT_TO_REDSHIFT")

    print("Starting velocity divergence-density analysis")
    print(f"Processing {len(snapshot_items)} snapshots")

    outcomes, failed_snapshots = run_series(snapshot_items,
                                            lambda snapshot, redshift: process_snapshot(snapshot, redshift, args),
                                            catch=True)
    results = [r for r in outcomes if r is not None]   # a skipped snapshot (no grids) or a failed one is not processed
    processed_count = len(results)

    if processed_count > 1:
        try:
            create_evolution_summary(results)
        except Exception as e:
            print(f"Failed to create evolution summary: {str(e)}")

    report_series(processed_count, len(snapshot_items), failed_snapshots, listed=True)

    print(f"\nOutput saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
