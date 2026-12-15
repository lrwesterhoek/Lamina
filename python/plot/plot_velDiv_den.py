"""Velocity divergence vs density contrast analysis across snapshots. The numbers (the slopes, the Pearson
coefficient, the residual spread, linear theory's slope, the scatter sample and the middle planes) come from
'lamina veldiv'; this script draws its table. The grids are named through dtfelib.FieldSet, so the script is
method- (DTFE / PS-DTFE), simulation- and snapshot-agnostic. Snapshots without fields on disk are skipped."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from dtfelib.figures import save_figure
from dtfelib import FieldSet
from dtfelib import lamina
from dtfelib.cli import make_parser, snapdir_path, add_ps_gradient_arg, mean_field_wanted
from dtfelib.cli import snapshot_series, run_series, report_series
from dtfelib import config
from dtfelib import figures as style

style.apply()

OUTPUT_DIR = config.figures_path('veldiv')

AXIS_UNITS = config.AXIS_UNITS
VELOCITY_UNITS = config.VELOCITY_UNITS
LINEAR_REGIME_RANGE = (-0.5, 1.0)

SAMPLE_SIZE = 100000
THRESHOLD = 1e-3

SLICE_PLANES_TO_PLOT = [0, 1, 2]

SLICE_PLANES = config.SLICE_PLANES


def veldiv_table(fs, redshift, args, work):
    """'lamina veldiv' for the grids fs names, with this script's settings (smoothing, threshold, linear regime,
    linear theory at 'redshift' in the snapshot header's cosmology (Planck 2015 for what the header lacks), the scatter
    sample of SAMPLE_SIZE drawn with the seed CORRELATION_SEED): its table,
    the planes and the sample in the grids' own precision."""
    out = Path(work) / "veldiv.h5"
    lamina.run("veldiv", fs.snapdir, "-o", out, "--estimator", fs.method, "--prefix", fs.prefix.rstrip("."),
               *(["--raw"] if not fs.averaged else []), "--ps-gradient", args.ps_gradient,
               "--smooth", repr(float(args.smooth)), "--threshold", repr(float(THRESHOLD)),
               "--linear-lo", repr(float(LINEAR_REGIME_RANGE[0])), "--linear-hi", repr(float(LINEAR_REGIME_RANGE[1])),
               "--redshift", repr(float(redshift)), "--sample", str(int(SAMPLE_SIZE)),
               "--seed", str(int(config.CORRELATION_SEED)))
    t = lamina.read_table(out)
    dtype = np.float32 if t["@grid_bytes"] == 4 else np.float64
    for k, v in t.items():
        if not k.startswith("@"):
            t[k] = np.asarray(v, dtype=dtype)      # (exact: the table holds the grids' values)
    return t, dtype


def setup_symmetric_normalizations(delta_slice, velDiv_slice, residual_slice):
    delta_norm = style.norm_signed_linear(data=delta_slice)
    velDiv_norm = style.norm_signed_linear(data=velDiv_slice)
    residual_norm = colors.Normalize(vmin=velDiv_norm.vmin, vmax=velDiv_norm.vmax)
    return delta_norm, velDiv_norm, residual_norm

def create_density_plot(delta_slice, slice_dim, box_size, delta_norm, redshift, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))

    im = ax.imshow(delta_slice.T, origin='lower', cmap=style.CMAP['delta_raw'], norm=delta_norm,
                   extent=[0, box_size, 0, box_size])

    plane_info = SLICE_PLANES[slice_dim]
    title = "Density Contrast δ"
    if redshift is not None:
        title += f" (z={redshift:.2f})"
    style.set_title(ax, title, fontsize=14)
    ax.set_xlabel(f"{plane_info['axis_labels'][0]} [{AXIS_UNITS}]")
    ax.set_ylabel(f"{plane_info['axis_labels'][1]} [{AXIS_UNITS}]")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                        ticks=style.norm_ticks(delta_norm))
    cbar.set_label("δ")

    ax.set_aspect('equal')
    plt.tight_layout()

    plane_name = plane_info['name']
    filepath = output_path / f"density_contrast_{plane_name}_z{redshift:.2f}.png"
    save_figure(fig, filepath, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def create_velocity_divergence_plot(velDiv_slice, slice_dim, box_size, velDiv_norm, redshift, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))

    im = ax.imshow(velDiv_slice.T, origin='lower', cmap=style.CMAP['divergence'], norm=velDiv_norm,
                   extent=[0, box_size, 0, box_size])

    plane_info = SLICE_PLANES[slice_dim]
    title = "Velocity Divergence"
    if redshift is not None:
        title += f" (z={redshift:.2f})"
    style.set_title(ax, title, fontsize=14)
    ax.set_xlabel(f"{plane_info['axis_labels'][0]} [{AXIS_UNITS}]")
    ax.set_ylabel(f"{plane_info['axis_labels'][1]} [{AXIS_UNITS}]")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                        ticks=style.norm_ticks(velDiv_norm))
    cbar.set_label(f"{VELOCITY_UNITS}/{AXIS_UNITS}")

    ax.set_aspect('equal')
    plt.tight_layout()

    plane_name = plane_info['name']
    filepath = output_path / f"velocity_divergence_{plane_name}_z{redshift:.2f}.png"
    save_figure(fig, filepath, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def create_linear_fit_plot(delta_sample, velDiv_sample, slope_reg, slope_theory, 
                          delta_range, redshift, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    ax.scatter(delta_sample, velDiv_sample, s=1, alpha=0.5, color='lightblue')
    
    delta_min, delta_max = delta_range
    x_fit = np.linspace(delta_min, delta_max, 100)
    
    ax.plot(x_fit, slope_reg * x_fit, color="red", linewidth=2, 
            label=f"Linear Fit: {slope_reg:.2f}")
    
    ax.plot(x_fit, slope_theory * x_fit, color="green", linestyle="--", linewidth=2, 
            label=f"Theory: {slope_theory:.2f}")
    
    ax.set_xlabel("Density Contrast δ")
    ax.set_ylabel("Velocity Divergence (km/s/Mpc)")
    
    title = "Velocity Divergence vs Density Contrast δ"
    if redshift is not None:
        title += f" (z={redshift:.2f})"
    style.set_title(ax, title, fontsize=14)
    
    ax.set_xlim([delta_min, delta_max])
    
    y_range = max(abs(slope_reg * delta_max), abs(slope_theory * delta_max)) * 1.5
    ax.set_ylim([-y_range, y_range])
    
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    filepath = output_path / f"linear_fit_z{redshift:.2f}.png"
    save_figure(fig, filepath, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def create_residual_plot(residual_slice, slice_dim, box_size, residual_norm, redshift, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))

    im = ax.imshow(residual_slice.T, origin='lower', cmap=style.CMAP['divergence'], norm=residual_norm,
                   extent=[0, box_size, 0, box_size])

    plane_info = SLICE_PLANES[slice_dim]
    title = "Residual Field (∇·v - slope×δ)"
    if redshift is not None:
        title += f" (z={redshift:.2f})"
    style.set_title(ax, title, fontsize=14)
    ax.set_xlabel(f"{plane_info['axis_labels'][0]} [{AXIS_UNITS}]")
    ax.set_ylabel(f"{plane_info['axis_labels'][1]} [{AXIS_UNITS}]")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"{VELOCITY_UNITS}/{AXIS_UNITS}")

    ax.set_aspect('equal')
    plt.tight_layout()

    plane_name = plane_info['name']
    filepath = output_path / f"residual_field_{plane_name}_z{redshift:.2f}.png"
    save_figure(fig, filepath, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def _ps_divergence_source(args, fs=None):
    """Which divergence a PS-DTFE run of this script uses, for the log and the summary file. fs: the grids read; a
    face-gradient run's stored grid is the mean field itself, read with either '--ps-gradient' choice."""
    choice = "mean-field" if mean_field_wanted(args) else "stored"
    if fs is not None and fs.face_gradient:
        return (f"mean field div<v> (the binary's grid, from exact face sums: a face-gradient run; "
                f"--ps-gradient {choice})")
    if mean_field_wanted(args):
        return "mean field div<v> (FFT divergence of the velocity grid; --ps-gradient mean-field)"
    return "stored stream average <div v> (the binary's grid; --ps-gradient stored)"


def process_snapshot(snapshot, redshift, args):
    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")

    snapdir = snapdir_path(args.sim, snapshot, args.data_root)   # flat or per-family layout

    try:
        try:
            fs = FieldSet(snapdir, method=args.method, averaged=not args.raw, prefix=args.prefix)
        except ValueError:
            if args.method != 'auto':
                raise
            # both ps_output.* and output.* on disk: keep this script's historical
            # default (standard DTFE) so a plain run reproduces previous behavior
            print("  both PS and DTFE fields present; using --estimator dtfe")
            fs = FieldSet(snapdir, method='dtfe', averaged=not args.raw)
        print("Loading fields")
        # the density (rho/rho_bar for BOTH methods) and the mean-field div<v> for BOTH methods by default: standard
        # DTFE's stored grid, PS's stored one of a face-gradient run, else computed from its velocity grid;
        # '--ps-gradient stored' reads the PS grid as stored (the stream average of a run without the face gradient)
        for name, mean_field in (('density', False), ('divergence', mean_field_wanted(args))):
            if not fs.has(name, mean_field=mean_field):
                source = 'velocity' if mean_field and fs.method == 'ps' and not fs.face_gradient else name
                raise FileNotFoundError(f"{fs._field_path(source)} (field {source!r}, method {fs.method!r})")
        if fs.method == 'ps':
            print(f"  PS divergence: {_ps_divergence_source(args, fs)}")
    except FileNotFoundError as e:
        print(f"skipping snapshot {snapshot} (no {args.method} fields): {e}")
        return None

    box_size = fs.meta.box_mpc

    output_path = Path(OUTPUT_DIR) / f'snapshot_{snapshot}_z{redshift:.2f}'
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        print("Computing cosmological parameters")
        print("Computing regression slopes")
        with tempfile.TemporaryDirectory(prefix="veldiv_") as work:
            t, dtype = veldiv_table(fs, redshift, args, work)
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
            plane_dir = output_path / plane_name

            print(f"  Creating {plane_name} visualizations...")

            delta_slice = t[f'delta_slice{slice_dim}']
            velDiv_slice = t[f'divergence_slice{slice_dim}']
            residual_slice = t[f'residual_slice{slice_dim}']

            delta_norm, velDiv_norm, residual_norm = setup_symmetric_normalizations(
                delta_slice, velDiv_slice, residual_slice
            )

            create_density_plot(delta_slice, slice_dim, box_size, delta_norm, redshift, plane_dir)
            create_velocity_divergence_plot(velDiv_slice, slice_dim, box_size, velDiv_norm, redshift, plane_dir)
            create_residual_plot(residual_slice, slice_dim, box_size, residual_norm, redshift, plane_dir)

        create_linear_fit_plot(delta_sample, velDiv_sample, slope_reg, slope_theory,
                             LINEAR_REGIME_RANGE, redshift, output_path)

        delta_slice_stats = t['delta_slice0']
        velDiv_slice_stats = t['divergence_slice0']
        residual_slice_stats = t['residual_slice0']

        summary_file = output_path / f'analysis_summary_z{redshift:.2f}.txt'
        with open(summary_file, 'w') as f:
            f.write("Velocity Divergence-Density Analysis Summary\n")
            f.write(f"Snapshot: {snapshot}, Redshift: {redshift:.2f}\n")
            # what the numbers were made from: the folder is shared by every simulation and estimator
            f.write(f"Simulation: {args.sim}, estimator: {fs.method}, grids: {fs.prefix.rstrip('.')}*"
                    f"{', raw' if args.raw else ''}\n")
            if fs.method == 'ps':                   # (a standard-DTFE summary is unchanged: its grid is the mean field)
                f.write(f"Divergence: {_ps_divergence_source(args, fs)}\n")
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
            f.write(f"  Delta range: [{np.min(delta_slice_stats):.3f}, {np.max(delta_slice_stats):.3f}]\n")
            f.write(f"  VelDiv range: [{np.min(velDiv_slice_stats):.1f}, {np.max(velDiv_slice_stats):.1f}] km/s/Mpc\n")
            f.write(f"  Residual range: [{np.min(residual_slice_stats):.1f}, {np.max(residual_slice_stats):.1f}] km/s/Mpc\n")
        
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

        zp1 = 1.0 + redshifts

        def _zaxis(ax):
            ax.set_xscale('log')
            ax.set_xticks([1, 2, 3, 6, 11, 21])
            ax.set_xticklabels(['0', '1', '2', '5', '10', '20'])
            ax.invert_xaxis()
            ax.set_xlabel('Redshift $z$')

        fig, ax1 = plt.subplots(figsize=style.FIGSIZE['single'])
        ax1.plot(zp1, theoretical_slopes, 'g--', label='Theory', linewidth=2)
        ax1.plot(zp1, measured_slopes, 'ro-', label='Measured', markersize=4)
        _zaxis(ax1)
        ax1.set_ylabel('Slope (km/s/Mpc)')
        style.set_title(ax1, 'Evolution of Velocity Divergence-Density Slope')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        plt.tight_layout()
        save_figure(fig, output_path / 'slope_evolution.png',
                    bbox_inches='tight')
        plt.close(fig)

        fig, ax2 = plt.subplots(figsize=style.FIGSIZE['single'])
        ax2.plot(zp1, differences, 'bo-', markersize=4)
        ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        _zaxis(ax2)
        ax2.set_ylabel('Difference from Theory (%)')
        style.set_title(ax2, 'Relative Difference: (Measured - Theory) / Theory × 100%')
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        save_figure(fig, output_path / 'slope_deviation_evolution.png',
                    bbox_inches='tight')
        plt.close(fig)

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
