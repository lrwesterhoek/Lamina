"""Void ellipsoid shape analysis (axis ratios, BBKS e/p) per snapshot.

    python3 plot/plot_shape_filter.py --sim TNG50-4-Dark --snap 99 --estimator dtfe

Draws 'lamina shapes' tables (lamina.shapes_of): the voids' b/a, c/a, e, p and central contrast, the e and p
histograms and the statistics come from lamina; this script only lays them out.
"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import matplotlib.pyplot as plt
from dtfelib.figures import save_figure
from dtfelib import config
from dtfelib import figures as style
from dtfelib import settings
from dtfelib import lamina
from dtfelib.cli import make_parser
from dtfelib.cli import snapshot_series, run_series, report_series

style.apply()

OUTPUT_DIR = config.figures_path('void_shapes')


def _delta_scatter(x, y, t, sim):
    """Scatter (x, y) coloured by the voids' central contrast on the series' signed-log scale."""
    delta = t['delta']
    if len(delta):
        dnorm = style.norm_signed_log(field='delta', vmax=settings.series_vmax('delta', delta, sim=sim))
        sc = plt.scatter(x, y, c=delta, cmap=style.CMAP['delta'], norm=dnorm, s=30, alpha=0.7)
        cbar = plt.colorbar(sc)
        cbar.set_label('Density Contrast δ')
    else:
        plt.scatter(x, y, color='blue', s=30, alpha=0.7)


def _finish(title, redshift, save_path):
    if redshift is not None:
        title += f' (z={redshift:.2f})'
    style.set_title(plt.gca(), title, fontsize=12)
    plt.tight_layout()
    if save_path:
        save_figure(plt.gcf(), save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_axis_ratios(t, redshift=None, save_path=None, sim=None):
    if not t['@n_voids']:
        print("  No data to plot for axis ratios")
        return
    plt.figure(figsize=(8, 7))
    _delta_scatter(t['ba'], t['ca'], t, sim)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    plt.xlim(0, 1.05)
    plt.ylim(0, 1.05)
    plt.xlabel('b/a (Intermediate-to-Major Axis Ratio)')
    plt.ylabel('c/a (Minor-to-Major Axis Ratio)')
    _finish('Shape Distribution of Void Ellipsoids', redshift, save_path)


def plot_bbks_parameters(t, redshift=None, save_path=None, sim=None):
    if not t['@n_voids']:
        print("  No data to plot for BBKS parameters")
        return
    plt.figure(figsize=(8, 7))
    _delta_scatter(t['e'], t['p'], t, sim)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.4)
    plt.xlim(0, 0.55)
    plt.ylim(-0.55, 0.55)
    plt.xlabel('e (Ellipticity)')
    plt.ylabel('p (Prolateness)')
    _finish('BBKS Shape Parameters of Void Ellipsoids', redshift, save_path)


def _plot_histogram(edges, counts, mean_v, xlabel, color, save_path, redshift=None, mark_zero=False):
    """A histogram lamina counted (edges, counts) with its mean (over every valid value, as lamina took it)."""
    fig, ax = plt.subplots(figsize=style.FIGSIZE['single'])
    ax.hist(edges[:-1], bins=edges, weights=counts, color=color, alpha=0.7, edgecolor='black')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Frequency')
    ax.axvline(x=mean_v, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_v:.3f}')
    if mark_zero:
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.legend()
    title = f'Distribution of {xlabel}'
    if redshift is not None:
        title += f' (z={redshift:.2f})'
    style.set_title(ax, title)
    plt.tight_layout()
    save_figure(fig, save_path, bbox_inches='tight')
    plt.close(fig)


def plot_bbks_histograms(t, redshift=None, save_path=None):
    if not t['@n_bbks']:
        print("  No data to plot for BBKS histograms")
        return
    stem = Path(save_path)
    _plot_histogram(t['e_hist_edges'], t['e_hist'], t['@mean_e'], 'e (Ellipticity)', 'blue',
                    stem.with_name(stem.stem + '_e.png'), redshift)
    _plot_histogram(t['p_hist_edges'], t['p_hist'], t['@mean_p'], 'p (Prolateness)', 'green',
                    stem.with_name(stem.stem + '_p.png'), redshift, mark_zero=True)


def _stats_lines(t):
    """The means with their spreads, as printed and in the summary."""
    return [f"b/a: {t['@mean_ba']:.3f} ± {t['@std_ba']:.3f}",
            f"c/a: {t['@mean_ca']:.3f} ± {t['@std_ca']:.3f}",
            f"ellipticity: {t['@mean_e']:.3f} ± {t['@std_e']:.3f}",
            f"prolateness: {t['@mean_p']:.3f} ± {t['@std_p']:.3f}"]


def write_summary(t, snapshot, redshift, path):
    cut = t['@prolate_cut']
    lines = ["Void Shape Analysis Summary",
             f"Snapshot: {snapshot}, Redshift: {redshift:.2f}",
             "=" * 50, "",
             "Parameters:",
             f"  Grid resolution: {t['@n_grid']}³",
             f"  Footprint size: {t['@footprint']}",
             f"  Smoothing sigma: {t['@sigma_cells']:g} cells = {t['@sigma_mpc']:.3g} Mpc", "",
             "Results:",
             f"  Total minima found: {t['@n_voids']}",
             f"  Valid BBKS params (e >= 0, |p| <= e): {t['@n_bbks']}",
             f"  Valid axis ratios (0 <= c/a <= b/a <= 1): {t['@n_axis']}"]
    if t['@n_axis'] and t['@n_bbks']:
        b_a, c_a, e, p = _stats_lines(t)
        lines += ["  Mean axis ratios:", f"    {b_a}", f"    {c_a}",
                  "  BBKS parameters:",
                  f"    Mean {e.replace(':', ' (e):', 1)}",
                  f"    Mean {p.replace(':', ' (p):', 1)}",
                  f"    Prolate shapes (p < -{cut:g}): {t['@prolate_p']:.1f}%",
                  f"    Oblate shapes (p > {cut:g}): {t['@oblate_p']:.1f}%",
                  "  Triaxiality T = (1 - (b/a)^2) / (1 - (c/a)^2):",
                  f"    Mean T: {t['@mean_T']:.3f} ± {t['@std_T']:.3f}",
                  f"    Prolate shapes (T > 2/3): {t['@prolate_T']:.1f}%",
                  f"    Oblate shapes (T < 1/3): {t['@oblate_T']:.1f}%",
                  "  Density statistics:",
                  f"    Mean density at voids: {t['@mean_delta']:.3f}",
                  f"    Std density at voids: {t['@std_delta']:.3f}",
                  f"    Min density at voids: {t['@min_delta']:.3f}",
                  f"    Max density at voids: {t['@max_delta']:.3f}"]
    Path(path).write_text("\n".join(lines) + "\n")


def process_snapshot(snapshot, redshift, sim=None, method=None, prefix=None, data_root=None):
    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")
    output_path = Path(OUTPUT_DIR) / f'snapshot_{snapshot}_z{redshift:.2f}'
    output_path.mkdir(parents=True, exist_ok=True)
    try:
        t = lamina.shapes_of(sim, snapshot, method or 'auto', prefix, data_root, say=print)
        if not t['@n_voids']:
            print("No valid minima found")
            return
        print(f"Found {t['@n_voids']} valid minima")
        if t['@n_axis'] and t['@n_bbks']:
            for line in _stats_lines(t):
                print(f"  Mean {line}")
            print(f"  BBKS p: prolate {t['@prolate_p']:.1f}%, oblate {t['@oblate_p']:.1f}%")
            print(f"  Triaxiality T: prolate {t['@prolate_T']:.1f}%, oblate {t['@oblate_T']:.1f}% "
                  f"(mean T {t['@mean_T']:.3f})")
        print("Creating visualizations")
        plot_axis_ratios(t, redshift=redshift, sim=sim, save_path=output_path / f'void_axis_ratios_z{redshift:.2f}.png')
        plot_bbks_parameters(t, redshift=redshift, sim=sim,
                             save_path=output_path / f'void_bbks_params_z{redshift:.2f}.png')
        plot_bbks_histograms(t, redshift=redshift, save_path=output_path / f'void_bbks_histograms_z{redshift:.2f}.png')
        write_summary(t, snapshot, redshift, output_path / f'void_shape_analysis_summary_z{redshift:.2f}.txt')
        print(f"Completed snapshot {snapshot}")
    except FileNotFoundError:
        print(f"skipping snapshot {snapshot} (no {method or 'auto'} fields)")
    except Exception as e:
        print(f"Error processing snapshot {snapshot}: {str(e)}")
        import traceback
        traceback.print_exc()


def main():
    parser = make_parser("Void ellipsoid shape analysis (axis ratios, BBKS e/p) per snapshot. "
                         "By default iterates ALL snapshots in config.SNAPSHOT_TO_REDSHIFT; "
                         "pass --snap to restrict to one.",
                         snap_default=None,      # series script: default = all snapshots, not just 099
                         snap_help="process only this snapshot (default: all snapshots in config)")
    args = parser.parse_args()

    items = snapshot_series(args)
    if args.snap is not None and items[0][1] is None:
        print(f"Unknown snapshot {items[0][0]} (not in config.SNAPSHOT_TO_REDSHIFT)")
        return

    print("Starting void shape analysis")
    print(f"Processing {len(items)} snapshots")

    _, failed_snapshots = run_series(
        items, lambda snapshot, redshift: process_snapshot(snapshot, redshift, sim=args.sim, method=args.method,
                                                           prefix=args.prefix, data_root=args.data_root), catch=True)
    report_series(len(items) - len(failed_snapshots), len(items), failed_snapshots, listed=True)

    print(f"\nOutput saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
