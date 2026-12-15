"""Void ellipsoid shape analysis (axis ratios, BBKS e/p) per snapshot.

    python3 plot/plot_shape_filter.py --sim TNG50-4-Dark --snap 99 --estimator dtfe
"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from dtfelib.figures import save_figure
from dtfelib import config
from dtfelib import figures as style
from dtfelib import pipeline
from dtfelib import lamina
from dtfelib import theory
from dtfelib.cli import make_parser
from dtfelib.cli import snapshot_series, run_series, report_series

style.apply()

OUTPUT_DIR = config.figures_path('void_shapes')






def plot_axis_ratios(axis_ratios, density_values=None, redshift=None, save_path=None, sim=None):
    if len(axis_ratios) == 0:
        print("  No data to plot for axis ratios")
        return
        
    b_a = axis_ratios[:, 0]
    c_a = axis_ratios[:, 1]
    
    plt.figure(figsize=(8, 7))

    if density_values is not None:
        dnorm = style.norm_signed_log(field='delta',
                                      vmax=pipeline.series_vmax('delta', density_values, sim=sim))
        sc = plt.scatter(b_a, c_a, c=density_values, cmap=style.CMAP['delta'],
                         norm=dnorm, s=30, alpha=0.7)
        cbar = plt.colorbar(sc)
        cbar.set_label('Density Contrast δ')
    else:
        plt.scatter(b_a, c_a, color='blue', s=30, alpha=0.7)

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)

    plt.xlim(0, 1.05)
    plt.ylim(0, 1.05)
    plt.xlabel('b/a (Intermediate-to-Major Axis Ratio)')
    plt.ylabel('c/a (Minor-to-Major Axis Ratio)')

    title = 'Shape Distribution of Void Ellipsoids'
    if redshift is not None:
        title += f' (z={redshift:.2f})'
    style.set_title(plt.gca(), title, fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(plt.gcf(), save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_bbks_parameters(bbks_params, density_values=None, redshift=None, save_path=None, sim=None):
    if len(bbks_params) == 0:
        print("  No data to plot for BBKS parameters")
        return
        
    e_values = bbks_params[:, 0]
    p_values = bbks_params[:, 1]
    
    plt.figure(figsize=(8, 7))

    if density_values is not None:
        dnorm = style.norm_signed_log(field='delta',
                                      vmax=pipeline.series_vmax('delta', density_values, sim=sim))
        sc = plt.scatter(e_values, p_values, c=density_values, cmap=style.CMAP['delta'],
                         norm=dnorm, s=30, alpha=0.7)
        cbar = plt.colorbar(sc)
        cbar.set_label('Density Contrast δ')
    else:
        plt.scatter(e_values, p_values, color='blue', s=30, alpha=0.7)

    plt.axhline(y=0, color='k', linestyle='--', alpha=0.4)

    plt.xlim(0, 0.55)
    plt.ylim(-0.55, 0.55)
    plt.xlabel('e (Ellipticity)')
    plt.ylabel('p (Prolateness)')

    title = 'BBKS Shape Parameters of Void Ellipsoids'
    if redshift is not None:
        title += f' (z={redshift:.2f})'
    style.set_title(plt.gca(), title, fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(plt.gcf(), save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def _plot_histogram(values, xlabel, color, bins, save_path, redshift=None,
                    mark_zero=False):
    fig, ax = plt.subplots(figsize=style.FIGSIZE['single'])
    ax.hist(values, bins=bins, color=color, alpha=0.7, edgecolor='black')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Frequency')

    mean_v = np.mean(values)
    ax.axvline(x=mean_v, color='red', linestyle='--', linewidth=1.5,
               label=f'Mean: {mean_v:.3f}')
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


def plot_bbks_histograms(bbks_params, redshift=None, save_path=None):
    if len(bbks_params) == 0:
        print("  No data to plot for BBKS histograms")
        return

    valid = ~np.isnan(bbks_params).any(axis=1)
    e_values = bbks_params[valid, 0]
    p_values = bbks_params[valid, 1]
    stem = Path(save_path)

    if len(e_values) > 0:
        e_bins = np.linspace(0.0, 0.55, 23)
        _plot_histogram(e_values, 'e (Ellipticity)', 'blue', e_bins,
                        stem.with_name(stem.stem + '_e.png'), redshift)

    if len(p_values) > 0:
        p_bins = np.linspace(-0.55, 0.55, 23)
        _plot_histogram(p_values, 'p (Prolateness)', 'green', p_bins,
                        stem.with_name(stem.stem + '_p.png'), redshift,
                        mark_zero=True)

def process_snapshot(snapshot, redshift, sim=None, method=None, prefix=None, data_root=None):
    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")

    output_path = Path(OUTPUT_DIR) / f'snapshot_{snapshot}_z{redshift:.2f}'
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        p = pipeline.products(snapshot, redshift, sim=sim, method=method, prefix=prefix, data_root=data_root)
        cat = lamina.voids_of(p)
        grid_n = p.fs.grid_n
        p.release()

        if len(cat['coords']) == 0:
            print("No valid minima found")
            return

        print(f"Found {len(cat['coords'])} valid minima")

        minima_indices = cat['coords']
        axis_ratios = cat['axis_ratios']
        bbks_params = cat['bbks_params']
        density_values = cat['delta_values']

        ax_v = axis_ratios[~np.isnan(axis_ratios).any(axis=1)]
        bbks_v = bbks_params[~np.isnan(bbks_params).any(axis=1)]

        if len(ax_v) > 0 and len(bbks_v) > 0:
            print(f"  Mean b/a: {np.mean(ax_v[:, 0]):.3f} ± {np.std(ax_v[:, 0]):.3f}")
            print(f"  Mean c/a: {np.mean(ax_v[:, 1]):.3f} ± {np.std(ax_v[:, 1]):.3f}")
            print(f"  Mean ellipticity: {np.mean(bbks_v[:, 0]):.3f} ± {np.std(bbks_v[:, 0]):.3f}")
            print(f"  Mean prolateness: {np.mean(bbks_v[:, 1]):.3f} ± {np.std(bbks_v[:, 1]):.3f}")

            prolate_pct, oblate_pct = theory.shape_fractions(bbks_v[:, 1])
            print(f"  BBKS p: prolate {prolate_pct:.1f}%, oblate {oblate_pct:.1f}%")
            t_pro, t_obl = theory.triaxiality_fractions(ax_v[:, 0], ax_v[:, 1])
            print(f"  Triaxiality T: prolate {t_pro:.1f}%, oblate {t_obl:.1f}% "
                  f"(mean T {np.nanmean(theory.triaxiality(ax_v[:, 0], ax_v[:, 1])):.3f})")
        
        print("Creating visualizations")
        plot_axis_ratios(axis_ratios, density_values, redshift=redshift, sim=sim,
                        save_path=output_path / f'void_axis_ratios_z{redshift:.2f}.png')
        
        plot_bbks_parameters(bbks_params, density_values, redshift=redshift, sim=sim,
                           save_path=output_path / f'void_bbks_params_z{redshift:.2f}.png')
        
        plot_bbks_histograms(bbks_params, redshift=redshift, 
                           save_path=output_path / f'void_bbks_histograms_z{redshift:.2f}.png')
        
        summary_file = output_path / f'void_shape_analysis_summary_z{redshift:.2f}.txt'
        with open(summary_file, 'w') as f:
            f.write("Void Shape Analysis Summary\n")
            f.write(f"Snapshot: {snapshot}, Redshift: {redshift:.2f}\n")
            f.write(f"{'='*50}\n\n")
            f.write("Parameters:\n")
            f.write(f"  Grid resolution: {grid_n}³\n")
            f.write(f"  Footprint size: {config.FOOTPRINT_SIZE}\n")
            f.write(f"  Smoothing sigma: {config.SMOOTHING_SIGMA_CELLS}\n\n")
            f.write("Results:\n")
            f.write(f"  Total minima found: {len(minima_indices)}\n")
            f.write(f"  Valid BBKS params (e/p population): {len(bbks_v)}\n")
            f.write(f"  Valid axis ratios (all lambda > 0): {len(ax_v)}\n")

            if len(ax_v) > 0 and len(bbks_v) > 0:
                f.write("  Mean axis ratios:\n")
                f.write(f"    b/a: {np.mean(ax_v[:, 0]):.3f} ± {np.std(ax_v[:, 0]):.3f}\n")
                f.write(f"    c/a: {np.mean(ax_v[:, 1]):.3f} ± {np.std(ax_v[:, 1]):.3f}\n")
                f.write("  BBKS parameters:\n")
                f.write(f"    Mean ellipticity (e): {np.mean(bbks_v[:, 0]):.3f} ± {np.std(bbks_v[:, 0]):.3f}\n")
                f.write(f"    Mean prolateness (p): {np.mean(bbks_v[:, 1]):.3f} ± {np.std(bbks_v[:, 1]):.3f}\n")
                prolate_pct, oblate_pct = theory.shape_fractions(bbks_v[:, 1])
                f.write(f"    Prolate shapes (p < -{theory.PROLATE_CUT}): {prolate_pct:.1f}%\n")
                f.write(f"    Oblate shapes (p > {theory.PROLATE_CUT}): {oblate_pct:.1f}%\n")
                f.write(_triaxiality_lines(ax_v))
                f.write("  Density statistics:\n")
                f.write(f"    Mean density at voids: {np.mean(density_values):.3f}\n")
                f.write(f"    Std density at voids: {np.std(density_values):.3f}\n")
                f.write(f"    Min density at voids: {np.min(density_values):.3f}\n")
                f.write(f"    Max density at voids: {np.max(density_values):.3f}\n")
        
        print(f"Completed snapshot {snapshot}")

    except FileNotFoundError:
        print(f"skipping snapshot {snapshot} (no {method or 'auto'} fields)")
    except Exception as e:
        print(f"Error processing snapshot {snapshot}: {str(e)}")
        import traceback
        traceback.print_exc()


def _triaxiality_lines(ax):
    """The summary's triaxiality block for valid axis ratios ax[:, (b/a, c/a)]."""
    t = theory.triaxiality(ax[:, 0], ax[:, 1])
    pro, obl = theory.triaxiality_fractions(ax[:, 0], ax[:, 1])
    return ("  Triaxiality T = (1 - (b/a)^2) / (1 - (c/a)^2):\n"
            f"    Mean T: {np.nanmean(t):.3f} ± {np.nanstd(t):.3f}\n"
            f"    Prolate shapes (T > 2/3): {pro:.1f}%\n"
            f"    Oblate shapes (T < 1/3): {obl:.1f}%\n")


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
