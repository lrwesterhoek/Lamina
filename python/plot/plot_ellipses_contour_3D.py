"""3D void-shape maps: deep-void minima and their ellipsoids' sections on delta contour slices.

Draws 'lamina fieldstats --sections' tables (lamina.fieldstats_of) and the contrast's middle slices from 'lamina
fields': the deep voids within 5 cells of each slice and where Explore's drawn ellipsoids cut the slice (with their
periodic copies) come from lamina; this script only lays them out (the colour scale and the contour levels are the
display's own, figures.field_norm / delta_contour_levels).
"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from dtfelib.figures import save_figure
from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina
from dtfelib.cli import make_parser, sim_dir
from dtfelib.cli import run_series, report_series

style.apply()

OUTPUT_DIR = config.figures_path('ellipses')

AXIS_LABELS = {0: ('Y [Mpc]', 'Z [Mpc]'), 1: ('X [Mpc]', 'Z [Mpc]'), 2: ('X [Mpc]', 'Y [Mpc]')}
REST = {0: (1, 2), 1: (0, 2), 2: (0, 1)}


def _contrast_map(t, contrast_slice, slice_dim, redshift, title):
    """The slice (cells at their centres), its contours and the deep voids' marks."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 11))
    extent = list(t['slice_extent_mpc'][slice_dim])
    norm = style.field_norm('delta', contrast_slice)
    im = ax.imshow(contrast_slice.T, origin='lower', cmap=style.CMAP['delta'], norm=norm, extent=extent, alpha=0.95)
    u, v = REST[slice_dim]
    X, Y = np.meshgrid(t['cell_centres_mpc'][u], t['cell_centres_mpc'][v])
    ax.contour(X, Y, contrast_slice.T, levels=style.delta_contour_levels(contrast_slice, norm),
               colors='black', alpha=0.7, linewidths=0.6)
    marks = t[f'marks{slice_dim}']
    if len(marks):
        ax.scatter(marks[:, 0], marks[:, 1], s=10, c='yellow', marker='o', edgecolors='black', linewidths=1,
                   alpha=0.95, zorder=10)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8, aspect=25, ticks=style.norm_ticks(norm))
    cbar.set_label('Density Contrast δ = (ρ - ρ̄)/ρ̄', labelpad=15)
    xlabel, ylabel = AXIS_LABELS[slice_dim]
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    style.set_title(ax, f'{title}: z={redshift:.2f}', fontsize=16)
    return fig, ax


def plot_density_contrast_log_scale(t, contrast_slice, slice_dim, redshift):
    fig, ax = _contrast_map(t, contrast_slice, slice_dim, redshift, '3D minima')
    plt.tight_layout()
    return fig, ax


def plot_density_contrast_with_ellipses(t, contrast_slice, slice_dim, redshift):
    fig, ax = _contrast_map(t, contrast_slice, slice_dim, redshift, '3D Void Shapes')
    sections = t[f'ellipses{slice_dim}']
    for x, y, width, height, angle in sections:
        ax.add_patch(Ellipse((x, y), width, height, angle=angle, facecolor='cyan', edgecolor='blue', alpha=0.3,
                             linewidth=1.5, zorder=5))
    print(f"  Ellipsoid sections drawn: {len(sections)} ({len(set(t[f'ellipse_rows{slice_dim}']))} voids)")
    x0, x1, y0, y1 = t['slice_extent_mpc'][slice_dim]
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    plt.tight_layout()
    return fig, ax


def process_single_snapshot(snapshot, redshift, args):

    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")

    output_dir = Path(OUTPUT_DIR) / f"void_shapes_sigma{config.SMOOTHING_SIGMA_CELLS}"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        t = lamina.fieldstats_of(args.sim, snapshot, args.method or 'auto', args.prefix, args.data_root,
                                 sections=True, say=print)
        fl = lamina.read_table(t['@fields'])
        redshift = t['@redshift']
        print(f"  Deep voids (delta < {config.DEEP_VOID_THRESHOLD}): {t['@n_deep']} / {t['@n_catalogue']} "
              f"({t['@n_ellipsoids']} drawn as ellipsoids)")

        for slice_dim, slice_name in enumerate(('YZ', 'XZ', 'XY')):
            print(f"  Processing {slice_name} plane (slice_dim={slice_dim})")
            plane_output_dir = output_dir / slice_name
            plane_output_dir.mkdir(parents=True, exist_ok=True)
            contrast_slice = np.asarray(fl[f'delta_slice{slice_dim}'], dtype=np.float32)
            print(f"    Found {len(t[f'marks{slice_dim}'])} voids in {slice_name} plane")
            print(f"    Creating plots for {slice_name} plane")

            fig1, _ = plot_density_contrast_log_scale(t, contrast_slice, slice_dim, redshift)
            fig2, _ = plot_density_contrast_with_ellipses(t, contrast_slice, slice_dim, redshift)

            output_path_1 = plane_output_dir / f"void_analysis_z{redshift:.2f}_snap{snapshot}_basic.png"
            output_path_2 = plane_output_dir / f"void_analysis_z{redshift:.2f}_snap{snapshot}_ellipses.png"
            save_figure(fig1, output_path_1, bbox_inches='tight', facecolor='white')
            save_figure(fig2, output_path_2, bbox_inches='tight', facecolor='white')
            plt.close(fig1)
            plt.close(fig2)

        return True

    except FileNotFoundError:
        print(f"  skipping snapshot {snapshot} (no {args.method} fields)")
        return False
    except Exception as e:
        print(f"  Error: {e}")
        return False


def main():

    parser = make_parser("3D void shapes: deep-void minima and their ellipsoids' sections on delta contour slices.",
                         snap_default=None,      # series script: default is the WHOLE snapshot series
                         snap_help="process only this snapshot (default: all snapshots in the series)")
    args = parser.parse_args()

    print("Starting 3D void shape analysis")
    print(f"Data directory: {sim_dir(args.sim, args.data_root)} (method: {args.method})")
    print(f"Output directory: {OUTPUT_DIR}/void_shapes_sigma{config.SMOOTHING_SIGMA_CELLS}")
    print(f"Smoothing sigma: {config.SMOOTHING_SIGMA_CELLS}")
    print(f"Footprint size: {config.FOOTPRINT_SIZE}")

    if args.snap is None:
        sorted_snapshots = sorted(config.SNAPSHOT_TO_REDSHIFT.items(), key=lambda x: x[1], reverse=True)
    else:
        key = f"{args.snap:03d}"
        z = config.get_redshift(key)
        sorted_snapshots = [(key, z if z is not None else float('nan'))]

    print(f"Processing {len(sorted_snapshots)} snapshots")

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    _, failed_snapshots = run_series(sorted_snapshots, lambda snapshot, redshift:
                                     bool(process_single_snapshot(snapshot, redshift, args)))
    successful_count = len(sorted_snapshots) - len(failed_snapshots)
    report_series(successful_count, len(sorted_snapshots), failed_snapshots)

    print(f"Total plots generated: {successful_count * 2}")
    print(f"Output saved to: {OUTPUT_DIR}/void_shapes_sigma{config.SMOOTHING_SIGMA_CELLS}/")


if __name__ == "__main__":
    main()
