"""3D void-shape maps: deep-void minima and their ellipsoids' sections on slices of the density contrast.

Draws 'lamina fieldstats --sections' tables (lamina.fieldstats_of) and the contrast's middle slices from 'lamina
fields': the deep voids within 5 cells of each slice and where Explore's drawn ellipsoids cut the slice (with their
periodic copies) come from lamina; this script only lays them out.
"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
from matplotlib.patches import Ellipse
from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina
from dtfelib.cli import make_parser, sim_dir
from dtfelib.cli import run_series, report_series

OUTPUT_DIR = config.figures_path('ellipses')

def plot_slice(t, contrast_slice, slice_dim, redshift, sim, path, sections=False):
    """The contrast in one slice with the deep voids' centres, or with the 'sections' of their ellipsoids."""
    def over(ax):
        marks = t[f'marks{slice_dim}']
        if len(marks):
            ax.scatter(marks[:, 0], marks[:, 1], s=12, color=style.INK, lw=0, zorder=5)
        if sections:
            for x, y, width, height, angle in t[f'ellipses{slice_dim}']:
                ax.add_patch(Ellipse((x, y), width, height, angle=angle, fill=False, edgecolor=style.INK, lw=1.2, zorder=4))

    style.slice_map(contrast_slice.T, float(t['slice_extent_mpc'][slice_dim][1]), slice_dim, 'delta', path,
                    norm=style.field_norm('delta', contrast_slice), redshift=redshift, name='shapes of the deep voids' if sections else 'deep voids', run=sim,
                    over=over)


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

            stem = f"void_analysis_z{redshift:.2f}_snap{snapshot}"
            plot_slice(t, contrast_slice, slice_dim, redshift, args.sim, plane_output_dir / f"{stem}_basic.png")
            plot_slice(t, contrast_slice, slice_dim, redshift, args.sim, plane_output_dir / f"{stem}_ellipses.png", sections=True)
            print(f"  Ellipsoid sections drawn: {len(t[f'ellipses{slice_dim}'])} ({len(set(t[f'ellipse_rows{slice_dim}']))} voids)")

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
    style.apply()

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

    print(f"Total plots generated: {successful_count * 6}")
    print(f"Output saved to: {OUTPUT_DIR}/void_shapes_sigma{config.SMOOTHING_SIGMA_CELLS}/")


if __name__ == "__main__":
    main()
