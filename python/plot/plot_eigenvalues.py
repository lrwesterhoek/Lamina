"""Hessian eigenvalue slice maps + per-snapshot statistics + evolution summary.

Draws 'lamina fields' slices and 'lamina fieldstats' percentiles (lamina.fieldstats_of); this script only lays them
out (the colour scale is the series' own, settings.series_vmax)."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import math
from pathlib import Path

import numpy as np
from dtfelib import config
from dtfelib import figures as style
from dtfelib import settings
from dtfelib import lamina
from dtfelib.cli import make_parser
from dtfelib.cli import snapshot_series, run_series, report_series

style.apply()

OUTPUT_DIR = config.figures_path('eigenvalues')

SLICE_PLANES_TO_PLOT = [0, 1, 2]
SLICE_PLANES = config.SLICE_PLANES

# file name -> (the slice in 'lamina fields', its name)
FIELDS = {'lambda1': ('lambda1', 'smallest eigenvalue λ₁'), 'lambda2': ('lambda2', 'middle eigenvalue λ₂'),
          'lambda3': ('lambda3', 'largest eigenvalue λ₃'), 'trace': ('trace', 'trace ∇²δ'),
          'determinant': ('det', 'determinant λ₁λ₂λ₃')}


def visualize_eigenvalue_slice(eigenvalue_slice, name, slice_dim, box_size, save_path, redshift=None, sim=None):
    """A slice of an eigenvalue of the density's Hessian, on this simulation's series limits."""
    norm = style.norm_signed_log(field='eigenvalue', vmax=settings.series_vmax('eigenvalue', eigenvalue_slice, sim=sim))
    style.slice_map(eigenvalue_slice.T, box_size, slice_dim, 'eigenvalue', save_path, norm=norm, redshift=redshift,
                    name=f"{name} of the density's Hessian", label=name)


def process_snapshot(snapshot, redshift, sim, method, prefix=None, data_root=None):

    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")

    snapshot_output_dir = Path(OUTPUT_DIR) / f"snapshot_{snapshot}_z{redshift:.2f}"
    snapshot_output_dir.mkdir(parents=True, exist_ok=True)

    try:
        st = lamina.fieldstats_of(sim, snapshot, method or 'auto', prefix, data_root, say=print)
        fl = lamina.read_table(st['@fields'])
        box_size = st['@box_mpc']
        eig_slices = {d: {k: np.asarray(fl[f'eig{d}_{k}'], dtype=np.float32)
                          for k in ('lambda1', 'lambda2', 'lambda3', 'trace', 'det')} for d in (0, 1, 2)}

        stats_row = {'snapshot': snapshot, 'z': redshift}
        lines = ["Eigenvalue statistics (cached slices, all 3 planes)",
                 f"Snapshot {snapshot}, z = {redshift:.2f}", "=" * 50]
        for k, (p05, p50, p995, abs995) in zip(('lambda1', 'lambda2', 'lambda3'), st['eigen_percentiles']):
            stats_row[k] = float(abs995)
            lines.append(f"{k}: p0.5={p05:.3e}  median={p50:.3e}  "
                         f"p99.5={p995:.3e}  |.|p99.5={abs995:.3e}")
        (snapshot_output_dir / f'eigenvalue_stats_z{redshift:.2f}.txt'
         ).write_text('\n'.join(lines) + '\n')

        for slice_dim in SLICE_PLANES_TO_PLOT:
            plane_name = SLICE_PLANES[slice_dim]['name']
            plane_dir = snapshot_output_dir / plane_name

            print(f"  Creating {plane_name} visualizations...")

            for stem, (key, name) in FIELDS.items():
                visualize_eigenvalue_slice(eig_slices[slice_dim][key], name, slice_dim, box_size, redshift=redshift, sim=sim,
                                           save_path=plane_dir / f"{stem}_{plane_name}_z{redshift:.2f}.png")

        return stats_row

    except FileNotFoundError:
        print(f"  skipping snapshot {snapshot} (no {method} fields)")
        return None
    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def create_evolution_summary(rows):
    rows = [r for r in rows if r is not None]
    if len(rows) < 2:
        return
    print("\nCreating evolution summary")
    rows.sort(key=lambda r: -r['z'])
    z = np.array([r['z'] for r in rows])

    fig, ax = style.line_figure()
    for k, label in (('lambda1', 'smallest λ₁'), ('lambda2', 'middle λ₂'), ('lambda3', 'largest λ₃')):
        style.line(ax, 1 + z, [r[k] for r in rows], label=label)
    ax.set_yscale('log')
    style.redshift_axis(ax, z)
    ax.set_ylabel('99.5th percentile of |λ|')
    style.legend(ax)
    style.title(ax, "eigenvalues of the density's Hessian")
    style.save_figure(fig, Path(OUTPUT_DIR) / 'eigenvalue_amplitude_evolution.png')

    header = (f"{'z':>7} {'snap':>5} {'|l1|p99.5':>12} {'|l2|p99.5':>12} "
              f"{'|l3|p99.5':>12}")
    lines = ["Robust eigenvalue amplitudes per snapshot "
             "(|.| 99.5th percentile over the three cached slices)",
             header, '-' * len(header)]
    for r in rows:
        lines.append(f"{r['z']:7.2f} {r['snapshot']:>5} "
                     f"{r['lambda1']:12.3e} {r['lambda2']:12.3e} "
                     f"{r['lambda3']:12.3e}")
    (Path(OUTPUT_DIR) / 'eigenvalue_stats.txt'
     ).write_text('\n'.join(lines) + '\n')
    print(f"  Table written: {Path(OUTPUT_DIR) / 'eigenvalue_stats.txt'}")

def main():

    # For this series script --snap restricts the run to ONE snapshot; the default
    # (no --snap) keeps the original behavior of processing the whole redshift series.
    parser = make_parser("Hessian eigenvalue slice maps, statistics and evolution summary.", snap_default=None,
                         snap_help="process only this snapshot (default: full snapshot series)")
    args = parser.parse_args()

    snapshot_items = snapshot_series(args)
    if args.snap is not None and snapshot_items[0][1] is None:   # not on config's ladder: the snapshot's own z
        snap_id = snapshot_items[0][0]
        try:
            z = lamina.fieldstats_of(args.sim, snap_id, args.method or 'auto', args.prefix, args.data_root)['@redshift']
        except FileNotFoundError:
            z = None
        if z is None or not math.isfinite(z):
            print(f"skipping snapshot {snap_id} (no {args.method} fields)")
            return
        snapshot_items = [(snap_id, z)]

    print("Starting eigenvalue analysis")
    print(f"Simulation: {args.sim} | method: {args.method}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Processing {len(snapshot_items)} snapshots")

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    outcomes, failed_snapshots = run_series(
        snapshot_items, lambda snapshot, redshift: process_snapshot(snapshot, redshift, args.sim, args.method,
                                                                    args.prefix, args.data_root))
    rows = [row for row in outcomes if row is not None]
    processed_snapshots = len(rows)

    if processed_snapshots > 1:
        try:
            create_evolution_summary(rows)
        except Exception as e:
            print(f"\nError creating evolution summary: {e}")

    report_series(processed_snapshots, len(snapshot_items), failed_snapshots)

    print(f"Output saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
