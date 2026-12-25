"""Shear magnitude and triaxiality slice maps + per-snapshot statistics. 'lamina shear' computes the three middle
slices' magnitude and triaxiality at the maps' smoothing and the statistics over every cell of the cube at the
statistics' smoothing (the void catalogue's length in Mpc; the mean-field shear derived there from the PS velocity
grid); this script draws the maps and writes the statistics."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import tempfile
from pathlib import Path

import numpy as np
from dtfelib import lamina
from dtfelib import config
from dtfelib import figures as style
from dtfelib.cli import add_series_arg, grids_read, make_parser, snapdir_path, add_ps_gradient_arg, mean_field_wanted, use_snaps
from dtfelib.cli import snapshot_series, end_series, no_such_grid

style.apply()

OUTPUT_DIR = config.figures_path('shear', config.SIMULATION)


SLICE_PLANES = config.SLICE_PLANES


def stats_sigma_args():
    """The statistics' smoothing for lamina shear: config's cells of a FIELD_RESOLUTION grid of the snapshot's box (the void
    catalogue's length in Mpc; lamina reads the box), the same physical length on every grid; --sigma-stats 0 when config
    smooths nothing."""
    if float(config.SMOOTHING_SIGMA_CELLS) <= 0:
        return ["--sigma-stats", "0"]
    return ["--sigma-stats", repr(float(config.SMOOTHING_SIGMA_CELLS)),
            "--sigma-stats-grid", str(int(config.FIELD_RESOLUTION))]


CUBE_KEYS = ('mean_magnitude', 'std_magnitude', 'p995_magnitude', 'max_magnitude', 'mean_triaxiality',
             'std_triaxiality')


def compute_snapshot_slices(snapdir, method, prefix=None, raw=False, mean_field=True):
    """'lamina shear''s table for one snapshot folder: {'source', 'stats_planes': {slice_dim: {'magnitude',
    'triaxiality'}} at the statistics' sigma, 'map_planes': the same at the maps' sigma, 'stats': the statistics over
    the whole cube ('over': 'cube') or over the three slices, 'slice_stats', 'sigma_stats_mpc', 'sigma_stats_cells',
    'redshift', 'box_mpc'}. lamina's own message (RuntimeError) when the folder has no shear to read."""
    with tempfile.TemporaryDirectory(prefix="lamina_shear_") as work:
        path = Path(work) / "shear.h5"
        lamina.run("shear", str(snapdir), "-o", path, "--estimator", method,
                   *(["--prefix", prefix.rstrip(".")] if prefix else []),
                   "--ps-gradient", "mean-field" if mean_field else "stored", *stats_sigma_args(),
                   "--sigma-maps", repr(float(config.SHEAR_MAPS_SIGMA)), *(["--raw"] if raw else []), say=None)
        t = lamina.read_table(path)

    def planes(kind):
        return {d: {'magnitude': t[f"{kind}_{d}_magnitude"], 'triaxiality': t[f"{kind}_{d}_triaxiality"]}
                for d in (0, 1, 2)}

    def stats(pre):
        out = {k: float(t[f'@{pre}_{k}']) for k in CUBE_KEYS}
        out['cells'] = int(t[f'@{pre}_cells'])
        return out
    out = {'source': str(t['@source']), 'stats_planes': planes('stats')}
    print(f"  {out['source']}")
    out['map_planes'] = out['stats_planes'] if int(t['@maps_are_stats']) else planes('maps')
    out['slice_stats'] = stats('slice')
    if t.get('@stats_over') == 'cube':
        out['stats'], out['over'] = stats('cube'), 'cube'
    else:
        out['stats'], out['over'] = out['slice_stats'], 'slices'
    out['sigma_stats_cells'] = float(t['@sigma_stats'])
    out['sigma_stats_mpc'] = float(t.get('@sigma_stats_mpc', np.nan))
    out['redshift'], out['box_mpc'] = float(t['@redshift']), float(t['@box_mpc'])
    print(f"  statistics of the {'whole box' if out['over'] == 'cube' else 'three middle slices'}, smoothed over "
          f"{out['sigma_stats_mpc']:.3g} Mpc; maps over {config.SHEAR_MAPS_SIGMA} cells")
    return out


def main():
    # For this series script --snap restricts the run to ONE snapshot; the default
    # (no --snap) keeps the original behavior of processing the whole redshift series.
    parser = make_parser("Slice maps of the shear's magnitude and triaxiality, and their statistics.", snap_default=None,
                         snap_help="only this snapshot (default: all)")
    add_ps_gradient_arg(parser)
    add_series_arg(parser)
    args = parser.parse_args()
    use_snaps(args)
    global OUTPUT_DIR
    OUTPUT_DIR = config.figures_path('shear', args.sim, grids_read(args, uses=("raw",)))
    lamina.binary()                                 # FileNotFoundError at once when ./lamina is not built

    snapshots = [snapshot for snapshot, _ in snapshot_series(args)]


    results, outcomes = {}, []
    for snapshot in snapshots:
        z_cfg = config.SNAPSHOT_TO_REDSHIFT.get(snapshot)
        z_txt = f" (z={z_cfg:.2f})" if z_cfg is not None else ""
        print(f"\nProcessing snapshot {snapshot}{z_txt}")
        snapdir = snapdir_path(args.sim, snapshot, args.data_root)      # flat or per-family
        if not Path(snapdir).is_dir():
            print(f"  snapshot {snapshot}: no folder {snapdir}, left out")
            continue
        try:
            r = compute_snapshot_slices(snapdir, args.method, args.prefix, args.raw, mean_field_wanted(args))
        except RuntimeError as e:                     # lamina's own message: no fields, no shear, both estimators...
            absent = no_such_grid(e) or not lamina.has_grids(args.sim, snapshot, args.method, args.prefix, args.data_root)
            print(f"  snapshot {snapshot}: {'left out' if absent else 'FAILED'}: {e}")
            outcomes.append(None if absent else False)
            continue
        if z_cfg is not None:
            r['redshift'] = z_cfg
        results[snapshot] = r

    if not results:
        print("nothing to draw")
        end_series(outcomes)
        return

    all_mag = np.concatenate([r['map_planes'][d]['magnitude'].ravel()
                              for r in results.values() for d in (0, 1, 2)])
    norm = style.norm_positive_log(data=all_mag, field='shear')
    print(f"\nmaps drawn from {norm.vmin:.3g} to {norm.vmax:.3g} km/s/Mpc")

    stats_lines = [
        f"{'z':>7} {'snap':>5} {'mean|S|':>10} {'p99.5|S|':>10} {'max|S|':>10} "
        f"{'<T>':>7} {'std(T)':>7}",
    ]
    stats_lines.append('-' * len(stats_lines[0]))

    for snapshot, r in results.items():
        redshift = r['redshift']
        box_size = r['box_mpc']
        output_path = Path(OUTPUT_DIR) / f'snapshot_{snapshot}_z{redshift:.2f}'

        for slice_dim in (0, 1, 2):
            plane_name = SLICE_PLANES[slice_dim]['name']
            plane_dir = output_path / plane_name
            pl = r['map_planes'][slice_dim]
            style.slice_map(pl['magnitude'].T, box_size, slice_dim, 'shear',
                            plane_dir / f'shear_magnitude_{plane_name}_z{redshift:.2f}.png', norm=norm, redshift=redshift)
            style.slice_map(pl['triaxiality'].T, box_size, slice_dim, 'triaxiality',
                            plane_dir / f'triaxiality_{plane_name}_z{redshift:.2f}.png',
                            norm=style.norm_bounded(field='triaxiality'), redshift=redshift)

        st, sl = r['stats'], r['slice_stats']
        stats_lines.append(
            f"{redshift:7.2f} {snapshot:>5} {st['mean_magnitude']:10.1f} "
            f"{st['p995_magnitude']:10.1f} {st['max_magnitude']:10.1f} "
            f"{st['mean_triaxiality']:7.3f} {st['std_triaxiality']:7.3f}")

        summary_file = output_path / f'shear_analysis_summary_z{redshift:.2f}.txt'
        with open(summary_file, 'w') as f:
            over = (f"the whole cube ({st['cells']} cells)" if r['over'] == 'cube'
                    else f"the three middle slices ({st['cells']} cells)")
            f.write(f"Shear Analysis Summary ({'whole cube' if r['over'] == 'cube' else 'mid-plane slices'})\n")
            f.write(f"Snapshot: {snapshot}, Redshift: {redshift:.2f}\n")
            f.write(f"{'=' * 50}\n\n")
            f.write(f"Data source: {r['source']}\n")
            f.write(f"Statistics over {over}, smoothing {r['sigma_stats_mpc']:.2f} Mpc "
                    f"({r['sigma_stats_cells']:g} cells); "
                    f"maps drawn at {config.SHEAR_MAPS_SIGMA} cells (visualization)\n\n")
            f.write("Shear magnitude [km/s/Mpc]:\n")
            f.write(f"  Mean: {st['mean_magnitude']:.3f}\n")
            f.write(f"  Std: {st['std_magnitude']:.3f}\n")
            f.write(f"  99.5th percentile: {st['p995_magnitude']:.3f}\n")
            f.write(f"  Max: {st['max_magnitude']:.3f}\n\n")
            f.write("Triaxiality:\n")
            f.write(f"  Mean: {st['mean_triaxiality']:.3f}\n")
            f.write(f"  Std: {st['std_triaxiality']:.3f}\n")
            if r['over'] == 'cube':
                f.write(f"\nThe three middle slices alone (as reported before): mean |S| "
                        f"{sl['mean_magnitude']:.3f}, max |S| {sl['max_magnitude']:.3f}, "
                        f"mean T {sl['mean_triaxiality']:.3f}\n")

    stats_file = Path(OUTPUT_DIR) / 'shear_stats.txt'
    stats_file.parent.mkdir(parents=True, exist_ok=True)
    stats_file.write_text('\n'.join(stats_lines) + '\n')
    print(f"Output saved to: {OUTPUT_DIR}/")
    end_series(outcomes)


if __name__ == "__main__":
    main()
