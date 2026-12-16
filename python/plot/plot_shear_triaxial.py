"""Shear magnitude and triaxiality slice maps + per-snapshot statistics. 'lamina shear' computes the three middle
slices' magnitude and triaxiality at the maps' smoothing and the statistics over every cell of the cube at the
statistics' smoothing (the void catalogue's length in Mpc; the mean-field shear derived there from the PS velocity
grid); this script draws the maps and writes the statistics."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from dtfelib import lamina
from dtfelib.figures import save_figure
from dtfelib import config
from dtfelib import figures as style
from dtfelib.cli import make_parser, snapdir_path, add_ps_gradient_arg, mean_field_wanted
from dtfelib.cli import snapshot_series
from dtfelib.io import FieldSet

style.apply()

OUTPUT_DIR = config.figures_path('shear')




SLICE_PLANES = config.SLICE_PLANES


def visualize_shear_magnitude(shear_slice, slice_dim, redshift, box_size, save_path, norm):
    extent = [0, box_size, 0, box_size]
    fig, ax = plt.subplots(figsize=style.FIGSIZE['single'])
    plot_data = np.clip(shear_slice.T, norm.vmin, None)
    im = ax.imshow(plot_data, origin='lower', cmap=style.CMAP['shear'],
                   norm=norm, extent=extent)

    plane_info = SLICE_PLANES[slice_dim]
    style.set_title(ax, f'Shear Magnitude (z={redshift:.2f})')
    ax.set_xlabel(f"{plane_info['axis_labels'][0]} [Mpc]")
    ax.set_ylabel(f"{plane_info['axis_labels'][1]} [Mpc]")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Shear Magnitude [km/s/Mpc]')
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    save_figure(fig, save_path, bbox_inches='tight')
    plt.close(fig)


def visualize_triaxiality(T_slice, slice_dim, redshift, box_size, save_path):
    extent = [0, box_size, 0, box_size]
    fig, ax = plt.subplots(figsize=style.FIGSIZE['single'])
    im = ax.imshow(T_slice.T, origin='lower', cmap=style.CMAP['triaxiality'],
                   norm=style.norm_bounded(field='triaxiality'), extent=extent)

    plane_info = SLICE_PLANES[slice_dim]
    style.set_title(ax, f'Triaxiality (z={redshift:.2f})')
    ax.set_xlabel(f"{plane_info['axis_labels'][0]} [Mpc]")
    ax.set_ylabel(f"{plane_info['axis_labels'][1]} [Mpc]")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Triaxiality')
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    save_figure(fig, save_path, bbox_inches='tight')
    plt.close(fig)


def stats_sigma_args(box_mpc=None):
    """The statistics' smoothing for lamina shear: config's smoothing length in Mpc (the void catalogue's), the same
    physical length on every grid; --sigma-stats 0 when config smooths nothing. Without LAMINA_SIM (the simulation
    given as --sim only) the cells are those of a FIELD_RESOLUTION grid of 'box_mpc', the snapshot's box."""
    if float(config.SMOOTHING_SIGMA_CELLS) <= 0:
        return ["--sigma-stats", "0"]
    if config.SIMULATION or box_mpc is None:
        mpc = float(config.SMOOTHING_SIGMA_CELLS) * float(config.CELL_SIZE)
    else:
        mpc = float(config.SMOOTHING_SIGMA_CELLS) * float(box_mpc) / float(config.FIELD_RESOLUTION)
    return ["--sigma-stats-mpc", repr(mpc)]


CUBE_KEYS = ('mean_magnitude', 'std_magnitude', 'p995_magnitude', 'max_magnitude', 'mean_triaxiality',
             'std_triaxiality')


def slice_stats(planes):
    """The statistics over the three middle slices (what the script reported before the whole-cube numbers)."""
    mag = np.concatenate([planes[d]['magnitude'].ravel() for d in (0, 1, 2)])
    T = np.concatenate([planes[d]['triaxiality'].ravel() for d in (0, 1, 2)])
    return {'mean_magnitude': np.mean(mag), 'std_magnitude': np.std(mag),
            'p995_magnitude': np.percentile(mag, 99.5), 'max_magnitude': np.max(mag),
            'mean_triaxiality': np.mean(T), 'std_triaxiality': np.std(T), 'cells': mag.size}


def compute_snapshot_slices(fs, mean_field=True):
    """The shear magnitude and triaxiality, 'lamina shear''s table: {'source', 'stats_planes': {slice_dim:
    {'magnitude', 'triaxiality'}} at the statistics' sigma, 'map_planes': the same at the maps' sigma, 'stats': the
    statistics over the whole cube ('over': 'cube') or, from an old table, over the three slices, 'slice_stats',
    'sigma_stats_mpc', 'sigma_stats_cells'}; None without a shear."""
    if mean_field and fs.method == 'ps':
        # the shear of the mean flow: the 5 components, which is all the tensor needs
        if not fs.has('shear', mean_field=True):
            print("  No velocity grid to derive the mean-field shear from (--ps-gradient stored reads the PS grids)")
            return None
        print("  Computing the mean-field velocity shear from the velocity grid (FFT)")
    elif fs.has('gradient'):
        print("  Loading 9-component velocity gradient field")
    elif fs.has('shear'):
        print("  Loading 5-component velocity shear field")
    else:
        print("  No velocity shear/gradient fields found")
        return None
    with tempfile.TemporaryDirectory(prefix="lamina_shear_") as work:
        path = Path(work) / "shear.h5"
        lamina.run("shear", str(fs.snapdir), "-o", path, "--estimator", fs.method, "--prefix", fs.prefix.rstrip("."),
                   "--ps-gradient", "mean-field" if mean_field else "stored", *stats_sigma_args(fs.meta.box_mpc),
                   "--sigma-maps", repr(float(config.SHEAR_MAPS_SIGMA)), *([] if fs.averaged else ["--raw"]), say=None)
        t = lamina.read_table(path)

    def planes(kind):
        return {d: {'magnitude': t[f"{kind}_{d}_magnitude"], 'triaxiality': t[f"{kind}_{d}_triaxiality"]}
                for d in (0, 1, 2)}
    out = {'source': str(t['@source']), 'stats_planes': planes('stats')}
    out['map_planes'] = out['stats_planes'] if int(t['@maps_are_stats']) else planes('maps')
    out['slice_stats'] = slice_stats(out['stats_planes'])
    if t.get('@stats_over') == 'cube':
        out['stats'] = {k: float(t[f'@cube_{k}']) for k in CUBE_KEYS}
        out['stats']['cells'] = int(t['@cube_cells'])
        out['over'] = 'cube'
    else:
        out['stats'], out['over'] = out['slice_stats'], 'slices'
    out['sigma_stats_cells'] = float(t['@sigma_stats'])
    out['sigma_stats_mpc'] = float(t.get('@sigma_stats_mpc', np.nan))
    print(f"  Statistics over the {'whole cube' if out['over'] == 'cube' else 'three middle slices'} at sigma = "
          f"{out['sigma_stats_mpc']:.3g} Mpc ({out['sigma_stats_cells']:g} cells); maps at "
          f"{config.SHEAR_MAPS_SIGMA} cells")
    return out


def main():
    # For this series script --snap restricts the run to ONE snapshot; the default
    # (no --snap) keeps the original behavior of processing the whole redshift series.
    parser = make_parser("Shear magnitude and triaxiality slice maps + statistics.", snap_default=None,
                         snap_help="process only this snapshot (default: full snapshot series)")
    add_ps_gradient_arg(parser)
    args = parser.parse_args()
    lamina.binary()                                 # FileNotFoundError at once when ./lamina is not built

    snapshots = [snapshot for snapshot, _ in snapshot_series(args)]

    print("Starting shear analysis")
    print(f"Simulation: {args.sim} | method: {args.method}")
    print(f"Processing {len(snapshots)} snapshots")

    results = {}
    for snapshot in snapshots:
        z_cfg = config.SNAPSHOT_TO_REDSHIFT.get(snapshot)
        z_txt = f" (z={z_cfg:.2f})" if z_cfg is not None else ""
        print(f"\nProcessing snapshot {snapshot}{z_txt}")
        try:
            fs = FieldSet(snapdir_path(args.sim, snapshot, args.data_root),   # flat or per-family
                          method=args.method, averaged=not args.raw, prefix=args.prefix)
            r = compute_snapshot_slices(fs, mean_field=mean_field_wanted(args))
        except FileNotFoundError:
            print(f"  skipping snapshot {snapshot} (no {args.method} fields)")
            continue
        except ValueError as e:
            # e.g. snapdir holds BOTH ps_output.* and output.* fields under --estimator auto
            print(f"  Error: {e}")
            continue
        except Exception as e:
            print(f"  Failed: {e}")
            continue
        if r is not None:
            r['redshift'] = z_cfg if z_cfg is not None else fs.meta.redshift
            r['box_mpc'] = fs.meta.box_mpc
            results[snapshot] = r

    if not results:
        print("No snapshots processed")
        return

    all_mag = np.concatenate([r['map_planes'][d]['magnitude'].ravel()
                              for r in results.values() for d in (0, 1, 2)])
    norm = style.norm_positive_log(data=all_mag, field='shear')
    print(f"\nShared shear map scale (sigma = {config.SHEAR_MAPS_SIGMA} cells): "
          f"[{norm.vmin:.3g}, {norm.vmax:.3g}] km/s/Mpc")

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
            plane_dir.mkdir(parents=True, exist_ok=True)
            pl = r['map_planes'][slice_dim]
            visualize_shear_magnitude(
                pl['magnitude'], slice_dim, redshift, box_size,
                plane_dir / f'shear_magnitude_{plane_name}_z{redshift:.2f}.png',
                norm)
            visualize_triaxiality(
                pl['triaxiality'], slice_dim, redshift, box_size,
                plane_dir / f'triaxiality_{plane_name}_z{redshift:.2f}.png')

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
    print(f"\nShear statistics written: {stats_file}")
    print(f"Output saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
