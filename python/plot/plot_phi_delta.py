"""Potential maxima <-> void minima correspondence (full-box slices + stacked profiles).

The numbers come from 'lamina phi-voids' (the match of the potential's maxima to the catalogue's voids: a maximum
within MATCH_RV times a void's radius R_v of its centre is in that void, or with MATCH_DIST_CELLS set the old rule, the
nearest void centre within that many cells; its random-position band, the contrast at the maxima, the stacked shell profile and its band, the planes through the
maxima); this script draws its table."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import tempfile
from pathlib import Path

import numpy as np

from dtfelib.cli import make_parser
from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina

style.apply()

OUTPUT_DIR = config.figures_path('extrema')

# Grid geometry defaults (refreshed per snapshot from the lamina table's grid).
FIELD_RESOLUTION = config.FIELD_RESOLUTION
BOX_SIZE = config.BOX_SIZE
CELL_SIZE = config.CELL_SIZE


def _set_geometry(t):
    """Take grid size / box size from the table's grid instead of config constants."""
    global FIELD_RESOLUTION, BOX_SIZE, CELL_SIZE
    FIELD_RESOLUTION = int(t['@n_grid'])
    BOX_SIZE = float(t['@box_mpc'])
    CELL_SIZE = float(t['@cell_mpc'])

MATCH_RV = config.EXTREMA_MATCH_RV
MATCH_DIST_CELLS = config.EXTREMA_MATCH_DISTANCE_CELLS   # None: match by R_v
NULL_DRAWS = config.EXTREMA_NULL_DRAWS
PROFILE_RMAX_MPC = config.PHI_PROFILE_RMAX_MPC
PROFILE_NBINS = config.PHI_PROFILE_NBINS

SLICE_TOLERANCE_CELLS = config.FOOTPRINT_SIZE // 2


def match_args():
    """lamina phi-voids' match rule: --match-rv MATCH_RV, or --match-cells when MATCH_DIST_CELLS is set."""
    if MATCH_DIST_CELLS is not None:
        return ["--match-cells", repr(float(MATCH_DIST_CELLS))]
    return ["--match-rv", repr(float(MATCH_RV))]


def match_text(cell_mpc=None):
    """The match rule in words, for the log and the stats table."""
    if MATCH_DIST_CELLS is not None:
        mpc = f" = {MATCH_DIST_CELLS * cell_mpc:.2f} Mpc" if cell_mpc else ""
        return f"nearest void centre within {MATCH_DIST_CELLS:g} cells{mpc}"
    return f"within {MATCH_RV:g} R_v of a void centre"


def phi_voids_table(snapshot, sim, method, prefix, data_root, work):
    """'lamina phi-voids' for one snapshot (the potential's maxima and the catalogue of its grids with this process's
    smoothing and gate, the seed CORRELATION_SEED + snapshot, the planes through the maxima): its table.
    FileNotFoundError when the snapshot has no grids."""
    if not lamina.has_grids(sim, snapshot, method, prefix, data_root):
        raise FileNotFoundError(f"no {method} density grid in snapshot {snapshot} of {sim}")
    lamina.run("phi-voids", *lamina.output_args(sim, snapshot, method, prefix, data_root), "-o", work,
               "--seed", str(config.CORRELATION_SEED + int(snapshot)),
               *match_args(), "--null-draws", str(int(NULL_DRAWS)),
               "--rmax-mpc", repr(float(PROFILE_RMAX_MPC)), "--shells", str(int(PROFILE_NBINS)), "--slices",
               *lamina.catalogue_args())
    return lamina.read_table(work)


def plot_profile(radii, profile, lo, hi, redshift, output_path):
    fig, ax = style.line_figure()
    if config.SHOW_NULL_BANDS:
        style.chance_band(ax, radii, lo, hi, "95% of random positions")
    style.line(ax, radii, profile, label='around the maxima of the potential')
    style.level(ax, 0)
    ax.set(xlabel='distance from the maximum [Mpc]', ylabel='mean ' + style.MAP_LABELS['delta'])
    style.legend(ax)
    style.title(ax, 'density around the maxima of the potential', style.at_redshift(redshift))
    style.save_figure(fig, output_path)


def plot_max_slices(t, snapshot, redshift, output_dir):
    """Per potential maximum two maps of its z plane (the table's planes), the density contrast and the potential, each with
    the maximum (star) and the voids within the footprint's half-width of the plane (dots); the highest maximum's again as
    phi_top_hill."""
    n = FIELD_RESOLUTION
    phi_coords = np.asarray(t['phi_maxima_coords'], dtype=int) % n
    if len(phi_coords) == 0:
        return
    void_coords = np.asarray(t['void_coords'], dtype=int)
    plane = {int(z): k for k, z in enumerate(t['slice_z'])}
    top = int(np.argmax(np.asarray(t['phi_maxima_values'], dtype=float)))

    for i, c in enumerate(phi_coords):
        rel_z = (void_coords[:, 2] - c[2] + n // 2) % n - n // 2
        near = void_coords[np.abs(rel_z) <= SLICE_TOLERANCE_CELLS]

        def marks(ax, near=near, c=c):
            ax.scatter(near[:, 0] * CELL_SIZE, near[:, 1] * CELL_SIZE, s=16, c='white', edgecolors='black', linewidths=0.8, zorder=5)
            ax.scatter([c[0] * CELL_SIZE], [c[1] * CELL_SIZE], marker='*', s=220, c='gold', edgecolors='black', linewidths=1, zorder=6)

        for field, key in (('delta', 'delta_slices'), ('potential', 'phi_slices')):
            data = t[key][plane[int(c[2])]]
            norm = style.field_norm(field, data)
            for stem in [f'phi_max_slice_snap{snapshot}_z{redshift:.2f}_m{i:02d}'] + \
                    ([f'phi_top_hill_snap{snapshot}_z{redshift:.2f}'] if i == top else []):
                style.slice_map(data.T, BOX_SIZE, 2, field, output_dir / f'{stem}_{field}.png', norm=norm, redshift=redshift,
                                over=marks)


def plot_trend(zs, values, null_lo, null_hi, ylabel, name, fname):
    fig, ax = style.line_figure()
    z = np.asarray(zs)
    if config.SHOW_NULL_BANDS:
        style.chance_band(ax, 1 + z, null_lo, null_hi, "95% of random positions")
    style.line(ax, 1 + z, values, label='maxima of the potential')
    style.redshift_axis(ax, z)
    ax.set_ylabel(ylabel)
    style.legend(ax)
    style.title(ax, name)
    style.save_figure(fig, Path(OUTPUT_DIR) / fname)


def plot_profile_evolution(profile_rows):
    rows = sorted((r for r in profile_rows if r['snapshot'] in config.PANEL_SNAPSHOTS), key=lambda r: -r['z'])
    if not rows:
        return
    fig, ax = style.line_figure()
    for r, color in zip(rows, style.shades(len(rows))):
        style.line(ax, r['radii'], r['profile'], color=color, label=style.at_redshift(r['z']), marker=None,
                   band=(r['lo'], r['hi']) if config.SHOW_NULL_BANDS else None)
    style.level(ax, 0)
    ax.set(xlabel='distance from the maximum [Mpc]', ylabel='mean ' + style.MAP_LABELS['delta'])
    style.legend(ax, title='shaded: 95% of random positions' if config.SHOW_NULL_BANDS else None)
    style.title(ax, 'density around the maxima of the potential')
    style.save_figure(fig, Path(OUTPUT_DIR) / 'phi_delta_profile_evolution.png')


def analyze_snapshot(snapshot, redshift, output_root, sim, method, prefix=None, data_root=None):
    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")
    output_dir = output_root / f"snapshot_{snapshot}_z{redshift:.2f}"
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="phi_voids_") as work:
            t = phi_voids_table(snapshot, sim, method, prefix, data_root, Path(work) / "phi_voids.h5")
        _set_geometry(t)
        n_phi, n_voids = int(t['@n_phi']), int(t['@n_voids'])
        print(f"  phi maxima: {n_phi}, voids: {n_voids}")
        if n_phi == 0 or n_voids == 0:
            print("  Empty population; skipping")
            return None

        stats = {k: t[f'@{k}'] for k in ('match_fraction', 'completeness', 'median_sep_mpc')}
        null = {k: t[f'@{k}'] for k in ('frac_lo', 'frac_hi', 'med_lo', 'med_hi')}
        print(f"  match fraction ({match_text(CELL_SIZE)}): {stats['match_fraction']:.3f} "
              f"(null {null['frac_lo']:.3f}-{null['frac_hi']:.3f}); "
              f"voids holding a maximum: {stats['completeness']:.3f}")
        print(f"  median separation: {stats['median_sep_mpc']:.2f} Mpc "
              f"(null {null['med_lo']:.2f}-{null['med_hi']:.2f})")

        delta_at_max = float(t['@delta_at_max_mean'])
        frac_neg = float(t['@frac_neg'])
        spear_r, spear_p = float(t['@spear_r']), float(t['@spear_p'])
        print(f"  <delta> at maxima: {delta_at_max:+.3f} "
              f"(fraction underdense: {frac_neg:.2f}; "
              f"Spearman r = {spear_r:+.2f})")

        print(f"  Stacked profiles ({PROFILE_NBINS} shells to "
              f"{PROFILE_RMAX_MPC:.0f} Mpc, {NULL_DRAWS} null stacks)")
        radii, profile, lo, hi = t['radii_mpc'], t['profile'], t['profile_lo'], t['profile_hi']
        r_sig = float(t['@r_sig'])
        print(f"  profile significant out to r = {r_sig:.1f} Mpc"
              if np.isfinite(r_sig) else "  profile not significant at r->0")
        plot_profile(radii, profile, lo, hi, redshift,
                     output_dir / f'phi_profile_snap{snapshot}'
                                  f'_z{redshift:.2f}.png')

        plot_max_slices(t, snapshot, redshift, output_dir)

        return {'snapshot': snapshot, 'z': redshift, 'n_phi': n_phi,
                'n_voids': n_voids, 'stats': stats, 'null': null,
                'delta_at_max': delta_at_max,
                'frac_neg': frac_neg, 'radii': radii, 'profile': profile,
                'lo': lo, 'hi': hi, 'r_sig': r_sig,
                'spear_r': spear_r, 'spear_p': spear_p}
    except FileNotFoundError:
        print(f"  skipping snapshot {snapshot} (no {method} fields)")
        return None
    except Exception as e:
        print(f"  Error analyzing snapshot {snapshot}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = make_parser("Potential maxima <-> void minima correspondence "
                         "(full-box slices, stacked profiles, redshift trends).")
    parser.set_defaults(snap=None)   # default: run every snapshot in config's table
    args = parser.parse_args()

    print("Potential maxima <-> void minima (full-box slices + profiles)")
    print(f"  sim: {args.sim}; method: {args.method}")
    print(f"  match: {match_text()}; null draws: {NULL_DRAWS}")
    output_root = Path(OUTPUT_DIR)
    output_root.mkdir(parents=True, exist_ok=True)

    items = config.snapshot_items()
    if args.snap is not None:
        want = f"{args.snap:03d}"
        items = [(s, z) for s, z in items if s == want]
        if not items:
            print(f"snapshot {want} not in config.SNAPSHOT_TO_REDSHIFT; nothing to do")
            return

    rows = []
    for snapshot, redshift in items:
        r = analyze_snapshot(snapshot, redshift, output_root,
                             sim=args.sim, method=args.method, prefix=args.prefix, data_root=args.data_root)
        if r is not None:
            rows.append(r)
    if not rows:
        print("No results; aborting")
        return

    zs = [r['z'] for r in rows]
    plot_trend(zs, [r['stats']['match_fraction'] for r in rows],
               [r['null']['frac_lo'] for r in rows],
               [r['null']['frac_hi'] for r in rows],
               'share of the maxima inside a void', 'maxima of the potential and voids',
               'phi_delta_match_fraction_evolution.png')
    plot_trend(zs, [r['stats']['median_sep_mpc'] for r in rows],
               [r['null']['med_lo'] for r in rows],
               [r['null']['med_hi'] for r in rows],
               'median distance to the nearest void [Mpc]', 'maxima of the potential and voids',
               'phi_delta_separation_evolution.png')
    plot_profile_evolution(rows)

    header = (f"{'z':>7} {'n_phi':>6} {'n_void':>7} {'frac':>6} "
              f"{'null95%':>15} {'med_sep':>8} {'null95%':>15} "
              f"{'<d@max>':>8} {'f(d<0)':>7} {'r_sig':>6} "
              f"{'spear_r':>8} {'p':>9}")
    lines = [f"phi-void correspondence v4 "
             f"(match: {match_text(CELL_SIZE)}, "
             f"{NULL_DRAWS} null draws; r_sig = radius out to which the "
             f"stacked profile stays below its null band; spear_r = "
             f"Spearman rank corr. of phi height vs delta at the maxima, "
             f"all maxima)",
             header, '-' * len(header)]
    for r in rows:
        s, nl = r['stats'], r['null']
        lines.append(
            f"{r['z']:7.2f} {r['n_phi']:6d} {r['n_voids']:7d} "
            f"{s['match_fraction']:6.3f} "
            f"{nl['frac_lo']:7.3f}-{nl['frac_hi']:7.3f} "
            f"{s['median_sep_mpc']:8.2f} "
            f"{nl['med_lo']:7.2f}-{nl['med_hi']:7.2f} "
            f"{r['delta_at_max']:+8.3f} {r['frac_neg']:7.2f} "
            f"{r['r_sig']:6.1f} {r['spear_r']:8.3f} {r['spear_p']:9.2e}")
    table = output_root / 'phi_delta_stats.txt'
    table.write_text('\n'.join(lines) + '\n')
    print(f"\nTable written: {table}")
    print(f"Output saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
