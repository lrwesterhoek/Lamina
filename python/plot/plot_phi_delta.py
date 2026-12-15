"""Potential maxima <-> void minima correspondence (full-box slices + stacked profiles).

The numbers come from 'lamina phi-voids' (the match of the potential's maxima to the catalogue's voids: a maximum
within MATCH_RV times a void's radius R_v of its centre is in that void, or with MATCH_DIST_CELLS set the old rule, the
nearest void centre within that many cells; its random-position band, the contrast at the maxima, the stacked shell profile and its band, the planes through the
maxima); this script draws its table."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dtfelib.figures import save_figure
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
AXIS_UNITS = config.AXIS_UNITS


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
    fig, ax = plt.subplots(figsize=style.FIGSIZE['single'])
    if config.SHOW_NULL_BANDS:
        ax.fill_between(radii, lo, hi, color='0.55', alpha=0.35, lw=0,
                        label='95% random-position null')
    ax.plot(radii, profile, 'o-', lw=2.5, color='darkblue', markersize=4,
            label=r'$\langle\delta(r)\rangle$ around $\phi$ maxima')
    ax.axhline(0.0, color='black', linestyle='--', alpha=0.4, linewidth=1.2)
    ax.set_xlabel('Distance from potential maximum [Mpc]')
    ax.set_ylabel(r'Shell-averaged density contrast $\langle\delta\rangle$')
    ax.grid(alpha=0.25, linestyle=':', linewidth=1.0)
    ax.legend(framealpha=0.9)
    plt.tight_layout()
    save_figure(fig, output_path, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def _phi_contour_levels(phi_slice, num=12):
    lo, hi = np.percentile(phi_slice, [1, 99])
    if not np.isfinite(hi - lo) or hi <= lo:
        return np.linspace(float(np.min(phi_slice)),
                           float(np.max(phi_slice)), num)
    return np.linspace(lo, hi, num)


def plot_max_slices(t, snapshot, redshift, output_dir):
    """One figure per potential maximum: the contrast and the potential on its z plane (the table's planes), the
    voids within the footprint's half-width of the plane."""
    n = FIELD_RESOLUTION
    phi_coords = np.asarray(t['phi_maxima_coords'], dtype=int) % n
    phi_values = np.asarray(t['phi_maxima_values'], dtype=float)
    void_coords = t['void_coords']
    plane = {int(z): k for k, z in enumerate(t['slice_z'])}
    void_coords = np.asarray(void_coords, dtype=int)
    if len(phi_coords) == 0:
        return
    top = int(np.argmax(phi_values))
    extent = [0, BOX_SIZE, 0, BOX_SIZE]
    xs = np.linspace(0, BOX_SIZE, n)

    def _markers(ax, vx, vy, cx, cy):
        ax.scatter(vx, vy, s=14, c='yellow', marker='o', edgecolors='black',
                   linewidths=0.9, alpha=0.95, zorder=5)
        ax.scatter([cx], [cy], marker='*', s=280, c='white',
                   edgecolors='black', linewidths=1.4, zorder=6)

    for i, c in enumerate(phi_coords):
        dsl = t['delta_slices'][plane[int(c[2])]]
        psl = t['phi_slices'][plane[int(c[2])]]
        dnorm = style.field_norm('delta', dsl)
        pnorm = style.field_norm('potential', psl)

        rel_z = (void_coords[:, 2] - c[2] + n // 2) % n - n // 2
        near = np.abs(rel_z) <= SLICE_TOLERANCE_CELLS
        vx = void_coords[near, 0] * CELL_SIZE
        vy = void_coords[near, 1] * CELL_SIZE
        cx, cy = c[0] * CELL_SIZE, c[1] * CELL_SIZE

        fig, (axd, axp) = plt.subplots(1, 2, figsize=(14, 6.6))

        imd = axd.imshow(dsl.T, origin='lower', cmap=style.CMAP['delta'],
                         norm=dnorm, extent=extent)
        axd.contour(xs, xs, dsl.T,
                    levels=style.delta_contour_levels(dsl, dnorm),
                    colors='black', alpha=0.6, linewidths=0.5)
        _markers(axd, vx, vy, cx, cy)
        style.set_title(axd, 'Density field')
        axd.set_xlabel(f'X [{AXIS_UNITS}]')
        axd.set_ylabel(f'Y [{AXIS_UNITS}]')
        cbd = fig.colorbar(imd, ax=axd, fraction=0.046, pad=0.04,
                           ticks=style.norm_ticks(dnorm))
        cbd.set_label(r'Density contrast $\delta$')
        axd.set_aspect('equal')
        axd.set_xlim(0, BOX_SIZE)
        axd.set_ylim(0, BOX_SIZE)

        imp = axp.imshow(psl.T, origin='lower', cmap=style.CMAP['potential'],
                         norm=pnorm, extent=extent)
        axp.contour(xs, xs, psl.T, levels=_phi_contour_levels(psl),
                    colors='black', alpha=0.5, linewidths=0.5)
        _markers(axp, vx, vy, cx, cy)
        style.set_title(axp, 'Gravitational potential')
        axp.set_xlabel(f'X [{AXIS_UNITS}]')
        axp.set_ylabel(f'Y [{AXIS_UNITS}]')
        cbp = fig.colorbar(imp, ax=axp, fraction=0.046, pad=0.04)
        cbp.set_label(r'Gravitational potential $\phi$')
        axp.set_aspect('equal')
        axp.set_xlim(0, BOX_SIZE)
        axp.set_ylim(0, BOX_SIZE)

        style.set_suptitle(
            fig, f'Potential maximum {i + 1} (z={redshift:.2f})')
        plt.tight_layout()

        stem = f'phi_max_slice_snap{snapshot}_z{redshift:.2f}_m{i:02d}.png'
        save_figure(fig, output_dir / stem, bbox_inches='tight', facecolor='white')
        if i == top:
            save_figure(
                fig, output_dir / f'phi_top_hill_snap{snapshot}'
                                  f'_z{redshift:.2f}.png',
                bbox_inches='tight', facecolor='white')
        plt.close(fig)


def _redshift_axis(ax):
    ax.set_xscale('log')
    ax.set_xticks([1, 2, 3, 6, 11, 21])
    ax.set_xticklabels(['0', '1', '2', '5', '10', '20'])
    ax.invert_xaxis()
    ax.set_xlabel('Redshift $z$')


def plot_trend(zs, values, null_lo, null_hi, ylabel, fname, ref_line=None):
    fig, ax = plt.subplots(figsize=style.FIGSIZE['single'])
    x = 1.0 + np.asarray(zs)
    if config.SHOW_NULL_BANDS:
        ax.fill_between(x, null_lo, null_hi, color='0.55', alpha=0.35, lw=0,
                        label='95% random-position null')
    ax.plot(x, values, 'o-', lw=2.5, color='steelblue', label='Measured')
    if ref_line is not None:
        ax.axhline(ref_line, color='black', linestyle='--', alpha=0.4,
                   linewidth=1.2)
    _redshift_axis(ax)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, linestyle=':', linewidth=1.0)
    ax.legend(framealpha=0.9)
    plt.tight_layout()
    save_figure(fig, Path(OUTPUT_DIR) / fname, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_profile_evolution(profile_rows):
    rows = [r for r in profile_rows
            if r['snapshot'] in config.PANEL_SNAPSHOTS]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=style.FIGSIZE['single'])
    for r in sorted(rows, key=lambda q: -q['z']):
        line, = ax.plot(r['radii'], r['profile'], 'o-', lw=2,
                        markersize=3.5, label=f"z = {r['z']:.2f}")
        if config.SHOW_NULL_BANDS:
            ax.fill_between(r['radii'], r['lo'], r['hi'],
                            color=line.get_color(), alpha=0.10, lw=0)
    ax.axhline(0.0, color='black', linestyle='--', alpha=0.4, linewidth=1.2)
    ax.set_xlabel('Distance from potential maximum [Mpc]')
    ax.set_ylabel(r'Shell-averaged $\langle\delta\rangle$')
    ax.grid(alpha=0.25, linestyle=':', linewidth=1.0)
    ax.legend(framealpha=0.9,
              title='Shaded: 95% null' if config.SHOW_NULL_BANDS else None)
    plt.tight_layout()
    save_figure(
        fig, Path(OUTPUT_DIR) / 'phi_delta_profile_evolution.png',
        bbox_inches='tight', facecolor='white')
    plt.close(fig)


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
               'Match fraction of φ maxima',
               'phi_delta_match_fraction_evolution.png')
    plot_trend(zs, [r['stats']['median_sep_mpc'] for r in rows],
               [r['null']['med_lo'] for r in rows],
               [r['null']['med_hi'] for r in rows],
               'Median nearest-neighbour separation [Mpc]',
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
