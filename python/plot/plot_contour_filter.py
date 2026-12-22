"""Void shape (axis-ratio / BBKS) contours and their evolution across snapshots. The numbers are 'lamina shapes'' table
of each snapshot (the voids' KDEs with the levels enclosing 95/68/50% of them, BBKS's theory pdf, the means, spreads and
prolate fractions; tests/py_lamina_shapes_test.py); this script draws them."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina
from dtfelib.cli import make_parser, sim_dir
from dtfelib.cli import run_series, report_series

style.apply()

OUTPUT_DIR = config.figures_path('void_analysis')
MIN_VOIDS = 10                  # a snapshot's contours are drawn from this many valid voids up
SHOWN = 0.68                    # the share of the voids inside a drawn contour (one of the table's 95/68/50%)


def get_redshift(snapshot_id):
    return config.SNAPSHOT_TO_REDSHIFT.get(snapshot_id)


def draw_kde_contour(ax, t, name, color, label):
    """The table's KDE 'name' (Z[iy, ix] on its x, y grid, NaN outside the drawn region) as the contour that encloses
    SHOWN of the voids, with their mean as a dot. Returns whether the contour was drawn."""
    Z, fr = np.ma.masked_invalid(t[name]), np.asarray(t['contour_fractions'])
    level = np.asarray(t[f'{name}_levels'])[int(np.argmin(np.abs(fr - SHOWN)))]
    drawn = bool(np.isfinite(level) and Z.count() and Z.max() > level)
    if drawn:
        ax.contour(t[f'{name}_x'], t[f'{name}_y'], Z, levels=[level], colors=[color], linewidths=1.8)
    else:
        print("    Warning: no distinct contour level, only plotting the mean")
    ax.plot(*t[f'{name}_mean'], "o", ms=6, color=color, label=label, zorder=10)
    return drawn


def write_summary(t, snapshot, redshift, path):
    with open(path, 'w') as f:
        f.write("Void Shape Analysis Summary\n")
        f.write(f"Snapshot: {snapshot}, Redshift: {redshift:.2f}\n")
        f.write(f"{'=' * 50}\n\n")
        f.write("Parameters:\n")
        f.write(f"  Grid resolution: {t['@n_grid']}³\n")
        f.write(f"  Footprint size: {t['@footprint']}\n")
        f.write(f"  Smoothing sigma: {t['@sigma_cells']:g} cells ({t['@sigma_mpc']:.2f} Mpc)\n")
        f.write(f"  Eigenvalue criterion: {t['@criterion']}\n")
        f.write("  Method: FFT-based Hessian\n\n")
        f.write("Results:\n")
        f.write(f"  Total minima found: {t['@n_voids']}\n")
        f.write(f"  Valid axis ratios: {t['@n_axis']}\n")
        f.write(f"  Valid BBKS params: {t['@n_bbks']}\n")
        if t['@n_axis']:
            f.write("  Mean axis ratios:\n")
            f.write(f"    b/a: {t['@mean_ba']:.3f} ± {t['@std_ba']:.3f}\n")
            f.write(f"    c/a: {t['@mean_ca']:.3f} ± {t['@std_ca']:.3f}\n")
            f.write("  Triaxiality T = (1 - (b/a)^2) / (1 - (c/a)^2):\n")
            f.write(f"    Mean T: {t['@mean_T']:.3f} ± {t['@std_T']:.3f}\n")
            f.write(f"    Prolate shapes (T > 2/3): {t['@prolate_T']:.1f}%\n")
            f.write(f"    Oblate shapes (T < 1/3): {t['@oblate_T']:.1f}%\n")
        if t['@n_bbks']:
            f.write("  BBKS parameters:\n")
            f.write(f"    Mean ellipticity (e): {t['@mean_e']:.3f} ± {t['@std_e']:.3f}\n")
            f.write(f"    Mean prolateness (p): {t['@mean_p']:.3f} ± {t['@std_p']:.3f}\n")
            f.write(f"    Prolate shapes (p < -{t['@prolate_cut']:g}): {t['@prolate_p']:.1f}%\n")
            f.write(f"    Oblate shapes (p > {t['@prolate_cut']:g}): {t['@oblate_p']:.1f}%\n")


def process_snapshot(snapshot, redshift, sim, method, prefix=None, data_root=None):
    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")
    snapshot_output_dir = Path(OUTPUT_DIR) / f"snapshot_{snapshot}_z{redshift:.2f}"
    snapshot_output_dir.mkdir(parents=True, exist_ok=True)
    try:
        t = lamina.shapes_of(sim, snapshot, method, prefix, data_root, say=print)
        if not t['@n_voids']:
            print("  Warning: No valid minima found after filtering")
            return None
        print(f"  {t['@n_voids']} voids passing the {t['@criterion']!r} eigenvalue criterion")
        write_summary(t, snapshot, redshift, snapshot_output_dir / f'void_shape_summary_z{redshift:.2f}.txt')
        return t
    except FileNotFoundError:
        label = method if method != 'auto' else 'DTFE/PS-DTFE'
        print(f"  skipping snapshot {snapshot} (no {label} fields)")
        return None
    except Exception as e:
        print(f"  Error: {e}")
        return None


def _by_redshift(tables, snapshot_ids):
    """[(z, snapshot, table)] of the snapshots with a table and a redshift, highest z first."""
    out = [(get_redshift(s), s, t) for s, t in zip(snapshot_ids, tables) if t is not None and get_redshift(s) is not None]
    out.sort(key=lambda r: -r[0])
    return out


def _panel_rows(tables, snapshot_ids):
    """_by_redshift's rows of config.PANEL_SNAPSHOTS (all of them where fewer than two are there): few enough to tell apart."""
    rows = _by_redshift(tables, snapshot_ids)
    some = [r for r in rows if r[1] in config.PANEL_SNAPSHOTS]
    return some if len(some) > 1 else rows


def plot_contour_axis_ratios(tables, snapshot_ids, output_path):
    rows = _panel_rows(tables, snapshot_ids)
    if not rows:
        return
    fig, ax = style.line_figure(style.MAP)
    for (redshift, _snap, t), color in zip(rows, style.shades(len(rows))):
        print(f"  z={redshift:.2f}: {t['@n_axis']} valid axis ratio points")
        if t['@n_axis'] < MIN_VOIDS:
            print(f"    Skipping - too few points (need at least {MIN_VOIDS})")
            continue
        draw_kde_contour(ax, t, 'kde_axis', color, style.at_redshift(redshift))
    ax.plot([0, 1], [0, 1], color=style.MUTED, lw=1, ls=(0, (4, 3)))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='middle to longest axis b/a', ylabel='shortest to longest axis c/a')
    style.legend(ax, loc='upper left')
    style.title(ax, f'axis ratios: mean and the {SHOWN:.0%} of the voids nearest to it')
    style.save_figure(fig, output_path)


def plot_contour_bbks(tables, snapshot_ids, output_path):
    rows = _panel_rows(tables, snapshot_ids)
    if not rows:
        return
    fig, ax = style.line_figure(style.MAP)
    # the axes reach 10% past the largest e of any snapshot (at least 0.5: BBKS's whole wedge)
    max_e = 1.1 * max([0.5] + [float(t['@e_max']) for _, _, t in rows if np.isfinite(t['@e_max'])])
    for (redshift, _snap, t), color in zip(rows, style.shades(len(rows))):
        print(f"  z={redshift:.2f}: {t['@n_bbks']} valid BBKS points")
        if t['@n_bbks'] < MIN_VOIDS:
            print(f"    Skipping - too few points (need at least {MIN_VOIDS})")
            continue
        draw_kde_contour(ax, t, 'kde_bbks', color, style.at_redshift(redshift))
    th = rows[0][2]                  # BBKS's (e, p) of ALL Gaussian-field minima: the same in every table
    level = np.asarray(th['theory_levels'])[int(np.argmin(np.abs(np.asarray(th['contour_fractions']) - SHOWN)))]
    ax.contour(th['theory_e'], th['theory_p'], np.asarray(th['theory_pdf']).T, levels=[level], colors=[style.MUTED],
               linestyles=['--'], linewidths=1.2)
    ax.plot([], [], color=style.MUTED, ls='--', lw=1.2, label='minima of a Gaussian field (BBKS)')
    ax.plot([max_e, 0, max_e], [max_e, 0, -max_e], color='0.8', lw=0.8)      # |p| <= e
    ax.set(xlim=(0, max_e), ylim=(-max_e, max_e), xlabel='ellipticity e', ylabel='prolateness p')
    style.legend(ax, loc='upper left')
    style.title(ax, f'shapes: mean and the {SHOWN:.0%} of the voids nearest to it')
    style.save_figure(fig, output_path)


def write_summary_table(rows, output_path):
    header = (f"{'z':>7} {'snap':>5} {'N_voids':>8} {'<c/a>':>7} {'s(c/a)':>7} "
              f"{'<b/a>':>7} {'s(b/a)':>7} {'<e>':>7} {'s(e)':>7} "
              f"{'<p>':>7} {'s(p)':>7} {'prolate%':>9} {'<T>':>7} {'T-prol%':>8} {'T-obl%':>7}")
    lines = [header, '-' * len(header)]
    for z, snap, t in rows:
        lines.append(f"{z:7.2f} {snap:>5} {t['@n_bbks']:8d} "
                     f"{t['@mean_ca']:7.3f} {t['@std_ca']:7.3f} "
                     f"{t['@mean_ba']:7.3f} {t['@std_ba']:7.3f} "
                     f"{t['@mean_e']:7.3f} {t['@std_e']:7.3f} "
                     f"{t['@mean_p']:7.3f} {t['@std_p']:7.3f} {t['@prolate_p']:9.1f} "
                     f"{t['@mean_T']:7.3f} {t['@prolate_T']:8.1f} {t['@oblate_T']:7.1f}")
    Path(output_path).write_text('\n'.join(lines) + '\n')
    print(f"  Summary table written: {output_path}")


def plot_distribution_evolution(tables, snapshot_ids, key, xlabel, output_path):
    """The KDE of b/a or c/a alone ('kde1_ba' / 'kde1_ca') per snapshot."""
    rows = _panel_rows(tables, snapshot_ids)
    if not rows:
        return
    fig, ax = style.line_figure()
    for (z, _snap, t), color in zip(rows, style.shades(len(rows))):
        if t['@n_axis'] < MIN_VOIDS or not np.isfinite(t[key]).any():
            continue
        ax.plot(t['kde1_x'], t[key], color=color, lw=1.8, label=style.at_redshift(z))
    ax.set(xlabel=xlabel, ylabel='probability density', xlim=(0, 1), ylim=(0, None))
    style.legend(ax)
    style.title(ax, 'axis ratio of the voids')
    style.save_figure(fig, output_path)


def _evolution(z, series, ylabel, name, output_path):
    """Means against redshift: series = [(label, mean, spread or None, error or None), ...]."""
    fig, ax = style.line_figure()
    for label, y, spread, sem in series:
        y = np.asarray(y, dtype=float)
        style.line(ax, 1 + z, y, label=label, err=sem,
                   band=None if spread is None else (y - np.asarray(spread, dtype=float), y + np.asarray(spread, dtype=float)))
    style.redshift_axis(ax, z)
    ax.set_ylabel(ylabel)
    if len(series) > 1:
        style.legend(ax)
    style.title(ax, name)
    style.save_figure(fig, output_path)


def plot_shape_evolution_summary(rows, output_dir):
    """rows: [(z, snapshot, table)] with valid shapes, highest z first."""
    if len(rows) < 2:
        return
    z = np.array([z for z, _, _ in rows])
    output_dir = Path(output_dir)

    def col(key):
        return [t[f'@{key}'] for _, _, t in rows]
    _evolution(z, [('ellipticity e', col('mean_e'), col('std_e'), col('sem_e')),
                   ('prolateness p', col('mean_p'), col('std_p'), col('sem_p'))],
               'mean, shaded: the spread', 'shapes of the voids', output_dir / 'evolution_bbks_parameters.png')
    _evolution(z, [('c/a', col('mean_ca'), col('std_ca'), col('sem_ca')), ('b/a', col('mean_ba'), col('std_ba'), col('sem_ba'))],
               'mean, shaded: the spread', 'axis ratios of the voids', output_dir / 'evolution_axis_ratios.png')
    cut = rows[0][2]['@prolate_cut']
    _evolution(z, [(f'p < −{cut:g}', col('prolate_p'), None, col('prolate_p_err')),
                   ('T > 2/3, from the axes', col('prolate_T'), None, col('prolate_T_err'))],
               'prolate voids [%]', 'prolate voids', output_dir / 'evolution_prolate_fraction.png')
    _evolution(z, [('', col('n_bbks'), None, None)], 'number of voids', 'voids found', output_dir / 'evolution_void_count.png')


def create_evolution_summary(tables, snapshot_ids):
    print("\nCreating evolution summary plots")
    rows = _by_redshift(tables, snapshot_ids)
    if len(rows) < 2:
        print("  Need at least 2 valid snapshots")
        return
    plot_contour_axis_ratios(tables, snapshot_ids, output_path=Path(OUTPUT_DIR) / 'axis_ratios_contour.png')
    plot_contour_bbks(tables, snapshot_ids, output_path=Path(OUTPUT_DIR) / 'bbks_contour.png')
    plot_distribution_evolution(tables, snapshot_ids, 'kde1_ca', 'shortest to longest axis c/a',
                                Path(OUTPUT_DIR) / 'c_a_distribution.png')
    plot_distribution_evolution(tables, snapshot_ids, 'kde1_ba', 'middle to longest axis b/a',
                                Path(OUTPUT_DIR) / 'b_a_distribution.png')
    shaped = [r for r in rows if r[2]['@n_axis'] and r[2]['@n_bbks']]
    plot_shape_evolution_summary(shaped, Path(OUTPUT_DIR))
    write_summary_table(shaped, Path(OUTPUT_DIR) / 'void_shape_table.txt')


def main():
    parser = make_parser("Void shape (axis-ratio / BBKS) contour evolution across snapshots.")
    args = parser.parse_args()

    print("Starting void shape evolution analysis")
    print(f"Data directory: {sim_dir(args.sim, args.data_root)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Processing {len(config.SNAPSHOT_TO_REDSHIFT)} snapshots")
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    items = list(config.SNAPSHOT_TO_REDSHIFT.items())
    tables, failed_snapshots = run_series(            # None where a snapshot failed
        items, lambda snapshot, redshift: process_snapshot(snapshot, redshift, args.sim, args.method, args.prefix,
                                                           args.data_root))
    snapshot_ids = [snapshot for snapshot, _ in items]
    processed_snapshots = sum(t is not None for t in tables)
    if processed_snapshots > 1:
        try:
            create_evolution_summary(tables, snapshot_ids)
        except Exception as e:
            print(f"\nError creating evolution summary: {e}")
    report_series(processed_snapshots, len(config.SNAPSHOT_TO_REDSHIFT), failed_snapshots)
    print(f"Output saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
