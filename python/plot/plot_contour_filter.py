"""Void shape (axis-ratio / BBKS) contours and their evolution across snapshots. The numbers are 'lamina shapes'' table
of each snapshot (the voids' KDEs with the levels enclosing 95/68/50% of them, BBKS's theory pdf, the means, spreads and
prolate fractions; tests/py_lamina_shapes_test.py); this script draws them."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from dtfelib.figures import save_figure
from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina
from dtfelib.cli import make_parser, sim_dir
from dtfelib.cli import run_series, report_series

style.apply()

OUTPUT_DIR = config.figures_path('void_analysis')
MIN_VOIDS = 10                  # a snapshot's contours are drawn from this many valid voids up


def get_redshift(snapshot_id):
    return config.SNAPSHOT_TO_REDSHIFT.get(snapshot_id)


def get_distinct_colors(n_colors):
    if n_colors <= 10:
        cmap = mpl.colormaps['tab10']
        return [cmap(i) for i in range(n_colors)]
    if n_colors <= 12:
        cmap = mpl.colormaps['Set3']
        return [cmap(i) for i in range(n_colors)]
    cmap1, cmap2 = mpl.colormaps['tab10'], mpl.colormaps['Set3']
    return [cmap1(i) if i < 10 else cmap2((i - 10) % 12) for i in range(n_colors)]


def draw_kde_contours(t, name, color):
    """The table's KDE 'name' (Z[iy, ix] on its x, y grid, NaN outside the drawn region) as the contours enclosing
    95/68/50% of the voids (its '_levels') and their mean as a dot. Returns whether contours were drawn."""
    Z, levels = np.asarray(t[name]), np.asarray(t[f'{name}_levels'])
    X, Y = np.meshgrid(t[f'{name}_x'], t[f'{name}_y'])
    drawn = bool(np.all(np.isfinite(levels)) and np.all(np.diff(levels) > 0) and np.nanmax(Z) > levels[0])
    if drawn:
        fr = np.asarray(t['contour_fractions'])
        print(f"    contours enclosing {', '.join(f'{f:.0%}' for f in fr)} of the voids")
        Zm = np.ma.masked_invalid(Z)
        plt.contour(X, Y, Zm, levels=levels, colors=[color], linewidths=2.0, alpha=0.8)
        plt.contourf(X, Y, Zm, levels=levels, colors=[color], alpha=0.15, extend='max')
    else:
        print("    Warning: no distinct contour levels, only plotting the mean")
    mx, my = t[f'{name}_mean']
    plt.scatter(mx, my, color=color, s=120, edgecolor='black', marker='o', linewidths=2.5, zorder=10)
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


def plot_contour_axis_ratios(tables, snapshot_ids, output_path=None):
    plt.figure(figsize=(12, 9))
    rows = _by_redshift(tables, snapshot_ids)
    if not rows:
        return
    colors = get_distinct_colors(len(rows))
    legend_elements = []
    for i, (redshift, _snap, t) in enumerate(rows):
        print(f"  z={redshift:.2f}: {t['@n_axis']} valid axis ratio points")
        if t['@n_axis'] < MIN_VOIDS:
            print(f"    Skipping - too few points (need at least {MIN_VOIDS})")
            continue
        draw_kde_contours(t, 'kde_axis', colors[i])
        legend_elements.append(Line2D([0], [0], color=colors[i], linewidth=2, label=f'z = {redshift:.2f}'))
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.0)
    plt.xlabel('b/a (Intermediate-to-Major Axis Ratio)')
    plt.ylabel('c/a (Minor-to-Major Axis Ratio)')
    style.set_title(plt.gca(), 'Evolution of Void Shape Distribution', fontsize=14)
    if legend_elements:
        plt.legend(handles=legend_elements, loc='lower right', title='Redshift')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if output_path:
        save_figure(plt.gcf(), output_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_contour_bbks(tables, snapshot_ids, output_path=None):
    plt.figure(figsize=(12, 9))
    rows = _by_redshift(tables, snapshot_ids)
    if not rows:
        return
    colors = get_distinct_colors(len(rows))
    # the axes reach 10% past the largest e of any snapshot (at least 0.5: BBKS's whole wedge)
    max_e = 1.1 * max([0.5] + [float(t['@e_max']) for _, _, t in rows if np.isfinite(t['@e_max'])])
    th = rows[0][2]                  # BBKS's (e, p) of ALL Gaussian-field minima: the same in every table
    TE, TP = np.meshgrid(th['theory_e'], th['theory_p'], indexing='ij')
    plt.contour(TE, TP, th['theory_pdf'], levels=th['theory_levels'], colors=['gray'], linestyles=['--'],
                alpha=0.6, linewidths=1.0)
    legend_elements = [Line2D([0], [0], color='gray', linestyle='--', linewidth=1.0,
                              label='Gaussian-field minima (BBKS)')]
    for i, (redshift, _snap, t) in enumerate(rows):
        print(f"  z={redshift:.2f}: {t['@n_bbks']} valid BBKS points")
        if t['@n_bbks'] < MIN_VOIDS:
            print(f"    Skipping - too few points (need at least {MIN_VOIDS})")
            continue
        t_text = (f"; T: Pro={t['@prolate_T']:.1f}%, Obl={t['@oblate_T']:.1f}%"
                  if np.isfinite(t['@prolate_T']) else "")
        draw_kde_contours(t, 'kde_bbks', colors[i])
        legend_elements.append(Line2D([0], [0], color=colors[i], linewidth=2,
                                      label=f"z = {redshift:.2f}: Pro={t['@prolate_p']:.1f}%, "
                                            f"Obl={t['@oblate_p']:.1f}% (p){t_text}"))
    plt.plot([0, max_e], [0, max_e], 'k-', alpha=0.3)
    plt.plot([0, max_e], [0, -max_e], 'k-', alpha=0.3)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.4)
    plt.xlim(0, max_e)
    plt.ylim(-max_e, max_e)
    plt.xlabel('e (Ellipticity)')
    plt.ylabel('p (Prolateness)')
    style.set_title(plt.gca(), 'Evolution of Void Shape Distribution', fontsize=14)
    plt.legend(handles=legend_elements, loc='lower right', title='Redshift')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if output_path:
        save_figure(plt.gcf(), output_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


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
    plt.figure(figsize=style.FIGSIZE['large'])
    rows = _by_redshift(tables, snapshot_ids)
    if not rows:
        return
    colors = get_distinct_colors(len(rows))
    for i, (z, _snap, t) in enumerate(rows):
        if t['@n_axis'] < MIN_VOIDS or not np.isfinite(t[key]).any():
            continue
        plt.plot(t['kde1_x'], t[key], color=colors[i], lw=2, label=f'z = {z:.2f}')
    plt.xlabel(xlabel)
    plt.ylabel('Probability density')
    plt.xlim(0, 1)
    plt.legend(title='Redshift', ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    save_figure(plt.gcf(), output_path, bbox_inches='tight')
    plt.close()


def _evolution_panel(zp1, series, ylabel, output_path):
    fig, ax = plt.subplots(figsize=style.FIGSIZE['single'])
    for y, spread, sem, kwargs in series:
        y = np.asarray(y, dtype=float)
        if sem is not None:
            container = ax.errorbar(zp1, y, yerr=np.asarray(sem, dtype=float), lw=2, capsize=2, **kwargs)
            line = container[0]
        else:
            line, = ax.plot(zp1, y, lw=2, **kwargs)
        if spread is not None:
            s = np.asarray(spread, dtype=float)
            ax.fill_between(zp1, y - s, y + s, color=line.get_color(), alpha=0.15, lw=0)
    ax.set_ylabel(ylabel)
    ax.set_xlabel('$1 + z$')
    if any(kw.get('label') for *_, kw in series):
        ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale('log')
    ax.invert_xaxis()
    plt.tight_layout()
    save_figure(fig, output_path, bbox_inches='tight')
    plt.close(fig)


def plot_shape_evolution_summary(rows, output_dir):
    """rows: [(z, snapshot, table)] with valid shapes, highest z first."""
    if len(rows) < 2:
        return
    zp1 = np.array([1 + z for z, _, _ in rows])
    output_dir = Path(output_dir)

    def col(key):
        return [t[f'@{key}'] for _, _, t in rows]
    _evolution_panel(zp1, [
        (col('mean_e'), col('std_e'), col('sem_e'), dict(marker='o', label='ellipticity $e$')),
        (col('mean_p'), col('std_p'), col('sem_p'), dict(marker='s', label='prolateness $p$')),
    ], 'BBKS shape parameters', output_dir / 'evolution_bbks_parameters.png')
    _evolution_panel(zp1, [
        (col('mean_ca'), col('std_ca'), col('sem_ca'), dict(marker='o', label='$c/a$')),
        (col('mean_ba'), col('std_ba'), col('sem_ba'), dict(marker='s', label='$b/a$')),
    ], 'Axis ratios', output_dir / 'evolution_axis_ratios.png')
    cut = rows[0][2]['@prolate_cut']
    _evolution_panel(zp1, [
        (col('prolate_p'), None, col('prolate_p_err'), dict(marker='o', color='tab:red', label=f'BBKS $p < -{cut:g}$')),
        (col('prolate_T'), None, col('prolate_T_err'), dict(marker='s', color='tab:purple', label='axes $T > 2/3$')),
    ], 'Prolate fraction [%]', output_dir / 'evolution_prolate_fraction.png')
    _evolution_panel(zp1, [(col('n_bbks'), None, None, dict(marker='o', color='tab:gray'))],
                     'Number of voids', output_dir / 'evolution_void_count.png')


def create_evolution_summary(tables, snapshot_ids):
    print("\nCreating evolution summary plots")
    rows = _by_redshift(tables, snapshot_ids)
    if len(rows) < 2:
        print("  Need at least 2 valid snapshots")
        return
    plot_contour_axis_ratios(tables, snapshot_ids, output_path=Path(OUTPUT_DIR) / 'axis_ratios_contour.png')
    plot_contour_bbks(tables, snapshot_ids, output_path=Path(OUTPUT_DIR) / 'bbks_contour.png')
    plot_distribution_evolution(tables, snapshot_ids, 'kde1_ca', 'c/a (Minor-to-Major Axis Ratio)',
                                Path(OUTPUT_DIR) / 'c_a_distribution.png')
    plot_distribution_evolution(tables, snapshot_ids, 'kde1_ba', 'b/a (Intermediate-to-Major Axis Ratio)',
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
