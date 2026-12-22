"""Void-catalog robustness against the Gaussian smoothing scale."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path


from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina
from dtfelib.cli import make_parser

style.apply()

OUTPUT_DIR = config.figures_path('smoothing_comparison')

SIGMAS = list(config.SMOOTHING_COMPARISON_SIGMAS)
PANEL_SNAPSHOTS = list(config.PANEL_SNAPSHOTS)

# the statistics drawn, as 'lamina shapes' attributes (valid voids: 0 <= c/a <= b/a <= 1; e >= 0, |p| <= e)
STATS = {'n_voids': '@n_voids', 'mean_ca': '@mean_ca', 'mean_e': '@mean_e', 'mean_p': '@mean_p',
         'prolate_frac': '@prolate_p', 'prolate_frac_T': '@prolate_T'}


def shapes_for(snapshot, sigma, args):
    """The 'lamina shapes' table of one (snapshot, sigma): this process's catalogue at the analysis smoothing, else
    the catalogue at 'sigma' cells with this process's footprint."""
    at = None if sigma == config.SMOOTHING_SIGMA_CELLS else sigma
    return lamina.shapes_of(args.sim, snapshot, args.method or 'auto', args.prefix, args.data_root, sigma_cells=at,
                            say=print)


def plot_statistic(rows, redshifts, snapshots, cell_mpc, key, ylabel, name, fname):
    fig, ax = style.line_figure()
    for snap, color in zip(snapshots, style.shades(len(snapshots))):
        pts = [(s * cell_mpc, rows[(snap, s)][key]) for s in SIGMAS if (snap, s) in rows]
        if pts:
            style.line(ax, *zip(*pts), color=color, label=style.at_redshift(redshifts[snap]))
    style.level(ax, x=config.SMOOTHING_SIGMA_CELLS * cell_mpc, label='the analyses')
    ax.set(xlabel='smoothing length σ [Mpc]', ylabel=ylabel)
    if key == 'n_voids':
        ax.set_yscale('log')
    style.legend(ax)
    style.title(ax, name)
    style.save_figure(fig, Path(OUTPUT_DIR) / fname)


def main():
    # For this series script --snap restricts the run to ONE snapshot; the default
    # (no --snap) keeps the original behavior of processing the panel snapshots.
    parser = make_parser("Void-catalog robustness against the Gaussian smoothing scale.", snap_default=None,
                         snap_help="process only this snapshot (default: panel snapshot series)")
    args = parser.parse_args()

    snapshots = [f"{args.snap:03d}"] if args.snap is not None else PANEL_SNAPSHOTS

    print("Smoothing-robustness comparison")
    print(f"  simulation: {args.sim} | method: {args.method}")
    print(f"  sigmas: {SIGMAS} cells")
    print(f"  snapshots: {snapshots}")
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    rows = {}
    redshifts = {}
    cell_mpc = None
    prolate_cut = 0.05
    for snap in snapshots:
        z_cfg = config.get_redshift(snap)
        z_cfg = float('nan') if z_cfg is None else z_cfg
        for sigma in SIGMAS:
            print(f"  snapshot {snap} (z={z_cfg:.2f}), sigma={sigma:g} cells")
            try:
                t = shapes_for(snap, sigma, args)
            except FileNotFoundError:
                print(f"    skipping snapshot {snap} (no {args.method} fields)")
                continue
            except Exception as e:
                print(f"    FAILED: {e}")
                continue
            cell_mpc = t['@cell_mpc']
            redshifts[snap] = t['@redshift']
            prolate_cut = t['@prolate_cut']
            rows[(snap, sigma)] = {k: t[a] for k, a in STATS.items()}
            print(f"    N={rows[(snap, sigma)]['n_voids']}, "
                  f"<e>={rows[(snap, sigma)]['mean_e']:.3f}, "
                  f"<p>={rows[(snap, sigma)]['mean_p']:.3f}")

    if not rows:
        print("No results; aborting")
        return

    for key, ylabel, name, fname in (
            ('n_voids', 'number of voids', 'voids found', 'smoothing_n_voids.png'),
            ('mean_e', 'mean ellipticity e', 'ellipticity of the voids', 'smoothing_mean_e.png'),
            ('mean_p', 'mean prolateness p', 'prolateness of the voids', 'smoothing_mean_p.png'),
            ('prolate_frac', f'voids with p < −{prolate_cut:g} [%]', 'prolate voids, by p', 'smoothing_prolate_fraction.png'),
            ('prolate_frac_T', 'voids with T > 2/3 [%]', 'prolate voids, by their axes', 'smoothing_prolate_fraction_T.png'),
            ('mean_ca', 'mean axis ratio c/a', 'flattening of the voids', 'smoothing_mean_ca.png')):
        plot_statistic(rows, redshifts, snapshots, cell_mpc, key, ylabel, name, fname)

    lines = [f"{'z':>7} {'snap':>5} {'sigma':>6} {'N_voids':>8} "
             f"{'<c/a>':>7} {'<e>':>7} {'<p>':>7} {'prolate%':>9} {'T-prol%':>8}"]
    lines.append('-' * len(lines[0]))
    for snap in snapshots:
        z = redshifts.get(snap)
        for sigma in SIGMAS:
            r = rows.get((snap, sigma))
            if r is None:
                continue
            lines.append(f"{z:7.2f} {snap:>5} {sigma:6g} {r['n_voids']:8d} "
                         f"{r['mean_ca']:7.3f} {r['mean_e']:7.3f} "
                         f"{r['mean_p']:7.3f} {r['prolate_frac']:9.1f} {r['prolate_frac_T']:8.1f}")
    table = Path(OUTPUT_DIR) / 'smoothing_comparison.txt'
    table.write_text('\n'.join(lines) + '\n')
    print(f"\nTable written: {table}")
    print(f"Output saved to: {OUTPUT_DIR}/")


if __name__ == '__main__':
    main()
