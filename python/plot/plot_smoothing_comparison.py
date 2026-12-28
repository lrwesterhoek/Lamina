"""Void-catalog robustness against the Gaussian smoothing scale: 5, 10 and 20 cells of a 512^3 grid of the box, the same
lengths in Mpc on every grid, the minima found in the analyses' window."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path


from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina
from dtfelib.cli import add_series_arg, end_series, grids_read, make_parser, no_grids, use_snaps

style.apply()

OUTPUT_DIR = config.figures_path('smoothing_comparison', config.SIMULATION)

SIGMAS = list(config.SMOOTHING_COMPARISON_SIGMAS)

# the statistics drawn, as 'lamina shapes' attributes (valid voids: 0 <= c/a <= b/a <= 1; e >= 0, |p| <= e)
STATS = {'n_voids': '@n_voids', 'mean_ca': '@mean_ca', 'mean_e': '@mean_e', 'mean_p': '@mean_p',
         'prolate_frac': '@prolate_p', 'prolate_frac_T': '@prolate_T'}


def shapes_for(snapshot, args, outcomes, **at):
    """The 'lamina shapes' table of one snapshot, of this process's catalogue or of another smoothing's (at: sigma_mpc and
    footprint); None, with the reason said, without one. 'outcomes' gets True, None (left out) or False (failed)."""
    try:
        t = lamina.shapes_of(args.sim, snapshot, args.method or 'auto', args.prefix, args.data_root, say=print, **at)
        outcomes.append(True)
        return t
    except FileNotFoundError:
        print(f"    {no_grids(args.method)}, left out")
        outcomes.append(None)
    except Exception as e:
        print(f"    FAILED: {e}")
        outcomes.append(False)
    return None


def length_of(t):
    """The smoothing length of a table's catalogue in Mpc ('@sigma_mpc' counts one below a cell as a cell)."""
    return t['@sigma_cells'] * t['@cell_mpc']


def plot_statistic(rows, redshifts, snapshots, analyses_mpc, key, ylabel, name, fname):
    fig, ax = style.line_figure()
    for snap, color in zip(snapshots, style.shades(len(snapshots))):
        pts = [(rows[(snap, s)]['sigma_mpc'], rows[(snap, s)][key]) for s in SIGMAS if (snap, s) in rows]
        if pts:
            style.line(ax, *zip(*pts), color=color, label=style.at_redshift(redshifts[snap]))
    style.level(ax, x=analyses_mpc, label='the analyses')
    ax.set(xlabel='smoothing length σ [Mpc]', ylabel=ylabel)
    if key == 'n_voids':
        ax.set_yscale('log')
    style.legend(ax)
    style.title(ax, name)
    style.save_figure(fig, Path(OUTPUT_DIR) / fname)


def main():
    # For this series script --snap restricts the run to ONE snapshot; the default
    # (no --snap) keeps the original behavior of processing the panel snapshots.
    parser = make_parser("Void statistics against the smoothing length.", snap_default=None,
                         snap_help="only this snapshot (default: a few over redshift)")
    add_series_arg(parser)
    args = parser.parse_args()
    use_snaps(args)
    global OUTPUT_DIR
    snapshots = [f"{args.snap:03d}"] if args.snap is not None else list(config.PANEL_SNAPSHOTS)
    OUTPUT_DIR = config.figures_path('smoothing_comparison', args.sim, grids_read(args, snapshots))

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    rows = {}
    outcomes = []                       # of each (snapshot, smoothing)
    redshifts = {}
    analyses_mpc = None
    prolate_cut = 0.05
    for snap in snapshots:
        z_cfg = config.get_redshift(snap)
        z_cfg = float('nan') if z_cfg is None else z_cfg
        print(f"  snapshot {snap} (z={z_cfg:.2f}), the analyses' smoothing")
        own = shapes_for(snap, args, outcomes)
        if own is None:
            continue
        analyses_mpc, redshifts[snap], prolate_cut = length_of(own), own['@redshift'], own['@prolate_cut']
        for sigma in SIGMAS:
            print(f"  snapshot {snap} (z={z_cfg:.2f}), smoothed over {sigma:g} cells of a {config.FIELD_RESOLUTION}^3 grid")
            t = own if sigma == config.SMOOTHING_SIGMA_CELLS else \
                shapes_for(snap, args, outcomes, sigma_mpc=sigma * config.CELL_SIZE, footprint=own['@footprint'])
            if t is None:
                continue
            rows[(snap, sigma)] = {'sigma_mpc': length_of(t), **{k: t[a] for k, a in STATS.items()}}
            print(f"    {rows[(snap, sigma)]['n_voids']} voids, mean e {rows[(snap, sigma)]['mean_e']:.3f}, "
                  f"mean p {rows[(snap, sigma)]['mean_p']:.3f}")

    if not rows:
        print("nothing to draw")
        end_series(outcomes, args, snapshots)
        return

    for key, ylabel, name, fname in (
            ('n_voids', 'number of voids', 'voids found', 'smoothing_n_voids.png'),
            ('mean_e', 'mean ellipticity e', 'ellipticity of the voids', 'smoothing_mean_e.png'),
            ('mean_p', 'mean prolateness p', 'prolateness of the voids', 'smoothing_mean_p.png'),
            ('prolate_frac', f'fraction with p < −{prolate_cut:g} [%]', 'prolate voids, by p', 'smoothing_prolate_fraction.png'),
            ('prolate_frac_T', 'fraction with T > 2/3 [%]', 'prolate voids, by their axes', 'smoothing_prolate_fraction_T.png'),
            ('mean_ca', 'mean axis ratio c/a', 'flattening of the voids', 'smoothing_mean_ca.png')):
        plot_statistic(rows, redshifts, snapshots, analyses_mpc, key, ylabel, name, fname)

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
    print(f"Output saved to: {OUTPUT_DIR}/")
    end_series(outcomes, args, snapshots)


if __name__ == '__main__':
    main()
