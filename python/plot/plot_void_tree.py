"""Which void lies inside which: a slab of the box with the voids outlined, the walls of one large void and those inside it
as a tree, how many voids stay when those with low walls are left out, how the voids join into one network, and how they
stand out from the particles' noise. 'lamina void-tree' does the work (src/analysis/tool_voidtree.cc); this script draws its
table, one thing per figure, each as a PNG and a PDF, and keeps the table beside them.

  plot_void_tree.py --sim TNG300-3-Dark --snap 99 [--smooth-mpc 5.9]
  plot_void_tree.py FOLDER/snapdir_099 --out DIR
  plot_void_tree.py --table void_tree.h5 --out DIR"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import add_estimator_arg, add_out_arg, new_parser, use_data_root

TITLE = "voids inside voids"
MOST = 40                                             # voids in the tree figure, above which its lines run together


def children_of(t) -> dict:
    """The voids directly inside each void, the lowest wall first."""
    out = {}
    for v in np.argsort(t["wall"], kind="stable"):
        if t["parent"][v] >= 0:
            out.setdefault(int(t["parent"][v]), []).append(int(v))
    return out


def outermost(parent) -> np.ndarray:
    """The void that holds each void and lies inside no other."""
    top = np.where(parent < 0, np.arange(len(parent)), parent)
    while not np.array_equal(top[top], top):
        top = top[top]
    return top


def slab(t, out, *heading):
    """The density with the outlines of the voids that lie inside no other, and fainter those of the voids inside them."""
    box, at, top = float(t["@box_mpc"]), np.asarray(t["map_basin"]), outermost(t["parent"])
    held, smooth = np.where(at >= 0, top[at], -1), 0.25 * float(t["@sigma_mpc"])

    def outlines(ax):
        for v in np.unique(at[(at >= 0) & (t["inside"][held] > 0)]):
            style.outline(ax, at == v, box, smooth, color="#ffffff66")
        for v in np.unique(held[held >= 0]):
            style.outline(ax, held == v, box, smooth)
    return style.slice_map(np.asarray(t["map"]).T, box, 0, "density", out / "voids_inside_voids.png", norm=LogNorm(0.1, 30),
                           name=TITLE, run=heading[0], redshift=float(t["@redshift"]), over=outlines)


def tree(t, out, *heading):
    """The largest void of at most MOST with those inside it: each a line from its centre's density up to its wall's, where
    it joins its parent."""
    kids, size = children_of(t), np.where(t["inside"] < MOST, t["inside"], -1)
    first = int(np.argmax(size))
    fig, ax = style.line_figure()
    place, todo, lines = {}, [first], []
    while todo:                                       # a void, then what joined it: the earliest beside it, so no lines cross
        v = todo.pop()
        place[v] = len(place)
        todo += reversed(kids.get(v, []))
    centre, wall = 1 + t["delta"], 1 + t["wall"]
    for v, x in place.items():
        if v == first:
            top = max([wall[w] for w in kids.get(v, [])] + [centre[v]])
            lines.append(((x, x), (centre[v], top)))
        else:
            lines.append(((x, x, place[int(t["parent"][v])]), (centre[v], wall[v], wall[v])))
    for x, y in lines:
        style.line(ax, x, y, color=style.COLORS[0], marker=None, lw=1.4)
    style.line(ax, list(place.values()), [centre[v] for v in place], color=style.COLORS[0], ls="")
    ax.set(xticks=[], xlabel="voids", ylabel="density ρ/ρ̄")
    return style.finish(fig, ax, out / "void_tree.png", "the voids inside one void", *heading)


def by_wall(t, out, *heading):
    """How many voids stay when those with a lower wall count as part of the one behind it."""
    fig, ax = style.line_figure()
    n = np.asarray(t["cut_voids"], dtype=float)
    ok = n >= 3
    style.line(ax, t["cut_ratio"][ok], n[ok], marker=None)
    ax.set(xscale="log", yscale="log", xlabel="density of the wall over the centre's, at least", ylabel="voids")
    style.log_ticks(ax.xaxis)
    style.log_ticks(ax.yaxis)
    return style.finish(fig, ax, out / "voids_by_wall.png", TITLE, *heading)


def network(t, out, *heading):
    """The share of the box in the largest group of voids joined over walls up to a density."""
    fig, ax = style.line_figure()
    x, y = np.asarray(t["joined_density"]), np.asarray(t["joined_largest_share"])
    last = min(int(np.argmax(y > 0.98)) or len(y) - 1, len(y) - 1)
    style.line(ax, x[:last + 1], y[:last + 1], marker=None)
    style.from_zero(ax, 1.0, percent=True)
    style.few_ticks(ax.xaxis)
    ax.set(xlabel="density of the highest wall ρ/ρ̄", ylabel="box in the largest group of voids", xlim=(0, x[last]))
    return style.finish(fig, ax, out / "voids_join_into_a_network.png", TITLE, *heading)


def noise(t, out, *heading):
    """The voids whose wall stands out by more than so many times the particles' noise, and those of a box of noise alone."""
    fig, ax = style.line_figure()
    x, n, alone = t["noise_level"], np.asarray(t["noise_voids"], dtype=float), np.asarray(t["noise_alone"])
    style.line(ax, x, np.where(n > 0, n, np.nan), marker=None, label="voids of the box")
    style.line(ax, x, np.where(alone >= 0.1, alone, np.nan), marker=None, color=style.MUTED, ls="--", label="of a box of noise alone")
    ax.set(yscale="log", xlabel="wall above the centre, in units of the noise", ylabel="voids")
    style.log_ticks(ax.yaxis)
    return style.finish(fig, ax, out / "voids_above_noise.png", "voids and the particles' noise", *heading)


def draw(t, out, name="") -> list:
    """Every figure the table holds, into the folder 'out'; their names."""
    heading = [name, style.at_redshift(float(t["@redshift"]))]
    done = [slab(t, out, *heading)]
    for wanted, fn, file in ((np.any((t["inside"] > 0) & (t["inside"] < MOST)), tree, "void_tree"),
                             (np.sum(t["cut_voids"] >= 3) >= 2, by_wall, "voids_by_wall"),
                             (True, network, "voids_join_into_a_network"), (len(t["noise_level"]) > 0, noise, "voids_above_noise")):
        if wanted:
            done.append(fn(t, out, *heading))
        else:
            style.remove_figure(out / f"{file}.png")
    return done


def main(argv=None):
    p = new_parser(description="Which void lies inside which (lamina void-tree), one figure per question.")
    p.add_argument("output", nargs="?", type=Path, help="a snapshot folder or grid set (instead of --sim)")
    p.add_argument("--data-root", type=Path, default=None, help="the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
    p.add_argument("--sim", default=None, help="the simulation")
    p.add_argument("--snap", type=int, default=99, help="its snapshot (default 99)")
    add_estimator_arg(p)
    p.add_argument("--prefix", default=None, help="another grid set of the snapshot folder, such as ps_mw")
    p.add_argument("--smooth-mpc", type=float, default=0.0, metavar="MPC", help="the smoothing length (default: the void catalogue's)")
    p.add_argument("--table", type=Path, help="draw this table instead of measuring")
    add_out_arg(p, default_text="void_tree/<sim>/snapNNN under the figures folder")
    args = p.parse_args(argv)
    if not (args.table or args.output or args.sim):
        p.error("give --sim, an output, or --table")
    use_data_root(args.data_root)
    out = (args.out or Path(config.figures_path("void_tree")) / (args.sim or "") / (f"snap{args.snap:03d}" if args.sim else "")).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    table = args.table
    if not table:
        table = out / "void_tree.h5"
        where = lamina.output_args(args.sim, args.snap, args.method, args.prefix) if args.sim else [
            args.output, *(["--estimator", args.method] if args.method != "auto" else [])]
        try:
            lamina.run("void-tree", *where, "-o", table, *(["--smooth-mpc", args.smooth_mpc] if args.smooth_mpc > 0 else []))
        except RuntimeError as e:
            raise SystemExit(f"plot_void_tree: {e}")
    t = lamina.read_table(table)
    style.apply()
    done = draw(t, out, args.sim or "")
    under = t["delta"] < 0
    print(f"    {under.sum()} voids, {(t['parent'][under] >= 0).sum()} inside another; one network over walls of {t['@network_density']:.2f}")
    print(f"    {', '.join(done)} (.png and .pdf) under {out}")


if __name__ == "__main__":
    main()
