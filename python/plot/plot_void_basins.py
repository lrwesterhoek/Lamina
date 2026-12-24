"""What becomes of a snapshot's voids: how many merge into a neighbour or are crushed, which ones (by their size, by how low
their walls are, and by how dense their surroundings are), and the same slab of the universe at every time. 'lamina basins'
cuts each snapshot into basins and follows the voids' matter (src/analysis/tool_basins.cc); this script draws its table, one
thing per figure, each as a PNG and a PDF, and keeps the table beside them.

  plot_void_basins.py --sim twin300 --snaps 8 9 10 11 [--smooth-mpc 5.9] [--beside TNG300-3-Dark]
  plot_void_basins.py FOLDER/snapdir_008 FOLDER/snapdir_011 --out DIR
  plot_void_basins.py --table basins.h5 [--beside-table other.h5] --out DIR"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import add_estimator_arg, add_out_arg, add_snaps_arg, new_parser, snapshot_ladder, use_data_root

MERGED, CRUSHED, GONE = 0, 1, 2                       # the columns of lamina's shares
DENSITY = LogNorm(0.1, 30)                            # one density scale for every map


class Fates:
    """One table: the snapshot whose voids are followed, and the later ones in order."""

    def __init__(self, t, name=""):
        self.t, self.name = t, name
        self.a, self.age, self.ref = t["a"], t["age_gyr"], int(t["@ref"])
        self.later = [int(i) for i in np.argsort(self.a) if self.a[i] > self.a[self.ref] * (1 + 1e-6)]

    def today(self, i) -> bool:
        return abs(1 / self.a[i] - 1) < 5e-3

    def when(self, i, word="at") -> str:
        """'today' for a snapshot of redshift 0 ('by today'), 'at redshift 1' before it, 'at an age of 41 Gyr' after it."""
        z = 1 / self.a[i] - 1
        if self.today(i):
            return "today" if word == "at" else f"{word} today"
        return f"{word} redshift {z:.2g}" if z > 0 else f"{word} an age of {self.age[i]:.0f} Gyr"

    def shares(self, i, by, kind):
        """(value and error) per bin, or of all voids for by = ''."""
        key = f"snap{i}_share" + (f"_by_{by}" if by else "")
        return self.t[key][:, kind], self.t[key + "_err"][:, kind]


def _gone(ax, tables, xs, kinds, top=0.0):
    """One line per table: kinds(f) gives the shares and errors, xs(f) the x values; the y axis then runs from 0."""
    for f, color in zip(tables, style.COLORS):
        y, e = kinds(f)
        style.line(ax, xs(f), y, err=e, color=color, label=f.name if len(tables) > 1 else None)
        top = max(top, np.max(y + e))
    style.from_zero(ax, top, percent=True)


def over_time(tables, out):
    """The share of the voids that are gone against the age of the universe."""
    fig, ax = style.line_figure()
    _gone(ax, tables, lambda f: f.age[[f.ref] + f.later],
          lambda f: np.array([(0., 0.)] + [[v[0] for v in f.shares(k, "", GONE)] for k in f.later]).T)
    f = tables[0]
    style.few_ticks(ax.xaxis)
    if f.today(f.ref):
        ticks = [t for t in ax.get_xticks() if f.age[f.ref] * 1.15 < t <= f.age[f.later[-1]] * 1.02]
        ax.set_xticks([f.age[f.ref], *ticks], ["today", *(f"{t:g}" for t in ticks)])
    ax.set(xlabel="age of the universe [Gyr]", ylabel=f"voids {f.when(f.ref, 'of')} that are gone")
    return style.finish(fig, ax, out / "voids_gone_over_time.png", "what becomes of the voids", _sim(tables))


def by_size(tables, out):
    """The share that is gone at the last snapshot against the size of the void."""
    fig, ax = style.line_figure()
    _gone(ax, tables, lambda f: f.t["size_bin_median"], lambda f: f.shares(f.later[-1], "size", GONE))
    f = tables[0]
    style.few_ticks(ax.xaxis)
    ax.set(xlabel=f"radius of the void {f.when(f.ref)} [Mpc]", ylabel=f"voids gone {f.when(f.later[-1], 'by')}")
    return style.finish(fig, ax, out / "voids_gone_by_size.png", "what becomes of the voids", _sim(tables))


def by_wall(tables, out):
    """The share that is gone at the last snapshot against how much denser than its centre the void's lowest wall is."""
    fig, ax = style.line_figure()
    _gone(ax, tables, lambda f: 100 * f.t["wall_bin_median"], lambda f: f.shares(f.later[-1], "wall", GONE))
    f = tables[0]
    ax.set_xscale("log")
    style.log_ticks(ax.xaxis)
    ax.set(xlabel=f"density of the wall above the centre's {f.when(f.ref)} [%]", ylabel=f"voids gone {f.when(f.later[-1], 'by')}")
    return style.finish(fig, ax, out / "voids_gone_by_wall.png", "what becomes of the voids", _sim(tables))


def by_surroundings(f, out):
    """Merged and crushed against how dense the wider surroundings of the void are."""
    fig, ax = style.line_figure()
    top = 0
    for kind, color, name in ((MERGED, style.COLORS[0], "merged"), (CRUSHED, style.COLORS[1], "crushed")):
        y, e = f.shares(f.later[-1], "surroundings", kind)
        style.line(ax, f.t["surroundings_bin_median"], y, err=e, color=color, label=name)
        top = max(top, np.max(y + e))
    style.from_zero(ax, top, percent=True)
    style.few_ticks(ax.xaxis)
    ax.set(xlabel=f"density contrast around the void {f.when(f.ref)}", ylabel=f"voids lost {f.when(f.later[-1], 'by')}")
    return style.finish(fig, ax, out / "voids_merged_or_crushed.png", "what becomes of the voids", f.name)


def maps(f, out):
    """The slab at every time, and once more at the first with the outlines of the voids that will be gone."""
    t, box = f.t, float(f.t["@box_mpc"])

    def slab(i, name, heading, over=None):
        return style.slice_map(np.asarray(t[f"snap{i}_map"]).T, box, 0, "density", out / f"{name}.png", norm=DENSITY, name=heading,
                               run=" · ".join(w for w in (f.name, f.when(i).removeprefix("at ")) if w), over=over)

    done = []
    for i in [f.ref] + f.later:
        when = "today" if f.today(i) else f"z{1 / f.a[i] - 1:.2g}" if f.a[i] < 1 else f"{f.age[i]:.0f}Gyr"
        done.append(slab(i, f"universe_{when}", "density ρ/ρ̄"))
    if f.later:
        cls = t[f"snap{f.later[-1]}_cls"]
        gone = [v for v in np.unique(t["map_basin"]) if v >= 0 and t["delta"][v] < 0 and cls[v] in (2, 3)]

        def outlines(ax):
            for v in gone:
                style.outline(ax, t["map_basin"] == v, box, 0.25 * float(t["@sigma_mpc"]))
        done.append(slab(f.ref, "voids_that_will_go", "voids that will go", outlines))
    return done


def _sim(tables) -> str:
    """The simulation for a title; with two, the legend names them."""
    return tables[0].name if len(tables) == 1 else ""


def draw(tables, out) -> list:
    """Every figure the tables hold, into the folder 'out'; their names. tables[0] is the main one, a second goes beside it."""
    f = tables[0]
    done = []
    if f.later and int(f.t["@n_voids"]):
        done = [over_time(tables, out), by_size(tables, out), by_surroundings(f, out)]
        if all("wall_bin_median" in g.t for g in tables) and any(np.any(g.t["wall_bin_median"] > 0) for g in tables):
            done.insert(2, by_wall(tables, out))
        else:                                         # one void in the box, or a table from before the walls were in it
            style.remove_figure(out / "voids_gone_by_wall.png")
    return done + maps(f, out)


def main(argv=None):
    p = new_parser(description="How many voids have merged or been crushed, by size and surroundings.")
    p.add_argument("outputs", nargs="*", type=Path, help="snapshot folders or grid sets of one simulation (instead of --sim)")
    p.add_argument("--data-root", type=Path, default=None, help="the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
    p.add_argument("--sim", default=None, help="the simulation")
    add_snaps_arg(p, nargs="+", help="its snapshots (default: every one with grids)")
    add_estimator_arg(p)
    p.add_argument("--prefix", default=None, help="another output prefix of the grids, such as ps_mw")
    p.add_argument("--ref-snap", type=int, default=-1, help="the snapshot the voids are of (default: the first)")
    p.add_argument("--smooth-mpc", type=float, default=0.0, metavar="MPC", help="smoothing in Mpc (default: automatic)")
    p.add_argument("--beside", default="", metavar="SIM", help="a second simulation, in the same figures")
    p.add_argument("--table", type=Path, help="draw this table instead of measuring")
    p.add_argument("--beside-table", type=Path, help="the second simulation's table")
    p.add_argument("--labels", nargs=2, default=None, metavar=("A", "B"), help="their names in the figures")
    add_out_arg(p, default_text="void_basins/<sim> under the figures folder")
    args = p.parse_args(argv)
    if not (args.table or args.outputs or args.sim):
        p.error("give --sim, two or more outputs, or --table")
    use_data_root(args.data_root)
    out = (args.out or Path(config.figures_path("void_basins")) / (args.sim or "")).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    def measure(sim, outputs, name):
        if not outputs:
            snaps = args.snaps or [s for s in snapshot_ladder(sim) if lamina.has_grids(sim, s, args.method, args.prefix)]
            sets = [lamina.output_args(sim, s, args.method, args.prefix) for s in snaps]
            outputs, extra = [s[0] for s in sets], sets[0][1:] if sets else []
        else:
            extra = ["--estimator", args.method] if args.method != "auto" else []
        opts = extra + (["--smooth-mpc", args.smooth_mpc] if args.smooth_mpc > 0 else [])
        opts += ["--ref-snap", f"{args.ref_snap:03d}"] if args.ref_snap >= 0 else []
        path = out / f"{name}.h5"
        try:
            lamina.run("basins", *outputs, "-o", path, *opts)
        except RuntimeError as e:
            raise SystemExit(str(e))
        return path

    table = args.table or measure(args.sim, args.outputs, "void_basins")
    other = args.beside_table or (measure(args.beside, [], "void_basins_beside") if args.beside else None)
    names = args.labels or [args.sim or "", args.beside]
    tables = [Fates(lamina.read_table(q), n) for q, n in zip((table, other), names) if q]
    style.apply()
    done = draw(tables, out)
    f = tables[0]
    for i in f.later:
        s = f.t[f"snap{i}_share"][0]
        print(f"    {f.when(i)}: of {int(f.t['@n_voids'])} voids {100 * s[MERGED]:.1f}% merged, {100 * s[CRUSHED]:.1f}% crushed")
    print(f"    {len(done)} figure(s) under {out}")


if __name__ == "__main__":
    main()
