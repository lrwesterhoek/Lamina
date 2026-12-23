"""The same voids in two runs of one box: two ways to make the grids (curved against standard cells), or two universes that
started from the same field (without dark energy, with it). How much of the voids is multi-stream, how their shape
evolves, how much every measure of the same void differs, and one void in both. 'lamina convergence --pair' finds, matches
and measures the voids (src/analysis/tool_convergence.cc); this script draws its tables, one thing per figure, each as a
PNG and a PDF, and keeps the tables beside them.

  plot_void_pairs.py --sim twin300 --snaps 4 6 8 --other-prefix ps_curved --labels "standard cells" "curved cells"
  plot_void_pairs.py --sim twin300 --snaps 8 --other twin300-no-dark-energy --other-snaps 1 --smooth-mpc 5.9
  plot_void_pairs.py --ref del_099 del_050 --with quad_099 quad_050 --labels standard curved --out DIR"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

from dtfelib import config, lamina, settings
from dtfelib import figures as style
from dtfelib.cli import add_estimator_arg, add_list_arg, add_out_arg, add_snaps_arg, new_parser, snapdir_path, use_data_root

COLORS = style.COLORS[:2]
DENSITY = LogNorm(0.1, 30)                            # one density scale for every map
CHANGES = (("multi_volume", "multi-stream volume"), ("r_80", "core radius"), ("depth", "central depth"), ("r_eff", "ellipsoid size"),
           ("c_a", "axis ratio c/a"), ("r_v", "void radius"))


def _both(ax, x, t, value, error, keys, labels, band=False) -> float:
    """One line per run, 'value' and 'error' the keys with {} for the run's own; the highest point with its error."""
    top = 0.0
    for key, color, name in zip(keys, COLORS, labels):
        y, e = t(value.format(key)), t(error.format(key))
        style.line(ax, x, y, color=color, label=name, **(dict(marker=None, band=(y - e, y + e)) if band else dict(err=e)))
        top = max(top, np.nanmax(y + e))
    return top


def multistream(ts, labels, out):
    """The multi-stream share of the voids' volume against redshift, in both runs."""
    if len(ts) < 2 or any(f"@multi_in_rv_mean_{k}" not in t for t in ts for k in ("ref", "pair")):
        return None
    fig, ax = style.line_figure()
    z = np.array([t["@redshift"] for t in ts])
    top = _both(ax, 1 + z, lambda k: np.array([t[k] for t in ts]), "@multi_in_rv_mean_{}", "@multi_in_rv_err_{}", ("ref", "pair"), labels)
    style.redshift_axis(ax, z)
    style.from_zero(ax, top, percent=True)
    ax.set_ylabel("multi-stream volume in the voids")
    return style.finish(fig, ax, out / "multistream_in_voids.png", "the same voids twice")


def shape(ts, labels, out):
    """The mean shortest over longest axis of the same voids against redshift, in both runs."""
    if len(ts) < 2:
        return None
    fig, ax = style.line_figure()
    z = np.array([t["@redshift"] for t in ts])
    _both(ax, 1 + z, lambda k: np.array([t[k] for t in ts]), "@c_a_mean_{}", "@c_a_err_{}", ("ref", "test"), labels)
    style.redshift_axis(ax, z)
    ax.set(ylim=(0, 1), ylabel="axis ratio c/a of the voids")
    return style.finish(fig, ax, out / "void_shape.png", "the same voids twice")


def profile(t, labels, out):
    """The multi-stream share of the volume against the distance from the void's centre."""
    if any(f"multi_profile_{k}" not in t or not np.isfinite(t[f"multi_profile_{k}"]).any() for k in ("ref", "pair")):
        return None
    fig, ax = style.line_figure()
    top = _both(ax, t["multi_profile_r"], lambda k: t[k], "multi_profile_{}", "multi_profile_err_{}", ("ref", "pair"), labels, band=True)
    style.from_zero(ax, top, percent=True)
    ax.set(xlim=(0, 2), xlabel="distance from the centre r/$R_v$", ylabel="multi-stream share of the volume")
    return style.finish(fig, ax, out / "multistream_by_distance.png", "the same voids twice", style.at_redshift(t["@redshift"]))


def what_changes(t, labels, out):
    """The typical change of every measure of the same voids, from the first run to the second."""
    have = {str(n): row for n, row in zip(t["change_names"], t["change"])}
    rows = [(name, *have[k]) for k, name in CHANGES if k in have and np.isfinite(have[k][0])]
    return style.changes(rows, f"change from {labels[0]} to {labels[1]}", out / "what_changes.png", "the same voids twice",
                         style.at_redshift(t["@redshift"])) if rows else None


def one_void(t, labels, out):
    """One void in both runs: the density around it, and where that is multi-stream; dashed: its radius."""
    if "map_density_ref" not in t:
        return []
    done = []
    width, radius = 2 * float(t["@map_half_mpc"]), float(t["@map_r_v_mpc"])

    def edge(color):
        return lambda ax: ax.add_patch(Circle((width / 2, width / 2), radius, fill=False, ec=color, lw=1.1, ls=(0, (4, 3))))

    for key, color, label in zip(("ref", "pair"), COLORS, labels):
        name = "_".join("".join(c if c.isalnum() else " " for c in label.lower()).split())
        done.append(style.slice_map(np.asarray(t[f"map_density_{key}"]).T, width, 0, "density", out / f"void_{name}.png", norm=DENSITY,
                                    redshift=t["@redshift"], run=label, over=edge("white")))
        if f"map_multi_{key}" in t:
            done.append(style.region_map(t[f"map_multi_{key}"], width, out / f"void_multistream_{name}.png", "several streams", label,
                                         style.at_redshift(t["@redshift"]), color=color, over=edge(style.MUTED), plane=0))
    return done


def draw(ts, labels, out) -> list:
    """Every figure the tables (one per redshift) hold, into the folder 'out'; their names."""
    ts = sorted(ts, key=lambda t: -t["@redshift"])
    last = ts[-1]
    done = [multistream(ts, labels, out), shape(ts, labels, out), profile(last, labels, out), what_changes(last, labels, out)]
    return [d for d in done if d] + one_void(last, labels, out)


def main(argv=None):
    p = new_parser(description="The same voids in two runs of one box (lamina convergence --pair), one figure per question.")
    p.add_argument("--data-root", type=Path, default=None, help="the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
    p.add_argument("--sim", default=None, help="the first run's simulation")
    add_snaps_arg(p, nargs="+", help="its snapshots, one or more")
    add_estimator_arg(p)
    p.add_argument("--prefix", default=None, help="the first run's grid set, when it is not the usual one")
    p.add_argument("--other", default="", metavar="SIM", help="the second run's simulation (default: the same)")
    p.add_argument("--other-prefix", default="", help="the second run's grid set, such as ps_curved")
    add_list_arg(p, "--other-snaps", kind=int, default=None, metavar="N", help="its snapshots, one for each of --snaps (default: the same)")
    p.add_argument("--ref", nargs="+", type=Path, help="the first run's grid sets themselves (instead of --sim)")
    p.add_argument("--with", dest="other_sets", nargs="+", type=Path, help="the second run's, one for each")
    p.add_argument("--labels", nargs=2, default=None, metavar=("A", "B"), help="the names of the two runs")
    p.add_argument("--smooth-mpc", type=float, default=0.0, metavar="MPC", help="the smoothing length (default: the void catalogue's)")
    p.add_argument("--table", nargs="+", type=Path, help="draw these tables instead of measuring")
    add_out_arg(p, default_text="void_pairs/<sim> under the figures folder")
    args = p.parse_args(argv)
    use_data_root(args.data_root)
    if args.ref:
        pairs = list(zip(args.ref, args.other_sets or []))
        if len(args.other_sets or []) != len(args.ref):
            p.error("--with needs one grid set for each of --ref")
        names = [args.ref[0].name, args.other_sets[0].name]
    elif args.sim and args.snaps:
        if not (args.other or args.other_prefix):
            p.error("give the second run: --other SIM, --other-prefix PREFIX or both")
        there = args.other_snaps or args.snaps
        if len(there) != len(args.snaps):
            p.error("--other-snaps needs one snapshot for each of --snaps")

        def grids(sim, snap, prefix):
            d = snapdir_path(sim, snap)
            return d / prefix.rstrip(".") if prefix else d / "output" if args.method == "dtfe" else lamina.grid_root(d)

        pairs = [(grids(args.sim, a, args.prefix), grids(args.other or args.sim, b, args.other_prefix)) for a, b in zip(args.snaps, there)]
        names = [args.sim, args.other] if args.other else [args.prefix or pairs[0][0].name, args.other_prefix]
    elif args.table:
        pairs, names = [], ["the first run", "the second"]
    else:
        p.error("give --sim and --snaps, --ref and --with, or --table")
    out = (args.out or Path(config.figures_path("void_pairs")) / (args.sim or "")).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tables = list(args.table or [])
    for i, (a, b) in enumerate(pairs):
        opts = (["--smooth-mpc", args.smooth_mpc] if args.smooth_mpc > 0 else []) + ["--gate", settings.void_gate()]
        tables.append(out / (f"void_pairs_{i}.h5" if len(pairs) > 1 else "void_pairs.h5"))
        try:
            lamina.run("convergence", a, "--pair", b, "-o", tables[-1], *opts)
        except RuntimeError as e:
            raise SystemExit(f"plot_void_pairs: {e}")
    style.apply()
    ts = [lamina.read_table(t) for t in tables]
    done = draw(ts, args.labels or names, out)
    print(f"    {', '.join(done)} (.png and .pdf) under {out}")


if __name__ == "__main__":
    main()
