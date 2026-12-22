"""The voids of many boxes with different seeds together ('lamina box-set'): how many there are of each size, how far one
box alone is off, and the matter and its flow around them. The error bars are the scatter between the boxes, which one
box cannot show. This script draws lamina's combined tables, one thing per figure, each as a PNG and a PDF.

  plot_box_set.py --set FOLDER [--out DIR]          every table of the set (FOLDER/combined/)
  plot_box_set.py --table FOLDER/combined/z0.00_s5.91.h5 --out DIR"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import add_out_arg, new_parser

MIN_COUNT = 10                      # voids a size bin needs for a point
RHO_BAR = 1.0


def of_boxes(t) -> str:
    """'8 boxes of 303 Mpc' for a title."""
    n = int(t["@n_boxes"])
    return f"{n} box{'es' if n > 1 else ''} of {t['@box_mpc']:.0f} Mpc"


def middles(t):
    return np.sqrt(t["edges_mpc"][:-1] * t["edges_mpc"][1:])


def _counts(t, path, key, heading, theory=False):
    """dn/dlnR of the boxes: their mean, with its error from their scatter (one box: Poisson's)."""
    y, ok = t[key], t[key + "_count"] >= MIN_COUNT
    if not ok.any():
        return None
    fig, ax = style.line_figure()
    x = middles(t)
    err = np.where(np.isfinite(t[key + "_err"]), t[key + "_err"], t[key + "_poisson"])
    style.line(ax, x[ok], y[ok], err=(np.minimum(err, 0.9 * y)[ok], err[ok]), label="the boxes")     # (a logarithmic axis)
    if theory:
        r, th = t["sf_theory_r_mpc"], t["sf_theory_dn_dlnr"]
        near = (r > x[ok].min() * 0.8) & (r < x[ok].max() * 1.25) & (th > 0.02 * y[ok].min())
        ax.plot(r[near], th[near], color=style.MUTED, lw=1.2, ls="--", label="linear theory")
    ax.set(xscale="log", yscale="log", xlabel="radius of the void [Mpc]", ylabel="voids per Mpc³ and ln R")
    style.log_ticks(ax.xaxis)
    style.log_ticks(ax.yaxis, plain=False)
    style.legend(ax)
    return style.finish(fig, ax, path, heading, of_boxes(t), style.at_redshift(t["@redshift"]))


def size_function(t, path):
    """How many voids there are of each size."""
    return _counts(t, path, "dn_dlnr", "voids of each size")


def against_theory(t, path):
    """The voids by the radius inside which the density is a fifth of the mean, as linear theory counts them."""
    if "sf_theory_dn_dlnr" not in t:
        return None
    return _counts(t, path, "sf_dn_dlnr", "voids against linear theory", theory=True)


def one_box(t, path):
    """How far one box alone is off, and how far the whole set, against the size of the void."""
    if t["@n_boxes"] < 3:
        return None
    ok = (t["dn_dlnr_count"] >= MIN_COUNT) & (t["dn_dlnr"] > 0)
    if not ok.any():
        return None
    fig, ax = style.line_figure()
    x, y = middles(t)[ok], t["dn_dlnr"][ok]
    style.line(ax, x, t["dn_dlnr_scatter"][ok] / y, label="one box")
    style.line(ax, x, t["dn_dlnr_err"][ok] / y, label=f"all {int(t['@n_boxes'])} boxes")
    ax.set(xscale="log", xlabel="radius of the void [Mpc]", ylabel="error of the number of voids")
    style.log_ticks(ax.xaxis)
    style.from_zero(ax, float(np.nanmax(t["dn_dlnr_scatter"][ok] / y)), percent=True)
    style.legend(ax)
    return style.finish(fig, ax, path, "what more boxes gain", of_boxes(t), style.at_redshift(t["@redshift"]))


def size_bins(t):
    """(row, colour, label) of every size bin of the profiles with enough voids, small to large."""
    e, n = t["profile_edges"], t["profile_count"]
    rows = [i for i in range(len(n)) if n[i] >= MIN_COUNT]
    return [(i, c, f"{e[i]:.0f} to {e[i + 1]:.0f} Mpc") for i, c in zip(rows, style.shades(max(len(rows), 1)))]


def profile(t, path):
    """The density around the voids, for each range of sizes."""
    rows = size_bins(t)
    if not rows:
        return None
    fig, ax = style.line_figure()
    for i, c, label in rows:
        style.line(ax, t["bins"], t["density"][i], err=t["density_err"][i], color=c, marker=None, label=label)
    style.level(ax, RHO_BAR)
    ax.set(xlabel="distance from the centre [radii of the void]", ylabel="density ρ/ρ̄", xlim=(0, None))
    style.from_zero(ax, float(np.nanmax(t["density"][[i for i, _, _ in rows]])))
    style.legend(ax, title="radius of the void")
    return style.finish(fig, ax, path, "density around the voids", of_boxes(t), style.at_redshift(t["@redshift"]))


def flow(t, path):
    """The matter streaming out of the voids, for each range of sizes, and what linear theory makes of their density."""
    rows = size_bins(t)
    if not rows or "v_r" not in t:
        return None
    fig, ax = style.line_figure()
    for i, c, label in rows:
        style.line(ax, t["bins"], t["v_r"][i], err=t["v_r_err"][i], color=c, marker=None, label=label)
        ax.plot(t["bins"], t["v_r_linear"][i], color=c, lw=1.2, ls="--")
    style.level(ax, 0)
    style.dashed(ax, "linear theory")
    ax.set(xlabel="distance from the centre [radii of the void]", ylabel="outflow velocity [km/s]", xlim=(0, None))
    style.few_ticks(ax.yaxis)
    style.legend(ax, title="radius of the void")
    return style.finish(fig, ax, path, "outflow from the voids", of_boxes(t), style.at_redshift(t["@redshift"]))


FIGURES = (("size_function", size_function), ("against_theory", against_theory), ("one_box", one_box), ("density", profile), ("outflow", flow))


def draw(table: Path, out: Path) -> list:
    t = lamina.read_table(table)
    if int(t["@n_boxes"]) * float(t["@voids_mean"]) < MIN_COUNT:
        print(f"    {table.name}: too few voids to draw")
    drawn = []
    for name, f in FIGURES:
        path = out / f"box_set_{table.stem}_{name}.png"
        if f(t, path) is None:
            style.remove_figure(path)             # (an earlier run's, from another table)
        else:
            drawn.append(path)
            print(path)
    return drawn


def main(argv=None):
    p = new_parser(description="The voids of a set of boxes with different seeds (lamina box-set), one figure per question.")
    p.add_argument("--set", dest="folder", help="the folder of a set made with 'lamina box-set'")
    p.add_argument("--table", nargs="+", help="its combined tables themselves (.h5)")
    add_out_arg(p)
    a = p.parse_args(argv)
    if bool(a.folder) == bool(a.table):
        p.error("give --set FOLDER or --table FILE")
    tables = [Path(x) for x in a.table] if a.table else sorted((Path(a.folder).expanduser() / "combined").glob("*.h5"))
    if not tables:
        p.error(f"no combined tables in {a.folder}/combined (lamina box-set writes them once a box is done)")
    style.apply()
    of = Path(a.folder).expanduser().resolve().name if a.folder else ""
    out = (Path(a.out) if a.out else Path(config.figures_path("box_set")) / of).expanduser()
    for t in tables:
        draw(t, out)


if __name__ == "__main__":
    main()
