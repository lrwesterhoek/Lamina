"""The voids of many boxes with different seeds together ('lamina box-set'): how many there are of each size, how far one
box alone is off, and the matter and its flow around them. The error bars are the scatter between the boxes, which one
box cannot show. A set with a partner (the same boxes in another universe) also shows what changes between the two, pair by
pair. This script draws lamina's combined tables, one thing per figure, each as a PNG and a PDF.

  plot_box_set.py --set FOLDER [--out DIR]          every table of the set (FOLDER/combined/, FOLDER/pairs/)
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


# ---------------------------------------------------------------- two sets of the same boxes
def of_pairs(t, streams: bool = False) -> tuple:
    """('14 pairs of 303 Mpc boxes', 'at the growth of redshift 0.00') for a title; 'streams': the pairs that counted theirs."""
    n = int(np.isfinite(t["change_boxes"][number(t, "multi_stream")]).sum()) if streams else int(t["@n_pairs"])
    return (f"{n} pair{'s' if n > 1 else ''} of {t['@box_mpc']:.0f} Mpc boxes",
            ("at the growth of " if t["@match"] == "growth" else "") + style.at_redshift(t["@redshift_with"]))


def universe(name: str) -> str:
    return name.replace("Omega_m", "$\\Omega_m$").replace("sigma_8", "$\\sigma_8$")


def universes(t) -> tuple:
    return universe(t["@model_with"]), universe(t["@model"])


def number(t, name):
    """The row of one of the compared numbers."""
    return [str(n) for n in t["names"]].index(name)


def what_changes(t, path):
    """Every number of the voids: its change from the one universe to the other, with the error of the pairs."""
    streams = np.isfinite(t["change"][number(t, "multi_stream")])            # (else the coarser count of cells)
    rows = [(str(label), v, v - e, v + e) for name, label, v, e in zip(t["names"], t["labels"], t["change"], t["change_err"])
            if np.isfinite(v) and not (streams and str(name).startswith("touched"))]
    return style.changes(rows, "change from {} to {}".format(*universes(t)), path, *of_pairs(t), errors=True) if rows else None


def each_pair(t, path):
    """The change in multi-stream volume of every pair by itself, and that of them all with its error."""
    i = number(t, "multi_stream")
    y, mean, err = t["change_boxes"][i], t["change"][i], t["change_err"][i]
    x, n = np.arange(1, len(y) + 1)[np.isfinite(y)], len(y)
    y = y[np.isfinite(y)]
    if len(y) < 3:
        return None
    fig, ax = style.line_figure()
    style.line(ax, x, y, ls="", label="one pair")
    style.line(ax, [0.5, n + 0.5], [mean, mean], color=style.COLORS[1], marker=None, band=([mean - err] * 2, [mean + err] * 2), label="all pairs")
    style.level(ax, 0)
    ax.set(xlabel="pair of boxes", ylabel="change in multi-stream volume", xlim=(0.5, n + 0.5))
    ax.xaxis.get_major_locator().set_params(integer=True)
    low, high = min(0.0, y.min()), max(0.0, y.max())
    ax.set_ylim(low - 0.08 * (high - low) if low < 0 else 0, high + 0.08 * (high - low) if high > 0 else 0)
    style.few_ticks(ax.yaxis)
    style.percent(ax.yaxis)
    style.legend(ax)
    return style.finish(fig, ax, path, universes(t)[1], *of_pairs(t, streams=True))


def number_of_each_size(t, path):
    """The change in how many voids there are of each size."""
    ok = (t["dn_dlnr_count"] >= MIN_COUNT) & (t["dn_dlnr_count_with"] >= MIN_COUNT) & np.isfinite(t["dn_dlnr_change_err"])
    if ok.sum() < 2:
        return None
    fig, ax = style.line_figure()
    style.line(ax, middles(t)[ok], t["dn_dlnr_change"][ok], err=t["dn_dlnr_change_err"][ok])
    style.level(ax, 0)
    ax.set(xscale="log", xlabel="radius of the void [Mpc]", ylabel="change in the number of voids")
    style.log_ticks(ax.xaxis)
    style.few_ticks(ax.yaxis)
    style.percent(ax.yaxis)
    return style.finish(fig, ax, path, universes(t)[1], *of_pairs(t))


def streams_around(t, path):
    """The multi-stream share of the volume around the voids of every size, in both universes."""
    if "multi_stream" not in t:
        return None
    fig, ax = style.line_figure()
    top = 0.0
    for key, color, name in zip(("multi_stream_with", "multi_stream"), style.COLORS, universes(t)):
        y, e = t[key], np.nan_to_num(t[key + "_err"])
        style.line(ax, t["multi_stream_bins"], y, color=color, marker=None, band=(y - e, y + e), label=name)
        top = max(top, float(np.nanmax(y + e)))
    style.from_zero(ax, top, percent=True)
    ax.set(xlabel="distance from the centre [radii of the void]", ylabel="multi-stream share of the volume", xlim=(0, None))
    return style.finish(fig, ax, path, *of_pairs(t, streams=True))


def change_around(t, path):
    """The change in that share at every distance."""
    if "multi_stream_change" not in t:
        return None
    y, e = t["multi_stream_change"], t["multi_stream_change_err"]
    ok = np.isfinite(y) & (e < 0.5 * max(np.nanmax(np.abs(y)), 0.01))        # (near the centre there is little of it)
    if ok.sum() < 3:
        return None
    fig, ax = style.line_figure()
    style.line(ax, t["multi_stream_bins"][ok], y[ok], err=e[ok])
    style.level(ax, 0)
    ax.set(xlabel="distance from the centre [radii of the void]", ylabel="change in multi-stream volume", xlim=(0, None))
    style.few_ticks(ax.yaxis)
    style.percent(ax.yaxis)
    return style.finish(fig, ax, path, universes(t)[1], *of_pairs(t, streams=True))


PAIR_FIGURES = (("what_changes", what_changes), ("each_pair", each_pair), ("number_of_each_size", number_of_each_size),
                ("multistream_by_distance", streams_around), ("change_by_distance", change_around))


def draw(table: Path, out: Path) -> list:
    t = lamina.read_table(table)
    pairs = t["@format"].startswith("lamina-box-set-pairs")
    if not pairs and int(t["@n_boxes"]) * float(t["@voids_mean"]) < MIN_COUNT:
        print(f"    {table.name}: too few voids to draw")
    drawn = []
    for name, f in PAIR_FIGURES if pairs else FIGURES:
        path = out / f"box_set_{table.stem}_{name}.png"
        if f(t, path) is None:
            style.remove_figure(path)             # (an earlier run's, from another table)
        else:
            drawn.append(path)
            print(path)
    return drawn


def main(argv=None):
    p = new_parser(description="The voids of a box set.")
    p.add_argument("--set", dest="folder", help="the folder of the set")
    p.add_argument("--table", nargs="+", help="its tables (.h5) instead")
    add_out_arg(p)
    a = p.parse_args(argv)
    if bool(a.folder) == bool(a.table):
        p.error("give --set FOLDER or --table FILE")
    tables = [Path(x) for x in a.table] if a.table else [
        f for part in ("combined", "pairs") for f in sorted((Path(a.folder).expanduser() / part).glob("*.h5"))]
    if not tables:
        p.error(f"no combined tables in {a.folder}/combined: finish a box first")
    style.apply()
    of = Path(a.folder).expanduser().resolve().name if a.folder else ""
    out = (Path(a.out) if a.out else Path(config.figures_path("box_set")) / of).expanduser()
    for t in tables:
        draw(t, out)


if __name__ == "__main__":
    main()
