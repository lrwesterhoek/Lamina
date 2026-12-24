"""Void, wall, filament or halo from how the matter has folded (ORIGAMI, Falck, Neyrinck & Szalay 2012): a slice of the classes,
their shares of the mass and of the volume, and, with the void catalogue, what the voids are made of from their centres out.
'lamina fold-class' measures everything (src/analysis/tool_foldclass.cc); this script draws its table, one thing per figure, each
as a PNG and a PDF, and keeps the table beside them.

  plot_fold_class.py --output grids/ps_output [--voids] [--out DIR]
  plot_fold_class.py --table fold_class.h5 [--out DIR]"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import new_parser

SHADES = style.shades(4)                              # in the order of the classes: 0 to 3 crossed axes
TITLE = "how matter has folded"


def class_map(t, out):
    """The middle slice, each cell the class of the particle nearest to it."""
    m, box = np.asarray(t["class_slice"]).T, float(t.get("@box_mpc", 0)) or float(len(t["class_slice"]))
    fig, ax = style.map_figure()
    shown = ax.imshow(m, origin="lower", extent=(0, box, 0, box), cmap=ListedColormap(SHADES), norm=BoundaryNorm(np.arange(5) - 0.5, 4),
                      interpolation="none")
    bar = fig.colorbar(shown, ax=ax, ticks=range(4), fraction=0.046, pad=0.04)
    bar.set_ticklabels(t["@class_names"])
    bar.ax.tick_params(length=0)
    style.slice_axes(ax, 2, box)
    return style.finish(fig, ax, out / "fold_classes.png", TITLE, style.at_redshift(t.get("@redshift")), dpi=style.map_dpi(ax, len(m)))


def shares(t, out):
    """Each class's share of the matter and of the space."""
    fig, ax = style.line_figure()
    for key, label, color, side in (("mass_fraction", "of the mass", style.COLORS[0], -1), ("volume_fraction", "of the volume", style.COLORS[1], 1)):
        x = np.arange(4) + 0.2 * side
        ax.bar(x, t[key], 0.38, color=color, label=label)
        for a, v in zip(x, t[key]):
            ax.annotate(f"{100 * v:.2g}%" if v < 0.1 else f"{100 * v:.0f}%", (a, v), (0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(4), t["@class_names"])
    ax.tick_params(axis="x", length=0)
    style.from_zero(ax, 1.08 * max(np.max(t["mass_fraction"]), np.max(t["volume_fraction"])), percent=True)
    ax.set_ylabel("share")
    return style.finish(fig, ax, out / "shares.png", TITLE, style.at_redshift(t.get("@redshift")))


def in_voids(t, out):
    """The share of the volume of each class against the distance from the voids' centres, the mean of the voids."""
    fig, ax = style.line_figure()
    x = t["profile_x"]
    for k, name in enumerate(t["@class_names"]):
        style.line(ax, x, t["profile_mean"][k], color=SHADES[k], label=name, band=(t["profile_lo"][k], t["profile_hi"][k]))
    style.from_zero(ax, 1.0, percent=True)
    ax.set(xlim=(0, float(np.max(x)) * 1.02), xlabel="distance from the void's centre / $R_v$", ylabel="share of the volume")
    return style.finish(fig, ax, out / "in_voids.png", f"{int(t['@voids_stacked'])} voids", style.at_redshift(t.get("@redshift")))


def main(argv=None):
    p = new_parser(description="Void, wall, filament or halo from how the matter has folded (lamina fold-class), one figure per question.")
    p.add_argument("--output", type=Path, help="the PS-DTFE output: its grids' path before '.a_den'")
    p.add_argument("--voids", action="store_true", help="also the classes in and around its voids")
    p.add_argument("--snapshot", type=Path, help="the snapshot, where the output's own is not found")
    p.add_argument("--ics", type=Path, help="its initial positions, likewise")
    p.add_argument("--table", type=Path, help="draw this table instead of measuring")
    p.add_argument("--out", type=Path, default=None, help="folder for the figures and the table")
    args = p.parse_args(argv)
    if not (args.output or args.table):
        p.error("give --output or --table")
    out = (args.out or Path(config.figures_path("fold_class"))).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    table = args.table
    if not table:
        table = out / "fold_class.h5"
        opts = [x for name in ("snapshot", "ics") if getattr(args, name) for x in ("--" + name, getattr(args, name))]
        try:
            lamina.run("fold-class", args.output, "-o", table, *opts, *(["--voids"] if args.voids else []))
        except RuntimeError as e:
            raise SystemExit(f"plot_fold_class: {e}")
    t = lamina.read_table(table)
    style.apply()
    done = []
    if "class_slice" in t:
        done += [class_map(t, out), shares(t, out)]
    if int(t.get("@voids_stacked", 0)):
        done.append(in_voids(t, out))
    print(f"    {', '.join(done) or 'nothing to draw'} (.png and .pdf) under {out}")


if __name__ == "__main__":
    main()
