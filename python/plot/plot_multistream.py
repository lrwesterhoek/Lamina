"""How much of the volume holds three streams of dark matter or more, counted at points: a slice of the streams, the share in and
around the voids, and for several boxes the share against the spacing of the particles used and against the redshift.
'lamina multistream' measures everything (src/analysis/tool_multistream.cc); this script draws its tables, one thing per figure,
each as a PNG and a PDF.

  plot_multistream.py --output grids/ps_output [--spacing MPC] [--voids] [--out DIR]
  plot_multistream.py --table a.h5 b.h5 c.h5 [--name TNG300 TNG300 TNG100] [--out DIR]     (tables of one --name are one line)"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import new_parser

TITLE = "three streams or more"
UNKNOWN = -2.0                               # (a redshift or a spacing that no table can have)


def look(i):
    """Line i's marker: another one after every round of the colours."""
    return "os^D"[i // len(style.COLORS) % 4]


def file_names(files):
    """The files' names, with as much of their folders as tells all of them apart, and without their ending where that does."""
    files = [f.resolve() for f in files]
    for parts in range(1, max(len(f.parts) for f in files) + 1):
        names = ["/".join(f.parts[-parts:]) for f in files]
        if len(set(names)) == len(set(files)):
            break
    short = [n.removesuffix(".hdf5").removesuffix(".h5") for n in names]
    return short if len(set(short)) == len(set(names)) else names


def told_apart(tables, names):
    """The names, with the redshift and the spacing where one is there more than once."""
    return [name if names.count(name) == 1 else ", ".join(filter(None, (name, style.at_redshift(t.get("@redshift")), f"{t['@spacing_mpc']:.3g} Mpc")))
            for t, name in zip(tables, names)]


def streams_map(t, name, out):
    """The middle slice: the streams at each point."""
    m, box = np.asarray(t["streams_slice"]).T, float(t["@box_mpc"])
    names = ["1", "3", "5", "7 and more"]
    fig, ax = style.map_figure()
    shown = ax.imshow(np.clip(m // 2, 0, 3), origin="lower", extent=(0, box, 0, box), cmap=ListedColormap(style.shades(4)), norm=BoundaryNorm(np.arange(5) - 0.5, 4),
                      interpolation="none")
    bar = fig.colorbar(shown, ax=ax, ticks=range(4), fraction=0.046, pad=0.04, label="streams")
    bar.set_ticklabels(names)
    bar.ax.tick_params(length=0)
    style.slice_axes(ax, 2, box)
    return style.finish(fig, ax, out / "streams.png", "streams of dark matter", name, style.at_redshift(t.get("@redshift")), dpi=style.map_dpi(ax, len(m)))


def in_voids(tables, names, alone, out):
    """The share against the distance from the voids' centres, the mean of the voids. 'alone': the title's name for one line."""
    fig, ax = style.line_figure()
    for i, (t, name) in enumerate(zip(tables, told_apart(tables, names))):
        style.line(ax, t["profile_x"], t["profile_mean"][0], label=name, band=(t["profile_lo"][0], t["profile_hi"][0]), marker=look(i))
    style.from_zero(ax, 1.05 * max(np.nanmax([t["profile_mean"][0], t["profile_hi"][0]]) for t in tables), percent=True)
    ax.set(xlim=(0, float(np.max(tables[0]["profile_x"])) * 1.02), xlabel="distance from the void's centre / $R_v$", ylabel="share of the volume")
    return style.finish(fig, ax, out / "in_voids.png", TITLE, *([alone, f"{int(tables[0]['@voids_stacked'])} voids"] if len(tables) == 1 else []))


def lines(tables, names, key, alone, out, stem, heading, axis):
    """The share against 'key', a line for each name, with the larger of a point's two errors."""
    fig, ax = style.line_figure()
    top = 0.0
    for i, name in enumerate(dict.fromkeys(names)):
        rows = sorted((float(t[key]), t["volume_fraction"][0], max(t["@points_error"], t["@box_error"])) for t, n in zip(tables, names) if n == name)
        x, y, e = np.array(rows).T
        style.line(ax, 1 + x if key == "@redshift" else x, y, label=name, err=e, marker=look(i))
        top = max(top, np.max(y + e))
    style.from_zero(ax, 1.02 * top, percent=True)
    ax.set_ylabel("share of the volume")
    axis(ax, [float(t[key]) for t in tables])
    return style.finish(fig, ax, out / f"{stem}.png", TITLE, alone if len(set(names)) == 1 else "", heading)


def spacing_axis(ax, x):
    ax.set_xscale("log")
    style.log_ticks(ax.xaxis)
    if len(ax.get_xticks()) < 2:                 # (no round values in between)
        ax.set_xticks(sorted(set(x)), [f"{v:.3g}" for v in sorted(set(x))])
    ax.set_xlabel("distance between the particles (Mpc)")


def main(argv=None):
    p = new_parser(description="How much of the volume holds three streams or more (lamina multistream), one figure per question.")
    p.add_argument("--output", type=Path, help="the PS-DTFE output: its grids' path before '.a_den'")
    p.add_argument("--spacing", type=float, help="use particles that started this many Mpc apart")
    p.add_argument("--voids", action="store_true", help="also the share in and around its voids")
    p.add_argument("--snapshot", type=Path, help="the snapshot, where the output's own is not found")
    p.add_argument("--ics", type=Path, help="its initial positions, likewise")
    p.add_argument("--table", type=Path, nargs="+", help="draw these tables instead of measuring")
    p.add_argument("--name", nargs="+", help="the name of each table's box in the legend")
    p.add_argument("--out", type=Path, default=None, help="folder for the figures and the table")
    args = p.parse_args(argv)
    if not (args.output or args.table):
        p.error("give --output or --table")
    files = args.table
    if args.name and len(args.name) != len(files or [0]):
        p.error("--name takes one name for each table")
    out = (args.out or Path(config.figures_path("multistream"))).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if not files:
        files = [out / "multistream.h5"]
        opts = [x for name in ("spacing", "snapshot", "ics") if getattr(args, name) for x in ("--" + name, getattr(args, name))]
        try:
            lamina.run("multistream", args.output, "-o", files[0], *opts, *(["--voids"] if args.voids else []))
        except RuntimeError as e:
            raise SystemExit(f"plot_multistream: {e}")
    tables = [lamina.read_table(f) for f in files]
    names = args.name or file_names(files)
    style.apply()
    apart, many = told_apart(tables, names), len(set(names)) > 1

    def leaves_out(stem, drawn):
        if len(drawn) < len(tables):
            print(f"    {stem} leaves out {'; '.join(n for i, n in enumerate(apart) if i not in drawn)}")

    done = [streams_map(tables[0], names[0] if many else "", out)]
    pick = [i for i, t in enumerate(tables) if int(t.get("@voids_stacked", 0)) > 1]                          # (one alone has no mean)
    if pick:
        done.append(in_voids([tables[i] for i in pick], [names[i] for i in pick], names[pick[0]] if many else "", out))
        leaves_out("in_voids", pick)
    # boxes at one redshift against the spacing, or at one spacing against the redshift: of each, the tables alike in the other that
    # show the most values
    at_z, at_h = lambda v: 0.02 * (1 + abs(v)), lambda v: 0.02 * v                   # (closer than this: one value)
    for key, other, near, same, stem, heading, axis in (
            ("@spacing_mpc", "@redshift", at_z, at_h, "against_spacing", lambda v: style.at_redshift(v if v > -1 else None), spacing_axis),
            ("@redshift", "@spacing_mpc", at_h, at_z, "against_redshift", lambda v: f"particles {v:.3g} Mpc apart", style.redshift_axis)):
        x, o = (np.array([float(t.get(k, UNKNOWN)) for t in tables]) for k in (key, other))
        alike = [[i for i in range(len(tables)) if abs(o[i] - v) <= near(v) and x[i] != UNKNOWN] for v in o]
        values = [np.sum(np.diff(np.sort(x[a])) > same(np.min(x[a]))) if a else 0 for a in alike]
        j = max(range(len(tables)), key=lambda j: (values[j], len(alike[j])))
        if values[j]:
            pick = alike[j]
            done.append(lines([tables[i] for i in pick], [names[i] for i in pick], key, names[pick[0]] if many else "", out, stem, heading(o[j]), axis))
            leaves_out(stem, pick)
    if len(tables) > 1 and not {"against_spacing", "against_redshift"} & set(done):
        print("    " + "; ".join(f"{n}: {100 * t['volume_fraction'][0]:.2f}%" for n, t in zip(apart, tables)))
    for stem in {"in_voids", "against_spacing", "against_redshift"} - set(done):
        style.remove_figure(out / f"{stem}.png")                 # (an earlier run's)
    print(f"    {', '.join(done)} (.png and .pdf) under {out}")


if __name__ == "__main__":
    main()
