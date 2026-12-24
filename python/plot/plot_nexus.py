"""The cosmic web of a box by NEXUS+: the map of its nodes, filaments, walls and voids, what share of the matter and the space
each holds, where the matter has folded, and in which of them the halos sit. 'lamina nexus' measures everything
(src/analysis/tool_nexus.cc); this script draws its table, one thing per figure, each as a PNG and a PDF, and keeps the table
beside them.

  plot_nexus.py --output grids/ps_output [--grid] [--out DIR]
  plot_nexus.py --sim TNG300-3-Dark --snap 99 [--out DIR]
  plot_nexus.py --table nexus.h5 [--out DIR]"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import add_estimator_arg, add_out_arg, new_parser, use_data_root

SHADES = style.shades(4)                              # in the order of the classes: void, wall, filament, node
TITLE = "the cosmic web (NEXUS+)"
LEAST = 10                                            # halos a mass bin needs for its point


def class_map(t, out):
    """The middle slice, each cell its environment."""
    m, box = np.asarray(t["class_slice"]).T, float(t["@box_mpc"])
    fig, ax = style.map_figure()
    shown = ax.imshow(m, origin="lower", extent=(0, box, 0, box), cmap=ListedColormap(SHADES), norm=BoundaryNorm(np.arange(5) - 0.5, 4),
                      interpolation="none")
    bar = fig.colorbar(shown, ax=ax, ticks=range(4), fraction=0.046, pad=0.04)
    bar.set_ticklabels(t["@environments"])
    bar.ax.tick_params(length=0)
    style.slice_axes(ax, 2, box)
    return style.finish(fig, ax, out / "cosmic_web.png", TITLE, style.at_redshift(t.get("@redshift")), dpi=style.map_dpi(ax, len(m)))


def per_environment(t, rows, name, label, out):
    """Bars of one or two shares for each environment, their values above them."""
    fig, ax = style.line_figure()
    n = len(rows)
    for k, (values, what) in enumerate(rows):
        x = np.arange(4) + 0.4 * (k - (n - 1) / 2)
        ax.bar(x, np.nan_to_num(values), 0.38 if n > 1 else 0.6, color=style.COLORS[k], label=what)
        for a, v in zip(x, values):
            ax.annotate("–" if not np.isfinite(v) else f"{100 * v:.2g}%" if v < 0.1 else f"{100 * v:.0f}%", (a, np.nan_to_num(v)), (0, 3),
                        textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(4), t["@environments"])
    ax.tick_params(axis="x", length=0)
    highest = max(np.nanmax(v) for v, _ in rows)
    style.from_zero(ax, 1.08 * highest, percent=True)
    ax.set_ylim(top=max(ax.get_ylim()[1], 1.08 * highest))          # (room for a value above a bar of 100%)
    ax.set_ylabel(label)
    return style.finish(fig, ax, out / f"{name}.png", TITLE, style.at_redshift(t.get("@redshift")))


def halos(t, out):
    """The share of the halos in each environment against their mass."""
    halo = t["halo"]
    edges, count = halo["bin_edges_msun_h"], np.asarray(halo["bin_counts"], dtype=float)
    total = count.sum(axis=1)
    keep = total >= LEAST
    if not keep.any():
        return None
    fig, ax = style.line_figure()
    x = np.sqrt(edges[1:] * edges[:-1])[keep]
    for k, name in enumerate(t["@environments"]):
        share = count[keep, k] / total[keep]
        style.line(ax, x, share, color=SHADES[k], label=name, err=np.sqrt(share * (1 - share) / total[keep]))
    ax.set_xscale("log")
    style.from_zero(ax, 1.0, percent=True)
    ax.set_ylim(top=1.04)                                            # (room for the points at 100%)
    ax.set(xlabel=f"{'mass of the group' if t['@halo_mass'] == 'FoF mass' else '$M_{200c}$'} [$h^{{-1}}\\,M_\\odot$]", ylabel="share of the halos")
    return style.finish(fig, ax, out / "halos.png", TITLE, style.at_redshift(t.get("@redshift")))


def main(argv=None):
    p = new_parser(description="The cosmic web of a box by NEXUS+ (lamina nexus), one figure per question.")
    p.add_argument("--output", type=Path, help="the output: its grids' path before '.a_den' (instead of --sim)")
    p.add_argument("--data-root", type=Path, default=None, help="the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
    p.add_argument("--sim", default=None, help="the simulation")
    p.add_argument("--snap", type=int, default=99, help="its snapshot (default 99)")
    add_estimator_arg(p)
    p.add_argument("--prefix", default=None, help="another grid set of the snapshot folder, such as ps_mw")
    p.add_argument("--scales", nargs="+", metavar="MPC_H", help="the smoothing lengths in Mpc/h (default: 0.5 to 4)")
    p.add_argument("--thresholds", nargs="+", metavar="S", help="the least signatures of a node, a filament and a wall (default: found from the box)")
    p.add_argument("--grid", action="store_true", help="also keep the map as a grid beside the output's, for Explore")
    p.add_argument("--snapshot", type=Path, help="the snapshot, where the output's own is not found")
    p.add_argument("--table", type=Path, help="draw this table instead of measuring")
    add_out_arg(p, default_text="nexus/<sim>/snapNNN under the figures folder")
    args = p.parse_args(argv)
    if not (args.output or args.table or args.sim):
        p.error("give --sim, --output or --table")
    use_data_root(args.data_root)
    out = (args.out or Path(config.figures_path("nexus")) / (args.sim or "") / (f"snap{args.snap:03d}" if args.sim else "")).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    table = args.table
    if not table:
        table = out / "nexus.h5"
        where = [args.output] if args.output else lamina.output_args(args.sim, args.snap, args.method, args.prefix)
        try:
            lamina.run("nexus", *where, "-o", table, *([] if args.grid else ["--no-grid"]),
                       *(x for name in ("scales", "thresholds") if getattr(args, name) for x in ("--" + name, ",".join(getattr(args, name)))),
                       *(["--snapshot", args.snapshot] if args.snapshot else []))
        except RuntimeError as e:
            raise SystemExit(f"plot_nexus: {e}")
    t = lamina.read_table(table)
    style.apply()
    for name in ("folded", "halos"):                                # (not in every table)
        style.remove_figure(out / f"{name}.png")
    done = [class_map(t, out), per_environment(t, [(t["mass_fraction"], "of the mass"), (t["volume_fraction"], "of the volume")], "shares", "share", out)]
    if "multistream_volume" in t:
        done.append(per_environment(t, [(t["multistream_volume"], "")], "folded", "multi-stream share of its volume", out))
    if "halo" in t:
        done.append(halos(t, out))
    print(f"    {', '.join(d for d in done if d)} (.png and .pdf) under {out}")


if __name__ == "__main__":
    main()
