"""The velocity distribution of the dark matter at chosen points: every stream there as a dot, at its velocity, its area after its
density; one figure per point. 'lamina stream-velocities' measures them (src/analysis/tool_stream_velocities.cc); this script draws
its table, each point as a PNG and a PDF, and keeps the table beside them.

  plot_stream_velocities.py --output grids/ps_output --at X Y Z [--at X Y Z ...] [--axes x y] [--out DIR]
  plot_stream_velocities.py --table stream_velocities.h5 [--axes x y] [--out DIR]"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import new_parser

LARGEST = 260                                         # the area of the densest stream's dot [points^2]


def at_point(t, i, axes, out):
    """The streams of point i in the plane of two components of the velocity."""
    a, b = int(t["offsets"][i]), int(t["offsets"][i + 1])
    rho, v = np.asarray(t["stream_density"][a:b]), np.asarray(t["stream_velocity"][a:b])
    u, w = ("xyz".index(c) for c in axes)
    fig, ax = style.map_figure()
    ax.scatter(v[:, u], v[:, w], s=np.maximum(LARGEST * rho / rho.max(), 3), color=style.COLORS[0], alpha=0.55, ec="white", lw=0.4, zorder=3,
               label="a stream (area: its density)")
    ax.plot(*np.asarray(t["velocity"][i])[[u, w]], "+", ms=13, mew=2, color=style.COLORS[1], zorder=4, label="their mean, by mass")
    mid, half = (v.max(0) + v.min(0)) / 2, max(0.62 * np.ptp(v[:, [u, w]], axis=0).max(), 25.0)
    ax.set(xlim=(mid[u] - half, mid[u] + half), ylim=(mid[w] - half, mid[w] + half), aspect="equal",
           xlabel=f"velocity along {axes[0]} [km/s]", ylabel=f"velocity along {axes[1]} [km/s]")
    style.few_ticks(ax.xaxis)
    style.few_ticks(ax.yaxis)
    where = ", ".join(f"{x:.4g}" for x in t["points"][i])
    return style.finish(fig, ax, out / f"point{i + 1}.png", f"{b - a} stream{'s' if b - a > 1 else ''} at ({where}) Mpc", style.at_redshift(t.get("@redshift")))


def main(argv=None):
    p = new_parser(description="Every stream of dark matter at chosen points, by its velocity (lamina stream-velocities), one figure per point.")
    p.add_argument("--output", type=Path, help="the PS-DTFE output: its grids' path before '.a_den'")
    p.add_argument("--at", nargs=3, type=float, action="append", metavar=("X", "Y", "Z"), help="a point in Mpc; may be given more than once")
    p.add_argument("--axes", nargs=2, choices="xyz", default=("x", "y"), help="the two components of the velocity (default x y)")
    p.add_argument("--snapshot", type=Path, help="the snapshot, where the output's own is not found")
    p.add_argument("--ics", type=Path, help="its initial positions, likewise")
    p.add_argument("--table", type=Path, help="draw this table instead of measuring")
    p.add_argument("--out", type=Path, default=None, help="folder for the figures and the table")
    args = p.parse_args(argv)
    if not args.table and not (args.output and args.at):
        p.error("give --output and --at, or --table")
    if args.axes[0] == args.axes[1]:
        p.error("--axes: give two different ones")
    out = (args.out or Path(config.figures_path("stream_velocities"))).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    table = args.table
    if not table:
        table = out / "stream_velocities.h5"
        opts = [x for name in ("snapshot", "ics") if getattr(args, name) for x in ("--" + name, getattr(args, name))]
        points = [x for q in args.at for x in ("--at", *map(repr, q))]
        try:
            lamina.run("stream-velocities", args.output, *points, "--rows", 0, "-o", table, *opts)
        except RuntimeError as e:
            raise SystemExit(f"plot_stream_velocities: {e}")
    t = lamina.read_table(table)
    style.apply()
    done = [at_point(t, i, args.axes, out) for i in range(len(t["streams"])) if t["streams"][i] > 0]
    print(f"    {', '.join(done) or 'no stream at any point'} (.png and .pdf) under {out}")


if __name__ == "__main__":
    main()
