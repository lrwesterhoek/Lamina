"""Void-centred stacked profiles in r / R: density, radial velocity, single-stream fraction. 'lamina profiles' measures
them (one table per snapshot, kept beside the figure); this script draws the table. The dashed lines on the v_r panel
are linear theory from the stacked density itself: what the voids would do if they expanded linearly; the dotted ones
on the density panel the HSW (2014) fit of each radius bin. --fields draws other grids of the output too, each void's shell
median and mean of them stacked: the median over the voids, solid, and the mean over the voids, dotted."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from dtfelib import lamina, settings
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root
from dtfelib import figures as style

OUTPUT_DIR = Path(config.figures_path("void_profiles"))
DEFAULT_POINTS, DEFAULT_N_BOOT = 400, 200
MEASURED = ("density", "v_r", "single")            # whatever --fields says


def plot_stack(t, sim, path, linear=True, fields=MEASURED):
    """One figure per stacked field of the table 't' (lamina profiles), '<path>_<field>.png': a curve with its band per
    radius bin; dashed: linear theory's v_r; dotted: the HSW fit of each bin where it is constrained. Of MEASURED those in
    'fields', and every further grid the table has. Returns the names drawn."""
    edges, count, bins, min_count = t["edges"], t["count"], t["bins"], int(t["@min_count"])
    shown = [i for i in range(len(edges) - 1) if count[i] >= min_count]
    radius = "$R_v$" if t["@radius"] == "r_v" else r"$R_\mathrm{eff}$"
    fitted = "hsw_constrained" in t and any(t["hsw_constrained"][i] for i in shown)
    label = {i: f"{radius} = {edges[i]:.3g} – {edges[i + 1]:.3g} Mpc ({count[i]} voids)" for i in shown}
    drawn = []

    def finish(fig, ax, k, name, ylabel, **legend):
        style.level(ax, x=1)
        ax.set(xlabel=f"distance from the centre r/{radius}", ylabel=ylabel)
        if shown:
            ax.legend(**legend)
        else:
            style.nothing(ax, f"no radius bin with {min_count} voids")
        style.title(ax, f"{name} around the voids", sim, style.at_redshift(float(t["@redshift"])))
        style.save_figure(fig, style.part(path, k))
        drawn.append(k)

    for k, name, ylabel, one in (("density", "density", style.MAP_LABELS["density"], 1.0),
                                 ("v_r", "outflow", "outflow velocity [km/s]", 0.0),
                                 ("single", "share of the shell with one stream", "share with one stream", None)):
        if k not in fields or f"{k}_mean" not in t:
            continue
        fig, ax = style.line_figure()
        for i, color in zip(shown, style.shades(len(shown))):
            style.line(ax, bins, t[f"{k}_mean"][i], color=color, marker=None, band=(t[f"{k}_lo"][i], t[f"{k}_hi"][i]),
                       label=label[i])
            if k == "density" and fitted and t["hsw_constrained"][i]:
                ax.plot(t["hsw_curve_x"], t["hsw_curve"][i], ":", color=color, lw=1.4)
            if k == "v_r" and linear:
                ax.plot(bins, t["v_r_linear"][i], "--", color=color, lw=1.2)
        if one is None:
            style.percent(ax.yaxis)
        else:
            style.level(ax, one)
        if k == "density" and fitted:
            style.dashed(ax, "fit of Hamaus et al. (2014)", ":")
        if k == "v_r" and linear and shown:
            style.dashed(ax, "linear theory")
        finish(fig, ax, k, name, ylabel)
    for k in filter(None, t.get("@fields", "").split(",")):
        name, unit, box = t[f"@{k}_label"], t[f"@{k}_unit"], t[f"@{k}_box"]
        log = t[f"@{k}_log"] and box > 0
        fig, ax = style.line_figure()
        for i, color in zip(shown, style.shades(len(shown))):
            style.line(ax, bins, t[f"{k}_median"][i], color=color, marker=None,
                       band=(t[f"{k}_median_lo"][i], t[f"{k}_median_hi"][i]), label=label[i])
            ax.plot(bins, t[f"{k}_mean"][i], ":", color=color, lw=1.4)
        if shown:
            style.dashed(ax, "median" + (", 0 where it leaves the axis" if log and (t[f"{k}_median"][shown] == 0).any() else ""), "-")
            style.dashed(ax, "mean", ":")
        style.level(ax, box, "mean of the box")
        if log:
            ax.set_yscale("log")
            style.log_ticks(ax.yaxis, plain=False)
        finish(fig, ax, k, name, name + (f" [{unit}]" if unit else ""), loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return drawn


def edges_tag(edges, default_edges) -> str:
    """'' for the default radius bins (as lamina computes them, or spelled out to 4 digits), else
    '_edges<e0>-<e1>-...' in Mpc (4 significant digits, '.' kept), so a rerun with other --edges never overwrites the
    default stack under the same name."""
    if [f"{float(e):.4g}" for e in edges] == [f"{float(e):.4g}" for e in default_edges]:
        return ""
    return "_edges" + "-".join(f"{float(e):.4g}" for e in edges)


def main():
    parser = make_parser("Density, outflow and single-stream share around the voids.")
    add_snaps_arg(parser)
    parser.add_argument("--sample", choices=("resolved", "deep"), default="resolved",
                        help="the resolved voids (default), or the deep ones among them")
    parser.add_argument("--radius", choices=("r_v", "r_eff"), default="r_v",
                        help="the void radius: where the density is back at the mean (r_v, default), or of the ellipsoid (r_eff)")
    parser.add_argument("--keep-overlaps", action="store_true",
                        help="also voids whose centre lies inside a deeper void")
    add_list_arg(parser, "--edges", kind=float, default=None, metavar="MPC",
                 help="edges of the radius bins in Mpc (default: automatic)")
    parser.add_argument("--points", type=int, default=DEFAULT_POINTS, help="points per profile shell")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help=f"bootstrap resamples (default {DEFAULT_N_BOOT})")
    parser.add_argument("--no-linear", action="store_true", help="without linear theory")
    add_list_arg(parser, "--fields", default=list(MEASURED), metavar="FIELD",
                 help="what to draw: density, v_r (the outflow), single (the share with one stream), and other grids of the "
                      "output, such as dispersion or gas_temperature (another name lists them; default: the first three)")
    add_out_arg(parser, f"{OUTPUT_DIR}/<sim>")
    settings.add_smoothing_mpc_arg(parser)
    args = parser.parse_args()
    style.apply()
    settings.apply_smoothing_args(args)
    use_data_root(args.data_root)
    if args.raw:
        raise SystemExit("this figure needs the volume-averaged fields")
    if args.edges is not None and (len(args.edges) < 2 or any(b <= a for a, b in zip(args.edges, args.edges[1:]))):
        raise SystemExit(f"radius bins: two or more rising numbers, not {' '.join(f'{e:g}' for e in args.edges)}")
    further = [f for f in args.fields if f not in MEASURED]
    snaps = args.snaps if args.snaps else [args.snap]
    out_dir = Path(args.out).expanduser() if args.out else OUTPUT_DIR / args.sim
    out_dir.mkdir(parents=True, exist_ok=True)
    failed, written = [], []
    for snap in snaps:
        work = out_dir / f".void_profiles_{snap:03d}.h5"
        cmd = [*lamina.output_args(args.sim, snap, args.method, args.prefix), "-o", work, "--sample", args.sample,
               "--radius", args.radius, "--points", args.points, "--n-boot", args.n_boot, *lamina.catalogue_args()]
        if args.keep_overlaps:
            cmd.append("--keep-overlaps")
        if args.edges is not None:
            cmd += ["--edges", *map(repr, map(float, args.edges))]
        if further:
            cmd += ["--fields", ",".join(further)]
        print(f"  snapshot {snap:03d}:")
        try:
            lamina.run("profiles", *cmd)
            t = lamina.read_table(work)
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            failed.append(snap)
            continue
        z = float(t["@redshift"])
        tag = args.prefix or t["@method"]                 # named by what it holds, as the pk files are
        kind = args.sample + ("" if args.radius == "r_v" else "_reff") + ("_overlaps" if args.keep_overlaps else "") \
            + edges_tag(t["edges"], t["default_edges"]) \
            + (f"_{settings.smoothing_tag()}" if settings.smoothing_tag() else "")    # a non-default sigma: its own file
        base = out_dir / f"void_profiles_{tag}_{kind}_z{z:.2f}"    # suffixes APPENDED
        work.replace(f"{base}.h5")
        for k in args.fields if args.fields != list(MEASURED) else ():
            if k in MEASURED and f"{k}_mean" not in t:
                print(f"  snapshot {snap:03d}: no {'velocity' if k == 'v_r' else 'stream count'} grid, {k} left out")
        drawn = plot_stack(t, args.sim, Path(f"{base}.png"), linear=not args.no_linear and "v_r_linear" in t, fields=args.fields)
        (written if drawn else failed).append(base if drawn else snap)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
