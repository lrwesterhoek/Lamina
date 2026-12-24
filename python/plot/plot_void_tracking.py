"""Track VOIDS through cosmic time: size, BBKS shape (e, p) and orientation evolution. 'lamina track' follows the
deepest voids of the reference snapshot (the distinct, deep, well-resolved voids with an R_v, the same for both
links) back along merger-tree tracers (or by their member particles) and reads them
from lamina's void catalogue of every snapshot; this script draws its table and keeps each track as an .npz."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from dtfelib import config
from dtfelib import settings
from dtfelib import lamina
from dtfelib.cli import make_parser, no_grids, use_data_root, snapshot_ladder
from dtfelib.cli import DEFAULT_SNAP
from dtfelib import figures as style

FIGURE_ROOT = Path(config.figures_path("void_tracking"))


TRACK_KEYS = ("r_v", "r_eff", "e", "p", "ell", "prol", "delta_min", "axis_cos", "a", "b", "c", "match_dist_mpc")


def parse_args(argv=None):
    def extra(p):
        p.add_argument("--n-voids", type=int, default=5,
                       help="voids to track, the deepest first (default 5)")
        p.add_argument("--sel-factor", type=float, default=1.5,
                       help="tracers within this many times the void's largest axis (default 1.5)")
        p.add_argument("--match-factor", type=float, default=0.75,
                       help="farthest void to match, in the first one's ellipsoid radius (default 0.75)")
        p.add_argument("--min-mass", type=float, default=0.0,
                       help="least tracer mass [1e10 Msun/h] (default 0)")
        p.add_argument("--max-tracers", type=int, default=200,
                       help="most tracers per void, the nearest first (default 200)")
        p.add_argument("--min-tracers", type=int, default=3,
                       help="keep the centre where it was with fewer tracers left (default 3)")
        p.add_argument("--radius", choices=("r_v", "r_eff"), default="r_v",
                       help="the void radius: where the density is back at the mean (r_v, default), or of the ellipsoid (r_eff)")
        p.add_argument("--link", choices=("trees", "particles"), default="trees",
                       help="follow the voids by merger trees (default), or by their member particles")
        p.add_argument("--exclusive", action="store_true",
                       help="each particle in one void: the nearest")
    parser = make_parser("Radius, depth, shape and orientation of single voids, followed back in time.",
                         snap_option="--start-snap",
                         snap_help="the snapshot to follow back from (default 99)")
    extra(parser)
    settings.add_smoothing_mpc_arg(parser)
    args = parser.parse_args(argv)
    if args.exclusive and args.link != "particles":
        parser.error("each particle in one void needs the links by member particles")
    return args


def track_table(args, work):
    """'lamina track' over the snapshots up to args.snap that hold the run's grid set (in time order; the reference
    snapshot last): its table. SystemExit when the reference has no grids or lamina refuses."""
    paths, est = [], []
    for s in snapshot_ladder(args.sim):
        if s > args.snap or not lamina.has_grids(args.sim, s, args.method, args.prefix, args.data_root):
            continue
        a = lamina.output_args(args.sim, s, args.method, args.prefix, args.data_root)
        paths.append(a[0])
        est = a[1:]
    if not paths or not lamina.has_grids(args.sim, args.snap, args.method, args.prefix, args.data_root):
        raise SystemExit(f"{no_grids(args.method)} at snapshot {args.snap:03d} of {args.sim}")
    path = Path(work) / "track.h5"
    opts = ["--link", args.link, "--n-voids", args.n_voids]
    if args.link == "trees":
        opts += ["--sel-factor", repr(args.sel_factor), "--match-factor", repr(args.match_factor),
                 "--min-mass", repr(args.min_mass), "--max-tracers", args.max_tracers, "--min-tracers", args.min_tracers]
    else:
        chunk = os.environ.get("LAMINA_FATE_CHUNK")
        opts += (["--exclusive"] if args.exclusive else []) + (["--chunk", int(chunk)] if chunk else [])
    try:
        lamina.run("track", *paths, *est, "-o", path, *opts, *lamina.catalogue_args(), say=print)
    except RuntimeError as e:
        raise SystemExit(f"snapshot {args.snap:03d} of {args.sim}: {e}")
    return lamina.read_table(path)


def tracks_of(t):
    """The tracks of a 'lamina track' table: [(k, track, r_eff0, extra)], each track a dict of per-snapshot arrays
    (snapshots descending) as the figures and the .npz files take them."""
    out = []
    keys = TRACK_KEYS + ("snap", "redshift", "n_tracers", "catalog_row")      # catalog_row: the void read (-1: none)
    if t["@link"] == "particles":
        keys += ("link_frac",)
    for w in range(int(t["@n_tracks"])):
        pre = f"track{w}_"
        tr = {q: np.asarray(t[pre + q]) for q in keys}
        tr["tree_identity"] = np.asarray(t[pre + "tree_identity"]).astype(bool)
        tr["well_resolved"] = np.asarray(t[pre + "well_resolved"]).astype(bool)
        extra = {"center0_frac": np.asarray(t[pre + "center0_frac"]), "catalog_index0": int(t[f"@{pre}catalog_index0"])}
        out.append((int(t[f"@{pre}k"]), tr, float(t[f"@{pre}r_eff0"]), extra))
    return out


def bands_of(t):
    """{quantity: (snaps descending, 1+z, 16/50/84 percentiles (3, n))} of the table's bands over the voids (NaN where
    fewer than half the voids, or fewer than 3, have it)."""
    return {q: (np.asarray(t["band_snaps"]), np.asarray(t["band_x"]), np.asarray(t[f"band_{q}"]))
            for q in ("r_v", "r_eff", "e", "p")}


def main(argv=None):
    args = parse_args(argv)
    style.apply()
    # keep the pipeline's cache/param hash in charge of consistency: an explicit --smooth / --smooth-mpc changes
    # SMOOTHING_SIGMA_CELLS (and, in Mpc, the footprint) exactly the way a pipeline run with that value would
    settings.apply_smoothing_args(args)
    use_data_root(args.data_root)      # --data-root for the snapshots and the trees
    with tempfile.TemporaryDirectory(prefix="void-track-") as work:
        t = track_table(args, work)
    method = str(t["@method"])
    prefix = str(t["@prefix"]) or {"ps": "ps_output", "dtfe": "output"}.get(method, "")    # '': the estimator's own
    grids0 = (method, prefix.rstrip(".") + ".")
    outdir = FIGURE_ROOT / args.sim / settings.smoothing_tag()     # a non-default sigma: its own folder
    outdir.mkdir(parents=True, exist_ok=True)
    args.tag = _set_tag(args, grids0)
    summary = tracks_of(t)
    for k, tr, _r, extra in summary:
        plot_void(tr, k, args, outdir)
        np.savez_compressed(outdir / f"void{k}_track{args.tag}.npz", **tr, **extra,
                            method=grids0[0], prefix=grids0[1], ref_snap=args.snap, link=args.link)
    summary = [(k, tr) for k, tr, _r, _e in summary]
    if summary:
        plot_summary(summary, args, outdir, bands_of(t))
    _remove_stale(outdir, args, {k for k, _t in summary})


def _set_tag(args, grids):
    """The name tag of this run's set: '' for PS-DTFE's default grids from snapshot 99; else '_<method>' or
    '_<prefix>', and '_snap<N>'; '_particles' for --link particles, and
    '_exclusive' after it for partitioned members. The radius has its own suffix on the figures."""
    method, prefix = grids
    default_prefix = {"ps": "ps_output.", "dtfe": "output."}         # io's: an estimator's own grids
    g = method if prefix == default_prefix.get(method) else prefix.rstrip(".")
    return (("" if g == "ps" else f"_{g}") + ("" if args.snap == DEFAULT_SNAP else f"_snap{args.snap}")
            + ("_particles" if getattr(args, "link", "trees") == "particles" else "")
            + ("_exclusive" if getattr(args, "exclusive", False) else ""))


# the figures of one void: void<K>_evolution<tag>_<name>
VOID_FIGURES = ("radius", "depth", "shape", "orientation", "tracers")


def _remove_stale(outdir, args, written):
    """Remove this set's void<K> files (same tag; the figures also the same radius) that this run did not write: a
    smaller --n-voids, or a void skipped for too few tracers, leaves an earlier run's files beside the new ones. A run
    that tracked no void at all (a mis-set --sel-factor or --min-mass) leaves the earlier set alone, and says so."""
    if not written:
        print("  no void tracked: earlier files kept")
        return
    fig = re.compile(rf"void(\d+)_evolution{re.escape(args.tag + _radius_suffix(args))}_(?:{'|'.join(VOID_FIGURES)})\.\w+")
    npz = re.compile(rf"void(\d+)_track{re.escape(args.tag)}\.npz")
    for f in outdir.iterdir():
        m = fig.fullmatch(f.name) or npz.fullmatch(f.name)
        if m and int(m.group(1)) not in written:
            f.unlink()
            print(f"  removed {f.name} of an earlier run")


def _radius_suffix(args):
    """The figures drawn in R_eff get their own names (the .npz holds both radii, so it has one)."""
    return "" if args.radius == "r_v" else "_reff"


RADIUS_LABEL = {"r_v": "void radius $R_v$ [Mpc]", "r_eff": "radius of the ellipsoid $R_\\mathrm{eff}$ [Mpc]"}


def plot_void(t, k, args, outdir):
    """void<K>_evolution<tag>_<radius|depth|shape|orientation|tracers>.png. Hollow markers: before the merger trees
    begin (the void's identity is frozen there) or below the resolution cut (config.ELLIPSOID_CUT_RULES)."""
    x, finish = style.times(t["redshift"], t["snap"])
    unsure = ~np.asarray(t["tree_identity"], dtype=bool) | ~np.asarray(t["well_resolved"], dtype=bool)

    def draw(name, series, ylabel, ylim=None, marks=True):
        fig, ax = style.line_figure()
        for color, (y, label) in zip(style.COLORS, series):
            y = np.asarray(y, dtype=float)
            style.line(ax, x, y, color=color, label=label)
            hollow = unsure & np.isfinite(x) & np.isfinite(y)
            if marks and hollow.any():
                ax.plot(x[hollow], y[hollow], "o", mfc="white", mec=color, ms=5, zorder=4)
        if marks and unsure.any():
            ax.plot([], [], "o", mfc="white", mec=style.MUTED, ms=5, label="less certain")
        finish(ax)
        ax.set(ylabel=ylabel, **({"ylim": ylim} if ylim else {}))
        style.legend(ax)
        style.title(ax, f"void {k}", args.sim)
        style.save_figure(fig, style.part(outdir / f"void{k}_evolution{args.tag}{_radius_suffix(args)}.png", name))

    draw("radius", [(t[args.radius], None)], RADIUS_LABEL[args.radius])
    draw("depth", [(t["delta_min"], None)], style.MAP_LABELS["delta"] + " at the centre")
    draw("shape", [(t["e"], "ellipticity e"), (t["p"], "prolateness p")], "shape")
    draw("orientation", [(t["axis_cos"], None)], "|cos| of the angle to the last long axis", (0, 1.05))
    if "link_frac" in t:                 # --link particles: the main progenitor's share of the successor's members
        draw("tracers", [(t["link_frac"], None)], "main progenitor's share of the particles", (0, 1.05), marks=False)
    else:
        draw("tracers", [(t["n_tracers"], None)], "halos that still trace it", marks=False)


BAND_MIN_VOIDS = 6


def plot_summary(summary, args, outdir, bands):
    """voids_summary<tag>_<radius|ellipticity|prolateness>.png: every tracked void's line, or from BAND_MIN_VOIDS voids on
    thin grey lines under the median and its 16-84% band."""
    many = len(summary) >= BAND_MIN_VOIDS
    for name, key, ylabel in (("radius", args.radius, RADIUS_LABEL[args.radius]), ("ellipticity", "e", "ellipticity e"),
                              ("prolateness", "p", "prolateness p")):
        fig, ax = style.line_figure()
        zs, snaps = [], []
        for i, (k, t) in enumerate(summary):
            x, _finish = style.times(t["redshift"], t["snap"])
            zs.extend(t["redshift"])
            snaps.extend(t["snap"])
            style.line(ax, x, t[key], **(dict(color="#c4c4c4", lw=0.8, marker=None, label=None if i else "one void") if many else
                                         dict(color=style.shades(len(summary))[i], label=f"void {k}")))
        x, finish = style.times(zs, snaps)
        if many and np.isfinite(np.asarray(zs, dtype=float)).any():
            _s, xm, pct = bands[key]
            style.line(ax, xm, pct[1], color=style.COLORS[0], label="median", band=(pct[0], pct[2]))
        finish(ax)
        ax.set_ylabel(ylabel)
        style.legend(ax)
        style.title(ax, "tracked voids", args.sim)
        style.save_figure(fig, style.part(outdir / f"voids_summary{args.tag}{_radius_suffix(args)}.png", name))


if __name__ == "__main__":
    main()
