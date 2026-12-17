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
import matplotlib.pyplot as plt

from dtfelib import config
from dtfelib import settings
from dtfelib import lamina
from dtfelib.cli import make_parser, use_data_root, snapshot_ladder
from dtfelib.cli import DEFAULT_SNAP
from dtfelib.figures import plot_finite, save_figure   # plot_finite: a line through the finite samples only

FIGURE_ROOT = Path(config.figures_path("void_tracking"))


TRACK_KEYS = ("r_v", "r_eff", "e", "p", "ell", "prol", "delta_min", "axis_cos", "a", "b", "c", "match_dist_mpc")


def parse_args(argv=None):
    def extra(p):
        p.add_argument("--n-voids", type=int, default=5,
                       help="number of voids to track: the deepest distinct, deep, well-resolved voids with an R_v, "
                            "the same for both links (default 5)")
        p.add_argument("--sel-factor", type=float, default=1.5,
                       help="tracer selection radius in units of the void's max semi-axis (default 1.5)")
        p.add_argument("--match-factor", type=float, default=0.75,
                       help="max centre-to-catalog-void match distance in units of the reference R_eff (default 0.75)")
        p.add_argument("--min-mass", type=float, default=0.0,
                       help="minimum tracer subhalo mass [1e10 Msun/h] (default 0 = all tree subhalos)")
        p.add_argument("--max-tracers", type=int, default=200,
                       help="cap on tracers per void (default 200, nearest first)")
        p.add_argument("--min-tracers", type=int, default=3,
                       help="freeze the centre when fewer branches survive (default 3)")
        p.add_argument("--radius", choices=("r_v", "r_eff"), default="r_v",
                       help="the size drawn and summarized: r_v, the measured void radius (default), or r_eff, "
                            "the ellipsoid fit's (abc)^(1/3) (the matching always uses R_eff)")
        p.add_argument("--link", choices=("trees", "particles"), default="trees",
                       help="how a void is followed in time: trees (default), along the merger-tree tracers; or "
                            "particles, by its member particles (lamina fate's links: the void at the earlier "
                            "snapshot that gave it most of them, the distinct well-resolved voids only; reads the "
                            "combined snapshots once, then the links are cached)")
        p.add_argument("--exclusive", action="store_true",
                       help="with --link particles: each particle belongs to one void only, the one whose centre is "
                            "nearest in units of its R_v (plot_void_fate's partitioned links, files '_exclusive'); at "
                            "z >= 1 the R_v spheres overlap, and a large progenitor sphere otherwise claims the matter "
                            "of its neighbours")
    parser = make_parser("Track void size / BBKS shape (e,p) / orientation along merger-tree tracers (or by their "
                         "member particles), using lamina's void catalogue at every snapshot ('lamina track').",
                         snap_option="--start-snap",
                         snap_help="the snapshot whose voids are tracked, followed back from there (default 99)")
    extra(parser)
    settings.add_smoothing_mpc_arg(parser)
    args = parser.parse_args(argv)
    if args.exclusive and args.link != "particles":
        parser.error("--exclusive goes with --link particles (the merger-tree tracers have no member particles)")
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
        raise SystemExit(f"no {args.method} field grids at snapshot {args.snap} of {args.sim}")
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
        raise SystemExit(f"snapshot {args.snap} of {args.sim}: {e}")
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
    # keep the pipeline's cache/param hash in charge of consistency: an explicit --smooth / --smooth-mpc changes
    # SMOOTHING_SIGMA_CELLS (and, in Mpc, the footprint) exactly the way a pipeline run with that value would
    settings.apply_smoothing_args(args, "void-tracking")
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
    for k, tr, r_eff0, extra in summary:
        plot_void(tr, k, args, outdir, r_eff0)
        np.savez_compressed(outdir / f"void{k}_track{args.tag}.npz", **tr, **extra,
                            method=grids0[0], prefix=grids0[1], ref_snap=args.snap, link=args.link)
    summary = [(k, tr) for k, tr, _r, _e in summary]
    if summary:
        plot_summary(summary, args, outdir, bands_of(t))
    _remove_stale(outdir, args, {k for k, _t in summary})
    print("Done.")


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


def _remove_stale(outdir, args, written):
    """Remove this set's void<K> files (same tag; the figures also the same radius) that this run did not write: a
    smaller --n-voids, or a void skipped for too few tracers, leaves an earlier run's files beside the new ones. A run
    that tracked no void at all (a mis-set --sel-factor or --min-mass) leaves the earlier set alone, and says so."""
    if not written:
        print("  no void tracked: the earlier files of this set are left as they are")
        return
    fig = re.compile(rf"void(\d+)_evolution{re.escape(args.tag + _radius_suffix(args))}\.png")
    npz = re.compile(rf"void(\d+)_track{re.escape(args.tag)}\.npz")
    for f in outdir.iterdir():
        m = fig.fullmatch(f.name) or npz.fullmatch(f.name)
        if m and int(m.group(1)) not in written:
            f.unlink()
            print(f"  removed {f.name} (an earlier run's void, not tracked now)")


def _open_markers(ax, x, y, tree_identity, **kw):
    """Overlay open circles where the identity is frozen (pre-tree epochs)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    frz = ~np.asarray(tree_identity) & np.isfinite(x) & np.isfinite(y)
    if frz.any():
        ax.scatter(x[frz], y[frz], facecolors="none", edgecolors=kw.pop("color", "k"),
                   s=90, zorder=5, **kw)


def _sub_res_markers(ax, x, y, well_resolved, **kw):
    """Overlay open diamonds where the fit fails the resolution gate (config.ELLIPSOID_CUT_RULES)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    sub = ~np.asarray(well_resolved) & np.isfinite(x) & np.isfinite(y)
    if sub.any():
        ax.scatter(x[sub], y[sub], facecolors="none", edgecolors=kw.pop("color", "k"),
                   marker="D", s=70, zorder=5, **kw)


def _radius_suffix(args):
    """The figures drawn in R_eff get their own names (the .npz holds both radii, so it has one)."""
    return "" if args.radius == "r_v" else "_reff"


def _x_axis(t):
    """The time axis: 1+z on a log scale (6 of the 9 ladder snapshots sit at z < 3, squeezed into the
    right 15% of a linear z axis); the snapshot number when no redshift is known."""
    if np.isfinite(t["redshift"]).any():
        return 1.0 + np.asarray(t["redshift"], dtype=float), "1 + z"
    return t["snap"].astype(float), "snapshot"


def _finish_x(ax, xlabel):
    if xlabel == "1 + z":
        from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
        ax.set_xscale("log")
        lo, hi = sorted(ax.get_xlim())
        ticks = [t for t in (1, 1.5, 2, 3, 4, 6, 11, 21) if lo <= t <= hi]   # the ladder's 1+z, readable
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.invert_xaxis()


def plot_void(t, k, args, outdir, r_eff0):
    x, xlabel = _x_axis(t)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 12), sharex=True)

    main_q, other_q = ("r_v", "r_eff") if args.radius == "r_v" else ("r_eff", "r_v")
    labels = {"r_v": r"$R_v$ (measured) [Mpc]", "r_eff": r"$R_{\rm eff}=(abc)^{1/3}$ [Mpc]"}
    plot_finite(ax1, x, t[main_q], "o-", color="tab:purple", label=labels[main_q])
    _open_markers(ax1, x, t[main_q], t["tree_identity"], color="tab:purple")
    _sub_res_markers(ax1, x, t[main_q], t["well_resolved"], color="tab:purple")
    plot_finite(ax1, x, t[other_q], ":", color="tab:purple", lw=1.0, alpha=0.7, label=labels[other_q])
    for q, c_, lab in (("a", "0.6", "a"), ("c", "0.8", "c")):
        plot_finite(ax1, x, t[q], "--", color=c_, lw=0.9, label=f"semi-axis {lab}")
    ax1b = ax1.twinx()
    plot_finite(ax1b, x, t["delta_min"], "s--", color="tab:red", ms=4, label=r"central $\delta$")
    ax1b.axhline(config.DEEP_VOID_THRESHOLD, color="tab:red", lw=0.7, ls=":", alpha=0.6)
    ax1.set_ylabel("size [Mpc]"); ax1b.set_ylabel(r"central $\delta$")
    ax1.set_title(f"{args.sim}  void {k} (snap {args.snap}, {args.method}) — size / shape / orientation\n"
                  "void-catalogue measurements; open circles: frozen identity, "
                  "open diamonds: below the resolution cut")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left")

    plot_finite(ax2, x, t["e"], "o-", label="BBKS ellipticity e")
    plot_finite(ax2, x, t["p"], "s-", label="BBKS prolateness p")
    plot_finite(ax2, x, t["ell"], "--", alpha=0.5, label="ellipsoid-fit 1-c/a")
    _open_markers(ax2, x, t["e"], t["tree_identity"], color="tab:blue")
    _open_markers(ax2, x, t["p"], t["tree_identity"], color="tab:orange")
    ax2.axhline(0, color="gray", lw=0.7, ls=":")
    ax2.set_ylabel("shape"); ax2.legend(fontsize=9)

    plot_finite(ax3, x, t["axis_cos"], "o-", color="tab:green",
                label=r"major axis $|\cos\theta|$ vs snap %d" % args.snap)
    _open_markers(ax3, x, t["axis_cos"], t["tree_identity"], color="tab:green")
    _sub_res_markers(ax3, x, t["axis_cos"], t["well_resolved"], color="tab:green")
    ax3b = ax3.twinx()
    if "link_frac" in t:                 # --link particles: the main progenitor's share of the successor's members
        plot_finite(ax3b, x, t["link_frac"], "-", color="0.6", lw=0.9, label="main-progenitor share of members")
        ax3b.set_ylabel("particle share"); ax3b.set_ylim(0, 1.05)
    else:
        plot_finite(ax3b, x, t["n_tracers"], "-", color="0.6", lw=0.9, label="surviving tracers")
        ax3b.set_ylabel("tracers")
    ax3.set_ylim(0, 1.05); ax3.set_ylabel("orientation drift")
    ax3.set_xlabel(xlabel)
    h1, l1 = ax3.get_legend_handles_labels(); h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower left")

    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3)
    _finish_x(ax3, xlabel)
    fig.tight_layout()
    save_figure(fig, outdir / f"void{k}_evolution{args.tag}{_radius_suffix(args)}.png", dpi=config.TRACK_DPI,
                bbox_inches="tight")
    plt.close(fig)


BAND_MIN_VOIDS = 6


def plot_summary(summary, args, outdir, bands):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    many = len(summary) >= BAND_MIN_VOIDS
    xlabel = "1 + z"
    for k, t in summary:
        x, xlabel = _x_axis(t)
        c = "0.75" if many else f"C{k % 10}"   # one colour per void in both panels (the cycle gave e and p different ones)
        kw = dict(lw=0.6, ms=0, alpha=0.6) if many else dict(ms=3, alpha=0.8, label=f"void {k}")
        plot_finite(ax1, x, t[args.radius], "o-", color=c, **kw)
        plot_finite(ax2, x, t["e"], "o-", color=c, **kw)
        if not many:
            plot_finite(ax2, x, t["p"], "s--", ms=3, alpha=0.5, color=c)
    if many and xlabel == "1 + z":
        for ax, key, col, lab in ((ax1, args.radius, "tab:purple", "radius"), (ax2, "e", "tab:blue", "e"),
                                  (ax2, "p", "tab:orange", "p")):
            _s, x, pct = bands[key]
            ok = np.isfinite(pct[1])
            ax.plot(x[ok], pct[1][ok], "o-", color=col, ms=4, label=f"median {lab} ({len(summary)} voids)")
            ax.fill_between(x[ok], pct[0][ok], pct[2][ok], color=col, alpha=0.2, label="16-84%")
    ax1.set_ylabel(r"$R_v$ (measured) [Mpc]" if args.radius == "r_v" else r"$R_{\rm eff}$ [Mpc]"); ax1.legend(fontsize=8)
    link = "particle links" if getattr(args, "link", "trees") == "particles" else "merger-tree tracers"
    ax1.set_title(f"{args.sim} — tracked void evolution ({args.method}, void catalogues, {link}); "
                  + ("grey: single voids" if many else "solid=e, dashed=p below"))
    ax2.axhline(0, color="gray", lw=0.7, ls=":")
    ax2.set_ylabel("BBKS e, p" if many else "BBKS e (solid), p (dashed)")
    ax2.set_xlabel(xlabel); ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    _finish_x(ax2, xlabel)
    fig.tight_layout()
    save_figure(fig, outdir / f"voids_summary{args.tag}{_radius_suffix(args)}.png", dpi=config.TRACK_DPI,
                bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
