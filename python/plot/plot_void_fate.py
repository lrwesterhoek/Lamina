"""The FATE of the voids: a census over every snapshot of a box. 'lamina fate' links the voids by their member
particles and classifies them (src/analysis/tool_fate.cc, one HDF5 table); this script draws the census, writes the
per-void table and the npz."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from dtfelib import config
from dtfelib import settings
from dtfelib import lamina
from dtfelib.cli import make_parser, use_data_root, snapshot_ladder, add_snaps_arg, add_out_arg
from dtfelib import figures as style

FIGURE_ROOT = Path(config.figures_path("void_fate"))
CLASS_COLORS = {"survive": style.COLORS[0], "merge": style.COLORS[2], "unresolved": "#c9a3d1", "split": style.COLORS[1],
                "vanish": "#a8a8a8"}
# drawing order: the voids that live on (followed, then not), split, and the real vanishing on top
PLOT_ORDER = ("survive", "merge", "unresolved", "split", "vanish")
CLASS_LABELS = {"survive": "lives on", "merge": "merged", "unresolved": "lives on, not followed", "split": "split",
                "vanish": "vanished"}
CLASSES = ("survive", "merge", "split", "vanish", "unresolved")     # lamina fate's class codes 0..4
CLASS_CODE = {c: i for i, c in enumerate(CLASSES)}
LINK_VERSION = 2         # descendants from the whole pool (lagrangian.LINK_VERSION's meaning)
REF_SNAP = 33            # z = 2: the start of the direct link to the last snapshot (--ref-snap)


def peak_rss_gb() -> float:
    """This process's peak resident memory (ru_maxrss: bytes on macOS, kB on Linux; psutil's peak working set on
    Windows, which has no resource module)."""
    if sys.platform == "win32":
        import psutil
        return getattr(psutil.Process().memory_info(), "peak_wset", 0) / (1 << 30)
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 30) if sys.platform == "darwin" else r / (1 << 20)


def name_tag(method, prefix) -> str:
    """'' for PS-DTFE's default grids, else '_<method>' or '_<prefix>' (lagrangian.link_tag's rule, which
    plot_void_tracking's link files carry)."""
    default_prefix = {"ps": "ps_output", "dtfe": "output"}
    p = str(prefix or "").rstrip(".")
    g = method if p in ("", default_prefix.get(method)) else p
    return "" if g == "ps" else f"_{g}"


def _vanish_note(fate) -> str:
    """How the vanished voids vanished: the median largest share of their matter that is still in ONE void of the
    next snapshot (any minimum: a void living on in an unfollowed minimum is 'unresolved', not a
    vanish), and how many have none in any (lamina fate's numbers)."""
    if not fate["class_counts"][CLASS_CODE["vanish"]]:
        return ""
    return (f"   (vanished: median largest share {fate['vanish_f_max_median']:.2f}, "
            f"{fate['vanish_no_member']} with no member in any void)")


def zlab(z) -> str:
    """A redshift for a label: z = 2.2e-16 (snapshot 99's header) reads as 0."""
    return "0" if abs(z) < 1e-3 else f"{z:.2g}"


def class_counts(fate) -> dict:
    return {c: int(fate["class_counts"][i]) for i, c in enumerate(CLASSES)}


FATE_KEYS = ("cls", "desc", "in_sample", "f_desc", "f_max", "f_second", "f_sample", "n_split", "n_main", "desc_row",
             "desc_in_sample", "enclosed_delta")


def _interval(t, pre, ia, ib) -> dict:
    """One link of a 'lamina fate' table: the progenitor snapshot's followed voids and their fates."""
    fate = {k: np.asarray(t[f"{pre}{k}"]) for k in FATE_KEYS}
    fate["in_sample"] = fate["in_sample"].astype(bool)
    fate["class_counts"] = np.asarray(t[f"{pre}class_counts"], dtype=int)
    fate["vanish_f_max_median"] = float(t[f"@{pre}vanish_f_max_median"])
    fate["vanish_no_member"] = int(t[f"@{pre}vanish_no_member"])
    fate["survive_fraction"] = float(t[f"@{pre}survive_fraction"])
    a = f"snap{ia}_"
    return {"snap_a": int(t["snaps"][ia]), "snap_b": int(t["snaps"][ib]), "z_a": float(t["redshift"][ia]),
            "z_b": float(t["redshift"][ib]), "rows": np.asarray(t[f"{a}rows"]),
            "pos_mpc": np.asarray(t[f"{a}pos_mpc"]).reshape(-1, 3), "r_v_mpc": np.asarray(t[f"{a}r_v_mpc"]),
            "delta_c": np.asarray(t[f"{a}delta_c"]), "n_members": np.asarray(t[f"{pre}link_n_prog_members"]),
            "fate": fate}


def census_of(t):
    """(intervals, direct, chain) of a 'lamina fate' table: intervals in time order, the direct link or None, and
    per progenitor snapshot the fraction of its voids with a followed main-descendant chain to the last snapshot
    (with the class fractions by R_v and central delta, 'bins')."""
    intervals = [_interval(t, f"int{i}_", int(t[f"@int{i}_a"]), int(t[f"@int{i}_b"]))
                 for i in range(int(t["@n_intervals"]))]
    direct = _interval(t, "direct_", int(t["@direct_a"]), int(t["@direct_b"])) if int(t["@has_direct"]) else None
    chain = {"snaps": np.asarray(t["snaps"])[np.asarray(t["chain_snap_index"], dtype=int)],
             "frac": np.asarray(t["chain_frac"], dtype=float), "n": np.asarray(t["chain_n"], dtype=int),
             "bins": {k: (np.asarray(t[f"census_{k}_edges"]), np.asarray(t[f"census_{k}_frac"]),
                          np.asarray(t[f"census_{k}_n"])) for k in ("rv", "dc")}}
    return intervals, direct, chain


def fate_table(sim, snaps, args, work, log=print) -> dict:
    """'lamina fate' over the snapshots of 'snaps' that hold the run's grid set (in time order; one without its merged
    particle file is left out by lamina, said): its table."""
    paths, est = [], []
    for s in sorted(snaps):
        if not lamina.has_grids(sim, s, args.method, args.prefix, args.data_root):
            log(f"  snap {s:3d}: left out (no {args.method} grids)")
            continue
        a = lamina.output_args(sim, s, args.method, args.prefix, args.data_root)
        paths.append(a[0])
        est = a[1:]
    if len(paths) < 2:
        raise SystemExit(f"fewer than two snapshots of {sim} with field grids: nothing to link")
    path = Path(work) / "fate.h5"
    chunk = os.environ.get("LAMINA_FATE_CHUNK")
    lamina.run("fate", *paths, *est, "-o", path, "--ref-snap", int(args.ref_snap),
               *(["--exclusive"] if args.exclusive else []), *(["--chunk", int(chunk)] if chunk else []),
               *lamina.catalogue_args(), say=log)
    return lamina.read_table(path)


def write_table(intervals, path, exclusive=False):
    cols = ("snap_a", "z_a", "snap_b", "z_b", "row", "x_mpc", "y_mpc", "z_mpc", "r_v_mpc", "delta_c", "n_members",
            "enclosed_delta", "fate", "desc_row", "desc_in_sample", "desc_n_main", "f_desc", "f_max", "f_second",
            "f_sample", "n_split")
    with open(path, "w") as f:
        f.write(f"# void fate per interval (plot_void_fate.py, lamina fate, {time.strftime('%Y-%m-%d')}); SURVIVE_FRAC "
                f"0.5, SPLIT_FRAC 0.25; members = particles within R_v of the centre, at most 15 smoothing lengths "
                f"(r_v_mpc: the catalogue's R_v, uncapped)"
                f"{' (exclusive: each to its nearest centre in R_v units)' if exclusive else ''}; "
                f"row / desc_row = catalogue rows (desc_row: any minimum of the next catalogue with a usable "
                f"radius; desc_in_sample 1 = a followed void, 0 = not, -1 = no descendant); desc_n_main = progenitors "
                f"passing >= SURVIVE_FRAC to it (>= 2: a merge); f_desc = its share, f_max / f_second = the two largest "
                f"over every void, f_sample = the largest in a followed void; enclosed_delta = members / mean - 1\n")
        f.write(",".join(cols) + "\n")
        for iv in intervals:
            fate = iv["fate"]
            for k, row in enumerate(iv["rows"]):
                vals = (iv["snap_a"], f"{iv['z_a']:.4f}", iv["snap_b"], f"{iv['z_b']:.4f}", int(row),
                        *(f"{v:.4f}" for v in iv["pos_mpc"][k]), f"{iv['r_v_mpc'][k]:.4f}",
                        f"{iv['delta_c'][k]:.4f}", int(iv["n_members"][k]), f"{fate['enclosed_delta'][k]:.4f}",
                        CLASSES[fate["cls"][k]], int(fate["desc_row"][k]), int(fate["desc_in_sample"][k]),
                        int(fate["n_main"][k]), f"{fate['f_desc'][k]:.4f}", f"{fate['f_max'][k]:.4f}",
                        f"{fate['f_second'][k]:.4f}", f"{fate['f_sample'][k]:.4f}", int(fate["n_split"][k]))
                f.write(",".join(str(v) for v in vals) + "\n")


def plot_census(intervals, direct, chain, args, path):
    """'<path>_<counts|survival|by_size|by_depth>.png'."""
    def stacked(ax, left, width, heights):
        bottom = np.zeros(len(left))
        for c in PLOT_ORDER:
            h = heights[CLASS_CODE[c]]
            ax.bar(left, h, width, bottom=bottom, align="edge", color=CLASS_COLORS[c], ec="white", lw=0.6, label=CLASS_LABELS[c])
            bottom = bottom + h
        handles, labels = ax.get_legend_handles_labels()       # beside the axes, in the order of the stack
        ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.01, 1.0))

    def done(fig, ax, name, heading):
        style.title(ax, heading, args.sim)
        style.save_figure(fig, style.part(path, name))

    fig, ax = style.line_figure()
    stacked(ax, np.arange(len(intervals)) - 0.4, 0.8,
            np.array([iv["fate"]["class_counts"] for iv in intervals], dtype=float).reshape(len(intervals), -1).T)
    ax.set_xticks(np.arange(len(intervals)), [f"{zlab(iv['z_a'])} – {zlab(iv['z_b'])}" for iv in intervals], rotation=45,
                  ha="right", rotation_mode="anchor")
    ax.set(xlabel="from redshift – to redshift", ylabel="number of voids")
    done(fig, ax, "counts", "what becomes of the voids")

    fig, ax = style.line_figure()
    zs = np.array([iv["z_a"] for iv in intervals])
    style.line(ax, 1 + zs, chain["frac"], color=style.COLORS[0], label="followed snapshot by snapshot")
    if direct is not None:
        style.line(ax, [1 + direct["z_a"]], [direct["fate"]["survive_fraction"]], color=style.COLORS[1], ls="", marker="s", ms=7,
                   label="linked directly")
    style.redshift_axis(ax, zs)
    ax.set(ylabel="voids still there at the last snapshot", ylim=(0, 1.02))
    style.percent(ax.yaxis)
    style.legend(ax)
    done(fig, ax, "survival", "voids that survive")

    for name, key, xlab in (("by_size", "rv", "void radius $R_v$ / smoothing length"),
                            ("by_depth", "dc", style.MAP_LABELS["delta"] + " at the centre")):
        edges, frac, _n = chain["bins"][key]
        fig, ax = style.line_figure()
        stacked(ax, edges[:-1], np.diff(edges), np.nan_to_num(np.asarray(frac, dtype=float)))
        if key == "rv":
            ax.set_xscale("log")
            style.log_ticks(ax.xaxis)
        ax.set(xlabel=xlab, ylabel="share of the voids", xlim=(edges[0], edges[-1]), ylim=(0, 1))
        style.percent(ax.yaxis)
        done(fig, ax, name, "what becomes of the voids")


def main(argv=None):
    parser = make_parser("Fate census of the voids: link every snapshot's distinct resolved voids to every void of "
                         "the next snapshot by their member particles (survive, merge, unresolved, split, vanish).")
    add_snaps_arg(parser, nargs="+", help="snapshots to link, in time order (default: every snapshot of the ladder with "
                                          "a combined snapshot file and field grids)")
    parser.add_argument("--ref-snap", type=int, default=REF_SNAP,
                        help=f"also link this snapshot directly to the last one (default {REF_SNAP}, z = 2)")
    parser.add_argument("--exclusive", action="store_true",
                        help="give a particle inside several voids' spheres to the one whose centre is nearest in "
                             "units of its R_v (a partition of the matter: overlapping high-z voids then cannot both "
                             "pass half their matter to one descendant); files tagged '_exclusive'")
    add_out_arg(parser, help="write the figure, table and npz into this folder instead")
    settings.add_smoothing_mpc_arg(parser)
    args = parser.parse_args(argv)
    style.apply()
    settings.apply_smoothing_args(args, "void-fate")
    use_data_root(args.data_root)
    ladder = args.snaps or snapshot_ladder(args.sim)
    with tempfile.TemporaryDirectory(prefix="fate_") as work:
        try:
            t = fate_table(args.sim, ladder, args, work)
        except RuntimeError as e:
            raise SystemExit(f"{args.sim}: {e}")
    tag = str(t["@link_tag"])                     # name_tag's rule, as lamina applied it to the grid set
    intervals, direct, chain = census_of(t)
    for iv in intervals:
        cc = class_counts(iv["fate"])
        print(f"  z {iv['z_a']:5.2f} -> {iv['z_b']:5.2f} (snap {iv['snap_a']:3d} -> {iv['snap_b']:3d}): "
              f"{iv['rows'].size:4d} voids: " + "  ".join(f"{c} {cc[c]}" for c in CLASSES) + _vanish_note(iv["fate"]))
    last = int(t["snaps"][-1])
    for s, fr, nn, iv in zip(chain["snaps"], chain["frac"], chain["n"], intervals):
        print(f"  voids of snap {s:3d} (z={iv['z_a']:5.2f}) with a followed main-descendant chain to snap {last}: "
              f"{fr:.3f} of {nn}")
    if direct is not None:
        cc = class_counts(direct["fate"])
        print(f"  direct link snap {direct['snap_a']} -> {direct['snap_b']}: " + "  ".join(f"{c} {cc[c]}" for c in CLASSES))

    tag_out = tag + ("_exclusive" if args.exclusive else "")
    outdir = args.out or (FIGURE_ROOT / args.sim / settings.smoothing_tag())
    outdir.mkdir(parents=True, exist_ok=True)
    plot_census(intervals, direct, chain, args, outdir / f"fate_census{tag_out}.png")
    write_table(intervals, outdir / f"fate_table{tag_out}.csv", args.exclusive)
    counts = np.array([[class_counts(iv["fate"])[c] for c in CLASSES] for iv in intervals])
    np.savez_compressed(
        outdir / f"fate_census{tag_out}.npz", classes=np.array(CLASSES),
        snap_a=np.array([iv["snap_a"] for iv in intervals]), snap_b=np.array([iv["snap_b"] for iv in intervals]),
        z_a=np.array([iv["z_a"] for iv in intervals]), z_b=np.array([iv["z_b"] for iv in intervals]),
        counts=counts, chain_snaps=chain["snaps"], chain_frac=chain["frac"], chain_n=chain["n"],
        survive_frac=float(t["@survive_frac"]), split_frac=float(t["@split_frac"]), sim=args.sim,
        exclusive=args.exclusive, link_version=LINK_VERSION,
        **({} if direct is None else {"direct_snaps": np.array([direct["snap_a"], direct["snap_b"]]),
                                      "direct_counts": np.array([class_counts(direct["fate"])[c] for c in CLASSES])}))
    print(f"-> {outdir}/fate_census{tag_out}_*.png, fate_table{tag_out}.csv, fate_census{tag_out}.npz  "
          f"(peak memory {peak_rss_gb():.1f} GB)")


if __name__ == "__main__":
    main()
