"""The FATE of the voids: a census over every snapshot of a box. 'lamina fate' links the voids by their member
particles and classifies them (src/analysis/tool_fate.cc, one HDF5 table); this script draws the census, writes the
per-void table and the npz."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dtfelib import config
from dtfelib import pipeline
from dtfelib import lamina
from dtfelib.cli import make_parser, use_data_root, snapshot_ladder, add_snaps_arg, add_out_arg
from dtfelib import figures as style

FIGURE_ROOT = Path(config.figures_path("void_fate"))
CLASS_COLORS = {"survive": "tab:green", "merge": "tab:blue", "unresolved": "yellowgreen", "split": "tab:orange",
                "vanish": "0.55"}
# drawing order: the voids that live on (followed, then not), split, and the real vanishing on top
PLOT_ORDER = ("survive", "merge", "unresolved", "split", "vanish")
CLASS_LABELS = {"unresolved": "unresolved (lives on in an unfollowed minimum)"}
CLASSES = ("survive", "merge", "split", "vanish", "unresolved")     # lamina fate's class codes 0..4
CLASS_CODE = {c: i for i, c in enumerate(CLASSES)}
LINK_VERSION = 2         # descendants from the whole pool (lagrangian.LINK_VERSION's meaning)
REF_SNAP = 33            # z = 2: the start of the direct link to the last snapshot (--ref-snap)


def peak_rss_gb() -> float:
    """This process's peak resident memory (ru_maxrss: bytes on macOS, kB on Linux)."""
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
    vanish), and how many have none in any."""
    v = fate["cls"] == CLASS_CODE["vanish"]
    if not v.any():
        return ""
    return (f"   (vanished: median largest share {np.median(fate['f_max'][v]):.2f}, "
            f"{int((fate['f_max'][v] == 0).sum())} with no member in any void)")


def zlab(z) -> str:
    """A redshift for a label: z = 2.2e-16 (snapshot 99's header) reads as 0."""
    return "0" if abs(z) < 1e-3 else f"{z:.2g}"


def class_counts(fate) -> dict:
    return {c: int((fate["cls"] == i).sum()) for i, c in enumerate(CLASSES)}


def class_fraction_in_bins(x, cls, edges):
    """(fraction per class per bin (5, nb), count per bin)."""
    b = np.digitize(x, edges) - 1
    ok = (b >= 0) & (b < edges.size - 1) & np.isfinite(x)
    n = np.bincount(b[ok], minlength=edges.size - 1).astype(float)
    frac = np.zeros((len(CLASSES), edges.size - 1))
    for i in range(len(CLASSES)):
        c = np.bincount(b[ok & (cls == i)], minlength=edges.size - 1)
        frac[i] = np.divide(c, n, out=np.zeros_like(n), where=n > 0)
    return frac, n


FATE_KEYS = ("cls", "desc", "in_sample", "f_desc", "f_max", "f_second", "f_sample", "n_split", "n_main", "desc_row",
             "desc_in_sample", "enclosed_delta")


def _interval(t, pre, ia, ib) -> dict:
    """One link of a 'lamina fate' table: the progenitor snapshot's followed voids and their fates."""
    fate = {k: np.asarray(t[f"{pre}{k}"]) for k in FATE_KEYS}
    fate["in_sample"] = fate["in_sample"].astype(bool)
    a = f"snap{ia}_"
    return {"snap_a": int(t["snaps"][ia]), "snap_b": int(t["snaps"][ib]), "z_a": float(t["redshift"][ia]),
            "z_b": float(t["redshift"][ib]), "rows": np.asarray(t[f"{a}rows"]),
            "pos_mpc": np.asarray(t[f"{a}pos_mpc"]).reshape(-1, 3), "r_v_mpc": np.asarray(t[f"{a}r_v_mpc"]),
            "delta_c": np.asarray(t[f"{a}delta_c"]), "n_members": np.asarray(t[f"{pre}link_n_prog_members"]),
            "fate": fate}


def census_of(t):
    """(intervals, direct, chain) of a 'lamina fate' table: intervals in time order, the direct link or None, and
    per progenitor snapshot the fraction of its voids with a followed main-descendant chain to the last snapshot."""
    intervals = [_interval(t, f"int{i}_", int(t[f"@int{i}_a"]), int(t[f"@int{i}_b"]))
                 for i in range(int(t["@n_intervals"]))]
    direct = _interval(t, "direct_", int(t["@direct_a"]), int(t["@direct_b"])) if int(t["@has_direct"]) else None
    chain = {"snaps": np.asarray(t["snaps"])[np.asarray(t["chain_snap_index"], dtype=int)],
             "frac": np.asarray(t["chain_frac"], dtype=float), "n": np.asarray(t["chain_n"], dtype=int)}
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


def plot_census(intervals, direct, chain, args, path, sigma_mpc):
    style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ax = axes[0, 0]
    labels = [f"{zlab(iv['z_a'])}$\\to${zlab(iv['z_b'])}" for iv in intervals]
    bottom = np.zeros(len(intervals))
    for c in PLOT_ORDER:
        h = np.array([(iv["fate"]["cls"] == CLASS_CODE[c]).sum() for iv in intervals], dtype=float)
        ax.bar(np.arange(len(intervals)), h, bottom=bottom, color=CLASS_COLORS[c], label=CLASS_LABELS.get(c, c),
               width=0.75)
        bottom += h
    ax.set_xticks(np.arange(len(intervals)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_xlabel("interval (redshift)")
    ax.set_ylabel("distinct resolved voids (progenitors)")
    # above the bars: 'best' puts it over the middle intervals (TNG100 --exclusive), the late ones are short
    ax.set_ylim(0, bottom.max() * 1.45 if bottom.size and bottom.max() > 0 else 1.0)
    ax.legend(fontsize=8, loc="upper right", ncol=2)

    ax = axes[0, 1]
    zs = np.array([iv["z_a"] for iv in intervals])
    ax.plot(np.log10(1 + zs), chain["frac"], "o-", color="tab:green",
            label="followed main descendant to the last snapshot")
    for x, y, nn in zip(np.log10(1 + zs), chain["frac"], chain["n"]):
        ax.annotate(f"{nn}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    if direct is not None:
        f = direct["fate"]
        frac_d = float(np.isin(f["cls"], (CLASS_CODE["survive"], CLASS_CODE["merge"])).mean()) \
            if f["cls"].size else np.nan
        ax.plot(np.log10(1 + direct["z_a"]), frac_d, "s", mfc="none", color="tab:blue", ms=9,
                label=f"direct link z={zlab(direct['z_a'])} $\\to$ {zlab(direct['z_b'])}")
    ax.set_xlabel(r"$\log_{10}(1+z)$ of the progenitor snapshot")
    ax.set_ylabel("fraction surviving (survive or merge)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=9)

    rv = np.concatenate([iv["r_v_mpc"] / sigma_mpc for iv in intervals])
    dc = np.concatenate([iv["delta_c"] for iv in intervals])
    cls = np.concatenate([iv["fate"]["cls"] for iv in intervals])
    for ax, x, edges, xlab in ((axes[1, 0], rv, np.geomspace(max(np.nanmin(rv), 1e-3), np.nanmax(rv) * 1.0001, 8)
                                if rv.size else np.array([0.0, 1.0]), r"progenitor $R_v$ / $\sigma$ (smoothing length)"),
                               (axes[1, 1], dc, np.linspace(np.nanmin(dc), np.nanmax(dc) * (1 - 1e-9) + 1e-9, 8)
                                if dc.size else np.array([0.0, 1.0]), r"progenitor central $\delta$ (smoothed)")):
        frac, n = class_fraction_in_bins(x, cls, edges)
        mid = np.sqrt(edges[1:] * edges[:-1]) if ax is axes[1, 0] else 0.5 * (edges[1:] + edges[:-1])
        bottom = np.zeros(mid.size)
        width = np.diff(edges) * 0.9
        for c in PLOT_ORDER:
            i = CLASS_CODE[c]
            ax.bar(edges[:-1] + 0.05 * np.diff(edges), frac[i], width=width, bottom=bottom, align="edge",
                   color=CLASS_COLORS[c], label=c)
            bottom += frac[i]
        for m, nn in zip(mid, n):
            if nn:
                ax.annotate(f"{int(nn)}", (m, 1.0), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=8)
        if ax is axes[1, 0]:
            ax.set_xscale("log")
        ax.set_xlabel(xlab)
        ax.set_ylabel("class fraction (all intervals)")
        ax.set_ylim(0, 1.08)
    style.set_suptitle(fig, f"{args.sim}: fate of the distinct resolved voids (Lagrangian particle links"
                            f"{', exclusive members' if getattr(args, 'exclusive', False) else ''})")
    fig.tight_layout()
    style.save_figure(fig, path)
    plt.close(fig)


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
    pipeline.add_smoothing_mpc_arg(parser)
    args = parser.parse_args(argv)
    pipeline.apply_smoothing_args(args, "void-fate")
    use_data_root(args.data_root)
    ladder = args.snaps or snapshot_ladder(args.sim)
    with tempfile.TemporaryDirectory(prefix="fate_") as work:
        try:
            t = fate_table(args.sim, ladder, args, work)
        except RuntimeError as e:
            raise SystemExit(f"{args.sim}: {e}")
    tag = str(t["@link_tag"])                     # name_tag's rule, as lamina applied it to the grid set
    intervals, direct, chain = census_of(t)
    sigma = float(t["@snap0_sigma_mpc"])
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
    outdir = args.out or (FIGURE_ROOT / args.sim / pipeline.smoothing_tag())
    outdir.mkdir(parents=True, exist_ok=True)
    plot_census(intervals, direct, chain, args, outdir / f"fate_census{tag_out}.png", sigma)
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
    print(f"-> {outdir}/fate_census{tag_out}.png, fate_table{tag_out}.csv, fate_census{tag_out}.npz  "
          f"(peak memory {peak_rss_gb():.1f} GB)")


if __name__ == "__main__":
    main()
