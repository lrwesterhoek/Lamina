"""The caustic skeleton of a '--ps-caustics' run: walls, filaments and nodes from the caustic_class grid. The numbers
are 'lamina skeleton''s (fractions, components, per-void shells and wall distances, the random-sphere null); this
script writes them out (.json, .txt, _voids.npz) and draws them."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from dtfelib import lamina, settings
from dtfelib.cli import make_parser, snapdir_path, snapshot_ladder
from dtfelib.cli import add_snaps_arg, add_out_arg
from dtfelib import figures as style

OUTPUT_DIR = Path(config.figures_path("caustic_skeleton"))
CLASS_COLORS = ["#f2f2f2", "#d9e6f2", "#f2b134", "#e4572e", "#7b1e3b"]   # none, k=0, k=1, k=2, k=3
CUMULATIVE = ("sheet", "line", "node")


def summary_text(summ, title=""):
    lines = [title, "=" * len(title)] if title else []
    f = summ["fractions"]
    lines.append(f"cell {summ['cell_mpc']:.4f} Mpc, connectivity {summ['connectivity']}")
    lines.append(f"{'class':12s} {'volume':>8s} {'mass':>8s}")

    def pct(v):
        return "   --  " if v is None else f"{100 * v:7.3f}%"
    for name, v in f["exclusive"].items():
        lines.append(f"{name:12s} {pct(v['volume']):>8s} {pct(v['mass']):>8s}")
    cusps = summ.get("cusp_bits_present", True)
    for name, v in f["indicator"].items():
        if name in ("cusp", "swallowtail") and not cusps:
            lines.append(f"{name:12s} {'--':>8s} {'--':>8s}")       # not computed, not zero
        else:
            lines.append(f"{name:12s} {pct(v['volume']):>8s} {pct(v['mass']):>8s}")
    if not cusps:
        lines.append("cusp/swallowtail: no bit 7/8 in this grid -- set only by --ps-caustic-cusps on the CPU deposit, or none flagged")
    lines.append("")
    for name, c in summ["components"].items():
        lines.append(f"{name}: {c['n']} component(s); the largest holds {100 * (c['largest_fraction'] or 0):.1f}% of the class; "
                     f"top sizes (cells): {c['top_cells'][:5]}")
    if summ.get("sheet_min_density"):
        lines.append(f"sheet for the void metrics: cells denser than {summ['sheet_min_density']:g} x the mean only")
    filt = summ.get("sheet_filter")
    if filt:
        lines.append(f"sheet for the void metrics: components of >= {filt['min_cells']} cells and >= "
                     f"{filt['min_mass_fraction']:g} of the mass only: {filt['kept']} of {filt['n']} kept, "
                     f"{filt['cells_removed']} cells removed")
    null = summ.get("null")
    if null:
        lines.append("")
        lines.append(f"random-sphere null: {null['draws']} draws (seed {null['seed']}), one sphere per void at a random "
                     f"cell with that void's radius; box fold {pct(null['box_fold_volume'])}, sheet {pct(null['box_sheet_volume'])}")
        lines.append(f"{'metric':12s} {'voids':>8s} {'null mean':>10s} {'null std':>9s} {'z':>7s}")

        def num(v, f):
            return format(v, f) if _finite(v) else "--"
        for name, m in null["metrics"].items():
            lines.append(f"{NULL_LABELS.get(name, name):12s} {num(m['void'], '8.4f'):>8s} {num(m['null_mean'], '10.4f'):>10s} "
                         f"{num(m['null_std'], '9.4f'):>9s} {num(m['z'], '+7.2f'):>7s}")
    return "\n".join(lines) + "\n"


NULL_LABELS = {"fold": "fold shell", "sheet": "sheet shell", "dist_r": "wall dist/R"}
NULL_DRAWS = 50                 # the random-sphere null's default realisations (a non-default count tags the set)


def _finite(v):
    """A number that is not None, NaN or infinite (the null's entries before and after json_safe)."""
    return v is not None and bool(np.isfinite(v))


def _num(v):
    """A table number as the JSON summary keeps it: None for NaN / infinity."""
    return float(v) if v is not None and np.isfinite(v) else None


def summary_of(t: dict) -> dict:
    """The summary dict (the .json) of a 'lamina skeleton' table."""
    groups, names = list(t["@fraction_groups"]), list(t["@fraction_names"])
    fr = {"exclusive": {}, "indicator": {}, "cumulative": {}}
    for g, nm, v, m in zip(groups, names, t["fraction_volume"], t["fraction_mass"]):
        fr[g][nm] = {"volume": float(v), "mass": _num(m)}
    comp = {}
    for nm in CUMULATIVE:
        top = [int(x) for x in np.asarray(t[f"{nm}_top_cells"]).ravel()]
        mass = t.get(f"{nm}_top_mass_fraction")
        comp[nm] = {"n": int(t[f"@{nm}_n"]), "largest_fraction": _num(t[f"@{nm}_largest_fraction"]), "top_cells": top,
                    "top_volume_mpc3": [float(x) for x in np.asarray(t[f"{nm}_top_volume_mpc3"]).ravel()],
                    "top_mass_fraction": None if mass is None else [_num(x) for x in np.asarray(mass).ravel()]}
    summ = {"fractions": fr, "cell_mpc": float(t["@cell_mpc"]), "connectivity": int(t["@connectivity"]), "components": comp,
            "cusp_bits_present": bool(t["@cusp_bits_present"])}
    if "@sheet_min_density" in t:
        summ["sheet_min_density"] = float(t["@sheet_min_density"])
    if "@filter_n" in t:
        summ["sheet_filter"] = {"n": int(t["@filter_n"]), "kept": int(t["@filter_kept"]),
                                "cells_removed": int(t["@filter_cells_removed"]), "min_cells": int(t["@filter_min_cells"]),
                                "min_mass_fraction": float(t["@filter_min_mass_fraction"])}
    if "@n_voids" in t:
        summ["voids"] = {"n": int(t["@n_voids"]), "fold_shell_median": _num(t["@fold_shell_median"]),
                         "dist_reff_median": _num(t["@dist_r_median"]), "beyond_cutout": int(t["@beyond_cutout"]),
                         "radius": t["@radius"], "shells": [float(x) for x in t["shells"]], "distinct": bool(t["@distinct"]),
                         "sigma_mpc": float(t["@sigma_mpc"]), "footprint_cells": int(t["@footprint_cells"])}
    if "@null_draws" in t:
        summ["null"] = {"draws": int(t["@null_draws"]), "seed": int(t["@null_seed"]),
                        "metrics": {k: {"void": _num(t[f"@null_{k}_void"]), "null_mean": _num(t[f"@null_{k}_mean"]),
                                        "null_std": _num(t[f"@null_{k}_std"]), "z": _num(t[f"@null_{k}_z"]),
                                        "draws": int(t[f"@null_{k}_draws"])} for k in NULL_LABELS},
                        "box_fold_volume": float(t["@box_fold_volume"]), "box_sheet_volume": float(t["@box_sheet_volume"]),
                        "bounded_fraction_mean": float(t["@bounded_fraction_mean"])}
    return summ


def voids_of(t: dict):
    """The per-void arrays of the _voids.npz (the keys keep their names, 'dist_reff' and 'r_eff_cells', whatever the
    radius: 'radius' says which); None without --per-void."""
    if "@n_voids" not in t:
        return None
    return {"fold": np.asarray(t["void_fold"]), "sheet": np.asarray(t["void_sheet"]), "dist_cells": np.asarray(t["void_dist_cells"]),
            "dist_reff": np.asarray(t["void_dist_r"]), "bounded": np.asarray(t["void_bounded"]).astype(bool),
            "index": np.asarray(t["void_index"]), "r_eff_cells": np.asarray(t["void_r_cells"]), "radius": t["@radius"],
            "shells": np.asarray(t["shells"], float)}


def plot_skeleton(t, summ, voids, title, path):
    """The class map of the middle z slice with the fold outlined, the components' sizes by rank, and per void the
    shell fold fraction against the nearest sheet (with the random spheres' band)."""
    ncol = 3 if voids is not None else 2
    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.6))
    ax = axes[0]
    mid = int(t["@slice_index"])
    im = ax.imshow(np.asarray(t["class_slice"]).T, origin="lower", cmap=ListedColormap(CLASS_COLORS), vmin=-0.5, vmax=4.5,
                   interpolation="nearest")
    ax.contour(np.asarray(t["fold_slice"]).T.astype(float), levels=[0.5], colors="k", linewidths=0.4)
    cb = fig.colorbar(im, ax=ax, ticks=range(5), fraction=0.046)
    cb.set_ticklabels(["none", "k=0", "k=1 wall", "k=2 filament", "k=3 node"])
    ax.set_xlabel("x [cells]"); ax.set_ylabel("y [cells]")
    style.set_title(ax, f"collapse class, slice z = {mid} (fold outlined)")
    ax = axes[1]
    for name, color in (("sheet", "#f2b134"), ("line", "#e4572e"), ("node", "#7b1e3b")):
        sizes = np.asarray(summ["components"][name]["top_cells"], dtype=float)
        if sizes.size:
            ax.plot(np.arange(1, len(sizes) + 1), sizes, "o-", color=color, label=f"{name} ({summ['components'][name]['n']} components)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("component rank"); ax.set_ylabel("size [cells]")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    style.set_title(ax, "the largest components")
    if voids is not None:
        ax = axes[2]
        ok = np.isfinite(voids["dist_reff"])
        ax.scatter(voids["fold"], voids["dist_reff"][ok] if ok.all() else np.where(ok, voids["dist_reff"], np.nan), s=8, alpha=0.6, color="#1f5fa8")
        rl = r"$R_v$" if voids.get("radius") == "r_v" else r"$R_{\rm eff}$"
        sh_ = voids.get("shells", np.array([1.0, 1.3]))
        ax.set_xlabel(f"fold fraction of the {sh_[0]:g}-{sh_[-1]:g} {rl} shells")
        ax.set_ylabel(f"distance to the nearest sheet [{rl}]")
        null = summ.get("null")
        if null:                                    # the random spheres' median, mean +- std over the draws
            mf, md = null["metrics"]["fold"], null["metrics"]["dist_r"]
            if _finite(mf["null_mean"]) and _finite(mf["null_std"]):
                ax.axvspan(mf["null_mean"] - mf["null_std"], mf["null_mean"] + mf["null_std"], color="0.5", alpha=0.25,
                           label="random spheres: median fold, mean $\\pm$ std")
            if _finite(md["null_mean"]) and _finite(md["null_std"]):
                ax.axhspan(md["null_mean"] - md["null_std"], md["null_mean"] + md["null_std"], color="tab:orange",
                           alpha=0.2, label="random spheres: median distance")
            ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        # 'distinct' from what was applied (summ['voids']), not from the radius, which would title --keep-overlaps
        # under r_v 'distinct' and the distinct r_eff sample not
        distinct = bool(summ.get("voids", {}).get("distinct", False))
        style.set_title(ax, f"{len(voids['fold'])} {'distinct ' if distinct else ''}well-resolved voids "
                            f"({int((~ok).sum())} beyond the cut-out)")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    style.save_figure(fig, path)
    plt.close(fig)


def caustic_snapshots(sim, data_root, method, prefix):
    """The snapshots of 'sim' whose snapdir holds a caustic_class grid under 'prefix' (--all-caustic); the grid is
    written once, averaged or not ('<prefix>.causticClass'), in a snapshot folder with its header."""
    if method == "dtfe":
        return []
    stem = str(prefix or "ps_output").rstrip(".")
    return snapshot_ladder(sim, data_root, require=lambda d: (Path(d) / f"{stem}.causticClass").is_file()
                           and any(Path(d).glob("combined_*.hdf5")))


def skeleton_tag(args, prefix, default_shells):
    """The file-name tag of the non-default options, so that another --connectivity, --prefix, --radius, --shells,
    --keep-overlaps or --cutout never overwrites the default set. The void options count
    only with --per-void."""
    tag = "" if prefix.rstrip(".") == "ps_output" else f"_{prefix.rstrip('.')}"
    tag += "" if args.connectivity == 26 else f"_c{args.connectivity}"
    if args.voids:
        shells = [float(x) for x in args.shells.split(",") if x.strip()]
        tag += "" if args.radius == "r_v" else "_reff"
        if shells != [float(x) for x in default_shells.split(",")]:
            tag += "_shells" + "-".join(f"{x:g}" for x in shells)
        tag += "_overlaps" if args.keep_overlaps else ""
        tag += "" if args.cutout is None else f"_cut{args.cutout}"
        tag += "" if args.null_draws == NULL_DRAWS else f"_null{args.null_draws}"     # the control
        tag += "" if not args.null_seed else f"_seed{args.null_seed}"
        tag += "" if args.min_component <= 1 else f"_min{args.min_component}"
        tag += "" if not args.min_component_mass > 0 else f"_minm{args.min_component_mass:g}"
        tag += "" if not args.sheet_min_density > 0 else f"_dens{args.sheet_min_density:g}"
        tag += f"_{settings.smoothing_tag()}" if settings.smoothing_tag() else ""   # a non-default sigma: its own files
    return tag


def main():
    parser = make_parser("The caustic skeleton (walls, filaments, nodes) from the caustic_class grid of a --ps-caustics run.")
    add_snaps_arg(parser)
    parser.add_argument("--connectivity", type=int, choices=(6, 18, 26), default=26)
    parser.add_argument("--per-void", dest="voids", action="store_true",
                        help="per void: the shell's fold fraction and the nearest sheet (pipeline catalogue)")
    parser.add_argument("--cutout", type=int, default=None,
                        help="the farthest wall distance searched, in cells: a void with no sheet that near is 'beyond the "
                             "cut-out' (default 10 smoothing lengths: R_eff is 5-7 sigma, so the old 32 cells left "
                             "almost every void beyond it)")
    parser.add_argument("--radius", choices=("r_v", "r_eff"), default="r_v",
                        help="the void radius the shells and the wall distance are in: r_v, the measured one (default), "
                             "or r_eff, the ellipsoid's (~1.75 r_v)")
    parser.add_argument("--shells", default=None,
                        help="the shells' radii in units of --radius for the fold / sheet fractions, comma-separated "
                             "(default 0.8-1.2 R_v around the wall, or 1.0-1.3 R_eff)")
    parser.add_argument("--keep-overlaps", action="store_true",
                        help="--per-void: every resolved void, not only the distinct ones (none whose centre lies inside "
                             "a deeper void's min(R_v, R_eff))")
    parser.add_argument("--null-draws", type=int, default=NULL_DRAWS,
                        help=f"--per-void: realisations of the random-sphere null (one sphere per void, at a random cell, "
                             f"with that void's radius); the voids' medians against it as z-scores (default {NULL_DRAWS}; "
                             "0: no null)")
    parser.add_argument("--null-seed", type=int, default=0, help="the null's random seed (default 0)")
    parser.add_argument("--min-component", type=int, default=0, metavar="CELLS",
                        help="--per-void: take the shells and the wall distance on sheet components of at least this many "
                             "cells only (default 0: every sheet cell)")
    parser.add_argument("--min-component-mass", type=float, default=0.0, metavar="FRACTION",
                        help="--per-void: and of at least this fraction of the box's mass (default 0)")
    parser.add_argument("--sheet-min-density", type=float, default=0.0, metavar="RHO",
                        help="--per-void: count only the sheet cells denser than RHO times the mean (default 0: every one); "
                             "the k >= 1 sheet percolates through the voids, its dense part is the walls")
    parser.add_argument("--all-caustic", action="store_true",
                        help="every snapshot of the simulation that has a caustic_class grid under this prefix "
                             "(instead of --snap / --snaps)")
    settings.add_smoothing_mpc_arg(parser)
    add_out_arg(parser, f"{OUTPUT_DIR}/<sim>")
    args = parser.parse_args()
    style.apply()
    settings.apply_smoothing_args(args, "caustic-skeleton")    # --smooth / --smooth-mpc: the --per-void catalogue's
    default_shells = "0.8,0.9,1.0,1.1,1.2" if args.radius == "r_v" else "1.0,1.1,1.2,1.3"
    if args.shells is None:
        args.shells = default_shells
    out_dir = Path(args.out).expanduser() if args.out else OUTPUT_DIR / args.sim
    method = "ps" if args.method == "auto" else args.method
    snaps = args.snaps if args.snaps else [args.snap]
    if args.all_caustic:
        snaps = caustic_snapshots(args.sim, args.data_root, method, args.prefix)
        print(f"caustic_class grids ({args.prefix or 'ps_output'}) at snapshot(s) {snaps or 'none'}")
        if len(snaps) < 2:
            print("  one snapshot shows where the walls are, not when they form at R_v: a --ps-caustics rerun of more "
                  "snapshots (050 and 033, z = 1 and 2; 25-40 min each for TNG100-3-Dark at 512^3) would add that epoch")
    extra = ["--connectivity", args.connectivity, "--radius", args.radius, "--shells", args.shells]
    if args.voids:
        extra += ["--per-void", "--null-draws", args.null_draws, "--null-seed", args.null_seed,
                  "--min-component", args.min_component, "--min-component-mass", repr(float(args.min_component_mass)),
                  "--sheet-min-density", repr(float(args.sheet_min_density))]
        if args.keep_overlaps:
            extra.append("--keep-overlaps")
        if args.cutout is not None:
            extra += ["--cutout", args.cutout]
    failed, written = [], []
    for snap in snaps:
        try:
            if not (snapdir_path(args.sim, snap, args.data_root)).is_dir():
                raise FileNotFoundError(f"no snapshot folder {snap:03d} of {args.sim}")
            t = lamina.output_table("skeleton", args.sim, snap, method, args.prefix, args.data_root, *extra,
                                    catalogue=args.voids, say=None)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            failed.append(snap)
            continue
        z = float(t["@redshift"])
        summ = summary_of(t)
        summ.update(sim=args.sim, snapshot=int(snap), redshift=z, prefix=t["@prefix"], fold_source=t["@fold_source"])
        voids = voids_of(t)
        if "@voids_error" in t:                     # asked for and not delivered: a failed snapshot, exit 1
            print(f"    voids: FAILED: {t['@voids_error']}")
            summ["voids_error"] = t["@voids_error"]
            failed.append(snap)
        base = out_dir / (f"caustic_skeleton_z{z:.2f}" + skeleton_tag(args, t["@prefix"], default_shells))  # suffixes APPENDED
        base.parent.mkdir(parents=True, exist_ok=True)
        title = f"{args.sim}  z = {z:.2f}  caustic skeleton (prefix {t['@prefix'].rstrip('.')})"
        Path(f"{base}.json").write_text(json.dumps(summ, indent=1, allow_nan=False))
        Path(f"{base}.txt").write_text(summary_text(summ, title))
        if voids is not None:
            np.savez_compressed(f"{base}_voids.npz", **voids)
        else:                                       # no --per-void, or they failed: an earlier run's file is not this set's
            Path(f"{base}_voids.npz").unlink(missing_ok=True)
        plot_skeleton(t, summ, voids, title, Path(f"{base}.png"))
        print(summary_text(summ, title))
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
