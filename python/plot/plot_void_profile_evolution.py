"""The void profiles across cosmic time on ONE figure, and the universal-profile fits per R_v bin and redshift.
'lamina profiles' measures each snapshot (its table, kept under per_snapshot/, holds the per-void profiles) and
re-derives the overlay stack and the fits from those tables (--restack); this script draws them. A table that was measured
from the very grids there are now, with the same catalogue settings, sample, radius and points, is not measured again
(lamina profiles --reuse decides that; --measure does anyway)."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

from dtfelib import config
from dtfelib import lamina, names, settings
from dtfelib.cli import make_parser, use_data_root, require_data_root, snapshot_ladder
from dtfelib.cli import add_snaps_arg, add_out_arg, add_rv_definition_arg, add_list_arg
from dtfelib import figures as style

FOLDER = "void_profile_evolution"
OUTPUT_DIR = Path(config.figures_path(FOLDER))
DEFAULT_RV_RANGE = (2.5, 5.0)              # the overlay's R_v bin in smoothing lengths (the middle of DEFAULT_EDGES_SIGMA)
RATIO_X = (0.5, 1.0)                       # panel (d): v_r / v_lin at these r / R_v
DEFINITIONS = tuple(names.R_V_DEFINITIONS)
_PER_VOID = ("density", "v_r", "single", "single_interior", "r_mpc", "r_v_mpc", "r_eff_mpc", "index", "delta_c")


def grids_tag(method: str, prefix) -> str:
    """'' for PS-DTFE's default grids, else '_dtfe' / '_<prefix>' (plot_void_population's rule)."""
    if prefix:
        return "_" + str(prefix).rstrip(".")
    return "" if method in ("ps", "auto") else f"_{method}"


def options_tag(args) -> str:
    return ("_deep" if args.sample == "deep" else "") + ("_overlaps" if args.keep_overlaps else "") \
        + ("" if args.rv_definition == "crossing" else f"_rv{args.rv_definition}")


def find_snapshots(folder: Path, tag: str) -> dict:
    """{snap: path} of the per-snapshot tables with exactly this tag (profiles_099.h5 is not profiles_099_deep.h5)."""
    rx = re.compile(r"profiles_(\d{3})" + re.escape(tag) + r"\.h5$")
    out = {}
    for p in sorted(folder.glob("profiles_*.h5")) if folder.is_dir() else []:
        m = rx.match(p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def restack(path: Path, work: Path, rv_mpc: tuple, edges, n_boot: int, min_count: int) -> dict:
    """One snapshot's table re-derived with this run's overlay bin, fit edges, bootstrap and minimum count."""
    lamina.run("profiles", "--restack", path, "-o", work, "--overlay", repr(float(rv_mpc[0])), repr(float(rv_mpc[1])),
               "--n-boot", n_boot, "--min-count", min_count, *(["--edges", *map(repr, map(float, edges))] if edges else []),
               say=None)
    return lamina.read_table(work)


def evolution_entry(t: dict, min_count: int) -> dict:
    """Panels (a)-(d) of one snapshot from its table's overlay: the stack (v_r in each void's a H R_v), linear theory,
    v_r / v_lin at RATIO_X and the interior single-stream fractions, each with its band."""
    e = {"z": float(t["@redshift"]), "count": int(t["@overlay_count"]), "bins": np.asarray(t["bins"]),
         "single_box": float(t["@single_box"])}
    st = {}
    for k in ("density", "v_r", "single"):
        if f"overlay_{k}_mean" in t:
            st[k] = {q: np.asarray(t[f"overlay_{k}_{q}"])[None, :] for q in ("mean", "lo", "hi")}
    e["stack"] = st
    if e["count"] >= min_count:
        if "overlay_v_lin" in t:
            e["v_lin"] = np.asarray(t["overlay_v_lin"])
            e["ratio"] = {float(xv): tuple(float(v) for v in row) for xv, row in zip(t["overlay_ratio_x"], t["overlay_ratio"])}
        if "overlay_interior" in t:
            e["interior"] = {float(xv): tuple(float(v) for v in row) for xv, row in zip(t["interior_x"], t["overlay_interior"])}
    return e


def fit_rows(t: dict, snap: int) -> list:
    """The HSW fit of each R_v bin of one snapshot's table, as rows of the fits table."""
    names = list(t["hsw_param_names"])
    edges = np.asarray(t["edges"], dtype=float)
    rows = []
    for i in range(len(edges) - 1):
        rows.append({"params": dict(zip(names, map(float, t["hsw_params"][i]))),
                     "errors": dict(zip(names, map(float, t["hsw_errors"][i]))),
                     "chi2_dof": float(t["hsw_chi2_dof"][i]), "n_shells": int(t["hsw_n_shells"][i]),
                     "ok": bool(t["hsw_ok"][i]), "constrained": bool(t["hsw_constrained"][i]),
                     "at_bound": [k for k, b in zip(names, t["hsw_at_bound"][i]) if b],
                     "edges": [float(edges[i]), float(edges[i + 1])], "count": int(t["count"][i]),
                     "mean_r_mpc": float(t["hsw_mean_r_mpc"][i]), "snap": int(snap), "z": float(t["@redshift"]),
                     "bin": i})
    return rows


def plot_evolution(ev: dict, sim: str, path: Path, rv_text: str, min_count: int) -> None:
    """Four figures, '<path>_<name>.png': the stacked density and outflow of each redshift, and against redshift the share of
    the voids with one stream and the outflow over linear theory's."""
    snaps = [s for s in sorted(ev, key=lambda s: -ev[s]["z"]) if ev[s]["count"] >= min_count]
    z = np.array([ev[s]["z"] for s in snaps])
    for k, name, ylabel, ref in (("density", "density", style.MAP_LABELS["density"], 1.0),
                                 ("v_r", "outflow", "outflow velocity / ($aHR_v$)", 0.0)):
        have = [s for s in snaps if k in ev[s]["stack"]]
        if have or k == "density":
            fig, ax = style.line_figure()
            for s, (color, label) in zip(have, style.by_redshift(ax, [ev[s]["z"] for s in have]) if have else ()):
                st = ev[s]["stack"][k]
                style.line(ax, ev[s]["bins"], st["mean"][0], color=color, label=label, marker=None, band=(st["lo"][0], st["hi"][0]))
                if k == "v_r":
                    ax.plot(ev[s]["bins"], ev[s]["v_lin"], "--", color=color, lw=1.2)
            if k == "v_r":
                style.dashed(ax, "linear theory")
                ax.legend()
            style.legend(ax)
            if not have:
                style.nothing(ax, f"no snapshot with {min_count} voids of {rv_text}")
            style.level(ax, ref)
            style.level(ax, x=1)
            ax.set(xlabel="distance from the centre r/$R_v$", ylabel=ylabel)
            style.title(ax, f"{name} around voids of {rv_text}", sim)
            style.save_figure(fig, style.part(path, k))

    box = np.array([ev[s]["single_box"] for s in snaps], dtype=float)
    for key, name, ylabel, xs, inside in (
            ("interior", "single_stream", "share of the volume with one stream", (0.5, 1.0), "inside {} $R_v$"),
            ("ratio", "against_linear", "outflow velocity / linear theory's", RATIO_X, "at {} $R_v$")):
        if not any(ev[s].get(key) for s in snaps):
            continue
        fig, ax = style.line_figure()
        for xv in xs:
            pts = [(ev[s]["z"], *ev[s][key][xv]) for s in snaps if xv in ev[s].get(key, {})]
            if pts:
                p = np.array(pts)
                style.line(ax, 1 + p[:, 0], p[:, 1], band=(p[:, 2], p[:, 3]), label=inside.format(f"{xv:g}"))
        if key == "interior":
            if np.isfinite(box).any():
                style.line(ax, 1 + z, box, color=style.MUTED, ls="--", marker=None, label="the whole box")
            style.percent(ax.yaxis)
        else:
            style.level(ax, 1)
        style.redshift_axis(ax, z)
        ax.set_ylabel(ylabel)
        ax.legend()
        style.title(ax, f"voids of {rv_text}", sim)
        style.save_figure(fig, style.part(path, name))


def plot_fits(rows: list, edges: list, sim: str, path: Path) -> None:
    """A figure per parameter of the profile fit, '<path>_<parameter>.png', a line per R_v bin. A fit with a parameter on its
    bound or an error above its value is in the table, not drawn."""
    labels = {"delta_c": "central contrast $δ_c$", "r_s": "scale radius $r_s/R_v$", "alpha": "inner slope α", "beta": "outer slope β"}
    nbin = len(edges) - 1
    drawn = [r for r in rows if r["constrained"]]
    for k in names.HSW_PARAMS:
        fig, ax = style.line_figure()
        for i, color in enumerate(style.shades(nbin)):
            sel = sorted((r for r in drawn if r["bin"] == i), key=lambda r: r["z"])
            if sel:
                style.line(ax, [1 + r["z"] for r in sel], [r["params"][k] for r in sel], color=color,
                           err=[r["errors"][k] for r in sel], label=f"$R_v$ = {edges[i]:.3g} – {edges[i + 1]:.3g} Mpc")
        if drawn:
            style.redshift_axis(ax, [r["z"] for r in drawn])
            ax.legend()
        else:
            style.nothing(ax, "no constrained fit")
        ax.set_ylabel(labels[k])
        style.title(ax, "profile fit of Hamaus et al. (2014)", sim)
        style.save_figure(fig, style.part(path, k))


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json_safe(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def write_tables(base: Path, meta: dict, rows: list, ev: dict) -> None:
    """profile_fits.json (strict JSON, NaN = null) and profile_fits.txt (one row per snapshot and R_v bin)."""
    single = [{"snap": int(s), "z": e["z"], "count": e["count"], "single_box": e["single_box"],
               **{f"f_ss_lt_{xv:g}Rv": dict(zip(("mean", "lo", "hi"), v)) for xv, v in e.get("interior", {}).items()},
               **{f"v_over_vlin_at_{xv:g}Rv": dict(zip(("mean", "lo", "hi"), v)) for xv, v in e.get("ratio", {}).items()}}
              for s, e in sorted(ev.items(), key=lambda t: -t[1]["z"])]
    doc = {**meta, "fits": rows, "overlay": single}
    tmp = base.with_name(base.name + ".json.tmp")
    tmp.write_text(json.dumps(_json_safe(doc), indent=1, allow_nan=False))
    tmp.replace(base.with_suffix(".json"))
    lines = [f"# {meta['sim']} {meta['method']}  HSW 2014 fits to the stacked rho/rho_bar of the {meta['what']} voids "
             f"(sigma = {meta['sigma_mpc']:.4g} Mpc, R_v definition {meta['definition']}); errors 1 sigma from "
             "curve_fit with the stack's scatter",
             f"# {'snap':>4} {'z':>6} {'R_v bin [Mpc]':>14} {'n':>4} {'delta_c':>16} {'r_s/R_v':>16} {'alpha':>16} "
             f"{'beta':>16} {'chi2/dof':>8}"]
    for r in sorted(rows, key=lambda r: (-r["z"], r["bin"])):
        def pe(k):
            return f"{r['params'][k]:7.3f} +- {r['errors'][k]:5.3f}" if r["ok"] else f"{'-':>16}"
        flag = "" if r["constrained"] or not r["ok"] else \
            ("  at bound: " + ",".join(r["at_bound"]) if r["at_bound"] else "  unconstrained")
        lines.append(f"  {r['snap']:4d} {r['z']:6.2f} {r['edges'][0]:6.2f}-{r['edges'][1]:6.2f} {r['count']:5d} "
                     + " ".join(pe(k) for k in names.HSW_PARAMS) + f" {r['chi2_dof']:8.2f}{flag}")
    lines.append("")
    lines.append(f"# interior single-stream volume fraction and v_r / v_lin of the overlay sample ({meta['rv_text']})")
    lines.append(f"# {'snap':>4} {'z':>6} {'n':>4} {'f_ss(<0.5Rv)':>22} {'f_ss(<Rv)':>22} {'box':>6} "
                 f"{'v/vlin(0.5Rv)':>14} {'v/vlin(Rv)':>11}")
    for s in single:
        def fr(key):
            v = s.get(key)
            return f"{v['mean']:.3f} [{v['lo']:.3f},{v['hi']:.3f}]" if v and np.isfinite(v["mean"]) else f"{'-':>22}"
        def rt(key):
            v = s.get(key)
            return f"{v['mean']:.3f}" if v and np.isfinite(v["mean"]) else "-"
        lines.append(f"  {s['snap']:4d} {s['z']:6.2f} {s['count']:4d} {fr('f_ss_lt_0.5Rv'):>22} {fr('f_ss_lt_1Rv'):>22} "
                     f"{s['single_box']:6.3f} {rt('v_over_vlin_at_0.5Rv'):>14} {rt('v_over_vlin_at_1Rv'):>11}")
    base.with_suffix(".txt").write_text("\n".join(lines) + "\n")


def _floats(vals, what: str) -> list:
    """The numbers of a list option (add_list_arg made them floats), refused unless at least two, increasing."""
    vals = [float(v) for v in vals]
    if len(vals) < 2 or any(b <= a for a, b in zip(vals, vals[1:])):
        raise SystemExit(f"{what}: two or more rising numbers, not {' '.join(f'{v:g}' for v in vals)}")
    return vals


def main(argv=None):
    parser = make_parser("Density, outflow and single-stream share around the voids against redshift, with profile fits.")
    add_snaps_arg(parser, help="snapshots (default: all)")
    parser.add_argument("--sample", choices=("resolved", "deep"), default="resolved",
                        help="the resolved voids (default), or the deep ones among them")
    parser.add_argument("--keep-overlaps", action="store_true",
                        help="also voids whose centre lies inside a deeper void")
    add_rv_definition_arg(parser, DEFINITIONS,
                          "where the density is back at the mean (crossing, default), at a contrast of -0.8 (delta08), or the ridge")
    add_list_arg(parser, "--rv-range", kind=float, default=list(DEFAULT_RV_RANGE), metavar=("LO", "HI"), count=2,
                 help="void radii to stack, in smoothing lengths (default 2.5 5)")
    add_list_arg(parser, "--edges", kind=float, default=None, metavar="MPC",
                 help="edges of the void radius bins of the fits in Mpc (default: automatic)")
    parser.add_argument("--points", type=int, default=names.DEFAULT_M, help="points per profile shell")
    parser.add_argument("--n-boot", type=int, default=200, help="bootstrap resamples (default 200)")
    parser.add_argument("--min-count", type=int, default=5, help="least voids in a stack or fit (default 5)")
    parser.add_argument("--replot", action="store_true",
                        help="redraw the saved results")
    parser.add_argument("--measure", action="store_true",
                        help="measure again also what is saved from the same grids and settings")
    add_out_arg(parser, f"{OUTPUT_DIR}/<sim>")
    settings.add_smoothing_mpc_arg(parser)
    args = parser.parse_args(argv)
    style.apply()
    settings.apply_smoothing_args(args)
    use_data_root(args.data_root)
    sigma = settings.smoothing_length_mpc()
    rv_sig = _floats(args.rv_range, "void radii to stack")[:2]
    rv_mpc = (rv_sig[0] * sigma, rv_sig[1] * sigma)
    edges = _floats(args.edges, "void radius bins") if args.edges else None     # None: lamina's default bins
    out_dir = Path(args.out).expanduser() if args.out else OUTPUT_DIR / args.sim / settings.smoothing_tag()
    cache_dir = out_dir / "per_snapshot"
    tag = grids_tag(args.method, args.prefix) + options_tag(args)
    work = tempfile.TemporaryDirectory(prefix="void_profile_evolution_")

    failed = []
    if not args.replot:
        ladder = snapshot_ladder(args.sim)
        snaps = args.snaps if args.snaps else ladder
        if not snaps:
            raise SystemExit(f"no snapshots of {args.sim} in {require_data_root(args.data_root)}")
        cache_dir.mkdir(parents=True, exist_ok=True)
        for snap in snaps:
            tmp = cache_dir / f".profiles_{snap:03d}.h5"
            cmd = [*lamina.output_args(args.sim, snap, args.method, args.prefix), "-o", tmp, "--sample", args.sample,
                   "--radius", "r_v", "--definition", args.rv_definition, "--points", args.points, "--n-boot",
                   args.n_boot, "--min-count", args.min_count, "--overlay", repr(rv_mpc[0]), repr(rv_mpc[1]),
                   *(["--edges", *map(repr, edges)] if args.edges else []), *lamina.catalogue_args()]
            if args.keep_overlaps:
                cmd.append("--keep-overlaps")
            # the table of an earlier run, taken by lamina where it still holds (auto: also one of standard DTFE's grids)
            tags = [tag] + (["_dtfe" + options_tag(args)] if args.method == "auto" and not args.prefix else [])
            stored = next((p for p in (cache_dir / f"profiles_{snap:03d}{g}.h5" for g in tags) if p.is_file()), None)
            if stored and not args.measure:
                cmd += ["--reuse", stored]
            try:
                kept = "its profiles are taken" in lamina.run("profiles", *cmd, say=None)
                t = lamina.read_table(tmp)
            except (FileNotFoundError, RuntimeError, OSError) as e:
                print(f"  snapshot {snap:03d}: {e}")
                failed.append(snap)
                tmp.unlink(missing_ok=True)
                continue
            method = str(t["@method"])
            stag = grids_tag(method, args.prefix) + options_tag(args)
            if stag != tag and args.method == "auto":       # auto found standard DTFE grids only: named by them
                tag = stag
            tmp.replace(cache_dir / f"profiles_{snap:03d}{stag}.h5")
            si = t.get("single_interior_mean")
            fss = "" if si is None or not len(t.get("single_interior", [])) else \
                (f", f_ss(<0.5 R_v) {float(si[0]):.3f}, f_ss(<R_v) {float(si[1]):.3f} "
                 f"(box {float(t['@single_box']):.3f})")
            print(f"  snapshot {snap:03d} (z={float(t['@redshift']):.2f}, {method}): {len(t['index'])} voids profiled "
                  f"({t['@n_no_radius']} without R_v, {t['@n_overlapping']} overlapping, {t['@dropped']} too "
                  f"large for the box), {t['@overlay_count']} stacked{fss}" + (" (saved results)" if kept else ""))
    found = find_snapshots(cache_dir, tag)
    if not found and args.replot and args.method == "auto" and not args.prefix:
        dtfe_found = find_snapshots(cache_dir, "_dtfe" + options_tag(args))      # auto that found standard DTFE only
        if dtfe_found:
            tag, found = "_dtfe" + options_tag(args), dtfe_found
    if args.snaps:
        found = {s: q for s, q in found.items() if s in set(args.snaps)}
    if not found:
        raise SystemExit(f"no saved results in {cache_dir}: measure first" if args.replot else "nothing to draw")
    per = {}
    for s, q in found.items():
        try:
            per[s] = restack(q, Path(work.name) / q.name, rv_mpc, edges, args.n_boot, args.min_count)
        except (RuntimeError, OSError) as e:
            raise SystemExit(f"{q}: {e}; measure again")
    edges = [float(e) for e in next(iter(per.values()))["edges"]]
    stale = sorted(s for s, d in per.items() if abs(float(d["@sigma_mpc"]) - sigma) > 1e-6 * sigma)
    if stale:
        raise SystemExit(f"saved at another smoothing (snapshot {', '.join(f'{s:03d}' for s in stale)}): measure again")
    method = str(next(iter(per.values()))["@method"])
    what = ("" if args.keep_overlaps else "distinct ") + args.sample
    rv_label = f"$R_v$ {rv_sig[0]:g}-{rv_sig[1]:g}$\\sigma$ ({rv_mpc[0]:.3g}-{rv_mpc[1]:.3g} Mpc)"
    ev = {s: evolution_entry(t, args.min_count) for s, t in sorted(per.items())}
    rows = [r for s, t in sorted(per.items()) for r in fit_rows(t, s)]
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_evolution(ev, args.sim, out_dir / f"profile_evolution{tag}.png", f"{rv_mpc[0]:.3g} – {rv_mpc[1]:.3g} Mpc", args.min_count)
    plot_fits(rows, edges, args.sim, out_dir / f"profile_fits{tag}.png")
    meta = {"sim": args.sim, "method": method, "what": what, "sample": args.sample, "distinct": not args.keep_overlaps,
            "definition": str(next(iter(per.values()))["@definition"]), "sigma_mpc": sigma,
            "edges_mpc": edges, "rv_range_sigma": rv_sig, "rv_range_mpc": list(rv_mpc), "rv_label": rv_label,
            "rv_text": f"R_v {rv_sig[0]:g}-{rv_sig[1]:g} sigma ({rv_mpc[0]:.3g}-{rv_mpc[1]:.3g} Mpc)",
            "n_boot": args.n_boot, "min_count": args.min_count, "model": "Hamaus, Sutter & Wandelt (2014): "
            "delta(r) = delta_c (1 - (r/r_s)^alpha) / (1 + (r/R_v)^beta), r_s in units of R_v",
            "snaps": sorted(per)}
    write_tables(out_dir / f"profile_fits{tag}", meta, rows, ev)
    arrays = {"snaps": np.array(sorted(per)), "redshift": np.array([ev[s]["z"] for s in sorted(per)]),
              "bins": next(iter(per.values()))["bins"], "rv_range_mpc": np.array(rv_mpc), "edges_mpc": np.array(edges),
              "count": np.array([ev[s]["count"] for s in sorted(per)])}
    for s in sorted(per):
        st = ev[s]["stack"]
        for k in ("density", "v_r", "single"):
            if k in st:
                for part in ("mean", "lo", "hi"):
                    arrays[f"{k}_{part}_{s:03d}"] = st[k][part][0]
        if "v_lin" in ev[s]:
            arrays[f"v_lin_{s:03d}"] = ev[s]["v_lin"]
    np.savez_compressed(out_dir / f"profile_evolution{tag}.npz", **arrays)
    work.cleanup()
    ok, good = sum(r["ok"] for r in rows), sum(r["constrained"] for r in rows)
    print(f"\n{len(per)} snapshot(s), {ok}/{len(rows)} fits converged, {good} constrained -> {out_dir}/profile_evolution{tag}.png, "
          f"profile_fits{tag}.png/.json/.txt" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
