"""POPULATION-level void statistics across cosmic time: counts, sizes, shapes, depths, and the void size function
against linear theory. 'lamina population' measures each snapshot (one HDF5 table each: the samples, counts,
percentiles, abundances and the model); --size-fixed-r compares its fixed-R samples across smoothings with
'lamina population --fixed-r-combine'. This script runs it and draws the tables."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import contextlib
import math
import tempfile
from pathlib import Path

import numpy as np

from dtfelib import config
from dtfelib import lamina, names, settings
from dtfelib.cli import make_parser, use_data_root, snapshot_ladder
from dtfelib import figures as style

FIGURE_ROOT = Path(config.figures_path("void_population"))
PCT = (16, 50, 84)   # band percentiles
SIZE_FUNCTION_RV = "delta08"     # the R_v definition of the size function (names.R_V_DEFINITIONS): the
                                 # theory's radius is where the enclosed contrast reaches DELTA_V_NONLINEAR = -0.8
RAW_RV = "delta08raw"            # the enclosed -0.8 radius on the RAW density about the same centres (dtfelib.raw_radius):
SIZE_RV_CHOICES = ("crossing", "delta08", "ridge", RAW_RV)
# Why the size function is NOT a test of Vdn with either -0.8 radius, said in the log for the definition drawn
# (TNG100-3-Dark z = 0, 0.5, 1, 2 and TNG300-3-Dark z = 0, 1, catalogues at 10 / 5 / 3 cells):
SIZE_FUNCTION_CAVEAT = {
    "delta08": "not a test of Vdn: the smoothed-field -0.8 radius is a smoothing length (median 0.7-1.1 sigma at "
               "10, 5, 3, 2 cells)",
    RAW_RV: "not a test of Vdn: the sample's median radius follows the smoothing that found the centres "
            "(TNG100 z = 0, ellipsoid gate: 4.4, 2.4, 1.5 Mpc at 10, 5, 3 cells); that gate also removes the large "
            "voids: without it measured/Vdn at 8 Mpc (z = 0) is 0.8-0.9 at 10, 5 and 3 cells",
}
SIZE_FUNCTION_MODEL = "vdn"      # theory.void_size_function's model ('vdn' or 'svdw')
RATIO_HALF_WIDTH = 0.25
RATIO_SHOWN = (1e-3, 1e3)        # the ratio panel's range (a high-z ratio is astronomically large: printed, not drawn)
SIZE_SMOOTH_CELLS = 5.0          # the size function's catalogue smoothing in cells (--size-smooth): at the
# The size function at FIXED radius (--size-fixed-r): the raw -0.8 radius (dtfelib.raw_radius) of
# the distinct UNGATED voids from catalogues at several smoothings, compared only where every smoothing is complete.
FIXED_R_RECENTRE = False                 # re-centre each void on the raw density before its -0.8 sphere is grown
                                         # (raw_radius RE-CENTRING; --fixed-r-recentre / --fixed-r-no-recentre;
                                         # the png/npz say the non-default choice: '_rc' / '_norc')
FIXED_R_DISTINCT = "catalogue"           # which voids are distinct: 'catalogue' (catalog.distinct_mask, the smoothed
                                         # field's deepest minimum first) or 'raw' (raw_sphere_distinct, the largest raw
                                         # -0.8 sphere first); --fixed-r-distinct, the non-default tags '_draw' / '_dcat'
FIXED_R_DISTINCT_CHOICES = ("catalogue", "raw")
FIXED_R_SNAPS = (99, 67, 50, 33)         # z = 0, 0.5, 1, 2 (--panel-snaps overrides)
FIXED_R_SMOOTH_CELLS = (10.0, 5.0, 3.0)  # the catalogues' smoothings (--fixed-r-smooth; --fixed-r-smooth-mpc in Mpc)
FIXED_R_MIN_SIGMA = 3.0                  # the common range starts at this many LARGEST sigma: below it the voids of the
                                         # most smoothed catalogue are missing (each smoothing finds voids down to ~2 sigma)
FIXED_R_MIN_COUNT = 5                    # ... and ends where the scarcest smoothing still has this many voids above R:
                                         # beyond, the box holds too few voids for a comparison (the box-limited end)
FIXED_R_MIN_WIDTH = 1.15                 # ... and spans at least this factor in R, else it is empty (TNG300 z = 2 gave
                                         # 6.49-6.59 Mpc with 2 and 5 voids: a 'range' that tests nothing; TNG100
                                         # z = 0.5, 6.49-7.85 Mpc with 10-24 voids, still tests)
FIXED_R_NSUB = 3                         # bootstrap: the box cut into NSUB^3 sub-cubes, resampled with replacement
FIXED_R_NBOOT = 500                      # (sample variance of a clustered population, beside Poisson's sqrt N)
FIXED_R_CONSISTENT = 2.0                 # 'consistent with Vdn': |ratio - 1| within this many errors at every smoothing


# ---------------------------------------------------------------- lamina's tables

def stats_of(t) -> dict:
    """One snapshot's statistics as the figures read them, from its 'lamina population' table."""
    st = {k: int(t[f"@{k}"]) for k in ("n_total", "n_bbks", "n_resolved", "n_deep", "n_counted", "n_no_rv",
                                       "n_overlapping", "n_rv_all", "n_sf", "n_sf_never_below", "n_sf_capped")}
    st.update({k: np.asarray(t[k], dtype=float) for k in ("r_eff_pct", "r_v_pct", "e_pct", "p_pct", "delta_pct")})
    st.update({f"_{k}": np.asarray(t[k], dtype=float) for k in ("r_eff", "delta_resolved", "r_v", "delta_counted", "e",
                                                                "p", "delta_valid", "r_v_sf", "delta")})
    st.update(frac_sf_defined=float(t["@frac_sf_defined"]), rv_sf_definition=str(t["@rv_sf_definition"]),
              max_axis_mpc=float(t["@max_axis_mpc"]), sigma_mpc=float(t["@sigma_mpc"]),
              sigma_cells=float(t["@sigma_cells"]), box_mpc=float(t["@box_mpc"]), redshift=float(t["@redshift"]),
              grf={"e": np.asarray(t["grf_e_pct"]), "p": np.asarray(t["grf_p_pct"])}, table=t)
    return st


def population_table(sim, snap, method, prefix, work, args, extra=(), tag="") -> dict:
    """'lamina population' of one snapshot under this process's catalogue settings (smoothing, gate); its table."""
    out = Path(work) / f"population_{int(snap):03d}{tag}.h5"
    lamina.run("population", *lamina.output_args(sim, snap, method, prefix), "-o", out, "--size-rv", args.size_rv,
               *(["--keep-overlaps"] if args.keep_overlaps else []), "--model", SIZE_FUNCTION_MODEL,
               *lamina.catalogue_args(), *extra, say=None)
    return lamina.read_table(out)


def used_of(t) -> tuple:
    """(method, prefix) of a table's grids, the prefix as io names it ('ps_output.' for PS-DTFE's own)."""
    m = str(t["@method"])
    return m, (f"{t['@prefix']}." if t["@prefix"] else names.DEFAULT_PREFIX.get(m, ""))


def size_function_figure(stats, panel, ztab, box, args, methods, path) -> dict:
    """The arrays for population_stats.npz."""
    tabs = {s: stats[s]["table"] for s in panel}
    sig = float(stats[panel[0]]["sigma_mpc"]) if panel else settings.smoothing_length_mpc()
    edges = tabs[panel[0]]["edges_mpc"] if panel else np.geomspace(0.3 * sig, 30.0 * sig, 16)
    mid = np.sqrt(edges[1:] * edges[:-1])
    radii = tabs[panel[0]]["radii_mpc"] if panel else np.geomspace(0.3 * sig, 30.0 * sig, 40)
    fine = np.geomspace(0.3 * sig, 30.0 * sig, 200)
    defs = sorted({stats[s]["rv_sf_definition"] for s in panel})
    if args.size_rv not in defs:                   # said, not silent, until the catalogues carry it
        print(f"  size function: R_v definition {args.size_rv!r} is not in these catalogues: using "
              f"{'/'.join(defs) or 'crossing'} (rebuild the void catalogues so they carry every R_v definition)")
    figs = {k: style.line_figure() for k in ("cumulative", "differential", "against_theory")}
    cum, diff, against = (ax for _, ax in figs.values())
    out = {"size_function_rv": "/".join(defs) or args.size_rv, "size_function_model": SIZE_FUNCTION_MODEL,
           "size_function_edges_mpc": edges, "size_function_radii_mpc": radii, "size_function_theory_r_mpc": fine}
    for c_, s in zip(style.shades(len(panel)), panel):
        st, t, z = stats[s], tabs[s], float(ztab.get(s, np.nan))
        rv = st["_r_v_sf"]
        n_cum, err, cnt = t["sf_n_cum"], t["sf_n_cum_err"], t["sf_count_cum"]
        dn, derr, dcnt = t["sf_dn_dlnr"], t["sf_dn_dlnr_err"], t["sf_count_bin"]
        lab = style.at_redshift(z)
        ok, okd = cnt > 0, dcnt > 0
        style.line(cum, radii[ok], n_cum[ok], err=err[ok], ls="", ms=3.5, color=c_, label=lab)
        style.line(diff, mid[okd], dn[okd], err=derr[okd], ls="", ms=3.5, color=c_, label=lab)
        med = float(t["@sf_median_rv_mpc"])
        ratio, rerr, rn = float(t["@sf_ratio_at_median"]), float(t["@sf_ratio_at_median_err"]), int(t["@sf_ratio_count"])
        out[f"size_function_{s}_frac_defined"] = float(st.get("frac_sf_defined", np.nan))
        out.update({f"size_function_{s}_dn_dlnr": dn, f"size_function_{s}_dn_dlnr_err": derr,
                    f"size_function_{s}_n_cum": n_cum, f"size_function_{s}_n_cum_err": err,
                    f"size_function_{s}_median_rv_mpc": med, f"size_function_{s}_ratio_at_median": ratio,
                    f"size_function_{s}_ratio_at_median_err": rerr})
        if not np.isfinite(z) or "sf_theory_dn_dlnr" not in t:
            continue                               # no redshift: no theory to draw
        th, th_cum = t["sf_theory_dn_dlnr"], t["sf_theory_n_cum"]
        out[f"size_function_{s}_theory_dn_dlnr"] = th
        # at high z the model's voids are exp-rare (sigma << |delta_v|: no region has shell-crossed), so its curve
        # falls through any axis: drawn only where it is within the axes' 1e-12 Mpc^-3 floor
        cum.plot(radii, np.where(th_cum > 1e-12, th_cum, np.nan), color=c_, lw=1.4)
        diff.plot(t["sf_theory_r_mpc"], np.where(th > 1e-12, th, np.nan), color=c_, lw=1.4)
        rr, re_ = t["sf_ratio_bin"], t["sf_ratio_bin_err"]
        okr = okd & np.isfinite(rr) & (rr > RATIO_SHOWN[0]) & (rr < RATIO_SHOWN[1])
        style.line(against, mid[okr], rr[okr], err=re_[okr], ms=3.5, color=c_, label=lab)
        if st["rv_sf_definition"] == RAW_RV:
            out[f"size_function_{s}_n_never_below"] = int(st.get("n_sf_never_below", 0))
            out[f"size_function_{s}_n_capped"] = int(st.get("n_sf_capped", 0))
        print(f"  size function z={z:.2f}: {rv.size} distinct voids, median R_v {med:.3g} Mpc "
              f"({out['size_function_rv']}, defined for {st.get('frac_sf_defined', np.nan):.1%} of the distinct voids; "
              f"sigma {sig:.3g} Mpc); measured/{SIZE_FUNCTION_MODEL} there {ratio:.3g} +- {rerr:.2g} ({rn} voids "
              f"within exp(+-{RATIO_HALF_WIDTH}))")
    cut = min((stats[s]["max_axis_mpc"] for s in panel), default=np.inf)
    model = SIZE_FUNCTION_MODEL.upper().replace("VDN", "Vdn").replace("SVDW", "SvdW")
    for ax, ylabel in ((cum, "voids larger than $R_v$ [Mpc⁻³]"), (diff, "$dn/d\\ln R_v$ [Mpc⁻³]"), (against, f"measured / {model} model")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlabel="void radius $R_v$ [Mpc]", ylabel=ylabel)
        if np.isfinite(cut):                       # the ellipsoid gate's max semi-axis bounds R_eff ~ 1.75 R_v
            style.level(ax, x=cut, label="largest axis the catalogue allows")
        if ax is against:
            ax.set_ylim(*RATIO_SHOWN)
            style.level(ax, 1)
        else:
            lo, hi = ax.get_ylim()
            ax.set_ylim(max(lo, 1e-12), max(hi, 1e-11))
            style.dashed(ax, f"{model} model", "-")
        if ax.get_legend_handles_labels()[0]:      # the ratio panel names nothing when the catalogue has no largest axis
            ax.legend()
    # where the sample is cut and why the comparison is not a test: said in the log
    print(f"  size function: catalogue smoothed at {sig:.3g} Mpc; {sum(stats[s]['n_no_rv'] for s in panel)} resolved voids "
          "without R_v (the larger, deeper ones) are not counted")
    if RAW_RV in defs:
        print(f"  R_v from the raw density, step {names.RAW_STEP_CELLS:g} cells, reach {names.RAW_REACH_FRAC:g} L; defined for "
              + ", ".join(f"{stats[s].get('frac_sf_defined', np.nan):.0%}" for s in panel) + " of the distinct voids")
    for d in defs:
        if d in SIZE_FUNCTION_CAVEAT:
            print(f"  {SIZE_FUNCTION_CAVEAT[d]}")
    for name, (fig, ax) in figs.items():
        style.title(ax, "sizes of the voids", args.sim, "/".join(methods).upper().replace("PS", "PS-DTFE"))
        style.save_figure(fig, style.part(path, name))
    return out


@contextlib.contextmanager
def smoothing_cells(cells=None, mpc=None):
    """The process's smoothing set to 'cells' (settings.set_smoothing in cells: the production footprint) or to 'mpc'
    (its footprint following it, as --smooth-mpc) for the block, restored after it whatever happens -- the size
    function's catalogue."""
    saved = (config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE, config.SMOOTHING_SIGMA_MPC)
    try:
        settings.set_smoothing(cells=cells, mpc=mpc)
        yield
    finally:
        config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE, config.SMOOTHING_SIGMA_MPC = saved


def size_smooth_active(size_smooth) -> bool:
    """Whether --size-smooth asks for a catalogue other than the one the rest of the figures use (0: the same)."""
    ss = float(size_smooth or 0.0)
    return ss > 0 and not math.isclose(ss, float(config.SMOOTHING_SIGMA_CELLS), rel_tol=1e-9)


def size_smooth_tag(size_smooth) -> str:
    """'' at the default --size-smooth, else '_ss<cells>' ('_ss0': the figures' own catalogue): the stats npz's name,
    so another smoothing never overwrites the default's (the png is tagged '_ss<cells>' whenever size_smooth_active)."""
    ss = float(size_smooth or 0.0)
    return "" if math.isclose(ss, SIZE_SMOOTH_CELLS) else f"_ss{ss:g}"


def fixed_r_smoothings(cells=None, mpc=None) -> list:
    """The fixed-R figure's smoothings as [(kind, value, sigma_mpc)], kind 'cells' or 'mpc', in this simulation's
    frame. Neither list given: FIXED_R_SMOOTH_CELLS; either given: only those."""
    if cells is None and mpc is None:
        cells = FIXED_R_SMOOTH_CELLS
    out = []
    for kind, vals in (("cells", cells or ()), ("mpc", mpc or ())):
        for v in vals:
            v = float(v)
            if v <= 0:
                raise SystemExit(f"the fixed-R smoothings must be > 0, got {v:g} {kind}")
            sig = max(v, 1.0) * float(config.CELL_SIZE) if kind == "cells" else max(v, float(config.CELL_SIZE))
            same = [o for o in out if math.isclose(o[2], sig, rel_tol=1e-3)]
            if same:
                print(f"  size function at fixed R: {v:g} {kind} = {sig:.4g} Mpc is the catalogue of {same[0][1]:g} "
                      f"{same[0][0]} ({same[0][2]:.4g} Mpc): counted once")
                continue
            out.append((kind, v, sig))
    if not out:
        raise SystemExit("the fixed-R size function needs at least one smoothing")
    return sorted(out, key=lambda o: -o[2])          # largest sigma first: the legend reads in the smoothing's order


def fixed_r_label(kind, value, sig) -> str:
    return (f"{value:g} cells = {sig:.3g} Mpc" if kind == "cells"
            else f"{sig:.4g} Mpc = {sig / float(config.CELL_SIZE):.3g} cells")


def fixed_r_tag(smooths, r_range=None) -> str:
    """The png/npz name tag of a fixed-R run: '' for the default smoothings, else '_c10-5-3' (cells) / '_m2.1625'
    (Mpc), and '_R<lo>-<hi>' for a given range -- runs with other smoothings never overwrite each other."""
    cells = [v for k, v, _ in smooths if k == "cells"]
    mpc = [v for k, v, _ in smooths if k == "mpc"]
    tag = "" if (not mpc and tuple(cells) == tuple(FIXED_R_SMOOTH_CELLS)) else \
        (("_c" + "-".join(f"{v:g}" for v in cells)) if cells else "") + \
        (("_m" + "-".join(f"{v:g}" for v in mpc)) if mpc else "")
    if r_range is not None:
        tag += f"_R{float(r_range[0]):g}-{float(r_range[1]):g}"
    return tag


def size_function_stats(args, snaps, work) -> dict:
    """The size function's own catalogue (--size-smooth) of each snapshot: statistics_of its table; a snapshot that
    cannot be measured is said and left out."""
    out = {}
    for s in snaps:
        try:
            t = population_table(args.sim, s, args.method, args.prefix, work, args, tag=f"_ss{config.SMOOTHING_SIGMA_CELLS:g}")
        except RuntimeError as e:
            print(f"  size function: snap {s:3d} at {config.SMOOTHING_SIGMA_CELLS:g} cells left out: {e}")
            continue
        out[s] = stats_of(t)
    return out


# ---------------------------------------------------------------- the size function at fixed R (--size-fixed-r)

def fixed_r_samples(args, snaps, smooths, work, recentre=None, distinct=None) -> tuple:
    """'lamina population --fixed-r' of each snapshot at each smoothing. Returns (entries, box per snapshot,
    (method, prefix) per snapshot); each entry {'kind', 'value', 'sigma_mpc', 'label', 'tables': {snap: path},
    'catalogues': {snap: path}, 'rc': {snap: offsets and radii}, 'n_dup': {snap: int}}."""
    recentre = FIXED_R_RECENTRE if recentre is None else bool(recentre)
    distinct = FIXED_R_DISTINCT if distinct is None else str(distinct)
    entries, box, used = [], {}, {}
    for k, (kind, value, _sig) in enumerate(smooths):
        with smoothing_cells(**{kind: value}):
            sig = settings.smoothing_length_mpc()
            ent = {"kind": kind, "value": float(value), "sigma_mpc": float(sig), "label": fixed_r_label(kind, value, sig),
                   "tables": {}, "catalogues": {}, "rc": {}, "n_dup": {}}
            print(f"  size function at fixed R: catalogues at {ent['label']}")
            for s in snaps:
                extra = ["--fixed-r", "--distinct", distinct] + (["--recentre"] if recentre else [])
                try:
                    t = population_table(args.sim, s, args.method, args.prefix, work, args, extra, tag=f"_fixed{k}")
                except RuntimeError as e:
                    print(f"  size function at fixed R: snap {s:3d} at {ent['label']} left out: {e}")
                    continue
                used[s] = used_of(t)
                box[s] = float(t["@box_mpc"])
                ent["tables"][s] = Path(work) / f"population_{int(s):03d}_fixed{k}.h5"
                ent["catalogues"][s] = str(t["@catalogue"])
                if recentre:
                    r = np.asarray(t["fixed_r_r_mpc"])
                    r0 = np.asarray(t["fixed_r_rc_r0_mpc"])
                    off = np.asarray(t["fixed_r_rc_offset_cells"])
                    ent["rc"][s] = {"offset_cells": off, "offset_sigma": np.asarray(t["fixed_r_rc_offset_sigma"]),
                                    "r0_mpc": r0, "r_mpc": r}
                    ent["n_dup"][s] = int(t.get("@fixed_r_n_dup", 0))
                    print(f"    snap {s:3d}: re-centred {r.size} distinct voids: median offset "
                          f"{float(t['@fixed_r_rc_offset_median_cells']):.2f} cells = "
                          f"{float(t['@fixed_r_rc_offset_median_sigma']):.2f} sigma, median R/R0 "
                          f"{float(t['@fixed_r_rc_r_over_r0_median']):.3f}, radius grew for "
                          f"{float(t['@fixed_r_rc_grown_fraction']):.0%}, {ent['n_dup'][s]} duplicate centres dropped, "
                          f"{int(t['@fixed_r_rc_no_r0'])} had no R0")
        entries.append(ent)
    return entries, box, used


def fixed_r_statistics(entries, ztab, snaps, work, r_range=None, model=SIZE_FUNCTION_MODEL) -> dict:
    """The fixed-R comparison per snapshot ('lamina population --fixed-r-combine' of its catalogues at every
    smoothing): the common range, per smoothing n(>R) and dn/dlnR with Poisson and sub-cube bootstrap errors, the
    model, the ratio per bin and ONE ratio per smoothing over the whole range, the tests."""
    out = {}
    for s in snaps:
        have = [e for e in entries if s in e["tables"]]
        if not have:
            continue
        path = Path(work) / f"fixed_r_{int(s):03d}.h5"
        lamina.run("population", "--fixed-r-combine", *[e["tables"][s] for e in have], "-o", path, "--model", model,
                   "--nsub", FIXED_R_NSUB, "--n-boot", FIXED_R_NBOOT,
                   *(["--range", repr(float(r_range[0])), repr(float(r_range[1]))] if r_range is not None else []),
                   say=None)
        t = lamina.read_table(path)
        z = float(ztab.get(s, t["@redshift"]))
        st = {"z": z, "box_mpc": float(t["@box_mpc"]), "r_lo": float(t["@r_lo"]), "r_hi": float(t["@r_hi"]),
              "labels": [e["label"] for e in have], "sigma_mpc": np.asarray(t["sigma_mpc"]), "empty": bool(t["@empty"]),
              "per": [], "n_above_lo": np.asarray(t["n_above_lo"]), "lo0": float(t["@lo0"])}
        out[s] = st
        if st["empty"]:
            continue
        st.update(edges=t["edges_mpc"], mid=t["mid_mpc"], radii=t["radii_mpc"], theory_dn_dlnr=t["theory_dn_dlnr"],
                  theory_n_cum=t["theory_n_cum"], theory_total=float(t["@theory_total"]))
        for k, e in enumerate(have):
            p = {"label": e["label"], "sigma_mpc": e["sigma_mpc"]}
            for key in ("n_cum", "n_cum_err", "n_cum_boot", "count_cum", "dn_dlnr", "dn_dlnr_err", "dn_dlnr_boot",
                        "count_bin", "ratio_bin", "ratio_bin_err", "ratio_bin_boot"):
                p[key] = np.asarray(t[key][k])
            for key in ("n_total", "n_distinct", "n_resolved", "n_never_below", "n_capped"):
                p[key] = int(t[key][k])
            for key in ("n_expected", "ratio", "ratio_err", "ratio_boot"):
                p[key] = float(t[key][k])
            st["per"].append(p)
        for key in ("ratio_mean", "ratio_scatter", "ratio_err_typical", "chi2", "chi2_95", "paired_chi2",
                    "paired_max_sigma"):
            st[key] = float(t[f"@{key}"])
        for key in ("consistent", "converged", "too_few"):
            st[key] = bool(t[f"@{key}"])
    return out


def fixed_r_verdict(st) -> str:
    """One plain line per snapshot: the ratio per smoothing, its scatter, whether it is consistent with the model."""
    if st.get("empty"):
        return (f"z={st['z']:.2f}: no common complete range (from {FIXED_R_MIN_SIGMA:g} x the largest sigma to "
                f">= {FIXED_R_MIN_COUNT} voids in every smoothing, at least x{FIXED_R_MIN_WIDTH:g} wide; voids above "
                f"{st.get('lo0', np.nan):.3g} Mpc: "
                + ", ".join(str(int(n)) for n in st.get("n_above_lo", ())) + "): no test")
    err = [max(p["ratio_err"], p["ratio_boot"]) for p in st["per"]]
    each = ", ".join(f"{p['ratio']:.2f} +- {e:.2f} ({p['n_total']} voids, Vdn {p['n_expected']:.3g})"
                     for p, e in zip(st["per"], err))
    off = sum(abs(p["ratio"] - 1.0) > FIXED_R_CONSISTENT * e for p, e in zip(st["per"], err))
    verdict = ("CONSISTENT with Vdn at every smoothing" if st["consistent"]
               else f"NOT consistent with Vdn (beyond {FIXED_R_CONSISTENT:g} errors at {off} of {len(st['per'])} "
                    "smoothings)")
    if st.get("too_few"):
        verdict = f"too few voids for a test (below {FIXED_R_MIN_COUNT} in a smoothing)"
    # worded from the PAIRED bootstrap test: a non-rejection is 'no significant difference', not proof
    # that the smoothings have converged
    conv = "one smoothing: no convergence test" if len(st["per"]) < 2 else \
        ("no significant difference between the smoothings" if st["converged"] else "smoothings disagree") + \
        f" (paired bootstrap chi2 {st['paired_chi2']:.1f} for {len(st['per']) - 1} dof, largest pair " \
        f"{st['paired_max_sigma']:.1f} sigma; scatter {st['ratio_scatter']:.2f}, error {st['ratio_err_typical']:.2f})"
    return (f"z={st['z']:.2f}, R {st['r_lo']:.3g}-{st['r_hi']:.3g} Mpc: measured/Vdn {each}; mean "
            f"{st['ratio_mean']:.2f}; {conv}; {verdict}")


def fixed_r_figure(fstats, snaps, sim, methods, path, model=SIZE_FUNCTION_MODEL, recentre=False) -> dict:
    """Three figures per redshift, '<path>_z<z>_<name>.png' (none where the smoothings share no complete range); the verdicts
    go to the log. Returns the arrays for the npz."""
    rows = [s for s in snaps if s in fstats]
    nsm = max([len(fstats[s]["per"]) for s in rows] + [1])
    radius = "radius R at density contrast −0.8" + (", re-centred" if recentre else "") + " [Mpc]"
    out = {"fixed_r_model": model, "fixed_r_snaps": np.array(rows, dtype=np.int64),
           "fixed_r_min_sigma": FIXED_R_MIN_SIGMA, "fixed_r_min_count": FIXED_R_MIN_COUNT,
           "fixed_r_nsub": FIXED_R_NSUB, "fixed_r_nboot": FIXED_R_NBOOT}
    verdicts = []
    for s in rows:
        st = fstats[s]
        verdicts.append(fixed_r_verdict(st))
        print("  size function at fixed R: " + verdicts[-1])
        out.update({f"fixed_r_{s}_n_above_lo": st["n_above_lo"], f"fixed_r_{s}_z": st["z"],
                    f"fixed_r_{s}_r_lo": st["r_lo"], f"fixed_r_{s}_r_hi": st["r_hi"],
                    f"fixed_r_{s}_labels": np.array(st["labels"]), f"fixed_r_{s}_sigma_mpc": st["sigma_mpc"]})
        if st["empty"]:
            print(f"  size function at fixed R: z={st['z']:.2f}: no common complete range, no figure")
            continue
        out.update({f"fixed_r_{s}_edges_mpc": st["edges"], f"fixed_r_{s}_radii_mpc": st["radii"],
                    f"fixed_r_{s}_theory_dn_dlnr": st["theory_dn_dlnr"], f"fixed_r_{s}_theory_n_cum": st["theory_n_cum"],
                    f"fixed_r_{s}_ratio_mean": st["ratio_mean"], f"fixed_r_{s}_ratio_scatter": st["ratio_scatter"],
                    f"fixed_r_{s}_consistent": st["consistent"], f"fixed_r_{s}_converged": st["converged"],
                    f"fixed_r_{s}_chi2": st["chi2"], f"fixed_r_{s}_too_few": st["too_few"],
                    f"fixed_r_{s}_paired_chi2": st["paired_chi2"],
                    f"fixed_r_{s}_paired_max_sigma": st["paired_max_sigma"]})
        figs = {k: style.line_figure() for k in ("cumulative", "differential", "against_theory")}
        cum, diff, against = (ax for _, ax in figs.values())
        for k, (p, c_) in enumerate(zip(st["per"], style.shades(nsm))):
            for key in ("n_cum", "n_cum_err", "n_cum_boot", "dn_dlnr", "dn_dlnr_err", "dn_dlnr_boot", "ratio_bin",
                        "ratio_bin_err", "ratio_bin_boot", "ratio", "ratio_err", "ratio_boot", "n_total", "n_expected",
                        "n_distinct", "n_resolved", "n_never_below", "n_capped"):
                out[f"fixed_r_{s}_{k}_{key}"] = p[key]
            ok, okd = p["count_cum"] > 0, p["count_bin"] > 0
            f = 1.0 + 0.012 * (k - (nsm - 1) / 2.0)                 # a small x offset per smoothing: bars apart
            style.line(cum, st["radii"][ok] * f, p["n_cum"][ok], err=np.maximum(p["n_cum_err"], p["n_cum_boot"])[ok], ls="", ms=3.5,
                       color=c_, label=p["label"])
            style.line(diff, st["mid"][okd] * f, p["dn_dlnr"][okd], err=np.maximum(p["dn_dlnr_err"], p["dn_dlnr_boot"])[okd],
                       ls="", ms=3.5, color=c_, label=p["label"])
            style.line(against, st["mid"][okd] * f, p["ratio_bin"][okd], err=np.maximum(p["ratio_bin_err"], p["ratio_bin_boot"])[okd],
                       ms=3.5, color=c_, label=p["label"])
        cum.plot(st["radii"], st["theory_n_cum"], color=style.MUTED, lw=1.4, label=f"{model} model")
        diff.stairs(st["theory_dn_dlnr"], st["edges"], color=style.MUTED, lw=1.4, label=f"{model} model")
        style.level(against, 1)
        # the y range from the points and the model only: a zero bin's error bar reaches 0 and a log axis would follow it down
        for ax, keys, th in ((cum, "n_cum", st["theory_n_cum"]), (diff, "dn_dlnr", st["theory_dn_dlnr"])):
            v = np.concatenate([np.asarray(th, dtype=float)] + [np.asarray(p[keys], dtype=float) for p in st["per"]])
            v = v[np.isfinite(v) & (v > 0)]
            ax.set_yscale("log")
            if v.size:
                ax.set_ylim(v.min() / 3.0, v.max() * 3.0)
        for (name, (fig, ax)), ylabel in zip(figs.items(), ("voids larger than R [Mpc⁻³]", "$dn/d\\ln R$ [Mpc⁻³]", f"measured / {model} model")):
            ax.set_xscale("log")
            ax.set(xlabel=radius, ylabel=ylabel, xlim=(st["r_lo"] * 0.95, st["r_hi"] * 1.05))
            style.log_ticks(ax.xaxis)
            ax.legend(title="smoothing", title_fontsize=9)
            style.title(ax, "sizes of the voids", sim, style.at_redshift(st["z"]))
            style.save_figure(fig, style.part(path, f"z{st['z']:.2f}_{name}"))
    out["fixed_r_verdicts"] = np.array(verdicts)
    return out


def fixed_r_main(args, ztab) -> Path:
    """--size-fixed-r: only the fixed-R size function figure and its npz. Refused under
    LAMINA_VOID_GATE=ellipsoid, which truncates the large voids differently at each smoothing (TNG100 z = 0, R = 3 Mpc:
    0.015 / 0.108 / 0 of Vdn at 10 / 5 / 3 cells), so there is nothing to converge."""
    if settings.void_gate() != "none":
        raise SystemExit("the size function at fixed R needs voids of every size: run it without LAMINA_VOID_GATE (or as "
                         f"LAMINA_VOID_GATE=none LAMINA_SIM={args.sim} python3 plot/plot_void_population.py --size-fixed-r)")
    smooths = fixed_r_smoothings(args.fixed_r_smooth, args.fixed_r_smooth_mpc)
    snaps = [int(s) for s in (args.panel_snaps or FIXED_R_SNAPS)]
    recentre = FIXED_R_RECENTRE if getattr(args, "fixed_r_recentre", None) is None else bool(args.fixed_r_recentre)
    distinct = getattr(args, "fixed_r_distinct", None) or FIXED_R_DISTINCT
    with tempfile.TemporaryDirectory(prefix="void_population_") as work:
        entries, box, used = fixed_r_samples(args, snaps, smooths, work, recentre, distinct)
        if not used:
            raise SystemExit(f"no {args.method} field grids for {args.sim} at snapshots {snaps} -- nothing to analyse")
        fstats = fixed_r_statistics(entries, ztab, snaps, work, args.fixed_r_range)
    methods = sorted({m for m, _p in used.values()})
    name_tag = names.output_tag(used.values())
    with smoothing_cells(cells=config.PRODUCTION_SMOOTHING[0]):
        outdir = FIGURE_ROOT / args.sim / settings.smoothing_tag()
    outdir.mkdir(parents=True, exist_ok=True)
    tag = name_tag + fixed_r_tag(smooths, args.fixed_r_range)
    if recentre != FIXED_R_RECENTRE:
        tag += "_rc" if recentre else "_norc"
    if distinct != FIXED_R_DISTINCT:
        tag += "_draw" if distinct == "raw" else "_dcat"
    path = outdir / f"population_size_function_fixedR{tag}.png"
    arrs = fixed_r_figure(fstats, snaps, args.sim, methods, path, recentre=recentre)
    # the re-centring's own numbers per smoothing and snapshot: how far the centres moved, in cells and
    # in that smoothing's sigma, the radius before (R0) and after, the duplicate centres dropped
    for k, e in enumerate(entries):
        for s_, d in e["rc"].items():
            for key, v in d.items():
                arrs[f"fixed_r_rc_{s_}_{k}_{key}"] = np.asarray(v)
        for s_, v in e["n_dup"].items():
            arrs[f"fixed_r_rc_{s_}_{k}_n_dup"] = int(v)
    arrs["fixed_r_recentre"] = bool(recentre)
    arrs["fixed_r_distinct"] = np.str_(distinct)
    if fstats and all(st["empty"] for st in fstats.values()):     # TNG300 at 10 / 5 / 3 cells: 3 sigma = 17.7 Mpc
        print("  size function at fixed R: no z has a common range -- the largest smoothing sets the lower end; try "
              f"smaller ones, e.g. fixed-r-smooth-mpc {config.CROSSBOX_SMOOTHING_MPC:g} with fixed-r-smooth 3 2")
    np.savez_compressed(outdir / f"population_size_function_fixedR{tag}.npz",
                        fixed_r_smoothing_kind=np.array([k for k, _v, _s in smooths]),
                        fixed_r_smoothing_value=np.array([v for _k, v, _s in smooths]),
                        fixed_r_smoothing_mpc=np.array([e["sigma_mpc"] for e in entries]),
                        fixed_r_catalogues=np.array([";".join(e["catalogues"].get(s, "") for s in snaps) for e in entries]),
                        box_mpc=np.array([box.get(s, np.nan) for s in snaps]), **arrs)
    print(f"-> {path} (+ .npz)")
    return path


def build_parser():
    """The script's parser: make_parser's flags and the population, size-function and fixed-R options."""
    parser = make_parser("Population-level void statistics across all snapshots "
                         "(same catalogs and sample cuts as the correlation analyses).")
    parser.add_argument("--panel-snaps", type=int, nargs="+", default=None,
                        help="snapshots for the distribution overlays "
                             f"(default: config.PANEL_SNAPSHOTS = {config.PANEL_SNAPSHOTS})")
    parser.add_argument("--other-estimator", action="store_true",
                        help="abundance figure: overlay the OTHER estimator's catalogue (dtfe beside ps or the "
                             "reverse) where its grids exist -- computed into the cache when not there yet")
    parser.add_argument("--keep-overlaps", action="store_true",
                        help="abundance: count every resolved void with a radius, not only the distinct ones (none "
                             "whose centre lies inside a deeper void's min(R_v, R_eff))")
    parser.add_argument("--size-rv-definition", dest="size_rv", choices=SIZE_RV_CHOICES, default=SIZE_FUNCTION_RV,
                        help="the R_v definition of the size function figure (default delta08: where the enclosed "
                             "contrast of the smoothed field reaches -0.8, the theory's radius; crossing while a "
                             "catalogue lacks it; delta08raw: the same on the raw density about the same centres)")
    parser.add_argument("--size-smooth", type=float, default=SIZE_SMOOTH_CELLS, metavar="CELLS",
                        help=f"the size function's own catalogue smoothing in cells (default {SIZE_SMOOTH_CELLS:g}: at "
                             "the production 10 cells the delta08 radius is below sigma and mostly undefined); 0 = "
                             "the catalogue of the other figures")
    parser.add_argument("--size-fixed-r", action="store_true",
                        help="make ONLY the size function at fixed radius (population_size_function_fixedR.png + npz): "
                             "the raw -0.8 radius of the distinct voids from catalogues at several smoothings, "
                             f"over the radii where every one is complete ({FIXED_R_MIN_SIGMA:g} x the largest sigma up "
                             f"to {FIXED_R_MIN_COUNT} voids), against Vdn with Poisson and bootstrap errors, at z = 0, "
                             "0.5, 1, 2 (panel-snaps overrides); not under LAMINA_VOID_GATE=ellipsoid")
    parser.add_argument("--fixed-r-smooth", type=float, nargs="*", default=None, metavar="CELLS",
                        help="fixed R: the catalogues' smoothings in cells (default "
                             f"{' '.join(f'{c:g}' for c in FIXED_R_SMOOTH_CELLS)}; with fixed-r-smooth-mpc only "
                             "the ones given)")
    parser.add_argument("--fixed-r-smooth-mpc", type=float, nargs="*", default=None, metavar="MPC",
                        help="fixed R: smoothings in Mpc, the same scale in every box (e.g. the cross-box "
                             f"{config.CROSSBOX_SMOOTHING_MPC:g}); the png is tagged with the smoothings")
    rc = parser.add_mutually_exclusive_group()
    rc.add_argument("--fixed-r-recentre", dest="fixed_r_recentre", action="store_true", default=None,
                    help="fixed R: re-centre each void on the raw density (its minimum after a 1-cell smoothing, "
                         "within half the void's raw radius) before the -0.8 sphere is grown; cached apart"
                         + (" (the default)" if FIXED_R_RECENTRE else ""))
    rc.add_argument("--fixed-r-no-recentre", dest="fixed_r_recentre", action="store_false",
                    help="fixed R: the catalogue's own centres (the minima of the smoothed field)"
                         + ("" if FIXED_R_RECENTRE else " (the default)"))
    parser.add_argument("--fixed-r-distinct", choices=FIXED_R_DISTINCT_CHOICES, default=None,
                        help="fixed R: which voids are distinct: catalogue (the deepest smoothed minimum of a region "
                             "first) or raw (the largest raw -0.8 sphere first, none overlapping a kept one); "
                             f"default {FIXED_R_DISTINCT}")
    parser.add_argument("--fixed-r-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                        help="fixed R: the radius range in Mpc instead of the common complete one (one range for a "
                             "cross-box comparison)")
    settings.add_smoothing_mpc_arg(parser)
    return parser


def population_statistics(args, ladder, work):
    """'lamina population' of every snapshot of the ladder with grids (the other estimator's at the panel snapshots
    with --other-estimator), each snapshot's method, prefix and box, and the ones left out; a snapshot lamina cannot
    measure is left out with its reason. Returns (stats, method_used, prefix_used, box, other, refused)."""
    stats, method_used, prefix_used, box, other, refused = {}, {}, {}, {}, {}, []
    panel_want = [int(s) for s in (args.panel_snaps or config.PANEL_SNAPSHOTS)]
    for s in ladder:
        if not lamina.has_grids(args.sim, s, args.method, args.prefix):
            continue                                   # no grids: no output there (silent, as before)
        try:
            t = population_table(args.sim, s, args.method, args.prefix, work, args)
        except RuntimeError as e:
            print(f"  snap {s:3d}: left out: {e}")
            refused.append(s)
            continue
        method_used[s], prefix_used[s] = used_of(t)
        stats[s] = stats_of(t)
        box[s] = stats[s]["box_mpc"]
        if args.other_estimator and s in panel_want:   # only the panel snapshots are drawn: no catalogue for the rest
            oth = "dtfe" if method_used[s] == "ps" else "ps"
            if lamina.has_grids(args.sim, s, oth):
                try:
                    other[s] = stats_of(population_table(args.sim, s, oth, None, work, args, tag="_other"))
                except RuntimeError as e:
                    print(f"  snap {s:3d}: the other estimator ({oth}) left out: {e}")
    return stats, method_used, prefix_used, box, other, refused


def evolution_figure(args, stats, snaps, z, methods, outdir, name_tag):
    """population_evolution<tag>_<counts|radius|shape|depth>.png: the void counts, the radii, the shapes and the central
    density contrast against redshift, medians with the 16-84% range shaded."""
    base = outdir / f"population_evolution{name_tag}.png"

    def drawn(key, color, label, ax, **kw):
        lo, med, hi = (np.array([stats[s][key][i] for s in snaps]) for i in range(3))
        style.line(ax, 1 + z, med, color=color, label=label, band=(lo, hi), **kw)

    def done(fig, ax, name, ylabel, heading):
        style.redshift_axis(ax, z)
        ax.set_ylabel(ylabel)
        style.legend(ax)
        style.title(ax, heading, args.sim)
        style.save_figure(fig, style.part(base, name))

    # under LAMINA_VOID_GATE=ellipsoid the well-resolved count rises and falls with the max-axis cut (10 sigma) turning on
    # as voids grow, while the minima stay nearly flat: not voids forming at z > 5 and dying since
    fig, ax = style.line_figure()
    for key, label, color in (("n_total", "every minimum of the density", style.MUTED), ("n_bbks", "with a valid shape", style.COLORS[2]),
                              ("n_resolved", "well resolved", style.COLORS[0]), ("n_deep", "well resolved and deep", style.COLORS[1])):
        style.line(ax, 1 + z, [stats[s][key] for s in snaps], color=color, label=label)
    ax.set_yscale("log")
    done(fig, ax, "counts", "number of voids", "voids found")

    fig, ax = style.line_figure()
    drawn("r_v_pct", style.COLORS[0], "$R_v$, " + ("" if args.keep_overlaps else "distinct ") + "voids", ax)
    drawn("r_eff_pct", style.COLORS[1], r"$R_\mathrm{eff}$, of the ellipsoid", ax)
    done(fig, ax, "radius", "median radius [Mpc]", "size of the well-resolved voids")

    fig, ax = style.line_figure()
    grf = stats[snaps[-1]]["grf"]                    # all minima of a Gaussian field: the same for every spectrum
    for key, color, label in (("e", style.COLORS[0], "ellipticity e"), ("p", style.COLORS[1], "prolateness p")):
        drawn(f"{key}_pct", color, label, ax)
        ax.axhline(grf[key][1], color=color, lw=1, ls="--")
    style.dashed(ax, "minima of a Gaussian field")
    done(fig, ax, "shape", "median", "shapes of the voids")

    fig, ax = style.line_figure()
    drawn("delta_pct", style.COLORS[0], None, ax)
    done(fig, ax, "depth", "median " + style.MAP_LABELS["delta"] + " at the centre", "depth of the voids")


def distribution_figure(args, stats, ztab, methods, outdir, name_tag):
    """population_distributions<tag>_<r_eff|e|p|delta>.png: the histograms at the panel snapshots. Returns the panel
    snapshots (those with statistics)."""
    panel = args.panel_snaps or [int(s) for s in config.PANEL_SNAPSHOTS]
    panel = [s for s in panel if s in stats]
    for key, xlabel, heading, hkw in (("r_eff", r"radius of the ellipsoid $R_\mathrm{eff}$ [Mpc]", "sizes of the voids", {}),
                                      ("e", "ellipticity e", "ellipticity of the voids", {"range": (0, 0.6)}),
                                      ("p", "prolateness p", "prolateness of the voids", {"range": (-0.4, 0.4)}),
                                      ("delta", style.MAP_LABELS["delta"] + " at the centre", "depth of the voids", {"range": (-1, 0.2)})):
        fig, ax = style.line_figure()
        for s, color in zip(panel, style.shades(len(panel))):
            x = stats[s][f"_{key}"]
            if x.size:
                ax.hist(x, bins=30, density=True, histtype="step", lw=1.8, color=color, label=style.at_redshift(ztab.get(s)), **hkw)
        ax.set(xlabel=xlabel, ylabel="probability density")
        style.legend(ax)
        style.title(ax, heading, args.sim)
        style.save_figure(fig, style.part(outdir / f"population_distributions{name_tag}.png", key))
    return panel


def abundance_figure(args, stats, other, box, panel, snaps, ztab, methods, outdir, name_tag):
    """population_abundance<tag>_<cumulative|differential|size_depth>.png: n(>R_v), dn/dlnR_v (the other estimator's dashed)
    and R_v against the central density contrast at the latest panel snapshot. Returns (radii, edges, abund) for the table."""
    t0 = stats[snaps[-1]]["table"]
    radii, edges = t0["radii_mpc"], t0["edges_mpc"]          # 0.3 to 30 sigma (sigma = 0 counts as one cell)
    mid = np.sqrt(edges[1:] * edges[:-1])
    base = outdir / f"population_abundance{name_tag}.png"
    figs = {k: style.line_figure() for k in ("cumulative", "differential")}
    abund, two = {}, False
    for color, s in zip(style.shades(len(panel)), panel):
        for st_, ls in ((stats[s], "-"), (other.get(s), "--")):
            if st_ is None:
                continue
            two = two or ls == "--"
            label = style.at_redshift(ztab.get(s)) if ls == "-" else None
            t = st_["table"]
            n_cum, err, cnt = t["abundance_n_cum"], t["abundance_n_cum_err"], t["abundance_count_cum"]
            dn, derr, dcnt = t["abundance_dn_dlnr"], t["abundance_dn_dlnr_err"], t["abundance_count_bin"]
            abund[f"{s}{'_other' if ls == '--' else ''}"] = (n_cum, err, dn, derr)
            ok, okd = cnt > 0, dcnt > 0
            style.line(figs["cumulative"][1], radii[ok], n_cum[ok], err=err[ok], color=color, ls=ls, marker=None, label=label)
            style.line(figs["differential"][1], mid[okd], dn[okd], err=derr[okd], color=color, ls=ls, marker=None, label=label)
    for (name, (fig, ax)), ylabel in zip(figs.items(), ("voids larger than $R_v$ [Mpc⁻³]", "$dn/d\\ln R_v$ [Mpc⁻³]")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlabel="void radius $R_v$ [Mpc]", ylabel=ylabel)
        if two:
            style.dashed(ax, "the other estimator")
        style.legend(ax)
        style.title(ax, "sizes of the voids", args.sim)
        style.save_figure(fig, style.part(base, name))
    last = max(panel, key=lambda s: -ztab.get(s, 0.0)) if panel else None
    if last is not None and stats[last]["_r_v"].size:
        fig, ax = style.map_figure()
        counts = ax.hexbin(stats[last]["_r_v"], stats[last]["_delta_counted"], gridsize=30, xscale="log", bins="log", cmap="magma",
                           mincnt=1, linewidths=0.2)
        fig.colorbar(counts, ax=ax, label="number of voids")
        style.level(ax, config.DEEP_VOID_THRESHOLD)
        ax.set(xlabel="void radius $R_v$ [Mpc]", ylabel=style.MAP_LABELS["delta"] + " at the centre")
        style.log_ticks(ax.xaxis)
        style.title(ax, "size and depth of the voids", args.sim, style.at_redshift(ztab.get(last)))
        style.save_figure(fig, style.part(base, "size_depth"))
    return radii, edges, abund


def size_function_and_table(args, stats, panel, ztab, box, snaps, z, methods, method_used, prefix_used, radii,
                            edges, abund, outdir, name_tag, work):
    """The size function figure (on its own catalogue under --size-smooth) and population_stats<tag>.npz with every
    figure's numbers."""
    sf_tag = "" if args.size_rv == SIZE_FUNCTION_RV else f"_{args.size_rv}"     # a non-default R_v: its own npz
    # the png is untagged only for 'delta08', whatever the default: an untagged size-function png has
    # always meant the smoothed-field delta08 radius, and a name must not change meaning
    rv_png = "" if args.size_rv == "delta08" else f"_{args.size_rv}"
    # the png is tagged whenever its catalogue is not the other figures' ('_ss5' at the default: the untagged png
    # is the production-smoothing one, and a name must not change meaning); the npz, which holds every figure's
    # statistics, only off the default
    ss_png = f"_ss{float(args.size_smooth):g}" if size_smooth_active(args.size_smooth) else ""
    sf_path = outdir / f"population_size_function{name_tag}{rv_png}{ss_png}.png"
    sf_tag += size_smooth_tag(args.size_smooth)
    if size_smooth_active(args.size_smooth):
        # the size function on its own, less smoothed catalogue; its axes, cut and labels in that sigma
        with smoothing_cells(args.size_smooth):
            print(f"  size function: catalogue at {config.SMOOTHING_SIGMA_CELLS:g} cells = "
                  f"{settings.smoothing_length_mpc():.3g} Mpc")
            sf_stats = size_function_stats(args, panel, work)
            sf = size_function_figure(sf_stats, [s for s in panel if s in sf_stats], ztab, box, args, methods, sf_path)
            sf["size_function_smooth_cells"] = float(config.SMOOTHING_SIGMA_CELLS)
            sf["size_function_smooth_mpc"] = float(settings.smoothing_length_mpc())
    else:
        sf = size_function_figure(stats, panel, ztab, box, args, methods, sf_path)
        sf["size_function_smooth_cells"] = float(config.SMOOTHING_SIGMA_CELLS)
        sf["size_function_smooth_mpc"] = float(settings.smoothing_length_mpc())

    np.savez_compressed(
        outdir / f"population_stats{name_tag}{sf_tag}.npz",
        snaps=np.array(snaps), redshift=z, box_mpc=np.array([box[s] for s in snaps]),
        method=np.array([method_used[s] for s in snaps]), prefix=np.array([prefix_used[s] for s in snaps]),
        abundance_radii_mpc=radii, abundance_edges_mpc=edges,
        **{k: np.array([stats[s][k] for s in snaps])
           for k in ("n_total", "n_bbks", "n_resolved", "n_deep", "n_counted", "n_no_rv", "n_overlapping",
                     "r_eff_pct", "r_v_pct", "e_pct", "p_pct", "delta_pct")},
        abundance_radius="r_v", abundance_distinct=not args.keep_overlaps,
        n_rv_all=np.array([stats[s]["n_rv_all"] for s in snaps]),
        **sf,
        **{f"abundance_{key}_{part}": np.asarray(vals[i])
           for key, vals in abund.items() for i, part in enumerate(("n_cum", "n_cum_err", "dn_dlnr", "dn_dlnr_err"))})
    print(f"-> {outdir}/population_{{evolution,distributions,abundance}}{name_tag}_*.png, {sf_path.stem}_*.png, "
          f"population_stats{name_tag}{sf_tag}.npz")


def main():
    args = build_parser().parse_args()
    style.apply()
    settings.apply_smoothing_args(args, "void-population")

    use_data_root(args.data_root)      # --data-root for the trees, group catalogues and ladder too
    ztab = lamina.redshift_table(args.sim)
    if args.size_fixed_r:              # only that figure: its own smoothings, snapshots and gate
        fixed_r_main(args, ztab)
        return
    ladder = snapshot_ladder(args.sim)

    with tempfile.TemporaryDirectory(prefix="void_population_") as work:
        stats, method_used, prefix_used, box, other, refused = population_statistics(args, ladder, work)

        if not stats:
            raise SystemExit(f"no {args.method} field grids for {args.sim} -- nothing to analyse"
                             + (f" ({len(refused)} snapshot(s) left out, see above)" if refused else ""))
        snaps = sorted(stats)
        z = np.array([ztab.get(s, stats[s]["redshift"]) for s in snaps])
        methods = sorted(set(method_used.values()))
        print(f"{args.sim} ({'/'.join(methods)}): population statistics at {len(snaps)} snapshots, "
              f"z = {np.nanmax(z):.2f} .. {np.nanmin(z):.2f}")
        for s in snaps:
            st = stats[s]
            print(f"  snap {s:3d} (z={ztab.get(s, float('nan')):6.2f}): total={st['n_total']:5d} "
                  f"bbks={st['n_bbks']:5d} resolved={st['n_resolved']:4d} deep={st['n_deep']:4d}  "
                  f"R_eff={st['r_eff_pct'][1]:5.2f} Mpc  e={st['e_pct'][1]:.3f}  "
                  f"p={st['p_pct'][1]:+.3f}  delta={st['delta_pct'][1]:+.3f}")

        outdir = FIGURE_ROOT / args.sim / settings.smoothing_tag()     # a non-default sigma: its own folder
        outdir.mkdir(parents=True, exist_ok=True)
        # the names say what they hold: untagged for PS-DTFE's default grids; another
        # estimator, a --prefix or --keep-overlaps is tagged so it never overwrites those (as the pk / profile files are)
        name_tag = names.output_tag(((m, prefix_used[s]) for s, m in method_used.items()), args.keep_overlaps)

        evolution_figure(args, stats, snaps, z, methods, outdir, name_tag)
        panel = distribution_figure(args, stats, ztab, methods, outdir, name_tag)
        radii, edges, abund = abundance_figure(args, stats, other, box, panel, snaps, ztab, methods, outdir, name_tag)
        size_function_and_table(args, stats, panel, ztab, box, snaps, z, methods, method_used, prefix_used, radii,
                                edges, abund, outdir, name_tag, work)


if __name__ == "__main__":
    main()
