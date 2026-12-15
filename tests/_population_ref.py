"""The numbers plot_void_population.py computed itself before lamina population did (its functions, copied from
the script as it was at 3d90216): the reference tests/py_lamina_population_test.py checks lamina against."""

import math

import numpy as np

from dtfelib import config, catalog, theory, raw_radius

PCT = (16, 50, 84)
SIZE_FUNCTION_RV = "delta08"
RAW_RV = "delta08raw"
SIZE_FUNCTION_MODEL = "vdn"
RATIO_HALF_WIDTH = 0.25
FIXED_R_MIN_SIGMA = 3.0
FIXED_R_MIN_COUNT = 5
FIXED_R_MIN_WIDTH = 1.15
FIXED_R_BINS = 6
FIXED_R_NSUB = 3
FIXED_R_NBOOT = 500
FIXED_R_SEED = 20261011
FIXED_R_CONSISTENT = 2.0


def r_v_definition(cat, definition="crossing"):
    """(R_v in Mpc per catalogue row, the definition used): catalog.r_v_mpc under 'definition'. A catalogue without
    that key, or a catalog module without the definitions, gives 'crossing' (the standard R_v) instead; the
    caller says so."""
    key = getattr(catalog, "R_V_KEYS", {}).get(definition)
    if definition != "crossing" and key is not None and key in cat:
        try:
            return np.asarray(catalog.r_v_mpc(cat, definition=definition), dtype=np.float64), definition
        except TypeError:                          # a catalog.r_v_mpc from before the definitions
            pass
    return catalog.r_v_mpc(cat), "crossing"


def ratio_at(r_v, box_mpc, r0, z, half=RATIO_HALF_WIDTH, model=SIZE_FUNCTION_MODEL):
    """The theory is averaged over the same window (it falls by decades across a wide bin)."""
    r = np.asarray(r_v, dtype=np.float64)
    r = r[np.isfinite(r)]
    if not (np.isfinite(r0) and r0 > 0 and np.isfinite(z)):
        return np.nan, np.nan, 0
    n = int(((r >= r0 * math.exp(-half)) & (r < r0 * math.exp(half))).sum())
    grid = r0 * np.exp(np.linspace(-half, half, 41))
    th = np.float64(np.mean(theory.void_size_function(grid, z, model)))    # 0 at high z: an inf ratio, not a raise
    meas = n / (float(box_mpc) ** 3 * 2.0 * half)
    return meas / th, math.sqrt(max(n, 1)) / (float(box_mpc) ** 3 * 2.0 * half) / th, n


def bbks_valid(cat):
    """The correlation scripts' validity mask (plot_marked_correlation_BBKS.void_sample)."""
    e, p = cat["bbks_params"][:, 0], cat["bbks_params"][:, 1]
    return np.isfinite(e) & np.isfinite(p) & (e >= 0) & (np.abs(p) <= e)


def snapshot_stats(cat, n_grid=None, keep_overlaps=False, size_rv=SIZE_FUNCTION_RV, raw=None):
    """Per-snapshot population statistics from one pipeline void catalog. The size function's sample: the same with
    R_v under 'size_rv' (r_v_definition; '_r_v_sf', its definition in 'rv_sf_definition')."""
    valid = bbks_valid(cat)
    resolved = cat["well_resolved"].astype(bool)
    deep = resolved & (cat["delta_values"] < config.DEEP_VOID_THRESHOLD)

    e, p = cat["bbks_params"][:, 0], cat["bbks_params"][:, 1]
    r_eff = catalog.r_eff_mpc(cat)          # (a b c)^(1/3) where well resolved, NaN elsewhere: the one definition
    r_v = catalog.r_v_mpc(cat)
    with_rv = resolved & np.isfinite(r_v)
    counted = with_rv if keep_overlaps else catalog.distinct_mask(cat, with_rv, int(n_grid or config.FIELD_RESOLUTION))
    # said, not silent: the resolved voids without R_v (no crossing within 15 sigma: the larger,
    # deeper ones -- the large-R end of n(>R_v) is low by them) and those inside a deeper void's region
    if size_rv == "crossing" or (size_rv == RAW_RV and raw is None):
        r_sf, sf_def, sf_sel = r_v, "crossing", counted
    elif size_rv == RAW_RV:
        r_sf, sf_def = np.asarray(raw["r_mpc"], dtype=np.float64), RAW_RV
        with_sf = resolved & np.isfinite(r_sf)
        sf_sel = with_sf if keep_overlaps else catalog.distinct_mask(cat, with_sf, int(n_grid or config.FIELD_RESOLUTION))
    else:
        r_sf, sf_def = r_v_definition(cat, size_rv)
        with_sf = resolved & np.isfinite(r_sf)
        sf_sel = with_sf if keep_overlaps else catalog.distinct_mask(cat, with_sf, int(n_grid or config.FIELD_RESOLUTION))

    def pct(x, sel):
        x = np.asarray(x, dtype=float)[sel]
        x = x[np.isfinite(x)]
        return np.percentile(x, PCT) if x.size else np.full(3, np.nan)

    return {
        "n_total": int(len(cat["coords"])),
        "n_bbks": int(valid.sum()),
        "n_resolved": int(resolved.sum()),
        "n_deep": int(deep.sum()),
        "n_counted": int(counted.sum()),
        "n_no_rv": int((resolved & ~np.isfinite(r_v)).sum()),
        "n_overlapping": int(with_rv.sum() - counted.sum()),
        "n_rv_all": int(np.isfinite(r_v).sum()),
        "n_sf": int(sf_sel.sum()),
        # the fraction of the distinct (crossing R_v) voids whose size_rv radius exists: delta08 is NaN
        # where no sphere about the minimum is as empty as -0.8
        "frac_sf_defined": float(np.isfinite(r_sf[counted]).mean()) if counted.any() else float("nan"),
        "rv_sf_definition": sf_def,
        # delta08raw only: of the distinct (crossing R_v) voids, those whose raw enclosed contrast never
        # went below -0.8 within reach (a wisp on the centre) and those still below at the reach (no crossing)
        "n_sf_never_below": int(np.asarray(raw["never_below"])[counted].sum()) if sf_def == RAW_RV else 0,
        "n_sf_capped": int(np.asarray(raw["capped"])[counted].sum()) if sf_def == RAW_RV else 0,
        "r_eff_pct": pct(r_eff, resolved),
        "r_v_pct": pct(r_v, counted),
        "e_pct": pct(e, valid),
        "p_pct": pct(p, valid),
        "delta_pct": pct(cat["delta_values"], np.ones(len(e), bool)),
        # raw samples for the distribution and abundance figures
        "_r_eff": r_eff[resolved & np.isfinite(r_eff)],
        "_delta_resolved": np.asarray(cat["delta_values"], dtype=float)[resolved & np.isfinite(r_eff)],
        "_r_v": r_v[counted],
        "_delta_counted": np.asarray(cat["delta_values"], dtype=float)[counted],
        "_e": e[valid], "_p": p[valid],
        "_delta_valid": np.asarray(cat["delta_values"], dtype=float)[valid],
        "_r_v_sf": r_sf[sf_sel],
        "_delta": np.asarray(cat["delta_values"], dtype=float),
    }


def _drop_same_centre(sel, centres, depth) -> tuple:
    """(sel without the rows whose re-centred cell another selected row already holds -- the deeper by 'depth' kept
    --, how many were dropped)."""
    sel = np.asarray(sel, dtype=bool).copy()
    rows = np.nonzero(sel)[0]
    rows = rows[np.argsort(np.asarray(depth, dtype=np.float64)[rows], kind="stable")]
    seen, ndup = set(), 0
    for i in rows:
        key = tuple(int(v) for v in centres[i])
        if key in seen:
            sel[i] = False
            ndup += 1
        else:
            seen.add(key)
    return sel, ndup


def raw_sphere_distinct(centres, r_cells, sample, n_grid) -> np.ndarray:
    """The distinct voids by their RAW -0.8 spheres (--fixed-r-distinct raw): among the 'sample' rows with a radius,
    the largest sphere first, none that OVERLAPS a sphere already kept (centre distance below the sum of the
    radii, periodic)."""
    r_cells = np.asarray(r_cells, dtype=np.float64)
    centres = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
    rows = np.nonzero(np.asarray(sample, dtype=bool) & np.isfinite(r_cells))[0]
    rows = rows[np.argsort(-r_cells[rows], kind="stable")]
    out = np.zeros(r_cells.size, dtype=bool)
    kc, kr, nk = np.empty((rows.size, 3)), np.empty(rows.size), 0
    for i in rows:
        if nk:
            d = centres[i] - kc[:nk]
            d -= n_grid * np.rint(d / n_grid)
            if ((d * d).sum(axis=1) < (kr[:nk] + r_cells[i]) ** 2).any():
                continue
        out[i] = True
        kc[nk], kr[nk] = centres[i], r_cells[i]
        nk += 1
    return out


def fixed_r_range(samples, sigmas, box_mpc, r_range=None) -> tuple:
    """The common complete range (r_lo, r_hi) in Mpc of the radius samples (one per smoothing) found at 'sigmas':
    r_lo = FIXED_R_MIN_SIGMA x the LARGEST sigma, r_hi = the smallest over the smoothings of the radius with
    FIXED_R_MIN_COUNT voids at or above it, at most the raw reach (raw_radius.RAW_REACH_FRAC L)."""
    if r_range is not None:
        lo, hi = float(r_range[0]), float(r_range[1])
    else:
        lo = FIXED_R_MIN_SIGMA * float(max(sigmas))
        tops = []
        for r in samples:
            r = np.sort(np.asarray(r, dtype=np.float64)[np.isfinite(r)])
            tops.append(r[-FIXED_R_MIN_COUNT] if r.size >= FIXED_R_MIN_COUNT else -np.inf)
        hi = min(min(tops), raw_radius.RAW_REACH_FRAC * float(box_mpc))
        if hi < FIXED_R_MIN_WIDTH * lo:
            return np.nan, np.nan
    return (lo, hi) if np.isfinite(lo) and np.isfinite(hi) and hi > lo else (np.nan, np.nan)


def bootstrap_counts(r, pos, box_mpc, edges, radii, nsub=None, nboot=None, seed=None) -> dict:
    """Sub-cube bootstrap of the counts of radii 'r' (centres 'pos', Mpc) in the bins 'edges', above each of 'radii'
    and in [edges[0], edges[-1]): the box cut into nsub^3 cubes, nsub^3 of them drawn with replacement per draw
    (the sample variance of a clustered population, which Poisson's sqrt N leaves out). {'hist'."""
    nsub = int(nsub or FIXED_R_NSUB)
    nboot = int(nboot or FIXED_R_NBOOT)
    r = np.asarray(r, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    edges, radii = np.asarray(edges, dtype=np.float64), np.asarray(radii, dtype=np.float64)
    ncube = nsub ** 3
    ijk = np.clip(np.floor(np.mod(pos, float(box_mpc)) / float(box_mpc) * nsub).astype(np.int64), 0, nsub - 1)
    cube = (ijk[:, 0] * nsub + ijk[:, 1]) * nsub + ijk[:, 2]
    hist = np.zeros((ncube, edges.size - 1))
    cum = np.zeros((ncube, radii.size))
    tot = np.zeros(ncube)
    for c in range(ncube):
        rc = r[cube == c]
        hist[c] = np.histogram(rc[rc < edges[-1]], bins=edges)[0]
        cum[c] = (rc[:, None] > radii[None, :]).sum(axis=0)
        tot[c] = ((rc >= edges[0]) & (rc < edges[-1])).sum()
    rng = np.random.default_rng(FIXED_R_SEED if seed is None else seed)
    draws = rng.integers(0, ncube, size=(nboot, ncube))
    mult = np.stack([np.bincount(d, minlength=ncube) for d in draws]).astype(np.float64)    # (nboot, ncube)
    return {"hist": mult @ hist, "cum": mult @ cum, "tot": mult @ tot}


def fixed_r_statistics(entries, box, ztab, snaps, r_range=None, model=SIZE_FUNCTION_MODEL) -> dict:
    """The fixed-R comparison per snapshot: the common range (fixed_r_range), per smoothing n(>R) and dn/dlnR with
    Poisson and sub-cube bootstrap errors, the bin-averaged model (theory.void_dn_dlnr_binned), the ratio per bin
    and ONE ratio per smoothing over the whole range."""
    out = {}
    for s in snaps:
        have = [e for e in entries if s in e["r"]]
        z = float(ztab.get(s, np.nan))
        if not have or s not in box:
            continue
        b = float(box[s])
        vol = b ** 3
        lo, hi = fixed_r_range([e["r"][s] for e in have], [e["sigma_mpc"] for e in have], b, r_range)
        lo0 = FIXED_R_MIN_SIGMA * max(e["sigma_mpc"] for e in have) if r_range is None else float(r_range[0])
        st = {"z": z, "box_mpc": b, "r_lo": lo, "r_hi": hi, "labels": [e["label"] for e in have],
              "sigma_mpc": np.array([e["sigma_mpc"] for e in have]), "empty": not np.isfinite(lo), "per": [],
              # the voids above the range's lower end per smoothing: said when the range is empty (why no test)
              "n_above_lo": np.array([int((np.asarray(e["r"][s]) >= lo0).sum()) for e in have]), "lo0": lo0}
        out[s] = st
        if st["empty"] or not np.isfinite(z):
            st["empty"] = True
            continue
        edges = np.geomspace(lo, hi, FIXED_R_BINS + 1)
        mid = np.sqrt(edges[1:] * edges[:-1])
        radii = np.geomspace(lo, hi, 24)
        dln = np.log(edges[1:] / edges[:-1])
        th_bin = theory.void_dn_dlnr_binned(edges, z, model=model)
        th_cum = theory.void_cumulative(radii, z, model=model)
        th_tot = theory.void_number_between(lo, hi, z, model=model)
        st.update(edges=edges, mid=mid, radii=radii, theory_dn_dlnr=th_bin, theory_n_cum=th_cum, theory_total=th_tot)
        boot_ratio = []
        for e in have:
            r = e["r"][s]
            n_cum, err, cnt = catalog.void_abundance(r, b, radii)
            # half-open [lo, hi) like n_total, the bootstrap and Vdn's number: hi is a sample radius
            # (the scarcest smoothing's 5th largest) that np.histogram's closed last bin would count, one void too many
            dn, derr, dcnt = catalog.void_dn_dlnr(r[r < hi], b, edges)
            bs = bootstrap_counts(r, e["pos"][s], b, edges, radii)
            n_tot = int(((r >= lo) & (r < hi)).sum())
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                ratio_bin = dn / th_bin
                p = {"label": e["label"], "sigma_mpc": e["sigma_mpc"], "n_cum": n_cum, "n_cum_err": err,
                     "n_cum_boot": bs["cum"].std(axis=0) / vol, "count_cum": cnt,
                     "dn_dlnr": dn, "dn_dlnr_err": derr, "dn_dlnr_boot": bs["hist"].std(axis=0) / (vol * dln),
                     "count_bin": dcnt, "ratio_bin": ratio_bin, "ratio_bin_err": derr / th_bin,
                     "ratio_bin_boot": bs["hist"].std(axis=0) / (vol * dln) / th_bin, "n_total": n_tot,
                     "n_distinct": int(r.size), "n_resolved": int(e["n_resolved"].get(s, 0)),
                     "n_never_below": int(e["n_never_below"].get(s, 0)), "n_capped": int(e["n_capped"].get(s, 0)),
                     "n_expected": vol * th_tot, "ratio": n_tot / (vol * th_tot), "ratio_err": math.sqrt(max(n_tot, 1)) / (vol * th_tot),
                     "ratio_boot": float(bs["tot"].std()) / (vol * th_tot)}
            st["per"].append(p)
            boot_ratio.append(bs["tot"] / (vol * th_tot))        # this smoothing's whole-range ratio per draw
        rat = np.array([p["ratio"] for p in st["per"]])
        errs = np.array([max(p["ratio_err"], p["ratio_boot"]) for p in st["per"]])
        st["ratio_mean"] = float(np.mean(rat))
        st["ratio_scatter"] = float(np.std(rat)) if rat.size > 1 else 0.0       # across the smoothings
        st["ratio_err_typical"] = float(np.median(errs))
        st["consistent"] = bool(np.all(np.abs(rat - 1.0) <= FIXED_R_CONSISTENT * errs))
        # 'converged' = no significant difference: the ratios differ by no more than the PAIRED sub-cube bootstrap
        # allows: they are catalogues of one density field that largely count the same voids, and the sample variance
        # in 'errs' is common to all of them and cancels in their differences. A chi^2 on independent 'errs' therefore
        # overstates the spread of the differences and is biased toward 'agree'. bootstrap_counts draws the same
        # sub-cubes for every smoothing, so the differences per draw carry only what the catalogues do NOT share.
        st["chi2"] = float(np.sum((rat - rat.mean()) ** 2 / np.maximum(errs, 1e-300) ** 2))
        st["chi2_95"] = float(_chi2_95(rat.size - 1)) if rat.size > 1 else np.inf
        st["paired_chi2"], st["paired_max_sigma"] = paired_difference_test(rat, np.array(boot_ratio))
        st["converged"] = bool(st["paired_chi2"] <= st["chi2_95"])
        # a forced range (--fixed-r-range) can hold almost no voids: 0 of an expected 0.04 is 'consistent' and says
        # nothing, so the verdict is withheld below FIXED_R_MIN_COUNT voids in any smoothing
        st["too_few"] = bool(min(p["n_total"] for p in st["per"]) < FIXED_R_MIN_COUNT)
    return out


def paired_difference_test(rat, boot) -> tuple:
    """(chi^2 for n - 1 dof, the largest pairwise difference in sigma) of the ratios 'rat' (n smoothings) against
    their PAIRED bootstrap draws 'boot' (n, nboot) -- the same resamples for every smoothing: the contrasts rat[k]
    - rat[0] with the covariance of their draws."""
    rat = np.asarray(rat, dtype=np.float64)
    boot = np.asarray(boot, dtype=np.float64).reshape(rat.size, -1)
    if rat.size < 2:
        return 0.0, 0.0
    tol = 1e-9 * max(float(np.max(np.abs(rat))), 1e-300)

    def _sig(d, var):
        return 0.0 if abs(d) <= tol else (abs(d) / math.sqrt(var) if var > tol ** 2 else np.inf)

    d = rat[1:] - rat[0]
    db = boot[1:] - boot[0]
    cov = np.atleast_2d(np.cov(db))
    lam, vec = np.linalg.eigh(cov)
    proj = vec.T @ d
    chi2 = 0.0
    for lm, pr in zip(lam, proj):
        s_ = _sig(pr, lm)
        chi2 = np.inf if not np.isfinite(s_) else chi2 + s_ * s_
    pair = max(_sig(rat[k] - rat[j], float(np.var(boot[k] - boot[j], ddof=1)))
               for k in range(rat.size) for j in range(k))
    return float(chi2), float(pair)


def _chi2_95(dof: int) -> float:
    from scipy.stats import chi2
    return chi2.ppf(0.95, dof)



def table_of(st, box_mpc, z, sigma_mpc, model=SIZE_FUNCTION_MODEL, sigma_cells=10.0, max_axis_mpc=np.inf,
             method="ps", prefix=""):
    """A 'lamina population' table (as dtfelib.lamina.read_table gives it) holding the old statistics 'st' of
    snapshot_stats: what the figure tests feed plot_void_population.stats_of. The size-function and abundance
    arrays as the old figures computed them."""
    radii = np.geomspace(0.3 * sigma_mpc, 30.0 * sigma_mpc, 40)
    edges = np.geomspace(0.3 * sigma_mpc, 30.0 * sigma_mpc, 16)
    t = {f"@{k}": int(st[k]) for k in ("n_total", "n_bbks", "n_resolved", "n_deep", "n_counted", "n_no_rv",
                                       "n_overlapping", "n_rv_all", "n_sf")}
    t.update({"@n_sf_never_below": int(st.get("n_sf_never_below", 0)), "@n_sf_capped": int(st.get("n_sf_capped", 0)),
              "@frac_sf_defined": float(st.get("frac_sf_defined", np.nan)),
              "@rv_sf_definition": str(st["rv_sf_definition"]), "@max_axis_mpc": float(max_axis_mpc),
              "@sigma_mpc": float(sigma_mpc), "@sigma_cells": float(sigma_cells), "@box_mpc": float(box_mpc),
              "@redshift": float(z), "@method": method, "@prefix": prefix, "@model": model})
    t.update({k: np.asarray(st[k], dtype=float) for k in ("r_eff_pct", "r_v_pct", "e_pct", "p_pct", "delta_pct")})
    t.update({k: np.asarray(st[f"_{k}"], dtype=float) for k in ("r_eff", "delta_resolved", "r_v", "delta_counted", "e",
                                                               "p", "delta_valid", "r_v_sf", "delta")})
    t.update(radii_mpc=radii, edges_mpc=edges)
    for name, r in (("abundance", st["_r_v"]), ("sf", st["_r_v_sf"])):
        n_cum, err, cnt = catalog.void_abundance(r, box_mpc, radii)
        dn, derr, dcnt = catalog.void_dn_dlnr(r, box_mpc, edges)
        t.update({f"{name}_n_cum": n_cum, f"{name}_n_cum_err": err, f"{name}_count_cum": cnt,
                  f"{name}_dn_dlnr": dn, f"{name}_dn_dlnr_err": derr, f"{name}_count_bin": dcnt})
    rv = np.asarray(st["_r_v_sf"], dtype=float)
    med = float(np.median(rv)) if rv.size else np.nan
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ratio, rerr, rn = ratio_at(rv, box_mpc, med, z, model=model)
    t.update({"@sf_median_rv_mpc": med, "@sf_ratio_at_median": float(ratio), "@sf_ratio_at_median_err": float(rerr),
              "@sf_ratio_count": int(rn)})
    if np.isfinite(z):
        fine = np.geomspace(0.3 * sigma_mpc, 30.0 * sigma_mpc, 200)
        th_mid = np.array([np.mean(theory.void_size_function(np.geomspace(lo, hi, 21), z, model))
                           for lo, hi in zip(edges[:-1], edges[1:])])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            rr, re_ = t["sf_dn_dlnr"] / th_mid, t["sf_dn_dlnr_err"] / th_mid
        t.update(sf_theory_r_mpc=fine, sf_theory_dn_dlnr=theory.void_size_function(fine, z, model),
                 sf_theory_n_cum=theory.void_cumulative(radii, z, model=model), sf_theory_dn_dlnr_binned=th_mid,
                 sf_ratio_bin=rr, sf_ratio_bin_err=re_)
    grf = theory.minima_shape_percentiles(None)
    t.update(grf_e_pct=np.asarray(grf["e"], dtype=float), grf_p_pct=np.asarray(grf["p"], dtype=float))
    return t
