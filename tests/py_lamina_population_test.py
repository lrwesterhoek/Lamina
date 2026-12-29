#!/usr/bin/env python3
"""Tests for ./lamina population (src/analysis/tools/tool_population.cc, theory.cc) on a synthetic snapshot folder (lognormal density, a
snapshot header at z = 0.5) with catalogues built under --python, and on voids drawn from a size function:
  * the samples, counts, percentiles and densities against plain NumPy on the catalogue, for each size-function radius, with and
    without overlaps; n(>R), dn/dlnR and the measured over the model's number at the median radius;
  * the linear theory (Vdn and SvdW size functions, their bin averages and n(>R), the Gaussian field's minima shapes) against the
    papers' formulas (_linear_theory.py) to 1e-8, and against what must come out: the share of walks, SvdW over Vdn, n(>R) as
    an integral;
  * the fixed-R samples (catalogue or raw-sphere distinct, re-centred, ungated) and their comparison across smoothings: the common
    range, counts, sub-cube bootstrap, ratios, chi^2 and the paired test; voids drawn from Vdn agree with it, a thinned
    sample does not;
  * every table's numbers against the stored ones (tests/_answers.py).
Usage:  python3 tests/py_lamina_population_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _answers import Answers, shapes
from _harness import REPO, Skip, check, setup, summary
from _linear_theory import DELTA_C, DELTA_V, R_OVER_RL, Linear, crossing, shape_pdf, shape_percentiles
from _plain_sums import apart
from _synthetic import fixed_r_table

TMP = Path(setup("lamina_population_", paths=("python", "tests"), mpl_agg=False))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
answers = Answers("py_lamina_population_test", TMP)
N, BOX, Z, CELL = 96, 96.0, 0.5, 1.0
SNAP = TMP / "SIM" / "snapdir_050"
ROOT = SNAP / "ps_output"
PLANCK = Linear()
PCT = (16, 50, 84)
# the model: numpy's pow and exp may round otherwise than libm's (AVX-512 SVML), and the two-barrier series cancels
# near its switch (x ~ 0.1, where its sum is ~1e-3 of its terms), so its last digits follow that rounding
TH = 1e-8


def make_snapshot():
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(5)
    SNAP.mkdir(parents=True)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.5, mode="wrap")
    rho = np.exp(1.5 * g / g.std())
    (rho / rho.mean()).astype(np.float32).tofile(f"{ROOT}.a_den")
    with h5py.File(SNAP / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = Z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / N ** 3 * 10.0, 0, 0, 0, 0])


make_snapshot()


def lamina(*args, smooth=3.0, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), "population", *([str(ROOT), "--smooth-cells", repr(smooth), "--python"] if smooth else []),
            *map(str, args)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina population failed ({p.returncode}): {p.stderr.strip()[-600:]}"
    return p


def read_table(path):
    import h5py
    with h5py.File(path, "r") as f:
        t = {k: f[k][()] for k in f}
        t.update({f"@{k}": (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()})
    return t


def table(name, *args, but=(), **kw):
    """The table of one run, once per name and held against the stored one."""
    path = TMP / f"{name}.h5"
    if not path.is_file():
        lamina("-o", path, *args, **kw)
        answers.table(name, path, but, shapes("e", "e_med", "e_pct", "p", "p_med", "p_pct"))
    return read_table(path)


def catalogue(path):
    import h5py
    with h5py.File(path, "r") as f:
        return {k: f["voids"][k][()] for k in f["voids"]}


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), f"{name}: {a} vs {b}"


def close(name, a, b, rel=TH):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    finite = np.isfinite(b)
    assert np.array_equal(a[~finite], b[~finite], equal_nan=True), f"{name}: another place without a number"
    err = np.max(np.abs(a[finite] - b[finite]) / np.maximum(np.abs(b[finite]), 1e-300), initial=0.0)
    assert err <= rel, f"{name} differs by {err:.2e} (relative)"


def abundance(r, radii, edges, vol=BOX ** 3):
    """n(>R) and dn/dlnR with their Poisson errors and counts, as the tables name them."""
    above, bins = (r[:, None] > radii).sum(axis=0), np.histogram(r, bins=edges)[0]
    dln = np.diff(np.log(edges))
    return {"n_cum": above / vol, "n_cum_err": np.sqrt(above) / vol, "count_cum": above, "dn_dlnr": bins / (vol * dln),
            "dn_dlnr_err": np.sqrt(bins) / (vol * dln), "count_bin": bins}


def distinct(cat):
    """Per void whether it is one of the distinct: from the deepest on, none with its centre in the sphere of min(R_v, R_eff) of
    one before it."""
    claims = np.fmin(cat["r_v_cells"], np.prod(cat["semi_axes"].astype(float), axis=1) ** (1 / 3) / CELL)
    claims[cat["well_resolved"] == 0] = np.nan
    return np.isin(np.arange(len(claims)), apart(cat["coords"], claims, np.argsort(cat["delta_values"], kind="stable"), N))


def t_samples():
    radius = {"delta08": "r_v_delta08_cells", "crossing": "r_v_cells", "ridge": "r_v_ridge_cells", "delta08raw": "raw08_r_cells"}
    for size_rv, keep in (("delta08", False), ("crossing", False), ("ridge", True), ("delta08raw", False)):
        c = table(f"samples {size_rv}", "--size-rv", size_rv, *(["--keep-overlaps"] if keep else []))
        cat = catalogue(c["@catalogue"])
        resolved, own = cat["well_resolved"] > 0, keep | distinct(cat)
        delta, (e, p) = cat["delta_values"].astype(float), cat["bbks_params"].T
        valid = (e >= 0) & (np.abs(p) <= e)
        r_v, r_sf = cat["r_v_cells"] * CELL, cat[radius[size_rv]] * CELL
        r_eff = np.prod(cat["semi_axes"].astype(float), axis=1) ** (1 / 3)
        counted, sized = resolved & np.isfinite(r_v) & own, resolved & np.isfinite(r_sf) & own
        raw = size_rv == "delta08raw"
        for k, v in {"n_total": len(e), "n_bbks": valid.sum(), "n_resolved": resolved.sum(), "n_deep": (resolved & (delta < c["@deep_threshold"])).sum(),
                     "n_counted": counted.sum(), "n_no_rv": (resolved & np.isnan(r_v)).sum(), "n_rv_all": np.isfinite(r_v).sum(),
                     "n_overlapping": (resolved & np.isfinite(r_v) & ~counted).sum(), "n_sf": sized.sum(), "rv_sf_definition": size_rv,
                     "n_sf_never_below": raw and cat["raw08_never_below"][counted].sum(),
                     "n_sf_capped": raw and cat["raw08_capped"][counted].sum(), "frac_sf_defined": np.isfinite(r_sf[counted]).mean()}.items():
            assert c[f"@{k}"] == v, f"{size_rv}: {k} {c['@' + k]} vs {v}"
        assert c["@n_resolved"] >= 20 and c["@n_sf"] > 5, f"only {c['@n_resolved']} resolved voids: the test field is too small"
        for name, x in (("r_v", r_v[counted]), ("e", e[valid]), ("p", p[valid]), ("delta", delta), ("r_eff", r_eff[resolved])):
            close(f"{size_rv}: {name}", c[name], x, 3e-7 if name == "r_eff" else 0)
            close(f"{size_rv}: {name}_pct", c[f"{name}_pct"], np.percentile(x, PCT), 3e-7 if name == "r_eff" else 0)
        for name, x in (("r_v_sf", r_sf[sized]), ("delta_resolved", delta[resolved]), ("delta_counted", delta[counted]), ("delta_valid", delta[valid])):
            same(f"{size_rv}: {name}", c[name], x)
        for k, n in (("counted", counted.sum()), ("total", len(e)), ("rv_all", np.isfinite(r_v).sum())):
            close(k, c[f"@{k}_per_mpc3"], n / BOX ** 3, 1e-15)
        close("the density's error", c["@counted_per_mpc3_err"], np.sqrt(counted.sum()) / BOX ** 3, 1e-15)
        close("resolved_fraction", c["@resolved_fraction"], resolved.mean(), 1e-15)
        assert c["@sigma_mpc"] == 3 * CELL, c["@sigma_mpc"]
        close(f"{size_rv}: radii", c["radii_mpc"], np.geomspace(0.9, 90, 40), 1e-14)
        close(f"{size_rv}: edges", c["edges_mpc"], np.geomspace(0.9, 90, 16), 1e-14)
        for pre, r in (("abundance", r_v[counted]), ("sf", r_sf[sized])):
            for k, v in abundance(r, c["radii_mpc"], c["edges_mpc"]).items():
                close(f"{size_rv}: {pre} {k}", c[f"{pre}_{k}"], v, 1e-13)
        # the ratio at the median radius: the number within exp(+-0.25) of it over the model averaged there
        r, med = r_sf[sized], np.median(r_sf[sized])
        near = ((r >= med * np.exp(-0.25)) & (r < med * np.exp(0.25))).sum()
        model = PLANCK.dn_dlnr(med * np.exp(np.linspace(-0.25, 0.25, 41)), Z).mean() * BOX ** 3 * 0.5
        assert c["@sf_median_rv_mpc"] == med and c["@sf_ratio_count"] == near, (c["@sf_median_rv_mpc"], med, near)
        close(f"{size_rv}: ratio at the median", c["@sf_ratio_at_median"], near / model)
        close(f"{size_rv}: its error", c["@sf_ratio_at_median_err"], np.sqrt(max(near, 1)) / model)


def theory_of(c, linear, model="vdn"):
    close(f"{model} dn/dlnR", c["sf_theory_dn_dlnr"], linear.dn_dlnr(c["sf_theory_r_mpc"], Z, model))
    close(f"{model} n(>R)", c["sf_theory_n_cum"], linear.number_above(c["radii_mpc"], Z, model))
    binned = linear.dn_dlnr_binned(c["edges_mpc"], Z, model)
    close(f"{model} bin averages", c["sf_theory_dn_dlnr_binned"], binned)
    with np.errstate(divide="ignore", invalid="ignore"):
        close("measured / model per bin", c["sf_ratio_bin"], c["sf_dn_dlnr"] / binned)
        close("its error", c["sf_ratio_bin_err"], c["sf_dn_dlnr_err"] / binned)


def t_theory():
    close("sigma_8", PLANCK.sigma(8 / 0.6774), [0.8159], 1e-4)
    assert 0.60 < PLANCK.growth(1.0) < 0.62 and abs(PLANCK.growth(50.0) * 51 / (PLANCK.growth(100.0) * 101) - 1) < 2e-3   # (D ~ a then)
    c, s = table("samples delta08"), table("svdw", "--model", "svdw")
    theory_of(c, PLANCK)
    theory_of(s, PLANCK, "svdw")
    assert s["@model"] == "svdw"
    close("SvdW / Vdn", s["sf_theory_dn_dlnr"], c["sf_theory_dn_dlnr"] * R_OVER_RL ** 3, 1e-10)
    r, f = c["sf_theory_r_mpc"], c["sf_theory_dn_dlnr"]                # 0.9 to 90 Mpc
    # the volume of the voids: the share of the walks that cross first between the two variances, of all delta_c / (delta_c + delta_v)
    ends = PLANCK.sigma(r[[-1, 0]] / R_OVER_RL, Z)
    sigma = np.geomspace(1e-2, 1e3, 20000)
    share = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    close("the walks that cross", share(crossing(sigma), np.log(sigma)), DELTA_C / (DELTA_C + DELTA_V), 2e-6)
    walks = np.geomspace(*ends, 4000)
    close("the voids' volume", share(4 / 3 * np.pi * r ** 3 * f, np.log(r)), share(crossing(walks), np.log(walks)), 3e-3)
    above = np.append(np.cumsum(((f[1:] + f[:-1]) / 2 * np.diff(np.log(r)))[::-1])[::-1], 0)
    close("n(>R) as the integral of dn/dlnR", c["sf_theory_n_cum"][:20], np.interp(np.log(c["radii_mpc"][:20]), np.log(r), above), 5e-3)
    e, p = shape_percentiles()
    close("Gaussian field minima: e", c["grf_e_pct"], e)
    close("Gaussian field minima: p", c["grf_p_pct"], p)
    assert 0.15 < e[1] < 0.25 and 0.0 < p[1] < 0.05, (e, p)            # (BBKS's figure 7: the most common e is near 0.2)


def t_header_cosmology():
    """The snapshot header's Omega0 and OmegaLambda reach the size function's theory; the counts do not move; a header without them
    keeps Planck 2015 (t_theory)."""
    import shutil
    import h5py
    snap2 = TMP / "SIM2" / "snapdir_050"
    snap2.mkdir(parents=True, exist_ok=True)
    shutil.copy(f"{ROOT}.a_den", snap2 / "ps_output.a_den")
    shutil.copy(SNAP / "combined_050.hdf5", snap2 / "combined_050.hdf5")
    with h5py.File(snap2 / "combined_050.hdf5", "a") as f:
        f["Header"].attrs["Omega0"], f["Header"].attrs["OmegaLambda"] = 0.25, 0.75
    b, c = table("samples delta08"), table("cosmology", snap2 / "ps_output", "--smooth-cells", "3.0", "--python", smooth=None)
    assert b["@cosmology"] == "header+planck2015" and c["@cosmology"] == "header", (b["@cosmology"], c["@cosmology"])
    assert (c["@omega_m"], c["@omega_lambda"], c["@hubble_h"]) == (0.25, 0.75, 0.6774)
    for k in ("n_total", "n_resolved", "n_sf"):
        assert c[f"@{k}"] == b[f"@{k}"], k
    same("dn/dlnR measured", c["sf_dn_dlnr"], b["sf_dn_dlnr"])
    theory_of(c, Linear(om=0.25, ol=0.75))
    assert not np.allclose(c["sf_theory_dn_dlnr"], b["sf_theory_dn_dlnr"], rtol=1e-3), "the theory did not move"


def t_shapes():
    """--shape-boot and --grf: the medians of e and p with the 16th and 84th percentile of their bootstrap, and what a Gaussian field
    has at the heights nu = -delta / sigma_0 of the minima."""
    c = table("shapes", "--shape-boot", 50, "--shape-seed", 7, "--grf", "--grf-redshift", repr(Z))
    for k, seed in (("e", 7), ("p", 8)):
        x = c[k]
        again = np.median(x[np.random.default_rng(seed).integers(0, x.size, size=(50, x.size))], axis=1)
        same(f"{k}_med", c[f"{k}_med"], [np.median(x), *np.percentile(again, (16, 84))])
    s0, _, _, gamma = PLANCK.moments(3 * CELL, Z)
    assert c["@grf_sigma_mpc"] == 3 * CELL and 0 < gamma < 1, (c["@grf_sigma_mpc"], gamma)
    close("grf_gamma", c["@grf_gamma"], gamma)
    nu = -c["delta_valid"] / s0
    e, p = shape_percentiles(nu, gamma)
    close("grf_heights_e_pct", c["grf_heights_e_pct"], e)
    close("grf_heights_p_pct", c["grf_heights_p_pct"], p)
    x, _, share = shape_pdf(nu, gamma)
    close("grf_pdf_e_x", c["grf_pdf_e_x"], x)
    close("grf_pdf_e", c["grf_pdf_e"], share.sum(axis=1) / (x[1] - x[0]), 1e-7)
    deeper = [shape_percentiles(np.array([h]), gamma)[0][1] for h in (0.5, 2.0, 4.0)]
    assert deeper[0] > deeper[1] > deeper[2], deeper                   # the higher a peak, the rounder
    # no redshift: NaN at the heights, the all-minima numbers still there
    c = table("shapes without a redshift", "--grf", "--grf-redshift", "nan")
    assert np.isnan(c["grf_heights_e_pct"]).all() and c["grf_pdf_e"].size == 0 and np.isfinite(c["grf_e_pct"]).all()


def compared(name, tables, box=BOX, z=Z, given=None):
    """The table of --fixed-r-combine on --fixed-r tables, held against the sums on their samples."""
    c = table(name, "--fixed-r-combine", *tables, *(["--range", *map(repr, given)] if given else []), smooth=None)
    samples = [read_table(t) for t in tables]
    rs, sigmas, vol = [s["fixed_r_r_mpc"] for s in samples], [float(s["@sigma_mpc"]) for s in samples], box ** 3
    # the common range: from 3 of the largest smoothing lengths to the scarcest sample's 5th largest radius, below 0.45 L
    lo = given[0] if given else 3 * max(sigmas)
    hi = given[1] if given else min(0.45 * box, *(np.sort(r)[-5] if r.size >= 5 else -np.inf for r in rs))
    same(f"{name}: n_above_lo", c["n_above_lo"], [(r >= lo).sum() for r in rs])
    assert c["@lo0"] == lo and bool(c["@empty"]) == (not given and hi < 1.15 * lo), (c["@lo0"], lo, hi)
    if c["@empty"]:
        assert np.isnan([c["@r_lo"], c["@r_hi"]]).all()
        return c
    assert (c["@r_lo"], c["@r_hi"]) == (lo, hi), (c["@r_lo"], c["@r_hi"], lo, hi)
    edges, radii = np.geomspace(lo, hi, 7), np.geomspace(lo, hi, 24)
    close(f"{name}: edges", c["edges_mpc"], edges, 1e-14)
    close(f"{name}: radii", c["radii_mpc"], radii, 1e-14)
    close(f"{name}: mid", c["mid_mpc"], np.sqrt(edges[1:] * edges[:-1]), 1e-14)
    edges, radii = c["edges_mpc"], c["radii_mpc"]
    binned, total = PLANCK.dn_dlnr_binned(edges, z), PLANCK.number_between(lo, hi, z)
    close(f"{name}: the model's dn/dlnR", c["theory_dn_dlnr"], binned)
    close(f"{name}: its n(>R)", c["theory_n_cum"], PLANCK.number_above(radii, z))
    close(f"{name}: its number in the range", c["@theory_total"], total)
    # the bootstrap: 27 sub-cubes of the box, drawn 500 times for all smoothings alike
    cubes, dln = np.arange(27), np.diff(np.log(edges))
    times = np.stack([np.bincount(d, minlength=27) for d in np.random.default_rng(20261011).integers(0, 27, size=(500, 27))]).astype(float)
    ratios, errors, boots = [], [], []
    for k, (s, r) in enumerate(zip(samples, rs)):
        i, j, l_ = (np.clip(np.floor(s["fixed_r_pos_mpc"] % box / box * 3).astype(int), 0, 2)).T
        in_cube = (9 * i + 3 * j + l_)[:, None] == cubes                                      # (voids, cubes)
        in_bin = (r[:, None] >= edges[:-1]) & (r[:, None] < edges[1:])                        # half open: r_hi is one void's radius
        inside = (r >= lo) & (r < hi)
        got = abundance(r[r < hi], radii, edges, vol)
        got.update({key: v for key, v in abundance(r, radii, edges, vol).items() if "cum" in key})
        got.update(n_cum_boot=(times @ (in_cube.T.astype(float) @ (r[:, None] > radii))).std(axis=0) / vol,
                   dn_dlnr_boot=(times @ (in_cube.T.astype(float) @ in_bin)).std(axis=0) / (vol * dln),
                   n_total=inside.sum(), n_distinct=r.size, n_expected=vol * total, ratio=inside.sum() / (vol * total),
                   ratio_err=np.sqrt(max(inside.sum(), 1)) / (vol * total),
                   **{key: s[f"@fixed_r_{key}"] for key in ("n_resolved", "n_never_below", "n_capped")})
        boots.append(times @ in_cube[inside].sum(axis=0) / (vol * total))
        got["ratio_boot"] = boots[-1].std()
        for key in ("", "_err", "_boot"):
            got[f"ratio_bin{key}"] = got[f"dn_dlnr{key}"] / binned
        for key, v in got.items():
            close(f"{name}, sample {k}: {key}", c[key][k], v, TH if "ratio" in key or key == "n_expected" else 1e-13)
        ratios.append(got["ratio"])
        errors.append(max(got["ratio_err"], got["ratio_boot"]))
    q, err = np.array(ratios), np.array(errors)
    assert bool(c["@consistent"]) == (np.abs(q - 1) <= 2 * err).all() and bool(c["@too_few"]) == (min(c["n_total"]) < 5)
    close(f"{name}: mean, scatter, error", [c[f"@{k}"] for k in ("ratio_mean", "ratio_scatter", "ratio_err_typical", "chi2")],
          [q.mean(), q.std(), np.median(err), (((q - q.mean()) / err) ** 2).sum()], TH)
    from scipy.stats import chi2
    close(f"{name}: chi2_95", c["@chi2_95"], chi2.ppf(0.95, len(q) - 1) if len(q) > 1 else np.inf, 1e-9)
    # the paired test: the differences over their spread in the same draws, nothing between two samples that are one
    d, boots, pairs = q[1:] - q[0], np.array(boots), [(j, k) for k in range(len(q)) for j in range(k)]
    if len(q) > 1:
        chi = d @ np.linalg.pinv(np.atleast_2d(np.cov(boots[1:] - boots[0])), 1e-9) @ d
        close(f"{name}: paired chi2", c["@paired_chi2"], chi, 1e-7)
    most = max((abs(q[k] - q[j]) / np.std(boots[k] - boots[j], ddof=1) for j, k in pairs if q[j] != q[k]), default=0)
    close(f"{name}: paired max sigma", c["@paired_max_sigma"], most, 1e-7)
    assert bool(c["@converged"]) == (c["@paired_chi2"] <= c["@chi2_95"])
    return c


def t_fixed_r():
    for recentre, by in ((False, "catalogue"), (True, "catalogue"), (True, "raw")):
        tables, tag = [], f"fixed R, {by}{', re-centred' * recentre}"
        for smooth in (2.0, 1.5, 1.25):
            name = f"{tag} at {smooth:g}"
            c = table(name, "--fixed-r", "--gate", "none", "--distinct", by, *(["--recentre"] if recentre else []), smooth=smooth)
            tables.append(TMP / f"{name}.h5")
            assert c["@gate"] == "none" and "_gatenone" in c["@catalogue"], (c["@gate"], c["@catalogue"])
            cat = catalogue(c["@catalogue"])
            pre = "raw08rc" if recentre else "raw08"
            resolved, centres = cat["well_resolved"] > 0, cat["raw08rc_coords" if recentre else "coords"]
            r = np.where(resolved, cat[f"{pre}_r_cells"], np.nan)
            deepest = np.argsort(cat["delta_values"], kind="stable")
            twice = 0
            if by == "raw":                      # the largest sphere first, none that touches one before it
                rows = apart(centres, r, np.argsort(-r, kind="stable"), N, touch=True)
            else:
                rows = np.flatnonzero(distinct(cat) & np.isfinite(r))
            if by != "raw" and recentre:         # two voids of one raw minimum are one, the deeper
                first = {tuple(centres[i]): i for i in deepest[::-1] if i in set(rows)}
                rows, twice = np.array(sorted(first.values())), len(rows) - len(first)
                assert c["@fixed_r_n_dup"] == twice, (c["@fixed_r_n_dup"], twice)
            same(f"{name}: radii", c["fixed_r_r_mpc"], r[rows] * CELL)
            same(f"{name}: centres", c["fixed_r_pos_mpc"], (centres[rows] + 0.5) * CELL)
            for k, n in (("n_resolved", resolved.sum()), ("n_never_below", cat[f"{pre}_never_below"][resolved].sum()),
                         ("n_capped", cat[f"{pre}_capped"][resolved].sum())):
                assert c[f"@fixed_r_{k}"] == n, (k, c[f"@fixed_r_{k}"], n)
            if recentre:
                off, r0 = cat["raw08rc_offset_cells"][rows], cat["raw08_r_cells"][rows] * CELL
                same(f"{name}: offsets", c["fixed_r_rc_offset_cells"], off)
                same(f"{name}: R0", c["fixed_r_rc_r0_mpc"], r0)
                close(f"{name}: the offsets' median", c["@fixed_r_rc_offset_median_cells"], np.median(off), 1e-14)
                close(f"{name}: the radii's gain", c["@fixed_r_rc_r_over_r0_median"], np.nanmedian(r[rows] * CELL / r0), 1e-14)
        rs = np.concatenate([read_table(t)["fixed_r_r_mpc"] for t in tables])
        assert rs.size >= 30, "too few fixed-R voids: the test field is too small"
        compared(f"{tag}, compared", tables)
        c = compared(f"{tag}, compared within a range", tables, given=(float(np.percentile(rs, 30)), float(np.percentile(rs, 95))))
        assert not c["@empty"], "a given range with voids came out empty"


def fixed_tables(name, box, samples):
    """--fixed-r tables of samples made by hand, (smoothing length, radii, centres) each, at z = 0."""
    paths = [TMP / f"{name} {k}.h5" for k in range(len(samples))]
    for path, (sigma, r, at) in zip(paths, samples):
        fixed_r_table(path, sigma, box, 0.0, r, at)
    return paths


def t_known_ranges():
    """The common range of hand-made radii: from 3 smoothing lengths to the 5th largest radius, empty when that is too narrow."""
    def of(name, *samples, given=None):
        c = compared(name, fixed_tables(name, 300.0, [(s, np.asarray(r, float), np.zeros((len(r), 3))) for s, r in samples]), 300.0, 0.0, given)
        return float(c["@r_lo"]), float(c["@r_hi"])
    assert of("two samples", (1.0, np.arange(1, 21)), (2.0, np.arange(1, 31))) == (6.0, 16.0)
    assert np.isnan(of("too few above", (2.0, np.arange(1, 9)))[0]) and np.isnan(of("too narrow", (2.0, [1, 2, 3, 4, 5] + [6.3] * 5))[0])
    assert of("a given range", (2.0, np.arange(1, 9)), given=(2.0, 7.0)) == (2.0, 7.0)


def t_drawn_from_the_model():
    """Voids drawn from the Vdn function: the measured number is the model's. All smoothings with 40 per cent of them agree with each
    other and not with the model, one with 40 per cent disagrees with the others; a tenth missing shows in the paired test
    alone, since the same voids are in both."""
    rng, box = np.random.default_rng(7), 400.0
    r, at = PLANCK.draw(rng, box, 3.0, 40.0)

    def of(name, shares, sigmas, r=r, at=at, box=box, **kw):
        kept = [rng.uniform(size=r.size) < share for share in shares]
        return compared(name, fixed_tables(name, box, [(s, r[k], at[k]) for s, k in zip(sigmas, kept)]), box, 0.0, **kw)
    good, thin, split = (of(f"drawn from the model, {shares}", shares, (2.0, 1.0, 0.6)) for shares in ((1, 1, 1), (.4, .4, .4), (1, 1, .4)))
    assert good["@r_lo"] == 6.0 and good["@r_hi"] in r and (good["n_total"] > 100).all(), (good["@r_hi"], good["n_total"])
    assert (np.abs(good["ratio"] - 1) < 3 * good["ratio_err"] + 0.05).all(), good["ratio"]
    assert good["@consistent"] and good["@converged"] and good["@paired_chi2"] == 0
    assert thin["@converged"] and not thin["@consistent"] and 0.3 < thin["@ratio_mean"] < 0.5, thin["@ratio_mean"]
    assert not split["@converged"] and not split["@consistent"], (split["@chi2"], split["@chi2_95"])
    assert of("hardly a void in the range", (1, 1, 1), (2.0, 1.0, 0.6), given=(39.0, 40.0))["@too_few"]
    r, at = PLANCK.draw(np.random.default_rng(11), 200.0, 3.0, 40.0)
    c = of("a tenth missing", (1, .9), (2.0, 1.0), r, at, 200.0)
    assert 200 < c["n_total"][0] < 1000 and c["@chi2"] <= c["@chi2_95"] < c["@paired_chi2"], (c["n_total"], c["@chi2"], c["@paired_chi2"])


def t_refusals():
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    for args, word in ((["-o", TMP / "x.h5", "--size-rv", "median"], "size-rv"),
                       (["-o", TMP / "x.h5", "--model", "ps"], "model"),
                       (["-o", TMP / "x.h5", "--range", "3", "1"], "range"),
                       (["-o", TMP / "x.h5", "--gate", "loose"], "gate")):
        p = lamina(*args, check_rc=False)
        assert p.returncode in (1, 2) and word in p.stderr, (args, p.returncode, p.stderr)
    lamina("-o", TMP / "plain.h5")
    p = lamina("--fixed-r-combine", TMP / "plain.h5", "-o", TMP / "x.h5", smooth=None, check_rc=False)
    assert p.returncode == 1 and "--fixed-r sample" in p.stderr, p.stderr


for name, fn in (("samples, counts, percentiles, densities, abundance and the ratio at the median, for each radius", t_samples),
                 ("e and p medians with their bootstrap, the Gaussian field's shapes at the minima's heights", t_shapes),
                 ("linear theory: Vdn / SvdW size function, bin averages, n(>R), Gaussian minima shapes", t_theory),
                 ("the snapshot header's cosmology reaches the size function's theory", t_header_cosmology),
                 ("fixed R: samples (distinct, re-centred, raw spheres, ungated) and their comparison", t_fixed_r),
                 ("fixed R: the common range of hand-made radii", t_known_ranges),
                 ("fixed R: voids drawn from the model agree with it, thinned ones do not", t_drawn_from_the_model)):
    answers.check(name, fn)
check("bad arguments refused", t_refusals)
raise SystemExit(summary())
