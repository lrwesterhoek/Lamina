#!/usr/bin/env python3
"""Tests for ./lamina population (src/analysis/tool_population.cc, theory.cc) against the numbers
plot_void_population.py computed itself (tests/_population_ref.py, its functions as they were) and dtfelib.theory, on a
synthetic snapshot folder (lognormal density, a snapshot header at z = 0.5) with catalogues built under --python:
  * the samples, counts and percentiles (snapshot_stats) for each size-function radius, with and without overlaps;
  * n(>R) and dn/dlnR with Poisson errors, the measured/model ratio at the median radius (ratio_at);
  * the linear theory: sigma(R), the Vdn and SvdW size functions, their bin averages and n(>R), the Gaussian field's
    minima shapes: to 1e-8 (numpy may round pow and exp differently, and the two-barrier series cancels);
  * the fixed-R samples (catalogue or raw-sphere distinct, re-centred, ungated) and their comparison across smoothings
    (fixed_r_statistics: range, counts, sub-cube bootstrap, ratios, chi^2 and the paired test).
Usage:  python3 tests/py_lamina_population_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_population_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, BOX, Z = 96, 96.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"
ROOT = SNAP / "ps_output"
# the model: numpy's pow and exp may round otherwise than libm's (AVX-512 SVML), and the two-barrier series cancels
# near its switch (x ~ 0.1, where its sum is ~1e-3 of its terms), so its last digits follow that rounding
TH = 1e-8
F32 = 2.5e-7     # numpy's float32 R_eff = (a b c)**(1/3) one float32 step off powf's there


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


def catalogue(path):
    """A catalogue lamina wrote, as the Python analysis's dict."""
    import h5py
    with h5py.File(path, "r") as f:
        cat = {k: f["voids"][k][()] for k in f["voids"]}
        cat["cell_mpc"] = float(f.attrs["cell_mpc"])
    return cat


def patched():
    from dtfelib import catalog
    catalog.frame_of = lambda products: (BOX / N, BOX, N, "header")
    catalog.assert_frame = lambda cat, cell: None


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    ok = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)
    if not ok:
        bad = ~((a == b) | (np.isnan(a) & np.isnan(b))) if a.dtype.kind == "f" else a != b
        i = np.argwhere(bad)[0]
        raise AssertionError(f"{name} differs at {int(bad.sum())} of {a.size} (first {tuple(i)}: {a[tuple(i)]!r} vs "
                             f"{b[tuple(i)]!r})")


def close(name, a, b, rel=TH):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{name}: NaN in other places"
    assert np.array_equal(np.isinf(a), np.isinf(b)), f"{name}: inf in other places"
    f = np.isfinite(a)
    err = np.max(np.abs(a[f] - b[f]) / np.maximum(np.abs(b[f]), 1e-300)) if f.any() else 0.0
    assert err <= rel, f"{name} differs by {err:.2e} (relative)"


def raw_of(cat, rc=False):
    """raw_radius.raw_radii's dict from the radii the catalogue holds (lamina measures them as raw_radius does)."""
    cell = cat["cell_mpc"]
    pre = "raw08rc_" if rc else "raw08_"
    out = {"r_cells": cat[pre + "r_cells"], "never_below": cat[pre + "never_below"].astype(bool),
           "capped": cat[pre + "capped"].astype(bool)}
    out["r_mpc"] = out["r_cells"] * cell
    if rc:
        out["coords_rc"] = cat["raw08rc_coords"]
        out["offset_cells"] = cat["raw08rc_offset_cells"]
        out["r0_mpc"] = cat["raw08_r_cells"] * cell
    return out


def t_snapshot_stats():
    import _population_ref as R
    patched()
    for size_rv, keep in (("delta08", False), ("crossing", False), ("ridge", True), ("delta08raw", False)):
        out = TMP / f"pop_{size_rv}_{int(keep)}.h5"
        lamina("-o", out, "--size-rv", size_rv, *(["--keep-overlaps"] if keep else []))
        c = read_table(out)
        cat = catalogue(c["@catalogue"])
        raw = raw_of(cat) if size_rv == "delta08raw" else None
        st = R.snapshot_stats(cat, N, keep, size_rv, raw)
        assert st["n_resolved"] >= 20, f"only {st['n_resolved']} resolved voids: the test field is too small"
        for k in ("n_total", "n_bbks", "n_resolved", "n_deep", "n_counted", "n_no_rv", "n_overlapping", "n_rv_all",
                  "n_sf", "n_sf_never_below", "n_sf_capped"):
            assert int(c[f"@{k}"]) == st[k], f"{size_rv}: {k} {c['@' + k]} vs {st[k]}"
        assert c["@rv_sf_definition"] == st["rv_sf_definition"], (c["@rv_sf_definition"], st["rv_sf_definition"])
        same(f"{size_rv}: frac_sf_defined", c["@frac_sf_defined"], st["frac_sf_defined"])
        for k in ("r_v_pct", "e_pct", "p_pct", "delta_pct"):
            same(f"{size_rv}: {k}", c[k], st[k])
        close(f"{size_rv}: r_eff_pct", c["r_eff_pct"], st["r_eff_pct"], F32)
        close(f"{size_rv}: sample r_eff", c["r_eff"], st["_r_eff"], F32)
        for k in ("delta_resolved", "r_v", "delta_counted", "e", "p", "delta_valid", "r_v_sf", "delta"):
            same(f"{size_rv}: sample {k}", c[k], st["_" + k])
        # n(>R) and dn/dlnR (catalog.void_abundance / void_dn_dlnr), the ratio at the median radius
        from dtfelib import catalog
        sig = float(c["@sigma_mpc"])
        assert sig == 3.0 * BOX / N, sig
        radii, edges = np.geomspace(0.3 * sig, 30.0 * sig, 40), np.geomspace(0.3 * sig, 30.0 * sig, 16)
        close(f"{size_rv}: radii", c["radii_mpc"], radii, 1e-14)
        close(f"{size_rv}: edges", c["edges_mpc"], edges, 1e-14)
        for pre, sample in (("abundance", st["_r_v"]), ("sf", st["_r_v_sf"])):
            n_cum, err, cnt = catalog.void_abundance(sample, BOX, c["radii_mpc"])
            dn, derr, dcnt = catalog.void_dn_dlnr(sample, BOX, c["edges_mpc"])
            same(f"{pre} count_cum", c[f"{pre}_count_cum"], cnt)
            same(f"{pre} count_bin", c[f"{pre}_count_bin"], dcnt)
            for k, v in (("n_cum", n_cum), ("n_cum_err", err), ("dn_dlnr", dn), ("dn_dlnr_err", derr)):
                close(f"{size_rv}: {pre} {k}", c[f"{pre}_{k}"], v, 1e-14)
        med = float(np.median(st["_r_v_sf"]))
        same(f"{size_rv}: median", c["@sf_median_rv_mpc"], med)
        ratio, rerr, rn = R.ratio_at(st["_r_v_sf"], BOX, med, Z)
        assert int(c["@sf_ratio_count"]) == rn, (c["@sf_ratio_count"], rn)
        close(f"{size_rv}: ratio at median", c["@sf_ratio_at_median"], ratio)
        close(f"{size_rv}: its error", c["@sf_ratio_at_median_err"], rerr)


def t_theory():
    from dtfelib import theory
    out = TMP / "pop_delta08_0.h5"
    if not out.is_file():
        lamina("-o", out)
    c = read_table(out)
    close("sigma_8", theory.sigma_tophat(8.0 / 0.6774), 0.8159, 1e-4)        # the normalisation itself (grid accuracy)
    close("Vdn dn/dlnR", c["sf_theory_dn_dlnr"], theory.void_size_function(c["sf_theory_r_mpc"], Z, "vdn"))
    close("Vdn n(>R)", c["sf_theory_n_cum"], theory.void_cumulative(c["radii_mpc"], Z, model="vdn"))
    e = c["edges_mpc"]
    want = np.array([np.mean(theory.void_size_function(np.geomspace(lo, hi, 21), Z, "vdn")) for lo, hi in zip(e[:-1], e[1:])])
    close("Vdn bin averages", c["sf_theory_dn_dlnr_binned"], want)
    with np.errstate(divide="ignore", invalid="ignore"):
        close("measured / Vdn per bin", c["sf_ratio_bin"], c["sf_dn_dlnr"] / want)
    grf = theory.minima_shape_percentiles(None)
    close("Gaussian field minima: e", c["grf_e_pct"], grf["e"])
    close("Gaussian field minima: p", c["grf_p_pct"], grf["p"])
    # SvdW, and a redshift where the voids are exp-rare
    out2 = TMP / "pop_svdw.h5"
    lamina("-o", out2, "--model", "svdw")
    s = read_table(out2)
    close("SvdW dn/dlnR", s["sf_theory_dn_dlnr"], theory.void_size_function(s["sf_theory_r_mpc"], Z, "svdw"))
    close("SvdW n(>R)", s["sf_theory_n_cum"], theory.void_cumulative(s["radii_mpc"], Z, model="svdw"))
    assert s["@model"] == "svdw"


def t_header_cosmology():
    """The snapshot header's Omega0 and OmegaLambda reach the size function's theory (dtfelib.theory with that
    cosmology); the counts do not move; a header without them keeps Planck 2015 (t_theory)."""
    import shutil
    import h5py
    from dtfelib import config, theory
    snap2 = TMP / "SIM2" / "snapdir_050"
    snap2.mkdir(parents=True, exist_ok=True)
    shutil.copy(f"{ROOT}.a_den", snap2 / "ps_output.a_den")
    shutil.copy(SNAP / "combined_050.hdf5", snap2 / "combined_050.hdf5")
    with h5py.File(snap2 / "combined_050.hdf5", "a") as f:
        f["Header"].attrs["Omega0"], f["Header"].attrs["OmegaLambda"] = 0.25, 0.75
    out = TMP / "pop_cos.h5"
    p = subprocess.run([str(LAMINA), "population", str(snap2 / "ps_output"), "--smooth-cells", "3.0", "--python", "-o",
                        str(out)], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-600:]
    c = read_table(out)
    base_path = TMP / "pop_delta08_0.h5"
    if not base_path.is_file():
        lamina("-o", base_path)
    b = read_table(base_path)
    assert b["@cosmology"] == "header+planck2015" and c["@cosmology"] == "header", (b["@cosmology"], c["@cosmology"])
    assert (c["@omega_m"], c["@omega_lambda"], c["@hubble_h"]) == (0.25, 0.75, 0.6774)
    for k in ("n_total", "n_resolved", "n_sf"):
        assert c[f"@{k}"] == b[f"@{k}"], k
    same("dn/dlnR measured", c["sf_dn_dlnr"], b["sf_dn_dlnr"])
    cosmo = dict(config.COSMOLOGY, Omega_m=0.25, Omega_Lambda=0.75)
    close("Vdn dn/dlnR, header cosmology", c["sf_theory_dn_dlnr"],
          theory.void_size_function(c["sf_theory_r_mpc"], Z, "vdn", cosmo=cosmo))
    close("Vdn n(>R), header cosmology", c["sf_theory_n_cum"],
          theory.void_cumulative(c["radii_mpc"], Z, model="vdn", cosmo=cosmo))
    assert not np.allclose(c["sf_theory_dn_dlnr"], b["sf_theory_dn_dlnr"], rtol=1e-3), "the theory did not move"


def fixed_entries(tables, recentre, distinct):
    """fixed_r_samples' entries from the catalogues the tables used (the reference selection on lamina's radii)."""
    import _population_ref as R
    from dtfelib import catalog
    entries = []
    for path in tables:
        c = read_table(path)
        cat = catalogue(c["@catalogue"])
        cell = cat["cell_mpc"]
        raw = raw_of(cat, recentre)
        resolved = np.asarray(cat["well_resolved"]).astype(bool)
        r = np.asarray(raw["r_mpc"], dtype=np.float64)
        centres = np.asarray(raw["coords_rc"] if recentre else cat["coords"], dtype=np.int64)
        if distinct == "raw":
            sel = R.raw_sphere_distinct(centres, r / float(cell), resolved, N)
        else:
            sel = catalog.distinct_mask(cat, resolved & np.isfinite(r), N)
        n_dup = 0
        if recentre and distinct != "raw":
            sel, n_dup = R._drop_same_centre(sel, centres, np.asarray(cat["delta_values"]))
        e = {"sigma_mpc": float(c["@sigma_mpc"]), "label": path.name, "r": {50: r[sel]},
             "pos": {50: (centres[sel].astype(np.float64) + 0.5) * float(cell)},
             "n_resolved": {50: int(resolved.sum())}, "n_never_below": {50: int(raw["never_below"][resolved].sum())},
             "n_capped": {50: int(raw["capped"][resolved].sum())}, "n_dup": n_dup}
        if recentre:
            e["rc"] = {"offset_cells": np.asarray(raw["offset_cells"])[sel], "r0_mpc": np.asarray(raw["r0_mpc"])[sel]}
        entries.append((c, e))
    return entries


def t_fixed_r():
    import _population_ref as R
    patched()
    for recentre, distinct in ((False, "catalogue"), (True, "catalogue"), (True, "raw")):
        tag = f"{int(recentre)}{distinct[0]}"
        tables = []
        for sm in (2.0, 1.5, 1.25):
            out = TMP / f"fixed_{tag}_{sm:g}.h5"
            lamina("-o", out, "--fixed-r", "--gate", "none", "--distinct", distinct,
                   *(["--recentre"] if recentre else []), smooth=sm)
            tables.append(out)
        entries = fixed_entries(tables, recentre, distinct)
        for c, e in entries:
            assert c["@gate"] == "none" and "_gatenone" in c["@catalogue"], (c["@gate"], c["@catalogue"])
            same(f"{tag}: fixed-R radii", c["fixed_r_r_mpc"], e["r"][50])
            same(f"{tag}: fixed-R centres", c["fixed_r_pos_mpc"], e["pos"][50])
            for k in ("n_resolved", "n_never_below", "n_capped"):
                assert int(c[f"@fixed_r_{k}"]) == e[k][50], (k, c[f"@fixed_r_{k}"], e[k][50])
            if recentre:
                same(f"{tag}: offsets", c["fixed_r_rc_offset_cells"], e["rc"]["offset_cells"])
                same(f"{tag}: R0", c["fixed_r_rc_r0_mpc"], e["rc"]["r0_mpc"])
                if distinct != "raw":
                    assert int(c["@fixed_r_n_dup"]) == e["n_dup"], (c["@fixed_r_n_dup"], e["n_dup"])
        assert sum(e["r"][50].size for _c, e in entries) >= 30, "too few fixed-R voids: the test field is too small"
        # the comparison across the smoothings: the common range, and a given range that holds voids
        rs = np.concatenate([e["r"][50] for _c, e in entries])
        given = (float(np.percentile(rs, 30)), float(np.percentile(rs, 95)))
        for rng_ in (None, given):
            out = TMP / f"fixed_{tag}_{'auto' if rng_ is None else 'given'}.h5"
            lamina("--fixed-r-combine", *tables, "-o", out, *(["--range", repr(rng_[0]), repr(rng_[1])] if rng_ else []),
                   smooth=None)
            c = read_table(out)
            st = R.fixed_r_statistics([e for _c, e in entries], {50: BOX}, {50: Z}, [50], rng_)[50]
            same(f"{tag}: n_above_lo", c["n_above_lo"], st["n_above_lo"])
            same(f"{tag}: lo0", c["@lo0"], st["lo0"])
            assert bool(c["@empty"]) == st["empty"], (c["@empty"], st["empty"])
            same(f"{tag}: r_lo", c["@r_lo"], st["r_lo"])
            same(f"{tag}: r_hi", c["@r_hi"], st["r_hi"])
            if st["empty"]:
                assert rng_ is None, "a given range with voids came out empty"
                continue
            for k in ("edges", "radii", "mid"):
                close(f"{tag}: {k}", c[f"{k}_mpc"], st[k], 1e-14)
            close(f"{tag}: theory dn/dlnR", c["theory_dn_dlnr"], st["theory_dn_dlnr"])
            close(f"{tag}: theory n(>R)", c["theory_n_cum"], st["theory_n_cum"])
            for k in ("n_cum", "n_cum_err", "n_cum_boot", "dn_dlnr", "dn_dlnr_err", "dn_dlnr_boot", "ratio_bin",
                      "ratio_bin_err", "ratio_bin_boot"):
                close(f"{tag}: {k}", c[k], np.array([p[k] for p in st["per"]]),
                      1e-14 if k in ("n_cum", "n_cum_err", "n_cum_boot", "dn_dlnr", "dn_dlnr_err", "dn_dlnr_boot") else TH)
            same(f"{tag}: count_cum", c["count_cum"], np.array([p["count_cum"] for p in st["per"]]))
            same(f"{tag}: count_bin", c["count_bin"], np.array([p["count_bin"] for p in st["per"]]))
            for k in ("n_total", "n_distinct", "n_resolved", "n_never_below", "n_capped"):
                same(f"{tag}: {k}", c[k], np.array([p[k] for p in st["per"]]))
            for k in ("ratio", "ratio_err", "ratio_boot", "n_expected"):
                close(f"{tag}: {k}", c[k], np.array([p[k] for p in st["per"]]))
            for k in ("ratio_mean", "ratio_scatter", "ratio_err_typical", "chi2"):
                close(f"{tag}: {k}", c[f"@{k}"], st[k], 1e-9)
            close(f"{tag}: chi2_95", c["@chi2_95"], st["chi2_95"], 1e-9)
            close(f"{tag}: paired chi2", c["@paired_chi2"], st["paired_chi2"], 1e-8)
            close(f"{tag}: paired max sigma", c["@paired_max_sigma"], st["paired_max_sigma"], 1e-9)
            for k in ("consistent", "converged", "too_few"):
                assert bool(c[f"@{k}"]) == bool(st[k]), (tag, k, c[f"@{k}"], st[k])


def t_refusals():
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    for args, word in ((["-o", TMP / "x.h5", "--size-rv", "median"], "size-rv"),
                       (["-o", TMP / "x.h5", "--model", "ps"], "model"),
                       (["-o", TMP / "x.h5", "--range", "3", "1"], "range"),
                       (["-o", TMP / "x.h5", "--gate", "loose"], "gate")):
        p = lamina(*args, check_rc=False)
        assert p.returncode in (1, 2) and word in p.stderr, (args, p.returncode, p.stderr)
    p = lamina("--fixed-r-combine", TMP / "pop_delta08_0.h5", "-o", TMP / "x.h5", smooth=None, check_rc=False)
    assert p.returncode == 1 and "--fixed-r sample" in p.stderr, p.stderr


def t_crossbox_numbers():
    """--shape-boot / --grf (plot_void_crossbox's worker before: median_ci, grf_shapes, the all-minima percentiles and
    e's pdf) and the figures' densities."""
    import _crossbox_ref as XB
    from dtfelib import theory
    out = TMP / "pop_crossbox.h5"
    lamina("-o", out, "--shape-boot", 50, "--shape-seed", 7, "--grf", "--grf-redshift", repr(Z))
    c = read_table(out)
    same("e_med", c["e_med"], XB.median_ci(c["e"], 50, 7))
    same("p_med", c["p_med"], XB.median_ci(c["p"], 50, 8))
    sig = float(c["@grf_sigma_mpc"])
    assert sig == float(c["@sigma_cells"]) * float(c["@cell_mpc"]), sig
    ge, gp = XB.grf_shapes(c["delta_valid"], Z, sig)
    close("grf_heights_e_pct", c["grf_heights_e_pct"], ge)
    close("grf_heights_p_pct", c["grf_heights_p_pct"], gp)
    gamma = theory.bbks_gamma(sig)[0]
    close("grf_gamma", c["@grf_gamma"], gamma)
    pdf = theory.minima_shape_pdf(-np.asarray(c["delta_valid"]) / theory.spectral_moments(sig, Z)[0], gamma)
    close("grf_pdf_e_x", c["grf_pdf_e_x"], pdf["e"])
    close("grf_pdf_e", c["grf_pdf_e"], pdf["pdf_e"], 1e-7)
    vol = BOX ** 3
    nt, nr, nc = int(c["@n_total"]), int(c["@n_resolved"]), int(c["@n_counted"])
    same("resolved_fraction", c["@resolved_fraction"], nr / max(nt, 1))
    same("counted_per_mpc3", c["@counted_per_mpc3"], nc / vol)
    same("counted_per_mpc3_err", c["@counted_per_mpc3_err"], np.sqrt(nc) / vol)
    same("total_per_mpc3", c["@total_per_mpc3"], nt / vol)
    same("rv_all_per_mpc3", c["@rv_all_per_mpc3"], int(c["@n_rv_all"]) / vol)
    # no redshift: NaN at the heights, the all-minima numbers still there
    lamina("-o", out, "--grf", "--grf-redshift", "nan")
    c = read_table(out)
    assert np.isnan(c["grf_heights_e_pct"]).all() and c["grf_pdf_e"].size == 0 and np.isfinite(c["grf_e_pct"]).all()


for name, fn in (("samples, counts, percentiles, abundance and ratio_at as snapshot_stats, for each radius", t_snapshot_stats),
                 ("the cross-box worker's numbers: e, p medians with their bootstrap, the Gaussian-field shapes, "
                  "densities", t_crossbox_numbers),
                 ("linear theory: Vdn / SvdW size function, bin averages, n(>R), Gaussian minima shapes", t_theory),
                 ("the snapshot header's cosmology reaches the size function's theory", t_header_cosmology),
                 ("fixed R: samples (distinct, re-centred, raw spheres, ungated) and fixed_r_statistics", t_fixed_r),
                 ("bad arguments refused", t_refusals)):
    check(name, fn)
raise SystemExit(summary())
