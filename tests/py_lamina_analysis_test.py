#!/usr/bin/env python3
"""Tests for the compiled void analysis, ./lamina profiles and ./lamina environment (src/analysis/void_stats), against
the Python analysis (dtfelib.profiles, dtfelib.classify, plot_void_environment's summary) on a synthetic snapshot
folder (lognormal density, a smooth velocity field, stream counts, a snapshot header at z = 0.5), both on the void
catalogue built with --python:
  * the per-void shell profiles (density, radial velocity, single-stream fraction), the stacks and their bootstrap
    bands (numpy's random numbers), the interior single-stream fractions: identical;
  * the HSW fits: the same fit to the optimiser's tolerance; linear-theory v_r and the enclosed contrasts to 1e-13
    (numpy's x**3 may use another pow);
  * the environment: every criterion's measure, the flags and the summary (fractions, bootstrap band, agreement,
    per-type percentiles);
  * --centres measures given voids without a catalogue;
  * further grids (--fields): the shells' means and medians and their stacks: identical.
Usage:  python3 tests/py_lamina_analysis_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_analysis_", paths=("python", "python/plot"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, SIGMA, FOOTPRINT, BOX, Z = 96, 3.0, 5, 96.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"
ROOT = SNAP / "ps_output"
REL = 1e-13      # numpy's float64 x**3 may come from another pow than the C library's (AVX-512 SVML)
F32 = 2.5e-7     # and its float32 R_eff = (a b c)**(1/3) one float32 step off powf's there


def _smooth(rng, shape, s):
    from scipy import ndimage
    g = ndimage.gaussian_filter(rng.standard_normal(shape), s, mode="wrap")
    return g / g.std()


def make_snapshot():
    import h5py
    rng = np.random.default_rng(11)
    SNAP.mkdir(parents=True)
    rho = np.exp(1.2 * _smooth(rng, (N, N, N), 2.0))
    rho = (rho / rho.mean()).astype(np.float32)
    rho.tofile(f"{ROOT}.a_den")
    vel = np.stack([300.0 * _smooth(rng, (N, N, N), 3.0) for _ in range(3)], axis=-1).astype(np.float32)
    vel.tofile(f"{ROOT}.a_vel")
    streams = np.where(rho > 2.0, 3.0, 1.0).astype(np.float32)
    streams[rng.random((N, N, N)) < 0.02] = 1.0004          # within the tolerance: single stream
    streams.tofile(f"{ROOT}.a_streams")
    hidden = (rng.random((N, N, N)) < 0.01).astype(np.float32)
    hidden.tofile(f"{ROOT}.a_hidden_streams")
    with h5py.File(SNAP / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = Z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / N ** 3 * 10.0, 0, 0, 0, 0])


make_snapshot()


def lamina(cmd, *args):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), cmd, str(ROOT), "--smooth-cells", str(SIGMA), "--footprint", str(FOOTPRINT), "--python",
            *args]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, f"lamina {cmd} failed ({p.returncode}): {p.stderr.strip()[-600:]}"
    return p


def read_table(path):
    import h5py
    with h5py.File(path, "r") as f:
        t = {k: f[k][()] for k in f}
        t.update({f"@{k}": v for k, v in f.attrs.items()})
    return t


_CAT = {}


def catalogue():
    """The --python catalogue lamina built (the profiles run builds it), as the Python analysis's dict."""
    if _CAT:
        return _CAT
    import h5py
    files = sorted(SNAP.glob("ps_output.voids*_py.h5"))
    if not files:
        lamina("voids")
        files = sorted(SNAP.glob("ps_output.voids*_py.h5"))
    with h5py.File(files[0], "r") as f:
        _CAT.update({k: f["voids"][k][()] for k in f["voids"]})
        _CAT["cell_mpc"] = float(f.attrs["cell_mpc"])
    return _CAT


class Products:
    """What profiles.void_profiles and classify.classify_voids read of a snapshot, from the synthetic folder."""
    def __init__(self):
        from dtfelib import io, gridtools as dtfe
        self.fs = io.FieldSet(SNAP, method="ps")
        self.redshift = float(self.fs.meta.redshift)
        self.density_raw = self.fs.density(units="mean")
        self.delta_smoothed = dtfe.smooth_field(dtfe.calculate_density_contrast(self.density_raw), sigma=SIGMA)

    def voids(self):
        return dict(catalogue())


def patched():
    """The frame checks of a real snapshot (LAMINA_SIM's table) do not apply to the synthetic box."""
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


def close(name, a, b, rel=REL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{name}: NaN in other places"
    f = np.isfinite(a)
    err = np.max(np.abs(a[f] - b[f]) / np.maximum(np.abs(b[f]), 1e-300)) if f.any() else 0.0
    assert err <= rel, f"{name} differs by {err:.2e} (relative)"


_PROF = {}


def python_profiles(radius="r_v"):
    if radius in _PROF:
        return _PROF[radius]
    from dtfelib import profiles
    patched()
    catalogue()
    p = Products()
    prof = profiles.void_profiles(p, radius=radius)
    edges = profiles.default_edges_mpc(SIGMA * BOX / N, BOX, radius)
    st = profiles.stack(prof, edges_mpc=edges, n_boot=200)
    fits = profiles.fit_stack(prof, edges, min_count=st["min_count"]) if radius == "r_v" else None
    _PROF[radius] = (prof, st, fits, edges)
    return _PROF[radius]


def t_profiles():
    out = TMP / "prof.h5"
    lamina("profiles", "-o", str(out))
    c = read_table(out)
    prof, st, fits, edges = python_profiles()
    assert len(prof["index"]) >= 15, f"only {len(prof['index'])} voids profiled: the test field is too small"
    same("edges", c["edges"], np.asarray(edges))
    same("index", c["index"], prof["index"])
    for k in ("r_mpc", "r_v_mpc", "delta_c"):
        same(k, c[k], prof[k])
    close("r_eff_mpc", c["r_eff_mpc"], prof["r_eff_mpc"], F32)
    for k in ("density", "v_r", "single"):
        same(f"profile {k}", c[f"profile_{k}"], prof[k])
    same("single_interior", c["single_interior"], prof["single_interior"])
    assert c["@single_box"] == prof["single_box"], (c["@single_box"], prof["single_box"])
    assert c["@dropped"] == prof["dropped"] and c["@n_no_radius"] == prof["n_no_radius"] \
        and c["@n_overlapping"] == prof["n_overlapping"], "the sample's counts differ"
    same("count", c["count"], st["count"])
    assert (st["count"] >= st["min_count"]).sum() >= 2, f"too few stacked bins: {st['count']}"
    for k in ("density", "v_r", "single"):
        for part in ("mean", "lo", "hi"):
            same(f"{k} {part}", c[f"{k}_{part}"], st[k][part])


def t_fits_and_linear():
    from dtfelib import profiles
    c = read_table(TMP / "prof.h5") if (TMP / "prof.h5").is_file() else None
    if c is None:
        t_profiles()
        c = read_table(TMP / "prof.h5")
    prof, st, fits, edges = python_profiles()
    ok_py = np.array([f["ok"] for f in fits])
    same("hsw ok", c["hsw_ok"].astype(bool), ok_py)
    assert ok_py.any(), "no fit to compare"
    for i, f in enumerate(fits):
        if not f["ok"]:
            continue
        py = np.array([f["params"][q] for q in profiles.HSW_PARAMS])
        cc = c["hsw_params"][i]
        # the same minimum: chi2 no worse than scipy's, parameters to the fit's own tolerance
        assert c["hsw_chi2_dof"][i] <= f["chi2_dof"] * (1 + 1e-6) + 1e-12, \
            f"bin {i}: chi2/dof {c['hsw_chi2_dof'][i]} vs scipy's {f['chi2_dof']}"
        assert np.allclose(cc, py, rtol=2e-3, atol=1e-4), f"bin {i}: parameters {cc} vs scipy's {py}"
        assert bool(c["hsw_constrained"][i]) == f["constrained"], f"bin {i}: constrained differs"
        if f["constrained"]:
            pe = np.array([f["errors"][q] for q in profiles.HSW_PARAMS])
            assert np.allclose(c["hsw_errors"][i], pe, rtol=2e-2), f"bin {i}: errors {c['hsw_errors'][i]} vs {pe}"
    r = np.asarray(prof["r_mpc"])
    for i in range(len(edges) - 1):
        if st["count"][i] < st["min_count"]:
            assert np.isnan(c["v_r_linear"][i]).all()
            continue
        sel = (r >= edges[i]) & (r < edges[i + 1])
        want = profiles.linear_v_r(st["bins"], st["density"]["mean"][i], float(np.mean(r[sel])), Z)
        close(f"linear v_r bin {i}", c["v_r_linear"][i], want)


def t_r_eff_and_options():
    out = TMP / "prof_reff.h5"
    lamina("profiles", "-o", str(out), "--radius", "r_eff", "--n-boot", "50", "--edges", "0", "4", "8", "12")
    c = read_table(out)
    from dtfelib import profiles
    patched()
    prof = profiles.void_profiles(Products(), radius="r_eff")
    st = profiles.stack(prof, edges_mpc=(0, 4, 8, 12), n_boot=50)
    same("index (r_eff)", c["index"], prof["index"])
    # numpy's float32 (a b c)**(1/3) is powf's here only where both round alike (AVX-512 SVML): where every R_eff
    # agrees, the profiles must be identical; else the rows that agree, and the stack to float32 rounding
    eq = c["r_eff_mpc"] == prof["r_eff_mpc"]
    assert eq.mean() > 0.7, f"only {eq.sum()} of {eq.size} R_eff agree"
    same("profile density (r_eff, R_eff equal)", c["profile_density"][eq], prof["density"][eq])
    check_stack = same if eq.all() else (lambda n, a, b: close(n, a, b, 1e-5))
    check_stack("density mean (r_eff)", c["density_mean"], st["density"]["mean"])
    check_stack("density lo (r_eff)", c["density_lo"], st["density"]["lo"])
    assert "hsw_params" not in c, "a fit in r / R_eff"
    # the catalogue was reused, and nothing but it and the tables was written
    names = sorted(p.name for p in SNAP.iterdir())
    assert sum(n.startswith("ps_output.voids") for n in names) == 1, names


def python_environment(criterion):
    """classify's measures and the summary plot_void_environment.py computed from them before lamina did
    (tests/_env_tables.py keeps that code)."""
    from dtfelib import classify
    import _env_tables as ET
    patched()
    e = classify.classify_voids(Products(), criterion=criterion)
    t = ET.env_table(e)
    return e, {**{k[1:]: v for k, v in t.items() if k.startswith("@")}, **{k: v for k, v in t.items() if k.endswith("_pct")}}


def t_environment():
    for criterion in ("velocity", "density-raw"):
        out = TMP / f"env_{criterion}.h5"
        lamina("environment", "-o", str(out), "--criterion", criterion)
        c = read_table(out)
        e, s = python_environment(criterion.replace("-", "_"))
        same(f"{criterion}: index", c["index"], e["index"])
        assert len(e["index"]) >= 15, f"only {len(e['index'])} voids typed"
        for k in ("v_shell_kms", "v_shell_norm", "r_v_mpc", "delta_c", "e", "p", "b_over_a", "c_over_a"):
            same(f"{criterion}: {k}", c[k], e[k])
        close(f"{criterion}: r_eff_mpc", c["r_eff_mpc"], e["r_eff_mpc"], F32)
        same(f"{criterion}: profile", c["profile"], e["profile"])
        same(f"{criterion}: center_frac", c["center_frac"], e["center_frac"])
        for k in ("delta_enclosed", "delta_smoothed_enclosed"):
            close(f"{criterion}: {k}", c[k], e[k])
        for k in ("vic", "vic_velocity", "vic_density_smoothed", "vic_density_raw"):
            same(f"{criterion}: {k}", c[k].astype(bool), np.asarray(e[k], dtype=bool))
        for k in ("n", "n_S", "n_R", "f_vic", "f_vic_lo", "f_vic_hi", "dropped"):
            assert c[f"@{k}"] == s[k], f"{criterion}: summary {k} {c['@' + k]} vs {s[k]}"
        for cr in ("velocity", "density_smoothed", "density_raw"):
            assert np.array_equal(c[f"@f_vic_{cr}"], s[f"f_vic_{cr}"], equal_nan=True), f"f_vic_{cr}"
            assert c[f"@n_{cr}"] == s[f"n_{cr}"], f"n_{cr}"
        for key in ("agree_velocity__density_smoothed", "agree_velocity__density_raw",
                    "agree_density_smoothed__density_raw"):
            assert np.array_equal(c[f"@{key}"], s[key], equal_nan=True) and c[f"@{key}_n"] == s[key + "_n"], key
        for key in ("r_v_mpc", "delta_c", "delta_enclosed", "delta_smoothed_enclosed", "v_shell_norm", "e", "p",
                    "c_over_a"):
            for t in ("R", "S"):
                close(f"{criterion}: {key}_{t}_pct", c[f"{key}_{t}_pct"], s[f"{key}_{t}_pct"])
        # the figure's mean profile per type: np.nanmean over the type's voids of lamina's own profiles
        vic = c["vic"].astype(bool)
        for t, sel in (("R", ~vic), ("S", vic)):
            assert sel.any(), f"{criterion}: no {t} voids to average"
            for k in ("profile", "profile_enclosed"):
                same(f"{criterion}: {k}_mean_{t}", c[f"{k}_mean_{t}"], np.nanmean(c[k][sel], axis=0))


def t_centres():
    """classify_tracks' use: the given centres measured by the criterion's grid alone (and the raw density); a centre
    without an R_v takes its nearest catalogue void's within the match distance, one too far stays untyped."""
    from dtfelib import classify
    from dtfelib import voids as V
    cat = catalogue()
    rows = np.nonzero(cat["distinct"].astype(bool))[0][:6]
    centres = (cat["coords"][rows] + 0.5) / N
    r_v = cat["r_v_cells"][rows] * cat["cell_mpc"]
    given_rv = np.array(r_v, dtype=float)
    match = np.full(len(rows), np.nan)
    given_rv[1], match[1] = np.nan, 0.05 * BOX              # matched: its own void, the crossing R_v
    centres[2] = (centres[2] + 0.007) % 1.0
    given_rv[2], match[2] = np.nan, 1e-6                    # no void that near: untyped
    centres[3] = (centres[3] + 0.013) % 1.0                 # off-centre, no match_mpc: --match-frac 0.05
    given_rv[3] = np.nan
    given_rv[4] = 0.4 * BOX                                 # its shells beyond half the box: untyped
    txt = TMP / "centres.txt"
    txt.write_text("".join(f"{float(a)!r} {float(b)!r} {float(c)!r} {float(r)!r}" + ("" if np.isnan(m) else f" {float(m)!r}")
                           + "\n" for (a, b, c), r, m in zip(centres, given_rv, match)))
    p = Products()
    pcat = {"coords": cat["coords"]}
    want_rv = given_rv.copy()
    for i in np.nonzero(np.isnan(given_rv))[0]:
        j, _d = V.match_catalog_void(pcat, centres[i], N, match[i] / BOX if np.isfinite(match[i]) else 0.05)
        want_rv[i] = float(cat["r_v_cells"][j] * cat["cell_mpc"]) if j is not None else np.nan
    assert np.isfinite(want_rv[[1, 3]]).all() and np.isnan(want_rv[2]), want_rv
    for criterion, grids in (("density_smoothed", {"density_smoothed": p.delta_smoothed + 1.0}),
                             ("velocity", {"velocity": p.fs.load("velocity", mode="ram"), "redshift": p.redshift}),
                             ("density_raw", {})):
        out = TMP / f"env_centres_{criterion}.h5"
        lamina("environment", "-o", str(out), "--criterion", criterion.replace("_", "-"), "--centres", str(txt),
               "--match-frac", "0.05")
        c = read_table(out)
        same(f"{criterion}: given R_v", c["given_r_v_mpc"], want_rv)
        ok = np.isfinite(want_rv)
        g = classify.measure_grid(p.density_raw, centres[ok], want_rv[ok], BOX / N, criterion=criterion, **grids)
        k = np.nonzero(ok)[0][g["kept"]]
        same(f"{criterion}: index", c["index"], k)
        assert 4 not in list(c["index"]) and 2 not in list(c["index"]), c["index"]
        for key in ("delta_enclosed", "delta_smoothed_enclosed", "v_shell_kms", "v_shell_norm"):
            close(f"{criterion}: {key}", c[key], g[key][g["kept"]])
        same(f"{criterion}: vic", c["vic"].astype(bool), np.asarray(g["vic"], bool)[g["kept"]])
        close(f"{criterion}: enclosed profile", c["profile_enclosed"],
              classify.enclosed_contrast(c["bins"], c["profile"]))
        if criterion != "velocity":
            assert np.isnan(c["v_shell_kms"]).all(), "only the criterion's grid is read"


def t_environment_script():
    """plot_void_environment.py over lamina, end to end: its npz holds what 'lamina environment' measures for the
    snapshot, and a tracked void is typed by the --centres run."""
    import io as _io
    from contextlib import redirect_stdout
    from dtfelib import cli, config
    import plot_void_environment as pev
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    pins = {"CELL_SIZE": BOX / N, "BOX_SIZE": BOX, "FIELD_RESOLUTION": N, "SMOOTHING_SIGMA_CELLS": SIGMA,
            "FOOTPRINT_SIZE": FOOTPRINT, "PRODUCTION_SMOOTHING": (SIGMA, FOOTPRINT)}
    saved, old_root = {k: getattr(config, k) for k in pins}, cli._data_root_override
    try:
        for k, v in pins.items():
            setattr(config, k, v)
        ref = TMP / "env_ref.h5"
        common = ["--smooth-mpc", repr(SIGMA * BOX / N), "--footprint", str(FOOTPRINT)]
        p = subprocess.run([str(LAMINA), "environment", str(SNAP), "-o", str(ref), *common], capture_output=True,
                           text=True, timeout=900)
        assert p.returncode == 0, p.stderr[-500:]
        t = read_table(ref)
        tdir = TMP / "tracks"
        tdir.mkdir(exist_ok=True)
        c0, r0 = t["center_frac"][0], float(t["r_v_mpc"][0])
        np.savez(tdir / "void3_track.npz", snap=np.array([50]), redshift=np.array([Z]), r_v=np.array([r0]),
                 r_eff=np.array([np.nan]), e=np.array([0.2]), p=np.array([0.0]), delta_min=np.array([-0.8]),
                 center0_frac=c0, ref_snap=np.int64(50), method="ps", prefix="ps_output.")
        buf = _io.StringIO()
        with redirect_stdout(buf):
            pev.main(["--sim", "SIM", "--data-root", str(TMP), "--tracking-dir", str(tdir)])
        text = buf.getvalue()
        out = Path(config.figures_path("void_environment")) / "SIM"
        names = sorted(q.name for q in out.iterdir())
        import _env_tables as ET
        want = ET.figure_files("_velocity", redshifts=("0.50",))
        assert names == sorted(want + ["environment_stats_velocity.npz"]), (sorted(set(names) ^ set(want)), text[-600:])
        with np.load(out / "environment_stats_velocity.npz") as z:
            for key in ("index", "vic", "delta_enclosed", "v_shell_norm", "r_v_mpc", "delta_c", "e"):
                same(f"npz snap050_{key}", z[f"snap050_{key}"], np.asarray(t[key], dtype=z[f"snap050_{key}"].dtype))
            assert list(z["n"]) == [t["@n"]] and list(z["f_vic"]) == [t["@f_vic"]], (z["n"], z["f_vic"])
            assert float(z["sigma_mpc"]) == SIGMA * BOX / N and list(z["redshift"]) == [Z]
            assert list(z["tracked_voids"]) == [3] and list(z["tracked_type"]) == ["S" if t["vic"][0] else "R"]
            close("tracked measure", z["tracked_measure"], [t["v_shell_norm"][0]])
        assert "f_vic = " in text and f"3: {'S' if t['vic'][0] else 'R'}" in text, text[-800:]
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        cli.use_data_root(old_root)


def python_evolution(c, rv_mpc, n_boot, min_count):
    """The overlay plot_void_profile_evolution.py computed itself before lamina did (its evolution() and _boot_mean,
    copied), on the per-void profiles of a lamina table."""
    from dtfelib import profiles, spectra

    def boot_mean(values, rng):
        v = np.asarray(values, dtype=np.float64)
        v = v[np.isfinite(v)]
        if not v.size:
            return np.nan, np.nan, np.nan
        if v.size < 2:
            return float(v.mean()), np.nan, np.nan
        means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
        return float(v.mean()), float(np.percentile(means, 16)), float(np.percentile(means, 84))

    cosmo = spectra.get_cosmology_params(Z)
    a, h = cosmo["a"], cosmo["H_z"]
    r = np.asarray(c["r_mpc"], dtype=np.float64)
    prof = {"bins": c["bins"], "r_mpc": r, "density": c["profile_density"],
            "v_r": c["profile_v_r"] / (a * h * r[:, None]), "single": c["profile_single"]}
    st = profiles.stack(prof, edges_mpc=rv_mpc, n_boot=n_boot, min_count=min_count)
    e = {"count": int(st["count"][0]), "stack": st}
    if st["count"][0] >= min_count:
        e["v_lin"] = profiles.linear_v_r(st["bins"], st["density"]["mean"][0], 1.0, Z) / (a * h)
        e["ratio"] = [[float(np.interp(xv, st["bins"], st["v_r"][k][0])) / float(np.interp(xv, st["bins"], e["v_lin"]))
                       for k in ("mean", "lo", "hi")] for xv in (0.5, 1.0)]
    sel = (r >= rv_mpc[0]) & (r < rv_mpc[1])
    if sel.sum() >= min_count:
        rng = np.random.default_rng(0)
        e["interior"] = [boot_mean(c["single_interior"][sel, j], rng) for j in range(len(c["interior_x"]))]
    return e


def t_overlay_and_restack():
    if not (TMP / "prof.h5").is_file():
        t_profiles()
    base = read_table(TMP / "prof.h5")
    i = int(np.argmax(base["count"]))                       # the fullest radius bin, so the overlay is stacked
    lo, hi = float(base["edges"][i]), float(base["edges"][i + 1])
    out = TMP / "prof_overlay.h5"
    lamina("profiles", "-o", str(out), "--overlay", repr(lo), repr(hi), "--n-boot", "120")
    c = read_table(out)
    for k in ("index", "r_mpc", "profile_density", "profile_v_r", "single_interior", "hsw_params"):
        same(f"{k} (with --overlay)", c[k], base[k])
    e = python_evolution(c, (lo, hi), 120, 5)
    assert e["count"] >= 5 and c["@overlay_count"] == e["count"], (c["@overlay_count"], e["count"])
    same("overlay edges", c["overlay_edges"], [lo, hi])
    for k in ("density", "single"):
        for part in ("mean", "lo", "hi"):
            same(f"overlay {k} {part}", c[f"overlay_{k}_{part}"], e["stack"][k][part][0])
    for part in ("mean", "lo", "hi"):          # v_r / (a H r): a and H(z) may round differently from numpy's
        close(f"overlay v_r {part}", c[f"overlay_v_r_{part}"], e["stack"]["v_r"][part][0])
    close("overlay v_lin", c["overlay_v_lin"], e["v_lin"])
    same("overlay ratio x", c["overlay_ratio_x"], [0.5, 1.0])
    close("overlay v_r / v_lin", c["overlay_ratio"], np.array(e["ratio"]), 1e-12)
    same("overlay interior", c["overlay_interior"], np.array(e["interior"]))
    # a restack of the saved per-void profiles with the same options is the same table, without grids or catalogue
    re = TMP / "prof_restack.h5"
    p = subprocess.run([str(LAMINA), "profiles", "--restack", str(out), "-o", str(re), "--overlay", repr(lo), repr(hi),
                        "--n-boot", "120"], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-600:]
    r = read_table(re)
    assert r["@restacked_from"] == str(out), r["@restacked_from"]
    for k, v in c.items():
        assert k in r, f"{k} missing from the restack"
        if k.startswith("@"):
            assert np.array_equal(np.asarray(r[k]), np.asarray(v)), f"{k}: {r[k]!r} vs {v!r}"
        else:
            same(f"restack {k}", r[k], v)
    # a restack with other bins: the per-void rows stay, the stacks follow the new edges
    re2 = TMP / "prof_restack2.h5"
    p = subprocess.run([str(LAMINA), "profiles", "--restack", str(out), "-o", str(re2), "--edges", "0", repr(hi), "40"],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-600:]
    r2 = read_table(re2)
    same("restack edges", r2["edges"], [0.0, hi, 40.0])
    same("restack rows", r2["profile_density"], c["profile_density"])
    assert "overlay_edges" not in r2
    from dtfelib import profiles
    st = profiles.stack({"bins": c["bins"], "r_mpc": c["r_mpc"], "density": c["profile_density"],
                         "v_r": c["profile_v_r"], "single": c["profile_single"]}, edges_mpc=(0.0, hi, 40.0), n_boot=200)
    same("restack density mean", r2["density_mean"], st["density"]["mean"])
    same("restack density hi", r2["density_hi"], st["density"]["hi"])
    for flag in ("--radius r_eff", "--sample deep", "--definition ridge", "--points 100", "--smooth-mpc 8", "--smooth-cells 4", "--footprint 21", "--coarsen 2",
                 "--smoothing fourier", "--gate ellipsoid", "--box-mpc 200", "--python"):
        p = subprocess.run([str(LAMINA), "profiles", "--restack", str(out), "-o", str(TMP / "x.h5"), *flag.split()],
                           capture_output=True, text=True)
        assert p.returncode == 2 and "--restack" in p.stderr, (flag, p.returncode, p.stderr)
    assert c["hsw_at_bound"].shape == c["hsw_params"].shape, c["hsw_at_bound"].shape


def shells_of(grid, c):
    """The mean and the median of 'grid' over the 400 points of each shell of the table's voids, as dtfelib samples them."""
    from dtfelib import environment, profiles
    dirs = profiles.fibonacci_sphere(400)
    centres = (catalogue()["coords"][c["index"]] + 0.5) / N
    radii = c["r_mpc"][:, None] / (BOX / len(grid)) * c["bins"]
    points = centres[:, None, None] + radii[..., None, None] * dirs / len(grid)
    v = environment.sample_grid(grid, points.reshape(-1, 3)).reshape(*radii.shape, 400)
    return v.mean(axis=-1), np.median(v, axis=-1)


def t_fields():
    """--fields: each grid's shell means and medians are dtfelib's, the dispersion's in (km/s)^2 at z = 0.5; stacked as
    profiles.stack stacks, and as the median over the voids, which stays 0 where most voids have a shell of zeros; the rest
    of the table does not move. --restack keeps them; --reuse takes them from a table that has the same ones."""
    from dtfelib import io, profiles
    if not (TMP / "prof.h5").is_file():
        t_profiles()
    base = read_table(TMP / "prof.h5")
    rng = np.random.default_rng(12)
    rho = np.fromfile(f"{ROOT}.a_den", np.float32).reshape(N, N, N)
    heat, cold = np.exp(2 * _smooth(rng, (N, N, N), 2.0)), rho < 1
    made = {"a_gasTemp": 1e5 * rho * heat, "a_velDisp": np.where(cold, 0, 900 * rho * heat).astype(np.float32)}      # (the first in double precision)
    names = ("gas_temperature", "dispersion", "potential")

    def potential():
        p = subprocess.run([str(LAMINA), "meanfield", "--no-defaults", "--force", "--extra", "potential", str(ROOT)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-600:]
        return np.fromfile(f"{ROOT}.a_phi", np.float32).reshape(N, N, N)
    try:
        for suffix, g in made.items():
            g.tofile(f"{ROOT}.{suffix}")
            os.utime(f"{ROOT}.{suffix}", (1e9, 1e9))
        disp = io.FieldSet(SNAP, method="ps").load("dispersion")
        assert np.allclose(disp, made["a_velDisp"] / (1 + Z), rtol=1e-6) and disp.dtype == np.float32
        grids = dict(zip(names, (made["a_gasTemp"].astype(np.float32), disp, potential())))
        out = TMP / "prof_fields.h5"
        p = lamina("profiles", "-o", str(out), "--fields", ",".join(names[:2]) + ", gas_density," + names[2])
        assert "no gas_density grid, left out" in p.stderr, p.stderr[-600:]
        c = read_table(out)
        for k, v in base.items():
            if k != "@made_from":
                same(f"{k} (with --fields)", c[k], v) if isinstance(v, np.ndarray) else same(k, [c[k]], [v])
        parts = ("mean", "lo", "hi", "median", "median_lo", "median_hi")
        assert set(c) - set(base) == {f"{k}_{q}" for k in names for q in parts} | {f"profile_{k}{q}" for k in names for q in ("", "_median")} \
            | {f"@{k}_{q}" for k in names for q in ("label", "unit", "log", "box")} | {"@fields"}, set(c) ^ set(base)
        assert c["@fields"] == ",".join(names) and [c[f"@{k}_log"] for k in names] == [1, 1, 0], c["@fields"]
        assert c["@dispersion_unit"] == "(km/s)²" and c["@gas_temperature_unit"] == "K", c["@dispersion_unit"]
        edges, r = c["edges"], c["r_mpc"]
        for k, g in grids.items():
            mean, median = shells_of(g, c)
            same(f"{k}: shell means", c[f"profile_{k}"], mean)
            same(f"{k}: shell medians", c[f"profile_{k}_median"], median)
            assert abs(c[f"@{k}_box"] - g.mean(dtype=np.float64)) < 1e-9 * g.std(), f"{k}: the box's mean"
            st = profiles.stack({"bins": c["bins"], "r_mpc": r, "density": mean}, edges_mpc=edges, n_boot=200)["density"]
            for q in ("mean", "lo", "hi"):
                same(f"{k} {q}", c[f"{k}_{q}"], st[q])
            draw = np.random.default_rng(0)
            for i in range(len(edges) - 1):
                v = median[(r >= edges[i]) & (r < edges[i + 1])]
                if len(v) < 5:
                    assert np.isnan(c[f"{k}_median"][i]).all()
                    continue
                again = np.median(v[draw.integers(0, len(v), size=(200, len(v)))], axis=1)
                same(f"{k} median, bin {i}", c[f"{k}_median"][i], np.median(v, axis=0))
                same(f"{k} median band, bin {i}", [c[f"{k}_median_lo"][i], c[f"{k}_median_hi"][i]], np.percentile(again, [16, 84], axis=0))
        full = np.argmax(c["count"])
        zero = c["dispersion_median"][full] == 0                                  # (most voids have one stream there, not all)
        assert (c["dispersion_mean"][full][zero] > 0).any() and not zero.all(), c["dispersion_median"][full]
        # on averages of 2^3 cells, where the grids do not fit in memory (kVoidPlanSpare: 4e9 bytes stay free)
        lamina("profiles", "-o", str(TMP / "prof_blocks.h5"), "--fields", "dispersion", "--coarsen", "1", "--memory-gb", repr(4.01e9 / 2 ** 30))
        b = read_table(TMP / "prof_blocks.h5")
        assert b["@profile_coarsen"] == 2, b["@profile_coarsen"]
        same("the same voids", b["index"], c["index"])
        mean, median = shells_of(disp.reshape(N // 2, 2, N // 2, 2, N // 2, 2).mean(axis=(1, 3, 5), dtype=np.float64), b)
        assert np.allclose(b["profile_dispersion"], mean, rtol=1e-5, atol=1e-6) and np.allclose(b["profile_dispersion_median"], median, rtol=1e-5, atol=1e-6)
        # restacked, and taken for a request of the same fields alone
        p = subprocess.run([str(LAMINA), "profiles", "--restack", str(out), "-o", str(TMP / "again.h5")], capture_output=True, text=True)
        r2 = read_table(TMP / "again.h5")
        assert p.returncode == 0 and set(r2) == set(c) | {"@restacked_from"}, (p.stderr[-600:], set(r2) ^ set(c))
        for k in c:
            same(f"restack {k}", r2[k], c[k]) if isinstance(c[k], np.ndarray) else same(k, [r2[k]], [c[k]])
        for f in SNAP.glob("ps_output.a_*"):
            os.utime(f, (1e9, 1e9))
        p = lamina("profiles", "-o", str(out), "--fields", ",".join(names))
        assert "the potential grid is not of these grids" in p.stderr and "@potential_unit" not in read_table(out), p.stderr[-600:]     # of other times
        potential()
        time.sleep(3)                          # (--reuse takes nothing of a grid changed under two seconds ago)
        ask = lambda fields: "its profiles are taken" in lamina("profiles", "-o", str(TMP / "again.h5"), "--reuse", str(out), *fields).stderr      # noqa: E731
        lamina("profiles", "-o", str(out), "--fields", ",".join(names))
        c = read_table(out)
        assert ask(["--fields", ",".join(names)]), "the same grids are measured again"
        r2 = read_table(TMP / "again.h5")
        for k in c:
            same(f"reuse {k}", r2[k], c[k]) if isinstance(c[k], np.ndarray) else same(k, [r2[k]], [c[k]])
        assert not ask([]) and not ask(["--fields", names[0]]), "a table with other fields is taken"
        os.utime(f"{ROOT}.a_gasTemp", (1.1e9, 1.1e9))
        assert not ask(["--fields", ",".join(names)]), "a table of an older temperature grid is taken"
    finally:
        for suffix in (*made, "a_phi"):
            Path(f"{ROOT}.{suffix}").unlink(missing_ok=True)


def t_header_cosmology():
    """The snapshot header's cosmology (Omega0, OmegaLambda, HubbleParam) reaches linear theory: v_r_linear and the
    environment's v / (a H R_v) scale by a H(z) f(z) of the header's numbers; the measured profiles do not move. A
    header without them (the fixtures above) keeps Planck 2015, the Python's numbers."""
    import shutil
    import h5py
    from dtfelib import spectra
    snap2 = TMP / "SIM2" / "snapdir_050"
    snap2.mkdir(parents=True, exist_ok=True)
    for f in SNAP.glob("ps_output.a_*"):
        shutil.copy(f, snap2 / f.name)
    shutil.copy(SNAP / "combined_050.hdf5", snap2 / "combined_050.hdf5")
    with h5py.File(snap2 / "combined_050.hdf5", "a") as f:
        f["Header"].attrs["Omega0"], f["Header"].attrs["OmegaLambda"], f["Header"].attrs["HubbleParam"] = 0.25, 0.75, 0.72
    root2 = snap2 / "ps_output"
    base = read_table(TMP / "prof.h5") if (TMP / "prof.h5").is_file() else None
    if base is None:
        t_profiles()
        base = read_table(TMP / "prof.h5")
    assert base["@cosmology"] == "header+planck2015" and base["@omega_m"] == 0.3089 and base["@hubble_h"] == 0.6774
    out = TMP / "prof_cos.h5"
    full = [str(LAMINA), "profiles", str(root2), "--smooth-cells", str(SIGMA), "--footprint", str(FOOTPRINT),
            "--python", "-o", str(out)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-600:]
    c = read_table(out)
    assert c["@cosmology"] == "header" and (c["@omega_m"], c["@omega_lambda"], c["@hubble_h"]) == (0.25, 0.75, 0.72)
    same("density profiles", c["profile_density"], base["profile_density"])
    new, old = spectra.get_cosmology_params(Z, 72.0, 0.25, 0.75), spectra.get_cosmology_params(Z)
    ratio = (new["f_growth"] * new["H_z"]) / (old["f_growth"] * old["H_z"])
    close("v_r_linear in the header's cosmology", c["v_r_linear"], base["v_r_linear"] * ratio)
    env = TMP / "env_cos.h5"
    p = subprocess.run([str(LAMINA), "environment", str(root2), "--smooth-cells", str(SIGMA), "--footprint",
                        str(FOOTPRINT), "--python", "-o", str(env), "--criterion", "velocity"],
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-600:]
    e, e0 = read_table(env), read_table(TMP / "env_velocity.h5")
    assert e["@cosmology"] == "header" and e0["@cosmology"] == "header+planck2015"
    same("v_shell_kms", e["v_shell_kms"], e0["v_shell_kms"])
    close("v_shell_norm in the header's cosmology", e["v_shell_norm"], e0["v_shell_norm"] * (old["H_z"] / new["H_z"]))
    print(f"    H(z) {new['H_z']:.3f} vs {old['H_z']:.3f} km/s/Mpc, f(z) {new['f_growth']:.4f} vs {old['f_growth']:.4f}")


def t_refusals():
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    p = subprocess.run([str(LAMINA), "profiles", str(ROOT)], capture_output=True, text=True)
    assert p.returncode == 2 and "-o" in p.stderr, p.stderr
    p = subprocess.run([str(LAMINA), "profiles", str(ROOT), "--restack", str(TMP / "prof.h5"), "-o",
                        str(TMP / "x.h5")], capture_output=True, text=True)
    assert p.returncode == 2, p.stderr
    for field in ("density", "divergence", "velocity", "fold_class", "gas"):       # measured anyway, in km/s, a vector, a class, unknown
        p = subprocess.run([str(LAMINA), "profiles", str(ROOT), "-o", str(TMP / "x.h5"), "--fields", f"scalar,{field}"], capture_output=True, text=True)
        assert p.returncode == 2 and f"'{field}'" in p.stderr and "gas_temperature" in p.stderr, (field, p.stderr)
    sets = json.loads((REPO / "src/analysis/figure_sets.json").read_text("utf-8"))["sets"]          # the app's list: all of it is taken
    offered = next(o["choices"] for s in sets if s["key"] == "voidprof" for o in s["opts"] if o["key"] == "fields")
    p = subprocess.run([str(LAMINA), "profiles", str(TMP / "nowhere"), "-o", str(TMP / "x.h5"), "--fields", ",".join(offered[3:])], capture_output=True, text=True)
    assert offered[:3] == ["density", "v_r", "single"] and p.returncode == 1 and "no density grid" in p.stderr, p.stderr
    p = subprocess.run([str(LAMINA), "profiles", "--restack", str(TMP / "prof.h5"), "-o", str(TMP / "x.h5"), "--fields", "scalar"], capture_output=True, text=True)
    assert p.returncode == 2 and "--restack" in p.stderr, p.stderr
    p = subprocess.run([str(LAMINA), "environment", str(ROOT), "-o", str(TMP / "x.h5"), "--criterion", "mass"],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "criterion" in p.stderr, p.stderr


for name, fn in (("profiles, stacks and bands identical to dtfelib.profiles", t_profiles),
                 ("HSW fits to scipy's tolerance, linear-theory v_r", t_fits_and_linear),
                 ("--overlay as the evolution script's own stack; --restack reproduces the table", t_overlay_and_restack),
                 ("--fields: shell means and medians as dtfelib's at z = 0.5, the stacks, zeros; the rest bit for bit; --restack, --reuse", t_fields),
                 ("--radius r_eff, --edges, --n-boot; the catalogue reused", t_r_eff_and_options),
                 ("environment: every criterion, flags and summary as classify + plot_void_environment", t_environment),
                 ("environment --centres measures given voids", t_centres),
                 ("plot_void_environment.py over lamina, end to end", t_environment_script),
                 ("the snapshot header's cosmology reaches linear theory (profiles, environment)", t_header_cosmology),
                 ("bad arguments exit 2", t_refusals)):
    check(name, fn)
raise SystemExit(summary())
