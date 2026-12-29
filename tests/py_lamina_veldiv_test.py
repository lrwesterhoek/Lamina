#!/usr/bin/env python3
"""'lamina veldiv' (the velocity divergence against the density contrast) against the Python plot_velDiv_den
computed it with (tests/_veldiv_ref.py, on dtfelib's FieldSet), on synthetic snapshot folders (z = 0.5):
  * a standard-DTFE output (its stored divergence): the slopes over every cell and over the linear regime, the
    residual spread, the theory's slope and the cell counts exactly; the Pearson coefficient to float32 rounding;
    the scatter sample (numpy's default_rng(seed).choice: its partial-shuffle and Floyd branches) and the middle
    planes of the contrast, the divergence and the residual exactly;
  * a PS-DTFE output without the face gradient: the mean field computed from the velocity grid (to the FFT's
    rounding), the grid 'lamina meanfield' wrote, '--ps-gradient stored'; a face-gradient run reads its own grid;
  * --smooth smooths both fields as scipy does;
  * plot_velDiv_den draws the table: its planes, the fit, the summary and the evolution table.
Usage:  python3 tests/py_lamina_veldiv_test.py      (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_veldiv_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
N, BOX, Z = 48, 48.0, 0.5
LINEAR = (-0.5, 1.0)


def field(rng, amp, ncomp=1):
    from scipy.ndimage import gaussian_filter
    out = []
    for _ in range(ncomp):
        f = gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
        out.append(amp * f / f.std())
    a = np.stack(out, axis=-1)
    return (a[..., 0] if ncomp == 1 else a).astype(np.float32)


def make_output(snapdir, prefix, seed, face=False):
    import h5py
    rng = np.random.default_rng(seed)
    snapdir.mkdir(parents=True, exist_ok=True)
    delta = field(rng, 0.6)
    (1.0 + np.clip(delta, -0.9, None)).astype(np.float32).tofile(snapdir / f"{prefix}.a_den")
    field(rng, 200.0, 3).tofile(snapdir / f"{prefix}.a_vel")
    (-60.0 * delta + field(rng, 20.0)).astype(np.float32).tofile(snapdir / f"{prefix}.a_velDiv")
    if face:
        field(rng, 30.0).tofile(snapdir / f"{prefix}.a_velDivStreams")
    with h5py.File(snapdir / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = Z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / N ** 3 * 10.0, 0, 0, 0, 0])


DT = TMP / "SIM" / "snapdir_050"
PS = TMP / "PS" / "snapdir_050"
FACE = TMP / "FACE" / "snapdir_050"
make_output(DT, "output", 1)
make_output(PS, "ps_output", 2)
make_output(FACE, "ps_output", 3, face=True)


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


def quiet(*_):
    pass


def table(snapdir, *extra, name="t.h5", seed=42, sample=100000):
    from dtfelib import lamina
    out = TMP / name
    lamina.run("veldiv", snapdir, "-o", out, "--redshift", repr(Z), "--seed", str(seed), "--sample", str(sample),
               *extra, say=quiet)
    return lamina.read_table(out)


def reference(snapdir, method, mean_field=True, sigma=0.0, seed=42, sample=100000):
    import _veldiv_ref as R
    from scipy.stats import pearsonr
    from dtfelib import FieldSet, spectra
    fs = FieldSet(snapdir, method=method)
    density = fs.density(units="mean")
    div = fs.load("divergence", mean_field=mean_field)
    delta, div = R.process_fields(density, div, sigma)
    full, _, _ = R.compute_regression(delta, div, 1e-3)
    slope, dreg, vreg = R.compute_regression(delta, div, 1e-3, delta_range=LINEAR)
    R.RNG = np.random.default_rng(seed)
    ds, vs = R.sample_scatter_data(dreg, vreg, sample, delta_range=LINEAR)
    cp = spectra.get_cosmology_params(Z, 67.74, 0.3089, 0.6911)
    return {"full": full, "slope": slope, "n_full": int(np.sum(np.abs(delta) > np.float32(1e-3))),
            "n_lin": len(dreg), "pearson": float(pearsonr(dreg, vreg)[0]),
            "rms": float(np.std(vreg - slope * dreg)), "ds": ds, "vs": vs, "delta": delta, "div": div,
            "residual": div - slope * delta, "theory": cp["slope_theory"], "mean": np.mean(density)}


def same(t, ref, exact_div=True):
    assert t["@slope_full"] == float(ref["full"]), (t["@slope_full"], ref["full"])
    assert t["@slope"] == float(ref["slope"]), (t["@slope"], ref["slope"])
    assert t["@n_linear"] == ref["n_lin"] and t["@n_full"] == ref["n_full"], (t["@n_linear"], ref["n_lin"])
    assert abs(t["@pearson_r"] - ref["pearson"]) < 2e-6, (t["@pearson_r"], ref["pearson"])
    assert t["@residual_rms"] == ref["rms"], (t["@residual_rms"], ref["rms"])
    assert abs(t["@slope_theory"] / ref["theory"] - 1) < 1e-13, (t["@slope_theory"], ref["theory"])
    assert t["@density_mean"] == float(ref["mean"])
    assert np.array_equal(t["sample_delta"], ref["ds"].astype(float)), "the scatter sample's contrasts"
    assert np.array_equal(t["sample_divergence"], ref["vs"].astype(float)), "the scatter sample's divergences"
    from dtfelib import gridtools as dtfe
    for ax in (0, 1, 2):
        assert np.array_equal(t[f"delta_slice{ax}"], dtfe.extract_2d_slice(ref["delta"], ax)), f"delta plane {ax}"
        assert np.array_equal(t[f"divergence_slice{ax}"], dtfe.extract_2d_slice(ref["div"], ax)), f"div plane {ax}"
        assert np.array_equal(t[f"residual_slice{ax}"], dtfe.extract_2d_slice(ref["residual"], ax)), f"res {ax}"


def t_dtfe_as_python():
    need_lamina()
    t = table(DT, "--estimator", "dtfe", sample=20000)
    ref = reference(DT, "dtfe", sample=20000)
    assert ref["n_lin"] > 20000 > ref["n_lin"] // 50 and ref["n_lin"] > 10000, "not numpy's partial-shuffle branch"
    same(t, ref)
    assert t["@method"] == "dtfe" and t["@divergence_source"] == ""
    assert t["@slope"] < 0 and t["@pearson_r"] < -0.5, "a divergence built against the contrast"


def t_floyd_sample():
    need_lamina()
    t = table(DT, "--estimator", "dtfe", name="f.h5", seed=9, sample=700)
    ref = reference(DT, "dtfe", seed=9, sample=700)
    assert len(ref["ds"]) == 700 and np.array_equal(t["sample_delta"], ref["ds"].astype(float))
    assert np.array_equal(t["sample_divergence"], ref["vs"].astype(float))


def t_ps_mean_field():
    """A PS run without the face gradient: the mean field from the velocity grid (in memory), then the grid
    'lamina meanfield' wrote; '--ps-gradient stored' reads the stored stream average."""
    need_lamina()
    t = table(PS, "--estimator", "ps", name="ps.h5")
    assert t["@face_gradient"] == 0 and "FFT divergence" in t["@divergence_source"]
    ref = reference(PS, "ps")
    for ax in (0, 1, 2):
        err = np.max(np.abs(t[f"divergence_slice{ax}"] - np.asarray(ref["div"], float)[tuple(
            slice(None) if a != ax else N // 2 for a in range(3))]))
        assert err < 1e-3, f"the mean-field divergence differs by {err:.1e} km/s/Mpc"
    assert abs(t["@slope"] / float(ref["slope"]) - 1) < 1e-5 and t["@n_linear"] == ref["n_lin"]
    import subprocess
    subprocess.run([str(LAMINA), "meanfield", str(PS / "ps_output")], check=True, capture_output=True)
    assert (PS / "ps_output.a_velDivMean").is_file(), "lamina meanfield wrote no divergence"
    t2 = table(PS, "--estimator", "ps", name="ps2.h5")
    same(t2, reference(PS, "ps"))                       # both read the written grid now: exactly
    t3 = table(PS, "--estimator", "ps", "--ps-gradient", "stored", name="ps3.h5")
    assert "stored stream average" in t3["@divergence_source"]
    same(t3, reference(PS, "ps", mean_field=False))


def t_face_gradient():
    need_lamina()
    t = table(FACE, "--estimator", "ps", name="face.h5")
    assert t["@face_gradient"] == 1 and "face-gradient run" in t["@divergence_source"]
    same(t, reference(FACE, "ps"))


def t_smooth():
    need_lamina()
    t = table(DT, "--estimator", "dtfe", "--smooth", "1.5", name="s.h5")
    same(t, reference(DT, "dtfe", sigma=1.5))


def t_header_cosmology():
    """The linear theory takes the snapshot header's cosmology (Omega0, OmegaLambda, HubbleParam; Planck 2015 for
    what it lacks); the options override it. The measured numbers do not move."""
    need_lamina()
    import h5py
    from dtfelib.spectra import get_cosmology_params
    d = TMP / "COS" / "snapdir_050"
    make_output(d, "output", 1)
    with h5py.File(d / "combined_050.hdf5", "a") as f:
        f["Header"].attrs["Omega0"], f["Header"].attrs["OmegaLambda"] = 0.25, 0.75
        f["Header"].attrs["HubbleParam"] = 0.72
    t = table(d, "--estimator", "dtfe", name="cos.h5", sample=1000)
    cp = get_cosmology_params(Z, 72.0, 0.25, 0.75)
    assert t["@cosmology"] == "header" and (t["@omega_m"], t["@omega_lambda"], t["@hubble_h"]) == (0.25, 0.75, 0.72)
    assert abs(t["@slope_theory"] / cp["slope_theory"] - 1) < 1e-13 and t["@H_z"] == cp["H_z"], (t["@slope_theory"], cp)
    base = table(DT, "--estimator", "dtfe", name="cos_base.h5", sample=1000)
    assert base["@cosmology"] == "header+planck2015" and abs(
        base["@slope_theory"] / get_cosmology_params(Z)["slope_theory"] - 1) < 1e-13, base["@cosmology"]
    for k in ("@slope", "@slope_full", "@pearson_r", "@residual_rms"):
        assert t[k] == base[k], k
    t = table(d, "--estimator", "dtfe", "--h0", "67.74", "--omega-m", "0.3089", "--omega-lambda", "0.6911",
              name="cos_opt.h5", sample=1000)
    assert t["@cosmology"] == "options" and t["@slope_theory"] == base["@slope_theory"], t["@cosmology"]
    t = table(d, "--estimator", "dtfe", "--h0", "70", name="cos_h0.h5", sample=1000)
    assert t["@cosmology"] == "options+header" and t["@H_z"] == get_cosmology_params(Z, 70.0, 0.25, 0.75)["H_z"]


def t_script():
    """plot_velDiv_den draws the table: the planes, the fit, the summary file and the evolution table."""
    need_lamina()
    import importlib
    import sys
    from dtfelib import config
    os.environ["LAMINA_DATA_ROOT"] = str(TMP)
    out = TMP / "figs"
    config.figures_path = lambda name, *_: str(out / name)
    config.SNAPSHOT_TO_REDSHIFT = {"050": Z, "099": 0.0}
    sys.modules.pop("plot_velDiv_den", None)
    m = importlib.import_module("plot_velDiv_den")
    m.OUTPUT_DIR = str(out / "veldiv")
    sys.argv = ["plot_velDiv_den", "--sim", "SIM", "--estimator", "dtfe"]
    m.main()
    snap = Path(m.OUTPUT_DIR) / f"snapshot_050_z{Z:.2f}"
    text = (snap / f"analysis_summary_z{Z:.2f}.txt").read_text()
    t = table(DT, "--estimator", "dtfe", name="script.h5")
    assert f"Linear regime slope = {t['@slope']:.2f} km/s/Mpc" in text, text
    assert f"Linear-regime Pearson r = {t['@pearson_r']:.4f}" in text, text
    assert f"Delta range: [{np.min(t['delta_slice0']):.3f}, {np.max(t['delta_slice0']):.3f}]" in text, text
    pngs = sorted(p.relative_to(snap).as_posix() for p in snap.rglob("*.png"))
    assert len(pngs) >= 10, pngs


for name, fn in list(globals().items()):
    if name.startswith("t_") and callable(fn):
        check(name, fn)
raise SystemExit(summary())
