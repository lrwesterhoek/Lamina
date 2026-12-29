#!/usr/bin/env python3
"""'lamina shear' (the velocity shear's magnitude and triaxiality on the three middle slices) against numpy and scipy on the
whole grids, on synthetic snapshot folders:
  * a standard-DTFE output's 9-component gradient (float32, z = 0.5: the u-units factor) and a 5-component shear
    (float64): the magnitude equal to the last bit (the periodic Gaussian on the slabs the slices
    need, scipy's passes; the nine squares summed in numpy's order), the triaxiality to the eigenvalues' rounding
    (LAPACK's float32 ones there, double here);
  * a PS-DTFE output: the mean flow's shear derived from the velocity grid (to the transforms' rounding), the grids
    'lamina meanfield' wrote (to the last bit), '--ps-gradient stored', a face-gradient run's own grid;
  * a sigma whose kernel is wider than the box (the wrap repeats), sigma 0 (no smoothing), the maps' sigma equal to
    the statistics';
  * the statistics over the whole cube (every cell smoothed over the periodic cube, numpy's mean, std, 99.5th
    percentile and max of |S|, mean and std of T) against numpy and scipy on the same components; the default sigma
    (the void catalogue's, 10 cells of a 512^3 grid of the box, in Mpc), --sigma-stats-mpc, --stats slices;
  * errors; plot_shear_triaxial draws the table (figures and the summary's numbers).
Usage:  python3 tests/py_lamina_shear_test.py      (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_shear_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
os.environ["LAMINA_FIGURES_ROOT"] = str(TMP / "figures")
BOX = 40.0


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


def smooth_random(rng, n, ncomp, amp, dtype, sigma=1.5):
    from scipy.ndimage import gaussian_filter
    out = [amp * gaussian_filter(rng.standard_normal((n, n, n)), sigma, mode="wrap") for _ in range(ncomp)]
    a = np.stack(out, axis=-1)
    return (a / a.std() * amp).astype(dtype)


def make(snapdir, n, z, grids, prefix):
    import h5py
    snapdir.mkdir(parents=True, exist_ok=True)
    for suffix, a in grids.items():
        np.ascontiguousarray(a).tofile(snapdir / f"{prefix}.{suffix}")
    with h5py.File(snapdir / f"combined_{snapdir.name[-3:]}.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, n ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / n ** 3 * 10.0, 0, 0, 0, 0])


def lamina_table(snapdir, *extra, name="t.h5"):
    from dtfelib import lamina
    out = TMP / name
    lamina.run("shear", snapdir, "-o", out, *extra, say=None)
    return lamina.read_table(out)


def tensors(field, index, axis):
    """(n, n, 3, 3): the traceless symmetric tensor on a plane of a grid of 9 gradient components, or of xx, xy, xz, yy, yz."""
    c = field.take(index, axis=axis)
    if c.shape[-1] == 9:
        g = c.reshape(c.shape[:2] + (3, 3))
        s = 0.5 * (g + np.swapaxes(g, -2, -1))
        s[..., range(3), range(3)] -= (np.trace(s, axis1=-2, axis2=-1) / 3)[..., None]
        return s
    xx, xy, xz, yy, yz = np.moveaxis(c, -1, 0)
    return np.stack([xx, xy, xz, xy, yy, yz, xz, yz, -(xx + yy)], axis=-1).reshape(xx.shape + (3, 3))


def triaxiality(s):
    """(l1 - l2) / (l1 - l3) of the eigenvalues from the largest on, 0 where they are one."""
    l3, l2, l1 = np.moveaxis(np.linalg.eigvalsh(s), -1, 0)
    return np.divide(l1 - l2, l1 - l3, out=np.zeros_like(l1), where=l1 - l3 > 1e-12)


def reference(snapdir, method, sigma_stats, sigma_maps, mean_field=True):
    """The magnitude and triaxiality on the middle planes of the grid smoothed per component."""
    from scipy.ndimage import gaussian_filter
    from dtfelib import FieldSet
    fs = FieldSet(snapdir, method=method)
    if method == "ps" and mean_field:
        source, field = "5-component shear, mean field (FFT of the PS velocity grid)", fs.load("shear", mean_field=True)
    elif fs.has("gradient"):
        source, field = "9-component gradient", fs.load("gradient")
    else:
        source, field = "5-component shear", fs.load("shear")
    out = {"source": source}
    for name, sigma in (("stats_planes", sigma_stats), ("map_planes", sigma_maps)):
        smooth = field if not sigma else np.stack([gaussian_filter(f, sigma, mode="wrap") for f in np.moveaxis(field, -1, 0)], axis=-1)
        planes = [tensors(smooth, len(field) // 2, axis) for axis in (0, 1, 2)]
        out[name] = [{"magnitude": np.sqrt(np.sum(s ** 2, axis=(-2, -1))), "triaxiality": triaxiality(s)} for s in planes]
    return out


def compare(t, ref, label, exact=True, rtol=0.0, tri_tol=1e-5, tri_frac=0.999):
    assert t["@source"] == ref["source"], (t["@source"], ref["source"])
    kinds = [("stats", "stats_planes")] + ([] if t["@maps_are_stats"] else [("maps", "map_planes")])
    worst = 0.0
    for kind, key in kinds:
        for d in (0, 1, 2):
            m, rm = t[f"{kind}_{d}_magnitude"], ref[key][d]["magnitude"]
            assert m.dtype == rm.dtype and m.shape == rm.shape, (label, m.dtype, rm.dtype, m.shape, rm.shape)
            if exact:
                assert np.array_equal(m, rm), (label, kind, d, float(np.max(np.abs(m / rm - 1))))
            else:
                assert np.allclose(m, rm, rtol=rtol, atol=0), (label, kind, d, float(np.max(np.abs(m / rm - 1))))
            tr, rtr = t[f"{kind}_{d}_triaxiality"], ref[key][d]["triaxiality"]
            dt = np.abs(tr - rtr)
            close = np.mean(dt < tri_tol)
            assert close >= tri_frac, (label, kind, d, close, float(dt.max()))
            assert np.all((tr >= 0) & (tr <= 1)), (label, "T outside [0, 1]")
            worst = max(worst, float(np.quantile(dt, 0.999)))
    return worst


def t_dtfe_gradient():
    need_lamina()
    n = 32
    rng = np.random.default_rng(1)
    d = TMP / "dtfe" / "snapdir_050"
    make(d, n, 0.5, {"a_den": np.ones((n, n, n), np.float32), "a_velGrad": smooth_random(rng, n, 9, 60.0, np.float32)},
         "output")
    t = lamina_table(d, "--estimator", "dtfe", "--sigma-stats", "3.0", "--sigma-maps", "1.0", name="g.h5")
    w = compare(t, reference(d, "dtfe", 3.0, 1.0), "9-component gradient, float32")
    assert t["@grid_bytes"] == 4 and t["@maps_are_stats"] == 0
    print(f"    triaxiality: 99.9% of the cells within {w:.1e} of numpy's")


def t_shear_float64():
    need_lamina()
    n = 24
    rng = np.random.default_rng(2)
    d = TMP / "dtfe64" / "snapdir_067"
    make(d, n, 0.2, {"a_den": np.ones((n, n, n), np.float64), "a_velShear": smooth_random(rng, n, 5, 40.0, np.float64)},
         "output")
    t = lamina_table(d, "--estimator", "dtfe", "--sigma-stats", "2.5", "--sigma-maps", "2.5", name="s64.h5")
    assert t["@maps_are_stats"] == 1 and "maps_0_magnitude" not in t, sorted(t)
    compare(t, reference(d, "dtfe", 2.5, 2.5), "5-component shear, float64", tri_tol=1e-9)


def t_wide_and_zero():
    need_lamina()
    n = 12
    rng = np.random.default_rng(3)
    d = TMP / "small" / "snapdir_099"
    make(d, n, 0.0, {"a_den": np.ones((n, n, n), np.float32), "a_velGrad": smooth_random(rng, n, 9, 30.0, np.float32, 1.0)},
         "output")
    t = lamina_table(d, "--estimator", "dtfe", "--sigma-stats", "5.0", "--sigma-maps", "0", name="w.h5")   # r = 20 > n
    compare(t, reference(d, "dtfe", 5.0, 0.0), "a kernel wider than the box; no smoothing for the maps")


def t_ps_mean_field():
    need_lamina()
    n = 32
    rng = np.random.default_rng(4)
    d = TMP / "ps" / "snapdir_050"
    vel = smooth_random(rng, n, 3, 300.0, np.float32, 2.0)
    make(d, n, 0.5, {"a_den": np.ones((n, n, n), np.float32), "a_vel": vel,
                     "a_velGrad": smooth_random(rng, n, 9, 50.0, np.float32)}, "ps_output")
    t = lamina_table(d, "--estimator", "ps", "--sigma-stats", "3.0", "--sigma-maps", "1.0", name="mf.h5")
    w = compare(t, reference(d, "ps", 3.0, 1.0), "the mean flow's shear", exact=False, rtol=2e-5, tri_frac=0.99,
                tri_tol=1e-4)
    print(f"    derived: triaxiality 99.9% within {w:.1e}")
    t = lamina_table(d, "--estimator", "ps", "--ps-gradient", "stored", "--sigma-stats", "3.0", name="st.h5")
    compare(t, reference(d, "ps", 3.0, 1.0, mean_field=False), "--ps-gradient stored")
    # the grids 'lamina meanfield' wrote: read, to the last bit as FieldSet reads them
    p = subprocess.run([str(LAMINA), "meanfield", str(d / "ps_output")], capture_output=True, text=True)
    assert p.returncode == 0 and (d / "ps_output.a_velShearMean").is_file(), p.stderr
    t = lamina_table(d, "--estimator", "ps", "--sigma-stats", "3.0", name="written.h5")
    compare(t, reference(d, "ps", 3.0, 1.0), "the written mean-field grids")
    # a face-gradient run: its own shear grid is the mean flow's
    f = TMP / "face" / "snapdir_050"
    make(f, n, 0.5, {"a_den": np.ones((n, n, n), np.float32), "a_velShear": smooth_random(rng, n, 5, 40.0, np.float32),
                     "a_velDivStreams": np.zeros((n, n, n), np.float32)}, "ps_output")
    t = lamina_table(f, "--estimator", "ps", "--sigma-stats", "2.0", name="face.h5")
    compare(t, reference(f, "ps", 2.0, 1.0), "a face-gradient run")


def cube_reference(snapdir, method, sigma, mean_field=True):
    """numpy/scipy over the whole cube: the five traceless components (9-component gradient: sym(G) - tr/3 per cell
    first, as lamina takes it), each smoothed with scipy's periodic gaussian_filter, |S|, T from numpy's eigvalsh in double; the
    statistics."""
    from scipy.ndimage import gaussian_filter
    from dtfelib import FieldSet
    fs = FieldSet(snapdir, method=method)
    if mean_field and method == "ps":
        f = fs.load("shear", mean_field=True)
        comps = [f[..., c] for c in range(5)]
    elif fs.has("gradient"):
        G = fs.load("gradient")
        tr = ((G[..., 0] + G[..., 4]) + G[..., 8]) / G.dtype.type(3.0)
        h = G.dtype.type(0.5)
        comps = [G[..., 0] - tr, h * (G[..., 1] + G[..., 3]), h * (G[..., 2] + G[..., 6]), G[..., 4] - tr,
                 h * (G[..., 5] + G[..., 7])]
    else:
        f = fs.load("shear")
        comps = [f[..., c] for c in range(5)]
    if sigma > 0:
        comps = [gaussian_filter(np.ascontiguousarray(c), sigma, mode="wrap") for c in comps]
    xx, xy, xz, yy, yz = comps
    S = np.stack([xx, xy, xz, xy, yy, yz, xz, yz, -(xx + yy)], axis=-1).reshape(xx.shape + (3, 3))
    mag = np.sqrt(np.sum(S ** 2, axis=(-2, -1)))
    T = triaxiality(S.astype(np.float64).reshape(-1, 3, 3))
    m = mag.astype(np.float64).ravel()
    return {"mean_magnitude": np.mean(m), "std_magnitude": np.std(m), "p995_magnitude": np.percentile(m, 99.5),
            "max_magnitude": np.max(m), "mean_triaxiality": np.mean(T), "std_triaxiality": np.std(T), "mag": mag}


def compare_cube(t, ref, label, rtol_t=1e-9):
    assert t["@stats_over"] == "cube" and t["@cube_cells"] == ref["mag"].size, label
    for k in ("mean_magnitude", "std_magnitude"):
        assert abs(t[f"@cube_{k}"] / ref[k] - 1) < 1e-12, (label, k, t[f"@cube_{k}"], ref[k])
    for k in ("p995_magnitude", "max_magnitude"):
        assert t[f"@cube_{k}"] == ref[k], (label, k, t[f"@cube_{k}"], ref[k])
    for k in ("mean_triaxiality", "std_triaxiality"):
        assert abs(t[f"@cube_{k}"] / ref[k] - 1) < rtol_t, (label, k, t[f"@cube_{k}"], ref[k])


def t_cube():
    need_lamina()
    # the 9-component gradient (float32) and the 5-component shear (float64) of the tests above, other sigmas
    d = TMP / "dtfe" / "snapdir_050"
    t = lamina_table(d, "--estimator", "dtfe", "--sigma-stats", "2.0", name="cg.h5")
    ref = cube_reference(d, "dtfe", 2.0)
    compare_cube(t, ref, "9-component gradient")
    # its middle planes: the slices' magnitude (the slab smoothing of G there, here of S: the same to rounding)
    assert np.allclose(ref["mag"][16], t["stats_0_magnitude"], rtol=2e-6, atol=0)
    d64 = TMP / "dtfe64" / "snapdir_067"
    t = lamina_table(d64, "--estimator", "dtfe", "--sigma-stats", "1.5", name="c64.h5")
    ref = cube_reference(d64, "dtfe", 1.5)
    compare_cube(t, ref, "5-component shear, float64")
    assert np.array_equal(ref["mag"][12], t["stats_0_magnitude"]), "the cube's middle plane is not the slice's"
    # the mean flow's shear: to the transforms' rounding
    dps = TMP / "ps" / "snapdir_050"
    t = lamina_table(dps, "--estimator", "ps", "--sigma-stats", "3.0", name="cps.h5")
    ref = cube_reference(dps, "ps", 3.0)
    for k in ("mean_magnitude", "std_magnitude", "p995_magnitude", "max_magnitude", "mean_triaxiality"):
        assert abs(t[f"@cube_{k}"] / ref[k] - 1) < 2e-5, (k, t[f"@cube_{k}"], ref[k])
    # the default sigma: the catalogue's length in Mpc, 10 cells of a 512^3 grid of the box
    t = lamina_table(d, "--estimator", "dtfe", name="cdef.h5")
    want_mpc = 10.0 * BOX / 512.0
    assert t["@sigma_stats_mpc"] == want_mpc and t["@sigma_stats"] == round(want_mpc / (BOX / 32), 9), (
        t["@sigma_stats_mpc"], t["@sigma_stats"])
    compare_cube(t, cube_reference(d, "dtfe", t["@sigma_stats"]), "the default sigma")
    t2 = lamina_table(d, "--estimator", "dtfe", "--sigma-stats-mpc", repr(want_mpc), name="cmpc.h5")
    assert t2["@cube_mean_magnitude"] == t["@cube_mean_magnitude"] and t2["@sigma_stats"] == t["@sigma_stats"]
    t3 = lamina_table(d, "--estimator", "dtfe", "--sigma-stats-mpc", "5.0", name="cmpc5.h5")
    assert t3["@sigma_stats"] == 4.0 and t3["@sigma_stats_mpc"] == 5.0, (t3["@sigma_stats"], t3["@sigma_stats_mpc"])
    # --sigma-stats-grid: cells of another grid of the box (plot_shear_triaxial)
    t4 = lamina_table(d, "--estimator", "dtfe", "--sigma-stats", "10", "--sigma-stats-grid", "512", name="cgrid.h5")
    assert t4["@sigma_stats_mpc"] == 10.0 * BOX / 512 and t4["@sigma_stats"] == t["@sigma_stats"], (
        t4["@sigma_stats_mpc"], t4["@sigma_stats"])
    # --stats slices: the slices alone, no cube; the slices' statistics (doubles) against numpy in float64
    t = lamina_table(d, "--estimator", "dtfe", "--sigma-stats", "2.0", "--stats", "slices", name="csl.h5")
    assert t["@stats_over"] == "slices" and "@cube_mean_magnitude" not in t
    mag = np.concatenate([t[f"stats_{k}_magnitude"].ravel() for k in (0, 1, 2)]).astype(np.float64)
    tri = np.concatenate([t[f"stats_{k}_triaxiality"].ravel() for k in (0, 1, 2)]).astype(np.float64)
    want = {"mean_magnitude": np.mean(mag), "std_magnitude": np.std(mag), "p995_magnitude": np.percentile(mag, 99.5),
            "max_magnitude": np.max(mag), "mean_triaxiality": np.mean(tri), "std_triaxiality": np.std(tri)}
    for k, v in want.items():
        assert abs(t[f"@slice_{k}"] - v) <= 1e-12 * max(1.0, abs(v)), (k, t[f"@slice_{k}"], v)
    assert t["@slice_cells"] == mag.size
    print(f"    9-component cube: mean |S| {ref['mean_magnitude']:.3f}; default sigma {want_mpc:.4f} Mpc = "
          f"{want_mpc / (BOX / 32):g} cells of the 32^3 grid")


def t_errors():
    need_lamina()
    n = 8
    d = TMP / "none" / "snapdir_050"
    make(d, n, 0.5, {"a_den": np.ones((n, n, n), np.float32)}, "output")
    p = subprocess.run([str(LAMINA), "shear", str(d), "-o", str(TMP / "e.h5"), "--estimator", "dtfe"],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "no velocity shear/gradient" in p.stderr, (p.returncode, p.stderr)
    (d / "output.a_velGrad").write_bytes(b"\0" * 100)
    p = subprocess.run([str(LAMINA), "shear", str(d), "-o", str(TMP / "e.h5"), "--estimator", "dtfe"],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "lamina shear:" in p.stderr, (p.returncode, p.stderr)
    p = subprocess.run([str(LAMINA), "shear", str(d), "-o", str(TMP / "e.h5"), "--ps-gradient", "both"],
                       capture_output=True, text=True)
    assert p.returncode == 2, (p.returncode, p.stderr)
    for bad in (("--sigma-stats", "2", "--sigma-stats-mpc", "1"), ("--stats", "planes"), ("--sigma-stats-mpc", "0")):
        p = subprocess.run([str(LAMINA), "shear", str(d), "-o", str(TMP / "e.h5"), *bad], capture_output=True, text=True)
        assert p.returncode == 2, (bad, p.returncode, p.stderr)


def t_script():
    need_lamina()
    n = 24
    rng = np.random.default_rng(5)
    data = TMP / "data"
    d = data / "TNG50-4-Dark" / "snapdir_050"
    make(d, n, 0.5, {"a_den": np.ones((n, n, n), np.float32), "a_velGrad": smooth_random(rng, n, 9, 60.0, np.float32)},
         "output")
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_shear_triaxial.py"), "--sim", "TNG50-4-Dark",
                        "--data-root", str(data), "--snap", "50", "--estimator", "dtfe"], capture_output=True, text=True,
                       timeout=300, cwd=REPO, env=dict(os.environ, LAMINA_SIM="TNG300-3-Dark"))     # (--sim counts)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    figs = TMP / "figures"
    pngs = sorted(q.name for q in figs.rglob("*.png"))
    assert len(pngs) == 6 and any(q.startswith("triaxiality_") for q in pngs), pngs
    summ = list(figs.rglob("shear_analysis_summary_z*.txt"))
    assert len(summ) == 1, summ
    text = summ[0].read_text()
    from dtfelib import config
    # the statistics: the whole cube at the void catalogue's smoothing length, 10 cells of a 512^3 grid of the snapshot's box
    sig_mpc = 10.0 * BOX / 512
    t = lamina_table(d, "--estimator", "dtfe", "--sigma-stats-mpc", repr(sig_mpc), "--sigma-maps",
                     repr(float(config.SHEAR_MAPS_SIGMA)), name="script.h5")
    assert f"  Mean: {t['@cube_mean_magnitude']:.3f}\n" in text and f"  Max: {t['@cube_max_magnitude']:.3f}\n" in text
    assert f"  Mean: {t['@cube_mean_triaxiality']:.3f}\n" in text, text
    assert f"whole cube ({n ** 3} cells), smoothing {sig_mpc:.2f} Mpc" in text, text
    mag = np.concatenate([t[f"stats_{k}_magnitude"].ravel() for k in (0, 1, 2)])
    assert f"mean |S| {np.mean(mag):.3f}, max |S| {np.max(mag):.3f}" in text, text
    assert "Data source: 9-component gradient" in text, text
    stats = (TMP / "figures" / "shear" / "shear_stats.txt").read_text() if (TMP / "figures" / "shear").is_dir() else ""
    assert not stats or f"{t['@cube_mean_magnitude']:10.1f}" in stats, stats


check("a standard-DTFE 9-component gradient (float32, z = 0.5): magnitude to the last bit, triaxiality to the "
      "eigenvalues' rounding", t_dtfe_gradient)
check("a 5-component shear in float64, the maps' sigma equal to the statistics'", t_shear_float64)
check("a kernel wider than the box (wrap repeats); sigma 0 for the maps", t_wide_and_zero)
check("PS-DTFE: the mean flow's shear derived, '--ps-gradient stored', the written mean-field grids, a face-gradient "
      "run", t_ps_mean_field)
check("the statistics over the whole cube against numpy/scipy; the default sigma in Mpc; --stats slices", t_cube)
check("no shear grid or a truncated one exits 1, a bad option 2", t_errors)
check("plot_shear_triaxial draws the table: six maps and the summary's numbers", t_script)
raise SystemExit(summary())
