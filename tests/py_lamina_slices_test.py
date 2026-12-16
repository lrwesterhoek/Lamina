#!/usr/bin/env python3
"""'lamina slices' (the three middle slices of the density, velocity, divergence and shear magnitude plot_DTFE draws)
against plot_DTFE's own numbers before it (tests/_dtfe_maps_ref.py: the whole cubes loaded and derived through
dtfelib's FieldSet), on synthetic snapshot folders:
  * standard DTFE, float32 at z = 0.5 (the u-units factor), the density smoothed (the slabs round the slices give
    what the whole-cube gaussian_filter gives there): every plane equal to the last bit;
  * float64 grids with a density in physical units (divided by rho_bar), no smoothing;
  * PS-DTFE: the mean flow's divergence and shear derived from the velocity grid (to the transforms' rounding), the
    grids 'lamina meanfield' wrote and '--ps-gradient stored' (to the last bit), a mass-weighted run's arrow
    weights, a face-gradient run's own grids;
  * --fields, a missing grid, errors; plot_DTFE.py draws the table, its arrows as before.
Usage:  python3 tests/py_lamina_slices_test.py      (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_slices_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
os.environ["LAMINA_FIGURES_ROOT"] = str(TMP / "figures")
BOX = 40.0
H = 0.6774


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


def smooth_random(rng, n, ncomp, amp, dtype, sigma=1.5, offset=0.0):
    from scipy.ndimage import gaussian_filter
    out = [gaussian_filter(rng.standard_normal((n, n, n)), sigma, mode="wrap") for _ in range(ncomp)]
    a = np.stack(out, axis=-1) if ncomp > 1 else out[0]
    return (a / a.std() * amp + offset).astype(dtype)


def make(snapdir, n, z, grids, prefix, runlog=None):
    import h5py
    snapdir.mkdir(parents=True, exist_ok=True)
    for suffix, a in grids.items():
        np.ascontiguousarray(a).tofile(snapdir / f"{prefix}.{suffix}")
    if runlog is not None:
        (snapdir / f"{prefix}.runlog").write_text(runlog)
    with h5py.File(snapdir / f"combined_{snapdir.name[-3:]}.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = z
        h.attrs["HubbleParam"] = H
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, n ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / n ** 3 * 10.0, 0, 0, 0, 0])


def table(snapdir, *extra, name="t.h5"):
    from dtfelib import lamina
    out = TMP / name
    lamina.run("slices", snapdir, "-o", out, *extra, say=None)
    return lamina.read_table(out)


def compare(t, ref, label, approx=(), rtol=0.0):
    """Every reference plane against the table's: equal, or within rtol for the names in 'approx'."""
    names = {"density": "density", "velocity": "velocity", "velocity_weight": "weight", "divergence": "divergence",
             "shear": "shear"}
    got = sorted(k for k in t if not k.startswith("@"))
    want = sorted(f"{names[k]}_{d}" for k in ref for d in (0, 1, 2))
    assert got == want, (label, got, want)
    for k, planes in ref.items():
        for d in (0, 1, 2):
            a, b = t[f"{names[k]}_{d}"], planes[d]
            assert a.dtype == b.dtype and a.shape == b.shape, (label, k, d, a.dtype, b.dtype, a.shape, b.shape)
            if k in approx:
                assert np.allclose(a, b, rtol=rtol, atol=rtol * float(np.abs(b).max())), \
                    (label, k, d, float(np.max(np.abs(a - b)) / float(np.abs(b).max())))
            else:
                assert np.array_equal(a, b), (label, k, d, float(np.max(np.abs(a.astype(float) - b))))


def ref(snapdir, **kw):
    import _dtfe_maps_ref as R
    return R.maps(snapdir, **kw)[0]


def t_dtfe_float32():
    need_lamina()
    n = 32
    rng = np.random.default_rng(1)
    d = TMP / "dtfe" / "snapdir_050"
    make(d, n, 0.5, {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
                     "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0),
                     "a_velDiv": smooth_random(rng, n, 1, 50.0, np.float32),
                     "a_velShear": smooth_random(rng, n, 5, 40.0, np.float32)}, "output")
    for smooth in (2.0, 0.0, 9.0):                     # 9: the kernel wider than the box (the wrap repeats)
        t = table(d, "--estimator", "dtfe", "--smooth", repr(smooth), name=f"d{smooth}.h5")
        compare(t, ref(d, method="dtfe", smooth=smooth), f"standard DTFE, smooth {smooth}")
    assert t["@velocity_weighting"] == "volume" and t["@density_units"] == "mean" and t["@slice_index"] == n // 2
    assert t["@divergence_source"] == "the stored grid", t["@divergence_source"]


def t_float64_physical():
    need_lamina()
    n = 24
    rng = np.random.default_rng(2)
    d = TMP / "dtfe64" / "snapdir_067"
    rho_bar = 10.0                               # N x MassTable / V (MassTable = V / N x 10), 1e10 Msun / Mpc^3
    make(d, n, 0.2, {"a_den": np.exp(smooth_random(rng, n, 1, 0.5, np.float64)) * rho_bar,
                     "a_vel": smooth_random(rng, n, 3, 200.0, np.float64),
                     "a_velShear": smooth_random(rng, n, 5, 30.0, np.float64)}, "output")
    t = table(d, "--estimator", "dtfe", name="p64.h5")
    assert t["@density_units"] == "physical", t["@density_units"]
    compare(t, ref(d, method="dtfe"), "float64, physical density")
    t = table(d, "--estimator", "dtfe", "--smooth", "1.5", name="p64s.h5")
    compare(t, ref(d, method="dtfe", smooth=1.5), "float64, physical density, smoothed")


def t_ps():
    need_lamina()
    n = 32
    rng = np.random.default_rng(3)
    d = TMP / "ps" / "snapdir_050"
    make(d, n, 0.5, {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
                     "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0),
                     "a_velDiv": smooth_random(rng, n, 1, 50.0, np.float32),
                     "a_velShear": smooth_random(rng, n, 5, 40.0, np.float32)}, "ps_output",
         runlog="PS-DTFE run\n  grid : 32\n")            # no volume-weighting line: an older, mass-weighted run
    t = table(d, "--estimator", "ps", "--smooth", "1.0", name="mf.h5")
    assert t["@velocity_weighting"] == "mass", t["@velocity_weighting"]
    compare(t, ref(d, method="ps", smooth=1.0), "the mean flow's derivatives", approx=("divergence", "shear"),
            rtol=2e-5)
    assert "FFT" in t["@divergence_source"], t["@divergence_source"]
    t = table(d, "--estimator", "ps", "--ps-gradient", "stored", name="st.h5")
    compare(t, ref(d, method="ps", mean_field=False), "--ps-gradient stored")
    p = subprocess.run([str(LAMINA), "meanfield", str(d / "ps_output")], capture_output=True, text=True)
    assert p.returncode == 0 and (d / "ps_output.a_velShearMean").is_file(), p.stderr
    t = table(d, "--estimator", "ps", name="written.h5")
    compare(t, ref(d, method="ps"), "the written mean-field grids")
    # a face-gradient run: its own grids are the mean flow's
    f = TMP / "face" / "snapdir_050"
    make(f, n, 0.5, {"a_den": np.ones((n, n, n), np.float32), "a_vel": smooth_random(rng, n, 3, 200.0, np.float32),
                     "a_velDiv": smooth_random(rng, n, 1, 30.0, np.float32),
                     "a_velShear": smooth_random(rng, n, 5, 40.0, np.float32),
                     "a_velDivStreams": np.zeros((n, n, n), np.float32)}, "ps_output",
         runlog="  velocity moments : volume-weighted\n")
    t = table(f, "--estimator", "ps", name="face.h5")
    assert t["@velocity_weighting"] == "volume" and "face" in t["@divergence_source"], dict(t)
    compare(t, ref(f, method="ps"), "a face-gradient run")


def t_subsets_and_errors():
    need_lamina()
    n = 16
    rng = np.random.default_rng(4)
    d = TMP / "sub" / "snapdir_099"
    make(d, n, 0.0, {"a_den": np.ones((n, n, n), np.float32), "a_vel": smooth_random(rng, n, 3, 100.0, np.float32)},
         "output")
    t = table(d, "--estimator", "dtfe", "--fields", "velocity", "divergence", name="sub.h5")
    assert sorted(k for k in t if not k.startswith("@")) == [f"velocity_{k}" for k in (0, 1, 2)], sorted(t)
    assert list(t["@fields"]) == ["velocity"], t["@fields"]
    t = table(d, "--estimator", "dtfe", name="all.h5")           # no divergence or shear grids: none drawn
    assert list(t["@fields"]) == ["density", "velocity"], t["@fields"]
    for args, rc in ((["--fields", "vorticity"], 2), (["--ps-gradient", "both"], 2), (["--smooth", "-1"], 2)):
        p = subprocess.run([str(LAMINA), "slices", str(d), "-o", str(TMP / "e.h5"), *args], capture_output=True,
                           text=True)
        assert p.returncode == rc, (args, p.returncode, p.stderr)
    (d / "output.a_velShear").write_bytes(b"\0" * 100)        # a damaged grid: an error, not a silent skip
    p = subprocess.run([str(LAMINA), "slices", str(d), "-o", str(TMP / "e.h5"), "--estimator", "dtfe"],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "lamina slices:" in p.stderr, (p.returncode, p.stderr)


def t_script():
    need_lamina()
    n = 24
    rng = np.random.default_rng(5)
    data = TMP / "data"
    d = data / "TNG50-4-Dark" / "snapdir_050"
    make(d, n, 0.5, {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
                     "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0),
                     "a_velDiv": smooth_random(rng, n, 1, 50.0, np.float32),
                     "a_velShear": smooth_random(rng, n, 5, 40.0, np.float32)}, "output")
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_DTFE.py"), "--sim", "TNG50-4-Dark",
                        "--data-root", str(data), "--snaps", "50", "--estimator", "dtfe", "--smooth", "1.5"],
                       capture_output=True, text=True, timeout=300, cwd=REPO)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    pngs = sorted(q.name for q in (TMP / "figures").rglob("*.png"))
    assert len(pngs) == 12 and sum(q.startswith("shear_") for q in pngs) == 3, pngs


def t_arrows():
    """plot_DTFE.plot_velocity on the table's slice draws the arrows the old script drew from the whole cube
    (extract_velocity_slice's in-plane components, block means, a mass-weighted run's density weights)."""
    need_lamina()
    import plot_DTFE as P
    from dtfelib import FieldSet
    from dtfelib import figures as style
    from dtfelib.fields import extract_2d_slice, extract_velocity_slice, block_mean_slice
    n = 20                                                      # 20 = 2 x 8 + 4: remainder blocks at the edge
    rng = np.random.default_rng(6)
    d = TMP / "arrows" / "snapdir_033"
    make(d, n, 1.0, {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
                     "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0)}, "ps_output",
         runlog="PS-DTFE run\n  grid : 20\n")                  # mass-weighted: the arrows' weights
    t = table(d, "--estimator", "ps", name="arrows.h5")
    assert "weight_0" in t and t["@velocity_weighting"] == "mass", sorted(t)
    fs = FieldSet(d, method="ps")
    vel, den = fs.load("velocity"), fs.density(units="mean")
    seen, old_save = [], style.save_figure
    style.save_figure = lambda fig, path, **kw: seen.append(fig.axes[0].collections[0])
    try:
        for weighted in (False, True):
            for k in (0, 1, 2):
                seen.clear()
                P.plot_velocity(t[f"velocity_{k}"], k, BOX, P.VELOCITY_QUIVER_STEP, 1.0, TMP / "v.png",
                                t[f"weight_{k}"] if weighted else None)
                q = seen[0]
                _, _, U, V = extract_velocity_slice(vel, k)              # the old plot_velocity's arrows
                W = extract_2d_slice(den, k).T if weighted else None
                Uq, yc, xc = block_mean_slice(U.T, P.VELOCITY_QUIVER_STEP, W)
                Vq, _, _ = block_mean_slice(V.T, P.VELOCITY_QUIVER_STEP, W)
                X, Y = np.meshgrid(xc * BOX / n, yc * BOX / n, indexing="xy")
                for got, want, what in ((q.U, Uq, "U"), (q.V, Vq, "V"), (q.X, X, "X"), (q.Y, Y, "Y")):
                    assert np.array_equal(np.ravel(np.ma.getdata(got)), want.ravel()), (k, weighted, what)
    finally:
        style.save_figure = old_save


for name, fn in (("standard DTFE, float32: density (smoothed or not), velocity, divergence, shear to the last bit", t_dtfe_float32),
                 ("float64 grids, a density in physical units", t_float64_physical),
                 ("PS-DTFE: mean-flow derivatives derived, written, stored; mass-weighted arrows; a face-gradient run", t_ps),
                 ("--fields, missing grids, errors", t_subsets_and_errors),
                 ("plot_DTFE.py draws the table", t_script),
                 ("plot_DTFE's arrows from the table == the old whole-cube arrows (plane components, weights)", t_arrows)):
    check(name, fn)
raise SystemExit(summary())
