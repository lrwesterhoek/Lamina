#!/usr/bin/env python3
"""Tests for the MEAN-FIELD velocity derivatives: dtfelib.fields.mean_field_derivatives, the FieldSet API around it.
Usage:  python3 tests/py_meanfield_test.py        (exit 0 = pass; LAMINA_TEST_TMP = where the binary runs write)"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check as _check, setup, summary

setup("meanfield_figs_", paths=("python",), mpl_agg=False)
# the binary checks run DTFE and PS-DTFE themselves: at the binaries' earlier defaults, as tests/lib.sh pins them for
# the shell suites (performance, the CPU unless '--gpu'); a caller's own value stays
os.environ.setdefault("LAMINA_RUN_MODE", "performance")
os.environ.setdefault("LAMINA_GPU", "0")


def check(name, fn):
    """Skip marks a binary-backed check whose binary is not built: a FAILURE under LAMINA_TEST_REQUIRED=1."""
    _check(name, fn, required=True)


# ---------------------------------------------------------------- the analytic flow
# v_a(x) = sum_m A_ma sin(k_m . x + phi_m): band-limited (|m_i| < N/2), so its spectral gradient is exact.
# Mode 1 is longitudinal (A || k: divergence), mode 2 transverse (A . k = 0: vorticity), mode 3 a mix along a
# diagonal (cross terms of every pair of axes).
MODES = (((1, 0, 0), (3.0, 0.0, 0.0), 0.3),
         ((0, 2, 1), (1.0, 0.5, -1.0), 1.1),
         ((1, -1, 2), (-0.7, 2.0, 1.4), 2.0))


def analytic_flow(n, box, dtype=np.float64, scale=1.0):
    """(velocity (n,n,n,3), gradient (n,n,n,3,3) with g[..., a, b] = dv_a/dx_b), at the cell centres; 'scale'
    multiplies the amplitudes (400: gradients of ~100 km/s/Mpc)."""
    x = (np.arange(n) + 0.5) * box / n
    X = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)
    v = np.zeros((n, n, n, 3))
    g = np.zeros((n, n, n, 3, 3))
    for m, amp, phi in MODES:
        k = 2 * np.pi * np.asarray(m, float) / box
        ph = X @ k + phi
        for a in range(3):
            v[..., a] += scale * amp[a] * np.sin(ph)
            for b in range(3):
                g[..., a, b] += scale * amp[a] * k[b] * np.cos(ph)
    return v.astype(dtype), g


def cpp_shear(g):
    """web_fields.cc velocityShear, line for line (velGrad[i*3+j] = g[..., i, j])."""
    vg = g.reshape(g.shape[:-2] + (9,))
    temp = []
    for i in range(2):
        for j in range(i, 3):
            temp.append((vg[..., i * 3 + j] + vg[..., j * 3 + i]) / 2.0)
    trace = vg[..., 2 * 3 + 2].copy()
    for d in range(2):
        trace = trace + temp[d * 3 - d * (d - 1) // 2]
    trace = trace / 3
    for d in range(2):
        temp[d * 3 - d * (d - 1) // 2] = temp[d * 3 - d * (d - 1) // 2] - trace
    return np.stack(temp, axis=-1)


def cpp_vorticity(g):
    """web_fields.cc velocityVorticity, line for line."""
    vg = g.reshape(g.shape[:-2] + (9,))
    return np.stack([(vg[..., i * 3 + j] - vg[..., j * 3 + i]) / 2.0 for i in range(3) for j in range(i + 1, 3)], axis=-1)


def t_analytic():
    from dtfelib import fields
    n, box = 24, 50.0
    for dtype, tol in ((np.float64, 1e-10), (np.float32, 3e-6)):
        v, g = analytic_flow(n, box, dtype)
        r = fields.mean_field_derivatives(v, box, fields.MEAN_FIELD_NAMES[:4])
        scale = np.abs(g).max()
        assert all(a.dtype == dtype for a in r.values()), {k: a.dtype for k, a in r.items()}
        want = {"gradient": g.reshape(n, n, n, 9), "divergence": np.trace(g, axis1=-2, axis2=-1),
                "shear": cpp_shear(g), "vorticity": cpp_vorticity(g)}
        for name, w in want.items():
            assert r[name].shape == w.shape, (name, r[name].shape, w.shape)
            err = np.abs(r[name] - w).max() / scale
            assert err < tol, (np.dtype(dtype).name, name, err)
        # the layout: dv_y/dx of mode 1 (v_x only, varying along x) is 0, dv_x/dx is not
        assert np.abs(r["gradient"][..., 0]).max() > 0.1 * scale


def t_plan_and_memmap():
    from dtfelib import fields
    spectra = {nm: fields._mf_max_spectra(fields._mf_jobs((nm,))) for nm in fields.MEAN_FIELD_NAMES}
    assert spectra == {"gradient": 1, "divergence": 1, "shear": 3, "vorticity": 2}, spectra
    assert fields.mean_field_peak_bytes(512, ("divergence",)) < fields.mean_field_peak_bytes(512, ("gradient",)) \
        < 14 * 512 ** 3 * 8, "the gradient must stay below its 9 float64 components and their spectra"
    n, box = 16, 30.0
    v, _ = analytic_flow(n, box, np.float32)
    tmp = Path(tempfile.mkdtemp(prefix="mf_mm_"))
    try:
        v.tofile(str(tmp / "v"))
        mm = np.memmap(tmp / "v", dtype=np.float32, mode="r", shape=v.shape)
        a = fields.mean_field_derivatives(mm, box, ("divergence", "shear"), workers=1)
        b = fields.mean_field_derivatives(v, box, ("divergence", "shear"))
        assert np.array_equal(a["divergence"], b["divergence"]) and np.array_equal(a["shear"], b["shear"])
        del mm
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for bad in (np.zeros((4, 4, 4)), np.zeros((4, 4, 5, 3))):
        try:
            fields.mean_field_derivatives(bad, 1.0)
            raise AssertionError(f"shape {bad.shape} accepted")
        except ValueError:
            pass


class _Slabs:
    """The minimal velocity input mean_field_gradient_plane takes (the launcher's file reader): .shape, .dtype and
    [s:e] along axis 0 -- every slab asked for is recorded."""

    def __init__(self, a):
        self._a, self.shape, self.dtype, self.asked = a, a.shape, a.dtype, []

    def __getitem__(self, sl):
        self.asked.append((sl.start, sl.stop))
        return np.array(self._a[sl])


def t_plane():
    """mean_field_plane: the plane 'index' normal to 'axis' of mean_field_derivatives' result, from one
    pass in slabs -- the normal derivative as the periodic kernel irfft(i k) summed along the line, the in-plane ones
    as 1-D FFTs of the plane; an array in memory (its slabs threaded) gives the slab reader's bits exactly."""
    from dtfelib import fields
    rng = np.random.default_rng(11)
    names = fields.MEAN_FIELD_NAMES
    for n, dtype, tol in ((24, np.float32, 2e-6), (15, np.float64, 1e-11)):
        v = (300.0 * rng.normal(size=(n, n, n, 3))).astype(dtype)            # every mode up to Nyquist (n even)
        cube = fields.mean_field_derivatives(v, 40.0, names)
        slab = 4 * n * n * 3 * np.dtype(dtype).itemsize                       # 4 layers a slab: several slabs
        for axis in range(3):
            for index in (0, 4, 7, n - 1):                                    # the faces, a slab's first and last layer
                src = _Slabs(v)
                got = fields.mean_field_plane(src, 40.0, names, axis, index, slab_bytes=slab)
                assert src.asked[0] == (0, 4) and src.asked[-1][1] == n and len(src.asked) == -(-n // 4), src.asked
                if index in (0, 7):                 # an array in memory has its slabs done threaded: the same bits
                    assert np.array_equal(fields.mean_field_gradient_plane(v, 40.0, axis, index, slab_bytes=slab),
                                          fields.mean_field_gradient_plane(_Slabs(v), 40.0, axis, index,
                                                                           slab_bytes=slab)), (n, axis, index)
                for nm in names:
                    want = np.take(cube[nm], index, axis=axis)
                    assert got[nm].dtype == want.dtype and got[nm].shape == want.shape, (nm, got[nm].dtype, want.shape)
                    err = float(np.abs(got[nm].astype(np.float64) - want).max() / np.abs(want).max())
                    assert err < tol, (n, np.dtype(dtype).name, axis, index, nm, err)
    g = fields.mean_field_gradient_plane(v, 40.0, 1, 3)
    assert g.shape == (15, 15, 3, 3) and g.dtype == np.float64
    assert np.array_equal(fields.mean_field_from_gradient(g, "divergence", real=np.float64)["divergence"],
                          np.trace(g, axis1=-2, axis2=-1)), "the divergence is the trace"
    for bad in ((np.zeros((4, 4, 4)), 0, 0), (np.zeros((4, 4, 4, 3)), 3, 0), (np.zeros((4, 4, 4, 3)), 0, 4)):
        try:
            fields.mean_field_gradient_plane(bad[0], 1.0, bad[1], bad[2])
            raise AssertionError(f"accepted {bad[0].shape} axis {bad[1]} index {bad[2]}")
        except ValueError:
            pass


def _snapdir(root, z=1.0, h=0.7, box=50.0, n=16):
    """A snapshot folder with a combined_*.hdf5 header (box in h-free ckpc, as the merged files) for FieldSet."""
    import h5py
    d = Path(root) / "snapdir_050"
    d.mkdir(parents=True, exist_ok=True)
    with h5py.File(d / "combined_050.hdf5", "w") as f:
        a = f.create_group("Header").attrs
        a["BoxSize"], a["Redshift"], a["HubbleParam"], a["HFreeUnits"] = box * 1000.0, float(z), h, 1
        a["NumPart_ThisFile"], a["MassTable"] = np.array([0, n ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
    return d


def t_fieldset_api():
    from dtfelib import FieldSet, fields
    from dtfelib.io import MEAN_FIELD_NAMES
    assert MEAN_FIELD_NAMES == fields.MEAN_FIELD_NAMES
    n, box, z, h = 16, 50.0, 1.0, 0.7
    root = Path(tempfile.mkdtemp(prefix="mf_fs_"))
    try:
        d = _snapdir(root, z, h, box, n)
        v, g = analytic_flow(n, box, np.float32, scale=400.0)
        junk = np.random.default_rng(2).normal(size=(n, n, n)).astype(np.float32)
        for prefix in ("ps_output", "output"):
            v.tofile(str(d / f"{prefix}.a_vel"))
            junk.tofile(str(d / f"{prefix}.a_velDiv"))
        ps, dt = FieldSet(d, method="ps"), FieldSet(d, method="dtfe")
        sa = np.float32(np.sqrt(1.0 / (1.0 + z)))
        div = np.trace(g, axis1=-2, axis2=-1)
        mf = ps.load("divergence", mean_field=True)
        assert mf.dtype == np.float32 and np.abs(mf - div * sa).max() < 1e-5 * np.abs(div).max(), "PS mean field != analytic x sqrt(a)"
        assert np.array_equal(ps.load("divergence"), junk * sa), "the stored PS grid must stay what it was"
        assert np.array_equal(ps.load("divergence", scaled=False, mean_field=True),
                              fields.mean_field_derivatives(v, box, "divergence")["divergence"])
        assert np.array_equal(dt.load("divergence", mean_field=True), dt.load("divergence")), "standard DTFE: the stored grid"
        assert np.abs(dt.mean_field("divergence") - div * sa).max() < 1e-5 * np.abs(div).max()
        assert ps.has("shear", mean_field=True) and not ps.has("shear") and not dt.has("shear", mean_field=True), "has()"
        # refusals
        for call in (lambda: ps.load("density", mean_field=True), lambda: ps.mean_field("streams")):
            try:
                call()
                raise AssertionError("a non-gradient name accepted")
            except ValueError:
                pass
        old = os.environ.get("LAMINA_PY_RAM_GB")
        os.environ["LAMINA_PY_RAM_GB"] = "0.000001"
        try:
            ps.mean_field("divergence")
            raise AssertionError("the memory gate let a 1 kB budget through")
        except MemoryError:
            pass
        finally:
            if old is None:
                os.environ.pop("LAMINA_PY_RAM_GB", None)
            else:
                os.environ["LAMINA_PY_RAM_GB"] = old
        (d / "ps_output.a_vel").unlink()
        assert not ps.has("divergence", mean_field=True)
        try:
            ps.load("divergence", mean_field=True)
            raise AssertionError("a PS mean field without a velocity grid")
        except FileNotFoundError:
            pass
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _run_py(args, env_extra=None, timeout=600):
    env = dict(os.environ, MPLBACKEND="Agg", **(env_extra or {}))
    res = subprocess.run([sys.executable] + [str(a) for a in args], capture_output=True, text=True, env=env, timeout=timeout)
    return res.returncode, res.stdout + res.stderr


def t_written_grids():
    """'lamina meanfield': the divergence and the shear written once are FieldSet's mean field to the transforms'
    float32 rounding (raw u-units, the binary's layout), read instead of computed while the stamp vouches for them,
    ignored once the velocity grid is written again; skipped when up to date, for standard DTFE and a face-gradient
    run; nothing written when the memory is short."""
    from dtfelib import FieldSet, fields
    from dtfelib import io as IO
    n, box, z = 16, 50.0, 1.0
    root = Path(tempfile.mkdtemp(prefix="mf_written_"))
    lamina = REPO / "lamina"
    if not lamina.is_file():
        raise AssertionError("./lamina is not built (make lamina)")

    def tool_run(args, env_extra):
        env = dict(os.environ, **env_extra)
        res = subprocess.run([str(lamina), "meanfield"] + [str(a) for a in args], capture_output=True, text=True,
                             env=env, timeout=600)
        return res.returncode, res.stdout + res.stderr

    def near(a, b):         # FFTW's float32 transforms round differently from numpy's pocketfft: ~1e-7 of the peak
        return a.shape == b.shape and float(np.abs(a.astype(np.float64) - b).max()) <= 2e-6 * float(np.abs(b).max())
    env = {"LAMINA_FREE_GB": "64"}
    try:
        d = _snapdir(root, z, 0.7, box, n)
        v, _ = analytic_flow(n, box, np.float32, scale=400.0)
        v += np.random.default_rng(4).normal(scale=50.0, size=v.shape).astype(np.float32)   # every mode
        for prefix in ("ps_output", "output", "ps_face"):
            v.tofile(str(d / f"{prefix}.a_vel"))
            np.zeros((n, n, n), np.float32).tofile(str(d / f"{prefix}.a_velDiv"))
        np.zeros((n, n, n), np.float32).tofile(str(d / "ps_face.a_velDivStreams"))     # the face gradient's marker
        stage = root / "stage"
        stage.mkdir()
        rc, out = tool_run([d / "ps_output", d / "output", d / "ps_face", "--stage-dir", stage], env)
        # the face-gradient run wrote its divergence (an output from before FIELDS asked for the others): only the
        # three it left out are made
        assert rc == 0 and "wrote ps_output.a_velDivMean, ps_output.a_velShearMean, ps_output.a_velVortMean, " \
            "ps_output.a_velGradMean" in out \
            and "standard DTFE stores the mean field itself" in out \
            and "wrote ps_face.a_velShearMean, ps_face.a_velVortMean, ps_face.a_velGradMean (" in out \
            and "(the run's face gradient wrote divergence)" in out, out
        assert not list(stage.iterdir()), "the staged components are removed"
        written = IO.mean_field_files(d / "ps_output.a_vel", box)
        assert set(written) == {"divergence", "shear", "vorticity", "gradient"} \
            and not IO.mean_field_files(d / "output.a_vel", box) \
            and set(IO.mean_field_files(d / "ps_face.a_vel", box)) == {"shear", "vorticity", "gradient"}, written
        # all four written by the run: nothing to do
        for nm in ("velShear", "velVort", "velGrad"):
            ncomp = {"velShear": 5, "velVort": 3, "velGrad": 9}[nm]
            np.zeros((n, n, n, ncomp), np.float32).tofile(str(d / f"ps_face2.a_{nm}"))
        v.tofile(str(d / "ps_face2.a_vel"))
        np.zeros((n, n, n), np.float32).tofile(str(d / "ps_face2.a_velDiv"))
        np.zeros((n, n, n), np.float32).tofile(str(d / "ps_face2.a_massFluxDiv"))   # the marker without the twins
        rc, out = tool_run([d / "ps_face2", "--stage-dir", stage], env)
        assert rc == 0 and "ps_face2: this run stored the mean field itself (the face gradient): nothing to do" in out \
            and not IO.mean_field_files(d / "ps_face2.a_vel", box), out
        want = fields.mean_field_derivatives(v, box, ("divergence", "shear", "vorticity", "gradient"))
        got_div = np.fromfile(written["divergence"], np.float32).reshape(n, n, n)
        got_shear = np.fromfile(written["shear"], np.float32).reshape(n, n, n, 5)
        got_vort = np.fromfile(written["vorticity"], np.float32).reshape(n, n, n, 3)
        got_grad = np.fromfile(written["gradient"], np.float32).reshape(n, n, n, 9)
        assert near(got_div, want["divergence"]) and near(got_shear, want["shear"])
        assert near(got_vort, want["vorticity"]) and near(got_grad, want["gradient"])
        # a field missing (written before vorticity and gradient were): only it is written, the others kept
        IO.mean_field_paths(d / "ps_output.a_vel")["vorticity"].unlink()
        div_t = written["divergence"].stat().st_mtime_ns
        rc, out = tool_run([d / "ps_output", "--stage-dir", stage], env)
        assert rc == 0 and "wrote ps_output.a_velVortMean (" in out and \
            written["divergence"].stat().st_mtime_ns == div_t, out
        assert set(IO.mean_field_files(d / "ps_output.a_vel", box)) == set(written), "all four stamped again"
        assert np.array_equal(np.fromfile(written["vorticity"], np.float32).reshape(n, n, n, 3), got_vort)
        assert not IO.mean_field_files(d / "ps_output.a_vel", box * 1.01), "another box: not trusted"
        # read, not computed: a 1 kB memory budget would refuse the computation
        ps = FieldSet(d, method="ps")
        os.environ["LAMINA_PY_RAM_GB"] = "0.000001"
        try:
            both = ps.mean_field(("divergence", "shear"), scaled=False)
            scaled = ps.load("divergence", mean_field=True)
        finally:
            os.environ.pop("LAMINA_PY_RAM_GB", None)
        assert np.array_equal(both["divergence"], got_div) and np.array_equal(both["shear"], got_shear)
        assert np.array_equal(scaled, got_div * np.float32(np.sqrt(1.0 / (1.0 + z))))
        # up to date: nothing written again
        stamp_t = IO.mean_field_stamp_path(d / "ps_output.a_vel").stat().st_mtime_ns
        rc, out = tool_run([d / "ps_output", "--stage-dir", stage], env)
        assert rc == 0 and "up to date" in out and \
            IO.mean_field_stamp_path(d / "ps_output.a_vel").stat().st_mtime_ns == stamp_t, out
        # the velocity written again: the grids are not trusted, the mean field follows the new velocity
        time.sleep(0.01)
        (2.0 * v).tofile(str(d / "ps_output.a_vel"))
        assert not IO.mean_field_files(d / "ps_output.a_vel", box)
        again = ps.mean_field("divergence", scaled=False)
        assert np.allclose(again, 2.0 * want["divergence"], rtol=1e-5, atol=1e-6 * float(np.abs(want["divergence"]).max()))
        # short of memory: refused before anything is written (the old grids stay untrusted)
        rc, out = tool_run([d / "ps_output", "--stage-dir", stage], {"LAMINA_FREE_GB": "0.000001"})
        assert rc != 0 and "GB of memory" in out and not IO.mean_field_files(d / "ps_output.a_vel", box), out
        assert fields.mean_field_peak_bytes(512, ("divergence", "shear"), streamed=True) \
            < fields.mean_field_peak_bytes(512, ("divergence", "shear")), "the writer holds one result at a time"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _extras_reference(rho, v, box, z, h=0.7, om=0.3089, ol=0.6911):
    """numpy's float64 extras (lamina meanfield --extra): the density's from D = FFT(rho / <rho>) (k = 0 dropped),
    psi = -D / k^2 with the true wave numbers, the odd operators' i k with the Nyquist mode zeroed."""
    from dtfelib import fields, spectra
    n = rho.shape[0]
    kt1 = 2 * np.pi * np.fft.fftfreq(n, 1.0 / n) / box
    kz1 = kt1.copy()
    if n % 2 == 0:
        kz1[n // 2] = 0.0
    KT = np.meshgrid(kt1, kt1, kt1, indexing="ij")
    KZ = np.meshgrid(kz1, kz1, kz1, indexing="ij")
    k2t = sum(k * k for k in KT)
    k2z = sum(k * k for k in KZ)
    with np.errstate(divide="ignore", invalid="ignore"):
        it = np.where(k2t > 0, 1.0 / k2t, 0.0)
        iz = np.where(k2z > 0, 1.0 / k2z, 0.0)
    D = np.fft.fftn(rho / rho.mean())
    D[0, 0, 0] = 0.0
    a = 1.0 / (1.0 + z)
    e2 = om * (1 + z) ** 3 + (1 - om - ol) * (1 + z) ** 2 + ol
    hz = 100 * h * np.sqrt(e2)
    f = spectra.growth_rate(z, {"Omega_m": om, "Omega_Lambda": ol})
    C = 1.5 * om * (100 * h) ** 2 / a
    inv = lambda s: np.real(np.fft.ifftn(s))  # noqa: E731
    out = {"potential": inv(-C * D * it)}
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    out["tidal"] = np.stack([inv((KT[i] ** 2 if i == j else KZ[i] * KZ[j]) * D * it) for i, j in pairs], -1)
    out["acceleration"] = np.stack([inv(1j * KZ[i] * C * D * it) for i in range(3)], -1)
    out["velocity_linear"] = np.stack([inv(1j * KZ[i] * a * hz * f * D * it) for i in range(3)], -1)
    out["density_gradient"] = np.stack([inv(1j * KZ[i] * D) for i in range(3)], -1)
    out["momentum"] = (rho / rho.mean())[..., None] * v
    V = [np.fft.fftn(v[..., i]) for i in range(3)]
    kv = sum(KZ[i] * V[i] for i in range(3))
    out["velocity_curl_free"] = np.stack([inv(KZ[i] * kv * iz) for i in range(3)], -1)
    out["velocity_rotational"] = np.stack([inv(V[i] - KZ[i] * kv * iz) for i in range(3)], -1)
    g = fields.mean_field_derivatives(v.astype(np.float64), box, ("gradient",))["gradient"].reshape(n, n, n, 3, 3)
    out["qcriterion"] = -0.5 * np.einsum("...ab,...ba->...", g, g)
    curl = np.stack([g[..., 2, 1] - g[..., 1, 2], g[..., 0, 2] - g[..., 2, 0], g[..., 1, 0] - g[..., 0, 1]], -1)
    out["helicity"] = np.einsum("...i,...i->...", v, curl)
    return out


def t_extra_grids():
    """'lamina meanfield --extra': the nine optional fields == numpy's (float32 rounding), each its own file beside
    the velocity, one stamp; written for standard DTFE too (--no-defaults); the density's extras dropped from the
    stamp once the density grid is written again, the velocity's kept; the analytic checks: the tidal tensor's trace is
    delta, curl-free + rotational = v."""
    from dtfelib import io as IO
    n, box, z = 16, 50.0, 1.0
    root = Path(tempfile.mkdtemp(prefix="mf_extra_"))
    lamina = REPO / "lamina"
    env = dict(os.environ, LAMINA_FREE_GB="64")

    def tool_run(args):
        res = subprocess.run([str(lamina), "meanfield"] + [str(a) for a in args], capture_output=True, text=True,
                             env=env, timeout=600)
        return res.returncode, res.stdout + res.stderr
    try:
        d = _snapdir(root, z, 0.7, box, n)
        rng = np.random.default_rng(11)
        v, _ = analytic_flow(n, box, np.float32, scale=400.0)
        v += rng.normal(scale=50.0, size=v.shape).astype(np.float32)
        rho = np.exp(rng.normal(scale=0.5, size=(n, n, n))).astype(np.float32)
        for prefix in ("ps_output", "output"):
            v.tofile(str(d / f"{prefix}.a_vel"))
            rho.tofile(str(d / f"{prefix}.a_den"))
        stage = root / "stage"
        stage.mkdir()
        rc, out = tool_run([d / "ps_output", "--extra", "all", "--stage-dir", stage])
        assert rc == 0 and "ps_output.a_velDivMean" in out and "ps_output.a_phi" in out, out
        assert not list(stage.iterdir()), "the staged components are removed"
        files = IO.mean_field_files(d / "ps_output.a_vel", box)
        assert set(files) == set(IO.MEAN_FIELD_FILES) | set(IO.EXTRA_FIELDS), sorted(files)
        want = _extras_reference(rho.astype(np.float64), v.astype(np.float64), box, z)
        bad = []
        for nm, (sfx, k, _) in IO.EXTRA_FIELDS.items():
            assert files[nm].name == "ps_output.a_" + sfx, files[nm]
            got = np.fromfile(files[nm], np.float32).reshape((n, n, n) + ((k,) if k > 1 else ()))
            ref = want[nm]
            err = float(np.abs(got - ref).max()) / max(float(np.abs(ref).max()), 1e-30)
            if got.shape != ref.shape or not err < 5e-6:
                bad.append((nm, got.shape, ref.shape, err))
        assert not bad, bad
        tid = np.fromfile(files["tidal"], np.float32).reshape(n, n, n, 6).astype(np.float64)
        delta = rho / rho.mean() - 1.0
        assert np.abs(tid[..., 0] + tid[..., 3] + tid[..., 5] - (delta - delta.mean())).max() < 1e-5 * np.abs(delta).max()
        cf = np.fromfile(files["velocity_curl_free"], np.float32).reshape(n, n, n, 3)
        rot = np.fromfile(files["velocity_rotational"], np.float32).reshape(n, n, n, 3)
        assert np.abs(cf + rot - v).max() < 1e-5 * np.abs(v).max(), "curl-free + rotational != v"
        # standard DTFE: only the extras asked for
        rc, out = tool_run([d / "output", "--no-defaults", "--extra", "potential,helmholtz", "--stage-dir", stage])
        assert rc == 0 and "output.a_phi" in out and "DivMean" not in out, out
        assert set(IO.mean_field_files(d / "output.a_vel", box)) == {"potential", "velocity_curl_free", "velocity_rotational"}
        # up to date
        rc, out = tool_run([d / "output", "--no-defaults", "--extra", "potential", "--stage-dir", stage])
        assert rc == 0 and "up to date" in out, out
        # the density written again: its extras no longer vouched for, the velocity's stay; asked again: rewritten
        time.sleep(0.01)
        (2.0 * rho).tofile(str(d / "ps_output.a_den"))
        left = set(IO.mean_field_files(d / "ps_output.a_vel", box))
        assert left == set(IO.MEAN_FIELD_FILES) | {"qcriterion", "helicity", "velocity_curl_free",
                                                    "velocity_rotational"}, sorted(left)
        rc, out = tool_run([d / "ps_output", "--extra", "potential", "--stage-dir", stage])
        assert rc == 0 and "wrote ps_output.a_phi (" in out, out
        assert set(IO.mean_field_files(d / "ps_output.a_vel", box)) == left | {"potential"}
        # a run asking for nothing new keeps every extra stamped
        rc, out = tool_run([d / "ps_output", "--stage-dir", stage])
        assert rc == 0 and "up to date" in out, out
        # an unknown option
        rc, out = tool_run([d / "ps_output", "--extra", "tweb"])
        assert rc == 2 and "unknown mean-field extra" in out, out
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_extra_cosmology():
    """The potential, the acceleration and the linear-theory velocity follow the snapshot's cosmology: up to date while it
    is the same, made again once a header with another one stands beside the grids, each only where its factor moved; a
    record from before the factors were kept has its velocity made again."""
    import json
    import h5py
    from dtfelib import io as IO, spectra
    n, box, z = 16, 50.0, 1.0
    root = Path(tempfile.mkdtemp(prefix="mf_cosmo_"))
    env = dict(os.environ, LAMINA_FREE_GB="64")
    names = {"velocity_linear": "a_velLin", "potential": "a_phi"}
    try:
        d = _snapdir(root, z, 0.7, box, n)
        rng = np.random.default_rng(12)
        analytic_flow(n, box, np.float32, scale=400.0)[0].tofile(str(d / "ps_output.a_vel"))
        rho = np.exp(rng.normal(scale=0.5, size=(n, n, n))).astype(np.float32)
        rho.tofile(str(d / "ps_output.a_den"))
        manifest = IO.manifest_path(d / "ps_output")

        def go(**header):
            with h5py.File(d / "combined_050.hdf5", "a") as f:
                for k, v in header.items():
                    f["Header"].attrs[k] = v
            res = subprocess.run([str(REPO / "lamina"), "meanfield", str(d / "ps_output"), "--no-defaults", "--extra", ",".join(names),
                                  "--stage-dir", str(root)], capture_output=True, text=True, env=env, timeout=600)
            assert res.returncode == 0, res.stdout + res.stderr
            assert set(IO.mean_field_files(d / "ps_output.a_vel", box)) == set(names)
            wrote = [nm for nm, sfx in names.items() if f"ps_output.{sfx}" in res.stdout.split("made again")[0] and "up to date" not in res.stdout]
            return wrote, {nm: np.fromfile(d / f"ps_output.{sfx}", np.float32) for nm, sfx in names.items()}, res.stdout

        def like(grids, h, om, ol):
            want = _extras_reference(rho.astype(np.float64), np.zeros((n, n, n, 3)), box, z, h, om, ol)
            return all(np.abs(grids[nm] - want[nm].ravel()).max() < 5e-6 * np.abs(want[nm]).max() for nm in names)

        wrote, g, out = go()
        assert set(wrote) == set(names) and like(g, 0.7, 0.3089, 0.6911), out
        assert go()[0] == [], "up to date"
        wrote, g, out = go(Omega0=0.3089, OmegaLambda=0.2)                              # the growth, not the Poisson equation
        assert wrote == ["velocity_linear"] and "made again for the cosmology" in out and like(g, 0.7, 0.3089, 0.2), out
        wrote, g, out = go(HubbleParam=0.6)
        assert set(wrote) == set(names) and like(g, 0.6, 0.3089, 0.2), out
        assert go()[0] == [], "up to date"
        record = json.loads(manifest.read_text())
        assert set(record["meanfield"].pop("factors")) == set(names)
        manifest.write_text(json.dumps(record))
        assert go()[0] == ["velocity_linear"] and go()[0] == []
        want = 0.6 * 100 * np.sqrt(8 * 0.3089 + 4 * (1 - 0.5089) + 0.2) / 2 * spectra.growth_rate(1.0, {"Omega_m": 0.3089, "Omega_Lambda": 0.2})
        got = json.loads(manifest.read_text())["meanfield"]["factors"]
        assert set(got) == {"velocity_linear"} and abs(got["velocity_linear"] / want - 1) < 1e-9, (got, want)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_run_gradient():
    """'lamina meanfield' takes the velocity-gradient family from the run's own exact gradient grid when the output
    holds one (standard DTFE, or a face-gradient PS run): Q and the helicity of standard DTFE, a missing default of a
    face-gradient run, cell by cell from '.a_velGrad' (bit for bit), nothing staged; the record names that grid and
    vouches for those fields only while it is unchanged; a field made before from the spectral derivative is made
    again from the run's grid; a PS run without the face gradient (its '.a_velGrad' is the streams' average) still
    uses the spectral derivative."""
    from dtfelib import io as IO
    n, box, z = 16, 50.0, 1.0
    root = Path(tempfile.mkdtemp(prefix="mf_rungrad_"))
    lamina = REPO / "lamina"
    env = dict(os.environ, LAMINA_FREE_GB="64")

    def tool_run(args):
        res = subprocess.run([str(lamina), "meanfield"] + [str(a) for a in args], capture_output=True, text=True,
                             env=env, timeout=600)
        return res.returncode, res.stdout + res.stderr

    def q_ref(g):            # tool_meanfield_write.cc: q += g_ab g_ba over a, b in double; -q/2 stored in float32
        g = g.astype(np.float64)
        q = np.zeros(g.shape[:3])
        for a in range(3):
            for b in range(3):
                q = q + g[..., a * 3 + b] * g[..., b * 3 + a]
        return (-0.5 * q).astype(np.float32)

    def helicity_ref(v, g):  # v . curl v, curl v = (g_zy - g_yz, g_xz - g_zx, g_yx - g_xy), in double
        g, v = g.astype(np.float64), v.astype(np.float64)
        w = (g[..., 7] - g[..., 5], g[..., 2] - g[..., 6], g[..., 3] - g[..., 1])
        return (v[..., 0] * w[0] + v[..., 1] * w[1] + v[..., 2] * w[2]).astype(np.float32)

    def section(prefix):
        return json.loads(IO.manifest_path(d / prefix).read_text())["meanfield"]

    import json
    try:
        d = _snapdir(root, z, 0.7, box, n)
        rng = np.random.default_rng(5)
        v, _ = analytic_flow(n, box, np.float32, scale=400.0)
        # a gradient grid that is NOT the velocity's spectral derivative: what is read shows where it came from
        g = rng.normal(scale=80.0, size=(n, n, n, 9)).astype(np.float32)
        stage = root / "stage"
        stage.mkdir()
        # standard DTFE: Q and the helicity from its '.a_velGrad'
        v.tofile(str(d / "output.a_vel"))
        g.tofile(str(d / "output.a_velGrad"))
        rc, out = tool_run([d / "output", "--no-defaults", "--extra", "qcriterion,helicity", "--stage-dir", stage])
        assert rc == 0 and "wrote output.a_velQ, output.a_velHelicity (" in out \
            and "the gradient family from the run's own output.a_velGrad" in out, out
        assert not list(stage.iterdir()), "nothing staged"
        assert "the derivatives along x" not in out, out              # no transform
        q = np.fromfile(d / "output.a_velQ", np.float32).reshape(n, n, n)
        hel = np.fromfile(d / "output.a_velHelicity", np.float32).reshape(n, n, n)
        assert np.array_equal(q, q_ref(g)) and np.array_equal(hel, helicity_ref(v, g))
        s = section("output")
        assert s["gradient"]["name"] == "output.a_velGrad" and s["gradient"]["fields"] == ["qcriterion", "helicity"], s
        assert set(IO.mean_field_files(d / "output.a_vel", box)) == {"qcriterion", "helicity"}
        rc, out = tool_run([d / "output", "--no-defaults", "--extra", "qcriterion,helicity", "--stage-dir", stage])
        assert rc == 0 and "up to date" in out, out
        # the gradient grid written again: those two no longer vouched for; asked again: made again from it
        time.sleep(0.01)
        (2.0 * g).tofile(str(d / "output.a_velGrad"))
        assert not IO.mean_field_files(d / "output.a_vel", box)
        rc, out = tool_run([d / "output", "--no-defaults", "--extra", "qcriterion", "--stage-dir", stage])
        assert rc == 0 and "wrote output.a_velQ (" in out, out
        assert np.array_equal(np.fromfile(d / "output.a_velQ", np.float32).reshape(n, n, n), q_ref(2.0 * g))

        # a face-gradient PS run that wrote its gradient, divergence and vorticity but not its shear: the shear from
        # the run's gradient (its exact cell average), Q too; before that Q came from the spectral derivative
        v.tofile(str(d / "ps_face.a_vel"))
        for nm, k in (("velDiv", 1), ("velVort", 3), ("massFluxDiv", 1)):
            np.zeros((n, n, n, k), np.float32).tofile(str(d / f"ps_face.a_{nm}"))
        np.zeros((n, n, n, 9), np.float32).tofile(str(d / "ps_face.a_velGradStreams"))   # (a twin: never read here)
        rc, out = tool_run([d / "ps_face", "--extra", "qcriterion", "--stage-dir", stage])   # no '.a_velGrad' yet
        assert rc == 0 and "from the run's own" not in out and "the derivatives along x" in out, out
        assert "gradient" not in section("ps_face"), section("ps_face")
        g.tofile(str(d / "ps_face.a_velGrad"))
        rc, out = tool_run([d / "ps_face", "--extra", "qcriterion", "--stage-dir", stage])
        assert rc == 0 and "the gradient family from the run's own ps_face.a_velGrad; made again from it: " in out, out
        assert "qcriterion" in out.split("made again from it: ")[1] and "the derivatives along x" not in out, out
        assert np.array_equal(np.fromfile(d / "ps_face.a_velQ", np.float32).reshape(n, n, n), q_ref(g))
        shear = np.fromfile(d / "ps_face.a_velShearMean", np.float32).reshape(n, n, n, 5)
        ref = cpp_shear(g.astype(np.float64).reshape(n, n, n, 3, 3))
        assert float(np.abs(shear - ref).max()) <= 1e-6 * float(np.abs(ref).max()), float(np.abs(shear - ref).max())
        s = section("ps_face")
        assert set(s["gradient"]["fields"]) >= {"shear", "qcriterion"}, s
        assert {"shear", "qcriterion"} <= set(IO.mean_field_files(d / "ps_face.a_vel", box))

        # a PS run without the face gradient: its '.a_velGrad' is the streams' average, not read
        v.tofile(str(d / "ps_output.a_vel"))
        g.tofile(str(d / "ps_output.a_velGrad"))
        rc, out = tool_run([d / "ps_output", "--no-defaults", "--extra", "qcriterion", "--stage-dir", stage])
        assert rc == 0 and "from the run's own" not in out and "the derivatives along x" in out, out
        assert not np.array_equal(np.fromfile(d / "ps_output.a_velQ", np.float32).reshape(n, n, n), q_ref(g))
        assert "gradient" not in section("ps_output")
    finally:
        shutil.rmtree(root, ignore_errors=True)

def t_scripts_default():
    """plot_shear_triaxial reads PS's mean field by default."""
    plot = REPO / "python" / "plot"
    root = Path(tempfile.mkdtemp(prefix="mf_scripts_"))
    try:
        data, figs = root / "data", root / "figs"
        n, box = 16, 50.0
        d = _snapdir(data / "SYN", 0.0, 0.7, box, n)
        v, _ = analytic_flow(n, box, np.float32, scale=400.0)
        v.tofile(str(d / "ps_output.a_vel"))
        idx = np.indices((n, n, n))[0]
        np.ones((n, n, n), np.float32).tofile(str(d / "ps_output.a_den"))
        np.where(idx == 0, 3.0, 1.0).astype(np.float32).tofile(str(d / "ps_output.a_streams"))
        np.zeros((n, n, n), np.float32).tofile(str(d / "ps_output.a_hidden_streams"))
        # plot_shear_triaxial: the summary's data source
        rc, log = _run_py([plot / "plot_shear_triaxial.py", "--sim", "SYN", "--data-root", data, "--snap", "50", "--estimator", "ps"],
                          {"LAMINA_FIGURES_ROOT": str(figs)})
        summ = list(figs.rglob("shear_analysis_summary_z*.txt"))
        assert rc == 0 and summ and "mean field" in summ[0].read_text(), (rc, summ, log[-1500:])
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------- the binaries (acceptance)
def _binaries():
    double = os.environ.get("LAMINA_TEST_PRECISION", "single") == "double"
    suffix = "-double" if double else ""
    return REPO / f"DTFE{suffix}", REPO / f"PS-DTFE{suffix}", (np.float64 if double else np.float32)


def _zeldovich_snapshot(path, n=32, box=50.0, z=1.0, amp=0.6, rot=60.0, seed=7):
    """A Gadget-HDF5 snapshot (input 105, h-free kpc as the merged TNG files): a Gaussian Zel'dovich displacement
    (rms 'amp' lattice spacings, linear-theory velocities) plus a ROTATIONAL flow rot*(sin ky, sin kz, sin kx) at the
    Eulerian position (u-units), so that every component of the gradient, the vorticity included, is real."""
    import h5py
    rng = np.random.default_rng(seed)
    a = 1.0 / (1.0 + z)
    kf = 2 * np.pi / box
    k1 = np.fft.fftfreq(n, 1.0 / n) * kf
    kz = np.fft.rfftfreq(n, 1.0 / n) * kf
    KX, KY, KZ = np.meshgrid(k1, k1, kz, indexing="ij")
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    K2[0, 0, 0] = 1.0
    phi = (rng.normal(size=K2.shape) + 1j * rng.normal(size=K2.shape)) * K2 ** -1.25 * np.exp(-K2 / (0.35 * n / 2 * kf) ** 2)
    phi[0, 0, 0] = 0.0
    disp = np.stack([np.fft.irfftn(1j * K * phi, s=(n, n, n), axes=(0, 1, 2)) for K in (KX, KY, KZ)], axis=-1)
    spacing = box / n
    disp *= amp * spacing / disp.std()
    c1 = (np.arange(n) + 0.5) * spacing
    Q = np.stack(np.meshgrid(c1, c1, c1, indexing="ij"), axis=-1).reshape(-1, 3)
    D = disp.reshape(-1, 3)
    X = np.mod(Q + D, box)
    H = 70.0 * np.sqrt(0.3 / a ** 3 + 0.7)
    f = (0.3 / a ** 3 / (0.3 / a ** 3 + 0.7)) ** 0.55
    u = a * H * f * D / np.sqrt(a)
    kr = 2 * kf
    u += rot * np.stack([np.sin(kr * X[:, 1]), np.sin(kr * X[:, 2]), np.sin(kr * X[:, 0])], axis=-1)
    with h5py.File(path, "w") as fh:
        hd = fh.create_group("Header").attrs
        npart = np.zeros(6, np.int32)
        npart[1] = n ** 3
        mt = np.zeros(6)
        mt[1] = 1.0
        hd["NumPart_ThisFile"], hd["NumPart_Total"], hd["MassTable"] = npart, npart.astype(np.uint32), mt
        hd["NumFilesPerSnapshot"], hd["BoxSize"], hd["Time"], hd["Redshift"] = np.int32(1), box * 1000.0, a, z
        hd["Omega0"], hd["OmegaLambda"], hd["HubbleParam"], hd["HFreeUnits"] = 0.3, 0.7, 0.7, np.int32(1)
        p = fh.create_group("PartType1")
        p.create_dataset("Coordinates", data=(X * 1000).astype(np.float32))
        p.create_dataset("Velocities", data=u.astype(np.float32))
        p.create_dataset("ParticleIDs", data=np.arange(1, n ** 3 + 1, dtype=np.uint64))
        p.create_dataset("InitialCoordinates", data=(Q * 1000).astype(np.float32))


def _run_bin(cmd, log):
    with open(log, "w") as fh:
        r = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, timeout=1800)
    assert r.returncode == 0, f"{Path(cmd[0]).name} exited {r.returncode}: " + Path(log).read_text()[-1500:]


def _corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def _tmp_root():
    root = Path(os.environ.get("LAMINA_TEST_TMP") or Path(os.environ.get("TMPDIR", "/tmp")) / "dtfe-tests") / "meanfield"
    root.mkdir(parents=True, exist_ok=True)
    return root


def t_binary_standard():
    from dtfelib import FieldSet, fields
    dtfe_bin, _, real = _binaries()
    if not os.access(dtfe_bin, os.X_OK):
        raise Skip(f"{dtfe_bin.name} is not built")
    root = _tmp_root()
    for grid in (32, 64):
        d = root / f"std{grid}" / "snapdir_050"
        shutil.rmtree(d.parent, ignore_errors=True)
        d.mkdir(parents=True)
        _zeldovich_snapshot(d / "combined_050.hdf5")
        _run_bin([dtfe_bin, d / "combined_050.hdf5", d / "output", "--grid", grid, "--periodic", "--input-format", 105,
                  "--padding", 15, "--exact", "--field", "density_a", "velocity_a", "gradient_a", "divergence_a",
                  "shear_a", "vorticity_a", "--verbose", 1], d / "output.runlog")
        fs = FieldSet(d, method="dtfe")
        assert fs._dtype_of("velocity") == real, fs._dtype_of("velocity")
        mf = fs.mean_field(fields.MEAN_FIELD_NAMES)
        assert all(a.dtype == real for a in mf.values())
        st = {nm: fs.load(nm) for nm in fields.MEAN_FIELD_NAMES}
        c_div = _corr(mf["divergence"], st["divergence"])
        rel = float(np.std(mf["divergence"] - st["divergence"]) / np.std(st["divergence"]))
        c_comp = {nm: min(_corr(mf[nm][..., c], st[nm][..., c]) for c in range(st[nm].shape[-1]))
                  for nm in ("gradient", "shear", "vorticity")}
        print(f"    standard DTFE {grid}^3: divergence corr {c_div:.4f} (rms difference {100 * rel:.1f}% of its rms), "
              f"lowest component corr gradient {c_comp['gradient']:.4f} shear {c_comp['shear']:.4f} "
              f"vorticity {c_comp['vorticity']:.4f}")
        assert c_div >= 0.99 and rel <= 0.15, (grid, c_div, rel)
        assert all(c >= 0.97 for c in c_comp.values()), (grid, c_comp)
        assert abs(float(mf["divergence"].mean())) < 1e-4 * float(mf["divergence"].std())


def t_binary_ps():
    from dtfelib import FieldSet
    dtfe_bin, ps_bin, real = _binaries()
    for b in (dtfe_bin, ps_bin):
        if not os.access(b, os.X_OK):
            raise Skip(f"{b.name} is not built")
    d = _tmp_root() / "ps64" / "snapdir_050"
    shutil.rmtree(d.parent, ignore_errors=True)
    d.mkdir(parents=True)
    _zeldovich_snapshot(d / "combined_050.hdf5", amp=1.2, rot=0.0)           # shell-crossed: ~4% multi-stream cells
    common = ["--grid", 64, "--periodic", "--input-format", 105, "--padding", 15, "--verbose", 1]
    _run_bin([ps_bin, d / "combined_050.hdf5", d / "ps_output", *common, "--subsamples", 3,
              "--field", "density_a", "velocity_a", "divergence_a"], d / "ps_output.runlog")
    _run_bin([dtfe_bin, d / "combined_050.hdf5", d / "output", *common, "--exact",
              "--field", "density_a", "velocity_a", "divergence_a"], d / "output.runlog")
    ps, dt = FieldSet(d, method="ps"), FieldSet(d, method="dtfe")
    multi = float(np.mean(ps.load("streams") > 1.001))
    stored, mf = ps.load("divergence"), ps.load("divergence", mean_field=True)
    assert np.array_equal(mf, ps.mean_field("divergence")) and mf.dtype == real
    assert multi > 0.01 and float(stored.mean()) > 0.1 * float(stored.std()), (multi, stored.mean(), stored.std())
    assert abs(float(mf.mean())) < 1e-4 * float(mf.std()), (mf.mean(), mf.std())
    ref = dt.load("divergence")
    rms = lambda a: float(np.sqrt(np.mean((a.astype(np.float64) - ref) ** 2)))
    d_st, d_mf = rms(stored), rms(mf)
    print(f"    PS-DTFE 64^3 ({100 * multi:.1f}% multi-stream): divergence box mean stored {float(stored.mean()):+.2f}, "
          f"mean field {float(mf.mean()):+.2g} km/s/Mpc; rms difference from standard DTFE's: stored {d_st:.3g}, "
          f"mean field {d_mf:.3g}")
    assert d_mf < d_st, (d_st, d_mf)


def main():
    import matplotlib
    matplotlib.use("Agg")
    print("synthetic")
    check("analytic band-limited flow: gradient / divergence / shear / vorticity == analytic + DTFE.cpp's component loops (float64, float32)", t_analytic)
    check("the spectra plan, the peak estimate, a memmap input, the shape refusals", t_plan_and_memmap)
    check("mean_field_plane (Explore): one plane in slabs == the cube's result cut there, four names, every "
          "axis, faces and slab boundaries, float32 / float64, even / odd size, a minimal slab reader (an array in "
          "memory, threaded: the same bits)", t_plane)
    check("FieldSet: PS mean field == analytic x sqrt(a), standard DTFE's stored grid kept, has(), refusals, the memory gate", t_fieldset_api)
    check("lamina meanfield: divergence, shear, vorticity and gradient written once == FieldSet's mean field to float32 rounding, a missing one written alone, read "
          "instead of computed while the stamp holds, ignored after the velocity is rewritten; up to date / standard / "
          "face-gradient skipped; the memory gate", t_written_grids)
    check("lamina meanfield --extra: potential, tidal tensor, acceleration, linear velocity, density gradient, "
          "momentum, Q, helicity and the Helmholtz parts == numpy's; standard DTFE with --no-defaults; the density's "
          "extras dropped when the density changes; tidal trace = delta, curl-free + rotational = v", t_extra_grids)
    check("lamina meanfield --extra: the potential and the linear velocity made again when the cosmology is another one", t_extra_cosmology)
    check("lamina meanfield from the run's own gradient grid (standard DTFE, face gradient): Q, helicity and a "
          "missing default bit for bit from '.a_velGrad', nothing staged; vouched for while that grid is unchanged; "
          "spectral ones made again from it; a stream-average '.a_velGrad' not read", t_run_gradient)
    check("figure scripts: plot_shear_triaxial reads PS's mean field by default", t_scripts_default)
    print("binary (acceptance)")
    check("standard DTFE: the mean field of its own a_vel reproduces its a_velDiv / gradient / shear / vorticity (32^3, 64^3)", t_binary_standard)
    check("PS-DTFE: stored divergence box mean > 0, mean field ~0; the mean-field divergence closer to standard DTFE's", t_binary_ps)
    return summary(blank_line=True, show_zero_skips=False)


if __name__ == "__main__":
    sys.exit(main())
