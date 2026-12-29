#!/usr/bin/env python3
"""'lamina spectrum' (the density power spectrum) against the Python plot_pk_compare computed it with
(tests/_spectrum_ref.py: dtfelib.spectra.power_spectrum and the script's chi2_interval), on synthetic snapshot folders:
  * a PS-DTFE output (float32, rho/rho_bar), 40 logarithmic bins: the bins' edges (to the few ulp numpy's SIMD log10
    and power are off libm's on AVX512 Linux), Hermitian-weighted mode counts exactly, mean k to a few ulp of the exactly
    summed one, P_raw to the float32 transform's rounding (FFTW against scipy.fft), P = the modes divided by the cell
    window prod sinc^2(k_i h / 2) before the bin average, the 68% intervals and the 95% band of a Gaussian field to
    scipy's chi2.ppf, linear theory at the bins, averaged over each bin's modes, on the figure's curve and on the wide
    range to dtfelib.spectra's rounding, Halofit (Takahashi et al. 2012) the same ways against an independent numpy one (tests/_halofit_ref.py);
  * the cell window: a field averaged over cells of a finer one gives back the fine field's P with the window divided
    out (P_raw falls short near k_Ny / 2); --no-window and point values (--raw) leave it in;
  * the cosmology from the snapshot header (Omega0, OmegaLambda, HubbleParam), Planck 2015 where it has none;
  * k_f-wide linear bins (--n-bins 0); the same bits on one, two and three threads;
  * fields with a known spectrum (flat, a power law) for an even and an odd N: the estimator itself;
  * a standard-DTFE output of an odd size in float64 holding the physical density (the self-conjugate planes and
    the unit convention);
  * plot_pk_compare draws the tables: the figure, and its npz holding the spectra, linear theory and the reference
    snapshot's P.
Usage:  python3 tests/py_lamina_spectrum_test.py      (exit 0 = pass; ./lamina is built with 'make lamina')"""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_spectrum_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
os.environ["LAMINA_FIGURES_ROOT"] = str(TMP / "figures")
BOX = 50.0
RHO_BAR = None


def write_output(snapdir, prefix, rho, z, dtype=np.float32, physical=False, box=BOX, cosmo=None, suffix="a_den"):
    """rho / rho_bar (or the physical density) as one output, and the header (box, z, a particle mass; 'cosmo':
    {Header attribute: value} of the cosmology, none by default)."""
    import h5py
    global RHO_BAR
    n = rho.shape[0]
    snapdir.mkdir(parents=True, exist_ok=True)
    npart, mass = n ** 3, box ** 3 / n ** 3 * 10.0
    rho_bar = npart * mass / box ** 3
    RHO_BAR = rho_bar
    (rho * (rho_bar if physical else 1.0)).astype(dtype).tofile(snapdir / f"{prefix}.{suffix}")
    with h5py.File(snapdir / f"combined_{snapdir.name[-3:]}.hdf5", "w") as h5:
        h = h5.create_group("Header")
        h.attrs["BoxSize"] = box * 1000.0
        h.attrs["Redshift"] = z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, npart, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, mass, 0, 0, 0, 0])
        for k, v in (cosmo or {}).items():
            h.attrs[k] = v


def make_output(snapdir, prefix, n, seed, z, dtype=np.float32, physical=False):
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    f = gaussian_filter(rng.standard_normal((n, n, n)), 1.5, mode="wrap")
    rho = np.exp(0.8 * f / f.std())
    write_output(snapdir, prefix, rho / rho.mean(), z, dtype, physical)


SIM = TMP / "data" / "TNG50-4-Dark"
PS0 = SIM / "snapdir_000"
PS = SIM / "snapdir_050"
DT = TMP / "DT" / "snapdir_067"
make_output(PS0, "ps_output", 32, 1, 3.0)
make_output(PS, "ps_output", 32, 1, 0.5)          # the same realisation, later: the growth panel
make_output(PS, "output", 32, 2, 0.5)             # a standard-DTFE set beside it
make_output(DT, "output", 27, 3, 0.2, dtype=np.float64, physical=True)


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


def table(snapdir, *extra, name="t.h5"):
    from dtfelib import lamina
    out = TMP / name
    lamina.run("spectrum", snapdir, "-o", out, *extra, say=None)
    return lamina.read_table(out)


def reference(snapdir, method, nbins):
    from dtfelib import FieldSet
    from _spectrum_ref import power_spectrum
    fs = FieldSet(snapdir, method=method)
    delta = fs.density(units="mean") - 1.0
    return power_spectrum(delta, float(fs.meta.box_mpc), nbins=nbins or None), float(fs.meta.redshift)


def same_k(a, b):
    """Equal, or within a few ulp where numpy's geomspace goes through its SIMD log10 and power (SVML on AVX512 Linux,
    an ulp off the libm lamina uses, which 10**x turns into ~5e-16 of k)."""
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.allclose(a, b, rtol=2e-15, atol=0, equal_nan=True)


def mode_average(snapdir, method, edges, box, n, window, fns):
    """Per bin of 'edges': the mode average of the windowed |delta_k|^2 (P with the cell window divided out when
    'window'), of |k| (summed exactly) and of each theory function in 'fns' at the modes' |k|, Hermitian-weighted as
    power_spectrum weights them (numpy, mode by mode: the reference for lamina's P, k and its P_*_modes)."""
    from dtfelib import FieldSet
    from dtfelib._fft import rfftn
    fs = FieldSet(snapdir, method=method)
    delta = (fs.density(units="mean") - 1.0).astype(np.float32)
    dk = rfftn(delta)
    p3 = (dk.real.astype(np.float64) ** 2 + dk.imag.astype(np.float64) ** 2) * (box ** 3 / float(n) ** 6)
    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=box / n)
    kz = 2.0 * np.pi * np.fft.rfftfreq(n, d=box / n)
    kmag = np.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    if window:
        h = box / n
        sx, sz = np.sinc(kx * h / 2 / np.pi) ** 2, np.sinc(kz * h / 2 / np.pi) ** 2      # np.sinc(x) = sin(pi x) / pi x
        p3 = p3 / (sx[:, None, None] * sx[None, :, None] * sz[None, None, :])
    w = np.full(kz.shape, 2.0)
    w[0] = 1.0
    if n % 2 == 0:
        w[-1] = 1.0
    wt = np.broadcast_to(w[None, None, :], kmag.shape).copy()
    wt[0, 0, 0] = 0.0
    which = np.digitize(kmag.ravel(), edges) - 1
    ok = (which >= 0) & (which < len(edges) - 1)
    idx, wf, kf = which[ok], wt.ravel()[ok], kmag.ravel()[ok]
    modes = np.bincount(idx, weights=wf, minlength=len(edges) - 1)
    out = [np.bincount(idx, weights=wf * p3.ravel()[ok], minlength=len(edges) - 1) / modes,
           np.array([math.fsum((wf * kf)[idx == b]) for b in range(len(edges) - 1)]) / modes]
    uk, inv = np.unique(kf, return_inverse=True)
    for f in fns:
        out.append(np.bincount(idx, weights=wf * f(uk)[inv], minlength=len(edges) - 1) / modes)
    return out


def compare(t, ref, z, label, snapdir=None, method=None, cosmo=None):
    from dtfelib import spectra
    from _spectrum_ref import chi2_interval
    import _halofit_ref as HF
    from scipy.stats import chi2
    cosmo = cosmo or {}
    om, ol, h = cosmo.get("Omega0", 0.3089), cosmo.get("OmegaLambda", 0.6911), cosmo.get("HubbleParam", 0.6774)
    cd = HF._cosmo_dict(om, ol)
    assert same_k(t["edges"], ref["edges"]), f"{label}: edges {np.max(np.abs(t['edges'] / ref['edges'] - 1))}"
    assert np.array_equal(t["modes"], ref["modes"]), f"{label}: modes"
    assert np.allclose(t["k"], ref["k"], rtol=5e-14, atol=0, equal_nan=True), f"{label}: k {np.nanmax(np.abs(t['k'] / ref['k'] - 1))}"
    ok = ref["modes"] > 0
    rel = np.max(np.abs(t["P_raw"][ok] / ref["P"][ok] - 1.0))
    assert rel < 2e-5, f"{label}: P_raw differs by {rel:.2e} (relative)"
    assert np.all(np.isnan(t["P"][~ok])) and np.all(np.isnan(t["P_raw"][~ok])), f"{label}: an empty bin's P"
    for key in ("k_f", "k_nyquist"):
        assert t[f"@{key}"] == ref[key], (key, t[f"@{key}"], ref[key])
    plin = spectra.linear_pk(ref["k"][ok], z, cd, h)
    assert np.allclose(t["P_linear"][ok], plin, rtol=1e-12, atol=0), f"{label}: linear P at the bins"
    pnl = HF.halofit_pk(ref["k"][ok], z, om, ol, h)
    assert np.allclose(t["P_halofit"][ok], pnl, rtol=1e-3, atol=0), \
        f"{label}: Halofit at the bins {np.max(np.abs(t['P_halofit'][ok] / pnl - 1))}"
    if snapdir is not None:
        win = t["@window"] == "cell"
        pw, km, lm, nm = mode_average(snapdir, method, t["edges"], float(t["@box_mpc"]), int(t["@n_grid"]), win,
                                  (lambda k: spectra.linear_pk(k, z, cd, h), lambda k: HF.halofit_pk(k, z, om, ol, h)))
        relw = np.max(np.abs(t["P"][ok] / pw[ok] - 1.0))
        assert relw < 2e-5, f"{label}: P (window {t['@window']}) differs by {relw:.2e}"
        assert np.allclose(t["k"][ok], km[ok], rtol=2e-15, atol=0), f"{label}: k {np.max(np.abs(t['k'][ok] / km[ok] - 1))}"
        assert np.allclose(t["P_linear_modes"][ok], lm[ok], rtol=1e-12, atol=0), f"{label}: linear P over the modes"
        assert np.allclose(t["P_halofit_modes"][ok], nm[ok], rtol=1e-3, atol=0), f"{label}: Halofit over the modes"
        if win:
            assert np.all(t["P"][ok] > t["P_raw"][ok]), f"{label}: the window divided out raises every bin"
    th = HF.halofit_pk(np.asarray(t["curve_k"]), z, om, ol, h)
    assert np.allclose(t["curve_P_halofit"], th, rtol=1e-3, atol=0), f"{label}: the curve's Halofit"
    lo, hi = chi2_interval(t["P"][ok], ref["modes"][ok])
    assert np.allclose(t["P_lo68"][ok], lo, rtol=1e-9) and np.allclose(t["P_hi68"][ok], hi, rtol=1e-9), \
        f"{label}: 68% interval"
    m = ref["modes"][ok]
    assert np.allclose(t["band_lo95"][ok], chi2.ppf(0.025, m) / m, rtol=1e-9) \
        and np.allclose(t["band_hi95"][ok], chi2.ppf(0.975, m) / m, rtol=1e-9), f"{label}: 95% band"
    ck = np.geomspace(ref["k_f"] * 0.5, ref["k_nyquist"] * 1.5, 300)
    assert same_k(t["curve_k"], ck), f"{label}: the curve's k"
    assert np.allclose(t["curve_P"], spectra.linear_pk(ck, z, cd, h), rtol=1e-12, atol=0), f"{label}: the curve's P"
    wk = np.geomspace(1e-3, 10.0, 400)
    assert same_k(t["wide_k"], wk) and np.allclose(t["wide_P"], spectra.linear_pk(wk, z, cd, h), rtol=1e-12, atol=0)
    assert np.allclose(t["wide_P_halofit"], HF.halofit_pk(wk, z, om, ol, h), rtol=1e-3, atol=0)
    assert np.allclose([t["@omega_m"], t["@omega_lambda"], t["@hubble_h"]], [om, ol, h], rtol=0, atol=0)
    g = float(spectra.growth_factor(z, cd))
    assert abs(t["@growth"] / g - 1.0) < 1e-13, (t["@growth"], g)
    return rel


def t_ps_log():
    need_lamina()
    ref, z = reference(PS, "ps", 40)
    t = table(PS, "--estimator", "ps")
    rel = compare(t, ref, z, "ps, 40 bins", PS, "ps")
    assert t["@format"] == "lamina-spectrum-2" and t["@method"] == "ps" and t["@n_grid"] == 32 \
        and t["@grid_bytes"] == 4 and t["@n_bins"] == 40 and t["@redshift"] == 0.5 and t["@window"] == "cell" \
        and t["@cosmology"] == "header+planck2015", t      # HubbleParam is in every header
    print(f"    P within {rel:.1e} of the Python's")


def t_linear_bins():
    need_lamina()
    ref, z = reference(PS, "ps", 0)
    t = table(PS, "--estimator", "ps", "--n-bins", "0", name="lin.h5")
    compare(t, ref, z, "ps, linear bins", PS, "ps")
    assert len(t["edges"]) == int(np.ceil(ref["k_nyquist"] / ref["k_f"])) + 1


def t_odd_double_physical():
    need_lamina()
    ref, z = reference(DT, "dtfe", 25)
    t = table(DT, "--estimator", "dtfe", "--n-bins", "25", name="dt.h5")
    compare(t, ref, z, "dtfe, 27^3 float64 physical", DT, "dtfe")
    assert t["@grid_bytes"] == 8 and t["@n_grid"] == 27


def t_threads():
    """The same table to the last bit on any number of threads, of a float32 and of a float64 grid."""
    need_lamina()
    for snapdir, method in ((PS, "ps"), (DT, "dtfe")):
        one, *more = (table(snapdir, "--estimator", method, "--n-bins", "0", "--threads", k, name=f"threads{k}.h5") for k in (1, 2, 3))
        for t in more:
            assert set(t) == set(one) and all(np.array_equal(one[k], t[k], equal_nan=not isinstance(t[k], str)) for k in one), \
                [k for k in one if not np.array_equal(one[k], t[k])]


def t_known_spectrum():
    """A field built with a KNOWN spectrum: a flat one comes back exactly in every k_f-wide bin, a power law within the
    bin average; the Hermitian-weighted mode count and sum(P modes) / V against the full complex transform's modes in
    the binned range (Parseval there), for an even AND an odd N (the k_z = N/2 plane is self-conjugate for even N
    only); 18 modes in the first bin (6 at k_f, 12 at sqrt(2) k_f); the intervals of a bin of ~137k modes."""
    need_lamina()
    box = 100.0
    for n in (33, 64):
        rng = np.random.default_rng(3)
        white = np.fft.rfftn(rng.normal(size=(n, n, n)))                 # Hermitian-consistent random phases
        kx = 2 * np.pi * np.fft.fftfreq(n, d=box / n)
        kz = 2 * np.pi * np.fft.rfftfreq(n, d=box / n)
        kmag = np.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)

        def field_with(p_of_k):
            amp = np.sqrt(p_of_k(np.where(kmag > 0, kmag, 1.0)) * n ** 6 / box ** 3)
            amp[0, 0, 0] = 0.0
            return np.fft.irfftn(white / np.abs(white) * amp, s=(n, n, n), axes=(0, 1, 2))   # magnitudes set, phases kept
        flat = field_with(lambda k: np.full(k.shape, 0.5))               # delta's rms ~ 0.1-0.4: a density > 0
        d = TMP / f"known{n}" / "snapdir_010"
        write_output(d, "output", 1.0 + flat, 0.0, dtype=np.float64, physical=True, box=box)
        t = table(d, "--estimator", "dtfe", "--n-bins", "0", name=f"known{n}.h5")
        ok = t["modes"] > 0
        assert np.allclose(t["P_raw"][ok], 0.5, rtol=1e-5), (n, t["P_raw"][ok][:5])   # a flat spectrum: every bin exact
        assert abs(t["@k_f"] - 2 * np.pi / box) < 1e-12 and abs(t["@k_nyquist"] - np.pi * n / box) < 1e-12
        assert t["k"][ok][0] > 0 and (np.diff(t["k"][ok]) > 0).all() and t["modes"][ok][0] == 18, (n, t["modes"][:3])
        delta = np.fromfile(d / "output.a_den", dtype=np.float64).reshape(n, n, n) / RHO_BAR - 1.0
        full = np.abs(np.fft.fftn(delta)) ** 2
        kf = np.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kx[None, None, :] ** 2)
        inside = (kf >= t["edges"][0]) & (kf < t["edges"][-1])
        inside[0, 0, 0] = False
        assert t["modes"].sum() == inside.sum(), (n, t["modes"].sum(), inside.sum())
        parseval = full[inside].sum() / float(n) ** 6
        mine = np.nansum(t["P_raw"] * t["modes"]) / box ** 3
        assert abs(mine / parseval - 1.0) < 1e-5, (n, mine, parseval)
    # one bin of every mode in the sphere (n = 64: ~137k): GSL's chi-square inverse gave up on such counts (NaN, an
    # abort); the intervals and band against scipy's
    from scipy.stats import chi2
    t = table(d, "--estimator", "dtfe", "--n-bins", "1", name="one.h5")
    m = float(t["modes"][0])
    assert m > 1e5, m
    want = [t["P"][0] * m / chi2.ppf(0.84, m), t["P"][0] * m / chi2.ppf(0.16, m)]      # from P, window divided out
    assert np.allclose([t["P_lo68"][0], t["P_hi68"][0]], want, rtol=1e-12, atol=0), (t["P_lo68"], t["P_hi68"])
    want = [chi2.ppf(0.025, m) / m, chi2.ppf(0.975, m) / m]
    assert np.allclose([t["band_lo95"][0], t["band_hi95"][0]], want, rtol=1e-12, atol=0), (t["band_lo95"], t["band_hi95"])
    law = field_with(lambda k: 0.5 * (k / 0.1) ** -1.5)                 # n = 64, the loop's last
    d = TMP / "known_law" / "snapdir_010"
    write_output(d, "output", 1.0 + law, 0.0, dtype=np.float64, physical=True, box=box)
    t = table(d, "--estimator", "dtfe", "--n-bins", "20", name="law.h5")
    ok = t["modes"] > 0
    ratio = t["P_raw"][ok] / (0.5 * (t["k"][ok] / 0.1) ** -1.5)
    assert np.abs(ratio - 1.0).max() < 0.15, ratio                      # the bin average of a power law


def t_window():
    """A field averaged over 8^3 cells of a finer one (a cell average, as the a_ grids are): with the cell window
    divided out its P is the fine field's at the same k bins (to the 8-cell discrete box against the continuous one,
    and the little power aliased back near k_Ny), while P_raw falls short near k_Ny / 2 (sinc^2(pi/4) = 0.81 along
    an axis). --no-window keeps P = P_raw; the point values (--raw: the plain .den) have no window."""
    need_lamina()
    from _spectrum_ref import power_spectrum
    n, m, box = 32, 8, 64.0
    nf = n * m
    rng = np.random.default_rng(11)
    kx = 2 * np.pi * np.fft.fftfreq(nf, d=box / nf)
    kz = 2 * np.pi * np.fft.rfftfreq(nf, d=box / nf)
    kmag = np.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    k_ny = np.pi * n / box
    pk = np.where(kmag > 0, (np.maximum(kmag, 1e-9) / 0.3) ** -1.0, 0.0) * np.exp(-(kmag / (1.2 * k_ny)) ** 4)
    white = np.fft.rfftn(rng.standard_normal((nf, nf, nf)))
    fine = np.fft.irfftn(white * np.sqrt(pk), s=(nf, nf, nf))
    fine *= 0.15 / fine.std()
    coarse = fine.reshape(n, m, n, m, n, m).mean(axis=(1, 3, 5))
    d = TMP / "window" / "snapdir_010"
    write_output(d, "output", 1.0 + coarse, 0.0, dtype=np.float64, physical=True, box=box)
    write_output(d, "output", 1.0 + fine[::m, ::m, ::m], 0.0, dtype=np.float64, physical=True, box=box, suffix="den")
    t = table(d, "--estimator", "dtfe", name="win.h5")
    ref = power_spectrum(fine, box, nbins=40, kmax=k_ny)
    assert same_k(t["edges"], ref["edges"]), "edges"
    ok = (t["modes"] > 0) & (t["k"] <= k_ny / 2)
    corr = t["P"][ok] / ref["P"][ok]
    raw = t["P_raw"][ok] / ref["P"][ok]
    assert np.abs(corr - 1).max() < 0.02, corr
    assert raw[-1] < 0.9 and np.abs(corr[-1] - 1) < 0.25 * np.abs(raw[-1] - 1), (raw[-1], corr[-1])
    assert t["@window"] == "cell"
    t2 = table(d, "--estimator", "dtfe", "--no-window", name="win_off.h5")
    assert t2["@window"] == "none" and np.array_equal(t2["P"], t2["P_raw"], equal_nan=True)
    assert np.array_equal(t2["P_raw"], t["P_raw"], equal_nan=True)
    t3 = table(d, "--estimator", "dtfe", "--raw", name="win_raw.h5")
    assert t3["@window"] == "none" and int(t3["@averaged"]) == 0 and np.array_equal(t3["P"], t3["P_raw"], equal_nan=True)
    print(f"    up to k_Ny/2: P / P_fine {corr.min():.4f}..{corr.max():.4f}, P_raw / P_fine down to {raw.min():.3f}")


def t_cosmology():
    """The theory in the snapshot header's cosmology (Omega0, OmegaLambda, HubbleParam): the linear P, the growth and
    Halofit follow it; Omega0 alone gives a flat Omega_Lambda = 1 - Omega0 (Planck 2015's h); no header values:
    Planck 2015 (the 'cosmology' attribute says which). --no-mode-theory leaves the mode averages NaN."""
    need_lamina()
    from dtfelib import FieldSet
    from _spectrum_ref import power_spectrum
    cosmo = {"Omega0": 0.25, "OmegaLambda": 0.75, "HubbleParam": 0.72}
    d = TMP / "cosmo" / "snapdir_020"
    rng = np.random.default_rng(5)
    from scipy.ndimage import gaussian_filter
    f = gaussian_filter(rng.standard_normal((24, 24, 24)), 1.5, mode="wrap")
    rho = np.exp(0.8 * f / f.std())
    write_output(d, "ps_output", rho / rho.mean(), 1.5, cosmo=cosmo)
    t = table(d, "--estimator", "ps", "--n-bins", "11", name="cosmo.h5")   # (an even count puts k_f sqrt 6 on an edge)
    assert t["@cosmology"] == "header", t["@cosmology"]
    fs = FieldSet(d, method="ps")
    ref = power_spectrum(fs.density(units="mean") - 1.0, float(fs.meta.box_mpc), nbins=11)
    compare(t, ref, 1.5, "header cosmology", d, "ps", cosmo=cosmo)
    d2 = TMP / "cosmo_om" / "snapdir_020"
    write_output(d2, "ps_output", rho / rho.mean(), 1.5, cosmo={"Omega0": 0.28})
    t2 = table(d2, "--estimator", "ps", "--n-bins", "12", "--no-mode-theory", name="cosmo_om.h5")
    assert t2["@cosmology"] == "header+planck2015" and t2["@omega_m"] == 0.28 and t2["@omega_lambda"] == 1.0 - 0.28 \
        and t2["@hubble_h"] == 0.6774, (t2["@cosmology"], t2["@omega_lambda"])
    assert np.isnan(t2["P_linear_modes"]).all() and np.isnan(t2["P_halofit_modes"]).all()
    t0 = table(PS, "--estimator", "ps", "--n-bins", "12", name="cosmo_none.h5")
    assert t0["@cosmology"] == "header+planck2015" and t0["@omega_m"] == 0.3089 and t0["@hubble_h"] == 0.6774
    print(f"    Halofit k_sigma {t['@halofit_k_sigma']:.3f} /Mpc, n_eff {t['@halofit_n_eff']:.3f}, "
          f"C {t['@halofit_curvature']:.3f} at z = 1.5 (Omega_m 0.25)")


def t_errors():
    need_lamina()
    p = subprocess.run([str(LAMINA), "spectrum", str(TMP / "nowhere"), "-o", str(TMP / "x.h5")], capture_output=True,
                       text=True)
    assert p.returncode == 1 and "lamina spectrum:" in p.stderr, (p.returncode, p.stderr)
    p = subprocess.run([str(LAMINA), "spectrum", str(PS), "-o", str(TMP / "x.h5"), "--n-bins", "-1"],
                       capture_output=True, text=True)
    assert p.returncode == 2, (p.returncode, p.stderr)
    odd = TMP / "odd" / "snapdir_010"
    write_output(odd, "ps_output", np.ones((8, 8, 8)), 0.0)
    np.ones(8 * 8 * 4, np.float32).tofile(odd / "ps_output.a_den")     # 256 values: no N^3
    p = subprocess.run([str(LAMINA), "spectrum", str(odd), "-o", str(TMP / "x.h5")], capture_output=True, text=True)
    assert p.returncode == 1 and "lamina spectrum:" in p.stderr, (p.returncode, p.stderr)


def t_script():
    need_lamina()
    out = TMP / "fig"
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_pk_compare.py"), "--sim", "TNG50-4-Dark",
                        "--data-root", str(TMP / "data"), "--snaps", "50", "--out", str(out)],
                       capture_output=True, text=True, timeout=300, cwd=REPO)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    npz = sorted(out.glob("pk_*.npz"))
    figs = sorted(f.stem.rsplit("_", 1)[1] for f in out.glob("pk_*.png"))
    assert len(npz) == 1 and figs == ["growth", "ratio", "spectrum"], (p.stdout, list(out.iterdir()))
    a = np.load(npz[0])
    assert sorted(a["methods"].tolist()) == ["dtfe", "ps"], a["methods"]
    from dtfelib import spectra
    assert np.allclose(a["P_linear"], spectra.linear_pk(a["k_linear"], 0.5), rtol=1e-12)
    for m in ("ps", "dtfe"):
        ref, _ = reference(PS, m, 40)
        assert same_k(a[f"{m}_edges"], ref["edges"]) and np.array_equal(a[f"{m}_modes"], ref["modes"])
        ok = ref["modes"] > 0
        assert np.max(np.abs(a[f"{m}_P_raw"][ok] / ref["P"][ok] - 1.0)) < 2e-5
        assert np.all(a[f"{m}_P"][ok] > a[f"{m}_P_raw"][ok])          # the cell window divided out
    ref0, _ = reference(PS0, "ps", 40)
    ok = ref0["modes"] > 0
    assert int(a["ps_ref_snapshot"]) == 0 and abs(float(a["ps_ref_redshift"]) - 3.0) < 1e-12
    t0 = table(PS0, "--estimator", "ps", name="script_ref0.h5")
    assert np.allclose(a["ps_ref_P"][ok], t0["P"][ok], rtol=1e-12)       # the reference panel's P: window divided out
    assert np.max(np.abs(t0["P_raw"][ok] / ref0["P"][ok] - 1.0)) < 2e-5
    for key in ("P_halofit", "ps_P_raw", "ps_P_linear_modes", "ps_P_halofit_modes", "dtfe_P_raw"):
        assert key in a.files, (key, a.files)
    assert "k from" in p.stdout and "32^3 cells" in p.stdout, p.stdout


check("ps: 40 logarithmic bins against the Python's P(k), the window, intervals, linear and Halofit theory", t_ps_log)
check("ps: k_f-wide linear bins (--n-bins 0)", t_linear_bins)
check("dtfe: an odd 27^3 float64 grid of the physical density", t_odd_double_physical)
check("the table does not depend on the number of threads", t_threads)
check("a known spectrum: flat exact per bin, a power law within the bin average, mode count and Parseval against "
      "the full transform, even and odd N", t_known_spectrum)
check("the cell window: a cell-averaged fine field gives back its P; --no-window and point values keep it", t_window)
check("the snapshot header's cosmology (all three, Omega0 alone, none) in the theory; --no-mode-theory", t_cosmology)
check("a missing output or a grid that is not a cube exits 1, a bad --n-bins 2", t_errors)
check("plot_pk_compare draws the tables: figure, npz, the reference snapshot's P", t_script)
raise SystemExit(summary())
