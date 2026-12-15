"""The P(k) the Python computed before 'lamina spectrum' (dtfelib.spectra.power_spectrum, unchanged), and
plot_pk_compare's chi2_interval: the reference tests/py_lamina_spectrum_test.py checks lamina's table against."""

from __future__ import annotations

import numpy as np

from dtfelib._fft import rfftn as _rfftn
from dtfelib._threads import map_chunks


def power_spectrum(delta, box_mpc: float, nbins: int | None = None, kmax: float | None = None) -> dict:
    """P(k) of the cubic grid 'delta' (N,N,N) in a periodic box of 'box_mpc': {'k' [1/Mpc], 'P' [Mpc^3], 'modes'
    (Hermitian-weighted count), 'edges', 'k_f', 'k_nyquist', 'box_mpc', 'n'}. Linear bins of k_f up to 'kmax'
    (default k_Ny) or, with 'nbins', that many logarithmic bins from k_f to kmax."""
    d = np.asarray(delta)
    n = d.shape[0]
    if d.ndim != 3 or d.shape != (n, n, n):
        raise ValueError(f"power_spectrum wants a cubic (N,N,N) grid, got {d.shape}")
    box = float(box_mpc)
    vol = box ** 3
    k_f = 2.0 * np.pi / box
    k_ny = np.pi * n / box
    kmax = float(kmax) if kmax is not None else k_ny
    dk = _rfftn(d.astype(np.float32, copy=False))
    p3 = (dk.real.astype(np.float64) ** 2 + dk.imag.astype(np.float64) ** 2) * (vol / float(n) ** 6)
    del dk
    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=box / n)
    kz = 2.0 * np.pi * np.fft.rfftfreq(n, d=box / n)
    kmag = np.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    w = np.full(kz.shape, 2.0)                      # a stored half-cube mode stands for its conjugate too ...
    w[0] = 1.0                                      # ... except on the self-conjugate planes
    if n % 2 == 0:
        w[-1] = 1.0
    weights = np.broadcast_to(w[None, None, :], kmag.shape).copy()
    weights[0, 0, 0] = 0.0                          # k = 0: the mean, not a mode of the fluctuations
    if nbins is None:
        edges = k_f * (np.arange(0, int(np.ceil(kmax / k_f)) + 1) + 0.5)
    else:
        edges = np.geomspace(k_f * 0.5, kmax, int(nbins) + 1)
    kflat = kmag.ravel()
    which = np.empty(kflat.size, dtype=np.intp)

    def _bins(lo, hi):
        which[lo:hi] = np.digitize(kflat[lo:hi], edges)

    map_chunks(kflat.size, _bins)
    which -= 1
    ok = (which >= 0) & (which < len(edges) - 1)
    wf, pf, kf = weights.ravel()[ok], p3.ravel()[ok], kmag.ravel()[ok]
    idx = which[ok]
    modes = np.bincount(idx, weights=wf, minlength=len(edges) - 1)
    psum = np.bincount(idx, weights=wf * pf, minlength=len(edges) - 1)
    ksum = np.bincount(idx, weights=wf * kf, minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(modes > 0, psum / modes, np.nan)
        k = np.where(modes > 0, ksum / modes, np.nan)
    return {"k": k, "P": P, "modes": modes, "edges": edges, "k_f": k_f, "k_nyquist": k_ny,
            "box_mpc": box, "n": int(n)}


def chi2_interval(P, modes, lo=0.16, hi=0.84):
    """P M / chi2.ppf(lo, M)."""
    from scipy.stats import chi2
    m = np.asarray(modes, dtype=np.float64)
    return P * m / chi2.ppf(hi, m), P * m / chi2.ppf(lo, m)
