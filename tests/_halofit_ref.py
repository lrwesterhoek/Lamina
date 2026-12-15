"""An independent Halofit (Takahashi et al. 2012, arXiv:1208.2701, appendix eqs. A4-A13; w = -1) in numpy and scipy,
on dtfelib.spectra's linear spectrum: the reference tests/py_lamina_spectrum_test.py checks lamina's halofit_pk
against. Independent of src/analysis/theory.cc in how it gets there: sigma(R) by Simpson's rule on its own k grid,
k_sigma by Brent's method, n_eff and C by finite differences of ln sigma^2 in ln R (theory.cc: trapezoids and the
analytic Gaussian moments)."""

from __future__ import annotations

import numpy as np
from scipy.integrate import simpson
from scipy.optimize import brentq

from dtfelib import spectra


def _cosmo_dict(omega_m=0.3089, omega_l=0.6911):
    from dtfelib import config
    return dict(config.COSMOLOGY, Omega_m=omega_m, Omega_Lambda=omega_l)


def scale(z: float, omega_m=0.3089, omega_l=0.6911, h=0.6774):
    """(k_sigma [1/Mpc], n_eff, C) of the linear spectrum at z."""
    c = _cosmo_dict(omega_m, omega_l)
    k = np.geomspace(1e-5, 1e3, 40001)
    lnk = np.log(k)
    d2 = spectra.linear_pk(k, z, c, h) * k ** 3 / (2.0 * np.pi ** 2)

    def ln_s2(ln_r):
        return np.log(simpson(d2 * np.exp(-(k * np.exp(ln_r)) ** 2), x=lnk))

    ln_r = brentq(ln_s2, np.log(1e-2), np.log(10 ** 3.5), xtol=1e-13)
    e = 1e-3
    f0, fp, fm = ln_s2(ln_r), ln_s2(ln_r + e), ln_s2(ln_r - e)
    d1 = (fp - fm) / (2 * e)
    dd = (fp - 2 * f0 + fm) / (e * e)
    return float(np.exp(-ln_r)), float(-3.0 - d1), float(-dd)


def halofit_pk(k_mpc, z: float, omega_m=0.3089, omega_l=0.6911, h=0.6774):
    """The nonlinear P(k, z) [Mpc^3] at k [1/Mpc]."""
    k = np.asarray(k_mpc, dtype=np.float64)
    c = _cosmo_dict(omega_m, omega_l)
    pl = spectra.linear_pk(k, z, c, h)
    ks, n, C = scale(z, omega_m, omega_l, h)
    e2 = omega_m * (1 + z) ** 3 + (1 - omega_m - omega_l) * (1 + z) ** 2 + omega_l
    om, ov = omega_m * (1 + z) ** 3 / e2, omega_l / e2
    an = 10 ** (1.5222 + 2.8553 * n + 2.3706 * n ** 2 + 0.9903 * n ** 3 + 0.2250 * n ** 4 - 0.6038 * C)
    bn = 10 ** (-0.5642 + 0.5864 * n + 0.5716 * n ** 2 - 1.5474 * C)
    cn = 10 ** (0.3698 + 2.0404 * n + 0.8161 * n ** 2 + 0.5869 * C)
    gn = 0.1971 - 0.0843 * n + 0.8460 * C
    alpha = abs(6.0835 + 1.3373 * n - 0.1959 * n ** 2 - 5.5274 * C)
    beta = 2.0379 - 0.7354 * n + 0.3157 * n ** 2 + 1.2490 * n ** 3 + 0.3980 * n ** 4 - 0.1682 * C
    nu = 10 ** (5.2105 + 3.6902 * n)
    frac = ov / (1 - om)                       # flat: 1, the paper's f(Omega_m) of a cosmological constant
    f1 = frac * om ** -0.0307 + (1 - frac) * om ** -0.0732
    f2 = frac * om ** -0.0585 + (1 - frac) * om ** -0.1423
    f3 = frac * om ** 0.0743 + (1 - frac) * om ** 0.0725
    dl = pl * k ** 3 / (2 * np.pi ** 2)
    y = k / ks
    dq = dl * (1 + dl) ** beta / (1 + alpha * dl) * np.exp(-(y / 4 + y ** 2 / 8))
    dh = an * y ** (3 * f1) / (1 + bn * y ** f2 + (f3 * cn * y) ** (3 - gn)) / (1 + nu / y ** 2)
    return (dq + dh) * 2 * np.pi ** 2 / k ** 3
