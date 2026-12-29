"""The linear-theory P(k) of the simulation's cosmology (theory.py's spectrum; a grid's P(k) is 'lamina spectrum'). h-free
like the rest of the code: k in 1/Mpc, P in Mpc^3. linear_pk = A k^n_s T(k)^2 D(z)^2 with the Eisenstein & Hu (1998)
no-wiggle T(k), A from sigma_8, D the exact growth."""

from __future__ import annotations

import numpy as np

# the same for every IllustrisTNG run (Planck 2015)
HUBBLE_H = 0.6774
COSMOLOGY = {
    'H0': 67.74,
    'Omega_m': 0.3089,
    'Omega_Lambda': 0.6911,
    'Omega_b': 0.0486,
    'sigma8': 0.8159,
    'n_s': 0.9667,
}
_COSMO = dict(COSMOLOGY)
_trapz = getattr(np, "trapezoid", None) or np.trapz          # NumPy 1.26 (Ubuntu's python3-numpy) has only trapz
_H = HUBBLE_H
T_CMB = 2.7255


# ---------------------------------------------------------------- linear theory

def _e_of_a(a: float, om: float, ol: float) -> float:
    """H(a) / H0 for flat-ish LambdaCDM with the curvature term of 1 - om - ol."""
    return np.sqrt(om / a ** 3 + ol + (1.0 - om - ol) / a ** 2)


def _growth_raw(a: float, om: float, ol: float) -> float:
    """H(a) integral_0^a da' / (a' H(a'))^3, proportional to D(a) (exact for LambdaCDM with the cosmological constant)."""
    x = np.linspace(1e-8, a, 4000)
    f = 1.0 / (x * _e_of_a(x, om, ol)) ** 3
    return _e_of_a(a, om, ol) * _trapz(f, x)


def growth_factor(z, cosmo: dict | None = None) -> np.ndarray:
    """D(z), the linear growth factor normalised to D(z=0) = 1."""
    c = cosmo or _COSMO
    om, ol = c["Omega_m"], c["Omega_Lambda"]
    zz = np.atleast_1d(np.asarray(z, dtype=np.float64))
    d0 = _growth_raw(1.0, om, ol)
    out = np.array([_growth_raw(1.0 / (1.0 + v), om, ol) / d0 for v in zz])
    return out if np.ndim(z) else out[0]


def growth_rate(z, cosmo: dict | None = None) -> float:
    """f(z) = dlnD / dlna of that D: dlnE / dlna + (a / (a E)^3) / the integral."""
    c = cosmo or _COSMO
    om, ol, a = c["Omega_m"], c["Omega_Lambda"], 1.0 / (1.0 + float(z))
    e2 = _e_of_a(a, om, ol) ** 2
    return (1.0 / (a ** 2 * _growth_raw(a, om, ol)) - 1.5 * om / a ** 3 - (1.0 - om - ol) / a ** 2) / e2


def get_cosmology_params(z, H0=67.74, Omega_m0=0.3089, Omega_Lambda0=0.6911) -> dict:
    """a, H(z) [km/s/Mpc], Omega_m(z), f = dlnD / dlna and linear theory's slope of the divergence against the contrast."""
    a_scale = 1.0 / (1.0 + z)
    e2 = Omega_m0 * (1 + z)**3 + Omega_Lambda0
    H_z = H0 * np.sqrt(e2)
    f_growth = growth_rate(z, {"Omega_m": Omega_m0, "Omega_Lambda": Omega_Lambda0})
    return {'a': a_scale, 'H_z': H_z, 'Omega_m_z': Omega_m0 * (1 + z)**3 / e2, 'f_growth': f_growth,
            'slope_theory': -a_scale * H_z * f_growth}


def transfer_eh98(k_mpc, cosmo: dict | None = None, h: float = _H, t_cmb: float = T_CMB) -> np.ndarray:
    """Eisenstein & Hu (1998) no-wiggle transfer function T(k), k in 1/Mpc (h-free): the sound horizon (eq 26) and
    alpha_Gamma (eq 31) enter Gamma_eff (eq 30) with k s in 1/Mpc x Mpc; only q (eq 28) is written with k in h/Mpc."""
    c = cosmo or _COSMO
    om, ob = c["Omega_m"], c["Omega_b"]
    omh2, obh2 = om * h * h, ob * h * h
    theta = t_cmb / 2.7
    k = np.asarray(k_mpc, dtype=np.float64)                               # 1 / Mpc
    kh = k / h                                                            # h / Mpc: eq 28's q only
    s = 44.5 * np.log(9.83 / omh2) / np.sqrt(1.0 + 10.0 * obh2 ** 0.75)   # Mpc
    alpha = 1.0 - 0.328 * np.log(431.0 * omh2) * ob / om + 0.38 * np.log(22.3 * omh2) * (ob / om) ** 2
    gamma_eff = om * h * (alpha + (1.0 - alpha) / (1.0 + (0.43 * k * s) ** 4))     # eq 30: k [1/Mpc] s [Mpc]
    q = kh * theta ** 2 / gamma_eff
    l0 = np.log(2.0 * np.e + 1.8 * q)
    c0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return l0 / (l0 + c0 * q * q)


def _tophat(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.ones_like(x)
    nz = x > 1e-6
    out[nz] = 3.0 * (np.sin(x[nz]) - x[nz] * np.cos(x[nz])) / x[nz] ** 3
    return out


def sigma_r(pk_fn, r_mpc: float) -> float:
    """sigma(R) = sqrt( integral P(k) W^2(kR) k^2 dk / (2 pi^2) ) with a top-hat W, R in Mpc, from a
    callable P(k) [Mpc^3] of k [1/Mpc]; integrated in ln k over 1e-5 .. 1e3 / Mpc."""
    k = np.geomspace(1e-5, 1e3, 20000)
    integrand = pk_fn(k) * _tophat(k * r_mpc) ** 2 * k ** 3 / (2.0 * np.pi ** 2)
    return float(np.sqrt(_trapz(integrand, np.log(k))))


def linear_amplitude(cosmo: dict | None = None, h: float = _H) -> float:
    """A in P_lin(k, z = 0) = A k^n_s T(k)^2 [Mpc^3], fixed by sigma_8 at R = 8/h Mpc."""
    c = cosmo or _COSMO
    unnorm = lambda k: k ** c["n_s"] * transfer_eh98(k, c, h) ** 2       # noqa: E731
    return (c["sigma8"] / sigma_r(unnorm, 8.0 / h)) ** 2


def linear_pk(k_mpc, z: float = 0.0, cosmo: dict | None = None, h: float = _H) -> np.ndarray:
    """The linear-theory P(k) [Mpc^3] at redshift z for k [1/Mpc]: A k^n_s T(k)^2 D(z)^2."""
    c = cosmo or _COSMO
    k = np.asarray(k_mpc, dtype=np.float64)
    return linear_amplitude(c, h) * k ** c["n_s"] * transfer_eh98(k, c, h) ** 2 * float(growth_factor(z, c)) ** 2
