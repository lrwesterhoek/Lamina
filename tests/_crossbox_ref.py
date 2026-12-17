"""What plot_void_crossbox computed in Python before 'lamina population --shape-boot/--grf' (median_ci, grf_shapes,
unchanged): the reference tests/py_lamina_population_test.py checks lamina's numbers against, and the stand-in the
figure tests build their worker results with."""

import numpy as np

SHAPE_CI = (16, 84)


def median_ci(x, n_boot=200, seed=0):
    """(median, lo, hi) of x with the bootstrap SHAPE_CI interval of the median; NaNs for an empty x."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        return np.full(3, np.nan)
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, x.size, size=(max(int(n_boot), 1), x.size))], axis=1)
    lo, hi = np.percentile(meds, SHAPE_CI)
    return np.array([np.median(x), lo, hi])


def grf_shapes(delta_min, z, sigma_mpc):
    """The Gaussian-random-field expectation of the e, p percentiles (16/50/84) of minima of the depths 'delta_min'
    at z (theory.minima_shape_percentiles at nu = -delta_min / sigma_0(z), gamma of the linear spectrum smoothed
    with sigma_mpc): (e_pct, p_pct), NaN without a redshift."""
    from dtfelib import theory
    if not np.isfinite(z):
        return np.full(3, np.nan), np.full(3, np.nan)
    s0 = theory.spectral_moments(sigma_mpc, float(z))[0]
    q = theory.minima_shape_percentiles(-np.asarray(delta_min, float) / s0, theory.bbks_gamma(sigma_mpc)[0])
    return q["e"], q["p"]


