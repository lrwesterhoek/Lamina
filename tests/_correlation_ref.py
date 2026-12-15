"""The marked correlations as plot_marked_correlation_BBKS computed them before 'lamina correlation' (R3): the
reference tests/py_lamina_correlation_test.py checks the tool against, kept here as it was (numpy, scipy)."""

import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d

BOX_SIZE = None          # set by the caller: the box, Mpc
R_MAX = None             # the largest separation (config.correlation_max_sep())
N_EVAL = 60
MIN_PAIRS = 20
N_PERM = 1000
BAND_LO, BAND_HI = 2.5, 97.5
PERM_BLOCK = 100
SMOOTH_SIGMA_EVAL = 2.0


class _Config:
    @staticmethod
    def correlation_max_sep():
        return R_MAX


config = _Config()


def void_sample(cat):
    bbks = np.asarray(cat['bbks_params'], dtype=float)
    e, p = bbks[:, 0], bbks[:, 1]
    valid = np.isfinite(e) & np.isfinite(p) & (e >= 0) & (np.abs(p) <= e)

    pos = np.asarray(cat['positions_mpc'], dtype=float)[valid]
    evals = np.asarray(cat['eigenvalues'], dtype=float)[valid]
    evecs = np.asarray(cat['eigenvectors'], dtype=float)[valid]
    e, p = e[valid], p[valid]

    idx = np.argmin(np.abs(evals), axis=1)
    major = evecs[np.arange(len(evecs)), :, idx]
    major /= np.linalg.norm(major, axis=1, keepdims=True)

    return pos, e, p, major


def pair_geometry(pos):
    n = len(pos)
    ii, jj = np.triu_indices(n, k=1)
    d = pos[jj] - pos[ii]
    d -= BOX_SIZE * np.round(d / BOX_SIZE)
    return ii, jj, np.linalg.norm(d, axis=1)


def build_windows(dist):
    r_max = config.correlation_max_sep()
    r_eval = np.linspace(0.0, r_max, N_EVAL)
    w0 = r_max / 8.0
    members, counts = [], []
    for r in r_eval:
        w = w0 * (1.0 + r / r_max)
        sel = np.where((dist >= max(0.0, r - w / 2)) &
                       (dist <= min(r_max, r + w / 2)))[0]
        members.append(sel)
        counts.append(len(sel))
    return r_eval, members, np.array(counts)


def pearson_curves(mark_rows, ii, jj, members):
    B = mark_rows.shape[0]
    out = np.full((B, len(members)), np.nan)
    for k, idx in enumerate(members):
        if len(idx) < MIN_PAIRS:
            continue
        mi = mark_rows[:, ii[idx]]
        mj = mark_rows[:, jj[idx]]
        mi = mi - mi.mean(axis=1, keepdims=True)
        mj = mj - mj.mean(axis=1, keepdims=True)
        si = mi.std(axis=1)
        sj = mj.std(axis=1)
        cov = (mi * mj).mean(axis=1)
        ok = (si > 1e-10) & (sj > 1e-10)
        out[ok, k] = np.clip(cov[ok] / (si[ok] * sj[ok]), -1.0, 1.0)
    return out


def mcf_curves(mark_rows, ii, jj, members):
    B = mark_rows.shape[0]
    out = np.full((B, len(members)), np.nan)
    mbar2 = mark_rows.mean(axis=1) ** 2
    for k, idx in enumerate(members):
        if len(idx) < MIN_PAIRS:
            continue
        prod = (mark_rows[:, ii[idx]] * mark_rows[:, jj[idx]]).mean(axis=1)
        out[:, k] = prod / mbar2
    return out


def alignment_curves(perm_rows, A, ii, jj, members):
    B = perm_rows.shape[0]
    out = np.full((B, len(members)), np.nan)
    for k, idx in enumerate(members):
        if len(idx) < MIN_PAIRS:
            continue
        a = A[perm_rows[:, ii[idx]], perm_rows[:, jj[idx]]]
        out[:, k] = 2.0 * a.mean(axis=1) - 1.0
    return out


def smooth_rows(rows):
    valid = np.isfinite(rows)
    vals = np.where(valid, rows, 0.0)
    num = gaussian_filter1d(vals, SMOOTH_SIGMA_EVAL, axis=1, mode='nearest')
    den = gaussian_filter1d(valid.astype(float), SMOOTH_SIGMA_EVAL,
                            axis=1, mode='nearest')
    with np.errstate(invalid='ignore', divide='ignore'):
        sm = num / den
    sm[~valid] = np.nan
    return sm


def curve_with_band(estimator, data_rows, perm_source, ii, jj, members):
    curve = smooth_rows(estimator(data_rows, ii, jj, members))[0]

    perm_curves = []
    for b0 in range(0, N_PERM, PERM_BLOCK):
        block = perm_source(b0, min(b0 + PERM_BLOCK, N_PERM))
        perm_curves.append(smooth_rows(estimator(block, ii, jj, members)))
    perm_curves = np.vstack(perm_curves)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo = np.nanpercentile(perm_curves, BAND_LO, axis=0)
        hi = np.nanpercentile(perm_curves, BAND_HI, axis=0)
    return curve, lo, hi
