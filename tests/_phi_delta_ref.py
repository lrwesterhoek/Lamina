"""The numbers plot_phi_delta computed in Python before 'lamina phi-voids' (the reference its test compares with):
match_statistics, null_statistics, stacked_profiles and significant_radius as the script had them, with the grid,
the match radius, the null draws and the profile's radii set by the caller (module globals)."""

import numpy as np
import scipy.fft as sfft

FIELD_RESOLUTION = 512
CELL_SIZE = 1.0
MATCH_DIST_CELLS = 11.0
NULL_DRAWS = 1000
PROFILE_RMAX_MPC = 20.0
PROFILE_NBINS = 30


def match_statistics(phi_coords, void_tree, n_voids):
    dist_cells, idx = void_tree.query(phi_coords, k=1)
    matched = dist_cells <= MATCH_DIST_CELLS
    return {
        'distances_cells': dist_cells,
        'void_index': idx,
        'matched': matched,
        'match_fraction': float(np.mean(matched)) if len(matched) else 0.0,
        'completeness': float(len(np.unique(idx[matched])) / n_voids)
        if n_voids else 0.0,
        'median_sep_mpc': float(np.median(dist_cells) * CELL_SIZE)
        if len(dist_cells) else np.nan,
    }


def null_statistics(n_phi, void_tree, rng):
    pts = rng.uniform(0, FIELD_RESOLUTION, size=(NULL_DRAWS * n_phi, 3))
    d, _ = void_tree.query(pts, k=1)
    d = d.reshape(NULL_DRAWS, n_phi)
    fractions = np.mean(d <= MATCH_DIST_CELLS, axis=1)
    medians_mpc = np.median(d, axis=1) * CELL_SIZE
    lo_f, hi_f = np.percentile(fractions, [2.5, 97.5])
    lo_m, hi_m = np.percentile(medians_mpc, [2.5, 97.5])
    return {'frac_lo': lo_f, 'frac_hi': hi_f, 'med_lo': lo_m, 'med_hi': hi_m,
            'fractions': fractions, 'medians_mpc': medians_mpc}


def _tophat_window(k_times_r):
    x = k_times_r
    out = np.ones_like(x)
    nz = x > 1e-6
    xs = x[nz]
    out[nz] = 3.0 * (np.sin(xs) - xs * np.cos(xs)) / xs ** 3
    return out


def stacked_profiles(delta, phi_coords, rng):
    n = delta.shape[0]
    radii_mpc = np.linspace(PROFILE_RMAX_MPC / PROFILE_NBINS,
                            PROFILE_RMAX_MPC, PROFILE_NBINS)
    radii_cells = radii_mpc / CELL_SIZE

    kx = (2 * np.pi * np.fft.fftfreq(n)).astype(np.float32)[:, None, None]
    ky = (2 * np.pi * np.fft.fftfreq(n)).astype(np.float32)[None, :, None]
    kz = (2 * np.pi * np.fft.rfftfreq(n)).astype(np.float32)[None, None, :]
    kmag = np.sqrt(kx * kx + ky * ky + kz * kz)
    fk = sfft.rfftn(delta.astype(np.float32, copy=False), workers=-1)

    n_phi = len(phi_coords)
    pc = np.asarray(phi_coords, dtype=int) % n
    null_idx = rng.integers(0, n, size=(NULL_DRAWS, n_phi, 3))

    sphere_data = np.empty(PROFILE_NBINS)
    sphere_null = np.empty((PROFILE_NBINS, NULL_DRAWS))
    for j, R in enumerate(radii_cells):
        field = sfft.irfftn(fk * _tophat_window(kmag * R), s=delta.shape,
                            workers=-1)
        sphere_data[j] = float(np.mean(
            field[pc[:, 0], pc[:, 1], pc[:, 2]]))
        sphere_null[j] = field[null_idx[..., 0], null_idx[..., 1],
                               null_idx[..., 2]].mean(axis=1)
        del field

    vol = radii_cells ** 3
    def to_shells(spheres):
        shells = np.empty_like(spheres)
        shells[0] = spheres[0]
        dv = vol[1:] - vol[:-1]
        if spheres.ndim == 2:
            shells[1:] = (vol[1:, None] * spheres[1:]
                          - vol[:-1, None] * spheres[:-1]) / dv[:, None]
        else:
            shells[1:] = (vol[1:] * spheres[1:]
                          - vol[:-1] * spheres[:-1]) / dv
        return shells

    shell_data = to_shells(sphere_data)
    shell_null = to_shells(sphere_null)
    lo = np.percentile(shell_null, 2.5, axis=1)
    hi = np.percentile(shell_null, 97.5, axis=1)
    return radii_mpc, shell_data, lo, hi


def significant_radius(radii_mpc, profile, lo):
    below = profile < lo
    if not below[0]:
        return np.nan
    k = 0
    while k + 1 < len(below) and below[k + 1]:
        k += 1
    return float(radii_mpc[k])
