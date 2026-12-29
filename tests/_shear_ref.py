"""The middle slices' shear magnitude and triaxiality as plot_shear_triaxial computed them before 'lamina shear'
(its tensor helpers and compute_snapshot_slices, unchanged): the reference tests/py_lamina_shear_test.py checks
lamina's table against."""

import numpy as np

from dtfelib import config
from dtfelib import gridtools as dtfe

smooth_components = dtfe.smooth_components     # per component, dtfe.smooth_field (periodic); sigma <= 0: as is


def shear_tensor_slice_from_5comp(velShear_field, slice_dim, index=None):
    comp = [dtfe.extract_2d_slice(velShear_field[..., c], slice_dim, index)
            for c in range(5)]
    Sxx, Sxy, Sxz, Syy, Syz = comp
    Szz = -(Sxx + Syy)
    sh = Sxx.shape
    S = np.zeros(sh + (3, 3), dtype=velShear_field.dtype)
    S[..., 0, 0] = Sxx
    S[..., 0, 1] = S[..., 1, 0] = Sxy
    S[..., 0, 2] = S[..., 2, 0] = Sxz
    S[..., 1, 1] = Syy
    S[..., 1, 2] = S[..., 2, 1] = Syz
    S[..., 2, 2] = Szz
    return S


def shear_tensor_slice_from_grad9(velGrad_field, slice_dim, index=None):
    comp = [dtfe.extract_2d_slice(velGrad_field[..., c], slice_dim, index)
            for c in range(9)]
    sh = comp[0].shape
    G = np.zeros(sh + (3, 3), dtype=velGrad_field.dtype)
    for c in range(9):
        G[..., c // 3, c % 3] = comp[c]
    S = 0.5 * (G + np.swapaxes(G, -2, -1))
    tr = np.trace(S, axis1=-2, axis2=-1) / 3.0
    for d in range(3):
        S[..., d, d] -= tr
    return S


def triaxiality_from_eigenvalues(evals):
    s1, s2, s3 = evals[..., 2], evals[..., 1], evals[..., 0]
    den = s1 - s3
    T = np.zeros_like(den)
    ok = np.abs(den) > 1e-12
    T[ok] = (s1[ok] - s2[ok]) / den[ok]
    return T


def compute_snapshot_slices(fs, mean_field=True):
    if mean_field and fs.method == 'ps':
        # the shear of the mean flow (module docstring): the 5 components, which is all the tensor needs and
        # less memory than the 9-component gradient
        if not fs.has('shear', mean_field=True):
            print("  No velocity grid to derive the mean-field shear from (--ps-gradient stored reads the PS grids)")
            return None
        print("  Computing the mean-field velocity shear from the velocity grid (FFT)")
        field = fs.load('shear', mean_field=True)
        tensor_slice = shear_tensor_slice_from_5comp
        source = '5-component shear, mean field (FFT of the PS velocity grid)'
    elif fs.has('gradient'):
        print("  Loading 9-component velocity gradient field")
        field = fs.load('gradient')
        tensor_slice = shear_tensor_slice_from_grad9
        source = '9-component gradient'
    elif fs.has('shear'):
        print("  Loading 5-component velocity shear field")
        field = fs.load('shear')
        tensor_slice = shear_tensor_slice_from_5comp
        source = '5-component shear'
    else:
        print("  No velocity shear/gradient fields found")
        return None

    # u-units -> peculiar km/s/Mpc is applied centrally by FieldSet.load()
    # (dtfelib.io._VELOCITY_SCALE_EXP) -- no per-script correction needed.

    def plane_products(smoothed_field):
        planes = {}
        for slice_dim in (0, 1, 2):
            S = tensor_slice(smoothed_field, slice_dim)
            magnitude = np.sqrt(np.sum(S ** 2, axis=(-2, -1)))
            evals = np.linalg.eigvalsh(
                S.reshape(-1, 3, 3)).reshape(S.shape[:2] + (3,))
            planes[slice_dim] = {
                'magnitude': magnitude,
                'triaxiality': triaxiality_from_eigenvalues(evals),
            }
        return planes

    out = {'source': source}

    print(f"  Smoothing components for statistics "
          f"(sigma = {config.SMOOTHING_SIGMA_CELLS} cells)")
    out['stats_planes'] = plane_products(smooth_components(field, config.SMOOTHING_SIGMA_CELLS))

    if config.SHEAR_MAPS_SIGMA == config.SMOOTHING_SIGMA_CELLS:
        out['map_planes'] = out['stats_planes']
    else:
        print(f"  Smoothing components for maps (sigma = {config.SHEAR_MAPS_SIGMA} cells)")
        out['map_planes'] = plane_products(smooth_components(field, config.SHEAR_MAPS_SIGMA))
    return out
