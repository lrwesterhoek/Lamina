"""plot_DTFE.py's numbers as it computed them before 'lamina slices' (its process_snapshot's field loading and the
plot functions' slice extraction and shear magnitude, unchanged): the reference tests/py_lamina_slices_test.py checks
lamina against."""

import numpy as np
from scipy.ndimage import gaussian_filter

from dtfelib import FieldSet
from dtfelib.gridtools import extract_2d_slice as extract_slice


def shear_magnitude(shear_field):
    """plot_shear's magnitude of the 5-component shear (Szz = -(Sxx + Syy)), in the grid's precision."""
    σ_xx = shear_field[..., 0]
    σ_xy = shear_field[..., 1]
    σ_xz = shear_field[..., 2]
    σ_yy = shear_field[..., 3]
    σ_yz = shear_field[..., 4]
    σ_zz = -(σ_xx + σ_yy)
    return np.sqrt(σ_xx**2 + σ_yy**2 + σ_zz**2 + 2*(σ_xy**2 + σ_xz**2 + σ_yz**2))


def maps(snapdir, method="auto", smooth=0.0, mean_field=True, raw=False, prefix=None):
    """{name: [slice 0, slice 1, slice 2]} of what plot_DTFE drew (density, velocity (n, n, 3), velocity_weight,
    divergence, shear magnitude), as process_snapshot loaded the fields."""
    fs = FieldSet(snapdir, method=method, averaged=not raw, prefix=prefix)
    fields = {}
    if fs.has('density'):
        dens = fs.density(units='mean')
        if smooth > 0:
            dens = gaussian_filter(dens, sigma=smooth, mode='wrap')
        fields['density'] = dens
    if fs.has('velocity'):
        fields['velocity'] = fs.load('velocity')
        weighting, why = fs.velocity_weighting
        if weighting == "mass" and fs.has('density'):
            fields['velocity_weight'] = fs.density(units='mean')
    if fs.has('divergence', mean_field=mean_field):
        fields['divergence'] = fs.load('divergence', mean_field=mean_field)
    if fs.has('shear', mean_field=mean_field):
        fields['shear'] = shear_magnitude(fs.load('shear', mean_field=mean_field))
    out = {}
    for name, f in fields.items():
        out[name] = [np.array(extract_slice(f, d)) for d in (0, 1, 2)]
    return out, fs
