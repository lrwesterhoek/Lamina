"""The old Python analysis's grid utilities (smoothing, slices, minima, shape parameters, one plane of the mean-field
derivatives, contour levels) beside dtfelib.fields' own functions, which this module hands on.
Import as `from dtfelib import gridtools as dtfe`."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import (gaussian_filter, gaussian_filter1d, maximum_filter, maximum_filter1d, minimum_filter,
                           minimum_filter1d)

from ._threads import THREAD_MIN as _THREAD_MIN, THREADS as _THREADS
from .fields import *  # noqa: F401,F403
from .fields import MEAN_FIELD_NAMES, _velgrad_terms, _wavenumbers

# The separable filters below run slab-threaded (scipy's ndimage filters are single-threaded). Each 1-D pass is
# split into slabs along ANOTHER axis, so every filtered line is the same float computation as scipy's own pass,
# in scipy's order (axis 0, 1, 2) and intermediate dtype: bit-identical to gaussian_filter / minimum_filter.
# Fields below _THREAD_MIN elements keep the plain call.


def _separable_threaded(fn1d, field, args, kwargs):
    """scipy's separable filter (fn1d along axis 0, then 1, ...; the output's dtype = the input's, as scipy keeps
    it), each 1-D pass threaded over slabs along another axis."""
    field = np.asarray(field)
    out = np.empty(field.shape, dtype=field.dtype)
    src = field
    with ThreadPoolExecutor(_THREADS) as ex:
        for ax in range(field.ndim):
            split = 1 if ax == 0 else 0                   # slabs along an axis this pass does not filter
            n = field.shape[split]
            edges = np.linspace(0, n, min(_THREADS, n) + 1).astype(int)

            def one(lo_hi, ax=ax, split=split, src=src):
                sl = [slice(None)] * field.ndim
                sl[split] = slice(*lo_hi)
                sl = tuple(sl)
                fn1d(src[sl], *args, axis=ax, output=out[sl], **kwargs)

            list(ex.map(one, [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]))
            src = out                                      # in place from the second pass on, as scipy does
    return out


def calculate_density_contrast(density_field):
    mean_density = np.mean(density_field)
    if mean_density == 0:
        return density_field
    return (density_field - mean_density) / mean_density


def extract_2d_slice(field, slice_dim=2, slice_index=None):
    if slice_index is None:
        slice_index = field.shape[slice_dim] // 2

    if slice_dim == 0:
        return field[slice_index, :, :]
    elif slice_dim == 1:
        return field[:, slice_index, :]
    elif slice_dim == 2:
        return field[:, :, slice_index]
    else:
        raise ValueError("slice_dim must be 0, 1, or 2")


def block_mean_slice(a, step, weight=None):
    """Block means of a 2D slice over step x step cells (edge blocks hold the remainder) and each block's centre in
    cell units. weight: the WEIGHTED mean sum w a / sum w (plain mean where the weights sum to 0).
    Returns (mean, centres along axis 0, centres along axis 1)."""
    a = np.asarray(a, dtype=np.float64)
    step = max(int(step), 1)
    starts = [np.arange(0, n, step) for n in a.shape]
    def bsum(x):
        return np.add.reduceat(np.add.reduceat(x, starts[0], axis=0), starts[1], axis=1)
    count = np.outer(np.diff(np.append(starts[0], a.shape[0])), np.diff(np.append(starts[1], a.shape[1])))
    mean = bsum(a) / count
    if weight is not None:
        w = np.asarray(weight, dtype=np.float64)
        ws = bsum(w)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(ws > 0, bsum(w * a) / ws, mean)
    centres = [s + 0.5 * np.diff(np.append(s, n)) for s, n in zip(starts, a.shape)]
    return mean, centres[0], centres[1]


def extract_velocity_slice(velocity_field, slice_dim=2):
    idx = velocity_field.shape[slice_dim] // 2

    if slice_dim == 0:
        slice_data = velocity_field[idx, :, :]
        U, V = slice_data[..., 1], slice_data[..., 2]
    elif slice_dim == 1:
        slice_data = velocity_field[:, idx, :]
        U, V = slice_data[..., 0], slice_data[..., 2]
    else:
        slice_data = velocity_field[:, :, idx]
        U, V = slice_data[..., 0], slice_data[..., 1]

    ny, nx = U.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing='xy')
    return X, Y, U, V


def smooth_field(field, sigma, mode='wrap'):
    if sigma <= 0:
        return field
    if np.ndim(sigma) == 0 and np.ndim(field) >= 2 and np.size(field) >= _THREAD_MIN and sigma > 1e-15 \
            and np.asarray(field).dtype.kind == 'f':
        return _separable_threaded(gaussian_filter1d, field, (float(sigma),), {"mode": mode})
    return gaussian_filter(field, sigma=sigma, mode=mode)


def smooth_components(field, sigma, smoother=None):
    """Per-component smoothing of an (..., c) field (before norms and magnitudes): every component through
    smoother(component, sigma), by default smooth_field (periodic); the field itself when sigma <= 0."""
    if sigma <= 0:
        return field
    smoother = smooth_field if smoother is None else smoother
    out = np.empty_like(field)
    for c in range(field.shape[-1]):
        out[..., c] = smoother(field[..., c], sigma)
    return out


def unit_cos(v, w):
    """|cos| of the angle between vectors v and w; NaN when either has zero length (the tracking plots' alignment
    of an axis or spin with the latest snapshot's)."""
    n = np.linalg.norm(v) * np.linalg.norm(w)
    return np.abs(float(np.dot(v, w) / n)) if n > 0 else np.nan


def calculate_shape_parameters(eigenvalues):
    # Vectorized over voids; keeps the per-void semantics bit-for-bit (native eigenvalue dtype, float64 output,
    # NaN for trace <= 1e-12 / lambda1 <= 1e-12 / a failed 0 <= c/a <= b/a <= 1 gate).
    n_voids = len(eigenvalues)

    if n_voids == 0:
        return {
            'axis_ratios': np.array([]).reshape(0, 2),
            'bbks_params': np.array([]).reshape(0, 2)
        }

    ev = np.sort(np.asarray(eigenvalues), axis=1)   # ascending: lambda1 <= lambda2 <= lambda3
    l1, l2, l3 = ev[:, 0], ev[:, 1], ev[:, 2]
    trace = l1 + l2 + l3

    bbks_params = np.full((n_voids, 2), np.nan)
    ok = trace > 1e-12
    bbks_params[ok, 0] = (l3[ok] - l1[ok]) / (2 * trace[ok])
    bbks_params[ok, 1] = (l1[ok] - 2 * l2[ok] + l3[ok]) / (2 * trace[ok])

    axis_ratios = np.full((n_voids, 2), np.nan)
    pos = np.where(l1 > 1e-12)[0]
    a = 1.0 / np.sqrt(l1[pos])
    b = 1.0 / np.sqrt(l2[pos])
    c = 1.0 / np.sqrt(l3[pos])
    b_a = b / a
    c_a = c / a
    good = (c_a >= 0) & (c_a <= b_a) & (b_a <= 1.0)
    axis_ratios[pos[good], 0] = b_a[good]
    axis_ratios[pos[good], 1] = c_a[good]

    return {
        'axis_ratios': axis_ratios,
        'bbks_params': bbks_params
    }


def box_filter(field, size, mode='wrap', maximum=False):
    """minimum_filter (maximum_filter when maximum) of field over a box of the given size, slab-threaded on a big
    field: a scalar size is a box footprint, which scipy runs as separable 1-D passes, so threaded is identical
    (find_local_minima, and the critical points and potential maxima of pipeline.py)."""
    if np.ndim(size) == 0 and int(size) > 1 and np.ndim(field) >= 2 and np.size(field) >= _THREAD_MIN:
        return _separable_threaded(maximum_filter1d if maximum else minimum_filter1d, field, (int(size),),
                                   {"mode": mode})
    return (maximum_filter if maximum else minimum_filter)(field, size=size, mode=mode)


def find_local_minima(field, footprint_size=3, mode='wrap'):
    local_min = box_filter(field, footprint_size, mode=mode)
    minima_mask = (field == local_min)
    minima_coords = np.array(np.where(minima_mask)).T
    return minima_mask, minima_coords


def mean_field_gradient_plane(velocity, box_mpc: float, axis: int, index: int, *, slab_bytes: int = 16 << 20):
    """g[..., a, b] = dv_a/dx_b, float64 (N, N, 3, 3), on the plane 'index' normal to 'axis' of the periodic (N,N,N,3)
    'velocity' grid of a box_mpc box: mean_field_derivatives' spectral gradient there, in one pass over the grid.
    'velocity': anything with .shape, .dtype and [s:e] slabs along axis 0; slabs of about slab_bytes. An array in
    memory has its slabs done THREADS at a time (each slab's product as alone; axis 0's sum added in slab order:
    bit-identical); a slab reader one at a time (the disk is the bound)."""
    shape = tuple(int(v) for v in np.shape(velocity))
    if len(shape) != 4 or shape[3] != 3 or not (shape[0] == shape[1] == shape[2]):
        raise ValueError(f"mean_field_gradient_plane needs an (N,N,N,3) velocity grid, got {shape}")
    n, axis, index = shape[0], int(axis), int(index)
    if axis not in (0, 1, 2) or not 0 <= index < n:
        raise ValueError(f"plane {index} along axis {axis} is outside an {n}^3 grid")
    rest = [a for a in range(3) if a != axis]
    k = _wavenumbers(n, box_mpc, True)
    w = np.fft.irfft(1j * k, n)[(index - np.arange(n)) % n]         # K[(index - j) mod n], j = 0 .. n-1
    item = np.dtype(getattr(velocity, "dtype", np.float32)).itemsize
    step = max(1, int(slab_bytes) // (n * n * 3 * item))
    plane = np.empty((n, n, 3))
    normal = np.zeros((n, n, 3))

    def one(s):
        """Slab [s, s + step): its rows of 'normal' and 'plane' (axis 1, 2), or its term of axis 0's sum."""
        e = min(n, s + step)
        slab = np.asarray(velocity[s:e])
        if axis == 0:
            if s <= index < e:
                plane[...] = slab[index - s]
            return np.tensordot(w[s:e], slab, axes=(0, 0))
        if axis == 1:
            normal[s:e] = np.tensordot(slab, w, axes=(1, 0))
            plane[s:e] = slab[:, index]
        else:
            normal[s:e] = np.tensordot(slab, w, axes=(2, 0))
            plane[s:e] = slab[:, :, index]
        return None

    def add(lo, hi, terms):
        for term in terms:                                  # every element's terms in slab order, as one pass adds
            normal[lo:hi] += term[lo:hi]

    starts = list(range(0, n, step))
    if not isinstance(velocity, np.ndarray) or len(starts) == 1 or _THREADS == 1:
        for s in starts:                                    # on this thread: a slab reader's reads stay the caller's
            term = one(s)
            if term is not None:
                normal += term
    else:
        rows = np.linspace(0, n, _THREADS + 1).astype(int)
        with ThreadPoolExecutor(_THREADS) as ex:
            for b in range(0, len(starts), _THREADS):       # a batch at a time: axis 0 keeps at most THREADS terms
                terms = [t for t in ex.map(one, starts[b:b + _THREADS]) if t is not None]
                if terms:
                    list(ex.map(lambda lo_hi: add(*lo_hi, terms), zip(rows[:-1], rows[1:])))
    g = np.empty((n, n, 3, 3))
    g[..., axis] = normal
    for pa, b in enumerate(rest):                          # the plane's axis pa is the grid's axis b
        ik = (1j * k).reshape((-1, 1, 1) if pa == 0 else (1, -1, 1))
        g[..., b] = np.fft.irfft(np.fft.rfft(plane, axis=pa) * ik, n, axis=pa)
    return g


def mean_field_from_gradient(g, names=("divergence",), *, real=np.float32) -> dict:
    """{name: array} of mean_field_derivatives' results from a velocity gradient g[..., a, b] = dv_a/dx_b (any
    leading shape; mean_field_gradient_plane's plane): the same combinations of the components, rounded to
    'real' as the cube's inverse FFTs are. Shapes: g's leading shape, with the components last where several."""
    names = (names,) if isinstance(names, str) else tuple(names)
    for nm in names:
        if nm not in MEAN_FIELD_NAMES:
            raise KeyError(f"no mean-field derivative {nm!r}; known: {', '.join(MEAN_FIELD_NAMES)}")
    g = np.asarray(g, dtype=np.float64)
    real = np.float64 if np.dtype(real) == np.float64 else np.float32

    def combine(terms):
        return sum(coef * g[..., a, b] for a, b, coef in terms).astype(real)

    out = {}
    for nm in names:
        if nm in out:
            continue
        comps = [combine(t) for t in _velgrad_terms(nm)]
        out[nm] = comps[0] if len(comps) == 1 else np.stack(comps, axis=-1)
    return {nm: out[nm] for nm in names}


def mean_field_plane(velocity, box_mpc: float, names, axis: int, index: int, *, slab_bytes: int = 16 << 20) -> dict:
    """{name: plane} of mean_field_derivatives(velocity, box_mpc, names, ...) on the one plane 'index' normal to
    'axis' -- np.take(result, index, axis) to rounding, the same dtype and component order -- in one pass over the
    grid (mean_field_gradient_plane: one slab in memory, never the cube's FFTs)."""
    real = np.float64 if np.dtype(getattr(velocity, "dtype", np.float32)) == np.float64 else np.float32
    g = mean_field_gradient_plane(velocity, box_mpc, axis, index, slab_bytes=slab_bytes)
    return mean_field_from_gradient(g, names, real=real)


def sample_hdr_levels(density_at_samples, fractions) -> np.ndarray:
    """The levels of a density estimate (a KDE) whose contours enclose 'fractions' of the samples it was built from:
    level f is the value that a fraction f of the samples lies above (a highest-density region; independent of the
    plotted window). density_at_samples: the estimate at each sample. In the order given: fractions largest first
    give increasing levels, as contour wants them."""
    v = np.asarray(density_at_samples, dtype=np.float64)
    v = v[np.isfinite(v)]
    return np.array([np.quantile(v, 1.0 - float(f)) for f in fractions]) if v.size else np.full(len(fractions), np.nan)


def grid_hdr_levels(pdf, fractions) -> np.ndarray:
    """The levels of a pdf on a regular grid whose upper sets hold 'fractions' of its mass (highest-density
    regions), in the order given (fractions largest first: increasing levels)."""
    z = np.sort(np.ravel(np.asarray(pdf, dtype=np.float64)))[::-1]
    z = z[np.isfinite(z)]
    if not z.size or not z.sum() > 0:
        return np.full(len(fractions), np.nan)
    mass = np.cumsum(z) / z.sum()
    return np.array([z[min(int(np.searchsorted(mass, float(f))), z.size - 1)] for f in fractions])
