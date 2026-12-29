"""The mean-field velocity derivatives of a velocity grid. Plain numpy/scipy only -- no config or I/O; callers pass
everything in."""

from __future__ import annotations

import os

import numpy as np

# ---------------------------------------------------------------- mean-field velocity derivatives
# Standard DTFE stores the gradient of its single-valued velocity field, PS-DTFE the stream average <grad v>. These
# give a PS output the standard quantity by spectral (FFT) differentiation of the velocity GRID on the periodic box,
# in the binary's conventions (gradient c = a*3 + b holds dv_a/dx_b). Units: per Mpc; pass the RAW u-unit grid (scaled=False) for the binary's.
MEAN_FIELD_NAMES = ("gradient", "divergence", "shear", "vorticity")
_MF_NCOMP = {"gradient": 9, "divergence": 1, "shear": 5, "vorticity": 3}


def _velgrad_terms(name: str) -> list:
    """The output components of 'name' as linear combinations of g_ab = dv_a/dx_b: one list of (a, b, coef) per
    component, in the binary's component order."""
    if name == "gradient":
        return [[(a, b, 1.0)] for a in range(3) for b in range(3)]
    if name == "divergence":
        return [[(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)]]
    if name == "shear":
        out = []
        for i in range(2):
            for j in range(i, 3):
                if i == j:          # g_ii - div/3
                    out.append([(d, d, 2.0 / 3.0 if d == i else -1.0 / 3.0) for d in range(3)])
                else:
                    out.append([(i, j, 0.5), (j, i, 0.5)])
        return out
    if name == "vorticity":
        return [[(i, j, 0.5), (j, i, -0.5)] for i in range(3) for j in range(i + 1, 3)]
    raise KeyError(f"no mean-field derivative {name!r}; known: {', '.join(MEAN_FIELD_NAMES)}")


def _wavenumbers(n: int, box_mpc: float, half: bool) -> np.ndarray:
    """Angular wavenumbers [rad/Mpc] of one axis in the FFT's order (numpy fftfreq / rfftfreq), the Nyquist mode
    zeroed: the first derivative of the real cosine at Nyquist is a sine that vanishes at every grid point."""
    m = np.fft.rfftfreq(n, 1.0 / n) if half else np.fft.fftfreq(n, 1.0 / n)
    k = (2.0 * np.pi / float(box_mpc)) * m
    if n % 2 == 0:
        k[np.abs(m) == n // 2] = 0.0
    return k


def _mf_jobs(names) -> list:
    """The inverse FFTs of mean_field_derivatives(names), in order: (result name, component index or None for a
    one-component result, terms)."""
    jobs, seen = [], set()
    for nm in names:
        if nm in seen:
            continue
        seen.add(nm)
        terms = _velgrad_terms(nm)
        jobs += [(nm, None if len(terms) == 1 else c, t) for c, t in enumerate(terms)]
    return jobs


def _mf_max_spectra(jobs) -> int:
    """The most velocity spectra alive at once under mean_field_derivatives' make-late, drop-after-last-use rule."""
    uses = [sum(1 for _, _, t in jobs for a, _, _ in t if a == comp) for comp in range(3)]
    alive, peak = set(), 0
    for _, _, terms in jobs:
        for a, _, _ in terms:
            alive.add(a)
            peak = max(peak, len(alive))
            uses[a] -= 1
            if uses[a] == 0:
                alive.discard(a)
    return peak


def mean_field_peak_bytes(n: int, names, itemsize: int = 4, streamed: bool = False) -> int:
    """The peak memory of mean_field_derivatives(names) on an n^3 grid of itemsize-byte floats, an estimate: the
    velocity spectra alive at once, the inverse FFT's work and the results. Checked against the process's peak
    footprint at 256^3 and 320^3. 'streamed': mean_field_components' (no result kept, one more spectrum for the
    inverse FFT's work), 4.45 GB measured at 512^3."""
    names = (names,) if isinstance(names, str) else tuple(names)
    cells = int(n) ** 3
    spec = int(n) * int(n) * (int(n) // 2 + 1) * 2 * itemsize
    spectra = _mf_max_spectra(_mf_jobs(names))
    plain = 0 if streamed else sum(_MF_NCOMP[nm] for nm in set(names)) * cells * itemsize
    return spectra * spec + (3 if streamed else 2) * spec + 2 * cells * itemsize + plain


def _mf_check(velocity, names) -> tuple:
    """names as a tuple, each one of MEAN_FIELD_NAMES, and the (N,N,N,3) velocity grid's N (else KeyError /
    ValueError)."""
    names = (names,) if isinstance(names, str) else tuple(names)
    for nm in names:
        if nm not in MEAN_FIELD_NAMES:
            raise KeyError(f"no mean-field derivative {nm!r}; known: {', '.join(MEAN_FIELD_NAMES)}")
    shape = tuple(np.shape(velocity))
    if len(shape) != 4 or shape[3] != 3 or not (shape[0] == shape[1] == shape[2]):
        raise ValueError(f"mean_field_derivatives needs an (N,N,N,3) velocity grid, got {shape}")
    return names, shape[0]


def mean_field_components(velocity, box_mpc: float, names=("divergence",), *, workers: int | None = None):
    """mean_field_derivatives' inverse FFTs one at a time: (name, component index or None for a one-component
    result, (N,N,N) grid) in _mf_jobs' order, each grid a new array the
    caller keeps or drops, so a writer never holds more than one (as 'lamina meanfield' does)."""
    from scipy import fft as sfft

    names, n = _mf_check(velocity, names)
    real = np.float64 if np.dtype(getattr(velocity, "dtype", np.float32)) == np.float64 else np.float32
    cplx = np.complex128 if real == np.float64 else np.complex64
    w = max(1, min(8, os.cpu_count() or 1)) if workers is None else int(workers)
    nh = n // 2 + 1
    ik = [(1j * _wavenumbers(n, box_mpc, False)).astype(cplx).reshape(n, 1, 1),
          (1j * _wavenumbers(n, box_mpc, False)).astype(cplx).reshape(1, n, 1),
          (1j * _wavenumbers(n, box_mpc, True)).astype(cplx).reshape(1, 1, nh)]
    jobs = _mf_jobs(names)
    # each velocity component's spectrum is made when first needed and dropped after its last use (_mf_max_spectra:
    # 'divergence' alone holds one at a time, the shear three)
    uses = [sum(1 for _, _, t in jobs for a, _, _ in t if a == comp) for comp in range(3)]
    spec = [None, None, None]
    acc = np.empty((n, n, nh), dtype=cplx)
    tmp = np.empty((n, n, nh), dtype=cplx)
    for nm, c, terms in jobs:
        acc.fill(0)
        for a, b, coef in terms:
            if spec[a] is None:
                spec[a] = sfft.rfftn(np.ascontiguousarray(velocity[..., a], dtype=real), workers=w)
            np.multiply(spec[a], ik[b] * cplx(coef), out=tmp)
            acc += tmp
            uses[a] -= 1
            if uses[a] == 0:
                spec[a] = None
        res = sfft.irfftn(acc, s=(n, n, n), workers=w, overwrite_x=True).astype(real, copy=False)   # acc is refilled
        yield nm, c, res
        del res


def mean_field_derivatives(velocity, box_mpc: float, names=("divergence",), *, workers: int | None = None) -> dict:
    """{name: grid} of the MEAN-FIELD velocity derivatives: the spectral gradient of the periodic (N,N,N,3) 'velocity'
    grid of a box_mpc box (h-free Mpc), in the binary's component order. names: any of MEAN_FIELD_NAMES. May be a
    memmap."""
    names, n = _mf_check(velocity, names)
    real = np.float64 if np.dtype(getattr(velocity, "dtype", np.float32)) == np.float64 else np.float32
    out = {}
    for nm, c, _ in _mf_jobs(names):
        if nm not in out:
            k = _MF_NCOMP[nm]
            out[nm] = np.empty((n, n, n) if k == 1 else (n, n, n, k), dtype=real)
    for nm, c, res in mean_field_components(velocity, box_mpc, names, workers=workers):
        if c is None:
            out[nm][...] = res
        else:
            out[nm][..., c] = res
        del res
    return out


# ---------------------------------------------------------------- the same derivatives on ONE plane
# For the launcher's Explore, one slice at a time without the whole-cube FFTs' memory. The spectral derivative is
# separable: a periodic convolution along axis b with the fixed kernel K = irfft(i k) (Nyquist zeroed, _wavenumbers).
# In-plane derivatives are 1-D FFTs of the plane, the normal one the kernel's weighted sum over the line through each
# pixel: one pass over the grid in slabs along axis 0, the same linear operator as the cube's (same numbers).
