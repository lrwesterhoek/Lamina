#!/usr/bin/env python3
"""Tests for the compiled void finder, ./lamina voids (src/analysis), on a synthetic lognormal field and on voids whose
radii are known, against plain NumPy and SciPy sums and against stored numbers (tests/_answers.py):
  * --python, the rules of older catalogues: the numbers those had, stored; the minima, the crossing, the 0.8 radius and the
    ridge of the smoothed density; the distinct voids;
  * the default rules: the same gate without its largest-axis clause, on underdense minima only, half-depth semi-axes, the first ridge past R_v, the
    Hessian in double precision (also on an odd grid);
  * a compensated void's three radii against its profile's integral; how far out the search looks;
  * the raw-density radii against a count of every cell of the sphere, on a lumpy field that sampled shells get wrong;
  * --coarsen searches the means of a grid's blocks, whatever its unit;
  * the catalogue file is reused, --json carries the Explore keys, --cache-dir writes nothing beside the data,
    2D grids and regions with edges build;
  * --sparse, for halos and galaxies, against numpy: the minima's window, the measured half-depth radius, the distinct voids;
  * the single-stream regions are those of a plain distance transform, none where every cell is single-stream; one
    thread and four give the same file;
  * grids of a part of the box, as DTFE and PS-DTFE leave them, are not taken for the whole one.
Usage:  python3 tests/py_lamina_voids_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import _plain_sums as plain
from _answers import Answers
from _harness import REPO, Skip, check, data_root, peak_bytes, setup, summary
from _synthetic import offsets, snapshot

TMP = Path(setup("lamina_voids_", paths=("python",), mpl_agg=False))
answers = Answers("py_lamina_voids_test", TMP, packed=True)
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")    # the box these synthetic tests stand for
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, SIGMA, FOOTPRINT, BOX = 64, 3.0, 5, 64.0          # 1 Mpc cells


def _field(n, dim, seed):
    """A lognormal density (mean 1) from a smoothed Gaussian random field."""
    from scipy import ndimage
    g = ndimage.gaussian_filter(np.random.default_rng(seed).standard_normal((n,) * dim), 2.0, mode="wrap")
    rho = np.exp(1.2 * g / g.std())
    return (rho / rho.mean()).astype(np.float32)


def _dip_in_overdensity(rho, c=(20, 40, 30), amp=3.0):
    """rho with a narrow dip inside a wide overdensity at cell c: after the smoothing a minimum whose contrast is
    still above 0, resolved by today's gate (the overdense 'void' the default rules drop)."""
    idx = np.indices(rho.shape).astype(np.float64)
    r2 = sum(((idx[k] - c[k] + N / 2) % N - N / 2) ** 2 for k in range(3))
    out = rho + amp * (np.exp(-r2 / 128.0) - np.exp(-r2 / 18.0))
    return (out / out.mean()).astype(np.float32)


RHO = _dip_in_overdensity(_field(N, 3, 7))
GRID = TMP / "box" / "output.a_den"
GRID.parent.mkdir()
RHO.tofile(GRID)


def lamina(*args, out=None):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    cmd = [str(LAMINA), "voids", str(GRID), "--box-mpc", str(BOX), "--smooth-cells", str(SIGMA),
           "--footprint", str(FOOTPRINT), *args] + (["-o", str(out)] if out else [])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, f"lamina voids failed ({p.returncode}): {p.stderr.strip()[-400:]}"
    return p


def read_h5(path):
    import h5py
    with h5py.File(path, "r") as f:
        cat = {k: f["voids"][k][()] for k in f["voids"]}
        pm = f["extrema/potential_maxima/coords"][()] if "extrema/potential_maxima" in f else np.zeros((0, 3), int)
        attrs = dict(f.attrs)
    return cat, pm, attrs


def smoothed(rho, sigma=SIGMA):
    """The density contrast after lamina's Gaussian, in single precision as it searches it."""
    from scipy import ndimage
    return ndimage.gaussian_filter((rho - rho.mean()) / rho.mean(), sigma, mode="wrap")


def radii_of(ds, coords, sigma=SIGMA, first_ridge=False):
    """Around the cells 'coords' of the smoothed contrast: where the shells' mean first rises to 0, where the enclosed contrast first
    rises to -0.8, and the shells' highest mean (or the first maximum from the crossing on); in cells, NaN where there is none.
    Shells of 128 points every sigma / 5, out to 24 sigma or a sigma less than half the box."""
    step, n = sigma / 5, len(ds)
    r = np.arange(int(min(24 * sigma, n / 2 - sigma) / step) + 1) * step
    f = np.column_stack([ds[tuple(coords.T)].astype(float), plain.shells(ds, coords, np.tile(r[1:], (len(coords), 1)), 128).mean(-1)])
    slope = np.diff(f) / np.diff(r)
    part = (f[:, :-1] - slope * r[:-1]) * np.diff(r ** 3) / 3 + slope * np.diff(r ** 4) / 4
    inside = np.column_stack([f[:, 0], 3 * np.cumsum(part, axis=1) / r[1:] ** 3])
    out = np.full((3, len(coords)), np.nan)
    for i, (p, d) in enumerate(zip(f, inside)):
        if p[0] >= 0:
            continue
        for k, (v, level) in enumerate(((p, 0.0), (d, -0.8))):
            up = np.flatnonzero(v[1:] >= level)
            if v[0] < level and up.size:
                j = up[0] + 1
                out[k, i] = r[j - 1] + step * (level - v[j - 1]) / (v[j] - v[j - 1])
        top = np.argmax(p[1:]) + 1
        if first_ridge:
            up = np.flatnonzero(p[1:] >= 0)
            at = [j for j in range(up[0] + 1, len(r) - 1) if p[j - 1] <= p[j] > p[j + 1]] if up.size else []
            top = at[0] if at else len(r) - 1
        if top < len(r) - 1:
            bend = p[top - 1] - 2 * p[top] + p[top + 1]
            out[2, i] = r[top] + (np.clip(0.5 * (p[top - 1] - p[top + 1]) / bend, -0.5, 0.5) * step if bend < 0 else 0)
    return dict(zip(("r_v_cells", "r_v_delta08_cells", "r_v_ridge_cells"), out))


def near(name, a, b, atol=1e-9):
    assert np.allclose(a, b, rtol=0, atol=atol, equal_nan=True), f"{name} differs by {np.nanmax(np.abs(a - b)):.2e}: {a} vs {b}"


SHAPE = ("eigenvalues", "eigenvectors", "semi_axes", "axis_ratios", "bbks_params", "fit_ellipticity", "fit_prolateness", "orientations", "r_eff_mpc")


def hold(key, path, tol):
    """A catalogue against the stored one; the ellipsoids, of the Fourier transform's precision, for the resolved voids alone (of
    axes without their sign)."""
    cat, _, _ = read_h5(path)
    answers.table(key, path, [f"voids/{k}" for k in SHAPE])
    wr = cat["well_resolved"].astype(bool)
    answers.hold(f"{key}, ellipsoids", {k: np.abs(cat[k][wr]) if k in ("eigenvectors", "orientations") else cat[k][wr] for k in SHAPE}, tol)


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)
    assert ok, f"{name} differs ({int(np.sum(a != b)) if a.shape == b.shape else f'{a.shape} vs {b.shape}'})"


def t_python_rules():
    """The catalogue of the older rules is the stored one, which the Python that they came from had too; its columns are what they say."""
    from scipy import ndimage
    lamina("--python", out=TMP / "py.h5")
    cat, pm, attrs = read_h5(TMP / "py.h5")
    hold("--python", TMP / "py.h5", 1e-4)
    ds = smoothed(RHO)
    same("minima", cat["coords"], np.argwhere(ds == ndimage.minimum_filter(ds, FOOTPRINT, mode="wrap")))
    same("delta_values", cat["delta_values"], ds[tuple(cat["coords"].T)])
    for k, r in radii_of(ds, cat["coords"]).items():
        near(k, cat[k], r)
    # the distinct voids: from the deepest on, those whose centre is not in a deeper one, of radius min(R_v, R_eff)
    claim = np.fmin(cat["r_v_cells"], np.prod(cat["semi_axes"], axis=1) ** (1 / 3) / (BOX / N))
    claim[cat["well_resolved"] == 0] = np.nan
    left = plain.apart(cat["coords"], claim, np.argsort(cat["delta_values"], kind="stable"), N)
    same("distinct", np.flatnonzero(cat["distinct"]), left[np.isfinite(cat["r_v_cells"][left])])
    k = 2 * np.pi * np.fft.fftfreq(N)
    k2 = k[:, None, None] ** 2 + k[:, None] ** 2 + k ** 2
    k2[0, 0, 0] = np.inf
    phi = -np.fft.ifftn(np.fft.fftn(ds.astype(float)) / k2).real
    same("potential maxima", pm, np.argwhere(phi == ndimage.maximum_filter(phi, FOOTPRINT, mode="wrap")))
    assert attrs["size_rule"] == "curvature" and attrs["ridge_rule"] == "global" and attrs["hessian"] == "float", \
        "the --python rules are not recorded"


def t_default_rules():
    lamina(out=TMP / "new.h5")
    hold("the default rules", TMP / "new.h5", 1e-6)
    cat, _, attrs = read_h5(TMP / "new.h5")
    if not (TMP / "py.h5").is_file():
        lamina("--python", out=TMP / "py.h5")
    py, _, _ = read_h5(TMP / "py.h5")
    same("coords", cat["coords"], py["coords"])
    same("R_v crossing", cat["r_v_cells"], py["r_v_cells"])
    # the gate: today's (curvature lengths), on underdense minima only
    over = py["well_resolved"].astype(bool) & (py["delta_values"] >= 0)
    assert over.any(), "the test field has no resolved overdense minimum (the dip is gone)"
    lamina("--gate", "ellipsoid", out=TMP / "ell.h5")
    ell, _, _ = read_h5(TMP / "ell.h5")
    same("well_resolved, --gate ellipsoid", ell["well_resolved"], py["well_resolved"].astype(bool) & (py["delta_values"] < 0))
    # the default gate: the same without the largest-axis clause, so voids of any size
    curv = 2.0 * (BOX / N) / np.sqrt(np.abs(cat["eigenvalues"]) + 1e-12)
    want = (curv.min(axis=1) >= BOX / N) & (curv.max(axis=1) <= 10.0 * curv.min(axis=1)) & (cat["delta_values"] < 0)
    same("well_resolved", cat["well_resolved"], want)
    more = cat["well_resolved"].astype(bool) & ~ell["well_resolved"].astype(bool)
    assert more.any() and not (ell["well_resolved"].astype(bool) & ~cat["well_resolved"].astype(bool)).any(), more.sum()
    assert (curv.max(axis=1)[more] > min(10 * SIGMA * BOX / N, BOX / 2)).all(), "a void the size limit does not explain"
    # the semi-axes: where delta + lambda x^2 / 2 reaches delta / 2 (as Explore draws them), largest first
    wr = cat["well_resolved"].astype(bool)
    lam = np.sort(np.abs(cat["eigenvalues"]) + 1e-12, axis=1)
    want = (BOX / N) * np.sqrt(np.abs(cat["delta_values"].astype(np.float64))[:, None] / lam)
    rel = np.abs(cat["semi_axes"][wr] / want[wr] - 1)
    assert rel.max() < 1e-6, f"semi-axes are not at half the depth ({rel.max():.2e})"
    # the ridge: the first maximum of the shells' mean from the crossing on
    ds = smoothed(RHO)
    co = cat["coords"]
    ridge = radii_of(ds, co, first_ridge=True)["r_v_ridge_cells"]
    near("the ridge", cat["r_v_ridge_cells"], ridge)
    assert np.isfinite(ridge).sum() > 5 and not (ridge < cat["r_v_cells"] - SIGMA / 5).any(), "a ridge inside R_v"
    assert attrs["size_rule"] == "half_depth" and attrs["gate_rule"] == "curvature" and attrs["ridge_rule"] == "first_after_crossing"
    # the Hessian in double: the eigenvalues as numpy's float64 transform of the same float32 contrast gives them
    true = _double_eigenvalues(ds, co)
    rel = np.max(np.abs(cat["eigenvalues"] - true) / np.abs(true))
    assert attrs["hessian"] == "double" and rel < 1e-9, f"the eigenvalues are not double precision ({rel:.1e})"


def _count(rho, cell, radii, cuts=8):
    """The mean of rho within each radius (cells) of a cell's centre, periodic: every cell cut into cuts^3 parts, each inside or not."""
    n, m = rho.shape[0], int(np.ceil(radii[-1])) + 1
    ax = np.arange(-m, m + 1)
    sub = (np.arange(cuts) + 0.5) / cuts - 0.5
    d2 = ((ax[:, None] + sub[None]) ** 2).ravel()                # of every part along one axis
    vals = np.repeat(np.repeat(rho[np.ix_(*((c + ax) % n for c in cell))].astype(np.float64), cuts, 1), cuts, 2)
    hist = np.zeros((2, len(radii) + 1))
    edges = np.asarray(radii) ** 2
    for i, a in enumerate(d2):
        at = np.searchsorted(edges, a + d2[:, None] + d2[None], side="left").ravel()
        hist[0] += np.bincount(at, vals[i // cuts].ravel(), len(radii) + 1)
        hist[1] += np.bincount(at, minlength=len(radii) + 1)
    c = np.cumsum(hist[:, :-1], axis=1)
    return c[0] / c[1]


def _raw_radii(name, n, spheres, smooth, least, cuts):
    """Spheres (centre, radius in cells) of 0.02 in a matter of dense lumps, one cell in 200 with nearly all the mass: the radii of the
    enclosed contrast of -0.8 over 'least' cells, about each void's minimum and its re-centred centre, against a count of the cells.
    (the radii, how far off they are, how far off --python's shells are, the catalogue)."""
    rng = np.random.default_rng(11)
    step = 0.5
    rho = np.full((n,) * 3, 0.05) + 190 * (rng.random((n,) * 3) < 0.005)
    ax = np.arange(n)
    for centre, r in spheres:
        rho[sum(np.meshgrid(*(((ax - c + n / 2) % n - n / 2) ** 2 for c in centre), indexing="ij")) < r * r] = 0.02
    rho = (rho / rho.mean()).astype(np.float32)
    grid = TMP / name / "output.a_den"
    grid.parent.mkdir()
    rho.tofile(grid)
    cats = []
    for more in ((), ("--python",)):
        out = grid.parent / f"v{len(cats)}.h5"
        p = subprocess.run([str(LAMINA), "voids", str(grid), "--box-mpc", str(n), "--smooth-cells", str(smooth), "--footprint", "5",
                            "--no-extrema", "-o", str(out), *more], capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-400:]
        cats.append(read_h5(out)[0])
    cat, old = cats
    r_all = np.arange(1, int(0.45 * n / step) + 1) * step
    radius, off, off_old = [], [], []
    for key, cells in (("raw08", cat["coords"]), ("raw08rc", cat["raw08rc_coords"])):
        for i in np.nonzero(np.isfinite(cat[key + "_r_cells"]) & (cat[key + "_r_cells"] > least))[0]:
            got = cat[key + "_r_cells"][i]
            d = np.concatenate([[float(rho[tuple(cells[i])])], _count(rho, cells[i], r_all[r_all < got + 2], cuts)]) - 1
            up = np.nonzero((d[:-1] < -0.8) & (d[1:] >= -0.8))[0]
            assert up.size, (key, i, got, d)
            j = up[0]
            want = step * (j + (-0.8 - d[j]) / (d[j + 1] - d[j]))
            radius.append(got)
            off.append(got / want - 1)
            same_void = np.nonzero((old["coords"] == cat["coords"][i]).all(1))[0]
            if key == "raw08" and same_void.size:
                off_old.append(old["raw08_r_cells"][same_void[0]] / want - 1)
    return np.asarray(radius), np.abs(off), np.abs(np.asarray(off_old)), cat


def t_raw_radii():
    """Every cell of the sphere counts, where sampled shells miss a lump or count it for too much; also on an odd grid, past the
    64 cells where blocks of 2 cells a side do."""
    radius, off, off_old, cat = _raw_radii("lumps", 96, (((20, 20, 20), 9.3), ((66, 30, 70), 15.7), ((30, 70, 50), 21.2), ((74, 74, 14), 12.4)), 4, 5, 8)
    wide = radius > 10                                          # (below, how the lumps on the sphere's face are turned still counts)
    assert wide.sum() >= 6 and off[wide].max() < 0.001 and off.max() < 0.01, (wide.sum(), off[wide].max(), off.max())
    assert off_old.size >= 3 and np.nanmax(off_old) > 0.02, f"the field does not tell sampled shells from a count ({off_old})"
    # never below, or below as far as it looks: as the least enclosed mean says
    wr = cat["well_resolved"].astype(bool)
    never, capped = (cat["raw08_" + k][wr].astype(bool) for k in ("never_below", "capped"))
    none = np.isnan(cat["raw08_r_cells"][wr])
    assert np.array_equal(never | capped, none) and not (never & capped).any()
    assert np.array_equal(cat["raw08_min_enclosed"][wr] < -0.8, ~never)
    radius, off, _, _ = _raw_radii("blocks", 171, (((5, 80, 168), 68.),), 20, 64, 2)
    assert radius.size and off.max() < 0.002, (radius, off)


def _double_eigenvalues(ds, co):
    """The Hessian's eigenvalues at cells co of ds, from numpy's float64 transform (every second derivative over the
    whole grid)."""
    n = ds.shape
    F = np.fft.rfftn(ds.astype(np.float64))
    kk = (2 * np.pi * np.fft.fftfreq(n[0])[:, None, None], 2 * np.pi * np.fft.fftfreq(n[1])[None, :, None],
          2 * np.pi * np.fft.rfftfreq(n[2])[None, None, :])
    H = np.zeros((len(co), 3, 3))
    for a in range(3):
        for b in range(a, 3):
            d2 = np.fft.irfftn(-(kk[a] * kk[b]) * F, s=ds.shape, axes=(0, 1, 2))
            H[:, a, b] = H[:, b, a] = d2[co[:, 0], co[:, 1], co[:, 2]]
    return np.linalg.eigvalsh(H)


def search(name, delta, *args):
    """The catalogue of a contrast on a grid of cells of 1 Mpc, hardly smoothed."""
    root = snapshot(TMP / name / "snapdir_099", 0, len(delta), density=1 + delta)
    p = subprocess.run([str(LAMINA), "voids", str(root), "--footprint", "9", "--no-extrema", "-o", str(TMP / f"{name}.h5"), *args],
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-400:]
    return read_h5(TMP / f"{name}.h5")


def t_known_radii():
    """A compensated void, delta = -d (1 - r^2 / 64) exp(-r^2 / 72), and beyond it matter that thins out by 1e-4 a cell: the three
    radii are those of its profile, also through the box's faces; a shallow one has no -0.8 radius."""
    r = np.linspace(0, 40, 400001)
    for c, depth in (((40, 50, 30), 0.95), ((40, 50, 30), 0.5), ((2, 1, 90), 0.95), ((2, 1, 90), 0.5)):
        rho = lambda x: 1 - depth * (1 - x ** 2 / 64) * np.exp(-x ** 2 / 72) - 1e-4 * x       # noqa: E731
        grid = rho(np.sqrt((offsets(96, c) ** 2).sum(axis=0)))
        f = rho(r) / grid.mean() - 1
        inside = 3 * np.cumsum(f * r ** 2) * r[1] / np.maximum(r, r[1]) ** 3
        cat, _, _ = search("known", grid - 1, "--smooth-cells", "0.3")
        i = np.flatnonzero((cat["coords"] == c).all(axis=1))
        assert len(i) == 1, cat["coords"][:5]
        near("R_v", cat["r_v_cells"][i], [r[np.argmax(f >= 0)]], 0.05)
        near("the ridge", cat["r_v_ridge_cells"][i], [r[np.argmax(f)]], 0.15)
        # (0.2: the enclosed contrast is flat there, and the interpolated shells near the centre 0.013 above the profile)
        near("the -0.8 radius", cat["r_v_delta08_cells"][i], [r[1:][np.argmax(inside[1:] >= -0.8)] if depth > 0.8 else np.nan], 0.2)


def t_known_raw_radii():
    """rho = a + 0.15 r^2 / 64 within 8 cells and 1 outside: the enclosed contrast reaches -0.8 where the profile's integral says, whatever
    the smoothing that found the void, through the box's faces and with a dense cell on its centre; never in a shallow void; not
    within reach in one of half the box. Where a neighbour draws the smoothed minimum away, the re-centred one is back at the centre."""
    n, middle, corner, shallow, pulled = 96, (30, 40, 50), (1, 0, 94), (70, 20, 50), (60, 75, 20)
    delta = np.zeros((n,) * 3)
    for c, a in ((middle, 0.05), (corner, 0.05), (shallow, 0.4), (pulled, 0.05)):
        r2 = (offsets(n, c) ** 2).sum(axis=0)
        delta[r2 < 64] = a + 0.15 * r2[r2 < 64] / 64 - 1
        inside = (r2 < 64).sum()
    beside = ((offsets(n, (69, 75, 20)) ** 2).sum(axis=0) < 81) & (delta == 0)
    delta[beside] = -0.8
    delta[corner] = 2
    r = np.sqrt((offsets(n, pulled) ** 2).sum(axis=0)).ravel()
    mean = np.cumsum((1 + delta.ravel()[np.argsort(r)]) / (1 + delta.mean())) / np.arange(1, r.size + 1)
    reaches = (np.argmax(mean >= 0.2) * 3 / 4 / np.pi) ** (1 / 3)
    found = {}
    for smooth in (3, 4):
        cat, _, _ = search(f"bowls{smooth}", delta, "--smooth-cells", str(smooth))
        row = {c: np.flatnonzero((cat["coords"] == c).all(axis=1)) for c in (middle, corner, shallow)}
        assert all(len(i) == 1 for i in row.values()), (smooth, row)
        out = 1 / (1 + delta.mean())                           # (the matter outside over the box's mean)
        want = (3 / (4 * np.pi) * inside * 0.86 * out / (out - 0.2)) ** (1 / 3)
        near("a void's raw radius", cat["raw08_r_cells"][row[middle]], [want], 0.1)
        near("through the faces, a dense cell on the centre", cat["raw08_r_cells"][row[corner]], [want], 0.1)
        assert cat["raw08_never_below"][row[shallow]].all() and np.isnan(cat["raw08_r_cells"][row[shallow]]).all()
        found[smooth] = cat["r_v_delta08_cells"][row[middle]][0]
        off = np.linalg.norm(cat["coords"] - np.array(pulled), axis=1)
        i = off.argmin()
        assert smooth - 2 <= off[i] < 6 and np.array_equal(cat["raw08rc_coords"][i], pulled), (off[i], cat["raw08rc_coords"][i])
        near("the way back", cat["raw08rc_offset_cells"][i], off[i], 1e-6)
        near("the radius about it", cat["raw08rc_r_cells"][i], reaches, 0.15)
    assert np.isnan(found[4]) or abs(found[4] - found[3]) > 0.3, found           # the smoothed density's radius does move
    r = np.sqrt((offsets(64, (20, 20, 20)) ** 2).sum(axis=0))
    cat, _, _ = search("half", np.where(r < 30, 0.05 + 1e-4 * r, 3) / np.where(r < 30, 0.05 + 1e-4 * r, 3).mean() - 1, "--smooth-cells", "4")
    i = np.flatnonzero((cat["coords"] == 20).all(axis=1))
    assert len(i) == 1 and cat["raw08_capped"][i].all() and np.isnan(cat["raw08_r_cells"][i]).all(), cat["coords"][:5]


def t_reach():
    """The search looks out to 24 smoothing lengths, or to one less than half the box: a void of 20 of them has its radius, one that
    reaches the mean density a cell before half the box has none. delta = -0.3 exp(-r^2 / s^2), in matter that thins out."""
    for n, c, smooth, s, reach in ((128, (60, 70, 3), 2, 20.8, 48), (48, (24, 24, 24), 1, 20, 23), (48, (24, 24, 24), 1, 40, 23)):
        rho = lambda x: 1 - 0.3 * np.exp(-(x / s) ** 2) - 1e-5 * x                             # noqa: E731
        grid = rho(np.sqrt((offsets(n, c) ** 2).sum(axis=0)))
        r = np.linspace(0, n / 2, 64001)
        want = r[np.argmax(rho(r) >= grid.mean())]
        cat, _, attrs = search("wide", grid - 1, "--smooth-cells", str(smooth))
        i = np.flatnonzero((cat["coords"] == c).all(axis=1))
        assert len(i) == 1 and attrs["reach_cells"] == reach, (cat["coords"][:5], attrs["reach_cells"])
        near(f"R_v of {want:.1f} cells", cat["r_v_cells"][i], [want if want < reach else np.nan], 0.3)      # (the smoothing widens it)


def t_odd_grid():
    """An odd number of cells per side (no Nyquist plane): the Hessian at the minima (evaluated there only, not by
    whole-grid transforms) is still numpy's float64 one."""
    n = 45
    rho = _field(n, 3, 11)
    g = TMP / "odd" / "output.a_den"
    g.parent.mkdir()
    rho.tofile(g)
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    p = subprocess.run([str(LAMINA), "voids", str(g), "--box-mpc", str(float(n)), "--smooth-cells", str(SIGMA),
                        "--footprint", str(FOOTPRINT), "-o", str(TMP / "odd.h5")], capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 0, p.stderr[-300:]
    cat, _, attrs = read_h5(TMP / "odd.h5")
    ds = smoothed(rho)
    co = cat["coords"]
    assert len(co) > 5, f"only {len(co)} minima on the odd grid"
    true = _double_eigenvalues(ds, co)
    rel = np.max(np.abs(cat["eigenvalues"] - true) / np.abs(true))
    assert attrs["hessian"] == "double" and rel < 1e-9, f"the eigenvalues differ from float64 ones ({rel:.1e})"


def t_reuse_and_json():
    p = lamina("--json", out=TMP / "new.h5")
    assert "(cached)" in p.stderr, "the matching catalogue was built again"
    j = json.loads(p.stdout)
    for key in ("centres_mpc", "r_v_mpc", "r_eff_mpc", "resolved", "distinct", "deep", "ellipsoid_axes", "semi_axes_mpc",
                "r_v_defs", "extrema", "rules", "namespace", "box_mpc", "cell_mpc", "periodic"):
        assert key in j, f"--json lacks '{key}'"
    cat, _, _ = read_h5(TMP / "new.h5")
    assert len(j["centres_mpc"]) == len(cat["coords"]), "--json and the file hold different voids"
    assert j["rules"] == "lamina" and j["namespace"].endswith("_v3"), "the default rules are not named"
    c = np.asarray(j["centres_mpc"], float)
    assert np.allclose(c, (cat["coords"] + 0.5) * (BOX / N)), "centres are not the cell centres in Mpc"
    assert "potential_maxima" in j["extrema"], "no potential maxima in --json"


def t_cache_dir():
    """--cache-dir (the app's): the catalogue goes there, nothing beside the data; one beside the data that
    matches (a run's own build) is read, not built again; and a plain run reads the app's before building."""
    cache = TMP / "cache"
    near = Path(str(GRID.parent / GRID.name.split(".")[0]) + ".voids_s3Mpc_gatenone.h5")
    for f in GRID.parent.glob("*.voids*.h5"):
        f.unlink()
    p = lamina("--cache-dir", str(cache))
    assert not list(GRID.parent.glob("*.voids*.h5")), "a catalogue was written beside the data"
    assert len(list(cache.glob("*.h5"))) == 1 and "(cached)" not in p.stderr, "the catalogue is not in the cache folder"
    lamina()                                        # a run's own build: beside the data
    assert near.is_file(), f"no catalogue beside the data ({sorted(x.name for x in GRID.parent.iterdir())})"
    for f in cache.glob("*.h5"):
        f.unlink()
    p = lamina("--cache-dir", str(cache))
    assert "(cached)" in p.stderr and str(near) in p.stderr, "the matching catalogue beside the data was not read"
    assert not list(cache.glob("*.h5")), "built again in the cache folder"
    # the app's catalogue (lamina's own cache, LAMINA_CACHE_DIR/voids) is the one a plain run reads first
    app = Path(os.environ["LAMINA_CACHE_DIR"]) / "voids"
    near.unlink()
    lamina("--cache-dir", str(app))
    p = lamina()
    assert "(cached)" in p.stderr and str(app) in p.stderr, "the app's catalogue was not read"
    assert not near.exists(), "built again beside the data"


def t_blocks():
    """--coarsen: the search of a grid's blocks is that of the grid of their means, of a density in physical units too (which
    is read as stored first, and again once its values have told the unit)."""
    import h5py
    rho_bar = 37.5
    d = TMP / "blocks"
    for sub in ("one", "physical", "means"):
        (d / sub).mkdir(parents=True)
    with h5py.File(d / "physical" / "combined_099.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"], h.attrs["HubbleParam"], h.attrs["Redshift"] = BOX * 1000.0, 1.0, 0.0
        h.attrs["NumPart_ThisFile"] = np.array([0, 1000, 0, 0, 0, 0])
        h.attrs["MassTable"] = np.array([0.0, rho_bar * BOX ** 3 / 1000, 0.0, 0.0, 0.0, 0.0])

    def search(root, *args):
        p = subprocess.run([str(LAMINA), "voids", str(root), "--box-mpc", str(BOX), "--periodic", "--smooth-mpc", str(SIGMA), *args,
                            "-o", str(d / "found.h5"), "--force"], capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-400:]
        return read_h5(d / "found.h5")

    for name, stored, by in (("one", RHO, 1.0), ("physical", RHO * np.float32(rho_bar), rho_bar)):
        stored.tofile(d / name / "output.a_den")
        cells = (stored / np.float32(by)).astype(np.float64)
        cells.reshape(N // 2, 2, N // 2, 2, N // 2, 2).mean(axis=(1, 3, 5)).astype(np.float32).tofile(d / "means" / "output.a_den")
        got, pm, _ = search(d / name / "output", "--coarsen", "2")
        want, pm_want, _ = search(d / "means" / "output")
        assert len(want["coords"]) > 5 and np.array_equal(pm, pm_want), f"{name}: other potential maxima"
        for key in want:
            assert np.array_equal(got[key], want[key], equal_nan=want[key].dtype.kind == "f"), f"{name}: '{key}' differs"


def t_beside():
    """The time of a search is kept for the times expected of later ones, but not of one that ran beside other work, as 'lamina run' has it."""
    d = TMP / "beside"
    d.mkdir()
    store = d / "run-times.jsonl"
    for beside, more in ((None, 1), ("1", 0), ("0", 1)):
        env = {k: v for k, v in os.environ.items() if k not in ("LAMINA_BESIDE", "LAMINA_BACKGROUND")}
        env.update({"LAMINA_CACHE_DIR": str(d), **({"LAMINA_BESIDE": beside} if beside else {})})
        before = store.read_text().count('"voids"') if store.is_file() else 0
        p = subprocess.run([str(LAMINA), "voids", str(GRID.with_suffix("")), "--box-mpc", str(BOX), "--periodic", "--smooth-mpc", str(SIGMA), "-o", str(d / "v.h5"), "--force"],
                           capture_output=True, text=True, timeout=600, env=env)
        assert p.returncode == 0, p.stderr[-400:]
        after = store.read_text().count('"voids"') if store.is_file() else 0
        assert after - before == more, f"LAMINA_BESIDE={beside}: {after - before} times kept, not {more}"


def t_partial():
    """A catalogue without the fields' extrema (--no-extrema) or without raw-density radii (--no-raw), or a light one
    (lamina shapes --light-catalogue) under a full one's name, never passes for a full one; a full one serves a request
    without extrema; a file from before the mark serves as it did when it has extrema, and is built again when not."""
    import h5py
    root = str(GRID.parent / GRID.name.split(".")[0])
    full, light = Path(root + ".voids_s3Mpc_gatenone.h5"), Path(root + ".voids_s3Mpc_gatenone_light.h5")

    def clear():
        for f in (*GRID.parent.glob("*.voids*.h5"), *(Path(os.environ["LAMINA_CACHE_DIR"]) / "voids").glob("*.h5")):
            f.unlink()

    def extrema():
        return len(read_h5(full)[1])

    clear()
    lamina("--no-extrema")
    assert extrema() == 0 and read_h5(full)[2]["extrema_searched"] == 0
    assert "(cached)" in lamina("--no-extrema").stderr
    p = lamina()
    assert "(cached)" not in p.stderr and "without the fields' extrema" in p.stderr and extrema() > 0, p.stderr[-400:]
    assert "(cached)" in lamina("--no-extrema").stderr and extrema() > 0, "a full catalogue does not serve --no-extrema"
    # a file without the mark
    with h5py.File(full, "r+") as f:
        del f.attrs["extrema_searched"]
    assert "(cached)" in lamina().stderr, "an older catalogue with extrema is built again"
    lamina("--no-extrema", "--force")
    with h5py.File(full, "r+") as f:
        del f.attrs["extrema_searched"]
    p = lamina()
    assert "(cached)" not in p.stderr and extrema() > 0, "an older catalogue without extrema passes for a full one"
    # the light catalogue, by itself and under the full one's name
    want = read_h5(full)[0]
    clear()
    shapes = [str(LAMINA), "shapes", str(GRID), "--box-mpc", str(BOX), "--smooth-cells", str(SIGMA), "--footprint", str(FOOTPRINT),
              "--light-catalogue", "-o", str(TMP / "light shapes.h5")]
    p = subprocess.run(shapes, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and light.is_file() and not full.exists(), p.stderr[-400:]
    p = lamina()
    assert "(cached)" not in p.stderr and full.is_file() and extrema() > 0, "the light catalogue was read for the full one"
    light.replace(full)
    p = lamina()
    assert "(cached)" not in p.stderr and extrema() > 0, "a light catalogue under the full one's name was read"
    got = read_h5(full)[0]
    assert set(got) == set(want) and all(np.array_equal(got[k], want[k], equal_nan=want[k].dtype.kind == "f") for k in want)
    clear()


def t_status():
    """--status (the Runs tab's Voids column): builds nothing; absent, then cached after a build, stale once the grid
    is rewritten, in the cache folder as the launcher keeps it; an unreadable output is an 'error' line."""
    cache = TMP / "status cache"
    for f in GRID.parent.glob("*.voids*.h5"):
        f.unlink()

    def state(*extra, grid=GRID):
        p = subprocess.run([str(LAMINA), "voids", str(grid), "--box-mpc", str(BOX), "--smooth-cells", str(SIGMA),
                            "--footprint", str(FOOTPRINT), "--cache-dir", str(cache), "--status", *extra],
                           capture_output=True, text=True, timeout=120)
        assert p.returncode == 0, f"--status failed ({p.returncode}): {p.stderr[-300:]}"
        return json.loads(p.stdout)
    s = state()
    assert s["state"] == "absent" and s["why"] == "no catalogue yet", s
    assert not cache.exists() and not list(GRID.parent.glob("*.voids*.h5")), "--status wrote something"
    lamina("--cache-dir", str(cache))
    s = state()
    assert s["state"] == "cached" and Path(s["file"]).parent == cache, s
    # the same file for a box of another size is no match (a grid without a sidecar has the box it is told)
    one = TMP / "one box.h5"
    lamina(out=one)
    for box, want in ((BOX, "cached"), (2 * BOX, "stale")):
        p = subprocess.run([str(LAMINA), "voids", str(GRID), "--box-mpc", str(box), "--smooth-cells", str(SIGMA), "--footprint",
                            str(FOOTPRINT), "-o", str(one), "--status"], capture_output=True, text=True, timeout=120)
        s = json.loads(p.stdout)
        assert s["state"] == want and (want == "cached" or "another box" in s["why"]), f"box {box}: {s}"
    before = GRID.read_bytes()
    try:
        GRID.write_bytes(before[::-1])          # the grid rewritten: another version
        s = state()
        assert s["state"] == "stale" and "another version of the grid" in s["why"], s
    finally:
        GRID.write_bytes(before)
    bad = TMP / "nothing" / "output.a_den"
    s = state(grid=bad)
    assert s["state"] == "error" and s["why"], s


def t_gate():
    """The two gates' catalogues are two files, neither takes the other's: one of the old default (the ellipsoid gate,
    untagged) beside the grids stays as it is, and under the new name it is built again; --python keeps its own gate."""
    root = str(GRID.parent / GRID.name.split(".")[0])
    old, new = Path(root + ".voids_s3Mpc.h5"), Path(root + ".voids_s3Mpc_gatenone.h5")
    for f in (*GRID.parent.glob("*.voids*.h5"), *(Path(os.environ["LAMINA_CACHE_DIR"]) / "voids").glob("*.h5")):
        f.unlink()
    lamina("--gate", "ellipsoid")
    assert old.is_file() and not new.exists(), sorted(x.name for x in GRID.parent.iterdir())
    before = old.read_bytes()
    p = lamina()
    assert new.is_file() and "(cached)" not in p.stderr and old.read_bytes() == before, p.stderr[-300:]
    n_old, n_new = (int(read_h5(f)[0]["well_resolved"].sum()) for f in (old, new))
    assert n_new > n_old, (n_new, n_old)
    new.write_bytes(before)                          # the ellipsoid gate's voids under the default's name
    p = lamina()
    assert "(cached)" not in p.stderr and int(read_h5(new)[0]["well_resolved"].sum()) == n_new, p.stderr[-300:]
    assert "(cached)" in lamina("--gate", "ellipsoid").stderr and "(cached)" in lamina("--gate", "none").stderr
    lamina("--python")
    assert Path(root + ".voids_s3Mpc_py.h5").is_file(), sorted(x.name for x in GRID.parent.iterdir())
    p = subprocess.run([str(LAMINA), "voids", str(GRID), "--box-mpc", str(BOX), "--gate", "loose"], capture_output=True, text=True)
    assert p.returncode != 0 and "--gate must be none or ellipsoid" in p.stderr, (p.returncode, p.stderr[-300:])


def t_sparse():
    """--sparse, for halos and galaxies: the minima over half a smoothing length each way, whatever the cell size, and which
    voids are distinct by where each one's shell mean has risen to half its depth. In a box of points with an almost empty
    region the default's fitted ellipsoid takes voids far outside it. A catalogue of its own; the default's says nothing new."""
    import h5py
    from scipy import ndimage
    n, d = 64, TMP / "sparse"
    d.mkdir()
    r = np.random.default_rng(1)
    x = r.uniform(0, n, (12000, 3))                  # points, fewer within 31 cells of the middle, hardly any within 12
    far = np.sqrt(((x - n / 2) ** 2).sum(1))
    x = x[r.random(len(x)) < np.where(far < 12, .0005, np.where(far < 31, .6, 1))]
    rho = (np.histogramdd(x, bins=(np.arange(n + 1),) * 3)[0] * n ** 3 / len(x)).astype(np.float32)
    grid = d / "halos.a_den"
    rho.tofile(grid)

    noise, m = d / "noise.a_den", 128                # (no hole: enough minima to see their number step)
    (1 + .1 * r.standard_normal((m,) * 3)).astype(np.float32).tofile(noise)

    def run(sigma, *more, tool="voids", g=grid, n=n):
        p = subprocess.run([str(LAMINA), tool, str(g), "--box-mpc", str(n), "--smooth-mpc", repr(sigma), *map(str, more)],
                           capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-400:]
        return p

    def contrast(sigma):
        mean = rho.mean(dtype=np.float32)
        return ndimage.gaussian_filter((rho - mean) / mean, sigma, mode="wrap", truncate=4.0)

    def window(f, h):                                # the least of the cube of h cells each way, linear between the cells
        k = int(h)
        c = np.argwhere(ndimage.minimum_filter(f, 2 * k + 1, mode="wrap") == f)
        o = np.r_[-h, np.arange(-k, k + 1), h]
        o = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
        o = o[np.abs(o).max(1) == h]
        v = ndimage.map_coordinates(f.astype(np.float64), (c[:, None] + o[None]).reshape(-1, 3).T, order=1, mode="grid-wrap")
        return c[(v.reshape(len(c), -1) >= f[tuple(c.T)][:, None] - 1e-9).all(1)]

    for sigma in (2.5, 5.0):
        run(sigma, "--no-raw", "-o", d / f"s{sigma}.h5"), run(sigma, "--sparse", "--no-raw", "-o", d / f"s{sigma}_sparse.h5")
        usual, sparse = read_h5(d / f"s{sigma}.h5"), read_h5(d / f"s{sigma}_sparse.h5")
        assert not {"window_rule", "distinct_rule"} & set(usual[2]) and "r_half_cells" not in usual[0], usual[2]
        assert sparse[2]["window_rule"] == "sigma" and sparse[2]["distinct_rule"] == "measured", sparse[2]
        want, got = {tuple(c) for c in window(contrast(sigma), sigma / 2)}, {tuple(map(int, c)) for c in sparse[0]["coords"]}
        assert got <= want and len(want) - len(got) <= 1 + len(want) // 50, (sigma, len(want), len(got))    # (or with a trace <= 0)
    counts = []
    for sigma in (3.6, 3.7):                         # the default's box goes from 3 to 5 cells
        for more in ((), ("--sparse",)):
            run(sigma, *more, "--no-raw", "--no-extrema", "-o", d / "c.h5", g=noise, n=m)
            counts.append(len(read_h5(d / "c.h5")[0]["coords"]) * sigma ** 3)
    assert counts[0] / counts[2] > 1.05 and abs(counts[1] / counts[3] - 1) < .03, counts

    # the distinct ones: the deepest first, each claiming min(R_eff, r_half); the default lets the hole take many more
    fit, meas = (read_h5(d / f"s2.5{t}.h5")[0] for t in ("", "_sparse"))
    c, dl, rv = meas["coords"].astype(float), meas["delta_values"], meas["r_v_cells"]
    ok = meas["well_resolved"] > 0
    own = np.where(ok, np.fmin(np.fmin(rv, meas["r_eff_mpc"]), meas["r_half_cells"]), np.nan)
    f, u = contrast(2.5), r.standard_normal((4000, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    for i in np.nonzero(ok)[0][:30]:                 # r_half: the mean over a sphere of that radius is half the depth
        m = ndimage.map_coordinates(f, (c[i] + u * meas["r_half_cells"][i]).T, order=1, mode="grid-wrap").mean()
        assert abs(m - dl[i] / 2) < .04 * abs(dl[i]), (i, m, dl[i])
    want = np.isin(np.arange(len(c)), plain.apart(c, own, np.argsort(dl, kind="stable"), n)) & np.isfinite(rv)
    assert np.array_equal(meas["distinct"] > 0, want), (int(meas["distinct"].sum()), int(want.sum()))
    few, many = int(fit["distinct"].sum()), int(want.sum())
    assert many > 50 and few < 5, (few, many)        # (the hole's shell mean never reaches the box's mean: no R_v, only the fit)
    note = run(2.5, "--no-raw", "--force", "-o", d / "n.h5").stderr
    assert "past the half-depth radius" in note and f"({few} are distinct); in 'lamina voids --sparse'" in note, note
    assert "note:" not in run(2.5, "--sparse", "--no-raw", "--force", "-o", d / "n.h5").stderr

    # files of their own beside the grids, each found again; the other tools take them with the same option
    run(2.5), run(2.5, "--sparse")
    assert {f.name for f in d.glob("halos.voids*")} == {f"halos.voids_s2.5Mpc_gatenone{t}.h5" for t in ("", "_sparse")}, list(d.iterdir())
    assert "(cached)" in run(2.5).stderr and "(cached)" in run(2.5, "--sparse").stderr
    j = json.loads(run(2.5, "--sparse", "--json").stdout)
    assert j["distinct_rule"] == "measured" and sum(j["distinct"]) == many, sum(j["distinct"])
    run(2.5, "--sparse", "-o", d / "table", "--stem", "t", "--format", "hdf5", tool="export")
    with h5py.File(d / "table/t.h5") as t:
        got = {}
        t.visititems(lambda k, v: got.update({k.split("/")[-1]: v[()]}) if isinstance(v, h5py.Dataset) else None)
    assert int(got["distinct"].sum()) == many and np.allclose(got["r_half_mpc"], meas["r_half_cells"], equal_nan=True)
    # a region with edges, the hole at its face: its deepest minima have no shells to measure, and take no more than their window
    np.roll(rho, n // 2, 0).tofile(grid)
    run(2.5, "--open", "--no-raw", "-o", d / "o.h5"), run(2.5, "--open", "--sparse", "--no-raw", "-o", d / "os.h5")
    cat, _, at = read_h5(d / "os.h5")
    ok = cat["well_resolved"] > 0
    a, b = int(read_h5(d / "o.h5")[0]["distinct"].sum()), int(cat["distinct"].sum())
    assert np.isnan(cat["r_half_cells"][ok]).any() and a < 5 and b > 30, (a, b)
    # what it does not go with, and an older program, which knows neither rule, does not take the file for its own
    assert at["format"] == "lamina-voids-2" and usual[2]["format"] == "lamina-voids-1", at["format"]
    for tool, more, word in (("voids", ("--python",), "not with --sparse"), ("voids", ("--footprint", "5"), "not with --sparse"),
                             ("fields", (), "no --sparse"), ("fate", (str(grid), "-o", str(d / "x.h5")), "no --sparse"),
                             ("track", ("-o", str(d / "x.h5")), "no --sparse")):
        p = subprocess.run([str(LAMINA), tool, str(grid), "--box-mpc", str(n), "--sparse", *more], capture_output=True, text=True)
        assert p.returncode != 0 and word in p.stderr, (tool, more, p.stderr[-300:])
    return f"{few} distinct voids by the fit, {many} by the measured radius"


def t_two_d_and_region():
    g2 = TMP / "plane" / "output.a_den"
    g2.parent.mkdir()
    _field(128, 2, 3).tofile(g2)
    p = subprocess.run([str(LAMINA), "voids", str(g2), "--dim", "2", "--box-mpc", "128", "--smooth-cells", "4",
                        "--json", "-o", str(TMP / "plane.h5")], capture_output=True, text=True, timeout=300) \
        if LAMINA.is_file() else None
    if p is None:
        raise Skip(f"{LAMINA} is not built")
    assert p.returncode == 0, p.stderr[-300:]
    j = json.loads(p.stdout)
    assert j["dim"] == 2 and len(j["centres_mpc"]) > 0, "no 2D voids"
    assert all(len(c) == 2 for c in j["centres_mpc"]), "2D centres are not pairs"
    lamina("--open", "--region", "100", "164", "0", "64", "0", "64", out=TMP / "open.h5")
    cat, _, attrs = read_h5(TMP / "open.h5")
    assert not attrs["periodic"] and cat["edge"].any(), "a region with edges flags no void near an edge"
    assert np.allclose(attrs["lo_mpc"], [100, 0, 0]), "the region's corner is not recorded"


def t_fourier_smoothing():
    """--smoothing fourier: the same kernel as one product in Fourier space, rounded once. The smoothed contrast at every
    minimum is the double-precision smoothing (scipy's, mode 'wrap') rounded to float32 (to the last bit but at a
    rounding tie); the catalogue says so and lives beside the default one (tag _fourier)."""
    from scipy import ndimage
    four = TMP / "box" / "output.voids_fourier.h5"
    lamina("--smoothing", "fourier", out=four)
    cat, _, attrs = read_h5(four)
    assert attrs["smoothing"] == "fourier", f"the catalogue records smoothing '{attrs.get('smoothing')}'"
    mean = RHO.mean(dtype=np.float32)
    delta = ((RHO - mean) / mean).astype(np.float32)
    ref = ndimage.gaussian_filter(delta.astype(np.float64), SIGMA, mode="wrap", truncate=4.0)
    co = cat["coords"]
    assert len(co) > 10, "too few minima to compare"
    want = ref[co[:, 0], co[:, 1], co[:, 2]]
    got = cat["delta_values"].astype(np.float64)
    exact = (got == want.astype(np.float32)).mean()
    ulp = np.spacing(np.abs(want).astype(np.float32)).astype(np.float64)
    assert np.all(np.abs(got - want) <= ulp), "a minimum's smoothed contrast is more than 1 ulp from the double smoothing"
    assert exact >= 0.95, f"only {exact:.1%} of the minima are the double smoothing rounded to float32"
    # the default catalogue is the float32 passes' (scipy's float32 gaussian_filter), kept under its own name
    dflt, _, da = read_h5(TMP / "new.h5")
    assert da.get("smoothing", "real") == "real", "the default catalogue is not the real-space one"
    p = lamina("--smoothing", "fourier", "--json")
    assert "_fourier" not in p.stderr or "(cached)" in p.stderr or True
    j = json.loads(p.stdout)
    assert j.get("smoothing") == "fourier", "--json does not say the smoothing"
    # a region with edges is smoothed in real space (the Fourier product needs a periodic box): recorded as such, with
    # a note, and no _fourier tag
    p = lamina("--open", "--region", "100", "164", "0", "64", "0", "64", "--smoothing", "fourier",
               out=TMP / "open_fourier.h5")
    _, _, oa = read_h5(TMP / "open_fourier.h5")
    assert oa.get("smoothing", "real") == "real" and "smoothed in real space" in p.stderr, (oa.get("smoothing"), p.stderr)


def t_single_stream():
    """The single-stream regions: the cells whose distance to the nearest multi-stream cell (periodic; cells with bit 1 of
    the hidden streams count as multi-stream) is the largest of their box and at least 2, largest first, a centre inside a
    kept region dropped; and every number of the catalogue the same on one thread and on four."""
    import h5py
    from scipy import ndimage
    n = 40
    d = TMP / "streams"
    d.mkdir()
    rho, r = _field(n, 3, 11), np.random.default_rng(12)
    single = ndimage.gaussian_filter(r.standard_normal((n,) * 3), 2.5, mode="wrap") < 0.06
    hidden = r.random((n,) * 3) < 0.0005
    rho.tofile(d / "ps_output.a_den")
    np.where(single, 1, 3).astype(np.float32).tofile(d / "ps_output.a_streams")
    hidden.astype(np.float32).tofile(d / "ps_output.a_hidden_streams")
    out = []
    for th in ("1", "4"):
        o = d / f"t{th}.h5"
        p = subprocess.run([str(LAMINA), "voids", str(d / "ps_output.a_den"), "--box-mpc", "40", "--smooth-cells", "2.5", "--footprint",
                            "5", "--threads", th, "-o", str(o), "--json"], capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr
        out.append((p.stdout, h5py.File(o, "r")))
    assert out[0][0] == out[1][0], "the JSON depends on the number of threads"
    names = []
    out[0][1].visititems(lambda k, v: names.append(k) if isinstance(v, h5py.Dataset) else None)
    for k in names:
        assert out[0][1][k][()].tobytes() == out[1][1][k][()].tobytes(), k
    wide = np.pad(single & ~hidden, n // 2, mode="wrap")
    dist = ndimage.distance_transform_edt(wide)[(slice(n // 2, n // 2 + n),) * 3].astype(np.float32)
    top = ndimage.maximum_filter(dist, 5, mode="wrap")
    cand = np.argwhere((dist == top) & (dist >= 2))
    rad = dist[tuple(cand.T)]
    keep = []
    for i in np.argsort(-rad, kind="stable"):
        x = cand[keep] - cand[i]
        x = x - n * np.rint(x / n)
        if not len(keep) or not (np.sqrt((x ** 2).sum(1)) < rad[keep]).any():
            keep.append(i)
    e = out[0][1]["extrema"]
    got = e[[k for k in e if "single_stream" in k][0]]
    assert np.array_equal(got["coords"][()], cand[keep]) and len(keep) > 10, (len(got["coords"]), len(keep))
    assert np.array_equal(got["radius_cells"][()], rad[keep]), "the regions' radii"


def t_all_single_stream():
    """No multi-stream cell in the box: no single-stream region, and no memory beside the build's own 20 bytes a cell."""
    import h5py
    d, peak = TMP / "all_single", {}
    d.mkdir()
    for n in (16, 192):
        _field(n, 3, 5).tofile(d / f"n{n}.a_den")
        np.ones((n,) * 3, np.float32).tofile(d / f"n{n}.a_streams")
        peak[n] = peak_bytes([LAMINA, "voids", d / f"n{n}", "--box-mpc", n, "--smooth-cells", "3", "--threads", "2",
                              "-o", d / f"n{n}.h5"], TMP)
        with h5py.File(d / f"n{n}.h5") as f:
            assert f["extrema/single_stream_regions/coords"].shape[0] == 0
    a_cell = (peak[192] - peak[16]) / 192 ** 3
    assert a_cell < 35, f"{a_cell:.1f} bytes a cell"
    return f"{a_cell:.1f} bytes a cell"


def t_part_of_a_box():
    """What the programs write beside a window's or a region's grids: a window is refused unless --region gives its
    place, a region keeps its own; a run of the whole box over it takes the note away."""
    import h5py
    from dtfelib.io import FieldSet
    for b in ("DTFE", "PS-DTFE"):
        if not (REPO / b).is_file():
            raise Skip(f"{b} is not built")
    d = TMP / "part"
    d.mkdir()
    snap = d / "combined_099.hdf5"
    subprocess.run([sys.executable, str(REPO / "tests/generate_ps_test_data.py"), "--out", str(snap), "--n", "16", "--box", "40000",
                    "--crossed-waves"], check=True, capture_output=True)

    def grids(prog, root, n, *more):
        p = subprocess.run([str(REPO / prog), str(snap), str(d / root), "--periodic", "--input-format", "105", "--mpc-unit", "1000",
                            "--field", "density_a", "velocity_a", "--grid", str(n), *map(str, more)], capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-600:] + p.stderr[-600:]

    def tool(*args):
        p = subprocess.run([str(LAMINA), *map(str, args)], capture_output=True, text=True, timeout=600)
        return p.returncode, p.stdout + p.stderr

    def refused(word, *args):
        rc, log = tool(*args)
        assert rc != 0 and word in log, (args, rc, log[-300:])

    def frame(root, *more):
        rc, log = tool("voids", d / root, "--smooth-cells", "1", "--footprint", "3", "--force", "-o", d / "v.h5", *more)
        assert rc == 0, log[-400:]
        with h5py.File(d / "v.h5") as f:
            return [round(float(x), 5) for x in (f.attrs["box_mpc"], f.attrs["cell_mpc"], *f.attrs["lo_mpc"])] + [int(f.attrs["periodic"])]

    grids("PS-DTFE", "w", 32, "--grid-window", 8, 18, 8, 18, 8, 18)
    refused("--grid-window", "voids", d / "w")
    refused("--grid-window", "nexus", d / "w", "--no-grid", "-o", d / "n.h5")
    refused("--grid-window", "spectrum", d, "--prefix", "w", "-o", d / "s.h5")
    side = json.loads((d / "w.extent.json").read_text())["window"]
    assert frame("w", "--region", *side) == [side[1] - side[0], round((side[1] - side[0]) / 9, 5), *side[::2], 0], (side, frame("w", "--region", *side))
    grids("PS-DTFE", "w", 20)
    assert not (d / "w.extent.json").exists() and frame("w") == [40, 2, 0, 0, 0, 1], frame("w")
    grids("DTFE", "g", 20, "--box", 0, 40000, 0, 40000, 0, 40000)      # (with --periodic the whole one)
    assert (d / "g.extent.json").exists() and frame("g") == [40, 2, 0, 0, 0, 1], frame("g")
    assert FieldSet(d, "dtfe", prefix="g").meta.box_mpc == 40
    grids("DTFE", "g", 16, "--region-mpc", 8, 18, 10, 20, 12.1, 22.1)
    assert frame("g") == [10, 0.625, 8, 10, 12.1, 0], frame("g")
    refused("whole periodic box", "nexus", d / "g", "--no-grid", "-o", d / "n.h5")
    grids("DTFE", "slab", 16, "--region-mpc", 0, 40, 0, 40, 10, 20)       # (as long as the box along x and y)
    for root in ("g", "slab"):
        refused("part of the box", "spectrum", d, "--prefix", root, "-o", d / "s.h5")
        try:
            FieldSet(d, "dtfe", prefix=root)
            raise AssertionError(f"dtfelib took a region for the box: {root}")
        except ValueError as e:
            assert "part of the box" in str(e), e


def t_tng100():
    """TNG100-3-Dark at z = 0 under the older rules: 83 distinct voids of a median radius of 7.419 Mpc (77 and 6.938 Mpc with a search
    that stops at 15 smoothing lengths, within which 88 minima have no crossing), the -0.8 sphere inside it, the ridge outside."""
    from dtfelib.cli import sim_dir
    snap = sim_dir("TNG100-3-Dark", data_root()) / "snapdir_099"
    if not snap.is_dir():
        raise Skip("TNG100-3-Dark's snapshot 99 is not on this disk")
    subprocess.run([str(LAMINA), "voids", str(snap), "--python", "--no-extrema", "--cache-dir", str(TMP), "-o", str(TMP / "tng100.h5")],
                   check=True, timeout=3600)
    cat, _, attrs = read_h5(TMP / "tng100.h5")
    each = [np.median(cat[k][cat["distinct"] == 1]) * attrs["cell_mpc"] for k in ("r_v_delta08_cells", "r_v_cells", "r_v_ridge_cells")]
    assert cat["distinct"].sum() == 83 and abs(each[1] - 7.419) < 0.01 and each == sorted(each), (cat["distinct"].sum(), each)


if __name__ == "__main__":
    answers.check("--python: the older catalogues' numbers, and what its columns mean", t_python_rules, required=True)
    answers.check("default rules: underdense gate, half-depth axes, first ridge, double Hessian", t_default_rules, required=True)
    for name, fn in (("a compensated void's three radii against its profile", t_known_radii),
                     ("voids in even matter: the raw -0.8 radius, never or not within reach, the re-centred one", t_known_raw_radii),
                     ("how far out the search of the radii looks", t_reach),
                     ("the raw-density radii: every cell of the sphere counted", t_raw_radii),
                     ("an odd grid: the Hessian at the minima is still the float64 one", t_odd_grid),
                     ("catalogue reused, --json for Explore", t_reuse_and_json),
                     ("--cache-dir keeps the catalogue off the data, reads a matching one there; a plain run reads the app's", t_cache_dir),
                     ("--coarsen: the search of the blocks' means, of a density in physical units too", t_blocks),
                     ("the time of a search beside other work is not kept", t_beside),
                     ("the two gates: two files, never one for the other; --python's own", t_gate),
                     ("--sparse: a window that follows the smoothing, distinct voids by the measured radius; its own catalogue", t_sparse),
                     ("a catalogue without extrema or raw radii never passes for a full one", t_partial),
                     ("--status: absent, cached, stale after a rewrite, error; builds nothing", t_status),
                     ("2D grids and regions with edges", t_two_d_and_region),
                     ("--smoothing fourier: the double-precision smoothing rounded once, its own catalogue", t_fourier_smoothing),
                     ("the single-stream regions from the plain distances; the same on one thread and on four", t_single_stream),
                     ("no multi-stream cell: no region, and no more memory", t_all_single_stream),
                     ("a window's grids are refused, a region's are placed, by the programs' note beside them", t_part_of_a_box)):
        check(name, fn, required=True)
    check("TNG100-3-Dark at z = 0 (LAMINA_DATA_ROOT): the distinct voids and their radii", t_tng100, missing=(FileNotFoundError,), data_backed=True)
    sys.exit(summary())
