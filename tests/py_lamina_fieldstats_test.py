#!/usr/bin/env python3
"""Tests for ./lamina fieldstats (src/analysis/tool_fieldstats.cc) against what plot_PDF_CDF, plot_eigenvalues and
plot_tidal_correlation computed themselves before they only drew (their old numpy / scipy code, kept here as the
reference), on a synthetic snapshot folder:
  * the critical points' heights nu = (float32 delta - mean) / std per kind: counts, number densities, shares, the
    Morse sum; mean / std / median as numpy takes them on float32 (exactly);
  * the 200-bin pdf over [-4, 4] (np.histogram density, exactly), the Gaussian fit (scipy's curve_fit from the same
    start, both run to the minimum: to 1e-6, the width's sign dropped) and its curve, the cdf (exactly; it now also counts the points below
    -4), the standard normal cdf, the number density above each threshold (exactly);
  * the 0.5 / 50 / 99.5 percentiles of the eigenvalue slices and of their size (np.percentile on float32: 1e-6);
  * --tidal: |cos| between the voids' major / minor axes and the tidal stretching / compression axes, its histogram
    (density), mean, spread and the permutation band (default_rng(seed).permutation, the same pairings): to 1e-12;
  * --sections: the deep voids within 5 cells of each middle slice at their cell centres, and each ellipse the
    plane's section of Explore's drawn ellipsoid (from its quadric), periodic copies included;
  * with too little memory for the grid itself: refused, and its block averages only when asked for;
  * the four scripts draw the tables: their figures, summaries and rows carry the table's numbers.
Usage:  python3 tests/py_lamina_fieldstats_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import io
import os
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_fieldstats_", paths=("python", "python/plot"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
N, SIGMA, FOOTPRINT, BOX, Z = 64, 2.0, 5, 64.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"
SEED = 42 + 50
KINDS = ("minima", "saddle1", "saddle2", "maxima")


def make_snapshot():
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(11)
    SNAP.mkdir(parents=True)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    rho = np.exp(1.4 * g / g.std())
    (rho / rho.mean()).astype(np.float32).tofile(SNAP / "ps_output.a_den")
    with h5py.File(SNAP / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = Z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / N ** 3 * 10.0, 0, 0, 0, 0])


make_snapshot()


def t_little_memory():
    """The statistics are of the grid's own cells: with too little memory for them they are refused, with the memory needed
    and there is, and no table is written; from a field table and catalogue that are there they need none; --coarsen 2 takes
    the block averages."""
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    from dtfelib import lamina

    def run(free, *args):
        os.environ["LAMINA_FREE_GB"] = free
        try:
            lamina.run("fieldstats", SNAP / "ps_output", "-o", TMP / "little.h5", "--smooth-cells", "8", "--tidal", "--cache-dir",
                       TMP / "little", *args, say=quiet)
        finally:
            del os.environ["LAMINA_FREE_GB"]
        return lamina.read_table(TMP / "little.h5")
    try:
        run("0.001")
        raise AssertionError("ran without the memory it needs")
    except RuntimeError as e:
        assert f"of memory for a {N}^3 grid" in str(e) and "is available" in str(e) and "--coarsen 2" in str(e), e
    assert not (TMP / "little.h5").exists() and not list((TMP / "little").glob("*.h5")), "a file was written"
    a, b = run(repr(4.003e9 / 2 ** 30)), run("0.001")      # (29 bytes a cell beside 4e9 kept free: the catalogue's own plan would average)
    assert a["@n_grid"] == b["@n_grid"] == N and "_avg" not in a["@fields"], a["@fields"]
    for k in a:
        if not k.startswith("@"):
            assert np.array_equal(a[k], b[k], equal_nan=True), k
    c = run("0.001", "--coarsen", "2")
    assert c["@n_grid"] == N // 2 and c["@cell_mpc"] == 2 * BOX / N and "_avg2" in c["@fields"], c["@fields"]


def frame():
    """config set to the synthetic snapshot's frame and smoothing (as a script's --smooth would)."""
    from dtfelib import config
    config.FIELD_RESOLUTION, config.CELL_SIZE, config.BOX_SIZE = N, BOX / N, BOX
    config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE = SIGMA, FOOTPRINT
    config.SMOOTHING_SIGMA_MPC = SIGMA * BOX / N


def quiet(*_):
    pass


_T = {}


def tables():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    if not _T:
        from dtfelib import lamina
        frame()
        _T["fl"] = lamina.fields_at("SIM", "050", "ps", None, TMP, tidal=True, say=quiet)
        _T["t"] = lamina.fieldstats_of("SIM", "050", "ps", None, TMP, tidal=True, seed=SEED, say=quiet)
        _T["cat"] = lamina.voids_of(SimpleNamespace(fs=SimpleNamespace(method="ps"), method="ps", sim="SIM",
                                                    snapshot="050", prefix=None, data_root=TMP), say=quiet)
    return _T["fl"], _T["t"]


# ---- the old scripts' arithmetic (plot_PDF_CDF, plot_eigenvalues, plot_tidal_correlation before they only drew)

def old_nu(fl):
    mean, std = fl['@field_mean'], fl['@field_std']
    return {k: (np.asarray(fl[f'{k}_values'], dtype=np.float32) - mean) / std for k in KINDS}


def old_pdf(values, bins):
    if len(values) == 0:
        c = 0.5 * (bins[:-1] + bins[1:])
        return c, np.zeros_like(c)
    counts, edges = np.histogram(values, bins=bins, density=True)
    return 0.5 * (edges[:-1] + edges[1:]), np.nan_to_num(counts, nan=0.0, posinf=0.0, neginf=0.0)


def old_cdf(values, bins):
    if len(values) == 0:
        return bins[1:], np.zeros(len(bins) - 1)
    counts, edges = np.histogram(values, bins=bins)
    return edges[1:], np.cumsum(counts) / len(values)


def gaussian(x, A, mu, sigma):
    return A * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))


def old_fit(x, y):
    from scipy.optimize import curve_fit
    ok = np.isfinite(x) & np.isfinite(y) & (y >= 0)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.max(y) == 0:
        return np.array([0.0, 0.0, 1.0])
    p0 = [np.max(y), x[np.argmax(y)], 1.0]
    try:      # run to the minimum (lamina's fit does; the default tolerances stop up to ~1e-4 short of it)
        return curve_fit(gaussian, x, y, p0=p0, ftol=1e-15, xtol=1e-15, gtol=0.0, maxfev=100000)[0]
    except (RuntimeError, ValueError):
        return np.array(p0)


def old_alignment(cat, fl, seed, n_perm, band):
    evals, evecs = np.asarray(cat['eigenvalues'], dtype=float), np.asarray(cat['eigenvectors'], dtype=float)
    n = len(evals)
    rows = np.arange(n)
    major = evecs[rows, :, np.argmin(np.abs(evals), axis=1)]
    minor = evecs[rows, :, np.argmax(np.abs(evals), axis=1)]
    major /= np.linalg.norm(major, axis=1, keepdims=True)
    minor /= np.linalg.norm(minor, axis=1, keepdims=True)
    tv = fl['tidal_eigenvectors']
    rng = np.random.default_rng(seed)
    perm_rows = np.stack([rng.permutation(n) for _ in range(n_perm)])
    out = {}
    for combo, a, b in (('major_t3', major, tv[:, :, 0]), ('minor_t1', minor, tv[:, :, 2])):
        cos = np.clip(np.abs(np.einsum('nk,nk->n', a, b)), 0.0, 1.0)
        null_means = np.abs(np.einsum('bnk,nk->bn', a[perm_rows], b)).mean(axis=1)
        lo, hi = np.percentile(null_means, band)
        hist = np.histogram(cos, bins=20, range=(0, 1), density=True)[0]
        out[combo] = dict(cos=cos, mean=float(np.mean(cos)), std=float(np.std(cos)), lo=float(lo), hi=float(hi),
                          hist=hist)
    return out


def close(a, b, tol, what):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    if a.size:
        d = float(np.max(np.abs(a - b)))
        assert d <= tol * max(1.0, float(np.max(np.abs(b)))), (what, d)


# ---- the checks

def t_counts_and_nu():
    fl, t = tables()
    nu = old_nu(fl)
    counts = {k: len(v) for k, v in nu.items()}
    total = sum(counts.values())
    assert total > 0 and all(counts.values()), counts
    volume = BOX ** 3
    for k, v in nu.items():
        assert t[f'@n_{k}'] == counts[k], (k, t[f'@n_{k}'], counts[k])
        assert t[f'@density_{k}'] == counts[k] / volume, k
        assert t[f'@percent_{k}'] == 100.0 * counts[k] / total, k
        assert t[f'@nu_mean_{k}'] == float(np.mean(v)), (k, t[f'@nu_mean_{k}'], float(np.mean(v)))
        assert t[f'@nu_std_{k}'] == float(np.std(v)), (k, t[f'@nu_std_{k}'], float(np.std(v)))
        assert t[f'@nu_median_{k}'] == float(np.median(v)), (k, t[f'@nu_median_{k}'], float(np.median(v)))
    chi = counts['minima'] - counts['saddle1'] + counts['saddle2'] - counts['maxima']
    assert t['@chi'] == chi and t['@n_total'] == total and t['@density_total'] == total / volume
    assert t['@chi_fraction'] == abs(chi) / total


def t_pdf_cdf_density():
    from scipy.stats import norm
    fl, t = tables()
    nu = old_nu(fl)
    bins = np.linspace(-4, 4, 201)
    xfine = np.linspace(-4, 4, 400)
    assert np.array_equal(t['pdf_edges'], bins) and np.array_equal(t['fine_x'], xfine)
    close(t['normal_cdf'], norm.cdf(xfine), 1e-15, "normal cdf")
    thresholds = np.linspace(-4, 4, 100)
    total = np.zeros_like(thresholds)
    for k, v in nu.items():
        c, pdf = old_pdf(v, bins)
        assert np.array_equal(t['pdf_centres'], c), k
        assert np.array_equal(t[f'pdf_{k}'], pdf), (k, float(np.max(np.abs(t[f'pdf_{k}'] - pdf))))
        x, cdf = old_cdf(v, bins)
        # the old cdf left out the points below -4; lamina counts them (none here: the old one and lamina's agree)
        assert not (v < -4).any(), k
        assert np.array_equal(t[f'cdf_{k}'], cdf), k
        nd = np.array([np.sum(v > th) / BOX ** 3 for th in thresholds])
        assert np.array_equal(t[f'number_density_{k}'], nd), k
        total += nd
    assert np.array_equal(t['number_density_total'], total)


def t_cdf_counts_points_below():
    """A point below -4 counts in the cdf (the old script's cdf ended short of 1 then): fed through the table's rule."""
    fl, t = tables()
    v = old_nu(fl)['minima']
    below = int((v < -4).sum())
    assert t['cdf_minima'][-1] == (below + np.sum((v >= -4) & (v <= 4))) / len(v)


def t_fits():
    fl, t = tables()
    nu = old_nu(fl)
    bins = np.linspace(-4, 4, 201)
    for k, v in nu.items():
        c, pdf = old_pdf(v, bins)
        want = old_fit(c, pdf)
        got = t[f'fit_{k}']
        assert bool(t[f'@fit_ok_{k}']), k
        close(got[:2], want[:2], 1e-6, f"fit {k} A, mu")
        assert abs(got[2] - abs(want[2])) <= 1e-6 * abs(want[2]), (k, got[2], want[2])
        close(t[f'fit_curve_{k}'], gaussian(t['fine_x'], *got), 1e-14, f"fit curve {k}")


def t_eigen_percentiles():
    fl, t = tables()
    st = t['eigen_percentiles']
    assert st.shape == (3, 4), st.shape
    for i, k in enumerate(('lambda1', 'lambda2', 'lambda3')):
        v = np.concatenate([np.ravel(np.asarray(fl[f'eig{d}_{k}'], dtype=np.float32)) for d in (0, 1, 2)])
        v = v[np.isfinite(v)]
        want = list(np.percentile(v, [0.5, 50, 99.5])) + [np.percentile(np.abs(v), 99.5)]
        close(st[i], want, 1e-6, f"eigen percentiles {k}")


def t_tidal_alignment():
    fl, t = tables()
    from dtfelib import config
    old = old_alignment(_T["cat"], fl, SEED, int(config.CORRELATION_N_PERMUTATIONS),
                        list(config.CORRELATION_BAND_PERCENTILES))
    assert t['@n_voids'] == len(_T["cat"]["coords"]) >= 10, t['@n_voids']
    assert t['@seed'] == SEED and t['@permutations'] == config.CORRELATION_N_PERMUTATIONS
    for combo, o in old.items():
        close(t[f'cos_{combo}'], o['cos'], 1e-12, f"cos {combo}")
        for k in ('mean', 'std'):
            assert abs(t[f'@{k}_{combo}'] - o[k]) <= 1e-12, (combo, k, t[f'@{k}_{combo}'], o[k])
        assert abs(t[f'@null_lo_{combo}'] - o['lo']) <= 1e-12 and abs(t[f'@null_hi_{combo}'] - o['hi']) <= 1e-12, combo
        close(t[f'cos_hist_{combo}'], o['hist'], 1e-12, f"hist {combo}")
        assert bool(t[f'@significant_{combo}']) == (not (o['lo'] <= o['mean'] <= o['hi'])), combo


def _json_catalogue():
    import json
    import subprocess
    from dtfelib import lamina
    frame()
    out = subprocess.run([str(LAMINA), "voids", str(SNAP / "ps_output"), "--json", *lamina.catalogue_args()],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def _section(c, M, axis, pos, box):
    """The section of the ellipsoid c + M u (|u| <= 1) by the plane x[axis] = pos, from its quadric (x - c)^T Q (x - c)
    <= 1, Q = (M M^T)^-1: (centre u, v, width, height, angle in degrees mod 180) or None when the plane misses it."""
    Q = np.linalg.inv(M @ M.T)
    u, v = [a for a in range(3) if a != axis]
    z = pos - c[axis]
    z -= box * np.round(z / box)
    A = Q[np.ix_([u, v], [u, v])]
    b = Q[[u, v], axis]
    y0 = -np.linalg.solve(A, b) * z
    r2 = 1.0 - z * z * (Q[axis, axis] - b @ np.linalg.solve(A, b))
    if r2 <= 0:
        return None
    w, U = np.linalg.eigh(A)
    semi = np.sqrt(r2 / w)               # the larger semi-axis first: the smaller eigenvalue
    ang = np.degrees(np.arctan2(U[1, 0], U[0, 0])) % 180.0
    return c[u] + y0[0], c[v] + y0[1], 2 * semi[0], 2 * semi[1], ang


def t_sections():
    """--sections: the deep voids marked within 5 cells of each middle slice at their cell centres; each ellipse is the
    plane's section of Explore's drawn ellipsoid (cell sqrt(|delta| / lambda) along the catalogue's axes), periodic
    copies included."""
    from dtfelib import lamina
    frame()
    t = lamina.fieldstats_of("SIM", "050", "ps", None, TMP, sections=True, say=quiet)
    j = _json_catalogue()
    cat = _T["cat"] if _T else (tables(), _T["cat"])[1]
    coords = np.asarray(cat["coords"])
    deep = np.asarray(cat["deep"], dtype=bool)
    cell, box, mid = BOX / N, BOX, N // 2
    assert t['@n_deep'] == int(deep.sum()) and t['@slice_index'] == mid
    centres = np.asarray(j["centres_mpc"], dtype=float)
    assert np.allclose(centres, (coords + 0.5) * cell, atol=1e-12)
    lam = np.asarray(j["eigenvalues_cells"], dtype=float)
    dirs = np.asarray(j["ellipsoid_axes"], dtype=float).reshape(-1, 3, 3)
    delta = np.asarray(j["delta"], dtype=float)
    n_sections = 0
    for d in range(3):
        u, v = [a for a in range(3) if a != d]
        near = deep & (np.abs(coords[:, d] - mid) <= 5)
        want = np.sort(np.round(centres[near][:, [u, v]], 9), axis=0)
        got = np.sort(np.round(t[f'marks{d}'], 9), axis=0)
        assert np.array_equal(want, got), d
        pos = (mid + 0.5) * cell
        assert t[f'@slice_mpc{d}'] == pos
        ell, rows = t[f'ellipses{d}'], t[f'ellipse_rows{d}']
        for k in sorted(set(rows.tolist())):
            assert deep[k], k
            semi = cell * np.sqrt(np.abs(delta[k]) / lam[k])
            M = dirs[k].T * semi                       # M[r][c] = dirs[c][r] semi[c]
            want = _section(centres[k], M, d, pos, box)
            assert want is not None, (d, k)
            mine = ell[rows == k]
            # the copies: the same section moved by whole boxes
            base = [e for e in mine if abs((e[0] - want[0]) / box - round((e[0] - want[0]) / box)) < 1e-9
                    and abs((e[1] - want[1]) / box - round((e[1] - want[1]) / box)) < 1e-9]
            assert len(base) == len(mine) >= 1, (d, k, mine, want)
            for e in mine:
                close(e[2:4], want[2:4], 1e-9, f"section size {d} {k}")
                da = (e[4] - want[4]) % 180.0
                assert min(da, 180.0 - da) < 1e-6 or abs(e[2] - e[3]) < 1e-9 * e[2], (d, k, e[4], want[4])
            n_sections += 1
    assert n_sections > 0, "no section to check"


def t_scripts():
    """The three scripts draw the table: plot_PDF_CDF's summary, plot_eigenvalues' statistics file and
    plot_tidal_correlation's row carry the table's numbers."""
    import matplotlib.pyplot as plt
    import plot_PDF_CDF as P
    import plot_eigenvalues as E
    import plot_tidal_correlation as T
    _, t = tables()
    frame()
    P.OUTPUT_DIR = str(TMP / "fig_pdf")
    args = SimpleNamespace(sim="SIM", method="ps", prefix=None, data_root=str(TMP))
    with redirect_stdout(io.StringIO()):
        row = P.process_snapshot("050", Z, args)
    assert row is not None and row['1saddle'] == float(f"{t['@percent_saddle1']:.1f}"), row
    d = TMP / "fig_pdf" / "snapshot_050_z0.50"
    for name in ("critical_point_pdfs_z0.50.png", "critical_point_cdfs_z0.50.png", "number_density_vs_threshold_z0.50.png"):
        assert (d / name).is_file(), name
    summ = (d / "critical_point_analysis_summary_z0.50.txt").read_text()
    for want in (f"Minima: {t['@n_minima']} ({t['@percent_minima']:.1f}%, {t['@density_minima']:.6e} Mpc⁻³)",
                 f"1saddle: {t['@n_saddle1']} ", f"chi = {t['@chi']}   ", f"Footprint / dedup distance: {FOOTPRINT}",
                 f"Maxima: mean={t['@nu_mean_maxima']:.4f}, std={t['@nu_std_maxima']:.4f}",
                 f"Minima: A={t['fit_minima'][0]:.4f}, μ={t['fit_minima'][1]:.4f}, σ={t['fit_minima'][2]:.4f}",
                 "Simulation: SIM, estimator: ps, grids: ps_output*"):
        assert want in summ, (want, summ)
    E.OUTPUT_DIR = str(TMP / "fig_eig")
    frame()
    with redirect_stdout(io.StringIO()):
        erow = E.process_snapshot("050", Z, "SIM", "ps", None, str(TMP))
    assert erow is not None and erow['lambda3'] == float(t['eigen_percentiles'][2][3]), erow
    text = (TMP / "fig_eig" / "snapshot_050_z0.50" / "eigenvalue_stats_z0.50.txt").read_text()
    assert f"median={t['eigen_percentiles'][0][1]:.3e}" in text, text
    assert len(list((TMP / "fig_eig" / "snapshot_050_z0.50").rglob("lambda1_*.png"))) == 3
    frame()
    with redirect_stdout(io.StringIO()):
        trow = T.analyze_snapshot("050", Z, TMP / "fig_tidal", "SIM", "ps", None, str(TMP))
    assert trow is not None and trow['n'] == t['@n_voids'], trow
    from dtfelib import config
    tt = __import__("dtfelib.lamina", fromlist=["lamina"]).fieldstats_of(
        "SIM", "050", "ps", None, TMP, tidal=True, seed=config.CORRELATION_SEED + 50, say=quiet)
    for combo in ('major_t3', 'minor_t1'):
        assert trow[combo]['mean'] == tt[f'@mean_{combo}'] and trow[combo]['lo'] == tt[f'@null_lo_{combo}'], combo
        assert (TMP / "fig_tidal" / "snapshot_050_z0.50" / f"alignment_{combo}_snap050_z0.50.png").is_file(), combo
    import plot_ellipses_contour_3D as L
    L.OUTPUT_DIR = str(TMP / "fig_ell")
    frame()
    with redirect_stdout(io.StringIO()):
        ok = L.process_single_snapshot("050", Z, args)
    assert ok, "plot_ellipses_contour_3D failed"
    pngs = sorted(p.name for p in (TMP / "fig_ell").rglob("*.png"))
    assert len(pngs) == 6 and all(n.startswith("void_analysis_z0.50_snap050_") for n in pngs), pngs
    plt.close("all")


for name, fn in (("counts, densities, Morse sum, nu mean / std / median as the old script's", t_counts_and_nu),
                 ("pdf, cdf, standard normal cdf and number density above a threshold as the old script's",
                  t_pdf_cdf_density),
                 ("the cdf counts the points below -4", t_cdf_counts_points_below),
                 ("the Gaussian fits as scipy's curve_fit, and their curves", t_fits),
                 ("the eigenvalue slices' percentiles as np.percentile", t_eigen_percentiles),
                 ("the voids' alignment with the tidal axes and its permutation band as the old script's",
                  t_tidal_alignment),
                 ("with too little memory for the grid: refused, or its averages when asked", t_little_memory),
                 ("the deep voids on the middle slices: marks and the ellipsoids' plane sections", t_sections),
                 ("plot_PDF_CDF, plot_eigenvalues, plot_tidal_correlation and plot_ellipses_contour_3D draw the tables",
                  t_scripts)):
    check(name, fn)
raise SystemExit(summary())
