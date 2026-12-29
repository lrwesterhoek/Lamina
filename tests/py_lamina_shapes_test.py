#!/usr/bin/env python3
"""Tests for ./lamina shapes (src/analysis/tools/tool_shapes.cc, figstats.cc, theory.cc) against numpy, scipy's gaussian_kde with
Scott's bandwidth and BBKS's formulas (_linear_theory.py), on a synthetic snapshot folder:
  * per void b/a, c/a, e, p, T and the valid masks, the counts, means, spreads and errors, the prolate and oblate
    fractions by p and by T, the central contrast's range;
  * the e and p histograms (numpy's bin rule);
  * the KDEs of (b/a, c/a) on the triangle, of (e, p) on BBKS's wedge, of b/a and c/a alone, their levels enclosing
    95/68/50% of the voids and the mean points: to 1e-9;
  * a cigar and a pancake made by hand: p, T and the axis ratios of their curvatures;
  * BBKS's joint (e, p) pdf of Gaussian-field minima and its levels: to 1e-9;
  * what the shape figures draw is the tables.
Usage:  python3 tests/py_lamina_shapes_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary
from _linear_theory import shape_pdf
from _synthetic import offsets, snapshot

TMP = Path(setup("lamina_shapes_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")      # never the user's analysis cache
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, BOX, Z = 96, 96.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"
ROOT = SNAP / "ps_output"
TOL = 1e-9


def make_snapshot():
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(7)
    SNAP.mkdir(parents=True)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    rho = np.exp(1.5 * g / g.std())
    (rho / rho.mean()).astype(np.float32).tofile(f"{ROOT}.a_den")
    with h5py.File(SNAP / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = Z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / N ** 3 * 10.0, 0, 0, 0, 0])


make_snapshot()


def shapes(*args, smooth=2.5, root=ROOT):                  # smooth: cells of this grid; None: the default catalogue, or args' own
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    out = TMP / f"shapes{len(list(TMP.glob('shapes*.h5')))}.h5"
    p = subprocess.run([str(LAMINA), "shapes", str(root), *([] if smooth is None else ["--smooth-cells", repr(smooth)]),
                        "-o", str(out), *map(str, args)], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, f"lamina shapes failed ({p.returncode}): {p.stderr.strip()[-600:]}"
    from dtfelib import lamina
    return lamina.read_table(out)


TABLE = {}


def table():
    if "t" not in TABLE:
        TABLE["t"] = shapes()
    return TABLE["t"]


def catalogue(t):
    from dtfelib import lamina
    return lamina.read_catalogue(t["@catalogue"])


def close(a, b, tol=TOL, what=""):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    ok = np.isclose(a, b, rtol=tol, atol=tol * max(1e-300, float(np.nanmax(np.abs(b))) if np.isfinite(b).any() else 1.0),
                    equal_nan=True)
    assert ok.all(), f"{what}: {np.count_nonzero(~ok)} of {ok.size} differ, e.g. {a[~ok][:3]} vs {b[~ok][:3]}"


def valid_axes(ax):
    """plot_contour_filter.filter_valid_data(..., 'axis_ratios')."""
    ok = np.isfinite(ax).all(axis=1)
    ok &= (ax[:, 0] >= 0) & (ax[:, 0] <= 1) & (ax[:, 1] >= 0) & (ax[:, 1] <= 1) & (ax[:, 1] <= ax[:, 0])
    return ax[ok]


def valid_bbks(b):
    ok = np.isfinite(b).all(axis=1)
    ok &= (b[:, 0] >= 0) & (b[:, 1] >= -b[:, 0]) & (b[:, 1] <= b[:, 0])
    return b[ok]


def triaxiality(ba, ca):
    """(a^2 - b^2) / (a^2 - c^2): 1 for a cigar, 0 for a pancake, NaN for a sphere."""
    with np.errstate(invalid="ignore"):
        return np.where(ca < 1, (1 - ba ** 2) / np.where(ca < 1, 1 - ca ** 2, 1), np.nan)


def t_columns_and_stats():
    t = table()
    cat = catalogue(t)
    ax, bb = np.asarray(cat["axis_ratios"]), np.asarray(cat["bbks_params"])
    assert len(ax) > 30, f"too few voids for a test ({len(ax)})"
    close(t["ba"], ax[:, 0], 0, "b/a")
    close(t["ca"], ax[:, 1], 0, "c/a")
    close(t["e"], bb[:, 0], 0, "e")
    close(t["p"], bb[:, 1], 0, "p")
    close(t["T"], triaxiality(ax[:, 0], ax[:, 1]), 1e-15, "T")
    av, bv = valid_axes(ax), valid_bbks(bb)
    assert t["@n_voids"] == len(ax) and t["@n_axis"] == len(av) and t["@n_bbks"] == len(bv)
    for name, v in (("ba", av[:, 0]), ("ca", av[:, 1]), ("e", bv[:, 0]), ("p", bv[:, 1])):
        close(t[f"@mean_{name}"], np.mean(v), 1e-13, f"mean {name}")
        close(t[f"@std_{name}"], np.std(v), 1e-12, f"std {name}")
        close(t[f"@sem_{name}"], np.std(v) / np.sqrt(len(v)), 1e-12, f"sem {name}")
    tt = triaxiality(av[:, 0], av[:, 1])
    close(t["@mean_T"], np.nanmean(tt), 1e-13, "mean T")
    pro, obl = (100 * np.mean(x) for x in (bv[:, 1] < -0.05, bv[:, 1] > 0.05))
    tpro, tobl = (100 * np.mean(x) for x in (tt[np.isfinite(tt)] > 2 / 3, tt[np.isfinite(tt)] < 1 / 3))
    close([t["@prolate_p"], t["@oblate_p"], t["@prolate_T"], t["@oblate_T"]], [pro, obl, tpro, tobl], 1e-13, "fractions")
    n = len(bv)
    close(t["@prolate_p_err"], 100 * np.sqrt(pro / 100 * (1 - pro / 100) / n), 1e-12, "prolate error")
    d = np.asarray(cat["delta_values"], float)
    close([t["@mean_delta"], t["@std_delta"], t["@min_delta"], t["@max_delta"]],
          [np.mean(d), np.std(d), np.min(d), np.max(d)], 1e-12, "delta")


def t_histograms():
    t = table()
    e, p = t["e"][t["bbks_valid"].astype(bool)], t["p"][t["bbks_valid"].astype(bool)]
    for name, v, lo in (("e", e, 0.0), ("p", p, -0.55)):
        edges = np.linspace(lo, 0.55, 23)
        counts, _ = np.histogram(v, bins=edges)
        assert np.array_equal(t[f"{name}_hist_edges"], edges), f"{name} edges"
        assert np.array_equal(t[f"{name}_hist"], counts), f"{name} histogram {t[f'{name}_hist']} vs {counts}"


def t_kdes():
    from scipy.stats import gaussian_kde
    t = table()
    ok = t["axis_valid"].astype(bool)
    ba, ca = t["ba"][ok], t["ca"][ok]
    x = np.linspace(0, 1.0, 200)
    X, Y = np.meshgrid(x, x)
    kde = gaussian_kde([ba, ca], bw_method="scott")
    inside = Y <= X
    Z = np.full(X.shape, np.nan)
    Z[inside] = kde(np.vstack([X[inside], Y[inside]]))
    close(t["kde_axis"], Z, TOL, "KDE of b/a, c/a")
    close(t["kde_axis_levels"], np.quantile(kde(np.vstack([ba, ca])), (0.05, 0.32, 0.5)), TOL, "axis levels")
    close(t["kde_axis_mean"], [np.mean(ba), np.mean(ca)], 1e-13, "axis mean")
    okb = t["bbks_valid"].astype(bool)
    e, p = t["e"][okb], t["p"][okb]
    em = 1.1 * max(0.5, float(np.max(e)))
    E, P = np.meshgrid(np.linspace(0, em, 200), np.linspace(-em, em, 400))
    kb = gaussian_kde([e, p], bw_method="scott")
    wedge = (P >= -E) & (P <= E)
    Zb = np.full(E.shape, np.nan)
    Zb[wedge] = kb(np.vstack([E[wedge], P[wedge]]))
    close(t["kde_bbks"], Zb, TOL, "KDE of e, p")
    close(t["kde_bbks_levels"], np.quantile(kb(np.vstack([e, p])), (0.05, 0.32, 0.5)), TOL, "e, p levels")
    x1 = np.linspace(0, 1, 400)
    close(t["kde1_ba"], gaussian_kde(ba, bw_method="scott")(x1), TOL, "KDE of b/a")
    close(t["kde1_ca"], gaussian_kde(ca, bw_method="scott")(x1), TOL, "KDE of c/a")


def t_theory():
    t = table()
    e, p, share = shape_pdf(n=121)
    close(t["theory_e"], e, 1e-15, "theory e")
    close(t["theory_p"], p, 1e-15, "theory p")
    close(t["theory_pdf"], share / ((e[1] - e[0]) * (p[1] - p[0])), TOL, "theory pdf")
    close(t["theory_pdf"].sum() * (e[1] - e[0]) * (p[1] - p[0]), 1, TOL, "its integral")
    outside = (np.abs(p) > e[:, None] + 1e-9) | (p < 3 * e[:, None] - 1 - 1e-9)                       # (BBKS's domain)
    assert not t["theory_pdf"][outside].any() and (t["theory_pdf"] >= 0).all()
    # the density above which 95, 68 and 50 per cent of the minima lie
    dense = np.sort(t["theory_pdf"], axis=None)[::-1]
    held = np.cumsum(dense) / dense.sum()
    close(t["theory_levels"], [dense[np.searchsorted(held, f)] for f in (0.95, 0.68, 0.5)], TOL, "theory levels")


def t_known_shapes():
    """A cigar, wide along one axis, and a pancake, wide along two, as Gaussian dips: with (width^2 + smoothing^2)^-1 as the
    curvatures, BBKS's p = -e (prolate) for the one and p = +e (oblate) for the other; T = 1 and T = 0."""
    n, smooth, dips = 64, 2.0, {(16, 16, 16): (8, 4, 4), (48, 48, 48): (4, 8, 8)}
    rho = np.ones((n, n, n))
    for at, widths in dips.items():
        rho -= 0.7 * np.exp(-0.5 * sum((d / w) ** 2 for d, w in zip(offsets(n, at), widths)))
    root = snapshot(TMP / "KNOWN" / "snapdir_099", 0.0, float(n), density=rho)
    t = shapes("--gate", "ellipsoid", smooth=smooth, root=root)
    cat = catalogue(t)
    rows = [int(np.flatnonzero((cat["coords"] == at).all(axis=1))[0]) for at in dips]
    for k, widths in zip(rows, dips.values()):
        low, mid, high = sorted(1 / (np.square(widths) + smooth ** 2))
        e, p = np.array([high - low, low - 2 * mid + high]) / (2 * (low + mid + high))
        assert abs(abs(p) - e) < 1e-12 and np.allclose([t["e"][k], t["p"][k]], [e, p], atol=0.01), (widths, t["e"][k], t["p"][k], e, p)
        assert np.allclose([t["ba"][k], t["ca"][k]], np.sqrt([low / mid, low / high]), atol=0.02), (widths, t["ba"][k], t["ca"][k])
    assert t["T"][rows[0]] > 0.98 and t["T"][rows[1]] < 0.02, t["T"][rows]
    assert len(t["e"]) == 2 and t["@prolate_p"] == t["@oblate_p"] == t["@prolate_T"] == t["@oblate_T"] == 50, (t["e"], t["@prolate_p"])


def t_another_smoothing():
    """A smoothing in cells of the grid at hand."""
    t2 = shapes(smooth=3.5)
    assert abs(t2["@sigma_cells"] - 3.5) < 1e-12 and t2["@n_voids"] < table()["@n_voids"], (t2["@sigma_cells"], t2["@n_voids"])


def t_light_catalogue():
    """--light-catalogue: the same numbers from a catalogue without raw-density radii and extrema, in a file of its
    own; a full one that is there is taken instead."""
    light, full = shapes("--light-catalogue", smooth=3.1), shapes(smooth=3.1)
    assert light["@catalogue"].endswith("_light.h5") and not full["@catalogue"].endswith("_light.h5"), \
        (light["@catalogue"], full["@catalogue"])
    assert set(light) == set(full) and full["@n_voids"] > 5, sorted(set(light) ^ set(full))
    for k in full:
        if k not in ("@catalogue", "@created"):
            assert np.array_equal(light[k], full[k], equal_nan=np.asarray(full[k]).dtype.kind == "f"), k
    assert shapes("--light-catalogue", smooth=3.1)["@catalogue"] == full["@catalogue"], "the full catalogue was not taken"


def t_scripts():
    """plot_contour_filter draws the tables: its figures, their legend (one entry per redshift) and the summary table."""
    import matplotlib.pyplot as plt
    import plot_contour_filter as C
    from dtfelib import config
    ids = sorted(config.SNAPSHOT_TO_REDSHIFT)[-2:]
    tables = [table(), shapes(smooth=3.5)]
    out = TMP / "contours"
    out.mkdir(exist_ok=True)
    C.OUTPUT_DIR = str(out)
    seen = {}
    orig = C.style.save_figure

    def spy(fig, path, **kw):
        leg = fig.axes[0].get_legend()
        seen[Path(path).name] = [x.get_text() for x in leg.get_texts()] if leg else []
        orig(fig, path, **kw)
    C.style.save_figure = spy
    try:
        C.create_evolution_summary(tables, ids)
    finally:
        C.style.save_figure = orig
    plt.close("all")
    for name in ("axis_ratios_contour.png", "bbks_contour.png", "c_a_distribution.png", "b_a_distribution.png",
                 "evolution_bbks_parameters.png", "evolution_prolate_fraction.png", "void_shape_table.txt"):
        assert (out / name).is_file(), name
    texts = seen["bbks_contour.png"]
    zs = sorted(((config.SNAPSHOT_TO_REDSHIFT[k], t) for k, t in zip(ids, tables)), key=lambda r: -r[0])
    assert texts == [f"redshift {z:.2f}" for z, _ in zs] + ["minima of a Gaussian field (BBKS)"], texts
    rows = (out / "void_shape_table.txt").read_text().splitlines()[2:]
    assert len(rows) == 2 and f"{zs[0][1]['@mean_e']:7.3f}" in rows[0] and f"{zs[0][1]['@prolate_p']:9.1f}" in rows[0], rows


def _box_config():
    """This process's config set to the synthetic box (96 Mpc, 1 Mpc cells, 2.5 cells smoothing); undo with the
    returned function."""
    from dtfelib import config, settings
    keep = (config.BOX_SIZE, config.CELL_SIZE, config.SMOOTHING_SIGMA_CELLS, config.SMOOTHING_SIGMA_MPC,
            config.FOOTPRINT_SIZE)
    config.BOX_SIZE, config.CELL_SIZE = BOX, BOX / N
    settings.set_smoothing(mpc=2.5)

    def undo():
        (config.BOX_SIZE, config.CELL_SIZE, config.SMOOTHING_SIGMA_CELLS, config.SMOOTHING_SIGMA_MPC,
         config.FOOTPRINT_SIZE) = keep
    return undo


def t_shape_filter_script():
    """plot_shape_filter draws the table of the process's catalogue: the scatter and histogram figures, the summary's
    numbers are the table's."""
    import matplotlib.pyplot as plt
    import plot_shape_filter as S
    from dtfelib import lamina
    undo = _box_config()
    try:
        t = lamina.shapes_of("SIM", "050", "ps", None, TMP, say=None)
        assert abs(t["@sigma_cells"] - 2.5) < 1e-9, t["@sigma_cells"]
        out = TMP / "shape_filter"
        S.OUTPUT_DIR = str(out)
        S.process_snapshot("050", Z, sim="SIM", method="ps", data_root=TMP)
    finally:
        undo()
        plt.close("all")
    d = out / "snapshot_050_z0.50"
    for name in ("void_axis_ratios_z0.50.png", "void_bbks_params_z0.50.png", "void_bbks_histograms_z0.50_e.png",
                 "void_bbks_histograms_z0.50_p.png"):
        assert (d / name).is_file(), name
    text = (d / "void_shape_analysis_summary_z0.50.txt").read_text()
    for want in (f"Total minima found: {t['@n_voids']}", f"Valid axis ratios (0 <= c/a <= b/a <= 1): {t['@n_axis']}",
                 f"b/a: {t['@mean_ba']:.3f} ± {t['@std_ba']:.3f}", f"Mean T: {t['@mean_T']:.3f} ± {t['@std_T']:.3f}",
                 f"Oblate shapes (p > 0.05): {t['@oblate_p']:.1f}%", f"Max density at voids: {t['@max_delta']:.3f}"):
        assert want in text, (want, text)


def t_smoothing_script():
    """plot_smoothing_comparison draws one table per smoothing: 5, 10 and 20 cells of a 512^3 grid of the box on this 96^3
    one, in Mpc, all with the default catalogue's footprint, each point at its own length (5 cells: 0.94 of a cell here), the
    dashed line at the default catalogue's; the text table's rows are those tables'."""
    import sys
    import matplotlib.pyplot as plt
    import plot_smoothing_comparison as M
    from dtfelib import cli, config
    argv, save, drawn = sys.argv, M.style.save_figure, {}

    def spy(fig, path, **kw):
        ax = fig.axes[0]
        drawn[Path(path).name] = [(np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)) for ln in ax.lines]
        save(fig, path, **kw)
    M.style.save_figure = spy
    try:
        sys.argv = ["plot_smoothing_comparison.py", "--sim", "SIM", "--snap", "50", "--estimator", "ps",
                    "--data-root", str(TMP)]
        M.main()
    finally:
        sys.argv, M.style.save_figure = argv, save
        cli.use_data_root(None)
        config.use_sim(os.environ["LAMINA_SIM"])
        plt.close("all")
    own = shapes(smooth=None)
    assert own["@sigma_mpc"] == 10 * BOX / 512 and own["@footprint"] == 3, (own["@sigma_mpc"], own["@footprint"])
    want = [own if s == 10 else shapes("--smooth-mpc", s * BOX / 512, "--footprint", own["@footprint"], smooth=None)
            for s in (5, 10, 20)]
    assert want[0]["@n_voids"] > want[1]["@n_voids"] > want[2]["@n_voids"] > 5, [t["@n_voids"] for t in want]
    out = Path(config.figures_path("smoothing_comparison", "SIM", "ps"))
    for name, attr in (("smoothing_n_voids.png", "@n_voids"), ("smoothing_mean_e.png", "@mean_e"),
                       ("smoothing_mean_p.png", "@mean_p"), ("smoothing_prolate_fraction.png", "@prolate_p"),
                       ("smoothing_prolate_fraction_T.png", "@prolate_T"), ("smoothing_mean_ca.png", "@mean_ca")):
        assert (out / name).is_file(), name
        (x, y), (dashed, _) = drawn[name]
        assert x.tolist() == [s * BOX / 512 for s in (5, 10, 20)] and y.tolist() == [t[attr] for t in want], (name, x, y)
        assert set(dashed.tolist()) == {own["@sigma_mpc"]}, (name, dashed)
    rows = (out / "smoothing_comparison.txt").read_text().splitlines()[2:]
    assert rows == [f"{Z:7.2f} {'050':>5} {s:6g} {t['@n_voids']:8d} {t['@mean_ca']:7.3f} {t['@mean_e']:7.3f} "
                    f"{t['@mean_p']:7.3f} {t['@prolate_p']:9.1f} {t['@prolate_T']:8.1f}" for s, t in zip((5, 10, 20), want)], rows


for name, fn in [("columns, counts, means, fractions", t_columns_and_stats), ("e and p histograms", t_histograms),
                 ("KDEs and their levels", t_kdes), ("BBKS's theory pdf and levels", t_theory),
                 ("a cigar is prolate, a pancake oblate, by p and by T", t_known_shapes),
                 ("another smoothing", t_another_smoothing),
                 ("a light catalogue gives the same table", t_light_catalogue), ("plot_contour_filter draws the tables", t_scripts),
                 ("plot_shape_filter draws the table", t_shape_filter_script),
                 ("plot_smoothing_comparison draws the tables", t_smoothing_script)]:
    check(name, fn)

raise SystemExit(summary())
