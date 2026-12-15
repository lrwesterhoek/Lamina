#!/usr/bin/env python3
"""The void-shape figures' conventions and levels (plot_contour_filter, plot_shape_filter, plot_smoothing_comparison):
  * prolate and oblate in BBKS's convention (lamina's e, p of the minimum's Hessian): a cigar has p = -e (prolate),
    a pancake p = +e (oblate); theory.shape_fractions counts p < -0.05 as prolate, p > 0.05 as oblate;
  * the theory curve is BBKS's joint (e, p) pdf of all Gaussian-field minima (theory.minima_shape_joint_pdf): unit
    integral, zero outside BBKS's domain, its marginals those of theory.minima_shape_pdf;
  * contour levels enclose the stated fractions: figures.grid_hdr_levels (mass of a gridded pdf) and
    figures.sample_hdr_levels (fraction of the samples), whatever the plotted window;
  * plot_contour_filter draws both contour figures and the prolate fraction from synthetic shapes.
Usage:  python3 tests/py_shape_figures_test.py      (exit 0 = pass)"""

from pathlib import Path

import numpy as np

from _harness import check, setup, summary

TMP = Path(setup("shape_figures_", paths=("python", "python/plot", "tests"), mpl_agg=True))


def ep_of(lam):
    """lamina's BBKS e, p of a minimum's Hessian eigenvalues (ascending): catalogue.cc's definition."""
    l1, l2, l3 = sorted(lam)
    tr = l1 + l2 + l3
    return (l3 - l1) / (2 * tr), (l1 - 2 * l2 + l3) / (2 * tr)


def t_convention():
    from dtfelib import theory
    e, p = ep_of((0.1, 1.0, 1.0))            # curvature small along one axis: the contour is long there, a cigar
    assert abs(p + e) < 1e-12 and e > 0.2, (e, p)
    e2, p2 = ep_of((0.1, 0.1, 1.0))          # long along two axes: a pancake
    assert abs(p2 - e2) < 1e-12, (e2, p2)
    pro, obl = theory.shape_fractions([p, p, p2, 0.0, np.nan])
    assert (pro, obl) == (50.0, 25.0), (pro, obl)
    assert all(np.isnan(theory.shape_fractions([])))


def t_theory():
    from dtfelib import theory
    j = theory.minima_shape_joint_pdf()
    e, p, pdf = j["e"], j["p"], j["pdf"]
    de, dp = e[1] - e[0], p[1] - p[0]
    assert abs(pdf.sum() * de * dp - 1.0) < 1e-9, pdf.sum() * de * dp
    E, P = np.meshgrid(e, p, indexing="ij")
    outside = (P > E) | np.where(E <= 0.25, P < -E, P < 3 * E - 1)
    assert not pdf[outside].any() and (pdf >= 0).all()
    m = theory.minima_shape_pdf()
    for grid, marg, ref_grid, ref in ((e, pdf.sum(axis=1) * dp, m["e"], m["pdf_e"]),
                                      (p, pdf.sum(axis=0) * de, m["p"], m["pdf_p"])):
        assert np.allclose(marg, np.interp(grid, ref_grid, ref), atol=0.02 * ref.max()), "a marginal differs"
    # high peaks are rounder: conditioned on nu = 3 the mean e is below all minima's
    hi = theory.minima_shape_joint_pdf(nu=np.array([3.0]), gamma=0.6)
    assert (hi["pdf"].sum(axis=1) * e).sum() < (pdf.sum(axis=1) * e).sum()


def t_levels():
    from dtfelib import figures as style
    x = np.linspace(-5, 5, 401)
    X, Y = np.meshgrid(x, x, indexing="ij")
    g = np.exp(-0.5 * (X ** 2 + Y ** 2))
    fr = (0.95, 0.68, 0.5)
    lv = style.grid_hdr_levels(g, fr)
    assert (np.diff(lv) > 0).all(), lv
    for f, level in zip(fr, lv):
        held = g[g >= level].sum() / g.sum()
        assert abs(held - f) < 2e-3, (f, held)
        # a 2D Gaussian's highest-density region holding f has radius sqrt(-2 ln(1 - f))
        assert abs(level - (1.0 - f)) < 3e-3, (f, level)
    rng = np.random.default_rng(1)
    s = rng.standard_normal((2, 20000))
    dens = np.exp(-0.5 * (s ** 2).sum(axis=0))
    ls = style.sample_hdr_levels(dens, fr)
    for f, level in zip(fr, ls):
        assert abs((dens >= level).mean() - f) < 1e-3, (f, (dens >= level).mean())
        assert abs(level - (1.0 - f)) < 0.02, (f, level)
    assert np.isnan(style.sample_hdr_levels([], fr)).all() and np.isnan(style.grid_hdr_levels(np.zeros(4), fr)).all()


def axes_of(e, p):
    """(b/a, c/a) of the contour around a minimum with BBKS (e, p): the eigenvalues lambda_1 <= lambda_2 <= lambda_3
    are tr x ((1 + p)/3 - e, (1 - 2p)/3, (1 + p)/3 + e) and the axes go as lambda^-1/2."""
    l1, l2, l3 = (1 + p) / 3 - e, (1 - 2 * p) / 3, (1 + p) / 3 + e
    return np.sqrt(l1 / l2), np.sqrt(l1 / l3)


def t_triaxiality():
    from dtfelib import theory
    # a cigar (p = -e) has b = c: T = 1; a pancake (p = +e) has a = b: T = 0; a sphere has none
    for e, want in ((0.2, 1.0), (0.1, 1.0)):
        ba, ca = axes_of(np.array(e), np.array(-e))
        assert abs(float(theory.triaxiality(ba, ca)) - want) < 1e-12
        ba, ca = axes_of(np.array(e), np.array(e))
        assert abs(float(theory.triaxiality(ba, ca))) < 1e-12
    assert np.isnan(theory.triaxiality(1.0, 1.0))
    # the thesis's mean axis ratios: p > 0 (BBKS oblate side) and yet T ~ 0.75 (prolate side by the axes)
    for ba, ca, p_want in ((0.68, 0.53, 0.017), (0.63, 0.43, 0.077)):
        l1, l2, l3 = 1.0, 1 / ba ** 2, 1 / ca ** 2
        p = (l1 - 2 * l2 + l3) / (2 * (l1 + l2 + l3))
        assert abs(p - p_want) < 1e-3, p
        assert 0.73 < float(theory.triaxiality(ba, ca)) < 0.76
    pro, obl = theory.triaxiality_fractions([0.99, 0.5, 0.8, np.nan], [0.5, 0.49, 0.5, 0.5])
    t = theory.triaxiality([0.99, 0.5, 0.8], [0.5, 0.49, 0.5])
    assert t[0] < 1 / 3 and t[1] > 2 / 3 and 1 / 3 < t[2] < 2 / 3, t
    assert (pro, obl) == (100 / 3, 100 / 3), (pro, obl)
    assert all(np.isnan(theory.triaxiality_fractions([], [])))


def t_contour_script():
    import plot_contour_filter as C
    from dtfelib import config
    rng = np.random.default_rng(2)

    def shapes(n, sign):
        """n voids of (e, p) with p of one sign (sign -1: prolate) and the axis ratios of those eigenvalues."""
        e = rng.uniform(0.1, 0.25, n)
        p = sign * e * rng.uniform(0.9, 0.99, n)         # |p| > 0.05 for every void, near the cigar / pancake edge
        ba, ca = axes_of(e, p)
        return {"axis_ratios": np.stack([ba, ca], axis=1), "bbks_params": np.stack([e, p], axis=1)}

    ids = sorted(config.SNAPSHOT_TO_REDSHIFT)[-2:]
    data = [shapes(300, -1.0), shapes(300, +1.0)]
    out = TMP / "contours"
    out.mkdir()
    C.plot_contour_axis_ratios(data, ids, output_path=out / "axis.png")
    import matplotlib.pyplot as plt
    seen = {}
    orig = C.save_figure

    def spy(fig, path, **kw):
        seen[Path(path).name] = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        orig(fig, path, **kw)
    C.save_figure = spy
    try:
        C.plot_contour_bbks(data, ids, output_path=out / "bbks.png")
    finally:
        C.save_figure = orig
    plt.close("all")
    assert (out / "axis.png").is_file() and (out / "bbks.png").is_file()
    texts = seen["bbks.png"]
    assert texts[0] == "Gaussian-field minima (BBKS)", texts
    # the data with p < 0 (cigars) are all prolate; the legend is ordered by decreasing z
    zs = sorted(((config.SNAPSHOT_TO_REDSHIFT[k], d) for k, d in zip(ids, data)), key=lambda t: -t[0])
    for text, (z, d) in zip(texts[1:], zs):
        pro = "100.0" if d["bbks_params"][0, 1] < 0 else "0.0"
        assert text.startswith(f"z = {z:.2f}: Pro={pro}%"), (text, z)
        assert f"(p); T: Pro={pro}%" in text, text
    rows = C.compute_snapshot_statistics(data, ids)
    assert sorted(r["prolate_frac"] for r in rows) == [0.0, 100.0], rows
    assert sorted(r["prolate_frac_T"] for r in rows) == [0.0, 100.0], rows
    assert sorted(r["oblate_frac_T"] for r in rows) == [0.0, 100.0], rows


check("prolate p < -0.05, oblate p > 0.05 (BBKS: a cigar has p = -e)", t_convention)
check("the theory curve: BBKS's joint (e, p) pdf of Gaussian-field minima (unit integral, domain, marginals)", t_theory)
check("triaxiality T of the axis ratios: cigar 1, pancake 0, fractions; the thesis ratios (p > 0, T ~ 0.75)",
      t_triaxiality)
check("contour levels enclose the stated fractions (gridded pdf, samples)", t_levels)
check("plot_contour_filter: both contour figures, the BBKS legend, prolate fractions", t_contour_script)
raise SystemExit(summary())
