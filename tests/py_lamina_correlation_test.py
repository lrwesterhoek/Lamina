#!/usr/bin/env python3
"""'lamina correlation' (the voids' marked correlations) against the Python plot_marked_correlation_BBKS computed
them with (tests/_correlation_ref.py), on a synthetic snapshot folder (lognormal density, a header at z = 0.5):
  * the separations, the pairs per window and the marks' means and spreads exactly; the four curves and their bands
    over the same 200 reassignments (numpy's default_rng(seed).permutation) to rounding;
  * --max-sep and another seed reach the table; a catalogue with fewer than 10 marked voids is refused; the seed
    moves the bands only;
  * plot_marked_correlation_BBKS draws the table: its four panels and its summary, the numbers from the table.
Usage:  python3 tests/py_lamina_correlation_test.py      (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_correlation_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
N, SIGMA, FOOTPRINT, BOX, Z = 64, 3.0, 5, 64.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"
PERM = 200


def make_snapshot():
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(5)
    SNAP.mkdir(parents=True)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    rho = np.exp(1.3 * g / g.std())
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


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


def quiet(*_):
    pass


def table(*extra, seed=92, name="t.h5"):
    from dtfelib import lamina
    out = TMP / name
    lamina.run("correlation", SNAP / "ps_output", "-o", out, "--smooth-cells", repr(SIGMA), "--footprint",
               str(FOOTPRINT), "--seed", str(seed), "--permutations", str(PERM), *extra, say=quiet)
    return lamina.read_table(out)


def reference(t, seed=92, r_max=None):
    """The old Python's four curves and bands from the table's own catalogue."""
    import _correlation_ref as R
    from dtfelib import lamina
    cat = lamina.read_catalogue(t["@catalogue"])
    R.BOX_SIZE = BOX
    R.R_MAX = float(3 ** 0.5 / 2 * BOX) if r_max is None else r_max
    R.N_PERM = PERM
    pos, e, p, major = R.void_sample(cat)
    n = len(pos)
    ii, jj, dist = R.pair_geometry(pos)
    r_eval, members, counts = R.build_windows(dist)
    rng = np.random.default_rng(seed)
    perm_rows = np.stack([rng.permutation(n) for _ in range(PERM)])
    out = {"n": n, "pairs": len(dist), "r": r_eval, "counts": counts, "e": e, "p": p}
    for marks, stem in ((e, "ellipticity_correlation"), (p, "prolateness_correlation")):
        out[stem] = R.curve_with_band(R.pearson_curves, marks[None, :], lambda a, b, m=marks: m[perm_rows[a:b]],
                                      ii, jj, members)
    out["marked_M_ellipticity"] = R.curve_with_band(R.mcf_curves, e[None, :], lambda a, b: e[perm_rows[a:b]],
                                                    ii, jj, members)
    A = np.abs(major @ major.T)
    out["orientation_correlation"] = R.curve_with_band(
        lambda rows, *a: R.alignment_curves(rows, A, ii, jj, members), np.arange(n)[None, :],
        lambda a, b: perm_rows[a:b], ii, jj, members)
    return out


STATS = ("ellipticity_correlation", "prolateness_correlation", "marked_M_ellipticity", "orientation_correlation")


def same_curves(t, ref):
    for stem in STATS:
        for sfx, want in zip(("", "_lo", "_hi"), ref[stem]):
            got = t[stem + sfx]
            assert np.array_equal(np.isnan(got), np.isnan(want)), f"{stem}{sfx}: other windows are empty"
            f = np.isfinite(want)
            assert f.sum() > 10, f"{stem}{sfx}: too few windows to compare"
            err = float(np.max(np.abs(got[f] - want[f])))
            assert err < 1e-12, f"{stem}{sfx} differs by {err:.1e}"


def t_as_python():
    need_lamina()
    t = table()
    ref = reference(t)
    assert t["@n_voids"] == ref["n"] >= 10 and t["@n_pairs"] == ref["pairs"], (t["@n_voids"], ref["n"])
    assert np.array_equal(t["r"], ref["r"]) and np.array_equal(t["pairs"], ref["counts"]), "the windows differ"
    assert t["@n_masked"] == int(np.sum(ref["counts"] < 20))
    assert t["@e_mean"] == np.mean(ref["e"]) and t["@e_std"] == np.std(ref["e"]), "the ellipticity's mean or spread"
    assert t["@p_mean"] == np.mean(ref["p"]) and t["@p_std"] == np.std(ref["p"]), "the prolateness' mean or spread"
    same_curves(t, ref)


def t_options():
    need_lamina()
    from dtfelib import lamina
    t = table("--max-sep", "30", seed=7, name="m.h5")
    assert t["@max_sep"] == 30.0 and t["r"][-1] == 30.0 and t["@seed"] == 7
    same_curves(t, reference(t, seed=7, r_max=30.0))
    try:
        lamina.run("correlation", SNAP / "ps_output", "-o", TMP / "few.h5", "--smooth-cells", "12", "--footprint", "31",
                   say=quiet)
        raise AssertionError("a catalogue of fewer than 10 marked voids was measured")
    except RuntimeError as e:
        assert "valid shape marks" in str(e), e


def t_seed():
    """The seed moves only the bands (the reassignments), never the measured curves. That the reassignments are
    numpy's own default_rng(seed).permutation, draw for draw, is t_as_python's: its bands equal the reference's."""
    need_lamina()
    a, b = table(seed=1, name="s1.h5"), table(seed=2, name="s2.h5")
    assert not np.array_equal(a["orientation_correlation_lo"], b["orientation_correlation_lo"], equal_nan=True)
    for stem in STATS:
        assert np.array_equal(a[stem], b[stem], equal_nan=True), stem


def t_script():
    need_lamina()
    import io as _io
    from contextlib import redirect_stdout
    from types import SimpleNamespace
    from dtfelib import config
    import plot_marked_correlation_BBKS as M
    config.FIELD_RESOLUTION, config.CELL_SIZE, config.BOX_SIZE = N, BOX / N, BOX
    config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE = SIGMA, FOOTPRINT
    config.SMOOTHING_SIGMA_MPC = SIGMA * BOX / N
    M.OUTPUT_DIR = str(TMP / "fig")
    M.N_PERM = PERM
    args = SimpleNamespace(sim="SIM", method="ps", prefix=None, data_root=str(TMP))
    buf = _io.StringIO()
    with redirect_stdout(buf):
        ok = M.process_snapshot("050", Z, args)
    assert ok is True, buf.getvalue()[-800:]
    d = TMP / "fig" / f"snapshot_050_z{Z:.2f}"
    pngs = sorted(x.name for x in d.glob("*.png"))
    assert len(pngs) == 4 and all(any(x.startswith(s) for x in pngs) for s in STATS), pngs
    text = next(d.glob("analysis_summary_*.txt")).read_text()
    t = table(seed=config.CORRELATION_SEED + 50, name="script.h5")
    assert f"Voids: {t['@n_voids']}   Pairs: {t['@n_pairs']}" in text, text[:400]
    assert f"Mean ellipticity e: {t['@e_mean']:.3f} +/- {t['@e_std']:.3f}" in text, text[:600]
    with redirect_stdout(_io.StringIO()):
        assert M.process_snapshot("033", Z, args) is None, "a snapshot without grids was not skipped"


for name, fn in (("the windows, the marks' statistics exactly; the four curves and bands as the old Python's",
                  t_as_python),
                 ("--max-sep and --seed reach the table; fewer than 10 marked voids: refused", t_options),
                 ("another seed: other bands, the same curves", t_seed),
                 ("plot_marked_correlation_BBKS draws the table: four panels and the summary", t_script)):
    check(name, fn)
raise SystemExit(summary())
