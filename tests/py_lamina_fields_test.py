#!/usr/bin/env python3
"""The field figure scripts take their void catalogue from ./lamina (dtfelib.lamina.voids_of) instead of the Python
pipeline's products.voids(): on a synthetic snapshot folder (lognormal density, a header at z = 0.5),
  * the catalogue voids_of reads is the one 'lamina voids' wrote, in the Python catalogue's form: the same columns,
    the yes/no ones as booleans, the frame ('cell_mpc', 'n_grid', 'box_mpc') and the settings as '@name';
  * against products.voids(): the same minima, contrasts, deep flags and positions; the Hessian's eigenvalues to the
    float32 transform's rounding (lamina's default rules take it in double);
  * reused while grid and settings match (the path read from either progress line), and another smoothing
    (sigma_cells) gives pipeline.build_void_catalog's minima at that smoothing;
  * LAMINA_VOID_GATE=ellipsoid reaches lamina as --gate ellipsoid (its own file);
  * plot_contour_filter's per-snapshot numbers come out of the lamina catalogue; a snapshot without grids is skipped.
The field table ('lamina fields', dtfelib.pipeline.fields_of) against the Python products it replaces:
  * the critical points (pipeline.find_critical_points): the same cells and values, the contrast's mean and spread
    exactly, the Hessian's eigenvalues there to the float32 transform's rounding; the eigenvalue slices likewise; the
    contrast's middle slices exactly, the potential's to float32 rounding; the potential's maxima at the same cells;
  * --tidal: the tidal tensor's eigenvalues and eigen-frame at the catalogue's voids (pipeline.hessian_from_field of
    the potential, eigh_at_coords) to rounding, the frame's axes parallel;
  * a grid that does not fit in memory: the table of its 2^3 block averages, the voids in the same cells;
  * reused while grid and settings match; another gradient threshold, or a rebuilt catalogue, builds it again;
  * plot_PDF_CDF's counts and plot_tidal_correlation's alignments come out of the table.
Usage:  python3 tests/py_lamina_fields_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import shutil
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_fields_", paths=("python", "python/plot"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")      # the Python products' caches: never the real cache folder
N, SIGMA, FOOTPRINT, BOX, Z = 64, 3.0, 5, 64.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"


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


def frame():
    """config set to the synthetic snapshot's frame and smoothing (as a script's --smooth would)."""
    from dtfelib import config
    config.FIELD_RESOLUTION, config.CELL_SIZE, config.BOX_SIZE = N, BOX / N, BOX
    config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE = SIGMA, FOOTPRINT
    config.SMOOTHING_SIGMA_MPC = SIGMA * BOX / N


def products():
    from dtfelib import pipeline
    frame()
    return pipeline.products(50, sim="SIM", method="ps", data_root=str(TMP))


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


_PY = {}


def python_catalogue():
    """products.voids() of the same snapshot: the Python pipeline's catalogue (built once, from the grid)."""
    if not _PY:
        _PY.update(products().voids())
    return _PY


def quiet(*_):
    pass


def t_read_and_columns():
    need_lamina()
    from dtfelib import lamina
    cat = lamina.voids_of(products(), say=quiet)
    for k in ("deep", "well_resolved", "edge", "distinct", "raw08_measured"):
        assert cat[k].dtype == bool, f"{k} is {cat[k].dtype}, not bool"
    assert float(cat["cell_mpc"]) == BOX / N and int(cat["n_grid"]) == N and float(cat["box_mpc"]) == BOX
    assert cat["@size_rule"] == "half_depth" and cat["@hessian"] == "double", (cat["@size_rule"], cat["@hessian"])
    for k in ("coords", "eigenvalues", "eigenvectors", "axis_ratios", "bbks_params", "delta_values", "positions_mpc",
              "semi_axes", "r_v_cells"):
        assert k in cat and len(cat[k]) == len(cat["coords"]), k


def t_as_python():
    need_lamina()
    from dtfelib import lamina
    py = python_catalogue()
    cat = lamina.voids_of(products(), say=quiet)
    assert np.array_equal(cat["coords"], py["coords"]), "the minima differ"
    for k in ("delta_values", "deep", "positions_mpc"):
        assert np.array_equal(np.asarray(cat[k]), np.asarray(py[k])), f"{k} differs"
    ev, er = cat["eigenvalues"], np.asarray(py["eigenvalues"])
    err = np.max(np.abs(ev - er)) / np.max(np.abs(er))
    assert err < 1e-3, f"eigenvalues differ by {err:.2e} of the largest"
    ok = ~np.isnan(np.asarray(py["axis_ratios"])).any(axis=1) & ~np.isnan(cat["axis_ratios"]).any(axis=1)
    assert ok.sum() > 5, "too few shapes to compare"
    assert np.allclose(cat["axis_ratios"][ok], np.asarray(py["axis_ratios"])[ok], rtol=1e-3, atol=1e-4)


def t_reuse_and_paths():
    need_lamina()
    from dtfelib import lamina
    seen = []
    a = lamina.voids_of(products(), say=seen.append)
    assert any(s.rstrip().endswith("(cached)") for s in seen), seen
    b = lamina.voids_of(products(), say=quiet)
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in ("coords", "eigenvalues", "r_v_cells"))
    built = "lamina voids: 12 minima, 3 resolved -> /a b/c d/ps_output.voids.h5"
    cached = "lamina voids: /a b/c: d/ps_output.voids.h5 (cached)"
    assert lamina.catalogue_path(built) == Path("/a b/c d/ps_output.voids.h5")
    assert lamina.catalogue_path(cached) == Path("/a b/c: d/ps_output.voids.h5")
    assert lamina.catalogue_path("nothing here") is None


def t_other_smoothing():
    need_lamina()
    from dtfelib import lamina, pipeline, gridtools as dtfe
    p = products()
    cat = lamina.voids_of(p, sigma_cells=2.0, say=quiet)
    frame()
    delta_s = dtfe.smooth_field(dtfe.calculate_density_contrast(p.density_raw), sigma=2.0)
    ref = pipeline.build_void_catalog(delta_s, pipeline.hessian_from_field(delta_s))
    assert np.array_equal(cat["coords"], ref["coords"]), "the minima at sigma 2 differ"
    assert abs(float(cat["@sigma_cells"]) - 2.0) < 1e-12 if "@sigma_cells" in cat else True


def t_gate():
    need_lamina()
    from dtfelib import lamina, config
    config.VOID_GATE = "ellipsoid"           # what LAMINA_VOID_GATE=ellipsoid sets
    try:
        seen_gated = []
        gated = lamina.voids_of(products(), say=seen_gated.append)
    finally:
        config.VOID_GATE = "none"
    seen = []
    cat = lamina.voids_of(products(), say=seen.append)
    assert any("gatenone" in s for s in seen) and not any("gatenone" in s for s in seen_gated), (seen, seen_gated)
    assert np.array_equal(cat["coords"], gated["coords"])
    assert not (gated["well_resolved"] & ~cat["well_resolved"]).any(), "the ungated set lost a resolved void"


def t_script_numbers():
    need_lamina()
    import plot_contour_filter as C
    from dtfelib import lamina
    frame()
    out = C.process_snapshot("050", Z, "SIM", "ps", None, str(TMP))
    assert out is not None, "plot_contour_filter found no catalogue"
    cat = lamina.voids_of(products(), say=quiet)
    assert out["@n_voids"] == len(cat["coords"]), (out["@n_voids"], len(cat["coords"]))
    assert np.array_equal(out["ba"], cat["axis_ratios"][:, 0], equal_nan=True)
    assert np.array_equal(out["ca"], cat["axis_ratios"][:, 1], equal_nan=True)
    frame()
    assert C.process_snapshot("033", Z, "SIM", "ps", None, str(TMP)) is None, "a snapshot without grids was not skipped"


def rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)) if b.size else 0.0


_FL = {}


def fields(tidal=True):
    if tidal not in _FL:
        from dtfelib import pipeline
        _FL[tidal] = pipeline.fields_of(products(), tidal=tidal, say=quiet)
    return _FL[tidal]


def t_fields_as_python():
    need_lamina()
    fl = fields()
    p = products()
    cp = p.critical_points()
    assert fl["@field_mean"] == cp["field_mean"] and fl["@field_std"] == cp["field_std"], "the contrast's mean or spread"
    assert fl["@hessian"] == "double" and fl["@sigma_cells"] == SIGMA and fl["@footprint"] == FOOTPRINT
    for t in ("minima", "maxima", "saddle1", "saddle2"):
        c, r = fl[f"{t}_coords"], cp[t]["coords"]
        assert len(r) > 0 and np.array_equal(c, r), f"the {t} differ ({len(c)} vs {len(r)})"
        assert np.array_equal(np.asarray(fl[f"{t}_values"], dtype=np.float32), cp[t]["values"]), f"the {t}' values"
        err = rel(fl[f"{t}_eigenvalues"], cp[t]["eigenvalues"])
        assert err < 1e-4, f"the {t}' eigenvalues differ by {err:.1e}"
    es, ds, ps = p.eigen_slices(), p.delta_slices(), p.phi_slices()
    for d in (0, 1, 2):
        for k in ("lambda1", "lambda2", "lambda3", "trace", "det"):
            err = rel(fl[f"eig{d}_{k}"], es[d][k])
            assert err < 1e-4, f"slice {d} {k} differs by {err:.1e}"
        assert np.array_equal(np.asarray(fl[f"delta_slice{d}"], dtype=np.float32), ds[d]), f"delta slice {d}"
        err = rel(fl[f"phi_slice{d}"], ps[d])
        assert err < 1e-6, f"potential slice {d} differs by {err:.1e}"
    pm = p.phi_maxima()
    assert len(pm["coords"]) > 0 and np.array_equal(fl["phi_maxima_coords"], pm["coords"]), "the potential's maxima"
    err = rel(fl["phi_maxima_values"], pm["values"])
    assert err < 1e-6, f"the potential at its maxima differs by {err:.1e}"


def t_fields_tidal():
    need_lamina()
    from dtfelib import lamina, pipeline
    fl = fields()
    cat = lamina.voids_of(products(), say=quiet)
    assert np.array_equal(fl["tidal_coords"], cat["coords"]), "the tidal frame is not at the catalogue's voids"
    p = products()
    tev, tvec = pipeline.eigh_at_coords(pipeline.hessian_from_field(p.phi), cat["coords"])
    err = rel(fl["tidal_eigenvalues"], tev)
    assert err < 1e-4, f"the tidal eigenvalues differ by {err:.1e}"
    cos = np.abs(np.einsum("nki,nki->ni", fl["tidal_eigenvectors"], tvec))
    assert cos.min() > 1 - 1e-6, f"a tidal axis turned: |cos| {cos.min():.8f}"


def t_fields_reuse():
    need_lamina()
    import os as _os
    from dtfelib import config, lamina, pipeline
    fields()
    seen = []
    pipeline.fields_of(products(), tidal=True, say=seen.append)
    assert seen and seen[-1].rstrip().endswith("(cached)"), seen
    path = lamina.catalogue_path("".join(s.strip() + "\n" for s in seen))
    assert path is not None and path.suffix == ".h5" and path.is_file(), path
    old = config.GRADIENT_THRESHOLD
    config.GRADIENT_THRESHOLD = 0.2
    try:
        seen = []
        b = pipeline.fields_of(products(), say=seen.append)
    finally:
        config.GRADIENT_THRESHOLD = old
    assert not seen[-1].rstrip().endswith("(cached)") and b["@gradient_threshold"] == 0.2, seen
    a = pipeline.fields_of(products(), tidal=True, say=quiet)          # built again: the threshold is config's again
    assert np.array_equal(a["minima_coords"], fields()["minima_coords"]) and a["@gradient_threshold"] == old
    cat = Path(a["@catalogue"])                                       # a rebuilt catalogue (another time): built again
    st = cat.stat()
    _os.utime(cat, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    seen = []
    pipeline.fields_of(products(), tidal=True, say=seen.append)
    assert not seen[-1].rstrip().endswith("(cached)"), seen


def t_fields_other_box():
    """A grid whose box only '--box-mpc' gives: another box makes the table again (the smoothing in cells is the same)."""
    need_lamina()
    from dtfelib import lamina
    bare = TMP / "bare"
    bare.mkdir()
    shutil.copy(SNAP / "ps_output.a_den", bare / "ps_output.a_den")
    seen, tables = [], []
    for box in ("100", "200", "200"):
        said = []
        lamina.run("fields", bare / "ps_output", "-o", bare / "f.h5", "--box-mpc", box, "--smooth-cells", "4", say=said.append)
        seen.append(any(s.rstrip().endswith("(cached)") for s in said))
        tables.append(lamina.read_table(bare / "f.h5"))
    assert seen == [False, False, True], seen
    assert [t["@box_mpc"] for t in tables] == [100.0, 200.0, 200.0] and tables[1]["@cell_mpc"] == 200.0 / N, [t["@box_mpc"] for t in tables]


def t_fields_little_memory():
    """A grid that does not fit in memory: the table of its 2^3 block averages and of the voids in them, that of an output
    which holds these averages to the last bit; the grid itself where the blocks would be too coarse for the smoothing, or
    with --coarsen 1; refused with the memory it needs where that does not fit either."""
    need_lamina()
    from dtfelib import lamina
    averaged = TMP / "AVG" / "SIM" / "snapdir_050"
    averaged.mkdir(parents=True)
    shutil.copy(SNAP / "combined_050.hdf5", averaged)
    rho = np.fromfile(SNAP / "ps_output.a_den", np.float32).reshape(N // 2, 2, N // 2, 2, N // 2, 2)
    rho.mean(axis=(1, 3, 5), dtype=np.float64).astype(np.float32).tofile(averaged / "ps_output.a_den")

    def fields(name, snap, free, *args):
        os.environ["LAMINA_FREE_GB"] = free
        try:
            err = lamina.run("fields", snap / "ps_output", "--tidal", "--cache-dir", TMP / f"little_{name}", *args, say=quiet)
        finally:
            del os.environ["LAMINA_FREE_GB"]
        return lamina.read_table(lamina.catalogue_path(err)), Path(lamina.catalogue_path(err)).name

    def same(a, b, but=()):
        assert set(a) - set(b) <= set(but) and set(b) <= set(a), set(a) ^ set(b)
        for k in b:
            if k not in ("@grid", "@grid_size", "@grid_mtime_ns", "@catalogue", "@catalogue_mtime_ns"):
                assert np.array_equal(a[k], b[k]), k
    little = repr(4.003e9 / 2 ** 30)           # 29 bytes a cell beside 4e9 kept free: 32^3 cells fit, not 64^3
    a, name = fields("averages", SNAP, little, "--smooth-cells", "8")
    assert name.endswith("_s8Mpc_avg2.h5") and "_avg2" in a["@catalogue"] and a["@n_grid"] == N // 2 and a["@coarsen"] == 2, (name, a["@n_grid"])
    b, name = fields("of_averages", averaged, "", "--smooth-cells", "4")
    assert name.endswith("_s8Mpc.h5") and len(b["tidal_coords"]) > 0 and "@coarsen" not in b, name
    same(a, b, ("@coarsen",))
    asked, name = fields("asked", SNAP, "", "--smooth-cells", "8", "--coarsen", "2")
    same(asked, a)
    for args, free in ((("--smooth-cells", "6"), little), (("--smooth-cells", "8", "--coarsen", "1"), "0.001")):
        whole, name = fields("whole", SNAP, free, *args)
        assert whole["@n_grid"] == N and "_avg" not in name + whole["@catalogue"] and "@coarsen" not in whole, name
        same(whole, fields("roomy", SNAP, "", *args[:2])[0])
    try:
        fields("no_room", SNAP, "0.001", "--smooth-cells", "6")
        raise AssertionError("ran without the memory it needs")
    except RuntimeError as e:
        assert f"of memory for a {N}^3 grid" in str(e) and "is available" in str(e), e
    assert not list((TMP / "little_no_room").glob("*.h5")), "a file was written"


def t_fields_scripts():
    need_lamina()
    import io as _io
    from contextlib import redirect_stdout
    from types import SimpleNamespace
    import plot_PDF_CDF as P
    import plot_tidal_correlation as T
    from dtfelib import lamina, pipeline
    frame()
    fl = fields()
    P.OUTPUT_DIR = str(TMP / "fig_pdf")
    args = SimpleNamespace(sim="SIM", method="ps", prefix=None, data_root=str(TMP))
    with redirect_stdout(_io.StringIO()):
        row = P.process_snapshot("050", Z, args)
    assert row is not None, "plot_PDF_CDF found no field table"
    counts = {k: len(fl[f"{t}_coords"]) for k, t in (("minima", "minima"), ("maxima", "maxima"),
                                                      ("1saddle", "saddle1"), ("2saddle", "saddle2"))}
    total = sum(counts.values())
    for k, c in counts.items():
        assert row[k] == float(f"{100.0 * c / total:.1f}"), (k, row[k], c, total)
    summ = next((TMP / "fig_pdf").rglob("critical_point_analysis_summary_*.txt")).read_text()
    assert f"Minima: {counts['minima']} " in summ and f"Footprint / dedup distance: {FOOTPRINT}" in summ, summ[:600]
    frame()
    with redirect_stdout(_io.StringIO()):
        out = T.analyze_snapshot("050", Z, TMP / "fig_tidal", "SIM", "ps", None, str(TMP))
    assert out is not None and out["n"] >= 10, out
    cat = lamina.voids_of(products(), say=quiet)
    # the old script's void axes: the eigenvector of the smallest |lambda| (major) and of the largest (minor)
    evals, evecs = np.asarray(cat["eigenvalues"], dtype=float), np.asarray(cat["eigenvectors"], dtype=float)
    rows = np.arange(len(evals))
    major = evecs[rows, :, np.argmin(np.abs(evals), axis=1)]
    major /= np.linalg.norm(major, axis=1, keepdims=True)
    _, tvec = pipeline.eigh_at_coords(pipeline.hessian_from_field(products().phi), cat["coords"])
    want = float(np.mean(np.clip(np.abs(np.einsum("nk,nk->n", major, tvec[:, :, 0])), 0, 1)))
    # the axes agree to 1 - |cos| ~ 1e-8, but each void's |cos| with its own major axis moves with the transforms'
    # rounding (FFTW against numpy's; up to 5e-5 a void on macOS arm64): the mean to 1e-4
    assert abs(out["major_t3"]["mean"] - want) < 1e-4, (out["major_t3"]["mean"], want)


for name, fn in (("voids_of reads lamina's catalogue as the Python catalogue's dict", t_read_and_columns),
                 ("the same minima, contrasts and flags as products.voids(); eigenvalues to rounding", t_as_python),
                 ("reused while grid and settings match; the file named by either progress line", t_reuse_and_paths),
                 ("another smoothing gives build_void_catalog's minima", t_other_smoothing),
                 ("LAMINA_VOID_GATE=ellipsoid reaches lamina as --gate ellipsoid", t_gate),
                 ("plot_contour_filter's numbers from the lamina catalogue; no grids: skipped", t_script_numbers),
                 ("lamina fields: the critical points, eigenvalue slices, contrast and potential slices and the "
                  "potential's maxima of the Python products, to rounding", t_fields_as_python),
                 ("lamina fields --tidal: the tidal frame at the catalogue's voids, to rounding", t_fields_tidal),
                 ("lamina fields reused while grid and settings match; another threshold or catalogue: built again",
                  t_fields_reuse),
                 ("lamina fields: another --box-mpc makes the table again", t_fields_other_box),
                 ("lamina fields --tidal with little memory: the block averages' own table, voids in the same cells; or refused",
                  t_fields_little_memory),
                 ("plot_PDF_CDF's counts and plot_tidal_correlation's alignments from the field table",
                  t_fields_scripts)):
    check(name, fn)
raise SystemExit(summary())
