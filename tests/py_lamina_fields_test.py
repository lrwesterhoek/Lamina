#!/usr/bin/env python3
"""The void catalogue and the field table of one output as the figure scripts read them from ./lamina, on a synthetic snapshot
folder (lognormal density, a header at z = 0.5), against NumPy's transforms in double and SciPy's filters (_plain_sums):
  * the catalogue (dtfelib.lamina.read_catalogue): the minima, contrasts, deep flags and positions; the Hessian's eigenvalues,
    axes and axis ratios; the yes/no columns as booleans, the frame ('cell_mpc', 'n_grid', 'box_mpc') and the settings as '@name';
  * reused while grid and settings match (the path read from either progress line); another smoothing gives its own minima;
  * LAMINA_VOID_GATE=ellipsoid reaches lamina as --gate ellipsoid (its own file);
  * plot_contour_filter's per-snapshot numbers come out of the lamina catalogue; a snapshot without grids is skipped.
The field table ('lamina fields', dtfelib.lamina.fields_at):
  * the critical points: the cells and values, the contrast's mean and spread, the Hessian's eigenvalues there and on the
    middle slices; the contrast's middle slices exactly, the potential's; the potential's maxima;
  * --tidal: the potential's second derivatives at the catalogue's voids, eigenvalues and axes;
  * a grid that does not fit in memory: the table of its 2^3 block averages, the voids in the same cells;
  * reused while grid and settings match; another gradient threshold, or a rebuilt catalogue, builds it again;
  * plot_PDF_CDF's counts and plot_tidal_correlation's alignments come out of the table.
Usage:  python3 tests/py_lamina_fields_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import shutil
from pathlib import Path

import numpy as np

import _plain_sums as plain
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_fields_", paths=("python", "python/plot"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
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


def frame(sigma=SIGMA):
    """config set to the synthetic snapshot's frame and smoothing (as a script's --smooth would)."""
    from dtfelib import config
    config.FIELD_RESOLUTION, config.CELL_SIZE, config.BOX_SIZE = N, BOX / N, BOX
    config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE = sigma, FOOTPRINT
    config.SMOOTHING_SIGMA_MPC = sigma * BOX / N


def quiet(*_):
    pass


def voids(sigma=SIGMA, say=quiet):
    """The catalogue at the smoothing and the gate of this process."""
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    from dtfelib import lamina
    frame(sigma)
    err = lamina.run("voids", *lamina.output_args("SIM", "050", "ps", None, TMP), *lamina.catalogue_args(), say=say)
    frame()
    return lamina.read_catalogue(lamina.catalogue_path(err))


_PLAIN = {}


def plainly():
    """The smoothed contrast, the size of its gradient and its Hessian, the potential and its Hessian."""
    if not _PLAIN:
        s = plain.smoothed(np.fromfile(SNAP / "ps_output.a_den", np.float32).reshape(N, N, N), SIGMA)
        phi = plain.potential(s, BOX)
        _PLAIN.update(delta=s, hessian=plain.derivatives(s)[1], phi=phi, tidal=plain.derivatives(phi)[1])
    return _PLAIN


def t_read_and_columns():
    cat = voids()
    for k in ("deep", "well_resolved", "edge", "distinct", "raw08_measured"):
        assert cat[k].dtype == bool, f"{k} is {cat[k].dtype}, not bool"
    assert float(cat["cell_mpc"]) == BOX / N and int(cat["n_grid"]) == N and float(cat["box_mpc"]) == BOX
    assert cat["@size_rule"] == "half_depth" and cat["@hessian"] == "double", (cat["@size_rule"], cat["@hessian"])
    for k in ("coords", "eigenvalues", "eigenvectors", "axis_ratios", "bbks_params", "delta_values", "positions_mpc",
              "semi_axes", "r_v_cells"):
        assert k in cat and len(cat[k]) == len(cat["coords"]), k


def t_minima():
    from dtfelib import config
    cat, p = voids(), plainly()
    at = np.argwhere(plain.minima(p["delta"], FOOTPRINT))
    assert len(at) > 20 and np.array_equal(cat["coords"], at), "the minima differ"
    d = p["delta"][tuple(at.T)]
    assert np.array_equal(np.asarray(cat["delta_values"], np.float32), d), "the contrasts"
    assert np.array_equal(cat["deep"], d < config.DEEP_VOID_THRESHOLD) and cat["deep"].any(), "the deep ones"
    assert np.array_equal(cat["positions_mpc"], at * BOX / N), "the positions"
    want, axes = np.linalg.eigh(p["hessian"][tuple(at.T)])
    assert rel(cat["eigenvalues"], want) < 1e-5, f"the eigenvalues differ by {rel(cat['eigenvalues'], want):.1e} of the largest"
    cos = np.abs(np.einsum("nki,nki->ni", cat["eigenvectors"], axes))
    assert cos.min() > 1 - 1e-6, f"an axis turned: |cos| {cos.min():.8f}"
    ok = ~np.isnan(cat["axis_ratios"]).any(axis=1)
    long = np.sort(1 / np.sqrt(np.abs(want)), axis=1)[:, ::-1]
    assert ok.sum() > 5 and np.allclose(cat["axis_ratios"][ok], (long[:, 1:] / long[:, :1])[ok], atol=1e-4), "the axis ratios"


def t_reuse_and_paths():
    from dtfelib import lamina
    voids()
    seen = []
    a = voids(say=seen.append)
    assert any(s.rstrip().endswith("(cached)") for s in seen), seen
    b = voids()
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in ("coords", "eigenvalues", "r_v_cells"))
    built = "lamina voids: 12 minima, 3 resolved -> /a b/c d/ps_output.voids.h5"
    cached = "lamina voids: /a b/c: d/ps_output.voids.h5 (cached)"
    assert lamina.catalogue_path(built) == Path("/a b/c d/ps_output.voids.h5")
    assert lamina.catalogue_path(cached) == Path("/a b/c: d/ps_output.voids.h5")
    assert lamina.catalogue_path("nothing here") is None


def t_other_smoothing():
    cat = voids(sigma=2.0)
    s = plain.smoothed(np.fromfile(SNAP / "ps_output.a_den", np.float32).reshape(N, N, N), 2.0)
    assert np.array_equal(cat["coords"], np.argwhere(plain.minima(s, FOOTPRINT))), "the minima at sigma 2 differ"
    assert len(cat["coords"]) > len(voids()["coords"]), "a finer smoothing has more"


def t_gate():
    from dtfelib import config
    config.VOID_GATE = "ellipsoid"           # what LAMINA_VOID_GATE=ellipsoid sets
    try:
        seen_gated = []
        gated = voids(say=seen_gated.append)
    finally:
        config.VOID_GATE = "none"
    seen = []
    cat = voids(say=seen.append)
    assert any("gatenone" in s for s in seen) and not any("gatenone" in s for s in seen_gated), (seen, seen_gated)
    assert np.array_equal(cat["coords"], gated["coords"])
    assert not (gated["well_resolved"] & ~cat["well_resolved"]).any(), "the ungated set lost a resolved void"


def t_script_numbers():
    import plot_contour_filter as C
    cat = voids()
    out = C.process_snapshot("050", Z, "SIM", "ps", None, str(TMP))
    assert out is not None, "plot_contour_filter found no catalogue"
    assert out["@n_voids"] == len(cat["coords"]), (out["@n_voids"], len(cat["coords"]))
    assert np.array_equal(out["ba"], cat["axis_ratios"][:, 0], equal_nan=True)
    assert np.array_equal(out["ca"], cat["axis_ratios"][:, 1], equal_nan=True)
    frame()
    assert C.process_snapshot("033", Z, "SIM", "ps", None, str(TMP)) is None, "a snapshot without grids was not skipped"


def rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)) if b.size else 0.0


_FL = {}


def fields_at(tidal=True, say=quiet):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    from dtfelib import lamina
    frame()
    return lamina.fields_at("SIM", "050", "ps", None, TMP, tidal=tidal, say=say)


def fields():
    if not _FL:
        _FL.update(fields_at())
    return _FL


def t_fields():
    fl, p = fields(), plainly()
    s, phi = p["delta"], p["phi"]
    assert abs(fl["@field_mean"] - s.mean(dtype=float)) < 1e-7 and abs(fl["@field_std"] / s.std(dtype=float) - 1) < 1e-6
    assert fl["@hessian"] == "double" and fl["@sigma_cells"] == SIGMA and fl["@footprint"] == FOOTPRINT
    for kind, at in plain.critical_points(s, FOOTPRINT).items():
        assert len(at) > 20 and np.array_equal(fl[f"{kind}_coords"], at), f"the {kind} differ ({len(fl[f'{kind}_coords'])} vs {len(at)})"
        assert np.array_equal(np.asarray(fl[f"{kind}_values"], np.float32), s[tuple(at.T)]), f"the {kind}' values"
        err = rel(fl[f"{kind}_eigenvalues"], np.linalg.eigvalsh(p["hessian"][tuple(at.T)]))
        assert err < 1e-5, f"the {kind}' eigenvalues differ by {err:.1e}"
    for d in (0, 1, 2):
        ev = np.linalg.eigvalsh(p["hessian"].take(N // 2, axis=d))
        for k, want in (("lambda1", ev[..., 0]), ("lambda2", ev[..., 1]), ("lambda3", ev[..., 2]), ("trace", ev.sum(-1)),
                        ("det", ev.prod(-1))):
            assert rel(fl[f"eig{d}_{k}"], want) < 1e-5, f"slice {d} {k} differs by {rel(fl[f'eig{d}_{k}'], want):.1e}"
        assert np.array_equal(np.asarray(fl[f"delta_slice{d}"], np.float32), s.take(N // 2, axis=d)), f"the contrast's slice {d}"
        assert rel(fl[f"phi_slice{d}"], phi.take(N // 2, axis=d)) < 1e-6, f"the potential's slice {d}"
    at = np.argwhere(plain.minima(-phi, FOOTPRINT))
    assert len(at) > 3 and np.array_equal(fl["phi_maxima_coords"], at), "the potential's maxima"
    assert rel(fl["phi_maxima_values"], phi[tuple(at.T)]) < 1e-6, "the potential at its maxima"


def t_fields_tidal():
    fl = fields()
    at = voids()["coords"]
    assert np.array_equal(fl["tidal_coords"], at), "the tidal frame is not at the catalogue's voids"
    want, axes = np.linalg.eigh(plainly()["tidal"][tuple(at.T)])
    assert rel(fl["tidal_eigenvalues"], want) < 1e-4, f"the tidal eigenvalues differ by {rel(fl['tidal_eigenvalues'], want):.1e}"
    cos = np.abs(np.einsum("nki,nki->ni", fl["tidal_eigenvectors"], axes))
    assert cos.min() > 1 - 1e-6, f"a tidal axis turned: |cos| {cos.min():.8f}"


def t_fields_reuse():
    from dtfelib import config, lamina
    fields()
    seen = []
    fields_at(say=seen.append)
    assert seen and seen[-1].rstrip().endswith("(cached)"), seen
    path = lamina.catalogue_path("".join(s.strip() + "\n" for s in seen))
    assert path is not None and path.suffix == ".h5" and path.is_file(), path
    old = config.GRADIENT_THRESHOLD
    config.GRADIENT_THRESHOLD = 0.2
    try:
        seen = []
        b = fields_at(tidal=False, say=seen.append)
    finally:
        config.GRADIENT_THRESHOLD = old
    assert not seen[-1].rstrip().endswith("(cached)") and b["@gradient_threshold"] == 0.2, seen
    for kind, at in plain.critical_points(plainly()["delta"], FOOTPRINT, 0.2).items():
        assert np.array_equal(b[f"{kind}_coords"], at), f"the {kind} at another threshold"
    a = fields_at()                                                   # built again: the threshold is config's again
    assert np.array_equal(a["saddle1_coords"], fields()["saddle1_coords"]) and a["@gradient_threshold"] == old
    cat = Path(a["@catalogue"])                                       # a rebuilt catalogue (another time): built again
    st = cat.stat()
    os.utime(cat, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    seen = []
    fields_at(say=seen.append)
    assert not seen[-1].rstrip().endswith("(cached)"), seen


def t_fields_other_box():
    """A grid whose box only '--box-mpc' gives: another box makes the table again (the smoothing in cells is the same)."""
    voids()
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
    voids()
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
    fields()
    import io as _io
    from contextlib import redirect_stdout
    from types import SimpleNamespace
    import plot_PDF_CDF as P
    import plot_tidal_correlation as T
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
    # a void's long axis is the eigenvector of the smallest |lambda|
    cat = voids()
    evals = np.asarray(cat["eigenvalues"])
    major = np.asarray(cat["eigenvectors"])[np.arange(len(evals)), :, np.argmin(np.abs(evals), axis=1)]
    tidal = np.linalg.eigh(plainly()["tidal"][tuple(cat["coords"].T)])[1]
    want = float(np.mean(np.abs(np.einsum("nk,nk->n", major, tidal[:, :, 0]))))
    # the axes agree to 1 - |cos| ~ 1e-8, but a void's |cos| moves with the transforms' rounding (FFTW against numpy's; up to
    # 5e-5 a void on macOS arm64): the mean to 1e-4
    assert abs(out["major_t3"]["mean"] - want) < 1e-4, (out["major_t3"]["mean"], want)


for name, fn in (("the catalogue as the scripts read it: columns, booleans, frame, settings", t_read_and_columns),
                 ("the minima, contrasts, positions, curvatures, axes and axis ratios of the smoothed contrast", t_minima),
                 ("reused while grid and settings match; the file named by either progress line", t_reuse_and_paths),
                 ("another smoothing gives its own minima", t_other_smoothing),
                 ("LAMINA_VOID_GATE=ellipsoid reaches lamina as --gate ellipsoid", t_gate),
                 ("plot_contour_filter's numbers from the lamina catalogue; no grids: skipped", t_script_numbers),
                 ("lamina fields: the critical points, eigenvalue slices, contrast and potential slices and the "
                  "potential's maxima", t_fields),
                 ("lamina fields --tidal: the tidal frame at the catalogue's voids", t_fields_tidal),
                 ("lamina fields reused while grid and settings match; another threshold or catalogue: built again",
                  t_fields_reuse),
                 ("lamina fields: another --box-mpc makes the table again", t_fields_other_box),
                 ("lamina fields --tidal with little memory: the block averages' own table, voids in the same cells; or refused",
                  t_fields_little_memory),
                 ("plot_PDF_CDF's counts and plot_tidal_correlation's alignments from the field table",
                  t_fields_scripts)):
    check(name, fn)
raise SystemExit(summary())
