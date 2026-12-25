#!/usr/bin/env python3
"""Tests for ./lamina skeleton (src/analysis/tool_skeleton.cc) against dtfelib.skeleton and plot_caustic_skeleton's
old void_block (the Python that computed the skeleton before the script only drew; kept as the reference), on a
synthetic PS-DTFE snapshot with a caustic_class grid, streams, hidden streams and a density with voids:
  * the fractions of the exclusive classes, indicators and cumulative masks (volume and mass): exactly;
  * the periodic components of the sheet, line and node masks at 6-, 18- and 26-connectivity: counts, largest share,
    top sizes and volumes exactly, their masses exactly (as a set within equal sizes: the order of equal-sized
    components is lamina's own);
  * the class and fold maps of the middle z slice; the cusp bits' presence; the fold's sources;
  * --per-void: per distinct (or every, --keep-overlaps) well-resolved void the shell fold and sheet fractions and the
    nearest sheet within the cut-out (r_v and r_eff), the medians: exactly; with --sheet-min-density and
    --min-component / --min-component-mass the filtered sheet (skeleton.filter_components' counts);
  * the random-sphere null (numpy's default_rng draws): every draw's medians and the z-scores, exactly;
  * plot_caustic_skeleton draws the table: its .json / .txt / _voids.npz carry the table's numbers.
Usage:  python3 tests/py_lamina_skeleton_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import io
import json
import os
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_skeleton_", paths=("python", "python/plot"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
N, BOX, Z = 48, 48.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"
CAT_ARGS = ["--smooth-cells", "2", "--footprint", "5"]


def make_snapshot():
    import h5py
    from scipy import ndimage
    from dtfelib.io import CAUSTIC_PARITY_POS, CAUSTIC_PARITY_NEG, CAUSTIC_COLLAPSE, CAUSTIC_CUSP, CAUSTIC_DEGENERATE
    rng = np.random.default_rng(3)
    SNAP.mkdir(parents=True)
    with h5py.File(SNAP / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = BOX * 1000.0, Z, 0.6774, 1
        h["NumPart_ThisFile"], h["MassTable"] = np.array([0, N ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    g /= g.std()
    rho = np.exp(1.2 * g)
    rho = (rho / rho.mean()).astype(np.float32)
    rho.tofile(SNAP / "ps_output.a_den")
    # the collapse class by density (walls, filaments, nodes in the dense parts, k = 0 in the voids, a few empty
    # cells), parity bits on the k >= 1 cells, some umbilic and cusp bits
    k = np.digitize(g, [-1.6, 1.0, 1.8, 2.4])                     # 0 .. 4: 0 = nothing deposited
    cc = np.zeros((N, N, N), np.int64)
    for kk in range(4):
        cc[k == kk + 1] |= CAUSTIC_COLLAPSE[kk]
    cc[k >= 2] |= CAUSTIC_PARITY_POS
    cc[(k >= 2) & (rng.random((N, N, N)) < 0.6)] |= CAUSTIC_PARITY_NEG
    cc[rng.random((N, N, N)) < 0.01] |= CAUSTIC_DEGENERATE
    cc[rng.random((N, N, N)) < 0.003] |= CAUSTIC_CUSP
    cc.astype(np.float32).tofile(SNAP / "ps_output.causticClass")
    streams = np.where(k >= 3, 3.0, 1.0).astype(np.float32)
    streams[rng.random((N, N, N)) < 0.02] = 1.0005                  # within the tolerance: single
    streams.tofile(SNAP / "ps_output.a_streams")
    hidden = np.where(rng.random((N, N, N)) < 0.01, 1.0, 0.0).astype(np.float32)
    hidden.tofile(SNAP / "ps_output.a_hidden_streams")


make_snapshot()
_T = {}


def table(*extra, cat=CAT_ARGS):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    key = (*map(str, extra), *cat)
    if key not in _T:
        from dtfelib import lamina
        out = TMP / f"skel_{len(_T)}.h5"
        lamina.run("skeleton", SNAP, "--estimator", "ps", "-o", out, *cat, *extra, say=None)
        _T[key] = lamina.read_table(out)
    return _T[key]


def oracle_inputs():
    from dtfelib import FieldSet
    fs = FieldSet(SNAP, method="ps")
    cc = np.rint(fs.load("caustic_class")).astype(np.int32)
    return fs, cc, fs.fold_mask(), fs.density(units="mean")


def catalogue():
    from dtfelib import lamina
    if "cat" not in _T:
        err = lamina.run("voids", SNAP, "--estimator", "ps", *CAT_ARGS, say=None)
        _T["cat"] = lamina.read_catalogue(lamina.catalogue_path(err))
    return _T["cat"]


def same(a, b, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and np.array_equal(a, b, equal_nan=True), (what, a[:6], b[:6])


def t_fractions_components():
    from dtfelib import skeleton as sk
    fs, cc, fold, den = oracle_inputs()
    for conn in (26, 18, 6):
        t = table("--connectivity", conn)
        want = sk.skeleton_summary(cc, den, cell_mpc=fs.cell_mpc, connectivity=conn, fold=fold)
        groups, names = list(t["@fraction_groups"]), list(t["@fraction_names"])
        for i, (g, nm) in enumerate(zip(groups, names)):
            w = want["fractions"][g][nm]
            assert t["fraction_volume"][i] == w["volume"] and t["fraction_mass"][i] == w["mass"], (g, nm, t["fraction_volume"][i], w)
        assert sorted(zip(groups, names)) == sorted((g, nm) for g in want["fractions"] for nm in want["fractions"][g])
        assert bool(t["@cusp_bits_present"]) == want["cusp_bits_present"] is True
        for nm in ("sheet", "line", "node"):
            w = want["components"][nm]
            assert t[f"@{nm}_n"] == w["n"] and t[f"@{nm}_largest_fraction"] == w["largest_fraction"], (conn, nm, t[f"@{nm}_n"], w["n"])
            same(t[f"{nm}_top_cells"], w["top_cells"], (conn, nm))
            same(t[f"{nm}_top_volume_mpc3"], w["top_volume_mpc3"], (conn, nm))
            got = sorted(zip(t[f"{nm}_top_cells"], t[f"{nm}_top_mass_fraction"]))
            exp = sorted(zip(w["top_cells"], w["top_mass_fraction"]))
            # the 10th place may hold another of several equal-sized components: compare those above the last size
            last = w["top_cells"][-1] if w["top_cells"] else None
            assert [p for p in got if p[0] != last] == [p for p in exp if p[0] != last], (conn, nm, got, exp)
        assert any(want["components"][nm]["n"] > 1 for nm in ("sheet", "line", "node")), "a test with one component each"
    t = table()
    ex = sk.class_masks(cc, fold)["exclusive"]
    cls = np.zeros((N, N, N), np.int8)
    for i, name in enumerate(("k=0", "k=1", "k=2", "k=3"), start=1):
        cls[ex[name]] = i
    assert np.array_equal(t["class_slice"], cls[:, :, N // 2]) and np.array_equal(t["fold_slice"].astype(bool), fold[:, :, N // 2])
    assert t["@fold_source"] == "streams > 1 | hidden_streams bit 1 | caustic_class parity", t["@fold_source"]
    assert t["@slice_index"] == N // 2 and abs(t["@cell_mpc"] - fs.cell_mpc) < 1e-15


def old_void_block(cc, cat, cell_c, n_grid, cutout, shells, radius, distinct, masks):
    """plot_caustic_skeleton.void_block before the port (catalog + skeleton), the reference."""
    from dtfelib import catalog, skeleton as sk
    # R_eff: the catalogue's own column (catalog.r_eff_mpc recomputes it from the float32 axes, where numpy's SIMD power
    # may round differently from libm in the last place)
    r_all = catalog.r_v_mpc(cat) if radius == "r_v" else np.asarray(cat["r_eff_mpc"])
    res = np.asarray(cat["well_resolved"]).astype(bool) & np.isfinite(r_all)
    if distinct:
        res = catalog.distinct_mask(cat, res, n_grid)
    coords = np.asarray(cat["coords"])[res]
    r_eff = r_all[res] / cell_c
    sh = sk.void_shell_fractions(cc, (coords + 0.5) / n_grid, r_eff, shells=tuple(shells), masks=masks)
    dist, bounded = sk.nearest_wall_distance(masks["sheet"], coords, cutout_cells=min(int(cutout), int(n_grid) // 2))
    return {"fold": sh["fold"], "sheet": sh["sheet"], "dist_cells": dist, "dist_reff": dist / r_eff, "bounded": bounded,
            "index": np.nonzero(res)[0], "r_eff_cells": r_eff}


def check_voids(t, radius, shells, distinct, cutout, sheet_min_density=0.0, min_cells=0, min_mass=0.0, draws=0, seed=0):
    from dtfelib import skeleton as sk
    fs, cc, fold, den = oracle_inputs()
    cat = catalogue()
    cm = sk.class_masks(cc, fold)
    masks = {"fold": cm["indicator"]["fold"], "sheet": cm["cumulative"]["sheet"]}
    if sheet_min_density > 0:
        masks["sheet"] = masks["sheet"] & (np.asarray(den) > sheet_min_density)
    if min_cells > 1 or min_mass > 0:
        masks["sheet"], info = sk.filter_components(masks["sheet"], min_cells, den, min_mass, 26)
        assert (t["@filter_n"], t["@filter_kept"], t["@filter_cells_removed"]) == (info["n"], info["kept"], info["cells_removed"]), info
    cell_c = float(cat["cell_mpc"])
    v = old_void_block(cc, cat, cell_c, N, cutout, shells, radius, distinct, masks)
    assert len(v["index"]) >= 5, f"too few voids for the test: {len(v['index'])}"
    same(t["void_index"], v["index"], "index")
    for k, tk in (("fold", "void_fold"), ("sheet", "void_sheet"), ("dist_cells", "void_dist_cells"), ("dist_reff", "void_dist_r"),
                  ("r_eff_cells", "void_r_cells")):
        same(t[tk], v[k], k)
    assert np.array_equal(t["void_bounded"].astype(bool), v["bounded"])
    assert 0 < np.sum(v["bounded"]) < len(v["bounded"]) or cutout > 5 or min_cells or sheet_min_density, "the cut-out should censor some"
    med = lambda a: float(np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else float("nan")   # noqa: E731
    same([t["@fold_shell_median"], t["@dist_r_median"]], [med(v["fold"]), med(v["dist_reff"])], "medians")
    assert t["@beyond_cutout"] == int(v["bounded"].sum()) and t["@cutout_cells"] == min(cutout, N // 2)
    if draws:
        nul = sk.random_sphere_null(masks, v["r_eff_cells"], N, shells, min(cutout, N // 2), n_draws=draws, seed=seed)
        for k in ("fold", "sheet", "dist_r"):
            same(t[f"null_{k}"], nul[k], ("null", k))
        same(t["null_bounded_fraction"], nul["bounded_fraction"], "bounded fraction")
        zs = sk.null_zscores({"fold": v["fold"], "sheet": v["sheet"], "dist_r": v["dist_reff"]}, nul)
        for k, m in zs.items():
            same([t[f"@null_{k}_{q}"] for q in ("void", "mean", "std", "z")], [m["void"], m["null_mean"], m["null_std"], m["z"]], ("z", k))
        assert t["@box_fold_volume"] == float(masks["fold"].mean()) and t["@box_sheet_volume"] == float(masks["sheet"].mean())


def t_per_void():
    check_voids(table("--per-void", "--cutout", "5", "--null-draws", "0"), "r_v", [0.8, 0.9, 1.0, 1.1, 1.2], True, 5)
    check_voids(table("--per-void", "--radius", "r_eff", "--keep-overlaps", "--cutout", "40", "--null-draws", "0"),
                "r_eff", [1.0, 1.1, 1.2, 1.3], False, 40)
    t = table("--per-void", "--cutout", "5", "--null-draws", "0", "--shells", "0.5,1.5")
    check_voids(t, "r_v", [0.5, 1.5], True, 5)
    assert t["@sigma_mpc"] == 2.0 and t["@footprint_cells"] == 5 and t["@distinct"] == 1


def t_filters_null():
    check_voids(table("--per-void", "--cutout", "5", "--null-draws", "0", "--sheet-min-density", "1.5"), "r_v",
                [0.8, 0.9, 1.0, 1.1, 1.2], True, 5, sheet_min_density=1.5)
    check_voids(table("--per-void", "--cutout", "5", "--null-draws", "0", "--min-component", "30", "--min-component-mass", "0.001"),
                "r_v", [0.8, 0.9, 1.0, 1.1, 1.2], True, 5, min_cells=30, min_mass=0.001)
    check_voids(table("--per-void", "--cutout", "5", "--null-draws", "12", "--null-seed", "7"), "r_v", [0.8, 0.9, 1.0, 1.1, 1.2],
                True, 5, draws=12, seed=7)


def t_script():
    t = table("--connectivity", 26)
    import plot_caustic_skeleton as pcs
    out = TMP / "figs"
    old = list(sys.argv)
    try:
        sys.argv = ["plot_caustic_skeleton.py", "--sim", "SIM", "--data-root", str(TMP), "--snaps", "50", "--out", str(out),
                    "--per-void", "--cutout", "5", "--null-draws", "12", "--null-seed", "7", "--smooth-mpc", "2"]
        buf = io.StringIO()
        with redirect_stdout(buf):
            try:
                pcs.main()
                code = 0
            except SystemExit as e:
                code = int(e.code or 0)
    finally:
        sys.argv = old
    assert code == 0, buf.getvalue()[-1500:]
    names = sorted(q.name for q in out.iterdir())
    stem = [n_ for n_ in names if n_.endswith(".json")][0][:-5]
    assert names == sorted([f"{stem}{e}" for e in (".json", ".txt", "_voids.npz")]
                           + [f"{stem}_{f}.{e}" for f in ("map", "components", "voids") for e in ("pdf", "png")]), names
    j = json.loads((out / f"{stem}.json").read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert j["sim"] == "SIM" and j["snapshot"] == 50 and j["redshift"] == Z and j["connectivity"] == 26, j
    assert j["components"]["sheet"]["top_cells"] == [int(x) for x in t["sheet_top_cells"]]
    assert j["voids"]["n"] > 0 and abs(j["voids"]["sigma_mpc"] - 2.0) < 1e-9 and "null" in j, (j["voids"], buf.getvalue()[:1500])
    # the voids are found in the cells of this grid (not with the window of a 512^3 one, which leaves almost none here)
    n = table("--per-void", "--cutout", "5", "--null-draws", "0", cat=["--smooth-mpc", "2"])["@n_voids"]
    assert j["voids"]["n"] == n, (j["voids"]["n"], n)
    assert j["null"]["draws"] == 12 and j["null"]["seed"] == 7, j["null"]
    with np.load(out / f"{stem}_voids.npz") as zv:
        assert len(zv["fold"]) == j["voids"]["n"] and float(np.median(zv["fold"])) == j["voids"]["fold_shell_median"], j["voids"]
    txt = (out / f"{stem}.txt").read_text()
    assert re.search(r"random-sphere null: 12 draws \(seed 7\)", txt) and "cusp/swallowtail" not in txt, txt


def t_region():
    """The grids of a region of the box: refused, as lamina nexus does."""
    note = SNAP / "ps_output.gui.json"
    note.write_text(json.dumps({"periodic": False}))
    try:
        p = subprocess.run([str(LAMINA), "skeleton", str(SNAP), "-o", str(TMP / "region.h5")], capture_output=True, text=True)
    finally:
        note.unlink()
    assert p.returncode == 1 and "whole periodic box" in p.stderr, (p.returncode, p.stderr[-300:])


def main():
    check("fractions (volume, mass) and the sheet / line / node components at 26, 18, 6 == dtfelib.skeleton's; class and fold maps", t_fractions_components)
    check("--per-void: shell fold / sheet fractions, wall distance, medians == the old void_block (r_v, r_eff, --keep-overlaps, --shells)", t_per_void)
    check("--sheet-min-density, --min-component(-mass) filter; the random-sphere null and z-scores == skeleton.random_sphere_null", t_filters_null)
    check("plot_caustic_skeleton writes the table's numbers (.json, .txt, _voids.npz) and its figure", t_script)
    check("the grids of a region are refused", t_region)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
