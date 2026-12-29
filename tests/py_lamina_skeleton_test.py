#!/usr/bin/env python3
"""Tests for ./lamina skeleton (src/analysis/tools/tool_skeleton.cc) and plot_caustic_skeleton.py, on a synthetic PS-DTFE snapshot
with a caustic_class grid, streams, hidden streams and a density with voids, against plain NumPy and SciPy sums and against
stored numbers (tests/_answers.py):
  * the fractions of the exclusive classes, indicators and cumulative masks (volume and mass);
  * the periodic components of the sheet, line and node masks at 6-, 18- and 26-connectivity: counts, largest share,
    top sizes, volumes and masses; the class and fold maps of the middle z slice;
  * --per-void: per distinct (or every, --keep-overlaps) well-resolved void the shell fold and sheet fractions and the
    nearest sheet within the cut-out (r_v and r_eff), the medians; the sheet filtered by density, size and mass;
  * the random-sphere null (NumPy's default_rng draws): every draw's medians and the z-scores;
  * walls at a known distance: void centres 8 cells from two flat walls; cells that touch through the box alone;
  * plot_caustic_skeleton draws the table: its .json / .txt / _voids.npz carry the table's numbers; its texts and tags.
Usage:  python3 tests/py_lamina_skeleton_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import io
import json
import os
import re
import subprocess
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import _plain_sums as plain
from _answers import Answers
from _harness import REPO, Skip, check, setup, summary
from _synthetic import snapshot, tophats

TMP = Path(setup("lamina_skeleton_", paths=("python", "python/plot"), mpl_agg=True))
answers = Answers("py_lamina_skeleton_test", TMP)
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
N, BOX, Z = 48, 48.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"
F32 = 1e-7        # lamina adds the shares up in single precision
CAT_ARGS = ["--smooth-cells", "2", "--footprint", "5"]


def make_snapshot():
    from scipy import ndimage
    from dtfelib.io import CAUSTIC_PARITY_POS, CAUSTIC_PARITY_NEG, CAUSTIC_COLLAPSE, CAUSTIC_CUSP, CAUSTIC_DEGENERATE
    rng = np.random.default_rng(3)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    g /= g.std()
    rho = np.exp(1.2 * g)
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
    streams = np.where(k >= 3, 3.0, 1.0).astype(np.float32)
    streams[rng.random((N, N, N)) < 0.02] = 1.0005                  # within the tolerance: single
    hidden = np.where(rng.random((N, N, N)) < 0.01, 1.0, 0.0)
    snapshot(SNAP, Z, BOX, density=rho / rho.mean(), fold_class=cc, streams=streams, hidden_streams=hidden)


make_snapshot()
_T = {}


def table(*extra, cat=CAT_ARGS, snap=SNAP):
    """The skeleton's table, held against the stored one."""
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    key = " ".join([*map(str, extra), *cat]) + ("" if snap == SNAP else f" of {snap.parent.name}")
    if key not in _T:
        from dtfelib import lamina
        out = TMP / f"skel_{len(_T)}.h5"
        lamina.run("skeleton", snap, "--estimator", "ps", "-o", out, *cat, *extra, say=None)
        _T[key] = lamina.read_table(out)
        answers.table(key, out, loose={"void_dist_r": (1e-6, 1e-9), "void_r_cells": (1e-6, 1e-9)} if "r_eff" in key else None)
    return _T[key]


def grids():
    from dtfelib import FieldSet
    fs = FieldSet(SNAP, method="ps")
    cc = np.rint(fs.load("caustic_class")).astype(np.int32)
    return fs, cc, fs.fold_mask(), fs.density(units="mean")


def catalogue(snap=SNAP, cat=CAT_ARGS):
    from dtfelib import lamina
    err = lamina.run("voids", snap, "--estimator", "ps", *cat, say=None)
    return lamina.read_catalogue(lamina.catalogue_path(err))


def same(a, b, what, rel=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and np.allclose(a, b, rtol=rel, atol=0, equal_nan=True), (what, a[:6], b[:6])


def components(mask, connectivity=26):
    """(labels, 0 outside; sizes[1:] in cells) of a mask's connected parts on a periodic grid."""
    from scipy import ndimage, sparse
    lab, n = ndimage.label(np.pad(mask, 1, mode="wrap"), ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity]))
    pairs = [(np.take(lab, edge, axis=k).ravel(), np.take(lab, twin, axis=k).ravel()) for k in range(3) for edge, twin in ((0, -2), (-1, 1))]
    a, b = (np.concatenate(x) for x in zip(*pairs))
    _, group = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(n + 1, n + 1)), directed=False)
    inner = lab[1:-1, 1:-1, 1:-1]
    names, labels = np.unique(group[inner][mask], return_inverse=True)
    out = np.zeros(mask.shape, int)
    out[mask] = labels + 1
    return out, np.bincount(out.ravel(), minlength=len(names) + 1)


def class_masks(cc, fold):
    """The masks by group and name, as the table's fractions name them."""
    from dtfelib import io as f
    k = f.caustic_collapse_max(cc)
    return {"exclusive": {"none": k == -1, **{f"k={i}": k == i for i in range(4)}},
            "indicator": {"fold": fold, "cusp": f.caustic_is_cusp(cc), "swallowtail": f.caustic_is_swallowtail(cc),
                          "umbilic": (cc & f.CAUSTIC_DEGENERATE) != 0},
            "cumulative": {"sheet": k >= 1, "line": k >= 2, "node": k == 3}}


def t_fractions_components():
    fs, cc, fold, den = grids()
    den = den.astype(float)
    masks = class_masks(cc, fold)
    for conn in (26, 18, 6):
        t = table("--connectivity", conn)
        names = list(zip(t["@fraction_groups"], t["@fraction_names"]))
        assert sorted(names) == sorted((g, k) for g in masks for k in masks[g]), names
        want = [masks[g][k] for g, k in names]
        same(t["fraction_volume"], [m.mean() for m in want], "volumes")
        same(t["fraction_mass"], [den[m].sum() / den.sum() for m in want], "masses")
        assert t["@cusp_bits_present"], "the cusps are there"
        for k in ("sheet", "line", "node"):
            labels, size = components(masks["cumulative"][k], conn)
            size, mass = size[1:], np.bincount(labels.ravel(), weights=den.ravel())[1:] / den.sum()
            top = np.sort(size)[::-1][:10]
            assert len(size) > 1 and t[f"@{k}_n"] == len(size) and t[f"@{k}_largest_fraction"] == size.max() / size.sum(), (conn, k, len(size))
            same(t[f"{k}_top_cells"], top, (conn, k))
            same(t[f"{k}_top_volume_mpc3"], top * fs.cell_mpc ** 3, (conn, k))
            # the masses, but of the last size: more parts than there are places may have it
            got = [p for p in sorted(zip(t[f"{k}_top_cells"], t[f"{k}_top_mass_fraction"])) if p[0] != top[-1]]
            same(got, [p for p in sorted(zip(size, mass)) if p[0] > top[-1]] or np.zeros((0,)), (conn, k))
    t = table()
    cls = sum((i + 1) * masks["exclusive"][f"k={i}"] for i in range(4))
    assert np.array_equal(t["class_slice"], cls[:, :, N // 2]) and np.array_equal(t["fold_slice"].astype(bool), fold[:, :, N // 2])
    assert t["@fold_source"] == "streams > 1 | hidden_streams bit 1 | caustic_class parity", t["@fold_source"]
    assert t["@slice_index"] == N // 2 and abs(t["@cell_mpc"] - fs.cell_mpc) < 1e-15


def spheres(masks, centres, r, shells, cutout):
    """Of spheres around cells: the share of fold and of sheet cells on their shells (200 points each), and the way from the
    centre to the nearest sheet cell in cells, NaN beyond the cut-out."""
    from scipy.spatial import cKDTree
    share = {k: plain.shells(masks[k], centres, r[:, None] * np.asarray(shells), 200, 0).mean((-1, -2)) for k in ("fold", "sheet")}
    d = cKDTree(np.argwhere(masks["sheet"]), boxsize=N).query(centres)[0]
    return share["fold"], share["sheet"], np.where(d <= cutout, d, np.nan)


def check_voids(t, radius, shells, distinct, cutout, sheet_min_density=0.0, min_cells=0, min_mass=0.0, draws=0, seed=0):
    _, cc, fold, den = grids()
    cat = catalogue()
    masks = {"fold": fold, "sheet": class_masks(cc, fold)["cumulative"]["sheet"] & (den > sheet_min_density)}
    if min_cells > 1 or min_mass > 0:
        labels, size = components(masks["sheet"])
        mass = np.bincount(labels.ravel(), weights=den.ravel().astype(float)) / den.sum(dtype=float)
        keep = (size >= min_cells) & (mass >= min_mass) & (np.arange(len(size)) > 0)
        assert (t["@filter_n"], t["@filter_kept"]) == (len(size) - 1, keep.sum()) and t["@filter_cells_removed"] == size[1:][~keep[1:]].sum(), keep.sum()
        masks["sheet"] = keep[labels]
    r = cat["r_v_cells"] if radius == "r_v" else np.asarray(cat["r_eff_mpc"]) / float(cat["cell_mpc"])
    some = np.flatnonzero(cat["well_resolved"].astype(bool) & np.isfinite(r) & (cat["distinct"].astype(bool) | (not distinct)))
    r = r[some]
    cutout = min(cutout, N // 2)
    near = lambda c: spheres(masks, c, r, shells, cutout)       # noqa: E731
    f, sh, d = near(cat["coords"][some])
    assert len(some) >= 5, f"too few voids for the test: {len(some)}"
    for k, want in (("index", some), ("fold", f), ("sheet", sh), ("dist_cells", d), ("dist_r", d / r), ("r_cells", r), ("bounded", np.isnan(d))):
        same(t[f"void_{k}"], want, k, F32)
    assert 0 < np.isnan(d).sum() < len(d) or cutout > 5 or min_cells or sheet_min_density, "the cut-out should censor some"
    same([t["@fold_shell_median"], t["@dist_r_median"]], [np.median(f), np.nanmedian(d / r)], "medians", F32)
    assert t["@beyond_cutout"] == np.isnan(d).sum() and t["@cutout_cells"] == cutout
    if draws:
        rng = np.random.default_rng(seed)
        each = [near(rng.integers(0, N, size=(len(r), 3))) for _ in range(draws)]
        null = {"fold": [np.median(x[0]) for x in each], "sheet": [np.median(x[1]) for x in each], "dist_r": [np.nanmedian(x[2] / r) for x in each]}
        same(t["null_bounded_fraction"], [np.isnan(x[2]).mean() for x in each], "bounded fraction")
        for k, v in (("fold", f), ("sheet", sh), ("dist_r", d / r)):
            same(t[f"null_{k}"], null[k], ("null", k), F32)
            mean, std = np.mean(null[k]), np.std(null[k], ddof=1)
            same([t[f"@null_{k}_{q}"] for q in ("void", "mean", "std", "z")], [np.nanmedian(v), mean, std, (np.nanmedian(v) - mean) / std], ("z", k), 1e-5)
        assert t["@box_fold_volume"] == masks["fold"].mean() and t["@box_sheet_volume"] == masks["sheet"].mean()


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


def t_walls():
    """Two flat walls 16 cells apart and voids halfway: the nearest wall 8 cells away, none of it on the shells near R_v. One
    component each; a flake of 3 cells beside a void is the nearest wall until --min-component drops it."""
    from dtfelib.io import CAUSTIC_COLLAPSE
    n, r = 32, 3
    cells = [(8, 5, 5), (24, 9, 20), (8, 20, 11), (24, 26, 4)]
    snap = TMP / "WALLS" / "snapdir_099"
    draw = np.random.default_rng(1).normal(size=(n, n, n))
    k = np.zeros((n, n, n), int)
    k[[0, 16]] = 1
    k[10, 5, 4:7] = 1
    snapshot(snap, 0, n, density=tophats(n, [(c, [(0, r, 0.1)]) for c in cells]) + 1e-3 * draw, fold_class=np.asarray(CAUSTIC_COLLAPSE)[k],
             streams=np.ones((n, n, n)))
    cat = ["--smooth-cells", "1.5", "--footprint", "7", "--gate", "ellipsoid"]
    flake, t = (table("--per-void", "--null-draws", "20", "--null-seed", "3", *more, cat=cat, snap=snap) for more in ([], ["--min-component", "10"]))
    centres = catalogue(snap, cat)["coords"]
    for x, first in ((flake, 2.0), (t, 8.0)):
        near = {tuple(centres[i]): d for i, d in zip(x["void_index"], x["void_dist_cells"])}
        assert [near[c] for c in cells] == [first, 8, 8, 8], near
    assert (t["@filter_n"], t["@filter_kept"], t["@filter_cells_removed"]) == (3, 2, 3) and t["@sheet_n"] == 3, t["@filter_n"]
    assert (t["void_sheet"] == 0).all() and t["@null_dist_r_z"] > 2 and t["@null_sheet_z"] < 0, (t["void_sheet"], t["@null_dist_r_z"])


def t_box_faces():
    """Cells that touch only through the box: in pairs across a face, an edge and a corner."""
    n = 16
    sheet = np.zeros((n, n, n), bool)
    for a, b in (((0, 3, 4), (n - 1, 3, 4)), ((8, 0, 0), (8, n - 1, n - 1)), ((0, 0, 0), (n - 1, n - 1, n - 1))):
        sheet[a] = sheet[b] = True
    from dtfelib.io import CAUSTIC_COLLAPSE, CAUSTIC_PARITY_NEG, CAUSTIC_PARITY_POS
    bits = CAUSTIC_COLLAPSE[0] | CAUSTIC_PARITY_POS | np.where(sheet, CAUSTIC_COLLAPSE[1] | CAUSTIC_PARITY_NEG, 0)
    snap = snapshot(TMP / "FACES" / "snapdir_050", Z, BOX, density=np.ones((n, n, n)), fold_class=bits).parent
    for connectivity, parts in ((6, 5), (18, 4), (26, 3)):
        t = table("--connectivity", connectivity, snap=snap)
        assert t["@sheet_n"] == parts, (connectivity, t["@sheet_n"], parts)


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


def t_text():
    """The null's table and the filter's line in the figure's text; the options in the files' names."""
    import plot_caustic_skeleton as pcs
    none = {"void": None, "null_mean": None, "null_std": None, "z": None, "draws": 0}
    part = {"n": 1, "largest_fraction": 1.0, "top_cells": [64], "top_volume_mpc3": [64.0], "top_mass_fraction": None}
    share = {"volume": 0.125, "mass": None}
    summary_ = {"fractions": {"exclusive": {k: share for k in ("none", "k=0", "k=1", "k=2", "k=3")}, "cumulative": {k: share for k in ("sheet", "line", "node")},
                              "indicator": {k: share for k in ("fold", "cusp", "swallowtail", "umbilic")}},
                "cell_mpc": 1.0, "connectivity": 26, "components": {k: part for k in ("sheet", "line", "node")}, "cusp_bits_present": True,
                "null": {"draws": 50, "seed": 0, "box_fold_volume": 0.125, "box_sheet_volume": 0.125, "bounded_fraction_mean": 0.0,
                         "metrics": {"fold": {"void": 0.3, "null_mean": 0.2, "null_std": 0.01, "z": 10.0, "draws": 50},
                                     "sheet": {"void": 0.3, "null_mean": 0.2, "null_std": None, "z": None, "draws": 50}, "dist_r": none}},
                "sheet_min_density": 1.0, "sheet_filter": {"n": 3, "kept": 1, "cells_removed": 7, "min_cells": 100, "min_mass_fraction": 0.0}}
    txt = pcs.summary_text(summary_, "t")
    rows = {" ".join(ln.split()[:2]): ln.split()[2:] for ln in txt.splitlines() if len(ln.split()) > 2}
    assert "random-sphere null: 50 draws" in txt and rows["fold shell"] == ["0.3000", "0.2000", "0.0100", "+10.00"], txt
    assert rows["sheet shell"] == ["0.3000", "0.2000", "--", "--"] and rows["wall dist/R"] == ["--", "--", "--", "--"], txt
    assert "1 of 3 kept, 7 cells removed" in txt and "denser than 1 x the mean" in txt, txt
    usual = "0.8,0.9,1.0,1.1,1.2"
    a = dict(connectivity=26, voids=True, shells=usual, radius="r_v", keep_overlaps=False, cutout=None, null_draws=pcs.NULL_DRAWS,
             null_seed=0, min_component=0, min_component_mass=0.0, sheet_min_density=0.0)
    b = dict(a, null_draws=10, null_seed=2, min_component=500, min_component_mass=1e-4, sheet_min_density=1.0)
    tag = lambda options, prefix: pcs.skeleton_tag(types.SimpleNamespace(**options), prefix, usual)       # noqa: E731
    assert tag(a, "ps_caustic.") == "_ps_caustic" and tag(b, "ps_output.") == "_null10_seed2_min500_minm0.0001_dens1"
    assert tag(dict(b, voids=False), "ps_output.") == "", "the void options count only with --per-void"


def t_snapshots():
    """--all-caustic: the snapshots with a caustic_class grid under the prefix, in order; one without it, or without a header, is
    not listed."""
    import plot_caustic_skeleton as pcs
    ones = np.ones((8, 8, 8))
    snapshot(TMP / "SYN/snapdir_033", 2, 100, density=ones, fold_class=ones)
    snapshot(TMP / "SYN/snapdir_050", 1, 100, density=ones)
    snapshot(TMP / "SYN/snapdir_099", 0, 100, density=ones, fold_class=ones)
    snapshot(TMP / "SYN/snapdir_067", 0.5, 100, fold_class=ones)
    (TMP / "SYN/snapdir_067/combined_067.hdf5").unlink()
    assert pcs.caustic_snapshots("SYN", TMP, "ps", None) == [33, 99], pcs.caustic_snapshots("SYN", TMP, "ps", None)
    assert pcs.caustic_snapshots("SYN", TMP, "ps", "ps_caustic") == []


def main():
    check("plot_caustic_skeleton: the null table and filter line in the text, the option tags", t_text)
    answers.check("fractions (volume, mass) and the sheet / line / node components at 26, 18, 6; class and fold maps", t_fractions_components)
    answers.check("--per-void: shell fold / sheet fractions, wall distance, medians (r_v, r_eff, --keep-overlaps, --shells)", t_per_void)
    answers.check("--sheet-min-density, --min-component(-mass) filter; the random-sphere null and z-scores", t_filters_null)
    answers.check("walls at a known distance, a flake that the filter drops", t_walls)
    answers.check("cells in contact through a face, an edge or a corner of the box", t_box_faces)
    answers.check("plot_caustic_skeleton writes the table's numbers (.json, .txt, _voids.npz) and its figure", t_script)
    check("plot_caustic_skeleton --all-caustic: the snapshots with a caustic_class grid under the prefix", t_snapshots)
    check("the grids of a region are refused", t_region)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
