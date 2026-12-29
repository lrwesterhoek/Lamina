#!/usr/bin/env python3
"""Tests for ./lamina export (src/analysis/tools/tool_export.cc): the void catalogue as CSV + HDF5 for other programs, on a synthetic
snapshot folder (lognormal density, a header at z = 0.5):
  * every column from the catalogue it was made of, value for value (R_eff to the float32 step numpy's power may differ from
    powf by); the CSV's fields its HDF5 values to 9 digits;
  * the names, order, units and descriptions, which follow the catalogue's rules (half-depth or curvature semi-axes, the ridge,
    the gate), against the stored ones (tests/_answers.py) and alike in both files; the csv module's reader, pandas;
  * the provenance (the catalogue's own settings, the snapshot, the files) alike in both files;
  * the default name, --stem, --format, the command line's refusals.
Usage:  python3 tests/py_lamina_export_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from _answers import Answers
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_export_", paths=("python",), mpl_agg=True))
answers = Answers("py_lamina_export_test", TMP)
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, BOX, Z = 64, 128.0, 0.5
CELL = BOX / N
SNAP = TMP / "SIM" / "snapdir_050"
ROOT = SNAP / "ps_output"
SMOOTH = 3.0
F32 = 2.5e-7     # numpy's float32 R_eff = (a b c)**(1/3) may be one float32 step off powf's


def make_snapshot():
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(5)
    SNAP.mkdir(parents=True)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.5, mode="wrap")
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


def lamina(*args, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    p = subprocess.run([str(LAMINA), "export", *map(str, args)], capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina export failed ({p.returncode}): {p.stderr.strip()[-600:]}"
    return p


_RUNS = {}


def export(rules="default"):
    """The default-name files of one run (both formats) under rules 'default', 'ellipsoid' (with that gate) or 'python',
    made once."""
    if rules not in _RUNS:
        out = TMP / f"out_{rules}"
        lamina(SNAP, "-o", out, "--smooth-cells", SMOOTH, *{"python": ["--python"], "ellipsoid": ["--gate", "ellipsoid"]}.get(rules, []))
        stem = out / "voids_SIM_ps_050_z0.50"
        _RUNS[rules] = (Path(f"{stem}.csv"), Path(f"{stem}.h5"))
    return _RUNS[rules]


def read_hdf5(path):
    """(the columns, the flags as booleans; the header)."""
    import h5py
    with h5py.File(path, "r") as f:
        table = {str(k): f["voids"][str(k)][()] for k in f.attrs["columns"]}
        return {k: v.astype(bool) if v.dtype == np.int8 else v for k, v in table.items()}, dict(f.attrs)


def read_csv(path):
    """(the rows below the comments, the names first; the header's 'key: value' lines as text, the columns' lines left out)."""
    import csv
    lines = path.read_text().splitlines()
    rows = list(csv.reader(ln for ln in lines if not ln.startswith("#")))
    said = [ln[2:].split(": ", 1) for ln in lines if ln.startswith("#")]
    return rows, {k: v for k, v in said if k.split(" [")[0] not in rows[0]}


def wanted(cat):
    """The columns that are the catalogue's own numbers: cells from their centres in Mpc, the eigenvalues in Mpc^-2, no ellipsoid of
    a void whose fit the gate refuses."""
    at, res = cat["coords"], cat["well_resolved"].astype(bool)
    pos, ev = (at + 0.5) * CELL, cat["eigenvalues"] / CELL ** 2
    fit = lambda x: np.where(res, x, np.nan)       # noqa: E731
    axes, turn = cat["semi_axes"], cat["orientations"]
    return {"id": np.arange(len(at)), "ix": at[:, 0], "iy": at[:, 1], "iz": at[:, 2], "x_mpc": pos[:, 0], "y_mpc": pos[:, 1], "z_mpc": pos[:, 2],
            "delta_c": cat["delta_values"], "lambda1": ev[:, 0], "lambda2": ev[:, 1], "lambda3": ev[:, 2],
            "e_bbks": cat["bbks_params"][:, 0], "p_bbks": cat["bbks_params"][:, 1], "b_over_a": cat["axis_ratios"][:, 0], "c_over_a": cat["axis_ratios"][:, 1],
            "well_resolved": res, "deep": cat["deep"].astype(bool), "a_mpc": fit(axes[:, 0]), "b_mpc": fit(axes[:, 1]), "c_mpc": fit(axes[:, 2]),
            "r_eff_mpc": fit(np.prod(axes, axis=1) ** (1 / 3)), "r_v_mpc": cat["r_v_cells"] * CELL, "r_v_delta08_mpc": cat["r_v_delta08_cells"] * CELL,
            "r_v_ridge_mpc": cat["r_v_ridge_cells"] * CELL, "distinct": cat["distinct"].astype(bool),
            "ellipticity_fit": fit(cat["fit_ellipticity"]), "prolateness_fit": fit(cat["fit_prolateness"]),
            **{f"{name}_{x}": fit(turn[:, i, k]) for name, k in (("major", 0), ("minor", 2)) for i, x in enumerate("xyz")}}


def t_columns(rules):
    """The catalogue's columns, value for value, and the re-centred centres."""
    from dtfelib.lamina import read_catalogue
    csv, h5 = export(rules)
    th, prov = read_hdf5(h5)
    cat = read_catalogue(prov["catalogue_file"])
    want = wanted(cat)
    assert list(th)[:len(want)] == list(want), list(th)[:len(want)]
    res = want["well_resolved"]
    assert len(th["id"]) == len(cat["coords"]) and 3 <= res.sum() <= len(res), (len(th["id"]), res.sum())
    assert (res.sum() < len(res)) == (rules != "default"), "the ellipsoid gate leaves some of these out, the default none"
    for name, w in want.items():
        got = th[name]
        if name == "r_eff_mpc":
            assert np.allclose(got, w, rtol=F32, atol=0, equal_nan=True), (name, got[:4], w[:4])
        else:
            assert got.dtype == (w.dtype if w.dtype.kind in "bi" else np.float64) and np.array_equal(got, w, equal_nan=got.dtype.kind == "f"), \
                (name, got[:4], w[:4])
    assert th["distinct"].any() and th["deep"].any(), (th["distinct"].sum(), th["deep"].sum())
    # lamina's own: the edge flag (a periodic box: none), the raw -0.8 radii and the re-centred centre of the measured
    for k in ("raw08_measured", "raw08rc_coords", "raw08_r_cells", "raw08rc_r_cells", "edge"):
        assert k in cat, k
    meas = np.asarray(cat["raw08_measured"]).astype(bool)
    assert np.array_equal(meas, res) and not th["edge"].any() and th["edge"].dtype == bool
    assert np.array_equal(th["r_v_raw08_mpc"], np.asarray(cat["raw08_r_cells"], dtype=np.float64) * CELL, equal_nan=True)
    assert np.array_equal(th["r_v_raw08rc_mpc"], np.asarray(cat["raw08rc_r_cells"], dtype=np.float64) * CELL, equal_nan=True)
    assert np.isfinite(th["r_v_raw08_mpc"][res]).sum() >= 2 and np.isnan(th["r_v_raw08_mpc"][~res]).all()
    rc = (np.asarray(cat["raw08rc_coords"], dtype=np.float64) + 0.5) * CELL
    for a, k in enumerate(("xrc_mpc", "yrc_mpc", "zrc_mpc")):
        assert np.array_equal(th[k], np.where(meas, rc[:, a], np.nan), equal_nan=True), k
    moved = meas & np.any(np.asarray(cat["raw08rc_coords"]) != np.asarray(cat["coords"]), axis=1)
    print(f"    {len(res)} minima, {res.sum()} resolved, {th['distinct'].sum()} distinct; {moved.sum()} re-centred elsewhere")
    # the CSV: the HDF5 values to 9 digits ('nan' for NaN), the flags 0/1, the integers as they are
    data, _ = read_csv(csv)
    assert data[0] == list(th) and all(len(r) == len(th) for r in data), (data[0], list(th))
    for j, name in enumerate(data[0]):
        col = [r[j] for r in data[1:]]
        want = [f"{v:.9g}" if th[name].dtype.kind == "f" else str(int(v)) for v in th[name]]
        assert col == want, (name, [(a, b) for a, b in zip(col, want) if a != b][:3])


def t_layout():
    """Names, order, units and descriptions under each rule set; alike in the CSV's comments; pandas reads it."""
    import re
    import h5py
    for rules in ("default", "ellipsoid", "python"):
        csv, h5 = export(rules)
        with h5py.File(h5, "r") as f:
            names = [str(c) for c in f.attrs["columns"]]
            cols = [[nm, str(f["voids"][nm].attrs["unit"]), str(f["voids"][nm].attrs["description"])] for nm in names]
            kinds = {nm: f["voids"][nm].dtype for nm in names}
        answers.hold(f"the columns, {rules} rules", cols)
        assert all(kinds[nm] == np.int8 for nm in ("well_resolved", "deep", "distinct", "edge")) and kinds["id"] == np.int64
        comments = [ln for ln in csv.read_text().splitlines() if ln.startswith("#")][-len(names):]
        described = [re.fullmatch(r"# (\S+)(?: \[([^\]]*)\])?: (.*)", ln) for ln in comments]
        assert all(described) and [[m.group(1), m.group(2) or "", m.group(3)] for m in described] == cols
    try:
        import pandas as pd
        df = pd.read_csv(csv, comment="#")
        assert list(df.columns) == names and len(df) == len(read_csv(csv)[0]) - 1
    except ImportError:
        print("    (pandas is not installed here: its read_csv(comment='#') check skipped)")


def t_provenance():
    """The settings, snapshot and files in the header, alike in both files (the CSV's text = the HDF5 values)."""
    from dtfelib.lamina import read_catalogue
    csv, h5 = export()
    ph, pc = read_hdf5(h5)[1], read_csv(csv)[1]
    del ph["columns"]
    assert set(ph) == set(pc), sorted(set(ph) ^ set(pc))          # h5py lists attributes by name, the CSV as written
    for k, v in ph.items():
        txt = v if isinstance(v, str) else "Infinity" if v == np.inf else repr(float(v)) if isinstance(v, (float, np.floating)) else str(int(v))
        assert pc[k] == txt, (k, pc[k], txt)
    cat = read_catalogue(ph["catalogue_file"])
    want = {"sim": "SIM", "snapshot": "050", "method": "ps", "prefix": "ps_output", "rules": "default", "box_source": "header",
            "size_rule": cat["@size_rule"], "gate_rule": cat["@gate_rule"], "ridge_rule": cat["@ridge_rule"],
            "criterion": cat["@criterion"], "hessian": cat["@hessian"], "void_gate": "none", "grid": f"{ROOT}.a_den",
            "format": "lamina-void-export-1"}
    for k, v in want.items():
        assert str(ph[k]) == str(v), (k, ph[k], v)
    assert ph["size_rule"] == "half_depth" and ph["ridge_rule"] == "first_after_crossing" and int(ph["underdense_only"]) == 1
    nums = {"redshift": Z, "box_mpc": BOX, "cell_mpc": CELL, "grid_n": N, "coarsen": 1, "periodic": 1,
            "sigma_cells": SMOOTH, "sigma_mpc": SMOOTH * CELL, "footprint_cells": 11, "n_voids": len(cat["coords"]),
            "deep_void_threshold": -0.1, "cut_min_axis_mpc": CELL, "cut_max_axis_mpc": np.inf, "cut_max_axis_sigma": np.inf,
            "cut_max_axis_ratio": 10.0, "r_v_step_sigma": 0.2, "r_v_max_sigma": 24.0, "r_v_delta08": -0.8,
            "raw_measured": 1, "raw_level": -0.8, "recentre": 1}
    settings = np.asarray(cat["@settings"], dtype=np.float64)     # the catalogue's own record (catalogue_io settings_record)
    assert settings[0] == ph["sigma_cells"] and settings[1] == ph["footprint_cells"] and settings[2] == ph["deep_void_threshold"]
    for k, v in nums.items():
        assert float(ph[k]) == v or abs(float(ph[k]) - v) <= 1e-12 * max(1.0, abs(v)), (k, ph[k], v)
    pe = read_hdf5(export("ellipsoid")[1])[1]                          # this gate's limit in the header
    assert pe["void_gate"] == "ellipsoid" and abs(pe["cut_max_axis_mpc"] - min(10 * SMOOTH * CELL, BOX / 2)) < 1e-9, pe
    assert Path(ph["catalogue_file"]).is_file() and Path(ph["catalogue_file"]).parent == SNAP, ph["catalogue_file"]
    t = datetime.fromisoformat(str(ph["created"]))
    assert t.tzinfo is not None and abs((datetime.now(timezone.utc) - t).total_seconds()) < 600, ph["created"]


def t_rules():
    """The semi-axes as labelled: half depth a^2 |lambda| = |delta_c| (default), curvature a^2 |lambda| = 4 (--python); the
    descriptions follow; the gate's and the ridge's words too."""
    for rules, pin, size_word, ridge_word in (("default", "depth", "delta_c / 2", "first maximum"),
                                             ("python", 4.0, "2 cell / sqrt(|lambda|)", "the maximum of")):
        csv, h5 = export(rules)
        th, ph = read_hdf5(h5)
        import h5py
        with h5py.File(h5, "r") as f:
            desc = {nm: str(f["voids"][nm].attrs["description"]) for nm in ("a_mpc", "r_v_ridge_mpc", "well_resolved")}
        res = th["well_resolved"]
        lam = np.sort(np.abs(np.stack([th["lambda1"], th["lambda2"], th["lambda3"]], 1)), axis=1)[res]
        ax = np.stack([th["a_mpc"], th["b_mpc"], th["c_mpc"]], 1)[res]
        want = np.abs(th["delta_c"][res])[:, None] if pin == "depth" else pin
        assert np.allclose(ax ** 2 * lam, want, rtol=1e-5), (rules, (ax ** 2 * lam)[:2], np.atleast_1d(want)[:2])
        assert size_word in desc["a_mpc"] and ridge_word in desc["r_v_ridge_mpc"], (rules, desc)
        assert ("delta_c < 0" in desc["well_resolved"]) == (rules == "default"), desc["well_resolved"]
        assert str(ph["rules"]) == rules and str(ph["size_rule"]) == ("half_depth" if rules == "default" else "curvature")
        assert (th["lambda1"] <= th["lambda2"]).all() and (th["lambda2"] <= th["lambda3"]).all()
        print(f"    {rules}: {res.sum()} resolved, a^2 |lambda| = {'|delta_c|' if pin == 'depth' else pin}")


def t_names_and_errors():
    """The default name (sim, estimator, snapshot, the header's redshift; a grid set's prefix), --stem, --format; the
    catalogue reused; the command line's refusals (exit 2) and an output it cannot read (exit 1, nothing written)."""
    import shutil
    out = TMP / "names"
    p = lamina(ROOT, "-o", out, "--smooth-cells", SMOOTH, "--format", "csv", "--stem", "mine")
    assert sorted(q.name for q in out.iterdir()) == ["mine.csv"] and "(cached)" in p.stderr, (list(out.iterdir()), p.stderr)
    lamina(ROOT, "-o", out, "--smooth-cells", SMOOTH, "--format", "hdf5")
    assert sorted(q.name for q in out.iterdir()) == ["mine.csv", "voids_SIM_ps_050_z0.50.h5"], list(out.iterdir())
    other = SNAP / "ps_caustic"
    shutil.copy(f"{ROOT}.a_den", f"{other}.a_den")
    try:
        p = lamina(other, "-o", out, "--smooth-cells", SMOOTH, "--format", "csv")
        assert (out / "voids_SIM_ps_050_ps_caustic_z0.50.csv").is_file(), p.stderr
    finally:
        for q in SNAP.glob("ps_caustic*"):
            q.unlink()
    for args, words in (((SNAP,), "-o <folder>"), ((SNAP, "-o", out, "--format", "xlsx"), "--format"),
                        ((SNAP, "-o", out, "--stem", "a/b"), "--stem"),
                        ((SNAP, "-o", out, "--smooth-cells", 3, "--smooth-mpc", 6), "not both")):
        p = lamina(*args, check_rc=False)
        assert p.returncode == 2 and words in p.stderr, (args, p.returncode, p.stderr)
    p = lamina(TMP / "nowhere", "-o", TMP / "never", check_rc=False)
    assert p.returncode == 1 and p.stderr.startswith("lamina export: ") and not (TMP / "never").exists(), (p.returncode, p.stderr)


def main():
    print("lamina export (synthetic):")
    check("every column value for value the catalogue's (default rules); the CSV = the HDF5 to 9 digits", lambda: t_columns("default"))
    check("the same under --gate ellipsoid", lambda: t_columns("ellipsoid"))
    check("the same under --python", lambda: t_columns("python"))
    answers.check("names, order, units and descriptions, alike in both files; pandas", t_layout)
    check("the provenance: the catalogue's settings, the snapshot and the files, alike in both files", t_provenance)
    check("the semi-axes as labelled under each rule set, the descriptions that follow them", t_rules)
    check("the default name, --stem, --format, a grid set's prefix in the name, the refusals", t_names_and_errors)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
