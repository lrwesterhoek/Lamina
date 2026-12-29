#!/usr/bin/env python3
"""The Explore tab's exact zoom in C++ ('lamina explore zoom', src/analysis/explore_zoom.*) against
tests/reference/gui/explore_zoom.py, with the REAL ./PS-DTFE and ./DTFE on a tiny multi-stream snapshot
(tests/generate_ps_test_data.py --crossed-waves, 24^3 particles, a 40 Mpc box):
  * a square region one cell thick: the same command as exact_zoom_plan's, and the same grids read back
    (load_exact_planes) -- density, a velocity component, the divergence, the fold flag;
  * Luuk's choice 31: a 2:1 rectangle gets square cells (res along its longer side, half as many along the shorter);
  * choice 33: a slab of 3 cells is the average of the three one-cell zooms (density by volume, velocity by mass), the
    fold flag the middle cell's;
  * standard DTFE: the region with its padding, square cells about the dragged centre;
  * a run on curved lattice cells (its sidecar's 'elements'): the zoom cuts the same cells in the window, without a
    tessellation, and gets the full run's cells; a short time estimate;
  * an output whose snapshot is gone: a note, no command.
Usage:  python3 tests/py_lamina_explore_zoom_test.py   (needs make DTFE PS-DTFE lamina; exit 0 = pass)"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import AppGolden, plain_env, plain_repo
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_zoom_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
os.environ["LAMINA_LATTICE_CACHE_MIN_GB"] = "0"          # (t_lattice: the placed lattice is kept on a nearly full disk too)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
SIM, SNAP, N = "ZOOM-1-Dark", "099", 24
ROOT = TMP / "root"
words = AppGolden("py_lamina_explore_zoom_test", TMP, mask=[(r"\b[\d.]+ (s|min)\b", "<time>")])


def need():
    for b in (LAMINA, REPO / "DTFE", REPO / "PS-DTFE"):
        if not b.is_file():
            raise Skip(f"{b} is not built")


def build():
    d = ROOT / SIM / f"snapdir_{SNAP}"
    if d.exists():
        return d
    d.mkdir(parents=True)
    subprocess.run([sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out",
                    str(d / f"combined_{SNAP}.hdf5"), "--n", str(N), "--box", "40000", "--crossed-waves", "--seed",
                    "3"], check=True, capture_output=True)
    rng = np.random.default_rng(5)
    for prefix in ("ps_output", "output"):          # grids for Explore to list (the zoom reads only their geometry)
        (1.0 + 0.1 * rng.normal(size=(N, N, N))).astype(np.float32).tofile(str(d / f"{prefix}.a_den"))
        np.zeros((N, N, N, 3), np.float32).tofile(str(d / f"{prefix}.a_vel"))
    np.ones((N, N, N), np.float32).tofile(str(d / "ps_output.a_streams"))
    return d


def zoom(*reqs):
    need()
    p = subprocess.run([str(LAMINA), "explore", "zoom", "--root", str(ROOT)], input=json.dumps(list(reqs)),
                       capture_output=True, text=True, timeout=900, env={**os.environ, "HOME": str(TMP / "home")})
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout)
    for o in out:
        assert "error" not in o, o.get("error")
    return out


def plane(o, k):
    p = o["planes"][k]
    return np.array([np.nan if v is None else v for v in p["plane"]], float).reshape(p["n0"], p["n1"])


def outputs():
    import grids as G
    return {o.prefix: o for _t, o in G.find_outputs(ROOT)}


def req(prefix, **kw):
    r = {"output": str(build() / prefix), "axis": 2, "index": 12, "rest": [0, 1], "a0": [8.0, 24.0],
         "a1": [8.0, 24.0], "res": 16, "repo": str(REPO), "cache_dir": str(TMP / "cache"),
         "fields": [["density", ""], ["velocity", "x"], ["divergence", ""], ["caustic", ""], ["velocity", "norm"]]}
    r.update(kw)
    return r


def t_python_parity():
    """A square, one-cell region: Python's command and grids."""
    build()
    import explore  # noqa: F401  (explore_zoom is imported through it)
    import explore_zoom as XZ
    o = outputs()["ps_output"]
    lo = o.lo
    a = (float(lo[0]) + 8.0, float(lo[0]) + 24.0)
    py = XZ.exact_zoom_plan(o, 2, 12, [0, 1], a, a, 16, None, str(TMP / "cache"), 0)
    assert py["cmd"], py["note"]
    me = zoom(req("ps_output", a0=list(a), a1=list(a)))[0]
    strip = lambda c: [v for v in c if not re.search("(lamina|dtfe)-zoom-", v)]
    assert strip(py["cmd"]) == strip(me["cmd"]), (py["cmd"], me["cmd"])
    assert me["grid"] == [16, 16, 1] and me["k"] == 1, (me["grid"], me["k"])
    subprocess.run(py["cmd"], check=True, capture_output=True, timeout=900)
    f = XZ.load_exact_planes(py["root"], py["grid"], redshift=o.redshift)
    shutil.rmtree(Path(py["root"]).parent, ignore_errors=True)
    den = np.squeeze(np.asarray(f.density, float), axis=2)
    vx = np.squeeze(np.asarray(f.velocity, float), axis=2)[..., 0]
    g = np.squeeze(np.asarray(f.velocity_gradient, float), axis=2)
    div = g[..., 0, 0] + g[..., 1, 1] + g[..., 2, 2]
    fold = (np.squeeze(np.asarray(f.caustic), axis=2) & 3) == 3
    vn = np.sqrt((np.squeeze(np.asarray(f.velocity, float), axis=2) ** 2).sum(-1))
    np.testing.assert_array_equal(plane(me, 0), den)
    np.testing.assert_array_equal(plane(me, 1), vx)
    assert np.allclose(plane(me, 2), div, rtol=1e-12, atol=1e-12 * np.abs(div).max())
    np.testing.assert_array_equal(plane(me, 3), fold.astype(float))
    assert np.allclose(plane(me, 4), vn, rtol=1e-12)
    return f"{den.size} cells, {int(fold.sum())} fold cells, {len(me['progress'])} progress lines"


def t_square_cells():
    """Choice 31: a 2:1 rectangle, square cells."""
    o = outputs()["ps_output"]
    x0 = float(o.lo[0])
    me = zoom(req("ps_output", a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 10.0, x0 + 18.0], run=False))[0]
    assert me["cells"] == [16, 8] and me["grid"] == [16, 8, 1], (me["cells"], me["grid"])
    w0, w1 = me["e0"][1] - me["e0"][0], me["e1"][1] - me["e1"][0]
    assert abs(w0 / 16 - w1 / 8) < 1e-9 and abs(w0 - 16.0) < 1e-9, (me["e0"], me["e1"])
    i = me["cmd"].index("--grid")
    assert me["cmd"][i + 1:i + 4] == ["40", "40", str(N)], me["cmd"][i:i + 4]      # 1 Mpc cells over the 40 Mpc box
    # standard DTFE: square cells about the dragged centre
    d = zoom(req("output", a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 10.5, x0 + 17.5], run=False))[0]
    assert not d["ps"] and d["grid"] == [16, 7, 1], d["grid"]
    assert abs((d["e1"][1] - d["e1"][0]) - 7.0) < 1e-9 and abs(sum(d["e1"]) / 2 - (x0 + 14.0)) < 1e-9, d["e1"]
    assert "--padding" in d["cmd"] and "--region-mpc" in d["cmd"], d["cmd"]
    return f"PS {me['grid']}, DTFE {d['grid']}"


def t_slab():
    """Choice 33: a slab of 3 cells = the average of the three one-cell zooms."""
    one = zoom(*[req("ps_output", index=i, res=8) for i in (11, 12, 13)])
    three = zoom(req("ps_output", index=12, thickness=3, res=8))[0]
    assert three["k"] == 3 and three["i0"] == 11 and three["grid"] == [8, 8, 3], (three["k"], three["i0"], three["grid"])
    den = np.mean([plane(o, 0) for o in one], axis=0)
    assert np.allclose(plane(three, 0), den, rtol=2e-6), np.abs(plane(three, 0) / den - 1).max()
    # the velocity by mass: sum(rho v) / sum(rho) of the three
    rho = np.array([plane(o, 0) for o in one])
    vx = np.array([plane(o, 1) for o in one])
    want = (np.clip(rho, 0, None) * vx).sum(0) / np.clip(rho, 0, None).sum(0)
    assert np.allclose(plane(three, 1), want, rtol=1e-4, atol=1e-3 * np.abs(want).max()), \
        np.abs(plane(three, 1) - want).max()
    np.testing.assert_array_equal(plane(three, 3), plane(one[1], 3))       # the fold flag: the middle cell's
    return f"{int(plane(three, 3).sum())} fold cells in the middle one"


def t_slab_face():
    """A slab across the face of a periodic box: the cells on both sides of it, as the map's; of standard DTFE too."""
    a = [16.0, 24.0]
    said = []
    for prefix in ("ps_output", "output"):
        first, last, *one = zoom(*(req(prefix, a0=a, a1=a, res=4, index=i, thickness=k)
                                   for i, k in ((0, 3), (N - 1, 3), (N - 2, 1), (N - 1, 1), (0, 1), (1, 1))))
        for m, i0, parts in ((first, -1, one[1:]), (last, N - 2, one[:3])):
            assert (m["k"], m["i0"]) == (3, i0), (prefix, m["k"], m["i0"], i0)
            rho, vx = (np.array([plane(p, k) for p in parts]) for k in (0, 1))
            off = np.abs(plane(m, 0) / rho.mean(axis=0) - 1).max()
            mean = (rho * vx).sum(axis=0) / rho.sum(axis=0)
            off_v = np.abs(plane(m, 1) - mean).max() / np.abs(vx).max()
            said.append(f"{prefix} {off:.1g}, {off_v:.1g}")
            assert off < 5e-6 and off_v < 5e-6, said
            if prefix == "ps_output":
                np.testing.assert_array_equal(plane(m, 3), plane(parts[1], 3))       # the fold flag: the middle cell's
    return "off the mean of the cells (density, velocity): " + "; ".join(said)


def t_lattice():
    """A run on curved lattice cells: the zoom's command cuts the same cells (no tessellation, partition or face route),
    and its cells are the full lattice run's on the zoom's virtual grid."""
    d = build()
    snap = d / f"combined_{SNAP}.hdf5"
    for ext in ("a_den", "a_vel", "a_streams"):
        shutil.copy(d / f"ps_output.{ext}", d / f"lattice.{ext}")
    (d / "lattice.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(snap), "input_type": 105,
                                                    "mpc_unit": 1000.0, "periodic": True, "elements": "quadratic",
                                                    "fields": ["density_a", "velocity_a"]}))
    o = outputs()["lattice"]
    x0 = float(o.lo[0])
    me = zoom(req("lattice", a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 8.0, x0 + 24.0], fields=[["density", ""],
                                                                                      ["divergence", ""]]))[0]
    c = me["cmd"]
    assert c[c.index("--ps-elements") + 1] == "quadratic", c
    for gone in ("--partition", "--face-gradient", "--per-tet-gradient", "--ps-vertex-mass"):
        assert gone not in c, (gone, c)
    assert me["estimate"]["lattice"] and me["estimate"]["seconds"] is None, me["estimate"]      # (none has run yet)
    # the placed lattice kept in the cache folder: the next zoom reads it instead of the snapshot, same cells
    cache = Path(c[c.index("--tessellation-cache") + 1])
    assert len(list(cache.glob("lattice_*.bin"))) == 1 and not me["estimate"]["lattice_cached"], (cache, me["estimate"])
    again = zoom(req("lattice", a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 8.0, x0 + 24.0], fields=[["density", ""]]))[0]
    assert again["estimate"]["lattice_cached"], again["estimate"]
    words.say("exact zoom of lattice cells: the question, the first time and again", [m["estimate"]["text"] for m in (me, again)])
    e = zoom(req("lattice", a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 8.0, x0 + 24.0], fields=[["density", ""]], run=False))[0]["estimate"]
    ran = [t for t in run_times() if t["kind"] == "exact zoom"][-2:]
    assert [t["like"].split(", ")[1] for t in ran] == ["lattice placed", "lattice kept"], ran
    assert e["like"] == ran[1]["like"] and e["seconds"] == ran[1]["seconds"], (e, ran)
    np.testing.assert_allclose(plane(again, 0), plane(me, 0), rtol=1e-6)
    # the full run on the zoom's virtual grid (40 x 40 x 24: 1 Mpc cells in the plane), its window cells
    full = TMP / "lattice_full"
    subprocess.run([str(REPO / "PS-DTFE"), str(snap), str(full), "--input-format", "105", "--mpc-unit", "1000",
                    "--periodic", "--exact", "--grid", "40", "40", str(N), "--field", "density_a",
                    "--ps-elements", "quadratic"], check=True, capture_output=True, timeout=900)
    g = np.fromfile(str(full) + ".a_den", np.float32).reshape(40, 40, N)
    want = g[8:24, 8:24, 12].astype(float)
    got = plane(me, 0)
    err = np.abs(got - want).max() / want.max()
    assert err < 1e-5, err
    # a slab across the face of the periodic box: the full run's cells on both sides
    face = zoom(req("lattice", index=0, thickness=3, a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 8.0, x0 + 24.0], fields=[["density", ""]]))[0]
    both = g[8:24, 8:24][..., [N - 1, 0, 1]].astype(float).mean(axis=2)
    assert np.abs(plane(face, 0) - both).max() < 1e-5 * both.max(), np.abs(plane(face, 0) - both).max() / both.max()
    assert np.isfinite(plane(me, 1)).all()
    # a run started elsewhere (no sidecar): its cells from the program call in its run log
    for ext in ("a_den", "a_vel", "a_streams"):
        shutil.copy(d / f"ps_output.{ext}", d / f"latlog.{ext}")
    (d / "latlog.runlog").write_text(f"RUNNING: {REPO / 'PS-DTFE'} {snap} {d / 'latlog'} --periodic --exact "
                                     "--ps-elements cubic --ps-subdivide 3 --ps-lattice-ids --ps-lattice-tiles auto\n")
    lg = zoom(req("latlog", a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 8.0, x0 + 24.0], run=False))[0]["cmd"]
    assert lg[lg.index("--ps-elements") + 1] == "cubic" and lg[lg.index("--ps-subdivide") + 1] == "3", lg
    assert "--ps-lattice-ids" in lg and lg[lg.index("--ps-lattice-tiles") + 1] == "auto" and "--partition" not in lg, lg
    # ... an explicit tile count (CAMELS' 2LPTic order) is carried, and the sites then need no initial conditions
    (d / "latlog.runlog").write_text(f"RUNNING: {REPO / 'PS-DTFE'} {snap} {d / 'latlog'} --periodic --exact "
                                     "--ps-elements quadratic --ps-lattice-ids --ps-lattice-tiles 8 --ps-lagrangian-input "
                                     f"{snap}\n")
    lt = zoom(req("latlog", a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 8.0, x0 + 24.0], run=False))[0]["cmd"]
    assert lt[lt.index("--ps-lattice-tiles") + 1] == "8" and "--ps-lagrangian-input" not in lt, lt
    # sites from the IDs: the zoom reads no initial-conditions file
    for ext in ("a_den", "a_vel", "a_streams"):
        shutil.copy(d / f"ps_output.{ext}", d / f"latids.{ext}")
    (d / "latids.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(snap), "input_type": 105,
                                                   "mpc_unit": 1000.0, "periodic": True, "elements": "quadratic",
                                                   "lattice_sites": "ids", "lagrangian": "separate",
                                                   "lagrangian_file": str(snap)}))
    li = zoom(req("latids", a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 8.0, x0 + 24.0], run=False))[0]["cmd"]
    assert "--ps-lattice-ids" in li and "--ps-lagrangian-input" not in li, li
    return f"{got.size} cells as the full run's to {err:.1e}; the next takes {e['seconds']:.1f} s; a run log's cells read"


def t_smooth():
    """A run on the smooth sheet: the zoom cuts the same sheet, sites and all, and finds the one the last zoom kept."""
    d = build()
    snap = d / f"combined_{SNAP}.hdf5"
    sites = "1.3333333333"            # (to the last digit: another number is another sheet)
    for ext in ("a_den", "a_vel", "a_streams"):
        shutil.copy(d / f"ps_output.{ext}", d / f"ps_smooth.{ext}")
    (d / "ps_smooth.runlog").write_text(f"RUNNING: {REPO / 'PS-DTFE'} {snap} {d / 'ps_smooth'} --periodic --exact "
                                        f"--ps-elements smooth --ps-smooth-sites {sites}\n")
    o = outputs()["ps_smooth"]
    x0 = float(o.lo[0])
    region = dict(a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 8.0, x0 + 24.0], fields=[["density", ""]])
    me = zoom(req("ps_smooth", **region))[0]
    c = me["cmd"]
    assert c[c.index("--ps-elements") + 1] == "smooth" and c[c.index("--ps-smooth-sites") + 1] == sites, c
    assert "--partition" not in c and "--ps-lattice-ids" not in c and not me["estimate"]["lattice_cached"], (c, me["estimate"])
    assert any("Solving for the smooth sheet, " in p for p in me["progress"]), me["progress"]
    again = zoom(req("ps_smooth", **region))[0]
    assert again["estimate"]["lattice_cached"] and any("Reading the smooth sheet" in p for p in again["progress"]), again
    # (its times are kept apart from the other cells', and those of another cut from this one's)
    ran = [t["like"] for t in run_times() if t["kind"] == "exact zoom"][-2:]
    deep = zoom(req("ps_smooth", a0=[x0 + 15.5, x0 + 16.5], a1=[x0 + 15.5, x0 + 16.5], fields=[["density", ""]], run=False))[0]["estimate"]
    assert ran == ["smooth 2, 1.33333 sites, lattice placed", "smooth 2, 1.33333 sites, lattice kept"] and deep["like"] not in ran and deep["like"].startswith("smooth "), (ran, deep)
    np.testing.assert_allclose(plane(again, 0), plane(me, 0), rtol=1e-6)
    # (a sheet in another of Explore's own folders is found there)
    look, before = req("ps_smooth", cache_dir="", run=False, **region), os.environ.get("LAMINA_CACHE_DIR")
    assert not zoom(look)[0]["estimate"]["lattice_cached"]
    os.environ["LAMINA_CACHE_DIR"] = str(TMP / "own cache")
    try:
        shutil.copytree(TMP / "cache", TMP / "own cache" / "tessellations")
        assert zoom(look)[0]["estimate"]["lattice_cached"], "a sheet kept in another folder is solved for again"
    finally:
        os.environ.pop("LAMINA_CACHE_DIR")
        if before is not None:
            os.environ["LAMINA_CACHE_DIR"] = before
    full = TMP / "smooth_full"
    subprocess.run([str(REPO / "PS-DTFE"), str(snap), str(full), "--input-format", "105", "--mpc-unit", "1000",
                    "--periodic", "--exact", "--grid", "40", "40", str(N), "--field", "density_a", "--ps-elements", "smooth",
                    "--ps-smooth-sites", sites], check=True, capture_output=True, timeout=900)
    g = np.fromfile(str(full) + ".a_den", np.float32).reshape(40, 40, N)[8:24, 8:24].astype(float)
    want, both = g[..., 12], g[..., [N - 2, N - 1, 0]].mean(axis=2)
    err = np.abs(plane(me, 0) - want).max() / want.max()
    assert err < 1e-5, err
    face = zoom(req("ps_smooth", index=N - 1, thickness=3, **region))[0]         # across the face of the periodic box
    assert np.abs(plane(face, 0) - both).max() < 1e-5 * both.max(), np.abs(plane(face, 0) - both).max() / both.max()
    listed = json.loads(subprocess.run([str(LAMINA), "runs", "list", "--json", "--root", str(ROOT)], capture_output=True, text=True,
                                       check=True, timeout=120).stdout)
    method = {Path(g["root"]).name: g["method"] for g in listed}
    assert method["ps_smooth"] == "PS-DTFE Smooth" and method["ps_output"] == "PS-DTFE", method
    (d / "ps_smooth.runlog").write_text((d / "ps_smooth.runlog").read_text().rstrip() + " --ps-starts-as-given\n")
    given = zoom(req("ps_smooth", **region))[0]
    assert "--ps-starts-as-given" in given["cmd"] and not given["estimate"]["lattice_cached"], given["estimate"]
    return f"{want.size} cells as the full run's to {err:.1e}; listed as {method['ps_smooth']}"


def t_dtfe_and_gone():
    """Standard DTFE runs; an output without its snapshot gets a note."""
    d = zoom(req("output", res=8))[0]
    den = plane(d, 0)
    assert d["grid"] == [8, 8, 1] and np.isfinite(den).all() and den.mean() > 0.2, (d["grid"], den.mean())
    gone = TMP / "gone" / "custom"
    gone.parent.mkdir(exist_ok=True)
    for f in build().glob("ps_output.a_*"):
        shutil.copy(f, gone.parent / f.name.replace("ps_output", "custom"))
    (gone.parent / "custom.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(TMP / "nowhere.hdf5"),
                                                             "box": [0, 0, 0, 40, 40, 40]}))
    p = subprocess.run([str(LAMINA), "explore", "zoom", "--root", str(ROOT), "--dir", str(gone.parent)],
                       input=json.dumps([req("x", output=str(gone))]), capture_output=True, text=True, timeout=120)
    out = json.loads(p.stdout)[0]
    assert not out["cmd"] and out["note"], out
    words.say("exact zoom of an output without its snapshot", out["note"])
    return f"DTFE mean density {den.mean():.3f}"


def _measured_size_model(want, part, lag_pad=8.0):
    """The launcher assumed 4.1 copies of every particle in a split; lamina pads each partition by the Lagrangian
    padding instead (tess_cache.h split_copies; 1.44 measured on TNG300-3 as 5^3): the built vertices and the GB they add
    follow."""
    if not want or not want.get("n_build") or not want.get("split"):
        return want
    side = float(want["particles"]) ** (1.0 / 3.0)
    copies = 1.0
    for p in part:
        copies *= 1.0 + 2.0 * lag_pad * p / side
    want = dict(want)
    want["new_gb"] *= copies / 4.1
    return want


def run_times():
    """The times lamina and the app kept of their own work (src/analysis/run_times.h)."""
    f = Path(os.environ["LAMINA_CACHE_DIR"]) / "run-times.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines()] if f.is_file() else []


def t_estimate():
    """The estimate and question before a long exact zoom (explore_zoom.exact_zoom_estimate): a 2x2x2 split with
    nothing cached (every partition built), then after that run (loaded or skipped by occupancy), then with twins of
    another Eulerian padding beside them (counted once) and alone (loaded, nothing rebuilt). The time is that of the
    runs that went the same way, another size's is rough, and without one there is none."""
    import explore  # noqa: F401
    import explore_zoom as XZ
    build()
    before = os.environ["LAMINA_CACHE_DIR"]
    os.environ["LAMINA_CACHE_DIR"] = str(TMP / "est_times")      # (no times of the zooms above)
    try:
        return estimate_steps(XZ)
    finally:
        os.environ["LAMINA_CACHE_DIR"] = before


def estimate_steps(XZ):
    o = outputs()["ps_output"]
    x0 = float(o.lo[0])
    a = (x0 + 8.0, x0 + 24.0)
    cache = TMP / "cache_est"
    seen = []
    for step in range(2):
        py = XZ.exact_zoom_plan(o, 2, 12, [0, 1], a, a, 8, None, str(cache), 8)
        shutil.rmtree(Path(py["root"]).parent, ignore_errors=True)
        want = _measured_size_model(XZ.ZoomMixin.exact_zoom_estimate(None, py), py["partition"])
        me = zoom(req("ps_output", a0=list(a), a1=list(a), res=8, cache_dir=str(cache), server_partitions=8,
                      run=step == 0, fields=[]))[0]
        assert me["partition"] == [2, 2, 2] and list(py["partition"]) == [2, 2, 2], (me.get("partition"), py["partition"])
        e = me["estimate"]
        for k in ("n_total", "n_skip", "n_load", "n_build", "particles", "split", "read_skipped"):
            assert e[k] == want[k], (k, e[k], want[k])
        assert str(e["cache_dir"]) == str(want["cache_dir"])
        assert abs(e["new_gb"] - want["new_gb"]) <= 1e-12 + 1e-9 * want["new_gb"]
        words.say(f"exact zoom of a snapshot in 8 partitions: the question, {'the first time' if step == 0 else 'again'}", e["text"])
        assert e["seconds"] is None and not e["asks"], e
        if step == 0:
            words.messages("exact zoom of a snapshot in 8 partitions: while it runs",
                           [re.sub(", about .* left$", ", about # s left", x) for x in me["progress"]])
        seen.append(f"{e['n_build']} built / {e['n_load']} loaded / {e['n_skip']} skipped")
    assert seen[0].startswith("8 built") and not seen[1].startswith("8 built"), seen
    # twins: each cached partition again as another Eulerian padding's run writes it (another 'padding=' line, another
    # name; a stack's padding 50 against the zoom's default). Counted once; then with only the twins left the run loads
    # them (cache_key_lines.h cacheMatchKey) and writes no tessellation of its own
    def twin_desc(b: bytes) -> bytes:
        i = b.index(b"\npadding=") + 9
        j = b.index(b"\n", i)
        return b[:i] + bytes((c - 48 + 1) % 10 + 48 if 48 <= c <= 57 else c for c in b[i:j]) + b[j:]
    own = sorted(cache.glob("tess_*.tess"))
    assert len(own) == 8 and all(b"\nlagPadding=" in f.read_bytes()[:4096] for f in own), own
    for i, f in enumerate(own):
        for suffix in ("", ".occ"):
            src = Path(str(f) + suffix)
            if src.is_file():
                n = int.from_bytes(src.read_bytes()[8:12], "little")
                raw = src.read_bytes()
                Path(cache / f"tess_twin{i:011d}_p-1.tess{suffix}").write_bytes(raw[:12] + twin_desc(raw[12:12 + n])
                                                                                 + raw[12 + n:])
    for step in range(2):
        py = XZ.exact_zoom_plan(o, 2, 12, [0, 1], a, a, 8, None, str(cache), 8)
        shutil.rmtree(Path(py["root"]).parent, ignore_errors=True)
        want = XZ.ZoomMixin.exact_zoom_estimate(None, py)
        me = zoom(req("ps_output", a0=list(a), a1=list(a), res=8, cache_dir=str(cache), server_partitions=8,
                      run=step == 1, fields=[["density", ""]]))[0]
        e = me["estimate"]
        for k in ("n_total", "n_skip", "n_load", "n_build", "read_skipped"):
            assert e[k] == want[k], (k, e[k], want[k])
        assert e["n_build"] == 0 and e["n_load"] + e["n_skip"] == 8, e
        seen.append(f"twins: {e['n_load']} loaded / {e['n_skip']} skipped" + (" (run)" if step else ""))
        if step == 0:
            for f in own:                  # only the twins left
                for suffix in ("", ".occ", ".flat"):
                    Path(str(f) + suffix).unlink(missing_ok=True)
    def again(res):
        return zoom(req("ps_output", a0=list(a), a1=list(a), res=res, cache_dir=str(cache), server_partitions=8, run=False))[0]["estimate"]
    ran = [t for t in run_times() if t["kind"] == "exact zoom" and "tessellation" in t["like"]][-2:]
    assert ran[0]["like"].startswith("builds") and ran[1]["like"].startswith("loads") and ran[1]["peak_gb"] > 0, ran
    same, other = again(8), again(4)
    assert same["seconds"] == ran[1]["seconds"] and other["seconds"] < ran[1]["seconds"], (same, other, ran)
    words.say("exact zoom after one like it: the question", same["text"])
    words.say("exact zoom after one of another size: the question", other["text"])
    with open(Path(os.environ["LAMINA_CACHE_DIR"]) / "run-times.jsonl", "a") as f:
        for _ in range(3):
            f.write(json.dumps({**ran[1], "seconds": 600, "when": ran[1]["when"] + 9}) + "\n")
    e = again(8)
    assert e["asks"] and e["seconds"] == 600, e
    left = sorted(p.name for p in cache.glob("tess_*.tess"))
    assert left == [f"tess_twin{i:011d}_p-1.tess" for i in range(8)], left     # loaded, nothing rebuilt
    # a server that took a run's 4 x 2 x 1 split has 8 partitions too: the zoom plans on that one, and on 2 x 2 x 2 beside it
    for name in left:
        raw = (cache / name).read_bytes()
        (cache / name.replace("twin", "wide")).write_bytes(raw.replace(b"\npartition=1 2,2,2,", b"\npartition=1 4,2,1,", 1))
    for want in ((2, 2, 2), (4, 2, 1)):
        py = XZ.exact_zoom_plan(o, 2, 12, [0, 1], a, a, 8, None, str(cache), 8)
        shutil.rmtree(Path(py["root"]).parent, ignore_errors=True)
        me = zoom(req("ps_output", a0=list(a), a1=list(a), res=8, cache_dir=str(cache), server_partitions=8, run=False, fields=[]))[0]
        assert tuple(me["partition"]) == tuple(py["partition"]) == want, (me["partition"], py["partition"], want)
        for name in left:
            (cache / name).unlink(missing_ok=True)
    return "; then ".join(seen)


def t_unasked():
    """The question before a zoom of a kind not measured yet that reads a large tessellation (sparse files here); a program
    ended by the system says so."""
    cache = TMP / "cache_large"
    build()
    ask = lambda: zoom(req("ps_output", cache_dir=str(cache), server_partitions=8, run=False, fields=[]))[0]["estimate"]
    before = os.environ["LAMINA_CACHE_DIR"]
    os.environ["LAMINA_CACHE_DIR"] = str(TMP / "large_times")          # (no times of the zooms above)
    try:
        zoom(req("ps_output", cache_dir=str(cache), server_partitions=8, fields=[]))
        os.environ["LAMINA_CACHE_DIR"] = str(TMP / "large_times_2")
        small = ask()
        for f in cache.glob("tess_*.occ"):
            f.unlink()
        for f in cache.glob("tess_*.tess"):
            os.truncate(f, 1_000_000_000)
        large = ask()
    finally:
        os.environ["LAMINA_CACHE_DIR"] = before
        shutil.rmtree(cache, ignore_errors=True)
    assert small["seconds"] is None is large["seconds"] and small["n_build"] == large["n_build"] == 0, (small, large)
    assert not small["asks"] and small["text"] == "" and large["asks"], (small, large)
    words.say("exact zoom of a large tessellation, none like it measured: the question", large["text"])
    if sys.platform == "win32":
        return
    repo = TMP / "killed"
    repo.mkdir(exist_ok=True)
    (repo / "PS-DTFE").write_text("#!/bin/sh\nkill -9 $$\n")
    (repo / "PS-DTFE").chmod(0o755)
    p = subprocess.run([str(LAMINA), "explore", "zoom", "--root", str(ROOT)], input=json.dumps([req("ps_output", repo=str(repo))]),
                       capture_output=True, text=True, timeout=120, env={**os.environ, "HOME": str(TMP / "home")})
    words.say("exact zoom ended by the system", json.loads(p.stdout)[0]["error"])
    (repo / "PS-DTFE").write_text("#!/bin/sh\necho \"terminate called after throwing an instance of 'std::bad_alloc'\"\n"
                                  "echo '  what():  std::bad_alloc'\nexit 134\n")
    p = subprocess.run([str(LAMINA), "explore", "zoom", "--root", str(ROOT)], input=json.dumps([req("ps_output", repo=str(repo))]),
                       capture_output=True, text=True, timeout=120, env={**os.environ, "HOME": str(TMP / "home")})
    words.say("exact zoom without the memory it needs", json.loads(p.stdout)[0]["error"])


def t_whole():
    """A tessellation kept whole (the query server's): the zoom loads it, also where the program would split the snapshot,
    and the question says so. One that does not fit in the free memory is left to the program."""
    d = build()
    env = {**os.environ, "HOME": str(TMP / "home"), "LAMINA_KEEP_TESS_FREE": "0"}
    need()
    subprocess.run([str(LAMINA), "explore", "keep-tessellation", str(d / "ps_output"), "--root", str(ROOT)], check=True,
                   capture_output=True, env=env, timeout=900)
    cache = TMP / "cache_whole"
    shutil.move(d / ".lamina-tessellation-cache", cache)
    own = [f.name for f in cache.glob("tess_*")]
    assert len([n for n in own if n.endswith(".tess")]) == 1, own
    os_env = {"LAMINA_AUTO_MINN": "1000",             # (the program then splits it itself)
              "LAMINA_CACHE_DIR": str(TMP / "whole_times")}                      # (no times of the zooms above)
    kept = {k: os.environ.get(k) for k in ("LAMINA_AUTO_MINN", "LAMINA_FREE_GB", "LAMINA_CACHE_DIR")}
    os.environ.update(os_env)
    try:
        apart = zoom(req("ps_output", cache_dir=str(TMP / "cache_apart")))[0]
        assert len(list((TMP / "cache_apart").glob("tess_*.tess"))) > 1, "not split without one"
        me = zoom(req("ps_output", cache_dir=str(cache)))[0]
        assert sorted(f.name for f in cache.glob("tess_*.tess")) == [n for n in own if n.endswith(".tess")], "built again"
        for k in range(5):
            assert np.allclose(plane(me, k), plane(apart, k), rtol=1e-6, atol=1e-6 * np.nanmax(np.abs(plane(apart, k)))), k
        e = me["estimate"]
        assert me["partition"] == [1, 1, 1] and (e["n_total"], e["n_load"], e["n_build"], e["new_gb"]) == (1, 1, 0, 0), e
        words.say("exact zoom with a tessellation kept whole: the question", e["text"])
        assert e["like"].startswith("loads the tessellation"), e
        # a file of an earlier build says '1,1,1,' where this one has nothing: the same tessellation
        f = next(cache.glob("tess_*.tess"))
        raw = f.read_bytes()
        n = int.from_bytes(raw[8:12], "little")
        desc = raw[12:12 + n]
        assert desc.count(b"\npartition=0  ") == 1, desc
        was = desc.replace(b"\npartition=0  ", b"\npartition=0 1,1,1, ")
        for g in cache.glob("tess_*"):
            g.unlink()
        index = int.from_bytes(raw[-16:-8], "little") + len(was) - n             # (where the file's own index is)
        (cache / "tess_0123456789abcdef_p-1.tess").write_bytes(raw[:8] + len(was).to_bytes(4, "little") + was + raw[12 + n:-16]
                                                               + index.to_bytes(8, "little") + raw[-8:])
        old = zoom(req("ps_output", cache_dir=str(cache)))[0]
        assert [g.name for g in cache.glob("tess_*.tess")] == ["tess_0123456789abcdef_p-1.tess"], "an earlier file is built again"
        assert all(np.array_equal(plane(old, k), plane(me, k), equal_nan=True) for k in range(5))
        os.environ["LAMINA_FREE_GB"] = "0.001"
        assert zoom(req("ps_output", cache_dir=str(cache), run=False))[0].get("partition") != [1, 1, 1], "more than fits"
        os.environ.pop("LAMINA_FREE_GB")
        # one of a run with other settings is another tessellation, which neither the zoom's run nor the app's tessellation loads
        snap = str(d / f"combined_{SNAP}.hdf5")
        for parts in (1, 2):
            for name, options in (("the zoom's own", []), ("scalar", ["--scalar-dataset", "ParticleIDs"]),
                                  ("padding", ["--padding", "9"] if parts == 1 else ["--ps-lagrangian-padding", "9"]),
                                  ("unit", ["--mpc-unit", "500"]), ("box", ["--box", "0", "50000", "0", "50000", "0", "50000"]),
                                  ("ICs", ["--ps-lagrangian-input", snap])):
                other = TMP / f"cache_of_{name}_{parts}"
                other.mkdir()
                subprocess.run([str(REPO / "PS-DTFE"), snap, str(TMP / "other_run"), "--input-format", "105", "--grid", "8", "--periodic", "--field",
                                "scalar_a" if name == "scalar" else "density_a", "--partition", *[str(parts)] * 3, "--tessellation-cache", str(other),
                                *options], check=True, capture_output=True, env=env, timeout=900)
                assert len(list(other.glob("tess_*.tess"))) == parts ** 3, (name, list(other.iterdir()))
                ask = req("ps_output", cache_dir=str(other), run=False)
                me = zoom(ask)[0]
                took = (me.get("partition") == [parts] * 3, me["estimate"]["n_load"] + me["estimate"]["n_skip"], me["estimate"]["n_build"] > 0)
                mine = name == "the zoom's own"
                assert took == ((True, parts ** 3, False) if mine else (False, 0, True)), (name, parts, took, me["estimate"])
                p = subprocess.run([str(LAMINA), "explore", "server", "--root", str(ROOT)], input=json.dumps([{**ask, "op": "plan"}]),
                                   capture_output=True, text=True, env=env, timeout=900)
                line = json.loads(p.stdout)[0]["text"]
                assert line.startswith("Ready, " if parts == 1 else "Built, ") == mine, (name, parts, line)
        # a run on a file of one's own, in its unit and box, with initial conditions: what its first zoom keeps the next one loads
        own_run = ROOT / "OWN-1-Dark" / f"snapdir_{SNAP}"
        own_run.mkdir(parents=True)
        for f in ("a_den", "a_vel", "a_streams"):
            shutil.copy(d / f"ps_output.{f}", own_run / f"mine.{f}")
        (own_run / "mine.gui.json").write_text(json.dumps({
            "estimator": "ps", "input_file": snap, "input_type": 105, "mpc_unit": 677.4, "box": [0, 41000, 0, 42000, 0, 43000], "periodic": False,
            "box_mpc": [v / 0.6774 for v in (0, 41, 0, 42, 0, 43)], "lagrangian_file": snap}))
        os.environ.pop("LAMINA_AUTO_MINN")
        first, then = (zoom({**req("ps_output", cache_dir=str(TMP / "cache_own"), run=run), "output": str(own_run / "mine")})[0]["estimate"]
                       for run in (True, False))
        assert (first["n_load"], first["n_build"], then["n_load"], then["n_build"]) == (0, 1, 1, 0), (first, then)
        shutil.rmtree(own_run.parent)
    finally:
        for k, v in kept.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return f"{len(own)} files kept, none added"


def app(*st, dumps=True, pids=(), **env):
    """lamina-app --explore-steps (offscreen) on the test root; Explore is tab 5."""
    need()
    if not APP.is_file():
        raise Skip(f"{APP} is not built")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(build() / "ps_output")}, *st]}))
    p = subprocess.run([str(APP), "--root", str(ROOT), "--explore-steps", str(f)], capture_output=True, text=True,
                       timeout=900, env=plain_env(TMP, pids, HOME=TMP / "home", LAMINA_ANALYSIS_CACHE=TMP / "cache", **env))
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout)
    return [e for e in out if "outputs" in e] if dumps else out     # the dumps (the other steps' notes left out)


def mplane(m):
    return np.array([np.nan if v is None else v for v in m["plane"]], float).reshape(m["w"], m["h"])


# an 8 x 8 cell square of the 24^3 map (image pixels: x 6..14, y 5..13 from the top)
DRAG = [6.0, 5.0, 14.0, 13.0]
SLICE = {"field": "density", "axis": 2, "index": 12, "zoom_kind_exact": True, "zoom_res": 64}


def t_class():
    """The caustic class in a zoom, of exact cells and of points: the axes collapsed there, in the map's colours."""
    raw, cls, cusp = (plane(zoom(req("ps_output", fields=[["caustic_class", c]]))[0], 0) for c in ("", "class", "cusp"))
    m = raw.astype(int)
    assert np.array_equal(cls, np.select([(m & b) > 0 for b in (32, 16, 8)], [3, 2, 1], 0)) and len(np.unique(cls)) > 1, np.unique(cls)
    assert np.array_equal(cusp, (m & 128) > 0), np.unique(cusp)
    f = build() / "ps_output.causticClass"
    np.full((N, N, N), 4, np.float32).tofile(str(f))
    try:
        d = app({"set": {**SLICE, "field": "caustic_class"}, "dump": True}, {"drag": DRAG, "dump": True}, {"hover": [3, 4], "dump": True})
        k = app({"set": {**SLICE, "field": "caustic_class", "zoom_kind_point": True}}, {"drag": DRAG, "dump": True})
    finally:
        f.unlink()
    z = d[1]["map"]
    assert z["zoomed"] and z["shown_field"] == "caustic_class" and set(np.unique(z["plane"])) <= {0, 1, 2, 3} and len(np.unique(z["plane"])) > 1
    assert (z["cmap"], z["lo"], z["hi"]) == ("classes", -0.5, 3.5) and d[2]["readout"].split("   ·   ")[-1].startswith("axes collapsed: "), d[2]["readout"]
    assert k[0]["map"]["zoomed"] and k[0]["map"]["shown_field"] == "caustic_class" and set(np.unique(k[0]["map"]["plane"])) <= {0, 1, 2, 3}


def t_qt_exact():
    """The tab: a drag with exact cell averages, the map's colours (32), the zoom's own, from memory, back to the whole slice."""
    bundle = TMP / "bundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    raw = app({"set": SLICE}, {"drag": DRAG}, {"save_info": True}, {"save_bundle": {"dir": str(bundle)}},
              {"save": {"path": str(TMP / "zoom.png")}}, {"save": {"path": str(TMP / "zoom.csv")}}, dumps=False)
    info = next(e for e in raw if "stem" in e)
    assert "_zoom-x10.00to23.33-y18.33to31.67Mpc_64pts-exact_" in info["stem"] and "smooth" not in info["stem"], info["stem"]
    assert info["context"]["pixels"] == [64, 64], info["context"]
    fig = json.loads((bundle / "figure.json").read_text())
    p0 = fig["panels"][0]
    assert np.allclose(p0["ext"], [10.0, 40 / 3 + 10.0, 55 / 3, 95 / 3]) and p0["n"] == 64, (p0["ext"], p0["n"])
    saved = next(e for e in raw if "saved" in e)
    assert saved["saved"] and (TMP / "zoom.png").stat().st_size > 1000, saved
    # the values' table: the zoom's own coordinates (its points' centres), not the box's
    head, *rows = (TMP / "zoom.csv").read_text().split()
    xy = np.array([r.split(",")[:2] for r in (rows[0], rows[-1])], float)
    half = 40 / 3 / 64 / 2
    assert head == "x_Mpc,y_Mpc,value" and len(rows) == 64 * 64, (head, len(rows))
    assert np.allclose(xy, [[10 + half, 55 / 3 + half], [70 / 3 - half, 95 / 3 - half]], atol=1e-5), xy
    d = app({"set": SLICE, "dump": True}, {"drag": DRAG, "dump": True}, {"set": {"range_mode": "zoom"}, "dump": True},
            {"press": "step_0", "dump": True}, {"drag": DRAG, "dump": True}, {"set": {"index": 13}, "dump": True},
            {"set": {"index": 14}, "dump": True}, {"set": {"index": 12}, "dump": True}, {"set": {"index": 13}},
            {"press": "step_0", "dump": True}, {"set": {"index": 12}, "dump": True}, {"drag": DRAG},
            {"set": {"axis": 0}, "dump": True})
    before, z, st, out, memo, left, next_, again, whole, still, axis = d
    m = z["map"]
    assert z["drawn"] and m["zoomed"] and (m["w"], m["h"]) == (64, 64), (z["zoom"], m.get("w"), m.get("h"))
    s = z["zoom"]["shown"]
    assert s["exact"] and s["ps"] and (s["n0"], s["n1"]) == (64, 64) and s["thickness"] == 1, s
    cell = 40.0 / N
    o = outputs()["ps_output"]
    lo = [float(v) for v in o.lo]
    assert abs(s["a0"][0] - (lo[0] + 6 * cell)) < 1e-6 and abs(s["a0"][1] - (lo[0] + 14 * cell)) < 1e-6, s["a0"]
    assert abs(s["a1"][0] - (lo[1] + 11 * cell)) < 1e-6 and abs(s["a1"][1] - (lo[1] + 19 * cell)) < 1e-6, s["a1"]
    # the same plane as 'lamina explore zoom' (and so as explore_zoom.py: t_python_parity) for the region gridded
    me = zoom(req("ps_output", a0=s["a0"], a1=s["a1"], res=64, fields=[["density", ""]]))[0]
    np.testing.assert_array_equal(mplane(m), plane(me, 0))
    # choice 32: the map's colour range; Range "this zoom": the zoom's own, gone with it and back with the next one
    span = lambda x: (x["map"]["lo"], x["map"]["hi"])
    assert span(z) == span(before) == span(out), (span(z), span(before), span(out))
    own = mplane(m)
    own = np.log10(own[own > 0]) if m["log"] else own[np.isfinite(own)]
    np.testing.assert_allclose(span(st), (own.min(), own.max()), rtol=1e-9)
    assert span(memo) == span(st) == span(again) != span(z), (span(memo), span(st))
    assert [x["range"]["mode"] for x in d] == ["cube", "cube", "zoom", "cube", "zoom", "zoom", "zoom", "zoom", "cube", "cube", "cube"], \
        [x["range"]["mode"] for x in d]
    # the overlays' frame: the 24^3 map's picture placed where it lies in the zoom's
    f = m["map_frame"]
    assert abs(f[0] + 6 * 8) < 1e-6 and abs(f[2] - 24 * 8) < 1e-6 and abs(f[1] + 5 * 8) < 1e-6, f
    assert not out["map"]["zoomed"] and out["map"]["w"] == N and "shown" not in out["zoom"], out["zoom"]
    assert memo["zoom"]["shown"]["memo"], memo["zoom"]
    np.testing.assert_array_equal(mplane(memo["map"]), mplane(m))
    # another slice: the window stays, magnified (no run), and is there again on its own slice; Whole slice ends that
    want = [6 / N, 5 / N, 14 / N, 13 / N]
    for x in (left, next_):
        assert not x["map"]["zoomed"] and "shown" not in x["zoom"] and not x["zoom"]["running"], x["zoom"]
        assert np.allclose(x["view"], want, atol=1e-6) and x["zoom"]["state"] == x["carried_note"] != "", x["view"]
    assert again["zoom"]["shown"]["memo"] and again["map"]["zoomed"], again["zoom"]
    np.testing.assert_array_equal(mplane(again["map"]), mplane(m))
    for x in (whole, still, axis):
        assert not x["map"]["zoomed"] and x["view"] == [0, 0, 1, 1] and "shown" not in x["zoom"], x["zoom"]
    assert whole["kept_zoom"] is None is still["kept_zoom"], whole["kept_zoom"]
    words.say("exact zoom", ["map title: " + z["title"], *(f"Zoom tab, {name}: {x['zoom']['state']}" for name, x in
              (("zoomed", z), ("the zoom's own colours", st), ("zoomed out", out), ("the same again", memo), ("another slice", left), ("another axis", axis)))])
    return f"colours {m['lo']:.3f}..{m['hi']:.3f} kept, stretched {st['map']['lo']:.3f}.."


def weighted_blocks(me, step):
    """The density-weighted means of a zoom's two in-plane components over its whole blocks of step x step cells: (u, v)."""
    rho, *uv = (plane(me, k)[:me["grid"][0] // step * step, :me["grid"][1] // step * step] for k in range(3))
    n = len(rho)
    total = lambda a: a.reshape(n // step, step, n // step, step).sum((1, 3))
    return [total(np.clip(rho, 0, None) * a) / total(np.clip(rho, 0, None)) for a in uv]


def t_qt_vectors():
    """The velocity's arrows of a zoom, on the map and in a nested zoom's square: the density-weighted means of its own cells; the
    shear's magnitude from its components."""
    bundle = TMP / "vbundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    z, shear, *raw = [x for x in app({"set": SLICE}, {"set": {"field": "velocity"}}, {"set": {"zoom_res": 256, "range_mode": "zoom"}}, {"drag": DRAG, "dump": True},
                                     {"set": {"field": "shear"}, "dump": True}, {"press": "step_0"}, {"set": {"field": "velocity", "nested_layout": "1x2"}},
                                     {"set": {"view": "nested"}}, {"set": {"zoom_kind_exact": True}}, {"set": {"zoom_res": 128}}, {"press": "zoom_run"},
                                     {"save_bundle": {"dir": str(bundle)}}, {"dump": True}, dumps=False) if "outputs" in x]
    uv, parts = [["density", ""], ["velocity", "x"], ["velocity", "y"]], ["xx", "xy", "xz", "yy", "yz"]
    s = z["zoom"]["shown"]
    p1 = raw[-1]["grid"]["panels"][1]
    assert p1["zoom_shown"] == "exact" and p1["component"] == "vectors", p1
    o = outputs()["ps_output"]
    ends = [[float(o.lo[j]) + p1["region"][2 * j + e] * float(o.length[j]) for e in (0, 1)] for j in (0, 1)]
    me, nested = zoom(req("ps_output", a0=s["a0"], a1=s["a1"], res=256, fields=[*uv, ["shear", "magnitude"], *(["shear", c] for c in parts)]),
                      req("ps_output", a0=ends[0], a1=ends[1], res=128, fields=uv))
    a = {k: np.array(v) for k, v in z["map"]["vectors"].items()}
    step = int(a["spacing"])
    u, v = weighted_blocks(me, step)
    i, j = (a["x"] // step).astype(int), ((256 - a["y"]) // step).astype(int)
    assert step == 4 and len(i) == u.size, (step, len(i))
    size = 3.2 * np.minimum(np.hypot(u, v) / z["map"]["hi"], 1) / np.hypot(u, v)
    np.testing.assert_allclose((a["dx"], -a["dy"]), ((u * size)[i, j], (v * size)[i, j]), rtol=1e-4, atol=1e-4)
    # the nested zoom's square: the same rule, the saved arrows in Mpc
    layer, = json.loads((bundle / "figure.json").read_text())["panels"][1]["overlay"]["vectors"]
    x, y, dx, dy = (np.array(layer[k]) for k in "xyuv")
    side = layer["shaft"] / 0.19
    step = round(side / ((ends[0][1] - ends[0][0]) / 128))
    u, v = weighted_blocks(nested, step)
    i, j = ((q - e[0]) // side for q, e in zip((x, y), ends))
    inside = (i >= 0) & (j >= 0) & (i < len(u)) & (j < len(u))
    i, j, dx, dy = (q[inside] for q in (i.astype(int), j.astype(int), dx, dy))
    near = np.abs(dx * v[i, j] - dy * u[i, j]) <= 1e-3 * np.hypot(dx, dy) * np.hypot(u, v)[i, j]
    assert inside.sum() == u.size and step > 1 and near.all() and (dx * u[i, j] + dy * v[i, j] >= 0).all(), (inside.sum(), step, near.mean())
    # smoothed in 3D: a zoom in the colours of the map it was dragged on, as under a 2D one
    for in3d in (False, True):
        whole, part = app({"set": {**SLICE, "field": "velocity", "smooth": 4, "smooth3d": in3d, "smooth2d": not in3d, "range_mode": "slice"}, "dump": True},
                          {"drag": DRAG, "dump": True})
        assert whole["map"]["smooth3d"] == in3d and part["map"]["zoomed"], (in3d, whole["map"]["smooth3d"])
        assert [whole["map"][k] for k in ("lo", "hi")] == [part["map"][k] for k in ("lo", "hi")], (in3d, part["map"]["lo"], part["map"]["hi"])
    # the shear
    m = shear["map"]
    xx, xy, xz, yy, yz = (plane(me, 4 + k) for k in range(5))
    want = np.sqrt(xx ** 2 + yy ** 2 + (xx + yy) ** 2 + 2 * (xy ** 2 + xz ** 2 + yz ** 2))
    np.testing.assert_allclose(plane(me, 3), want, rtol=1e-6)
    np.testing.assert_array_equal(mplane(m), plane(me, 3))
    assert (m["component"], m["log"]) == ("magnitude", True), (m["component"], m["log"])


def t_qt_colours():
    """Another Range, Clip or Smoothing chosen on a zoom: the colours the map has with it; its own range in place of a
    fixed one, which is there again after it; that of the part shown where it is magnified."""
    choices = [{}, {"range_mode": "slice"}, {"clip": 10}, {"range_mode": "cube"}, {"smooth": 4}, {"smooth": 0}, {"range_mode": "fixed"},
               {"vmin": "0.8", "vmax": "1.3"}, {"range_mode": "slice"}]
    st = [{"set": c, "dump": True} for c in choices]
    ranges = lambda dumps: [(x["map"]["lo"], x["map"]["hi"]) for x in dumps]
    on_map = app({"set": SLICE}, *st)
    zoomed = app({"set": SLICE}, {"drag": DRAG}, *st)
    assert all(x["map"]["zoomed"] for x in zoomed), [x["title"] for x in zoomed]
    assert ranges(zoomed) == ranges(on_map) and len(set(ranges(on_map))) >= 6, list(zip(choices, ranges(zoomed), ranges(on_map)))
    # dragged under a fixed range, then without; a slab
    fixed = {**SLICE, "range_mode": "fixed", "vmin": "0.8", "vmax": "1.3"}
    st = [{"set": {"range_mode": "cube"}, "dump": True}, {"set": {"range_mode": "slice"}, "dump": True}]
    on_map, zoomed = app({"set": {**fixed, "thickness": 3}}, *st), app({"set": {**fixed, "thickness": 3}}, {"drag": DRAG}, *st)
    assert zoomed[0]["map"]["zoomed"] and ranges(zoomed) == ranges(on_map), (ranges(zoomed), ranges(on_map))
    d = app({"set": fixed}, {"drag": DRAG, "dump": True}, {"set": {"range_mode": "zoom"}, "dump": True},
            {"set": {"zoom_kind_view": True}}, {"drag": [0, 0, 32, 32], "dump": True}, {"press": "step_1", "dump": True},
            {"press": "step_0", "dump": True})
    assert [x["range"]["mode"] for x in d] == ["fixed", "zoom", "zoom", "zoom", "fixed"], [x["range"] for x in d]
    by_hand, own, part, again, after = ranges(d)
    v = np.log10(mplane(d[1]["map"])) if d[1]["map"]["log"] else mplane(d[1]["map"])
    assert by_hand == after and own == again and np.allclose(own, (v.min(), v.max()), rtol=1e-9), (by_hand, own, again, after)
    v = v[:32, 32:]                          # (its upper left quarter: the first rows, the last columns)
    assert part != own and np.allclose(part, (v.min(), v.max()), rtol=1e-9), (part, own, (v.min(), v.max()))


def t_qt_deep_window():
    """The window of a deep zoom on another slice: a few of its cells more than it, about its middle, and the line says so."""
    d = app({"set": SLICE}, {"drag": DRAG}, {"drag": [20, 20, 40, 40], "dump": True}, {"set": {"index": 13}, "dump": True})
    s, v = d[0]["zoom"]["shown"], d[1]["view"]
    lo, ln = [float(x) for x in outputs()["ps_output"].lo], 40.0
    mid = [(sum(s["a0"]) / 2 - lo[0]) / ln, 1 - (sum(s["a1"]) / 2 - lo[1]) / ln]
    assert d[0]["line"]["steps"] == ["Whole slice", "exact ×3.0", "exact ×9.6"] and s["a0"][1] - s["a0"][0] < 8 * ln / N, (d[0]["line"], s)
    assert np.allclose([(v[0] + v[2]) / 2, (v[1] + v[3]) / 2], mid, atol=1e-9) and abs(v[2] - v[0] - 8 / N) < 1e-9, (v, mid)
    words.say("a deep zoom's window on another slice", d[1]["zoom"]["state"])


def t_qt_whole_slice():
    """The menu's Whole slice (its keys) does what the first step over the map does: the slice whole, the zoom, a
    magnified one too, still a step to go to."""
    d = app({"set": SLICE}, {"drag": DRAG, "dump": True}, {"key": "Ctrl+Shift+O"}, {"dump": True}, {"drag": DRAG}, {"press": "step_0", "dump": True},
            {"set": {"zoom_kind_view": True}}, {"drag": DRAG, "dump": True}, {"press": "grid_fill_f", "dump": True},
            {"set": {"grid_toggle": False}, "dump": True}, {"key": "Ctrl+Shift+O"}, {"dump": True},
            {"drag": DRAG}, {"press": "grid_fill_f"}, {"set": {"axis": 0}}, {"set": {"grid_toggle": False}, "dump": True},
            {"drag": DRAG}, {"set": {"axis": 1}, "dump": True})
    for x in (d.pop(), d.pop()):                   # (another slice axis, in the figure grid and on the map: whole)
        assert x["view"] == [0, 0, 1, 1] and x["zoom"]["state"] == "" and not x["can"]["whole_slice"], x["zoom"]
    grid, back = d.pop(4), d.pop(4)                # (the figure grid in between: the map magnified as it was)
    zoomed, key, button, seen, whole = d
    assert grid["view"] == [0, 0, 1, 1] and grid["can"]["whole_slice"], grid["view"]      # (its panels show that part)
    assert back["view"] == seen["view"] and back["zoom"]["state"] == seen["zoom"]["state"] and back["can"]["whole_slice"], back["view"]
    assert zoomed["map"]["zoomed"] and "shown" in zoomed["zoom"], zoomed["zoom"]
    can = [(x["can"]["whole_slice"], x["can"]["zoom_out"]) for x in d]      # (Zoom out: of a magnified view alone)
    assert can == [(True, False), (False, False), (False, False), (True, True), (False, False)], can
    lines = [(x["line"]["steps"], x["line"]["at"]) for x in d]
    exact, seen_too = ["Whole slice", "exact ×3.0"], ["Whole slice", "×3.0"]
    assert lines == [(exact, 1), (exact, 0), (exact, 0), (seen_too, 1), (seen_too, 0)], lines
    assert (grid["line"]["steps"], grid["line"]["at"]) == (seen_too, 1) and back["line"] == seen["line"], (grid["line"], back["line"])
    for x in (key, button, whole):
        assert not x["map"]["zoomed"] and "shown" not in x["zoom"] and x["view"] == [0, 0, 1, 1], x["view"]
    assert seen["view"] != [0, 0, 1, 1], seen["view"]
    # pressed while a deeper zoom is evaluated, or still planned: that one ends
    for until in (True, "plan"):
        deeper = {"drag": [8, 8, 56, 56], "no_wait": until}
        left = app({"set": SLICE}, {"drag": DRAG}, deeper, {"key": "Ctrl+Shift+O", "no_wait": True}, {"sleep": 4000}, {"dump": True})[-1]
        assert not left["map"]["zoomed"] and "shown" not in left["zoom"] and not left["zoom"]["running"], left["zoom"]
        assert left["zoom"]["state"] == "Cancelled" and left["line"]["steps"] == exact and left["line"]["at"] == 0, (left["zoom"], left["line"])


def t_qt_remembered():
    """The next session: the kind of zoom, its cells and colours, the figure grid's layout and the nested zoom's are as
    they were left; neither of them nor a run starts by itself; what an older version kept still loads."""
    left = {"zoom_kind_exact": True, "zoom_res": 128, "grid_layout": "2x3", "grid_range_panel": True,
            "grid_merge": True, "nested_layout": "1x3"}
    st = app({"set": left}, {"zoom_view": 2.0}, {"set": {"range_mode": "zoom"}}, {"state": True}, dumps=False)[-1]["state"]
    assert st["range_mode"] == "cube" and st["range_zoom"] and "stretch" not in st["zoom"], (st["range_mode"], st["zoom"])
    # (an older version: a tick on the Zoom page)
    ticked = {k: v for k, v in st.items() if k != "range_zoom"} | {"zoom": {**st["zoom"], "stretch": True}}
    for s, mode in ((st, "zoom"), (ticked, "zoom"), ({**ticked, "zoom": st["zoom"]}, "cube")):
        x = app({"restore": s, "dump": True}, {"zoom_view": 2.0}, {"dump": True})
        assert [y["range"]["mode"] for y in x] == ["cube", mode], (mode, [y["range"] for y in x])
    d = app({"restore": st, "dump": True}, {"set": {"grid_toggle": True}, "dump": True})
    for x in d:
        z, g = x["zoom"], x["grid"]
        assert (z["kind"], z["res"], z["running"]) == ("exact", 128, False), z
        assert (g["layout"], g["merge"], g["nested_layout"], g["zoom_running"]) == ("2x3", True, "1x3", None), g
    assert not d[0]["grid"]["shown"] and d[1]["grid"]["shown"]
    nested = app({"set": left}, {"set": {"view": "nested"}}, {"state": True}, dumps=False)[-1]["state"]
    g = app({"restore": nested, "dump": True}, {"set": {"view": "nested"}, "dump": True})
    assert [x["line"]["view"] for x in g] == ["map", "nested"] and not g[0]["grid"]["shown"], g[0]["line"]
    assert g[1]["grid"]["zoom_running"] is None and len([p for p in g[1]["grid"]["panels"] if p]) == 3, g[1]["grid"]
    # with the map's own per field (colours, a range by hand), the overlays and the grid's table beside them: all of it as it was
    both = app({"set": {"field": "velocity", "component": "y", "cmap": "cividis", "range_mode": "fixed"}}, {"set": {"vmin": "-300", "vmax": "500"}},
               {"set": {"field": "density", "axis": 1, "index": 7, "thickness": 3, "voids": True, "void_sigma": 2.5, "flow_mode": "stream", **left}},
               {"press": "grid_fill_f"}, {"set": {"grid_toggle": False}}, {"subtab": "overlays"}, {"state": True}, dumps=False)[-1]["state"]
    again = app({"restore": both}, {"state": True}, {"set": {"field": "velocity", "component": "y"}, "dump": True}, dumps=False)
    assert again[-2]["state"] == both, {k: (both.get(k), v) for k, v in again[-2]["state"].items() if v != both.get(k)}
    m = again[-1]["map"]
    assert (m["cmap"], m["lo"], m["hi"], m["thickness"]) == ("cividis", -300, 500, 3) and len(both["grid_rows"]) > 1, m
    # (the nested zoom was a tick of the figure grid, with its layout and panels, and a kind and size of its own)
    of_grid = {**both, "grid": {"layout": "2x3", "shared": False, "merge": True, "nested": True, "nested_kind": "point", "nested_res": 256}}
    n, g = app({"restore": of_grid}, {"set": {"view": "nested"}, "dump": True}, {"set": {"view": "grid"}, "dump": True})
    panels = [[p["field"] for p in x["grid"]["panels"]] for x in (n, g)]
    assert set(panels[0]) == {r["field"] for r in both["grid_rows"]} and len(set(panels[0])) == 6, panels
    assert g["grid"]["layout"] == "2x3" and panels[1] == ["density"] * 6 and n["zoom"]["kind"] == "exact", (panels, n["zoom"])
    old = {k: v for k, v in st.items() if k not in ("zoom", "grid", "tessellation")}
    z = app({"restore": old, "dump": True})[-1]
    assert z["zoom"]["kind"] == "view" and z["grid"]["layout"] == "1x2", (z["zoom"], z["grid"]["layout"])


def t_qt_folders():
    """The folder of an exact zoom's tessellation: the Tessellation folder of the settings, empty the scratch folder's,
    without that beside the data; one kept in another of them is loaded, not made again."""
    beside, chosen, scratch = build() / ".lamina-tessellation-cache", TMP / "chosen tess", TMP / "scratch"
    in_scratch = scratch / ".lamina-tessellation-cache"
    for f in (beside, chosen, scratch):
        shutil.rmtree(f, ignore_errors=True)
    scratch.mkdir()
    files = lambda d: sorted(p.name for p in d.glob("tess_*.tess"))
    drag = {"drag": DRAG, "dump": True}

    def zoomed(tessellation="", scratch=""):
        d = app({"folders": {"tessellation": str(tessellation), "scratch": str(scratch)}}, {"set": SLICE}, drag)[-1]
        assert d["map"]["zoomed"] and d["zoom"]["shown"]["exact"], d["zoom"]
        return [len(files(f)) for f in (beside, chosen, in_scratch)], d["server"]["state"]
    first, line = zoomed(chosen, scratch)
    assert first[0] == first[2] == 0 < first[1], first
    assert line.startswith("Ready"), line              # (the zoom has made it)
    shutil.rmtree(chosen)
    empty, _ = zoomed("", scratch)
    assert empty[0] == empty[1] == 0 < empty[2], empty
    made = {f: f.stat().st_mtime_ns for f in in_scratch.glob("tess_*.tess")}
    there, line = zoomed(chosen, scratch)              # (a Tessellation folder chosen later)
    assert there == empty and made == {f: f.stat().st_mtime_ns for f in in_scratch.glob("tess_*.tess")}, there
    assert line.startswith("Ready"), line
    in_scratch.rename(beside)
    there, line = zoomed("", scratch)
    assert there == [empty[2], 0, 0] and line.startswith("Ready"), (there, line)
    shutil.rmtree(beside)
    alone, _ = zoomed()
    assert alone[1] == alone[2] == 0 < alone[0], alone
    shutil.rmtree(beside)
    return f"{first[1]} tessellation file(s) each time"


def t_qt_magnify_back_slab():
    """Magnify (the canvas only), the steps back and forward, and choice 33 in the tab: a 3-cell slab's zoom, also from
    a comparison."""
    d = app({"set": SLICE, "dump": True}, {"drag": DRAG, "dump": True},
            {"set": {"zoom_kind_view": True}}, {"drag": [0, 0, 32, 32], "dump": True}, {"key": "Ctrl+[", "dump": True},
            {"key": "Ctrl+[", "dump": True}, {"key": "Ctrl+]", "dump": True}, {"key": "Ctrl+]", "dump": True}, {"key": "Ctrl+[", "dump": True},
            {"press": "step_0"}, {"set": {"thickness": 3, "zoom_kind_exact": True}}, {"drag": DRAG, "dump": True},
            {"press": "step_0"}, {"set": {"compare": str(build() / "output")}, "dump": True}, {"drag": DRAG, "dump": True})
    _b, z, mag, back1, back2, *again, slab, compared, of_it = d
    assert z["map"]["zoomed"] and z["zoom"]["view"] == [0, 0, 1, 1]
    v = mag["zoom"]["view"]
    assert mag["map"]["zoomed"] and abs(v[2] - 0.5) < 1e-9 and abs(v[3] - 0.5) < 1e-9, v
    trail = ["Whole slice", "exact ×3.0", "×6.0"]
    assert "shown" in mag["zoom"] and mag["line"]["steps"] == trail and mag["line"]["at"] == 2, mag["line"]
    assert back1["zoom"]["view"] == [0, 0, 1, 1] and back1["map"]["zoomed"] and back1["line"]["at"] == 1, back1["zoom"]
    assert not back2["map"]["zoomed"] and back2["map"]["w"] == N and back2["line"]["at"] == 0, back2["zoom"]
    assert not back2["can"]["step_back"] and back2["can"]["step_forward"] and not mag["can"]["step_forward"], back2["can"]
    # an evaluated zoom left and gone back to: its values, no run
    for x, was in zip(again, (back1, mag, back1)):
        assert x["line"] == {**was["line"], "steps": trail} and x["zoom"]["view"] == was["zoom"]["view"], (x["line"], was["line"])
        assert x["map"]["zoomed"] and not x["zoom"]["running"], x["zoom"]
        np.testing.assert_array_equal(mplane(x["map"]), mplane(z["map"]))
    s = slab["zoom"]["shown"]
    assert s["thickness"] == 3 and s["i0"] == 11 and slab["map"]["zoomed"], s
    me = zoom(req("ps_output", a0=s["a0"], a1=s["a1"], res=64, thickness=3, fields=[["density", ""]]))[0]
    assert np.allclose(mplane(slab["map"]), plane(me, 0), rtol=1e-12, atol=0)
    assert compared["map"]["compared"] and of_it["map"]["zoomed"] and of_it["zoom"]["shown"]["thickness"] == 3, of_it["zoom"]
    np.testing.assert_array_equal(mplane(of_it["map"]), mplane(slab["map"]))
    words.say("magnified, then back; a zoom three cells thick", [x["zoom"]["state"] for x in (mag, back1, back2, slab)])
    return f"magnified x2 then back; slab zoom {s['n0']}x{s['n1']}"


def t_qt_meanwhile():
    """A zoom that ends after the step, the slice, the axis, the output or the list of outputs has changed: the line over the map
    says what is on screen, and no step loses its values."""
    ps, dtfe = str(build() / "ps_output"), str(build() / "output")
    now, look, ended = {"no_wait": True}, {"dump": True}, [{"wait_server": True}, {"sleep": 300}, {"dump": True}]
    run, magnify, exact = {"press": "zoom_run", **now}, {"set": {"zoom_kind_view": True}}, {"set": {"zoom_kind_exact": True}}
    line = lambda x: (x["line"]["steps"][1:], x["line"]["at"], "shown" in x["zoom"])
    three = ["exact ×3.0", "exact ×4.0", "exact ×8.0"]

    # steps back while a magnified part is evaluated: every step keeps its values; the list read again meanwhile
    deep, again, far, back = app({"set": SLICE}, {"drag": DRAG}, {"drag": [8, 8, 56, 56]}, magnify, {"drag": [8, 8, 40, 40]}, exact, run,
                                 *[{"double_click": True, **now}] * 3, *ended, {"set": {"zoom_res": 80}}, run, {"refresh": True, **now}, *ended,
                                 {"select": dtfe}, {"refresh": True, **look}, {"select": ps, **look})
    assert line(deep) == (three, 3, True), line(deep)
    assert line(again) == (three, 3, True) and again["zoom"]["shown"]["n0"] == 80, (line(again), again["zoom"])
    assert line(far) == (["×3.0", "×4.0", "×8.0"], 3, False) and line(back) == (three, 3, True), (line(far), line(back))

    # the slice of a magnified part, or of a rectangle, that is being evaluated changes: the map stays where it is
    part, first, other, home = app({"set": SLICE}, magnify, {"drag": DRAG}, exact, run, {"set": {"index": 15}, **now}, *ended,
                                   {"set": {"index": 12}, **look}, {"press": "step_0"}, {"set": {"zoom_res": 72}}, {"drag": DRAG, **now},
                                   {"select": dtfe, **now}, *ended, {"set": {"axis": 1}}, {"set": {"zoom_res": 88}}, {"drag": DRAG, **now},
                                   {"set": {"axis": 2}, **now}, *ended)
    assert line(part) == (["×3.0"], 1, False) and part["zoom"]["view"][0] > 0.2 and not part["zoom"]["evaluate"], (line(part), part["zoom"])
    assert line(first) == (["exact ×3.0"], 1, True) and first["zoom"]["shown"]["index"] == 12, first["zoom"]
    assert line(other) == (["×3.0"], 0, False) and other["zoom"]["evaluate"] == "Zoom in first", (line(other), other["zoom"])
    assert other["zoom"]["view"] == [0, 0, 1, 1] and line(home) == ([], 0, False), (other["zoom"], line(home))

    # a thick comparison: the zoom of its slab stays on screen
    thick = app({"set": {**SLICE, "thickness": 4}}, {"set": {"compare": dtfe}}, {"drag": DRAG, **look})[0]
    assert line(thick) == (["exact ×3.0"], 1, True) and thick["zoom"]["shown"]["thickness"] == 4, (line(thick), thick["zoom"])


def t_qt_gestures():
    """The mouse's own events right after each other: a rectangle dragged adds a step, the wheel and a pinch change it, a
    double click goes one step back."""
    def mouse(*events):
        return {"gesture": {"on": "map", "mouse": [[what, 250 + x, 200 + y] for what, x, y in events]}, "no_wait": True, "dump": True}

    def drag(size):
        return mouse(("press", 0, 0), ("move", size / 2, size / 2), ("move", size, size), ("release", size, size))
    double = mouse(("press", 50, 50), ("release", 50, 50), ("double", 50, 50), ("release", 50, 50))
    wheel, pinch = ({"gesture": {"on": "map", **x}, "no_wait": True, "dump": True} for x in ({"wheel": 1}, {"pinch": 0.05}))
    one, two, nearer, pinched, *back, left, last = app({"set": {**SLICE, "zoom_kind_view": True}}, drag(400), drag(400), wheel, pinch,
                                                       double, double, double, wheel, {"wait_server": True, "dump": True})
    at = lambda x: (len(x["line"]["steps"]), x["line"]["at"])
    times = lambda x: float(x["line"]["steps"][-1][1:])
    assert at(one) == (2, 1) and at(two) == at(nearer) == at(pinched) == (3, 2), [at(x) for x in (one, two, nearer, pinched)]
    assert 1 < times(one) < times(two) < times(nearer) <= times(pinched), [times(x) for x in (one, two, nearer, pinched)]
    assert [at(x) for x in back] == [(3, 1), (3, 0), (3, 0)] and back[0]["zoom"]["view"] == one["zoom"]["view"], [at(x) for x in back]
    assert at(left) == at(last) == (2, 1) and left["zoom"]["view"] == last["zoom"]["view"] != [0, 0, 1, 1], (at(left), left["zoom"], last["zoom"])


def t_qt_slab_face():
    """The title of a thick slice across the face of a periodic box, and of its zoom: the cells both are made from."""
    face = {**SLICE, "index": 0, "thickness": 3}
    d = app({"set": face, "dump": True}, {"drag": DRAG, "dump": True}, {"press": "step_0"}, {"set": {"zoom_kind_point": True}},
            {"drag": DRAG, "dump": True})
    cell = 40.0 / N
    place = f"z = {-cell:.2f}–{2 * cell:.2f} Mpc (3 cells)"
    assert all(place in x["title"] for x in d), [x["title"] for x in d]
    assert [x["zoom"]["shown"]["i0"] for x in d[1:]] == [-1, -1] and all(x["map"]["zoomed"] for x in d[1:]), [x["zoom"]["shown"] for x in d[1:]]
    s = d[1]["zoom"]["shown"]
    me = zoom(req("ps_output", a0=s["a0"], a1=s["a1"], res=64, index=0, thickness=3, fields=[["density", ""]]))[0]
    assert np.allclose(mplane(d[1]["map"]), plane(me, 0), rtol=1e-12, atol=0)
    return place


def t_qt_window():
    """One window before a zoom, only for a long one (its time) or one whose memory, as its program plans it, may not fit
    beside a run (a process named PS-DTFE: pgrep's pattern). Under --explore-steps it is answered (yes, or as {"heavy": ..}
    says) and noted on the step, never a dialog nobody sees."""
    import signal
    if sys.platform == "win32" or not shutil.which("pgrep"):
        raise Skip("no pgrep here")
    fake = TMP / "fake_run"
    fake.mkdir(exist_ok=True)
    exe = fake / "PS-DTFE"
    shutil.copy(shutil.which("sleep"), exe)
    if sys.platform == "darwin":        # macOS kills a copy of a system program unless it is signed again (ad hoc)
        subprocess.run(["codesign", "-f", "-s", "-", str(exe)], check=True, capture_output=True)
    drag, no = {"drag": DRAG, "dump": True}, {"heavy": False}
    run = subprocess.Popen([str(exe), "600"])
    try:
        room = app({"set": SLICE}, no, drag, pids=[run.pid])[-1]
        short = app({"set": SLICE}, drag, pids=[run.pid], LAMINA_FREE_GB="1")[-1]
        nested = app({"set": {**SLICE, "nested_layout": "1x3"}}, {"set": {"view": "nested"}}, {"press": "zoom_run"}, {"dump": True},
                     dumps=False, pids=[run.pid], LAMINA_FREE_GB="1")
    finally:
        run.send_signal(signal.SIGTERM)
        run.wait()
    large = app({"set": {**SLICE, "zoom_res": 1024}}, no, drag, LAMINA_FREE_GB="0.2")[-1]        # (without a run)
    assert not large["map"]["zoomed"] and "Memory: " in large["asked_heavy"] and "running" not in large["asked_heavy"], large["asked_heavy"]
    words.say("an exact zoom that does not fit in memory: the question, refused",
              [*re.sub(r"Time: .*\n", "", large["asked_heavy"]).splitlines(), large["zoom"]["state"]])
    assert "asked_heavy" not in room and room["map"]["zoomed"], room.get("asked_heavy")
    asked = short["asked_heavy"]
    assert "PS-DTFE is running and may" in asked and "Memory: " in asked, asked
    assert short["drawn"] and short["map"]["zoomed"], short["zoom"]
    squares = "\n".join(e["asked_heavy"] for e in nested if "asked_heavy" in e)
    assert squares.count("Start the zoom?") == 1 and nested[-1]["grid"]["zoom_kept"] == 2, (squares, nested[-1]["grid"]["zoom_text"])
    kept, slow = Path(os.environ["LAMINA_CACHE_DIR"]) / "run-times.jsonl", plain_repo(TMP) / "PS-DTFE"
    had = kept.read_text()
    last = [t for t in run_times() if t["kind"] == "exact zoom"][-1]
    try:
        # (alone in the file: a run of the checks before, nearer in size to the larger zooms below, would be asked instead)
        kept.write_text(3 * (json.dumps({**last, "seconds": 600, "when": last["when"] + 9}) + "\n"))
        refused, long = app({"set": SLICE}, no, drag, {"heavy": True}, drag)
        # while one runs (here long enough to look at): its time left and Cancel in the place of the steps, whatever the
        # page and the view
        slow.unlink()
        slow.write_text(f'#!/bin/sh\nsleep 2\nexec "{REPO / "PS-DTFE"}" "$@"\n')
        slow.chmod(0o755)
        now = {"dump": True, "no_wait": True}
        one = app({"set": {**SLICE, "zoom_res": 512}}, {"subtab": "overlays"}, {"drag": DRAG, "no_wait": True}, {"sleep": 1000}, now,
                  {"press": "zoom_cancel", "no_wait": True}, {"sleep": 1500}, {"dump": True})
        all_ = app({"set": {**SLICE, "zoom_res": 512, "nested_layout": "1x3"}}, {"set": {"view": "nested"}}, {"press": "zoom_run", "no_wait": True},
                   {"sleep": 1000, "no_wait": True}, now, {"set": {"zoom_kind_point": True}, "no_wait": True}, {"press": "zoom_run", "no_wait": True}, now,
                   {"set": {"zoom_kind_exact": True}, "no_wait": True}, {"press": "zoom_run", "no_wait": True}, {"set": {"view": "map"}, "no_wait": True}, now, {"press": "zoom_cancel", "no_wait": True},
                   {"sleep": 1500, "no_wait": True},
                   {"set": {"view": "nested"}, "dump": True},
                   {"press": "zoom_run", "no_wait": True}, {"sleep": 1000, "no_wait": True}, {"press": "zoom_cancel", "no_wait": True}, {"sleep": 1500}, {"dump": True})
    finally:
        kept.write_text(had)
        slow.unlink()
        slow.symlink_to(REPO / "PS-DTFE")
    assert not refused["map"]["zoomed"] and long["map"]["zoomed"], (refused["zoom"], long["zoom"])
    assert refused["asked_heavy"] == long["asked_heavy"] and "Time: about 10 min" in long["asked_heavy"], long["asked_heavy"]
    assert "running" not in long["asked_heavy"], long["asked_heavy"]
    assert re.search(r", about [\d.]+ h left$", one[0]["line"]["run"] or "") and one[0]["line"]["line"] == [], one[0]["line"]
    assert one[1]["line"]["run"] is None and one[1]["zoom"]["state"] == "Cancelled" and one[1]["line"]["steps"] == [], (one[1]["line"], one[1]["zoom"])
    first, mixed, other, last, stopped = all_
    for x in (first, other):
        m = re.fullmatch(r"Panel 2 of 3, about ([\d.]+) h left, ([\d.]+) h in all", x["line"]["run"] or "")
        assert m and abs(float(m[2]) / float(m[1]) - 2) < 0.2, x["line"]
    # (point values waiting behind an exact square: how long all take is not known)
    assert mixed["grid"]["zoom_queue"] and re.fullmatch(r"Panel 2 of 3, about [\d.]+ h left", mixed["line"]["run"] or ""), mixed["line"]
    assert last["line"]["run"] is None and last["grid"]["zoom_queue"] == 0 == last["grid"]["zoom_kept"], last["grid"]
    assert stopped["line"]["run"] is None and stopped["grid"]["zoom_text"] == "Cancelled at panel 2", stopped["grid"]["zoom_text"]
    words.say("exact zoom beside a run: the question", re.sub(r"Time: .*\n", "", asked).splitlines())
    words.say("a long exact zoom: the question, refused", [*long["asked_heavy"].splitlines(), refused["zoom"]["state"]])


check("a square region one cell thick: explore_zoom.py's command, and its grids read back the same (density, "
      "velocity, divergence, folds, speed)", t_python_parity)
check("the caustic class in a zoom: its own cells' classes, in the map's colours", t_class)
check("choice 31: square cells (PS-DTFE's virtual grid, standard DTFE's region about the dragged centre)", t_square_cells)
check("choice 33: a slab of 3 cells averages as the map does (density by volume, velocity by mass, folds from the "
      "middle cell)", t_slab)
check("an exact zoom of a slab across the face of a periodic box (PS-DTFE, DTFE)", t_slab_face)
words.check("standard DTFE's exact zoom runs; an output without its snapshot gets a note", t_dtfe_and_gone, windows=None)
words.check("a run on curved lattice cells: the zoom cuts the same cells in the window (no tessellation) and gets the full "
      "run's cells", t_lattice, windows=None)
words.check("a run on the smooth sheet: the zoom cuts the same sheet, which the first zoom keeps, and gets the full run's cells", t_smooth, windows=None)
def t_qt_carry():
    """A zoom window carried to another output of the same box (explore_zoom._carry_zoom; Luuk's choice of 16 Dec):
    with no zoom of it in memory there and no tessellation loaded, the window is shown magnified from that output's
    grid, labelled, never an exact run; back on the first output its exact zoom comes from memory; moving the slice
    keeps the window, a view of one's own lets it go."""
    other = str(build() / "output")
    d = app({"set": SLICE}, {"drag": DRAG, "dump": True}, {"select": other, "dump": True},
            {"select": str(build() / "ps_output"), "dump": True}, {"select": other}, {"set": {"index": 11}, "dump": True},
            {"set": {"zoom_kind_view": True}}, {"drag": [2, 2, 12, 12]}, {"set": {"index": 10}, "dump": True})
    z, carried, back, moved, own = [x for x in d if "kept_zoom" in x]
    s = z["zoom"]["shown"]
    assert carried["output"] == other and "shown" not in carried["zoom"] and not carried["zoom"].get("running"), \
        carried["zoom"]
    assert carried["kept_zoom"] and carried["kept_zoom"]["exact"], carried["kept_zoom"]
    o = outputs()["output"]
    lo, ln = [float(v) for v in o.lo], [float(v) for v in o.length]
    want = [(s["a0"][0] - lo[0]) / ln[0], 1 - (s["a1"][1] - lo[1]) / ln[1], (s["a0"][1] - lo[0]) / ln[0],
            1 - (s["a1"][0] - lo[1]) / ln[1]]
    assert np.allclose(carried["view"], want, atol=1e-9), (carried["view"], want)
    assert carried["carried_note"] == carried["zoom"]["state"], carried
    steps = [x["line"]["steps"] for x in (z, carried, back, moved)]
    assert steps == [["Whole slice", f"{k}×3.0"] for k in ("exact ", "", "exact ", "")], steps
    assert back["zoom"]["shown"]["memo"] and back["map"]["zoomed"], back["zoom"]
    assert moved["view"] == carried["view"] and moved["carried_note"] == carried["carried_note"], moved["carried_note"]
    assert own["kept_zoom"] is None and not own["carried_note"], (own["kept_zoom"], own["carried_note"])
    words.say("a zoom carried to another output, back on the first, another slice, a view of one's own",
              [x["zoom"]["state"] for x in (carried, back, moved, own)])
    return f"view {np.round(carried['view'], 3).tolist()}"


def t_qt_grid_exact():
    """The nested zoom with exact cell averages (explore_grid.py's squares evaluated again): nothing runs before Evaluate;
    the second panel of 1 x 2 is the middle third run again, one slice cell thick, its cells those of lamina explore
    zoom; another slice starts no run (magnified, 'press Evaluate'), the slice back shows it from the store."""
    bundle = TMP / "gbundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    shutil.rmtree(build() / ".lamina-tessellation-cache", ignore_errors=True)
    raw = app({"set": {"field": "density", "axis": 2, "index": 12, "nested_layout": "1x2"}}, {"set": {"view": "nested"}},
              {"set": {"zoom_kind_exact": True}}, {"set": {"zoom_res": 64}, "dump": True},
              {"press": "zoom_run", "dump": True}, {"save_bundle": {"dir": str(bundle)}},
              {"set": {"index": 13}, "dump": True}, {"set": {"index": 12}, "dump": True},
              {"set": {"index": 13}}, {"press": "zoom_run", "dump": True}, {"set": {"smooth": 2.0}, "dump": True}, dumps=False)
    chosen, ran, other, back, again, smooth = [e for e in raw if "outputs" in e]
    assert chosen["grid"]["panels"][1]["zoom_shown"] == "magnified" and chosen["grid"]["zoom_kept"] == 0, chosen["grid"]
    assert [x["zoom"]["evaluate"] for x in (chosen, ran, other)] == ["", "All squares are evaluated", ""], ran["zoom"]
    assert ran["server"]["state"].startswith("Ready"), ran["server"]["state"]      # (its run has made the tessellation)
    g = ran["grid"]
    p1 = g["panels"][1]
    assert p1["step"] == 1 and p1["zoom_shown"] == "exact" and (p1["n0"], p1["n1"]) == (64, 64), (p1, g["zoom_text"])
    assert g["zoom_kept"] == 1 and g["zoom_running"] is None, g
    o = outputs()["ps_output"]
    lo, ln = [float(v) for v in o.lo], [float(v) for v in o.length]
    u0, u1, v0, v1 = p1["region"]
    assert np.allclose([u0, u1, v0, v1], [1 / 3, 2 / 3, 1 / 3, 2 / 3], atol=1e-9), p1["region"]
    me = zoom(req("ps_output", a0=[lo[0] + u0 * ln[0], lo[0] + u1 * ln[0]], a1=[lo[1] + v0 * ln[1], lo[1] + v1 * ln[1]],
                  res=64, fields=[["density", ""]]))[0]
    fig = json.loads((bundle / "figure.json").read_text())
    saved = np.load(bundle / fig["panels"][1]["values"])
    np.testing.assert_array_equal(saved.T, plane(me, 0))
    po = other["grid"]["panels"][1]
    assert po["zoom_shown"] == "magnified" and other["grid"]["zoom_running"] is None, po
    words.say("the nested zoom's exact zoom: evaluated, another slice, back, evaluated there",
              [x["grid"]["zoom_text"] for x in (ran, other, back, again)])
    words.say("the nested zoom's exact zoom of a smoothed map: the panels", smooth["grid"]["labels"])
    assert back["grid"]["panels"][1]["zoom_shown"] == "exact" and back["grid"]["zoom_kept"] == 1, back["grid"]["panels"][1]
    pa = again["grid"]["panels"][1]
    assert pa["zoom_shown"] == "exact" and pa["index"] == 13 and again["grid"]["zoom_kept"] == 2, (pa, again["grid"])


def t_qt_nested_from_map():
    """Evaluate takes the region on screen into the step shown. The nested zoom starts with the regions zoomed on the map, in
    order, whose values it shows again without a run; it comes back as it was left, until other regions were zoomed."""
    look, nested, to_map = {"dump": True}, {"set": {"view": "nested"}, "dump": True}, {"set": {"view": "map"}}
    d = app({"set": {**SLICE, "zoom_kind_view": True}}, {"drag": [4, 4, 16, 16], **look}, {"set": {"zoom_kind_exact": True}, **look},
            {"press": "zoom_run", **look}, {"drag": [16, 16, 48, 48], **look}, nested, {"drag": [2, 2, 20, 20], **look}, to_map, nested,
            to_map, {"press": "step_0"}, {"set": {"zoom_kind_view": True}}, {"drag": [12, 12, 20, 20], **look}, nested)
    seen, kind, ran, deeper, first, moved, left, other, again = d
    assert [x["zoom"]["evaluate"] for x in (kind, ran, deeper, other)] == ["", *["This region is evaluated"] * 2, ""], ran["zoom"]
    assert [x["line"]["steps"][1:] for x in (seen, kind, ran, deeper)] == [["×2.0"], ["×2.0"], ["exact ×2.0"], ["exact ×2.0", "exact ×4.0"]]
    assert not kind["map"]["zoomed"] and ran["map"]["zoomed"] and np.allclose(ran["zoom"]["steps"][0]["at"], seen["view"], atol=1 / 128), ran["zoom"]    # (on whole cells of the zoom)
    region = lambda x: [p["region"] for p in x["grid"]["panels"]]
    how = lambda x: [p["zoom_shown"] for p in x["grid"]["panels"][1:]]
    assert np.allclose(region(first), [[0, 1, 0, 1], [1 / 6, 2 / 3, 1 / 3, 5 / 6], [7 / 24, 13 / 24, 11 / 24, 17 / 24]], atol=1 / 128), region(first)
    assert how(first) == ["exact"] * 2 and first["zoom"]["evaluate"] == "All squares are evaluated", (first["grid"], first["zoom"])
    assert region(moved)[1] != region(first)[1] and how(moved) == ["magnified"] * 2 and region(left) == region(moved), (region(moved), region(left))
    assert other["line"]["steps"] == ["Whole slice", "×3.0"] and np.allclose(region(again), [[0, 1, 0, 1], [1 / 2, 5 / 6, 1 / 6, 1 / 2]]), region(again)


def t_qt_figure_grid():
    """The figure grid opened from an evaluated zoom, a rectangle: its region of every panel's grid, magnified, in the
    region's shape; saved by the app and by the script with the region's axes; the map again as it was evaluated."""
    from PIL import Image
    folder = TMP / "figure_grid"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    (folder / "matplotlibrc").write_text("")                           # (the app's font in the script too)
    bare = {"margins": "none", "match_data": True}
    st = ({"set": SLICE}, {"drag": [4.0, 7.0, 16.0, 12.0], "dump": True}, {"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_f", "dump": True})
    raw = app(*st, {"save_bundle": {"dir": str(folder)}}, {"save": {"path": str(folder / "app.png")}},
              {"save": {"path": str(folder / "bare.png"), "options": bare}}, {"save_info": True}, {"set": {"view": "map"}, "dump": True}, dumps=False)
    z, g, back = [e for e in raw if "outputs" in e]
    assert (z["line"]["steps"], g["line"]["steps"]) == (["Whole slice", "exact ×2.0"], ["Whole slice", "×2.0"]) and g["line"]["at"] == 1, g["line"]
    panels, size, high = (g["grid"][k] for k in ("panels", "size", "tile_h"))
    o, ext = outputs()["ps_output"], [*z["zoom"]["shown"]["a0"], *z["zoom"]["shown"]["a1"]]
    lo, length = [float(v) for v in o.lo], float(o.length[0])
    part = (np.array(ext) - np.repeat(lo[:2], 2)) / length
    assert all(np.allclose(p["region"], part, rtol=0, atol=1e-9) for p in panels) and np.ptp(ext[:2]) > 2 * np.ptp(ext[2:]), (panels, part)
    assert abs(high - size[2] * np.ptp(ext[2:]) / np.ptp(ext[:2])) <= 1 and size[1] == high, (size, high)
    fig = json.loads((folder / "figure.json").read_text())["panels"]
    assert all(np.allclose(p["ext"], ext) for p in fig), (fig[0]["ext"], ext)
    stem = next(e["stem"] for e in raw if "stem" in e)
    assert "_zoom-x{:.2f}to{:.2f}-y{:.2f}to{:.2f}Mpc_".format(*ext) in stem, stem
    v = np.load(folder / fig[0]["values"]).T                           # (its points in the cells of the output's own grid)
    i, j = (np.floor((a + (np.arange(m) + 0.5) / m * (b - a)) * N).astype(int) for m, a, b in ((v.shape[0], *part[:2]), (v.shape[1], *part[2:])))
    np.testing.assert_array_equal(v, np.fromfile(build() / "ps_output.a_den", np.float32).reshape(N, N, N)[np.ix_(i, j, [12])][..., 0])
    app(*st, {"save": {"path": str(folder / "script.png")}}, LAMINA_NATIVE_FIGURES="0", PYTHON=sys.executable, MATPLOTLIBRC=folder)
    a, b = (Image.open(folder / f"{k}.png").size for k in ("app", "script"))
    # (matplotlib 3.10 lays the names and numbers beside the panels out up to 1% wider than 3.11, whose layout the app has)
    assert abs(a[0] - b[0]) <= 0.02 * b[0] and abs(a[1] - b[1]) <= 8, (a, b)
    assert Image.open(folder / "bare.png").size == (2 * v.shape[0], v.shape[1]), (Image.open(folder / "bare.png").size, v.shape)
    assert back["line"]["steps"] == z["line"]["steps"] and back["map"]["zoomed"] and back["map"]["plane"] == z["map"]["plane"], back["line"]
    return f"app {a[0]}x{a[1]}, script {b[0]}x{b[1]}"


def t_qt_flow_zoom():
    """A zoom's streamlines are seeded over the zoomed region (explore._geometry: the zoom's own window), not the
    whole slice's few lines through it magnified; the map again: over the whole slice."""
    d = app({"set": dict(SLICE, flow_mode="stream"), "dump": True}, {"drag": DRAG, "dump": True},
            {"press": "step_0", "dump": True})
    whole, z, out = d
    s = z["zoom"]["shown"]
    o = outputs()["ps_output"]
    lo, ln = [float(v) for v in o.lo], [float(v) for v in o.length]

    def window(key):
        parts = key.split("|")
        return [float(v) for v in parts[5].split(",")] + [float(v) for v in parts[6].split(",")]
    assert np.allclose(window(whole["flow"]["key"]), [lo[0], lo[1], lo[0] + ln[0], lo[1] + ln[1]]), whole["flow"]["key"]
    assert np.allclose(window(z["flow"]["key"]), [s["a0"][0], s["a1"][0], s["a0"][1], s["a1"][1]]), (z["flow"]["key"], s)
    assert np.allclose(window(out["flow"]["key"]), window(whole["flow"]["key"])), out["flow"]["key"]
    return z["flow"]["key"].split("|")[5:7]


def t_qt_light():
    """Brightness from density in a zoom: its own density's, of the cells or at the points it was evaluated with."""
    out = {}
    for kind in ("exact", "point"):
        b = TMP / f"light-{kind}"
        b.mkdir(exist_ok=True)
        whole, z = app({"set": {**SLICE, "field": "divergence", "light": True, f"zoom_kind_{kind}": True}, "dump": True}, {"drag": DRAG, "dump": True},
                       {"save_bundle": {"dir": str(b)}})
        s = z["zoom"]["shown"]
        assert z["map"]["zoomed"] and s["exact"] == (kind == "exact") and z["light"] == whole["light"], (kind, z["light"], whole["light"])
        rho = (plane(zoom(req("ps_output", a0=s["a0"], a1=s["a1"], res=64, fields=[["density", ""]]))[0], 0) if s["exact"] else
               mplane(app({"set": {**SLICE, "zoom_kind_point": True}}, {"drag": DRAG, "dump": True})[0]["map"]))
        t = np.clip((np.log10(np.maximum(rho, 1e-30)) - z["light"]["lo"]) / (z["light"]["hi"] - z["light"]["lo"]), 0, 1)
        light = np.load(b / json.loads((b / "figure.json").read_text())["panels"][0]["light"])
        out[kind] = np.abs(light - (0.3 + 0.7 * t ** 0.8).T).max()        # (explore_view.h kLightFloorSigned, kLightPower)
        assert light.shape == (64, 64) and np.ptp(light) > 0.1 and out[kind] < 1e-6, (kind, light.shape, out[kind])
    return ", ".join(f"{k}: off by {v:.1e} at most" for k, v in out.items())


def t_qt_hires_zoom():
    """A rectangle dragged on a hi-res slice (Luuk, 17 Dec: it said 'already at its own resolution'): the same exact
    zoom as on the grid slice holding the plane, at least the hi-res slice's own side per side (96 here, the zoom
    asked for 64), the menu back on the grid slice at the plane's axis and cell, the hi-res map's colours kept."""
    d = build()
    o = outputs()["ps_output"]
    lo, ln = [float(v) for v in o.lo], [float(v) for v in o.length]
    side = 96
    cell = ln[2] / N
    center = lo[2] + 12.5 * cell
    rng = np.random.default_rng(9)
    (np.exp(0.2 * rng.normal(size=side * side))).astype(np.float64).tofile(str(d / "ps_output.pts_den"))
    sidecar = ROOT / SIM / "hires_plane_z12.json"
    sidecar.write_text(json.dumps({"axis": "z", "u_axis": "x", "v_axis": "y", "u0": lo[0], "u1": lo[0] + ln[0],
                                   "v0": lo[1], "v1": lo[1] + ln[1], "nu": side, "nv": side, "supersample": 1,
                                   "center": center, "thickness": 0.0, "planes": 1, "redshift": 0.0, "box": ln[0]}))
    try:
        h, z = app({"set": {"field": "density", "axis": 2, "index": 3, "zoom_kind_exact": True, "zoom_res": 64}},
                   {"set": {"hires": str(sidecar)}, "dump": True}, {"drag": [24.0, 20.0, 56.0, 52.0], "dump": True})
    finally:
        sidecar.unlink()
        (d / "ps_output.pts_den").unlink()
    assert h["map"]["w"] == side and h["map"]["h"] == side, (h["map"]["w"], h["map"]["h"], h["hires"], h["title"])
    assert z["hires"]["data"] == "", z["hires"]
    m = z["map"]
    s = z["zoom"]["shown"]
    assert z["drawn"] and m["zoomed"] and s["exact"] and s["thickness"] == 1, z["zoom"]
    assert max(s["n0"], s["n1"]) == side, (s["n0"], s["n1"])
    assert abs(s["a0"][0] - (lo[0] + 24 / side * ln[0])) < 1e-6 and abs(s["a0"][1] - (lo[0] + 56 / side * ln[0])) < 1e-6, s
    assert abs(s["a1"][0] - (lo[1] + 44 / side * ln[1])) < 1e-6 and abs(s["a1"][1] - (lo[1] + 76 / side * ln[1])) < 1e-6, s
    assert (m["lo"], m["hi"]) == (h["map"]["lo"], h["map"]["hi"]), (m["lo"], m["hi"], h["map"]["lo"], h["map"]["hi"])
    me = zoom(req("ps_output", a0=s["a0"], a1=s["a1"], res=side, fields=[["density", ""]]))[0]
    np.testing.assert_array_equal(mplane(m), plane(me, 0))
    words.say("a hi-res slice zoomed", z["zoom"]["state"])
    return f"{s['n0']} x {s['n1']} exact cells of slice 12"


words.check("the estimate and question before a long exact zoom (nothing cached, then loaded or skipped by occupancy, then "
      "another padding's twins counted once and loaded), as "
      "explore_zoom.py", t_estimate, windows=None)
words.check("the question before an exact zoom of a large tessellation, none like it measured; one ended by the system", t_unasked, windows=None)
words.check("an exact zoom loads the tessellation kept whole, an earlier build's too, and the question says so", t_whole, windows=None)
words.check("the Qt tab: an exact zoom of a dragged square (the same cells as lamina explore zoom), the map's colours kept "
      "(32) or stretched, from memory, the whole slice, the window magnified on another slice", t_qt_exact, windows=None)
check("the Qt tab: the menu's Whole slice, the first step over the map, a zoom that runs then", t_qt_whole_slice)
check("the Qt tab: the zoom's, the nested zoom's and the figure grid's settings after a restart, an older version's too", t_qt_remembered)
check("the Qt tab: the folder of the tessellation: the settings', the scratch folder's, beside the data, or where it is kept", t_qt_folders)
check("the velocity's arrows of a zoom, on the map and in a nested zoom: density-weighted; the shear's magnitude", t_qt_vectors)
words.check("the Qt tab: a zoom takes the colours of another Range, Clip or Smoothing as the map does", t_qt_colours, windows=None)
words.check("the Qt tab: a deep zoom's window on another slice, about its middle", t_qt_deep_window, windows=None)
words.check("the Qt tab: Magnify, a step back and forward without a run, a 3-cell slab's zoom (33)", t_qt_magnify_back_slab, windows=None)
check("the Qt tab: a zoom that ends once the step, the slice, the axis or the output has changed; the parts it evaluates", t_qt_meanwhile)
check("the Qt tab: a rectangle dragged, the wheel, a pinch and double clicks at once", t_qt_gestures)
check("the Qt tab: a thick slice across the face of a periodic box and its zoom: the same cells, the same title", t_qt_slab_face)
words.check("the Qt tab: the nested zoom evaluated by exact runs (the cells of lamina explore zoom), none before "
      "Evaluate nor by a slice step, from the store", t_qt_grid_exact, windows=None)
check("the nested zoom starts with the regions zoomed on the map, their values shown again; it comes back as left", t_qt_nested_from_map)
check("the figure grid of an evaluated zoom's region: the same part in every panel, saved by the app and the script", t_qt_figure_grid)
check("the Qt tab: a zoom's flow lines seeded over the zoomed region", t_qt_flow_zoom)
check("the Qt tab: a zoom's colours as bright as its own density is high", t_qt_light)
words.check("the Qt tab: a rectangle dragged on a hi-res slice is zoomed with exact cell averages, at least the slice's own "
      "side per side, on the grid slice holding it", t_qt_hires_zoom, windows=None)
words.check("the Qt tab: a zoom window carried to another output: magnified from its grid when not evaluated, from memory "
      "back on the first, kept with the slice", t_qt_carry, windows=None)
words.check("the Qt tab: one window before a long exact zoom, or one that may not fit beside a run; none before a short one", t_qt_window, windows=None)
raise SystemExit(summary())
