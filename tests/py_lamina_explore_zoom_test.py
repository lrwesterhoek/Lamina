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

from _app_golden import AppGolden, outline, plain_env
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
    env = {**os.environ, "LAMINA_GPU": "0"}
    subprocess.run(py["cmd"], check=True, capture_output=True, env=env, timeout=900)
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
    """The tab: a drag with exact cell averages, the map's colours (32), stretch, from memory, Back, Zoom out."""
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
    d = app({"set": SLICE, "dump": True}, {"drag": DRAG, "dump": True}, {"set": {"zoom_stretch": True}, "dump": True},
            {"press": "zoom_out", "dump": True}, {"drag": DRAG, "dump": True}, {"set": {"index": 13}, "dump": True},
            {"set": {"index": 14}, "dump": True}, {"set": {"index": 12}, "dump": True}, {"set": {"index": 13}},
            {"press": "zoom_out", "dump": True}, {"set": {"index": 12}, "dump": True}, {"drag": DRAG},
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
    # choice 32: the map's colour range; ticked, the zoom's own
    assert (m["lo"], m["hi"]) == (before["map"]["lo"], before["map"]["hi"]), (m["lo"], m["hi"], before["map"]["lo"])
    assert (st["map"]["lo"], st["map"]["hi"]) != (m["lo"], m["hi"])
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


def t_qt_colours():
    """Another Range, Clip or Smoothing chosen on a zoom: the colours the map has with it; the zoom's own range is greyed
    under a fixed one."""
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
    d = app({"set": SLICE}, {"widgets": True}, {"set": {"range_mode": "fixed", "vmin": "0.8", "vmax": "1.3"}}, {"widgets": True}, dumps=False)
    line = [next(t for t in outline(x["controls"]) if "Stretch the colours" in t) for x in d if "controls" in x]
    words.say("Stretch the colours to the zoom: with the whole cube's range, with a fixed one", line)


def t_qt_deep_window():
    """The window of a deep zoom on another slice: a few of its cells more than it, about its middle, and the line says so."""
    d = app({"set": SLICE}, {"drag": DRAG}, {"drag": [20, 20, 40, 40], "dump": True}, {"set": {"index": 13}, "dump": True})
    s, v = d[0]["zoom"]["shown"], d[1]["view"]
    lo, ln = [float(x) for x in outputs()["ps_output"].lo], 40.0
    mid = [(sum(s["a0"]) / 2 - lo[0]) / ln, 1 - (sum(s["a1"]) / 2 - lo[1]) / ln]
    assert s["depth"] == 2 and s["a0"][1] - s["a0"][0] < 8 * ln / N, s
    assert np.allclose([(v[0] + v[2]) / 2, (v[1] + v[3]) / 2], mid, atol=1e-9) and abs(v[2] - v[0] - 8 / N) < 1e-9, (v, mid)
    words.say("a deep zoom's window on another slice", d[1]["zoom"]["state"])


def t_qt_whole_slice():
    """The menu's Whole slice (its keys) does what the Zoom tab's button does: a zoom goes, a magnified one too."""
    d = app({"set": SLICE}, {"drag": DRAG, "dump": True}, {"key": "Ctrl+Shift+O"}, {"dump": True}, {"drag": DRAG}, {"press": "zoom_out", "dump": True},
            {"set": {"zoom_kind_view": True}}, {"drag": DRAG, "dump": True}, {"press": "grid_fill_f", "dump": True},
            {"set": {"grid_toggle": False}, "dump": True}, {"key": "Ctrl+Shift+O"}, {"dump": True},
            {"drag": DRAG}, {"press": "grid_fill_f"}, {"set": {"axis": 0}}, {"set": {"grid_toggle": False}, "dump": True},
            {"drag": DRAG}, {"set": {"axis": 1}, "dump": True})
    for x in (d.pop(), d.pop()):                   # (another slice axis, in the figure grid and on the map: whole)
        assert x["view"] == [0, 0, 1, 1] and x["zoom"]["state"] == "" and not x["can"]["whole_slice"], x["zoom"]
    grid, back = d.pop(4), d.pop(4)                # (the figure grid in between: the map magnified as it was)
    zoomed, key, button, seen, whole = d
    assert grid["view"] == [0, 0, 1, 1] and not grid["can"]["whole_slice"], grid["view"]
    assert back["view"] == seen["view"] and back["zoom"]["state"] == seen["zoom"]["state"] and back["can"]["whole_slice"], back["view"]
    assert zoomed["map"]["zoomed"] and "shown" in zoomed["zoom"], zoomed["zoom"]
    can = [(x["can"]["whole_slice"], x["can"]["zoom_out"]) for x in d]      # (Zoom out: of a magnified view alone)
    assert can == [(True, False), (False, False), (False, False), (True, True), (False, False)], can
    for x in (key, button, whole):
        assert not x["map"]["zoomed"] and "shown" not in x["zoom"] and x["view"] == [0, 0, 1, 1], x["view"]
    assert seen["view"] != [0, 0, 1, 1], seen["view"]
    # pressed (Back too) while a deeper zoom is evaluated: that one ends, the map stays as it is
    deeper = {"drag": [8, 8, 56, 56], "no_wait": True}
    for button in ("zoom_out", "zoom_back"):
        left = app({"set": SLICE}, {"drag": DRAG}, deeper, {"press": button, "no_wait": True}, {"sleep": 4000}, {"dump": True})[-1]
        assert not left["map"]["zoomed"] and "shown" not in left["zoom"] and not left["zoom"]["running"], (button, left["zoom"])
        assert left["zoom"]["state"] == "Cancelled", (button, left["zoom"]["state"])


def t_qt_remembered():
    """The next session: the kind of zoom, its cells and colours, the figure grid's layout and nested zoom are as they
    were left; neither the grid nor a run starts by itself; what an older version kept still loads."""
    left = {"zoom_kind_exact": True, "zoom_res": 128, "zoom_stretch": True, "grid_layout": "2x3", "grid_shared": False,
            "grid_merge": True, "grid_zoom_kind": "exact", "grid_zoom_res": 256}
    st = app({"set": left}, {"state": True}, dumps=False)[-1]["state"]
    d = app({"restore": st, "dump": True}, {"set": {"grid_toggle": True}, "dump": True})
    for x in d:
        z, g = x["zoom"], x["grid"]
        assert (z["kind"], z["res"], z["stretch"], z["running"]) == ("exact", 128, True, False), z
        assert (g["layout"], g["merge"], g["zoom_kind"], g["zoom_running"]) == ("2x3", True, "exact", None), g
    assert not d[0]["grid"]["shown"] and d[1]["grid"]["shown"]
    nested = app({"set": left}, {"set": {"grid_zoom": True}}, {"state": True}, dumps=False)[-1]["state"]
    g = app({"restore": nested, "dump": True}, {"set": {"grid_toggle": True}, "dump": True})
    assert [x["grid"]["zoom"] for x in g] == [True, True] and not g[0]["grid"]["shown"], g[0]["grid"]
    assert g[1]["grid"]["zoom_running"] is None and len([p for p in g[1]["grid"]["panels"] if p]) == 6, g[1]["grid"]
    # with the map's own per field (colours, a range by hand), the overlays and the grid's table beside them: all of it as it was
    both = app({"set": {"field": "velocity", "component": "y", "cmap": "cividis", "range_mode": "fixed"}}, {"set": {"vmin": "-300", "vmax": "500"}},
               {"set": {"field": "density", "axis": 1, "index": 7, "thickness": 3, "voids": True, "void_sigma": 2.5, "flow_mode": "stream", **left}},
               {"press": "grid_fill_f"}, {"set": {"grid_toggle": False}}, {"subtab": "overlays"}, {"state": True}, dumps=False)[-1]["state"]
    again = app({"restore": both}, {"state": True}, {"set": {"field": "velocity", "component": "y"}, "dump": True}, dumps=False)
    assert again[-2]["state"] == both, {k: (both.get(k), v) for k, v in again[-2]["state"].items() if v != both.get(k)}
    m = again[-1]["map"]
    assert (m["cmap"], m["lo"], m["hi"], m["thickness"]) == ("cividis", -300, 500, 3) and len(both["grid_rows"]) > 1, m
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
    """Magnify (the canvas only), Back through views and levels, and choice 33 in the tab: a 3-cell slab's zoom."""
    d = app({"set": SLICE, "dump": True}, {"drag": DRAG, "dump": True},
            {"set": {"zoom_kind_view": True}}, {"drag": [0, 0, 32, 32], "dump": True}, {"press": "zoom_back", "dump": True},
            {"press": "zoom_back", "dump": True}, {"set": {"thickness": 3, "zoom_kind_exact": True}},
            {"drag": DRAG, "dump": True})
    _b, z, mag, back1, back2, slab = d
    assert z["map"]["zoomed"] and z["zoom"]["view"] == [0, 0, 1, 1]
    v = mag["zoom"]["view"]
    assert mag["map"]["zoomed"] and abs(v[2] - 0.5) < 1e-9 and abs(v[3] - 0.5) < 1e-9, v
    assert "shown" in mag["zoom"] and mag["zoom"]["shown"]["depth"] == 1
    assert back1["zoom"]["view"] == [0, 0, 1, 1] and back1["map"]["zoomed"], back1["zoom"]
    assert not back2["map"]["zoomed"] and back2["map"]["w"] == N, back2["zoom"]
    s = slab["zoom"]["shown"]
    assert s["thickness"] == 3 and s["i0"] == 11 and slab["map"]["zoomed"], s
    me = zoom(req("ps_output", a0=s["a0"], a1=s["a1"], res=64, thickness=3, fields=[["density", ""]]))[0]
    assert np.allclose(mplane(slab["map"]), plane(me, 0), rtol=1e-12, atol=0)
    words.say("magnified, then back; a zoom three cells thick", [x["zoom"]["state"] for x in (mag, back1, back2, slab)])
    return f"magnified x2 then back; slab zoom {s['n0']}x{s['n1']}"


def t_qt_slab_face():
    """The title of a thick slice across the face of a periodic box, and of its zoom: the cells both are made from."""
    face = {**SLICE, "index": 0, "thickness": 3}
    d = app({"set": face, "dump": True}, {"drag": DRAG, "dump": True}, {"press": "zoom_out"}, {"set": {"zoom_kind_point": True}},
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
        nested = app({"set": {"field": "density", "axis": 2, "index": 12, "grid_layout": "1x3"}}, {"set": {"grid_zoom": True}},
                     {"set": {"grid_zoom_res": 64}}, {"set": {"grid_zoom_kind": "exact"}}, {"dump": True}, dumps=False,
                     pids=[run.pid], LAMINA_FREE_GB="1")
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
    kept = Path(os.environ["LAMINA_CACHE_DIR"]) / "run-times.jsonl"
    had = kept.read_text()
    last = [t for t in run_times() if t["kind"] == "exact zoom"][-1]
    try:
        with open(kept, "a") as f:
            for _ in range(3):
                f.write(json.dumps({**last, "seconds": 600, "when": last["when"] + 9}) + "\n")
        refused, long = app({"set": SLICE}, no, drag, {"heavy": True}, drag)
    finally:
        kept.write_text(had)
    assert not refused["map"]["zoomed"] and long["map"]["zoomed"], (refused["zoom"], long["zoom"])
    assert refused["asked_heavy"] == long["asked_heavy"] and "Time: about 10 min" in long["asked_heavy"], long["asked_heavy"]
    assert "running" not in long["asked_heavy"], long["asked_heavy"]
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
    assert back["zoom"]["shown"]["memo"] and back["map"]["zoomed"], back["zoom"]
    assert moved["view"] == carried["view"] and moved["carried_note"] == carried["carried_note"], moved["carried_note"]
    assert own["kept_zoom"] is None and not own["carried_note"], (own["kept_zoom"], own["carried_note"])
    words.say("a zoom carried to another output, back on the first, another slice, a view of one's own",
              [x["zoom"]["state"] for x in (carried, back, moved, own)])
    return f"view {np.round(carried['view'], 3).tolist()}"


def t_qt_grid_exact():
    """The figure grid's nested zoom with exact cell averages (explore_grid.py's squares evaluated again): the second
    panel of 1 x 2 is the middle third run again, one slice cell thick, its cells those of lamina explore zoom; another
    slice starts no run (magnified, 'press Evaluate'), the slice back shows it from the store, Evaluate runs it."""
    bundle = TMP / "gbundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    shutil.rmtree(build() / ".lamina-tessellation-cache", ignore_errors=True)
    raw = app({"set": {"field": "density", "axis": 2, "index": 12}}, {"set": {"grid_layout": "1x2"}},
              {"set": {"grid_zoom": True}}, {"set": {"grid_zoom_res": 64}}, {"set": {"grid_zoom_kind": "exact"}},
              {"dump": True}, {"save_bundle": {"dir": str(bundle)}},
              {"set": {"index": 13}, "dump": True}, {"set": {"index": 12}, "dump": True},
              {"set": {"index": 13}}, {"press": "grid_zoom_run", "dump": True}, {"set": {"smooth": 2.0}, "dump": True}, dumps=False)
    ran, other, back, again, smooth = [e for e in raw if "outputs" in e]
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
    words.say("the figure grid's exact zoom: evaluated, another slice, back, evaluated there",
              [x["grid"]["zoom_text"] for x in (ran, other, back, again)])
    assert [x["grid"]["zoom_time"] for x in (ran, other, back, again)] == ["", "1 panel magnified: press Evaluate", "", ""], other["grid"]["zoom_time"]
    words.say("the figure grid's exact zoom of a smoothed map: the panels", smooth["grid"]["labels"])
    assert back["grid"]["panels"][1]["zoom_shown"] == "exact" and back["grid"]["zoom_kept"] == 1, back["grid"]["panels"][1]
    pa = again["grid"]["panels"][1]
    assert pa["zoom_shown"] == "exact" and pa["index"] == 13 and again["grid"]["zoom_kept"] == 2, (pa, again["grid"])


def t_qt_flow_zoom():
    """A zoom's streamlines are seeded over the zoomed region (explore._geometry: the zoom's own window), not the
    whole slice's few lines through it magnified; the map again: over the whole slice."""
    d = app({"set": dict(SLICE, flow_mode="stream"), "dump": True}, {"drag": DRAG, "dump": True},
            {"press": "zoom_out", "dump": True})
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
      "(32) or stretched, from memory, Zoom out, the window magnified on another slice", t_qt_exact, windows=None)
check("the Qt tab: the menu's Whole slice is the Zoom tab's", t_qt_whole_slice)
check("the Qt tab: the zoom's and the figure grid's settings after a restart", t_qt_remembered)
check("the Qt tab: the folder of the tessellation: the settings', the scratch folder's, beside the data, or where it is kept", t_qt_folders)
words.check("the Qt tab: a zoom takes the colours of another Range, Clip or Smoothing as the map does", t_qt_colours, windows=None)
words.check("the Qt tab: a deep zoom's window on another slice, about its middle", t_qt_deep_window, windows=None)
words.check("the Qt tab: Magnify, Back through the view and the zoom level, a 3-cell slab's zoom (33)", t_qt_magnify_back_slab, windows=None)
check("the Qt tab: a thick slice across the face of a periodic box and its zoom: the same cells, the same title", t_qt_slab_face)
words.check("the Qt tab: the figure grid's nested zoom evaluated by exact runs (the cells of lamina explore zoom), none "
      "started by a slice step, from the store, Evaluate", t_qt_grid_exact, windows=None)
check("the Qt tab: a zoom's flow lines seeded over the zoomed region", t_qt_flow_zoom)
words.check("the Qt tab: a rectangle dragged on a hi-res slice is zoomed with exact cell averages, at least the slice's own "
      "side per side, on the grid slice holding it", t_qt_hires_zoom, windows=None)
words.check("the Qt tab: a zoom window carried to another output: magnified from its grid when not evaluated, from memory "
      "back on the first, kept with the slice", t_qt_carry, windows=None)
words.check("the Qt tab: one window before a long exact zoom, or one that may not fit beside a run; none before a short one", t_qt_window, windows=None)
raise SystemExit(summary())
