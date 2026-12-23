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
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_zoom_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
os.environ["LAMINA_LATTICE_CACHE_MIN_GB"] = "0"          # (t_lattice: the placed lattice is kept on a nearly full disk too)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
SIM, SNAP, N = "ZOOM-1-Dark", "099", 24
ROOT = TMP / "root"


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
    strip = lambda c: [v for v in c if "dtfe-zoom-" not in v]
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
    assert me["estimate"]["lattice"] and me["estimate"]["seconds"] < 60, me["estimate"]
    # the placed lattice kept in the cache folder: the next zoom reads it instead of the snapshot, same cells
    cache = Path(c[c.index("--tessellation-cache") + 1])
    assert len(list(cache.glob("lattice_*.bin"))) == 1 and not me["estimate"]["lattice_cached"], (cache, me["estimate"])
    again = zoom(req("lattice", a0=[x0 + 8.0, x0 + 24.0], a1=[x0 + 8.0, x0 + 24.0], fields=[["density", ""]]))[0]
    assert again["estimate"]["lattice_cached"] and "from the cache" in again["estimate"]["text"], again["estimate"]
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
    return f"{got.size} cells as the full run's to {err:.1e}; estimate {me['estimate']['seconds']:.1f} s; a run log's cells read"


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
    assert not out["cmd"] and "no snapshot" in out["note"], out
    return f"DTFE mean density {den.mean():.3f}; '{out['note']}'"


def _measured_size_model(want, part, lag_pad=8.0):
    """The launcher assumed 4.1 copies of every particle in a split; lamina pads each partition by the Lagrangian
    padding instead (tess_cache.h split_copies; 1.44 measured on TNG300-3 as 5^3): the built vertices, the GB they add
    and their build/deposit/save seconds follow."""
    if not want or not want.get("n_build") or not want.get("split"):
        return want
    side = float(want["particles"]) ** (1.0 / 3.0)
    copies = 1.0
    for p in part:
        copies *= 1.0 + 2.0 * lag_pad * p / side
    vpb = 6.0e6 / 0.884e9                                 # explore_zoom.cc kEstVerticesPerByte
    bv_py = want["new_gb"] * 1e9 * vpb
    bv = bv_py * copies / 4.1
    want = dict(want)
    want["new_gb"] = bv / vpb / 1e9
    want["seconds"] += (bv - bv_py) * (2.7e-7 + 3.7e-6 + 1.0 / vpb / 1.5e8) / 3   # kEstDeposit/Build/Save, kEstConcurrency
    return want


def t_estimate():
    """The time estimate and question before a long exact zoom (explore_zoom.exact_zoom_estimate, _confirm_exact): a
    2x2x2 split with nothing cached (every partition built), then after that run (loaded or skipped by occupancy), then
    with twins of another Eulerian padding beside them (counted once) and alone (loaded, nothing rebuilt)."""
    import explore  # noqa: F401
    import explore_zoom as XZ
    build()
    o = outputs()["ps_output"]
    x0 = float(o.lo[0])
    a = (x0 + 8.0, x0 + 24.0)
    cache = TMP / "cache_est"
    seen = []
    for step in range(2):
        py = XZ.exact_zoom_plan(o, 2, 12, [0, 1], a, a, 8, None, str(cache), 8)
        shutil.rmtree(Path(py["root"]).parent, ignore_errors=True)
        want = _measured_size_model(XZ.ZoomMixin.exact_zoom_estimate(None, py), py["partition"])
        asked = []
        fake = type("Fake", (), {"confirm_exact": staticmethod(lambda t: asked.append(t) or False)})()
        XZ.ZoomMixin._confirm_exact(fake, want)
        me = zoom(req("ps_output", a0=list(a), a1=list(a), res=8, cache_dir=str(cache), server_partitions=8,
                      run=step == 0, fields=[]))[0]
        assert me["partition"] == [2, 2, 2] and list(py["partition"]) == [2, 2, 2], (me.get("partition"), py["partition"])
        e = me["estimate"]
        for k in ("n_total", "n_skip", "n_load", "n_build", "particles", "split", "read_skipped"):
            assert e[k] == want[k], (k, e[k], want[k])
        assert str(e["cache_dir"]) == str(want["cache_dir"])
        assert abs(e["seconds"] - want["seconds"]) <= 1e-9 * want["seconds"], (e["seconds"], want["seconds"])
        assert abs(e["new_gb"] - want["new_gb"]) <= 1e-12 + 1e-9 * want["new_gb"]
        assert e["text"] == asked[0].replace("while the a large", "while a large"), (e["text"], asked[0])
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
    left = sorted(p.name for p in cache.glob("tess_*.tess"))
    assert left == [f"tess_twin{i:011d}_p-1.tess" for i in range(8)], left     # loaded, nothing rebuilt
    return "; then ".join(seen)


def app(*st, dumps=True):
    """lamina-app --explore-steps (offscreen) on the test root; Explore is tab 5."""
    need()
    if not APP.is_file():
        raise Skip(f"{APP} is not built")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(build() / "ps_output")}, *st]}))
    p = subprocess.run([str(APP), "--root", str(ROOT), "--explore-steps", str(f)], capture_output=True, text=True,
                       timeout=900, env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen",
                                         "HOME": str(TMP / "home"), "LAMINA_ANALYSIS_CACHE": str(TMP / "cache")})
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout)
    return [e for e in out if "outputs" in e] if dumps else out     # the dumps (the other steps' notes left out)


def mplane(m):
    return np.array([np.nan if v is None else v for v in m["plane"]], float).reshape(m["w"], m["h"])


# an 8 x 8 cell square of the 24^3 map (image pixels: x 6..14, y 5..13 from the top)
DRAG = [6.0, 5.0, 14.0, 13.0]
SLICE = {"field": "density", "axis": 2, "index": 12, "zoom_kind_exact": True, "zoom_res": 64}


def t_qt_exact():
    """The tab: a drag with exact cell averages, the map's colours (32), stretch, from memory, Back, Zoom out."""
    bundle = TMP / "bundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    raw = app({"set": SLICE}, {"drag": DRAG}, {"save_info": True}, {"save_bundle": {"dir": str(bundle)}},
              {"save": {"path": str(TMP / "zoom.png")}}, dumps=False)
    info = next(e for e in raw if "stem" in e)
    assert "_zoom-x10.00to23.33-y18.33to31.67Mpc_64pts-exact_" in info["stem"] and "smooth" not in info["stem"], info["stem"]
    assert info["context"]["pixels"] == [64, 64], info["context"]
    fig = json.loads((bundle / "figure.json").read_text())
    p0 = fig["panels"][0]
    assert np.allclose(p0["ext"], [10.0, 40 / 3 + 10.0, 55 / 3, 95 / 3]) and p0["n"] == 64, (p0["ext"], p0["n"])
    saved = next(e for e in raw if "saved" in e)
    assert saved["saved"] and (TMP / "zoom.png").stat().st_size > 1000, saved
    d = app({"set": SLICE, "dump": True}, {"drag": DRAG, "dump": True}, {"set": {"zoom_stretch": True}, "dump": True},
            {"press": "zoom_out", "dump": True}, {"drag": DRAG, "dump": True}, {"set": {"index": 13}, "dump": True})
    before, z, st, out, memo, left = d
    m = z["map"]
    assert z["drawn"] and m["zoomed"] and (m["w"], m["h"]) == (64, 64), (z["zoom"], m.get("w"), m.get("h"))
    s = z["zoom"]["shown"]
    assert s["exact"] and s["ps"] and (s["n0"], s["n1"]) == (64, 64) and s["thickness"] == 1, s
    assert "exact zoom 64 × 64" in z["title"] and "the map's range" in z["title"], z["title"]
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
    assert (st["map"]["lo"], st["map"]["hi"]) != (m["lo"], m["hi"]) and "the map's range" not in st["title"]
    # the overlays' frame: the 24^3 map's picture placed where it lies in the zoom's
    f = m["map_frame"]
    assert abs(f[0] + 6 * 8) < 1e-6 and abs(f[2] - 24 * 8) < 1e-6 and abs(f[1] + 5 * 8) < 1e-6, f
    assert not out["map"]["zoomed"] and out["map"]["w"] == N and "shown" not in out["zoom"], out["zoom"]
    assert memo["zoom"]["shown"]["memo"] and "from memory" in memo["zoom"]["state"], memo["zoom"]
    np.testing.assert_array_equal(mplane(memo["map"]), mplane(m))
    assert not left["map"]["zoomed"] and "zoom left" in left["zoom"]["state"], left["zoom"]
    return f"{z['zoom']['state'][:60]}…; colours {m['lo']:.3f}..{m['hi']:.3f} kept, stretched {st['map']['lo']:.3f}.."


def t_qt_exact_panel_folder():
    """An exact zoom keeps its tessellation in the folder the Point values panel names (typed, or the roomier disk a
    load moved it to), not a second copy beside the data."""
    mine = TMP / "panel tess"
    shutil.rmtree(mine, ignore_errors=True)
    beside = build() / ".dtfe-tessellation-cache"
    before = sorted(p.name for p in beside.glob("tess_*.tess")) if beside.is_dir() else []
    d = app({"set": {"server_cache": str(mine)}}, {"set": SLICE}, {"drag": DRAG, "dump": True})
    assert d[-1]["map"]["zoomed"], d[-1]["zoom"]
    made = sorted(p.name for p in mine.glob("tess_*.tess"))
    after = sorted(p.name for p in beside.glob("tess_*.tess")) if beside.is_dir() else []
    assert made and after == before, (made, before, after)
    return f"{len(made)} tessellation file(s) in the panel's folder, none added beside the data"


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
    assert "3 slice cells thick" in slab["zoom"]["state"], slab["zoom"]["state"]
    return f"magnified x2 then back; slab zoom {s['n0']}x{s['n1']}"


def t_qt_beside_dtfe():
    """A run going beside the app (a process named PS-DTFE: pgrep's pattern): an exact zoom asks 'Start it anyway?'
    (heavy_ok). Under --explore-steps the question is answered yes and noted on the step, never a dialog nobody sees
    (17 Dec: the Mac's suite hung an hour on it beside a TNG300 PS run)."""
    import shutil
    import signal
    import sys
    if sys.platform == "win32" or not shutil.which("pgrep"):
        raise Skip("no pgrep here")
    fake = TMP / "fake_run"
    fake.mkdir(exist_ok=True)
    exe = fake / "PS-DTFE"
    shutil.copy(shutil.which("sleep"), exe)
    if sys.platform == "darwin":        # macOS kills a copy of a system program unless it is signed again (ad hoc)
        subprocess.run(["codesign", "-f", "-s", "-", str(exe)], check=True, capture_output=True)
    run = subprocess.Popen([str(exe), "600"])
    try:
        d = app({"set": SLICE}, {"drag": DRAG, "dump": True})
    finally:
        run.send_signal(signal.SIGTERM)
        run.wait()
    z = d[-1]
    asked = z.get("asked_heavy", "")
    assert "Exact zoom" in asked and "A DTFE run is going (PS-DTFE pid" in asked, asked[:300]
    assert z["drawn"] and z["map"]["zoomed"], z["zoom"]
    return asked.split("\n")[0][:90]


check("a square region one cell thick: explore_zoom.py's command, and its grids read back the same (density, "
      "velocity, divergence, folds, speed)", t_python_parity)
check("choice 31: square cells (PS-DTFE's virtual grid, standard DTFE's region about the dragged centre)", t_square_cells)
check("choice 33: a slab of 3 cells averages as the map does (density by volume, velocity by mass, folds from the "
      "middle cell)", t_slab)
check("standard DTFE's exact zoom runs; an output without its snapshot gets a note", t_dtfe_and_gone)
check("a run on curved lattice cells: the zoom cuts the same cells in the window (no tessellation) and gets the full "
      "run's cells", t_lattice)
def t_qt_carry():
    """A zoom window carried to another output of the same box (explore_zoom._carry_zoom; Luuk's choice of 16 Dec):
    with no zoom of it in memory there and no tessellation loaded, the window is shown magnified from that output's
    grid, labelled, never an exact run; back on the first output its exact zoom comes from memory; moving the slice
    drops the window."""
    other = str(build() / "output")
    d = app({"set": SLICE}, {"drag": DRAG, "dump": True}, {"select": other, "dump": True},
            {"select": str(build() / "ps_output"), "dump": True}, {"select": other}, {"set": {"index": 11}, "dump": True})
    z, carried, back, moved = [x for x in d if "kept_zoom" in x]
    s = z["zoom"]["shown"]
    assert carried["output"] == other and "shown" not in carried["zoom"] and not carried["zoom"].get("running"), \
        carried["zoom"]
    assert carried["kept_zoom"] and carried["kept_zoom"]["exact"], carried["kept_zoom"]
    assert "magnified from this output's grid cells" in carried["zoom"]["state"], carried["zoom"]["state"]
    o = outputs()["output"]
    lo, ln = [float(v) for v in o.lo], [float(v) for v in o.length]
    want = [(s["a0"][0] - lo[0]) / ln[0], 1 - (s["a1"][1] - lo[1]) / ln[1], (s["a0"][1] - lo[0]) / ln[0],
            1 - (s["a1"][0] - lo[1]) / ln[1]]
    assert np.allclose(carried["view"], want, atol=1e-9), (carried["view"], want)
    assert carried["carried_note"] == carried["zoom"]["state"] and "kept from" in carried["carried_note"], carried
    assert back["zoom"]["shown"]["memo"] and back["map"]["zoomed"], back["zoom"]
    assert moved["kept_zoom"] is None and not moved["carried_note"], (moved["kept_zoom"], moved["carried_note"])
    assert moved["zoom"]["state"].startswith("magnified ×3.0"), moved["zoom"]["state"]   # (still magnified: its own line)
    return f"view {np.round(carried['view'], 3).tolist()}; back: {back['zoom']['state'][:50]}…"


def t_qt_grid_exact():
    """The figure grid's nested zoom with exact cell averages (explore_grid.py's squares evaluated again): the second
    panel of 1 x 2 is the middle third run again, one slice cell thick, its cells those of lamina explore zoom; another
    slice starts no run (magnified, 'press Evaluate'), the slice back shows it from the store, Evaluate runs it."""
    bundle = TMP / "gbundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    raw = app({"set": {"field": "density", "axis": 2, "index": 12}}, {"set": {"grid_layout": "1x2"}},
              {"set": {"grid_zoom": True}}, {"set": {"grid_zoom_res": 64}}, {"set": {"grid_zoom_kind": "exact"}},
              {"dump": True}, {"save_bundle": {"dir": str(bundle)}},
              {"set": {"index": 13}, "dump": True}, {"set": {"index": 12}, "dump": True},
              {"set": {"index": 13}}, {"press": "grid_zoom_run", "dump": True}, dumps=False)
    ran, other, back, again = [e for e in raw if "outputs" in e]
    g = ran["grid"]
    p1 = g["panels"][1]
    assert p1["step"] == 1 and p1["zoom_shown"] == "exact" and (p1["n0"], p1["n1"]) == (64, 64), (p1, g["zoom_text"])
    assert g["zoom_kept"] == 1 and g["zoom_running"] is None and "square 2: exact cell averages in" in g["zoom_text"], g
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
    assert "press Evaluate" in other["grid"]["zoom_text"], other["grid"]["zoom_text"]
    assert back["grid"]["panels"][1]["zoom_shown"] == "exact" and back["grid"]["zoom_kept"] == 1, back["grid"]["panels"][1]
    pa = again["grid"]["panels"][1]
    assert pa["zoom_shown"] == "exact" and pa["index"] == 13 and again["grid"]["zoom_kept"] == 2, (pa, again["grid"])
    return f"{g['zoom_text']}"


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
    return f"{s['n0']} x {s['n1']} exact cells of slice 12; {z['zoom']['state'][:50]}…"


check("the estimate and question before a long exact zoom (nothing cached, then loaded or skipped by occupancy, then "
      "another padding's twins counted once and loaded), as "
      "explore_zoom.py", t_estimate)
check("the Qt tab: an exact zoom of a dragged square (the same cells as lamina explore zoom), the map's colours kept "
      "(32) or stretched, from memory, Zoom out, the zoom left when the slice changes", t_qt_exact)
check("the Qt tab: an exact zoom keeps its tessellation in the Point values panel's folder", t_qt_exact_panel_folder)
check("the Qt tab: Magnify, Back through the view and the zoom level, a 3-cell slab's zoom (33)", t_qt_magnify_back_slab)
check("the Qt tab: the figure grid's nested zoom evaluated by exact runs (the cells of lamina explore zoom), none "
      "started by a slice step, from the store, Evaluate", t_qt_grid_exact)
check("the Qt tab: a zoom's flow lines seeded over the zoomed region", t_qt_flow_zoom)
check("the Qt tab: a rectangle dragged on a hi-res slice is zoomed with exact cell averages, at least the slice's own "
      "side per side, on the grid slice holding it", t_qt_hires_zoom)
check("the Qt tab: a zoom window carried to another output: magnified from its grid when not evaluated, from memory "
      "back on the first, dropped with the slice", t_qt_carry)
check("the Qt tab: an exact zoom beside a DTFE run: the question answered in a test, not a dialog", t_qt_beside_dtfe)
raise SystemExit(summary())
