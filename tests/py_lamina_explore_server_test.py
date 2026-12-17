#!/usr/bin/env python3
"""The Explore tab's tessellation server in C++ ('lamina explore server', src/analysis/explore_server.* and
query_client.*) against tests/reference/gui/explore_server.py, dtfelib.Estimator and explore_zoom.py's point zoom, with the
REAL ./PS-DTFE and ./DTFE on a tiny multi-stream snapshot (tests/generate_ps_test_data.py --crossed-waves, 24^3
particles, a 40 Mpc box):
  * the server's command for a phase-space and a standard output (ServerMixin.server_kwargs through the Estimator);
  * the fields at points: every array the Estimator returns, bit for bit, velocities scaled by the snapshot's a; the
    click readout (ServerMixin._answered: the title and the streams table);
  * the Source line (tessellation_text) and the build's progress line (_poll_build); why a load failed
    (failure_reason) for an '~~~ ERROR ~~~' text, a kill, a log's last line;
  * the Qt tab (lamina-app --explore-steps): Point values on a drag load the small snapshot's tessellation by
    themselves and show the same plane as 'lamina explore server'; a click lists the streams at the point; Unload;
  * the point zoom: one point per pixel = Python's plane of points (Estimator.grid, _zoom_plane); Luuk's choice 34,
    2 x 2 points per pixel = the mean of a twice-as-fine evaluation (the fold flag: any of the four); a slab of 3
    cells = the three one-cell zooms averaged (choice 33).
Usage:  python3 tests/py_lamina_explore_server_test.py   (needs make DTFE PS-DTFE lamina; exit 0 = pass)"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_server_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
SIM, SNAP, N = "SERVE-1-Dark", "099", 24
ROOT = TMP / "root"
CACHE = TMP / "cache"
os.environ["LAMINA_BIN_DIR"] = str(REPO)          # the Estimator's binaries: this tree's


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
    for prefix in ("ps_output", "output"):
        (1.0 + 0.1 * rng.normal(size=(N, N, N))).astype(np.float32).tofile(str(d / f"{prefix}.a_den"))
        np.zeros((N, N, N, 3), np.float32).tofile(str(d / f"{prefix}.a_vel"))
    np.ones((N, N, N), np.float32).tofile(str(d / "ps_output.a_streams"))
    return d


def server(*reqs):
    need()
    p = subprocess.run([str(LAMINA), "explore", "server", "--root", str(ROOT)], input=json.dumps(list(reqs)),
                       capture_output=True, text=True, timeout=900,
                       env={**os.environ, "HOME": str(TMP / "home"), "LAMINA_GPU": "0"})
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def outputs():
    import grids as G
    return {o.prefix: o for _t, o in G.find_outputs(ROOT)}


def req(prefix, op, **kw):
    r = {"op": op, "output": str(build() / prefix), "repo": str(REPO), "cache_dir": str(CACHE)}
    r.update(kw)
    return r


class Fake:
    """Just enough of the Explore pane for ServerMixin's and ZoomMixin's methods."""
    class Text:
        def __init__(self):
            self.t = ""

        def setText(self, t):
            self.t = t

        def text(self):
            return self.t

    class Table:
        def __init__(self):
            self.rows = {}

        def setRowCount(self, n):
            self.rows = {} if n == 0 else self.rows

        def insertRow(self, k):
            self.rows[k] = [""] * 6

        def setItem(self, k, c, item):
            self.rows[k][c] = item.text()


def mixin():
    import explore  # noqa: F401
    import explore_server as XS

    class F(XS.ServerMixin):
        pass
    f = F()
    f.view = type("V", (), {})()
    f.view.answer_title, f.view.streams = Fake.Text(), Fake.Table()
    f.server_state = Fake.Text()
    f._tess_memo = {}
    return f


def py_kwargs(o, ps):
    """ServerMixin.server_kwargs for output 'o' (the pane's choices: none by hand, the cache folder given)."""
    import grids as G
    kw = G.server_settings(o)
    kw.update(per_stream=ps, lagrangian_positions=ps, caustics=ps, velocity_gradient=True,
              tessellation_cache=str(CACHE), verbose=1, progress=True, run_mode="balanced", flat_mesh=ps,
              env={"LAMINA_GPU": "auto"})
    return kw


def py_command(kw):
    """The command the Estimator would start (Popen stopped before it runs)."""
    import dtfelib.estimator as E

    class Got(Exception):
        pass
    seen = {}

    def popen(cmd, **_k):
        seen["cmd"] = cmd
        raise Got()
    old, E.subprocess.Popen = E.subprocess.Popen, popen
    try:
        E.Estimator(**kw)
    except Got:
        pass
    finally:
        E.subprocess.Popen = old
    return seen["cmd"]


def work_free(cmd):
    return [("WORK/serve" if v.endswith("/serve") and "dtfe-serve-" in v or v == "WORK/serve" else v) for v in cmd]


def t_command():
    """The server's command for a phase-space and a standard output: the Python Estimator's."""
    build()
    outs = outputs()
    me = server(req("ps_output", "plan"), req("output", "plan"))
    for (prefix, ps), m in zip((("ps_output", True), ("output", False)), me):
        assert m["ok"], m
        py = py_command(py_kwargs(outs[prefix], ps))
        assert work_free(py) == work_free(m["cmd"]), (py, m["cmd"])
    return f"{len(me[0]['cmd'])} + {len(me[1]['cmd'])} arguments"


def t_points():
    """Every field at points, bit for bit, and the click readout."""
    build()
    from dtfelib import Estimator
    outs = outputs()
    rng = np.random.default_rng(11)
    o = outs["ps_output"]
    lo = np.asarray(o.lo, float)
    pts = lo + rng.uniform(0, 40.0, size=(40, 3))
    me = server(req("ps_output", "points", points=pts.tolist()), req("output", "points", points=pts[:6].tolist()))
    said = []
    for (prefix, ps, p), m in zip((("ps_output", True, pts), ("output", False, pts[:6])), me):
        assert "error" not in m, m.get("error")
        kw = py_kwargs(outs[prefix], ps)
        kw.pop("env")
        est = Estimator(**kw)
        try:
            f = est(p)
            assert m["scale_factor"] == est.scale_factor, (m["scale_factor"], est.scale_factor)
        finally:
            est.close()
        n = len(p)
        np.testing.assert_array_equal(np.array(m["density"]), f.density)
        np.testing.assert_array_equal(np.array(m["velocity"]).reshape(n, 3), f.velocity)
        np.testing.assert_array_equal(np.array(m["dispersion"]).reshape(n, 6), f.dispersion)
        np.testing.assert_array_equal(np.array(m["streams"]), f.streams)
        np.testing.assert_array_equal(np.array(m["velocity_gradient"]).reshape(n, 3, 3), f.velocity_gradient)
        if ps:
            np.testing.assert_array_equal(np.array(m["caustic"]), f.caustic)
            np.testing.assert_array_equal(np.array(m["offsets"]), f.offsets)
            np.testing.assert_array_equal(np.array(m["stream_density"]), f.stream_density)
            np.testing.assert_array_equal(np.array(m["stream_velocity"]).reshape(-1, 3), f.stream_velocity)
            np.testing.assert_array_equal(np.array(m["stream_lagrangian"]).reshape(-1, 3), f.stream_lagrangian)
            multi = int((f.streams > 1).sum())
            assert multi > 0, "no multi-stream point: the test snapshot changed"
        else:
            assert "caustic" not in m and "offsets" not in m
        # the click readout of the first points
        mx = mixin()
        massed = 0
        for c in m["clicks"]:
            i = int(c["index"])
            import dtfelib.estimator as E
            one = E.PointFields(f.density[i:i + 1], f.velocity[i:i + 1], f.dispersion[i:i + 1], f.streams[i:i + 1],
                                shape=(1,))
            if f.caustic is not None:
                one.caustic = f.caustic[i:i + 1]
            if f.offsets is not None:
                a, b = int(f.offsets[i]), int(f.offsets[i + 1])
                one.offsets = np.array([0, b - a], np.uint64)
                one.stream_density = f.stream_density[a:b]
                one.stream_velocity = f.stream_velocity[a:b]
                one.stream_lagrangian = f.stream_lagrangian[a:b]
            mass = f.offsets is not None and int(f.streams[i]) > 1
            if mass:      # choice 45: the click's |v̄| is the streams' mass-weighted mean
                one.velocity = mass_mean(f.stream_density[a:b], f.stream_velocity[a:b])[None, :]
            mx.view.streams = Fake.Table()
            mx._answered(p[i:i + 1], one)
            want = mx.view.answer_title.text()
            if mass:
                want = want.replace(" km/s · σ", " km/s (mass-weighted) · σ", 1)
                massed += want != mx.view.answer_title.text()
            assert c["title"] == want, (c["title"], want)
            rows = [mx.view.streams.rows[k] for k in sorted(mx.view.streams.rows)]
            assert c["rows"] == rows, (c["rows"], rows)
        if ps:
            assert massed > 0, "no multi-stream click: the test snapshot changed"
        said.append(f"{prefix}: {n} points" + (f", {multi} multi-stream, {massed} mass-weighted clicks" if ps else ""))
    assert me[0]["loaded"].endswith("vertices"), me[0]["loaded"]
    return "; ".join(said)


def mass_mean(rho, v):
    """sum rho_s v_s / sum rho_s, summed in stream order as the port does"""
    w, m = 0.0, np.zeros(v.shape[1])
    for r, vv in zip(rho, v):
        w += float(r)
        m += float(r) * vv
    return m / w


def mass_velocity(f):
    """every point's mass-weighted velocity (choice 45) from the per-stream rows"""
    v = np.array(f.velocity, float).reshape(-1, 3).copy()
    for i in range(v.shape[0]):
        a, b = int(f.offsets[i]), int(f.offsets[i + 1])
        if b > a and f.stream_density[a:b].sum() > 0:
            v[i] = mass_mean(f.stream_density[a:b], f.stream_velocity[a:b])
    return v.reshape(np.shape(f.velocity))


def t_texts():
    """The Source line, the build's progress line and why a load failed."""
    build()
    mx = mixin()
    outs = outputs()
    me = server(req("ps_output", "plan"), req("output", "plan"),
                req("ps_output", "plan", snapshot=str(TMP / "gone.hdf5")))
    for (prefix, ps), m in zip((("ps_output", True), ("output", False)), me):
        mx.current = outs[prefix]
        assert m["text"] == mx.tessellation_text(py_kwargs(outs[prefix], ps)), (m["text"], prefix)
    assert not me[2]["ok"]
    import explore as X
    assert me[2]["text"] == X.NO_SNAPSHOT_TEXT, me[2]["text"]
    # _poll_build
    import time
    lines = []
    for log, ready in (("", False), ("x\n[partitions 3/8] y\n[partitions 5/8]\n", True), ("AUTO-TUNE (serve) ...", False)):
        f = TMP / "build.log"
        f.write_text(log)
        mx._server_starting, mx._server_log, mx._build_start, mx._build_ready = True, f, time.time() - 12.4, ready
        mx._build_timer = type("T", (), {"stop": lambda self: None})()
        mx._server_output = mx.current
        mx._same = lambda a, b: True
        mx._poll_build()
        el = time.time() - mx._build_start
        m = server({"op": "progress", "log": log, "elapsed": el, "ready": ready})[0]
        assert m["line"] == mx.server_state.text(), (m["line"], mx.server_state.text())
        lines.append(m["line"])
    # failure_reason
    import explore_server as XS
    texts = ["",
             "DTFE server failed while building the tessellation (exit code 1).\n  command: x\n  last log lines:\n"
             "    [info] reading\n    \x1b[31m~~~ ERROR ~~~\x1b[0m\n    The file\n  is   missing  \n"
             "    The program ended unsuccessfully!\n",
             "DTFE server failed while building the tessellation (exit code -9).\n  command: x",
             "DTFE server failed while building the tessellation (exit code -11).\n  command: x",
             "DTFE server closed its output unexpectedly (exit code 2).\n  command: x\n  last log lines:\n"
             "    [step] one\n    out of disk space somewhere\n    [step] two",
             "DTFE server closed its output unexpectedly (exit code 2).\n  command: x",
             "~~~ ERROR ~~~ " + "word " * 120]
    me = server(*[{"op": "failure", "text": t} for t in texts])
    for t, m in zip(texts, me):
        want = XS.failure_reason(t)
        if sys.platform == "win32":     # (Windows' Python has no signal.SIGKILL to name: the reason it gives elsewhere)
            want = want.replace("killed (signal 9)", "killed (SIGKILL): most likely the machine ran out of memory")
        assert m["reason"] == want, (m["reason"], want)
    return f"2 Source lines, {len(lines)} progress lines, {len(texts)} failure reasons"


def zoom_req(prefix, **kw):
    r = req(prefix, "zoom", axis=2, index=12, rest=[0, 1], a0=[8.0, 24.0], a1=[8.0, 24.0], res=16, sub=1,
            fields=[["density", ""], ["velocity", "x"], ["divergence", ""], ["caustic", ""], ["dispersion", ""],
                    ["streams", ""]])
    r.update(kw)
    return r


def plane(m, k):
    p = m["planes"][k]
    return np.array([np.nan if v is None else v for v in p["plane"]], float).reshape(p["n0"], p["n1"])


def t_point_zoom():
    """One point per pixel = Python's point zoom; 2 x 2 per pixel = the mean of a twice-as-fine one; a slab of 3."""
    build()
    from dtfelib import Estimator
    import explore  # noqa: F401
    import explore_zoom as XZ
    o = outputs()["ps_output"]
    lo = [float(v) for v in o.lo]
    a = [lo[0] + 8.0, lo[0] + 24.0]
    b = [lo[1] + 8.0, lo[1] + 24.0]
    extra = dict(fields=[["density", ""], ["velocity", "x"], ["divergence", ""], ["caustic", ""], ["dispersion", ""],
                         ["streams", ""], ["velocity", "x"], ["velocity", "y"], ["velocity", "z"]])
    me = server(zoom_req("ps_output", a0=a, a1=b), zoom_req("ps_output", a0=a, a1=b, res=32, **extra),
                zoom_req("ps_output", a0=a, a1=b, sub=2, **extra), zoom_req("ps_output", a0=a, a1=b, thickness=3),
                *[zoom_req("ps_output", a0=a, a1=b, index=i) for i in (11, 13)],
                zoom_req("ps_output", a0=a, a1=[lo[1] + 8.0, lo[1] + 16.0], res=16, sub=2))
    for m in me:
        assert "error" not in m, m.get("error")
    one, fine, sub2, slab, s11, s13, rect = me
    # Python: _point_zoom's coordinates, Estimator.grid, _zoom_plane
    res, index = 16, 12
    coords = [None, None, None]
    coords[2] = np.array([o.lo[2] + (index + 0.5) * o.length[2] / o.n])
    coords[0] = a[0] + (np.arange(res) + 0.5) / res * (a[1] - a[0])
    coords[1] = b[0] + (np.arange(res) + 0.5) / res * (b[1] - b[0])
    kw = py_kwargs(o, True)
    kw.pop("env")
    est = Estimator(**kw)
    try:
        f = est.grid(*coords)
    finally:
        est.close()
    plain = np.array(f.velocity, float)
    f.velocity = mass_velocity(f)       # choice 45
    moved = int((np.abs(f.velocity - plain) > 1e-9 * np.abs(plain).max()).any(axis=-1).sum())
    assert moved > 0, "no pixel's mass-weighted velocity differs: the test snapshot changed"
    zm = type("Z", (XZ.ZoomMixin,), {})()
    z = {"axis": 2, "output": o}
    names = [("density", ""), ("velocity", "x"), ("divergence", ""), ("caustic", ""), ("dispersion", ""),
             ("streams", "")]
    for k, (nm, comp) in enumerate(names):
        py = zm._zoom_plane(nm, comp, f=f, z=z)
        mine = plane(one, k)
        if nm in ("divergence", "velocity"):
            assert np.allclose(mine, py, rtol=1e-12, atol=1e-12 * np.abs(py).max()), nm
        else:
            np.testing.assert_array_equal(mine, py, err_msg=nm)
    folds = int(plane(one, 3).sum())
    # 2 x 2 per pixel: the block mean of the 32 x 32 evaluation (points coincide)
    assert sub2["sub"] == 2 and sub2["n0"] == 16, sub2
    block = lambda x: x.reshape(16, 2, 16, 2).mean(axis=(1, 3))
    for k, (nm, comp) in enumerate(names):
        mine, ref = plane(sub2, k), plane(fine, k)
        if nm == "caustic":
            np.testing.assert_array_equal(mine, ref.reshape(16, 2, 16, 2).max(axis=(1, 3)), err_msg=nm)
        elif nm in ("density", "streams", "divergence"):
            assert np.allclose(mine, block(ref), rtol=1e-12, atol=1e-12 * np.abs(ref).max()), nm
    # choice 45: a pixel's velocity = sum rho V / sum rho of its points, its sigma^2 = sum rho (sigma_i^2 + |V_i - V|^2) / sum rho
    rho = plane(fine, 0)
    W = block(rho) * 4
    vs = [plane(m, 6 + c) for m in (fine,) for c in range(3)]
    mean = [block(rho * v) * 4 / W for v in vs]
    assert np.allclose(plane(sub2, 1), mean[0], rtol=1e-10, atol=1e-10 * np.abs(mean[0]).max()), "mass velocity"
    up = lambda x: np.repeat(np.repeat(x, 2, 0), 2, 1)
    s2 = plane(fine, 4) + sum((v - up(m)) ** 2 for v, m in zip(vs, mean))      # 'dispersion' is the trace, (km/s)²
    want = block(rho * s2) * 4 / W
    assert np.allclose(plane(sub2, 4), want, rtol=1e-9, atol=1e-9 * want.max()), "dispersion about the mass mean"
    spread = float(np.nanmax(np.sqrt(plane(sub2, 4)) - np.sqrt(block(plane(fine, 4)))))
    assert spread > 0, "the pixels' velocity spread adds nothing: the test snapshot changed"
    # a slab of 3: the density the mean of the three one-cell zooms, the fold flag the middle one's
    assert slab["k"] == 3 and slab["i0"] == 11, slab
    den = (plane(s11, 0) + plane(one, 0) + plane(s13, 0)) / 3
    assert np.allclose(plane(slab, 0), den, rtol=1e-12), "slab density"
    np.testing.assert_array_equal(plane(slab, 3), plane(one, 3))
    # a 2:1 region: square pixels (31), 16 x 8
    assert (rect["n0"], rect["n1"]) == (16, 8), (rect["n0"], rect["n1"])
    assert sum(p[0] for p in one["progress"][-1:]) == 256, one["progress"]
    return (f"16² plane = Python's ({folds} fold pixels, {moved} with a mass-weighted velocity), 2×2 = 32² block "
            f"(mass mean, dispersion +{spread:.1f} km/s at most), slab 3, 16×8 rectangle")



def app(*st, env=None):
    """lamina-app --explore-steps (offscreen) on the test root, the dumps only; Explore is tab 5."""
    need()
    if not APP.is_file():
        raise Skip(f"{APP} is not built")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(build() / "ps_output")}, *st]}))
    p = subprocess.run([str(APP), "--root", str(ROOT), "--explore-steps", str(f)], capture_output=True, text=True,
                       timeout=900, env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen",
                                         "HOME": str(TMP / "home"), "LAMINA_GPU": "0", **(env or {})})
    assert p.returncode == 0, p.stderr[-2000:]
    return [e for e in json.loads(p.stdout) if "outputs" in e]


def t_qt():
    """Point values in the tab: loaded by the drag, the plane of 'lamina explore server', a click's streams, Unload."""
    build()
    drag = [6.0, 5.0, 14.0, 13.0]                 # an 8 x 8 cell square of the 24^3 map
    sl = {"field": "density", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 64}
    first, z, c, gone = app({"set": sl, "dump": True}, {"drag": drag, "dump": True}, {"click": [10, 9], "dump": True},
                            {"press": "server_button", "dump": True})
    assert first["server"]["phase"] == "stopped" and first["server"]["button"] == "Build tessellation", first["server"]
    assert "made in memory when needed" in first["server"]["state"], first["server"]["state"]
    s, m = z["zoom"]["shown"], z["map"]
    assert z["drawn"] and m["zoomed"] and not s["exact"] and s["sub"] == 2 and (s["n0"], s["n1"]) == (64, 64), s
    assert z["server"]["phase"] == "running" and z["server"]["button"] == "Unload", z["server"]
    assert z["server"]["state"].startswith("Tessellation: loaded ("), z["server"]["state"]
    assert "2 × 2 points each" in z["zoom"]["state"] and "zoom 64 × 64" in z["title"], (z["zoom"]["state"], z["title"])
    me = server(zoom_req("ps_output", a0=s["a0"], a1=s["a1"], res=64, sub=2, fields=[["density", ""]]))[0]
    mine = np.array([np.nan if v is None else v for v in m["plane"]], float).reshape(m["w"], m["h"])
    np.testing.assert_array_equal(mine, plane(me, 0))
    # the click: image pixel (10, 9) of the 64^2 zoom = plane row 10, column 63 - 9
    o = outputs()["ps_output"]
    cell = (s["a0"][1] - s["a0"][0]) / 64
    pt = [s["a0"][0] + 10.5 * cell, s["a1"][0] + 54.5 * cell, float(o.lo[2]) + 12.5 * float(o.length[2]) / o.n]
    ref = server(req("ps_output", "points", points=[pt]))[0]["clicks"][0]
    assert c["server"]["answer"] == ref["title"], (c["server"]["answer"], ref["title"])
    assert c["server"]["streams"] == ref["rows"] and c["server"]["streams_visible"], c["server"]["streams"]
    assert gone["server"]["phase"] == "stopped" and gone["server"]["button"] == "Load" or \
        gone["server"]["button"] == "Build tessellation", gone["server"]
    return f"{z['zoom']['state'][:70]}…; click: {len(ref['rows'])} stream(s)"


def t_qt_cancel():
    """Cancel while the tessellation builds: the build stops, and the tab says cancelled, not failed (it used to
    blame the SIGKILL on memory)."""
    build()
    sl = {"field": "density", "axis": 2, "index": 12}
    first, gone = app({"set": sl, "dump": True}, {"press": "server_button"}, {"press": "server_button"},
                      {"sleep": 500, "dump": True},
                      env={"LAMINA_TEST_START_DELAY_MS": "20000"})
    assert first["server"]["phase"] == "stopped" and first["server"]["button"] in ("Build tessellation", "Load"), \
        first["server"]
    st = gone["server"]
    assert st["phase"] == "stopped" and st["button"] in ("Build tessellation", "Load"), st
    assert st["state"] in ("Tessellation: building cancelled", "Tessellation: loading cancelled"), st["state"]
    assert "fail" not in st["state"] and "memory" not in st["state"], st["state"]
    return st["state"]


def t_qt_grid_point():
    """The figure grid's nested zoom with point values: the squares load the tessellation as a drag does, the second
    panel of 1 x 2 the middle third at one point per pixel on the panel's plane: the plane of lamina explore server."""
    build()
    bundle = TMP / "gbundle"
    import shutil
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    d = app({"set": {"field": "density", "axis": 2, "index": 12}}, {"set": {"grid_layout": "1x2"}},
            {"set": {"grid_zoom": True}}, {"set": {"grid_zoom_res": 64}}, {"set": {"grid_zoom_kind": "point"}},
            {"dump": True}, {"save_bundle": {"dir": str(bundle)}})
    g = d[-1]["grid"]
    p1 = g["panels"][1]
    assert p1["zoom_shown"] == "point" and (p1["n0"], p1["n1"]) == (64, 64), (p1, g["zoom_text"])
    assert d[-1]["server"]["phase"] == "running" and "square 2: point values in" in g["zoom_text"], g["zoom_text"]
    o = outputs()["ps_output"]
    lo, ln = [float(v) for v in o.lo], [float(v) for v in o.length]
    u0, u1, v0, v1 = p1["region"]
    me = server(zoom_req("ps_output", a0=[lo[0] + u0 * ln[0], lo[0] + u1 * ln[0]],
                         a1=[lo[1] + v0 * ln[1], lo[1] + v1 * ln[1]], res=64, sub=1, fields=[["density", ""]]))[0]
    fig = json.loads((bundle / "figure.json").read_text())
    saved = np.load(bundle / fig["panels"][1]["values"])
    np.testing.assert_array_equal(saved.T, plane(me, 0))
    return g["zoom_text"]


def t_keep_tessellation():
    """lamina run's KEEP_TESSELLATION step ('lamina explore keep-tessellation', Luuk's choice 16 Dec): the run's
    tessellation built where the app's server looks for it (the default cache folder, beside the snapshot), so the
    Source line then reads 'ready'; a second call keeps it; the disk guard refuses when too little would stay free."""
    need()
    d = build()
    env = {**os.environ, "HOME": str(TMP / "home"), "LAMINA_GPU": "0", "LAMINA_KEEP_TESS_FREE": "0"}   # (any disk)
    keep = [str(LAMINA), "explore", "keep-tessellation", str(d / "ps_output"), "--root", str(ROOT)]
    cache = d / ".dtfe-tessellation-cache"
    import shutil
    shutil.rmtree(cache, ignore_errors=True)
    p = subprocess.run(keep, capture_output=True, text=True, timeout=900, env={**env, "LAMINA_KEEP_TESS_FREE": "1"})
    assert p.returncode == 0 and "not kept" in p.stdout and "disk free" in p.stdout, p.stdout + p.stderr[-2000:]
    assert not any(cache.glob("*.tess")), "the disk guard built it anyway"
    p = subprocess.run(keep, capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0 and "Tessellation kept:" in p.stdout, p.stdout + p.stderr[-2000:]
    assert any(cache.glob("*.tess")), f"nothing in {cache}: {p.stdout}"
    plan = server(req("ps_output", "plan", cache_dir=""))[0]
    assert plan["cache_dir"] == str(cache), plan
    assert plan["text"].startswith("Tessellation: ready"), plan["text"]
    p = subprocess.run(keep, capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0 and "kept already" in p.stdout, p.stdout
    shutil.rmtree(cache, ignore_errors=True)


check("the server's command is the Python Estimator's", t_command)
check("the fields at points bit for bit, the click readout as ServerMixin._answered", t_points)
check("the Source line, a build's progress, why a load failed", t_texts)
check("point zoom: Python's plane, 2×2 per pixel (34), slab (33), square pixels (31)", t_point_zoom)
check("the Qt tab: Point values load the tessellation, the same plane, a click's streams, Unload", t_qt)
check("the Qt tab: Cancel while the tessellation builds says cancelled, not failed", t_qt_cancel)
check("the Qt tab: the figure grid's nested zoom by point values (the tessellation loaded for it)", t_qt_grid_point)
check("a run keeps its tessellation where the app's server looks (disk guard, kept already)", t_keep_tessellation)
raise SystemExit(summary())
