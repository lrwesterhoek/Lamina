#!/usr/bin/env python3
"""The Explore tab's tessellation server in C++ ('lamina explore server', src/analysis/explore_server.* and
query_client.*) against tests/reference/gui/explore_server.py, dtfelib.Estimator and explore_zoom.py's point zoom, with the
REAL ./PS-DTFE and ./DTFE on a tiny multi-stream snapshot (tests/generate_ps_test_data.py --crossed-waves, 24^3
particles, a 40 Mpc box):
  * the server's command for a phase-space and a standard output (ServerMixin.server_kwargs through the Estimator);
  * the fields at points: every array the Estimator returns, bit for bit, velocities scaled by the snapshot's a; the
    click readout (ServerMixin._answered: the title and the streams table);
  * the tessellation's line (tessellation_text) and the build's progress line (_poll_build); why a load failed
    (failure_reason) for an '~~~ ERROR ~~~' text, a kill, a log's last line;
  * the Qt tab (lamina-app --explore-steps): Point values on a drag load the small snapshot's tessellation by
    themselves and show the same plane as 'lamina explore server'; a click lists the streams at the point; Unload;
  * the point zoom: one point per pixel = Python's plane of points (Estimator.grid, _zoom_plane); Luuk's choice 34,
    2 x 2 points per pixel = the mean of a twice-as-fine evaluation (the fold flag: any of the four); a slab of 3
    cells = the three one-cell zooms averaged (choice 33).
Usage:  python3 tests/py_lamina_explore_server_test.py   (needs make DTFE PS-DTFE lamina; exit 0 = pass)"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_server_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
SIM, SNAP, N = "SERVE-1-Dark", "099", 24
ROOT = TMP / "root"
CACHE = TMP / "cache"
os.environ["LAMINA_BIN_DIR"] = str(REPO)          # the Estimator's binaries: this tree's
NUMBER = r"[-−]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?"
words = AppGolden("py_lamina_explore_server_test", TMP, mask=[(r"\b[\d.]+ s\b", "<time>")])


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
    return [("WORK/serve" if v.endswith("/serve") and "lamina-serve-" in v or v == "WORK/serve" else v) for v in cmd]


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
            massed += mass
            want = mx.view.answer_title.text()                    # (its numbers: the words are the app's own)
            assert re.findall(NUMBER, c["title"]) == re.findall(NUMBER, want), (c["title"], want)
            # (no 'value' column, the launcher's sixth, which held a dash on every row)
            rows = [mx.view.streams.rows[k][:5] for k in sorted(mx.view.streams.rows)]
            assert c["rows"] == rows, (c["rows"], rows)
        if ps:
            assert massed > 0, "no multi-stream click: the test snapshot changed"
        said.append(f"{prefix}: {n} points" + (f", {multi} multi-stream, {massed} mass-weighted clicks" if ps else ""))
    assert me[0]["loaded"], me[0]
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
    """The tessellation's line, the build's progress line and why a load failed; a click's readout."""
    build()
    none = str(TMP / "no cache yet")
    me = server(req("ps_output", "plan", cache_dir=none), req("output", "plan", cache_dir=none),
                req("ps_output", "plan", cache_dir=none, snapshot=str(TMP / "gone.hdf5")))
    assert [m["ok"] for m in me] == [True, True, False], me
    words.say("the tessellation's line: PS-DTFE, standard DTFE, no snapshot", [m["text"] for m in me])
    logs = (("", False), ("x\n[partitions 3/8] y\n[partitions 5/8]\n", True), ("AUTO-TUNE (serve) ...", False))
    words.say("a build's progress after 12 s", [m["line"] for m in server(*[{"op": "progress", "log": log, "elapsed": 12.4, "ready": ready}
                                                                             for log, ready in logs])])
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
    words.say("why a load failed", [m["reason"] or "(no reason)" for m in server(*[{"op": "failure", "text": t} for t in texts])])
    lo = np.asarray(outputs()["ps_output"].lo, float)
    pts = (lo + np.random.default_rng(11).uniform(0, 40.0, size=(40, 3))).tolist()
    clicks = [c["title"] for m in server(req("ps_output", "points", points=pts), req("output", "points", points=pts[:3])) for c in m["clicks"]]
    words.say("a click", list(dict.fromkeys(re.sub(NUMBER, "#", c) for c in clicks)))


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


def t_point_coarse():
    """A large zoom with a coarse picture first: that one's pixels are the whole zoom's at places spread over it, which is the
    same as without, in requests of whole rows and whole columns; a wide slab in parts of a row too."""
    build()
    kw = dict(res=420, sub=2, a0=[8.0, 24.0], a1=[8.0, 22.0], fields=[["density", ""], ["velocity", "x"], ["caustic", ""], ["dispersion", ""]])
    wide = {**kw, "thickness": 9, "sub": 1, "res": 300}
    plain, both, slab, slab_both = server(zoom_req("ps_output", **kw), zoom_req("ps_output", **kw, coarse=True),
                                          zoom_req("ps_output", **wide), zoom_req("ps_output", **wide, coarse=True))
    for one, two in ((plain, both), (slab, slab_both)):
        assert "error" not in one and "error" not in two and "coarse" not in one, (one.get("error"), two.get("error"))
        assert one["planes"] == two["planes"] and one["progress"][-1] == two["progress"][-1], two["progress"]
        whole, first = plane(two, 0), plane({"planes": two["coarse"]}, 0)
        rows, cols = [[(2 * i + 1) * n // (2 * m) for i in range(m)] for n, m in zip(whole.shape, first.shape)]
        assert 32 <= len(rows) <= 128 and len(two["progress"]) > 2, (first.shape, two["progress"])
        for k in range(4):
            np.testing.assert_array_equal(plane({"planes": two["coarse"]}, k), plane(two, k)[np.ix_(rows, cols)])


def t_point_slab_face():
    """A slab across the face of a periodic box: the one-cell zooms on both sides of the face averaged, points in the box."""
    a = [16.0, 24.0]
    first, last, *one = server(*(zoom_req("ps_output", a0=a, a1=a, res=8, index=i, thickness=k)
                                 for i, k in ((0, 3), (N - 1, 3), (N - 2, 1), (N - 1, 1), (0, 1), (1, 1))))
    for m, i0, depths, parts in ((first, -1, (N - 1, 0, 1), one[1:]), (last, N - 2, (N - 2, N - 1, 0), one[:3])):
        assert "error" not in m and (m["k"], m["i0"]) == (3, i0), (m.get("error"), m["k"], m["i0"], i0)
        assert np.allclose(m["along"], (np.array(depths) + 0.5) * 40.0 / N), m["along"]
        want = np.mean([plane(p, 0) for p in parts], axis=0)
        assert np.allclose(plane(m, 0), want, rtol=1e-12), np.abs(plane(m, 0) / want - 1).max()
        np.testing.assert_array_equal(plane(m, 3), plane(parts[1], 3))       # (the fold flag: the middle cell's)
    return f"slabs of cells {N - 1}, 0, 1 and {N - 2}, {N - 1}, 0"


def app(*st, env=None, every=False):
    """lamina-app --explore-steps (offscreen) on the test root, the dumps only; Explore is tab 5. every: the steps'
    notes too."""
    need()
    if not APP.is_file():
        raise Skip(f"{APP} is not built")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(build() / "ps_output")}, *st]}))
    p = subprocess.run([str(APP), "--root", str(ROOT), "--explore-steps", str(f)], capture_output=True, text=True,
                       timeout=900, env=plain_env(TMP, HOME=TMP / "home", LAMINA_GPU="0", **(env or {})))
    assert p.returncode == 0, p.stderr[-2000:]
    return [e for e in json.loads(p.stdout) if every or "outputs" in e]


def fresh():
    """No tessellation kept yet (the app's cache, beside the snapshot)."""
    shutil.rmtree(build() / ".lamina-tessellation-cache", ignore_errors=True)


def nested(kind):
    """The nested zoom of two panels, its square evaluated so with 64 per side: the steps."""
    return [{"set": {"nested_layout": "1x2", "zoom_res": 64, f"zoom_kind_{kind}": True}}, {"set": {"view": "nested"}}, {"press": "zoom_run", "dump": True}]


def says(**dumps):
    """What the Zoom tab's lines say of the tessellation in these dumps, and the button beside them."""
    return [f"{name.replace('_', ' ')}: {d['server']['state']}  [{d['server']['button']}]" + (f"  answer: {d['server']['answer']}" + (f"  [{d['server']['answer_button']}]" if d["server"]["answer_button"] else "") if d["server"]["answer"] else "")
            for name, d in dumps.items()]


def t_qt():
    """Point values in the tab: loaded by the drag, the plane of 'lamina explore server', a click's streams, Unload."""
    fresh()
    drag = [6.0, 5.0, 14.0, 13.0]                 # an 8 x 8 cell square of the 24^3 map
    sl = {"field": "density", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 64}
    first, z, c, gone = app({"set": sl, "dump": True}, {"drag": drag, "dump": True}, {"click": [10, 9], "dump": True},
                            {"press": "server_button", "dump": True})
    assert first["server"]["phase"] == "stopped", first["server"]
    s, m = z["zoom"]["shown"], z["map"]
    assert z["drawn"] and m["zoomed"] and not s["exact"] and s["sub"] == 2 and (s["n0"], s["n1"]) == (64, 64), s
    assert z["server"]["phase"] == "running", z["server"]
    words.say("a zoom of point values", [f"map title: {z['title']}", f"Zoom tab: {z['zoom']['state']}"])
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
    assert gone["server"]["phase"] == "stopped" and gone["server"]["button"] != z["server"]["button"], gone["server"]
    words.say("the tessellation: before, loaded by a zoom, unloaded", says(before=first, loaded=z, unloaded=gone))
    return f"click: {len(ref['rows'])} stream(s)"


def t_qt_group():
    """The Tessellation group is closed, without a button, while a click or a zoom loads the tessellation by itself, and
    opens where it must be built first; the size and the colours of a zoom stand there only where they do something."""
    build()
    fresh()
    kind = lambda k, **more: {"set": {f"zoom_kind_{k}": True}, "dump": True, **more}
    drag = {"drag": [6.0, 5.0, 14.0, 13.0], "dump": True}
    a, b, c, e, out = app({"set": {"field": "density", "axis": 2, "index": 12, "zoom_res": 64}, "dump": True}, kind("point"), drag, kind("view"),
                          {"press": "step_0", "dump": True})
    assert [x["zoom"]["rows"] for x in (a, b, c, e, out)] == [False, True, True, False, False], [x["zoom"]["rows"] for x in (a, b, c, e, out)]
    assert [(x["server"]["open"], x["server"]["button"]) for x in (a, b, c)] == [(False, ""), (False, ""), (False, "Unload")], \
        [x["server"] for x in (a, b, c)]
    fresh()
    small = {"LAMINA_RAM_GB": "0.01"}                    # (a computer that must split it)
    a, b, c = app({"dump": True}, kind("exact"), kind("point"), env=small)
    assert [(x["server"]["open"], x["server"]["button"]) for x in (a, b, c)] == [(False, "Build"), (False, "Build"), (True, "Build")], \
        [x["server"] for x in (a, b, c)]
    a, b = app({"dump": True}, {"click": [10, 9], "dump": True}, env=small)
    assert (a["server"]["open"], b["server"]["open"]) == (False, True), b["server"]
    n = app(*nested("point"), env=small)[-1]
    words.say("a tessellation to build first", [*says(clicked=b), c["zoom"]["state"], n["grid"]["zoom_text"]])


def t_qt_answer():
    """A click or a drag that needs a tessellation to build: the line under the map has the button, the same question before
    it, and the answer when it is ready, if the output and the slice are still those shown. With the snapshot and the
    initial conditions not found, their own buttons."""
    import h5py
    d = build()
    small = {"LAMINA_RAM_GB": "0.01"}                    # (a computer that must split it)
    at = {"set": {"field": "density", "axis": 2, "index": 12}}
    click, press, look = {"click": [10, 9], "dump": True}, {"press": "answer_button"}, {"sleep": 200, "dump": True}
    build_it = ({"press": "answer_button", "no_wait": True}, {"wait_server": True, "dump": True})
    fresh()
    # (a window wide enough for the answer on one line in any font: its heights are compared)
    asked, no, waits, done, closed, again, other = app(
        {"window": [1800, 900]}, at, click, {"heavy": False}, {**press, "dump": True}, {"heavy": True}, {"press": "answer_button", "no_wait": True},
        {"sleep": 50, "no_wait": True, "dump": True}, {"wait_server": True, "dump": True}, {"press": "streams_close", "dump": True}, click,
        {"press": "streams_show"}, {"set": {"index": 13}, "dump": True}, env=small)
    assert asked["server"]["answer_button"] == no["server"]["answer_button"] == "Build" and "running" not in no["server"]["phase"], no["server"]
    assert "Build the tessellation?" in no["asked_heavy"], no.get("asked_heavy")
    w = waits["server"]
    assert w["phase"] == "starting" and w["answer_button"] == "Cancel" and re.search(": \\S+ Tessellation: (building|loading)", w["answer"]), w
    a = done["server"]
    assert a["phase"] == "running" and a["streams"] and a["streams_visible"] and not a["answer_button"], a
    # the table: closed by its cross it stays closed, its line there; opened again it stays, empty, on another slice
    for x in (closed, again):
        assert x["server"]["answer"] == a["answer"] and x["server"]["streams"] == a["streams"] and not x["server"]["streams_visible"], x["server"]
    o = other["server"]
    assert not o["answer"] and not o["streams"] and o["streams_visible"], o
    high = [x["void_chosen"]["canvas_height"] for x in (asked, done, closed, other)]
    assert high[0] == high[2] > high[1] == high[3], high
    # pressed while the list of outputs is read again (the same output comes as a new object): built and answered
    fresh()
    listed = app(at, click, {"refresh": True, "no_wait": True}, {"press": "answer_button", "no_wait": True}, {"wait_server": True, "dump": True}, env=small)[-1]
    assert listed["server"]["phase"] == "running" and listed["server"]["answer"] == a["answer"], listed["server"]
    # another slice meanwhile: the click is not answered; a region for point values is evaluated
    fresh()
    bad = TMP / "a file"
    bad.write_text("")
    _, nowhere, first, gone = app(at, {"folders": {"tessellation": str(bad / "in it")}}, click, {**press, "dump": True}, {"folders": {}}, click,
                                  {"press": "answer_button", "no_wait": True}, {"set": {"index": 13}, "no_wait": True},
                                  {"wait_server": True, "dump": True}, env=small)
    fresh()
    drag, zoomed = app(at, {"set": {"zoom_kind_point": True, "zoom_res": 64}}, {"drag": [6.0, 5.0, 14.0, 13.0], "dump": True}, *build_it, env=small)
    assert first["server"]["answer_button"] == "Build", first["server"]
    assert gone["server"]["phase"] == "running" and not gone["server"]["answer"] and not gone["server"]["streams"], gone["server"]
    assert drag["server"]["answer_button"] == "Build" and not drag["map"]["zoomed"], drag["server"]
    assert not drag["zoom"]["state"], drag["zoom"]["state"]             # (said once: under the map)
    assert zoomed["map"]["zoomed"] and not zoomed["server"]["answer"], zoomed["server"]
    # a click while the region waits: both are answered
    fresh()
    both = app(at, {"set": {"zoom_kind_point": True, "zoom_res": 64}}, {"drag": [6.0, 5.0, 14.0, 13.0]}, build_it[0], {**click, "no_wait": True},
               build_it[1], env={**small, "LAMINA_TEST_START_DELAY_MS": "500"})[-1]
    assert both["map"]["zoomed"] and both["server"]["answer"] == a["answer"] and both["server"]["streams"], (both["zoom"], both["server"])
    # no snapshot, no initial conditions: chosen from the line, then answered
    lost = TMP / "lost"
    lost.mkdir()
    for f in ("a_den", "a_vel", "a_streams"):
        (lost / f"ps_output.{f}").write_bytes((d / f"ps_output.{f}").read_bytes())
    (lost / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(TMP / "nowhere.hdf5"),
                                                         "mpc_unit": 1000.0, "box_mpc": [0, 40, 0, 40, 0, 40]}))
    snap, ics = TMP / "line.hdf5", TMP / "line_ics.hdf5"
    for f in (snap, ics):
        f.write_bytes((d / f"combined_{SNAP}.hdf5").read_bytes())
        with h5py.File(f, "r+") as h:
            if f is ics:
                h["PartType1/Coordinates"][...] = h["PartType1/InitialCoordinates"][...]
            del h["PartType1/InitialCoordinates"]
    n1, n2, n3 = app({"open": str(lost / "ps_output.a_den")}, at, click, {"snapshot": str(snap)}, look, {"ics": str(ics)},
                     {"wait_server": True, "dump": True})
    assert n3["server"]["streams"] == a["streams"] and n3["server"]["answer"] == a["answer"], n3["server"]
    words.say("the line under the map and its button", says(to_build=asked, a_region=drag, no_folder=nowhere, no_snapshot=n1, no_initial_conditions=n2))


def t_qt_void():
    """A click inside a void's outline: the void, and the streams there when a tessellation is loaded; without one, the
    void alone. A click outside: the streams alone."""
    own, d = build() / f"combined_{SNAP}.hdf5", TMP / "with voids"
    d.mkdir()
    k2 = sum(q ** 2 for q in np.meshgrid(*[np.fft.fftfreq(N, 1 / N)] * 3, indexing="ij"))    # (a smooth density: voids of several cells)
    k2[0, 0, 0] = 1
    f = np.fft.ifftn(np.fft.fftn(np.random.default_rng(5).normal(size=(N,) * 3)) * k2 ** -0.6 * np.exp(-k2 / 60)).real
    rho = np.exp(1.3 * f / f.std())
    (rho / rho.mean()).astype(np.float32).tofile(d / "ps_output.a_den")
    (d / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(own), "mpc_unit": 1000.0, "box_mpc": [0, 40] * 3}))
    at = ({"open": str(d / "ps_output.a_den")}, {"set": {"field": "density", "axis": 2, "index": 12}}, {"set": {"voids": True}})
    v = app(*at, {"dump": True})[0]["voids"]["overlay"]
    ell = [[*e[:2], e[2] + 0.5, e[3] + 0.5, np.radians(e[4]), e[5]] for e in v["ellipses"]]

    def inside(x, y):
        return [k for cx, cy, rx, ry, a, k in ell if (((x - cx) * np.cos(a) + (y - cy) * np.sin(a)) / rx) ** 2
                + (((y - cy) * np.cos(a) - (x - cx) * np.sin(a)) / ry) ** 2 < 1]
    cells = [(i + 0.5, j + 0.5) for i in range(2, N - 2) for j in range(2, N - 2)]
    hit = next(c for c in cells if any(np.hypot(c[0] - e[0], c[1] - e[1]) < 0.8 and min(e[2], e[3]) > 2 for e in ell))
    free = next(c for c in cells if not inside(*c) and all(np.hypot(c[0] - m[0], c[1] - m[1]) > 3 for m in v["marks"]))
    alone, out, both, table = app(*at, {"click": hit, "dump": True}, {"click": free, "dump": True}, {"click": hit, "dump": True},
                                  {"press": "streams_close", "dump": True})
    assert alone["void_chosen"]["line"] and alone["server"]["phase"] == "stopped" and not alone["server"]["answer"], alone["server"]
    assert not out["void_chosen"]["line"] and out["server"]["streams"], out["void_chosen"]
    for x in (both, table):
        assert x["void_chosen"]["line"] == alone["void_chosen"]["line"] and x["server"]["streams"], (x["void_chosen"], x["server"])
    # Close up while a region for point values waits: the region is evaluated, and the void's step comes after it, once
    fresh()
    near = app(*at, {"set": {"zoom_kind_point": True, "zoom_res": 64}}, {"drag": [6.0, 5.0, 14.0, 13.0], "no_wait": True}, {"click": hit, "no_wait": True},
               {"press": "void_close_up", "no_wait": True}, {"wait_server": True, "dump": True}, {"press": "void_close_up", "dump": True},
               env={"LAMINA_TEST_START_DELAY_MS": "500"})
    for x in near:
        assert [z["values"] for z in x["zoom"]["steps"]] == ["point", None] and x["zoom"]["at"] == 2, x["zoom"]
    return re.sub("<[^>]*>", "", both["void_chosen"]["line"])


def t_qt_window():
    """One window before a tessellation is built, with its time, disk and memory; refused, nothing starts."""
    build()
    fresh()
    d = app({"heavy": False}, {"press": "server_button", "dump": True}, {"heavy": True}, {"press": "server_button"}, {"sleep": 200, "dump": True},
            env={"LAMINA_RAM_GB": "0.01"})
    no = d[0]
    assert no["server"]["phase"] == "stopped" and no["server"]["button"] == "Build", no["server"]
    assert no["asked_heavy"].count("Build the tessellation?") == 1 and "running" not in no["asked_heavy"], no["asked_heavy"]
    words.say("building the tessellation: the question, refused", [*no["asked_heavy"].splitlines(), *says(refused=no)])


def t_qt_place():
    """The streams under the map belong to the output and the slice asked: another slice, the figure grid, another output
    or Unload clears them."""
    build()
    ask = {"click": [10, 9], "dump": True}
    d = app({"set": {"field": "density", "axis": 2, "index": 12}}, ask, {"set": {"index": 13}, "dump": True}, ask,
            {"set": {"grid_toggle": True}, "dump": True}, {"set": {"grid_toggle": False}, "dump": True}, ask,
            {"select": str(build() / "output")}, {"dump": True}, {"click": [10, 9]}, {"press": "server_button"},
            {"sleep": 300, "dump": True})
    asked = [bool(x["server"]["answer"]) for x in d]
    assert asked == [True, False, True, False, False, True, False, False], asked
    assert [bool(x["server"]["streams"]) for x in d] == asked, [x["server"] for x in d]
    # the table opens with the first answer and stays on another slice; the grid and Unload close it
    table = [x["server"]["streams_visible"] for x in d]
    assert table == [True, True, True, False, False, True, True, False], table
    return d[0]["server"]["answer"]


def t_qt_swap():
    """Another output's tessellation in place of the one loaded: the first one's process ends before the next starts, and
    a load that fails leaves none, not the first one's streams under the other output."""
    if os.name == "nt":
        raise Skip("shell scripts in place of the programs")
    build()
    repo, log, both, fail = TMP / "repo", TMP / "pids", TMP / "both", TMP / "fail"
    repo.mkdir()
    for f in REPO.iterdir():
        if f.name not in ("DTFE", "PS-DTFE"):
            (repo / f.name).symlink_to(f)
    for name in ("DTFE", "PS-DTFE"):
        (repo / name).write_text(f"""#!/bin/sh
case "$*" in *--serve*) ;; *) exec "{REPO}/{name}" "$@";; esac
test {name} = DTFE -a -e "{fail}" && {{ echo "~~~ ERROR ~~~ told to fail" >&2; exit 3; }}
while read pid; do kill -0 $pid 2>/dev/null && echo $pid >> "{both}"; done < "{log}"
echo $$ >> "{log}"
exec "{REPO}/{name}" "$@"
""")
        (repo / name).chmod(0o755)
    st = ({"set": {"field": "density", "axis": 2, "index": 12}}, {"click": [10, 9], "dump": True},
          {"select": str(build() / "output")}, {"click": [10, 9], "dump": True}, {"click": [10, 9], "dump": True})
    log.write_text("")
    one, two, _ = app(*st, env={"LAMINA_REPO": str(repo)})
    assert one["server"]["streams"] and two["server"]["phase"] == "running", (one["server"], two["server"])
    assert len(log.read_text().split()) == 2, (two["server"], log.read_text())
    assert not both.exists(), "two tessellations in memory at once"
    log.write_text("")
    fail.write_text("")
    one, *others = app(*st, env={"LAMINA_REPO": str(repo)})
    assert one["server"]["phase"] == "running" and one["server"]["streams"], one["server"]
    for x in others:
        assert x["server"]["phase"] == "stopped" and x["server"]["answer"] and not x["server"]["streams"], x["server"]
    words.say("a tessellation that did not load", says(at_once=others[0], again=others[1]))


def t_qt_first_look():
    """A large zoom of point values: a coarse look first, marked so, then the same plane as 'lamina explore server'; a click meanwhile
    lists the streams as one without a zoom; another rectangle dragged meanwhile is the one evaluated."""
    build()
    sl = {"set": {"field": "density", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 512}}
    drag, click = {"drag": [6.0, 5.0, 14.0, 13.0]}, {"click": [10, 9], "dump": True}
    d = app(sl, {**drag, "dump": True}, every=True)
    look, z = next(x["look"] for x in d if "look" in x), d[-1]
    assert "coarse preview" in look["title"] and look["coarse"] == 128 and look["readout"].strip() == "", look
    s, m = z["zoom"]["shown"], z["map"]
    assert "coarse" not in z["title"] and (s["n0"], s["n1"]) == (512, 512), (z["title"], s)
    me = server(zoom_req("ps_output", a0=s["a0"], a1=s["a1"], res=512, sub=2, fields=[["density", ""]]))[0]
    np.testing.assert_array_equal(np.array([np.nan if v is None else v for v in m["plane"]], float).reshape(m["w"], m["h"]), plane(me, 0))
    alone = app(sl, click)[-1]["server"]
    both = app(sl, {**drag, "no_wait": True}, click)[-1]
    assert both["server"]["streams"] == alone["streams"] != [] and both["map"]["plane"] == m["plane"], both["server"]
    # (dragged on the whole slice still, or on the first one's coarse look where that is up by then; 1024 points a side: the first is not done yet)
    last = app(sl, {"set": {"zoom_res": 1024}}, {**drag, "no_wait": True}, {"sleep": 300, "no_wait": True}, {"drag": [2.0, 2.0, 14.0, 14.0], "dump": True})[-1]
    steps, at = last["line"]["steps"], last["zoom"]["steps"][0]["at"]
    places = {"points ×2.0": np.array([2, 2, 14, 14]) / 24, "points ×32.0": (np.array([6, 5, 6, 5]) + np.array([2, 2, 14, 14]) / 128 * 8) / 24}
    assert len(steps) == 2 and steps[1] in places and np.allclose(at, places[steps[1]], rtol=0, atol=1e-9), (last["line"], last["zoom"])
    assert not last["zoom"]["state"].startswith("⚠"), last["zoom"]
    # Cancel: neither that one nor the one dragged over it
    none = app(sl, drag, {"set": {"zoom_res": 3000}}, {"drag": [100.0, 100.0, 400.0, 400.0], "no_wait": True}, {"sleep": 1000, "no_wait": True},
               {"drag": [200.0, 100.0, 400.0, 300.0], "no_wait": True}, {"press": "zoom_cancel"}, {"sleep": 3000, "no_wait": True}, {"dump": True})[-1]
    assert none["line"]["steps"] == ["Whole slice", "points ×3.0"] and none["line"]["run"] is None, none["line"]


def t_qt_ahead():
    """A tessellation that lies ready in files is loaded unseen once Point values is chosen on the open Zoom page, and answers the first
    click as one loaded for it; another output, or a run that starts, lets it go. One that is to be made is not made ahead."""
    fresh()
    at = {"set": {"field": "density", "axis": 2, "index": 12}}
    heads, click = ({"subtab": "Zoom"}, {"set": {"zoom_kind_point": True}}, {"sleep": 5000, "dump": True}), {"click": [10, 9], "dump": True}
    env = {"LAMINA_SERVER_PARTITION": "2"}
    not_yet, made = app(at, *heads, click, env=env)
    assert not not_yet["server"]["ahead"] and not_yet["server"]["phase"] == "stopped" and made["server"]["streams"], not_yet["server"]
    plain = app(at, {"subtab": "Zoom"}, {"dump": True}, env=env)[-1]["server"]
    d = app(at, *heads, click, {"press": "server_button", "dump": True}, {"set": {"zoom_kind_view": True}}, {"set": {"zoom_kind_point": True}},
            {"sleep": 5000, "dump": True}, {"memory": "job:grids", "dump": True}, env=env)
    ready, asked, gone, again, run = [x["server"] for x in d]
    assert ready["ahead"] and (ready["phase"], ready["state"], ready["button"]) == ("stopped", plain["state"], plain["button"]), (ready, plain)
    assert asked["phase"] == "running" and not asked["ahead"] and asked["streams"] == made["server"]["streams"], asked
    assert not gone["ahead"] and again["ahead"] and not run["ahead"], (gone, again, run)


def t_qt_killed():
    """The tessellation's program ended from outside (as for lack of memory): the next zoom says what to do, the app goes on."""
    import threading
    import time
    if sys.platform == "win32" or not shutil.which("pgrep"):
        raise Skip("no pgrep here")
    build()
    mark, kills = TMP / "loaded.png", []
    mark.unlink(missing_ok=True)

    def kill():
        for _ in range(1200):
            if mark.exists():
                for pid in subprocess.run(["pgrep", "-f", str(ROOT) + ".*--serve"], capture_output=True, text=True).stdout.split():
                    kills.append(subprocess.run(["kill", "-9", pid]).returncode)
                return
            time.sleep(0.05)
    t = threading.Thread(target=kill)
    t.start()
    drag = [6.0, 5.0, 14.0, 13.0]
    try:
        d = app({"set": {"field": "density", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 64}}, {"drag": drag, "dump": True},
                {"save": {"path": str(mark)}}, {"sleep": 3000}, {"press": "step_0"}, {"drag": [2.0, 2.0, 20.0, 20.0], "dump": True})
    finally:
        t.join()
    assert kills == [0] and d[0]["map"]["zoomed"] and not d[1]["map"]["zoomed"], (kills, d[1]["zoom"])
    words.say("the tessellation's program ended from outside: the next zoom", [d[1]["zoom"]["state"], *says(then=d[1])])


def t_qt_cancel():
    """Cancel while the tessellation builds: the build stops, and the tab says cancelled, not failed (nor that the machine
    ran out of memory, as after another SIGKILL)."""
    fresh()
    sl = {"field": "density", "axis": 2, "index": 12}
    first, gone = app({"set": sl, "dump": True}, {"press": "server_button"}, {"press": "server_button"},
                      {"sleep": 500, "dump": True},
                      env={"LAMINA_TEST_START_DELAY_MS": "20000"})
    assert first["server"]["phase"] == "stopped", first["server"]
    st = gone["server"]
    assert st["phase"] == "stopped" and (first["server"]["button"], st["button"]) == ("", "Build"), st
    words.say("a tessellation cancelled by its button", says(cancelled=gone))
    # the Cancel over the map, while a region waits for that load
    waits, says_so, gone = app({"set": {**sl, "zoom_kind_point": True, "zoom_res": 64}},
                      {"drag": [6.0, 5.0, 14.0, 13.0], "no_wait": True, "dump": True}, {"sleep": 500, "no_wait": True, "dump": True}, {"press": "zoom_cancel"},
                      {"sleep": 500, "dump": True}, env={"LAMINA_TEST_START_DELAY_MS": "20000"})
    assert waits["server"]["phase"] == "starting" and says_so["line"]["run"] and says_so["line"]["steps"] == [], (waits["server"], says_so["line"])
    assert gone["server"]["phase"] == "stopped" and gone["line"]["run"] is None, (gone["server"], gone["line"])
    words.say("... by the zoom that waits for it", [*says(waits=waits, cancelled=gone), f"over the map: {says_so['line']['run']}", f"Zoom tab: {gone['zoom']['state']}"])


def t_qt_last_asked():
    """Only the zoom asked for last: of two dragged while the tessellation loads, and where the load ends under the question
    before an exact zoom, on the map and in the nested zoom (asked about once)."""
    build()
    sl, now = {"field": "density", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 64}, {"no_wait": True}
    slow = {"LAMINA_TEST_START_DELAY_MS": "1500"}
    first, last = ({"drag": d, **now} for d in ([6.0, 5.0, 14.0, 13.0], [2.0, 2.0, 14.0, 14.0]))
    two = app({"set": sl}, first, last, {"wait_server": True}, {"dump": True}, env=slow)[-1]
    assert two["line"]["steps"] == ["Whole slice", "points ×2.0"], two["line"]
    ask = ({"heavy": True, "open": 3000, **now}, {"set": {"zoom_kind_exact": True, "zoom_res": 32}, **now})
    slow["LAMINA_FREE_GB"] = "0.001"
    under = app({"set": sl}, first, *ask, last, {"sleep": 200, **now}, {"wait_server": True}, {"dump": True}, env=slow)[-1]
    assert under["server"]["phase"] == "running" and under["line"]["steps"] == ["Whole slice", "exact ×2.0"], under["line"]
    run = {"press": "zoom_run", **now}
    squares = app({"set": {**sl, "nested_layout": "1x3"}}, {"set": {"view": "nested"}}, run, *ask, run, {"dump": True}, env=slow, every=True)
    asked = "\n".join(x.get("asked_heavy", "") for x in squares)
    assert asked.count("Start the zoom?") == 1 and squares[-1]["grid"]["zoom_kept"] == 2, (asked, squares[-1]["grid"])


def t_qt_chosen():
    """A snapshot and initial conditions chosen by hand: the exact zoom and the nested zoom take them, as the point values
    do; the Initial conditions row and the nested zoom say what is missing."""
    import h5py
    d = build()
    fresh()
    lost = ROOT / "LOST-1-Dark" / f"snapdir_{SNAP}"
    lost.mkdir(parents=True)
    for f in ("a_den", "a_vel", "a_streams"):
        (lost / f"ps_output.{f}").write_bytes((d / f"ps_output.{f}").read_bytes())
    (lost / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(TMP / "nowhere.hdf5"),
                                                         "mpc_unit": 1000.0, "box_mpc": [0, 40, 0, 40, 0, 40]}))
    snap, ics = TMP / "elsewhere.hdf5", TMP / "its_ics.hdf5"
    for f in (snap, ics):
        f.write_bytes((d / f"combined_{SNAP}.hdf5").read_bytes())
        with h5py.File(f, "r+") as h:
            if f is ics:
                h["PartType1/Coordinates"][...] = h["PartType1/InitialCoordinates"][...]
            del h["PartType1/InitialCoordinates"]
    whole = app({"dump": True})[0]
    drag = {"drag": [6.0, 5.0, 14.0, 13.0], "dump": True}
    a, b, c, e, f, g = app({"select": str(lost / "ps_output")}, {"set": {"field": "density", "axis": 2, "index": 12, "zoom_res": 32,
                                                                       "zoom_kind_exact": True}},
                           drag, {"snapshot": str(snap), "dump": True}, {"ics": str(ics), "dump": True}, drag,
                           {"press": "step_0"}, {"set": {"index": 13}}, *nested("exact"), {"set": {"view": "map"}, "dump": True})
    assert c["server"]["ics"] == ics.name, c["server"]
    words.say("the initial conditions' row and the lines under it", [
        f"{name}: {d['server']['ics']} / {d['server']['state']} / {d['zoom']['state']}" for name, d in
        (("in the snapshot", whole), ("no snapshot known", a), ("a snapshot chosen that has none", b), ("both chosen", c))])
    assert "shown" in e["zoom"] and e["zoom"]["shown"]["exact"], e["zoom"]
    assert f["grid"]["panels"][1]["zoom_shown"] == "exact", (f["grid"]["panels"], f["grid"]["zoom_text"])
    n = app({"select": str(lost / "ps_output")}, *nested("point"))[0]
    words.say("the nested zoom by point values without a snapshot", n["grid"]["zoom_text"])
    # the next session has both again: another output of that snapshot too, and until the file goes
    *_, kept = app({"select": str(lost / "ps_output")}, {"snapshot": str(snap)}, {"ics": str(ics)}, {"state": True}, every=True)
    again = app({"restore": kept["state"], "dump": True})[-1]
    assert again["server"]["snapshot"] == str(snap) and again["server"]["ics"] == ics.name, again["server"]
    snap.rename(TMP / "gone.hdf5")
    gone = app({"restore": kept["state"], "dump": True})[-1]
    assert gone["server"]["snapshot"] == "" and gone["server"]["state"] == a["server"]["state"], gone["server"]


def t_qt_rechosen():
    """Another snapshot or other initial conditions chosen while the tessellation of the first is loaded: it is let go with
    its streams, its point zoom and the nested zoom's squares, and clicks and point zooms then read the file chosen."""
    import h5py
    d = build()
    own = d / f"combined_{SNAP}.hdf5"
    fast, ics = TMP / "fast.hdf5", TMP / "moved_ics.hdf5"
    for f in (fast, ics):
        f.write_bytes(own.read_bytes())
    with h5py.File(fast, "r+") as h:
        h["PartType1/Velocities"][...] *= 2
    sl = {"field": "velocity", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 64}
    click, drag, look = {"click": [10, 9], "dump": True}, {"drag": [6.0, 5.0, 14.0, 13.0], "dump": True}, {"sleep": 300, "dump": True}
    c1, z1, gone, z2, out, c2, whole, z3, back = app({"set": sl}, click, drag, {"snapshot": str(fast)}, look, drag, {"press": "step_0", "dump": True},
                                                     click, {"snapshot": str(own), "dump": True}, drag, {"ics": str(ics)}, look)
    speed = [float(re.search(r"([\d.]+) km/s", c["server"]["answer"]).group(1)) for c in (c1, c2)]
    assert np.isclose(speed[1], 2 * speed[0], rtol=1e-3), (c1["server"]["answer"], c2["server"]["answer"])
    for x in (gone, back):
        s = x["server"]
        assert s["phase"] == "stopped" and not s["answer"] and not s["streams"], s
        assert "shown" not in x["zoom"] and not x["map"]["zoomed"], x["zoom"]
    assert [x["line"]["steps"][-1] for x in (out, whole)] == ["points ×3.0", "×3.0"], (out["line"], whole["line"])
    words.say("another file chosen while a tessellation is loaded", says(another_snapshot=gone, other_initial_conditions=back))
    p1, p2, p3 = (np.array([np.nan if v is None else v for v in z["map"]["plane"]], float) for z in (z1, z2, z3))
    np.testing.assert_allclose(p2, 2 * p1, rtol=1e-4)
    np.testing.assert_array_equal(p3, p1)
    a, b, c = app({"set": sl}, *nested("point"), {"snapshot": str(fast)}, {"sleep": 300, "dump": True}, {"press": "zoom_run", "dump": True})
    assert [x["grid"]["panels"][1]["zoom_shown"] for x in (a, b, c)] == ["point", "magnified", "point"], [x["grid"]["panels"] for x in (a, b, c)]
    return f"|v| = {speed[0]:.0f}, then {speed[1]:.0f} km/s"


def t_qt_unload_click():
    """A click right after Unload loads the tessellation again and gets its answer, however long the old one takes to end."""
    if os.name == "nt":
        raise Skip("shell scripts in place of the programs")
    build()
    repo = TMP / "slow repo"
    repo.mkdir()
    for f in REPO.iterdir():
        if f.name != "PS-DTFE":
            (repo / f.name).symlink_to(f)
    (repo / "PS-DTFE").write_text(f'#!/bin/sh\n"{REPO}/PS-DTFE" "$@"\nrc=$?\ncase "$*" in *--serve*) sleep 2;; esac\nexit $rc\n')
    (repo / "PS-DTFE").chmod(0o755)
    click = {"click": [10, 9], "dump": True}
    one, two = app({"set": {"field": "density", "axis": 2, "index": 12}}, click, {"press": "server_button", "no_wait": True}, click,
                   env={"LAMINA_REPO": str(repo)})
    assert one["server"]["answer"] and two["server"]["answer"] == one["server"]["answer"], (one["server"], two["server"])
    assert two["server"]["streams"] == one["server"]["streams"] and two["server"]["phase"] == "running", two["server"]


def t_qt_zoom_steps():
    """Another slice (or thickness) with point values on screen: the same window there, evaluated once the stepping has
    stopped: as dragged there; from memory on the first; Magnify's picture and a zoom left stay as they are."""
    build()
    sl = {"field": "density", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 64}
    drag = {"drag": [4.0, 4.0, 20.0, 20.0], "dump": True}
    first, on, fast, back, slab, left, stays = app(
        {"set": sl}, drag, {"set": {"index": 13}, "dump": True}, *({"set": {"index": k}, "no_wait": True} for k in (14, 15, 16)), {"dump": True},
        {"set": {"index": 12}, "dump": True}, {"set": {"thickness": 3}, "dump": True}, {"press": "step_0", "dump": True},
        {"set": {"index": 13}, "dump": True})
    there = app({"set": {**sl, "index": 13}}, drag)[-1]
    s0, s1, s2 = (x["zoom"]["shown"] for x in (first, on, fast))
    assert (s1["a0"], s1["a1"]) == (s0["a0"], s0["a1"]) == (s2["a0"], s2["a1"]) and not s1["exact"], (s0, s1, s2)
    assert not s1["memo"] and on["map"]["zoomed"] and on["title"] == there["title"], (on["title"], there["title"])
    assert on["map"]["plane"] == there["map"]["plane"] != first["map"]["plane"]
    assert (on["map"]["lo"], on["map"]["hi"]) == (there["map"]["lo"], there["map"]["hi"]), (on["map"]["lo"], there["map"]["lo"])
    assert back["zoom"]["shown"]["memo"] and back["map"]["plane"] == first["map"]["plane"], back["zoom"]
    assert slab["zoom"]["shown"]["thickness"] == 3 and slab["map"]["zoomed"], slab["zoom"]
    for x in (left, stays):
        assert "shown" not in x["zoom"] and x["view"] == [0, 0, 1, 1], (x["zoom"], x["view"])
    # left while its values are on their way
    d = app({"set": {**sl, "zoom_res": 1000}}, {"drag": [4.0, 4.0, 20.0, 20.0]}, {"set": {"index": 13}, "no_wait": True},
            {"sleep": 1000, "no_wait": True}, {"press": "step_0", "no_wait": True}, {"set": {"index": 14}, "no_wait": True},
            {"sleep": 1000}, {"dump": True})[-1]
    assert "shown" not in d["zoom"] and d["view"] == [0, 0, 1, 1] and not d["zoom"]["state"], (d["zoom"], d["view"])


def t_qt_zoom_memory():
    """The zooms kept for their steps and for a second look stay under the memory allowed: the values of the first steps go
    (these are then magnified), the last ones' stay."""
    build()
    drag = {"drag": [8.0, 8.0, 56.0, 56.0]}
    deep = [{"set": {"field": "density", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 64}},
            {"drag": [4.0, 4.0, 20.0, 20.0]}, drag, drag, {**drag, "dump": True}, {"press": "step_3", "dump": True},
            {"press": "step_2", "dump": True}]
    one = 64 * 64 * 22 * 8 / 1e9                   # (a zoom of 64 x 64: at most 22 values a pixel)
    for gb, gone in (("1", 0), (str(2.5 * one), 2)):
        d = app(*deep, env={"LAMINA_ZOOM_KEEP_GB": gb})
        kept = [None] * gone + ["point"] * (4 - gone)
        assert [[s["values"] for s in x["zoom"]["steps"]] for x in d] == [kept] * 3, (gb, [x["zoom"] for x in d])
        assert [x["zoom"]["at"] for x in d] == [4, 3, 2] and ["shown" in x["zoom"] for x in d] == [True, True, not gone], (gb, [x["zoom"] for x in d])
    assert d[2]["line"]["steps"][3].startswith("points ×") and d[2]["line"]["steps"][2].startswith("×") and d[2]["view"] != [0, 0, 1, 1] and not d[2]["map"]["zoomed"], (d[2]["line"], d[2]["view"])


def t_qt_zoom_let_go():
    """A heavy job, or macOS short of memory, takes the zooms kept for a second look and the nested zoom's squares not shown;
    critical, the steps' but the last two too. The map's zooms and the squares have one limit together."""
    build()
    drag = {"drag": [8.0, 8.0, 56.0, 56.0]}
    first = [{"set": {"field": "density", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 64}},
             {"drag": [4.0, 4.0, 20.0, 20.0]}]
    square = [{"set": {"index": 13}}, *nested("point")]

    def freed(*st, env=None):
        need()
        f = TMP / "steps.json"
        f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(build() / "ps_output")}, *first, *st]}))
        p = subprocess.run([str(APP), "--root", str(ROOT), "--explore-steps", str(f)], capture_output=True, text=True, timeout=900,
                           env=plain_env(TMP, HOME=TMP / "home", LAMINA_GPU="0", **(env or {})))
        assert p.returncode == 0, p.stderr[-2000:]
        out = json.loads(p.stdout)
        return [e["freed"] for e in out if "freed" in e], [e for e in out if "outputs" in e]

    # the grids' own caches first (a second 'warn' frees nothing of them), then one zoom kept that is no step any more
    calm = [{"memory": "critical"}, {"memory": "warn"}]
    for kind in ("job:grids", "warn", "critical"):
        f, _ = freed({"press": "step_0"}, *calm[:1], {"set": {"zoom_res": 128}}, {"drag": [4.0, 4.0, 20.0, 20.0]}, {"press": "step_0"},
                     {"memory": kind}, {"memory": kind})
        assert f[1] - f[2] >= 128 * 128 * 8 * 4, (kind, f)
    for st, kept in (((drag, drag, drag, {"memory": "critical", "dump": True}), [None, None, "point", "point"]),
                     ((drag, {"memory": "job:grids", "dump": True}), ["point", "point"])):
        f, d = freed(*st)
        assert [s["values"] for s in d[0]["zoom"]["steps"]] == kept and d[0]["zoom"]["at"] == len(kept) and "shown" in d[0]["zoom"], d[0]["zoom"]
    _, d = freed({"press": "step_0"}, *square, {"memory": "job:grids", "dump": True}, {"set": {"view": "map"}}, {"memory": "job:grids", "dump": True})
    assert [x["grid"]["zoom_kept"] for x in d] == [1, 1, 0], [x["grid"] for x in d]
    one = 64 * 64 * 22 * 8 / 1e9
    _, d = freed({"press": "step_0"}, *square, {"set": {"view": "map"}}, drag, {"drag": [4.0, 4.0, 20.0, 20.0], "dump": True},
                 env={"LAMINA_ZOOM_KEEP_GB": str(1.5 * one)})
    assert [x["grid"]["zoom_kept"] for x in d] == [1, 0], [x["grid"] for x in d]


def t_qt_grid_point():
    """The nested zoom with point values: Evaluate loads the tessellation as a drag on the map does, the second
    panel of 1 x 2 the middle third at one point per pixel on the panel's plane: the plane of lamina explore server."""
    build()
    bundle = TMP / "gbundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    d = app({"set": {"field": "density", "axis": 2, "index": 12}}, *nested("point"), {"save_bundle": {"dir": str(bundle)}})
    g = d[-1]["grid"]
    p1 = g["panels"][1]
    assert p1["zoom_shown"] == "point" and (p1["n0"], p1["n1"]) == (64, 64), (p1, g["zoom_text"])
    assert d[-1]["server"]["phase"] == "running", g["zoom_text"]
    words.say("the nested zoom by point values", [g["zoom_text"], d[-1]["zoom"]["evaluate"]])
    o = outputs()["ps_output"]
    lo, ln = [float(v) for v in o.lo], [float(v) for v in o.length]
    u0, u1, v0, v1 = p1["region"]
    me = server(zoom_req("ps_output", a0=[lo[0] + u0 * ln[0], lo[0] + u1 * ln[0]],
                         a1=[lo[1] + v0 * ln[1], lo[1] + v1 * ln[1]], res=64, sub=1, fields=[["density", ""]]))[0]
    fig = json.loads((bundle / "figure.json").read_text())
    saved = np.load(bundle / fig["panels"][1]["values"])
    np.testing.assert_array_equal(saved.T, plane(me, 0))


def t_qt_other_cells():
    """An output made with curved cells: a point zoom's title and a click's answer name the cells their values come from, and
    a run keeps no tessellation for it; another output's say nothing of them. A zoom of a smoothed map says it is not."""
    d = build()
    made = [shutil.copy(f, d / f.name.replace("ps_output", "curved")) for f in sorted(d.glob("ps_output.a_*"))]
    made.append(d / "curved.gui.json")
    made[-1].write_text(json.dumps({"estimator": "ps", "input_file": str(d / f"combined_{SNAP}.hdf5"), "input_type": 105,
                                    "mpc_unit": 1000.0, "periodic": True, "elements": "quadratic"}))
    steps = [{"set": {"field": "density", "axis": 2, "index": 12, "zoom_kind_point": True, "zoom_res": 64}},
             {"click": [10, 9], "dump": True}, {"drag": [6.0, 5.0, 14.0, 13.0], "dump": True}, {"set": {"smooth": 2.0}, "dump": True}]
    try:
        plain = app(*steps)
        curved = app({"select": str(d / "curved")}, *steps)
        p = subprocess.run([str(LAMINA), "explore", "keep-tessellation", str(d / "curved"), "--root", str(ROOT)], capture_output=True,
                           text=True, timeout=300, env={**os.environ, "HOME": str(TMP / "home"), "LAMINA_KEEP_TESS_FREE": "0"})
    finally:
        for f in made:
            Path(f).unlink()
    assert not any("Delaunay" in x["title"] + x["server"]["answer"] for x in plain), [x["title"] for x in plain]
    assert "Delaunay cells" in curved[0]["server"]["answer"] and "Delaunay cells" in curved[1]["title"], curved[1]["title"]
    assert ["not smoothed" in x["title"] for x in plain] == [False, False, True], [x["title"] for x in plain]
    assert p.returncode == 0 and "not kept" in p.stdout, p.stdout + p.stderr
    words.say("an output made with curved cells: a click's answer, a point zoom's title, the same smoothed, after a run",
              [curved[0]["server"]["answer"], curved[1]["title"], curved[2]["title"], p.stdout.strip()])


def t_qt_smoothed_density():
    """The voids' Show the smoothed density in a zoom, whose values are not smoothed: the zoom is left for the smoothed map,
    magnified on the zoom's window; also where that map was behind the zoom already."""
    build()
    d = app({"set": {"field": "velocity", "component": "norm", "axis": 2, "index": 12, "voids": True, "zoom_kind_point": True, "zoom_res": 64}},
            {"drag": [6.0, 5.0, 14.0, 13.0], "dump": True}, {"press": "void_density", "dump": True}, {"drag": [6.0, 5.0, 14.0, 13.0], "dump": True},
            {"press": "void_density", "dump": True})
    for zoomed, smooth in (d[:2], d[2:]):
        assert zoomed["map"]["zoomed"] and zoomed["voids"]["density_button"] and not zoomed["voids"]["density_why"], zoomed["voids"]
        assert not smooth["map"]["zoomed"] and "shown" not in smooth["zoom"] and not smooth["voids"]["density_button"], smooth["zoom"]
        assert smooth["map"]["field"] == "density" and smooth["map"]["smooth3d"], smooth["map"]["field"]
        assert np.allclose(smooth["view"], [6 / N, 5 / N, 14 / N, 13 / N], atol=1e-6), smooth["view"]


def t_keep_tessellation():
    """lamina run's KEEP_TESSELLATION step ('lamina explore keep-tessellation', Luuk's choice 16 Dec): the run's
    tessellation built where the app's server looks for it (the default cache folder, beside the snapshot), so its
    line there then reads 'Ready'; a second call keeps it; the disk guard refuses when too little would stay free."""
    need()
    d = build()
    env = {**os.environ, "HOME": str(TMP / "home"), "LAMINA_GPU": "0", "LAMINA_KEEP_TESS_FREE": "0"}   # (any disk)
    keep = [str(LAMINA), "explore", "keep-tessellation", str(d / "ps_output"), "--root", str(ROOT)]
    cache = d / ".lamina-tessellation-cache"
    shutil.rmtree(cache, ignore_errors=True)
    p = subprocess.run(keep, capture_output=True, text=True, timeout=900, env={**env, "LAMINA_KEEP_TESS_FREE": "1"})
    assert p.returncode == 0, p.stdout + p.stderr[-2000:]
    refused = p.stdout
    assert not any(cache.glob("*.tess")), "the disk guard built it anyway"
    p = subprocess.run(keep, capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0, p.stdout + p.stderr[-2000:]
    kept = p.stdout
    assert any(cache.glob("*.tess")), f"nothing in {cache}: {p.stdout}"
    plan = server(req("ps_output", "plan", cache_dir=""))[0]
    assert plan["cache_dir"] == str(cache), plan
    made = {p.name: p.stat().st_mtime_ns for p in cache.glob("*.tess")}
    p = subprocess.run(keep, capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0 and made == {p.name: p.stat().st_mtime_ns for p in cache.glob("*.tess")}, p.stdout
    words.say("a run keeps its tessellation: too little disk, kept, kept already, its line in the app",
              [re.sub(NUMBER + " (of|GB)", r"# \1", refused), *kept.splitlines(), *p.stdout.splitlines(), plan["text"]])
    p = subprocess.run([*keep, "--cache", str(TMP / "elsewhere tess")], capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0 and "kept already" in p.stdout and not (TMP / "elsewhere tess").exists(), p.stdout    # (not twice)
    away = cache.rename(TMP / "away tess")
    p = subprocess.run([*keep, "--cache", str(TMP / "elsewhere tess")], capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0 and any((TMP / "elsewhere tess").glob("*.tess")) and not cache.exists(), p.stdout
    away.rename(cache)
    old = cache.rename(d / ".dtfe-tessellation-cache")                  # (an earlier version's folder stays in use)
    p = subprocess.run(keep, capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0 and not cache.exists(), p.stdout
    assert made == {p.name: p.stat().st_mtime_ns for p in old.glob("*.tess")}, p.stdout
    assert server(req("ps_output", "plan", cache_dir=""))[0]["cache_dir"] == str(old)
    cache.mkdir()                                                       # (also with a folder of the later name beside it)
    (cache / "globals_other.txt").write_text("end\n")
    p = subprocess.run(keep, capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0 and "kept already" in p.stdout and not any(cache.glob("tess_*")), p.stdout
    assert server(req("ps_output", "plan", cache_dir=""))[0]["cache_dir"] == str(old)
    scratch = TMP / "tess scratch"                                      # one Explore has made in the scratch folder
    scratch.mkdir()
    old.rename(scratch / cache.name)
    p = subprocess.run(keep, capture_output=True, text=True, timeout=900, env={**env, "SCRATCH_DIR": str(scratch)})
    assert p.returncode == 0 and "kept already" in p.stdout and not any(cache.glob("tess_*")), p.stdout
    for f in (cache, scratch):
        shutil.rmtree(f, ignore_errors=True)
    other = d / "kept"                                                  # (the app's Tessellation folder)
    p = subprocess.run([*keep, "--cache", str(other)], capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0 and any(other.glob("*.tess")) and not cache.exists(), p.stdout + p.stderr[-2000:]
    shutil.rmtree(other)
    # the time that build took is said the next time one is to be built (here for a computer with little memory)
    built = [t for t in map(json.loads, (Path(os.environ["LAMINA_CACHE_DIR"]) / "run-times.jsonl").read_text().splitlines())
             if t["kind"] == "tessellation"]
    assert built[-1]["like"] == "ps" and built[-1]["particles"] == 24 ** 3 and built[-1]["seconds"] > 0, built
    plan = server(req("ps_output", "plan", cache_dir="", ram=1e6))[0]
    words.say("a tessellation built before and gone: its line", re.sub(NUMBER, "#", plan["text"]))


def t_run_keeps_it():
    """'lamina run ps' with KEEP_TESSELLATION: the run writes its partitions' compact copies itself ('--flat-mesh') where the app
    looks, the keep step finds them ('kept already') and the Tessellation line reads ready. The
    run's record is without those options: the same run stays up to date where the disk rule would now refuse them. A run the
    rule refuses, one with TESSELLATION_CACHE, one with SCALAR_DATASET (the app's server loads no file with a particle value)
    and one without KEEP_TESSELLATION leave the options out; TESSELLATION_FOLDER is where they go."""
    need()
    import shutil
    if sys.platform == "win32":
        raise Skip("scripts/run_ps_dtfe.sh needs a bash")
    root = TMP / "runroot"
    shutil.rmtree(root, ignore_errors=True)
    d = root / SIM / f"snapdir_{SNAP}"
    d.mkdir(parents=True)
    subprocess.run([sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out", str(d / f"combined_{SNAP}.hdf5"),
                    "--n", "20", "--box", "40000", "--crossed-waves", "--seed", "3"], check=True, capture_output=True)
    cache = d / ".lamina-tessellation-cache"
    env = {**os.environ, "HOME": str(TMP / "home"), "LAMINA_GPU": "0", "LAMINA_KEEP_TESS_FREE": "0", "LAMINA_DATA_ROOT": str(root),
           "LAMINA_BIN": str(LAMINA), "THREADS": "2", "PYTHON": sys.executable, "VOIDS": "0", "BRICK_GRIDS": "0",
           "MEAN_FIELD_GRIDS": "0", "PARTITION": "2 2 2", "KEEP_TESSELLATION": "1"}

    def drive(**more):
        p = subprocess.run([str(REPO / "scripts" / "run_ps_dtfe.sh"), "-s", SIM, "-g", "16", SNAP], cwd=REPO, env={**env, **more},
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        assert p.returncode == 0, p.stdout[-3000:]
        return p.stdout

    dry = drive(DRY_RUN="1")
    assert "--flat-mesh" in dry and str(cache) in dry and not cache.exists(), dry[-1500:]
    chosen = drive(DRY_RUN="1", TESSELLATION_FOLDER=str(TMP / "chosen"))
    assert "--flat-mesh" in chosen and str(TMP / "chosen") in chosen and str(cache) not in chosen, chosen[-1500:]
    for more in ({"LAMINA_KEEP_TESS_FREE": "1"}, {"KEEP_TESSELLATION": "0"}, {"KEEP_TESSELLATION": ""}, {"TESSELLATION_CACHE": str(TMP / "own")},
                 {"PS_LAGRANGIAN_PADDING": "9"}, {"SCALAR_DATASET": "Potential"}):
        assert "--flat-mesh" not in drive(DRY_RUN="1", **more), more
    text = drive()
    assert "writes it as it goes" in text and "Tessellation kept already:" in text, text[-3000:]
    flats = sorted(cache.glob("tess_*.tess.flat"))
    assert len(flats) == 8 and not list(cache.glob("*.tess")), sorted(p.name for p in cache.iterdir())
    stamps = [p.stat().st_mtime_ns for p in flats]
    p = subprocess.run([str(LAMINA), "explore", "server", "--root", str(root)], capture_output=True, text=True, timeout=900, env=env,
                       input=json.dumps([{"op": "plan", "output": str(d / "ps_output"), "repo": str(REPO), "cache_dir": ""}]))
    assert p.returncode == 0 and json.loads(p.stdout)[0]["text"].startswith("Ready, "), p.stdout + p.stderr[-1000:]
    p = subprocess.run([str(LAMINA), "explore", "zoom", "--root", str(root)], capture_output=True, text=True, timeout=900, env=env,
                       input=json.dumps([{"output": str(d / "ps_output"), "axis": 2, "index": 8, "rest": [0, 1], "a0": [8.0, 24.0], "a1": [8.0, 24.0],
                                          "res": 16, "repo": str(REPO), "cache_dir": "", "fields": [["density", ""]], "run": run} for run in (False, True)]))
    assert p.returncode == 0, p.stderr[-2000:]
    asked, ran = json.loads(p.stdout)                          # an exact zoom loads them too, and makes no other file
    e = asked["estimate"]
    assert asked["partition"] == [2, 2, 2] and e["n_load"] + e["n_skip"] == 8 and e["n_build"] == 0 and e["like"].startswith("reads the compact copies"), e
    assert "error" not in ran and ran["planes"] and not list(cache.glob("*.tess")), ran.get("error")
    for more in ({}, {"LAMINA_KEEP_TESS_FREE": "1"}):           # (the disk rule's other answer is no reason to run again)
        text = drive(**more)
        assert "up to date" in text and "kept already" in text, (more, text[-3000:])
    assert stamps == [p.stat().st_mtime_ns for p in flats]
    flats[3].unlink()                                          # one lost: the keep step makes that one, and no tessellation file
    text = drive()
    assert "up to date" in text and "Tessellation kept:" in text, text[-3000:]
    assert len(list(cache.glob("tess_*.tess.flat"))) == 8 and not list(cache.glob("*.tess")), sorted(p.name for p in cache.iterdir())
    assert stamps[:3] + stamps[4:] == [p.stat().st_mtime_ns for k, p in enumerate(flats) if k != 3]
    # kept in the older folder beside one of the later name, or in the scratch folder: no job makes it again
    old, scratch, own = d / ".dtfe-tessellation-cache", TMP / "run scratch", TMP / "own tess"
    scratch.mkdir()
    snap = str(d / f"combined_{SNAP}.hdf5")
    for place, more in ((old, {}), (scratch / cache.name, {"SCRATCH_DIR": str(scratch)}), (own, {"TESSELLATION_CACHE": str(own)})):
        cache.rename(place)
        cache.mkdir()
        assert "--flat-mesh" not in drive(DRY_RUN="1", FORCE="1", **more), place
        assert "kept already" in drive(**more) and not any(cache.glob("tess_*")), place
        if place is old:
            p = subprocess.run([str(LAMINA), "stack", "--combined", snap, "--grid", "16", "--method", "exact", "--slices-per-run", "2",
                                "--estimate"],
                               capture_output=True, text=True, timeout=900, env=env)
            assert p.returncode == 0 and f"Tessellation folder: {old}: partitions 2 x 2 x 2 found" in p.stdout, p.stdout + p.stderr[-1000:]
        cache.rmdir()
        place.rename(cache)
    shutil.rmtree(root, ignore_errors=True)
    return f"{sum(1 for _ in flats)} meshes from the run"


check("the server's command is the Python Estimator's", t_command)
check("the fields at points bit for bit, the click readout's numbers as ServerMixin._answered", t_points)
words.check("the tessellation's line, a build's progress, why a load failed, a click", t_texts)
words.check("the Qt tab: one window before a tessellation is built", t_qt_window)
check("point zoom: Python's plane, 2×2 per pixel (34), slab (33), square pixels (31)", t_point_zoom)
check("point zoom: a coarse picture first, of the same pixels", t_point_coarse)
check("point zoom: a slab across the face of a periodic box", t_point_slab_face)
words.check("the Qt tab: Point values load the tessellation, the same plane, a click's streams, Unload", t_qt, windows=None)
words.check("the Qt tab: the Tessellation group opens where it must be built first; the zoom's rows", t_qt_group, windows=None)
check("the Qt tab: the streams under the map go with their slice and output", t_qt_place)
words.check("the Qt tab: a click or a region that needs a tessellation: the button under the map, then the answer; the table of streams", t_qt_answer,
            windows=None)
check("the Qt tab: a click in a void: the void and the streams", t_qt_void)
words.check("the Qt tab: one tessellation in memory at a time, none after a failed load", t_qt_swap, windows=None)
check("the Qt tab: a large zoom of point values shows a coarse look first; a click and another rectangle meanwhile", t_qt_first_look)
check("the Qt tab: a tessellation that lies ready is loaded ahead of the first click", t_qt_ahead)
words.check("the Qt tab: a zoom after the tessellation's program was ended from outside says so", t_qt_killed, windows=None)
words.check("the Qt tab: Cancel while the tessellation builds says cancelled, not failed", t_qt_cancel, windows=None)
check("the Qt tab: the zoom asked for last is the one that runs: after a load, under the question before a long one", t_qt_last_asked)
check("the Qt tab: a point zoom's window on another slice: evaluated there once the stepping has stopped", t_qt_zoom_steps)
words.check("the Qt tab: a snapshot and initial conditions chosen by hand, in the exact zoom and the nested zoom too", t_qt_chosen, windows=None)
words.check("the Qt tab: another file chosen while a tessellation is loaded: nothing answers from the first", t_qt_rechosen, windows=None)
words.check("the Qt tab: the cells and the smoothing of a point zoom, a click and a run on curved cells", t_qt_other_cells)
check("the Qt tab: the voids' smoothed density shown from a zoom, magnified on its window", t_qt_smoothed_density)
check("the Qt tab: a click right after Unload gets its answer", t_qt_unload_click)
check("the Qt tab: deep zooms stay under the memory allowed, a step whose values went magnified", t_qt_zoom_memory)
check("the Qt tab: a job or short memory takes the zooms not shown, one limit with the nested zoom's", t_qt_zoom_let_go)
words.check("the Qt tab: the nested zoom by point values (the tessellation loaded for it)", t_qt_grid_point, windows=None)
words.check("a run keeps its tessellation where the app's server looks (disk guard, kept already)", t_keep_tessellation, windows=None)
words.check("lamina run ps: the run keeps its partitions itself, the keep step only checks them", t_run_keeps_it, windows=None)
raise SystemExit(summary())
