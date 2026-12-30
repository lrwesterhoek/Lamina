"""The Qt app's 3D view in the Explore tab (src/app/explore_3d_*.cc, view3d_ui.cc; lamina-app --explore-steps), driven
on a made-up 32^3 run in a periodic 50 Mpc box: 3D puts the view in the map's place and back; the volume is
the grid at its own cells, drawn by the GPU's ray-march where there is one and by the CPU's same march
otherwise (the two pictures agree); the Shading tick (47) changes the picture; a computed field (the shear from the
velocity: 48) makes a volume; the planes style follows the slice; voids are drawn at every periodic image that reaches
into the box, besides their own place (36), and in a close-up at the image nearest the void looked at; a 2D output
leaves the view; the remembered state has the view's settings.
Usage:  python3 tests/py_lamina_explore_3d_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import re
import sys
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from _app_golden import AppGolden, outline, plain_env
from _harness import REPO, Skip, gpu_env, setup, slow_reads, summary
from _void_slices import Voids

TMP = Path(setup("lamina_explore_3d_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N, BOX, SIG, GB = 32, 50.0, 3.2, 2**30
words = AppGolden("py_lamina_explore_3d_test", TMP)


def build():
    """A density with underdense blobs (voids) and a smooth velocity, as a custom PS-DTFE run; a 2D one beside it."""
    rng = np.random.default_rng(4)
    x = np.indices((N, N, N)).astype(float)
    rho = np.ones((N, N, N))
    for _ in range(14):
        c = rng.uniform(0, N, 3)
        s = rng.uniform(1.5, 4.0, 3)
        d2 = sum((((x[a] - c[a] + N / 2) % N - N / 2) / s[a]) ** 2 for a in range(3))
        rho -= rng.uniform(0.4, 0.8) * np.exp(-0.5 * d2)
    rho += 0.05 * rng.standard_normal(rho.shape)
    d = TMP / "run3d"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ps_output.a_den").write_bytes(np.clip(rho, 0.05, None).astype(np.float32).tobytes())
    k = 2 * np.pi / N
    # (a compressive part too: the velocity divergence has maxima for its shells)
    vel = np.stack([np.sin(k * x[1]) + 0.5 * np.cos(k * x[2]) + 0.6 * np.sin(k * x[0]), np.sin(k * x[2]) * np.cos(k * x[0]),
                    np.cos(k * x[0]) + 0.3 * np.sin(2 * k * x[1])], axis=-1) * 100.0
    (d / "ps_output.a_vel").write_bytes(vel.astype(np.float32).tobytes())
    (d / "ps_output.a_streams").write_bytes(np.ones((N, N, N), np.float32).tobytes())
    (d / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX, 0, BOX, 0, BOX],
                                                      "redshift": 0.0}))
    flat = TMP / "flat"
    flat.mkdir(parents=True, exist_ok=True)
    (flat / "plane.a_den").write_bytes((1.0 + rng.random((N, N))).astype(np.float32).tobytes())
    (flat / "plane.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 10, 0, 10], "dim": 2}))
    return d / "ps_output", flat / "plane"


RUN, FLAT = build()


def start(st, env=None, dirs=(), pids=()):
    """The app started on those steps."""
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(RUN)}] + list(st)}))
    args = [str(APP), "--root", str(TMP / "none"), "--dir", str(RUN.parent), "--dir", str(FLAT.parent),
            "--explore-steps", str(f)]
    for x in dirs:
        args += ["--dir", str(x)]
    return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=plain_env(TMP, pids, LAMINA_ANALYSIS_CACHE=TMP / "cache", **(env or {})))


def steps(*st, env=None, dirs=(), pids=()):
    p = start(st, env, dirs, pids)
    text, err = p.communicate(timeout=900)
    assert p.returncode == 0, err[-2000:]
    out = json.loads(text)
    assert out[0].get("selected"), out[0]
    return out[1:]


def dumps(d):
    return [x for x in d if "outputs" in x]


def png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(float)


def t_volume():
    """The volume: the grid's own cells as a volume, the GPU's picture = the CPU's; Shading changes it; back to the map."""
    env = gpu_env()
    pics = {}
    warp = ""
    for name, e in (("gpu", env), ("cpu", {"LAMINA_RHI": "none"})):
        if e is None:
            continue
        d = steps({"set": {"view3d_toggle": True}}, {"wait3d": 120000, "dump": True},
                  {"save3d": {"path": str(TMP / f"{name}.png"), "side": 400}},
                  {"set": {"view3d_shade": True}}, {"wait3d": 120000},
                  {"save3d": {"path": str(TMP / f"{name}_shade.png"), "side": 400}},
                  {"set": {"view3d_toggle": False}, "dump": True}, env=e)
        a, b = dumps(d)
        v = a["view3d"]
        if name == "gpu" and not v["gpu_built"]:
            continue                # a Qt before 6.6 (Ubuntu 24.04's 6.4): this build draws on the CPU only
        if (name == "gpu" and not v["settled"] and sys.platform == "win32"
                and "Microsoft Basic Render Driver" in v["drawn_by"]):
            # Windows' software Direct3D (WARP, the CI runner has no GPU) now and then gives no settled frame in
            # 120 s; the GPU's ray-march itself is held to the CPU's in py_lamina_volume3d_test
            warp = f"the GPU half: WARP gave no settled frame (message {v['message']!r}, busy {v['busy']})"
            continue
        assert v["shown"] and v["style"] == "volume" and v["settled"], v
        assert v["volume"]["shape"] == [N] * 3 and v["volume"]["cells"] == [N] * 3, v["volume"]
        if name == "cpu":
            words.say("3D view, a volume", [v["title"], v["state"]])
        assert v["drawn_by"].startswith(name.upper()), (name, v["drawn_by"], v["gpu_line"])
        assert name == "gpu" or ("this build has no GPU" in v["gpu_line"]) != v["gpu_built"], (v["gpu_line"], v["gpu_built"])
        assert all(x.get("saved", True) for x in d), d
        p0, p1 = png(TMP / f"{name}.png"), png(TMP / f"{name}_shade.png")
        assert p0.std() > 5, "a flat picture"
        assert np.abs(p0 - p1).mean() > 0.5, "Shading changed nothing"
        assert not b["view3d"]["shown"] and b["map"] and b["map"]["index"] == N // 2, b["view3d"]
        pics[name] = p0, p1
    if warp:
        raise Skip(f"the CPU's picture checked; {warp}")
    if "gpu" not in pics:
        raise Skip("no window system for the GPU here, or a build without it (the CPU's picture checked)")
    for k in (0, 1):
        g, c = pics["gpu"][k], pics["cpu"][k]
        assert g.shape == c.shape, (g.shape, c.shape)
        diff = np.abs(g - c)
        assert diff.mean() < 1.5 and (diff > 24).mean() < 2e-3, ("gpu vs cpu", k, diff.mean(), (diff > 24).mean())
    return f"GPU = CPU picture (mean diff {np.abs(pics['gpu'][0] - pics['cpu'][0]).mean():.2f}/255)"


def t_gestures():
    """A pinch, two fingers and a wheel do in 3D what they do on the map: two fingers move the picture, the others zoom it."""
    at = {"at": [300, 250]}
    acts = {"two fingers": {"scroll": [30, -20]}, "pinch": {"pinch": 0.5, **at}, "wheel": {"wheel": 1, **at},
            "two fingers with Ctrl": {"scroll": [0, 15], "ctrl": True, **at}}
    shown = [{"set": {"view3d_persp": False}}, {"set": {"view3d_toggle": True}}, {"wait3d": 120000, "dump": True}]
    d = dumps(steps({"gesture": {"on": "map", "wheel": 2}, "dump": True}, *({"gesture": {"on": "map", **a}, "dump": True} for a in acts.values()),
                    *shown, *({"gesture": {"on": "3d", **a}, "dump": True} for a in acts.values()), env={"LAMINA_RHI": "none"}))
    maps, views = [x["view"] for x in d[:5]], [x["view3d"]["camera"] for x in d[5:]]
    for k, name in enumerate(acts):
        (a, b), (c, e) = maps[k:k + 2], views[k:k + 2]
        zoomed = (a[2] - a[0]) / (b[2] - b[0]), e["scale"] / c["scale"]
        assert a != b and c["target"] != e["target"] and (c["yaw"], c["pitch"]) == (e["yaw"], e["pitch"]), (name, a, b, c, e)
        if name == "two fingers":                # the picture goes where the fingers go, as far as they go
            np.testing.assert_allclose(zoomed, 1)
            assert b[0] < a[0] and b[1] > a[1], (a, b)
            np.testing.assert_allclose(np.linalg.norm(np.subtract(e["target"], c["target"])) * c["scale"], np.hypot(30, 20))
        else:
            assert min(zoomed) > 1.05, (name, zoomed)
        if name == "pinch":
            np.testing.assert_allclose(zoomed, 1.5)


def t_pointer():
    """The picture itself: a pinch and the wheel enlarge it about the pointer; beside the box they do nothing, and zooming out
    ends with the box large enough to point at."""
    def act(at, times=1, **what):
        return [{"gesture": {"on": "3d", **what, "at": at}}] * times + [{"dump": True}]
    at, beside, wait = [300, 250], [6, 6], {"wait3d": 120000, "dump": True}
    d = steps({"set": {"view3d_persp": False}}, {"set": {"view3d_toggle": True}}, wait, {"grab": str(TMP / "whole.png")},
              *act(at, 6, pinch=0.05), {"grab": str(TMP / "near.png")}, *act(at, wheel=1), *act(beside, pinch=0.5), *act(beside, wheel=-2),
              {"set": {"view3d_persp": True}}, wait, *act(at, 8, pinch=0.4), *act(beside, pinch=0.1), *act(at, 30, pinch=-0.3),
              env={"LAMINA_RHI": "none"})
    flat, near, wheeled, *left, solid, inside, still, far = [x["view3d"]["camera"] for x in dumps(d)]
    x, y = next(e["in_window"] for e in d if "in_window" in e)
    v, u = np.mgrid[-130:131, -130:131] + 0.5
    was, now = (png(TMP / f"{n}.png")[np.floor(y + v / k).astype(int), np.floor(x + u / k).astype(int)]
                for n, k in (("whole", 1.05**6), ("near", 1)))
    alike = np.corrcoef(was.ravel(), now.ravel())[0, 1]
    assert alike > 0.9, alike                    # (two pixels off: 0.65)
    np.testing.assert_allclose((near["scale"], wheeled["scale"]), (flat["scale"] * 1.05**6, flat["scale"] * 1.05**6 * 2**0.25))
    assert left == [wheeled] * 2, (wheeled, left)
    assert still["target"] != inside["target"], inside          # (inside the box, which is all around)
    np.testing.assert_allclose(far["scale"], solid["scale"] / 4)
    return f"{alike:.2f} alike"


def t_range():
    """The range's ends typed: held as typed, for another redshift and in the next session too, also past the values there
    are; what will not do is refused with a word; a slider's box says the value drawn. The line under them: the share of the
    volume above the low end, and what each cell of the volume averages."""
    n, d = 256, TMP / "large"
    for sub, z in (("a", 0.0), ("b", 1.0)):
        shutil.copytree(RUN.parent, d / sub)
        Path(d / sub / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 3, "redshift": z}))
    rng = np.random.default_rng(5)
    den = rng.gamma(0.5, 2.0, (n,) * 3).astype(np.float32)
    streams = rng.choice(np.array([1, 3, 5], np.float32), (n,) * 3, p=(0.7, 0.2, 0.1))
    den.tofile(d / "a" / "ps_output.a_den")
    streams.tofile(d / "a" / "ps_output.a_streams")
    wait = {"wait3d": 120000, "dump": True}
    lo, hi = "view3d_lo_box", "view3d_hi_box"
    out = steps({"select": str(d / "a" / "ps_output")}, {"set": {"view3d_toggle": True}}, wait,
                *({"set": {lo: t}, "dump": True} for t in ("0.123456789", "1", "abc", "-1", "5000")),
                {"set": {hi: "25000"}, "dump": True}, {"set": {"view3d_lo": 437}, "dump": True}, {"set": {"view3d_lo": 1000}, "dump": True},
                {"set": {lo: "0.3", hi: "40"}}, {"set": {"view3d_detail": 0}}, wait,
                {"set": {"field": "streams", "view3d_detail": 1}}, wait, {"set": {lo: "3"}, "dump": True},
                {"set": {"field": "density"}}, {"select": str(d / "b" / "ps_output")}, wait, {"state": True},
                {"set": {"field": "divergence"}}, wait, {"set": {lo: "-1"}, "dump": True}, {"set": {lo: "0"}, "dump": True},
                {"set": {"view3d_toggle": False}, "dump": True}, dirs=(d / "a", d / "b"), env={"LAMINA_RHI": "none"})
    v = [x["view3d"] for x in dumps(out)]
    first, small, one, *bad, both, slid, end, coarse, _, three, other, _, minus, zero, gone = v
    text = lambda x: [b[0] for b in x["range"]["boxes"]]
    taken = lambda x: [b[1] for b in x["range"]["boxes"]]
    share = lambda x: float(re.search("[0-9.]+", x["seen"])[0])
    np.testing.assert_allclose((small["tf"]["lo"], one["tf"]["lo"]), (np.log10(0.123456789), 0), atol=1e-15)
    assert text(small) == ["0.123456789", text(first)[1]] and text(one)[0] == "1", (text(small), text(one))
    for x, t in zip(bad, ("abc", "-1", "5000")):
        assert x["tf"] == one["tf"] and text(x)[0] == t and taken(x).count(False) == 1, (x["range"], x["tf"])
    np.testing.assert_allclose((both["tf"]["lo"], both["tf"]["hi"]), np.log10((5000, 25000)))
    assert taken(both) == [True, True] and both["range"]["sliders"] == [1000, 1000] and share(both) == 0, both["range"]
    assert end["tf"]["hi"] == both["tf"]["hi"] and end["tf"]["lo"] == first["volume"]["qrange"][1], end["tf"]
    assert text(slid)[1] == "25000" and abs(10 ** slid["tf"]["lo"] / float(text(slid)[0]) - 1) < 1e-12, slid["range"]
    for x in (first, small, one, slid):          # (half a unit of the third digit, and the levels' width)
        want = 100 * float((den >= 10 ** x["tf"]["lo"]).mean())
        assert abs(share(x) - want) < 0.005 * want + 0.02, (x["seen"], want)
    mean = den.reshape(n // 2, 2, n // 2, 2, n // 2, 2).mean((1, 3, 5))
    assert text(coarse) == ["0.3", "40"] and coarse["volume"]["shape"] == [n // 2] * 3, coarse["range"]
    assert abs(share(coarse) - 100 * (mean >= 0.3).mean()) < 0.1 < abs(share(coarse) - 100 * (den >= 0.3).mean()), coarse["seen"]
    assert abs(share(three) - 100 * (streams > 3).mean()) < 0.06, three["seen"]      # (three streams are left clear)
    assert text(other) == ["0.3", "40"] and other["tf"]["lo"] == coarse["tf"]["lo"], (other["range"], other["tf"])
    assert minus["tf"]["lo"] > 0 and not taken(minus)[0] and share(zero) > 99, (minus["range"], zero["seen"])
    assert not gone["range"]["on"] and text(gone) == ["", ""], gone["range"]
    words.say("3D view, a range that will not do", [f"{t}: {[b[2] for b in x['range']['boxes']]}" for t, x in
                                                    (*zip(("abc", "-1", "from 5000"), bad), ("divergence from -1", minus))])
    words.say("3D view, the line under the range", [re.sub("[0-9.]+%", "#%", x["seen"]) for x in (one, coarse)])
    state = next(x["state"] for x in out if "state" in x)
    x = dumps(steps({"restore": state}, {"set": {"view3d_toggle": True}}, wait, {"press": "view3d_default", "dump": True},
                    {"set": {"view3d_hi": 0}, "dump": True}, dirs=(d / "a", d / "b"), env={"LAMINA_RHI": "none"}))
    assert x[2]["view3d"]["range"]["sliders"] == [0, 1] and x[2]["view3d"]["tf"]["hi"] > x[2]["view3d"]["tf"]["lo"], x[2]["view3d"]["tf"]
    assert text(x[0]["view3d"]) == ["0.3", "40"] and text(x[1]["view3d"]) != ["0.3", "40"], [y["view3d"]["range"] for y in x]
    return f"{share(three)}% of more than three streams"


def t_same_range():
    """One typed range at two redshifts gives one picture of the same field, also where a few cells of one of them hold
    30,000 streams; the line under it counts those above the low end; at the start the ends are short numbers."""
    n, d = 64, TMP / "tails"
    x = np.indices((n, n, n)) * 2 * np.pi / n
    streams = 1 + 12 * np.clip(np.sin(x[0]) * np.sin(2 * x[1]) + 0.5 * np.cos(x[2]) - 0.5, 0, None) ** 2
    streams = streams.astype(np.float32)
    streams[0, 0, :8] = 0.9999972
    for sub, top in (("a", 30000), ("b", 0)):
        shutil.copytree(RUN.parent, d / sub)
        grid = streams.copy()
        if top:
            grid[40, 40, ::16] = top
        grid.tofile(d / sub / "ps_output.a_streams")
        (d / sub / "ps_output.a_den").write_bytes(streams.tobytes())
        (d / sub / "ps_output.a_vel").unlink()
    pics = [TMP / f"tails_{k}.png" for k in "ab"]
    wait = {"wait3d": 120000, "dump": True}
    out = dumps(steps({"select": str(d / "a" / "ps_output")}, {"set": {"field": "streams", "view3d_toggle": True}}, wait,
                      {"set": {"view3d_lo_box": "1", "view3d_hi_box": "6"}}, {"wait3d": 120000}, {"save3d": {"path": str(pics[0]), "side": 400}},
                      {"set": {"view3d_lo_box": "3"}, "dump": True}, {"set": {"view3d_lo_box": "1"}},
                      {"select": str(d / "b" / "ps_output")}, wait, {"save3d": {"path": str(pics[1]), "side": 400}},
                      dirs=(d / "a", d / "b"), env={"LAMINA_RHI": "none"}))
    first, three, other = (v["view3d"] for v in out)
    assert first["range"]["boxes"][0][0] == "1" and all(len(b[0]) < 6 for b in first["range"]["boxes"]), first["range"]
    assert [b[0] for b in other["range"]["boxes"]] == ["1", "6"], other["range"]
    for v, low in ((first, 1), (three, 3), (other, 1)):
        want, seen = 100 * (streams > low).mean(), float(re.search("[0-9.]+", v["seen"])[0])
        assert abs(seen - want) < 0.1, (low, v["seen"], want)
    a, b = map(png, pics)
    bar = a.shape[0] - 60                        # (the title names the redshift; the picture and the colour bar are one)
    diff = np.abs(a[40:bar] - b[40:bar]).max(-1)
    assert a[40:bar].std() > 5 and (diff > 24).mean() < 2e-3, ("the same range, two pictures", diff.mean(), (diff > 24).mean())
    return f"{100 * (diff > 24).mean():.2f}% of the pixels differ"


def t_planes():
    """The planes style: three planes through the slice's cells, the one along the map's axis following the slice."""
    d = dumps(steps({"set": {"view3d_style": "planes"}}, {"set": {"view3d_toggle": True}}, {"wait3d": 60000,
                                                                                            "dump": True},
                    {"set": {"index": 5}}, {"wait3d": 60000, "dump": True}))
    cell = BOX / N
    p0, p1 = d[0]["view3d"]["planes"], d[1]["view3d"]["planes"]
    assert d[0]["view3d"]["style"] == "planes", d[0]["view3d"]["style"]
    assert all(abs(p - (N // 2 + 0.5) * cell) < 1e-9 for p in p0), p0
    assert abs(p1[0] - 5.5 * cell) < 1e-9 and p1[1:] == p0[1:], (p0, p1)
    # Contours: each plane carries the map's lines (the map's levels and styles: the mean thicker, below it dashed)
    d = dumps(steps({"set": {"view3d_style": "planes", "contours": True}}, {"set": {"view3d_toggle": True}},
                    {"wait3d": 60000, "dump": True}, {"set": {"view3d_toggle": False}, "dump": True}))
    v, m = d[0]["view3d"], d[1]["map"]
    lines = v["plane_lines"]
    assert len(lines) == 3 and all(len(per) > 0 for per in lines), lines
    assert all(any(n > 0 for n, *_x in per) for per in lines), lines
    assert all(pts >= 2 * n for per in lines for n, pts, _w, _d in per), lines
    assert all(sum(w > 1.0 for _n, _p, w, _d in per) == 1 for per in lines), "the mean's line not thicker"
    assert any(dash for per in lines for *_x, dash in per), "no dashed (below the mean) level"
    assert len(v["plane_levels"]) == len(lines[0]), (v["plane_levels"], len(lines[0]))
    # the same rule as the map's (its levels over the planes' colour range)
    import subprocess as sp
    req = {"op": "level_plan", "field": "density", "lo": v["vrange"][0], "hi": v["vrange"][1], "log": True}
    plan = json.loads(sp.run([str(LAMINA), "explore", "view"], input=json.dumps([req]), capture_output=True,
                             text=True, check=True).stdout)[0]["plan"]
    assert np.allclose(v["plane_levels"], [x for x in plan["levels"] if v["vrange"][0] <= x <= v["vrange"][1]]), \
        (v["plane_levels"], plan["levels"])
    assert m and m["contours"], "the map lost its lines"


def t_computed():
    """A computed field (the velocity's shear) as a volume: made from the velocity over the whole grid (48)."""
    d = dumps(steps({"set": {"field": "shear"}}, {"set": {"view3d_toggle": True}},
                    {"wait3d": 300000, "dump": True}))
    v = d[0]["view3d"]
    assert v["shown"] and v.get("volume"), v
    assert v["volume"]["computed"] and v["volume"]["shape"] == [N] * 3, v["volume"]
    words.say("3D view, a volume computed from the velocity", v["title"])


def t_derivative():
    """A stored derivative (here 5000 to 6000, far from the velocity's own): the volume is of the derivative the map
    shows, the mean field from the velocity or the stored stream average, and its title says which; without the memory
    for the mean field it is the stored one, or the planes when there is none."""
    d = TMP / "stored"
    d.mkdir()
    for f in ("a_den", "a_vel", "a_streams", "gui.json"):
        shutil.copy(f"{RUN}.{f}", d / f"ps_output.{f}")
    (d / "ps_output.a_velDiv").write_bytes(np.random.default_rng(8).uniform(5000, 6000, (N, N, N)).astype(np.float32).tobytes())
    show = ({"select": str(d / "ps_output")}, {"set": {"field": "divergence"}}, {"set": {"view3d_toggle": True}},
            {"wait3d": 300000, "dump": True})
    a, b = (x["view3d"] for x in dumps(steps(*show, {"set": {"ps_gradient": "stored"}}, {"wait3d": 60000, "dump": True},
                                             dirs=(d,))))
    assert a["volume"]["computed"], a["title"]
    top = 60 * 2 * np.pi / BOX                   # of build()'s velocity: only v_x = 60 sin(kx) has a divergence
    np.testing.assert_allclose(a["volume"]["qrange"], (-top, top), rtol=1e-4)
    assert not b["volume"]["computed"], b["title"]
    assert 5000 <= b["volume"]["qrange"][0] < b["volume"]["qrange"][1] <= 6000, b["volume"]
    c = dumps(steps(*show, dirs=(d,), env={"LAMINA_FREE_GB": "1"}))[0]["view3d"]
    assert not c["volume"]["computed"] and c["volume"]["qrange"] == b["volume"]["qrange"], (c["title"], c["volume"])
    e = dumps(steps({"set": {"field": "divergence"}}, {"set": {"view3d_toggle": True}}, {"wait3d": 60000, "dump": True},
                    env={"LAMINA_FREE_GB": "1"}))[0]["view3d"]
    assert e["style"] == "planes", (e["style"], e["state"])
    words.say("3D view, a derivative's volume", [f"{name}: {x['title']} | {x['state']}" for name, x in (
        ("mean field", a), ("stored", b), ("no memory for the mean field", c), ("... and none stored", e))])


def t_change_while_computing():
    """Another field picked, or the app closed, while a volume is computed from a velocity that takes 6 s to read: the
    window goes on at once, the other field's volume comes, and the app ends."""
    n, d = 128, TMP / "slow"
    d.mkdir()
    x = np.sin(np.arange(n) * 2 * np.pi / n).astype(np.float32)
    vel = np.zeros((n, n, n, 3), np.float32)
    vel[..., 0] = x[:, None, None]
    vel.tofile(d / "ps_output.a_vel")
    (1.5 + vel[..., 0]).tofile(d / "ps_output.a_den")
    (2.0 + vel[..., 0]).tofile(d / "ps_output.a_streams")
    shutil.copy(f"{RUN}.gui.json", d / "ps_output.gui.json")
    env = {**slow_reads(TMP, ".a_vel", vel.nbytes / 6e6), "LAMINA_STEP_TIMES": "1", "LAMINA_RHI": "none",
           "LAMINA_NO_PRELOAD": "1"}
    compute = ({"set": {"field": "divergence"}, "no_wait": True}, {"sleep": 700, "no_wait": True, "dump": True})
    st = ({"select": str(d / "ps_output")}, {"set": {"view3d_toggle": True}}, {"wait3d": 120000},
          *compute, {"set": {"field": "density"}, "no_wait": True, "dump": True},
          *compute, {"set": {"field": "streams"}, "no_wait": True, "dump": True}, {"wait3d": 120000, "dump": True}, *compute)
    p = start(st, env, (d,))
    text = p.stdout.readline()
    t = time.monotonic()
    err = p.communicate(timeout=300)[1]
    closing = time.monotonic() - t
    assert p.returncode == 0, err[-2000:]
    out = [x for x in json.loads(text) if "outputs" in x]
    first, back, second, _, shown, last = (x["view3d"] for x in out)
    assert first["busy"] and second["busy"] and last["busy"], (first["state"], second["state"], last["state"])
    assert not back["busy"], back["state"]
    ms = max(out[1]["ms"], out[3]["ms"])
    assert ms < 3000, f"the window stood still for {ms:.0f} ms"
    assert shown["volume"]["cells"] == [n] * 3 and not shown["volume"]["computed"], shown["title"]
    words.say("3D view, another field picked while a volume is computed", [
        f"{name}: {x['title']} | {re.sub('[0-9]+%', '#%', x['state'])}"
        for name, x in (("computing", first), ("the volume before still shown", back), ("the other field's", shown))])
    assert closing < 3, f"{closing:.1f} s to close"
    # memory for either field, not for both: that of the one being computed comes back, so the other's volume is made too
    free = (2e9 + 28 * n**3) / GB
    v = [x["view3d"] for x in steps(*st[:3], {"set": {"view3d_toggle": False}}, {"set": {"field": "divergence"}},
                                    {"set": {"view3d_toggle": True}, "no_wait": True}, {"sleep": 700, "no_wait": True, "dump": True},
                                    {"set": {"field": "vorticity"}, "no_wait": True, "dump": True},
                                    env={**{k: x for k, x in env.items() if k != "LAMINA_STEP_TIMES"}, "LAMINA_FREE_GB": repr(free)},
                                    dirs=(d,)) if "outputs" in x]
    assert [(x["busy"], x["style"]) for x in v] == [(True, "volume")] * 2, [(x["busy"], x["style"], x["state"]) for x in v]
    return f"{ms:.0f} ms to change, {closing:.1f} s to close"


def t_save():
    """Save image while the 3D view is shown: the 3D picture as PNG under a name of its own; the figure grid and the 3D
    view give way to each other, and what is on the screen is what is saved."""
    looks = {"untitled.png": {"title": False}, "typed.png": {"title_text": "A title", "title_for": "density ρ/ρ̄ · run3d · z = 0.00 · 3D"},
             "other's.png": {"title_text": "A title", "title_for": "density ρ/ρ̄ · run3d · z = 1.00 · 3D"},
             "unlabelled.png": {"colorbar_label": False}, "alone.png": {"title": False, "colorbar": False}}
    f = {k: TMP / f"save_{k}" for k in ("view.png", "same.png", "named.pdf", "grid.png", "map.png", *looks)}
    d = steps({"set": {"view3d_toggle": True}}, {"wait3d": 120000}, {"save_info": True},
              {"save3d": {"path": str(f["view.png"])}}, {"save": {"path": str(f["same.png"])}},
              {"save": {"path": str(f["named.pdf"])}}, {"save_dialog": {"accept": False}},
              *({"save": {"path": str(f[k]), "options": o}} for k, o in looks.items()), {"save": {"path": str(f["same.png"]), "options": {}}},
              {"set": {"view3d_style": "planes", "smooth": 2.0}}, {"wait3d": 60000}, {"save_info": True},
              {"set": {"grid_toggle": True}, "dump": True}, {"save": {"path": str(f["grid.png"]), "how": "screen"}},
              {"set": {"view3d_toggle": True}}, {"wait3d": 60000, "dump": True},
              {"set": {"view3d_toggle": False}, "dump": True}, {"save": {"path": str(f["map.png"]), "how": "screen"}},
              env={"LAMINA_RHI": "none"})
    info, saved, (g, v, m) = [x for x in d if "stem" in x], [x for x in d if "message" in x], dumps(d)
    assert info[0]["stem"] == f"run3d_density_z0.00_ps_output_grid{N}_3D-volume_detail256_log", info[0]["stem"]
    assert info[1]["stem"] == f"run3d_density_z0.00_ps_output_grid{N}_3D-planes_smooth2Mpc_log", info[1]["stem"]
    assert all(x["saved"] for x in saved), saved
    assert np.array_equal(png(f["view.png"]), png(f["same.png"])), "Save image did not save the 3D view"
    words.say("a saved 3D view", [x["message"] for x in saved])
    assert np.array_equal(png(f["view.png"]), png(str(f["named.pdf"]) + ".png")) and not f["named.pdf"].exists()
    dlg = next(x for x in d if "dialog" in x)
    on = dlg["dialog"]["enabled"]
    assert not dlg["accepted"] and on["title"] and on["title_edit"] and on["colorbar"] and on["save"], dlg
    words.say("a saved 3D view, its own title", [x["context"]["auto_title"] for x in info])
    pics = {k: png(f[k]) for k in ("view.png", *looks)}
    view, bare = pics["view.png"], pics["alone.png"]
    top = view.shape[0] - pics["untitled.png"].shape[0]           # (the title's strip; the colour bar's is below the picture)
    assert 0 < top < view.shape[0] / 10 and np.array_equal(view[top:], pics["untitled.png"]), top
    assert np.array_equal(view[top:top + bare.shape[0]], bare) and view.shape[0] > top + bare.shape[0], (view.shape, bare.shape)
    typed, label = pics["typed.png"], pics["unlabelled.png"]
    assert np.array_equal(typed[top:], view[top:]) and not np.array_equal(typed[:top], view[:top]), "the typed title"
    assert np.array_equal(pics["other's.png"], view), "a title typed for another redshift"
    assert label.shape == view.shape and not np.array_equal(label, view) and np.array_equal(label[:top + bare.shape[0]], view[:top + bare.shape[0]])
    assert g["grid"]["shown"] and not g["view3d"]["shown"], (g["grid"]["shown"], g["view3d"]["shown"])
    assert v["view3d"]["shown"], v["view3d"]
    assert not m["view3d"]["shown"] and not m["grid"]["shown"] and m["map"], m["view3d"]
    a, b = png(f["grid.png"]), png(f["map.png"])
    assert a.shape != b.shape or np.abs(a - b).mean() > 1, "the grid's file is the map's"


def t_computed_refused():
    """A run beside the app and 'No' to its question: the planes instead, the reason beside them, and no question at
    the next change."""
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
        d = dumps(steps({"heavy": False}, {"set": {"field": "vorticity"}}, {"set": {"view3d_toggle": True}, "dump": True},
                        {"wait3d": 120000, "dump": True}, {"set": {"index": 5}}, {"wait3d": 120000, "dump": True},
                        env={"LAMINA_FREE_GB": "4"}, pids=[run.pid]))
    finally:
        run.terminate()
        run.wait()
    words.say("3D view, a volume beside a run: the question; refused, the planes", [d[0]["asked_heavy"], d[1]["view3d"]["state"]])
    for x in d[1:]:
        v = x["view3d"]
        assert v["shown"] and v["style"] == "planes" and all(p is not None for p in v["planes"]), v
        assert "asked_heavy" not in x, x["asked_heavy"]
    assert abs(d[2]["view3d"]["planes"][0] - 5.5 * BOX / N) < 1e-9, d[2]["view3d"]["planes"]


def catalogue():
    """The voids, each ellipsoid at its void's own volume."""
    cat = Voids(LAMINA, RUN, SIG, TMP / "cache" / "lamina")
    cat.own()
    return cat


def reach(cat, k):
    """How far a void's outline in the view reaches from its centre: its ellipsoid's longest half axis, else a sphere of its volume."""
    return cat.semi[k][0] if np.isfinite(cat.semi[k][0]) else cat.radius[k]


def t_voids():
    """Voids at their own place and at every periodic image reaching into the box (36); a close-up draws each void at
    its image nearest the one looked at; Whole box goes back."""
    d = steps({"set": {"view3d_style": "planes", "void_sigma": SIG}}, {"set": {"view3d_toggle": True}},
              {"wait3d": 120000, "dump": True}, {"set": {"voids": True}, "no_wait": True, "dump": True},
              {"set": {"void_depth": -1.0}}, {"wait3d": 120000, "dump": True},
              {"set": {"void_depth": 0.0}}, {"wait3d": 120000, "dump": True})
    v = dumps(d)[3]["view3d"]
    # the menu's lines before the voids: why there is none to choose, by the Voids overlay's own state
    words.say("3D view, the Void menu without a void", [" / ".join(t for t in x["view3d"]["void_first"] if not t.startswith("void ")) for x in dumps(d)])
    cat = catalogue()
    C = cat.centres
    places = v["void_places"]
    rows = sorted({p[0] for p in places})
    assert rows and v["void_rows"] == len(rows), v.get("void_rows")
    images = 0
    for row, *xyz in places:
        s = (np.array(xyz) - C[row]) / BOX
        assert np.allclose(s, np.round(s), atol=1e-9) and np.all(np.abs(np.round(s)) <= 1), (row, xyz, C[row])
        if np.any(np.round(s) != 0):
            images += 1
            r = reach(cat, row)
            assert np.all(np.array(xyz) + r >= 0) and np.all(np.array(xyz) - r <= BOX), (row, xyz, r)
    for row in rows:                                    # its own place always
        assert any(p[0] == row and np.allclose(p[1:], C[row]) for p in places), row
    # every image that reaches in is drawn
    want = 0
    for row in rows:
        r = reach(cat, row)
        for sh in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3):
            if not sh.any():
                continue
            c = C[row] + sh * BOX
            if np.all(c + r >= 0) and np.all(c - r <= BOX):
                want += 1
    assert images == want and images > 0, (images, want)
    # a close-up on a void near a face
    edge = min(rows, key=lambda k: min(np.min(C[k]), np.min(BOX - C[k])))
    d = steps({"set": {"voids": True, "void_sigma": SIG}}, {"set": {"view3d_style": "planes"}},
              {"set": {"view3d_toggle": True}}, {"wait3d": 120000},
              {"set": {"view3d_void": {"data": int(edge)}}}, {"wait3d": 120000, "dump": True}, {"widgets": True},
              {"set": {"view3d_void": 0}}, {"wait3d": 120000, "dump": True},
              {"press": "void_close_up"}, {"wait3d": 120000, "dump": True},
              {"set": {"view3d_toggle": False}}, {"press": "void_close_up"}, {"dump": True})
    listed = next(json.dumps(x["controls"], ensure_ascii=False) for x in d if "controls" in x)
    d = dumps(d)
    a, b = d[0]["view3d"], d[1]["view3d"]
    # the void chosen has the map's line under the view, and its Close up the same window; on the map, moved into the box
    # (3D: the whole cells around it)
    assert all(x["void_chosen"]["line"].startswith(f"<b>void {edge}</b>") for x in d), [x["void_chosen"] for x in d]
    line = d[0]["void_chosen"]["line"].replace("<b>", "").replace("</b>", "")
    assert f'"{line}"' in listed, (line, re.findall(f'"void {edge} [^"]*"', listed))       # (the same words in the 3D page's list)
    assert d[2]["view3d"]["close"] and d[2]["view3d"]["window"] == a["window"], (d[2]["view3d"]["window"], a["window"])
    flat, rest = d[3], [k for k in range(3) if k != d[3]["map"]["axis"]]
    x0, y0, x1, y1 = (v * BOX for v in flat["view"])
    for (p, q), k in zip(((x0, x1), (BOX - y1, BOX - y0)), rest):
        near, far = a["window"][0][k], a["window"][1][k]
        at = np.clip(near, 0, BOX - (far - near))
        assert np.allclose([p, q], [at, at + far - near], atol=2 * BOX / N) and q - p <= far - near < q - p + 2 * BOX / N, (flat["view"], a["window"])
    assert not flat["view3d"]["shown"] and flat["void_chosen"]["mark"] == str(edge), flat["void_chosen"]
    assert a["close"] and a.get("selected") == edge, (a["close"], a.get("selected"))
    lo, hi = np.array(a["window"][0]), np.array(a["window"][1])
    assert np.allclose((lo + hi) / 2, C[edge]), (lo, hi, C[edge])
    for row, *xyz in a["void_places"]:
        assert np.all(np.abs(np.array(xyz) - C[edge]) <= BOX / 2 + 1e-9), (row, xyz)
    assert not b["close"] and np.allclose(b["window"], [[0, 0, 0], [BOX] * 3]), b["window"]
    # another choice of sizes made on the map, as many voids but others: the 3D page's menu has those drawn
    r = cat.radius
    r = np.sort(r[np.isfinite(r)])[::-1]
    show, menu = ({"set": {"view3d_toggle": True}}, {"wait3d": 120000, "dump": True}), {"popup": "view3d_void"}
    d = steps({"set": {"voids": True, "void_sigma": SIG, "view3d_style": "planes", "void_shape": "shape", "void_depth": 0.0,
                       "void_rmin": (r[1] + r[2]) / 2}}, *show, menu,
              {"set": {"view3d_toggle": False}}, {"set": {"void_rmin": r[6] - 0.1}}, {"set": {"void_rmax": (r[4] + r[5]) / 2}}, *show, menu)
    drawn = [{p[0] for p in x["view3d"]["void_places"]} for x in dumps(d)]
    menus = [{int(re.search(r"void (\d+)", t)[1]) for t in x["items"] if t != "Whole box"} for x in d if "items" in x]
    assert menus == drawn and len(drawn[0]) == len(drawn[1]) == 2 and drawn[0] != drawn[1], (menus, drawn)
    return f"{len(rows)} voids, {images} periodic images; close-up on void {edge}"


def t_run_again():
    """A run made again under the name of the volume shown: Refresh loads the new one, in its own range; a range set by
    hand stays."""
    root = TMP / "again" / "ps_output"
    shutil.copytree(RUN.parent, root.parent, dirs_exist_ok=True)
    den, first, new = Path(f"{root}.a_den"), TMP / "first.den", TMP / "new.den"
    shutil.copy(den, first)
    (100 * np.roll(np.fromfile(den, np.float32).reshape((N,) * 3), 7, 0)).tofile(new)
    wait = {"wait3d": 120000, "dump": True}
    d = dumps(steps({"select": str(root)}, {"set": {"view3d_toggle": True}}, wait, {"copy": [[str(new), str(den)]]}, {"refresh": True}, wait,
                    {"press": "view3d_default", "dump": True}, {"set": {"view3d_lo": 300, "view3d_hi": 700}, "dump": True},
                    {"copy": [[str(first), str(den)]]}, {"refresh": True}, wait, dirs=(root.parent,)))
    old, again, reset, hand, back = ((v["volume"]["qrange"], (v["tf"]["lo"], v["tf"]["hi"])) for v in (x["view3d"] for x in d))
    assert np.allclose(again[0], np.add(old[0], 2)), (old, again)
    assert again[1] == reset[1] != old[1], (old, again, reset)
    assert back[0] == old[0] and back[1] == hand[1] != reset[1], (back, hand, reset)
    return f"range {again[0][0]:.2f} to {again[0][1]:.2f} after {old[0][0]:.2f} to {old[0][1]:.2f}"


def t_open_box():
    """A close-up in a box that is not periodic ends at the box's faces, for the volume and the planes."""
    root = TMP / "open3d" / "ps_output"
    shutil.copytree(RUN.parent, root.parent, dirs_exist_ok=True)
    Path(f"{root}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 3, "redshift": 0.0, "periodic": False}))
    show = ({"select": str(root)}, {"set": {"voids": True, "void_sigma": SIG}}, {"set": {"view3d_toggle": True}})
    wait = {"wait3d": 120000, "dump": True}
    v = dumps(steps(*show, wait, dirs=(root.parent,)))[-1]["view3d"]
    row, *c = min(v["void_places"], key=lambda p: min(min(p[1:]), BOX - max(p[1:])))
    d = dumps(steps(*show, wait, {"set": {"view3d_void": {"data": int(row)}}}, wait,
                    {"set": {"view3d_style": "planes"}}, wait, dirs=(root.parent,)))
    v, planes = d[1]["view3d"], d[2]["view3d"]
    lo, hi = np.array(v["window"])
    half = np.max([hi - c, c - lo])                    # the window of a periodic box: as far each way
    assert v["close"] and np.allclose(lo, np.maximum(np.subtract(c, half), 0)) and np.allclose(hi, np.minimum(np.add(c, half), BOX)), (c, lo, hi)
    assert np.any(lo == 0) or np.any(hi == BOX), (c, lo, hi)
    cells = [int(np.ceil(b * N / BOX - 1e-9) - np.floor(a * N / BOX + 1e-9)) for a, b in zip(lo, hi)]
    assert v["volume"]["cells"] == cells and min(cells) < max(cells), (v["volume"], cells)
    assert planes["window"] == v["window"] and None not in planes["planes"], planes
    return f"void {row} at {np.round(c, 1)}: {np.round(lo, 1)} to {np.round(hi, 1)}, {cells} cells"


def t_back_to_the_map():
    """The map shown and 3D again: the same volume or planes stand there at once, nothing is made again; with another field
    chosen on the map meanwhile the volume is of that one; colours changed on the map are the volume's too."""
    on, off, wait = {"set": {"view3d_toggle": True}, "dump": True}, {"set": {"view3d_toggle": False}, "dump": True}, {"wait3d": 120000, "dump": True}
    f = [TMP / f"back{k}.png" for k in range(3)]
    d = steps(on, wait, {"save3d": {"path": str(f[0]), "side": 400}}, off, on, wait, {"save3d": {"path": str(f[1]), "side": 400}},
              off, {"set": {"field": "streams"}}, on, wait, off, {"set": {"field": "density", "cmap": "viridis"}}, on, wait,
              {"set": {"view3d_style": "planes"}}, wait, off, on, wait, env={"LAMINA_RHI": "none", "LAMINA_NO_QUIET_WORK": "1"})
    v = [x["view3d"] for x in dumps(d)]
    _, first, hidden, again, same, _, _, streams, _, coloured, seen, planes, _, back, planes2 = v
    assert not hidden["shown"] and "volume" not in hidden, hidden
    assert not again["busy"] and again["volume"] == {**first["volume"], "last_ms": again["volume"]["last_ms"]}, (again["busy"], again["volume"])
    assert again["title"] == first["title"] == same["title"] and again["tf"] == first["tf"], (again["title"], first["title"])
    assert np.array_equal(png(f[0]), png(f[1])), "3D again is another picture"
    assert "stream count" in streams["title"] and streams["volume"]["qrange"] != first["volume"]["qrange"], streams["title"]
    assert not coloured["busy"] and coloured["volume"]["qrange"] == seen["volume"]["qrange"] == first["volume"]["qrange"], coloured["volume"]
    assert not back["busy"] and back["planes"] == planes["planes"] == planes2["planes"] and back["title"] == planes["title"], back


def t_first_look():
    """|velocity| of a grid whose file takes seconds: a volume of the coarse copy comes first and says so, is not saved, and
    gives way to the volume itself, whose numbers and range are those of one made without a first look."""
    n, d = 64, TMP / "first"
    d.mkdir()
    x = np.sin(np.arange(n) * 2 * np.pi / n).astype(np.float32)
    vel = np.repeat((100 * x[:, None, None] * np.ones((n, n, n), np.float32))[..., None], 3, axis=-1)
    vel[..., 1] = 40 * x[None, :, None]
    vel[::2, :, :, 2] *= -1                       # (its mean over two cells is nothing, its length is not)
    vel.astype(np.float32).tofile(d / "ps_output.a_vel")
    (1.5 + x[:, None, None] * np.ones((n, n, n), np.float32)).astype(np.float32).tofile(d / "ps_output.a_den")
    shutil.copy(f"{RUN}.gui.json", d / "ps_output.gui.json")
    subprocess.run([str(LAMINA), "coarse", str(d / "ps_output"), "--levels", "16"], check=True, capture_output=True)
    env = {"LAMINA_RHI": "none", "LAMINA_NO_PRELOAD": "1", "LAMINA_NO_QUIET_WORK": "1", "LAMINA_NO_RANGE_AHEAD": "1",
           "LAMINA_GUI_CUBE_GB": "0.00004", "LAMINA_PREVIEW_LEVELS": "16"}      # (nothing else reads the slow file)
    f = [TMP / f"first{k}.png" for k in range(2)]
    st = ({"select": str(d / "ps_output")}, {"set": {"view3d_toggle": True}}, {"wait3d": 120000})
    true = dumps(steps(*st, {"set": {"field": "velocity"}}, {"wait3d": 120000, "dump": True},
                       {"save3d": {"path": str(f[0]), "side": 400}}, env=env, dirs=(d,)))[0]["view3d"]
    out = steps(*st, {"set": {"field": "velocity"}, "no_wait": True}, {"sleep": 1500, "no_wait": True, "dump": True},
                {"save": {"path": str(TMP / "early.png"), "how": "screen"}}, {"wait3d": 120000, "dump": True}, {"save3d": {"path": str(f[1]), "side": 400}},
                env={**env, **slow_reads(TMP, "first/ps_output.a_vel", vel.nbytes / 6e6), "LAMINA_PREVIEW_MIN_BYTES": "1"}, dirs=(d,))
    look, end = (x["view3d"] for x in dumps(out))
    early = next(x for x in out if "message" in x)
    assert not true["first"] and look["first"] and look["busy"] and look["volume"]["shape"] == [16] * 3, (look["first"], look["volume"])
    assert "coarse preview" in look["title"] and "coarse preview" not in end["title"], (look["title"], end["title"])
    assert not early["saved"] and not (TMP / "early.png").exists(), early
    assert not end["first"] and end["tf"] == true["tf"] and end["volume"]["qrange"] == true["volume"]["qrange"], (end["tf"], true["tf"])
    assert end["volume"]["shape"] == [n] * 3 and look["volume"]["qrange"] != end["volume"]["qrange"], end["volume"]
    assert np.array_equal(png(f[0]), png(f[1])), "the volume after a first look is another picture"
    # an end of the range moved over the first look stays where it was put; the other is the volume's own
    slow = {**env, **slow_reads(TMP, "first/ps_output.a_vel", vel.nbytes / 6e6), "LAMINA_PREVIEW_MIN_BYTES": "1"}
    over, moved = (x["view3d"] for x in dumps(steps(*st, {"set": {"field": "velocity"}, "no_wait": True}, {"sleep": 1500, "no_wait": True},
                   {"set": {"view3d_lo_box": "20"}, "no_wait": True, "dump": True}, {"wait3d": 120000, "dump": True}, env=slow, dirs=(d,))))
    assert over["first"] and not moved["first"] and np.isclose(moved["tf"]["lo"], over["tf"]["lo"]) and moved["tf"]["hi"] == true["tf"]["hi"], \
        (over["tf"], moved["tf"], true["tf"])
    # a preset chosen over the first look: the field's volume after it has its own range, not the first look's
    begun, _, field = (x["view3d"] for x in dumps(steps(*st, {"set": {"field": "velocity"}, "no_wait": True}, {"sleep": 1500, "no_wait": True, "dump": True},
                       {"set": {"view3d_preset": "Voids"}}, {"wait3d": 120000, "dump": True}, {"set": {"view3d_preset": 0}}, {"wait3d": 120000, "dump": True}, env=slow, dirs=(d,))))
    assert begun["first"] and not field["first"] and field["tf"] == true["tf"], (begun["tf"], field["tf"], true["tf"])
    # a field computed from that velocity: a first look as well
    soon, then = (x["view3d"] for x in dumps(steps(*st, {"set": {"field": "divergence"}, "no_wait": True}, {"sleep": 1500, "no_wait": True, "dump": True},
                                                  {"wait3d": 120000, "dump": True}, env=slow, dirs=(d,))))
    assert soon["first"] and soon["volume"]["shape"] == [16] * 3 and not then["first"] and then["volume"]["shape"] == [n] * 3, (soon["volume"], then["volume"])
    import h5py
    # a divergence whose grid was written, from the coarse velocity as well
    with h5py.File(d / "combined_004.hdf5", "w") as f:
        c = np.array([0, 4096, 0, 0, 0, 0], np.uint32)
        f.create_group("Header").attrs.update({"NumPart_ThisFile": c, "NumPart_Total": c, "MassTable": c * 0.01, "Omega0": 0.31, "OmegaLambda": 0.69,
                                               "BoxSize": 50000.0, "Time": 1.0, "Redshift": 0.0, "HubbleParam": 1.0})
    subprocess.run([str(LAMINA), "meanfield", str(d / "ps_output")], check=True, capture_output=True)
    written = {**env, **slow_reads(TMP, "first/ps_output.a_velDivMean", n**3 * 4 / 6e6), "LAMINA_PREVIEW_MIN_BYTES": "1", "LAMINA_NO_MMAP": "1"}
    soon, then = (x["view3d"] for x in dumps(steps(*st, {"set": {"field": "divergence"}, "no_wait": True}, {"sleep": 1500, "no_wait": True, "dump": True},
                                                  {"wait3d": 120000, "dump": True}, env=written, dirs=(d,))))
    assert soon["first"] and soon["busy"] and soon["volume"]["shape"] == [16] * 3 and then["volume"]["shape"] == [n] * 3, (soon["volume"], then["volume"])
    # a range typed for one output holds for the next one's first look and its volume
    e = TMP / "second"
    e.mkdir()
    (vel * np.float32(1.5)).astype(np.float32).tofile(e / "ps_output.a_vel")
    for f in ("a_den", "gui.json"):
        shutil.copy(d / f"ps_output.{f}", e)
    subprocess.run([str(LAMINA), "coarse", str(e / "ps_output"), "--levels", "16"], check=True, capture_output=True)
    slow = {**env, **slow_reads(TMP, "second/ps_output.a_vel", vel.nbytes / 6e6), "LAMINA_PREVIEW_MIN_BYTES": "1"}
    typed = {"set": {"view3d_lo_box": "30", "view3d_hi_box": "90"}}
    for by_hand in ((typed,), ()):
        set_, look, end = (x["view3d"] for x in dumps(steps(*st, {"set": {"field": "velocity"}}, {"wait3d": 120000}, *by_hand, {"wait3d": 60000, "dump": True},
                           {"select": str(e / "ps_output"), "no_wait": True}, {"sleep": 1500, "no_wait": True, "dump": True}, {"wait3d": 120000, "dump": True},
                           env=slow, dirs=(d, e))))
        assert look["first"] and not end["first"] and set_["tf"] == look["tf"] == end["tf"], (by_hand, set_["tf"], look["tf"], end["tf"])
    words.say("3D view, a first look", [f"{x['title']} | {re.sub('[0-9]+%', '#%', x['state'])}" for x in (look, end)])


def t_preset_first():
    """A preset whose velocity takes seconds to read: its density stands there first, without its lines, then all of it;
    another preset and this one again: at once."""
    d = TMP / "slowflow"
    d.mkdir()
    for f in ("a_den", "a_vel", "a_streams", "gui.json"):
        shutil.copy(f"{RUN}.{f}", d / f"ps_output.{f}")
    flow = {"set": {"view3d_preset": "Flow out of voids"}}
    out = steps({"select": str(d / "ps_output")}, {"set": {"voids": True, "void_sigma": SIG}}, {"set": {"view3d_toggle": True}},
                {"wait3d": 120000}, {**flow, "no_wait": True}, {"sleep": 1500, "no_wait": True, "dump": True}, {"wait3d": 120000, "dump": True},
                {"set": {"view3d_preset": "Multi-stream web"}}, {"wait3d": 120000, "dump": True}, {**flow, "dump": True}, {"wait3d": 60000, "dump": True},
                env={"LAMINA_RHI": "none", "LAMINA_NO_PRELOAD": "1", "LAMINA_NO_QUIET_WORK": "1", "LAMINA_NO_RANGE_AHEAD": "1",
                     "LAMINA_NO_MMAP": "1", **slow_reads(TMP, ".a_vel", N**3 * 12 / 6e6)}, dirs=(d,))
    first, whole, other, again, last = (x["view3d"] for x in dumps(out))
    assert first["first"] and first["busy"] and first["built"]["id"] == "flow" and "shapes" not in first["built"], first
    assert first["volume"]["qrange"] == whole["volume"]["qrange"] and first["tf"] == whole["tf"], (first["tf"], whole["tf"])
    assert not whole["first"] and whole["built"]["shapes"][1] > 0 and whole["built"]["bar"], whole["built"]
    assert other["built"]["id"] == "streams" and not again["busy"] and again["built"] == whole["built"] == last["built"], (again["busy"], again.get("built"))
    words.say("3D view, a preset's first picture", [f"{x['title']} | {re.sub('[0-9]+%', '#%', x['state'])}" for x in (first, whole)])


def t_ahead():
    """In the quiet the volume of the map's field is made, so 3D has it at once; with 3D on screen those of the other
    fields are."""
    d = steps({"sleep": 3600}, {"quiet": 60000}, {"set": {"view3d_toggle": True}, "dump": True}, {"wait3d": 120000, "dump": True},
              {"sleep": 2600}, {"quiet": 60000}, {"set": {"field": "velocity"}, "dump": True}, {"wait3d": 60000, "dump": True},
              env={"LAMINA_RHI": "none"})
    q = [x for x in d if "quiet_made" in x]
    made = [[m.split("|")[1] for m in x["quiet_made"] if m.startswith("3d:")] for x in q]
    at_once, first, other, last = (x["view3d"] for x in dumps(d))
    assert set(made[0]) == {"density"}, q[0]          # (asked for again after each search ahead: kept by then)
    assert {"velocity", "streams"} <= set(made[1][len(made[0]):]) and "density" not in made[1][len(made[0]):], q[1]
    for x, y in ((at_once, first), (other, last)):
        assert not x["busy"] and x["volume"]["qrange"] == y["volume"]["qrange"] and x["title"] == y["title"], (x["busy"], x["title"])


def t_shells():
    """Contours on the volume: lit shells of the map's levels on the voids' side (49) -- the density's below the shown
    range, the velocity divergence's above 0 (51), none for the shear (its tick greyed); a close-up draws its void's
    shells from its own minimum, only within its basin (50); the picture changes with them."""
    e = {"LAMINA_RHI": "none"}
    d = steps({"set": {"view3d_toggle": True}}, {"wait3d": 120000},
              {"save3d": {"path": str(TMP / "plain.png"), "side": 300}},
              {"set": {"contours": True}}, {"wait3d": 120000, "dump": True},
              {"save3d": {"path": str(TMP / "shells.png"), "side": 300}}, env=e)
    v = dumps(d)[0]["view3d"]
    sh = v.get("shells")
    assert sh and sh["side"] == "below" and 1 <= len(sh["levels"]) <= 4, v
    lo = v["tf"]["lo"]
    assert all(x < lo for x in sh["levels"]) and sh["levels"] == sorted(sh["levels"], reverse=True), (sh, lo)
    assert len(sh["surface_levels"]) == len(sh["levels"]) and not sh["region"], sh
    assert len(sh["key"]["items"]) == len(sh["levels"]), sh
    assert sh["alpha"][0] < sh["alpha"][-1] or len(sh["alpha"]) == 1, sh["alpha"]
    diff = np.abs(png(TMP / "plain.png") - png(TMP / "shells.png")).mean()
    assert diff > 0.3, f"the shells changed nothing ({diff:.3f})"
    whole = len(sh["levels"])
    # the velocity divergence: shells around its maxima (51); the shear: none
    d = dumps(steps({"set": {"field": "divergence", "contours": True}}, {"set": {"view3d_toggle": True}},
                    {"wait3d": 120000, "dump": True}, {"set": {"field": "shear"}}, {"wait3d": 120000, "dump": True}, env=e))
    dv, sv = d[0]["view3d"], d[1]["view3d"]
    s2 = dv.get("shells")
    assert s2 and s2["side"] == "above" and all(x > 0 for x in s2["values"]), dv
    assert "shells" not in sv, sv["shells"]
    words.say("3D view, contour shells: the key's head", ["density: " + sh["key"]["head"], "divergence: " + s2["key"]["head"]])
    assert d[0]["contours_enabled"] and not d[1]["contours_enabled"], "the tick acts where there are shells only"
    # a close-up: from the void's own minimum, within its basin
    cat = catalogue()
    big = int(np.nanargmax(cat.radius))
    d = dumps(steps({"set": {"voids": True, "void_sigma": SIG, "contours": True}}, {"set": {"view3d_toggle": True}},
                    {"wait3d": 120000}, {"set": {"view3d_void": {"data": big}}},
                    {"wait3d": 120000, "dump": True},
                    # (to and fro before the contours of the first are found)
                    *({"set": {"view3d_lo": k}, "no_wait": True} for k in (800, 900, 800, 900, 800)), {"wait3d": 120000, "dump": True},
                    {"set": {"view3d_void": 0}}, {"wait3d": 120000, "dump": True}, env=e))
    a, moved, b = (x["view3d"] for x in d)
    s3, there = a.get("shells"), moved.get("shells")
    assert there and all(there["edge"] < x < moved["tf"]["lo"] for x in there["levels"]) and moved["tf"]["lo"] != a["tf"]["lo"], (there, moved["tf"])
    assert a["close"] and s3, a
    assert "edge" in s3 and all(x > s3["edge"] for x in s3["levels"]), s3
    assert s3["region"] and 0 < s3["region_blocks"] < np.prod(s3["region_nb"]), s3
    assert not b["close"] and b["shells"] and not b["shells"]["region"], b.get("shells")
    return (f"{whole} density shells (picture diff {diff:.2f}), {len(s2['levels'])} divergence shells, close-up on void "
            f"{big}: {len(s3['levels'])} shells in {s3['region_blocks']} of {int(np.prod(s3['region_nb']))} blocks")


def t_greyed():
    """What does not act on a volume, on the planes, in a close-up: greyed with the reason; back on the map all as before."""
    everything = {"voids": True, "void_sigma": SIG, "crit": True, "contours": True, "flow_mode": "stream", "field": "velocity",
                  "vectors": True, "smooth": 3.0, "thickness": 3}
    d = [outline(x["controls"]) + outline(x["view"]) for x in steps(
        {"set": everything}, {"widgets": True}, {"set": {"view3d_toggle": True}}, {"wait3d": 120000}, {"widgets": True},
        {"set": {"view3d_style": "planes"}}, {"wait3d": 60000}, {"widgets": True},
        {"set": {"view3d_void": {"data": int(np.nanargmax(catalogue().radius))}}}, {"wait3d": 60000}, {"widgets": True},
        {"set": {"view3d_void": 0}}, {"set": {"field": "density", "view3d_style": "volume"}}, {"wait3d": 120000}, {"widgets": True},
        {"set": {"field": "velocity", "view3d_toggle": False}}, {"widgets": True}) if "controls" in x]
    rows = [{} for _ in d]
    for x, r in zip(d, rows):
        for k, line in enumerate(x):
            if "(grey)" in line and "(hidden)" not in line:
                tip = x[k + 1].strip() if k + 1 < len(x) else ""
                if tip != "tip: Once the volume is drawn":       # (the volume's own range, on the map)
                    r[line.strip()] = tip if tip.startswith("tip:") else ""
    before, *shown, after = rows
    assert before == after, set(before.items()) ^ set(after.items())
    words.say("3D view, what does not act on it", [f"{what}: {k} · {tip}" for what, r in zip(
        ("a volume", "planes", "a close-up's planes", "the density's volume"), shown) for k, tip in r.items() if k not in before])


def t_no_box():
    """An output without a box size: the scale bar counts in cells, as the title does."""
    d = TMP / "nobox"
    d.mkdir()
    shutil.copy(f"{RUN}.a_den", d / "ps_output.a_den")
    show = ({"set": {"view3d_style": "planes"}}, {"set": {"view3d_toggle": True}}, {"wait3d": 60000, "dump": True})
    a, b = (dumps(steps({"select": str(r)}, *show, dirs=(d,)))[0]["view3d"] for r in (d / "ps_output", RUN))
    assert (a["unit"], b["unit"]) == ("cells", "Mpc"), (a["unit"], b["unit"])
    words.say("3D view, three planes: without a box, with one", [x["title"] for x in (a, b)])


def t_flat_and_state():
    """A 2D output leaves the 3D view (its button off); the remembered state carries the view's settings."""
    d = steps({"set": {"view3d_toggle": True, "view3d_style": "planes"}}, {"wait3d": 60000},
              {"set": {"view3d_shade": True}}, {"state": True},
              {"select": str(FLAT)}, {"dump": True})
    st = [x for x in d if "state" in x][0]["state"]
    assert st.get("vol3d_shade") is True and st.get("view3d_style") == "planes", st
    v = dumps(d)[-1]["view3d"]
    assert not v["shown"], v
    # the planes ticked, and the volume's range of each field set by hand: there again in the next session, until Reset range
    show = ({"set": {"view3d_toggle": True}}, {"wait3d": 120000})
    d = steps({"set": {"view3d_axis_y": False}}, *show, {"set": {"view3d_lo": 300, "view3d_hi": 700}, "dump": True},
              {"set": {"field": "streams"}}, {"wait3d": 120000}, {"set": {"field": "density"}}, {"wait3d": 120000, "dump": True}, {"state": True})
    st, (set_, back) = d[-1]["state"], [x["view3d"]["tf"] for x in dumps(d)]
    assert st["view3d_planes"] == "xz" and len(st["vol3d_ranges"]) == 1, st
    assert back == set_, (set_, back)
    d = steps({"restore": st}, *show, {"dump": True}, {"state": True}, {"press": "view3d_default"}, {"state": True})
    assert dumps(d)[0]["view3d"]["tf"] == set_, (dumps(d)[0]["view3d"]["tf"], set_)
    states = [x["state"] for x in d if "state" in x]
    assert states[0] == st and states[1]["vol3d_ranges"] == {}, states


if __name__ == "__main__":
    for t in (t_volume, t_gestures, t_pointer, t_range, t_same_range, t_planes, t_computed, t_derivative, t_computed_refused,
              t_change_while_computing, t_save, t_voids, t_run_again, t_open_box, t_back_to_the_map,
              t_first_look, t_preset_first, t_ahead, t_shells, t_greyed, t_no_box,
              t_flat_and_state):
        words.check(t.__name__, t, windows=None)
    raise SystemExit(summary())
