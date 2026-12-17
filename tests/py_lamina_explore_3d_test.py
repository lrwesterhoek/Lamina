"""The Qt app's 3D view in the Explore tab (src/app/explore_3d_ui.cc, view3d_ui.cc; lamina-app --explore-steps), driven
on a made-up 32^3 run in a periodic 50 Mpc box: Show in 3D puts the view in the map's place and back; the volume is
the grid at its own cells, drawn by the GPU's ray-march (choice 46) where there is one and by the CPU's same march
otherwise (the two pictures agree); the Shade tick (47) changes the picture; a computed field (the shear from the
velocity: 48) makes a volume; the planes style follows the slice; voids are drawn at every periodic image that reaches
into the box, besides their own place (36), and in a close-up at the image nearest the void looked at; a 2D output
leaves the view; the remembered state has the view's settings.
Usage:  python3 tests/py_lamina_explore_3d_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import sys
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_3d_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N, BOX, SIG = 32, 50.0, 3.2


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
_XVFB = []


def gpu_env():
    """A window system the GPU can draw in: macOS offscreen (Metal), else an X display (Xvfb: Vulkan)."""
    env = {"LC_ALL": "C.UTF-8"}
    if sys.platform in ("darwin", "win32"):     # offscreen: Metal, Direct3D 11
        return dict(env, QT_QPA_PLATFORM="offscreen")
    if os.environ.get("DISPLAY"):
        return dict(env, QT_QPA_PLATFORM="xcb")
    if not shutil.which("Xvfb"):
        return None
    if not _XVFB:
        disp = f":{80 + os.getpid() % 9}"
        _XVFB.append((disp, subprocess.Popen(["Xvfb", disp, "-screen", "0", "1600x1000x24"],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
        time.sleep(1.0)
    return dict(env, DISPLAY=_XVFB[0][0], QT_QPA_PLATFORM="xcb")


def steps(*st, env=None):
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(RUN)}] + list(st)}))
    args = [str(APP), "--root", str(TMP / "none"), "--dir", str(RUN.parent), "--dir", str(FLAT.parent),
            "--explore-steps", str(f)]
    e = {**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "LAMINA_ANALYSIS_CACHE": str(TMP / "cache")}
    e.update(env or {})
    p = subprocess.run(args, capture_output=True, text=True, timeout=900, env=e)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout)
    assert out[0].get("selected"), out[0]
    return out[1:]


def dumps(d):
    return [x for x in d if "outputs" in x]


def png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(float)


def t_volume():
    """Show in 3D: the grid's own cells as a volume, the GPU's picture = the CPU's; Shade changes it; back to the map."""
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
        if name == "gpu" and "has no RHI" in v["drawn_by"]:
            continue                # a Qt before 6.6 (Ubuntu 24.04's 6.4): this build draws on the CPU only
        if (name == "gpu" and not v["settled"] and sys.platform == "win32"
                and "Microsoft Basic Render Driver" in v["drawn_by"]):
            # Windows' software Direct3D (WARP, the CI runner has no GPU) now and then gives no settled frame in
            # 120 s; the GPU's ray-march itself is held to the CPU's in py_lamina_volume3d_test
            warp = f"the GPU half: WARP gave no settled frame (message {v['message']!r}, busy {v['busy']})"
            continue
        assert v["shown"] and v["style"] == "volume" and v["settled"], v
        assert v["volume"]["shape"] == [N] * 3 and v["volume"]["cells"] == [N] * 3, v["volume"]
        assert "3D" in v["title"], v["title"]
        assert v["drawn_by"].startswith(name.upper()), (name, v["drawn_by"], v["gpu_line"])
        assert all(x.get("saved", True) for x in d), d
        p0, p1 = png(TMP / f"{name}.png"), png(TMP / f"{name}_shade.png")
        assert p0.std() > 5, "a flat picture"
        assert np.abs(p0 - p1).mean() > 0.5, "Shade changed nothing"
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
    assert "computed from the velocity" in v["title"], v["title"]


def catalogue():
    pr = subprocess.run([str(LAMINA), "voids", str(RUN) + ".a_den", "--json", "--smooth-mpc", repr(SIG),
                         "--cache-dir", str(TMP / "cache" / "lamina")], capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    res = json.loads(pr.stdout.strip().splitlines()[-1])
    import grids as G
    res["_centres"] = np.asarray(res["centres_mpc"], dtype=np.float64).reshape(-1, 3)
    res["_semi"] = G.drawn_ellipsoids(res)["semi"]
    return res


def t_voids():
    """Voids at their own place and at every periodic image reaching into the box (36); a close-up draws each void at
    its image nearest the one looked at; Whole box goes back."""
    d = steps({"set": {"voids": True, "void_sigma": SIG}}, {"set": {"view3d_style": "planes"}},
              {"set": {"view3d_toggle": True}}, {"wait3d": 120000, "dump": True})
    v = dumps(d)[0]["view3d"]
    cat = catalogue()
    C, semi = cat["_centres"], cat["_semi"]
    places = v["void_places"]
    rows = sorted({p[0] for p in places})
    assert rows and v["void_rows"] == len(rows), v.get("void_rows")
    images = 0
    for row, *xyz in places:
        s = (np.array(xyz) - C[row]) / BOX
        assert np.allclose(s, np.round(s), atol=1e-9) and np.all(np.abs(np.round(s)) <= 1), (row, xyz, C[row])
        if np.any(np.round(s) != 0):
            images += 1
            r = semi[row][0]
            assert np.all(np.array(xyz) + r >= 0) and np.all(np.array(xyz) - r <= BOX), (row, xyz, r)
    for row in rows:                                    # its own place always
        assert any(p[0] == row and np.allclose(p[1:], C[row]) for p in places), row
    # every image that reaches in is drawn
    want = 0
    for row in rows:
        r = semi[row][0]
        for sh in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3):
            if not sh.any():
                continue
            c = C[row] + sh * BOX
            if np.all(c + r >= 0) and np.all(c - r <= BOX):
                want += 1
    assert images == want and images > 0, (images, want)
    # a close-up on a void near a face
    edge = min(rows, key=lambda k: min(np.min(C[k]), np.min(BOX - C[k])))
    d = dumps(steps({"set": {"voids": True, "void_sigma": SIG}}, {"set": {"view3d_style": "planes"}},
                    {"set": {"view3d_toggle": True}}, {"wait3d": 120000},
                    {"set": {"view3d_void": {"data": int(edge)}}}, {"press": "view3d_close"}, {"wait3d": 120000, "dump": True},
                    {"press": "view3d_back"}, {"wait3d": 120000, "dump": True}))
    a, b = d[0]["view3d"], d[1]["view3d"]
    assert a["close"] and a.get("selected") == edge, (a["close"], a.get("selected"))
    lo, hi = np.array(a["window"][0]), np.array(a["window"][1])
    assert np.allclose((lo + hi) / 2, C[edge]), (lo, hi, C[edge])
    for row, *xyz in a["void_places"]:
        assert np.all(np.abs(np.array(xyz) - C[edge]) <= BOX / 2 + 1e-9), (row, xyz)
    assert not b["close"] and np.allclose(b["window"], [[0, 0, 0], [BOX] * 3]), b["window"]
    return f"{len(rows)} voids, {images} periodic images; close-up on void {edge}"


def t_shells():
    """Contours on the volume: lit shells of the map's levels on the voids' side (49) -- the density's below the shown
    range, the velocity divergence's above 0 (51), none for the shear (the bar says why); a close-up draws its void's
    shells from its own minimum, only within its basin (50); the picture changes with them."""
    e = {"LAMINA_RHI": "none"}
    d = steps({"set": {"view3d_toggle": True}}, {"wait3d": 120000},
              {"save3d": {"path": str(TMP / "plain.png"), "side": 300}},
              {"set": {"contours": True}}, {"wait3d": 120000, "dump": True},
              {"save3d": {"path": str(TMP / "shells.png"), "side": 300}}, env=e)
    v = dumps(d)[0]["view3d"]
    sh = v.get("shells")
    assert sh and sh["side"] == "below" and 1 <= len(sh["levels"]) <= 4, v.get("shells", v.get("shells_tooltip"))
    lo = v["tf"]["lo"]
    assert all(x < lo for x in sh["levels"]) and sh["levels"] == sorted(sh["levels"], reverse=True), (sh, lo)
    assert len(sh["surface_levels"]) == len(sh["levels"]) and not sh["region"], sh
    assert sh["key"]["head"].startswith("contour shells, ρ/ρ̄") and len(sh["key"]["items"]) == len(sh["levels"]), sh
    assert "contour shell" in sh["tooltip"], sh["tooltip"]
    assert sh["alpha"][0] < sh["alpha"][-1] or len(sh["alpha"]) == 1, sh["alpha"]
    diff = np.abs(png(TMP / "plain.png") - png(TMP / "shells.png")).mean()
    assert diff > 0.3, f"the shells changed nothing ({diff:.3f})"
    whole = len(sh["levels"])
    # the velocity divergence: shells around its maxima (51); the shear: none, and the bar says why
    d = dumps(steps({"set": {"field": "divergence", "contours": True}}, {"set": {"view3d_toggle": True}},
                    {"wait3d": 120000, "dump": True}, {"set": {"field": "shear"}}, {"wait3d": 120000, "dump": True}, env=e))
    dv, sv = d[0]["view3d"], d[1]["view3d"]
    s2 = dv.get("shells")
    assert s2 and s2["side"] == "above" and all(x > 0 for x in s2["values"]), dv.get("shells", dv.get("shells_tooltip"))
    assert s2["key"]["head"].startswith("contour shells, value"), s2["key"]
    assert "shells" not in sv and "No contour shells" in sv.get("shells_tooltip", ""), sv.get("shells_tooltip")
    # a close-up: from the void's own minimum, within its basin
    cat = catalogue()
    big = int(np.argmax(np.asarray(cat["r_v_mpc"] if "r_v_mpc" in cat else cat["r_v"], dtype=float)))
    d = dumps(steps({"set": {"voids": True, "void_sigma": SIG, "contours": True}}, {"set": {"view3d_toggle": True}},
                    {"wait3d": 120000}, {"set": {"view3d_void": {"data": big}}}, {"press": "view3d_close"},
                    {"wait3d": 120000, "dump": True}, {"press": "view3d_back"}, {"wait3d": 120000, "dump": True}, env=e))
    a, b = d[0]["view3d"], d[1]["view3d"]
    s3 = a.get("shells")
    assert a["close"] and s3, a.get("shells", a.get("shells_tooltip"))
    assert "edge" in s3 and all(x > s3["edge"] for x in s3["levels"]), s3
    assert s3["region"] and 0 < s3["region_blocks"] < np.prod(s3["region_nb"]), s3
    assert not b["close"] and b["shells"] and not b["shells"]["region"], b.get("shells")
    return (f"{whole} density shells (picture diff {diff:.2f}), {len(s2['levels'])} divergence shells, close-up on void "
            f"{big}: {len(s3['levels'])} shells in {s3['region_blocks']} of {int(np.prod(s3['region_nb']))} blocks")


def t_flat_and_state():
    """A 2D output leaves the 3D view (its button off); the remembered state carries the view's settings."""
    d = steps({"set": {"view3d_toggle": True, "view3d_style": "planes"}}, {"wait3d": 60000},
              {"set": {"view3d_shade": True}}, {"state": True},
              {"select": str(FLAT)}, {"dump": True})
    st = [x for x in d if "state" in x][0]["state"]
    assert st.get("vol3d_shade") is True and st.get("view3d_style") == "planes", st
    v = dumps(d)[-1]["view3d"]
    assert not v["shown"], v


if __name__ == "__main__":
    try:
        for t in (t_volume, t_planes, t_computed, t_voids, t_shells, t_flat_and_state):
            check(t.__name__, t)
    finally:
        for _, p in _XVFB:
            p.terminate()
    raise SystemExit(summary())
