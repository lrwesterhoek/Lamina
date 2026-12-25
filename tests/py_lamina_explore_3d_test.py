"""The Qt app's 3D view in the Explore tab (src/app/explore_3d_ui.cc, view3d_ui.cc; lamina-app --explore-steps), driven
on a made-up 32^3 run in a periodic 50 Mpc box: Show in 3D puts the view in the map's place and back; the volume is
the grid at its own cells, drawn by the GPU's ray-march (choice 46) where there is one and by the CPU's same march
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
from _harness import REPO, Skip, setup, summary

TMP = Path(setup("lamina_explore_3d_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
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


def slow_reads(suffix, mb_s):
    """The environment in which a program reads the files whose names end in 'suffix' at mb_s MB/s."""
    if not sys.platform.startswith("linux") or not shutil.which("cc"):
        raise Skip("slow reads: Linux with a C compiler")
    c, so = TMP / "slow.c", TMP / "slow.so"
    c.write_text("""#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
static pthread_mutex_t disk = PTHREAD_MUTEX_INITIALIZER;
static void wait_for(int fd, ssize_t got) {
    char link[64], path[4096];
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    const ssize_t n = got > 0 ? readlink(link, path, sizeof path) : -1, m = sizeof SUFFIX - 1;
    if (n < m || memcmp(path + n - m, SUFFIX, m)) return;
    pthread_mutex_lock(&disk);
    usleep((useconds_t)(got / MB_S));
    pthread_mutex_unlock(&disk);
}
#define SLOW(name, off) \
    ssize_t name(int fd, void* b, size_t n, off at) { \
        ssize_t (*f)(int, void*, size_t, off) = (ssize_t (*)(int, void*, size_t, off))dlsym(RTLD_NEXT, #name); \
        const ssize_t got = f(fd, b, n, at); \
        wait_for(fd, got); \
        return got; \
    }
SLOW(pread, off_t)
SLOW(pread64, off64_t)
""")
    subprocess.run(["cc", "-shared", "-fPIC", f'-DSUFFIX="{suffix}"', f"-DMB_S={mb_s}", str(c), "-o", str(so), "-ldl",
                    "-lpthread"], check=True, capture_output=True)
    return {"LD_PRELOAD": str(so)}


def dumps(d):
    return [x for x in d if "outputs" in x]


def png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(float)


def t_volume():
    """Show in 3D: the grid's own cells as a volume, the GPU's picture = the CPU's; Shading changes it; back to the map."""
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
    env = {**slow_reads(".a_vel", vel.nbytes / 6e6), "LAMINA_STEP_TIMES": "1", "LAMINA_RHI": "none",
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
    f = {k: TMP / f"save_{k}" for k in ("view.png", "same.png", "named.pdf", "grid.png", "map.png")}
    d = steps({"set": {"view3d_toggle": True}}, {"wait3d": 120000}, {"save_info": True},
              {"save3d": {"path": str(f["view.png"])}}, {"save": {"path": str(f["same.png"])}},
              {"save": {"path": str(f["named.pdf"])}}, {"save_dialog": {"accept": False}},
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
    assert not dlg["accepted"] and not dlg["dialog"], dlg        # (no Save options in 3D: the view is saved as it is)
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
    d = steps({"set": {"view3d_style": "planes", "void_sigma": SIG}}, {"set": {"view3d_toggle": True}},
              {"wait3d": 120000, "dump": True}, {"set": {"voids": True}, "no_wait": True, "dump": True},
              {"set": {"void_depth": -1.0}}, {"wait3d": 120000, "dump": True},
              {"set": {"void_depth": 0.0}}, {"wait3d": 120000, "dump": True})
    v = dumps(d)[3]["view3d"]
    # the list's first line: why there is no void to choose, by the Voids overlay's own state
    words.say("3D view, the list of voids, its first line", [x["view3d"]["void_first"] for x in dumps(d)])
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
    d = dumps(steps(*show, wait, {"set": {"view3d_void": {"data": int(row)}}}, {"press": "view3d_close"}, wait,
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
    big = int(np.argmax(np.asarray(cat["r_v_mpc"] if "r_v_mpc" in cat else cat["r_v"], dtype=float)))
    d = dumps(steps({"set": {"voids": True, "void_sigma": SIG, "contours": True}}, {"set": {"view3d_toggle": True}},
                    {"wait3d": 120000}, {"set": {"view3d_void": {"data": big}}}, {"press": "view3d_close"},
                    {"wait3d": 120000, "dump": True}, {"press": "view3d_back"}, {"wait3d": 120000, "dump": True}, env=e))
    a, b = d[0]["view3d"], d[1]["view3d"]
    s3 = a.get("shells")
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
    d = [outline(x["controls"]) for x in steps(
        {"set": everything}, {"widgets": True}, {"set": {"view3d_toggle": True}}, {"wait3d": 120000}, {"widgets": True},
        {"set": {"view3d_style": "planes"}}, {"wait3d": 60000}, {"widgets": True},
        {"set": {"view3d_void": {"data": 0}}}, {"press": "view3d_close"}, {"wait3d": 60000}, {"widgets": True},
        {"press": "view3d_back"}, {"set": {"field": "density", "view3d_style": "volume"}}, {"wait3d": 120000}, {"widgets": True},
        {"set": {"field": "velocity", "view3d_toggle": False}}, {"widgets": True}) if "controls" in x]
    rows = [{} for _ in d]
    for x, r in zip(d, rows):
        for k, line in enumerate(x):
            if "(grey)" in line and "(hidden)" not in line:
                tip = x[k + 1].strip() if k + 1 < len(x) else ""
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
    try:
        for t in (t_volume, t_planes, t_computed, t_derivative, t_computed_refused,
                  t_change_while_computing, t_save, t_voids, t_run_again, t_open_box, t_shells, t_greyed, t_no_box,
                  t_flat_and_state):
            words.check(t.__name__, t, windows=None)
    finally:
        for _, p in _XVFB:
            p.terminate()
    raise SystemExit(summary())
