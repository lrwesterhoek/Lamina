#!/usr/bin/env python3
"""Explore's preset "Wall in phase space" (src/app/explore_preset_phase.cc, phase_chart.cc, src/analysis/phase_line.cc) with
the real ./PS-DTFE on a wave along x that has folded and two across it that have not, whose streams are known (32^3 particles, a
40 Mpc box, two wavelengths): eight voids, and two flat walls across x:
  * the wall found: its place, its thickness, square to the line; the slice and the part of it shown;
  * the streams along the line: their number, velocities and densities as scipy's Delaunay tessellation of the initial
    positions gives them, to rounding; the void's own motion; the stretches of three streams where the wave folds;
  * the chart under the map, as wide as it; the line dragged; the slice moved; a part of the picture magnified; the
    tessellation gone meanwhile;
  * a saved figure: the numbers in it, the map and the chart in line and alike in the app's drawer and plot_explore_figure.py,
    as PNG, PDF and SVG, in Mpc/h, without margins; the picture as on screen;
  * none puts back the slice, the zoom and the controls; colours changed by hand end it, and the chart goes;
  * why an output cannot have it, and a void without a wall.
Usage:  python3 tests/py_lamina_explore_phase_test.py   (needs make PS-DTFE lamina lamina-app; exit 0 = pass)"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import plain_env
from _harness import REPO, Skip, app_layout, check, setup, summary

TMP = Path(setup("lamina_explore_phase_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
ROOT = TMP / "root"
RUN = ROOT / "WALL-1-Dark" / "snapdir_099" / "ps_output"
BARE = ROOT / "BARE-1-Dark" / "snapdir_099"
CALM = ROOT / "CALM-1-Dark" / "snapdir_099" / "ps_output"          # the same voids, nothing folded yet
N, CELLS, BOX = 32, 64, 40.0
WAVES = BOX / 2                                  # their length
K = 2 * np.pi / WAVES
WAVE = np.array([1.5, 0.8, 0.7])                 # how far each axis' wave has folded (1: the first crossing)
CENTRE = np.array([6.0, 9.0, 11.0])              # a void's; the wall is half a wave further along x
BULK = np.array([120.0, -60.0, 30.0])
PRESET = {"set": {"zoom_preset": "wall_phase_space"}}


# ------------------------------------------------------------------------------------------------- the box
def moved(q):
    return q + WAVE / K * np.sin(K * (q - CENTRE))


def speeds(q):
    return BULK + 90.0 * WAVE / K * np.sin(K * (q - CENTRE))


def grid_along(a, x):
    """The streams that one axis' wave has at the places x: (their number, the sum of their densities)."""
    q = np.linspace(-0.5 * BOX, 1.5 * BOX, 400001)
    p = q + WAVE[a] / K * np.sin(K * (q - CENTRE[a]))
    number, density = np.zeros(len(x), int), np.zeros(len(x))
    for shift in (-BOX, 0.0, BOX):
        for i, at in enumerate(x + shift):
            hit = np.flatnonzero((p[:-1] <= at) != (p[1:] <= at))
            hit = hit[(q[hit] >= 0) & (q[hit] < BOX)]
            number[i] += len(hit)
            density[i] += (1 / np.abs(1 + WAVE[a] * np.cos(K * (q[hit] - CENTRE[a])))).sum()
    return number, density


def build():
    if RUN.with_suffix(".a_den").exists():
        return RUN
    from generate_ps_test_data import write_snapshot
    rng = np.random.default_rng(4)
    q = (np.indices((N, N, N)).reshape(3, -1).T + 0.5) * BOX / N
    q = np.mod(q + rng.uniform(-0.05, 0.05, q.shape) * BOX / N, BOX)
    c = (np.arange(CELLS) + 0.5) * BOX / CELLS
    (nx, dx), (ny, dy), (nz, dz) = (grid_along(a, c) for a in range(3))
    for d in (RUN.parent, BARE, CALM.parent):
        d.mkdir(parents=True)
    for name in ("ps_output", "output"):
        (BARE / f"{name}.gui.json").write_text(json.dumps({"box_mpc": [0, BOX, 0, BOX, 0, BOX], "grid": CELLS}))
    write_snapshot(RUN.parent / "combined_099.hdf5", 1000 * q, 1000 * np.mod(moved(q), BOX), speeds(q), 1000 * BOX, 1.0)
    for root in (RUN, BARE / "ps_output", BARE / "output"):
        np.einsum("i,j,k->ijk", dx, dy, dz).astype(np.float32).tofile(f"{root}.a_den")
        np.zeros((CELLS, CELLS, CELLS, 3), np.float32).tofile(f"{root}.a_vel")
        if root.name == "ps_output":
            np.einsum("i,j,k->ijk", nx, ny, nz).astype(np.float32).tofile(f"{root}.a_streams")
    write_snapshot(CALM.parent / "combined_099.hdf5", 1000 * q, 1000 * q, speeds(q), 1000 * BOX, 1.0)
    (np.einsum("i,j,k->ijk", dx, dy, dz) ** 0.4).astype(np.float32).tofile(f"{CALM}.a_den")
    np.zeros((CELLS, CELLS, CELLS, 3), np.float32).tofile(f"{CALM}.a_vel")
    np.ones((CELLS, CELLS, CELLS), np.float32).tofile(f"{CALM}.a_streams")
    return RUN


def app(*steps, run=None, every=False):
    for b in (LAMINA, APP, REPO / "PS-DTFE"):
        if not b.is_file():
            raise Skip(f"{b} is not built")
    build()
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(run or RUN)}, {"window": [1300, 900]}, *steps]}))
    p = subprocess.run([str(APP), "--root", str(ROOT), "--explore-steps", str(f)], capture_output=True, text=True, timeout=600,
                       env=plain_env(TMP, HOME=TMP / "home", LAMINA_CACHE_DIR=TMP / "cache"))
    assert p.returncode == 0, p.stderr[-2000:]
    return [e for e in json.loads(p.stdout) if every or "outputs" in e]


# ------------------------------------------------------------------------------------------------- the streams, by scipy
_SHEET = []


def sheet():
    """The tetrahedra of the initial positions (with copies across the faces), now: corners, velocities, densities."""
    if _SHEET:
        return _SHEET
    import h5py
    from scipy.spatial import Delaunay
    with h5py.File(RUN.parent / "combined_099.hdf5") as f:
        g = f["PartType1"]
        q, x, v = (g[k][()].astype(np.float64) for k in ("InitialCoordinates", "Coordinates", "Velocities"))
    q, x = q / 1000, x / 1000
    move = (x - q + BOX / 2) % BOX - BOX / 2
    ids = np.arange(len(q))
    for a in range(3):
        low, high = q[:, a] < 4 * BOX / N, q[:, a] > BOX - 4 * BOX / N
        step = BOX * np.eye(3)[a]
        q, ids = np.concatenate([q, q[low] + step, q[high] - step]), np.concatenate([ids, ids[low], ids[high]])
    now = q + move[ids]
    t = Delaunay(q).simplices
    volume = [np.abs(np.linalg.det(p[t][:, 1:] - p[t][:, :1])) / 6 for p in (q, now)]
    star = [np.bincount(t.ravel(), np.repeat(w, 4), len(q)) for w in volume]
    # (a tetrahedron counts once: the copy whose middle lies in the box at first)
    inside = ((q[t].mean(1) >= 0) & (q[t].mean(1) < BOX)).all(1)
    t = t[inside]
    rho = (star[0] / star[1])[t]
    x = now[t]
    _SHEET.extend([x, v[ids][t], rho, x.min(1), x.max(1)])
    return _SHEET


def streams_at(p):
    """Every stream at the point p: its velocity (x y z) and density over the mean, in the order of its velocity along x."""
    x, v, rho, lo, hi = sheet()
    ends = lo.min(0), hi.max(0)
    out = []
    for shift in np.stack(np.meshgrid(*[(-BOX, 0, BOX)] * 3), -1).reshape(-1, 3):
        c = p + shift
        if (c < ends[0]).any() or (c > ends[1]).any():
            continue
        near = np.flatnonzero((lo[:, 0] <= c[0]) & (hi[:, 0] >= c[0]))
        near = near[((lo[near] <= c) & (hi[near] >= c)).all(1)]
        if not len(near):
            continue
        m = np.concatenate([np.ones((len(near), 1, 4)), x[near].transpose(0, 2, 1)], 1)
        share = np.linalg.solve(m, np.tile(np.r_[1.0, c], (len(m), 1))[..., None])[..., 0]
        for w, vel, r in zip(share, v[near], rho[near]):
            if (w > -1e-12).all():
                out.append((*(w @ vel), w @ r))
    return np.array(sorted(out)).reshape(-1, 4)


def compare_streams(ph, every):
    """The chart's dots at every 'every'-th place on its line against streams_at."""
    along, axis = ph["wall"]["along"], ph["wall"]["axis"]
    x, v, rho = (np.array(ph[k]) for k in ("x", "v", "density"))
    seen = 0
    for at, number in ph["streams"][::every]:
        p = np.empty(3)
        p[along], p[axis], p[3 - along - axis] = at, ph["position"], ph["y"]
        mine = streams_at(p)
        k = np.flatnonzero(x == at)
        k = k[np.argsort(v[k])]
        mine = mine[np.argsort(mine[:, along])]
        assert len(mine) == number == len(k), (at, number, len(k), len(mine))
        assert np.allclose(v[k] + ph["motion"][along], mine[:, along], atol=2e-4, rtol=0), (at, v[k], mine)
        assert np.allclose(rho[k], mine[:, 3], rtol=2e-4), (at, rho[k], mine)
        seen += len(k)
    return seen


# ------------------------------------------------------------------------------------------------- the checks
_KEPT = {}


def first():
    """The preset chosen on the box, a figure saved, the line dragged, the slice moved, magnified; none."""
    if not _KEPT:
        bundle = TMP / "bundle"
        bundle.mkdir(exist_ok=True)
        before, on = app({"set": {"axis": 1, "index": 9}}, {"dump": True}, PRESET, {"dump": True},
                         {"save_bundle": {"dir": str(bundle), "options": {}}}, {"save": {"path": str(TMP / "screen.png"), "how": "screen"}},
                         *({"save": {"path": str(TMP / f"figure.{e}")}} for e in ("png", "pdf", "svg")), {"save_info": True})[:2]
        _KEPT.update(before=before, on=on, bundle=bundle)
    return _KEPT


def turns(near):
    """Where the wave along x turns back: the two edges of the wall near this place."""
    t = np.arccos(-1 / WAVE[0])
    half = (t + WAVE[0] * np.sin(t)) / K - WAVES / 2
    mid = CENTRE[0] + WAVES / 2
    mid += WAVES * round((near - mid) / WAVES)
    return mid - half, mid + half


def t_wall():
    d = first()["on"]
    ph, w = d["phase"], d["phase"]["wall"]
    lo, hi = turns(w["at"][0])
    assert d["presets"]["on"] == "wall_phase_space" and ph["shown"] and not ph["busy"], (d["presets"]["on"], ph["words"])
    assert w["along"] == 0 and w["angle"] > 88 and abs(w["normal"][0]) > 0.999, w
    assert abs(w["at"][0] - (lo + hi) / 2) < BOX / CELLS and abs(w["thick"] - (hi - lo)) < 1.5 * BOX / CELLS, (w, lo, hi)
    off = (np.array(ph["centre"]) - CENTRE + WAVES / 2) % WAVES - WAVES / 2
    assert np.abs(off).max() < 1.5 * BOX / CELLS, ph["centre"]
    assert abs(ph["spacing"] - BOX / N) < 1e-9 and d["map"]["field"] == "streams" and "point values" in d["title"], (ph["spacing"], d["title"])
    a, b = ph["ends"]
    assert a < lo - (hi - lo) and b > hi + (hi - lo) and a >= 0 and b <= BOX, (a, b)


check("the wall found: its place and thickness, square to the line, in the middle of the close-up", t_wall)


def t_streams():
    ph = first()["on"]["phase"]
    assert 1600 <= len(ph["streams"]) <= 4000 and sum(n for _, n in ph["streams"]) == len(ph["x"]), len(ph["streams"])
    seen = compare_streams(ph, 9)
    assert seen > 200, seen
    # the void's own motion: the matter's within half its radius, and in the wall the known turns
    x = np.stack(np.meshgrid(*[np.linspace(-1, 1, 11)] * 3), -1).reshape(-1, 3)
    x = np.array(ph["centre"]) + x[(x ** 2).sum(1) <= 1] * ph["radius"] / 2
    s = [streams_at(p) for p in x]
    mean = np.mean([(a[:, 3:] * a[:, :3]).sum(0) / a[:, 3].sum() for a in s], 0)
    assert np.abs(mean - ph["motion"]).max() < 1.5, (mean, ph["motion"])
    lo, hi = turns(ph["wall"]["at"][0])
    wide = [b for b in ph["folded"] if b[1] - b[0] > 0.5]
    assert len(wide) == 1 and abs(wide[0][0] - lo) < 0.25 * BOX / N and abs(wide[0][1] - hi) < 0.25 * BOX / N, (ph["folded"], lo, hi)
    number = [n for _, n in ph["streams"]]
    assert set(number) == {1, 3} and number.count(3) > 200, number.count(3)


check("every stream on the line: number, velocity and density as scipy's tessellation gives them; the void's motion; the folds", t_streams)


def in_line(im, map_row, chart_row):
    """The columns of a picture (rows as shares of its height): the wall in the map stands over the grey in the chart."""
    row = im[int(im.shape[0] * chart_row)]
    grey = np.flatnonzero(np.abs(row - [228, 228, 231]).max(1) < 3)
    grey = grey[grey > 0.2 * im.shape[1]]            # (right of the numbers' own greys)
    row = im[int(im.shape[0] * map_row)]
    blue = np.flatnonzero(np.abs(row - [43, 76, 140]).max(1) < 12)
    assert len(grey) > 30 and abs(grey.min() - blue.min()) <= 3 and abs(grey.max() - blue.max()) <= 3, [(c.min(), c.max()) if len(c) else None for c in (grey, blue)]


def t_chart():
    d = first()["on"]
    left, top, wide, high = d["phase"]["plot"]
    assert wide > 300 and high > 120, d["phase"]["plot"]
    v = np.array(d["phase"]["v"])
    lo, hi = d["phase"]["speeds"]
    assert lo < min(0, v.min()) and hi > max(0, v.max()), (lo, hi)
    rho = np.log10(d["phase"]["density"])
    a, b = d["phase"]["range"]
    assert (2 * np.array([a, b])).round(9).tolist() == [round(2 * a), round(2 * b)] and np.mean((rho >= a) & (rho <= b)) > 0.98, (a, b)
    from PIL import Image
    # as on screen: the grey under the blue of the wall
    in_line(np.asarray(Image.open(TMP / "screen.png").convert("RGB")).astype(int), 0.25, 0.7)


check("the chart: as wide as the map, zero and every stream in it, grey where the map shows the wall", t_chart)


def draw(folder, out, *, native):
    if native:
        p = subprocess.run([str(APP), "--draw-figure", str(folder), str(out)], capture_output=True, text=True, timeout=300, env=plain_env(TMP, HOME=TMP / "home"))
    else:
        p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_explore_figure.py"), str(folder), str(out)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def t_figure():
    from PIL import Image
    k = first()
    ph, folder = k["on"]["phase"], k["bundle"]
    b = json.loads((folder / "figure.json").read_text())
    for name, key in (("phase_x", "x"), ("phase_v", "v"), ("phase_density", "density")):
        assert np.array_equal(np.load(folder / f"{name}.npy").ravel(), np.array(ph[key])), name
    assert b["title"].startswith("Wall in phase space · ") and "\n" not in b["title"], b["title"]
    assert b["phase"]["speeds"] == ph["speeds"] and b["phase"]["folded"] == ph["folded"] and b["phase"]["spacing"] == ph["spacing"]
    pictures = {}
    for name, opts in (("plain", {}), ("little h", {"unit": "mpc_h", "font_scale": 1.3, "width": 4.0}), ("no bars", {"colorbar": False, "title": False})):
        (folder / "figure.json").write_text(json.dumps({**b, "options": {**b["options"], **opts}}))
        two = []
        for native in (True, False):
            out = TMP / f"drawn_{name.replace(' ', '_')}_{native}.png"
            assert not draw(folder, out, native=native)["note"], name             # (Mpc/h: the box has its h)
            two.append(Image.open(out).convert("RGB"))
        w, h = two[0].size
        assert abs(two[1].size[0] / w - 1) < 0.04 and abs(two[1].size[1] / h - 1) < 0.04, (name, two[0].size, two[1].size)
        small = [np.asarray(t.resize((w // 8, h // 8), Image.BOX)).astype(float) for t in two]
        assert np.mean(np.abs(small[0] - small[1])) < (12 if app_layout() else 24), (name, np.mean(np.abs(small[0] - small[1])))
        pictures[name] = [np.asarray(t).astype(int) for t in two]
    # in each drawer's picture the grey stands right under the wall
    for name in pictures:
        for im in pictures[name]:
            in_line(im, 0.2, 0.72)
    # without margins: the map alone, and it says so
    (folder / "figure.json").write_text(json.dumps({**b, "options": {**b["options"], "margins": "none"}}))
    assert [draw(folder, TMP / "bare.png", native=n)["note"] for n in (True, False)] == ["the map alone"] * 2
    (folder / "figure.json").write_text(json.dumps(b))
    assert all((TMP / f"figure.{e}").stat().st_size > 5000 for e in ("png", "pdf", "svg"))
    assert (TMP / "figure.pdf").read_bytes()[:4] == b"%PDF" and "<svg" in (TMP / "figure.svg").read_text()[:2000]


check("a saved figure: the chart's numbers, the map and the chart in line, alike in both drawers; PNG, PDF, SVG", t_figure)


def drag(by, start=0.0):
    """The line taken 'start' px from its first place and moved by so many: the steps with the button held, and let go."""
    left, _, wide, _ = first()["on"]["phase"]["plot"]
    y = 6 + 0.25 * wide + start                     # (the line, in the canvas: half way up a picture half as high as wide)
    at = left + wide / 2 - 9
    return {"gesture": {"on": "map", "mouse": [["press", at, y], ["move", at, y + by / 2], ["move", at, y + by]]}}, \
           {"gesture": {"on": "map", "mouse": [["move", at, y + by], ["release", at, y + by]]}}


def t_moves():
    ph0 = first()["on"]["phase"]
    left, top, wide, high = ph0["plot"]
    a, b = ph0["ends"]
    down, up = drag(-60)
    _, on, held, let_go, slid, big, none = app({"set": {"axis": 1, "index": 9}}, {"dump": True}, PRESET, {"dump": True}, down, {"dump": True}, up, {"dump": True},
                                               {"set": {"index": 30}}, {"dump": True}, {"zoom_view": 2.0}, {"dump": True},
                                               {"set": {"zoom_preset": ""}}, {"dump": True})
    want = on["phase"]["y"] + 60 * (b - a) / wide
    for d, points in ((held, 700), (let_go, 1600)):
        assert abs(d["phase"]["y"] - want) < 0.02 and len(d["phase"]["streams"]) >= points and not d["phase"]["busy"], (d["phase"]["y"], want, len(d["phase"]["streams"]))
        assert d["phase"]["motion"] == on["phase"]["motion"]
        assert compare_streams(d["phase"], 40) > 20
    assert slid["phase"]["position"] == (30 + 0.5) * BOX / CELLS and slid["phase"]["y"] == let_go["phase"]["y"]
    assert compare_streams(slid["phase"], 40) > 20
    e = big["phase"]["ends"]
    assert abs((e[1] - e[0]) / (b - a) - 0.5) < 0.02 and compare_streams(big["phase"], 40) > 20, e
    assert min(big["phase"]["x"]) >= e[0] and max(big["phase"]["x"]) <= e[1]
    before = first()["before"]
    assert none["phase"] is None and none["presets"]["on"] is None
    keys = ("field", "axis", "index", "thickness", "cmap", "log", "range_mode", "lo", "hi", "w", "h")
    assert none["title"] == before["title"] and [none["map"][k] for k in keys] == [before["map"][k] for k in keys], (none["title"], before["title"])
    assert none["zoom"]["steps"] == [] and none["voids"]["ticked"] is False, none["zoom"]


check("the line dragged, the slice moved, a part magnified: the chart follows; none puts the slice and the zoom back", t_moves)


def t_unloaded():
    """The tessellation unloaded, and its program ended from outside: the chart keeps the streams of its own line, and has
    none of another; the button brings them."""
    import threading
    away, back, wait = [*drag(-60)], [*drag(60, -60)], {"sleep": 500}
    on, off, moved, again, wide, loaded = app(PRESET, {"dump": True}, {"press": "server_button"}, {"dump": True}, *away, {"dump": True}, *back, {"dump": True},
                                              {"press": "step_whole"}, {"dump": True}, {"press": "answer_button"}, {"wait_server": True}, {"dump": True})
    words = "The velocities need the tessellation"
    assert off["server"]["phase"] == "stopped" and off["phase"]["x"] == on["phase"]["x"], off["server"]
    assert "x" not in moved["phase"] and moved["phase"]["words"] == words and moved["server"]["answer_button"], (moved["phase"], moved["server"])
    assert abs(again["phase"]["y"] - on["phase"]["y"]) < 1e-6 and again["phase"]["x"] == on["phase"]["x"], again["phase"]["y"]
    assert "x" not in wide["phase"] and wide["phase"]["words"] == words, wide["phase"]["words"]
    assert loaded["phase"]["ends"] == [0, BOX] and compare_streams(loaded["phase"], 40) > 20, loaded["phase"]["ends"]
    if sys.platform == "win32" or not shutil.which("pgrep"):
        return
    mark, kills, over = TMP / "loaded.png", [], threading.Event()
    mark.unlink(missing_ok=True)

    def kill():
        while not over.wait(0.05):
            if mark.exists():
                for pid in subprocess.run(["pgrep", "-f", str(ROOT) + ".*--serve"], capture_output=True, text=True).stdout.split():
                    kills.append(subprocess.run(["kill", "-9", pid]).returncode)
                return
    t = threading.Thread(target=kill)
    t.start()
    try:
        d = app(PRESET, {"save": {"path": str(mark)}}, {"sleep": 3000}, *away, wait, {"dump": True})[0]
    finally:
        over.set()
        t.join()
    assert kills == [0] and "x" not in d["phase"] and d["phase"]["words"] == words, (kills, d["phase"]["words"])
    assert "Reading the streams failed: load the tessellation again" in d["server"]["answer"], d["server"]


check("no tessellation any more: no chart of another line, and what to do", t_unloaded)


def t_closing():
    own = ({"set": {"axis": 1, "index": 9}}, {"set": {"cmap": "viridis", "thickness": 2}}, {"state": 1, "dump": True})
    was, on, none = app(*own, PRESET, {"state": 1, "dump": True}, {"set": {"zoom_preset": ""}}, {"state": 1, "dump": True})
    assert on["phase"]["shown"]
    for d in (on, none):                              # (a zoom is not kept: the controls as they were before the preset)
        other = {k: (v, d["state"].get(k)) for k, v in was["state"].items() if k not in ("page", "tessellation") and d["state"].get(k) != v}
        assert not other, other
    assert none["line"]["steps"] == [] and none["kept_zoom"] is None, (none["line"]["steps"], none["kept_zoom"])
    # (a part evaluated by the user: the outputs read again while the preset is on, and none from the figure grid)
    part = ({"zoom_view": 2.0}, {"set": {"zoom_kind_point": True, "zoom_res": 64}}, {"press": "zoom_run"}, {"dump": True})
    off, look = {"set": {"zoom_preset": ""}}, {"dump": True}
    was, *after = app(*own[:2], *part, PRESET, {"refresh": True}, off, look, PRESET, {"set": {"view": "grid"}}, off, {"set": {"view": "map"}}, look)
    assert was["line"]["steps"][-1].startswith("points") and was["zoom"]["shown"], was["line"]["steps"]
    for d in after:
        assert d["line"]["steps"] == was["line"]["steps"], (was["line"]["steps"], d["line"]["steps"])
        assert d["zoom"]["view"] == was["zoom"]["view"], d["zoom"]["view"]
        assert d["zoom"]["shown"] and all(d["zoom"]["shown"][k] == v for k, v in was["zoom"]["shown"].items() if k != "memo"), d["zoom"]["shown"]


check("the window closed with it, and none: what the user had set", t_closing)


def t_ends():
    on, off, again = app(PRESET, {"dump": True}, {"set": {"cmap": "viridis"}}, {"dump": True}, PRESET, {"set": {"view": "grid"}}, {"dump": True})
    assert on["phase"]["shown"] and off["phase"] is None and off["presets"]["on"] is None and off["map"]["cmap"] == "viridis", off["presets"]["on"]
    assert again["phase"] is None or not again["phase"]["shown"], again["phase"]


check("other colours by hand end the preset; the figure grid has no chart", t_ends)


def t_why():
    said = {}
    for name, root in (("streams", BARE / "output"), ("snapshot", BARE / "ps_output")):
        d = app({"dump": True}, run=root)[-1]
        said[name] = next(t for i, t, on in d["presets"]["zoom"] if i == "wall_phase_space" and not on)
    assert said == {"streams": "Wall in phase space (needs PS-DTFE's streams)", "snapshot": "Wall in phase space (needs the snapshot)"}, said


check("why an output cannot have it: no streams, no snapshot", t_why)


def t_stepped_away():
    """An output without the snapshot is shown while the wall is: the colours, thickness, slice and zoom are the user's again."""
    own = ({"set": {"field": "density", "axis": 1}}, {"set": {"index": 9}}, {"set": {"cmap": "viridis", "thickness": 2}}, {"zoom_view": 2.0})
    there, look = {"select": str(BARE / "ps_output")}, {"state": 1, "dump": True}
    without, on, bare, back = app(*own, there, look, {"select": str(RUN)}, PRESET, look, there, look, {"select": str(RUN)}, look)
    assert on["phase"]["shown"] and bare["presets"]["on"] is None and bare["phase"] is None, (on["phase"], bare["presets"]["on"])
    for d, but in ((bare, ()), (back, ("root",))):
        other = {k: (v, d["state"].get(k)) for k, v in without["state"].items() if k not in ("page", "tessellation", *but) and d["state"].get(k) != v}
        assert not other and d["line"]["steps"] == without["line"]["steps"], (other, d["line"]["steps"], without["line"]["steps"])


check("on to an output without the snapshot: what the user had set", t_stepped_away)


def t_no_wall():
    """No wall around the void: the status bar says so, until there is one, and not after none."""
    look, none = {"dump": True}, {"set": {"zoom_preset": ""}}
    on, calm, back, calm_2, off = app(PRESET, look, {"select": str(CALM)}, look, {"select": str(RUN)}, look, {"select": str(CALM)}, look, none, look)
    said = [d["status_bar"].startswith("Wall in phase space: ") for d in (on, calm, back, calm_2, off)]
    assert said == [False, True, False, True, False], [d["status_bar"] for d in (on, calm, back, calm_2, off)]
    assert calm["status_bar"] == "Wall in phase space: no wall found around this void" and back["phase"]["shown"] and back["line"]["steps"], calm["status_bar"]


check("no wall found: said while it is so", t_no_wall)

raise SystemExit(summary())
