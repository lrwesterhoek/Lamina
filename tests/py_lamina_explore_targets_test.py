"""Explore's two zoom presets (src/analysis/void_targets.cc, src/app/explore_preset_zooms.cc) on a small box made here:
  * Lowest wall between voids: the walls, their order, slice, angle and window from the table of 'lamina void-tree' with
    numpy; each wall's ratio on the grid itself, smoothed with numpy's FFT; the marks, the title and the line over the map,
    in a saved figure too; the buttons, another void chosen, another view, 'none' (all as before the preset);
  * Box, void, wall, fold: the largest patch of 2 to 6 streams inside the void's circle and the densest place of its edge
    with scipy, the four squares one inside the other, the streams' colours, the circle, the panels' names, saved; a void
    without a wall, another void clicked, a square moved by hand, 'none' with the nested zoom as it was;
  * why a run has neither: 2D, no streams.
Usage:  python3 tests/py_lamina_explore_targets_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_targets_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
N, BOX = 64, 60.0
H, SIGMA, NP = BOX / N, 10 * BOX / 512, 96          # Mpc: a cell, the void catalogue's smoothing; particles a side
MAIN = np.array([42.0, 40.0, 38.0])                  # the void with folded walls inside, 9 Mpc wide
DIPS = [(*MAIN, 3.4, 3.0), (18, 20, 20, 2.2, 2.6), (26, 20.5, 21, 2.2, 2.4), (15, 44, 14, 2.6, 2.6), (15.5, 52, 15, 2.6, 2.2),
        (57, 12, 40, 2.4, 2.6), (3.5, 12, 40, 2.4, 2.5), (44, 12, 10, 2.2, 2.4), (47, 15.5, 14, 2.2, 2.2), (40, 14, 48, 2.0, 0.6)]
CENTRE, WALL = (127, 208, 255), (170, 255, 102)      # the marks' colours


def near(d):
    return (np.asarray(d) + BOX / 2) % BOX - BOX / 2


def folder(name, den, streams=None, dim=3, snapshot=False, corner=0.0):
    d = TMP / "data" / name / "snapdir_000"
    d.mkdir(parents=True, exist_ok=True)
    root = d / "ps_output"
    root.with_name("ps_output.a_den").write_bytes(den.astype(np.float32).tobytes())
    if streams is not None:
        root.with_name("ps_output.a_streams").write_bytes(streams.astype(np.float32).tobytes())
    root.with_name("ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [corner, corner + BOX] * dim, "redshift": 0.0}))
    if snapshot:                                     # (its header alone: how many particles there are)
        import h5py
        with h5py.File(d / "combined_000.hdf5", "w") as f:
            h = f.create_group("Header").attrs
            h["BoxSize"], h["Redshift"], h["HubbleParam"], h["Time"], h["HFreeUnits"] = BOX * 1000, 0.0, 0.7, 1.0, 0.7
            h["Omega0"], h["OmegaLambda"], h["MassTable"] = 0.3, 0.7, np.array([0, 0.5, 0, 0, 0, 0])
            h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, NP ** 3, 0, 0, 0, 0], np.int64)
    return root


def build():
    """Pairs of round voids at various distances in a slightly uneven matter; one void with a folded wedge, a small folded
    patch and a bundle of many streams (no wall) inside."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(4)
    c = (np.indices((N, N, N)) + 0.5) * H
    g = gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    ln = 0.25 * g / g.std()
    for x, y, z, r, deep in DIPS:
        ln -= deep * np.exp(-0.5 * sum(near(c[k] - p) ** 2 for k, p in enumerate((x, y, z))) / r ** 2)
    x, y, z = (near(c[k] - MAIN[k]) for k in range(3))
    streams = np.ones((N, N, N))
    wedge = (np.abs(x - 3) < 0.5 + 0.18 * (y + 7)) & (y > -7) & (y < 6)        # widest near y = 6
    streams[wedge] = 3
    streams[(np.abs(x + 4) < 1) & (np.abs(y) < 1.5)] = 5
    streams[(np.abs(x) < 2) & (np.abs(y + 3) < 2) & ~wedge] = 9
    ln[wedge] += 1.0
    ln += 1.5 * np.exp(-0.5 * ((x - 1.5) ** 2 + (y - 3) ** 2) / 1.0)          # the densest place at the wedge's edge
    return np.exp(ln), streams


RHO, STREAMS = build()
ROOT = folder("Pairs-Dark", RHO, STREAMS, snapshot=True)
BARE = folder("Bare-Dark", np.roll(RHO, 7, 0))
FLAT = folder("Flat-Dark", RHO[0], STREAMS[0], dim=2)
CORNER = -25.0
SHIFTED = folder("Shifted-Dark", RHO, snapshot=True, corner=CORNER)      # the same box, that does not begin at 0


def lamina(*args):
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")
    p = subprocess.run([str(LAMINA), *map(str, args)], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


def steps(*st, root=ROOT):
    """The app on that output, its answer to each step; pictures as {"grab": name} in TMP."""
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")
    f = TMP / "steps.json"
    st = [dict(s, grab=str(TMP / s["grab"])) if "grab" in s else s for s in st]
    f.write_text(json.dumps({"steps": [{"window": [1500, 950]}, {"tab": 5}, {"select": str(root)}, *st]}))
    p = subprocess.run([str(APP), "--root", str(TMP / "data"), "--explore-steps", str(f)], capture_output=True, text=True, timeout=900,
                       env=plain_env(TMP, LAMINA_REPO=REPO, LAMINA_ANALYSIS_CACHE=TMP / "cache"))
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout[p.stdout.index("["):])
    assert all(x["selected"] for x in out if "selected" in x), out[2]
    return out


def dumps(out):
    d = [x for x in out if "outputs" in x]
    for x in d:
        x["zooms"] = x["presets"]["zooms"]
        x["on"] = x["presets"]["on"]
    return d


def pick(pid):
    return {"set": {"zoom_preset": pid or 0}}


# ------------------------------------------------------------------------------------------------- the walls
def smoothed(rho, sigma):
    k = 2 * np.pi * np.fft.fftfreq(N, H)
    kz = 2 * np.pi * np.fft.rfftfreq(N, H)
    w = np.exp(-0.5 * sigma ** 2 * (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz ** 2))
    return np.fft.irfftn(np.fft.rfftn(rho / rho.mean()) * w, rho.shape, axes=(0, 1, 2))


def table(root, sigma=SIGMA):
    import h5py
    out = TMP / f"{root.parent.parent.name}.{sigma:g}.tree.h5"
    if not out.exists():
        lamina("void-tree", root, "--box-mpc", BOX, "--smooth-mpc", sigma, "-o", out)
    with h5py.File(out, "r") as f:
        t = {k: f[k][()] for k in ("delta", "ratio", "above_noise", "across", "beside", "radius_mpc", "pos_mpc", "wall_pos_mpc")}
        assert abs(float(f.attrs["sigma_mpc"]) - sigma) < 1e-9, dict(f.attrs)
    return t


def walls(t, sigma=SIGMA):
    """The list the app goes through, lowest first: (ratio, the void, the one behind its wall, axis, angle, the three places)."""
    d = t["delta"]
    deep = np.sort(d[d < 0])
    real = (d < 0) & (d <= 0.5 * deep[len(deep) // 2]) & (np.isnan(t["above_noise"]) | (t["above_noise"] >= 3))
    out = []
    for v in np.where(real)[0]:
        u = t["across"][v]
        if u < 0 or u == v or t["beside"][v] != v or not real[u] or not np.isfinite(t["ratio"][v]):
            continue
        w = t["wall_pos_mpc"][v]
        a, b = (w + near(t["pos_mpc"][i] - w) for i in (v, u))
        best = None
        for x in range(3):
            o = [k for k in range(3) if k != x]
            whole = all(0 <= p[k] <= BOX for p in (a, b) for k in o)
            well = all(abs(p[x] - w[x]) <= 0.7 * t["radius_mpc"][i] for p, i in ((a, v), (b, u)))
            if whole and well and min(np.hypot(*(a - w)[o]), np.hypot(*(b - w)[o])) >= sigma:
                off = max(abs(a[x] - w[x]), abs(b[x] - w[x]))
                best = min(best or (off, x), (off, x))
        if best is None:
            continue
        x = best[1]
        angle = np.degrees(np.arcsin(abs(b[x] - a[x]) / np.linalg.norm(b - a)))
        if angle <= 45:
            out.append((t["ratio"][v], int(v), int(u), x, angle, a, w, b))
    return sorted(out, key=lambda r: r[0])


def window(row):
    """The part of the slice shown: 2.75 times the distance of the centres, around all three places, inside the box."""
    _, _, _, x, _, a, w, b = row
    o = [k for k in range(3) if k != x]
    p = np.array([a, w, b])[:, o]
    width = min(BOX, max(2.75 * np.linalg.norm(b - a), *(1.4 * np.ptp(p, axis=0))))
    lo = np.clip((p.min(0) + p.max(0)) / 2 - width / 2, 0, BOX - width)
    return np.array([lo[0], lo[0] + width, lo[1], lo[1] + width])


def same_wall(d, rows, k, sigma=SIGMA):
    got, want = d["zooms"]["wall"], rows[k]
    assert d["on"] == "lowest_wall" and not d["presets"]["waiting"] and d["zooms"]["line"] == f"{k + 1} of {len(rows)}", d["zooms"]
    assert (got["at"], got["row"], got["other"], got["axis"]) == (k, *want[1:4]), (got, want)
    assert abs(got["ratio"] / want[0] - 1) < 1e-9 and abs(got["angle"] - want[4]) < 1e-6, (got, want)
    for name, p in zip(("from", "wall", "to"), want[5:]):
        assert np.allclose(got[name], p, atol=1e-9), (name, got, want)
    m = d["map"]
    assert (m["field"], m["cmap"], m["log"], m["thickness"], m["range_mode"]) == ("density", "magma", True, 1, "zoom"), [m[k] for k in ("field", "cmap", "log", "thickness", "range_mode")]
    assert (m["axis"], m["index"]) == (want[3], int(want[6][want[3]] / H)), (m["axis"], m["index"], want)
    at = d["zoom"]["steps"][-1]["at"]                # x0, y0, x1, y1 from the top
    shown = np.array([at[0], at[2], 1 - at[3], 1 - at[1]]) * BOX
    assert len(d["zoom"]["steps"]) == 1 and np.abs(shown - window(want)).max() < 1.01 * H, (shown, window(want))
    assert f"wall: {want[0]:.3g} × centre, smoothed {sigma:.2g} Mpc" in d["title"], d["title"]
    side = d["void_chosen"]["line"]
    assert (f"line of centres {want[4]:.0f}° out of the slice" in side) == (want[4] > 20), (side, want[4])


def t_walls():
    """The list is the table's, lowest first; each ratio is the smoothed grid's own; the buttons go through it."""
    rows, s = walls(table(ROOT)), smoothed(RHO, SIGMA)
    cell = lambda p: tuple(np.floor(np.asarray(p) / H).astype(int) % N)                                     # noqa: E731
    assert len(rows) >= 4 and rows[0][0] > 1, rows
    for r, *_, a, w, b in rows:
        assert abs(s[cell(w)] / s[cell(a)] / r - 1) < 0.01 and s[cell(b)] <= s[cell(w)], (r, s[cell(a)], s[cell(w)], s[cell(b)])
    # two of the pairs made here, their walls between them; the one across the box's edge is in no slice
    for i, j, there in ((1, 2, True), (3, 4, True), (5, 6, False)):
        ends = np.array(DIPS[i][:3]), np.array(DIPS[j][:3])
        found = [r for r in rows if any(all(np.linalg.norm(near(p - q)) < 2.5 for p, q in zip((r[5], r[7]), e)) for e in (ends, ends[::-1]))]
        assert bool(found) == there, (ends, found)
        for r in found:
            assert np.linalg.norm(near(r[6] - np.mean(ends, 0))) < 3, (ends, r)
    d = dumps(steps(pick("lowest_wall"), {"dump": True}, {"grab": "wall.png"}, {"press": "wall_next"}, {"press": "wall_next"}, {"dump": True},
                    {"press": "wall_previous"}, {"dump": True}, *[{"press": "wall_next"}] * (len(rows) + 1), {"dump": True},
                    pick(0), {**pick("lowest_wall"), "no_wait": True, "dump": True}, {"dump": True}))
    for x, k in zip(d[:4] + d[5:], (0, 2, 1, len(rows) - 1, 0)):
        same_wall(x, rows, k)
    # (the kept table is not read by the window's thread, which would wait for whoever reads a grid)
    assert d[4]["presets"]["waiting"] and d[4]["zooms"]["line"] == "Reading the walls between the voids…", d[4]["zooms"]
    # (the marks on the screen: the two centres and the wall)
    from PIL import Image
    a = np.asarray(Image.open(TMP / "wall.png").convert("RGB")).astype(int)
    assert (np.abs(a - CENTRE).sum(-1) < 6).sum() > 20
    green = (a[..., 1] - a[..., 2] > 90) & (a[..., 1] - a[..., 0] > 45)       # (nothing else is; the cross's thin lines mix with the map)
    assert green.sum() > 40, green.sum()


def t_walls_undone():
    """'none': the slice, the zoom, the range and the colours of before; a control the picture needs ends the preset."""
    first = {"set": {"axis": 2, "index": 40, "cmap": "viridis", "thickness": 3}}
    out = steps(first, {"drag": [10, 10, 40, 40]}, {"dump": True}, pick("lowest_wall"), {"press": "wall_next"}, {"dump": True}, pick(0), {"dump": True},
                {"press": "step_whole"}, pick("lowest_wall"), {"set": {"field": "streams"}}, {"dump": True},
                {"set": {"field": "density"}}, pick("lowest_wall"), {"press": "view_nested"}, {"dump": True}, {"press": "view_map"}, {"dump": True},
                pick(0), {"dump": True})
    before, on, after, other, away, back, last = dumps(out)
    assert on["on"] == "lowest_wall" and after["on"] is None and after["zooms"] == {"line": ""}, after["zooms"]
    for k in ("title", "position", "range", "view"):
        assert before[k] == after[k], (k, before[k], after[k])
    assert before["zoom"]["steps"] == after["zoom"]["steps"] and len(before["zoom"]["steps"]) == 1, (before["zoom"], after["zoom"])
    assert [before["map"][k] == after["map"][k] for k in ("axis", "index", "thickness", "cmap", "lo", "hi", "plane")] == [True] * 7, after["map"]["cmap"]
    assert other["on"] is None and "wall:" not in other["title"] and other["map"]["field"] == "streams", other["title"]
    assert away["on"] == "lowest_wall" and away["grid"]["shown"] and away["void_chosen"]["line"] == "", away["void_chosen"]
    same_wall(back, walls(table(ROOT)), 0)
    assert last["on"] is None and "wall:" not in last["title"], last["title"]


def voids():
    """The catalogue the app shows: centres (Mpc), radii, and which are outlined."""
    f = TMP / "voids.json"
    if not f.exists():
        f.write_text(lamina("voids", ROOT.with_name("ps_output.a_den"), "--json", "--cache-dir", TMP / "voids").strip().splitlines()[-1])
    j = json.loads(f.read_text())
    return np.array(j["centres_mpc"]), np.array(j["r_v_mpc"], float), np.array(j["distinct"], bool)


def click_on(k, axis, index, ball):
    """A place of this slice (fractions of the box) where a click takes void k: the smallest there, as a ball or as the circle
    the slice cuts from it (None: another one is over all of it)."""
    c, r, there = voids()
    u = (np.arange(60) + 0.5) / 60
    off = near(c[:, axis] - (index + 0.5) * H)
    o = [a for a in range(3) if a != axis]
    cut = np.sqrt(np.maximum(r ** 2 - off ** 2, 0))
    size = np.where(there & (cut > 0), r if ball else cut, np.inf)
    in_plane = np.hypot(near(u[:, None, None] * BOX - c[:, o[0]]), near(u[None, :, None] * BOX - c[:, o[1]]))
    top = np.argmin(np.where(in_plane < cut, size, np.inf), axis=2)
    good = np.argwhere((top == k) & (in_plane[:, :, k] < 0.9 * cut[k]))
    if not len(good):
        return None
    return u[min(good, key=lambda g: in_plane[g[0], g[1], k])]


def t_walls_follow():
    """Another void clicked: its own wall, else the lowest it is behind. Another smoothing of the voids: that table's list.
    Another output: its own."""
    rows, (c, _, there) = walls(table(ROOT)), voids()
    axis, index = rows[0][3], int(rows[0][6][rows[0][3]] / H)
    want = {}
    for k in np.where(there)[0]:
        same = lambda p: np.linalg.norm(near(p - c[k])) < 0.5 * H                                    # noqa: E731
        w = next((i for i, r in enumerate(rows) if same(r[5])), next((i for i, r in enumerate(rows) if same(r[7])), None))
        at = click_on(k, axis, index, ball=False)
        if at is not None and w != 0:
            want.setdefault("none" if w is None else "own" if same(rows[w][5]) else "behind", (k, w, at))
    assert "own" in want and "none" in want, want
    clicks = [{"click": [at[0] * N, (1 - at[1]) * N]} for _, _, at in want.values()]
    back = [{"set": {"zoom_preset": 0}}, pick("lowest_wall"), {"press": "step_whole"}]
    d = dumps(steps({"set": {"voids": True, "void_shape": "sphere"}}, pick("lowest_wall"), {"dump": True},
                    *[x for click in clicks for x in (*back, click, {"dump": True})], {"set": {"void_sigma": 2.0}}, {"dump": True},
                    {"set": {"void_sigma": 0}}, {"select": str(BARE)}, {"dump": True}, {"select": str(FLAT)}, {"dump": True}))
    same_wall(d[0], rows, 0)
    for x, (k, w, _) in zip(d[1:], want.values()):
        assert f"<b>void {k}</b>" in x["void_chosen"]["line"], (k, x["void_chosen"])
        if w is None:
            assert x["zooms"]["wall"]["at"] == 0 and f"void {k} has no such wall" in x["status_bar"], (k, x["status_bar"])
        else:
            same_wall(x, rows, w)
    wide, bare, flat = d[-3:]
    same_wall(wide, walls(table(ROOT, 2.0), 2.0), 0, 2.0)
    same_wall(bare, walls(table(BARE)), 0)
    assert flat["on"] is None and flat["zooms"] == {"line": ""}, flat["zooms"]


def t_walls_corner():
    """A box that does not begin at 0: the same walls, the marks at their places in it, a void clicked finds its own wall."""
    rows, (c, _, there) = walls(table(ROOT)), voids()
    axis, index = rows[0][3], int(rows[0][6][rows[0][3]] / H)
    mine = [(np.argmin(np.linalg.norm(near(c - r[5]), axis=1)), i) for i, r in enumerate(rows)]
    k, w, at = next((k, i, at) for k, i in mine if i and there[k] and (at := click_on(k, axis, index, ball=False)) is not None)
    out = bundle("shifted_bundle")
    d = dumps(steps({"set": {"voids": True, "void_shape": "sphere"}}, pick("lowest_wall"), {"dump": True},
                    {"save_bundle": {"dir": str(out), "options": {}}}, {"press": "step_whole"}, {"click": [at[0] * N, (1 - at[1]) * N]},
                    {"dump": True}, root=SHIFTED))
    same_wall(d[0], rows, 0)
    assert f"<b>void {k}</b>" in d[1]["void_chosen"]["line"], (k, d[1]["void_chosen"])
    same_wall(d[1], rows, w)
    o = [x for x in range(3) if x != axis]
    dots = json.loads((out / "figure.json").read_text())["panels"][0]["overlay"]["marks"][0]["dots"]
    cross = next(m["at"] for m in dots if m["shape"] == "x")
    assert np.allclose(cross, [rows[0][6][o] + CORNER], atol=1e-3), (cross, rows[0][6] + CORNER)


def t_walls_fine():
    """Voids many cells wide: the table is of a coarser grid than the catalogue, and a void clicked still finds its wall."""
    import h5py
    n, sigma = 192, 5.1                              # (more than 16 cells: blocks of 2)
    k, kz = 2 * np.pi * np.fft.fftfreq(n, BOX / n), 2 * np.pi * np.fft.rfftfreq(n, BOX / n)
    w = np.exp(-0.5 * (0.5 * sigma) ** 2 * (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz ** 2))
    g = np.fft.irfftn(np.fft.rfftn(np.random.default_rng(3).standard_normal((n, n, n))) * w, (n, n, n), axes=(0, 1, 2))
    root = folder("Fine-Dark", np.exp(1.5 * g / g.std()))
    rows = walls(table(root, sigma), sigma)
    with h5py.File(TMP / f"Fine-Dark.{sigma:g}.tree.h5", "r") as f:
        assert f.attrs["grid"] == n // 2 and len(rows) > 2, (f.attrs["grid"], len(rows))
    j = json.loads(lamina("voids", root.with_name("ps_output.a_den"), "--smooth-mpc", sigma, "--json", "--cache-dir", TMP / "voids").strip().splitlines()[-1])
    c = np.array(j["centres_mpc"])
    st, want = [], []
    for i, r in enumerate(rows[1:4], 1):             # (each in the slice through its own void's centre, clicked there)
        v = int(np.argmin(np.linalg.norm(near(c - r[5]), axis=1)))
        p, axis = c[v], r[3]
        x, y = (p[a] / BOX * n for a in range(3) if a != axis)
        assert 0 < np.linalg.norm(near(c[v] - r[5])) < 0.5 * sigma, (c[v], r[5])
        st += [{"press": "step_whole"}, {"set": {"axis": axis, "index": int(p[axis] / BOX * n)}}, {"click": [x, n - y]}, {"dump": True}]
        want.append((v, i))
    d = dumps(steps({"set": {"voids": True, "void_shape": "sphere", "void_sigma": sigma}}, pick("lowest_wall"), *st, root=root))
    for x, (v, i) in zip(d, want):
        assert f"<b>void {v}</b>" in x["void_chosen"]["line"], (v, x["void_chosen"])
        got = x["zooms"]["wall"]
        assert (got["at"], got["row"], got["other"]) == (i, *rows[i][1:3]) and np.allclose(got["wall"], rows[i][6]), (got, rows[i])


def t_walls_saved():
    """The saved figure has the marks in Mpc, the title with the wall, and is drawn by python/plot/plot_explore_figure.py."""
    out = bundle("wall_bundle")
    d = steps(pick("lowest_wall"), {"dump": True}, {"save_bundle": {"dir": str(out), "options": {}}})
    r = walls(table(ROOT))[0]
    j = json.loads((out / "figure.json").read_text())
    assert f"wall: {r[0]:.3g} × centre, smoothed {SIGMA:.2g} Mpc" in j["title"], j["title"]
    marks = j["panels"][0]["overlay"]["marks"]
    assert len(marks) == 1, marks
    o = [k for k in range(3) if k != r[3]]
    dots = {m["shape"]: np.array(sorted(m["at"])) for m in marks[0]["dots"]}
    assert np.allclose(dots["o"], sorted([r[5][o].tolist(), r[7][o].tolist()]), atol=1e-3) and np.allclose(dots["x"], [r[6][o]], atol=1e-3), (dots, r)
    line = np.array(marks[0]["lines"][0]["segs"]).reshape(-1, 2)
    assert marks[0]["lines"][0]["dashed"] and np.allclose(line, np.array([r[5], r[6], r[6], r[7]])[:, o], atol=1e-3), (line, r)
    assert dumps(d)[0]["on"] == "lowest_wall"
    a = draw("wall_bundle")
    assert (np.abs(a - CENTRE).sum(-1) < 6).sum() > 50 and (np.abs(a - WALL).sum(-1) < 6).sum() > 30


# ------------------------------------------------------------------------------------------------- the fold
def fold(centre, radius):
    """What the app chooses in this void: (axis, index, cells, the wall's widest cell, the place at its edge, the squares)."""
    from scipy.ndimage import distance_transform_cdt, label
    x = (np.arange(N) + 0.5) * H
    best = (0,)
    for a in range(3):
        i = int(centre[a] / H)
        u, v = (centre[k] for k in range(3) if k != a)
        q = np.take(STREAMS, i, a)
        l, _ = label((q >= 2) & (q < 7) & (np.hypot(x[:, None] - u, x[None] - v) < radius))
        s = np.bincount(l.ravel(), minlength=2)
        s[0] = 0
        if s.max() > best[0]:
            best = (s.max(), a, i, l == s.argmax(), q, np.take(RHO, i, a).astype(np.float32), np.array([u, v]))
    if not best[0]:
        return None
    cells, a, i, patch, q, den, mid = best
    deep = distance_transform_cdt(patch, metric="taxicab")
    wall = (np.argwhere(deep == deep.max())[0] + 0.5) * H
    least = 10 * BOX / NP
    w1 = min(BOX, max(3 * radius, 4.4 * least))
    w3 = min(max(least, 0.1 * w1), w1 / 4)
    w2 = min(max(0.3 * w1, 2 * w3), w1 / 2)

    def square(c, w, inside):
        lo = np.clip(c - w / 2, inside[::2], np.maximum(inside[::2], inside[1::2] - w))
        return np.array([lo[0], lo[0] + w, lo[1], lo[1] + w])

    s1 = square(mid, w1, np.array([0, BOX, 0, BOX]))
    s2 = square(wall, w2, s1)
    one = np.pad(q < 2, 1)
    edge = patch & (one[:-2, 1:-1] | one[2:, 1:-1] | one[1:-1, :-2] | one[1:-1, 2:])
    fits = [(x - w3 / 2 >= s2[2 * k]) & (x + w3 / 2 <= s2[2 * k + 1]) for k in (0, 1)]
    at = np.argwhere(edge & fits[0][:, None] & fits[1][None])
    place = (max(at, key=lambda c: den[tuple(c)]) + 0.5) * H if len(at) else wall
    return a, i, int(cells), wall, place, [s1, s2, square(place, w3, s2)]


def step_panels(d):
    """The nested zoom's panels and labels in step order."""
    g = d["grid"]
    k = sorted(range(4), key=lambda i: g["panels"][i]["step"])
    return [g["panels"][i] for i in k], [g["labels"][i] for i in k], [g["bars"][i] for i in k]


def same_fold(d, row, want):
    got = d["zooms"]["fold"]
    assert d["on"] == "box_void_wall_fold" and not d["presets"]["waiting"] and got["void"] == row, (d["on"], got)
    assert (got["axis"], got["index"], got["cells"]) == want[:3], (got, want)
    assert f"{'xyz'[want[0]]} = {(want[1] + 0.5) * H:.2f} Mpc" in d["title"], d["title"]
    assert np.allclose(got["wall"], want[3]) and np.allclose(got["edge"], want[4]), (got, want)
    assert np.allclose(np.array(got["squares"]) * BOX, want[5], atol=1e-6), (got["squares"], want[5])
    p, labels, bars = step_panels(d)
    assert [x["field"] for x in p] == ["density", "density", "streams", "density"] and d["grid"]["nested_layout"] == "2x2", p
    # (what is shown is whole cells around the square)
    for x, s in zip(p[1:], want[5]):
        assert np.abs(np.array(x["region"]) * BOX - s).max() < 1.01 * H, (x["region"], s / BOX)
    assert p[0]["region"] == [0, 1, 0, 1] and p[0]["index"] == want[1] and [x["voids"] for x in p] == [0, 1, 0, 0], [(x["region"], x["voids"]) for x in p]
    assert [s.split(" · ")[1] for s in labels] == ["box", f"void {row}", "wall", "fold"], labels
    assert bars[2][:3] == [0, 12, False] and bars[0][:2] == bars[1][:2] == bars[3][:2] and bars[0][2], bars


def t_fold():
    """The largest patch of 2 to 6 streams in the void's circle over the three slices, its edge's densest place, the squares;
    the bundle of many streams is no wall. The marks of the other preset are not left on the panels."""
    c, r, there = voids()
    good = [k for k in range(len(r)) if there[k] and 0 < r[k] <= BOX / 6 and (c[k] > r[k]).all() and (c[k] < BOX - r[k]).all()]
    first = next(k for k in sorted(good, key=lambda k: -r[k]) if fold(c[k], r[k]))
    assert first != max(good, key=lambda k: r[k]), "the largest void has no wall here"
    d = steps(pick("lowest_wall"), pick("box_void_wall_fold"), {"dump": True}, {"grab": "fold.png"},
              {"save_bundle": {"dir": str(bundle("fold_bundle")), "options": {}}})
    same_fold(dumps(d)[0], first, fold(c[first], r[first]))
    from PIL import Image
    a = np.asarray(Image.open(TMP / "fold.png").convert("RGB")).astype(int)
    assert (np.abs(a - CENTRE).sum(-1) < 6).sum() < 5, "marks of the other preset"
    # saved: the streams on 0 to 12, the circle on the void's panel alone, the names
    j = json.loads((TMP / "fold_bundle" / "figure.json").read_text())
    p = sorted(j["panels"], key=lambda x: x["step"])
    assert [x["cmap"] for x in p] == ["magma", "magma", "streams", "magma"] and (p[2]["lo"], p[2]["hi"], p[2]["log"]) == (0, 12, False), p[2]
    assert [bool(x["overlay"]["voids"]) for x in p] == [False, True, False, False], [x["overlay"] for x in p]
    assert ["void" in x["label"] for x in p] == [False, True, False, False] and "box" in p[0]["label"], [x["label"] for x in p]
    draw("fold_bundle")


def bundle(name):
    (TMP / name).mkdir()
    return TMP / name


def draw(name):
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_explore_figure.py"), str(TMP / name), str(TMP / f"{name}.png")],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    from PIL import Image
    return np.asarray(Image.open(TMP / f"{name}.png").convert("RGB")).astype(int)


def t_fold_follows():
    """Another void clicked in its first panel: the one made around a wedge, and one without a wall; a square moved by hand;
    'none': the nested zoom of before."""
    c, r, there = voids()
    first = [{"set": {"axis": 2, "index": 10}}, {"press": "view_nested"}, {"set": {"nested_layout": "1x3", "grid_1_3": "streams"}}, {"dump": True},
             pick("box_void_wall_fold"), {"dump": True}]
    before, on = dumps(steps(*first))
    main = int(np.argmin(np.where(there, np.linalg.norm(near(c - MAIN), axis=1), 99)))
    wedge = fold(c[main], r[main])
    assert np.linalg.norm(near(c[main] - MAIN)) < 2 and main != on["zooms"]["fold"]["void"] and wedge[2] > 40, (c[main], r[main], wedge)
    tile = on["grid"]["size"][2]

    def click(k):
        """To a slice where a click takes that void, and the click."""
        for axis, index in ((a, i) for i in range(N) for a in range(3)):
            at = click_on(k, axis, index, ball=True)
            if at is not None:
                return [{"set": {"axis": axis, "index": index}}, {"click": [at[0] * tile, (1 - at[1]) * tile]}]
    bare = next(k for k in np.where(there)[0] if fold(c[k], r[k]) is None and click(k))
    d = dumps(steps(*first, {"set": {"index": on["map"]["index"] + 1}}, {"dump": True}, *click(main), {"dump": True}, *click(bare), {"dump": True}, *click(main),
                    {"drag": [20, 20, 90, 90]}, {"dump": True}, pick(0), {"dump": True}))
    # (another slice by hand: what is there is no longer the void's wall)
    assert [("void" in s, "wall" in s, "fold" in s) for s in step_panels(d[2])[1]] == [(False,) * 3] * 4 and d[2]["on"] == "box_void_wall_fold", d[2]["grid"]["labels"]
    same_fold(d[3], main, wedge)
    none, moved, after = d[4:]
    assert none["on"] == "box_void_wall_fold" and none["zooms"]["fold"] == {"void": bare}, none["zooms"]
    assert f"no folded wall inside void {bare}" in none["status_bar"], none["status_bar"]
    p, labels, _ = step_panels(none)
    assert f"void {bare}" in labels[1] and "wall" not in labels[2] and [x["voids"] for x in p] == [0, 1, 0, 0], labels
    assert abs((p[1]["region"][1] - p[1]["region"][0]) * BOX - 3 * r[bare]) < 2.01 * H, (p[1]["region"], r[bare])
    labels = step_panels(moved)[1]
    assert moved["on"] == "box_void_wall_fold" and "box" in labels[0] and not any(w in " ".join(labels[1:]) for w in ("void", "wall", "fold")), labels
    assert after["on"] is None and (none["zoom"]["res"], after["zoom"]["res"]) == (1600, before["zoom"]["res"]), (after["on"], none["zoom"], after["zoom"])
    for k in ("rows", "nested_layout", "zoom_rel", "labels"):
        assert before["grid"][k] == after["grid"][k], (k, before["grid"][k], after["grid"][k])
    assert (after["map"]["axis"], after["map"]["index"], after["voids"]["ticked"]) == (2, 10, before["voids"]["ticked"]), after["map"]["index"]


def t_remembered():
    """What a closing window remembers while a preset is on is what stood before it; the files read again: the same wall."""
    first = [{"set": {"axis": 2, "index": 10, "cmap": "viridis", "thickness": 3, "clip": 1.0}}, {"set": {"range_mode": "slice"}}]
    d = steps(*first, {"state": True}, pick("lowest_wall"), {"press": "wall_next"}, {"dump": True}, {"state": True}, {"refresh": True}, {"dump": True},
              pick("box_void_wall_fold"), {"state": True}, {"refresh": True}, {"dump": True}, pick(0), {"state": True}, {"dump": True})
    plain = lambda s: {k: v for k, v in s.items() if k != "page"}                                     # noqa: E731
    before, wall, nested, after = (plain(x["state"]) for x in d if "state" in x)
    for name, s in (("the wall", wall), ("the fold", nested), ("none", after)):
        assert s == before, (name, {k: (before.get(k), s.get(k)) for k in {*s, *before} if s.get(k) != before.get(k)})
    one, again, fold_, last = dumps(d)
    for x in (one, again):
        same_wall(x, walls(table(ROOT)), 1)
    assert fold_["on"] == "box_void_wall_fold" and step_panels(fold_)[0][1]["voids"] == 1 and " · void " in step_panels(fold_)[1][1], fold_["grid"]["labels"]
    assert last["map"]["cmap"] == "viridis" and last["map"]["range_mode"] == "slice", last["map"]["range_mode"]


# ------------------------------------------------------------------------------------------------- which runs have them
def t_greyed():
    """Why a run has no such picture, in the menu; one that is on ends there."""
    names = {}
    for root in (ROOT, BARE, FLAT):
        names[root] = {i[0]: i[1:] for i in dumps(steps({"dump": True}, root=root))[0]["presets"]["zoom"]}
    wall, box = "Lowest wall between voids", "Box, void, wall, fold"
    want = {ROOT: ("", ""), BARE: ("", "needs PS-DTFE's streams"), FLAT: ("needs a 3D output",) * 2}
    for root, why in want.items():
        for pid, name, w in zip(("lowest_wall", "box_void_wall_fold"), (wall, box), why):
            assert names[root][pid] == [name + (f" ({w})" if w else ""), not w], (root, names[root][pid], w)


if __name__ == "__main__":
    for t in (t_walls, t_walls_undone, t_walls_follow, t_walls_corner, t_walls_fine, t_walls_saved, t_fold, t_fold_follows, t_remembered, t_greyed):
        if len(sys.argv) > 1 and t.__name__ not in sys.argv[1:]:
            continue
        check(t.__name__, t)
    raise SystemExit(summary())
