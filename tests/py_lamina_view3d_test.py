"""The 3D view's camera and outline maths ('lamina explore view3d', src/analysis/explore/view3d.cc) on random cameras (orthographic and
perspective), boxes and voids: the rotation and projection, turning, panning, zooming (flying through the window in perspective)
and fitting, the hidden box edges and the clipped edges on the screen, the planes' quads and the painter's order, the planes'
texture maps and their clipping, the voids' outlines, sections and near half-arcs, the planes' cuts through them (periodic
images), the close-up window and its cells. What follows from the projection is checked with it (a cut's points lie on the void
and in the plane, an outline touches the void's points and goes past none); every answer is held against the stored ones.
Usage:  python3 tests/py_lamina_view3d_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import random
import subprocess
from pathlib import Path

import numpy as np

from _answers import Answers, digest
from _harness import REPO, setup, summary

TMP = Path(setup("lamina_view3d_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
answers = Answers("py_lamina_view3d_test", TMP, packed=True)


EDGES = [(a, a | (1 << k)) for a in range(8) for k in range(3) if not a & (1 << k)]    # a box's, by its corners' numbers
SECTIONS = ((0, 1), (1, 2), (0, 2))


def enc(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [enc(x) for x in v]
    v = float(v)
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf") if math.isinf(v) else v


def dec(v):
    if isinstance(v, list):
        return np.array([dec(x) for x in v], dtype=float)
    return float(v)


def ask(reqs):
    """lamina's answers to [(op, {...})]"""
    p = subprocess.run([str(LAMINA), "explore", "view3d"], input=json.dumps([dict(r, op=op) for op, r in reqs]), capture_output=True,
                       text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-800:]
    out = json.loads(p.stdout)
    for r, o in zip(reqs, out):
        assert not (isinstance(o, dict) and "error" in o), (r, o)
    assert len(out) == len(reqs)
    return out


class Asked:
    """Requests of many trials asked at once, and the answers by trial: add(trial, op, ...) in order, then run()."""

    def __init__(self):
        self.reqs, self.at = [], []

    def add(self, trial, op, **args):
        self.reqs.append((op, args))
        self.at.append((trial, op))
        return len(self.reqs) - 1

    def run(self):
        self.got = ask(self.reqs)
        return self.got

    def hold(self, name, tol=1e-8):
        """Each trial's answers against the stored ones, one number for all its answers to one op."""
        by = {}
        for (trial, op), g in zip(self.at, self.got):
            by.setdefault(trial, {}).setdefault(op, []).append(numbers(op, g))
        for trial, ops in by.items():
            answers.hold(f"{name} {trial}", {op: digest(parts) for op, parts in ops.items()}, tol)
        return ", ".join(f"{n} {op}" for op, n in counts([op for op, _ in self.reqs]).items())


def counts(names):
    return {n: names.count(n) for n in dict.fromkeys(names)}


def numbers(op, g):
    """An answer as one list of numbers that no sign or turn of an ellipse's axes changes."""
    if g is None:
        return [math.nan]
    if op == "outlines":
        return np.concatenate([flat_ellipse(e) for e in g])
    if op == "cut_images":
        return np.concatenate([flat_ellipse(e) for e in g] or [[0.0]])
    if op == "arcs":
        return np.concatenate([np.concatenate([flat_ellipse(e), arc_ends(e).ravel()]) for e in g])
    if op == "plane_cuts":
        return [x for c in g for x in (*dec(c[:2]), *conic(*dec(c[2]).T).ravel(), c[3])]
    if op == "order":
        return [x for what, i in g for x in (what == "sphere", i)]
    if isinstance(g, dict):
        return [x for v in g.values() for x in numbers("", v)]
    if isinstance(g, list):
        return [x for v in g for x in numbers("", v)]
    return [float(g)]


def conic(u, v):
    """An ellipse's shape: u u^T + v v^T (the same whatever the signs and the turn of u, v)."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    return np.outer(u, u) + np.outer(v, v)


def ellipse(e):
    """(centre, conic) of an answer's ellipse, None where it has none"""
    if e is None:
        return None
    x, u, v = dec(e["x"]), dec(e["u"]), dec(e["v"])
    return None if np.isnan([x, u, v]).any() else (x, conic(u, v))


def flat_ellipse(e):
    e = ellipse(e)
    return np.full(6, math.nan) if e is None else np.concatenate([e[0], e[1].ravel()])


def arc_ends(e):
    """The near half's start, middle and end on the screen"""
    x, u, v, s, span = dec(e["x"]), dec(e["u"]), dec(e["v"]), dec(e["start"]), dec(e["span"])
    return np.array([x + math.cos(t) * u + math.sin(t) * v for t in (s, s + 0.5 * span, s + span)])


# ---------------------------------------------------------------------- the inputs
def random_box(rng):
    lo = np.array([rng.uniform(-20, 50) for _ in range(3)])
    return lo, lo + np.array([rng.uniform(5, 100) for _ in range(3)])


def random_cam(rng, lo=None, hi=None):
    c = {"target": [rng.uniform(-50, 150) for _ in range(3)], "scale": rng.uniform(0.3, 20), "yaw": rng.uniform(-180, 180),
         "pitch": rng.uniform(-89, 89), "width": rng.randint(200, 1600), "height": rng.randint(200, 1200), "perspective": rng.random() < 0.5}
    return c if lo is None else dict(c, bounds=[enc(lo), enc(hi)])


def fitted(rng, boxes, zoomed):
    """Random cameras fitted to their boxes, some then zoomed in ('moves', which t_camera checks)."""
    cams, reqs = [], []
    for lo, hi in boxes:
        c = random_cam(rng, lo, hi)
        steps = [{"do": "fit", "lo": enc(lo), "hi": enc(hi)}]
        if rng.random() < zoomed:
            steps.append({"do": "zoom", "factor": rng.choice([2.0, 4.0, 8.0]), "x": rng.uniform(0, c["width"]), "y": rng.uniform(0, c["height"])})
        cams.append(c)
        reqs.append(("moves", {"cam": c, "steps": steps}))
    return [dict(c, **{k: g[-1][k] for k in ("target", "scale", "yaw", "pitch")}) for c, g in zip(cams, ask(reqs))]


def corners(lo, hi):
    return np.array([[hi[k] if c & (1 << k) else lo[k] for k in range(3)] for c in range(8)])


def rest(axis):
    return [b for b in range(3) if b != axis]


def turned(rng):
    """A random rotation's three rows, from a unit quaternion"""
    q = np.array([rng.gauss(0, 1) for _ in range(4)])
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------------- the projection, as its definition has it
def rotation(yaw, pitch):
    """The screen's right, up and toward-the-viewer directions: turned by yaw about z, raised by pitch above the xy plane"""
    p, t = math.radians(yaw), math.radians(pitch)
    right, toward = np.array([math.cos(p), math.sin(p), 0]), np.array([math.sin(p) * math.cos(t), -math.cos(p) * math.cos(t), math.sin(t)])
    return np.array([right, np.cross(toward, right), toward])


def distance(cam):
    """The eye's distance from the target: a focal length of 1.2 times the shorter side"""
    return 1.2 * min(cam["width"], cam["height"]) / cam["scale"]


def project(cam, pts):
    """The pixels of points (n, 3); a perspective camera's points behind the eye NaN"""
    v = (np.reshape(pts, (-1, 3)) - np.array(cam["target"], float)) @ rotation(cam["yaw"], cam["pitch"]).T
    k = np.full(len(v), float(cam["scale"]))
    if cam["perspective"]:
        d = distance(cam)
        k = np.array([k0 * d / (d - z) if d - z > 1e-9 * d else math.nan for k0, z in zip(k, v[:, 2])])
    return np.stack([0.5 * cam["width"] + k * v[:, 0], 0.5 * cam["height"] - k * v[:, 1]], 1), -v[:, 2]


def close(got, want, tol, what):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape and np.allclose(got, want, rtol=0, atol=tol * max(1.0, np.nanmax(np.abs(want), initial=0)), equal_nan=True), \
        (what, got, want)


# ---------------------------------------------------------------------- the checks
def t_camera():
    """rotation, matrix, project (NaN behind the eye), facing, unproject; turn, pan, zoom (fly), fit."""
    rng = random.Random(1)
    asked, cases = Asked(), []
    for i in range(60):
        lo, hi = random_box(rng)
        c = random_cam(rng, lo, hi) if rng.random() < 0.7 else random_cam(rng)
        pts = np.array([[rng.uniform(-200, 300) for _ in range(3)] for _ in range(12)])
        R = rotation(c["yaw"], c["pitch"])
        if c["perspective"]:
            pts[0] = c["target"] + (distance(c) + 0.5) * R[2]           # behind the eye
        a, p, x, y = rng.randint(0, 2), rng.uniform(-50, 150), rng.uniform(0, c["width"]), rng.uniform(0, c["height"])
        steps = []
        for _ in range(8):
            k = rng.choice(["turn", "pan", "zoom", "zoom", "zoom", "fit"])
            s = {"do": k}
            if k == "fit":
                s.update(lo=enc(lo), hi=enc(hi))
            elif k == "zoom":
                s["factor"] = rng.choice([1.25, 1.25, 0.8, 2.0, 0.5, 1.0])
                if rng.random() < 0.7:
                    s.update(x=rng.uniform(0, c["width"]), y=rng.uniform(0, c["height"]))
            else:
                s.update(dx=rng.uniform(-300, 300), dy=rng.uniform(-300, 300))
            steps.append(s)
        asked.add(i, "rotation", yaw=c["yaw"], pitch=c["pitch"])
        asked.add(i, "matrix", cam=c)
        asked.add(i, "project", cam=c, points=enc(pts))
        asked.add(i, "facing", cam=c, axis=a, pos=p)
        asked.add(i, "unproject", cam=c, x=x, y=y)
        asked.add(i, "moves", cam=c, steps=steps)
        cases.append((c, pts, R, a, p, x, y, steps))
    got = asked.run()
    for i, (c, pts, R, a, p, x, y, steps) in enumerate(cases):
        rot, mat, proj, face, back, moves = got[6 * i:6 * i + 6]
        xy, depth = project(c, pts)
        close(dec(rot), R, 1e-12, "rotation")
        close(dec(proj["xy"]), xy, 1e-9, "project")
        close(dec(proj["depth"]), depth, 1e-9, "depth")
        assert not c["perspective"] or np.isnan(xy[0]).all()
        h = np.column_stack([pts, np.ones(12)]) @ dec(mat).T
        ahead = np.isfinite(xy[:, 0])
        close(h[ahead, :2] / h[ahead, 2:], xy[ahead], 1e-9, "matrix")
        eye = np.array(c["target"]) + distance(c) * R[2]
        assert face == (1 if (eye[a] > p if c["perspective"] else R[2][a] > 0) else -1), (c, a, p, face)
        close(project(c, dec(back))[0][0], [x, y], 1e-9, "unproject")
        assert abs(project(c, dec(back))[1][0]) < 1e-9, "unproject: not in the target's plane"
        now = dict(c)
        for s, g in zip(steps, moves):
            after = dict(now, target=dec(g["target"]), scale=dec(g["scale"]), yaw=dec(g["yaw"]), pitch=dec(g["pitch"]))
            if s["do"] == "turn":
                assert math.isclose(after["yaw"], now["yaw"] - 0.4 * s["dx"], abs_tol=1e-9), (s, g)
                assert math.isclose(after["pitch"], min(max(now["pitch"] + 0.4 * s["dy"], -89), 89), abs_tol=1e-9), (s, g)
            elif s["do"] == "pan" and not c["perspective"]:             # the target's old place moves with the mouse
                close(project(after, now["target"])[0][0], [0.5 * c["width"] + s["dx"], 0.5 * c["height"] + s["dy"]], 1e-7, s)
            elif s["do"] == "fit":
                close(after["target"], 0.5 * (np.array(s["lo"]) + s["hi"]), 1e-12, s)
                off = np.abs(project(after, corners(s["lo"], s["hi"]))[0] / [c["width"], c["height"]] - 0.5).max()
                assert abs(off - 0.45) < 1e-9, (s, off)                  # the window fills 0.9 of the view
            elif "x" in s and s["factor"] != 1 and not c["perspective"]:                 # what is under the cursor stays there
                at = np.array(now["target"]) + ((s["x"] - 0.5 * c["width"]) * rotation(now["yaw"], now["pitch"])[0]
                                                - (s["y"] - 0.5 * c["height"]) * rotation(now["yaw"], now["pitch"])[1]) / now["scale"]
                close(project(after, at)[0][0], [s["x"], s["y"]], 1e-6, s)
            now = after
    return asked.hold("camera", 1e-7)


def t_edges_planes():
    """hidden edges, edges on the screen, the planes' quads, the painter's order, texture maps, clipped pieces and
    rectangles on the screen."""
    rng = random.Random(2)
    boxes = [random_box(rng) for _ in range(80)]
    cams = fitted(rng, boxes, 0.3)
    first, cases = Asked(), []
    for i, ((lo, hi), c) in enumerate(zip(boxes, cams)):
        pos = np.array([rng.uniform(lo[k] - 5, hi[k] + 5) for k in range(3)])
        shown = [rng.random() < 0.8 for _ in range(3)]
        centres = [[rng.uniform(lo[k], hi[k]) for k in range(3)] for _ in range(rng.randint(0, 6))]
        first.add(i, "hidden", cam=c, lo=enc(lo), hi=enc(hi))
        at = corners(lo, hi)
        for a, b in EDGES:
            first.add(i, "segment", cam=c, a=enc(at[a]), b=enc(at[b]))
        quads = first.add(i, "quads", lo=enc(lo), hi=enc(hi), pos=enc(pos), shown=shown)
        first.add(i, "order", cam=c, lo=enc(lo), hi=enc(hi), pos=enc(pos), shown=shown, centres=enc(centres))
        maps = []
        for a in range(3):
            r = rest(a)
            size = {"w": rng.randint(16, 1024), "h": rng.randint(16, 1024)}
            frame = dict(size, cam=c, axis=a, pos=pos[a], lo2=enc(lo[r]), hi2=enc(hi[r]))
            first.add(i, "texture_map", **frame)
            maps.append((frame, first.add(i, "texture_transform", **frame)))
        cases.append((lo, hi, c, pos, shown, centres, quads, maps))
    got = first.run()
    then = Asked()
    for i, (lo, hi, c, pos, shown, centres, quads, maps) in enumerate(cases):
        for frame, t in maps:
            T, w, h = got[t], frame["w"], frame["h"]
            for q in got[quads]:
                if q["axis"] == frame["axis"]:
                    sx, sy = w / (frame["hi2"][0] - frame["lo2"][0]), h / (frame["hi2"][1] - frame["lo2"][1])
                    rect = [(q["u"][0] - frame["lo2"][0]) * sx, (frame["hi2"][1] - q["v"][1]) * sy, (q["u"][1] - q["u"][0]) * sx,
                            (q["v"][1] - q["v"][0]) * sy]
                    then.add(i, "texture_rect", u=q["u"], v=q["v"], lo2=frame["lo2"], hi2=frame["hi2"], w=w, h=h)
                    then.add(i, "polygon", T=T, rect=enc(rect), w=c["width"], h=c["height"])
            segs = [[[rng.uniform(-w, 2 * w), rng.uniform(-h, 2 * h)] for _ in range(2)] for _ in range(20)]
            then.add(i, "segments", T=T, segs=enc(segs), w=c["width"], h=c["height"])
    clipped = then.run()
    for (op, r), g in zip(first.reqs, got):
        if op == "texture_transform":       # a texture's pixels land where the plane's points do
            a, (u, v) = r["axis"], rest(r["axis"])
            px = np.array([(0, 0), (r["w"], 0), (0, r["h"]), (0.3 * r["w"], 0.8 * r["h"])])
            at = np.zeros((4, 3))
            at[:, a] = r["pos"]
            at[:, u] = r["lo2"][0] + px[:, 0] / r["w"] * (r["hi2"][0] - r["lo2"][0])
            at[:, v] = r["hi2"][1] - px[:, 1] / r["h"] * (r["hi2"][1] - r["lo2"][1])
            h = np.column_stack([px, np.ones(4)]) @ dec(g).reshape(3, 3)
            want = project(r["cam"], at)[0]
            ahead = np.isfinite(want[:, 0])
            assert np.array_equal(ahead, h[:, 2] > 0) or not r["cam"]["perspective"], (r, h, want)
            close(h[ahead, :2] / h[ahead, 2:], want[ahead], 1e-8, "texture_transform")
        elif op == "quads":                 # the shown planes that cross the window, whole
            for a in range(3):
                mine = [q for q in g if q["axis"] == a]
                there = r["shown"][a] and r["lo"][a] <= r["pos"][a] <= r["hi"][a]
                size = np.prod([r["hi"][b] - r["lo"][b] for b in rest(a)]) if there else 0
                close(sum((q["u"][1] - q["u"][0]) * (q["v"][1] - q["v"][0]) for q in mine), size, 1e-12, "quads")
        elif op == "order":
            assert len(g) == len({tuple(x) for x in g}) and sum(x[0] == "sphere" for x in g) == len(r["centres"]), g
    for (op, r), g in zip(then.reqs, clipped):
        if op == "polygon":                 # in the view grown by its own size
            xy = dec(g).reshape(-1, 2)
            assert np.all((xy >= [-1.0001 * r["w"], -1.0001 * r["h"]]) & (xy <= [2.0001 * r["w"], 2.0001 * r["h"]])), (r, g)
    return first.hold("planes", 1e-7) + ", " + then.hold("clipped", 1e-7)


def t_voids():
    """outlines (orthographic: the SVD axes; perspective: the dual conic), section axes and arcs, section points,
    outline_at, plane cuts with their periodic images, cut images, nearest images, in_window, the close-up window and
    its cells, plane positions, strides."""
    rng = random.Random(3)
    boxes = [random_box(rng) for _ in range(60)]
    cams = fitted(rng, boxes, 0.0)
    first, cases = Asked(), []
    for i, ((lo, hi), c) in enumerate(zip(boxes, cams)):
        box, k = rng.choice([0.0, 75.0, 205.0]), rng.randint(1, 8)
        centres = np.array([[rng.uniform(lo[j] - 10, hi[j] + 10) for j in range(3)] for _ in range(k)])
        if rng.random() < 0.5:
            radii = [rng.uniform(1, 20) for _ in range(k)]
            M = np.array([r * np.eye(3) for r in radii])
            mats = first.add(i, "matrices", radii=radii)
        else:
            semi = np.array([sorted((rng.uniform(1, 20) for _ in range(3)), reverse=True) for _ in range(k)])
            dirs = np.array([turned(rng) for _ in range(k)])
            M = np.array([d.T * s for d, s in zip(dirs, semi)])
            mats = first.add(i, "matrices", semi=enc(semi), dirs=enc(dirs))
        first.add(i, "outlines", cam=c, centres=enc(centres), M=enc(M))
        for i0, i1 in SECTIONS:
            A, B = enc(M[:, :, i0]), enc(M[:, :, i1])
            first.add(i, "section_axes", cam=c, A=A, B=B)
            first.add(i, "arcs", cam=c, centres=enc(centres), A=A, B=B)
            first.add(i, "section_points", cam=c, centre=enc(centres[0]), A=A[0], B=B[0], n=17)
        cuts = []
        for a in range(3):
            r = rest(a)
            frame = {"axis": a, "pos": float(centres[rng.randrange(k), a] + rng.uniform(-5, 5)), "lo2": enc(lo[r]), "hi2": enc(hi[r]),
                     "w": rng.randint(16, 1024), "h": rng.randint(16, 1024)}
            cuts.append((first.add(i, "plane_cuts", centres=enc(centres), M=enc(M), box=box, periodic=rng.random() < 0.7, **frame),
                         first.add(i, "texture_transform", cam=c, **frame)))
        ref = [rng.uniform(0, 100) for _ in range(3)]
        first.add(i, "nearest", centres=enc(centres), ref=ref, box=box)
        reach = [rng.uniform(0, 20) if rng.random() < 0.9 else math.nan for _ in range(k)]
        first.add(i, "in_window", centres=enc(centres), radii=enc(reach), lo=enc(lo), hi=enc(hi))
        cell = rng.uniform(0.1, 3)
        up = first.add(i, "close_up", centre=enc(centres[0]), radius=rng.uniform(0.5, 30), cell=cell, box=box, reach=rng.uniform(0, 40))
        first.add(i, "stride", n0=rng.randint(1, 5000), n1=rng.randint(1, 5000))
        cases.append((c, k, centres, M, box, cell, mats, cuts, up))
    got = first.run()
    then = Asked()
    for i, (c, k, centres, M, box, cell, mats, cuts, up) in enumerate(cases):
        close(dec(got[mats]), M, 1e-12, "matrices")
        rows = [[*e["x"], e["u"], e["v"], j] for j, e in enumerate(got[mats + 1]) if ellipse(e)]
        for _ in range(6):
            x, y = rng.uniform(0, c["width"]), rng.uniform(0, c["height"])
            if rows and rng.random() < 0.5:
                x, y = (rows[0][j] + 0.3 * rows[0][2][j] for j in (0, 1))
            then.add(i, "outline_at", outlines=rows, x=x, y=y)
        for cut, T in cuts:
            then.add(i, "cut_images", T=got[T], cuts=got[cut])
        n, origin = rng.choice([16, 64, 256]), [rng.uniform(-5, 5) for _ in range(3)]
        lo, hi = got[up]
        then.add(i, "cell_window", lo=lo, hi=hi, origin=origin, cell=[cell] * 3, n=n)
        then.add(i, "plane_position", index=rng.randrange(n), origin=origin[0], cell=cell, lo=lo[0], hi=hi[0], box=box)
    then.run()
    outlines = cut_points = 0
    ball = np.random.RandomState(4).normal(size=(400, 3))
    ball /= np.linalg.norm(ball, axis=1)[:, None]
    for (op, r), g in zip(first.reqs, got):
        if op == "outlines":                # no point of the void's surface past the outline, some near it all round
            for c, M, e in zip(r["centres"], r["M"], g):
                e = ellipse(e)
                assert e or r["cam"]["perspective"], r
                if e:
                    d = project(r["cam"], np.array(c) + ball @ np.array(M).T)[0] - e[0]
                    out = np.einsum("ij,jk,ik->i", d, np.linalg.inv(e[1]), d)
                    assert out.max() < 1 + 1e-6 and out.max() > 0.97, (r["cam"], c, M, out.max())
                    outlines += 1
        elif op == "plane_cuts":            # the cut's points on the void's surface (an image's of it) and in the plane
            a, (u, v) = r["axis"], rest(r["axis"])
            for x, y, L, k in g:
                t = np.arange(8) * math.pi / 4
                px = np.array([[x, y]]).T + dec(L) @ [np.cos(t), np.sin(t)]
                at = np.zeros((8, 3))
                at[:, a] = r["pos"]
                at[:, u] = r["lo2"][0] + px[0] / r["w"] * (r["hi2"][0] - r["lo2"][0])
                at[:, v] = r["hi2"][1] - px[1] / r["h"] * (r["hi2"][1] - r["lo2"][1])
                mid, d = np.array(r["centres"][k]), at - r["centres"][k]
                if r["periodic"] and r["box"] > 0:
                    d -= r["box"] * np.round((at.mean(axis=0) - mid) / r["box"])
                close(np.linalg.norm(np.linalg.solve(np.array(r["M"][k]), d.T), axis=0), np.ones(8), 1e-6, "plane_cuts")
                cut_points += 8
        elif op == "nearest":
            d = (dec(g) - r["centres"]) / (r["box"] or 1.0)
            assert np.all(np.abs(d - np.round(d)) < 1e-9) and (np.all(np.abs(dec(g) - r["ref"]) <= 0.5 * r["box"] + 1e-9) if r["box"] else
                                                               np.all(d == 0)), (r, g)
        elif op == "in_window":
            lo, hi = np.array(r["lo"]), np.array(r["hi"])
            want = [bool(np.all((np.array(c) + rad >= lo) & (np.array(c) - rad <= hi)))
                    for c, rad in zip(r["centres"], (0.0 if x == "nan" else x for x in r["radii"]))]
            assert g == want, (r, g)
        elif op == "close_up":              # two radii, 8 cells and 1.2 times the drawn shape's reach, half the box at most
            half = min(max(2 * r["radius"], 8 * r["cell"], 1.2 * r["reach"]), 0.5 * r["box"] or math.inf)
            close(dec(g), [np.array(r["centre"]) - half, np.array(r["centre"]) + half], 1e-12, "close_up")
        elif op == "stride":
            assert g == max(1, math.ceil(max(r["n0"], r["n1"]) / 1024)), (r, g)
    return first.hold("voids", 1e-7) + ", " + then.hold("picked", 1e-7) + f"; {outlines} outlines and {cut_points} points of cuts on their voids"


answers.check("camera: rotation, projection, turn, pan, zoom and fly, fit", t_camera)
answers.check("box edges, planes' quads and their order, texture maps, clipping", t_edges_planes)
answers.check("voids: outlines, sections, arcs, picks, plane cuts, close-up window", t_voids)
raise SystemExit(summary())
