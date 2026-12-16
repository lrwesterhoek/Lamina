"""The 3D view's camera and outline maths in C++ (src/analysis/view3d.cc, `lamina explore view3d`) against the
launcher's tests/reference/gui/view3d.py, on random cameras (orthographic and perspective), boxes and voids: the rotation and
projection, turning, panning, zooming (flying through the window in perspective) and fitting, the hidden box edges and
the clipped edges on the screen, the planes' quads and the painter's order, the planes' texture maps and their
clipping, the voids' outlines, sections and near half-arcs, the planes' cuts through them (periodic images), and the
close-up window and its cells.
Usage:  python3 tests/py_lamina_view3d_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import random
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, check, setup, summary

TMP = Path(setup("lamina_view3d_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")

import view3d as V  # noqa: E402


def enc(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [enc(x) for x in v]
    v = float(v)
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf") if math.isinf(v) else v


def dec(v):
    if isinstance(v, list):
        return np.array([dec(x) for x in v], dtype=float)
    return float(v) if not isinstance(v, str) else {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}[v]


def run(reqs):
    pr = subprocess.run([str(LAMINA), "explore", "view3d"], input=json.dumps(reqs), capture_output=True, text=True,
                        timeout=600)
    assert pr.returncode == 0, pr.stderr[-800:]
    out = json.loads(pr.stdout)
    for o in out:
        assert not (isinstance(o, dict) and "error" in o), o
    return out


def near(a, b, tol=1e-9, scale=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return False
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    m = ~np.isnan(a)
    s = scale if scale is not None else max(1.0, float(np.abs(b[m]).max()) if m.any() else 1.0)
    return bool(np.all(np.abs(a[m] - b[m]) <= tol * s))


def random_cam(rng, persp=None, lo=None, hi=None):
    c = V.Camera(target=[rng.uniform(-50, 150) for _ in range(3)], scale=rng.uniform(0.3, 20),
                 yaw=rng.uniform(-180, 180), pitch=rng.uniform(-89, 89), width=rng.randint(200, 1600),
                 height=rng.randint(200, 1200), perspective=rng.random() < 0.5 if persp is None else persp)
    if lo is not None:
        c.bounds = (np.asarray(lo, float), np.asarray(hi, float))
    return c


def cam_json(c):
    d = {"target": enc(c.target), "scale": c.scale, "yaw": c.yaw, "pitch": c.pitch, "width": c.width,
         "height": c.height, "perspective": c.perspective}
    if c.bounds is not None:
        d["bounds"] = [enc(c.bounds[0]), enc(c.bounds[1])]
    return d


def random_box(rng):
    lo = np.array([rng.uniform(-20, 50) for _ in range(3)])
    return lo, lo + np.array([rng.uniform(5, 100) for _ in range(3)])


def conic(u, v):
    """An ellipse's shape: u u^T + v v^T (the same whatever the signs and the turn of u, v)."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    return np.outer(u, u) + np.outer(v, v)


def t_camera():
    """rotation, matrix, project (NaN behind the eye), facing, unproject; turn, pan, zoom (fly), fit."""
    rng = random.Random(1)
    reqs, want = [], []
    for _ in range(60):
        lo, hi = random_box(rng)
        c = random_cam(rng, lo=lo if rng.random() < 0.7 else None, hi=hi)
        pts = np.array([[rng.uniform(-200, 300) for _ in range(3)] for _ in range(12)])
        if c.perspective:
            pts[0] = c.eye() + 0.5 * c.toward()          # behind the eye
        reqs.append({"op": "rotation", "yaw": c.yaw, "pitch": c.pitch})
        want.append(("rot", V.rotation(c.yaw, c.pitch)))
        reqs.append({"op": "matrix", "cam": cam_json(c)})
        want.append(("mat", c.matrix()))
        xy, dep = c.project(pts)
        reqs.append({"op": "project", "cam": cam_json(c), "points": enc(pts)})
        want.append(("proj", (xy, dep, c.eye() if c.perspective else None)))
        a, p = rng.randint(0, 2), rng.uniform(-50, 150)
        reqs.append({"op": "facing", "cam": cam_json(c), "axis": a, "pos": p})
        want.append(("face", c.facing(a, p)))
        x, y = rng.uniform(0, c.width), rng.uniform(0, c.height)
        reqs.append({"op": "unproject", "cam": cam_json(c), "x": x, "y": y})
        want.append(("unp", c.unproject(x, y)))
        steps, after = [], []
        cc = c.copy()
        for _ in range(8):
            k = rng.choice(["turn", "pan", "zoom", "zoom", "zoom", "fit"])
            if k == "turn":
                s = {"do": k, "dx": rng.uniform(-300, 300), "dy": rng.uniform(-300, 300)}
                cc.turn(s["dx"], s["dy"])
            elif k == "pan":
                s = {"do": k, "dx": rng.uniform(-300, 300), "dy": rng.uniform(-300, 300)}
                cc.pan(s["dx"], s["dy"])
            elif k == "zoom":
                s = {"do": k, "factor": rng.choice([1.25, 1.25, 0.8, 2.0, 0.5, 1.0])}
                if rng.random() < 0.7:
                    s["x"], s["y"] = rng.uniform(0, cc.width), rng.uniform(0, cc.height)
                    cc.zoom(s["factor"], s["x"], s["y"])
                else:
                    cc.zoom(s["factor"])
            else:
                s = {"do": k, "lo": enc(lo), "hi": enc(hi)}
                cc.fit(lo, hi)
            steps.append(s)
            after.append((cc.target.copy(), cc.scale, cc.yaw, cc.pitch))
        reqs.append({"op": "moves", "cam": cam_json(c), "steps": steps})
        want.append(("moves", after))
    got = run(reqs)
    bad, flies = [], 0
    for g, (kind, w) in zip(got, want):
        if kind in ("rot", "mat"):
            ok = near(dec(g), w, 1e-12)
        elif kind == "proj":
            ok = near(dec(g["xy"]), w[0], 1e-9) and near(dec(g["depth"]), w[1], 1e-9)
            ok = ok and (w[2] is None or near(dec(g["eye"]), w[2], 1e-12))
        elif kind == "face":
            ok = g == w
        elif kind == "unp":
            ok = near(dec(g), w, 1e-12)
        else:
            ok = True
            for gi, (t, s, yw, pt) in zip(g, w):
                ok = ok and near(dec(gi["target"]), t, 1e-8) and abs(dec(gi["scale"]) - s) <= 1e-9 * s
                ok = ok and abs(dec(gi["yaw"]) - yw) <= 1e-9 and abs(dec(gi["pitch"]) - pt) <= 1e-9
            flies += 1
        if not ok:
            bad.append((kind, g, w))
    assert not bad, f"{len(bad)} differ; first: {bad[0]}"
    return f"{len(reqs)} requests, {flies} move sequences of 8"


def t_edges_planes():
    """hidden edges, edges on the screen, the planes' quads, the painter's order, texture maps, clipped pieces and
    rectangles on the screen."""
    rng = random.Random(2)
    reqs, want = [], []
    for _ in range(80):
        lo, hi = random_box(rng)
        c = random_cam(rng, lo=lo, hi=hi)
        c.fit(lo, hi)
        if rng.random() < 0.3:
            c.zoom(rng.choice([2.0, 4.0, 8.0]), rng.uniform(0, c.width), rng.uniform(0, c.height))
        cj = cam_json(c)
        reqs.append({"op": "hidden", "cam": cj, "lo": enc(lo), "hi": enc(hi)})
        want.append(("hidden", sorted(V.hidden_edges(c, lo, hi))))
        corners = V.box_corners(lo, hi)
        for a, b in V.BOX_EDGES:
            reqs.append({"op": "segment", "cam": cj, "a": enc(corners[a]), "b": enc(corners[b])})
            want.append(("seg", V.segment_on_screen(c, corners[a], corners[b])))
        pos = np.array([rng.uniform(lo[k] - 5, hi[k] + 5) for k in range(3)])
        shown = [rng.random() < 0.8 for _ in range(3)]
        quads = V.plane_quads(lo, hi, pos, shown)
        reqs.append({"op": "quads", "lo": enc(lo), "hi": enc(hi), "pos": enc(pos), "shown": shown})
        want.append(("quads", quads))
        centres = np.array([[rng.uniform(lo[k], hi[k]) for k in range(3)] for _ in range(rng.randint(0, 6))])
        reqs.append({"op": "order", "cam": cj, "lo": enc(lo), "hi": enc(hi), "pos": enc(pos), "shown": shown,
                     "centres": enc(centres.reshape(-1, 3))})
        want.append(("order", V.paint_order(quads, centres.reshape(-1, 3), c, pos, lo, hi)))
        for a in range(3):
            r0, r1 = V.rest_axes(a)
            lo2, hi2 = (lo[r0], lo[r1]), (hi[r0], hi[r1])
            w, h = rng.randint(16, 1024), rng.randint(16, 1024)
            reqs.append({"op": "texture_map", "cam": cj, "axis": a, "pos": pos[a], "lo2": enc(lo2), "hi2": enc(hi2),
                         "w": w, "h": h})
            want.append(("tmap", V.texture_map(a, pos[a], lo2, hi2, w, h, c)))
            T = V.texture_transform(a, pos[a], lo2, hi2, w, h, c)
            reqs.append({"op": "texture_transform", "cam": cj, "axis": a, "pos": pos[a], "lo2": enc(lo2),
                         "hi2": enc(hi2), "w": w, "h": h})
            want.append(("T9", T))
            for q in quads:
                if q["axis"] == a:
                    reqs.append({"op": "texture_rect", "u": enc(q["u"]), "v": enc(q["v"]), "lo2": enc(lo2),
                                 "hi2": enc(hi2), "w": w, "h": h})
                    rect = V.texture_rect(q, lo2, hi2, w, h)
                    want.append(("rect", rect))
                    reqs.append({"op": "polygon", "T": enc(T), "rect": enc(rect), "w": c.width, "h": c.height})
                    want.append(("poly", V.screen_polygon(T, rect, c.width, c.height)))
            segs = np.array([[[rng.uniform(-w, 2 * w), rng.uniform(-h, 2 * h)] for _ in range(2)] for _ in range(20)])
            reqs.append({"op": "segments", "T": enc(T), "segs": enc(segs), "w": c.width, "h": c.height})
            want.append(("segs", V.segments_on_screen(segs, T, c.width, c.height)))
    got = run(reqs)
    bad, counts = [], {}
    for g, (kind, w) in zip(got, want):
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "hidden":
            ok = g == w
        elif kind == "seg":
            ok = (g is None) == (w is None) and (w is None or near(dec(g), np.array(w), 1e-8))
        elif kind == "quads":
            ok = len(g) == len(w) and all(gq["axis"] == wq["axis"] and near(dec(gq["corners"]), wq["corners"], 1e-12)
                                         and near(dec(gq["u"]), wq["u"]) and near(dec(gq["v"]), wq["v"])
                                         for gq, wq in zip(g, w))
        elif kind == "order":
            ok = [tuple(x) for x in g] == [tuple(x) for x in w]
        elif kind in ("tmap", "T9", "rect"):
            ok = near(dec(g), np.array(w), 1e-9)
        elif kind == "poly":
            ok = near(dec(g).reshape(-1, 2), np.asarray(w).reshape(-1, 2), 1e-7)
        else:
            ok = near(dec(g).reshape(-1, 2, 2), np.asarray(w).reshape(-1, 2, 2), 1e-7)
        if not ok:
            bad.append((kind, g, w))
    assert not bad, f"{len(bad)} differ; first: {str(bad[0])[:1500]}"
    return ", ".join(f"{v} {k}" for k, v in counts.items())


def t_voids():
    """outlines (orthographic: the SVD axes; perspective: the dual conic), section axes and arcs, section points,
    outline_at, plane cuts with their periodic images, cut images, nearest images, in_window, the close-up window and
    its cells, plane positions, strides."""
    rng = random.Random(3)
    reqs, want = [], []
    for _ in range(60):
        box = rng.choice([0.0, 75.0, 205.0])
        lo, hi = random_box(rng)
        c = random_cam(rng, lo=lo, hi=hi)
        c.fit(lo, hi)
        cj = cam_json(c)
        k = rng.randint(1, 8)
        centres = np.array([[rng.uniform(lo[j] - 10, hi[j] + 10) for j in range(3)] for _ in range(k)])
        if rng.random() < 0.5:
            M = V.sphere_matrices([rng.uniform(1, 20) for _ in range(k)])
            reqs.append({"op": "matrices", "radii": enc(M[:, 0, 0])})
        else:
            semi = np.sort(np.array([[rng.uniform(1, 20) for _ in range(3)] for _ in range(k)]), axis=1)[:, ::-1]
            dirs = np.array([np.linalg.qr(np.random.default_rng(rng.randint(0, 10**6)).normal(size=(3, 3)))[0].T
                             for _ in range(k)])
            M = V.ellipsoid_matrices(semi, dirs)
            reqs.append({"op": "matrices", "semi": enc(semi), "dirs": enc(dirs)})
        want.append(("mats", M))
        reqs.append({"op": "outlines", "cam": cj, "centres": enc(centres), "M": enc(M)})
        want.append(("outl", V.outline_ellipses(c, centres, M)))
        for i0, i1 in V.SECTIONS:
            A, B = M[:, :, i0], M[:, :, i1]
            reqs.append({"op": "section_axes", "cam": cj, "A": enc(A), "B": enc(B)})
            want.append(("saxes", V.section_axes(c, A, B)))
            reqs.append({"op": "arcs", "cam": cj, "centres": enc(centres), "A": enc(A), "B": enc(B)})
            want.append(("arcs", V.section_arcs(c, centres, A, B)))
            reqs.append({"op": "section_points", "cam": cj, "centre": enc(centres[0]), "A": enc(A[0]),
                         "B": enc(B[0]), "n": 17})
            want.append(("spts", V.section_points(c, centres[0], A[0], B[0], 17)))
        xy, u, v = V.outline_ellipses(c, centres, M)
        outlines = [(xy[j, 0], xy[j, 1], u[j], v[j], j) for j in range(k) if np.all(np.isfinite(u[j]))]
        for _ in range(6):
            x, y = rng.uniform(0, c.width), rng.uniform(0, c.height)
            if outlines and rng.random() < 0.5:
                x, y = outlines[0][0] + 0.3 * outlines[0][2][0], outlines[0][1] + 0.3 * outlines[0][2][1]
            reqs.append({"op": "outline_at", "outlines": [[enc(o[0]), enc(o[1]), enc(o[2]), enc(o[3]), o[4]]
                                                          for o in outlines], "x": x, "y": y})
            want.append(("oat", V.outline_at(outlines, x, y)))
        for a in range(3):
            r0, r1 = V.rest_axes(a)
            lo2, hi2 = (lo[r0], lo[r1]), (hi[r0], hi[r1])
            w, h = rng.randint(16, 1024), rng.randint(16, 1024)
            pos = float(centres[rng.randrange(k), a] + rng.uniform(-5, 5))
            per = rng.random() < 0.7
            cuts = V.plane_cuts(centres, M, box, a, pos, lo2, hi2, w, h, per)
            reqs.append({"op": "plane_cuts", "centres": enc(centres), "M": enc(M), "box": box, "axis": a, "pos": pos,
                         "lo2": enc(lo2), "hi2": enc(hi2), "w": w, "h": h, "periodic": per})
            want.append(("cuts", cuts))
            T = V.texture_transform(a, pos, lo2, hi2, w, h, c)
            reqs.append({"op": "cut_images", "T": enc(T), "cuts": [[x, y, enc(L), kk] for x, y, L, kk in cuts]})
            want.append(("cimg", V.cut_images(T, cuts)))
        ref = np.array([rng.uniform(0, 100) for _ in range(3)])
        reqs.append({"op": "nearest", "centres": enc(centres), "ref": enc(ref), "box": box})
        want.append(("near", V.nearest_images(centres, ref, box)))
        radii = [rng.uniform(0, 20) if rng.random() < 0.9 else math.nan for _ in range(k)]
        reqs.append({"op": "in_window", "centres": enc(centres), "radii": enc(radii), "lo": enc(lo), "hi": enc(hi)})
        want.append(("inw", list(V.in_window(centres, radii, lo, hi))))
        cell, n = rng.uniform(0.1, 3), rng.choice([16, 64, 256])
        rad, reach = rng.uniform(0.5, 30), rng.uniform(0, 40)
        reqs.append({"op": "close_up", "centre": enc(centres[0]), "radius": rad, "cell": cell, "box": box,
                     "reach": reach})
        cl, ch = V.close_up_window(centres[0], rad, cell, box, reach)
        want.append(("close", (cl, ch)))
        origin = np.array([rng.uniform(-5, 5) for _ in range(3)])
        cells = np.array([cell] * 3)
        reqs.append({"op": "cell_window", "lo": enc(cl), "hi": enc(ch), "origin": enc(origin), "cell": enc(cells),
                     "n": n})
        want.append(("cwin", V.cell_window(cl, ch, origin, cells, n)))
        idx = rng.randrange(n)
        reqs.append({"op": "plane_position", "index": idx, "origin": origin[0], "cell": cell, "lo": cl[0],
                     "hi": ch[0], "box": box})
        want.append(("ppos", V.plane_position(idx, origin[0], cell, cl[0], ch[0], box)))
        n0, n1 = rng.randint(1, 5000), rng.randint(1, 5000)
        reqs.append({"op": "stride", "n0": n0, "n1": n1})
        want.append(("stride", V.stride_for(n0, n1)))
    got = run(reqs)
    bad, counts = [], {}

    def ellipses_same(gs, xy, u, v):
        for j, g in enumerate(gs):
            gx, gu, gv = dec(g["x"]), dec(g["u"]), dec(g["v"])
            if np.isnan(xy[j]).any() or np.isnan(u[j]).any():
                if not np.isnan(gx).any() and not np.isnan(gu).any():
                    return False
                continue
            s = max(1.0, float(np.abs(u[j]).max()))
            if not (near(gx, xy[j], 1e-7, max(s, float(np.abs(xy[j]).max()))) and
                    near(conic(gu, gv), conic(u[j], v[j]), 1e-7, s * s)):
                return False
        return True
    for g, (kind, w) in zip(got, want):
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "mats":
            ok = near(dec(g), w, 1e-12)
        elif kind == "outl":
            ok = ellipses_same(g, *w)
        elif kind == "saxes":
            ok = all(near(dec(gi["u"]), w[0][j], 1e-9) and near(dec(gi["v"]), w[1][j], 1e-9) for j, gi in enumerate(g))
        elif kind == "arcs":
            xy, u, v, st, sp = w
            ok = ellipses_same(g, xy, u, v)
            for j, gi in enumerate(g):      # the near half's two ends on the screen (the parametrisation may turn)
                if ok and np.isfinite(st[j]):
                    gx, gu, gv = dec(gi["x"]), dec(gi["u"]), dec(gi["v"])
                    gs, gp = dec(gi["start"]), dec(gi["span"])
                    for t_w, t_g in ((st[j], gs), (st[j] + sp[j], gs + gp), (st[j] + 0.5 * sp[j], gs + 0.5 * gp)):
                        pw = xy[j] + math.cos(t_w) * u[j] + math.sin(t_w) * v[j]
                        pg = gx + math.cos(t_g) * gu + math.sin(t_g) * gv
                        ok = ok and near(pg, pw, 1e-6, max(1.0, float(np.abs(u[j]).max())))
                elif ok:
                    ok = not np.isfinite(dec(gi["start"]))
        elif kind == "spts":
            ok = near(dec(g["near"]), w[0], 1e-8) and near(dec(g["far"]), w[1], 1e-8)
        elif kind == "oat":
            ok = g == w
        elif kind == "cuts":
            ok = len(g) == len(w)
            for gc, (x, y, L, kk) in zip(g, w):
                ok = ok and gc[3] == kk and near(dec(gc[:2]), [x, y], 1e-9)
                ok = ok and near(conic(*dec(gc[2]).T), conic(*np.asarray(L).T), 1e-8, float(np.abs(L).max()) ** 2)
        elif kind == "cimg":
            ok = len(g) == len(w)
            for gi, wi in zip(g, w):
                ok = ok and (gi is None) == (wi is None)
                if ok and wi is not None:
                    ok = ellipses_same([gi], wi[0][None], wi[1][None], wi[2][None])
        elif kind == "near":
            ok = near(dec(g), w, 1e-12)
        elif kind == "inw":
            ok = g == [bool(x) for x in w]
        elif kind == "close":
            ok = near(dec(g[0]), w[0], 1e-12) and near(dec(g[1]), w[1], 1e-12)
        elif kind == "cwin":
            ok = all(list(gi) == [int(x) for x in wi] for gi, wi in zip(g["idx"], w[0]))
            ok = ok and near(dec(g["lo"]), w[1], 1e-12) and near(dec(g["hi"]), w[2], 1e-12)
        elif kind == "ppos":
            ok = abs(dec(g) - w) <= 1e-12 * max(1.0, abs(w))
        else:
            ok = g == w
        if not ok:
            bad.append((kind, g, w))
    assert not bad, f"{len(bad)} differ; first: {str(bad[0])[:1500]}"
    return ", ".join(f"{v} {k}" for k, v in counts.items())


check("camera: rotation, projection, turn, pan, zoom and fly, fit", t_camera)
check("box edges, planes' quads and their order, texture maps, clipping", t_edges_planes)
check("voids: outlines, sections, arcs, picks, plane cuts, close-up window", t_voids)
raise SystemExit(summary())
