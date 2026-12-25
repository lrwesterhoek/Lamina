"""The Explore map's contour lines in C++ (src/analysis/explore_contours.cc, `lamina explore view` ops contours and
level_plan) against the launcher's tests/reference/gui/contours.py, which it replaces: the levels of every kind of map (the
density's ladder around its mean, the stream count's even counts, round steps elsewhere; log and linear, a comparison,
every position of the level slider), the slider's factor and old stops, the line colours, and marching squares on
planes small and large (block-averaged above 256 a side), with NaN holes and saddles, clipped and in image pixels.
Usage:  python3 tests/py_lamina_explore_contours_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from _app_golden import AppGolden
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_contours_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")

import contours as C  # noqa: E402

words = AppGolden("py_lamina_explore_contours_test", TMP)


def lamina_view(reqs):
    pr = subprocess.run([str(LAMINA), "explore", "view"], input=json.dumps(reqs), capture_output=True, text=True,
                        timeout=900)
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def num(x):
    return float(x) if isinstance(x, str) else x


def same(a, b, rel=0.0, atol=0.0):
    a, b = np.asarray([num(v) for v in np.ravel(a)], float), np.asarray(np.ravel(b), float)
    if a.shape != b.shape:
        return False
    both = np.isnan(a) & np.isnan(b)
    return bool(np.all(both | (np.abs(a - b) <= rel * np.maximum(np.abs(a), np.abs(b)) + atol)))


def t_levels():
    rng = np.random.default_rng(2)
    cases = []
    for _ in range(3000):
        field = str(rng.choice(["density", "density", "streams", "divergence", "shear", "velocity"]))
        log = bool(rng.random() < 0.4)
        compare = bool(rng.random() < 0.15)
        if field == "streams":
            lo, hi = (float(rng.uniform(-0.1, 0.5)), float(rng.uniform(0.5, 2.5))) if log else \
                (float(rng.uniform(0, 3)), float(rng.uniform(3, 200)))
        elif field == "density":
            lo, hi = (float(rng.uniform(-3, 0.5)), float(rng.uniform(-0.2, 3))) if log else \
                (float(rng.uniform(0, 1.5)), float(rng.uniform(0.5, 60)))
        else:
            c, w = rng.normal(0, 10), 10 ** rng.uniform(-6, 4)
            lo, hi = float(c - w * rng.random()), float(c + w * rng.random())
        if rng.random() < 0.03:
            lo, hi = hi, lo
        detail = int(rng.integers(-40, 41)) if rng.random() < 0.7 else 0
        cases.append({"op": "level_plan", "field": field, "lo": lo, "hi": hi, "log": log, "compare": compare,
                      "detail": detail, "stop": float(rng.uniform(-4, 4)), "raw": float(10 ** rng.uniform(-8, 8)),
                      "cmap": str(rng.choice(["viridis", "tab10", "magma", "coolwarm"]))})
    got = lamina_view(cases)
    bad = []
    for r, g in zip(cases, got):
        p = C.level_plan(r["field"], (r["lo"], r["hi"]), r["log"], r["compare"], r["detail"])
        want = {"levels": p["levels"], "mean": p["mean"], "below": p["below"], "above": p["above"], "step": p["step"],
                "factor": p["factor"]}
        gp = g["plan"]
        # the stream count's levels on a log map are numpy's log10 (1 ulp from libm's on x86)
        rel = 4e-16 if r["field"] == "streams" and r["log"] else 0.0
        ok = same(gp["levels"], want["levels"], rel) and all(
            (gp[k] is None and want[k] is None) or (gp[k] is not None and want[k] is not None and same(gp[k], want[k]))
            for k in ("mean", "below", "above", "step", "factor"))
        ok = ok and g["factor"] == C.factor(r["detail"], r["field"], r["compare"])
        ok = ok and g["from_stop"] == C.from_stop(r["stop"], r["field"])
        ok = ok and bool(g["why_not"]) == bool(C.why_not(r["field"], r["cmap"], r["compare"]))
        ok = ok and same(g["nice"], C._nice_step(r["raw"]))
        if not ok:
            bad.append((r, g, {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in want.items()}))
    assert not bad, json.dumps(bad[:4], default=str)[:3000] + f"\n{len(bad)} of {len(cases)}"
    n = sum(len(g["plan"]["levels"]) for g in got)
    return f"{len(cases)} plans, {n} levels"


def plane(rng, n0, n1, kind):
    i, j = np.meshgrid(np.arange(n0), np.arange(n1), indexing="ij")
    v = np.sin(i * rng.uniform(0.02, 0.3)) * np.cos(j * rng.uniform(0.02, 0.3)) + 0.3 * rng.standard_normal((n0, n1))
    if kind == "density":
        v = np.exp(v)                                       # around 1
    elif kind == "streams":
        v = np.floor(np.abs(v) * 8) + 1
    if rng.random() < 0.4:
        v[rng.random((n0, n1)) < 0.02] = np.nan
    if rng.random() < 0.3:                                  # exact level values: saddles and ties
        v = np.round(v * 4) / 4
    return v


def req(v, field, lo, hi, **kw):
    r = {"op": "contours", "values": ["nan" if x != x else float(x) for x in np.ravel(v)], "rows": v.shape[0],
         "cols": v.shape[1], "field": field, "lo": lo, "hi": hi}
    r.update(kw)
    return r


def pts(line):
    return np.asarray([num(x) for x in line["pts"]], float).reshape(-1, 2)


def crossings(sv, L):
    """the edges a level crosses (both ends finite, the edge on a cell whose four corners are finite)"""
    fin = np.isfinite(sv)
    cell = fin[:-1, :-1] & fin[1:, :-1] & fin[1:, 1:] & fin[:-1, 1:]
    n0, n1 = sv.shape
    on_i = np.zeros((n0 - 1, n1), bool)                      # (i, j)-(i+1, j)
    on_i[:, :-1] |= cell
    on_i[:, 1:] |= cell
    on_j = np.zeros((n0, n1 - 1), bool)                      # (i, j)-(i, j+1)
    on_j[:-1, :] |= cell
    on_j[1:, :] |= cell
    with np.errstate(invalid="ignore"):
        hi = sv >= L
    ci = on_i & (hi[:-1, :] != hi[1:, :])
    cj = on_j & (hi[:, :-1] != hi[:, 1:])
    return int(ci.sum() + cj.sum())


def edge_value(sv, p):
    """the plane interpolated linearly along the grid edge a point sits on (None at a corner / off the edges)"""
    i, j = p
    ii, jj = abs(i - round(i)) < 1e-9, abs(j - round(j)) < 1e-9
    if ii == jj:
        return None
    if ii:
        i0, j0 = int(round(i)), int(np.floor(j))
        t = j - j0
        return sv[i0, j0] * (1 - t) + sv[i0, j0 + 1] * t
    i0, j0 = int(np.floor(i)), int(round(j))
    t = i - i0
    return sv[i0, j0] * (1 - t) + sv[i0 + 1, j0] * t


def t_lines():
    """every map kind: levels / colours as contours.py; at full resolution every point is the level's
    crossing of a grid edge, every crossed edge is on exactly one line once, lines step cell to cell"""
    rng = np.random.default_rng(6)
    shapes = [(2, 2), (3, 9), (40, 40), (64, 50), (257, 120), (300, 300)]
    reqs, planes = [], []
    for k in range(36):
        n0, n1 = shapes[k % len(shapes)]
        field = str(rng.choice(["density", "streams", "divergence", "caustic"]))
        v = plane(rng, n0, n1, field)
        log = bool(field in ("density", "streams") and rng.random() < 0.5)
        sv = C.scaled(v, log)
        fin = sv[np.isfinite(sv)]
        lo, hi = (float(np.percentile(fin, 1)), float(np.percentile(fin, 99))) if fin.size else (0.0, 1.0)
        reqs.append(req(v, field, lo, hi, log=log, cmap=str(rng.choice(["viridis", "magma", "RdBu_r"])),
                        compare=bool(rng.random() < 0.1),
                        detail=int(rng.integers(-36, 37)) if rng.random() < 0.5 else 0, target=4096,
                        scale0=float(rng.uniform(0.5, 2)), scale1=float(rng.uniform(0.5, 2))))
        planes.append(v)
    got = lamina_view(reqs)
    bad, nlines, npts = [], 0, 0
    for r, v, g in zip(reqs, planes, got):
        w = C.map_lines(v, r["field"], (r["lo"], r["hi"]), r["log"], r["cmap"], r["compare"], 1 << 20, r["detail"])
        if (w is None) != (g is None):
            bad.append((r["field"], r["rows"], "None on one side"))
            continue
        if w is None:
            continue
        if not same(g["levels"], w["levels"]) or not same(g["colours"], w["colours"]):
            bad.append((r["field"], r["rows"], "levels/colours"))
            continue
        if not same(g["solid"], C.solid_colours(w["levels"], (r["lo"], r["hi"]), r["cmap"]), 1e-15):
            bad.append((r["field"], r["rows"], "solid colours"))
        if g["factor"] != 1:
            bad.append((r["rows"], r["cols"], "factor", g["factor"]))
        sv = np.asarray(C.scaled(v, r["log"]), float)
        for li, (L, lines, img) in enumerate(zip(g["levels"], g["lines"], g["image"])):
            L = num(L)
            n = 0
            for ln, im in zip(lines, img):
                P = pts(ln)
                n += len(P)
                nlines += 1
                steps = np.abs(np.diff(np.vstack([P, P[:1]]) if ln["closed"] else P, axis=0))
                if len(P) < 2 or (steps.size and steps.max() > 1 + 1e-12):
                    bad.append((r["rows"], r["cols"], li, "line jumps or too short", len(P)))
                    break
                for p in P:
                    e = edge_value(sv, p)
                    if e is not None and abs(e - L) > 1e-9 * max(1.0, abs(L)):
                        bad.append((r["rows"], r["cols"], li, "point off its level", list(p), e, L))
                        break
                Q = pts(im)
                if not same(Q[:, 0], (P[:, 0] + 0.5) * r["scale0"], 1e-15) or \
                        not same(Q[:, 1], (r["cols"] - P[:, 1] - 0.5) * r["scale1"], 1e-15):
                    bad.append((r["rows"], r["cols"], li, "image pixels"))
            want = crossings(sv, L)
            npts += n
            if n != want:
                bad.append((r["field"], r["rows"], r["cols"], li, f"{n} points for {want} crossed edges"))
    assert not bad, json.dumps(bad[:8], default=str)[:3000]
    return f"{len(reqs)} maps, {nlines} lines, {npts} points"


def t_words():
    """Why a map has no contour lines."""
    no = []
    for field, cmap, compare in (("density", "tab10", False), ("caustic", "viridis", False), ("streams", "viridis", True)):
        g = lamina_view([{"op": "level_plan", "field": field, "lo": 0.0, "hi": 3.0, "log": False, "compare": compare, "detail": 0,
                          "stop": 0.0, "raw": 1.0, "cmap": cmap}])[0]
        no.append(f"{field}, {cmap}{', compared' if compare else ''}: {g['why_not']}")
    words.say("a map without lines: why", no)
    # a field of classes has none either: the numbers name classes
    for field in ("caustic_class", "fold_class", "nexus_class"):
        g = lamina_view([{"op": "level_plan", "field": field, "lo": 0.0, "hi": 3.0, "log": False, "compare": False, "detail": 0,
                          "stop": 0.0, "raw": 1.0, "cmap": "viridis"}])[0]
        assert g["why_not"] == no[1].split(": ", 1)[1], (field, g["why_not"], no[1])


def t_saddles():
    """a saddle cell joins its corners as the bilinear surface does (the asymptotic decider)"""
    rng = np.random.default_rng(9)
    reqs, cells = [], []
    while len(reqs) < 400:
        a, b, c, d = rng.uniform(0, 1, 4)
        L = float(rng.uniform(0.2, 0.8))
        cs = int(a >= L) + 2 * int(b >= L) + 4 * int(c >= L) + 8 * int(d >= L)
        if cs not in (5, 10):
            continue
        v = np.array([[a, d], [b, c]])                     # (i, j): a (0,0), b (1,0), c (1,1), d (0,1)
        reqs.append({"op": "contours", "values": v.ravel().tolist(), "rows": 2, "cols": 2, "field": "divergence",
                     "lo": 0.0, "hi": 1.0, "detail": 0, "labels": False})
        cells.append((a, b, c, d))
    got = lamina_view(reqs)
    bad, n = [], 0
    for (a, b, c, d), g in zip(cells, got):
      for k, L in enumerate(g["levels"]):
        L = num(L)
        cs = int(a >= L) + 2 * int(b >= L) + 4 * int(c >= L) + 8 * int(d >= L)
        if cs not in (5, 10):
            continue
        saddle = (a * c - b * d) / (a + c - b - d)
        cut_bd = (cs == 5) == (saddle >= L)           # the lines go round b and d
        lines = [pts(x) for x in g["lines"][k]]
        n += 1

        def edge(p):  # 0 = a-b (j=0), 1 = b-c (i=1), 2 = c-d (j=1), 3 = d-a (i=0)
            return 0 if abs(p[1]) < 1e-12 else 1 if abs(p[0] - 1) < 1e-12 else 2 if abs(p[1] - 1) < 1e-12 else 3
        pairs = sorted(tuple(sorted((edge(P[0]), edge(P[-1])))) for P in lines)
        want = [(0, 1), (2, 3)] if cut_bd else [(0, 3), (1, 2)]
        if pairs != want:
            bad.append(((a, b, c, d, L), saddle, pairs, want))
    assert not bad and n > 100, json.dumps(bad[:6])
    return f"{n} saddle cells"


def t_contourpy():
    """total line length per level as contourpy's (matplotlib's tracer) on smooth maps, NaN holes included"""
    import contourpy
    rng = np.random.default_rng(4)
    reqs, planes = [], []
    for k in range(12):
        n0, n1 = int(rng.integers(60, 240)), int(rng.integers(60, 240))
        i, j = np.meshgrid(np.arange(n0), np.arange(n1), indexing="ij")
        v = np.sin(i * rng.uniform(0.03, 0.1) + 1) * np.cos(j * rng.uniform(0.03, 0.1)) + 0.002 * i
        if k % 3 == 0:
            v[rng.random(v.shape) < 0.01] = np.nan
        reqs.append(req(v, "divergence", -0.9, 0.9, target=4096, labels=False))
        planes.append(v)
    got = lamina_view(reqs)
    bad, n = [], 0
    for v, g in zip(planes, got):
        gen = contourpy.contour_generator(z=np.ma.masked_invalid(v), name="serial", corner_mask=False,
                                          line_type="Separate")
        for L, lines in zip(g["levels"], g["lines"]):
            ours = sum(np.hypot(*np.diff(np.vstack([P, P[:1]]) if ln["closed"] else P, axis=0).T).sum()
                       for ln in lines for P in [pts(ln)])
            theirs = sum(np.hypot(*np.diff(seg, axis=0).T).sum() for seg in gen.lines(num(L)))
            n += 1
            if abs(ours - theirs) > 0.005 * max(theirs, 1.0):
                bad.append((v.shape, num(L), ours, float(theirs)))
    assert not bad, json.dumps(bad[:6])
    return f"{n} levels"


def t_resolution():
    """block-averaged as far as the screen needs: a 2048-row map on 512 pixels in 4 x 4 blocks; a zoomed window at
    every cell, its lines running past the window's edge; lengths of the two agree on a smooth map"""
    n0, n1 = 2048, 96
    i, j = np.meshgrid(np.arange(n0), np.arange(n1), indexing="ij")
    v = np.sin(i / 90.0) * np.cos(j / 25.0)
    base = dict(target=512, labels=False)
    win = [600, 700, 10, 80]
    g_full, g_one, g_zoom = lamina_view([req(v, "divergence", -0.9, 0.9, **base),
                                         req(v, "divergence", -0.9, 0.9, target=4096, labels=False),
                                         req(v, "divergence", -0.9, 0.9, window=win, **base)])
    assert g_full["factor"] == 4 and g_one["factor"] == 1 and g_zoom["factor"] == 1, \
        (g_full["factor"], g_one["factor"], g_zoom["factor"])

    def length(g):      # inside a band away from the map's edges (block-averaged lines stop half a block short)
        tot = 0.0
        for lines in g["lines"]:
            for ln in lines:
                P = pts(ln)
                ok = (P[:, 0] > 4) & (P[:, 0] < n0 - 5) & (P[:, 1] > 4) & (P[:, 1] < n1 - 5)
                seg = ok[1:] & ok[:-1]
                tot += np.hypot(*np.diff(P, axis=0).T)[seg].sum()
        return tot
    lf, l1 = length(g_full), length(g_one)
    assert abs(lf - l1) < 0.01 * l1, (lf, l1)
    allp = np.vstack([pts(ln) for lines in g_zoom["lines"] for ln in lines])
    inside = (allp[:, 0] >= win[0] - 1) & (allp[:, 0] <= win[1] + 1) & (allp[:, 1] >= win[2] - 1) & \
        (allp[:, 1] <= win[3] + 1)
    assert inside.all(), "zoomed lines outside window + margin"
    assert allp[:, 0].min() < win[0] and allp[:, 0].max() > win[1] - 1, "zoomed lines stop short of the window edge"
    return f"factor 4 length {lf:.1f} vs every cell {l1:.1f}"


def t_periodic():
    """a periodic plane's lines run across its edges: a blob on the corner is one loop folded into four parts that
    meet the plane's edges, the same points as the rolled plane's closed loop; open planes stop at the last cell"""
    n0, n1 = 64, 48
    i, j = np.meshgrid(np.arange(n0), np.arange(n1), indexing="ij")
    blob = np.cos(2 * np.pi * i / n0) + np.cos(2 * np.pi * j / n1)            # peak on the corner
    band = np.sin(2 * np.pi * (i + 0.3) / n0) + 0.3 * np.cos(2 * np.pi * j / n1)
    kw = dict(target=4096, labels=False)
    g_per, g_roll, g_band, g_open = lamina_view([
        req(blob, "divergence", -1.9, 1.9, periodic=True, **kw),
        req(np.roll(blob, (n0 // 2, n1 // 2), (0, 1)), "divergence", -1.9, 1.9, **kw),
        req(band, "divergence", -1.25, 1.25, periodic=True, **kw),
        req(band, "divergence", -1.25, 1.25, **kw)])
    period = np.array([n0, n1], float)
    for k, L in enumerate(g_per["levels"]):
        per = [pts(ln) for ln in g_per["lines"][k]]
        roll = [pts(ln) for ln in g_roll["lines"][k]]
        key = lambda P, off: {tuple(np.round(np.mod(p - off, period), 9) % period) for p in P}   # noqa: E731
        a = set().union(*[key(P, 0) for P in per]) if per else set()
        b = set().union(*[key(P, period / 2) for P in roll]) if roll else set()
        if num(L) > 1.05:                # off the rolled plane's edges: the same crossings
            assert a == b, (num(L), len(a), len(b))
        if num(L) < -1.05 and per:       # the loop round the centre's trough: closed on the periodic plane too
            assert len(per) == 1 and g_per["lines"][k][0]["closed"], num(L)
        if num(L) > 1.05 and roll:      # loops round the corner peak: one closed loop when rolled, parts here
            assert all(ln["closed"] for ln in g_roll["lines"][k])
            assert len(per) == 4 and not any(ln["closed"] for ln in g_per["lines"][k]), (num(L), len(per))
            for P in per:
                assert (P[:, 0].min() < -0.5 or P[:, 0].max() > n0 - 0.5) and \
                    (P[:, 1].min() < -0.5 or P[:, 1].max() > n1 - 0.5), "a part stops short of the edges"
    across = 0
    for k in range(len(g_band["levels"])):
        for ln in g_band["lines"][k]:
            P = pts(ln)
            if P[:, 1].min() < -0.5 and P[:, 1].max() > n1 - 0.5:
                across += 1
        for ln in g_open["lines"][k]:
            P = pts(ln)
            assert P[:, 1].min() >= 0 and P[:, 1].max() <= n1 - 1
    assert across >= 2, across
    return f"{len(g_per['levels'])} corner-loop levels, {across} band lines across the plane"


def t_styles_labels():
    """the reference line (the density's mean, 0 on a diverging map) thicker, the levels below it dashed; labels on
    the longest lines of each level, the level's value, upright, on the line"""
    rng = np.random.default_rng(3)
    i, j = np.meshgrid(np.arange(120), np.arange(100), indexing="ij")
    dens = np.exp(np.sin(i / 9.0) * np.cos(j / 11.0) + 0.05 * rng.standard_normal(i.shape))
    div = np.sin(i / 9.0) * np.cos(j / 11.0)
    out = lamina_view([req(dens, "density", 0.3, 2.8), req(dens, "density", -0.5, 0.45, log=True),
                       req(div, "divergence", -0.9, 0.9, diverging=True), req(div, "divergence", -0.9, 0.9)])
    for g, ref in zip(out, (1.0, 0.0, 0.0, None)):
        lv = [num(x) for x in g["levels"]]
        for L, st in zip(lv, g["styles"]):
            if ref is None:
                assert st == {"width": 0.6, "dashed": False}, (L, st)
            elif abs(L - ref) < 1e-12:
                assert st["width"] == 1.2 and not st["dashed"], (L, st)
            else:
                assert st["width"] == 0.6 and st["dashed"] == (L < ref), (L, st)
        if ref is not None:
            assert any(abs(L - ref) < 1e-12 for L in lv), (lv, ref)
        per = {}
        for lab in g["labels"]:
            k = lab["level"]
            per[k] = per.get(k, 0) + 1
            assert lab["text"] == "%.3g" % num(g["values"][k]), (lab, g["values"][k])
            assert -90 < num(lab["angle"]) <= 90
            p = np.array([num(lab["i"]), num(lab["j"])])
            near = min(np.min(np.hypot(*(pts(ln) - p).T)) for ln in g["lines"][k])
            assert near <= 1.0, near           # on a segment: within a cell of its points
        assert per and max(per.values()) <= 2, per
    return f"{sum(len(g['labels']) for g in out)} labels"


def t_thinning():
    """crowded levels thinned (choice 25): a deep, narrow well on a log density map; at 8 screen pixels a cell and
    3 pixels the least spacing, no cell keeps more than 3 levels' lines, the kept points are the full lines' points,
    the mean line and the lines away from the well are untouched"""
    i, j = np.meshgrid(np.arange(120), np.arange(100), indexing="ij")
    r2 = (i - 40.0) ** 2 + (j - 50.0) ** 2
    dens = np.exp(0.4 * np.sin(i / 9.0) * np.cos(j / 11.0)) * (1 - 0.999 * np.exp(-r2 / (2 * 3.0 ** 2)))
    full, thin = lamina_view([req(dens, "density", -3.0, 0.5, log=True, target=960, labels=False),
                              req(dens, "density", -3.0, 0.5, log=True, target=960, labels=False, min_px=3)])
    ref = [k for k, st in enumerate(full["styles"]) if st["width"] == 1.2]
    assert len(ref) == 1, full["styles"]
    side, most = 960 / 120, 0

    def cells(g):
        per = {}
        for k, lines in enumerate(g["lines"]):
            for ln in lines:
                p = pts(ln)
                seg = list(zip(p[:-1], p[1:])) + ([(p[-1], p[0])] if ln["closed"] and len(p) > 2 else [])
                for a, b in seg:
                    c = tuple(np.floor((a + b) / 2 + 0.5).astype(int))
                    per.setdefault(c, set()).add(k)
        return per

    before, after = cells(full), cells(thin)
    crowded = sum(1 for c, ks in before.items() if len(ks) * 3 > side)
    assert crowded >= 4, f"only {crowded} crowded cells: the test map is too tame"
    for c, ks in after.items():
        assert len(ks) <= int(np.ceil(side / 3)), (c, sorted(ks))
        most = max(most, len(ks))
    for k, (fl, tl) in enumerate(zip(full["lines"], thin["lines"])):
        fp = {tuple(np.round(x, 9)) for ln in fl for x in pts(ln)}
        tp = {tuple(np.round(x, 9)) for ln in tl for x in pts(ln)}
        assert tp <= fp, f"level {k}: points that are not on the full lines"
        far = lambda S: {x for x in S if (x[0] - 40) ** 2 + (x[1] - 50) ** 2 > 15 ** 2}
        assert far(tp) == far(fp), f"level {k} changed away from the well"
        if k == ref[0]:
            assert tp == fp, "the mean line was thinned"
    dropped = sum(len(v) for v in before.values()) - sum(len(v) for v in after.values())
    assert dropped > 0
    return f"{crowded} crowded cells, {dropped} level-cells dropped, at most {most} levels a cell after"


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    check("the levels of every kind of map, the slider's factor and old stops, why not, round steps "
          "(lamina explore view level_plan == contours.py)", t_levels, required=True)
    check("contour lines: levels and colours as contours.py; every point a level crossing, every crossed "
          "edge once, image pixels", t_lines, required=True)
    words.check("the contour lines' tooltip, and why a map has none", t_words, required=True)
    check("saddle cells joined by the asymptotic decider", t_saddles, required=True)
    check("line lengths per level as contourpy's", t_contourpy, required=True)
    check("traced at the screen's resolution: blocks for a whole map, every cell zoomed in", t_resolution,
          required=True)
    check("periodic planes: lines across the edges, a corner loop folded into parts", t_periodic, required=True)
    check("reference line thicker, levels below dashed, labels", t_styles_labels, required=True)
    check("crowded levels thinned to a readable spacing (choice 25), the rest untouched", t_thinning, required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
