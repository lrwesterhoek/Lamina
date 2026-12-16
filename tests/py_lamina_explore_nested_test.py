#!/usr/bin/env python3
"""The figure grid's nested zoom geometry in C++ ('lamina explore nested', src/analysis/explore_nested.*) against
tests/reference/gui/explore_grid.py: the steps' snake order, a dragged rectangle made a square, a step's region snapped to whole
cells of its grid (square and oblong grids, a parent narrower than one cell), the plane sampled over a square, the
regions step by step, the gaps, the squares and lines between the panels and the labels' magnification -- equal, not
just close, on many random cases.
Usage:  python3 tests/py_lamina_explore_nested_test.py   (needs make lamina; exit 0 = pass)"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_nested_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
RNG = np.random.default_rng(7)


def nested(reqs):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    p = subprocess.run([str(LAMINA), "explore", "nested"], input=json.dumps(reqs), capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout)
    for o in out:
        assert not (isinstance(o, dict) and "error" in o), o
    return out


def EG():
    import explore  # noqa: F401  (explore imports explore_grid: in this order, as the launcher does)
    import explore_grid
    return explore_grid


def t_order_square_gap():
    eg = EG()
    dims = [(r, c) for r in range(1, 5) for c in range(1, 5)]
    rects = [sorted(RNG.random(2)) + sorted(RNG.random(2)) for _ in range(200)]
    rects += [[0.4, 0.4, 0.2, 0.2], [0.0, 1.0, 0.0, 1.0], [0.9, 1.0, 0.0, 0.05]]
    gaps = [(z, m, T) for z in (True, False) for m in (True, False) for T in (1, 16, 100, 256, 1023, 1024, 4096)]
    out = nested([{"op": "order", "rows": r, "cols": c} for r, c in dims]
                 + [{"op": "square", "rect": list(map(float, q))} for q in rects]
                 + [{"op": "gap", "zoom": z, "merged": m, "T": T} for z, m, T in gaps])
    k = 0
    for r, c in dims:
        assert out[k] == eg.zoom_order(r, c), (r, c, out[k])
        k += 1
    for q in rects:
        assert tuple(out[k]) == eg.zoom_square(*map(float, q)), (q, out[k])
        k += 1
    for z, m, T in gaps:
        want = eg.grid_gap({"zoom": {"x": 1} if z else None, "merged": m}, T)
        assert out[k] == want, (z, m, T, out[k], want)
        k += 1


def t_regions():
    eg = EG()
    cases = []
    for _ in range(600):
        a, b = sorted(RNG.random(2)), sorted(RNG.random(2))
        parent = (float(a[0]), float(a[1]), float(b[0]), float(b[1]))
        if RNG.random() < 0.2:                       # a tiny parent: narrower than one cell
            u = float(RNG.random() * 0.99)
            parent = (u, u + 0.001, u, u + 0.002)
        rel = eg.zoom_square(*map(float, sorted(RNG.random(2)) + sorted(RNG.random(2))))
        n0 = int(RNG.choice([4, 8, 16, 33, 64, 256, 1024, 4096]))
        n1 = n0 if RNG.random() < 0.6 else int(RNG.choice([8, 17, 48, 512, 2048]))
        cases.append((parent, rel, (n0, n1) if RNG.random() < 0.9 else None))
    cases.append(((0, 1, 0, 1), eg.ZOOM_DEFAULT, (16, 16)))
    out = nested([{"op": "region", "parent": list(p), "rel": list(r), "shape": list(s) if s else None}
                  for p, r, s in cases])
    for (p, r, s), o in zip(cases, out):
        reg, cells = eg.zoom_region(p, r, s)
        assert tuple(o["region"]) == tuple(reg), (p, r, s, o, reg)
        assert (o["cells"] is None) == (cells is None) and (cells is None or tuple(o["cells"]) == tuple(cells)), \
            (p, r, s, o, cells)
    rels_sets = []
    for _ in range(40):
        n = int(RNG.integers(1, 9))
        rels_sets.append([None] + [None if RNG.random() < 0.3 else
                                   eg.zoom_square(*map(float, sorted(RNG.random(2)) + sorted(RNG.random(2))))
                                   for _ in range(n - 1)])
    out = nested([{"op": "regions", "rels": [None if x is None else list(x) for x in rels]} for rels in rels_sets])
    for rels, o in zip(rels_sets, out):
        assert [tuple(x) for x in o] == [tuple(x) for x in eg.zoom_regions(rels)], (rels, o)


def t_sample():
    eg = EG()
    cases = []
    for _ in range(30):
        n0, n1 = int(RNG.integers(1, 40)), int(RNG.integers(1, 40))
        plane = RNG.standard_normal((n0, n1))
        a, b = sorted(RNG.random(2)), sorted(RNG.random(2))
        cases.append((plane, (float(a[0]), float(a[1]), float(b[0]), float(b[1])), int(RNG.integers(1, 30))))
    out = nested([{"op": "sample", "plane": p.ravel().tolist(), "n0": p.shape[0], "n1": p.shape[1],
                   "region": list(r), "res": res} for p, r, res in cases])
    for (p, r, res), o in zip(cases, out):
        want = eg.sample_region(p, r, res)
        assert np.array_equal(np.asarray(o).reshape(res, res), want), (r, res)


def t_links_labels():
    eg = EG()
    reqs, wants = [], []
    for _ in range(80):
        rows, cols = int(RNG.integers(1, 4)), int(RNG.integers(1, 4))
        order = eg.zoom_order(rows, cols)
        T = int(RNG.choice([64, 256, 1000, 1024]))
        regions, items = [None] * (rows * cols), [None] * (rows * cols)
        reg = (0.0, 1.0, 0.0, 1.0)
        for k, cell in enumerate(order):
            if k:
                reg = eg.zoom_region(reg, eg.zoom_square(*map(float, sorted(RNG.random(2)) + sorted(RNG.random(2)))),
                                     (64, 64))[0]
            if RNG.random() < 0.85:
                regions[cell] = reg
                items[cell] = {"img": np.zeros((T, T)), "region": reg}
        if not any(items):
            continue
        req = {"zoom": {"order": order}, "cols": cols, "rows": rows, "merged": False}
        gap = eg.grid_gap(req, T)
        reqs.append({"op": "links", "order": order, "cols": cols, "T": T, "gap": gap,
                     "regions": [None if r is None else list(r) for r in regions]})
        wants.append(eg.grid_zoom_links(req, items, max_tile=T))
    labels = [((0.25, 0.375, 0, 1), s, n) for s in ("point", "exact", "magnified", "pending", "")
              for n in (True, False)] + [((0.0, 1 / 2187, 0, 1), "exact", True), ((0.1, 0.7, 0, 1), "", True)]
    out = nested(reqs + [{"op": "label", "region": list(r), "shown": s, "numbered": n} for r, s, n in labels])
    for o, w in zip(out, wants):
        assert [tuple(x) for x in o["rects"]] == [tuple(x) for x in w["rects"]], (o, w)
        assert [tuple(x) for x in o["lines"]] == [tuple(x) for x in w["lines"]], (o, w)
        assert [tuple(x) for x in o["tiles"]] == [tuple(x) for x in w["tiles"]], (o, w)
        assert (o["T"], o["gap"]) == (w["T"], w["gap"])
    diff = {"outs": {"a"}, "sims": {"s"}, "quantities": {"q"}, "by_prefix": False}
    for (r, s, n), o in zip(labels, out[len(reqs):]):
        it = {"output": None, "zoom_step": 2, "region": r, "zoom_shown": s or None}
        import explore_grid
        base = "T"
        orig = explore_grid.panel_label
        explore_grid.panel_label = lambda it, diff: base
        try:
            want = explore_grid.grid_label(it, diff, numbered=n)
        finally:
            explore_grid.panel_label = orig
        want = want[len(f"3 · {base}") if n else len(base):]
        assert o == want, (r, s, n, o, want)


if __name__ == "__main__":
    check("explore nested: order, square, gap", t_order_square_gap)
    check("explore nested: regions on whole cells", t_regions)
    check("explore nested: sampled squares", t_sample)
    check("explore nested: links and labels", t_links_labels)
    raise SystemExit(summary())
