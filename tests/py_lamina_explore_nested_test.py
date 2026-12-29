#!/usr/bin/env python3
"""The figure grid's nested zoom geometry ('lamina explore nested', src/analysis/explore/explore_nested.*) against stored answers
(tests/golden/answers/py_lamina_explore_nested_test.json.xz, _answers.py) on many random cases: the steps' snake order, a dragged
rectangle made a square, a step's region snapped to whole cells of its grid (square and oblong grids, a parent narrower than
one cell), the plane sampled over a square, the regions step by step, the gaps, the squares and lines between the panels.
The panels' labels: tests/golden/app/py_lamina_explore_nested_test.json.
Usage:  python3 tests/py_lamina_explore_nested_test.py   (needs make lamina; exit 0 = pass)"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from _answers import Answers
from _app_golden import AppGolden
from _harness import REPO, Skip, setup, summary

TMP = Path(setup("lamina_explore_nested_", paths=("python", "tests"), mpl_agg=True))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
RNG = np.random.default_rng(7)
words = AppGolden("py_lamina_explore_nested_test", TMP)
answers = Answers("py_lamina_explore_nested_test", TMP, packed=True)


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


def random_squares(n):
    """n random rectangles, and the squares made of them."""
    rects = [list(map(float, sorted(RNG.random(2)) + sorted(RNG.random(2)))) for _ in range(n)]
    squares = nested([{"op": "square", "rect": q} for q in rects])
    return rects, squares


def t_order_square_gap():
    dims = [(r, c) for r in range(1, 5) for c in range(1, 5)]
    rects = [[0.4, 0.4, 0.2, 0.2], [0.0, 1.0, 0.0, 1.0], [0.9, 1.0, 0.0, 0.05]]
    gaps = [(z, m, T) for z in (True, False) for m in (True, False) for T in (1, 16, 100, 256, 1023, 1024, 4096)]
    order = nested([{"op": "order", "rows": r, "cols": c} for r, c in dims])
    square = nested([{"op": "square", "rect": q} for q in rects])
    gap = nested([{"op": "gap", "zoom": z, "merged": m, "T": T} for z, m, T in gaps])
    answers.hold("order", {f"{r} x {c}": o for (r, c), o in zip(dims, order)})
    more = random_squares(200)
    answers.hold("square", [[*q, *o] for q, o in zip(rects + more[0], square + more[1])])
    answers.hold("gap", [[*g, o] for g, o in zip(gaps, gap)])


def t_regions():
    cases = []
    rels = random_squares(600)[1] + [[1 / 3, 2 / 3, 1 / 3, 2 / 3]]
    for rel in rels[:-1]:
        a, b = sorted(RNG.random(2)), sorted(RNG.random(2))
        parent = list(map(float, (*a, *b)))
        if RNG.random() < 0.2:                       # a tiny parent: narrower than one cell
            u = float(RNG.random() * 0.99)
            parent = [u, u + 0.001, u, u + 0.002]
        n0 = int(RNG.choice([4, 8, 16, 33, 64, 256, 1024, 4096]))
        n1 = n0 if RNG.random() < 0.6 else int(RNG.choice([8, 17, 48, 512, 2048]))
        cases.append({"op": "region", "parent": parent, "rel": rel, "shape": [n0, n1] if RNG.random() < 0.9 else None})
    cases.append({"op": "region", "parent": [0, 1, 0, 1], "rel": rels[-1], "shape": [16, 16]})
    out = nested(cases)
    answers.hold("region", [[*o["region"], *(o["cells"] or [])] for o in out])
    steps = []
    for _ in range(40):
        n = int(RNG.integers(1, 9))
        steps.append([None] + [None if RNG.random() < 0.3 else q for q in random_squares(n - 1)[1]])
    out = nested([{"op": "regions", "rels": rels} for rels in steps])
    answers.hold("regions", out)


def t_sample():
    cases = []
    for _ in range(30):
        n0, n1 = int(RNG.integers(1, 40)), int(RNG.integers(1, 40))
        plane = RNG.standard_normal((n0, n1))
        a, b = sorted(RNG.random(2)), sorted(RNG.random(2))
        cases.append({"op": "sample", "plane": plane.ravel().tolist(), "n0": n0, "n1": n1, "region": list(map(float, (*a, *b))), "res": int(RNG.integers(1, 30))})
    out = nested(cases)
    answers.hold("sample", [np.array(o) for o in out])


def t_links():
    reqs = []
    for _ in range(80):
        rows, cols = int(RNG.integers(1, 4)), int(RNG.integers(1, 4))
        T = int(RNG.choice([64, 256, 1000, 1024]))
        order, gap, steps = nested([{"op": "order", "rows": rows, "cols": cols}, {"op": "gap", "zoom": True, "merged": False, "T": T},
                                    {"op": "regions", "rels": [None, *random_squares(rows * cols - 1)[1]]}])
        regions = [None] * (rows * cols)
        for cell, reg in zip(order, steps):
            if RNG.random() < 0.85:
                regions[cell] = reg
        if any(regions):
            reqs.append({"op": "links", "order": order, "cols": cols, "T": T, "gap": gap, "regions": regions})
    out = nested(reqs)
    answers.hold("links", out)


def t_labels():
    labels = [((0.25, 0.375, 0, 1), s, n) for s in ("point", "exact", "magnified", "pending", "")
              for n in (True, False)] + [((0.0, 1 / 2187, 0, 1), "exact", True), ((0.1, 0.7, 0, 1), "", True)]
    out = nested([{"op": "label", "region": list(r), "shown": s, "numbered": n} for r, s, n in labels])
    words.say("a step's label", [f"{s or 'no plane yet'}, {r[1] - r[0]:.4g} of the width{', numbered' if n else ''}:{o}"
                                 for (r, s, n), o in zip(labels, out)])


if __name__ == "__main__":
    answers.check("explore nested: order, square, gap", t_order_square_gap)
    answers.check("explore nested: regions on whole cells", t_regions)
    answers.check("explore nested: sampled squares", t_sample)
    answers.check("explore nested: links", t_links)
    words.check("explore nested: the steps' labels", t_labels)
    raise SystemExit(summary())
