"""Explore's pages of the figure grid about the shapes of voids (src/app/explore_preset_void_pages.cc), on a small box made
here: voids that are ellipsoids of known axes, one over the box's edge.
  * One void from three sides: the same void across x, y and z, the density smoothed as it was found (scipy) above, the grid's
    own cells below; its shape as long along each axis as it was made; a slice moved by hand, another void from the menu;
  * Largest voids: from the largest on, one window and one range for all, each about its own centre;
  * Voids at four smoothings: each panel's density smoothed as its title says (scipy), fewer voids each time; both again after
    another smoothing;
  * Smoothed and full density: the void of the menu in the middle, also after the axis is turned, and the whole slice;
  * voids shaded by a property: one scale of colours over the panels.
Usage:  python3 tests/py_lamina_explore_void_pages_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_void_pages_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
N, BOX = 64, 80.0                            # cells a side, Mpc
CELL = BOX / N
ROOT = TMP / "data" / "Voids-Dark" / "snapdir_000" / "ps_output"
# each void's centre and its half axes along x, y and z (Mpc): from the largest on
VOIDS = [((22.0, 24.0, 56.0), (14.0, 9.0, 9.0)), ((60.0, 58.0, 20.0), (8.0, 8.0, 13.0)), ((60.0, 18.0, 58.0), (8.0, 11.0, 8.0)),
         ((24.0, 62.0, 24.0), (8.0, 8.0, 8.0)), ((1.0, 40.0, 40.0), (6.5, 6.5, 6.5))]


def near(d):
    return (np.asarray(d) + BOX / 2) % BOX - BOX / 2


def build():
    c = (np.indices((N, N, N)) + 0.5) * CELL
    rho = np.full((N, N, N), 1.6)
    for at, axes in VOIDS:
        u = np.sqrt(sum((near(c[i] - at[i]) / axes[i]) ** 2 for i in range(3)))
        inside = 0.1 + 0.3 * u ** 2
        rho = np.minimum(rho, inside + (1.6 - inside) / (1 + np.exp(-(u - 1) * 8)))
    rho *= np.exp(0.02 * np.random.default_rng(4).standard_normal(rho.shape))
    rho = (rho / rho.mean()).astype(np.float32)
    ROOT.parent.mkdir(parents=True)
    ROOT.with_name("ps_output.a_den").write_bytes(rho.tobytes())
    ROOT.with_name("ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 3, "redshift": 0.0, "periodic": True}))
    return rho.astype(float)


RHO = build()


def pages(*st):
    """The steps' pages: each {"dump": True} with the figure saved right after it."""
    for p in (LAMINA, APP):
        if not p.exists():
            raise Skip(f"./{p.name} is not built (make {p.name})")
    out = []
    for s in st:
        out.append(s)
        if s == PAGE:
            d = TMP / f"page{sum(x == PAGE for x in out)}"
            d.mkdir(exist_ok=True)
            out.append({"save_bundle": {"dir": str(d), "options": {}}})
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"window": [1400, 900]}, {"tab": 5}, {"select": str(ROOT)}, *out]}))
    p = subprocess.run([str(APP), "--root", str(TMP / "data"), "--explore-steps", str(f)], capture_output=True, text=True, timeout=600,
                       env=plain_env(TMP, **{"LAMINA_ANALYSIS_CACHE": TMP / "cache"}))
    assert p.returncode == 0, p.stderr[-2000:]
    got = [x for x in json.loads(p.stdout[p.stdout.index("["):]) if "outputs" in x]
    for k, x in enumerate(got):
        d = TMP / f"page{k + 1}"
        x["figure"] = json.loads((d / "figure.json").read_text())
        x["values"] = [np.load(d / q["values"]) for q in x["figure"]["panels"] if q]          # [vertical, horizontal]
    return got


PAGE = {"dump": True}


def smoothed(sigma):
    g = np.exp(-0.5 * (sigma * 2 * np.pi * np.fft.fftfreq(N, CELL)) ** 2)
    return np.fft.ifftn(np.fft.fftn(RHO) * g[:, None, None] * g[:, None] * g).real


def seen(cube, axis, x, y, across):
    """A cube between its cells' centres, at places of a plane across an axis: [vertical, horizontal]."""
    from scipy.ndimage import map_coordinates
    p = [None] * 3
    rest = [i for i in range(3) if i != axis]
    p[rest[1]], p[rest[0]] = np.meshgrid(y, x, indexing="ij")
    p[axis] = np.full(p[rest[0]].shape, across)
    return map_coordinates(cube, np.stack(p) / CELL - 0.5, order=3, mode="grid-wrap")


def panel_axis(q):
    return "xyz".index((set("xyz") - {n[0] for n in q["names"]}).pop())


def of_void(page, k, cube=None):
    """A panel about a void: which one, and its values those of the cube at their places (None: the grid's own cells)."""
    p, q, v = page["grid"]["panels"][k], page["figure"]["panels"][k], page["values"][k]
    c, half, axis = np.array(p["place"]["centre"]), p["place"]["half"], panel_axis(q)
    rest = [i for i in range(3) if i != axis]
    which = int(np.argmin([np.abs(near(c - np.array(at)))[rest].max() for at, _ in VOIDS]))
    assert np.abs(near(c - np.array(VOIDS[which][0])))[rest].max() < 2.5, (c, VOIDS[which])
    if cube is None:
        first = [round((c[i] - half) / CELL) for i in rest]
        rows, cols = (np.arange(f, f + v.shape[1]) % N for f in first)
        want = np.take(RHO, p["index"], axis)[np.ix_(rows, cols)].T
        np.testing.assert_allclose(v, want, rtol=1e-6)
    else:
        t = ((np.arange(v.shape[0]) + 0.5) / v.shape[0] * 2 - 1) * half
        np.testing.assert_allclose(v, seen(cube, axis, c[rest[0]] + t, c[rest[1]] + t, (p["index"] + 0.5) * CELL), rtol=0.02, atol=0.004)
    return which, axis


def own_shape(q):
    """The extent of a panel's chosen void along the two axes (Mpc)."""
    (v,) = [x for x in q["overlay"]["voids"]["shapes"] if x["chosen"]]
    pts = np.array(v["line"], float).reshape(-1, 3)[:, 1:]
    return np.ptp(pts, axis=0)


def goes(page, name, sigma=1.5625):
    p = page["presets"]
    assert p["on"] == name and not p["waiting"] and not page["status_bar"], (p["on"], p["waiting"], page["status_bar"])
    return page["grid"], page["figure"]["panels"], smoothed(sigma)


def same_window(g, own_range=False):
    assert len({p["place"]["half"] for p in g["panels"] if p}) == 1, [p["place"] for p in g["panels"] if p]
    assert own_range or len({(p["lo"], p["hi"]) for p in g["panels"] if p}) == 1, [(p["lo"], p["hi"]) for p in g["panels"] if p]


def ask(name):
    return {"set": {"grid_preset": name}}


def t_sides():
    """One void from three sides: the largest, a slice moved, another one from the menu, a slab, no voids drawn."""
    first, moved, other, slab, bare = pages(ask("void_three_sides"), PAGE, {"step": {"index": 3}}, PAGE, {"set": {"grid_void": 1}}, PAGE,
                                            {"set": {"thickness": 3}}, PAGE, {"set": {"thickness": 1}}, {"set": {"voids": False}}, PAGE)
    for page, void in ((first, 0), (other, 1)):
        g, figs, soft = goes(page, "void_three_sides")
        same_window(g, own_range=True)
        spans = {}
        for k in range(6):
            which, axis = of_void(page, k, soft if k < 3 else None)
            assert which == void and axis == k % 3, (which, axis)
            for a, x in zip([i for i in range(3) if i != axis], own_shape(figs[k])):
                spans.setdefault(a, []).append(x / 2)
        # (its shape ends where the smoothed contrast is half its centre's: a part of its own half axes, the same along each)
        part = np.array([np.mean(spans[a]) / VOIDS[void][1][a] for a in range(3)])
        assert np.ptp(part) < 0.09 and 0.8 < part.mean() < 1.05 and all(np.ptp(spans[a]) < 0.4 for a in spans), (part, spans)
        assert [x.split(",")[0].split(" plane")[0] for x in g["labels"]] == ["y–z", "x–z", "x–y"] * 2 and ["smoothed" in x for x in g["labels"]] == [True] * 3 + [False] * 3, g["labels"]
    a, b = ([p["index"] for p in x["grid"]["panels"]] for x in (first, moved))
    assert [y - x for x, y in zip(a, b)] == [3, 0, 0, 3, 0, 0], (a, b)                       # (the slice's own axis)
    of_void(moved, 0, smoothed(1.5625)), of_void(moved, 3)
    # (a slab: the mean of its cells, smoothed as a map is)
    from scipy.ndimage import gaussian_filter
    p = slab["grid"]["panels"][0]
    flat = gaussian_filter(np.mean([RHO[(p["index"] + d) % N] for d in (-1, 0, 1)], 0), 1.5625 / CELL, mode="wrap", truncate=4.0)
    c, m = p["place"]["centre"], slab["values"][0].shape[0]
    i, j = (np.arange(round((c[a] - p["place"]["half"]) / CELL), round((c[a] - p["place"]["half"]) / CELL) + m) % N for a in (1, 2))
    np.testing.assert_allclose(slab["values"][0], flat[np.ix_(i, j)].T, rtol=2e-3)
    assert not any(x and (x["overlay"]["voids"] or {}).get("shapes") for x in bare["figure"]["panels"]), "voids drawn that are not ticked"


def t_largest():
    """Largest voids: each about its own centre, to one scale, from the largest on; another axis; one scale of colours."""
    first, turned, shaded = pages(ask("largest_voids"), PAGE, {"set": {"axis": 2}}, PAGE, {"set": {"void_shade": "size"}}, PAGE)
    for page, axis in ((first, 0), (turned, 2)):
        g, figs, soft = goes(page, "largest_voids")
        same_window(g)
        assert [of_void(page, k, soft) for k in range(5)] == [(k, axis) for k in range(5)], g["labels"]
        radii = [float(re.search(r"R ([\d.]+) Mpc", x)[1]) for x in g["labels"][:5]]
        made = [np.prod(axes) ** (1 / 3) for _, axes in VOIDS]
        assert radii == sorted(radii, reverse=True) and np.ptp(np.array(radii) / made) < 0.08, (radii, made)
        assert all(sum(x["chosen"] for x in q["overlay"]["voids"]["shapes"]) == 1 for q in figs if q), "a panel without its void"
    keys = [q["overlay"]["voids"]["keys"] for q in shaded["figure"]["panels"] if q]
    scales = {json.dumps([(k.get("lo"), k.get("hi"), k.get("label"), k.get("lut")) for k in x]) for x in keys if x}
    assert len(scales) == 1, scales
    tints = {round(x["void"]): json.dumps(x.get("tint", x.get("colour"))) for q in shaded["figure"]["panels"] if q for x in q["overlay"]["voids"]["shapes"]}
    assert len(tints) == 5, tints
    return json.dumps(keys[-1])[:200]


def t_smoothings():
    """Voids at four smoothings: each panel's own density and voids, again after another smoothing."""
    first, more = pages(ask("void_smoothings"), PAGE, {"set": {"void_sigma": 2.0}}, PAGE)
    for page, sigma in ((first, 1.5625), (more, 2.0)):
        g, figs, _ = goes(page, "void_smoothings")
        counts = []
        for k, (w, label) in enumerate(zip((1, 1.5, 2, 3), g["labels"])):
            told, n = re.fullmatch(r"smoothed ([\d.]+) Mpc · (\d+) voids", label).groups()
            assert abs(float(told) - w * sigma) < 0.006, (label, w * sigma)
            v = page["values"][k]
            t = [(np.arange(m) + 0.5) * BOX / m for m in v.shape]
            np.testing.assert_allclose(v, seen(smoothed(w * sigma), 0, t[1], t[0], (g["panels"][k]["index"] + 0.5) * CELL), rtol=0.02, atol=0.004)
            counts.append(int(n))
        assert counts == sorted(counts, reverse=True) and counts[0] >= 5, counts
    return counts


def t_both():
    """Smoothed and full density: the whole slice, one void of the menu, the axis turned, another smoothing."""
    whole, one, turned, more, by_hand = pages(ask("smoothed_and_full"), PAGE, {"set": {"grid_void": 3}}, PAGE, {"set": {"axis": 1}}, PAGE, {"set": {"void_sigma": 2.5}}, PAGE,
                                           {"set": {"smooth": 4.0}}, PAGE)
    g, figs, soft = goes(whole, "smoothed_and_full")
    assert not any(p["place"] for p in g["panels"] if "place" in p) and g["layout"] == "1x2", g["panels"][0]
    np.testing.assert_allclose(whole["values"][1], RHO[g["panels"][1]["index"]].T, rtol=1e-6)
    voids = []
    assert by_hand["grid"]["labels"] == ["smoothed 4 Mpc", "full density"], by_hand["grid"]["labels"]
    for page, axis, sigma in ((one, 0, 1.5625), (turned, 1, 1.5625), (more, 1, 2.5), (by_hand, 1, 4.0)):
        g, figs, soft = goes(page, "smoothed_and_full", sigma)
        same_window(g, own_range=True)
        seen_at = [of_void(page, 0, soft), of_void(page, 1)]
        assert seen_at[0] == seen_at[1] and seen_at[0][1] == axis, seen_at
        voids.append(seen_at[0][0])
        c = np.array(g["panels"][0]["place"]["centre"])
        assert abs(near(c - np.array(VOIDS[voids[-1]][0])))[axis] < 2.5, (c, "the slice is not through the void")
        own_shape(figs[0]), own_shape(figs[1])
    assert voids == [2] * 4, voids


check("One void from three sides", t_sides)
check("Largest voids", t_largest)
check("Voids at four smoothings", t_smoothings)
check("Smoothed and full density", t_both)
sys.exit(summary())
