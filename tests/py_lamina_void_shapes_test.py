"""The voids in their own shapes (src/analysis/explore/void_shapes.cc, `lamina explore voids` with a table), on a small box made here
of five deep places: two that lie apart, one across the box's face, and two so near each other that they are one void. Against the
table's cells in numpy: which void each basin counts to, its edge at half its depth, its size, that of its whole basin, its lowest wall,
its surroundings and its roundness; the voids of a catalogue the same way, the shallow ones with the void behind their wall; and what
planes cut: every pixel inside the voids' own cells but for those at an edge, no pixel in two voids.
Usage:  python3 tests/py_lamina_void_shapes_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_void_shapes_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
G, BOX, SIGMA = 64, 64.0, 1.5
CELL = BOX / G
ROOT = TMP / "Shapes-Dark" / "snapdir_000" / "ps_output"
# x, y, z, how deep, how wide (the fourth beside the third, over a low wall)
WELLS = np.array([[16, 20, 24, 0.80, 5.0], [1, 46, 30, 0.75, 5.5], [40, 40, 44, 0.85, 5.0], [50, 40, 44, 0.79, 4.5], [40, 12, 10, 0.60, 6.0]])


def away(p):
    c = (np.indices((G, G, G)) + 0.5) * CELL
    return np.sqrt(sum(((c[a] - p[a] + BOX / 2) % BOX - BOX / 2) ** 2 for a in range(3)))


def build():
    rho = 1.3 + 0.05 * np.cos(2 * np.pi * (np.indices((G, G, G)) + 0.37) / 16).prod(0) * (1 + 0.5 * np.sin(2 * np.pi * (np.indices((G, G, G))[0] + 3) / 64))
    for x, y, z, deep, wide in WELLS:
        rho -= 1.3 * deep * np.exp(-0.5 * (away((x, y, z)) / wide) ** 4)
    ROOT.parent.mkdir(parents=True)
    np.maximum(rho, 0.02).astype(np.float32).tofile(f"{ROOT}.a_den")
    Path(f"{ROOT}.gui.json").write_text(json.dumps({"dim": 3, "periodic": True, "estimator": "ps", "box_mpc": [0.0, BOX] * 3, "redshift": 0.0}))


def lamina(*args, stdin=None):
    p = subprocess.run([str(LAMINA), *map(str, args)], input=stdin, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


def numbers(v):
    return np.array([np.nan if x is None else float(x) for x in v])


def ask(**r):
    a = json.loads(lamina("explore", "voids", stdin=json.dumps([r])))[0]
    assert "error" not in a, a
    return a


TREE = TMP / "tree.h5"


def table():
    if not TREE.exists():
        lamina("void-tree", f"{ROOT}.a_den", "-o", TREE, "--smooth-mpc", SIGMA, "--cells", 256)
    with h5py.File(TREE) as h:
        return {k: h[k][()] for k in h if hasattr(h[k], "shape")}


def owners(t, own):
    """The void every basin counts to: its own, else that of the one behind its lowest wall, and so on."""
    of = np.full(len(own), -1)
    for b in range(len(own)):
        at, steps = b, 0
        while own[at] < 0 and t["across"][at] >= 0 and steps < len(own):
            at, steps = t["across"][at], steps + 1
        of[b] = own[at]
    return of


def held(a, t, of, centre):
    """The answer against the table's cells: 'of' as recounted here, and the voids' centres. The rows that have a shape."""
    assert (np.array(a["of"]) == of).all(), np.flatnonzero(np.array(a["of"]) != of)
    level, radius, whole, around, about = (numbers(a[k]) for k in ("level", "radius", "whole", "around", "round"))
    void, rows = of[t["cells_label"]], np.flatnonzero(np.isfinite(level))
    inside = (void >= 0) & (t["cells_delta"] < np.append(level, np.nan)[void])
    x = (np.indices((G, G, G)).reshape(3, -1).T + 0.5) * CELL
    for k in rows:
        mine = inside & (void == k)
        assert np.isclose(4 / 3 * np.pi * radius[k] ** 3, mine.sum() * CELL ** 3), (k, radius[k], mine.sum())
        assert np.isclose(4 / 3 * np.pi * whole[k] ** 3, (void == k).sum() * CELL ** 3), (k, whole[k])
        d = x - centre[k]
        d -= BOX * np.round(d / BOX)
        near = (d ** 2).sum(1) < min(3 * radius[k], BOX / 2) ** 2
        assert abs(t["cells_delta"].ravel()[near].mean() - around[k]) < 0.04, (k, t["cells_delta"].ravel()[near].mean(), around[k])
        if mine.sum() >= 8:
            w = np.linalg.eigvalsh(np.cov(d[mine.ravel()].T, bias=True))
            assert np.isclose(about[k], np.sqrt(max(w[0], 0) / w[2]), rtol=1e-6), (k, about[k], w)
    return rows, void, inside


def t_tree():
    """A table's basins: the shallow ones count to the void behind their lowest wall."""
    t = table()
    depth = np.abs(np.log1p(t["delta"]))
    with np.errstate(invalid="ignore"):
        own = np.where(np.log(t["ratio"]) < 0.1 * depth, -1, np.arange(len(depth)))
    of = owners(t, own)
    a = ask(table=str(TREE))
    rows, void, _ = held(a, t, of, t["pos_mpc"])
    level = numbers(a["level"])
    assert np.allclose(level[rows], 0.5 * t["delta"][rows])
    # the four deep places, and the fifth in one void with the fourth
    deep = [k for k in rows if t["delta"][k] < -0.3]
    of_well = [int(void[tuple((w[:3] / CELL).astype(int) % G)]) for w in WELLS]
    assert len(deep) == 4 and set(of_well) == set(deep) and of_well[2] == of_well[3], (deep, of_well)
    assert (own < 0).any() and (np.unique(of) >= 0).all(), "no shallow basin here"
    return f"{len(own)} basins, {(own < 0).sum()} of them no void of their own"


def catalogue():
    p = TMP / "voids.json"
    if not p.exists():
        p.write_text(lamina("voids", f"{ROOT}.a_den", "--json", "--smooth-mpc", SIGMA, "--cache-dir", TMP / "cache"))
    return p, json.loads(p.read_text().strip().splitlines()[-1])


def t_catalogue():
    """The voids of a catalogue: a basin is that of the void whose centre is its own; each void at most one."""
    t = table()
    path, c = catalogue()
    centre, delta = np.reshape(c["centres_mpc"], (-1, 3)), numbers(c["delta"])
    whole = json.loads(lamina("explore", "voids", stdin=json.dumps([{"catalogue": str(path), "slices": []}])))[0]
    own = np.full(len(t["delta"]), -1)
    for k in np.flatnonzero(np.array(whole["shown"], bool) & (delta < 0)):
        d = t["pos_mpc"] - centre[k]
        d = np.sqrt(((d - BOX * np.round(d / BOX)) ** 2).sum(1))
        assert d.min() < 0.75 * CELL, (k, d.min())
        b = int(d.argmin())
        if own[b] < 0 or delta[k] < delta[own[b]]:
            own[b] = k
    a = ask(table=str(TREE), catalogue=str(path))
    rows, void, _ = held(a, t, owners(t, own), centre)
    row_of = {int(k): b for b, k in enumerate(own) if k >= 0}
    assert np.allclose(numbers(a["level"])[rows], [0.5 * t["delta"][row_of[k]] for k in rows])
    assert np.allclose(numbers(a["wall"])[rows], [t["ratio"][row_of[k]] for k in rows], equal_nan=True)
    return f"{len(rows)} of {len(delta)} voids have a shape"


def t_planes():
    """What a plane cuts, out to the edge and wall to wall: the void of each pixel."""
    t = table()
    a0 = ask(table=str(TREE))
    of, level = np.array(a0["of"]), numbers(a0["level"])
    void = of[t["cells_label"]]
    inside = np.where(t["cells_delta"] < np.append(level, np.nan)[void], void, -1)
    basin = np.where(np.isfinite(np.append(level, np.nan)[void]), void, -1)
    n, asked = 4 * G, []
    for axis, position in ((0, 16.5), (1, 40.5), (2, 44.5), (0, 0.5), (2, 10.5)):
        asked += [{"axis": axis, "position": position, "n": n, "wall": wall} for wall in (False, True)]
    got = ask(table=str(TREE), planes=asked)["planes"]
    drawn = 0
    for q, p in zip(asked, got):
        assert p["twice"] < 2e-3 * n * n, (q, p["twice"])                                   # (where three voids meet)
        mine = numbers(p["in"]).reshape(n, n)[::-1].T                                      # (y down; then the first axis along the rows)
        cells = np.take(basin if q["wall"] else inside, int(q["position"] / CELL), q["axis"]).repeat(4, 0).repeat(4, 1)
        edge = np.zeros((n, n), bool)
        for ax in (0, 1):
            for by in range(-6, 7):
                edge |= np.roll(cells, by, ax) != cells
        # (a part smaller than the smoothing is left out)
        small = np.isin(cells, [k for k in np.unique(cells) if (cells == k).sum() < 64])
        off = (mine != cells) & ~edge & ~small
        assert off.mean() < 2e-3, (q, off.sum(), np.unique(cells[off]), np.unique(mine[off]))
        kept = {k for k in np.unique(cells) if k >= 0 and (cells == k).sum() * (CELL / 4) ** 2 > 12 * SIGMA ** 2}
        assert kept <= {x[0] for x in p["pieces"]}, (q, kept)
        for k, x, y, area in p["pieces"]:
            got_area = (mine == k).sum() * (CELL / 4) ** 2
            assert area > 0 and (got_area > 0 or area < 2 * SIGMA ** 2), (q, k, area)
        drawn += len(p["pieces"])
    return f"{len(got)} planes, {drawn} parts of voids"


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    build()
    check("a table's voids: which basins, their edges, sizes, surroundings and roundness", t_tree, required=True)
    check("a catalogue's voids: the same", t_catalogue, required=True)
    check("what a plane cuts of them", t_planes, required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
