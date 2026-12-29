"""Two of the 3D view's presets (src/analysis/explore/void_bodies.cc, presets3d.cc; the 3D tab's Preset menu), on small boxes made here:
  * Fate of voids: every void's body recounted in numpy from the cells of the 'lamina basins' table, its level a fifth of the
    way up to its walls; each drawn body lies in one void, has the colour of that void's class, and the numbers of each are
    the table's own counts less the voids too small to draw; the surfaces lie on the level and close, also across the
    box's faces;
  * Voids inside a void: a void with seven others inside it, their depths and walls set here: the count, each wall's
    lowest point and its density over the centre's against a flood in numpy; neighbours unlike in colour and side by side,
    all within the glass; a void with none inside it;
  * the graphics card's picture is the CPU's (where there is one);
  * the app: both chosen from the menu, the Later menu, another void, another smoothing, the state, the names of the saved
    pictures, their lines as wide for their size; two outputs of one redshift; what is said without a later snapshot,
    without the particles, or when the table was refused, killed or cut short.
Usage:  python3 tests/py_lamina_presets3d_more_b_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from _app_golden import only_programs
from _harness import REPO, Skip, check, gpu_env, setup, summary

TMP = Path(setup("lamina_presets3d_b_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N, G, BOX, H0 = 40, 80, 80.0, 0.6774                     # particles and cells a side, Mpc
CELL = BOX / G
RUN, NEST = TMP / "data" / "Grow-Dark", TMP / "data" / "Nest-Dark" / "snapdir_000" / "ps_output"
BARE = TMP / "bare" / "ps_output"                       # grids alone
SNAPS = {"010": (0.25, 1.5), "020": (0.5, 2.6), "040": (1.0, 4.4)}          # snapshot: scale factor, rms displacement
SIGMA, NEST_SIGMA = 2.5, 1.5                             # Mpc: the fates' own in this box; the nest's
CORNER = np.dtype([("x", "<f4", 3), ("n", "u1", 4), ("c", "u1", 4)])
BALL = np.dtype([("x", "<f4", 3), ("r", "<f4"), ("c", "u1", 4)])
LIVES, MERGED, COLLAPSED = "Lives on", "Merged", "Collapsed"
CLASS = {0: LIVES, 1: LIVES, 2: MERGED, 3: COLLAPSED}      # the table's grows, shrinks, merged, crushed


# ------------------------------------------------------------------------------------------------- the boxes
def grids(root, rho, z):
    root.parent.mkdir(parents=True, exist_ok=True)
    root.with_name("ps_output.a_den").write_bytes(rho.astype(np.float32).tobytes())
    root.with_name("ps_output.gui.json").write_text(json.dumps({"dim": 3, "periodic": True, "estimator": "ps", "box_mpc": [0.0, BOX] * 3, "redshift": z}))


def snapshot(path, x, a, total=None):
    import h5py
    with h5py.File(path, "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["Time"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = BOX * 1000, a, 1 / a - 1, H0, H0
        h["Omega0"], h["OmegaLambda"], h["MassTable"] = 0.3089, 0.6911, np.array([0, 0.5, 0, 0, 0, 0])
        h["NumPart_ThisFile"] = np.array([0, len(x), 0, 0, 0, 0], np.int64)
        h["NumPart_Total"] = np.array([0, total or len(x), 0, 0, 0, 0], np.int64)
        f["PartType1/Coordinates"] = np.mod(x, BOX) * 1000
        f["PartType1/ParticleIDs"] = np.arange(1, len(x) + 1, dtype=np.uint64)


def cic(x):
    u = x / BOX * G - 0.5
    i = np.floor(u).astype(int)
    f = u - i
    rho = np.zeros(G ** 3)
    for c in np.ndindex(2, 2, 2):
        w = np.prod(np.where(c, f, 1 - f), axis=1)
        at = (i + c) % G
        rho += np.bincount((at[:, 0] * G + at[:, 1]) * G + at[:, 2], w, G ** 3)
    return (rho / rho.mean()).reshape(G, G, G)


# the nest: a large void across the box's face at x = 0, seven deeper places in it; a void with none inside beside it,
# and a passage between the two, less dense than all around them: where the voids join into one network
MIDDLE = np.array([2.0, 30.0, 34.0])
WELLS = np.array([[0, 0, 0, 0.02], [7, 0.5, 0, 0.06], [-7, 0, 0.5, 0.04], [0, 7.5, 0.5, 0.08], [0.5, -7, 0, 0.05], [0, 0.5, 7, 0.03], [0.5, 0, -7.5, 0.10]])
LONE = np.array([40.0, 32.0, 34.0])


def away(c, p):
    return np.sqrt(sum(((c[a] - p[a] + BOX / 2) % BOX - BOX / 2) ** 2 for a in range(3)))


def build():
    rng = np.random.default_rng(7)
    k = 2 * np.pi * np.fft.fftfreq(N)
    kz = 2 * np.pi * np.fft.rfftfreq(N)
    K = np.stack(np.meshgrid(k, k, kz, indexing="ij"))
    k2 = (K ** 2).sum(0)
    k2[0, 0, 0] = 1
    phi = np.fft.rfftn(rng.normal(size=(N, N, N))) * k2 ** -1.6 * np.exp(-k2 * 1.0)
    phi[0, 0, 0] = 0
    psi = np.stack([np.fft.irfftn(1j * K[a] * phi, (N, N, N), (0, 1, 2)) for a in range(3)], -1).reshape(-1, 3)
    psi /= psi.std()
    lattice = (np.indices((N, N, N)).reshape(3, -1).T + 0.5) * BOX / N
    for s, (a, amp) in SNAPS.items():
        root = RUN / f"snapdir_{s}" / "ps_output"
        x = lattice + amp * psi
        grids(root, cic(np.mod(x, BOX)), 1 / a - 1)
        snapshot(root.with_name(f"combined_{s}.hdf5"), x, a)
        if s == "010":
            grids(BARE, cic(np.mod(x, BOX)), 1 / a - 1)
    c = (np.indices((G, G, G)) + 0.5) * CELL
    rho = 0.55 + 1.05 / (1 + np.exp(-(away(c, MIDDLE) - 11.5) / 0.8))                            # 0.55 within the large void
    for x, y, z, low in WELLS:
        rho -= (0.55 - low) * np.exp(-0.5 * (away(c, MIDDLE + [x, y, z]) / 1.8) ** 2)
    rho = np.minimum(np.maximum(rho, 0.02), 0.1 + 1.5 / (1 + np.exp(-(away(c, LONE) - 6) / 0.8)))
    pipe = np.exp(-0.5 * ((c[1] - 31) ** 2 + (c[2] - 34) ** 2) / 3.0 ** 2) / (1 + np.exp((away(c, (MIDDLE + LONE) / 2) - 18) / 0.8))
    rho = np.minimum(rho, 1.6 - 0.8 * pipe)
    rho *= 1 + 0.3 * np.cos(2 * np.pi * (c + 0.02) / 8).prod(0)      # (many shallow ones around them; without the shift each has eight lowest cells alike)
    grids(NEST, rho, 0.0)
    snapshot(NEST.with_name("combined_000.hdf5"), lattice[:1000], 1.0, total=256 ** 3)       # (so many that the noise is next to none)


build()


# ------------------------------------------------------------------------------------------------- lamina
def lamina(*args, stdin=None):
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")
    p = subprocess.run([str(LAMINA), *map(str, args)], input=stdin, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


def ask(root, **r):
    return json.loads(lamina("explore", "volume", "--dir", root.parent, stdin=json.dumps([{"op": "preset", "output": str(root), "lo": [0, 0, 0], "hi": [BOX] * 3, "detail": 64, **r}])))[0]


def shapes(root, **r):
    p = TMP / "shapes"
    a = ask(root, shapes=str(p), **r)
    assert "why" not in a and "error" not in a, a
    return a, np.fromfile(f"{p}.corners", CORNER), np.fromfile(f"{p}.tri", "<u4").reshape(-1, 3), np.fromfile(f"{p}.balls", BALL)


def read(path, *names):
    import h5py
    with h5py.File(path) as h:
        return [h[n][()] for n in names]


FATES, TREE = TMP / "fates.h5", TMP / "tree.h5"


def fates_table():
    """followed from the second snapshot, the others the latest first: as the app asks for it"""
    if not FATES.exists():
        lamina("basins", *(RUN / f"snapdir_{s}" / "ps_output.a_den" for s in ("010", "040", "020")), "-o", FATES, "--smooth-mpc", SIGMA, "--cells", 256)
    return FATES


def tree_table():
    if not TREE.exists():
        lamina("void-tree", NEST.with_name("ps_output.a_den"), "-o", TREE, "--smooth-mpc", NEST_SIGMA, "--cells", 256)
    return TREE


def pieces(corners, tri):
    """The connected pieces of the drawn triangles, and whether each edge has as many triangles one way as the other."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, same = np.unique(np.round(corners["x"], 4), axis=0, return_inverse=True)
    t = same.ravel()[tri]
    n = int(same.max()) + 1
    k, lab = connected_components(coo_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (n, n)), directed=False)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    way = np.sign(e[:, 1] - e[:, 0])                         # (none: a sliver whose corners are one within the rounding)
    e = np.sort(e, 1)
    _, at = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True)
    open_edge = np.bincount(at.ravel(), way)[at.ravel()] != 0
    closed = np.ones(k, bool)
    closed[lab[e[open_edge][:, 0]]] = False
    return k, lab[t[:, 0]], closed


def solid(corners, tri):
    """The volume within closed triangles, by the divergence theorem."""
    p = corners["x"].astype(float)[tri]
    return -float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


def t_fates():
    """Each void's body and colour against the table's cells and classes."""
    from scipy.ndimage import binary_dilation, map_coordinates
    lab, d, dc = read(fates_table(), "cells_label", "cells_delta", "delta")
    d, nv = d.astype(float), len(dc)
    s, k = np.zeros(nv), np.zeros(nv)
    border = np.zeros(lab.shape, bool)
    for ax in range(3):
        l2, d2 = np.roll(lab, -1, ax), np.roll(d, -1, ax)
        e = lab != l2
        border |= e | np.roll(e, 1, ax)
        for who in (lab[e], l2[e]):
            s += np.bincount(who, np.log(1 + np.maximum(d, d2)[e]), nv)
            k += np.bincount(who, minlength=nv)
    level = np.minimum(0, dc + 0.2 * (np.exp(s / k) - 1 - dc))
    cells = np.bincount(lab[(d < level[lab]) & (dc < 0)[lab]], minlength=nv)
    counts = {}
    for later in (1, 2):
        cls, total = read(FATES, f"snap{later}_cls", f"snap{later}_class_counts")
        assert (np.bincount(cls[dc < 0], minlength=5)[:4] == total[:4]).all(), (np.bincount(cls), total)      # (over the mean: no voids)
        r, c, tri, _ = shapes(RUN / "snapdir_010" / "ps_output", id="fates", table=str(FATES), later=later)
        assert r["head"] == f"At z = {[0, 1][later - 1]:.2f}" and r["smoothing"] == SIGMA, r
        names = {tuple(m["rgb"]): m["text"] for m in r["key"]}
        assert list(names.values()) == [LIVES, MERGED, COLLAPSED], names
        n, piece, closed = pieces(c, tri)
        x = c["x"].astype(float)[tri]
        out = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
        out *= -1                                                                          # (seen from outside a triangle turns clockwise)
        assert (out * (c["n"][tri[:, 0]][:, :3] / 127.5 - 1)).sum(1).mean() > 0.9
        x = x.mean(1)
        at = np.floor((x - 0.8 * CELL * out) / CELL).astype(int) % G                     # (just inside)
        within = lab[tuple(at.T)]
        drawn = {}
        for p in range(n):
            m = piece == p
            v, many = np.unique(within[m], return_counts=True)
            assert many.max() > 0.6 * many.sum(), (p, v, many)
            colour = {names[tuple(int(b) for b in q)] for q in np.unique(c["c"][tri[m][:, 0]][:, :3], axis=0)}
            drawn.setdefault(int(v[many.argmax()]), set()).update(colour)
        assert all(drawn[v] == {CLASS[int(cls[v])]} for v in drawn), {v: (drawn[v], int(cls[v])) for v in drawn if drawn[v] != {CLASS[int(cls[v])]}}
        shown = np.isin(np.arange(nv), list(drawn))
        assert shown[cells >= 14].all() and not shown[cells < 8].any(), (cells[~shown], cells[shown].min())
        for want in (LIVES, MERGED, COLLAPSED):
            of = [f for f, w in CLASS.items() if w == want]
            left = int((np.isin(cls, of) & ~shown & (dc < 0)).sum())
            assert sum(drawn[v] == {want} for v in drawn) == int(total[of].sum()) - left, (want, total, left)
            counts[later, want] = int(total[of].sum())
        # the surface on the level where no neighbour is near; whole but for the cuts at the box's faces
        free = ~binary_dilation(np.pad(border, 2, mode="wrap"), iterations=2)[2:-2, 2:-2, 2:-2][tuple((np.floor(x / CELL).astype(int) % G).T)]
        who = np.array([max(drawn, key=lambda v: 0)] * n)
        for p in range(n):
            v, many = np.unique(within[piece == p], return_counts=True)
            who[p] = v[many.argmax()]
        here = map_coordinates(np.pad(d, 2, mode="wrap"), (x / CELL - 0.5 + 2).T, order=1)
        off = (here - level[who[piece]])[free]
        assert free.sum() > 500 and np.abs(np.median(off)) < 0.02 and np.abs(off).mean() < 0.05, (free.sum(), np.median(off), np.abs(off).mean())
        face = np.array([(np.abs(x[piece == p] - BOX * np.round(x[piece == p] / BOX)).min() < 0.6 * CELL) for p in range(n)])
        assert closed[~face].all() and (~closed).any(), (closed.sum(), face.sum())
    assert counts[1, LIVES] and counts[1, MERGED] and counts[1, COLLAPSED], f"this box has no void of a class: {counts}"
    assert counts[1, LIVES] < counts[2, LIVES], counts                                     # (fewer are left later)


def flood(s, below):
    """The minima of s, the wall of each to a deeper one and where it is: cells below 'below' added from the lowest up."""
    n, v = s.shape[0], s.ravel()
    order = np.flatnonzero(v < below)
    order = order[np.argsort(v[order], kind="stable")]
    owner, up, deep, wall, at, across = np.full(v.size, -1), [], [], [], [], []

    def top(x):
        while up[x] != x:
            x = up[x]
        return x
    step = [o for o in np.ndindex(3, 3, 3) if o != (1, 1, 1)]
    for q in order:
        i, j, k = q // n // n, q // n % n, q % n
        near = {top(owner[c]) for c in (((i + a - 1) % n * n + (j + b - 1) % n) * n + (k + e - 1) % n for a, b, e in step) if owner[c] >= 0}
        if not near:
            owner[q] = len(up)
            up.append(len(up)), deep.append(q), wall.append(np.nan), at.append(-1), across.append(-1)
            continue
        first = min(near, key=lambda x: v[deep[x]])
        for x in near - {first}:
            up[x], wall[x], at[x], across[x] = first, v[q], q, first
        owner[q] = first
    return np.array(deep), np.array(wall), np.array(at), np.array(across)


def place(q):
    return (np.stack(np.unravel_index(q, (G,) * 3), -1) + 0.5) * CELL


def apart(a, b):
    d = np.asarray(a, float) - b
    return np.sqrt(((d - BOX * np.round(d / BOX)) ** 2).sum(-1))


VOIDS = [[*map(float, np.mod(p, BOX)), 6.0] for p in (LONE, MIDDLE, MIDDLE + WELLS[3, :3])]


def t_inside():
    """The voids inside the nest: their number, walls and bodies."""
    import h5py
    from scipy.ndimage import gaussian_filter
    rho = np.fromfile(NEST.with_name("ps_output.a_den"), np.float32).reshape(G, G, G).astype(float)
    s = gaussian_filter(rho / rho.mean(), NEST_SIGMA / CELL, mode="wrap", truncate=8) - 1
    table = str(tree_table())
    with h5py.File(table) as h:
        network, above = h.attrs["network_density"], h["above_noise"][()]
    deep, wall, where, _ = flood(s, network - 1)
    mine = [v for v in range(len(deep)) if apart(place(deep[v]), MIDDLE) < 10]
    ins = [v for v in mine if wall[v] < -0.5]
    assert len(mine) == 7 and len(ins) == 6, (len(mine), len(ins), network, np.sort(above))
    q = {"id": "inside", "table": table, "voids": VOIDS}
    a = ask(NEST, **q, row=-1, inside=True)                                                # the one with the most: the nest
    assert a["row"] == 1, a
    lo, hi = np.array(a["lo"]), np.array(a["hi"])
    to = MIDDLE + BOX * np.round(((lo + hi) / 2 - MIDDLE) / BOX)
    assert (lo < to - 9).all() and (hi > to + 9).all() and (hi - lo < 42).all(), a
    assert ask(NEST, **q, row=2, inside=True)["lo"] == a["lo"], "a void inside it opens the same one"
    hidden = [VOIDS[0], [*VOIDS[1], False], VOIDS[2]]                                      # (the nest's own not on the map: one inside it)
    assert ask(NEST, **dict(q, voids=hidden), row=-1, inside=True)["row"] == 2
    middle, half = (lo + hi) / 2, 0.55 * (hi - lo).max()                                   # (past the box's face)
    assert middle[0] - half < 0
    r, c, tri, balls = shapes(NEST, **q, row=1, **{"lo": (middle - half).tolist(), "hi": (middle + half).tolist()})
    assert r["note"] == "6 voids inside" and len(balls) == 6 and r["bar"]["lo"] == 1, r
    start = np.array(r["window"][0])                                                       # (on the cells)
    got = balls["x"] + start
    far = np.array([apart(place(where[ins]), p) for p in got])
    assert sorted(far.argmin(1)) == list(range(6)) and far.min(1).max() < 1.01 * CELL, far.min(1)
    ratio = ((1 + wall) / (1 + s.ravel()[deep]))[ins][far.argmin(1)]
    f = np.clip((ratio - 1) / (r["bar"]["hi"] - 1), 0, 1)
    ramp = np.array([[0, 255, 255, 255], [0.35, 255, 214, 120], [0.7, 255, 90, 50], [1, 190, 10, 40]])
    want = np.stack([np.interp(f, ramp[:, 0], ramp[:, i]) for i in (1, 2, 3)], 1)
    assert np.abs(want - balls["c"][:, :3]).max() < 5, (ratio, want, balls["c"])
    # the glass and the seven bodies, all whole, none in another
    n, piece, closed = pieces(c, tri)
    clear = np.array([c["n"][tri[piece == p][0, 0], 3] == 255 for p in range(n)])
    size = np.array([solid(c, tri[piece == p]) for p in range(n)])
    assert closed.all() and (~clear).sum() == 7, (closed, clear, size)
    assert size[~clear].min() > 100 and size[~clear].sum() < size[clear].sum() < 12000, size
    x = c["x"].astype(float) + start
    glass = x[np.unique(tri[clear[piece]])]
    colour, centre = {}, {}
    for p in np.flatnonzero(~clear):
        own = x[np.unique(tri[piece == p])]
        assert (own.min(0) > glass.min(0)).all() and (own.max(0) < glass.max(0)).all(), (own.min(0), own.max(0))
        colour[p] = tuple(c["c"][tri[piece == p][0, 0]][:3])
        centre[p] = int(apart(own.mean(0), MIDDLE + WELLS[:, :3]).argmin())
    assert sorted(centre.values()) == list(range(7)), centre                                 # one body around each deep place
    mid = next(p for p in centre if centre[p] == 0)
    assert all(colour[p] != colour[mid] for p in colour if p != mid), colour               # (all six touch it)
    # one alone
    r, c, tri, balls = shapes(NEST, **q, row=0)
    assert r["note"] == "no voids inside that stand out from the noise" and not len(balls) and "bar" not in r, r


def t_missing():
    """What each needs, said in a word."""
    assert ask(BARE, id="fates")["why"] == "needs the snapshot's particles"
    assert "why" not in ask(BARE, id="inside", table=str(tree_table()), voids=VOIDS, inside=True, row=0)
    for pid in ("fates", "inside"):
        assert ask(TMP / "none" / "ps_output", id=pid).get("why") or ask(TMP / "none" / "ps_output", id=pid).get("error")


# ------------------------------------------------------------------------------------------------- the app
def app(args, env):
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    e = {**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "LAMINA_ANALYSIS_CACHE": str(TMP / "cache"), "PATH": only_programs(TMP, []), **(env or {})}
    return subprocess.run([str(APP), *map(str, args)], capture_output=True, text=True, timeout=900, env=e)


def t_gpu():
    """The graphics card draws what the CPU draws (the pixels at an outline may differ)."""
    env = gpu_env()
    if env is None:
        raise Skip("no X display and no Xvfb")
    f = TMP / "scenes.json"
    rs = [{"root": str(root.parent), "output": str(root), "lo": [0, 0, 0], "hi": [BOX] * 3, "detail": 64, "cam": {"yaw": -35, "pitch": 25, "width": 360, "height": 300}, "fit": 0.92,
           "cam_before": {"yaw": 50, "pitch": -20, "width": 360, "height": 300, "scale": 4.0, "target": [30, 30, 30]}, "width": 360, "height": 300, "back": [0.1, 0.1, 0.12],
           "out": str(TMP / "gpu"), "quick": quick, **more}
          for quick in (False, True) for root, more in ((RUN / "snapdir_010" / "ps_output", {"id": "fates", "table": str(fates_table())}),
                                                         (NEST, {"id": "inside", "table": str(tree_table()), "voids": VOIDS, "row": 1}))]
    f.write_text(json.dumps({"scenes": rs}))
    p = app(["--volume-check", f], env)
    if "no GPU" in p.stdout + p.stderr or "no RHI" in p.stdout + p.stderr:
        raise Skip((p.stdout + p.stderr).strip().splitlines()[-1][:200])
    assert p.returncode == 0, (p.stdout + p.stderr)[-2000:]
    j = json.loads(p.stdout[p.stdout.index("{"):])
    if not j.get("gpu"):
        raise Skip(str(j)[:200])
    assert len(j["scenes"]) == len(rs)
    for s in j["scenes"]:
        assert "error" not in s and s["mean"] < 0.5 and s["over2"] < 0.02 and s["over24"] < 2e-3, (j["gpu"], s)


def steps(*st, env=None, root=None, data=TMP / "data"):
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(root)}, {"subtab": "3D"}] + list(st)}))
    p = app(["--root", data, "--dir", BARE.parent, "--explore-steps", f], env or {"LAMINA_RHI": "none"})
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout[p.stdout.index("["):])
    assert out[0].get("selected"), out[0]
    return out[1:]


def dumps(d):
    return [x["view3d"] for x in d if "outputs" in x]


SHOW, WAIT = [{"set": {"view3d_toggle": True}}, {"wait3d": 60000}], {"wait3d": 120000, "dump": True}


def pick(name, **more):
    return {"set": {"view3d_preset": name, **{f"view3d_{k}": v for k, v in more.items()}}}


def t_app_fates():
    """The menu, the later snapshot, another smoothing, the state; the latest snapshot has none."""
    first, last = RUN / "snapdir_010" / "ps_output", RUN / "snapdir_040" / "ps_output"
    d = steps(*SHOW, pick("Fate of voids"), {"dump": True}, WAIT, {"save_info": True}, pick("Fate of voids", later="z = 1.00"), WAIT, {"state": True},
              {"set": {"view3d_smoothing": 3.5}}, WAIT, {"select": str(last)}, WAIT, {"select": str(RUN / "snapdir_020" / "ps_output")}, WAIT,
              pick("The map's field"), WAIT, root=first)
    asked, one, two, wide, none, mid, field = dumps(d)
    assert asked["message"].lower().startswith("following the voids") and "built" not in asked, asked
    assert one["preset"] == "fates" and one["settled"] and one["built"]["key"] == [LIVES, MERGED, COLLAPSED], one
    assert one["later"] == {"all": ["z = 0.00", "z = 1.00"], "at": 0} and one["built"]["head"] == "At z = 0.00" and one["smoothing"][0] == SIGMA, one
    assert two["later"]["at"] == 1 and two["built"]["head"] == "At z = 1.00" and two["built"]["shapes"] == one["built"]["shapes"], two
    assert wide["smoothing"][0] == 3.5 and 0 < wide["built"]["shapes"][0] != two["built"]["shapes"][0] and wide["built"]["head"] == "At z = 1.00", wide
    why = "last snapshot of the run, choose an earlier redshift"
    assert f"Fate of voids ({why})" in none["presets"] and none["message"] == f"Fate of voids: {why}" and "later" not in none, none
    assert mid["later"] == {"all": ["z = 0.00"], "at": 0} and mid["built"]["head"] == "At z = 0.00", mid
    assert field["preset"] == "" and "later" not in field and "smoothing" not in field, field
    stem = [x["stem"] for x in d if "stem" in x][0]
    assert "_Fate-of-voids_" in stem and "smooth2.5Mpc" in stem and stem.endswith("until-z0.00"), stem
    s = [x["state"] for x in d if "state" in x][0]
    back = dumps(steps({"restore": s}, *SHOW, WAIT, root=first))[0]
    assert back["preset"] == "fates" and back["later"]["at"] == 1 and back["built"] == two["built"], back
    v = dumps(steps(*SHOW, WAIT, root=BARE))[0]
    assert "Fate of voids (needs the snapshot's particles)" in v["presets"] and "Voids inside a void" in v["presets"], v["presets"]


def t_app_inside():
    """The nest is opened; another void, the smoothing, Whole box; the state; a saved picture."""
    env = gpu_env() or {"LAMINA_RHI": "none"}
    big, larger, st = TMP / "inside.png", TMP / "larger.png", {"view3d_smoothing": {"inside": NEST_SIGMA}}
    d = steps({"restore": st}, *SHOW, pick("Voids inside a void"), WAIT, {"save_info": True}, {"save3d": {"path": str(big), "side": 1200}}, {"wait3d": 120000}, {"state": True},
              {"save3d": {"path": str(larger), "side": 3600}},
              {"set": {"view3d_smoothing": 2.5}}, WAIT, root=NEST, env=env)
    v, wide = dumps(d)
    assert v["preset"] == "inside" and v["close"] and v["settled"] and v["built"]["note"] == "6 voids inside", v
    middle = 0.5 * (np.array(v["lo"]) + v["hi"])
    assert apart(middle, MIDDLE) < 8 and apart(v["close_void"][1:], MIDDLE) < 2 and "void" in v["title"], (middle, v)
    assert v["built"]["bar"][0] == "wall / void centre density" and v["built"]["shapes"][2] == 6, v["built"]
    assert wide["smoothing"][0] == 2.5 and wide["built"]["note"] != v["built"]["note"], wide["built"]                         # (wells closer than this join)
    stem = [x["stem"] for x in d if "stem" in x][0]
    assert "_Voids-inside-a-void_" in stem and "smooth1.5Mpc" in stem, stem
    from PIL import Image
    p = np.asarray(Image.open(big).convert("RGB")).astype(int)
    vivid = (p.max(-1) - p.min(-1) > 60).mean()
    assert max(p.shape) >= 1100 and vivid > 0.015, (p.shape, vivid)

    def lines(f):                                 # the share of the picture that is the box's frame, the scale and their like
        a = np.asarray(Image.open(f).convert("RGB")).astype(int)
        a = a[a[:, 0].max(-1) < 60]               # (without the title and the bar)
        return ((a.min(-1) > 120) & (a.max(-1) - a.min(-1) < 10)).mean()
    assert lines(larger) > 0.8 * lines(big) > 0, (lines(larger), lines(big))                # (as wide for its size)
    # another void, from the menu
    s = [x["state"] for x in d if "state" in x][0]
    lone = row_of(LONE)
    e = dumps(steps({"restore": s}, *SHOW, WAIT, {"set": {"view3d_void": {"data": lone}}}, WAIT, pick("The map's field"), WAIT, {"set": {"view3d_void": 0}}, WAIT, root=NEST, env=env))
    assert e[0]["built"] == v["built"] and e[0]["lo"] == v["lo"], (e[0]["built"], e[0]["lo"], v["lo"])
    assert e[1]["close_void"][0] == lone and e[1]["built"]["note"] == "no voids inside that stand out from the noise", e[1]
    assert apart(0.5 * (np.array(e[1]["lo"]) + e[1]["hi"]), LONE) < 8 and e[1]["hi"][0] - e[1]["lo"][0] < 32, e[1]                 # (with a part of the passage)
    assert e[2]["preset"] == "" and e[2]["close_void"][0] == lone and e[3]["void"] == "Whole box" and not e[3]["close"], (e[2], e[3])      # (one chosen stays)


def t_app_alike():
    """Two later outputs of one redshift: their snapshots tell them apart."""
    data = TMP / "alike"
    for s, of in (("010", "010"), ("040", "040"), ("041", "040")):
        d = data / RUN.name / f"snapdir_{s}"
        d.mkdir(parents=True)
        for f in (RUN / f"snapdir_{of}").iterdir():
            shutil.copy(f, d / f.name.replace(f"combined_{of}", f"combined_{s}"))
    names = ["z = 0.00 · snapshot 040", "z = 0.00 · snapshot 041"]
    a, b = dumps(steps(*SHOW, pick("Fate of voids"), WAIT, pick("Fate of voids", later=names[1]), WAIT, root=data / RUN.name / "snapdir_010" / "ps_output", data=data))
    assert a["later"] == {"all": names, "at": 0} and b["later"]["at"] == 1 and a["built"] == b["built"], (a, b)


def t_app_twin():
    """A twin's folders: the snapshots apart from the grids and numbered in their own way, some of them after today. Which
    snapshot is missing is said."""
    data = TMP / "twins"
    run, (first, later, last) = data / "Flat-twin", [data / "Flat-twin" / f"snapdir_{s}" / "ps_output" for s in ("099", "100", "101")]
    import h5py
    (run / "output").mkdir(parents=True)
    z = [0.0, -1 / 3, -2 / 3]                    # (a = 1, 1.5 and 3)
    for (s, (a, _)), root, k, to in zip(SNAPS.items(), (first, later, last), (8, 9, 10), z):
        grids(root, np.fromfile(RUN / f"snapdir_{s}" / "ps_output.a_den", np.float32).reshape(G, G, G), to)
        side = json.loads(root.with_name("ps_output.gui.json").read_text())
        root.with_name("ps_output.gui.json").write_text(json.dumps(dict(side, input_file=str(run / "output" / f"snapshot_{k:03d}.hdf5"))))
        of = Path(shutil.copy(RUN / f"snapdir_{s}" / f"combined_{s}.hdf5", run / "output" / f"snapshot_{k:03d}.hdf5"))
        with h5py.File(of, "a") as f:
            f["Header"].attrs["Time"], f["Header"].attrs["Redshift"] = 1 / (1 + to), to
    v, gone = dumps(steps(*SHOW, pick("Fate of voids"), WAIT, {"select": str(last)}, WAIT, root=first, data=data))
    assert v["later"]["all"] == ["a = 3", "a = 1.5"] and v["built"]["head"] == "At a = 3" and v["built"]["key"] == [LIVES, MERGED, COLLAPSED], v
    assert gone["message"].endswith("last snapshot of the run, choose an earlier redshift"), gone["message"]
    why = lambda: re.search(r"Fate of voids \((.*)\)", "\n".join(dumps(steps(*SHOW, WAIT, root=first, data=data))[0]["presets"]))[1]      # noqa: E731
    for k in (9, 10):
        (run / "output" / f"snapshot_{k:03d}.hdf5").rename(run / f"{k}")
    assert why() == "needs the later snapshot's particles"
    for root in (later, last):
        shutil.rmtree(root.parent)
    assert why() == "needs a future snapshot of this run"
    grids(first, np.fromfile(first.with_name("ps_output.a_den"), np.float32).reshape(G, G, G), 1.0)
    shutil.copy(RUN / "snapdir_010" / "combined_010.hdf5", first.parent / "combined_099.hdf5")
    assert why() == "needs a later snapshot of this run"
    shutil.copytree(first.parent, run / "snapdir_098")                                      # (one of the same redshift is no earlier one)
    assert why() == "needs a later snapshot of this run"


def t_app_no_table():
    """No table: refused for want of memory, its helper killed, the kept one cut short. Each is said, nothing half written
    stays, and the preset chosen again has it made."""
    root, field = RUN / "snapdir_010" / "ps_output", pick("The map's field")
    st = {"restore": {"view3d_smoothing": {"fates": 3.1}}}                                  # (no other test's table)
    tables, env = TMP / "lamina_cache" / "tables", {"LAMINA_RHI": "none"}
    mine = lambda ext="": [f for f in tables.glob("fates.*") if ".3.1Mpc." in f.name and f.name.endswith(ext)]
    d = steps(st, {"heavy": False}, *SHOW, pick("Fate of voids"), WAIT, field, {"wait3d": 60000}, {"heavy": True}, pick("Fate of voids"), WAIT,
              env=dict(env, LAMINA_FREE_GB="0.1"), root=root)
    no, yes = dumps(d)
    assert no["message"] == "Fate of voids: not started, memory is short: choose the preset again" and "built" not in no and not no["range"]["on"], no
    assert "built" in yes and yes["built"]["head"] == "At z = 0.00" and any("Voids: This needs" in x.get("asked_heavy", "") for x in d), yes
    kept, = mine()
    kept.write_bytes(kept.read_bytes()[:3000])
    bad, good = dumps(steps(st, *SHOW, pick("Fate of voids"), WAIT, field, {"wait3d": 60000}, pick("Fate of voids"), WAIT, env=env, root=root))
    assert bad["message"] == "Fate of voids: its kept table was damaged: choose the preset again" and good["built"] == yes["built"], (bad, good)
    if not sys.platform.startswith("linux"):
        return
    mine()[0].unlink()
    over, killed = threading.Event(), []

    def hunt():                                   # (the app's own helper: by the table it makes, half of it written)
        while not over.is_set() and not killed:
            for c in Path("/proc").glob("[0-9]*/cmdline"):
                try:
                    a = c.read_bytes().split(b"\0")
                except OSError:
                    continue
                table = next((x.decode() for x in a if x.startswith(str(tables).encode()) and b".3.1Mpc." in x), None)
                if b"basins" in a and table:
                    Path(f"{table}.{c.parent.name}.partial").write_bytes(b"half")
                    os.kill(int(c.parent.name), signal.SIGKILL)
                    killed.append(table)
            time.sleep(0.002)
    hunter = threading.Thread(target=hunt, daemon=True)
    hunter.start()
    try:
        dead, = dumps(steps(st, *SHOW, pick("Fate of voids"), WAIT, env=env, root=root))
    finally:
        over.set()
        hunter.join()
    assert killed and dead["message"] == "Fate of voids: stopped by the system: most likely out of memory", (killed, dead)
    assert not mine(), mine()


def row_of(p):
    """This void's row in the catalogue the app has made."""
    import h5py
    for f in sorted((TMP / "lamina_cache" / "voids").rglob("*.h*5")):
        with h5py.File(f) as h:
            if "voids/positions_mpc" in h:
                x = h["voids/positions_mpc"][()]
                far = apart(x, p)
                if far.min() < 4:
                    return int(far.argmin())
    raise AssertionError("no catalogue with this void")


if __name__ == "__main__":
    for t in (t_fates, t_inside, t_missing, t_gpu, t_app_fates, t_app_alike, t_app_twin, t_app_inside, t_app_no_table):
        check(t.__name__, t)
    sys.exit(summary())
