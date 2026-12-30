"""The 3D view's presets (src/analysis/explore/presets3d.cc, caustic_skeleton.cc, scene3d.cc; src/app/scene_rhi.cc and the 3D tab's
Preset menu), on a small box made here:
  * lamina skeleton-mesh on two crossed plane waves, whose caustic skeleton is known: a flat wall at each crest, the
    second one ending where the first wave's folding is the stronger, on two straight umbilic lines; with a third, oblique
    wave, the swallowtail lines where numpy finds them; the same file for any number of threads; a snapshot without some
    of the particles; initial conditions of another run, or half a snapshot, refused;
  * the shapes of each preset: the voids' surfaces at a fifth of the mean of the smoothed density (scipy's), closed; the
    halos of the group catalogue, at their places and radii; lines along the flow in each void's own frame; spheres
    around the voids; the volumes of the folds and the classes, also in a window across the box's face;
  * why a preset is not there: no streams, no classes, no group catalogue, no initial conditions;
  * the graphics card's picture of every preset is the CPU's (where there is one), from a second camera, with OpenGL too;
  * the app: each entry of the menu shows its preset, the sliders follow, the map's field comes back with its own look,
    Void goes to one void and back to the whole box, the state remembers the preset and brings it back, a run without the data
    greys it, another run or void smoothing is followed, files written again are read again, each preset's saved
    picture has a name of its own and is sharper than the screen's.
Usage:  python3 tests/py_lamina_presets3d_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from _app_golden import only_programs
from _harness import REPO, Skip, check, gpu_env, setup, summary

TMP = Path(setup("lamina_presets3d_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N, BOX, H0 = 48, 60.0, 0.6774
SIM = TMP / "data" / "Waves-Dark"
ROOT = SIM / "snapdir_000" / "ps_output"
BARE = TMP / "bare" / "ps_output"
WAVES = TMP / "waves" / "snap.hdf5"
IDS = ["skeleton", "classes", "streams", "voids", "bodies", "depths", "around", "stretch", "folds", "halos", "flow"]
NAMES = ["Caustic skeleton", "Walls, filaments, nodes", "Multi-stream web", "Voids", "Separate voids", "Depth of voids", "Surroundings of voids",
         "Expansion of voids", "Folds in voids", "Halos", "Flow out of voids"]
OWN = ("bodies", "depths", "around", "stretch", "folds")      # (those that draw the voids' own shapes)
TREE_SMOOTH, TREE = 1.2, TMP / "tree.hdf5"       # Mpc: the table of the voids' own shapes
CORNER = np.dtype([("x", "<f4", 3), ("n", "u1", 4), ("c", "u1", 4)])
LINE = np.dtype([("a", "<f4", 3), ("b", "<f4", 3), ("ca", "u1", 4), ("cb", "u1", 4)])
BALL = np.dtype([("x", "<f4", 3), ("r", "<f4"), ("c", "u1", 4)])
_trapz = getattr(np, "trapezoid", None) or np.trapz          # (numpy 1.26 has only trapz)


# ------------------------------------------------------------------------------------------------- the box
def growth(a, om=0.3089):
    """The linear growth of a flat universe, D(1) = 1."""
    def integral(x):
        s = np.linspace(0, 1, 20001)[1:]
        ap = x * s * s
        e = np.sqrt(om / ap ** 3 + 1 - om)
        return np.sum(2 * x * s / (ap * e) ** 3) / 20000
    e = np.sqrt(om / a ** 3 + 1 - om)
    return e * integral(a) / integral(1.0)


def header(f, z, n):
    h = f.create_group("Header").attrs
    h["BoxSize"], h["Redshift"], h["HubbleParam"], h["Time"] = BOX * 1000.0, z, H0, 1 / (1 + z)
    h["HFreeUnits"], h["Omega0"], h["OmegaLambda"] = H0, 0.3089, 0.6911
    h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, n, 0, 0, 0, 0], np.int64)
    h["MassTable"] = np.array([0, 0.5, 0, 0, 0, 0])


def snapshot(path, x, ids, z):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        header(f, z, len(ids))
        f["PartType1/Coordinates"] = (np.mod(x, BOX) * 1000).astype(np.float64)
        f["PartType1/Velocities"] = np.zeros_like(x, np.float32)
        f["PartType1/ParticleIDs"] = ids


A, B, K = 2.0, 1.5, 2 * np.pi / BOX       # the two waves' folding (l1 at their crests, x = X0 and y = Y0) at the snapshot
X0, Y0 = 18.0, 23.0
VOIDS = np.array([[15.0, 14.0, 20.0, 9.0], [44.0, 40.0, 41.0, 8.0], [14.0, 45.0, 47.0, 7.0], [45.0, 12.0, 52.0, 6.5]])
BULK = np.array([260.0, -180.0, 90.0])          # the whole box moves: the flow is drawn in each void's own frame
HALOS = np.array([[2.0, 3.0, 30.0, 1.9, 14.6], [30.0, 58.5, 10.0, 1.2, 14.0], [59.4, 30.0, 45.0, 0.7, 13.2], [28.0, 29.0, 30.0, 0.4, 12.5]])


def build():
    """Two plane waves as a simulation (initial conditions at z = 199 and the snapshot of Zel'dovich's motion), a group
    catalogue of four halos, and grids with four round voids that matter flows out of."""
    import h5py
    rng = np.random.default_rng(1)
    q = (np.indices((N, N, N)).reshape(3, -1).T + 0.5) * BOX / N
    s = np.zeros_like(q)
    s[:, 0], s[:, 1] = -A / K * np.sin(K * (q[:, 0] - X0)), -B / K * np.sin(K * (q[:, 1] - Y0))
    ids = rng.permutation(N ** 3).astype(np.uint64) + np.uint64(1)
    d0 = growth(1 / 200.0)
    turn = rng.permutation(N ** 3)
    snapshot(SIM / "combined_ics.hdf5", q + d0 * s, ids, 199.0)
    snapshot(WAVES, (q + s)[turn], ids[turn], 0.0)
    # (the simulation's own: bent, so that the folded walls do not lie in one plane)
    bend = np.stack([1.5 * np.sin(2 * K * q[:, 1]), 1.5 * np.sin(2 * K * q[:, 2]), 0 * q[:, 0]], 1)
    snapshot(SIM / "snapdir_000" / "combined_000.hdf5", (q + s + bend)[turn], ids[turn], 0.0)
    g = SIM / "groups_000"
    g.mkdir()
    n = len(HALOS)
    with h5py.File(g / "fof_subhalo_tab_000.0.hdf5", "w") as f:
        header(f, 0.0, 0)
        f["Header"].attrs["BoxSize"] = BOX * 1000 * H0
        del f["Header"].attrs["HFreeUnits"]
        f["Header"].attrs["Ngroups_ThisFile"], f["Header"].attrs["Nsubgroups_ThisFile"] = n, n
        G, S = f.create_group("Group"), f.create_group("Subhalo")
        m = (10 ** HALOS[:, 4] / 1e10 * H0).astype(np.float32)
        G["GroupPos"] = (HALOS[:, :3] * 1000 * H0).astype(np.float32)
        G["Group_M_Crit200"], G["Group_M_Mean200"], G["GroupMass"] = m, 1.2 * m, 1.1 * m
        G["Group_R_Crit200"], G["Group_R_Mean200"] = [(k * HALOS[:, 3] * 1000 * H0).astype(np.float32) for k in (1, 1.4)]
        G["GroupLen"], G["GroupFirstSub"], G["GroupNsubs"] = np.full(n, 100, np.int32), np.arange(n, dtype=np.int32), np.ones(n, np.int32)
        G["GroupLenType"] = np.tile(np.array([0, 100, 0, 0, 0, 0], np.int32), (n, 1))
        S["SubhaloPos"], S["SubhaloMass"], S["SubhaloLen"] = G["GroupPos"][()], m, np.full(n, 100, np.int32)
        S["SubhaloLenType"], S["SubhaloGrNr"] = G["GroupLenType"][()], np.arange(n, dtype=np.int32)
    # the grids: round voids of 0.05 of the mean in matter of 1.3 with a denser lattice of bars; streams 3 in thin sheets
    c = (np.indices((N, N, N)) + 0.5) * BOX / N
    rho, vel = np.full((N, N, N), 1.3), np.zeros((N, N, N, 3))
    for x, y, z, r in VOIDS:
        d = np.stack([(c[k] - p + BOX / 2) % BOX - BOX / 2 for k, p in enumerate((x, y, z))], -1)
        far = np.sqrt((d ** 2).sum(-1))
        rho = np.minimum(rho, 0.05 + 1.25 / (1 + np.exp(-(far - r) / 0.7)))
        vel += 30.0 * d * np.exp(-0.5 * (far / r) ** 4)[..., None]
    vel += BULK
    rho *= np.exp(0.02 * rng.standard_normal(rho.shape))
    for root in (ROOT, BARE):
        root.parent.mkdir(parents=True, exist_ok=True)
        root.with_name("ps_output.a_den").write_bytes(rho.astype(np.float32).tobytes())
        root.with_name("ps_output.a_vel").write_bytes(vel.astype(np.float32).tobytes())
        root.with_name("ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX, 0, BOX, 0, BOX], "redshift": 0.0}))
    streams = np.where((np.indices((N, N, N))[0] % 8) < 2, 3.0, 1.0).astype(np.float32)
    ROOT.with_name("ps_output.a_streams").write_bytes(streams.tobytes())
    from dtfelib.io import CAUSTIC_COLLAPSE
    from scipy.ndimage import gaussian_filter
    g = gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    kind = np.digitize(g / g.std(), [0.8, 1.4, 2.0])                           # 0 to 3 collapsed directions
    ROOT.with_name("ps_output.causticClass").write_bytes(np.array(CAUSTIC_COLLAPSE)[kind].astype(np.float32).tobytes())
    return rho, vel, streams, kind


RHO, VEL, STREAMS, KIND = build()


# ------------------------------------------------------------------------------------------------- lamina
def lamina(*args, stdin=None):
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")
    p = subprocess.run([str(LAMINA), *map(str, args)], input=stdin, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


def tree():
    if not TREE.exists():
        lamina("void-tree", f"{ROOT}.a_den", "-o", TREE, "--smooth-mpc", TREE_SMOOTH, "--cells", 128)
    return str(TREE)


def centred():
    """The four voids with their centres where that table has them (as the app's catalogue has: the least density after smoothing)."""
    import h5py
    with h5py.File(tree(), "r") as f:
        x, delta = f["pos_mpc"][()], f["delta"][()]
    rows = [int(np.argmin(np.where(np.linalg.norm(near(x - v[:3]), axis=1) < 3, delta, 9))) for v in VOIDS]
    return {"voids": [[*map(float, x[k]), float(v[3])] for k, v in zip(rows, VOIDS)], "deltas": [float(delta[k]) for k in rows]}


def smoothed():
    """The density contrast of the box at the table's smoothing."""
    from scipy.ndimage import gaussian_filter
    rho = np.fromfile(ROOT.with_name("ps_output.a_den"), "<f4").reshape(N, N, N).astype(float)
    return gaussian_filter(rho / rho.mean(), TREE_SMOOTH / (BOX / N), mode="wrap", truncate=6) - 1


def preset(pid, root=ROOT, **more):
    r = {"op": "preset", "id": pid, "output": str(root), "lo": [0, 0, 0], "hi": [BOX] * 3, "detail": 128,
         **({**centred(), "table": tree()} if root == ROOT and pid in OWN else {"voids": [[*map(float, v)] for v in VOIDS]}), **more}
    out = json.loads(lamina("explore", "volume", "--dir", root.parent, stdin=json.dumps([r])))
    out = out["results"] if isinstance(out, dict) and "results" in out else out
    return out[0]


def shapes(pid, **more):
    p = TMP / f"shapes_{pid}"
    r = preset(pid, shapes=str(p), **more)
    assert "why" not in r and "error" not in r, r
    read = lambda ext, kind: np.fromfile(f"{p}.{ext}", kind)      # noqa: E731
    return r, read("corners", CORNER), read("tri", "<u4").reshape(-1, 3), read("lines", LINE), read("balls", BALL)


def volume(pid, lo=(0, 0, 0), hi=(BOX, BOX, BOX), **more):
    p = TMP / f"volume_{pid}"
    r = preset(pid, volume=str(p), lo=list(lo), hi=list(hi), **more)
    assert "levels" in r, r
    q = np.fromfile(p, np.uint8)
    levels = np.array([np.nan if v is None else v for v in r["levels"]], float)
    step = np.nanmax(np.diff(levels[1:]))
    return r, levels[q].reshape(r["shape"]), step


def at(field, x):
    """A field of cells at places (Mpc), trilinear between the cells' centres, periodic."""
    u = np.asarray(x, float) / (BOX / N) - 0.5
    i = np.floor(u).astype(int)
    f = u - i
    out = 0
    for a in np.ndindex(2, 2, 2):
        w = np.prod(np.where(a, f, 1 - f), axis=1)
        j = [(i[:, k] + a[k]) % N for k in range(3)]
        out = out + (w * field[tuple(j)].T).T
    return out


def near(d):
    return (np.asarray(d) + BOX / 2) % BOX - BOX / 2


# ------------------------------------------------------------------------------------------------- the skeleton
def skeleton(name, *more, snap=None, ics=None):
    import h5py
    out = TMP / f"{name}.hdf5"
    j = json.loads(lamina("skeleton-mesh", snap or WAVES, "--ics", ics or SIM / "combined_ics.hdf5",
                          "--box-mpc", BOX, "--smoothing", 3.0, "--json", "-o", out, *more))
    with h5py.File(out, "r") as f:
        return j, {k: f[k][()] for k in ("Corners", "Triangles", "Lambda1", "Swallowtail", "Umbilic", "Normals")}


def t_waves():
    """Two crossed waves: walls at x = X0 (whole) and y = Y0 (where the second wave folds first), umbilic lines at its ends."""
    j, s = skeleton("waves")
    assert j["matched"] == 1.0, j
    soft = np.exp(-0.5 * (K * 3.0) ** 2)                       # the smoothing takes this off both waves
    a, b = A * soft, B * soft
    assert abs(j["growth"] * growth(1 / 200.0) - 1) < 2e-3, (j["growth"], 1 / growth(1 / 200.0))
    x = s["Corners"].reshape(-1, 3) * BOX - [X0, Y0, 0]
    t = s["Triangles"].reshape(-1, 3)
    p = x[t]
    p = p[:, :1] + near(p - p[:, :1])
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    n = s["Normals"].reshape(-1, 3)[t[:, 0]] / 127.0
    one, two = np.abs(n[:, 0]) > 0.7, np.abs(n[:, 1]) > 0.7
    off = np.where(one, np.abs(near(p[:, :, 0])).max(1), np.abs(near(p[:, :, 1])).max(1))
    assert (one | two).all() and area[off > 0.1].sum() < 0.02 * area.sum(), area[off > 0.1].sum() / area.sum()
    # the wall at the first crest is whole, folded onto itself along y as the matter is (its area with the folds)
    y = np.linspace(-BOX / 2, BOX / 2, 200001)
    whole = BOX * _trapz(np.abs(1 - B * np.cos(K * y)), y)
    ends = np.arccos(b / a) / K                                # a cos(k x) = b there
    y = np.linspace(ends, BOX - ends, 200001)
    part = BOX * _trapz(np.abs(1 - A * np.cos(K * y)), y)
    assert abs(area[one].sum() / whole - 1) < 0.03, (area[one].sum(), whole)
    assert abs(area[two].sum() / part - 1) < 0.04, (area[two].sum(), part)
    l1 = s["Lambda1"]
    assert abs(l1.max() - a) < 0.02 * a and l1.min() >= 0.999, (l1.max(), a, l1.min())
    u = s["Umbilic"].reshape(-1, 2, 3) * BOX - [X0, Y0, 0]
    length = np.linalg.norm(near(u[:, 1] - u[:, 0]), axis=1).sum()
    assert abs(length / (2 * BOX) - 1) < 0.05, length
    assert np.abs(near(u[..., 1])).max() < 0.4, np.abs(near(u[..., 1])).max()
    where = np.abs(ends - A / K * np.sin(K * ends))
    assert np.abs(np.abs(near(u[..., 0])) - where).max() < 0.8, (np.abs(near(u[..., 0])).min(), np.abs(near(u[..., 0])).max(), where)
    assert len(s["Swallowtail"]) == 0, len(s["Swallowtail"])


def t_threads_and_missing():
    """The same skeleton from any number of threads; without every tenth particle, within half the particles' spacing."""
    _, s = skeleton("waves1", "--threads", 1)
    _, m = skeleton("waves3", "--threads", 3)
    for k in s:
        assert np.array_equal(s[k], m[k]), k
    import h5py
    with h5py.File(WAVES, "r") as f:
        x, ids = f["PartType1/Coordinates"][()] / 1000, f["PartType1/ParticleIDs"][()]
    keep = np.arange(len(ids)) % 10 > 0
    snapshot(TMP / "less" / "snap.hdf5", x[keep], ids[keep], 0.0)
    j, r = skeleton("less", snap=TMP / "less" / "snap.hdf5")
    assert j["matched"] == 1.0 and np.array_equal(r["Triangles"], s["Triangles"]), j
    d = near((r["Corners"] - s["Corners"]) * BOX)
    assert np.percentile(np.abs(d), 99) < 0.5 * BOX / N, np.percentile(np.abs(d), 99)


def t_corner():
    """Grids that do not start at 0 (a run's own --box): the skeleton stays on the matter, wherever the window begins."""
    from scipy.spatial import cKDTree
    off, root = 10.0, TMP / "data_off" / "Off-Dark" / "snapdir_000" / "ps_output"
    root.parent.mkdir(parents=True)
    shutil.copy(ROOT.with_name("ps_output.a_den"), root.with_name("ps_output.a_den"))
    shutil.copy(SIM / "snapdir_000" / "combined_000.hdf5", root.with_name("combined_000.hdf5"))
    shutil.copy(SIM / "combined_ics.hdf5", root.parent.parent / "combined_ics.hdf5")
    root.with_name("ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [off, off + BOX] * 3, "redshift": 0.0}))
    one, two = shapes("skeleton")[1]["x"], shapes("skeleton", root=root, lo=[off] * 3, hi=[off + BOX] * 3)[1]["x"]
    assert one.min() > -1e-3 and two.min() > -1e-3 and max(one.max(), two.max()) < BOX + 1e-3
    far = cKDTree(np.mod(one.astype(float), BOX), boxsize=BOX * (1 + 1e-12)).query(np.mod(two.astype(float) + off, BOX))[0]
    assert len(two) > 1000 and (far < 1e-3).mean() > 0.9, (len(one), len(two), (far < 1e-3).mean(), np.percentile(far, [50, 90, 99]))     # (else cut at a face)


def t_swallowtail():
    """A third, oblique wave: the swallowtail lines stand where numpy finds the ends of the walls in the plane, no others."""
    a, b, c, k3, turn, u = 1.6, 1.2, 1.2, K * 2 ** 0.5, 0.9, np.array([1, 1]) / 2 ** 0.5
    waves = [(a, np.array([1.0, 0]), K, K * X0), (b, np.array([0, 1.0]), K, K * Y0), (c, u, k3, turn)]

    def motion(q):
        return sum(-amp / k * np.sin(k * (q @ n) - ph)[..., None] * n for amp, n, k, ph in waves)

    q = (np.indices((N, N, N)).reshape(3, -1).T + 0.5) * BOX / N
    s = np.zeros_like(q)
    s[:, :2] = motion(q[:, :2])
    ids = np.arange(N ** 3, dtype=np.uint64) + np.uint64(1)
    snapshot(TMP / "three" / "ics.hdf5", q + growth(1 / 200.0) * s, ids, 199.0)
    snapshot(TMP / "three" / "snap.hdf5", q + s, ids, 0.0)
    j, r = skeleton("three", snap=TMP / "three" / "snap.hdf5", ics=TMP / "three" / "ics.hdf5")

    # numpy: l1 = the larger eigenvalue of the smoothed waves' Hessian, f = v1 . grad l1, g = v1 . grad f; Newton to f = g = 0
    def top(p):
        h = sum(amp * np.exp(-0.5 * (k * 3.0) ** 2) * np.cos(k * (p @ n) - ph)[..., None, None] * np.outer(n, n) for amp, n, k, ph in waves)
        w, v = np.linalg.eigh(h)
        return w[..., 1], v[..., 1], w[..., 0]

    def f(p, sign, h=1e-3):
        _, v, _ = top(p)
        v = v * np.sign((v * sign).sum(-1))[..., None]
        return (top(p + h * v)[0] - top(p - h * v)[0]) / (2 * h), v

    def both(p, sign, h=2e-2):
        first, v = f(p, sign)
        return np.stack([first, (f(p + h * v, v)[0] - f(p - h * v, v)[0]) / (2 * h)], -1)

    g = (np.arange(80) + 0.5) * BOX / 80
    start = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    start = start[top(start)[0] > 0.8]
    p, v = start.copy(), top(start)[1]
    for _ in range(30):
        J = np.stack([(both(p + d, v) - both(p - d, v)) / 0.02 for d in 0.01 * np.eye(2)], -1)
        J[np.abs(np.linalg.det(J)) < 1e-14] = np.eye(2)
        step = np.linalg.solve(J, both(p, v)[..., None])[..., 0]
        p = p - step * np.minimum(1, 0.3 / np.maximum(np.linalg.norm(step, axis=1), 1e-30))[:, None]
        v = f(p, v)[1]
    l1, _, l2 = top(p)
    p = p[(np.linalg.norm(step, axis=1) < 1e-5) & (np.linalg.norm(p - start, axis=1) < 3) & (l1 >= 1) & (l1 - l2 > 0.02)]
    found = []
    for x in p:
        if not any(np.linalg.norm(near(x - y)) < 0.05 for y in found):
            found.append(x)
    want = np.array(found) + motion(np.array(found))
    assert len(want) == 5, want
    lines = r["Swallowtail"].reshape(-1, 2, 3) * BOX
    length = np.linalg.norm(near(lines[:, 1] - lines[:, 0]), axis=1)
    d = np.array([np.linalg.norm(near(lines[:, 0, :2] - x), axis=1) for x in want])
    assert d.min(0).max() < 0.15, d.min(0).max()
    assert abs(length.sum() / BOX - len(want)) < 0.02, length.sum() / BOX
    for x, e in zip(want, d):
        others = sum(np.linalg.norm(near(x - y)) < 1 for y in want)
        assert abs(length[e < 1].sum() / BOX - others) < 0.02, (x, length[e < 1].sum() / BOX, others)


def t_refused():
    """Initial conditions of another run and half a snapshot are refused, in words; an output's root is enough to name it."""
    import h5py
    with h5py.File(SIM / "combined_ics.hdf5", "r") as f:
        x, ids = f["PartType1/Coordinates"][()] / 1000, f["PartType1/ParticleIDs"][()]
    q = (np.indices((N, N, N)).reshape(3, -1).T + 0.5) * BOX / N
    moved = np.roll(near(x - q).reshape(N, N, N, 3), (20, 20), (0, 1)).reshape(-1, 3)          # the waves' crests elsewhere
    snapshot(TMP / "other" / "ics.hdf5", q + moved, ids, 199.0)

    def fails(snap, ics):
        p = subprocess.run([str(LAMINA), "skeleton-mesh", str(snap), "--ics", str(ics), "--box-mpc", str(BOX), "--smoothing", "3", "-o",
                            str(TMP / "no.hdf5")], capture_output=True, text=True, timeout=600)
        assert p.returncode != 0 and not (TMP / "no.hdf5").exists(), p.stdout
        return p.stderr

    assert "another run" in fails(WAVES, TMP / "other" / "ics.hdf5")
    with h5py.File(WAVES, "r") as f:
        x, ids = f["PartType1/Coordinates"][()] / 1000, f["PartType1/ParticleIDs"][()]
    snapshot(TMP / "half" / "snap.hdf5", x[: len(x) // 2], ids[: len(x) // 2], 0.0)
    why = fails(TMP / "half" / "snap.hdf5", SIM / "combined_ics.hdf5")
    assert "the whole snapshot" in why, why
    out = TMP / "root.hdf5"
    j = json.loads(lamina("skeleton-mesh", ROOT, "--smoothing", 3.0, "--json", "-o", out))
    assert out.exists() and j["triangles"] > 1000 and j["follows"] > 0.9, j
    for cwd, root in ((SIM, "snapdir_000/ps_output"), (ROOT.parent, "ps_output")):          # as typed in its own folder
        p = subprocess.run([str(LAMINA.resolve()), "skeleton-mesh", root, "--smoothing", "3", "--json", "-o", str(out)], cwd=cwd,
                           capture_output=True, text=True, timeout=600)
        assert p.returncode == 0 and json.loads(p.stdout)["triangles"] == j["triangles"], (root, p.stderr)


def t_wide_smoothing():
    """A field of many waves: its own initial conditions are known at any smoothing, however little of it is left."""
    rng = np.random.default_rng(5)
    q = (np.indices((N, N, N)).reshape(3, -1).T + 0.5) * BOX / N
    k = np.stack(np.meshgrid(*[np.fft.fftfreq(N, BOX / N / 2 / np.pi)] * 3, indexing="ij"), -1)
    k2 = (k ** 2).sum(-1)
    k2[0, 0, 0] = 1
    amp = np.fft.fftn(rng.standard_normal((N, N, N))) * k2 ** -0.6 * np.exp(-0.5 * k2 * 1.5 ** 2)
    amp[0, 0, 0] = 0
    s = np.stack([np.fft.ifftn(1j * k[..., a] / k2 * amp).real for a in range(3)], -1).reshape(-1, 3)
    s *= 3.0 / s.std()
    ids = np.arange(N ** 3, dtype=np.uint64) + np.uint64(1)
    snapshot(TMP / "many" / "ics.hdf5", q + growth(1 / 200.0) * s, ids, 199.0)
    snapshot(TMP / "many" / "snap.hdf5", q + s, ids, 0.0)
    for smooth in (3, 12, 30, 60):
        j = json.loads(lamina("skeleton-mesh", TMP / "many" / "snap.hdf5", "--ics", TMP / "many" / "ics.hdf5", "--box-mpc", BOX,
                              "--smoothing", smooth, "--json", "-o", TMP / "many.hdf5"))
        assert j["follows"] > 0.9 and (j["triangles"] > 1000) == (smooth == 3), (smooth, j)


# ------------------------------------------------------------------------------------------------- the shapes
def t_voids():
    """The surfaces lie at a fifth of the mean of the density smoothed as scipy smooths it, are closed, and point out."""
    from scipy.ndimage import gaussian_filter
    r, c, t, _, _ = shapes("voids", smoothing=2.0)
    assert r["field"] == "density" and r["smoothing"] == 2.0 and len(t) > 500, r
    f = gaussian_filter(RHO, 2.0 / (BOX / N), mode="wrap", truncate=6)
    v = at(f, c["x"])
    assert np.abs(v - 0.2).max() < 0.05 and abs(np.median(v) - 0.2) < 0.01, (v.min(), v.max(), np.median(v))
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    assert (n == 2).all(), np.unique(n, return_counts=True)       # (no void of these reaches the window's faces)
    # each surface about its void: as many as there are voids, at the radius where the smoothed profile is 0.2
    d = np.array([np.linalg.norm(c["x"] - v[:3], axis=1) for v in VOIDS])
    own = d.argmin(0)
    for k, w in enumerate(VOIDS):
        assert (own == k).sum() > 50 and np.ptp(d[k][own == k]) < 1.0, (k, d[k][own == k].min(), d[k][own == k].max())


def t_halos():
    """The group catalogue's halos, with their images across the box's faces, at R200; the colour bar spans them."""
    r, _, _, _, b = shapes("halos")
    for x, y, z, rad, m in HALOS:
        d = np.linalg.norm(near(b["x"] - np.array([x, y, z])), axis=1)
        assert (d < 1e-3).sum() == 1 and abs(b["r"][d.argmin()] / rad - 1) < 1e-3, (x, d.min(), b["r"])
    assert len(b) == len(HALOS), len(b)
    assert r["bar"]["lo"] == 12.5 and r["bar"]["hi"] == 15.0 and r["bar"]["log"], r["bar"]


def t_flow():
    """The lines run along the velocity, outward from the voids, coloured by its speed; none where there is no void."""
    r, _, _, l, _ = shapes("flow")
    assert len(l) > 300 and r["bar"]["lo"] == 0 and r["note"] == "the 4 largest voids", (len(l), r)
    mid, step = 0.5 * (l["a"] + l["b"]).astype(float), (l["b"] - l["a"]).astype(float)
    d = np.array([near(mid - v[:3]) for v in VOIDS])
    far = np.linalg.norm(d, axis=2)
    own = far.argmin(0)
    d, far = d[own, np.arange(len(l))], far[own, np.arange(len(l))]
    assert (far < 1.3 * VOIDS[own, 3]).all(), (far / VOIDS[own, 3]).max()
    out = (step * d).sum(1) / np.linalg.norm(step, axis=1) / far
    assert np.percentile(out, 2) > 0.95, np.percentile(out, [0, 2, 10, 50])
    v = at(VEL, mid) - BULK
    along = (step * v).sum(1) / np.linalg.norm(step, axis=1) / np.linalg.norm(v, axis=1)
    fast = np.linalg.norm(v, axis=1) > 40
    assert np.percentile(along[fast], 2) > 0.95, np.percentile(along[fast], [0, 2, 10, 50])


def t_folds_and_classes():
    """Folds: the own shape of each void, the streams inside; the classes and the streams: their fields and names."""
    r, c, _, _, _ = shapes("folds")
    on_edges(c)
    assert (c["n"][:, 3] == 255).all() and r["note"] == "the 4 largest voids", r["note"]
    r = preset("streams")
    assert r["field"] == "streams", r
    # the volumes, against scipy's: the streams' logarithm fading out over a tenth of the contrast at a void's edge, the classes' numbers
    from scipy.ndimage import gaussian_filter
    h, delta = BOX / N, smoothed()
    p = (np.indices((N, N, N)).reshape(3, -1).T + 0.5) * h
    inside = np.zeros((N, N, N))
    for v in VOIDS:
        level = 0.5 * least(delta, v)
        own = (np.linalg.norm(near(p - v[:3]), axis=1) < 1.4 * v[3]).reshape(N, N, N)
        inside = np.maximum(inside, own * np.clip((level - delta) / (0.1 * abs(level)), 0, 1))
    folds = inside * np.log10(gaussian_filter(STREAMS.astype(float), 0.7, mode="wrap", truncate=6))
    r, v, step = volume("folds")
    assert v.shape == (N, N, N) and np.abs(v - folds).max() < step + 0.03 and v.max() > 0.3, (np.abs(v - folds).max(), step)
    r, v, step = volume("classes")
    assert [k["text"] for k in r["key"]] == ["Walls", "Filaments", "Nodes"], r
    classes = gaussian_filter(KIND.astype(float), 0.8, mode="wrap", truncate=6)
    assert np.abs(v - classes).max() < step + 0.02, (np.abs(v - classes).max(), step)
    # a window across the box's face: the same cells, but for those next to its own faces
    w = np.arange(40, 64) % N
    edge = (slice(4, -4), slice(4, -4), slice(4, -4))
    for pid, whole in (("folds", folds), ("classes", classes)):
        r, v, step = volume(pid, lo=(50, 0, 0), hi=(80, 30, 30))
        part = whole[np.ix_(w, range(24), range(24))]
        assert v.shape == part.shape and np.abs(v - part)[edge].max() < step + 0.02, (pid, np.abs(v - part)[edge].max(), step)


def least(delta, v):
    """The contrast at a void's centre."""
    from scipy.ndimage import map_coordinates
    x = (np.array(v[:3]) + np.stack(np.meshgrid(*[np.arange(-2, 2.01, 0.5)] * 3), -1).reshape(-1, 3)) / (BOX / N) - 0.5
    return map_coordinates(delta, x.T, order=3, mode="grid-wrap").min()


def on_edges(c, voids=VOIDS):
    """Each corner lies where the smoothed contrast is half that at the centre of the void it is near (between cells as wide as
    the smoothing: to 8%). The void of each."""
    from scipy.ndimage import map_coordinates
    delta = smoothed()
    d = np.array([np.linalg.norm(near(c["x"] - v[:3]), axis=1) / v[3] for v in voids])
    of = d.argmin(0)
    level = np.array([0.5 * least(delta, v) for v in voids])[of]
    here = map_coordinates(delta, (c["x"].astype(float) / (BOX / N) - 0.5).T, order=3, mode="grid-wrap")
    assert set(of) == set(range(len(voids))) and np.percentile(np.abs(here / level - 1), 99) < 0.08, (set(of), np.percentile(np.abs(here / level - 1), (50, 99)))
    return of


def t_own_shapes():
    """Each void's own body: where it ends, one colour each; those of the separate voids differ where two meet, those of the depth
    and the surroundings go by the scale; the arrows of the expansion from each centre along where its matter moves apart."""
    for pid in ("bodies", "depths", "around"):
        r, c, t, _, _ = shapes(pid)
        of = on_edges(c)
        assert r["note"] == "the 4 largest voids" and len(t) > 1000 and abs(r["smoothing"] - TREE_SMOOTH) < 1e-6, (r["note"], len(t), r["smoothing"])
        ink = [np.unique(c["c"][of == k][:, :3], axis=0) for k in range(len(VOIDS))]
        assert all(len(x) == 1 for x in ink), (pid, ink)
        assert (r.get("bar") is None) == (pid == "bodies"), (pid, r.get("bar"))
        if pid == "depths":              # (from the darkest, the deepest)
            deep = centred()["deltas"]
            b = r["bar"]
            for x, y in zip(deep, ink):
                want = np.array(b["colours"][int(round(255 * np.clip((x - b["lo"]) / (b["hi"] - b["lo"]), 0, 1)))])
                assert np.abs(want - y[0]).max() < 12, (x, want, y)
    r, c, _, l, _ = shapes("stretch")
    assert "4 largest voids" in r["note"] and [k["text"] for k in r["key"]] == ["Expands"], (r["note"], r["key"])
    ends = np.array([np.linalg.norm(near(l["a"] - v[:3]), axis=1) for v in np.array(centred()["voids"])]).min(0)
    assert len(l) >= 3 * 2 * len(VOIDS) and ends.min() < 0.1, (len(l), ends.min())
    d = near(l["b"] - l["a"]).astype(float)
    assert (np.linalg.norm(d, axis=1) > 0).all()
    # one alone: its own body and those of its neighbours, the arrows of it alone
    r, c, _, l, _ = shapes("stretch", row=1)
    assert np.linalg.norm(near(l["a"] - VOIDS[1][:3]), axis=1).max() < 2 * VOIDS[1][3], r["note"]
    r = preset("depths", row=1)
    assert r["scene"]["triangles"] > 200 and r["bar"], r


def t_one_row():
    """One void chosen: its folds alone, the flow that of the one alone."""
    r, c, _, _, _ = shapes("folds", row=2)
    on_edges(c, VOIDS[2:3])
    assert r["note"] == "" and np.linalg.norm(near(c["x"] - VOIDS[2][:3]), axis=1).max() < 1.4 * VOIDS[2][3], r
    r, _, _, l, _ = shapes("flow", row=2)
    d = np.linalg.norm(near(l["a"] - VOIDS[2][:3]), axis=1)
    assert (d < 0.5 * VOIDS[2][3]).sum() > 100 and [k["text"] for k in r["key"]][::2] == ["Walls", "Halos"] and r["note"] == "", (d.min(), r["key"], r["note"])


def t_nothing_there():
    """Nothing folded at a wide smoothing, a group catalogue without one of its columns: said, and the rest still shown."""
    import h5py
    r = preset("skeleton", smoothing=20.0)
    assert r["note"].startswith("nothing has folded yet") and r["key"] == [] and r["scene"]["triangles"] == 0, r
    f = SIM / "groups_000" / "fof_subhalo_tab_000.0.hdf5"
    keep = f.read_bytes()
    try:
        with h5py.File(f, "a") as h:
            del h["Group/Group_R_Crit200"]
        r = preset("flow", row=0)
        assert "no halos" in r["note"] and r["scene"]["lines"] > 100 and r["scene"]["triangles"] > 100, r
    finally:
        f.write_bytes(keep)
    r = preset("flow", row=0)
    assert r["note"] == "" and r["scene"]["balls"] > 0, r


def t_command():
    """lamina skeleton-mesh: the least smoothing it names is one it takes; what is missing is named."""
    def said(*args):
        if not LAMINA.exists():
            raise Skip("./lamina is not built (make lamina)")
        p = subprocess.run([str(LAMINA), "skeleton-mesh", *map(str, args)], capture_output=True, text=True, timeout=600)
        return p.returncode, p.stderr
    out = ["-o", TMP / "least.hdf5"]
    for given in ([ROOT], [WAVES, "--ics", SIM / "combined_ics.hdf5", "--box-mpc", 100]):       # (1.875 and 3.125 Mpc)
        code, text = said(*given, "--smoothing", 0.01, *out)
        m = re.search(r"at least ([0-9.]+) Mpc", text)
        assert code == 2 and m, (code, text)
        code, text = said(*given, "--smoothing", m[1], *out)
        assert code == 0, (m[1], code, text)
    code, text = said(TMP / "gone" / "ps_output", *out)
    assert code != 0 and "no grids at" in text, (code, text)


def t_why_not():
    """What each preset needs, said in a word where it is not there."""
    want = {"skeleton": "needs the ", "classes": "class", "streams": "streams", "folds": "streams", "halos": "group catalogue"}
    for pid, word in want.items():
        r = preset(pid, root=BARE)
        assert word in r.get("why", ""), (pid, r)
    for pid in ("voids", "flow"):
        assert "why" not in preset(pid, root=BARE), pid


# ------------------------------------------------------------------------------------------------- the app
RUNNING = []                                # (the stand-in of t_beside_a_run: no other run of this computer counts)


def app(args, env):
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    e = {**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "LAMINA_ANALYSIS_CACHE": str(TMP / "cache"),
         "PATH": only_programs(TMP, RUNNING), **(env or {})}
    return subprocess.run([str(APP), *map(str, args)], capture_output=True, text=True, timeout=900, env=e)


def t_gpu():
    """Every preset: the graphics card draws what the CPU draws (the pixels at an outline may differ)."""
    env = gpu_env()
    if env is None:
        raise Skip("no X display and no Xvfb")
    f = TMP / "scenes.json"
    rs = [{"id": p, "root": str(ROOT.parent), "output": str(ROOT), "lo": [0, 0, 0], "hi": [BOX] * 3, "detail": 128, **centred(), "row": row, "table": tree(),
           "cam_before": {"yaw": 50, "pitch": -20, "width": 360, "height": 300, "scale": 4.0, "target": [30, 30, 30]},
           "cam": {"yaw": -35, "pitch": 25, "width": 360, "height": 300}, "fit": 0.92, "width": 360, "height": 300,
           "back": [0.1, 0.1, 0.12], "out": str(TMP / f"{p}{row}.gpu"), "quick": quick} for p, row in [*((p, 0) for p in IDS), ("flow", -1)] for quick in (False, True)]
    f.write_text(json.dumps({"scenes": rs}))
    first = ""
    for backend in ("", "opengl"):
        if backend and (not sys.platform.startswith("linux") or "OpenGL" in first):          # (that is what it was drawn with already)
            continue
        p = app(["--volume-check", f], dict(env, **({"LAMINA_RHI": backend} if backend else {})))
        if "no GPU" in p.stdout + p.stderr or "no RHI" in p.stdout + p.stderr:
            raise Skip((p.stdout + p.stderr).strip().splitlines()[-1][:200])
        assert p.returncode == 0, (p.stdout + p.stderr)[-2000:]
        j = json.loads(p.stdout[p.stdout.index("{"):])
        if not j.get("gpu"):
            if backend:
                continue                     # (no OpenGL here)
            raise Skip(str(j)[:200])
        first = j["gpu"]
        assert len(j["scenes"]) == len(rs), len(j["scenes"])
        for s in j["scenes"]:
            assert "error" not in s and s["mean"] < 0.5 and s["over2"] < 0.02 and s["over24"] < 2e-3, (j["gpu"], s)
            assert s["strips_same"], (j["gpu"], s)      # (drawn in shorter frames, and after one given up)


def steps(*st, env=None, root=ROOT, home="none", dirs=()):
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(root)}, {"subtab": "3D"}] + list(st)}))
    p = app(["--root", TMP / home, "--dir", ROOT.parent, "--dir", BARE.parent, *(x for d in dirs for x in ("--dir", d)), "--explore-steps", f], env)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout[p.stdout.index("["):])
    assert out[0].get("selected"), out[0]
    return out[1:]


def dumps(d):
    return [x["view3d"] for x in d if "outputs" in x]


def t_menu():
    """Each entry shows its preset, of the whole box; the map's field comes back as it was; Void goes to one void and back."""
    st = [{"set": {"view3d_toggle": True}}, {"wait3d": 60000, "dump": True}]
    for n in NAMES:
        st += [{"set": {"view3d_preset": n}}, {"wait3d": 120000, "dump": True}]
    st += [{"set": {"view3d_void": 1}}, {"wait3d": 120000, "dump": True}, {"set": {"view3d_void": 0}}, {"wait3d": 120000, "dump": True},
           {"set": {"view3d_preset": "The map's field"}}, {"wait3d": 60000, "dump": True}]
    d = dumps(steps(*st, env={"LAMINA_RHI": "none"}))
    n = 1 + len(NAMES)
    assert d[0]["presets"][:n] == ["The map's field"] + NAMES, d[0]["presets"]               # (the later ones: tests of their own)
    assert d[0]["preset"] == "" and "built" not in d[0], d[0]
    for v, pid, name in zip(d[1:n], IDS, NAMES):
        assert v["preset"] == pid and v["built"]["id"] == pid and v["settled"] and name in v["title"], (pid, v)
        assert not v["close"], v
        assert all(len(b[0]) < 5 for b in v["range"]["boxes"]), (pid, v["range"])      # (short numbers: 1.74, not 1.7378)
    one = d[n]
    half = 0.5 * (one["hi"][0] - one["lo"][0])
    middle = [0.5 * (a + b) for a, b in zip(one["lo"], one["hi"])]
    big = VOIDS[0]
    assert np.abs(near(np.array(middle) - big[:3])).max() < 2.5 and 1.0 < half / big[3] < 2.0, (middle, half)
    assert one["close"] and one["built"]["key"] != d[n - 1]["built"]["key"] and one["void"].startswith("void "), one
    whole, last = d[n + 1:]
    assert whole["preset"] == "flow" and not whole["close"] and whole["void"] == "Whole box" and whole["built"] == d[n - 1]["built"], whole
    assert last["preset"] == "" and not last["close"] and last["tf"] == d[0]["tf"], (last["tf"], d[0]["tf"])


def t_own_look_and_state():
    """A preset's sliders are its own: moved, they change its picture; the state remembers the preset and its smoothing."""
    d = steps({"set": {"view3d_toggle": True}}, {"wait3d": 60000, "dump": True}, {"set": {"view3d_preset": "Voids"}},
              {"wait3d": 120000, "dump": True}, {"set": {"view3d_smoothing": 3.0}}, {"wait3d": 120000, "dump": True}, {"state": True},
              {"set": {"view3d_style": "planes"}}, {"wait3d": 60000, "dump": True}, env={"LAMINA_RHI": "none"})
    first, voids, wide, planes = dumps(d)
    acts = [x["contours_enabled"] for x in d if "outputs" in x]
    assert acts == [True, False, False, True], f"the map's settings act on the map's field only: {acts}"
    assert voids["tf"] != first["tf"] and voids["smoothing"][0] != 3.0 and wide["smoothing"][0] == 3.0, (voids["smoothing"], wide["smoothing"])
    assert wide["built"]["shapes"] != voids["built"]["shapes"], wide["built"]
    s = [x["state"] for x in d if "state" in x][0]
    assert s.get("view3d_preset") == "voids", s.get("view3d_preset")
    assert planes["preset"] == "" and planes["tf"] == first["tf"], planes["preset"]
    # the sliders on a preset: the density's volume seen with other limits, the surfaces as they were
    d = dumps(steps({"restore": s}, {"set": {"view3d_toggle": True}}, {"wait3d": 120000, "dump": True}, {"set": {"view3d_lo": 100, "view3d_vol_opacity": 50}},
                    {"wait3d": 60000, "dump": True}, env={"LAMINA_RHI": "none"}))
    assert d[0]["preset"] == "voids" and d[0]["smoothing"][0] == 3.0 and d[0]["built"]["shapes"] == wide["built"]["shapes"], d[0]
    assert d[1]["tf"]["lo"] < d[0]["tf"]["lo"] - 0.5 and d[1]["tf"]["opacity"] < d[0]["tf"]["opacity"], (d[0]["tf"], d[1]["tf"])
    assert d[1]["built"]["shapes"] == d[0]["built"]["shapes"], d[1]["built"]


def t_follows():
    """Another run and another smoothing of the voids while a preset needs them, Voids unticked; files written again."""
    show = [{"set": {"view3d_toggle": True}}, {"wait3d": 60000}, {"set": {"view3d_preset": "Flow out of voids"}}, {"wait3d": 120000, "dump": True}]
    d = dumps(steps(*show, {"select": str(BARE)}, {"wait3d": 120000, "dump": True}, {"set": {"void_sigma": 2.5}},
                    {"wait3d": 120000, "dump": True}, {"set": {"view3d_void": 1}}, {"wait3d": 120000, "dump": True},
                    {"set": {"void_sigma": 1.5}}, {"wait3d": 120000, "dump": True}, env={"LAMINA_RHI": "none"}))
    for v in d:
        assert v["settled"] and v.get("built") and "Flow out of voids" in v["title"], v
    assert d[0]["presets"] != d[1]["presets"] and d[1]["preset"] == "flow", d[1]["presets"]             # (the other run has no streams)
    for v in d[3:]:                              # the void named is the one the window is around, in the catalogue there now
        middle = 0.5 * (np.array(v["lo"]) + v["hi"])
        assert v["close"] and np.abs(near(middle - v["close_void"][1:])).max() < 0.1 * BOX / 2, (middle, v["close_void"])
    old, vel = ROOT.with_name("ps_output.a_vel"), None
    keep = old.read_bytes()
    one = preset("flow", row=0)
    try:
        vel = np.frombuffer(keep, np.float32).reshape(N, N, N, 3).astype(float)
        old.write_bytes(((vel - BULK) * 2 + BULK).astype(np.float32).tobytes())
        two = preset("flow", row=0)
        assert two["bar"]["hi"] > 1.5 * one["bar"]["hi"], (one["bar"], two["bar"])
    finally:
        old.write_bytes(keep)
    # in one run of the app: a refresh shows the density written again, and a grid that has come
    den, new, more = BARE.with_name("ps_output.a_den"), TMP / "new.a_den", BARE.with_name("ps_output.a_streams")
    keep = den.read_bytes()
    rho = np.frombuffer(keep, np.float32).reshape(N, N, N)
    new.write_bytes(np.roll(np.where(rho < 0.6, 1.0, rho), 5, 0).astype(np.float32).tobytes())         # its voids are gone
    try:
        d = dumps(steps({"set": {"view3d_toggle": True}}, {"wait3d": 60000}, {"set": {"view3d_preset": "Voids"}}, {"wait3d": 120000, "dump": True},
                        {"copy": [[str(new), str(den)], [str(ROOT.with_name("ps_output.a_streams")), str(more)]]}, {"refresh": True},
                        {"wait3d": 120000, "dump": True}, {"set": {"view3d_preset": "Multi-stream web"}}, {"wait3d": 120000, "dump": True},
                        env={"LAMINA_RHI": "none"}, root=BARE))
    finally:
        den.write_bytes(keep)
        more.unlink(missing_ok=True)
    assert d[0]["built"]["shapes"][0] > 500 and d[1]["built"]["shapes"][0] == 0, (d[0]["built"], d[1]["built"])
    assert "Multi-stream web (needs PS-DTFE's streams)" in d[0]["presets"] and "Multi-stream web" in d[1]["presets"], d[1]["presets"]
    assert d[2]["built"]["id"] == "streams" and d[2]["settled"], d[2]


def t_void_kept():
    """A void chosen for a preset stays chosen at another output, where it has another row, and when the view is closed and opened. A
    preset that needs none finds none elsewhere. A search that failed is made again from the menu."""
    show, flow, wait = [{"set": {"view3d_toggle": True}}, {"wait3d": 60000}], {"set": {"view3d_preset": "Flow out of voids"}}, {"wait3d": 120000, "dump": True}
    sigma = [{"select": str(BARE)}, {"set": {"void_sigma": 2.5}}, {"select": str(ROOT)}]
    whole = dumps(steps(*show, flow, wait, env={"LAMINA_RHI": "none"}))[0]
    _, x, y = whole["void_outlines"][-1]
    hit = {"gesture": {"on": "3d", "mouse": [[what, x, y] for what in ("move", "press", "release", "double", "release")]}}
    closed, field = dumps(steps(*show, flow, {"wait3d": 120000}, hit, wait, {"set": {"view3d_void": 0}}, {"wait3d": 120000}, {"set": {"view3d_preset": "Voids"}}, hit, wait,
                                env={"LAMINA_RHI": "none"}))
    assert closed["close"] and closed["preset"] == "flow" and not field["close"] and "void_outlines" not in field, (closed, field)       # (the next preset has none)
    d = steps(*sigma, *show, flow, {"wait3d": 120000}, {"set": {"view3d_void": 2}}, wait, {"set": {"view3d_toggle": False}}, {"sleep": 300}, *show, wait,
              {"select": str(BARE)}, wait, {"set": {"view3d_preset": "Voids"}}, wait, {"select": str(ROOT)}, wait, env={"LAMINA_RHI": "none"})
    one, again, there, other, back = [x for x in d if "outputs" in x]
    at = lambda x: np.array(x["view3d"]["close_void"][1:])      # noqa: E731
    assert one["view3d"]["close"] and again["view3d"]["close_void"] == one["view3d"]["close_void"], (one["view3d"], again["view3d"])
    assert again["void_chosen"] == one["void_chosen"] and one["void_chosen"], (one["void_chosen"], again["void_chosen"])
    assert there["view3d"]["preset"] == "flow" and there["view3d"]["close"] and np.abs(near(at(there) - at(one))).max() < 0.05 * BOX, (at(one), there["view3d"])
    assert other["view3d"]["built"]["id"] == back["view3d"]["built"]["id"] == "voids" and not back["voids"]["searching"], back["voids"]
    # to an output without the velocity: nothing is searched for, and its own field is shown whole; back in the box the map's slice is there
    still = TMP / "still" / "Waves" / "snapdir_000" / "ps_output"
    shutil.copytree(BARE.parent, still.parent, ignore=shutil.ignore_patterns("*.a_vel"))
    d = steps(*show, flow, {"wait3d": 120000}, {"set": {"view3d_void": 2}}, {"wait3d": 120000}, {"select": str(still)}, wait, {"set": {"view3d_preset": "The map's field"}}, wait,
              dirs=[still.parent], env={"LAMINA_RHI": "none"})
    lacks, field = [x for x in d if "outputs" in x]
    assert lacks["view3d"]["message"] == "Flow out of voids: needs the velocity" and not lacks["view3d"]["close"] and not lacks["voids"]["searching"], (lacks["view3d"], lacks["voids"])
    assert field["view3d"]["lo"] == [0, 0, 0] and "built" not in field["view3d"] and field["view3d"]["settled"], field["view3d"]
    d = dumps(steps({"set": {"index": 9}}, *show, flow, {"wait3d": 120000}, {"set": {"view3d_void": 2}}, {"wait3d": 120000}, {"select": str(BARE)}, {"wait3d": 120000},
                    {"set": {"view3d_void": 0}}, {"wait3d": 120000}, {"set": {"view3d_style": "planes"}}, wait, {"set": {"index": 9}}, wait, env={"LAMINA_RHI": "none"}))
    assert d[0]["title"] == d[1]["title"] and not d[0]["close"], (d[0]["title"], d[1]["title"])
    den, go, over = BARE.with_name("ps_output.a_den"), TMP / "again", TMP / "again_now"
    whole, at = den.read_bytes(), den.stat().st_mtime_ns

    def put(what):                                # (the file as old as it was: the same search)
        den.write_bytes(what)
        os.utime(den, ns=(at, at))

    def mend():
        while not over.exists():
            time.sleep(0.02)
        put(whole)
    go.write_text("")
    put((10 * np.frombuffer(whole, np.float32)).tobytes())       # (no density in units of the mean)
    threading.Thread(target=mend, daemon=True).start()
    try:
        no, yes = dumps(steps(*show, flow, wait, {"copy": [[str(go), str(over)]]}, {"sleep": 1000}, {"set": {"view3d_void": {"data": -2}}}, wait,
                              root=BARE, env={"LAMINA_RHI": "none", "LAMINA_ANALYSIS_CACHE": str(TMP / "cache_again"), "LAMINA_CACHE_DIR": str(TMP / "kept_again")}))
    finally:
        over.write_text("")
        put(whole)
    assert "built" not in no and no["void_first"][1].startswith("No voids") and yes.get("built", {}).get("id") == "flow" and yes["voids"], (no, yes)


def t_beside_the_map():
    """What else acts while a preset is on: the Overlays page as it was, the field's keys off; a slider belongs to the picture that is
    there: the field's until the preset's has come, and the field's again at once, for its volume was kept; a run the preset cannot
    show is searched for no voids."""
    def pick(name, **more):
        return {"set": {"view3d_preset": name, **{f"view3d_{k}": v for k, v in more.items()}}}
    d = steps({"set": {"view3d_toggle": True}}, {"wait3d": 60000}, pick("Flow out of voids"), {"wait3d": 120000}, {"subtab": "Overlays"},
              {"sleep": 300}, {"wait3d": 60000, "dump": True}, {"subtab": "3D"}, pick("The map's field"), {"wait3d": 60000},
              pick("Voids", lo=400, vol_opacity=80), {"wait3d": 120000, "dump": True}, pick("The map's field"), {"wait3d": 60000, "dump": True},
              pick("Multi-stream web"), {"wait3d": 120000}, pick("The map's field", lo=900), {"wait3d": 60000, "dump": True}, {"state": True},
              pick("Folds in voids"), {"wait3d": 120000, "dump": True}, {"select": str(BARE)}, {"sleep": 2500}, {"wait3d": 60000, "dump": True},
              {"set": {"view3d_toggle": False}}, pick("The map's field"), {"wait3d": 1000, "dump": True}, env={"LAMINA_RHI": "none"})
    state = [x["state"] for x in d if "state" in x][0]
    over, voids, back, again, folds, none, field = [x for x in d if "outputs" in x]
    assert over["voids"]["density_button"] == "" and over["covered"] == [] and not over["voids"]["ticked"], (over["voids"], over["covered"])
    assert not over["can"]["previous_field"] and not over["can"]["next_field"], over["can"]
    (a, b), tf = back["view3d"]["volume"]["qrange"], back["view3d"]["tf"]
    assert abs(tf["lo"] - (a + 0.4 * (b - a))) < 1e-3 * (b - a) and tf["opacity"] > voids["view3d"]["tf"]["opacity"], (tf, a, b)
    now = again["view3d"]["tf"]
    assert abs(now["lo"] - (a + 0.9 * (b - a))) < 1e-3 * (b - a) and now["opacity"] == tf["opacity"], (now, tf, a, b)
    assert list(state["vol3d_ranges"].values())[0][0] == now["lo"] and state["vol3d_opacity"] == 80, (state["vol3d_ranges"], now)
    assert folds["view3d"]["built"]["id"] == "folds" and none["view3d"]["message"] == "Folds in voids: needs PS-DTFE's streams", none["view3d"]
    assert not none["voids"]["searching"] and none["voids"]["note"] == "", none["voids"]
    assert "smoothing" not in field["view3d"] and field["view3d"]["preset"] == "", field["view3d"]


def t_ics_chosen():
    """Initial conditions chosen by hand: the skeleton is there at once, and after the settings were restored."""
    far, start = TMP / "far" / "Waves" / "snapdir_000" / "ps_output", TMP / "apart" / "start.hdf5"
    far.parent.mkdir(parents=True)
    start.parent.mkdir()
    for f in BARE.parent.glob("ps_output*"):
        shutil.copy(f, far.parent)
    shutil.copy(SIM / "snapdir_000" / "combined_000.hdf5", far.parent)
    shutil.copy(SIM / "combined_ics.hdf5", start)
    side = json.loads(far.with_name("ps_output.gui.json").read_text())
    far.with_name("ps_output.gui.json").write_text(json.dumps(dict(side, input_file=str(far.parent / "combined_000.hdf5"), input_type=105)))
    show = [{"set": {"view3d_toggle": True}}, {"wait3d": 60000}]
    pick = [{"set": {"view3d_preset": "Caustic skeleton"}}, {"wait3d": 120000, "dump": True}]
    env, kw = {"LAMINA_RHI": "none", "LAMINA_CACHE_DIR": str(TMP / "kept_ics")}, {"root": far, "dirs": [far.parent]}
    d = steps(*show, {"wait3d": 60000, "dump": True}, {"ics": str(start)}, *pick, {"set": {"view3d_preset": "The map's field"}}, {"wait3d": 60000},
              {"set": {"view3d_toggle": False}}, {"state": True}, env=env, **kw)
    before, there = dumps(d)
    assert before["presets"][1] == "Caustic skeleton (needs the initial conditions)" and there["presets"][1] == "Caustic skeleton", (before["presets"], there["presets"])
    assert there["built"]["id"] == "skeleton" and there["built"]["shapes"][0] > 1000, there
    state = [x["state"] for x in d if "state" in x][0]
    d = dumps(steps({"restore": state}, {"wait3d": 1000, "dump": True}, env=env, **kw))
    assert d[0]["presets"][1] == "Caustic skeleton", d[0]["presets"]


def t_beside_a_run():
    """Beside a run and with little memory free the skeleton is asked for once a choice; No: said, and good until the run ends."""
    if sys.platform == "win32" or not shutil.which("pgrep"):
        raise Skip("no pgrep here")
    exe = TMP / "fake_run" / "PS-DTFE"
    exe.parent.mkdir(exist_ok=True)
    shutil.copy(shutil.which("sleep"), exe)
    if sys.platform == "darwin":        # macOS kills a copy of a system program unless it is signed again (ad hoc)
        subprocess.run(["codesign", "-f", "-s", "-", str(exe)], check=True, capture_output=True)
    run = subprocess.Popen([str(exe), "600"])
    RUNNING.append(run.pid)
    (TMP / "go").write_text("")
    over = TMP / "over"

    def end():
        while run.poll() is None:
            if over.exists():
                run.terminate()
                run.wait()
            time.sleep(0.05)
    waiter = threading.Thread(target=end, daemon=True)
    waiter.start()
    st = [{"set": {"view3d_toggle": True}}, {"wait3d": 60000, "dump": True}, {"set": {"view3d_preset": "Flow out of voids"}}, {"wait3d": 120000},
          {"set": {"view3d_void": 1}}, {"wait3d": 120000}, {"heavy": False}, {"set": {"view3d_smoothing": 3.4}}, {"wait3d": 120000, "dump": True},
          {"set": {"index": 5}}, {"wait3d": 120000, "dump": True},
          {"set": {"view3d_preset": "Caustic skeleton"}}, {"wait3d": 60000, "dump": True}, {"set": {"index": 7}}, {"wait3d": 60000, "dump": True},
          {"copy": [[str(TMP / "go"), str(over)]]}, {"sleep": 3000}, {"set": {"index": 9}}, {"wait3d": 120000, "dump": True}]
    try:
        d = steps(*st, env={"LAMINA_RHI": "none", "LAMINA_FREE_GB": "4.1", "LAMINA_ANALYSIS_CACHE": str(TMP / "cache_run"),
                              "LAMINA_CACHE_DIR": str(TMP / "kept_run")})
    finally:
        run.terminate()
        run.wait()
        RUNNING.remove(run.pid)
    asked = [x["asked_heavy"].count("Caustic skeleton: PS-DTFE is running. This needs about") for x in d if "asked_heavy" in x and "Caustic skeleton" in x["asked_heavy"]]
    v = dumps(d)
    assert "no walls: not made beside the run" in v[1]["built"]["note"] and "Walls" not in v[1]["built"]["key"], v[1]
    assert "no walls" in v[2]["built"]["note"], v[2]
    assert v[3]["message"] == "Caustic skeleton: not made beside the run" == v[4]["message"] and "built" not in v[3], (v[3], v[4])
    assert asked == [1, 1, 1], [(i, x["asked_heavy"]) for i, x in enumerate(d) if "asked_heavy" in x]              # (the flow of one void: yes; at another smoothing: no; the skeleton chosen: no)
    assert v[5]["built"]["id"] == "skeleton" and v[5]["built"]["shapes"][0] > 1000, v[5]


def t_saved():
    """Each preset's saved picture has a name of its own, a colour bar to choose only where there is one, and is drawn at its
    own size, not the screen's picture enlarged."""
    env = gpu_env()
    if env is None:
        raise Skip("no X display and no Xvfb")
    st = [{"set": {"view3d_toggle": True}}, {"wait3d": 60000}]
    for n in ("Voids", "Halos", "Flow out of voids"):
        st += [{"set": {"view3d_preset": n}}, {"wait3d": 120000}, *([{"set": {"view3d_void": 1}}, {"wait3d": 120000}] if "Flow" in n else []), {"save_info": True}, {"save_dialog": {"accept": False}}]
        if n == "Halos":
            st += [{"save3d": {"path": str(TMP / "big.png"), "side": 3000}}, {"wait3d": 120000, "dump": True}]
    d = steps(*st, env=env)
    stems = [x["stem"] for x in d if "stem" in x]
    assert [w in s for w, s in zip(("_Voids_", "_Halos_", "_Flow-out-of-voids_"), stems)] == [True] * 3 and "void" in stems[2].split("_")[-1], stems
    bars = [(x["dialog"]["enabled"]["colorbar"], x["dialog"]["enabled"]["colorbar_label"]) for x in d if "dialog" in x]
    assert bars == [(False, False), (True, True), (True, True)], bars
    v = dumps(d)[0]
    if v["drawn_by"].startswith("CPU"):
        raise Skip("no GPU: " + v["drawn_by"])
    from PIL import Image
    a = np.asarray(Image.open(TMP / "big.png").convert("RGB")).astype(float)
    assert max(a.shape) >= 2900, a.shape
    # an edge drawn at the picture's own size changes from one pixel to the next; an enlarged one only over several
    jump = np.abs(np.diff(a, axis=1)).max(-1)
    wide = np.abs(a[:, 3:] - a[:, :-3]).max(-1)
    assert np.percentile(jump, 99.99) > 0.6 * np.percentile(wide, 99.99), (np.percentile(jump, 99.99), np.percentile(wide, 99.99))


def t_greyed():
    """A run without streams, classes, halos and initial conditions: what needs them is greyed, with the reason."""
    d = dumps(steps({"set": {"view3d_toggle": True}}, {"wait3d": 60000, "dump": True}, env={"LAMINA_RHI": "none"}, root=BARE))[0]
    assert d["presets"][:1 + len(NAMES)] == ["The map's field", "Caustic skeleton (needs the snapshot)", "Walls, filaments, nodes (needs PS-DTFE's caustic classes)",
                                "Multi-stream web (needs PS-DTFE's streams)", "Voids", "Separate voids", "Depth of voids", "Surroundings of voids", "Expansion of voids", "Folds in voids (needs PS-DTFE's streams)",
                                "Halos (needs a group catalogue)", "Flow out of voids"], d["presets"]


if __name__ == "__main__":
    for t in (t_waves, t_corner, t_swallowtail, t_threads_and_missing, t_refused, t_wide_smoothing, t_voids, t_halos, t_flow, t_folds_and_classes, t_own_shapes, t_one_row,
              t_nothing_there, t_command, t_why_not, t_gpu, t_menu, t_own_look_and_state, t_follows, t_void_kept, t_beside_the_map, t_ics_chosen, t_beside_a_run, t_saved, t_greyed):
        check(t.__name__, t)
    raise SystemExit(summary())
