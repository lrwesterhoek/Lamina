"""lamina nexus (src/analysis/tools/tool_nexus.cc, nexus.cc, nexus_scales.cc): the NEXUS+ map of nodes, filaments, walls and
voids, on a synthetic simulation (tests/_halo_sim.py) with NumPy and scipy as the reference.
  * the map with thresholds given == the signatures by full FFTs and numpy's eigenvalues, over all scales.
  * shapes, along the grid's axes and oblique: a ball is a node, a rod a filament, a sheet a wall, the space around a void.
  * the thresholds: the lowest node signature at which half of the heavy objects are dense enough (scipy's labels), the
    peak of |d M^2 / d log S| of the filaments and of the walls, the least sizes; the settings taken where none are given.
  * the same map with 1 and 4 threads, with less memory (the density read twice; the transforms in sets), in another unit and precision, shifted with
    the box, and from blocks.
  * the shares of volume, mass and multi-stream regions; the halos of the group catalogue and by friends of friends (from
    snapshots with and without h in their units, and in a box that does not start at 0).
  * refusals; plot_nexus.py measures and draws.
Usage:  python3 tests/py_lamina_nexus_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy, scipy)"""
import json
import os
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok, setup, summary

TMP = Path(setup("lamina_nexus_"))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
    from scipy import fft, ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
except ImportError as e:
    print(f"SKIP: needs h5py, numpy and scipy ({e})")
    sys.exit(0)

from _halo_sim import BOX, H, N, SNAP, Sim, write_header  # noqa: E402

VOID, WALL, FILAMENT, NODE = range(4)
SCALES = [0.7, 1.0, 1.6, 3.0]                           # Mpc/h
CELL = BOX / N * H                                      # Mpc/h
RHO = 0.3089 * 2.77536627e11                            # the mean density in Msun/h / (Mpc/h)^3


def check(what, ok, detail=""):
    check_ok(what, bool(ok), str(detail))


def run(*args, threads=None, **more):
    env = dict(os.environ, **more, **({"OMP_NUM_THREADS": str(threads)} if threads else {}))
    p = subprocess.run([str(LAMINA), "nexus", *map(str, args)], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


def table(path):
    out = {}
    with h5py.File(path) as f:
        f.visititems(lambda k, v: out.__setitem__(k, v[()]) if isinstance(v, h5py.Dataset) else None)
        out.update({"@" + k: v for k, v in f.attrs.items()})
    return out


def output(name, rho, lo=0.0, side=None, **fields):
    """a grid output in a folder of its own, its box as the simulation's; 'side': more for its .gui.json"""
    d = TMP / name
    d.mkdir()
    n = len(rho)
    rho.astype(np.float32).tofile(d / "out.a_den")
    for k, v in fields.items():
        v.astype(np.float32).tofile(d / f"out.{k}")
    (d / "out.gui.json").write_text(json.dumps({"dim": 3, "periodic": True, "box_mpc": [lo, lo + BOX] * 3, **(side or {})}))
    return d / "out", n


def classes(root, n=N):
    return np.fromfile(f"{root}.a_nexusClass", np.float32).reshape(n, n, n).astype(int)


# ---- the reference ----
def eigenvalues(F, s, log):
    """of the smoothed field's second derivatives times s^2 (for a logarithm: of 10 to it, over its mean)"""
    n = F.shape[0]
    k, kz = 2 * np.pi * np.fft.fftfreq(n) * s, 2 * np.pi * np.fft.rfftfreq(n) * s
    even = [k[:, None, None], k[None, :, None], kz[None, None, :]]
    odd = [np.where(np.isclose(np.abs(q), np.pi * s), 0, q) for q in even]
    G = F * np.exp(-sum(q ** 2 for q in even) / 2)
    back = lambda a: fft.irfftn(a, s=(n,) * 3)          # noqa: E731
    g, grad = (back(G), [back(1j * q * G) for q in odd]) if log else (None, None)
    M = np.empty((n, n, n, 3, 3))
    a = np.log(10)
    for i in range(3):
        for j in range(i, 3):
            h = back(-(even[i] ** 2 if i == j else odd[i] * odd[j]) * G)
            if log:
                h = 10 ** g * a * (h + a * grad[i] * grad[j])
            M[..., i, j] = M[..., j, i] = h
    return np.linalg.eigvalsh(M) / ((10 ** g).mean() if log else 1)


def signatures(rho, scales):
    F, L = fft.rfftn(rho.astype(np.float64)), fft.rfftn(np.log10(np.maximum(rho, 1e-4).astype(np.float64)))
    best = [np.zeros(rho.shape) for _ in range(3)]
    for s in scales:
        l1, l2, l3 = np.moveaxis(eigenvalues(F, s, False), -1, 0)
        with np.errstate(all="ignore"):
            best[0] = np.maximum(best[0], np.where(l3 < 0, l3 ** 2 / np.abs(l1), 0))
            l1, l2, l3 = np.moveaxis(eigenvalues(L, s, True), -1, 0) * rho.mean(dtype=np.float64)
            r2, r3 = np.abs(l2 / l1), np.maximum(1 - np.abs(l3 / l1), 0)
            best[1] = np.maximum(best[1], np.where(l2 < 0, r2 * np.abs(l2) * r3, 0))
            best[2] = np.maximum(best[2], np.where(l1 < 0, np.maximum(1 - r2, 0) * r3 * np.abs(l1), 0))
    return best                                          # node, filament, wall


def pieces(mask):
    """labels of the connected cells across the box's edges, 1.. (0: outside the mask)"""
    lab, k = ndimage.label(mask)
    a, b = [], []
    for ax in range(3):
        p, q = np.take(lab, 0, ax), np.take(lab, -1, ax)
        a.append(p[(p > 0) & (q > 0)]), b.append(q[(p > 0) & (q > 0)])
    a, b = np.concatenate(a), np.concatenate(b)
    _, joined = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(k + 1, k + 1)), directed=False)
    return np.where(lab > 0, joined[lab] + 1, 0)


def large(mask, least, weight=None):
    lab = pieces(mask)
    return (np.bincount(lab.ravel(), None if weight is None else weight.ravel().astype(float))[lab] >= least) & mask


def close_to(sig, t):                                   # signatures come in steps of a thousandth
    return np.abs(sig / t - 1) < 2.5e-3


sim = Sim(TMP)
rho, snapdir = sim.rho, sim.sim / f"snapdir_{SNAP:03d}"
root = snapdir / "ps_output"
node, filament, wall = signatures(rho, [s / CELL for s in SCALES])
scales = ("--scales", ",".join(map(str, SCALES)))

# ---- the map, thresholds given ----
t = [float(np.quantile(node, 0.99)), float(np.quantile(filament, 0.9)), float(np.quantile(wall, 0.75))]
rc, said = run(root, *scales, "--thresholds", ",".join(map(repr, t)), "--min-node", 0, "--min-filament", 0, "--min-wall", 0, "--halos", "none", "-o", TMP / "given.h5")
check("lamina nexus runs", rc == 0, said)
want = np.where(node >= t[0], NODE, np.where(filament >= t[1], FILAMENT, np.where(wall >= t[2], WALL, VOID)))
got = classes(root)
edge = close_to(node, t[0]) | close_to(filament, t[1]) | close_to(wall, t[2])
check("the map is the signatures by full FFTs and numpy's eigenvalues", np.array_equal(got[~edge], want[~edge]) and edge.mean() < 0.01,
      f"{(got != want).sum()} cells differ, {edge.sum()} on an edge")
check("  each of the four kinds is there", all((got == k).mean() > 0.005 for k in range(4)), np.bincount(got.ravel()))
g = table(TMP / "given.h5")
check("  the thresholds given are the ones used", np.allclose(g["threshold"][1:], t[::-1], rtol=2e-3), g["threshold"])

# ---- shapes ----
X, Y, Z = np.meshgrid(*[np.arange(48) - 23.5] * 3, indexing="ij")
across = lambda q: ((q + 24) % 48 - 24) ** 2 / 2         # noqa: E731  (to the nearest of the planes q = 0, 48, ..., q = x - y or x + y)
for name, r2, kind in (("ball", X ** 2 + Y ** 2 + Z ** 2, NODE), ("rod", X ** 2 + Y ** 2, FILAMENT), ("sheet", Z ** 2, WALL),
                       ("rod along (1, 1, 0)", across(X - Y) + Z ** 2, FILAMENT), ("sheet across (1, 1, 0)", across(X + Y), WALL)):
    shape = 0.1 + 20 * np.exp(-r2 / (2 * 1.5 ** 2))
    out, n = output(name, shape / shape.mean())
    rc, said = run(out, "--thresholds", "1,0.2,0.2", "--min-node", 0, "--min-filament", 0, "--min-wall", 0)
    c = classes(out, n) if rc == 0 else np.full((n,) * 3, -1)
    inside, far = r2 < 1, r2 > 14 ** 2
    check(f"the middle of a {name} is a {['void', 'wall', 'filament', 'node'][kind]}, the space far from it a void",
          rc == 0 and inside.any() and far.any() and (c[inside] == kind).all() and (c[far] == VOID).all(), (said[-300:], np.unique(c[inside], return_counts=True)))

one = np.full((48,) * 3, 0.99)
one[24, 24, 24] += 0.01 * one.size
out, n = output("one", one)
centre = []
for s in (2, 3, 4, 5):                                   # in cells: a point whose three curvatures are the same number
    rc, said = run(out, "--scales", s * BOX * H / 48, "--thresholds", "0.1,0.02,0.02", "--min-node", 0, "--min-filament", 0, "--min-wall", 0)
    centre.append(classes(out, n)[24, 24, 24] if rc == 0 else said[-300:])
check("a single dense cell is a node", centre == [NODE] * 4, centre)

# ---- the thresholds found ----
least = (2e12, 4.0, 6.0)                                 # Msun/h, (Mpc/h)^3
delta = 6.0
sizes = ("--min-node", least[0], "--min-filament", least[1], "--min-wall", least[2], "--delta", delta)
rc, said = run(root, *scales, *sizes, "-o", TMP / "found.h5", threads=4)
f, found = table(TMP / "found.h5"), classes(root)
check("the thresholds are found", rc == 0 and (f["threshold"][1:] > 0).all(), said)
_, t_wall, t_filament, t_node = f["threshold"]
cell_mass = RHO * CELL ** 3 / rho.mean(dtype=np.float64)


def dense_share(s):
    lab = pieces(node >= s)
    cells, mass = np.bincount(lab.ravel())[1:], np.bincount(lab.ravel(), rho.ravel().astype(float))[1:]
    heavy = (cells > 0) & (mass * cell_mass >= least[0])
    return heavy.sum(), (mass[heavy] / cells[heavy] > delta * rho.mean()).mean() if heavy.any() else 0.0


share = [dense_share(t_node * (1 + 1e-6 + d)) for d in (0, -0.02, -0.05, -0.1, -0.2, -0.4)]
check("nodes: half of the heavy objects are dense at the threshold, fewer below it", share[0][1] >= 0.5 and all(s < 0.5 for _, s in share[2:]), share)
at = np.linspace(2, len(f["node/signature"]) - 3, 8).astype(int)
mine = [dense_share(s * (1 + 1e-6)) for s in f["node/signature"][at]]
check("  the curve of that share is scipy's", all(abs(a - b) <= 1 for (a, _), b in zip(mine, f["node/objects"][at])) and
      np.allclose([s for _, s in mine], f["node/dense_share"][at], atol=0.03), (mine, f["node/objects"][at], f["node/dense_share"][at]))


def peak(name, sig, left):
    """|d M^2 / d log10 S| in steps of 0.001, smoothed over 0.1, against the table's"""
    e = np.arange(-9, 6, 0.001)
    log = np.log10(np.maximum(sig[left], 1e-9))
    h, _ = np.histogram(log, e, weights=rho[left].astype(float) / rho.sum(dtype=np.float64))
    v, _ = np.histogram(log, e, weights=np.full(log.size, 1 / rho.size))
    h[0] = v[0] = 0
    above, volume = (np.append(np.cumsum(q[::-1])[::-1], 0) for q in (h, v))
    curve = ndimage.gaussian_filter1d((above[:-1] ** 2 - above[1:] ** 2) / 0.001, 100, mode="constant")
    top = e[:-1][curve >= 0.9995 * curve.max()] + 0.0005
    broad = e[:-1][curve >= 0.99 * curve.max()] + 0.0005
    x = np.log10(f[f"{name}/signature"])
    k = {"wall": WALL, "filament": FILAMENT}[name]
    check(f"{name}s: the threshold is where |d M^2 / d log S| peaks", top[0] - 0.01 <= np.log10(f["threshold"][k]) <= top[-1] + 0.01, (top[[0, -1]], f["threshold"][k]))
    check("  the range within 1% of the peak", np.allclose(np.log10([f["threshold_low"][k], f["threshold_high"][k]]), broad[[0, -1]], atol=0.02),
          (f["threshold_low"][k], f["threshold_high"][k], 10 ** broad[[0, -1]]))
    check("  the curves are NumPy's", np.allclose(f[f"{name}/mass_change"], np.interp(x, e[:-1] + 0.0005, curve), atol=0.02 * curve.max()) and
          np.allclose(f[f"{name}/mass_above"], np.interp(x, e, above), atol=0.002) and np.allclose(f[f"{name}/volume_above"], np.interp(x, e, volume), atol=0.002))


peak("filament", filament, found != NODE)
peak("wall", wall, found < FILAMENT)
is_node = large(node >= t_node, least[0] / cell_mass, rho)
is_filament = large((filament >= t_filament) & ~is_node, least[1] / CELL ** 3)
is_wall = large((wall >= t_wall) & ~is_node & ~is_filament, least[2] / CELL ** 3)
want = np.where(is_node, NODE, np.where(is_filament, FILAMENT, np.where(is_wall, WALL, VOID)))
sure = ~(close_to(node, t_node) | close_to(filament, t_filament) | close_to(wall, t_wall))
check("the least sizes are held to, pieces joined across the box's edges", (found != want)[sure].sum() <= 30 and (found != want).sum() <= 60,
      f"{(found != want).sum()} cells differ, {(found != want)[sure].sum()} of them not on an edge")
check("  the number of nodes", f["@nodes"] == len(np.unique(pieces(found == NODE))) - 1, f["@nodes"])

# ---- the settings taken where none are given ----
rc, said = run(root, "--no-grid", "--halos", "none", "-o", TMP / "own.h5")
own = table(TMP / "own.h5") if rc == 0 else {}
om = 0.3089 * 1.5 ** 3 / (0.3089 * 1.5 ** 3 + 0.6911)    # at z = 0.5
check("lengths of 0.5 to 4 Mpc/h in steps of sqrt(2), not below a cell", rc == 0 and np.allclose(own["scales_mpc_h"], [s for s in 0.5 * 2 ** (np.arange(7) / 2) if s >= CELL]), said)
check("a virialised halo's density (Bryan & Norman 1998) and the least sizes", rc == 0 and
      np.isclose(own["@delta"], (18 * np.pi ** 2 + 82 * (om - 1) - 39 * (om - 1) ** 2) / om, rtol=1e-6) and
      [own["@min_node_msun_h"], own["@min_filament_mpc_h3"], own["@min_wall_mpc_h3"]] == [5e13, 10, 10] and np.isclose(own["@redshift"], 0.5), own.get("@delta"))
check("--no-grid leaves the grid as it was", np.array_equal(classes(root), found))

# ---- the same map ----
rc, said = run(root, *scales, *sizes, "--halos", "none", threads=1)
check("the same map with 1 and with 4 threads", rc == 0 and np.array_equal(classes(root), found), said)
rc, said = run(root, *scales, *sizes, "--halos", "none", "--coarsen", 1, "--memory-gb", 0.1)
check("the same map with the density read twice", rc == 0 and np.array_equal(classes(root), found), said)
rc, said = run(root, *scales, *sizes, "--halos", "none", LAMINA_NEXUS_SETS="4")
check("the same map with the planes of the transforms in 4 sets, as on large grids", rc == 0 and (classes(root) != found).mean() < 5e-4, said)
half, _ = output("half", 0.5 * rho)
rc, said = run(half, *scales, *sizes)
check("the same map of half the density", rc == 0 and (classes(half) != found).mean() < 5e-4, said)
shift = (5, 40, 17)
rolled, _ = output("rolled", np.roll(rho, shift, (0, 1, 2)))
rc, said = run(rolled, *scales, *sizes)
check("a shifted box has the shifted map", rc == 0 and (classes(rolled) != np.roll(found, shift, (0, 1, 2))).mean() < 1e-4, said)
wide = TMP / "double"
wide.mkdir()
rho.astype(np.float64).tofile(wide / "out.a_den")
(wide / "out.gui.json").write_text((TMP / "half" / "out.gui.json").read_text())
rc, said = run(wide / "out", *scales, *sizes)
there = json.loads(subprocess.run([str(LAMINA), "explore", "outputs", "--root", str(TMP / "none"), "--dir", str(wide)], capture_output=True, text=True).stdout)
check("float64 grids: the same map in their precision, which Explore lists", rc == 0 and [o["fields"] for o in there] == [["density", "nexus_class"]] and
      np.array_equal(np.fromfile(wide / "out.a_nexusClass"), found.ravel()), (said[-300:], there))
coarse = rho.reshape(N // 2, 2, N // 2, 2, N // 2, 2).mean((1, 3, 5), dtype=np.float64)
small, _ = output("small", coarse)
a = run(small, "--scales", "1.4,2,3", *sizes, "-o", TMP / "small.h5")
b = run(root, "--scales", "1.4,2,3", *sizes, "--coarsen", 2, "--halos", "none")
c = classes(small, N // 2).repeat(2, 0).repeat(2, 1).repeat(2, 2)
check("--coarsen 2 is the map of the averaged grid, on the grid's own cells", a[0] == b[0] == 0 and (classes(root) != c).mean() < 1e-3, a[1] + b[1])

# ---- what they hold ----
d = rho.astype(np.float64)
folded = sim.streams >= 2
for key, want in (("volume_fraction", [(found == k).mean() for k in range(4)]), ("mass_fraction", [d[found == k].sum() / d.sum() for k in range(4)]),
                  ("density", [d[found == k].mean() / d.mean() for k in range(4)]), ("multistream_volume", [folded[found == k].mean() for k in range(4)]),
                  ("multistream_mass", [d[folded & (found == k)].sum() / d[found == k].sum() for k in range(4)]),
                  ("multistream_share", [(folded & (found == k)).sum() / folded.sum() for k in range(4)]),
                  ("streams", [sim.streams[found == k].mean(dtype=np.float64) for k in range(4)])):
    check(f"{key} == NumPy", np.allclose(f[key], want, rtol=1e-6), (f[key], want))
check("the map's middle slice is in the table", np.array_equal(f["class_slice"], found[:, :, N // 2]))

# ---- the halos ----
m200, first = sim.G["Group_M_Crit200"] * 1e10 / H, sim.first
at = f["halo/centre_mpc"]
cell = np.floor(at / (BOX / N)).astype(int) % N
check("halos: the catalogue's of 100 particles or more", f["@halo_mass"] == "M200c" and len(at) == ((sim.G["GroupLen"] >= 100) & (m200 > 0)).sum(), (f["@halo_mass"], len(at)))
check("  each in the environment its centre is in", np.array_equal(f["halo/environment"], found[tuple(cell.T)]))
near = cKDTree(sim.G["GroupPos"] / 1000 / H % BOX, boxsize=BOX).query(at % BOX)
check("  their centres and masses", near[0].max() < 1e-3 and np.allclose(f["halo/mass_msun"], m200[near[1]], rtol=1e-5), near[0].max())
bins = np.histogram(np.log10(f["halo/mass_msun"] * H), np.log10(f["halo/bin_edges_msun_h"]))[0]
check("  their numbers by mass", np.array_equal(f["halo/bin_counts"].sum(1), bins) and f["halo/bin_counts"].sum() == len(at), (f["halo/bin_counts"], bins))

xyz = sim.particles.astype(np.float64) / 1000 / H % BOX  # Mpc
pairs = cKDTree(xyz, boxsize=BOX).query_pairs(0.2 * BOX / len(xyz) ** (1 / 3), output_type="ndarray")
_, lab = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(xyz),) * 2), directed=False)
size = np.bincount(lab)
inside = np.minimum(N - 1, (xyz / (BOX / N)).astype(int))
top = {k: inside[m][np.argmax(rho[tuple(inside[m].T)])] for k in np.flatnonzero(size >= 100) for m in [lab == k]}   # each group's densest cell
particle = RHO * (BOX * H) ** 3 / len(xyz) / H           # Msun
want = sorted((size[k] * particle, int(found[tuple(c)]), *((c + 0.5) * BOX / N)) for k, c in top.items())


def snapshot(path, h_free, part=slice(None)):
    with h5py.File(path, "w") as s:
        head = write_header(s, 0.5, h_free=h_free, npart=len(xyz))
        head.attrs["NumFilesPerSnapshot"] = 1 if part == slice(None) else 4
        s["PartType1/Coordinates"] = (sim.particles / (H if h_free else 1)).astype(np.float32)[part]
        s["PartType1/ParticleIDs"] = np.arange(1, len(xyz) + 1, dtype=np.uint32)[part]
    return path


def same_groups(path, lo=0.0):
    q = table(path)
    got = sorted(zip(q["halo/mass_msun"], q["halo/environment"].astype(int), *(q["halo/centre_mpc"] - lo).T))
    # (another unit's rounding moves a few particles over the linking length)
    return q["@halo_mass"] == "FoF mass" and len(got) == len(want) > 10 and np.allclose(got, want, rtol=1e-3, atol=1e-5 * BOX)


for h_free in (False, True):
    rc, said = run(root, *scales, *sizes, "--halos", "fof", "--snapshot", snapshot(TMP / "snap.hdf5", h_free), "-o", TMP / "fof.h5")
    check(f"--halos fof: the groups of a k-d tree, each in its densest cell ({'no h' if h_free else 'h'} in the snapshot's units)", rc == 0 and same_groups(TMP / "fof.h5"), said[-600:])
with h5py.File(snapshot(TMP / "gadget4.hdf5", False), "r+") as s:
    parameters = s.create_group("Parameters").attrs
    for k in ("HubbleParam", "Omega0", "OmegaLambda"):
        parameters[k] = s["Header"].attrs[k]
        del s["Header"].attrs[k]
rc, said = run(root, *scales, *sizes, "--halos", "fof", "--snapshot", TMP / "gadget4.hdf5", "-o", TMP / "gadget4.h5")
check("  the same with the cosmology where Gadget-4 keeps it, in /Parameters", rc == 0 and same_groups(TMP / "gadget4.h5"), said[-600:])
moved, _ = output("moved", rho, lo=-BOX / 2, side={"input_file": str(TMP / "snap.hdf5")})
np.roll(rho, (N // 2,) * 3, (0, 1, 2)).tofile(f"{moved}.a_den")
rc, said = run(moved, *scales, *sizes, "-o", TMP / "moved.h5")
if rc == 0:
    want = sorted((m, e, *((np.array(c) + BOX / 2) % BOX)) for m, e, *c in want)
check("  the same in a box from -L/2 to L/2, the snapshot found by the .gui.json", rc == 0 and same_groups(TMP / "moved.h5", -BOX / 2), said[-600:])
alone = TMP / "ALONE" / "snapdir_050"
alone.mkdir(parents=True)
rho.tofile(alone / "ps_output.a_den")
snapshot(alone / "combined_050.hdf5", True)
rc, said = run(alone / "ps_output", *scales, *sizes, "-o", TMP / "alone.h5")
check("  the merged snapshot beside the grids", rc == 0 and f"halos: {len(want)} in friends-of-friends groups of" in said and table(TMP / "alone.h5")["halo/bin_counts"].sum() == len(want), said[-600:])
with h5py.File(TMP / "other.hdf5", "w") as s:
    write_header(s, 2.0, npart=1).attrs.update(HubbleParam=0.5, Omega0=0.2, OmegaLambda=0.8)
other, _ = output("other", rho, side={"input_file": str(TMP / "other.hdf5")})
rc, said = run(other, "-o", TMP / "other.h5", "--no-grid", "--halos", "none")
o = table(TMP / "other.h5") if rc == 0 else {}
check("the cosmology and redshift are the snapshot's the .gui.json names", rc == 0 and np.allclose([o["@omega_m"], o["@hubble_h"], o["@redshift"]], [0.2, 0.5, 2.0]), said[-300:])

# ---- refusals ----
with h5py.File(snapshot(TMP / "wide.hdf5", True), "r+") as s:
    s["Header"].attrs["BoxSize"] = 1.5 * BOX * 1000
for args, why in (((root, "--scales", "0.3"), "below a cell"), ((root, "--scales", "1,two"), "--scales takes numbers"), ((root, "--thresholds", "1,2"), "three"),
                  ((root, "--halos", "some"), "--halos is"), ((root, "--no-grid"), "needs a table"), ((TMP / "nothing",), "error"), ((root, "--coarsen", 7), "divide"), ((root, "--scales", "30"), "half the box"),
                  ((root, "--delta=-5"), "not negative"), ((root, "--thresholds=-1,0,0"), "three"), ((root, "--snapshot", TMP / "none.hdf5"), "no file"),
                  ((rolled, "--halos", "fof"), "no snapshot known"), ((rolled, "--halos", "catalogue"), "lamina nexus"),
                  ((root, "--halos", "fof", "--snapshot", snapshot(TMP / "part.hdf5", True, slice(0, 70000))), "one file of a snapshot"),
                  ((small, "--halos", "fof", "--snapshot", TMP / "wide.hdf5"), "another box")):
    rc, said = run(*args)
    check(f"refused: {' '.join(map(str, args[1:])) or 'no output'}", rc != 0 and why in said, said[-300:])
(TMP / "small" / "out.gui.json").write_text(json.dumps({"dim": 3, "periodic": False, "box_mpc": [0.0, BOX] * 3}))
rc, said = run(small)
check("refused: a region of a box", rc != 0 and "whole periodic box" in said, said[-300:])

flat = TMP / "flat"
flat.mkdir()
rho[0].astype(np.float32).tofile(flat / "out.a_den")
(flat / "out.gui.json").write_text(json.dumps({"dim": 2, "periodic": True, "box_mpc": [0.0, BOX] * 2}))
rc, said = run(flat / "out")
check("refused: a 2D grid", rc != 0 and "error" in said and not (flat / "out.a_nexusClass").exists(), said[-300:])

# ---- the figures ----
def draw(*args):
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_nexus.py"), *map(str, args), "--out", str(TMP / "figs")], capture_output=True, text=True,
                       env=dict(os.environ, MPLBACKEND="Agg"))
    return p.returncode, p.stderr[-600:], sorted(f.name for f in (TMP / "figs").glob("*"))


rc, said, drawn = draw("--output", root, "--scales", scales[1])
names = lambda *n: sorted([f"{a}.{b}" for a in n for b in ("pdf", "png")] + ["nexus.h5"])   # noqa: E731
check("plot_nexus.py measures and draws", rc == 0 and drawn == names("cosmic_web", "folded", "halos", "shares"), said + str(drawn))
rc, said, drawn = draw("--output", rolled)
check("  and leaves no figure of an earlier table", rc == 0 and drawn == names("cosmic_web", "shares"), said + str(drawn))
rc, said, drawn = draw("--output", rolled, "--snapshot", TMP / "snap.hdf5")
check("  with the snapshot given", rc == 0 and table(TMP / "figs" / "nexus.h5").get("@halo_mass") == "FoF mass", said + str(drawn))


def from_plots_tab(*args):
    """As the Plots tab runs it: a simulation's snapshot; its figures' folder and whether the map is there as a grid."""
    grid = Path(f"{root}.a_nexusClass")
    grid.unlink(missing_ok=True)
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_nexus.py"), "--sim", sim.sim.name, "--snap", str(SNAP), *args], capture_output=True,
                       text=True, env=dict(os.environ, MPLBACKEND="Agg", LAMINA_DATA_ROOT=str(sim.sim.parent), LAMINA_FIGURES_ROOT=str(TMP / "tab")))
    return p.returncode, p.stderr[-600:], sorted(f.name for f in (TMP / "tab/nexus" / sim.sim.name / f"snap{SNAP:03d}").glob("*")), grid.exists()


rc, said, drawn, grid = from_plots_tab("--scales", *scales[1].split(","))
check("  a snapshot of a simulation, without a grid", rc == 0 and drawn == names("cosmic_web", "folded", "halos", "shares") and not grid, said + str(drawn))
rc, said, drawn, grid = from_plots_tab("--prefix", "ps_output", "--grid", "--thresholds", "5", "0.3", "0.4")
got = table(TMP / "tab/nexus" / sim.sim.name / f"snap{SNAP:03d}" / "nexus.h5")["threshold"]
check("  and with one, at thresholds of its own", rc == 0 and grid and np.allclose(got[1:], [0.4, 0.3, 5]), said + str(got))

sys.exit(summary())
