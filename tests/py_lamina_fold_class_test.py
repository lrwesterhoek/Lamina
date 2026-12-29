"""lamina fold-class (src/analysis/tools/tool_foldclass.cc, nearest_grid.cc): void, wall, filament or halo from the axes along which a
particle has crossed another one (ORIGAMI), on displaced lattices, against NumPy, which compares every pair on a line.
  * waves along one, two and three axes: the pairs' classes, and for one wave the folded range known beforehand.
  * the grid: every cell the class of the particle nearest to its sampled point; the shares of mass and volume.
  * a glass: each site of the lattice moves as the particle that started nearest to it.
  * the same with 1 and 4 threads, other first IDs, another order in the file, another length unit in the start's file.
  * with voids: the classes in and around them add up to one.
  * refusals; plot_fold_class.py draws the table.
Usage:  python3 tests/py_lamina_fold_class_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy, scipy)"""
import json
import os
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok as check, setup, summary

TMP = Path(setup("lamina_fold_"))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
    from scipy.spatial import cKDTree
except ImportError as e:
    print(f"SKIP: needs h5py, numpy and scipy ({e})")
    sys.exit(0)

N, BOX, G = 24, 48.0, 48
LINES = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (0, 1, -1), (1, 0, 1), (1, 0, -1), (1, 1, 0), (1, -1, 0))
SETS = ((0, 1, 2), (0, 3, 4), (1, 5, 6), (2, 7, 8))
SITES = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), -1).astype(float)


def reference(move):
    """The class of every site of the lattice (n, n, n, 3 displacements in spacings): each pair up to n / 4 apart on a line."""
    crossed = []
    for d in LINES:
        along = move @ np.array(d, float)
        c = np.zeros((N,) * 3, bool)
        for step in range(1, N // 4 + 1):
            for sign in (1, -1):
                other = np.roll(along, tuple(-sign * step * x for x in d), (0, 1, 2))     # (the site sign * step further on)
                c |= sign * (other - along) + step * np.dot(d, d) <= 0
        crossed.append(c)
    return np.max([sum(crossed[i].astype(int) for i in s) for s in SETS], axis=0)


def write(path, x, ids=None, box=BOX, order=None):
    o = np.arange(len(x)) if order is None else order
    with h5py.File(path, "w") as f:
        f.create_group("Header").attrs["BoxSize"] = box
        f["PartType1/Coordinates"] = np.mod(x[o], box)
        f["PartType1/ParticleIDs"] = (np.arange(1, len(x) + 1) if ids is None else ids)[o].astype(np.uint64)
    return path


def output(name, density=None, corner=0.0):
    """The files of an output: its density and the settings that Lamina reads beside it."""
    root = TMP / name
    rng = np.random.default_rng(4)
    (np.exp(rng.normal(size=(G,) * 3)) if density is None else density).astype(np.float32).tofile(f"{root}.a_den")
    root.with_name(name + ".gui.json").write_text(json.dumps(dict(input_file=str(TMP / "none.hdf5"), dim=3, periodic=True, estimator="ps", mpc_unit=1.0,
                                                                  redshift=0.0, box_mpc=[corner, corner + BOX] * 3)))
    return root


def run(root, snap, ics, *more, threads=None):
    env = dict(os.environ, **({"OMP_NUM_THREADS": str(threads)} if threads else {}))
    p = subprocess.run([str(LAMINA), "fold-class", str(root), "--snapshot", str(snap), "--ics", str(ics), *map(str, more)], capture_output=True, text=True,
                       env=env)
    return p.returncode, p.stdout + p.stderr


def measured(root, *files, **kw):
    """(each particle's class, the grid, the table) of a run."""
    part, table = TMP / "p.h5", TMP / "t.h5"
    for f in (part, table):
        f.unlink(missing_ok=True)
    rc, log = run(root, *files, "--particles", part, "-o", table, *kw.pop("more", ()), **kw)
    if rc:
        print(log)
        return None, None, None
    with h5py.File(part) as f, h5py.File(table) as t:
        return f["fold_class"][:].astype(int), np.fromfile(f"{root}.a_foldClass", np.float32).reshape((G,) * 3), \
            {**{k: d[()] for k, d in t.items()}, **{"@" + k: v for k, v in t.attrs.items()}}


def wave(q, axis, depth, phase=0.3):
    """A displacement along one axis, in spacings, whose steepest slope is -depth."""
    k = 2 * np.pi / N
    return -depth / k * np.sin(k * (q[..., axis] - phase))


# ---- waves on a lattice (slopes above -2: a wave that has overshot more than that also crosses along two diagonals) ----
start = write(TMP / "ics.hdf5", SITES.reshape(-1, 3) * BOX / N)
root = output("waves")
most = []
for axes, depth in (((0,), 1.7), ((1, 2), 1.9), ((0, 1, 2), 1.95)):
    move = np.zeros((N,) * 3 + (3,))
    for i, a in enumerate(axes):
        move[..., a] = wave(SITES, a, depth - 0.1 * i, 0.3 + i)
    # and a little noise, so that no two are at one place
    move += np.random.default_rng(7).normal(size=move.shape) * 1e-3
    x = (SITES + move).reshape(-1, 3) * BOX / N
    snap = write(TMP / f"waves{len(axes)}.hdf5", x)
    want = reference(move)
    got, grid, t = measured(root, snap, start)
    check(f"waves along {len(axes)} axes: every particle's class as pair by pair", got is not None and np.array_equal(got, want.ravel()),
          "" if got is None else f"{(got != want.ravel()).sum()} of {got.size} differ, classes {np.bincount(got, minlength=4)} for {np.bincount(want.ravel(), minlength=4)}")
    most.append(want.max())
    if len(axes) == 1:
        # one wave: a particle has crossed another where the line's order is broken, seen on a line a hundred times finer
        q = np.arange(0, N, 0.01)
        at = q + wave(q[:, None], 0, depth)
        fine = np.concatenate([at - N, at, at + N])
        broken = np.zeros(fine.size, bool)
        for k in range(1, 100 * N // 4 + 1):                    # (as far along the line as the tool looks)
            past = fine[k:] <= fine[:-k]
            broken[:-k] |= past
            broken[k:] |= past
        inside = broken[len(q):2 * len(q)][::100]
        clear = np.array([len(set(broken[len(q) + 100 * i - 100:len(q) + 100 * i + 101])) == 1 for i in range(N)])
        check("one wave: a wall just where the sheet has folded", np.array_equal(want[:, 3, 5][clear] == 1, inside[clear]) and want.max() == 1 and 0 < inside.sum() < N,
              f"{want[:, 3, 5]} for {inside.astype(int)}")
check("one, two and three axes give walls, filaments and haloes", most == [1, 2, 3], str(most))

# ---- the grid and the shares ----
cells = np.arange(G ** 3, dtype=np.uint64)
state, point = cells.copy(), []
with np.errstate(over="ignore"):
    for d, at in enumerate((cells // G ** 2, cells // G % G, cells % G)):
        state += np.uint64(0x9E3779B97F4A7C15)
        z = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        point.append((at + ((z ^ (z >> np.uint64(31))) >> np.uint64(11)) * 2.0 ** -53) / G)
near = cKDTree(np.mod(x / BOX, 1.0) % 1.0, boxsize=1.0).query(np.stack(point, -1) % 1.0)[1]
check("each cell has the class of the particle nearest to its point", (got[near] == grid.ravel()).mean() > 0.9995, str((got[near] != grid.ravel()).sum()))
mass, volume = np.bincount(got, minlength=4) / got.size, np.bincount(grid.ravel().astype(int), minlength=4) / grid.size
check("the shares of the mass and the volume, and their densities", np.allclose(t["mass_fraction"], mass) and np.allclose(t["volume_fraction"], volume)
      and np.allclose(t["density"], mass / volume) and t["@from_lattice"] and np.array_equal(t["class_slice"], grid[:, :, G // 2]))

# ---- what must not matter ----
rng = np.random.default_rng(2)
other = write(TMP / "other.hdf5", x, ids=np.arange(N ** 3) + 5_000_000_000, order=rng.permutation(N ** 3))
kpc = write(TMP / "kpc.hdf5", SITES.reshape(-1, 3) * 1000 / N * BOX, ids=np.arange(N ** 3) + 5_000_000_000, box=1000 * BOX, order=rng.permutation(N ** 3))
again = measured(root, other, kpc, threads=1)
check("another order, first ID, length unit of the start and 1 thread: the same", again[0] is not None and np.array_equal(again[0], got) and np.array_equal(again[1], grid))
again = measured(root, snap, start, threads=4)
check("4 threads: the same", again[0] is not None and np.array_equal(again[0], got) and np.array_equal(again[1], grid))
moved = measured(output("moved", corner=7 * BOX / G), snap, start)
near = cKDTree(np.mod(x / BOX - 7 / G, 1.0) % 1.0, boxsize=1.0).query(np.stack(point, -1) % 1.0)[1]
check("grids that do not start at 0: each cell has the class of the matter in it", np.array_equal(moved[0], got) and (got[near] == moved[1].ravel()).mean() > 0.9995,
      str((got[near] != moved[1].ravel()).sum()))

# ---- a glass ----
glass = SITES.reshape(-1, 3) + 0.5 + rng.normal(size=(N ** 3, 3)) * 0.45
shift = np.stack([wave(glass, a, 2.4 - 0.1 * a, 0.3 + a) for a in range(3)], -1)
g0, g1 = write(TMP / "glass0.hdf5", glass * BOX / N), write(TMP / "glass1.hdf5", (glass + shift) * BOX / N)
got, grid, t = measured(root, g1, g0)
phase = 0.5                                            # (no lattice to be seen in it: the sites halfway)
tree = cKDTree(np.mod(glass, N) % N, boxsize=N)
site = np.mod(np.rint(glass - phase), N).astype(int)
near = tree.query(np.mod(SITES + phase, N).reshape(-1, 3) % N)[1]
want = reference(shift[near].reshape((N,) * 3 + (3,)))[tuple(site.T)]
check("a glass: the classes of the lattice that moves as the nearest particles do", got is not None and (got == want).mean() > 0.999 and not t["@from_lattice"]
      and set(got) == {0, 1, 2, 3}, "" if got is None else f"{(got != want).sum()} of {got.size} differ")

# ---- voids ----
c = (np.stack(np.meshgrid(*[np.arange(G)] * 3, indexing="ij"), -1) + 0.5) * BOX / G
r = np.min([np.linalg.norm((c - m + BOX / 2) % BOX - BOX / 2, axis=-1) for m in ((12, 12, 12), (36, 36, 34), (12, 36, 24), (36, 12, 40))], axis=0)
hollow = output("hollow", np.where(r < 5, 0.1 + 0.02 * r, 1.07))
_, grid, t = measured(hollow, snap, start, more=("--voids", "--box-mpc", BOX, "--n-boot", 50))
if check("voids: a run with a catalogue", t is not None and len(t["void_index"]) >= 1, "" if t is None else str(len(t["void_index"]))) is not False and t is not None:
    inside, mean = t["void_inside"], t["profile_mean"]
    ok = np.isfinite(mean).all(0)
    check("voids: the four classes add up to one, inside them and in every shell", inside.shape[1:] == (4, 4) and np.allclose(inside.sum(2), 1, atol=1e-5)
          and ok.any() and np.allclose(mean[:, ok].sum(0), 1, atol=1e-4), str(inside.sum(2)[:2]))
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_fold_class.py"), "--table", str(TMP / "t.h5"), "--out", str(TMP / "figs")],
                       capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    drawn = sorted(f.stem for f in (TMP / "figs").glob("*.png"))
    check("plot_fold_class.py draws the table", p.returncode == 0 and drawn == ["fold_classes", "in_voids", "shares"], p.stderr[-600:] + str(drawn))

# ---- refusals ----
half = write(TMP / "half.hdf5", x[: N ** 3 // 2])
for label, files, word in (("no cube of particles", (half, half), "n x n x n"),
                           ("another number of particles", (snap, half), "different particles"),
                           ("an ID that is there twice", (write(TMP / "twice.hdf5", x, ids=np.arange(N ** 3) - (np.arange(N ** 3) == 7)), start), "twice"),
                           ("IDs with gaps", (write(TMP / "gaps.hdf5", x, ids=2 * np.arange(N ** 3)), start), "consecutive"),
                           ("no start", (snap, TMP / "nothing.hdf5"), "")):
    before = Path(f"{root}.a_foldClass").read_bytes()
    rc, log = run(root, *files)
    check(f"refused: {label}", rc == 1 and word in log and Path(f"{root}.a_foldClass").read_bytes() == before, log[-300:])
side = Path(f"{root}.gui.json")
side.write_text(json.dumps(dict(json.loads(side.read_text()), periodic=False)))
rc, log = run(root, snap, start)
check("refused: grids of a region, or without periodic edges", rc == 1 and "whole periodic box" in log, log[-300:])

sys.exit(summary())
