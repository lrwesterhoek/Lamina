#!/usr/bin/env python3
"""PS-DTFE '--point-values' (src/CGAL_triangulation/point_raster.h): the fields at the cell centres, found by every tetrahedron on its own.
  P1  the Delaunay tetrahedra against '--sample-points' at the centres: the same streams everywhere, density, velocity and gradient to
      rounding; a cube and a grid of three different sides, the vertices' masses or not
  P2  a lattice at rest whose particles are cell centres (every face passes through some): one stream everywhere, density 1
  P3  the same bytes with other threads, with grids in memory, and in a window, also one across the box's edges; few planes at a time
  P4  the lattice elements (straight, tri-quadratic, tri-cubic) against a search of all their tetrahedra in numpy; threads, window, passes
  P5  the divergence, shear and vorticity are the gradient's; the fold flag marks centres with sheets of both orientations
  P6  the files are those of '--list-outputs', also with the grids in memory and without the density; refusals
  P7  tetrahedra whose corners lie in a plane (two particles at one place): no centre in them, an odd number of streams everywhere
  P8  the memory report counts the grids that stay in memory
  P9  some layers of the sheet pressed into a plane of centres, tetrahedra a millionth of a cell thick: no velocity beyond the particles'
Usage: tests/ps_point_values_test.py [--no-build] [--binary PS-DTFE]"""

import argparse
import os
import shutil
import subprocess
import sys

import h5py
import numpy as np

from ps_test_helpers import DOUBLE, binary, make_cmd, require, run

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "ps_point_values_test")
BOX = 100.
SUFFIX = {"density": ("den", 1), "velocity": ("vel", 3), "gradient": ("velGrad", 9), "divergence": ("velDiv", 1), "shear": ("velShear", 5),
          "vorticity": ("velVort", 3)}
KUHN = [(0, a, a | b, 7) for a in (1, 2, 4) for b in (1, 2, 4) if a != b]
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def lagrange(length, u):
    """The weights of the nodes 0..length at the points u."""
    return np.array([np.prod([(u - k) / (j - k) for k in range(length + 1) if k != j], axis=0) for j in range(length + 1)])


def elements(n, length):
    """(first node, length) of the elements along an axis, as ps_lattice_run.cc cuts them."""
    out, i = [], 0
    while i < n:
        left = n - i
        size = 1 if length == 1 else (2 if left in (2, 4) else 3) if length == 3 else (3 if left == 3 else 2)
        out.append((i, size))
        i += size
    return out


def refine(node, length, m):
    """node[n, n, n, q] (periodic) on the sub-lattice of m points a spacing, axis by axis through the elements' Lagrange weights."""
    n = node.shape[0]
    for axis in range(3):
        node = np.moveaxis(node, axis, 0)
        fine = np.empty((n * m, *node.shape[1:]))
        for first, size in elements(n, length):
            w = lagrange(size, np.arange(size * m) / m)
            fine[first * m:(first + size) * m] = np.tensordot(w.T, node[np.arange(first, first + size + 1) % n], 1)
        node = np.moveaxis(fine, 0, axis)
    return node


def search(q0, x, v, length, m, grid):
    """The fields at the centres from all tetrahedra of the refined lattice: streams, density, mean velocity, mean gradient, orientations."""
    n = x.shape[0]
    fine = refine(np.concatenate([x - q0, v], axis=3), length, m)
    N, h = n * m, BOX / (n * m)
    q = np.stack(np.meshgrid(*[np.arange(N) * h] * 3, indexing="ij"), -1) + q0[0, 0, 0]
    at = lambda f, i: f[np.ix_(*[(np.arange(N) + (i >> d & 1)) % N for d in range(3)])]
    pos = [at(fine[..., :3], i) + q + h * np.array([i & 1, i >> 1 & 1, i >> 2]) for i in range(8)]
    vel = [at(fine[..., 3:], i) for i in range(8)]
    around = np.zeros((N, N, N))
    dets = []
    for t in KUHN:
        e = np.stack([pos[t[k]] - pos[t[0]] for k in (1, 2, 3)], -2)
        dets.append(np.linalg.det(e))
        for c in t:
            around += np.roll(np.abs(dets[-1]), [c & 1, c >> 1 & 1, c >> 2], (0, 1, 2))
    rho = 24 * h ** 3 / around
    dx = BOX / np.array(grid)
    streams, den = np.zeros(grid), np.zeros(grid)
    speed, slope, sides = np.zeros((*grid, 3)), np.zeros((*grid, 9)), np.zeros(grid, int)
    for t, det in zip(KUHN, dets):
        sign = np.sign(np.linalg.det(np.array([[(t[k] >> d & 1) for d in range(3)] for k in (1, 2, 3)], float)))
        p = np.stack([pos[c] for c in t], -2).reshape(-1, 4, 3)
        r = np.stack([at(rho, c) for c in t], -1).reshape(-1, 4)
        u = np.stack([vel[c] for c in t], -2).reshape(-1, 4, 3)
        fold = np.where((det * sign).ravel() > 0, 1, 2)
        lo, hi = np.ceil(p.min(1) / dx - 0.5).astype(int), np.floor(p.max(1) / dx - 0.5).astype(int)
        for i in np.nonzero((lo <= hi).all(1))[0]:
            cells = np.stack(np.meshgrid(*[np.arange(lo[i, d], hi[i, d] + 1) for d in range(3)], indexing="ij"), -1).reshape(-1, 3)
            inverse = np.linalg.inv(p[i, 1:] - p[i, 0])
            w = ((cells + 0.5) * dx - p[i, 0]) @ inverse
            w = np.concatenate([1 - w.sum(1, keepdims=True), w], 1)
            inside = (w >= 0).all(1)
            if not inside.any():
                continue
            c = tuple((cells[inside] % grid).T)
            np.add.at(streams, c, 1)
            np.add.at(den, c, w[inside] @ r[i])
            np.add.at(speed, c, w[inside] @ u[i])
            np.add.at(slope, c, (inverse @ (u[i, 1:] - u[i, 0])).T.ravel())
            np.bitwise_or.at(sides, c, fold[i])
    return streams, den, speed / streams[..., None], slope / streams[..., None], sides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--binary", default=None)
    args = ap.parse_args()
    if DOUBLE:
        print("SKIP: --point-values is of the single-precision build")
        return
    ps = args.binary or binary("PS-DTFE")
    if not args.no_build and not args.binary:
        subprocess.run(make_cmd(), check=True, stdout=subprocess.DEVNULL)
    require(ps)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n PS-DTFE --point-values (the fields at the cell centres)\n" + "=" * 60)

    def snapshot(name, *options):
        path = os.path.join(TMP, name + ".hdf5")
        run([sys.executable, os.path.join(HERE, "generate_ps_test_data.py"), "--out", path, "--box", str(BOX), *map(str, options)], echo=None, quiet=True)
        return path

    def program(snap, tag, *options, **env):
        root = os.path.join(TMP, tag)
        p = subprocess.run([ps, snap, root, "--input-format", "105", "--mpc-unit", "1", "--periodic", *map(str, options)],
                           capture_output=True, text=True, env={**os.environ, **env})
        with open(root + ".log", "w") as f:
            f.write(p.stdout + p.stderr)
        return p

    def values(snap, tag, grid, *options, fields=("density", "velocity", "gradient"), shape=None, **env):
        """The run's fields as arrays (float32) of the grid's shape, 'streams' among them; None when it fails."""
        p = program(snap, tag, "--point-values", "--grid", *grid, "--field", *fields, *options, **env)
        if p.returncode:
            print("\n".join("      | " + line for line in (p.stdout + p.stderr).splitlines()[-12:]))
            return None
        shape = tuple(shape or grid)
        out = {f: np.fromfile(os.path.join(TMP, f"{tag}.{SUFFIX[f][0]}"), np.float32).reshape(*shape, *([SUFFIX[f][1]] if SUFFIX[f][1] > 1 else [])) for f in fields}
        out["streams"] = np.fromfile(os.path.join(TMP, tag + ".streams"), np.float32).reshape(shape)
        return out

    def same(label, a, b):
        check(label, a is not None and b is not None and a.keys() == b.keys() and all(a[k].tobytes() == b[k].tobytes() for k in a))

    def alike(label, a, b, density, velocity, gradient):
        """The streams equal, the rest to these limits: relative, over the rms, and over the largest component of the centre (or the rms)."""
        if a is None:
            return check(label, False, "no grids")
        wrong = int((a["streams"] != b["streams"]).sum())
        off = [np.abs(a["density"] / b["density"] - 1).max(), np.abs(a["velocity"] - b["velocity"]).max() / np.sqrt((b["velocity"] ** 2).mean())]
        g = np.abs(b["gradient"]).max(-1, keepdims=True)
        off.append((np.abs(a["gradient"] - b["gradient"]) / np.maximum(g, np.sqrt((b["gradient"] ** 2).mean()))).max())
        check(label, wrong == 0 and off[0] < density and off[1] < velocity and off[2] < gradient,
              f"{wrong} centres with other streams (1 to {b['streams'].max():.0f}), density to {off[0]:.1e}, velocity {off[1]:.1e}, gradient {off[2]:.1e}")

    waves = snapshot("waves", "--n", 24, "--crossed-waves", "--jitter-frac", 0.05)
    whole = {}
    for tag, grid, more in (("cube", (32, 32, 32), ()), ("slab", (45, 30, 17), ()), ("mass", (30, 30, 30), ("--ps-vertex-mass",)), ("even", (30, 30, 30), ("--ps-no-vertex-mass",))):
        if tag == "even" and "--ps-no-vertex-mass" not in subprocess.run([ps, "--full-help"], capture_output=True, text=True).stdout:
            continue
        points = np.stack(np.meshgrid(*[(np.arange(g) + 0.5) * BOX / g for g in grid], indexing="ij"), -1).reshape(-1, 3)
        points.tofile(os.path.join(TMP, "centres.f64"))
        p = program(waves, "p1_points", "--grid", 8, "--field", "density", "velocity", "gradient", "--sample-points", os.path.join(TMP, "centres.f64"), "--pts-vel-grad", *more)
        check(f"P1 (the search at {len(points)} points)", p.returncode == 0, "" if p.returncode == 0 else p.stdout[-400:] + p.stderr[-400:])
        read = lambda name, kind, *c: np.fromfile(os.path.join(TMP, "p1_points." + name), kind).reshape(*grid, *c)
        search_ = dict(streams=read("pts_streams", np.int32), density=read("pts_den", float), velocity=read("pts_vel", float, 3), gradient=read("pts_velGrad", float, 3, 3).swapaxes(-1, -2).reshape(*grid, 9))   # (the points' files: by the axis first)
        whole[tag] = values(waves, "p1_" + tag, grid, *more)
        alike(f"P1 {grid[0]} x {grid[1]} x {grid[2]} centres{' with ' + more[0] if more else ''}", whole[tag], search_, 1e-6, 1e-6, 1e-5)

    lattice = snapshot("lattice", "--n", 16, "--amplitude-factor", 0, "--jitter-frac", 0)
    for grid in (16, 48, 32, 20):
        for elements_ in ("delaunay", "lattice-linear", "quadratic"):
            f = values(lattice, "p2", (grid,) * 3, "--ps-elements", elements_, fields=("density",))
            check(f"P2 a lattice at rest, {grid}^3 centres, {elements_}", f is not None and (f["streams"] == 1).all() and np.abs(f["density"] - 1).max() < 1e-5,
                  "" if f is None else f"streams {f['streams'].min():.0f} to {f['streams'].max():.0f}, density 1 to {np.abs(f['density'] - 1).max():.1e}")

    grid = (45, 30, 17)
    for threads in ("1", "3"):
        same(f"P3 the same bytes with {threads} thread(s)", values(waves, "p3", grid, OMP_NUM_THREADS=threads, LAMINA_THREADS=threads), whole["slab"])
    same("P3 ... with the grids in memory", values(waves, "p3", grid, LAMINA_SWEEP_WRITE="0"), whole["slab"])
    same("P3 ... with 16 planes at a time", values(waves, "p3", grid, LAMINA_STACK_PLANES="16"), whole["slab"])
    windows = {"inside": ((20, 60, 30, 70, 0, 100), (np.arange(9, 27), np.arange(9, 21), np.arange(17))),
               "across the box's edges": ((-20, 20, 80, 120, 0, 100), (np.arange(-9, 9) % 45, np.arange(24, 36) % 30, np.arange(17)))}
    for name, (window, cells) in windows.items():
        same(f"P3 a window {name}", values(waves, "p3", grid, "--grid-window", *window, shape=[len(c) for c in cells]), {k: f[np.ix_(*cells)] for k, f in whole["slab"].items()})

    # P4 the elements on a lattice: 12 a side (cubic: 3 + 3 + ..), 11 (one of 3 among the quadratic), folded, moving with its displacement and a shear
    with_elements = {}
    for n, kind, length, m, grid in ((12, "lattice-linear", 1, 1, (20, 15, 18)), (11, "quadratic", 2, 2, (21, 16, 13)), (10, "cubic", 3, 2, (14, 18, 20)), (11, "quadratic", 2, 5, (12, 10, 9))):
        path = os.path.join(TMP, f"folded{n}.hdf5")
        rng = np.random.default_rng(n)
        q = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1) + 0.25) * BOX / n
        k = 2 * np.pi / BOX
        x = q + 1.5 / k * np.sin(k * q[..., [1, 2, 0]] + 1) * np.cos(k * q) + rng.normal(0, 0.04 * BOX / n, q.shape)
        v = 100 * np.sin(k * q) + 30 * np.cos(2 * k * q[..., [2, 0, 1]])
        x, v = (x % BOX).astype("f8"), v.astype("f4")
        with h5py.File(path, "w") as f:
            head, count = f.create_group("Header").attrs, np.array([0, n ** 3, 0, 0, 0, 0])
            for key, value in dict(NumPart_ThisFile=count, NumPart_Total=count, NumPart_Total_HighWord=0 * count, MassTable=[0, 1., 0, 0, 0, 0], Time=1., Redshift=0.,
                                   BoxSize=BOX, NumFilesPerSnapshot=1, Omega0=0.3, OmegaLambda=0.7, HubbleParam=0.7).items():
                head[key] = value
            g = f.create_group("PartType1")
            g["Coordinates"], g["InitialCoordinates"], g["Velocities"] = x.reshape(-1, 3), q.reshape(-1, 3), v.reshape(-1, 3)
            g["ParticleIDs"], g["Masses"] = np.arange(1, n ** 3 + 1), np.ones(n ** 3, "f4")
        d = x - q
        streams, den, speed, slope, sides = search(q, q + d - BOX * np.round(d / BOX), v.astype(float), length, m, grid)
        options = ("--ps-elements", kind, "--ps-subdivide", m)
        tag = f"p4_{kind}{m}"
        f = values(path, tag, grid, *options, "--ps-caustics")
        alike(f"P4 {kind}, {m} cut(s), {n}^3 particles", f, dict(streams=streams, density=den, velocity=speed, gradient=slope), 1e-6, 1e-6, 1e-5)
        flag = np.fromfile(os.path.join(TMP, tag + ".caustic"), np.float32).reshape(grid) if f else None
        check("P5 ... and its fold flag", f is not None and ((flag == 1) == (sides == 3)).all() and (sides == 3).any(), f"{(sides == 3).sum()} centres")
        with_elements[tag] = f
        if kind != "quadratic":
            continue
        same("P4 ... the same bytes with 1 thread", values(path, "p4", grid, *options, OMP_NUM_THREADS="1"), f)
        same("P4 ... in passes over a few layers", values(path, "p4", grid, *options, LAMINA_LATTICE_SLAB_GB="1e-4"), f)
        cells = (np.arange(-3, 4) % grid[0], np.arange(2, 7), np.arange(grid[2]))
        dx = [BOX / g for g in grid]
        same("P4 ... in a window across the edge", values(path, "p4", grid, *options, "--grid-window", -3 * dx[0], 4 * dx[0], 2 * dx[1], 7 * dx[1], 0, BOX, shape=[len(c) for c in cells]),
             {k_: g[np.ix_(*cells)] for k_, g in f.items()} if f else None)

    every = ("density", "velocity", "gradient", "divergence", "shear", "vorticity")
    for name, options in (("Delaunay", ()), ("lattice elements", ("--ps-elements", "quadratic"))):
        f = values(snapshot("waves0", "--n", 16, "--crossed-waves", "--jitter-frac", 0), "p5", (20, 20, 20), *options, fields=every)
        if f is None:
            check(f"P5 {name}: all fields", False)
            continue
        g = f["gradient"].astype(float).reshape(-1, 3, 3)
        size = np.sqrt((g ** 2).mean())
        trace = np.trace(g, axis1=1, axis2=2)
        s = (g + g.transpose(0, 2, 1)) / 2 - trace[:, None, None] / 3 * np.eye(3)
        shear = np.stack([s[:, 0, 0], s[:, 0, 1], s[:, 0, 2], s[:, 1, 1], s[:, 1, 2]], 1)
        w = np.stack([g[:, 2, 1] - g[:, 1, 2], g[:, 0, 2] - g[:, 2, 0], g[:, 1, 0] - g[:, 0, 1]], 1)
        curl = f["vorticity"].reshape(-1, 3)
        off = [np.abs(f["divergence"].ravel() - trace).max(), np.abs(f["shear"].reshape(-1, 5) - shear).max(),
               min(np.abs(curl - c * w).max() for c in (1, 0.5, -1, -0.5))]
        check(f"P5 {name}: divergence, shear and vorticity are the gradient's", max(off) < 1e-4 * size, " ".join(f"{o / size:.1e}" for o in off))
        for file in os.listdir(TMP):
            if file.startswith("p6."):
                os.unlink(os.path.join(TMP, file))
        common = ("--point-values", "--grid", 12, "--field", "density", "divergence", "--ps-caustics", *options)
        plan = program(waves, "p6", *common, "--list-outputs").stdout
        listed = {"p6" + line.split()[2] for line in plan.splitlines() if line.startswith("OUTPUT-PLAN ")}
        run_ = program(snapshot("waves0", "--n", 16, "--crossed-waves", "--jitter-frac", 0), "p6", *common)
        made = {file for file in os.listdir(TMP) if file.startswith("p6.") and file != "p6.log"}
        check(f"P6 {name}: the files are the listed ones", run_.returncode == 0 and made == listed, f"{sorted(made)} {sorted(listed ^ made)}")

        for label, fields, env in (("in memory", ("density", "divergence", "--ps-caustics"), {"LAMINA_SWEEP_WRITE": "0"}), ("without the density", ("velocity",), {}),
                                   ("without the density, in memory", ("velocity",), {"LAMINA_SWEEP_WRITE": "0"})):
            if name != "Delaunay" and "density" not in fields:
                continue                                      # (the lattice elements write their streams with the density alone)
            for file in os.listdir(TMP):
                if file.startswith("p6."):
                    os.unlink(os.path.join(TMP, file))
            common = ("--point-values", "--grid", 12, "--field", *fields, *options)
            listed = {"p6" + line.split()[2] for line in program(waves, "p6", *common, "--list-outputs", **env).stdout.splitlines() if line.startswith("OUTPUT-PLAN ")}
            run_ = program(os.path.join(TMP, "waves0.hdf5"), "p6", *common, **env)
            made = {file for file in os.listdir(TMP) if file.startswith("p6.") and file != "p6.log"}
            check(f"P6 {name}, {label}: the files are the listed ones", run_.returncode == 0 and made == listed and "p6.streams" in made, f"{sorted(made)} {sorted(listed ^ made)}")

    # P7 a lattice at rest with one particle on its neighbour's place, and all but there
    n = 8
    q = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1) + 0.25) * BOX / n
    for step in ((1, 1, 0), (1, 0, 0)):
        for kind, m in (("lattice-linear", 1), ("quadratic", 1), ("lattice-linear", 2)):
            got = []
            for off in (0., 1e-5):
                x = q.copy()
                x[3, 3, 3] += (np.array(step) + off * np.array([0.3, -0.7, 0.45])) * BOX / n
                path = os.path.join(TMP, "folded8.hdf5")
                shutil.copy(os.path.join(TMP, "folded10.hdf5"), path)
                with h5py.File(path, "a") as f:
                    for key, value in dict(Coordinates=x, InitialCoordinates=q, Velocities=np.zeros_like(q, "f4")).items():
                        del f["PartType1/" + key]
                        f["PartType1/" + key] = value.reshape(-1, 3)
                    for key, value in dict(ParticleIDs=np.arange(1, n ** 3 + 1), Masses=np.ones(n ** 3, "f4")).items():
                        del f["PartType1/" + key]
                        f["PartType1/" + key] = value
                    for key in ("NumPart_ThisFile", "NumPart_Total"):
                        f["Header"].attrs[key] = np.array([0, n ** 3, 0, 0, 0, 0])
                got.append(values(path, "p7", (52, 52, 52), "--ps-elements", kind, "--ps-subdivide", m, fields=("density",)))
            ok = got[0] is not None and got[1] is not None
            wrong = [int((got[0]["streams"] % 2 == 0).sum()), int((got[0]["streams"] != got[1]["streams"]).sum())] if ok else []
            check(f"P7 two particles at one place, {step}, {kind}, {m} cut(s)", wrong == [0, 0],
                  f"{wrong} centres with an even number of streams, with another than all but at one place; at most {got[0]['streams'].max():.0f}" if ok else "")

    n, grid = 24, 48
    rng = np.random.default_rng(9)
    q = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1) + 0.5 + rng.uniform(-0.05, 0.05, (n, n, n, 3))) * BOX / n
    x, v = q.copy(), rng.uniform(-300, 300, (n, n, n, 3)).astype("f4")
    x[10:14, ..., 0] = (24.5 + 3e-6 * rng.uniform(-1, 1, (4, n, n))) * BOX / grid
    path = os.path.join(TMP, "pressed.hdf5")
    shutil.copy(waves, path)
    with h5py.File(path, "a") as f:
        for key, value in dict(Coordinates=x, InitialCoordinates=q, Velocities=v).items():
            del f["PartType1/" + key]
            f["PartType1/" + key] = value.reshape(-1, 3)
        f["PartType1/ParticleIDs"][...] = np.arange(1, n ** 3 + 1)
    got = values(path, "p9", (grid,) * 3, fields=("density", "velocity"))
    streams, there = (got[k][24] for k in ("streams", "velocity")) if got else (np.zeros((grid, grid)), np.zeros((grid, grid, 3)))
    past = np.abs(there).max()
    check("P9 no velocity at a centre lies beyond the particles'", streams.max() > 3 and past <= np.abs(v).max(), f"{past:.0f} km/s of {np.abs(v).max():.0f}, up to {streams.max():.0f} streams")

    gb = {}
    for write in ("1", "0"):
        said = program(waves, "p8", "--point-values", "--grid", 512, "--field", "density", "velocity", "--auto-tune-report", LAMINA_SWEEP_WRITE=write, LAMINA_RAM_GB="64").stdout
        gb[write] = float(said.split("predicted_gb=")[1].split()[0]) if "predicted_gb=" in said else 0.
    check("P8 the report counts the grids that stay in memory", gb["0"] - gb["1"] > 0.8 * 512 ** 3 * 20 / 2 ** 30, f"{gb['1']} GB, and {gb['0']} with 512^3 cells of 20 bytes in memory")
    said = program(waves, "p8", "--point-values", "--grid", 512, "--field", "divergence", "shear", "vorticity", "--auto-tune-report", LAMINA_SWEEP_WRITE="0",
                   LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="1").stdout
    need, least = float(said.split("predicted_gb=")[1].split()[0]) if "predicted_gb=" in said else 0., 512 ** 3 * (44 + 36) / 2 ** 30
    check("P8 ... and divergence, shear and vorticity beside the gradient that they are made from", 0.999 * least <= need < 1.3 * least, f"{need} GB, {least:.2f} of it grids")

    for options in (("--field", "density_a"), ("--field", "density", "--exact"), ("--field", "density", "--partition", 2, 2, 2), ("--field", "density", "dispersion"),
                    ("--field", "density", "--ps-map"), ("--field", "density", "--ps-elements", "quadratic", "--ps-fold-levels", 2)):
        p = program(waves, "p6", "--point-values", "--grid", 8, *options)
        check(f"P6 refused: {' '.join(map(str, options))}", p.returncode != 0 and "ERROR" in p.stdout + p.stderr)

    print("RESULT: " + ("FAIL" if failed else "OK"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
