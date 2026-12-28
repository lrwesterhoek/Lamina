#!/usr/bin/env python3
"""PS-DTFE's Exact runs on their own tessellation, each face between two tetrahedra cut once (src/CGAL_triangulation:
flat_delaunay.h, mesh_deposit.h), against CGAL's tessellation cut tetrahedron by tetrahedron
(LAMINA_FLAT_PARTITION=0 LAMINA_MESH_DEPOSIT=0): two ways that share no geometry.

  F1  folded sheets, a jittered lattice moved by crossed waves: every field, the streams' own gradients and the mean flow's, the
      stream counts and the caustic classes; the same in one sweep of the box (elsewhere here LAMINA_PS_SWEEP=0: ps_grid_sweep_test.py has the sweep's own tests)
  F2  the same split in 2 x 2 x 2 partitions, and with 1 and 3 threads: the bytes do not depend on the threads
  F3  dense clumps far smaller than a cell
  F4  a perfect lattice, unmoved and moved by whole cells: tetrahedra whose faces lie on the grid's planes
  F5  particles at one place: no mass lost
  F6  a particle whose velocity is not a number: its shares are left out, with the old deposit's warning, and nothing else is touched
  F7  a nearly uniform stream: the streams' own gradient is made of differences a million times smaller than its terms
  F8  --particle-store: the bytes of the run that keeps its particles in memory
  F9  tetrahedra wider than half the box
  F10 the fields weighted by the density (momentum, dispersion, density gradient, density-weighted velocity and its derivatives):
      together, one by one, in partitions, with threads and with --particle-store
  F11 ... against a brute force that shares nothing with the program (tests/_ps_moments_ref.py), in a cold flow: 1000 km/s with a few
      km/s of dispersion, in the same columns as a halo core of 1e-4 cells with 1000 km/s of its own
  F12 ... in a uniform flow, with a velocity that is not a number, and with tetrahedra wider than half the box
  F13 ... without the dispersion, beside a hot core of 2e-6 cells
  F14 velocities of next to nothing: sums without a fixed-point unit go to the loop
  F15 cells that no tetrahedron reaches: no velocity there

Usage: tests/ps_flat_partition_test.py [--no-build]
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ps_moments_ref

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(os.environ.get("LAMINA_TEST_TMP", "/tmp/dtfe-tests")) / "ps_flat_partition"
os.environ["LAMINA_VERBOSE"] = "3"
os.environ["LAMINA_PS_SWEEP"] = "0"
os.environ["LAMINA_PARTICLE_STORE_KEEP_GB"] = "0"       # (on a disk with less than 20 GB free too)
BIN = ROOT / "PS-DTFE"
OLD = {"LAMINA_FLAT_PARTITION": "0", "LAMINA_MESH_DEPOSIT": "0"}
FIELDS = ["density_a", "velocity_a", "gradient_a", "divergence_a", "shear_a", "vorticity_a"]
SUFFIX = {"density_a": "a_den", "velocity_a": "a_vel", "gradient_a": "a_velGrad", "divergence_a": "a_velDiv", "shear_a": "a_velShear",
          "vorticity_a": "a_velVort", "streams": "a_streams", "the streams' own gradient": "a_velGradStreams", "divergence": "a_velDivStreams",
          "shear": "a_velShearStreams", "vorticity": "a_velVortStreams"}
WEIGHTED = ["momentum_a", "dispersion_a", "densityGradient_a", "velocityRho_a", "divergenceRho_a", "shearRho_a", "vorticityRho_a"]
WEIGHTED_SUFFIX = {"momentum_a": ["a_momentum"], "dispersion_a": ["a_velDisp", "a_velDispTensor"], "densityGradient_a": ["a_denGrad"],
                   "velocityRho_a": ["a_velRho"], "divergenceRho_a": ["a_velDivRho"], "shearRho_a": ["a_velShearRho"], "vorticityRho_a": ["a_velVortRho"]}
ALL_WEIGHTED = [s for f in WEIGHTED for s in WEIGHTED_SUFFIX[f]]
OWN = "flat tessellations:"
ENGINE = re.compile(r"engine +: (.*)")
SIDE = 100.0
failed = 0


def check(label, ok, note=""):
    global failed
    failed += not ok
    print(f"  {'PASS' if ok else 'FAIL'} {label}{' (' + note + ')' if note else ''}", flush=True)


def write(name, q, x, v):
    n = np.array([0, len(q), 0, 0, 0, 0])
    with h5py.File(TMP / name, "w") as f:
        h = f.create_group("Header").attrs
        for k, w in dict(NumPart_ThisFile=n, NumPart_Total=n, NumPart_Total_HighWord=0 * n, MassTable=1.0 * (n > 0), Time=1.0, Redshift=0.0,
                         BoxSize=SIDE, NumFilesPerSnapshot=1, Omega0=0.3, OmegaLambda=0.7, HubbleParam=0.7).items():
            h[k] = w
        g = f.create_group("PartType1")
        g["Coordinates"], g["InitialCoordinates"] = np.mod(x, SIDE), np.mod(q, SIDE)
        g["Velocities"], g["ParticleIDs"] = v.astype("f4"), np.arange(1, len(q) + 1)
    return name


def run(snap, out, grid, old=False, more=(), threads=None, flat=True, fields=FIELDS):
    """'flat': its own tessellation is expected (None: either)"""
    e = {k: v for k, v in os.environ.items() if k not in OLD}
    e.update(OLD if old else {}, **({"OMP_NUM_THREADS": str(threads)} if threads else {}))
    for f in TMP.glob(out + ".*"):
        f.unlink()
    r = subprocess.run([str(BIN), snap, out, "--grid", str(grid), "--padding", "50", "--periodic", "--mpc-unit", "1", "--input-format", "105", "--field", *fields,
                        "--exact", "--ps-vertex-mass", "--ps-caustics", *more], cwd=TMP, env=e, capture_output=True, text=True)
    log = r.stdout + r.stderr
    (TMP / (out + ".log")).write_text(log)
    if r.returncode:
        print(log[-3000:])
        sys.exit(f"FAIL: PS-DTFE stopped with {r.returncode} ({out})")
    if flat is not None and (OWN in log) != (flat and not old):
        check(f"{out}: {'CGAL tessellates' if old else 'its own tessellation'}", False, log[-400:])
    return log


def grid_of(out, name):
    return np.fromfile(TMP / f"{out}.{name}", "<f4").astype(float)


def close(label, a, b, tol, relative):
    """Every field of b within 'tol' of a's rms in every cell, the density and the stream count within 'relative' of themselves, the
    caustic flags the same but for a cell in a hundred thousand"""
    note, ok = [], True
    for f, s in SUFFIX.items():
        u, v = grid_of(a, s), grid_of(b, s)
        rms = np.sqrt(np.mean(u * u))
        w = np.abs(u - v).max() / rms if rms > 1e-6 else np.abs(u - v).max()
        ok &= w < tol
        note.append(f"{f.removesuffix('_a')} {w:.1e}")
        if f in ("density_a", "streams"):
            r = (np.abs(u - v) / np.maximum(u, 1e-30)).max()
            ok &= r < relative
            note.append(f"(of itself {r:.1e})")
    for s in ("caustic", "causticClass"):
        pa, pb = TMP / f"{a}.{s}", TMP / f"{b}.{s}"
        if pa.exists() != pb.exists():
            ok = False
            note.append(f"{s} in one only")
        elif pa.exists():
            u, v = np.fromfile(pa, "<f4"), np.fromfile(pb, "<f4")
            k = int((u != v).sum()) if u.shape == v.shape else u.size
            ok &= k <= max(1, u.size // 100000)
            note.append(f"{s}: {k} of {u.size} cells differ, {int((u > 0).sum())} set")
    check(label, ok, ", ".join(note))


def same_bytes(a, b, grids=tuple(SUFFIX.values())):
    return all((TMP / f"{a}.{s}").read_bytes() == (TMP / f"{b}.{s}").read_bytes() for s in grids)


def weighted(label, a, b, tol):
    """The density-weighted grids of b (a run's name) against a's (a run's name, or the reference's grids), in a's rms"""
    note, ok = [], True
    for s in ALL_WEIGHTED:
        if not isinstance(a, str) and s not in a:
            continue
        u, v = (grid_of(a, s) if isinstance(a, str) else a[s].ravel()), grid_of(b, s)
        w = np.abs(u - v).max() / np.sqrt(np.mean(u * u))
        ok &= w < (10 * tol if s == "a_velDivRho" else tol)   # (differences of single-precision velocities)
        note.append(f"{s[2:]} {w:.1e}")
    check(label, ok, ", ".join(note))


def smallest_eigenvalue(out):
    """of the dispersion tensors, in their traces (cells with none: in units of 1e-3 (km/s)^2)"""
    s = grid_of(out, "a_velDispTensor").reshape(-1, 6)
    m = np.empty((len(s), 3, 3))
    for k, (i, j) in enumerate(_ps_moments_ref.PAIRS):
        m[:, i, j] = m[:, j, i] = s[:, k]
    return (np.linalg.eigvalsh(m)[:, 0] / (s[:, 0] + s[:, 3] + s[:, 5] + 1e-3)).min()


def main():
    if not BIN.exists():
        sys.exit("FAIL: ./PS-DTFE is not built")
    TMP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8)
    n = 32
    lattice = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * SIDE / n
    k = 2 * np.pi / SIDE

    q = lattice + rng.uniform(-0.3, 0.3, lattice.shape) * SIDE / n
    psi = 1.7 / k * np.sin(k * q) + 0.8 / (2 * k) * np.cos(2 * k * q[:, [1, 2, 0]])
    folds = write("folds.hdf5", q, q + psi, 100 * psi)
    run(folds, "f0", 48, old=True)
    run(folds, "f1", 48)
    streams = grid_of("f0", "a_streams")
    close(f"F1 folded sheets (up to {streams.max():.0f} streams)", "f0", "f1", 1e-4, 1e-5)
    d = grid_of("f1", "a_den")
    check("F1 the mass adds up", abs(d.mean() / grid_of("f0", "a_den").mean() - 1) < 1e-7, f"mean density {d.mean():.8f}")

    os.environ["LAMINA_PS_SWEEP"] = "1"
    log = run(folds, "w1", 48, flat=False)
    os.environ["LAMINA_PS_SWEEP"] = "0"
    check("F1 in one sweep of the box", "the exact averages in one sweep of the box" in log)
    close("F1 ... the same grids", "f0", "w1", 1e-4, 1e-5)

    run(folds, "g1", 48, more=["--ps-no-stream-average"])
    check("F1 the same bytes of the other grids without the streams' own gradients",
          same_bytes("f1", "g1", [s for s in SUFFIX.values() if not s.endswith("Streams")]) and not (TMP / "g1.a_velGradStreams").exists())

    split = ["--partition", "2", "2", "2"]
    run(folds, "s1", 48, more=split)
    close("F2 in 2 x 2 x 2 partitions", "f0", "s1", 1e-4, 1e-5)
    for t in (1, 3):
        run(folds, "t1", 48, threads=t)
        check(f"F2 the same bytes with {t} thread(s)", same_bytes("f1", "t1"))
        run(folds, "t2", 48, more=split, threads=t)
        check(f"F2 ... and in partitions with {t}", same_bytes("s1", "t2"))

    c = rng.uniform(0, SIDE, (30, 3))
    away = q[:, None, :] - c[None, :, :]
    away -= SIDE * np.round(away / SIDE)
    near = np.argmin((away ** 2).sum(-1), 1)
    a = away[np.arange(len(q)), near]
    r = np.sqrt((a ** 2).sum(1, keepdims=True))
    inside = r < 9
    x = np.where(inside, c[near] + a * 0.02 * rng.uniform(0.2, 1, r.shape) + rng.normal(0, 0.05, q.shape), q)
    clumps = write("clumps.hdf5", q, x, 100 * (x - q))
    run(clumps, "c0", 48, old=True)
    run(clumps, "c1", 48)
    d = grid_of("c0", "a_den")
    close(f"F3 dense clumps (densities {d.min():.2g} to {d.max():.2g})", "c0", "c1", 1e-4, 1e-4)

    before = None                                          # (the mean density of the lattice before this one)
    for label, grid, shift in (("one cell a spacing", 32, 0), ("two cells a spacing", 64, 0), ("moved by whole cells in x", 32, 1)):
        x = lattice + 0
        if shift:
            x[:, 0] += SIDE / n * (np.arange(len(x)) // (n * n) % 8 == 3)
        snap = write("lattice.hdf5", lattice, x, 100 * np.sin(k * lattice))
        run(snap, "l1", grid)
        d = grid_of("l1", "a_den")
        if not shift:
            check(f"F4 a perfect lattice, {label}: density 1 everywhere", np.abs(d / d.mean() - 1).max() < 2e-6, f"{np.abs(d / d.mean() - 1).max():.1e}")
            u, v = grid_of("l1", "a_velGradStreams"), grid_of("l1", "a_velGrad")   # (one stream: its gradient is the mean flow's)
            w = np.abs(u - v).max() / np.sqrt(np.mean(u * u))
            check("F4 ... its one stream's gradient is the mean flow's", w < 1e-5, f"{w:.1e}")
        else:
            check(f"F4 a lattice {label}: no mass lost", abs(d.mean() / before - 1) < 1e-6, f"mean density {d.mean():.8f}")
        before = d.mean()

    x = q + psi
    x[1000:1200] = x[:200]
    pairs = write("pairs.hdf5", q, x, 100 * psi)
    run(pairs, "p1", 48)
    d = grid_of("p1", "a_den").mean() / grid_of("f1", "a_den").mean()
    check("F5 particles at one place: no mass lost", abs(d - 1) < 1e-6, f"mean density {d - 1:+.1e} from the first run's")

    v = 100 * psi
    v[12345, 0] = np.nan
    nan = write("nan.hdf5", q, q + psi, v)
    out = [re.search(r"(\d+) share\(s\)", run(nan, name, 32, old=way, flat=None)) for name, way in (("n0", True), ("n1", False))]
    check("F6 a velocity that is not a number: as many shares left out", all(out) and out[0][1] == out[1][1], f"{out[0] and out[0][1]} and {out[1] and out[1][1]}")
    close("F6 ... and the grids", "n0", "n1", 1e-4, 1e-5)

    stream = write("stream.hdf5", q, q + psi, 1e-3 * psi + [1000.0, 1000.0, 1000.0])
    run(stream, "s0", 32, old=True)
    run(stream, "s1", 32)
    for s in ("a_velGradStreams", "a_velDivStreams"):
        u, w = grid_of("s0", s), grid_of("s1", s)
        rms = np.sqrt(np.mean(u * u))
        check(f"F7 a stream of 1000 km/s with a scatter of {1e-3 * psi.std():.1g}: {s}", np.abs(u - w).max() < 1e-3 * rms, f"{np.abs(u - w).max() / rms:.1e}")

    mixed = rng.permutation(len(q))
    mixed = write("mixed.hdf5", q[mixed], (q + psi)[mixed], 100 * psi[mixed])
    split = ["--partition", "3", "3", "3"]
    run(mixed, "m0", 32, more=split)
    run(mixed, "m1", 32, more=[*split, "--particle-store", str(TMP)])
    check("F8 --particle-store: the same bytes", same_bytes("m0", "m1"))

    few = rng.uniform(0, SIDE, (80, 3))
    few = write("few.hdf5", few, few, 100 * np.sin(k * few))
    run(few, "w0", 16, old=True)
    run(few, "w1", 16, more=["--partition", "2", "2", "2"], flat=None)
    u, w = grid_of("w0", "a_den"), grid_of("w1", "a_den")
    check("F9 80 particles in 2 x 2 x 2 partitions: the density of one domain", np.abs(u - w).max() < 1e-5 * u.max(), f"{np.abs(u - w).max():.1e}")

    both = FIELDS + WEIGHTED
    run(folds, "e0", 48, old=True, fields=both)
    log = run(folds, "e1", 48, fields=both)
    engine = ENGINE.search(log)
    check("F10 the density-weighted fields: made by the shared faces", bool(engine) and "flat Delaunay, shared faces" in engine[1], engine[1] if engine else "")
    weighted("F10 ... as the tetrahedra one by one", "e0", "e1", 3e-3)
    close("F10 ... the other fields beside them", "f1", "e1", 1e-5, 1e-5)
    for t in (1, 3):
        run(folds, "t1", 48, threads=t, fields=both)
        check(f"F10 ... the same bytes with {t} thread(s)", same_bytes("e1", "t1", [*SUFFIX.values(), *ALL_WEIGHTED]))
    run(folds, "e2", 48, more=["--partition", "3", "3", "3"], fields=both)
    weighted("F10 ... in 3 x 3 x 3 partitions", "e1", "e2", 5e-5)
    run(folds, "e3", 48, more=["--partition", "3", "3", "3", "--particle-store", str(TMP)], threads=3, fields=both)
    check("F10 ... and with --particle-store: the same bytes", same_bytes("e2", "e3", [*SUFFIX.values(), *ALL_WEIGHTED]))
    note, ok = [], True
    for f in WEIGHTED:
        log = run(folds, "o1", 48, fields=[f])
        ok &= "flat Delaunay, shared faces" in log
        for s in WEIGHTED_SUFFIX[f]:
            u, w = grid_of("e1", s), grid_of("o1", s)
            note.append(np.abs(u - w).max() / np.sqrt(np.mean(u * u)))
    check("F10 ... each one asked for alone", ok and max(note) < 1e-5, f"{max(note):.1e} of its rms at most")

    # a small sheet in a cold flow, and a ball of it pressed into a core far smaller than a cell, hot
    m, grid = 12, 10
    small = (np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * SIDE / m
    small += rng.uniform(-0.3, 0.3, small.shape) * SIDE / m
    move = 1.7 / k * np.sin(k * small) + 0.8 / (2 * k) * np.cos(2 * k * small[:, [1, 2, 0]])
    x, v = small + move, np.array([1000.0, -700.0, 400.0]) + 0.1 * move
    c = np.array([52.0, 47.0, 61.0])
    core = ((small - c) ** 2).sum(1) < 18 ** 2
    x[core] = c + rng.normal(0, 4e-4, x.shape)[core]
    v[core] += rng.normal(0, 1000, v.shape)[core]
    v = v.astype("f4").astype(float)
    cold = write("cold.hdf5", small, x, v)
    truth = _ps_moments_ref.averages(np.mod(small, SIDE), np.mod(x, SIDE), v, SIDE, grid)
    for label, more in (("one domain", ["--partition", "1", "1", "1"]), ("2 x 2 x 2 partitions", ["--partition", "2", "2", "2"])):
        log = run(cold, "h1", grid, more=more, fields=both, flat=None)
        check(f"F11 a cold flow and a hot core of {int(core.sum())} particles, {label}: made by the shared faces", "Delaunay, shared faces" in log)
        weighted("F11 ... against the brute force", truth, "h1", 3e-5)
        u, w = truth["a_velDisp"], grid_of("h1", "a_velDisp")
        quiet = u < 100
        e = np.abs(u - w)[quiet] / (u[quiet] + 1)
        check(f"F11 ... the dispersion of the {int(quiet.sum())} cells below 10 km/s (median {np.sqrt(np.median(u[quiet])):.2g} km/s)", e.max() < 2e-3, f"{e.max():.1e} of itself")
        check("F11 ... no negative eigenvalue but by rounding", smallest_eigenvalue("h1") > -1e-5, f"{smallest_eigenvalue('h1'):.1e} of the trace")

    flow = write("uniform.hdf5", q, q + psi, 0 * psi + [1000.0, -700.0, 400.0])
    run(flow, "h2", 32, fields=both)
    d, u = grid_of("h2", "a_den"), grid_of("h2", "a_momentum").reshape(-1, 3)
    w = max(np.abs(u[:, j] / (d * b) - 1).max() for j, b in enumerate((1000, -700, 400)))
    check("F12 a uniform flow: its momentum", w < 1e-6, f"{w:.1e}")
    w = np.abs(grid_of("h2", "a_velDispTensor")).max()
    check("F12 ... no dispersion", w < 1e-4, f"{w:.1e} (km/s)^2 of the million")
    out = [re.search(r"(\d+) share\(s\)", run(nan, name, 32, old=way, flat=None, fields=both)) for name, way in (("n0", True), ("n1", False))]
    check("F12 a velocity that is not a number: as many shares left out", all(out) and out[0][1] == out[1][1], f"{out[0] and out[0][1]} and {out[1] and out[1][1]}")
    weighted("F12 ... and the grids", "n0", "n1", 3e-3)
    run(few, "w0", 16, old=True, fields=both)
    run(few, "w1", 16, more=["--partition", "2", "2", "2"], flat=None, fields=both)
    weighted("F12 80 particles in 2 x 2 x 2 partitions", "w0", "w1", 1e-3)

    # the same hot core pressed twenty times tighter: its drawn-out tetrahedra must not leave their rounding in the cells around
    x[core] = c + rng.normal(0, 2e-5, x.shape)[core]
    cold = write("cold.hdf5", small, x, v)
    truth = _ps_moments_ref.averages(np.mod(small, SIDE), np.mod(x, SIDE), v, SIDE, grid)
    for label, fields in (("the momentum", ["density_a", "momentum_a"]), ("the weighted fields but the dispersion", [f for f in WEIGHTED if f != "dispersion_a"])):
        log = run(cold, "k1", grid, fields=fields, flat=None)
        u, w = truth["a_momentum"].ravel(), grid_of("k1", "a_momentum")
        e = np.abs(u - w).max() / np.sqrt(np.mean(u * u))
        check(f"F13 {label}, without the dispersion, beside a core of 2e-6 cells", "Delaunay, shared faces" in log and e < 1e-5, f"{e:.1e} of its rms from the brute force")
    u, w = truth["a_velDivRho"], grid_of("k1", "a_velDivRho")
    e = np.abs(u - w).max() / np.sqrt(np.mean(u * u))
    check("F13 ... the divergence of the density-weighted velocity", e < 5e-4, f"{e:.1e}")

    still = write("still.hdf5", q, q + psi, 1e-14 * psi)
    old_log, log = (run(still, name, 16, old=way, flat=None, fields=["density_a", "dispersion_a", "momentum_a"]) for name, way in (("j0", True), ("j1", False)))
    check("F14 velocities too small for a fixed-point unit: made cell by cell, and the log says why",
          "cell by cell" in log and "sums too small for fixed point" in log and same_bytes("j0", "j1", ["a_den", "a_momentum", "a_velDisp"]))

    shown = []
    for seed, number in ((106, 150), (114, 60)):      # (too few particles for their tessellation to cover the box)
        few = np.random.default_rng(seed)
        at = few.uniform(0, SIDE, (number, 3))
        moved = at + few.normal(0, 8, at.shape)
        some = write("some.hdf5", at, moved, few.normal(0, 60, at.shape))
        for name, old in (("y0", True), ("y1", False)):
            run(some, name, 16, old=old, more=["--partition", "2", "2", "2"], flat=None, fields=["density_a", "velocity_a", "dispersion_a", "momentum_a"])
        empty = grid_of("y0", "a_den") == 0
        shown += [np.abs(grid_of("y1", s).reshape(empty.size, -1)[empty]).max() for s in ("a_vel", "a_velDispTensor", "a_momentum")]
        shown += [0.0 if empty.sum() > 20 else 1.0]
    check("F15 cells that nothing reaches: no velocity, dispersion or momentum", max(shown) == 0, f"at most {max(shown):.3g}")

    print(f"RESULT: {'FAIL' if failed else 'OK'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
