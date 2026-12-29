#!/usr/bin/env python3
"""Standard DTFE's sweep of the whole periodic box (src/CGAL_triangulation/std_sweep.h: its own tessellation, the
tetrahedra cut by their shared faces, the grids written plane by plane) against stored grids (tests/golden/grids/dtfe_sweep_test.npz:
_grids.py) that the partitioned way made (LAMINA_STD_SWEEP=0: CGAL's tessellation, every tetrahedron cut by the cells), which shares
none of that code. (dtfe_fields_test.py has every field, and the brute force.)

  W1  Poisson points of unequal mass: every field, to float rounding
  W2  a perfect lattice whose planes are the grid's own, and one between them: every face lies along a grid line
  W3  dense clumps in an almost empty box: the empty cells beside them too
  W4  particles at one place: their masses together, none lost; the partitioned way too, however it inserts them (as long as there is one)
  W5  a box and a grid of three different sides
  W6  a scalar, the density alone, the velocity alone: the same bytes as in the run of all
  W7  the bytes do not depend on the threads, nor on the memory, nor on whether the grids are written as they are made
  W8  tasks of other sizes: to float rounding
  W9  a run killed half way leaves no output under its name; the next one takes the leftovers away
  W10 what the sweep does not make goes the partitioned way (as long as there is one), over the memory budget only what partitions make
      with less; the summary says which way it went
  W11 tetrahedra that reach over the box's face past the planes that wait for them: a void there, an empty half of the box, a
      lattice off the face, a dense cube in a sparse box; against the stored grids or the same particles moved by whole cells
  W12 '--interlace' (two passes that need their grids)
  W13 an output folder that goes away in the meantime, or was never there: the grids are in the rescue folder
  W14 very uneven particles: the memory stays near the plan
  W15 halos with cores far smaller than a cell: a coarse grid is the average of a fine one
  W16 less memory than the fastest way wants: fewer planes at once, the same grids
  W17 most of the particles in one sphere and memory for no task of the usual size there: smaller tasks, the same grids to rounding
  W18 half of two million particles spread evenly in one cell of a very coarse grid: that cell too has its density

Usage: tests/dtfe_sweep_test.py [--no-build] [--edges] [--write [KEY ...]] (--write: with a program that has the partitioned way)
"""
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import _engine_boxes
from _grids import Stored

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(os.environ.get("LAMINA_TEST_TMP", "/tmp/dtfe-tests")) / "dtfe_sweep"
os.environ["LAMINA_VERBOSE"] = "3"
BIN = ROOT / "DTFE"
ALL = ["density_a", "velocity_a", "gradient_a", "divergence_a", "shear_a", "vorticity_a"]
SUFFIX = {"density_a": "a_den", "velocity_a": "a_vel", "gradient_a": "a_velGrad", "divergence_a": "a_velDiv",
          "shear_a": "a_velShear", "vorticity_a": "a_velVort", "scalar_a": "a_scalar"}
PARTS = {"density_a": 1, "velocity_a": 3, "gradient_a": 9, "divergence_a": 1, "shear_a": 5, "vorticity_a": 3, "scalar_a": 1}
SWEPT = "in one sweep along x"
WAY = "partitions        : "
stored = Stored("dtfe_sweep_test")
failed = 0


def check(label, ok, note=""):
    global failed
    failed += not ok
    print(f"  {'PASS' if ok else 'FAIL'} {label}{' (' + note + ')' if note else ''}", flush=True)


def velocity(x, side):
    return 100 * _engine_boxes.wave(x[:, [1, 2, 0]], side[[1, 2, 0]]) + 30 * _engine_boxes.wave(2 * x + side / 4, side)


def write(name, x, side, mass=None, of=None):
    """DTFE's own binary input (--input-format 121): the number, the box, positions, weights, velocities (those at 'of')."""
    side = np.broadcast_to(np.asarray(side, float), 3)
    x = np.mod(x, side).astype("<f4")
    x[x >= side.astype("<f4")] = 0
    mass = np.ones(len(x)) if mass is None else mass
    with open(TMP / name, "wb") as f:
        f.write(struct.pack("<i", len(x)))
        np.array([v for s in side for v in (0, s)], "<f4").tofile(f)
        for a in (x, mass, velocity(x.astype(float) if of is None else of, side)):
            np.asarray(a, "<f4").tofile(f)
    return name


def command(snap, out, grid, fields, more=(), padding=15):
    grid = [grid] if np.isscalar(grid) else grid
    kind = [] if snap.endswith(".hdf5") else ["--input-format", "121"]
    return [str(BIN), snap, out, "--grid", *map(str, grid), "--padding", str(padding), "--periodic", "--mpc-unit", "1", *kind,
            "--field", *fields, "--exact", *more]


def run(snap, out, grid, fields=ALL, sweep=True, more=(), env=None, padding=15):
    e = {k: v for k, v in os.environ.items() if k != "LAMINA_STD_SWEEP"}
    e.update({} if sweep else {"LAMINA_STD_SWEEP": "0"}, **(env or {}))
    for f in TMP.glob(out + ".*"):
        f.unlink()
    r = subprocess.run(command(snap, out, grid, fields, more, padding), cwd=TMP, env=e, capture_output=True, text=True)
    (TMP / (out + ".log")).write_text(r.stdout + r.stderr)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit(f"FAIL: DTFE stopped with {r.returncode} ({out})")
    return re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)


def grid_of(out, field):
    return np.fromfile(TMP / f"{out}.{SUFFIX[field]}", "<f4").astype(float)


def same_bytes(a, b, fields=ALL):
    return all((TMP / f"{a}.{SUFFIX[f]}").read_bytes() == (TMP / f"{b}.{SUFFIX[f]}").read_bytes() for f in fields)


def close(label, a, b, tol, fields=ALL, relative=None):
    """Every field of run b within 'tol' of run a's rms in every cell; the density also within 'relative' of itself."""
    worst = {}
    for f in fields:
        u, v = grid_of(a, f), grid_of(b, f)
        worst[f] = np.abs(u - v).max() / np.sqrt(np.mean(u * u)) if u.shape == v.shape else np.inf
    note = ", ".join(f"{f[:-2]} {w:.1e}" for f, w in worst.items())
    ok = max(worst.values()) < tol
    if relative and "density_a" in fields:
        u, v = grid_of(a, "density_a"), grid_of(b, "density_a")
        r = (np.abs(u - v) / np.maximum(u, 1e-30)).max()
        ok, note = ok and r < relative, note + f"; density of itself {r:.1e}"
    check(label, ok, note)


def limits(name):
    """In units of the field's rms; the density in those of the cell itself. A stored number is off by 4e-6 of the rms, or 5e-7 of itself"""
    return ("own", 1.2e-5, 3e-6) if name == "a_den" else ("rms", 1.5e-5, 6e-6)


def as_stored(label, key, out, snap, grid, fields=ALL, planes=(0,), own_sums=3e-6, **how):
    """A run's grids against those of the partitioned way that are stored under a key (the sums of all planes, and some whole); --write
    makes them, how: with these options"""
    cells = (grid,) * 3 if np.isscalar(grid) else tuple(grid)

    def grids(of):
        return {SUFFIX[f]: grid_of(of, f).reshape(*cells, PARTS[f]) for f in fields}
    if stored.writing(key):
        log = run(snap, "old", grid, fields, sweep=False, **how)
        if SWEPT in log:
            return check(label, False, "this program has no partitioned way to make them")
        stored.keep(key, grids("old"), planes=planes, own=("a_den",), fine=[SUFFIX[f] for f in fields])
    why = stored.missing(key)
    check(label, *((False, why) if why else stored.hold(key, grids(out), limits, own_sums=own_sums)))


def edges():
    """W11 to W14 (alone with '--edges')."""
    rng = np.random.default_rng(6)
    side = 100.0
    poisson = write("poisson.bin", rng.uniform(0, side, (60000, 3)), side, rng.uniform(0.5, 2, 60000))
    lattice = np.stack(np.meshgrid(*[np.arange(24)] * 3, indexing="ij"), -1).reshape(-1, 3) * side / 24
    big = write("big.bin", rng.uniform(0, side, (600000, 3)), side)

    def no_fallback(label, log):
        check(label, SWEPT in log and "does not take this run" not in log)

    def moved(label, points, grid, cells, tol, env=None, mass=None):
        """The points against themselves moved along x by 'cells' of the grid's cells, the grid rolled back."""
        points = np.round(points * 2 ** 14) / 2 ** 14 % side     # (moved without rounding)
        write("moved0.bin", points, side, mass, points)
        write("moved1.bin", points + [cells * side / grid, 0, 0], side, mass, points)
        no_fallback(f"W11 {label}: one sweep", run("moved0.bin", "m0", grid, env=env) + run("moved1.bin", "m1", grid, env=env))
        worst = {}
        for f in ALL:
            u, v = (grid_of(o, f).reshape(grid, grid, grid, -1) for o in ("m0", "m1"))
            worst[f] = np.abs(np.roll(v, -cells, 0) - u).max() / np.sqrt(np.mean(u * u))
        mean = grid_of("m0", "density_a").mean()
        check(f"W11 {label}: as the same points moved by {cells} cells", max(worst.values()) < tol and abs(mean - 1) < 1e-7,
              ", ".join(f"{f[:-2]} {w:.1e}" for f, w in worst.items()) + f"; mean density 1 {mean - 1:+.1e}")

    hole = rng.uniform(0, side, (60000, 3))
    centre = np.array([2.0, 50.0, 50.0])
    d = (hole - centre + side / 2) % side - side / 2
    hole = hole[(d ** 2).sum(1) > 28.0 ** 2]
    hole[:, 0] = hole[:, 0].astype("f4")
    for size in ("200000", "4000"):
        moved(f"a void across the face, tasks of {size}", hole, 64, 32, 1e-4, env={"LAMINA_SWEEP_TASK": size})
    write("hole.bin", hole, side)
    for threads in ("1", "2", "4"):
        for size in ("200000", "4000"):
            run("hole.bin", "h" + threads + size, 64, env={"OMP_NUM_THREADS": threads, "LAMINA_SWEEP_TASK": size})
            check(f"W11 ... the same bytes with {threads} thread(s), tasks of {size}", same_bytes("h1" + size, "h" + threads + size))
        as_stored(f"W11 ... as the stored grids, {threads} thread(s)", "hole", "h" + threads + "4000", "hole.bin", 64, own_sums=3e-7, padding=40)     # (cells of 0.002 in the void; at a padding of 15 the partitioned way misses particles across it)
    half = rng.uniform(0, 1, (40000, 3)) * [16, side, side] + [42, 0, 0]
    moved("particles in a sixth of the box only", half, 50, 25, 1e-4)
    moved("... in tasks of 4000", half, 50, 25, 1e-4, env={"LAMINA_SWEEP_TASK": "4000"})
    centred = lattice + side / 48
    write("centred.bin", centred, side)
    no_fallback("W11 a lattice half a spacing off the face: one sweep", run("centred.bin", "l2", 96))
    d = grid_of("l2", "density_a")
    check("W11 ... whose density is 1 everywhere", np.abs(d - 1).max() < 2e-6, f"{np.abs(d - 1).max():.1e}")
    cube = np.concatenate([rng.uniform(0, 10, (100000, 3)) + [88, 40, 40], rng.uniform(0, side, (8000, 3))])
    weight = np.concatenate([np.full(100000, 0.01), np.full(8000, 1.0)])
    moved("a dense cube in a sparse box", cube, 50, 25, 1e-4, mass=weight)
    moved("... in tasks of 4000", cube, 50, 25, 1e-4, env={"LAMINA_SWEEP_TASK": "4000"}, mass=weight)

    check("W12 --interlace in sweeps", SWEPT in run(poisson, "i1", 40, ["density_a"], more=["--interlace"]))
    as_stored("W12 --interlace", "interlace", "i1", poisson, 40, ["density_a"], more=["--interlace"])

    away, gone, rescue = TMP / "away", TMP / "gone", TMP / "tmp"
    for folder in (away, gone, rescue):
        shutil.rmtree(folder, ignore_errors=True)
    away.mkdir(), rescue.mkdir()
    p = subprocess.Popen(command(big, "away/r", 96, ["density_a", "velocity_a"]), cwd=TMP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, OMP_NUM_THREADS="1", LAMINA_SWEEP_TASK="20000", LAMINA_OUTPUT_WAIT="0", TMPDIR=str(rescue)))
    t0 = time.time()
    while time.time() - t0 < 120 and p.poll() is None and not list(away.glob("*.unfinished.*")):
        time.sleep(0.02)
    away.rename(gone)
    p.communicate()
    run(big, "r", 96, ["density_a", "velocity_a"], env={"LAMINA_SWEEP_TASK": "20000"})
    found = {f.name: f for f in rescue.rglob("r.a_*")}
    check("W13 the output folder went away: the run says 3 and the grids are in the rescue folder", p.returncode == 3 and set(found) == {"r.a_den", "r.a_vel"}
          and all(f.read_bytes() == (TMP / n).read_bytes() for n, f in found.items()), f"exit {p.returncode}, {sorted(found)}")
    shutil.rmtree(rescue), rescue.mkdir()
    p = subprocess.run(command(big, "never/r", 96, ["density_a", "velocity_a"]), cwd=TMP, capture_output=True, text=True,
                       env=dict(os.environ, LAMINA_SWEEP_TASK="20000", LAMINA_OUTPUT_WAIT="0", TMPDIR=str(rescue)))
    found = {f.name: f for f in rescue.rglob("r.a_*")}
    check("W13 ... and so for a folder that was never there", p.returncode == 3 and set(found) == {"r.a_den", "r.a_vel"}
          and all(f.read_bytes() == (TMP / n).read_bytes() for n, f in found.items()), f"exit {p.returncode}, {sorted(found)}")

    def peak(log):
        return float(re.search(r"peak memory \(RSS\) *: *([0-9.]+) GB", log)[1])

    lone = np.concatenate([rng.uniform(0, 1, (64000, 3)) * [48, side, side], [[75.0, 50.0, 50.0]]])
    write("lone.bin", lone, side)
    gb = peak(run("lone.bin", "u0", 32, ["density_a"], env={"OMP_NUM_THREADS": "2"}))
    check("W14 one particle alone in half the box: no copies of all the others", gb < 0.7, f"{gb:.2f} GB")
    crowd = np.concatenate([rng.uniform(0, 10, (1500000, 3)) + [45, 45, 45], rng.uniform(0, side, (100000, 3))])
    write("crowd.bin", crowd, side)
    gb = peak(run("crowd.bin", "u1", 64, ["density_a", "velocity_a"], env={"OMP_NUM_THREADS": "2"}))
    check("W14 a crowd in a thousandth of the box", gb < 3, f"{gb:.2f} GB")

    rng = np.random.default_rng(3)
    halos = rng.uniform(0, side, (192000, 3))
    for h, centre in enumerate(rng.uniform(0, side, (120, 3))):       # (as many particles in every decade of radius, down to 2e-4 cells)
        way = rng.normal(size=(1100, 3))
        halos[1100 * h:1100 * (h + 1)] = centre + 1e-3 * 2000 ** rng.uniform(0, 1, (1100, 1)) * way / np.linalg.norm(way, axis=1)[:, None]
    write("halos.bin", halos, side)
    run("halos.bin", "h0", 48, ["density_a", "velocity_a", "gradient_a"])
    run("halos.bin", "h1", 24, ["density_a", "velocity_a", "gradient_a"])
    fine, coarse = grid_of("h0", "density_a").reshape((24, 2) * 3).mean((1, 3, 5)), grid_of("h1", "density_a").reshape((24,) * 3)
    worst = np.abs(coarse / fine - 1).max()
    check("W15 dense small halos: the cells of a coarse grid are the averages of a fine one's", worst < 1e-5, f"{worst:.1e}; densities {fine.min():.2g} to {fine.max():.2g}")


def main():
    if not BIN.exists():
        sys.exit("FAIL: ./DTFE is not built")
    TMP.mkdir(parents=True, exist_ok=True)
    if "--edges" in sys.argv:
        edges()
        print(f"RESULT: {'FAIL' if failed else 'OK'}")
        return 1 if failed else 0
    rng = np.random.default_rng(5)
    side = 100.0

    box = _engine_boxes.points("poisson", 40000)
    x, m = box["x"].astype(float), box["m"]
    poisson = write("poisson.bin", x, side, m)
    log = run(poisson, "p1", 40)
    check("W1 the run is one sweep", SWEPT in log)
    as_stored("W1 Poisson points, unequal masses", "poisson", "p1", poisson, 40)
    mean = grid_of("p1", "density_a").mean()
    check("W1 the mass adds up", abs(mean - 1) < 1e-7, f"mean density 1 {mean - 1:+.1e}")

    lattice = np.stack(np.meshgrid(*[np.arange(24)] * 3, indexing="ij"), -1).reshape(-1, 3) * side / 24
    write("lattice.bin", lattice, side)
    for grid in (24, 48, 32):
        run("lattice.bin", "l1", grid)
        as_stored(f"W2 a 24^3 lattice on a {grid}^3 grid", f"lattice {grid}", "l1", "lattice.bin", grid)
        d = grid_of("l1", "density_a")
        check(f"W2 ... whose density is 1 everywhere on {grid}^3", np.abs(d - 1).max() < 2e-6, f"{np.abs(d - 1).max():.1e}")

    write("clumps.bin", _engine_boxes.points("clumps", 44000)["x"], side)
    run("clumps.bin", "c1", 48)
    d = grid_of("c1", "density_a")
    as_stored(f"W3 dense clumps (densities {d.min():.2g} to {d.max():.2g})", "clumps", "c1", "clumps.bin", 48)

    y = x.copy()
    y[1000:1400] = y[:400]
    y[2000:2010] = y[0]
    write("doubles.bin", y, side, m, x)     # (each with a velocity of its own)
    log = run("doubles.bin", "d1", 40)
    mean = grid_of("d1", "density_a").mean()
    check("W4 particles at one place: no mass lost", abs(mean - 1) < 1e-7, f"mean density 1 {mean - 1:+.1e}")
    check("W4 ... and the run says how many", "at another one's place" in log)
    as_stored("W4 ... the grids", "doubles", "d1", "doubles.bin", 40)
    for what, more in (("partitioned way", ()), ("2 x 2 x 2 parts", ("--partition", "2", "2", "2")), ("parallel insert", ("--parallel-triangulation",))):
        log = run("doubles.bin", "d0", 40, sweep=False, more=more)
        close(f"W4 the {what} as the sweep", "d1", "d0", 3e-5, relative=1e-5)
        check("W4 ... and says so", "at another one's place" in log)

    sides = np.array([100.0, 60.0, 37.0])
    write("slab.bin", _engine_boxes.points("slab", 50000)["x"], sides)
    check("W5 (one sweep)", SWEPT in run("slab.bin", "s1", [48, 30, 20]))
    as_stored("W5 a box of 100 x 60 x 37 on 48 x 30 x 20 cells", "slab", "s1", "slab.bin", [48, 30, 20])

    _engine_boxes.write(TMP / "scalar.hdf5", box)
    scalar = ["--scalar-dataset", "Tracer"]
    both = ["density_a", "scalar_a"]
    check("W6 a scalar in one sweep", SWEPT in run("scalar.hdf5", "k1", 40, both, more=scalar))
    as_stored("W6 a scalar", "scalar", "k1", "scalar.hdf5", 40, both, more=scalar)
    run(poisson, "pd", 40, ["density_a"])
    run(poisson, "pv", 40, ["velocity_a"])
    run(poisson, "pw", 40, ["density_a", "velocity_a"])
    close("W6 the density alone", "p1", "pd", 1e-5, ["density_a"], 1e-6)
    close("W6 the velocity alone", "p1", "pv", 1e-5, ["velocity_a"])
    close("W6 both without derivatives", "p1", "pw", 1e-5, ["density_a", "velocity_a"], 1e-6)

    for threads in ("1", "3"):
        run(poisson, "pt", 40, env={"OMP_NUM_THREADS": threads})
        check(f"W7 the same bytes with {threads} thread(s)", same_bytes("p1", "pt"))
    run(poisson, "pm", 40, env={"LAMINA_SWEEP_WRITE": "0"})
    check("W7 the same bytes from grids in memory", same_bytes("p1", "pm"))
    for size in ("3000", "17000"):
        run(poisson, "ps", 40, env={"LAMINA_SWEEP_TASK": size})
        close(f"W8 tasks of {size} particles", "p1", "ps", 1e-5, relative=1e-5)

    big = write("big.bin", rng.uniform(0, side, (600000, 3)), side)
    for f in TMP.glob("killed.*"):
        f.unlink()
    p = subprocess.Popen(command(big, "killed", 128, ALL), cwd=TMP, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env=dict(os.environ, OMP_NUM_THREADS="1", LAMINA_SWEEP_TASK="20000"))
    t0 = time.time()
    while time.time() - t0 < 120 and p.poll() is None and not list(TMP.glob("killed.*.unfinished.*")):
        time.sleep(0.05)
    time.sleep(1.0)
    p.send_signal(signal.SIGKILL)
    p.wait()
    left = sorted(f.name for f in TMP.glob("killed.*"))
    grids = [f for f in left if f.split(".")[1].startswith("a_")]
    check("W9 a killed run leaves only unfinished grids", bool(grids) and all(".unfinished." in f for f in grids),
          " ".join(f for f in left if ".unfinished." not in f) or f"{len(grids)} unfinished")
    run(big, "killed2", 32, ["density_a"])
    subprocess.run(command(big, "killed", 128, ["density_a"]), cwd=TMP, stdout=subprocess.DEVNULL, check=True)
    left = sorted(f.name for f in TMP.glob("killed.*") if ".unfinished." in f.name)
    check("W9 the next run of that name takes them away", not left and (TMP / "killed.a_den").exists(), " ".join(left))

    # the memory changes how many threads run and how many planes are held, not the numbers
    free = {"LAMINA_RAM_GB": "64", "LAMINA_FREE_GB": "64", "OMP_NUM_THREADS": "4"}
    logs = [run(big, "v" + budget, 32, ["density_a", "velocity_a", "gradient_a"], env={**free, "LAMINA_MEM_BUDGET_GB": budget}) for budget in ("8", "0.6", "0.25")]
    check("W7 the same bytes with 8, 0.6 and 0.25 GB of memory", all(SWEPT in log for log in logs) and all(same_bytes("v8", v, ["density_a", "velocity_a", "gradient_a"]) for v in ("v0.6", "v0.25")),
          "threads: " + " ".join(re.search(r"on (\d+) thread", log).group(1) for log in logs))

    for label, more, env in (("--partition 2 2 2", ["--partition", "2", "2", "2"], {}), ("--sampled", ["--sampled"], {}),
                             ("a region", ["--region", "0", "0.5", "0", "0.5", "0", "0.5"], {}), ("LAMINA_STD_SWEEP=0", [], {"LAMINA_STD_SWEEP": "0"})):
        cmd = [c for c in command(poisson, "o", 24, ["density_a"], more) if not (label == "--sampled" and c == "--exact")]
        r = subprocess.run(cmd, cwd=TMP, env=dict(os.environ, **env), capture_output=True, text=True)
        check(f"W10 {label}: not the sweep", r.returncode == 0 and SWEPT not in r.stdout + r.stderr, "" if r.returncode == 0 else (r.stdout + r.stderr)[-300:])

    small = {"LAMINA_MEM_BUDGET_GB": "0.05"}
    log = run(poisson, "o", 40, ["density_a"], env=small)
    check("W10 more memory than the budget, and partitions need less: not the sweep", SWEPT not in log and WAY + "4 x 4 x 4, 1 at a time" in log)
    log = run(poisson, "o", 40, ["density_a"], env={**small, "LAMINA_STD_SWEEP": "1"})
    check("W10 ... unless LAMINA_STD_SWEEP=1 asks for it", SWEPT in log and WAY + "the whole box in one sweep\n" in log)
    needs = []
    for env in ({}, {"LAMINA_STD_SWEEP": "0"}):     # (the grids of six fields on 200^3 cells are larger than the sweep's planes)
        r = subprocess.run(command(big, "o", 200, ALL, ["--auto-tune-report"]), cwd=TMP, env={**os.environ, "LAMINA_MEM_BUDGET_GB": "0.25", **env}, capture_output=True, text=True)
        needs.append(re.search(r"AUTO-TUNE-REPORT partition=(\d+) .*predicted_gb=([0-9.]+) .*over_budget=(\d)", r.stdout + r.stderr).groups())
    (one, sweep, over), (many, parts, _) = needs
    check("W10 more memory than the budget, and partitions need still more: the sweep", one == "1" and int(many) > 1 and over == "1" and float(sweep) < float(parts),
          f"{sweep} GB, in partitions {parts}, of 0.25")

    edges()

    way = rng.normal(size=(180000, 3))
    ball = [31, 47, 52] + 3 * rng.uniform(0, 1, (180000, 1)) ** (1 / 3) * way / np.linalg.norm(way, axis=1)[:, None]
    write("ball.bin", np.concatenate([ball, rng.uniform(0, side, (120000, 3))]), side)
    for budget, tasks in (("8", ""), ("0.13", ", in tasks of 25000 particles to stay within the memory")):
        log = run("ball.bin", "b" + budget, 48, ["density_a", "velocity_a", "gradient_a"], env={**free, "LAMINA_MEM_BUDGET_GB": budget})
        check(f"W17 six in ten particles in one sphere, {budget} GB of memory: one sweep{tasks}", WAY + "the whole box in one sweep" + tasks + "\n" in log)
    close("W17 ... the same grids", "b8", "b0.13", 1e-5, ["density_a", "velocity_a", "gradient_a"], 1e-5)

    # one cell of 4^3 holds thousands of bins that are all full: its sum has room for 35 times the mean density
    crowd = rng.uniform(0, side, (2097152, 3))
    half = len(crowd) * 27 // 50
    crowd[:half] /= 4
    write("crowd.bin", crowd, side)
    logs = [run("crowd.bin", f"n{n}", n, ["density_a"], env=free) for n in (4, 32)]
    coarse, fine = (grid_of(f"n{n}", "density_a").reshape(n, n, n) for n in (4, 32))
    off = np.abs(fine.reshape(4, 8, 4, 8, 4, 8).mean((1, 3, 5)) / coarse - 1).max()
    check("W18 half the particles in one cell of 4^3: each cell the average of a fine grid's", all(SWEPT in log for log in logs) and off < 1e-6,
          f"density {coarse[0, 0, 0]:.2f} there, off by {off:.1e}, mean density 1 {coarse.mean() - 1:+.1e}")

    # (after W14: a program's peak counts from this one's own)
    # a long box of 1.1 million particles, of whose planes the budget holds 65 of the 95 that the fastest way wants
    points = rng.uniform(0, 1, (1080000, 3)) * [300, 60, 60]
    long = write("long.bin", points, (300, 60, 60))
    free["LAMINA_SWEEP_TASK"] = "12000"
    held = []
    for out, budget in (("s1", "8"), ("s2", "0.4377")):
        log = run(long, out, (300, 180, 180), env={**free, "LAMINA_MEM_BUDGET_GB": budget})
        held.append(int(re.search(r"at most (\d+) planes", log).group(1)) if SWEPT in log else 999)
    check("W16 with less memory the box's slabs are made one after the other", held[1] < 0.8 * held[0], f"{held[0]} and {held[1]} planes at once")
    close("W16 ... the same grids", "s1", "s2", 1e-5)
    left = stored.finish()
    check("every stored grid was asked for", not left, left)
    print(f"RESULT: {'FAIL' if failed else 'OK'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
