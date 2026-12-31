#!/usr/bin/env python3
"""Standard DTFE's sweep of the box at the limits of what it takes, each run held against a brute force that shares nothing with the
program (_std_moments_ref.py) or against another run.
  D1  few particles (8^3, 20^3, 21^3, and 5 and 30 of them), where a tetrahedron spans much of the box; grids of one cell along an axis
  D2  a box of a few spacings across, along each axis
  D3  a particle that is not for a sweep: its number and what is wrong with it are said, from memory and from the disk
  D4  three in four particles in one small ball and next to no memory: a warning, one sweep, the grids of a run with memory
  D5  every particle in a small ball at the box's edge: tetrahedra as long as the box, the same as those of a ball in the middle
  D6  two thirds of the particles spread evenly in one cell of 4^3: each cell the average of a fine grid's
  D8  a disk that fills up: the grids are in the rescue folder, whole; where that is full too, an error and no second run
  D9  a particle store that is not what was written: the end of the run
  W   '--region': its cells are those of the whole box's run, wherever it lies; of a small one only the particles near it are kept; the
      calm cells of one around a halo's core keep their gradients; a sheet far thinner than the particles' spacing takes no longer than
      a thick one; one without thickness is an error
Usage: tests/dtfe_limits_test.py [--no-build] [--only PART ...]"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

import _engine_boxes
import _ps_moments_ref
import _std_moments_ref
from ps_test_helpers import DOUBLE, binary, make_cmd, require

TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "dtfe_limits_test")
SIDE = _engine_boxes.SIDE
FILES = {"density_a": "a_den", "velocity_a": "a_vel", "momentum_a": "a_momentum", "densityGradient_a": "a_denGrad", "gradient_a": "a_velGrad", "scalar_a": "a_scalar",
         "scalarGradient_a": "a_scalarGrad", "density": "den", "velocity": "vel", "gradient": "velGrad", "scalar": "scalar"}
SWEPT, LEFT = "in one sweep along x", "does not take this run"
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail or ok and chr(10) in detail else ': ' + detail}", flush=True)
    return ok


def one_sweep(label, status, said):
    return check(f"{label}: one sweep", status == 0 and SWEPT in said and LEFT not in said, said[-600:] if status or LEFT in said else "")


def files_of(tag):
    return [f for f in sorted(os.listdir(TMP)) if f.startswith(tag + ".")]


def program(snap, tag, *options, **env):
    """The run's status and what it printed."""
    for f in files_of(tag):
        os.unlink(os.path.join(TMP, f))
    env = {**{k: v for k, v in os.environ.items() if k not in ("LAMINA_STD_SWEEP", "LAMINA_SWEEP_ONLY")}, "LAMINA_VERBOSE": "3", "LAMINA_RAM_GB": "64", "LAMINA_FREE_GB": "64", **env}
    r = subprocess.run([os.path.abspath(binary("DTFE")), os.path.join(TMP, snap), os.path.join(TMP, tag), "--mpc-unit", "1", *map(str, options)], capture_output=True, text=True, env=env)
    return r.returncode, re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)


def snapshot(name, box, scalar=True):
    _engine_boxes.write(os.path.join(TMP, name), box)
    return ["--input-format", "105", *(["--scalar-dataset", "Tracer"] if scalar else []), "--periodic", "--box", *[v for side in box["side"] for v in (0, side)]]


def of(tag, field, grid):
    return np.fromfile(os.path.join(TMP, f"{tag}.{FILES[field]}"), "<f4").reshape(*grid, -1).astype(float)


def at_random(n, side=SIDE, seed=1):
    side = np.broadcast_to(np.asarray(side, float), 3)
    rng = np.random.default_rng(seed)
    x = side * rng.random((n, 3))
    v = np.array([250.0, -120.0, 60.0]) + 100 * _engine_boxes.wave(x[:, [1, 2, 0]], side[[1, 2, 0]]) + 30 * _engine_boxes.wave(2 * x, side)
    return _engine_boxes.clean(dict(x=x, v=v, s=3 + _engine_boxes.wave(x[:, 0], side[0]), m=0.5 + 1.5 * rng.random(n), side=side))


def ball(n, centre, radius=0.5):
    """n points spread evenly in a ball (places in 2^-17: moved by whole numbers they keep their distances)"""
    rng = np.random.default_rng(3)
    way = rng.normal(size=(n, 3))
    b = np.round(way * radius * rng.random((n, 1)) ** (1 / 3) / np.linalg.norm(way, axis=1)[:, None] * 2 ** 17) / 2 ** 17
    return _engine_boxes.clean(dict(x=b + centre, v=np.array([20.0, -10.0, 5.0]) + 100 * b, s=b[:, 0] + 3, m=None))


def off_by(got, true):
    """The largest difference in units of the field's rms"""
    return np.abs(got - true).max() / max(np.sqrt(np.mean(true * true)), 1e-30)


def as_brute_force(label, box, grid, pad=5.0, limit=1e-6):
    """One sweep, every average and every value at the centres those of the brute force"""
    options = snapshot("b.hdf5", box)
    status, said = program("b.hdf5", "o", *options, "--grid", *grid, "--exact", "--field", *FILES)
    if not one_sweep(label, status, said):
        return
    true = _std_moments_ref.fields(box["x"], box["v"], box["side"], grid, box["m"], box["s"], pad=pad, centres=True)
    off = {}
    for field, file in FILES.items():
        flat = [d for d in range(3) if grid[d] == 1] if field.startswith(("gradient_a", "densityGradient_a", "scalarGradient_a")) else []
        got, want = of("o", field, grid), true[file]
        if flat:             # (the mean gradient around a period is 0; the brute force's is rounding)
            check(f"{label}: no mean of {field} along an axis of one cell", all((got[..., d::3] == 0).all() for d in flat))
            keep = [i for i in range(got.shape[-1]) if i % 3 not in flat]
            got, want = got[..., keep], want[..., keep]
        if want.size:
            off[field] = off_by(got, want)
    check(f"{label}: as the brute force", max(off.values()) < limit, ", ".join(f"{f} {w:.0e}" for f, w in off.items()))


def few():
    print("\n>> D1: few particles")
    for n in (8, 20, 21):
        as_brute_force(f"D1 {n}^3 particles", _engine_boxes.points(f"few {n}"), (16, 16, 16))
    for n in (5, 30):
        as_brute_force(f"D1 {n} particles", at_random(n), (6, 6, 6), pad=0.99 * n ** (1 / 3))
    for grid in ((1, 12, 16), (12, 1, 2), (3, 2, 1), (1, 1, 1)):
        as_brute_force(f"D1 1000 particles on {' x '.join(map(str, grid))} cells", at_random(1000), grid)


def thin():
    print("\n>> D2: a thin box")
    as_brute_force("D2 100 x 100 x 12", at_random(24 ** 3, (100, 100, 12)), (32, 32, 8))
    as_brute_force("D2 12 x 100 x 100", at_random(24 ** 3, (12, 100, 100)), (8, 32, 32))
    as_brute_force("D2 a needle", at_random(3000, (4, 100, 3)), (4, 40, 2), pad=3.9)


def edge():
    print("\n>> D5: a ball of particles at the edge")
    as_brute_force("D5 600 particles", ball(600, (99, 50, 50)), (8, 8, 8), pad=8.4, limit=1e-5)
    grids = {}
    for name, cells in (("in the middle", (0, 0, 0)), ("across the face", (16, 0, 0)), ("across a corner", (16, 16, 16)), ("within a cell of it", (15, 0, 0))):
        options = snapshot("b.hdf5", ball(22 ** 3, 50 + np.array(cells) * 3.125))
        status, said = program("b.hdf5", "o", *options, "--grid", 32, "--exact", "--field", *FILES)
        one_sweep(f"D5 22^3 of them {name}", status, said)
        grids[name] = {f: np.roll(of("o", f, (32,) * 3), [-c for c in cells], (0, 1, 2)) for f in FILES if f != "momentum_a"} if status == 0 else {}
    first = grids.pop("in the middle")
    for name, grid in grids.items():
        off = {f: off_by(grid[f], first[f]) for f in grid}
        check(f"D5 {name}, moved back: the grids of the ball in the middle", len(off) == len(first) > 0 and max(off.values()) < 5e-6, ", ".join(f"{f} {w:.0e}" for f, w in off.items()))


def bad_input():
    print("\n>> D3: a particle that is not for a sweep")
    store = os.path.join(TMP, "store")
    os.makedirs(store)
    for name, what, change in (("no mass", "has the mass 0", ("m", 0.0)), ("a velocity", "has a velocity that is not a number", ("v", np.nan)),
                               ("a place", "lies at (250, 50, 50), more than the box's length outside the box", ("x", (250.0, 50.0, 50.0)))):
        box = _engine_boxes.points("few 24")
        box["m"] = box["m"] + np.arange(len(box["m"]), dtype="f4") % 3
        box[change[0]][77] = change[1]
        options = [*snapshot("b.hdf5", box, scalar=False), "--grid", 32, "--exact", "--field", "density_a", "velocity_a"]
        why = "particle 77 (counted from 0, as they are read) " + what
        for where, more in (("in memory", []), ("on disk", ["--particle-store", store])):
            if more and change[0] == "x":
                continue
            status, said = program("b.hdf5", "o", *options, *more, LAMINA_SWEEP_ONLY="1", LAMINA_PARTICLE_STORE_KEEP_GB="0")
            check(f"D3 {name}, {where}: the reason names the particle", status != 0 and why in said and ("given up: " + why in said) == bool(more), said[-600:])
        status, said = program("b.hdf5", "o", *options)
        check(f"D3 {name}: the run goes another way and says why", f"({why}): the partitioned way instead" in said and "report it" not in said, said[-600:])


def crowd():
    print("\n>> D4: a crowd and little memory")
    box = at_random(64 ** 3, seed=4)
    crowd = np.arange(len(box["x"])) % 4 > 0
    box["x"][crowd] = ball(crowd.sum(), 50.6, 0.2)["x"]
    options = [*snapshot("b.hdf5", box), "--grid", 32, "--exact", "--field", "density_a", "velocity_a"]
    status, said = program("b.hdf5", "free", *options)
    one_sweep("D4 with memory", status, said)
    status, said = program("b.hdf5", "o", *options, LAMINA_MEM_BUDGET_GB="0.13")
    one_sweep("D4 with a budget of 0.13 GB", status, said)
    check("D4 the memory for the densest part is said", "the densest part of the box needs" in said and "expect swapping" in said, said[-1500:])
    off = {f: off_by(of("o", f, (32,) * 3), of("free", f, (32,) * 3)) for f in ("density_a", "velocity_a")}
    check("D4 the same grids", max(off.values()) < 1e-6, str(off))


def dense():
    print("\n>> D6: a cell with most of the particles")
    box = at_random(64 ** 3, seed=6)
    most = np.arange(len(box["x"])) % 3 > 0
    box["x"][most] = box["x"][most] / 4 + 25
    options = [*snapshot("b.hdf5", box), "--exact", "--field", "density_a", "momentum_a", "velocity_a"]
    for n in (4, 32):
        one_sweep(f"D6 grid {n}", *program("b.hdf5", f"n{n}", *options, "--grid", n))
    fine = {f: of("n32", f, (32,) * 3).reshape(4, 8, 4, 8, 4, 8, -1).mean((1, 3, 5)) for f in ("density_a", "momentum_a", "velocity_a")}
    off = {f: np.abs(of("n4", f, (4,) * 3) - fine[f]).max() / np.abs(fine[f]).max() for f in fine}
    check(f"D6 each cell the average of a fine grid's, {fine['density_a'].max():.0f} times the mean density in one", max(off.values()) < 1e-6 and abs(of("n4", "density_a", (4,) * 3).mean() - 1) < 1e-6, str(off))


def disk():
    print("\n>> D8: a disk that fills up")
    options = [*snapshot("b.hdf5", _engine_boxes.points("poisson")), "--grid", 32, "--exact", "--field", "density_a", "velocity_a", "density"]
    program("b.hdf5", "whole", *options)
    out, rescue = os.path.join(TMP, "full"), os.path.join(TMP, "tmp")
    os.makedirs(out), os.makedirs(rescue)
    names = ["o.a_den", "o.a_vel", "o.den", "o.extent.json"]
    for write in (1, 7, 60):
        status, said = program("b.hdf5", "full/o", *options, "--coarse-copies", "16", LAMINA_TEST_WRITE_FAILS=str(write), TMPDIR=rescue)
        there = {f: os.path.join(d, f) for d, _, files in os.walk(rescue) for f in files}
        check(f"D8 full at write {write}: exit 3, the grids are in the rescue folder, whole", status == 3 and sorted(there) == names and said.count(SWEPT) == 1
              and all(open(there[f], "rb").read() == open(os.path.join(TMP, "whole" + f[1:]), "rb").read() for f in names), f"{sorted(there)} {said[-600:]}")
        left = [f for _, _, files in os.walk(out) for f in files if "unfinished" in f or "part" in f or f in names]
        check("D8 ... where the folder is and how to move them is said, nothing half stays behind", "takes no more of the run's files (No space left on device)" in said and "mv '" in said and not left, f"{left} {said[-900:]}")
        shutil.rmtree(rescue), os.makedirs(rescue)
    status, said = program("b.hdf5", "full/o", *options, LAMINA_TEST_WRITE_FAILS="7", TMPDIR=os.path.join(TMP, "none"))
    left = [f for _, _, files in os.walk(out) for f in files if "unfinished" in f or "part" in f or f in names]
    check("D8 no rescue folder either: an error, no second run, no half files", status == 1 and "free some space and start the run again" in said and LEFT not in said and not left, f"{status} {left} {said[-600:]}")


def store():
    print("\n>> D9: a damaged particle store")
    options = [*snapshot("b.hdf5", _engine_boxes.points("poisson"), scalar=False), "--grid", 32, "--exact", "--field", "density_a", "--particle-store", os.path.join(TMP, "store")]
    for damage, what in (("short", "its file is too short"), ("count", "are not those that it wrote there")):
        status, said = program("b.hdf5", "o", *options, LAMINA_TEST_STORE_DAMAGE=damage, LAMINA_PARTICLE_STORE_KEEP_GB="0")
        check(f"D9 {damage}: the run ends, and says what to do", status == 1 and what in said and "in a folder of another disk" in said and LEFT not in said and not files_of("o"), said[-600:])


def windows():
    print("\n>> W: a part of the box")
    grid, part = 32, [((8, 8, 8), (16, 16, 16)), ((24, 0, 20), (16, 32, 8)), ((-5, 27, 30), (10, 10, 10)), ((-32, -32, -32), (96, 96, 96)), ((3, 5, 7), (1, 1, 1)), ((0, 0, 0), (32, 32, 1))]
    fields = list(FILES)

    def region(first, cells, of_grid=grid):
        return ["--grid", *cells, "--region", *[v for d in range(3) for v in (first[d] / of_grid, (first[d] + cells[d]) / of_grid)]]

    for name in ("poisson", "clumps", "few 8", "slab"):
        options = [*snapshot("b.hdf5", _engine_boxes.points(name)), "--exact", "--field", *fields]
        status, said = program("b.hdf5", "whole", *options, "--grid", grid)
        whole = {f: of("whole", f, (grid,) * 3) for f in fields}
        for first, cells in part:
            label = f"W {name}, {' x '.join(map(str, cells))} cells from {first}"
            status, said = program("b.hdf5", "o", *options, *region(first, cells))
            if not one_sweep(label, status, said):
                continue
            pick = np.ix_(*[np.arange(first[d], first[d] + cells[d]) % grid for d in range(3)])
            off = {f: (np.abs(of("o", f, cells) - whole[f][pick]) / np.maximum(np.abs(whole[f][pick]), np.sqrt(np.mean(whole[f] ** 2)))).max() for f in fields}
            check(f"{label}: the whole box's", max(off.values()) < 1e-6, ", ".join(f"{f} {w:.0e}" for f, w in off.items() if w > 0))
            own = np.abs(of("o", "density_a", cells) / whole["density_a"][pick] - 1).max()
            check(f"{label}: each density to its own last digits", own < 2e-6, f"{own:.1e}")

    # deep in: a cell of a window is the average of the cells into which a deeper one cuts it, down to a clump's core
    box = _engine_boxes.points("clumps")
    options = [*snapshot("b.hdf5", box), "--exact", "--field", "density_a", "velocity_a", "scalar_a"]
    near = np.argmax([np.sort(np.linalg.norm(box["x"] - p, axis=1))[40] < 0.2 for p in box["x"][:200]])
    for deep in (2 ** 10, 2 ** 13, 2 ** 16):
        first = np.floor(box["x"][near].astype(float) / 100 * deep).astype(int)
        for tag, cut in (("o", 1), ("fine", 8)):
            status, said = program("b.hdf5", tag, *options, *region(first * cut, (cut,) * 3, deep * cut))
            one_sweep(f"W a cell of 1/{deep} of the box in {cut}^3", status, said)
        off = {f: np.abs(of("fine", f, (8,) * 3).mean((0, 1, 2)) - of("o", f, (1,) * 3)[0, 0, 0]).max() / np.abs(of("o", f, (1,) * 3)).max() for f in ("density_a", "velocity_a", "scalar_a")}
        check(f"W 1/{deep} of the box, density {of('o', 'density_a', (1,) * 3).max():.1e}: the mean of its parts", max(off.values()) < 1e-5, str(off))

    # around a core whose density leaves the calm cells beside it little of the words: a cell in one tetrahedron alone has its slope
    rng = np.random.default_rng(12)
    x = SIDE * rng.random((8000, 3))
    x[:600] = 50 + 0.002 * rng.normal(size=(600, 3))
    box = _engine_boxes.clean(dict(x=x, v=100 * rng.normal(size=x.shape), s=x[:, 0], m=None))
    cells, wide, first = 16, 0.05, 49.975
    status, said = program("b.hdf5", "o", *snapshot("b.hdf5", box, scalar=False), "--exact", "--field", "density_a", "densityGradient_a", "momentum_a",
                           "--grid", cells, "--region-mpc", *[first, first + wide] * 3)
    if one_sweep("W a halo's core", status, said):
        P, V = _std_moments_ref.tetrahedra((box["x"].astype(float) - first) % SIDE, np.ones(len(x)), box["v"].astype(float), np.full(3, SIDE), 5.0)
        P = P * cells / wide
        slope = _ps_moments_ref.slopes(P * wide / cells, V)[:, 0]
        corner = np.stack(np.meshgrid(*[np.arange(cells + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        true = np.full((cells,) * 3 + (3,), np.nan)
        for p, g in zip(P, slope):
            b = np.linalg.solve((p[1:] - p[0]).T, (corner - p[0]).T).T
            within = ((b >= 0).all(1) & (b.sum(1) <= 1)).reshape((cells + 1,) * 3)
            for axis in range(3):
                within = np.logical_and(*(np.take(within, np.arange(cells) + d, axis) for d in (0, 1)))
            true[within] = g
        calm = np.isfinite(true[..., 0])
        size = np.linalg.norm(true[calm], axis=1)
        off = np.linalg.norm(of("o", "densityGradient_a", (cells,) * 3)[calm] - true[calm], axis=1)
        most = of("o", "density_a", (cells,) * 3).max()
        # (a cell in line with the core is what is left of the core's own slopes: a few thousand of a double's last digits of those)
        check(f"W a halo's core, {most:.0e} times the mean: the density's slope in the {calm.sum()} cells that lie in one tetrahedron (some {np.median(size):.1g})",
              calm.sum() > 50 and np.median(off) < 3e-3 and np.quantile(off, 0.99) < 1 and off.max() < 1e-12 * most * cells / wide,
              f"off by {np.median(off):.0e}, in 99% by less than {np.quantile(off, 0.99):.0e}, at most by {off.max():.0e}")

    # a sheet: tetrahedra of a hundred thousand cells across it. Each cell the mean of its layers, and the density's slope their difference
    options = [*snapshot("b.hdf5", _engine_boxes.points("poisson"), scalar=False), "--exact", "--field", "density_a", "velocity_a", "densityGradient_a", "gradient_a"]
    where = ["--region", 0, 1, 0, 1, 0.5, 0.500008]
    seconds = {}
    for layers in (1, 8):
        began = time.time()
        status, said = program("b.hdf5", f"n{layers}", *options, "--grid", 16, 16, layers, *where)
        seconds[layers] = time.time() - began
        one_sweep(f"W a sheet of {layers} layer(s)", status, said)
    check("W ... in no time", max(seconds.values()) < 30, str(seconds))
    cells = (16, 16, 8)
    off = {f: off_by(of("n8", f, cells).mean(2), of("n1", f, (16, 16, 1))[:, :, 0]) for f in ("density_a", "velocity_a", "densityGradient_a", "gradient_a")}
    check("W ... one layer is the mean of eight", max(off["density_a"], off["velocity_a"]) < 1e-6 and max(off.values()) < 5e-3, ", ".join(f"{f} {v:.1e}" for f, v in off.items()))

    for flat in (("--region", 0, 1, 0, 1, 0.5, 0.5), ("--region-mpc", 10, 20, 30, 30, 0, 100)):
        status, said = program("b.hdf5", "o", *snapshot("b.hdf5", box, scalar=False), "--grid", 16, *flat)
        check(f"W {' '.join(map(str, flat))}, without thickness: an error", status == 1 and "must be larger than the left coordinate" in said, said[-400:])

    far = _engine_boxes.points("few 8")
    far["x"][:, 0] = 10000 + far["x"][:, 0] / 100
    _engine_boxes.write(os.path.join(TMP, "b.hdf5"), far)
    for scheme in ((), ("--cic",)):
        status, said = program("b.hdf5", "o", "--input-format", "105", "--periodic", "--box", 10000, 10001, *[0, SIDE] * 2, "--grid", 8, *scheme, "--region", 0.5, 0.5001, 0, 1, 0, 1)
        check(f"W {' '.join(scheme)} a region whose faces are one number at 10,000 Mpc: an error", status == 1 and "does not tell its two faces apart" in said, said[-400:])

    # a small part of many particles, whose rows go along x: no more than those near it are read twice and kept
    box = at_random(64 ** 3, seed=9)
    row = np.argsort(box["x"][:, 0], kind="stable")
    fields = [f for f in FILES if not f.startswith("scalar")]
    os.makedirs(os.path.join(TMP, "store"), exist_ok=True)
    for masses in ("own masses", "one mass"):
        options = [*snapshot("b.hdf5", {k: v[row] if k in ("x", "v", "s") or k == "m" and masses == "own masses" else np.ones_like(v) if k == "m" else v for k, v in box.items()}, scalar=False), "--exact", "--field", *fields]
        program("b.hdf5", "whole", *options, "--grid", 64)
        for first, cells in (((30, 20, 10), (6, 8, 4)), ((-4, 60, 30), (8, 8, 8))):
            status, said = program("b.hdf5", "one", *options, *region(first, cells, 64))
            label = f"W {masses}, {' x '.join(map(str, cells))} of 64^3 cells from {first}"
            kept = re.search(r"the region needs (\S+) of the \S+ particles, those up to \S+ Mpc from it; (\d+)% of the snapshot's rows are read", said)
            if not check(f"{label}: one sweep of the particles near it", status == 0 and SWEPT in said and LEFT not in said and kept and float(kept[1]) < 64 ** 3 / 3 and int(kept[2]) < 90, kept[0] if kept else said[-600:]):
                continue
            pick = np.ix_(*[np.arange(first[d], first[d] + cells[d]) % 64 for d in range(3)])
            off = {f: off_by(of("one", f, cells), of("whole", f, (64,) * 3)[pick]) for f in fields}
            check(f"{label}: the whole box's", max(off.values()) < 1e-6, ", ".join(f"{f} {w:.0e}" for f, w in off.items() if w > 0))
            for name, more in (("on the disk", ["--particle-store", os.path.join(TMP, "store")]), ("'--particle-store off'", ["--particle-store", "off"])):
                status, said = program("b.hdf5", "o", *options, *region(first, cells, 64), *more, LAMINA_PARTICLE_STORE_KEEP_GB="0", OMP_NUM_THREADS="3")
                same = status == 0 and all(open(os.path.join(TMP, f), "rb").read() == open(os.path.join(TMP, "o" + f[3:]), "rb").read() for f in files_of("one"))
                check(f"{label}, {name}: the same bytes", same and ("from the disk" in said) == ("disk" in name), said[-600:] if status else "")

    # the same bytes on other threads, from the disk, in Mpc and in smaller tasks' order; and both passes of '--interlace'
    options = [*snapshot("b.hdf5", _engine_boxes.points("poisson"), scalar=False), "--exact", "--field", *fields]
    where = region((-5, 27, 30), (10, 10, 10))
    program("b.hdf5", "one", *options, *where, OMP_NUM_THREADS="1", LAMINA_SWEEP_TASK="1000")
    others = {"4 threads": (where, dict(OMP_NUM_THREADS="4")), "12 threads": (where, dict(OMP_NUM_THREADS="12")),
              "from the disk": ([*where, "--particle-store", os.path.join(TMP, "store")], dict(LAMINA_PARTICLE_STORE_KEEP_GB="0")),
              "in Mpc": ([*where[:4], "--region-mpc", *[100 * v for v in where[5:]]], {})}
    for name, (more, env) in others.items():
        status, said = program("b.hdf5", "o", *options, *more, **{"LAMINA_SWEEP_TASK": "1000", **env})
        same = status == 0 and all(open(os.path.join(TMP, f), "rb").read() == open(os.path.join(TMP, "o" + f[3:]), "rb").read() for f in files_of("one"))
        check(f"W {name}: the same bytes", SWEPT in said and LEFT not in said and same and ("its particles from the disk" in said) == ("disk" in name), said[-600:] if status else "")
    status, said = program("b.hdf5", "o", *options, *where, "--interlace")
    one_sweep("W '--interlace'", status, said)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--only", nargs="*", help="these parts alone: " + " ".join(p.__name__ for p in PARTS))
    if DOUBLE:
        print("SKIP: the sweep is of the single-precision build")
        return
    args = ap.parse_args()
    if not args.no_build:
        subprocess.run([*make_cmd(), "DTFE"], check=True, stdout=subprocess.DEVNULL)
    require(binary("DTFE"))
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n Standard DTFE at the limits of its sweep\n" + "=" * 60)
    for part in PARTS:
        if not args.only or part.__name__ in args.only:
            part()
    if failed:
        sys.exit(f"\n   {failed} check(s) failed")
    print("\n   all passed")


PARTS = (few, thin, bad_input, crowd, edge, dense, disk, store, windows)

if __name__ == "__main__":
    main()
