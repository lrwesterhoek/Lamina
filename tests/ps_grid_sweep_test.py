#!/usr/bin/env python3
"""PS-DTFE's exact averages in one sweep of the box (src/dtfe/ps_grid_sweep.cc) on folded waves, against stored grids
(tests/golden/grids/ps_grid_sweep_test.npz: _grids.py) that the partitioned run made (LAMINA_PS_SWEEP=0). (ps_fields_test.py has the brute
force.) Checks of what goes in partitions stay as long as there are any.
  G1  the same grids, density, velocity, streams, hidden streams, fold flag and fold classes; a cube, a slab, the
      vertices' masses or not
  G2  the same bytes with other threads and with the grids in memory; the same to rounding with few planes at a time
  G3  when a run takes it by itself: any number of cells a particle, no partitions asked for, LAMINA_PS_SWEEP; and
      what the log says where it does not
  G4  runs that it cannot make go in partitions: over the memory budget (which it says), particles that fill no periodic box;
      an earlier run's checkpoint and '--resume'
  G5  '--list-outputs' and '--auto-tune-report'
  G6  what the sweep has to leave to the partitions or do as they do: '--particle-fraction' where it gives up, before it starts and on
      its way, with '--interlace' and with the grids in memory; '--redshift-cone',
      '--ps-cell-streams', velocities of any size, the velocity alone, a velocity that is no number, the report of a run that does not fit
  G8  the same for the gradient, divergence, shear and vorticity, with the averages of the streams' own and the mass flux
  G9  the same for a part of the grid ('--grid-window'), with the particles in memory or on disk; a deep zoom, whose window lies inside
      single tetrahedra
  G10 the same bytes where partitions are tessellated again at the box's end, and with the particles on disk, at once or in rounds;
      with more threads than partitions;
      the plan from a header alone: 625^3 particles on 1024^3 cells fit in 38.4 GB, two fields and six; where neither way fits
  G11 a whole box whose planes all fit is made in one ring: no more faces cut than in partitions, no tessellation kept or made twice
  G12 a small disk: a sweep given up on its way leaves it to the partitions' own particles; particles that would not fit beside its output
      files go to memory
  G13 a hole in the initial positions with a tetrahedron across it that reaches far past its partition
  G14 a run whose sweep of the cell centres is given up says so in the short log, why, and what the fields without '_a' hold instead
  G15 the plan has the room for the blocks that 8 threads deposit on a fine grid
  G7  any other option with it: the same end and the same files as in partitions
Usage: tests/ps_grid_sweep_test.py [--no-build] [--binary PS-DTFE] [--write [KEY ...]] (--write: with a program that has partitions)"""

import argparse
import os
import shutil
import subprocess
import sys

import h5py
import numpy as np

import _engine_boxes
from _grids import Stored, close
from ps_test_helpers import DOUBLE, binary, make_cmd, require, run

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "ps_grid_sweep_test")
BOX = 100.
SWEEP = "the exact averages in one sweep of the box"
PARTS = {"a_den": 1, "a_streams": 1, "a_vel": 3, "a_velGrad": 9, "a_velGradStreams": 9, "a_velDiv": 1, "a_velDivStreams": 1, "a_velShear": 5, "a_velShearStreams": 5,
         "a_velVort": 3, "a_velVortStreams": 3, "a_massFluxDiv": 1, "a_hidden_streams": 1, "caustic": 1, "causticClass": 1}
FLAGS = ("a_hidden_streams", "caustic", "causticClass")
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def limits(name):
    """A cell's largest difference from the stored grid and the rms: over the density or the stream count itself, or the field's rms. (A stored
    number is off by 5e-7 of itself, or 4e-6 of the rms)"""
    if name in FLAGS:
        return "count", 0, 0
    if name in ("a_den", "a_streams"):
        return "own", 1e-5, 3e-6
    if name == "a_vel":
        return "rms", 1.5e-5, 6e-6
    return "rms", 1e-3, 1e-4 if name.startswith("a_velVort") else 2e-5          # (differences of the sums over two faces; a flow of waves has little vorticity)


def wide(name):
    """... in a window of far finer cells than the tetrahedra: the rounding of one is that of all its cells"""
    return limits(name) if name in FLAGS else (limits(name)[0], 1e-4, 1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--binary", default=None)
    ap.add_argument("--write", nargs="*")
    args = ap.parse_args()
    if DOUBLE:
        print("SKIP: the sweep is of the single-precision build")
        return
    ps = args.binary or binary("PS-DTFE")
    if not args.no_build and not args.binary:
        subprocess.run(make_cmd(), check=True, stdout=subprocess.DEVNULL)
    require(ps)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n PS-DTFE: the exact averages in one sweep of the box\n" + "=" * 60)

    def snapshot(name, *options):
        path = os.path.join(TMP, name + ".hdf5")
        run([sys.executable, os.path.join(HERE, "generate_ps_test_data.py"), "--out", path, "--box", str(BOX), *map(str, options)], echo=None, quiet=True)
        return path

    def program(snap, tag, *options, sweep=None, exact=True, periodic=True, before=(), out=None, timeout=None, **env):
        """The run's files by their endings (bytes), and what it printed. 'before': the command that starts it; 'out': its output folder there."""
        for file in os.listdir(TMP):
            if file.startswith(tag + ".") and os.path.isfile(os.path.join(TMP, file)):
                os.unlink(os.path.join(TMP, file))
        env = {**os.environ, **env}
        env.pop("LAMINA_PS_SWEEP", None)
        if sweep is not None:
            env["LAMINA_PS_SWEEP"] = str(sweep)
        try:
            p = subprocess.run([*before, os.path.abspath(ps), snap, os.path.join(out or TMP, tag), "--input-format", "105", "--mpc-unit", "1", *(["--exact"] if exact else []),
                                *(["--periodic"] if periodic else []), *map(str, options)], capture_output=True, text=True, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {}, f"no end in {timeout} s"
        files = {}
        for file in sorted(os.listdir(TMP)):
            if file.startswith(tag + ".") and os.path.isfile(os.path.join(TMP, file)):
                with open(os.path.join(TMP, file), "rb") as f:
                    files[file[len(tag):]] = f.read()
        text = p.stdout + p.stderr
        if p.returncode:
            print("\n".join("      | " + line for line in text.splitlines()[-12:]))
        return files, text

    def alike(label, sweep, parts):   # (the cells' sides are numbers of a float here: others move the box's seam by its rounding, in both)
        """The same files; the numbers to rounding (over the density itself, or the velocity's rms), the counts and the flags cell by cell."""
        (a, said), (b, _) = sweep, parts
        if SWEEP not in said or a.keys() != b.keys() or not a:
            return check(label, False, f"{SWEEP in said} {sorted(a)} {sorted(b)}")
        ok, told = True, []
        for end in a:
            if end.endswith(".json"):
                ok = ok and a[end] == b[end]
                continue
            x, y = (np.frombuffer(f[end], np.float32).astype(float) for f in (a, b))
            if x.size != y.size:
                return check(label, False, f"{end} has {x.size} numbers for {y.size}")
            if end in (".a_den", ".a_streams"):
                off, limit = np.abs(x / y - 1).max(), 1e-6
            elif end == ".a_vel":
                off, limit = np.abs(x - y).max() / np.sqrt((y ** 2).mean()), 1e-5
            elif end.startswith((".a_vel", ".a_massFlux")):
                off, limit = np.abs(x - y).max() / np.sqrt((y ** 2).mean()), 1e-3        # (differences of the sums over two faces)
                ok = ok and np.sqrt(((x - y) ** 2).mean() / (y ** 2).mean()) < (1e-4 if end.startswith(".a_velVort") else 1e-5)   # (a flow of waves has little vorticity)
            else:
                off, limit = (x != y).sum(), 0        # hidden streams, the fold flag and class
            ok = ok and off <= limit
            told.append(f"{end} {off:.1e}" if limit else f"{end} {off} of {y.size} ({(y != 0).sum()} set)")
        check(label, ok, ", ".join(told))

    stored = Stored("ps_grid_sweep_test", args.write)

    def grids(files, shape):
        """The run's grids by their files' endings, [x][y][z][part]"""
        out = {}
        for name in PARTS.keys() & {end[1:] for end in files}:
            a = np.frombuffer(files["." + name], "<f4")
            out[name] = a.reshape(*shape, PARTS[name]) if a.size == np.prod(shape) * PARTS[name] else a
        return out

    def as_stored(label, made, key, snap, *options, shape, planes=(0,), only=None, limits=limits, **sums):
        """A sweep's grids against the partitioned run's that are stored under a key (the sums of all planes, and some whole)"""
        files, said = made
        if stored.writing(key):
            old, how = program(snap, "old", *options, sweep=0)
            if SWEEP in how or not old:
                return check(label, False, "this program makes nothing in partitions")
            stored.keep(key, grids(old, shape), 0, planes, ("a_den", "a_streams", *FLAGS), PARTS)
        why = stored.missing(key) or ("" if SWEEP in said else "not in one sweep")
        check(label, *((False, why) if why else stored.hold(key, grids(files, shape), limits, only, **sums)))

    waves = str(_engine_boxes.write(os.path.join(TMP, "waves.hdf5"), _engine_boxes.sheet("folds")))
    both = ("--field", "density_a", "velocity_a")
    whole = {}
    for tag, options, shape in (("cube", ("--grid", 40, *both), (40, 40, 40)),
                                ("slab", ("--grid", 50, 32, 16, *both, "--ps-caustics"), (50, 32, 16)),
                                ("mass", ("--grid", 32, "--field", "density_a", "--ps-vertex-mass", "--ps-caustics"), (32, 32, 32))):
        whole[tag] = program(waves, "g1", *options, sweep=1)
        as_stored(f"G1 {' '.join(map(str, options))}", whole[tag], tag, waves, *options, shape=shape, planes=(0, 19))
        alike("G1 ... 24 planes at a time", program(waves, "g1", *options, sweep=1, LAMINA_STACK_PLANES="24"), whole[tag])

    slab = ("--grid", 50, 32, 16, *both, "--ps-caustics")
    for label, env in (("1 thread", {"OMP_NUM_THREADS": "1", "LAMINA_THREADS": "1"}), ("3 threads", {"OMP_NUM_THREADS": "3", "LAMINA_THREADS": "3"}),
                       ("the grids in memory", {"LAMINA_SWEEP_WRITE": "0"})):
        files, said = program(waves, "g2", *slab, sweep=1, **env)
        check(f"G2 the same bytes with {label}", SWEEP in said and files == whole["slab"][0])
    few = program(waves, "g2", *slab, sweep=1, LAMINA_STACK_PLANES="16")
    alike("G2 16 planes at a time", few, whole["slab"])
    check("G2 ... which it says", "16 of 50 x planes in memory" in few[1])

    # the gradients, from the sums over the cells' faces, with what a run writes beside them
    six = (*both, "gradient_a", "divergence_a", "shear_a", "vorticity_a")
    folds = ("--grid", 50, 32, 16, *six, "--ps-caustics", "--ps-vertex-mass")
    for key, options, shape in (("six slab", folds, (50, 32, 16)), ("six", ("--grid", 40, *six), (40, 40, 40)), ("no stream average", ("--grid", 20, 40, 25, *six, "--ps-no-stream-average"), (20, 40, 25)),
                                ("divergence", ("--grid", 32, "--field", "density_a", "divergence_a"), (32, 32, 32)), ("no mass flux", ("--grid", 32, "--field", "divergence_a", "--ps-no-mass-flux"), (32, 32, 32)),
                                ("no diagnostics", ("--grid", 32, "--field", "shear_a", "vorticity_a", "--ps-no-diagnostics"), (32, 32, 32)), ("coarse", ("--grid", 10, "--field", "gradient_a"), (10, 10, 10))):
        files, said = program(waves, "g8", *options, sweep=1)
        as_stored(f"G8 {' '.join(map(str, options))}", (files, said), key, waves, *options, shape=shape)
        alike("G8 ... 32 planes at a time", program(waves, "g8", *options, sweep=1, LAMINA_STACK_PLANES="32"), (files, said))
        if options is folds:
            whole["folds"] = files, said
    for label, env in (("1 thread", {"OMP_NUM_THREADS": "1", "LAMINA_THREADS": "1"}), ("3 threads", {"OMP_NUM_THREADS": "3", "LAMINA_THREADS": "3"}),
                       ("the grids in memory", {"LAMINA_SWEEP_WRITE": "0"})):
        files, said = program(waves, "g8", *folds, sweep=1, **env)
        check(f"G8 the same bytes with {label}", SWEEP in said and files == whole["folds"][0])
    within = ("sh", "-c", 'ulimit -v 8000000 2>/dev/null; exec "$@"', "sh")           # (a block that finds no room halves its tetrahedra for ever)
    few = {n: program(waves, "g8", *folds, sweep=1, before=within, timeout=120, LAMINA_STACK_PLANES=str(n)) for n in (16, 17, 24)}
    alike("G8 24 planes at a time", few[24], whole["folds"])
    check("G8 ... the fewest with gradients, where 16 or 17 are asked for", all("24 of 50 x planes in memory" in said and files == few[24][0] for files, said in few.values()))

    # part of the grid
    for grid, window, shape in ((40, (0, 50, 0, 50, 0, 50), (20, 20, 20)), (32, (75, 125, 25, 100, 50, 150), (16, 24, 32)), (64, (31, 32, 0, 100, 60, 61), (2, 64, 2))):
        options = ("--grid", grid, *six, "--ps-caustics", "--grid-window", *window)
        as_stored(f"G9 --grid {grid} --grid-window {' '.join(map(str, window))}", program(waves, "g9", *options), f"window {grid}", waves, *options, shape=shape)
    # ... narrow along each axis, in a box that moves little: most partitions stay clear of it
    calm = str(_engine_boxes.write(os.path.join(TMP, "calm.hdf5"), _engine_boxes.sheet("folds", 48, size=0.05)))
    store = os.path.join(TMP, "store")
    os.makedirs(store)
    for window, shape in (((0, 100, 60, 66, 0, 100), (32, 3, 32)), ((0, 100, 0, 100, 60, 66), (32, 32, 3)), ((60, 66, 0, 100, 0, 100), (3, 32, 32)), ((0, 100, 88, 94, 20, 26), (32, 3, 3))):
        options = ("--grid", 32, "--field", "density_a", "--ps-no-diagnostics", "--grid-window", *window)
        for label, more in (("in memory", ()), ("on disk", ("--particle-store", store))):
            as_stored(f"G9 --grid-window {' '.join(map(str, window))}, the particles {label}",
                      program(calm, "g9", *options, *more, LAMINA_STACK_PARTITIONS="6", LAMINA_PARTICLE_STORE_KEEP_GB="0"), f"calm {shape}", calm, *options, shape=shape)

    # ... 128 x 128 x 1 cells of 16384^3: a tetrahedron spans a thousand cells a side and more, of which the window's are a few
    options = ("--grid", 16384, "--field", "density_a", "velocity_a", "--ps-vertex-mass", "--grid-window", *(f"{100 * c / 16384 + 0.001}" for c in (8000, 8127, 3000, 3127, 12000, 12000.5)))
    as_stored("G9 a deep zoom: 128 x 128 x 1 cells of 16384^3", program(waves, "g9", *options, before=within, timeout=120), "deep zoom", waves, *options, shape=(128, 128, 1), planes=(0, 60, 127),
              limits=wide, own_sums=1e-4)

    # little memory: what the box's end needs of its beginning is tessellated again; the particles from the disk, a partition's at a time
    options = ("--grid", 40, *both, "gradient_a", "--ps-caustics")
    planes = {"LAMINA_STACK_PLANES": "40"}
    tight = {**planes, "LAMINA_RAM_GB": "64", "LAMINA_MEM_BUDGET_GB": "0.01"}
    first, said = program(waves, "g10", *options, sweep=1, **planes)
    twice = lambda text: int(text.split(" partitions tessellated twice")[0].split()[-1]) if " partitions tessellated twice" in text else -1
    check("G10 with room no partition is tessellated twice", SWEEP in said and twice(said) == 0 and ".a_velGrad" in first, f"{twice(said)}")
    files, said = program(waves, "g10", *options, sweep=1, **tight)
    check("G10 the same bytes with partitions tessellated twice", SWEEP in said and twice(said) > 0 and files == first, f"{twice(said)} of them")
    for label, env in (("at once", planes), ("and tessellated twice", tight), ("in rounds, 1 thread", {**tight, "LAMINA_PARTICLE_STORE_GB": "0.0006", "OMP_NUM_THREADS": "1", "LAMINA_THREADS": "1"})):
        files, said = program(waves, "g10", *options, "--particle-store", store, sweep=1, LAMINA_PARTICLE_STORE_KEEP_GB="0", **env)
        rounds = " ".join(said.split()).count("particle copies of")
        check(f"G10 the same bytes with the particles on disk, {label}", SWEEP in said and files == first and "particle store" in said and (twice(said) > 0) == (env is not planes)
              and (rounds > 1) == ("rounds" in label) and not os.listdir(store), f"{twice(said)} tessellated twice, {rounds} rounds")
    # ... with more threads than the 8 partitions: the box's end does not ask for one that is still in the making
    many = {**planes, "OMP_NUM_THREADS": "12", "LAMINA_THREADS": "12"}
    for label, more in (("in memory", ()), ("on disk", ("--particle-store", store))):
        runs = [program(waves, "g10", *options, *more, sweep=1, LAMINA_PARTICLE_STORE_KEEP_GB="0", **many) for _ in range(4)]
        check(f"G10 12 threads, the particles {label}: the same bytes, none tessellated twice", all(SWEEP in said and files == first and twice(said) == 0 for files, said in runs)
              and not os.listdir(store), " ".join(str(twice(said)) for _, said in runs))
    four = {**planes, "OMP_NUM_THREADS": "4", "LAMINA_THREADS": "4"}
    other = [k for k in range(1, 11) if program(waves, "g10", *options, sweep=1, LAMINA_TEST_LATE_TASK=str(k), **four)[0] != first]
    check("G10 the same bytes whichever of the first ten tasks ends last", not other, f"others when late: {other}" if other else "")
    files, said = program(waves, "g10", *options, "--particle-store", store, LAMINA_PARTICLE_STORE_KEEP_GB="0")
    check("G10 a run that names a store takes the sweep, with the bytes of the one in memory", SWEEP in said and "particle store" in said and ".a_den" in files
          and files == program(waves, "g10", *options)[0])

    header = os.path.join(TMP, "header.hdf5")           # the header of 625^3 particles, no data
    with h5py.File(header, "w") as f:
        h, n = f.create_group("Header").attrs, 625 ** 3
        h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, n, 0, 0, 0, 0], np.int64)
        h.update({"MassTable": np.array([0, 1., 0, 0, 0, 0]), "BoxSize": 500., "Redshift": 0., "Time": 1., "HubbleParam": .7, "Omega0": .3, "OmegaLambda": .7, "NumFilesPerSnapshot": 1})
        g = f.create_group("PartType1")
        for key in ("Coordinates", "Velocities", "InitialCoordinates"):
            g.create_dataset(key, (n, 3), "f4", chunks=(1 << 20, 3))
        g.create_dataset("ParticleIDs", (n,), "u8", chunks=(1 << 20,))
    for fields in (both, six):
        _, said = program(header, "g10", "--grid", 1024, *fields, "--ps-vertex-mass", "--auto-tune-report", "--auto-tune-plan", LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="38.4",
                          OMP_NUM_THREADS="6", LAMINA_THREADS="6")
        told = [line for line in said.splitlines() if line.startswith("AUTO-TUNE-REPORT")]
        check(f"G10 625^3 particles on 1024^3 cells in 38.4 GB, {len(fields) - 1} fields", len(told) == 1 and "planes_gb=" in told[0] and "over_budget=0" in told[0], str(told))
    _, said = program(header, "g10", "--grid", 1024, *six, "--particle-store", "off", "--auto-tune-report", "--auto-tune-plan", LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="24")
    told = [line for line in said.splitlines() if line.startswith("AUTO-TUNE-REPORT")]
    check("G10 over the budget both ways: the one that needs less, with a warning", len(told) == 1 and "planes_gb=" in told[0] and "over_budget=1" in told[0]
          and "In partitions it would need" in " ".join(said.split()), str(told))


    # the whole box in one ring
    options = ("--grid", 64, *both, "gradient_a", "--ps-caustics")
    cut = lambda text: int(text.split(" faces cut (")[0].split()[-1]) if " faces cut (" in text else 0
    ring = program(calm, "g11", *options, LAMINA_CPU_PROFILE="1")
    turn = program(calm, "g11", *options, LAMINA_CPU_PROFILE="1", LAMINA_STACK_PLANES="64")
    as_stored("G11 every plane in one ring", ring, "ring", calm, *options, shape=(64, 64, 64), own_sums=3e-7)      # (all but 100 of its cells hold one stream)
    check("G11 ... the same bytes as with a ring that goes round", ring[0] == turn[0] and SWEEP in turn[1])
    check("G11 ... blocks across the box's end are cut once, nothing is kept for it", 0 < cut(ring[1]) < 0.97 * cut(turn[1]) and "and 0 GB for what the box's end needs" in ring[1]
          and "64 of 64 x planes in memory" in ring[1], f"{cut(ring[1])} faces, {cut(turn[1])} in a ring that goes round")

    lattice = snapshot("lattice", "--n", 20, "--crossed-waves", "--jitter-frac", 0)
    WHY = "not in one sweep of the box ("
    os.makedirs(os.path.join(TMP, "cache"))
    for grid, options, sweep, taken, why in ((40, both, None, True, ""), (16, both, None, True, ""), (16, both, 0, False, "LAMINA_PS_SWEEP=0"), (40, (*both, "gradient_a"), None, True, ""),
                                             (40, (*both, "--scratch-dir", TMP), None, True, ""), (40, (*both, "dispersion_a"), None, True, ""),
                                             (40, (*both, "gradient_a", "--per-tet-gradient"), None, False, "option"), (40, (*both, "--ps-flat-tets"), None, False, "--ps-flat-tets"),
                                             (40, (*both, "--tessellation-cache", os.path.join(TMP, "cache")), None, True, ""),
                                             (40, (*both, "--partition", 2, 2, 2), None, False, "--partition"), (40, (*both, "--max-concurrent", 2), None, False, "--max-concurrent"),
                                             (40, (*both, "--grid-window", 0, 50, 0, 50, 0, 50), None, True, ""), (40, (*both, "--ps-diagnostics"), None, False, "tetTouch"),
                                             (40, (*both, "--ps-tet-touch"), None, False, "tetTouch"), (40, (*both, "--ps-diagnostics", "--ps-no-diagnostics"), None, True, ""), (40, (*both, "--ps-elements", "lattice-linear"), None, False, "")):
        files, said = program(lattice if "--ps-elements" in options else waves, "g3", "--grid", grid, *options, sweep=sweep)
        told = said.split(WHY)[1].split("): in partitions")[0] if WHY in said else ""
        check(f"G3 {'one sweep' if taken else 'not the sweep'}: {grid}^3 {' '.join(map(str, options[1:]))}{'' if sweep is None else f', LAMINA_PS_SWEEP={sweep}'}",
              ".a_den" in files and (SWEEP in said) == taken and bool(told) == bool(why) and why in told and (".tetTouch" in files) == (why == "tetTouch"), told)

    files, said = program(waves, "g4", "--grid", 40, *both, LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="0.01")
    parts, _ = program(waves, "g4", "--grid", 40, *both, sweep=0, LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="0.01")
    check("G4 over the memory budget: in partitions, as if never tried", "not in one sweep of the box (it would take" in said and SWEEP not in said and files == parts and ".a_den" in files)
    files, said = program(waves, "g4", "--grid", 40, *both, sweep=1, periodic=False)
    check("G4 not periodic: in partitions", SWEEP not in said and ".a_den" in files)

    old = os.path.join(TMP, "g4.runlog.checkpoint")
    for options, stays in (((), False), (("--resume",), True)):         # (an earlier run's, of the same outputs)
        os.makedirs(old, exist_ok=True)
        open(os.path.join(old, "checkpoint"), "w").close()
        files, said = program(waves, "g4", "--grid", 40, *both, *options)
        check(f"G4 a stopped run's checkpoint {'with --resume: not the sweep' if stays else 'goes with the new files of a sweep'}",
              os.path.isdir(old) == stays and (SWEEP in said) != stays and (".a_den" in files) != stays)
    shutil.rmtree(old)
    files, said = program(waves, "g4", "--grid", 40, *both, "--resume")
    check("G4 '--resume' after a stopped sweep says that it has no checkpoint", not files and "nothing to resume" in said and "one sweep" in " ".join(said.split()))

    _, plan = program(waves, "g5", "--grid", 40, *both, "--ps-caustics", "--list-outputs")
    listed = {line.split()[2] for line in plan.splitlines() if line.startswith("OUTPUT-PLAN ")}
    files, said = program(waves, "g5", "--grid", 40, *both, "--ps-caustics")
    check("G5 the files are the listed ones", SWEEP in said and set(files) == listed, f"{sorted(files)}{'' if set(files) == listed else ' ' + str(sorted(listed))}")
    files, said = program(waves, "g5", "--grid", 40, *both, "--auto-tune-report")
    check("G5 --auto-tune-report: one line, no files", said.count("AUTO-TUNE-REPORT partition=") == 1 and "planes_gb=" in said and not files)

    small = dict(LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="0.01")
    files, said = program(waves, "g6", "--grid", 40, *both, "--particle-fraction", 0.5, "--seed", 5, **small)
    parts, other = program(waves, "g6", "--grid", 40, *both, "--particle-fraction", 0.5, "--seed", 5, sweep=0, **small)
    check("G6 --particle-fraction, over the budget: the particles drawn once", "not in one sweep of the box" in said and said.count("random subsample of the data") == 1
          and files == parts and ".a_den" in files, f"{said.count('random subsample of the data')} draws")
    # a sweep given up on its way: tessellations that may hold no more than some hundred points
    given_up = dict(LAMINA_TEST_PARTITION_POINTS="400")
    options = ("--grid", 24, *both, "--particle-fraction", 0.5, "--seed", 5)
    as_stored("G6 --particle-fraction in one sweep", program(waves, "g6", *options), "fraction", waves, *options, shape=(24, 24, 24))
    hollow = os.path.join(TMP, "hollow.hdf5")         # a hole wider than the padding of the first try
    shutil.copy(snapshot("h32", "--n", 32, "--crossed-waves", "--jitter-frac", 0.05), hollow)
    with h5py.File(hollow, "a") as f:
        keep = (np.abs(f["PartType1/InitialCoordinates"][:] - [62., 30., 30.]) > 6.5 * BOX / 32).any(1)
        for key in list(f["PartType1"]):
            value = f["PartType1/" + key][:][keep]
            del f["PartType1/" + key]
            f["PartType1/" + key] = value
        for key in ("NumPart_ThisFile", "NumPart_Total"):
            f["Header"].attrs[key] = np.array([0, keep.sum(), 0, 0, 0, 0])
    for more in (("--particle-fraction", 0.5, "--seed", 5), ("--particle-fraction", 0.5, "--seed", 5, "--interlace")):
        (files, said), (parts, other) = (program(hollow, "g6", "--grid", 32, "--field", "density_a", *more, sweep=s, **given_up) for s in (1, 0))
        drawn = [t.count("random subsample of the data") for t in (said, other)]
        check(f"G6 given up during the sweep, {' '.join(map(str, more))}: the same particles", "points in one partition): in partitions instead" in said and drawn[0] == drawn[1]
              and files == parts and ".a_den" in files, f"drawn {drawn[0]} times, {drawn[1]} in partitions")
    for write in ("1", "0"):
        (files, said), (parts, _) = (program(hollow, "g6", "--grid", 32, "--field", "velocity_a", sweep=s, LAMINA_SWEEP_WRITE=write, **given_up) for s in (1, 0))
        check(f"G6 ... the velocity alone, {'straight to files' if write == '1' else 'the grids in memory'}: the bytes of the partitions",
              "points in one partition): in partitions instead" in said and files == parts and ".a_vel" in files)
    alike("G6 ... a hole wider than the padding of the first try: the grids of the partitions", *(program(hollow, "g6", "--grid", 32, *both, "gradient_a", "--ps-caustics", sweep=s) for s in (None, 0)))
    # a ball of 3.9 spacings without particles but one at its lower end and three at the upper one: their tetrahedron reaches 5.3 spacings
    # past its partition, where the planes foreseen end at a cell of the particles' own grid (hence 16 partitions a side)
    step = BOX / 32
    ball = os.path.join(TMP, "ball.hdf5")
    shutil.copy(snapshot("still", "--n", 32, "--crossed-waves", "--amplitude-factor", 0.0005, "--jitter-frac", 0.05), ball)
    with h5py.File(ball, "a") as f:
        kind = f["PartType1"]
        start = kind["InitialCoordinates"][:]
        middle = np.array([32.5925 - 1.7 * step, 40.7, 60.3])
        inside = np.flatnonzero(((start - middle) ** 2).sum(1) < (3.9 * step) ** 2)
        ends = [[-3.6, 0, 0]] + [[3.6, 0.5 * np.cos(a), 0.5 * np.sin(a)] for a in (0.1, 2.2, 4.3)]
        moved = (middle + step * np.array(ends) - start[inside[:4]]).astype(np.float32)
        for key in ("InitialCoordinates", "Coordinates"):
            value = kind[key][:]
            value[inside[:4]] += moved
            kind[key][...] = value
        for key in list(kind):
            value = np.delete(kind[key][:], inside[4:], 0)
            del kind[key]
            kind[key] = value
        for key in ("NumPart_ThisFile", "NumPart_Total"):
            f["Header"].attrs[key] = np.array([0, len(value), 0, 0, 0, 0])
    options = ("--grid", 1010, 16, 16, "--field", "density_a")
    whole_ball = [program(ball, "g13", *options, sweep=s, LAMINA_STACK_PLANES="48", LAMINA_STACK_PARTITIONS="16") for s in (None, 0)]
    for window in ((16.2, 16.8, 40.4, 41, 60, 60.6), (20, 116.7, 40.4, 41, 60, 60.6)):         # (a window that one end of it lies in)
        options = ("--grid", 1010, "--field", "density_a", "--grid-window", *window)
        made = program(ball, "g13", *options, LAMINA_STACK_PLANES="48", LAMINA_STACK_PARTITIONS="16")
        nx = len(made[0].get(".a_den", b"")) // (4 * 7 * 7)
        as_stored(f"G13 ... --grid-window {' '.join(map(str, window))}: found all the same", made, f"ball {window[0]}", ball, *options, shape=(nx, 7, 7), limits=wide, own_sums=1e-4)
    mine, theirs = ({k: np.frombuffer(files["." + k], np.float32).reshape(1010, 16, 16) for k in ("a_den", "a_streams") if "." + k in files} for files, _ in whole_ball)
    check("G13 the whole box: the grids of the partitions", *((False, "it leaves the sweep") if SWEEP not in whole_ball[0][1] else close(theirs, mine, wide)))

    # a disk of its own for the particles (and the outputs): a small tmpfs in a namespace of the run's own, where the system gives one
    disk = os.path.join(TMP, "disk")
    os.makedirs(disk)
    def small_disk(kilobytes):
        return ("unshare", "-rm", "sh", "-c", f'mount -t tmpfs -o size={kilobytes}k none "$0" && {{ "$@"; code=$?; cp "$0"/g12.* "{TMP}" 2>/dev/null; exit $code; }}', disk)
    if shutil.which("unshare") is None or subprocess.run([*small_disk(1000), "true"], capture_output=True).returncode:
        print("   SKIP  G12 (no file system of its own here)")
    else:
        env = dict(LAMINA_PARTICLE_STORE_KEEP_GB="0", LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="0.05")
        options = ("--grid", 32, "--field", "density_a", "--particle-store", disk)
        parts, _ = program(hollow, "g12", *options, sweep=0, before=small_disk(3500), **env, **given_up)
        for size in (1400, 2000, 3500):
            files, said = program(hollow, "g12", *options, sweep=1, before=small_disk(size), **env, **given_up)
            check(f"G12 given up during the sweep, on a disk of {size} kB: the bytes of the partitions", "points in one partition): in partitions instead" in said and files == parts and ".a_den" in files)
        filled, options = os.path.join(TMP, "h32.hdf5"), ("--grid", 48, *both, "--particle-store", disk)       # (2.5 MB of files)
        held, _ = program(filled, "g12", "--grid", 48, *both, sweep=1, LAMINA_RAM_GB="64")
        files, said = program(filled, "g12", *options, sweep=1, before=small_disk(2900), out=disk, **env)
        check("G12 no room for the particles beside the output files: in memory after all, the same bytes", "beside the output files" in said and "read into memory after all" in " ".join(said.split())
              and SWEEP in said and files == held and ".a_den" in files)

    cone = ("--redshift-cone", 0, 50, 0, 90, 0, 90, "--cone-origin", 0, 0, 0)
    (files, said), (parts, other) = (program(waves, "g6", "--grid", 40, *both, *cone, sweep=s) for s in (None, 0))
    check("G6 --redshift-cone is refused as ever", not files and not parts and "redshift cone" in said and "redshift cone" in other)
    # each cell's streams: the partitions' (whose tetrahedra are those of CGAL), but for the pieces that are rounding
    streams = ("--grid", 40, *both, "--ps-cell-streams", 5)
    (files, said), (parts, _), (without, _) = (program(waves, "g6", *o, sweep=s) for o, s in ((streams, None), (streams, 0), (streams[:-2], None)))
    check("G6 --ps-cell-streams: the other files as without it", SWEEP in said and bool(without) and all(files.get(k) == without[k] for k in without))

    def heavy(of):                                       # the number of a cell's streams that cover a millionth of it, and those, by their masses
        kept = np.minimum(np.frombuffer(of[".a_stream_n"], "<u4").astype(int), 5)
        cell, rows = np.repeat(np.arange(kept.size), kept), np.frombuffer(of[".a_stream_rec"], "<f4").reshape(-1, 5).astype(float)
        good = rows[:, 1] > 1e-6
        rows, cell = rows[good], cell[good]
        # (each column sorted within its cell: streams of equal mass may change places)
        return np.bincount(cell, minlength=kept.size), np.stack([rows[np.lexsort((rows[:, k], cell)), k] for k in range(5)], axis=1), kept
    (many, rows, kept), (other, more, _) = heavy(files), heavy(parts)
    worst = np.abs(rows - more).max(axis=0) / np.sqrt((more ** 2).mean(axis=0)) if np.array_equal(many, other) else [np.inf]
    check("G6 ... each cell has the streams of a run in partitions, up to the fifth", files.keys() == parts.keys() and np.array_equal(many, other) and (kept == 5).any() and max(worst) < 1e-4,
          f"{len(rows)} and {len(more)} streams, differences of {', '.join(f'{w:.1e}' for w in worst)} of the rms")
    for how, options, more in (("on 1 thread", (), {"OMP_NUM_THREADS": "1"}), ("on 12", (), {"OMP_NUM_THREADS": "12", "LAMINA_RAM_GB": "64", "LAMINA_FREE_GB": "64"}),
                               ("the particles on disk", ("--particle-store", TMP), {"LAMINA_PARTICLE_STORE_KEEP_GB": "0"})):
        again, said = program(waves, "g6", *streams, *options, **more)
        check(f"G6 ... the same bytes {how}", SWEEP in said and again == files)
    # (the density that the streams share hangs on where the blocks end, in its last digit)
    again, said = program(waves, "g6", *streams, LAMINA_STACK_PLANES="16")
    one, other = (np.frombuffer(f[".a_stream_rec"], "<f4").reshape(-1, 5) for f in (files, again))
    check("G6 ... the same streams 16 planes at a time", "16 of 40 x planes" in said and again[".a_stream_n"] == files[".a_stream_n"] and np.array_equal(one[:, 1:], other[:, 1:])
          and np.abs(one[:, 0] - other[:, 0]).max() < 1e-6 * one[:, 0].max())
    for size in (1e-17, 1e-6, 0., 1e6):
        path = os.path.join(TMP, "speeds.hdf5")
        shutil.copy(waves, path)
        with h5py.File(path, "a") as f:
            v = f["PartType1/Velocities"][:].astype("f8")
            rms = np.sqrt((v ** 2).mean())
            f["PartType1/Velocities"][...] = v / rms * size
        files, said = program(path, "g6", "--grid", 40, *both)
        if size:                                         # (the stored velocities in units of the particles' rms)
            files[".a_vel"] = (np.frombuffer(files[".a_vel"], "<f4") * (rms / size)).astype("<f4").tobytes()
            as_stored(f"G6 velocities of {size:g} km/s", (files, said), "cube", waves, "--grid", 40, *both, shape=(40, 40, 40))
        else:
            check("G6 no velocities at all", SWEEP in said and not np.frombuffer(files[".a_vel"], np.float32).any() and files.keys() == whole["cube"][0].keys())
    with h5py.File(path, "a") as f:
        v[77, 1] = np.nan
        f["PartType1/Velocities"][...] = v
    (files, said), (parts, _) = (program(path, "g6", "--grid", 40, *both, sweep=s) for s in (None, 0))
    check("G6 a velocity that is no number: in partitions", "no finite number): in partitions" in said and files == parts and ".a_vel" in files)
    for what in (("velocity_a",), ("density_a",)):
        _, plan = program(waves, "g6", "--grid", 40, "--field", *what, "--list-outputs")
        listed = {line.split()[2] for line in plan.splitlines() if line.startswith("OUTPUT-PLAN ")}
        made = program(waves, "g6", "--grid", 40, "--field", *what)
        as_stored(f"G6 {what[0]} alone", made, "cube", waves, "--grid", 40, *both, shape=(40, 40, 40), only=["a_streams", "a_hidden_streams", "a_den" if what == ("density_a",) else "a_vel"])
        check("G6 ... and the files are the listed ones", set(made[0]) == listed and ".a_streams" in listed, f"{sorted(made[0])}")
    line = lambda text: [t for t in text.splitlines() if t.startswith("AUTO-TUNE-REPORT")]
    (_, said), (_, other) = (program(waves, "g6", "--grid", 40, *both, "--auto-tune-report", sweep=s, **small) for s in (None, 0))
    check("G6 --auto-tune-report where the sweep does not fit: the partitions' own", len(line(said)) == 1 and line(said) == line(other), str(line(said)))

    twice = os.path.join(TMP, "twice.hdf5")
    _engine_boxes.write(twice, _engine_boxes.sheet("pairs"))
    one = ("--sampled", "--subsamples", 1)
    for fields, other, holds in ((("density",), ("density_a", *one), "one sample a cell of the deposit"), (("density", "density_a"), ("density_a",), "the averages over the cells")):
        (a, said), (b, _) = (program(twice, "g14", "--grid", 24, "--ps-vertex-mass", "--field", *f, exact="--sampled" not in other, LAMINA_VERBOSE="1", **given_up) for f in (fields, other))
        told = [t for t in said.splitlines() if "plain fields" in t]
        check(f"G14 {' '.join(fields)}: {holds}, and the short log says so", bool(b) and a.get(".den") == b[".a_den"] and len(told) == 2 and holds in told[1]
              and "not in one sweep of the box (more than 0 million points in one partition): in partitions instead" in said and said.count("partitions        : ") == 2, str(told))

    fine = os.path.join(TMP, "fine.hdf5")
    _engine_boxes.write(fine, _engine_boxes.sheet("folds", 32))
    window = [k * BOX / 1024 for k in (410, 426, 308, 436, 308, 436)]
    for field in ("dispersion_a", "gradient_a"):
        _, said = program(fine, "g15", "--grid", 1024, "--grid-window", *window, "--field", "density_a", field, "--ps-vertex-mass", OMP_NUM_THREADS="8", LAMINA_THREADS="8", LAMINA_MEM_BUDGET_GB="2", LAMINA_VERBOSE="1")
        told = [t.split(":")[1].split() for t in said.splitlines() if "peak memory (RSS)" in t and "GB planned" in t]
        peak, planned = (float(told[0][0]), float(told[0][2])) if told else (1., 0.)
        check(f"G15 {field}: the memory planned is what it takes", "the window in one sweep" in said and planned > 0.8 * peak, f"{planned:.2f} GB planned, {peak:.2f} taken")

    points = os.path.join(TMP, "points.bin")
    np.random.default_rng(1).uniform(0, BOX, (50, 3)).tofile(points)
    swept = []
    for options in ("--box 0 100 0 100 0 100", "--face-gradient", "--interlace", "--ps-vertex-mass --mean-density 0.001", "--output-format 100", "--padding 10", "--per-tet-gradient", "--poisson 8",
                    "--ps-alpha-shape 20", "--ps-caustics --ps-caustic-cusps", "--ps-flat-tets", "--ps-halo-release 100", "--ps-lagrangian-padding 30", "--ps-no-diagnostics", "--ps-no-diagnostics --grid-window 10 70 10 60 0 100",
                    "--ps-no-mass-flux", "--ps-no-stream-average", "--ps-diagnostics", "--region 0 0.5 0 0.5 0 0.5", "--scalar-dataset Masses", "--subsamples 20",
                    f"--sample-points {points}", f"--scratch-dir {TMP}", "--field dispersion_a"):
        (a, said), (b, other) = (program(waves, "g7", "--grid", 40, *both, *options.split(), sweep=s) for s in (None, 0))
        ok, off = a.keys() == b.keys() and ("~~~ ERROR ~~~" in said) == ("~~~ ERROR ~~~" in other), 0.
        for end in a if ok else ():
            if a[end] != b[end] and not end.endswith(".json"):
                x, y = (np.frombuffer(f[end], np.float32).astype(float) for f in (a, b))
                off = max(off, np.abs(x - y).max() / np.sqrt((y ** 2).mean()) if x.size == y.size else 1.)
        if SWEEP in said:
            swept.append(options)
        if not ok or off > 1e-5:
            check(f"G7 {options}", False, f"{off:.1e} {sorted(a.keys() ^ b.keys())}")
    check("G7 with every other option the files of the run in partitions", 10 < len(swept) < 20, f"in one sweep still with {len(swept)}: {'; '.join(swept)}")

    (a, said), (b, _) = (program(waves, "g7", "--grid", 40, *both, *more) for more in (("--field", "density"), ()))
    check("G7 a field without '_a' beside them has a sweep of its own, and theirs is the same", SWEEP in said and "the fields at the cell centres in one sweep" in said
          and a.keys() - b.keys() == {".den", ".streams"} and bool(b) and all(a.get(end) == b[end] for end in b), f"{sorted(a.keys() ^ b.keys())}")

    left = stored.finish()
    check("every stored grid was asked for", not left, left)
    print("RESULT: " + ("FAIL" if failed else "OK"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
