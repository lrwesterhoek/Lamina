#!/usr/bin/env python3
"""PS-DTFE's exact averages in one sweep of the box (src/dtfe/ps_grid_sweep.cc) against the partitioned run's, on folded waves.
  G1  the same files, density, velocity, streams, hidden streams, fold flag and fold classes; a cube, a slab, the
      vertices' masses or not
  G2  the same bytes with other threads and with the grids in memory; the same to rounding with few planes at a time
  G3  when a run takes it by itself: from 8 cells a particle on, no other field, no partitions asked for, LAMINA_PS_SWEEP
  G4  runs that it cannot make go in partitions: over the memory budget (which it says), particles that fill no periodic box
  G5  '--list-outputs' and '--auto-tune-report'
  G6  what the sweep has to leave to the partitions or do as they do: '--particle-fraction' where it gives up, before it starts and on
      its way, with '--interlace' and with the grids in memory; '--redshift-cone',
      '--ps-cell-streams', velocities of any size, the velocity alone, a velocity that is no number, the report of a run that does not fit
  G7  any other option with it: the same end and the same files as in partitions
Usage: tests/ps_grid_sweep_test.py [--no-build] [--binary PS-DTFE]"""

import argparse
import os
import shutil
import subprocess
import sys

import h5py
import numpy as np

from ps_test_helpers import DOUBLE, binary, make_cmd, require, run

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "ps_grid_sweep_test")
BOX = 100.
SWEEP = "the exact averages in one sweep of the box"
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--binary", default=None)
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

    def program(snap, tag, *options, sweep=None, periodic=True, **env):
        """The run's files by their endings (bytes), and what it printed."""
        for file in os.listdir(TMP):
            if file.startswith(tag + "."):
                os.unlink(os.path.join(TMP, file))
        env = {**os.environ, "LAMINA_GPU": "0", **env}
        env.pop("LAMINA_PS_SWEEP", None)
        if sweep is not None:
            env["LAMINA_PS_SWEEP"] = str(sweep)
        p = subprocess.run([ps, snap, os.path.join(TMP, tag), "--input-format", "105", "--mpc-unit", "1", "--exact", *(["--periodic"] if periodic else []),
                            *map(str, options)], capture_output=True, text=True, env=env)
        files = {}
        for file in sorted(os.listdir(TMP)):
            if file.startswith(tag + "."):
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
            x, y = (np.frombuffer(f[end], np.float32).astype(float) for f in (a, b))
            if x.size != y.size:
                return check(label, False, f"{end} has {x.size} numbers for {y.size}")
            if end in (".a_den", ".a_streams"):
                off, limit = np.abs(x / y - 1).max(), 1e-6
            elif end == ".a_vel":
                off, limit = np.abs(x - y).max() / np.sqrt((y ** 2).mean()), 1e-5
            else:
                off, limit = (x != y).sum(), 0        # hidden streams, the fold flag and class
            ok = ok and off <= limit
            told.append(f"{end} {off:.1e}" if limit else f"{end} {off} of {y.size} ({(y != 0).sum()} set)")
        check(label, ok, ", ".join(told))

    waves = snapshot("waves", "--n", 20, "--crossed-waves", "--jitter-frac", 0.05)
    both = ("--field", "density_a", "velocity_a")
    whole = {}
    for tag, options in (("cube", ("--grid", 40, *both)),
                         ("slab", ("--grid", 50, 32, 16, *both, "--ps-caustics")),
                         ("mass", ("--grid", 32, "--field", "density_a", "--ps-vertex-mass", "--ps-caustics"))):
        whole[tag] = program(waves, "g1", *options, sweep=1)
        alike(f"G1 {' '.join(map(str, options))}", whole[tag], program(waves, "g1", *options, sweep=0))

    slab = ("--grid", 50, 32, 16, *both, "--ps-caustics")
    for label, env in (("1 thread", {"OMP_NUM_THREADS": "1", "LAMINA_THREADS": "1"}), ("3 threads", {"OMP_NUM_THREADS": "3", "LAMINA_THREADS": "3"}),
                       ("the grids in memory", {"LAMINA_SWEEP_WRITE": "0"})):
        files, said = program(waves, "g2", *slab, sweep=1, **env)
        check(f"G2 the same bytes with {label}", SWEEP in said and files == whole["slab"][0])
    few = program(waves, "g2", *slab, sweep=1, LAMINA_STACK_PLANES="16")
    alike("G2 16 planes at a time", few, whole["slab"])
    check("G2 ... which it says", "16 of 50 x planes in memory" in few[1])

    for grid, options, sweep, taken in ((40, both, None, True), (39, both, None, False), (39, both, 1, True), (40, both, 0, False), (40, (*both, "gradient_a"), None, False),
                                        (40, (*both, "gradient_a"), 1, False), (40, (*both, "--partition", 2, 2, 2), None, False), (40, (*both, "--max-concurrent", 2), None, False),
                                        (40, (*both, "--ps-elements", "lattice-linear"), None, False),
                                        (40, (*both, "--grid-window", 0, 50, 0, 50, 0, 50), 1, False)):
        files, said = program(waves if "--ps-elements" not in options else snapshot("lattice", "--n", 20, "--crossed-waves", "--jitter-frac", 0), "g3", "--grid", grid, *options, sweep=sweep)
        check(f"G3 {'one sweep' if taken else 'not the sweep'}: {grid}^3 {' '.join(map(str, options[1:]))}{'' if sweep is None else f', LAMINA_PS_SWEEP={sweep}'}",
              ".a_den" in files and (SWEEP in said) == taken)

    files, said = program(waves, "g4", "--grid", 40, *both, LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="0.01")
    parts, _ = program(waves, "g4", "--grid", 40, *both, sweep=0, LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="0.01")
    check("G4 over the memory budget: in partitions, as if never tried", "not in one sweep of the box (it would take" in said and SWEEP not in said and files == parts and ".a_den" in files)
    files, said = program(waves, "g4", "--grid", 40, *both, sweep=1, periodic=False)
    check("G4 not periodic: in partitions", SWEEP not in said and ".a_den" in files)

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
    alike("G6 --particle-fraction in one sweep", program(waves, "g6", "--grid", 40, *both, "--particle-fraction", 0.5, "--seed", 5),
          program(waves, "g6", "--grid", 40, *both, "--particle-fraction", 0.5, "--seed", 5, sweep=0))
    hollow = os.path.join(TMP, "hollow.hdf5")         # a hole wider than the padding: given up during the sweep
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
        (files, said), (parts, other) = (program(hollow, "g6", "--grid", 32, "--field", "density_a", *more, sweep=s) for s in (1, 0))
        drawn = [t.count("random subsample of the data") for t in (said, other)]
        check(f"G6 given up during the sweep, {' '.join(map(str, more))}: the same particles", "a tetrahedron whose circumsphere" in said and drawn[0] == drawn[1]
              and files == parts and ".a_den" in files, f"drawn {drawn[0]} times, {drawn[1]} in partitions")
    for write in ("1", "0"):
        (files, said), (parts, _) = (program(hollow, "g6", "--grid", 32, "--field", "velocity_a", sweep=s, LAMINA_SWEEP_WRITE=write) for s in (1, 0))
        check(f"G6 ... the velocity alone, {'straight to files' if write == '1' else 'the grids in memory'}: the bytes of the partitions",
              "a tetrahedron whose circumsphere" in said and files == parts and ".a_vel" in files)
    cone = ("--redshift-cone", 0, 50, 0, 90, 0, 90, "--cone-origin", 0, 0, 0)
    (files, said), (parts, other) = (program(waves, "g6", "--grid", 40, *both, *cone, sweep=s) for s in (None, 0))
    check("G6 --redshift-cone is refused as ever", not files and not parts and "redshift cone" in said and "redshift cone" in other)
    (files, said), (parts, other) = (program(waves, "g6", "--grid", 40, *both, "--ps-cell-streams", 4, sweep=s) for s in (None, 0))
    check("G6 --ps-cell-streams has its files", SWEEP not in said and files.keys() == parts.keys() and ".a_stream_rec" in files, f"{len(files)} files")
    for size in (1e-17, 1e-6, 0., 1e6):
        path = os.path.join(TMP, "speeds.hdf5")
        shutil.copy(waves, path)
        with h5py.File(path, "a") as f:
            v = f["PartType1/Velocities"][:].astype("f8")
            f["PartType1/Velocities"][...] = v / np.sqrt((v ** 2).mean()) * size
        a, b = (program(path, "g6", "--grid", 40, *both, sweep=s) for s in (None, 0))
        if size:
            alike(f"G6 velocities of {size:g} km/s", a, b)
        else:
            check("G6 no velocities at all", SWEEP in a[1] and not np.frombuffer(a[0][".a_vel"], np.float32).any() and a[0].keys() == b[0].keys())
    with h5py.File(path, "a") as f:
        v[77, 1] = np.nan
        f["PartType1/Velocities"][...] = v
    (files, said), (parts, _) = (program(path, "g6", "--grid", 40, *both, sweep=s) for s in (None, 0))
    check("G6 a velocity that is no number: in partitions", "no finite number): in partitions" in said and files == parts and ".a_vel" in files)
    for what in (("velocity_a",), ("density_a",)):
        _, plan = program(waves, "g6", "--grid", 40, "--field", *what, "--list-outputs")
        listed = {line.split()[2] for line in plan.splitlines() if line.startswith("OUTPUT-PLAN ")}
        a, b = (program(waves, "g6", "--grid", 40, "--field", *what, sweep=s) for s in (None, 0))
        alike(f"G6 {what[0]} alone", a, b)
        check("G6 ... and the files are the listed ones", set(a[0]) == listed and ".a_streams" in listed, f"{sorted(a[0])}")
    line = lambda text: [t for t in text.splitlines() if t.startswith("AUTO-TUNE-REPORT")]
    (_, said), (_, other) = (program(waves, "g6", "--grid", 40, *both, "--auto-tune-report", sweep=s, **small) for s in (None, 0))
    check("G6 --auto-tune-report where the sweep does not fit: the partitions' own", len(line(said)) == 1 and line(said) == line(other), str(line(said)))

    points = os.path.join(TMP, "points.bin")
    np.random.default_rng(1).uniform(0, BOX, (50, 3)).tofile(points)
    swept = []
    for options in ("--box 0 50 0 100 0 100", "--face-gradient", "--interlace", "--ps-vertex-mass --mean-density 0.001", "--output-format 100", "--padding 10", "--per-tet-gradient", "--poisson 8",
                    "--ps-alpha-shape 20", "--ps-caustics --ps-caustic-cusps", "--ps-flat-tets", "--ps-halo-release 100", "--ps-lagrangian-padding 30", "--ps-no-diagnostics",
                    "--ps-no-mass-flux", "--ps-no-stream-average", "--ps-tet-touch", "--region 0 0.5 0 0.5 0 0.5", "--scalar-dataset Masses", "--subsamples 20",
                    f"--sample-points {points}", f"--scratch-dir {TMP}", "--field density", "--field dispersion_a"):
        (a, said), (b, other) = (program(waves, "g7", "--grid", 40, *both, *options.split(), sweep=s) for s in (None, 0))
        ok, off = a.keys() == b.keys() and ("~~~ ERROR ~~~" in said) == ("~~~ ERROR ~~~" in other), 0.
        for end in a if ok else ():
            if a[end] != b[end]:
                x, y = (np.frombuffer(f[end], np.float32).astype(float) for f in (a, b))
                off = max(off, np.abs(x - y).max() / np.sqrt((y ** 2).mean()) if x.size == y.size else 1.)
        if SWEEP in said:
            swept.append(options)
        if not ok or off > 1e-5:
            check(f"G7 {options}", False, f"{off:.1e} {sorted(a.keys() ^ b.keys())}")
    check("G7 with every other option the files of the run in partitions", 8 < len(swept) < 20, f"in one sweep still with {len(swept)}: {'; '.join(swept)}")

    print("RESULT: " + ("FAIL" if failed else "OK"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
