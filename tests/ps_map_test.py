#!/usr/bin/env python3
"""PS-DTFE '--ps-map' (src/CGAL_triangulation/map_sweep.h: the cells' mass and streams from the tetrahedra's edges) against
'--exact', which clips every tetrahedron cell by cell: the same grids to rounding.
  M1  a whole periodic box of crossed waves (1 to 27 streams): cubic cells, cells long and cells short along z, fine cells
  M2  the same bytes with 1, 3 and 6 threads, with the slab team, and beside a second run option that keeps the exact path
  M3  a window, also one across the box's edges: the same cells of the whole box
  M4  split into partitions
  M5  an undisturbed lattice, whose tetrahedra have sides along z and corners on the cells' faces, and nearly flat ones
  M6  a cloud without periodic edges, and a region that cuts it
  M7  refusals, and a GPU request falls back to the CPU
  M8  the memory plan books its 32 B a cell
Usage: tests/ps_map_test.py [--no-build] [--binary PS-DTFE]"""

import argparse
import os
import re
import shutil
import subprocess
import sys

import h5py
import numpy as np

from ps_test_helpers import DOUBLE, binary, make_cmd, require, run

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "ps_map_test")
CELL, MEAN = 1e-5, 2e-7          # the largest difference of a cell from the mean cell (or from itself, if heavier), and of the grids' means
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
        print("SKIP: --ps-map is of the single-precision build")
        return
    ps = args.binary or binary("PS-DTFE")
    if not args.no_build and not args.binary:
        subprocess.run(make_cmd(), check=True, stdout=subprocess.DEVNULL)
    require(ps)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n PS-DTFE --ps-map (the tetrahedra's edges) against --exact (cell by cell)\n" + "=" * 60)

    def snapshot(name, *options):
        path = os.path.join(TMP, name + ".hdf5")
        run([sys.executable, os.path.join(HERE, "generate_ps_test_data.py"), "--out", path, "--box", "100", *map(str, options)], echo=None, quiet=True)
        return path

    def deposit(snap, tag, *options, **env):
        """(density, streams) in double; None when the run fails, with its log in 'log'."""
        root = os.path.join(TMP, tag)
        p = subprocess.run([ps, snap, root, "--input-format", "105", "--mpc-unit", "1", "--field", "density_a", "--ps-no-diagnostics", *map(str, options)],
                           capture_output=True, text=True, env={**os.environ, **env})
        with open(root + ".log", "w") as f:
            f.write(p.stdout + p.stderr)
        if p.returncode:
            print("\n".join("      | " + line for line in (p.stdout + p.stderr).splitlines()[-12:]))
            return None
        return [np.fromfile(f"{root}.{e}", np.float32).astype(float) for e in ("a_den", "a_streams")]

    def edges_took(tag):
        """(tetrahedra the run deposited from their edges, those it left to the exact way), from its log."""
        found = re.search(r"--ps-map: (\d+) tetrahedra deposited from their edges, (\d+) too thin", open(os.path.join(TMP, tag + ".log")).read())
        return tuple(map(int, found.groups())) if found else (0, 0)

    def alike(label, a, b, cell=CELL, mean=MEAN):
        if a is None or b is None or a[0].size != b[0].size:
            return check(label, False, "no grids, or of another size")
        off = [np.max(np.abs(x - y) / np.maximum(np.abs(y), y.mean())) for x, y in zip(a, b)]
        means = [abs(x.mean() / y.mean() - 1) for x, y in zip(a, b)]
        check(label, max(off) < cell and max(means) < mean and b[0].max() > 0, f"cells to {max(off):.1e}, means to {max(means):.1e}")

    waves = snapshot("waves", "--n", 24, "--crossed-waves", "--jitter-frac", 0.05)
    box = ("--periodic",)
    whole = {}
    for tag, grid in (("cubic", (40, 40, 40)), ("long", (96, 96, 3)), ("one", (64, 64, 1)), ("short", (9, 7, 110)), ("fine", (150, 130, 11))):
        exact, new = (deposit(waves, f"m1_{tag}_{way[2:]}", *box, way, "--grid", *grid) for way in ("--exact", "--ps-map"))
        alike(f"M1 the whole box on {grid[0]} x {grid[1]} x {grid[2]} cells", new, exact)
        whole[tag] = new
    d = whole["cubic"]
    if d:
        check("M1 it is a many-stream box, and holds all its mass", d[1].max() > 20 and abs(d[0].mean() - 1) < 1e-6, f"streams to {d[1].max():.1f}, mean density {d[0].mean():.8f}")
    done, thin = edges_took("m1_cubic_ps-map")
    check("M1 the tetrahedra went that way", done > 50000 and thin < 1e-2 * done, f"{done}, and {thin} too thin for it cell by cell")

    for tag, env in (("1", dict(LAMINA_DEPOSIT_THREADS="1")), ("3", dict(LAMINA_DEPOSIT_THREADS="3", LAMINA_DEPOSIT_SLABS="0")), ("slabs", dict(LAMINA_DEPOSIT_THREADS="6", LAMINA_DEPOSIT_SLABS="1"))):
        d = deposit(waves, f"m2_{tag}", *box, "--ps-map", "--grid", 96, 96, 3, **env)
        check(f"M2 the same bytes with {tag if tag != 'slabs' else '6 slab-owning'} thread(s)", d is not None and all((x == y).all() for x, y in zip(d, whole["long"])))
    for option in ("--ps-vertex-mass", "--ps-flat-tets"):
        exact, new = (deposit(waves, f"m2_{option[5:]}_{way[2:]}", *box, way, option, "--grid", 48, 48, 4) for way in ("--exact", "--ps-map"))
        alike(f"M2 with {option}", new, exact)

    for tag, window, cells in (("inside", (20, 60, 25, 50, 0, 100), (slice(24, 72), slice(30, 60), slice(None))),
                               ("across", (-10, 35, 80, 115, 50, 150), (np.arange(-12, 42) % 120, np.arange(96, 138) % 120, np.arange(2, 6) % 4))):
        exact, new = (deposit(waves, f"m3_{tag}_{way[2:]}", *box, way, "--grid", 120, 120, 4, "--grid-window", *window) for way in ("--exact", "--ps-map"))
        alike(f"M3 a window {tag} the box{'' if tag == 'inside' else chr(39) + 's edges'}", new, exact)
        full = deposit(waves, f"m3_{tag}_full", *box, "--ps-map", "--grid", 120, 120, 4)
        cut = full and [g.reshape(120, 120, 4)[cells[0]][:, cells[1]][:, :, cells[2]].ravel() for g in full]
        alike("M3 ... and the same cells of the whole box", new, cut)

    split = deposit(waves, "m4", *box, "--ps-map", "--grid", 96, 96, 3, "--partition", 2, 2, 1)
    alike("M4 split into 2 x 2 x 1 partitions", split, whole["long"])

    lattice = snapshot("lattice", "--n", 16, "--amplitude-factor", 0, "--jitter-frac", 0)
    pancake = snapshot("pancake", "--n", 16, "--amplitude-factor", 1.8, "--jitter-frac", 0)
    for name, snap in (("an undisturbed lattice", lattice), ("a lattice folded along x alone", pancake)):
        for grid in ((16, 16, 16), (50, 48, 5)):
            exact, new = (deposit(snap, f"m5_{name.split()[-1]}_{grid[0]}_{way[2:]}", *box, way, "--grid", *grid) for way in ("--exact", "--ps-map"))
            alike(f"M5 {name} on {grid[0]} x {grid[1]} x {grid[2]} cells", new, exact)

    check("M5 those with sides along z go cell by cell", edges_took("m5_lattice_16_ps-map")[1] > 1000)

    # a fold's nearly flat tetrahedra as sheets along x and z, upright and thinner than a cell: the steepest slopes along y
    fold = snapshot("fold", "--n", 16, "--amplitude-factor", 1.4234, "--jitter-frac", 1e-4)
    with h5py.File(fold, "r+") as f:
        for name in ("Coordinates", "InitialCoordinates", "Velocities"):
            f["PartType1"][name][...] = f["PartType1"][name][:][:, [1, 0, 2]]
    # (both in partitions: the one sweep of the box takes a window's cells from the whole grid's, whose faces are rounded elsewhere)
    exact, new = (deposit(fold, f"m5_fold_{way[2:]}", *box, way, "--grid", 1000, 1000, 1000, "--grid-window", 35.8, 38.2, 50.01, 56.41, 39.8, 42.2, LAMINA_PS_SWEEP="0") for way in ("--exact", "--ps-map"))
    alike("M5 thin upright sheets at a fold", new, exact, cell=5e-7)

    cloud = snapshot("cloud", "--n", 16, "--crossed-waves", "--margin-frac", 0.2)
    for tag, extra, what in (("cloud", ("--box", 0, 100, 0, 100, 0, 100), "a cloud in empty space"), ("region", ("--box", 46, 54, 46, 54, 46, 54), "a region that cuts it")):
        exact, new = (deposit(cloud, f"m6_{tag}_{way[2:]}", way, "--grid", 60, 64, 6, *extra) for way in ("--exact", "--ps-map"))
        alike(f"M6 {what}", new, exact)
        if new and tag == "cloud":
            check("M6 the empty cells are 0", (new[0][exact[0] == 0] == 0).all() and (exact[0] == 0).any())

    for options in (("--sampled",), ("--field", "density_a", "velocity_a"), ("--ps-elements", "quadratic"), ("--ps-caustics",), ("--ps-halo-release", "0.5")):
        fields = () if options[0] == "--field" else ("--field", "density_a")
        p = subprocess.run([ps, waves, os.path.join(TMP, "m7"), "--input-format", "105", "--mpc-unit", "1", "--periodic", "--grid", "8", "--ps-map", *fields, *options],
                           capture_output=True, text=True)
        check(f"M7 refuses {' '.join(options)}", p.returncode != 0 and "--ps-map" in p.stdout + p.stderr, "" if p.returncode else "it ran")
    d = deposit(waves, "m7_gpu", *box, "--ps-map", "--gpu", "--grid", 96, 96, 3)
    check("M7 with --gpu it runs on the CPU, the same bytes", d is not None and all((x == y).all() for x, y in zip(d, whole["long"])))

    def planned(*options):
        p = subprocess.run([ps, waves, os.path.join(TMP, "m8"), "--input-format", "105", "--mpc-unit", "1", "--field", "density_a", *box, "--ps-no-diagnostics",
                            "--grid", "1000", "600", "200", "--auto-tune-report", *options], capture_output=True, text=True, env={**os.environ, "LAMINA_MEM_BUDGET_GB": "60"})
        found = re.search(r"^AUTO-TUNE-REPORT .*predicted_gb=([\d.]+)", p.stdout + p.stderr, re.M)
        return float(found.group(1)) if found else 0.0
    for split in ((), ("--partition", "2", "1", "1", "--max-concurrent", "1")):
        a, b = planned("--exact", *split), planned("--ps-map", *split)
        check(f"M8 the memory plan books its sums, {'split' if split else 'one domain'}", a > 0 and b > 3.84 and 1.5 < b - a < 4.5,   # (and the exact run's flat tessellation takes less)
              f"{a} GB, {b} GB with it, for 120 million cells")
    print("-" * 60 + f"\nRESULT: {'PASS' if not failed else f'FAIL ({failed})'}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
