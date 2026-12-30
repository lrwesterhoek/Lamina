#!/usr/bin/env python3
"""Every field of standard DTFE against stored grids (tests/golden/grids/dtfe_fields_test.npz: _grids.py) and against a brute force that
shares nothing with the program (_std_moments_ref.py), on small boxes (_engine_boxes.py) that are the same on every machine.
  A1  whole boxes, all averages at once, a scalar among them: random points of unequal mass, dense clumps in an almost empty box, a lattice
      off the cells' faces, a box and a grid of three different sides; the divergence, shear and vorticity are the gradient's
  A2  each average asked for alone
  A3  a part of the box ('--region', '--region-mpc'), one across its edges: the cells of the whole grid; the values at the centres in it too
  A4  '--particle-fraction', '--interlace', '--poisson'
  A5  a larger box in many tasks: the sums of all planes, and the box's first and last plane and one inside whole
  A6  the mass schemes NGP, CIC, TSC and PCS, density and velocity
  A7  few particles (8^3, 20^3, 21^3): the averages and the values at the centres
  C1  the plain fields, the values at the cells' centres: together, beside averages, each alone; a lattice whose particles are centres
  O1  a box that is not periodic: every average and every value at the centres, in the cells that no point beyond the box could change
  P1  '--sample-points' at the centres: the plain fields' values, and the gradient of the density
  M1  '--sampled': the averages within the scatter of its random points (nothing stored: other points are as good)
  M2  '--voronoi', and the plain fields on a '--redshift-cone'
  R1  the brute force on small boxes, one with particles of unequal mass at one place: every average, every value at the
      centres and the Voronoi densities
Usage: tests/dtfe_fields_test.py [--no-build] [--binary DTFE] [--reference] [--write [KEY ...]]
--reference: the brute force on the boxes of A1 too (a minute each)."""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

import _engine_boxes
import _std_moments_ref
from _grids import Stored, close, size_of, followers
from ps_test_helpers import DOUBLE, binary, make_cmd, require

TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "dtfe_fields_test")
SIDE = _engine_boxes.SIDE
# the fields, and the file of each with its numbers a cell
AVERAGES = {"density_a": ("a_den", 1), "velocity_a": ("a_vel", 3), "momentum_a": ("a_momentum", 3), "densityGradient_a": ("a_denGrad", 3),
            "gradient_a": ("a_velGrad", 9), "divergence_a": ("a_velDiv", 1), "shear_a": ("a_velShear", 5), "vorticity_a": ("a_velVort", 3),
            "scalar_a": ("a_scalar", 1), "scalarGradient_a": ("a_scalarGrad", 3)}
PLAIN = {field[:-2]: (file[2:], n) for field, (file, n) in AVERAGES.items() if field not in ("momentum_a", "densityGradient_a")}
PARTS = dict([*AVERAGES.values(), *PLAIN.values()])
AT_POINTS = {"den": 1, "vel": 3, "streams": 1, "denGrad": 3, "velGrad": 9, "scalar": 1}
OWN, FINE = ("a_den", "den"), ("a_vel", "a_momentum", "a_scalar", "vel", "scalar")
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)
    return ok


def limits(name):
    """How near a grid must come: the measure, the largest difference of a cell and the rms (tests/_grids.py). Three to twenty times what
    the program is off by from the brute force on the boxes of A1"""
    if name == "den":                                 # (from 32-bit densities: up to 3e-4 from the brute force)
        return "own", 1e-3, 2e-5
    if name == "a_den":
        return "own", 5e-5, 5e-6
    if name in FINE:
        return "rms", 3e-5, 6e-6
    return ("count", 0, 0) if name == "streams" else ("rms", 5e-4, 5e-5)


def smooth(name):
    """... with an interlaced density: a sum of waves, which has cells next to zero"""
    return ("rms", 1e-4, 1e-5) if name == "a_den" else limits(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--binary", default=None)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--write", nargs="*")
    args = ap.parse_args()
    if DOUBLE:
        print("SKIP: the stored grids are of the single-precision build")
        return
    dtfe = os.path.abspath(args.binary or binary("DTFE"))
    if not args.no_build and not args.binary:
        subprocess.run([*make_cmd()[:1], "DTFE", *make_cmd()[2:]], check=True, stdout=subprocess.DEVNULL)
    require(dtfe)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n DTFE: every field against stored grids and a brute force\n" + "=" * 60)
    stored = Stored("dtfe_fields_test", args.write)

    def program(box, grid, *options, fields, exact=True, periodic=True, **env):
        """The run's grids by their files' endings, [x][y][z][part]; None (and its last words) when it fails. box: None without a snapshot"""
        for file in os.listdir(TMP):
            if file.startswith("run."):
                os.unlink(os.path.join(TMP, file))
        read = []
        if box is not None:
            read = [os.path.join(TMP, f"{_engine_boxes.mark(box):08x}.hdf5")]
            if not os.path.exists(read[0]):
                _engine_boxes.write(read[0], box)
            ends = [w for s in box["side"] for w in (0, s)]
            options = ("--input-format", "105", "--mpc-unit", "1", "--box", *ends, "--scalar-dataset", "Tracer", *options)
        p = subprocess.run([dtfe, *read, os.path.join(TMP, "run"), "--grid", *map(str, grid), *(["--periodic"] if periodic else []), *(["--exact"] if exact else []), *map(str, options),
                            "--field", *fields], capture_output=True, text=True, env={**os.environ, **env})
        if p.returncode:
            print("\n".join("      | " + line for line in (p.stdout + p.stderr).splitlines()[-12:]))
            return None
        out = {}
        for file in os.listdir(TMP):
            if file.startswith("run.") and file[4:] in PARTS:
                a = np.fromfile(os.path.join(TMP, file), "<f4")
                parts = PARTS[file[4:]]
                out[file[4:]] = a.reshape(*grid, parts) if a.size == np.prod(grid) * parts else a
        return out

    def hold(label, key, box, got, only=None, block=None, planes=None, limits=limits):
        """A run's grids against the ones stored under a key (Stored.hold: 'only' these files, 'block': this part of the grid). A run with
        --write stores them"""
        if got is None:
            return check(label, False, "the run failed")
        mark = 0 if box is None else _engine_boxes.mark(box)
        if stored.writing(key):
            stored.keep(key, got, mark, planes, OWN, FINE)
        why = stored.missing(key, mark)
        check(label, *((False, why) if why else stored.hold(key, got, limits, only, block)))

    def mass(label, got, box):
        """The mean density is 1"""
        if got:
            off = float(got["a_den"].mean(dtype=float)) - 1
            check(label, abs(off) < 1e-6, f"mean density 1 {off:+.1e}, {got['a_den'].min():.2g} to {got['a_den'].max():.3g}")

    grids = {"poisson": (24, 24, 24), "clumps": (24, 24, 24), "lattice": (24, 24, 24), "slab": (24, 15, 9)}
    boxes = {name: _engine_boxes.points(name) for name in grids}
    boxes["lattice"]["x"] += np.float32(1.25)                      # (dtfe_sweep_test.py has one whose faces are the cells')
    for name, grid in grids.items():
        got = program(boxes[name], grid, fields=AVERAGES)
        # (the lattice's density is 1 everywhere: what is stored of its gradient is one program's rounding)
        some = [k for k in got if k != "a_denGrad" and k not in followers(got)] if got and name == "lattice" else None
        hold(f"A1 {name}, {len(boxes[name]['x'])} particles on {' x '.join(map(str, grid))} cells", name, boxes[name], got, only=some,
             planes=(0, 11, 23) if name in ("clumps", "lattice") else None)
        mass("A1 ... the mass adds up", got, boxes[name])
        if some:
            off = np.abs(got["a_denGrad"]).max() * SIDE / 24
            check("A1 ... the gradient of an even density is 0", off < 2e-6, f"{off:.1e} a cell")

    box, grid = boxes["poisson"], grids["poisson"]
    for field, (file, _) in AVERAGES.items():
        hold(f"A2 {field} alone", "poisson", box, program(box, grid, fields=[field]), only=[file])

    centres = {name: program(boxes[name], (12, 12, 12) if name != "slab" else grids[name], fields=PLAIN, exact=False) for name in grids}
    for name, got in centres.items():
        hold(f"C1 {name}", name + " centres", boxes[name], got)
    got = program(box, (12, 12, 12), fields=[*PLAIN, "density_a", "velocity_a"])
    hold("C1 ... beside averages", "poisson centres", box, got, only=[file for file, _ in PLAIN.values()])
    fine = stored.whole("poisson") if not stored.missing("poisson") else {}
    coarse = {k: fine[k].astype(float).reshape(12, 2, 12, 2, 12, 2, -1).mean((1, 3, 5)) for k in ("a_den", "a_vel") if k in fine}
    check("C1 ... which are those of 2 x 2 x 2 cells of the finer grid", *(close(coarse, got, limits) if got else (False, "the run failed")))
    for field, (file, _) in PLAIN.items():
        hold(f"C1 {field} alone", "poisson centres", box, program(box, (12, 12, 12), fields=[field], exact=False), only=[file])
    even = _engine_boxes.points("lattice", 16)
    even["x"] = even["x"] + np.float32(SIDE / 32)
    got = program(even, (16, 16, 16), fields=["density", "velocity"], exact=False)
    if got:
        off = np.abs(got["den"] - 1).max(), np.abs(got["vel"].reshape(-1, 3) - even["v"]).max() / size_of(even["v"])
        check("C1 centres that are particles: a density of 1 and their velocities", max(off) < 2e-6, f"{off[0]:.1e}, {off[1]:.1e}")

    for way, block in (("--region", ((6, 18), (0, 12), (15, 21))), ("--region-mpc", ((10, 11), (3, 20), (4, 24))), ("--region-mpc", ((-3, 5), (20, 30), (23, 24)))):
        ends = [e / 24 * (SIDE if way == "--region-mpc" else 1) for b in block for e in b]
        cells = [np.arange(*b) % 24 for b in block]
        got = program(box, [len(c) for c in cells], way, *ends, fields=AVERAGES)
        hold(f"A3 {way}, the cells {' '.join(f'{a}..{b}' for a, b in block)}", "poisson", box, got, block=cells)
    cells = [np.arange(3, 9), np.arange(0, 6), np.arange(6, 12)]
    got = program(box, (6, 6, 6), "--region", 0.25, 0.75, 0, 0.5, 0.5, 1, fields=PLAIN, exact=False)
    hold("A3 ... the values at the centres", "poisson centres", box, got, block=cells)

    three = ("density_a", "velocity_a", "momentum_a")
    hold("A4 --particle-fraction", "fraction", box, program(box, (16, 16, 16), "--particle-fraction", 0.5, "--seed", 5, fields=three))
    hold("A4 --interlace", "interlace", box, program(box, (16, 16, 16), "--interlace", fields=three), limits=smooth)
    hold("A4 --poisson", "random", None, program(None, (12, 12, 12), "--poisson", 20, "--seed", 5, fields=["density_a"]))

    large = _engine_boxes.points("clumps", 60000)
    hold("A5 60000 particles on 40^3 cells", "large", large, program(large, (40, 40, 40), fields=AVERAGES, LAMINA_SWEEP_TASK="4000"), planes=(0, 21, 39))

    for scheme in ("ngp", "cic", "tsc", "pcs"):
        got = program(box, (16, 16, 16), "--" + scheme, fields=["density_a", "velocity_a"], exact=False)
        hold(f"A6 --{scheme}", scheme, box, got)
        mass("A6 ... the mass adds up", got, box)

    for n in (8, 20, 21):
        few = _engine_boxes.points(f"few {n}")
        got = program(few, (8, 8, 8), fields=[*AVERAGES, *PLAIN])
        hold(f"A7 {n}^3 particles", f"few {n}", few, got)
        mass("A7 ... the mass adds up", got, few)

    # (the cells next to the faces of an open box are left out: each thread tessellates its own part, and which tetrahedra beyond the last
    # particles it drops depends on their number)
    for label, key, n, fields in (("O1 not periodic", "open", 16, AVERAGES), ("O1 ... the values at the centres", "open centres", 12, PLAIN)):
        got, inner = program(box, (n, n, n), fields=fields, exact=fields is AVERAGES, periodic=False), _std_moments_ref.complete(box["x"], SIDE, n)
        hold(f"{label}, {inner.sum()} of {n}^3 cells", key, box, got and {k: a * inner for k, a in got.items()})
        if got and fields is AVERAGES:
            truth = _std_moments_ref.fields(box["x"], box["v"], box["side"], n, box["m"], box["s"], pad=0.0)
            check("O1 ... and the brute force", *close({k: a * inner for k, a in truth.items() if k in PARTS}, {k: a * inner for k, a in got.items()}, limits))

    def centres_as_points(box, grid):
        """What '--sample-points' writes at the centres of a grid's cells"""
        points = os.path.join(TMP, "points.f64")
        ((np.stack(np.meshgrid(*[np.arange(n) for n in grid], indexing="ij"), -1).reshape(-1, 3) + 0.5) * box["side"].astype(float) / grid).tofile(points)
        if program(box, (4, 4, 4), "--sample-points", points, "--pts-den-grad", "--pts-vel-grad", "--pts-scalar", fields=["density_a"]) is None:
            return None
        out = {k: np.fromfile(os.path.join(TMP, "run.pts_" + k), "<i4" if k == "streams" else "<f8").reshape(*grid, n) for k, n in AT_POINTS.items()}
        out["velGrad"] = out["velGrad"].reshape(*grid, 3, 3).swapaxes(3, 4).reshape(*grid, 9)          # (dv_j/dx_d there, dv_d/dx_j in the grids)
        return out
    got = centres_as_points(box, (12, 12, 12))
    hold("P1 --sample-points at 12^3 centres", "points", box, got and {k: got[k] for k in ("denGrad", "streams")})
    hold("P1 ... the plain fields' values", "poisson centres", box, got, only=["den", "vel", "velGrad", "scalar"])

    fields = ("density_a", "velocity_a", "scalar_a")
    want, got = (program(box, (12, 12, 12), *options, fields=fields, exact=not options) for options in ((), ("--sampled", "--seed", 5)))
    if check("M1 --sampled: runs", bool(want and got)):
        check("M1 --sampled: 100 points a cell", *close(want, got, lambda name: ("own", 0.4, 0.06) if name == "a_den" else ("rms", 0.4, 0.06)))
    hold("M2 --voronoi", "voronoi", box, program(box, (12, 12, 12), "--voronoi", fields=["density_a"], exact=False))
    cone = ("--redshift-cone", 5, 40, 30, 150, 0, 300, "--cone-origin", 50, 55, 45)
    hold("M2 --redshift-cone", "cone", box, program(box, (8, 10, 12), *cone, fields=PLAIN, exact=False))

    small = {"few 8": (_engine_boxes.points("few 8"), (8, 8, 8)), "clumps 800": (_engine_boxes.points("clumps", 800), (8, 8, 8)), "slab 700": (_engine_boxes.points("slab", 700), (8, 5, 3))}
    twins = _engine_boxes.points("poisson", 700)
    twins["x"][::7] = twins["x"][1::7]
    small["particles at one place"] = (twins, (8, 8, 8))
    if args.reference:
        small.update({name: (boxes[name], grids[name]) for name in grids if name != "lattice"})        # (scipy cuts the lattice's equals in another way)
    for name, (b, n) in small.items():
        truth = _std_moments_ref.fields(b["x"], b["v"], b["side"], n, b["m"], b["s"], centres=True)
        got = program(b, n, fields=[*AVERAGES, *PLAIN])
        check(f"R1 {name}, {len(b['x'])} particles on {' x '.join(map(str, n))} cells", *(close({k: a for k, a in truth.items() if k in PARTS}, got, limits) if got else (False, "the run failed")))

        got = centres_as_points(b, n)
        check("R1 ... --sample-points at the centres", *(close({k: truth[k] for k in AT_POINTS if k in truth}, got, limits) if got else (False, "the run failed")))
        got = program(b, n, "--voronoi", fields=["density_a"], exact=False)
        check("R1 ... --voronoi", *(close({"a_den": _std_moments_ref.voronoi(b["x"], b["side"], n, b["m"])}, got, limits) if got else (False, "the run failed")))

    print("-" * 60)
    left = stored.finish()
    if not stored.write:
        check("every stored grid was asked for", not left, left)
    print("RESULT: " + ("FAIL" if failed else "OK"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
