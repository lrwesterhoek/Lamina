#!/usr/bin/env python3
"""Every field of PS-DTFE against stored grids (tests/golden/grids/ps_fields_test.npz: _grids.py) and against a brute force that shares
nothing with the program (_ps_moments_ref.py), on small boxes (_engine_boxes.py) that are the same on every machine.
  A1  whole boxes, all averages at once: folded sheets, dense clumps in a cold flow, exact lattice starts, a zoom simulation; the
      divergence, shear, vorticity, velocity and dispersion are the parts of the gradient, momentum and tensor beside them
  A2  each average asked for alone, with what the run writes beside it; a scalar and its gradient, beside the velocity and alone
  A3  windows on the grid ('--grid-window'), across the box's edges, one cell thick at its last plane
  A4  other options of an average: masses by volume, '--particle-fraction', '--interlace'
  A5  a larger box in 4 x 4 x 4 tiles: the sums of all planes, and the box's first and last plane and one beside a tile's face whole
  E1  a cold even flow has no dispersion, and the standard deviation is the root of the dispersion
  E2  a scalar of one value is that value, with gradient 0; one that is the first part of the velocity is that part, with its gradient
  Z1  an exact zoom into a core far smaller than a cell, against the brute force: the dispersion alone and beside a gradient
  Z2  a calm corner of a box with a fast clump elsewhere, on two fine grids: the dispersion of each cell against its own value, by the brute force
  H1  sheets that are hard to cut: an even lattice and one folded along x alone against line pieces, walls a thousandth of a cell thick against
      the brute force; the mean density with 4096 particles a cell
  C1  values at the cells' centres: '--sample-points' there with all it writes, and the fields without '_a': alone, by '--point-values', beside
      averages and the caustics' files, with the particles on disk and with the grids in memory
  S1  '--ps-stack': slices of density, streams and folds are the planes of the whole grid, along each axis, also beyond the box's end
  N1  '--ps-annihilation': its two grids (a sum over points: within its own accuracy), and the same ones with every column clipped
  O1  a box that is not periodic: every average, and all that '--sample-points' writes at the centres
  P1  '--ps-cell-streams', on tetrahedra and on the smooth sheet: how many streams each cell has, its two heaviest and the maps of them;
      all of a cell's streams together are its density
  M1  '--subsamples 2': the averages from 2 x 2 x 2 points in each cell; the mass stays
  R1  the brute force on small ones of the same boxes: every average, whole and with masses by volume, and every value at the centres
Usage: tests/ps_fields_test.py [--no-build] [--binary PS-DTFE] [--reference] [--write [KEY ...]]
--reference: the brute force on the boxes of A1 too (a minute each)."""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

import _engine_boxes
import _ps_moments_ref
from _grids import Stored, close, off
from ps_test_helpers import DOUBLE, binary, make_cmd, require

TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "ps_fields_test")
SIDE = _engine_boxes.SIDE
# the fields, and the files of each with their numbers a cell
FILES = {"density_a": {"a_den": 1, "a_streams": 1}, "velocity_a": {"a_vel": 3}, "momentum_a": {"a_momentum": 3}, "velocityRho_a": {"a_velRho": 3},
         "dispersion_a": {"a_velDispTensor": 6, "a_velDisp": 1}, "densityGradient_a": {"a_denGrad": 3},
         "gradient_a": {"a_velGrad": 9, "a_velGradStreams": 9}, "divergence_a": {"a_velDiv": 1, "a_velDivStreams": 1, "a_massFluxDiv": 1},
         "shear_a": {"a_velShear": 5, "a_velShearStreams": 5}, "vorticity_a": {"a_velVort": 3, "a_velVortStreams": 3},
         "divergenceRho_a": {"a_velDivRho": 1}, "shearRho_a": {"a_velShearRho": 5}, "vorticityRho_a": {"a_velVortRho": 3}}
SCALAR = {"scalar_a": {"a_scalar": 1}, "scalarGradient_a": {"a_scalarGrad": 3}}
PER_STREAM = {"a_cellStreams": 1, "a_cellStreamsMajor": 1, "a_stream1Den": 1, "a_stream2Den": 1, "a_stream1Share": 1}
FLAGS = {"a_hidden_streams": 1, "caustic": 1, "causticClass": 1}
AT_POINTS = {"den": 1, "vel": 3, "velDisp": 6, "streams": 1, "denGrad": 3, "velGrad": 9, "scalar": 1}
PARTS = {**{k: n for f in (*FILES.values(), *SCALAR.values()) for k, n in f.items()}, **PER_STREAM, **FLAGS, "a_annihilation": 1, "a_annihilationSame": 1, "a_velStd": 1,
         **{k: n for k, n in AT_POINTS.items()}, "scalarGrad": 3, "velDiv": 1, "velShear": 5, "velVort": 3}
EVERY = [k for f in FILES.values() for k in f] + [*FLAGS]
OWN = ("a_den", "a_streams", "den", "a_annihilation", "a_annihilationSame", *FLAGS, "streams")
FINE = ("a_vel", "a_velRho", "a_momentum", "a_scalar", "vel", "scalar")
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def limits(name):
    """How near a grid must come: the measure, the largest difference of a cell and the rms (tests/_grids.py). Two to ten times what the
    program is off by from the brute force on the boxes of A1 (it adds up whole numbers and starts from 32-bit places)"""
    if name in FLAGS or name in ("streams", "stream_offsets", "stream_ids", "a_cellStreams", "a_cellStreamsMajor"):
        return "count", 0, 0
    if name in ("a_den", "a_streams", "den", "a_annihilationSame"):
        return "own", 5e-5, 5e-6
    if name in ("a_vel", "a_scalar"):
        return "rms", 3e-5, 6e-6
    if name == "a_stream2Den":                        # (a stream's mass over its volume, both next to nothing in some cells)
        return "rms", 2e-3, 1e-4
    if name in ("a_momentum", "a_velRho"):
        return "rms", 5e-4, 1e-5
    if name == "a_scalarGrad" or name in AT_POINTS or name.startswith("stream_") or name in PER_STREAM:
        return "rms", 2e-4, 5e-5
    if name.startswith("a_velDisp"):
        return "rms", 1e-3, 5e-5
    if name == "a_annihilation":                      # (it takes its points in another order where numbers are rounded once in a * b + c)
        return "own", 2e-2, 2e-3
    return "rms", 5e-3, 1e-4                          # (differences of the sums over two faces)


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
    ps = os.path.abspath(args.binary or binary("PS-DTFE"))
    if not args.no_build and not args.binary:
        subprocess.run(make_cmd(), check=True, stdout=subprocess.DEVNULL)
    require(ps)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n PS-DTFE: every field against stored grids and a brute force\n" + "=" * 60)
    stored = Stored("ps_fields_test", args.write)

    def program(name, box, *options, shape, exact=True, periodic=True, **env):
        """The run's grids by their files' endings, [x][y][z][part] of the shape given; None (and its last words) when it fails, or an exact
        run of a periodic box leaves the sweep"""
        if exact and periodic and not {"--interlace", "--ps-cell-streams", "--sample-points"} & set(options):
            env["LAMINA_SWEEP_ONLY"] = "1"
        for file in os.listdir(TMP):
            if file.startswith("run."):
                os.unlink(os.path.join(TMP, file))
        name = name.split()[0]
        path = os.path.join(TMP, name + str(len(box["q"])) + ".hdf5")
        if not os.path.exists(path):
            _engine_boxes.write(path, box)
        kinds = ("105", "7", "6") if name == "zoom" else ("105",)          # (its two masses are two types of particles)
        p = subprocess.run([ps, path, os.path.join(TMP, "run"), "--input-format", *kinds, "--mpc-unit", "1", *(["--periodic"] if periodic else []), *(["--exact"] if exact else []),
                            *map(str, options)],
                           capture_output=True, text=True, env={**os.environ, **env})
        if p.returncode:
            print("\n".join("      | " + line for line in (p.stdout + p.stderr).splitlines()[-12:]))
            return None
        out = {}
        for file in os.listdir(TMP):
            if file.startswith("run.") and file[4:] in PARTS:
                a = np.fromfile(os.path.join(TMP, file), "<f4")
                parts = PARTS[file[4:]]
                out[file[4:]] = a.reshape(*shape, parts) if a.size == np.prod(shape) * parts else a
        return out

    def cube(n):
        return n, n, n

    ALL = ("--field", *FILES, "--ps-vertex-mass", "--ps-caustics")
    TRACER = ("--ps-vertex-mass", "--scalar-dataset", "Tracer", "--field", *SCALAR, "velocity_a")

    def hold(label, key, box, got, only=None, block=None, planes=None, limits=limits, sums=1e-4):
        """A run's grids against the ones stored under a key (Stored.hold: 'only' these files, 'block': this part of the grid). A run with
        --write stores them"""
        if got is None:
            return check(label, False, "the run failed")
        if stored.writing(key):
            stored.keep(key, got, _engine_boxes.mark(box), planes, OWN, FINE)
        why = stored.missing(key, _engine_boxes.mark(box))
        check(label, *((False, why) if why else stored.hold(key, got, limits, only, block, sums)))

    def hold_scalar(label, key, box, got, **more):
        """A run of TRACER's: the scalar's files have a key of their own, the velocity beside them is the one of the box's other runs"""
        hold(label, key + " scalar", box, got and {k: a for k, a in got.items() if k in ("a_scalar", "a_scalarGrad")}, **more)
        hold(label.split()[0] + " ... the velocity beside it", key, box, got, only=["a_vel", "a_streams", "a_hidden_streams"], **more)

    n = 24
    boxes = {name: _engine_boxes.sheet(name) for name in ("folds", "clumps", "lattice", "zoom")}
    for name, box in boxes.items():
        some = dict(only=EVERY) if name == "folds" else dict(planes=(0, 11, 23))
        got = program(name, box, "--grid", n, *ALL, shape=cube(n))
        if got and name == "clumps":                   # (the density of a face beside a clump hangs on the last digits of 32-bit places: off by 2e-3 of the rms)
            steep = ["a_denGrad", "a_massFluxDiv"]
            hold("A1 clumps, what comes from the density at the faces", name, box, got, only=steep, sums=5e-4, **some)
            some["only"] = [k for k in sum(stored.files(name), []) if k not in steep]
        hold(f"A1 {name}, {len(box['q'])} particles on {n}^3 cells", name, box, got, **some)
        if got:
            mass = float(got["a_den"].mean(dtype=float))
            check("A1 ... the mass adds up", abs(mass - 1) < 1e-6, f"mean density 1 {mass - 1:+.1e}, up to {got['a_streams'].max():.0f} streams, {int((got['caustic'] > 0).sum())} cells with a fold")
        got = program(name, box, "--grid", n, *TRACER, shape=cube(n))
        some.pop("only", None)
        hold_scalar(f"A2 {name}, a scalar", name, box, got, **some)

    box = boxes["folds"]
    for field, files in FILES.items():
        got = program("folds", box, "--grid", 24, "--field", field, "--ps-vertex-mass", shape=cube(24))
        hold(f"A2 {field} alone", "folds", box, got, only={*files, *(got or ())})
    for field, files in SCALAR.items():
        got = program("folds", box, "--grid", 24, "--field", field, "--ps-vertex-mass", "--scalar-dataset", "Tracer", shape=cube(24))
        hold(f"A2 {field} alone", "folds scalar", box, got, only=files)
        hold("A2 ... the streams beside it", "folds", box, got, only=["a_streams", "a_hidden_streams"])

    step = SIDE / 24
    for (x0, x1), (y0, y1), (z0, z1) in (((-3, 5), (20, 30), (7, 12)), ((23, 24), (0, 24), (0, 24)), ((0, 24), (11, 13), (23, 25))):
        window = (x0 * step, x1 * step, y0 * step, y1 * step, z0 * step, z1 * step)
        block = [np.arange(a, b) % 24 for a, b in ((x0, x1), (y0, y1), (z0, z1))]
        shape = [len(b) for b in block]
        got = program("folds", box, "--grid", 24, *ALL, "--grid-window", *window, shape=shape)
        hold(f"A3 the cells {x0}..{x1} {y0}..{y1} {z0}..{z1}", "folds", box, got, only=EVERY, block=block)
        got = program("folds", box, "--grid", 24, *TRACER, "--grid-window", *window, shape=shape)
        hold_scalar("A3 ... a scalar in them", "folds", box, got, block=block)

    both = ("--field", "density_a", "velocity_a", "momentum_a", "dispersion_a")
    for key, options in (("volume", ()), ("fraction", ("--ps-vertex-mass", "--particle-fraction", 0.5, "--seed", 5)), ("interlace", ("--ps-vertex-mass", "--interlace"))):
        got = program("folds", box, "--grid", 16, *(both if key != "interlace" else both[:3]), "--ps-no-diagnostics", *options, shape=cube(16))
        hold(f"A4 {' '.join(map(str, options)) or 'masses by volume'}", key, box, got, limits=smooth if key == "interlace" else limits)

    large = _engine_boxes.sheet("folds", 32)
    planes = (0, 8, 31)
    tiles = {"LAMINA_STACK_PARTITIONS": "4", "LAMINA_STACK_PLANES": "16"}
    hold("A5 32768 particles on 32^3 cells", "large", large, program("folds", large, "--grid", 32, *ALL, shape=cube(32), **tiles), planes=planes)
    hold_scalar("A5 ... a scalar", "large", large, program("folds", large, "--grid", 32, *TRACER, shape=cube(32), **tiles), planes=planes)

    cold = {**box, "v": np.broadcast_to(np.array([250, -120, 60], "f4"), box["v"].shape)}
    spread = ("--field", "density_a", "dispersion_a", "momentum_a", "velocityStd_a", "gradient_a", "--ps-vertex-mass")
    got = program("cold", cold, "--grid", 24, *spread, shape=cube(24))
    most = np.abs(got["a_velDispTensor"]).max() / 250.0 ** 2 if got else np.inf
    check("E1 a cold even flow: no dispersion", most < 1e-9, f"up to {most:.1e} of the velocity squared")
    got = program("folds", box, "--grid", 24, *spread, shape=cube(24))
    hold("E1 folds: the dispersion and the momentum of the sweep", "folds", box, got, only=["a_velDispTensor", "a_velDisp", "a_momentum"])
    check("E1 ... the standard deviation is the root of the dispersion", *(close({"a_velStd": np.sqrt(got["a_velDisp"].astype(float))}, got, lambda _: ("own", 2e-7, 1e-7)) if got else (False, "the run failed")))

    same = program("same", {**box, "s": np.full(len(box["q"]), 3.7e6, "f4")}, "--grid", 24, *TRACER, shape=cube(24))
    check("E2 a scalar of one value: itself, with gradient 0", same is not None and np.array_equal(same["a_scalar"], np.where(same["a_streams"] > 0, np.float32(3.7e6), 0)) and not same["a_scalarGrad"].any())
    got = program("first", {**box, "s": box["v"][:, 0]}, "--grid", 24, *TRACER, "gradient_a", shape=cube(24))
    check("E2 the velocity's first part as a scalar", *(close({"a_scalar": got["a_vel"][..., :1], "a_scalarGrad": got["a_velGradStreams"][..., :3]}, got, lambda name: ("rms", 1e-5, 1e-6)) if got else (False, "the run failed")))

    got = program("first", {**box, "s": box["v"][:, 0]}, "--grid", 24, *(f.replace("_a", "") for f in TRACER), "gradient", exact=False, shape=cube(24), LAMINA_SWEEP_ONLY="1")
    check("E2 ... at the cells' centres", *(close({"scalar": got["vel"][..., :1], "scalarGrad": got["velGrad"][..., :3]}, got, lambda name: ("rms", 1e-5, 1e-6)) if got else (False, "the run failed")))

    core = _engine_boxes.core()

    def few(name):                               # (a cell of the core, where places of 32 bits are off by a hundredth of its size, among a few hundred)
        measure, most, rms = limits(name)
        return measure, max(most, 5e-4), max(rms, 5e-5)

    first, cells = (28, 28, 30), (8, 8, 4)
    truth = _ps_moments_ref.window(core["q"], core["x"], core["v"], SIDE, 64, first, cells, core["m"])
    part = [w * SIDE / 64 for a, k in zip(first, cells) for w in (a, a + k)]
    for more in ((), ("gradient_a", "densityGradient_a", "divergenceRho_a")):
        got = program("core", core, "--grid", 64, "--grid-window", *part, "--field", "density_a", "momentum_a", "velocityRho_a", "dispersion_a", *more, "--ps-vertex-mass", shape=cells)
        check(f"Z1 a zoom on a core of {truth['a_den'].max():.0f} times the mean density{', beside gradients' if more else ''}",
              *(close({k: a for k, a in truth.items() if k in got}, got, few) if got else (False, "the run failed")))

    quiet = _engine_boxes.calm()
    for grid, first, cells in ((256, (50, 51, 52), (6, 6, 6)), (1024, (204, 206, 208), (16, 16, 16))):
        truth = (_ps_moments_ref.window if grid == 256 else _ps_moments_ref.inside_one)(quiet["q"], quiet["x"], quiet["v"], SIDE, grid, first, cells)
        truth = truth["a_velDisp"] if grid == 256 else truth
        part = [w * SIDE / grid for a, k in zip(first, cells) for w in (a, a + k)]
        got = program("calm", quiet, "--grid", grid, "--grid-window", *part, "--field", "density_a", "dispersion_a", "--ps-vertex-mass", shape=cells)
        known, slow = np.isfinite(truth), np.sqrt(truth[np.isfinite(truth)])
        check(f"Z2 {slow.min():.2f} to {slow.max():.2f} km/s in {known.sum()} cells of 1/{grid} of the box, {np.abs(quiet['v']).max():.0f} km/s elsewhere",
              *(close({"a_velDisp": np.where(known, truth, got["a_velDisp"])}, got, lambda _: ("own", 1e-4, 1e-5)) if got and known.sum() > 200 else (False, "the run failed")))

    # H1: sheets that are hard to cut
    spread = ("--field", "density_a", "velocity_a", "gradient_a", "momentum_a", "velocityRho_a", "densityGradient_a", "dispersion_a", "--ps-vertex-mass")
    fast = 250.0
    for name, size in (("even lattice", 0.0), ("folded lattice", 0.3)):
        b = _engine_boxes.walls(16, size)
        for shape in ((16, 16, 16), (50, 48, 5)):
            truth = {k: np.broadcast_to(a, (*shape, a.shape[3])) for k, a in _ps_moments_ref.along_x(b["q"], b["x"], b["v"], SIDE, shape[0]).items()}
            units = {"a_den": 1.0, "a_streams": 1.0, "a_momentum": fast, "a_velDispTensor": fast ** 2, "a_denGrad": shape[0] / SIDE, "a_velGrad": fast * shape[0] / SIDE}
            got = program(name.replace(" lattice", ""), b, "--grid", *shape, *spread, shape=shape)
            check(f"H1 a{'n' if name[0] == 'e' else ''} {name} on {shape[0]} x {shape[1]} x {shape[2]} cells", *(close(truth, got, lambda _: ("rms", 5e-5, 1e-5), units) if got else (False, "the run failed")))
    for along in (0, 1):                                       # (one pair of its walls is a thousandth of a cell thick)
        b = _engine_boxes.walls(16, 1 / 6 * (1 - 3e-4), along, jitter=1e-4)
        first, cells = [28, 29, 30], [8, 6, 4]
        first[along], cells[along] = 30, 4
        truth = _ps_moments_ref.window(b["q"], b["x"], b["v"], SIDE, 64, first, cells)
        part = [w * SIDE / 64 for a, k in zip(first, cells) for w in (a, a + k)]
        got = program("wall" + "xy"[along], b, "--grid", 64, "--grid-window", *part, *spread, shape=cells)
        check(f"H1 thin walls across {'xy'[along]}, up to {truth['a_den'].max():.0f} times the mean density", *(close(truth, got, limits) if got else (False, "the run failed")))
    many = _engine_boxes.walls(64, 0.3)
    got = program("many", many, "--grid", 4, *spread, shape=cube(4))
    mass = float(got["a_den"].mean(dtype=float)) - 1 if got else np.inf
    check("H1 64^3 particles on 4^3 cells: the mean density is 1", abs(mass) < 1e-7, f"{mass:+.1e}")

    # C1: the points' files, in the order of the grids'
    def centres(name, n, *options, box=None, periodic=True):
        points = os.path.join(TMP, "points.f64")
        ((np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * SIDE / n).tofile(points)
        if program(name, box or boxes[name], "--grid", 8, "--field", "density_a", "--ps-no-diagnostics", "--scalar-dataset", "Tracer",
                   "--sample-points", points, "--pts-den-grad", "--pts-vel-grad", "--pts-scalar", *options, shape=cube(8), periodic=periodic) is None:
            return None
        out = {k: np.fromfile(os.path.join(TMP, "run.pts_" + k), "<i4" if k == "streams" else "<f8").reshape(n, n, n, parts) for k, parts in AT_POINTS.items()}
        out["velGrad"] = out["velGrad"].reshape(n, n, n, 3, 3).swapaxes(3, 4).reshape(n, n, n, 9)          # (dv_j/dx_d there, dv_d/dx_j in the grids)
        for k, (parts, kind) in {"stream_offsets": (1, "<u8"), "stream_records": (4, "<f8"), "stream_ids": (4, "<u8"), "stream_lagpos": (3, "<f8")}.items():
            if "--ps-per-stream-ids" in options:
                out[k] = np.fromfile(os.path.join(TMP, "run.pts_" + k), kind).reshape(-1, parts, 1, 1)
        return out

    plain, averages = ("--field", "density", "velocity", "gradient", "divergence", "scalar", "scalarGradient"), ("--field", "density_a", "shear_a", "scalar_a")
    for name in ("folds", "zoom", "clumps"):
        hold(f"C1 {name}, --sample-points at 12^3 centres", name + " centres", boxes[name], centres(name, 12, "--ps-vertex-mass"))
        run = [program(name, boxes[name], "--grid", 12, "--ps-vertex-mass", "--scalar-dataset", "Tracer", "--ps-caustics", *more, exact=False, shape=cube(12), LAMINA_SWEEP_ONLY="1", **env)
               for more, env in (((*plain, "--ps-no-diagnostics"), {}), (plain, {}), (averages, {}), ((*plain, *averages[1:]), {}), ((*plain, *averages[1:], "--particle-store", TMP), {}),
                                 ((*plain, *averages[1:]), {"LAMINA_SWEEP_WRITE": "0"}))]
        named = program(name, boxes[name], "--grid", 12, "--ps-vertex-mass", "--scalar-dataset", "Tracer", *plain, "--point-values", exact=False, shape=cube(12))
        hold("C1 ... the fields without '_a'", name + " centres", boxes[name], run[1], only=["den", "vel", "velGrad", "scalar", "streams"])
        if None in (named, *run):
            check("C1 ... in every way", False, "a run failed")
            continue
        folds = ("caustic", "causticClass")
        same = [a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a) for a, b in
                ((run[0], {k: run[1][k] for k in run[1] if k != "caustic"}), (run[1], {**named, **{k: run[2][k] for k in folds}}), (run[3], {**run[1], **run[2]}), (run[4], run[3]), (run[5], run[3]))]
        check("C1 ... with the folds and the strata of the averages, beside these, from the disk and with the grids in memory: the same bytes", all(same), str(same))
    hold("C1 folds, every stream at 6^3 centres", "folds streams", box, centres("folds", 6, "--ps-vertex-mass", "--ps-per-stream-ids", "--ps-per-stream-lagrangian"))

    # S1: nu pixels by nv, some slices, from one that lies round the box's end
    want = stored.whole("folds") if not stored.missing("folds") else {}
    for (a, u, v), (nu, nv), (u0, v0, first), slices in (((2, 0, 1), (24, 24), (0, 0, 0), ((0, 24),)), ((0, 1, 2), (10, 7), (20, 3, 5), ((0, 3), (6, 7))), ((1, 2, 0), (5, 24), (2, 21, 20), ((0, 9),))):
        label = f"S1 slices {' '.join(f'{b}..{e}' for b, e in slices)} from plane {first} along axis {a}, {nu} x {nv} pixels"
        many = slices[-1][1]
        files = {"density": "<f4", "streams": "<u2", "caustic": "u1"}
        lines = [f"axes {a} {u} {v}", f"pixels {nu} {nv}", f"corner {u0} {v0} {first}", *(f"slices {b} {e}" for b, e in slices)]
        for what, kind in files.items():
            path = os.path.join(TMP, "stack." + what)
            np.zeros(many * nv * nu, kind).tofile(path)
            lines.append(f"{what} {path}")
        with open(os.path.join(TMP, "stack.request"), "w") as f:
            f.write("\n".join(lines) + "\n")
        if program("folds", box, "--grid", 24, "--field", "density_a", "--ps-vertex-mass", "--ps-caustics", "--ps-stack", os.path.join(TMP, "stack.request"), shape=cube(24)) is None or not want:
            check(label, False, "the run failed" if want else "no grid to hold it against")
            continue
        made = np.concatenate([np.arange(b, e) for b, e in slices])
        got = {what: np.fromfile(os.path.join(TMP, "stack." + what), kind).reshape(many, nv, nu)[made] for what, kind in files.items()}
        cells = {a: (made + first) % 24, u: (np.arange(nu) + u0) % 24, v: (np.arange(nv) + v0) % 24}
        part = {k: want[k][..., 0][np.ix_(*(cells[i] for i in range(3)))].transpose(a, v, u) for k in ("a_den", "a_streams", "causticClass")}
        rms, most, _ = off(part["a_den"], got["density"], "own")
        counts = np.abs(got["streams"] - part["a_streams"]).max()             # (whole numbers: the nearest to the cell's average)
        classes = int((got["caustic"] != part["causticClass"]).sum())
        check(label, most < 5e-5 and counts < 0.5001 and classes == 0, f"density {most:.1e}, streams within {counts:.4f}, {classes} classes differ")

    options = ("--ps-annihilation", "--ps-annihilation-error", 0.01, "--ps-annihilation-cap", 1000, "--ps-vertex-mass")
    got, whole = (program("folds", box, "--grid", 16, *options, shape=cube(16), **env) for env in ({}, {"LAMINA_TEST_EXACT_NO_FOOTPRINT": "1"}))
    hold("N1 --ps-annihilation", "annihilation", box, got)
    check("N1 ... the columns that a tetrahedron's clip skips (exact_proj.h) hold nothing of it", got and whole and all(np.array_equal(got[k], whole[k]) for k in got))

    # O1: the particles that a wave took over the box's face are far from their neighbours there: tetrahedra through the whole box
    got = program("folds", box, "--grid", 24, *ALL, shape=cube(24), periodic=False)
    hold("O1 folds, not periodic", "open", box, got, planes=(0, 11, 23))
    hold_scalar("O1 ... a scalar", "open", box, program("folds", box, "--grid", 24, *TRACER, shape=cube(24), periodic=False), planes=(0, 11, 23))
    hold("O1 ... --sample-points at 12^3 centres", "open centres", box, centres("folds", 12, "--ps-vertex-mass", periodic=False))

    for key, name, options in (("streams of cells", "folds", ("--ps-vertex-mass",)), ("streams of cells on the smooth sheet", "lattice", ("--ps-elements", "smooth"))):
        got = program(name, boxes[name], "--grid", 16, "--field", "density_a", "velocity_a", "--ps-no-diagnostics", "--ps-cell-streams", 64, *options, shape=cube(16))
        if got:
            many = np.minimum(np.fromfile(os.path.join(TMP, "run.a_stream_n"), "<u4").astype(int), 64)        # (the last record holds the rest)
            records = np.fromfile(os.path.join(TMP, "run.a_stream_rec"), "<f4").reshape(-1, 5)
            first = np.cumsum(many) - many
            two = np.zeros((many.size, 2, 5), "f4")
            for k in range(2):
                two[many > k, k] = records[first[many > k] + k]
            got["stream_first"], got["stream_second"] = (two[:, k].reshape(16, 16, 16, 5) for k in range(2))
            total = np.bincount(np.repeat(np.arange(many.size), many), records[:, 0], many.size).reshape(16, 16, 16, 1)
            rms, most, _ = off(got["a_den"], total, "own")
            check(f"P1 {key}: up to {many.max()}, their densities add up", many.max() > 7 and most < 1e-5, f"{most:.1e}")
        second = ["a_stream2Den", "stream_second"]
        hold(f"P1 {key}", key, boxes[name], got, only=[k for k in got or () if k not in second], planes=(0, 7, 15))
        hold("P1 ... the second heaviest", key, boxes[name], got, only=second, planes=(0, 7, 15), sums=5e-3)

    sampled = [f for f in FILES if f not in ("momentum_a", "densityGradient_a") and "Rho" not in f]
    got, exact = (program("folds", box, "--grid", 12, *way, "--field", *sampled, "--ps-vertex-mass", exact=not way, shape=cube(12)) for way in (("--subsamples", 2), ()))
    hold("M1 --subsamples 2", "sampled", box, got)
    if got and exact:                                          # (a tetrahedron's mass is shared by the points in it, or falls in the cell of its centre)
        mass, rms = abs(got["a_den"].mean(dtype=float) - 1), np.sqrt(np.mean((got["a_den"].astype(float) - exact["a_den"])**2)) / exact["a_den"].astype(float).std()
        check("M1 ... keeps the mass, near the exact averages", mass < 1e-6 and rms < 0.5, f"mean density 1 + {mass:.1e}, rms difference {rms:.2f} of the density's own")

    # R1: the brute force: nothing is stored
    small = {name: (_engine_boxes.sheet(name, 10, size=0.2), 8) for name in ("folds", "clumps", "zoom")}
    if args.reference:
        small.update({name + " whole": (boxes[name], n) for name in boxes if name != "lattice"})        # (scipy cuts the lattice's equals in another way)
    for name, (b, n) in small.items():
        shape = cube(n)
        for way, options in (("", ("--ps-vertex-mass",)), (", masses by volume", ())):
            if options == () and name != "folds":
                continue
            truth = _ps_moments_ref.averages(b["q"], b["x"], b["v"], SIDE, n, b["m"], b["s"], by_volume=not options)
            got = program(name, b, "--grid", n, "--field", *FILES, *options, shape=shape)
            tracer = program(name, b, "--grid", n, "--field", *SCALAR, *options, "--scalar-dataset", "Tracer", shape=shape)
            both_ = None if got is None or tracer is None else {**{k: a for k, a in tracer.items() if k in ("a_scalar", "a_scalarGrad")}, **got}
            check(f"R1 {name}, {len(b['q'])} particles on {n}^3 cells{way}", *(close({k: a for k, a in truth.items() if k in PARTS}, both_, limits) if both_ else (False, "the run failed")))
            truth = _ps_moments_ref.at_centres(b["q"], b["x"], b["v"], SIDE, n, b["m"], b["s"], by_volume=not options)
            got = centres(name, n, *options, box=b)
            check("R1 ... the values at the centres", *(close({k: truth[k] for k in AT_POINTS}, got, limits) if got else (False, "the run failed")))

    print("-" * 60)
    left = stored.finish()
    if not stored.write:
        check("every stored grid was asked for", not left, left)
    print("RESULT: " + ("FAIL" if failed else "OK"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
