#!/usr/bin/env python3
"""PS-DTFE's sweep on periodic boxes of every kind (_engine_boxes.odd), each held against a brute force that shares nothing with the program
(_ps_moments_ref.py). A run that leaves the sweep ends with an error here (LAMINA_SWEEP_ONLY=1).
  P1-P11  each box in every way: the averages with the particles in memory and from the particle store, on tiles of another size with a wider margin,
          with crowded tiles cut on, and in two windows: the same but for the last digits. Each cell's streams, the slices of '--ps-stack' (these from the
          store, too, with crowded tiles cut on, and some rows at a time), the annihilation signal and the values at the cells' centres
  P3      starts in a small part of the box, more of them: made in a time that goes with their number, and within the memory that the plan says
  P7      bad numbers: an error that names the particle, in every way
  P8      all mass in one cell of a fine grid, the cells' streams there and the slices of a stack through it: sums in coarser units
  P13     no room on the disk: the particles go to memory; more particles than memory has numbers for: they go to the disk, or, where the store does not
          take the run, in partitions
  P14     holes in the starts of a few spacings (one of the boxes above); and a grid of one cell
Usage: tests/ps_boxes_test.py [--no-build] [--binary PS-DTFE] [KIND ...]"""
import argparse
import os
import re
import resource
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

import _engine_boxes
import _ps_moments_ref
from _grids import close, off
from ps_test_helpers import DOUBLE, binary, make_cmd, require

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from dtfelib import Estimator       # noqa: E402

TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "ps_boxes_test")
SIDE = _engine_boxes.SIDE
ROWS = 7e7        # (bytes for which a stack of 512^2 pixels takes several sweeps)
FIELDS = ("--field", "density_a", "velocity_a", "dispersion_a", "gradient_a")
AVERAGES = {"a_den": 1, "a_streams": 1, "a_vel": 3, "a_velDispTensor": 6, "a_velGrad": 9}
CENTRES = {"den": 1, "vel": 3, "streams": 1}
failed = 0
said = ""       # (what the last run wrote)


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def limits(name):
    """How near the brute force: the measure, the largest difference of a cell and the rms (as in ps_fields_test.py; between tetrahedra as long as the
    box more is lost to 32-bit places)"""
    return {"a_den": ("own", 1e-4, 1e-5), "a_streams": ("own", 1e-4, 1e-5), "a_vel": ("rms", 5e-5, 1e-5), "a_velDispTensor": ("rms", 1e-3, 1e-4), "a_velGrad": ("rms", 5e-3, 5e-4),
            "streams": ("count", 0, 0), "den": ("rms", 2e-4, 5e-5), "vel": ("rms", 2e-4, 5e-5), "a_annihilationSame": ("own", 1e-4, 1e-5)}[name]


def run(ps, path, *options, exact=True, **env):
    """The run's files by their endings, or its last words"""
    for file in os.listdir(TMP):
        if file.startswith("run."):
            os.unlink(os.path.join(TMP, file))
    # (a program's peak memory begins with that of the process it comes from: a shell's, not this one's)
    p = subprocess.run(["sh", "-c", '"$@"; exit $?', "sh", ps, path, os.path.join(TMP, "run"), "--input-format", "105", *(["7", "6"] if path.endswith("heavy.hdf5") else []), "--mpc-unit", "1", "--periodic", "--ps-vertex-mass",
                        *(["--exact"] if exact else []), *map(str, options)],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, env={**os.environ, "LAMINA_SWEEP_ONLY": "1", "LAMINA_PARTICLE_STORE_KEEP_GB": "0", **env})
    global said
    said = p.stdout + p.stderr
    if p.returncode:
        lines = said.splitlines()
        return "\n".join([line for line in lines[:-6] if " refused: " in line] + lines[-6:])       # (a stack's refusal comes before its summary)
    out = {}
    for file in os.listdir(TMP):
        if file.startswith("run.") and not file.startswith("run.runlog"):
            with open(os.path.join(TMP, file), "rb") as f:
                out[file[4:]] = f.read()
    return out


def grids(files, parts, grid):
    return {k: np.frombuffer(files[k], "<f4").reshape(grid, grid, grid, n) for k, n in parts.items() if k in files}


def every_way(ps, label, name, n, grid):
    box = _engine_boxes.odd(name, n)
    path = _engine_boxes.write(os.path.join(TMP, name.replace(" ", "_") + ".hdf5"), box)
    q, x, v, m = (box[k] for k in "qxvm")
    label = f"{label} {name}, {len(q)} particles on {grid}^3 cells"
    whole = run(ps, path, "--grid", grid, *FIELDS)
    if isinstance(whole, str):
        return check(label, False, whole)
    truth = _ps_moments_ref.averages(q, x, v, SIDE, grid, m)
    got = grids(whole, AVERAGES, grid)
    check(label, *close({k: truth[k] for k in AVERAGES}, got, limits))
    check("... the mass adds up", abs(got["a_den"].mean(dtype=float) - 1) < 1e-6, f"mean density 1 {got['a_den'].mean(dtype=float) - 1:+.1e}, up to {got['a_streams'].max():.0f} streams")
    cut = {"LAMINA_TEST_PARTITION_POINTS": str(4 * len(q)), "LAMINA_STACK_PARTITIONS": "4"}
    ways = [("from the particle store", ("--particle-store", TMP), {}), ("on other tiles, padded by more", (), {"LAMINA_STACK_PARTITIONS": "3", "LAMINA_FLAT_PADDING": "6"})]
    if name in ("heavy", "cluster"):
        ways += [("with the crowd's tiles cut on", ("--verbose", 3), cut), ("with these from the particle store", ("--particle-store", TMP, "--verbose", 3), cut)]
    for how, options, env in ways:
        other = run(ps, path, "--grid", grid, *FIELDS, *options, **env)
        check("... " + how, *((False, other) if isinstance(other, str) else close(got, grids(other, AVERAGES, grid), lambda name: ("rms", 2e-6, 2e-7))))
        if env is cut and name == "heavy" and not isinstance(other, str):          # (the cluster's particles are the box's that is tiled)
            tiles = int(re.search(r", (\d+) partitions", said)[1])
            check("... which makes more of them", tiles > 64, f"{tiles} in place of 64")
    step = SIDE / grid
    for lo, hi in (((-2, 3, grid // 2), (3, 7, grid + 1)), ((grid // 3, 0, 0), (grid // 3 + 1, grid, grid))):
        part = run(ps, path, "--grid", grid, *FIELDS, "--grid-window", *(k * step for pair in zip(lo, hi) for k in pair))
        cells = np.ix_(*(np.arange(a, b) % grid for a, b in zip(lo, hi)))
        shape = tuple(b - a for a, b in zip(lo, hi))
        if isinstance(part, str):
            check(f"... the window {lo} .. {hi}", False, part)
            continue
        wrong = {k: float(np.abs(np.frombuffer(part[k], "<f4").reshape(*shape, n) - got[k][cells]).max() / np.abs(got[k]).max()) for k, n in AVERAGES.items()}
        check(f"... the window {lo} .. {hi} is that part of the grid", max(wrong.values()) < 1e-6, f"{max(wrong.values()):.1e}")
    at = run(ps, path, "--grid", grid, "--field", "density", "velocity", "--point-values", exact=False)
    if isinstance(at, str):
        check("... the values at the cells' centres", False, at)
    else:
        truth = _ps_moments_ref.at_centres(q, x, v, SIDE, grid, m)
        check("... the values at the cells' centres", *close({k: truth[k] for k in CENTRES}, grids(at, CENTRES, grid), limits))
    # (points take a tetrahedron at its shortest across the box's faces: not for boxes with some of half a box, nor for starts three boxes away. dtfelib
    # reads one type of particles)
    if not isinstance(at, str) and name not in ("heavy", "cluster", "long", "far", "far apart"):
        axis = (np.arange(grid) + 0.5) * step
        with Estimator(path, binary=ps, mpc_unit=1, options=["--ps-vertex-mass"], env={"LAMINA_SWEEP_ONLY": "1"}) as server:
            point = server.grid(axis, axis, axis)
        mine = {"den": point.density[..., None], "vel": point.velocity, "streams": point.streams[..., None]}
        check("... a server's points there", *close({k: truth[k] for k in CENTRES}, mine, limits))

    truth = _ps_moments_ref.cell_streams(q, x, v, SIDE, grid, m)
    for how, options, env in [("", (), {}), *ways]:
        files = run(ps, path, "--grid", grid, "--field", "density_a", "velocity_a", "--ps-cell-streams", 1000000, *options, **env)
        check(" ".join(["... each cell's streams", how]).rstrip(), *((False, files) if isinstance(files, str) else
                                                                 _ps_moments_ref.hold_streams(grid ** 3, truth, np.frombuffer(files["a_stream_n"], "<u4"), np.frombuffer(files["a_stream_rec"], "<f4"))))
    for how, options, env in [("", (), {}), *ways]:
        planes = stack(ps, path, grid, *options, further=True, **env)
        if isinstance(planes, str):
            check(" ".join(["... its slices", how]).rstrip(), False, planes)
            continue
        spread = got["a_velDispTensor"][..., [0, 3, 5]].sum(-1)
        true = {"density": got["a_den"][..., 0], "velocity": got["a_vel"], "dispTrace": np.sqrt(np.maximum(spread, 0)), "velDiv": got["a_velGrad"][..., [0, 4, 8]].sum(-1)}
        far = {k: off(a, planes[k], "own" if k == "density" else "rms")[1] for k, a in true.items()}
        check(" ".join(["... its slices are the grid's", how]).rstrip(), far["density"] < 1e-5 and max(far.values()) < 2e-4, ", ".join(f"{k} {a:.1e}" for k, a in far.items()))
    signal = run(ps, path, "--grid", grid, "--ps-annihilation", "--ps-annihilation-error", 0.05, "--ps-annihilation-cap", 0, exact=False)
    if isinstance(signal, str):
        check("... the annihilation signal", False, signal)
    else:
        truth = {"a_annihilationSame": _ps_moments_ref.same_stream(q, x, SIDE, grid, m)}
        check("... the annihilation signal within streams", *close(truth, grids(signal, {"a_annihilationSame": 1}, grid), limits))


def slices(ps, path, grid, first, last, *options, further=False, memory=None, **env):
    """The slices first .. last - 1 of a stack by their names, each (slice, y, x[, part]), or its last words. 'further': the velocity, the dispersion and the
    divergence too"""
    files = {"density": ("<f4", ()), "streams": ("<u2", ()), **({"velocity": ("<f4", (3,)), "dispTrace": ("<f4", ()), "velDiv": ("<f4", ())} if further else {})}
    with open(os.path.join(TMP, "stack.request"), "w") as f:
        f.write(f"axes 2 0 1\npixels {grid} {grid}\ncorner 0 0 {first}\nslices 0 {last - first}\n" + (f"memory {memory:.0f}\n" if memory else ""))
        for what, (kind, parts) in files.items():
            f.write(f"{what} {TMP}/stack.{what}\n")
            np.zeros((last - first, grid, grid, *parts), kind).tofile(os.path.join(TMP, "stack." + what))
    end = run(ps, path, "--grid", grid, "--field", "density_a", *(("velocity_a", "dispersion_a", "divergence_a") if further else ()), "--ps-stack", os.path.join(TMP, "stack.request"), *options, **env)
    return end if isinstance(end, str) else {what: np.fromfile(os.path.join(TMP, "stack." + what), kind).reshape(last - first, grid, grid, *parts) for what, (kind, parts) in files.items()}


def stack(ps, path, grid, *options, **more):
    """All slices of a stack by their names, as the grid's (x, y, slice[, part]), or its last words"""
    end = slices(ps, path, grid, 0, grid, *options, **more)
    return end if isinstance(end, str) else {what: np.moveaxis(a, (0, 1, 2), (2, 1, 0)) for what, a in end.items() if what != "streams"}


def bad_numbers(ps):
    box = _engine_boxes.odd("far", 10)
    n = len(box["q"])
    first = np.ones(n, "f4")
    first[:2] = 2, 3                               # (three kinds of mass stand particle by particle)
    for what, key, row, value, words in (("a velocity that is not a number", "v", 17, np.nan, "the velocity of the particle with ID 18 is no finite number"),
                                         ("an infinite velocity", "v", 640, np.inf, "the velocity of the particle with ID 641 is no finite number"),
                                         ("a particle without mass", "m", 5, 0, "the particle with ID 6 has no mass"),
                                         ("a mass that is not a number", "m", 5, np.nan, "the mass of the particle with ID 6 is no finite number"),
                                         ("a place that is not a number", "x", 5, np.nan, "position coordinate"),
                                         ("a start that is not a number", "q", 5, np.nan, "position coordinate"),
                                         ("no mass at all", "m", slice(None), 0, "the particles have no mass"),
                                         ("all starts in a plane", "q", (slice(None), 2), 50, "all initial positions have the same z"),
                                         ("no particle", None, 0, 0, "no particles")):
        one = {**box, "m": first.copy(), "q": box["q"].copy(), "x": box["x"].copy(), "v": box["v"].copy()}
        if key:
            one[key][row] = value
        path = _engine_boxes.write(os.path.join(TMP, "bad.hdf5"), one) if key else empty(os.path.join(TMP, "bad.hdf5"))
        if key == "m" and not one["m"].any():
            with h5py.File(path, "r+") as f:
                f["PartType1/Masses"] = one["m"]
        ways = {"averages": run(ps, path, "--grid", 8, "--field", "density_a"), "from the particle store": run(ps, path, "--grid", 8, "--field", "density_a", "--particle-store", TMP),
                "values at the centres": run(ps, path, "--grid", 8, "--field", "density", "--point-values", exact=False), "a stack": stack(ps, path, 8),
                "annihilation": run(ps, path, "--grid", 8, "--ps-annihilation", exact=False)}
        if words.endswith("the same z"):
            ways["a server of points"], ways["a run in partitions"] = run(ps, path, "--serve", exact=False), run(ps, path, "--grid", 8, "--field", "density_a", "--partition", 2, 2, 2, LAMINA_SWEEP_ONLY="0")
        wrong = [how for how, end in ways.items() if not isinstance(end, str) or words not in " ".join(end.split())]
        check(f"P7 {what}: each way says '{words}'", not wrong, "; ".join(f"{how}: {ways[how] if isinstance(ways[how], str) else 'makes a grid'}" for how in wrong))


def empty(path):
    _engine_boxes.write(path, _engine_boxes.odd("far", 10))
    with h5py.File(path, "r+") as f:
        f["Header"].attrs["NumPart_ThisFile"] = f["Header"].attrs["NumPart_Total"] = np.zeros(6, np.int64)
        for name in list(f["PartType1"]):
            kept = f["PartType1"][name][:0]
            del f["PartType1"][name]
            f["PartType1"][name] = kept
    return path


def one_cell(ps):
    """512^3 cells, whose mass is all in one: 2^27 times the mean, twice what sums in units of 2^-36 hold. The 64^3 cells around it are one cell of the grid of 8^3"""
    box = _engine_boxes.odd("point", 12)
    path = _engine_boxes.write(os.path.join(TMP, "point.hdf5"), box)
    truth = _ps_moments_ref.averages(box["q"], box["x"], box["v"], SIDE, 8, box["m"])
    points = os.path.join(TMP, "points.txt")
    np.savetxt(points, np.array([[50.1, 50.1, 50.1], [20.0, 30.0, 40.0]]))
    for how, options in (("in memory", ()), ("from the particle store", ("--particle-store", TMP)), ("with sample points", ("--sample-points", points, "--ps-per-stream"))):
        fine = run(ps, path, "--grid", 512, "--field", "density_a", "velocity_a", "--grid-window", *(3 * (50, 62.5)), *options)
        if isinstance(fine, str):
            check(f"P8 all mass in one cell, {how}", False, fine)
            continue
        den, streams, vel = (np.frombuffer(fine[k], "<f4").reshape(64, 64, 64, -1).astype(float) for k in ("a_den", "a_streams", "a_vel"))
        at = {"a_den": den.mean(axis=(0, 1, 2)), "a_streams": streams.mean(axis=(0, 1, 2)), "a_vel": (vel * streams).sum(axis=(0, 1, 2)) / streams.sum()}
        off_by = {k: float(np.abs(at[k] / truth[k][4, 4, 4] - 1).max()) for k in at}
        check(f"P8 all mass in one cell, {how}: {den.max():.3g} times the mean", den.max() > 2 ** 26 and max(off_by.values()) < 1e-5 and "begins again" in said,
              ", ".join(f"{k} {v:.1e}" for k, v in off_by.items()))
    plain = run(ps, path, "--grid", 8, "--field", "density_a", "--sample-points", points, "--ps-per-stream")
    names = [k for k in plain if not k.startswith("a_") and "runlog" not in k] if not isinstance(plain, str) else []
    check("... its points are those of a run that begins once", bool(names) and not isinstance(fine, str) and all(plain[k] == fine.get(k) for k in names), ", ".join(names))
    if isinstance(fine, str):
        return
    first, last = 250, 262                                                         # (the mass is in slice 256 and its neighbours)
    for how, options, memory in (("", (), None), (" from the particle store", ("--particle-store", TMP), None), (" some rows at a time", (), ROWS), (" some rows at a time from the store", ("--particle-store", TMP), ROWS)):
        end = slices(ps, path, 512, first, last, *options, memory=memory)
        if isinstance(end, str):
            check(f"... slices through it{how}", False, end)
            continue
        at = {"density": end["density"][6:, 256:320, 256:320], "window": den[..., 0].transpose(2, 1, 0)[:last - 256]}
        wrong, sweeps = float(np.abs(at["density"] - at["window"]).max() / den.max()), said.count("PS-DTFE stack: sweep ")
        check(f"... slices through it ('--ps-stack'){how}", wrong < 1e-6 and at["density"].max() > 2 ** 26 and "begins again" in said and (sweeps > 1) == bool(memory),
              f"{wrong:.1e}, up to {at['density'].max():.3g} times the mean{f', {sweeps} sweeps' if memory else ''}")
    streams = run(ps, path, "--grid", 512, "--field", "density_a", "velocity_a", "--grid-window", *(3 * (50, 62.5)), "--ps-cell-streams", 1000000)
    if isinstance(streams, str):
        check("... the cells' streams", False, streams)
        return
    records, many = np.frombuffer(streams["a_stream_rec"], "<f4").reshape(-1, 5).astype(float), np.frombuffer(streams["a_stream_n"], "<u4")
    sums = np.bincount(np.repeat(np.arange(len(many)), many), records[:, 0], len(many))
    wrong = float(np.abs(sums - den.ravel()).max() / den.max())
    check("... the cells' streams add up to the density", wrong < 1e-6 and "begins again" in said, f"{wrong:.1e}, up to {many.max()} in a cell")


def many(ps):
    """Boxes whose starts fill a small part of it: sphere after sphere asks for the nearest particles of a crowd. Some 10 seconds of a processor each; 40
    times that where every sphere looks through the crowd"""
    lattice = _engine_boxes.odd("cluster", 24)
    lattice["q"] = np.float32(22 + 0.06 * _engine_boxes.lattice(24))
    for how, box, options in (("of 0.06 of it, on a lattice", lattice, ()), ("of 0.06 of it", _engine_boxes.odd("cluster", 40), ()),
                              ("... from the particle store", _engine_boxes.odd("cluster", 40), ("--particle-store", TMP)), ("of half of it", half(64), ())):
        path = _engine_boxes.write(os.path.join(TMP, "many.hdf5"), box)
        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
        got = run(ps, path, "--grid", 32, "--field", "density_a", *options)
        took = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - before
        if isinstance(got, str):
            check(f"P3 starts in a part {how}", False, got)
            continue
        mean = np.frombuffer(got["a_den"], "<f4").mean(dtype=float)
        check(f"P3 starts in a part {how}, {len(box['q'])} particles", abs(mean - 1) < 1e-7 and took < 100, f"{took:.0f} s of a processor, mean density 1 {mean - 1:+.1e}")
        planned, peak = map(float, re.search(r"([\d.]+) GB predicted \(auto-tune\) vs ([\d.]+) GB measured", said).groups())
        check("... within the memory it planned", peak < planned + 0.05, f"{peak:.2f} GB of {planned:.2f} GB")


def half(n):
    box = _engine_boxes.sheet("folds", n, 0.05)
    move = box["x"] - box["q"]
    box["q"] = np.float32(box["q"] * np.float32((0.5, 1, 1)))
    box["x"] = box["q"] + move
    return box


def room(ps):
    box = _engine_boxes.odd("far", 24)
    path = _engine_boxes.write(os.path.join(TMP, "room.hdf5"), box)
    whole = run(ps, path, "--grid", 8, "--field", "density_a", "velocity_a")
    n = len(box["q"])
    for how, options, env, words in (("the store has no room for its copies", ("--particle-store", TMP), {"LAMINA_PARTICLE_STORE_GB": f"{n * 20 / 1e9:.6f}"}, "read into memory after all"),
                                     ("more than memory has numbers for", (), {"LAMINA_TEST_MOST_PARTICLES": str(n - 1)}, "they go to disk")):
        other = run(ps, path, "--grid", 8, "--field", "density_a", "velocity_a", *options, **env)
        ok = not isinstance(whole, str) and not isinstance(other, str) and words in " ".join(said.split())
        check(f"P13 {how}: the same grid", *((False, other if isinstance(other, str) else "it does not say so") if not ok
                                             else close(grids(whole, AVERAGES, 8), grids(other, AVERAGES, 8), lambda name: ("rms", 2e-6, 2e-7))))
    # what the store does not take goes in partitions, which have no such numbers
    few = {"LAMINA_TEST_MOST_PARTICLES": str(n - 1), "LAMINA_SWEEP_ONLY": "0"}
    twice = run(ps, path, "--grid", 8, "--field", "density_a", "--interlace")
    for how, options, env, words, same in (("the store is off", ("--particle-store", "off"), {}, "'--particle-store off'", whole),
                                           ("no folder has the room", (), {"LAMINA_PARTICLE_STORE_KEEP_GB": "1e9"}, "no folder has the room", whole),
                                           ("'--interlace'", ("--interlace",), {}, "'--interlace' takes the particles twice", twice),
                                           ("'--interlace' with a store named", ("--interlace", "--particle-store", TMP), {}, "'--interlace' takes the particles twice", twice)):
        other = run(ps, path, "--grid", 8, "--field", "density_a", *options, **few, **env)
        ok = not isinstance(same, str) and not isinstance(other, str) and words in " ".join(said.split()) and "in partitions instead" in said
        one = {"a_den": 1}
        check(f"... {how}: in partitions, the same grid", *((False, other if isinstance(other, str) else "it does not say so") if not ok
                                                            else close(grids(same, one, 8), grids(other, one, 8), lambda name: ("rms", 2e-6, 2e-7))))
    both = [run(ps, path, "--grid", 8, "--field", "density", "density_a", **env) for env in ({}, {"LAMINA_TEST_MOST_PARTICLES": str(n - 1)})]
    ok = not any(isinstance(files, str) for files in both) and "they go to disk" in " ".join(said.split())
    check("P13 ... for the values at the centres and the averages: the same grids", *((False, "; ".join(files for files in both if isinstance(files, str)) or "it does not say so") if not ok
          else close(*(grids(files, {"a_den": 1, "den": 1}, 8) for files in both), lambda name: ("rms", 2e-6, 2e-7))))
    memory, disk = stack(ps, path, 8), stack(ps, path, 8, LAMINA_TEST_MOST_PARTICLES=str(n - 1))
    ok = not isinstance(memory, str) and not isinstance(disk, str) and "they go to disk" in " ".join(said.split())
    check("P13 ... for a stack of slices: the same slices", *((False, disk if isinstance(disk, str) else "it does not say so") if not ok else close(memory, disk, lambda name: ("rms", 2e-6, 2e-7))))
    points = run(ps, path, "--grid", 8, "--field", "density", "--point-values", exact=False)
    other = run(ps, path, "--grid", 8, "--field", "density", "--point-values", exact=False, LAMINA_TEST_MOST_PARTICLES=str(n - 1))
    ok = not isinstance(points, str) and not isinstance(other, str) and "they go to disk" in " ".join(said.split())
    check("P13 '--point-values' for more than memory has numbers for: the same grid", ok and points["den"] == other["den"], other if isinstance(other, str) else "" if ok else "it does not say so")
    end = run(ps, path, "--grid", 8, "--field", "density", "--point-values", "--particle-store", "off", exact=False, **few)
    check("... with the store off it says how many, and what keeps them off the disk", isinstance(end, str) and str(n) in end and "'--particle-store off'" in end,
          " ".join(line for line in end.splitlines() if "ERROR" in line) if isinstance(end, str) else "it makes a grid")


def one_cell_grid(ps):
    """(The mean of a gradient over the box is 0: nothing to hold it against)"""
    box = _engine_boxes.odd("holes", 24)
    path = _engine_boxes.write(os.path.join(TMP, "holes.hdf5"), box)
    end = run(ps, path, "--grid", 1, *FIELDS)
    check("P14 a grid of one cell", *((False, end) if isinstance(end, str) else
                                      close({k: v for k, v in _ps_moments_ref.averages(box["q"], box["x"], box["v"], SIDE, 1, box["m"]).items() if k in AVERAGES and k != "a_velGrad"},
                                            grids(end, AVERAGES, 1), limits)))


OTHERS = {"many": many, "bad": bad_numbers, "point": one_cell, "room": room, "one cell": one_cell_grid}
KINDS = {"hole": ("P1", 14, 10), "heavy": ("P2", 12, 10), "cluster": ("P3", 12, 6), "long": ("P4", 8, 6), "row": ("P5", 12, 10), "far": ("P9", 12, 10), "tiny": ("P10", 12, 10),
         "far apart": ("P11", 14, 10), "holes": ("P14", 24, 8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--binary", default=None)
    ap.add_argument("kinds", nargs="*")
    args = ap.parse_args()
    if DOUBLE:
        print("SKIP: the double-precision build has no such sweep")
        return
    ps = os.path.abspath(args.binary or binary("PS-DTFE"))
    if not args.no_build and not args.binary:
        subprocess.run(make_cmd(), check=True, stdout=subprocess.DEVNULL)
    require(ps)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n PS-DTFE: periodic boxes of every kind in one sweep\n" + "=" * 60)
    for name, (label, n, grid) in KINDS.items():
        if not args.kinds or name in args.kinds:
            every_way(ps, label, name, n, grid)
    for name, part in OTHERS.items():
        if not args.kinds or name in args.kinds:
            part(ps)
    print("-" * 60)
    print("RESULT: " + ("FAIL" if failed else "OK"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
