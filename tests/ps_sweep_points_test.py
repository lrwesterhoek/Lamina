#!/usr/bin/env python3
"""What PS-DTFE's sweep of the box (src/dtfe/ps_plane_sweep.cc) makes of its tessellations beside the grid: the values at the points of
'--sample-points', and with '--flat-mesh' a compact copy of each partition for later clicks and zooms. A run in partitions
(LAMINA_PS_SWEEP=0) makes the same as long as there are any.
  P1  the points: every file the same bytes as in partitions of the same cut; with another cut the same streams and the numbers to
      1e-10; the grids beside them
  P2  ... on 1, 4 and 12 threads, with few planes in memory, and with the particles on disk
  P3  ... of a run whose '--grid-window' leaves most of the partitions out: points in it, around it, on its faces and on the box's
  P4  a sweep that gives up at its last partitions, when the others have answered: no stream counts twice
  P5  the copies: the names and the bytes of a run in partitions of the same cut; the next run writes none, nor one in partitions; the
      cut of a folder is taken over
  P6  ... a server and a zoom answer from them, and write none
  P7  ... a run that is killed on its way leaves whole files only: a server makes the others, the next run finds those that are there
  P8  ... a sweep that gives up: the partitions take its cut, and its files count; no room on the disk: the grids are complete
  P9  the plan of the memory counts the points, also those that are not made yet (LAMINA_AUTO_PTS_N), with the streams that the particles
      have at them: a run at many streams stays below it, and one over the budget says so
  P10 a folder of 5,000 copies: how long a run and a server take to look through it, and the server's first answer
Usage: tests/ps_sweep_points_test.py [--no-build]"""

import argparse
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np

from generate_ps_test_data import write_snapshot
from ps_test_helpers import DOUBLE, ROOT, binary, make_cmd, require, run

sys.path.insert(0, os.path.join(ROOT, "python"))
from dtfelib import Estimator

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "ps_sweep_points_test")
BOX = 100.
SWEEP = "the exact averages in one sweep of the box"
GRIDS = ("--field", "density_a", "velocity_a")
MORE = ("--pts-den-grad", "--pts-vel-grad", "--ps-per-stream", "--ps-per-stream-ids", "--ps-per-stream-lagrangian", "--ps-caustics")
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def snapshot(name, *options):
    path = os.path.join(TMP, name + ".hdf5")
    run([sys.executable, os.path.join(HERE, "generate_ps_test_data.py"), "--out", path, "--box", str(BOX), *map(str, options)], echo=None, quiet=True)
    return path


def program(snap, tag, *options, sweep=None, **env):
    """The run's files by their endings (bytes), and what it printed."""
    for file in glob.glob(os.path.join(TMP, tag + ".*")):
        os.unlink(file)
    env = {**{k: v for k, v in os.environ.items() if k != "LAMINA_PS_SWEEP"}, "LAMINA_PARTICLE_STORE_KEEP_GB": "0", **{k: str(v) for k, v in env.items()}}
    if sweep is not None:
        env["LAMINA_PS_SWEEP"] = str(sweep)
    p = subprocess.run([os.path.abspath(binary()), snap, os.path.join(TMP, tag), "--input-format", "105", "--mpc-unit", "1", "--periodic", *map(str, options)],
                       capture_output=True, text=True, env=env)
    files = {}
    for file in sorted(glob.glob(os.path.join(TMP, tag + ".*"))):
        if ".runlog" not in os.path.basename(file):
            with open(file, "rb") as f:
                files[os.path.basename(file)[len(tag):]] = f.read()
    return files, " ".join(re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + p.stderr).split())


def split(files):
    points = {end: data for end, data in files.items() if end.startswith(".pts_")}
    return points, {end: data for end, data in files.items() if end not in points}


def apart(a, b, unit):
    """The largest difference of two outputs over the rms, or infinity: other files, sizes, counts or IDs."""
    if a.keys() != b.keys() or not a:
        return np.inf
    worst = 0.
    for end in a:
        if a[end] == b[end]:
            continue
        if len(a[end]) != len(b[end]) or any(s in end for s in (".pts_streams", "ids", "offsets", "caustic")):
            return np.inf
        x, y = np.frombuffer(a[end], unit), np.frombuffer(b[end], unit)
        worst = max(worst, float(np.abs(x - y).max() / np.sqrt(np.mean(np.square(y, dtype=float)))))
    return worst


def copies(folder):
    """The copies in a folder by their names (a digest of the bytes: a run counts the memory of the test that starts it as its own), and
    its other files: the record of the whole box, for a zoom."""
    found, others = {}, {}
    for name in os.listdir(folder):
        with open(os.path.join(folder, name), "rb") as f:
            (found if name.endswith(".flat") else others)[name] = hashlib.sha256(f.read()).digest()
    return found, others


def stamps(folder):
    return {f: os.stat(os.path.join(folder, f)).st_mtime_ns for f in os.listdir(folder)}


def random_waves(name, far, n=64):
    """A snapshot whose particles have moved by 'far' Mpc (rms) in a field with waves of every length: many streams at most points."""
    path, r = os.path.join(TMP, name + ".hdf5"), np.random.default_rng(4)
    k = np.array(np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n, BOX / n)] * 2, 2 * np.pi * np.fft.rfftfreq(n, BOX / n), indexing="ij"))
    k2 = (k ** 2).sum(0)
    k2[0, 0, 0] = np.inf
    wave = np.fft.rfftn(r.normal(size=(n, n, n))) * k2 ** -1.1
    d = np.stack([np.fft.irfftn(1j * a * wave, s=(n, n, n), axes=(0, 1, 2)).ravel() for a in k], 1)
    d *= far / np.sqrt((d ** 2).mean())
    q = np.stack([a.ravel() for a in np.meshgrid(*[np.arange(n) * BOX / n] * 3, indexing="ij")], 1)
    q = (q + r.normal(0, 0.1 * BOX / n, q.shape)) % BOX
    write_snapshot(path, q, np.mod(q + d, BOX).astype(np.float32) % np.float32(BOX), 70. * d, BOX, 1.)
    return path


def denser(snap, low, side, n):
    """The snapshot with n more particles that start in a cube, moved as the nearest of those before: the partition there has more points than any other"""
    path = snap.replace(".hdf5", "_denser.hdf5")
    shutil.copy(snap, path)
    with h5py.File(path, "a") as f:
        g = f["PartType1"]
        q = g["InitialCoordinates"][:]
        more = np.random.default_rng(3).uniform(low, np.add(low, side), (n, 3))
        near = np.array([np.argmin(((q - a) ** 2).sum(1)) for a in more])
        new = {"InitialCoordinates": more, "Coordinates": (g["Coordinates"][:][near] + more - q[near]) % BOX, "ParticleIDs": np.arange(len(q) + 1, len(q) + n + 1)}
        for key in list(g):
            value = g[key][:]
            del g[key]
            g[key] = np.concatenate([value, new.get(key, value[near]).astype(value.dtype)])
        for key in ("NumPart_ThisFile", "NumPart_Total"):
            f["Header"].attrs[key] = np.array([0, len(q) + n, 0, 0, 0, 0])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    if DOUBLE:
        print("SKIP: the sweep is of the single-precision build")
        return
    if not ap.parse_args().no_build:
        subprocess.run(make_cmd(), check=True, stdout=subprocess.DEVNULL)
    require(binary())
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n PS-DTFE: points and kept tessellations from the sweep of the box\n" + "=" * 60)
    rng = np.random.default_rng(7)

    def points(name, p):
        path = os.path.join(TMP, name + ".bin")
        np.asarray(p, "<f8").tofile(path)
        return path

    def folder(name):
        path = os.path.join(TMP, name)
        os.makedirs(path)
        return path

    waves = snapshot("waves", "--n", 40, "--crossed-waves", "--amplitude-factor", 2.5, "--jitter-frac", 0.1)
    third = {"LAMINA_STACK_PARTITIONS": 3}
    parts = ("--partition", 3, 3, 3)
    u = np.arange(0, 100, 6.25)
    scattered = np.concatenate([rng.uniform(0, BOX, (20000, 3)),
                                np.stack([a.ravel() for a in np.meshgrid(u, u, [0., 33.333333, 50., 100.])], 1),          # (the box's faces, the partitions' edges)
                                rng.normal(50., 1.5, (4000, 3))])
    lattice = np.stack([a.ravel() for a in np.meshgrid((np.arange(128) + .5) / 1.28, (np.arange(128) + .5) / 1.28, [48.7], indexing="ij")], 1)

    print("\n>> P1: the points")
    kept = {}
    for name, p in (("scattered", scattered), ("plane", lattice)):
        options = ("--grid", 32, *GRIDS, "--sample-points", points(name, p), *MORE)
        files, said = program(waves, "p1", *options, **third)
        other, _ = program(waves, "p1b", *options, *parts)
        kept[name] = files
        pts, theirs = split(files)[0], split(other)[0]
        check(f"P1 {name}: the {len(pts)} files' bytes in partitions of the same cut", SWEEP in said and len(pts) > 8 and pts == theirs,
              f"{sorted(e for e in pts if pts[e] != theirs.get(e))}{sorted(theirs.keys() ^ pts.keys())}")
        far = apart(split(files)[1], split(other)[1], np.float32)
        check(f"P1 {name}: the grids beside them", far < 2e-5, f"{far:.1e} of the rms")
        files, said = program(waves, "p1", *options)
        far = max(apart({e: d}, {e: pts.get(e, b"")}, np.float64) for e, d in split(files)[0].items())
        check(f"P1 {name}: with the sweep's own cut", SWEEP in said and split(files)[0].keys() == pts.keys() and far < 1e-10, f"{far:.1e} of the rms")
    options = ("--grid", 32, *GRIDS, "--sample-points", os.path.join(TMP, "scattered.bin"), *MORE, "--ps-vertex-mass")
    files, said = program(waves, "p1", *options, **third)
    other, _ = program(waves, "p1b", *options, *parts)
    check("P1 --ps-vertex-mass: the bytes in partitions of the same cut", SWEEP in said and split(files)[0] == split(other)[0] and split(files)[0][".pts_den"] != kept["scattered"][".pts_den"])
    plain, said = program(waves, "p1", "--grid", 32, *GRIDS, "--ps-caustics", **third)
    far = apart(plain, split(kept["scattered"])[1], np.float32)
    check("P1 the grids of a run without points", far < 1e-6, "the same bytes" if far == 0. else f"{far:.1e} of the rms")

    print("\n>> P2: threads, planes, disk")
    options = ("--grid", 32, *GRIDS, "--sample-points", os.path.join(TMP, "scattered.bin"), *MORE)
    disk = folder("disk")
    for label, more, env in (("1 thread", (), dict(OMP_NUM_THREADS=1)), ("4 threads", (), dict(OMP_NUM_THREADS=4)), ("12 threads", (), dict(OMP_NUM_THREADS=12)),
                             ("16 planes in memory", (), dict(LAMINA_STACK_PLANES=16)), ("the particles on disk", ("--particle-store", disk), {}),
                             ("the particles on disk, 12 threads", ("--particle-store", disk), dict(OMP_NUM_THREADS=12))):
        files, said = program(waves, "p2", *options, *more, **third, **env)
        check(f"P2 {label}: the same bytes", SWEEP in said and ("particle store" in said) == bool(more) and split(files)[0] == split(kept["scattered"])[0]
              and ("planes" in label or files == kept["scattered"]))

    print("\n>> P3: a window")
    window = (30, 45, 40, 60, 5, 20)       # (of 6^3 partitions many are clear of it; of 3^3, with the padding around each, none is)
    inside = rng.uniform((30, 40, 5), (45, 60, 20), (3000, 3))
    faces = inside.copy()
    faces[np.arange(3000), np.arange(3000) % 3] = np.array([[30, 45], [40, 60], [5, 20]], float)[np.arange(3000) % 3, np.arange(3000) // 3 % 2]
    around = rng.uniform((28, 38, 3), (47, 62, 22), (3000, 3))
    for name, p in (("in it", inside), ("on its faces", faces), ("around it", around), ("anywhere, and on the box's faces", scattered)):
        file = points("window", p)
        whole, _ = program(waves, "p3", "--grid", 32, *GRIDS, "--sample-points", file, *MORE, LAMINA_STACK_PARTITIONS=6)
        files, said = program(waves, "p3", "--grid", 32, *GRIDS, "--sample-points", file, *MORE, "--grid-window", *window, LAMINA_STACK_PARTITIONS=6)
        check(f"P3 points {name}: those of the whole box", SWEEP in said and split(files)[0] == split(whole)[0] and len(split(files)[0]) > 8)

    print("\n>> P4: given up at the end")
    late = denser(waves, (84., 52., 52.), 6., 800)
    most = dict(LAMINA_TEST_PARTITION_POINTS=2300)
    for more in ((), ("--grid-window", 30, 60, 30, 60, 30, 60)):
        options = ("--grid", 32, *GRIDS, "--sample-points", os.path.join(TMP, "scattered.bin"), *MORE, *more)
        files, said = program(late, "p4", *options, LAMINA_STACK_PARTITIONS=6, OMP_NUM_THREADS=1, **most)
        other, _ = program(late, "p4b", *options, sweep=0, OMP_NUM_THREADS=1, **most)
        check(f"P4 a partition with too many points{', in a window' if more else ''}: the points of a run in partitions",
              "not in one sweep of the box (more than 0 million points in one partition)" in said and split(files)[0] == split(other)[0] and len(split(files)[0]) > 8)

    print("\n>> P5: compact copies")
    box = snapshot("box", "--n", 64, "--crossed-waves", "--amplitude-factor", 2., "--jitter-frac", 0.1)
    options = ("--grid", 32, *GRIDS)
    ours, theirs = folder("ours"), folder("theirs")
    grids, _ = program(box, "p5", *options)
    files, said = program(box, "p5", *options, "--tessellation-cache", ours, "--flat-mesh")
    program(box, "p5b", *options, "--tessellation-cache", theirs, "--flat-mesh", "--partition", 2, 2, 2)
    made, rest = copies(ours)
    check("P5 the names and the bytes of the partitions'", SWEEP in said and "compact copies: 8 written, 0 there already" in said and len(made) == 8 and len(rest) == 1 and copies(theirs) == (made, rest),
          f"{len(made)} files, {len(made.keys() & copies(theirs)[0].keys())} names in common")
    far = apart(files, grids, np.float32)
    check("P5 the grids of a run that keeps none", far < 1e-4, "the same bytes" if far == 0. else f"{far:.1e} of the rms")
    before = stamps(ours)
    again, said = program(box, "p5", *options, "--tessellation-cache", ours, "--flat-mesh")
    _, other = program(box, "p5b", *options, "--tessellation-cache", ours, "--flat-mesh", sweep=0)
    check("P5 the next run writes none", SWEEP in said and "0 written, 8 there already" in said and again == files and stamps(ours) == before)
    check("P5 ... nor one in partitions, which takes this cut", "0 written, 8 there already" in other and stamps(ours) == before)
    hurt = os.path.join(theirs, sorted(made)[2])
    with open(hurt, "r+b") as f:
        f.truncate(os.path.getsize(hurt) - 1000)
    _, said = program(box, "p5", *options, "--tessellation-cache", theirs, "--flat-mesh")
    check("P5 a copy that is cut short is written again, the others stay", SWEEP in said and "1 written, 7 there already" in said and copies(theirs) == (made, rest))
    fourth = folder("fourth")
    program(box, "p5b", *options, "--tessellation-cache", fourth, "--flat-mesh", "--partition", 4, 3, 2)
    before = stamps(fourth)
    _, said = program(box, "p5", *options, "--tessellation-cache", fourth, "--flat-mesh")
    check("P5 a folder of another cut, 4 x 3 x 2: that one", SWEEP in said and "0 written, 24 there already" in said and stamps(fourth) == before and len(before) == 25)
    disk_ours = folder("disk_ours")
    _, said = program(box, "p5", *options, "--tessellation-cache", disk_ours, "--flat-mesh", "--particle-store", disk)
    check("P5 the particles on disk: the same files", SWEEP in said and "particle store" in said and copies(disk_ours) == (made, rest))
    for threads in (1, 12):
        one = folder(f"threads{threads}")
        _, said = program(box, "p5", *options, "--tessellation-cache", one, "--flat-mesh", OMP_NUM_THREADS=threads)
        check(f"P5 {threads} thread{'s' * (threads > 1)}: the same files", SWEEP in said and copies(one) == (made, rest))
    laced = folder("laced")
    _, said = program(box, "p5", *options, "--interlace", "--tessellation-cache", laced, "--flat-mesh")
    check("P5 --interlace: those of its first grid", said.count(SWEEP) == 2 and copies(laced) == (made, rest))
    small = folder("small")
    _, said = program(waves, "p5", "--grid", 32, *GRIDS, "--tessellation-cache", small, "--flat-mesh")
    check("P5 a box of 64,000 particles: its copies too", SWEEP in said and "compact copies: 8 written, 0 there already" in said and len(copies(small)[0]) == 8)
    both = folder("both")
    file = os.path.join(TMP, "scattered.bin")
    files, said = program(box, "p5", *options, "--sample-points", file, *MORE, "--tessellation-cache", both, "--flat-mesh")
    other, _ = program(box, "p5b", *options, "--sample-points", file, *MORE, "--partition", 2, 2, 2)
    check("P5 with points too: both", SWEEP in said and copies(both) == (made, rest) and split(files)[0] == split(other)[0] and len(split(files)[0]) > 8)

    print("\n>> P6: a click and a zoom")
    kw = dict(mpc_unit=1, periodic=True, per_stream=True, velocity_gradient=True)
    ask = rng.uniform(0, BOX, (5000, 3))
    before = stamps(ours)

    def answers(cache, **more):
        with Estimator(box, tessellation_cache=cache, flat_mesh=True, **kw, **more) as est:
            return est.n_partitions, est(ask)
    n, mine = answers(ours)
    _, other = answers(theirs, partition=2)
    check("P6 a server given no split takes the files' and answers from them", n == 8 and stamps(ours) == before
          and all(np.array_equal(v, vars(other)[k], equal_nan=True) for k, v in vars(mine).items() if isinstance(v, np.ndarray)))
    zoomed = []
    for cache in (ours, theirs):
        files, said = program(box, "p6", "--grid", 128, *GRIDS, "--grid-window", 40, 52, 40, 52, 40, 52, "--partition", 2, 2, 2, "--tessellation-cache", cache,
                              LAMINA_WINDOW_LOAD_PROFILE=1)
        zoomed.append((files, "flat mesh" in said))
    check("P6 a zoom reads them", zoomed[0] == zoomed[1] and zoomed[0][1] and ".a_den" in zoomed[0][0] and stamps(ours) == before)

    print("\n>> P7: killed on its way")
    stopped = folder("stopped")
    files, said = program(box, "p7", "--grid", 64, *GRIDS, "--tessellation-cache", stopped, "--flat-mesh", LAMINA_TEST_EXIT_AFTER_PLANES=16, LAMINA_STACK_PLANES=16, LAMINA_STACK_PARTITIONS=4,
                          OMP_NUM_THREADS=2)
    left, _ = copies(stopped)
    check("P7 some of the copies", all(".unfinished." in end for end in files) and 0 < len(left) < 64, f"{len(left)} of 64")
    _, mine = answers(stopped, partition=4)
    _, other = answers(folder("fresh"), partition=4)
    whole = copies(stopped)[0]
    check("P7 a server makes the others", len(whole) == 64 and whole == copies(os.path.join(TMP, "fresh"))[0] and all(whole[k] == v for k, v in left.items())
          and all(np.array_equal(v, vars(other)[k], equal_nan=True) for k, v in vars(mine).items() if isinstance(v, np.ndarray)))

    print("\n>> P8: given up, and no room")
    late = denser(box, (77., 52., 52.), 8., 15000)
    most = dict(LAMINA_TEST_PARTITION_POINTS=14000)
    lost, want = folder("lost"), folder("want")
    files, said = program(late, "p8", *options, "--tessellation-cache", lost, "--flat-mesh", LAMINA_STACK_PARTITIONS=4, OMP_NUM_THREADS=2, **most)
    cut = round(len(copies(lost)[0]) ** (1 / 3))
    other, _ = program(late, "p8b", *options, "--tessellation-cache", want, "--flat-mesh", "--partition", cut, cut, cut, OMP_NUM_THREADS=2, **most)
    # (the sweep takes thinner surroundings for a partition beside the crowd: right too, but another file)
    mine, theirs = copies(lost), copies(want)
    others = sum(mine[0][k] != theirs[0].get(k) for k in mine[0])
    check("P8 a sweep that gives up: its cut in partitions, the same files", "not in one sweep of the box (more than 0 million points in one partition)" in said and f"compact copies: {cut ** 3} written" in said
          and files == other and mine[0].keys() == theirs[0].keys() and mine[1] == theirs[1] and others <= 2 and cut > 1, f"{len(mine[0])} files, {others} with other surroundings")
    none = folder("none")
    files, said = program(box, "p8", *options, "--tessellation-cache", none, "--flat-mesh", LAMINA_TEST_CACHE_FREE="1e6")
    check("P8 no room on the disk: complete grids, no copy, and a warning", SWEEP in said and files == again and copies(none) == ({}, rest) and "8 of the 8 partitions were not kept: one needs" in said)

    print("\n>> P9: the plan (on 2 threads: each has blocks of its own in it)")

    def plan(*more, snap=waves, **env):
        said = program(snap, "p9", "--grid", 64, *GRIDS, *more, "--auto-tune-report", **{"OMP_NUM_THREADS": 2, **env})[1]
        line = re.search(r"AUTO-TUNE-REPORT (.*?over_budget=\d)", said)
        return {k: float(v) for k, v in (w.split("=") for w in line.group(1).split())} if line else {}
    bare, many, slopes = plan(), plan(LAMINA_AUTO_PTS_N=4000000), plan(LAMINA_AUTO_PTS_N=4000000, LAMINA_AUTO_PTS_VEL_GRAD=1)
    real = plan("--sample-points", points("plane2k", np.tile(lattice, (64, 1))))
    check("P9 the points are in it, and a line for the report", "planes_gb" in bare and bare["pts_gb"] == 0. and 0.5 < many["pts_gb"] < slopes["pts_gb"] and 0.1 < real["pts_gb"] < 0.5
          and abs(many["predicted_gb"] - bare["predicted_gb"] - many["pts_gb"]) < 0.05, str([p.get("pts_gb") for p in (bare, many, slopes, real)]))
    for name, far, p in (("anywhere", 2.5, rng.uniform(0, BOX, (300000, 3))), ("in a slab", 2.5, rng.uniform((0, 0, 30), (BOX, BOX, 34), (300000, 3))), ("anywhere", 3.5, rng.uniform(0, BOX, (150000, 3)))):
        deep = random_waves(f"deep{far}", far)
        at = ("--sample-points", points("deep", p), "--ps-per-stream", "--pts-vel-grad")
        told = plan(*at, snap=deep)
        files, said = program(deep, "p9", "--grid", 64, *GRIDS, *at, LAMINA_MEM_BUDGET_GB=0.5, OMP_NUM_THREADS=2)
        peak = float(re.search(r"peak memory \(RSS\) : ([\d.]+) GB", said).group(1))
        streams = float(np.frombuffer(files[".pts_streams"], np.int32).mean())
        check(f"P9 points {name}, {streams:.1f} streams at each", streams > 7 and SWEEP in said and abs(told.get("streams_est", 0.) / streams - 1.) < 0.15 and 0.4 < peak < told["predicted_gb"]
              and "more than the memory budget" in said, f"{told.get('streams_est', 0.):.1f} estimated, {told['predicted_gb']:.2f} GB planned, {peak:.2f} GB taken")

    print("\n>> P10: 5,000 copies")
    crowd = folder("crowd")
    _, said = program(box, "p10", *options, "--tessellation-cache", crowd, "--flat-mesh", LAMINA_STACK_PARTITIONS=17)
    took = []
    for cache in (crowd, none):
        for _ in range(3):
            start = time.time()
            program(box, "p10", *options, "--tessellation-cache", cache, "--flat-mesh", "--auto-tune-report")
            took.append(time.time() - start)
    more = min(took[:3]) - min(took[3:])
    check("P10 a folder of 4,913 of them costs a run little", more < 1., f"{1000 * more:.0f} ms")
    took = []
    for cache in (crowd, ours):
        times = []
        for _ in range(3):
            start = time.time()
            with Estimator(box, tessellation_cache=cache, flat_mesh=True, **kw) as est:
                began = time.time() - start
                est(ask[:1])
                times.append((began, time.time() - start - began))
        took.append((est.n_partitions, *np.min(times, 0)))
    check("P10 ... a server starts with them and answers its first click", "4913 written" in said and took[0][0] == 17 ** 3 and took[1][0] == 8 and took[0][1] < 3. and took[0][2] < 0.5,
          "; ".join(f"{n} copies: {1000 * a:.0f} and {1000 * b:.0f} ms" for n, a, b in took))
    print("-" * 60 + f"\nRESULT: {'FAIL (' + str(failed) + ')' if failed else 'PASS'}")
    if failed:
        sys.exit(1)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
