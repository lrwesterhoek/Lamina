#!/usr/bin/env python3
"""The tessellation cache read without the program ('lamina explore tess', src/analysis/grids/tess_cache.*): what a query server
costs, on made-up cache folders (descriptors as tessellation_cache.h / ps_flat_mesh.h / ps_point_eval.cc write them: splits
complete and partial, flat meshes, other snapshots, other Lagrangian inputs, non-periodic runs, broken files) the splits found
and what loads of them (as stored), whether the globals are recorded and the occupancy maps that were written, and which random
windows such a map reaches.
Usage:  python3 tests/py_lamina_tess_cache_test.py   (needs make lamina; exit 0 = pass)"""

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from _answers import Answers
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_tess_cache_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
answers = Answers("py_lamina_tess_cache_test", TMP, packed=True)


def tess(*reqs):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    p = subprocess.run([str(LAMINA), "explore", "tess"], input=json.dumps(list(reqs)), capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def snapshot(path, n):
    import h5py
    with h5py.File(path, "w") as h:
        g = h.create_group("Header")
        g.attrs["NumPart_Total"] = np.array([0, n, 0, 0, 0, 0], np.uint32)
    return path


def stamp(p):
    st = os.stat(p)
    return f"{st.st_size}:{int(st.st_mtime)}"


def desc(snap, lag=None, part=None, periodic=True, region=(0, 40, 0, 40, 0, 40), fmt="3", extra=""):
    lines = [f"format={fmt}", f"input={os.path.realpath(snap)} {stamp(snap)}"]
    if lag:
        lines.append(f"lagrange={os.path.realpath(lag)} {stamp(lag)}")
    lines.append(f"periodic={1 if periodic else 0}")
    lines.append("partition=" + (f"1 {','.join(map(str, part[0]))} {part[1]}" if part else "0 "))
    lines.append("region=box " + ",".join(f"{v:g}" for v in region) + ",")
    return ("\n".join(lines) + extra).encode()


def write_tess(path, d, body=b"DTFECHK1" + b"\0" * 64):
    Path(path).write_bytes(b"DTFETESS" + struct.pack("<I", len(d)) + d + body)


def write_flat(path, d, fmt=1):
    Path(path).write_bytes(b"DTFEFLAT" + struct.pack("<II", fmt, len(d)) + d + b"\0" * 32)


def write_flat3(path, d, bits, nvert):
    """a format 3 flat mesh with its header (ps_flat_mesh.h FlatHeader) and its occupancy map, the 11th section"""
    head = b"DTFEFLAT" + struct.pack("<II", 3, len(d)) + d
    head += b"\0" * (-len(head) % 8)
    words = np.packbits(bits.reshape(-1).astype(np.uint8), bitorder="little").tobytes()
    at = (len(head) + 288 + 4095) // 4096 * 4096
    off, size = [at] * 13, [0] * 13
    size[10] = len(words)
    head += struct.pack("<4I2Q4iQ2dQ26Q", 3, 4, 3, 1, nvert, 5 * nvert, 4, 4, 4, 0, 2 * nvert, 0., 0., 0, *off, *size)
    Path(path).write_bytes(head + b"\0" * (at - len(head)) + words)


def write_occ(path, d, bits, nvert):
    words = np.packbits(bits.reshape(-1).astype(np.uint8), bitorder="little").view("<u8") if bits.any() else \
        np.zeros(0, "<u8")
    Path(path).write_bytes(b"DTFEOCC1" + struct.pack("<I", len(d)) + d + struct.pack("<IQQ", 64, nvert, len(words))
                           + words.tobytes())


def build_cache(rng):
    """A folder with a complete 2x2x2 split (flat meshes for all but one partition, occupancy maps), a partial 3x3x3
    split, one whole tessellation, another snapshot's, another Lagrangian input's, a non-periodic run's, broken files. occs: {map's path: (vertices, its bits)}"""
    d = TMP / f"cache{rng.integers(1 << 30)}"
    d.mkdir()
    snap = snapshot(TMP / f"snap_{d.name}.hdf5", 1000)
    other = snapshot(TMP / f"other_{d.name}.hdf5", 2000)
    lag = TMP / f"ics_{d.name}.hdf5"
    lag.write_bytes(b"ics")
    lag2 = TMP / f"ics2_{d.name}.hdf5"
    lag2.write_bytes(b"other ics")
    occs = {}
    for k in range(8):
        reg = (rng.uniform(-5, 20), rng.uniform(20, 45), rng.uniform(-5, 20), rng.uniform(20, 45), rng.uniform(-5, 20),
               rng.uniform(20, 45))
        dd = desc(snap, lag, ((2, 2, 2), k), region=reg)
        t = d / f"tess_a{k:02d}_p{k}.tess"
        write_tess(t, dd)
        if k != 3:
            write_flat(str(t) + ".flat", dd)
        bits = rng.random((64, 64, 64)) < rng.choice([0.0, 0.001, 0.02])
        occs[str(t) + ".occ"] = int(rng.integers(1000, 10 ** 6)), bits
        write_occ(str(t) + ".occ", dd, bits, occs[str(t) + ".occ"][0])
    for k in range(5):
        write_tess(d / f"tess_b{k:02d}_p{k}.tess", desc(snap, lag, ((3, 3, 3), k)))
    write_tess(d / "tess_c00.tess", desc(snap, lag))                                   # one whole tessellation
    write_tess(d / "tess_d00_p0.tess", desc(other, lag, ((2, 2, 2), 0)))              # another snapshot's
    write_tess(d / "tess_e00_p0.tess", desc(snap, lag2, ((4, 4, 4), 0)))              # another Lagrangian input's
    write_tess(d / "tess_f00_p0.tess", desc(snap, lag, ((2, 2, 1), 0), periodic=False))   # non-periodic
    write_tess(d / "tess_g00_p0.tess", desc(snap, lag, ((2, 2, 2), 0), fmt="2"))      # an old format
    write_tess(d / "tess_h00_p0.tess", desc(snap, lag, ((2, 2, 2), 1)), body=b"BROKEN!!")
    (d / "tess_i00_p0.tess").write_bytes(b"garbage")
    write_flat(d / "tess_j00_p0.tess.flat", desc(snap, lag, ((5, 1, 1), 0)), fmt=4)  # a flat mesh of another format
    # a 7x1x1 split of flat meshes alone, one partition short (a grid run with '--flat-mesh' leaves them): an exact zoom reads format 3, not 2,
    # and a partition that has its tessellation too counts once
    for k in range(6):
        dd = desc(snap, lag, ((7, 1, 1), k), region=(k, 40 + k, 0, 40, 0, 40))
        if k == 5:
            write_flat(d / f"tess_l{k:02d}_p{k}.tess.flat", dd, fmt=2)
            continue
        flat = d / f"tess_l{k:02d}_p{k}.tess.flat"
        occs[str(flat)] = 700 + k, rng.random((64, 64, 64)) < 0.01
        write_flat3(flat, dd, *occs[str(flat)][::-1])
        if k == 0:
            write_tess(d / f"tess_l{k:02d}_p{k}.tess", dd)
    write_tess(d / "tess_k00_p0.tess", desc(snap, None, ((2, 2), 0), region=(0, 40, 0, 40)))   # a 2D split
    # a whole 3x1x1 split of a run with a particle value ('--scalar-dataset') and a 6x1x1 one of a run without velocities
    # ('--input-format 105 3'): the app's server and its zooms load none of them
    for tag, parts, extra in (("s", 3, "scalarDataset=Potential"), ("t", 6, "blocks=1100000000")):
        for k in range(parts):
            dd = desc(snap, lag, ((parts, 1, 1), k), extra="\n" + extra + "\n")
            write_tess(d / f"tess_{tag}{k:02d}_p{k}.tess", dd)
            write_flat3(d / f"tess_{tag}{k:02d}_p{k}.tess.flat", dd, rng.random((64, 64, 64)) < 0.01, 700 + k)
    # a 4x4x4 split of Lagrangian-padded partitions (a 'lagPadding=' line) written by two runs of another Eulerian
    # '--padding' (the binary loads either twin: cache_key_lines.h cacheMatchKey), and a double build's partitions
    for k in range(6):
        reg = (k, 40 + k, 0, 40, 0, 40)
        for pad, tag in (("29.3", "m"), ("2.93", "n")):
            if tag == "n" and k >= 4:
                continue
            write_tess(d / f"tess_{tag}{k:02d}_p-1.tess", desc(snap, lag, ((4, 4, 4), -1), region=reg,
                                                              extra=f"\ndim=3 real=4 velComp=3\npadding={pad},\nlagPadding=8"))
    for k in range(3):
        write_tess(d / f"tess_o{k:02d}_p-1.tess", desc(snap, lag, ((4, 4, 4), -1), region=(k, 40 + k, 0, 40, 0, 40),
                                                       extra="\ndim=3 real=8 velComp=3\npadding=29.3,\nlagPadding=8"))
    (d / "globals_1.txt").write_text(f"input={os.path.realpath(snap)} {stamp(snap)}\n"
                                     f"lagrange={os.path.realpath(lag)} {stamp(lag)}\nend\n")
    (d / "globals_2.txt").write_text(f"input={os.path.realpath(other)} {stamp(other)}\n")   # no 'end'
    return d, snap, other, lag, lag2, occs


def t_cost():
    """server_cost as the program reckons (memory_budget.h, auto_tune.cc autoTuneServe): the tessellation, its build and the
    particle list, in GB of 2^30 bytes; the cache's size from the measured bytes per vertex and padded copies (tess_cache.h)."""
    n, snap, cases = 455 ** 3, snapshot(TMP / "big.hdf5", 455 ** 3), 0
    for ps in (True, False):
        for ram in (8e9, 64e9, 512e9):
            me = tess({"op": "cost", "snapshot": str(snap), "phase_space": ps, "ram": ram})[0]
            size = (666 if ps else 16 + 24 + 48 + 6.77 * 72) + 330
            single, budget = n * ((1.73 if ps else (1 + 30 / 455) ** 3) * size + (72 if ps else 36)) / 2 ** 30, 0.6 * ram / 2 ** 30
            copies = 1.5 if single > budget else 1.73
            want = {"particles": n, "split": single > budget, "single_gb": single, "budget_gb": budget,
                    "cache_gb": n * copies * 145 / 1e9, "flat_gb": n * copies * 170 / 1e9}
            assert me.keys() == want.keys() and all(abs(me[k] - want[k]) <= 1e-9 * want[k] for k in want), (me, want)
            cases += 1
    assert tess({"op": "cost", "snapshot": str(TMP / "none.hdf5")})[0] is None
    return f"{cases} cases"


def t_gas():
    """A run with gas: a tessellation counts all its particles, its name in the lists the dark matter alone, whichever is
    asked first (each number is remembered)."""
    import h5py
    for first in ("cost", "list"):
        run = TMP / f"gas_{first}" / "GasRun" / "snapdir_000"
        run.mkdir(parents=True)
        snap = run / "combined_000.hdf5"
        with h5py.File(snap, "w") as h:
            g = h.create_group("Header")
            g.attrs.update(NumPart_Total=np.array([8 ** 3, 8 ** 3, 0, 0, 0, 0], np.uint32), BoxSize=25000.0, Redshift=0.0)
        np.ones(8 ** 3, np.float32).tofile(run / "ps_output.a_den")
        for what in (first, "cost", "list"):
            if what == "cost":
                assert tess({"op": "cost", "snapshot": str(snap)})[0]["particles"] == 2 * 8 ** 3, (first, what)
            else:
                p = subprocess.run([str(LAMINA), "runs", "list", "--root", str(run.parents[1]), "--json"], capture_output=True, text=True, timeout=300)
                assert [o["particles"] for o in json.loads(p.stdout)] == [8], (first, what, p.stdout)


def t_sets_state_globals():
    """cached_partition_sets, tessellation_state, globals_recorded over made-up folders."""
    rng = np.random.default_rng(7)
    n = maps = 0
    for trial in range(3):
        d, snap, other, lag, lag2, occs = build_cache(rng)
        for s in (snap, other):
            for lg in (None, lag, lag2):
                for per in (None, True, False):
                    q = {"cache": str(d), "snapshot": str(s), "lagrangian": str(lg) if lg else ""}
                    if per is not None:
                        q["periodic"] = per
                    sets = tess(*(dict(q, op="sets", real=real) for real in (0, 4, 8)))
                    states = tess(*(dict(q, op="state", phase_space=ps) for ps in (True, False)))
                    if sys.platform != "win32":                  # (the stored paths are those of Linux and macOS)
                        # (sizes: the files name their folder, which is as long as the machine has it)
                        for e in (e for some in sets for part in some.values() for e in part):
                            assert e.pop("bytes") == Path(e["tess"]).stat().st_size, e
                        assert all((st.pop("bytes") > 0) == (st["parts"] > 0) for st in states), states
                        answers.hold(f"{trial}: {Path(s).name.split('_')[0]}, {Path(lg).name.split('_')[0] if lg else 'no'} positions, periodic {per}",
                                     {"sets": dict(zip(("any precision", "single", "double"), sets)), "phase-space": states[0], "standard": states[1]})
                    for real, me in zip((0, 4, 8), sets):
                        if s == snap and lg == lag and per is not False:
                            # twins once (6 partitions, 4 of them cached twice), the double build's only when asked
                            m = [Path(e["tess"]).name[5] for e in me.get("4,4,4", [])]
                            assert m == {0: ["m"] * 6 + ["o"] * 3, 4: ["m"] * 6, 8: ["o"] * 3}[real], (real, m)
                            m = [Path(e["tess"]).suffix for e in me.get("7,1,1", [])]
                            assert m == [".tess"] + [".flat"] * 4, m
                            assert "3,1,1" not in me and "6,1,1" not in me
                    assert tess(dict(q, op="globals"))[0] == (s == snap and lg != lag2), (s, lg)      # (what globals_1.txt names)
                    n += 1
        for path, (vertices, bits) in occs.items():
            me = tess({"op": "occupancy", "path": path})[0]
            assert me["vertices"] == vertices and me["on"] == np.flatnonzero(bits.reshape(-1)).tolist(), path
            maps += 1
    st = tess({"op": "state", "cache": str(d), "snapshot": str(snap), "lagrangian": str(lag)})[0]
    assert st["split"] is None and st["ready"], st          # the whole tessellation loads without building
    assert st["bytes"] == (d / "tess_c00.tess").stat().st_size, st
    (d / "tess_c00.tess").unlink()
    st = tess({"op": "state", "cache": str(d), "snapshot": str(snap), "lagrangian": str(lag)})[0]
    assert st["split"] == [2, 2, 2] and st["complete"] and not st["ready"] and st["flat"] == 7, st
    assert st["bytes"] == sum(f.stat().st_size for f in d.glob("tess_a*") if f.suffix != ".occ"), st
    assert tess({"op": "state", "cache": str(TMP / "nowhere"), "snapshot": str(snap)})[0]["parts"] == 0
    return f"{n} queries x 3 ops, {maps} occupancy maps"


def t_touches():
    """occupancy_touches as the program's own test has it (ps_point_eval.cc psOccupancyTouchesWindow): a particle's bucket in the
    window's range of buckets, that one wider on each side: random maps, regions and windows, periodic or not."""
    rng = np.random.default_rng(11)
    hits = n = 0
    for _ in range(300):
        bits = rng.random((64, 64, 64)) < rng.choice([0.0002, 0.002, 0.05])
        lo = rng.uniform(-10, 10, 3)
        region = [v for d in range(3) for v in (lo[d], lo[d] + rng.uniform(5, 60))]
        c = rng.uniform(-20, 70, 3)
        h = rng.uniform(0.01, rng.choice([0.5, 30]), 3)
        window = [[float(c[d] - h[d]), float(c[d] + h[d])] for d in range(3)]
        per = bool(rng.integers(2))
        me = tess({"op": "touches", "on": np.flatnonzero(bits.reshape(-1)).tolist(), "region": region,
                   "window": window, "periodic": per})[0]
        size = 64 / np.diff(np.reshape(region, (3, 2)))[:, 0]
        first, last = (np.floor((np.array(window)[:, k] - region[::2]) * size).astype(int) for k in (0, 1))
        near = [np.arange(a - 1, b + 2) for a, b in zip(first, last)]
        want = bits[np.ix_(*(np.unique(i % 64 if per else i.clip(0, 63)) for i in near))].any()
        assert me == want, (region, window, per)
        hits += me
        n += 1
    return f"{n} windows, {hits} touch"


check("server_cost: a query server's particles, memory, budget, split and cache size as the program reckons", t_cost)
check("a run with gas: all particles for its tessellation, the dark matter for its name", t_gas)
answers.check("the splits in a cache folder (twins of another padding once, a precision filter), its state, the globals recorded and the "
              "occupancy maps", t_sets_state_globals)
check("which windows an occupancy map reaches (periodic or not)", t_touches)
raise SystemExit(summary())
