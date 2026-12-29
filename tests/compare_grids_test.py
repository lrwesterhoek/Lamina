#!/usr/bin/env python3
"""The comparisons that the engines' suites rest on can fail: three wrong grids, and each kind of comparison must turn red on every one.
The wrong grids: one cell's content moved to its neighbour, a tile left out, a plane that comes twice (in the place of the next one).
  K1  whole stored grids, over the field's rms and over each cell's own value, and the files that follow from a gradient or a dispersion
      tensor, which are not stored (tests/_grids.py: Stored.hold)
  K2  the same of a larger box, the sums of all planes and some planes whole: the wrong cells inside those planes and outside
  K3  the brute force (_ps_moments_ref.py, _std_moments_ref.py) against its own grid, rounded and wrong
  K4  two outputs on disk (_compare_grids.py): its exit status and the plane it names; voids that are off beside a halo
  K5  the brute force itself: a sheet at rest has density 1, a density that is a straight line keeps its slope, particles with one start
      are one particle of their mass
  K6  with --suites: tests/ps_fields_test.py and dtfe_fields_test.py with a program whose grids are made wrong after each run: no
      comparison of theirs may pass (a minute each)
  K7  with --suites: those two, dtfe_sweep_test.py, ps_grid_sweep_test.py and ps_flat_partition_test.py with the right programs, where
      each comparison is made again with one file of the run wrong, every file in turn: each must turn a comparison red (some minutes
      each). So a file that a run writes and no check looks at shows
Right grids pass each of them with every number off by a rounding.
Usage: tests/compare_grids_test.py [--suites]   (--suites: needs both programs)"""
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import _engine_boxes
import _grids
import _ps_moments_ref
import _std_moments_ref

HERE = Path(__file__).resolve().parent
TMP = Path(os.environ.get("LAMINA_TEST_TMP", "/tmp/dtfe-tests")) / "compare_grids"
FAULTS = ("a cell moved", "a tile missing", "a plane twice")
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def wrong(a, fault, at=(7, 5, 9)):
    """A grid [x][y][z][part] with a fault at a cell, or from it on"""
    a = np.array(a)
    x, y, z = at
    if fault == "a cell moved":
        a[x, y, z + 1] += a[x, y, z]
        a[x, y, z] = 0
    elif fault == "a tile missing":
        a[x:x + 3, y:y + 3, z:z + 3] = 0
    else:
        a[x + 1] = a[x]
    return a


def rounded(a, rng):
    """... off by a rounding of 32-bit numbers"""
    return (np.asarray(a, float) * (1 + 1e-7 * rng.uniform(-1, 1, np.shape(a)))).astype("<f4")


def limits(name):
    return ("own", 5e-5, 5e-6) if name in ("a_den", "den") else ("rms", 1e-3, 1e-4)


def held(rng):
    """K1, K2, K4: smooth fields, and a density that is a halo of one cell in an almost empty box, whose rms is 600 times that of the voids"""
    n = 16
    c = (np.arange(n) + 0.5) / n
    r2 = sum((a - 0.28) ** 2 for a in np.meshgrid(c, c, c, indexing="ij"))
    grids = {"a_den": (0.08 + 0.01 * rng.random((n,) * 3) + 3000 * np.exp(-r2 / 5e-4))[..., None], "a_vel": 300 * rng.normal(size=(n, n, n, 3)) + 100,
             "a_velGrad": 20 * rng.normal(size=(n, n, n, 9)), "a_velDispTensor": 1 + rng.random((n, n, n, 6))}
    grids = {k: a.astype("<f4") for k, a in {**grids, **_grids.followers(grids)}.items()}
    stored = _grids.Stored("compare_grids_test", ["whole"])
    planes = (0, 7, 8, 15)
    stored.keep("whole", grids, own=("a_den",))
    stored.keep("planes", grids, planes=planes, own=("a_den",))
    near = {k: rounded(a, rng) for k, a in grids.items()}
    check("K1 '--write KEY' stores the first grids asked for under a key", not stored.writing("whole") and _grids.Stored("compare_grids_test", ["whole"]).writing("whole"))

    def hold(key, now, **more):
        return stored.hold(key, now, limits, **more)
    for tag, key in (("K1", "whole"), ("K2", "planes")):
        check(f"{tag} the right grids, rounded", *hold(key, near))
        check(f"{tag} ... some of them alone", all(hold(key, near, only=[k])[0] for k in near))
    block = [np.arange(-3, 5) % n, np.arange(2, 9), np.arange(15, 18) % n]
    check("K1 ... a part of the box", *hold("whole", {k: a[np.ix_(*block)] for k, a in near.items()}, block=block))
    for fault in FAULTS:
        for name in grids:
            for where, at in (("in a stored plane", (7, 5, 9)), ("in none", (2, 11, 4))):
                bad = {**near, name: wrong(near[name], fault, at)}
                ok, line = hold("whole", bad)
                check(f"K1 {fault}, {name}", not ok, line)
                ok, line = hold("planes", bad)
                derived = name in _grids.followers(grids)           # (held cell by cell in every plane)
                check(f"K2 {fault}, {name}, {where}", not ok and (derived or name in line.split("all planes ")[1] or where != "in none"), line)
    for name in grids:
        missing = {k: a for k, a in near.items() if k != name}
        check(f"K1, K2 no {name}", not hold("whole", missing)[0] and not hold("planes", missing)[0])
        for value, what in ((np.nan, "a cell that is no number"), (np.inf, "a cell without bound")):
            bad = {**near, name: near[name].copy()}
            bad[name][2, 3, 4] = value
            check(f"K1, K2 {what}, {name}", not hold("whole", bad)[0] and not hold("planes", bad)[0])
    check("K1, K2 a file that is not stored", not any(hold(key, {**near, "a_scalar": near["a_den"]})[0] for key in ("whole", "planes")))
    check("K1 nothing to compare", not _grids.close({}, near, limits)[0])
    check("K1 a key that is not stored, a box that is another", bool(stored.missing("none")) and bool(stored.missing("whole", 1)) and not stored.missing("whole", 0))

    def compare(old, new, *options):
        p = subprocess.run([sys.executable, str(HERE / "_compare_grids.py"), str(TMP / old), str(TMP / new), *options], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    for name, a in grids.items():
        a.tofile(TMP / f"old.{name}")
        near[name].tofile(TMP / f"near.{name}")
    code, said = compare("old", "near")
    check("K4 the right grids, rounded", code == 0 and "within" in said, said.splitlines()[-1])
    for fault in FAULTS:
        for name in grids:
            for other, a in near.items():
                (wrong(a, fault) if other == name else a).tofile(TMP / f"bad.{other}")
            code, said = compare("old", "bad", "--planes")
            line = next(row for row in said.splitlines() if row.startswith(f"{name} "))
            planes = {int(row.split()[1]) for row in said.split(f"\n{name} ")[1].split("\na_")[0].splitlines() if row.split()[:1] == ["plane"] and float(row.split()[3]) > 1e-5}
            check(f"K4 {fault}, {name}", code == 1 and "over the limit" in line and planes == ({7} if fault == FAULTS[0] else {7, 8, 9} if fault == FAULTS[1] else {8}), line)
    void = np.where(grids["a_den"] < 0.085, 1.03 * near["a_den"], near["a_den"])
    for name, a in near.items():
        (void if name == "a_den" else a).astype("<f4").tofile(TMP / f"bad.{name}")
    code, said = compare("old", "bad")
    line = next(row for row in said.splitlines() if row.startswith("a_den "))
    check(f"K4 {(void != near['a_den']).sum()} cells of the voids 3% off, {float(line.split()[2]):.0e} of the rms", code == 1 and "of itself off" in said and float(line.split()[2]) < 1e-4
          and compare("old", "bad", "--own", "0.04")[0] == 0, line)
    (TMP / "bad.a_vel").unlink()
    check("K4 a grid in one output only; nothing to compare", compare("near", "bad")[0] == 1 and compare("none", "nothing")[0] == 1)
    code, said = compare("old", "near", "--limit", "0")
    check("K4 a limit of nothing", code == 1, said.splitlines()[-1])


def brute(rng):
    """K3, K5"""
    sheet, points = _engine_boxes.sheet("folds", 8, size=0.15), _engine_boxes.points("few 8")
    truths = {"PS-DTFE's": _ps_moments_ref.averages(sheet["q"], sheet["x"], sheet["v"], 100.0, 10, sheet["m"], sheet["s"]),
              "standard DTFE's": _std_moments_ref.fields(points["x"], points["v"], 100.0, 10, points["m"], points["s"], centres=True)}
    for whose, truth in truths.items():
        ok, line = _grids.close(truth, {k: rounded(a, rng) for k, a in truth.items()}, limits)
        check(f"K3 {whose} grids, rounded", ok, f"{len(truth)} of them")
        for fault in FAULTS:
            red = [not _grids.close({k: a}, {k: wrong(rounded(a, rng), fault, (4, 5, 3))}, limits)[0] for k, a in truth.items()]
            check(f"K3 {whose} grids, {fault}", all(red), f"{sum(red)} of {len(red)} turn red")

    q = _engine_boxes.lattice(8, jitter=0.3, rng=rng)
    v = np.tile([250.0, -120.0, 60.0], (len(q), 1))
    still = _ps_moments_ref.averages(q, q, v, 100.0, 6)
    off = max(np.abs(still["a_streams"] - 1).max(), np.abs(still["a_vel"] - v[0]).max() / 250, np.abs(still["a_velGrad"]).max(), still["a_velDisp"].max() / 250 ** 2)
    volume = _ps_moments_ref.averages(q, q, v, 100.0, 6, by_volume=True)["a_den"]
    check("K5 a sheet at rest: one stream, its velocity, masses by volume: density 1", off < 1e-9 and np.abs(volume - 1).max() < 1e-9 and abs(still["a_den"].mean() - 1) < 1e-12,
          f"{off:.1e}, density {np.abs(volume - 1).max():.1e}")
    line = 3 * points["x"][:, :1].astype(float) - 5
    got = _std_moments_ref.fields(points["x"], np.repeat(line, 3, 1), 100.0, 5, s=line[:, 0], pad=5.0, centres=True)
    inside = (slice(1, 4),) * 3                 # (away from the box's faces, where the line jumps)
    off = max(np.abs(got[k][inside][..., 0] - 3).max() for k in ("a_scalarGrad", "scalarGrad", "a_velGrad", "velGrad"))
    check("K5 a velocity and a scalar that are straight lines: their slope", off < 1e-9, f"{off:.1e}")
    pairs = _engine_boxes.sheet("pairs", 10)
    q, m, x, v, s = _ps_moments_ref.particles(pairs["q"], pairs["x"], pairs["v"], 100.0, pairs["m"], pairs["s"])
    check("K5 particles with one start are one of their mass", len(q) < len(pairs["q"]) and abs(m.sum() - pairs["m"].sum()) < 1e-9 and np.allclose((m[:, None] * v).sum(0), pairs["v"].astype(float).sum(0))
          and len(np.unique(q, axis=0)) == len(q), f"{len(pairs['q'])} particles, {len(q)} starts, up to {m.max():.0f} of a mass")


def tamper(real, state, args):
    """The program, and then a fault in every grid it wrote, another one after each run"""
    code = subprocess.run([real, *args]).returncode
    run = int(state.read_text() or 0) if state.exists() else 0
    state.write_text(str(run + 1))
    n = int(args[args.index("--grid") + 1]) if "--grid" in args else 2
    roots = [a for a in args if a.startswith(str(state.parent)) or a.endswith("/run")]
    files = [f for root in roots[1:2] or roots[:1] for f in Path(root).parent.glob("run.*")]
    files += [f for f in Path(roots[0]).parent.glob("stack.*") if f.suffix != ".request"]
    for f in files:
        kind = "<f8" if ".pts_" in f.name else "<f4"
        kind = {".pts_streams": "<i4", ".pts_stream_ids": "<u8", ".pts_stream_offsets": "<u8", ".streams": "<u2", ".caustic": "u1"}.get(f.name[3:] if f.name.startswith("run.pts") else f.suffix if f.name.startswith("stack") else "", kind)
        if f.suffix in (".json", ".log", ".a_stream_n") or not f.stat().st_size:
            continue
        a = np.fromfile(f, kind)
        k = max(1, a.size // 8)
        if run % 3 == 0:
            filled = np.flatnonzero(a[:-1])         # (one near the middle: the suite leaves out the edges of an open box)
            i = int(filled[min(np.searchsorted(filled, a.size // 2 + a.size // (2 * n) + a.size // (2 * n * n)), len(filled) - 1)]) if len(filled) else 0
            a[i], a[i + 1 if a.size > 1 else 0] = 0, a[i] + a[min(i + 1, a.size - 1)]
        elif run % 3 == 1:
            a[k:2 * k] = 0
        else:
            a[k:2 * k] = a[:k]
        a.tofile(f)
    return code


def spoiled(a, limits, planes):
    """A file of a run with each of the faults in turn, at an ordinary cell: of a density one that is emptier than nine in ten, else one as
    large as the field's rms; outside the planes given where there is one. Only faults that the whole grid would be too far off by, in its cells and in their rms"""
    a = np.asarray(a)
    a = a.reshape(*a.shape, *([1] * (4 - a.ndim)))
    measure, most, most_rms = limits
    size = np.abs(a).max(3).astype(float)
    if not size.any():                              # (flags of a box that has none)
        b = a.copy()
        b.flat[0] = 1
        return {"one cell set": b}
    free = size > 0
    if np.delete(free, planes, 0).any():
        free[planes] = False
    aim = np.quantile(size[free], 0.1) if measure == "own" else _grids.size_of(a)
    i = int(np.argmin(np.where(free, np.abs(size - aim), np.inf)))
    x, y, z = np.unravel_index(i, size.shape)
    moved, missing, twice = a.copy(), a.copy(), a.copy()
    cells = moved.reshape(-1, a.shape[3])
    cells[(i + 1) % len(cells)] += cells[i]
    cells[i] = 0
    missing[np.ix_(*(np.arange(k, k + max(1, n // 4)) % n for k, n in zip((x, y, z), a.shape)))] = 0
    twice[(x + 1) % len(a)] = a[x]
    off = [_grids.off(a, b, measure) for b in (moved, missing, twice)]
    return {fault: b for fault, b, (rms, largest, _) in zip(FAULTS, (moved, missing, twice), off) if largest > most and rms > most_rms}


def each(suite):
    """K7: one suite, in this process, whose last line says which files of its runs could be wrong unseen"""
    files, busy = {}, []                            # by the array: itself, its name and what it was held against first, the faults that nothing has shown
    hold, close = _grids.Stored.hold, _grids.close

    def outer(real, again):
        """A comparison that is made again with wrong files where it passes (and not those made within it)"""
        def one(*args, **more):
            if busy:
                return real(*args, **more)
            busy.append(1)
            result = real(*args, **more)
            if result[0]:
                again(*args, **more)
            busy.clear()
            return result
        return one

    def spoil(name, a, against, faults, passes):
        unseen = files.setdefault(id(a), (a, f"{name} of {against}", set(faults)))[2]
        unseen -= {fault for fault, b in faults.items() if not passes(b)}

    def hold_again(self, key, grids, limits, only=None, *how, **more):
        compared = only or [name for names in self.files(key) for name in names]
        for name, a in grids.items():
            faults = spoiled(a, limits(name), list(self.want.get(f"{key}/{name}/planes", [])))
            spoil(name, a, key, faults, lambda b: name not in compared or hold(self, key, {**grids, name: b}, limits, [name], *how, **more)[0])

    def close_again(want, got, limits, units={}):
        for name, a in want.items():
            spoil(name, got[name], "another run or the brute force", spoiled(got[name], limits(name), []), lambda b: close({name: a}, {name: b}, limits, units)[0])
    _grids.Stored.hold, _grids.close = outer(hold, hold_again), outer(close, close_again)
    sys.argv = [str(HERE / f"{suite}.py"), "--no-build"]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        print(f"EACH {len(files)}: " + "; ".join(f"{name}: {', '.join(sorted(unseen))}" for _, name, unseen in files.values() if unseen))


def main():
    if sys.argv[1:2] == ["--tamper"]:
        return tamper(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
    if sys.argv[1:2] == ["--each"]:
        return each(sys.argv[2])
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    rng = np.random.default_rng(1)
    held(rng)
    brute(rng)
    if "--suites" in sys.argv:
        for suite, program in (("ps_fields_test", "PS-DTFE"), ("dtfe_fields_test", "DTFE")):
            fake = TMP / f"wrong-{program}"
            fake.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{__file__}" --tamper "{HERE.parent / program}" "{TMP / (suite + ".runs")}" "$@"\n')
            fake.chmod(0o755)
            p = subprocess.run([sys.executable, str(HERE / f"{suite}.py"), "--binary", str(fake)], capture_output=True, text=True)
            rows = [m.groups() for m in re.finditer(r"^   (PASS|FAIL)  (.*)$", p.stdout, re.M) if not re.search("the mass|runs$|was asked for", m[2])]        # (these compare no grids)
            passed = [label.split(": ")[0] for verdict, label in rows if verdict == "PASS"]
            check(f"K6 {suite} with wrong grids: none of its {len(rows)} comparisons passes", p.returncode == 1 and len(rows) > 30 and not passed, "; ".join(passed) or p.stderr[-300:])
        for suite in ("ps_fields_test", "dtfe_fields_test", "dtfe_sweep_test", "ps_grid_sweep_test", "ps_flat_partition_test"):
            p = subprocess.run([sys.executable, __file__, "--each", suite], capture_output=True, text=True)
            many, _, unseen = p.stdout.rsplit("EACH ", 1)[-1].partition(": ")
            check(f"K7 {suite}: each of the {many} files of its runs turns red when it alone is wrong", p.returncode == 0 and not unseen.strip(), unseen.strip() if p.returncode == 0 else p.stdout[-300:] + p.stderr[-300:])
    print("RESULT: " + ("FAIL" if failed else "OK"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
