#!/usr/bin/env python3
"""Standard DTFE's sweep with its particles on disk ('--particle-store', src/std_particle_store.h) against the same sweep with the
list of them in memory: the grids are the same bytes.

  D1  every field, from any number of threads, small tasks, blocks of a few rows; and another unit of length
  D2  a snapshot of two files with two species of different mass; one mass for all; the density alone (no velocities on disk)
  D3  a long box of which only a part is in memory at a time, periodic along x
  D4  'auto': the disk only where the list passes the memory budget, or leaves it so little that fewer threads could work; the plan of
      '--auto-tune-report' and '--auto-tune-plan', and the memory that the run took; what needs least where nothing keeps to the budget
  D5  no room on the disk, or a full one: 'auto' says so and reads the particles into memory, a named folder ends the run
  D6  particles that are none for a sweep: as from memory
  D7  a sweep that gives up half way: the partitions, from the particles read into memory
  D8  what needs the partitions says that the store is not used
  D9  the file has no name in its folder; one that cannot be read back ends the run

Usage: tests/dtfe_particle_store_test.py [--no-build]
"""
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(os.environ.get("LAMINA_TEST_TMP", "/tmp/dtfe-tests")) / "dtfe_particle_store"
STORE = TMP / "store"
BIN = ROOT / "DTFE"
ALL = ["density_a", "velocity_a", "gradient_a", "divergence_a", "shear_a", "vorticity_a"]
SWEPT, STORED = "in one sweep along x", "its particles from the disk"
failed = 0


def check(label, ok, note=""):
    global failed
    failed += not ok
    print(f"  {'PASS' if ok else 'FAIL'} {label}{' (' + note + ')' if note else ''}", flush=True)


def snapshot(name, side, species, files=1):
    """A Gadget HDF5 snapshot. species: {type: (positions, mass of all or masses)}"""
    for i in range(files):
        with h5py.File(TMP / (f"{name}.{i}.hdf5" if files > 1 else f"{name}.hdf5"), "w") as f:
            here, table, all_ = np.zeros(6, int), np.zeros(6), np.zeros(6, int)
            for t, (x, mass) in species.items():
                part = slice(len(x) * i // files, len(x) * (i + 1) // files)
                here[t], all_[t] = len(x[part]), len(x)
                g = f.create_group(f"PartType{t}")
                g["Coordinates"] = x[part].astype("f4")
                g["Velocities"] = (100 * np.sin(2 * np.pi * x / side)[:, [1, 2, 0]] + 30 * np.cos(4 * np.pi * x / side))[part].astype("f4")
                g["ParticleIDs"] = np.arange(len(x))[part] + 1
                if np.ndim(mass):
                    g["Masses"] = mass[part].astype("f4")
                else:
                    table[t] = mass
            for k, v in dict(NumPart_ThisFile=here, NumPart_Total=all_, NumPart_Total_HighWord=0 * here, MassTable=table, Time=1.0, Redshift=0.0,
                             BoxSize=float(np.max(side)), NumFilesPerSnapshot=files, Omega0=0.3, OmegaLambda=0.7, HubbleParam=0.7).items():
                f.require_group("Header").attrs[k] = v
    return f"{name}.%i.hdf5" if files > 1 else f"{name}.hdf5"


def run(snap, out, grid, fields=ALL, store=None, more=(), env=None, fails=False, before=None, unit="1"):
    e = {k: v for k, v in os.environ.items() if not k.startswith("LAMINA_") or k == "LAMINA_LIB" or k.startswith("LAMINA_SWEEP_ONLY")}
    e.update({"LAMINA_VERBOSE": "3", "LAMINA_PARTICLE_STORE_KEEP_GB": "0", "OMP_NUM_THREADS": "3", "LAMINA_FREE_GB": "64", "LAMINA_RAM_GB": "64"}, **(env or {}))
    for f in TMP.glob(out + ".*"):
        f.unlink()
    cmd = [str(BIN), snap, out, "--grid", *map(str, [grid] if np.isscalar(grid) else grid), "--periodic", "--mpc-unit", unit, "--padding", "15",
           "--field", *fields, "--exact", *(["--particle-store", str(store)] if store else []), *more]
    r = subprocess.run(cmd, cwd=TMP, env=e, capture_output=True, text=True, preexec_fn=before)
    said = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)
    (TMP / (out + ".log")).write_text(said)
    if bool(r.returncode) != fails:
        print(said[-3000:])
        sys.exit(f"FAIL: DTFE stopped with {r.returncode} ({out})")
    return said


def grids(out):
    return {f.suffix: f.read_bytes() for f in TMP.glob(out + ".a_*")}


def same(a, b):
    a, b = grids(a), grids(b)
    return len(a) > 0 and a == b


def plan(said):
    line = re.search(r"AUTO-TUNE-REPORT.*", said)
    return {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", line[0])} if line else {}


def main():
    if not BIN.exists():
        sys.exit("FAIL: ./DTFE is not built")
    shutil.rmtree(TMP, ignore_errors=True)
    STORE.mkdir(parents=True)
    rng = np.random.default_rng(11)
    side = 100.0
    x = rng.uniform(0, side, (90000, 3))
    x[:30000] = (30 + 4 * rng.standard_t(2, (30000, 3))) % side          # (a halo)
    x[:300, 0] = 0                                                       # (on the box's face)
    mass = rng.uniform(0.5, 2, len(x))
    snap = snapshot("one", side, {1: (x, mass)})

    said = run(snap, "m", 40)
    check("D1 (the list in memory)", SWEPT in said and STORED not in said)
    for label, env in (("3 threads", {}), ("1 thread, tasks of 3000, blocks of 1700 rows", {"OMP_NUM_THREADS": "1", "LAMINA_SWEEP_TASK": "3000", "LAMINA_STREAM_ROWS": "1700"}),
                       ("4 threads, tasks of 3000, blocks of 40000 rows", {"OMP_NUM_THREADS": "4", "LAMINA_SWEEP_TASK": "3000", "LAMINA_STREAM_ROWS": "40000"})):
        run(snap, "m", 40, store="off", env=env)
        said = run(snap, "d", 40, store=STORE, env=env)
        check(f"D1 every field, {label}: the same bytes", STORED in said and same("m", "d"))
    run(snap, "m", 40, store="off", unit="1000")
    said = run(snap, "d", 40, store=STORE, unit="1000")
    check("D1 another unit of length: the same bytes", STORED in said and same("m", "d"))

    two = snapshot("two", side, {1: (x[:60000], 0.7), 4: (x[60000:], 0.2)}, files=2)
    for label, name, fields, more in (("two files, two species of different mass", two, ALL, ["--input-format", "105", "7", "18"]),
                                      ("one mass for all", two, ALL, []), ("the density alone", snap, ["density_a"], []), ("the velocity alone", snap, ["velocity_a"], [])):
        run(name, "m", 40, fields, store="off", more=more)
        said = run(name, "d", 40, fields, store=STORE, more=more)
        size = re.search(r"particles \(([0-9.e-]+) GB\) stays on disk", said)
        check(f"D2 {label}: the same bytes", STORED in said and same("m", "d"), (size[1] + " GB on disk") if size else "")

    sides = np.array([300.0, 60.0, 60.0])
    points = np.concatenate([rng.uniform(0, 1, (1000000, 3)) * sides, (np.array([299.5, 30, 30]) + 0.5 * rng.standard_t(2, (80000, 3))) % sides])
    long = snapshot("long", sides, {1: (points, 1.0)})
    box = ["--box", "0", "300", "0", "60", "0", "60"]
    small = {"LAMINA_SWEEP_TASK": "12000", "OMP_NUM_THREADS": "4"}
    two_fields = ["density_a", "divergence_a"]
    run(long, "m", (150, 30, 30), two_fields, store="off", more=box, env=small)
    said = run(long, "d", (150, 30, 30), two_fields, store=STORE, more=box, env=small)
    check("D3 a long box, a part in memory at a time: the same bytes", STORED in said and same("m", "d"))

    sides = np.array([600.0, 30.0, 30.0])
    core = rng.standard_normal((100000, 3))
    core *= 4 * rng.uniform(0, 1, (len(core), 1)) ** (1 / 3) / np.linalg.norm(core, axis=1)[:, None]
    crowd = snapshot("crowd", sides, {1: (np.concatenate([rng.uniform(0, 1, (100000, 3)) * sides, core + [300, 15, 15]]), 1.0)})
    more, env = ["--box", "0", "600", "0", "30", "0", "30"], {"LAMINA_SWEEP_TASK": "4000", "OMP_NUM_THREADS": "3"}
    run(crowd, "m", (300, 15, 15), two_fields, store="off", more=more, env=env)
    said = run(crowd, "d", (300, 15, 15), two_fields, store=STORE, more=more, env=env)
    times = re.search(r"read back from the disk ([0-9.]+) times", said)
    check("D3 half the particles in one place: the same bytes, and read once or a little more", STORED in said and same("m", "d") and bool(times) and float(times[1]) < 1.5,
          times[0] if times else "")

    wide = [150, 150, 150]
    def planned(store, budget, how="--auto-tune-plan"):
        return plan(run(long, "p", wide, two_fields, store=store, more=[*box, how], env={"LAMINA_MEM_BUDGET_GB": f"{budget:.3f}"}))
    reports = {(s, how): planned(s, 64, how) for s in ("off", STORE) for how in ("--auto-tune-report", "--auto-tune-plan")}
    for name in ("off", STORE):
        check(f"D4 the plan from the header alone, the particles {'in memory' if name == 'off' else 'on disk'}",
              reports[name, "--auto-tune-report"] and reports[name, "--auto-tune-report"] == reports[name, "--auto-tune-plan"])
    memory, disk = (reports[k, "--auto-tune-plan"]["predicted_gb"] for k in ("off", STORE))
    check("D4 ... and it is less from the disk", disk < memory, f"{memory} and {disk} GB")
    said = run(long, "m", wide, two_fields, store="auto", more=box, env={"LAMINA_MEM_BUDGET_GB": f"{memory + 0.1:.3f}"})
    check("D4 'auto' with memory enough: in memory", SWEPT in said and STORED not in said)
    # (from there down: the first budget with which 'auto' takes the disk, and the last that holds the run from there)
    stored = lambda p: p["partition"] == 1 and "planes_gb" in p and p["pts_gb"] == reports[STORE, "--auto-tune-plan"]["pts_gb"]
    chosen, budget = [], memory
    while budget > 0.02 and planned("auto", budget)["over_budget"] == 0:
        if stored(planned("auto", budget)):
            chosen.append(budget)
        budget -= 0.01
    least = {"LAMINA_MEM_BUDGET_GB": f"{chosen[-1]:.3f}" if chosen else "0"}
    check("D4 'auto' with less: from the disk down to a budget that the list alone would pass", len(chosen) > 1 and planned("off", chosen[-1])["over_budget"] == 1,
          f"{chosen[0]:.2f} to {chosen[-1]:.2f} GB" if chosen else "never")
    said = run(long, "d", wide, two_fields, store="auto", more=box, env={"LAMINA_MEM_BUDGET_GB": f"{chosen[0]:.3f}"})
    check("D4 ... also where the list would only leave less room", STORED in said and "would hold fewer threads or planes" in said)
    said = run(long, "d", wide, two_fields, store="auto", more=[*box, "--scratch-dir", str(STORE)], env=least)
    check("D4 ... in the scratch folder, and the run says so", STORED in said and f"stays on disk, in '{STORE}'" in said and "above the budget of" in said)
    model = re.search(r"([0-9.]+) GB predicted \(auto-tune\) vs ([0-9.]+) GB measured", said)
    check("D4 ... the memory stays near the plan", bool(model) and float(model[2]) < float(model[1]) + 0.1, model[0] if model else "")
    check("D4 ... the same bytes", same("m", "d"))
    needs = {k: planned(k, chosen[-1] - 0.04) for k in ("auto", "off", STORE)}
    check("D4 a budget that no way keeps to: the way that needs least", stored(needs["auto"]) and needs["auto"]["predicted_gb"] == needs[STORE]["predicted_gb"] < needs["off"]["predicted_gb"],
          f"{needs['auto']['predicted_gb']} GB, with the list {needs['off']['predicted_gb']}")

    for label, env in (("no room on the disk", {"LAMINA_PARTICLE_STORE_KEEP_GB": "1000000"}), ("a cap that is too small", {"LAMINA_PARTICLE_STORE_GB": "0.001"})):
        said = run(long, "e", wide, two_fields, store="auto", more=[*box, "--auto-tune-report"], env={**least, **env})
        check(f"D5 {label}: read into memory after all, with a warning", plan(said)["pts_gb"] == reports["off", "--auto-tune-plan"]["pts_gb"] and "read into memory after all: expect swapping" in said)
        said = run(snap, "e", 20, store=STORE, env=env, fails=True)
        check("D5 ... a named folder ends the run", "'--particle-store': " in said and not grids("e"))

    def full():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (300000, 300000))

    run(snap, "m", 16, ["density_a"], store="off")
    said = run(snap, "e", 16, ["density_a"], store=STORE, before=full, fails=True)
    check("D5 a write that fails in a named folder ends the run", "'--particle-store': a write to" in said and not grids("e"))

    bad = x.copy()
    bad[70000:70003, 1] = np.nan
    name = snapshot("nan", side, {1: (bad, mass)})
    errors = [re.search(r"[^\n]*coordinate\(s\) of[^\n]*", run(name, "e", 20, store=s, fails=True, env={"LAMINA_STREAM_ROWS": "4000"})) for s in ("off", STORE)]
    check("D6 positions that are no numbers: the same error", all(errors) and errors[0][0] == errors[1][0], errors[1][0][:90] if errors[1] else "")
    light = mass.copy()
    light[5] = 0
    name = snapshot("light", side, {1: (x, light)})
    run(name, "m", 24, ["density_a"], store="off")
    said = run(name, "d", 24, ["density_a"], store=STORE)
    check("D6 a particle without mass: as from memory", "The particle store was given up" in said and same("m", "d"))

    slab = rng.uniform(0, 1, (40000, 3)) * [0.7, side, side] + [99.2, 0, 0]
    name = snapshot("slab", side, {1: (slab, 1.0)})
    memory = run(name, "m", 64, ["density_a"], store="off")
    said = run(name, "d", 64, ["density_a"], store=STORE)
    check("D7 particles in a slab less than a cell thick: one sweep, as from memory", "does not take this run" not in memory + said and STORED in said and same("m", "d"))

    for label, more in (("--partition", ["--partition", "2", "2", "2"]), ("--interlace", ["--interlace"]), ("LAMINA_STD_SWEEP=0", [])):
        env = {} if more else {"LAMINA_STD_SWEEP": "0"}
        run(snap, "m", 24, ["density_a"], store="off", more=more, env=env)
        said = run(snap, "d", 24, ["density_a"], store=STORE, more=more, env=env)
        check(f"D8 {label}: the store is not used, and the run says so", "particle store: not used" in said and STORED not in said and same("m", "d"))

    region = ["--region", "0.8", "1.3", "0", "0.5", "0.2", "0.7"]
    run(snap, "m", 24, ["density_a", "velocity_a"], store="off", more=region)
    said = run(snap, "d", 24, ["density_a", "velocity_a"], store=STORE, more=region)
    check("D8 a region: as from memory", STORED in said and same("m", "d"))

    check("D9 nothing is left in the folder", not list(STORE.iterdir()))
    if sys.platform.startswith("linux"):
        env = dict(os.environ, OMP_NUM_THREADS="1", LAMINA_SWEEP_TASK="12000", LAMINA_PARTICLE_STORE_KEEP_GB="0", LAMINA_VERBOSE="3")
        p = subprocess.Popen([str(BIN), long, "r", "--grid", "150", "--periodic", "--mpc-unit", "1", "--padding", "15", "--field", *ALL, "--exact", "--particle-store", str(STORE), *box],
                             cwd=TMP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        cut_off, named = False, False
        t0 = time.time()
        while time.time() - t0 < 120 and p.poll() is None and not cut_off:
            time.sleep(0.02)
            named = named or bool(list(STORE.iterdir()))
            if not list(TMP.glob("r.a_*")):
                continue                                                     # (the sweep has not begun)
            for fd in Path(f"/proc/{p.pid}/fd").iterdir():
                try:
                    if "lamina_particles" in os.readlink(fd):
                        os.truncate(fd, 0)
                        cut_off = True
                except OSError:
                    pass
        said = p.communicate()[0]
        check("D9 a store that cannot be read back ends the run, once", cut_off and p.returncode != 0 and said.count("cannot be read back from the particle store") == 1, f"exit {p.returncode}")
        check("D9 ... and leaves no half files", not list(TMP.glob("r.*unfinished*")) and not list(TMP.glob("r.a_*")), ", ".join(f.name for f in TMP.glob("r.*")))
    print(f"RESULT: {'FAIL' if failed else 'OK'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
