#!/usr/bin/env python3
"""What an earlier version left on disk goes on opening, and nothing is made again: the files in tests/golden/old_files are those of the
programs of tree 648db39e, on boxes of a few hundred particles (_engine_boxes.py).
  O1  eight flat meshes ('.flat') made with '--padding 50', and the globals record beside them: a click (the point server) and an exact
      zoom read them, write no file and give the stored numbers; the zoom does not read the snapshot
  O2  the same of a zoom simulation, with particles of two masses
  O3  a whole tessellation ('.tess'), without such a record: the zoom reads the particles again
  O4  a finished output of 'lamina run ps': 'lamina runs' reads its run log, and the same command of the
      same program starts nothing
  O5  a stack stopped after 5 of 10 slices (stack.json): the same command makes the other five and leaves the first ones
  O6  the app's settings: a queue of three jobs and a preset
The files name the folder that they were made in, by a path of PATH characters, and the snapshot's time: here they get a folder with a path
as long, and the time. The names of the kept files are hashes of the text that names it.
Usage: tests/old_files_test.py [--no-build] [--make FOLDER [--write]]
--make: makes the files again with the programs in FOLDER, and with --write their numbers (golden/grids/old_files_test.npz). They cannot be
made again once the programs no longer write them: a set of a later version goes beside these, under another name."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

import _engine_boxes
import py_lamina_tabs_test as tabs
from _grids import Stored, close
from ps_test_helpers import DOUBLE, make_cmd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from dtfelib import Estimator  # noqa: E402

FILES = ROOT / "tests" / "golden" / "old_files"
TMP = Path(os.path.realpath(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"))) / "old_files_test"
PATH = 200
SETS = {"folds": ("folds", 10, 0.12), "zoom": ("zoom", 10, 0.12), "whole": ("folds", 5, 0.12)}        # the box of each, its particles a side and its waves
READ = {"folds": ("--input-format", "105"), "zoom": ("--input-format", "105", "7", "6"), "whole": ("--input-format", "105")}
MADE = {"folds": ("--partition", 2, 2, 2, "--padding", 50, "--flat-mesh"), "zoom": ("--partition", 2, 2, 2, "--padding", 50, "--flat-mesh"), "whole": ("--partition", 1, 1, 1)}
SIM = "root/TNG50/TNG50-3-Dark"
GRID = 16
WINDOW = (-10, 25, 40, 60, 70, 90)          # Mpc: across the box's edge
STACK = ("--mpc-unit", "1", "--method", "exact", "--grid", "10", "--fields", "density", "streams", "caustic")
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + str(detail)}", flush=True)


def folder(name):
    """An empty folder whose path has PATH characters"""
    at = str(TMP / name) + "/"
    if len(at) >= PATH:
        sys.exit(f"FAIL: the temporary folder's path is too long for this test: {TMP}")
    at = Path(at + "x" * (PATH - len(at)))
    shutil.rmtree(at.parent, ignore_errors=True)
    at.mkdir(parents=True)
    return at


def fnv(text):
    h = 1469598103934665603
    for c in text:
        h = (h ^ c) * 1099511628211 % 2 ** 64
    return f"{h:016x}"


def packed(name, at):
    """A folder's files in one, with the folder they were made in and the time of each"""
    files = sorted(p for p in at.rglob("*") if p.is_file())
    (at / "made.json").write_text(json.dumps({"folder": str(at), "time": {str(p.relative_to(at)): p.stat().st_mtime_ns for p in files}}))
    FILES.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(FILES / f"{name}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in [*files, at / "made.json"]:
            z.write(p, p.relative_to(at))
    print(f"made: {name}.zip, {len(files)} files, {(FILES / f'{name}.zip').stat().st_size / 1000:.0f} kB")


def opened(name):
    """The files as if they had been made here"""
    at = folder(name)
    with zipfile.ZipFile(FILES / f"{name}.zip") as z:
        z.extractall(at)
    made = json.loads((at / "made.json").read_text())
    (at / "made.json").unlink()
    for file, time in made["time"].items():
        p = at / file
        data = p.read_bytes().replace(made["folder"].encode(), str(at).encode())
        p.write_bytes(data)
        if p.parent.name == "cache":            # (the text that names the file: up to its values, or the length before it)
            at_text = 12 if p.suffix == ".tess" else 16
            key = data[:data.index(b"values\n")] if p.suffix == ".txt" else data[at_text:at_text + int.from_bytes(data[at_text - 4:at_text], "little")]
            p = p.rename(p.with_name(re.sub("[0-9a-f]{16}", fnv(key), p.name, count=1)))
        os.utime(p, ns=(time, time))
    return at


def listing(at):
    return {str(p.relative_to(at)): p.stat().st_mtime_ns for p in at.rglob("*") if p.is_file()}


def run(program, *args, env=None):
    p = subprocess.run([str(program), *map(str, args)], capture_output=True, text=True, env={**os.environ, **(env or {})})
    if p.returncode:
        print("\n".join("      | " + line for line in (p.stdout + p.stderr).splitlines()[-12:]))
    return p.returncode, p.stdout + p.stderr


def home(at):
    """The environment of lamina and the app: a data folder of its own and nothing of the user's"""
    (at.parent / "home").mkdir(exist_ok=True)
    return {"HOME": str(at.parent / "home"), "LAMINA_DATA_ROOT": str(at / "root"), "LAMINA_REPO": str(ROOT), "QT_QPA_PLATFORM": "offscreen"}


def drive(lamina, at):
    """The driver on the one snapshot of a data folder"""
    return run(lamina, "run", "ps", "-s", "TNG50-3-Dark", "-g", "8", "99", env={**home(at), "FIELDS": "density_a velocity_a"})


def stack(lamina, at, *more):
    return run(lamina, "stack", "--combined", at / "snap.hdf5", *STACK, "--out", at / "stack", "--cache", at.parent / "stack cache", *more, env=home(at))


# ---------------------------------------------------------------- the numbers
def limits(name):
    if name in ("streams", "a_streams"):
        return "count", 0, 0
    return ("own", 1e-5, 2e-6) if name in ("density", "a_den") else ("rms", 1e-4, 1e-5)


def clicks(ps, at, name, cache=None, **more):
    """What the point server says at 300 places"""
    points = np.random.default_rng(4).uniform(0, 100, (300, 3))
    kinds = READ[name][2:]                       # (the numbers after Estimator's own '--input-format 105')
    options = ["--ps-vertex-mass", *(["--input-format", *kinds] if kinds else [])]
    with Estimator(at / "snap.hdf5", binary=ps, mpc_unit=1, tessellation_cache=cache, options=options, **more) as est:
        f = est(points)
    return {k: np.asarray(getattr(f, k)).reshape(300, 1, 1, -1) for k in ("density", "velocity", "dispersion", "streams")}


def exact(ps, at, name, *more):
    """An exact run on a snapshot: what it said, or None"""
    code, said = run(ps, at / "snap.hdf5", TMP / "run", *READ[name], "--mpc-unit", 1, "--periodic", "--exact", "--ps-vertex-mass", "--ps-no-diagnostics",
                     "--grid", GRID, "--field", "density_a", "velocity_a", "--verbose", 2, *more)
    return said if code == 0 else None


def zoom(ps, at, name, *more):
    """An exact run's grids in WINDOW, and what it said"""
    said = exact(ps, at, name, "--grid-window", *WINDOW, *more)
    cells = [-(-b * GRID // 100) - a * GRID // 100 for a, b in zip(WINDOW[::2], WINDOW[1::2])]
    return {k: np.fromfile(TMP / f"run.{k}", "<f4").reshape(*cells, -1) for k in ("a_den", "a_vel")} if said else {}, said or ""


def make(programs, stored):
    """The files anew, and the numbers without them: from the programs' plain runs"""
    ps, lamina, app = (programs / p for p in ("PS-DTFE", "lamina", "lamina-app"))
    for name, (kind, n, size) in SETS.items():
        at = folder(name)
        _engine_boxes.write(at / "snap.hdf5", _engine_boxes.sheet(kind, n, size=size))
        (at / "cache").mkdir()
        assert exact(ps, at, name, "--tessellation-cache", at / "cache", *MADE[name])
        kept = [p.suffix for p in (at / "cache").iterdir()]
        assert kept.count(".flat") == 8 if name != "whole" else kept == [".tess"], kept
        packed(name, at)
        if stored.writing(name + " clicks"):
            stored.keep(name + " clicks", clicks(ps, at, name), own=("density", "streams"), fine=("velocity",))
        if stored.writing(name + " zoom"):
            got = zoom(ps, at, name)[0]
            stored.keep(name + " zoom", got, own=("a_den",), fine=("a_vel",))

    at = folder("run")
    snap = at / SIM / "snapdir_099" / "combined_099.hdf5"
    snap.parent.mkdir(parents=True)
    _engine_boxes.write(snap, _engine_boxes.sheet("folds", 10, size=0.12))
    assert drive(lamina, at)[0] == 0
    packed("run", at)

    at = folder("stack")
    _engine_boxes.write(at / "snap.hdf5", _engine_boxes.sheet("folds", 10, size=0.12))
    assert stack(lamina, at, "--max-slices", 5)[0] == 0
    packed("stack", at)
    assert stack(lamina, at)[0] == 0
    if stored.writing("stack"):
        stored.keep("stack", slices(at), own=("density", "streams"))
    settings(app, lamina)


def slices(at):
    return {what: np.fromfile(at / "stack" / f"{what}.{kind}", {"f32": "<f4", "u16": "<u2", "u8": "u1"}[kind]).reshape(10, 10, 10, 1)
            for what, kind in (("density", "f32"), ("streams", "u16"), ("caustic", "u8"))}


def settings(app, lamina):
    """O6's: three jobs in a queue, of which the first one is running as the app closes, and a preset of the Grids tab"""
    tabs.APP, tabs.LAMINA = app, lamina
    at = folder("app")
    root, _ = tabs.tab_root(at)
    _engine_boxes.write(at / "snap.hdf5", _engine_boxes.sheet("folds", 5, size=0.12))
    jobs = tabs.new_jobs()
    for d in jobs.values():
        if "data_root" in d:
            d["data_root"] = str(root)
    jobs["spec"].update(sim="TNG50-3-Dark", snapshots=[4, 33], fields=["density_a", "vorticity_a"], grid=512, estimator="dtfe")
    jobs["custom"].update(input_file=str(at / "snap.hdf5"), grid=256, estimator="dtfe")
    jobs["plots"].update(sim="TNG50-3-Dark", snapshots=[33], sets=["fields", "voidpop"])
    shown(at, jobs, [{"tab": 1}, {"preset": ["save", "grids", "mine"]}], enqueue=[1, 2, 3])
    for file in at.glob("plain*"):
        shutil.rmtree(file)
    packed("app", at)


def shown(at, jobs, do, **more):
    """The app after these steps, with the settings in a folder"""
    return tabs.app_tabs(jobs, [1], at.parent, env=tabs.plain_env(at.parent), app_args=["--settings", str(at / "app.ini")], do=do, **more)["did"][-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--make", metavar="FOLDER")
    ap.add_argument("--write", nargs="*")
    args = ap.parse_args()
    if DOUBLE or sys.platform == "win32":
        print("SKIP: the files are of the single-precision build, and name each other by paths that begin with '/'")
        return 0
    if not args.no_build and not args.make:
        subprocess.run([*make_cmd(), "lamina", "lamina-app"], check=True, stdout=subprocess.DEVNULL)
    TMP.mkdir(parents=True, exist_ok=True)
    stored = Stored("old_files_test", args.write)
    if args.make:
        make(Path(args.make).resolve(), stored)
    ps, lamina, app = (ROOT / p for p in ("PS-DTFE", "lamina", "lamina-app"))

    for tag, name in (("O1", "folds"), ("O2", "zoom"), ("O3", "whole")):
        at = opened(name)
        before = listing(at)
        flat = {"flat_mesh": True} if name != "whole" else {}
        why = stored.missing(name + " clicks") or stored.missing(name + " zoom")
        if why:
            check(f"{tag} {name}", False, why)
            continue
        ok, line = close(stored.whole(name + " clicks"), clicks(ps, at, name, at / "cache", **flat), limits)
        check(f"{tag} {name}, a click: the stored numbers", ok, line)
        check(f"{tag} ... no file written", listing(at) == before, sorted(set(listing(at).items()) ^ set(before.items())))
        grids, said = zoom(ps, at, name, "--tessellation-cache", at / "cache", *MADE[name][:4])           # (the split, as Explore's zoom names it)
        ok, line = close(stored.whole(name + " zoom"), grids, limits)
        check(f"{tag} {name}, an exact zoom: the stored numbers", ok, line)
        read = "the snapshot is not read" if name != "whole" else "Reused the cached tessellation"
        check(f"{tag} ... from the kept files, none written", listing(at) == before and read in said, sorted(set(listing(at).items()) ^ set(before.items())))

    at = opened("run")
    log = at / SIM / "snapdir_099" / "ps_output.runlog"
    p = subprocess.run([str(lamina), "runs", "log", str(log), "--json"], capture_output=True, text=True, env={**os.environ, **home(at)})
    told = json.loads(p.stdout) if p.returncode == 0 else {}
    have = told.get("settings", {})
    check("O4 the run log: a finished exact run and its settings", told.get("ok") is True and told.get("exact") is True and told.get("grid") == 8
          and {k: have.get(k) for k in ("estimator", "grid", "quality", "vertex_mass", "caustics")} == dict(estimator="ps", grid=8, quality="exact", vertex_mass=True, caustics=True)
          and have.get("fields") == ["density_a", "velocity_a"] and len(told.get("outputs", [])) == 6, {k: told.get(k) for k in ("ok", "grid", "fields", "outputs")})
    record, program = at / SIM / "snapdir_099" / "ps_output.manifest.json", (ROOT / "PS-DTFE").stat()
    kept = json.loads(record.read_text())           # (a program built anew makes everything again: the record gets the stamp of this one)
    kept["run"]["binary"].update(size=program.st_size, mtime_ns=program.st_mtime_ns)
    record.write_text(json.dumps(kept))
    before = listing(at)
    code, said = drive(lamina, at)
    check("O4 the same command again starts nothing", code == 0 and "0 processed, 0 skipped, 0 failed, 1 up to date" in said and listing(at) == before, said.strip().splitlines()[-1] if said.strip() else "")

    at = opened("stack")
    first = {k: a[:5].copy() for k, a in slices(at).items()}
    code, said = stack(lamina, at)
    check("O5 a stopped stack goes on where it stopped", code == 0 and "5 of 10 slices to compute" in said, next((line for line in said.splitlines() if "slices to compute" in line), said[-200:]))
    now = slices(at)
    check("O5 ... the first slices stay", all(np.array_equal(first[k], now[k][:5]) for k in now) and all(a.any() for a in first.values()))
    why = stored.missing("stack")
    check("O5 ... all ten are the stored ones", *((False, why) if why else close(stored.whole("stack"), now, lambda name: ("own", 1e-5, 2e-6) if name == "density" else ("count", 0, 0))))

    at = opened("app")
    old = tabs.read_settings(at / "app.ini")
    titles = [e["title"] for e in json.loads(old["queue"])]
    p = subprocess.run([str(lamina), "job", "queue"], input=old["queue"], capture_output=True, text=True, env={**os.environ, **home(at)})
    entries = json.loads(p.stdout)["entries"] if p.returncode == 0 else []
    check("O6 the queue: every job has its commands", len(entries) == 3 and all(e["ok"] and "\nCommands:\n" in e["detail"] for e in entries)
          and "-g 512" in entries[0]["detail"] and "4 33" in entries[0]["detail"] and "--grid 256" in entries[1]["detail"], [e.get("line") for e in entries] or p.stderr[-300:])
    now = {**json.loads(old["spec"]), "grid": 1024, "estimator": "ps"}
    got = shown(at, {"spec": now}, [{"tab": 1}, {"preset": ["choose", "grids", "mine"]}])
    check("O6 ... the app shows them", got["queue"] == titles and len(titles) == 3, got["queue"])
    spec = got["jobs"]["spec"]
    check("O6 the preset sets the tab", (spec["grid"], spec["estimator"], spec["fields"]) == (512, "dtfe", ["density_a", "vorticity_a"]), {k: spec[k] for k in ("grid", "estimator", "fields")})

    left = stored.finish()
    check("every stored answer was asked for", not left, left)
    print("RESULT: " + ("FAIL" if failed else "OK"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
