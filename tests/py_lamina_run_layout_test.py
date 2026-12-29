"""One layout for every run (src/analysis/runs/run_layout.h, tool_runs_grids.cc) and how Explore lists them (explore_runs.cc),
on a made-up data folder with every kind of run in it, new and old places, and on a small DMO run that is really run.
  * lamina runs list: every set of grids is found, wherever in its run it lies, one simulation per run, by kind of
    simulation, box and particles (finest first), redshift and grid; grids of solver files, reduced copies and
    catalogues are not taken for runs.
  * the numbers: a run's outputs as TNG's snapshots at their redshifts, past z = 0 on from 100; outputs that match none
    keep the run's own numbers.
  * lamina runs grids / place: PS-DTFE into <run>/snapdir_NNN with the options of the run's marker file, in Mpc: the
    density is that of PS-DTFE called by hand in the snapshot's Mpc/h, the velocity too; a second call skips them, but makes
    those of another snapshot again and stops where other options are asked for.
  * a zoom's window: a cube of whole cells, its place in the box as PS-DTFE took it.
  * the app: the Simulation menu's headings, the table of all runs (its order, sorting, filter, Open in Explore).
Usage:  python3 tests/py_lamina_run_layout_test.py      (exit 0 = pass; needs ./lamina, ./PS-DTFE, h5py, numpy)"""
import json
import os
import shutil
import site
import subprocess
import sys
import time
from pathlib import Path

from _app_golden import AppGolden, plain_env
from _harness import REPO, check_ok as check, setup, summary
from _monofonic import stand_in

TMP = Path(setup("lamina_layout_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = REPO / "lamina-app"
words = AppGolden("py_lamina_run_layout_test", TMP)
PS = REPO / ("PS-DTFE-double" if os.environ.get("LAMINA_TEST_PRECISION") == "double" else "PS-DTFE")
if not LAMINA.exists() or not PS.exists() or sys.platform == "win32":
    print(f"SKIP: {LAMINA} or {PS} not built, or Windows (the stand-in for monofonIC is a script)")
    sys.exit(0)
try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)

REAL = np.float64 if PS.name.endswith("double") else np.float32
H = 0.6774
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}, "LAMINA_ANALYSIS_CACHE": str(TMP / "cache"),
       "HOME": str(TMP / "home"), "PYTHONUSERBASE": site.getuserbase()}       # (the stand-in's h5py may be the user's own)


def lamina(*args):
    p = subprocess.run([str(LAMINA), *map(str, args)], capture_output=True, text=True, env=ENV, cwd=TMP)
    return p.returncode, p.stdout, p.stderr


# ---- a made-up data folder: what is on disk of every kind, in old and new places ----
ROOT = TMP / "data"
FLAGS = "--periodic --mpc-unit 1 --ps-elements quadratic --ps-lattice-ids --ps-lagrangian-input ics/ics.hdf5"


def grids(root, n=8):
    root = Path(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    np.ones((n,) * 3, REAL).tofile(f"{root}.a_den")


def snap(path, box, z, n=8, h=H):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        g = f.create_group("Header")
        for k, v in (("BoxSize", float(box)), ("Redshift", float(z)), ("Time", 1 / (1 + z)), ("HubbleParam", h),
                     ("NumPart_Total", np.array([0, n**3, 0, 0, 0, 0], np.int64))):
            g.attrs[k] = v


def run(folder, zs, marker="dmo.json", box=205.0, n=624, **more):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / marker).write_text(json.dumps({"box_mpc_h": box, "particles": n, "cosmology": {"h": H}, "redshifts": zs,
                                             "ps_dtfe": FLAGS, **more}))
    for i, z in enumerate(sorted(zs, reverse=True)):
        snap(folder / f"output/snapshot_{i:03d}.hdf5", box, z)


for sim, box in (("TNG50", 35000), ("TNG300", 205000)):
    for num, z in ((50, 1.0), (99, 0.0)):
        d = ROOT / sim / f"{sim}-3-Dark" / f"snapdir_{num:03d}"
        snap(d / f"combined_{num:03d}.hdf5", box, z, 540 if sim == "TNG50" else 625)
        for name, n in (("ps_output", 16), ("output", 16), ("ps_output512", 8)):
            grids(d / name, n)
        grids(d / "coarse256/ps_output", 4)
Z = [20.05, 1.0, 0.0, -0.333333, -0.666667]
dmo = ROOT / "TNG300/TNG300-DMO-624"
run(dmo, Z)
grids(dmo / "snapdir_099/ps_output512")                                     # the new place
grids(dmo / "lamina/ps_output")                                             # beside the run, no snapshot named: listed as it is
grids(dmo / "grids/snapshot_003")                                           # the cluster script's place until now
run(ROOT / "TNG300/TNG300-DMO-624-mirror", [0.0], "twin.json", inverted=True,      # (as a run made before 2027 has it)
    cosmology={"h": H, "Omega_m": 0.25, "Omega_L": 0.75, "sigma_8": 0.9})
grids(ROOT / "TNG300/TNG300-DMO-624-mirror/snapdir_099/ps_output")
run(ROOT / "Gpc/Gpc-910", [0.0], box=680.0, n=910, sim="Gpc")
grids(ROOT / "Gpc/Gpc-910/lamina/snapdir_000/ps_output")                     # the 1 Gpc box as it was run
run(dmo / "zoom_halo1_2x", [0.0], "zoom.json", parent={"particles": 624}, refine=2, ps_dtfe="--periodic --mpc-unit 1")
grids(dmo / "zoom_halo1_2x/snapdir_099/ps_output")
(ROOT / "TNG300/TNG300-box-set").mkdir()
(ROOT / "TNG300/TNG300-box-set/set.json").write_text("{}")
for seed in (1001, 1002):
    run(ROOT / f"TNG300/TNG300-box-set/box-{seed}", [0.0])
    grids(ROOT / f"TNG300/TNG300-box-set/box-{seed}/grids/000/ps_output")
quijote = ROOT / "Quijote/Quijote-fiducial-0"
grids(quijote / "snapdir_099/ps_output")
(quijote / "quijote.json").write_text(json.dumps({"box_mpc_h": 1000.0, "particles": 512**3, "parameters": {"h": 0.6711}}))
grids(ROOT / "Custom/my_snapshot")                                             # (the older name of 'Own files')
grids(ROOT / "Own files/other_snapshot")
demo = TMP / "elsewhere"
grids(demo / "demo/demo")

rc, out, err = lamina("runs", "list", "--root", ROOT, "--dir", demo, "--json")
rows = json.loads(out) if rc == 0 else []
order = []
for r in rows:
    if (r["kind"], r["simulation"]) not in order:
        order.append((r["kind"], r["simulation"]))
want = [("tng", "TNG50-3-Dark"), ("tng", "TNG300-3-Dark"), ("dmo", "TNG300-DMO-624"), ("dmo", "TNG300-DMO-624-mirror"),
        ("gpc", "Gpc-910"), ("zoom", "TNG300-DMO-624-zoom_halo1_2x"), ("box-set", "TNG300-box-set-1001"),
        ("box-set", "TNG300-box-set-1002"), ("quijote", "Quijote-fiducial-0")]
check("runs list: every run, by kind, box and particles", rc == 0 and order[:9] == want and {k for k, _ in order[9:]} == {"custom"}, str(order) + err)
check("  every set of grids once: 2 x 2 x 3 of TNG, 3 of the DMO run, one of each other run, the user's own", len(rows) == 12 + 3 + 6 + 3,
      "\n".join(r["root"] for r in rows))
tng = [(r["snapshot"], r["grid"], Path(r["root"]).name) for r in rows if r["simulation"] == "TNG300-3-Dark"]
check("  within a run by snapshot, the finest grid first, PS-DTFE before DTFE", tng == [
    (s, n, o) for s in (50, 99) for n, o in ((16, "ps_output"), (16, "output"), (8, "ps_output512"))], str(tng))
by = {}
for r in rows:
    by.setdefault(r["simulation"], []).append(r)
g = by["Gpc-910"][0]
check("  the 1 Gpc box's snapshot 000 is TNG's 099: today", g["snapshot"] == 99 and g["redshift"] == 0 and g["particles"] == 910
      and abs(g["box_mpc"] - 680 / H) < 1e-6, str(g))
check("  what a run differs in from the box it is a DMO run of", by["TNG300-DMO-624"][0]["variant"] == ""
      and by["TNG300-DMO-624-mirror"][0]["variant"] == "inverted, Omega_m = 0.25, sigma_8 = 0.9", by["TNG300-DMO-624-mirror"][0]["variant"])
t = {Path(r["root"]).name: r for r in by["TNG300-DMO-624"]}
check("  a grid named after the run's own snapshot gets its moment (003: past today, 100)", t["snapshot_003"]["snapshot"] == 100
      and abs(t["snapshot_003"]["redshift"] + 0.333333) < 1e-5, str(t["snapshot_003"]))
check("  a zoom counts the particles its finest region would need", by["TNG300-DMO-624-zoom_halo1_2x"][0]["particles"] == 1248)

# ---- the numbers ----
rc, out, err = lamina("runs", "place", dmo / "output/snapshot_004.hdf5", "--name", "ps_a")
check("runs place: past today 100, 101, ...", rc == 0 and out.strip() == str(dmo / "snapdir_101/ps_a") and (dmo / "snapdir_101").is_dir(), out + err)
odd = ROOT / "TNG300/odd"
run(odd, [1.0, 0.995, 0.0])                                                  # two outputs on one TNG snapshot
rc, out, err = lamina("runs", "place", dmo / "output/snapshot_000.hdf5", "--name", "ps_a", "--dry-run", "--settings")
check("  --dry-run makes no folder and no settings", rc == 0 and not Path(out.strip()).parent.exists(), out + err)
other = TMP / "another run/ics.hdf5"
other.parent.mkdir()
other.write_bytes(b"")
rc, out, err = lamina("runs", "place", dmo / "output/snapshot_004.hdf5", "--name", "ps_a", "--settings", "--ps-elements", "delaunay",
                      "--ps-lagrangian-input", other, "-g", 64)
side = json.loads((dmo / "snapdir_101/ps_a.gui.json").read_text()) if rc == 0 else {}
check("  --settings: straight cells and another run's initial conditions, in a path with a space", rc == 0 and "elements" not in side
      and "lattice_sites" not in side and side["lagrangian_file"] == str(other) and side["grid"] == 64, out + err + str(side))
rc, out, _ = lamina("runs", "place", odd / "output/snapshot_001.hdf5")
check("  outputs that do not match TNG's one to one keep the run's own numbers", out.strip() == str(odd / "snapdir_001/ps_output"), out)
rc, _, err = lamina("runs", "place", demo / "demo/demo.a_den")
check("  refused: a file that is no run's snapshot", rc != 0 and err.strip() != "", err)

# ---- a real DMO run: PS-DTFE through 'runs grids' and by hand ----
L, N, G = 60.0, 32, 48
real = ROOT / "TNG300/small-dmo"
rc, out, err = lamina("dmo", real, "--sim", "custom", "--code", "pm", "--box", L, "--particles", N, "--redshifts", "1,0", "--pm-steps", 10, "--pm-factor", 2,
                      "--seed", 7, "--monofonic", stand_in(TMP / "monofonIC"))
check("a small DMO run", rc == 0 and (real / "output/snapshot_001.hdf5").exists(), (out + err)[-500:])
rc, out, err = lamina("runs", "grids", real, "--dry-run", "-g", G)
check("runs grids --dry-run says the commands and makes nothing", rc == 0 and "snapdir_050" in out + err and "snapdir_099" in out + err
      and not (real / "snapdir_050").exists(), out + err)
rc, out, err = lamina("runs", "grids", real, "-g", G)
made = sorted(p.parent.name for p in real.glob("snapdir_*/ps_output.a_den"))
check("runs grids: both snapshots, in the folders of TNG's 050 and 099", rc == 0 and made == ["snapdir_050", "snapdir_099"], (out + err)[-600:])
hand = TMP / "hand"
subprocess.run([str(PS), str(real / "output/snapshot_001.hdf5"), str(hand), "-g", str(G), "--periodic", "--mpc-unit", "1", "--ps-elements",
                "quadratic", "--ps-lattice-ids", "--ps-lagrangian-input", str(real / "ics/ics.hdf5"), "--field", "density_a", "velocity_a"],
               capture_output=True, env=ENV, check=True)
a, b = (np.fromfile(f"{p}.a_den", REAL) for p in (real / "snapdir_099/ps_output", hand))
va, vb = (np.fromfile(f"{p}.a_vel", REAL) for p in (real / "snapdir_099/ps_output", hand))
check("  the density of PS-DTFE called by hand in Mpc/h, and its velocity in km/s", a.size == G**3 and np.allclose(a, b, rtol=2e-3, atol=2e-3)
      and np.sqrt(((va - vb) ** 2).mean()) < 2e-3 * np.sqrt((vb**2).mean()), f"{np.abs(a / b - 1).max()} {np.abs(va - vb).max()}")
side = json.loads((real / "snapdir_099/ps_output.gui.json").read_text())
check("  the settings beside them: the snapshot, Mpc, the cells", side["input_file"] == str(real / "output/snapshot_001.hdf5") and side["mpc_unit"] == H
      and side["elements"] == "quadratic" and abs(side["box_mpc"][1] - L / H) < 1e-9 and side["redshift"] == 0 and side["grid"] == G, str(side))
stamp = (real / "snapdir_099/ps_output.a_den").stat().st_mtime_ns
rc, out, err = lamina("runs", "grids", real, "-g", G)
check("  again: they are there, skipped", rc == 0 and "grids there, skipped" in out + err
      and (real / "snapdir_099/ps_output.a_den").stat().st_mtime_ns == stamp, out + err)

# ---- grids that are not the snapshot's, or not as asked for ----
RUNS = {n: real / f"snapdir_{n}/ps_output" for n in ("050", "099")}


def dates():
    return {n: Path(f"{p}.a_den").stat().st_mtime_ns for n, p in RUNS.items()}


def settings(p, **new):
    s = json.loads(Path(f"{p}.gui.json").read_text())
    Path(f"{p}.gui.json").write_text(json.dumps({k: v for k, v in {**s, **new}.items() if v is not None}))
    return s


was = dates()
for options, word in ((("-g", 32), "--grid 48 and not 32"), (("-g", G, "--ps-elements", "delaunay"), "--ps-elements quadratic and not delaunay"),
                      (("-g", G, "--ps-subdivide", 3), "--ps-subdivide 2 and not 3"),
                      (("-g", G, "--grid-window", 0, 20, 0, 20, 0, 20), "--grid-window none and not 0")):
    rc, out, err = lamina("runs", "grids", real, *options)
    check(f"runs grids with other options than the grids there ({word}): stops, makes nothing", rc != 0 and word in err and "--force" in err and dates() == was,
          (out + err)[-400:])
settings(RUNS["050"], redshift=3.0)
rc, out, err = lamina("runs", "grids", real, "-g", G)
now = dates()
check("  grids of another redshift: made again, the others not", rc == 0 and "of z = 3" in out and now["050"] != was["050"] and now["099"] == was["099"]
      and settings(RUNS["050"])["redshift"] != 3.0, (out + err)[-400:])
rc, out, err = lamina("voids", RUNS["099"], "--smooth-cells", 1.5, "--footprint", 3)
voids = list(RUNS["099"].parent.glob("ps_output.voids_*.h5"))
Path(f"{RUNS['099']}.a_velDivMean").write_bytes(b"of the run before")
rc, out, err = lamina("dmo", real, "--sim", "custom", "--code", "pm", "--box", L, "--particles", N, "--redshifts", "1,0", "--pm-steps", 14, "--pm-factor", 2,
                      "--seed", 7, "--reuse-ics")
rc1, out, err = lamina("runs", "grids", real, "-g", G)
aside = sorted(p.name for p in RUNS["099"].parent.glob("ps_output.superseded/*/*"))
c = np.fromfile(f"{RUNS['099']}.a_den", REAL)
check("  the DMO run made once more: its grids are made again, the catalogue and mean-field grid of the old ones set aside", rc == rc1 == 0 and len(voids) == 1
      and out.count(": made again") == 2 and c.size == G**3 and not np.array_equal(a, c) and not voids[0].exists()
      and {voids[0].name, "ps_output.a_velDivMean"} <= set(aside), f"{rc} {rc1} {aside} {[v.exists() for v in voids]} {[l for l in out.splitlines() if 'snapshot' in l][:6]} {np.array_equal(a, c)}")
was = dates()
rc, out, err = lamina("runs", "grids", real, "-g", G)
check("  and skipped from then on", rc == 0 and out.count("skipped") == 2 and "Not known" not in out and dates() == was, (out + err)[-400:])
# a run copied elsewhere: other paths and dates; and grids whose settings do not say of which file they are
copy = TMP / "copied/small-dmo"
shutil.copytree(real, copy, copy_function=shutil.copyfile)
for f in (copy / "output").glob("snapshot_*.hdf5"):
    os.utime(f, ns=(now_ns := time.time_ns() + 10**9, now_ns))
den = copy / "snapdir_099/ps_output.a_den"
stamp = den.stat().st_mtime_ns
rc, out, err = lamina("runs", "grids", copy, "-g", G)
check("  a copied run keeps its grids, with a word", rc == 0 and out.count("Not known to be this snapshot's") == 2 and den.stat().st_mtime_ns == stamp, (out + err)[-400:])
Path(f"{RUNS['050']}.gui.json").unlink()
settings(RUNS["099"], input_size=None, input_mtime_ns=None)
rc, out, err = lamina("runs", "grids", real, "-g", G)
check("  without settings too; settings without the snapshot's size and date go by the grids' date", rc == 0 and out.count("skipped") == 2
      and out.count("Not known") == 1 and dates() == was, (out + err)[-400:])
rc, out, err = lamina("runs", "grids", real, "-g", 28, "--force", "--snapshots", 0)      # (28^3 as 48^3 in the table below: "8^3")
check("  --force makes them with the new options", rc == 0 and Path(f"{RUNS['050']}.a_den").stat().st_size == 28**3 * a.itemsize
      and settings(RUNS["050"])["grid"] == 28, (out + err)[-400:])

# ---- a window, as a zoom has: any edges become a cube of whole cells ----
zoom = ROOT / "TNG300/small-zoom"
(zoom / "output").mkdir(parents=True)
os.link(real / "output/snapshot_001.hdf5", zoom / "output/snapshot_000.hdf5")
(zoom / "ics").mkdir()
os.link(real / "ics/ics.hdf5", zoom / "ics/ics.hdf5")
w = [10.03, 30.2, 5.1, 25.3, 47.7, 67.9]                                     # (the last one goes round the box)
(zoom / "zoom.json").write_text(json.dumps({"box_mpc_h": L, "particles": N, "cosmology": {"h": H}, "redshifts": [0.0], "refine": 2,
                                            "parent": {"particles": N}, "ps_dtfe": "--periodic --mpc-unit 1 --ps-lagrangian-input ics/ics.hdf5 "
                                            f"--grid 96 --grid-window {' '.join(map(str, w))}"}))
rc, out, err = lamina("runs", "grids", zoom, "--field", "density_a")
den = np.fromfile(zoom / "snapdir_099/ps_output.a_den", REAL) if rc == 0 else np.zeros(1)
n = round(den.size ** (1 / 3))
check("runs grids of a zoom: its window as a cube of whole cells", rc == 0 and n == 32 and n**3 == den.size, (out + err)[-600:])
subprocess.run([str(PS), str(real / "output/snapshot_001.hdf5"), str(TMP / "whole"), "-g", "96", "--periodic", "--mpc-unit", "1",
                "--ps-lagrangian-input", str(real / "ics/ics.hdf5"), "--field", "density_a"], capture_output=True, env=ENV, check=True)
whole = np.fromfile(TMP / "whole.a_den", REAL).reshape((96,) * 3)
lo = [round(v / (L / 96)) for v in w[0::2]]
part = whole[np.ix_(*[(np.arange(n) + k) % 96 for k in lo])]
rc, out, err = lamina("runs", "list", "--root", ROOT, "--json")
z = next((r for r in json.loads(out) if r["simulation"] == "small-zoom"), {}) if rc == 0 else {}
check("  the cells are those of the whole box's grid there", n**3 == den.size and np.allclose(den.reshape((n,) * 3), part, rtol=5e-3, atol=5e-3),
      f"{lo} {np.abs(den.reshape((n,) * 3) - part).max() if n**3 == den.size else den.size}")
check("  Explore's box is that part of it, in Mpc", abs((z.get("grid_box_mpc") or 0) - n * L / H / 96) < 1e-6
      and abs(z["box_mpc"] - L / H) < 1e-6, str(z))

# ---- the app ----
if APP.exists():
    gpc = str(ROOT / "Gpc/Gpc-910/lamina/snapdir_000/ps_output")
    steps = [{"tab": 5, "dump": True}, {"runs": {"sort": 0}}, {"runs": {"filter": "tng300 8^3", "sort": 3, "descending": True}},
             {"runs": {"filter": "", "select": gpc, "show": True}}, {"dump": True}, {"set": {"grid_toggle": True}}, {"dump": True}]
    (TMP / "steps.json").write_text(json.dumps({"steps": steps}))
    p = subprocess.run([str(APP), "--root", str(ROOT), "--dir", str(demo), "--explore-steps", str(TMP / "steps.json")], capture_output=True,
                       text=True, timeout=300, env=plain_env(TMP, **{k: ENV[k] for k in ("HOME", "PYTHONUSERBASE", "LAMINA_ANALYSIS_CACHE")}))
    d = json.loads(p.stdout) if p.returncode == 0 else []
    check("the app reads the folder", bool(d), p.stderr[-600:])
    if d:
        menu = d[0]["simulation_menu"]
        heads = [m[2:] for m in menu if m.startswith("# ") and len(m) > 2]
        kinds = {}
        for r in json.loads(out):
            kinds.setdefault(r["kind"], set()).add(r["simulation"])
        below = [set(part.split("\n")[1:]) for part in "\n".join(menu).split("# ")[1:]]
        check("the Simulation menu: a heading per kind, its runs below it", len(heads) == 6 and menu[0] == "# " + heads[0]
              and all(kinds[k] <= b for k, b in zip(("tng", "dmo", "gpc", "zoom", "box-set", "quijote"), below))
              and menu[1:3] == ["TNG50-3-Dark", "TNG300-3-Dark"], f"{menu} {kinds}")
        check("  it opens on a simulation, not on a heading, today's finest grid", d[0]["group"] == "TNG50-3-Dark"
              and d[0]["output_menu"] == ["ps_output", "output", "ps_output512"] and d[0]["output"].endswith("snapdir_099/ps_output"), d[0]["output"])
        table = d[1]["rows"]
        check("All runs: a row per set of grids, in the menus' order", len(table) == len(json.loads(out)) + 1
              and [r[0] for r in table[:6]] == ["TNG50-3-Dark"] * 6 and table[0][4] == "050", f"{len(table)} {table}")
        row = next(r for r in table if r[0] == "Gpc-910")
        check("  with its box, particles, redshift, snapshot, output, grid; its place and kind in the details", row[:7] == [
            "Gpc-910", f"{680 / H:.1f}", "910³", "0.00", "099", "ps_output", "8³"]
            and gpc in d[3]["detail"], f"{row} {d[3]['detail']}")
        some = d[2]["rows"]
        check("  filtered by words of any column and sorted by redshift", some and all("TNG300" in " ".join(r) + str(real if r[0] == real.name else "") and "8³" in r[6] for r in some)
              and [float(r[3]) for r in some if r[3] != "—"] == sorted((float(r[3]) for r in some if r[3] != "—"), reverse=True), str(some))
        check("  Open in Explore: the map of that run", d[3]["output"] == gpc and d[4]["group"] == "Gpc-910", d[4]["info"])
        sims = d[-1]["grid"]["sims"]
        check("the figure grid's menus have the headings too", [s for s in sims if s in heads] == heads and d[-1]["grid"]["rows"][0][0] == "Gpc-910", str(sims))

        def t_words():
            words.say("the Simulation menu", menu)
            words.say("All runs, a 1 Gpc box", " | ".join([*row[:9], *row[10:]]))      # (all but its date)
            words.say("All runs, its details", [ln for ln in d[3]["detail"].splitlines() if not ln.startswith("Written")])
            words.say("All runs, the line below it: all, filtered", [d[1]["summary"], d[2]["summary"]])
            words.say("a run's line in Explore", d[4]["info"])
        words.check("what the app calls the runs", t_words)
else:
    print("   SKIP  the app's menus and table (needs lamina-app)")

sys.exit(summary())
