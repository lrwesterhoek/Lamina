"""lamina dmo (src/analysis/tools/tool_dmo.cc): the settings it writes for monofonIC and Gadget-4, its refusals, and its
seed check, without either program (they are separate installs).
  * settings: --write-only for TNG300 writes monofonic.conf (GridRes, BoxLength, the GenIC seed, the NGENIC generator,
    the lattice load), Gadget-4's outputs.txt (ascending scale factors), param.txt and Config.sh, and dmo.json with
    the PS-DTFE flags; TNG100/TNG50 presets; --sim custom.
  * refusals: an odd particle count, an unknown --sim, --sim custom without --box/--seed.
  * paths: param.txt / params.yml name files relative to the run folder (Gadget-4 cuts a value at a space); a folder
    with a space; the warning when open programs leave too little memory free (LAMINA_FREE_GB fakes it).
  * speed options: --pm-factor, --timesplit, --rcut, --accuracy (fast, high, loose) in Config.sh/param.txt; ztarget and the LPT order in
    monofonic.conf; --code swift's params.yml/outputs.txt/run_dmo.sh; --swift-ics on a mock IC file (twice);
    their refusals; a SWIFT snapshot's header (3-vector BoxSize) read by the Custom job's sidecar.
  * the future: output redshifts below 0 (Gadget-4's TimeMax, SWIFT's a_end); --code pm follows a plane wave past z = 0
    and --continue goes on from the last snapshot as one straight run does.
  * the 1 Gpc box (--sim Gpc: its own code, seeds, memory and disk at 910^3); compact snapshots against --full-snapshots.
  * --invert (the mirror universe): DoInversion, dmo.json, the seed check's sign, a folder of its own, ICs of the other
    sign refused.
  * --code pm: a plane wave against the Zel'dovich solution, the box edge, and a run stopped at a time limit after every
    step (restart files, --continue) against the same run in one go, also when that run had itself gone on from a
    snapshot; the battery warning (a stand-in pmset).
  * seed check: --check against a 'TNG' file whose particles carry the same displacement field (a glass, in its own
    units) passes; against an unrelated field it stops with exit 1.
Usage:  python3 tests/py_lamina_dmo_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy)"""
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import sys

from _harness import REPO, check_ok as check, setup, summary
from _monofonic import stand_in

TMP = Path(setup("lamina_dmo_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)


def dmo(folder, *args, env=None, cwd=None):
    # (outside any batch job, as on a laptop: inside one the run would start with srun; see py_lamina_cluster_test.py)
    base = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    p = subprocess.run([str(LAMINA), "dmo", str(folder), *args], capture_output=True, text=True, cwd=cwd,
                       env={**base, **(env or {})})
    return p.returncode, p.stdout + p.stderr


def conf(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


# ---- settings ----
rc, log = dmo(TMP / "t300", "--sim", "TNG300", "--code", "gadget4", "--redshifts", "3,0,1", "--write-only")
check("TNG300 --write-only exits 0", rc == 0, log[-400:])
mc = conf(TMP / "t300/ics/monofonic.conf")
check("monofonIC: 624^3 in 205 Mpc/h, seed 2695896, NGENIC, lattice load",
      mc.get("GridRes") == "624" and float(mc.get("BoxLength", 0)) == 205 and mc.get("seed") == "2695896"
      and mc.get("generator") == "NGENIC" and mc.get("ParticleLoad") == "sc" and float(mc.get("zstart", 0)) == 127,
      str(mc))
a = [float(x) for x in (TMP / "t300/gadget4/outputs.txt").read_text().split()]
check("Gadget-4 outputs: ascending scale factors of z = 3, 1, 0", np.allclose(a, [0.25, 0.5, 1.0]), str(a))
par = (TMP / "t300/gadget4/param.txt").read_text()
check("Gadget-4 param: the ICs, h, Omega0, box", "ics/ics" in par and "0.6774" in par and "0.3089" in par
      and "205" in par, par[:300])


def g4_values(text):
    """Gadget-4's reading of a param.txt: the first two whitespace-separated words of each non-comment line"""
    out = {}
    for line in text.splitlines():
        w = line.split()
        if len(w) >= 2 and w[0][0] not in "%#":
            out[w[0]] = (w[1], len(w))
    return out


pv = g4_values(par)
check("Gadget-4 param: paths relative to the run folder (Gadget-4 keeps a value only up to its first space)",
      pv.get("InitCondFile") == ("ics/ics", 2) and pv.get("OutputDir") == ("output", 2)
      and pv.get("OutputListFilename") == ("gadget4/outputs.txt", 2), str(pv)[:400])
cfg = (TMP / "t300/gadget4/Config.sh").read_text()
js = json.loads((TMP / "t300/dmo.json").read_text())
check("Gadget-4 Config.sh: periodic TreePM, the time split, RCUT 4.5, an even PM mesh of 1, 1.5 or 2 x 624 (auto: "
      "what fits in memory), recorded in dmo.json",
      "PERIODIC" in cfg and "TREEPM_NOTIMESPLIT" not in cfg and "RCUT=4.5" in cfg
      and f"PMGRID={js.get('pm_mesh')}\n" in cfg and js.get("pm_mesh") in (624, 936, 1248)
      and js.get("timesplit") == "on" and js.get("rcut") == 4.5, cfg + str(js))
check("Gadget-4 param: the fast tolerances by default", "ErrTolForceAcc 0.01\n" in par and "MaxSizeTimestep 0.04\n" in par,
      par)
check("dmo.json: PS-DTFE flags with --ps-lattice-ids and --mpc-unit 1",
      "--ps-lattice-ids" in js.get("ps_dtfe", "") and "--mpc-unit 1" in js.get("ps_dtfe", ""), str(js)[:300])
sh300 = (TMP / "t300/run_dmo.sh").read_text() if (TMP / "t300/run_dmo.sh").exists() else ""
check("run_dmo.sh written; on macOS it keeps Gadget-4's memory pool in RAM (OMPI_MCA_shmem=posix), elsewhere not",
      "mpirun -np" in sh300 and (("OMPI_MCA_shmem" in sh300) == (sys.platform == "darwin")), sh300)
for sim, n, seed in (("TNG100", "456", "5463"), ("TNG50", "540", "8458657")):
    rc, log = dmo(TMP / sim, "--sim", sim, "--write-only")
    mc = conf(TMP / sim / "ics/monofonic.conf")
    check(f"{sim} preset: {n}^3, seed {seed}", rc == 0 and mc.get("GridRes") == n and mc.get("seed") == seed, str(mc))
rc, log = dmo(TMP / "gpc", "--sim", "Gpc", "--particles", "910", "--redshifts", "1,0", "--memory-gb", "64", "--threads", "8",
               "--write-only")
mc = conf(TMP / "gpc/ics/monofonic.conf")
js = json.loads((TMP / "gpc/dmo.json").read_text()) if rc == 0 else {}
check("Gpc: a box of 680 Mpc/h with a seed of its own, by --code pm; 910^3 in 64 GB: a 2x mesh, 42.1 GB for its "
      "initial conditions and 9.4 GB a snapshot", rc == 0 and mc.get("GridRes") == "910" and mc.get("seed") == "680910"
      and float(mc.get("BoxLength", 0)) == 680 and js.get("code") == "pm" and js.get("pm_mesh") == 1820
      and "memory: 42.1 GB of the 64 GB" in log and "9.42 GB a snapshot" in log and "WARNING: more than" not in log, log[-600:])
# (its initial conditions take more than its run on a 2x mesh, and less than one on a 3x mesh)
plan = ("--sim", "Gpc", "--particles", "910", "--threads", "8", "--plan")
rc, log = dmo(TMP / "gpc4", *plan, "--memory-gb", "45")
check("the memory of the initial conditions counts, and is warned of", rc == 0 and "memory: 42.1 GB of the 45 GB" in log
      and "WARNING: more than the memory: lower --particles" in log and "--pm-factor" not in log.split("WARNING")[1], log[-600:])
rc, log = dmo(TMP / "gpc4", *plan, "--memory-gb", "51", "--pm-factor", "3")
rc2, log2 = dmo(TMP / "gpc4", *plan, "--memory-gb", "51", "--pm-factor", "3", "--ics-only")
rc3, log3 = dmo(TMP / "gpc4", "--sim", "Gpc", "--particles", "9000", "--plan")
check("a disk without room for it is said", rc3 == 0 and " GB free on that disk: fewer --redshifts or another folder" in log3, log3[-600:])
check("--ics-only: the memory is that of the initial conditions, not of a run that does not come", rc == rc2 == 0
      and "lower --particles or --pm-factor" in log and "memory: 42.1 GB of the 51 GB; disk: 30.5 GB in all\n" in log2 and "WARNING: more than" not in log2,
      log[-600:] + log2[-600:])
said = [dmo(TMP / "mesh", "--sim", "TNG300", "--code", code, "--plan", *more, env={"LAMINA_RAM_GB": ram, "LAMINA_FREE_GB": free, "LAMINA_FREE_DISK_GB": "2000", "LAMINA_GPU": "0"})[1]
        for code, ram, free, *more in (("pm", "64", "60", "--w0", "-0.9"), ("tree", "64", "60"), ("pm", "18", "10"), ("pm", "18", "17", "--ics-only"))]
check("--plan: memory, disk, the force mesh, the dark energy; a mesh of one cell a particle spacing and too little free memory are warned of",
      re.search(r"  memory: .*; disk: .*\n  force mesh: 1872\^3 \(3 cells per particle spacing\)\n  dark energy: ", said[0]) and "  force mesh: 1248^3 (2 cells" in said[1]
      and said[2].endswith("  force mesh: 624^3 (1 cell per particle spacing)\n  WARNING: only 10 GB of memory is free now: quit other programs first\n"
                           "  WARNING: coarse forces: lower --particles\n")
      and "WARNING" not in said[0] + said[1] + said[3] and "force mesh" not in said[3], "".join(said))
rc, log = dmo(TMP / "gpc2", "--sim", "Gpc", "--seed", "7", "--code", "gadget4", "--write-only")
mc = conf(TMP / "gpc2/ics/monofonic.conf")
check("Gpc: 624^3 unless given, --seed another realisation, --code another code", rc == 0 and mc.get("GridRes") == "624"
      and mc.get("seed") == "7" and (TMP / "gpc2/gadget4/param.txt").exists(), log[-300:])
rc, log = dmo(TMP / "gpc3", "--sim", "TNG300", "--seed", "7", "--write-only")
check("refused: --seed with a TNG box", rc != 0 and "--sim custom" in log, log[-300:])
rc, log = dmo(TMP / "cust", "--sim", "custom", "--box", "50", "--seed", "12345", "--particles", "64", "--write-only")
mc = conf(TMP / "cust/ics/monofonic.conf")
check("--sim custom: box, seed, particles", rc == 0 and mc.get("GridRes") == "64" and mc.get("seed") == "12345"
      and float(mc.get("BoxLength", 0)) == 50, log[-300:])

# ---- refusals ----
for label, args in (("odd particle count", ("--particles", "625")), ("unknown --sim", ("--sim", "TNG999")),
                    ("custom without --box/--seed", ("--sim", "custom"))):
    rc, log = dmo(TMP / "bad", *args, "--write-only")
    check(f"refused: {label}", rc != 0, log[-200:])

# ---- speed options: mesh, time split, force cut, tolerances, start, SWIFT ----
small = ("--sim", "custom", "--box", "21", "--seed", "1", "--particles", "64", "--write-only")
gadget = (*small, "--code", "gadget4")
rc, log = dmo(TMP / "g_on", *gadget, "--pm-factor", "2", "--timesplit", "on", "--rcut", "4.5", "--accuracy", "fast")
cfg = (TMP / "g_on/gadget4/Config.sh").read_text()
par = {l.split()[0]: l.split()[1] for l in (TMP / "g_on/gadget4/param.txt").read_text().splitlines()
                  if len(l.split()) >= 2 and not l.startswith("%")}
check("--pm-factor 2 --timesplit on --rcut 4.5: PMGRID=128, split, RCUT=4.5",
      rc == 0 and "PMGRID=128" in cfg and "TREEPM_NOTIMESPLIT" not in cfg and "RCUT=4.5" in cfg, log[-300:] + cfg)
check("--timesplit on: no ActivePartFracForPMinsteadOfEwald (Gadget-4 refuses it with the split)",
      "ActivePartFracForPMinsteadOfEwald" not in par, str(par))
check("--accuracy fast: ErrTolForceAcc 0.01, ErrTolIntAccuracy 0.035, MaxSizeTimestep 0.04",
      float(par.get("ErrTolForceAcc", 0)) == 0.01 and float(par.get("ErrTolIntAccuracy", 0)) == 0.035
      and float(par.get("MaxSizeTimestep", 0)) == 0.04, str(par))
rc, log = dmo(TMP / "g_off", *gadget, "--timesplit", "off", "--accuracy", "high", "--rcut", "0", "--pm-factor", "1")
cfg = (TMP / "g_off/gadget4/Config.sh").read_text()
par = (TMP / "g_off/gadget4/param.txt").read_text()
check("--timesplit off --rcut 0 --pm-factor 1: TREEPM_NOTIMESPLIT + ActivePartFracForPMinsteadOfEwald; no RCUT line; "
      "PMGRID = particles",
      rc == 0 and "TREEPM_NOTIMESPLIT" in cfg and "ActivePartFracForPMinsteadOfEwald" in par and "RCUT" not in cfg
      and "PMGRID=64" in cfg, cfg)
check("--accuracy high: ErrTolForceAcc 0.001", "ErrTolForceAcc 0.001\n" in par, par[:400])
mc = conf(TMP / "g_off/ics/monofonic.conf")
rc, log = dmo(TMP / "loose", *gadget, "--accuracy", "loose")
par = (TMP / "loose/gadget4/param.txt").read_text() if rc == 0 else log
check("--accuracy loose: ErrTolForceAcc 0.02, ErrTolIntAccuracy 0.07, MaxSizeTimestep 0.08, softening 1/20 spacing",
      "ErrTolForceAcc 0.02\n" in par and "ErrTolIntAccuracy 0.07\n" in par and "MaxSizeTimestep 0.08\n" in par
      and json.loads((TMP / "loose/dmo.json").read_text()).get("softening") == 0.05, par[:400])
rc, log = dmo(TMP / "loose2", *gadget, "--accuracy", "loose", "--softening", "0.025")
check("--accuracy loose keeps a --softening given", rc == 0
      and json.loads((TMP / "loose2/dmo.json").read_text()).get("softening") == 0.025, log[-300:])
rc, log = dmo(TMP / "loose3", *small, "--accuracy", "loose", "--code", "swift")
check("--accuracy loose is refused with SWIFT", rc != 0 and "Gadget-4" in log, log[-200:])
check("monofonIC: ztarget = 0 (CLASS + Gadget HDF5 output stops without it); LPT 2 from z = 127",
      mc.get("ztarget") == "0" and mc.get("LPTorder") == "2", str(mc))
rc, log = dmo(TMP / "with space" / "run", *gadget)
pv = g4_values((TMP / "with space/run/gadget4/param.txt").read_text()) if rc == 0 else {}
sh = (TMP / "with space/run/run_dmo.sh").read_text() if rc == 0 else ""
check("a run folder with a space: every Gadget-4 value is one word; run_dmo.sh changes into the quoted folder",
      rc == 0 and pv and all(n == 2 for _, n in pv.values()) and f"cd '{TMP / 'with space/run'}'" in sh,
      log[-300:] + str(pv)[:300] + sh[:300])
rc, log = dmo(TMP / "lowfree", *gadget, env={"LAMINA_FREE_GB": "0.1"})
rc2, log2 = dmo(TMP / "highfree", *gadget, env={"LAMINA_FREE_GB": "100"})
check("a warning when open programs leave less memory free than the run needs, none when enough is free",
      rc == 0 and "only 0.1 GB of memory is free now" in log and rc2 == 0 and "is free now" not in log2, log[-300:] + log2[-200:])
rc, log = dmo(TMP / "z49", *small, "--zstart", "49")
mc = conf(TMP / "z49/ics/monofonic.conf")
check("--zstart 49: LPT 3 by default", rc == 0 and float(mc.get("zstart", 0)) == 49 and mc.get("LPTorder") == "3",
      str(mc))
rc, log = dmo(TMP / "sw", *small, "--code", "swift", "--pm-factor", "1.5", "--accuracy", "fast", "--redshifts", "1,0")
y = (TMP / "sw/swift/params.yml").read_text() if (TMP / "sw/swift/params.yml").exists() else ""
check("--code swift: params.yml with the mesh (1.5 x 64 = 96), epsilon_fmm 0.003, eta 0.035, a_begin 1/128",
      rc == 0 and "mesh_side_length: 96" in y and "epsilon_fmm: 0.003" in y and "eta: 0.035" in y
      and "a_begin: 0.0078125" in y, log[-300:] + y)
check("--code swift: snapshots in Mpc/h to <folder>/output (paths relative to <folder>/swift), ICs cleaned of h "
      "and a^1/2",
      "subdir: ../output\n" in y and "output_list: outputs.txt\n" in y and "file_name: ../ics/ics.hdf5\n" in y and "cleanup_h_factors: 1" in y and "cleanup_velocity_factors: 1" in y
      and "UnitLength_in_cgs: 4.555" in y, y)
zl = [l for l in (TMP / "sw/swift/outputs.txt").read_text().splitlines() if l and not l.startswith("#")]
check("--code swift: outputs.txt lists z = 1, 0", [float(z) for z in zl] == [1.0, 0.0], str(zl))
sh = (TMP / "sw/run_dmo.sh").read_text()
js = json.loads((TMP / "sw/dmo.json").read_text())
check("--code swift: run_dmo.sh adds the SWIFT fields, then runs swift; dmo.json says swift, mesh 96",
      "dmo --swift-ics ics/ics.hdf5" in sh and "--cosmology --self-gravity" in sh and js.get("code") == "swift"
      and js.get("pm_mesh") == 96, sh + str(js))

ics = TMP / "mock_ics.hdf5"
with h5py.File(ics, "w") as f:
    h = f.create_group("Header")
    h.attrs["MassTable"] = np.array([0, 0.25, 0, 0, 0, 0], dtype=np.float64)
    h.attrs["NumPart_Total"] = np.array([0, 1000, 0, 0, 0, 0], dtype=np.uint32)
    f.create_dataset("PartType1/Coordinates", data=np.zeros((1000, 3), np.float32))
for attempt in (1, 2):
    p = subprocess.run([str(LAMINA), "dmo", "--swift-ics", str(ics)], capture_output=True, text=True)
    with h5py.File(ics, "r") as f:
        ok = ("Masses" in f["PartType1"] and f["PartType1/Masses"].shape == (1000,)
              and np.all(f["PartType1/Masses"][:] == np.float32(0.25))
              and list(f["Header"].attrs.get("NumPart_Total_HighWord", [])) == [0] * 6)
    check(f"--swift-ics adds PartType1/Masses (= MassTable[1]) and NumPart_Total_HighWord (run {attempt})",
          p.returncode == 0 and ok, p.stdout + p.stderr)

for label, args in (("--code other", ("--code", "arepo")), ("--pm-factor 8", ("--pm-factor", "8")),
                    ("--pm-factor 2x", ("--pm-factor", "2x")),
                    ("--rcut 2", ("--code", "gadget4", "--rcut", "2")), ("--accuracy ultra", ("--code", "gadget4", "--accuracy", "ultra")),
                    ("--timesplit maybe", ("--code", "gadget4", "--timesplit", "maybe")),
                    ("--gadget4 without --code gadget4", ("--gadget4", "Gadget4")), ("--swift with Gadget-4", ("--code", "gadget4", "--swift", "swift")),
                    ("--timesplit with SWIFT", ("--code", "swift", "--timesplit", "on")),
                    ("--ranks with SWIFT", ("--code", "swift", "--ranks", "4"))):
    rc, log = dmo(TMP / "bad2", *small, *args)
    check(f"refused: {label}", rc != 0, log[-200:])

# an option of another code: which code it belongs to and, without --code, which one was taken
for folder, args, codes, taken in ((TMP / "bad2", ("--ranks", "2"), "gadget4", "pm"), (TMP / "bad2", ("--timesplit", "off"), "gadget4", "pm"),
                                   (TMP / "bad2", ("--nodes", "2"), "gadget4", "pm"), (TMP / "bad2", ("--rcut", "6"), "gadget4 or swift", "pm"),
                                   (TMP / "bad2", ("--accuracy", "high"), "tree, gadget4 or swift", "pm"),
                                   (TMP / "bad2", ("--softening", "0.02"), "tree, gadget4 or swift", "pm"),
                                   (TMP / "g_on", ("--pm-steps", "20"), "pm", "gadget4"), (TMP / "g_on", ("--full-snapshots",), "pm", "gadget4")):
    said = f"lamina dmo: {args[0]} goes with --code {codes}"
    rc, log = dmo(folder, *small, *args)
    rc2, log2 = dmo(folder, *small, "--code", taken, *args)
    check(f"{args[0]} without --code: the refusal names the code it goes with, and that {taken} was taken",
          rc == rc2 == 1 and log.strip().endswith(f"{said}; without --code this run is made with {taken}") and log2.strip().endswith(said), log[-300:] + log2[-300:])

# ---- without --code: a new run is a particle-mesh run; one that is there, or a run that stopped, keeps its own ----
def code_of(folder, *args):
    rc, log = dmo(folder, *small[:-1], "--redshifts", "0", *args)
    return re.search(r"(\w+), (?:\d+ steps|\w+ accuracy)", log)[1] if rc == 0 else f"exit {rc}: {log[-300:]}"


mine = [code_of(TMP / "which", "--plan")]
for code in ("gadget4", "swift", "tree", "pm"):
    dmo(TMP / "which", *small, "--code", code)
    mine += [code_of(TMP / "which", "--plan"), code_of(TMP / "which", "--write-only")]
(TMP / "which/dmo.json").write_text(json.dumps({"code": "gadget4", "continued_with": "pm"}))
mine.append(code_of(TMP / "which", "--plan"))
check("without --code: pm for a new run, else what the folder's dmo.json names", mine == [
    "pm", "gadget4", "gadget4", "swift", "swift", "tree", "tree", "pm", "pm", "pm"], str(mine))
stopped = {"pm": "pm/restart.hdf5", "tree": "tree/restart.hdf5", "gadget4": "output/restartfiles/restart.0"}
mine = []
for made, left in (("tree", "pm"), ("gadget4", "pm"), ("gadget4", "tree"), ("pm", "tree"), ("", "pm"), ("", "tree"), ("", "gadget4")):
    shutil.rmtree(TMP / "left", ignore_errors=True)
    (TMP / "left" / stopped[left]).parent.mkdir(parents=True)
    (TMP / "left" / stopped[left]).touch()
    (TMP / "left/dmo.json").write_text(json.dumps({"code": made} if made else {}))
    mine.append(code_of(TMP / "left", "--write-only"))
check("... also where another code's stopped run left its restart file; that file decides where dmo.json names no code",
      mine == ["tree", "gadget4", "gadget4", "pm", "pm", "tree", "gadget4"], str(mine))
rc, log = dmo(TMP / "g_on", *small[:-1], "--redshifts", "0", "--continue")
check("--continue without --code in a Gadget-4 DMO run that has no restart files: refused, no particle-mesh run in its place",
      rc == 1 and "no restart files" in log and not (TMP / "g_on/pm").exists(), log[-300:])

# ---- a SWIFT snapshot through the app's header lookups ----
sw = TMP / "swift_snap.hdf5"
with h5py.File(sw, "w") as f:
    h = f.create_group("Header")
    h.attrs["BoxSize"] = np.array([21.0, 21.0, 21.0])        # SWIFT: a 3-vector; Time is cosmic time
    h.attrs["Time"] = np.array([0.0141])
    h.attrs["Scale-factor"] = np.array([1.0])
    h.attrs["Redshift"] = np.array([0.0])
    c = f.create_group("Cosmology")
    c.attrs["h"], c.attrs["Omega_m"], c.attrs["Omega_lambda"] = np.array([0.6774]), np.array([0.3089]), np.array([0.6911])
    g = f.create_group("PartType1")
    g.create_dataset("Coordinates", data=np.zeros((10, 3)))
    g.create_dataset("ParticleIDs", data=np.arange(10))
swr = TMP / "swift_round.hdf5"                               # sides that differ by a rounding: a cube all the same
shutil.copy(sw, swr)
with h5py.File(swr, "r+") as f:
    f["Header"].attrs["BoxSize"] = np.array([21.0, 21.0, np.nextafter(21.0, 22.0)])
spec = [{"input_file": str(s), "input_type": 105, "dim": 3, "box": [], "estimator": "ps", "mpc_unit": 1,
         "output_dir": str(TMP / "swift_out")} for s in (sw, swr)]
p = subprocess.run([str(LAMINA), "job", "custom", "--python", sys.executable, "--now", "2026-01-02 03:04"],
                   input=json.dumps(spec), capture_output=True, text=True)
for i, what in enumerate(("", ", with sides that differ by a rounding too")):
    side = json.loads(p.stdout)[i].get("sidecar", {}) if p.returncode == 0 else {}
    check(f"a SWIFT snapshot's 3-vector BoxSize reaches the Custom job's settings sidecar (the box Explore reads){what}",
          side.get("box_mpc") == [0.0, 21.0] * 3 and side.get("redshift") == 0.0, p.stderr[-300:] + str(side)[:300])

# ---- --code pm: settings, refusals, and a plane wave that must follow the Zel'dovich solution ----
rc, log = dmo(TMP / "pm", *small, "--code", "pm", "--redshifts", "1,0")
js = json.loads((TMP / "pm/dmo.json").read_text()) if rc == 0 else {}
sh = (TMP / "pm/run_dmo.sh").read_text() if rc == 0 else ""
check("--code pm: a whole-number mesh (3 x 64 here), 80 steps, run_dmo.sh runs lamina dmo again on the folder",
      rc == 0 and js.get("code") == "pm" and js.get("pm_mesh") == 192 and js.get("pm_steps") == 80
      and " dmo . " in sh and "--reuse-ics" in sh and "--write-only" not in sh, log[-300:] + sh[-300:])
for args, why in ((("--pm-factor", "1.5"), "a mesh of 1.5 x"), (("--timesplit", "on"), "--timesplit"),
                  (("--accuracy", "fast"), "--accuracy"), (("--softening", "0.02"), "--softening"), (("--pm-steps", "1"), "1 step")):
    rc, log = dmo(TMP / "pm_bad", *small, "--code", "pm", *args)
    check(f"--code pm refuses {why}", rc != 0, log[-200:])
rc, log = dmo(TMP / "pm_bad2", *gadget, "--pm-steps", "20")
check("--pm-steps without --code pm is refused", rc != 0, log[-200:])


def growth(a, om=0.3089, ol=0.6911):
    """D(a) (D ~ a early) and g_p = a^3 E dD/da of flat LCDM, as dmo_pm.cc (the integral in u = a^2.5)"""
    def e(x):
        return np.sqrt(om / x**3 + ol)
    u = np.linspace(0., a**2.5, 200001)
    xx = np.maximum(u, 1e-30)**0.4
    f = np.where(u > 0, 0.4 * np.maximum(u, 1e-30)**-0.6 / (xx * e(xx))**3, 0.4 * om**-1.5)
    integral = (getattr(np, "trapezoid", None) or np.trapz)(f, u)
    d = 2.5 * om * e(a) * integral
    dd = 2.5 * om * (-1.5 * om / a**4 / e(a) * integral + e(a) / (a * e(a))**3)
    return d, a**3 * e(a) * dd


# a plane wave along x on a 32^3 lattice from z = 49: before shell crossing the Zel'dovich motion is exact, and the
# particle-mesh run with FastPM's factors must follow it, x = q + D(a)/D(a0) s0 and v = g_p(a) s0 / D(a0). With the
# mesh fixed on the lattice sites (--pm-offset 0) the cloud-in-cell weights of a site that moved less than a cell
# slow the wave's growth after a = 0.1 (3% in x, 6% in v here), so the default moves the mesh each step.
n, L, a0, amp = 32, 100.0, 0.02, 0.01   # 0.4 Mpc/h at z = 0: an eighth of the spacing
q = np.stack(np.meshgrid(*[np.arange(n) * L / n] * 3, indexing="ij"), -1).reshape(-1, 3)
s0 = np.zeros_like(q)
s0[:, 0] = amp * np.sin(2 * np.pi * q[:, 0] / L)
d0, g0 = growth(a0)
for tag, extra in (("pmw", ()), ("pmw0", ("--pm-offset", "0"))):
    (TMP / tag / "ics").mkdir(parents=True, exist_ok=True)
    with h5py.File(TMP / tag / "ics/ics.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = L
        h.attrs["Time"] = a0
        h.attrs["Redshift"] = 1 / a0 - 1
        h.attrs["NumPart_ThisFile"] = np.array([0, n**3, 0, 0, 0, 0], np.uint64)
        h.attrs["NumPart_Total"] = np.array([0, n**3, 0, 0, 0, 0], np.uint64)
        h.attrs["MassTable"] = np.array([0, 1.0, 0, 0, 0, 0])
        h.attrs["NumFilesPerSnapshot"] = 1
        g = f.create_group("PartType1")
        g["Coordinates"] = np.mod(q + s0, L).astype(np.float32)
        g["Velocities"] = (100 * a0**-1.5 * g0 / d0 * s0).astype(np.float32)   # w = v / sqrt(a) = 100 p / a^1.5
        g["ParticleIDs"] = np.arange(n**3, dtype=np.uint32)
    rc, log = dmo(TMP / tag, "--sim", "custom", "--box", str(L), "--seed", "1", "--particles", str(n), "--zstart", "49",
                   "--redshifts", "0", "--code", "pm", "--reuse-ics", *extra)
    snap = TMP / tag / "output/snapshot_000.hdf5"
    if rc != 0 or not snap.exists():
        check(f"--code pm: the plane-wave run ({tag})", False, log[-600:])
        continue
    with h5py.File(snap, "r") as f:
        xf = f["PartType1/Coordinates"][...]
        x = xf.astype(float)
        w = f["PartType1/Velocities"][...].astype(float)
        ids = f["PartType1/ParticleIDs"][...]
        a1 = float(np.atleast_1d(f["Header"].attrs["Time"])[0])
    o = np.argsort(ids)
    d1, g1 = growth(a1)
    sx = x[o, 0] - q[:, 0]
    sx -= L * np.round(sx / L)
    want = d1 / d0 * s0[:, 0]
    vx = w[o, 0] * a1**1.5 / 100
    vwant = g1 / d0 * s0[:, 0]
    first = lambda y: np.abs(np.fft.rfft(y.reshape(n, n, n)[:, 0, 0])[1])
    gx, gv = first(sx) / first(want), first(vx) / first(vwant)
    check(f"--code pm ({tag}): every float32 coordinate inside [0, box) (min {xf.min():.6g}, max {xf.max():.9g})",
          xf.min() >= 0 and xf.max() < np.float32(L))
    if not extra:
        err_x = np.abs(sx - want).max() / np.abs(want).max()
        check(f"--code pm: a plane wave grows as the Zel'dovich solution to z = 0 (growth x {gx:.4f}, v {gv:.4f}; x "
              f"off by {err_x:.2%} of the amplitude at worst; D grew {d1 / d0:.1f}x)",
              a1 == 1.0 and abs(gx - 1) < 0.005 and abs(gv - 1) < 0.005 and err_x < 0.02, log[-400:])
    else:
        check(f"--code pm --pm-offset 0: the plane wave grows too slowly, as found (x {gx:.4f}, v {gv:.4f})",
              a1 == 1.0 and 0.94 < gx < 0.99 and 0.90 < gv < 0.98, log[-400:])

# the compact snapshots (the default) against --full-snapshots: the same particles, rounded and compressed
# (--reuse-ics leaves a file of one's own as it is)
ics_own = (TMP / "pmw/ics/ics.hdf5").read_bytes()
(TMP / "pmfull/ics").mkdir(parents=True, exist_ok=True)
(TMP / "pmfull/ics/ics.hdf5").write_bytes(ics_own)
wave = ("--sim", "custom", "--box", str(L), "--seed", "1", "--particles", str(n), "--zstart", "49", "--redshifts", "0", "--code",
        "pm", "--threads", "1")
one = dmo(TMP / "pmw", *wave, "--reuse-ics")
full = dmo(TMP / "pmfull", *wave, "--reuse-ics", "--full-snapshots")
if one[0] == full[0] == 0:
    a_file, b_file = (TMP / t / "output/snapshot_000.hdf5" for t in ("pmw", "pmfull"))
    with h5py.File(a_file) as fa, h5py.File(b_file) as fb:
        ga, gb = fa["PartType1"], fb["PartType1"]
        qx, qv = float(ga["Coordinates"].attrs["RoundedTo"]), float(ga["Velocities"].attrs["RoundedTo"])
        dx = ga["Coordinates"][...].astype(float) - gb["Coordinates"][...]
        dx -= L * np.round(dx / L)
        dv = ga["Velocities"][...].astype(float) - gb["Velocities"][...]
        check(f"--code pm: compact snapshots hold the full ones' particles, positions within half of {qx:.2g} Mpc/h (a "
              f"thousandth of the spacing or less), velocities of {qv:g} km/s, the same IDs",
              qx <= L / n / 1000 and qv == 1 / 16 and np.abs(dx).max() <= qx / 2 + 1e-5 and np.abs(dv).max() <= qv / 2 + 1e-4
              and np.array_equal(ga["ParticleIDs"][...], gb["ParticleIDs"][...])
              and ga["Coordinates"].dtype == np.float32 and gb["Coordinates"].compression is None,
              f"{np.abs(dx).max()} {np.abs(dv).max()}")
    check(f"... in {a_file.stat().st_size / n**3:.1f} bytes a particle, against {b_file.stat().st_size / n**3:.1f}",
          a_file.stat().st_size < 0.55 * b_file.stat().st_size)
else:
    check("--code pm: the compact and the full run", False, one[1][-300:] + full[1][-300:])
wave = ("--sim", "custom", "--box", str(L), "--seed", "1", "--particles", str(n), "--zstart", "49", "--redshifts", "0", "--code", "pm", "--plan")
said = [dmo(TMP / "timed", *wave, *a)[1] for a in ((), ("--pm-steps", "40"))]
check("--plan says the time of the runs like it, and none where no such run was", "  time: about " in said[0] and "time:" not in said[1], said[0][-400:] + said[1][-400:])
check("--reuse-ics leaves the ICs as they are", (TMP / "pmw/ics/ics.hdf5").read_bytes() == ics_own)

# from the seed, with a stand-in for monofonIC: its ICs made compact in their place, and run_dmo.sh by hand
if sys.platform != "win32":
    seed = ("--sim", "custom", "--box", "70", "--seed", "3", "--particles", "24", "--redshifts", "0", "--code", "pm", "--pm-steps",
            "5", "--monofonic", "./" + stand_in(TMP / "monofonIC").name)   # (from TMP, not from the run's folder)
    one = dmo("icc", *seed, "--ics-only", cwd=TMP)
    full = dmo(TMP / "icf", *seed, "--ics-only", "--full-snapshots", cwd=TMP)
    if one[0] == full[0] == 0:
        with h5py.File(TMP / "icc/ics/ics.hdf5") as fa, h5py.File(TMP / "icf/ics/ics.hdf5") as fb:
            ga, gb = fa["PartType1"], fb["PartType1"]
            qx, qv = float(ga["Coordinates"].attrs["RoundedTo"]), float(ga["Velocities"].attrs["RoundedTo"])
            xa = ga["Coordinates"][...]
            dx = xa.astype(float) - gb["Coordinates"][...]
            dx -= 70 * np.round(dx / 70)
            dv = np.abs(ga["Velocities"][...].astype(float) - gb["Velocities"][...]).max()
            check(f"monofonIC's ICs made compact: positions to {qx:.2g} Mpc/h (float32's step at the box's far side) and inside "
                  f"the box, velocities to {qv:g} km/s, the same IDs and header", qx == 2.0 ** -17 and qv == 1 / 64
                  and np.abs(dx).max() <= qx / 2 and dv <= qv / 2 and xa.min() >= 0 and xa.max() < 70
                  and np.array_equal(ga["ParticleIDs"][...], gb["ParticleIDs"][...])
                  and all(np.array_equal(v, fb["Header"].attrs[k]) for k, v in fa["Header"].attrs.items())
                  and set(fa["Header"].attrs) == set(fb["Header"].attrs), f"{np.abs(dx).max()} {dv} {xa.max()}")
        check("... with nothing left beside them", not list((TMP / "icc/ics").glob("*.part")))
    else:
        check("the ICs from a stand-in for monofonIC", False, one[1][-300:] + full[1][-300:])
    # initial conditions made earlier: the next run of the folder starts from them, to the bit as from its own, and only for
    # the settings and in the form that made them
    earlier, made = "  initial conditions: made earlier\n", TMP / "icc/ics/ics.hdf5"

    def same_particles(a, b):
        with h5py.File(TMP / a) as fa, h5py.File(TMP / b) as fb:
            return all(np.array_equal(fa["PartType1"][k][...], fb["PartType1"][k][...]) for k in ("Coordinates", "Velocities", "ParticleIDs"))

    def but(*other):
        return (*(w for o, v in zip(seed[::2], seed[1::2]) if o not in other for w in (o, v)), *other)
    fresh, stamp = dmo("fresh", *seed, cwd=TMP), made.stat().st_mtime_ns
    rc, log = dmo("icc", *seed, "--ics-only", cwd=TMP)
    check("--ics-only once more has nothing to do", rc == 0 and earlier in log and "running" not in log and "memory:" not in log and made.stat().st_mtime_ns == stamp, log[-400:])
    plans = {" ".join(a): earlier in dmo("icc", *but(*a), "--plan", cwd=TMP)[1] for a in (
        (), ("--pm-steps", "9"), ("--redshifts", "1"), ("--w0", "-0.8"), ("--pm-factor", "1"), ("--particles", "22"), ("--seed", "4"), ("--box", "71"), ("--zstart", "100"),
        ("--lpt", "1"), ("--transfer", "eisenstein"), ("--invert",), ("--code", "tree"), ("--full-snapshots",))}
    check("  they serve other steps, outputs, dark energy or force mesh, and no other field or form", list(plans.values()) == 5 * [True] + 9 * [False], str(plans))
    rc, log = dmo("icc", *but("--monofonic", "/nowhere/monofonIC"), cwd=TMP)
    same = same_particles("icc/output/snapshot_000.hdf5", "fresh/output/snapshot_000.hdf5")
    check("  a run starts from them without monofonIC, and ends as one that made its own", rc == fresh[0] == 0 and earlier in log and same and made.stat().st_mtime_ns == stamp, log[-400:])
    # as monofonIC writes them they serve every code; --code pm makes them compact first
    plain = [a if a != "pm" else "tree" for a in seed if a not in ("--pm-steps", "5")]
    dmo("plain", *plain, "--ics-only", cwd=TMP)
    served = [earlier in dmo("plain", *a, "--plan", cwd=TMP)[1] for a in (plain, (*seed, "--full-snapshots"), seed)]
    rc, log = dmo("plain", *seed, "--ics-only", cwd=TMP)
    check("  those of another code too", served == 3 * [True] and rc == 0 and earlier in log and same_particles("plain/ics/ics.hdf5", "icc/ics/ics.hdf5"), str(served) + log[-300:])
    # not when the file is another one since, nor after a monofonIC that failed
    os.utime(made, (1, 1))
    changed = dmo("icc", *seed, "--plan", cwd=TMP)[1]
    (TMP / "fails").write_text(f"#!/bin/sh\n'{TMP / 'monofonIC'}' \"$@\"\nexit 1\n")
    (TMP / "fails").chmod(0o755)
    failed = dmo("fails here", *but("--monofonic", str(TMP / "fails")), "--ics-only", cwd=TMP)[0]
    after = dmo("fails here", *seed, "--plan", cwd=TMP)[1]
    check("  a file changed since, or left by a monofonIC that failed, is made again", earlier not in changed + after and failed != 0 and (TMP / "fails here/ics/ics.hdf5").exists(), changed + after)
    # what the run takes: neither monofonIC's memory nor the disk of initial conditions
    big = TMP / "big/ics"
    big.mkdir(parents=True)
    (big / "ics.hdf5").write_bytes(b"x")
    m = json.loads((TMP / "plain/ics/made.json").read_text())
    m["settings"].update(box_mpc_h=205, seed=2695896, particles=624)
    m["stamp"] = f"1:{int((big / 'ics.hdf5').stat().st_mtime)}"
    says = []
    for d in (TMP / "nothing", big.parent):
        (big / "made.json").write_text(json.dumps(m))
        says.append(dmo(d, "--sim", "TNG300", "--code", "pm", "--plan", env={"LAMINA_RAM_GB": "24", "LAMINA_FREE_GB": "20"})[1])
    took = [[float(re.search(k + r": ([\d.]+) GB", w)[1]) for k in ("memory", "disk")] for w in says]
    check("  --plan leaves out what making them takes", earlier in says[1] and took[1][0] < took[0][0] and took[1][1] < took[0][1], "".join(says))
    # its redshifts from another run's folder; twice, as the first time writes the script anew
    of = ("sims/X/snapdir_004", "sims/X/snapdir_099")
    for d, z in zip(of, (1.0, 0.0)):
        (TMP / d).mkdir(parents=True)
        with h5py.File(TMP / d / f"combined_{d[-3:]}.hdf5", "w") as f:
            f.create_group("Header").attrs.update({"Redshift": z, "Time": 1 / (1 + z)})
    rc, log = dmo("script", *(a for a in seed if a not in ("--redshifts", "0")), "--redshifts-of", "sims/X", "--write-only", cwd=TMP)
    again = []
    for _ in range(2):
        shutil.rmtree(TMP / "script/output", ignore_errors=True)
        again.append(subprocess.run(["bash", str(TMP / "script/run_dmo.sh")], capture_output=True, text=True, cwd="/",
                                    env={k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}))
    check("run_dmo.sh runs a particle-mesh DMO run through and ends well, twice, with relative paths given", rc == 0
          and [p.returncode for p in again] == [0, 0] and (TMP / "script/output/snapshot_001.hdf5").exists(), log[-300:] + str(again)[-600:])
    # (a group catalogue is no snapshot, but its header has the redshift; a number the folder lacks only where it is asked for)
    (TMP / "sims/X/groups_050").mkdir()
    with h5py.File(TMP / "sims/X/groups_050/fof_subhalo_tab_050.0.hdf5", "w") as f:
        f.create_group("Header").attrs.update({"Redshift": 0.5, "Time": 1 / 1.5, "BoxSize": 1.0, "HubbleParam": 0.7})
    says = [dmo("of", "--sim", "TNG300", "--code", "pm", "--redshifts-of", TMP / "sims/X", "--plan", *more)[1]
            for more in ((), ("--snaps", "4,40,50,99"), ("--snaps", "4,99"))]
    check("--redshifts-of takes the snapshots in the folder; --snaps others too, and says which are interpolated",
          ["2 outputs from z = 1 to 0" in s for s in says] == [True, False, True] and "4 outputs from z = 1 to 0" in says[1]
          and [bool(re.search("interpolated: snapshot 40$", s, re.M)) for s in says] == [False, True, False], "".join(s[-600:] for s in says))
    # from an AppImage: this lamina is gone once the app closes, so the script takes another one, or says so at once
    image = {"APPIMAGE": "/x/Lamina.AppImage", "APPDIR": str(LAMINA.resolve().parent)}
    rc, log = dmo(TMP / "image", *seed, "--write-only", env=image, cwd=TMP)
    said = {}
    for key, env in (("none", {}), ("wrong", {"LAMINA": "./no-such"}), ("own", {"LAMINA": "./" + LAMINA.name})):
        p = subprocess.run(["bash", str(TMP / "image/run_dmo.sh")], capture_output=True, text=True, cwd=LAMINA.parent,
                           env={**{k: v for k, v in os.environ.items() if not k.startswith("SLURM_") and k != "LAMINA"}, **env})
        said[key] = (p.returncode, p.stderr[-200:], (TMP / "image/ics/ics.hdf5").exists())
    check("run_dmo.sh written from an AppImage: runs with LAMINA=<program>, without it stops before anything is made", rc == 0
          and said["none"][0] != 0 and "set LAMINA" in said["none"][1] and not said["none"][2] and said["wrong"][0] != 0 and "is no program" in said["wrong"][1]
          and not said["wrong"][2] and said["own"][0] == 0 and (TMP / "image/output/snapshot_000.hdf5").exists(), str(said) + log[-300:])
    (TMP / "other image").mkdir()
    rc, log = dmo(TMP / "terminal", *seed, "--write-only", env={**image, "APPDIR": str(TMP / "other image")}, cwd=TMP)
    check("... but not when only the terminal is an AppImage", rc == 0 and str(LAMINA.resolve()) in (TMP / "terminal/run_dmo.sh").read_text(), log[-300:])

# the future: outputs below z = 0 (a > 1). The same plane wave to a = 2 and 5 in one run, and again with a stop at z = 0
# and --continue: the steps, the mesh offsets and the snapshot numbers go on as in the straight run
def snap_of(tag, i):
    with h5py.File(TMP / tag / f"output/snapshot_{i:03d}.hdf5", "r") as f:
        p = f["PartType1"]
        o = np.argsort(p["ParticleIDs"][...])
        h = f["Header"].attrs
        return (p["Coordinates"][...].astype(float)[o], p["Velocities"][...].astype(float)[o],
                float(np.atleast_1d(h["Time"])[0]), float(np.atleast_1d(h["Redshift"])[0]))


# (in full snapshots: the comparison is of the runs, not of the compact files' rounding)
pmf = ("--sim", "custom", "--box", str(L), "--seed", "1", "--particles", str(n), "--zstart", "49", "--code", "pm")
for tag in ("pmf", "pmc"):
    (TMP / tag / "ics").mkdir(parents=True, exist_ok=True)
    (TMP / tag / "ics/ics.hdf5").write_bytes((TMP / "pmw/ics/ics.hdf5").read_bytes())
rc, log = dmo(TMP / "pmf", *pmf, "--redshifts", "0,-0.5,-0.8", "--reuse-ics", "--pm-steps", "40", "--full-snapshots")
rc1, log1 = dmo(TMP / "pmc", *pmf, "--redshifts", "0", "--reuse-ics", "--pm-steps", "40", "--full-snapshots")
js0 = json.loads((TMP / "pmc/dmo.json").read_text())
rc2, log2 = dmo(TMP / "pmc", *pmf, "--redshifts=0,-0.5,-0.8", "--continue")
check("--code pm: runs past z = 0, straight and continued from the z = 0 snapshot", rc == 0 and rc1 == 0 and rc2 == 0,
      log[-300:] + log1[-300:] + log2[-300:])
if rc == rc1 == rc2 == 0:
    for i, a_want in ((1, 2.0), (2, 5.0)):
        x, w, a1, z1 = snap_of("pmf", i)
        d1, g1 = growth(a1)
        sx = x[:, 0] - q[:, 0]
        sx -= L * np.round(sx / L)
        gx = first(sx) / first(d1 / d0 * s0[:, 0])
        gv = first(w[:, 0] * a1**1.5 / 100) / first(g1 / d0 * s0[:, 0])
        check(f"--code pm: the plane wave at a = {a1:g} (z = {z1:g}) grows as the Zel'dovich solution (x {gx:.4f}, v {gv:.4f})",
              abs(a1 - a_want) < 1e-9 and abs(z1 - (1 / a_want - 1)) < 1e-9 and abs(gx - 1) < 0.005 and abs(gv - 1) < 0.005)
        xc, wc, ac, _ = snap_of("pmc", i)
        dx = xc - x
        dx -= L * np.round(dx / L)
        check(f"--continue: snapshot_{i:03d} as the straight run's (x off by {np.abs(dx).max():.2g} Mpc/h, v by "
              f"{np.abs(wc - w).max() / np.abs(w).max():.1e})",
              ac == a1 and np.abs(dx).max() < 5e-5 and np.abs(wc - w).max() < 1e-3 * np.abs(w).max())
    js1 = json.loads((TMP / "pmc/dmo.json").read_text())
    with h5py.File(TMP / "pmc/output/snapshot_001.hdf5") as f:
        check("--continue: full snapshots after full ones (from dmo.json)", f["PartType1/Coordinates"].compression is None
              and js1.get("compact_snapshots") is False, str(js1))
    check("--continue: the run's own steps (40, from dmo.json), its snapshot_000 kept, dmo.json lists every output",
          "of 40" not in log2 and js1["pm_steps"] == 40 and np.allclose(js1["redshifts"], [0, -0.5, -0.8])
          and {k: v for k, v in js1.items() if k != "redshifts"} == {k: v for k, v in js0.items() if k != "redshifts"}
          and len(list((TMP / "pmc/output").glob("snapshot_*.hdf5"))) == 3, str(js1))
rc, log = dmo(TMP / "pmc", *pmf, "--redshifts=0,-0.5", "--continue")
check("--continue with no output after the last snapshot is refused", rc != 0 and "no output redshift after" in log, log[-300:])
# a run made before 2027: twin.json and 'lamina twin'
shutil.copytree(TMP / "pmc", TMP / "old")
(TMP / "old/dmo.json").rename(TMP / "old/twin.json")
rc, log = dmo(TMP / "old", *pmf, "--redshifts=0", "--write-only")
check("a finished run with a twin.json is refused as one with a dmo.json", rc != 0 and "holds a DMO run's snapshots already" in log, log[-300:])
p = subprocess.run([str(LAMINA), "twin", str(TMP / "old"), *pmf, "--redshifts=-0.85", "--continue"], capture_output=True, text=True)
js = json.loads((TMP / "old/twin.json").read_text())
check("'lamina twin --continue' goes on with it, by the steps in its twin.json, which lists the new output too",
      p.returncode == 0 and js["pm_steps"] == 40 and np.allclose(js["redshifts"], [0, -0.5, -0.8, -0.85]) and not (TMP / "old/dmo.json").exists()
      and len(list((TMP / "old/output").glob("snapshot_*.hdf5"))) == 4, (p.stdout + p.stderr)[-300:] + str(js))
shutil.copytree(TMP / "pmc", TMP / "again")
# a finished run: its snapshots are not written over, its own initial conditions can be made again (--ics-only), and
# only the same ones
rc, log = dmo(TMP / "again", *pmf, "--redshifts=0")
check("a new run in the folder of a finished one is refused", rc != 0 and "holds a DMO run's snapshots already" in log and "--reuse-ics" in log, log[-300:])
before = {f: (TMP / "again" / f).read_bytes() for f in ("dmo.json", "output/snapshot_000.hdf5")}
if sys.platform != "win32":
    mono = ("--monofonic", str(stand_in(TMP / "monofonIC")))
    (TMP / "again/ics/ics.hdf5").unlink()
    rc, log = dmo(TMP / "again", *pmf, "--redshifts=0", "--ics-only", *mono)
    check("--ics-only on a finished run: its initial conditions made again, settings and snapshots left as they are",
          rc == 0 and (TMP / "again/ics/ics.hdf5").exists() and all((TMP / "again" / f).read_bytes() == b for f, b in before.items()), log[-300:])
    rc, log = dmo(TMP / "again", *(a if a != "1" else "2" for a in pmf), "--ics-only", *mono)
    check("--ics-only on a finished run with another seed is refused", rc != 0 and "holds another DMO run" in log
          and (TMP / "again/dmo.json").read_bytes() == before["dmo.json"], log[-300:])
    rc, log = dmo(TMP / "again", *pmf, "--redshifts=0", "--ics-only", "--reuse-ics", *mono)
    check("... and with --reuse-ics (for a --check): the settings stay too", rc == 0 and (TMP / "again/dmo.json").read_bytes() == before["dmo.json"], log[-300:])
    # a run made before 2027 has a run_twin.sh: that is its script, also of a run made once more
    shutil.copytree(TMP / "again", TMP / "older")
    (TMP / "older/dmo.json").rename(TMP / "older/twin.json")
    (TMP / "older/run_dmo.sh").rename(TMP / "older/run_twin.sh")
    rc, log = dmo(TMP / "older", *pmf, "--redshifts=0", "--ics-only", *mono)
    check("--ics-only on a run made before 2027: its settings stay", rc == 0 and (TMP / "older/twin.json").read_bytes() == before["dmo.json"], log[-300:])
    rc, log = dmo(TMP / "older", *pmf, "--redshifts=0", "--reuse-ics", "--pm-steps", "10")
    check("--reuse-ics on it: its own files say what it is now", rc == 0 and json.loads((TMP / "older/twin.json").read_text())["pm_steps"] == 10
          and "'--pm-steps' '10'" in (TMP / "older/run_twin.sh").read_text() and not any((TMP / "older" / f).exists() for f in ("dmo.json", "run_dmo.sh")), log[-300:])
    # a run that stopped before its first snapshot has settings of its own too; and the file of --check is where the user is
    shutil.copytree(TMP / "again", TMP / "begun", ignore=shutil.ignore_patterns("snapshot_*"))
    (TMP / "begun/pm/restart.hdf5").write_bytes(b"")
    rc, log = dmo(TMP / "begun", *pmf, "--ics-only", "--reuse-ics", "--check", os.path.relpath(TMP / "again/ics/ics.hdf5"), "--check-grid", "16")
    check("--ics-only on a run that stopped, with a relative --check: its settings stay", rc == 0 and (TMP / "begun/dmo.json").read_bytes() == before["dmo.json"], log[-300:])
# --reuse-ics over a finished run: the same run only, and its snapshots are out of the way of a run that is cut off
had = {f.name: f.read_bytes() for f in (TMP / "again/output").glob("snapshot_*.hdf5")}
rc, log = dmo(TMP / "again", *(a if a != "1" else "1000001" for a in pmf), "--redshifts=0", "--reuse-ics")
check("--reuse-ics with another seed over a finished run is refused", rc != 0 and "holds another DMO run" in log, log[-300:])
rc, log = dmo(TMP / "again", *pmf, "--redshifts=0", "--reuse-ics", "--pm-steps", "10", "--restart-minutes", "0.000001", env={"LAMINA_JOB_SECONDS_LEFT": "300"})
check("--reuse-ics over a finished run that is cut off: the earlier snapshots are kept under another name", rc == 75 and len(had) == 3
      and {f.name: f.read_bytes() for f in (TMP / "again/output").iterdir()} == {k + ".earlier": v for k, v in had.items()}, log[-300:])
rc, log = dmo(TMP / "again", *pmf, "--continue")
check("... and go once the new run is done", rc == 0 and [f.name for f in (TMP / "again/output").iterdir()] == ["snapshot_000.hdf5"], log[-300:])
# a redshift of more than six digits: --continue knows the snapshot it has, also from a dmo.json that rounds it
long_z = "10.9756433,0"
rc, log = dmo(TMP / "again", *pmf, "--redshifts", long_z, "--reuse-ics", "--pm-steps", "10")
check("dmo.json keeps the redshifts as they were given", rc == 0 and json.loads((TMP / "again/dmo.json").read_text())["redshifts"] == [10.9756433, 0], log[-300:])
for given in (long_z, "10.9756,0"):
    for f in (TMP / "again/output").glob("snapshot_00[1-9].hdf5"):
        f.unlink()
    rc, log = dmo(TMP / "again", *pmf, f"--redshifts={given}", "--continue")
    check(f"--continue after a snapshot at z = 10.9756433, asked for {given}: only the one after it",
          rc == 0 and len(list((TMP / "again/output").glob("snapshot_*.hdf5"))) == 2 and len(json.loads((TMP / "again/dmo.json").read_text())["redshifts"]) == 2, log[-300:])
# one program at a time in a folder: a second one is refused while the first goes on
going = subprocess.Popen([str(LAMINA), "dmo", str(TMP / "again"), *pmf, "--reuse-ics", "--pm-steps", "4000", "--restart-minutes", "0.001"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(600):
    if (TMP / "again/pm/restart.hdf5").exists() or going.poll() is not None:
        break
    time.sleep(0.05)
for args in (("--continue",), ("--reuse-ics",), ("--write-only",), ("--plan",)):
    rc, log = dmo(TMP / "again", *pmf, *args)
    check(f"{args[0]} in the folder of a run that is going: refused", rc != 0 and "is running in" in log and (sys.platform == "win32" or f"lamina dmo, process {going.pid}" in log), log[-300:])
going.kill()
going.wait()
rc, log = dmo(TMP / "again", *pmf, "--reuse-ics")
check("a run that was killed leaves its folder free (and its restart file)", rc != 0 and "--continue goes on" in log, log[-300:])
# dark energy of more digits than a dmo.json has: the stopped run goes on with its own
(TMP / "digits/ics").mkdir(parents=True)
shutil.copy(TMP / "again/ics/ics.hdf5", TMP / "digits/ics/ics.hdf5")
rc, log = dmo(TMP / "digits", *pmf, "--w0=-0.83333333333", "--reuse-ics", "--pm-steps", "8", "--restart-minutes", "0.000001", env={"LAMINA_JOB_SECONDS_LEFT": "300"})
rc2, log2 = dmo(TMP / "digits", *pmf, "--w0=-0.833333", "--continue")
check("--continue with w0 = -0.833333 of a run with -0.83333333333", rc == 75 and rc2 == 0 and (TMP / "digits/output/snapshot_000.hdf5").exists(), log[-300:] + log2[-300:])
# run_dmo.sh starts Gadget-4 itself: its folder is held as long as that goes
if sys.platform != "win32":
    for name, does in (("mpirun", 'shift 2; exec "$@"'), ("Gadget4", 'echo "$@" >> started; exec sleep 60')):
        (TMP / "stand-in").mkdir(exist_ok=True)
        (TMP / "stand-in" / name).write_text(f"#!/bin/sh\n{does}\n")
        (TMP / "stand-in" / name).chmod(0o755)
    held = [*small[:-1], "--code", "gadget4", "--ranks", "2", "--monofonic", str(TMP / "monofonIC"), "--gadget4", str(TMP / "stand-in/Gadget4")]
    path = {"PATH": f"{TMP / 'stand-in'}:{os.environ['PATH']}"}
    rc, log = dmo(TMP / "held", *held, "--write-only", env=path)
    going = subprocess.Popen(["bash", str(TMP / "held/run_dmo.sh")], env={**os.environ, **path}, start_new_session=True)
    for _ in range(600):
        if (TMP / "held/started").exists() or going.poll() is not None:
            break
        time.sleep(0.05)
    rc2, log2 = dmo(TMP / "held", *held, "--reuse-ics", env=path)
    again = subprocess.run(["bash", str(TMP / "held/run_dmo.sh")], env={**os.environ, **path}, capture_output=True, text=True, timeout=60)
    check("run_dmo.sh of a Gadget-4 DMO run: no second run while Gadget-4 goes, from lamina or the script", rc == 0 and rc2 != 0 and "(run_dmo.sh, process" in log2
          and again.returncode != 0 and (TMP / "held/started").read_text() == "gadget4/param.txt\n", log[-300:] + log2[-300:])
    os.killpg(going.pid, 9)
    going.wait()
    rc, log = dmo(TMP / "held", *held, "--plan", env=path)
    check("... and free again when it has ended", rc == 0, log[-300:])
rc, log = dmo(TMP / "pmc", *(a if a != str(n) else "16" for a in pmf), "--redshifts=-0.9", "--continue")
check("--continue with another particle count is refused", rc != 0 and "not of this run" in log, log[-300:])
rc, log = dmo(TMP / "pmz", *small, "--code", "pm", "--redshifts", "0,-1")
check("--redshifts -1 (an infinite scale factor) is refused", rc != 0, log[-300:])
rc, log = dmo(TMP / "pmz", *small, "--code", "pm", "--redshifts", "")
check("--redshifts without a redshift is refused", rc > 0 and "--redshifts takes one or more" in log, f"exit {rc}: {log[-300:]}")
rc, log = dmo(TMP / "g4f", *gadget, "--redshifts", "0,-0.5")
par = (TMP / "g4f/gadget4/param.txt").read_text() if rc == 0 else ""
rc2, log2 = dmo(TMP / "swf", *small, "--redshifts", "0,-0.5", "--code", "swift")
yml = (TMP / "swf/swift/params.yml").read_text() if rc2 == 0 else ""
check("--redshifts 0,-0.5: Gadget-4's TimeMax and SWIFT's a_end are 2",
      "\nTimeMax 2\n" in par and "\n  a_end: 2\n" in yml, log[-300:] + log2[-300:])
# stopping and going on: each 'job' has time for one step (300 s of the time left are kept back), so a run of 12 steps
# takes a chain of jobs, and its three outputs must be those of a run in one go (to rounding: the threads add up in
# another order each time)
pmc = ("--sim", "custom", "--box", str(L), "--seed", "1", "--particles", str(n), "--zstart", "49", "--code", "pm",
       "--pm-steps", "12", "--redshifts", "5,1,0")
for tag in ("pmr1", "pmr"):
    (TMP / tag / "ics").mkdir(parents=True, exist_ok=True)
    (TMP / tag / "ics/ics.hdf5").write_bytes((TMP / "pmw/ics/ics.hdf5").read_bytes())
rc1, log1 = dmo(TMP / "pmr1", *pmc, "--reuse-ics", "--restart-minutes", "0.000001")
check("--code pm --restart-minutes: a restart file after every step here, none left when the run is done",
      rc1 == 0 and log1.count("restart file after step") >= 10 and not (TMP / "pmr1/pm/restart.hdf5").exists(), log1[-500:])

# where the momenta fit in memory twice, a restart file or an output costs no second force: the same snapshots to the bit
def contents(tag, i):
    with h5py.File(TMP / tag / f"output/snapshot_{i:03d}.hdf5") as f:
        return [f[f"PartType1/{k}"][...].tobytes() for k in ("Coordinates", "Velocities", "ParticleIDs")] + [
            np.asarray(v).tobytes() for _, v in sorted(f["Header"].attrs.items())]


full = [*pmc, "--pm-factor", "3", "--reuse-ics", "--restart-minutes", "0.000001", "--full-snapshots"]
steps = {}
for tag, env in (("pmroom", {"LAMINA_FREE_GB": "8"}), ("pmtight", {"LAMINA_FREE_GB": "0.000001"}), ("pmplan", {"LAMINA_FREE_GB": "8"}),
                 ("pmbare", {"LAMINA_FREE_GB": "8"})):
    (TMP / tag / "ics").mkdir(parents=True, exist_ok=True)
    (TMP / tag / "ics/ics.hdf5").write_bytes((TMP / "pmw/ics/ics.hdf5").read_bytes())
    rc, log = dmo(TMP / tag, *(full if tag != "pmbare" else [a for a in full if a not in ("--restart-minutes", "0.000001")]),
                   *(("--memory-gb", "0.05") if tag == "pmplan" else ()), env=env)
    found = re.search(r"(\d+) steps in .*\((\d+) forces", log)
    steps[tag] = tuple(map(int, found.groups())) if rc == 0 and found else log[-400:]
m = steps["pmroom"][0]
check(f"--code pm: a restart file after each of {m} steps takes no force of its own where the momenta fit twice, one where not "
      "(little memory free, or little to plan with)", steps["pmroom"] == (m, m + 1) == steps["pmbare"]
      and steps["pmtight"] == steps["pmplan"] == (m, 2 * m), str(steps))
check("... and the snapshots are the same to the bit, as those of a run without restart files",
      all(contents("pmroom", i) == contents(tag, i) for tag in ("pmtight", "pmplan", "pmbare") for i in range(3)))
short = {"LAMINA_JOB_SECONDS_LEFT": "300"}
rc, log = dmo(TMP / "pmr", *pmc, "--reuse-ics", env=short)
check("--code pm at a time limit: exit 75, a restart file, how to go on", rc == 75 and "--continue" in log
      and (TMP / "pmr/pm/restart.hdf5").exists() and "restart file after step 1 " in log, log[-500:])
settings = (TMP / "pmr/dmo.json").read_text()
for args, why, word in ((("--reuse-ics",), "a new run over a stopped one", "--continue goes on"),
                        (("--continue", "--pm-steps", "14"), "--continue with other steps", "--pm-steps 12"),
                        (("--continue", "--pm-factor", "2"), "--continue with another mesh", "--pm-factor 3"),
                        (("--continue", "--seed", "777"), "--continue with another seed", "other settings: --seed 1 "),
                        (("--continue", "--redshifts", "0"), "--continue with other outputs", "output redshifts")):
    base = [a for a in pmc]
    for o in ("--pm-steps", "--redshifts", "--seed"):
        if o in args:
            del base[base.index(o):base.index(o) + 2]
    rc, log = dmo(TMP / "pmr", *base, *args)
    check(f"refused: {why}", rc == 1 and word in log, log[-300:])
# (the tree run's restart file: the same)
(TMP / "trr/ics").mkdir(parents=True, exist_ok=True)
(TMP / "trr/ics/ics.hdf5").write_bytes((TMP / "pmw/ics/ics.hdf5").read_bytes())
tree = [a if a != "pm" else "tree" for a in pmc[:pmc.index("--pm-steps")]]
rc, log = dmo(TMP / "trr", *tree, "--redshifts", "40,30", "--reuse-ics", "--restart-minutes", "0.000001", env=short)
rc2, log2 = dmo(TMP / "trr", *[a if a != "1" else "777" for a in tree], "--redshifts", "40,30", "--continue", env=short)
check("refused: --continue of a tree run with another seed", rc == 75 and (TMP / "trr/tree/restart.hdf5").exists() and rc2 == 1
      and "other settings: --seed 1 " in log2, log[-300:] + log2[-300:])
# the folder of a tree run, or of a Gadget-4 run, in which a particle-mesh run had stopped before
shutil.copytree(TMP / "trr", TMP / "both")
(TMP / "both/pm").mkdir()
was = shutil.copy(TMP / "pmr/pm/restart.hdf5", TMP / "both/pm/restart.hdf5").read_bytes()
box = tree[:tree.index("--code")]
rc, log = dmo(TMP / "both", *box, "--continue", env=short)
said = [(rc, "continuing from " + str(TMP / "both/tree/restart.hdf5") in log)]
dmo(TMP / "both", *box, "--code", "gadget4", "--write-only")
rc, log = dmo(TMP / "both", *box, "--continue")
said.append((rc, "no restart files" in log))
(TMP / "both/output/restartfiles").mkdir()
rc, log = dmo(TMP / "both", *box, "--continue", "--plan")
said.append((rc, "gadget4, fast accuracy" in log))
check("--continue without --code goes on with the run of dmo.json, not with the particle-mesh run that had stopped there before",
      said == [(75, True), (1, True), (0, True)] and (TMP / "both/pm/restart.hdf5").read_bytes() == was
      and not list((TMP / "both/output").glob("snapshot_*")), str(said) + log[-300:])
# a disk with room for one restart file (a small library tells how much is free): the old one goes first where the run stops,
# and stays where there is no room for one either
if sys.platform.startswith("linux") and shutil.which("cc"):
    (TMP / "disk.c").write_text("""#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
int statvfs(const char* path, struct statvfs* s) {
    struct stat old;
    const int r = ((int (*)(const char*, struct statvfs*))dlsym(RTLD_NEXT, "statvfs"))(path, s);
    const long long left = atoll(getenv("ROOM")) - (stat(getenv("RESTART"), &old) ? 0 : old.st_size);
    s->f_bavail = left > 0 ? left / s->f_frsize : 0;
    return r;
}
""")
    subprocess.run(["cc", "-shared", "-fPIC", str(TMP / "disk.c"), "-o", str(TMP / "disk.so"), "-ldl"], check=True)
    for tag, code, args, each in (("pmr", "pm", pmc[:pmc.index("--pm-steps")], 24), ("trr", "tree", (*tree, "--redshifts", "40,30"), 56)):
        file = TMP / tag / code / "restart.hdf5"
        was, need = file.read_bytes(), 1.01 * each * n**3 + 1e6
        disk = {**short, "LD_PRELOAD": str(TMP / "disk.so"), "RESTART": str(file)}
        rc, log = dmo(TMP / tag, *args, "--continue", env={**disk, "ROOM": str(len(was) + 8192)})
        kept = file.read_bytes() == was
        rc2, log2 = dmo(TMP / tag, *args, "--continue", env={**disk, "ROOM": str(int(need + len(was) / 2))})
        check(f"--code {code}: no room for a second restart file at the stop: the old one makes room; for none at all: it stays",
              rc == 1 and "no room for the restart file" in log and "gone" not in log and kept and rc2 == 75 and "no room" not in log2
              and file.read_bytes() != was and not list(file.parent.glob("*.part")), f"{rc} {kept} {log[-300:]} {rc2} {log2[-300:]}")
jobs = 1
rc = 75
while rc == 75 and jobs < 30:   # (--continue takes the steps and outputs from the restart file)
    rc, log = dmo(TMP / "pmr", *pmc[:pmc.index("--pm-steps")], "--continue", env=short)
    jobs += 1
off = []
if rc == 0 and rc1 == 0:
    for k in range(3):
        with h5py.File(TMP / f"pmr1/output/snapshot_00{k}.hdf5") as f1, h5py.File(TMP / f"pmr/output/snapshot_00{k}.hdf5") as f2:
            dx = f1["PartType1/Coordinates"][...].astype(float) - f2["PartType1/Coordinates"][...]
            dx -= L * np.round(dx / L)
            v1, v2 = f1["PartType1/Velocities"][...], f2["PartType1/Velocities"][...]
            off.append((np.abs(dx).max(), np.abs(v1 - v2).max() / np.abs(v1).max(),
                        f1["Header"].attrs["Time"] == f2["Header"].attrs["Time"],
                        np.array_equal(f1["PartType1/ParticleIDs"][...], f2["PartType1/ParticleIDs"][...])))
check(f"--code pm: a chain of {jobs} jobs gives the snapshots of a run in one go (x within "
      f"{max([o[0] for o in off] or [9]):.1e} Mpc/h, v within {max([o[1] for o in off] or [9]):.1e})",
      jobs > 8 and len(off) == 3 and all(o[0] < 5e-5 and o[1] < 1e-3 and o[2] and o[3] for o in off), log[-500:])
check("--code pm: the finished chain leaves no restart file; dmo.json as first written",
      not (TMP / "pmr/pm/restart.hdf5").exists() and (TMP / "pmr/dmo.json").read_text() == settings)
rc, log = dmo(TMP / "pmr", *pmc, "--continue")
check("refused: --continue of a finished run", rc == 1 and "no output redshift after the last snapshot" in log, log[-300:])
rc, log = dmo(TMP / "pmr0", *pmc, "--continue")
check("refused: --continue with nothing to go on from", rc == 1 and "no restart file, and no snapshot" in log, log[-300:])
# the same when the stopped run had gone on from a snapshot: past z = 0 in a chain of jobs, against the straight run pmf
if (TMP / "pmc/output/snapshot_000.hdf5").exists():
    (TMP / "pmd/output").mkdir(parents=True, exist_ok=True)
    (TMP / "pmd/ics").mkdir(parents=True, exist_ok=True)
    (TMP / "pmd/ics/ics.hdf5").write_bytes((TMP / "pmw/ics/ics.hdf5").read_bytes())
    (TMP / "pmd/output/snapshot_000.hdf5").write_bytes((TMP / "pmc/output/snapshot_000.hdf5").read_bytes())
    (TMP / "pmd/dmo.json").write_text((TMP / "pmc/dmo.json").read_text())
    rc, jobs = 75, 0
    while rc == 75 and jobs < 120:
        rc, log = dmo(TMP / "pmd", *pmf, "--redshifts=0,-0.5,-0.8", "--continue", env=short)
        jobs += 1
    off = []
    for i in (1, 2):
        if rc == 0:
            (x, w, a1, _), (xc, wc, ac, _) = snap_of("pmf", i), snap_of("pmd", i)
            dx = xc - x
            dx -= L * np.round(dx / L)
            off.append((np.abs(dx).max(), np.abs(wc - w).max() / np.abs(w).max(), ac == a1))
    check(f"--continue from a snapshot, stopped after every step: a chain of {jobs} jobs gives the straight run's future (x "
          f"within {max([o[0] for o in off] or [9]):.1e} Mpc/h, v within {max([o[1] for o in off] or [9]):.1e})",
          jobs > 30 and len(off) == 2 and all(o[0] < 5e-5 and o[1] < 1e-3 and o[2] for o in off)
          and len(list((TMP / "pmd/output").glob("snapshot_*.hdf5"))) == 3, log[-500:])

# on the battery: a warning before a run (pmset is macOS's; a stand-in here), none on the charger
(TMP / "bin").mkdir(exist_ok=True)
for src, want in (("Battery Power", True), ("AC Power", False)):
    (TMP / "bin/pmset").write_text(f"#!/bin/sh\necho \"Now drawing from '{src}'\"\n")
    (TMP / "bin/pmset").chmod(0o755)
    rc, log = dmo(TMP / "pmr", *pmc, "--reuse-ics", env={"PATH": os.pathsep.join([str(TMP / "bin"), os.environ.get("PATH", "")])})
    check(f"a run on '{src}': {'a' if want else 'no'} warning about the charger", rc == 0
          and ("runs on its battery" in log) == want, log[:500])

# the box edge: a lattice shifted by a spacing less 1e-6 Mpc/h (ICs in double) stays put (no forces on a uniform
# lattice), so its last planes sit just below the box, where float32 rounds up to the box size itself: written as 0
(TMP / "pme/ics").mkdir(parents=True, exist_ok=True)
with h5py.File(TMP / "pme/ics/ics.hdf5", "w") as f:
    h = f.create_group("Header")
    for k, v in (("BoxSize", L), ("Time", a0), ("Redshift", 1 / a0 - 1), ("NumFilesPerSnapshot", 1)):
        h.attrs[k] = v
    h.attrs["NumPart_ThisFile"] = h.attrs["NumPart_Total"] = np.array([0, n**3, 0, 0, 0, 0], np.uint64)
    h.attrs["MassTable"] = np.array([0, 1.0, 0, 0, 0, 0])
    g = f.create_group("PartType1")
    g["Coordinates"] = np.mod(q + (L / n - 1e-6), L)                       # float64
    g["Velocities"] = np.zeros((n**3, 3), np.float32)
    g["ParticleIDs"] = np.arange(n**3, dtype=np.uint32)
rc, log = dmo(TMP / "pme", "--sim", "custom", "--box", str(L), "--seed", "1", "--particles", str(n), "--zstart", "49",
               "--redshifts", "0", "--code", "pm", "--pm-steps", "2", "--reuse-ics")
snap = TMP / "pme/output/snapshot_000.hdf5"
if rc == 0 and snap.exists():
    with h5py.File(snap, "r") as f:
        xf = f["PartType1/Coordinates"][...]
    near = int((xf.astype(float) > L - 1e-3).sum())
    check(f"--code pm: coordinates just below the box are written inside it (max {xf.max():.9g}, {near} within "
          f"1e-3 of the edge, {int((xf == np.float32(L)).sum())} at the box size)",
          xf.min() >= 0 and xf.max() < np.float32(L) and int((xf == 0).sum()) >= n * n, log[-300:])
else:
    check("--code pm: the box-edge run", False, log[-600:])

# ---- seed check ----
box, nf, n = 50.0, 32, 32
rng = np.random.default_rng(2)
k = 2 * np.pi * np.fft.fftfreq(nf, d=box / nf)
kz = 2 * np.pi * np.fft.rfftfreq(nf, d=box / nf)
K = np.stack(np.meshgrid(k, k, kz, indexing="ij"))
k2 = (K ** 2).sum(0)
k2[0, 0, 0] = 1


def field(seed):
    dk = np.fft.rfftn(np.random.default_rng(seed).normal(size=(nf,) * 3)) * np.where(k2 > 0, k2 ** -0.5, 0)
    psi = np.stack([np.fft.irfftn(1j * K[d] / k2 * dk, s=(nf,) * 3, axes=(0, 1, 2)) for d in range(3)], -1)
    return psi * (0.3 * box / n) / psi.std()


def displaced(q, psi):
    i = np.floor(q / box * nf).astype(int) % nf
    return np.mod(q + psi[i[:, 0], i[:, 1], i[:, 2]], box)


def write(fn, x, boxsize):
    with h5py.File(fn, "w") as f:
        f.create_group("Header").attrs["BoxSize"] = boxsize
        f.create_dataset("PartType1/Coordinates", data=x.astype(np.float32))


psi = field(7)
lat = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) * box / n
m = 40
glass = (np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5
         + rng.uniform(-0.3, 0.3, (m ** 3, 3))) * box / m
for tag in ("same", "other"):
    (TMP / tag / "ics").mkdir(parents=True)
    write(TMP / tag / "ics/ics.hdf5", displaced(lat, psi), box)                      # the run's ICs (Mpc/h)
write(TMP / "tng_same.hdf5", displaced(glass, psi) * 1000 / 0.6774, box * 1000 / 0.6774)   # h-free kpc
write(TMP / "tng_other.hdf5", displaced(glass, field(99)) * 1000 / 0.6774, box * 1000 / 0.6774)
common = ("--sim", "custom", "--box", str(box), "--seed", "1", "--particles", str(n), "--reuse-ics", "--ics-only",
          "--check-grid", "32")
rc, log = dmo(TMP / "same", *common, "--check", str(TMP / "tng_same.hdf5"))
check("seed check: the same field passes (exit 0)", rc == 0, log[-400:])
rc, log = dmo(TMP / "other", *common, "--check", str(TMP / "tng_other.hdf5"))
check("seed check: another field stops (exit 1)", rc == 1, log[-400:])

# ---- the mirror universe (--invert) ----
for tag in ("mirror", "mirror_bad"):
    (TMP / tag / "ics").mkdir(parents=True)
soft = 0.1 * psi                 # (small displacements, as real ICs': the densities are then opposites)
write(TMP / "mirror/ics/ics.hdf5", displaced(lat, -soft), box)
write(TMP / "mirror_bad/ics/ics.hdf5", displaced(lat, soft), box)
write(TMP / "tng_soft.hdf5", displaced(np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3) * box / m, soft), box)
rc, log = dmo(TMP / "mirror", *common, "--invert", "--check", str(TMP / "tng_soft.hdf5"))
mc = conf(TMP / "mirror/ics/monofonic.conf")
js = json.loads((TMP / "mirror/dmo.json").read_text())
check("--invert: monofonIC's DoInversion on, dmo.json says inverted, and the seed check passes for the field with "
      "its sign flipped", rc == 0 and mc.get("DoInversion") == "yes" and js.get("inverted") is True, log[-400:] + str(mc))
rc, log = dmo(TMP / "mirror_bad", *common, "--invert", "--check", str(TMP / "tng_soft.hdf5"))
check("--invert: the seed check stops for a field that is not flipped (exit 1)", rc == 1, log[-400:])
js = json.loads((TMP / "same/dmo.json").read_text())
check("without --invert: DoInversion off, dmo.json says not inverted",
      conf(TMP / "same/ics/monofonic.conf").get("DoInversion") == "no" and js.get("inverted") is False, str(js))
before = (TMP / "same/dmo.json").read_bytes()
rc, log = dmo(TMP / "same", *common, "--invert")
rc2, log2 = dmo(TMP / "mirror", *common)
check("a DMO run and its mirror are refused in one folder, which stays as it was",
      rc == 1 and rc2 == 1 and "folder of its own" in log and "folder of its own" in log2
      and (TMP / "same/dmo.json").read_bytes() == before, log[-300:] + log2[-300:])
for tag, flag in (("said_no", 0), ("said_yes", 1)):      # monofonIC writes its DoInversion into the IC file
    (TMP / tag / "ics").mkdir(parents=True)
    write(TMP / tag / "ics/ics.hdf5", displaced(lat, psi), box)
    with h5py.File(TMP / tag / "ics/ics.hdf5", "a") as f:
        f.create_group("ICs_parameters").attrs["Mode inversion"] = flag
rc, log = dmo(TMP / "said_no", *common, "--invert")
rc2, log2 = dmo(TMP / "said_yes", *common)
check("--reuse-ics refuses ICs made with the other sign (monofonIC's record in the file)",
      rc == 1 and rc2 == 1 and "uninverted" in log and "--invert" in log2, log[-300:] + log2[-300:])
rc, log = dmo(TMP / "said_yes2", *small, "--code", "pm", "--invert")
check("--invert: run_dmo.sh carries it to the particle-mesh run",
      rc == 0 and "'--invert'" in (TMP / "said_yes2/run_dmo.sh").read_text(), log[-300:])

sys.exit(summary())
