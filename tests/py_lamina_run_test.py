#!/usr/bin/env python3
"""'lamina run ps|dtfe' plans a batch exactly as scripts/run_ps_dtfe.sh and scripts/run_dtfe.sh do with DRY_RUN=1:
each case runs the bash driver and 'lamina run <driver> --as <the script>' with the same arguments and environment and
compares everything they print (stdout and stderr in one stream, in order) and the exit status. The cases cover the
options (short, clustered, long, '--name=value', the errors), the knobs (switch spellings, the cell-average rule,
FIELDS and SCALAR_DATASET, the prefix, the precision), the data layouts (flat, per family, -d, a relative -d), the
Lagrangian positions (an IC file, the snapshot's own, none, an unreadable file), the resume checkpoint (beside the
outputs and in a scratch folder), missing snapshots, --help / --version and quoting of odd paths. Nothing is run: every
case is a dry run or stops before running (real runs: tests/run_scripts_check.sh with LAMINA_RUN=1).
Usage:  python3 tests/py_lamina_run_test.py      (exit 0 = pass; ./lamina, ./DTFE and ./PS-DTFE are built)"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_run_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
ROOT = TMP / "data root (x)"

# every knob the drivers read: cleared, so the caller's environment never leaks into a case
KNOBS = """LAMINA_DATA_ROOT LAMINA_SIM GRID_SIZE PADDING SPACE_CHECK PARTITION MAX_CONCURRENT SUBSAMPLES THREADS SCRATCH_DIR
SAMPLE_POINTS PTS_VEL_GRAD GPU_SHARE PS_MERGE LAMINA_RESUME AUTO_TUNE_REPORT PS_VERTEX_MASS PS_CAUSTICS PS_CAUSTIC_CUSPS
PS_MASS_FLUX PS_STREAM_AVERAGE COARSE_GRIDS VOIDS TESSELLATION_CACHE LAMINA_EXACT_AVERAGE FACE_GRADIENT
PARALLEL_TRIANGULATION PS_LAGRANGIAN_PADDING PS_LAGRANGIAN_INPUT OUTPUT_PREFIX DRY_RUN FIELDS SCALAR_DATASET LAMBDA_TH
LAMINA_PRECISION LAMINA_GPU LAMINA_RUN_MODE OMP_NUM_THREADS CLICOLOR_FORCE SLURM_JOB_ID PBS_JOBID LAMINA_REPO LAMINA_RUN
LAMINA_BIN""".split()


def snapshot(path, ic=False, dataset=False):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_group("Header").attrs["BoxSize"] = 25000.0
        if dataset:
            f.create_dataset("PartType1", data=np.zeros(3))
            return
        g = f.create_group("PartType1")
        g.create_dataset("Coordinates", data=np.zeros((4, 3), dtype=np.float32))
        if ic:
            g.create_dataset("InitialCoordinates", data=np.zeros((4, 3), dtype=np.float32))


def fnv(text):
    h = 14695981039346656037
    for c in text.encode():
        h = ((h ^ c) * 1099511628211) % (1 << 64)
    return f"{h:016x}"


# the data: a flat simulation with an IC file, a family layout with the snapshots' own positions, one without any,
# unreadable inputs, and a resume checkpoint beside one snapshot's outputs
snapshot(ROOT / "HASIC" / "snapdir_099" / "combined_099.hdf5")
snapshot(ROOT / "HASIC" / "snapdir_007" / "combined_007.hdf5")
snapshot(ROOT / "HASIC" / "combined_ics.hdf5")
snapshot(ROOT / "FAM" / "FAM-1-Dark" / "snapdir_099" / "combined_099.hdf5", ic=True)
snapshot(ROOT / "FAM" / "FAM-1-Dark" / "snapdir_050" / "combined_050.hdf5", ic=True)
snapshot(ROOT / "NOIC" / "snapdir_099" / "combined_099.hdf5")
(ROOT / "BAD" / "snapdir_099").mkdir(parents=True)
(ROOT / "BAD" / "snapdir_099" / "combined_099.hdf5").write_text("not hdf5")
snapshot(ROOT / "DSET" / "snapdir_099" / "combined_099.hdf5", dataset=True)
snapshot(ROOT / "RES" / "snapdir_099" / "combined_099.hdf5", ic=True)
for pfx in ("ps_output", "output"):
    ck = ROOT / "RES" / "snapdir_099" / f"{pfx}.runlog.checkpoint"
    ck.mkdir(parents=True)
    (ck / "checkpoint").write_text("x")
# a checkpoint in a scratch folder, named by the output's absolute path
SCR = TMP / "scratch"
snapshot(ROOT / "SCR" / "snapdir_099" / "combined_099.hdf5", ic=True)
for pfx in ("ps_output", "output"):
    out = str(ROOT / "SCR" / "snapdir_099" / pfx)
    ck = SCR / f"{pfx}.{fnv(out)}.runlog.checkpoint"
    ck.mkdir(parents=True)
    (ck / "checkpoint").write_text("x")
ODD = TMP / "odd 'quote' $dir é,a{b}"
snapshot(ODD / "snapdir_099" / "combined_099.hdf5", ic=True)

SCRIPTS = {"ps": "scripts/run_ps_dtfe.sh", "dtfe": "scripts/run_dtfe.sh"}


def run_both(driver, env, args, cwd=REPO, script=None):
    base = {k: v for k, v in os.environ.items() if k not in KNOBS}
    base.update({"LAMINA_DATA_ROOT": str(ROOT)})
    base.update(env)
    base = {k: v for k, v in base.items() if v is not None}
    script = script or SCRIPTS[driver]
    got = []
    for argv, side in (([script, *args], {"LAMINA_RUN": "0"}),
                       ([str(LAMINA), "run", driver, "--as", script, *args], {"LAMINA_BIN": str(LAMINA)})):
        p = subprocess.run(argv, cwd=cwd, env={**base, **side}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=120)
        got.append((p.returncode, p.stdout.decode("utf-8", "replace")))
    return got


def same(driver, env, args, label, rc=None, cwd=REPO, script=None, must=()):
    def fn():
        if not LAMINA.is_file():
            raise Skip(f"{LAMINA} is not built (make lamina)")
        (brc, bout), (lrc, lout) = run_both(driver, env, args, cwd, script)
        if bout != lout or brc != lrc:
            import difflib
            diff = "\n".join(difflib.unified_diff(bout.splitlines(), lout.splitlines(), "bash", "lamina", lineterm=""))
            raise AssertionError(f"exit {brc} (bash) vs {lrc} (lamina)\n{diff}")
        if rc is not None:
            assert brc == rc, f"exit {brc}, expected {rc}:\n{bout[-1500:]}"
        for m in must:
            assert m in bout, f"{m!r} not printed:\n{bout[-1500:]}"
    check(f"{driver}: {label}", fn)


D = {"DRY_RUN": "1"}
for drv in ("ps", "dtfe"):
    # the options
    same(drv, D, ["-s", "HASIC", "-g", "16", "99"], "short options, a flat simulation", rc=0, must=["would run"])
    same(drv, D, ["-s", "HASIC", "-g", "16", "99", "98", "007"], "several snapshots, one missing, a leading zero")
    same(drv, D, ["-g16", "-me", "-sHASIC", "99"], "clustered options and attached values")
    same(drv, D, ["--grid", "16", "--subsamples=2", "--sim-dir", str(ROOT / "HASIC"), "--gpu", "--exact", "--sim",
                  "HASIC", "99"], "long options, --name=value, -d")
    same(drv, D, ["--sim=HASIC", "--sampled", "-n", "3", "--run-mode", "gentle", "99"], "--sampled -n, --run-mode")
    same(drv, D, ["-s", "HASIC", "--run-mode=auto", "--", "99"], "--run-mode=auto, --")
    same(drv, {**D, "LAMINA_SIM": "FAM-1-Dark"}, ["99", "50"], "LAMINA_SIM, the family layout, own positions")
    same(drv, D, ["-s", "HASIC", "-e", "--sampled", "99"], "-e and --sampled refused", rc=1)
    same(drv, D, ["-s", "HASIC", "-x", "99"], "an unknown letter", rc=1)
    same(drv, D, ["-s", "HASIC", "-g"], "a letter without its value", rc=1)
    same(drv, D, ["--bogus", "99"], "an unknown long option", rc=1)
    same(drv, D, ["--grid=", "99"], "a long option with an empty value", rc=1)
    same(drv, D, ["--gpu=1", "99"], "a value for a switch", rc=1)
    same(drv, D, ["-s", "HASIC", "x9"], "a snapshot that is not a number", rc=2)
    same(drv, D, ["99"], "no simulation", rc=2)
    same(drv, {**D, "LAMINA_DATA_ROOT": None}, ["-s", "HASIC", "99"], "no data root", rc=2)
    same(drv, {**D, "LAMINA_DATA_ROOT": None}, ["-d", str(ROOT / "HASIC"), "-s", "HASIC", "99"], "-d without a data root")
    same(drv, {**D, "LAMINA_DATA_ROOT": str(TMP / "unmounted")}, ["-s", "HASIC", "99"], "an unmounted data root", rc=2)
    same(drv, D, ["-s", "NOSUCH", "99"], "a simulation with no snapshots", rc=1)
    same(drv, D, ["--help"], "--help", rc=0)
    same(drv, D, ["-h", "-s", "x"], "-h", rc=0)
    same(drv, D, ["-s", "HASIC", "-h"], "-h after an option: the usage line", rc=0)
    same(drv, D, ["--version"], "--version", rc=0)
    same(drv, D, ["-d", "data root (x)/HASIC", "-s", "HASIC", "99"], "a relative -d from another folder", cwd=TMP,
         script=str(REPO / SCRIPTS[drv]))
    same(drv, D, ["-d", str(ODD), "-s", "ODD", "99"], "a path to quote")
    # the knobs
    for env, label in (
            ({"SUBSAMPLES": "2"}, "a SUBSAMPLES count selects the sampled average"),
            ({"LAMINA_EXACT_AVERAGE": "0"}, "LAMINA_EXACT_AVERAGE=0"),
            ({"LAMINA_EXACT_AVERAGE": "AUTO", "SUBSAMPLES": "2"}, "LAMINA_EXACT_AVERAGE=auto with a count"),
            ({"LAMINA_EXACT_AVERAGE": "yes", "SUBSAMPLES": "2"}, "an exact average beside a count: the note"),
            ({"LAMINA_RUN_MODE": "performance", "THREADS": "3"}, "LAMINA_RUN_MODE, THREADS"),
            ({"OMP_NUM_THREADS": "2", "LAMINA_GPU": "0"}, "OMP_NUM_THREADS, LAMINA_GPU"),
            ({"FACE_GRADIENT": "1"}, "FACE_GRADIENT=1"),
            ({"FACE_GRADIENT": "off"}, "FACE_GRADIENT=off"),
            ({"PARTITION": " 2  2 2", "MAX_CONCURRENT": "3", "GRID_SIZE": "24", "PADDING": "20", "LAMBDA_TH": "0.5"},
             "PARTITION, MAX_CONCURRENT, GRID_SIZE, PADDING, LAMBDA_TH"),
            ({"SCRATCH_DIR": str(TMP / "nowhere"), "SAMPLE_POINTS": "pts file", "PTS_VEL_GRAD": "TRUE"},
             "SCRATCH_DIR, SAMPLE_POINTS, PTS_VEL_GRAD"),
            ({"TESSELLATION_CACHE": str(TMP / "tess cache")}, "TESSELLATION_CACHE (a dry run makes no folder)"),
            ({"AUTO_TUNE_REPORT": "1"}, "AUTO_TUNE_REPORT"),
            ({"FIELDS": "density_a\tvorticity_a  tweb_a"}, "FIELDS with tabs and runs of blanks"),
            ({"SCALAR_DATASET": "Potential", "FIELDS": "velocity_a", "OUTPUT_PREFIX": "pot"}, "SCALAR_DATASET"),
            ({"FIELDS": "scalar_a"}, "a scalar field without SCALAR_DATASET"),
            ({"FIELDS": "density_a -x"}, "an option in FIELDS"),
            ({"SCALAR_DATASET": "a/b"}, "a SCALAR_DATASET with a slash"),
            ({"LAMINA_PRECISION": "triple"}, "LAMINA_PRECISION=triple"),
            ({"LAMINA_PRECISION": "double"}, "LAMINA_PRECISION=double"),
            ({"DRY_RUN": "yes", "LAMINA_RESUME": "1"}, "DRY_RUN=yes")):
        same(drv, {**D, **env}, ["-s", "HASIC", "-g", "16", "99"], label)
    assert not (TMP / "tess cache").exists(), "a dry run made the tessellation cache"
    # the resume checkpoint, beside the outputs and in a scratch folder
    same(drv, D, ["-s", "RES", "99"], "a killed run's checkpoint: --resume", must=["Resuming"])
    same(drv, {**D, "LAMINA_RESUME": "false"}, ["-s", "RES", "99"], "LAMINA_RESUME=false starts over", must=["Note"])
    same(drv, {**D, "AUTO_TUNE_REPORT": "on"}, ["-s", "RES", "99"], "a report never resumes")
    same(drv, {**D, "SCRATCH_DIR": str(SCR) + "//"}, ["-s", "SCR", "99"], "a checkpoint in the scratch folder",
         must=["Resuming"])
# the PS driver's own knobs
for env, label in (
        ({"PS_CAUSTICS": "Off", "PS_VERTEX_MASS": "false"}, "PS_CAUSTICS=Off, PS_VERTEX_MASS=false"),
        ({"PS_CAUSTIC_CUSPS": "on"}, "PS_CAUSTIC_CUSPS=on"),
        ({"PS_MASS_FLUX": "0", "PS_STREAM_AVERAGE": "no", "PARALLEL_TRIANGULATION": "yes",
          "PS_LAGRANGIAN_PADDING": "0"}, "the face-gradient and triangulation knobs"),
        ({"GPU_SHARE": "mixed", "PS_MERGE": "completion-order"}, "GPU_SHARE, PS_MERGE"),
        ({"PS_MERGE": "staged"}, "a PS_MERGE that does not exist"),
        ({"FACE_GRADIENT": "1", "LAMINA_EXACT_AVERAGE": "0"}, "FACE_GRADIENT=1 with the sampled deposit"),
        ({"FACE_GRADIENT": "1", "SUBSAMPLES": "2"}, "FACE_GRADIENT=1 with a count alone"),
        ({"OUTPUT_PREFIX": "ps_sampled"}, "OUTPUT_PREFIX"),
        ({"PS_LAGRANGIAN_INPUT": ""}, "PS_LAGRANGIAN_INPUT= forces the snapshot's own positions"),
        ({"PS_LAGRANGIAN_INPUT": str(TMP / "elsewhere.hdf5")}, "a PS_LAGRANGIAN_INPUT that is not there")):
    same("ps", {**D, **env}, ["-s", "HASIC", "-g", "16", "99"], label)
same("ps", D, ["-s", "NOIC", "99"], "no Lagrangian positions anywhere: skipped", rc=1, must=["NO Lagrangian"])
same("ps", {**D, "PS_LAGRANGIAN_INPUT": ""}, ["-s", "FAM-1-Dark", "99"], "the snapshot's own positions, no IC named")
same("ps", D, ["-s", "BAD", "99"], "an unreadable snapshot: cannot check", must=["cannot check"])
same("ps", D, ["-s", "DSET", "99"], "a PartType that is a dataset: no positions", rc=1)
# the standard driver's own rules
for env, label in (
        ({"FIELDS": "dispersion_a density_a dispersion"}, "the dispersion left out, with its note"),
        ({"FIELDS": "dispersion_a"}, "only the dispersion: refused"),
        ({"FIELDS": "   "}, "blank FIELDS: refused"),
        ({"OUTPUT_PREFIX": "ps_output"}, "a ps_* prefix refused"),
        ({"OUTPUT_PREFIX": ".hidden"}, "a prefix starting with a dot refused"),
        ({"OUTPUT_PREFIX": "out mc"}, "a prefix with a space refused"),
        ({"OUTPUT_PREFIX": "output_mc", "SCRATCH_DIR": str(TMP / "s")}, "another prefix, the scratch banner"),
        ({"FIELDS": "dispersion_a"}, "--help after the FIELDS note")):
    same("dtfe", {**D, **env}, ["-s", "HASIC", "-g", "16", "99"] if "help" not in label else ["--help"], label)
# '--dry-run' is DRY_RUN=1 (real runs are run_scripts_check.sh's, LAMINA_RUN=1 sends its drivers through lamina)
def t_dry_run_option():
    if not LAMINA.is_file():
        raise Skip("not built")
    env = {k: v for k, v in os.environ.items() if k not in KNOBS}
    env["LAMINA_DATA_ROOT"] = str(ROOT)
    p = subprocess.run([str(LAMINA), "run", "dtfe", "--dry-run", "-s", "HASIC", "99"], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "DRY RUN -- would run" in p.stdout, (p.returncode, p.stderr)
    p = subprocess.run([str(LAMINA), "run", "sideways"], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 2 and "unknown driver" in p.stderr, (p.returncode, p.stderr)


check("lamina run --dry-run plans; an unknown driver is refused", t_dry_run_option)


# The scripts hand over to lamina run by default (LAMINA_RUN unset, or 1) with their arguments untouched ('--': an
# argument spelled like one of lamina run's own options is still the driver's): the same call prints the same as the
# bash steps (LAMINA_RUN=0); with no lamina built an unset LAMINA_RUN runs the bash steps, LAMINA_RUN=1 is refused
def t_hand_over():
    if not LAMINA.is_file():
        raise Skip("not built")
    env = {k: v for k, v in os.environ.items() if k not in KNOBS}
    env.update({"LAMINA_DATA_ROOT": str(ROOT), "DRY_RUN": "1"})
    none = str(TMP / "none")
    for script in ("scripts/run_ps_dtfe.sh", "scripts/run_dtfe.sh"):
        for args in (["-s", "HASIC", "-g", "16", "99"], ["-s", "HASIC", "--dry-run", "99"], ["--as", "x", "99"],
                     ["-s", "HASIC", "--", "99"], ["--help"]):
            got = []
            for extra in ({"LAMINA_RUN": "0"}, {"LAMINA_BIN": str(LAMINA)}, {"LAMINA_RUN": "1", "LAMINA_BIN": str(LAMINA)},
                          {"LAMINA_BIN": none}):
                p = subprocess.run([script, *args], cwd=REPO, env={**env, **extra}, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, timeout=120)
                got.append((p.returncode, p.stdout.decode("utf-8", "replace")))
            assert got[1] == got[0] and got[2] == got[0] and got[3] == got[0], f"{script} {args}: {got}"
        p = subprocess.run([script, "99"], cwd=REPO, env={**env, "LAMINA_RUN": "1", "LAMINA_BIN": none},
                           capture_output=True, text=True, timeout=60)
        assert p.returncode == 2 and "no lamina at" in p.stderr, (p.returncode, p.stderr)
    # a lamina that is not this one: proof the hand-over happens (unset and 1), and that 0 and 'off' skip it
    fake = TMP / "fake_lamina"
    fake.write_text("#!/bin/sh\necho handed over: \"$@\"\n")
    fake.chmod(0o755)
    for extra, over in (({}, True), ({"LAMINA_RUN": "1"}, True), ({"LAMINA_RUN": "yes"}, True),
                        ({"LAMINA_RUN": "0"}, False), ({"LAMINA_RUN": "Off"}, False)):
        p = subprocess.run(["scripts/run_ps_dtfe.sh", "--version"], cwd=REPO,
                           env={**env, **extra, "LAMINA_BIN": str(fake)}, capture_output=True, text=True, timeout=60)
        assert ("handed over: run ps --as scripts/run_ps_dtfe.sh -- --version" in p.stdout) == over, (extra, p.stdout)


check("the scripts hand over to lamina run by default, with their arguments untouched (LAMINA_RUN=0: bash)", t_hand_over)
raise SystemExit(summary())
