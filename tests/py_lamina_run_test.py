#!/usr/bin/env python3
"""'lamina run ps|dtfe' plans a batch exactly as the bash drivers scripts/run_ps_dtfe.sh and scripts/run_dtfe.sh did
with DRY_RUN=1: each case runs 'lamina run <driver> --as <the script>' and compares everything it prints (stdout and
stderr in one stream, in order) and the exit status with tests/golden/lamina_run.json, recorded while the bash steps
still printed the same bytes (tests/_golden.py; LAMINA_GOLDEN_UPDATE=1 records a deliberate change). The cases cover the
options (short, clustered, long, '--name=value', the errors), the knobs (switch spellings, the cell-average rule,
FIELDS and SCALAR_DATASET, the prefix, the precision), the data layouts (flat, per family, -d, a relative -d), the
Lagrangian positions (an IC file, the snapshot's own, none, an unreadable file), the resume checkpoint (beside the
outputs and in a scratch folder), missing snapshots, --help / --version and quoting of odd paths. Nothing is run: every
case is a dry run or stops before running (real runs: tests/run_scripts_check.sh).
Usage:  python3 tests/py_lamina_run_test.py      (exit 0 = pass; ./lamina, ./DTFE and ./PS-DTFE are built)"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _golden import Golden
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_run_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
ROOT = TMP / "data root (x)"

# every knob the drivers read: cleared, so the caller's environment never leaks into a case
KNOBS = """LAMINA_DATA_ROOT LAMINA_SIM GRID_SIZE PADDING SPACE_CHECK PARTITION MAX_CONCURRENT SUBSAMPLES THREADS SCRATCH_DIR PARTICLE_STORE
SAMPLE_POINTS PTS_VEL_GRAD GPU_SHARE PS_MERGE LAMINA_RESUME AUTO_TUNE_REPORT PS_VERTEX_MASS PS_CAUSTICS PS_CAUSTIC_CUSPS
PS_MASS_FLUX PS_STREAM_AVERAGE PS_STREAM_TWINS PS_DENSITY_WEIGHTED MEAN_FIELD_GRIDS MEAN_FIELD_EXTRA TNG_FIELDS EXPLORE_TABLES COARSE_GRIDS BRICK_GRIDS VOIDS TESSELLATION_CACHE LAMINA_EXACT_AVERAGE FACE_GRADIENT
PARALLEL_TRIANGULATION PS_LAGRANGIAN_PADDING PS_LAGRANGIAN_INPUT PS_ELEMENTS PS_SMOOTH_SITES PS_STARTS_AS_GIVEN OUTPUT_PREFIX DRY_RUN FIELDS SCALAR_DATASET
LAMINA_PRECISION LAMINA_GPU LAMINA_RUN_MODE OMP_NUM_THREADS CLICOLOR_FORCE SLURM_JOB_ID PBS_JOBID LAMINA_REPO LAMINA_BIN""".split()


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
    out = (ROOT / "SCR" / "snapdir_099" / pfx).as_posix()   # (the programs hash the path with "/" on Windows too)
    ck = SCR / f"{pfx}.{fnv(out)}.runlog.checkpoint"
    ck.mkdir(parents=True)
    (ck / "checkpoint").write_text("x")
ODD = TMP / "odd 'quote' $dir é,a{b}"
snapshot(ODD / "snapdir_099" / "combined_099.hdf5", ic=True)

SCRIPTS = {"ps": "scripts/run_ps_dtfe.sh", "dtfe": "scripts/run_dtfe.sh"}


COPIES = re.compile(r"(?: +--coarse-copies +512 +256)?(?: +--fast-read-copies +main +--keep-free-gb +100)")
GOLDEN = Golden(REPO / "tests" / "golden" / "lamina_run.json", [(TMP, "<TMP>"), (REPO, "<REPO>")])


def run_lamina(driver, env, args, cwd=REPO, script=None):
    base = {k: v for k, v in os.environ.items() if k not in KNOBS}
    base.update({"LAMINA_DATA_ROOT": str(ROOT), "LAMINA_BIN": str(LAMINA), "LC_ALL": "C"})
    # LC_ALL=C: the golden's collation (sorted lists) and quoting (printf %q of a non-ASCII name) on every machine
    base.update(env)
    base = {k: v for k, v in base.items() if v is not None}
    script = script or SCRIPTS[driver]
    p = subprocess.run([str(LAMINA), "run", driver, "--as", script, *args], cwd=cwd, env=base,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    # (the copies that the run makes with its grids: only a program that is built and knows the options is given them, which
    # run_scripts_check.sh checks)
    return p.returncode, COPIES.sub("", p.stdout.decode("utf-8", "replace"))


def same(driver, env, args, label, rc=None, cwd=REPO, script=None, must=()):
    def fn():
        if not LAMINA.is_file():
            raise Skip(f"{LAMINA} is not built (make lamina)")
        # LAMINA_PRECISION=double runs the -double pair, which a checkout need not have built (the recording was made
        # where it was): without it lamina run stops before the plan, so the case is skipped
        if (env.get("LAMINA_PRECISION") or "").lower() == "double":
            binary = REPO / ("PS-DTFE-double" if driver == "ps" else "DTFE-double")
            if not binary.is_file():
                raise Skip(f"{binary.name} is not built (make DTFE PS-DTFE DOUBLE=1)")
        lrc, lout = run_lamina(driver, env, args, cwd, script)
        GOLDEN.compare(f"{driver}: {label}", lrc, lout)
        if rc is not None:
            assert lrc == rc, f"exit {lrc}, expected {rc}:\n{lout[-1500:]}"
        for m in must:
            assert m in lout, f"{m!r} not printed:\n{lout[-1500:]}"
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
    same(drv, {**D, "LAMINA_DATA_ROOT": None}, ["-s", "HASIC", "99"], "no data folder", rc=2)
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
            ({"PARTITION": " 2  2 2", "MAX_CONCURRENT": "3", "GRID_SIZE": "24", "PADDING": "20"},
             "PARTITION, MAX_CONCURRENT, GRID_SIZE, PADDING"),
            ({"SCRATCH_DIR": str(TMP / "nowhere"), "SAMPLE_POINTS": "pts file", "PTS_VEL_GRAD": "TRUE"},
             "SCRATCH_DIR, SAMPLE_POINTS, PTS_VEL_GRAD"),
            ({"TESSELLATION_CACHE": str(TMP / "tess cache")}, "TESSELLATION_CACHE (a dry run makes no folder)"),
            ({"AUTO_TUNE_REPORT": "1"}, "AUTO_TUNE_REPORT"),
            ({"FIELDS": "density_a\tvorticity_a  shear_a"}, "FIELDS with tabs and runs of blanks"),
            ({"SCALAR_DATASET": "Potential", "FIELDS": "velocity_a", "OUTPUT_PREFIX": "pot"}, "SCALAR_DATASET"),
            ({"FIELDS": "scalar_a"}, "a scalar field without SCALAR_DATASET"),
            ({"FIELDS": "density_a -x"}, "an option in FIELDS"),
            ({"SCALAR_DATASET": "a/b"}, "a SCALAR_DATASET with a slash"),
            ({"LAMINA_PRECISION": "triple"}, "LAMINA_PRECISION=triple"),
            ({"LAMINA_PRECISION": "double"}, "LAMINA_PRECISION=double"),
            ({"DRY_RUN": "yes", "LAMINA_RESUME": "1"}, "DRY_RUN=yes"),
            ({"MEAN_FIELD_EXTRA": "potential, helmholtz"}, "MEAN_FIELD_EXTRA"),
            ({"MEAN_FIELD_EXTRA": "all tweb"}, "an unknown MEAN_FIELD_EXTRA refused"),
            ({"TNG_FIELDS": "gas_density, tng_potential"}, "TNG_FIELDS"),
            ({"TNG_FIELDS": "all gas"}, "an unknown TNG_FIELDS refused"),
            ({"EXPLORE_TABLES": "walls"}, "an unknown EXPLORE_TABLES refused")):
        same(drv, {**D, **env}, ["-s", "HASIC", "-g", "16", "99"], label)
    assert not (TMP / "tess cache").exists(), "a dry run made the tessellation cache"
    # the resume checkpoint, beside the outputs and in a scratch folder
    same(drv, D, ["-s", "RES", "99"], "a killed run's checkpoint: --resume", must=["Resuming"])
    same(drv, {**D, "LAMINA_RESUME": "false"}, ["-s", "RES", "99"], "LAMINA_RESUME=false starts over", must=["Starting over"])
    same(drv, {**D, "AUTO_TUNE_REPORT": "on"}, ["-s", "RES", "99"], "a report never resumes")
    same(drv, {**D, "SCRATCH_DIR": str(SCR) + "//"}, ["-s", "SCR", "99"], "a checkpoint in the scratch folder",
         must=["Resuming"])
# the PS driver's own knobs
for env, label in (
        ({"PS_CAUSTICS": "Off", "PS_VERTEX_MASS": "false"}, "PS_CAUSTICS=Off, PS_VERTEX_MASS=false"),
        ({"PS_CAUSTIC_CUSPS": "on"}, "PS_CAUSTIC_CUSPS=on"),
        ({"PS_MASS_FLUX": "0", "PS_STREAM_AVERAGE": "no", "PARALLEL_TRIANGULATION": "yes",
          "PS_LAGRANGIAN_PADDING": "0"}, "the face-gradient and triangulation knobs"),
        ({"PS_STREAM_TWINS": "divergence,shear"}, "PS_STREAM_TWINS: two twins"),
        ({"PS_STREAM_TWINS": "all"}, "PS_STREAM_TWINS=all: the binary's default"),
        ({"PS_STREAM_TWINS": "all", "PS_STREAM_AVERAGE": "0"}, "PS_STREAM_AVERAGE=0 beside PS_STREAM_TWINS=all"),
        ({"PS_STREAM_TWINS": "curl"}, "an unknown PS_STREAM_TWINS refused"),
        ({"PS_STREAM_TWINS": "none shear"}, "PS_STREAM_TWINS none with another word refused"),
        ({"PS_DENSITY_WEIGHTED": "divergence,vorticity"}, "PS_DENSITY_WEIGHTED: two fields"),
        ({"PS_DENSITY_WEIGHTED": "all"}, "PS_DENSITY_WEIGHTED=all"),
        ({"PS_DENSITY_WEIGHTED": "all", "FIELDS": "density_a velocity_a shearRho_a"},
         "PS_DENSITY_WEIGHTED beside a FIELDS naming one: the caller's FIELDS"),
        ({"PS_DENSITY_WEIGHTED": "curl"}, "an unknown PS_DENSITY_WEIGHTED refused"),
        ({"PS_DENSITY_WEIGHTED": "none velocity"}, "PS_DENSITY_WEIGHTED none with another word refused"),
        ({"GPU_SHARE": "mixed", "PS_MERGE": "completion-order"}, "GPU_SHARE, PS_MERGE"),
        ({"PS_MERGE": "staged"}, "a PS_MERGE that does not exist"),
        ({"FACE_GRADIENT": "1", "LAMINA_EXACT_AVERAGE": "0"}, "FACE_GRADIENT=1 with the sampled deposit"),
        ({"FACE_GRADIENT": "1", "SUBSAMPLES": "2"}, "FACE_GRADIENT=1 with a count alone"),
        ({"OUTPUT_PREFIX": "ps_sampled"}, "OUTPUT_PREFIX"),
        ({"PS_LAGRANGIAN_INPUT": ""}, "PS_LAGRANGIAN_INPUT= forces the snapshot's own positions"),
        ({"PS_LAGRANGIAN_INPUT": str(TMP / "elsewhere.hdf5")}, "a PS_LAGRANGIAN_INPUT that is not there")):
    same("ps", {**D, **env}, ["-s", "HASIC", "-g", "16", "99"], label)
same("ps", D, ["-s", "NOIC", "99"], "no Lagrangian positions anywhere: skipped", rc=1, must=["has no initial positions"])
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
# '--dry-run' is DRY_RUN=1 (real runs are run_scripts_check.sh's)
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


# The scripts are wrappers of lamina run: they hand their arguments over untouched ('--': an argument spelled like one
# of lamina run's own options is still the driver's), so a script prints what 'lamina run <driver> --as <script>'
# prints; with no lamina at LAMINA_BIN they stop with exit 2 and say so
def sh(argv):
    """argv to start a bash script with: as it is, or behind MSYS2's bash on Windows (no #! there; a bare 'bash' would
    be System32's WSL launcher)"""
    if sys.platform == "win32" and str(argv[0]).endswith(".sh"):
        return [shutil.which("bash") or "bash", str(argv[0]).replace("\\", "/"), *argv[1:]]
    return list(argv)


def t_hand_over():
    if not LAMINA.is_file():
        raise Skip("not built")
    env = {k: v for k, v in os.environ.items() if k not in KNOBS}
    env.update({"LAMINA_DATA_ROOT": str(ROOT), "DRY_RUN": "1"})
    for script, driver in (("scripts/run_ps_dtfe.sh", "ps"), ("scripts/run_dtfe.sh", "dtfe")):
        for args in (["-s", "HASIC", "-g", "16", "99"], ["-s", "HASIC", "--dry-run", "99"], ["--as", "x", "99"],
                     ["-s", "HASIC", "--", "99"], ["--help"]):
            got = []
            for cmd, extra in ((sh([script, *args]), {"LAMINA_BIN": str(LAMINA)}),
                               ([str(LAMINA), "run", driver, "--as", script, "--", *args], {})):
                p = subprocess.run(cmd, cwd=REPO, env={**env, **extra}, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, timeout=120)
                got.append((p.returncode, p.stdout.decode("utf-8", "replace")))
            assert got[0] == got[1] and "Error: no lamina" not in got[0][1], f"{script} {args}: {got}"
    for script in ("scripts/run_ps_dtfe.sh", "scripts/run_dtfe.sh", "scripts/run_ps_pipeline.sh"):
        p = subprocess.run(sh([script, "99"]), cwd=REPO, env={**env, "LAMINA_BIN": str(TMP / "none")},
                           capture_output=True, text=True, timeout=60)
        assert p.returncode == 2 and "no lamina at" in p.stderr and not p.stdout, (script, p.returncode, p.stderr)
    # a lamina that is not this one: the arguments arrive untouched, with LAMINA_REPO naming this checkout
    if sys.platform == "win32":
        return   # (MSYS2's bash names the checkout /d/...: the wrappers' own hand-over is checked on Linux and macOS)
    fake = TMP / "fake_lamina"
    fake.write_text('#!/bin/sh\necho "handed over: $* (repo $LAMINA_REPO)"\n')
    fake.chmod(0o755)
    for script, driver in (("scripts/run_ps_dtfe.sh", "ps"), ("scripts/run_dtfe.sh", "dtfe"),
                           ("scripts/run_ps_pipeline.sh", "pipeline")):
        p = subprocess.run([script, "--version", "-x", "a b"], cwd=REPO, env={**env, "LAMINA_BIN": str(fake)},
                           capture_output=True, text=True, timeout=60)
        want = f"handed over: run {driver} --as {script} -- --version -x a b (repo {REPO})"
        assert p.returncode == 0 and p.stdout.strip() == want, (script, p.returncode, p.stdout, p.stderr)


check("the scripts are wrappers: lamina run gets their arguments untouched; no lamina: exit 2", t_hand_over)
note = GOLDEN.save()
if note:
    print(f"  ({note})")
raise SystemExit(summary())
