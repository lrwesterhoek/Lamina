#!/usr/bin/env python3
"""'lamina run pipeline' does what the bash pipeline scripts/run_ps_pipeline.sh did: each case runs 'lamina run
pipeline --as <the script>' and compares everything it prints (stdout and stderr in one stream, in order) and the exit
status with tests/golden/lamina_pipeline.json, recorded while the bash steps still printed the same bytes
(tests/_golden.py; LAMINA_GOLDEN_UPDATE=1 records a deliberate change). The cases are dry runs (DRY_RUN=1) over the
knobs (SIMS and its 'all' discovery, SNAPS, the plane's geometry and PLANE_WINDOW, the deposit rule, FORCE, PTS_VEL_GRAD, FIELDS), the refusals,
and the resume test of a simulation whose plane exists: a slice missing, newer than its inputs, of another plane size,
without its run log, with an older run log, with the same or other settings (the 'was:'/'now:' lines in the locale's
order), a run_ps_dtfe.sh dry run that fails, a plane of another geometry and one 'lamina plane' cannot compare.
It asks run_ps_dtfe.sh (DRY_RUN=1) for the planned commands. Real runs: tests/run_scripts_check.sh (sections G, P
and U run the pipeline).
Usage:  python3 tests/py_lamina_pipeline_test.py      (exit 0 = pass; ./lamina and ./PS-DTFE are built)"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _golden import Golden
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_pipeline_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
ROOT = TMP / "data root (x)"
SCRIPT = "scripts/run_ps_pipeline.sh"

# every knob the pipeline and run_ps_dtfe.sh read: cleared, so the caller's environment never leaks into a case
KNOBS = """LAMINA_DATA_ROOT LAMINA_SIM GRID_SIZE PADDING SPACE_CHECK PARTITION MAX_CONCURRENT SUBSAMPLES THREADS SCRATCH_DIR PARTICLE_STORE
SAMPLE_POINTS PTS_VEL_GRAD PS_MERGE LAMINA_RESUME AUTO_TUNE_REPORT PS_VERTEX_MASS PS_CAUSTICS PS_CAUSTIC_CUSPS
PS_MASS_FLUX PS_STREAM_AVERAGE PS_STREAM_TWINS PS_DENSITY_WEIGHTED MEAN_FIELD_GRIDS MEAN_FIELD_EXTRA TNG_FIELDS EXPLORE_TABLES COARSE_GRIDS BRICK_GRIDS VOIDS TESSELLATION_CACHE LAMINA_EXACT_AVERAGE FACE_GRADIENT
PARALLEL_TRIANGULATION PS_LAGRANGIAN_PADDING PS_LAGRANGIAN_INPUT PS_ELEMENTS PS_SMOOTH_SITES PS_STARTS_AS_GIVEN OUTPUT_PREFIX DRY_RUN FIELDS SCALAR_DATASET
LAMINA_PRECISION LAMINA_RUN_MODE OMP_NUM_THREADS CLICOLOR_FORCE SLURM_JOB_ID PBS_JOBID LAMINA_REPO
LAMINA_BIN SIMS SNAPS NU AXIS CENTER PLANES THICKNESS SUPERSAMPLE PLANE_WINDOW FORCE PYTHON""".split()


def snapshot(path):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_group("Header").attrs["BoxSize"] = 25000.0
        g = f.create_group("PartType1")
        g.create_dataset("Coordinates", data=np.zeros((4, 3), dtype=np.float32))
        g.create_dataset("InitialCoordinates", data=np.zeros((4, 3), dtype=np.float32))


# the data: flat simulations, one per family (found by SIMS=all one level down), one with no snapshot, and PL, whose
# plane exists (8 x 8 pixels along z) for the resume cases
for sim, snaps in (("HASIC", (99, 7)), ("FAM/FAM-1-Dark", (99, 50)), ("PL", (99, 50)), ("ZED", (99,))):
    for n in snaps:
        snapshot(ROOT / sim / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5")
(ROOT / "EMPTY" / "snapdir_099").mkdir(parents=True)
(ROOT / ".hidden" / "snapdir_099").mkdir(parents=True)
snapshot(ROOT / ".hidden" / "snapdir_099" / "combined_099.hdf5")
EMPTY_ROOT = TMP / "empty root"
EMPTY_ROOT.mkdir()
PL = ROOT / "PL"
PLANE = PL / "hires_plane_z8"


def make_plane(center=None):
    for ext in (".bin", ".json"):
        (PL / f"hires_plane_z8{ext}").unlink(missing_ok=True)
    cmd = [str(LAMINA), "plane", "--combined", str(PL / "snapdir_099" / "combined_099.hdf5"), "--axis", "z", "--nu",
           "8", "--planes", "1", "--thickness", "2", "--supersample", "1", "-o", str(PLANE)]
    if center is not None:
        cmd += ["--center", str(center)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def slice_files(snaps=(99, 50), points=64, velgrad=True, when=1893456000):  # 2030-01-01: newer than every input
    for n in snaps:
        sd = PL / f"snapdir_{n:03d}"
        for name, size in (("ps_output.pts_den", points * 8), ("ps_output.pts_velGrad", points * 72)):
            p = sd / name
            p.unlink(missing_ok=True)
            if name.endswith("velGrad") and not velgrad:
                continue
            p.write_bytes(b"\0" * size)
            os.utime(p, (when, when))


HEADER = "\t run mode               : balanced (the stand-in)\n"


def run_log(n, command, header=HEADER, extra=""):
    (PL / f"snapdir_{n:03d}" / "ps_output.runlog").write_text(f"{header}RUNNING: {command}\n{extra}")


def no_logs():
    for n in (99, 50):
        (PL / f"snapdir_{n:03d}" / "ps_output.runlog").unlink(missing_ok=True)


def exact_cmd(n, grid=16, fields="density_a velocity_a gradient_a divergence_a shear_a vorticity_a", more=""):
    sd = PL / f"snapdir_{n:03d}"
    return (f"./PS-DTFE {sd}/combined_{n:03d}.hdf5 {sd}/ps_output --grid {grid} --padding 50 --periodic --ps-merge "
            f"index-order --input-format 105 --mpc-unit 1000 --field {fields} --exact --ps-vertex-mass "
            f"--ps-caustics --sample-points {PLANE}.bin --pts-vel-grad{more}")


GOLDEN = Golden(REPO / "tests" / "golden" / "lamina_pipeline.json",
                [(TMP, "<TMP>"), (REPO, "<REPO>"), (sys.executable, "<PYTHON>")])


def run_lamina(env, args=(), cwd=REPO, script=SCRIPT):
    base = {k: v for k, v in os.environ.items() if k not in KNOBS}
    base.update({"LAMINA_DATA_ROOT": str(ROOT), "PYTHON": sys.executable, "NU": "8", "GRID_SIZE": "16",
                 "LAMINA_BIN": str(LAMINA), "LC_ALL": "C"})
    # LC_ALL=C: the golden's collation (sorted lists) and quoting (printf %q of a non-ASCII name) on every machine
    base.update(env)
    base = {k: v for k, v in base.items() if v is not None}
    p = subprocess.run([str(LAMINA), "run", "pipeline", "--as", script, "--", *args], cwd=cwd, env=base,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def same(env, label, rc=None, args=(), must=(), prep=None, cwd=REPO, script=SCRIPT):
    def fn():
        if not LAMINA.is_file():
            raise Skip(f"{LAMINA} is not built (make lamina)")
        if prep:
            prep()
        lrc, lout = run_lamina(env, args, cwd, script)
        GOLDEN.compare(f"pipeline: {label}", lrc, lout)
        if rc is not None:
            assert lrc == rc, f"exit {lrc}, expected {rc}:\n{lout[-1500:]}"
        for m in must:
            assert m in lout, f"{m!r} not printed:\n{lout[-2500:]}"
    check(f"pipeline: {label}", fn)


D = {"DRY_RUN": "1"}
# the arguments and the refusals
same(D, "--help prints the header", rc=0, args=["--help"], must=["COMPUTE ONLY"])
same(D, "-h", rc=0, args=["-h", "x"])
same(D, "--version", rc=0, args=["--version"])
same(D, "an argument is refused", rc=2, args=["bogus"])
same({**D, "SIMS": "HASIC"}, "an empty first argument is no argument", rc=0, args=[""])
same({**D, "SIMS": "HASIC", "LAMINA_DATA_ROOT": None}, "no data folder", rc=2)
same(D, "no SIMS", rc=2)
same({**D, "SIMS": "HASIC", "PS_MERGE": "sideways"}, "PS_MERGE refused", rc=2)
same({**D, "SIMS": "HASIC", "TNG_FIELDS": "gas"}, "an unknown TNG_FIELDS refused", rc=2)
same({**D, "SIMS": "HASIC", "PLANE_WINDOW": "0 10 0"}, "PLANE_WINDOW with three numbers", rc=2)
same({**D, "SIMS": "HASIC", "PLANE_WINDOW": "0 10 0 10 4"}, "PLANE_WINDOW with five numbers", rc=2)
same({**D, "SIMS": "HASIC", "PLANE_WINDOW": " 0  10\t0 10 "}, "PLANE_WINDOW, blanks around the numbers", rc=0)
same({**D, "SIMS": "HASIC", "PLANE_WINDOW": "0 10\n0 10"}, "PLANE_WINDOW over two lines", rc=2)
# discovery and the plan (no plane yet: every snapshot is computed)
same({**D, "SIMS": "all"}, "SIMS=all: flat and per-family simulations, hidden ones not", rc=0,
     must=["Simulations: ", "FAM-1-Dark", "== HASIC: snapshots 7 99"])
same({**D, "SIMS": "FAM-1-Dark HASIC"}, "two simulations, the family layout", rc=0)
same({**D, "SIMS": "HASIC\tFAM-1-Dark"}, "SIMS split at a tab", rc=0)
same({**D, "SIMS": "all", "SNAPS": "50"}, "SNAPS=50", rc=0)
same({**D, "SIMS": "all", "SNAPS": "007 99"}, "SNAPS with a leading zero", rc=0)
same({**D, "SIMS": "all", "SNAPS": "12"}, "SNAPS matching nothing", rc=1)
same({**D, "SIMS": "HASIC", "NU": "0"}, "NU=0: the grids alone, no slice", rc=0)
same({**D, "SIMS": "TYPO"}, "a simulation with no snapshots", rc=1)
same({**D, "SIMS": "TYPO HASIC"}, "one simulation of two missing", rc=0)
same({**D, "SIMS": "EMPTY"}, "a snapdir without its combined file", rc=1)
same({**D, "SIMS": "all", "LAMINA_DATA_ROOT": str(EMPTY_ROOT)}, "SIMS=all under an empty root", rc=1)
same({**D, "SIMS": "all", "LAMINA_DATA_ROOT": str(TMP / "unmounted")}, "a data root that does not exist", rc=1)
same({**D, "SIMS": "  "}, "SIMS of blanks", rc=1)
# the slice line's knobs
for env, label in (({"LAMINA_EXACT_AVERAGE": "0"}, "the sampled deposit"),
                   ({"LAMINA_EXACT_AVERAGE": "auto", "SUBSAMPLES": "2"}, "LAMINA_EXACT_AVERAGE=auto with SUBSAMPLES"),
                   ({"LAMINA_EXACT_AVERAGE": "yes", "SUBSAMPLES": "2"}, "LAMINA_EXACT_AVERAGE=yes, SUBSAMPLES ignored"),
                   ({"SUBSAMPLES": "3"}, "SUBSAMPLES alone"),
                   ({"LAMINA_RUN_MODE": "gentle"}, "LAMINA_RUN_MODE as given"),
                   ({"PTS_VEL_GRAD": "no", "FORCE": "yes"}, "switch spellings"),
                   ({"CENTER": "5", "PLANES": "4", "THICKNESS": "3", "SUPERSAMPLE": "2", "AXIS": "x"},
                    "the plane's geometry"),
                   ({"PLANES": "1", "THICKNESS": "9"}, "one plane: no thickness shown"),
                   ({"FIELDS": "density_a vorticity_a", "GRID_SIZE": "24"}, "FIELDS and GRID_SIZE handed on"),
                   ({"GRID_SIZE": ""}, "an empty GRID_SIZE: 512"),
                   ({"OUTPUT_PREFIX": "ps_alt"}, "another prefix")):
    same({**D, "SIMS": "HASIC", **env}, label, rc=0)


# the resume test on PL (its plane exists); each case prepares the files first
def base_state():
    make_plane()
    no_logs()
    slice_files()


same({**D, "SIMS": "PL"}, "plane reused; slices up to date by file times, no run logs", rc=0, prep=base_state,
     must=["-- reusing", "(no ps_output.runlog)"])


def same_logs():
    base_state()
    for n in (99, 50):
        run_log(n, exact_cmd(n))


same({**D, "SIMS": "PL"}, "the same settings: up to date", rc=0, prep=same_logs,
     must=["up to date (same settings)", "all snapshots up to date"])
same({**D, "SIMS": "PL", "TNG_FIELDS": "gas_density, tng_potential"}, "... which still get TNG's own fields", rc=0, prep=same_logs,
     must=["lamina tng-fields", "snapdir_050/ps_output --fields tng_potential,gas_density", "snapdir_099/ps_output --fields"])
same({**D, "SIMS": "PL", "GRID_SIZE": "24", "TNG_FIELDS": "all"}, "... those computed not from here", rc=0, prep=same_logs)
same({**D, "SIMS": "PL", "GRID_SIZE": "24"}, "another grid: was/now", rc=0, prep=same_logs,
     must=["was: --grid 16", "now: --grid 24"])
same({**D, "SIMS": "PL", "PS_CAUSTICS": "0", "PS_VERTEX_MASS": "0", "FIELDS": "density_a vorticity_a"},
     "flags switched off and a field more", rc=0, prep=same_logs, must=["was: --ps-caustics"])
same({**D, "SIMS": "PL", "FIELDS": "density_a"}, "fewer fields: up to date", rc=0, prep=same_logs)


def four_field_logs():          # grids made before the gradient and vorticity joined the default FIELDS (17 Dec)
    base_state()
    for n in (99, 50):
        run_log(n, exact_cmd(n, fields="density_a velocity_a divergence_a shear_a"))


def padded_logs():              # the padding changes no value of a finished grid
    base_state()
    for n in (99, 50):
        run_log(n, exact_cmd(n, more=" --ps-lagrangian-padding 8").replace(" --padding 50", " --padding 30"))


same({**D, "SIMS": "PL"}, "grids of other paddings: up to date", rc=0, prep=padded_logs,
     must=["up to date (same settings)", "all snapshots up to date"])
same({**D, "SIMS": "PL"}, "grids without the gradient and vorticity: up to date", rc=0, prep=four_field_logs,
     must=["up to date (same settings)", "all snapshots up to date"])
same({**D, "SIMS": "PL", "FIELDS": "density_a dispersion_a"}, "... but a field missing that the mean field does not "
     "make: recomputed", rc=0, prep=four_field_logs, must=["settings differ"])
same({**D, "SIMS": "PL", "LAMINA_EXACT_AVERAGE": "0", "SUBSAMPLES": "4"}, "the sampled deposit against exact grids",
     rc=0, prep=same_logs)
same({**D, "SIMS": "PL", "LAMINA_RUN_MODE": "gentle"}, "the run mode alone: up to date", rc=0, prep=same_logs)
same({**D, "SIMS": "PL", "FORCE": "1"}, "FORCE=1 recomputes", rc=0, prep=same_logs)
same({**D, "SIMS": "PL", "SNAPS": "50"}, "SNAPS on an up-to-date simulation", rc=0, prep=same_logs)


def sampled_logs():
    base_state()
    for n in (99, 50):
        cmd = exact_cmd(n).replace(" --exact", "") + " --subsamples 2"
        run_log(n, cmd, extra="\t avg sub-samples (nSub) : 3\n")


same({**D, "SIMS": "PL", "LAMINA_EXACT_AVERAGE": "0", "SUBSAMPLES": "3"}, "a sampled log: its header count is compared",
     rc=0, prep=sampled_logs)
same({**D, "SIMS": "PL", "LAMINA_EXACT_AVERAGE": "0", "SUBSAMPLES": "2"}, "a sampled log, another count", rc=0,
     prep=sampled_logs, must=["was: --subsamples 3", "now: --subsamples 2"])


def odd_logs():
    base_state()
    run_log(99, exact_cmd(99, more=" --ps-no-mass-flux --scalar-dataset Potential --ps-volume-weighted"))
    run_log(50, exact_cmd(50), header="old header without the mode line\n")


same({**D, "SIMS": "PL"}, "no-mass-flux grids against a plain want; an older log", rc=0, prep=odd_logs,
     must=["of an older version"])
same({**D, "SIMS": "PL", "PS_MASS_FLUX": "0", "SCALAR_DATASET": "Potential"},
     "the same no-mass-flux and dataset", rc=0, prep=odd_logs)


def other_size():
    same_logs()
    slice_files(snaps=(99,), points=256)


same({**D, "SIMS": "PL"}, "a slice of another plane size", rc=0, prep=other_size,
     must=["holds 256 points, the slice 64"])


def no_velgrad():
    same_logs()
    slice_files(snaps=(50,), velgrad=False)


same({**D, "SIMS": "PL"}, "a slice without its velocity gradient", rc=0, prep=no_velgrad)
same({**D, "SIMS": "PL", "PTS_VEL_GRAD": "0"}, "... not needed with PTS_VEL_GRAD=0", rc=0, prep=no_velgrad)


def stale():
    same_logs()
    slice_files(snaps=(99,), when=946684800)  # 2000: older than the inputs


same({**D, "SIMS": "PL"}, "a slice older than its inputs", rc=0, prep=stale)
same({**D, "SIMS": "PL", "LAMINA_PRECISION": "triple"}, "run_ps_dtfe.sh's dry run fails: up to date by file times",
     rc=0, prep=same_logs, must=["settings not compared"])
same({**D, "SIMS": "PL", "CENTER": "3"}, "a plane of another geometry is regenerated", rc=0, prep=same_logs,
     must=["has other settings, making it again", "+ rm -f"])


def json_only():
    same_logs()
    shutil.copy(PL / "hires_plane_z8.json", PL / "hires_plane_zx8.json")


same({**D, "SIMS": "PL", "NU": "x8"}, "a plane 'lamina plane' cannot compare: kept, the simulation skipped", rc=1,
     prep=json_only, must=["the existing slice cannot be read"])


def json_bad():
    same_logs()
    (PL / "hires_plane_z8.json").write_text("{ not json")


same({**D, "SIMS": "PL"}, "an unreadable plane sidecar: regenerated", rc=0, prep=json_bad)


def sidecar_keys():
    same_logs()
    import json
    s = json.loads((PL / "hires_plane_z8.json").read_text())
    del s["supersample"]
    s["planes"] = "1"
    s["nu"] = 8.0
    (PL / "hires_plane_z8.json").write_text(json.dumps(s))
    os.utime(PL / "hires_plane_z8.json", (0, 0))


same({**D, "SIMS": "PL"}, "a sidecar without 'supersample', with a string and a float", rc=0, prep=sidecar_keys)


def sidecar_no_nv():
    same_logs()
    import json
    s = json.loads((PL / "hires_plane_z8.json").read_text())
    del s["nv"]
    (PL / "hires_plane_z8.json").write_text(json.dumps(s))


same({**D, "SIMS": "PL"}, "a sidecar without 'nv': the plane file's own count", rc=0, prep=sidecar_no_nv)
# a relative script path from another folder (SCRIPT_DIR is its absolute folder)
same({**D, "SIMS": "HASIC"}, "the script named relatively from another folder", rc=0, cwd=REPO / "tests",
     script="../" + SCRIPT)

note = GOLDEN.save()
if note:
    print(f"  ({note})")
raise SystemExit(summary())
