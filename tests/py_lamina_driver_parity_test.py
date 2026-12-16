#!/usr/bin/env python3
"""Rewrite R4 step 5: the batch drivers run for real, the bash steps (LAMINA_RUN=0) against 'lamina run' (LAMINA_RUN=1),
with the REAL ./DTFE and ./PS-DTFE on a tiny multi-stream snapshot (tests/generate_ps_test_data.py --crossed-waves,
24^3 particles, InitialCoordinates in the snapshot). Each side runs in the SAME folder (moved aside after), so paths,
lock and checkpoint names agree. Checked per run:
  * the same files in the snapshot folder, every grid byte for byte, the void catalogue equal but for its 'created'
    and 'grid_stamp' attributes;
  * the driver's own lines (stdout before the binary's RUN CONFIGURATION block and after its SUMMARY block, the
    'Wall time' figure aside) and the run log's RUNNING line identical; the exit codes equal;
  * a second run on the same folder: the same files moved to <prefix>.superseded/;
  * run_dtfe.sh, run_ps_dtfe.sh (forced 2 2 2 split) and run_ps_pipeline.sh (an image plane point-evaluated).
The binaries' own log text (timings, thread counts, checkpoint counts) is not compared: it differs between any two runs.
Usage:  python3 tests/py_lamina_driver_parity_test.py   (needs make DTFE PS-DTFE lamina; exit 0 = pass)"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_parity_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
SIM = "PAR-1-Dark"
ROOT = TMP / "root"                       # every run's data root: the same path on both sides
SNAP = "099"
WALL = re.compile(r"Wall time: \d+ min \d+ s")
STAMP = re.compile(r"\.superseded/\d{4}-\d\d-\d\d_\d{6}")      # the superseded folder's time
# TIME_WRAP's report (config.sh time_wrap_resolve), whose figures differ between any two runs: BSD/macOS
# 'time -l' ('  1.23 real  0.50 user  0.10 sys', '  123456  maximum resident set size'), GNU 'time -v'
# ('\tMaximum resident set size (kbytes): 12345'), and the drivers' 'Peak memory: ...' line read from it
TIME_BSD = re.compile(r"^\s*[\d.]+ real\s+[\d.]+ user\s+[\d.]+ sys\s*$")
TIME_BSD_COUNT = re.compile(r"^\s*\d+(\s+[a-z][a-z ()]*)$")          # right-aligned: the indent varies too
TIME_GNU = re.compile(r"^(\t[A-Z][^:]*(?:\([^)]*\))?[^:]*): .*$")
PEAK = re.compile(r"Peak memory: [\d.]+ GB(?: footprint, [\d.]+ GB resident| resident)")
BUDGET = re.compile(r"auto-tune budget [\d.]+ GB")


def time_free(ln):
    """A driver line with TIME_WRAP's figures blanked (the wall-clock time, memory, context switches)."""
    if TIME_BSD.match(ln):
        return "<time>"
    ln = TIME_BSD_COUNT.sub(r"<n>\1", ln)
    ln = TIME_GNU.sub(r"\1: <v>", ln)
    return BUDGET.sub("auto-tune budget <b> GB", PEAK.sub("Peak memory: <m>", ln))


def need_binaries():
    for b in (LAMINA, REPO / "DTFE", REPO / "PS-DTFE"):
        if not b.is_file():
            raise Skip(f"{b} is not built")


def make_input():
    d = TMP / "input"
    if not d.exists():
        d.mkdir()
        subprocess.run([sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out",
                        str(d / f"combined_{SNAP}.hdf5"), "--n", "24", "--box", "40000", "--crossed-waves", "--seed",
                        "3"], check=True, capture_output=True)
    return d / f"combined_{SNAP}.hdf5"


def fresh_root():
    shutil.rmtree(ROOT, ignore_errors=True)
    snapdir = ROOT / SIM / f"snapdir_{SNAP}"
    snapdir.mkdir(parents=True)
    shutil.copy2(make_input(), snapdir / f"combined_{SNAP}.hdf5")
    return snapdir


def run(argv, side, env, repeat=1):
    """Run argv 'repeat' times in ROOT with LAMINA_RUN=side; returns [(exit code, stdout+stderr)] and moves ROOT to
    TMP/<side-name>."""
    e = {k: v for k, v in os.environ.items() if not k.startswith(("DTFE_", "LAMINA_"))}
    e.update({"LAMINA_DATA_ROOT": str(ROOT), "LAMINA_RUN": side, "LAMINA_BIN": str(LAMINA), "THREADS": "2",
              "OMP_NUM_THREADS": "2", "SPACE_CHECK": "0", "PYTHON": sys.executable})
    e.update(env)
    out = []
    for _ in range(repeat):
        p = subprocess.run(argv, cwd=REPO, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
        out.append((p.returncode, p.stdout.decode("utf-8", "replace")))
    dest = TMP / ("bash" if side == "0" else "lamina")
    shutil.rmtree(dest, ignore_errors=True)
    ROOT.rename(dest)
    return out, dest


def driver_lines(text):
    """The driver's own lines of a run's output: everything outside the binaries' RUN CONFIGURATION .. SUMMARY
    blocks (their RUNNING line kept), 'Wall time' and TIME_WRAP's figures blanked (time_free)."""
    keep, state = [], "driver"
    for ln in text.splitlines():
        if state == "driver" and "RUN CONFIGURATION" in ln and ln.startswith("="):
            state = "binary"
        elif state == "binary":
            if ln.startswith("RUNNING:"):
                keep.append(ln)
            elif ln.startswith("=") and "SUMMARY" in ln:
                state = "summary"
        elif state == "summary":
            if ln.strip() and set(ln.strip()) == {"="}:
                state = "driver"
                keep.append("<binary>")
        else:
            keep.append(time_free(STAMP.sub(".superseded/<time>", WALL.sub("Wall time: <t>", ln))))
    return keep


def h5_equal(a, b, skip_attrs=("created", "grid_stamp")):
    import h5py
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        def walk(ga, gb, path):
            assert sorted(ga.keys()) == sorted(gb.keys()), (path, sorted(ga.keys()), sorted(gb.keys()))
            ka = {k for k in ga.attrs if k not in skip_attrs}
            assert ka == {k for k in gb.attrs if k not in skip_attrs}, path
            for k in ka:
                va, vb = np.asarray(ga.attrs[k]), np.asarray(gb.attrs[k])
                assert va.shape == vb.shape and (va == vb).all() or (va.dtype.kind == "f" and np.array_equal(va, vb, equal_nan=True)), (path, k)
            for k in ga:
                if isinstance(ga[k], h5py.Group):
                    walk(ga[k], gb[k], f"{path}/{k}")
                else:
                    x, y = ga[k][()], gb[k][()]
                    ok = np.array_equal(x, y, equal_nan=True) if np.asarray(x).dtype.kind == "f" else np.array_equal(x, y)
                    assert ok, f"{path}/{k}"
        walk(fa, fb, "")


def compare_trees(bash, lam, label):
    """Every file under the two moved roots: the same names, grids byte for byte, .h5 tables equal (provenance
    attributes aside), run logs' RUNNING lines equal."""
    def files(top):
        return {STAMP.sub(".superseded/<time>", str(p.relative_to(top))): p for p in top.rglob("*") if p.is_file()}
    fb, fl = files(bash), files(lam)
    assert sorted(fb) == sorted(fl), (label, sorted(set(fb) ^ set(fl)))
    n_grids = 0
    for rel in sorted(fb):
        a, b = fb[rel], fl[rel]
        if rel.endswith(".h5"):
            h5_equal(a, b)
        elif rel.endswith((".runlog", ".runlog.failed")):
            ra = [ln for ln in a.read_text(errors="replace").splitlines() if ln.startswith("RUNNING:")]
            rb = [ln for ln in b.read_text(errors="replace").splitlines() if ln.startswith("RUNNING:")]
            assert ra == rb and ra, (label, rel, ra, rb)
        elif rel.endswith(".json") or rel.endswith(".txt"):
            assert a.read_bytes() == b.read_bytes(), (label, rel)
        else:
            assert a.read_bytes() == b.read_bytes(), (label, rel, "differs")
            n_grids += 1
    return n_grids


def compare_outputs(out_b, out_l, label):
    for i, ((rb, tb), (rl, tl)) in enumerate(zip(out_b, out_l)):
        assert rb == rl, (label, i, rb, rl, tb[-1500:], tl[-1500:])
        db, dl = driver_lines(tb), driver_lines(tl)
        if db != dl:
            import difflib
            raise AssertionError(f"{label}, run {i + 1}: the driver's lines differ\n" + "\n".join(
                difflib.unified_diff(db, dl, "bash", "lamina", lineterm="", n=1)))
        assert rb == 0, (label, i, tb[-2000:])


def both(argv, env, label, repeat=2, min_grids=4):
    need_binaries()
    fresh_root()
    out_b, bash = run(argv, "0", env, repeat)
    fresh_root()
    out_l, lam = run(argv, "1", env, repeat)
    compare_outputs(out_b, out_l, label)
    n = compare_trees(bash, lam, label)
    assert n >= min_grids, (label, n)
    if repeat > 1:                     # the rerun superseded the first run's files
        sup = list((bash / SIM / f"snapdir_{SNAP}").glob("*.superseded"))
        assert sup and any(sup[0].iterdir()), (label, "no superseded files")


def t_dtfe():
    both([str(REPO / "scripts" / "run_dtfe.sh"), "-s", SIM, "-g", "16", SNAP], {}, "run_dtfe.sh")


def t_ps():
    both([str(REPO / "scripts" / "run_ps_dtfe.sh"), "-s", SIM, "-g", "16", SNAP], {"PARTITION": "2 2 2"},
         "run_ps_dtfe.sh, a 2 2 2 split")


def t_pipeline():
    both([str(REPO / "scripts" / "run_ps_pipeline.sh")],
         {"SIMS": SIM, "SNAPS": SNAP, "GRID_SIZE": "16", "NU": "24", "FORCE": "1"}, "run_ps_pipeline.sh", repeat=1)


check("run_dtfe.sh for real: bash steps == lamina run dtfe (grids, catalogue, driver lines, supersede)", t_dtfe)
check("run_ps_dtfe.sh for real: bash steps == lamina run ps (grids, catalogue, driver lines, supersede)", t_ps)
check("run_ps_pipeline.sh for real: bash steps == lamina run pipeline (grids, plane, point values)", t_pipeline)
raise SystemExit(summary())
