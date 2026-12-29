#!/usr/bin/env python3
"""Rewrite R4 step 5: the batch drivers run for real through 'lamina run' (the scripts are its thin wrappers), with
the REAL ./DTFE and ./PS-DTFE (on the CPU) on a tiny multi-stream snapshot (tests/generate_ps_test_data.py
--crossed-waves, 24^3 particles, InitialCoordinates in the snapshot), against what the bash drivers did: their runs
were compared with lamina's byte for byte until the bash steps were retired, and what both did then is
tests/golden/lamina_driver_runs.json (tests/_golden.py; LAMINA_GOLDEN_UPDATE=1 records a deliberate change). Per case:
  * the driver's own lines (stdout before the binary's RUN CONFIGURATION block and after its SUMMARY block, the
    'Wall time' and TIME_WRAP figures aside) and the exit codes;
  * every file in the snapshot folder: its name, a grid's size, an .h5 table's datasets and shapes, a run log's
    RUNNING line, an output's manifest (its times aside);
  * a second run on the same folder with FORCE=1: the first run's files moved to <prefix>.superseded/;
  * a third run without it: the snapshot is up to date (its manifest records this very run), nothing is run again;
  * run_dtfe.sh, run_ps_dtfe.sh (forced 2 2 2 split) and run_ps_pipeline.sh (an image plane point-evaluated).
The binaries' own log text (timings, thread counts, checkpoint counts) is not compared: it differs between any two
runs; nor are the grids' bytes (the last bits of a float may differ between machines).
Usage:  python3 tests/py_lamina_driver_parity_test.py   (needs make DTFE PS-DTFE lamina; exit 0 = pass)"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from _golden import Golden
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_parity_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
SIM = "PAR-1-Dark"
ROOT = TMP / "root"                       # every run's data root: the same path on both sides
SNAP = "099"
GOLDEN = Golden(REPO / "tests" / "golden" / "lamina_driver_runs.json",
                [(TMP, "<TMP>"), (REPO, "<REPO>"), (sys.executable, "<PYTHON>")])
VOID_COUNTS = re.compile(r"\b\d+ (minima|resolved|potential maxima|velocity_divergence maxima|single_stream regions)")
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
    """A driver line with the figures of a machine blanked (the auto-tuner's budget); None for TIME_WRAP's report and
    the peak memory read from it, whose lines differ between macOS ('time -l') and Linux ('time -v')."""
    if TIME_BSD.match(ln) or TIME_BSD_COUNT.match(ln) or TIME_GNU.match(ln) or PEAK.search(ln):
        return None
    return BUDGET.sub("auto-tune budget <b> GB", ln)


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


def driver_env(env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("DTFE_", "LAMINA_")) or k.startswith("LAMINA_SWEEP_ONLY")}
    e.update({"LAMINA_DATA_ROOT": str(ROOT), "LAMINA_BIN": str(LAMINA), "THREADS": "2", "OMP_NUM_THREADS": "2",
              "LAMINA_CACHE_DIR": os.environ["LAMINA_CACHE_DIR"], "SPACE_CHECK": "0", "PYTHON": sys.executable, "LC_ALL": "C",
              "KEEP_TESSELLATION": "0"})   # (kept or not by the disk's free space: the same everywhere)
    e.update(env)
    return e


def sh(argv):
    """argv to start a bash script with: as it is, or behind 'bash' on Windows (no #! there)"""
    if sys.platform == "win32" and str(argv[0]).endswith(".sh"):
        return [shutil.which("bash") or "bash", str(argv[0]).replace("\\", "/"), *argv[1:]]
    return list(argv)


def run(argv, env, extra=({},)):
    """Run argv in ROOT once per entry of 'extra' (that run's own additions to env); returns [(exit code,
    stdout+stderr)] and moves ROOT to TMP/lamina."""
    e = driver_env(env)
    out = []
    for x in extra:
        p = subprocess.run(sh(argv), cwd=REPO, env={**e, **x}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=900)
        out.append((p.returncode, p.stdout.decode("utf-8", "replace")))
    dest = TMP / "lamina"
    shutil.rmtree(dest, ignore_errors=True)
    ROOT.rename(dest)
    return out, dest


def driver_lines(text):
    """The driver's own lines of a run's output: everything outside the binaries' RUN CONFIGURATION .. SUMMARY
    blocks (their RUNNING line kept), 'Wall time' blanked, TIME_WRAP's report left out (time_free)."""
    keep, state = [], "driver"
    for ln in text.splitlines():
        if state == "driver" and "RUN CONFIGURATION" in ln and ln.startswith("="):
            state = "binary"
        elif state == "driver" and ln.startswith("RUNNING:"):      # (the short log has no such banner)
            keep.append(ln)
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
            kept = time_free(STAMP.sub(".superseded/<time>", WALL.sub("Wall time: <t>", ln)))
            if kept is not None:          # the catalogue's counts (they can move with a grid's last bits)
                kept = VOID_COUNTS.sub(r"<n> \1", kept)
            if kept is not None:
                keep.append(kept)
    return keep


def h5_view(path):
    """An .h5 table's groups and datasets with their dtypes (not their lengths, values or attributes: how many voids
    a catalogue holds can move with the last bits of the grid on another machine)."""
    import h5py
    rows = []
    with h5py.File(path, "r") as f:
        f.visititems(lambda name, obj: rows.append(
            f"{name} {obj.dtype}" if isinstance(obj, h5py.Dataset) else f"{name}/"))
    return "; ".join(sorted(rows))


def manifest_view(path):
    """An output's manifest without its times (file mtimes, when the run finished), the binary's size (a build of
    this machine's) and the run's input stamps but their names (an HDF5 file's size can differ between h5py
    versions)."""
    def strip(v):
        if isinstance(v, dict):
            return {k: sorted(x) if k == "inputs" else strip(x) for k, x in v.items()
                    if k not in ("finished", "mtime_ns") and not (k == "size" and "path" in v)}
        return [strip(x) for x in v] if isinstance(v, list) else v
    return strip(json.loads(path.read_text()))


def tree_lines(top):
    """Every file under the moved root, one line each (the superseded folder's time aside): a run log's RUNNING
    lines, an .h5 table's layout, a manifest's records, a grid's size, the name alone for the other text files.
    Returns (the lines, the grids counted)."""
    lines, n_grids = [], 0
    for p in sorted(top.rglob("*")):
        if not p.is_file():
            continue
        rel = STAMP.sub(".superseded/<time>", str(p.relative_to(top)))
        if rel.endswith(".h5"):
            lines.append(f"{rel}  {h5_view(p)}")
        elif rel.endswith((".runlog", ".runlog.failed")):
            running = [ln for ln in p.read_text(errors="replace").splitlines() if ln.startswith("RUNNING:")]
            assert running, (rel, "no RUNNING line")
            lines.append(f"{rel}  " + " | ".join(running))
        elif rel.endswith(".manifest.json"):
            lines.append(f"{rel}  " + json.dumps(manifest_view(p), sort_keys=True))
        elif rel.endswith((".json", ".txt", ".hdf5")):
            lines.append(rel)
        else:
            lines.append(f"{rel}  {p.stat().st_size} B")
            n_grids += 1
    return sorted(lines), n_grids


RERUNS = ({}, {"FORCE": "1"}, {})        # a run, a forced rerun (supersedes), a rerun that finds it up to date


def runs(argv, env, label, extra=RERUNS, min_grids=4):
    need_binaries()
    fresh_root()
    out, top = run(argv, env, extra)
    text = []
    for i, (rc, t_) in enumerate(out):
        text += [f"=== run {i + 1}"] + driver_lines(t_)
    files, n = tree_lines(top)
    text += ["=== files"] + files
    GOLDEN.compare(label, [rc for rc, _ in out], "\n".join(text) + "\n")
    assert all(rc == 0 for rc, _ in out), (label, [rc for rc, _ in out], out[-1][1][-2000:])
    assert n >= min_grids, (label, n)
    if len(extra) > 1:                 # the forced rerun superseded the first run's files
        sup = list((top / SIM / f"snapdir_{SNAP}").glob("*.superseded"))
        assert sup and any(sup[0].iterdir()), (label, "no superseded files")
        assert len(list(sup[0].iterdir())) == 1, (label, "more than one superseded run")
    if len(extra) > 2:                 # the third run found the snapshot up to date and ran nothing
        assert "Up to date: " in out[2][1] and "RUNNING:" not in out[2][1], (label, out[2][1][-2000:])


def t_dtfe():
    runs([str(REPO / "scripts" / "run_dtfe.sh"), "-s", SIM, "-g", "16", SNAP], {}, "run_dtfe.sh")


def t_ps():
    runs([str(REPO / "scripts" / "run_ps_dtfe.sh"), "-s", SIM, "-g", "16", SNAP], {"PARTITION": "2 2 2"},
         "run_ps_dtfe.sh, a 2 2 2 split")
    # the steps after the grids of the two real runs are timed, for the app's expected times
    kept = [json.loads(x) for x in (Path(os.environ["LAMINA_CACHE_DIR"]) / "run-times.jsonl").read_text().splitlines()]
    after = [t for t in kept if t["kind"] == "after grids" and t["like"].startswith("ps: ")]
    assert len(after) == 2 and after[0]["cells"] == 16 ** 3 and after[0]["what"] == SIM and "voids" in after[0]["like"], kept


def t_pipeline():
    runs([str(REPO / "scripts" / "run_ps_pipeline.sh")],
         {"SIMS": SIM, "SNAPS": SNAP, "GRID_SIZE": "16", "NU": "24", "FORCE": "1"}, "run_ps_pipeline.sh", extra=({},))


def t_up_to_date():
    """What makes a snapshot run again: a dry run plans it as up to date; a touched input, a missing output file and
    other options run it (superseding the files it had); nothing changed: nothing run."""
    need_binaries()
    snapdir = fresh_root()
    script = str(REPO / "scripts" / "run_dtfe.sh")

    def go(*args, **env):
        p = subprocess.run(sh([script, "-s", SIM, "-g", args[0] if args else "16", SNAP]), cwd=REPO,
                           env=driver_env({"VOIDS": "0", **env}), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=900)
        t = p.stdout.decode("utf-8", "replace")
        assert p.returncode == 0, (args, env, t[-2000:])
        return t

    def ran(t):
        return "Running DTFE on" in t and "RUNNING:" in t and "Up to date" not in t

    def current(t):
        return ("Up to date: output.*" in t and "RUNNING:" not in t and
                ", 1 up to date." in t)

    def superseded():
        return len(list((snapdir / "output.superseded").iterdir())) if (snapdir / "output.superseded").is_dir() else 0

    assert ran(go()), "first run"
    assert current(go()), "nothing changed"
    t = go(DRY_RUN="1")
    assert ("DRY RUN -- would run: nothing; again with FORCE=1:" in t and
            "1 snapshot(s) planned (1 of them up to date)" in t), t[-1500:]
    line = t.split("again with FORCE=1:\n", 1)[1].splitlines()[0]   # the command, for the pipeline's settings check
    assert "/DTFE" in line and "--grid" in line and str(snapdir) in line, line
    assert superseded() == 0
    cf = snapdir / f"combined_{SNAP}.hdf5"
    st = cf.stat()
    os.utime(cf, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))      # the input touched
    assert ran(go()) and superseded() == 1, "touched input"
    assert current(go()), "after the touched input's run"
    (snapdir / "output.a_den").unlink()                                     # an output gone
    assert ran(go()) and superseded() == 2, "missing output"
    assert ran(go("8")) and superseded() == 3, "other options"
    assert current(go("8")), "the new options, again"
    assert ran(go("8", FORCE="1")) and superseded() == 4, "FORCE=1"


def t_same_grids():
    """What changes no grid makes no snapshot again, for either driver: the split into partitions (the app's saved jobs
    gave one) and the paddings."""
    need_binaries()
    for driver, name in (("run_dtfe.sh", "output"), ("run_ps_dtfe.sh", "ps_output")):
        fresh_root()

        def go(grid="16", **env):
            p = subprocess.run(sh([str(REPO / "scripts" / driver), "-s", SIM, "-g", grid, SNAP]), cwd=REPO, capture_output=True,
                               text=True, timeout=900, env=driver_env({"VOIDS": "0", "FIELDS": "density_a", **env}))
            assert p.returncode == 0, (driver, grid, env, p.stdout[-2000:], p.stderr[-1000:])
            return "ran" if "RUNNING:" in p.stdout else "current" if f"Up to date: {name}.*" in p.stdout else p.stdout

        split = {"PARTITION": "2 2 2", "MAX_CONCURRENT": "1"}
        got = [go(**split), go(**split), go(), go("8", **split), go("8")]
        assert got == ["ran", "current", "current", "ran", "current"], (driver, got)
        got = [go("8", PADDING="30"), go("8", PADDING="30", PS_LAGRANGIAN_PADDING="9"), go(PADDING="30"), go()]
        assert got == ["current", "current", "ran", "current"], (driver, got)


FAKE_LAMINA = """#!{python}
# './lamina' of 't_copies_left': says how each step was called; 'meanfield' writes a grid
import os, sys
root = sys.argv[2]
with open(os.path.dirname(root) + "/steps", "a") as f:
    print(sys.argv[1], os.environ.get("LAMINA_BESIDE", "-"), file=f)
if sys.argv[1] == "meanfield":
    with open(root + ".a_velDivMean", "wb") as f:
        f.truncate(4 * 512 ** 3)
"""


def t_copies_left():
    """The steps after a run that made the copies of its grids with them (their records in files of their own, or in the manifest by now): the
    void search counts as one beside other work only while copies are being made, and the kept time names the copies that are."""
    need_binaries()
    if sys.platform == "win32":
        raise Skip("the stand-in for ./lamina is a script")
    n, top = 512, TMP / "copies left"
    repo = top / "repo"
    repo.mkdir(parents=True)
    (repo / "lamina").write_text(FAKE_LAMINA.format(python=sys.executable))
    (repo / "lamina").chmod(0o755)
    rows = {"a_den": 1, "a_vel": 3}

    def after(estimator, name, own, manifest, meanfield="1", free="1000"):
        """The steps with LAMINA_BESIDE as each had it, and the kept time's name. The grids and their copies are files without contents."""
        root = top / name / "output"
        root.parent.mkdir()
        stamp = {}
        for sfx, ncomp in rows.items():
            for path, bytes_ in ((Path(f"{root}.{sfx}"), 4 * ncomp * n ** 3), (root.parent / "bricks" / f"output.{sfx}", 4 * ncomp * n ** 3),
                                 (root.parent / "coarse256" / f"output.{sfx}", 4 * ncomp * 256 ** 3)):
                path.parent.mkdir(exist_ok=True)
                with open(path, "wb") as f:
                    f.truncate(bytes_)
            st = os.stat(f"{root}.{sfx}")
            stamp[sfx] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        coarse = {"prefix": "output", "level": 256, "n": n, "itemsize": 4, "files": {
            "a_den": {**stamp["a_den"], "mode": "mean"}, "a_vel": {**stamp["a_vel"], "mode": "mass-vel", "deps": {"a_den": stamp["a_den"]}}}}
        bricks = {"format": "lamina-bricks-1", "prefix": "output", "n": n, "brick": 32, "files": {
            sfx: {**stamp[sfx], "ncomp": c, "itemsize": 4, "bytes": 4 * c * n ** 3} for sfx, c in rows.items()}}
        if own:
            (root.parent / "coarse256" / "output.coarse.json").write_text(json.dumps(coarse))
            (root.parent / "bricks" / "output.bricks.json").write_text(json.dumps(bricks))
        if manifest:
            Path(f"{root}.manifest.json").write_text(json.dumps({"coarse": {"256": coarse}, "bricks": bricks}))
        p = subprocess.run([str(LAMINA), "run", "after", estimator, str(root)], capture_output=True, text=True, timeout=120, env=driver_env(
            {"LAMINA_REPO": str(repo), "LAMINA_CACHE_DIR": str(root.parent), "LAMINA_FREE_DISK_GB": free, "GRID_SIZE": str(n), "MEAN_FIELD_GRIDS": meanfield,
             "FIELDS": "density_a velocity_a divergence_a"}))
        assert p.returncode == 0, p.stdout + p.stderr
        steps = dict(line.split() for line in (root.parent / "steps").read_text().splitlines())
        times = [json.loads(line) for line in (root.parent / "run-times.jsonl").read_text().splitlines()]
        assert steps.keys() - {"meanfield", "coarse"} == {"bricks", "voids"} and len(times) == 1 and times[0]["kind"] == "after grids", (steps, times)
        return steps["voids"], times[0]["like"]

    try:
        for want, *args in ((("1", "ps: mean-field grids, their coarse copies, voids"), "ps", "with", True, False),
                            (("1", "ps: mean-field grids, their coarse copies, voids"), "ps", "with, entered", False, True),
                            (("-", "ps: voids"), "ps", "no more grids", True, False, "0"), (("-", "ps: voids"), "ps", "no more grids, entered", False, True, "0"),
                            (("1", "ps: mean-field grids, coarse copies, fast-read copies, voids"), "ps", "without", False, False),
                            (("1", "ps: mean-field grids, coarse copies, voids"), "ps", "without, a full disk", False, False, "1", "50"),
                            (("-", "dtfe: voids"), "dtfe", "standard, with", True, False), (("1", "dtfe: coarse copies, fast-read copies, voids"), "dtfe", "standard, without", False, False)):
            got = after(*args)
            assert got == want, (args, got, want)
    finally:
        shutil.rmtree(top)


check("run_dtfe.sh for real == the recorded drivers' run (driver lines, files, catalogue, manifest, supersede)", t_dtfe)
check("run_ps_dtfe.sh for real == the recorded drivers' run (driver lines, files, catalogue, manifest, supersede)", t_ps)
check("run_ps_pipeline.sh for real == the recorded drivers' run (driver lines, files, plane, point values)", t_pipeline)
check("a snapshot whose manifest records the same run is up to date; inputs, outputs, options, FORCE=1 rerun it",
      t_up_to_date)
check("another split into partitions or another padding makes no finished snapshot again", t_same_grids)
check("the steps after a run that made its copies itself: the void search's time and the steps' name go by the copies still to make", t_copies_left)
note = GOLDEN.save()
if note:
    print(f"  ({note})")
raise SystemExit(summary())
