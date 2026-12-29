#!/usr/bin/env python3
"""One manifest per output ('<prefix>.manifest.json', src/analysis/manifest.h) in place of the per-step stamps:
  * 'lamina meanfield' and 'lamina coarse' write their records as its "meanfield" and "coarse" sections (no
    '<prefix>.meanfield.json', no 'coarse<L>/<prefix>.coarse.json'), each step keeping the other's, also when both run
    at once; lamina and dtfelib.io read them;
  * an output made before keeps its old stamps: both still read them, and a step that writes again moves its record
    into the manifest and removes the old stamp;
  * the run record ('lamina manifest record-run', which the drivers call after a run that exited 0): every file the
    binary's own list names, as the run left them; refused for a file that is missing or of another size;
    'check-run' holds until a file, an input (each argument naming a file it read), the options or the binary
    change; 'lamina manifest <root>' shows it all.
Usage:  python3 tests/py_manifest_test.py      (exit 0 = pass; needs ./lamina and ./PS-DTFE)"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_manifest_", paths=("python",), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
PS = REPO / ("PS-DTFE-double" if os.environ.get("LAMINA_TEST_PRECISION") == "double" else "PS-DTFE")

from dtfelib import records as IO  # noqa: E402

SNAPDIR = TMP / "snapdir_099"
ROOT = SNAPDIR / "ps_output"


def lam(*args, ok=True):
    pr = subprocess.run([str(LAMINA), *map(str, args)], capture_output=True, text=True, timeout=600)
    if ok:
        assert pr.returncode == 0, (args, pr.stdout[-1500:], pr.stderr[-1500:])
    return pr


def run_cmd(root=ROOT, extra=()):
    return [str(PS), str(SNAPDIR / "combined_099.hdf5"), str(root), "--grid", "16", "--input-format", "105",
            "--mpc-unit", "1", "--periodic", "--verbose", "1", "--field", "density_a", "velocity_a",
            "--per-tet-gradient", *extra]


def build():
    if not LAMINA.is_file() or not PS.is_file():
        raise Skip(f"needs {LAMINA.name} and {PS.name} (make lamina PS-DTFE)")
    SNAPDIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out",
                    str(SNAPDIR / "combined_099.hdf5"), "--n", "16", "--box", "50", "--amplitude-factor", "1.3",
                    "--crossed-waves"], check=True, capture_output=True)
    pr = subprocess.run(run_cmd(), capture_output=True, text=True, timeout=600)
    assert pr.returncode == 0, pr.stdout[-2000:]


def manifest():
    return json.loads(IO.manifest_path(ROOT).read_text())


def box():
    """The box the mean-field step read from the snapshot's header (its record's)."""
    m = manifest() if IO.manifest_path(ROOT).exists() else {}
    rec = m.get("meanfield") or json.loads((SNAPDIR / "ps_output.meanfield.json").read_text())
    return float(rec["box_mpc"])


def t_steps_write_sections():
    build()
    lam("meanfield", ROOT)
    lam("coarse", ROOT, "--levels", "8", "4")
    m = manifest()
    assert m["manifest"] == 1 and m["prefix"] == "ps_output", m
    assert list(m) == ["manifest", "prefix", "meanfield", "coarse"], list(m)
    assert set(m["meanfield"]["fields"]) == {"divergence", "shear", "vorticity", "gradient"}, m["meanfield"]
    assert list(m["coarse"]) == ["8", "4"] and m["coarse"]["8"]["level"] == 8, m["coarse"].keys()
    assert not (SNAPDIR / "ps_output.meanfield.json").exists()
    assert not list(SNAPDIR.glob("coarse*/*.coarse.json")), "an old per-level stamp was written"
    vel = SNAPDIR / "ps_output.a_vel"
    assert set(IO.mean_field_files(vel, box())) == {"divergence", "shear", "vorticity", "gradient"}
    assert IO.mean_field_stamp_path(vel) == IO.manifest_path(ROOT)
    assert "a_den" in IO.coarse_files(ROOT, 8) and "a_vel" in IO.coarse_files(ROOT, 4)
    assert IO.coarse_stamp_path(ROOT, 8) == IO.manifest_path(ROOT)
    # up to date: neither step writes again, and lamina reads the same records
    t = IO.manifest_path(ROOT).stat().st_mtime_ns
    assert "up to date" in lam("meanfield", ROOT).stdout and "up to date" in lam("coarse", ROOT, "--levels", "8", "4").stdout
    assert IO.manifest_path(ROOT).stat().st_mtime_ns == t
    # a changed density: the coarse copies made from it are not vouched for; the mean-field grids still are
    time.sleep(0.01)
    os.utime(SNAPDIR / "ps_output.a_den")
    assert "a_den" not in IO.coarse_files(ROOT, 8) and IO.mean_field_files(vel, box())
    lam("coarse", ROOT, "--levels", "8", "4")
    assert "a_den" in IO.coarse_files(ROOT, 8) and "meanfield" in manifest()


def t_old_stamps():
    build()
    lam("meanfield", ROOT)
    lam("coarse", ROOT, "--levels", "8")
    m = manifest()
    # as an output from before the manifest: the records in the old stamp files, no manifest
    (SNAPDIR / "ps_output.meanfield.json").write_text(json.dumps(m["meanfield"], indent=1) + "\n")
    (SNAPDIR / "coarse8" / "ps_output.coarse.json").write_text(json.dumps(m["coarse"]["8"], indent=1) + "\n")
    IO.manifest_path(ROOT).unlink()
    vel = SNAPDIR / "ps_output.a_vel"
    assert len(IO.mean_field_files(vel, box())) == 4 and "a_den" in IO.coarse_files(ROOT, 8)
    assert IO.mean_field_stamp_path(vel).name == "ps_output.meanfield.json"
    assert "up to date" in lam("meanfield", ROOT).stdout
    shown = json.loads(lam("manifest", ROOT).stdout)
    assert shown["meanfield"]["(read from)"].endswith("ps_output.meanfield.json"), shown
    assert shown["coarse"]["8"]["(read from)"].endswith("coarse8/ps_output.coarse.json"), shown
    # the coarse copies' step moves the record of copies that are up to date into the manifest; the mean-field one its own when it writes
    copy = SNAPDIR / "coarse8" / "ps_output.a_den"
    t = copy.stat().st_mtime_ns
    assert IO.coarse_stamp_path(ROOT, 8) == SNAPDIR / "coarse8" / "ps_output.coarse.json"
    assert "up to date" in lam("coarse", ROOT, "--levels", "8").stdout and copy.stat().st_mtime_ns == t
    assert not (SNAPDIR / "coarse8" / "ps_output.coarse.json").exists() and manifest()["coarse"] == {"8": m["coarse"]["8"]}
    assert IO.coarse_stamp_path(ROOT, 8) == IO.manifest_path(ROOT) and (SNAPDIR / "ps_output.meanfield.json").exists()
    lam("meanfield", ROOT, "--extra", "helicity")
    assert not (SNAPDIR / "ps_output.meanfield.json").exists() and "helicity" in manifest()["meanfield"]["fields"]
    # a stamp beside the manifest is the later one, file by file: a run's, whose copies replaced those of the same grids
    record = manifest()["coarse"]["8"]
    os.utime(SNAPDIR / "ps_output.a_streams")
    assert "a_streams" not in IO.coarse_files(ROOT, 8)
    st = (SNAPDIR / "ps_output.a_streams").stat()
    later = {**record, "files": {"a_streams": {**record["files"]["a_streams"], "size": st.st_size, "mtime_ns": st.st_mtime_ns}}}
    (SNAPDIR / "coarse8" / "ps_output.coarse.json").write_text(json.dumps(later))
    assert set(IO.coarse_files(ROOT, 8)) == set(record["files"])
    assert "up to date" in lam("coarse", ROOT, "--levels", "8").stdout
    assert not (SNAPDIR / "coarse8" / "ps_output.coarse.json").exists()
    assert manifest()["coarse"]["8"] == {**record, "files": {**record["files"], **later["files"]}}


def t_concurrent_steps():
    build()
    for p in SNAPDIR.glob("ps_output.*.json"):
        p.unlink()
    shutil.rmtree(SNAPDIR / "coarse8", ignore_errors=True)
    procs = [subprocess.Popen([str(LAMINA), "meanfield", str(ROOT), "--force"], stdout=subprocess.DEVNULL),
             subprocess.Popen([str(LAMINA), "coarse", str(ROOT), "--levels", "8", "--force"], stdout=subprocess.DEVNULL)]
    assert [p.wait(timeout=600) for p in procs] == [0, 0]
    m = manifest()
    assert "meanfield" in m and "8" in m["coarse"], list(m)


def t_run_record():
    build()
    cmd = run_cmd()
    out = lam("manifest", "record-run", "--", *cmd).stdout
    assert out.startswith("RUN-RECORDED"), out
    run = manifest()["run"]
    plan = [ln.split() for ln in subprocess.run(cmd + ["--list-outputs"], capture_output=True, text=True).stdout
            .splitlines() if ln.startswith("OUTPUT-PLAN ")]
    assert sorted(run["files"]) == sorted(p[2].lstrip(".") for p in plan), (run["files"], plan)
    assert all(run["files"][p[2].lstrip(".")]["size"] == int(p[1]) for p in plan)
    assert run["program"] == PS.name and run["arguments"] == cmd[1:], run
    snap = SNAPDIR / "combined_099.hdf5"     # the one file among the arguments the run read: stamped
    assert list(run["inputs"]) == [str(snap)] and run["inputs"][str(snap)]["size"] == snap.stat().st_size, run
    assert lam("manifest", "check-run", "--", *cmd).stdout.strip() == "RUN-RECORD-HOLDS"
    # a touched input: the record no longer holds (the drivers run the snapshot again); as it was, it holds again
    st = snap.stat()
    os.utime(snap, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    pr = lam("manifest", "check-run", "--", *cmd, ok=False)
    assert pr.returncode == 1 and f"the input '{snap}' changed" in pr.stdout, pr.stdout
    os.utime(snap, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert lam("manifest", "check-run", "--", *cmd).returncode == 0
    # a record from before the input stamps does not hold (the snapshot runs once more and is stamped then)
    path = IO.manifest_path(ROOT)
    kept = path.read_text()
    m = json.loads(kept)
    del m["run"]["inputs"]
    path.write_text(json.dumps(m))
    pr = lam("manifest", "check-run", "--", *cmd, ok=False)
    assert pr.returncode == 1 and "stamps of the run's inputs" in pr.stdout, pr.stdout
    path.write_text(kept)
    assert lam("manifest", "check-run", "--", *cmd).returncode == 0
    # a resumed run is the same run; other options, a changed file or a rebuilt binary are not
    assert lam("manifest", "check-run", "--", *cmd, "--resume").returncode == 0
    pr = lam("manifest", "check-run", "--", *run_cmd(extra=("--ps-caustics",)), ok=False)
    assert pr.returncode == 1 and "options differ" in pr.stdout, pr.stdout
    time.sleep(0.01)
    os.utime(SNAPDIR / "ps_output.a_vel")
    pr = lam("manifest", "check-run", "--", *cmd, ok=False)
    assert pr.returncode == 1 and "ps_output.a_vel" in pr.stdout, pr.stdout
    # a file of another size than the run's list: not recorded (the record of before stays as it was)
    with open(SNAPDIR / "ps_output.a_den", "r+b") as f:
        f.truncate(100)
    pr = lam("manifest", "record-run", "--", *cmd, ok=False)
    assert pr.returncode == 1 and "holds 100 bytes" in pr.stderr, pr.stderr
    # a binary that lists no files (an older build): exit 3, nothing recorded
    pr = lam("manifest", "record-run", "--", "/bin/true", "in", str(TMP / "other"), ok=False)
    assert pr.returncode == 3 and not IO.manifest_path(TMP / "other").exists(), pr.stderr
    shown = json.loads(lam("manifest", ROOT).stdout)
    assert "run" in shown


def t_run_record_variables():
    """What the arguments do not say: LAMINA_FACE_GRADIENT and a field that the run left out
    (LAMINA_EXACT_AVERAGE=0 with '--exact-extras-cpu-only') make a record stale for a command that would make them; one of before the variables were kept
    holds while nothing differs."""
    snap = SNAPDIR / "combined_099.hdf5"
    root = SNAPDIR / "ps_vars"
    if not snap.is_file():
        build()
    cmd = [str(PS), str(snap), str(root), "--grid", "16", "--input-format", "105", "--mpc-unit", "1", "--periodic",
           "--exact-extras-cpu-only", "--field", "density_a", "velocity_a", "velocityRho_a", "momentum_a", "divergence_a"]
    clean = {k: v for k, v in os.environ.items() if k not in ("LAMINA_FACE_GRADIENT", "LAMINA_EXACT_AVERAGE", "LAMINA_VERBOSE")}

    def make(**env):
        with open(f"{root}.runlog", "w") as log:
            assert subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env={**clean, **env}, timeout=600).returncode == 0
        pr = subprocess.run([str(LAMINA), "manifest", "record-run", "--", *cmd], capture_output=True, text=True, env={**clean, **env})
        assert pr.returncode == 0, pr.stderr

    def holds(**env):
        pr = subprocess.run([str(LAMINA), "manifest", "check-run", "--", *cmd], capture_output=True, text=True, env={**clean, **env})
        assert pr.returncode in (0, 1), pr.stderr
        return "" if pr.returncode == 0 else pr.stdout

    def old_form():
        path = IO.manifest_path(root)
        m = json.loads(path.read_text())
        del m["run"]["velocity_gradient"]
        path.write_text(json.dumps(m))
    make()
    for before in (False, True):                    # the record as it is written, then without the gradient's route (the log has it)
        if before:
            old_form()
        assert [holds(), holds(LAMINA_FACE_GRADIENT="1")] == [""] * 2, before
        assert "velocity gradient" in holds(LAMINA_FACE_GRADIENT="0"), before
    Path(f"{root}.runlog").unlink()                 # nothing says which way it came: the record holds
    assert holds() == ""
    for f in SNAPDIR.glob("ps_vars.*"):
        f.unlink()
    make(LAMINA_FACE_GRADIENT="0")
    assert holds(LAMINA_FACE_GRADIENT="0") == "" and "velocity gradient" in holds()
    old_form()
    assert holds(LAMINA_FACE_GRADIENT="0") == "" and "velocity gradient" in holds()
    for f in SNAPDIR.glob("ps_vars.*"):
        f.unlink()
    cmd.remove("divergence_a")                      # (no field whose route could differ too)
    make(LAMINA_EXACT_AVERAGE="0")
    assert not Path(f"{root}.a_velRho").exists() and not Path(f"{root}.a_momentum").exists()
    assert holds(LAMINA_EXACT_AVERAGE="0") == "" and "left out 'ps_vars.a_velRho'" in holds(), holds()


def main():
    print("one manifest per output")
    check("meanfield and coarse write their sections, read by lamina and dtfelib.io; up to date means untouched",
          t_steps_write_sections, required=True)
    check("an output's old stamps are still read, and moved into the manifest when a step writes again", t_old_stamps,
          required=True)
    check("two steps at once keep each other's sections", t_concurrent_steps, required=True)
    check("the run record: the binary's own list of files, checked; check-run holds until something changes",
          t_run_record, required=True)
    check("a record is stale when a variable changes the velocity gradient or the run can make a field that was left out",
          t_run_record_variables, required=True)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
