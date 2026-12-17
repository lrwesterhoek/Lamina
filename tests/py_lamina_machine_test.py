"""lamina runs now (src/analysis/machine.cc) against the launcher's Python (tests/reference/gui/runspec.py), which the Qt app
replaces: the same reading of this machine.
  * parse: command lines as the Running-now panel reads them (parse_run_args: the program, its input and output root
    with spaces in the paths, the simulation and snapshot), ps's elapsed times, and what kind of DTFE process a line is
    (a run, a tessellation server, a memory check, the app's own exact zoom);
  * now: fake 'PS-DTFE' programs (a copy of bash under that name) running, serving and checking memory, progress
    sidecars of runs going, died and of a live pid under another output, in TNG-style, flat and custom folders whose
    names hold spaces: the processes found, the sidecars found, the entries, the memory strip;
  * the Qt app's Running now tab (lamina-app --dump-running) against the PySide6 launcher's (runs_view.RunningNow):
    the same table texts row by row (the Elapsed column aside: ps's clock moves between the two readings), the note.
Only this test's own processes and folders are compared: other DTFE runs on the machine (a stack going overnight)
are left out of both sides.
Usage:  python3 tests/py_lamina_machine_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_machine_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ["LAMINA_FREE_GB"] = "12.34"        # the free memory both sides report (it moves from one reading to the next)

import results as R  # noqa: E402
import runspec as rs  # noqa: E402


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")


def lamina(*args, stdin=None):
    pr = subprocess.run([str(LAMINA), "runs", *args], input=stdin, capture_output=True, text=True, timeout=60)
    assert pr.returncode == 0, pr.stderr
    return pr.stdout


def close(a, b, tol, what):
    if a is None or b is None:
        assert a is None and b is None, (what, a, b)
    else:
        assert math.isclose(float(a), float(b), abs_tol=tol), (what, a, b)


# ------------------------------------------------------------------------------------------------ command lines
LINES = [
    "./PS-DTFE /data/TNG50-3/snapdir_099/snap_099.0.hdf5 /data/TNG50-3/snapdir_099/ps_output --grid 512",
    "/Volumes/T7 Shield/DTFE/PS-DTFE-double /Volumes/T7 Shield/TNG300-3/snapdir_033/snap_033.0.hdf5 "
    "/Volumes/T7 Shield/TNG300-3/snapdir_033/ps out --grid 256 --partition 2 2 2",
    "/Users/me/Mobile Documents/DTFE/DTFE /a/b.hdf5 /a/out",
    "DTFE-2d x.h5 y",
    "PS-DTFE-2d-double in.bin out.root   ",
    "DTFE input.txt.0 out --serve",
    "DTFE input.0 out --serve-resident 4",
    "DTFE in.dat /x/dtfe-zoom-ab12/zoom --grid-window 1 2 3",
    "DTFE in.dat /x/dtfe-zoom-a b/zoom",
    "DTFE in.dat /x/dtfe-zoom-ab/zoomed",
    "DTFE in.hdf5 out --auto-tune-report",
    "DTFE in.hdf5 out--x --grid 4",
    "DTFE in.hdf5.bak out --grid 4",
    "DTFE a.hdf5 b.hdf5 c --grid 4",
    "DTFE snapdir_099/snap.hdf5 snapdir_0991/out",
    "DTFE /r/snapdir_099 /r/S/snapdir_007/",
    "DTFE x.hdf5 snapdir_042/o",
    "DTFE x.hdf5 ./snapdir_042/o",
    "DTFE x.hdf5 /./S/./snapdir_042/o",
    "DTFEx a.hdf5 b",
    "/opt/DTFE/bin/DTFE\ta.hdf5\tb\t--grid 3",
    "lamina stack --grid 64",
    "DTFE",
    "DTFE a.hdf5",
    "DTFE a.12 b -- c",
    "/x/PS-DTFE/DTFE-y_z a.hdf5 b",
    "05:03", "1:05:03", "3-01:00:00", " 12:34 ", "x", "1-2", ":5", "12:34:56:78", "1-:2:3", "00:00",
]


def t_parse():
    need_lamina()
    got = json.loads(lamina("parse", stdin="\n".join(LINES) + "\n"))
    assert len(got) == len(LINES), (len(got), len(LINES))
    for line, g in zip(LINES, got):
        want = rs.parse_run_args(line)
        want.update(etime=rs._etime_seconds(line), own_kind=rs._kind(7, line, 7), other_kind=rs._kind(7, line, 8))
        assert g == want, (line, g, want)


# ------------------------------------------------------------------------------------------------ the machine now
def fake_program(name):
    """A copy of bash under a DTFE program's name (pgrep finds it by that name); macOS signs the copy again."""
    fake = TMP / "bin" / name
    fake.parent.mkdir(exist_ok=True)
    shutil.copy(shutil.which("bash"), fake)
    if sys.platform == "darwin":        # macOS kills a copy of a system program unless it is signed again (ad hoc)
        subprocess.run(["codesign", "-f", "-s", "-", str(fake)], check=True, capture_output=True)
    return fake


def build():
    root = TMP / "data root"
    sleeper = TMP / "in put.hdf5"                       # bash runs it as a script: the run's 'input'
    sleeper.write_text("sleep 300\n")
    procs = []
    ps = fake_program("PS-DTFE")
    run_out = root / "TNG50-3" / "snapdir_099" / "ps_output"
    run_out.parent.mkdir(parents=True)
    start = lambda argv: subprocess.Popen(argv, start_new_session=True)   # noqa: E731  (killed with its sleep)
    procs.append(start([str(ps), str(sleeper), str(run_out), "--grid", "64"]))
    serve = fake_program("DTFE")
    procs.append(start([str(serve), str(sleeper), str(TMP / "srv"), "--serve", "--grid", "8"]))
    procs.append(start([str(ps), str(sleeper), str(TMP / "chk"), "--auto-tune-report"]))
    live = procs[0].pid
    sidecar = {"pid": live, "phase": "deposit", "done": 3, "total": 8, "eta_s": 4000.4, "rss_gb": 1.5,
               "gpu_retries": 3, "gpu_retries_by_cause": {"timeout": 2, "oom": 1}, "elapsed_s": 75}
    Path(str(run_out) + R.PROGRESS_SUFFIX).write_text(json.dumps(sidecar))
    # died: a sidecar whose pid is gone, in the family layout and in a custom folder
    dead = subprocess.Popen(["true"])
    dead.wait()
    fam = root / "IllustrisTNG" / "TNG100-3" / "snapdir_033"
    fam.mkdir(parents=True)
    (fam / "ps_a.runlog.progress").write_text(json.dumps({"pid": dead.pid, "phase": "merge", "done": 4, "total": 4,
                                                          "elapsed_s": 3725.6, "rss_gb": "2.5"}))
    (fam / "ps_b.runlog.progress").write_text("{not json")
    # a live run's sidecar under another output (its process row is the one above): left out
    (fam / "ps_c.runlog.progress").write_text(json.dumps({"pid": live, "phase": "deposit"}))
    cust = TMP / "my outputs"
    cust.mkdir()
    (cust / "mine.runlog.progress").write_text(json.dumps({"pid": dead.pid, "done": "x", "total": 0,
                                                           "eta_s": -1, "gpu_retries": 2}))
    (cust / "notes.txt").write_text("x")
    time.sleep(1.0)                                     # the fakes are up and named
    return root, cust, procs


def ours(entries, roots):
    return [e for e in entries if any(str(e.get("output") or "").startswith(str(r)) for r in roots)]


def t_now():
    need_lamina()
    got = json.loads(lamina("now", "--root", str(ROOT), "--dir", str(CUSTOM), "--json"))
    pids = {p.pid for p in PROCS}
    procs = rs.dtfe_processes(0.0)
    want_files = [str(p) for p in rs.progress_files(str(ROOT), [str(CUSTOM)])]
    for key in ("runs", "servers"):
        g = [x for x in got["processes"][key] if x[0] in pids]
        w = [x for x in procs[key] if x[0] in pids]
        assert [(x[0], x[1]) for x in g] == [(x[0], x[1]) for x in w], (key, g, w)
        for a, b in zip(g, w):
            close(a[2], b[2], 0.05, f"{key} rss")
    assert [x[0] for x in got["processes"]["runs"] if x[0] in pids] == [PROCS[0].pid], got["processes"]
    assert [x[0] for x in got["processes"]["servers"] if x[0] in pids] == [PROCS[1].pid], got["processes"]
    want = ours(rs.running_now(want_files, procs), (ROOT, CUSTOM))
    g_run = ours(got["running"], (ROOT, CUSTOM))
    assert [e["state"] for e in g_run] == ["running", "died", "died"], [e["state"] for e in g_run]
    assert len(g_run) == len(want), (g_run, want)
    for a, b in zip(g_run, want):
        assert sorted(a) == sorted(b), (sorted(a), sorted(b))
        for k in a:
            if k == "elapsed_s" and a["state"] == "running":
                close(a[k], b[k], 3.0, k)
            elif k == "gb":
                close(a[k], b[k], 0.05, k)
            else:
                assert a[k] == b[k], (k, a[k], b[k])
    # the memory strip: Python's text of lamina's own reading, and the reading itself
    mem = rs.memory_status()
    g_mem = got["memory"]
    assert g_mem["free_gb"] == 12.34, g_mem
    close(g_mem["swap_total_gb"], mem["swap_total_gb"], 1e-9, "swap total")
    close(g_mem["swap_used_gb"], mem["swap_used_gb"], 0.25, "swap used")
    g_procs = {k: [tuple(x) for x in v] for k, v in got["processes"].items()}
    assert got["memory_text"] == rs.memory_text(g_mem, g_procs), (got["memory_text"], rs.memory_text(g_mem, g_procs))
    assert rs.memory_text({}, None) == "memory: unknown"
    for e in got["running"]:
        assert e["output"] or e["state"] == "running"


def t_progress_files():
    need_lamina()
    got = json.loads(lamina("now", "--root", str(ROOT), "--dir", str(CUSTOM), "--json"))
    want_files = [str(p) for p in rs.progress_files(str(ROOT), [str(CUSTOM)])]
    assert len(want_files) == 5, want_files
    seen = [e["output"] + R.PROGRESS_SUFFIX for e in ours(got["running"], (ROOT, CUSTOM)) if e["state"] == "died"]
    assert seen == [f for f in want_files if f in seen], (seen, want_files)
    # an empty root is none (not the working directory); a root given with '~' and a trailing '/'
    blank = json.loads(lamina("now", "--root", " ", "--json"))["running"]
    assert [e for e in ours(blank, (ROOT, CUSTOM)) if e["state"] == "died"] == [], blank
    assert rs.progress_files(" ", []) == []
    home = Path.home()
    try:
        rel = ROOT.relative_to(home)
    except ValueError:
        return
    g2 = json.loads(lamina("now", "--root", f"~/{rel}/", "--json"))
    w2 = [str(p) for p in rs.progress_files(f"~/{rel}/", [])]
    assert [e["output"] + R.PROGRESS_SUFFIX for e in ours(g2["running"], (ROOT,)) if e["state"] == "died"] == \
        [f for f in w2 if f.endswith("ps_a.runlog.progress")], (g2, w2)


def t_app_running_tab():
    if not APP.is_file():
        raise Skip(f"{APP} is not built (make lamina-app)")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        raise Skip("no PySide6 for the launcher's own Running now tab")
    import runs_view as RV
    app = QApplication.instance() or QApplication([])  # noqa: F841
    w = RV.RunningNow()
    entries = rs.running_now(rs.progress_files(str(ROOT), [str(CUSTOM)]), rs.dtfe_processes(0.0))
    w.show_entries(entries)
    elapsed = RV.RUNNING_COLUMNS.index("Elapsed")
    want = []
    for r, e in enumerate(w.entries):
        cells = [w.table.item(r, c).text() for c in range(w.table.columnCount())]
        want.append((e.get("output") or "", cells))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    pr = subprocess.run([str(APP), "--dump-running", "--root", str(ROOT), "--dir", str(CUSTOM)], capture_output=True,
                        text=True, timeout=120, env=env)
    assert pr.returncode == 0, pr.stderr
    got, note, memory = [], None, None
    for line in pr.stdout.splitlines():
        kind, _, rest = line.partition("\t")
        if kind == "row":
            out, *cells = rest.split("\t")
            got.append((out, cells))
        elif kind == "note":
            note = rest
        elif kind == "memory":
            memory = rest
    mine = lambda rows: [(o, c) for o, c in rows if o.startswith((str(ROOT), str(CUSTOM)))]  # noqa: E731
    g, wv = mine(got), mine(want)
    assert len(g) == len(wv) == 3, (got, want)
    for (go, gc), (wo, wc) in zip(g, wv):
        assert go == wo, (go, wo)
        assert gc[:elapsed] + gc[elapsed + 1:] == wc[:elapsed] + wc[elapsed + 1:], (gc, wc)
        if not gc[-1].startswith("running"):
            assert gc[elapsed] == wc[elapsed], (gc, wc)
    if len(got) == len(g):                  # no other DTFE run on the machine: the whole note
        assert note == w.note.text(), (note, w.note.text())
    assert memory.startswith("free 12.3 GB"), memory


try:
    ROOT, CUSTOM, PROCS = build()
    check("lamina runs parse == runspec.parse_run_args / _etime_seconds / _kind (command lines, ps times)", t_parse)
    check("lamina runs now == runspec.running_now, dtfe_processes, memory_text (fake runs, a server, a check)", t_now,
          windows="the running processes are faked with a POSIX 'ps' listing, which the Windows build does not read")
    check("lamina runs now: the progress sidecars found (runspec.progress_files)", t_progress_files)
    check("lamina-app's Running now tab == the PySide6 launcher's (table texts row by row, the note)",
          t_app_running_tab, windows="the running processes are faked with a POSIX 'ps' listing, which the Windows build does not read")
finally:
    for p in PROCS if "PROCS" in globals() else []:
        try:
            os.killpg(p.pid, signal.SIGKILL) if hasattr(os, "killpg") else p.kill()
        except OSError:
            pass
        p.wait()
raise SystemExit(summary())
