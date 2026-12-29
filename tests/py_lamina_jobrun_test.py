"""The launcher's run panel in C++ (src/analysis/jobrun.cc; the Qt app's run panel, src/app/run_panel.cc) against the
launcher's Python (tests/reference/gui/app_run.py RunMixin, runspec.parse_progress), which the Qt app replaces.
  * progress: thousands of random output lines built from the pieces the run scripts, wget, lamina merge and lamina
    stack print (partition progress, snapshots, downloads, merge chunks, problem words, the pipeline's plan, a
    simulation's header, a stack's slices) and from near misses of each: what 'lamina job progress' reads in each line,
    the line as the log keeps it (progress fragments taken out) and whether it is blank;
  * the app: the same jobs run by the Qt app (lamina-app --run-steps) and by the PySide6 launcher (MainWindow._begin):
    steps that print progress, fail, are skipped after a failed step, cannot start, write a run log (the run-log
    contract: '.partial', then the log or '.failed'), and a step stopped mid-run; the commands run, the progress bar's
    numbers and the run-log files; saved queues: which jobs run, their commands and states;
  * the app alone: the running job in the status bar, closing during a job, the log's problem lines, a refused demo;
  * words: the log, the status, the labels, the banners and the Queue tab of all these, as in
    tests/golden/app/py_lamina_jobrun_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_jobrun_test.py      (exit 0 = pass; needs ./lamina, the app part needs ./lamina-app)"""
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from _app_golden import AppGolden, plain_env, plain_home
from _harness import REPO, Skip, check, hide_dtfe_runs, setup, summary

TMP = Path(setup("lamina_jobrun_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
plain_home(TMP)                          # (nor what its owner's home folder holds)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)

import _job_reports  # noqa: E402
import runspec as rs  # noqa: E402
import _reference_patches  # noqa: E402

_reference_patches.apply(TMP)

PIECES = [
    "[partitions 3/10 | 30%] elapsed 1m 2s, ETA ~5m 3s", "[partitions 3/10 | 30%] elapsed 1m 2s, ETA 5m",
    "[partitions 10/10 | 100%] elapsed 12m 40s, done", "[partitions 1/2 | 5%]  elapsed 3s,ETA ~2h",
    "[partitions 1/2 | 5%] elapsed 3s, ETA ~2h 3m 4s", "[partitions 1/2 | 5%] elapsed 3s, ETA ~2h 4s",
    "[partitions 1/2 | 5%] elapsed 3s, ETA ~7s", "[partitions 1/2 | 5%] elapsed 3s, ETA ~x", "[partitions 1/2 | 5%]",
    "[partitions 1/2 | 5%] elapsed , done", "[partitions 1/2 |5%] elapsed 1s, done", "[partitions 7/9 | 77%]elapsed 1s, done",
    "[partitions 4/8 | 50%] elapsed 1h 2m\n, ETA ~3m", "[partitions 12/40 | 30%] elapsed 4s, ETA ~1m 5x",
    "Processing snapshot 042", "Processing snapshot 7 of 9", "Processing snapshot x", "processed successfully",
    'URL:https://x.org/y/snap_099.0.hdf5 [1234/1234] -> "/data/TNG/snap_099.0.hdf5" [1]',
    'URL:https://x.org/a [99] -> "/d/groups_099.3.hdf5" [1]', 'URL:https://x [5/] -> "/d/a.hdf5"',
    'URL:x [5] -> "/d/a.hdf"', 'URL:x [5] -> ".hdf5"', 'URL: x [5] -> "/a.hdf5"', 'URL:x  [5] -> "/a.hdf5"',
    "  [3/17] merging chunk", "[3/17]x", "\t[12/12] done", "[/3] ", "MISMATCH in", "Problem: Can't find it",
    "Error downloading", "Error: bad", "Error:x", "FAILED", "NOT deleting", "+ /r/run_ps_dtfe.sh -s TNG50-3 -g 512 -m 1 2 3",
    "+ bash run_ps_dtfe.sh -s TNG50-3 -g 512 4 5  ", "+ x run_ps_dtfe.sh -s A -g 1 -m", "+ run_ps_dtfe.sh -s A -g 1 9",
    "+  run_ps_dtfe.sh -s A -g 1 2 3 x", "+ a run_ps_dtfe.sh -s B -g 2 7 run_ps_dtfe.sh -s C -g 3 8 9",
    "== TNG50-3: snapshots 1 2", "== a:b: snapshots", "==  x: snapshots", "== x:snapshots", "== TNG300-1-Dark: snapshots",
    "lamina stack | 368/4096 written, ETA 20 h 41 min (about 16:52)", "| 4096/4096 written", "| 4096/4096 written  ",
    "| 1/2 written, ETA 3 min (about 123:45)", "| 1/2 written, ETA (about 1:23)", "| 1/2 written, ETA x (about 1:23) ",
    "| 1/2 written, ETA 1 (2) (about 1:23)", "| 5/6 written x", "a | 5/6 written | 7/8 written",
    "processing complete: 3 of 3 snapshots", "done.", "",
]
CHARS = " \t[]|/:,~()-0123456789ahmsETAdonewrit%\"\x0b\x1c"


def random_text(rng):
    parts = []
    for _ in range(rng.randint(1, 4)):
        if rng.random() < 0.15:
            parts.append("".join(rng.choice(CHARS) for _ in range(rng.randint(1, 12))))
        else:
            p = rng.choice(PIECES)
            if rng.random() < 0.2 and p:                    # a near miss: one character changed, dropped or doubled
                i = rng.randrange(len(p))
                p = p[:i] + rng.choice(["", rng.choice(CHARS), p[i] * 2]) + p[i + 1:]
            parts.append(p)
    seps = [" ", "", "  ", "\n", "\x0c", " | "]
    return "".join(x + rng.choice(seps) for x in parts)


def as_json(x):
    return json.loads(json.dumps(x))


def lamina_progress(what):
    out = subprocess.run([str(LAMINA), "job", "progress"], input=json.dumps(what), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-400:]
    return json.loads(out.stdout)


def t_progress():
    rng = random.Random(7)
    texts = [random_text(rng) for _ in range(4000)] + PIECES
    got = lamina_progress(texts)
    bad = []
    for t, g in zip(texts, got):
        want = {"info": as_json(rs.parse_progress(t)), "strip": rs.PROGRESS.sub("", t),
                "blank": not rs.PROGRESS.sub("", t).strip()}
        if g != want:
            bad.append((t, g, want))
    assert not bad, f"{len(bad)} differ: {bad[:3]!r}"
    hits = {k: sum(1 for t in texts if k in rs.parse_progress(t)) for k in
            ("snapshot", "total", "snapshot_finished", "downloaded", "chunk", "problem", "planned", "sim", "slices")}
    assert min(hits.values()) > 20, hits
    print(f"        lines with each: {hits}")


def t_clock():
    numbers = [0, 0.4, 0.5, 1.5, 2.5, 59.4, 59.5, 60, 599.5, 3599.4, 3599.5, 3600, 7325.7, 86399.9, 360000, -3]
    words.say("times of a running and of a finished job",
              [f"{n} s: {going}, {took}" for n, (going, took) in zip(numbers, lamina_progress(numbers))])


# ---------------------------------------------------------------------------------------------------- the app
PRINTS = r"""
printf 'Processing snapshot 4\n'
printf '  [partitions 1/8 | 12%%] elapsed 2s, ETA ~14s\r  [partitions 4/8 | 50%%] elapsed 8s, ETA ~8s\r'
printf 'tess\033[1;32m ok\033[0m\n'
printf 'URL:https://x/a [2000000000/2000000000] -> "/d/snap_099.0.hdf5" [1]\nURL:https://x/b [5] -> "/d/groups_099.1.hdf5" [1]\n'
printf '  [3/17] merging\nMISMATCH in chunk 3\n'
printf 'lamina stack | 368/4096 written, ETA 20 h 41 min (about 16:52)\n'
printf 'snapshot 004 processed successfully\n\n   \n'
printf 'processing complete: 1 of 1 snapshots OK\n'
printf 'no newline at the end'
"""
PLAN = r"""
echo '+ /r/run_ps_dtfe.sh -s A-1 -g 64 -m 1 2 3'
echo '== A-1: snapshots 1 2 3'
echo 'Processing snapshot 1'
echo '[partitions 2/2 | 100%] elapsed 1s, done'
echo 'Processing snapshot 2'
"""
BATCHES = r"""
echo 'PS-DTFE processing complete: 2 processed, 0 skipped, 1 failed.'
echo 'PS-DTFE processing complete: 1 processed, 1 skipped, 0 failed, 3 up to date.'
"""


def jobs(tmp):
    """(name, tab, steps, stop_when, files to report) per job; tab 'grids' runs as the Grids tab (sim TNG-A, 2
    snapshots), else the Plots tab."""
    log = tmp / "out" / "job.runlog"
    log.parent.mkdir(parents=True, exist_ok=True)
    nolog = tmp / "missing dir" / "x.runlog"
    # (Windows: bash by its full path, as a bare 'bash' starts System32's WSL launcher there)
    bash = (shutil.which("bash") or "bash") if sys.platform == "win32" else "bash"
    S = lambda label, script, **kw: {"label": label, "argv": [bash, "-c", script], "env": kw.pop("env", {}), **kw}  # noqa: E731
    return [
        ("progress", "plots", [S("progress", PRINTS)], "", []),
        ("progress as a Grids job", "grids", [S("grids", PRINTS)], "", []),
        ("pipeline plan", "plots", [S("pipeline", PLAN, env={"A": "1", "B C": "x y"})], "", []),
        ("two steps", "plots", [S("first", "echo one"), S("second", PLAN)], "", []),
        ("two batches of snapshots", "plots", [S("first", BATCHES), S("second", BATCHES)], "", []),
        ("fail, skip, cannot start", "plots",
         [S("download", "echo Error downloading x; exit 4"), S("merge", "echo never", after="download"),
          {"label": "ghost", "argv": [str(tmp / "no such program")], "env": {}}, S("last", "echo fine")], "", []),
        ("out of memory", "plots", [S("ps", "echo 'std::bad_alloc'; echo 'Killed: 9'; exit 137")], "", []),
        ("run log kept", "plots", [S("tee", "echo attempt one", tee=str(log))], "", [log]),
        ("run log failed", "plots", [S("tee", "echo attempt two; exit 3", tee=str(log))], "", [log]),
        ("run log cannot be written", "plots", [S("tee", "echo x", tee=str(nolog))], "", [nolog]),
        # (stopped once 'started' is a line of the output: the command line shown above it says 'echo started'
        # too, and stopping on that raced the first output line, which a slow start lost on one side only)
        ("stopped", "plots", [S("long", "echo started; sleep 30; echo never", tee=str(log)), S("after", "echo no")],
         "\nstarted", [log]),
        ("empty output", "plots", [S("quiet", "true")], "", []),
    ]


def files_of(paths):
    out = {}
    for p in paths:
        for suffix in ("", ".partial", ".failed"):
            f = Path(str(p) + suffix)
            out[suffix or "log"] = f.read_text() if f.is_file() else None
    return out


def commands(log):
    """The first line of each command that a log says was run."""
    return [ln for ln in log.splitlines() if ln.startswith("$ ")]


def app_texts(tmp, name, tab, steps, stop_when, env=None):
    spec = {"steps": steps, "stop_when": stop_when}
    if tab == "grids":
        spec.update(grids_sim="TNG-A", total_snaps=2, total_known=True)
    f = tmp / "spec.json"
    f.write_text(json.dumps(spec))
    env = env or dict(os.environ, QT_QPA_PLATFORM="offscreen", LAMINA_GUI_NO_NOTIFY="1", LAMINA_REPO=str(REPO))
    out = subprocess.run([str(APP), "--run-steps", str(f)], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, (name, out.stderr[-500:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def python_texts(qa, w, tmp, name, tab, steps, stop_when):
    import time
    from PySide6.QtCore import QEventLoop, QTimer
    import app as A

    def spin(ms):
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    st = [rs.Step(s["label"], s["argv"], dict(s.get("env", {})), tee=s.get("tee", ""), after=s.get("after", ""))
          for s in steps]
    w._last_log_path = ""
    if tab == "grids":
        w._begin(st, A.GRIDS, rs.RunSpec(sim="TNG-A", snapshots=[1, 2]), None)
    else:
        w._begin(st, A.PLOTS, rs.PlotSpec(sets=[]), None)
    t0 = time.time()
    stopped = False
    while w._job_t0 is not None and time.time() - t0 < 120:
        if stop_when and not stopped and stop_when in w.log.toPlainText():
            w.stop_run()
            stopped = True
        spin(50)
    b = w.bar
    return {"log": w.log.toPlainText(), "bar": [b.minimum(), b.maximum(), b.value()], "last_log_path": w._last_log_path}


def t_app(qa, w, tmp):
    bad = []
    for name, tab, steps, stop_when, files in jobs(tmp):
        for p in files:
            for suffix in ("", ".partial", ".failed"):
                Path(str(p) + suffix).unlink(missing_ok=True)
        if files and name == "run log failed":
            files[0].write_text("OLD")
        got = app_texts(tmp, name, tab, steps, stop_when)
        got_files = files_of(files)
        for p in files:
            for suffix in ("", ".partial", ".failed"):
                Path(str(p) + suffix).unlink(missing_ok=True)
        if files and name == "run log failed":
            files[0].write_text("OLD")
        want = python_texts(qa, w, tmp, name, tab, steps, stop_when)
        want_files = files_of(files)
        got, want = ({"commands": commands(d["log"]), "bar": d["bar"][:3], "last_log_path": d["last_log_path"]} for d in (got, want))
        if got != want or got_files != want_files:
            bad.append((name, {k: (got[k], want[k]) for k in got if got[k] != want[k]},
                        (got_files, want_files) if got_files != want_files else ""))
    assert not bad, "\n".join(repr(b) for b in bad)


def panel_lines(d):
    """The run panel after a job, as lines of the golden file (the program's own traceback and the clock left out)."""
    log = re.sub(r"Traceback \(most recent[\s\S]*?(?=\n\n|\Z)", "(the program's traceback)", d["log"])
    assert d["clock"].startswith("took ") or not d["bar"][2], d["clock"]
    return ([f"log | {ln}" for ln in log.splitlines()]
            + [f"{name}: {d[k]}" for k, name in (("status", "status"), ("snap_label", "count"), ("banner", "banner")) if d[k]]
            + [f"bar: {d['bar'][4]}"])


def t_panel_words(tmp):
    env = plain_env(tmp, LAMINA_GUI_NO_NOTIFY=1)
    for name, tab, steps, stop_when, _files in jobs(tmp):
        words.say(f"run panel: {name}", panel_lines(app_texts(tmp, name, tab, steps, stop_when, env)))


# a step that starts a program of its own (its pid in a file) and waits for it, as the run scripts do
LONG = """echo 'Processing snapshot 4'; echo '[partitions 3/8 | 37%] elapsed 3s, ETA ~5s'
sleep 60 & echo $! > "{pid}"; echo READY; wait $!"""       # (the step ends as its program does, whichever of the two Stop reaches first)


def app_run(tmp, script, repo=None, more_env=None, tee="own.runlog", **spec):
    f = tmp / "spec.json"
    bash = (shutil.which("bash") or "bash") if sys.platform == "win32" else "bash"
    steps = [{"label": "long", "argv": [bash, "-c", script], "tee": tee and str(tmp / tee)}]
    f.write_text(json.dumps({"steps": steps, **spec}))
    env = plain_env(tmp, LAMINA_GUI_NO_NOTIFY=1, **({"LAMINA_REPO": repo} if repo else {}), **(more_env or {}))
    out = subprocess.run([str(APP), "--run-steps", str(f)], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, (spec, out.returncode, out.stderr[-500:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def alive(pid):
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(r) and not r.startswith("Z")


def t_stop_anywhere(tmp):
    """A job while Explore is shown: the status bar has its name, bar, time left and Stop, there and in the Run menu; the
    window closed: a question first ('no' lets the job go on), then the job is stopped as Stop does, with every program it
    started, and only then the window goes. Its log is a stopped run's, also where the script ends with status 0."""
    pid = tmp / "pid"
    said = []
    for by, tab, trap in (("strip", 4, ""), ("menu", 4, "trap 'exit 0' TERM; "), ("close", 1, "")):
        pid.unlink(missing_ok=True)
        got = app_run(tmp, trap + LONG.format(pid=pid), title="Grids of A", tab=tab, stop_when="\nREADY", stop_by=by)
        left = got["strip"].pop("time")
        assert left and got["strip"] == {"shown": True, "name": "Grids of A", "bar": [0, 8, 3], "stop": True}, (by, got["strip"])
        assert got["tab"] == tab and not got["after"]["shown"], (by, got)
        words.say(f"status bar during a job, stopped by {by}", [f"time left: {left}", f"status after it: {got['status']}"])
        assert not alive(int(pid.read_text())), f"{by}: the program the step started is still there"
        assert got["last_log_path"].endswith(".runlog.failed") and not (tmp / "own.runlog").exists(), (by, got["last_log_path"])
        if by == "close":                               # [window gone, job going] after no, after yes
            assert got["closed"] == [[False, True], [True, False]], got["closed"]
        said.append(by)
    return ", ".join(said)


def t_driver_log(tmp):
    """Open log after a job on a simulation, whose driver keeps the whole log beside the grids: that run's, and the failed one's
    after a run that failed."""
    folder = tmp / "driver's"
    folder.mkdir(exist_ok=True)
    root = (folder / "ps_output").as_posix()
    run = f"""echo "   output            : {root}"; sleep 0.1; echo whole > "{root}.runlog.partial"; echo on; sleep 0.1; mv "{root}.runlog.partial" "{root}.runlog"""
    got = [app_run(tmp, run + end, tee="")["last_log_path"] for end in ('"', '.failed"; exit 1', '"')]
    assert got == [f"{root}.runlog", f"{root}.runlog.failed", f"{root}.runlog"], got


def t_time_left(tmp):
    """The time left beside a job's name: the running snapshot's own while it says one, a snapshot that was up to date not
    in the mean of the others, and the time that passed once the last one takes longer than they did."""
    first = "echo 'Processing snapshot 4...'; {}; echo 'Processing snapshot 5...'; "
    eta = "echo '[partitions 1/100 | 1%] elapsed 12s, ETA ~20m 5s'; "
    said = []
    for what, total, script, want in (
            ("its own", 2, first.format("sleep 1") + eta + "sleep 2.5; ", r"~20 min left$"),
            ("skipped", 3, first.format("echo '  Snapshot 4 up to date'") + "sleep 4; echo 'Processing snapshot 6...'; ", r"~[34] s left$"),
            ("too long", 2, first.format("sleep 1") + "sleep 2.5; ", r"0:0[3-9]\b")):
        got = app_run(tmp, script + "echo READY; sleep 60", title="Grids of A", tab=4, stop_when="\nREADY", stop_by="strip",
                      total_snaps=total, total_known=True, grids_sim="A")["strip"]["time"]
        assert re.match(want, got), (what, got)
        said.append(got)
    return ", ".join(said)


def t_stack(tmp):
    """A slice stack's own output, as the app reads it: the slices written, of the whole stack also where it goes on with one,
    and the time left; those lines move the bar and stay out of the log."""
    if not (REPO / "PS-DTFE").is_file():
        raise Skip("PS-DTFE is not built")
    snap, out = tmp / "stack.hdf5", tmp / "a stack"
    subprocess.run([str(LAMINA), "demo-snapshot", "--n", "16", "--out", str(snap)], check=True, capture_output=True)
    argv = [str(LAMINA), "stack", "--combined", str(snap), "--method", "exact", "--nu", "16", "--slices", "16", "--fields", "density",
            "--slices-per-run", "4", "--no-voids", "--cache", str(tmp / "stack cache"), "-o", str(out)]
    env = plain_env(tmp, LAMINA_VERBOSE=1, LAMINA_GUI_NO_NOTIFY=1)
    first = subprocess.run([*argv, "--max-slices", "4"], check=True, capture_output=True, text=True, env=env).stdout.splitlines()
    got = [g["info"] for g in lamina_progress(first)]
    seen = [(*g["slices"], bool(g["slices_eta"])) for g in got if "slices" in g]
    assert seen == [(k, 16, k < 4) for k in range(1, 5)], (seen, first)
    more = "LAMINA_VERBOSE=1 " + shlex.join([*argv, "--max-slices", "4"]) + "; echo READY; sleep 60"
    d = app_run(tmp, more, title="Stack", tab=4, stop_when="\nREADY", stop_by="strip")
    assert d["strip"]["bar"] == [0, 16, 8] and "8/16 slices written" in d["log"], (d["strip"], d["log"])
    assert not re.search(r"^slices \d", d["log"], re.M), d["log"]
    verbose = subprocess.run([*argv[:-1], str(tmp / "another stack")], check=True, capture_output=True, text=True,
                             env={**env, "LAMINA_VERBOSE": "2"}).stdout.splitlines()
    assert [g["info"]["slices"] for g in lamina_progress(verbose) if "slices" in g["info"]][-1] == [16, 16], verbose


def t_figures(tmp):
    """The Figures tab while a job draws: its list grows by itself, the newest first; the chosen figures stay chosen and the list
    stays where it was scrolled to. An older run's picture is not among them."""
    figs = tmp / "drawn figures"
    figs.mkdir(exist_ok=True)
    pic = tmp / "one pixel.png"
    pic.write_bytes(bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010800000000" "3a7e9b55" "0000000a49444154789c63600000000200" "01"
                                  "48afa471" "0000000049454e44ae426082"))
    shutil.copy(pic, figs / "older.png")
    os.utime(figs / "older.png", (1e9, 1e9))
    draw = "; ".join(f'sleep {1.2 if k == 3 else 0.6}; cp "{pic}" "{figs}/drawn {k}.png"' for k in range(6))
    got = app_run(tmp, draw + "; sleep 1.5", title="Plots of A", tab=3, figures="", more_env={"LAMINA_FIGURES_ROOT": figs})["figures"]
    seen = [g for g in got if g["running"] and g["names"]]
    name = "drawn {}.png".format
    lists = [g["names"] for i, g in enumerate(seen) if not i or g["names"] != seen[i - 1]["names"]]
    assert lists == [[name(k) for k in range(len(l) - 1, -1, -1)] for l in lists] and len(lists) > 3 and len(lists[-1]) == 6, lists
    after = [g for g in seen if len(g["names"]) > 3]
    assert {tuple(g["chosen"]) for g in after} == {(name(1), name(0))} and {g["top"] for g in after} == {name(1)}, after
    return f"{len(lists)} lists"


def t_problems(tmp):
    """The log's '!' and the status text's link stop at the lines the status counts, and at no other."""
    lines = ["warning: thin", "MISMATCH in chunk 3", "it failed once", "Problem: Can't find x", "x: NOT deleting the parts"]
    (tmp / "problems.txt").write_text("\n".join(lines) + "\n")
    got = app_run(tmp, f'cat "{tmp / "problems.txt"}"', problems=4)
    assert got["link"], got["status"]
    words.say("status after a job with three problem lines", got["status"])
    assert got["problems"] == [lines[1], lines[3], lines[4], lines[1]], got["problems"]


def t_demo_refused(tmp):
    """The demo without the programs: why it did not start, and the next job does not open it."""
    empty = tmp / "no programs"
    empty.mkdir(exist_ok=True)
    got = app_run(tmp, "true", repo=empty, demo=True)
    assert not got["demo"]["running"] and got["demo"]["banner"] and got["tab"] != 4, (got["demo"], got["tab"])
    words.say("the demo without the programs", [f"banner: {got['demo']['banner']}", f"status after the next job: {got['status']}"])


# ---------------------------------------------------------------------------------------------------- the queue
def queue_root(tmp):
    """A data root with one simulation: snapshot 4 has (empty) grids, so a Plots job of it runs its script (and
    fails fast on the empty files); snapshot 5 has none."""
    root = tmp / "q root"
    for n in (4, 5):
        d = root / "TNG50" / "TNG50-3-Dark" / f"snapdir_{n:03d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"combined_{n:03d}.hdf5").write_bytes(b"")
    for ext in ("a_den", "a_vel"):
        (root / "TNG50" / "TNG50-3-Dark" / "snapdir_004" / f"ps_output.{ext}").write_bytes(b"")
    bare = root / "TNG50" / "TNG50-4-Dark" / "snapdir_004" / "combined_004.hdf5"          # (without initial positions)
    if not bare.exists():
        import h5py
        bare.parent.mkdir(parents=True)
        subprocess.run([str(LAMINA), "demo-snapshot", "--n", "8", "--out", str(bare)], check=True, capture_output=True)
        with h5py.File(bare, "r+") as h:
            del h["PartType1/InitialCoordinates"]
    return root


def random_entries(rng, root):
    kinds = ["grids", "pipeline", "custom", "data", "plots"]
    states = ["waiting", "waiting", "running", "done", "failed", "stopped", "skipped"]
    out = []
    for i in range(160):
        kind = rng.choice(kinds + ["nope"] if rng.random() < 0.05 else kinds)
        spec = {"data_root": rng.choice(["", str(root), str(root / "missing")])}
        if kind in ("grids", "plots", "data"):
            spec.update(sim=rng.choice(["", "TNG50-3-Dark"]), snapshots=rng.sample([4, 5, 99], rng.randint(0, 2)))
        if kind == "pipeline":
            spec.update(sims=rng.sample(["TNG50-3-Dark", "TNG100-3"], rng.randint(0, 2)))
        if kind == "plots":
            spec.update(sets=rng.sample(["fields", "voidcat", "voidpop", "spectrum"], rng.randint(0, 2)))
        if kind in ("grids", "pipeline", "custom") and rng.random() < 0.5:
            spec["advanced"] = rng.choice([{"gpu": "cpu"}, {"partition": 4, "bogus": 1}, {"max_concurrent": -3}, {},
                                           {"mem_budget_gb": 12.5, "nsub": 3}, "not a dict"])
        if rng.random() < 0.2:
            spec["no_such_setting"] = 1
        e = {"kind": kind, "spec": spec, "title": f"job {i}", "state": rng.choice(states),
             "note": rng.choice(["", "", "took 3 s", "1/2 steps OK"])}
        if rng.random() < 0.05:
            e.pop(rng.choice(["kind", "spec"]))
        if rng.random() < 0.05:
            e["extra"] = "dropped"
        out.append(e)
    return out


def lamina_queue(entries, env):
    pr = subprocess.run([str(LAMINA), "job", "queue", "--python", rs.PYTHON], input=json.dumps(entries),
                        capture_output=True, text=True, timeout=300, env=env)
    assert pr.returncode == 0, pr.stderr[-500:]
    return json.loads(pr.stdout)


def t_queue_entries(tmp):
    import app  # noqa: F401  (the launcher's app module loaded, as the queue tab runs in it)
    entries = random_entries(random.Random(11), queue_root(tmp))
    got = lamina_queue(entries, {**os.environ, "LAMINA_REPO": str(REPO)})
    want = []
    for e in entries:
        try:
            want.append(rs.QueuedJob.from_dict(e))
        except (TypeError, ValueError):
            want.append(None)
    assert [g["ok"] for g in got["entries"]] == [j is not None for j in want], "which entries read"
    read = [j for j in want if j is not None]
    for g, j in zip([g for g in got["entries"] if g["ok"]], read):
        a, b = g["dict"], as_json(j.to_dict())
        assert (a["kind"], a["title"], a["state"]) == (b["kind"], b["title"], b["state"]), (a, b)
        diff = _job_reports.settings_differ({a["kind"]: a["spec"]}, {b["kind"]: b["spec"]})
        assert not diff, (a["title"], diff[:3])
    assert got["next_waiting"] == rs.next_waiting(read), got["next_waiting"]
    print(f"        {len(read)} of {len(entries)} entries read")


def t_queue_kept(tmp):
    """A job of the Grids or the Data tab in the queue keeps every setting of its own; one that an older version queued runs as it did then: its
    tessellations kept, an own file's run alone and with every stream average."""
    base = {"grid": 256, "fields": ["density_a"], "quality": "fast", "run_mode": "gentle", "caustic_cusps": True, "start_over": True,
            "scratch_dir": "/s", "tess_folder": "/t", "keep_tess": True, "brick_grids": False, "mean_field_extra": "potential",
            "stream_twins": "shear", "density_weighted": "velocity", "output_prefix": "p", "advanced": {"partition": 2, "nsub": 3}}
    tng = {"tng_fields": "tng_potential gas_density"}
    full = {"grids": {**base, **tng, "sim": "A", "snapshots": [4], "slice_plane": "/x/p.bin"},
            "pipeline": {**base, **tng, "sims": ["A", "B"], "snapshots": [4, 50], "slice": True, "nu": 1024, "axis": "x", "center": "3", "planes": 3,
                         "thickness": 1.5, "window": "1 2 3 4", "maps": {"smooth_px": 2.0}},
            "custom": {**{k: v for k, v in base.items() if k != "output_prefix"}, "input_file": "/x/y.hdf5", "output_dir": "/o", "output_name": "n",
                       "elements": "quadratic", "lattice_sites": "ids", "cell_streams": 8, "flat_tets": True, "window": [1, 2, 1, 2, 1, 2], "after_steps": True},
            "data": {"sim": "A", "snapshots": [4], "download_snapshots": False, "merge_snapshots": False, "tng_fields": True}}
    jobs = {}
    for kind, spec in full.items():
        pr = subprocess.run([str(LAMINA), "job", kind], input=json.dumps([spec]), capture_output=True, text=True, env=plain_env(tmp))
        assert pr.returncode == 0, pr.stderr
        jobs[kind] = json.loads(pr.stdout)[0]["dict"]
        lost = {k: v for k, v in spec.items() if jobs[kind].get(k, True) != v and k != "maps"}
        assert not lost, (kind, lost)
    entries = [{"kind": k, "spec": d, "title": k, "state": "waiting", "note": ""} for k, d in jobs.items()]
    for got in lamina_queue(entries, plain_env(tmp))["entries"]:
        kind = got["dict"]["kind"]
        assert got["dict"]["spec"] == jobs[kind], {k: (v, got["dict"]["spec"].get(k)) for k, v in jobs[kind].items() if got["dict"]["spec"].get(k) != v}
    old = [{**e, "spec": {k: v for k, v in e["spec"].items() if k not in ("keep_tess", "after_steps", "stream_twins")}} for e in entries]
    for got in lamina_queue(old, plain_env(tmp))["entries"]:
        spec = got["dict"]["spec"]
        if got["dict"]["kind"] == "custom":
            assert spec["after_steps"] is False and spec["stream_twins"] == "all", spec
        elif got["dict"]["kind"] != "data":
            assert spec["keep_tess"] is True, spec


def t_queue_device(tmp):
    """A job queued with a Device: the setting goes, and a waiting one that asked for the GPU says that it runs on the CPU."""
    said = "the GPU deposit was removed: this runs on the CPU"
    cases = [(False, "waiting", "", ""), (True, "waiting", "", said), ("mixed", "waiting", "", said), (True, "waiting", "own", "own"), (True, "done", "", "")]
    entries = [{"kind": kind, "spec": {"sim": "A", "snapshots": [4], "advanced": {"gpu": gpu, "partition": 2}}, "title": "x", "state": state, "note": note}
               for kind in ("grids", "custom") for gpu, state, note, _ in cases]
    for e, got, want in zip(entries, lamina_queue(entries, plain_env(tmp))["entries"], [c[3] for c in cases] * 2):
        d = got["dict"]
        assert got["ok"] and d["note"] == want and d["spec"]["advanced"] == {"partition": 2}, (e, d)


def t_tng_job(tmp):
    """TNG's own fields from the Runs tab's 'Make missing files…', in the job of the mean-field grids: alone, beside them, kept in a
    saved queue; without the density that they lie beside, or of an unknown name."""
    root = tmp / "tng job" / "ps_output"
    root.parent.mkdir(exist_ok=True)
    for grid in ("a_den", "a_vel"):
        Path(f"{root}.{grid}").touch()
    specs = [{"root": str(root), "title": "T", "defaults": False, "tng": "tng_potential gas_density"},
             {"root": str(root), "title": "T", "extra": "potential", "tng": "tng_potential"},
             {"root": str(root.parent / "none"), "title": "T", "defaults": False, "tng": "gas_density"},
             {"root": str(root), "title": "T", "tng": "gas"}]
    got = lamina_queue([{"kind": "meanfield", "spec": s, "title": "T", "state": "waiting", "note": ""} for s in specs], plain_env(tmp))["entries"]
    assert [g["dict"]["spec"] for g in got] == specs, got
    run = [[ln.split("/lamina ", 1)[1] for ln in g["detail"].splitlines() if "/lamina " in ln] for g in got]
    fields, grids = f"tng-fields '{root}' --fields ", f"meanfield '{root}'"
    assert run[:2] == [[fields + "tng_potential,gas_density"], [grids + " --extra potential", fields + "tng_potential"]], run
    assert "density grid is gone" in got[2]["detail"] and "velocity" not in got[2]["detail"] and "gone" not in got[0]["detail"], got[2]["detail"]
    assert not run[3] and "unknown field 'gas'" in got[3]["detail"], got[3]["detail"]


def t_queue_words(tmp):
    got = lamina_queue(random_entries(random.Random(11), queue_root(tmp)), plain_env(tmp))
    read = [g for g in got["entries"] if g["ok"]]
    words.say("queue: how many", got["counts"])
    words.messages("queue: rows", (g["line"] for g in read))
    words.messages("queue: tips", (ln for g in read for ln in g["tip"].splitlines()))
    words.messages("queue: details", (ln for g in read for ln in g["detail"].splitlines() if "=" not in ln.split(" ")[0]))


def queue_jobs(root):
    """Saved queues to run: (name, entries, options)."""
    sim = "TNG50-3-Dark"
    plot_ok = {"data_root": str(root), "sim": sim, "snapshots": [4], "sets": ["fields"]}
    plot_none = {"data_root": str(root), "sim": sim, "snapshots": [], "sets": ["fields"]}
    data_none = {"data_root": str(root), "sim": sim, "snapshots": [4], "download_snapshots": False,
                 "merge_snapshots": False}
    E = lambda kind, spec, title, state="waiting": {"kind": kind, "spec": spec, "title": title, "state": state,  # noqa: E731
                                                   "note": ""}
    mixed = [E("plots", plot_none, "no snapshots"), E("data", data_none, "nothing to download"),
             E("plots", plot_ok, "fields of 004"), E("plots", plot_ok, "fields again"),
             E("plots", plot_ok, "already done", "done")]
    return [("stop on fail", mixed, {"stop_on_fail": True}),
            ("keep going", mixed, {"stop_on_fail": False}),
            ("unreadable and running", [E("grids", {"data_root": str(root / "missing"), "sim": sim, "snapshots": [4]},
                                          "missing data folder, Fast"),
                                        E("plots", plot_none, "was running", "running")], {"stop_on_fail": False}),
            ("no initial positions when its turn comes", [E("grids", {"data_root": str(root), "sim": "TNG50-4-Dark", "snapshots": [4], "grid": 16},
                                                            "grids of 004")], {"stop_on_fail": False}),
            ("not started", mixed, {"start": False})]


def python_queue(qa, w, entries, opts):
    import time
    from PySide6.QtCore import QEventLoop, QTimer

    def spin(ms):
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    w.queue = []
    for e in entries:
        try:
            w.queue.append(rs.QueuedJob.from_dict(json.loads(json.dumps(e))))
        except (TypeError, ValueError):
            pass
    w.q_stop_on_fail.setChecked(opts.get("stop_on_fail", True))
    w.q_wait.setChecked(opts.get("wait", False))
    w._wait_poll_ms = 200
    w.log.clear()
    w.status.setText("Idle")
    w._refresh_queue()

    def texts():
        return {"states": [j.state for j in w.queue]}
    out = {"before": texts()}
    if opts.get("start", True):
        w.start_queue()
        t0, idle = time.time(), 0
        while idle < 4 and time.time() - t0 < 300:
            idle = idle + 1 if (not w._queue_running and w.proc is None and w._job_t0 is None) else 0
            spin(50)
    out["after"] = texts()
    out["commands"] = commands(w.log.toPlainText())
    w.queue = []
    w._refresh_queue()
    return out


def app_queue(tmp, entries, opts, env):
    f = tmp / "queue.json"
    f.write_text(json.dumps({"queue": entries, "wait": False, **opts}))
    pr = subprocess.run([str(APP), "--run-queue", str(f)], capture_output=True, text=True, env=env, timeout=600)
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout.strip().splitlines()[-1])


def native_env():
    return dict(os.environ, QT_QPA_PLATFORM="offscreen", LAMINA_GUI_NO_NOTIFY="1", LAMINA_REPO=str(REPO), PYTHON=rs.PYTHON)


def t_queue_runs(qa, w, tmp):
    bad = []
    for name, entries, opts in queue_jobs(queue_root(tmp)):
        d = app_queue(tmp, entries, opts, native_env())
        got = {k: {"states": [r["state"] for r in d[k]["rows"]]} for k in ("before", "after")}
        got["commands"] = commands(d["panel"]["log"])
        want = python_queue(qa, w, entries, opts)
        if got != want:
            bad.append((name, {p: (got[p], want[p]) for p in got if got[p] != want[p]}))
    assert not bad, "\n".join(repr(b)[:3000] for b in bad)


def t_queue_run_words(tmp):
    def lines(part):
        out = [f"tab: {part['tab']}", f"button {part['button']}"]
        for r in part["rows"]:                           # (a finished job's note ends with how long it took)
            said = [f"- {r['text']}", f"    tip: {r['tip']}".replace("\n", " / "), *(f"    | {ln}" for ln in r["detail"].splitlines())]
            out += [re.sub(r", took \d+(?:m \d+s|h \d+m| s)", ", took T", ln) for ln in said]
        return out
    first = None
    for name, entries, opts in queue_jobs(queue_root(tmp)):
        d = app_queue(tmp, entries, opts, plain_env(tmp, LAMINA_GUI_NO_NOTIFY=1))
        words.say(f"queue, {name}: before", lines(d["before"]), beside=first)
        first = first or f"queue, {name}: before"
        words.say(f"queue, {name}: after", lines(d["after"]), beside=f"queue, {name}: before")
        words.say(f"queue, {name}: run panel", panel_lines(d["panel"]) if opts.get("start", True) else d["panel"]["status"])


def t_queue_by_itself(tmp):
    """The queue without a press: an added job starts at once, the next after it; paused, it waits; a stopped or a failed
    job pauses it while others wait, and can be run again; a single job ends with its own words; a simulation that runs
    elsewhere is waited for."""
    import numpy as np
    root = queue_root(tmp)
    ok = []
    for k in range(3):
        d = tmp / f"by itself {k}"
        d.mkdir(exist_ok=True)
        np.arange(32 ** 3, dtype=np.float32).tofile(d / "ps_output.a_den")
        ok.append({"kind": "copies", "spec": {"root": str(d / "ps_output"), "title": f"run {k}"}, "title": "", "state": "waiting"})
    bad = {"kind": "plots", "spec": {"data_root": str(root), "sim": "TNG50-3-Dark", "snapshots": [4], "sets": ["fields"]},
           "title": "", "state": "waiting"}
    idle, pause, resume = {"idle": True}, {"press": "Pause queue"}, {"press": "Resume queue"}

    def go(name, do, queue=(), bin_=None, said=False, **opts):
        env = plain_env(tmp, LAMINA_GUI_NO_NOTIFY="" if said else 1)
        if bin_:
            env["PATH"] = f"{bin_}{os.pathsep}{env['PATH']}"
        d = app_queue(tmp, list(queue), {"start": False, "do": do, **opts}, env)["done"]
        words.say(name, [f"{'/'.join(x['states']) or 'empty'}; {x['tab']}" + ("" if x["running"] else f"; {x['status']}") for x in d])
        return [x["states"] for x in d]
    W, R, D, F, S = "waiting", "running", "done", "failed", "stopped"
    assert go("two jobs added, then one", [{"add": ok[0]}, {"add": ok[1]}, idle, {"add": ok[2]}, idle]) == [[R], [R, W], [D, D], [D, D, R], [D, D, D]]
    assert go("paused first, then resumed", [pause, {"add": ok[0]}, {"add": ok[1]}, idle, resume, idle]) == [[], [W], [W, W], [W, W], [R, W], [D, D]]
    assert go("paused while a job runs", [{"add": ok[0]}, pause, {"add": ok[1]}, idle, resume, idle]) == [[R], [R], [R, W], [D, W], [D, R], [D, D]]
    assert go("a job that fails, another waiting", [{"add": bad}, {"add": ok[0]}, idle]) == [[R], [R, W], [F, W]]
    assert go("a job started with Run, another added", [{"run": ok[0]}, {"add": ok[1]}, idle]) == [[], [W], [D]]
    assert go("Stop, another waiting", [{"add": bad}, {"add": ok[0]}, {"stop": True}, idle]) == [[R], [R, W], [R, W], [S, W]]
    assert go("Stop, nothing waiting", [{"add": bad}, {"stop": True}, idle, {"add": ok[0]}, idle]) == [[R], [R], [S], [S, R], [S, D]]
    assert go("the last session's queue", [idle, resume, idle], ok[:2]) == [[W, W], [R, W], [D, D]]
    first, again = {"row": 0}, {"press": "Run again"}
    assert go("a failed job run again", [{"add": bad}, {"add": ok[0]}, idle, first, again, resume, idle]) == \
        [[R], [R, W], [F, W], [F, W], [W, W], [R, W], [F, W]]
    assert go("a stopped job run again, a finished one not", [{"add": bad}, {"stop": True}, idle, first, again, idle, {"add": ok[0]},
                                                              idle, {"row": 1}, again]) == \
        [[R], [R], [S], [S], [R], [F], [F, R], [F, D], [F, D], [F, D]]
    # the red box: a job's button answers for that job, the other's failure stays until the box is closed
    (tmp / "out of memory.hdf5").write_bytes(b"no snapshot")       # (its name in the log is what the button is for)
    own = {"kind": "custom", "spec": {"input_file": str(tmp / "out of memory.hdf5"), "estimator": "dtfe", "grid": 8, "output_dir": str(tmp)},
           "title": "", "state": "waiting"}
    red = [x["red"] for x in app_queue(tmp, [], {"start": False, "do": [{"run": bad}, idle, {"run": own}, idle, {"press": "Check memory"}, {"press": "Dismiss"}]},
                                       plain_env(tmp, LAMINA_GUI_NO_NOTIFY=1))["done"]]
    assert "Out of memory" in red[3] and "Field maps: " in red[3] and "Out of memory" not in red[4] and "Field maps: " in red[4] and not red[5], red
    # a pause that a job caused ends once no job waits, one the user chose stays; each says how many wait
    noted = tmp / "noted bin" / ("osascript" if sys.platform == "darwin" else "notify-send")
    noted.parent.mkdir(exist_ok=True)
    noted.write_text(f"#!/bin/sh\necho \"$*\" >> '{tmp / 'noted.txt'}'\n")
    noted.chmod(0o755)
    gone = {"kind": "copies", "spec": {"root": str(tmp / "gone" / "ps_output"), "title": "gone"}, "title": "", "state": "waiting"}
    remove = {"press": "Remove"}
    assert go("a job that cannot start, another waiting, both removed", [{"add": ok[0]}, {"add": gone}, {"add": ok[1]}, idle, {"row": 2}, remove,
                                                                        {"row": 1}, remove, {"add": ok[2]}, idle], bin_=noted.parent, said=True) == \
        [[R], [R, W], [R, W, W], [D, "skipped", W], [D, "skipped", W], [D, "skipped"], [D, "skipped"], [D], [D, R], [D, D]]
    until = time.monotonic() + 20                        # (the notification is a process of its own)
    while not (tmp / "noted.txt").is_file() and time.monotonic() < until:
        time.sleep(0.1)
    assert "Queue paused" in (tmp / "noted.txt").read_text() and "could not start" in (tmp / "noted.txt").read_text()
    assert go("paused, two jobs added and removed", [pause, {"add": ok[0]}, {"add": ok[1]}, remove, remove, {"add": ok[2]}]) == \
        [[], [W], [W, W], [W], [], [W]]
    elsewhere = tmp / "beside" / "lamina"                # a copy of bash as 'lamina twin <folder>'
    elsewhere.parent.mkdir(exist_ok=True)
    shutil.copy(shutil.which("bash"), elsewhere)
    if sys.platform == "darwin":
        subprocess.run(["codesign", "-f", "-s", "-", str(elsewhere)], check=True, capture_output=True)
    pgrep = tmp / "beside bin" / "pgrep"                 # (which finds this one alone)
    pgrep.parent.mkdir(exist_ok=True)
    grids = {"kind": "grids", "spec": {"data_root": str(root), "sim": "TNG50-4-Dark", "snapshots": [4], "grid": 16}, "title": "", "state": W}
    for name, what, *more in (("a twin made in a terminal", "twin", str(tmp / "a twin")),
                              ("a batch of grids in a terminal", "run", "ps", "-s", "TNG50-4-Dark", "50", "67")):
        (elsewhere.parent / what).write_text("sleep 6\n")
        other = subprocess.Popen([str(elsewhere), what, *more], cwd=elsewhere.parent)
        pgrep.write_text(f"#!/bin/sh\nkill -0 {other.pid} && echo {other.pid} lamina\n")
        pgrep.chmod(0o755)
        threading.Thread(target=other.wait, daemon=True).start()
        assert go(name, [{"add": grids}, idle], bin_=pgrep.parent, wait=True) == [[W], ["skipped"]]


def t_custom_sidecar(qa, w, tmp):
    """The first-run demo queued as a Custom job: generated, run, and its settings kept beside the outputs
    ('demo.gui.json', written at the start and again at the end): the Qt app's file == the launcher's."""
    out = tmp / "demo out"
    # (queued by this version, with the steps after the run; the averages of the streams' own gradients, which the launcher's wrote)
    demo = {**rs.demo_spec(out).to_dict(), "after_steps": True, "stream_twins": "all"}
    entries = [{"kind": "custom", "spec": demo, "title": "demo", "state": "waiting", "note": ""}]
    side = out / "demo.gui.json"
    got = {}
    for who in ("app", "python"):
        shutil.rmtree(out, ignore_errors=True)
        if who == "app":
            app_queue(tmp, entries, {"stop_on_fail": True}, native_env())
        else:
            python_queue(qa, w, entries, {"stop_on_fail": True})
        assert side.is_file(), who
        got[who] = (json.loads(side.read_text()), sorted(p.name for p in out.iterdir()))
    assert got["app"][1] == got["python"][1], got
    diff = _job_reports.settings_differ({"custom": got["app"][0]}, {"custom": got["python"][0]})
    assert not diff, diff
    return f"{len(got['app'][1])} files"


def t_copies_job(tmp):
    """The Runs tab's 'Make missing files…', its copies, as a queued job (lamina-only, no launcher twin): lamina coarse, then lamina
    bricks with the drivers' 100 GB floor (here --keep-free-gb is met by asking for a tiny grid on the test disk, so
    the copy is written whatever the disk holds: a refusal is a note, not a failure)."""
    import numpy as np
    d = tmp / "copies"
    d.mkdir(exist_ok=True)
    root = d / "ps_output"
    np.arange(32 ** 3, dtype=np.float32).tofile(f"{root}.a_den")
    entries = [{"kind": "copies", "spec": {"root": str(root), "title": "copies test"}, "title": "copies test",
                "state": "waiting", "note": ""}]
    got = app_queue(tmp, entries, {"stop_on_fail": True}, native_env())
    log = got["panel"]["log"]
    assert f"lamina coarse {root}" in log and f"lamina bricks {root} --keep-free-gb 100" in log, log[-1500:]
    row = got["after"]["rows"][0]
    assert row["state"] == "done" and "lamina coarse" in row["detail"], row
    made = (d / "bricks" / "ps_output.a_den").is_file()
    assert made or "no fast-read copies" in log, log[-1500:]
    return f"{row['text']}; fast-read copy {'written' if made else 'refused by the disk floor (a note)'}"


def app_part():
    if not APP.is_file():
        raise Skip("./lamina-app is not built (make lamina-app)")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as e:
        raise Skip(f"PySide6 is not importable ({e})")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["LAMINA_GUI_NO_NOTIFY"] = "1"
    import app as A
    qa = QApplication.instance() or QApplication([])
    w = A.MainWindow(rs.RunSpec(), remember=False, plots=rs.PlotSpec(sets=[]))
    w.show()
    qa.processEvents()
    tmp = TMP / "app"
    tmp.mkdir(exist_ok=True)
    check("160 saved queue entries: the same ones read, with the launcher's settings and state (lamina job queue)",
          lambda: t_queue_entries(tmp), required=True)
    check("a queued job of the Grids tab keeps every setting; an older version's runs as it did", lambda: t_queue_kept(tmp), required=True)
    check("a queued job with a Device: it runs on the CPU, and says so where it asked for the GPU", lambda: t_queue_device(tmp), required=True)
    check("TNG's own fields as a queued job of the Runs tab", lambda: t_tng_job(tmp), required=True)
    words.check("what the Queue tab says of them", lambda: t_queue_words(tmp), required=True)
    check("4 saved queues run by the Qt app and by the launcher: skipped and empty jobs, a failing job with and without "
          "'stop on fail', a missing data folder, a job left running; the states and the commands run",
          lambda: t_queue_runs(qa, w, tmp), required=True)
    words.check("what the Queue tab, the log and the status say of them before and after", lambda: t_queue_run_words(tmp), required=True)
    words.check("jobs added to an idle, a busy and a paused queue: which run, and what the tab and the status say",
                lambda: t_queue_by_itself(tmp), required=True)
    check("11 jobs through the Qt app's run panel and the PySide6 launcher's: the same commands, progress bar, newest "
          "run log and run-log files (kept, failed, cannot be written, stopped mid-run)", lambda: t_app(qa, w, tmp),
          required=True)
    words.check("what the run panel says of them: log, status, counts, banner", lambda: t_panel_words(tmp), required=True)
    words.check("a job while Explore is shown: name, bar, time left and Stop in the status bar, Stop in the Run menu; the window "
          "closed: a question, then every program of the job ended first", lambda: t_stop_anywhere(tmp), required=True, windows=None)
    check("the time left in the status bar: the running snapshot's own, no mean over skipped ones, elapsed past the others' "
          "pace", lambda: t_time_left(tmp), required=True)
    check("Open log: the whole log that a simulation's grids keep beside them, the failed run's after one that failed", lambda: t_driver_log(tmp),
          required=True)
    check("a slice stack's progress, as the tool prints it", lambda: t_stack(tmp), required=True)
    check("the Figures tab while a job draws: the list grows, the chosen figures and the list's place stay", lambda: t_figures(tmp), required=True)
    words.check("the log's next problem and the status text's link: the lines the status counts", lambda: t_problems(tmp),
                required=True, windows=None)
    words.check("the demo refused: why, and it does not open after the next job", lambda: t_demo_refused(tmp), required=True, windows=None)
    check("the demo as a queued Custom job: generated and run, its settings sidecar beside the outputs and the files "
          "it wrote (the Qt app == the launcher)", lambda: t_custom_sidecar(qa, w, tmp), required=True)
    check("the Runs tab's 'Make missing files…', its copies, as a queued job: lamina coarse, then lamina bricks with the 100 GB "
          "floor", lambda: t_copies_job(tmp), required=True)
    w.close()


words = AppGolden("py_lamina_jobrun_test", TMP, mask=[(r"\(pid \d+\)", "(pid <n>)"), (r"(could not start [^:]*): .*", r"\1: (the system's words)")],
                  alike=["TNG50-3-Dark"])


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    check("4000 random output texts: the same progress, log line and blankness as runspec", t_progress)
    words.check("the times of a running and of a finished job", t_clock)
    try:
        app_part()
    except Skip as e:
        check("the Qt app's run panel", lambda err=e: (_ for _ in ()).throw(err), required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
