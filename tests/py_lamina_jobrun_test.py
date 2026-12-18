"""The launcher's run panel in C++ (src/analysis/jobrun.cc; the Qt app's run panel, src/app/run_panel.cc) against the
launcher's Python (tests/reference/gui/app_run.py RunMixin, runspec.parse_progress), which the Qt app replaces.
  * progress: thousands of random output lines built from the pieces the run scripts, wget, lamina merge and lamina
    stack print (partition progress, snapshots, downloads, merge chunks, problem words, the pipeline's plan, a
    simulation's header, a stack's slices) and from near misses of each: what 'lamina job progress' reads in each line,
    the line as the log keeps it (progress fragments taken out) and whether it is blank; the clock texts;
  * the app: the same jobs run by the Qt app (lamina-app --run-steps) and by the PySide6 launcher (MainWindow._begin):
    steps that print progress, fail, are skipped after a failed step, cannot start, write a run log (the run-log
    contract: '.partial', then the log or '.failed'), and a step stopped mid-run; the log text, the status, the
    snapshot label, the progress bar (range, value, format), the ETA label, the failure banner and the run-log files.
Usage:  python3 tests/py_lamina_jobrun_test.py      (exit 0 = pass; needs ./lamina, the app part needs ./lamina-app)"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

from _harness import REPO, Skip, check, hide_dtfe_runs, setup, summary

TMP = Path(setup("lamina_jobrun_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)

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


def t_progress():
    rng = random.Random(7)
    texts = [random_text(rng) for _ in range(4000)] + PIECES
    numbers = [0, 0.4, 0.5, 1.5, 2.5, 59.4, 59.5, 60, 599.5, 3599.4, 3599.5, 3600, 7325.7, 86399.9, 360000, -3]
    numbers += [rng.uniform(0, 200000) for _ in range(200)]
    out = subprocess.run([str(LAMINA), "job", "progress"], input=json.dumps(texts + numbers), capture_output=True,
                         text=True)
    assert out.returncode == 0, out.stderr[-400:]
    got = json.loads(out.stdout)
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
    import app as A
    want = [[A.clock_text(s), A.took_text(s)] for s in numbers]
    diff = [(n, g, w) for n, g, w in zip(numbers, got[len(texts):], want) if g != w]
    assert not diff, diff[:4]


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


def app_texts(tmp, name, tab, steps, stop_when):
    spec = {"steps": steps, "stop_when": stop_when}
    if tab == "grids":
        spec.update(grids_sim="TNG-A", total_snaps=2, total_known=True)
    f = tmp / "spec.json"
    f.write_text(json.dumps(spec))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", LAMINA_GUI_NO_NOTIFY="1", LAMINA_REPO=str(REPO))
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
    return {"log": w.log.toPlainText(), "status": w.status.text(), "snap_label": w.snap_label.text(),
            "eta": w.eta.text(), "bar": [b.minimum(), b.maximum(), b.value(), b.format(), b.text()],
            "banner": "" if w.banner.isHidden() else w.banner_text.text(), "last_log_path": w._last_log_path,
            "clock": w.clock.text()}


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
        for d in (got, want):
            assert d["clock"].startswith("took "), (name, d["clock"])
            d.pop("clock")
            # QProcess's words for a program that cannot start differ between Qt versions (6.4: 'execve: ...',
            # 6.12: 'Child process set up failed: execve: ...')
            d["log"] = d["log"].replace("Child process set up failed: ", "")
        if got != want or got_files != want_files:
            bad.append((name, {k: (got[k], want[k]) for k in got if got[k] != want[k]},
                        (got_files, want_files) if got_files != want_files else ""))
    assert not bad, "\n".join(repr(b) for b in bad)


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


def t_queue_entries(w, tmp):
    import app  # noqa: F401  (the launcher's app module loaded, as the queue tab runs in it)
    rng = random.Random(11)
    root = queue_root(tmp)
    entries = random_entries(rng, root)
    pr = subprocess.run([str(LAMINA), "job", "queue", "--python", rs.PYTHON], input=json.dumps(entries),
                        capture_output=True, text=True, timeout=300, env={**os.environ, "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0, pr.stderr[-500:]
    got = json.loads(pr.stdout)
    want_jobs = []
    for e in entries:
        try:
            want_jobs.append(rs.QueuedJob.from_dict(e))
        except (TypeError, ValueError):
            want_jobs.append(None)
    oks = [g["ok"] for g in got["entries"]]
    assert oks == [j is not None for j in want_jobs], "which entries read"
    jobs_ = [j for j in want_jobs if j is not None]
    w.queue = jobs_
    w._refresh_queue()
    bad = []
    got_ok = [g for g in got["entries"] if g["ok"]]
    for r, (g, j) in enumerate(zip(got_ok, jobs_)):
        w.q_list.setCurrentRow(r)
        want = {"dict": as_json(j.to_dict()), "line": w.q_list.item(r).text(), "tip": w.q_list.item(r).toolTip(),
                "detail": w.q_detail.toPlainText()}
        g = {k: g[k] for k in want}
        if g != want:
            bad.append((r, {k: (g[k], want[k]) for k in want if g[k] != want[k]}))
    w.queue = []
    w._refresh_queue()
    from collections import Counter
    counts = ", ".join(f"{v} {k}" for k, v in Counter(j.state for j in jobs_).items())
    assert got["counts"] == counts and got["next_waiting"] == rs.next_waiting(jobs_), (got["counts"], counts)
    assert not bad, f"{len(bad)} of {len(jobs_)} differ: {bad[:2]!r}"
    print(f"        {len(jobs_)} of {len(entries)} entries read; states {counts}")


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
                                          "missing data root"),
                                        E("plots", plot_none, "was running", "running")], {"stop_on_fail": False}),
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
        rows = []
        keep = w.q_list.currentRow()
        for r in range(w.q_list.count()):
            w.q_list.setCurrentRow(r)
            it = w.q_list.item(r)
            rows.append({"text": it.text(), "tip": it.toolTip(), "color": it.foreground().color().name(),
                         "detail": w.q_detail.toPlainText()})
        w.q_list.setCurrentRow(keep)
        return {"rows": rows, "tab": w.results.tabText(w.results.indexOf(w.queue_tab)), "start": w.q_start.text(),
                "start_enabled": w.q_start.isEnabled()}
    out = {"before": texts()}
    if opts.get("start", True):
        w.start_queue()
        t0, idle = time.time(), 0
        while idle < 4 and time.time() - t0 < 300:
            idle = idle + 1 if (not w._queue_running and w.proc is None and w._job_t0 is None) else 0
            spin(50)
    out["after"] = texts()
    out["panel"] = {"log": w.log.toPlainText(), "status": w.status.text()}
    w.queue = []
    w._refresh_queue()
    return out


def t_queue_runs(qa, w, tmp):
    root = queue_root(tmp)
    bad = []
    for name, entries, opts in queue_jobs(root):
        f = tmp / "queue.json"
        f.write_text(json.dumps({"queue": entries, "wait": False, **opts}))
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", LAMINA_GUI_NO_NOTIFY="1", LAMINA_REPO=str(REPO),
                   PYTHON=rs.PYTHON)
        pr = subprocess.run([str(APP), "--run-queue", str(f)], capture_output=True, text=True, env=env, timeout=600)
        assert pr.returncode == 0, (name, pr.stderr[-500:])
        got = json.loads(pr.stdout.strip().splitlines()[-1])
        got["panel"] = {k: got["panel"][k] for k in ("log", "status")}
        want = python_queue(qa, w, entries, opts)
        for d in (got, want):           # a finished job's note ends with how long it took
            for part in ("before", "after"):
                for row in d[part]["rows"]:
                    for k in ("text", "tip", "detail"):
                        row[k] = re.sub(r", took \d+(?:m \d+s|h \d+m| s)", ", took T", row[k])
        if got != want:
            diff = {p: (got[p], want[p]) for p in got if got[p] != want[p]}
            bad.append((name, diff))
    assert not bad, "\n".join(repr(b)[:3000] for b in bad)


def t_custom_sidecar(qa, w, tmp):
    """The first-run demo queued as a Custom job: generated, run, and its settings kept beside the outputs
    ('demo.gui.json', written at the start and again at the end): the Qt app's file == the launcher's."""
    import shutil
    out = tmp / "demo out"
    demo = rs.demo_spec(out).to_dict()
    entries = [{"kind": "custom", "spec": demo, "title": "demo", "state": "waiting", "note": ""}]
    side = out / "demo.gui.json"
    got = {}
    for who in ("app", "python"):
        shutil.rmtree(out, ignore_errors=True)
        if who == "app":
            f = tmp / "queue.json"
            f.write_text(json.dumps({"queue": entries, "wait": False, "stop_on_fail": True}))
            env = dict(os.environ, QT_QPA_PLATFORM="offscreen", LAMINA_GUI_NO_NOTIFY="1", LAMINA_REPO=str(REPO),
                       PYTHON=rs.PYTHON)
            pr = subprocess.run([str(APP), "--run-queue", str(f)], capture_output=True, text=True, env=env, timeout=600)
            assert pr.returncode == 0, pr.stderr[-500:]
            status = json.loads(pr.stdout.strip().splitlines()[-1])["panel"]["status"]
        else:
            status = python_queue(qa, w, entries, {"stop_on_fail": True})["panel"]["status"]
        assert side.is_file(), (who, status)
        got[who] = (side.read_text(), sorted(p.name for p in out.iterdir()), status.split(" in ")[0])
    assert got["app"] == got["python"], got
    return f"{got['app'][2]}; {len(got['app'][1])} files"


def t_copies_job(tmp):
    """The Runs tab's 'Make fast-read copies' as a queued job (lamina-only, no launcher twin): lamina coarse, then lamina
    bricks with the drivers' 100 GB floor (here --keep-free-gb is met by asking for a tiny grid on the test disk, so
    the copy is written whatever the disk holds: a refusal is a note, not a failure)."""
    import numpy as np
    d = tmp / "copies"
    d.mkdir(exist_ok=True)
    root = d / "ps_output"
    np.arange(32 ** 3, dtype=np.float32).tofile(f"{root}.a_den")
    entries = [{"kind": "copies", "spec": {"root": str(root), "title": "copies test"}, "title": "copies test",
                "state": "waiting", "note": ""}]
    f = tmp / "queue_copies.json"
    f.write_text(json.dumps({"queue": entries, "wait": False, "stop_on_fail": True}))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", LAMINA_GUI_NO_NOTIFY="1", LAMINA_REPO=str(REPO))
    pr = subprocess.run([str(APP), "--run-queue", str(f)], capture_output=True, text=True, env=env, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    got = json.loads(pr.stdout.strip().splitlines()[-1])
    log = got["panel"]["log"]
    assert f"lamina coarse {root}" in log and f"lamina bricks {root} --keep-free-gb 100" in log, log[-1500:]
    row = got["after"]["rows"][0]
    assert "2/2 steps OK" in row["text"] and "lamina coarse" in row["detail"], row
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
    check("160 saved queue entries: the same ones read, kept settings, Queue rows, tooltips and details as the launcher's "
          "(lamina job queue)", lambda: t_queue_entries(w, tmp), required=True)
    check("4 saved queues run by the Qt app and by the launcher: skipped and empty jobs, a failing job with and without "
          "'stop on fail', a missing data root, a job left running; the Queue rows, details, tab title, Start button, "
          "log and status before and after", lambda: t_queue_runs(qa, w, tmp), required=True)
    check("11 jobs through the Qt app's run panel and the PySide6 launcher's: the same log, status, snapshot label, "
          "progress bar (range, value, format, text), ETA, failure banner, newest run log and run-log files (kept, "
          "failed, cannot be written, stopped mid-run)", lambda: t_app(qa, w, tmp), required=True)
    check("the demo as a queued Custom job: generated and run, its settings sidecar beside the outputs and the files "
          "it wrote (the Qt app == the launcher)", lambda: t_custom_sidecar(qa, w, tmp), required=True)
    check("the Runs tab's 'Make fast-read copies' as a queued job: lamina coarse, then lamina bricks with the 100 GB "
          "floor", lambda: t_copies_job(tmp), required=True)
    w.close()


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    check("4000 random output texts: the same progress, log line and blankness as runspec; the clock texts as app.py's "
          "(rounding .5 to even)", t_progress)
    try:
        app_part()
    except Skip as e:
        check("the Qt app's run panel", lambda err=e: (_ for _ in ()).throw(err), required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
