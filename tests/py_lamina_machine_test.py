"""lamina runs now (src/analysis/machine.cc) against the launcher's Python (tests/reference/gui/runspec.py), which the Qt app
replaces: the same reading of this machine.
  * parse: command lines as the Running-now panel reads them (parse_run_args: the program, its input and output root
    with spaces in the paths, the simulation and snapshot), ps's elapsed times, and what kind of DTFE process a line is
    (a run, a tessellation server, a memory check, the app's own exact zoom);
  * now: fake 'PS-DTFE' programs (a copy of bash under that name) running, serving and checking memory, progress
    sidecars of runs going, died and of a live pid under another output, in TNG-style, flat and custom folders whose
    names hold spaces: the processes found, the sidecars found, the entries, the free memory;
  * the memory (src/free_memory.h, src/gb_units.h): one free figure and one kind of GB in lamina, PS-DTFE and DTFE, the
    memory pressure in the strip;
  * the tools: 'lamina twin' and its Gadget-4, 'lamina voids', 'lamina run' (one row with the PS-DTFE it started, or before
    it starts one), 'meanfield', 'coarse', 'bricks' and 'merge', a Gadget-4 started without lamina (two ranks: one row), and
    not 'lamina twin --plan' or 'lamina run --dry-run';
  * the Qt app's Running now tab (lamina-app --dump-running): the runs going and the tools, in the same order;
  * words: the tab's table, note and memory line, and lamina runs now's table, as in
    tests/golden/app/py_lamina_machine_test.json (_app_golden.py).
Only this test's own processes and folders are compared: other DTFE runs on the machine (a stack going overnight)
are left out of both sides.
Usage:  python3 tests/py_lamina_machine_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_machine_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ["LAMINA_FREE_GB"] = "12.34"        # the free memory both sides report (it moves from one reading to the next)

import _reference_patches  # noqa: E402
import results as R  # noqa: E402
import runspec as rs  # noqa: E402

_reference_patches.apply_names()
GIB = 2 ** 30                 # (memory in the computer's own GB; the launcher counted 10^9)


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")


def lamina(*args, stdin=None, env=None):
    pr = subprocess.run([str(LAMINA), "runs", *args], input=stdin, capture_output=True, text=True, timeout=60, env=env)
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
    "DTFE in.dat /x/lamina-zoom-ab12/zoom --grid-window 1 2 3",
    "DTFE in.dat /x/lamina-zoom-ab/zoomed",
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
    # lamina at work, its Gadget-4 and its DTFE run, a Gadget-4 of its own and a question to lamina
    lam, gadget = fake_program("lamina"), fake_program("Gadget4")
    twin, alone = root / "TNG300" / "my twin", root / "TNG300" / "by hand"
    for d in (twin, alone):
        (d / "gadget4").mkdir(parents=True)
        (d / "gadget4" / "param.txt").write_text("sleep 300\n")
    at = lambda cwd, argv: subprocess.Popen(argv, start_new_session=True, cwd=cwd)   # noqa: E731
    (twin / "twin").write_text(f"'{gadget}' gadget4/param.txt 1 &\nsleep 300\n")
    (twin / "voids").write_text("sleep 300\n")
    procs.append(at(twin, [str(lam), "twin", str(twin), "--code", "gadget4"]))
    procs.append(at(twin, [str(lam), "voids", str(run_out) + ".a_den", "--cache-dir", str(TMP / "voids cache")]))
    (alone / "twin").write_text("sleep 300\n")
    procs.append(at(alone, [str(lam), "twin", str(twin), "--plan"]))
    (alone / "ranks").write_text(f"'{gadget}' gadget4/param.txt 1 &\n'{gadget}' gadget4/param.txt 1 &\nwait\n")
    # a batch of grids at a snapshot, one before its first, a dry run, and the steps after a run
    batch, first, steps = TMP / "batch", TMP / "first", TMP / "steps"
    at50 = batch / "TNG300-3-Dark" / "snapdir_050" / "ps_output"
    for d in (at50.parent, first, steps):
        d.mkdir(parents=True)
    (batch / "run").write_text(f"'{ps}' '{sleeper}' '{at50}' --grid 64 &\nsleep 300\n")
    Path(str(at50) + R.PROGRESS_SUFFIX).write_text(json.dumps({"phase": "deposit", "done": 1, "total": 4}))
    procs.append(at(batch, [str(lam), "run", "ps", "-s", "TNG300-3-Dark", "-g", "64", "50", "67"]))
    (first / "run").write_text("sleep 300\n")
    procs.append(at(first, [str(lam), "run", "dtfe", "--as", "run_dtfe.sh", "--", "-g", "64", "-s", "TNG100-3", "33", "50"]))
    procs.append(at(first, [str(lam), "run", "ps", "--dry-run", "-s", "TNG100-3", "33"]))
    for what, *args in (("meanfield", str(at50)), ("tng-fields", str(at50), "--fields", "gas_density"), ("coarse", str(at50)), ("bricks", str(at50), "--all"),
                        ("merge", "--snaps", "4", "50", "-d", str(batch / "TNG300-3-Dark"))):
        (steps / what).write_text("sleep 300\n")
        procs.append(at(steps, [str(lam), what, *args]))
    procs.append(at(alone, ["bash", "ranks"]))          # (last: the rows go by pid, and its two start in their own time)
    time.sleep(1.0)                                     # the fakes are up and named
    return root, cust, procs


def children(pid):
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def t_tools():
    """What lamina itself and Gadget-4 are at: one row for each piece of work."""
    need_lamina()
    twin, voids, plan, batch, first, dry, *steps, ranks = PROCS[3:]
    got = json.loads(lamina("now", "--root", " ", "--json"))
    mine = {p.pid: p for p in (twin, voids, plan, dry, *steps)}
    of = [*children(twin.pid), *children(ranks.pid)]
    tools = [t for t in got["processes"]["tools"] if t[0] in mine or t[0] in of]
    assert sorted(t[1] for t in tools) == ["Gadget-4", "lamina bricks", "lamina coarse", "lamina meanfield", "lamina merge",
                                           "lamina tng-fields", "lamina twin", "lamina voids"], tools
    rows = {e["name"]: e for e in got["running"] if e["pid"] in mine or e["pid"] in of}
    assert (rows["lamina twin"]["sim"], rows["lamina twin"]["output"]) == ("my twin", str(ROOT / "TNG300" / "my twin")), rows
    assert (rows["lamina voids"]["sim"], rows["lamina voids"]["snap"]) == ("TNG50-3", 99), rows
    assert rows["Gadget-4"]["sim"] == "by hand", rows
    assert all((rows[f"lamina {what}"]["sim"], rows[f"lamina {what}"]["snap"]) == ("TNG300-3-Dark", 50)
               for what in ("meanfield", "tng-fields", "coarse", "bricks")) and rows["lamina merge"]["sim"] == "TNG300-3-Dark", rows
    runs = {e["pid"]: (e["name"], e["sim"], e["snap"], (e["progress"] or {}).get("done")) for e in got["running"]}
    assert runs[batch.pid] == ("lamina run", "TNG300-3-Dark", 50, 1) and runs[first.pid] == ("lamina run", "TNG100-3", None, None), runs
    assert not set(children(batch.pid)) & set(runs), (children(batch.pid), runs)       # (its PS-DTFE: in the same row)
    # the same batch started by the program that asks, such as the app's plan of a job: left out, its PS-DTFE a run as any
    ps = TMP / "own" / "ps"
    ps.parent.mkdir()
    ps.write_text(f"#!/bin/sh\ncase \"$*\" in *ppid=*) '{shutil.which('ps')}' \"$@\" | awk -v me=$PPID '$1 == {batch.pid} {{$2 = me}} {{print}}';;\n"
                  f"*) exec '{shutil.which('ps')}' \"$@\";; esac\n")
    ps.chmod(0o755)
    own = json.loads(lamina("now", "--root", " ", "--json", env={**os.environ, "PATH": f"{ps.parent}{os.pathsep}{os.environ['PATH']}"}))
    names = {e["pid"]: e["name"] for e in own["running"]}
    assert batch.pid not in names and first.pid in names and [names.get(p) for p in children(batch.pid)].count("PS-DTFE") == 1, names
    assert all(e["state"] == "running" and e["elapsed_s"] is not None for e in rows.values()), rows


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
            close(a[2], b[2] * 1e9 / GIB, 0.05, f"{key} rss")
    assert [x[0] for x in got["processes"]["runs"] if x[0] in pids] == [PROCS[0].pid], got["processes"]
    assert [x[0] for x in got["processes"]["servers"] if x[0] in pids] == [PROCS[1].pid], got["processes"]
    want = ours(rs.running_now(want_files, procs), (ROOT, CUSTOM))
    tools = [t[0] for t in got["processes"]["tools"]]      # (t_tools: the launcher knew none)
    g_run = [e for e in ours(got["running"], (ROOT, CUSTOM)) if e["pid"] not in tools]
    assert [e["state"] for e in g_run] == ["running", "died", "died"], [e["state"] for e in g_run]
    assert len(g_run) == len(want), (g_run, want)
    for a, b in zip(g_run, want):
        assert sorted(a) == sorted(b), (sorted(a), sorted(b))
        for k in a:
            if k == "elapsed_s" and a["state"] == "running":
                close(a[k], b[k], 3.0, k)
            elif k == "gb":
                close(a[k], b[k] and b[k] * 1e9 / GIB, 0.05, k)
            else:
                assert a[k] == b[k], (k, a[k], b[k])
    # the memory strip's reading
    mem = rs.memory_status()
    g_mem = got["memory"]
    assert g_mem["free_gb"] == 12.34, g_mem
    for k, tol in (("swap_total_gb", 1e-9), ("swap_used_gb", 0.25)):
        close(g_mem[k], mem[k] and mem[k] * 1e9 / GIB, tol, k)
    for e in got["running"]:
        assert e["output"] or e["state"] == "running"
    # its text names one or two runs, and counts more
    held = [x for key in ("runs", "servers", "tools") for x in got["processes"][key]]
    said = [w for w in got["memory_text"].split(" · ") if " pid " in w or " runs, " in w]
    assert [w.split(" ")[0] for w in said] == ([str(len(held))] if len(held) > 2 else [x[1] for x in held]), (said, held)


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


def t_memory():
    """64 GB is what a computer with 64 GB calls 64 GB; free is MemAvailable, the same in every program; and the pressure
    follows the free share (on macOS the kernel's own level)."""
    need_lamina()
    strip = lambda **env: json.loads(subprocess.run(  # noqa: E731
        [str(LAMINA), "runs", "now", "--root", " ", "--json"], capture_output=True, text=True, timeout=60,
        env={k: v for k, v in {**os.environ, **env}.items() if v is not None}).stdout)
    mem = lambda **env: strip(**env)["memory"]  # noqa: E731
    if sys.platform == "linux":
        avail = lambda: next(int(ln.split()[1]) * 1024 for ln in open("/proc/meminfo") if ln.startswith("MemAvailable"))  # noqa: E731
        before, got, after = avail(), mem(LAMINA_FREE_GB=None)["free_gb"] * GIB, avail()
        slack = 0.02 * before + abs(before - after)
        limited = ", cgroup -," not in subprocess.run([str(LAMINA), "resources"], capture_output=True, text=True, timeout=60).stdout
        assert got <= max(before, after) + slack and (limited or got >= min(before, after) - slack), (before, got, after)
    if sys.platform != "darwin":
        assert [mem(LAMINA_RAM_GB="64", LAMINA_FREE_GB=f)["pressure"] for f in ("32", "5", "2")] == ["normal", "high", "critical"]
    assert strip(LAMINA_RAM_GB="64", LAMINA_FREE_GB="0.01")["memory_text"].split(" · ")[1] == "< 0.1 GB free"
    # a budget of 60% of 64 GB, or what is free less 4 GB, in the programs' own words
    import h5py
    import numpy as np
    snap = TMP / "snap.hdf5"
    with h5py.File(snap, "w") as h:
        H = h.create_group("Header").attrs
        H["NumPart_ThisFile"] = H["NumPart_Total"] = np.array([0, 4096, 0, 0, 0, 0], dtype=np.uint32)
        H["NumPart_Total_HighWord"], H["MassTable"] = np.zeros(6, np.uint32), np.array([0, 1.0, 0, 0, 0, 0])
        H["BoxSize"], H["Time"], H["Redshift"], H["NumFilesPerSnapshot"] = 1000.0, 1.0, 0.0, 1
        H["Omega0"], H["OmegaLambda"], H["HubbleParam"] = 0.3, 0.7, 0.7
        g = h.create_group("PartType1")
        for name in ("Coordinates", "Velocities", "InitialCoordinates"):
            g[name] = np.random.default_rng(3).uniform(0, 1000, (4096, 3)).astype("f4")
        g["ParticleIDs"] = np.arange(4096, dtype=np.uint64)
    for program in ("PS-DTFE", "DTFE"):
        if not (REPO / program).is_file():
            continue
        for env, want in (({"LAMINA_RAM_GB": "64"}, 38.4), ({"LAMINA_FREE_GB": "6"}, 2.0)):
            env = {k: v for k, v in {**os.environ, "LAMINA_FREE_GB": None, "OMP_NUM_THREADS": "2", **env}.items() if v is not None}
            pr = subprocess.run([str(REPO / program), str(snap), str(TMP / "plan"), "--grid", "32", "--input-format", "105", "--mpc-unit",
                                 "1000", "--auto-tune-plan"], capture_output=True, text=True, timeout=120, env=env)
            line = next((ln for ln in pr.stdout.splitlines() if ln.startswith("AUTO-TUNE-REPORT")), "")
            said = dict(w.split("=", 1) for w in line.split()[1:] if "=" in w)
            assert float(said.get("budget_gb", 0)) == want, (program, env.get("LAMINA_RAM_GB"), line, pr.stderr[-400:])


def t_app_running_tab():
    need_lamina()
    if not APP.is_file():
        raise Skip(f"{APP} is not built (make lamina-app)")
    env = plain_env(TMP, [p.pid for p in PROCS] + [k for p in PROCS[3:] for k in children(p.pid)], LAMINA_FREE_GB="12.34")
    pr = subprocess.run([str(APP), "--dump-running", "--root", str(ROOT), "--dir", str(CUSTOM)], capture_output=True,
                        text=True, timeout=120, env=env)
    assert pr.returncode == 0, pr.stderr
    entries = [e for e in json.loads(lamina("now", "--root", str(ROOT), "--dir", str(CUSTOM), "--json", env=env))["running"]
               if e["state"] == "running"]
    said, outputs = [], []
    for line in pr.stdout.splitlines():
        kind, *cells = line.split("\t")
        if kind == "row":
            outputs.append(cells[0])
            cells[4] = "<pid>"
            cells[9] = "<elapsed>"                       # (ps's clock moves on)
        said.append(f"{kind}: " + " | ".join(cells))
    assert outputs == [e["output"] for e in entries] and len(outputs) == 11, (outputs, entries)
    words.say("the Running now tab", said)
    table = lamina("now", "--root", str(ROOT), "--dir", str(CUSTOM), env=env).splitlines()
    words.say("lamina runs now: the table's columns", " | ".join(re.split(r"  +", table[1])))


try:
    ROOT, CUSTOM, PROCS = build()
    words = AppGolden("py_lamina_machine_test", TMP, mask=[(r"pid \d+", "pid <n>"), (r" · swap [\d.]+( of [\d.]+)? GB", ""),
                                                             (r"(Memory pressure) (normal|high|critical)", r"\1 <level>")])
    check("lamina runs parse == runspec.parse_run_args / _etime_seconds / _kind (command lines, ps times)", t_parse)
    check("lamina runs now == runspec.running_now, dtfe_processes (fake runs, a server, a check)", t_now,
          windows="the running processes are faked with a POSIX 'ps' listing, which the Windows build does not read")
    check("lamina runs now: lamina's simulations and void searches, and Gadget-4", t_tools,
          windows="the running processes are faked with a POSIX 'ps' listing, which the Windows build does not read")
    check("one free-memory figure, GB of 2^30 bytes and the memory pressure (lamina, PS-DTFE, DTFE)", t_memory,
          windows="the memory comes from the Windows API there")
    check("lamina runs now: the progress sidecars found (runspec.progress_files)", t_progress_files)
    words.check("lamina-app's Running now tab: the runs of lamina runs now, and what the tab and the table say of them",
                t_app_running_tab)
finally:
    for p in PROCS if "PROCS" in globals() else []:
        try:
            os.killpg(p.pid, signal.SIGKILL) if hasattr(os, "killpg") else p.kill()
        except OSError:
            pass
        p.wait()
raise SystemExit(summary())
