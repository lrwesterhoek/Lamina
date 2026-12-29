"""lamina runs (src/analysis/runlog.cc) against the launcher's Python reader (tests/reference/gui/results.py), which the Qt app
replaces: the same run records from the same run logs, field by field, and the same way out of a failure.
  * scan: a data root with TNG-style and flat simulation folders, and a custom-output folder: logs of record, failed,
    killed, running and resumable attempts after them (a live 'PS-DTFE' process and its progress sidecar), an older
    version's log, '\\r' line ends and bytes that are not UTF-8, the header lines, GPU retry tallies, wall time, peak
    memory, inputs beside the outputs, a custom run's settings sidecar;
  * every derived field: settings, notes (stale_reasons), void candidates, outputs and their size;
  * log: one log read alone; diagnose: what to do after a failure, from log tails and exit codes;
  * the Qt app's Runs tab (lamina-app --dump-runs): the same runs in the same order;
  * words: the tab's table and details, lamina runs' table and notes, the failure advice, as in
    tests/golden/app/py_lamina_runs_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_runs_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from _app_golden import AppGolden, outline, plain_env
from _harness import REPO, Skip, check, setup, summary
from _slow_disk import SlowDisk

TMP = Path(setup("lamina_runs_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")

import results as R  # noqa: E402


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")


def lamina_json(*args, stdin=None, env=None):
    pr = subprocess.run([str(LAMINA), "runs", *args, "--json"], input=stdin, capture_output=True, timeout=60, env=env)
    assert pr.returncode == 0, pr.stderr.decode(errors="replace")
    return json.loads(pr.stdout.decode())


def py_record(r):
    """A results.RunRecord as lamina runs writes one."""
    def ts(d):
        return None if d is None else d.timestamp()
    return {
        "path": str(r.path), "sim": r.sim, "snap": r.snap, "prefix": r.prefix, "binary": r.binary,
        "command": r.command, "header_average": r.header_average, "header_gradient": r.header_gradient,
        "header_nsub": r.header_nsub, "header_moments": r.header_moments, "header_device": r.header_device,
        "header_run_mode": r.header_run_mode, "build_rev": r.build_rev,
        "build_time": None if r.build_time is None else r.build_time.isoformat(),
        "finished": ts(r.finished), "gpu_retries": r.gpu_retries, "gpu_retries_by_cause": dict(r.gpu_retries_by_cause),
        "wall_seconds": r.wall_seconds, "peak_rss_gb": r.peak_rss_gb, "footprint_gb": r.footprint_gb, "ok": r.ok,
        "outputs": [str(p) for p in r.outputs], "attempt": r.attempt,
        "attempt_log": None if r.attempt_log is None else str(r.attempt_log), "attempt_time": ts(r.attempt_time),
        "attempt_resume_refused": r.attempt_resume_refused,
        "attempt_rewrote": r.attempt_rewrote, "progress": r.progress,
        "older": r.older, "exact": r.exact, "face_gradient": r.face_gradient, "volume_weighted": r.volume_weighted,
        "estimator": r.estimator, "precision": r.precision, "dim": r.dim, "grid": r.grid, "partitions": r.partitions,
        "partition": r.partition, "max_concurrent": r.max_concurrent, "nsub": r.nsub, "gpu": r.gpu,
        "sliced": r.sliced, "fields": r.fields, "merge": r.merge, "run_mode": r.run_mode,
        "settings": r.settings(), "size_bytes": r.size_bytes,
        "log_files": [str(p) for p in r.log_files()], "checkpoint_dir": str(r.checkpoint_dir()),
        "void_candidate": R.void_candidate(r), "stale_reasons": [level for level, _ in R.stale_reasons(r)],
        "custom_settings": R.custom_settings(r),
    }


def cc_record(r):
    """A record of lamina runs without what is only said (the levels of its notes stay)."""
    r = {k: v for k, v in r.items() if k not in ("finished_text", "attempt_cause", "progress_text", "options_text")}
    return {**r, "stale_reasons": [level for level, _ in r["stale_reasons"]]}


def same(a, b, path="record"):
    """Equal, floats to 1e-6 relative (a time to the microsecond)."""
    if isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None, (path, a, b)
        if math.isnan(a) and math.isnan(b):
            return
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=2e-6), (path, a, b)
    elif isinstance(a, dict) and isinstance(b, dict):
        assert sorted(a) == sorted(b), (path, sorted(set(a) ^ set(b)))
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), (path, a, b)
        for k, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{k}]")
    else:
        assert a == b, (path, a, b)


# ------------------------------------------------------------------------------------------------ a data root
PS_HEAD = """Build: {binary} 3d90216 (built 2026-12-14T21:05:07Z)
RUNNING: {cmd}
  run mode            : {mode} (--run-mode {mode}, the default; ...)
  grid deposit        : {avg}
  avg sub-samples (nSub) : {nsub}
  velocity gradient   : {grad}
  velocity moments    : volume-weighted (the dispersion mass-weighted)
  PS deposit          : {dev}
"""
PS_TAIL = """
GPU deposit retries: 3 (innocent 1, timeout 2, oom 0, other 0)
  total wall time     : 1h 12m 3.5s
  peak memory (RSS)   : 26.1 GB
       28035497984  peak memory footprint
"""


def write(p, text, mtime=None, raw=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    if raw:
        p.write_bytes(text)
    else:
        p.write_text(text)
    if mtime is not None:
        os.utime(p, (mtime, mtime))


def build_root():
    root = TMP / "root"
    now = time.time() - 3600
    snap = root / "TNG100-3-Dark" / "Illustris" / "snapdir_099"   # flat <sim>/snapdir: sim = 'TNG100-3-Dark'?
    # a TNG-style <family>/<sim>/snapdir_NNN
    s1 = root / "TNG" / "TNG100-3-Dark" / "snapdir_099"
    inp = s1 / "combined_099.hdf5"
    write(inp, "x")
    cmd = (f"./PS-DTFE {inp} {s1}/ps_output --grid 512 --partition 2 2 2 --max-concurrent 3 --exact --ps-vertex-mass "
           "--ps-merge=completion-order --ps-alpha-shape 1.5 --field density velocity divergence --gpu")
    write(s1 / "ps_output.runlog", PS_HEAD.format(binary="PS-DTFE", cmd=cmd, mode="balanced",
                                                  avg="EXACT tetrahedron-cell intersection moments (...)", nsub=3,
                                                  grad="from EXACT FACE sums", dev="Metal GPU (--gpu)") + PS_TAIL,
          now)
    for ext in ("a_den", "a_vel", "a_div"):
        write(s1 / f"ps_output.{ext}", "g" * 100, now - 10)
    write(s1 / "ps_output.a_den.part.1234", "half", now)
    write(s1 / "ps_output.json", "{}", now)
    # a later failed attempt (out of memory) that rewrote one output, its checkpoint kept: resumable
    write(s1 / "ps_output.runlog.failed", "Build: PS-DTFE abc (built 2026-12-15T01:00:00Z)\nRUNNING: x\n"
          "std::bad_alloc\n", now + 100)
    os.utime(s1 / "ps_output.a_vel", (now + 90, now + 90))
    (s1 / "ps_output.runlog.checkpoint").mkdir()
    # a sampled DTFE run, older version (no run mode), \r line ends and a byte that is not UTF-8
    s2 = root / "TNG" / "TNG50-3-Dark" / "snapdir_050"
    raw = (b"Build: DTFE r1 (built 2026-11-01)\r\nRUNNING: ./DTFE in out --grid 256 --subsamples 4 \xff\r\n"
           b"  volume averaging : SAMPLED (4^3)\r\n  total wall time: 58m 11s\r\n")
    write(s2 / "dtfe_output.runlog", raw, now - 500, raw=True)
    write(s2 / "dtfe_output.den", "d" * 10, now - 600)
    # killed: a '.partial' with a sidecar whose pid is gone, and one without any (ps decides)
    s3 = root / "TNG300-3-Dark" / "snapdir_017"            # flat <sim>/snapdir_NNN
    write(s3 / "ps_a.runlog.partial", PS_HEAD.format(binary="PS-DTFE-double", cmd="./PS-DTFE-double a b --grid 128",
                                                    mode="gentle", avg="SAMPLED on nSub^3 sub-points", nsub=2,
                                                    grad="stream average", dev="CPU (LAMINA_GPU=0)"), now - 50)
    dead = subprocess.Popen(["true"])
    dead.wait()
    write(s3 / "ps_a.runlog.progress", json.dumps({"pid": dead.pid, "phase": "deposit", "done": 3, "total": 27,
                                                   "eta_s": 7500.4, "rss_gb": 37.24}), now)
    write(s3 / "ps_b.runlog.partial", "RUNNING: ./DTFE-2d x y --grid 64 --partition 4 4\n", now - 40)
    # running: a live 'PS-DTFE' process names it, with a sidecar
    s4 = root / "TNG300-3-Dark" / "snapdir_033"
    fake = TMP / "bin" / "PS-DTFE"
    fake.parent.mkdir()
    shutil.copy(shutil.which("sleep"), fake)
    if sys.platform == "darwin":        # macOS kills a copy of a system program unless it is signed again (ad hoc)
        subprocess.run(["codesign", "-f", "-s", "-", str(fake)], check=True, capture_output=True)
    live = subprocess.Popen([str(fake), "300"])
    write(s4 / "ps_output.runlog", PS_HEAD.format(binary="PS-DTFE", cmd="./PS-DTFE in ps_output --grid 1024",
                                                 mode="performance", avg="SAMPLED", nsub=3, grad="x", dev="CPU (x)")
          + PS_TAIL, now - 3000)
    write(s4 / "ps_output.a_den", "z", now - 3000)
    write(s4 / "ps_output.runlog.partial", "RUNNING: ./PS-DTFE in ps_output\n", now - 5)
    write(s4 / "ps_output.runlog.progress", json.dumps({"pid": live.pid, "phase": "merge", "done": 1, "total": 4,
                                                       "elapsed_s": 61, "rss_gb": "2.5", "gpu_retries": 2,
                                                       "gpu_retries_by_cause": {"oom": 2}}), now)
    # a failed attempt whose resume was refused
    s5 = root / "TNG" / "TNG50-3-Dark" / "snapdir_004"
    write(s5 / "ps_output.runlog.failed", "RUNNING: ./PS-DTFE a ps_output --grid 512\nERROR: '--resume' refused: "
          "other settings\n", now - 7000)
    (s5 / "ps_output.runlog.checkpoint").mkdir(parents=True)
    # a '[' in an output name
    write(s5 / "a[1].runlog", "RUNNING: ./DTFE x a[1] --grid 32\n  run mode : balanced\n  total wall time: 3s\n",
          now - 8000)
    write(s5 / "a[1].den", "q", now - 8000)
    # a finished run, and a later attempt at it that failed before it wrote any output
    write(s5 / "later.runlog", "RUNNING: ./DTFE x later --grid 64\n  run mode : balanced\n  total wall time: 5s\n", now - 6000)
    write(s5 / "later.den", "l", now - 6000)
    write(s5 / "later.runlog.failed", "RUNNING: ./DTFE x later --grid 64\nstd::bad_alloc\n", now - 5000)
    # a custom-snapshot output folder with its settings sidecar
    cust = TMP / "custom"
    write(cust / "box.hdf5", "s")
    write(cust / "mine.runlog", f"RUNNING: ./PS-DTFE {cust}/box.hdf5 mine --grid 64 --sample-points {cust}/my pts.txt"
          "\n  run mode : performance\n  peak memory (RSS): 1.5 GB\n", now - 9000)
    write(cust / "my pts.txt", "0 0 0")
    write(cust / "mine.a_den", "c", now - 9000)
    write(cust / "mine.gui.json", json.dumps({"input_file": str(cust / "box.hdf5"), "grid": 64}), now - 9000)
    del snap
    return root, cust, live


ROOT, CUSTOM, LIVE = None, None, None


def t_scan():
    need_lamina()
    py = [py_record(r) for r in R.scan_runs(ROOT, [CUSTOM])]
    cc = [cc_record(r) for r in lamina_json("scan", "--root", str(ROOT), "--dir", str(CUSTOM))]
    assert [r["path"] for r in py] == [r["path"] for r in cc], ([r["path"] for r in py], [r["path"] for r in cc])
    for a, b in zip(py, cc):
        same(a, b, a["path"])
    states = sorted(r["attempt"] for r in py)
    assert states == sorted(["", "", "", "killed", "killed", "resumable", "running", "failed", "failed"]), states
    by = {(r["sim"], r["prefix"], r["snap"]): r for r in cc}
    old = by[("TNG50-3-Dark", "dtfe_output", 50)]
    assert old["older"] and "\ufffd" in old["command"], old
    assert old["wall_seconds"] == 3491.0 and old["build_time"] == "2026-11-01T00:00:00", old
    refused = by[("TNG50-3-Dark", "ps_output", 4)]
    assert refused["attempt"] == "failed" and refused["attempt_resume_refused"], refused
    first = by[("TNG100-3-Dark", "ps_output", 99)]
    assert first["attempt_rewrote"] == 1, first
    assert [Path(o).name for o in first["outputs"]] == ["ps_output.a_den", "ps_output.a_div", "ps_output.a_vel"], first
    mine = by[("", "mine", None)]
    assert mine["custom_settings"]["grid"] == 64 and [Path(o).name for o in mine["outputs"]] == ["mine.a_den"], mine


def t_longer_prefixes():
    """The files of 'ps_output' beside other sets whose prefixes start with its name and a dot: each run lists its own. (The
    Python reader takes every '<prefix>.*'.)"""
    need_lamina()
    d = TMP / "prefixes" / "TNG50" / "TNG50-3-Dark" / "snapdir_099"
    own = {"ps_output": ["a_den", "causticClass", "a_phi", "voids_gatenone.csv", "v5"], "ps_output.v2": ["a_den", "a_vel"],
           "ps_output.v2.b": ["a_den"]}
    for k, (prefix, files) in enumerate(own.items()):
        write(d / f"{prefix}.runlog", f"RUNNING: ./PS-DTFE in {prefix} --grid 32\n  run mode : balanced\n  total wall time: 3s\n")
        for f in files:
            write(d / f"{prefix}.{f}", "g" * 10 ** k)
    for other in ("ps_output.v3.a_den", "ps_output.v3.a_phi", "ps_output.v4.manifest.json", "ps_output.v4.voids.csv"):      # (no run log)
        write(d / other, "g" * 5000)
    (d / "ps_output.superseded").mkdir()
    got = {r["prefix"]: r for r in lamina_json("scan", "--root", str(TMP / "prefixes"))}
    for k, (prefix, files) in enumerate(own.items()):
        assert [Path(p).name for p in got[prefix]["outputs"]] == sorted(f"{prefix}.{f}" for f in files), got[prefix]["outputs"]
        assert got[prefix]["size_bytes"] == len(files) * 10 ** k, (prefix, got[prefix]["size_bytes"])


def t_kinds():
    """The warning on missing tetrahedron masses is for TNG's own boxes (their start is no lattice of equal masses), not
    for a twin of one, whatever its folder is called."""
    need_lamina()
    root = TMP / "kinds"
    cmd = "./PS-DTFE in ps_output --grid 64 --exact --field density_a"
    logs = {}
    for sim, marker in (("TNG300-3-Dark", None), ("TNG300-twin-624", "twin.json"), ("TNG100-1", "twin.json")):
        d = root / "TNG" / sim / "snapdir_099"
        write(d / "ps_output.runlog", PS_HEAD.format(binary="PS-DTFE", cmd=cmd, mode="balanced", avg="EXACT (...)", nsub=1, grad="x",
                                                     dev="CPU") + PS_TAIL)
        if marker:
            write(d.parent / marker, json.dumps({"sim": "TNG300", "box_mpc_h": 205, "particles": 624, "redshifts": [0.0]}))
        logs[sim] = d / "ps_output.runlog"
    said = {r["sim"]: [m for _, m in r["stale_reasons"]] for r in lamina_json("scan", "--root", str(root))}
    assert len(said["TNG300-3-Dark"]) == 1, said
    words.say("lamina runs: the note on tetrahedron masses", said["TNG300-3-Dark"])
    assert said["TNG300-twin-624"] == said["TNG100-1"] == [], said
    for sim, log in logs.items():
        assert [m for _, m in lamina_json("log", str(log), "--sim", sim)["stale_reasons"]] == said[sim], sim


def t_log():
    need_lamina()
    log = ROOT / "TNG" / "TNG100-3-Dark" / "snapdir_099" / "ps_output.runlog"
    a = py_record(R.parse_runlog(log, "TNG100-3-Dark", 99))
    b = cc_record(lamina_json("log", str(log), "--sim", "TNG100-3-Dark", "--snap", "99"))
    same(a, b)
    assert b["exact"] and b["gpu"] and b["partitions"] == 8 and b["merge"] == "completion-order", b
    assert b["fields"] == ["density", "velocity", "divergence"] and b["settings"]["alpha_shape"] == 1.5, b
    # '--gpu' in the log of a version without the GPU deposit: a run of the CPU
    now = TMP / "without" / "ps_output.runlog"
    said = "the GPU deposit was removed: this runs on the CPU"
    write(now, re.sub("(RUNNING: .*\n)", rf"\1{said}\n", log.read_text().replace("Metal GPU (--gpu)", ""), count=1))
    assert not lamina_json("log", str(now), "--sim", "TNG100-3-Dark")["gpu"]


DIAG = [
    ("std::bad_alloc\n", []),
    ("all fine\n", [137]),
    ("Error: no snapshots under /x\n", [1]),
    ("No such file or directory: '/Volumes/T7/x'\n", []),
    ("ERROR: neither the snapshot nor the IC file has InitialCoordinates\n", [2]),
    ("ERROR: neither the snapshot nor the IC file has InitialCoordinates\n", []),
    ("Lagrangian input not found\n", [1]),
    ("error: unrecognised option '--foo'\n", [2]),
    ("option '--input' is ambiguous and matches '--input-file'\n", [2]),
    ("scratch points into iCloud Drive\n", [1]),
    ("open: Operation not permitted\n", [1]),
    ("'--resume'\n  refused: other settings\n", [1]),
    ("auto-tune: OVER BUDGET by 3 GB\n", [0]),
    ("auto-tune: OVER BUDGET by 3 GB\nKilled: 9\n", [0]),
    ("nothing to see\r\nhere\r", [3]),
    ("", []),
    ("\n".join(f"line {k}" for k in range(1000)) + "\nstd::bad_alloc", []),
    ("std::bad_alloc\n" + "\n".join(f"line {k}" for k in range(500)), []),
]


def diagnosed(text, codes):
    return lamina_json("diagnose", "-", *(f"--exit-code={c}" for c in codes), stdin=text.encode())


def t_diagnose_words():
    need_lamina()
    said = []
    for text, codes in DIAG:
        said += [f"{(text.split() or [''])[0]}… {text[-60:]!r}, exit {codes}", *(f"  {d['title']}: {d['advice']}" for d in diagnosed(text, codes))]
    words.say("what is said of a failure", said)


def t_diagnose():
    need_lamina()
    for text, codes in DIAG:
        want = [d.action for d in R.diagnose(text, codes)]
        got = [d["action"] for d in diagnosed(text, codes)]
        assert got == want, (text[:60], codes, got, want)


def t_table():
    need_lamina()
    pr = subprocess.run([str(LAMINA), "runs", "--root", str(ROOT)], capture_output=True, text=True, timeout=60)
    assert pr.returncode == 0, pr.stderr
    assert "TNG100-3-Dark" in pr.stdout and "1 h 12 min" in pr.stdout, pr.stdout


def t_app_runs_tab():
    need_lamina()
    if not APP.is_file():
        raise Skip(f"{APP} is not built (make lamina-app)")
    # (an empty home: the app lists what is in ~/Lamina and ~/DTFE-output too)
    env = plain_env(TMP, [LIVE.pid], HOME=TMP / "home")
    pr = subprocess.run([str(APP), "--dump-runs", "--root", str(ROOT), "--dir", str(CUSTOM)], capture_output=True,
                        text=True, timeout=120, env=env)
    assert pr.returncode == 0, pr.stderr
    rows, said = [], []
    for block in pr.stdout.split("\n\x1e\n"):
        if block.strip():
            row, detail = block.split("\ndetail\t", 1)
            cells = row.split("\t")[1:]
            rows.append(cells[5])
            said += [" | ".join(cells), *(f"    {ln}".rstrip() for ln in detail.rstrip().splitlines())]
    records = lamina_json("scan", "--root", str(ROOT), "--dir", str(CUSTOM), env=env)
    assert rows == [r["prefix"] for r in records] and len(rows) == 9, (rows, [r["prefix"] for r in records])
    words.say("the Runs tab: its rows, and each one's details", said)
    pr = subprocess.run([str(LAMINA), "runs", "--root", str(ROOT)], capture_output=True, text=True, timeout=60, env=env)
    words.say("lamina runs: the table", [re.sub("  +", "  ", ln) for ln in pr.stdout.splitlines()])


def t_app_windows():
    """The windows that the Runs tab opens for a run, closed again without a yes; the reason of a later attempt's failure over
    the run's Status."""
    need_lamina()
    if not APP.is_file():
        raise Skip(f"{APP} is not built (make lamina-app)")
    steps = TMP / "windows.json"
    steps.write_text(json.dumps({"steps": [{"rescan": "voids"}, *(
        {"results": "Runs", "row": 0, "button": b, "dialog": str(TMP / "window.png")} for b in ("Make missing files…", "Move to Trash…"))]}))
    pr = subprocess.run([str(APP), "--root", str(ROOT), "--explore-steps", str(steps)], capture_output=True, text=True, timeout=120,
                        env=plain_env(TMP, [LIVE.pid], HOME=TMP / "home"))
    assert pr.returncode == 0, pr.stderr[-500:]
    tips = [tip for text, tip in json.loads(pr.stdout)[1]["status"] if text.endswith("ok, then failed")]
    assert len(tips) == 1 and re.match(r"A later run failed on .* \(Out of memory\)", tips[0]), tips
    words.say("the Runs tab: the windows of its buttons",      # (a question's icon and Yes / No are the system's)
              [x for d in json.loads(pr.stdout)[1:] for x in outline(d["dialog"]) if not re.match(r"text $|button &?(Yes|No)$", x)])


def t_app_rows_again():
    """The runs looked for again, in threads, with snapshot headers that no earlier session has read (and some that cannot be read): the
    rows of --dump-runs; a row stays in the table where its run is still there, and says what is new of it; the filter's go and come."""
    import h5py
    need_lamina()
    if not APP.is_file():
        raise Skip(f"{APP} is not built (make lamina-app)")
    root = TMP / "rows again"
    now = time.time()
    for n, z in ((33, 2.0), (50, 1.0), (99, 0.0)):
        d = root / "TNG" / "TNG50-3-Dark" / f"snapdir_{n:03d}"
        d.mkdir(parents=True)
        if n == 50:
            write(d / f"combined_{n:03d}.hdf5", "x")
        else:
            with h5py.File(d / f"combined_{n:03d}.hdf5", "w") as h:
                h.create_group("Header").attrs.update(BoxSize=35000.0, HubbleParam=0.6774, Redshift=z)
        write(d / "ps_output.a_den", "g" * 100, now - 700)
        write(d / "ps_output.runlog", f"RUNNING: ./PS-DTFE {d}/combined_{n:03d}.hdf5 {d}/ps_output --grid 64 --exact\n  run mode : balanced\n"
              f"  total wall time: {n}s\n", now - 600 - n)
    log = root / "TNG" / "TNG50-3-Dark" / "snapdir_099" / "ps_output.runlog"
    slower = TMP / "slower.runlog"
    slower.write_text(log.read_text().replace("99s", "7m 5s"))

    def env(name):
        return plain_env(TMP, HOME=TMP / "home", LAMINA_CACHE_DIR=TMP / name)
    pr = subprocess.run([str(APP), "--dump-runs", "--root", str(root)], capture_output=True, text=True, timeout=120, env=env("rows at once"))
    assert pr.returncode == 0, pr.stderr
    want = [ln.split("\t")[1:] for ln in pr.stdout.splitlines() if ln.startswith("row\t")]
    steps = TMP / "rows.json"
    steps.write_text(json.dumps({"steps": [{"runs_tab": ""}, {"runs_tab": ""}, {"copy": [[str(slower), str(log)]]}, {"runs_tab": ""},
                                           {"runs_tab": "snapdir_033"}, {"runs_tab": ""}]}))
    pr = subprocess.run([str(APP), "--root", str(root), "--explore-steps", str(steps)], capture_output=True, text=True, timeout=120, env=env("rows in threads"))
    assert pr.returncode == 0, pr.stderr[-500:]
    first, again, changed, few, all_ = json.loads(pr.stdout)
    assert [r[:-1] for r in first["rows"]] == want and len(want) == 3 and {r[3] for r in want} == {"0.00", "2.00", "\u2014"}, (first, want)
    assert (again["rows"], again["kept"]) == (first["rows"], 3), again
    other = [(a, b) for x, y in zip(sorted(first["rows"]), sorted(changed["rows"]), strict=True) for a, b in zip(x, y) if a != b and ":" not in a]
    assert other == [("1 min 39 s", "7 min 05 s")] and changed["kept"] == 3, (other, changed)
    assert [r[4] for r in few["rows"]] == ["033"] and few["kept"] == 1 and all_["rows"] == changed["rows"] and all_["kept"] == 3, (few, all_)


def t_app_quits():
    """The app left while it still looks through a big folder of runs, in a thread of its own."""
    need_lamina()
    if not APP.is_file():
        raise Skip(f"{APP} is not built (make lamina-app)")
    log = (ROOT / "TNG" / "TNG100-3-Dark" / "snapdir_099" / "ps_output.runlog").read_text()
    for k in range(1500):
        write(TMP / "many" / f"SIM{k}" / "snapdir_099" / "ps_output.runlog", log)
    steps = TMP / "quits.json"
    steps.write_text(json.dumps({"steps": [{"results": "Runs"}]}))
    codes = [subprocess.run([str(APP), "--root", str(TMP / "many"), "--explore-steps", str(steps)], capture_output=True, timeout=120,
                            env=plain_env(TMP, [], HOME=TMP / "home")).returncode for _ in range(12)]
    assert codes == [0] * 12, codes


def t_app_voids_column():
    """The app's Voids column: each finished TNG 3D run's lamina void catalogue (lamina voids --status, in the analysis
    cache's lamina folder, where Explore keeps it): absent, cached after lamina voids builds it, stale once the grid
    is rewritten; a run whose grid cannot be read is an error ('—')."""
    import numpy as np
    from scipy import ndimage
    if not APP.is_file():
        raise Skip("./lamina-app is not built (make lamina-app)")
    root = TMP / "voids root"
    d = root / "TNG" / "TNG50-3-Dark" / "snapdir_033"
    d.mkdir(parents=True, exist_ok=True)
    import h5py
    with h5py.File(d / "combined_033.hdf5", "w") as h:
        h.create_group("Header").attrs.update(BoxSize=35000.0, HubbleParam=0.6774, Redshift=2.0)
    g = ndimage.gaussian_filter(np.random.default_rng(1).standard_normal((32,) * 3), 2, mode="wrap")
    rho = np.exp(g / g.std())
    grid = d / "ps_output.a_den"
    (rho / rho.mean()).astype("f4").tofile(grid)
    cmd = f"./PS-DTFE {d}/combined_033.hdf5 {d}/ps_output --grid 32 --exact --field density"
    write(d / "ps_output.runlog", PS_HEAD.format(binary="PS-DTFE", cmd=cmd, mode="balanced",
                                                 avg="EXACT tetrahedron-cell intersection moments (...)", nsub=1,
                                                 grad="from EXACT FACE sums", dev="CPU") + PS_TAIL,
          time.time() - 60)
    os.utime(grid, (time.time() - 120, time.time() - 120))
    bad = root / "TNG" / "TNG50-3-Dark" / "snapdir_050"           # a density 'grid' of 7 bytes: unreadable
    write(bad / "combined_050.hdf5", "x")
    write(bad / "ps_output.a_den", "garbage", time.time() - 120)
    write(bad / "ps_output.runlog", PS_HEAD.format(binary="PS-DTFE", cmd=cmd.replace("033", "050"), mode="balanced",
                                                   avg="EXACT tetrahedron-cell intersection moments (...)", nsub=1,
                                                   grad="from EXACT FACE sums", dev="CPU") + PS_TAIL,
          time.time() - 60)
    cache, lcache = TMP / "voids cache", TMP / "lamina cache"     # the app keeps catalogues in lamina's cache
    env = plain_env(TMP, LAMINA_ANALYSIS_CACHE=cache, LAMINA_CACHE_DIR=lcache)

    def states():
        pr = subprocess.run([str(APP), "--dump-voids", "--root", str(root)], capture_output=True, text=True,
                            timeout=300, env=env)
        assert pr.returncode == 0, pr.stderr[-500:]
        out, cells = {}, {}
        for line in pr.stdout.splitlines():
            if line.startswith("voids\t"):
                _, path, st, why = line.split("\t", 3)
                out[Path(path).parent.name] = (st, why)
            elif line.startswith("row\t"):
                c = line[4:].split("\t")
                cells[c[4]] = c[13]
        return out, cells
    st, cells = states()
    assert st["snapdir_033"][0] == "absent" and st["snapdir_050"][0] == "error", (st, cells)
    said = [f"no catalogue: {cells['033']}", f"a grid that cannot be read: {cells['050']}"]
    held = sorted(p.name for p in lcache.rglob("*")) if lcache.exists() else []      # (the table's remembered headers)
    assert not cache.exists() and held in ([], ["explore", "values-v1.tsv"]), ("the status wrote into the cache", held)
    pr = subprocess.run([str(LAMINA), "voids", str(grid), "--cache-dir", str(lcache / "voids")], capture_output=True,
                        text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-300:]
    st, cells = states()
    assert st["snapdir_033"][0] == "cached", (st, cells)
    said.append(f"a catalogue: {cells['033']}")
    grid.write_bytes(grid.read_bytes()[::-1])
    st, cells = states()
    assert st["snapdir_033"][0] == "stale", (st, cells)
    words.say("the Runs tab: its Voids column", [*said, f"a catalogue of an older grid: {cells['033']}"])
    # its missing files on a nearly full disk: the copies that keep 100 GB free are not offered
    steps = TMP / "missing.json"
    steps.write_text(json.dumps({"steps": [{"rescan": "voids"}, {"results": "Runs"},
                                           {"results": "Runs", "row": 1, "button": "Make missing files…", "dialog": str(TMP / "window.png")}]}))
    pr = subprocess.run([str(APP), "--root", str(root), "--explore-steps", str(steps)], capture_output=True, text=True, timeout=120,
                        env={**env, "LAMINA_FREE_DISK_GB": "50"})
    assert pr.returncode == 0, pr.stderr[-500:]
    words.say("the Runs tab: the missing files on a nearly full disk", outline(json.loads(pr.stdout)[-1]["dialog"]))
    # two runs selected: what either lacks, the sizes together; each gets its own jobs, for what it lacks itself
    d2 = root / "TNG" / "TNG50-3-Dark" / "snapdir_067"
    shutil.copytree(d, d2)
    (d2 / "combined_033.hdf5").rename(d2 / "combined_067.hdf5")
    log = d2 / "ps_output.runlog"
    log.write_text(log.read_text().replace("033", "067"))
    for f, ago in ((d2 / "ps_output.a_den", 120), (log, 60)):
        os.utime(f, (time.time() - ago, time.time() - ago))
    (d2 / "ps_output.a_vel").write_bytes(bytes(3 * 4 * 32**3))
    several = {"results": "Runs", "rows": [0, 1, 2], "button": "Make missing files…", "dialog": str(TMP / "window.png")}
    steps.write_text(json.dumps({"steps": [{"rescan": "voids"}, {"results": "Runs"}, several,
                                           {**several, "tick": ["Void catalogue", "Divergence, shear, vorticity and gradient", "potential φ",
                                                                                "Q-criterion"]}]}))
    pr = subprocess.run([str(APP), "--root", str(root), "--explore-steps", str(steps)], capture_output=True, text=True, timeout=120,
                        env={**env, "LAMINA_FREE_DISK_GB": "2000"})
    assert pr.returncode == 0, pr.stderr[-500:]
    shown, queued = json.loads(pr.stdout)[-2:]
    words.say("the Runs tab: the missing files of several runs", [*outline(shown["dialog"]), *queued["queue"]])


def t_app_tng_fields():
    """Make missing files offers those of TNG's own fields whose columns are beside the snapshot (here its potential, and of the gas
    the density: no spread, no temperature) and which the output has not, of a run of the whole periodic box."""
    import h5py
    if not APP.is_file():
        raise Skip("./lamina-app is not built (make lamina-app)")
    root = TMP / "tng fields"
    now = time.time()
    for sim, box in (("TNG50-3", "--periodic"), ("TNG50-4", "--periodic --grid-window 0 9 0 9 0 9")):
        d = root / "TNG" / sim / "snapdir_033"
        (d / "columns").mkdir(parents=True)
        for file, group, columns in (("combined_033.hdf5", "PartType1", ("Coordinates", "Potential")),
                                     ("columns/snap_033.0.hdf5", "PartType0", ("Coordinates", "Masses", "InternalEnergy"))):
            with h5py.File(d / file, "w") as h:
                h.create_group("Header").attrs.update(BoxSize=35000.0, HubbleParam=0.6774, Redshift=2.0, Time=1 / 3, NumFilesPerSnapshot=1)
                for c in columns:
                    h[f"{group}/{c}"] = [[1.0] * 3] * 8 if c == "Coordinates" else [1.0] * 8
        write(d / "ps_output.a_den", bytes(4 * 32**3), now - 120, raw=True)
        cmd = f"./PS-DTFE {d}/combined_033.hdf5 {d}/ps_output --grid 32 {box} --exact --field density_a"
        write(d / "ps_output.runlog", PS_HEAD.format(binary="PS-DTFE", cmd=cmd, mode="balanced", avg="EXACT tetrahedron-cell intersection moments (...)",
                                                     nsub=1, grad="from EXACT FACE sums", dev="CPU") + PS_TAIL, now - 60)
    steps = TMP / "tng fields.json"
    window = {"results": "Runs", "button": "Make missing files…", "dialog": str(TMP / "window.png")}

    def ask(*rest):
        steps.write_text(json.dumps({"steps": [{"rescan": "voids"}, {"results": "Runs"}, *rest]}))
        pr = subprocess.run([str(APP), "--root", str(root), "--explore-steps", str(steps)], capture_output=True, text=True, timeout=120,
                            env=plain_env(TMP, HOME=TMP / "home", LAMINA_CACHE_DIR=TMP / "tng cache", LAMINA_FREE_DISK_GB="2000"))
        assert pr.returncode == 0, pr.stderr[-500:]
        return json.loads(pr.stdout)[2:]
    both, one, other = ask({**window, "rows": [0, 1]}, {**window, "row": 0, "tick": ["gas density ρ/ρ̄"]}, {**window, "row": 1})
    lines = [outline(x["dialog"]) for x in (both, one, other)]
    whose = [next(ln for ln in x if "snapshot 033" in ln) for x in lines[1:]]
    whole, window_only = (lines[1], lines[2]) if "TNG50-3 " in whose[0] else (lines[2], lines[1])
    assert "group TNG's own fields" in whole and "group TNG's own fields" not in window_only, (whole, window_only)
    assert [ln.strip()[4:] for ln in whole if "φ" in ln or "gas" in ln or "dispersion" in ln] == ["potential φ", "gas density ρ/ρ̄"], whole
    write(root / "TNG" / "TNG50-3" / "snapdir_033" / "ps_output.a_gasDen", bytes(4 * 32**3), raw=True)
    left = outline(ask({**window, "rows": [0, 1]})[0]["dialog"])
    assert "  [ ] potential φ" in left and "gas density" not in str(left), left
    words.say("the Runs tab: TNG's own fields among the missing files", [*lines[0], *one["queue"]])


def t_app_asleep():
    """A run chosen while the data disk sleeps: its details are there at once, and the window asks the disk nothing, nor before Move to
    Trash asks."""
    disk = SlowDisk(TMP / "asleep", ROOT, longest=3)
    steps, sleep = TMP / "asleep.json", {"job_tabs": [disk.sleep()], "no_wait": True}

    def session(*rest):
        disk.reset()
        steps.write_text(json.dumps({"steps": [{"rescan": True}, {"results": "Runs"}, *rest]}))
        pr = subprocess.run([str(APP), "--root", str(ROOT), "--explore-steps", str(steps)], capture_output=True, text=True, timeout=120,
                            env=disk.env(plain_env(TMP, HOME=TMP / "home", LAMINA_CACHE_DIR=TMP / "asleep cache")))
        assert pr.returncode == 0, pr.stderr[-500:]
        assert not disk.noted(), disk.noted()[:5]
        return pr.stdout
    said = session(sleep, {"results": "Runs", "row": 0}, {"widgets": True})
    assert re.search(r"Outputs\\t\d+ files?, < 0.1 GB", said), re.findall("Outputs.{60}", said)
    said = session({"results": "Runs", "row": 0}, sleep, {"results": "Runs", "button": "Move to Trash…", "dialog": str(TMP / "asleep.png")})
    assert "to the Trash?" in said, said[-800:]


try:
    ROOT, CUSTOM, LIVE = build_root()
    words = AppGolden("py_lamina_runs_test", TMP, mask=[(r"(?<!built )\d{4}-\d\d-\d\d \d\d:\d\d", "<time>")])
    check("lamina runs scan == results.scan_runs, every field of every record", t_scan,
          windows="the made-up runs carry POSIX process ids, which the launcher's Python reference and lamina read differently there (a live check of a pid that never ran)")
    check("lamina runs log == results.parse_runlog", t_log)
    check("lamina runs: a run's files without those of a longer prefix ('ps_output' beside 'ps_output.v2')", t_longer_prefixes)
    words.check("lamina runs: the note on tetrahedron masses for TNG's boxes, not for a twin's run", t_kinds, windows=None)
    check("lamina runs diagnose: the action of results.diagnose (log tails, exit codes)", t_diagnose)
    words.check("what lamina runs diagnose says of them", t_diagnose_words)
    check("lamina runs: the table", t_table)
    words.check("lamina-app's Runs tab: the runs of lamina runs scan, and what the tab and the table say of them", t_app_runs_tab)
    words.check("lamina-app's Runs tab: the windows it asks in", t_app_windows)
    words.check("lamina-app's Runs tab: TNG's own fields among the missing files", t_app_tng_fields, windows=None)
    check("lamina-app's Runs tab: looked for again in threads: a row changes only where its run has, headers read once", t_app_rows_again)
    check("lamina-app quits while it looks for runs", t_app_quits)
    check("lamina-app's Runs tab on a data disk that sleeps: a run chosen, Move to Trash asked for", t_app_asleep, windows=None)
    words.check("lamina-app's Voids column: lamina's catalogue absent, cached, stale after a rewrite, an unreadable grid",
                t_app_voids_column, windows=None)
finally:
    if LIVE is not None:
        LIVE.kill()   # (SIGKILL; TerminateProcess on Windows)
        LIVE.wait()
raise SystemExit(summary())
