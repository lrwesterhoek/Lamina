"""lamina runs (src/analysis/runlog.cc) against the launcher's Python reader (tests/reference/gui/results.py), which the Qt app
replaces: the same run records from the same run logs, field by field, and the same failure diagnoses.
  * scan: a data root with TNG-style and flat simulation folders, and a custom-output folder: logs of record, failed,
    killed, running and resumable attempts after them (a live 'PS-DTFE' process and its progress sidecar), an older
    version's log, '\\r' line ends and bytes that are not UTF-8, the header lines, GPU retry tallies, wall time, peak
    memory, inputs beside the outputs, a custom run's settings sidecar;
  * every derived field: settings, options text, notes (stale_reasons), void candidates, outputs and their size;
  * log: one log read alone; diagnose: the failure advice for log tails and exit codes;
  * the Qt app's Runs tab (lamina-app --dump-runs) against the PySide6 launcher's (runs_view.RunsBrowser): the same
    table texts and details, row by row (the Voids column aside: the app has no void cache yet).
Usage:  python3 tests/py_lamina_runs_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import shutil
import site
import subprocess
import sys
import time
from pathlib import Path

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_runs_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")

import results as R  # noqa: E402


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")


def lamina_json(*args, stdin=None):
    pr = subprocess.run([str(LAMINA), "runs", *args, "--json"], input=stdin, capture_output=True, timeout=60)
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
        "attempt_cause": r.attempt_cause, "attempt_resume_refused": r.attempt_resume_refused,
        "attempt_rewrote": r.attempt_rewrote, "progress": r.progress, "progress_text": R.progress_text(r.progress),
        "older": r.older, "exact": r.exact, "face_gradient": r.face_gradient, "volume_weighted": r.volume_weighted,
        "estimator": r.estimator, "precision": r.precision, "dim": r.dim, "grid": r.grid, "partitions": r.partitions,
        "partition": r.partition, "max_concurrent": r.max_concurrent, "nsub": r.nsub, "gpu": r.gpu,
        "sliced": r.sliced, "fields": r.fields, "merge": r.merge, "run_mode": r.run_mode,
        "options_text": r.options_text(), "settings": r.settings(), "size_bytes": r.size_bytes,
        "log_files": [str(p) for p in r.log_files()], "checkpoint_dir": str(r.checkpoint_dir()),
        "void_candidate": R.void_candidate(r), "stale_reasons": [list(n) for n in R.stale_reasons(r)],
        "custom_settings": R.custom_settings(r),
    }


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
    cc = lamina_json("scan", "--root", str(ROOT), "--dir", str(CUSTOM))
    for r in cc:
        r.pop("finished_text")
    assert [r["path"] for r in py] == [r["path"] for r in cc], ([r["path"] for r in py], [r["path"] for r in cc])
    for a, b in zip(py, cc):
        same(a, b, a["path"])
    states = sorted(r["attempt"] for r in py)
    assert states == sorted(["", "", "", "killed", "killed", "resumable", "running", "failed"]), states
    by = {(r["sim"], r["prefix"], r["snap"]): r for r in cc}
    run = by[("TNG300-3-Dark", "ps_output", 33)]
    assert run["progress_text"] == "merge 1/4 (25%), elapsed 1m 01s, 2.5 GB, 2 GPU retries (oom 2)", run["progress_text"]
    old = by[("TNG50-3-Dark", "dtfe_output", 50)]
    assert old["older"] and old["options_text"] == "older version" and "\ufffd" in old["command"], old
    assert old["wall_seconds"] == 3491.0 and old["build_time"] == "2026-11-01T00:00:00", old
    refused = by[("TNG50-3-Dark", "ps_output", 4)]
    assert refused["attempt"] == "failed" and refused["attempt_resume_refused"], refused
    first = by[("TNG100-3-Dark", "ps_output", 99)]
    assert first["attempt_rewrote"] == 1 and first["attempt_cause"] == "Out of memory", first
    assert [Path(o).name for o in first["outputs"]] == ["ps_output.a_den", "ps_output.a_div", "ps_output.a_vel"], first
    mine = by[("", "mine", None)]
    assert mine["custom_settings"]["grid"] == 64 and [Path(o).name for o in mine["outputs"]] == ["mine.a_den"], mine


def t_log():
    need_lamina()
    log = ROOT / "TNG" / "TNG100-3-Dark" / "snapdir_099" / "ps_output.runlog"
    a = py_record(R.parse_runlog(log, "TNG100-3-Dark", 99))
    b = lamina_json("log", str(log), "--sim", "TNG100-3-Dark", "--snap", "99")
    b.pop("finished_text")
    same(a, b)
    assert b["exact"] and b["gpu"] and b["partitions"] == 8 and b["merge"] == "completion-order", b
    assert b["fields"] == ["density", "velocity", "divergence"] and b["settings"]["alpha_shape"] == 1.5, b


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


def t_diagnose():
    need_lamina()
    for text, codes in DIAG:
        want = [{"title": d.title, "advice": d.advice, "action": d.action} for d in R.diagnose(text, codes)]
        args = ["diagnose", "-"] + [f"--exit-code={c}" for c in codes]
        got = lamina_json(*args, stdin=text.encode())
        assert got == want, (text[:60], codes, got, want)


def t_table():
    need_lamina()
    pr = subprocess.run([str(LAMINA), "runs", "--root", str(ROOT)], capture_output=True, text=True, timeout=60)
    assert pr.returncode == 0, pr.stderr
    assert "TNG100-3-Dark" in pr.stdout and "resumable" in pr.stdout and "1h 12m" in pr.stdout, pr.stdout


def t_app_runs_tab():
    if not APP.is_file():
        raise Skip(f"{APP} is not built (make lamina-app)")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        raise Skip("no PySide6 for the launcher's own Runs tab")
    import runs_view as RV
    app = QApplication.instance() or QApplication([])
    RV.RunsBrowser._start_void_status = lambda self: None      # no void_cache.py helper here
    w = RV.RunsBrowser(lambda: str(ROOT), lambda: [str(CUSTOM)])
    w.reload()
    voids = RV.COLUMNS.index("Voids")
    want = []
    for r in range(w.table.rowCount()):
        cells = [w.table.item(r, c).text() for c in range(w.table.columnCount()) if c != voids]
        w.table.selectRow(r)
        app.processEvents()
        want.append((cells, w.detail.toPlainText()))
    # (an empty home: the app lists what is in ~/DTFE-output too)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", HOME=str(TMP / "home"), PYTHONUSERBASE=site.getuserbase())
    pr = subprocess.run([str(APP), "--dump-runs", "--root", str(ROOT), "--dir", str(CUSTOM)], capture_output=True,
                        text=True, timeout=120, env=env)
    assert pr.returncode == 0, pr.stderr
    got = []
    for block in pr.stdout.split("\n\x1e\n"):
        if not block.strip():
            continue
        row, detail = block.split("\ndetail\t", 1)
        assert row.startswith("row\t"), row
        got.append((row[4:].split("\t"), detail))
    assert len(got) == len(want) == 8, (len(got), len(want))
    for (gc, gd), (wc, wd) in zip(got, want):
        assert gc == wc, (gc, wc)
        assert gd == wd, (gd, wd)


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
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", LAMINA_ANALYSIS_CACHE=str(cache), LAMINA_CACHE_DIR=str(lcache),
               LAMINA_REPO=str(REPO))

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
                cells[c[1]] = c[9]
        return out, cells
    st, cells = states()
    assert st["snapdir_033"][0] == "absent" and cells["033"] == "absent", (st, cells)
    assert st["snapdir_050"][0] == "error" and cells["050"] == "\u2014", (st, cells)
    assert not cache.exists() and not lcache.exists(), "the status wrote into the cache"
    pr = subprocess.run([str(LAMINA), "voids", str(grid), "--cache-dir", str(lcache / "voids")], capture_output=True,
                        text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-300:]
    st, cells = states()
    assert st["snapdir_033"][0] == "cached" and cells["033"] == "cached", (st, cells)
    grid.write_bytes(grid.read_bytes()[::-1])
    st, cells = states()
    assert st["snapdir_033"][0] == "stale" and cells["033"] == "stale", (st, cells)


try:
    ROOT, CUSTOM, LIVE = build_root()
    check("lamina runs scan == results.scan_runs, every field of every record", t_scan,
          windows="the made-up runs carry POSIX process ids, which the launcher's Python reference and lamina read differently there (a live check of a pid that never ran)")
    check("lamina runs log == results.parse_runlog", t_log)
    check("lamina runs diagnose == results.diagnose (log tails, exit codes)", t_diagnose)
    check("lamina runs: the table", t_table)
    check("lamina-app's Runs tab == the PySide6 launcher's (table texts, details, row by row)", t_app_runs_tab,
          windows="the made-up runs carry POSIX process ids, which the launcher's Python reference and lamina read differently there (a live check of a pid that never ran)")
    check("lamina-app's Voids column: lamina's catalogue absent, cached, stale after a rewrite, an unreadable grid",
          t_app_voids_column)
finally:
    if LIVE is not None:
        LIVE.kill()   # (SIGKILL; TerminateProcess on Windows)
        LIVE.wait()
raise SystemExit(summary())
