"""The memory and the disk space a job needs, said before it runs (src/analysis/jobs/run_plan.cc, src/app/job_tabs_plan.cc):
  * the programs' plan from the snapshot's header alone (--auto-tune-plan) never under the exact one (--auto-tune-report),
    with the same split and nothing written; what the drivers print of it with AUTO_TUNE_REPORT=plan;
  * lamina diskplan: the fast-read copies and the kept tessellation;
  * the Grids tab: the lines that appear after a change (it fits; it does not fit this computer; it does not fit beside a
    program that is running), the peak of an earlier run where that is larger, the bytes to write and each optional
    output's size; an own file; a slice stack in one run only where the memory holds it;
  * the folders in iCloud that the programs refuse, in one sentence.
Usage:  python3 tests/py_lamina_memory_test.py      (exit 0 = pass; needs ./lamina, ./lamina-app, ./PS-DTFE, ./DTFE)"""
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from _app_golden import only_programs
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_memory_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
ROOT = TMP / "data root"
SIM = ROOT / "TNG50" / "TNG50-3-Dark"
GB = 2 ** 30
for name in ("LAMINA_FREE_GB", "LAMINA_RAM_GB", "LAMINA_MEM_BUDGET_GB", "LAMINA_MEM_FRACTION", "LAMINA_DATA_ROOT"):
    os.environ.pop(name, None)


def snapshot(path, side, particles=True):
    """A Gadget snapshot of side³ particles in 51.7 Mpc/h; particles=False: its header, with the datasets empty."""
    import h5py
    import numpy as np
    n = side ** 3
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        at = h.create_group("Header").attrs
        at["NumPart_ThisFile"] = at["NumPart_Total"] = np.array([0, n, 0, 0, 0, 0], dtype="u4")
        at["NumPart_Total_HighWord"], at["MassTable"] = np.zeros(6, "u4"), np.array([0, 1.0, 0, 0, 0, 0])
        at["BoxSize"], at["Time"], at["Redshift"], at["NumFilesPerSnapshot"] = 51700.0, 1.0, 0.0, 1
        at["Omega0"], at["OmegaLambda"], at["HubbleParam"] = 0.3089, 0.6911, 0.6774
        g = h.create_group("PartType1")
        x = np.random.default_rng(5).uniform(0, 51700, (n, 3)).astype("f4") if particles else None
        for name in ("Coordinates", "InitialCoordinates", "Velocities"):
            if particles:
                g[name] = x if name != "Velocities" else 0 * x
            else:
                g.create_dataset(name, (n, 3), "f4", chunks=(2 ** 16, 3))
        g.create_dataset("ParticleIDs", data=np.arange(n, dtype="u8")) if particles else g.create_dataset(
            "ParticleIDs", (n,), "u8", chunks=(2 ** 16,))
    return path


def need(*programs):
    for p in programs:
        if not Path(p).is_file():
            raise Skip(f"{p} is not built")


RUNNING = []                                # (the stand-ins of a_program: no other run of this computer counts)


def environment(**more):
    # (the disk has room here, for the app and for the particles a plan keeps on it)
    return {k: v for k, v in {**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "LAMINA_FREE_DISK_GB": "2000",
                              "LAMINA_PARTICLE_STORE_KEEP_GB": "0", "PATH": only_programs(TMP, RUNNING), **more}.items()
            if v is not None}


def report(program, snap, *args, plan=False, folder="none", **env):
    pr = subprocess.run([str(REPO / program), str(snap), str(TMP / folder / "out"), "--input-format", "105", "--mpc-unit",
                         "677.4", *args, "--auto-tune-plan" if plan else "--auto-tune-report"],
                        capture_output=True, text=True, timeout=300, env=environment(OMP_NUM_THREADS="2", **env))
    line = next((ln for ln in pr.stdout.splitlines() if ln.startswith("AUTO-TUNE-REPORT ")), None)
    return line and {k: float(v) for k, v in (w.split("=", 1) for w in line.split()[1:]) if k != "device"}


def t_plan():
    need(REPO / "PS-DTFE", REPO / "DTFE")
    snap = snapshot(TMP / "random.hdf5", 32)
    fields = ["--field", "density_a", "velocity_a", "gradient_a"]
    for program in ("PS-DTFE", "DTFE"):
        for grid in ("64", "512", "1024"):
            for ram in ("64", "8"):
                got = report(program, snap, "--grid", grid, *fields, plan=True, LAMINA_RAM_GB=ram)
                want = report(program, snap, "--grid", grid, *fields, LAMINA_RAM_GB=ram)
                assert got and want and got["budget_gb"] == want["budget_gb"] == round(0.6 * float(ram), 2), (program, grid, got, want)
                assert got["partition"] == want["partition"], (program, grid, ram, got, want)
                assert 0.98 * want["predicted_gb"] - 0.01 <= got["predicted_gb"] <= 1.1 * want["predicted_gb"] + 0.2, (program, grid, got, want)
    # PS-DTFE in one sweep of the box (many cells a particle, an output folder that is there): its planes are planned, not whole
    # grids. One that is to keep its tessellation goes so too
    (TMP / "there").mkdir(exist_ok=True)
    sweep = ["--grid", "512", "--periodic", *fields[:3]]
    got, want = (report("PS-DTFE", snap, *sweep, plan=plan, folder="there", LAMINA_RAM_GB="64") for plan in (True, False))
    assert got and want and "planes_gb" in got and "planes_gb" in want and abs(got["predicted_gb"] - want["predicted_gb"]) <= 0.1, (got, want)
    kept = report("PS-DTFE", snap, *sweep, "--tessellation-cache", str(TMP / "there"), "--flat-mesh", plan=True, folder="there",
                  LAMINA_RAM_GB="64")
    assert kept and "planes_gb" in kept and kept["predicted_gb"] > got["predicted_gb"], (kept, got)
    # a snapshot whose particles cannot be read is planned all the same: only its header is
    head = snapshot(TMP / "head.hdf5", 540, particles=False)
    bare, kept = (report("PS-DTFE", head, *sweep, *more, plan=True, folder="there", LAMINA_RAM_GB="64")
                  for more in ((), ("--tessellation-cache", str(TMP / "there"), "--flat-mesh")))
    assert bare and kept and "planes_gb" in bare and "planes_gb" in kept and kept["predicted_gb"] > bare["predicted_gb"], (bare, kept)
    assert not any((TMP / "there").iterdir())
    t0 = time.time()
    assert report("PS-DTFE", head, "--grid", "1024", *fields, plan=True, LAMINA_RAM_GB="64")["predicted_gb"] > 4 * 13
    assert time.time() - t0 < 20 and not (TMP / "none").exists()


def t_disk_plan():
    need(LAMINA, REPO / "PS-DTFE")
    snap = TMP / "head.hdf5" if (TMP / "head.hdf5").exists() else snapshot(TMP / "head.hdf5", 540, particles=False)
    run = [str(REPO / "PS-DTFE"), str(snap), str(TMP / "out"), "--input-format", "105", "--grid", "1024", "--mpc-unit", "677.4",
           "--field", "density_a", "velocity_a"]

    def steps(*options):
        pr = subprocess.run([str(LAMINA), "diskplan", *options, "--", *run], capture_output=True, text=True, timeout=60, env=environment())
        rows = [ln.split("\t") for ln in pr.stdout.splitlines() if ln.startswith("DISK-PLAN\t")]
        out = {}
        for r in rows:
            out[r[2]] = out.get(r[2], 0) + float(r[1])
        return out
    cube = 4 * 1024 ** 3
    bare, all_ = steps(), steps("--bricks", "1", "--tessellation", "1")
    assert "bricks" not in bare and "tessellation" not in bare and all_["run"] == bare["run"] >= 4 * cube, (bare, all_)
    assert 4 * cube <= all_["bricks"] <= 4.1 * cube, all_
    assert 250 <= all_["tessellation"] / 540 ** 3 <= 300, all_                              # (compact copies alone)


def pages(jobs, tab=1, **env):
    """The tab after its plan: its checks, its estimate line and its labels."""
    req = TMP / "tabs.json"
    folders = {"scratch": next((d["scratch_dir"] for d in jobs.values() if d.get("scratch_dir")), "")}
    req.write_text(json.dumps({"folders": folders, "jobs": {"data": {"data_root": str(ROOT)}, **jobs}, "tabs": [tab], "plan": True}))
    pr = subprocess.run([str(APP), "--root", str(ROOT), "--dump-tabs", str(req)], capture_output=True, text=True, timeout=300,
                        env=environment(**env))
    assert pr.returncode == 0, pr.stderr[-800:]
    t = json.loads(pr.stdout)["tabs"][0]

    def texts(node):
        if isinstance(node, dict):
            if isinstance(node.get("text"), str):
                yield node["text"]
            for v in node.values():
                yield from texts(v)
        elif isinstance(node, list):
            for v in node:
                yield from texts(v)
    return [c[0] for c in t["panel"]["checks"]], t["panel"]["estimate"], list(texts(t["page"]))


def grids(**more):
    return {"spec": {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99], "estimator": "ps", "grid": 1024,
                     "quality": "exact", "fields": ["density_a", "velocity_a"], **more}}


def gb(text):
    return float(text.replace(",", ""))


MEMORY = re.compile(r"needs ~([\d.,]+) of ([\d.,]+) GB")
FITS = re.compile(r"Memory: (?:probably )?fits \(~([\d.,]+) of ([\d.,]+) GB\)")
SCRATCH = re.compile(r"Not enough disk for the scratch folder: ~([\d.,]+) GB needed, ([\d.,]+) GB free")


def said(pattern, checks):
    m = next((m for m in map(pattern.search, checks) if m), None)
    return m and tuple(gb(x) for x in m.groups())


def t_grids_tab():
    need(LAMINA, APP, REPO / "PS-DTFE")
    snapshot(SIM / "snapdir_099" / "combined_099.hdf5", 540, particles=False)
    checks, estimate, labels = pages(grids(), LAMINA_RAM_GB="64")
    fits = said(FITS, checks)
    assert fits and fits[1] == 38.4 and 16 < fits[0] <= 38.4 and not said(MEMORY, checks), checks    # (its grids alone: 16)
    # what it writes, beside the free disk; each optional output's own size
    m = re.search(r"≈ ([\d.,]+) GB to write, ([\d.,]+) GB free", estimate)
    assert m and gb(m.group(2)) == 2000, estimate
    sizes = {k: next((gb(s.group(1)) for t in labels if t.startswith(k) for s in [re.search(r"\(([\d.,]+) GB\)$", t)] if s), None)
             for k in ("Keep a tessellation for zooms", "Keep fast-read copies", "Mean-field")}
    assert sizes["Keep fast-read copies"] == 17.2 and 39 < sizes["Keep a tessellation for zooms"] < 48, (sizes, labels)
    # too large for the computer: a warning with what to do, and nothing of a computer with 64 GB
    checks, _, _ = pages(grids(), LAMINA_RAM_GB="16")
    short = said(MEMORY, checks) or said(re.compile(r"([\d.,]+) GB of grids do not fit in ([\d.,]+) GB"), checks)
    assert short and short[1] == 9.6 and not said(FITS, checks), checks
    # a second simulation ticked: the same grids, the same line, once
    large = re.compile(r"([\d.,]+ GB) of grids do not fit in ")
    one = [c for c in pages(grids(), LAMINA_RAM_GB="16", LAMINA_FREE_GB="16")[0] if large.search(c)]
    snapshot(ROOT / "TNG100" / "TNG100-3-Dark" / "snapdir_099" / "combined_099.hdf5", 540, particles=False)
    several = {**grids(), "pipeline": {"data_root": str(ROOT), "sims": ["TNG50-3-Dark", "TNG100-3-Dark"], "slice": False}}
    two = pages(several, LAMINA_RAM_GB="16", LAMINA_FREE_GB="16")[0]
    assert len(one) == 1 and [c for c in two if "do not fit" in c or "needs" in c] == one, (one, two)
    # half the grid: planned anew, and less
    checks = pages(grids(grid=512), LAMINA_RAM_GB="64")[0]
    half = said(FITS, checks)
    assert half and half[0] < fits[0], (half, fits)
    # a plan near the budget is not sure: it does not see how clustered the particles are
    assert [any("probably" in c for c in checks), half[0] > 0.8 * 38.4] in ([True, True], [False, False]), checks
    checks = pages(grids(grid=256, advanced={"mem_budget_gb": 100}), LAMINA_RAM_GB="128")[0]
    small = said(FITS, checks)[0]
    assert not any("probably" in c for c in checks), checks
    checks = pages(grids(grid=256, advanced={"mem_budget_gb": int(small) + 1}), LAMINA_RAM_GB="128")[0]
    assert said(FITS, checks) and any("probably" in c for c in checks), (small, checks)


def t_new_slice():
    """The bytes to write of a new slice: its point values for each snapshot, and its own file once, only while that is to be made."""
    import h5py
    need(LAMINA, APP, REPO / "PS-DTFE")
    snap = snapshot(SIM / "snapdir_099" / "combined_099.hdf5", 540, particles=False)
    job = {**grids(grid=512), "pipeline": {"data_root": str(ROOT), "sims": ["TNG50-3-Dark"], "slice": True, "nu": 8192, "render": False}}

    def written(jobs):
        estimate = pages(jobs, LAMINA_RAM_GB="256")[1]
        m = re.search(r"≈ ([\d.,]+) GB to write", estimate)
        assert m, estimate
        return gb(m.group(1))
    without, before = written(grids(grid=512)), written(job)
    points = 8192 ** 2
    plane = SIM / "hires_plane_z8192"
    with h5py.File(snap, "r") as f:
        box = float(f["Header"].attrs["BoxSize"]) / 677.4
    plane.with_suffix(".json").write_text(json.dumps({"box": box, "nu": 8192, "nv": 8192, "axis": "z", "center": box / 2, "planes": 1}))
    with open(plane.with_suffix(".bin"), "wb") as f:
        f.truncate(24 * points)
    try:
        after = written(job)
    finally:
        for sfx in (".json", ".bin"):
            plane.with_suffix(sfx).unlink()
    values = (8 + 4 + 24 + 48 + 4 + 72) * points / 1e9
    assert abs(after - without - values) < 0.15 and abs(before - after - 24 * points / 1e9) < 0.15, (without, before, after, values)


def t_scratch():
    """A scratch folder without room for the grids: its need beside its free space, and no word that the memory fits."""
    need(LAMINA, APP, REPO / "PS-DTFE")
    snapshot(SIM / "snapdir_099" / "combined_099.hdf5", 540, particles=False)
    folder = TMP / "scratch"
    folder.mkdir(exist_ok=True)
    job = grids(scratch_dir=str(folder))
    checks = pages(job, LAMINA_RAM_GB="64")[0]
    assert said(FITS, checks) and not said(SCRATCH, checks), checks
    # (one sweep of the box has no grids to put there, partitions have)
    assert not said(SCRATCH, pages(job, LAMINA_RAM_GB="64", LAMINA_FREE_DISK_GB="20")[0])
    checks = pages(job, LAMINA_RAM_GB="64", LAMINA_FREE_DISK_GB="20", LAMINA_PS_SWEEP="0")[0]
    short = said(SCRATCH, checks)
    assert short and short[1] == 20 and 4 * 4 * 1.07 < short[0] < 60, checks                # (density and velocity, 1024³ floats)
    assert not said(FITS, checks) and not said(MEMORY, checks) and not any("Ready to run" in c for c in checks), checks
    # short of memory too: only what is left to change; a disk that holds not even the first of two says so
    snapshot(SIM / "snapdir_098" / "combined_098.hdf5", 540, particles=False)
    checks = pages(grids(scratch_dir=str(folder), snapshots=[98, 99]), LAMINA_RAM_GB="8", LAMINA_FREE_GB="1000", LAMINA_FREE_DISK_GB="10",
                   LAMINA_PARTICLE_STORE_KEEP_GB="1000000")[0]              # (PS-DTFE asks the disk itself: none left for the particles)
    assert any(re.search(r"^\S+ +Each snapshot needs ~[\d.,]+ of [\d.,]+ GB: use fewer fields$", c) for c in checks), checks
    assert any(re.search(r"Not enough disk: ~[\d.,]+ GB needed per snapshot, 10\.0 GB free$", c) for c in checks), checks


@contextlib.contextmanager
def a_program(script, *args):
    """A copy of bash named PS-DTFE that runs, as a program of the app's with these arguments."""
    fake = TMP / "bin" / "PS-DTFE"
    fake.parent.mkdir(exist_ok=True)
    if not fake.exists():
        shutil.copy(shutil.which("bash"), fake)
        if sys.platform == "darwin":
            subprocess.run(["codesign", "-f", "-s", "-", str(fake)], check=True, capture_output=True)
    (TMP / "in.hdf5").write_text(script)
    other = subprocess.Popen([str(fake), str(TMP / "in.hdf5"), *args], start_new_session=True)
    RUNNING.append(other.pid)
    try:
        time.sleep(1)
        yield other
    finally:
        RUNNING.remove(other.pid)
        os.killpg(other.pid, signal.SIGKILL)
        other.wait()


def t_beside_a_program():
    """A run that fits the computer but not beside the program that is running: that program is named; one that still fits:
    no word of it. Beside Explore's tessellation that is named where the run would fit without it, else what the run needs."""
    need(LAMINA, APP, REPO / "PS-DTFE")
    with a_program("sleep 300\n", str(TMP / "other" / "ps_output"), "--grid", "64"):
        installed = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB
        small = grids(sim="Small", keep_tess=True)
        snapshot(ROOT / "Small" / "snapdir_099" / "combined_099.hdf5", 64, particles=False)
        roomy = pages(small, LAMINA_FREE_GB=str(installed))[0]
        assert said(FITS, roomy) and not any("running" in c for c in roomy), roomy
        tight = pages(small, LAMINA_FREE_GB="4.5")[0]
        line = next((c for c in tight if "is running" in c or "are running" in c), "")
        assert re.search(r"PS-DTFE.* running: 4\.5 GB free, this run needs ~[\d.]+ GB", line) and not said(MEMORY, tight), tight
        assert said(FITS, pages(grids(sim="Small", grid=384, keep_tess=True), LAMINA_FREE_GB="4.5")[0])
    held = re.compile(r"tessellation holds (?:< )?([\d.]+) GB")
    with a_program("sleep 300\n", str(TMP / "server"), "--serve"):               # (a server that holds next to nothing)
        assert said(FITS, pages(small, LAMINA_FREE_GB=str(installed))[0])
        tight = pages(small, LAMINA_FREE_GB="4.5")[0]
        assert said(MEMORY, tight) and said(held, tight) and not any("Ready to run" in c for c in tight), tight
    # one that holds what the run is short of
    small = grids(sim="Small", grid=384, keep_tess=True)
    with a_program("printf -v x %0700000000d 0\nsleep 300\n", str(TMP / "server"), "--serve") as server:
        for _ in range(240):                                                   # (until it holds them)
            if int(subprocess.run(["ps", "-o", "rss=", "-p", str(server.pid)], capture_output=True, text=True).stdout) > 650000:
                break
            time.sleep(0.5)
        small["spec"]["quality"] = "smooth"                                    # (it does not split itself to fit)
        takes = said(FITS, pages(small, LAMINA_FREE_GB=str(installed))[0])[0]
        tight = pages(small, LAMINA_FREE_GB=str(takes + 4 - 0.4))[0]           # (4 GB of the free memory are left to other programs)
        assert said(held, tight) and said(re.compile(r"this run needs ~([\d.]+) GB"), tight) and not said(MEMORY, tight), (takes, tight)
        assert not any("Ready to run" in c for c in tight), tight


RUNLOG = """Build: PS-DTFE rev9 (built 2026-12-01T10:20:30)
RUNNING: {cmd}
  run mode            : balanced (--run-mode balanced, the default; ...)
  grid deposit        : EXACT tetrahedron-cell intersection moments (...)
  avg sub-samples (nSub) : 1
  velocity gradient   : from EXACT FACE sums
  PS deposit          : CPU
{by}  total wall time     : 1h 12m 3.5s
  peak memory (RSS)   : {peak} GB
  memory model      : 9.00 GB predicted (auto-tune) vs {peak} GB measured (max RSS; max RSS {peak} GB): +1.00 GB, +11%
"""


def t_earlier_peak():
    """An earlier run with the same settings that took more than the plan: its peak is the memory needed; a smaller one, or
    one with other fields or of another computer, changes nothing. The measured peak beside the planned one in 'lamina runs'."""
    need(LAMINA, APP, REPO / "PS-DTFE")
    snap = snapshot(SIM / "snapdir_099" / "combined_099.hdf5", 540, particles=False)
    folder = SIM / "snapdir_004"
    folder.mkdir(exist_ok=True)

    def log(name, peak, fields, by=""):
        (folder / f"{name}.runlog").write_text(RUNLOG.format(peak=peak, by=by, cmd=f"./PS-DTFE {snap} {folder / name} --grid 512 --field "
                                                             f"{fields} --exact --ps-vertex-mass"))
    job = grids(grid=512)
    before = said(FITS, pages(job, LAMINA_RAM_GB="64")[0])
    log("small", 5.0, "density_a velocity_a")
    log("other", 37.5, "density_a")
    assert before and before[0] < 36 and said(FITS, pages(job, LAMINA_RAM_GB="64")[0]) == before, before
    log("large", 37.0, "density_a velocity_a")
    checks = pages(job, LAMINA_RAM_GB="64")[0]
    assert said(FITS, checks) == (37.0, 38.4), checks
    log("larger", 41.0, "density_a velocity_a")
    assert said(MEMORY, pages(job, LAMINA_RAM_GB="64")[0]) == (41.0, 38.4)
    log("elsewhere", 41.5, "density_a velocity_a", "  engine              : CPU, 4 threads, face sums\n"
        "  machine             : another computer, 4 threads, 16 GB\n")
    assert said(FITS, pages(job, LAMINA_RAM_GB="64")[0]) == before
    pr = subprocess.run([str(LAMINA), "runs", "--root", str(ROOT)], capture_output=True, text=True, timeout=60, env=environment())
    assert pr.stdout.count("warning: more memory than planned (9.0 GB)") == 4, pr.stdout + pr.stderr
    # (an older log counts the plan in 1e9 bytes and says so)
    log("older", 40.0, "density_a velocity_a")
    older = folder / "older.runlog"
    older.write_text(older.read_text().replace("9.00 GB predicted", "32.21 GB predicted").replace("+11%", "+11% (GB of 1e9 B)"))
    pr = subprocess.run([str(LAMINA), "runs", "--root", str(ROOT)], capture_output=True, text=True, timeout=60, env=environment())
    assert "warning: more memory than planned (30.0 GB)" in pr.stdout, pr.stdout + pr.stderr


def t_own_file():
    need(LAMINA, APP, REPO / "DTFE")
    snap = snapshot(TMP / "own" / "lattice.hdf5", 16)
    own = lambda grid: {"custom": {"input_file": str(snap), "input_type": 105, "estimator": "dtfe", "grid": grid, "dim": 3, "mpc_unit": 677.4,  # noqa: E731
                                   "fields": ["density_a"], "output_dir": str(TMP / "own"), "output_prefix": "out"}}
    checks, estimate, _ = pages(own(128), tab=2, LAMINA_RAM_GB="8")
    assert said(FITS, checks) and "< 0.1 GB to write" in estimate, (checks, estimate)
    checks, estimate, _ = pages(own(2048), tab=2, LAMINA_RAM_GB="8")
    assert said(MEMORY, checks) and re.search(r"≈ [\d.,]+ GB to write", estimate), (checks, estimate)


def t_stack():
    """One run makes a whole slice stack wherever the memory holds the partitions at work: the particles can be on the disk, and the planes
    be made some rows at a time."""
    need(LAMINA)
    snapshot(SIM / "snapdir_099" / "combined_099.hdf5", 540, particles=False)
    base = grids(output="stack", stack_method="exact", stack_fields=["density", "streams"], favor="accuracy", grid=8192)["spec"]
    env = environment(LAMINA_RAM_GB="64")
    pr = subprocess.run([str(LAMINA), "job", "grids"], input=json.dumps([{**base, "advanced": a} for a in (
        {}, {"mem_budget_gb": 1}, {"mem_budget_gb": 16})]), capture_output=True, text=True, timeout=60, env=env)
    one_run = [r["stack_run_bytes"] == 0 for r in json.loads(pr.stdout)]
    assert one_run == [True, False, True], (one_run, pr.stderr)


def t_icloud():
    need(REPO / "PS-DTFE")
    snap = snapshot(TMP / "random.hdf5", 32)
    cloud = TMP / "Library" / "Mobile Documents" / "com~apple~CloudDocs"
    cloud.mkdir(parents=True)
    texts = set()
    for option in ("--scratch-dir", "--particle-store", "--tessellation-cache"):
        pr = subprocess.run([str(REPO / "PS-DTFE"), str(snap), str(TMP / "cloud"), "--input-format", "105", "--grid", "16", "--mpc-unit",
                             "677.4", option, str(cloud)], capture_output=True, text=True, timeout=120, env=environment())
        text = next((ln.strip() for ln in (pr.stdout + pr.stderr).splitlines() if "iCloud" in ln), "")
        assert pr.returncode != 0 and option in text and "local disk" in text, (option, pr.returncode, pr.stdout[-500:], pr.stderr[-500:])
        texts.add(text.replace(option, "OPTION"))
    assert len(texts) == 1, texts


check("the plan from the header alone against the exact one (PS-DTFE, DTFE)", t_plan)
check("lamina diskplan: the fast-read copies and the tessellation", t_disk_plan)
check("the Grids tab after a change: memory, bytes to write, each optional output's size", t_grids_tab)
check("a new slice's bytes to write, before its file is there and after", t_new_slice)
check("a scratch folder without room for the grids", t_scratch)
check("the program that is running is named only where the run does not fit beside it", t_beside_a_program,
      windows="the running program is faked with a copy of bash")
check("an earlier run's larger peak is the memory needed", t_earlier_peak)
check("an own file's memory and bytes", t_own_file)
check("a slice stack in one run only where the memory holds it", t_stack)
check("a scratch folder in iCloud: one sentence for every option", t_icloud)
raise SystemExit(summary())
