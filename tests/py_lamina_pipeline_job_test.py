"""lamina job pipeline (src/analysis/jobs_pipeline.cc) against the launcher's Python (tests/reference/gui/runspec_pipeline.py),
which the Qt app replaces: the same Pipeline job worked out from the same saved settings.
  * random: a few hundred random Pipeline jobs (plane size, axis, centre, slab, window, sub-samples, render options,
    the adaptive plan, Advanced overrides, missing folders and odd text) under a temp data root: the settings as kept,
    the memory key, whether it may start, the command and its environment in order, the steps (adaptive ones too), the
    exported script;
  * planes: per simulation, an image plane on disk that matches the job or not (centre, slab, window, sub-samples, a
    broken sidecar), the snapshots it would compute (point outputs older or newer than the snapshot and the plane, of
    the wrong size, without their gradient, with an old run log) and the memory check's step;
  * a finished run: what each change of the settings has it compute;
  * words: what the app says of these jobs, as in tests/golden/app/py_lamina_pipeline_job_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_pipeline_job_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, hide_dtfe_runs, plain_machine_env, setup, summary

TMP = Path(setup("lamina_pjob_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)
NOW = "2026-01-02 03:04"

import runspec as rs  # noqa: E402
import _job_reports  # noqa: E402
import _reference_patches  # noqa: E402

_reference_patches.apply_force()       # (Start over: FORCE=1 as well)
_reference_patches.apply_pipeline()    # (the count of the snapshots to compute, adaptive jobs, replaced slices)
_reference_patches.apply_quality()
_reference_patches.apply_names()
from runspec_pipeline import PipelineSpec  # noqa: E402


# the command of a Pipeline job's own settings, in the options that change its grids (run_settings, src/analysis/tool_run.cc)
DEFAULT_COMMAND = ("./PS-DTFE in out --grid 512 --periodic --padding 50 --field density_a velocity_a gradient_a divergence_a "
                   "shear_a vorticity_a --exact --ps-vertex-mass --ps-caustics --face-gradient --ps-no-stream-average "
                   "--sample-points p.bin --pts-vel-grad")
ROOT = TMP / "data root"
SIMS = ("TNG50-3-Dark", "flatsim", "TNG100-3-Dark", "empty-sim")


def make_root():
    """Simulations whose snapshots and point outputs cover every case of the pipeline's staleness test."""
    t0 = time.time() - 10000

    def touch(p, size=0, age=0.0):
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.truncate(size)
        os.utime(p, (t0 + age, t0 + age))

    def plane(sim_path, nu, side, bin_age=10.0, broken=False):
        j = sim_path / f"hires_plane_z{nu}.json"
        j.parent.mkdir(parents=True, exist_ok=True)
        j.write_text("{broken" if broken else json.dumps(side))
        touch(j.with_suffix(".bin"), 24 * 10, bin_age)

    log_new = "lamina run ps\n  run mode   : balanced\nRUNNING: " + DEFAULT_COMMAND + "\n"
    log_old = "lamina run ps\n  device : CPU\n"
    for sim, fam in (("TNG50-3-Dark", "TNG50"), ("TNG100-3-Dark", "TNG100"), ("flatsim", None), ("empty-sim", None)):
        sp = ROOT / fam / sim if fam else ROOT / sim
        sp.mkdir(parents=True, exist_ok=True)
        if sim == "empty-sim":
            continue
        box = 35.0 if sim.startswith("TNG50") else 75.0
        for nu in (64, 128):
            side = {"box": box, "nu": nu, "nv": nu, "axis": "z", "center": box / 2, "planes": 1}
            if sim == "TNG100-3-Dark" and nu == 64:
                side.update(planes=16, thickness=2.0, supersample=2, u0=0.0, u1=box / 2, v0=0.0, v1=box / 4,
                            nv=nu // 2)
            plane(sp, nu, side, broken=(sim == "flatsim" and nu == 128))
        pts = {64: 64 * 64, 128: 128 * 128}
        for k, snap in enumerate((4, 17, 33, 67, 99)):
            d = sp / f"snapdir_{snap:03d}"
            touch(d / f"combined_{snap:03d}.hdf5", 10, 5.0)
            touch(d / "snap_xyz.hdf5", 1, 5.0)
            if sim == "TNG100-3-Dark":
                n = 16 * 64 * 32 * 4
            else:
                n = pts[64]
            # 4: fresh; 17: wrong size; 33: older than the plane; 67: no velGrad; 99: old run log
            touch(d / "ps_output.pts_den", 8 * (n + (1 if snap == 17 else 0)), 5.0 if snap == 33 else 50.0)
            if snap != 67:
                touch(d / "ps_output.pts_velGrad", 8, 50.0)
            (d / "ps_output.runlog").write_text(log_old if snap == 99 else log_new)
            touch(d / "other.pts_den", 8 * n, 50.0)
        (sp / "snapdir_120").mkdir()                          # no combined file: not a snapshot
        touch(sp / "snapdir_050" / "combined_50.hdf5", 1)     # not three digits
    (TMP / "scratch").mkdir()


def lamina_job(specs, env=None):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "pipeline", "--python", rs.PYTHON, "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=120,
                        env=env or {**plain_machine_env(), "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def py_report(d):
    s = PipelineSpec.from_dict(dict(d))
    argv, env = s.command()
    steps = s.steps()
    summ = rs.job_summary("pipeline", s)
    script = re.sub(r"(# exported by Lamina on )\d{4}-\d\d-\d\d \d\d:\d\d", r"\g<1>" + NOW,
                    rs.export_script(steps, summ))
    r = {"dict": s.to_dict(), "memory_key": s.memory_key(), "problems": [list(p) for p in s.problems()],
         "command": {"argv": argv, "env": env}, "steps": [_job_reports.step_json(st) for st in steps], "script": script,
         "summary": summ, "adaptive_sizes": s.adaptive_sizes(), "plane_points": s.plane_points(),
         "advanced_text": rs.advanced_text(s)}
    per = {}
    for sim in s.sims:
        todo, total = s.stale(sim)
        per[sim] = {"plane_json": str(s.plane_json(sim)), "plane_matches": s.plane_matches(sim),
                    "stale": [todo, total], "check_step": _job_reports.step_json(s.check_step(sim, todo, s.nu)),
                    "adaptive_groups": [[nu, snaps] for nu, snaps in s.adaptive_groups(sim).items()],
                    "planned_nu_4_33_99": [s.planned_nu(sim, n) for n in (4, 33, 99)]}
    r["sims"] = per
    return r


def compare(specs):
    _job_reports.compare("pipeline", specs, lamina_job(specs), py_report)


ADV_VALUES = {"gpu": [True, False, "mixed"], "nsub": [1, 3, 7], "face_gradient": [True, False],
              "partition": [1, 2, 9], "max_concurrent": [2, 20], "mem_budget_gb": [24, 5000],
              "parallel_triangulation": [True], "ordered_merge": [False], "precision": ["double", "quad"]}


def random_spec(rng):
    pick = lambda xs: xs[rng.randrange(len(xs))]      # noqa: E731
    d = {}
    if rng.random() < 0.95:
        d["data_root"] = pick([str(ROOT)] * 6 + ["", str(TMP / "missing")])
    if rng.random() < 0.95:
        d["sims"] = rng.sample(list(SIMS) + ["nosuch"], rng.randrange(0, 4))
    if rng.random() < 0.9:
        d["nu"] = pick([64, 64, 128, 8, 16, 1024, 4096, 8192, 65536, 70000])
    if rng.random() < 0.5:
        d["axis"] = pick(["z", "z", "x", "y", "w", "it's"])
    if rng.random() < 0.5:
        d["center"] = pick(["", " ", "17.5", " 17.5 ", "37.5", "abc", "1e1", "nan", "1_0"])
    if rng.random() < 0.5:
        d["planes"] = pick([1, 1, 2, 16, 0, 300])
    if rng.random() < 0.4:
        d["thickness"] = pick([2.0, 0.0, -1.0, 2.5])
    if rng.random() < 0.4:
        d["supersample"] = pick([1, 2, 9, 0])
    if rng.random() < 0.5:
        d["window"] = pick(["", "0 17.5 0 8.75", "0, 37.5, 0, 18.75", "1 2 3", "0 a 1 2", "5 1 0 2", "-1 2 0 1",
                            "0 10 0 3"])
    for k in ("vel_grad", "caustics", "caustic_cusps", "start_over", "force", "plan_only", "render",
              "render_fixed_range", "render_force", "adaptive"):
        if rng.random() < 0.4:
            d[k] = rng.random() < 0.5
    if rng.random() < 0.6:
        d["grid"] = pick([256, 512, 1024, 2048])
    if rng.random() < 0.5:
        d["fields"] = rng.sample([n for n, _ in rs.PS_FIELDS], rng.randrange(0, 6))
    if rng.random() < 0.7:
        d["quality"] = pick(["exact", "fast", ""])
    if rng.random() < 0.5:
        d["favor"] = pick(["speed", "accuracy"])
    if rng.random() < 0.5:
        d["run_mode"] = pick(["gentle", "balanced", "performance"])
    if rng.random() < 0.3:
        d["tess_cache"] = pick(["", str(TMP / "tess")])
    if rng.random() < 0.4:
        d["output_prefix"] = pick(["ps_output", "other", "a b", ""])
    if rng.random() < 0.3:
        d["scratch_dir"] = pick(["", str(TMP / "scratch"), str(TMP / "no scratch")])
    if rng.random() < 0.5:
        d["render_fields"] = pick(["", "density", "density, velDiv", "density bogus", "speed,streams"])
    if rng.random() < 0.3:
        d["render_project"] = pick(["plane", "slab"])
    if rng.random() < 0.3:
        d["render_smooth"] = pick([0.0, 1.5, -1.0])
    if rng.random() < 0.3:
        d["render_smooth_derivatives"] = pick([10.0, 0.0, 4.0, -2.0])
    if rng.random() < 0.3:
        d["figures_root"] = pick([str(rs.REPO_ROOT / "python" / "figures"), str(TMP / "figs"), str(TMP / "figs") + "/",
                                  os.environ["LAMINA_FIGURES_ROOT"]])
    if rng.random() < 0.4:
        sims = d.get("sims", [])
        d["plan"] = {s: {f"{n:03d}": pick([64, 128, 1024]) for n in rng.sample([4, 17, 33, 99], rng.randrange(0, 4))}
                     for s in sims if rng.random() < 0.8}
    if rng.random() < 0.3:
        tmp = PipelineSpec.from_dict({k: v for k, v in d.items() if k != "plan_key"})
        d["plan_key"] = tmp.memory_key() if rng.random() < 0.7 else "stale"
    if rng.random() < 0.4:
        keys = rng.sample(list(ADV_VALUES), rng.randrange(1, 4))
        d["advanced"] = {k: pick(ADV_VALUES[k]) for k in keys}
    return d


def random_jobs():
    rng = random.Random(81920)
    return [random_spec(rng) for _ in range(300)]


def t_random():
    compare(random_jobs())


def t_words():
    _job_reports.say_jobs(words, "pipeline", lamina_job(random_jobs(), plain_env(TMP)))


def t_planes():
    specs = []
    for sim in SIMS:
        for nu in (64, 128):
            base = {"data_root": str(ROOT), "sims": [sim], "nu": nu}
            specs += [base, dict(base, center="17.5"), dict(base, center="37.5"), dict(base, force=True),
                      dict(base, vel_grad=False), dict(base, output_prefix="other"),
                      dict(base, planes=16, thickness=2.0, supersample=2, window="0 37.5 0 18.75"),
                      dict(base, planes=16, thickness=3.0, supersample=2, window="0 37.5 0 18.75"),
                      dict(base, window="0 1 0 x"), dict(base, quality="fast", advanced={"gpu": True})]
    compare(specs)


def t_adaptive():
    rng = random.Random(7)
    specs = []
    for _ in range(40):
        d = {"data_root": str(ROOT), "sims": rng.sample(SIMS[:3], rng.randrange(1, 4)), "nu": 4096, "adaptive": True,
             "render": rng.random() < 0.7, "plan_only": rng.random() < 0.2}
        d["plan"] = {s: {f"{n:03d}": rng.choice([1024, 2048, 4096]) for n in rng.sample([4, 17, 33, 67, 99], 3)}
                     for s in d["sims"]}
        d["plan_key"] = PipelineSpec.from_dict(d).memory_key()
        specs.append(d)
    compare(specs)


def t_finished():
    """A finished run of two snapshots at 64 x 64 pixels: which snapshots each job would compute, whether it may start
    (an adaptive one only with the sizes of a memory check) and what is said."""
    sp = ROOT / "done"
    side = {"box": 35.0, "nu": 64, "nv": 64, "axis": "z", "center": 17.5, "planes": 1}
    now = time.time()
    for name, size in (("hires_plane_z64.json", None), ("hires_plane_z64.bin", 240)):
        sp.mkdir(exist_ok=True)
        (sp / name).write_bytes(json.dumps(side).encode() if size is None else bytes(size))
    for n in (50, 99):
        d = sp / f"snapdir_{n:03d}"
        d.mkdir(exist_ok=True)
        for name, data in ((f"combined_{n:03d}.hdf5", b"x"), ("ps_output.pts_den", bytes(8 * 64 * 64)), ("ps_output.pts_velGrad", b"x"),
                           ("ps_output.runlog", f"  run mode   : balanced\nRUNNING: {DEFAULT_COMMAND}\n".encode())):
            (d / name).write_bytes(data)
        os.utime(d / f"combined_{n:03d}.hdf5", (now - 100, now - 100))
    for name in ("hires_plane_z64.json", "hires_plane_z64.bin"):
        os.utime(sp / name, (now - 50, now - 50))
    base = {"data_root": str(ROOT), "sims": ["done"], "nu": 64, "render": False}
    env = plain_env(TMP)
    key = lamina_job([base], env)[0]["memory_key"]
    both, none = [50, 99], []
    planned = dict(adaptive=True, plan_key=key, nu=128)

    def saved(**more):
        return json.dumps({**json.loads(key), **more}, sort_keys=True)
    cases = [({}, none), ({"grid": 256}, both), ({"quality": "fast"}, both), ({"caustics": False}, both),
             ({"fields": ["density_a"]}, none), ({"fields": ["density_a", "dispersion_a"]}, both),
             ({"start_over": True}, both), ({"force": True}, both), ({"run_mode": "gentle"}, none),
             ({"nu": 128}, both),
             # a slice of another geometry on disk is replaced, whichever setting makes it one
             ({"center": "17.5"}, none), ({"center": "20"}, both), ({"supersample": 2}, both),
             ({"planes": 16}, both), ({"window": "0 10 0 10"}, both),
             # adaptive: a plan is needed for what is computed alone, and counted at its sizes
             ({"adaptive": True}, none), ({"adaptive": True, "nu": 128}, both, "stops"),
             ({"adaptive": True, "force": True}, both, "stops"),
             ({**planned, "plan": {"done": {"050": 64, "099": 64}}}, none),
             ({**planned, "plan": {"done": {"050": 64, "099": 128}}}, [99]),
             ({**planned, "plan": {"done": {"050": 64}}}, [99], "stops"),
             ({**planned, "plan": {"done": {"050": 64, "099": 64}}, "plan_nu": 128}, none),
             # a job saved while jobs had a 'favor' (and named keep_tess only where it was off): its plan holds for the devices
             # jobs still run on
             ({**planned, "plan_key": saved(favor="accuracy"), "plan": {"done": {"050": 64, "099": 128}}}, [99]),
             ({**planned, "keep_tess": True, "plan_key": saved(favor="accuracy"), "plan": {"done": {"050": 64, "099": 128}}}, [99]),
             ({**planned, "keep_tess": False, "plan_key": saved(favor="accuracy", keep_tess=False), "plan": {"done": {"050": 64, "099": 128}}}, [99]),
             ({**planned, "plan_key": saved(favor="speed"), "plan": {"done": {"050": 64, "099": 128}}}, both, "stops"),
             # ... and one saved with a Device: the CPU's plan holds, the GPU's does not
             ({**planned, "advanced": {"gpu": False}, "plan_key": saved(advanced={"gpu": False}), "plan": {"done": {"050": 64, "099": 128}}}, [99]),
             ({**planned, "advanced": {"gpu": True}, "plan_key": saved(advanced={"gpu": True}), "plan": {"done": {"050": 64, "099": 128}}}, both, "stops"),
             ({**planned, "plan": {"done": {"050": 64, "099": 64}}, "plan_nu": 256}, both, "stops"),
             ({**planned, "plan": {"done": {"050": 64, "099": 64}}, "grid": 256}, both, "stops")]
    got = lamina_job([{**base, **c[0]} for c in cases], env)
    said = []
    for (change, todo, *stops), g in zip(cases, got):
        assert g["sims"]["done"]["stale"] == [todo, 2], (change, g["sims"]["done"]["stale"])
        assert _job_reports.blocked(g["problems"]) == bool(stops), (change, g["problems"])
        said += [", ".join(k if k.startswith("plan") else f"{k} {v}" for k, v in change.items()) or "nothing changed",
                 *(f"  {level}: {text}" for level, text in g["problems"])]
    # the slice replaced for some of the snapshots: the others' point values of it are named, not those of another slice
    def made_at(plane, *snaps):
        for n in snaps:
            (sp / f"snapdir_{n:03d}" / "ps_output.runlog").write_text(
                f"  run mode   : balanced\nRUNNING: {DEFAULT_COMMAND}\n".replace("p.bin", str(plane)))
    made_at(sp / "hires_plane_z64.bin", 50, 99)
    for snaps, of in (([99], "99 alone"), ([50, 99], "both")):
        g = lamina_job([{**base, "center": "20", "snapshots": snaps}], env)[0]
        said += [f"center 20, {of}", *(f"  {level}: {text}" for level, text in g["problems"])]
        assert any("050 move" in text for _, text in g["problems"]) == (snaps == [99]), (snaps, g["problems"])
    made_at(sp / "hires_plane_z128.bin", 50)
    g = lamina_job([{**base, "center": "20", "snapshots": [99]}], env)[0]
    assert not any("050" in text for _, text in g["problems"]), g["problems"]
    made_at("p.bin", 50, 99)
    words.say("pipeline: a finished run, and what is changed", said)
    # two simulations of an adaptive job, one of them up to date: the other's plan alone is needed, and both draw
    two = {**base, "sims": ["done", "flatsim"], "adaptive": True, "render": True, "plan_key": key, "plan_nu": 64,
           "plan": {"flatsim": {"004": 64, "017": 64, "033": 64, "067": 64, "099": 64}}}
    g = lamina_job([two], env)[0]
    assert not _job_reports.blocked(g["problems"]), g["problems"]
    ran = [(Path(st["argv"][-1 if len(st["argv"]) == 1 else 1]).name, st["env"].get("SIMS") or st["env"]["LAMINA_SIM"]) for st in g["steps"]]
    assert ran == [("plot_pointeval.py", "done"), ("run_ps_pipeline.sh", "flatsim"), ("plot_pointeval.py", "flatsim")], ran
    assert g["steps"][1]["env"]["NU"] == "64" and g["steps"][1]["env"]["SNAPS"] == "4 17 33 67 99", g["steps"][1]["env"]
    # a simulation without merged snapshots is said to be left out and has no figures to draw, with sizes of their own or one
    said = []
    for change in ({"plan": {"done": {"050": 64, "099": 64}, "empty-sim": {}}}, {"adaptive": False}):
        g = lamina_job([{**two, "sims": ["done", "empty-sim"], **change}], env)[0]
        drawn = [st["env"]["LAMINA_SIM"] for st in g["steps"] if "LAMINA_SIM" in st["env"]]
        assert drawn == ["done"], (change, drawn)
        said.append([*g["problems"]])
    assert said[0] == said[1], said
    words.say("pipeline: a simulation without merged snapshots", [f"{level}: {text}" for level, text in said[0]])
    # the pipeline's own count fails: every snapshot may have to run, and that is said
    if sys.platform != "win32":
        broken = TMP / "lamina that fails"
        broken.write_text("#!/bin/bash\nexit 1\n")
        broken.chmod(0o755)
        said = []
        for name, change in (("one size", {}), ("a plan without one of them", {"adaptive": True, "plan_key": key, "plan": {"done": {"050": 64}}})):
            g = lamina_job([{**base, **change}], plain_env(TMP, LAMINA_BIN=broken))[0]
            assert g["sims"]["done"]["stale"] == [both, 2] and not _job_reports.blocked(g["problems"]), (change, g["sims"]["done"], g["problems"])
            said += [f"{name}: {level}: {text}" for level, text in g["problems"]]
        words.say("pipeline: the snapshots cannot be counted", said)


if __name__ == "__main__":
    make_root()
    words = AppGolden("py_lamina_pipeline_job_test", TMP)
    check("planes on disk: match, staleness per snapshot, the memory check's step", t_planes)
    check("adaptive plans: one pipeline call and render per plane size", t_adaptive)
    words.check("a finished run: what a change of the settings has it compute, and what is said", t_finished, required=True,
                windows=None)
    check("300 random Pipeline jobs: settings, whether they may start, commands, steps, script", t_random)
    words.check("what the app says of the random jobs", t_words)
    raise SystemExit(summary())
