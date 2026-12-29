"""lamina job pipeline (src/analysis/jobs/jobs_pipeline.cc): what a Pipeline job runs, worked out from its saved settings, against
stored answers (tests/golden/answers/py_lamina_pipeline_job_test.json.xz, _answers.py).
  * random: a few hundred Pipeline jobs drawn at random (plane size, axis, centre, slab, window, sub-samples, render options,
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
import subprocess
import sys
import time
from pathlib import Path

import _job_reports
from _answers import COMMANDS, Answers
from _app_golden import AppGolden, plain_env, plain_repo
from _harness import REPO, Skip, hide_dtfe_runs, setup, summary

TMP = Path(setup("lamina_pjob_", paths=("python", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)
NOW = "2026-01-02 03:04"

ENV = plain_env(TMP, LAMINA_REPO=plain_repo(TMP, tbb=True))
answers = Answers("py_lamina_pipeline_job_test", TMP, packed=True)



# the command of a Pipeline job's own settings, in the options that change its grids (run_settings, src/analysis/tools/tool_run.cc)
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


def lamina_job(specs, env=ENV):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "pipeline", "--python", "/opt/python/bin/python3", "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=120, env=env)
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def with_plans(specs):
    """The jobs with the key of their memory check where it says 'its own': one made before the Advanced settings were touched."""
    made = lamina_job([{k: v for k, v in d.items() if k not in ("plan_key", "advanced")} for d in specs])
    return [{**d, "plan_key": r["memory_key"]} if d.get("plan_key") == "its own" else d for d, r in zip(specs, made)]


def compare(key, specs):
    got = lamina_job(with_plans(specs))
    _job_reports.hold(answers, key, specs, got)


def t_random():
    compare("random", _job_reports.stored_jobs(answers, "random"))


def t_words():
    _job_reports.say_jobs(words, "pipeline", lamina_job(with_plans(_job_reports.stored_jobs(answers, "random")), plain_env(TMP)))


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
    compare("planes", specs)


def t_adaptive():
    rng = random.Random(7)
    specs = []
    for _ in range(40):
        d = {"data_root": str(ROOT), "sims": rng.sample(SIMS[:3], rng.randrange(1, 4)), "nu": 4096, "adaptive": True,
             "render": rng.random() < 0.7, "plan_only": rng.random() < 0.2}
        d["plan"] = {s: {f"{n:03d}": rng.choice([1024, 2048, 4096]) for n in rng.sample([4, 17, 33, 67, 99], 3)}
                     for s in d["sims"]}
        d["plan_key"] = "its own"
        specs.append(d)
    compare("adaptive", specs)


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
             # ... with partitions of its own: the runs split themselves to fit
             ({**planned, "advanced": {"partition": 4, "max_concurrent": 2}, "plan_key": saved(advanced={"partition": 4, "max_concurrent": 2}),
               "plan": {"done": {"050": 64, "099": 128}}}, [99]),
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
    answers.check("planes on disk: match, staleness per snapshot, the memory check's step", t_planes, windows=COMMANDS)
    answers.check("adaptive plans: one pipeline call and render per plane size", t_adaptive, windows=COMMANDS)
    words.check("a finished run: what a change of the settings has it compute, and what is said", t_finished, required=True,
                windows=None)
    answers.check("300 random Pipeline jobs: settings, whether they may start, commands, steps, script", t_random, windows=COMMANDS)
    words.check("what the app says of the random jobs", t_words)
    raise SystemExit(summary())
