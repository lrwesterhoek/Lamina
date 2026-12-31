"""lamina job grids (src/analysis/jobs/jobs.cc): what a Grids job runs, worked out from its saved settings, against stored answers
(tests/golden/answers/py_lamina_jobs_test.json.xz, _answers.py).
  * random: a few hundred Grids jobs drawn at random (every field of the Grids tab, Advanced overrides in and out of range,
    unknown keys, missing folders, paths with spaces and '~') under a temp data root: the settings as kept, the memory
    key, whether it may start, the command and its environment in order, the steps and their shell lines, the exported
    script, the Advanced settings not taken;
  * stacks: slice-stack jobs over stack folders in every state (none, half written, complete with and without its
    column copy, other fields, other size, unreadable stack.json): the plan, the bytes, whether it may start;
  * words: what the app says of these jobs, as in tests/golden/app/py_lamina_jobs_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_jobs_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import re
import subprocess
from pathlib import Path

import _job_reports
from _answers import COMMANDS, Answers
from _app_golden import AppGolden, plain_env, plain_repo
from _harness import REPO, Skip, check, hide_dtfe_runs, plain_machine_env, setup, summary

TMP = Path(setup("lamina_jobs_", paths=("python", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)        # a job without a data_root key keeps '' on both sides
NOW = "2026-01-02 03:04"

os.environ["LAMINA_FREE_GB"] = "1000"   # (what is free now is no part of these checks)
ENV = plain_env(TMP, LAMINA_REPO=plain_repo(TMP, tbb=True))
answers = Answers("py_lamina_jobs_test", TMP, packed=True)


ROOT = TMP / "data root"
GRID = 64
STACK_FILES = {"density": "density.f32", "streams": "streams.u16", "caustic": "caustic.u8", "velocity": "velocity.f32"}


def make_root():
    """A data root with a family layout (TNG50/TNG50-3-Dark), a flat simulation and stacks in every state."""
    for sim in ("TNG50/TNG50-3-Dark", "flatsim", "TNG100/TNG100-3-Dark"):
        for snap in (4, 33, 99):
            (ROOT / sim / f"snapdir_{snap:03d}").mkdir(parents=True, exist_ok=True)
    (ROOT / "merged" / "snapdir_099").mkdir(parents=True, exist_ok=True)
    (ROOT / "merged" / "snapdir_099" / "combined_099.hdf5").touch()             # (a simulation to choose)
    snap = ROOT / "TNG50/TNG50-3-Dark"

    def stack(snapn, kind, n, fields, written, method="exact", raw=None, cols=False):
        d = snap / f"snapdir_{snapn:03d}" / f"{kind}_z{n}x{n}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "stack.json").write_text(raw if raw is not None else json.dumps(
            {"method": method, "fields": fields, "slices": n, "nu": n, "nv": n}))
        (d / "done.u8").write_bytes(bytes([1] * written + [0] * (n - written)))
        if cols:
            for f in fields:
                (d / (STACK_FILES[f] + ".cols")).write_bytes(b"")
    stack(4, "exact_stack", GRID, ["density", "streams", "caustic"], 20)                       # half written
    stack(33, "exact_stack", GRID, ["density", "streams", "caustic"], GRID, cols=True)         # complete + columns
    stack(99, "exact_stack", GRID, ["density", "streams", "caustic"], GRID)                    # complete
    stack(4, "pointeval_stack", GRID, ["density", "velocity"], 3, method="point")              # other fields
    stack(33, "pointeval_stack", GRID, [], 0, raw="{not json")                                 # unreadable
    stack(99, "pointeval_stack", GRID, ["density", "streams", "caustic"], 5, method="exact")   # other method
    stack(99, "exact_stack", 32, ["density", "streams", "caustic"], 32)                        # another grid
    (TMP / "scratch").mkdir()
    (TMP / "tess").mkdir()
    (TMP / "plane.f64").write_bytes(b"\0" * 24 * 1000)


def lamina_job(specs, env):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "grids", "--python", "/opt/python/bin/python3", "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=120, env=env)
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def compare(key, specs):
    got = lamina_job(specs, ENV)
    _job_reports.hold(answers, key, specs, got)


def t_random():
    compare("random", _job_reports.stored_jobs(answers, "random"))


def t_defaults():
    compare("by hand", [{}, {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99]},
             {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99], "estimator": "dtfe",
              "fields": ["dispersion_a"]},
             {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99], "grid": 2048, "scratch_dir": ""},
             {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [4, 99], "quality": "fast",
              "advanced": {"nsub": 3, "gpu": False, "partition": 4, "precision": "double"}}])


def t_stacks():
    compare("random stacks", _job_reports.stored_jobs(answers, "random stacks"))
    specs = [{"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [4, 33, 99], "grid": GRID,
               "output": "stack", "stack_columns": cols, "stack_method": m, "stack_fields": f}
              for cols in (False, True) for m in ("exact", "point")
              for f in (["density", "streams", "caustic"], ["density", "velocity"], ["density"])]
    compare("stacks by hand", specs)


def t_stack_memory():
    """The slices a stack takes at once in runs of a few each: 'lamina stack' and the app's line agree, and the memory budget limits
    them. In one run otherwise, whatever its fields."""
    sim = ROOT / "MINI" / "snapdir_099"
    sim.mkdir(parents=True)
    subprocess.run([str(LAMINA), "demo-snapshot", "--n", "8", "--out", str(sim / "combined_099.hdf5")], check=True,
                   capture_output=True)
    got = {}
    for budget in (0, 1, 2, 1000):
        env = {**plain_machine_env(), "LAMINA_REPO": str(REPO), "LAMINA_DATA_ROOT": str(ROOT), "LAMINA_STACK_SWEEP": "0"}
        spec = {"data_root": str(ROOT), "sim": "MINI", "snapshots": [99], "output": "stack", "stack_method": "exact",
                "grid": 2048, "stack_fields": ["density", "streams", "velocity"],
                "advanced": {"mem_budget_gb": budget} if budget else {}}
        job = lamina_job([spec], env)[0]
        env.update(job["steps"][0]["env"])
        said = subprocess.run([*job["steps"][0]["argv"], "--estimate"], capture_output=True, text=True, env=env)
        assert said.returncode == 0, said.stderr
        got[budget] = int(re.search(r"Runs: +(\d+) slices per", said.stdout).group(1))
        assert job["stack_slices_per_run"] == got[budget], (budget, job["stack_slices_per_run"], said.stdout)
    assert got[1] < got[2] < got[1000] == got[0], got
    del env["LAMINA_STACK_SWEEP"]
    job = lamina_job([{**spec, "stack_fields": ["density", "velocity", "dispTrace", "velDiv"]}], env)[0]
    said = subprocess.run([*job["steps"][0]["argv"], "--estimate"], capture_output=True, text=True, env=env)
    assert job["stack_run_bytes"] == 0 and re.search(r"Runs: +one PS-DTFE run", said.stdout), (job["stack_run_bytes"], said.stdout, said.stderr)
    text = " ".join(subprocess.run([str(LAMINA), "stack", "--help"], capture_output=True, text=True).stdout.split())
    assert "as many as fit in 45% of the memory" in text and "at most 128)" in text, text


def make_inputs():
    """A simulation whose snapshots 98 and 99 have no initial positions."""
    import h5py
    sp = ROOT / "own"
    for n, own in ((50, True), (98, False), (99, False)):
        (sp / f"snapdir_{n:03d}").mkdir(parents=True, exist_ok=True)
        with h5py.File(sp / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5", "w") as h:
            h["PartType1/Coordinates"] = [[0.0, 0.0, 0.0]]
            if own:
                h["PartType1/InitialCoordinates"] = [[0.0, 0.0, 0.0]]
    return sp


def t_inputs():
    """What a run would stop at, known beforehand: a program that is not built, a snapshot without initial positions."""
    sp = make_inputs()

    def stops(repo=REPO, **change):
        return _job_reports.blocked(lamina_job([input_job(**change)], {**ENV, "LAMINA_REPO": str(repo)})[0]["problems"])
    assert stops() and stops(output="stack")
    assert not stops(estimator="dtfe") and not stops(snapshots=[50])
    (TMP / "no programs").mkdir()
    assert stops(TMP / "no programs", snapshots=[50]) and stops(TMP / "no programs", estimator="dtfe")
    (sp / "combined_ics.hdf5").write_bytes(b"")
    assert not stops()
    (sp / "combined_ics.hdf5").unlink()


def input_job(**change):
    return {"data_root": str(ROOT), "sim": "own", "snapshots": [50, 98, 99], **change}


def t_words():
    env = plain_env(TMP)
    for what, key in (("grids", "random"), ("slice stacks", "random stacks")):
        _job_reports.say_jobs(words, what, lamina_job(_job_reports.stored_jobs(answers, key), env))
    make_inputs()
    (TMP / "nothing built").mkdir()
    for name, repo in (("initial positions missing", None), ("no program built", TMP / "nothing built")):
        said = lamina_job([input_job(), input_job(output="stack"), input_job(estimator="dtfe")], env={**env, "LAMINA_REPO": str(repo or env["LAMINA_REPO"])})
        words.say(name, [f"{level}: {text}" for r in said for level, text in r["problems"]])


if __name__ == "__main__":
    make_root()
    words = AppGolden("py_lamina_jobs_test", TMP)
    answers.check("defaults and a few hand-made jobs", t_defaults, windows=COMMANDS)
    answers.check("300 random Grids jobs: settings, whether it may start, commands, steps, script", t_random, windows=COMMANDS)
    answers.check("slice-stack jobs over stacks in every state: plan, bytes, whether it may start", t_stacks, windows=COMMANDS)
    check("a stack's slices per run: lamina stack --estimate and the app, under a memory budget", t_stack_memory)
    check("a program that is not built and missing initial positions are errors of the job", t_inputs, required=True)
    words.check("what the app says of the random jobs, and of a program or initial positions that are missing", t_words)
    raise SystemExit(summary())
