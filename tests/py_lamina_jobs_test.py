"""lamina job grids (src/analysis/jobs.cc) against the launcher's Python (tests/reference/gui/runspec.py), which the Qt app
replaces: the same Grids job worked out from the same saved settings.
  * random: a few hundred random Grids jobs (every field of the Grids tab, Advanced overrides in and out of range,
    unknown keys, missing folders, paths with spaces and '~') under a temp data root: the settings as kept, the memory
    key, whether it may start, the command and its environment in order, the steps and their shell lines, the exported
    script, the Advanced settings not taken;
  * stacks: slice-stack jobs over stack folders in every state (none, half written, complete with and without its
    column copy, other fields, other size, unreadable stack.json): the plan, the bytes, whether it may start;
  * words: what the app says of these jobs, as in tests/golden/app/py_lamina_jobs_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_jobs_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import random
import re
import subprocess
from pathlib import Path

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, hide_dtfe_runs, plain_machine_env, setup, summary

TMP = Path(setup("lamina_jobs_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)        # a job without a data_root key keeps '' on both sides
NOW = "2026-01-02 03:04"

import runspec as rs  # noqa: E402
import _job_reports  # noqa: E402
import _reference_patches  # noqa: E402

_reference_patches.apply_force()       # (Start over: FORCE=1 as well)
_reference_patches.apply_stack_memory()
_reference_patches.apply_input_problems()
_reference_patches.apply_quality()
_reference_patches.apply_names()
os.environ["LAMINA_FREE_GB"] = "1000"   # (what is free now is no part of these checks)

ROOT = TMP / "data root"
GRID = 64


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
                (d / (rs.STACK_FILES[f] + ".cols")).write_bytes(b"")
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


def lamina_job(specs, repo=REPO, env=None):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "grids", "--python", rs.PYTHON, "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=120,
                        env=env or {**plain_machine_env(), "LAMINA_REPO": str(repo)})
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def py_report(d):
    s = rs.RunSpec.from_dict(d)
    argv, env = s.command()
    steps = s.steps()
    script = re.sub(r"(# exported by Lamina on )\d{4}-\d\d-\d\d \d\d:\d\d", r"\g<1>" + NOW,
                    rs.export_script(steps, rs.job_summary("grids", s)))
    r = {"dict": s.to_dict(), "memory_key": s.memory_key(), "problems": [list(p) for p in s.problems()],
         "command": {"argv": argv, "env": env}, "shell_line": s.shell_line(),
         "steps": [_job_reports.step_json(st) for st in steps],
         "script": script, "summary": rs.job_summary("grids", s), "precision": rs.job_precision(s),
         "mixes": rs.job_mixes(s), "partition": rs.job_partition(s),
         "concurrency": rs.job_concurrency(s), "memory_budget": rs.job_memory_budget(s),
         "advanced_refused": [list(kv) for kv in rs.advanced_refused(s).items()],
         "advanced_rows": list(rs.advanced_rows(s)), "advanced_text": rs.advanced_text(s),
         "advanced_problems": [list(p) for p in rs.advanced_problems(s)]}
    if s.is_stack():
        r["stack_plan"] = [{"snap": row["snap"], "dir": str(row["dir"]), "status": row["status"], "left": row["left"],
                            "columns": row["columns"]} for row in s.stack_plan()]
        r["stack_bytes"] = s.stack_bytes()
        r["stack_slices_per_run"] = s.stack_slices_per_run()
        r["stack_run_bytes"] = s.stack_run_bytes()
        r["stack_problems"] = [list(p) for p in s.stack_problems()]
        r["stack_estimate"] = s.stack_estimate()
    return r


def compare(specs):
    _job_reports.compare("grids", specs, lamina_job(specs), py_report)


# ------------------------------------------------------------------------------------------------ random jobs
FIELDS = [n for n, _ in rs.PS_FIELDS]
ADV_VALUES = {"gpu": [True, False, "mixed", "gpu", 1, None],
              "nsub": [0, 1, 2, 3, 6, 7, 2.0, 2.5, True, "3"],
              "face_gradient": [True, False, 1, "on"],
              "partition": [0, 1, 2, 4, 8, 9, 3.0, -1],
              "max_concurrent": [1, 4, 16, 17, 2.5],
              "mem_budget_gb": [0.5, 1, 24, 41.5, 64.0, 4096, 5000, "24"],
              "parallel_triangulation": [True, False, 1],
              "ordered_merge": [True, False, 0],
              "precision": ["double", "single", "quad", True]}


def random_spec(rng, stack=False):
    d = {}
    pick = lambda xs: xs[rng.randrange(len(xs))]      # noqa: E731
    if rng.random() < 0.95:
        d["data_root"] = pick([str(ROOT)] * 6 + ["", str(TMP / "missing"), str(ROOT) + "/", "~/" + "no such root"])
    if rng.random() < 0.95:
        d["sim"] = pick(["TNG50-3-Dark", "TNG50-3-Dark", "flatsim", "TNG100-3-Dark", "", "TNG300-3-Dark"])
    if rng.random() < 0.95:
        d["snapshots"] = sorted(rng.sample([4, 33, 99, 17], rng.randrange(0, 4)))
        if rng.random() < 0.1:
            d["snapshots"] = d["snapshots"] + d["snapshots"][:1]
    d["estimator"] = pick(["ps", "ps", "dtfe"])
    if rng.random() < 0.9:
        d["quality"] = pick(["exact", "fast", "", "weird"])
    if rng.random() < 0.9:
        d["favor"] = pick(["speed", "accuracy", "", "other"])
    d["grid"] = GRID if stack and rng.random() < 0.7 else pick([7, 8, 64, 256, 512, 1024, 2048, 4096, 5000])
    if rng.random() < 0.9:
        d["fields"] = rng.sample(FIELDS, rng.randrange(0, len(FIELDS) + 1)) + (["bogus_a"] if rng.random() < 0.1 else [])
    if rng.random() < 0.9:
        d["run_mode"] = pick(["gentle", "balanced", "performance", "turbo"])
    for k in ("caustics", "caustic_cusps", "slice_vel_grad", "start_over", "stack_columns"):
        if rng.random() < 0.7:
            d[k] = rng.random() < 0.5
    if rng.random() < 0.5:
        d["slice_plane"] = pick(["", str(TMP / "plane.f64"), str(TMP / "no plane.f64")])
    if rng.random() < 0.5:
        d["scratch_dir"] = pick(["", str(TMP / "scratch"), str(TMP / "no scratch"), "~/no-such-scratch"])
    if rng.random() < 0.6:
        d["output_prefix"] = pick(["ps_output", "output", "my out", "a/b", "", " ", "run2"])
    if rng.random() < 0.4:
        d["tess_cache"] = pick(["", str(TMP / "tess"), str(TMP / "tess cache"), "~/tess"])
    d["output"] = "stack" if stack else pick(["grids"] * 8 + ["stack", "other"])
    if stack or rng.random() < 0.3:
        names = [n for n, _, _ in rs.STACK_FIELDS]
        d["stack_fields"] = pick([["density", "streams", "caustic"]] * 3 + [rng.sample(names, rng.randrange(0, 7)),
                                                                            ["caustic", "density", "streams"],
                                                                            ["density", "nope"]])
        d["stack_method"] = pick(["exact", "exact", "point", "other"])
    if rng.random() < 0.6:
        keys = rng.sample(list(ADV_VALUES), rng.randrange(1, 5))
        d["advanced"] = {k: pick(ADV_VALUES[k]) for k in keys}
        if rng.random() < 0.1:
            d["advanced"]["bogus"] = 1
    elif rng.random() < 0.1:
        d["advanced"] = pick([[], "x", None])
    if rng.random() < 0.1:
        d["unknown_key"] = 3
    return d


def random_jobs(seed, n, stack=False):
    rng = random.Random(seed)
    return [random_spec(rng, stack) for _ in range(n)]


def t_random():
    compare(random_jobs(20261215, 300))


def t_defaults():
    compare([{}, {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99]},
             {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99], "estimator": "dtfe",
              "fields": ["dispersion_a"]},
             {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99], "grid": 2048, "scratch_dir": ""},
             {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [4, 99], "quality": "fast",
              "advanced": {"nsub": 3, "gpu": False, "partition": 4, "precision": "double"}}])


def t_stacks():
    specs = random_jobs(4096, 150, stack=True)
    specs += [{"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [4, 33, 99], "grid": GRID,
               "output": "stack", "stack_columns": cols, "stack_method": m, "stack_fields": f}
              for cols in (False, True) for m in ("exact", "point")
              for f in (["density", "streams", "caustic"], ["density", "velocity"], ["density"])]
    compare(specs)


def t_stack_memory():
    """The slices a stack takes at once: 'lamina stack' and the app's line agree, and the memory budget limits them."""
    sim = ROOT / "MINI" / "snapdir_099"
    sim.mkdir(parents=True)
    subprocess.run([str(LAMINA), "demo-snapshot", "--n", "8", "--out", str(sim / "combined_099.hdf5")], check=True,
                   capture_output=True)
    got = {}
    for budget in (0, 1, 2, 1000):
        env = {**plain_machine_env(), "LAMINA_REPO": str(REPO), "LAMINA_DATA_ROOT": str(ROOT)}
        spec = {"data_root": str(ROOT), "sim": "MINI", "snapshots": [99], "output": "stack", "stack_method": "exact",
                "grid": 2048, "stack_fields": ["density", "streams", "velocity"],
                "advanced": {"mem_budget_gb": budget} if budget else {}}
        job = lamina_job([spec])[0]
        env.update(job["steps"][0]["env"])
        said = subprocess.run([*job["steps"][0]["argv"], "--estimate"], capture_output=True, text=True, env=env)
        assert said.returncode == 0, said.stderr
        got[budget] = int(re.search(r"Runs: +(\d+) slices per", said.stdout).group(1))
        assert job["stack_slices_per_run"] == got[budget], (budget, job["stack_slices_per_run"], said.stdout)
    assert got[1] < got[2] < got[1000] == got[0], got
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
        return _job_reports.blocked(lamina_job([input_job(**change)], repo)[0]["problems"])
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
    _job_reports.say_jobs(words, "grids", lamina_job(random_jobs(20261215, 300), env=env))
    _job_reports.say_jobs(words, "slice stacks", lamina_job(random_jobs(4096, 150, stack=True), env=env))
    make_inputs()
    (TMP / "nothing built").mkdir()
    for name, repo in (("initial positions missing", None), ("no program built", TMP / "nothing built")):
        said = lamina_job([input_job(), input_job(output="stack"), input_job(estimator="dtfe")], env={**env, "LAMINA_REPO": str(repo or env["LAMINA_REPO"])})
        words.say(name, [f"{level}: {text}" for r in said for level, text in r["problems"]])


if __name__ == "__main__":
    make_root()
    words = AppGolden("py_lamina_jobs_test", TMP)
    check("defaults and a few hand-made jobs: lamina job grids == runspec.RunSpec", t_defaults)
    check("300 random Grids jobs: settings, whether it may start, commands, steps, script", t_random)
    check("slice-stack jobs over stacks in every state: plan, bytes, whether it may start", t_stacks)
    check("a stack's slices per run: lamina stack --estimate and the app, under a memory budget", t_stack_memory)
    check("a program that is not built and missing initial positions are errors of the job", t_inputs, required=True)
    words.check("what the app says of the random jobs, and of a program or initial positions that are missing", t_words)
    raise SystemExit(summary())
