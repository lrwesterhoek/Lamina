"""lamina job grids (src/analysis/jobs.cc) against the launcher's Python (tests/reference/gui/runspec.py), which the Qt app
replaces: the same Grids job worked out from the same saved settings.
  * random: a few hundred random Grids jobs (every field of the Grids tab, Advanced overrides in and out of range,
    unknown keys, missing folders, paths with spaces and '~') under a temp data root: the settings as kept, the memory
    key, the checks, the command and its environment in order, the steps and their shell lines, the exported script,
    the queue line, the Advanced rows and text, the device lines;
  * stacks: slice-stack jobs over stack folders in every state (none, half written, complete with and without its
    column copy, other fields, other size, unreadable stack.json): the plan, the bytes, the checks, the estimate.
Usage:  python3 tests/py_lamina_jobs_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import random
import re
import subprocess
from pathlib import Path

from _harness import REPO, Skip, check, plain_machine_env, setup, summary

TMP = Path(setup("lamina_jobs_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)        # a job without a data_root key keeps '' on both sides
NOW = "2026-01-02 03:04"

import runspec as rs  # noqa: E402
import _reference_patches  # noqa: E402

_reference_patches.apply_force()       # (Start over: FORCE=1 as well)

ROOT = TMP / "data root"
GRID = 64


def make_root():
    """A data root with a family layout (TNG50/TNG50-3-Dark), a flat simulation and stacks in every state."""
    for sim in ("TNG50/TNG50-3-Dark", "flatsim", "TNG100/TNG100-3-Dark"):
        for snap in (4, 33, 99):
            (ROOT / sim / f"snapdir_{snap:03d}").mkdir(parents=True, exist_ok=True)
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


def lamina_job(specs):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "grids", "--python", rs.PYTHON, "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=120,
                        env={**plain_machine_env(), "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def py_report(d):
    s = rs.RunSpec.from_dict(d)
    argv, env = s.command()
    steps = s.steps()
    script = re.sub(r"(# exported by Lamina on )\d{4}-\d\d-\d\d \d\d:\d\d", r"\g<1>" + NOW,
                    rs.export_script(steps, rs.job_summary("grids", s)))
    r = {"dict": s.to_dict(), "memory_key": s.memory_key(), "problems": [list(p) for p in s.problems()],
         "grid_gb": s.grid_gb(), "command": {"argv": argv, "env": env}, "shell_line": s.shell_line(),
         "steps": [{"label": st.label, "argv": st.argv, "env": st.env, "tee": st.tee, "after": st.after,
                    "line": st.line()} for st in steps],
         "script": script, "summary": rs.job_summary("grids", s), "precision": rs.job_precision(s),
         "favor": rs.job_favor(s), "mixes": rs.job_mixes(s), "partition": rs.job_partition(s),
         "concurrency": rs.job_concurrency(s), "memory_budget": rs.job_memory_budget(s),
         "advanced_refused": [list(kv) for kv in rs.advanced_refused(s).items()],
         "advanced_rows": list(rs.advanced_rows(s)), "advanced_text": rs.advanced_text(s),
         "advanced_problems": [list(p) for p in rs.advanced_problems(s)],
         "runs_on_text": rs.runs_on_text(s), "runs_on_tip": rs.runs_on_tip(s)}
    if s.is_stack():
        r["stack_plan"] = [{"snap": row["snap"], "dir": str(row["dir"]), "status": row["status"], "left": row["left"],
                            "columns": row["columns"]} for row in s.stack_plan()]
        r["stack_bytes"] = s.stack_bytes()
        r["stack_slices_per_run"] = s.stack_slices_per_run()
        r["stack_run_bytes"] = s.stack_run_bytes()
        r["stack_problems"] = [list(p) for p in s.stack_problems()]
        r["stack_estimate"] = s.stack_estimate()
    return r


def same(a, b, path="", tol=1e-9):
    """Equal JSON values: numbers within tol (relative), the rest exactly; the path of the first difference."""
    if isinstance(a, bool) or isinstance(b, bool):
        assert a is b or a == b, (path, a, b)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        assert math.isclose(a, b, rel_tol=tol, abs_tol=tol), (path, a, b)
    elif isinstance(a, dict) and isinstance(b, dict):
        assert list(a) == list(b), (path, "keys", list(a), list(b))
        for k in a:
            same(a[k], b[k], f"{path}.{k}", tol)
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), (path, "length", a, b)
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]", tol)
    else:
        assert a == b, (path, a, b)


_UNREADABLE = re.compile(r"(stack\.json cannot be read \().*?(\); move the folder away)")


def unreadable_words(r):
    """An unreadable stack.json's reason is the JSON parser's own words (Python's json and Boost.JSON say it
    differently): left out of both sides."""
    r["problems"] = [[lvl, _UNREADABLE.sub(r"\1...\2", msg)] for lvl, msg in r["problems"]]
    if "stack_problems" in r:
        r["stack_problems"] = [[lvl, _UNREADABLE.sub(r"\1...\2", msg)] for lvl, msg in r["stack_problems"]]
    return r


def compare(specs):
    got = [unreadable_words(r) for r in lamina_job(specs)]
    assert len(got) == len(specs)
    for d, g in zip(specs, got):
        want = unreadable_words(py_report(d))
        try:
            assert list(g) == list(want), ("report keys", list(g), list(want))
            for k in want:
                same(g[k], want[k], k)
        except AssertionError as e:
            raise AssertionError(f"spec {json.dumps(d)}: {e}") from None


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
        d["scratch_dir"] = pick(["", str(TMP / "scratch"), str(TMP / "no scratch"), "~/x"])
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


def t_random():
    rng = random.Random(20261215)
    compare([random_spec(rng) for _ in range(300)])


def t_defaults():
    compare([{}, {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99]},
             {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99], "estimator": "dtfe",
              "fields": ["dispersion_a"]},
             {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [99], "grid": 2048, "scratch_dir": ""},
             {"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [4, 99], "quality": "fast",
              "advanced": {"nsub": 3, "gpu": False, "partition": 4, "precision": "double"}}])


def t_stacks():
    rng = random.Random(4096)
    specs = [random_spec(rng, stack=True) for _ in range(150)]
    specs += [{"data_root": str(ROOT), "sim": "TNG50-3-Dark", "snapshots": [4, 33, 99], "grid": GRID,
               "output": "stack", "stack_columns": cols, "stack_method": m, "stack_fields": f}
              for cols in (False, True) for m in ("exact", "point")
              for f in (["density", "streams", "caustic"], ["density", "velocity"], ["density"])]
    compare(specs)


if __name__ == "__main__":
    make_root()
    check("defaults and a few hand-made jobs: lamina job grids == runspec.RunSpec", t_defaults)
    check("300 random Grids jobs: settings, checks, commands, steps, script, Advanced rows", t_random)
    check("slice-stack jobs over stacks in every state: plan, bytes, checks, estimate", t_stacks)
    raise SystemExit(summary())
