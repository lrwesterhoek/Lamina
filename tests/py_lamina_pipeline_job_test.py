"""lamina job pipeline (src/analysis/jobs_pipeline.cc) against the launcher's Python (tests/reference/gui/runspec_pipeline.py),
which the Qt app replaces: the same Pipeline job worked out from the same saved settings.
  * random: a few hundred random Pipeline jobs (plane size, axis, centre, slab, window, sub-samples, render options,
    the adaptive plan, Advanced overrides, missing folders and odd text) under a temp data root: the settings as kept,
    the memory key, the checks, the command and its environment in order, the steps (adaptive ones too), the exported
    script, the queue line;
  * planes: per simulation, an image plane on disk that matches the job or not (centre, slab, window, sub-samples, a
    broken sidecar), the snapshots it would compute (point outputs older or newer than the snapshot and the plane, of
    the wrong size, without their gradient, with an old run log) and the memory check's step.
Usage:  python3 tests/py_lamina_pipeline_job_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path

from _harness import REPO, Skip, check, plain_machine_env, setup, summary

TMP = Path(setup("lamina_pjob_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)
NOW = "2026-01-02 03:04"

import runspec as rs  # noqa: E402
import _reference_patches  # noqa: E402

_reference_patches.apply_force()       # (Start over: FORCE=1 as well)
from runspec_pipeline import PipelineSpec  # noqa: E402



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

    log_new = "lamina run ps\n  run mode   : balanced\n"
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


def lamina_job(specs):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "pipeline", "--python", rs.PYTHON, "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=120,
                        env={**plain_machine_env(), "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def step_json(st):
    return {"label": st.label, "argv": st.argv, "env": st.env, "tee": st.tee, "after": st.after, "line": st.line()}


def py_report(d):
    s = PipelineSpec.from_dict(dict(d))
    argv, env = s.command()
    steps = s.steps()
    summ = rs.job_summary("pipeline", s)
    script = re.sub(r"(# exported by Lamina on )\d{4}-\d\d-\d\d \d\d:\d\d", r"\g<1>" + NOW,
                    rs.export_script(steps, summ))
    r = {"dict": s.to_dict(), "memory_key": s.memory_key(), "problems": [list(p) for p in s.problems()],
         "command": {"argv": argv, "env": env}, "steps": [step_json(st) for st in steps], "script": script,
         "summary": summ, "adaptive_sizes": s.adaptive_sizes(), "plane_points": s.plane_points(),
         "advanced_text": rs.advanced_text(s), "runs_on_text": rs.runs_on_text(s)}
    per = {}
    for sim in s.sims:
        todo, total = s.stale(sim)
        per[sim] = {"plane_json": str(s.plane_json(sim)), "plane_matches": s.plane_matches(sim),
                    "stale": [todo, total], "check_step": step_json(s.check_step(sim, todo, s.nu)),
                    "adaptive_groups": [[nu, snaps] for nu, snaps in s.adaptive_groups(sim).items()],
                    "planned_nu_4_33_99": [s.planned_nu(sim, n) for n in (4, 33, 99)]}
    r["sims"] = per
    return r


def compare(specs):
    got = lamina_job(specs)
    assert len(got) == len(specs)
    for d, g in zip(specs, got):
        want = py_report(d)
        try:
            assert list(g) == list(want), ("report keys", list(g), list(want))
            for k in want:
                same(g[k], want[k], k)
        except AssertionError as e:
            raise AssertionError(f"spec {json.dumps(d)}: {e}") from None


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


def t_random():
    rng = random.Random(81920)
    compare([random_spec(rng) for _ in range(300)])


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


if __name__ == "__main__":
    make_root()
    check("planes on disk: match, staleness per snapshot, the memory check's step", t_planes)
    check("adaptive plans: one pipeline call and render per plane size", t_adaptive)
    check("300 random Pipeline jobs: settings, checks, commands, steps, script", t_random)
    raise SystemExit(summary())
