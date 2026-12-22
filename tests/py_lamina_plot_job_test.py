"""lamina job plots (src/analysis/jobs_plot.cc, figure_sets.json) against the launcher's Python (tests/reference/gui/runspec_plot.py
and runspec.py's FIGURE_SETS), which the Qt app replaces: the same Plots job worked out from the same saved settings.
  * the table: src/analysis/figure_sets.json is what runspec's FIGURE_SETS, VOID_HALO_OPTS and constants say now
    (tests/_figure_sets_table.py --write regenerates it), and 'lamina job figure-sets' prints it;
  * random: several hundred random Plots jobs (figure sets, snapshots, estimator, prefix, smoothing, every option of
    every set with defaults, odd values and words that are no numbers) over a temp data root with PS-DTFE and DTFE
    grids, point-evaluated slices, image planes, caustic classes and merger trees on some snapshots: the settings as
    kept, the checks, every step (label, command, environment, its shell line), the exported script, the queue line
    and the image planes found.
Usage:  python3 tests/py_lamina_plot_job_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import random
import re
import subprocess
from pathlib import Path

from _harness import REPO, Skip, check, plain_machine_env, setup, summary

TMP = Path(setup("lamina_plotjob_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)
NOW = "2026-01-02 03:04"

import runspec as rs  # noqa: E402
import runspec_plot as rp  # noqa: E402
import _figure_sets_table as FT  # noqa: E402

import _reference_patches  # noqa: E402

_reference_patches.apply(TMP)

ROOT = TMP / "data root"
SIM = "TNG50-3-Dark"


def same(a, b, path="", tol=1e-9):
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


def touch(p, size=0):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.truncate(size)


def make_root():
    sp = ROOT / "TNG50" / SIM
    touch(sp / "snapdir_004" / "ps_output.a_den")
    touch(sp / "snapdir_004" / "ps_output.pts_den")
    touch(sp / "snapdir_004" / "ps_output.causticClass")
    touch(sp / "snapdir_033" / "output.a_den")
    touch(sp / "snapdir_033" / "output.pts_den")
    touch(sp / "snapdir_050" / "myrun.a_den")
    touch(sp / "snapdir_050" / "myrun.pts_den")
    touch(sp / "snapdir_050" / "output" / "x.a_den")
    touch(sp / "snapdir_099" / "ps_output.den")
    touch(sp / "pointeval_plane_a.json")
    touch(sp / "pointeval_plane_a.bin", 24 * 100)
    touch(sp / "hires_plane_b.json")
    touch(sp / "hires_plane_b.bin", 24 * 100)
    (sp / "Merger Trees").mkdir(parents=True)
    sp2 = ROOT / "TNG100" / "TNG100-3-Dark"
    touch(sp2 / "snapdir_099" / "output.den")
    touch(sp2 / "trees_x" / "a")
    touch(sp2 / "pointeval_plane_c.json")
    touch(sp2 / "pointeval_plane_c.bin", 24 * 50)
    touch(ROOT / "a plane.bin", 24 * 10)


make_root()
SETS = [fs.key for fs in rs.FIGURE_SETS]


def lamina_job(specs):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "plots", "--python", rs.PYTHON, "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=120,
                        env={**plain_machine_env(), "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def step_json(st):
    return {"label": st.label, "argv": st.argv, "env": st.env, "tee": st.tee, "after": st.after, "line": st.line()}


def py_report(d):
    s = rp.PlotSpec.from_dict(json.loads(json.dumps(d)))
    steps = s.steps()
    summ = rs.job_summary("plots", s)
    script = re.sub(r"(# exported by Lamina on )\d{4}-\d\d-\d\d \d\d:\d\d", r"\g<1>" + NOW,
                    rs.export_script(steps, summ))
    return {"dict": s.to_dict(), "problems": [list(p) for p in s.problems()], "steps": [step_json(st) for st in steps],
            "script": script, "summary": summ, "plane_sidecars": [str(p) for p in rs.plane_sidecars(s.sim_path())]}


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


def t_table():
    want = FT.table(rs)
    have = json.loads((REPO / "src" / "analysis" / "figure_sets.json").read_text())
    same(have, json.loads(json.dumps(want)))
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "figure-sets"], capture_output=True, text=True, timeout=60,
                        env={**plain_machine_env(), "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0 and json.loads(pr.stdout) == have, pr.stderr


check("figure_sets.json == runspec's figure sets; lamina job figure-sets prints it", t_table)


def random_value(rng, o):
    pick = lambda xs: xs[rng.randrange(len(xs))]      # noqa: E731
    if rng.random() < 0.35:
        return o.default
    if o.kind == "bool":
        return pick([True, False])
    if o.kind == "int":
        return pick([0, 1, 2, 5, 33, 99, -1, 40, 2_000_000, int(o.default) * 2 if isinstance(o.default, int) else 3])
    if o.kind == "float":
        return pick([0.0, 0.5, 1.0, 2.1625, -1.0, 10.0, 0.1, 3])
    if o.kind == "choice":
        return pick(list(o.choices) + ["nosuch"])
    if o.kind == "multi":
        ch = list(o.choices)
        return ",".join(rng.sample(ch, rng.randrange(0, len(ch) + 1)))
    if o.kind == "plane":
        return pick(["", "", str(ROOT / "a plane.bin"), str(ROOT / "missing.bin")])
    return pick(["", "2 4", "2, 4 8", "a b", "1.5 3", "0", "-1 2", "x", " 3 ", "10 5 3", "1e1 2", "nan",
                 "density sheet", "0 0.5 1", "TNG50-3-Dark, TNG100-3-Dark", "12345 678"])


def random_spec(rng):
    pick = lambda xs: xs[rng.randrange(len(xs))]      # noqa: E731
    d = {}
    if rng.random() < 0.95:
        d["data_root"] = pick([str(ROOT)] * 8 + ["", str(TMP / "missing")])
    if rng.random() < 0.95:
        d["sim"] = pick([SIM] * 6 + ["TNG100-3-Dark", "", "nosuch"])
    if rng.random() < 0.9:
        d["snapshots"] = rng.sample([4, 33, 50, 99, 67], rng.randrange(0, 5))
    if rng.random() < 0.95:
        n = pick([1, 1, 2, 3, 5, 0])
        d["sets"] = rng.sample(SETS, n) + (["nosuch"] if rng.random() < 0.05 else [])
    if rng.random() < 0.6:
        d["method"] = pick(["auto", "ps", "dtfe"])
    if rng.random() < 0.4:
        d["prefix"] = pick(["", "myrun", "ps_output", "my run", "a/b"])
    if rng.random() < 0.4:
        d["smooth"] = pick([0.0, 1.5, -1.0, 2])
    if rng.random() < 0.3:
        d["figures_root"] = pick([str(TMP / "figs"), str(REPO / "python" / "figures")])
    if rng.random() < 0.85:
        opts = {}
        for key in d.get("sets", []):
            if key not in rs.FIGURE_SET:
                continue
            o = {}
            for opt in rs.FIGURE_SET[key].opts:
                if rng.random() < 0.6:
                    o[opt.key] = random_value(rng, opt)
            opts[key] = o
        d["options"] = opts
    return d


def t_defaults():
    specs = [{"data_root": str(ROOT), "sim": SIM, "snapshots": [4, 33, 50, 99], "sets": [k]} for k in SETS]
    specs += [{"data_root": str(ROOT), "sim": SIM, "snapshots": [4, 99], "sets": SETS}, {}]
    compare(specs)


check("every figure set on its defaults, all sets at once, an empty job", t_defaults)


def t_random():
    rng = random.Random(20261215)
    compare([random_spec(rng) for _ in range(400)])


check("400 random Plots jobs: settings, checks, steps, script, queue line", t_random)

raise SystemExit(summary())
