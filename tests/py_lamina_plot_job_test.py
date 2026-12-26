"""lamina job plots (src/analysis/jobs_plot.cc, figure_sets.json) against the launcher's Python (tests/reference/gui/runspec_plot.py
and runspec.py's FIGURE_SETS), which the Qt app replaces: the same Plots job worked out from the same saved settings.
  * the table: src/analysis/figure_sets.json has the scripts, options, choices, defaults and limits of runspec's
    FIGURE_SETS, VOID_HALO_OPTS and constants (_figure_sets_table.py; its texts are its own), and 'lamina job
    figure-sets' prints it;
  * options: what the host radius, the publication panels, the boxes' smoothing and the void link give;
  * random: several hundred random Plots jobs (figure sets, snapshots, estimator, prefix, smoothing, every option of
    every set with defaults, odd values and words that are no numbers) over a temp data root with PS-DTFE and DTFE
    grids, point-evaluated slices, image planes, caustic classes and merger trees on some snapshots: the settings as
    kept, whether it may start, every step (command, environment, its shell line), the exported script and the image
    planes found;
  * words: what the app says of these jobs, as in tests/golden/app/py_lamina_plot_job_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_plot_job_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import random
import re
import subprocess
from pathlib import Path

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, plain_machine_env, setup, summary

TMP = Path(setup("lamina_plotjob_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)
NOW = "2026-01-02 03:04"

import runspec as rs  # noqa: E402
import runspec_plot as rp  # noqa: E402
import _figure_sets_table as FT  # noqa: E402
import _job_reports  # noqa: E402

import _reference_patches  # noqa: E402

_reference_patches.apply(TMP)

ROOT = TMP / "data root"
SIM = "TNG50-3-Dark"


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
    touch(ROOT / "merged" / "snapdir_099" / "combined_099.hdf5")                # (a simulation to choose)


make_root()
words = AppGolden("py_lamina_plot_job_test", TMP, alike=[s["title"] for s in json.loads(FT.TABLE.read_text("utf-8"))["sets"]]
                  + ["ps_output", "myrun", "my run", "a/b", "output"])
SETS = [fs.key for fs in rs.FIGURE_SETS]


def lamina_job(specs, env=None):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "plots", "--python", rs.PYTHON, "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=120,
                        env=env or {**plain_machine_env(), "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def py_report(d):
    s = rp.PlotSpec.from_dict(json.loads(json.dumps(d)))
    steps = s.steps()
    summ = rs.job_summary("plots", s)
    script = re.sub(r"(# exported by Lamina on )\d{4}-\d\d-\d\d \d\d:\d\d", r"\g<1>" + NOW,
                    rs.export_script(steps, summ))
    return {"dict": s.to_dict(), "problems": [list(p) for p in s.problems()], "steps": [_job_reports.step_json(st) for st in steps],
            "script": script, "summary": summ, "plane_sidecars": [str(p) for p in rs.plane_sidecars(s.sim_path())]}


def compare(specs):
    _job_reports.compare("plots", specs, lamina_job(specs), py_report)


def t_table():
    have = json.loads(FT.TABLE.read_text("utf-8"))
    _job_reports.same(FT.structure(have), json.loads(json.dumps(FT.structure(FT.table(rs)))))
    for o in [o for s in have["sets"] for o in s["opts"]] + have["void_halo_opts"]:
        values = {"false", "true"} if o["kind"] == "bool" else set(o["choices"])
        assert set(o.get("names", {})) <= values and set(o.get("tips", {})) <= values, (o["key"], o.get("names"), o.get("tips"), values)
        assert "zero" not in o or o["kind"] in ("int", "float") and (o["limits"] or [0])[0] == 0, o
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "figure-sets"], capture_output=True, text=True, timeout=60,
                        env={**plain_machine_env(), "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0 and json.loads(pr.stdout) == have, pr.stderr


check("figure_sets.json: the scripts, options, choices, defaults and limits of runspec's figure sets; lamina job "
      "figure-sets prints it", t_table)


def random_value(rng, o):
    pick = lambda xs: xs[rng.randrange(len(xs))]      # noqa: E731
    if rng.random() < 0.35:
        return o.default
    if o.kind == "bool":
        return pick([True, False])
    if o.kind == "snapshot":
        return pick([0, 4, 33, 50, 99, 67])
    if o.kind in ("simulation", "sims"):
        return pick(["", SIM, "TNG100-3-Dark", "nosuch"] + ["TNG50-3-Dark, TNG100-3-Dark"] * (o.kind == "sims"))
    if o.kind in ("run", "box_set", "file"):
        return pick(["", str(ROOT / "TNG50" / SIM), str(ROOT / "a plane.bin"), str(ROOT / "missing.h5"), SIM])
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
        d["sets"] = rng.sample(sorted(SETS), n) + (["nosuch"] if rng.random() < 0.05 else [])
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


def random_jobs():
    rng = random.Random(20261215)
    return [random_spec(rng) for _ in range(400)]


def t_random():
    compare(random_jobs())


check("400 random Plots jobs: settings, whether they may start, steps, script", t_random)
words.check("what the app says of the random jobs",
            lambda: _job_reports.say_jobs(words, "plots", lamina_job(random_jobs(), plain_env(TMP))))


def t_options():
    """What an option of a set does to the command and the checks, whatever the reference says."""
    base = {"data_root": str(ROOT), "sim": SIM, "snapshots": [4], "figures_root": str(TMP / "figs")}

    def job(sets, options=None, **kw):
        g = lamina_job([{**base, "sets": sets, "options": options or {}, **kw}])[0]
        return g["steps"][0]["argv"], g["problems"]

    def after(argv, flag):
        return argv[argv.index(flag) + 1:] if flag in argv else None
    assert after(job(["satellites"], {"satellites": {"radius": "m200c"}})[0], "--radius")[:1] == ["m200c"]
    assert "--radius" not in job(["satellites"])[0]
    for value, image, want in (("density,sheet,streams", False, None), ("density,sheet,streams", True, None),
                               ("density sheet", False, ["density"]), ("density,sheet", True, ["density", "sheet"]),
                               ("sheet", False, None), ("", True, None), ("streams", True, ["streams"])):
        got = after(job(["panels"], {"panels": {"panels": value, "image": image}})[0], "--panels")
        assert (got and got[:len(want)] == want and [w for w in got if w in ("density", "sheet", "streams")] == want) \
            if want else got is None, (value, image, got)
    here = {"crossbox": {"sims": SIM}}
    fine = job(["voidpop"], smooth=2.0)[1]                  # (what is said of any job on this root)
    assert job(["crossbox", "voidpop"], here, smooth=2.0)[1] == fine and not _job_reports.blocked(fine), fine
    twice = job(["crossbox", "voidpop"], {**here, "voidpop": {"smooth_mpc": 2}}, smooth=2.0)[1]
    assert _job_reports.blocked(twice), twice
    (ROOT / "TNG50" / "TNG50-4-Dark" / "snapdir_099").mkdir(parents=True, exist_ok=True)      # a simulation without trees
    said = [" ".join(t for _, t in job(["voidtrack"], {"voidtrack": {"link": link}}, sim="TNG50-4-Dark")[1]) for link in ("trees", "particles")]
    assert "merger trees" in said[0] and "particles" not in said[0] and "particles" in said[1] and "merger trees" not in said[1], said


check("the satellites' host radius, the panels with and without the sheet, the boxes' own smoothing, the trees asked for",
      t_options)


def t_needs():
    """Every set says before it runs what it lacks, once, and nothing where all of it is there."""
    sims = {"bare": ROOT / "Needs-1", "whole": ROOT / "Needs-2"}
    for name, sp in sims.items():
        for n in (17, 33, 99):
            (sp / f"snapdir_{n:03d}").mkdir(parents=True, exist_ok=True)
            if name == "whole":
                for f in ("ps_output.a_den", "ps_output.pts_den", "ps_output.causticClass", "output.a_den", f"combined_{n:03d}.hdf5"):
                    touch(sp / f"snapdir_{n:03d}" / f)
                touch(sp / f"groups_{n:03d}" / f"combined_fof_subhalo_tab_{n:03d}.hdf5")
        touch(sp / "pointeval_plane_a.json")
        touch(sp / "pointeval_plane_a.bin", 24 * 100)
    touch(sims["whole"] / "Merger Trees" / "tree_extended.0.hdf5")
    touch(sims["whole"] / "combined_ics.hdf5")
    options = {"panels": {"plane": str(sims["whole"] / "pointeval_plane_a.bin")}, "voidpairs": {"other_prefix": "ps_output"},
               "phasehalos": {"accretion": True}, "haloassembly": {"web": "caustic"}, "crossbox": {"sims": "Needs-2"}}
    table = {s["key"]: s for s in json.loads(FT.TABLE.read_text("utf-8"))["sets"]}
    for key in SETS:
        jobs = [{"data_root": str(ROOT), "sim": sim, "snapshots": [17, 99], "sets": [key], "options": options} for sim in ("Needs-1", "Needs-2")]
        jobs[0]["options"] = {**options, "crossbox": {"sims": "Needs-1"}}
        bare, whole = ([t for level, t in g["problems"] if level == "warning"] for g in lamina_job(jobs))
        assert not whole, (key, whole)
        assert bool(bare) == bool(table[key].get("needs") or key == "crossbox") and len(set(bare)) == len(bare), (key, bare)


check("every set says what it lacks on disk, and nothing where all of it is there", t_needs)



def t_folder():
    """The figures folder reaches every step of every set; the usual one stays the scripts' own."""
    base = {"data_root": str(ROOT), "sim": SIM, "snapshots": [4, 33], "sets": SETS, "options": {"voidpop": {"size_fixed_r": True}}}
    usual, chosen = lamina_job([base, {**base, "figures_root": str(TMP / "figs") + "/"}])
    assert len(usual["steps"]) == len(chosen["steps"]) > len(SETS)
    for st in usual["steps"]:
        assert "LAMINA_FIGURES_ROOT" not in st["env"], st
    for st in chosen["steps"]:
        assert st["env"].get("LAMINA_FIGURES_ROOT") == str(TMP / "figs"), st
        assert not {"--figures-root", "--out"} & set(st["argv"]), st


check("the figures folder reaches every step of every set", t_folder)

raise SystemExit(summary())
