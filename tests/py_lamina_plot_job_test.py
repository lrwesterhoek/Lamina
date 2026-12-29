"""lamina job plots (src/analysis/jobs/jobs_plot.cc, figure_sets.json): what a Plots job runs, worked out from its saved settings,
against stored answers (tests/golden/answers/py_lamina_plot_job_test.json.xz, _answers.py).
  * the table: every name and tip of src/analysis/jobs/figure_sets.json belongs to a choice, and 'lamina job figure-sets' prints it;
  * each set on its defaults, and each option of each set by itself at another value;
  * options: what the host radius, the publication panels, the boxes' smoothing and the void link give;
  * random: several hundred Plots jobs drawn at random (figure sets, snapshots, estimator, prefix, smoothing, every option of
    every set with defaults, odd values and words that are no numbers) over a temp data root with PS-DTFE and DTFE
    grids, point-evaluated slices, image planes, caustic classes and merger trees on some snapshots: the settings as
    kept, whether it may start, every step (command, environment, its shell line), the exported script and the image
    planes found;
  * words: what the app says of these jobs, as in tests/golden/app/py_lamina_plot_job_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_plot_job_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import subprocess
from pathlib import Path

import _job_reports
from _answers import COMMANDS, Answers
from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_plotjob_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)
NOW = "2026-01-02 03:04"

TABLE = json.loads((REPO / "src" / "analysis" / "jobs" / "figure_sets.json").read_text("utf-8"))
ENV = plain_env(TMP)
answers = Answers("py_lamina_plot_job_test", TMP, packed=True)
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
words = AppGolden("py_lamina_plot_job_test", TMP, alike=[s["title"] for s in TABLE["sets"]]
                  + ["ps_output", "myrun", "my run", "a/b", "output"])
SETS = [s["key"] for s in TABLE["sets"]]


def lamina_job(specs, env=ENV, kind="plots"):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", kind, "--python", "/opt/python/bin/python3", "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=120, env=env)
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def compare(key, specs):
    got = lamina_job(specs)
    _job_reports.hold(answers, key, specs, got)


def t_table():
    for o in [o for s in TABLE["sets"] for o in s["opts"]] + TABLE["void_halo_opts"]:
        values = {"false", "true"} if o["kind"] == "bool" else set(o["choices"])
        assert set(o.get("names", {})) <= values and set(o.get("tips", {})) <= values, (o["key"], o.get("names"), o.get("tips"), values)
        assert "zero" not in o or o["kind"] in ("int", "float") and (o["limits"] or [0])[0] == 0, o
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "figure-sets"], capture_output=True, text=True, timeout=60,
                        env=ENV)
    assert pr.returncode == 0 and json.loads(pr.stdout) == TABLE, pr.stderr


check("figure_sets.json: names, tips and limits belong to the options' values; lamina job figure-sets prints it", t_table)


def t_defaults():
    for k in SETS:
        compare(k, [{"data_root": str(ROOT), "sim": SIM, "snapshots": [4, 33, 50, 99], "sets": [k]}])
    compare("all sets, and an empty job", [{"data_root": str(ROOT), "sim": SIM, "snapshots": [4, 99], "sets": SETS}, {}])


answers.check("every figure set on its defaults, all sets at once, an empty job", t_defaults, windows=COMMANDS)


def another(o):
    """A value of an option that is not its default."""
    kind, default = o["kind"], o["default"]
    if kind == "bool":
        return not default
    if kind in ("choice", "multi"):
        return next(c for c in o["choices"] if c != default)
    if kind in ("int", "float"):
        lo, hi = (o["limits"] or (0, 1e9))[:2]
        return next(v for v in (default + 1, default / 2) if lo <= v <= hi)
    return {"snapshot": 50, "simulation": "TNG100-3-Dark", "sims": "TNG100-3-Dark"}.get(
        kind, "2 4" if kind in ("text", "snapshots") else str(ROOT / "a plane.bin"))


def t_each_option():
    for s in TABLE["sets"]:
        for o in s["opts"]:
            compare(f"{s['key']}.{o['key']}", [{"data_root": str(ROOT), "sim": SIM, "snapshots": [4, 33], "sets": [s["key"]],
                                                "options": {s["key"]: {o["key"]: another(o)}}}])


answers.check("each option of each figure set by itself, at a value that is not its default", t_each_option, windows=COMMANDS)


def t_random():
    compare("random", _job_reports.stored_jobs(answers, "random"))


answers.check("400 random Plots jobs: settings, whether they may start, steps, script", t_random, windows=COMMANDS)
words.check("what the app says of the random jobs",
            lambda: _job_reports.say_jobs(words, "plots", lamina_job(_job_reports.stored_jobs(answers, "random"))))


def t_options():
    """What an option of a set does to the command and the checks."""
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
    for key, length in (("fields", "1.5"), ("voidpop", "3")):       # the maps' smoothing, the voids'
        assert after(job([key], smooth_maps_mpc=1.5, smooth_mpc=3)[0], "--smooth-mpc")[:1] == [length], key
    folder, plane = str(ROOT / "TNG300"), str(ROOT / "a plane.bin")          # (an option's name before 2027)
    for given, want in (({"twin": folder}, folder), ({"twin": folder, "dmo": plane}, plane)):
        g = lamina_job([{**base, "sets": ["antihalos"], "options": {"antihalos": {**given, "mirror": folder}}}])[0]
        assert after(g["steps"][0]["argv"], "--dmo")[:1] == [want] and "twin" not in json.dumps(g["dict"]["options"]), g
    here = {"crossbox": {"sims": SIM}}
    fine = job(["voidpop"], smooth=2.0)[1]                  # (what is said of any job on this root)
    assert job(["crossbox", "voidpop"], here, smooth=2.0)[1] == fine and not _job_reports.blocked(fine), fine
    twice = job(["crossbox", "voidpop"], {**here, "voidpop": {"smooth_mpc": 2}}, smooth=2.0)[1]
    assert _job_reports.blocked(twice), twice
    (ROOT / "TNG50" / "TNG50-4-Dark" / "snapdir_099").mkdir(parents=True, exist_ok=True)      # a simulation without trees
    said = [" ".join(t for _, t in job(["voidtrack"], {"voidtrack": {"link": link}}, sim="TNG50-4-Dark")[1]) for link in ("trees", "particles")]
    assert "merger trees" in said[0] and "particles" not in said[0] and "particles" in said[1] and "merger trees" not in said[1], said


check("the satellites' host radius, the panels with and without the sheet, the maps', the voids' and the boxes' own smoothing, the trees asked for, "
      "an option's old name",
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
    table = {s["key"]: s for s in TABLE["sets"]}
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


def t_linked_folder():
    """The programs' own figures folder, which older versions saved written out, reads as today's by any way to it: the programs' folder may
    be reached through a link (macOS: /var, /tmp), as may the saved folder. Another folder stays."""
    link, today = TMP / "linked", TMP / "today's figures"
    link.symlink_to(ENV["LAMINA_REPO"], target_is_directory=True)
    env = {**ENV, "LAMINA_FIGURES_ROOT": str(today)}
    for repo, saved in ((ENV["LAMINA_REPO"], ENV["LAMINA_REPO"]), (ENV["LAMINA_REPO"], link), (link, link), (link, ENV["LAMINA_REPO"])):
        for kind in ("plots", "pipeline"):
            own, other = lamina_job([{"figures_root": f"{saved}/python/figures"}, {"figures_root": f"{saved}/python/plots"}], {**env, "LAMINA_REPO": str(repo)}, kind)
            assert own["dict"]["figures_root"] == str(today), (kind, str(repo), str(saved), own["dict"]["figures_root"])
            assert other["dict"]["figures_root"] == f"{saved}/python/plots", (kind, other["dict"]["figures_root"])


check("the programs' own figures folder is the usual one, also through a link", t_linked_folder, windows="a folder's link needs a right of its own there")

raise SystemExit(summary())
