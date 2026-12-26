"""The jobs of the app (lamina job ..., the jobs its tabs read back) beside the frozen launcher's (tests/reference/gui).

What reaches a run is held against the reference: settings, commands, environment, files, numbers, whether a job may start.
What is only read (labels, checks, queue lines, tips) is the app's own: say_jobs keeps it in the suite's golden file.

A setting that moves: the app may keep it in another tab, under another name or with another value than the reference.
MOVED, VALUES and APP_ONLY below are the one place that says so; every suite that compares saved settings reads them. The
suites go on handing both sides settings as the launcher saved them, which the app must be able to read for good."""
import json
import math
import re
from pathlib import Path

from _app_golden import kind_of

# (job, key) of the reference: the (job, key) of the app, or None for a setting that the app has no more
MOVED = {(job, "favor"): None for job in ("grids", "pipeline", "custom")}
# (job, key) of the reference: {its value there: the app's value}
VALUES = {}
# (job, key) that the app alone saves
APP_ONLY = {("pipeline", "plan_nu"), ("plots", "smooth_mpc"), ("plots", "smooth_maps_mpc"), ("plots", "n_boot"), ("plots", "min_count"), ("plots", "seed"), ("plots", "redraw"),
            ("grids", "tess_folder"), ("pipeline", "tess_folder"), ("grids", "keep_tess"), ("pipeline", "keep_tess"),
            ("custom", "after_steps"), ("custom", "stream_twins"),
            ("custom", "tess_folder"), ("custom", "keep_tess"), ("pipeline", "slice"), ("pipeline", "snapshots"), ("pipeline", "maps"),
            ("data", "tng_fields")}
# The figure sets' options (plots.options) are held one by one: those without a row in the app ("old" in its table) go with
# the tab's own rows; a list of what is on disk starts with what is there, so a default is not compared.
FIGURES = {s["key"]: s for s in json.loads((Path(__file__).resolve().parents[1] / "src/analysis/figure_sets.json").read_text("utf-8"))["sets"]}
FROM_DISK = ("sims", "snapshot")
APP_ENV = re.compile(r"\b(TESSELLATION_FOLDER|SNAPS)=('[^']*'|\S+) ")          # in a run's command
# the Advanced settings that no row of the tabs offers any more: a saved job, a queued one and the command line keep them
NO_ROW = ("gpu", "face_gradient", "parallel_triangulation", "ordered_merge")
# a key inside a setting is written 'advanced.precision'
NESTED = ("advanced",)
# the names of the jobs in the tabs' saved settings: the job kinds
TABS = {"spec": "grids"}

SAID = ("summary", "script", "advanced_text", "advanced_rows", "stack_estimate")
CHECKS = ("problems", "stack_problems", "advanced_problems")
STEPS = ("steps", "check_step")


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


# ------------------------------------------------------------------------------------------------------------ settings
def as_the_tabs(jobs):
    """Saved jobs {job: settings} as the app's tabs hold them, for the reference's window, and the folders of Settings that go
    with them: one simulation for Grids, Plots and Data, the reference's one list of snapshots for the first two; one scratch
    folder for all (the first job's that has one), no tessellation folder of a grid run's own; what Data gets is merged too;
    no Advanced setting without a row (the samples of a cell: Sampled's); no dry run (the Run menu's, for one job)."""
    jobs = json.loads(json.dumps(jobs))
    runs = [jobs[k] for k in ("spec", "pipeline", "custom") if k in jobs]
    folders = {"scratch": next((d["scratch_dir"] for d in runs if d.get("scratch_dir")), "")}
    for d in runs:
        d.update(scratch_dir=folders["scratch"], tess_cache="")
        if "plan_only" in d:
            d["plan_only"] = False
        if d.get("advanced"):
            sampled = d.get("quality") == "fast" and d.get("estimator", "ps") == "ps"
            d["advanced"] = {k: v for k, v in d["advanced"].items() if k not in NO_ROW and (sampled or k != "nsub")}
    if "spec" in jobs and "plots" in jobs:
        jobs["plots"].update(sim=jobs["spec"].get("sim", ""), snapshots=jobs["spec"].get("snapshots", []))
    for a, b in (("download_snapshots", "merge_snapshots"), ("download_groupcats", "merge_groupcats"),
                 ("download_trees", "merge_trees"), ("download_ics", "convert_ics")):
        if a in jobs.get("data", ()):
            jobs["data"][a] = jobs["data"][b] = jobs["data"][a] or jobs["data"][b]
    return jobs, folders


SHARED = ("data_root", "grid", "fields", "quality", "run_mode", "caustics", "caustic_cusps", "start_over", "output_prefix", "scratch_dir",
          "plan_only", "advanced")


def as_the_grids_tab(jobs, snapshots):
    """The reference's Pipeline job as the app's Grids tab has it: these settings and snapshots on the page, a new hi-res slice."""
    jobs = json.loads(json.dumps(jobs))
    pipe = jobs["pipeline"]
    pipe["slice"] = True
    jobs["spec"] = {"sim": pipe["sims"][0] if pipe["sims"] else "", "snapshots": snapshots, "slice_vel_grad": pipe.get("vel_grad", True),
                    "keep_tess": jobs.get("spec", {}).get("keep_tess", False),
                    **{k: pipe[k] for k in SHARED if k in pipe}}
    return jobs


def _flat(job, settings):
    out = {}
    for k, v in settings.items():
        if k in NESTED and isinstance(v, dict):
            out.update({(job, f"{k}.{kk}"): vv for kk, vv in v.items()})
        else:
            out[(job, k)] = v
    return out


def _same_options(have, want):
    for key, opts in want.items():
        known = {o["key"]: o for o in FIGURES.get(key, {"opts": []})["opts"]}
        for k, v in opts.items():
            o = known.get(k)
            if o is None or (k not in have.get(key, {}) and (o.get("old") or FIGURES[key].get("old"))) or \
                    (o["kind"] in FROM_DISK and str(v) == str(o["default"])):
                continue
            assert k in have.get(key, {}), (key, k, "missing")
            same(have[key][k], int(v) if o["kind"] == "snapshot" else v, f"{key}.{k}")


def settings_differ(app, reference):
    """Where the app's saved settings are not the reference's, both {job: settings}: [(setting, the app's, the reference's)]."""
    app = {TABS.get(j, j): d for j, d in app.items()}
    have = {k: v for j, d in app.items() for k, v in _flat(j, d).items()}
    out, read = [], set()
    for job, d in reference.items():
        job = TABS.get(job, job)
        for at, want in _flat(job, d).items():
            to = MOVED.get(at, at)
            if to is None or to[0] not in app:
                continue
            read.add(to)
            if at in VALUES and isinstance(want, str):
                want = VALUES[at].get(want, want)
            try:
                assert to in have, "missing"
                if at == ("plots", "options") and isinstance(want, dict) and isinstance(have[to], dict):
                    _same_options(have[to], want)
                else:
                    same(have[to], want)
            except AssertionError as e:
                out.append((".".join(to), str(e) if at == ("plots", "options") else have.get(to, "<missing>"), want))
    return out + [(".".join(k), v, "<unknown to the reference: APP_ONLY>") for k, v in have.items() if k not in read and k not in APP_ONLY]


# ------------------------------------------------------------------------------------------------------------- reports
def step_json(st):
    """A step of the reference as lamina job writes one."""
    return {"label": st.label, "argv": st.argv, "env": st.env, "tee": st.tee, "after": st.after, "line": st.line()}


def blocked(problems):
    """Whether a job with these checks cannot start."""
    return any(level in ("error", "later", "hint") for level, _ in problems)


def _commands(script):
    """The exported script without its comments and what it says."""
    lines = [ln for ln in script.splitlines() if not ln.startswith("#") or ln.startswith("#!")]
    return [re.sub(r"echo 'skipped: .* failed'", "echo 'skipped'", re.sub(r'"[^"]*failed"', '"failed"', ln)) for ln in lines]


def _step(st, labels):
    st = dict(st)
    labels.append(st.pop("label"))
    st["after"] = len(labels) - 2 - labels[-2::-1].index(st["after"]) if st["after"] else None      # (the step it waits for)
    return st


def memory_key(key):
    """A memory check's key without what the reference does not have (settings_differ's APP_ONLY)."""
    return json.dumps({k: v for k, v in json.loads(key).items() if ("custom", k) not in APP_ONLY})


def reaches(report):
    """What of a job's report reaches a run: without its settings (settings_differ) and what is only said."""
    out = {}
    for k, v in report.items():
        if k in CHECKS:
            out[k] = blocked(v)
        elif k == "script":
            out[k] = _commands(v)
        elif k == "steps":
            labels = []
            out[k] = [_step(st, labels) for st in v]
        elif k == "check_step":
            out[k] = {kk: vv for kk, vv in v.items() if kk != "label"}
        elif k == "advanced_refused":
            out[k] = [key for key, _ in v]
        elif k == "memory_key":
            out[k] = memory_key(v)
        elif k == "sims" and isinstance(v, dict):
            out[k] = {sim: reaches(r) for sim, r in v.items()}
        elif k not in SAID + ("dict", "sidecar"):
            out[k] = v
    return out


def compare(job, specs, got, wanted):
    """The app's reports of the jobs 'specs' against the reference's (wanted(spec) makes one)."""
    assert len(got) == len(specs)
    for d, g in zip(specs, got):
        want = wanted(d)
        try:
            for k in ("dict", "sidecar"):
                if want.get(k) is not None or g.get(k) is not None:
                    diff = settings_differ({job: g[k]}, {job: want[k]})
                    assert not diff, (k, diff[:4])
            a, b = reaches(g), reaches(want)
            assert not set(b) - set(a), ("not in the report", set(b) - set(a))
            for k in b:
                same(a[k], b[k], k)
        except AssertionError as e:
            raise AssertionError(f"spec {json.dumps(d)}: {e}") from None


def say_jobs(words, job, reports):
    """What the app says of these jobs into the suite's golden file (_app_golden.py): each kind of line once."""
    def lines(k, sep=None):
        out = [x for r in reports for v in [r.get(k)] if v for x in (v if isinstance(v, list) else [v])]
        return [x for v in out for x in v.split(sep)] if sep else out

    def checks():
        for r in reports:
            for level, text in r["problems"]:
                said = r.get("advanced_text")
                yield f"{level}: {text[:-len(said)] + '(the Advanced settings below)' if said and text.endswith(said) else text}"
    labels = [st["label"] for st in lines("steps")]
    words.messages(f"{job}: checks", checks())
    words.messages(f"{job}: steps", labels)
    seen, queue = set(), []
    for text in lines("summary"):                         # each line that has a part no line before it has
        parts = {kind_of(x, words.alike) for x in text.split(" · ")}
        if parts - seen:
            queue.append(text)
            seen |= parts
    words.say(f"{job}: queue lines", queue)
    if "script" in reports[0]:
        known = {f"# {x}" for x in labels + lines("summary")}
        words.messages(f"{job}: what the exported script says",
                       (ln for r in reports for ln in r["script"].splitlines() if ln not in _commands(r["script"]) and ln not in known))
    for k, name, sep in (("advanced_text", "Advanced settings", "; "), ("stack_estimate", "slice stack", None)):
        if any(k in r for r in reports):
            words.messages(f"{job}: {name}", lines(k, sep))
    if any("advanced_refused" in r for r in reports):
        words.messages(f"{job}: Advanced settings not taken", (f"{k}: {why}" for r in reports for k, why in r.get("advanced_refused", [])))
