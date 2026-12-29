"""The jobs of the app (lamina job ..., the jobs its tabs read back): what of a report reaches a run (settings, commands,
environment, files, numbers, whether a job may start) is held against stored answers; what is only read (labels, checks, queue
lines, tips) is kept in the suite's golden file (say_jobs). The jobs that stand beside the answers are settings as an earlier
version saved them, which the app must be able to read for good."""
import json
import re

from _app_golden import kind_of

# the Advanced settings that no row of the tabs offers any more: a saved job, a queued one and the command line keep them
NO_ROW = ("face_gradient", "parallel_triangulation", "ordered_merge")
SAID = ("summary", "script", "advanced_text", "advanced_rows", "stack_estimate")
CHECKS = ("problems", "stack_problems", "advanced_problems")


# ------------------------------------------------------------------------------------------------------------ settings
def as_the_tabs(jobs):
    """Saved jobs {job: settings} as the app's tabs hold them, and the folders of Settings that go with them: one simulation for
    Grids, Plots and Data, one list of snapshots for the first two; one scratch folder for all (the first job's that has one), no
    tessellation folder of a grid run's own; what Data gets is merged too; no Advanced setting without a row (the samples of a
    cell: Sampled's); no dry run (the Run menu's, for one job)."""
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
    """A saved Pipeline job as the Grids tab has it: these settings and snapshots on the page, a new hi-res slice."""
    jobs = json.loads(json.dumps(jobs))
    pipe = jobs["pipeline"]
    pipe["slice"] = True
    jobs["spec"] = {"sim": pipe["sims"][0] if pipe["sims"] else "", "snapshots": snapshots, "slice_vel_grad": pipe.get("vel_grad", True),
                    "keep_tess": jobs.get("spec", {}).get("keep_tess", False),
                    **{k: pipe[k] for k in SHARED if k in pipe}}
    return jobs


# ------------------------------------------------------------------------------------------------------------- reports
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


def reaches(report):
    """What of a job's report reaches a run: without its settings and what is only said."""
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
        elif k == "sims" and isinstance(v, dict):
            out[k] = {sim: reaches(r) for sim, r in v.items()}
        elif k not in SAID + ("dict", "sidecar"):
            out[k] = v
    return out


def stored_jobs(answers, key):
    """The jobs that stand beside the answers 'key'."""
    return [answers.real(x["job"]) for x in answers.want[key]]


def hold(answers, key, specs, reports):
    """Hold what reaches a run of the jobs 'specs', and their settings as lamina keeps them, against the stored answers."""
    got = [{"job": d, **{k: r[k] for k in ("dict", "sidecar") if k in r}, **reaches(r)} for d, r in zip(specs, reports, strict=True)]
    try:
        answers.hold(key, got)
    except AssertionError as e:
        at = re.search(r"^    \[(\d+)\]", str(e), re.M)
        raise AssertionError(f"{e}" + (f"\n    job {at[1]}: {json.dumps(specs[int(at[1])])}" if at else "")) from None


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
