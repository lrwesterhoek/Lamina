#!/usr/bin/env python3
"""Every option of every job survives being saved and read again, and the queue's filter. A job class lists its options
once (its 'each_option' in jobs.h, jobqueue.h, sim_jobs.h: key, member, when it is written); a member without a row there
would be lost without a word when the job is saved, queued or exported.
  * the members come from the headers themselves, so a new one counts without a line here (NOT_SAVED: those that no job
    file holds, each with its reason);
  * each is set to two values: the saved settings differ, and hold it again when they are read back;
  * a queued job with all of them set keeps them all, and its job saves the same settings again;
  * every option of the Grids and the Custom job is part of a preset or named in NOT_IN_PRESET.
Usage:  python3 tests/py_job_options_test.py      (exit 0 = pass; needs ./lamina)"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from _app_golden import plain_env
from _harness import REPO, check, setup, summary

TMP = Path(setup("lamina_job_options_", paths=("python",), mpl_agg=False))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
SRC = REPO / "src" / "analysis" / "jobs"
# kind -> (header, the classes whose members it saves)
CLASSES = {"grids": ("jobs.h", ["JobSpec", "RunSpec"]), "pipeline": ("jobs.h", ["JobSpec", "PipelineSpec"]),
           "custom": ("jobs.h", ["JobSpec", "CustomSpec"]), "data": ("jobs.h", ["DataSpec"]), "plots": ("jobs.h", ["PlotSpec"]),
           "voids": ("jobqueue.h", ["VoidsJob"]), "columns": ("jobqueue.h", ["ColumnsJob"]),
           "meanfield": ("jobqueue.h", ["MeanFieldJob"]), "copies": ("jobqueue.h", ["CopiesJob"]),
           "tables": ("jobqueue.h", ["TablesJob"]), "dmo": ("sim_jobs.h", ["DmoSettings"]),
           "zoom": ("sim_jobs.h", ["ZoomSettings"]), "quijote": ("sim_jobs.h", ["QuijoteSettings"])}
REPORTED = ("grids", "pipeline", "custom", "data", "plots")          # 'lamina job KIND' says these' settings
NOT_SAVED = {"custom": {"mean_field_grids": "always made", "tng_fields": "a simulation's only"},
             "plots": {"coming": "the jobs queued before it, now"},
             "dmo": {"box_mpc": "from the run's folder", "universe": "from the run's folder"},
             "quijote": {"snaps": "what Globus is to download: the job sets up every snapshot that is there"}}
NOT_IN_PRESET = {"data_root", "sim", "snapshots", "output_prefix", "output_dir", "output_name",                  # which run, its name
                 "input_file", "input_type", "dim", "mpc_unit", "periodic", "box", "lagrangian", "lagrangian_file",  # its file
                 "vertex_mass", "alpha_shape", "scalar_dataset", "sample_points", "demo_n", "demo_file",
                 "scratch_dir", "tess_cache", "tess_folder",                                                      # this machine's folders
                 "mean_field_grids", "start_over", "after_steps", "plan_only", "advanced"}                        # how it is run
# two values of an option that takes no text or number; else ("<name> a", "<name> b"), (3, 4), (0.5, 0.75), true and false
VALUES = {"quality": ("fast", "smooth"), "estimator": ("dtfe", "ps"), "stack_method": ("point", "exact"),
          "stack_fields": (["density"], ["density", "streams"]), "sets": (["fields"], ["voidpop"]),
          "advanced": ({"mem_budget_gb": 2}, {"mem_budget_gb": 3}), "maps": ({"smooth_px": 1.0}, {"smooth_px": 2.0}),
          "plan": ({"A": {"004": 512}}, {"A": {"004": 1024}}), "options": ({"fields": {"a": 1}}, {"fields": {"a": 2}}),
          "extra": ("potential", "momentum"), "tng": ("gas_density", "tng_potential"), "tables": ("tree", "tree skeleton")}
OF_KIND = {("grids", "output"): ("stack", "grids"), ("pipeline", "output_prefix"): ("one", "two"), ("grids", "output_prefix"): ("one", "two"),
           ("dmo", "code"): ("tree", "gadget4"), ("dmo", "no_dark_energy"): (True, False)}
WITH = {("dmo", "no_dark_energy"): {"boxes": 2}}      # saved only as true of a set of boxes


def members(header, name):
    """{member: type} of a class: its data members, in order."""
    text = re.sub(r"//[^\n]*", "", (SRC / header).read_text(encoding="utf-8"))
    body = re.search(rf"^(?:class|struct) {name}\b[^;{{]*\{{\n(.*?)^\}};", text, re.S | re.M).group(1)
    out = {}
    for ty, rest in re.findall(r"^    (?:mutable )?(std::string|bool|int|int64_t|double|json::value|std::vector<[\w:]+>) ([^;]*);", body, re.M):
        if re.match(r"\w+\(", rest):
            continue                                                 # a function
        rest = re.sub(r'"[^"]*"|\{[^}]*\}|\([^)]*\)', "", rest)     # the defaults' own commas
        out.update({re.match(r"\w+", part.strip()).group(0): ty for part in rest.split(",")})
    return out


def options(kind):
    """{key: type} of what a job of this kind has to save."""
    header, classes = CLASSES[kind]
    out = {}
    for c in classes:
        out.update(members(header, c))
    return {k.rstrip("_"): ty for k, ty in out.items() if k not in NOT_SAVED.get(kind, {})}


def values(kind, key, ty):
    if (kind, key) in OF_KIND or key in VALUES:
        return OF_KIND.get((kind, key)) or VALUES[key]
    plain = {"std::string": (f"/{key} a", f"/{key} b"), "bool": (True, False), "int": (3, 4), "int64_t": (3, 4), "double": (0.5, 0.75),
             "std::vector<std::string>": (["one"], ["one", "two"])}
    return plain.get(ty) or ([3], [3, 4])


def saved(kind, specs):
    """The settings that the job built from each spec saves."""
    if kind in REPORTED:
        cmd, given = [str(LAMINA), "job", kind], specs
    else:
        cmd, given = [str(LAMINA), "job", "queue"], [{"kind": kind, "spec": s} for s in specs]
    pr = subprocess.run(cmd, input=json.dumps(given), capture_output=True, text=True, env=plain_env(TMP))
    assert pr.returncode == 0, pr.stderr[-600:]
    got = json.loads(pr.stdout)
    return [r["dict"] for r in got] if kind in REPORTED else [r["saved"] for r in got["entries"]]


def queued(kind, spec):
    pr = subprocess.run([str(LAMINA), "job", "queue"], input=json.dumps([{"kind": kind, "spec": spec}]), capture_output=True, text=True,
                        env=plain_env(TMP))
    assert pr.returncode == 0, pr.stderr[-600:]
    return json.loads(pr.stdout)["entries"][0]


def t_saved(kind):
    opts = options(kind)
    assert opts, "no members found in the header"
    specs = [{**WITH.get((kind, k), {}), k: v} for k, ty in opts.items() for v in values(kind, k, ty)]
    first = saved(kind, specs)
    again = saved(kind, first)
    lost = []
    for i, k in enumerate(opts):
        a, b = first[2 * i], first[2 * i + 1]
        want = values(kind, k, opts[k])
        kept = [d[k] == v for d, v in zip((a, b), want) if k in d]          # one of two may be the default, which is left out
        if a == b or not kept or not all(kept) or again[2 * i] != a or again[2 * i + 1] != b:
            lost.append((k, want, a.get(k), b.get(k)))
    assert not lost, f"not saved and read again (a row in the class's each_option?): {lost}"


def t_queue(kind):
    opts = options(kind)
    for pick in (0, 1):
        spec = saved(kind, [{k: values(kind, k, ty)[pick] for k, ty in opts.items()}])[0]
        got = queued(kind, spec)
        assert got["ok"], got
        lost = {k: v for k, v in spec.items() if got["dict"]["spec"].get(k) != v}
        assert not lost, f"the queue drops {lost}"
        assert got.get("saved", spec) == spec, "the queued job saves other settings"


def t_presets():
    names = {}
    for kind in ("grids", "custom"):
        opts = options(kind)
        req = [{"spec": saved(kind, [{k: values(kind, k, ty)[i] for k, ty in opts.items()}])[0], "settings": {}, "planes": []} for i in (0, 1)]
        pr = subprocess.run([str(LAMINA), "job", "presets"], input=json.dumps(req), capture_output=True, text=True, env=plain_env(TMP))
        assert pr.returncode == 0, pr.stderr[-600:]
        taken = {k for r in json.loads(pr.stdout) for k in r["capture"]}
        for k in opts:
            names.setdefault(k, set()).add(k in taken)
    out = sorted(k for k, taken in names.items() if True not in taken)
    assert set(out) == NOT_IN_PRESET, f"no preset keeps {sorted(set(out) - NOT_IN_PRESET)}; kept after all: {sorted(NOT_IN_PRESET - set(out))}"


def main():
    print("the options of a job: saved, read again, queued")
    for kind in CLASSES:
        check(f"{kind}: every member is saved and read again", lambda: t_saved(kind), required=True)
        check(f"{kind}: the queue keeps them all", lambda: t_queue(kind), required=True)
    check("a preset holds every option of a run but the named ones", t_presets, required=True)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
