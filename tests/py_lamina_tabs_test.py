"""The app's run tabs (src/analysis/launcher_text.cc; src/app/job_tabs*.cc). Against the launcher's Python
(tests/reference/gui/presets.py, app_tabs.py, app_specs.py, app.py's refresh):
  * the presets applied to random jobs;
  * the tabs: fresh windows and random jobs loaded into both: the jobs read back from the widgets, the commands, whether
    the job may start, Check memory's records and plan, a run's settings loaded, the figures listed.
Every tab, tooltip, menu and message as the owner reads it: tests/golden/app/py_lamina_tabs_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_tabs_test.py      (exit 0 = pass; needs ./lamina, the tab part needs ./lamina-app)"""
import array
import difflib
import json
import os
import random
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

from _app_golden import AppGolden, outline, plain_env, plain_home, plain_repo
from _harness import REPO, Skip, check, hide_dtfe_runs, setup, summary
from _slow_disk import SlowDisk

TMP = Path(setup("lamina_tabs_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
plain_home(TMP)                          # (nor what its owner's home folder holds)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)

import presets as P  # noqa: E402
import runspec as rs  # noqa: E402
import _job_reports  # noqa: E402
import _reference_patches  # noqa: E402

_reference_patches.apply(TMP)
words = AppGolden("py_lamina_tabs_test", TMP, mask=[(r"(DTFE\S*) \S+ \(built [^)]*\)", r"\1 <build>")])
TABS = ("Data", "Grids", "Grids, own file", "Plots")
THEIRS = {0: 0, 1: 1, 2: 2, 3: 4}               # an app's tab: the launcher's; its Pipeline tab is the app's Grids tab with a new slice
PIPELINE = 3


def t_presets():
    rng = random.Random(9)
    planes_dir = TMP / "planes"
    planes_dir.mkdir(exist_ok=True)
    planes = []
    for i, size in enumerate([24, 240, 48, 240]):
        p = planes_dir / f"pointeval_plane_{i}.bin"
        p.write_bytes(b"\0" * size)
        planes.append(str(p))
    cases = []
    for i in range(300):
        spec = rs.RunSpec(grid=rng.choice([128, 512, 1024]), quality=rng.choice(["exact", "fast"]),
                          fields=rng.sample([f for f, _ in rs.PS_FIELDS], rng.randint(0, 4)),
                          caustics=rng.random() < 0.5, slice_plane=rng.choice(["", planes[1]]))
        d = spec.to_dict() if rng.random() < 0.7 else rs.CustomSpec(grid=rng.choice([64, 128])).to_dict()
        name = rng.choice(list(P.BUILTIN_PRESETS) + ["mine"])
        settings = (P.BUILTIN_PRESETS[name][1] if name != "mine" else
                    {"grid": rng.choice([128, 128.0, 256]), "quality": "fast", "output_prefix": "other", "bogus": 1,
                     "caustics": rng.choice([0, 1, False]), "fields": ["density_a"], "estimator": "dtfe"})
        cases.append({"spec": d, "settings": dict(settings), "planes": rng.choice([[], planes, planes[:1]])})
    pr = subprocess.run([str(LAMINA), "job", "presets"], input=json.dumps(cases), capture_output=True, text=True,
                        timeout=300, env={**os.environ, "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0, pr.stderr[-500:]
    got = json.loads(pr.stdout)
    bad, mine = [], len(P.BUILTIN_PRESETS)                # (the names of the app's own are its texts; it has one more)
    for c, g in zip(cases, got):
        is_run = "estimator" in c["spec"] and "sim" in c["spec"]
        spec = (rs.RunSpec if is_run else rs.CustomSpec).from_dict(json.loads(json.dumps(c["spec"])))
        before = spec.to_dict()
        changed = P.apply_preset(spec, c["settings"], c["planes"])
        want = {"changed": changed, "capture": P.capture((rs.RunSpec if is_run else rs.CustomSpec).from_dict(
                    json.loads(json.dumps(c["spec"])))), "names": P.preset_names(c["settings"])[mine:]}
        g["names"] = g["names"][mine + 1:]
        g["capture"] = {k: v for k, v in g["capture"].items() if k in want["capture"]}      # (the app keeps more: t_own_presets)
        after = spec.to_dict()
        gspec = g["spec"]
        diff = {k: (gspec.get(k), after.get(k)) for k in set(after) | set(gspec) if gspec.get(k) != after.get(k)
                and before.get(k) == c["spec"].get(k)}
        if {k: g[k] for k in want} != want or diff:
            bad.append((c["settings"], {k: (g[k], want[k]) for k in want if g[k] != want[k]}, diff))
    assert not bad, f"{len(bad)} differ: {bad[:2]!r}"


# ---------------------------------------------------------------------------------------------------- the tabs
def in_mpc(plots):
    """The Plots tab's smoothing in cells (of 512 along the box) as the app reads it: one in Mpc for every set."""
    if plots["smooth"] > 0:
        own = {k: {**plots["options"].get(k, {}), "smooth_mpc": round(plots["smooth"] * 35 / 0.6774 / 512, 4)}
               for k in plots["sets"] if any(o.key == "smooth_mpc" for o in rs.FIGURE_SET[k].opts)}
        plots = {**plots, "smooth": 0.0, "options": {**plots["options"], **own}}
    return plots


def python_tabs(qa, A, jobs, which, check=None, load_run=None):
    w = A.MainWindow(rs.RunSpec.from_dict(jobs["spec"]), remember=False,
                     pipeline=rs.PipelineSpec.from_dict(jobs["pipeline"]), plots=rs.PlotSpec.from_dict(in_mpc(jobs["plots"])),
                     data=rs.DataSpec.from_dict(jobs["data"]), custom=rs.CustomSpec.from_dict(jobs["custom"]))
    w.show()
    qa.processEvents()
    if load_run is not None:            # the Runs tab's Load settings on one run
        import results as R
        for rec in R.scan_runs(load_run["root"], load_run.get("dirs", [])):
            if str(rec.path) == load_run["path"]:
                w._load_run_settings(rec)
        qa.processEvents()
    checked = {}
    if check is not None:               # Check memory on that tab, every pass waited for
        import time
        w.tabs.setCurrentIndex(check)
        qa.processEvents()
        w.check_memory()
        t0 = time.time()
        while w._mcheck is not None and time.time() - t0 < 120:
            qa.processEvents()
            time.sleep(0.005)
        # (without the launcher's 'gpu_built': no program has a GPU build)
        checked = {"results": {key: {json.dumps(list(k)): {n: v for n, v in r.items() if n != "gpu_built"} for k, r in recs.items()}
                               for key, recs in w.mem_results.items()},
                   "plan": w.pipe.plan, "plan_key": w.pipe.plan_key, "running": w._mcheck is not None}
    out = []
    for i in which:
        w.tabs.setCurrentIndex(i)
        qa.processEvents()
        out.append({"tab": i, "commands": commands(w.cmd_view.toPlainText()), "run": w.run_btn.isEnabled(), "queue": w.queue_btn.isEnabled(),
                    "memory": w.mem_btn.isEnabled(), "stop": w.stop_btn.isEnabled(), "export": w.export_btn.isEnabled()})
    w._read_widgets()
    jobs_out = {"spec": w.spec.to_dict(), "pipeline": w.pipe.to_dict(), "plots": w.plots.to_dict(),
                "data": w.data.to_dict(), "custom": w.custom.to_dict()}
    w.close()
    w.deleteLater()
    qa.processEvents()
    return json.loads(json.dumps({"tabs": out, "jobs": jobs_out, "check": checked}))


def in_the_app(jobs, tab, snapshots=(4, 33, 99)):
    """The launcher's tab as the app has it: its jobs and the number of its tab."""
    if tab == PIPELINE:
        return _job_reports.as_the_grids_tab(jobs, list(snapshots)), 1
    return jobs, next(mine for mine, theirs in THEIRS.items() if theirs == tab)


def commands(text):
    """The lines of the command view that run something, without what only the app sets."""
    every = re.compile(r" --snaps 4 33 99$")                 # (all there are: tab_root)
    return [every.sub("", _job_reports.APP_ENV.sub("", ln)) for ln in text.splitlines()
            if ln.strip() and not ln.startswith(("#", "(choose "))]


def app_tabs(jobs, which, tmp, check=None, env=None, load_run=None, click=None, typed=None, root=None,
             app_args=(), **more):
    req = tmp / "tabs.json"
    req.write_text(json.dumps({"jobs": jobs, "tabs": which, **more,
                               **({} if click is None else {"click": click}),
                               **({} if typed is None else {"type": typed}),
                               **({} if check is None else {"check": check}),
                               **({} if load_run is None else {"load_run": load_run})}))
    pr = subprocess.run([str(APP), *(["--root", str(root)] if root else []), *app_args, "--dump-tabs", str(req)],
                        capture_output=True, text=True, timeout=300,
                        env=env or {**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "PYTHON": rs.PYTHON})
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def differ(got, want, name, jobs=("spec", "plots", "data", "custom")):
    """Where the app's jobs, commands and buttons are not the launcher's (whose Plots tab has the ticks of Grids: t_one_simulation)."""
    got, want = ({**side, "jobs": {j: {k: v for k, v in side["jobs"][j].items() if (j, k) != ("plots", "snapshots")} for j in jobs}}
                 for side in (got, want))
    bad = [(f"{name}: jobs read back", *d) for d in _job_reports.settings_differ(got["jobs"], want["jobs"])[:6]]
    for wt, gt in zip(want["tabs"], got["tabs"]):
        p = gt["panel"]
        mine = {"commands": commands(p["commands"]), "export": p["export"],
                **{k: p[k]["enabled"] for k in ("run", "queue", "memory", "stop")}}
        bad += [(f"{name}: tab {wt['tab']} {k}", mine[k], wt[k]) for k in mine if mine[k] != wt[k]]
    return bad


def say_tab(key, tab, beside=None):
    """One tab as the app shows it: the bar, the panel over the page, the page, the run panel."""
    p = tab["panel"]
    buttons = [f"button {p[k]['text']}" + ("" if p[k]["enabled"] else "  (grey)") + ("  (hidden)" if p[k]["hidden"] else "")
               for k in ("run", "queue", "memory", "stop")]
    lines = [*outline(tab["bar"]), "over the page", *("  " + x for x in outline(tab["data_panel"])), "the page",
             *("  " + x for x in outline(tab["page"])), "run panel", *("  check: " + text for text, _ in p["checks"]),
             "  estimate: " + p["estimate"], "  commands: " + p["command_title"], *("  " + b for b in buttons)]
    words.say(key, lines, beside)


def tab_root(tmp):
    """A data root with one simulation of three snapshots (headers with their redshift), grids for one, an image
    plane, a Data job's chunks, and a snapshot file of one's own."""
    import h5py
    import numpy as np
    root = tmp / "tab root"
    sim = root / "TNG50" / "TNG50-3-Dark"
    for n, z in ((4, 10.0), (33, 2.0), (99, 0.0)):
        d = sim / f"snapdir_{n:03d}"
        d.mkdir(parents=True, exist_ok=True)
        with h5py.File(d / f"combined_{n:03d}.hdf5", "w") as h:
            h.create_group("Header").attrs["Redshift"] = z
    for ext in ("a_den", "a_vel"):
        (sim / "snapdir_033" / f"ps_output.{ext}").write_bytes(b"")
    (sim / "snapdir_099" / "ps_output.pts_den").write_bytes(b"")
    (sim / "pointeval_plane_z8192.bin").write_bytes(b"\0" * 24 * 1000)
    (sim / "pointeval_plane_z8192.json").write_text(json.dumps({"nu": 8192, "planes": 1, "thickness": 2.0}))
    (sim / "snapdir_050").mkdir(exist_ok=True)
    (sim / "snapdir_050" / "snap_050.0.hdf5").write_bytes(b"")
    own = tmp / "own"
    own.mkdir(exist_ok=True)
    with h5py.File(own / "snap.hdf5", "w") as h:
        h.create_group("Header").attrs["BoxSize"] = 25.0
        h.create_dataset("PartType1/Coordinates", data=np.zeros((8, 2), "f4"))
    (own / "points.bin").write_bytes(b"\0" * 24 * 10)
    return root, own


def tab_cases(root, own):
    sim = "TNG50-3-Dark"
    plane = str(root / "TNG50" / sim / "pointeval_plane_z8192.bin")
    fresh = {k: c().to_dict() for k, c in (("spec", rs.RunSpec), ("pipeline", rs.PipelineSpec), ("plots", rs.PlotSpec),
                                         ("data", rs.DataSpec), ("custom", rs.CustomSpec))}
    for d in fresh.values():
        d["data_root"] = "" if "data_root" in d else None
    fresh = {k: {kk: vv for kk, vv in d.items() if vv is not None} for k, d in fresh.items()}
    cases = [("fresh", fresh)]
    base = json.loads(json.dumps(fresh))
    for d in base.values():
        if "data_root" in d:
            d["data_root"] = str(root)
    base["spec"].update(sim=sim, snapshots=[4, 33], slice_plane=plane, fields=["density_a", "vorticity_a"])
    base["plots"].update(sim=sim, snapshots=[33], sets=["fields", "voidpop"])
    base["pipeline"].update(sims=[sim], planes=4, supersample=2)
    base["data"].update(sim=sim, snapshots=[50, 99], download_groupcats=True, merge_trees=True)
    base["custom"].update(input_file=str(own / "snap.hdf5"), sample_points=str(own / "points.bin"), grid=256)
    cases.append(("a data folder with a simulation", base))
    other = json.loads(json.dumps(base))
    other["spec"].update(estimator="dtfe", quality="fast", grid=1024, scratch_dir="/tmp/s", output_prefix="mine",
                         start_over=True, run_mode="gentle", fields=["density_a", "dispersion_a"])
    other["custom"].update(estimator="dtfe", dim=2, periodic=False, box=[0, 25, 0, 25], window=[1, 2, 3, 4],
                           lagrangian="separate", extra_args="--foo 1", precision="double")
    other["pipeline"].update(plan_only=True, render=False, quality="fast", adaptive=True, window="1 2 3 4")
    other["plots"].update(method="ps", prefix="abc", smooth=1.5, sets=["pointeval", "voidpop"])
    cases.append(("standard DTFE, Sampled, 2D custom, plan only", other))
    stack = json.loads(json.dumps(base))
    stack["spec"].update(output="stack", stack_method="point", stack_fields=["density", "velocity"], stack_columns=True)
    stack["custom"].update(caustics=False, input_type=111, input_file=str(own / "x.txt"))
    cases.append(("a slice stack, a text snapshot", stack))
    # More's own rows (values that the rows do not offer kept)
    adv = json.loads(json.dumps(base))
    adv["spec"]["advanced"] = {"gpu": False, "partition": 4, "mem_budget_gb": 8, "nsub": 3, "bogus": 1}
    adv["custom"]["advanced"] = {"precision": "double", "ordered_merge": False, "max_concurrent": 2, "gpu": True}
    adv["pipeline"]["advanced"] = {"face_gradient": False, "parallel_triangulation": True, "partition": 99}
    cases.append(("Advanced overrides", adv))
    fast = json.loads(json.dumps(other))
    fast["spec"]["advanced"] = {"nsub": 2, "face_gradient": True}
    cases.append(("Advanced overrides, standard DTFE / Sampled", fast))
    return cases


def find_list(o, text):
    """The items of the first list in a dump with an item of that text."""
    if isinstance(o, dict) and o.get("kind") == "list" and any(i["text"] == text for i in o["items"]):
        return o["items"]
    for x in o.values() if isinstance(o, dict) else o if isinstance(o, list) else ():
        got = find_list(x, text)
        if got:
            return got
    return None


def t_tabs(qa, A, tmp):
    root, own = tab_root(tmp)
    bad = []
    for name, given in tab_cases(root, own):
        jobs, folders = _job_reports.as_the_tabs(given)
        given = {**given, "plots": jobs["plots"]}           # (the launcher's has one list of snapshots)
        got = app_tabs(given, list(THEIRS), tmp, folders=folders)
        bad += differ(got, python_tabs(qa, A, jobs, list(THEIRS.values())), name)
        mine = in_the_app(given, PIPELINE)[0]
        bad += differ(app_tabs(mine, [1], tmp, folders=folders), python_tabs(qa, A, jobs, [PIPELINE]), f"{name}, Pipeline", ("pipeline",))
        if name == "fresh":            # every option of a figure set shows its default (a number box holds it)
            have = got["jobs"]["plots"]["options"]
            table = json.loads((REPO / "src/analysis/figure_sets.json").read_text())["sets"]
            off = [(s["key"], o["key"], have[s["key"]].get(o["key"]), o["default"]) for s in table for o in s["opts"]
                   if not (s.get("old") or o.get("old")) and have[s["key"]].get(o["key"]) != o["default"]]
            assert not off, off
            shown = [o["names"]["sheet"] for s in table for o in s["opts"] if (s["key"], o["key"]) == ("panels", "panels")]
            ticks = find_list(got["tabs"][3]["page"], shown[0])
            assert [t.get("enabled", True) for t in ticks] == [True, False, True], ticks
    assert not bad, f"{len(bad)} differences (C++, Python): " + "\n".join(repr(b)[:400] for b in bad[:24])


def t_tabs_words(tmp):
    root, own = tab_root(tmp)
    beside = {}
    for name, jobs in tab_cases(root, own):
        jobs, folders = _job_reports.as_the_tabs(jobs)
        jobs["pipeline"]["slice"] = False
        if name == "fresh":
            jobs["custom"]["after_steps"] = True               # (as this version starts; without: the launcher's)
        for tab in app_tabs(jobs, list(THEIRS), tmp, env=plain_env(TMP), folders=folders)["tabs"]:
            i = tab["tab"]
            key = f"{TABS[i]}: {name}"
            say_tab(key, tab, beside.get(i))
            if len(beside) < len(THEIRS) or name == "a data folder with a simulation":
                beside[i] = key
        mine = _job_reports.as_the_grids_tab(jobs, [4, 33])
        say_tab(f"Grids, a new hi-res slice: {name}", app_tabs(mine, [1], tmp, env=plain_env(TMP), folders=folders)["tabs"][0], beside[1])


def t_in_threads(tmp):
    """A person's window asks the disk in threads and fills its lists as the answers come; the windows of the other tests here read it
    before they go on. Once all has been answered, the pages, the checks, the commands and the buttons are the same; so too after another
    simulation was chosen, and with headers that no earlier session has read."""
    from PySide6.QtCore import QSettings
    root, own = tab_root(tmp)
    other = root / "TNG100" / "TNG100-3-Dark" / "snapdir_099"
    other.mkdir(parents=True, exist_ok=True)
    shutil.copy(root / "TNG50" / "TNG50-3-Dark" / "snapdir_099" / "combined_099.hdf5", other)
    pages, steps = list(THEIRS), tmp / "threads.json"
    for k, (name, jobs) in enumerate(tab_cases(root, own)):
        ini = [tmp / f"threads {k} {how}.ini" for how in ("at once", "in threads", "at once again")]
        for f in ini:
            s = QSettings(str(f), QSettings.IniFormat)
            for key, d in jobs.items():
                s.setValue(key, json.dumps(d))
            s.sync()
        env = [plain_env(TMP, LAMINA_CACHE_DIR=tmp / f"threads {k} cache {how}") for how in range(2)]
        there = {"fields": [{"simulation": "TNG100-3-Dark"}]}
        want = app_tabs(None, pages, tmp, env=env[0], app_args=["--settings", str(ini[0])], plan=True)["tabs"]
        steps.write_text(json.dumps({"steps": [{"job_pages": pages}, {"tab": 1}, there, {"job_pages": pages}]}))
        pr = subprocess.run([str(APP), "--settings", str(ini[1]), "--explore-steps", str(steps)], capture_output=True, text=True, timeout=300, env=env[1])
        assert pr.returncode == 0, pr.stderr[-800:]
        got = [x["job_pages"] for x in json.loads(pr.stdout) if "job_pages" in x]
        for what, a, b in [("as it starts", got[0], want)] + ([] if name == "fresh" else [
                ("another simulation", got[1], app_tabs(None, pages, tmp, env=env[0], app_args=["--settings", str(ini[2])], plan=True,
                                                          do=[*({"tab": i} for i in (*pages, 1)), {"set": there["fields"]}])["tabs"])]):
            for x, y in zip(a, b, strict=True):
                for part in y:
                    m, n = (outline(z[part]) if part in ("bar", "data_panel", "page") else [f"{k}: {v}" for k, v in z[part].items()] if part == "panel"
                            else [str(z[part])] for z in (x, y))
                    assert x[part] == y[part], "\n".join([f"{name}, {what}: {TABS[y['tab']]}, {part}, in threads (-) and at once (+)",
                                                         *difflib.unified_diff(m, n, lineterm="", n=2)])


def t_tng_file(tmp):
    """A file of one's own on the Grids tab that is a snapshot of a simulation in the data root: the note under the
    File row says which, and its button puts the Grids page on that simulation with that snapshot ticked; a file
    elsewhere has no note."""
    root, own = tab_root(tmp)
    base = tab_cases(root, own)[1][1]
    tng = root / "TNG50" / "TNG50-3-Dark" / "snapdir_099" / "combined_099.hdf5"
    for name, file, click in (("a TNG snapshot", tng, None), ("its button", tng, {"tab": 2, "button": "use_simulation"}),
                              ("a file elsewhere", own / "snap.hdf5", None)):
        jobs = json.loads(json.dumps(base))
        jobs["custom"]["input_file"] = str(file)
        got = app_tabs(jobs, [2, 1], tmp, click=click)
        note = got["tabs"][0]["data_panel"]["layout"][-1]["field"]       # (tab 2 dumped first: the file's page)
        assert note["hidden"] == (name == "a file elsewhere"), (name, note)
        if name == "a TNG snapshot":
            words.say("Grids, own file: the note on a snapshot of the data folder", note)
        if click:
            assert got["jobs"]["spec"]["sim"] == "TNG50-3-Dark" and got["jobs"]["spec"]["snapshots"] == [99], \
                got["jobs"]["spec"]


def t_add_snapshots(tmp):
    """The Data tab's field for more snapshots: 0 to 99 are added, others stay in the field and the status line says why."""
    root, own = tab_root(tmp)
    base = tab_cases(root, own)[1][1]
    for text, added, left in (("59, 72", {59, 72}, ""), ("120", set(), "120"), ("61 120 x 7", {7, 61}, "120 x")):
        got = app_tabs(base, [0], tmp, typed={"tab": 0, "field": "add_snapshots", "text": text})
        assert set(got["jobs"]["data"]["snapshots"]) == set(base["data"]["snapshots"]) | added, (text, got["jobs"]["data"])
        assert bool(got["loaded"]) == bool(left), (text, got["loaded"])
        if text == "120":
            words.say("Data: a snapshot that is none, the status line", got["loaded"])
        field = [w["text"] for w in _widgets(got["tabs"][0]["page"]) if w.get("id") == "add_snapshots"]
        assert field == [left], (text, field)


def t_data_page(tmp):
    """The Data tab: the simulations on the disk before the others in its menu, the snapshots first on the page; the initial
    conditions of a TNG simulation that lacks them ticked, counted and with their size, until they are unticked for it; TNG's
    own fields: the snapshots that have their columns counted, the tick kept."""
    import h5py
    from PySide6.QtCore import QSettings
    root, _ = tab_root(tmp / "data page")
    here, there, away = "TNG50-3-Dark", "TNG100-3-Dark", "TNG300-3-Dark"
    snap = root / "TNG100" / there / "snapdir_099"
    snap.mkdir(parents=True, exist_ok=True)
    with h5py.File(snap / "combined_099.hdf5", "w") as h:
        h.create_group("Header").attrs["Redshift"] = 0.0
        for name in ("Potential", "SubfindVelDisp"):
            h[f"PartType1/{name}"] = [0.0] * 8
    (root / "TNG50" / "TNG50-4-Dark").mkdir(exist_ok=True)                     # (its folder only)
    ini = tmp / "data page.ini"
    ini.unlink(missing_ok=True)
    s = QSettings(str(ini), QSettings.IniFormat)
    s.setValue("data_root", str(root)), s.setValue("sim", here)
    s.sync()

    def ask(*rows, disk=2000, choose=None):
        got = app_tabs(None, [0], tmp, env=plain_env(TMP, LAMINA_FREE_DISK_GB=disk), app_args=["--settings", str(ini)], set=list(rows),
                       typed=choose and {"tab": 0, "field": "data_simulation", "text": choose})
        tab = got["tabs"][0]
        return got, tab, next(w for w in _widgets(tab["page"]) if w.get("id") == "get_ics")["checked"], json.dumps(tab, ensure_ascii=False)
    got, tab, ticked, text = ask()
    menu = [i[0] for i in next(w for w in _widgets(tab["data_panel"]) if w["kind"] == "combo" and w["editable"])["items"]]
    assert menu[:4] == ["TNG50-3-Dark", "TNG50-4-Dark", "TNG100-3-Dark", ""] and away in menu[4:] and here not in menu[4:], menu
    groups = [w["title"] for w in _widgets(tab["page"]) if w["kind"] == "group"]
    assert groups == ["Snapshots", "Get", "Other simulations"], groups
    job = got["jobs"]["data"]
    assert ticked and job["download_ics"] and job["convert_ics"] and "≈ 5.0 GB" in text, "540³ particles of 32 bytes"
    assert "5.0 GB to download, 5.0 GB merged" in tab["panel"]["estimate"], tab["panel"]["estimate"]
    lone = [t for t, _ in tab["panel"]["checks"]]
    assert "No snapshot ticked: only the initial conditions" in " ".join(lone), lone
    short = ask(disk=6)[1]["panel"]["checks"]
    assert any("Not enough disk: ~10.1 GB needed" in t for t, _ in short), short
    assert not ask({"get_ics": False})[2] and not ask()[2], "unticked by hand: kept"
    assert ask(choose=there)[2] and not ask(choose=here)[2], "for that simulation"
    assert ask({"get_ics": True})[2] and ask()[2]
    assert "1 there" not in ask()[3] and "1 there" in ask(choose=there)[3], "the snapshot whose merged file has the columns"
    ask(choose=here)
    assert ask({"get_tng_fields": True})[0]["jobs"]["data"]["tng_fields"] and ask()[0]["jobs"]["data"]["tng_fields"], "kept"
    assert not ask({"get_tng_fields": False})[0]["jobs"]["data"]["tng_fields"]
    with h5py.File(root / "TNG50" / here / "combined_ics.hdf5", "w") as h:
        h.create_group("Header")
    got, tab, ticked, text = ask()
    assert not ticked and "to download" not in tab["panel"]["estimate"] and "≈ 5.0 GB" not in text, tab["panel"]["estimate"]


def t_named_choices(tmp):
    """Choices of a figure script under names of their own ("names" in figure_sets.json): the page shows the names, the
    job and the saved settings hold the script's values, and a shown text an older version saved is read as its value."""
    table = json.loads((REPO / "src/analysis/figure_sets.json").read_text())
    names = {("panels", "panels"): {"sheet": "Shown sheet"}, ("voidprof", "sample"): {"deep": "Shown deep"}}
    for s in table["sets"]:
        for o in s["opts"]:
            o["names"] = names.get((s["key"], o["key"]), {})
    plain, repo = plain_repo(tmp), tmp / "named repo"
    for d, own in ((".", "src"), ("src", "analysis"), ("src/analysis", "figure_sets.json")):
        (repo / d).mkdir(parents=True, exist_ok=True)
        for p in (plain / d).iterdir():
            if p.name != own:
                (repo / d / p.name).symlink_to(p.resolve())
    (repo / "src/analysis/figure_sets.json").write_text(json.dumps(table))
    root, own = tab_root(tmp)
    base = tab_cases(root, own)[1][1]
    for deep, sheet in (("deep", "sheet"), ("Shown deep", "Shown sheet")):
        jobs = {**base, "plots": {**base["plots"], "sets": ["panels", "voidprof"],
                                  "options": {"voidprof": {"sample": deep}, "panels": {"panels": f"density,{sheet}"}}}}
        got = app_tabs(jobs, [3], tmp, env=plain_env(tmp, LAMINA_REPO=repo))
        said = json.dumps(got["tabs"][0]["page"])
        assert "Shown deep" in said and "Shown sheet" in said, said[:3000]
        opts = got["jobs"]["plots"]["options"]
        assert opts["voidprof"]["sample"] == "deep", (deep, opts["voidprof"])
        assert opts["panels"]["panels"] == "density,sheet", (sheet, opts["panels"])
        cmds = got["tabs"][0]["panel"]["commands"]
        assert "Shown" not in cmds and "deep" in cmds, cmds


def t_own_folder(tmp):
    """The output folder that a file of one's own gets: 'Own files' in the data folder, else in ~/Lamina; a folder of the
    older names where only that is there; one that was chosen stays."""
    home, snap = tmp / "own home", tmp / "own" / "mine.hdf5"
    snap.parent.mkdir(exist_ok=True)
    snap.write_bytes(b"")
    base = rs.CustomSpec().to_dict()

    def folder(root, out, *there):
        shutil.rmtree(home, ignore_errors=True)
        for d in ("data", *there):
            (home / d).mkdir(parents=True)
        jobs = {"spec": {"data_root": str(home / root) if root else ""}, "custom": dict(base, output_dir=str(home / out) if out else "")}
        got = app_tabs(jobs, [], tmp, typed={"tab": 2, "field": "own_file", "text": str(snap)}, env=plain_env(TMP, HOME=home))
        return str(Path(got["jobs"]["custom"]["output_dir"]).relative_to(home))
    old = "DTFE-output"
    for root, out, there, want in (
            ("data", "", (), "data/Own files"), ("data", old, (), "data/Own files"), ("data", "Lamina/Own files", (), "data/Own files"),
            ("data", "", ("data/Custom",), "data/Custom"), ("data", "", ("data/Custom", "data/Own files"), "data/Own files"),
            ("", "", (), "Lamina/Own files"), ("", "", (old,), old), ("", old, ("Lamina/Own files", old), "Lamina/Own files"),
            ("", "", ("Lamina/Makefile",), "Lamina-data/Own files"),
            ("data", "chosen", ("chosen",), "chosen")):
        got = folder(root, out, *there)
        assert got == want, (root, out, there, got, want)


def _nodes(node):
    """Every object of a dump."""
    if isinstance(node, dict):
        yield node
    for v in node.values() if isinstance(node, dict) else node if isinstance(node, list) else ():
        yield from _nodes(v)


def _widgets(node):
    """Every widget of a dump."""
    return (n for n in _nodes(node) if n.get("kind"))


def check_snapshot(own):
    """A 16³ lattice in a 25 Mpc box (Gadget HDF5, no initial positions): the standard DTFE's report reads it, PS-DTFE's
    fails (no Lagrangian positions), so both a fitting / over-budget pass and a failed one."""
    import h5py
    import numpy as np
    n = 16 ** 3
    path = own / "lattice.hdf5"
    with h5py.File(path, "w") as h:
        hd = h.create_group("Header")
        hd.attrs.update(BoxSize=25.0, NumPart_Total=np.array([0, n, 0, 0, 0, 0], "u4"),
                        NumPart_ThisFile=np.array([0, n, 0, 0, 0, 0], "u4"), NumPart_Total_HighWord=np.zeros(6, "u4"),
                        MassTable=np.array([0, 1.0, 0, 0, 0, 0]), Redshift=0.0, NumFilesPerSnapshot=1)
        g = np.stack(np.meshgrid(*[np.arange(16) * 25 / 16.0] * 3, indexing="ij"), -1).reshape(-1, 3)
        h.create_dataset("PartType1/Coordinates", data=g.astype("f4"))
        h.create_dataset("PartType1/Velocities", data=np.zeros((n, 3), "f4"))
        h.create_dataset("PartType1/ParticleIDs", data=np.arange(n, dtype="u8") + 1)
    return path


def check_cases(tmp):
    root, own = tab_root(tmp)
    snap = check_snapshot(own)
    base = json.loads(json.dumps(tab_cases(root, own)[1][1]))
    base["custom"].update(input_file=str(snap), estimator="dtfe", grid=64, output_dir=str(tmp / "check out"),
                          sample_points="")
    big, ps, none = (json.loads(json.dumps(base)) for _ in range(3))
    big["custom"]["grid"] = 256
    ps["custom"]["estimator"] = "ps"
    none["spec"]["snapshots"] = []
    return [("Custom, standard DTFE, fits", base, 2, "6"), ("Custom, standard DTFE, over budget", big, 2, "0.05"),
            ("Custom, PS-DTFE, fails", ps, 2, "6"), ("Grids, a pass that fails", base, 1, "6"), ("Grids, a new hi-res slice", base, PIPELINE, "6"),
            ("Grids, no snapshots", none, 1, "6")]


def t_one_simulation(tmp):
    """Data, Grids and Plots have one simulation, Grids and Plots their own snapshots: another simulation chosen anywhere has
    no ticks, and the first one's are there again when it is chosen again; the list an older version saved fills both; a simulation that is not in the data folder stays chosen,
    and a data folder that is gone for once loses nothing."""
    import h5py
    from PySide6.QtCore import QSettings
    root, own = tab_root(tmp / "one simulation")
    other = root / "TNG100" / "TNG100-3-Dark" / "snapdir_099"
    other.mkdir(parents=True, exist_ok=True)
    with h5py.File(other / "combined_099.hdf5", "w") as h:
        h.create_group("Header").attrs["Redshift"] = 0.0
    base = json.loads(json.dumps(tab_cases(root, own)[1][1]))
    here, there = "TNG50-3-Dark", "TNG100-3-Dark"

    def chosen(jobs):
        return [(jobs[k]["sim"], jobs[k]["snapshots"]) for k in ("spec", "plots", "data")]

    def ask(jobs=base, which=(1, 3, 0, 1), ini=None, **more):
        return app_tabs(jobs, list(which), tmp, env=plain_env(TMP), app_args=["--settings", str(ini)] if ini else [], **more)
    assert chosen(ask()["jobs"]) == [(here, [4, 33]), (here, [33]), (here, [50, 99])], chosen(ask()["jobs"])
    got = chosen(ask(tick={"tab": 3, "snapshots": [33, 99]})["jobs"])
    assert got == [(here, [4, 33]), (here, [33, 99]), (here, [50, 99])], got
    got = chosen(ask(tick={"tab": 1, "snapshots": [99]})["jobs"])
    assert got == [(here, [99]), (here, [33]), (here, [50, 99])], got
    for tab, field in ((0, "data_simulation"), (1, "simulation"), (3, "simulation")):
        got = chosen(ask(typed={"tab": tab, "field": field, "text": there})["jobs"])
        assert got == [(there, [])] * 3, (tab, got)
    for text in ("", here):                                         # nothing typed, or the one there was: the ticks stay
        assert chosen(ask(typed={"tab": 0, "field": "data_simulation", "text": text})["jobs"])[2] == (here, [50, 99]), text
    for look, field in ((0, "data_simulation"), (1, "simulation"), (3, "simulation")):   # another one, one tick there, back, and there again
        did = ask(do=[{"tab": look}, {"set": [{field: there}]}, {"tab": 1}, {"set": [{"snapshots": ["99"]}]}, {"tab": look}, {"set": [{field: here}]},
                      {"set": [{field: there}]}])["did"]
        got = [chosen(did[i]["jobs"]) for i in (1, 3, 5, 6)]
        mine, theirs = [(here, [4, 33]), (here, [33]), (here, [50, 99])], [(there, [99]), (there, []), (there, [])]
        assert got == [[(there, [])] * 3, theirs, mine, theirs], (look, got)

    ini = tmp / "one simulation.ini"
    old = json.loads(json.dumps(base))
    old["plots"]["snapshots"] = old["spec"]["snapshots"]
    old["data"]["sim"] = there
    s = QSettings(str(ini), QSettings.IniFormat)
    for k, d in old.items():
        s.setValue(k, json.dumps(d))
    s.sync()
    got = chosen(ask(None, ini=ini)["jobs"])
    assert got == [(here, [4, 33]), (here, [4, 33]), (here, [])], got
    ask(None, ini=ini, tick={"tab": 3, "snapshots": [99]})
    s = QSettings(str(ini), QSettings.IniFormat)
    assert s.value("sim") == here and [json.loads(s.value(k))["snapshots"] for k in ("spec", "plots")] == [[4, 33], [99]], s.value("spec")
    plane = root / "TNG50" / here / "hires_plane_z64.bin"
    plane.write_bytes(bytes(24 * 64 ** 2))
    for slice_plane, sims in (("", [here, there]), (str(plane), [here])):
        s = QSettings(str(ini), QSettings.IniFormat)
        for k, more in (("spec", {"slice_plane": slice_plane}), ("pipeline", {"sims": sims, "slice": False})):
            s.setValue(k, json.dumps({**json.loads(s.value(k)), **more}))
        s.sync()
        root.rename(root.with_name("away"))
        ask(None, ini=ini)
        root.with_name("away").rename(root)
        got = ask(None, ini=ini)["jobs"]
        assert chosen(got) == [(here, [4, 33]), (here, [99]), (here, [])], chosen(got)
        assert (got["spec"]["slice_plane"], got["pipeline"]["sims"]) == (slice_plane, sims), (slice_plane, sims, got["spec"], got["pipeline"])
    # (the disk gone and back while the app is open: the ticks and the slice stay, and the list is there again)
    away, ics = str(root.with_name("away")), root / "TNG50" / here / "combined_ics.hdf5"
    did = ask({**base, "spec": {**base["spec"], "slice_plane": str(plane)}},
              do=[{"tab": 0, "rename": [str(root), away]}, {"tab": 1}, {"rename": [away, str(root)], "set": [{"grids_grid": "64"}]}])["did"]
    assert not did[1]["snapshots"] and [s[2] for s in did[2]["snapshots"]] == [True, True, False], did[2]["snapshots"]
    assert (did[2]["jobs"]["spec"]["snapshots"], did[2]["jobs"]["spec"]["slice_plane"]) == ([4, 33], str(plane)), did[2]["jobs"]["spec"]
    ics.write_bytes(b"there")                                       # ... and a session that starts without it
    s = QSettings(str(ini), QSettings.IniFormat)
    s.setValue("data", json.dumps(base["data"]))
    s.sync()
    root.rename(away)
    did = ask(None, ini=ini, do=[{"tab": 1}, {"set": [{"grids_grid": "128"}]}, {"rename": [away, str(root)], "set": [{"grids_grid": "256"}]}, {"set": [{"simulation": there}]}])["did"]
    ics.unlink()
    assert [(d["jobs"]["data"]["convert_ics"], d["jobs"]["data"]["snapshots"]) for d in did[:3]] == [(True, [50, 99])] * 2 + [(False, [50, 99])], did
    assert chosen(did[3]["jobs"])[0] == (there, []), did[3]["jobs"]["spec"]
    # (another simulation's: neither its hi-res slice nor, twice, the one chosen)
    root.rename(root.with_name("away"))
    got = ask(None, ini=ini, type={"tab": 0, "field": "data_simulation", "text": there})["jobs"]
    root.with_name("away").rename(root)
    assert (got["spec"]["slice_plane"], got["pipeline"]["sims"]) == ("", [there]), got["spec"]

    got = ask(typed={"tab": 0, "field": "data_simulation", "text": "TNG300-3-Dark"})
    assert chosen(got["jobs"]) == [("TNG300-3-Dark", [])] * 3, got["jobs"]
    words.say("a simulation that is not in the data folder", [
        f"{TABS[t['tab']]}: {x}" for t in got["tabs"][:3] for x in [t["panel"]["estimate"], *(c for c, _ in t["panel"]["checks"])] if x])


def t_new_slice(tmp):
    """The Grids tab with a new hi-res slice or more simulations: the pipeline's job, with the ticked snapshots and the Plots
    tab's settings of the maps, else the job of before; what the last version's Pipeline tab had chosen fills the rows once;
    what is for one run only is taken back when the job is queued, and not remembered."""
    import h5py
    from PySide6.QtCore import QSettings
    root, own = tab_root(tmp / "new slice")
    here, there = "TNG50-3-Dark", "TNG100-3-Dark"
    other = root / "TNG100" / there / "snapdir_099"
    other.mkdir(parents=True, exist_ok=True)
    with h5py.File(other / "combined_099.hdf5", "w") as h:
        h.create_group("Header").attrs["Redshift"] = 0.0
    base = json.loads(json.dumps(tab_cases(root, own)[1][1]))
    base["spec"].update(snapshots=[33, 99], slice_plane="")

    def ask(jobs, which=(1,), **more):
        got = app_tabs(jobs, list(which), tmp, env=plain_env(TMP), **more)
        lines = got["tabs"][0]["panel"]["commands"].splitlines()
        knobs = [dict(w.split("=", 1) for w in shlex.split(ln) if re.match(r"[A-Z_]+=", w)) for ln in lines]
        return got, lines, knobs

    def job(slice=False, more=(), spec={}, maps={}, **rows):
        d = json.loads(json.dumps(base))
        d["spec"].update(spec)
        d["pipeline"].update(slice=slice, sims=[here, *more], **rows)
        d["plots"]["options"] = {"pointeval": maps}
        return d
    _, plain, knobs = ask(job())
    assert "run_ps_dtfe.sh" in plain[0] and plain[0].endswith(" 33 99") and "DRY_RUN" not in knobs[0], plain
    got, lines, knobs = ask(job(True, nu=1024, planes=1, supersample=1, render=True, maps={"smooth_px": 2.0, "fields": "density streams"}))
    assert "run_ps_pipeline.sh" in lines[0] and (knobs[0]["SIMS"], knobs[0]["SNAPS"], knobs[0]["NU"]) == (here, "33 99", "1024"), lines
    assert len(lines) == 2 and "plot_pointeval.py" in lines[1] and " --snaps 33 99 " in lines[1] + " ", lines
    said = [f"New slice: {got['tabs'][0]['panel']['estimate']}"]
    for word in ("--maps density streams", "--smooth-px 2"):
        assert word in lines[1], (word, lines[1])
    assert len(ask(job(True, render=False))[1]) == 1
    got, lines, knobs = ask(job(more=[there], render=True))
    assert len(lines) == 1 and (knobs[0]["SIMS"], knobs[0]["SNAPS"], knobs[0]["NU"]) == (f"{here} {there}", "33 99", "0"), lines
    said.append(f"More simulations: {got['tabs'][0]['panel']['estimate']}")
    assert ask(job(True, [there], {"estimator": "dtfe"}))[1][0].endswith(" 33 99")                  # (standard DTFE has neither)
    assert ask(job(True, [there], {"output": "stack"}))[1] == ask(job(spec={"output": "stack"}))[1]
    # (another simulation chosen: the one before is not ticked beside it)
    now = ask(job(), type={"tab": 1, "field": "simulation", "text": there})[0]["jobs"]
    assert now["spec"]["sim"] == there and now["pipeline"]["sims"] == [there], now["pipeline"]["sims"]
    for change in ({}, {"slice": True}):                   # (a dry run takes nothing: "Make everything again" stays for the run itself)
        d = job(spec={"plan_only": True, "start_over": True}, **change)
        _, lines, knobs = ask(d)
        assert "DRY_RUN" not in knobs[0] and "FORCE" in knobs[0], lines
        dry = ask(d, do=[{"tab": 1}, {"menu": "Add dry run to queue"}])[0]["did"][1]
        assert dry["enabled"] and len(dry["queue"]) == 1 and dry["queue"][0].endswith("dry run"), dry["queue"]
        assert [dry["jobs"][k].get(x, False) for k in ("spec", "pipeline") for x in ("start_over", "plan_only")] == [True, False] * 2, dry["jobs"]
        now = ask(d, enqueue=[1])[0]["jobs"]
        assert not any(now[k].get(x) for k in ("spec", "pipeline") for x in ("start_over", "plan_only")), now["spec"]
    words.say("Grids: the estimate with a new hi-res slice, with more simulations", said)

    ini = tmp / "new slice.ini"
    old = json.loads(json.dumps(base))                      # (as the version with a Pipeline tab saved them)
    old["spec"].update(start_over=True, plan_only=True, keep_tess=True)
    old["pipeline"].update(sims=[there], nu=2048, axis="x", center="5", planes=3, thickness=1.5, window="1 2 3 4", render=False, plan_only=True)
    s = QSettings(str(ini), QSettings.IniFormat)
    for k, d in old.items():
        s.setValue(k, json.dumps(d))
    s.setValue("tab_name", "pipeline")
    s.setValue("presets", json.dumps({"mine": {"grid": 256, "slice_plane": "new"}}))
    s.sync()
    for _ in range(2):                                     # (the second start: from what this version saved)
        got, lines, knobs = ask(None, app_args=["--settings", str(ini)])
        now = got["jobs"]
        assert got["first_tab"] == 1 and "run_ps_dtfe.sh" in lines[0] and not {"DRY_RUN", "FORCE", "KEEP_TESSELLATION"} & set(knobs[0]), lines
        rows = {k: now["pipeline"][k] for k in ("nu", "axis", "center", "planes", "thickness", "window", "render")}
        assert rows == {k: old["pipeline"][k] for k in rows} and now["pipeline"]["sims"] == [here], (rows, now["pipeline"])
        combo = next(w for w in _widgets(got["tabs"][0]["page"]) if w["kind"] == "combo" and "Choose a preset" in str(w))
        assert "'mine'" in str(combo), combo


def t_dry_run(tmp):
    """The Run menu's Dry run says what the job would do and makes nothing; it is off where the job has none (a slice stack, a file of
    one's own), and nothing of it stays: the next job is a real one."""
    root = tmp / "dry run"
    file = mini_root(root)
    spec = {"data_root": str(root), "sim": "MINI", "snapshots": [99], "grid": 16, "fields": ["density_a"], "keep_tess": False}
    before = sorted(x.name for x in file.parent.iterdir())
    did = app_tabs({"spec": spec}, [1], tmp, root=root, env=plain_env(TMP), do=[{"tab": 1}, {"menu": "Dry run"}, {"wait": True}])["did"]
    assert did[1]["enabled"] and "DRY RUN" in did[2]["log"].upper(), did[2]["log"][-1500:]
    assert sorted(x.name for x in file.parent.iterdir()) == before, sorted(file.parent.iterdir())
    assert "plan_only" not in did[2]["jobs"]["spec"], did[2]["jobs"]["spec"]
    for change, tab in (({"output": "stack"}, 1), ({"snapshots": []}, 1), ({}, 2), ({}, 3)):
        did = app_tabs({"spec": {**spec, **change}}, [1], tmp, root=root, env=plain_env(TMP), do=[
            {"tab": tab}, {"menu": "Dry run"}, {"menu": "Add dry run to queue"}])["did"]
        assert not (did[1]["enabled"] or did[2]["enabled"] or did[2]["queue"] or did[2]["running"]), (change, tab, did[2])


def t_each_its_own(tmp):
    """More simulations: the ticked snapshots, those that a simulation does not have named in the checks; or what each one lacks, which
    needs no tick, and neither the list nor Make everything again; the choice is remembered."""
    from PySide6.QtCore import QSettings
    root = tmp / "each its own"
    file = mini_root(root)
    for sim, n in (("MINI", 50), ("MINJ", 99), ("MINK", 50), ("MINK", 99)):
        to = root / sim / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5"
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(file, to)
    spec = {"data_root": str(root), "sim": "MINI", "snapshots": [50, 99], "grid": 16, "fields": ["density_a"], "keep_tess": False}
    run_job("grids", {**spec, "snapshots": [99]})
    jobs = {"spec": spec, "pipeline": {"data_root": str(root), "sims": ["MINI", "MINJ", "MINK"], "slice": False}}
    ini = tmp / "each its own.ini"
    ini.unlink(missing_ok=True)

    def ask(jobs, **more):
        return app_tabs(jobs, [1], tmp, root=root, env=plain_env(TMP), app_args=["--settings", str(ini)], **more)
    got = ask(jobs)["tabs"][0]["panel"]
    assert "SNAPS='50 99'" in got["commands"] or "SNAPS=50 99" in got["commands"], got["commands"]
    said = [f"ticked: {c}" for c, _ in got["checks"]] + [f"ticked: {got['estimate'].split('   ·   ')[-3:]}"]
    assert any("MINJ" in c and "050" in c for c, _ in got["checks"]), got["checks"]
    got = ask({**jobs, "spec": {**spec, "start_over": True}}, do=[{"tab": 1}, {"set": [{"which_snapshots": "own"}]}])
    now, tab, pipe = got["did"][1], got["tabs"][0], got["did"][1]["jobs"]["pipeline"]
    assert pipe["own_snapshots"] and not pipe.get("snapshots") and not pipe["start_over"] and now["run"]["enabled"], pipe
    assert " SNAPS=" not in tab["panel"]["commands"] and "FORCE" not in tab["panel"]["commands"], tab["panel"]["commands"]
    assert not next(w for w in _widgets(tab["data_panel"]) if w.get("id") == "snapshots")["enabled"]
    # (greyed for one reason, said in the same words in the list of snapshots and at Make everything again)
    why = [w["tip"] for part in tab.values() for w in _widgets(part) if str(w.get("tip") or "").startswith("Each simulation")]
    assert len(why) > 1 and len(set(why)) == 1, why
    assert now["jobs"]["spec"]["snapshots"] == [50, 99], now["jobs"]["spec"]              # (the ticks wait)
    said += [f"each its own: {c}" for c, _ in tab["panel"]["checks"]] + [f"each its own: {tab['panel']['estimate'].split('   ·   ')[-3:]}"]
    # (nothing ticked: the job stands; and it is remembered)
    got = ask({**jobs, "spec": {**spec, "snapshots": []}, "pipeline": {**jobs["pipeline"], "own_snapshots": True}},
              do=[{"tab": 1}, {"set": [{"which_snapshots": "own"}]}])
    assert got["tabs"][0]["panel"]["run"]["enabled"], got["tabs"][0]["panel"]["checks"]
    assert json.loads(QSettings(str(ini), QSettings.IniFormat).value("pipeline"))["own_snapshots"] is True
    assert ask(None)["jobs"]["pipeline"]["own_snapshots"] is True
    # (one simulation again: the ticked ones)
    now = ask(None, do=[{"tab": 1}, {"set": [{"more_simulations": []}]}])["did"][1]["jobs"]["pipeline"]
    assert "own_snapshots" not in now and now["sims"] == ["MINI"], now
    words.say("Grids: more simulations, the ticked snapshots and each one's own", said)


def t_marks(tmp):
    """What the lists of snapshots say is there: the size of the grids, pale on Grids where nothing is left to run at the size asked for,
    out of date where the snapshot file has changed; with Output on Slice stack the stack. Not yet run ticks what has none."""
    import h5py
    root = tmp / "marks"
    sim = root / "TNG50" / "TNG50-3-Dark"
    for n in (4, 17, 33, 50, 67, 99):
        d = sim / f"snapdir_{n:03d}"
        d.mkdir(parents=True, exist_ok=True)
        with h5py.File(d / f"combined_{n:03d}.hdf5", "w") as h:
            h.create_group("Header").attrs["Redshift"] = 0.0

    def cube(n, name, side, value=4):
        with open(sim / f"snapdir_{n:03d}" / name, "wb") as f:
            f.truncate(side ** 3 * value)
    for n, name, side, value in ((17, "ps_output", 64, 4), (33, "ps_output", 512, 4), (33, "other", 128, 4), (50, "ps_output", 256, 8), (67, "ps_output", 512, 4)):
        for ext in ("a_den", "a_vel"):
            cube(n, f"{name}.{ext}", side, value)
    stamp = os.stat(sim / "snapdir_067/combined_067.hdf5")
    for n, size in ((33, None), (67, stamp.st_size - 1)):
        file = sim / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5"
        st = os.stat(file)
        (file.parent / "ps_output.manifest.json").write_text(json.dumps({"manifest": 1, "run": {"inputs": {
            str(file): {"size": size or st.st_size, "mtime_ns": st.st_mtime_ns}}}}))
    cube(99, "output.a_den", 2)
    for n, name, nu, written in ((4, "exact_stack_z512", 512, 40), (17, "exact_stack_z512", 512, 512), (33, "exact_stack_z256", 256, 256), (50, "pointeval_stack_z512", 512, 512)):
        d = sim / f"snapdir_{n:03d}" / name
        d.mkdir()
        (d / "stack.json").write_text(json.dumps({"method": "exact", "fields": ["density"], "slices": nu, "nu": nu, "nv": nu}))
        (d / "done.u8").write_bytes(b"\1" * written + b"\0" * (nu - written))
    spec = {"data_root": str(root), "sim": "TNG50-3-Dark", "snapshots": [], "grid": 512}
    did = app_tabs({"spec": spec, "plots": {"data_root": str(root), "sim": "TNG50-3-Dark"}}, [1], tmp, root=root, env=plain_env(TMP), do=[
        {"tab": 1}, {"click": "mark"}, {"set": [{"grids_grid": "64"}]}, {"set": [{"grids_prefix": "other"}]}, {"set": [{"grids_prefix": "ps_output"}, {"grids_grid": "512"}]},
        {"set": [{"output": "stack"}]}, {"click": "mark"}, {"set": [{"stack_method": "point"}]}, {"tab": 3}, {"click": "mark"}])["did"]

    def marks(step):
        return {int(text[:3]): (re.sub(r"^\d+ z = [\d.]+ ?", "", text), colour) for text, colour, _ in did[step]["snapshots"]}

    def ticked(step):
        return [int(text[:3]) for text, _, on in did[step]["snapshots"] if on]
    pale, old, green, none = "#808080", "#b26a00", "#2e7d32", ("", "")
    assert marks(0) == {4: none, 17: ("64³", ""), 33: ("512³", pale), 50: ("256³", ""), 67: ("512³, out of date", old), 99: none}, marks(0)
    assert ticked(1) == [4, 99], ticked(1)
    assert marks(2) == {**marks(0), 17: ("64³", pale), 50: ("256³", pale)}, marks(2)
    assert marks(3) == {n: ("128³", pale) if n == 33 else none for n in marks(0)}, marks(3)
    assert marks(5) == {4: ("40 of 512 slices", ""), 17: ("512³ stack", pale), 33: ("256³ stack", ""), 50: none, 67: none, 99: none}, marks(5)
    assert ticked(6) == [4, 50, 67, 99], ticked(6)
    assert marks(7) == {n: ("512³ stack", pale) if n == 50 else none for n in marks(0)}, marks(7)
    assert marks(8) == {4: none, 17: ("64³", green), 33: ("512³", green), 50: ("256³", green), 67: ("512³, out of date", old),
                        99: ("2³", green)}, marks(8)                                        # (standard DTFE's, where there is no other)
    assert ticked(9) == [17, 33, 50, 67, 99], ticked(9)


def t_ticks(tmp):
    """A tick clicked while an output prefix or a grid size is being typed is set; a snapshot that has gone since it was ticked is not in the
    job; the marks of a greyed list are grey too."""
    import h5py
    from PIL import Image
    root, steps, kept = tmp / "ticks", tmp / "ticks.json", tmp / "ticks.ini"
    kept.unlink(missing_ok=True)
    for sim, there in (("AAA", (*range(20), 50, 99)), ("BBB", (50, 99))):
        for n in there:
            d = root / sim / f"snapdir_{n:03d}"
            d.mkdir(parents=True, exist_ok=True)
            with h5py.File(d / f"combined_{n:03d}.hdf5", "w") as h:
                h.create_group("Header").attrs["Redshift"] = 0.0
            (d / "ps_output.a_den").write_bytes(b"\0" * 64 ** 3 * 4)
            (d / "ps_output.manifest.json").write_text(json.dumps({"manifest": 1, "run": {"inputs": {
                str(d / f"combined_{n:03d}.hdf5"): {"size": 1, "mtime_ns": 1}}}}))
    grabs = [tmp / f"ticks {x}.png" for x in ("ticked", "own")]
    steps.write_text(json.dumps({"steps": [
        {"window": [1300, 900]}, {"tab": 1}, {"job_tabs": [
            {"set": [{"simulation": "AAA"}]}, {"tick": "099"}, {"tick": "050", "typing": {"grids_prefix": "other"}},
            {"tick": "099", "typing": {"grids_prefix": "ps_output"}}, {"tick": "099", "typing": {"grids_grid": "64"}},
            {"set": [{"more_simulations": ["BBB"]}]}]}, {"sleep": 300}, {"grab": str(grabs[0])},
        {"job_tabs": [{"set": [{"which_snapshots": "own"}]}]}, {"sleep": 300}, {"grab": str(grabs[1])},
        {"job_tabs": [{"tab": 3}, {"set": [{"simulation": "BBB"}]}]}, {"grab": str(tmp / "ticks gone.png")}, {"sleep": 3000},
        {"job_tabs": [{"set": [{"simulation": "AAA"}]}]}, {"tab": 1}, {"widgets": True}]}))
    pr = subprocess.Popen([str(APP), "--root", str(root), "--settings", str(kept), "--explore-steps", str(steps)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, env=plain_env(TMP))
    while pr.poll() is None and not (tmp / "ticks gone.png").exists():
        time.sleep(0.02)
    shutil.rmtree(root / "AAA/snapdir_050")
    out, err = pr.communicate(timeout=300)
    assert pr.returncode == 0, err[-800:]
    did = next(x["job_tabs"] for x in json.loads(out) if "job_tabs" in x)
    got = [(d["jobs"]["spec"]["output_prefix"], d["jobs"]["spec"]["grid"], d["jobs"]["spec"]["snapshots"],
            [int(text[:3]) for text, _, on in d["snapshots"] if on]) for d in did[1:5]]
    assert got == [("ps_output", 512, [99], [99]), ("other", 512, [50, 99], [50, 99]), ("ps_output", 512, [50], [50]), ("ps_output", 64, [50, 99], [50, 99])], got

    def orange(file):           # (means of 8 x 4 pixels: Linux can give every letter an orange and a blue edge, which cancel)
        im = Image.open(file).convert("RGB")
        k = max(1, im.width // 1300)
        im = im.crop((0, 0, im.width * 3 // 5, im.height // 2)).reduce((8 * k, 4 * k))
        return sum(n for n, (r, g, b) in im.getcolors(1 << 24) if r - b > 40 and 0.2 < (r - g) / (r - b) < 0.6)
    seen = [orange(x) for x in grabs]
    assert seen[0] > 100 and not seen[1], seen

    command = re.search(r"run_ps_dtfe\.sh -s AAA[^\"]*", json.dumps(json.loads(out)[-1]["panel"]))[0]
    assert command.endswith(" -e 99"), command


def t_own_presets(tmp):
    """A preset of one's own keeps every setting of the run, not the snapshots, the names, the memory or what is for one run only; one
    of an older version leaves what it does not name. It asks before it is replaced and before it is deleted."""
    root, own = tab_root(tmp / "own presets")
    base = json.loads(json.dumps(tab_cases(root, own)[1][1]))
    base["spec"].update(slice_plane="", quality="fast", run_mode="gentle", caustics=True, caustic_cusps=True, keep_tess=True, brick_grids=False, mean_field_extra="potential",
                        stream_twins="shear", density_weighted="velocity", advanced={"precision": "double", "nsub": 3, "partition": 4, "mem_budget_gb": 8},
                        start_over=True, output_prefix="mine", stack_fields=["velocity"], stack_columns=True, stack_method="point")
    base["spec"]["tng_fields"] = "tng_potential gas_density"
    base["pipeline"].update(slice=True, nu=4096, adaptive=True, axis="y", center="5", planes=20, thickness=1.5, supersample=3, window="1 2 3 4", render=False)
    base["custom"].update(sample_points="", halo_release=300.0, cell_streams=8, extra_args="--foo 1", window=[1, 5, 1, 5, 1, 5])
    fresh = [{"preset": ["choose", "grids", "plain"]}]
    did = app_tabs(base, [1], tmp, env=plain_env(TMP), do=[
        {"tab": 1}, {"preset": ["save", "grids", "mine"]}, {"set": [{"grids_quality": "exact"}, {"grids_caustics": "none"}, {"grids_grid": "64"}, {"slice": ""}]},
        {"preset": ["save", "grids", "plain"]}, {"preset": ["choose", "grids", "mine"]}, *fresh,
        {"set": [{"output": "stack"}]}, {"preset": ["save", "grids", "stack"]}, {"set": [{"output": "grids"}]}, *fresh, {"preset": ["choose", "grids", "stack"]},
        {"preset": ["save", "grids", "mine"], "answer": False}, {"preset": ["save", "grids", "mine"], "answer": True},
        {"preset": ["delete", "grids"], "answer": False}, {"preset": ["delete", "grids"], "answer": True},
        {"tab": 2}, {"preset": ["save", "custom", "file"]}, {"preset": ["choose", "custom", "plain"]}, {"preset": ["choose", "custom", "file"]}])["did"]

    def run(step):
        s, p = did[step]["jobs"]["spec"], did[step]["jobs"]["pipeline"]
        return {**{k: v for k, v in s.items() if k not in ("start_over",)}, "new": {k: p.get(k) for k in (
            "slice", "nu", "adaptive", "axis", "center", "planes", "thickness", "supersample", "window", "render")}}
    kept = did[1]["presets"]["mine"]
    assert not {"snapshots", "sim", "output_prefix", "start_over", "advanced", "mem_budget_gb", "partition", "scratch_dir"} & set(kept), kept
    assert (kept["precision"], kept["nsub"], kept["output"], kept["slice_nu"], kept["run_mode"], kept["keep_tess"]) == ("double", 3, "grids", 4096, "gentle", True), kept
    assert run(4) == run(1) != run(3), {k: (v, run(4)[k]) for k, v in run(1).items() if v != run(4)[k]}
    assert "slice_nu" not in did[3]["presets"]["plain"] and run(5) == run(3), run(5)
    assert did[4]["jobs"]["spec"]["advanced"]["partition"] == 4 and did[4]["jobs"]["spec"]["start_over"], did[4]["jobs"]["spec"]
    assert run(9)["output"] == "grids" and run(10) == run(7), run(10)              # (a stack, and the quality of its grid files)
    assert run(10)["output"] == "stack" and did[7]["presets"]["stack"]["quality"] == "exact"
    said = [" / ".join(did[i]["asked"][0]) if did[i]["asked"] else "" for i in range(len(did))]
    assert [i for i, x in enumerate(said) if x] == [11, 12, 13, 14], said
    assert did[11]["presets"]["mine"] == kept and did[12]["presets"]["mine"]["output"] == "stack", did[12]["presets"]["mine"]
    assert "mine" in did[13]["presets"] and "mine" not in did[14]["presets"], did[14]["presets"].keys()
    mine = [did[i]["jobs"]["custom"] for i in (16, 17, 18)]
    assert mine[2] == mine[0] != mine[1] and mine[1]["quality"] == "exact" and mine[1]["halo_release"] == 300.0, mine[1]
    # one with folds, chosen while Smooth has the cusps that Exact had
    did = app_tabs(base, [], tmp, env=plain_env(TMP), do=[
        {"tab": 1}, {"set": [{"grids_quality": "exact"}, {"grids_caustics": "folds"}]}, {"preset": ["save", "grids", "folds"]},
        {"set": [{"grids_caustics": "cusps"}, {"grids_quality": "smooth"}]}, {"preset": ["choose", "grids", "folds"]}])["did"]
    assert [(run(i)["quality"], run(i)["caustics"], run(i)["caustic_cusps"]) for i in (1, 3, 4)] == [
        ("exact", True, False), ("smooth", True, False), ("exact", True, False)], run(4)
    # one of an older version, and of the one before it (the largest slice)
    ini = tmp / "own presets.ini"
    from PySide6.QtCore import QSettings
    s = QSettings(str(ini), QSettings.IniFormat)
    for k, d in base.items():
        s.setValue(k, json.dumps(d))
    s.setValue("presets", json.dumps({"old": {"grid": 256, "quality": "exact", "fields": ["density_a"], "caustics": False, "caustic_cusps": False,
                                              "slice_plane": "", "slice_vel_grad": True, "estimator": "ps"}}))
    s.sync()
    did = app_tabs(None, [1], tmp, env=plain_env(TMP), app_args=["--settings", str(ini)], do=[{"tab": 1}, {"preset": ["choose", "grids", "old"]}])
    was, now = (d["jobs"]["spec"] for d in did["did"])
    assert {k for k in now if now[k] != was.get(k)} == {"grid", "quality", "fields", "caustics", "caustic_cusps", "advanced"}, (was, now)     # (Exact has no nsub)
    assert was["advanced"]["precision"] == now["advanced"]["precision"] == "double", now
    page = json.dumps(did["tabs"][0]["page"], ensure_ascii=False)
    assert "256³ Exact: density" in page, page[:2000]
    words.say("presets: the questions, and what one's own says", [x for x in said if x])


def t_grid_rows(tmp):
    """The Grids page's rows: the caustics' three choices, of which Smooth has two and gives the third back; a slice stack's two methods
    in the place of Quality, whose choice is there again with Grid files, also after a restart; the plane window's axes; Map options;
    More's line."""
    root, own = tab_root(tmp / "grid rows")
    base = json.loads(json.dumps(tab_cases(root, own)[1][1]))
    base["spec"].update(slice_plane="", quality="fast")
    ini = tmp / "grid rows.ini"
    ini.unlink(missing_ok=True)

    def ask(jobs, do, which=()):
        return app_tabs(jobs, list(which), tmp, env=plain_env(TMP), app_args=["--settings", str(ini)], do=[{"tab": 1}, *do])

    def caustics(did, job="spec"):
        return [(d["jobs"][job]["caustics"], d["jobs"][job]["caustic_cusps"]) for d in did]
    for page, job in (("grids", "spec"), ("custom", "custom")):
        quality, row = (f"{page}_{x}" for x in ("quality", "caustics"))
        did = ask(base, [{"tab": 2 if page == "custom" else 1}, {"set": [{row: "cusps"}]}, {"set": [{quality: "smooth"}]}, {"set": [{quality: "exact"}]},
                         {"set": [{quality: "smooth"}, {row: "none"}]}, {"set": [{quality: "exact"}]}, {"set": [{row: "folds"}]}])["did"]
        assert caustics(did, job)[2:] == [(True, True), (True, False), (True, True), (False, False), (False, False), (True, False)], (page, caustics(did, job))
    got = ask(base, [{"set": [{"output": "stack"}, {"stack_method": "point"}]}], [1])
    s = got["did"][1]["jobs"]["spec"]
    assert (s["output"], s["stack_method"], s["quality"]) == ("stack", "point", "exact"), s

    def rows(tab):
        return [(n["label"]["text"], [w["text"] for w in _widgets(n["field"]) if w["kind"] == "radio" and not w.get("hidden")]) for n in _nodes(tab["page"])
                if n.get("label") and n.get("field") and not n["label"].get("hidden") and not n["field"].get("hidden")]
    assert ("Quality", ["Exact cell averages", "Point values"]) in rows(got["tabs"][0]) and "Output prefix" not in dict(rows(got["tabs"][0])), rows(got["tabs"][0])
    got = ask(None, [{"set": [{"output": "grids"}]}], [1])                                     # (the app started anew)
    assert got["did"][0]["jobs"]["spec"]["output"] == "stack" and got["did"][1]["jobs"]["spec"]["quality"] == "fast", got["did"][1]["jobs"]["spec"]
    labels = [x for x, _ in rows(got["tabs"][0])]
    assert labels[labels.index("Output"):][:3] == ["Output", "Output prefix", "Quality"], labels

    windows = []
    for axis in "xyz":
        page = ask(base, [{"set": [{"slice": "new"}, {"normal_axis": axis}]}], [1])["tabs"][0]["page"]
        row = next(n["field"] for n in _nodes(page) if n.get("label", {}).get("text") == "Plane window (Mpc)")
        windows.append(f"normal to {axis}: {row['placeholder']} / {row['tip']}")
    did = ask(base, [{"set": [{"slice": "new"}]}, {"click": "map_options"}], [3])
    page = did["tabs"][0]["page"]
    sets = next(w for w in _widgets(page) if w["kind"] == "list")
    assert did["did"][2]["tab"] == 3 and sets["items"][sets["current"]]["text"] == "Hi-res slice maps", sets
    did = ask(base, [{"header": "More"}, {"header": "More"}, {"tab": 2}, {"header": "More"}])["did"]
    assert [d.get("open") for d in did] == [None, True, False, None, True], [d.get("open") for d in did]
    words.say("Grids: the plane window of each axis", windows)


def t_stop_check(tmp):
    """While Check memory runs its button is grey and keeps its name; Stop ends the check, and only that."""
    root = tmp / "stop check"
    file = mini_root(root)
    jobs = {"custom": {**rs.CustomSpec().to_dict(), "input_file": str(file), "grid": 32, "output_dir": str(tmp / "stop check out")}}
    did = app_tabs(jobs, [2], tmp, root=root, env=plain_env(TMP), do=[{"tab": 2}, {"check": True}, {"stop": True}, {"check": True}, {"wait": True}])["did"]
    before, during, after, _, done = did
    assert before["memory"]["enabled"] and not before["stop"]["enabled"], before["memory"]
    assert during["checking"] and not during["memory"]["enabled"] and during["stop"]["enabled"] and not during["run"]["enabled"], during
    assert during["memory"]["text"] == before["memory"]["text"] == "Check memory" and during["memory"]["tip"] != before["memory"]["tip"], during["memory"]
    assert not after["checking"] and after["memory"] == before["memory"] and not after["stop"]["enabled"], after
    assert done["status"].startswith("Memory check:"), done["status"]
    words.say("Check memory while it runs, and stopped", [during["memory"]["tip"], after["status"]])


def t_own_page(tmp):
    """The Grids tab with a file of one's own: the rows that a Grids job has too, those that its choices leave no use for, the
    box's size beside the length unit, and what is said of grids that are there and of a slower engine."""
    root, own = tab_root(tmp / "own page")
    snap, out = own / "mine.hdf5", own / "out"
    subprocess.run([str(LAMINA), "demo-snapshot", "--n", "32", "--out", str(snap)], check=True, capture_output=True)
    base = json.loads(json.dumps(tab_cases(root, own)[1][1]))
    base["custom"].update(input_file=str(snap), sample_points="", grid=64, output_dir=str(out), output_name="mine", after_steps=True)

    def ask(plan=False, **custom):
        jobs = {**base, "custom": {**base["custom"], **custom}}
        got = app_tabs(jobs, [2], tmp, env=plain_env(TMP), **({"plan": True} if plan else {}))
        return got["tabs"][0], got["tabs"][0]["panel"]["commands"].splitlines()

    def rows(tab):
        """The rows of the page that are there, their labels."""
        return [n["label"]["text"] for n in _nodes(tab["page"]) if n.get("label") and n.get("field")
                and not n["label"].get("hidden") and not n["field"].get("hidden")]
    tab, lines = ask()
    say_tab("Grids, own file: a 3D snapshot", tab)
    every, said = rows(tab), []
    assert len(lines) == 3 and shlex.split(lines[-1])[-4:] == ["run", "after", "ps", str(out / "mine")], lines
    for name, change in (("standard DTFE", {"estimator": "dtfe"}), ("an open box", {"periodic": False}), ("a window", {"window": [1, 5, 1, 5, 1, 5]}),
                         ("curved cells", {"elements": "quadratic"}), ("a sample points file", {"sample_points": str(own / "points.bin")})):
        now = rows(ask(**change)[0])
        said += [f"{name}: without {x}" for x in every if x not in now] + [f"{name}: with {x}" for x in now if x not in every]
    words.say("Grids, own file: the rows that a choice takes away or brings", said)
    said = []
    for name, change in (("in kpc", {"mpc_unit": 1000.0}), ("a wrong unit", {"mpc_unit": 0.001})):
        tab = ask(**change)[0]
        said += [f"{name}: {w['text']}" for w in _widgets(tab["page"]) if w["kind"] == "label" and w.get("text", "").startswith("box ")]
        said += [f"{name}: {c}" for c, _ in tab["panel"]["checks"] if "box" in c]
    lines = ask(keep_tess=True, mean_field_extra="potential", stream_twins="divergence", density_weighted="velocity")[1]
    for word, line in (("KEEP_TESSELLATION=1", 2), ("MEAN_FIELD_EXTRA=potential", 2), ("--ps-stream-twins divergence", 1), ("velocityRho_a", 1)):
        assert word in lines[line], (word, lines)
    # settings that the launcher saved: every average of the streams' own gradients, as it wrote them, until they are unticked
    assert "--ps-no-stream-average" in ask()[1][1]
    del base["custom"]["after_steps"]
    tab, lines = ask()
    assert "stream" not in lines[1] and len(lines) == 3, lines
    row = next(n["field"] for n in _nodes(tab["page"]) if n.get("label", {}).get("text") == "Stream-averaged derivatives")
    ticks = [w["checked"] for w in _widgets(row) if w["kind"] == "check"]
    assert ticks == [True] * 4, row
    assert "--ps-no-stream-average" in ask(stream_twins="")[1][1]
    base["custom"]["after_steps"] = True
    subprocess.run([str(LAMINA), "demo-snapshot", "--n", "64", "--out", str(own / "larger.hdf5")], check=True, capture_output=True)
    said += [f"cusps: {c}" for c, _ in ask(True, input_file=str(own / "larger.hdf5"), caustic_cusps=True)[0]["panel"]["checks"] if "ngine" in c]
    out.mkdir()
    (out / "mine.a_den").write_bytes(b"")
    said += [f"grids there: {c}" for c, _ in ask()[0]["panel"]["checks"]]
    words.say("Grids, own file: the box's size and the checks", said)


def t_folders(tmp):
    """The folders of the Settings window: every job made has them, one in the queue keeps its own; those an older version
    saved with each job are taken over, once; what opens the window, and where."""
    from PySide6.QtCore import QSettings
    root, own = tab_root(tmp)
    base = tab_cases(root, own)[1][1]
    base["spec"]["keep_tess"] = True
    a, b, c = (tmp / f"folder {x}" for x in "abc")
    for d in (a, b, c):
        d.mkdir(exist_ok=True)

    def made(folders, ini=None, jobs=base, **more):
        got = app_tabs(jobs, [1], tmp, folders=folders, env=plain_env(TMP), app_args=["--settings", str(ini)] if ini else [], **more)
        return got, got["tabs"][0]["panel"]["commands"], got["jobs"]
    kept = str(a / ".lamina-tessellation-cache")
    for folders, want in (({}, ("", "", None)), ({"scratch": str(a)}, (str(a), "", kept)),
                          ({"scratch": str(a), "tessellation": str(b)}, (str(a), "", str(b))),
                          ({"tessellation": str(b)}, ("", "", str(b)))):
        got, command, jobs = made(folders)
        for k in ("spec", "pipeline"):
            assert (jobs[k]["scratch_dir"], jobs[k]["tess_cache"], jobs[k].get("tess_folder")) == want, (folders, k, jobs[k])
        assert jobs["custom"]["scratch_dir"] == want[0] and not jobs["custom"]["tess_cache"], jobs["custom"]
        words_of = shlex.split(command, comments=True)
        assert (f"SCRATCH_DIR={want[0]}" in words_of) == bool(want[0]) and "TESSELLATION_CACHE" not in command, command
        assert (f"TESSELLATION_FOLDER={want[2]}" in words_of) == bool(want[2]), command
    jobs = made({"figures": str(c)})[2]
    assert jobs["plots"]["figures_root"] == jobs["pipeline"]["figures_root"] == str(c), jobs["plots"]
    assert made({})[2]["plots"]["figures_root"] not in ("", str(c))

    # an older version's settings: a folder with each job
    ini = tmp / "older.ini"
    old = json.loads(json.dumps(base))
    old["spec"]["scratch_dir"], old["pipeline"]["tess_cache"], old["plots"]["figures_root"] = str(a), str(b), str(c)
    s = QSettings(str(ini), QSettings.IniFormat)
    for k, d in old.items():
        s.setValue(k, json.dumps(d))
    s.sync()
    got = made(None, ini, None, enqueue=[1])[0]
    want = {"scratch": str(a), "tessellation": str(b), "figures": str(c)}
    assert got["folders"] == want, got["folders"]
    got = made({"scratch": str(b)}, ini, None, enqueue=[1])[0]                    # chosen in the window: the others cleared
    s = QSettings(str(ini), QSettings.IniFormat)
    queued = [e["spec"]["scratch_dir"] for e in json.loads(s.value("queue"))]
    assert queued == [str(a), str(b)], queued
    assert made(None, ini, None)[0]["folders"] == {"scratch": str(b), "tessellation": "", "figures": ""}

    for ask, want in (({"click": {"tab": 0, "button": "settings"}}, [0, "data_folder"]), ({"act": ["grids", "scratch"]}, [0, "scratch_folder"]),
                      ({"act": ["grids", "choose_root"]}, [0, "data_folder"]), ({"act": ["grids", "build"]}, [1, ""])):
        assert made({}, **ask)[0]["settings_opened"] == [want], ask


def t_first_start(tmp):
    """Without a simulation in the data folder the app opens on Data, each job tab says only what stands in the way and shows no
    size, time or count; the last tab otherwise. The three windows that make or fetch a simulation open from the Data tab."""
    from PySide6.QtCore import QSettings
    root, _ = tab_root(tmp)
    none = tmp / "no simulation"
    none.mkdir(exist_ok=True)

    def ask(folder, last="", **more):
        ini = tmp / "first start.ini"
        ini.unlink(missing_ok=True)
        s = QSettings(str(ini), QSettings.IniFormat)
        for k, v in (("data_root", str(folder)), ("tab_name", last)):
            if v:
                s.setValue(k, v)
        s.sync()
        return app_tabs(None, [0, 1, 3], tmp, env=plain_env(TMP), app_args=["--settings", str(ini)], **more)
    for folder, last, want in ((none, "", 0), (none, "grids", 0), (none, "plots", 0), (none, "custom", 2), (none, "explore", 4),
                               (tmp / "gone", "pipeline", 0), (root, "pipeline", 1), (root, "", 1), (root, "plots", 3), (root, "data", 0)):
        got = ask(folder, last)
        assert got["first_tab"] == want, (folder, last, got["first_tab"])
        if last == "grids" or folder == tmp / "gone":
            for t in got["tabs"]:
                p = t["panel"]
                assert len(p["checks"]) == 1 and not p["estimate"] and not p["run"]["enabled"], (t["tab"], p["checks"], p["estimate"])
            words.say("no simulation yet" if folder == none else "the data folder is gone",
                      [f"{TABS[t['tab']]}: {t['panel']['checks'][0][0]}" for t in got["tabs"]])
    grids = ask(root)["tabs"][1]["panel"]
    assert not grids["estimate"], grids["estimate"]                    # (no snapshot ticked)
    for button, title in (("new_simulation", "New simulation"), ("zoom_simulation", "Zoom in on a cluster"), ("quijote_box", "Quijote box")):
        got = ask(root, click={"tab": 0, "button": button})["windows"]
        assert got == [title], (button, got)


def t_check(qa, A, tmp):
    """Check memory of a file of one's own, on the Grids tab and with a new hi-res slice (the real programs' --auto-tune-report, at a fixed
    memory budget): the records kept, the Pipeline plan, the commands and whether the job may start after it."""
    bad = []
    old = os.environ.get("LAMINA_MEM_BUDGET_GB")
    os.environ["LAMINA_FREE_GB"] = "1000"          # (what other programs hold now is no part of this check)
    try:
        for name, jobs, tab, budget in check_cases(tmp):
            os.environ["LAMINA_MEM_BUDGET_GB"] = budget
            jobs, folders = _job_reports.as_the_tabs(jobs)
            want = python_tabs(qa, A, jobs, [tab], check=tab)
            mine, at = in_the_app(jobs, tab)
            got = app_tabs(mine, [at], tmp, check=at, folders=folders)
            gc = {k: got["check"][k] for k in want["check"]}
            gc["results"] = {_job_reports.memory_key(k): {json.dumps(json.loads(kk)): vv for kk, vv in v.items()} for k, v in
                             gc["results"].items()}
            for k in gc:
                try:
                    _job_reports.same(gc[k], want["check"][k], k)
                except AssertionError as e:
                    bad.append((name, *e.args[0]))
            bad += differ(got, want, name, ("pipeline",) if tab == PIPELINE else ("spec", "plots", "data", "custom"))
            # (the app also keeps the size that the plan was made for)
            assert got["jobs"]["pipeline"].get("plan_nu") == (8192 if tab == PIPELINE else None), name
    finally:
        del os.environ["LAMINA_FREE_GB"]
        if old is None:
            os.environ.pop("LAMINA_MEM_BUDGET_GB", None)
        else:
            os.environ["LAMINA_MEM_BUDGET_GB"] = old
    assert not bad, f"{len(bad)} differences (C++, Python): " + "\n".join(repr(b)[:600] for b in bad[:24])


def t_check_words(tmp):
    """... and what it says: the status line, the log of a pass that fails, the tab's checks."""
    for name, jobs, tab, budget in check_cases(tmp):
        jobs, tab = in_the_app(jobs, tab)
        got = app_tabs(jobs, [tab], tmp, check=tab, env=plain_env(TMP, LAMINA_MEM_BUDGET_GB=budget))
        c, p = got["check"], got["tabs"][0]["panel"]
        said = [f"status: {c['status']}", *(f"log: {x}" for x in c["log"].splitlines()), *(f"check: {x}" for x, _ in p["checks"]),
                f"estimate: {p['estimate']}"]
        words.say(f"Check memory: {name}", [NUMBER.sub("#", words.norm(x)) for x in said])       # (the programs' numbers: t_check)


def t_check_sizes(tmp):
    """Check memory of a new hi-res slice that is too large: with 'Largest size that fits' the size that each snapshot gets, never
    more than asked for; without it, how many do not fit. The larger sizes that were tried do not count."""
    if not (REPO / "PS-DTFE").is_file():
        raise Skip("./PS-DTFE is not built")
    root = tmp / "sizes"
    mini_root(root)
    env = {**os.environ, "LAMINA_REPO": str(REPO), "LAMINA_DEVICES": "cpu", "LAMINA_FREE_GB": "1000", "LAMINA_MEM_BUDGET_GB": "3"}
    mem = {}

    def ask(**rows):
        jobs = in_the_app({"pipeline": {"data_root": str(root), "sims": ["MINI"], "grid": 16, "render": False, **rows}}, PIPELINE, [99])[0]
        got = app_tabs({**jobs, "mem_results": mem}, [1], tmp, check=1, env=env)["check"]
        mem.update(got["results"])
        return got["status"], got["plan"]["MINI"]["099"], len(next(iter(got["results"].values())))
    status, size, tried = ask(nu=8192, adaptive=True)
    assert size < 8192 and tried > 1 and status == f"Memory check: 1 fits at {size}²", (status, size, tried)
    assert ask(nu=8192, adaptive=False)[0] == "Memory check: 1 does not fit"
    status, less, _ = ask(nu=size // 2, adaptive=True)              # (the larger one fits too, but is not asked for)
    assert (status, less) == ("Memory check: all fit", size // 2), (status, less)


NUMBER = re.compile(r"\d+(?:\.\d+)?")


def mini_root(root):
    """A data folder with one small simulation, MINI, of one snapshot; its merged file."""
    file = root / "MINI" / "snapdir_099" / "combined_099.hdf5"
    file.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(REPO / "lamina"), "demo-snapshot", "--n", "8", "--out", str(file)], check=True, capture_output=True)
    return file


def run_job(kind, spec, env=None):
    """A job's command, run."""
    env = env or plain_env(TMP)
    job = json.loads(subprocess.run([str(REPO / "lamina"), "job", kind], input=json.dumps(spec), capture_output=True, text=True,
                                    env=env, check=True).stdout)[0]["command"]
    ran = subprocess.run(job["argv"], env={**env, **job["env"]}, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout[-2000:]


def t_pipeline_done(tmp):
    """The Pipeline tab on a simulation that the pipeline has finished: nothing to compute or check, and Run stays on with the
    largest size that fits; other settings count its snapshot again, as the pipeline then does. While the pipeline is asked
    the tab says so and can be used; without an answer it does not say that nothing is to compute."""
    root = tmp / "done"
    mini_root(root)
    pipe = {"data_root": str(root), "sims": ["MINI"], "nu": 1024, "grid": 16, "render": False}
    run_job("pipeline", pipe)
    said = []
    cases = [({"adaptive": True}, 1, True), ({"adaptive": True, "grid": 32}, None, False)]
    cases += [(change, None, True) for change in ({"grid": 32}, {"start_over": True}, {"fields": ["density_a", "dispersion_a"]})]
    for change, checked, may_run in cases:
        got = app_tabs(in_the_app({"pipeline": {**pipe, **change}}, PIPELINE, [99])[0], [1], tmp, check=checked, env=plain_env(TMP))
        panel = got["tabs"][0]["panel"]
        assert panel["run"]["enabled"] == may_run, (change, panel)
        said.append(f"{json.dumps(change)}: {panel['estimate'].split('   ·   ')[-1]}" + (f" / {got['check']['status']}" if checked else ""))
    words.say("Grids, a new hi-res slice of a finished simulation, other settings", said)
    for sim in ("MINJ", "MINK"):                            # (particle files that cannot be read: no memory is known)
        for n in ("050", "099"):
            (root / sim / f"snapdir_{n}").mkdir(parents=True)
            (root / sim / f"snapdir_{n}" / f"combined_{n}.hdf5").write_bytes(b"x")
    for sims in (["MINJ"], ["MINJ", "MINK"]):
        got = app_tabs(in_the_app({"pipeline": {**pipe, "sims": sims}}, PIPELINE, [50, 99])[0], [1], tmp, plan=True, env=plain_env(TMP))
        words.say(f"Grids, a new hi-res slice of {' and '.join(sims)}, of which no memory is known", [text for text, _ in got["tabs"][0]["panel"]["checks"]])
    if sys.platform == "win32":                             # (the lamina of these is a shell script)
        return
    asked, said = tmp / "lamina that is asked", []
    for name, script, change, may_run in (("an answer after 2 s", "sleep 2", {}, [True, True]),
                                          ("an answer after 2 s", "sleep 2", {"adaptive": True, "grid": 32}, [False, False]),
                                          ("no answer", "sleep 1; exit 1", {}, [True, True]), ("no answer", "sleep 1; exit 1", {"adaptive": True}, [False, False])):
        asked.write_text(f'#!/bin/bash\nif [ "$1 $2" = "run pipeline" ]; then {script}; fi\nexec "{REPO / "lamina"}" "$@"\n')
        asked.chmod(0o755)
        got = app_tabs(in_the_app({"pipeline": {**pipe, **change}}, PIPELINE, [99])[0], [], tmp, counting=True,
                       env=plain_env(TMP, LAMINA_BIN=asked))["counting"]
        assert [state["run"] for state in got] == may_run, (script, change, got)
        for when, state in zip(("at once", "after it"), got, strict=True):
            said += [f"{name}, {json.dumps(change)}, {when}: {state['estimate'].split('   ·   ')[-1]}", *(f"  check: {x}" for x in state["checks"])]
    words.say("Grids, a new hi-res slice: while the snapshots are counted, and after it", said)


def t_grids_done(tmp):
    """The Grids tab with a snapshot that is up to date: it counts for nothing, in the disk space, the time and the checks,
    unless the job starts over; while the driver is asked, and without an answer from it, no number is said."""
    root = tmp / "grids done"
    file = mini_root(root)
    other = root / "MINI" / "snapdir_050" / "combined_050.hdf5"
    other.parent.mkdir()
    shutil.copy(file, other)
    env = plain_env(TMP, LAMINA_CACHE_DIR=tmp / "grids done times")
    spec = {"data_root": str(root), "sim": "MINI", "snapshots": [99], "grid": 16, "fields": ["density_a"], "keep_tess": False}
    run_job("grids", spec, env)
    log = file.with_name("ps_output.runlog").read_text()       # (so small a run can say 0 s: another one that took 7 s)
    said = re.search(r"total wall time +: (.*)", log)
    other.with_name("other.runlog").write_text(log[:said.start(1)] + "7s" + log[said.end(1):].replace("snapdir_099/ps_output", "snapdir_050/other"))

    def panel(env=env, **change):
        return app_tabs({"spec": {**spec, **change}}, [1], tmp, root=root, env=env, plan=True)["tabs"][0]["panel"]

    def parts(p):
        return {re.sub(r"\d[\d.,]*\d|\d", "N", x): x for x in p["estimate"].split("   ·   ")}
    both, one, none, again = (parts(panel(**c)) for c in ({"snapshots": [50, 99]}, {"snapshots": [50]}, {}, {"start_over": True}))
    size = "≈ < N GB to write, N GB free"
    assert size in both and size in one and size in again and size not in none, (both, one, none, again)
    assert [any(x[0] in "≈~" and x.endswith(("s", "rough")) for x in e.values()) for e in (both, one, none, again)] == [True, True, False, True], (both, none)
    assert not any("per snapshot" in x for x in both.values()), both            # (the time of the one it computes)
    words.say("Grids: snapshots 50 and 99, of which 99 is up to date", [*both.values()][-1:] + [*none.values()][-1:] + [*again.values()][-1:])
    full = {**env, "LAMINA_FREE_DISK_GB": "0.00001"}
    for change, may_run in (({}, True), ({"start_over": True}, False), ({"grid": 24}, False), ({"snapshots": [50, 99]}, False)):
        p = panel(full, **change)
        assert p["run"]["enabled"] == may_run and any("disk" in c[0] for c in p["checks"]) != may_run, (change, p)
    if sys.platform == "win32":                             # (the lamina of these is a shell script)
        return
    asked, said = tmp / "lamina that is asked", []
    for name, script in (("an answer after 2 s", "sleep 2"), ("no answer", "sleep 1; exit 1")):
        asked.write_text(f'#!/bin/bash\nif [ "$DRY_RUN $AUTO_TUNE_REPORT" = "1 " ]; then {script}; fi\nexec "{REPO / "lamina"}" "$@"\n')
        asked.chmod(0o755)
        got = app_tabs({"spec": spec}, [], tmp, counting=1, env={**env, "LAMINA_BIN": str(asked)})["counting"]
        assert [state["run"] for state in got] == [True, True], (script, got)
        said += [f"{name}, {when}: {state['estimate'].split('   ·   ')[-1]}" for when, state in zip(("at once", "after it"), got, strict=True)]
    words.say("Grids: while the snapshots are counted, and after it", said)


def t_slice_shape(tmp):
    """The hi-res slice in the Grids tab's estimate: the pixels, planes and sub-samples it was made with, of a file without its
    .json the points."""
    root = tmp / "slice shape"
    file = mini_root(root)
    said = []
    for name, options in (("a square", "--nu 32"), ("planes", "--nu 32 --planes 16 --thickness 2"), ("sub-samples", "--nu 32 --supersample 2"),
                          ("a window", "--nu 32 --plane-window 0 4 0 2"), ("no .json", "--nu 64")):
        plane = root / "MINI" / f"pointeval_plane_z{len(said)}"
        subprocess.run([str(LAMINA), "plane", "--combined", str(file), *options.split(), "-o", str(plane)], check=True, capture_output=True)
        if name == "no .json":
            Path(f"{plane}.json").unlink()
        p = app_tabs({"spec": {"data_root": str(root), "sim": "MINI", "snapshots": [99], "grid": 16, "slice_plane": f"{plane}.bin"}}, [1], tmp,
                     env=plain_env(TMP))["tabs"][0]["panel"]
        said.append(f"{name}: {p['estimate'].split('   ·   ')[0]}")
    words.say("Grids: the hi-res slice", said)


def t_no_positions(tmp):
    """Snapshots without their particles' initial positions: Run waits for them, Add to queue does not (a job queued before it
    can download them)."""
    import h5py
    root = tmp / "no positions"
    with h5py.File(mini_root(root), "r+") as f:
        del f["PartType1/InitialCoordinates"]
    jobs = {"spec": {"data_root": str(root), "sim": "MINI", "snapshots": [99], "grid": 16},
            "pipeline": {"data_root": str(root), "sims": ["MINI"], "nu": 1024, "grid": 16}}
    said = []
    for name, tab in ("Grids", 1), ("Grids, a new hi-res slice", PIPELINE):
        panel = app_tabs(in_the_app(jobs, tab, [99])[0], [1], tmp, env=plain_env(TMP))["tabs"][0]["panel"]
        said += [f"{name}: {text}" for text, _ in panel["checks"]]
        assert not panel["run"]["enabled"] and panel["queue"]["enabled"], (name, panel)
    words.say("snapshots without initial positions: the checks", said)
    jobs["spec"]["snapshots"] = []
    panel = app_tabs(jobs, [1], tmp, env=plain_env(TMP))["tabs"][0]["panel"]    # (any other error stops both)
    assert not panel["run"]["enabled"] and not panel["queue"]["enabled"], panel


def t_links(tmp):
    """The link in a check line: the words that have it, and the place it opens with the row or the tick that the line is about.
    Nothing starts; the line's own text stays as it is."""
    import h5py
    said = []

    def follow(name, jobs, tab, link, snaps=(4, 33, 99), **env):
        mine, at = in_the_app(jobs, tab, snaps)
        got = app_tabs(mine, [0, 1, 3], tmp, env=plain_env(TMP, **env), follow={"tab": at, "link": link})
        *lines, after = got["links"]
        said.extend(f"{name}: {text}" + (f"   [{words}] > {to}" if to else "") for text, words, to in lines)
        assert after["clicked"] == bool(link) and not after["running"], (name, lines, after)
        return got, after
    root, own = tab_root(tmp)
    jobs = tab_cases(root, own)[1][1]
    got, after = follow("Data", jobs, 0, "enter it in Settings")
    assert got["settings_opened"] == [[2, ""]], got["settings_opened"]
    got, after = follow("Grids", {**jobs, "spec": {**jobs["spec"], "data_root": ""}}, 1, "choose one in Settings")
    assert got["settings_opened"] == [[0, "data_folder"]], got["settings_opened"]
    plots = {**jobs["plots"], "snapshots": [33, 99], "sets": ["fields"]}
    got, after = follow("Plots", {**jobs, "plots": plots}, 4, "run it")
    assert after["tab"] == 1 and got["jobs"]["spec"]["snapshots"] == [99] and got["jobs"]["spec"]["estimator"] == "ps", (after, got["jobs"]["spec"])
    def of_figures(name, link, sets, spec, **more):           # (grids of another kind chosen: the link's own are)
        got, after = follow(name, {**jobs, "spec": {**jobs["spec"], **spec}, "plots": {**plots, "sets": sets, **more}}, 4, link)
        now = got["jobs"]["spec"]
        assert after["tab"] == 1 and now["output"] == "grids", (after, now)
        return after, {k: now[k] for k in ("snapshots", "estimator", "output_prefix", "quality", "caustics")}
    there = {"snapshots": [99], "estimator": "ps", "output_prefix": "ps_output", "quality": "exact", "caustics": False}
    dtfe, smooth, stack = {"estimator": "dtfe"}, {"quality": "smooth", "slice_plane": ""}, {"output": "stack", "caustics": False}
    _, now = of_figures("Plots, another prefix", "run", ["fields"], {**dtfe, "caustics": False}, prefix="ps_big")
    assert now == {**there, "snapshots": [33, 99], "output_prefix": "ps_big"}, now
    after, now = of_figures("Plots, caustics", "with caustics", ["skeleton"], stack)
    assert now == {**there, "snapshots": [33, 99], "caustics": True}, now
    for name, spec in (("after Smooth", smooth), ("after a slice stack", stack)):
        after, now = of_figures(f"Plots, {name}", "hi-res", ["pointeval"], {**spec, "caustics": False})
        assert after["focus"] == "QComboBox" and now == {**there, "snapshots": [33]}, (after, now)
    several = {**jobs["pipeline"], "render": True}
    got, after = follow("Several simulations", {**jobs, "pipeline": several, "plots": {**plots, "options": {"pointeval": {"fields": "none"}}}}, 3, "Plots tab")
    assert after["tab"] == 3, after
    mini = tmp / "links"
    with h5py.File(mini_root(mini), "r+") as f:
        del f["PartType1/InitialCoordinates"]
    spec = {"data_root": str(mini), "sim": "MINI", "snapshots": [99], "grid": 16}
    got, after = follow("Grids", {"spec": spec, "data": {"data_root": str(mini), "sim": "MINI", "download_groupcats": True}}, 1, "ownload the initial", [99])
    data = got["jobs"]["data"]
    assert after["tab"] == 0 and data["sim"] == "MINI" and data["download_ics"] and data["convert_ics"] and not data["download_groupcats"], (after, data)
    double = plain_repo(TMP) / "PS-DTFE-double"
    double.rename(kept := double.with_name("kept"))
    try:
        got, after = follow("Grids", {**jobs, "spec": {**jobs["spec"], "advanced": {"precision": "double"}}}, 1, "open Settings")
    finally:
        kept.rename(double)
    assert got["settings_opened"] == [[1, ""]], got["settings_opened"]
    (own / "snap.a_den").write_bytes(b"")
    custom = {**jobs["custom"], "output_dir": str(own), "estimator": "dtfe"}
    got, after = follow("Own file", {**jobs, "custom": custom}, 2, "overwrites it")
    assert after["tab"] == 2 and after["focus"] == "QLineEdit", after
    follow("Grids, standard DTFE", tab_cases(root, own)[2][1], 1, "")          # (nothing to do elsewhere: no link)
    words.say("the links of the check lines", said)


RUN_HEAD = """Build: {binary} 3d90216 (built 2026-12-14T21:05:07Z)
RUNNING: {cmd}
  run mode            : {mode} (--run-mode {mode}, the default; ...)
  grid deposit        : {avg}
  avg sub-samples (nSub) : {nsub}
  velocity gradient   : {grad}
  PS deposit          : {dev}
  total wall time     : 1h 12m 3.5s
"""


def t_expected_time(tmp):
    """The expected time on the run pages: the median of the last three whole runs with these settings, engine and
    computer. A resumed run, one that took its tessellations from the cache and one of other fields do not count, and
    runs whose log names no engine only while there is no other. The steps after the grids and a new tessellation come
    from the times lamina kept; another size's time is rough; no run, no time."""
    tmp = tmp / "times"
    store = tmp / "cache" / "run-times.jsonl"
    store.parent.mkdir(parents=True, exist_ok=True)
    env = plain_env(TMP, LAMINA_CACHE_DIR=store.parent)
    root, own = tab_root(tmp)
    sim = root / "TNG50" / "TNG50-3-Dark"
    jobs = json.loads(json.dumps(tab_cases(root, own)[1][1]))
    jobs["spec"].update(slice_plane="", fields=["density_a", "velocity_a"], grid=512, keep_tess=True)
    cached = "  >>> Time: 0.1 sec. (tessellation load (--tessellation-cache hit))\n"
    resumed = "PS-DTFE checkpoint: --resume: 11 of 27 partitions are already in the checkpoint 'x'; computing the other 16\n"

    def log(name, fields, wall, line="", when=0, grid=512, folder=None, source=None, more=""):
        f = (folder or sim / "snapdir_033") / f"{name}.runlog"
        f.write_text(RUN_HEAD.format(
            binary="PS-DTFE", mode="balanced", avg="EXACT tetrahedron-cell intersection moments (...)", nsub=1,
            grad="from EXACT FACE sums", dev="CPU", cmd=f"./PS-DTFE {source or sim / 'snapdir_033/combined_033.hdf5'} "
            f"{f.with_suffix('')} --grid {grid} --field {fields} --exact --ps-vertex-mass{more}")
            .replace("  total wall time     : 1h 12m 3.5s\n", f"{line}  total wall time     : {wall}\n"))
        os.utime(f, (1.7e9 + when, 1.7e9 + when))
    lines = []

    def said(what, *want, rough=False, tab=1, **spec):
        """The time on a page as numbers, whatever its words ('~': a rough one); none wanted: none said."""
        d = json.loads(json.dumps(jobs))
        d["spec"].update(spec)
        d, at = in_the_app(d, tab)
        est = app_tabs(d, [at], tmp, root=root, env=env)["tabs"][0]["panel"]["estimate"]
        got = [p for p in est.split("   ·   ") if p[0] in "≈~" and " GB" not in p]
        assert [[float(x) for x in NUMBER.findall(p)] for p in got] == [list(want)] * bool(want), (what, got, want)
        assert [p[0] == "~" for p in got] == [rough] * bool(want), (what, got)
        lines.extend(f"{what}: {p}" for p in got)
    log("whole", "velocity_a density_a", "1h 0m 0s")
    log("resumed", "density_a velocity_a", "2m 0s", resumed)
    log("cached", "density_a velocity_a", "4m 0s", cached)
    log("fewer", "density_a", "6m 0s")
    said("two snapshots, after an older engine's run", 60, 2, rough=True)       # (min, h; the steps after it were not timed)
    export_window(jobs, tmp, root, env)
    # the runs of an engine that names itself, on this computer
    grid = tmp / "g.a_den"
    grid.write_bytes(array.array("f", [1 + (7 * k * k % 97) / 97 for k in range(16 ** 3)]).tobytes())
    subprocess.run([str(REPO / "lamina"), "critical", str(tmp / "g"), "--smooth-cells", "2", "--box", "16"], check=True,
                   capture_output=True, env=env)
    here = json.loads(store.read_text().splitlines()[-1])
    assert here["kind"] == "critical points" and here["cells"] == 16 ** 3, here

    def machine(name):
        return f"  engine            : flat Delaunay, shared faces, CPU\n  machine           : {name}\n"
    for k, (wall, name) in enumerate([("40m 0s", here["machine"]), ("3m 0s", here["machine"]), ("5m 0s", here["machine"]),
                                      ("4m 0s", here["machine"]), ("1m 0s", "Another Chip, 512 cores, 7 GB")]):
        log(f"new{k}", "density_a velocity_a", wall, machine(name), when=k + 1)
    with open(store, "a") as f:
        for kind, like, cells, sec in (
                ("after grids", "ps: mean-field grids, coarse copies, fast-read copies, voids", 512 ** 3, 60),
                ("tessellation", "ps", 0, 120)):
            f.write(json.dumps({**here, "kind": kind, "like": like, "cells": cells, "seconds": sec, "fields": [],
                                "what": "TNG50-3-Dark", "particles": 540 ** 3 if kind == "tessellation" else 0}) + "\n")
    # a run in partitions writes the tessellation it keeps itself; the server writes the one of a run in one partition after it
    said("two snapshots", 5, 10)                                                # 2 (4 + 1) min
    # a run that made the copies of its grids itself leaves less to the steps after it: such a time counts over the older ones
    older = store.read_text()
    for like, minutes in (("ps: mean-field grids, voids", 3), ("ps: mean-field grids, their coarse copies, voids", 5)):
        store.write_text(older + json.dumps({**here, "kind": "after grids", "like": like, "cells": 512 ** 3, "seconds": 60 * minutes, "fields": [], "particles": 0,
                                             "what": "TNG50-3-Dark"}) + "\n")
        said(f"two snapshots, after steps '{like}'", 4 + minutes, 2 * (4 + minutes))
    store.write_text(older)
    log("whole box", "density_a velocity_a", "4m 0s", machine(here["machine"]), when=6, more=" --partition 1 1 1")
    whole = {"advanced": {"partition": 1}}
    said("two snapshots in one partition", 7, 14, **whole)                       # 2 (4 + 1 + 2) min: no tessellation is there
    snap33 = sim / "snapdir_033" / "combined_033.hdf5"
    desc = (f"format=3\ninput={os.path.realpath(snap33)} {snap33.stat().st_size}:{int(snap33.stat().st_mtime)}\nperiodic=1\npartition=0 \n"
            "region=box 0,40,0,40,0,40,").encode()
    kept = snap33.parent / ".lamina-tessellation-cache" / "tess_whole.tess"
    kept.parent.mkdir(exist_ok=True)
    kept.write_bytes(b"DTFETESS" + struct.pack("<I", len(desc)) + desc + b"DTFECHK1" + bytes(64))
    said("two snapshots in one partition, the tessellation of one there", 6, 12, **whole)
    said("one snapshot", 5, snapshots=[33])
    said("two snapshots in one partition, their tessellations not kept", 5, 10, keep_tess=False, **whole)
    said("one snapshot of another size", 26, rough=True, snapshots=[33], grid=1024)                      # 4.5 x 4 + 8 x 1 min
    # a run made in another way says nothing of the others: of another split, with a tessellation cache, a smaller one by
    # another engine
    other = machine(here["machine"]).replace("flat Delaunay, shared faces", "CGAL Delaunay, cell by cell")
    log("usual", "density_a velocity_a", "10m 0s", machine(here["machine"]), when=10, grid=256)
    log("least", "density_a velocity_a", "1m 0s", other, when=11, grid=128, more=" --partition 1 1 1")
    said("256\u00b3, after a smaller run in one partition", 10, rough=True, snapshots=[33], grid=256)
    log("small", "density_a velocity_a", "1m 0s", other, when=12, grid=128)
    log("one", "density_a velocity_a", "30m 0s", other, when=13, grid=256, more=" --partition 1 1 1")
    log("cache", "density_a velocity_a", "50m 0s", other, when=14, grid=256, more=f" --tessellation-cache {tmp}")
    said("256\u00b3, after others with other Advanced settings", 10, rough=True, snapshots=[33], grid=256)
    said("256\u00b3 in one partition", 30, rough=True, snapshots=[33], grid=256, advanced={"partition": 1})
    said("no run of this quality", quality="fast")
    said("no run of this machine use", run_mode="gentle")
    # a slice stack, one's own file and a new hi-res slice the same way
    line = {**here, "kind": "stack", "like": "one sweep, balanced", "what": "TNG50-3-Dark", "fields": ["density"],
            "particles": 540 ** 3, "cells": 1024 ** 3, "seconds": 1500}
    with open(store, "a") as f:
        f.write(json.dumps(line) + "\n")
    env["LAMINA_MEM_BUDGET_GB"] = "64"                                            # (room for the stack in one run)
    said("a slice stack", 25, output="stack", stack_method="exact", stack_fields=["density"], snapshots=[33], grid=1024)
    # a new hi-res slice: runs that evaluate one too (512 x 512 points beside a 512^3 grid)
    jobs["pipeline"].update(grid=512, nu=512, planes=1, supersample=1, fields=["density_a", "velocity_a"])
    said("with a new hi-res slice, no run with one", tab=PIPELINE)
    log("pipe", "density_a velocity_a --sample-points p.bin", "9m 0s",
        "Evaluating at 262144 sample points from 'p.bin'\n" + machine(here["machine"]), when=9)
    said("with a new hi-res slice", 10, 30, tab=PIPELINE)                                              # 3 (9 + 1) min
    # one's own file: its particles (4096, in the file) and cells against those of the runs
    snap = own / "mine.hdf5"
    subprocess.run([str(REPO / "lamina"), "demo-snapshot", "--n", "16", "--out", str(snap)], check=True, capture_output=True)
    jobs["custom"].update(input_file=str(snap), sample_points="", grid=512, fields=["density_a"], extra_args="")
    said("one's own file, no run like it", tab=2)
    log("mine", "density_a", "7m 0s", "Reading 4096 particle data from the input file\n" + machine(here["machine"]), when=9, source=snap)
    said("one's own file", 7, tab=2)
    words.say("the expected time", lines)


def t_expected_time_extra(tmp):
    """Standard DTFE with an extra mean-field grid: the time of its own run, not of one without that grid."""
    env = plain_env(TMP, LAMINA_CACHE_DIR=tmp / "extra times")
    root = tmp / "times" / "small"
    mini_root(root)
    spec = {"data_root": str(root), "sim": "MINI", "snapshots": [99], "grid": 16, "estimator": "dtfe"}
    for extra in ("", "momentum"):
        run_job("grids", {**spec, "mean_field_extra": extra, "start_over": True}, env)
        log = root / "MINI" / "snapdir_099" / "output.runlog"
        text = log.read_text()
        said = re.search(r"total wall time +: (.*)", text)
        log.write_text(text[:said.start(1)] + "7s" + text[said.end(1):])       # (so small a run can say 0s)
        got = app_tabs({"spec": {**spec, "mean_field_extra": "momentum", "start_over": True}}, [1], tmp, root=root, env=env)["tabs"][0]["panel"]["estimate"]
        assert sum(p[0] in "≈~" and " GB" not in p for p in got.split("   ·   ")) == bool(extra), (extra, got)


def t_stack_advanced(tmp):
    """A slice stack made in one run has one tessellation at a time: the row is grey and says so, a number loaded into it is
    not passed; the runs of a few slices (the velocity too) take it."""
    tmp = tmp / "stack row"
    tmp.mkdir(exist_ok=True)
    root, own = tab_root(tmp)
    jobs = json.loads(json.dumps(tab_cases(root, own)[1][1]))
    jobs["spec"].update(slice_plane="", grid=256, output="stack", stack_method="exact", stack_fields=["density"], snapshots=[33])
    said = []
    for advanced, fields, want in (({}, ["density"], (False, False)), ({"max_concurrent": 4}, ["density"], (True, False)),
                                   ({"max_concurrent": 4}, ["density", "velocity"], (True, True))):
        jobs["spec"].update(advanced=advanced, stack_fields=fields)
        tab = app_tabs(jobs, [1], tmp, root=root, env=plain_env(TMP, LAMINA_MEM_BUDGET_GB="64"))["tabs"][0]
        rows = [x for x in _nodes(tab["page"]) if x.get("label", {}).get("text") == "Tessellations at once"]
        assert len(rows) == 1, rows
        note = rows[0]["field"]["layout"][1]
        assert (note["enabled"], "--max-concurrent" in tab["panel"]["commands"]) == want, (advanced, note)
        said.append(f"{json.dumps(advanced)}, {' and '.join(fields)}: {note['text']}")
    words.say("More, a slice stack: the row Tessellations at once", said)


def memory_key(spec):
    """The launcher's key of a memory check, with what the app alone keeps in it: a run that keeps its tessellation."""
    key = json.loads(rs.RunSpec.from_dict(spec).memory_key())
    return json.dumps({**key, "keep_tess": True} if spec.get("keep_tess") else key, sort_keys=True)


def export_window(jobs, tmp, root, env):
    """File > Export Commands… of that job: a SLURM job asks 1.25 times the checked memory and twice the expected time, plain
    values where nothing is known; what was typed last comes back for that kind of job, and nothing else."""
    kept = tmp / "export.ini"
    kept.unlink(missing_ok=True)
    jobs = json.loads(json.dumps(jobs))
    jobs["spec"]["snapshots"] = [4, 33, 99]
    jobs["mem_results"] = {memory_key(jobs["spec"]): {"a": {"predicted_gb": 70.0}, "b": {"predicted_gb": 100.0}}}

    def window(tab, **typed):
        mine, at = in_the_app(jobs, tab)
        return app_tabs(mine, [], tmp, root=root, env=env, export={"tab": at, "settings": str(kept), "set": typed})["export"]
    plain = {"time": "24:00:00", "mem": "64G", "partition": "regular", "mail": "", "cpus": 16, "as": "Bash script"}
    needs = dict(plain, name="TNG50-3-Dark-512", time="06:00:00", mem="125G")
    first = window(1, **{"as": "SLURM job", "mem": "200G", "partition": "genoa", "cpus": "32", "name": "mine"})
    assert first["start"] == needs, first["start"]
    words.say("Export commands, a SLURM job filled in", first["window"])
    assert first["slurm"] == {"job_name": "mine", "cpus": 32, "time": "06:00:00", "mem": "200G", "partition": "genoa", "mail": ""}, first
    typed = {"as": "SLURM job", "partition": "genoa", "cpus": 32}
    jobs["mem_results"], jobs["spec"]["snapshots"] = {}, [33]
    again = window(1, mem="64G")                                    # (typed back to where it starts: nothing kept of it)
    assert again["start"] == dict(needs, time="02:00:00", mem="200G", **typed), again["start"]
    assert window(1, time="00:30:00", mem="1T")["start"] == dict(needs, time="02:00:00", mem="64G", **typed)
    big = {memory_key(jobs["spec"]): {"a": {"predicted_gb": 2000.0}}}
    for found, mem in (({}, "1T"), (big, "2500G")):                 # (a limit below what this job needs is not taken over)
        jobs["mem_results"] = found
        assert window(1)["start"] == dict(needs, time="02:00:00", mem=mem, **typed), mem
    jobs["mem_results"] = {}
    other = window(PIPELINE)
    assert {k: other["start"][k] for k in plain} == plain and other["slurm"] is None, other["start"]
    jobs["spec"]["output"] = "stack"
    assert window(1, **{"as": "SLURM job"})["start"] == dict(plain, name="TNG50-3-Dark-512")
    back = window(1, **{"as": "Bash script"})                       # (the window gets smaller with the rows that go)
    assert back["start"]["as"] == "SLURM job" and back["slurm"] is None and back["spare"] == 0, (back["start"], back["spare"])


def load_cases(tmp):
    """Runs to load: TNG runs' options into the Grids tab (Exact, a sampled run whose count Sampled does not take,
    standard DTFE), a custom run's sidecar with its Advanced settings into the Custom tab, the tab's own overrides dropped or
    replaced, and the refusals (no command, an older log, no sidecar)."""
    root, own = tab_root(tmp)
    sim = root / "TNG50" / "TNG50-3-Dark"
    logs = {}

    def run(name, folder, text):
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        logs[name + str(folder)] = str(p)
        return str(p)
    exact = run("ps_output.runlog", sim / "snapdir_033", RUN_HEAD.format(
        binary="PS-DTFE", mode="gentle", avg="EXACT tetrahedron-cell intersection moments (...)", nsub=1,
        grad="from EXACT FACE sums", dev="CPU", cmd=f"./PS-DTFE {sim}/snapdir_033/combined_033.hdf5 "
        f"{sim}/snapdir_033/ps_output --grid 1024 --exact --ps-vertex-mass --ps-merge=completion-order "
        "--ps-alpha-shape 1.5 --field density_a velocity_a --ps-caustics --parallel-triangulation --ps-no-stream-average"))
    sampled = run("ps_s.runlog", sim / "snapdir_004", RUN_HEAD.format(
        binary="PS-DTFE", mode="balanced", avg="SAMPLED on nSub^3 sub-points", nsub=3, grad="stream average",
        dev="CPU", cmd=f"./PS-DTFE {sim}/snapdir_004/combined_004.hdf5 {sim}/snapdir_004/ps_s --grid 512 "
        "--subsamples 3 --per-tet-gradient --field density_a"))
    dtfe = run("output.runlog", sim / "snapdir_099", "Build: DTFE r1 (built 2026-11-01)\nRUNNING: ./DTFE "
               f"{sim}/snapdir_099/combined_099.hdf5 {sim}/snapdir_099/output --grid 256 --field density_a "
               "velocity_a\n  run mode : performance\n  total wall time: 58m 11s\n")
    nocmd = run("bare.runlog", sim / "snapdir_099", "  run mode : balanced\n  total wall time: 3s\n")
    older = run("old.runlog", sim / "snapdir_099", f"RUNNING: ./PS-DTFE a {sim}/snapdir_099/old --grid 64\n")
    cdir = tmp / "custom runs"
    side = {"input_file": str(own / "snap.hdf5"), "grid": 128, "estimator": "ps", "run_mode": "gentle",
            "quality": "fast", "advanced": {"partition": 2}}
    (cdir).mkdir(exist_ok=True)
    (cdir / "mine.gui.json").write_text(json.dumps(side))
    custom = run("mine.runlog", cdir, RUN_HEAD.format(
        binary="PS-DTFE", mode="gentle", avg="SAMPLED", nsub=2, grad="x", dev="CPU",
        cmd=f"./PS-DTFE {own}/snap.hdf5 {cdir}/mine --grid 128 --subsamples 2"))
    lone = run("lone.runlog", cdir, RUN_HEAD.format(binary="PS-DTFE", mode="gentle", avg="x", nsub=1, grad="x",
                                                   dev="CPU", cmd=f"./PS-DTFE {own}/snap.hdf5 {cdir}/lone --grid 64"))
    base = tab_cases(root, own)[1][1]
    with_adv = json.loads(json.dumps(base))
    with_adv["spec"]["advanced"] = {"partition": 3}
    with_adv["custom"]["advanced"] = {"max_concurrent": 4}
    whole = {**base, "spec": {**base["spec"], "slice_plane": ""}}
    return [(name, jobs, {"root": str(root), "dirs": [str(cdir)], "path": path}) for name, jobs, path in (
                             ("Exact PS-DTFE run", whole, exact), ("sampled run, the tab's overrides", with_adv, sampled),
                             ("standard DTFE run", base, dtfe), ("no command", base, nocmd),
                             ("an older log", base, older), ("custom run with Advanced", base, custom),
                             ("custom run, the tab's overrides", with_adv, custom), ("custom run, no sidecar", base, lone))]


def t_load_settings(qa, A, tmp):
    bad = []
    for name, jobs, lr in load_cases(tmp):
        jobs, folders = _job_reports.as_the_tabs(jobs)
        want = python_tabs(qa, A, jobs, [1, 2], load_run=lr)
        got = app_tabs(jobs, [1, 2], tmp, load_run=lr, cpu_time=True, folders=folders)
        if name == "Exact PS-DTFE run" and got["cpu_time"] != [4323.5, 1]:   # (Export's note: that run, whatever its machine use)
            bad.append((f"{name}: the time of earlier CPU runs", got["cpu_time"], [4323.5, 1]))
        bad += differ(got, want, name)
    assert not bad, f"{len(bad)} differences (C++, Python): " + "\n".join(repr(b)[:600] for b in bad[:24])


def t_load_words(tmp):
    words.say("Load settings: the status line", [f"{name}: {app_tabs(jobs, [], tmp, load_run=lr, env=plain_env(TMP))['loaded']}"
                                                 for name, jobs, lr in load_cases(tmp)])


def t_load_extra_grids(tmp):
    """Load settings of a run with density-weighted grids, chosen stream averages and double precision: the job, its command,
    the run log it leaves and the job loaded from that are the same; from a log without them they are off, whatever was
    ticked."""
    root = tmp / "round trip"
    mini_root(root)
    spec = {"data_root": str(root), "sim": "MINI", "snapshots": [99], "grid": 16, "fields": ["density_a", "velocity_a", "divergence_a"],
            "keep_tess": False, "output_prefix": "ps_rt", "caustics": False}
    extra = {"stream_twins": "divergence shear", "density_weighted": "velocity divergence"}
    extra_env = {"PS_STREAM_TWINS": extra["stream_twins"], "PS_DENSITY_WEIGHTED": extra["density_weighted"]}
    log = root / "MINI" / "snapdir_099" / "ps_rt.runlog"

    def job(got):
        """the settings and the command of the Grids tab"""
        s = got["jobs"]["spec"]
        env = json.loads(subprocess.run([str(REPO / "lamina"), "job", "grids"], input=json.dumps(s), capture_output=True, text=True,
                                        env=plain_env(TMP), check=True).stdout)[0]["command"]["env"]
        return ({k: s.get(k, "") for k in extra}, s.get("advanced", {}), {k: env[k] for k in extra_env if k in env}, env.get("LAMINA_PRECISION"))

    def loaded(jobs, env=None):
        return app_tabs(jobs, [1], tmp, root=root, load_run={"root": str(root), "path": str(log)}, env=env or plain_env(TMP))
    run_job("grids", {**spec, **extra})
    assert log.with_suffix(".a_velRho").is_file() and "velocityRho_a" in log.read_text(), log.read_text()[:2000]
    got = loaded({"spec": {**spec, "output_prefix": "ps_output"}})
    assert got["jobs"]["spec"]["output_prefix"] == "ps_rt" and got["jobs"]["spec"]["fields"] == spec["fields"], got["jobs"]["spec"]
    assert job(got) == (extra, {}, extra_env, None), (job(got), got["loaded"])
    # the same log of the double-precision program, where that is built and where it is not, then one without the extra grids
    log.write_text(re.sub(r"(\./|Build: )PS-DTFE ", r"\1PS-DTFE-double ", log.read_text()))
    got = loaded({"spec": spec})
    assert job(got) == (extra, {"precision": "double"}, extra_env, "double"), (job(got), got["loaded"])
    assert got["loaded"] == "Loaded the settings of MINI 099 (ps_rt)", got["loaded"]
    (tmp / "single").mkdir()
    env = plain_env(tmp / "single")
    (Path(env["LAMINA_REPO"]) / "PS-DTFE-double").unlink()
    got = loaded({"spec": spec}, env)
    assert got["loaded"] == "Loaded the settings of MINI 099 (ps_rt), but for its double precision", got["loaded"]
    run_job("grids", spec)
    got = loaded({"spec": {**spec, **extra, "advanced": {"precision": "double"}}})
    assert job(got) == (dict.fromkeys(extra, ""), {}, {}, None), (job(got), got["loaded"])


def t_load_own_runs(tmp):
    """Load settings of the runs that lie in a simulation's folder but are of a snapshot file of one's own (a twin's, a
    zoom's): everything onto the file's page, from the settings beside the run and, where 'lamina runs grids' wrote only
    what Explore reads, from its log; without a settings file it says so and changes nothing."""
    root, own = tab_root(tmp)
    base = tab_cases(root, own)[1][1]
    twin = root / "TNG300" / "TNG300-twin-624"
    zoom = twin / "zoom_halo1_2x"
    ics = zoom / "ics" / "ics.hdf5"
    for folder, name, extra in ((twin, "twin.json", {}), (zoom, "zoom.json", {"refine": 2, "parent": {"particles": 624}})):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(json.dumps({"sim": "TNG300", "box_mpc_h": 205, "particles": 624, "redshifts": [0.0],
                                               "cosmology": {"h": 0.6774}, **extra}))

    def run(folder, name, options, side):
        d = folder / "snapdir_099"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.runlog").write_text(RUN_HEAD.format(
            binary="PS-DTFE", mode="balanced", avg="EXACT tetrahedron-cell intersection moments (...)", nsub=1,
            grad="from EXACT FACE sums", dev="CPU", cmd=f"./PS-DTFE {folder}/output/snapshot_000.hdf5 {d}/{name} {options}"))
        if side is not None:
            (d / f"{name}.gui.json").write_text(json.dumps(side))
        return str(d / f"{name}.runlog")
    snap = str(twin / "output" / "snapshot_000.hdf5")
    whole = {**base["custom"], "input_file": snap, "mpc_unit": 0.6774, "grid": 384, "elements": "quadratic", "lattice_sites": "ids",
             "subdivide": 4, "window": [1, 60, 2, 61, 3, 62], "cell_streams": 12, "fields": ["density_a", "velocity_a"],
             "sample_points": "", "output_dir": str(twin / "snapdir_099"), "output_name": "ps_output"}
    part = {"input_file": str(zoom / "output" / "snapshot_000.hdf5"), "input_type": 105, "mpc_unit": 0.6774, "dim": 3, "periodic": True,
            "estimator": "ps", "redshift": 0.0, "grid": 768, "window": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]}
    said = {}
    other = tmp / "other root" / "TNG100" / "TNG100-3-Dark"
    for name, path, want in (
            ("a twin's", run(twin, "ps_output", "--grid 384", whole), {**whole, "stream_twins": "divergence gradient shear vorticity"}),
            ("a zoom's by lamina runs grids", run(zoom, "ps_z", f"--grid 768 --exact --field density_a --ps-lagrangian-input '{ics}' "
                                                  "--ps-cell-streams 9 --ps-halo-release 300 --ps-flat-tets --ps-stream-twins shear", part),
             {**{k: v for k, v in part.items() if k != "redshift"}, "lagrangian": "separate", "lagrangian_file": str(ics), "quality": "exact",
              "fields": ["density_a"], "cell_streams": 9, "halo_release": 300.0, "flat_tets": True, "output_dir": str(zoom / "snapdir_099"),
              "output_name": "ps_z", "vertex_mass": False, "stream_twins": "shear"}),
            ("a twin's without a settings file", run(twin, "bare", "--grid 64", None), None)):
        jobs = json.loads(json.dumps(base))
        got = app_tabs(jobs, [], tmp, load_run={"root": str(root), "path": path})
        said[name] = got["loaded"]
        now = got["jobs"]
        assert now["spec"]["sim"] == base["spec"]["sim"], (name, now["spec"])
        if want is None:
            # (that window goes on with another data folder: its Runs tab has that one's runs at once)
            theirs = run(other, "ps_output", "--grid 64", None)
            # and never those of the folder before, whose scan was still going
            again = app_tabs(jobs, [], tmp, new_root=str(tmp / "other root"))
            assert got["loaded"] and now["custom"] == again["jobs"]["custom"], (name, got["loaded"])
            assert path in again["runs"][0] and again["runs"][1:] == [[], [theirs]], again["runs"]
            continue
        want = {**want, "run_mode": base["custom"]["run_mode"]}
        wrong = {k: (now["custom"].get(k), v) for k, v in want.items() if now["custom"].get(k) != v and ("custom", k) not in _job_reports.MOVED}
        assert not wrong, (name, wrong, got["loaded"])
    # in a TNG simulation's own folder: the settings beside a log are the run's, or an earlier own-file run's under its name
    sim = root / "TNG100" / "TNG100 3-Dark"
    d = sim / "snapdir_099"
    given = {**base["custom"], "input_file": f"{sim}/output/snapshot_000.hdf5", "grid": 256, "fields": ["density_a"], "quality": "exact",
             "scalar_dataset": "", "output_dir": str(d), "output_name": "ps_output"}
    options = "--grid {} --field {} --exact --ps-vertex-mass"
    rho = {"fields": ["density_a", "velocityRho_a"], "density_weighted": "velocity"}      # (as the steps after a run write them)
    for name, log, page, side in (("the run's own settings", options.format(256, "density_a"), "custom", given),
                                  ("the same with density-weighted grids", options.format(256, "density_a velocityRho_a"), "custom",
                                   {**given, **rho}),
                                  ("another grid's", options.format(1024, "density_a"), "spec", given),
                                  ("other fields'", options.format(256, "density_a velocity_a"), "spec", given),
                                  ("another file's", options.format(256, "density_a"), "spec", {**given, "input_file": f"{d}/combined_099.hdf5"})):
        path = run(sim, "ps_output", log, side)
        got = app_tabs(json.loads(json.dumps(base)), [], tmp, load_run={"root": str(root), "path": path})
        said[name] = got["loaded"]
        now = got["jobs"]
        took = now["custom"]["output_dir"] == str(d), f"--grid {now['spec']['grid']} --field {' '.join(now['spec']['fields'])} " in log
        assert took == (page == "custom", page == "spec"), (name, got["loaded"], now["spec"], now["custom"])
        assert page == "spec" or now["custom"].get("density_weighted") == side.get("density_weighted"), (name, now["custom"])
    words.say("Load settings of runs of a file of one's own: the status line", [f"{k}: {v}" for k, v in said.items()])


def t_menus(tmp):
    """The menu bar: each menu's items, their order and shortcuts; Copy commands puts what the Commands box shows on the clipboard."""
    got = app_tabs(tab_cases(*tab_root(tmp))[1][1], [1], tmp, menus=True, env=plain_env(TMP))
    menus = got["menus"]
    assert got["copied"] == got["tabs"][0]["panel"]["commands"] and "run_ps_dtfe.sh" in got["copied"], got["copied"]
    for title, items in menus:
        words.say(f"menu {title.replace('&', '')}", ["-" if it == "-" else it[0] + (f"   {it[1]}" if it[1] else "") + ("   (a tick)" if it[2] else "")
                                  for it in items])


def _tiny_png(n):
    """A valid n x 1 grey PNG (the preview reads it without complaint)."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0" + bytes(range(n)))) + chunk(b"IEND", b""))


def t_figures(qa, A, tmp):
    """The Figures tab after a run: what the run wrote since it started under the figures roots (newest first, paths
    relative to their root), a filter, all figures, nothing yet (== the launcher's FigureBrowser)."""
    import time
    from app_widgets import FigureBrowser
    figs = tmp / "figtest roots"
    old, new = time.time() - 3600, time.time() - 10
    made = []
    for k, (rel, mt) in enumerate((("a/snap099/density.png", new), ("a/snap099/notes.txt", new),
                                   ("b/voids_SIZE.PDF", new - 5), ("b/old.png", old), ("c d/x.svg", new - 2),
                                   ("c d/y.jpeg", new - 1))):
        p = figs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_tiny_png(k + 1))
        os.utime(p, (mt, mt))
        made.append(p)
    other = tmp / "figtest other"
    (other / "z").mkdir(parents=True, exist_ok=True)
    (other / "z" / "plot.jpg").write_bytes(b"jpg")
    os.utime(other / "z" / "plot.jpg", (new - 3, new - 3))
    since = time.time() - 60
    jobs = tab_cases(*tab_root(tmp))[0][1]
    bad = []
    for name, q in (("from the run", {"since": since, "roots": [str(figs), str(other)], "filter": "figtest"}),
                    ("a filter", {"since": since, "roots": [str(figs), str(other)], "filter": "figtest snap099"}),
                    ("all figures", {"since": since, "roots": [str(figs)], "filter": "figtest", "mode": 1}),
                    ("nothing new", {"since": time.time() + 60, "roots": [str(figs)], "filter": "figtest"})):
        fb = FigureBrowser()
        count = fb.show_run(q["since"], q["roots"])
        fb.filter.setText(q["filter"])
        if "mode" in q:
            fb.mode.setCurrentIndex(q["mode"])
        want = {"items": [fb.list.item(i).data(0x0100) for i in range(fb.list.count())], "open": fb.open_btn.isEnabled()}
        fb.deleteLater()
        req = tmp / "figs.json"
        req.write_text(json.dumps({"jobs": jobs, "tabs": [], "figures": q}))
        pr = subprocess.run([str(APP), "--dump-tabs", str(req)], capture_output=True, text=True, timeout=300,
                            env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen"})
        assert pr.returncode == 0, pr.stderr[-500:]
        got = json.loads(pr.stdout)["figures"]
        got["items"] = [path for _, path in got["items"]]
        if got.pop("count") != count or bool(got.pop("preview")) != (not want["items"]) or got != want:
            bad.append((name, got, want))
    assert not bad, "figure lists differ (C++, Python): " + "\n".join(repr(b)[:800] for b in bad)


def t_figures_shown(tmp):
    """The figures of a person's window, looked for and decoded in threads: the list, a filter that reads no folder again, each picture at
    the size of its place, the ones beside it made ahead; one that was drawn again meanwhile is shown as it is now."""
    from PIL import Image
    figs = tmp / "shown figures"
    figs.mkdir()
    now = time.time()
    for k, (name, size) in enumerate((("a.png", (400, 200)), ("b.png", (200, 400)), ("c.png", (300, 300)), ("d.png", (300, 100)))):
        Image.new("RGB", size, (10 * k, 0, 0)).save(figs / name)
        os.utime(figs / name, (now - k, now - k))
    (figs / "e.png").write_bytes(b"no picture")
    os.utime(figs / "e.png", (now - 9, now - 9))
    wide = tmp / "wide.png"
    Image.new("RGB", (900, 100)).save(wide)
    steps = tmp / "shown.json"
    steps.write_text(json.dumps({"steps": [
        {"tab": 1}, {"figures_tab": "", "roots": [str(figs)], "row": 0}, {"quiet": 20000}, {"figures_tab": "", "row": 1}, {"figures_tab": "", "row": 4},
        {"copy": [[str(wide), str(figs / "b.png")]]}, {"figures_tab": "", "row": 1}, {"figures_tab": "D.PNG"}, {"figures_tab": "nothing"}]}))
    pr = subprocess.run([str(APP), "--explore-steps", str(steps)], capture_output=True, text=True, timeout=300,
                        env=plain_env(TMP, LAMINA_FIGURES_ROOT=figs))
    assert pr.returncode == 0, pr.stderr[-500:]
    first, quiet, second, broken, again, one, none = json.loads(pr.stdout)
    names = ["a.png", "b.png", "c.png", "d.png", "e.png"]
    assert [x["figures"] for x in (first, second, broken, again, one, none)] == [names] * 4 + [["d.png"], []], (first, one, none)
    shape = [x["preview"][0] / x["preview"][1] for x in (first, second, again, one)]          # (in whole pixels)
    assert all(abs(got / want - 1) < 0.03 for got, want in zip(shape, [2.0, 0.5, 9.0, 3.0])) and broken["preview"] == "No preview" and none["preview"] == "No new figures", (shape, broken, none)
    assert sum(x.startswith("figures:") for x in quiet["quiet_made"]) == 2, quiet          # (b and c: the next two, and none before a)


def t_export(tmp):
    """The Figures tab's export: one figure into a file, some or all of them into a folder, as PNG, PDF or both. A figure
    saved as a PNG and a PDF is one line and keeps its own files; an image alone becomes a PDF page of its size; the
    subfolders stay; what is there already is replaced only when asked."""
    import time
    figs, to = tmp / "export roots", tmp / "exported"
    now = time.time()
    for k, (rel, mt) in enumerate((("run/z0/voids.png", now), ("run/z0/voids.pdf", now), ("run/z1/voids.png", now - 1),
                                   ("run/z1/voids.pdf", now - 9000), ("run/only.pdf", now - 2), ("run/z0/photo.jpg", now - 3))):
        p = figs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_tiny_png(k + 200) if p.suffix != ".pdf" else b"%PDF own " + rel.encode())
        os.utime(p, (mt, mt))
    taken = to / "kept" / "z0" / "voids.png"
    taken.parent.mkdir(parents=True)
    taken.write_bytes(b"mine")
    ask = [{"to": str(to / "one.pdf"), "format": "PDF", "rows": [0], "file": True, "replace": True},
           {"to": str(to / "image.pdf"), "format": "PDF", "rows": [1], "file": True, "replace": True},
           {"to": str(to / "png"), "format": "PNG", "all": True},
           {"to": str(to / "both"), "format": "PNG and PDF", "all": True},
           {"to": str(to / "two"), "format": "PNG", "rows": [0, 3]},
           {"to": str(to / "kept"), "format": "PNG", "all": True}]
    jobs = tab_cases(*tab_root(tmp))[0][1]
    req = tmp / "export.json"
    req.write_text(json.dumps({"jobs": jobs, "tabs": [], "figures": {"since": now - 60, "roots": [str(figs)], "filter": "export roots",
                                                                 "export": ask}}))
    pr = subprocess.run([str(APP), "--dump-tabs", str(req)], capture_output=True, text=True, timeout=300,
                        env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen"})
    assert pr.returncode == 0, pr.stderr[-500:]
    got = json.loads(pr.stdout)["figures"]
    real = os.path.realpath(figs / "run")               # (the app lists real paths; macOS's temporary folder is a link)
    rows = [os.path.relpath(p, real) for _, p in got["items"]]
    assert rows == ["z0/voids.png", "z1/voids.png", "only.pdf", "z0/photo.jpg"], rows
    said = [s for _, s in got["export"]]
    words.say("Figures: the export button and the message after it", [f"{b}: {line}" for b, s in got["export"] for line in s.splitlines()])
    own = (figs / "run/z0/voids.pdf").read_bytes()
    assert (to / "one.pdf").read_bytes() == own, said[0]
    page = (to / "image.pdf").read_bytes()              # (the old PDF beside z1's image is another figure's)
    assert page.startswith(b"%PDF-") and b"/Image" in page, said[1]

    def tree(d):
        return sorted(str(p.relative_to(to / d)) for p in (to / d).rglob("*") if p.is_file())
    assert tree("png") == ["only.pdf", "z0/photo.png", "z0/voids.png", "z1/voids.png"], tree("png")
    assert (to / "png/z0/voids.png").read_bytes() == (figs / "run/z0/voids.png").read_bytes()
    assert tree("both") == ["only.pdf", "z0/photo.pdf", "z0/photo.png", "z0/voids.pdf", "z0/voids.png", "z1/voids.pdf",
                            "z1/voids.png"], tree("both")
    assert (to / "both/z0/voids.pdf").read_bytes() == own, said[3]
    assert tree("two") == ["photo.png", "voids.png"], tree("two")
    assert taken.read_bytes() == b"mine", said[5]


def t_last_folder(tmp):
    """Export figures and the script of Export commands each start in the folder that they went to last, in the next session too; in the
    home folder at first, and when that folder is gone."""
    root, own = tab_root(tmp)
    home, figs, a, b, c = (tmp / f"last {x}" for x in ("home", "figures", "a", "b", "c"))
    for d in (home, figs, a, b, c):
        d.mkdir(exist_ok=True)
    (figs / "one.png").write_bytes(_tiny_png(7))
    kept, steps = tmp / "last.ini", tmp / "last.json"

    def session(*exports):
        steps.write_text(json.dumps({"steps": [{"tab": 1}, {"folders": {"figures": str(figs)}}, {"results": "Figures"},
                                               {"fields": [{"figures_mode": "All figures"}]},
                                               *({"export_to": str(to), "what": what} for what, to in exports)]}))
        pr = subprocess.run([str(APP), "--root", str(root), "--settings", str(kept), "--explore-steps", str(steps)], capture_output=True, text=True,
                            timeout=300, env=plain_env(TMP, HOME=home))
        assert pr.returncode == 0, pr.stderr[-800:]
        return [x["starts"] for x in json.loads(pr.stdout) if "starts" in x]
    first = session(("all figures", a), ("commands", b), ("figures", c), ("commands", b))
    assert first == [[str(d)] for d in (home, home, a, b)], first
    assert [(a / "one.png").is_file(), (b / "lamina-job.sh").is_file(), (c / "one.png").is_file()] == [True] * 3
    shutil.rmtree(b)
    b.with_name("last d").mkdir(exist_ok=True)
    second = session(("figures", a), ("commands", b.with_name("last d")))
    assert second == [[str(c)], [str(home)]], second


class Asleep:
    """The app on a data folder whose disk sleeps for some of the steps; the queue is paused, unless it is to run."""

    def __init__(self, tmp, below, jobs, paused=True, **disk):
        self.disk, self.ini, self.file = SlowDisk(tmp, below, **disk), tmp / "kept.ini", tmp / "steps.json"
        self.jobs = {**{k: json.dumps(v) for k, v in jobs.items()}, "setup_done": "true"}
        self.first = [{"results": "Queue", "button": "Pause queue"}] if paused else []

    def go(self, *steps, env=None):
        """What the steps on the job tabs say. A list: such steps, among them the disk's "sleep" and "wake"; a number: so many
        milliseconds. Neither waits for what the disk is asked. A session in which an item of the menu was grey is held again: a
        busy computer has let more than the 200 ms go by that it stays on after a change."""
        from PySide6.QtCore import QSettings
        words = {"sleep": self.disk.sleep(), "wake": self.disk.wake()}
        steps = [{"job_tabs": [words.get(x, x) if isinstance(x, str) else x for x in s], "no_wait": True, "dump": True} if isinstance(s, list)
                 else {"sleep": s, "no_wait": True} if isinstance(s, int) else s for s in steps]
        self.file.write_text(json.dumps({"steps": self.first + steps}))
        for _ in range(5):
            self.disk.reset()
            self.ini.unlink(missing_ok=True)
            kept = QSettings(str(self.ini), QSettings.IniFormat)
            for k, v in self.jobs.items():
                kept.setValue(k, v)
            kept.sync()
            pr = subprocess.run([str(APP), "--settings", str(self.ini), "--explore-steps", str(self.file)], capture_output=True, text=True, timeout=300,
                                env=self.disk.env(env or plain_env(TMP)))
            assert pr.returncode == 0, pr.stderr[-800:]
            self.all = json.loads(pr.stdout)
            said = [x for x in self.all if "job_tabs" in x]
            if all(one.get("enabled", True) for x in said for one in x["job_tabs"]):
                break
        assert not self.disk.noted(), ("the window waits for the disk", self.disk.noted())
        return [x["job_tabs"][-1] | {"status_bar": x.get("status_bar")} for x in said]

    def queued(self):
        """The settings of the jobs in the queue that the session left."""
        from PySide6.QtCore import QSettings
        return [j["spec"] for j in json.loads(QSettings(str(self.ini), QSettings.IniFormat).value("queue", "[]"))]


def click_root(root):
    """The Grids and the Plots job of a small simulation in this data folder."""
    mini_root(root)
    of = {"data_root": str(root), "sim": "MINI", "snapshots": [99]}
    return {"spec": {**of, "grid": 16}, "plots": {**of, "sets": ["maps"]}}


def grids(**rows):
    return {"set": [{f"grids_{r}": v} for r, v in rows.items()]}


SETTLE = {"sleep": 100}


def t_at_the_click(tmp):
    """On a data disk that sleeps, Add to queue, Copy commands and Export commands take the job that stood there at the click,
    whatever is typed before the disk answers."""
    root, out = tmp / "click" / "data", tmp / "click exported"
    jobs = click_root(root)
    out.mkdir(exist_ok=True)
    queue = Asleep(tmp / "click_queue", root, jobs)
    said = queue.go({"tab": 1}, ["sleep", grids(prefix="ps_first"), {"menu": "Add to queue"}], 1500, [grids(prefix="ps_second", grid="64")], 1500, ["wake"],
                    SETTLE, [{"tab": 1}])
    kept = [(j["output_prefix"], j["grid"]) for j in queue.queued()]
    assert kept == [("ps_first", 16)] and ["16³" in x for x in said[-1]["queue"]] == [True], (kept, said[-1]["queue"])
    assert said[-1]["jobs"]["spec"]["output_prefix"] == "ps_second", said[-1]["jobs"]["spec"]
    copy = Asleep(tmp / "click_copy", root, jobs, longest=6)
    said = copy.go({"tab": 1}, ["sleep", grids(prefix="ps_first"), {"menu": "Copy commands"}, {"menu": "Export commands…"}], 1500, [grids(prefix="ps_second")],
                   {"export_to": str(out), "what": "asked"}, [{"tab": 1}])
    for text in (said[-1]["clipboard"], (out / "lamina-job.sh").read_text()):
        assert "ps_first" in text and "ps_second" not in text, text


def t_run_elsewhere(tmp):
    """Run on a data disk that sleeps, then another tab before it answers: the job of the click runs."""
    root = tmp / "elsewhere" / "data"
    jobs = click_root(root)
    for name, tab in (("Explore", 4), ("Plots", 3)):
        prefix = f"ps_{name.lower()}"
        run = Asleep(tmp / f"click_run_{name}", root, jobs, paused=False)
        said = run.go({"tab": 1}, ["sleep", grids(prefix=prefix), {"menu": "Run"}], 1500, [{"tab": tab}, grids(prefix="ps_later")], 1500, ["wake"], SETTLE,
                      [{"wait": True}], [{"tab": 1}])
        assert (root / f"MINI/snapdir_099/{prefix}.a_den").is_file(), (name, said[-1]["log"][-800:])
        assert not list(root.glob("MINI/snapdir_099/ps_later*")) and "plot_" not in said[-1]["log"], (name, said[-1]["log"])


def t_once_only(tmp):
    """The tick for one run only goes at the click, of the page that the job is of and no other, though another tab is shown when the
    disk answers."""
    root = tmp / "once" / "data"
    app = Asleep(tmp / "once_only", root, click_root(root))
    said = app.go({"tab": 1}, [{"tab": 3}, {"set": [{"plots_redraw": True}]}, {"tab": 1}], SETTLE, ["sleep", grids(again=True), {"menu": "Add to queue"}],
                  [{"tab": 3}], 1500, ["wake"], SETTLE, [{"tab": 1}])
    ticks = [(x["jobs"]["spec"]["start_over"], x["jobs"]["plots"]["redraw"]) for x in said]
    assert [j["start_over"] for j in app.queued()] == [True] and ticks == [(False, True)] * 5, (app.queued(), ticks)


def t_not_started(tmp):
    """A job that cannot start any more when the disk answers: the status bar says why, and its tick for one run only is back,
    unless the page has other settings by then."""
    root = tmp / "not started" / "data"
    mini_root(root)
    away = root.with_name("away")
    base = {"data_root": str(root), "sim": "MINI", "snapshots": [99], "grid": 16}
    for more, back in (([], True), ([{"set": [{"grids_grid": "32"}]}], False)):
        app = Asleep(tmp / f"not_started_{back}", root, {"spec": base})
        said = app.go({"tab": 1}, ["sleep", {"set": [{"grids_again": True}]}, {"menu": "Run"}, *more, {"rename": [str(root), str(away)]}], 1000, ["wake"],
                      {"sleep": 100}, [{"tab": 1}], [{"rename": [str(away), str(root)]}])
        after = said[-2]
        assert after["status_bar"].startswith("Not started: Data folder not found") and not after["log"], (after["status_bar"], after["log"])
        assert [x["jobs"]["spec"]["start_over"] for x in said[:1]] == [False] and after["jobs"]["spec"]["start_over"] is back, (back, after["jobs"]["spec"])


def t_own_file_chosen(tmp):
    """A file of one's own chosen before the disk has answered about the one before it: the output folder follows the last one, for a
    job queued at once too."""
    root = tmp / "own chosen" / "data"
    first = mini_root(root)
    files = [first]
    for n in (33, 4):
        files.append(root / f"MINI/snapdir_{n:03d}/combined_{n:03d}.hdf5")
        files[-1].parent.mkdir(exist_ok=True)
        shutil.copy(first, files[-1])
    custom = {**rs.CustomSpec().to_dict(), "input_file": str(files[0]), "output_dir": str(first.parent), "output_name": "mine", "grid": 16}
    app = Asleep(tmp / "own_chosen", root, {"custom": custom, "spec": {"data_root": str(root), "sim": "MINI"}})
    choose = lambda f: {"set": [{"own_file": str(f)}]}  # noqa: E731
    said = app.go({"tab": 2}, ["sleep", choose(files[1])], 1000, [choose(files[2])], 500, ["wake"], {"sleep": 100}, [{"tab": 2}])
    now = said[-1]["jobs"]["custom"]
    assert (now["input_file"], now["output_dir"]) == (str(files[2]), str(files[2].parent)), now
    app = Asleep(tmp / "own_chosen", root, {"custom": custom, "spec": {"data_root": str(root), "sim": "MINI"}})
    said = app.go({"tab": 2}, ["sleep", choose(files[1]), choose(files[2]), {"menu": "Add to queue"}, choose(files[1]), choose(files[0])], 500, ["wake"],
                  {"sleep": 100}, [{"tab": 2}])
    queued, now = app.queued(), said[-1]["jobs"]["custom"]
    assert [(j["input_file"], j["output_dir"]) for j in queued] == [(str(files[2]), str(files[2].parent))], queued
    assert (now["input_file"], now["output_dir"]) == (str(files[0]), str(first.parent)), ("back to the one whose rows are there", now)


def t_unread(tmp):
    """A file that gives an input/output error for once: nothing is remembered of it. One's own file gets its format when it can be
    read (until then no job starts on it), and a download is whole."""
    import h5py
    root, own = tmp / "unread" / "data", tmp / "unread" / "ic.dat"
    shutil.copy(mini_root(root), own)
    chunk = root / "MINI/snapdir_050/snap_050.0.hdf5"
    chunk.parent.mkdir(exist_ok=True)
    with h5py.File(chunk, "w") as h:
        h.create_group("Header").attrs["NumFilesPerSnapshot"] = 1
    custom = {**rs.CustomSpec().to_dict(), "input_file": "", "grid": 16}
    env = plain_env(TMP, LAMINA_CACHE_DIR=tmp / "unread" / "cache")

    def session(*steps, fails=None, **more):
        app = Asleep(tmp / "unread" / "app", None, {"custom": custom, "spec": {"data_root": str(root), "sim": "MINI"}, **more}, fails=fails)
        return app.go(*steps, env=env), app.queued()
    choose = [{"set": [{"own_file": str(own)}]}]
    steps = [{"tab": 2}, choose, {"sleep": 300}, [{"menu": "Add to queue"}], {"sleep": 300}, [{"tab": 2}]]
    said, none = session(*steps, fails=own)
    _, queued = session(*steps)
    assert [j["input_type"] for j in queued] == [105], queued
    assert not none and said[-1]["status_bar"] == f"Not added to the queue: cannot read {own}", (none, said[-1]["status_bar"])

    def commands_now(fails=None):
        disk = SlowDisk(tmp / "unread" / "app", None, fails=fails)
        of = {"data_root": str(root), "sim": "MINI", "snapshots": [50]}
        return app_tabs({"spec": of, "data": of}, [0], tmp, env=disk.env(env))["tabs"][0]["panel"]["commands"]
    first, then = commands_now(chunk), commands_now()
    assert "download_snapshots.sh" in first and "download_snapshots.sh" not in then and "merge" in then, (first, then)


def t_typed_name(tmp):
    """A simulation or an output prefix that is being typed when the lists arrive stays as it is."""
    root, away = tmp / "typed_name" / "data", tmp / "typed_name" / "away"
    mini_root(root)
    jobs = {k: {"data_root": str(root), "sim": "MINI"} for k in ("spec", "data", "plots")}
    for tab, field, text in ((0, "data_simulation", "TNG300-1-Dark"), (3, "plots_prefix", "ps_ot")):
        new = root / f"NEW{tab}"
        shutil.copytree(root / "MINI", away)
        (root / "MINI/snapdir_099" / f"ps_new{tab}.a_den").unlink(missing_ok=True)
        (tmp / "typed_name" / "grids").write_bytes(b"")
        app = Asleep(tmp / "typed_name" / "app", root, jobs)
        app.go({"tab": 1}, [{"rename": [str(away), str(new)]}, {"rename": [str(tmp / "typed_name" / "grids"), str(root / f"MINI/snapdir_099/ps_new{tab}.a_den")]},
                            "sleep", {"tab": tab}, {"tick": "none", "typing": {field: text}}], 500, ["wake"], {"job_pages": [tab]})
        page = next(x["job_pages"][0] for x in app.all if "job_pages" in x)
        box = next(w for w in _widgets([page["data_panel"], page["page"]]) if w["kind"] == "combo" and w["editable"] and w.get("text") == text)
        assert f"NEW{tab}" in json.dumps(page) or f"ps_new{tab}" in json.dumps(box), "the lists did arrive"


def app_part():
    if not APP.is_file():
        raise Skip("./lamina-app is not built (make lamina-app)")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    qa = QApplication.instance() or QApplication([])
    import app as A
    _reference_patches.apply_app(A)
    tmp = TMP / "app"
    tmp.mkdir(exist_ok=True)
    check("the job tabs (fresh, a data folder with a simulation, standard DTFE / Sampled / 2D / plan only, a slice stack, "
          "Advanced overrides; the launcher's Pipeline tab as a new hi-res slice on Grids): the jobs read back from the widgets, the commands, whether the job may start "
          "(the Qt app == the launcher)", lambda: t_tabs(qa, A, tmp), required=True)
    words.check("the job tabs, the panel over them and the run panel's checks, as the owner reads them", lambda: t_tabs_words(tmp),
                required=True)
    check("the disk asked in threads: the pages, checks and buttons are those of a window that reads it at once", lambda: t_in_threads(tmp),
          required=True)
    words.check("a file of one's own that is a snapshot of a simulation in the data folder: the note under the File row, its button "
                "(that simulation and snapshot on the Grids page), no note for a file elsewhere", lambda: t_tng_file(tmp),
                windows=None, required=True)
    words.check("the Data tab's field for more snapshots: 0 to 99 added, others refused with a word", lambda: t_add_snapshots(tmp),
                windows=None, required=True)
    check("the Data tab: its menu and order, the initial conditions of a simulation that lacks them", lambda: t_data_page(tmp), required=True)
    words.check("the Plots tab: a script's choices under names of their own, the job and the saved settings with the script's "
                "values, a shown name saved by an older version read as its value", lambda: t_named_choices(tmp),
                windows=None, required=True)
    check("the output folder for a file of one's own: one folder, new or of the older name", lambda: t_own_folder(tmp), required=True)
    words.check("one simulation for Data, Grids and Plots, snapshots of their own for Grids and Plots", lambda: t_one_simulation(tmp),
                required=True)
    words.check("a new hi-res slice and more simulations on the Grids tab: the job they make, an older version's Pipeline tab, what "
                "is for one run only", lambda: t_new_slice(tmp), windows=None, required=True)
    check("the Run menu's Dry run: what the job would do, nothing made and nothing kept of it", lambda: t_dry_run(tmp), windows=None, required=True)
    words.check("more simulations: the ticked snapshots, those that one does not have named; or each one's own missing ones", lambda: t_each_its_own(tmp),
                windows=None, required=True)
    check("the lists of snapshots: the size of the grids or the stack that is there, pale where nothing is left to run, out of date",
          lambda: t_marks(tmp), required=True)
    check("the ticks of snapshots: one clicked while a prefix is typed, one whose snapshot has gone, a greyed list's marks",
          lambda: t_ticks(tmp), required=True)
    words.check("presets of one's own: every setting of the run, asked for before one is replaced or deleted; an older version's",
                lambda: t_own_presets(tmp), required=True)
    words.check("the Grids page's rows: caustics, a slice stack's quality, the plane window's axes, Map options, More's line", lambda: t_grid_rows(tmp),
                required=True)
    words.check("Check memory while it runs: Stop ends it", lambda: t_stop_check(tmp), windows=None, required=True)
    words.check("the Grids tab with a file of one's own: a Grids job's rows and steps, the box's size, what is said before the run",
                lambda: t_own_page(tmp), windows=None, required=True)
    check("the folders of the Settings window: in every job made, a queued one's own, an older version's, what opens the window",
          lambda: t_folders(tmp), required=True)
    words.check("the first start: Data while there is no simulation, one check, no numbers about nothing; the windows opened from Data",
                lambda: t_first_start(tmp), required=True)
    check("Check memory of a file of one's own, on the Grids tab and with a new hi-res slice (the programs' own reports at a fixed budget: "
          "fits, over budget, a failed pass, nothing to check): records, plan, whether the job may start after it "
          "(the Qt app == the launcher)", lambda: t_check(qa, A, tmp), required=True)
    words.check("Check memory's status line, log and checks", lambda: t_check_words(tmp), required=True)
    check("Check memory of a new hi-res slice that is too large: the size that fits, or that it does not fit", lambda: t_check_sizes(tmp),
          required=True)
    words.check("a new hi-res slice of a finished simulation: what is counted, Check memory and Run", lambda: t_pipeline_done(tmp),
                windows=None, required=True)
    words.check("the Grids tab with a snapshot that is up to date: what is counted, the disk space, the time", lambda: t_grids_done(tmp),
                windows=None, required=True)
    words.check("the hi-res slice's pixels, planes and sub-samples in the Grids tab's estimate", lambda: t_slice_shape(tmp), windows=None,
                required=True)
    words.check("snapshots without initial positions: Run off, Add to queue on, with a new hi-res slice too", lambda: t_no_positions(tmp),
                windows=None, required=True)
    words.check("the links in the check lines: the place, the row and the tick that they open; nothing starts", lambda: t_links(tmp),
                windows=None, required=True)
    words.check("the expected time on the Grids tab, for a stack, a new hi-res slice and one's own file: the last three similar runs; the "
                "export window's SLURM job", lambda: t_expected_time(tmp), required=True)
    check("the expected time of standard DTFE with an extra mean-field grid", lambda: t_expected_time_extra(tmp), required=True)
    words.check("a slice stack in one run: More's row Tessellations at once", lambda: t_stack_advanced(tmp), required=True)
    check("the Runs tab's Load settings: TNG runs into the Grids tab, custom runs' sidecars into the Custom tab, the "
          "Advanced settings and the refusals (the Qt app == the launcher)", lambda: t_load_settings(qa, A, tmp),
          required=True)
    words.check("the Runs tab's Load settings: what the status line says", lambda: t_load_words(tmp), required=True)
    check("the Runs tab's Load settings and back: density-weighted grids, stream averages, double precision", lambda: t_load_extra_grids(tmp),
          required=True)
    words.check("the Runs tab's Load settings of a twin's and a zoom's run: all of it on the page for a file of one's own; another "
                "data folder: its runs at once", lambda: t_load_own_runs(tmp), windows=None, required=True)
    check("the Figures tab after a run: what it wrote under the figures roots, a filter, all figures, nothing new "
          "(== the launcher's FigureBrowser)", lambda: t_figures(qa, A, tmp), required=True)
    check("the Figures tab of a person's window: the list, a filter, the pictures decoded in a thread, those beside them ahead",
          lambda: t_figures_shown(tmp), required=True)
    words.check("the Figures tab's export: one figure, several, all; PNG, PDF, both; a folder that holds some already",
                lambda: t_export(tmp), windows=None, required=True)
    words.check("the menu bar: the items, their order and shortcuts", lambda: t_menus(tmp), required=True)
    check("Export figures and the script of Export commands start in the folder used last, each in its own", lambda: t_last_folder(tmp),
          required=True)
    check("a data disk that sleeps: Add to queue, Copy and Export take the job of the click", lambda: t_at_the_click(tmp), windows=None, required=True)
    check("a data disk that sleeps: the job of the click runs, whichever tab is shown when it answers", lambda: t_run_elsewhere(tmp), windows=None, required=True)
    check("a data disk that sleeps: the tick for one run only goes at the click, of the job's own page", lambda: t_once_only(tmp), windows=None, required=True)
    check("a job that cannot start when the disk answers: the status bar says why, its tick for one run only is back",
          lambda: t_not_started(tmp), windows=None, required=True)
    check("a file of one's own chosen while the disk is asked about another: the output folder is the last one's", lambda: t_own_file_chosen(tmp),
          windows=None, required=True)
    check("a file that cannot be read for once: its format and a download's state are known the next time", lambda: t_unread(tmp),
          windows=None, required=True)
    check("a name being typed when the lists arrive stays", lambda: t_typed_name(tmp), windows=None, required=True)


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    check("300 presets applied to random Grids and Custom jobs: the settings changed, the largest image plane, the "
          "captured settings, the names of one's own presets (== presets.py)", t_presets)
    try:
        app_part()
    except Skip as e:
        check("the Qt app's job tabs", lambda err=e: (_ for _ in ()).throw(err), required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
