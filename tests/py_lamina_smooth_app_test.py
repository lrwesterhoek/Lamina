"""The app's quality 'Smooth': PS-DTFE on the smoothest sheet through the particles ('--ps-elements smooth').
  * grids: 'lamina job grids' and 'pipeline' with it: the run scripts' knobs, a prefix of its own beside the Exact grids, what it
    does not go with (standard DTFE, a slice, a slice stack, cusps, density-weighted grids), the Advanced settings that it ignores;
  * custom: 'lamina job custom': the program call, the refusals, the settings kept, read back and written beside the grids;
  * run: that call run for real: the sheet is kept where Explore looks for it, 'lamina runs' and the app read it back as Smooth;
  * tabs: 'lamina-app --dump-tabs': the rows that Smooth hides and its own, the prefix that follows the choice.
Usage:  python3 tests/py_lamina_smooth_app_test.py   (exit 0 = pass; needs ./lamina, ./PS-DTFE, ./lamina-app, h5py)"""
import json
import os
import subprocess
import sys
from pathlib import Path

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, setup, summary

TMP = Path(setup("lamina_smooth_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
PS = Path(os.environ.get("PS_DTFE_BIN") or REPO / "PS-DTFE")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
PYTHON = os.environ.get("PYTHON") or sys.executable
ROOT, SIM = TMP / "data", "TNG50/TNG50-3-Dark"
words = AppGolden("py_lamina_smooth_app_test", TMP)

try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)


def need(*exes):
    for e in exes:
        if not e.is_file():
            raise Skip(f"{e} is not built")


def app_env(**more):
    return plain_env(TMP, **{"LAMINA_REPO": REPO, "PYTHON": PYTHON, **more})


def crossed():
    """A small box of crossed waves that keeps the starting positions."""
    f = TMP / "crossed.hdf5"
    if not f.exists():
        subprocess.run([PYTHON, str(REPO / "tests" / "generate_ps_test_data.py"), "--out", str(f), "--n", "16", "--box", "100",
                        "--crossed-waves", "--jitter-frac", "0", "--amplitude-factor", "1.4"], check=True, capture_output=True)
    return f


def data_root():
    d = ROOT / SIM / "snapdir_099"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "combined_099.hdf5").exists():
        (d / "combined_099.hdf5").write_bytes(crossed().read_bytes())
    return str(ROOT)


def jobs(kind, *specs):
    need(LAMINA)
    pr = subprocess.run([str(LAMINA), "job", kind, "--python", PYTHON, "--now", "2026-01-02 03:04"], input=json.dumps(specs),
                        capture_output=True, text=True, timeout=180, env=app_env())
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def grids(**kw):
    return {"data_root": data_root(), "sim": SIM, "snapshots": [99], "estimator": "ps", "quality": "smooth", "grid": 64,
            "fields": ["density_a", "velocity_a"], **kw}


def custom(**kw):
    return {"input_file": str(crossed()), "input_type": 105, "dim": 3, "mpc_unit": 1.0, "periodic": True, "estimator": "ps", "grid": 24,
            "quality": "smooth", "fields": ["density_a", "velocity_a", "divergence_a"], "output_dir": str(TMP / "out"), "output_name": "smooth", **kw}


def errors(rep):
    return [t for level, t in rep["problems"] if level == "error"]


def value(cmd, flag):
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


def said(cases, reps):
    return [ln for case, r in zip(cases, reps) for ln in (f"{case}: {r['summary']}", *(f"  {lv}: {t}" for lv, t in r["problems"]))]


# ---------------------------------------------------------------- grids
KNOBS = ("PS_ELEMENTS", "PS_SMOOTH_SITES")


def t_grids():
    plain, sites, exact, mine, slab, cusps, weighted, dtfe, stack, less = r = jobs(
        "grids", grids(), grids(advanced={"smooth_sites": 1.5}), grids(quality="exact", output_prefix="ps_smooth"),
        grids(output_prefix="mine", stream_twins="velocity"), grids(slice_plane=str(crossed())), grids(caustics=True, caustic_cusps=True),
        grids(density_weighted="velocity"), grids(estimator="dtfe"), grids(output="stack"),
        grids(advanced={"partition": 2, "max_concurrent": 1, "gpu": True, "nsub": 3}))
    env = plain["command"]["env"]
    assert env["PS_ELEMENTS"] == "smooth" and "PS_SMOOTH_SITES" not in env and env["OUTPUT_PREFIX"] == "ps_smooth", env
    assert env.get("PS_CAUSTIC_CUSPS", "0") == "0" and not env.get("FACE_GRADIENT") and "PARTITION" not in env, env
    assert not errors(plain), plain["problems"]
    assert "smooth_sites" in plain["advanced_rows"] and "smooth_sites" not in exact["advanced_rows"], plain["advanced_rows"]
    assert sites["command"]["env"]["PS_SMOOTH_SITES"] == "1.5" and sites["dict"]["advanced"] == {"smooth_sites": 1.5}, sites["dict"]
    # the default prefix is the quality's; one of the user's own stays
    env = exact["command"]["env"]
    assert env["OUTPUT_PREFIX"] == "ps_output" and not any(k in env for k in KNOBS), env
    env = mine["command"]["env"]
    assert env["OUTPUT_PREFIX"] == "mine" and not env.get("PS_STREAM_TWINS"), env
    for name, x in (("a slice", slab), ("cusps", cusps), ("density-weighted", weighted), ("standard DTFE", dtfe), ("a stack", stack)):
        assert errors(x), (name, x["problems"])
    assert {k for k, _ in less["advanced_refused"]} == {"partition", "max_concurrent", "gpu", "nsub"} and not errors(less), less["advanced_refused"]
    assert not {"PARTITION", "MAX_CONCURRENT", "LAMINA_PARTITION"} & set(less["command"]["env"]), less["command"]["env"]
    pipe = {k: v for k, v in grids().items() if k not in ("sim",)}
    many, sliced = jobs("pipeline", {**pipe, "sims": [SIM], "slice": False}, {**pipe, "sims": [SIM], "slice": True, "nu": 64})
    env = many["command"]["env"]
    assert env["PS_ELEMENTS"] == "smooth" and env["OUTPUT_PREFIX"] == "ps_smooth" and not errors(many), (env, many["problems"])
    assert errors(sliced), sliced["problems"]
    words.say("Smooth on a simulation: its summary, what the checks say", said(
        ("plain", "1.5 sites", "Exact", "a prefix of its own", "with a slice", "cusps", "density-weighted", "standard DTFE", "a slice stack", "settings it ignores",
         "several simulations", "... with a slice"), (*r, many, sliced)))


# ---------------------------------------------------------------- custom
def t_custom():
    ics = TMP / "ics.hdf5"
    ics.write_bytes(crossed().read_bytes())
    zoom = TMP / "zoom.hdf5"
    zoom.write_bytes(crossed().read_bytes())
    with h5py.File(zoom, "a") as f:
        f.create_group("Zoom")
    kept = TMP / "kept sheets"
    r = jobs("custom", custom(), custom(advanced={"smooth_sites": 3}, keep_tess=True, tess_folder=str(kept), caustics=True, window=[20, 70, 20, 70, 20, 70]),
             custom(lagrangian="separate", lagrangian_file=str(ics), vertex_mass=True),
             custom(lagrangian="separate", lagrangian_file=str(ics), extra_args="--ps-starts-as-given"),
             custom(estimator="dtfe"), custom(periodic=False), custom(sample_points=str(ics)), custom(caustics=True, caustic_cusps=True), custom(halo_release=200),
             custom(advanced={"partition": 2, "gpu": True}), custom(elements="quadratic", lattice_sites="ids", subdivide=3), custom(cell_streams=8),
             custom(quality="exact", advanced={"smooth_sites": 3}), custom(output_name="ps_output"), custom(quality="exact", output_name="ps_smooth"),
             custom(input_type=101), custom(lagrangian="separate", lagrangian_file=__file__), custom(box=[0, 100, 0, 100, 0, 50]), custom(input_file=str(zoom)))
    c = [x["command"] for x in r]
    a = c[0]
    assert value(a, "--ps-elements") == "smooth" and "--exact" in a and not errors(r[0]), (a, r[0]["problems"])
    never = ("--ps-smooth-sites", "--ps-starts-as-given", "--tessellation-cache", "--ps-subdivide", "--ps-lattice-ids", "--partition", "--face-gradient",
             "--per-tet-gradient", "--ps-vertex-mass", "--gpu", "--gpu-share", "--ps-halo-release")
    assert not [f for f in never if f in a], a
    assert value(c[1], "--ps-smooth-sites") == "3" and value(c[1], "--tessellation-cache") == str(kept) and "--grid-window" in c[1], c[1]
    assert not errors(r[1]), r[1]["problems"]
    # the displacement that the starting positions hold is taken out, unless the Extra options say that they hold none
    assert "--ps-starts-as-given" not in c[2] and "--ps-vertex-mass" not in c[2] and c[3].count("--ps-starts-as-given") == 1, (c[2], c[3])
    assert [Path(c[k][2]).name for k in (13, 14)] == ["ps_smooth", "ps_output"], (c[13], c[14])
    for k in (4, 5, 6, 7, 8, 15, 16, 17, 18):
        assert errors(r[k]), (k, r[k]["problems"])
    assert "--ps-elements" not in c[4] and "--partition" not in c[9] and "--gpu" not in c[9], (c[4], c[9])
    assert c[10] == a, "Smooth takes the lattice cells' settings"
    assert value(c[11], "--ps-cell-streams") == "8" and not errors(r[11]), (c[11], r[11]["problems"])
    assert "--ps-smooth-sites" not in c[12], c[12]
    side = r[1]["sidecar"]
    assert side["elements"] == "smooth" and side["smooth_sites"] == 3 and "subdivide" not in side and "lattice_sites" not in side, side
    given = r[3]["sidecar"]
    assert given["starts_as_given"] is True and "starts_as_given" not in r[2]["sidecar"], given
    bare = {k: v for k, v in side.items() if k not in ("quality", "advanced")}      # (as 'lamina runs grids' writes them)
    again = jobs("custom", *(x["dict"] for x in r[:4]), side, bare, given, {**given, "extra_args": ""})
    assert [x["command"] for x in again] == [*c[:4], c[1], c[1], c[3], c[3]], "the kept settings do not give the same program call"
    words.say("Smooth on an own file: its summary, what the checks say", said(
        ("plain", "3 sites, a window", "initial conditions of their own", "their positions as given", "standard DTFE", "an open box", "a sample points file", "cusps", "halo release",
         "settings it ignores", "curved cells", "8 streams kept", "Exact with sites", "Exact's prefix", "Smooth's prefix with Exact",
         "a snapshot that is no HDF5", "starts that are no HDF5", "a flat box", "a zoom simulation"), r))


# ---------------------------------------------------------------- run
def t_run():
    need(LAMINA, PS)
    root = TMP / "own" / "NEW" / "snapdir_099" / "smooth"      # (the job makes the folder, and the sheet's in it)
    rep = jobs("custom", custom(keep_tess=True, output_dir=str(root.parent)))[0]
    step = next(s for s in rep["steps"] if Path(s["argv"][0]).name.startswith("PS-DTFE"))
    kept = root.parent / ".lamina-tessellation-cache"
    assert value(step["argv"], "--tessellation-cache") == str(kept), step["argv"]
    for s in rep["steps"]:
        if s["argv"][0] == "mkdir":
            subprocess.run(s["argv"], check=True)
    pr = subprocess.run(step["argv"], capture_output=True, text=True, timeout=600, env={**os.environ, **rep["run_env"], "LAMINA_LATTICE_CACHE_MIN_GB": "0"})
    assert pr.returncode == 0, (pr.stdout + pr.stderr)[-1500:]
    # (as the run panel keeps a run's log and settings)
    Path(f"{root}.runlog").write_text(pr.stdout + pr.stderr)
    Path(f"{root}.gui.json").write_text(json.dumps(rep["sidecar"]))
    den = np.fromfile(f"{root}.a_den", np.float32)
    assert den.size == 24 ** 3 and abs(den.mean() - 1) < 1e-4, den.mean()
    assert any(kept.iterdir()), "no sheet kept"
    runs = json.loads(subprocess.run([str(LAMINA), "runs", "--root", str(TMP / "none"), "--dir", str(root.parent), "--json"], capture_output=True, text=True,
                                     check=True, env=app_env()).stdout)
    rec = [x for x in runs if x["prefix"] == "smooth"]
    assert len(rec) == 1 and rec[0]["settings"]["quality"] == "smooth", rec
    # Explore's zoom into it finds that sheet
    ask = {"output": str(root), "axis": 2, "index": 12, "rest": [0, 1], "a0": [4.0, 20.0], "a1": [4.0, 20.0], "res": 16, "repo": str(REPO), "cache_dir": "",
           "fields": [["density", ""]], "run": False}
    zoom = json.loads(subprocess.run([str(LAMINA), "explore", "zoom", "--root", str(TMP / "own")], input=json.dumps([ask]), capture_output=True, text=True,
                                     check=True, env=app_env()).stdout)[0]
    assert value(zoom["cmd"], "--ps-elements") == "smooth" and zoom["estimate"]["lattice_cached"], zoom
    # a run of the program itself: the steps after it write its settings, and again for the same particles cut in another way
    log, side = Path(f"{root}.runlog").read_text(), Path(f"{root}.gui.json")
    side.unlink()
    for cells, want in (("smooth --ps-smooth-sites 3 --ps-starts-as-given", ("smooth", 3.0, True)), ("smooth", ("smooth", None, None)), ("", ("delaunay", None, None))):
        Path(f"{root}.runlog").write_text(log.replace("--ps-elements smooth", f"--ps-elements {cells}" if cells else "").replace(f" --tessellation-cache {kept}", ""))
        subprocess.run([str(LAMINA), "run", "after", "ps", str(root)], check=True, capture_output=True,
                       env=app_env(**dict.fromkeys(("GRID_SIZE", "MEAN_FIELD_GRIDS", "COARSE_GRIDS", "BRICK_GRIDS", "VOIDS"), "0")))
        d = json.loads(side.read_text())
        assert (d.get("elements", "delaunay"), d.get("smooth_sites"), d.get("starts_as_given")) == want, (cells, d)
    # a simulation's run has no tetrahedron masses, and needs none
    (ROOT / SIM / "snapdir_099" / "ps_smooth.runlog").write_text(log.replace(str(root), str(ROOT / SIM / "snapdir_099" / "ps_smooth")))
    told = subprocess.run([str(LAMINA), "runs", "--root", str(ROOT)], capture_output=True, text=True, check=True, env=app_env()).stdout
    assert "ps_smooth" in told and "run it again" not in told, told
    need(APP)
    pr = subprocess.run([str(APP), "--dump-runs", "--root", str(ROOT)], capture_output=True, text=True, timeout=120, env=app_env(HOME=TMP / "home"))
    row = next(b.split("\ndetail\t", 1)[0].split("\t") for b in pr.stdout.split("\n\x1e\n") if "ps_smooth" in b)
    how = [c for c in row if c.startswith("PS-DTFE")]
    assert how and how[0].startswith("PS-DTFE Smooth"), row
    words.say("the finished run", [rec[0]["options_text"], *how])


# ---------------------------------------------------------------- tabs
def dump(jobs_, *tabs):
    need(APP)
    req = TMP / "tabs.json"
    req.write_text(json.dumps({"jobs": jobs_, "tabs": list(tabs)}))
    pr = subprocess.run([str(APP), "--root", data_root(), "--dump-tabs", str(req)], capture_output=True, text=True, timeout=300, env=app_env())
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def shown(node, out=None):
    """The labels and texts of a page that are not hidden (the folded group More counts as open)."""
    out = [] if out is None else out
    if isinstance(node, dict):
        if node.get("kind") == "group" and node.get("title") == "More":
            node = {**node, "layout": [{**x, "hidden": False} for x in node["layout"]]}
        if node.get("visible") is False or node.get("hidden") is True:
            return out
        out.extend(str(node[k]) for k in ("text", "title", "value") if isinstance(node.get(k), str) and node[k])
        for v in node.values():
            shown(v, out)
    elif isinstance(node, list):
        for v in node:
            shown(v, out)
    return out


def t_tabs():
    spec = grids(caustics=True, caustic_cusps=False)
    seen = {}
    for q in ("exact", "smooth"):
        d = dump({"spec": {**spec, "quality": q}, "custom": custom(quality=q)}, 1, 2)
        assert d["jobs"]["spec"]["quality"] == q and d["jobs"]["custom"]["quality"] == q, (q, d["jobs"]["spec"], d["jobs"]["custom"])
        assert d["jobs"]["spec"]["output_prefix"] == ("ps_smooth" if q == "smooth" else "ps_output"), d["jobs"]["spec"]["output_prefix"]
        seen[q] = [set(shown(t["page"])) for t in d["tabs"]]
    for page, gone in ((0, ("cusps and swallowtails too (slower)", "Density-weighted", "Partitions per axis", "Tessellations at once")),
                       (1, ("cusps and swallowtails too (slower)", "Sample points file", "Partitions per axis"))):
        for text in gone:
            assert text in seen["exact"][page], (page, text, "is not there with Exact", sorted(seen["exact"][page]))
            assert text not in seen["smooth"][page], (page, text, "is there with Smooth")
        for text in ("Sites per spacing", "Keep the smooth sheet for zooms"):
            assert not any(t.startswith(text) for t in seen["exact"][page]), (page, text)
            assert any(t.startswith(text) for t in seen["smooth"][page]), (page, text, sorted(seen["smooth"][page]))
    # standard DTFE and 2D have no Smooth: Exact again
    d = dump({"spec": {**spec, "estimator": "dtfe"}, "custom": custom(dim=2)}, 1, 2)
    assert d["jobs"]["spec"]["quality"] == "exact" and d["jobs"]["custom"]["quality"] == "exact", d["jobs"]
    assert not any("Smooth" == t for tab in d["tabs"] for t in shown(tab["page"])), "Smooth is offered"
    words.say("Grids tab, what Smooth shows and Exact does not", sorted(seen["smooth"][0] - seen["exact"][0]))
    words.say("Grids tab, what Smooth hides", sorted(seen["exact"][0] - seen["smooth"][0]))
    words.say("own file, what Smooth shows and Exact does not", sorted(seen["smooth"][1] - seen["exact"][1]))
    words.say("own file, what Smooth hides", sorted(seen["exact"][1] - seen["smooth"][1]))


words.check("Smooth on a simulation: the run scripts' knobs, its own prefix, what it does not go with", t_grids, windows=None)
words.check("Smooth on an own file: the program call, the refusals, the settings kept and read back", t_custom, windows=None)
words.check("that call run for real: the sheet kept, the run read back as Smooth", t_run, windows=None)
words.check("the rows that Smooth hides and its own, the prefix that follows the choice", t_tabs)
raise SystemExit(summary())
