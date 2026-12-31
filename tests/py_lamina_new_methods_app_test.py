"""The app's support for PS-DTFE's newer methods: curved cells on the particle lattice (--ps-elements), per-stream
values (--ps-cell-streams) and their maps, flat tetrahedra (--ps-flat-tets), and the New simulation and Zoom windows.
  * jobs: 'lamina job custom' with the new settings: the program call (no --partition on the lattice paths,
    --ps-subdivide only off its default, the lattice sites, the tiles), the checks (the refusals the binary would make,
    said before the run), the settings kept and read back, the summary;
  * tabs: 'lamina-app --dump-tabs' with those settings: the Grids tab's Cells, Lattice sites, Per-stream values and
    flat-tetrahedra rows show them, enable what applies, and read them back unchanged;
  * runs: the job's own program call run for real on a small lattice (curved cells from the IDs with per-stream
    values; the Delaunay path with per-stream values, a window and flat tetrahedra): the five per-stream maps are
    written, agree with the records (past the cap too), 'lamina streams' makes them again, and 'lamina explore
    outputs' offers them as fields; the Explore tab draws them (lamina-app --explore-steps);
  * DMO: 'lamina-app --dump-dmo': the New simulation window's choices (even particle counts, the -3 run's ICs found
    under the data root; the 1 Gpc boxes; a box set, 'lamina box-set'), typing in it, what it says of a folder with a
    finished, a stopped or another run, the job its Run and Add to queue buttons hand over, and its Use button, which
    sets the Grids tab for curved cells on the run's last snapshot; that job's program call then runs on a mock folder;
  * zoom: the Zoom window: the finished runs of the data root, the clusters of a mock DMO run found by './lamina zoom',
    what a zoom needs, the job its Run button hands over (going on with one that stopped), and its Use button: the
    Grids tab set for the window around the cluster, whose program call then runs.
  * run panel: the lines of lamina's solvers and of a box set on its bar, and these jobs in its queue.
Usage:  python3 tests/py_lamina_new_methods_app_test.py   (exit 0 = pass; needs ./lamina, ./PS-DTFE, ./lamina-app, h5py)"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from _app_golden import AppGolden, outline, plain_env
from _harness import REPO, Skip, check, setup, summary
from _monofonic import stand_in

TMP = Path(setup("lamina_newm_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
PS = Path(os.environ.get("PS_DTFE_BIN") or REPO / "PS-DTFE")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
PYTHON = os.environ.get("PYTHON") or sys.executable
MAPS = ("cellStreams", "cellStreamsMajor", "stream1Den", "stream2Den", "stream1Share")
FIELDS = ("cell_streams", "cell_streams_major", "stream1_density", "stream2_density", "stream1_share")
N, BOX, G = 16, 100.0, 24
words = AppGolden("py_lamina_new_methods_app_test", TMP)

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


def make_snapshots():
    """crossed.hdf5 (InitialCoordinates kept), shuffled.hdf5 (no initial positions, shuffled order), in Mpc/h."""
    d = TMP / "snaps"
    d.mkdir(exist_ok=True)
    src = d / "crossed.hdf5"
    if not src.exists():
        subprocess.run([PYTHON, str(REPO / "tests" / "generate_ps_test_data.py"), "--out", str(src), "--n", str(N),
                        "--box", str(BOX), "--crossed-waves", "--jitter-frac", "0", "--amplitude-factor", "1.4"],
                       check=True, capture_output=True)
        with h5py.File(src) as f, h5py.File(d / "shuffled.hdf5", "w") as g:
            p = np.random.default_rng(3).permutation(f["PartType1/ParticleIDs"].shape[0])
            h = g.create_group("Header")
            for k, v in f["Header"].attrs.items():
                h.attrs[k] = v
            for k in ("Coordinates", "Velocities", "ParticleIDs"):
                g.create_dataset("PartType1/" + k, data=f["PartType1/" + k][:][p])
    return d


def spec(**kw):
    base = {"input_file": str(make_snapshots() / "crossed.hdf5"), "input_type": 105, "dim": 3, "mpc_unit": 1.0,
            "periodic": True, "estimator": "ps", "grid": G, "quality": "exact", "fields": ["density_a", "velocity_a"],
            "output_dir": str(TMP / "out"), "output_name": kw.pop("name", "run")}
    base.update(kw)
    return base


def app_env(**more):
    """The app's (and lamina job's) environment: this repository, the tests' Python, no monofonIC (Windows finds the app's
    libraries through PATH)."""
    return plain_env(TMP, **{"LAMINA_REPO": REPO, "PYTHON": PYTHON, **more})


def bare_path(*first):
    return os.environ["PATH"] if os.name == "nt" else os.pathsep.join([*map(str, first), str(TMP / "plain bin"), "/usr/bin", "/bin"])


def notes():
    """(lines, note): note('a case', d) keeps what a window says in lines, for the golden file, and gives it back."""
    lines = []

    def note(case, d, when="window", of="line"):
        lines.append(f"{case}: {d[when][of]}")
        return d[when][of]
    return lines, note


def lamina_job(specs):
    pr = subprocess.run([str(LAMINA), "job", "custom", "--python", PYTHON, "--now", "2026-01-02 03:04"],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=180, env=app_env())
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def levels(rep, level):
    return [t for lv, t in rep["problems"] if lv == level]


def flag_value(cmd, flag):
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


# ---------------------------------------------------------------- jobs
def t_jobs():
    need(LAMINA)
    s = [spec(elements="quadratic", lattice_sites="ids", cell_streams=8,
              input_file=str(make_snapshots() / "shuffled.hdf5")),
         spec(elements="lattice-linear", subdivide=1, lattice_sites="ids_auto"),
         spec(cell_streams=12, flat_tets=True, window=[20, 70, 20, 70, 20, 70]),
         spec(elements="quadratic", window=[20, 70, 20, 70, 20, 70], periodic=False,
              fields=["density_a", "velocity_a", "velocity_std_a"], subdivide=20),
         spec(elements="quadratic", estimator="dtfe"),
         spec(cell_streams=1),
         spec(cell_streams=16, grid=512),
         spec(elements="quadratic", flat_tets=True),
         spec(elements="cubic", lattice_sites="nearest"),
         spec(elements="quadratic", window=[20, 70, 20, 70, 20, 70], caustics=True,
              fields=["density_a", "velocity_a", "gradient_a", "divergence_a", "dispersion_a"]),
         spec(elements="quadratic", caustics=True, caustic_cusps=True)]
    r = lamina_job(s)
    cmd = [x["command"] for x in r]
    # curved cells from the IDs, per-stream values: no partition, no subdivision at its default, no IC check
    c = cmd[0]
    assert flag_value(c, "--ps-elements") == "quadratic" and "--ps-lattice-ids" in c, c
    assert flag_value(c, "--ps-cell-streams") == "8", c
    assert "--partition" not in c, c
    assert "--ps-subdivide" not in c and "--ps-lattice-tiles" not in c, c
    assert not levels(r[0], "error"), r[0]["problems"]
    # the program alone, then what follows a run
    assert [[Path(st["argv"][0]).name, *st["argv"][1:3]] for st in r[0]["steps"][1:]] == [
        ["PS-DTFE", *c[1:3]], ["lamina", "run", "after"]], r[0]["steps"]
    d = r[0]["dict"]
    assert d["elements"] == "quadratic" and d["lattice_sites"] == "ids" and d["cell_streams"] == 8, d
    assert "subdivide" not in d and "flat_tets" not in d, d
    # straight lattice cells at m = 1, tiles found from the initial positions
    c = cmd[1]
    assert flag_value(c, "--ps-elements") == "lattice-linear" and flag_value(c, "--ps-subdivide") == "1", c
    assert "--ps-lattice-ids" in c and flag_value(c, "--ps-lattice-tiles") == "auto", c
    assert r[1]["dict"]["subdivide"] == 1 and r[1]["dict"]["lattice_sites"] == "ids_auto", r[1]["dict"]
    # the Delaunay path with per-stream values, a window and flat tetrahedra
    c = cmd[2]
    assert "--ps-elements" not in c and flag_value(c, "--ps-cell-streams") == "12" and "--ps-flat-tets" in c, c
    assert "--grid-window" in c, c
    assert not levels(r[2], "error"), r[2]["problems"]
    # the lattice path's refusals, said by the checks
    assert "--ps-elements" not in cmd[4], cmd[4]
    for k, level, n in ((3, "error", 3), (5, "error", 1), (8, "error", 2), (10, "error", 1)):
        assert len(levels(r[k], level)) >= n, (k, level, r[k]["problems"])
    assert not r[6]["problems"], r[6]["problems"]            # (the streams of a whole grid need no more memory than the averages)
    # curved cells in a window with the zoom's fields and caustics: no route flag (each sub-tetrahedron's gradient)
    c = cmd[9]
    assert not levels(r[9], "error"), r[9]["problems"]
    assert "--grid-window" in c and "--ps-caustics" in c and flag_value(c, "--ps-elements") == "quadratic", c
    assert "--face-gradient" not in c and "--per-tet-gradient" not in c, c
    words.say("a run of an own file in curved cells: its summary, what the checks say", [
        line for x, case in zip(r, ("curved, sites from the IDs, 8 streams kept", "straight, one piece, tiles found", "Delaunay, 12 streams, flat tetrahedra",
                                    "curved, an open box, a dispersion, 20 pieces", "curved, but standard DTFE", "one stream kept", "16 streams at 512", "curved, flat tetrahedra",
                                    "cells and sites of no known name", "curved in a window, with caustics", "curved, with cusps"))
        for line in (f"{case}: {x['summary']}", *(f"  {level}: {t}" for level, t in x["problems"]))])
    # read back: the kept settings give the same report
    again = lamina_job([x["dict"] for x in r[:3]])
    assert [x["command"] for x in again] == cmd[:3], "the kept settings do not give the same program call"


# ---------------------------------------------------------------- tabs
def rows(node, out=None):
    """Every form row in a widget dump, in order."""
    out = [] if out is None else out
    if isinstance(node, dict):
        if isinstance(node.get("label"), dict) and "field" in node:
            out.append(node)
        for v in node.values():
            rows(v, out)
    elif isinstance(node, list):
        for v in node:
            rows(v, out)
    return out


def widgets(node, kind=None, out=None):
    out = [] if out is None else out
    if isinstance(node, dict):
        if node.get("kind") and (kind is None or node["kind"] == kind):
            out.append(node)
        for k, v in node.items():
            if k != "items":
                widgets(v, kind, out)
    elif isinstance(node, list):
        for v in node:
            widgets(v, kind, out)
    return out


def app_tabs(custom):
    req = TMP / "tabs.json"
    req.write_text(json.dumps({"jobs": {"custom": custom}, "tabs": [2]}))
    pr = subprocess.run([str(APP), "--dump-tabs", str(req)], capture_output=True, text=True, timeout=300,
                        env=app_env())
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def t_tabs():
    need(LAMINA, APP)
    said = {}
    for c in (spec(elements="lattice-linear", subdivide=3, lattice_sites="ids_auto", cell_streams=24),
              spec(flat_tets=True),
              spec(elements="quadratic", lattice_sites="ids")):
        want = lamina_job([c])[0]["dict"]
        d = app_tabs(want)
        page = d["tabs"][0]["page"]
        r = [x for x in rows(page) if x.get("visible", True)]

        def row(value=None, name=None):
            """The row with a list that has this value, or with the widget of this name."""
            got = [x for x in r if any((value is not None and any(it[1] == value for it in w.get("items", []) if isinstance(it, list)))
                                       or (name and w.get("id") == name) for w in widgets(x["field"]))]
            assert len(got) == 1, (value, name, len(got))
            return got[0]
        lattice = want.get("elements", "delaunay") != "delaunay"
        mine = [row("quadratic"), row(name="cell_streams"), *([row("ids_auto")] if lattice else [])]    # (the sites: hidden)
        cells = widgets(mine[0]["field"])
        combo = [w for w in cells if w["kind"] == "combo"][0]
        spin = [w for w in cells if w["kind"] == "int"][0]
        assert combo["items"][combo["current"]][1] == want.get("elements", "delaunay"), combo
        # (straight cells: the command line's, in the menu only for a job that has them)
        assert ("lattice-linear" in [it[1] for it in combo["items"]]) == (want.get("elements") == "lattice-linear"), combo
        assert spin["value"] == want.get("subdivide", 2) and spin["hidden"] != lattice, spin
        assert lattice == any(it[1] == "ids_auto" for x in r for w in widgets(x["field"]) for it in w.get("items", []) if isinstance(it, list))
        if lattice:
            sites = [w for w in widgets(mine[2]["field"]) if w["kind"] == "combo"][0]
            assert sites["items"][sites["current"]][1] == want["lattice_sites"] and sites["enabled"], sites
        st = widgets(mine[1]["field"])
        tick = [w for w in st if w["kind"] == "check"][0]
        cap = [w for w in st if w["kind"] == "int"][0]
        assert tick["checked"] == bool(want.get("cell_streams", 0)), tick
        assert cap["enabled"] == bool(want.get("cell_streams", 0)), cap
        if want.get("cell_streams"):
            assert cap["value"] == want["cell_streams"], cap
        flat = [w for w in widgets(page, "check") if w.get("id") == "flat_tets"]
        assert len(flat) == 1 and flat[0]["checked"] == bool(want.get("flat_tets")), flat
        got = d["jobs"]["custom"]
        for k in ("elements", "subdivide", "lattice_sites", "cell_streams", "flat_tets"):
            assert got.get(k) == want.get(k), (k, got.get(k), want.get(k))
        said[f"{want.get('elements', 'delaunay')} cells"] = [x for w in (*mine, flat[0]) for x in outline(w)]
    first, *rest = said
    words.say(f"Grids tab, {first}", said[first])
    for k in rest:
        words.say(f"Grids tab, {k}", said[k], beside=f"Grids tab, {first}")


# ---------------------------------------------------------------- runs
def run_command(rep, tag):
    st = [s for s in rep["steps"] if Path(s["argv"][0]).name.startswith("PS-DTFE")]
    assert len(st) == 1, [s["argv"][:2] for s in rep["steps"]]
    argv = st[0]["argv"]
    Path(argv[2]).parent.mkdir(parents=True, exist_ok=True)
    pr = subprocess.run(argv, capture_output=True, text=True, timeout=600, env={**os.environ, **rep["run_env"]})
    (TMP / f"{tag}.log").write_text(pr.stdout + pr.stderr)
    assert pr.returncode == 0, (tag, (pr.stdout + pr.stderr)[-1200:])
    return Path(argv[2])


def maps_from_records(root, shape, cap):
    """The five maps from the records, as cell_stream_maps.h makes them: a cell keeps at most 'cap' records (the last
    one holding the lighter rest), '.a_cellStreams' is the count found."""
    n = np.fromfile(f"{root}.a_stream_n", dtype=np.uint32).astype(np.int64)
    rec = np.fromfile(f"{root}.a_stream_rec", dtype=np.float32).reshape(-1, 5)
    kept = np.minimum(n, cap)
    assert kept.sum() == len(rec), (kept.sum(), len(rec))
    start = np.concatenate([[0], np.cumsum(kept)[:-1]])
    out = {k: np.zeros(n.size) for k in MAPS}
    out["cellStreams"] = n.astype(np.float64)
    for c in np.flatnonzero(kept):
        r = rec[start[c]:start[c] + kept[c]].astype(np.float64)
        rho, vf = r[:, 0], r[:, 1]
        sorted_part = rho if n[c] <= cap else rho[:-1]    # past the cap the last record holds the lighter rest
        assert np.all(np.diff(sorted_part) <= 0), ("records not heaviest first", c, rho)
        out["cellStreamsMajor"][c] = (vf >= 0.05).sum()
        out["stream1Den"][c] = rho[0] / vf[0] if vf[0] > 0 else 0
        out["stream2Den"][c] = rho[1] / vf[1] if kept[c] > 1 and vf[1] > 0 else 0
        out["stream1Share"][c] = rho[0] / rho.sum() if rho.sum() > 0 else 0
    return {k: v.reshape(shape) for k, v in out.items()}


def check_maps(root, cap):
    for m in MAPS:
        assert Path(f"{root}.a_{m}").is_file(), f"no {root}.a_{m}"
    count = np.fromfile(f"{root}.a_cellStreams", dtype=np.float32)
    shape = (count.size,)
    want = maps_from_records(root, shape, cap)
    for m in MAPS:
        got = np.fromfile(f"{root}.a_{m}", dtype=np.float32).astype(np.float64)
        bad = np.abs(got - want[m]) > 1e-5 * np.maximum(1, np.abs(want[m]))
        assert not bad.any(), (m, int(bad.sum()), got[bad][:4], want[m][bad][:4])
    assert (count > 1).any(), "no multi-stream cell in the mock"
    return int((count > cap).sum())


def t_runs():
    need(LAMINA, PS)
    snaps = make_snapshots()
    reps = lamina_job([spec(name="curved", elements="quadratic", lattice_sites="ids", cell_streams=8,
                            input_file=str(snaps / "shuffled.hdf5")),
                       spec(name="delaunay", cell_streams=8, flat_tets=True, window=[25, 75, 25, 75, 25, 75])])
    capped = {}
    for rep, tag in zip(reps, ("curved", "delaunay")):
        assert not levels(rep, "error"), rep["problems"]
        root = run_command(rep, tag)
        log = (TMP / f"{tag}.log").read_text()
        assert "per-stream maps:" in log and "were not written" not in log, log[-900:]
        capped[tag] = check_maps(root, 8)
        # lamina streams on a copy finds the cap from the files and makes the same maps
        again = TMP / "again"
        again.mkdir(exist_ok=True)
        for sfx in (".a_stream_n", ".a_stream_rec", ".a_den"):
            (again / (root.name + sfx)).write_bytes(Path(f"{root}{sfx}").read_bytes())
        pr = subprocess.run([str(LAMINA), "streams", str(again / root.name)], capture_output=True, text=True, timeout=120)
        assert pr.returncode == 0, pr.stderr
        for m in MAPS:
            assert (again / f"{root.name}.a_{m}").read_bytes() == Path(f"{root}.a_{m}").read_bytes(), (tag, m)
    assert capped["curved"] > 0, "the mock has no cell over the cap: the cap is untested"
    outs = json.loads(subprocess.run([str(LAMINA), "explore", "outputs", "--root", str(TMP / "no-root"),
                                      "--dir", str(TMP / "out")], capture_output=True, text=True, timeout=120,
                                     env={**os.environ, "LAMINA_REPO": str(REPO)}).stdout)
    assert len(outs) >= 2, [o.get("title") for o in outs]
    for o in outs:
        missing = [f for f in FIELDS if f not in o["fields"]]
        assert not missing, (o.get("title"), missing, o["fields"])
        pf = o["per_field"]["stream1_density"]
        assert pf["log"], pf
        assert not o["per_field"]["cell_streams"]["log"], o["per_field"]["cell_streams"]
    words.say("Explore, the per-stream fields", [outs[0]["per_field"][x]["label"]["stored"] for x in FIELDS])


def t_explore():
    need(APP)
    root = TMP / "out" / "curved"
    if not Path(f"{root}.a_stream1Den").is_file():
        raise Skip("the runs check made no maps")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(root)},
                                       {"set": {"field": "cell_streams"}, "dump": True},
                                       {"set": {"field": "stream1_density"}, "dump": True},
                                       {"set": {"field": "stream1_share"}, "dump": True}]}))
    pr = subprocess.run([str(APP), "--root", str(TMP / "no-root"), "--dir", str(TMP / "out"), "--explore-steps", str(f)],
                        capture_output=True, text=True, timeout=600,
                        env=app_env(LAMINA_ANALYSIS_CACHE=TMP / "cache"))
    assert pr.returncode == 0, pr.stderr[-1500:]
    d = [x for x in json.loads(pr.stdout) if "map" in x]
    assert len(d) == 3 and all(x["output"] == str(root) for x in d), [(x.get("output"), x["map"]["field"]) for x in d]
    for dump in d:
        missing = [x for x in FIELDS if x not in dump["fields"]]
        assert not missing, (missing, dump["fields"])
    for dump, (field, sfx, log) in zip(d, (("cell_streams", "cellStreams", False),
                                           ("stream1_density", "stream1Den", True),
                                           ("stream1_share", "stream1Share", False))):
        m = dump["map"]
        assert m["field"] == field and m["log"] == log, (m["field"], m["log"], field)
        a = np.fromfile(f"{root}.a_{sfx}", dtype=np.float32).reshape(G, G, G)
        plane = np.array([np.nan if v is None else v for v in m["plane"]], float)
        np.testing.assert_allclose(plane, a[m["index"]].astype(float).ravel(), rtol=1e-6)


# ---------------------------------------------------------------- DMO run
def dump_dmo(req, env=None):
    p = TMP / "dmo.json"
    p.write_text(json.dumps(req))
    pr = subprocess.run([str(APP), "--dump-dmo", str(p)], capture_output=True, text=True, timeout=300,
                        env=app_env(**{"PATH": bare_path(), "LAMINA_VERBOSE": "1", **(env or {})}))
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def mock_dmo(folder):
    """A run folder as Gadget-4 and monofonIC leave it: output/snapshot_00N.hdf5 and ics/ics.hdf5 (Mpc/h)."""
    src = make_snapshots() / "crossed.hdf5"
    (folder / "output").mkdir(parents=True, exist_ok=True)
    (folder / "ics").mkdir(exist_ok=True)
    with h5py.File(src) as f:
        hdr = dict(f["Header"].attrs)
        x, v, q = (f["PartType1/" + k][:] for k in ("Coordinates", "Velocities", "InitialCoordinates"))
        ids = f["PartType1/ParticleIDs"][:]
    p = np.random.default_rng(5).permutation(len(ids))
    for name, coords, vel in (("output/snapshot_000.hdf5", q, v * 0), ("output/snapshot_001.hdf5", x, v),
                              ("ics/ics.hdf5", q, v * 0)):
        with h5py.File(folder / name, "w") as g:
            h = g.create_group("Header")
            for k, a in hdr.items():
                h.attrs[k] = a
            g.create_dataset("PartType1/Coordinates", data=coords[p])
            g.create_dataset("PartType1/Velocities", data=vel[p])
            g.create_dataset("PartType1/ParticleIDs", data=(ids[p] - 1).astype(np.uint64))


def button(d, name, when="window"):
    """'on', 'off' or 'hidden': a button of the window that --dump-dmo printed."""
    b = d[when]["buttons"][name]
    return "hidden" if b["hidden"] else "on" if b["enabled"] else "off"


def codes(d):
    return [it[1] for w in widgets(d["dialog"], "combo") if w.get("id") == "code" for it in w["items"]]


def shown(d, name):
    """Whether the row of this field is there."""
    return any(w.get("id") == name and not w["hidden"] for w in widgets(d["dialog"]))


def stand_in_programs():
    """A folder with programs named monofonIC, Gadget4 and mpirun: the window only looks whether they are there."""
    d = TMP / "programs"
    d.mkdir(exist_ok=True)
    for n in ("monofonIC", "Gadget4", "mpirun"):
        (d / n).write_text("#!/bin/sh\nexit 1\n")
        (d / n).chmod(0o755)
    return {"PATH": bare_path(d)}


def t_dmo():
    need(LAMINA, APP)
    have = stand_in_programs()
    lines, note = notes()
    root = TMP / "data"
    ics = root / "TNG100" / "TNG100-3-Dark" / "TNG100-3-Dark_ics.hdf5"
    ics.parent.mkdir(parents=True)
    ics.write_bytes(b"")
    want = {"data_root": str(root), "sim": "TNG100", "particles": 121, "redshifts": "0, 1", "folder": str(TMP / "dmo"), "ics_only": True}
    d = dump_dmo({**want, "run": True})
    a = d["argv"]
    assert a[:3] == ["lamina", "dmo", str(TMP / "dmo")], a
    assert a[a.index("--sim") + 1] == "TNG100" and a[a.index("--particles") + 1] == "122", a   # odd -> even
    assert a[a.index("--redshifts") + 1] == "0,1" and "--ics-only" in a, a
    assert a[a.index("--code") + 1] == "pm", a                                # the particle-mesh run by default
    assert a[a.index("--check") + 1] == str(ics), a
    assert note("the window's title", d, of="title"), d["window"]
    assert button(d, "run") == "off" and button(d, "queue") == "off" and "job" not in d, d["window"]       # no monofonIC on this PATH
    assert note("no monofonIC", d) and shown(d, "monofonic"), d["window"]
    assert button(d, "use") == "hidden" and button(d, "zoom") == "hidden", d["window"]                     # no snapshots yet
    # with the programs there: the same job from Run and from Add to queue
    d = dump_dmo({**want, "queue": True, "run": True}, env=have)
    j = d["job"]
    assert d["window"]["line"] == "" and j == d["queued"] and not j["problems"] and not shown(d, "monofonic"), d["window"]
    # a path chosen while it was missing stays in sight until the window opens again
    found = str(Path(have["PATH"].split(os.pathsep)[0]) / "monofonIC")
    r = dump_dmo({**want, "later": [{"monofonic": found}]})
    assert button(r, "run") == "on" and shown(r, "monofonic") and flag_value(r["argv"], "--monofonic") == found, r["window"]
    assert not shown(dump_dmo({**want, "monofonic": "/nowhere/monofonIC", "later": [{"monofonic": found}], "grab": str(TMP / "window.png")}), "monofonic")
    assert j["kind"] == "dmo" and [s["argv"][0] for s in j["steps"]] == ["mkdir", str(REPO / "lamina")], j
    assert j["steps"][1]["argv"][1:] == a[1:] and j["steps"][1]["tee"] == str(TMP / "dmo" / "dmo.runlog"), j
    assert note("queued", d, "after"), d["after"]
    assert not (TMP / "dmo").exists()                                        # what it needs is asked without writing
    # while another job runs only the queue is offered; the same run is not started or queued twice
    d = dump_dmo({**want, "busy": True}, env=have)
    assert button(d, "run") == "off" and button(d, "queue") == "on" and note("another job runs", d), d["window"]
    for going in ("running", "waiting"):
        d = dump_dmo({**want, "going": going}, env=have)
        assert button(d, "run") == button(d, "queue") == "off" and note(f"this run {going}", d), d["window"]
    # typing: 910 is 910 and an odd number is made even once it is typed out; Return presses no button
    d = dump_dmo({"make": "gpc", "type": {"particles": "910"}, "run": True}, env=have)            # (Run pressed while typing)
    a = d["job"]["steps"][1]["argv"]
    assert flag_value(a, "--particles") == "910" and a[2].endswith("Gpc-910"), a
    d = dump_dmo({"sim": "TNG300", "type": {"particles": "455\n", "redshifts": "0,1\n", "folder": "/nowhere/run\n"}}, env=have)
    assert flag_value(d["argv"], "--particles") == "456" and flag_value(d["argv"], "--redshifts") == "0,1", d["argv"]
    assert d["argv"][2] == "/nowhere/run" and "job" not in d and "queued" not in d, d
    # what the run needs, in the window's words; a mistake is said, not run
    d = dump_dmo({"sim": "TNG300", "folder": str(TMP / "needs")}, env=have)
    assert note("what a run needs", d, of="needs"), d["window"]
    d = dump_dmo({"sim": "TNG300", "folder": str(TMP / "needs")}, env={**have, "LAMINA_RAM_GB": "18", "LAMINA_FREE_GB": "10"})
    assert note("... with less memory", d, of="needs") and button(d, "run") == "on", d["window"]
    # the initial conditions alone: their memory, not that of a run
    d = dump_dmo({"sim": "TNG300", "folder": str(TMP / "needs"), "ics_only": True}, env=have)
    assert "13.6" in note("... its initial conditions only", d, of="needs"), d["window"]
    rows = [w.get("id") for w in widgets(d["dialog"])]
    full = dump_dmo({"sim": "TNG300", "folder": str(TMP / "needs"), "ics_only": True}, env={**have, "LAMINA_FREE_DISK_GB": "0.01"})
    assert "choose fewer particles or another disk" in full["window"]["needs"], full["window"]
    assert not shown(d, "redshifts") and shown(dump_dmo({"sim": "TNG300"}, env=have), "redshifts") and rows.index("ics_only") < rows.index("code"), rows
    d = dump_dmo({"sim": "TNG300", "redshifts": "0; 1", "folder": str(TMP / "needs"), "ics_only": True}, env=have)
    assert button(d, "run") == "on" and "0; 1" not in d["window"]["line"], "a mistake in a row that is hidden"
    d = dump_dmo({"sim": "TNG300", "redshifts": "0; 1", "folder": str(TMP / "needs")}, env=have)
    assert note("redshifts '0; 1'", d) and button(d, "run") == "off", d["window"]
    # a redshift from before the start, for one box and for a set
    for make in ({"make": "dmo"}, {"make": "gpc"}, {"make": "set"}):
        for z in ("0, 200", "127"):
            d = dump_dmo({**make, "redshifts": z, "folder": str(TMP / "needs")}, env=have)
            assert z[-3:] in note(f"{make['make']}, redshifts {z}", d) and button(d, "run") == button(d, "queue") == "off", (make, d["window"])
            assert d["window"]["needs"] == "", (make, d["window"])
    assert button(dump_dmo({"make": "set", "redshifts": "126", "folder": str(TMP / "needs")}, env=have), "run") == "on"
    assert not (TMP / "needs").exists()
    # Gadget-4 is offered for a folder that names it only, and goes again with the folder; its program is asked for then
    waits = TMP / "dmo-gadget4"
    waits.mkdir()
    (waits / "dmo.json").write_text(json.dumps({"sim": "TNG100", "particles": 64, "seed": 5463, "code": "gadget4", "redshifts": [0], "rcut": 6.0}))
    g = dump_dmo({"folder": str(waits), "gadget": "/nowhere/Gadget4"}, env=have)
    assert codes(g) == ["pm", "tree", "gadget4"] and shown(g, "gadget") and note("no Gadget-4", g) and button(g, "run") == "off", g["window"]
    assert flag_value(g["argv"], "--code") == "gadget4" and flag_value(g["argv"], "--gadget4") == "/nowhere/Gadget4", g["argv"]
    g = dump_dmo({"folder": str(waits), "gadget": str(TMP)}, env=have)      # (its folder)
    assert note("... a folder given for it", g), g["window"]
    g = dump_dmo({"folder": str(waits), "run": True}, env=have)
    a = g["job"]["steps"][1]["argv"]
    assert g["job"]["spec"]["code"] == flag_value(a, "--code") == "gadget4" and flag_value(a, "--rcut") == "6" and "--gadget4" not in a and not shown(g, "gadget"), g
    for later in ([], [{"folder": str(waits)}, {"folder": str(TMP / "dmo")}]):
        p = dump_dmo({"data_root": str(root), "sim": "TNG100", "code": "tree", "folder": str(TMP / "dmo"), "gadget": "/nowhere/Gadget4", "later": later}, env=have)
        assert codes(p) == ["pm", "tree"] and p["would"]["spec"]["code"] == "tree" and "--gadget4" not in p["argv"] and not shown(p, "gadget"), (later, p["argv"])
        assert p["window"]["line"] == "", p["window"]
    # a run that stopped goes on with the settings it was started with, whatever the rows say, and needs no monofonIC
    stopped = TMP / "dmo-stopped"
    (stopped / "pm").mkdir(parents=True)
    (stopped / "pm/restart.hdf5").write_bytes(b"")
    (stopped / "dmo.json").write_text(json.dumps({"sim": "TNG100", "particles": 64, "seed": 5463, "code": "pm", "redshifts": [1, 0]}))
    r = dump_dmo({"sim": "TNG300", "folder": str(stopped), "run": True})
    assert r["job"]["steps"][1]["argv"][1:] == ["dmo", str(stopped), "--sim", "TNG100", "--particles", "64", "--code", "pm", "--continue"], r["job"]
    assert note("a run that stopped", r) and not shown(r, "monofonic"), r["window"]
    assert flag_value(r["argv"], "--sim") == "TNG100" and flag_value(r["argv"], "--redshifts") == "1,0", r["argv"]       # (the rows show them)
    r = dump_dmo({"folder": str(stopped), "code": "tree"}, env=have)
    note("... under another code", r)
    assert flag_value(r["argv"], "--code") == "pm", r["window"]
    # every choice's rows are there in full (Qt gives a row no height when hidden rows and a wrapped text share a form)
    for more in ({"make": "dmo"}, {"make": "gpc"}, {"make": "set"}, {"make": "set", "redshifts": "0; 1"}, {"folder": str(waits), "gadget": "/nowhere/Gadget4"},
                 {"folder": str(stopped)}):
        d = dump_dmo({"data_root": str(root), **more, "grab": str(TMP / "window.png")}, env=have)
        assert d["cut"] == [], (more, d["cut"])
    # the presets: the -3 run's count, even, per simulation
    for sim, n in (("TNG300", 624), ("TNG50", 540)):
        a = dump_dmo({"sim": sim})["argv"]
        assert a[a.index("--particles") + 1] == str(n) and a[2].endswith(f"Lamina/{sim}-DMO-{n}"), a
    # an earlier version's folder in the home folder: used where only that is there, and for the run that is in it
    for there, want in ((("DTFE-output",), "DTFE-output/TNG300-DMO-624"), (("DTFE-output/TNG300-twin-624", "Lamina"), "DTFE-output/TNG300-twin-624"),
                        (("Lamina/TNG300-twin-624", "Lamina/TNG300-DMO-624"), "Lamina/TNG300-DMO-624"),
                        (("DTFE-output", "Lamina"), "Lamina/TNG300-DMO-624"),
                        (("Lamina/Makefile",), "Lamina-data/TNG300-DMO-624")):         # (the program's own source folder is no place for data)
        home = Path(tempfile.mkdtemp(dir=TMP))
        for d in there:
            (home / d).mkdir(parents=True)
        a = dump_dmo({"sim": "TNG300"}, env={"HOME": str(home)})["argv"]
        assert a[2] == str(home / want), (there, a[2])
    # TNG300's initial conditions are found to check against, and go again with another box
    root300 = TMP / "data300"
    own = root300 / "TNG300" / "TNG300-3-Dark" / "TNG300-3-Dark_ics.hdf5"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"")
    a = dump_dmo({"sim": "TNG300", "data_root": str(root300)})["argv"]
    assert flag_value(a, "--check") == str(own), a
    assert a[2] == str(root300 / "TNG300/TNG300-DMO-624"), a      # beside the box it belongs to
    own.rename(own.parent / "elsewhere")                                      # (or in the folder's ics folder)
    (own.parent / "ics").mkdir()
    (own.parent / "ics/ics.hdf5").write_bytes(b"")
    assert flag_value(dump_dmo({"sim": "TNG300", "data_root": str(root300)})["argv"], "--check") == str(own.parent / "ics/ics.hdf5")
    # the 1 Gpc box, also with its 910^3 particles; a seed of its own is lamina dmo's to pick
    for n, more in ((624, {}), (910, {"particles": 910})):
        g = dump_dmo({"sim": "Gpc", "data_root": str(root300), **more})
        a = g["argv"]
        assert a[a.index("--sim") + 1] == "Gpc" and a[a.index("--particles") + 1] == str(n), a
        assert a[a.index("--code") + 1] == "pm" and "--check" not in a and a[2] == str(root300 / f"Gpc/Gpc-{n}"), a
    # more than one box: a 'lamina box-set' job
    s = dump_dmo({"sim": "TNG300", "boxes": 8, "keep": "tables", "redshifts": "1,0", "folder": str(TMP / "a set"), "run": True}, env=have)
    a = s["argv"]
    assert a[:5] == ["lamina", "box-set", str(TMP / "a set"), "--boxes", "8"], a
    assert flag_value(a, "--sim") == "TNG300" and flag_value(a, "--keep") == "tables" and flag_value(a, "--redshifts") == "1,0", a
    assert "--check" not in a and "--reuse-ics" not in a and s["job"]["steps"][1]["argv"][1:] == a[1:], s["job"]
    lines.append("a set's job: " + s["job"]["summary"])
    note("what a set needs", s, of="needs")
    # a set that is there: its own settings, and what it kept unless another choice is made; a larger number adds boxes
    (TMP / "a set").mkdir()
    (TMP / "a set" / "set.json").write_text(json.dumps({**SET, "sim": "TNG100", "box_mpc_h": 75.0, "box_mpc": 75 / 0.6774, "particles": 128, "redshifts": [1, 0], "keep": "all"}))
    d = dump_dmo({"make": "set", "folder": str(TMP / "a set"), "later": [{"boxes": 9}]}, env=have)
    a = d["argv"]
    assert "--keep" not in a and flag_value(a, "--boxes") == "9" and flag_value(a, "--sim") == "TNG100" and flag_value(a, "--particles") == "128", a
    assert note("a set that is there, more boxes asked for", d) and button(d, "run") == "on", d["window"]
    lines.append("what a set can keep: " + " | ".join(it[0] for w in widgets(d["dialog"], "combo") if w.get("id") == "keep" for it in w["items"]))
    a = dump_dmo({"make": "set", "folder": str(TMP / "a set"), "later": [{"keep": "tables"}]})["argv"]
    assert flag_value(a, "--keep") == "tables", a
    d = dump_dmo({"make": "set", "folder": str(TMP / "a set"), "type": {"particles": "64"}, "run": True}, env=have)      # (Run pressed while typing)
    assert note("a set that is there, other particles", d, "after") and not d["after"]["buttons"]["run"]["enabled"] and "job" not in d, d["after"]
    d = dump_dmo({"make": "dmo", "folder": str(TMP / "a set")}, env=have)
    assert note("a DMO run into a set's folder", d) and button(d, "run") == "off", d["window"]
    # its density grid: as the particles need until another is chosen, which stays; what it takes is asked with it
    many = {"make": "set", "folder": str(TMP / "a new set")}
    for more, n in (({}, "1024"), ({"particles": 256}, "512"), ({"particles": 910}, "1024"), ({"grid": 256, "particles": 910}, "256"), ({"grid": 512, "later": [{"sim": "TNG50"}]}, "512"),
                    ({"later": [{"particles": 128}]}, "256")):
        d = dump_dmo({**many, **more}, env=have)
        assert flag_value(d["argv"], "--grid") == n and d["would"]["spec"]["grid"] == int(n), (more, d["argv"])
    for grid, free in ((256, "60"), (1024, "60"), (1024, "20")):
        d = dump_dmo({**many, "keep": "grids", "particles": 256, "later": [{"wait": True}, {"grid": grid}]}, env={**have, "LAMINA_RAM_GB": "64", "LAMINA_FREE_GB": free})
        assert button(d, "run") == "on" and note(f"what a set needs, a density grid of {grid}" + (", little memory" if free == "20" else ""), d, of="needs"), d["window"]
    # its choice does not carry over to a new folder
    a = dump_dmo({"make": "set", "folder": str(TMP / "a set"), "later": [{"folder": str(TMP / "a new set")}]})["argv"]
    assert flag_value(a, "--keep") == "snapshots" and flag_value(a, "--redshifts") == "0", a
    a = dump_dmo({"sim": "TNG300", "boxes": 1})["argv"]
    assert a[1] == "dmo", a
    a = dump_dmo({"sim": "TNG300", "boxes": 5})["argv"]
    assert a[2].endswith("TNG300-box-set-624"), a
    # the Use button on a finished run: the Grids tab's own-file job, curved cells from the IDs, run for real
    folder = TMP / "dmo-done"
    mock_dmo(folder)
    (folder / "dmo.json").write_text(json.dumps({"sim": "TNG300", "redshifts": [1, 0], "cosmology": {"h": 0.6774}}))
    d = dump_dmo({"folder": str(folder), "use": True}, env=have)
    assert note("a finished run", d) and button(d, "run") == button(d, "queue") == "off", d["window"]
    assert button(d, "use") == button(d, "zoom") == "on", d["window"]
    # (nor from a terminal: a finished run is not written over)
    pr = subprocess.run([str(LAMINA), "dmo", str(folder), "--sim", "TNG300", "--particles", "24", "--write-only"], capture_output=True, text=True, timeout=60)
    assert pr.returncode == 1 and "holds a DMO run's snapshots already" in pr.stderr, pr.stderr
    assert json.loads((folder / "dmo.json").read_text())["redshifts"] == [1, 0]
    u = d["use"]
    c = u["custom"]
    assert c["input_file"] == str(folder / "output" / "snapshot_001.hdf5"), c["input_file"]
    assert c["elements"] == "quadratic" and c["lattice_sites"] == "ids" and abs(c["mpc_unit"] - 0.6774) < 1e-9, c
    assert c["lagrangian"] == "separate" and c["lagrangian_file"] == str(folder / "ics" / "ics.hdf5"), c
    # (the page's fields that curved cells write are kept: the density, velocity, gradient family and dispersion)
    lattice_fields = {"density_a", "velocity_a", "gradient_a", "divergence_a", "shear_a", "vorticity_a", "dispersion_a"}
    assert c["output_dir"] == str(folder / "snapdir_099") and c["output_name"] == "ps_output" and c["fields"][:2] == ["density_a", "velocity_a"], c
    assert set(c["fields"]) <= lattice_fields, c["fields"]
    cmd = u["command"]
    assert flag_value(cmd, "--ps-elements") == "quadratic" and "--ps-lattice-ids" in cmd, cmd
    assert flag_value(cmd, "--ps-lagrangian-input") == str(folder / "ics" / "ics.hdf5"), cmd
    rep = lamina_job([{**c, "grid": G}])[0]
    assert not levels(rep, "error"), rep["problems"]
    out = run_command(rep, "dmo")
    den = np.fromfile(f"{out}.a_den", dtype=np.float32)
    assert den.size == G ** 3 and abs(den.mean() - 1) < 1e-4, (den.size, den.mean())
    # after a zoom's window: the whole box, at a size for the whole box; a size without a window stays the user's own
    c = dump_dmo({"folder": str(folder), "use": True, "custom": {"window": [1, 2, 1, 2, 1, 2], "grid": 8192}}, env=have)["use"]["custom"]
    assert c["window"] == [] and c["grid"] == 512, c
    c = dump_dmo({"folder": str(folder), "use": True, "custom": {"grid": 640}}, env=have)["use"]["custom"]
    assert c["window"] == [] and c["grid"] == 640, c
    words.say("New simulation window", lines)


def t_folders():
    """What the window makes of a folder that holds something: the rows show a run's settings with its folder and the user's own
    without it, nothing is written over, and what a click would do is said before it."""
    need(LAMINA, APP)
    have = stand_in_programs()
    top = TMP / "folders"
    lines, note = notes()

    def run(name, *there, **settings):
        d = top / name
        for f in there:
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_bytes(b"")
        d.mkdir(parents=True, exist_ok=True)
        if settings:
            (d / "dmo.json").write_text(json.dumps({"redshifts": [0], "code": "pm", **settings}))
        return str(d)

    def rows(d):
        return {w["name"]: w.get("text", w.get("value")) for w in widgets(d["dialog"]) if w.get("name")}
    # a run's settings come with its folder and go with it: typing on past a run's folder leaves the user's own box
    run("run1", "output/snapshot_000.hdf5", sim="TNG50", particles=540, code="tree")
    d = dump_dmo({"sim": "TNG300", "particles": 910, "later": [{"folder": str(top / "run1")}, {"folder": str(top / "run10")}]}, env=have)
    a = d["argv"]
    assert (flag_value(a, "--sim"), flag_value(a, "--particles"), flag_value(a, "--code")) == ("TNG300", "910", "pm"), a
    lines.append("a finished run: " + d["lines"][0])
    assert d["lines"][0] and d["lines"][1] == "", d["lines"]
    # a folder of the other choice: said, nothing taken from it, nothing written into it
    gpc = run("gpc", sim="Gpc", particles=910)
    tng = run("tng", sim="TNG100", particles=456)
    d = dump_dmo({"sim": "TNG300", "folder": gpc, "later": [{"wait": True}, {"make": "gpc"}]}, env=have)
    lines.append("a DMO run into a 1 Gpc box's folder: " + d["lines"][0])
    assert d["lines"][0] and flag_value(d["argv"], "--particles") == "910", d["lines"]
    assert json.loads((top / "gpc/dmo.json").read_text())["sim"] == "Gpc" and not (top / "gpc/ics").exists()
    assert button(d, "run") == "on" and note("... as a 1 Gpc box", d), d["window"]
    d = dump_dmo({"make": "gpc", "folder": tng}, env=have)
    assert note("a 1 Gpc box into a DMO run's folder", d) and button(d, "run") == "off", d["window"]
    for marker in ("quijote.json", "zoom.json"):
        other = run("other " + marker, marker)
        d = dump_dmo({"sim": "TNG300", "folder": other}, env=have)
        assert note(f"a folder with {marker}", d) and button(d, "run") == "off", d["window"]
        assert button(d, "use") == "hidden" and d["window"]["needs"] == "", d["window"]
    # a finished or stopped zoom is no DMO run
    zoom = Path(run("a zoom", "output/snapshot_000.hdf5"))
    (zoom / "zoom.json").write_text(json.dumps({"redshifts": [0], "code": "tree"}))
    d = dump_dmo({"folder": str(zoom)}, env=have)
    assert note("a finished zoom's folder", d) and button(d, "use") == button(d, "zoom") == "hidden", d["window"]
    # 'Check against' follows the box that comes with a folder
    root = top / "root"
    for sim in ("TNG300", "TNG100"):
        run(f"root/{sim}/{sim}-3-Dark", f"{sim}-3-Dark_ics.hdf5")
    a = dump_dmo({"data_root": str(root), "sim": "TNG300", "folder": tng}, env=have)["argv"]
    assert flag_value(a, "--sim") == "TNG100" and flag_value(a, "--check").endswith("TNG100-3-Dark_ics.hdf5"), a
    # a stopped run under rows of another box: neither run nor named as that box
    stopped = run("stopped", "pm/restart.hdf5", sim="TNG300", particles=624)
    d = dump_dmo({"folder": stopped, "later": [{"sim": "TNG100"}]}, env=have)
    assert note("a stopped run of another box", d) and button(d, "queue") == "off", d["window"]
    # a count that is typed and leads to a stopped run's folder: shown first, run with a second click
    run("root/TNG300/TNG300-DMO-512", "pm/restart.hdf5", sim="TNG300", particles=512, redshifts=[5, 2, 1], seed=4242)
    want = {"data_root": str(root), "sim": "TNG300", "particles": 456, "type": {"particles": "512"}}
    for name in ("run", "queue"):
        d = dump_dmo({**want, name: True}, env=have)
        assert "job" not in d and "queued" not in d and note(f"a count typed that leads to a stopped run, then {name}", d, "after"), d["after"]
    # settings written in a terminal, also with options that the window does not show: Run keeps them all, and lamina dmo takes them
    own = top / "own"
    subprocess.run([str(LAMINA), "dmo", str(own), "--sim", "Gpc", "--seed", "4242", "--particles", "32", "--code", "pm", "--redshifts", "1,0.3333333", "--w0", "-0.7",
                    "--pm-steps", "40", "--pm-factor", "2", "--write-only"], check=True, capture_output=True)
    d = dump_dmo({"make": "gpc", "folder": str(own), "run": True}, env=have)
    a = d["argv"]
    assert note("settings written in a terminal", d), d["window"]
    assert [flag_value(a, o) for o in ("--seed", "--w0", "--pm-steps", "--pm-factor", "--redshifts")] == ["4242", "-0.7", "40", "2", "1,0.3333333"], a
    was = json.loads((own / "dmo.json").read_text())
    subprocess.run([str(LAMINA), *a[1:], "--write-only"], check=True, capture_output=True)
    assert json.loads((own / "dmo.json").read_text()) == was, (was, a)
    assert dump_dmo({"make": "gpc", "folder": str(own), "later": [{"wait": True}]}, env=have)["window"]["needs"]
    d = dump_dmo({"make": "gpc", "folder": str(own), "later": [{"particles": 64}]}, env=have)       # (not written over with other ones)
    assert note("... and another count", d) and button(d, "run") == "off", d["window"]
    # how far a run got that kept nothing to go on from; the steps are the particle-mesh code's only
    for made in (["ics/ics.hdf5"], ["ics/ics.hdf5", "pm/run.log"]):
        begun = run(f"begun {len(made)}", *made, sim="TNG300", particles=32, pm_steps=80)
        d = dump_dmo({"folder": begun, "later": [{"code": "tree"}, {"code": "pm"}]}, env=have)
        lines.append(f"{made[-1]} there, as another code's run: {d['lines'][0]}")
        assert note(f"{made[-1]} there", d) and button(d, "run") == "on", (d["lines"], d["window"])
    d = dump_dmo({"folder": begun, "later": [{"particles": 64}]}, env=have)                       # (the window's own settings again: with another count)
    assert button(d, "run") == "on", d["window"]
    # initial conditions made here before, for these settings: Run starts from them, without monofonIC
    if sys.platform != "win32":
        ready = str(top / "ready")
        subprocess.run([str(LAMINA), "dmo", ready, "--sim", "TNG300", "--particles", "24", "--code", "pm", "--pm-steps", "5", "--ics-only", "--monofonic",
                        str(stand_in(top / "monofonIC"))], check=True, capture_output=True)
        d = dump_dmo({"folder": ready, "ics_only": True})
        assert note("initial conditions made, those only", d) and button(d, "run") == button(d, "queue") == "off" and d["window"]["needs"] == "" and not shown(d, "monofonic"), d["window"]
        assert button(d, "use") == button(d, "zoom") == button(d, "plots") == "hidden", d["window"]
        d = dump_dmo({"folder": ready, "later": [{"code": "tree"}]})
        assert note("... for another code", d) and button(d, "run") == "off" and shown(d, "monofonic"), d["window"]
        d = dump_dmo({"folder": ready, "later": [{"particles": 32}]})
        assert button(d, "run") == "off" and "Initial" not in d["window"]["needs"], d["window"]
        d = dump_dmo({"folder": ready, "run": True})
        assert note("... and the run", d) and note("... what it needs", d, of="needs") and not shown(d, "monofonic"), d["window"]
        subprocess.run(d["job"]["steps"][1]["argv"], check=True, capture_output=True, env=app_env(PATH=bare_path()))
        assert button(dump_dmo({"folder": ready}), "use") == "on"
    more = run("more steps", sim="TNG300", particles=32, pm_steps=200)
    d = dump_dmo({"folder": more, "later": [{"particles": 64}]}, env=have)
    assert note("another run's settings", d) and button(d, "run") == "off", d["window"]
    d = dump_dmo({"folder": run("swift", sim="TNG300", particles=32, code="swift")}, env=have)
    assert note("settings for SWIFT", d) and button(d, "run") == "off", d["window"]
    # a folder without its whole path would be another one for the run panel
    d = dump_dmo({"folder": "myrun", "later": [{"wait": True}]}, env=have)
    assert note("a folder without its whole path", d) and button(d, "run") == "off" and not Path("myrun").exists(), d["window"]
    small = run("own size", sim="custom", particles=32, box_mpc_h=50, seed=7, zstart=127, lpt_order=2)
    a = dump_dmo({"sim": "TNG300", "folder": small, "run": True}, env=have)["argv"]
    assert [flag_value(a, o) for o in ("--sim", "--box", "--seed")] == ["custom", "50", "7"], a
    # a run that another program is in the middle of (a terminal's): not started a second time
    if sys.platform != "win32":
        import fcntl
        live = Path(run("live", "pm/restart.hdf5", "output/snapshot_000.hdf5", sim="TNG300", particles=64, redshifts=[1, 0]))
        with open(live / ".running", "w") as f:
            f.write("lamina dmo, process 4321\n")
            f.flush()
            fcntl.flock(f, fcntl.LOCK_EX)
            for make in ("dmo", "set"):
                d = dump_dmo({"make": make, "folder": str(live), "run": True}, env=have)
                assert "4321" in note(f"a run of a terminal's going there, {make}", d) and "job" not in d and button(d, "run") == button(d, "queue") == "off", d["window"]
        d = dump_dmo({"folder": str(live)}, env=have)
        assert note("... it has stopped", d) and button(d, "run") == "on", d["window"]
    # a stopped Gadget-4 run goes on with the Gadget-4 of the window
    g4 = run("g4", "output/restartfiles/restart.0", sim="TNG300", particles=16, code="gadget4")
    d = dump_dmo({"folder": g4, "gadget": str(Path(have["PATH"].split(os.pathsep)[0]) / "Gadget4"), "run": True}, env=have)
    a = d["job"]["steps"][1]["argv"]
    assert "--continue" in a and flag_value(a, "--gadget4").endswith("/Gadget4"), a
    # files of a stopped run of another code than dmo.json names were left by an earlier run: the folder's own code goes on
    for left, own, on in (("pm", "tree", {}), ("tree", "pm", {}), ("pm", "pm", {"code": "tree", "continued_with": "pm"})):
        both = run(f"{left} beside {own} {len(on)}", f"{left}/restart.hdf5", f"{own}/restart.hdf5", sim="TNG300", particles=16, **({"code": own} | on))
        d = dump_dmo({"folder": both, "run": True}, env=have)
        assert "job" in d, (left, own, d["window"])
        a = d["job"]["steps"][1]["argv"]
        assert "--continue" in a and flag_value(a, "--code") == own, a
    # redshifts with spaces between them
    for typed, z in (("1 0.5 0", "1,0.5,0"), (" 1, 0.5 ,0 ", "1,0.5,0"), ("1,,0", None), ("1;0", None), ("1 x", None)):
        d = dump_dmo({"sim": "TNG300", "folder": str(top / "z"), "redshifts": typed}, env=have)
        assert (button(d, "run") == "on" and flag_value(d["argv"], "--redshifts") == z) if z else (button(d, "run") == "off" and d["window"]["line"]), (typed, d["window"], d["argv"])
    (top / "root2").mkdir()
    # another data folder while the window is open: its default folder, the count as it was chosen
    d = dump_dmo({"data_root": str(root), "sim": "TNG50", "particles": 910, "later": [{"data_root": str(top / "root2")}]}, env=have)
    assert d["argv"][2] == str(top / "root2/TNG50/TNG50-DMO-910") and flag_value(d["argv"], "--particles") == "910", d["argv"]
    # what a run needs is asked again when the user comes back (an answer of before stays until then)
    asked = {"data_root": str(root), "make": "set", "folder": str(top / "set0"), "later": [
        {"files": {str(top / "set0/box-1001/output/other.hdf5"): ""}, "look": True}, {"wait": True}, {"files": {str(top / "set0/box-1001"): None}, "look": True}]}
    d = dump_dmo({**asked, "later": asked["later"][:2]}, env=have)
    assert note("a set's folder with other files in it", d, of="needs") and button(d, "run") == button(d, "queue") == "off", d["window"]
    d = dump_dmo(asked, env=have)
    assert note("... they are gone", d, of="needs") and button(d, "run") == "on", d["window"]
    want = {"sim": "TNG300", "folder": str(top / "new"), "queue": True}
    assert note("in the queue", dump_dmo(want, env=have), "after")
    words.say("New simulation window, a folder that holds something", lines)
    for code in ("pm", "tree"):
        words.say(f"New simulation window, 1 Gpc box, {code}", dump_dmo({"make": "gpc", "code": code, "data_root": str(top / "root2")}, env=have)["dialog"],
                  beside="New simulation window, 1 Gpc box, pm" if code == "tree" else None)
    words.say("New simulation window, a set", dump_dmo({"make": "set", "data_root": str(top / "root2")}, env=have)["dialog"])
    words.say("New simulation window, a DMO run", dump_dmo({"data_root": str(top / "root2")}, env=have)["dialog"])


SET = {"made_by": "lamina box-set", "sim": "TNG300", "box_mpc_h": 205.0, "box_mpc": 205 / 0.6774, "particles": 64, "pm_steps": 80, "pm_factor": 0, "grid": 256,
       "velocity": True, "redshifts": [0], "smooth_mpc": [5.91], "seeds": [1001, 1002, 1003], "keep": "grids"}       # as lamina box-set writes set.json


def t_locale():
    """A system whose numbers have a decimal comma: redshifts, the unit and the window of a finished run are read as everywhere."""
    need(APP, LAMINA)
    have = {**stand_in_programs(), "LC_ALL": "nl_NL.UTF-8"}
    names = subprocess.run(["locale", "-a"], capture_output=True, text=True).stdout.lower().replace("-", "")
    if "nl_nl.utf8" not in names:
        if not shutil.which("localedef") or subprocess.run(["localedef", "-i", "nl_NL", "-f", "UTF-8", str(TMP / "nl_NL.UTF-8")], capture_output=True).returncode > 1:
            raise Skip("no locale with a decimal comma here")
        have["LOCPATH"] = str(TMP)
    done = TMP / "comma-dmo"
    mock_dmo(done)
    (done / "dmo.json").write_text(json.dumps({"sim": "TNG300", "redshifts": [1, 0], "cosmology": {"h": 0.6774}}))
    d = dump_dmo({"sim": "TNG300", "folder": str(TMP / "comma"), "redshifts": "0, 0.5"}, env=have)
    assert button(d, "run") == "on" and flag_value(d["argv"], "--redshifts") == "0,0.5", d["window"]
    d = dump_dmo({"folder": str(done), "use": True}, env=have)
    assert abs(d["use"]["custom"]["mpc_unit"] - 0.6774) < 1e-9 and flag_value(d["use"]["command"], "--mpc-unit") == "0.6774", d["use"]["command"]


def t_sets():
    """A box set that is there: how much of it is done, what a smaller choice deletes, a size of its own."""
    need(LAMINA, APP)
    have = stand_in_programs()
    lines, note = notes()

    def a_set(name, done, streams=(), **more):
        d = TMP / "sets" / name
        z = more.get("redshifts", [0])
        for seed in SET["seeds"][:done]:
            box = d / f"box-{seed}"
            (box / "tables").mkdir(parents=True)
            (box / "dmo.json").write_text(json.dumps({"sim": "custom", "code": "pm", "seed": seed, "box_mpc_h": 205.0, "particles": 64, "pm_steps": 80, "pm_mesh": 192,
                                                       "zstart": 127, "redshifts": z, **{k: v for k, v in more.items() if k == "cosmology"}}))
            for w in ("population", "profiles", "voids", *streams):
                with h5py.File(box / f"tables/z{z[0]:.2f}_s5.91_{w}.h5", "w") as f:
                    f.attrs["n_grid"], f.attrs["catalogue_coarsen"] = np.int64(128), np.int64(2)
        d.mkdir(parents=True, exist_ok=True)
        (d / "set.json").write_text(json.dumps({**SET, **more}))
        return str(d)
    part, full, every, own = a_set("part", 2), a_set("full", 3), a_set("every", 3, keep="all"), a_set("own", 0, sim="custom", box_mpc_h=70.0, box_mpc=70 / 0.6774)
    d = dump_dmo({"make": "set", "folder": part}, env=have)
    assert note("two of three done", d) and button(d, "run") == "on", d["window"]
    d = dump_dmo({"make": "set", "folder": full}, env=have)
    assert note("all done", d) and button(d, "run") == button(d, "queue") == "off", d["window"]
    assert button(d, "plots") == "on" and button(d, "use") == button(d, "zoom") == "hidden", d["window"]
    d = dump_dmo({"make": "set", "folder": full, "later": [{"boxes": 5}]}, env=have)
    assert note("... two more asked for", d) and button(d, "run") == "on" and "--keep" not in d["argv"], d
    # a smaller choice deletes files of the boxes that are done: said, and the choice is the set's own until the user makes another,
    # also when the folder came before 'Box set' or the set was made meanwhile
    d = dump_dmo({"make": "set", "folder": full, "later": [{"keep": "tables"}]}, env=have)
    kept = note("... less to be kept", d)
    assert flag_value(d["argv"], "--keep") == "tables" and button(d, "run") == "on", d
    for keep in ("grids", "snapshots", "tables"):
        d = dump_dmo({"make": "set", "folder": every, "later": [{"keep": keep}]}, env=have)
        note(f"everything kept, now {keep}", d)
    d = dump_dmo({"make": "set", "folder": part, "later": [{"boxes": 2}], "queue": True}, env=have)            # (box-set makes all of the set's)
    lines.append("queued: " + d["queued"]["summary"])
    for steps in ([{"folder": full}, {"make": "set"}], [{"make": "set"}, {"folder": full}, {"files": {full + "/set.json": None}, "look": True},
                                                        {"files": {full + "/set.json": Path(full, "set.json").read_text()}, "look": True}]):
        d = dump_dmo({"later": steps}, env=have)
        assert "--keep" not in d["argv"] and flag_value(d["argv"], "--boxes") == "3" and d["window"]["line"] != kept, d["argv"]
        note("all done, the folder and the choice in another order", d)
    # settings with a redshift that no box can start from do not keep the folder
    early = a_set("early", 0, redshifts=[200])
    d = dump_dmo({"make": "set", "folder": early, "later": [{"redshifts": "0"}]}, env=have)
    note("a redshift that no box can start from", d)
    assert button(d, "run") == "on" and flag_value(d["argv"], "--redshifts") == "0", d["window"]
    # a set of a size of its own (lamina box-set --box) can grow here too
    d = dump_dmo({"make": "set", "folder": own, "later": [{"boxes": 4}], "grab": str(TMP / "window.png"), "queue": True}, env=have)
    assert "--sim" not in d["argv"] and button(d, "run") == "on" and note("a size of its own", d, of="needs"), d["window"]
    lines += ["queued: " + d["queued"]["summary"], *(f"its box: {w['text']}" for w in widgets(d["dialog"], "combo") if w.get("id") == "sim")]
    # its density grid comes with its folder, also one that is not offered, and goes with it; another one is refused
    coarse = a_set("coarse", 0, grid=96)
    grids = [[it[0] for w in widgets(d["dialog"], "combo") if w.get("id") == "grid" for it in w["items"]] + [flag_value(d["argv"], "--grid")]
             for d in (dump_dmo({"make": "set", "later": later}, env=have) for later in ([{"folder": coarse}], [{"folder": coarse}, {"folder": full}], [{"folder": coarse}, {"folder": coarse + "1"}]))]
    offered = ["256³", "512³", "1024³"]
    assert grids == [[*offered, "96³", "96"], [*offered, "256"], [*offered, "1024"]], grids
    d = dump_dmo({"make": "set", "folder": coarse, "later": [{"grid": 512}]}, env=have)
    assert note("... another density grid", d) and button(d, "run") == "off", d["window"]
    d = dump_dmo({"make": "set", "folder": own, "later": [{"sim": "TNG100"}]}, env=have)
    assert note("... another box chosen", d) and button(d, "run") == "off", d["window"]
    # the same boxes without dark energy too: what is left to do, both parts of the job, their figures, and what stands in the way
    lone, second = a_set("lone", 3), "lone-no-dark-energy"
    nothing = {"cosmology": {"Omega_L": 0.0, "w0": -1.0, "wa": 0.0}, "redshifts": [0.275072], "pair": "../lone"}       # (as far grown as the first set today)
    d = dump_dmo({"make": "set", "folder": lone, "later": [{"no_dark_energy": True}], "queue": True}, env=have)
    assert note("also without dark energy", d) and button(d, "run") == "on" and shown(d, "no_dark_energy"), d["window"]
    lines.append("queued: " + d["queued"]["summary"])
    pair = ["box-set", lone + "-no-dark-energy", "--pair", lone, "--no-dark-energy", "--boxes", "3", "--keep", "grids"]
    steps = [s["argv"] for s in d["queued"]["steps"]]              # (nothing to do in the first set: it is left alone)
    assert steps[0] == ["mkdir", "-p", lone + "-no-dark-energy"] and steps[1][1:] == pair and len(steps) == 2, steps
    new, fewer = str(TMP / "sets/none yet"), str(TMP / "sets/part")
    d = dump_dmo({"make": "set", "folder": new, "no_dark_energy": True, "boxes": 4, "later": [{"wait": True}], "queue": True}, env={**have, "LAMINA_RAM_GB": "64"})
    assert button(d, "run") == "on" and note("a new set with and without dark energy", d, of="needs"), d["window"]
    steps = [s["argv"] for s in d["queued"]["steps"]]
    assert steps[0] == ["mkdir", "-p", new, new + "-no-dark-energy"] and steps[1][1:3] == ["box-set", new] and steps[2][2:5] == [new + "-no-dark-energy", "--pair", new], steps
    d = dump_dmo({"make": "set", "folder": fewer, "later": [{"no_dark_energy": True}, {"boxes": 2}], "queue": True}, env=have)
    steps = [s["argv"] for s in d["queued"]["steps"]]              # (a smaller number removes no box: the first set has three, and so does the second)
    assert note("... fewer boxes than the set has", d) and flag_value(steps[2], "--boxes") == "3", steps
    d = dump_dmo({"make": "set", "folder": str(TMP / "sets/near"), "no_dark_energy": True, "boxes": 4, "redshifts": "-0.98,-0.97"}, env=have)
    assert note("two redshifts that nearly meet without dark energy", d) and button(d, "run") == "off", d["window"]
    a_set(second, 1, **nothing)
    d = dump_dmo({"make": "set", "folder": lone}, env=have)             # (ticked: the second set is there)
    assert note("... one of them made", d) and button(d, "run") == "on" and d["would"]["spec"]["no_dark_energy"], d["window"]
    shutil.rmtree(TMP / "sets" / second)
    there = a_set(second, 3, **nothing)
    d = dump_dmo({"make": "set", "folder": lone, "press": "plots"}, env=have)
    assert note("... all of them", d) and button(d, "run") == "off" and button(d, "plots") == "on" and d["plots"] == there, d
    assert dump_dmo({"make": "set", "folder": full, "press": "plots"}, env=have)["plots"] == full
    d = dump_dmo({"make": "set", "folder": lone, "later": [{"keep": "tables"}]}, env=have)
    assert note("... less to be kept of both", d) and button(d, "run") == "on", d["window"]
    d = dump_dmo({"make": "set", "folder": there}, env=have)
    assert note("the second set by itself", d) and not shown(d, "no_dark_energy") and button(d, "run") == "off", d["window"]
    d = dump_dmo({"make": "set", "later": [{"no_dark_energy": True}, {"folder": there}, {"boxes": 4}]}, env=have)         # (ticked before: it means nothing there)
    assert not shown(d, "no_dark_energy") and button(d, "run") == "on" and "--pair" not in str(d["would"]["steps"]), d["would"]
    if sys.platform != "win32":
        import fcntl
        with open(Path(there) / ".running", "w") as f:
            f.write("lamina box-set, process 4321\n")
            f.flush()
            fcntl.flock(f, fcntl.LOCK_EX)
            d = dump_dmo({"make": "set", "folder": lone}, env=have)
            assert "4321" in note("the second set is being made elsewhere", d) and button(d, "run") == "off", d["window"]
    shutil.rmtree(there)
    a_set(second, 1, **{**nothing, "grid": 512})
    d = dump_dmo({"make": "set", "folder": lone}, env=have)
    assert note("a second set on another grid", d) and button(d, "run") == "off", d["window"]
    shutil.rmtree(there)
    # a set that counts its streams is done once every box has done so
    for name, streams in (("uncounted", ()), ("counted", ("multistream",))):
        d = dump_dmo({"make": "set", "folder": a_set(name, 3, streams, multistream_mpc=14.19)}, env=have)
        assert note(f"a set whose streams are {name}", d) and button(d, "run") == ("off" if streams else "on"), d["window"]
    (TMP / "sets" / second).mkdir()
    (TMP / "sets" / second / "dmo.json").write_text(json.dumps({"sim": "TNG300", "redshifts": [0]}))
    d = dump_dmo({"make": "set", "folder": lone, "later": [{"no_dark_energy": True}]}, env=have)
    assert note("another simulation in the second set's place", d) and button(d, "run") == "off", d["window"]
    words.say("New simulation window, a set that is there", lines)


def panel(flag, req):
    """The run panel's texts after a job ('--run-steps') or a queue ('--run-queue') has run in it."""
    p = TMP / "panel.json"
    p.write_text(json.dumps(req))
    pr = subprocess.run([str(APP), flag, str(p)], capture_output=True, text=True, timeout=300,
                        env=app_env(LAMINA_GUI_NO_NOTIFY="1", PATH=bare_path()))
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout.strip().splitlines()[-1])


def t_run_panel():
    """The simulations in the run panel: what the solvers and a box set print moves the bar; the queue keeps their settings
    and says why one cannot run."""
    need(LAMINA, APP)

    said = []

    def shown(case, *lines):
        d = panel("--run-steps", {"steps": [{"label": "a run", "argv": ["sh", "-c", 'printf "%s\\n" "$@"; sleep 20', "sh", *lines, "stop here"], "env": {}, "tee": "", "after": ""}],
                                  "grids_sim": "", "total_snaps": 0, "total_known": False, "stop_when": "stop here", "then": True})["then"]
        left = re.sub(r" \(done ~\d\d:\d\d\)$", "", d["clock"].partition(" · ")[2])
        said.append(f"{case}: {d['snap_label']} | {left} | {d['bar'][4]}")
        return d["bar"]
    pm = "  pm: step 12 of 80, a = 0.0183 (z = 53.7), 5 s so far, about 103 s left"
    bar = shown("the particle-mesh code", "lamina dmo: ...", pm)
    assert bar[:3] == [0, 80, 12], bar
    bar = shown("the tree code", "  tree: step 140, z = 1.21, 3 of 9 levels, 45% of ln a")
    assert bar[:3] == [0, 100, 45], bar
    bar = shown("a box of a set", "lamina box-set: box 3 of 8 (seed 1003)", pm)
    assert bar[1] == 80, bar
    bar = shown("... its voids", "lamina box-set: box 3 of 8 (seed 1003)", pm, "lamina box-set: seed 1003, z = 0.50: the voids at 5.91 Mpc")
    assert bar[1] == 0, bar
    words.say("the run panel during a simulation: where it is, what is left, the bar", said)
    done = TMP / "queue-done"
    (done / "output").mkdir(parents=True)
    (done / "output/snapshot_000.hdf5").write_bytes(b"")
    (done / "dmo.json").write_text(json.dumps({"sim": "TNG100", "particles": 32, "redshifts": [0], "code": "pm"}))
    spec = {"sim": "TNG100", "particles": 32, "folder": str(done), "redshifts": "0", "code": "pm", "boxes": 1, "keep": "snapshots",
            "check": "", "ics_only": False, "monofonic": "monofonIC", "gadget": "Gadget4"}
    entry = {"kind": "dmo", "spec": spec, "title": "DMO of TNG100, 32³ particles", "state": "waiting", "note": ""}
    gadget = {**entry, "spec": {**spec, "folder": str(TMP / "queue-gadget4"), "code": "gadget4", "gadget": "/opt/Gadget4"}}      # (an earlier version's)
    zoom = {"kind": "zoom", "spec": {"dmo": str(done), "halo": 2, "snapshot": 0, "refine": 2, "folder": str(TMP / "queue-zoom"), "redshifts": "0", "figures": False},
            "title": "a zoom", "state": "waiting", "note": ""}
    pr = subprocess.run([str(LAMINA), "job", "queue"], input=json.dumps([entry, zoom, {**entry, "spec": {**spec, "particles": "32"}}, gadget]),
                        capture_output=True, text=True, timeout=60, env=app_env())
    e = json.loads(pr.stdout)["entries"]
    assert all(x["ok"] for x in e) and e[0]["dict"]["spec"] == spec and e[1]["dict"]["spec"] == zoom["spec"], e
    assert "--code gadget4 --gadget4 /opt/Gadget4" in e.pop()["detail"], e
    assert "lamina dmo" in e[0]["detail"] and "--halo 2" in e[1]["detail"], e
    old = [{**entry, "kind": "twin", "title": "Twin of TNG100, 32³ particles"}, {**zoom, "spec": {("twin" if k == "dmo" else k): v for k, v in zoom["spec"].items()}}]
    pr = subprocess.run([str(LAMINA), "job", "queue"], input=json.dumps(old), capture_output=True, text=True, timeout=60, env=app_env())
    assert [x["dict"] for x in json.loads(pr.stdout)["entries"]] == [x["dict"] for x in e[:2]], pr.stdout         # (saved before 2027)
    d = panel("--run-queue", {"queue": [entry], "wait": False, "stop_on_fail": True})
    assert d["after"]["rows"][0]["text"] and d["panel"]["status"], d
    words.say("simulations in the queue: a finished one, a zoom, a number that is none; the first run", [
        *(x["detail"] for x in e), d["after"]["rows"][0]["text"], d["panel"]["status"]])


def clump_dmo(folder, n=24, box=60.0):
    """A finished run with two clusters: n^3 lattice sites, those within 6 (4) spacings of two centres put in r^-2
    balls of 200 times the critical density."""
    g = np.arange(n) * box / n
    q = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    rng = np.random.default_rng(8)
    x = np.mod(q + 0.02 * rng.normal(size=q.shape), box)
    for c, reach in (((15.0, 15.0, 15.0), 6), ((45.0, 40.0, 35.0), 4)):
        inside = ((q - np.array(c)) ** 2).sum(1) < (reach * box / n) ** 2
        r = rng.uniform(0, 1.6 * reach * box / n / (200 / 0.3089) ** (1 / 3), inside.sum())
        u = rng.normal(size=(inside.sum(), 3))
        x[inside] = np.array(c) + u / np.sqrt((u**2).sum(1))[:, None] * r[:, None]
    for name, z, at in (("ics/ics.hdf5", 127.0, np.mod(q + 1e-3, box)), ("output/snapshot_000.hdf5", 0.0, x)):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(folder / name, "w") as h:
            hd = h.create_group("Header")
            for k, v in (("BoxSize", box), ("Time", 1 / (1 + z)), ("Redshift", z), ("NumFilesPerSnapshot", 1), ("Omega0", 0.3089),
                         ("OmegaLambda", 0.6911), ("HubbleParam", 0.6774)):
                hd.attrs[k] = v
            hd.attrs["NumPart_ThisFile"] = hd.attrs["NumPart_Total"] = np.array([0, n**3, 0, 0, 0, 0], np.uint64)
            hd.attrs["MassTable"] = np.array([0, 27.7536627 * 0.3089 * (box / n) ** 3, 0, 0, 0, 0])
            h["PartType1/Coordinates"] = at
            h["PartType1/Velocities"] = np.zeros((n**3, 3), np.float32)
            h["PartType1/ParticleIDs"] = np.arange(1, n**3 + 1, dtype=np.uint32)


def t_zoom():
    need(LAMINA, APP)
    if LAMINA != REPO / "lamina":
        raise Skip("the dialog runs the repo's own lamina")
    lines, note = notes()
    data = TMP / "zoom-data"
    dmo = data / "TNG300" / "clump-dmo"
    clump_dmo(dmo)
    (dmo / "dmo.json").write_text(json.dumps({"sim": "TNG300", "particles": 24, "box_mpc_h": 60.0, "redshifts": [0], "cosmology": {"h": 0.6774}}))
    # the data root's finished runs are there to choose; nothing is run before a cluster is chosen
    d = dump_dmo({"zoom": {"data_root": str(data)}})
    assert [t[1] for t in d["dmos"]] == [str(dmo)], d["dmos"]
    lines.append("a run to choose: " + d["dmos"][0][0])
    assert d["clusters"] == [] and note("no clusters yet", d) and button(d, "run") == button(d, "queue") == "off", d["window"]
    d = dump_dmo({"zoom": {"data_root": str(TMP / "nowhere")}})
    assert d["dmos"] == [] and note("no runs", d) and button(d, "find") == "off", d
    d = dump_dmo({"zoom": {"dmo": str(dmo), "find": True, "row": 1, "refine": 2, "redshifts": "0, 1", "estimate": True, "run": True, "queue": True, "grab": str(TMP / "window.png")}})
    rows = d["clusters"]
    assert d.get("cut", []) == [], d["cut"]
    assert len(rows) == 2 and d["searches"] == 0 and d["searched"] == 1, d
    m = [float(r[0]) for r in rows]
    x = [float(v) for v in rows[0][3].split(",")]                 # (in Mpc, as every length in the window)
    assert m[0] > 2 * m[1] > 0 and abs(x[0] * 0.6774 - 15) < 0.8 and rows[0][4] == "\u2013", rows
    assert note("what a zoom needs", d, of="needs"), d["window"]
    assert "lamina" not in d["window"]["needs"], d["window"]
    assert button(d, "run") == "on" and button(d, "use") == "hidden", d["window"]
    folder = dmo.with_name("clump-dmo-zoom-halo2-2x")      # (beside its run)
    j = d["job"]
    a = j["steps"][1]["argv"]
    assert j == d["queued"] and j["kind"] == "zoom" and [s["argv"][0] for s in j["steps"][:2]] == ["mkdir", str(LAMINA)], j
    assert j["steps"][2]["argv"][1:] == [str(REPO / "python/plot/plot_zoom.py"), str(folder), "--map"], j
    assert a[1:3] == ["zoom", str(dmo)] and flag_value(a, "--halo") == "2" and flag_value(a, "--refine") == "2", a
    assert flag_value(a, "--redshifts") == "0,1" and flag_value(a, "--out") == str(folder) and flag_value(a, "--snapshot") == "0", a
    assert j["steps"][1]["tee"] == str(folder / "zoom.runlog") and not folder.exists(), j
    # the clusters found once are there at once the next time
    d = dump_dmo({"zoom": {"dmo": str(dmo)}})
    assert d["clusters"] == rows and d["searched"] == 0 and d["folder"].endswith("clump-dmo-zoom-halo1-4x"), d
    lines.append("beside the table: " + d["note"])
    # an answer of 'Work it out' for another choice than the one shown is dropped
    d = dump_dmo({"zoom": {"dmo": str(dmo), "refine": 2, "later": [{"click": "estimate"}, {"refine": 4}, {"wait": True}]}})
    assert d["window"]["needs"] == "" and button(d, "estimate") == "on", d["window"]
    # a zoom that is refused cannot be started, until its settings are others: the answer goes with them
    # (this box starts at z = 49: from its initial conditions alone, the window learns it only then)
    late = TMP / "late" / "late-dmo"
    shutil.copytree(dmo, late)
    with h5py.File(late / "ics/ics.hdf5", "a") as h:
        h["Header"].attrs["Time"] = 1 / 50
    asked = [{"click": "estimate"}, {"wait": True}]
    for more, on in (([], "off"), ([{"redshifts": "0"}], "on"), ([{"folder": str(TMP / "elsewhere")}], "on"), ([{"refine": 4}], "on")):
        d = dump_dmo({"zoom": {"dmo": str(late), "refine": 2, "redshifts": "60", "later": asked + more}})
        assert button(d, "run") == button(d, "queue") == on, (more, d["window"])
        if not more:
            note("a zoom refused", d, of="needs")
        assert (d["window"]["needs"] == "") == (on == "on"), (more, d["window"])
    (late / "dmo.json").write_text(json.dumps({**json.loads((late / "dmo.json").read_text()), "zstart": 49}))
    d = dump_dmo({"zoom": {"dmo": str(late), "redshifts": "60"}})
    assert note("redshift 60", d) and button(d, "run") == "off", d["window"]
    # nor does it stay beside the folder of another zoom, or when the table starts at its first cluster again
    held = TMP / "a stopped zoom"
    (held / "tree").mkdir(parents=True)
    (held / "tree/restart.hdf5").write_bytes(b"")
    (held / "zoom.json").write_text(json.dumps({"parent": {"folder": str(dmo)}, "target": {"halo": 2}, "refine": 2, "redshifts": [1, 0], "code": "tree"}))
    for step in ({"folder": str(held)}, {"click": "find"}):
        d = dump_dmo({"zoom": {"dmo": str(dmo), "refine": 2, "later": [{"click": "estimate"}, {"wait": True}, step, {"wait": True}]}})
        assert d["window"]["needs"] == "", (step, d["window"])
    # another data folder: its own runs, not the one of before that nobody chose
    other = TMP / "zoom-data 2"
    shutil.copytree(dmo, other / "TNG300/other-dmo")
    d = dump_dmo({"zoom": {"data_root": str(data), "later": [{"data_root": str(other)}, {"wait": True}]}})
    assert [t[1] for t in d["dmos"]] == [str(other / "TNG300/other-dmo")] and d["folder"].startswith(str(other)), d
    d = dump_dmo({"zoom": {"data_root": str(data), "dmo": str(other / "TNG300/other-dmo"), "later": [{"data_root": str(TMP / "nowhere")}, {"wait": True}]}})
    assert [t[1] for t in d["dmos"]] == [str(other / "TNG300/other-dmo")], d["dmos"]       # (one from elsewhere stays)
    # a run that finishes during a search is in the list after it
    (other / "TNG300/other-dmo/clusters_000.json").unlink()
    ended = {str(other / "TNG300/later-dmo" / f): "" for f in ("ics/ics.hdf5", "output/snapshot_000.hdf5")}
    ended[str(other / "TNG300/later-dmo/dmo.json")] = (dmo / "dmo.json").read_text()
    d = dump_dmo({"zoom": {"data_root": str(other), "later": [{"click": "find"}, {"files": ended, "ended": True}, {"wait": True}]}})
    assert len(d["dmos"]) == 2 and len(d["clusters"]) == 2, d
    # a DMO run that has not finished cannot be zoomed in on: its clusters are not the last ones yet
    half = data / "TNG300" / "half-dmo"
    clump_dmo(half)
    (half / "dmo.json").write_text(json.dumps({"sim": "TNG300", "particles": 24, "box_mpc_h": 60.0, "code": "pm", "redshifts": [1, 0], "cosmology": {"h": 0.6774}}))
    d = dump_dmo({"zoom": {"data_root": str(data)}})
    assert [t[1] for t in d["dmos"]] == [str(dmo)], d["dmos"]
    d = dump_dmo({"zoom": {"dmo": str(half), "find": True}})
    assert note("a run that has not finished", d) and button(d, "run") == button(d, "find") == "off", d["window"]
    # a window that stays open: the run that finished meanwhile is there, and a table of another snapshot than the last is made again
    last = {str(half / "dmo.json"): json.dumps({"sim": "TNG300", "particles": 24, "box_mpc_h": 60.0, "code": "pm", "redshifts": [0], "cosmology": {"h": 0.6774}})}
    d = dump_dmo({"zoom": {"data_root": str(data), "later": [{"files": last, "ended": True}, {"wait": True}]}})
    assert [t[1] for t in d["dmos"]] == [str(dmo), str(half)] and d["clusters"] == rows, d["dmos"]
    # why a search found nothing stays there for a user who was elsewhere
    d = dump_dmo({"zoom": {"dmo": str(half), "later": [{"files": {str(half / "output/snapshot_000.hdf5"): "no longer HDF5", str(half / "clusters_000.json"): None}}, {"click": "find"}, {"wait": True}, {"look": True}]}})
    assert d["clusters"] == [] and len(d["note"]) > 10, d["note"]
    # another simulation's folder is no zoom's: nothing finished, nothing that goes on, nothing to draw
    d = dump_dmo({"zoom": {"dmo": str(dmo), "folder": str(dmo)}})
    assert note("another simulation's folder", d) and button(d, "use") == button(d, "draw") == "hidden" and button(d, "run") == "off", d["window"]
    # a run that stopped: Run goes on with it, no cluster needed, and it is named as what it is
    (folder / "tree").mkdir(parents=True)
    (folder / "tree/restart.hdf5").write_bytes(b"")
    (folder / "zoom.json").write_text(json.dumps({"parent": {"folder": str(dmo)}, "target": {"halo": 2}, "refine": 2, "redshifts": [1, 0], "code": "tree"}))
    r = dump_dmo({"zoom": {"dmo": str(dmo), "folder": str(folder), "run": True}})
    assert r["job"]["steps"][1]["argv"][1:] == ["zoom", str(folder), "--continue"], r
    assert note("a zoom that stopped", r), r["window"]
    lines.append("... its job: " + r["job"]["summary"])
    assert flag_value(r["job"]["steps"][1]["argv"], "--halo") is None, r["job"]
    # its initial conditions only (stopped early): it goes on too. One made for Gadget-4 does not: run_zoom.sh is its own way
    z = json.loads((folder / "zoom.json").read_text())
    (folder / "tree/restart.hdf5").unlink()
    (folder / "ics").mkdir()
    (folder / "ics/ics.hdf5").write_bytes(b"")
    r = dump_dmo({"zoom": {"dmo": str(dmo), "folder": str(folder), "run": True}})
    assert r["job"]["steps"][1]["argv"][1:] == ["zoom", str(folder), "--continue"], r
    (folder / "output/restartfiles").mkdir(parents=True)
    (folder / "zoom.json").write_text(json.dumps({**z, "code": "gadget4"}))
    r = dump_dmo({"zoom": {"dmo": str(dmo), "folder": str(folder), "run": True}})
    assert "Gadget-4" in note("a zoom for Gadget-4", r) and "job" not in r and button(r, "run") == "off", r["window"]
    # a finished one: the Grids tab in the window around its cluster, run for real; finer than 4096 cells in a window only
    done = TMP / "zoom-done"
    mock_dmo(done)
    with h5py.File(done / "output/snapshot_001.hdf5", "a") as h, h5py.File(done / "ics/ics.hdf5") as q:
        h["PartType1/InitialCoordinates"] = q["PartType1/Coordinates"][:]
    window = [30.0, 60.0, 45.0, 75.0, 10.0, 40.0]
    with h5py.File(done / "output/snapshot_001.hdf5") as h:
        box = float(h["Header"].attrs["BoxSize"])
    (done / "zoom.json").write_text(json.dumps({"window": {"grid": 80, "mpc_h": window}, "box_mpc_h": box, "redshifts": [1, 0]}))
    d = dump_dmo({"zoom": {"dmo": str(dmo), "folder": str(done), "use": True}})
    assert note("a finished zoom", d) and button(d, "run") == "off" and button(d, "draw") == "on", d["window"]
    for busy, where in ((False, "job"), (True, "queued")):                    # its profile and map once more, now or behind another job
        f = dump_dmo({"zoom": {"dmo": str(dmo), "folder": str(done), "busy": busy, "press": "draw"}})[where]
        assert [s["argv"][1:] for s in f["steps"]] == [[str(REPO / "python/plot/plot_zoom.py"), str(done), "--map"]], f
        assert f["spec"]["figures"] is True and not f["problems"], f
    lines.append("... its figures: " + f["summary"])
    c = d["use"]["custom"]
    assert c["input_file"] == str(done / "output/snapshot_001.hdf5") and c["grid"] == 80, c
    # (the window in Mpc, a cube of whole cells: here a cell's tenth inside each edge)
    side = box / 0.6774 / 80
    assert np.allclose(np.round(np.array(c["window"]) / side), np.round(np.array(window) / (box / 80)))
    assert np.allclose(np.array(c["window"]) / side, np.round(np.array(window) / (box / 80)) + np.tile([0.1, -0.1], 3), atol=1e-6)
    assert abs(c["mpc_unit"] - 0.6774) < 1e-9, c
    assert c.get("elements", "delaunay") == "delaunay" and c["lagrangian"] == "file" and c["output_dir"] == str(done / "snapdir_099") and c["output_name"] == "ps_output", c
    assert "--grid-window" in d["use"]["command"] and "--ps-lattice-ids" not in d["use"]["command"], d["use"]["command"]
    rep = lamina_job([c])[0]
    assert not levels(rep, "error"), rep["problems"]
    out = run_command(rep, "zoom")
    den = np.fromfile(f"{out}.a_den", dtype=np.float32)
    assert den.size == 24**3 and 0.05 < den.mean() < 20, (den.size, den.mean())
    fine, whole = (lamina_job([{**c, "grid": 20000, "window": w}])[0] for w in (c["window"], []))
    assert len(levels(whole, "error")) == len(levels(fine, "error")) + 1, (fine["problems"], whole["problems"])
    words.say("Zoom window", lines)
    words.say("Zoom window, its rows", dump_dmo({"zoom": {"data_root": str(TMP / "nowhere")}})["dialog"])


def main():
    words.check("lamina job custom with curved cells, lattice sites, per-stream values, flat tetrahedra: program call, "
                "checks, kept settings, summary", t_jobs, required=True, windows=None)
    words.check("the Grids tab's Cells, Lattice sites, Per-stream values and flat-tetrahedra rows: shown, enabled, read "
                "back (lamina-app --dump-tabs)", t_tabs, windows=None)
    words.check("the job's program call run on a lattice: curved cells from the IDs and the Delaunay path with a window, "
                "the five per-stream maps written and equal to the records, offered by lamina explore outputs", t_runs,
                required=True, windows=None)
    words.check("the Explore tab draws the per-stream maps of the curved-cell run (count, heaviest stream's density on a log "
                "scale, its share): the planes are the files' (lamina-app --explore-steps)", t_explore, windows=None)
    words.check("the New simulation window: its choices, typing, finished, stopped and other runs' folders, the jobs of Run and Add to queue, its Use "
                "button's Grids job run on a mock DMO run (lamina-app --dump-dmo)", t_dmo, windows=None)
    words.check("the New simulation window and what its folder holds: a run's settings come and go with it, other simulations, stopped runs, "
                "settings written, the data folder changed (lamina-app --dump-dmo)", t_folders, windows=None)
    check("the windows on a system whose numbers have a decimal comma", t_locale)
    words.check("a box set that is there: how much is done, what a smaller choice deletes, a size of its own (lamina-app --dump-dmo)", t_sets, windows=None)
    words.check("simulations in the run panel: the solvers' steps on the bar, the queue's entries, a finished run is not run again (lamina-app "
                "--run-steps, --run-queue)", t_run_panel, windows=None)
    words.check("the Zoom window: the runs to choose, a DMO run's clusters, what a zoom needs, the job, going on with one, and the Grids tab around "
                "the cluster, run on a mock zoom (lamina-app --dump-dmo)", t_zoom, windows=None)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
