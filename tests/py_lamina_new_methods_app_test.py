"""The app's support for PS-DTFE's newer methods: curved cells on the particle lattice (--ps-elements), per-stream
values (--ps-cell-streams) and their maps, flat tetrahedra (--ps-flat-tets), and the New simulation and Zoom windows.
  * jobs: 'lamina job custom' with the new settings: the program call (no --gpu and no --partition on the CPU-only
    paths, --ps-subdivide only off its default, the lattice sites, the tiles), the checks (the refusals the binary
    would make, said before the run), the settings kept and read back, the summary;
  * tabs: 'lamina-app --dump-tabs' with those settings: the Grids tab's Cells, Lattice sites, Per-stream values and
    flat-tetrahedra rows show them, enable what applies, and read them back unchanged;
  * runs: the job's own program call run for real on a small lattice (curved cells from the IDs with per-stream
    values; the Delaunay path with per-stream values, a window and flat tetrahedra): the five per-stream maps are
    written, agree with the records (past the cap too), 'lamina streams' makes them again, and 'lamina explore
    outputs' offers them as fields; the Explore tab draws them (lamina-app --explore-steps);
  * twin: 'lamina-app --dump-twin': the New simulation window's choices (even particle counts, the -3 run's ICs found under the
    data root; the 1 Gpc boxes; a set of boxes with different seeds, 'lamina box-set'), typing in it, what it says of a folder with
    a finished, a stopped or another run, the job its Run and Add to queue buttons hand over, and its Use button, which sets the
    Grids tab for curved cells on the twin's last snapshot; that job's program call then runs on a mock twin folder;
  * zoom: the Zoom window: the finished runs of the data root, the clusters of a mock twin found by './lamina zoom', what a zoom
    needs, the job its Run button hands over (going on with one that stopped), and its Use button: the Grids tab set
    for the window around the cluster, whose program call then runs.
  * run panel: the lines of lamina's solvers and of a set of boxes on its bar, and these jobs in its queue.
Usage:  python3 tests/py_lamina_new_methods_app_test.py   (exit 0 = pass; needs ./lamina, ./PS-DTFE, ./lamina-app, h5py)"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_newm_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
PS = Path(os.environ.get("PS_DTFE_BIN") or REPO / "PS-DTFE")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
PYTHON = os.environ.get("PYTHON") or sys.executable
MAPS = ("cellStreams", "cellStreamsMajor", "stream1Den", "stream2Den", "stream1Share")
FIELDS = ("cell_streams", "cell_streams_major", "stream1_density", "stream2_density", "stream1_share")
N, BOX, G = 16, 100.0, 24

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


def lamina_job(specs):
    pr = subprocess.run([str(LAMINA), "job", "custom", "--python", PYTHON, "--now", "2026-01-02 03:04"],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=180,
                        env={**os.environ, "LAMINA_REPO": str(REPO)})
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
    # curved cells from the IDs, per-stream values: no GPU, no partition, no subdivision at its default, no IC check
    c = cmd[0]
    assert flag_value(c, "--ps-elements") == "quadratic" and "--ps-lattice-ids" in c, c
    assert flag_value(c, "--ps-cell-streams") == "8", c
    assert not any(a.startswith("--gpu") or a == "--partition" for a in c), c
    assert "--ps-subdivide" not in c and "--ps-lattice-tiles" not in c, c
    assert not levels(r[0], "error"), r[0]["problems"]
    assert not any("check" in st["label"].lower() and "initial" in st["label"].lower() for st in r[0]["steps"]), \
        [st["label"] for st in r[0]["steps"]]
    d = r[0]["dict"]
    assert d["elements"] == "quadratic" and d["lattice_sites"] == "ids" and d["cell_streams"] == 8, d
    assert "subdivide" not in d and "flat_tets" not in d, d
    assert "curved cells" in r[0]["summary"] and "per-stream values" in r[0]["summary"], r[0]["summary"]
    # straight lattice cells at m = 1, tiles found from the initial positions
    c = cmd[1]
    assert flag_value(c, "--ps-elements") == "lattice-linear" and flag_value(c, "--ps-subdivide") == "1", c
    assert "--ps-lattice-ids" in c and flag_value(c, "--ps-lattice-tiles") == "auto", c
    assert r[1]["dict"]["subdivide"] == 1 and r[1]["dict"]["lattice_sites"] == "ids_auto", r[1]["dict"]
    assert "straight lattice cells" in r[1]["summary"], r[1]["summary"]
    # the Delaunay path with per-stream values, a window and flat tetrahedra
    c = cmd[2]
    assert "--ps-elements" not in c and flag_value(c, "--ps-cell-streams") == "12" and "--ps-flat-tets" in c, c
    assert "--grid-window" in c and not any(a.startswith("--gpu") for a in c), c
    assert not levels(r[2], "error"), r[2]["problems"]
    # the lattice path's refusals, said by the checks
    e = " | ".join(levels(r[3], "error"))
    for words in ("periodic box", "untick", "1 to 16"):
        assert words in e, (words, e)
    assert any("PS-DTFE options" in t for t in levels(r[4], "info")), r[4]["problems"]
    assert "--ps-elements" not in cmd[4], cmd[4]
    assert any("2 or more streams" in t for t in levels(r[5], "error")), r[5]["problems"]
    assert any("1 TB" in t for t in levels(r[6], "warning")), r[6]["problems"]
    assert any("flat tetrahedra" in t for t in levels(r[7], "info")), r[7]["problems"]
    e = " | ".join(levels(r[8], "error"))
    assert "unknown cells" in e and "unknown lattice sites" in e, e
    # curved cells in a window with the zoom's fields and caustics: no route flag (each sub-tetrahedron's gradient)
    c = cmd[9]
    assert not levels(r[9], "error"), r[9]["problems"]
    assert "--grid-window" in c and "--ps-caustics" in c and flag_value(c, "--ps-elements") == "quadratic", c
    assert "--face-gradient" not in c and "--per-tet-gradient" not in c, c
    assert any("cusps" in t for t in levels(r[10], "error")), r[10]["problems"]
    # read back: the kept settings give the same report
    again = lamina_job([x["dict"] for x in r[:3]])
    assert [x["command"] for x in again] == cmd[:3], "the kept settings do not give the same program call"


# ---------------------------------------------------------------- tabs
def rows(node, out=None):
    """Every form row in a widget dump: {label text: field dump}."""
    out = {} if out is None else out
    if isinstance(node, dict):
        lab = node.get("label")
        if isinstance(lab, dict) and "field" in node and lab.get("kind") == "label":
            out.setdefault(lab.get("text", ""), []).append(node["field"])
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
                        env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "PYTHON": PYTHON})
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def t_tabs():
    need(LAMINA, APP)
    for c in (spec(elements="lattice-linear", subdivide=3, lattice_sites="ids_auto", cell_streams=24),
              spec(flat_tets=True),
              spec(elements="quadratic", lattice_sites="ids")):
        want = lamina_job([c])[0]["dict"]
        d = app_tabs(want)
        page = d["tabs"][0]["page"]
        r = rows(page)
        for label in ("Cells", "Lattice sites", "Per-stream values"):
            assert label in r, (label, sorted(r))
        cells = widgets(r["Cells"][0])
        combo = [w for w in cells if w["kind"] == "combo"][0]
        spin = [w for w in cells if w["kind"] == "int"][0]
        twin = [w for w in cells if w["kind"] == "button"][0]
        assert combo["items"][combo["current"]][1] == want.get("elements", "delaunay"), combo
        lattice = want.get("elements", "delaunay") != "delaunay"
        assert spin["value"] == want.get("subdivide", 2) and spin["enabled"] == lattice, spin
        assert twin["text"] == "New simulation…", twin
        sites = [w for w in widgets(r["Lattice sites"][0]) if w["kind"] == "combo"][0]
        assert sites["items"][sites["current"]][1] == want.get("lattice_sites", "positions"), sites
        assert sites["enabled"] == lattice, sites
        st = widgets(r["Per-stream values"][0])
        tick = [w for w in st if w["kind"] == "check"][0]
        cap = [w for w in st if w["kind"] == "int"][0]
        assert tick["checked"] == bool(want.get("cell_streams", 0)), tick
        assert cap["enabled"] == bool(want.get("cell_streams", 0)), cap
        if want.get("cell_streams"):
            assert cap["value"] == want["cell_streams"], cap
        flat = [w for w in widgets(page, "check") if w.get("text", "").lower().startswith("thicken flat")]
        assert len(flat) == 1 and flat[0]["checked"] == bool(want.get("flat_tets")), flat
        got = d["jobs"]["custom"]
        for k in ("elements", "subdivide", "lattice_sites", "cell_streams", "flat_tets"):
            assert got.get(k) == want.get(k), (k, got.get(k), want.get(k))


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
        assert pf["label"]["stored"].startswith("heaviest stream") and pf["log"], pf
        assert not o["per_field"]["cell_streams"]["log"], o["per_field"]["cell_streams"]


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
                        env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen",
                             "LAMINA_ANALYSIS_CACHE": str(TMP / "cache")})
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


# ---------------------------------------------------------------- twin
def dump_twin(req, env=None):
    p = TMP / "twin.json"
    p.write_text(json.dumps(req))
    pr = subprocess.run([str(APP), "--dump-twin", str(p)], capture_output=True, text=True, timeout=300,
                        env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "PYTHON": PYTHON,
                             # (no monofonIC; Windows finds the app's libraries through PATH)
                             "PATH": os.environ["PATH"] if os.name == "nt" else "/usr/bin:/bin", **(env or {})})
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def mock_twin(folder):
    """A twin folder as Gadget-4 and monofonIC leave it: output/snapshot_00N.hdf5 and ics/ics.hdf5 (Mpc/h)."""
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
    """'on', 'off' or 'hidden': a button of the window that --dump-twin printed."""
    b = d[when]["buttons"][name]
    return "hidden" if b["hidden"] else "on" if b["enabled"] else "off"


def stand_in_programs():
    """A folder with programs named monofonIC, Gadget4 and mpirun: the window only looks whether they are there."""
    d = TMP / "programs"
    d.mkdir(exist_ok=True)
    for n in ("monofonIC", "Gadget4", "mpirun"):
        (d / n).write_text("#!/bin/sh\nexit 1\n")
        (d / n).chmod(0o755)
    return {"PATH": f"{d}:/usr/bin:/bin"}


def t_twin():
    need(LAMINA, APP)
    have = stand_in_programs()
    root = TMP / "data"
    ics = root / "TNG100" / "TNG100-3-Dark" / "TNG100-3-Dark_ics.hdf5"
    ics.parent.mkdir(parents=True)
    ics.write_bytes(b"")
    want = {"data_root": str(root), "sim": "TNG100", "particles": 121, "redshifts": "0, 1", "folder": str(TMP / "twin"), "ics_only": True}
    d = dump_twin({**want, "run": True})
    a = d["argv"]
    assert a[:3] == ["lamina", "twin", str(TMP / "twin")], a
    assert a[a.index("--sim") + 1] == "TNG100" and a[a.index("--particles") + 1] == "122", a   # odd -> even
    assert a[a.index("--redshifts") + 1] == "0,1" and "--ics-only" in a, a
    assert a[a.index("--code") + 1] == "pm", a                                # the particle-mesh run by default
    assert a[a.index("--check") + 1] == str(ics), a
    assert d["window"]["title"] == "New simulation" and button(d, "write") == "on", d["window"]
    assert button(d, "run") == "off" and button(d, "queue") == "off" and "job" not in d, d["window"]       # no monofonIC on this PATH
    assert "monofonIC, the program that makes the initial conditions, was not found" in d["window"]["line"], d["window"]
    assert button(d, "use") == "hidden" and button(d, "zoom") == "hidden", d["window"]                     # no snapshots yet
    # with the programs there: the same job from Run and from Add to queue
    d = dump_twin({**want, "queue": True, "run": True}, env=have)
    j = d["job"]
    assert d["window"]["line"] == "" and j == d["queued"] and not j["problems"], d["window"]
    assert j["kind"] == "twin" and [s["argv"][0] for s in j["steps"]] == ["mkdir", str(REPO / "lamina")], j
    assert j["steps"][1]["argv"][1:] == a[1:] and j["steps"][1]["tee"] == str(TMP / "twin" / "twin.runlog"), j
    assert "Queued: Twin of TNG100, 122³ particles" in d["after"]["line"], d["after"]
    assert not (TMP / "twin").exists()                                        # what it needs is asked without writing
    # while another job runs only the queue is offered; the same run is not started or queued twice
    d = dump_twin({**want, "busy": True}, env=have)
    assert button(d, "run") == "off" and button(d, "queue") == "on" and "Another job is running" in d["window"]["line"], d["window"]
    for going, words in (("running", "It is running now"), ("waiting", "It waits in the queue")):
        d = dump_twin({**want, "going": going}, env=have)
        assert button(d, "run") == button(d, "queue") == "off" and words in d["window"]["line"], d["window"]
    # typing: 910 is 910 and an odd number is made even once it is typed out; Return presses no button
    d = dump_twin({"make": "gpc", "type": {"particles": "910"}, "run": True}, env=have)            # (Run pressed while typing)
    a = d["job"]["steps"][1]["argv"]
    assert flag_value(a, "--particles") == "910" and a[2].endswith("Gpc-910"), a
    d = dump_twin({"sim": "TNG300", "type": {"particles": "455\n", "redshifts": "0,1\n", "folder": "/nowhere/run\n"}}, env=have)
    assert flag_value(d["argv"], "--particles") == "456" and flag_value(d["argv"], "--redshifts") == "0,1", d["argv"]
    assert d["argv"][2] == "/nowhere/run" and "job" not in d and "queued" not in d, d
    # what the run needs, in the window's words; a mistake is said, not run
    d = dump_twin({"sim": "TNG300", "folder": str(TMP / "needs")}, env=have)
    assert d["window"]["needs"].startswith("Memory: about ") and "--" not in d["window"]["needs"], d["window"]
    d = dump_twin({"sim": "TNG300", "redshifts": "0; 1", "folder": str(TMP / "needs")}, env=have)
    assert "'0;' is not a redshift" in d["window"]["line"] and button(d, "run") == "off", d["window"]
    assert not (TMP / "needs").exists()
    # Gadget-4: said in the command (lamina twin's default is not the same for every box), its program asked for; the
    # particle-mesh run does not need it
    g = dump_twin({"data_root": str(root), "sim": "TNG100", "folder": str(TMP / "twin"), "code": "gadget4", "gadget": "/nowhere/Gadget4"}, env=have)
    assert flag_value(g["argv"], "--code") == "gadget4" and flag_value(g["argv"], "--gadget4") == "/nowhere/Gadget4", g["argv"]
    assert g["would"]["spec"]["code"] == "gadget4" and "Gadget-4 was not found" in g["window"]["line"], g["window"]
    g = dump_twin({"sim": "TNG100", "folder": str(TMP / "twin"), "code": "gadget4", "gadget": str(TMP)}, env=have)      # (its folder)
    assert "Gadget-4 was not found" in g["window"]["line"], g["window"]
    g = dump_twin({"sim": "TNG100", "folder": str(TMP / "twin"), "code": "gadget4", "run": True}, env=have)
    assert g["job"]["spec"]["code"] == "gadget4" and "--gadget4" not in g["argv"], g
    p = dump_twin({"data_root": str(root), "sim": "TNG100", "folder": str(TMP / "twin"), "gadget": "/nowhere/Gadget4"}, env=have)
    assert "--gadget4" not in p["argv"] and p["would"]["spec"]["code"] == "pm" and p["window"]["line"] == "", p["argv"]
    # a run that stopped goes on with the settings it was started with, whatever the rows say, and needs no monofonIC
    stopped = TMP / "twin-stopped"
    (stopped / "pm").mkdir(parents=True)
    (stopped / "pm/restart.hdf5").write_bytes(b"")
    (stopped / "twin.json").write_text(json.dumps({"sim": "TNG100", "particles": 64, "seed": 5463, "code": "pm", "redshifts": [1, 0]}))
    r = dump_twin({"sim": "TNG300", "folder": str(stopped), "run": True})
    assert r["job"]["steps"][1]["argv"][1:] == ["twin", str(stopped), "--sim", "TNG100", "--particles", "64", "--code", "pm", "--continue"], r["job"]
    assert "A run stopped in this folder with 0 of its 2 snapshots written: Run goes on with it" in r["window"]["line"], r["window"]
    assert flag_value(r["argv"], "--sim") == "TNG100" and flag_value(r["argv"], "--redshifts") == "1,0", r["argv"]       # (the rows show them)
    assert button(r, "write") == "hidden", r["window"]                        # (it would write over them)
    r = dump_twin({"folder": str(stopped), "code": "tree"}, env=have)
    assert "that stopped is in this folder" not in r["window"]["line"] and flag_value(r["argv"], "--code") == "pm", r["window"]
    # every choice's rows are there in full (Qt gives a row no height when hidden rows and a wrapped text share a form)
    for more in ({"make": "twin"}, {"make": "gpc"}, {"make": "set"}, {"make": "set", "redshifts": "0; 1"}, {"code": "gadget4", "gadget": "/nowhere/Gadget4"},
                 {"folder": str(stopped)}):
        d = dump_twin({"data_root": str(root), **more, "grab": str(TMP / "window.png")}, env=have)
        assert d["cut"] == [], (more, d["cut"])
    # the presets: the -3 run's count, even, per simulation
    for sim, n in (("TNG300", 624), ("TNG50", 540)):
        a = dump_twin({"sim": sim})["argv"]
        assert a[a.index("--particles") + 1] == str(n) and a[2].endswith(f"DTFE-output/{sim}-twin-{n}"), a
    # TNG300's initial conditions are found to check against, and go again with another box
    root300 = TMP / "data300"
    own = root300 / "TNG300" / "TNG300-3-Dark" / "TNG300-3-Dark_ics.hdf5"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"")
    a = dump_twin({"sim": "TNG300", "data_root": str(root300)})["argv"]
    assert flag_value(a, "--check") == str(own), a
    assert a[2] == str(root300 / "TNG300/TNG300-twin-624"), a      # beside the box it belongs to
    a = dump_twin({"sim": "Gpc", "code": "gadget4"})["argv"]
    assert flag_value(a, "--sim") == "Gpc" and flag_value(a, "--code") == "gadget4", a
    # the 1 Gpc box, also with its 910^3 particles; a seed of its own is lamina twin's to pick
    for sim, n in (("Gpc", 624), ("Gpc-910", 910)):
        g = dump_twin({"sim": sim, "data_root": str(root300)})
        a = g["argv"]
        assert a[a.index("--sim") + 1] == "Gpc" and a[a.index("--particles") + 1] == str(n), a
        assert a[a.index("--code") + 1] == "pm" and "--check" not in a and a[2] == str(root300 / f"Gpc/Gpc-{n}"), a
    # more than one box: a 'lamina box-set' job
    s = dump_twin({"sim": "TNG300", "boxes": 8, "keep": "tables", "redshifts": "1,0", "folder": str(TMP / "a set"), "run": True}, env=have)
    a = s["argv"]
    assert a[:5] == ["lamina", "box-set", str(TMP / "a set"), "--boxes", "8"], a
    assert flag_value(a, "--sim") == "TNG300" and flag_value(a, "--keep") == "tables" and flag_value(a, "--redshifts") == "1,0", a
    assert "--check" not in a and "--reuse-ics" not in a and s["job"]["steps"][1]["argv"][1:] == a[1:], s["job"]
    assert s["job"]["summary"] == "Set of 8 boxes of TNG300's size, 624³ particles each" and "8 to do" not in s["window"]["needs"], s["job"]
    # a set that is there: its own settings, and what it kept unless another choice is made; a larger number adds boxes
    (TMP / "a set").mkdir()
    (TMP / "a set" / "set.json").write_text(json.dumps({**SET, "sim": "TNG100", "box_mpc_h": 75.0, "box_mpc": 75 / 0.6774, "particles": 128, "redshifts": [1, 0], "keep": "all"}))
    d = dump_twin({"make": "set", "folder": str(TMP / "a set"), "later": [{"boxes": 9}]}, env=have)
    a = d["argv"]
    assert "--keep" not in a and flag_value(a, "--boxes") == "9" and flag_value(a, "--sim") == "TNG100" and flag_value(a, "--particles") == "128", a
    assert "A set of 3 boxes is in this folder, none of them done. Run adds 6 and makes the rest." in d["window"]["line"] and button(d, "run") == "on", d["window"]
    assert any("everything, the initial conditions too" in str(w) for w in widgets(d["dialog"], "combo")), widgets(d["dialog"], "combo")
    a = dump_twin({"make": "set", "folder": str(TMP / "a set"), "later": [{"keep": "tables"}]})["argv"]
    assert flag_value(a, "--keep") == "tables", a
    d = dump_twin({"make": "set", "folder": str(TMP / "a set"), "type": {"particles": "64"}, "run": True}, env=have)      # (Run pressed while typing)
    assert "was started with 128³ particles" in d["after"]["line"] and not d["after"]["buttons"]["run"]["enabled"] and "job" not in d, d["after"]
    d = dump_twin({"make": "twin", "folder": str(TMP / "a set")}, env=have)
    assert "holds a set of boxes" in d["window"]["line"] and button(d, "run") == "off", d["window"]
    # its choice does not carry over to a new folder
    a = dump_twin({"make": "set", "folder": str(TMP / "a set"), "later": [{"folder": str(TMP / "a new set")}]})["argv"]
    assert flag_value(a, "--keep") == "snapshots" and flag_value(a, "--redshifts") == "0", a
    a = dump_twin({"sim": "TNG300", "boxes": 1})["argv"]
    assert a[1] == "twin", a
    a = dump_twin({"sim": "TNG300", "boxes": 5})["argv"]
    assert a[2].endswith("TNG300-box-set-624"), a
    # the Use button on a finished twin: the Grids tab's own-file job, curved cells from the IDs, run for real
    folder = TMP / "twin-done"
    mock_twin(folder)
    (folder / "twin.json").write_text(json.dumps({"sim": "TNG300", "redshifts": [1, 0], "cosmology": {"h": 0.6774}}))
    d = dump_twin({"folder": str(folder), "use": True}, env=have)
    assert "Finished: 2 snapshots (z = 1, 0)" in d["window"]["line"] and button(d, "run") == button(d, "queue") == "off", d["window"]
    assert button(d, "use") == button(d, "zoom") == "on" and button(d, "write") == "hidden", d["window"]
    # (nor from a terminal: a finished run is not written over)
    pr = subprocess.run([str(LAMINA), "twin", str(folder), "--sim", "TNG300", "--particles", "24", "--write-only"], capture_output=True, text=True, timeout=60)
    assert pr.returncode == 1 and "holds a twin's snapshots already" in pr.stderr, pr.stderr
    assert json.loads((folder / "twin.json").read_text())["redshifts"] == [1, 0]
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
    out = run_command(rep, "twin")
    den = np.fromfile(f"{out}.a_den", dtype=np.float32)
    assert den.size == G ** 3 and abs(den.mean() - 1) < 1e-4, (den.size, den.mean())


def t_folders():
    """What the window makes of a folder that holds something: the rows show a run's settings with its folder and the user's own
    without it, nothing is written over, and what a click would do is said before it."""
    need(LAMINA, APP)
    have = stand_in_programs()
    top = TMP / "folders"

    def run(name, *there, **settings):
        d = top / name
        for f in there:
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_bytes(b"")
        d.mkdir(parents=True, exist_ok=True)
        if settings:
            (d / "twin.json").write_text(json.dumps({"redshifts": [0], "code": "pm", **settings}))
        return str(d)

    def rows(d):
        return {w["name"]: w.get("text", w.get("value")) for w in widgets(d["dialog"]) if w.get("name")}
    # a run's settings come with its folder and go with it: typing on past a run's folder leaves the user's own box
    run("run1", "output/snapshot_000.hdf5", sim="TNG50", particles=540, code="tree")
    d = dump_twin({"sim": "TNG300", "particles": 910, "later": [{"folder": str(top / "run1")}, {"folder": str(top / "run10")}]}, env=have)
    a = d["argv"]
    assert (flag_value(a, "--sim"), flag_value(a, "--particles"), flag_value(a, "--code")) == ("TNG300", "910", "pm"), a
    assert "Finished: 1 snapshot" in d["lines"][0] and d["lines"][1] == "", d["lines"]
    # a folder of the other choice: said, nothing taken from it, nothing written into it
    gpc = run("gpc", sim="Gpc", particles=910)
    tng = run("tng", sim="TNG100", particles=456)
    d = dump_twin({"sim": "TNG300", "folder": gpc, "later": [{"click": "write"}, {"wait": True}, {"make": "gpc"}]}, env=have)
    assert "holds a 1 Gpc box: choose 1 Gpc box at the top" in d["lines"][0] and flag_value(d["argv"], "--particles") == "910", d["lines"]
    assert json.loads((top / "gpc/twin.json").read_text())["sim"] == "Gpc" and not (top / "gpc/ics").exists()
    assert button(d, "run") == "on" and d["window"]["line"].startswith("The settings of this run are in this folder, not started yet"), d["window"]
    d = dump_twin({"make": "gpc", "folder": tng}, env=have)
    assert "holds a twin of TNG100: choose Twin of a TNG box at the top" in d["window"]["line"] and button(d, "write") == button(d, "run") == "off", d["window"]
    for marker in ("quijote.json", "zoom.json"):
        other = run("other " + marker, marker)
        d = dump_twin({"sim": "TNG300", "folder": other}, env=have)
        assert "holds another simulation" in d["window"]["line"] and button(d, "write") == button(d, "run") == "off", d["window"]
        assert button(d, "use") == "hidden" and d["window"]["needs"] == "", d["window"]
    # a finished or stopped zoom is no twin
    zoom = Path(run("a zoom", "output/snapshot_000.hdf5"))
    (zoom / "zoom.json").write_text(json.dumps({"redshifts": [0], "code": "tree"}))
    d = dump_twin({"folder": str(zoom)}, env=have)
    assert "holds another simulation" in d["window"]["line"] and button(d, "use") == button(d, "zoom") == "hidden", d["window"]
    # 'Check against' follows the box that comes with a folder
    root = top / "root"
    for sim in ("TNG300", "TNG100"):
        run(f"root/{sim}/{sim}-3-Dark", f"{sim}-3-Dark_ics.hdf5")
    a = dump_twin({"data_root": str(root), "sim": "TNG300", "folder": tng}, env=have)["argv"]
    assert flag_value(a, "--sim") == "TNG100" and flag_value(a, "--check").endswith("TNG100-3-Dark_ics.hdf5"), a
    # a stopped run under rows of another box: neither run nor named as that box
    stopped = run("stopped", "pm/restart.hdf5", sim="TNG300", particles=624)
    d = dump_twin({"folder": stopped, "later": [{"sim": "TNG100"}]}, env=have)
    assert "another one: Twin of TNG300, 624\u00b3 particles" in d["window"]["line"] and button(d, "queue") == "off", d["window"]
    assert "goes on with it" not in d["window"]["line"], d["window"]
    # a count that is typed and leads to a stopped run's folder: shown first, run with a second click
    run("root/TNG300/TNG300-twin-512", "pm/restart.hdf5", sim="TNG300", particles=512, redshifts=[5, 2, 1], seed=4242)
    want = {"data_root": str(root), "sim": "TNG300", "particles": 456, "type": {"particles": "512"}}
    for name in ("run", "queue"):
        d = dump_twin({**want, name: True}, env=have)
        assert "job" not in d and "queued" not in d and "A run stopped in this folder with 0 of its 3 snapshots" in d["after"]["line"], d["after"]
    d = dump_twin({**want, "press": "write"}, env=have)
    assert json.loads((root / "TNG300/TNG300-twin-512/twin.json").read_text())["seed"] == 4242
    # the settings written: Run starts it with them
    new = str(top / "written")
    d = dump_twin({"sim": "TNG300", "particles": 32, "folder": new, "later": [{"click": "write"}, {"wait": True}]}, env=have)
    assert "not started yet (80 steps): Run starts it with them." in d["window"]["line"] and "run_twin.sh there does the run by hand." in d["window"]["line"], d["window"]
    assert (top / "written/run_twin.sh").exists() and button(d, "run") == "on", d["window"]
    # settings with options that the window does not show (made in a terminal): Run keeps them all, and lamina twin takes them
    own = top / "own"
    subprocess.run([str(LAMINA), "twin", str(own), "--sim", "Gpc", "--seed", "4242", "--particles", "32", "--code", "pm", "--redshifts", "1,0.3333333", "--w0", "-0.7",
                    "--pm-steps", "40", "--pm-factor", "2", "--write-only"], check=True, capture_output=True)
    d = dump_twin({"make": "gpc", "folder": str(own), "run": True}, env=have)
    a = d["argv"]
    assert "not started yet (seed 4242, w0 = -0.7, wa = 0, 40 steps): Run starts it with them." in d["window"]["line"], d["window"]
    assert [flag_value(a, o) for o in ("--seed", "--w0", "--pm-steps", "--pm-factor", "--redshifts")] == ["4242", "-0.7", "40", "2", "1,0.3333333"], a
    was = json.loads((own / "twin.json").read_text())
    subprocess.run([str(LAMINA), *a[1:], "--write-only"], check=True, capture_output=True)
    assert json.loads((own / "twin.json").read_text()) == was, (was, a)
    assert "Memory" in dump_twin({"make": "gpc", "folder": str(own), "later": [{"wait": True}]}, env=have)["window"]["needs"]
    d = dump_twin({"make": "gpc", "folder": str(own), "later": [{"particles": 64}]}, env=have)       # (not written over with other ones)
    assert "of another run, not started yet: 1 Gpc box, 32\u00b3 particles (seed 4242" in d["window"]["line"] and button(d, "run") == button(d, "write") == "off", d["window"]
    # how far a run got that kept nothing to go on from; the steps are the particle-mesh code's only
    for made, says in ((["ics/ics.hdf5"], "The initial conditions of this run are in this folder (80 steps), its simulation has not run yet: Run makes both."),
                       (["ics/ics.hdf5", "pm/run.log"], "A run stopped in this folder before anything of it was kept (80 steps): Run starts it again from the beginning.")):
        begun = run(f"begun {len(made)}", *made, sim="TNG300", particles=32, pm_steps=80)
        d = dump_twin({"folder": begun, "later": [{"code": "tree"}, {"code": "pm"}]}, env=have)
        assert says in d["window"]["line"] and "80 steps" not in d["lines"][0] and button(d, "run") == "on", (d["lines"], d["window"])
    d = dump_twin({"folder": begun, "later": [{"particles": 64}]}, env=have)                       # (the window's own settings again: with another count)
    assert button(d, "run") == "on", d["window"]
    more = run("more steps", sim="TNG300", particles=32, pm_steps=200)
    d = dump_twin({"folder": more, "later": [{"particles": 64}]}, env=have)
    assert "of another run, not started yet: Twin of TNG300, 32\u00b3 particles (200 steps)" in d["window"]["line"] and button(d, "run") == "off", d["window"]
    d = dump_twin({"folder": run("swift", sim="TNG300", particles=32, code="swift")}, env=have)
    assert "are for SWIFT: run_twin.sh there runs them" in d["window"]["line"] and button(d, "run") == button(d, "write") == "off", d["window"]
    # a folder without its whole path would be another one for the run panel
    d = dump_twin({"folder": "myrun", "later": [{"click": "write"}, {"wait": True}]}, env=have)
    assert "Give the whole path of the folder" in d["window"]["line"] and button(d, "run") == button(d, "write") == "off" and not Path("myrun").exists(), d["window"]
    small = run("own size", sim="custom", particles=32, box_mpc_h=50, seed=7, zstart=127, lpt_order=2)
    a = dump_twin({"sim": "TNG300", "folder": small, "run": True}, env=have)["argv"]
    assert [flag_value(a, o) for o in ("--sim", "--box", "--seed")] == ["custom", "50", "7"], a
    # a run that another program is in the middle of (a terminal's): not started a second time
    if sys.platform != "win32":
        import fcntl
        live = Path(run("live", "pm/restart.hdf5", "output/snapshot_000.hdf5", sim="TNG300", particles=64, redshifts=[1, 0]))
        with open(live / ".running", "w") as f:
            f.write("lamina twin, process 4321\n")
            f.flush()
            fcntl.flock(f, fcntl.LOCK_EX)
            for make in ("twin", "set"):
                d = dump_twin({"make": make, "folder": str(live), "run": True}, env=have)
                assert "is running in this folder now (lamina twin, process 4321)" in d["window"]["line"] and "job" not in d and button(d, "run") == button(d, "queue") == "off", d["window"]
        d = dump_twin({"folder": str(live)}, env=have)
        assert "A run stopped in this folder with 1 of its 2 snapshots" in d["window"]["line"] and button(d, "run") == "on", d["window"]
    # a stopped Gadget-4 run goes on with the Gadget-4 of the window
    g4 = run("g4", "output/restartfiles/restart.0", sim="TNG300", particles=16, code="gadget4")
    d = dump_twin({"folder": g4, "gadget": str(Path(have["PATH"].split(os.pathsep)[0]) / "Gadget4"), "run": True}, env=have)
    a = d["job"]["steps"][1]["argv"]
    assert "--continue" in a and flag_value(a, "--gadget4").endswith("/Gadget4"), a
    # redshifts with spaces between them
    for typed, z in (("1 0.5 0", "1,0.5,0"), (" 1, 0.5 ,0 ", "1,0.5,0"), ("1,,0", None), ("1;0", None), ("1 x", None)):
        d = dump_twin({"sim": "TNG300", "folder": str(top / "z"), "redshifts": typed}, env=have)
        assert (button(d, "run") == "on" and flag_value(d["argv"], "--redshifts") == z) if z else (button(d, "run") == "off" and d["window"]["line"]), (typed, d["window"], d["argv"])
    (top / "root2").mkdir()
    # another data folder while the window is open: its default folder, the count as it was chosen
    d = dump_twin({"data_root": str(root), "sim": "TNG50", "particles": 910, "later": [{"data_root": str(top / "root2")}]}, env=have)
    assert d["argv"][2] == str(top / "root2/TNG50/TNG50-twin-910") and flag_value(d["argv"], "--particles") == "910", d["argv"]
    # what a run needs is asked again when the user comes back (an answer of before stays until then)
    asked = {"data_root": str(root), "make": "set", "folder": str(top / "set0"), "later": [
        {"files": {str(top / "set0/box-1001/output/other.hdf5"): ""}, "look": True}, {"wait": True}, {"files": {str(top / "set0/box-1001"): None}, "look": True}]}
    d = dump_twin({**asked, "later": asked["later"][:2]}, env=have)
    assert "holds files of its own" in d["window"]["needs"] and button(d, "run") == button(d, "queue") == "off", d["window"]
    d = dump_twin(asked, env=have)
    assert d["window"]["needs"].startswith("Disk: ") and button(d, "run") == "on", d["window"]
    # the queue: which button starts it, or that it starts by itself; the word goes when the job no longer waits
    want = {"sim": "TNG300", "folder": new, "queue": True}
    assert "Start queue, in the run panel's Queue tab, runs it" in dump_twin(want, env=have)["after"]["line"]
    line = dump_twin({**want, "busy": True, "queue_running": True}, env=have)["after"]["line"]
    assert "It starts by itself after the jobs before it" in line and "Start queue" not in line, line
    # the note on 910 particles is on the particle-mesh code
    note = [w for code in ("pm", "tree") for w in [str(dump_twin({"make": "gpc", "code": code}, env=have)["dialog"])]]
    assert "910\u00b3 is the most" in note[0] and "910\u00b3 is the most" not in note[1]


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
    done = TMP / "comma-twin"
    mock_twin(done)
    (done / "twin.json").write_text(json.dumps({"sim": "TNG300", "redshifts": [1, 0], "cosmology": {"h": 0.6774}}))
    d = dump_twin({"sim": "TNG300", "folder": str(TMP / "comma"), "redshifts": "0, 0.5"}, env=have)
    assert button(d, "run") == "on" and flag_value(d["argv"], "--redshifts") == "0,0.5", d["window"]
    d = dump_twin({"folder": str(done), "use": True}, env=have)
    assert abs(d["use"]["custom"]["mpc_unit"] - 0.6774) < 1e-9 and flag_value(d["use"]["command"], "--mpc-unit") == "0.6774", d["use"]["command"]


def t_sets():
    """A set of boxes that is there: how much of it is done, what a smaller choice deletes, a size of its own."""
    need(LAMINA, APP)
    have = stand_in_programs()

    def a_set(name, done, **more):
        d = TMP / "sets" / name
        for seed in SET["seeds"][:done]:
            box = d / f"box-{seed}"
            (box / "tables").mkdir(parents=True)
            (box / "twin.json").write_text(json.dumps({"sim": "custom", "code": "pm", "seed": seed, "box_mpc_h": 205.0, "particles": 64, "pm_steps": 80, "pm_mesh": 192,
                                                       "zstart": 127, "redshifts": [0]}))
            for w in ("population", "profiles", "voids"):
                with h5py.File(box / f"tables/z0.00_s5.91_{w}.h5", "w") as f:
                    f.attrs["n_grid"], f.attrs["catalogue_coarsen"] = np.int64(128), np.int64(2)
        d.mkdir(parents=True, exist_ok=True)
        (d / "set.json").write_text(json.dumps({**SET, **more}))
        return str(d)
    part, full, every, own = a_set("part", 2), a_set("full", 3), a_set("every", 3, keep="all"), a_set("own", 0, sim="custom", box_mpc_h=70.0, box_mpc=70 / 0.6774)
    d = dump_twin({"make": "set", "folder": part}, env=have)
    assert "A set of 3 boxes is in this folder, 2 of them done. Run makes the rest." in d["window"]["line"] and button(d, "run") == "on", d["window"]
    d = dump_twin({"make": "set", "folder": full}, env=have)
    assert "Finished: all 3 boxes of this set are done." in d["window"]["line"] and button(d, "run") == button(d, "queue") == "off", d["window"]
    assert button(d, "plots") == "on" and button(d, "use") == button(d, "zoom") == "hidden", d["window"]
    d = dump_twin({"make": "set", "folder": full, "later": [{"boxes": 5}]}, env=have)
    assert "Run adds 2." in d["window"]["line"] and button(d, "run") == "on" and "--keep" not in d["argv"], d
    # a smaller choice deletes files of the boxes that are done: said, and the choice is the set's own until the user makes another,
    # also when the folder came before 'Set of boxes' or the set was made meanwhile
    d = dump_twin({"make": "set", "folder": full, "later": [{"keep": "tables"}]}, env=have)
    assert "Run also deletes what is no longer to be kept (the particles and the grids) of the 3 boxes that are done" in d["window"]["line"], d["window"]
    assert flag_value(d["argv"], "--keep") == "tables" and button(d, "run") == "on", d
    for keep, gone in (("grids", "the initial conditions"), ("snapshots", "the initial conditions and the grids"), ("tables", "the initial conditions, the particles and the grids")):
        d = dump_twin({"make": "set", "folder": every, "later": [{"keep": keep}]}, env=have)
        assert f"no longer to be kept ({gone}) of the 3 boxes" in d["window"]["line"], (keep, d["window"])
    d = dump_twin({"make": "set", "folder": part, "later": [{"boxes": 2}], "queue": True}, env=have)            # (box-set makes all of the set's)
    assert d["queued"]["summary"].startswith("Set of 3 boxes "), d["queued"]
    for steps in ([{"folder": full}, {"make": "set"}], [{"make": "set"}, {"folder": full}, {"files": {full + "/set.json": None}, "look": True},
                                                        {"files": {full + "/set.json": Path(full, "set.json").read_text()}, "look": True}]):
        d = dump_twin({"later": steps}, env=have)
        assert "--keep" not in d["argv"] and flag_value(d["argv"], "--boxes") == "3" and "deletes" not in d["window"]["line"], d["argv"]
    # a set of a size of its own (lamina box-set --box) can grow here too
    d = dump_twin({"make": "set", "folder": own, "later": [{"boxes": 4}], "grab": str(TMP / "window.png"), "queue": True}, env=have)
    assert "--sim" not in d["argv"] and button(d, "run") == "on" and d["window"]["needs"].startswith("Disk: "), d["window"]
    assert d["queued"]["summary"] == "Set of 4 boxes of 103.3 Mpc, 64\u00b3 particles each" and "its own size, 103.3 Mpc a side" in str(d["dialog"]), d["queued"]
    d = dump_twin({"make": "set", "folder": own, "later": [{"sim": "TNG100"}]}, env=have)
    assert "was started with boxes of 103.3 Mpc" in d["window"]["line"] and button(d, "run") == "off", d["window"]


def panel(flag, req):
    """The run panel's texts after a job ('--run-steps') or a queue ('--run-queue') has run in it."""
    p = TMP / "panel.json"
    p.write_text(json.dumps(req))
    pr = subprocess.run([str(APP), flag, str(p)], capture_output=True, text=True, timeout=300,
                        env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "LAMINA_GUI_NO_NOTIFY": "1", "PYTHON": PYTHON,
                             "PATH": "/usr/bin:/bin"})
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout.strip().splitlines()[-1])


def t_run_panel():
    """The simulations in the run panel: what the solvers and a set of boxes print moves the bar; the queue keeps their settings
    and says why one cannot run."""
    need(LAMINA, APP)

    def shown(*lines):
        d = panel("--run-steps", {"steps": [{"label": "a run", "argv": ["sh", "-c", 'printf "%s\\n" "$@"; sleep 20', "sh", *lines, "stop here"], "env": {}, "tee": "", "after": ""}],
                                  "grids_sim": "", "total_snaps": 0, "total_known": False, "stop_when": "stop here", "then": True})["then"]
        return d["snap_label"], d["eta"], d["bar"]
    pm = "  pm: step 12 of 80, a = 0.0183 (z = 53.7), 5 s so far, about 103 s left"
    label, eta, bar = shown("lamina twin: ...", pm)
    assert label == "z = 53.7" and eta == "~1m 43s left" and bar[:3] == [0, 80, 12] and bar[4] == "step 12/80", (label, eta, bar)
    label, eta, bar = shown("  tree: step 140, z = 1.21, 3 of 9 levels, 45% of ln a")
    assert label == "z = 1.21" and bar[:3] == [0, 100, 45], (label, eta, bar)
    label, eta, bar = shown("lamina box-set: box 3 of 8 (seed 1003)", pm)
    assert label == "box 3/8, z = 53.7" and eta.startswith("this run ~") and bar[1] == 80, (label, eta, bar)
    label, eta, bar = shown("lamina box-set: box 3 of 8 (seed 1003)", pm, "lamina box-set: seed 1003, z = 0.50: the voids at 5.91 Mpc")
    assert label == "box 3/8, z = 0.50: voids" and eta == "" and bar[1] == 0, (label, eta, bar)
    done = TMP / "queue-done"
    (done / "output").mkdir(parents=True)
    (done / "output/snapshot_000.hdf5").write_bytes(b"")
    (done / "twin.json").write_text(json.dumps({"sim": "TNG100", "particles": 32, "redshifts": [0], "code": "pm"}))
    spec = {"sim": "TNG100", "particles": 32, "folder": str(done), "redshifts": "0", "code": "pm", "boxes": 1, "keep": "snapshots",
            "check": "", "ics_only": False, "monofonic": "monofonIC", "gadget": "Gadget4"}
    entry = {"kind": "twin", "spec": spec, "title": "Twin of TNG100, 32³ particles", "state": "waiting", "note": ""}
    zoom = {"kind": "zoom", "spec": {"twin": str(done), "halo": 2, "snapshot": 0, "refine": 2, "folder": str(TMP / "queue-zoom"), "redshifts": "0", "figures": False},
            "title": "a zoom", "state": "waiting", "note": ""}
    pr = subprocess.run([str(LAMINA), "job", "queue"], input=json.dumps([entry, zoom, {**entry, "spec": {**spec, "particles": "32"}}]),
                        capture_output=True, text=True, timeout=60, env={**os.environ, "LAMINA_REPO": str(REPO)})
    e = json.loads(pr.stdout)["entries"]
    assert all(x["ok"] for x in e) and e[0]["dict"]["spec"] == spec and e[1]["dict"]["spec"] == zoom["spec"], e
    assert "lamina twin" in e[0]["detail"] and "is finished (1 snapshot)" in e[0]["detail"] and "--halo 2" in e[1]["detail"], e
    assert "'particles' is not a whole number" in e[2]["detail"], e[2]
    d = panel("--run-queue", {"queue": [entry], "wait": False, "stop_on_fail": True})
    assert "The run in this folder is finished" in d["after"]["rows"][0]["text"] and "could not start" in d["panel"]["status"], d


def clump_twin(folder, n=24, box=60.0):
    """A finished twin with two clusters: n^3 lattice sites, those within 6 (4) spacings of two centres put in r^-2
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
    data = TMP / "zoom-data"
    twin = data / "TNG300" / "clump-twin"
    clump_twin(twin)
    (twin / "twin.json").write_text(json.dumps({"sim": "TNG300", "particles": 24, "box_mpc_h": 60.0, "redshifts": [0], "cosmology": {"h": 0.6774}}))
    # the data root's finished runs are there to choose; nothing is run before a cluster is chosen
    d = dump_twin({"zoom": {"data_root": str(data)}})
    assert [t[1] for t in d["twins"]] == [str(twin)] and "24³ particles" in d["twins"][0][0], d["twins"]
    assert d["clusters"] == [] and "Find the clusters, then choose one in the table" in d["window"]["line"] and button(d, "run") == button(d, "queue") == "off", d["window"]
    d = dump_twin({"zoom": {"data_root": str(TMP / "nowhere")}})
    assert d["twins"] == [] and "Choose the simulation to zoom in on" in d["window"]["line"] and button(d, "find") == "off", d
    d = dump_twin({"zoom": {"twin": str(twin), "find": True, "row": 1, "refine": 2, "redshifts": "0, 1", "estimate": True, "run": True, "queue": True, "grab": str(TMP / "window.png")}})
    rows = d["clusters"]
    assert d.get("cut", []) == [], d["cut"]
    assert len(rows) == 2 and d["searches"] == 0 and d["searched"] == 1, d
    m = [float(r[0]) for r in rows]
    x = [float(v) for v in rows[0][3].split(",")]                 # (in Mpc, as every length in the window)
    assert m[0] > 2 * m[1] > 0 and abs(x[0] * 0.6774 - 15) < 0.8 and rows[0][4] == "\u2013", rows
    assert "Particles: " in d["window"]["needs"] and "\nMemory: about" in d["window"]["needs"] and "\nDisk: " in d["window"]["needs"], d["window"]
    assert "lamina" not in d["window"]["needs"], d["window"]
    assert button(d, "run") == "on" and button(d, "use") == "hidden", d["window"]
    folder = twin.with_name("clump-twin-zoom-halo2-2x")      # (beside its twin)
    j = d["job"]
    a = j["steps"][1]["argv"]
    assert j == d["queued"] and j["kind"] == "zoom" and [s["argv"][0] for s in j["steps"][:2]] == ["mkdir", str(LAMINA)], j
    assert j["steps"][2]["argv"][1:] == [str(REPO / "python/plot/plot_zoom.py"), str(folder), "--map"], j
    assert a[1:3] == ["zoom", str(twin)] and flag_value(a, "--halo") == "2" and flag_value(a, "--refine") == "2", a
    assert flag_value(a, "--redshifts") == "0,1" and flag_value(a, "--out") == str(folder) and flag_value(a, "--snapshot") == "0", a
    assert j["steps"][1]["tee"] == str(folder / "zoom.runlog") and not folder.exists(), j
    # the clusters found once are there at once the next time
    d = dump_twin({"zoom": {"twin": str(twin)}})
    assert d["clusters"] == rows and d["searched"] == 0 and d["folder"].endswith("clump-twin-zoom-halo1-4x"), d
    assert "2 clusters at z = 0, the most massive first" in d["note"], d["note"]
    # an answer of 'Work it out' for another choice than the one shown is dropped
    d = dump_twin({"zoom": {"twin": str(twin), "refine": 2, "later": [{"click": "estimate"}, {"refine": 4}, {"wait": True}]}})
    assert d["window"]["needs"] == "" and button(d, "estimate") == "on", d["window"]
    # nor does it stay beside the folder of another zoom, or when the table starts at its first cluster again
    held = TMP / "a stopped zoom"
    (held / "tree").mkdir(parents=True)
    (held / "tree/restart.hdf5").write_bytes(b"")
    (held / "zoom.json").write_text(json.dumps({"parent": {"folder": str(twin)}, "target": {"halo": 2}, "refine": 2, "redshifts": [1, 0], "code": "tree"}))
    for step in ({"folder": str(held)}, {"click": "find"}):
        d = dump_twin({"zoom": {"twin": str(twin), "refine": 2, "later": [{"click": "estimate"}, {"wait": True}, step, {"wait": True}]}})
        assert d["window"]["needs"] == "", (step, d["window"])
    # another data folder: its own runs, not the one of before that nobody chose
    other = TMP / "zoom-data 2"
    shutil.copytree(twin, other / "TNG300/other-twin")
    d = dump_twin({"zoom": {"data_root": str(data), "later": [{"data_root": str(other)}, {"wait": True}]}})
    assert [t[1] for t in d["twins"]] == [str(other / "TNG300/other-twin")] and d["folder"].startswith(str(other)), d
    d = dump_twin({"zoom": {"data_root": str(data), "twin": str(other / "TNG300/other-twin"), "later": [{"data_root": str(TMP / "nowhere")}, {"wait": True}]}})
    assert [t[1] for t in d["twins"]] == [str(other / "TNG300/other-twin")], d["twins"]       # (one from elsewhere stays)
    # a run that finishes during a search is in the list after it
    (other / "TNG300/other-twin/clusters_000.json").unlink()
    ended = {str(other / "TNG300/later-twin" / f): "" for f in ("ics/ics.hdf5", "output/snapshot_000.hdf5")}
    ended[str(other / "TNG300/later-twin/twin.json")] = (twin / "twin.json").read_text()
    d = dump_twin({"zoom": {"data_root": str(other), "later": [{"click": "find"}, {"files": ended, "ended": True}, {"wait": True}]}})
    assert len(d["twins"]) == 2 and len(d["clusters"]) == 2, d
    # a twin that has not finished cannot be zoomed in on: its clusters are not the last ones yet
    half = data / "TNG300" / "half-twin"
    clump_twin(half)
    (half / "twin.json").write_text(json.dumps({"sim": "TNG300", "particles": 24, "box_mpc_h": 60.0, "code": "pm", "redshifts": [1, 0], "cosmology": {"h": 0.6774}}))
    d = dump_twin({"zoom": {"data_root": str(data)}})
    assert [t[1] for t in d["twins"]] == [str(twin)], d["twins"]
    d = dump_twin({"zoom": {"twin": str(half), "find": True}})
    assert "is not a finished one (1 of its 2 snapshots)" in d["window"]["line"] and button(d, "run") == button(d, "find") == "off", d["window"]
    # a window that stays open: the run that finished meanwhile is there, and a table of another snapshot than the last is made again
    last = {str(half / "twin.json"): json.dumps({"sim": "TNG300", "particles": 24, "box_mpc_h": 60.0, "code": "pm", "redshifts": [0], "cosmology": {"h": 0.6774}})}
    d = dump_twin({"zoom": {"data_root": str(data), "later": [{"files": last, "ended": True}, {"wait": True}]}})
    assert [t[1] for t in d["twins"]] == [str(twin), str(half)] and d["clusters"] == rows, d["twins"]
    # why a search found nothing stays there for a user who was elsewhere
    d = dump_twin({"zoom": {"twin": str(half), "later": [{"files": {str(half / "output/snapshot_000.hdf5"): "no longer HDF5", str(half / "clusters_000.json"): None}}, {"click": "find"}, {"wait": True}, {"look": True}]}})
    assert d["clusters"] == [] and "\u2716" in d["note"] and len(d["note"]) > 10, d["note"]
    # another simulation's folder is no zoom's: nothing finished, nothing that goes on, nothing to draw
    d = dump_twin({"zoom": {"twin": str(twin), "folder": str(twin)}})
    assert "holds another simulation" in d["window"]["line"] and button(d, "use") == button(d, "draw") == "hidden" and button(d, "run") == "off", d["window"]
    # a run that stopped: Run goes on with it, no cluster needed, and it is named as what it is
    (folder / "tree").mkdir(parents=True)
    (folder / "tree/restart.hdf5").write_bytes(b"")
    (folder / "zoom.json").write_text(json.dumps({"parent": {"folder": str(twin)}, "target": {"halo": 2}, "refine": 2, "redshifts": [1, 0], "code": "tree"}))
    r = dump_twin({"zoom": {"twin": str(twin), "folder": str(folder), "run": True}})
    assert r["job"]["steps"][1]["argv"][1:] == ["zoom", str(folder), "--continue"], r
    assert "A zoom on cluster 2 of clump-twin, 2\u00d7 the particles per axis, stopped in this folder with 0 of its 2 snapshots (z = 1, 0) written" in r["window"]["line"], r["window"]
    assert r["job"]["summary"] == "clump-twin-zoom-halo2-2x, going on" and flag_value(r["job"]["steps"][1]["argv"], "--halo") is None, r["job"]
    # its initial conditions only (stopped early): it goes on too. One made for Gadget-4 does not: run_zoom.sh is its own way
    z = json.loads((folder / "zoom.json").read_text())
    (folder / "tree/restart.hdf5").unlink()
    (folder / "ics").mkdir()
    (folder / "ics/ics.hdf5").write_bytes(b"")
    r = dump_twin({"zoom": {"twin": str(twin), "folder": str(folder), "run": True}})
    assert r["job"]["steps"][1]["argv"][1:] == ["zoom", str(folder), "--continue"], r
    (folder / "output/restartfiles").mkdir(parents=True)
    (folder / "zoom.json").write_text(json.dumps({**z, "code": "gadget4"}))
    r = dump_twin({"zoom": {"twin": str(twin), "folder": str(folder), "run": True}})
    assert "was made for Gadget-4: run_zoom.sh there runs it" in r["window"]["line"] and "job" not in r and button(r, "run") == "off", r["window"]
    # a finished one: the Grids tab in the window around its cluster, run for real; finer than 4096 cells in a window only
    done = TMP / "zoom-done"
    mock_twin(done)
    with h5py.File(done / "output/snapshot_001.hdf5", "a") as h, h5py.File(done / "ics/ics.hdf5") as q:
        h["PartType1/InitialCoordinates"] = q["PartType1/Coordinates"][:]
    window = [30.0, 60.0, 45.0, 75.0, 10.0, 40.0]
    with h5py.File(done / "output/snapshot_001.hdf5") as h:
        box = float(h["Header"].attrs["BoxSize"])
    (done / "zoom.json").write_text(json.dumps({"window": {"grid": 80, "mpc_h": window}, "box_mpc_h": box, "redshifts": [1, 0]}))
    d = dump_twin({"zoom": {"twin": str(twin), "folder": str(done), "use": True}})
    assert "Finished: 2 snapshots" in d["window"]["line"] and button(d, "run") == "off" and button(d, "draw") == "on", d["window"]
    for busy, where in ((False, "job"), (True, "queued")):                    # its profile and map once more, now or behind another job
        f = dump_twin({"zoom": {"twin": str(twin), "folder": str(done), "busy": busy, "press": "draw"}})[where]
        assert [s["argv"][1:] for s in f["steps"]] == [[str(REPO / "python/plot/plot_zoom.py"), str(done), "--map"]], f
        assert f["summary"] == "Figures of zoom-done" and f["spec"]["figures"] is True and not f["problems"], f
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
    assert not any("outside" in str(p) for p in fine["problems"]) and any("outside 8..4096" in str(p) for p in whole["problems"]), (fine, whole)


def main():
    check("lamina job custom with curved cells, lattice sites, per-stream values, flat tetrahedra: program call, "
          "checks, kept settings, summary", t_jobs, required=True)
    check("the Grids tab's Cells, Lattice sites, Per-stream values and flat-tetrahedra rows: shown, enabled, read "
          "back (lamina-app --dump-tabs)", t_tabs)
    check("the job's program call run on a lattice: curved cells from the IDs and the Delaunay path with a window, "
          "the five per-stream maps written and equal to the records, offered by lamina explore outputs", t_runs,
          required=True)
    check("the Explore tab draws the per-stream maps of the curved-cell run (count, heaviest stream's density on a log "
          "scale, its share): the planes are the files' (lamina-app --explore-steps)", t_explore)
    check("the New simulation window: its choices, typing, finished, stopped and other runs' folders, the jobs of Run and Add to queue, its Use "
          "button's Grids job run on a mock twin (lamina-app --dump-twin)", t_twin)
    check("the New simulation window and what its folder holds: a run's settings come and go with it, other simulations, stopped runs, "
          "settings written, the data folder changed (lamina-app --dump-twin)", t_folders)
    check("the windows on a system whose numbers have a decimal comma", t_locale)
    check("a set of boxes that is there: how much is done, what a smaller choice deletes, a size of its own (lamina-app --dump-twin)", t_sets)
    check("simulations in the run panel: the solvers' steps on the bar, the queue's entries, a finished run is not run again (lamina-app "
          "--run-steps, --run-queue)", t_run_panel)
    check("the Zoom window: the runs to choose, a twin's clusters, what a zoom needs, the job, going on with one, and the Grids tab around "
          "the cluster, run on a mock zoom (lamina-app --dump-twin)", t_zoom)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
