"""The app's support for PS-DTFE's newer methods: curved cells on the particle lattice (--ps-elements), per-stream
values (--ps-cell-streams) and their maps, flat tetrahedra (--ps-flat-tets), and the Lattice twin dialog.
  * jobs: 'lamina job custom' with the new settings: the program call (no --gpu and no --partition on the CPU-only
    paths, --ps-subdivide only off its default, the lattice sites, the tiles), the checks (the refusals the binary
    would make, said before the run), the settings kept and read back, the summary;
  * tabs: 'lamina-app --dump-tabs' with those settings: the Grids tab's Cells, Lattice sites, Per-stream values and
    flat-tetrahedra rows show them, enable what applies, and read them back unchanged;
  * runs: the job's own program call run for real on a small lattice (curved cells from the IDs with per-stream
    values; the Delaunay path with per-stream values, a window and flat tetrahedra): the five per-stream maps are
    written, agree with the records (past the cap too), 'lamina streams' makes them again, and 'lamina explore
    outputs' offers them as fields; the Explore tab draws them (lamina-app --explore-steps);
  * twin: 'lamina-app --dump-twin': the dialog's presets (even particle counts, the -3 run's ICs found under the data
    root; the 1 Gpc boxes), a set of boxes with different seeds ('lamina box-set'), the job its Run button hands the run panel, and its Use button, which sets the Grids tab for curved cells
    on the twin's last snapshot; that job's program call then runs on a mock twin folder;
  * zoom: the Zoom dialog the twin dialog opens: the clusters of a mock twin found by './lamina zoom', what a zoom
    takes, the job its Run button hands over (going on with one that stopped), and its Use button: the Grids tab set
    for the window around the cluster, whose program call then runs.
Usage:  python3 tests/py_lamina_new_methods_app_test.py   (exit 0 = pass; needs ./lamina, ./PS-DTFE, ./lamina-app, h5py)"""
import json
import os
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
        assert twin["text"].startswith("Lattice twin"), twin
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


def t_twin():
    need(LAMINA, APP)
    root = TMP / "data"
    ics = root / "TNG100" / "TNG100-3-Dark" / "TNG100-3-Dark_ics.hdf5"
    ics.parent.mkdir(parents=True)
    ics.write_bytes(b"")
    d = dump_twin({"data_root": str(root), "sim": "TNG100", "particles": 121, "redshifts": "0, 1",
                   "folder": str(TMP / "twin"), "ics_only": True, "run": True})
    a = d["argv"]
    assert a[:3] == ["lamina", "twin", str(TMP / "twin")], a
    assert a[a.index("--sim") + 1] == "TNG100" and a[a.index("--particles") + 1] == "122", a   # odd -> even
    assert a[a.index("--redshifts") + 1] == "0,1" and "--ics-only" in a, a
    assert a[a.index("--code") + 1] == "pm", a                                # the particle-mesh run by default
    assert a[a.index("--check") + 1] == str(ics), a
    b = {x["text"]: x["enabled"] for x in d["buttons"]}
    assert b["Write the settings"] and not b["Run in the run panel"], b      # no monofonIC on this PATH
    assert not b["Use its last snapshot on the Grids tab"], b                # no snapshots yet
    j = d["job"]
    assert j["kind"] == "twin" and [s["argv"][0] for s in j["steps"]] == ["mkdir", str(REPO / "lamina")], j
    assert j["steps"][1]["argv"][1:] == a[1:] and j["steps"][1]["tee"] == str(TMP / "twin" / "twin.runlog"), j
    labels = [w.get("text") for w in widgets(d["dialog"], "label")]
    assert any("monofonIC NOT found" in (t or "") for t in labels), labels
    # Gadget-4: said in the command (lamina twin's default is not the same for every box), its program asked for; the
    # particle-mesh run does not need it
    g = dump_twin({"data_root": str(root), "sim": "TNG100", "folder": str(TMP / "twin"), "code": "gadget4",
                   "gadget": "/nowhere/Gadget4"})
    assert flag_value(g["argv"], "--code") == "gadget4" and g["argv"][g["argv"].index("--gadget4") + 1] == "/nowhere/Gadget4", g["argv"]
    assert g["job"]["spec"]["code"] == "gadget4", g["job"]
    glabels = [w.get("text") or "" for w in widgets(g["dialog"], "label")]
    assert any("Gadget-4 NOT found" in t for t in glabels), glabels
    # a particle-mesh run that stopped left pm/restart.hdf5: the run panel's job goes on with it, the settings' command not
    stopped = TMP / "twin-stopped"
    (stopped / "pm").mkdir(parents=True)
    (stopped / "pm/restart.hdf5").write_bytes(b"")
    r = dump_twin({"sim": "TNG100", "folder": str(stopped), "code": "pm", "run": True})
    assert r["job"]["steps"][1]["argv"][-1] == "--continue" and "--continue" not in r["argv"], r
    p = dump_twin({"data_root": str(root), "sim": "TNG100", "folder": str(TMP / "twin"), "gadget": "/nowhere/Gadget4"})
    assert "--gadget4" not in p["argv"] and p["job"]["spec"]["code"] == "pm", p["argv"]
    assert any("Gadget-4 not needed" in (w.get("text") or "") for w in widgets(p["dialog"], "label")), p["dialog"]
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
    # the 1 Gpc box, with its 910^3 particles as a choice of its own; a seed of its own is lamina twin's to pick
    for sim, n in (("Gpc", 624), ("Gpc-910", 910)):
        g = dump_twin({"sim": sim, "data_root": str(root300)})
        a = g["argv"]
        assert a[a.index("--sim") + 1] == "Gpc" and a[a.index("--particles") + 1] == str(n), a
        assert a[a.index("--code") + 1] == "pm" and "--check" not in a and a[2] == str(root300 / f"Gpc/Gpc-{n}"), a
    # more than one box: a 'lamina box-set' job; one box: a twin again, the choice of what stays greyed
    s = dump_twin({"sim": "TNG300", "boxes": 8, "keep": "tables", "redshifts": "1,0", "folder": str(TMP / "a set"), "run": True})
    a = s["argv"]
    assert a[:5] == ["lamina", "box-set", str(TMP / "a set"), "--boxes", "8"], a
    assert flag_value(a, "--sim") == "TNG300" and flag_value(a, "--keep") == "tables" and flag_value(a, "--redshifts") == "1,0", a
    assert "--check" not in a and "--reuse-ics" not in a and s["job"]["steps"][1]["argv"][1:] == a[1:], s["job"]
    assert any("8 boxes with seeds of their own" in (w.get("text") or "") for w in widgets(s["dialog"], "label")), s["dialog"]
    # a set that is there keeps to what it kept, unless another choice is made
    (TMP / "a set").mkdir()
    (TMP / "a set" / "set.json").write_text('{"made_by": "lamina box-set", "keep": "all"}')
    d = dump_twin({"sim": "TNG300", "boxes": 9, "folder": str(TMP / "a set")})
    assert "--keep" not in d["argv"], d["argv"]
    assert any("keep everything" in str(w) for w in widgets(d["dialog"], "combo")), widgets(d["dialog"], "combo")
    a = dump_twin({"sim": "TNG300", "boxes": 9, "folder": str(TMP / "a set"), "keep_later": "tables"})["argv"]
    assert flag_value(a, "--keep") == "tables", a
    home = TMP / "home"            # another set's choice does not carry over to a new folder
    (home / "DTFE-output/TNG300-box-set-624").mkdir(parents=True)
    (home / "DTFE-output/TNG300-box-set-624/set.json").write_text('{"made_by": "lamina box-set", "keep": "tables"}')
    a = dump_twin({"sim": "TNG300", "boxes": 5, "folder": str(TMP / "a new set")}, env={"HOME": str(home)})["argv"]
    assert flag_value(a, "--keep") == "snapshots", a
    a = dump_twin({"sim": "TNG300", "boxes": 1})["argv"]
    assert a[1] == "twin", a
    a = dump_twin({"sim": "TNG300", "boxes": 5})["argv"]
    assert a[2].endswith("TNG300-box-set-624"), a
    # the Use button on a finished twin: the Grids tab's own-file job, curved cells from the IDs, run for real
    folder = TMP / "twin-done"
    mock_twin(folder)
    (folder / "twin.json").write_text(json.dumps({"sim": "TNG300", "redshifts": [1, 0], "cosmology": {"h": 0.6774}}))
    d = dump_twin({"folder": str(folder), "use": True})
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
    twin = TMP / "clump-twin"
    clump_twin(twin)
    d = dump_twin({"zoom": {"twin": str(twin), "find": True, "row": 1, "refine": 2, "redshifts": "0, 1", "estimate": True, "run": True}})
    rows = d["clusters"]
    assert len(rows) == 2 and d["searches"] == 0, d
    m = [float(r[0]) for r in rows]
    assert m[0] > 2 * m[1] > 0 and rows[0][3].startswith("15.") and rows[0][4] == "\u2013", rows
    assert "particles:" in d["result"] and "memory: about" in d["result"], d["result"]
    b = {x["text"]: x["enabled"] for x in d["buttons"]}
    assert b["Run in the run panel"] and not b["Use its last snapshot on the Grids tab"], b
    folder = twin.with_name("clump-twin-zoom-halo2-2x")      # (beside its twin)
    j = d["job"]
    a = j["steps"][1]["argv"]
    assert j["kind"] == "zoom" and [s["argv"][0] for s in j["steps"][:2]] == ["mkdir", str(LAMINA)], j
    assert j["steps"][2]["argv"][1:] == [str(REPO / "python/plot/plot_zoom.py"), str(folder), "--map"], j
    assert a[1:3] == ["zoom", str(twin)] and flag_value(a, "--halo") == "2" and flag_value(a, "--refine") == "2", a
    assert flag_value(a, "--redshifts") == "0,1" and flag_value(a, "--out") == str(folder), a
    assert j["steps"][1]["tee"] == str(folder / "zoom.runlog") and not folder.exists(), j
    # a run that stopped: Run goes on with it, no cluster needed
    (folder / "tree").mkdir(parents=True)
    (folder / "tree/restart.hdf5").write_bytes(b"")
    r = dump_twin({"zoom": {"twin": str(twin), "folder": str(folder), "run": True}})
    assert r["job"]["steps"][1]["argv"][1:] == ["zoom", str(folder), "--continue"], r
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
    check("the Lattice twin dialog: presets, the 1 Gpc boxes, a set of boxes, the -3 run's ICs found, its run-panel job, its Use button's Grids job "
          "run on a mock twin (lamina-app --dump-twin)", t_twin)
    check("the Zoom dialog: a twin's clusters, what a zoom takes, the job, going on with one, and the Grids tab around "
          "the cluster, run on a mock zoom (lamina-app --dump-twin)", t_zoom)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
