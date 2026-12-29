"""The Plots tab as the owner uses it (src/app/plots_tab.cc, src/analysis/jobs/jobs_plot.cc): rows set by hand, saved settings and
jobs of older versions loaded, on a data folder with grids, catalogues, runs and box sets as empty or tiny files. What each
script call is, against the reference: py_lamina_plot_job_test.py; the texts: py_lamina_tabs_test.py.
Usage:  python3 tests/py_lamina_plots_tab_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import shlex
import subprocess
from pathlib import Path

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_plots_tab_", paths=("tests",)))
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
TABLE = {s["key"]: s for s in json.loads((REPO / "src/analysis/jobs/figure_sets.json").read_text("utf-8"))["sets"]}
SIM = "TNG50-3-Dark"
BOX = 35 / 0.6774                      # Mpc
LADDER = {4: 10.0, 17: 5.0, 33: 2.0, 50: 1.0, 67: 0.5, 99: 0.0}


def header(path, z, box=35000.0):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h.create_group("Header").attrs.update(Redshift=z, HubbleParam=0.6774, **({"BoxSize": box} if box else {}))


def make_root(root):
    """TNG50-3-Dark with PS-DTFE grids of 32³ cells at four snapshots, TNG100-3-Dark with one snapshot, MyBox with two of its own."""
    for n, z in LADDER.items():
        d = root / "TNG50" / SIM / f"snapdir_{n:03d}"
        header(d / f"combined_{n:03d}.hdf5", z)
        if n >= 33:
            for ext in ("a_den", "a_streams"):
                (d / f"ps_output.{ext}").write_bytes(b"\0" * 4 * 32 ** 3)
        if n == 67:
            for ext, k in (("a_den", 1), ("a_vel", 3)):
                (d / f"output.{ext}").write_bytes(b"\0" * 4 * k * 32 ** 3)
    header(root / "TNG100" / "TNG100-3-Dark" / "snapdir_099" / "combined_099.hdf5", 0.0, 75000.0)
    for n, z in ((3, 1.9), (7, 0.1)):
        header(root / "MyBox" / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5", z, 50000.0)
    (root / "seeds" / "combined").mkdir(parents=True)
    (root / "seeds" / "combined" / "population.h5").write_bytes(b"")
    return root


def app(jobs=None, sets=(), settings=None, **request):
    """The Plots tab's dump after the rows are set."""
    env = {**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "HOME": str(TMP), "XDG_CONFIG_HOME": str(TMP / "cfg")}
    env.pop("LAMINA_DATA_ROOT", None)
    req = TMP / "request.json"
    req.write_text(json.dumps({"tabs": [3], "set": list(sets), **({"jobs": jobs} if jobs else {}), **request}))
    pr = subprocess.run([str(APP), *(["--settings", str(settings)] if settings else []), "--dump-tabs", str(req)], capture_output=True,
                        text=True, timeout=300, env=env)
    assert pr.returncode == 0, pr.stderr[-800:]
    got = json.loads(pr.stdout)
    rows = {}

    def walk(node):
        if isinstance(node, dict) and node.get("id"):
            rows[node["id"]] = node
        for v in node.values() if isinstance(node, dict) else node if isinstance(node, list) else ():
            walk(v)
    walk(got["tabs"][0])
    panel = got["tabs"][0]["panel"]
    return {"plots": got["jobs"]["plots"], "rows": rows, "page": got["tabs"][0]["page"], "checks": [t for t, _ in panel["checks"]], "run": panel["run"]["enabled"],
            "commands": [shlex.split(ln) for ln in panel["commands"].splitlines() if "/plot_" in ln or "analyze.py" in ln]}


def plots(root, sets, sim=SIM, snapshots=(99,), **more):
    spec = {"data_root": str(root), "sim": sim, "snapshots": list(snapshots)}
    return {"spec": spec, "plots": {**spec, "sets": list(sets), **more}}


def after(argv, flag, n=1):
    return argv[argv.index(flag) + 1:argv.index(flag) + 1 + n] if flag in argv else None


def items(row):
    return [(i["data"] if isinstance(i, dict) else i[1]) for i in row["items"]]


def ticked(row):
    return [i["data"] for i in row["items"] if i["check"] == 2]


def t_lists(root):
    """Simulations, snapshots and folders from lists: what is on disk, today's starting values where they are there."""
    got = app(plots(root, ["halotrack", "voidfate"]))["rows"]
    assert items(got["halotrack_ref"]) == [str(n) for n in LADDER] or items(got["halotrack_ref"]) == list(LADDER), got["halotrack_ref"]
    assert got["halotrack_ref"]["text"].startswith("099") and got["voidfate_ref_snap"]["text"].startswith("033")
    mine = app(plots(root, ["halotrack"], "MyBox", (7,)))
    assert mine["rows"]["halotrack_ref"]["text"].startswith("007") and mine["rows"]["voidfate_ref_snap"]["text"].startswith("003"), \
        "the snapshots nearest in redshift"
    assert after(mine["commands"][0], "--start-snap") == ["7"]
    assert ticked(got["crossbox_sims"]) == [SIM, "TNG100-3-Dark"]
    alone = TMP / "alone"
    if not alone.exists():
        header(alone / "MyBox" / "snapdir_007" / "combined_007.hdf5", 0.1)
        header(alone / "Other" / "snapdir_007" / "combined_007.hdf5", 0.1)
    assert ticked(app(plots(alone, ["crossbox"], "Other", (7,)))["rows"]["crossbox_sims"]) == ["Other"]
    moved = app(plots(root, ["crossbox"]), data_root=str(alone))
    assert ticked(moved["rows"]["crossbox_sims"]) and set(ticked(moved["rows"]["crossbox_sims"])) <= {"MyBox", "Other"}
    # a simulation chosen, its snapshots; one that is gone stays and is named before Run
    got = app(plots(root, ["voidpairs"]), [{"voidpairs_other": "MyBox"}, {"voidpairs_other_snaps": ["7"]}])
    assert after(got["commands"][0], "--other") == ["MyBox"] and after(got["commands"][0], "--other-snaps") == ["7"], got["commands"]
    back = app(plots(root, ["voidpairs"]), [{"voidpairs_other": "MyBox"}, {"voidpairs_other_snaps": ["7"]}, {"voidpairs_other": "TNG100-3-Dark"}])
    assert "--other-snaps" not in back["commands"][0], back["commands"]
    gone = app(plots(root, ["voidpairs"], options={"voidpairs": {"other": "Gone-1"}}))
    assert gone["rows"]["voidpairs_other"]["text"] == "Gone-1" and not gone["run"] and any("Gone-1 not found" in t for t in gone["checks"]), gone["checks"]
    got = app(plots(root, ["boxset"]))
    assert "seeds" in [i[0] for i in got["rows"]["boxset_folder"]["items"]] and not got["run"]
    got = app(plots(root, ["boxset"]), [{"boxset_folder": str(root / "seeds")}])
    assert got["run"] and after(got["commands"][0], "--set") == [str(root / "seeds")]
    (root / "Bare").mkdir(exist_ok=True)                          # (a simulation without snapshots: this set uses none)
    bare = app(plots(root, ["boxset"], "Bare", (), options={"boxset": {"folder": str(root / "seeds")}}))
    assert bare["run"] and not bare["rows"]["snapshots"]["enabled"], bare["checks"]
    table = app(plots(root, ["antihalos"]), [{"antihalos_table": str(TMP / "no.h5")}])
    assert not table["run"] and any("no.h5 not found" in t for t in table["checks"]), table["checks"]


def visible(got, key):
    return {o["key"]: not got["rows"][f"{key}_{o['key']}"]["hidden"] for o in TABLE[key]["opts"] if not o.get("old")}


def t_effect(root):
    """An option without an effect is hidden, or grey where what rules it out stands below it; so are the shared rows."""
    for key, option, value, there in (("voidenv", "factor", ("criterion", "density-raw"), None), ("voidtrack", "exclusive", ("link", "particles"), None),
                                      ("voidpop", "fixed_r_smooth", ("size_fixed_r", True), None), ("halotrack", "image_scale", ("images", 0), False),
                                      ("halotrack", "top", ("subhalos", "12"), False), ("skeleton", "radius", ("voids", False), False),
                                      ("phasehalos", "gamma", ("accretion", True), None), ("core", "only", ("mode", "check"), False)):
        off, on = (app(plots(root, [key]), steps) for steps in ([], [{f"{key}_{value[0]}": value[1]}]))
        assert visible(off, key)[option] != visible(on, key)[option] and visible(on, key)[option] == (there is None), (key, option)
    both = app(plots(root, ["halotrack"]), [{"halotrack_shape_iterative": False}])
    assert visible(both, "halotrack")["shape_weight"], "the radii still use it"
    assert not visible(app(plots(root, ["halotrack"]), [{"halotrack_shape_iterative": False}, {"halotrack_shape_radii": ""}]), "halotrack")["shape_weight"]
    table = app(plots(root, ["antihalos"]), [{"antihalos_table": str(TMP / "no.h5")}])["rows"]
    assert not table["antihalos_min_particles"]["enabled"] and table["antihalos_min_particles"]["tip"] == "Not with Redraw from table"

    shared = ("plots_estimator", "plots_prefix", "plots_smoothing", "plots_least")
    for sets, want, snaps in ((["voidpop"], (True, True, True, False), False), (["voidprof"], (True, True, True, False), True),
                              (["antihalos"], (False,) * 4, False), (["satellites"], (False, False, False, True), True),
                              (["satellites", "voidpop"], (True,) * 4, True), (["pk"], (True, True, False, False), True)):
        got = app(plots(root, sets))["rows"]
        assert tuple(not got[k]["hidden"] for k in shared) == want and got["snapshots"]["enabled"] == snaps, (sets, [got[k]["hidden"] for k in shared])


def t_more(root):
    """At most seven rows of a set stand outside More, and what is changed under it is said on its line."""
    for key, s in TABLE.items():
        rows = {o["row"] or o["key"] for o in s["opts"] if not (o.get("more") or o.get("old") or o.get("when"))}
        assert len(rows) <= 7, (key, rows)
    got = app(plots(root, ["voidhalos"]), [{"voidhalos_x_bins": 12}, {"voidhalos_keep_overlaps": True}])
    assert after(got["commands"][0], "--x-bins") == ["12"] and "--keep-overlaps" in got["commands"][0]


def t_shared(root):
    """One smoothing and one Statistics row; a set's own least number per bin while the row says automatic."""
    got = app(plots(root, ["voidhalos", "haloassembly", "voidpop"], snapshots=(99, 50)),
              [{"plots_smoothing": 2.5}, {"plots_bootstrap": 50}, {"plots_least": 8}])
    assert len(got["commands"]) == 3
    for argv in got["commands"]:
        assert after(argv, "--smooth-mpc") == ["2.5"], argv
        if "population" not in argv[4 if "=" in argv[0] else 1] and not any("population" in w for w in argv):
            assert after(argv, "--n-boot") == ["50"] and after(argv, "--min-count") == ["8"], argv
    usual = app(plots(root, ["voidhalos", "haloassembly"]))
    assert not any(set(argv) & {"--n-boot", "--min-count", "--smooth-mpc", "--smooth"} for argv in usual["commands"])


def t_maps(root):
    """One set of field maps: the fields these grids hold, for either estimator, drawn again only when they changed or on
    'Redraw all'; the two sets of older versions and their hi-res maps in it."""
    five = ["density", "streams", "speed", "dispersion", "dispersion_tensor"]
    enabled = lambda got: [i["data"] for i in got["rows"]["fields_maps"]["items"] if i.get("enabled", True)]      # noqa: E731
    got = app(plots(root, ["fields"], snapshots=(99, 67)))
    assert [after(c, "--maps", 5) for c in got["commands"]] == [five] * 2 and enabled(got) == ["density", "streams"], (got["commands"], enabled(got))
    got = app(plots(root, ["fields"], snapshots=(67,)), [{"plots_estimator": "dtfe"}])
    assert enabled(got) == ["density", "speed", "velocity"] and got["run"], enabled(got)
    none = app(plots(root, ["fields"], snapshots=(67,)), [{"plots_estimator": "dtfe"}, {"fields_maps": ["streams"]}])
    assert not none["run"] and any("Field maps: no grid of the ticked fields" in t for t in none["checks"]), none["checks"]
    got = app(plots(root, ["fields"], smooth_mpc=2.0), [{"fields_maps": ["velocity", "shear"]}, {"plots_redraw": True}])
    assert got["commands"][0][-4:] == ["--maps", "velocity", "shear", "--force"] and got["rows"]["plots_smoothing_maps"]["hidden"], got["commands"]
    assert "--smooth-mpc" not in got["commands"][0]
    got = app(plots(root, ["fields"], smooth_mpc=2.0), [{"fields_maps_all": True}])
    assert len(after(got["commands"][0], "--maps", 99)) == 8 and after(got["commands"][0], "--smooth-mpc") == ["2"], got["commands"]
    assert app(plots(root, ["pointeval"]), [{"plots_redraw": True}])["commands"][0][-1] == "--force"
    once = app(plots(root, ["fields"], redraw=True), enqueue=[3])                  # (for the job it was ticked for)
    assert not once["plots"]["redraw"] and "--force" not in once["commands"][0], once["commands"]
    # the sets of older versions
    now = lambda *a, **k: app(plots(root, *a, **k))["plots"]      # noqa: E731
    was = now(["series"])
    assert (was["sets"], was["method"], was["options"]["fields"]["maps"]) == (["fields"], "dtfe", "density,velocity,divergence,shear"), was
    was = now(["series"], method="ps")
    assert (was["sets"], was["method"]) == (["fields"], "ps"), was
    was = now(["fields", "series"])
    assert (was["sets"], was["method"]) == (["fields"], "auto") and set(was["options"]["fields"]["maps"].split(",")) == {*five, "velocity", "divergence", "shear"}, was
    was = now(["fields"], options={"fields": {"pointeval_only": True}, "pointeval": {"force": True}})
    assert was["sets"] == ["pointeval"] and "force" not in was["options"]["pointeval"] and "pointeval_only" not in was["options"]["fields"], was


def t_core(root):
    """The standard analysis set takes the ticked snapshots and the tab's grids in every mode; without ticks a mode that only
    draws or checks takes every snapshot and says so."""
    for mode in ("check", "compute", "plot", "all", "export"):
        got = app(plots(root, ["core"], snapshots=(67, 99), method="dtfe", options={"core": {"mode": mode}}))
        argv = got["commands"][0]
        assert after(argv, mode, 5) == ["--snaps", "067", "099", "--estimator", "dtfe"], argv
        none = app(plots(root, ["core"], snapshots=(), options={"core": {"mode": mode}}))
        warned = any("no snapshot ticked, every one is taken" in t for t in none["checks"])
        assert none["run"] == warned == (mode in ("plot", "check")), (mode, none["checks"])
    got = app(plots(root, ["core"], prefix="ps_mw", options={"core": {"only": "plot_phi_delta.py"}}))["commands"][0]
    assert after(got, "--prefix") == ["ps_mw"] and "--estimator" not in got and after(got, "--only") == ["plot_phi_delta.py"], got


def t_older(root):
    """Settings and jobs of older versions: a smoothing in cells and the sets' own smoothing and statistics go into the shared
    rows, a smoothing in cells stays one while the size of a cell is not known, the void catalogues' own set is gone."""
    old = app(plots(root, ["voidprof"], smooth=4.0))
    assert abs(old["plots"]["smooth_mpc"] - 4 * BOX / 512) < 1e-3 and old["plots"]["smooth"] == 0, "cells of 512 along the box"
    assert app(plots(root, ["voidprof"], smooth=4.0, options={"voidprof": {"radius": "r_eff"}}))["plots"]["options"]["voidprof"]["radius"] == "r_eff"
    own = app(plots(root, ["voidhalos", "voidpop"], options={"voidhalos": {"smooth_mpc": 3.0, "n_boot": 77, "min_count": 9, "seed": 4},
                                                             "voidpop": {"smooth_mpc": 5.0}}))["plots"]
    assert (own["smooth_mpc"], own["n_boot"], own["min_count"], own["seed"]) in ((3.0, 77, 9, 4), (5.0, 77, 9, 4)), own
    nowhere = TMP / "nowhere"
    header(nowhere / "Strange" / "snapdir_001" / "combined_001.hdf5", 0.0, None)
    lost = app(plots(nowhere, ["voidprof"], "Strange", (1,), smooth=4.0))
    assert lost["plots"]["smooth"] == 4.0 and lost["plots"]["smooth_mpc"] == 0 and after(lost["commands"][0], "--smooth") == ["4"], lost["plots"]
    typed = app(plots(nowhere, ["voidprof"], "Strange", (1,), smooth=4.0), [{"plots_smoothing": 1.5}])
    assert after(typed["commands"][0], "--smooth-mpc") == ["1.5"] and "--smooth" not in typed["commands"][0], typed["commands"]
    gone = app(plots(root, ["voidcat", "voidprof"]))["plots"]
    assert gone["sets"] == ["voidprof"], gone["sets"]


def t_missing(root):
    """A set without its data is grey with the reason beside it and can be ticked and unticked; Checks says what is missing, but
    not what a job that waits will have made by then."""
    rows = {i["data"]: i for i in app(plots(root, ["voidprof"]))["rows"]["figure_sets"]["items"] if i["data"]}
    assert rows["satellites"]["color"] == "#808080" and rows["satellites"]["text"] == "Satellite orbits   (no merger trees)", rows["satellites"]
    assert not rows["voidprof"]["color"] and rows["voidprof"]["text"] == "Void profiles", rows["voidprof"]
    tried = app(plots(root, ["voidprof"]), [{"figure_sets": ["voidprof", "satellites"]}])
    assert tried["plots"]["sets"] == ["voidprof", "satellites"] and tried["run"], (tried["plots"]["sets"], tried["checks"])
    assert any("Satellite orbits" in t and "merger trees" in t for t in tried["checks"]), tried["checks"]
    was = app(plots(root, ["voidprof", "satellites"]))
    assert was["plots"]["sets"] == ["voidprof", "satellites"] and any("Satellite orbits" in t and "merger trees" in t for t in was["checks"]), was["checks"]
    assert app(plots(root, ["voidprof", "satellites"]), [{"figure_sets": ["voidprof"]}])["plots"]["sets"] == ["voidprof"]


def t_queued(root):
    """Figures of grids that a queued job will make: no warning, and none about another snapshot's or another output's."""
    header(root / "TNG50" / SIM / "combined_ics.hdf5", 127.0)
    here = {"data_root": str(root), "sim": SIM}
    early = lambda snaps, **k: {"spec": here, "plots": {**here, "snapshots": list(snaps), "sets": ["voidprof", "fields"], **k}}      # noqa: E731
    def queue(kind, **spec):
        ini = TMP / f"queue {kind}.ini"                          # (loaded with a job in it, a queue waits for Resume)
        text = json.dumps([{"id": "a", "kind": kind, "title": kind, "spec": {**here, **spec}, "state": "waiting"}])
        ini.write_text("[General]\nqueue=" + json.dumps(text) + "\n")
        return {"settings": ini}
    grids = queue("grids", snapshots=[17])
    lacks = lambda got: [t for t in got["checks"] if "grid" in t.lower()]      # noqa: E731
    alone = app(early((17,)))
    assert any("No grids for 017" in t for t in lacks(alone)), alone["checks"]
    waits = app(early((17,)), **grids)
    assert not lacks(waits) and waits["run"] and len(waits["commands"]) == 2, waits["checks"]
    said = lambda got: any("still in the queue" in t for t in got["checks"])      # noqa: E731
    assert said(waits) and not said(alone) and not said(app(early((50,)), **grids)), ("Run would draw before them", waits["checks"])
    rows = [{"kind": k, "title": k, "spec": {**here, "snapshots": [17], **more}, "state": "waiting"} for k, more in (("plots", {"sets": ["voidprof"]}), ("grids", {}))]
    for order, warned in ((rows, True), (rows[::-1], False)):
        (TMP / "rows.json").write_text(json.dumps({"queue": order, "start": False}))
        pr = subprocess.run([str(APP), "--run-queue", str(TMP / "rows.json")], capture_output=True, text=True, timeout=300,
                            env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "HOME": str(TMP), "XDG_CONFIG_HOME": str(TMP / "cfg")})
        detail = {r["text"].split(". ")[1]: r["detail"] for r in json.loads(pr.stdout)["before"]["rows"]}
        assert ("No grids for 017" in detail["plots"]) == warned, ("the checks of a job behind the one that makes its grids", detail["plots"])
    assert after(waits["commands"][0], "--maps", 5) == ["density", "streams", "speed", "dispersion", "dispersion_tensor"], waits["commands"]
    more = app(early((4, 17)), **grids)
    assert any("004" in t and "017" not in t for t in lacks(more)), more["checks"]
    assert lacks(app(early((17,), prefix="mine"), **grids)) and lacks(app(early((17,), method="dtfe"), **grids)), "other grids"
    can = lambda got: {i["data"] for i in got["rows"]["fields_maps"]["items"] if i.get("enabled", True)}      # noqa: E731
    assert "dispersion" not in can(app(early((67,)))) and "dispersion" in can(app(early((67,)), **queue("grids", snapshots=[67]))), "fields of grids to come"
    trees = lambda **k: [t for t in app(plots(root, ["satellites"]), **k)["checks"] if "merger trees" in t]      # noqa: E731
    assert trees() and trees(**grids) and not trees(**queue("data", download_trees=True, merge_trees=True))


def t_ticks(root):
    """'' is every figure and every field: all of them ticked, and all ticked is saved as '' again; none ticked: a check."""
    for key, option, word, whole in (("core", "only", "figure", None), ("pointeval", "fields", "field", None), ("fields", "maps", "field", 8)):
        name = f"{key}_{option}"
        usual = app(plots(root, [key]))
        assert usual["run"] and (whole or len(ticked(usual["rows"][name])) == len(usual["rows"][name]["items"])), (key, ticked(usual["rows"][name]))
        flag = "--only" if option == "only" else "--maps"
        assert whole or usual["plots"]["options"][key][option] == "" and flag not in usual["commands"][0], usual["commands"]
        first = usual["rows"][name]["items"][0]["data"]
        one = app(plots(root, [key]), [{f"{name}_none": True}, {name: [first]}])
        assert one["run"] and after(one["commands"][0], flag, 9) == [first], one["commands"]
        back = app(plots(root, [key], options={key: {option: first}}), [{f"{name}_all": True}])
        assert back["plots"]["options"][key][option] == "" if not whole else len(after(back["commands"][0], flag, 9)) == whole, back["commands"]
        none = app(plots(root, [key]), [{f"{name}_none": True}])
        assert not none["run"] and any(t.endswith(f"{TABLE[key]['title']}: tick a {word}") for t in none["checks"]), none["checks"]
        kept = app({"plots": none["plots"]})
        assert not ticked(kept["rows"][name]) and not kept["run"], "saved and loaded again"
    panels = app(plots(root, ["panels"]), [{"panels_panels": ["sheet"]}])
    assert not panels["run"] and any("tick a panel" in t for t in panels["checks"]), panels["checks"]
    # the snapshots of the distributions
    for value in (False, True):
        got = app(plots(root, ["voidpop"]), [{"voidpop_panel_selected": value}])
        assert after(got["commands"][0], "--panel-snaps") == (["99"] if value else None) and got["plots"]["options"]["voidpop"]["panel_selected"] is value


def t_prefix(root):
    """The output prefix: a menu of the outputs there are, the usual one first, or one typed."""
    for n, name in ((67, "ps_mw"), (99, "ps_mw"), (99, "ps_curved")):
        for ext in ("a_den", "a_streams"):
            (root / "TNG50" / SIM / f"snapdir_{n:03d}" / f"{name}.{ext}").write_bytes(b"\0" * 4 * 32 ** 3)
    (root / "TNG50" / SIM / "snapdir_099" / "._ps_mw.a_den").write_bytes(b"\0" * 4096)      # (as macOS writes beside it on an exFAT disk)
    for key, name, sets in (("plots", "plots_prefix", ["voidprof"]), ("options", "voidpairs_other_prefix", ["voidpairs"])):
        read = lambda got: got["plots"]["prefix"] if key == "plots" else got["plots"]["options"]["voidpairs"]["other_prefix"]      # noqa: E731
        flag = "--prefix" if key == "plots" else "--other-prefix"
        got = app(plots(root, sets))
        assert [i[0] if isinstance(i, list) else i["text"] for i in got["rows"][name]["items"]] == ["the usual grids", "ps_curved", "ps_mw"], got["rows"][name]
        assert read(got) == "" and flag not in got["commands"][0], got["commands"]
        for value in ("ps_mw", "my own"):
            got = app(plots(root, sets), [{name: value}])
            assert read(got) == value and got["commands"] and after(got["commands"][0], flag) == [value], (value, got["commands"], got["checks"])
            kept = app({"plots": got["plots"]})
            assert read(kept) == value and kept["rows"][name]["text"] == value, kept["rows"][name]
            assert read(app({"plots": got["plots"]}, [{name: ""}])) == ""
    other = app(plots(root, ["voidpairs"]), [{"voidpairs_other": "MyBox"}])["rows"]["voidpairs_other_prefix"]
    assert len(other["items"]) == 1, "the second run's outputs"


def t_smoothings(root):
    """A length for the maps and one for the voids; a job saved with one uses it for both."""
    got = app(plots(root, ["fields", "voidprof"]), [{"plots_smoothing_maps": 1.5}, {"plots_smoothing": 3}])
    assert [after(c, "--smooth-mpc") for c in got["commands"]] == [["1.5"], ["3"]], got["commands"]
    assert (got["plots"]["smooth_maps_mpc"], got["plots"]["smooth_mpc"]) == (1.5, 3)
    was = app(plots(root, ["fields", "voidprof"], smooth_mpc=2.0))
    assert [after(c, "--smooth-mpc") for c in was["commands"]] == [["2"], ["2"]] and was["plots"]["smooth_maps_mpc"] == 2, was["commands"]
    only = app(plots(root, ["fields", "voidprof"]), [{"plots_smoothing": 3}])["commands"]
    assert [after(c, "--smooth-mpc") for c in only] == [None, ["3"]], only
    for sets, shown in ((["fields"], (True, False)), (["voidprof"], (False, True)), (["fields", "voidprof"], (True, True))):
        rows = app(plots(root, sets))["rows"]
        assert tuple(not rows[k]["hidden"] for k in ("plots_smoothing_maps", "plots_smoothing")) == shown, sets
    assert rows["plots_smoothing_maps"]["special"] == "none" and rows["plots_smoothing"]["special"] == "automatic"
    cells = app(plots(root, ["fields", "voidprof"], smooth=4.0))["plots"]
    assert abs(cells["smooth_maps_mpc"] - 4 * BOX / 32) < 1e-3 and abs(cells["smooth_mpc"] - 4 * BOX / 512) < 1e-3, "cells of the grids, and of 512 along the box"


def t_folded(root):
    """The headings fold and say how many of theirs are ticked; it is remembered; a ticked set's options are shown."""
    ini = TMP / "folded.ini"
    ini.unlink(missing_ok=True)
    rows = lambda got: {i["data"] or i["text"]: i for i in got["rows"]["figure_sets"]["items"]}      # noqa: E731
    heads = lambda got: [i["text"] for i in got["rows"]["figure_sets"]["items"] if not i["data"]]      # noqa: E731
    first = app(plots(root, ["fields", "voidprof", "voidpop"]), settings=ini)
    assert heads(first) == ["\u25be Maps", "\u25be Voids", "\u25b8 Halos", "\u25b8 Statistics"], "those with a ticked set are open"
    assert rows(first)["core"]["hidden"] and "hidden" not in rows(first)["voidpop"], rows(first)["core"]
    got = app(plots(root, ["fields", "voidprof", "voidpop"]), [{"figure_sets": "Voids"}, {"figure_sets": "Statistics"}], settings=ini)
    assert heads(got) == ["\u25be Maps", "\u25b8 Voids   2 ticked", "\u25b8 Halos", "\u25be Statistics"], heads(got)
    assert rows(got)["voidpop"]["hidden"] and "hidden" not in rows(got)["core"] and got["plots"]["sets"] == ["fields", "voidpop", "voidprof"], got["plots"]["sets"]
    left, up, right, down, space = 0x01000012, 0x01000013, 0x01000014, 0x01000015, 0x20      # (Qt::Key_)
    for keys, want in (([left], "\u25b8 Maps   1 ticked"), ([space], "\u25be Maps"), ([left, down, right], "\u25b8 Maps   1 ticked")):
        keyed = app(plots(root, ["fields", "voidprof", "voidpop"]), [{"figure_sets": {"keys": [up] * 40 + keys}}], settings=ini)
        assert heads(keyed)[0] == want and keyed["plots"]["sets"] == ["fields", "voidpop", "voidprof"], ("by keyboard", heads(keyed))
    assert heads(keyed)[1] == "\u25be Voids", ("the next heading below a folded one", heads(keyed))
    app(plots(root, ["fields", "voidprof", "voidpop"]), [{"figure_sets": {"keys": [up] * 40 + [right, *[down] * 40, *[up] * 40]}}, {"figure_sets": "Voids"}], settings=ini)
    again = app(plots(root, ["fields", "voidprof"]), settings=ini)
    assert heads(again) == ["\u25be Maps", "\u25b8 Voids   1 ticked", "\u25b8 Halos", "\u25be Statistics"], "remembered"
    for key in ("voidenv", "crossbox"):
        shown = app(plots(root, ["fields"]), [{"figure_sets": ["fields", key]}], settings=ini)
        assert shown["rows"]["figure_options"]["title"] == TABLE[key]["title"], shown["rows"]["figure_options"]["title"]


def t_words(root):
    """What a 0 means stands in the box, what a choice means in its tooltip, the length of the boxes' comparison before the run."""
    rows = app(plots(root, ["voidhalos", "pk", "voidenv"]), [{"voidenv_criterion": "velocity"}])["rows"]
    for name, word in (("pk_nbins", "every mode"), ("voidhalos_randoms", "none"), ("voidhalos_fit_x", "all shells"), ("tidaltorque_grid", "automatic"),
                       ("panels_vmin", "automatic"), ("panels_dpi", "native"), ("skeleton_sheet_min_density", "all")):
        shown = app(plots(root, [name.split("_")[0]]), [{name: 0}])["rows"][name]
        assert shown["value"] == shown["range"][0] and shown["special"] == word, (name, shown)
    assert "shell from 2 to 3 R_v" in rows["voidenv_criterion"]["tip"], rows["voidenv_criterion"]
    assert "density" in app(plots(root, ["voidenv"]), [{"voidenv_criterion": "density-smoothed"}])["rows"]["voidenv_criterion"]["tip"]
    length = f"{next(o['default'] for o in TABLE['crossbox']['opts'] if o['key'] == 'smooth_mpc'):g} Mpc"
    assert length in json.dumps(app(plots(root, ["crossbox"]))["page"], ensure_ascii=False), "the length the boxes are compared at"
    assert "3.5 Mpc" in json.dumps(app(plots(root, ["crossbox"]), [{"plots_smoothing": 3.5}])["page"], ensure_ascii=False)
    help_of = lambda key, k: next(o["help"] for o in TABLE[key]["opts"] if o["key"] == k)      # noqa: E731
    assert "2021" in help_of("phasehalos", "dk14") and "2017" in help_of("phasehalos", "rho_satellites")


def t_folder(root):
    """The Figures tab lists another figures folder as soon as that is chosen in Settings."""
    one, two = TMP / "figures one", TMP / "figures two"
    for d, name in ((one, "first.png"), (two, "second.png")):
        d.mkdir()
        (d / name).write_bytes(b"")
    steps = TMP / "folder.json"
    steps.write_text(json.dumps({"steps": [
        {"tab": 3}, {"results": "Figures"}, {"fields": [{"figures_mode": "All figures"}]}, {"folders": {"figures": str(one)}}, {"widgets": True},
        {"folders": {"figures": str(two)}}, {"widgets": True}]}))
    env = {**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "HOME": str(TMP), "XDG_CONFIG_HOME": str(TMP / "cfg")}
    pr = subprocess.run([str(APP), "--root", str(root), "--explore-steps", str(steps)], capture_output=True, text=True, timeout=300, env=env)
    assert pr.returncode == 0, pr.stderr[-800:]
    listed = [[n for n in ("first.png", "second.png") if n in json.dumps(d["panel"])] for d in json.loads(pr.stdout) if "panel" in d]
    assert listed == [["first.png"], ["second.png"]], listed


def main():
    if not APP.is_file():
        raise Skip("./lamina-app is not built (make app)")
    root = make_root(TMP / "root")
    check("simulations, snapshots, runs and box sets are chosen from what is on disk and checked before Run", lambda: t_lists(root))
    check("options and shared rows without an effect are hidden or grey", lambda: t_effect(root))
    check("the rarely used options stand under More", lambda: t_more(root))
    check("one smoothing and one Statistics row for every set", lambda: t_shared(root))
    check("one set of field maps, of the fields the grids hold", lambda: t_maps(root))
    check("the standard analysis set draws the ticked snapshots and grids", lambda: t_core(root))
    check("settings and jobs of older versions", lambda: t_older(root))
    check("a set without its data is grey, says why and can be ticked", lambda: t_missing(root))
    check("no warning about grids that a queued job makes", lambda: t_queued(make_root(TMP / "queued")))
    check("lists that start with everything ticked, and nothing ticked", lambda: t_ticks(root))
    check("the output prefix from a menu or typed", lambda: t_prefix(root))
    check("a smoothing for the maps and one for the voids", lambda: t_smoothings(root))
    check("the list of figure sets folds", lambda: t_folded(root))
    check("boxes say what a 0 means, choices what they are", lambda: t_words(root))
    check("the Figures tab follows the Figures folder", lambda: t_folder(root))
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
