"""The Plots tab as the owner uses it (src/app/plots_tab.cc, src/analysis/jobs_plot.cc): rows set by hand, saved settings and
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
TABLE = {s["key"]: s for s in json.loads((REPO / "src/analysis/figure_sets.json").read_text("utf-8"))["sets"]}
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
    return {"plots": got["jobs"]["plots"], "rows": rows, "checks": [t for t, _ in panel["checks"]], "run": panel["run"]["enabled"],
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
    assert got["commands"][0][-4:] == ["--maps", "velocity", "shear", "--force"] and got["rows"]["plots_smoothing"]["hidden"], got["commands"]
    assert "--smooth-mpc" not in got["commands"][0]
    got = app(plots(root, ["fields"], smooth_mpc=2.0), [{"fields_maps": []}])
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
    """A set without its data is grey with the reason, its options still there; a ticked one can be unticked."""
    rows = {i["data"]: i for i in app(plots(root, ["voidprof"]))["rows"]["figure_sets"]["items"] if i["data"]}
    assert rows["satellites"]["color"] == "#808080" and rows["satellites"]["tip"] == "no merger trees" and not rows["voidprof"]["color"], rows["satellites"]
    tried = app(plots(root, ["voidprof"]), [{"figure_sets": ["voidprof", "satellites"]}])["plots"]["sets"]
    assert tried == ["voidprof"], tried
    was = app(plots(root, ["voidprof", "satellites"]))
    assert was["plots"]["sets"] == ["voidprof", "satellites"] and any("Satellite orbits" in t and "merger trees" in t for t in was["checks"]), was["checks"]
    assert app(plots(root, ["voidprof", "satellites"]), [{"figure_sets": ["voidprof"]}])["plots"]["sets"] == ["voidprof"]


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
    check("a set without its data is grey and says why", lambda: t_missing(root))
    check("the Figures tab follows the Figures folder", lambda: t_folder(root))
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
