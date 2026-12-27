"""lamina job data (src/analysis/jobs_data.cc) against the launcher's Python (tests/reference/gui/runspec_data.py), which the Qt
app replaces: the same Data job (downloads and merges) worked out from the same saved settings over the same disk.
  * random: a few hundred random Data jobs over a temp data root whose snapshots, group catalogues, merger trees and
    initial conditions are raw chunks, merged, half merged (a stopped merge's '.partial') or missing, with and
    without an API key: whether it may start, the download and merge steps and their order, the byte estimates, what
    is on disk, the snapshot list;
  * TNG's own fields, which the launcher does not have: which snapshots' columns are fetched, with what else the job does and
    what is on the disk; the script's lists of columns and of full snapshots are lamina's.
  * words: what the app says of these jobs, as in tests/golden/app/py_lamina_data_job_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_data_job_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import random
import re
import subprocess
from pathlib import Path

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, hide_dtfe_runs, setup, summary

TMP = Path(setup("lamina_djob_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
HOME = TMP / "home"
HOME.mkdir()
os.environ["HOME"] = str(HOME)            # the API key file (~/.tng_api_key) both sides look for
os.environ["USERPROFILE"] = str(HOME)     # (Windows: Path.home() reads this, not HOME)
os.environ.pop("TNG_API_KEY", None)
os.environ.pop("LAMINA_DATA_ROOT", None)

import _job_reports  # noqa: E402
import _reference_patches  # noqa: E402
import runspec as rs  # noqa: E402
import runspec_data as rd  # noqa: E402

_reference_patches.apply_data()
ROOT = TMP / "data root"


def make_root():
    def touch(p, size=0):
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.truncate(size)
    sp = ROOT / "TNG50" / "TNG50-3-Dark"
    touch(sp / "snapdir_004" / "snap_004.0.hdf5")
    touch(sp / "snapdir_004" / "snap_004.1.hdf5")
    touch(sp / "snapdir_033" / "combined_033.hdf5")
    touch(sp / "snapdir_050" / "combined_050.hdf5.partial", 3 * 10 ** 8)
    touch(sp / "snapdir_200" / "snap_200.0.hdf5")
    touch(sp / "groups_033" / "fof_subhalo_tab_033.0.hdf5")
    touch(sp / "groups_099" / "combined_fof_subhalo_tab_099.hdf5")
    touch(sp / "groups_067" / "combined_fof_subhalo_tab_067.hdf5.partial", 10 ** 6)
    touch(sp / "groups_" / "x")
    touch(sp / "Merger Trees" / "tree_extended.0.hdf5")
    touch(sp / "Merger Trees" / "tree_extended.1.hdf5")
    touch(sp / "snap_ics.hdf5")
    sp = ROOT / "TNG100" / "TNG100-3-Dark"
    touch(sp / "Merger Trees" / "combined_tree_extended.hdf5")
    touch(sp / "combined_ics.hdf5")
    touch(sp / "snapdir_099" / "combined_099.hdf5")
    touch(sp / "combined_ics.hdf5.partial", 5 * 10 ** 7)
    (ROOT / "TNG300-1").mkdir(parents=True)
    (ROOT / "mysim").mkdir(parents=True)


def lamina_job(specs, env):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "data", "--python", rs.PYTHON], input=json.dumps(specs),
                        capture_output=True, text=True, timeout=120, env=env)
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def py_report(d):
    s = rd.DataSpec.from_dict(dict(d))
    todo = s._todo()
    return {"dict": s.to_dict(), "problems": [list(p) for p in s.problems()], "steps": [_job_reports.step_json(st) for st in s.steps()],
            "stale_partials": [str(p) for p in s.stale_partials()], "download_bytes": list(s.download_bytes()),
            "summary": rs.job_summary("data", s), "data_snapshots": rd.data_snapshots(s.sim_path()),
            "states": {str(n): st for n, st in todo["states"].items()}, "sim_state": rd.sim_state(s.sim_path())}


def compare(specs):
    _job_reports.compare("data", specs, lamina_job(specs, {**os.environ, "LAMINA_REPO": str(REPO)}), py_report)


def random_spec(rng):
    pick = lambda xs: xs[rng.randrange(len(xs))]      # noqa: E731
    d = {}
    if rng.random() < 0.95:
        d["data_root"] = pick([str(ROOT)] * 6 + ["", str(TMP / "missing")])
    if rng.random() < 0.95:
        d["sim"] = pick(["TNG50-3-Dark"] * 4 + ["TNG100-3-Dark", "TNG300-1", "mysim", "", "bad name", "TNG50-3",
                         "x/y"])
    if rng.random() < 0.9:
        d["snapshots"] = sorted(rng.sample([4, 33, 50, 67, 99, 200], rng.randrange(0, 5)))
    for k in ("download_snapshots", "download_groupcats", "download_trees", "download_ics", "merge_snapshots",
              "merge_groupcats", "merge_trees", "convert_ics", "delete_chunks"):
        if rng.random() < 0.6:
            d[k] = rng.random() < 0.5
    return d


def random_jobs(seed, n):
    rng = random.Random(seed)
    return [random_spec(rng) for _ in range(n)]


def t_random():
    compare(random_jobs(4242, 300))


def t_missing_only():
    """Only what is missing is downloaded: a snapshot, a group catalogue or initial conditions that are there whole are only
    merged, and a job that downloads nothing needs no API key; one with a chunk missing or cut short is downloaded first."""
    import h5py
    sp = ROOT / "TNG300" / "TNG300-2-Dark"

    def chunks(folder, name, n, of, count):
        (sp / folder).mkdir(parents=True, exist_ok=True)
        for k in range(n):
            with h5py.File(sp / folder / f"{name}.{k}.hdf5", "w") as h:
                h.create_group("Header").attrs[count] = of
                h["x"] = [0.0] * 2000
        return sp / folder / f"{name}.{n - 1}.hdf5"
    chunks("snapdir_008", "snap_008", 2, 2, "NumFilesPerSnapshot")
    chunks("snapdir_013", "snap_013", 1, 4, "NumFilesPerSnapshot")
    cut = chunks("snapdir_017", "snap_017", 2, 2, "NumFilesPerSnapshot")
    cut.write_bytes(cut.read_bytes()[:-3000])
    chunks("groups_008", "fof_subhalo_tab_008", 1, 1, "NumFiles")
    with h5py.File(sp / "ics.hdf5", "w") as h:
        h["x"] = [0.0]
    d = {"data_root": str(ROOT), "sim": "TNG300-2-Dark"}
    both = {f"{a}_{what}": True for what in ("snapshots", "groupcats") for a in ("download", "merge")}
    jobs = [{**d, "snapshots": [8]}, {**d, "snapshots": [13]}, {**d, "snapshots": [17]}, {**d, "snapshots": [8, 13, 17]},
            {**d, "snapshots": [8], **both}, {**d, "snapshots": [8, 13], **both},
            {**d, "download_ics": True, "convert_ics": True}, {**d, "download_trees": True, "merge_trees": True}]
    compare(jobs)
    got = lamina_job(jobs, plain_env(TMP))
    steps = [[" ".join(st["label"].split()) for st in r["steps"]] for r in got]
    assert steps[:4] == [["merge snapshots 8"], ["download snapshots 13", "merge snapshots 13"], ["download snapshots 17", "merge snapshots 17"],
                         ["download snapshots 13 17", "merge snapshots 8 13 17"]], steps
    asked = [any("API key" in text for _, text in r["problems"]) for r in got]
    assert asked == [False, True, True, True, False, True, False, True], asked


FIELDS_ROOT = TMP / "fields root"
SCRIPT = REPO / "scripts" / "download_snapshots.sh"


def script_says(line):
    """What a line of bash prints with the script's own FULL_SNAPSHOTS and column_query"""
    text = SCRIPT.read_text("utf-8")
    parts = re.search(r"^FULL_SNAPSHOTS=.*$", text, re.M)[0], re.search(r"^column_query\(\).*?^}$", text, re.M | re.S)[0]
    return subprocess.run(["bash", "-uc", "\n".join([*parts, line])], capture_output=True, text=True, check=True).stdout.strip()


def query(sim, n):
    """{particle type: its columns} of the script's query for a snapshot"""
    ask = script_says(f"column_query {sim} {n}")
    return {{"gas": 0, "dm": 1}[part.split("=")[0]]: part.split("=")[1].split(",") for part in ask.split("&") if part}


def snapshot(sim, n, place, columns, files=2, of=None):
    """A snapshot's files with these columns {type: names}: its chunks in a folder of it, or its merged file"""
    import h5py
    import numpy as np
    folder = FIELDS_ROOT / sim / f"snapdir_{n:03d}"
    names = [folder / f"combined_{n:03d}.hdf5"] if place == "merged" else [folder / place / f"snap_{n:03d}.{k}.hdf5" for k in range(files)]
    for p in names:
        p.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(p, "w") as h:
            total = np.array([10 * len(names) if t in columns else 0 for t in range(6)], np.uint32)
            h.create_group("Header").attrs.update({"NumFilesPerSnapshot": 1 if place == "merged" else of or files, "NumPart_Total": total,
                                                   "Time": 1.0, "BoxSize": 1000.0, "HubbleParam": 0.7})
            for t, cols in columns.items():
                for c in cols:
                    h[f"PartType{t}/{c}"] = np.zeros((10, 3) if c in ("Coordinates", "MagneticField") else 10, np.float32)
    return names


def fields_jobs(make=True):
    """[(where the columns are, job, the snapshots whose columns it fetches)]; make: the files first"""
    gas, dark = "TNG300-3", "TNG300-3-Dark"
    only = {"data_root": str(FIELDS_ROOT), "tng_fields": True, "download_snapshots": False, "merge_snapshots": False}
    both = {"data_root": str(FIELDS_ROOT), "tng_fields": True}
    full, mini = query(gas, 99), query(gas, 5)
    whole = {0: [*full[0], "ParticleIDs"], 1: ["Coordinates", "ParticleIDs", *full[1]]}
    if make:
        import shutil
        shutil.rmtree(FIELDS_ROOT, ignore_errors=True)
        for sim in (gas, dark):
            (FIELDS_ROOT / sim).mkdir(parents=True)
        snapshot(gas, 99, "merged", {1: ["Coordinates"]})                        # merged long ago, the gas gone with its chunks
        snapshot(gas, 91, "columns", full), snapshot(gas, 5, "columns", mini)    # their columns, without particles
        snapshot(gas, 84, ".", whole)                                            # whole chunks, not merged
        snapshot(gas, 78, ".", whole), snapshot(gas, 78, "columns", full)
        snapshot(gas, 72, "columns", full, files=1, of=4)                        # a stopped download of the columns
        cut = snapshot(gas, 67, "columns", full)[-1]
        cut.write_bytes(cut.read_bytes()[:-500])
        snapshot(gas, 59, "merged", {1: ["Coordinates", *full[1]]}), snapshot(gas, 59, "gas", {0: full[0]})
        snapshot(gas, 50, "columns", {**full, 0: [c for c in full[0] if c != "ElectronAbundance"]})
        snapshot(dark, 99, "merged", {1: ["Coordinates", "Potential", "SubfindVelDisp"]})
        snapshot(dark, 50, "merged", {1: ["Coordinates"]})
        snapshot(dark, 33, ".", {1: ["Coordinates", "Potential", "SubfindVelDisp"]})
    ends = {"delete_chunks": True}
    return [
        ("nothing there", {**only, "sim": gas, "snapshots": [4, 25]}, [4, 25]),
        ("merged, without the columns", {**only, "sim": gas, "snapshots": [99]}, [99]),
        ("their columns are there", {**only, "sim": gas, "snapshots": [5, 91]}, []),
        ("a mini one, of which there is nothing", {**only, "sim": gas, "snapshots": [1, 5]}, [1]),
        ("in whole chunks", {**only, "sim": gas, "snapshots": [84]}, []),
        ("in whole chunks that are merged", {**both, "sim": gas, "snapshots": [84]}, []),
        ("in whole chunks that go", {**both, **ends, "sim": gas, "snapshots": [84]}, [84]),
        ("in chunks that go, and by themselves", {**both, **ends, "sim": gas, "snapshots": [78]}, []),
        ("in the chunks this job downloads", {**both, "sim": gas, "snapshots": [17, 1]}, []),
        ("in downloaded chunks that go", {**both, **ends, "sim": gas, "snapshots": [1, 17]}, [1, 17]),
        ("some of the columns' chunks, one cut short", {**only, "sim": gas, "snapshots": [67, 72]}, [67, 72]),
        ("the merged file and 'gas/'", {**only, "sim": gas, "snapshots": [59]}, []),
        ("one column is missing", {**only, "sim": gas, "snapshots": [50]}, [50]),
        ("no tick", {**both, "tng_fields": False, "sim": gas, "snapshots": [99, 4]}, []),
        ("-Dark: in the merged file", {**only, "sim": dark, "snapshots": [99]}, []),
        ("-Dark: not in the merged file, mini", {**only, "sim": dark, "snapshots": [1, 50]}, [50]),
        ("-Dark: mini only", {**only, "sim": dark, "snapshots": [1, 5]}, []),
        ("-Dark: in chunks that go", {**both, **ends, "sim": dark, "snapshots": [33]}, []),
        ("-Dark: in downloaded chunks that go", {**both, **ends, "sim": dark, "snapshots": [40]}, []),
    ]


def t_tng_fields():
    jobs = fields_jobs()
    got = lamina_job([d for _, d, _ in jobs], plain_env(TMP, TNG_API_KEY="k"))
    for (what, d, want), r in zip(jobs, got):
        steps = [st for st in r["steps"] if st["label"].startswith("download TNG's own fields")]
        numbers = [str(n) for n in want]
        assert [st["argv"][1:] for st in steps] == ([["--tng-fields", "-s", d["sim"], *numbers]] if want else []), (what, r["steps"])
        assert not steps or (steps[0]["argv"][0].endswith("scripts/download_snapshots.sh")
                             and steps[0]["label"] == "download TNG's own fields " + " ".join(numbers)), (what, steps)
        # a merge that deletes the gas waits for the chunks and for the columns; no other step waits for these
        after = {st["label"].rstrip(" 0123456789"): st["after"].rstrip(" 0123456789") for st in r["steps"]}
        chunks, fields, merge = "download snapshots", "download TNG's own fields", "merge snapshots"
        ends = "delete_chunks" in d and fields in after
        assert after.get(fields, "") == (chunks if ends and chunks in after else ""), (what, after)
        assert after.get(merge, "") == (fields if ends else chunks if chunks in after else ""), (what, after)
        assert r["dict"]["tng_fields"] is d["tng_fields"], what
        assert bool([st for st in r["steps"] if st not in steps]) == ("merge_snapshots" not in d), (what, "the particles", r["steps"])
        if not r["steps"]:
            assert r["problems"][0][0] == "error" and len(r["problems"]) == 1, (what, r["problems"])
    assert lamina_job([{}], plain_env(TMP))[0]["dict"]["tng_fields"] is False
    n = 625 ** 3
    size = {tuple(d["snapshots"]) + (d["sim"],): r["download_bytes"] for (_, d, _), r in zip(jobs, got) if "merge_snapshots" in d}
    assert size[4, 25, "TNG300-3"] == [2 * n * 68, 0] and size[1, 5, "TNG300-3"] == [n * 48, 0], size
    assert size[1, 50, "TNG300-3-Dark"] == [n * 8, 0] and size[67, 72, "TNG300-3"] == [n * 68 * 3 // 4, 0], size
    # whichever of a stopped download's chunks is cut short, the others say how many there are
    for short in range(3):
        cut = snapshot("TNG300-3", 67, "columns", query("TNG300-3", 67), files=3, of=4)[short]
        cut.write_bytes(cut.read_bytes()[:-500])
        r = lamina_job([{"data_root": str(FIELDS_ROOT), "tng_fields": True, "download_snapshots": False, "merge_snapshots": False, "sim": "TNG300-3",
                         "snapshots": [67]}], plain_env(TMP, TNG_API_KEY="k"))[0]
        assert r["steps"] and r["download_bytes"] == [n * 68 // 4, 0], (short, r["download_bytes"])


def t_script_lists():
    every = {"data_root": str(TMP / "no snapshots"), "tng_fields": True, "download_snapshots": False, "merge_snapshots": False, "snapshots": list(range(100))}
    Path(every["data_root"]).mkdir(exist_ok=True)
    dark, gas = lamina_job([{**every, "sim": "TNG100-3-Dark"}, {**every, "sim": "TNG100-3"}], plain_env(TMP, TNG_API_KEY="k"))
    full = script_says('echo "$FULL_SNAPSHOTS"').split()
    assert dark["steps"][0]["argv"][4:] == full and len(full) == 20, (dark["steps"], full)
    assert f"({' '.join(full)})" in " ".join((REPO / "docs" / "tng.md").read_text("utf-8").split()), "docs/tng.md names them too"
    assert gas["steps"][0]["argv"][4:] == [str(n) for n in range(100)]
    assert query("TNG100-3-Dark", 5) == {} and query("TNG100-3-Dark", 99) == {1: ["Potential", "SubfindVelDisp"]}
    # every column that lamina looks for is in the query: without one of them the snapshot is fetched again (the density serves
    # the magnetic field, which a mini snapshot does not have)
    jobs = {"data_root": str(FIELDS_ROOT), "sim": "TNG50-4", "tng_fields": True, "download_snapshots": False, "merge_snapshots": False}
    for n in (99, 5):
        all_of = query("TNG50-4", n)
        for t, c in [(None, None)] + [(t, c) for t, cols in all_of.items() for c in cols]:
            snapshot("TNG50-4", n, "columns", {k: [x for x in v if (k, x) != (t, c)] for k, v in all_of.items()})
            steps = lamina_job([{**jobs, "snapshots": [n]}], plain_env(TMP, TNG_API_KEY="k"))[0]["steps"]
            assert bool(steps) == (c is not None and (n, c) != (5, "Density")), (n, c, steps)


def t_words():
    _job_reports.say_jobs(words, "data", lamina_job(random_jobs(4242, 300), plain_env(TMP)))
    key = plain_env(TMP, TNG_API_KEY="k")
    words.messages("data: checks, with an API key", (f"{level}: {text}" for r in lamina_job(random_jobs(4242, 300), key) for level, text in r["problems"]),
                   beside="data: checks")
    for what, r in zip([w for w, *_ in fields_jobs()], lamina_job([d for _, d, _ in fields_jobs(make=False)], key)):
        words.say(f"data, TNG's own fields: {what}", [r["summary"], *(f"{level}: {text}" for level, text in r["problems"]), *(st["label"] for st in r["steps"])])


def t_api_key():
    specs = random_jobs(99, 60)
    key = HOME / ".tng_api_key"
    key.write_text("secret\n")
    try:
        compare(specs)
        key.chmod(0)
        if os.access(key, os.R_OK):        # (root reads every file: the unreadable case cannot be made here)
            return
        compare(specs)
    finally:
        key.chmod(0o600)
        key.unlink()
    os.environ["TNG_API_KEY"] = "  "
    try:
        compare(specs)
        os.environ["TNG_API_KEY"] = "k"
        compare(specs)
    finally:
        os.environ.pop("TNG_API_KEY", None)


if __name__ == "__main__":
    make_root()
    words = AppGolden("py_lamina_data_job_test", TMP)
    check("300 random Data jobs: whether they may start, download and merge steps, byte estimates, disk state", t_random)
    check("the API key: none, a key file, an empty or set TNG_API_KEY", t_api_key)
    check("only what is missing is downloaded, and only then a key is needed", t_missing_only)
    check("TNG's own fields: fetched where a snapshot lacks columns that it can have and that the job's chunks do not leave", t_tng_fields)
    check("the full snapshots and the columns of download_snapshots.sh are those of tng_columns.cc", t_script_lists)
    words.check("what the app says of the random jobs, with and without an API key, and of TNG's own fields", t_words)
    raise SystemExit(summary())
