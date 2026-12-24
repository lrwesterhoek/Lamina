"""lamina job data (src/analysis/jobs_data.cc) against the launcher's Python (tests/reference/gui/runspec_data.py), which the Qt
app replaces: the same Data job (downloads and merges) worked out from the same saved settings over the same disk.
  * random: a few hundred random Data jobs over a temp data root whose snapshots, group catalogues, merger trees and
    initial conditions are raw chunks, merged, half merged (a stopped merge's '.partial') or missing, with and
    without an API key: whether it may start, the download and merge steps and their order, the byte estimates, what
    is on disk, the snapshot list;
  * words: what the app says of these jobs, as in tests/golden/app/py_lamina_data_job_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_data_job_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import random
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


def t_words():
    _job_reports.say_jobs(words, "data", lamina_job(random_jobs(4242, 300), plain_env(TMP)))
    key = plain_env(TMP, TNG_API_KEY="k")
    words.messages("data: checks, with an API key", (f"{level}: {text}" for r in lamina_job(random_jobs(4242, 300), key) for level, text in r["problems"]),
                   beside="data: checks")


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
    words.check("what the app says of the random jobs, with and without an API key", t_words)
    raise SystemExit(summary())
