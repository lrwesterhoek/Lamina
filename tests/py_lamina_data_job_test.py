"""lamina job data (src/analysis/jobs_data.cc) against the launcher's Python (tests/reference/gui/runspec_data.py), which the Qt
app replaces: the same Data job (downloads and merges) worked out from the same saved settings over the same disk.
  * random: a few hundred random Data jobs over a temp data root whose snapshots, group catalogues, merger trees and
    initial conditions are raw chunks, merged, half merged (a stopped merge's '.partial') or missing, with and
    without an API key: the checks (names, nothing to do, already merged, no chunks, the disk), the download and
    merge steps and their order, the byte estimates, what is on disk, the snapshot list, the queue line.
Usage:  python3 tests/py_lamina_data_job_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import random
import subprocess
from pathlib import Path

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_djob_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
HOME = TMP / "home"
HOME.mkdir()
os.environ["HOME"] = str(HOME)            # the API key file (~/.tng_api_key) both sides look for
os.environ["USERPROFILE"] = str(HOME)     # (Windows: Path.home() reads this, not HOME)
os.environ.pop("TNG_API_KEY", None)
os.environ.pop("LAMINA_DATA_ROOT", None)

import runspec as rs  # noqa: E402
import runspec_data as rd  # noqa: E402

ROOT = TMP / "data root"


def same(a, b, path="", tol=1e-9):
    if isinstance(a, bool) or isinstance(b, bool):
        assert a is b or a == b, (path, a, b)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        assert math.isclose(a, b, rel_tol=tol, abs_tol=tol), (path, a, b)
    elif isinstance(a, dict) and isinstance(b, dict):
        assert list(a) == list(b), (path, "keys", list(a), list(b))
        for k in a:
            same(a[k], b[k], f"{path}.{k}", tol)
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), (path, "length", a, b)
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]", tol)
    else:
        assert a == b, (path, a, b)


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
                        capture_output=True, text=True, timeout=120, env={**env, "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def step_json(st):
    return {"label": st.label, "argv": st.argv, "env": st.env, "tee": st.tee, "after": st.after, "line": st.line()}


def py_report(d):
    s = rd.DataSpec.from_dict(dict(d))
    todo = s._todo()
    return {"dict": s.to_dict(), "problems": [list(p) for p in s.problems()], "steps": [step_json(st) for st in s.steps()],
            "stale_partials": [str(p) for p in s.stale_partials()], "download_bytes": list(s.download_bytes()),
            "summary": rs.job_summary("data", s), "data_snapshots": rd.data_snapshots(s.sim_path()),
            "states": {str(n): st for n, st in todo["states"].items()}, "sim_state": rd.sim_state(s.sim_path())}


def compare(specs):
    got = lamina_job(specs, dict(os.environ))
    assert len(got) == len(specs)
    for d, g in zip(specs, got):
        want = py_report(d)
        try:
            assert list(g) == list(want), ("report keys", list(g), list(want))
            for k in want:
                same(g[k], want[k], k)
        except AssertionError as e:
            raise AssertionError(f"spec {json.dumps(d)}: {e}") from None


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


def t_random():
    rng = random.Random(4242)
    compare([random_spec(rng) for _ in range(300)])


def t_api_key():
    rng = random.Random(99)
    specs = [random_spec(rng) for _ in range(60)]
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
    check("300 random Data jobs: checks, download and merge steps, byte estimates, disk state, queue line", t_random)
    check("the API key: none, a key file, an empty or set TNG_API_KEY", t_api_key)
    raise SystemExit(summary())
