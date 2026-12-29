"""lamina job custom (src/analysis/jobs/jobs_custom.cc): what a job on one snapshot file runs, worked out from its saved settings,
against stored answers (tests/golden/answers/py_lamina_custom_job_test.json.xz, _answers.py).
  * probes: the snapshot-file probes on HDF5 snapshots of every shape (3D, 2D, without initial positions, a header
    whose BoxSize is not one number, a PartType that is a dataset, not HDF5 at all) and text snapshots (4 and 6
    columns, '\\r\\n' lines): the dimension, BoxSize, Redshift, which datasets the particle groups hold;
  * random: a few hundred Custom jobs drawn at random over those files (units, box, window, Lagrangian file, scalar dataset,
    estimator, dimension, precision, quality, sample points, per-stream outputs, extra options that repeat the tab's,
    name the device, the route or the merge, or do not parse, the demo snapshot, Advanced overrides): the settings as
    kept, the memory key, whether it may start, the program call and its environment, the steps, the exported script,
    the settings sidecar Explore reads back;
  * words: what the app says of these jobs, as in tests/golden/app/py_lamina_custom_job_test.json (_app_golden.py).
Usage:  python3 tests/py_lamina_custom_job_test.py      (exit 0 = pass; needs ./lamina and h5py)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import _job_reports
from _answers import COMMANDS, Answers
from _app_golden import AppGolden, plain_env, plain_repo
from _harness import REPO, Skip, check, hide_dtfe_runs, plain_machine_env, setup, summary

TMP = Path(setup("lamina_cjob_", paths=("python", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
NOW = "2026-01-02 03:04"

ENV = plain_env(TMP, LAMINA_REPO=plain_repo(TMP, tbb=True))
answers = Answers("py_lamina_custom_job_test", TMP, packed=True)

D = TMP / "snaps"
OUT = TMP / "out dir"


def make_files():
    import h5py
    import numpy as np
    D.mkdir()
    OUT.mkdir()

    def snap(name, dim=3, ic=True, box=100.0, z=0.5, header=True, extra=None, part_dataset=False):
        with h5py.File(D / name, "w") as f:
            if header:
                h = f.create_group("Header")
                if box is not None:
                    h.attrs["BoxSize"] = box
                if z is not None:
                    h.attrs["Redshift"] = z
            if part_dataset:
                f.create_dataset("PartType0", data=np.zeros(4))
            g = f.create_group("PartType1")
            g.create_dataset("Coordinates", data=np.zeros((10, dim)))
            g.create_dataset("ParticleIDs", data=np.arange(10))
            if ic:
                g.create_dataset("InitialCoordinates", data=np.zeros((10, dim)))
            for k in extra or ():
                g.create_dataset(k, data=np.zeros(10))
    snap("snap3d.hdf5", extra=("Masses",))
    snap("snap_noic.hdf5", ic=False, box=np.array([1.0, 2.0]))
    snap("snap2d.hdf5", dim=2, z=None)
    snap("snap_noheader.hdf5", header=False)
    snap("snap_zero_box.hdf5", box=0.0)
    snap("weird.hdf5", part_dataset=True)
    snap("ics.hdf5")
    (D / "garbage.hdf5").write_bytes(b"not hdf5 at all")
    (D / "text6.txt").write_text("# header\n1 2 3 4 5 6\n", newline="")
    (D / "text4.txt").write_text("# header\r\n1, 2, 3, 4\r\n", newline="")
    (D / "text5.txt").write_text("a\n1 2 3 4 5\n", newline="")
    (D / "plane.f64").write_bytes(b"\0" * 240)
    (OUT / "taken.a_den").write_bytes(b"")
    (OUT / "snap3d.a_den").write_bytes(b"")


FILES = ["snap3d.hdf5", "snap_noic.hdf5", "snap2d.hdf5", "snap_noheader.hdf5", "snap_zero_box.hdf5", "weird.hdf5",
         "garbage.hdf5", "text6.txt", "text4.txt", "text5.txt", "missing.hdf5"]


def lamina_job(specs, env=ENV):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    pr = subprocess.run([str(LAMINA), "job", "custom", "--python", "/opt/python/bin/python3", "--now", NOW],
                        input=json.dumps(specs), capture_output=True, text=True, timeout=180, env=env)
    assert pr.returncode == 0, pr.stderr
    return json.loads(pr.stdout)


def compare(key, specs):
    got = lamina_job(specs)
    _job_reports.hold(answers, key, specs, got)
    return got


def t_probes():
    cases = [(f, t, dim, sd) for f in FILES for t in (105, 111) for dim in (2, 3) for sd in ("", "Masses")]
    got = compare("probes", [{"input_file": str(D / f), "input_type": t, "dim": dim, "box": [], "estimator": "ps", "scalar_dataset": sd,
                              "output_dir": str(OUT)} for f, t, dim, sd in cases])
    said = {c: (" ".join(w for _, w in r["problems"]), r["sidecar"]) for c, r in zip(cases, got)}

    def probed(f, t=105):
        """[dimension, BoxSize, Redshift, whether it has initial positions, masses] as the reports show them."""
        two, three = (said[f, t, dim, ""] for dim in (2, 3))
        dims = [dim for dim, (w, _) in ((3, two), (2, three)) if f"This snapshot is {dim}D" in w]
        box = three[1]["box_mpc"]
        return [dims[0] if dims else None, box[1] if box else None, three[1]["redshift"], "no initial positions" not in three[0],
                "has no 'Masses'" not in said[f, t, 3, "Masses"][0]]

    assert probed("snap3d.hdf5") == [3, 100, 0.5, True, True], probed("snap3d.hdf5")
    assert probed("snap3d.hdf5", 111)[0] is None, probed("snap3d.hdf5", 111)
    assert probed("snap_noic.hdf5") == [3, None, 0.5, False, False], probed("snap_noic.hdf5")
    assert probed("snap2d.hdf5") == [2, 100, None, True, False], probed("snap2d.hdf5")
    assert probed("weird.hdf5") == [None, 100, 0.5, True, False], probed("weird.hdf5")
    assert [probed(f, 111)[0] for f in ("text6.txt", "text4.txt", "text5.txt")] == [3, 2, None], said


def t_random():
    compare("random", _job_reports.stored_jobs(answers, "random"))


def t_words():
    jobs = [j for key in ("random", "demo") for j in _job_reports.stored_jobs(answers, key)]
    _job_reports.say_jobs(words, "a file of your own", lamina_job(jobs, plain_env(TMP)))


def t_demo():
    compare("demo", _job_reports.stored_jobs(answers, "demo"))


def t_demo_snapshot():
    """lamina demo-snapshot (the app's demo step) writes generate_ps_test_data.py's particles: every dataset and header
    attribute equal, bit for bit, in 2D and 3D, crossed or not, at other seeds and amplitudes."""
    try:
        import h5py
        import numpy as np
    except ImportError as e:
        raise Skip(f"no h5py: {e}")
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    d = TMP / "demo_snap"
    d.mkdir(exist_ok=True)
    cases = [["--n", "32", "--amplitude-factor", "1.5", "--crossed-waves"],
             ["--n", "24", "--amplitude-factor", "1.5", "--crossed-waves", "--dim", "2"],
             ["--n", "20", "--seed", "7", "--amplitude-factor", "2.5", "--jitter-frac", "0.2", "--box", "37.5"],
             ["--n", "9", "--seed", "123456789", "--crossed-waves", "--mass", "2.5"]]
    for i, args in enumerate(cases):
        py, cc = d / f"py{i}.hdf5", d / f"cc{i}.hdf5"
        r = subprocess.run([sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out", str(py)] + args,
                           capture_output=True, text=True, check=True)
        c = subprocess.run([str(LAMINA), "demo-snapshot", "--out", str(cc)] + args, capture_output=True, text=True)
        assert c.returncode == 0 and not (d / f"cc{i}.hdf5.partial").exists(), (args, c.stderr)
        # the same box, amplitude and mass lines (the count line says n^2 in 2D, where the script says n^3)
        assert c.stdout.splitlines()[2:5] == r.stdout.splitlines()[2:5], (c.stdout, r.stdout)
        with h5py.File(py, "r") as fa, h5py.File(cc, "r") as fb:
            for g in ("Header", "PartType1"):
                assert sorted(fa[g].attrs) == sorted(fb[g].attrs), (g, list(fa[g].attrs), list(fb[g].attrs))
                for k, v in fa[g].attrs.items():
                    w = fb[g].attrs[k]
                    assert np.asarray(v).dtype == np.asarray(w).dtype and np.array_equal(v, w), (args, g, k, v, w)
            assert sorted(fa["PartType1"]) == sorted(fb["PartType1"]), (list(fa["PartType1"]), list(fb["PartType1"]))
            for k, v in fa["PartType1"].items():
                w = fb["PartType1"][k]
                assert v.dtype == w.dtype and v.shape == w.shape, (args, k, v.dtype, v.shape, w.dtype, w.shape)
                assert v[...].tobytes() == w[...].tobytes(), (args, k)


def t_after():
    """'lamina run after' on a run of the program alone, as the scripts and a copied command make it: the settings file that the
    analysis tools read the box from, the void catalogue, the ticked derivatives that the run did not make itself; a run that was
    stopped goes on, but not with Start over."""
    if not (REPO / "PS-DTFE").is_file() or not LAMINA.is_file():
        raise Skip("lamina or PS-DTFE is not built")
    d = TMP / "after"
    d.mkdir(exist_ok=True)
    snap = d / "waves.hdf5"
    subprocess.run([str(LAMINA), "demo-snapshot", "--n", "24", "--box", "50", "--out", str(snap)], check=True, capture_output=True)
    spec = {"input_file": str(snap), "output_dir": str(d), "grid": 32, "fields": ["density_a", "velocity_a", "shear_a"], "mpc_unit": 0.5,
            "elements": "quadratic", "after_steps": True}
    grids, after = [s for s in lamina_job([spec])[0]["steps"] if s["argv"][0] != "mkdir"]
    env = plain_env(TMP)
    p = subprocess.run(grids["argv"], capture_output=True, text=True, env={**env, **grids["env"]})
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-500:]
    (d / "waves.runlog").write_text(p.stdout)
    p = subprocess.run(after["argv"], capture_output=True, text=True, env={**env, **after["env"]})
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-500:]
    kept = json.loads((d / "waves.gui.json").read_text())
    assert kept["box_mpc"][:2] == [0, 100] and kept["input_file"] == str(snap) and kept["mpc_unit"] == 0.5, kept
    assert "stream_twins" not in kept, kept                         # (the run made no average of the streams' own gradients)
    made = sorted(f.name for f in d.iterdir())
    assert {"waves.a_velShearMean", "waves.voids_gatenone.h5"} <= set(made) and "waves.a_velDivMean" not in made, made
    # once more into the same output, fewer fields: what this run did not write moves aside before the catalogue is made of what is
    # there; the snapshot, a file of one's own and the settings stay, and the steps once more move nothing
    (d / "waves.notes.txt").write_text("mine")
    grids, after = [s for s in lamina_job([{**spec, "estimator": "dtfe", "elements": "linear", "fields": ["density_a"]}])[0]["steps"] if s["argv"][0] != "mkdir"]
    p = subprocess.run(grids["argv"], capture_output=True, text=True, env={**env, **grids["env"]})
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-500:]
    (d / "waves.runlog").write_text(p.stdout)
    for again in range(2):
        p = subprocess.run(after["argv"], capture_output=True, text=True, env={**env, **after["env"]})
        assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-500:]
        left = sorted(f.name for f in d.iterdir() if f.is_file())
        assert left == ["waves.a_den", "waves.gui.json", "waves.hdf5", "waves.notes.txt", "waves.runlog", "waves.voids_gatenone.h5"], (again, left)
        aside = [f.name for f in d.glob("waves.superseded/*/*")]
        assert len(aside) == len(set(aside)) and {"waves.a_vel", "waves.a_velShearMean", "waves.voids_gatenone.h5"} <= set(aside), (again, aside)
    (d / "waves.runlog.checkpoint").mkdir()
    (d / "waves.runlog.checkpoint" / "checkpoint").write_bytes(b"")
    for more, want in (({}, True), ({"start_over": True}, False)):
        argv = lamina_job([{**spec, **more}])[0]["steps"][-2]["argv"]
        assert (argv[-1] == "--resume") == want and argv.count("--resume") == want, argv


def t_image_script():
    """From Lamina's AppImage: its folder is gone once the app closes, so the script names neither it nor its Python (not so when only
    the terminal is an AppImage, or for a Python of the user's own)."""
    repo = LAMINA.resolve().parent
    own, bundled = "/opt/venv/bin/python3", f"{REPO}/python-runtime/bin/python3"
    custom = {"input_file": str(D / "snap3d.hdf5"), "output_dir": str(OUT)}
    merged = TMP / "image root" / "TNG300" / "TNG300-1" / "snapdir_099" / "combined_099.hdf5"      # (no snapshot: no figures)
    merged.parent.mkdir(parents=True, exist_ok=True)
    merged.touch()
    pipeline = {"sims": ["TNG300-1"], "data_root": str(TMP / "image root"), "snapshots": [99]}

    def script(job, spec, at, python):
        env = {**plain_machine_env(), "LAMINA_REPO": str(REPO), "APPIMAGE": "/x/Any.AppImage", "APPDIR": str(at)}
        p = subprocess.run([str(LAMINA), "job", job, "--python", python], input=json.dumps([spec]), capture_output=True, text=True, env=env)
        assert p.returncode == 0, p.stderr
        return json.loads(p.stdout)[0]["script"]

    image = script("custom", custom, repo, bundled)
    assert "REPO=${LAMINA_REPO:?" in image and str(REPO) not in image, image
    assert f"REPO={REPO}" in script("custom", custom, D, bundled)
    image = script("pipeline", pipeline, repo, bundled)
    assert str(REPO) not in image and "PYTHON=python3 " in image and " python3 python/plot/" in image, image
    image = script("pipeline", pipeline, repo, own)
    assert f"PYTHON={own} " in image and f" {own} python/plot/" in image, image
    p = subprocess.run(["bash", "-c", image], capture_output=True, text=True, env={"PATH": os.environ["PATH"]})
    assert p.returncode != 0 and "set LAMINA_REPO" in p.stderr, p.stderr
    return "asks for LAMINA_REPO"


if __name__ == "__main__":
    try:
        make_files()
    except ImportError as e:
        print(f"  SKIP  no h5py: {e}")
    words = AppGolden("py_lamina_custom_job_test", TMP)
    answers.check("snapshot probes (dimension, BoxSize, Redshift, datasets) through the jobs that use them", t_probes, windows=COMMANDS)
    answers.check("the demo snapshot's steps (2D and 3D, the first-run demo)", t_demo, windows=COMMANDS)
    check("lamina demo-snapshot writes the test script's particles bit for bit (2D, 3D, seeds, amplitudes)",
          t_demo_snapshot)
    if sys.platform.startswith("linux"):
        check("a script exported from the AppImage names no folder of the image", t_image_script)
    check("the steps after a run (lamina run after), from its log alone; a stopped run", t_after)
    answers.check("400 random Custom jobs: settings, whether it may start, program call, env, steps, script, sidecar", t_random, windows=COMMANDS)
    words.check("what the app says of the random jobs and the demo's", t_words)
    raise SystemExit(summary())
