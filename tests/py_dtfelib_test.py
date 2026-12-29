#!/usr/bin/env python3
"""Tests for dtfelib, the Python beside the programs (settings, caches, readers), and for the figure scripts.
Usage:  python3 tests/py_dtfelib_test.py            (exit 0 = pass)"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from _harness import Skip, check as _check, same_floats, setup, summary

# the figure root is inherited by the scripts run in fresh interpreters
TMP = Path(setup("dtfelib_figs_", paths=("python",), mpl_agg=False))
PY = Path(__file__).resolve().parents[1] / "python"
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")    # the box these synthetic tests stand for; a data-tier run sets its own
DATA_BACKED = False     # main() sets it before the tier that needs LAMINA_DATA_ROOT's data: only THERE is a missing file a skip


def check(name, fn):
    """A missing file or key is a SKIP in the data-backed tier, a FAILURE in the synthetic one. Each check starts with the
    suite's own simulation and its box read, whatever simulation and data root a script run by the one before took."""
    from dtfelib import cli, config
    cli.use_data_root(None)
    config.SIMULATION = None
    config.use_sim(os.environ["LAMINA_SIM"])
    assert config.SMOOTHING_SIGMA_MPC > 0
    _check(name, fn, missing=(FileNotFoundError, KeyError), data_backed=DATA_BACKED)


def _config_in_child(env_extra, expr):
    env = {k: v for k, v in os.environ.items() if k not in ("LAMINA_ANALYSIS_CACHE", "LAMINA_VOID_GATE")}
    env["XDG_CONFIG_HOME"] = str(TMP / "no_setting")        # never this machine's own ~/.config/dtfe/cache_dir: the default tested
    env.update(env_extra)
    return subprocess.run([sys.executable, "-c", f"from dtfelib import config; print({expr})"], cwd=str(PY), env=env,
                          capture_output=True, text=True, timeout=120)


def t_env_overrides():
    """LAMINA_ANALYSIS_CACHE / LAMINA_VOID_GATE are read by config at import: a fresh interpreter each."""
    r = _config_in_child({}, "config.CACHE_DIR")
    assert r.returncode == 0 and Path(r.stdout.strip()) == PY / "cache", (r.stdout, r.stderr[-300:])
    tmp = tempfile.mkdtemp(prefix="dtfe_cdir_")
    try:
        r = _config_in_child({"LAMINA_ANALYSIS_CACHE": tmp}, "config.CACHE_DIR")
        assert r.returncode == 0 and Path(r.stdout.strip()) == Path(tmp), (r.stdout, r.stderr[-300:])
        r = _config_in_child({"LAMINA_ANALYSIS_CACHE": "~/dtfe_x"}, "config.CACHE_DIR")
        assert r.returncode == 0 and Path(r.stdout.strip()) == Path.home() / "dtfe_x", r.stdout
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    r = _config_in_child({}, "config.VOID_GATE")
    assert r.returncode == 0 and r.stdout.strip() == "none", r.stdout
    r = _config_in_child({"LAMINA_VOID_GATE": " Ellipsoid "}, "config.VOID_GATE")
    assert r.returncode == 0 and r.stdout.strip() == "ellipsoid", (r.stdout, r.stderr[-300:])
    r = _config_in_child({"LAMINA_VOID_GATE": "bogus"}, "config.VOID_GATE")
    assert r.returncode != 0 and "LAMINA_VOID_GATE" in r.stderr, (r.returncode, r.stderr[-300:])


def t_crossbox_constant():
    """config.CROSSBOX_SMOOTHING_MPC = 2.1625 is the ONE cross-box smoothing: plot_void_crossbox's
    default and analyze.py's cache inventory (dtfelib/cache.py, re-exported by analyze) import it (an assignment that
    names it, not an equal literal)."""
    import re
    from dtfelib import config
    assert config.CROSSBOX_SMOOTHING_MPC == 2.1625, config.CROSSBOX_SMOOTHING_MPC
    sys.path.insert(0, str(PY / "plot"))
    try:
        import plot_void_crossbox
        import analyze
    finally:
        sys.path.remove(str(PY / "plot"))
    assert plot_void_crossbox.DEFAULT_SIGMA_MPC == config.CROSSBOX_SMOOTHING_MPC, plot_void_crossbox.DEFAULT_SIGMA_MPC
    assert analyze.CACHE_SMOOTHING_MPC == (config.CROSSBOX_SMOOTHING_MPC,), analyze.CACHE_SMOOTHING_MPC
    for f, name in (("plot/plot_void_crossbox.py", "DEFAULT_SIGMA_MPC"), ("dtfelib/cache.py", "CACHE_SMOOTHING_MPC")):
        src = (PY / f).read_text()
        assert re.search(rf"^{name} = .*config\.CROSSBOX_SMOOTHING_MPC", src, re.M), f"{f}: {name} not from config"


def _synthetic_cache(root):
    """A cache of two namespaces and a loose file, each with distinct bytes; returns {relative path: bytes}."""
    files = {"r512_s10_f11_trace_g0.1_v2/099_voids.npz": os.urandom(70_000),
             "r512_s10_f11_trace_g0.1_v2/050_voids.npz": os.urandom(5_000),
             "r512_s21.4291_f23_trace_g0.1_v2/TNG50-3-Dark_099_voids.npz": os.urandom(12_000),
             ".DS_Store": b"x"}
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return files


def t_cache_move():
    """'analyze.py cache --move DIR' on a synthetic cache: a dry run by default (nothing moved, no setting); refused
    while a cache user runs, into a folder holding a namespace of the same name, or when a copy does not verify
    (the old cache untouched, no partial copy left)"""
    import io
    import types
    from contextlib import redirect_stdout
    from dtfelib import config
    import analyze
    root = Path(tempfile.mkdtemp(prefix="dtfe_move_"))
    src, dest, xdg = root / "repo" / "cache", root / "local caches" / "DTFE", root / "xdg"
    setting = xdg / "dtfe" / "cache_dir"
    saved = (config.CACHE_DIR, config.CACHE_DIR_SOURCE)
    try:
        files = _synthetic_cache(src)

        def run(**kw):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = analyze.move_cache(dest, src=src, setting_file=setting, **kw)
            return code, buf.getvalue()

        def untouched():
            return all((src / k).read_bytes() == v for k, v in files.items()) and not setting.exists()
        code, said = run(users=[])
        assert code == 0 and "DRY RUN" in said and untouched() and not dest.exists(), said
        code, said = run(yes=True, users=[(4242, "python3 plot/plot_void_fate.py")])
        assert code == 1 and "in use" in said and "4242" in said and untouched() and not dest.exists(), said
        (dest / "r512_s10_f11_trace_g0.1_v2").mkdir(parents=True)
        code, said = run(yes=True, users=[])
        assert code == 1 and "already holds r512_s10_f11_trace_g0.1_v2" in said and untouched(), said
        (dest / "r512_s10_f11_trace_g0.1_v2").rmdir()
        stub = src / "r512_s10_f11_trace_g0.1_v2" / ".099_voids_b.npz.icloud"   # an evicted iCloud file's placeholder
        stub.write_bytes(b"bplist")
        code, said = run(yes=True, users=[])
        assert code == 1 and "evicted to iCloud" in said and not list(dest.iterdir()), said
        stub.unlink()
        # current macOS evicts in place: the real name, SF_DATALESS in st_flags (no stub at all),
        # and the download it forces lands on the source's disk: its bytes count in the room needed there
        dataless = src / "r512_s10_f11_trace_g0.1_v2" / "099_voids.npz"
        assert dataless.is_file()
        from dtfelib import cache as dcache                           # move_cache's test hooks live beside it
        flags, disk_usage = dcache._st_flags, shutil.disk_usage
        total = sum(dcache._dir_size(p)[0] if p.is_dir() else p.stat().st_size for p in src.iterdir())
        dcache._st_flags = lambda q: 0x40000000 if q == dataless else 0
        shutil.disk_usage = lambda p: types.SimpleNamespace(free=int(total * 1.05 + 100e6) + 1)
        try:
            code, said = run(yes=True, users=[])
        finally:
            dcache._st_flags, shutil.disk_usage = flags, disk_usage
        assert code == 1 and "evicted to iCloud (099_voids.npz" in said and not list(dest.iterdir()), said
        assert "downloaded onto the same disk first" in said, said
        assert untouched()
        same = dcache._same_tree
        dcache._same_tree = lambda a, b: False                        # a copy that does not verify
        try:
            code, said = run(yes=True, users=[])
        finally:
            dcache._same_tree = same
        assert code == 1 and "copy failed" in said and untouched() and list(dest.iterdir()) == [], said
        code, said = run(yes=True, users=[])
        assert code == 0 and "Moved" in said, said
        assert all((dest / k).read_bytes() == v for k, v in files.items()), "a moved file differs"
        assert not src.exists() and not list(dest.glob(".*.partial")), list(dest.iterdir())
        assert config.read_cache_setting(setting) == dest.resolve() and config.CACHE_DIR == dest.resolve()
        env = {k: v for k, v in os.environ.items() if k != "LAMINA_ANALYSIS_CACHE"}
        env["XDG_CONFIG_HOME"] = str(xdg)
        r = subprocess.run([sys.executable, "-c", "from dtfelib import config; print(config.CACHE_DIR); print(config.CACHE_DIR_SOURCE)"],
                           cwd=str(PY), env=env, capture_output=True, text=True, timeout=120)
        out = r.stdout.strip().splitlines()
        assert r.returncode == 0 and Path(out[0]) == dest.resolve() and str(setting) in out[1], (r.stdout, r.stderr[-300:])
        r = subprocess.run([sys.executable, "-c", "from dtfelib import config; print(config.CACHE_DIR)"], cwd=str(PY),
                           env=dict(env, LAMINA_ANALYSIS_CACHE=str(root / "env")), capture_output=True, text=True, timeout=120)
        assert Path(r.stdout.strip()) == root / "env", r.stdout                    # the variable still wins
        # the command line: a dry run by default; --yes only with --prune or --move
        r = subprocess.run([sys.executable, "analyze.py", "cache", "--move", str(root / "elsewhere")], cwd=str(PY),
                           env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and "DRY RUN" in r.stdout and not (root / "elsewhere").exists(), (r.stdout, r.stderr[-300:])
        r = subprocess.run([sys.executable, "analyze.py", "cache", "--yes"], cwd=str(PY), env=env,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode != 0 and "--move" in r.stderr, r.stderr[-300:]
        # who counts as a user of the cache
        table = {1: (0, "/sbin/launchd"), 50: (1, "-zsh"), 60: (50, "/opt/py/bin/python3 analyze.py cache --move X"),
                 70: (1, "/usr/bin/python3 /repo/python/plot/plot_void_fate.py --sim TNG100-3-Dark"),
                 71: (1, "vim analyze.py"), 72: (1, "/x/Python /repo/python/gui/app.py"),
                 73: (1, "python3 -m pytest tests/py_analyze_helpers.py"),
                 # the launcher as scripts/gui.sh starts it on macOS (the host bundle: Lamina, or DTFE Launcher from
                 # an older install_gui_app.sh), and a job run by its interpreter (missing either would let --move
                 # go ahead with the launcher open)
                 74: (1, "/Users/x/.venvs/dtfe-gui/Lamina.app/Contents/MacOS/Lamina "
                         "/Users/x/Mobile Documents/DTFE/python/gui/app.py"),
                 75: (74, "/Users/x/.venvs/dtfe-gui/DTFE Launcher.app/Contents/MacOS/DTFE Launcher "
                          "/repo/python/void_cache.py --sim TNG100-3-Dark"),
                 76: (1, "/usr/bin/python3 tests/py_lamina_tabs_test.py")}
        got = [pid for pid, _ in analyze.cache_users(table, {80: "PS-DTFE", 50: "DTFE", 81: "lamina-app", 82: "lamina"},
                                                     me=60)]
        assert got == [70, 72, 74, 75, 80, 81, 82], got
        import re
        from dtfelib import cache as cache_mod
        assert re.match(cache_mod._DTFE_BINARY, "lamina-app") and not re.match(cache_mod._DTFE_BINARY, "laminator")
    finally:
        config.CACHE_DIR, config.CACHE_DIR_SOURCE = saved
        shutil.rmtree(root, ignore_errors=True)


def t_velocity_single_stream():
    """NaN-mask semantics of FieldSet.velocity_single_stream on real raw PS grids (TNG50-4-Dark). These grids come
    from the SAMPLED deposit, so the raw '.streams' multiplicities are integers; the tolerance mask must reproduce
    the crisp != 1 mask exactly there. t_velocity_single_stream_float_mask covers the exact deposit's floats."""
    from dtfelib.cli import sim_dir
    from dtfelib.io import FieldSet
    snapdir = sim_dir("TNG50-4-Dark") / "snapdir_099"
    fs = FieldSet(snapdir, method="ps", averaged=False)
    st = fs.load("streams")
    v = fs.load("velocity")
    v1 = fs.velocity_single_stream()
    assert np.array_equal(st, np.round(st)), "fixture assumption: sampled raw streams are integers"
    multi = st != 1
    assert 0 < multi.mean() < 1, f"trivial mask ({multi.mean():.0%} multi-stream)"
    assert np.isnan(v1[multi]).all(), "multi-stream cells must be NaN"
    assert np.array_equal(v1[~multi], v[~multi]), "single-stream velocities must be untouched"
    try:
        FieldSet(snapdir, method="dtfe").velocity_single_stream()
    except ValueError:
        pass
    else:
        raise AssertionError("method='dtfe' must raise ValueError")


def t_velocity_single_stream_float_mask():
    """velocity_single_stream must survive a FLOAT '.streams' grid (--exact, the exact deposit). The exact deposit
    writes the analytic volume-weighted multiplicity, so single-stream cells land on 1.0 +/- float32 eps rather
    than exactly 1."""
    import shutil
    import tempfile

    from dtfelib.io import FieldSet
    try:
        import h5py
    except ImportError as e:              # FieldSet needs a combined_*.hdf5 for units
        raise FileNotFoundError(f"h5py unavailable: {e}")   # -> SKIP, not FAIL
    d = Path(tempfile.mkdtemp(prefix="dtfelib_streams_"))
    try:
        n = 8
        rng = np.random.default_rng(11)
        # single-stream cells offset by a whole number of float32 ULPs, so NOT ONE of them
        # is exactly 1.0 (drawing uniform noise instead would round part of the grid back
        # onto 1.0 and let a '!= 1' mask pass). Plus a genuine multi-stream slab at the
        # analytic pancake value 3 and caustic-straddling cells at a fractional
        # multiplicity -- the shapes --exact actually produces.
        one, ulp = np.float32(1.0), np.spacing(np.float32(1.0))
        st = (one + rng.choice(np.float32([-1.0, 1.0]), (n, n, n))
                  * rng.integers(1, 4, (n, n, n)).astype(np.float32) * ulp).astype(np.float32)
        st[2:4] = 3.0000091
        st[5] = 2.3174     # caustic-straddling cells: genuinely fractional, must be masked
        st.tofile(d / "ps_output.streams")
        assert not np.any(st == 1.0), "fixture must have NO exactly-1.0 cell, else it proves nothing"
        vel = rng.normal(size=(n, n, n, 3)).astype(np.float32)
        vel.tofile(d / "ps_output.vel")
        np.ones((n, n, n), dtype=np.float32).tofile(d / "ps_output.den")
        with h5py.File(d / "combined_000.hdf5", "w") as f:
            h = f.create_group("Header")
            h.attrs["BoxSize"] = 100000.0
            h.attrs["NumPart_ThisFile"] = np.array([0, n**3, 0, 0, 0, 0], dtype=np.int64)
            h.attrs["MassTable"] = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            h.attrs["Redshift"] = 0.0
            h.attrs["HubbleParam"] = 0.7
            h.attrs["HFreeUnits"] = 1

        fs = FieldSet(d, method="ps", averaged=False)
        v1 = fs.velocity_single_stream()
        single = np.abs(st.astype(np.float64) - 1.0) < 1e-3      # rows 0,1,4,6,7
        assert single.mean() > 0.5, f"fixture is degenerate ({single.mean():.0%} single-stream)"
        kept = ~np.isnan(v1).any(axis=-1)
        assert np.array_equal(kept, single), (
            f"mask must keep exactly the ~1.0 cells: kept {kept.sum()} of {single.sum()} "
            f"single-stream cells (a '!= 1' test keeps 0)")
        assert np.array_equal(v1[single], vel[single]), "kept velocities must be untouched"
        assert np.isnan(v1[~single]).all(), "multi-stream cells must be fully NaN"

        # '.hidden_streams': bit 1 = multi-stream volume '.streams' does not show, so a cell with it set is masked
        # although its '.streams' reads 1. Bit 2 (a never-sampled tet's mass, usually of the SAME stream) must NOT
        # mask on its own.
        unres = np.zeros((n, n, n), dtype=np.float32)
        unres[0, :4] = 1.0                 # bit 1 inside the single-stream rows
        unres[1, :4] = 2.0                 # bit 2 only: same-stream sub-sample mass, kept
        unres[1, 4:6] = 3.0                # both bits: masked
        unres[2, 0] = 1.0                  # already multi-stream: masked either way
        unres.tofile(d / "ps_output.hidden_streams")
        fs = FieldSet(d, method="ps", averaged=False)
        v1 = fs.velocity_single_stream()
        keep = single & ((unres.astype(np.int32) & 1) == 0)
        assert 0 < keep.sum() < single.sum(), "fixture must flag some single-stream cells"
        assert (single & (unres == 2.0)).any(), "fixture must hold bit-2-only single-stream cells"
        kept = ~np.isnan(v1).any(axis=-1)
        assert np.array_equal(kept, keep), (
            f"bit-1 cells must be masked and bit-2-only cells kept: kept {kept.sum()}, expected {keep.sum()}")
        assert np.array_equal(v1[keep], vel[keep]), "kept velocities must be untouched"
    finally:
        shutil.rmtree(d)


def t_sim_dir_layouts():
    """dtfelib.cli.sim_dir / find_sims resolve BOTH data layouts exactly like lamina run and scripts/config.sh."""
    import shutil
    import tempfile

    from dtfelib.cli import find_sims, sim_dir
    root = Path(tempfile.mkdtemp(prefix="dtfelib_layout_")) / "Illustris TNG"
    try:
        (root / "TNG100" / "TNG100-3-Dark" / "snapdir_004").mkdir(parents=True)
        (root / "TNG100" / "TNG100-3-Dark" / "snapdir_004" / "combined_004.hdf5").touch()
        (root / "FLAT-1-Dark" / "snapdir_099").mkdir(parents=True)
        (root / "FLAT-1-Dark" / "snapdir_099" / "combined_099.hdf5").touch()
        assert sim_dir("TNG100-3-Dark", root) == root / "TNG100" / "TNG100-3-Dark"
        assert sim_dir("TNG100-1-Dark", root) == root / "TNG100" / "TNG100-1-Dark", "new sim beside its family"
        assert sim_dir("FLAT-1-Dark", root) == root / "FLAT-1-Dark", "an existing flat dir wins"
        assert sim_dir("NoFamily", root) == root / "NoFamily"
        (root / "TNG100-3-Dark").mkdir()                     # flat AND family: flat wins
        assert sim_dir("TNG100-3-Dark", root) == root / "TNG100-3-Dark"
        found = find_sims(root, "snapdir_*/combined_*.hdf5")
        assert found == ["FLAT-1-Dark", "TNG100-3-Dark"], found
    finally:
        shutil.rmtree(root.parent)


def t_snapshot_helpers():
    """dtfelib.cli.snapdir_path / snapshot_ladder against the expressions the scripts pasted before them: the path is
    sim_dir(...) / 'snapdir_NNN' for an int (numpy's too) and for config's '099' keys, under both layouts."""
    import shutil
    import tempfile

    from dtfelib.cli import sim_dir, snapdir_path, snapshot_ladder
    root = Path(tempfile.mkdtemp(prefix="dtfelib_ladder_")) / "data root"
    try:
        for sim, base in (("TNG100-3-Dark", root / "TNG100" / "TNG100-3-Dark"), ("FLAT-1-Dark", root / "FLAT-1-Dark")):
            for n in (99, 4, 50):
                (base / f"snapdir_{n:03d}").mkdir(parents=True)
            (base / "snapdir_050" / "combined_050.hdf5").touch()
            (base / "snapdir_old").mkdir()                       # no number: not a snapshot
            for snap in (99, np.int64(99), "099", 4, "004"):
                old = sim_dir(sim, root) / (f"snapdir_{snap:03d}" if not isinstance(snap, str) else f"snapdir_{snap}")
                assert snapdir_path(sim, snap, root) == old == base / ("snapdir_099" if "9" in str(snap) else "snapdir_004")
            old = sorted({int(d.name.split("_")[1]) for d in sim_dir(sim, root).glob("snapdir_*")
                          if d.name.split("_")[1].isdigit()})
            assert snapshot_ladder(sim, root) == old == [4, 50, 99], snapshot_ladder(sim, root)
            assert snapshot_ladder(sim, root, require="combined_*.hdf5") == [50]
            assert snapshot_ladder(sim, root, require=lambda d: d.name != "snapdir_004") == [50, 99]
        assert snapshot_ladder("NONE-1-Dark", root) == []
    finally:
        shutil.rmtree(root.parent)


def t_series_driver():
    """dtfelib.cli's series driver against the loops it replaced: run_series' outcomes and failures (a None or False
    return; with catch False or an exception, its line printed, and the series goes on), report_series' closing lines in both
    forms, written out here as the scripts printed them, snapshot_series' ladder or one --snap, and end_series' exit code."""
    import io as _io
    from argparse import Namespace
    from contextlib import redirect_stdout
    from dtfelib import config
    from dtfelib import lamina
    from dtfelib.cli import end_series, report_series, run_series, snapshot_series
    items = [("000", 20.05), ("050", 1.0), ("099", 0.0)]
    out, failed = run_series(items, lambda s, z: None if s == "050" else {"s": s})
    assert out == [{"s": "000"}, None, {"s": "099"}] and failed == [("050", 1.0)], (out, failed)
    out, failed = run_series(items, lambda s, z: s != "000")
    assert out == [False, True, True] and failed == [("000", 20.05)], (out, failed)

    def boom(s, z):
        if s == "099":
            raise RuntimeError("no grids")
        return None if s == "050" else 1          # with catch a None is a skip, not a failure
    buf = _io.StringIO()
    with redirect_stdout(buf):
        out, failed = run_series(items, boom, catch=True)
    assert out == [1, None, False] and failed == [("099", 0.0)], (out, failed)
    assert buf.getvalue() == "Failed to process snapshot 099 (z=0.00): no grids\n", buf.getvalue()
    for listed, want in (
            (False, "\nCompleted: 1/3 snapshots processed\nFailed snapshots: 050 (z=1.00), 099 (z=0.00)\n"),
            (True, "\nAnalysis complete\nSuccessfully processed: 1/3 snapshots\nFailed snapshots: 2\n"
                   "  Snapshot 050 (z=1.00)\n  Snapshot 099 (z=0.00)\n")):
        buf = _io.StringIO()
        with redirect_stdout(buf):
            report_series(1, 3, [("050", 1.0), ("099", 0.0)], listed=listed)
        assert buf.getvalue() == want, (listed, buf.getvalue())
    buf = _io.StringIO()
    with redirect_stdout(buf):
        report_series(3, 3, [])
    assert buf.getvalue() == "\nCompleted: 3/3 snapshots processed\n", buf.getvalue()
    assert snapshot_series(Namespace(snap=None)) == list(config.SNAPSHOT_TO_REDSHIFT.items())
    assert snapshot_series(Namespace(snap=99)) == [("099", config.get_redshift("099"))]
    assert snapshot_series(Namespace(snap=98)) == [("098", None)]
    out, failed = run_series(items, lambda s, z: s != "000", catch=True)
    assert out == [False, True, True] and failed == [("000", 20.05)], (out, failed)

    def code(*outcomes):
        try:
            end_series(outcomes, Namespace(sim="SYN", method="auto", prefix=None, data_root=None), ["000", "099"])
        except SystemExit as e:
            return e.code
        return 0
    real = lamina.has_grids
    try:
        lamina.has_grids = lambda sim, snap, *a: snap == "099"
        assert [code(1, False), code(1, None), code(None, None)] == [1, 0, 1]
        lamina.has_grids = lambda *a: False
        assert code(None, None) == 0
    finally:
        lamina.has_grids = real


def t_runlog_readers():
    """dtfelib.io's two run-log readers (run_velocity_weighting, run_face_gradient) read a log as written: a log in
    current names, its command line and the header lines a PS-DTFE run prints: the weighting and the gradient's route
    of the header lines."""
    from dtfelib.io import run_face_gradient, run_velocity_weighting
    moments = "\t velocity moments       : volume-weighted (the dispersion mass-weighted)\n"
    face = "\t velocity gradient      : from EXACT FACE sums, the gradient of the volume-weighted MEAN velocity\n"
    stream = "\t velocity gradient      : the stream average of each stream's own gradient (--per-tet-gradient)\n"
    logs = {"current": ("RUNNING: /x/PS-DTFE in out --grid 64 --periodic --field density_a divergence_a "
                        "--exact --face-gradient\n" + moments + face),
            "headers": moments + stream,
            "production": ("RUNNING: ./PS-DTFE in out --grid 512 --padding 50 --periodic --ps-merge index-order "
                           "--input-format 105 --mpc-unit 1000 --field density_a velocity_a divergence_a shear_a "
                           "--exact --ps-vertex-mass --ps-volume-weighted --ps-caustics\n")}
    root = Path(tempfile.mkdtemp(prefix="dtfe_runlog_"))
    try:
        got = {}
        for key, text in [*logs.items(), ("no log", None)]:
            log = root / f"{key.replace(' ', '_')}.runlog"
            if text is not None:
                log.write_text(text)
            got[key] = (run_velocity_weighting("ps", log)[0], run_face_gradient(log))
        want = {"current": ("volume", True), "headers": ("volume", False),
                "production": ("volume", False), "no log": ("volume", False)}
        assert got == want, got
        assert run_velocity_weighting("ps", root / "production.runlog")[1].endswith(": --ps-volume-weighted")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_face_gradient_unaveraged():
    """FieldSet.face_gradient of the unaveraged ('_u') grids, which no file marks (the binary writes
    '.a_velDivStreams' for the '_a' pass only): the run log's last 'velocity gradient' header line decides
    (io.run_face_gradient), one route for both passes; the '_a' grids too when neither of their markers
    ('.a_velDivStreams', '.a_massFluxDiv') is there (a run without the stream-average twins, PS_STREAM_TWINS=none)."""
    import shutil
    import tempfile

    from dtfelib.io import FieldSet, run_face_gradient
    face = ("\t velocity gradient      : from EXACT FACE sums, the gradient of the volume-weighted MEAN velocity "
            "(the default where it applies; '.a_velDivStreams' holds the stream average's divergence; "
            "'--per-tet-gradient' keeps the stream average)\n")
    stream = "\t velocity gradient      : the stream average of each stream's own gradient (--per-tet-gradient)\n"
    fell_back = ("PS-DTFE: the face sums' bounds (0, 0) give no fixed-point unit; '--face-gradient' is off for this "
                 "pass (its gradient stays the stream average).\n")
    root = Path(tempfile.mkdtemp(prefix="dtfe_face_u_"))
    try:
        d = _synthetic_snapdir(root, "SYN", 99, 0.0, n=8, grids=("den",), extra=(("velDiv", 1), ("vel", 3)))
        rng = np.random.default_rng(3)
        div_u = rng.normal(size=(8, 8, 8)).astype(np.float32)
        div_u.tofile(str(d / "ps_output.velDiv"))                           # the '_u' grids, no marker of their own
        rng.normal(size=(8, 8, 8, 3)).astype(np.float32).tofile(str(d / "ps_output.vel"))
        log = d / "ps_output.runlog"

        def routes():
            return (FieldSet(d, method="ps", averaged=False).face_gradient,
                    FieldSet(d, method="ps", averaged=True).face_gradient)
        got = {"no log": routes()}
        for key, text in (("face", "RUNNING: ./PS-DTFE in out --grid 8\n" + face),
                          ("stream", "RUNNING: ./PS-DTFE in out --grid 8 --per-tet-gradient\n" + stream),
                          ("older binary", "RUNNING: ./PS-DTFE in out --grid 8 --face-gradient --exact\n"),
                          ("a pass fell back", face + fell_back),
                          ("two headers, the face last", stream + "RUNNING: again\n" + face)):
            log.write_text(text)
            got[key] = routes()
        want = {"no log": (False, False), "face": (True, True), "stream": (False, False),
                "older binary": (False, False), "a pass fell back": (False, False),
                "two headers, the face last": (True, True)}
        assert got == want, got
        assert not run_face_gradient(d / "ps_output.missing") and run_face_gradient(log)
        # a face run's '_u' grids: the mean field is the stored grid; the unaveraged pass wrote no stream average
        log.write_text(face)
        fu = FieldSet(d, method="ps", averaged=False)
        assert np.array_equal(fu.load("divergence", mean_field=True), div_u)
        assert fu.has("divergence", mean_field=True) and not fu.has("divergence", stream_average=True)
        try:
            fu.load("divergence", stream_average=True)
            raise AssertionError("a face run's '_u' stream average loaded")
        except FileNotFoundError as e:
            assert "volume-averaged grids only" in str(e), str(e)
        # the '_a' grids: their own marker, whatever the log says (here the stream average's line)
        np.zeros((8, 8, 8), np.float32).tofile(str(d / "ps_output.a_velDivStreams"))
        log.write_text(stream)
        assert routes() == (False, True), routes()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_velocity_scale():
    """FieldSet.load() converts u-units to peculiar km/s: first moments x sqrt(a), the
    dispersion (a velocity VARIANCE) x a, everything else untouched; exact no-op at z=0."""
    import shutil
    import tempfile

    from dtfelib.io import FieldSet
    try:
        import h5py
    except ImportError as e:
        raise FileNotFoundError(f"h5py unavailable: {e}")   # -> SKIP, not FAIL
    rng = np.random.default_rng(23)
    n = 8

    def make(dirpath, redshift):
        np.abs(rng.normal(1, 0.1, (n, n, n))).astype(np.float32).tofile(dirpath / "ps_output.den")
        rng.normal(0, 100, (n, n, n, 3)).astype(np.float32).tofile(dirpath / "ps_output.vel")
        np.abs(rng.normal(0, 50, (n, n, n))).astype(np.float32).tofile(dirpath / "ps_output.velDisp")
        rng.normal(0, 10, (n, n, n)).astype(np.float32).tofile(dirpath / "ps_output.velDiv")
        with h5py.File(dirpath / "combined_000.hdf5", "w") as f:
            h = f.create_group("Header")
            h.attrs["BoxSize"] = 100000.0
            h.attrs["NumPart_ThisFile"] = np.array([0, n**3, 0, 0, 0, 0], dtype=np.int64)
            h.attrs["MassTable"] = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            h.attrs["Redshift"] = float(redshift)
            h.attrs["HubbleParam"] = 0.7
            h.attrs["HFreeUnits"] = 1

    d = Path(tempfile.mkdtemp(prefix="dtfelib_vscale_"))
    try:
        make(d, redshift=3.0)                                     # a = 0.25
        fs = FieldSet(d, method="ps", averaged=False)
        assert abs(fs.velocity_scale - 0.5) < 1e-12, fs.velocity_scale
        for name, exp in (("velocity", 0.5), ("divergence", 0.5), ("dispersion", 1.0)):
            raw = fs.load(name, scaled=False)
            sc = fs.load(name)
            assert np.array_equal(sc, raw * np.float32(0.25 ** exp)), f"{name} scaling wrong"
        assert np.array_equal(fs.load("density"), fs.load("density", scaled=False)), \
            "density must NOT be velocity-scaled"

        shutil.rmtree(d); d.mkdir()
        make(d, redshift=0.0)                                     # a = 1: exact no-op
        fs0 = FieldSet(d, method="ps", averaged=False)
        assert np.array_equal(fs0.load("velocity"), fs0.load("velocity", scaled=False)), \
            "z=0 must be bit-identical (factor exactly 1.0)"
    finally:
        shutil.rmtree(d)


def t_outofcore_loading():
    """load(mode=...), load_slice, iter_slabs and field_stats: the auto-tuned out-of-core
    layer must reproduce the eager path EXACTLY (scaling included) and pick ram-vs-memmap
    from the budget (made deterministic here via the LAMINA_PY_RAM_GB override)."""
    import os
    import shutil
    import tempfile

    from dtfelib.io import FieldSet
    try:
        import h5py
    except ImportError as e:
        raise FileNotFoundError(f"h5py unavailable: {e}")   # -> SKIP, not FAIL
    rng = np.random.default_rng(31)
    n = 16
    d = Path(tempfile.mkdtemp(prefix="dtfelib_ooc_"))
    saved = {k: os.environ.get(k) for k in ("LAMINA_PY_RAM_GB", "LAMINA_PY_LOAD_FRAC")}
    try:
        np.abs(rng.normal(1, 0.2, (n, n, n))).astype(np.float32).tofile(d / "ps_output.den")
        rng.normal(0, 100, (n, n, n, 3)).astype(np.float32).tofile(d / "ps_output.vel")
        (np.abs(rng.normal(1, 0.5, (n, n, n))) + 1).astype(np.float32).tofile(d / "ps_output.streams")
        with h5py.File(d / "combined_000.hdf5", "w") as f:
            h = f.create_group("Header")
            h.attrs["BoxSize"] = 100000.0
            h.attrs["NumPart_ThisFile"] = np.array([0, n**3, 0, 0, 0, 0], dtype=np.int64)
            h.attrs["MassTable"] = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            h.attrs["Redshift"] = 3.0                        # a = 0.25: scaling is LIVE
            h.attrs["HubbleParam"] = 0.7
            h.attrs["HFreeUnits"] = 1
        fs = FieldSet(d, method="ps", averaged=False)
        ref_vel = fs.load("velocity", mode="ram")            # scaled eager reference
        ref_den = fs.load("density", mode="ram")

        # --- auto picks ram under a huge budget, memmap under a tiny one ---
        os.environ["LAMINA_PY_RAM_GB"] = "1000"
        assert not isinstance(fs.load("density"), np.memmap), "huge budget must load eagerly"
        os.environ["LAMINA_PY_RAM_GB"] = "0.0000001"
        mm = fs.load("density")                              # density has no u-units factor
        assert isinstance(mm, np.memmap), "tiny budget must return a memmap"
        assert np.array_equal(np.array(mm), ref_den), "memmap content must equal eager load"
        try:
            mm[0, 0, 0] = 9.0
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("the memmap must be read-only")
        # a scale-needing field over budget must refuse with guidance, not silently unscale
        try:
            fs.load("velocity")
        except MemoryError as e:
            assert "load_slice" in str(e), f"error must name the escape hatches: {e}"
        else:
            raise AssertionError("over-budget scaled load must raise MemoryError")
        # ... but scaled=False and mode='ram' both stay available
        assert isinstance(fs.load("velocity", scaled=False), np.memmap)
        assert np.array_equal(fs.load("velocity", mode="ram"), ref_vel)
        # velocity_single_stream forces ram internally: must work under the tiny budget
        v1 = fs.velocity_single_stream()
        assert np.isnan(v1).any() and np.isfinite(v1).any(), "mask must act, not blanket"

        # --- load_slice == eager slice, every axis, scaling included ---
        for axis in (0, 1, 2):
            sl = [slice(None)] * 3
            sl[axis] = n // 2
            assert np.array_equal(fs.load_slice("velocity", axis=axis), ref_vel[tuple(sl)]), \
                f"load_slice axis={axis} != eager slice"

        # --- iter_slabs reassembles the eager load exactly; stats agree ---
        parts = [slab for _, _, slab in fs.iter_slabs("velocity", max_bytes=4 * n * n * 3 * 4)]
        assert len(parts) > 1, "test must actually exercise multiple slabs"
        assert np.array_equal(np.concatenate(parts, axis=0), ref_vel), "slab concat != eager"
        st = fs.field_stats("velocity")
        assert abs(st["mean"] - ref_vel.astype(np.float64).mean()) < 1e-10
        assert st["min"] == float(ref_vel.min()) and st["max"] == float(ref_vel.max())
        assert st["n"] == ref_vel.size
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        # (Windows: the memory maps still open here hold their files; the temporary folder is left behind)
        shutil.rmtree(d, ignore_errors=sys.platform == "win32")


def t_estimator_command():
    """dtfelib.Estimator's server command for a phase-space snapshot with the defaults: the binary, the snapshot, its
    output root, then '--serve', the input format, '--verbose 0' and '--periodic', nothing more (the per-stream
    density is the binary's own). No server starts: subprocess.Popen is stood in for, so no binary is needed."""
    from dtfelib import estimator as E
    work = Path(tempfile.mkdtemp(prefix="dtfelib_est_"))
    try:
        snap = work / "snap.hdf5"
        snap.write_bytes(b"")
        fake = str(work / "PS-DTFE")                # never run

        class Started(Exception):
            pass
        seen = []

        def popen(cmd, *a, **k):
            seen.append([str(c) for c in cmd])
            raise Started()
        real = E.subprocess.Popen
        E.subprocess.Popen = popen
        try:
            try:
                E.Estimator(snap, binary=fake, scale_factor=1)
            except Started:
                pass
        finally:
            E.subprocess.Popen = real
        want = ["--serve", "--input-format", "105", "--verbose", "0", "--periodic"]
        assert len(seen) == 1 and seen[0][:2] == [fake, str(snap)] and seen[0][3:] == want, seen
    finally:
        shutil.rmtree(work, ignore_errors=True)


def t_estimator_env():
    """dtfelib.Estimator's env: the variables it names reach the binary on top of this process's environment (their
    values as text)."""
    from dtfelib import estimator as E
    work = Path(tempfile.mkdtemp(prefix="dtfelib_est_env_"))
    try:
        snap = work / "snap.hdf5"
        snap.write_bytes(b"")
        fake = str(work / "PS-DTFE")                # never run

        class Started(Exception):
            pass
        seen = []

        def popen(cmd, *a, **k):
            seen.append(([str(c) for c in cmd], k.get("env")))
            raise Started()
        real = E.subprocess.Popen
        E.subprocess.Popen = popen
        try:
            for env in (None, {"OMP_NUM_THREADS": 3}):
                try:
                    E.Estimator(snap, binary=fake, scale_factor=1, env=env)
                except Started:
                    pass
        finally:
            E.subprocess.Popen = real
        assert len(seen) == 2, seen
        (c0, e0), (c1, e1) = seen
        # (the command's third word is the server's own temporary folder, new each time)
        assert c0[:2] + c0[3:] == c1[:2] + c1[3:], (c0, c1)
        assert e0 is None and e1 == dict(os.environ, OMP_NUM_THREADS="3"), (e0, e1 and e1.get("OMP_NUM_THREADS"))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def t_caustic_field_loader():
    """FieldSet loads the 0/1 '.caustic' fold-flag grid written by 'PS-DTFE --ps-caustics'
    (synthetic files; the field is float32 like every grid, so no dtype column is needed)."""
    import shutil
    import tempfile

    from dtfelib.io import FieldSet
    try:
        import h5py
    except ImportError as e:              # FieldSet needs a combined_*.hdf5 for units
        raise FileNotFoundError(f"h5py unavailable: {e}")   # -> SKIP, not FAIL
    d = Path(tempfile.mkdtemp(prefix="dtfelib_caustic_"))
    try:
        n = 8
        np.ones((n, n, n), dtype=np.float32).tofile(d / "ps_output.den")
        flag = (np.random.default_rng(7).random((n, n, n)) < 0.2).astype(np.float32)
        flag.tofile(d / "ps_output.caustic")
        with h5py.File(d / "combined_000.hdf5", "w") as f:
            h = f.create_group("Header")
            h.attrs["BoxSize"] = 100000.0
            h.attrs["NumPart_ThisFile"] = np.array([0, n**3, 0, 0, 0, 0], dtype=np.int64)
            h.attrs["MassTable"] = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            h.attrs["Redshift"] = 0.0
            h.attrs["HubbleParam"] = 0.7
            h.attrs["HFreeUnits"] = 1
        fs = FieldSet(d, method="ps", averaged=False)
        assert fs.has("caustic"), "has('caustic') must see ps_output.caustic"
        c = fs.load("caustic")
        assert c.shape == (n, n, n) and c.dtype == np.float32, f"{c.shape} {c.dtype}"
        assert np.array_equal(c, flag), "caustic grid roundtrip mismatch"
        assert set(np.unique(c).tolist()) <= {0.0, 1.0}, "flag must be 0/1"
        try:
            FieldSet(d, method="dtfe", averaged=False).load("caustic")
        except ValueError:
            pass
        else:
            raise AssertionError("caustic is ps_only; method='dtfe' must raise ValueError")
    finally:
        shutil.rmtree(d)


def t_alternate_prefix():
    """FieldSet(prefix=...) reads an alternate OUTPUT_PREFIX grid set (e.g. ps_mw.*)."""
    import shutil
    import tempfile

    from dtfelib.io import FieldSet
    try:
        import h5py
    except ImportError as e:              # FieldSet needs a combined_*.hdf5 for units
        raise FileNotFoundError(f"h5py unavailable: {e}")   # -> SKIP, not FAIL
    d = Path(tempfile.mkdtemp(prefix="dtfelib_prefix_"))
    try:
        n = 8
        rng = np.random.default_rng(23)
        den_out = np.abs(rng.normal(1, 0.1, (n, n, n))).astype(np.float32)
        den_mw = np.abs(rng.normal(1, 0.3, (n, n, n))).astype(np.float32)
        assert not np.array_equal(den_out, den_mw)
        den_out.tofile(d / "ps_output.den")
        den_mw.tofile(d / "ps_mw.den")
        with h5py.File(d / "combined_000.hdf5", "w") as f:
            h = f.create_group("Header")
            h.attrs["BoxSize"] = 100000.0
            h.attrs["NumPart_ThisFile"] = np.array([0, n**3, 0, 0, 0, 0], dtype=np.int64)
            h.attrs["MassTable"] = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            h.attrs["Redshift"] = 0.0
            h.attrs["HubbleParam"] = 0.7
            h.attrs["HFreeUnits"] = 1

        fs_mw = FieldSet(d, averaged=False, prefix="ps_mw")
        assert fs_mw.method == "ps", f"prefix must imply method 'ps', got {fs_mw.method!r}"
        assert np.array_equal(fs_mw.load("density"), den_mw), "prefix set must read ps_mw.den"
        assert ", prefix='ps_mw.'" in repr(fs_mw), "repr must show a non-default prefix"
        fs_dot = FieldSet(d, averaged=False, prefix="ps_mw.")
        assert np.array_equal(fs_dot.load("density"), den_mw), "'ps_mw.' must equal 'ps_mw'"
        fs_def = FieldSet(d, averaged=False)   # default set untouched next to the alternate
        assert np.array_equal(fs_def.load("density"), den_out), "default must read ps_output.den"
        assert ", prefix=" not in repr(fs_def), "repr must not show the default prefix"
        try:
            FieldSet(d, averaged=False, prefix="ps_nope")
        except FileNotFoundError as e:
            assert "ps_nope" in str(e), f"error must name the missing prefix: {e}"
        else:
            raise AssertionError("a prefix with no grids on disk must raise FileNotFoundError")
    finally:
        shutil.rmtree(d)


def t_limits_store():
    """analyze.py compute's cross-epoch limits survive a run on a subset or on nothing."""
    import json, shutil, tempfile
    from dtfelib import config, settings
    old, old_fl = config.CACHE_DIR, config.FIELD_LIMITS
    config.CACHE_DIR = Path(tempfile.mkdtemp(prefix="dtfe_limits_"))     # never the real cache
    config.FIELD_LIMITS = {k: v for k, v in old_fl.items() if k != "delta"}   # a pinned 'delta' would bypass the store
    try:
        canon = ["050", "099"]
        lim, cov, miss = settings.record_limits({"50": {"delta": 2.0, "potential": 5.0}, 99: {"delta": 3.0, "potential": 1.0}}, canon)
        assert lim == {"delta": 3.0, "potential": 5.0} and cov == canon and miss == [], (lim, cov, miss)
        assert settings.load_global_limits() == lim
        lim2, cov2, _ = settings.record_limits({"099": {"delta": 0.5, "potential": 0.5}}, canon)
        assert lim2 == {"delta": 2.0, "potential": 5.0}, lim2          # 050's maxima survive a lower 099 rerun
        assert settings.load_snapshot_limits()["099"] == {"delta": 0.5, "potential": 0.5}
        lim3, cov3, miss3 = settings.record_limits({}, canon + ["004"])
        assert lim3 is None and settings.load_global_limits() == lim2 and miss3 == ["004"], (lim3, miss3)
        lim4, _, _ = settings.record_limits({"004": {"delta": float("nan"), "potential": 9.0}}, canon + ["004"])
        assert lim4 == {"delta": 2.0, "potential": 9.0}, lim4          # NaN amplitudes are not stored
        sp = config.CACHE_DIR / settings._param_hash() / f"snapshot_limits_{settings.require_sim()}.json"
        assert sp.is_file(), f"no per-simulation store {sp.name}"          # (a FileNotFoundError would SKIP, not fail)
        assert set(json.loads(sp.read_text())) == {"050", "099", "004"}
        assert settings.canonical_snapshot_id(99) == "099" and settings.canonical_snapshot_id("abc") == "abc"
        # one store per simulation: a second simulation's run neither reads nor rewrites the first's
        limb, covb, missb = settings.record_limits({"099": {"delta": 0.25, "potential": 0.5}}, canon, sim="SimB")
        assert limb == {"delta": 0.25, "potential": 0.5} and covb == ["099"] and missb == ["050"], (limb, covb, missb)
        assert settings.load_global_limits() == lim4 and settings.load_global_limits("SimB") == limb
        assert settings.series_vmax("delta", sim="SimB") == 0.25 and settings.series_vmax("delta") == 2.0
        assert (config.CACHE_DIR / settings._param_hash() / "global_limits_SimB.json").is_file()
        from dtfelib import figures as style
        arr = np.array([1.0, 2.0, 7.0])                                     # nothing recorded for that simulation: the data's own
        assert settings.series_vmax("delta", arr, sim="NoSuchSim") == style.robust_vmax(arr) > 2.0
    finally:
        shutil.rmtree(config.CACHE_DIR, ignore_errors=True)
        config.CACHE_DIR, config.FIELD_LIMITS = old, old_fl


def _figs(stem, *names):
    """The files of a set of figures: '<stem>_<name>' as PNG and as PDF."""
    return [f"{stem}_{n}.{e}" for n in names for e in ("pdf", "png")]


def t_map_limits():
    """A diverging map centred on 0, a log map that skips an empty slice (instead of crashing plot_DTFE)."""
    from dtfelib import figures as style
    skew = np.concatenate([np.full(90, 1.0), np.full(10, -8.0)])
    lo, hi = style.symmetric_limits(skew)
    assert lo == -hi and hi > 0, (lo, hi)
    assert style.symmetric_limits(np.zeros(16)) == (-1.0, 1.0)
    assert style.symmetric_limits(np.array([np.nan, np.inf, 0.0])) == (-1.0, 1.0)
    sparse = np.zeros(10000); sparse[:10] = 1e-3; sparse[3] = -2e-3     # 0.1% non-zero: its percentile is 0
    assert style.symmetric_limits(sparse) == (-2e-3, 2e-3), style.symmetric_limits(sparse)   # the data's own scale, not (-1, 1)
    assert style.symmetric_limits(np.array([-2.0, 2.0, np.nan]), pct=100) == (-2.0, 2.0)
    assert style.log_limits(np.zeros(8)) is None and style.log_limits(np.array([np.nan, -1.0])) is None
    assert style.log_limits(np.array([1e-9, 4.0, np.nan, -3.0])) == (1e-6, 4.0)
    vmin, vmax = style.log_limits(np.array([2.0, 2.0]))
    assert vmin == 2.0 and vmax > vmin


def t_export_driver():
    """analyze.py export over synthetic snapshot folders (a data root of its own, simulation SYN) (its numbers: 'lamina export',
    tests/py_lamina_export_test.py): an id given as '0' is config's '000', each exit clause alone, the summary line,
    --format, a void-less catalogue, the default folder."""
    import io as _io, shutil, sys as _sys, tempfile
    from contextlib import redirect_stdout
    import h5py
    from dtfelib import config
    from dtfelib import cli
    from dtfelib import lamina as _lam
    try:
        _lam.binary()
    except FileNotFoundError as e:
        raise Skip(str(e))
    import analyze
    n = 32
    k0, k1, k2, k3 = list(config.SNAPSHOT_TO_REDSHIFT)[:4]
    root = Path(tempfile.mkdtemp(prefix="dtfe_export_"))
    data = root / "data"
    box = 3.0 * config.CELL_SIZE * n                                # cells 3x config's: the smoothing is ~3 of them

    def snapdir(snap, rho):
        d = data / "SYN" / f"snapdir_{snap}"
        d.mkdir(parents=True)
        with h5py.File(d / f"combined_{snap}.hdf5", "w") as f:
            h = f.create_group("Header").attrs
            h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = box * 1000.0, float(config.get_redshift(snap)), 0.6774, 1
            h["NumPart_ThisFile"], h["MassTable"] = np.array([0, n ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
        np.asarray(rho, dtype=np.float32).tofile(d / "ps_output.a_den")

    idx = np.indices((n, n, n))
    rho = 1.0 + 0.02 * np.random.default_rng(7).normal(size=(n, n, n))
    for c, w, dd in (((8, 8, 8), 4.0, 0.9), ((20, 10, 24), 5.0, 0.8)):
        r2 = sum((((idx[k] - c[k] + n // 2) % n) - n // 2) ** 2 for k in range(3))
        rho -= dd * np.exp(-0.5 * r2 / w ** 2)
    snapdir(k0, rho)
    snapdir(k1, rho.ravel()[:-5])                                    # k1: a density file of no square or cube: refused
    snapdir(k3, np.ones((n, n, n)))                                  # k3: a flat field, no minimum kept: 0 voids

    def stem(k):
        return f"voids_SYN_ps_{k}_z{config.get_redshift(k):.2f}"

    old_sim, old_cache, old_figs, old_argv = config.SIMULATION, config.CACHE_DIR, config.LOCAL_FIGURES_ROOT, list(_sys.argv)
    old_root = cli._data_root_override
    old_ladder, old_panel = config.SNAPSHOT_TO_REDSHIFT, config.PANEL_SNAPSHOTS          # --snaps replaces them
    old_lcache = os.environ.get("LAMINA_CACHE_DIR")
    config.SIMULATION = "SYN"                                        # k2 has no snapshot folder: data missing
    cli.use_data_root(data)
    config.CACHE_DIR = root / "cache"
    config.LOCAL_FIGURES_ROOT = str(root / "figures")
    os.environ["LAMINA_CACHE_DIR"] = str(root / "lcache")

    def run(snaps, out, formats=("csv", "hdf5"), argv=None, look=None):
        buf = _io.StringIO()
        with redirect_stdout(buf):
            try:
                if argv is None:
                    analyze.export(snaps, out, formats)
                else:
                    _sys.argv = ["analyze.py", "export"] + argv
                    analyze.main()
                code = 0
            except SystemExit as e:
                code = int(e.code or 0)
        config.SNAPSHOT_TO_REDSHIFT, config.PANEL_SNAPSHOTS = old_ladder, old_panel
        look = Path(look or out)                                     # the folder the files should land in
        files = sorted(q.name for q in look.iterdir()) if look.exists() else []
        return code, buf.getvalue(), files
    try:
        both = [stem(k0) + ".csv", stem(k0) + ".h5"]
        code, text, files = run([str(int(k0)), "999", k1, k2], root / "a")
        assert code == 1 and files == both, (code, files, text[-600:])
        t = _lam.read_table(root / "a" / both[1])
        nv = len(t["voids"]["id"])
        assert nv >= 2 and t["@n_voids"] == nv and t["@snapshot"] == k0 and t["@sim"] == "SYN", (nv, t)
        said_k0 = f"snapshot {k0} (z={config.get_redshift(k0):.2f}): {nv} voids -> {both[0]}, {both[1]}"   # the summary line
        assert said_k0 in text and "Unknown snapshot ids: 999" in text and f"Failed snapshots: {k1}, {k2}" in text, text[-800:]
        assert f"snapshot {k1}: FAILED: lamina export:" in text and f"snapshot {k2}: data missing" in text, text[-800:]
        # the catalogue lamina builds next to the grids (and reuses), under its default rules; the table names it
        assert Path(t["@catalogue_file"]).parent == data / "SYN" / f"snapdir_{k0}" and t["@rules"] == "default", t
        # each exit clause on its own (the good snapshot written every time): unknown id, lamina's refusal, missing
        # data, nothing written (formats=() is the only way to write nothing without another clause firing)
        for i, (snaps, formats, say) in enumerate((([k0, "999"], ("csv", "hdf5"), "Unknown snapshot ids: 999"),
                                                   ([k0, k1], ("csv", "hdf5"), f"Failed snapshots: {k1}"),
                                                   ([k0, k2], ("csv", "hdf5"), f"Failed snapshots: {k2}"),
                                                   ([k0], (), "0 file(s)"))):
            code, text, files = run(snaps, root / f"iso{i}", formats)
            assert code == 1 and files == (both if formats else []) and say in text, (snaps, formats, code, files, text[-400:])
        code, text, files = run([k0], root / "ok")
        assert code == 0 and files == both and said_k0 in text and "Failed" not in text and "Unknown" not in text, (code, files, text[-400:])
        code, text, files = run([k1], root / "x")                    # refused and nothing else: exit 1, no file
        assert code == 1 and files == [], (code, files)
        # a snapshot whose catalogue holds no void is exported (0 rows), not counted failed
        code, text, files = run([k3], root / "none")
        assert code == 0 and files == [stem(k3) + ".csv", stem(k3) + ".h5"] and f"snapshot {k3}" in text and ": 0 voids" in text, (code, files, text[-400:])
        said = [ln for ln in (root / "none" / files[0]).read_text().splitlines() if not ln.startswith("#")]
        t = _lam.read_table(root / "none" / files[1])
        assert len(said) == 1 and said[0].startswith("id,") and t["@n_voids"] == len(t["voids"]["a_mpc"]) == 0, said
        # --format through the CLI: csv / hdf5 / both
        for fmt, want in (("csv", [both[0]]), ("hdf5", [both[1]]), ("both", both)):
            code, text, files = run(None, root / f"fmt_{fmt}", argv=["--snaps", k0, "--out", str(root / f"fmt_{fmt}"), "--format", fmt])
            assert code == 0 and files == want, (fmt, code, files, text[-400:])
        # no --out: figures/void_catalog/<the LAMINA_SIM simulation>/
        code, text, files = run([k0], None, look=Path(config.LOCAL_FIGURES_ROOT) / "void_catalog" / config.SIMULATION)
        assert code == 0 and files == both, (code, files, text[-400:])
    finally:
        config.SIMULATION, config.CACHE_DIR, config.LOCAL_FIGURES_ROOT = old_sim, old_cache, old_figs
        cli._data_root_override = old_root
        _sys.argv = old_argv
        if old_lcache is None:
            os.environ.pop("LAMINA_CACHE_DIR", None)
        else:
            os.environ["LAMINA_CACHE_DIR"] = old_lcache
        shutil.rmtree(root, ignore_errors=True)


def _void_pin_config(root, saved, n=64, box=64.0):
    """The void-script tests' config: the frame of the synthetic ladder (config's cell = the headers' box / n), caches and
    figures under 'root'."""
    from dtfelib import config
    pins = {"CACHE_DIR": Path(root) / "cache", "LOCAL_FIGURES_ROOT": str(Path(root) / "figures"),
            "CELL_SIZE": box / n, "BOX_SIZE": box, "FIELD_RESOLUTION": n, "SMOOTHING_SIGMA_CELLS": 1.5,
            "PRODUCTION_SMOOTHING": (1.5, 11),                    # the fixture's sigma IS its production: untagged names
            "FOOTPRINT_SIZE": 11, "PANEL_SNAPSHOTS": ["000", "017", "050", "099"]}
    saved.update({k: getattr(config, k) for k in pins})
    for k, v in pins.items():
        setattr(config, k, v)


def _void_ladder_snapdir(data, snap, z, seed, prefixes, n=64, box=64.0):
    """One snapshot folder of the void-script tests under data/SYN: a combined header (box, redshift z) and an n^3
    density of six Gaussian dips on 2% noise (six well-resolved voids at --smooth 1.5), zero
    velocity, single-stream."""
    import h5py
    d = Path(data) / "SYN" / f"snapdir_{snap:03d}"
    d.mkdir(parents=True, exist_ok=True)
    with h5py.File(d / f"combined_{snap:03d}.hdf5", "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = box * 1000.0, float(z), 0.6774, 1
        h["NumPart_ThisFile"], h["MassTable"] = np.array([0, n ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
    noise = 1.0 + 0.02 * np.random.default_rng(seed).normal(size=(n, n, n))
    ii = np.indices((n, n, n))
    dips = [np.zeros((n, n, n))]
    for c, w, depth in (((16, 16, 16), 2.0, 0.85), ((44, 20, 40), 2.5, 0.8), ((20, 48, 30), 1.6, 0.9),
                        ((50, 50, 10), 3.0, 0.75), ((8, 36, 54), 2.2, 0.85), ((36, 6, 26), 1.8, 0.8)):
        r2 = sum((((ii[k] - c[k] + n // 2) % n) - n // 2) ** 2 for k in range(3))
        dips.append(dips[-1] + depth * np.exp(-0.5 * r2 / w ** 2))
    for p in prefixes:
        (noise - dips[5 if p == "output" else 6]).astype(np.float32).tofile(str(d / f"{p}.a_den"))
        np.zeros((n, n, n, 3), np.float32).tofile(str(d / f"{p}.a_vel"))
        if p != "output":                                    # streams: PS-DTFE only
            np.ones((n, n, n), np.float32).tofile(str(d / f"{p}.a_streams"))
    return d


def t_void_scripts():
    """plot_void_profiles.py and plot_void_population.py end to end, in process, on two synthetic 64^3 snapshots (box
    64 Mpc, six Gaussian density dips -> six well-resolved voids at --smooth 1.5; config's frame and catalogue
    knobs pinned by _void_pin_config, caches and figures on temp dirs)."""
    import io as _io, shutil, sys as _sys, tempfile
    from contextlib import redirect_stdout
    import h5py
    import matplotlib
    from dtfelib import config
    from dtfelib import cli
    n, box = 64, 64.0
    plot_dir = str(Path(__file__).resolve().parent.parent / "python" / "plot")
    _sys.path.insert(0, plot_dir)
    try:
        import plot_void_profiles as pvp                    # first: its matplotlib.use("Agg")
        import plot_void_population as pop
    finally:
        _sys.path.remove(plot_dir)
    root = Path(tempfile.mkdtemp(prefix="dtfe_voidrun_"))
    saved = {}
    old_argv, old_root = list(_sys.argv), cli._data_root_override
    old_out, old_fig = pvp.OUTPUT_DIR, pop.FIGURE_ROOT
    old_rc = dict(matplotlib.rcParams.copy())               # style.apply() restyles the process
    data = root / "data"

    def set_box(snap, b):
        with h5py.File(data / "SYN" / f"snapdir_{snap:03d}" / f"combined_{snap:03d}.hdf5", "r+") as f:
            f["Header"].attrs["BoxSize"] = b * 1000.0

    def garbage(snap):                                      # an unreadable snapshot file: h5py raises OSError
        d = data / "SYN" / f"snapdir_{snap:03d}"
        d.mkdir(parents=True, exist_ok=True)
        np.ones(8, np.float32).tofile(str(d / "ps_output.a_den"))
        (d / f"combined_{snap:03d}.hdf5").write_bytes(b"garbage" * 20)
        return d

    def run(mod, args):
        buf = _io.StringIO()
        _sys.argv = [f"{mod.__name__}.py", "--sim", "SYN", "--data-root", str(data), "--smooth", "1.5"] + args
        with redirect_stdout(buf):
            try:
                mod.main()
                code = 0
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
                if isinstance(e.code, str):
                    print(e.code)                           # a message exit: keep it with the output
        return code, buf.getvalue()

    def npz(path):                                          # read whole and closed: some of these files are rewritten below
        with np.load(path) as z:
            return {k: z[k] for k in z.files}

    try:
        _void_pin_config(root, saved, n, box)
        pvp.OUTPUT_DIR, pop.FIGURE_ROOT = root / "figures" / "void_profiles", root / "figures" / "void_population"
        _void_ladder_snapdir(data, 50, 0.5, 1, ("ps_output", "output"))
        _void_ladder_snapdir(data, 99, 0.0, 2, ("ps_output", "output", "ps_mw"))
        # ---- plot_void_profiles: lamina profiles writes the tables, the script draws them; two redshifts, per redshift a
        # .h5 and three figures, the attributes that say what defines the stack (the numbers: py_lamina_analysis_test)
        from dtfelib import lamina as _lam
        try:
            _lam.binary()
        except FileNotFoundError as e:
            raise Skip(str(e))
        out = pvp.OUTPUT_DIR / "SYN"
        PROFILES = ("density", "single", "v_r")
        code, text = run(pvp, ["--snaps", "99", "50", "--edges", "0", "10", "20", "--n-boot", "37"])
        names = sorted(q.name for q in out.iterdir()) if out.is_dir() else []
        # a non-default --edges tags the names: '_edges0-10-20', the default stack's names stay free
        assert code == 0 and names == [f for z in ("0.00", "0.50") for f in [f"void_profiles_ps_resolved_edges0-10-20_z{z}.h5"]
                                       + _figs(f"void_profiles_ps_resolved_edges0-10-20_z{z}", *PROFILES)], (code, names, text[-600:])
        assert not (Path(saved["LOCAL_FIGURES_ROOT"]) / "void_profiles" / "SYN").exists()
        f = _lam.read_table(out / "void_profiles_ps_resolved_edges0-10-20_z0.00.h5")
        need = {"bins", "edges", "default_edges", "count", "r_mpc", "r_v_mpc", "r_eff_mpc", "index", "delta_c"}
        need |= {f"{k}_{q}" for k in ("density", "v_r", "single") for q in ("mean", "lo", "hi")} | {"v_r_linear", "hsw_params"}
        assert need <= set(f), sorted(need - set(f))
        assert f["@prefix"] == "" and f["@sigma_cells"] == 1.5 and f["@cell_mpc"] == 1.0 and f["@box_mpc"] == 64.0, f
        assert f["@n_grid"] == 64 and f["@n_boot"] == 37 and f["@min_count"] == 5 and f["@method"] == "ps" and f["@sample"] == "resolved", f
        assert f["@redshift"] == 0.0 and _lam.read_table(out / "void_profiles_ps_resolved_edges0-10-20_z0.50.h5")["@redshift"] == 0.5
        # the catalogue lamina built beside the grids at the figures' smoothing (1.5 Mpc, footprint 11)
        with h5py.File(data / "SYN" / "snapdir_099" / "ps_output.voids_s1.5Mpc_gatenone.h5", "r") as h:
            cat99 = {k: h["voids"][k][()] for k in h["voids"]}
        assert np.array_equal(f["r_eff_mpc"], cat99["r_eff_mpc"][f["index"]].astype(float)) and np.array_equal(f["delta_c"], cat99["delta_values"][f["index"]].astype(float))
        # the default: the DISTINCT resolved voids with a measured R_v, the shells in r / R_v
        rv99 = cat99["r_v_cells"] * 1.0
        want = np.nonzero(cat99["distinct"].astype(bool) & (3.0 * rv99 <= 32.0))[0]     # and the wrap rule: 3 R_v <= L/2
        assert f["@radius"] == "r_v" and f["@distinct"] == 1 and list(f["index"]) == list(want), (list(f["index"]), list(want))
        assert np.array_equal(f["r_mpc"], rv99[f["index"]]) and list(f["count"]) == [len(want), 0] and len(want) >= 5, f["count"]      # (the dips, and the noise's wide minima)
        assert np.isfinite(f["density_mean"][0]).all() and np.isnan(f["density_mean"][1]).all()
        # --radius r_eff --keep-overlaps: every resolved void, in r / R_eff, its own file
        code, text = run(pvp, ["--snaps", "99", "--edges", "0", "10", "20", "--radius", "r_eff", "--keep-overlaps"])
        g = _lam.read_table(out / "void_profiles_ps_resolved_reff_overlaps_edges0-10-20_z0.00.h5")
        assert code == 0 and list(g["count"]) == [int(cat99["well_resolved"].sum()), 0] and g["@radius"] == "r_eff" and np.array_equal(g["r_mpc"], g["r_eff_mpc"]), (code, text[-300:])
        # --prefix: the file is named by the set it holds, the primary set's file untouched
        before = (out / "void_profiles_ps_resolved_edges0-10-20_z0.00.h5").read_bytes()
        code, text = run(pvp, ["--snaps", "99", "--prefix", "ps_mw"])
        assert code == 0 and (out / "void_profiles_ps_mw_resolved_z0.00.h5").is_file() and (out / "void_profiles_ps_mw_resolved_z0.00_density.png").is_file(), (code, sorted(q.name for q in out.iterdir()), text[-400:])
        assert _lam.read_table(out / "void_profiles_ps_mw_resolved_z0.00.h5")["@prefix"] == "ps_mw"
        assert (out / "void_profiles_ps_resolved_edges0-10-20_z0.00.h5").read_bytes() == before
        # --out: the user's folder and nothing into the default one; without --edges the bins are in smoothing lengths
        own, default_files = root / "own_out", sorted(out.rglob("*"))
        code, text = run(pvp, ["--snaps", "99", "--out", str(own)])
        assert code == 0 and (own / "void_profiles_ps_resolved_z0.00_density.png").is_file() and sorted(out.rglob("*")) == default_files, (code, text[-400:])
        dflt_edges = [0.0, 3.75, 5.25, 7.5, 64.0 / 6.0]           # 0, 2.5, 3.5, 5 sigma (1.5 Mpc) and L/6
        assert np.allclose(_lam.read_table(own / "void_profiles_ps_resolved_z0.00.h5")["edges"], dflt_edges)
        # the default bins spelled out by hand are the default (no tag, the same file); other bins never touch it
        dflt = [f"{e:.4g}" for e in dflt_edges]
        code, text = run(pvp, ["--snaps", "99", "--out", str(own), "--edges", *dflt, "--n-boot", "200"])
        assert code == 0 and sorted(q.name for q in own.iterdir()) == ["void_profiles_ps_resolved_z0.00.h5"] + _figs("void_profiles_ps_resolved_z0.00", *PROFILES), (code, sorted(q.name for q in own.iterdir()))
        code, text = run(pvp, ["--snaps", "99", "--out", str(own), "--edges", "0", "7.5", "20"])
        assert code == 0 and (own / "void_profiles_ps_resolved_edges0-7.5-20_z0.00.h5").is_file(), sorted(q.name for q in own.iterdir())
        assert pvp.edges_tag([0.0, 7.5, 20.0], [0.0, 3.75, 5.25]) == "_edges0-7.5-20" and pvp.edges_tag([0, 3.75, 10.67], [0.0, 3.750001, 32.0 / 3.0]) == ""
        # --fields: the ticked ones alone, a further grid of the output among them; one that is not there is said and left out,
        # and a snapshot with none of them fails, as does a name lamina does not take
        rng = np.random.default_rng(5)
        (1e4 * np.exp(rng.standard_normal((n, n, n)))).astype(np.float32).tofile(data / "SYN" / "snapdir_099" / "ps_output.a_gasTemp")
        np.zeros((n, n, n), np.float32).tofile(data / "SYN" / "snapdir_099" / "ps_output.a_gasMetal")
        gas = root / "gas"
        code, text = run(pvp, ["--snaps", "99", "--out", str(gas), "--fields", "v_r", "gas_temperature", "gas_metallicity", "gas_density"])
        assert code == 0 and "no gas_density grid, left out" in text, (code, text[-600:])
        assert sorted(q.name for q in gas.iterdir()) == ["void_profiles_ps_resolved_z0.00.h5"] \
            + _figs("void_profiles_ps_resolved_z0.00", "gas_metallicity", "gas_temperature", "v_r"), sorted(q.name for q in gas.iterdir())
        g, own_table = (_lam.read_table(q / "void_profiles_ps_resolved_z0.00.h5") for q in (gas, own))
        assert g["@fields"] == "gas_temperature,gas_metallicity" and g["@gas_temperature_label"] == "gas temperature" and (g["gas_metallicity_median_hi"][g["count"] >= 5] == 0).all()
        assert all(np.array_equal(g[f"profile_{k}"], own_table[f"profile_{k}"]) for k in PROFILES), "--fields moves the density, v_r or single"
        for fields, why in ((["gas_density"], "no gas_density grid"), (["gas"], "cannot take 'gas'")):
            code, text = run(pvp, ["--snaps", "99", "--out", str(gas), "--fields", *fields])
            assert code == 1 and why in text and "failed: [99]" in text, (code, text[-600:])
        # an unreadable snapshot FIRST: counted failed, the next snapshot still profiled, exit 1; a missing one too
        d98 = garbage(98)
        shutil.rmtree(out)
        code, text = run(pvp, ["--snaps", "98", "50"])
        names = sorted(q.name for q in out.iterdir()) if out.is_dir() else []
        assert code == 1 and "snapshot 098:" in text and "failed: [98]" in text, (code, text[-600:])
        assert names == ["void_profiles_ps_resolved_z0.50.h5"] + _figs("void_profiles_ps_resolved_z0.50", *PROFILES), names
        code, text = run(pvp, ["--snaps", "67"])
        assert code == 1 and "failed: [67]" in text, (code, text[-300:])
        shutil.rmtree(d98)
        # ---- plot_void_population: 'lamina population' per snapshot, the other estimator's ONLY at the panel snapshot,
        # the size function's own catalogue (--size-smooth 5 cells) at the panel only (the numbers: py_lamina_population_test)
        made = ("population_evolution{}_counts.png", "population_evolution{}_depth.pdf", "population_distributions{}_r_eff.png",
                "population_abundance{}_cumulative.png", "population_stats{}.npz")
        code, text = run(pop, ["--panel-snaps", "99", "--other-estimator"])
        popdir = pop.FIGURE_ROOT / "SYN"
        files = {q.name for q in popdir.iterdir()} if popdir.is_dir() else set()
        assert code == 0 and {f.format("") for f in made} <= files, (code, files, text[-600:])
        cats = sorted(q.relative_to(data / "SYN").as_posix() for q in (data / "SYN").rglob("*.voids*.h5"))
        assert cats == ["snapdir_050/ps_output.voids_s1.5Mpc_gatenone.h5", "snapdir_099/output.voids_s1.5Mpc_gatenone.h5",
                        "snapdir_099/ps_mw.voids_s1.5Mpc_gatenone.h5", "snapdir_099/ps_output.voids_s1.5Mpc_gatenone.h5",
                        "snapdir_099/ps_output.voids_s5Mpc_gatenone.h5"], cats
        st = npz(popdir / "population_stats.npz")
        parts = ("n_cum", "n_cum_err", "dn_dlnr", "dn_dlnr_err")
        assert {"snaps", "redshift", "box_mpc", "abundance_radii_mpc", "abundance_edges_mpc"} <= set(st), sorted(st)
        for part in parts:
            assert f"abundance_99_{part}" in st and f"abundance_99_other_{part}" in st and f"abundance_50_{part}" not in st, (part, sorted(st))
        assert list(st["snaps"]) == [50, 99] and np.array_equal(st["box_mpc"], [box, box]), (st["snaps"], st["box_mpc"])
        assert float(st["size_function_smooth_cells"]) == 5.0 and "size_function_99_ratio_at_median" in st, sorted(st)

        def lamcat(snap, prefix="ps_output"):
            return _lam.read_catalogue(data / "SYN" / f"snapdir_{snap:03d}" / f"{prefix}.voids_s1.5Mpc_gatenone.h5")
        cat99 = lamcat(99)
        assert list(st["n_resolved"]) == [int(lamcat(50)["well_resolved"].sum()), int(cat99["well_resolved"].sum())]
        assert int(cat99["well_resolved"].sum()) >= 6, cat99["well_resolved"].sum()
        # the abundance from each estimator's own catalogue and the header's box: counted in R_v, the distinct ones
        for tag, c in (("", cat99), ("_other", lamcat(99, "output"))):
            rr = c["r_v_cells"][c["distinct"] & c["well_resolved"]]                      # (cells of 1 Mpc)
            assert rr.size, tag
            above = np.array([(rr > r).sum() for r in st["abundance_radii_mpc"]])
            within, edges = np.histogram(rr, st["abundance_edges_mpc"])
            per_ln = box ** 3 * np.log(edges[1:] / edges[:-1])
            for part, w in zip(parts, (above / box ** 3, np.sqrt(above) / box ** 3, within / per_ln, np.sqrt(within) / per_ln)):
                # same_floats: equal, or within a few ULP on Windows (lamina's C runtime log vs numpy's)
                got = st[f"abundance_99{tag}_{part}"]
                assert same_floats(got, w), (tag, part, got[np.flatnonzero(got != w)[:4]], w[np.flatnonzero(got != w)[:4]])
        # the names: the run above read PS-DTFE's default grids, so its files are untagged and its npz
        # says which grids per snapshot; --keep-overlaps and another estimator write their own, the untagged untouched
        assert list(st["method"]) == ["ps", "ps"] and list(st["prefix"]) == ["ps_output.", "ps_output."], (st["method"], st["prefix"])
        kept = {f.format(""): (popdir / f.format("")).stat().st_mtime_ns for f in made}
        for args, tag in ((["--keep-overlaps"], "_overlaps"), (["--estimator", "dtfe"], "_dtfe")):
            code, text = run(pop, args)
            assert code == 0 and all((popdir / f.format(tag)).is_file() for f in made), (args, code, sorted(q.name for q in popdir.iterdir()), text[-400:])
            assert {f.format(""): (popdir / f.format("")).stat().st_mtime_ns for f in made} == kept, (args, "rewrote the untagged files")
        so, sd = npz(popdir / "population_stats_overlaps.npz"), npz(popdir / "population_stats_dtfe.npz")
        assert not bool(so["abundance_distinct"]) and bool(st["abundance_distinct"]) and list(so["method"]) == ["ps", "ps"], so["abundance_distinct"]
        assert list(sd["method"]) == ["dtfe", "dtfe"] and list(sd["prefix"]) == ["output.", "output."], (sd["method"], sd["prefix"])
        # the frame is the header's (lamina): a header box 1.3x config's is measured in its own box, not refused
        set_box(50, 1.3 * box)
        code, text = run(pop, [])
        st = npz(popdir / "population_stats.npz")
        assert code == 0 and list(st["snaps"]) == [50, 99] and np.allclose(st["box_mpc"], [1.3 * box, box]), (code, st["box_mpc"], text[-600:])
        set_box(50, box)
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        _sys.argv = old_argv
        cli.use_data_root(old_root)
        pvp.OUTPUT_DIR, pop.FIGURE_ROOT = old_out, old_fig
        dict.update(matplotlib.rcParams, old_rc)
        shutil.rmtree(root, ignore_errors=True)


def t_void_crossbox():
    """plot_void_crossbox.py's per-box worker and figure, in process on the synthetic 64^3 ladder (_void_pin_config)"""
    import io as _io, sys as _sys, shutil, tempfile
    from argparse import Namespace
    from contextlib import redirect_stdout
    import matplotlib
    from dtfelib import config
    from dtfelib import cli, lamina, settings
    n, box = 64, 64.0
    here = Path(__file__).resolve().parent.parent / "python"
    _sys.path.insert(0, str(here / "plot"))
    try:
        import plot_void_crossbox as xb
    finally:
        _sys.path.remove(str(here / "plot"))
    root = Path(tempfile.mkdtemp(prefix="dtfe_crossbox_"))
    saved = {}
    old_root, old_rc = cli._data_root_override, dict(matplotlib.rcParams.copy())
    data, out = root / "data", root / "out"
    try:
        _void_pin_config(root, saved, n, box)
        saved["SMOOTHING_SIGMA_MPC"] = config.SMOOTHING_SIGMA_MPC
        config.SMOOTHING_SIGMA_MPC = config.SMOOTHING_SIGMA_CELLS * config.CELL_SIZE
        _void_ladder_snapdir(data, 50, 0.5, 1, ("ps_output",))
        _void_ladder_snapdir(data, 99, 0.0, 2, ("ps_output",))
        sig = settings.smoothing_length_mpc()
        with redirect_stdout(_io.StringIO()):
            res = xb.measure("SYN", "ps", None, data, zs=(0.0, 0.5, 3.0), rv_range_sigma=(0.0, 100.0), points=60,
                             n_boot=20)
        assert list(res["snaps"]) == [50, 99] and np.allclose(res["redshift"], [0.5, 0.0]), (res["snaps"], res["redshift"])
        # the counts and radii of the catalogue that lamina left beside the grids
        for j, s in enumerate((50, 99)):
            found = sorted((data / "SYN" / f"snapdir_{s:03d}").glob("ps_output.voids*.h5"))
            assert len(found) == 1, found
            c = lamina.read_catalogue(found[0])
            res_, rv, counted = c["well_resolved"], c["r_v_cells"], c["distinct"] & c["well_resolved"]           # (cells of 1 Mpc)
            want = {"n_total": len(rv), "n_resolved": res_.sum(), "n_counted": counted.sum(), "n_no_rv": (res_ & np.isnan(rv)).sum(),
                    "n_overlapping": (res_ & np.isfinite(rv) & ~counted).sum()}
            assert {k: res[k][j] for k in want} == want, (s, want)
            assert np.array_equal(xb.r_v_at(res, s), rv[counted]), s
        assert list(res["pz_snap"]) == [99, 50, -1] and res["pz_count"][0] > 0, (res["pz_snap"], res["pz_count"])
        assert list(res["pz_count"][:2]) == list(res["pz_profiled"][:2]), "every profiled void lies in a 0-150 Mpc range"
        assert np.isnan(res["pz_density_mean"][2]).all(), "no snapshot near z = 3: its stack stays empty"
        assert np.isfinite(res["pz_density_mean"][0]).all() and np.isfinite(res["pz_v_r_lo"][0]).all()
        # ---- the figure from the saved .npz files: two 'boxes', a third one missing
        out.mkdir()
        np.savez_compressed(xb.worker_path(out, "SYN", "ps", sig), **res)
        np.savez_compressed(xb.worker_path(out, "SYN2", "ps", sig), **dict(res, sim="SYN2"))
        buf = _io.StringIO()
        with redirect_stdout(buf):
            try:
                xb.main(["--replot", "--sims", "SYN", "SYN2", "SYN3", "--out", str(out), "--smooth-mpc", repr(sig),
                         "--redshifts", "0", "0.5", "3"])
                code = 0
            except SystemExit as e:
                code = e.code
        names = sorted(q.name for q in out.iterdir())
        tag = xb.sigma_tag(sig)
        assert code == 1 and "SYN3: no" in buf.getvalue(), (code, buf.getvalue()[-400:])
        assert all(f in names for z in ("0.00", "0.50") for f in _figs(f"crossbox_SYN+SYN2_ps_{tag}_z{z}", "sizes", "density", "outflow")) \
            and not [f for f in names if "_z3.00_" in f] \
            and set(_figs(f"crossbox_SYN+SYN2_ps_{tag}", "resolved", "number", "radius", "ellipticity", "prolateness")) <= set(names) and f"crossbox_SYN+SYN2_ps_{tag}.txt" in names, names
        assert xb.worker_path(out, "SYN", "ps", sig, "ps_mw").name == f"crossbox_SYN_ps_mw_{tag}.npz", "another prefix has files of its own"
        table = (out / f"crossbox_SYN+SYN2_ps_{tag}.txt").read_text()
        assert table.count("SYN (ps): box 64 Mpc") == 1 and "SYN2 (ps)" in table, table[:300]
        assert "GRF e" in table and "Gaussian field, all minima" in table, table[:600]
        # a file without the shapes draws all but them; one without the densities is refused by name
        plain, old = {k: v for k, v in res.items() if k != "e_med"}, out / "old"
        old.mkdir()
        with redirect_stdout(_io.StringIO()):
            drawn = {Path(f).stem for f in xb.draw([plain, dict(plain, sim="SYN2")], 0.0, Namespace(smooth_mpc=sig, method="ps", prefix=None), old)}
        assert f"crossbox_SYN+SYN2_ps_{tag}_z0.00_sizes" in drawn and not [f for f in drawn if "ellipticity" in f], drawn
        assert not any("GRF e" in line for line in xb.summary_lines([plain]))
        np.savez(old / "stale.npz", **{k: v for k, v in res.items() if k not in ("dn_dlnr", "counted_per_mpc3")})
        try:
            xb.load(old / "stale.npz")
            raise AssertionError("an old .npz was loaded")
        except ValueError as e:
            assert "older version" in str(e) and "measure" in str(e), e
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        cli.use_data_root(old_root)
        dict.update(matplotlib.rcParams, old_rc)
        shutil.rmtree(root, ignore_errors=True)


def t_void_population_unreadable():
    """plot_void_population.py on a ladder of one good synthetic snapshot and one unreadable snapshot file (a garbage
    combined_098.hdf5 beside a grid): the script's own loop branch -- 'snap 98."""
    import io as _io, shutil, sys as _sys, tempfile
    from contextlib import redirect_stdout
    import matplotlib
    from dtfelib import config
    from dtfelib import cli
    matplotlib.use("Agg")                                   # headless, as the plot scripts' test imports leave it
    plot_dir = str(Path(__file__).resolve().parent.parent / "python" / "plot")
    _sys.path.insert(0, plot_dir)
    try:
        import plot_void_population as pop
    finally:
        _sys.path.remove(plot_dir)
    root = Path(tempfile.mkdtemp(prefix="dtfe_voidbad_"))
    saved, old_argv, old_root, old_fig = {}, list(_sys.argv), cli._data_root_override, pop.FIGURE_ROOT
    old_rc = dict(matplotlib.rcParams.copy())
    data = root / "data"
    try:
        _void_pin_config(root, saved)
        pop.FIGURE_ROOT = root / "figures" / "void_population"
        _void_ladder_snapdir(data, 99, 0.0, 2, ("ps_output",))
        d98 = data / "SYN" / "snapdir_098"
        d98.mkdir(parents=True)
        np.ones(8, np.float32).tofile(str(d98 / "ps_output.a_den"))       # a grid: the snapshot FILE is what fails
        (d98 / "combined_098.hdf5").write_bytes(b"garbage" * 20)
        _sys.argv = ["plot_void_population.py", "--sim", "SYN", "--data-root", str(data), "--smooth", "1.5"]
        buf, code = _io.StringIO(), 0
        with redirect_stdout(buf):
            try:
                pop.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
                if isinstance(e.code, str):
                    print(e.code)
            except OSError as e:                            # name the frame that let it through
                import traceback
                where = [fr.name for fr in traceback.extract_tb(e.__traceback__) if "h5py" not in fr.filename]
                raise AssertionError(f"plot_void_population aborted on an unreadable combined_098.hdf5 (raised in {where[-1]}): {e}")
        text = buf.getvalue()
        st = pop.FIGURE_ROOT / "SYN" / "population_stats.npz"
        assert code == 0 and "snapshot 098: left out" in text and "not a readable HDF5 file" in text and st.is_file(), (code, text[-600:])
        with np.load(st) as z:
            assert list(z["snaps"]) == [99], list(z["snaps"])
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        _sys.argv = old_argv
        cli.use_data_root(old_root)
        pop.FIGURE_ROOT = old_fig
        dict.update(matplotlib.rcParams, old_rc)
        shutil.rmtree(root, ignore_errors=True)


def t_pk_script():
    """plot_pk_compare.py in process on a synthetic snapshot: the file is named by what it holds (both estimators,
    one --estimator, a --prefix), a lone estimator gets a note, the snapshot a spectrum is also divided by is each
    estimator's earliest earlier one with a grid of the same size, and plot_pk draws each estimator's own Nyquist pair
    when the grids differ in size (one grey pair when they agree). The spectra are
    'lamina spectrum''s tables (the numbers: tests/py_lamina_spectrum_test.py)."""
    import io as _io, shutil, sys as _sys, tempfile
    from contextlib import redirect_stdout
    from _linear_theory import Linear
    from dtfelib import lamina as _lam
    try:
        _lam.binary()
    except FileNotFoundError as e:
        raise Skip(str(e))
    root = Path(tempfile.mkdtemp(prefix="dtfe_pkrun_"))
    old_argv = list(_sys.argv)
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python" / "plot"))
    try:
        import plot_pk_compare as ppk
        data = root / "data"
        _synthetic_snapdir(data, "SYN", 50, 0.5, n=8, grids=("den",))
        _synthetic_snapdir(data, "SYN", 50, 0.5, n=8, grids=("den",), prefix="output")
        _synthetic_snapdir(data, "SYN", 50, 0.5, n=8, grids=("den",), prefix="ps_mw")
        _synthetic_snapdir(data, "SYN", 99, 0.0, n=8, grids=("den",))                   # PS only
        for prefix in ("ps_output", "output"):                                          # earlier, other grids
            _synthetic_snapdir(data, "SYN", 33, 2.0, n=6, grids=("den",), prefix=prefix)

        def run(args):
            out = root / "out"
            buf = _io.StringIO()
            _sys.argv = ["plot_pk_compare.py", "--sim", "SYN", "--data-root", str(data), "--out", str(out)] + args
            with redirect_stdout(buf):
                try:
                    ppk.main(); code = 0
                except SystemExit as e:
                    code = int(e.code or 0)
            return code, buf.getvalue(), sorted(q.name for q in out.iterdir())

        def made(stem):                         # a snapshot's files: its npz, and the spectrum and its ratio to linear theory
            return [f"{stem}.npz"] + _figs(stem, "ratio", "spectrum")
        labels = {}                             # {figure: its title}
        save = ppk.style.save_figure
        ppk.style.save_figure = lambda fig, path, **kw: (labels.update({Path(path).stem: fig.axes[0].get_title()}), save(fig, path, **kw))[1]
        code, text, names = run(["--snaps", "50", "99"])
        ppk.style.save_figure = save
        # the same-realisation figure: from the earliest earlier snapshot with a grid of its size, 050 here (033 is passed
        # over), which it names; 050 has none before it
        assert code == 0 and names == made("pk_dtfe+ps_z0.50") + sorted(made("pk_ps_z0.00") + _figs("pk_ps_z0.00", "growth")), \
            (code, names, text[-300:])
        assert "power spectrum against snapshot 50 (redshift 0.5)" in labels["pk_ps_z0.00_growth"], labels
        assert "only PS-DTFE grids here" in text and "PS-DTFE: reference snapshot 050" in text and "snapshot 033" not in text, text
        assert text.count("no earlier snapshot with a 8^3 grid") == 2, text
        z = np.load(root / "out" / "pk_ps_z0.00.npz")
        assert int(z["ps_ref_snapshot"]) == 50 and float(z["ps_ref_redshift"]) == 0.5 and "ps_ref_P" in z.files, z.files
        # each estimator its own: the DTFE grid of 99 is as large as 033's, the PS-DTFE one as 050's
        for snap, zs, n, prefix in ((33, 2.0, 6, "output"), (50, 0.5, 8, "ps_output"), (99, 0.0, 6, "output"), (99, 0.0, 8, "ps_output")):
            _synthetic_snapdir(data, "SYN2", snap, zs, n=n, grids=(), extra=(("den", 1),), prefix=prefix)
        ppk.style.save_figure = lambda fig, path, **kw: labels.update(
            {Path(path).stem: (fig.axes[0].get_title(), fig.axes[0].get_legend_handles_labels()[1])})
        code, text, _ = run(["--sim", "SYN2", "--snaps", "99", "--out", str(root / "out2")])
        ppk.style.save_figure = save
        assert code == 0 and "power spectrum against an earlier snapshot" in labels["pk_dtfe+ps_z0.00_growth"][0], (labels, text)
        assert {"DTFE / snapshot 33", "PS-DTFE / snapshot 50"} <= set(labels["pk_dtfe+ps_z0.00_growth"][1]), labels
        z = np.load(root / "out2" / "pk_dtfe+ps_z0.00.npz")
        assert (int(z["dtfe_ref_snapshot"]), int(z["ps_ref_snapshot"])) == (33, 50) and {"dtfe_ref_P", "ps_ref_P"} <= set(z.files)
        z = np.load(root / "out" / "pk_dtfe+ps_z0.50.npz")
        assert list(z["methods"]) == ["dtfe", "ps"] and str(z["prefix"]) == "" and z["dtfe_k"].shape == z["ps_k"].shape
        code, text, names = run(["--snaps", "50", "--estimator", "dtfe"])
        assert code == 0 and "pk_dtfe_z0.50.npz" in names and "pk_dtfe+ps_z0.50.npz" in names, names     # the earlier file untouched
        code, text, names = run(["--snaps", "50", "--prefix", "ps_mw"])
        assert code == 0 and "pk_ps_mw_z0.50_spectrum.png" in names and str(np.load(root / "out" / "pk_ps_mw_z0.50.npz")["prefix"]) == "ps_mw"
        code, text, names = run(["--snaps", "98"])
        assert code == 1 and "failed: [98]" in text, (code, text[-200:])
        code, text, names = run(["--snaps", "99", "--ref-snap", "50"])
        assert code == 0 and "reference snapshot 050" in text, text[-300:]
        # non-default --n-bins / --ref-snap are tagged, the default names untouched: untagged, a rerun with other bins
        # or another reference would write over the default figure and npz
        assert "pk_ps_ref50_z0.00.npz" in names and "pk_ps_z0.00.npz" in names, names
        before = (root / "out" / "pk_ps_z0.00.npz").read_bytes()
        code, text, names = run(["--snaps", "99", "--n-bins", "0", "--ref-snap", "-1"])
        assert code == 0 and "pk_ps_nb0_noref_z0.00.npz" in names and "pk_ps_nb0_noref_z0.00_ratio.png" in names, names
        code, text, names = run(["--snaps", "99", "--n-bins", "12"])
        assert code == 0 and "pk_ps_nb12_z0.00.npz" in names and (root / "out" / "pk_ps_z0.00.npz").read_bytes() == before, names
        code, text, names = run(["--snaps", "99", "--n-bins", "40", "--ref-snap", "0"])           # the defaults spelled out
        assert code == 0 and {q for q in names if q.startswith("pk_ps_") and "_z0.00" in q and "_growth" not in q} == {
            q for tag in ("", "_ref50", "_nb0_noref", "_nb12") for q in made(f"pk_ps{tag}_z0.00")}, names
        # what plot_pk draws (the spectra: lamina's tables of noise grids at z = 0): the grey line at half the Nyquist
        # wavenumber of the coarsest grid, the growth figure only against another redshift with the same bins
        rng = np.random.default_rng(1)

        def noise_spectrum(n, snap, nbins=40):
            d = _synthetic_snapdir(root / "noise", "SYN", snap, 0.0, n=n, grids=())
            (1.0 + 0.1 * rng.normal(size=(n, n, n))).astype(np.float32).tofile(str(d / "ps_output.a_den"))
            return ppk.spectra_of(d, ["ps"], "", nbins)[0]["ps"]
        p32 = noise_spectrum(32, 1)
        p64 = noise_spectrum(64, 2)
        assert p32["P_lo68"].shape == p32["P"].shape and abs(p32["growth"] - 1.0) < 1e-12
        held = {}                               # {figure: its axes}, looked at as the figure is saved
        real_save = ppk.style.save_figure

        def spy(fig, path, **kw):
            held[Path(path).stem.rsplit("_", 1)[1]] = fig.axes[0]
            real_save(fig, path, **kw)

        def draw(ps, name, **kw):
            held.clear()
            ppk.plot_pk(ps, 0.0, "t", root / f"{name}.png", **kw)
            return set(held)

        def upright(ax):
            return [float(ln.get_xdata()[0]) for ln in ax.lines if len(ln.get_xdata()) == 2 and len(set(ln.get_xdata())) == 1]
        ppk.style.save_figure = spy
        try:
            for pair in ({"dtfe": p32, "ps": p64}, {"dtfe": p32, "ps": p32}):
                assert draw(pair, "pair") == {"spectrum", "ratio"} and (root / "pair_spectrum.png").is_file()
                for ax in held.values():
                    assert np.allclose(upright(ax), [p32["k_nyquist"] / 2]) and ax.get_yscale() == "log", upright(ax)
                finest = max(p["k_nyquist"] for p in pair.values())
                assert max(held["spectrum"].lines[0].get_xdata()) >= 1.49 * finest      # the linear curve reaches the larger k_Ny
            assert len(held["ratio"].collections) >= 1                   # the 95% Gaussian band where Delta^2_lin < 1
            # the same realisation: an early spectrum grown linearly divides out (exactly 1 here)
            growth = float(Linear().growth(20.0))
            early = dict(p32, P=p32["P"] * growth ** 2, growth=growth)
            assert draw({"ps": p32}, "ref", ref={"ps": (early, 20.0, 0)}) == {"spectrum", "ratio", "growth"}
            y = next(ln.get_ydata() for ln in held["growth"].lines if len(ln.get_ydata()) > 2)
            assert np.allclose(y[np.isfinite(y)], 1.0), y
            assert draw({"ps": p32}, "noref", ref={"ps": (p32, 0.0, 99)}) == {"spectrum", "ratio"}      # the same redshift
            p16 = dict(noise_spectrum(16, 3, nbins=0), growth=growth)   # other bins: no crash
            assert draw({"ps": noise_spectrum(32, 4, nbins=0)}, "otherbins", ref={"ps": (p16, 20.0, 0)}) == {"spectrum", "ratio"}
            assert not ppk.same_edges(p16["edges"], p32["edges"])
        finally:
            ppk.style.save_figure = real_save
    finally:
        _sys.argv = old_argv
        shutil.rmtree(root, ignore_errors=True)


def t_caustic_fold_exact():
    """The geometric fold flag for any grid: io.caustic_is_fold(mask, streams=, hidden=) = streams > 1 + tol | hidden
    bit 1 | the mask's fold bits, the mask-only form unchanged, the tolerance edge, the union with
    single_stream_mask's complement, the slab path (memmaps, several slabs) equal to one pass, the argument checks."""
    import shutil, tempfile
    from dtfelib import io as dio
    from dtfelib.io import (CAUSTIC_COLLAPSE, CAUSTIC_PARITY_NEG, CAUSTIC_PARITY_POS, FieldSet, STREAM_TOL,
                            caustic_is_fold, single_stream_mask)
    pair = CAUSTIC_PARITY_POS | CAUSTIC_PARITY_NEG
    # cell by cell: streams, hidden, mask -> fold (tolerance edges in float32, as single_stream_mask computes them)
    st = np.array([1.0, 1.0 + 0.5 * STREAM_TOL, 1.0 + 2 * STREAM_TOL, 3.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.5], np.float32)
    hi = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 1.0, 0.0, 0.0], np.float32)
    mk = np.array([CAUSTIC_PARITY_POS, 0, 0, pair, CAUSTIC_PARITY_POS, CAUSTIC_PARITY_POS, pair, CAUSTIC_PARITY_NEG, pair, pair])
    assert list(caustic_is_fold(streams=st, hidden=hi)) == [False, False, True, True, True, False, True, True, False, True]
    assert list(caustic_is_fold(mk, streams=st, hidden=hi)) == [False, False, True, True, True, False, True, True, True, True]
    assert list(caustic_is_fold(mk)) == [False, False, False, True, False, False, True, False, True, True]    # unchanged
    assert list(caustic_is_fold(streams=st)) == [False, False, True, True, False, False, False, False, False, True]
    # every cell that is neither single-stream nor empty is a fold cell, and every fold cell is not single-stream
    rng = np.random.default_rng(3)
    n = 12
    S = rng.choice(np.array([0.0, 1.0, 1.0, 1.0, 1.0004, 1.5, 3.0, 2.0 / 3.0], np.float32), size=(n, n, n))
    H = rng.choice(np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0], np.float32), size=(n, n, n))
    C = rng.choice(np.array([0, CAUSTIC_PARITY_POS | CAUSTIC_COLLAPSE[0], pair | CAUSTIC_COLLAPSE[1]]), size=(n, n, n))
    F = caustic_is_fold(streams=S, hidden=H)
    notsingle = ~single_stream_mask(S, H)
    assert np.array_equal(notsingle, F | (S < 1.0 - STREAM_TOL)) and not (F & single_stream_mask(S, H)).any()
    # the slab path: memmaps, several slabs of an odd size, the same as one pass
    d = Path(tempfile.mkdtemp(prefix="dtfelib_fold_"))
    old_slab = dio._FOLD_SLAB_CELLS
    try:
        for name, arr in (("s", S), ("h", H), ("c", C.astype(np.float32))):
            arr.astype(np.float32).tofile(d / name)
        mm = {k: np.memmap(d / k, dtype=np.float32, mode="r", shape=(n, n, n)) for k in ("s", "h", "c")}
        one = caustic_is_fold(C, streams=S, hidden=H)
        dio._FOLD_SLAB_CELLS = 5 * n * n                              # 3 slabs of 5, 5, 2 planes
        sl = caustic_is_fold(mm["c"], streams=mm["s"], hidden=mm["h"])
        assert sl.dtype == bool and sl.shape == (n, n, n) and np.array_equal(sl, one)
        assert np.array_equal(one, F | caustic_is_fold(C))
        for bad in ((None, None, None), (None, None, H), (C[:-1], S, None), (None, S, H[:, :-1])):
            try:
                caustic_is_fold(bad[0], streams=bad[1], hidden=bad[2])
            except ValueError:
                pass
            else:
                raise AssertionError(f"caustic_is_fold accepted {[None if b is None else np.shape(b) for b in bad]}")
    finally:
        dio._FOLD_SLAB_CELLS = old_slab
        shutil.rmtree(d, ignore_errors=True)
    # FieldSet.fold_mask on a SAMPLE-FLAGGED grid: a wall plane x = 3 that the samples saw (streams 3, fold bits) and a thin
    # one x = 6 they missed (streams 1, hidden bit 1, the mask's det<0 bit absent): the fold is both planes
    root = Path(tempfile.mkdtemp(prefix="dtfelib_foldfs_"))
    try:
        n = 8
        X = np.indices((n, n, n))[0]
        d50 = _synthetic_snapdir(root, "SYN", 50, 0.5, n=n, grids=("den",))
        streams = np.where(X == 3, 3.0, 1.0).astype(np.float32)
        hidden = np.where(X == 6, 1.0, 0.0).astype(np.float32)
        cc = np.full((n, n, n), CAUSTIC_PARITY_POS | CAUSTIC_COLLAPSE[0], np.float32)
        cc[X == 3] = pair | CAUSTIC_COLLAPSE[1]
        old_flag = (X == 3).astype(np.float32)
        np.ones((n, n, n), np.float32).tofile(str(d50 / "ps_output.den"))     # the raw set's grid size (averaged=False)
        for pre in ("ps_output.a_", "ps_output."):                    # the averaged pair and the raw pair
            streams.tofile(str(d50 / f"{pre}streams"))
            hidden.tofile(str(d50 / f"{pre}hidden_streams"))
        cc.tofile(str(d50 / "ps_output.causticClass"))
        old_flag.tofile(str(d50 / "ps_output.caustic"))
        fs = FieldSet(d50, method="ps")
        want = (X == 3) | (X == 6)
        assert np.array_equal(fs.fold_mask(), want) and np.array_equal(FieldSet(d50, method="ps", averaged=False).fold_mask(), want)
        (d50 / "ps_output.a_hidden_streams").unlink()                 # no hidden grid: streams > 1 and the mask's bits only
        assert np.array_equal(fs.fold_mask(), X == 3)
        (d50 / "ps_output.a_streams").unlink()                        # no streams grid: the class mask's parity bits
        assert np.array_equal(fs.fold_mask(), X == 3)
        (d50 / "ps_output.causticClass").unlink()                     # nor a class mask: the 0/1 'caustic' grid
        assert np.array_equal(fs.fold_mask(), X == 3)
        (d50 / "ps_output.caustic").unlink()
        try:
            fs.fold_mask()
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("fold_mask() with no streams, caustic_class or caustic grid did not raise")
        np.ones((n, n, n), np.float32).tofile(str(d50 / "output.a_den"))
        try:
            FieldSet(d50, method="dtfe").fold_mask()
        except ValueError:
            pass
        else:
            raise AssertionError("fold_mask() under method='dtfe' did not raise")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_caustic_crossed_waves():
    """The crossed-waves runs tests/ps_caustic_class_check.sh leaves under the suites."""
    from dtfelib.io import caustic_collapse_max, caustic_is_cusp, caustic_is_fold, caustic_is_swallowtail
    roots = [Path(os.environ["LAMINA_TEST_TMP"])] if os.environ.get("LAMINA_TEST_TMP") else []
    roots += [Path(os.environ.get("TMPDIR") or "/tmp") / "dtfe-tests"]

    def find(name, suffixes):
        return next((r / name for r in roots if all((r / (name + s)).is_file() for s in suffixes)), None)

    def grid(fx, suffix):
        # float32 by default, float64 under tests/precision.sh (LAMINA_TEST_REAL): the cube tells them apart
        raw = Path(str(fx) + suffix).read_bytes()
        for dt in (np.float32, np.float64):
            a = np.frombuffer(raw, dtype=dt) if len(raw) % np.dtype(dt).itemsize == 0 else np.zeros(0)
            g = int(round(a.size ** (1 / 3))) if a.size else 0
            if g and g ** 3 == a.size:
                return a.reshape(g, g, g)
        raise AssertionError(f"{fx}{suffix}: {len(raw)} bytes is no cube of float32 or float64")
    fx = find("pcc_out", (".causticClass", ".den", ".streams", ".hidden_streams", ".caustic"))
    if fx is None:
        raise FileNotFoundError(f"no crossed-waves run pcc_out.{{causticClass,den,streams}} under {', '.join(map(str, roots))} "
                                f"(tests/ps_caustic_class_check.sh writes it)")
    rcc = np.rint(grid(fx, ".causticClass")).astype(np.int32)
    rstr, rhid = grid(fx, ".streams"), grid(fx, ".hidden_streams")
    k, fold = caustic_collapse_max(rcc), caustic_is_fold(rcc)
    # a fold needs a collapsed axis -- but the collapse bits are per SAMPLE and the fold is geometric:
    # a fold cell with no k >= 1 bit is one whose samples all missed the folded tetrahedra, i.e. a hidden-bit cell
    missed = fold & (k < 1)
    assert (missed <= ((np.rint(rhid).astype(np.int32) & 1) != 0)).all(), int(missed.sum())
    # the binary's '.caustic' IS dtfelib's fold, from the class mask alone or from the stream grids
    rfold = grid(fx, ".caustic") == 1
    assert np.array_equal(fold, rfold) and np.array_equal(caustic_is_fold(streams=rstr, hidden=rhid), rfold)
    thin = find("pcj_crw_s", (".causticClass", ".streams", ".hidden_streams"))
    if thin is not None:                # the young crossed waves of check (J): thin folds, k = 0 fold cells exist
        tcc = np.rint(grid(thin, ".causticClass")).astype(np.int32)
        thid = (np.rint(grid(thin, ".hidden_streams")).astype(np.int32) & 1) != 0
        tmiss = caustic_is_fold(tcc) & (caustic_collapse_max(tcc) < 1)
        assert tmiss.sum() > 0 and (tmiss <= thid).all(), (int(tmiss.sum()), int((tmiss & ~thid).sum()))
        assert np.array_equal(caustic_is_fold(streams=grid(thin, ".streams"), hidden=grid(thin, ".hidden_streams")), caustic_is_fold(tcc))
    else:
        print("    (no pcj_crw_s run: the thin-fold part skipped)")
    means = [rstr[k == c].mean() for c in (0, 1, 2) if (k == c).any()]
    assert len(means) >= 2 and all(a < b for a, b in zip(means, means[1:])), means  # more streams with every collapsed axis
    cusps = {}
    for name in ("pcc_out", "pcc_nocusp", "pcc_a4"):           # only the last with --ps-caustic-cusps
        run = find(name, (".causticClass",))
        if run is None:
            print(f"    (no {name} run: its cusp bits not looked at)")
            continue
        cc = np.rint(grid(run, ".causticClass")).astype(np.int32)
        cusps[name] = [int(is_it(cc).sum()) for is_it in (caustic_is_cusp, caustic_is_swallowtail)]
    a4 = cusps.pop("pcc_a4", [1, 2])
    assert min(a4) > 0 and a4[0] != a4[1] and not any(sum(v) for v in cusps.values()), (a4, cusps)


def t_caustic_skeleton_script():
    """plot_caustic_skeleton.py: its text says '--' and why for the cusp / swallowtail rows of a grid without
    bit 7/8 (only those rows), percentages when it has them, mass apart from volume."""
    import io as _io, json, shutil, sys as _sys, tempfile
    from contextlib import redirect_stdout
    import matplotlib
    from dtfelib import config
    from dtfelib.io import CAUSTIC_PARITY_POS, CAUSTIC_PARITY_NEG, CAUSTIC_COLLAPSE, CAUSTIC_CUSP, CAUSTIC_DEGENERATE
    root = Path(tempfile.mkdtemp(prefix="dtfe_skelrun_"))
    plot_dir = str(Path(__file__).resolve().parent.parent / "python" / "plot")
    old_cfg = (config.LOCAL_FIGURES_ROOT, config.CACHE_DIR)
    old_argv, old_path = list(_sys.argv), list(_sys.path)
    pcs = saved = None
    try:
        if plot_dir not in _sys.path:
            _sys.path.insert(0, plot_dir)
        import plot_caustic_skeleton as pcs                 # BEFORE config is patched: OUTPUT_DIR is set at import
        saved = (pcs.OUTPUT_DIR, pcs.style)
        config.LOCAL_FIGURES_ROOT, config.CACHE_DIR = str(root / "local"), root / "cache"
        pcs.OUTPUT_DIR = root / "default_out"               # never the repo's figures/ (a run without --out lands here)
        with matplotlib.rc_context():                       # main() calls style.apply(): rcParams back afterwards
            n = 8
            X, Y, Z = np.indices((n, n, n))
            fold = CAUSTIC_PARITY_POS | CAUSTIC_PARITY_NEG
            cc = np.full((n, n, n), CAUSTIC_COLLAPSE[0] | CAUSTIC_PARITY_POS, np.int32)
            cc[X == 2] |= CAUSTIC_COLLAPSE[1] | fold                                  # a wall at x = 2 ...
            cc[(X == 2) & (Y == 4)] |= CAUSTIC_COLLAPSE[2]                            # ... with a filament in it
            # main(), in process: a snapshot with the grid (z = 0.5), one with no caustic_class (99), none at all (97)
            data = root / "data"
            d50 = _synthetic_snapdir(data, "SYN", 50, 0.5, n=n, grids=("den",))
            ccr = cc.copy()                                    # two node cells, edge neighbours: 1 node under 26, 2 under 6
            ccr[2, 4, 1] |= CAUSTIC_COLLAPSE[3]
            ccr[2, 5, 2] |= CAUSTIC_COLLAPSE[3]
            ccr.astype(np.float32).tofile(str(d50 / "ps_output.causticClass"))     # written once: no 'a_' (io._NO_AVG_VARIANT)
            _synthetic_snapdir(data, "SYN", 99, 0.0, n=n, grids=("den",))

            def run(args, fresh=True):
                out = root / "out"
                if fresh:
                    shutil.rmtree(out, ignore_errors=True)
                buf = _io.StringIO()
                _sys.argv = ["plot_caustic_skeleton.py", "--sim", "SYN", "--data-root", str(data), "--out", str(out)] + args
                with redirect_stdout(buf):
                    try:
                        pcs.main(); code = 0
                    except SystemExit as e:
                        code = int(e.code or 0)
                return code, buf.getvalue(), sorted(q.name for q in out.iterdir()) if out.is_dir() else []

            def strict(path):                   # the JSON standard: a bare NaN / Infinity is an error, not a number
                def no_constant(c):
                    raise ValueError(f"bare {c} in {path.name}")
                return json.loads(path.read_text(), parse_constant=no_constant)
            def files(tag=""):                  # a set's files; a non-default option tags them
                stem = f"caustic_skeleton_z0.50{tag}"
                return [f"{stem}.json", f"{stem}.txt"] + _figs(stem, "components", "map")
            base = files()
            code, text, names = run(["--snaps", "50"])
            assert code == 0 and names == base, (code, names, text[-600:])
            j = strict(root / "out" / "caustic_skeleton_z0.50.json")
            assert j["cusp_bits_present"] is False and j["snapshot"] == 50 and j["redshift"] == 0.5 and j["prefix"] == "ps_output.", j
            assert j["sim"] == "SYN" and j["connectivity"] == 26 and j["components"]["node"]["n"] == 1, j
            assert abs(sum(e["volume"] for e in j["fractions"]["exclusive"].values()) - 1.0) < 1e-12 and j["components"]["sheet"]["n"] == 1
            assert "voids" not in j and "voids_error" not in j
            t = (root / "out" / "caustic_skeleton_z0.50.txt").read_text()
            assert "no bit 7/8 in this grid" in t and any(ln.split()[:3] == ["cusp", "--", "--"] for ln in t.splitlines()), t
            assert not (root / "default_out").exists()                                         # --out: its folder only
            # no bit 7/8 -> '--' cusp / swallowtail rows and the caveat, not 0.000%, the umbilic row still a number; with a
            # cusp bit, percentages. The wall at density 2 (576 in all) parts mass from volume
            ccu = cc.copy()
            ccu[2, 1, 1] |= CAUSTIC_DEGENERATE                                       # one umbilic cell, in the wall
            cc2 = ccu.copy()
            cc2[5, 5, 5] |= CAUSTIC_CUSP
            rows = []
            for snap, z, bits in ((67, 0.4, ccu), (84, 0.2, cc2)):
                d = _synthetic_snapdir(data, "SYN", snap, z, n=n, grids=())
                bits.astype(np.float32).tofile(str(d / "ps_output.causticClass"))
                np.where(X == 2, 2.0, 1.0).astype(np.float32).tofile(str(d / "ps_output.a_den"))
                code, text, names = run(["--snaps", str(snap)])
                t = (root / "out" / f"caustic_skeleton_z{z:.2f}.txt").read_text()
                assert code == 0 and ("no bit 7/8 in this grid" in t) == (snap == 67), (code, t)
                rows.append({ln.split()[0]: ln.split()[1:3] for ln in t.splitlines() if ln.strip()})
            assert rows[0]["cusp"] == rows[0]["swallowtail"] == ["--", "--"], rows[0]
            assert rows[1]["cusp"] == ["0.195%", "0.174%"] and rows[1]["swallowtail"] == ["0.000%", "0.000%"], rows[1]
            for r in rows:                                                          # 1 / 512, 2 / 576; 64 / 512, 128 / 576; 56, 112
                assert (r["umbilic"], r["fold"], r["k=1"]) == (["0.195%", "0.347%"], ["12.500%", "22.222%"], ["10.938%", "19.444%"]), r
            code, text, names = run(["--snaps", "50", "--connectivity", "6"])                   # reaches the components
            assert names == files("_c6"), names                                                 # its own files: '_c6'
            j = strict(root / "out" / "caustic_skeleton_z0.50_c6.json")
            assert code == 0 and j["connectivity"] == 6 and j["components"]["node"]["n"] == 2 and "connectivity 6" in text, (code, j["components"])
            code, text, names = run(["--snaps", "50", "99", "97"])
            assert code == 1 and names == base and "failed: [99, 97]" in text, (code, names, text[-600:])
            assert "no caustic_class grid" in text, text[-600:]
            # --per-void: lamina builds the catalogue of the (flat) density: no void, every median undefined (None, strict
            # JSON), the null skipped; the set's own tag and _voids.npz. The numbers: tests/py_lamina_skeleton_test.py
            code, text, names = run(["--snaps", "50", "--per-void", "--radius", "r_eff", "--keep-overlaps", "--cutout", "2"])
            tag = "_reff_overlaps_cut2"
            assert code == 0 and names == sorted(files(tag) + [f"caustic_skeleton_z0.50{tag}_voids.npz"]), (code, names, text[-600:])
            j = strict(root / "out" / f"caustic_skeleton_z0.50{tag}.json")
            v = j["voids"]
            assert (v["n"], v["fold_shell_median"], v["dist_reff_median"], v["radius"], v["shells"], v["distinct"]) == \
                (0, None, None, "r_eff", [1.0, 1.1, 1.2, 1.3], False) and "null" not in j and "voids_error" not in j, j
            with np.load(root / "out" / f"caustic_skeleton_z0.50{tag}_voids.npz") as zv:
                assert sorted(zv.files) == ["bounded", "dist_cells", "dist_reff", "fold", "index", "r_eff_cells", "radius", "sheet",
                                            "shells"] and len(zv["index"]) == 0, zv.files
            assert not (root / "default_out").exists()

            # the names. The default --per-void set is untagged; a plain run into the same folder rewrites the three
            # files and removes that set's _voids.npz (an earlier run's, not this one's); other shells are '_shells...'
            code, text, names = run(["--snaps", "50", "--per-void"])
            assert code == 0 and names == sorted(base + ["caustic_skeleton_z0.50_voids.npz"]), (code, names, text[-600:])
            assert strict(root / "out" / "caustic_skeleton_z0.50.json")["voids"]["n"] == 0
            code, text, names = run(["--snaps", "50"], fresh=False)
            assert code == 0 and names == base, (code, names, text[-400:])
            code, text, names = run(["--snaps", "50", "--per-void", "--shells", "0.8,1.0,1.2"])
            assert code == 0 and names == sorted(files("_shells0.8-1-1.2") + ["caustic_skeleton_z0.50_shells0.8-1-1.2_voids.npz"]), names
            # the table says 'distinct' when the run applied it, whatever the radius (following the radius would call r_v
            # 'distinct' even under --keep-overlaps, a distinct r_eff run not)
            for args, tag, distinct in ((["--radius", "r_eff"], "_reff", True), (["--keep-overlaps"], "_overlaps", False)):
                code, text, names = run(["--snaps", "50", "--per-void"] + args)
                assert code == 0 and strict(root / "out" / f"caustic_skeleton_z0.50{tag}.json")["voids"]["distinct"] is distinct, (args, text[-300:])
    finally:
        if saved is not None:
            pcs.OUTPUT_DIR, pcs.style = saved
        config.LOCAL_FIGURES_ROOT, config.CACHE_DIR = old_cfg
        _sys.argv = old_argv
        _sys.path[:] = old_path
        shutil.rmtree(root, ignore_errors=True)


def _synthetic_snapdir(root, sim, snap, z, n=8, grids=("streams", "hidden_streams", "den"), prefix="ps_output",
                       extra=()):
    """A flat-layout snapshot folder with a minimal combined_NNN.hdf5 header (box 100 Mpc, redshift z) and constant-
    ish n^3 float32 grids: streams 1 except a multi-stream plane, no hidden bits."""
    import h5py
    d = Path(root) / sim / f"snapdir_{snap:03d}"
    d.mkdir(parents=True, exist_ok=True)
    with h5py.File(d / f"combined_{snap:03d}.hdf5", "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = 100000.0, float(z), 0.6774, 1
        h["NumPart_ThisFile"], h["MassTable"] = np.array([0, n ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
    idx = np.indices((n, n, n))[0]
    data = {"streams": np.where(idx == n - 1, 3.0, 1.0).astype(np.float32), "hidden_streams": np.zeros((n, n, n), np.float32),
            "den": np.ones((n, n, n), np.float32)}
    for g in grids:
        data[g].tofile(str(d / f"{prefix}.a_{g}"))
    rng = np.random.default_rng(11)
    for suffix, ncomp in extra:
        arr = rng.uniform(0.1, 2.0, size=(n, n, n, ncomp) if ncomp > 1 else (n, n, n)).astype(np.float32)
        if suffix == "velDiv":
            arr -= 1.0                                      # signed fields
        arr.tofile(str(d / f"{prefix}.a_{suffix}"))
    return d


def t_compute_missing_data():
    """analyze.py compute on a series with a missing snapdir and an unreadable snapshot file: both counted failed, the
    loop goes on, nothing recorded, exit 1."""
    import io as _io, shutil, tempfile
    from contextlib import redirect_stdout
    from dtfelib import config
    from dtfelib import cli
    from dtfelib.cli import use_data_root
    import analyze
    root = Path(tempfile.mkdtemp(prefix="dtfe_compute_"))
    old_cache, old_root = config.CACHE_DIR, cli._data_root_override
    config.CACHE_DIR = root / "cache"
    use_data_root(root / "data")
    try:
        d = root / "data" / config.SIMULATION / "snapdir_099"
        d.mkdir(parents=True)
        np.ones(8 ** 3, np.float32).tofile(str(d / "output.a_den"))
        (d / "combined_099.hdf5").write_bytes(b"garbage" * 20)                 # unreadable: lamina says why
        buf = _io.StringIO()
        with redirect_stdout(buf):
            try:
                analyze.compute(["050", "099"])
                code = 0
            except SystemExit as e:
                code = int(e.code or 0)
        text = buf.getvalue()
        assert code == 1, text[-500:]
        lines = text.splitlines()

        def own_line(snap):                                                 # the line under 'snapshot NNN (z=...)'
            heads = [i for i, l in enumerate(lines) if l.startswith(f"snapshot {snap} ")]
            assert len(heads) == 1 and heads[0] + 1 < len(lines), (snap, text[-800:])
            return lines[heads[0] + 1]
        l050 = own_line("050")
        assert l050.startswith("    data missing, skipped:") and "snapshot directory not found" in l050, l050
        fail99 = [l for l in lines if l.startswith("    FAILED:")]
        assert len(fail99) == 1 and "not a readable HDF5 file" in fail99[0], text[-800:]   # lamina opened the garbage header
        assert "Failed snapshots: 050, 099" in text and "Nothing computed" in text, text[-400:]
        assert not list((root / "cache").rglob("global_limits_*.json"))
    finally:
        config.CACHE_DIR = old_cache
        cli._data_root_override = old_root
        shutil.rmtree(root, ignore_errors=True)


def t_redshifts_past_today():
    """Redshifts below 0 in the figures: ticks on the colour bar of more than five snapshots and on the axis of more than
    seven, labels by_redshift's few lines and plot_zoom's titles have as they are, never '-0.00'."""
    import shutil, sys as _sys, tempfile
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from dtfelib import config
    from dtfelib import figures as style
    minus = "\N{MINUS SIGN}"
    out = Path(tempfile.mkdtemp(prefix="dtfe_future_"))
    old_cfg, old_save = config.LOCAL_FIGURES_ROOT, style.save_figure
    plot_dir = str(Path(__file__).resolve().parent.parent / "python" / "plot")
    _sys.path.insert(0, plot_dir)
    try:
        assert [style.at_redshift(z) for z in (-1e-9, 0, -0.5, 0.504, None)] == ["redshift 0.00", "redshift 0.00", "redshift -0.50", "redshift 0.50", ""]
        with mpl.rc_context():
            for zs, want in (((1, 0.5, 0, -0.33, -0.5, -0.8), [-0.8, -0.67, -0.5, -0.33, -0.2, 0, 0.2, 0.5, 1]),
                             ((-1 / 3, 0, 0.25, 0.5, 1, 2), [-0.33, -0.2, 0, 0.2, 0.5, 1, 2]),
                             ((0, 0.5, 1, 2, 5, 10), [0, 0.2, 0.5, 1, 2, 3, 5, 10])):
                fig, ax = plt.subplots()
                colours = style.by_redshift(ax, zs)
                bar = fig.axes[1]
                fig.canvas.draw()
                labels = [t.get_text() for t in bar.get_yticklabels()]
                assert labels == [f"{z:g}".replace("-", minus) for z in want], (zs, labels)
                assert np.allclose(bar.get_yticks(), np.log10(1 + np.array(want))) and len(colours) == len(zs)
                plt.close(fig)
            for zs, want in (((2, 1.5, 1, 0.75, 0.5, 0.25, 0, -0.33, -0.5, -0.8), "-0.8 -0.67 -0.5 -0.2 0 0.5 1 2"),
                             ((1, 0.75, 0.5, 0.25, 0.1, -1e-9, -0.2, -0.333), "-0.33 -0.2 0 0.2 0.5 1"),
                             ((5, 1, -1e-9, -0.5), "-0.5 0 1 5"), ((0, 0.01, 0.5), "0 0.5"), ((0, 0.5, 1, 2), "0 0.5 1 2")):
                fig, ax = plt.subplots()
                style.redshift_axis(ax, zs)
                labels = [t.get_text() for t in ax.get_xticklabels()]
                assert labels == want.replace("-", minus).split(), (zs, labels)
                assert np.allclose(ax.get_xticks(), [1 + float(v) for v in want.split()])
                plt.close(fig)
            import plot_zoom
            config.LOCAL_FIGURES_ROOT, titles = str(out), []
            style.save_figure = lambda fig, *a, **kw: titles.append(fig.axes[0].get_title())
            halo = {"m200c_msun": 1e14, "r200c_mpc_h": 1.0,
                    "profile": {"particles": [50, 60, 70], "r_over_r200c": [0.1, 0.3, 1.0], "density_over_critical": [900.0, 300.0, 100.0]}}
            zoom = {"cosmology": {"h": 0.7}, "refine": 4, "window": {"mpc_h": [0, 4] * 3}, "code": "tree", "ps_dtfe": "--input 105 --periodic"}
            old_map, plot_zoom.column_density = plot_zoom.column_density, lambda *a: (np.random.default_rng(1).lognormal(size=(8, 8)), (-2, 2, -2, 2))
            try:
                for z, want in ((-0.5, "redshift -0.50"), (-1e-9, "redshift 0.00"), (0.5, "redshift 0.50")):
                    titles.clear()
                    report = {"zoom": halo, "redshift": z, "snapshot": "snapshot_001.hdf5"}
                    plot_zoom.draw(zoom, report, out)
                    plot_zoom.draw_maps(out, zoom, report, False, 8, out)
                    plt.close("all")
                    assert len(titles) >= 2 and all(t.endswith(want) for t in titles), titles
            finally:
                plot_zoom.column_density = old_map
    finally:
        config.LOCAL_FIGURES_ROOT, style.save_figure = old_cfg, old_save
        _sys.path.remove(plot_dir)
        shutil.rmtree(out, ignore_errors=True)


def t_slice_maps():
    """Figures' slice-map helpers -- the fixed density range wins, a symmetric norm, the stream rule, an empty log
    slice skipped, one title line unless config.SHOW_TITLES is off, a map as Explore draws it (the log10 of the
    values on a plain bar) -- and the two map scripts run in process on a synthetic snapshot, one map per file."""
    import io as _io, shutil, sys as _sys, tempfile
    from contextlib import redirect_stdout
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    from dtfelib import config
    from dtfelib import figures as style
    root = Path(tempfile.mkdtemp(prefix="dtfe_maps_"))
    old_cfg = (config.LOCAL_FIGURES_ROOT, config.CACHE_DIR, config.SHOW_TITLES)
    old_argv, old_save = list(_sys.argv), style.save_figure
    plot_dir = str(Path(__file__).resolve().parent.parent / "python" / "plot")
    _sys.path.insert(0, plot_dir)
    try:
        with mpl.rc_context():                  # the scripts' style.apply() (at import, in main) must not outlive the test
            import plot_DTFE, plot_PS_DTFE
            from dtfelib import fieldmaps
            out = root / "out"
            config.LOCAL_FIGURES_ROOT, config.CACHE_DIR = str(out), root / "cache"
            rng = np.random.default_rng(4)
            dens = rng.lognormal(0.0, 1.0, size=(16, 16)).astype(np.float32)
            assert style.slice_map(dens, 100.0, 2, "density", root / "den.png", norm=style.norm_log_range(dens, config.DENSITY_MAP_RANGE),
                                   redshift=0.5, run="SYN") == "den" and (root / "den.png").is_file() and (root / "den.pdf").is_file()
            fig, ax = style.map_figure()                                        # a fine map: two pixels a cell, a coarse one the usual dpi
            assert style.map_dpi(ax, 16) == config.DPI and abs(style.map_dpi(ax, 2048) * ax.get_position().width * 7 - 4096) < 1e-6
            plt.close(fig)
            fig, ax = style.line_figure()                                   # a legend with a title is still there when the figure is finished
            for k in (1, 2):
                style.line(ax, [0, 1], [0, k], label=str(k))
            style.legend(ax, title="size")
            style.finish(fig, ax, root / "legend.png", "legend")
            assert ax.get_legend().get_title().get_text() == "size" and len(ax.get_legend().get_texts()) == 2
            own = style.norm_log_range(dens)                                    # no fixed range: the slice's own
            assert own.vmin == max(float(dens.min()), 1e-6) and own.vmax == float(dens.max())
            assert style.norm_log_range(np.zeros((4, 4))) is None and style.norm_log_range(np.zeros((4, 4)), (0.1, 10.0)).vmin == 0.1
            n_lim = style.norm_log_range(dens, (None, 1e4))
            assert n_lim.vmin == own.vmin and n_lim.vmax == 1e4
            div = rng.normal(size=(16, 16)) - 2.0
            sym = style.norm_symmetric(div)
            assert sym.vmin == -sym.vmax < 0
            assert style.norm_streams(np.zeros((4, 4))) is None
            single = style.norm_streams(np.ones((4, 4), np.float32))
            assert type(single) is mcolors.Normalize and (single.vmin, single.vmax) == (0.0, 1.0)
            multi = style.norm_streams(np.array([[1.0, 7.0], [1.0, 1.0]], np.float32))
            assert isinstance(multi, mcolors.LogNorm) and (multi.vmin, multi.vmax) == (0.5, 7.0) and style.norm_streams(np.full((2, 2), 1.5)).vmax == 2.0
            # one title line, the empty parts left out; none with SHOW_TITLES off
            for on, want in ((True, "density · redshift 0.50"), (False, "")):
                config.SHOW_TITLES = on
                fig, ax = plt.subplots()
                style.title(ax, "density", "", style.at_redshift(0.5))
                assert ax.get_title() == want, ax.get_title()
                plt.close(fig)
            config.SHOW_TITLES = True
            # the two scripts, in process, on a synthetic snapshot: 12 and 24 maps, each a PNG and a PDF
            n, z = 8, 0.5
            data = root / "data"
            extra = (("vel", 3), ("velDiv", 1), ("velShear", 5), ("velDisp", 1), ("velDispTensor", 6))
            snapdir = _synthetic_snapdir(data, "SYN", 50, z, n=n, extra=extra)
            _synthetic_snapdir(data, "SYN", 50, z, n=n, prefix="output", grids=("den",), extra=(("vel", 3), ("velDiv", 1), ("velShear", 5)))
            i, j, k = np.indices((n, n, n))
            den_dtfe = (1.0 + 0.1 * i + 0.01 * j + 0.001 * k).astype(np.float32)   # a different slope per axis; cell 0 = 1: the 'mean' convention
            den_dtfe.tofile(str(snapdir / "output.a_den"))
            den_ps = (1.0 + 0.2 * i + 0.03 * j + 0.004 * k).astype(np.float32)     # other slopes: a script reading the wrong grid shows
            den_ps.tofile(str(snapdir / "ps_output.a_den"))
            seen = []

            def spy(fig, path, **kw):                                       # what the map looks like at save time
                if not fig.axes[0].images:                                  # the velocity arrows (py_lamina_slices_test)
                    return old_save(fig, path, **kw)
                ax, bar = fig.axes
                im = ax.images[0]
                seen.append(dict(path=str(Path(path).relative_to(out)), size=tuple(float(v) for v in fig.get_size_inches()),
                                 title=ax.get_title(), label=bar.get_ylabel(), data=np.array(np.ma.getdata(im.get_array())),
                                 cmap=im.get_cmap().name, clim=im.get_clim(), axes=(ax.get_xlabel(), ax.get_ylabel())))
                old_save(fig, path, **kw)
            style.save_figure = spy
            for mod, argv in ((plot_DTFE, ["--sim", "SYN", "--data-root", str(data), "--snaps", "50"]),
                              (plot_PS_DTFE, ["--sim", "SYN", "--data-root", str(data), "--snap", "50", "--ps-gradient", "stored", "--maps", *fieldmaps.MAPS])):
                _sys.argv = [mod.__name__ + ".py"] + argv
                buf = _io.StringIO()
                with redirect_stdout(buf):
                    try:
                        mod.main(); code = 0
                    except SystemExit as e:
                        code = int(e.code or 0)
                assert code == 0 and "Error" not in buf.getvalue(), (mod.__name__, code, buf.getvalue()[-500:])
            style.save_figure = old_save
            files = sorted(str(q.relative_to(out)) for q in out.rglob("*") if q.is_file() and q.name != ".drawn.json")
            maps = [f for f in files if f.endswith("_z0.50.png")]
            assert len(maps) == 36 and files == sorted(maps + [f[:-3] + "pdf" for f in maps]), files
            assert sum(f.startswith("SYN/dtfe/slices/snapshot_050_z0.50/") for f in maps) == 12 and \
                sum(f.startswith("SYN/ps/slices/snapshot_050_z0.50/") for f in maps) == 24, maps

            # ---- what the spy saw: one record per figure
            def kind(rel):                                                  # 'dtfe:density', 'ps:velDisp', ...
                return rel.split("/")[1] + ":" + Path(rel).name.split(f"_{Path(rel).parent.name}")[0]
            assert sorted(s["path"] for s in seen) == [f for f in maps if not kind(f).endswith(":velocity")], [s["path"] for s in seen]
            plane_of = {config.SLICE_PLANES[d]['name']: d for d in config.SLICE_PLANES}

            def mid(field, d):                                              # the mid-plane, as imshow wants it (rows vertical)
                return np.take(field, field.shape[d] // 2, axis=d).T

            def grid(prefix, suffix, ncomp=1, exp=None):                    # the grid on disk, in FieldSet's units (a^exp: u-units -> km/s)
                g = np.fromfile(str(snapdir / f"{prefix}.a_{suffix}"), np.float32).reshape((n, n, n) + ((ncomp,) if ncomp > 1 else ()))
                return g * np.float32((1.0 / (1.0 + z)) ** exp) if exp else g
            div_dtfe = grid("output", "velDiv", 1, 0.5)
            div_ps = grid("ps_output", "velDiv", 1, 0.5)

            def magnitude(sh):                                              # xx xy xz yy yz, zz = -(xx + yy): traceless
                sxx, sxy, sxz, syy, syz = (sh[..., c] for c in range(5))
                szz = -(sxx + syy)
                return np.sqrt(sxx ** 2 + syy ** 2 + szz ** 2 + 2 * (sxy ** 2 + sxz ** 2 + syz ** 2))
            shear_mag, shear_ps = magnitude(grid("output", "velShear", 5, 0.5)), magnitude(grid("ps_output", "velShear", 5, 0.5))
            vdisp = grid("ps_output", "velDisp", 1, 1.0)                    # a variance: a^1
            t6 = grid("ps_output", "velDispTensor", 6, 1.0)
            txx, txy, txz, tyy, tyz, tzz = (t6[..., c] for c in range(6))
            vdisp_mag = np.sqrt(txx ** 2 + tyy ** 2 + tzz ** 2 + 2 * (txy ** 2 + txz ** 2 + tyz ** 2))
            vmag = np.sqrt((grid("ps_output", "vel", 3, 0.5) ** 2).sum(axis=-1))
            streams = np.where(np.indices((n, n, n))[0] == n - 1, 3.0, 1.0).astype(np.float32)
            # per kind: the grid, the name on the bar and in the title, the colours
            expect = {"dtfe:density": (den_dtfe, "density"), "dtfe:divergence": (div_dtfe, "divergence"), "dtfe:shear": (shear_mag, "shear"),
                      "ps:density": (den_ps, "density"), "ps:streams": (streams, "streams"), "ps:dispersion": (vdisp, "dispersion"),
                      "ps:dispersion_tensor": (vdisp_mag, "dispersion_tensor"), "ps:speed": (vmag, "speed"),
                      "ps:divergence_stored": (div_ps, "divergence"), "ps:shear_stored": (shear_ps, "shear")}
            assert {kind(s["path"]) for s in seen} == set(expect), {kind(s["path"]) for s in seen}
            for s in seen:
                kd, rel = kind(s["path"]), s["path"]
                d = plane_of[Path(rel).parent.name]
                values, field = mid(expect[kd][0], d), expect[kd][1]
                name = style.MAP_LABELS[field]
                assert s["size"] == style.MAP and s["cmap"] == style.MAP_CMAPS.get(field, "viridis"), (rel, s["size"], s["cmap"])
                assert s["axes"] == tuple(f"{a} [Mpc]" for a in config.SLICE_PLANES[d]["axis_labels"]), (rel, s["axes"])
                assert s["title"].startswith(name.split(" [")[0] + " · ") and s["title"].endswith(" · redshift 0.50"), (rel, s["title"])
                lo, hi = s["clim"]
                if field == "divergence":                                   # linear, centred on 0 (white = no divergence), 2% of |div| left out
                    m = float(np.percentile(np.abs(values), 98))
                    assert s["label"] == name and lo == -hi and abs(hi - m) <= 1e-6 * m, (rel, s["label"], lo, hi, m)
                    shown = values
                else:                                                       # the log10 of the values: the density's fixed range, the
                    pos = values[values > 0]                                # streams' rule, else the 1st percentile (shear: 0.5% left out each end) to the maximum
                    want = {"density": config.DENSITY_MAP_RANGE, "streams": (0.5, max(float(values.max()), 2.0)),
                            "shear": tuple(np.percentile(pos, config.PERCENTILE_CLIP))}.get(field, (float(np.percentile(pos, 1)), float(pos.max())))
                    if field == "streams" and values.max() <= 1.0:
                        assert (s["label"], lo, hi) == (name, 0.0, 1.0), (rel, s["label"], lo, hi)
                        shown = values
                    else:
                        assert s["label"] == f"log₁₀ {name}" and np.allclose((lo, hi), np.log10(want), rtol=0, atol=1e-6), (rel, s["label"], lo, hi, want)
                        shown = np.log10(np.maximum(values, want[0]))        # nothing below the range: an empty cell has its darkest colour
                assert s["data"].shape == shown.shape and np.allclose(s["data"], shown, rtol=1e-5, atol=1e-6), (rel, s["data"][:2], shown[:2])
            # an empty slice is skipped with a note, not drawn (nor crashed on)
            zeros, empty = np.zeros((n, n), np.float32), root / "out" / "empty"
            buf = _io.StringIO()
            with redirect_stdout(buf):
                fieldmaps.plot_shear(zeros, 2, 100.0, z, empty / "shear.png")
                fieldmaps.plot_density(zeros, 2, 100.0, z, empty / "density.png")
                fieldmaps.plot_streams(zeros, 2, 100.0, z, empty / "streams.png")
            text = buf.getvalue()
            assert "shear: nothing above 0 here, no map" in text, text
            assert "density: nothing above 0 here, no map" in text and "stream count: nothing above 0 here, no map" in text and not empty.exists(), text
    finally:
        style.save_figure = old_save
        config.LOCAL_FIGURES_ROOT, config.CACHE_DIR, config.SHOW_TITLES = old_cfg
        _sys.argv = old_argv
        if plot_dir in _sys.path:
            _sys.path.remove(plot_dir)
        shutil.rmtree(root, ignore_errors=True)


_POINTEVAL_DRIVER = r'''
import json, runpy, sys
from pathlib import Path
py, script, figroot, argv = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sys.path[:0] = [py, str(Path(script).parent)]
from dtfelib import config
config.LOCAL_FIGURES_ROOT = figroot                    # plot_PS_DTFE reads FIGURE_ROOT at import: patch first
import matplotlib as mpl
from matplotlib.figure import Figure
KEYS = ("font.family", "mathtext.fontset", "font.size", "axes.labelsize", "axes.titlesize", "xtick.labelsize",
        "ytick.labelsize", "axes.linewidth", "savefig.bbox")
seen, _savefig = [], Figure.savefig
def savefig(self, fname, *a, **k):                     # the look at save time: rcParams + what the title was made with
    if k.get("format") != "png":                       # (the PDF beside it)
        return _savefig(self, fname, *a, **k)
    ax = self.axes[0]
    part = Path(fname)                                 # ('.<name>.<pid>', renamed once whole)
    seen.append({"path": str(part.with_name(part.name[1:].rsplit(".", 1)[0])), "rc": {key: str(mpl.rcParams[key]) for key in KEYS},
                 "title_family": list(ax.title.get_fontfamily()),
                 "math": ax.xaxis.label.get_fontproperties().get_math_fontfamily()})
    return _savefig(self, fname, *a, **k)
Figure.savefig = savefig
sys.argv = [script] + argv
code = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
print("SPY " + json.dumps({"code": code, "seen": seen}))
'''


def t_pointeval_style():
    """A point-evaluated map has ONE look whichever writer made it -- plot_PS_DTFE.py --pointeval-only,
    plot_PS_DTFE.py without --maps (which draws them before its grid maps) or
    plot_pointeval.py -- and all three write it to the same path under the figures root."""
    import json, os, shutil, subprocess, sys as _sys, tempfile
    import matplotlib.image as mimg
    root = Path(tempfile.mkdtemp(prefix="dtfe_ptsstyle_"))
    repo = Path(__file__).resolve().parent.parent
    py, plot = repo / "python", repo / "python" / "plot"
    try:
        data = root / "data"
        d = _synthetic_snapdir(data, "SYN", 50, 0.5, grids=("den",))       # density only: the full run draws 3 grid maps, fast
        nu = nv = 16
        rng = np.random.default_rng(29)
        rng.lognormal(0.0, 1.0, size=(1, nv, nu)).astype(np.float64).tofile(str(d / "ps_output.pts_den"))
        np.where(rng.uniform(size=(1, nv, nu)) < 0.2, 3, 1).astype(np.int32).tofile(str(d / "ps_output.pts_streams"))
        (data / "SYN" / "pointeval_plane_16_z.json").write_text(json.dumps(
            {"axis": "z", "u_axis": "x", "v_axis": "y", "u0": 0.0, "u1": 100.0, "v0": 0.0, "v1": 100.0,
             "nu": nu, "nv": nv, "planes": 1, "supersample": 1}))
        common = ["--data-root", str(data)]
        writers = {"pointeval-only": ("plot_PS_DTFE.py", common + ["--sim", "SYN", "--snap", "50", "--pointeval-only"]),
                   "field maps": ("plot_PS_DTFE.py", common + ["--sim", "SYN", "--snap", "50"]),
                   "plot_pointeval": ("plot_pointeval.py", common + ["--sims", "SYN", "--snaps", "50", "--force"])}
        env = dict(os.environ, MPLBACKEND="Agg")
        got = {}
        for i, (name, (script, argv)) in enumerate(writers.items()):
            figroot = root / f"figures_{i}"
            extra = ["--figures-root", str(figroot)] if script == "plot_pointeval.py" else []
            res = subprocess.run([_sys.executable, "-c", _POINTEVAL_DRIVER, str(py), str(plot / script), str(figroot)] + argv + extra,
                                 capture_output=True, text=True, env=env, cwd=str(root), timeout=300)
            spy = [l for l in res.stdout.splitlines() if l.startswith("SPY ")]
            assert res.returncode == 0 and len(spy) == 1, (name, res.returncode, res.stdout[-600:], res.stderr[-1200:])
            rec = json.loads(spy[0][4:])
            assert rec["code"] == 0, (name, rec["code"], res.stdout[-600:])
            got[name] = {str(Path(s["path"]).relative_to(figroot)): s for s in rec["seen"]}
        want = {f"fields/SYN/snap050/xy_plane/ps_{f}_pointeval_xy_plane_z0.50.png" for f in ("density", "streams")}
        for name, recs in got.items():                                      # the same two files, at the same place
            assert {p for p in recs if "_pointeval_" in p} == want, (name, sorted(recs))
        grid = [s for p, s in got["field maps"].items() if "_pointeval_" not in p]
        assert len(grid) == 3 and all(s["rc"]["font.family"] == "['sans-serif']" and s["math"] == "dejavusans" for s in grid), grid   # the spy sees the one style
        for p in sorted(want):
            looks = {name: (recs[p]["rc"], recs[p]["title_family"], recs[p]["math"]) for name, recs in got.items()}
            assert len({json.dumps(v, sort_keys=True) for v in looks.values()}) == 1, (p, looks)
            px = {name: mimg.imread(str(root / f"figures_{i}" / p)) for i, name in enumerate(got)}
            first = px["plot_pointeval"]
            assert all(a.shape == first.shape and np.array_equal(a, first) for a in px.values()), (p, {k: a.shape for k, a in px.items()})
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _run_py(args, env_extra=None, cwd=None, timeout=300):
    """A fresh interpreter (the plot scripts patch config / matplotlib at import): (returncode, stdout + stderr)."""
    import os, subprocess, sys as _sys
    env = dict(os.environ, MPLBACKEND="Agg", **(env_extra or {}))
    res = subprocess.run([_sys.executable] + [str(a) for a in args], capture_output=True, text=True, env=env,
                         cwd=cwd, timeout=timeout)
    return res.returncode, res.stdout + res.stderr


def t_pointeval_supersample_and_estimator():
    """plot_pointeval_panels.py reads a K > 1 plane."""
    import json, shutil, tempfile
    import matplotlib.image as mimg
    root = Path(tempfile.mkdtemp(prefix="dtfe_ptsk_"))
    plot = Path(__file__).resolve().parent.parent / "python" / "plot"
    try:
        data = root / "data"
        d = _synthetic_snapdir(data, "SYN", 50, 0.5, grids=("den",))          # PS-DTFE grids only
        nu, nv, k = 8, 4, 2
        rng = np.random.default_rng(311)
        den = rng.lognormal(0.0, 1.0, size=(1, nv * k, nu * k))
        streams = rng.choice([1, 3, 5], size=(1, nv * k, nu * k)).astype(np.int32)
        den.tofile(str(d / "ps_output.pts_den"))
        streams.tofile(str(d / "ps_output.pts_streams"))
        side = data / "SYN" / "plane_k2.json"
        side.write_text(json.dumps({"axis": "z", "u_axis": "x", "v_axis": "y", "u0": 0.0, "u1": 100.0, "v0": 0.0,
                                    "v1": 50.0, "nu": nu, "nv": nv, "planes": 1, "supersample": k, "center": 50.0,
                                    "thickness": 2.0}))
        _sys_path = list(__import__("sys").path)
        __import__("sys").path.insert(0, str(plot))
        try:
            import plot_pointeval_panels as ppp
            from dtfelib import lamina as _lam
            try:
                _lam.binary()
            except FileNotFoundError as e:
                raise Skip(str(e))
            got = ppp.load_maps(d / "ps_output", side)                   # lamina pointmaps --panels
            got_den, got_st = np.asarray(got["density"]), np.asarray(got["streams"])
        finally:
            __import__("sys").path[:] = _sys_path
        want_den = den.reshape(1, nv, k, nu, k).mean(axis=(2, 4))[0]
        want_st = streams.reshape(1, nv, k, nu, k).max(axis=(2, 4))[0]
        assert got_den.shape == (nv, nu) and np.allclose(got_den, want_den, rtol=1e-15, atol=0) \
            and np.array_equal(got_st, want_st), (got_den.shape, got_st.shape)
        out = root / "panels.png"
        rc, log = _run_py([plot / "plot_pointeval_panels.py", "--root", d / "ps_output", "--plane", side, "-o", out,
                           "--image", "--panels", "density"])
        assert rc == 0 and out.is_file(), (rc, log[-1500:])
        assert mimg.imread(str(out)).shape[:2] == (nv, nu), mimg.imread(str(out)).shape   # one image pixel per PIXEL

        # a standard-DTFE slice beside the PS-DTFE grids (the K = 1 plane of 16^2)
        for f in ("ps_output.pts_den", "ps_output.pts_streams"):
            (d / f).unlink()
        rng.lognormal(0.0, 1.0, size=(1, 16, 16)).tofile(str(d / "output.pts_den"))
        np.ones((1, 16, 16), np.int32).tofile(str(d / "output.pts_streams"))
        (data / "SYN" / "pointeval_plane_16_z.json").write_text(json.dumps(
            {"axis": "z", "u_axis": "x", "v_axis": "y", "u0": 0.0, "u1": 100.0, "v0": 0.0, "v1": 100.0,
             "nu": 16, "nv": 16, "planes": 1, "supersample": 1}))
        side.unlink()
        rel = "fields/SYN/snap050/xy_plane/{}_density_pointeval_xy_plane_z0.50.png"
        for method in ("auto", "dtfe", "ps"):
            figs = root / f"figs_{method}"
            rc, log = _run_py([plot / "plot_pointeval.py", "--data-root", data, "--sims", "SYN", "--snaps", "50",
                               "--figures-root", figs, "--estimator", method, "--maps", "density"])
            made = sorted(str(p.relative_to(figs)) for p in figs.rglob("*.png")) if figs.is_dir() else []
            if method == "ps":
                assert made == [] and "no hi-res slice, left out" in log, (method, made, log[-800:])
            else:
                assert rc == 0 and made == [rel.format("dtfe")], (method, rc, made, log[-1500:])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_halo_tracking_grid_set():
    """plot_halo_tracking.py's --data-root reaches the trees, catalogues and grids ('lamina halos' is given it, not
    LAMINA_DATA_ROOT's). Which grid set the environment comes from (--prefix, --raw, --estimator, --ps-gradient):
    tests/py_lamina_halos_test.py, against the script's own add_environment."""
    import shutil, tempfile
    from dtfelib import lamina as _lam
    try:
        _lam.binary()
    except FileNotFoundError as e:
        raise Skip(str(e))
    root = Path(tempfile.mkdtemp(prefix="dtfe_halotrack_"))
    plot = Path(__file__).resolve().parent.parent / "python" / "plot"
    try:
        data = root / "data"
        _synthetic_snapdir(data, "SYN", 50, 0.5, n=8, grids=("den",))
        other = root / "other root"
        other.mkdir()
        rc, log = _run_py([plot / "plot_halo_tracking.py", "--data-root", data, "--sim", "SYN", "--start-snap", "50"],
                          env_extra={"LAMINA_DATA_ROOT": str(other)})
        assert rc != 0 and f"found under {data / 'SYN'}" in log and str(other) not in log, log[-800:]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_evolution_summaries_this_run():
    """plot_velDiv_den.py's and plot_PDF_CDF.py's evolution summaries are built from THIS run."""
    import shutil, tempfile
    root = Path(tempfile.mkdtemp(prefix="dtfe_evol_"))
    plot = Path(__file__).resolve().parent.parent / "python" / "plot"
    try:
        data, figs = root / "data", root / "figs"
        rng = np.random.default_rng(5)
        for snap, z in ((99, 0.0), (50, 1.0)):
            d = _synthetic_snapdir(data, "SYN", snap, z, n=8, grids=(), extra=(("velDiv", 1), ("vel", 3)))   # vel: the mean-field divergence
            rng.lognormal(0.0, 0.5, size=(8, 8, 8)).astype(np.float32).tofile(str(d / "ps_output.a_den"))
        stale = figs / "SYN" / "ps" / "veldiv_density_analysis" / "snapshot_033_z2.00"     # an older run, same folder
        stale.mkdir(parents=True)
        (stale / "analysis_summary_z2.00.txt").write_text(
            "Theoretical slope = -99.00 km/s/Mpc\nLinear regime slope = -77.00 km/s/Mpc\n"
            "Difference from theory = -22.2%\nLinear-regime Pearson r = 0.5000\nResidual RMS (linear regime) = 1.00\n")
        rc, log = _run_py([plot / "plot_velDiv_den.py", "--sim", "SYN", "--data-root", data],
                          env_extra={"LAMINA_FIGURES_ROOT": str(figs)}, timeout=600)
        evo = figs / "SYN" / "ps" / "veldiv_density_analysis" / "evolution_data.txt"
        assert rc == 0 and evo.is_file(), (rc, log[-2000:])
        rows = [l.split()[0] for l in evo.read_text().splitlines()[4:] if l.strip()]
        assert rows == ["0.00", "1.00"], (rows, evo.read_text())
        assert "Successfully processed: 2/" in log, log[-600:]
        summ = (figs / "SYN" / "ps" / "veldiv_density_analysis" / "snapshot_099_z0.00" / "analysis_summary_z0.00.txt").read_text()
        assert "Simulation: SYN, estimator: ps, grids: ps_output*" in summ, summ[:400]
        assert "Divergence: mean field (" in summ, summ[:400]               # the PS default

        # plot_PDF_CDF.py: the same rule (its per-snapshot work stubbed: the critical points need real grids)
        stale2 = figs / "SYN" / "ps" / "critical_point_analysis" / "snapshot_033_z2.00"
        stale2.mkdir(parents=True)
        (stale2 / "critical_point_analysis_summary_z2.00.txt").write_text(
            "Maxima: 1 (25.0%,\nMinima: 1 (25.0%,\n1saddle: 1 (25.0%,\n2saddle: 1 (25.0%,\nTotal: 4 (1.0e-03 Mpc\n")
        drv = r"""
import sys, json
sys.path[:0] = [sys.argv[1], sys.argv[2]]
sys.argv = ["plot_PDF_CDF.py", "--sim", "SYN"]
import plot_PDF_CDF as m
seen = []
def fake(snapshot, redshift, args):
    if snapshot not in ("050", "099"):
        return None
    return {"redshift": redshift, "total_density": 1e-4, "maxima": 10.0, "minima": 20.0, "1saddle": 30.0, "2saddle": 40.0}
def spy(fig, path, **kw):
    seen.append([list(map(float, l.get_xdata())) for ax in fig.axes for l in ax.lines])
m.process_snapshot, m.style.save_figure = fake, spy
m.main()
print("RESULT " + json.dumps(seen))
"""
        rc, log = _run_py(["-c", drv, Path(plot).parent, plot], env_extra={"LAMINA_FIGURES_ROOT": str(figs), "LAMINA_DATA_ROOT": str(data)})
        line = [l for l in log.splitlines() if l.startswith("RESULT ")]
        assert rc == 0 and line, log[-1500:]
        import json
        seen = json.loads(line[0][7:])
        z50 = 1.0 + __import__("dtfelib.config", fromlist=["config"]).SNAPSHOT_TO_REDSHIFT["050"]
        assert len(seen) == 2 and all(sorted(x) == sorted([1.0, z50]) for fig in seen for x in fig), seen
        assert "Completed: 2/" in log, log[-600:]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_figure_folder():
    """save_figure makes the figure's folder under a figure root with a space and no 'figures' in its path (any
    LAMINA_FIGURES_ROOT), and writes nowhere else."""
    from matplotlib.figure import Figure
    from dtfelib import config, figures
    tmp, old = Path(tempfile.mkdtemp(prefix="dtfe_fig_")), config.LOCAL_FIGURES_ROOT
    try:
        root = tmp / "DTFE figures"
        config.LOCAL_FIGURES_ROOT = str(root)
        figures.save_figure(Figure(figsize=(1, 1)), root / "void_profiles" / "SIM" / "e.png", dpi=20)
        assert sorted(str(q.relative_to(tmp)) for q in tmp.rglob("*.p*")) == [f"DTFE figures/void_profiles/SIM/e.{e}" for e in ("pdf", "png")]
    finally:
        config.LOCAL_FIGURES_ROOT = old
        shutil.rmtree(tmp, ignore_errors=True)


def t_physical_smoothing():
    """The smoothing in Mpc -- set_smoothing and LAMINA_SMOOTH_MPC -- with its footprint and the names' tag."""
    import os as _os, subprocess as _sp, sys as _sys
    from dtfelib import config, settings
    old = (config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE, config.SMOOTHING_SIGMA_MPC)
    try:
        hash10 = settings._param_hash()
        assert settings.set_smoothing(mpc=10.0 * config.CELL_SIZE) == 10.0 and config.FOOTPRINT_SIZE == 11
        assert settings._param_hash() == hash10, (settings._param_hash(), hash10)            # the anchor: the current caches
        s = settings.set_smoothing(mpc=2.1625)
        assert abs(s - 2.1625 / config.CELL_SIZE) < 1e-8 and config.FOOTPRINT_SIZE == config.footprint_for(s) \
            and config.FOOTPRINT_SIZE % 2 == 1 and abs(config.SMOOTHING_SIGMA_MPC - 2.1625) < 1e-8, (s, config.FOOTPRINT_SIZE)
        fp = config.FOOTPRINT_SIZE
        assert fp != 11 and settings.set_smoothing(cells=5.0) == 5.0 and config.FOOTPRINT_SIZE == 11   # cells: production fp
        assert [config.footprint_for(x) for x in (10.0, 3.655, 21.43, 0.5)] == [11, 5, 23, 3]
        try:
            settings.set_smoothing(cells=5.0, mpc=1.0)
            raise AssertionError("both units accepted")
        except ValueError:
            pass
        settings.set_smoothing(mpc=2.1625)
        assert settings.smoothing_tag() == f"s2.1625Mpc_f{config.FOOTPRINT_SIZE}", settings.smoothing_tag()   # 6 digits:
        settings.set_smoothing(mpc=2.16)                                                      # 2.16 is its own tag
        assert settings.smoothing_tag() == f"s2.16Mpc_f{config.FOOTPRINT_SIZE}", settings.smoothing_tag()
        assert settings.set_smoothing(cells=10.0) == 10.0 and config.FOOTPRINT_SIZE == 11 and settings.smoothing_tag() == ""
        settings.set_smoothing(mpc=10.0 * config.CELL_SIZE)
        assert settings.smoothing_tag() == ""                     # the production smoothing: the default names
    finally:
        config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE, config.SMOOTHING_SIGMA_MPC = old
    # LAMINA_SMOOTH_MPC at import (the module-level copies and analyze.py follow), in a fresh interpreter per box
    py = Path(__file__).resolve().parents[1] / "python"
    probe = "from dtfelib import config; print(config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE, round(config.SMOOTHING_SIGMA_MPC, 6))"
    for sim, sig, want in (("TNG300-3-Dark", "2.1625", (2.1625 / (302.62769412459404 / 512), 5)),
                           ("TNG50-4-Dark", str(10 * 51.668142899320934 / 512), (10.0, 11))):
        env = dict(_os.environ, LAMINA_SIM=sim, LAMINA_SMOOTH_MPC=sig)
        out = _sp.run([_sys.executable, "-c", probe], cwd=py, env=env, capture_output=True, text=True).stdout.split()
        assert len(out) == 3 and abs(float(out[0]) - want[0]) < 1e-6 and int(out[1]) == want[1], (sim, out)
    # the core figures (saved under their production names) are safe from it: analyze.py compute/plot/all refuse
    env = dict(_os.environ, LAMINA_SIM="TNG100-3-Dark", LAMINA_SMOOTH_MPC="5.0")
    r = _sp.run([_sys.executable, "analyze.py", "plot"], cwd=py, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "refused" in (r.stderr + r.stdout), (r.returncode, r.stderr[-300:])


def t_void_tracking_script():
    """plot_void_tracking.py: main() refuses a reference snapshot without the run's grids before lamina runs; the set's
    name tag (_set_tag); _remove_stale removes only this set's void<K> files that this run did not write"""
    import io as _io, shutil, sys as _sys, tempfile, types
    from contextlib import redirect_stdout
    from dtfelib import cli
    plot_dir = str(Path(__file__).resolve().parent.parent / "python" / "plot")
    _sys.path.insert(0, plot_dir)
    try:
        import plot_void_tracking as pvt
    finally:
        _sys.path.remove(plot_dir)
    ns = types.SimpleNamespace
    tmp = Path(tempfile.mkdtemp(prefix="dtfe_vtrack_"))
    old_root = cli._data_root_override             # main() makes --data-root this process's root: put it back after
    try:
        (tmp / "SYN" / "snapdir_099").mkdir(parents=True)
        buf = _io.StringIO()
        with redirect_stdout(buf):
            try:
                pvt.main(["--sim", "SYN", "--start-snap", "99", "--data-root", str(tmp)])
                code = 0
            except SystemExit as e:
                code = e.code
        assert isinstance(code, str) and code.startswith("no ") and "grids at snapshot 099 of SYN" in code, code
        # the set's tag: '' for PS-DTFE's default grids from snapshot 99, else the grids and the reference snapshot
        assert pvt._set_tag(ns(snap=99), ("ps", "ps_output.")) == ""
        assert pvt._set_tag(ns(snap=67), ("dtfe", "output.")) == "_dtfe_snap67"
        assert pvt._set_tag(ns(snap=99), ("ps", "ps_caustic.")) == "_ps_caustic"
        # _remove_stale: void0..5 of three sets ('' in R_v, its R_eff figures, a dtfe set); voids 0, 1, 3 written now
        out = tmp / "vt"
        out.mkdir()
        made = []
        for k in range(6):
            made += _figs(f"void{k}_evolution", "radius", "shape") + _figs(f"void{k}_evolution_reff", "radius")
            made += _figs(f"void{k}_evolution_dtfe", "radius") + [f"void{k}_track.npz", f"void{k}_track_dtfe.npz"]
        made += _figs("voids_summary", "radius")
        for f in made:
            (out / f).write_bytes(b"x")
        with redirect_stdout(_io.StringIO()):
            pvt._remove_stale(out, ns(tag="", radius="r_v"), {0, 1, 3})
        gone = sorted(set(made) - {q.name for q in out.iterdir()})
        assert gone == sorted(f for k in (2, 4, 5) for f in _figs(f"void{k}_evolution", "radius", "shape") + [f"void{k}_track.npz"]), gone
        buf = _io.StringIO()
        with redirect_stdout(buf):
            pvt._remove_stale(out, ns(tag="", radius="r_v"), set())
        assert "no void tracked" in buf.getvalue() and len(list(out.iterdir())) == len(made) - 15, buf.getvalue()
    finally:
        cli._data_root_override = old_root
        shutil.rmtree(tmp, ignore_errors=True)


def t_figures_path_and_analyze_plot():
    """config.figures_path names a folder under the figure root read at CALL time (ANALYSIS_DIRS' name, else the key);
    figures.save_figure saves there and nowhere else. Each core script's folder is its grids' own, so a run on the other
    estimator's or another --prefix leaves the figures there. analyze.py 'plot' hands its scripts the caller's
    environment unchanged."""
    import importlib, io as _io, shutil, sys as _sys, tempfile
    from contextlib import redirect_stdout
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from dtfelib import config
    from dtfelib import figures as F
    import analyze
    tmp = Path(tempfile.mkdtemp(prefix="dtfe_figpaths_"))
    old = (config.LOCAL_FIGURES_ROOT, config.SIMULATION)
    old_argv, old_step, old_env, old_path = list(_sys.argv), analyze.run_step, dict(os.environ), config.figures_path
    try:
        root = tmp / "figs"
        config.LOCAL_FIGURES_ROOT = str(root)
        assert config.figures_path("void_analysis") == f"{root}/void_analysis", config.figures_path("void_analysis")
        assert config.figures_path("smoothing_comparison", "SYN") == f"{root}/SYN/smoothing_comparison"

        class Asked(Exception):
            pass

        def ask(*a):
            raise Asked(old_path(*a))
        # both estimators' grids in one snapshot, standard DTFE's alone in the other
        for snap, prefix in ((50, "ps_output"), (50, "output"), (99, "output")):
            _synthetic_snapdir(tmp / "data", "SYN", snap, 0.5, n=4, grids=("den",), prefix=prefix)
        _sys.path.insert(0, str(Path(analyze.__file__).resolve().parent / "plot"))
        with mpl.rc_context():
            scripts = [importlib.import_module(s[:-3]) for s in analyze.PLOT_SCRIPTS if s != "plot_DTFE.py"]    # (its own: py_lamina_slices_test)
            config.figures_path = ask
            for script in scripts:
                def folder(*options):
                    _sys.argv = [f"{script.__name__}.py", "--sim", "SYN", "--data-root", str(tmp / "data"), *options]
                    try:
                        script.main()
                    except Asked as e:
                        return Path(str(e)).relative_to(root).parts[:-1]
                assert folder("--estimator", "ps") == ("SYN", "ps") and folder("--estimator", "dtfe") == ("SYN", "dtfe"), script.__name__
                assert folder("--prefix", "ps_mw") == ("SYN", "ps_mw"), script.__name__
                if script.__name__ not in ("plot_PDF_CDF", "plot_contour_filter"):              # (these: every snapshot always)
                    assert folder("--estimator", "auto", "--snap", "50") == ("SYN", "ps"), script.__name__
                    assert folder("--estimator", "auto", "--snap", "99") == ("SYN", "dtfe"), script.__name__
                assert folder("--estimator", "auto") == ("SYN", "dtfe+ps"), script.__name__
        config.figures_path = old_path
        F.save_figure(Figure(figsize=(1, 1)), root / "void_analysis" / "a.png", dpi=10)
        assert sorted(str(q.relative_to(tmp)) for q in tmp.rglob("*.p*")) == [f"figs/void_analysis/a.{e}" for e in ("pdf", "png")]
        steps = []
        analyze.run_step = lambda cmd, label, env=None: (steps.append((label, env)), (0, 0.0))[1]
        config.SIMULATION = "TNG100-3-Dark"
        _sys.argv = ["analyze.py", "plot", "--only", "plot_eigenvalues.py"]
        buf = _io.StringIO()
        with redirect_stdout(buf):
            try:
                analyze.main()
                code = 0
            except SystemExit as e:
                code = e.code
        lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("All done")]
        assert code in (0, None) and len(lines) == 1 and "--" not in lines[0], (code, buf.getvalue()[-600:])
        out = f"{root}/TNG100-3-Dark"
        assert f"Figures are under {out}, those of PS-DTFE in ps and of standard DTFE in dtfe; key numbers" in lines[0], lines
        assert steps == [("plot_eigenvalues.py", None)] and dict(os.environ) == old_env, steps
    finally:
        config.LOCAL_FIGURES_ROOT, config.SIMULATION = old
        _sys.argv, analyze.run_step, config.figures_path = old_argv, old_step, old_path
        shutil.rmtree(tmp, ignore_errors=True)


def t_analyze_ladder_on_disk():
    """analyze.py check / compute / export on the snapshots ON DISK (each -3-Dark box has 9 of the 16 config
    snapshots). check names the estimator it finds and accepts PS-DTFE's grids; an absent snapdir is 'not on disk."""
    import io as _io, shutil, sys as _sys, tempfile
    from contextlib import redirect_stdout
    from dtfelib import config
    from dtfelib import cli
    import analyze
    root = Path(tempfile.mkdtemp(prefix="dtfe_ladder_"))
    old = (config.SIMULATION, cli._data_root_override, config.CACHE_DIR, config.LOCAL_FIGURES_ROOT,
           list(_sys.argv))
    sim = "SYNLADDER"

    def call(fn):
        buf = _io.StringIO()
        with redirect_stdout(buf):
            try:
                fn()
                code = 0
            except SystemExit as e:
                code = e.code
        return code, buf.getvalue()

    def check():
        _sys.argv = ["analyze.py", "check"]
        code, text = call(analyze.main)
        return code, text, {ln.split()[0]: ln for ln in text.splitlines() if ln.strip().startswith("snapdir_")}
    try:
        config.SIMULATION = sim
        cli.use_data_root(root / "data")
        config.CACHE_DIR, config.LOCAL_FIGURES_ROOT = root / "cache", str(root / "figures")
        code, text, lines = check()                              # no snapdir of the ladder at all
        assert code == 1 and "!! no snapshot of " in text and len(lines) == 16, (code, text[-400:])
        full = (("vel", 3), ("velDiv", 1), ("velShear", 6))     # with 'den': the drivers' four default fields
        for snap in ("050", "099"):                              # the header's redshift is config's (else a mismatch)
            _synthetic_snapdir(root / "data", sim, int(snap), config.get_redshift(snap), grids=("den",), extra=full)
        code, text, lines = check()
        assert code == 0 and all("OK (all PS-DTFE fields)" in lines[f"snapdir_{s}"] for s in ("050", "099")), (code, text[-800:])
        assert sum("not on disk" in ln for ln in lines.values()) == 14 and "not on disk" in lines["snapdir_067"], lines
        (root / "data" / sim / "snapdir_050" / "ps_output.a_velShear").unlink()
        code, text, lines = check()
        assert code == 1 and "INCOMPLETE (PS-DTFE): missing ps_output.a_velShear" in lines["snapdir_050"] and "Re-run DTFE for: 050" in text, (code, text[-600:])
        # compute / export without ids: only 050 and 099 are asked for, the 14 others named (lamina stubbed: no data read)
        asked = []

        def no_fields(sim, snap, *a, **kw):                     # compute's lamina fields, stubbed the same way
            asked.append(snap)
            raise FileNotFoundError(f"stub: no grids read for {snap}")
        from dtfelib import lamina as _lamina
        real_fields = _lamina.fields_at
        _lamina.fields_at = no_fields
        absent = ", ".join(s for s in config.SNAPSHOT_TO_REDSHIFT if s not in ("050", "099"))
        try:
            code, text = call(lambda: analyze.compute([]))
        finally:
            _lamina.fields_at = real_fields
        assert code == 1 and asked == ["050", "099"] and f"Phase 1 compute: 2 snapshot(s); not on disk, left out: {absent}" in text, (code, asked, text[-600:])
        del asked[:]

        def no_export(sim, snap, *a, **kw):                     # export's lamina run, stubbed the same way
            asked.append(snap)
            raise FileNotFoundError(f"stub: no grids read for {snap}")
        real_export = _lamina.export_of
        _lamina.export_of = no_export
        try:
            code, text = call(lambda: analyze.export([], root / "export"))
        finally:
            _lamina.export_of = real_export
        assert code == 1 and asked == ["050", "099"] and f"Not on disk, left out: {absent}" in text, (code, asked, text[-600:])
    finally:
        config.SIMULATION, old_root, config.CACHE_DIR, config.LOCAL_FIGURES_ROOT, _sys.argv = old
        cli.use_data_root(old_root)
        shutil.rmtree(root, ignore_errors=True)


def t_analyze_chosen_snapshots():
    """analyze.py all --snaps 7 50 --estimator dtfe: the snapshots and the grids asked for reach all twelve scripts, a
    snapshot outside config's ladder with its own redshift; the PS-DTFE grids beside them and the third snapshot are not drawn.
    With a snapshot that has no such grids the figures show the others, it is named and the exit status is 1."""
    import shutil, tempfile
    from scipy.ndimage import gaussian_filter
    from dtfelib import lamina as _lam
    try:
        _lam.binary()
    except FileNotFoundError as e:
        raise Skip(str(e))
    root = Path(tempfile.mkdtemp(prefix="dtfe_chosen_"))
    try:
        n, rng = 32, np.random.default_rng(3)
        for snap, z in ((7, 0.1), (50, 1.0), (99, 0.0)):
            smooth = lambda k=0: gaussian_filter(rng.standard_normal((n,) * 3 + ((k,) if k else ())), (2, 2, 2, 0)[:4 if k else 3], mode="wrap")      # noqa: E731, B023
            for prefix in ("ps_output", "output"):
                d = _synthetic_snapdir(root / "data", "SYN", snap, z, n=n, grids=("den",), prefix=prefix)
                den = smooth()
                np.exp(den / den.std()).astype(np.float32).tofile(str(d / f"{prefix}.a_den"))
                for suffix, k in (("vel", 3), ("velDiv", 0), ("velShear", 5)):
                    (100 * smooth(k)).astype(np.float32).tofile(str(d / f"{prefix}.a_{suffix}"))
        figs = root / "figures"

        def run_all(figs, *more):
            return _run_py([Path(__file__).resolve().parent.parent / "python" / "analyze.py", "all", "--sim", "SYN", "--data-root", root / "data",
                            "--estimator", "dtfe", "--snaps", *more], timeout=1200,
                           env_extra={"LAMINA_FIGURES_ROOT": str(figs), "LAMINA_ANALYSIS_CACHE": str(root / "cache"), "LAMINA_CACHE_DIR": str(root / "lamina"),
                                      "LAMINA_SIM": "SYN"})
        rc, log = run_all(figs, "7", "50")
        assert rc == 0 and log.count("  OK     plot_") == 12, (rc, log[-3000:])
        assert [q.name for q in (figs / "SYN").iterdir()] == ["dtfe"], list((figs / "SYN").iterdir())
        assert {q.name for q in figs.rglob("snapshot_*") if q.is_dir()} == {"snapshot_007_z0.10", "snapshot_050_z1.00"}, sorted(figs.rglob("snapshot_*"))
        kinds = {q.relative_to(figs / "SYN/dtfe").parts[0] for q in figs.rglob("*.png")}
        assert len(kinds) == 12, sorted(kinds)
        rows = (figs / "SYN/dtfe/smoothing_comparison/smoothing_comparison.txt").read_text().splitlines()[2:]
        assert {r.split()[1] for r in rows} == {"007", "050"}, rows
        assert (list((root / "cache").rglob("global_limits_SYN_dtfe.json"))) and not list((root / "cache").rglob("global_limits_SYN.json"))
        for q in (root / "data/SYN/snapdir_099").glob("output.*"):
            q.unlink()
        few = root / "few"
        rc, log = run_all(few, "50", "99", "--only", "plot_DTFE.py")
        assert rc == 1 and "left out of the figures: 099" in log and "FAILED compute (not 099)" in log and "  OK     plot_DTFE.py" in log, (rc, log[-3000:])
        assert {q.name for q in few.rglob("snapshot_*") if q.is_dir()} == {"snapshot_050_z1.00"}, sorted(few.rglob("snapshot_*"))
        rc, log = run_all(root / "none", "99", "--only", "plot_DTFE.py")
        assert rc == 1 and "nothing plotted" in log and not (root / "none").exists(), (rc, log[-3000:])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_analyze_failed_figures():
    """analyze.py plot on a snapshot whose density is cut off: every one of the twelve scripts fails and is listed so, also
    beside a snapshot that is drawn. Figures of the velocity without a velocity grid are left out, which is no failure, and so
    is a snapshot without grids beside one that is drawn.
    'voids' refuses --snaps."""
    import shutil, tempfile
    from scipy.ndimage import gaussian_filter
    from dtfelib import lamina as _lam
    try:
        _lam.binary()
    except FileNotFoundError as e:
        raise Skip(str(e))
    root = Path(tempfile.mkdtemp(prefix="dtfe_cut_"))
    try:
        n, rng = 32, np.random.default_rng(4)
        for snap, z in ((50, 1.0), (99, 0.0)):
            d = _synthetic_snapdir(root / "data", "SYN", snap, z, n=n, grids=("den",))
            den = gaussian_filter(rng.standard_normal((n,) * 3), 2, mode="wrap")
            np.exp(den / den.std()).astype(np.float32).tofile(str(d / "ps_output.a_den"))
        with open(d / "ps_output.a_den", "r+b") as f:
            f.truncate(100003)

        def run(mode, *more):
            return _run_py([Path(__file__).resolve().parent.parent / "python" / "analyze.py", mode, "--sim", "SYN", "--data-root", root / "data", *more],
                           env_extra={"LAMINA_FIGURES_ROOT": str(root / "figures"), "LAMINA_ANALYSIS_CACHE": str(root / "cache"),
                                      "LAMINA_CACHE_DIR": str(root / "lamina"), "LAMINA_SIM": "SYN"})
        rc, log = run("plot", "--snaps", "99")
        assert rc == 1 and log.count("  FAILED plot_") == 12 and "Successfully processed: 1/1" not in log, (rc, log[-3000:])
        rc, log = run("plot", "--snaps", "50", "99", "--only", "plot_shape_filter.py", "plot_velDiv_den.py")
        assert rc == 1 and log.count("  FAILED plot_") == 2 and "Successfully processed: 1/2" in log and log.count("left out") == 1, (rc, log[-3000:])
        rc, log = run("plot", "--snaps", "50", "--only", "plot_velDiv_den.py", "plot_shear_triaxial.py")
        assert rc == 0 and log.count("  OK     plot_") == 2 and log.count("left out: lamina") == 2, (rc, log[-3000:])
        _synthetic_snapdir(root / "data", "SYN", 67, 0.5, n=n, grids=())          # (no grids; 33 has no folder)
        rc, log = run("plot", "--snaps", "33", "50", "67", "--estimator", "ps", "--only", "plot_DTFE.py")
        assert rc == 0 and log.count("no PS-DTFE grids, left out") == 2 and "Completed: 1/3" in log, (rc, log[-3000:])
        rc, log = run("voids", "--snaps", "99")
        assert rc == 2 and "--snaps does not go with 'voids'" in log and "Running" not in log, (rc, log[-1000:])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_pointeval_name_tags():
    """pointeval.render_fields: a non-default rendering -- project='slab', smooth > 0, fixed_range -- gets
    its own name (<base>_slab / _smooth<s> / _fixed): under the plane render's name it would overwrite it,
    or with force=False be skipped as 'up to date' against it. The default name keeps its freshness test."""
    import json, os as _os, shutil, tempfile
    from dtfelib import pointeval
    from dtfelib.io import FieldSet
    root = Path(tempfile.mkdtemp(prefix="dtfe_ptstags_"))
    try:
        data = root / "data"
        d = _synthetic_snapdir(data, "SYN", 50, 0.5, grids=("den",))
        nu = nv = 8
        np.random.default_rng(31).lognormal(0.0, 1.0, size=(2, nv, nu)).astype(np.float64).tofile(str(d / "ps_output.pts_den"))
        t = (d / "ps_output.pts_den").stat().st_mtime
        _os.utime(d / "ps_output.pts_den", (t - 100, t - 100))   # the source clearly older than any render (coarse clocks)
        (data / "SYN" / "pointeval_plane_8_z.json").write_text(json.dumps(
            {"axis": "z", "u_axis": "x", "v_axis": "y", "u0": 0.0, "u1": 100.0, "v0": 0.0, "v1": 100.0,
             "nu": nu, "nv": nv, "planes": 2, "supersample": 1}))
        fs = FieldSet(d, method="ps")
        out, base = root / "out", "ps_density_pointeval_xy_plane_z0.50"
        w, fresh = pointeval.render_fields(fs, out, fields=["density"], force=False, quiet=True)
        assert [q.name for q in w] == [f"{base}.png"] and fresh == 0, (w, fresh)
        plane = out / "xy_plane" / f"{base}.png"
        stamp = plane.stat().st_mtime_ns
        w, fresh = pointeval.render_fields(fs, out, fields=["density"], force=False, quiet=True)
        assert w == [] and fresh == 1, (w, fresh)                # the default: up to date against its own file
        plane.with_suffix(".pdf").unlink()                       # ... while every file of it is there
        w, fresh = pointeval.render_fields(fs, out, fields=["density"], force=False, quiet=True)
        assert [q.name for q in w] == [f"{base}.png"] and fresh == 0 and plane.with_suffix(".pdf").is_file(), (w, fresh)
        stamp = plane.stat().st_mtime_ns
        for kw, tag in ((dict(project="slab"), "_slab"), (dict(smooth=2.0), "_smooth2"), (dict(fixed_range=True), "_fixed")):
            w, fresh = pointeval.render_fields(fs, out, fields=["density"], force=False, quiet=True, **kw)
            assert [q.name for q in w] == [f"{base}{tag}.png"] and fresh == 0, (kw, w, fresh)
        assert plane.stat().st_mtime_ns == stamp, "a non-default rendering rewrote the plane render"
        assert sorted(q.name for q in (out / "xy_plane").iterdir() if q.name != ".drawn.json") == sorted(f"{base}{tg}.{e}" for tg in ("", "_slab", "_smooth2", "_fixed") for e in ("pdf", "png"))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_void_scripts_convergence():
    """analyze.py voids runs plot_void_convergence.py after the fate census, by name, with
    the '--sim <SIM>' every void script gets (run_scripts' extra); not in the core PLOT_SCRIPTS."""
    import analyze
    assert analyze.VOID_SCRIPTS[-2:] == ["plot_void_fate.py", "plot_void_convergence.py"], analyze.VOID_SCRIPTS
    assert "plot_void_convergence.py" not in analyze.PLOT_SCRIPTS
    seen = []
    old = analyze.run_step
    root = Path(tempfile.mkdtemp(prefix="dtfe_voidreg_"))
    try:
        (root / "plot").mkdir()
        (root / "plot" / "plot_void_convergence.py").write_text("pass\n")
        analyze.run_step = lambda cmd, label, env=None: seen.append((label, cmd[2:])) or (0, 0.0)
        skipped = analyze.run_scripts(analyze.VOID_SCRIPTS, root, {}, extra=("--sim", "SYN"))
        assert seen == [("plot_void_convergence.py", ["--sim", "SYN"])] and "plot_void_fate.py" in skipped, (seen, skipped)
    finally:
        analyze.run_step = old
        shutil.rmtree(root, ignore_errors=True)


def t_cache_prune():
    """analyze.py cache --prune on a synthetic cache root: a '_v1' namespace and a smoothing no current setting
    produces (2.16 Mpc on TNG50-3-Dark: s21.4043_f23) are listed with their sizes, the production namespace, a
    --smooth in cells (s5_f11) and the 2.1625 Mpc one (s21.4291_f23) are kept."""
    import io as _io, subprocess, sys as _sys
    from contextlib import redirect_stdout
    from dtfelib import config
    import analyze
    from dtfelib.names import LINK_VERSION
    root = Path(tempfile.mkdtemp(prefix="dtfe_cacheprune_"))
    keys = ("SMOOTHING_SIGMA_CELLS", "FOOTPRINT_SIZE", "FIELD_RESOLUTION", "VOID_EIGENVALUE_CRITERION",
            "GRADIENT_THRESHOLD", "SMOOTHING_SIGMA_MPC")
    old = {k: getattr(config, k) for k in keys}
    old_env = {k: os.environ.pop(k, None) for k in ("LAMINA_SMOOTH_MPC",)}
    try:
        config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE, config.FIELD_RESOLUTION = 10.0, 11, 512
        config.VOID_EIGENVALUE_CRITERION, config.GRADIENT_THRESHOLD = "trace", 0.1

        def ns(name, *files):
            d = root / name
            d.mkdir()
            for f in files:
                np.savez(d / f, x=np.zeros(64))
            return d
        prod = ns("r512_s10_f11_trace_g0.1_v2", "TNG50-3-Dark_ps_099_voids.npz", "TNG50-3-Dark_ps_fate_067_099.npz")
        np.savez(prod / "TNG50-3-Dark_ps_fate_050_067.npz", link_version=LINK_VERSION)
        dead = subprocess.Popen([_sys.executable, "-c", "pass"])
        dead.wait()                                   # a pid that is gone
        (prod / f"TNG50-3-Dark_ps_050_voids.npz.{dead.pid}.tmp.npz").write_bytes(b"cut")
        (prod / f"TNG50-3-Dark_ps_040_voids.npz.{os.getpid()}.tmp.npz").write_bytes(b"live")    # a live writer's: kept
        old_v1 = ns("r512_s10_f11_trace_g0.1_v1", "099_voids.npz", "050_voids.npz")
        s216 = ns("r512_s21.4043_f23_trace_g0.1_v2", "TNG50-3-Dark_ps_099_voids.npz")
        keep = [prod, ns("r512_s21.4291_f23_trace_g0.1_v2", "TNG50-3-Dark_ps_099_voids.npz"),
                ns("r512_s5_f11_trace_g0.1_v2", "TNG100-3-Dark_ps_099_voids.npz"), ns("notes")]
        inv = analyze.cache_inventory(root)
        listed = sorted(str(e["path"].relative_to(root)) for e in inv if e["prune"])
        want = sorted(["r512_s10_f11_trace_g0.1_v1", "r512_s21.4043_f23_trace_g0.1_v2",
                       "r512_s10_f11_trace_g0.1_v2/TNG50-3-Dark_ps_fate_067_099.npz",
                       f"r512_s10_f11_trace_g0.1_v2/TNG50-3-Dark_ps_050_voids.npz.{dead.pid}.tmp.npz"])
        assert listed == want, listed
        why = {e["path"].name: e["reason"] for e in inv}
        assert "2.1625" in why["r512_s21.4291_f23_trace_g0.1_v2"] and why["r512_s10_f11_trace_g0.1_v2"] == "the standard smoothing"
        assert "cells" in why["r512_s5_f11_trace_g0.1_v2"] and "v1" in why["r512_s10_f11_trace_g0.1_v1"], why
        before = sorted(str(q.relative_to(root)) for q in root.rglob("*"))
        buf = _io.StringIO()
        with redirect_stdout(buf):
            total = analyze.cache_command(prune=True, root=root)
        text = buf.getvalue()
        assert sorted(str(q.relative_to(root)) for q in root.rglob("*")) == before, "the dry run deleted something"
        assert "DRY RUN" in text and "would delete" in text and total == sum(e["bytes"] for e in inv if e["prune"]) > 0, text
        assert "r512_s21.4291" not in text and "notes" not in text, text
        # --keep-mpc 2.16: the 2.16 Mpc namespace counts as current
        assert not any(e["prune"] and e["path"] == s216 for e in analyze.cache_inventory(root, keep_mpc=(2.16,)))
        with redirect_stdout(_io.StringIO()):
            analyze.cache_command(prune=True, yes=True, root=root)
        assert not old_v1.exists() and not s216.exists() and all(d.is_dir() for d in keep)
        assert sorted(q.name for q in prod.iterdir()) == sorted(["TNG50-3-Dark_ps_099_voids.npz", "TNG50-3-Dark_ps_fate_050_067.npz",
                                                                 f"TNG50-3-Dark_ps_040_voids.npz.{os.getpid()}.tmp.npz"])
        r = subprocess.run([_sys.executable, str(Path(analyze.__file__)), "cache", "--yes"], capture_output=True, text=True)
        assert r.returncode == 2 and "--yes goes with" in r.stderr, (r.returncode, r.stderr[-300:])
    finally:
        for k, v in old.items():
            setattr(config, k, v)
        os.environ.update({k: v for k, v in old_env.items() if v is not None})
        shutil.rmtree(root, ignore_errors=True)


def main():
    print("=" * 60)
    print(" dtfelib and the figure scripts")
    print("=" * 60)
    print("synthetic:")
    check("LAMINA_ANALYSIS_CACHE (default kept, ~ expanded) and LAMINA_VOID_GATE at config import (an unknown value refused)", t_env_overrides)
    check("config.CROSSBOX_SMOOTHING_MPC = 2.1625 imported by plot_void_crossbox and analyze", t_crossbox_constant)
    _check("analyze.py cache --move: dry run by default; refused while in use, on a clash or a failed verify (nothing touched); moved byte "
           "for byte, the setting read by a new interpreter", t_cache_move,
           windows="moving the caches out of iCloud Drive is a macOS case; its refusals fake macOS file flags")
    check("figures_path under the figure root at call time, save_figure there only; analyze.py plot: the caller's environment, a closing line naming the figure root (synthetic)", t_figures_path_and_analyze_plot)
    check("the smoothing in Mpc (set_smoothing, LAMINA_SMOOTH_MPC, footprint) and its 10-cell anchor (synthetic)", t_physical_smoothing)
    check("save_figure under a root without 'figures' in its path (synthetic)", t_figure_folder)
    check("cross-epoch limits store: a subset run keeps the series' maxima (synthetic)", t_limits_store)
    check("map ranges: symmetric about 0, log range of an empty slice (synthetic)", t_map_limits)
    check("analyze.py export through lamina export: each exit clause alone, the summary, --format, a void-less catalogue, the default folder (synthetic)", t_export_driver)
    check("plot_void_profiles.py + plot_void_population.py end to end: npz keys + the --prefix tag, an unreadable snapshot counted failed and the next still done, abundance from each estimator's own catalogue, the one R_eff, 'deep' at the live threshold, --other-estimator at the panel only, the population's _overlaps / _dtfe names, the profiles' _edges tag, a 1.3x header measured in its own box (synthetic)", t_void_scripts)
    check("plot_void_population.py: an unreadable snapshot file is left out and the rest analysed (synthetic)", t_void_population_unreadable)
    check("plot_void_tracking.py: main() refuses a reference snapshot without grids, the set's name tag, only this set's stale void<K> files removed (synthetic)", t_void_tracking_script)
    check("plot_void_crossbox.py worker + --replot figure (synthetic)", t_void_crossbox)
    check("plot_pk_compare.py end to end (lamina spectrum's tables): names by estimator/prefix, the _nb<N> / _ref<S> / _noref tags of non-default options, a lone estimator's note, the Nyquist pairs (synthetic)", t_pk_script)
    check("analyze.py voids registers plot_void_convergence.py after the fate census, run with --sim (synthetic)", t_void_scripts_convergence)
    check("analyze.py cache --prune lists the '_v1' and unreachable-smoothing namespaces, old fate links and dead temp files (dry run by default), --yes deletes exactly those, --keep-mpc (synthetic)", t_cache_prune)
    check("the geometric fold flag: caustic_is_fold with streams/hidden, its slabs and checks, FieldSet.fold_mask on a sample-flagged grid and its fallbacks (synthetic)", t_caustic_fold_exact)
    check("plot_caustic_skeleton.py end to end (lamina skeleton's tables): files per redshift, strict JSON, '--' cusp rows, --connectivity, nothing in the default folder under --out, no grid / no snapshot exit 1, --per-void with no void, the option name tags, the stale _voids.npz removed, the 'distinct' title (synthetic)", t_caustic_skeleton_script)
    check("analyze.py compute: a missing snapdir and an unreadable snapshot file are counted failed, each with its own reason (synthetic)", t_compute_missing_data)
    check("analyze.py check / compute / export on the snapdirs on disk: PS-DTFE grids complete, absent = 'not on disk' (no failure), incomplete or nothing at all exit 1, the default ids (synthetic)", t_analyze_ladder_on_disk)
    check("redshifts below 0: ticks of the colour bar and of the axis, no '-0', plot_zoom's titles (synthetic)", t_redshifts_past_today)
    check("slice maps: the helpers' ranges and rules; the two map scripts write one map per file with the right field, orientation, range, labels and size; empty slices skipped (synthetic)", t_slice_maps)
    check("point-eval maps: one look and one path from plot_PS_DTFE (--pointeval-only and full) and plot_pointeval.py, fresh interpreters (synthetic)", t_pointeval_style)
    check("analyze.py all --snaps --estimator: the snapshots and grids asked for in all twelve core scripts (synthetic)", t_analyze_chosen_snapshots)
    check("analyze.py plot: a damaged snapshot's figures FAILED, exit 1; figures without their data are none; voids refuses --snaps (synthetic)", t_analyze_failed_figures)
    check("point-eval maps: slab / smooth / fixed-range renders get their own names, not 'up to date' against the plane render (synthetic)", t_pointeval_name_tags)
    check("plot_pointeval_panels.py reads a K > 1 plane (KxK blocks: density averaged, streams the largest); plot_pointeval.py renders a standard-DTFE slice beside PS-DTFE grids (--estimator dtfe, and auto following the slice) (synthetic)", t_pointeval_supersample_and_estimator)
    check("plot_halo_tracking.py: --data-root reaches the trees (synthetic; the numbers: py_lamina_halos_test)", t_halo_tracking_grid_set)
    check("plot_velDiv_den.py / plot_PDF_CDF.py evolution summaries from this run's snapshots only, each summary naming its simulation and estimator (synthetic)", t_evolution_summaries_this_run)
    check("FieldSet caustic loader (synthetic)", t_caustic_field_loader)
    check("Estimator: a phase-space server's command with the defaults (synthetic)", t_estimator_command)
    check("Estimator: env reaches the binary over this environment (OMP_NUM_THREADS), none "
          "leaves it as it is; the command the same (synthetic)", t_estimator_env)
    check("velocity_single_stream float-streams + hidden-streams mask (synthetic)", t_velocity_single_stream_float_mask)
    check("FieldSet velocity_scale u-units conversion (synthetic)", t_velocity_scale)
    check("run-log readers (dtfelib.io): a log in current names, the header lines alone, a production-style log with "
          "'--ps-volume-weighted', no log (synthetic)", t_runlog_readers)
    check("FieldSet.face_gradient of the unaveraged grids: the run log's gradient line decides, one route for both "
          "passes; no log, an older binary's log and a pass that fell back read as before (synthetic)",
          t_face_gradient_unaveraged)
    check("sim_dir / find_sims: per-family and flat data layouts (synthetic)", t_sim_dir_layouts)
    check("snapdir_path / snapshot_ladder == the pasted expressions, both layouts, int and '099' ids (synthetic)",
          t_snapshot_helpers)
    check("series driver: run_series / report_series / snapshot_series == the loops and lines they replaced (synthetic)",
          t_series_driver)
    check("FieldSet out-of-core loading: auto/memmap/slice/slabs (synthetic)", t_outofcore_loading)
    check("FieldSet alternate OUTPUT_PREFIX set (synthetic)", t_alternate_prefix)
    global DATA_BACKED
    DATA_BACKED = True
    print("data-backed:")
    check("FieldSet velocity_single_stream (TNG50-4-Dark)", t_velocity_single_stream)
    check("caustic skeleton on the crossed-waves runs (tests/ps_caustic_class_check.sh's output): nested masks, fold in sheet, streams rise with k; pcc_a4 cusp bits, pcc_nocusp 'not computed'", t_caustic_crossed_waves)
    print("-" * 60)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
