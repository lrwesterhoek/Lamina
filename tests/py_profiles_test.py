#!/usr/bin/env python3
"""Tests for the void-profile figures (plot_void_profile_evolution.py, plot_void_profiles.py) over lamina, and for lamina
profiles --reuse. The numbers themselves: tests/py_lamina_analysis_test.py.
Usage:  python3 tests/py_profiles_test.py            (exit 0 = pass)"""

import io as _io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from _plain_sums import within
from _harness import FAIL, PASS, REPO, SKIP, Skip, check, data_root, setup

_FIGS_TMP = setup("profiles_figs_", paths=("python",))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")    # the box these synthetic tests stand for; a data-tier run sets its own


# ---------------------------------------------------------------- synthetic: the script end to end
def _pin_config(root, saved, n=64, box=64.0):
    """The synthetic ladder's frame and smoothing."""
    from dtfelib import config
    pins = {"CACHE_DIR": Path(root) / "cache", "LOCAL_FIGURES_ROOT": str(Path(root) / "figures"),
            "SIMULATION": "SYN", "CELL_SIZE": box / n, "BOX_SIZE": box, "FIELD_RESOLUTION": n, "SMOOTHING_SIGMA_CELLS": 1.5,
            "PRODUCTION_SMOOTHING": (1.5, 11),
            "FOOTPRINT_SIZE": 11}
    saved.update({k: getattr(config, k) for k in pins})
    for k, v in pins.items():
        setattr(config, k, v)


DIPS = (((16, 16, 16), 2.0, 0.85), ((44, 20, 40), 2.5, 0.8), ((20, 48, 30), 1.6, 0.9),
        ((50, 50, 10), 3.0, 0.75), ((8, 36, 54), 2.2, 0.85), ((36, 6, 26), 1.8, 0.8))


def _snapdir(data, snap, z, seed, n=64, box=64.0, multi_r=3.0):
    """One PS-DTFE snapshot folder under data/SYN: header, six Gaussian dips on 2% noise, zero velocity, and a
    streams grid of 3 inside a sphere of 'multi_r' cells around the first dip (multi-stream void centre), plus a
    hidden-streams bit-1 shell around the second dip (counted as multi-stream too)."""
    import h5py
    d = Path(data) / "SYN" / f"snapdir_{snap:03d}"
    d.mkdir(parents=True, exist_ok=True)
    with h5py.File(d / f"combined_{snap:03d}.hdf5", "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = box * 1000.0, float(z), 0.6774, 1
        h["NumPart_ThisFile"], h["MassTable"] = np.array([0, n ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
    ii = np.indices((n, n, n))
    den = 1.0 + 0.02 * np.random.default_rng(seed).normal(size=(n, n, n))
    r = []
    for c, w, depth in DIPS:
        r2 = sum((((ii[k] - c[k] + n // 2) % n) - n // 2) ** 2 for k in range(3))
        den -= depth * np.exp(-0.5 * r2 / w ** 2)
        r.append(np.sqrt(r2))
    den.astype(np.float32).tofile(str(d / "ps_output.a_den"))
    np.zeros((n, n, n, 3), np.float32).tofile(str(d / "ps_output.a_vel"))
    np.where(r[0] <= multi_r, 3.0, 1.0).astype(np.float32).tofile(str(d / "ps_output.a_streams"))
    np.where((r[1] > 1.5) & (r[1] <= 2.5), 1.0, 0.0).astype(np.float32).tofile(str(d / "ps_output.a_hidden_streams"))
    return d


def t_script_synthetic():
    import h5py
    from dtfelib import cli, config
    from dtfelib.names import HSW_PARAMS
    plot_dir = str(REPO / "python" / "plot")
    sys.path.insert(0, plot_dir)
    try:
        import plot_void_profile_evolution as pve
    finally:
        sys.path.remove(plot_dir)
    root = Path(tempfile.mkdtemp(prefix="profiles_run_"))
    saved, old_root = {}, cli._data_root_override
    data, out = root / "data", root / "out"

    def run(args):
        buf = _io.StringIO()
        with redirect_stdout(buf):
            try:
                pve.main(["--sim", "SYN", "--data-root", str(data), "--out", str(out)] + args)
                code = 0
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
                if isinstance(e.code, str):
                    print(e.code)
        return code, buf.getvalue()

    try:
        _pin_config(root, saved)
        code, text = run(["--replot"])                      # nothing cached yet: a clear exit 1
        assert code == 1 and "no saved results" in text, (code, text[-300:])
        _snapdir(data, 50, 1.0, 1)
        _snapdir(data, 99, 0.0, 2)
        common = ["--rv-range", "0", "20", "--edges", "0", "4", "30", "--min-count", "2", "--n-boot", "30", "--points", "100"]
        code, text = run(common)
        assert code == 0, (code, text[-800:])
        names = sorted(q.name for q in out.iterdir())
        figures = [f"profile_evolution_{k}" for k in ("density", "against_linear", "v_r", "single_stream")]
        figures += [f"profile_fits_{k}" for k in ("delta_c", "r_s", "alpha", "beta")]
        assert names == sorted([f"{f}.{e}" for f in figures for e in ("pdf", "png")]
                               + ["per_snapshot", "profile_evolution.npz", "profile_fits.json", "profile_fits.txt"]), names
        assert sorted(q.name for q in (out / "per_snapshot").iterdir()) == ["profiles_050.h5", "profiles_099.h5"], \
            sorted(q.name for q in (out / "per_snapshot").iterdir())
        from dtfelib import lamina as _lam
        c = _lam.read_table(out / "per_snapshot" / "profiles_099.h5")
        c["single_box"] = c["@single_box"]
        assert c["profile_density"].shape[0] == len(c["r_mpc"]) >= 4 and c["single_interior"].shape == (len(c["r_mpc"]), 2), \
            {k: np.shape(v) for k, v in c.items()}
        # the box fraction: everything but the multi-stream sphere and the hidden-bit shell
        n = 64
        ii = np.indices((n, n, n))
        rr = [np.sqrt(sum((((ii[k] - cc[k] + n // 2) % n) - n // 2) ** 2 for k in range(3))) for cc, _w, _d in DIPS[:2]]
        want_box = 1.0 - ((rr[0] <= 3.0) | ((rr[1] > 1.5) & (rr[1] <= 2.5))).mean()
        assert abs(float(c["single_box"]) - want_box) < 1e-9, (float(c["single_box"]), want_box)
        # the first dip's void (its catalogue cell at the dip centre) is multi-stream inside: f(<0.5 R_v) < 1
        with h5py.File(str(c["@catalogue"])) as f:
            cat_coords = f["voids/coords"][()][c["index"]]
        first = np.nonzero(np.all(cat_coords == np.array([16, 16, 16]), axis=1))[0]
        assert first.size == 1, cat_coords
        mask = np.ones((n, n, n), bool)
        mask[(rr[0] <= 3.0) | ((rr[1] > 1.5) & (rr[1] <= 2.5))] = False
        want = [[within(mask, x, q * r).mean() for q in (0.5, 1.0)] for x, r in zip(cat_coords, c["r_mpc"] / config.CELL_SIZE)]
        assert np.allclose(c["single_interior"], want), (c["single_interior"][:3], want[:3])
        assert c["single_interior"][first[0], 0] < 1.0, c["single_interior"][first[0]]
        doc = json.loads((out / "profile_fits.json").read_text())        # strict JSON (allow_nan=False wrote it)
        assert doc["sim"] == "SYN" and doc["snaps"] == [50, 99] and len(doc["fits"]) == 4, (doc["snaps"], len(doc["fits"]))
        assert all(set(r["params"]) == set(HSW_PARAMS) for r in doc["fits"])
        assert [o["snap"] for o in doc["overlay"]] == [50, 99] and "f_ss_lt_0.5Rv" in doc["overlay"][1], doc["overlay"][1]
        txt = (out / "profile_fits.txt").read_text()
        assert "f_ss(<0.5Rv)" in txt and txt.count("\n") > 8, txt[:400]
        assert "R_v 0-20 sigma" in txt and "$" not in txt, txt[:600]
        # plot_void_profiles.py: the HSW fit per R_v bin in its npz; none in r / R_eff
        try:
            sys.path.insert(0, plot_dir)
            import plot_void_profiles as pvp
        finally:
            sys.path.remove(plot_dir)
        argv0 = list(sys.argv)
        try:
            for extra in ([], ["--radius", "r_eff"]):
                sys.argv = ["plot_void_profiles.py", "--sim", "SYN", "--data-root", str(data), "--out", str(root / "pvp"),
                            "--snaps", "99", "--edges", "0", "4", "30", "--n-boot", "20", "--points", "100"] + extra
                with redirect_stdout(_io.StringIO()):
                    try:
                        pvp.main()
                    except SystemExit as e:
                        assert not e.code, e.code
        finally:
            sys.argv = argv0
        from dtfelib import lamina as _lam
        f = _lam.read_table(root / "pvp" / "void_profiles_ps_resolved_edges0-4-30_z0.00.h5")     # --edges: tagged
        assert f["hsw_params"].shape == (2, 4) and f["hsw_errors"].shape == (2, 4), f["hsw_params"].shape
        assert len(f["hsw_ok"]) == 2 and len(f["hsw_constrained"]) == 2 and len(f["hsw_chi2_dof"]) == 2
        assert list(f["hsw_param_names"]) == list(HSW_PARAMS), f["hsw_param_names"]
        # a bin is fitted exactly when it holds min_count voids (here the six voids sit in one of the two bins)
        assert [bool(o) for o in f["hsw_ok"]] == [int(c) >= int(f["@min_count"]) for c in f["count"]] \
            and f["hsw_ok"].any(), (f["hsw_ok"], f["count"])
        g = _lam.read_table(root / "pvp" / "void_profiles_ps_resolved_reff_edges0-4-30_z0.00.h5")
        assert "hsw_params" not in g, sorted(g)
        # --replot: no grid read (the snapdirs gone), the same tables
        shutil.rmtree(data)
        before = (out / "profile_fits.json").read_text()
        (out / "profile_fits.json").unlink()
        code, text = run(common + ["--replot"])
        assert code == 0 and (out / "profile_fits.json").read_text() == before, (code, text[-500:])
        # an option tag: --sample deep looks for profiles_<snap>_deep.npz only
        code, text = run(common + ["--replot", "--sample", "deep"])
        assert code == 1 and "no saved results" in text, (code, text[-300:])
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        cli.use_data_root(old_root)
        shutil.rmtree(root, ignore_errors=True)


def t_reuse():
    """A second run takes the per-void profiles from the tables of the first where these were measured from the same
    files with the same settings, with the numbers measuring again gives; it measures again after a change of any grid (the
    hidden streams' too), of the catalogue, its smoothing, the sample, the points or the header, and where the table is
    from another program, broken, or older than the grids."""
    import h5py
    from dtfelib import lamina
    root = Path(tempfile.mkdtemp(prefix="profiles_reuse_"))
    try:
        d = _snapdir(root, 99, 0.0, 2)
        grids = [d / f"ps_output.{x}" for x in ("a_den", "a_vel", "a_streams", "a_hidden_streams")]
        rng = np.random.default_rng(1)
        (rng.normal(size=(64, 64, 64, 3)) * 100).astype(np.float32).tofile(grids[1])
        old = time.time() - 1000

        def age(when=old):
            for g in grids:
                os.utime(g, (when, when))
        age()
        first, out = root / "first.h5", root / "out.h5"
        common = {"--edges": "0 4 30", "--min-count": "2", "--n-boot": "20", "--points": "60"}

        def words(opts):
            return [w for k, v in opts.items() for w in [k, *v.split()]]

        def run(opts={}, reuse=first, to=out):
            err = lamina.run("profiles", d, "-o", to, *words({**common, **opts, **({"--reuse": str(reuse)} if reuse else {})}), say=None)
            assert reuse is None or ("its profiles are taken" in err) != ("measured again (" in err), err
            return "its profiles are taken" in err, err

        def same(a, b):
            x, y = lamina.read_table(a), lamina.read_table(b)
            assert set(x) == set(y), set(x) ^ set(y)
            for k in x:
                u, v = np.asarray(x[k]), np.asarray(y[k])
                assert u.dtype == v.dtype and np.array_equal(u, v, equal_nan=u.dtype.kind == "f"), k
            return len(x["index"])

        assert not run(reuse=None, to=first)[0]
        # the same request, and one that only stacks otherwise: the tables measuring gives
        for other in ({}, {"--overlay": "1 9", "--seed": "4", "--n-boot": "33", "--edges": "0 3 5 20"}):
            assert run(other)[0], other
            run(other, reuse=None, to=root / "again.h5")
            assert same(out, root / "again.h5") >= 4
        # an earlier table with an overlay, and one restacked from it: nothing of their own stacks is left in the next
        run({"--overlay": "1 9"}, reuse=None, to=root / "over.h5")
        lamina.run("profiles", "--restack", root / "over.h5", "-o", root / "restacked.h5", say=None)
        for earlier in ("over.h5", "restacked.h5"):
            assert run(reuse=root / earlier)[0] and same(out, first), earlier
        assert run()[0]
        assert run(reuse=out)[0], "a table made from an earlier one is not taken"
        run(to=out)
        assert run(reuse=out, to=out)[0] and same(out, first), "the table read is the one written"
        # other settings
        for k, v in (("--points", "61"), ("--sample", "deep"), ("--definition", "ridge"), ("--radius", "r_eff"), ("--keep-overlaps", ""),
                     ("--smooth-mpc", "1.7"), ("--gate", "ellipsoid"), ("--footprint", "7"), ("--box-mpc", "63")):
            assert not run({k: v})[0], k
        assert not run()[0], "the other footprint's catalogue took this one's place"
        run(reuse=None, to=first)
        assert run()[0]
        # each grid written again with the same size, whatever its date
        for g in grids:
            for when in (old + 5, old - 5):
                os.utime(g, (when, when))
                assert not run()[0], g.name
            os.utime(g, (old, old))
            if g is grids[0]:                        # (its catalogue was built again, too)
                run(reuse=None, to=first)
            assert run()[0], g.name
        hidden = grids[3].read_bytes()
        grids[3].unlink()
        assert not run()[0], "a grid that is gone"
        grids[3].write_bytes(hidden)
        # a grid changed a moment ago: it could change again within its date's resolution
        assert not run(reuse=None, to=root / "fresh.h5")[0] and not run(reuse=root / "fresh.h5")[0], "a grid of this second"
        age()
        assert run()[0]
        with h5py.File(d / "combined_099.hdf5", "r+") as f:
            f["Header"].attrs["Redshift"] = 0.1
        assert not run()[0], "another redshift"
        with h5py.File(d / "combined_099.hdf5", "r+") as f:
            f["Header"].attrs["Redshift"] = 0.0
        assert run()[0]
        # the table: from another program, without the note of what it was made from, older than the grids, cut short, absent
        note = lamina.read_table(first)["@made_from"]
        bad = root / "bad.h5"
        for change in ("program", "no note", "older", "averaged", "cut", "absent"):
            shutil.copy2(first, bad)
            with h5py.File(bad, "r+") as f:
                if change == "program":
                    size = note.split(":")[1]
                    f.attrs["made_from"] = note.replace(f":{size}:", f":{int(size) + 1}:", 1)
                if change == "no note":
                    del f.attrs["made_from"]
                if change == "averaged":
                    f.attrs["profile_coarsen"] = 2
            if change == "older":
                os.utime(bad, (old - 9, old - 9))
            if change == "cut":
                bad.write_bytes(bad.read_bytes()[:20000])
            if change == "absent":
                bad.unlink()
            taken, err = run(reuse=bad)
            assert not taken and same(out, first), (change, err)
        # the catalogue built again
        cat = Path(lamina.read_table(first)["@catalogue"])
        os.utime(cat, (old, old))
        assert not run()[0], "another catalogue"
        # the script: the second run says so and draws the same numbers; --measure measures
        script = [sys.executable, str(REPO / "python/plot/plot_void_profile_evolution.py"), "--sim", "SYN", "--data-root", str(root),
                  "--out", str(root / "figs"), "--smooth-mpc", "2", "--rv-range", "0", "20", *words(common)]
        env = {**os.environ, "LAMINA_FIGURES_ROOT": _FIGS_TMP, "MPLBACKEND": "Agg"}
        tables = []
        for extra, taken in (([], False), ([], True), (["--measure"], False)):
            p = subprocess.run(script + extra, capture_output=True, text=True, timeout=600, env=env)
            assert p.returncode == 0 and ("(saved results)" in p.stdout) == taken, (extra, p.stdout[-600:], p.stderr[-400:])
            tables.append((root / "figs/profile_fits.json").read_text())
        assert tables[0] == tables[1] == tables[2]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_help_text():
    """The launcher-facing help has no '--' outside flag names (the house rule for shown text)."""
    out = subprocess.run([sys.executable, str(REPO / "python" / "plot" / "plot_void_profile_evolution.py"), "--help"],
                         capture_output=True, text=True, timeout=120,
                         env={**os.environ, "LAMINA_FIGURES_ROOT": _FIGS_TMP})
    assert out.returncode == 0, out.stderr[-400:]
    assert " -- " not in out.stdout and "--rv-range" in out.stdout and "--replot" in out.stdout, out.stdout[-400:]


# ---------------------------------------------------------------- data-backed
def t_tng100_z0():
    """The script on TNG100-3-Dark z = 0 under LAMINA_DATA_ROOT (into a temp folder): voids profiled, fits converged,
    the interior single-stream fractions between 0 and 1 with r < 0.5 R_v at least as single-stream as r < R_v."""
    from dtfelib import cli
    sim = "TNG100-3-Dark"
    snapdir = cli.sim_dir(sim, data_root()) / "snapdir_099"
    if not (snapdir / "ps_output.a_streams").is_file():
        raise Skip(f"{snapdir} not on disk")
    tmp = Path(tempfile.mkdtemp(prefix="profiles_tng_"))
    try:
        env = {**os.environ, "LAMINA_SIM": sim, "LAMINA_FIGURES_ROOT": str(tmp), "MPLBACKEND": "Agg"}
        out = subprocess.run([sys.executable, str(REPO / "python" / "plot" / "plot_void_profile_evolution.py"),
                              "--sim", sim, "--snaps", "99", "--out", str(tmp / "o"), "--n-boot", "50"],
                             capture_output=True, text=True, timeout=1200, env=env)
        assert out.returncode == 0, (out.stdout[-600:], out.stderr[-600:])
        doc = json.loads((tmp / "o" / "profile_fits.json").read_text())
        assert sum(r["ok"] for r in doc["fits"]) >= 2, doc["fits"]
        o = doc["overlay"][0]
        a, b = o["f_ss_lt_0.5Rv"]["mean"], o["f_ss_lt_1Rv"]["mean"]
        assert o["count"] >= 10 and 0 < b <= a <= 1 and 0 < o["single_box"] < 1, o
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    print("=" * 60)
    print(" void-profile evolution + HSW fits tests")
    print("=" * 60)
    print("synthetic:")
    check("plot_void_profile_evolution.py on two synthetic snapshots: files, per-snapshot caches, single-stream box and interior fractions exact, strict JSON, --replot without grids gives the same tables, the _deep tag", t_script_synthetic)
    check("lamina profiles --reuse and the script's second run: an earlier table only where it was made from these files with these settings", t_reuse)
    check("plot_void_profile_evolution.py --help: no ' -- ' in the shown text", t_help_text)
    print("data-backed:")
    check("TNG100-3-Dark z = 0 (LAMINA_DATA_ROOT): fits, interior single-stream fractions ordered", t_tng100_z0)
    print("-" * 60)
    print(f"RESULT: {len(PASS)} passed, {len(FAIL)} failed")
    if SKIP:
        print(f"({len(SKIP)} skipped)")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
