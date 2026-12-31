#!/usr/bin/env python3
"""The exact momentum and density gradient the runs deposit themselves ('--field momentum_a densityGradient_a': '.a_momentum',
'.a_denGrad'; both binaries, 3D, the exact CPU deposit), and how lamina run, lamina meanfield and Explore take them.
On a Zel'dovich pancake (tests/generate_ps_test_data.py, 16^3 particles, box 100 Mpc):
  * additivity: the 32^3 grids averaged over 2^3 blocks are the 16^3 grids (they are cell averages, exactly);
  * the bulk flow: velocities + c change the momentum by (rho/rho_bar) c cell by cell, the density not at all;
  * PS-DTFE's box mean of the momentum is the particles' mean velocity; on the unjittered pancake its density gradient
    has no y or z part (to rounding), and every x row of gx dx sums to
    zero (a periodic gradient);
  * standard DTFE: the projected-face moments (exact_proj.h) give the r3d clip's bytes (LAMINA_TEST_EXACT_R3D=1), a
    2x2x2 split the single domain's bytes (the double pair: to 1e-11, as its density does); the other grids keep their
    bytes with and without the extras;
  * the refusals (sampled, PS-DTFE's density gradient without the face sums) and '--exact-extras-cpu-only', which
    turns each into a note that leaves the field out;
  * lamina run: MEAN_FIELD_EXTRA's momentum and density_gradient join FIELDS with the flag (a FIELDS naming either
    stays as given), the run writes them, lamina meanfield keeps them (also with --force) and Explore lists them; a
    run recorded without them stays up to date and the mean-field step makes them from the grids, one recorded with
    them stays up to date once they are no longer asked for; lamina diskplan counts each once;
  * each extra asked for alone or beside the density only, in one domain and split 2x2x2, gives the full run's grids.
Usage:  python3 tests/py_exact_extras_test.py      (exit 0 = pass; needs make DTFE PS-DTFE lamina; LAMINA_TEST_PRECISION=double
        runs it on the double pair)"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_exact_extras_", paths=("python", "tests"), mpl_agg=False))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
DOUBLE = os.environ.get("LAMINA_TEST_PRECISION", "single") == "double"   # the double pair (tests/precision.sh)
BINS = {"st": REPO / ("DTFE-double" if DOUBLE else "DTFE"), "ps": REPO / ("PS-DTFE-double" if DOUBLE else "PS-DTFE")}
BOX = 100.0
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("DTFE_", "LAMINA_")) or k.startswith("LAMINA_SWEEP_ONLY")}
ENV.update({"OMP_NUM_THREADS": "2", "LC_ALL": "C", "LAMINA_PRECISION": "double" if DOUBLE else "single"})
ENV["LAMINA_CACHE_DIR"] = str(TMP / "cache")                              # (else the runs' times go to the user's own list)


def need():
    for b in (LAMINA, *BINS.values()):
        if not b.is_file():
            raise Skip(f"{b} is not built (make DTFE PS-DTFE lamina)")


def snapshot(name, jitter=0.05, shift=None, random_vel=False):
    """The pancake snapshot '<TMP>/<name>.hdf5' (made once): jitter 0 = the unjittered lattice; shift = a velocity
    added to every particle; random_vel = random velocities."""
    p = TMP / f"{name}.hdf5"
    if p.exists():
        return p
    subprocess.run([sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out", str(p), "--n", "16",
                    "--box", str(BOX), "--jitter-frac", str(jitter), "--seed", "5"], check=True, capture_output=True)
    if shift is not None or random_vel:
        import h5py
        with h5py.File(p, "r+") as f:
            v = f["PartType1/Velocities"]
            a = v[...].astype(np.float64)
            if random_vel:
                a = np.random.default_rng(7).normal(0.0, 200.0, a.shape)
            if shift is not None:
                a = a + np.asarray(shift, np.float64)
            v[...] = a.astype(v.dtype)
    return p


def run(b, snap, out, grid, fields=("density_a", "velocity_a", "momentum_a", "densityGradient_a"), extra=(), env=None,
        ok=True):
    """One run of a binary ('st' or 'ps') on snap to TMP/out; returns the process (stdout + stderr in .stdout)."""
    cmd = [str(BINS[b]), str(snap), str(TMP / out), "--grid", str(grid), "--periodic", "--input-format", "105",
           "--mpc-unit", "1", "--field", *fields, *extra]
    pr = subprocess.run(cmd, env={**ENV, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        timeout=600)
    if ok:
        assert pr.returncode == 0, (cmd, pr.stdout[-2500:])
    return pr


def grid(out, sfx, n, c=1):
    p = TMP / f"{out}.{sfx}"
    a = np.fromfile(p, dtype=np.float64 if p.stat().st_size == 8 * n ** 3 * c else np.float32)   # the pair's precision
    return a.reshape((n, n, n, c)) if c > 1 else a.reshape((n, n, n))


def same(a, b, sfx, n, c):
    """The same bytes in the single pair; in the double pair the same to rounding (1e-11 relative: there the r3d clip
    and a split differ in the last bits for every grid, the density too)."""
    if not DOUBLE:
        return (TMP / f"{a}.{sfx}").read_bytes() == (TMP / f"{b}.{sfx}").read_bytes()
    return rel(grid(a, sfx, n, c), grid(b, sfx, n, c).astype(np.float64)) < 1e-11


def block(a, f=2):
    g = a.shape[0] // f
    return a.reshape((g, f, g, f, g, f) + a.shape[3:]).astype(np.float64).mean(axis=(1, 3, 5))


def rel(a, b):
    return float(np.abs(np.asarray(a, np.float64) - b).max() / max(np.abs(b).max(), 1e-300))


def t_additivity():
    need()
    snap = snapshot("pancake")
    for b in BINS:
        run(b, snap, f"{b}16", 16)
        run(b, snap, f"{b}32", 32)
        for sfx in ("a_momentum", "a_denGrad"):
            r = rel(block(grid(f"{b}32", sfx, 32, 3)), grid(f"{b}16", sfx, 16, 3))
            assert r < 2e-6, (b, sfx, r)


def t_bulk_flow():
    need()
    c = (30.0, -20.0, 10.0)
    snap, shifted = snapshot("pancake"), snapshot("pancake_shift", shift=c)
    for b in BINS:
        run(b, snap, f"{b}b", 32)
        run(b, shifted, f"{b}bc", 32)
        d, dc = grid(f"{b}b", "a_den", 32), grid(f"{b}bc", "a_den", 32)
        assert np.array_equal(d, dc), (b, "the density moved")
        want = (d / d.mean())[..., None].astype(np.float64) * np.asarray(c)
        got = grid(f"{b}bc", "a_momentum", 32, 3).astype(np.float64) - grid(f"{b}b", "a_momentum", 32, 3)
        r = rel(got, want)
        assert r < 5e-5, (b, r)
        assert np.array_equal(grid(f"{b}b", "a_denGrad", 32, 3), grid(f"{b}bc", "a_denGrad", 32, 3)), b


def t_ps_pancake():
    need()
    import h5py
    snap = snapshot("random_vel", jitter=0.0, random_vel=True)
    with h5py.File(snap, "r") as f:
        vp = f["PartType1/Velocities"][...].astype(np.float64).mean(axis=0)
    run("ps", snap, "psr", 16)
    m = grid("psr", "a_momentum", 16, 3).astype(np.float64).mean(axis=(0, 1, 2))
    assert np.abs(m - vp).max() < 1e-4 * np.abs(vp).max() + 1e-6, (m, vp)
    flat = snapshot("flat", jitter=0.0)
    for n in (16, 32):
        run("ps", flat, f"psf{n}", n)
        g = grid(f"psf{n}", "a_denGrad", n, 3).astype(np.float64)
        gx_rms = np.sqrt((g[..., 0] ** 2).mean())
        assert np.abs(g[..., 1:]).max() <= (1e-11 if DOUBLE else 1e-7) * gx_rms, (n, np.abs(g[..., 1:]).max())     # (sums of whole numbers: a unit or two)
        rows = np.abs(g[..., 0].sum(axis=0) * BOX / n).max()
        assert gx_rms > 0.05 and rows < 1e-4 * gx_rms * n, (n, gx_rms, rows)


def t_standard_identities():
    need()
    snap = snapshot("pancake")
    whole = {"LAMINA_STD_SWEEP": "0"}                                      # (one partition, not the sweep)
    run("st", snap, "stp", 32, env=whole)
    run("st", snap, "str3d", 32, env={**whole, "LAMINA_TEST_EXACT_R3D": "1"})
    run("st", snap, "stsplit", 32, extra=("--partition", "2", "2", "2"))
    run("st", snap, "stsweep", 32)
    for sfx, c in (("a_momentum", 3), ("a_denGrad", 3), ("a_den", 1), ("a_vel", 3)):
        assert same("stp", "str3d", sfx, 32, c), ("r3d", sfx)
        assert same("stp", "stsplit", sfx, 32, c), ("split", sfx)
        assert rel(grid("stsweep", sfx, 32, c), grid("stp", sfx, 32, c)) < 1e-5, ("sweep", sfx)
    for b in BINS:
        run(b, snap, f"{b}plain", 32, fields=("density_a", "velocity_a"))
        run(b, snap, f"{b}with", 32)
        # (beside a density-weighted field the smallest tetrahedra go to their cells directly: the same to rounding)
        for sfx, c in (("a_den", 1), ("a_vel", 3)):
            assert rel(grid(f"{b}plain", sfx, 32, c), grid(f"{b}with", sfx, 32, c)) < 1e-6, (b, sfx)
    run("ps", snap, "pssplit", 32, extra=("--partition", "2", "2", "2"))
    for sfx in ("a_momentum", "a_denGrad"):
        assert rel(grid("pssplit", sfx, 32, 3), grid("pswith", sfx, 32, 3)) < 1e-5, sfx


def t_alone_and_split():
    """Each extra asked for alone or beside the density only, in one domain and split 2x2x2: the grids of the full
    run (a split PS-DTFE run once handed on the momentum's sums only beside the velocity: an all-zero file)."""
    need()
    snap = snapshot("pancake")
    for b in BINS:
        run(b, snap, f"{b}full", 16)
        for label, fields in (("m", ("momentum_a",)), ("dm", ("density_a", "momentum_a")), ("g", ("densityGradient_a",)),
                              ("dg", ("density_a", "densityGradient_a"))):
            for split in ((), ("--partition", "2", "2", "2")):
                out = f"{b}{label}{'s' if split else ''}"
                run(b, snap, out, 16, fields=fields, extra=split)
                for sfx, w in (("a_momentum", "momentum_a"), ("a_denGrad", "densityGradient_a")):
                    if w not in fields:
                        continue
                    got, want = grid(out, sfx, 16, 3), grid(f"{b}full", sfx, 16, 3)
                    assert np.abs(got).max() > 0, (b, out, sfx, "all zero")
                    assert rel(got, want.astype(np.float64)) < 1e-5, (b, out, sfx, rel(got, want))


def t_disk_plan():
    """lamina diskplan counts an extra the run deposits once (as the run's), one it leaves to meanfield once (as the
    mean-field step's)."""
    need()
    snap = snapshot("pancake")
    for b in BINS:
        base = [str(BINS[b]), str(snap), str(TMP / f"dp{b}"), "--grid", "16", "--periodic", "--input-format", "105",
                "--mpc-unit", "1", "--field", "density_a", "velocity_a"]
        for with_run in (True, False):
            cmd = base + (["momentum_a", "densityGradient_a", "--exact-extras-cpu-only"] if with_run else [])
            pr = subprocess.run([str(LAMINA), "diskplan", "--extra", "momentum density_gradient", "--", *cmd],
                                capture_output=True, text=True, timeout=300, env=ENV)
            assert pr.returncode == 0, pr.stdout + pr.stderr
            for sfx in (".a_momentum", ".a_denGrad"):
                rows = [ln.split("\t") for ln in pr.stdout.splitlines()
                        if ln.startswith("DISK-PLAN\t") and ln.split("\t")[4].endswith(sfx)]
                assert len(rows) == 1 and rows[0][2] == ("run" if with_run else "meanfield-extra"), (b, with_run, sfx, rows)


def t_refusals_and_flag():
    need()
    snap = snapshot("pancake")
    for b in BINS:
        pr = run(b, snap, f"{b}samp", 16, extra=("--sampled",), ok=False)
        assert pr.returncode != 0 and "the exact" in pr.stdout and "lamina meanfield" in pr.stdout, (b, pr.stdout[-1500:])
        pr = run(b, snap, f"{b}samp", 16, extra=("--sampled", "--exact-extras-cpu-only"))
        assert "this run leaves out 'momentum_a' and 'densityGradient_a'" in pr.stdout, (b, pr.stdout[-1500:])
        assert not (TMP / f"{b}samp.a_momentum").exists() and not (TMP / f"{b}samp.a_denGrad").exists(), b
        assert (TMP / f"{b}samp.a_den").exists(), b
    pr = run("ps", snap, "pspt", 16, extra=("--per-tet-gradient",), ok=False)
    assert pr.returncode != 0 and "face sums" in pr.stdout, pr.stdout[-1500:]
    pr = run("ps", snap, "pspt", 16, extra=("--per-tet-gradient", "--exact-extras-cpu-only"))
    assert "this run leaves out 'densityGradient_a'" in pr.stdout, pr.stdout[-1500:]
    assert (TMP / "pspt.a_momentum").exists() and not (TMP / "pspt.a_denGrad").exists()
    pr = run("st", snap, "stngp", 16, extra=("--tsc",), ok=False)
    assert pr.returncode != 0 and "DTFE interpolation" in pr.stdout, pr.stdout[-1500:]


# ---- lamina run, lamina meanfield, Explore

SIM, SNAP = "PAR-1-Dark", "099"


def root_with_snapshot(name):
    root = TMP / name
    shutil.rmtree(root, ignore_errors=True)
    d = root / SIM / f"snapdir_{SNAP}"
    d.mkdir(parents=True)
    subprocess.run([sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out",
                    str(d / f"combined_{SNAP}.hdf5"), "--n", "16", "--box", "40000", "--crossed-waves", "--seed", "3"],
                   check=True, capture_output=True)
    return root, d


def drive(script, root, env):
    e = {**ENV, "LAMINA_DATA_ROOT": str(root), "LAMINA_BIN": str(LAMINA), "THREADS": "2", "SPACE_CHECK": "0",
         "PYTHON": sys.executable, "KEEP_TESSELLATION": "0", "VOIDS": "0", "BRICK_GRIDS": "0", **env}
    sh = [shutil.which("bash") or "bash"] if sys.platform == "win32" else []   # (Windows runs no '#!' file itself)
    pr = subprocess.run([*sh, str(REPO / "scripts" / script), "-s", SIM, "-g", "16", SNAP], cwd=REPO, env=e,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
    assert pr.returncode == 0, (script, env, pr.stdout[-3000:])
    return pr.stdout


def running(text):
    return [ln for ln in text.splitlines() if ln.startswith("RUNNING:")]


def explore_fields(root):
    pr = subprocess.run([str(LAMINA), "explore", "outputs", "--root", str(root)], capture_output=True, text=True,
                        timeout=300)
    assert pr.returncode == 0, pr.stderr[-1500:]
    outs = json.loads(pr.stdout)
    assert len(outs) >= 1, outs
    return outs


def t_driver():
    need()
    for script, prefix in (("run_dtfe.sh", "output"), ("run_ps_dtfe.sh", "ps_output")):
        root, d = root_with_snapshot(f"drv_{prefix}")
        mf = {"MEAN_FIELD_EXTRA": "momentum, density_gradient"}
        text = drive(script, root, mf)
        r = running(text)
        assert len(r) == 1 and " momentum_a densityGradient_a --exact-extras-cpu-only " in r[0] + " ", r
        for sfx in ("a_momentum", "a_denGrad"):
            assert (d / f"{prefix}.{sfx}").exists(), (script, sfx)
        assert "the run deposited density_gradient and momentum itself (exact)" in text, text[-2500:]
        man = json.loads((d / f"{prefix}.manifest.json").read_text())
        assert "a_momentum" not in json.dumps(man.get("meanfield", {})), man.get("meanfield")
        assert "a_momentum" in man["run"]["files"] and "a_denGrad" in man["run"]["files"], sorted(man["run"]["files"])
        listed = json.dumps(explore_fields(root))
        assert '"momentum"' in listed and '"density_gradient"' in listed, listed[:2000]
        # dtfelib.io sees them too
        sys.path.insert(0, str(REPO / "python"))
        from dtfelib import io
        got = io.mean_field_files(d / f"{prefix}.a_vel", 0.0)
        assert {"momentum", "density_gradient"} <= set(got), got
        # a second run: up to date; lamina meanfield --force keeps the run's bytes
        before = (d / f"{prefix}.a_momentum").read_bytes()
        text = drive(script, root, mf)
        assert "Up to date: " in text and not running(text), text[-2000:]
        pr = subprocess.run([str(LAMINA), "meanfield", str(d / prefix), "--extra", "momentum density_gradient",
                             "--no-defaults", "--force"], capture_output=True, text=True, timeout=300)
        assert pr.returncode == 0 and "itself (exact)" in pr.stdout, pr.stdout + pr.stderr
        assert (d / f"{prefix}.a_momentum").read_bytes() == before
        # FIELDS naming one of them: the caller's, as given (no flag, the other one from the grids)
        root2, d2 = root_with_snapshot(f"drvf_{prefix}")
        text = drive(script, root2, {**mf, "FIELDS": "density_a velocity_a momentum_a"})
        r = running(text)
        assert len(r) == 1 and "--exact-extras-cpu-only" not in r[0] and "densityGradient_a" not in r[0], r
        assert (d2 / f"{prefix}.a_momentum").exists() and (d2 / f"{prefix}.a_denGrad").exists(), script
        # a run recorded without them stays up to date; the mean-field step makes them from the grids
        root3, d3 = root_with_snapshot(f"drvo_{prefix}")
        drive(script, root3, {})
        assert not (d3 / f"{prefix}.a_momentum").exists()
        text = drive(script, root3, {"MEAN_FIELD_EXTRA": "momentum"})
        assert "Up to date: " in text and "that run did not deposit momentum_a" in text and not running(text), \
            text[-2500:]
        man = json.loads((d3 / f"{prefix}.manifest.json").read_text())
        assert (d3 / f"{prefix}.a_momentum").exists() and "a_momentum" in json.dumps(man.get("meanfield", {})), man
        # and the other way: a run that deposited them serves a command that no longer asks for them
        text = drive(script, root, {})
        assert "Up to date: " in text and not running(text), text[-2500:]
    # PS-DTFE without the face sums: the run leaves the density gradient out, the mean-field step makes it
    root4, d4 = root_with_snapshot("drv_ps_pertet")
    text = drive("run_ps_dtfe.sh", root4, {"MEAN_FIELD_EXTRA": "density_gradient", "FACE_GRADIENT": "0"})
    assert "this run leaves out 'densityGradient_a'" in text, text[-2500:]
    man = json.loads((d4 / "ps_output.manifest.json").read_text())
    assert "a_denGrad" not in man["run"]["files"] and "a_denGrad" in json.dumps(man.get("meanfield", {})), man


check("additivity: 32^3 block averages are the 16^3 grids (momentum, density gradient; both binaries)", t_additivity)
check("the bulk flow: + c moves the momentum by (rho/rho_bar) c, not the density or its gradient", t_bulk_flow)
check("PS-DTFE: box mean momentum = particles' mean velocity; the unjittered pancake's gradient is along x and "
      "periodic", t_ps_pancake)
check("standard DTFE: r3d's bytes, a 2x2x2 split's bytes, the sweep's grids to rounding; the others unchanged by the extras (both binaries)",
      t_standard_identities)
check("each extra alone or beside the density only, one domain and split 2x2x2: the full run's grids", t_alone_and_split)
check("lamina diskplan counts each extra once (the run's or the mean-field step's)", t_disk_plan)
check("refusals (sampled, PS without the face sums, other methods) and --exact-extras-cpu-only's notes", t_refusals_and_flag)
check("lamina run + meanfield + Explore: MEAN_FIELD_EXTRA's exact pair from the run, kept, listed, older runs "
      "up to date", t_driver)
raise SystemExit(summary())
