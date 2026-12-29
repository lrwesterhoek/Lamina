#!/usr/bin/env python3
"""PS-DTFE's density-weighted velocity and its derivatives (Hahn, Angulo & Abel 2015: the streams at a point weighted
by their density, v_rho = sum rho_s v_s / sum rho_s): '--field velocityRho_a divergenceRho_a shearRho_a
vorticityRho_a' -> '.a_velRho', '.a_velDivRho', '.a_velShearRho', '.a_velVortRho' (3D, the exact CPU deposit; the
derivatives also need the face sums), and lamina run's PS_DENSITY_WEIGHTED.
On a Zel'dovich pancake (tests/generate_ps_test_data.py, 16^3 particles, box 100 Mpc):
  * velRho times the density is the exact momentum (momentum_a) cell by cell;
  * the bulk flow: velocities + c move velRho by c and leave its divergence, shear and vorticity as they were;
  * on the unjittered pancake (a flow along x only) the vorticity and the shear's off-diagonal parts are zero and
    each x row of the divergence sums to zero (a periodic derivative);
  * a 2x2x2 split gives the single domain's grids;
  * on an unperturbed lattice (uniform density, one stream) with a sine velocity, velRho is velocity_a and the
    divergence, shear and vorticity are the volume-weighted ones (velDiv_a, velShear_a, velVort_a);
  * refusals: standard DTFE, the sampled deposit, the derivatives without the face sums; '--exact-extras-cpu-only'
    turns each into a note;
  * lamina run: PS_DENSITY_WEIGHTED adds the words to FIELDS with the flag, and the run writes the files.
Usage:  python3 tests/py_density_weighted_test.py   (exit 0 = pass; needs make DTFE PS-DTFE lamina;
        LAMINA_TEST_PRECISION=double runs it on the double pair)"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_density_weighted_", paths=("python", "tests"), mpl_agg=False))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
DOUBLE = os.environ.get("LAMINA_TEST_PRECISION", "single") == "double"
BINS = {"st": REPO / ("DTFE-double" if DOUBLE else "DTFE"), "ps": REPO / ("PS-DTFE-double" if DOUBLE else "PS-DTFE")}
BOX = 100.0
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("DTFE_", "LAMINA_")) or k.startswith("LAMINA_SWEEP_ONLY")}
ENV.update({"OMP_NUM_THREADS": "2", "LC_ALL": "C", "LAMINA_PRECISION": "double" if DOUBLE else "single"})
RHO = ("velocityRho_a", "divergenceRho_a", "shearRho_a", "vorticityRho_a")
TOL = 1e-12 if DOUBLE else 1e-5


def need():
    for b in (LAMINA, *BINS.values()):
        if not b.is_file():
            raise Skip(f"{b} is not built (make DTFE PS-DTFE lamina)")


def snapshot(name, jitter=0.05, shift=None, amplitude=None, sine=None):
    """'<TMP>/<name>.hdf5' (made once). jitter 0 = the unjittered lattice; amplitude 0 = no displacement; shift = a
    velocity added to every particle; sine = amplitude of a velocity v = A (sin 2pi y/L, sin 2pi z/L, sin 2pi x/L)
    at each particle's position (which replaces the pancake's velocities)."""
    p = TMP / f"{name}.hdf5"
    if p.exists():
        return p
    cmd = [sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out", str(p), "--n", "16",
           "--box", str(BOX), "--jitter-frac", str(jitter), "--seed", "5"]
    if amplitude is not None:
        cmd += ["--amplitude-factor", str(amplitude)]
    subprocess.run(cmd, check=True, capture_output=True)
    if shift is not None or sine is not None:
        import h5py
        with h5py.File(p, "r+") as f:
            v = f["PartType1/Velocities"]
            a = v[...].astype(np.float64)
            if sine is not None:
                x = f["PartType1/Coordinates"][...].astype(np.float64) * 2.0 * np.pi / BOX
                a = sine * (np.sin(x[:, [1, 2, 0]]) + 0.5 * np.cos(x[:, [2, 0, 1]]) + 0.7 * np.sin(x))
            if shift is not None:
                a = a + np.asarray(shift, np.float64)
            v[...] = a.astype(v.dtype)
    return p


def run(b, snap, out, grid, fields=("density_a", "velocity_a", "momentum_a", *RHO), extra=(), env=None, ok=True):
    cmd = [str(BINS[b]), str(snap), str(TMP / out), "--grid", str(grid), "--periodic", "--input-format", "105",
           "--mpc-unit", "1", "--field", *fields, *extra]
    pr = subprocess.run(cmd, env={**ENV, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        timeout=600)
    if ok:
        assert pr.returncode == 0, (cmd, pr.stdout[-2500:])
    return pr


def grid(out, sfx, n, c=1):
    p = TMP / f"{out}.{sfx}"
    a = np.fromfile(p, dtype=np.float64 if p.stat().st_size == 8 * n ** 3 * c else np.float32)
    return (a.reshape((n, n, n, c)) if c > 1 else a.reshape((n, n, n))).astype(np.float64)


def rel(a, b):
    return float(np.abs(np.asarray(a, np.float64) - b).max() / max(np.abs(b).max(), 1e-300))


def scale(*arrays):
    return max(float(np.abs(a).max()) for a in arrays)


def t_momentum():
    need()
    run("ps", snapshot("pancake"), "pm", 16)
    d, v, m = grid("pm", "a_den", 16), grid("pm", "a_velRho", 16, 3), grid("pm", "a_momentum", 16, 3)
    # momentum_a is in units of the mean density: rho/rho_bar v
    r = rel(v * (d / d.mean())[..., None], m)
    assert r < 10 * TOL, r


def t_bulk_flow():
    need()
    c = (30.0, -20.0, 10.0)
    run("ps", snapshot("pancake"), "pb", 16)
    run("ps", snapshot("pancake_shift", shift=c), "pbc", 16)
    v, vc = grid("pb", "a_velRho", 16, 3), grid("pbc", "a_velRho", 16, 3)
    r = float(np.abs(vc - v - np.asarray(c)).max()) / scale(v)
    assert r < (1e-7 if DOUBLE else 1e-4), r     # the fixed-point sums' units (2^-29 .. 2^-48) round the shift
    for sfx, k in (("a_velDivRho", 1), ("a_velShearRho", 5), ("a_velVortRho", 3)):
        a, ac = grid("pb", sfx, 16, k), grid("pbc", sfx, 16, k)
        r = float(np.abs(ac - a).max()) / scale(grid("pb", "a_velDivRho", 16))
        assert r < 1e-3, (sfx, r)     # the face quotients M/R carry the shift's rounding (c / |v| ~ 0.1)


def t_pancake():
    need()
    run("ps", snapshot("flat", jitter=0.0), "pf", 16)
    div = grid("pf", "a_velDivRho", 16)
    s = scale(div)
    assert s > 0, "a zero divergence"
    vort = grid("pf", "a_velVortRho", 16, 3)
    assert float(np.abs(vort).max()) < 1e-4 * s, float(np.abs(vort).max()) / s
    shear = grid("pf", "a_velShearRho", 16, 5)
    # the shear's 5 components: xx, xy, xz, yy, yz of the trace-free part (web_fields velocityShear)
    off = float(np.abs(shear[..., [1, 2, 4]]).max())
    assert off < 1e-4 * s, off / s
    assert rel(shear[..., 0], 2.0 / 3.0 * div) < 1e-4 and rel(shear[..., 3], -div / 3.0) < 1e-4
    assert float(div.std(axis=(1, 2)).max()) < 1e-4 * s     # a function of x alone (axis 0 = x)
    rows = float(np.abs(div.sum(axis=0)).max())
    assert rows < 1e-4 * s * 16, rows / s


def t_split():
    need()
    snap = snapshot("pancake")
    run("ps", snap, "p1", 16)
    run("ps", snap, "p8", 16, extra=("--partition", "2", "2", "2"))
    s = scale(grid("p1", "a_velDivRho", 16))
    for sfx, k in (("a_velRho", 3), ("a_velDivRho", 1), ("a_velShearRho", 5), ("a_velVortRho", 3)):
        a = grid("p1", sfx, 16, k)
        assert np.abs(a).max() > 0, (sfx, "all zero")
        r = float(np.abs(grid("p8", sfx, 16, k) - a).max()) / (scale(a) if k == 3 and sfx == "a_velRho" else s)
        assert r < 1e-5, (sfx, r)
    # each asked for alone
    for f in RHO:
        run("ps", snap, f"alone_{f}", 16, fields=(f,))
    for f, (sfx, k) in zip(RHO, (("a_velRho", 3), ("a_velDivRho", 1), ("a_velShearRho", 5), ("a_velVortRho", 3))):
        a = grid("p1", sfx, 16, k)
        r = float(np.abs(grid(f"alone_{f}", sfx, 16, k) - a).max()) / (scale(a) if sfx == "a_velRho" else s)
        assert r < 1e-5, (f, r)


def t_uniform():
    need()
    snap = snapshot("uniform_sine", jitter=0.0, amplitude=0.0, sine=150.0)
    run("ps", snap, "pu", 16, fields=("density_a", "velocity_a", "divergence_a", "shear_a", "vorticity_a", *RHO))
    d = grid("pu", "a_den", 16)
    assert rel(d, np.full_like(d, d.mean())) < 1e-5, "the density is not uniform"
    v = grid("pu", "a_vel", 16, 3)
    assert rel(grid("pu", "a_velRho", 16, 3), v) < 1e-5, rel(grid("pu", "a_velRho", 16, 3), v)
    div = grid("pu", "a_velDiv", 16)
    s = scale(div)
    for mine, theirs, k in (("a_velDivRho", "a_velDiv", 1), ("a_velShearRho", "a_velShear", 5),
                            ("a_velVortRho", "a_velVort", 3)):
        a, b = grid("pu", mine, 16, k), grid("pu", theirs, 16, k)
        r = float(np.abs(a - b).max()) / s
        assert r < 1e-4, (mine, r)
    assert float(np.abs(grid("pu", "a_velVortRho", 16, 3)).max()) > 0.1 * s, "no vorticity from the sine"


def t_refusals():
    need()
    snap = snapshot("pancake")
    pr = run("st", snap, "st", 16, fields=("density_a", "velocityRho_a"), ok=False)
    assert pr.returncode != 0 and "PS-DTFE" in pr.stdout, pr.stdout[-1500:]
    pr = run("ps", snap, "ps_samp", 16, extra=("--sampled",), ok=False)
    assert pr.returncode != 0 and "the exact" in pr.stdout, pr.stdout[-1500:]
    pr = run("ps", snap, "ps_samp", 16, extra=("--sampled", "--exact-extras-cpu-only"))
    assert "this run leaves out" in pr.stdout and "'velocityRho_a'" in pr.stdout, pr.stdout[-1500:]
    assert not (TMP / "ps_samp.a_velRho").exists() and (TMP / "ps_samp.a_den").exists()
    pr = run("ps", snap, "ps_pt", 16, extra=("--per-tet-gradient",), ok=False)
    assert pr.returncode != 0 and "face sums" in pr.stdout, pr.stdout[-1500:]
    pr = run("ps", snap, "ps_pt", 16, extra=("--per-tet-gradient", "--exact-extras-cpu-only"))
    assert "this run leaves out" in pr.stdout and "'divergenceRho_a'" in pr.stdout, pr.stdout[-1500:]
    assert (TMP / "ps_pt.a_velRho").exists() and (TMP / "ps_pt.a_momentum").exists()
    for sfx in ("a_velDivRho", "a_velShearRho", "a_velVortRho"):
        assert not (TMP / f"ps_pt.{sfx}").exists(), sfx
    pr = run("ps", snap, "ps_bare", 16, fields=("velocityRho",), ok=False)
    assert pr.returncode != 0, pr.stdout[-1500:]


SIM, SNAP = "PAR-1-Dark", "099"


def t_driver():
    """lamina run's run_ps_dtfe.sh with PS_DENSITY_WEIGHTED=all on a one-snapshot root: the four files beside the
    default grids; 'divergence' alone: that one only (and the velocity grid it needs is not added as a file)."""
    need()
    for setting, want in (("all", ("a_velRho", "a_velDivRho", "a_velShearRho", "a_velVortRho")),
                          ("divergence", ("a_velDivRho",))):
        root = TMP / f"drv_{setting}"
        shutil.rmtree(root, ignore_errors=True)
        d = root / SIM / f"snapdir_{SNAP}"
        d.mkdir(parents=True)
        subprocess.run([sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out",
                        str(d / f"combined_{SNAP}.hdf5"), "--n", "16", "--box", "40000", "--crossed-waves", "--seed",
                        "3"], check=True, capture_output=True)
        e = {**ENV, "LAMINA_DATA_ROOT": str(root), "LAMINA_BIN": str(LAMINA), "THREADS": "2", "SPACE_CHECK": "0",
             "PYTHON": sys.executable, "KEEP_TESSELLATION": "0", "VOIDS": "0", "BRICK_GRIDS": "0",
             "PS_DENSITY_WEIGHTED": setting, "LAMINA_CACHE_DIR": str(root / "cache")}
        sh = [shutil.which("bash") or "bash"] if sys.platform == "win32" else []
        pr = subprocess.run([*sh, str(REPO / "scripts" / "run_ps_dtfe.sh"), "-s", SIM, "-g", "16", SNAP], cwd=REPO,
                            env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        assert pr.returncode == 0, (setting, pr.stdout[-3000:])
        names = {p.name.split(".", 1)[1] for p in d.iterdir() if p.name.startswith("ps_output.")}
        for sfx in ("a_velRho", "a_velDivRho", "a_velShearRho", "a_velVortRho"):
            assert (sfx in names) == (sfx in want), (setting, sfx, sorted(names), pr.stdout[-2000:])
        assert "a_den" in names and "a_velDiv" in names, sorted(names)


def t_driver_left_out():
    """A run whose record lacks the four (an older version left them out on the GPU): the same command makes them, once."""
    need()
    root = TMP / "drv_without"
    d = root / SIM / f"snapdir_{SNAP}"
    d.mkdir(parents=True)
    subprocess.run([sys.executable, str(REPO / "tests" / "generate_ps_test_data.py"), "--out", str(d / f"combined_{SNAP}.hdf5"),
                    "--n", "16", "--box", "40000", "--crossed-waves", "--seed", "3"], check=True, capture_output=True)
    e = {**ENV, "LAMINA_DATA_ROOT": str(root), "THREADS": "2", "SPACE_CHECK": "0", "KEEP_TESSELLATION": "0", "VOIDS": "0",
         "BRICK_GRIDS": "0", "PS_DENSITY_WEIGHTED": "all", "LAMINA_CACHE_DIR": str(root / "cache")}
    there, ran = [], []
    for k in range(3):
        if k == 1:
            path = d / "ps_output.manifest.json"
            m = json.loads(path.read_text())
            for sfx in ("a_velRho", "a_velDivRho", "a_velShearRho", "a_velVortRho"):
                del m["run"]["files"][sfx]
                (d / f"ps_output.{sfx}").unlink()
            path.write_text(json.dumps(m))
        pr = subprocess.run([str(LAMINA), "run", "ps", "-s", SIM, "-g", "16", SNAP], cwd=REPO, env=e,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        assert pr.returncode == 0, (k, pr.stdout[-3000:])
        ran.append("RUNNING:" in pr.stdout)
        there.append((d / "ps_output.a_velVortRho").is_file())
    assert ran == [True, True, False] and there == [True] * 3, (ran, there)


check("velRho x density = the exact momentum", t_momentum)
check("the bulk flow: + c moves velRho by c, not its divergence, shear or vorticity", t_bulk_flow)
check("the unjittered pancake: no vorticity, no off-diagonal shear, periodic divergence rows", t_pancake)
check("a 2x2x2 split and each field alone give the single domain's grids", t_split)
check("uniform density, one stream: velRho = velocity_a, the derivatives = the volume-weighted ones", t_uniform)
check("refusals and --exact-extras-cpu-only's notes", t_refusals)
check("lamina run: PS_DENSITY_WEIGHTED=all writes the four grids", t_driver)
check("lamina run: the four that an older run left out are made by the same command", t_driver_left_out)
raise SystemExit(summary())
