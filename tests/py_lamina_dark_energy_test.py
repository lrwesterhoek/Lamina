"""Dark energy other than Lambda in lamina twin --code pm (src/analysis/expansion.cc) and in the tools that read the
twin's snapshots.
  * settings: --w0/--wa and --no-dark-energy in twin.json with the run's own sigma_8, in SWIFT's params.yml, and the
    refusals (Gadget-4, both together, an early dark energy).
  * growth: sigma_8 and the matched Lambda redshift against the second-order growth equation solved here in numpy.
  * a plane wave with w0 = -0.7, wa = -0.4 and with no dark energy follows its own Zel'dovich solution to z = 0, and
    past it with --continue (refused without the dark energy the snapshot was made with).
  * the snapshot header's DarkEnergyW0/Wa, OmegaCurvature and Sigma8, and 'lamina veldiv' taking H(z) from them.
Usage:  python3 tests/py_lamina_dark_energy_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy)"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok as check, setup, summary

TMP = Path(setup("lamina_dark_energy_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)

OM, OL, S8 = 0.3089, 0.6911, 0.8159


def lamina(*args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    p = subprocess.run([str(LAMINA), *map(str, args)], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


def rate(a, ol, w0, wa):
    return np.sqrt(OM / a**3 + ol * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a)))


def growth(a, ol=OL, w0=-1.0, wa=0.0):
    """D(a) (= a early) and g_p = a^3 E dD/da from D'' + (2 + dlnE/dlna) D' = 1.5 Om / (a^3 E^2) D in ln a (midpoint
    Runge-Kutta, 20000 steps from a = 1e-5)"""
    x, h = np.linspace(np.log(1e-5), np.log(a), 20001, retstep=True)

    def slope(t, y):
        s, e = np.exp(t), rate(np.exp(t), ol, w0, wa)
        w = w0 + wa * (1 - s)
        de = e * e - OM / s**3
        dlne = -1.5 * (OM / s**3 + (1 + w) * de) / (e * e)
        return np.array([y[1], 1.5 * OM / (s**3 * e * e) * y[0] - (2 + dlne) * y[1]])

    y = np.array([1e-5, 1e-5])
    for t in x[:-1]:
        y = y + h * slope(t + h / 2, y + h / 2 * slope(t, y))
    return y[0], a * a * rate(a, ol, w0, wa) * y[1]


small = ("--sim", "custom", "--box", "100", "--seed", "1", "--particles", "32", "--write-only")

# ---- settings, refusals and the growth ----
D1 = growth(1.0)[0]
for tag, args, kw in (("w", ("--w0", "-0.7", "--wa", "-0.4"), dict(w0=-0.7, wa=-0.4)),
                      ("none", ("--no-dark-energy",), dict(ol=0.0))):
    rc, log = lamina("twin", TMP / tag, *small, "--code", "pm", "--redshifts", "1,0", *args)
    js = json.loads((TMP / tag / "twin.json").read_text()) if rc == 0 else {}
    c = js.get("cosmology", {})
    want = S8 * growth(1.0, **kw)[0] / D1
    check(f"--code pm {' '.join(args)}: twin.json keeps the ICs' sigma_8 and records the run's own ({c.get('sigma_8_run')}, "
          f"here {want:.6f})", c.get("sigma_8") == S8 and abs(c.get("sigma_8_run", 0) - want) < 2e-5
          and c.get("Omega_L") == kw.get("ol", OL) and c.get("w0") == kw.get("w0", -1), log[-300:])
    m = re.search(r"z = 1: as much linear growth as the Lambda twin at z = ([\d.]+)", log)
    zl = float(m.group(1)) if m else np.nan
    d, dl = growth(0.5, **kw)[0], growth(1 / (1 + zl))[0] if m else np.nan
    check(f"  z = 1 matches the Lambda twin's growth at z = {zl:.4f} (D {d:.6f} and {dl:.6f})", abs(dl / d - 1) < 1e-5, log[-500:])
rc, log = lamina("twin", TMP / "lam", *small, "--code", "pm")
js = json.loads((TMP / "lam/twin.json").read_text())
check("without the options twin.json and the log say nothing of dark energy", rc == 0 and "w0" not in js["cosmology"]
      and "sigma_8_run" not in js["cosmology"] and "dark energy" not in log, log[-300:])
rc, log = lamina("twin", TMP / "sw", *small, "--code", "swift", "--w0", "-0.7", "--wa", "-0.4")
yml = (TMP / "sw/swift/params.yml").read_text() if rc == 0 else ""
check("--code swift: w_0 and w_a in params.yml", "\n  w_0: -0.7\n  w_a: -0.4\n" in yml, log[-300:])
for why, args in (("--w0 with Gadget-4", ("--w0", "-0.7")), ("--no-dark-energy with Gadget-4", ("--no-dark-energy",)),
                  ("--no-dark-energy with --w0", ("--code", "pm", "--no-dark-energy", "--w0", "-0.7")),
                  ("w0 + wa = -0.2 (dark energy already at the start)", ("--code", "pm", "--w0", "-0.7", "--wa", "0.5"))):
    rc, log = lamina("twin", TMP / "bad", *small, *args)
    check(f"refused: {why}", rc != 0, log[-200:])

# ---- a plane wave in each universe (as py_lamina_twin_test.py's) ----
n, L, a0, amp = 32, 100.0, 0.02, 0.01
q = np.stack(np.meshgrid(*[np.arange(n) * L / n] * 3, indexing="ij"), -1).reshape(-1, 3)
s0 = np.zeros_like(q)
s0[:, 0] = amp * np.sin(2 * np.pi * q[:, 0] / L)
for tag, args, kw in (("pw", ("--w0", "-0.7", "--wa", "-0.4"), dict(w0=-0.7, wa=-0.4)),
                      ("pn", ("--no-dark-energy",), dict(ol=0.0))):
    d0, g0 = growth(a0, **kw)
    (TMP / tag / "ics").mkdir(parents=True, exist_ok=True)
    with h5py.File(TMP / tag / "ics/ics.hdf5", "w") as f:
        h = f.create_group("Header")
        for k, v in (("BoxSize", L), ("Time", a0), ("Redshift", 1 / a0 - 1), ("NumFilesPerSnapshot", 1)):
            h.attrs[k] = v
        h.attrs["NumPart_ThisFile"] = h.attrs["NumPart_Total"] = np.array([0, n**3, 0, 0, 0, 0], np.uint64)
        h.attrs["MassTable"] = np.array([0, 1.0, 0, 0, 0, 0])
        g = f.create_group("PartType1")
        g["Coordinates"] = np.mod(q + s0, L).astype(np.float32)
        g["Velocities"] = (100 * a0**-1.5 * g0 / d0 * s0).astype(np.float32)
        g["ParticleIDs"] = np.arange(n**3, dtype=np.uint32)
    rc, log = lamina("twin", TMP / tag, *small[:-1], "--zstart", "49", "--redshifts", "0", "--code", "pm", "--reuse-ics", *args)
    snap = TMP / tag / "output/snapshot_000.hdf5"
    if rc != 0 or not snap.exists():
        check(f"the plane-wave run ({' '.join(args)})", False, log[-600:])
        continue
    with h5py.File(snap) as f:
        o = np.argsort(f["PartType1/ParticleIDs"][...])
        sx = f["PartType1/Coordinates"][...].astype(float)[o, 0] - q[:, 0]
        vx = f["PartType1/Velocities"][...].astype(float)[o, 0] / 100
        hd = {k: float(np.atleast_1d(v)[0]) for k, v in f["Header"].attrs.items() if np.size(v) == 1}
    sx -= L * np.round(sx / L)
    d1, g1 = growth(1.0, **kw)
    first = lambda y: np.abs(np.fft.rfft(y.reshape(n, n, n)[:, 0, 0])[1])
    gx, gv = first(sx) / first(d1 / d0 * s0[:, 0]), first(vx) / first(g1 / d0 * s0[:, 0])
    rc, log = lamina("twin", TMP / tag, *small[:-1], "--zstart", "49", "--redshifts", "-0.5", "--code", "pm", "--continue")
    rc2, log2 = lamina("twin", TMP / tag, *small[:-1], "--zstart", "49", "--redshifts", "-0.5", "--code", "pm", "--continue", *args)
    with h5py.File(TMP / tag / "output/snapshot_001.hdf5" if rc2 == 0 else snap) as f:
        o2 = np.argsort(f["PartType1/ParticleIDs"][...])
        s2 = f["PartType1/Coordinates"][...].astype(float)[o2, 0] - q[:, 0]
        a2 = float(np.atleast_1d(f["Header"].attrs["Time"])[0])
    s2 -= L * np.round(s2 / L)
    fwd = np.abs(np.fft.rfft(s2.reshape(n, n, n)[:, 0, 0])[1]) / np.abs(np.fft.rfft(s0[:, 0].reshape(n, n, n)[:, 0, 0])[1])
    want2 = growth(2.0, **kw)[0] / d0
    check(f"{' '.join(args)}: --continue refuses without them, and with them follows the wave to a = 2 (growth {fwd:.3f}, "
          f"Zel'dovich {want2:.3f})", rc != 0 and "dark energy" in log and rc2 == 0 and abs(a2 - 2) < 1e-9
          and abs(fwd / want2 - 1) < 0.01, log[-200:] + log2[-300:])
    lam = growth(1.0)[0] / growth(a0)[0] / (d1 / d0)
    check(f"{' '.join(args)}: a plane wave follows its own Zel'dovich solution to z = 0 (growth x {gx:.4f}, v {gv:.4f} of it; "
          f"Lambda's is {lam:.4f})", abs(gx - 1) < 0.005 and abs(gv - 1) < 0.005 and abs(lam - 1) > 0.05, log[-400:])
    s8 = S8 * d1 / D1
    check("  the header: Omega0, OmegaLambda, the equation of state, no curvature, its own Sigma8",
          abs(hd["Omega0"] - OM) < 1e-12 and hd["OmegaLambda"] == kw.get("ol", OL) and abs(hd["Sigma8"] - s8) < 2e-5
          and ((hd.get("DarkEnergyW0"), hd.get("DarkEnergyWa")) == (-0.7, -0.4) if "w0" in kw else
               "DarkEnergyW0" not in hd and hd.get("OmegaCurvature") == 0), str(hd))

# ---- a tool that takes H(z) and the growth rate from the header ----
N, Z = 32, 0.5
rng = np.random.default_rng(3)
d = rng.normal(0, 0.1, (N, N, N))
for tag, kw, extra in (("lcdm", {}, {}), ("w", dict(w0=-0.7, wa=-0.4), dict(DarkEnergyW0=-0.7, DarkEnergyWa=-0.4)),
                       ("none", dict(ol=0.0), dict(OmegaCurvature=0.0))):
    sd = TMP / "tools" / tag / "snapdir_050"
    sd.mkdir(parents=True)
    (1 + d).astype(np.float32).tofile(sd / "output.a_den")
    (-60 * d).astype(np.float32).tofile(sd / "output.a_velDiv")
    with h5py.File(sd / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        for k, v in dict(BoxSize=N * 1000.0, Redshift=Z, HubbleParam=0.6774, HFreeUnits=1, Omega0=OM,
                         OmegaLambda=kw.get("ol", OL), **extra).items():
            h.attrs[k] = v
        h.attrs["NumPart_ThisFile"] = np.array([0, N**3, 0, 0, 0, 0], np.int64)
        h.attrs["MassTable"] = np.array([0, 10.0, 0, 0, 0, 0])
    rc, log = lamina("veldiv", sd, "-o", TMP / f"vd_{tag}.h5", "--redshift", Z)
    at = {}
    if rc == 0:
        with h5py.File(TMP / f"vd_{tag}.h5") as f:
            at = {k: v for k, v in f.attrs.items()}
    want = 67.74 * rate(1 / (1 + Z), kw.get("ol", OL), kw.get("w0", -1.0), kw.get("wa", 0.0))
    check(f"lamina veldiv ({tag}): H(z = 0.5) = {float(at.get('H_z', np.nan)):.4f} km/s/Mpc from the header (here {want:.4f})",
          rc == 0 and abs(float(at.get("H_z", np.nan)) / want - 1) < 1e-9 and ("dark_energy_w0" in at) == ("w0" in kw)
          and ("omega_curvature" in at) == (tag == "none"), log[-300:] + str(sorted(at)))

sys.exit(summary())
