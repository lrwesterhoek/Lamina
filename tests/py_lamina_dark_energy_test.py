"""Other universes in lamina dmo: dark energy other than Lambda, another matter density or sigma_8 (--code pm,
src/analysis/base/expansion.cc), and in the tools that read the run's snapshots.
  * settings: --w0/--wa and --no-dark-energy in dmo.json with the run's own sigma_8, in SWIFT's params.yml, and the
    refusals (Gadget-4, both together, an early dark energy); --omega-m and --sigma-8 in the settings of every code, and the
    start at the redshift where the matter has grown as far as the usual run's has at z = 127.
  * growth: sigma_8 and the matched Lambda redshift against the second-order growth equation solved here in numpy.
  * a plane wave with w0 = -0.7, wa = -0.4, with no dark energy and with Omega_m = 0.5 follows its own Zel'dovich solution to z = 0, and
    past it with --continue (refused without the cosmology the snapshot was made with).
  * the snapshot header's DarkEnergyW0/Wa, OmegaCurvature and Sigma8, and 'lamina veldiv' taking H(z) and the growth
    rate f = dlnD / dlna from them, before and past z = 0 (a curved universe with Lambda too).
  * the grids 'lamina runs grids' makes of those runs: every tool with a theory curve takes the cosmology of the
    snapshot they were made from (Gadget-4's and SWIFT's own groups too), of dmo.json without it, and says so when it is
    left with Planck 2015's; so do Explore's path lines.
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


def rate(a, ol, w0, wa, om=OM):
    return np.sqrt(om / a**3 + ol * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a)))


def growth(a, ol=OL, w0=-1.0, wa=0.0, om=OM):
    """D(a) (= a early) and g_p = a^3 E dD/da from D'' + (2 + dlnE/dlna) D' = 1.5 Om / (a^3 E^2) D in ln a (midpoint
    Runge-Kutta, 20000 steps from a = 1e-5)"""
    x, h = np.linspace(np.log(1e-5), np.log(a), 20001, retstep=True)

    def slope(t, y):
        s, e = np.exp(t), rate(np.exp(t), ol, w0, wa, om)
        w = w0 + wa * (1 - s)
        de = e * e - om / s**3
        dlne = -1.5 * (om / s**3 + (1 + w) * de) / (e * e)
        return np.array([y[1], 1.5 * om / (s**3 * e * e) * y[0] - (2 + dlne) * y[1]])

    y = np.array([1e-5, 1e-5])
    for t in x[:-1]:
        y = y + h * slope(t + h / 2, y + h / 2 * slope(t, y))
    return y[0], a * a * rate(a, ol, w0, wa, om) * y[1]


def rates(a, ol=OL, w0=-1.0, wa=0.0, k=0.0, om=OM):
    """f = dlnD/dlna at each of 'a' from f' = 1.5 Om / (a^3 E^2) - f^2 - (2 + dlnE/dlna) f in ln a (Runge-Kutta, 4000
    steps from a = 1e-5); k: the curvature's share of E^2 today"""
    x, h = np.linspace(np.log(1e-5), np.log(np.asarray(a, float)), 4001, retstep=True)

    def slope(t, f):
        s = np.exp(t)
        m, c, de = om / s**3, k / s**2, ol * s ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - s))
        e2 = m + c + de
        return 1.5 * m / e2 - f * f - (2 - (1.5 * (m + (1 + w0 + wa * (1 - s)) * de) + c) / e2) * f

    f = np.ones(len(a))
    for t in x[:-1]:
        k1 = slope(t, f)
        k2 = slope(t + h / 2, f + h / 2 * k1)
        k3 = slope(t + h / 2, f + h / 2 * k2)
        f = f + h / 6 * (k1 + 2 * k2 + 2 * k3 + slope(t + h, f + h * k3))
    return f


def table(path):
    with h5py.File(path) as f:
        return {k: v for k, v in f.attrs.items()}


small = ("--sim", "custom", "--box", "100", "--seed", "1", "--particles", "32", "--write-only")

# ---- settings, refusals and the growth ----
D1 = growth(1.0)[0]
for tag, args, kw in (("w", ("--w0", "-0.7", "--wa", "-0.4"), dict(w0=-0.7, wa=-0.4)),
                      ("none", ("--no-dark-energy",), dict(ol=0.0))):
    rc, log = lamina("dmo", TMP / tag, *small, "--code", "pm", "--redshifts", "1,0", *args)
    js = json.loads((TMP / tag / "dmo.json").read_text()) if rc == 0 else {}
    c = js.get("cosmology", {})
    want = S8 * growth(1.0, **kw)[0] / D1
    check(f"--code pm {' '.join(args)}: dmo.json keeps the ICs' sigma_8 and records the run's own ({c.get('sigma_8_run')}, "
          f"here {want:.6f})", c.get("sigma_8") == S8 and abs(c.get("sigma_8_run", 0) - want) < 2e-5
          and c.get("Omega_L") == kw.get("ol", OL) and c.get("w0") == kw.get("w0", -1), log[-300:])
    m = re.search(r"z = 1: growth as in LCDM at z = ([\d.]+)", log)
    zl = float(m.group(1)) if m else np.nan
    d, dl = growth(0.5, **kw)[0], growth(1 / (1 + zl))[0] if m else np.nan
    check(f"  z = 1 matches the Lambda run's growth at z = {zl:.4f} (D {d:.6f} and {dl:.6f})", abs(dl / d - 1) < 1e-5, log[-500:])
rc, log = lamina("dmo", TMP / "lam", *small, "--code", "pm")
js = json.loads((TMP / "lam/dmo.json").read_text())
check("without the options dmo.json and the log say nothing of dark energy", rc == 0 and "w0" not in js["cosmology"]
      and "sigma_8_run" not in js["cosmology"] and "dark energy" not in log, log[-300:])
rc, log = lamina("dmo", TMP / "sw", *small, "--code", "swift", "--w0", "-0.7", "--wa", "-0.4")
yml = (TMP / "sw/swift/params.yml").read_text() if rc == 0 else ""
check("--code swift: w_0 and w_a in params.yml", "\n  w_0: -0.7\n  w_a: -0.4\n" in yml, log[-300:])
for why, args in (("--w0 with Gadget-4", ("--w0", "-0.7", "--code", "gadget4")), ("--no-dark-energy with Gadget-4", ("--no-dark-energy", "--code", "gadget4")),
                  ("--no-dark-energy with --w0", ("--code", "pm", "--no-dark-energy", "--w0", "-0.7")),
                  ("w0 + wa = -0.2 (dark energy already at the start)", ("--code", "pm", "--w0", "-0.7", "--wa", "0.5"))):
    rc, log = lamina("dmo", TMP / "bad", *small, *args)
    check(f"refused: {why}", rc != 0, log[-200:])

# ---- another matter density and sigma_8 ----
other = ("--omega-m", "0.25", "--sigma-8", "0.9")
for code, file in (("pm", None), ("tree", None), ("gadget4", "gadget4/param.txt"), ("swift", "swift/params.yml")):
    rc, log = lamina("dmo", TMP / f"om_{code}", *small, "--code", code, *other)
    js = json.loads((TMP / f"om_{code}/dmo.json").read_text()) if rc == 0 else {}
    c = js.get("cosmology", {})
    conf = dict(re.findall(r"^(\w+) = (\S+)$", (TMP / f"om_{code}/ics/monofonic.conf").read_text(), re.M)) if rc == 0 else {}
    said = (TMP / f"om_{code}" / file).read_text() if rc == 0 and file else ""
    check(f"--omega-m 0.25 --sigma-8 0.9 with --code {code}: flat, in dmo.json, monofonIC's settings and the code's own",
          (c.get("Omega_m"), c.get("Omega_L"), c.get("sigma_8"), c.get("Omega_b"), c.get("h")) == (0.25, 0.75, 0.9, 0.0486, 0.6774)
          and "w0" not in c and [float(conf[k]) for k in ("Omega_m", "Omega_L", "sigma_8")] == [0.25, 0.75, 0.9]
          and (code != "gadget4" or "\nOmega0 0.25\nOmegaLambda 0.75\n" in said)
          and (code != "swift" or "\n  Omega_cdm: 0.2014\n  Omega_b: 0.0486\n  Omega_lambda: 0.75\n" in said), log[-300:] + str(c))
    a = 1 / (1 + js.get("zstart", 0))
    asked = S8 * growth(1 / 128)[0] / D1
    got = 0.9 * growth(a, om=0.25, ol=0.75)[0] / growth(1.0, om=0.25, ol=0.75)[0]
    check(f"  it starts where its sigma_8 is the usual run's at z = 127: z = {1 / a - 1:.3f} ({got:.7f}, {asked:.7f})", abs(got / asked - 1) < 2e-5
          and float(conf["zstart"]) == js["zstart"] and (not file or f" {a:.6g}\n" in said), log[-300:])
    check("  the first steps change over as far grown too", code != "pm" or abs(js["pm_filter_a"] / (0.1 * 128 * a) - 1) < 1e-5, str(js.get("pm_filter_a")))
rc, log = lamina("dmo", TMP / "low", *small, "--code", "pm", "--sigma-8", "0.6")
js = json.loads((TMP / "low/dmo.json").read_text()) if rc == 0 else {}
check(f"--sigma-8 0.6: from z = {js.get('zstart')}, still with second-order motions as the usual run", rc == 0 and js["zstart"] < 100 and js["lpt_order"] == 2)
rc, log = lamina("dmo", TMP / "usual", *small, "--code", "pm", "--omega-m", "0.3089", "--sigma-8", "0.8159")
check("--omega-m 0.3089 --sigma-8 0.8159 is the usual run", rc == 0 and "Omega_m" not in log
      and all((TMP / "usual" / f).read_text().replace("/usual/", "/lam/") == (TMP / "lam" / f).read_text() for f in ("dmo.json", "ics/monofonic.conf")), log[-300:])
for args in (("--omega-m", "0.05"), ("--omega-m", "1.2"), ("--sigma-8", "0"), ("--sigma-8", "2")):
    rc, log = lamina("dmo", TMP / "bad", *small, "--code", "pm", *args)
    check(f"refused: {' '.join(args)}", rc != 0 and args[0] in log, log[-200:])

# ---- a plane wave in each universe (as py_lamina_dmo_test.py's) ----
n, L, a0, amp = 32, 100.0, 0.02, 0.01
q = np.stack(np.meshgrid(*[np.arange(n) * L / n] * 3, indexing="ij"), -1).reshape(-1, 3)
s0 = np.zeros_like(q)
s0[:, 0] = amp * np.sin(2 * np.pi * q[:, 0] / L)
for tag, args, kw in (("pw", ("--w0", "-0.7", "--wa", "-0.4"), dict(w0=-0.7, wa=-0.4)),
                      ("pn", ("--no-dark-energy",), dict(ol=0.0)),
                      ("pm", ("--omega-m", "0.5", "--sigma-8", "0.7"), dict(om=0.5, ol=0.5))):
    om, d0, g0 = kw.get("om", OM), *growth(a0, **kw)
    (TMP / tag / "ics").mkdir(parents=True, exist_ok=True)
    with h5py.File(TMP / tag / "ics/ics.hdf5", "w") as f:
        h = f.create_group("Header")
        for k, v in (("BoxSize", L), ("Time", a0), ("Redshift", 1 / a0 - 1), ("NumFilesPerSnapshot", 1), ("Omega0", om)):
            h.attrs[k] = v
        h.attrs["NumPart_ThisFile"] = h.attrs["NumPart_Total"] = np.array([0, n**3, 0, 0, 0, 0], np.uint64)
        h.attrs["MassTable"] = np.array([0, 1.0, 0, 0, 0, 0])
        g = f.create_group("PartType1")
        g["Coordinates"] = np.mod(q + s0, L).astype(np.float32)
        g["Velocities"] = (100 * a0**-1.5 * g0 / d0 * s0).astype(np.float32)
        g["ParticleIDs"] = np.arange(n**3, dtype=np.uint32)
    rc, log = lamina("dmo", TMP / tag, *small[:-1], "--zstart", "49", "--redshifts", "0", "--code", "pm", "--reuse-ics", *args)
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
    rc, log = lamina("dmo", TMP / tag, *small[:-1], "--zstart", "49", "--redshifts", "-0.5", "--code", "pm", "--continue")
    rc2, log2 = lamina("dmo", TMP / tag, *small[:-1], "--zstart", "49", "--redshifts", "-0.5", "--code", "pm", "--continue", *args)
    with h5py.File(TMP / tag / "output/snapshot_001.hdf5" if rc2 == 0 else snap) as f:
        o2 = np.argsort(f["PartType1/ParticleIDs"][...])
        s2 = f["PartType1/Coordinates"][...].astype(float)[o2, 0] - q[:, 0]
        a2 = float(np.atleast_1d(f["Header"].attrs["Time"])[0])
    s2 -= L * np.round(s2 / L)
    fwd = np.abs(np.fft.rfft(s2.reshape(n, n, n)[:, 0, 0])[1]) / np.abs(np.fft.rfft(s0[:, 0].reshape(n, n, n)[:, 0, 0])[1])
    want2 = growth(2.0, **kw)[0] / d0
    check(f"{' '.join(args)}: --continue refuses without them, and with them follows the wave to a = 2 (growth {fwd:.3f}, "
          f"Zel'dovich {want2:.3f})", rc != 0 and ("--omega-m 0.5" if "om" in kw else "dark energy") in log and rc2 == 0 and abs(a2 - 2) < 1e-9
          and abs(fwd / want2 - 1) < 0.01, log[-200:] + log2[-300:])
    lam = growth(1.0)[0] / growth(a0)[0] / (d1 / d0)
    check(f"{' '.join(args)}: a plane wave follows its own Zel'dovich solution to z = 0 (growth x {gx:.4f}, v {gv:.4f} of it; "
          f"Lambda's is {lam:.4f})", abs(gx - 1) < 0.005 and abs(gv - 1) < 0.005 and abs(lam - 1) > 0.05, log[-400:])
    s8 = 0.7 if "om" in kw else S8 * d1 / D1
    check("  the header: Omega0, OmegaLambda, the equation of state, no curvature, its own Sigma8",
          abs(hd["Omega0"] - om) < 1e-12 and hd["OmegaLambda"] == kw.get("ol", OL) and abs(hd["Sigma8"] - s8) < 2e-5
          and ((hd.get("DarkEnergyW0"), hd.get("DarkEnergyWa")) == (-0.7, -0.4) if "w0" in kw else
               "DarkEnergyW0" not in hd and hd.get("OmegaCurvature") == (None if "om" in kw else 0)), str(hd))

    # the grids 'lamina runs grids' makes of it, z = 0 and -0.5: no merged snapshot beside them
    rc, log = lamina("runs", "grids", TMP / tag, "-g", 32)
    want = dict(omega_m=om, omega_lambda=kw.get("ol", OL), hubble_h=0.6774, sigma8=s8, dark_energy_w0=kw.get("w0"),
                dark_energy_wa=kw.get("wa"), omega_curvature=0.0 if tag == "pn" else None)

    def alike(at):
        return all(name not in at if v is None else name in at and abs(float(at[name]) - v) < 2e-5 for name, v in want.items())

    for num, a in (("099", 1.0), ("100", 2.0)) if rc == 0 else ():
        d, got = TMP / tag / f"snapdir_{num}", {}
        for tool in ("population", "profiles", "environment", "spectrum", "veldiv", "void-tree"):
            rc, log = lamina(tool, d, "-o", TMP / f"{tag}_{tool}.h5")
            got[tool] = table(TMP / f"{tag}_{tool}.h5") if rc == 0 else {"log": log[-300:]}
        check(f"  'lamina runs grids', a = {a:g}: {', '.join(got)} take the cosmology of the run's own snapshot",
              all(alike(at) and at.get("cosmology") == "header+dmo.json" for at in got.values()),
              str({t: {n: at.get(n) for n in ("cosmology", "log", *want)} for t, at in got.items()}))
        e, f = rate(a, kw.get("ol", OL), kw.get("w0", -1.0), kw.get("wa", 0.0), om), rates([a], **kw)[0]
        at = got["veldiv"]
        check(f"    its H = {67.74 * e:.3f} km/s/Mpc and growth rate {f:.5f}", abs(at.get("H_z", 0) / (67.74 * e) - 1) < 1e-9
              and abs(at.get("f_growth", 0) / f - 1) < 1e-6, str(at.get("H_z")) + " " + str(at.get("f_growth")))
        rc, log = lamina("meanfield", d / "ps_output", "--no-defaults", "--extra", "velocity_linear")
        vx = np.fromfile(d / "ps_output.a_velLin", np.float32).reshape(32, 32, 32, 3)[..., 0] if rc == 0 else np.zeros((32,) * 3)
        rho = np.fromfile(d / "ps_output.a_den", np.float32).reshape(32, 32, 32).astype(float)
        kx = 2 * np.pi * np.fft.rfftfreq(32, L / 0.6774 / 32)[1]                    # the plane wave's own mode
        theory = 67.74 * a * e * f * np.abs(np.fft.rfft((rho / rho.mean()).mean((1, 2)))[1]) / kx
        ratio = np.abs(np.fft.rfft(vx.mean((1, 2)))[1]) / theory
        check(f"    and the linear velocity of 'lamina meanfield' (x {ratio:.6f} of a H f delta / k)", rc == 0 and abs(ratio - 1) < 1e-5, log[-300:])
    # Explore's path lines: dt = da / (a^2 H) at the two redshifts
    d = TMP / tag / "snapdir_100"
    p = subprocess.run([str(LAMINA), "explore", "flow", "--root", str(TMP)], capture_output=True, text=True, input=json.dumps([
        {"op": "steps", "output": str(d / "ps_output"), "z0": 0, "z1": -0.5, "points": [], "cache_dir": str(TMP / "flow")}]))
    got = json.loads(p.stdout)[0] if p.returncode == 0 else {"error": p.stderr[-300:]}
    want_k = [1 / (67.74 * a * a * rate(a, kw.get("ol", OL), kw.get("w0", -1.0), kw.get("wa", 0.0), om)) for a in (1.0, 2.0)]
    check("  Explore's path lines go by the run's own H(z)", np.allclose(got.get("k", 0), want_k, rtol=1e-6), str(got)[:300])
    # the snapshots gone: dmo.json has the same numbers; that gone too: Planck 2015, and a line that says so
    d = TMP / tag / "snapdir_099"
    (TMP / tag / "output").rename(TMP / tag / "moved")
    rc, log = lamina("population", d, "-o", TMP / "gone.h5")
    at = table(TMP / "gone.h5") if rc == 0 else {}
    check("  without the snapshot: dmo.json's", alike(at) and at["cosmology"] == "dmo.json" and "Planck" not in log, log[-300:] + str(at))
    (TMP / tag / "dmo.json").rename(TMP / tag / "moved.json")
    rc, log = lamina("population", d, "-o", TMP / "gone.h5")
    at = table(TMP / "gone.h5") if rc == 0 else {}
    check("  without both: Planck 2015's, said once", at.get("cosmology") == "planck2015" and at["sigma8"] == S8
          and log.count("no cosmology found with ") == 1 and log.count("Planck 2015's taken") == 1, log[-300:] + str(at))

# ---- the cosmology where Gadget-4 and SWIFT keep it, in a run without dmo.json ----
own = json.loads((TMP / "pn/snapdir_099/ps_output.gui.json").read_text())["input_file"]
Path(own).parent.mkdir(exist_ok=True)
for group, names in (("Parameters", ("Omega0", "OmegaLambda", "HubbleParam")), ("Cosmology", ("Omega_m", "Omega_lambda", "h", "w_0", "w_a"))):
    with h5py.File(own, "w") as f:
        f.create_group("Header").attrs["Redshift"] = 0.0
        f.create_group(group).attrs.update(zip(names, (0.26, 0.74, 0.7, -0.9, 0.1)))
    rc, log = lamina("population", TMP / "pn/snapdir_099", "-o", TMP / "group.h5")
    at = table(TMP / "group.h5") if rc == 0 else {}
    check(f"the cosmology of a snapshot's /{group}", at.get("cosmology") == "header" and "Planck" not in log
          and [at.get(k, 0) for k in ("omega_m", "omega_lambda", "hubble_h")] == [0.26, 0.74, 0.7]
          and (at.get("dark_energy_w0"), at.get("dark_energy_wa")) == ((-0.9, 0.1) if group == "Cosmology" else (None, None)), log[-300:] + str(at))

# ---- a finished run is made again as the same universe only ----
(TMP / "pw/moved").rename(TMP / "pw/output"), (TMP / "pw/moved.json").rename(TMP / "pw/dmo.json")
snap = TMP / "pw/output/snapshot_000.hdf5"
again = lambda *args: lamina("dmo", TMP / "pw", *small[:-1], "--zstart", "49", "--redshifts", "0", "--code", "pm",
                             "--pm-steps", "10", "--reuse-ics", *args)
made = snap.stat().st_mtime_ns
for args in (("--w0", "-1.2", "--wa", "-0.4"), ("--w0", "-0.7"), ("--no-dark-energy",), ()):
    rc, log = again(*args)
    check(f"--reuse-ics over a run of w0 = -0.7, wa = -0.4 with {' '.join(args) or 'a cosmological constant'}: refused",
          rc != 0 and "another DMO run" in log and "--w0" in log and snap.stat().st_mtime_ns == made, log[-300:])
rc, log = again("--ics-only")
check("  its initial conditions alone are the same for any", rc == 0 and snap.stat().st_mtime_ns == made, log[-300:])
rc, log = again("--w0", "-0.7", "--wa", "-0.4")
check("  with its own dark energy: run again", rc == 0 and snap.stat().st_mtime_ns != made, log[-300:])

# ---- and of the same matter density and sigma_8, through a stop too ----
(TMP / "pm/moved").rename(TMP / "pm/output"), (TMP / "pm/moved.json").rename(TMP / "pm/dmo.json")
wave = (*small[:-1], "--zstart", "49", "--redshifts", "0", "--pm-steps", "10")
mine = ("--omega-m", "0.5", "--sigma-8", "0.7")
snap = TMP / "pm/output/snapshot_000.hdf5"
made = snap.stat().st_mtime_ns
for args in ((), ("--omega-m", "0.5"), ("--sigma-8", "0.7"), ("--omega-m", "0.4", "--sigma-8", "0.7")):
    for how in ("--reuse-ics", "--ics-only"):
        rc, log = lamina("dmo", TMP / "pm", *wave, "--code", "pm", how, *args)
        check(f"{how} over a run of Omega_m = 0.5, sigma_8 = 0.7 with {' '.join(args) or 'the usual ones'}: refused",
              rc != 0 and "another DMO run" in log and "--sigma-8" in log and snap.stat().st_mtime_ns == made, log[-300:])
snap.unlink(), (TMP / "pm/output/snapshot_001.hdf5").unlink()
rc, log = lamina("dmo", TMP / "pm", *wave, "--code", "pm", "--reuse-ics", "--omega-m", "0.4", "--sigma-8", "0.7")
check("--reuse-ics with initial conditions of another matter density: refused", rc != 0 and "is of Omega_m = 0.5" in log, log[-300:])
rc, log = lamina("dmo", TMP / "pm", *small[:-1], "--redshifts", "0", "--code", "pm", "--reuse-ics", *mine)
check("  and of another start", rc != 0 and "starts at z = 49" in log, log[-300:])
headers = {}
for code, step in (("pm", ("--pm-steps", "10")), ("tree", ())):
    go = ("dmo", TMP / "pm", *wave[:-2], "--code", code, *step, "--no-dark-energy")
    env = {"LAMINA_JOB_SECONDS_LEFT": "300"}
    os.environ.update(env)
    rc, log = lamina(*go, "--reuse-ics", "--restart-minutes", "0.000001", *mine)
    os.environ.pop("LAMINA_JOB_SECONDS_LEFT")
    logs = [lamina(*go, "--continue", *args) for args in ((), ("--omega-m", "0.4", "--sigma-8", "0.7"), ("--omega-m", "0.5"), mine)]
    check(f"--code {code}: a stopped run goes on with its own matter density and sigma_8 only", rc == 75 and [r for r, _ in logs] == [1, 1, 1, 0]
          and all("other settings: --omega-m 0.5" in x for _, x in logs[:2]) and "other settings: --sigma-8 0.7" in logs[2][1], log[-300:] + str(logs)[-900:])
    with h5py.File(snap) as f:
        headers[code] = {k: np.asarray(v).tolist() for k, v in f["Header"].attrs.items()}
check(f"  the two solvers write the same Header ({len(headers['pm'])} attributes)", headers["pm"] == headers["tree"] and headers["pm"]["Sigma8"] > 0
      and headers["pm"]["OmegaCurvature"] == 0, headers)

# ---- a tool that takes H(z) and the growth rate from the header ----
N, Z = 32, 0.5
rng = np.random.default_rng(3)
d = rng.normal(0, 0.1, (N, N, N))
for tag, kw, extra in (("lcdm", {}, {}), ("w", dict(w0=-0.7, wa=-0.4), dict(DarkEnergyW0=-0.7, DarkEnergyWa=-0.4)),
                       ("none", dict(ol=0.0), dict(OmegaCurvature=0.0)), ("curved", dict(ol=0.2, k=1 - OM - 0.2), {})):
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
    a = (0.5, 1.0, 2.0, 5.0)
    got = []
    for one in a:
        rc, log = lamina("veldiv", sd, "-o", TMP / f"vd_{tag}.h5", "--redshift", 1 / one - 1)
        got.append(float(table(TMP / f"vd_{tag}.h5")["f_growth"]) if rc == 0 else np.nan)
    f = rates(a, **kw)
    check(f"lamina veldiv ({tag}): the growth rate at a = 0.5, 1, 2, 5: {', '.join(f'{x:.5f}' for x in got)} (here "
          f"{', '.join(f'{x:.5f}' for x in f)})", np.allclose(got, f, rtol=2e-6), str(np.array(got) / f - 1) + log[-300:])
    rc, log = lamina("veldiv", sd, "-o", TMP / f"vd_{tag}.h5", "--redshift", Z)
    at = table(TMP / f"vd_{tag}.h5") if rc == 0 else {}
    want = 67.74 * np.hypot(rate(1 / (1 + Z), kw.get("ol", OL), kw.get("w0", -1.0), kw.get("wa", 0.0)), (1 + Z) * np.sqrt(kw.get("k", 0)))
    check(f"lamina veldiv ({tag}): H(z = 0.5) = {float(at.get('H_z', np.nan)):.4f} km/s/Mpc from the header (here {want:.4f})",
          rc == 0 and abs(float(at.get("H_z", np.nan)) / want - 1) < 1e-9 and ("dark_energy_w0" in at) == ("w0" in kw)
          and ("omega_curvature" in at) == (tag == "none"), log[-300:] + str(sorted(at)))

sys.exit(summary())
