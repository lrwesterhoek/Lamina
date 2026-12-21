"""lamina twin (src/analysis/tool_twin.cc): the settings it writes for monofonIC and Gadget-4, its refusals, and its
seed check, without either program (they are separate installs).
  * settings: --write-only for TNG300 writes monofonic.conf (GridRes, BoxLength, the GenIC seed, the NGENIC generator,
    the lattice load), Gadget-4's outputs.txt (ascending scale factors), param.txt and Config.sh, and twin.json with
    the PS-DTFE flags; TNG100/TNG50 presets; --sim custom.
  * refusals: an odd particle count, an unknown --sim, --sim custom without --box/--seed.
  * speed options: --pm-factor, --timesplit, --rcut, --accuracy in Config.sh/param.txt; ztarget and the LPT order in
    monofonic.conf; --code swift's params.yml/outputs.txt/run_twin.sh; --swift-ics on a mock IC file (twice);
    their refusals; a SWIFT snapshot's header (3-vector BoxSize) read by the Custom job's sidecar.
  * seed check: --check against a 'TNG' file whose particles carry the same displacement field (a glass, in its own
    units) passes; against an unrelated field it stops with exit 1.
Usage:  python3 tests/py_lamina_twin_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy)"""
import json
import os
import subprocess
from pathlib import Path

import sys

from _harness import REPO, check_ok as check, setup, summary

TMP = Path(setup("lamina_twin_", paths=("tests",)))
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


def twin(folder, *args):
    p = subprocess.run([str(LAMINA), "twin", str(folder), *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def conf(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


# ---- settings ----
rc, log = twin(TMP / "t300", "--sim", "TNG300", "--redshifts", "3,0,1", "--write-only")
check("TNG300 --write-only exits 0", rc == 0, log[-400:])
mc = conf(TMP / "t300/ics/monofonic.conf")
check("monofonIC: 624^3 in 205 Mpc/h, seed 2695896, NGENIC, lattice load",
      mc.get("GridRes") == "624" and float(mc.get("BoxLength", 0)) == 205 and mc.get("seed") == "2695896"
      and mc.get("generator") == "NGENIC" and mc.get("ParticleLoad") == "sc" and float(mc.get("zstart", 0)) == 127,
      str(mc))
a = [float(x) for x in (TMP / "t300/gadget4/outputs.txt").read_text().split()]
check("Gadget-4 outputs: ascending scale factors of z = 3, 1, 0", np.allclose(a, [0.25, 0.5, 1.0]), str(a))
par = (TMP / "t300/gadget4/param.txt").read_text()
check("Gadget-4 param: the ICs, h, Omega0, box", "ics/ics" in par and "0.6774" in par and "0.3089" in par
      and "205" in par, par[:300])
cfg = (TMP / "t300/gadget4/Config.sh").read_text()
js = json.loads((TMP / "t300/twin.json").read_text())
check("Gadget-4 Config.sh: periodic TreePM, the time split, RCUT 4.5, an even PM mesh of 1, 1.5 or 2 x 624 (auto: "
      "what fits in memory), recorded in twin.json",
      "PERIODIC" in cfg and "TREEPM_NOTIMESPLIT" not in cfg and "RCUT=4.5" in cfg
      and f"PMGRID={js.get('pm_mesh')}\n" in cfg and js.get("pm_mesh") in (624, 936, 1248)
      and js.get("timesplit") == "on" and js.get("rcut") == 4.5, cfg + str(js))
check("Gadget-4 param: the fast tolerances by default", "ErrTolForceAcc 0.01\n" in par and "MaxSizeTimestep 0.04\n" in par,
      par)
check("twin.json: PS-DTFE flags with --ps-lattice-ids and --mpc-unit 1",
      "--ps-lattice-ids" in js.get("ps_dtfe", "") and "--mpc-unit 1" in js.get("ps_dtfe", ""), str(js)[:300])
sh300 = (TMP / "t300/run_twin.sh").read_text() if (TMP / "t300/run_twin.sh").exists() else ""
check("run_twin.sh written; on macOS it keeps Gadget-4's memory pool in RAM (OMPI_MCA_shmem=posix), elsewhere not",
      "mpirun -np" in sh300 and (("OMPI_MCA_shmem" in sh300) == (sys.platform == "darwin")), sh300)
for sim, n, seed in (("TNG100", "456", "5463"), ("TNG50", "540", "8458657")):
    rc, log = twin(TMP / sim, "--sim", sim, "--write-only")
    mc = conf(TMP / sim / "ics/monofonic.conf")
    check(f"{sim} preset: {n}^3, seed {seed}", rc == 0 and mc.get("GridRes") == n and mc.get("seed") == seed, str(mc))
rc, log = twin(TMP / "cust", "--sim", "custom", "--box", "50", "--seed", "12345", "--particles", "64", "--write-only")
mc = conf(TMP / "cust/ics/monofonic.conf")
check("--sim custom: box, seed, particles", rc == 0 and mc.get("GridRes") == "64" and mc.get("seed") == "12345"
      and float(mc.get("BoxLength", 0)) == 50, log[-300:])

# ---- refusals ----
for label, args in (("odd particle count", ("--particles", "625")), ("unknown --sim", ("--sim", "TNG999")),
                    ("custom without --box/--seed", ("--sim", "custom"))):
    rc, log = twin(TMP / "bad", *args, "--write-only")
    check(f"refused: {label}", rc != 0, log[-200:])

# ---- speed options: mesh, time split, force cut, tolerances, start, SWIFT ----
small = ("--sim", "custom", "--box", "21", "--seed", "1", "--particles", "64", "--write-only")
rc, log = twin(TMP / "g_on", *small, "--pm-factor", "2", "--timesplit", "on", "--rcut", "4.5", "--accuracy", "fast")
cfg = (TMP / "g_on/gadget4/Config.sh").read_text()
par = {l.split()[0]: l.split()[1] for l in (TMP / "g_on/gadget4/param.txt").read_text().splitlines()
                  if len(l.split()) >= 2 and not l.startswith("%")}
check("--pm-factor 2 --timesplit on --rcut 4.5: PMGRID=128, split, RCUT=4.5",
      rc == 0 and "PMGRID=128" in cfg and "TREEPM_NOTIMESPLIT" not in cfg and "RCUT=4.5" in cfg, log[-300:] + cfg)
check("--timesplit on: no ActivePartFracForPMinsteadOfEwald (Gadget-4 refuses it with the split)",
      "ActivePartFracForPMinsteadOfEwald" not in par, str(par))
check("--accuracy fast: ErrTolForceAcc 0.01, ErrTolIntAccuracy 0.035, MaxSizeTimestep 0.04",
      float(par.get("ErrTolForceAcc", 0)) == 0.01 and float(par.get("ErrTolIntAccuracy", 0)) == 0.035
      and float(par.get("MaxSizeTimestep", 0)) == 0.04, str(par))
rc, log = twin(TMP / "g_off", *small, "--timesplit", "off", "--accuracy", "high", "--rcut", "0", "--pm-factor", "1")
cfg = (TMP / "g_off/gadget4/Config.sh").read_text()
par = (TMP / "g_off/gadget4/param.txt").read_text()
check("--timesplit off --rcut 0 --pm-factor 1: TREEPM_NOTIMESPLIT + ActivePartFracForPMinsteadOfEwald; no RCUT line; "
      "PMGRID = particles",
      rc == 0 and "TREEPM_NOTIMESPLIT" in cfg and "ActivePartFracForPMinsteadOfEwald" in par and "RCUT" not in cfg
      and "PMGRID=64" in cfg, cfg)
check("--accuracy high: ErrTolForceAcc 0.001", "ErrTolForceAcc 0.001\n" in par, par[:400])
mc = conf(TMP / "g_off/ics/monofonic.conf")
check("monofonIC: ztarget = 0 (CLASS + Gadget HDF5 output stops without it); LPT 2 from z = 127",
      mc.get("ztarget") == "0" and mc.get("LPTorder") == "2", str(mc))
rc, log = twin(TMP / "z49", *small, "--zstart", "49")
mc = conf(TMP / "z49/ics/monofonic.conf")
check("--zstart 49: LPT 3 by default", rc == 0 and float(mc.get("zstart", 0)) == 49 and mc.get("LPTorder") == "3",
      str(mc))
rc, log = twin(TMP / "sw", *small, "--code", "swift", "--pm-factor", "1.5", "--accuracy", "fast", "--redshifts", "1,0")
y = (TMP / "sw/swift/params.yml").read_text() if (TMP / "sw/swift/params.yml").exists() else ""
check("--code swift: params.yml with the mesh (1.5 x 64 = 96), epsilon_fmm 0.003, eta 0.035, a_begin 1/128",
      rc == 0 and "mesh_side_length: 96" in y and "epsilon_fmm: 0.003" in y and "eta: 0.035" in y
      and "a_begin: 0.0078125" in y, log[-300:] + y)
check("--code swift: snapshots in Mpc/h to <folder>/output, ICs cleaned of h and a^1/2",
      "subdir: " + str(TMP / "sw/output") in y and "cleanup_h_factors: 1" in y and "cleanup_velocity_factors: 1" in y
      and "UnitLength_in_cgs: 4.555" in y, y)
zl = [l for l in (TMP / "sw/swift/outputs.txt").read_text().splitlines() if l and not l.startswith("#")]
check("--code swift: outputs.txt lists z = 1, 0", [float(z) for z in zl] == [1.0, 0.0], str(zl))
sh = (TMP / "sw/run_twin.sh").read_text()
js = json.loads((TMP / "sw/twin.json").read_text())
check("--code swift: run_twin.sh adds the SWIFT fields, then runs swift; twin.json says swift, mesh 96",
      "twin --swift-ics ics/ics.hdf5" in sh and "--cosmology --self-gravity" in sh and js.get("code") == "swift"
      and js.get("pm_mesh") == 96, sh + str(js))

ics = TMP / "mock_ics.hdf5"
with h5py.File(ics, "w") as f:
    h = f.create_group("Header")
    h.attrs["MassTable"] = np.array([0, 0.25, 0, 0, 0, 0], dtype=np.float64)
    h.attrs["NumPart_Total"] = np.array([0, 1000, 0, 0, 0, 0], dtype=np.uint32)
    f.create_dataset("PartType1/Coordinates", data=np.zeros((1000, 3), np.float32))
for attempt in (1, 2):
    p = subprocess.run([str(LAMINA), "twin", "--swift-ics", str(ics)], capture_output=True, text=True)
    with h5py.File(ics, "r") as f:
        ok = ("Masses" in f["PartType1"] and f["PartType1/Masses"].shape == (1000,)
              and np.all(f["PartType1/Masses"][:] == np.float32(0.25))
              and list(f["Header"].attrs.get("NumPart_Total_HighWord", [])) == [0] * 6)
    check(f"--swift-ics adds PartType1/Masses (= MassTable[1]) and NumPart_Total_HighWord (run {attempt})",
          p.returncode == 0 and ok, p.stdout + p.stderr)

for label, args in (("--code other", ("--code", "arepo")), ("--pm-factor 8", ("--pm-factor", "8")),
                    ("--pm-factor 2x", ("--pm-factor", "2x")),
                    ("--rcut 2", ("--rcut", "2")), ("--accuracy ultra", ("--accuracy", "ultra")),
                    ("--timesplit maybe", ("--timesplit", "maybe")),
                    ("--timesplit with SWIFT", ("--code", "swift", "--timesplit", "on")),
                    ("--ranks with SWIFT", ("--code", "swift", "--ranks", "4"))):
    rc, log = twin(TMP / "bad2", *small, *args)
    check(f"refused: {label}", rc != 0, log[-200:])

# ---- a SWIFT snapshot through the app's header lookups ----
sw = TMP / "swift_snap.hdf5"
with h5py.File(sw, "w") as f:
    h = f.create_group("Header")
    h.attrs["BoxSize"] = np.array([21.0, 21.0, 21.0])        # SWIFT: a 3-vector; Time is cosmic time
    h.attrs["Time"] = np.array([0.0141])
    h.attrs["Scale-factor"] = np.array([1.0])
    h.attrs["Redshift"] = np.array([0.0])
    c = f.create_group("Cosmology")
    c.attrs["h"], c.attrs["Omega_m"], c.attrs["Omega_lambda"] = np.array([0.6774]), np.array([0.3089]), np.array([0.6911])
    g = f.create_group("PartType1")
    g.create_dataset("Coordinates", data=np.zeros((10, 3)))
    g.create_dataset("ParticleIDs", data=np.arange(10))
spec = [{"input_file": str(sw), "input_type": 105, "dim": 3, "box": [], "estimator": "ps", "mpc_unit": 1,
         "output_dir": str(TMP / "swift_out")}]
p = subprocess.run([str(LAMINA), "job", "custom", "--python", sys.executable, "--now", "2026-01-02 03:04"],
                   input=json.dumps(spec), capture_output=True, text=True)
side = json.loads(p.stdout)[0].get("sidecar", {}) if p.returncode == 0 else {}
check("a SWIFT snapshot's 3-vector BoxSize reaches the Custom job's settings sidecar (the box Explore reads)",
      side.get("box_mpc") == [0.0, 21.0] * 3 and side.get("redshift") == 0.0, p.stderr[-300:] + str(side)[:300])

# ---- seed check ----
box, nf, n = 50.0, 32, 32
rng = np.random.default_rng(2)
k = 2 * np.pi * np.fft.fftfreq(nf, d=box / nf)
kz = 2 * np.pi * np.fft.rfftfreq(nf, d=box / nf)
K = np.stack(np.meshgrid(k, k, kz, indexing="ij"))
k2 = (K ** 2).sum(0)
k2[0, 0, 0] = 1


def field(seed):
    dk = np.fft.rfftn(np.random.default_rng(seed).normal(size=(nf,) * 3)) * np.where(k2 > 0, k2 ** -0.5, 0)
    psi = np.stack([np.fft.irfftn(1j * K[d] / k2 * dk, s=(nf,) * 3, axes=(0, 1, 2)) for d in range(3)], -1)
    return psi * (0.3 * box / n) / psi.std()


def displaced(q, psi):
    i = np.floor(q / box * nf).astype(int) % nf
    return np.mod(q + psi[i[:, 0], i[:, 1], i[:, 2]], box)


def write(fn, x, boxsize):
    with h5py.File(fn, "w") as f:
        f.create_group("Header").attrs["BoxSize"] = boxsize
        f.create_dataset("PartType1/Coordinates", data=x.astype(np.float32))


psi = field(7)
lat = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) * box / n
m = 40
glass = (np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5
         + rng.uniform(-0.3, 0.3, (m ** 3, 3))) * box / m
for tag in ("same", "other"):
    (TMP / tag / "ics").mkdir(parents=True)
    write(TMP / tag / "ics/ics.hdf5", displaced(lat, psi), box)                      # the twin's ICs (Mpc/h)
write(TMP / "tng_same.hdf5", displaced(glass, psi) * 1000 / 0.6774, box * 1000 / 0.6774)   # h-free kpc
write(TMP / "tng_other.hdf5", displaced(glass, field(99)) * 1000 / 0.6774, box * 1000 / 0.6774)
common = ("--sim", "custom", "--box", str(box), "--seed", "1", "--particles", str(n), "--reuse-ics", "--ics-only",
          "--check-grid", "32")
rc, log = twin(TMP / "same", *common, "--check", str(TMP / "tng_same.hdf5"))
check("seed check: the same field passes (exit 0)", rc == 0, log[-400:])
rc, log = twin(TMP / "other", *common, "--check", str(TMP / "tng_other.hdf5"))
check("seed check: another field stops (exit 1)", rc == 1, log[-400:])

sys.exit(summary())
