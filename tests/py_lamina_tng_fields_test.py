"""lamina tng-fields (src/analysis/tools/tool_tngfields.cc, tng_columns.cc): TNG's own columns as grids, on a small snapshot made
here (the merged dark matter without h, the gas in raw chunks) with NumPy and scipy as the reference.
  * the gas: each sample's nearest cell by scipy's tree at the same points, the shares, averages and units written out here;
    the mass is all there; a uniform field and temperature stay uniform.
  * the potential and the dispersion: './DTFE --scalar-dataset' on the same columns, a smooth wave, a constant one.
  * the same bytes with 1 and 4 threads and in smaller slabs; in float64 beside a float64 output.
  * columns spread over the merged file, 'columns/' and 'gas/'; a chunk without gas; an incomplete set, one in another order.
  * what is there with no fields named, an error for a named one without columns.
  * TNG_FIELDS through 'lamina run dtfe' and the disk plan: after a run and beside one that is up to date, moved aside with
    the grids of an earlier run, a warning without the columns, no gas of a -Dark simulation.
Usage:  python3 tests/py_lamina_tng_fields_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy, scipy)"""
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok, setup, summary

TMP = Path(setup("lamina_tngfields_"))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
DTFE = REPO / "DTFE"
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
    from scipy.spatial import cKDTree
except ImportError as e:
    print(f"SKIP: needs h5py, numpy and scipy ({e})")
    sys.exit(0)

N, BOX, H, Z, SNAP = 40, 20.0, 0.6774, 0.5, 50            # cells a side, Mpc
A = 1 / (1 + Z)
KPC_H = BOX * 1000 * H                                    # the box in TNG's units
GAS, DM = 60_000, 40_000
SOLAR, FIELD = 0.0127, 2.60191                            # (TNG's documentation: 2.60)


def check(what, ok, detail=""):
    check_ok(what, bool(ok), str(detail))


def lamina(*args, **more):
    p = subprocess.run([str(LAMINA), *map(str, args)], capture_output=True, text=True, env=dict(os.environ, **more))
    return p.returncode, p.stdout + p.stderr


def header(f, h_free, here, total, files):
    hd = f.create_group("Header")
    hd.attrs.update({"BoxSize": BOX * 1000 * (1 if h_free else H), "Redshift": Z, "Time": A, "HubbleParam": H, "Omega0": 0.3089,
                     "OmegaLambda": 0.6911, "NumFilesPerSnapshot": files,
                     "NumPart_ThisFile": np.array([*here, 0, 0, 0, 0], np.int32), "NumPart_Total": np.array([*total, 0, 0, 0, 0], np.uint32),
                     "MassTable": np.array([0, 0.05 * (1 if h_free else H), 0, 0, 0, 0])})
    if h_free:
        hd.attrs["HFreeUnits"] = H


def points(rng, n, clumps):
    """Uniform points, and clumps far denser than the grid"""
    at = rng.random((clumps, 3))
    near = at[rng.integers(0, clumps, n // 3)] + rng.normal(0, 0.012, (n // 3, 3)) * rng.random((n // 3, 1)) ** 2
    return np.concatenate([near, rng.random((n - n // 3, 3))]) % 1.0


class Snapshot:
    def __init__(self, name, grid_type=np.float32, dark=None):
        rng = np.random.default_rng(3)
        self.dir = TMP / name / f"snapdir_{SNAP:03d}"
        self.dir.mkdir(parents=True)
        self.root = self.dir / "output"
        x = (points(rng, DM, 12) if dark is None else dark).astype(np.float32)
        count = len(x)
        wave = np.cos(2 * np.pi * x[:, 0]) + 0.5 * np.sin(4 * np.pi * x[:, 1])
        self.dm = {"Coordinates": (x * BOX * 1000).astype(np.float32), "ParticleIDs": rng.permutation(count).astype(np.uint64),
                   "Velocities": rng.normal(0, 100, (count, 3)).astype(np.float32),
                   "Potential": (-2e6 + 1e5 * wave).astype(np.float32), "SubfindVelDisp": (50 + 40 * rng.random(count)).astype(np.float32)}
        np.ones((N, N, N), grid_type).tofile(f"{self.root}.a_den")
        with h5py.File(self.dir / f"combined_{SNAP:03d}.hdf5", "w") as f:
            header(f, True, (0, count), (0, count), 1)
            for k, v in self.dm.items():
                f[f"PartType1/{k}"] = v
        g = points(rng, GAS, 12)
        volume = 1 / (GAS * (1 + 50 * rng.random(GAS)))
        self.gas = {"Coordinates": g * KPC_H, "Masses": (0.01 * (0.5 + rng.random(GAS))).astype(np.float32),
                    "ParticleIDs": np.arange(GAS, dtype=np.uint64) + 10 ** 11, "InternalEnergy": (10 ** rng.uniform(0, 5, GAS)).astype(np.float32),
                    "ElectronAbundance": rng.uniform(0, 1.2, GAS).astype(np.float32),
                    "StarFormationRate": np.where(rng.random(GAS) < 0.1, rng.random(GAS), 0).astype(np.float32),
                    "GFM_Metallicity": (10 ** rng.uniform(-6, -1.5, GAS)).astype(np.float32),
                    "MagneticField": rng.normal(0, 0.01, (GAS, 3)).astype(np.float32)}
        self.gas["Density"] = (self.gas["Masses"] / (volume * KPC_H ** 3)).astype(np.float32)

    def chunks(self, folder, columns, files=3, order=None, drop=()):
        """The gas in raw chunks, the last one without any (TNG's last chunks may hold none)"""
        out = self.dir / folder
        out.mkdir(exist_ok=True)
        cuts = np.linspace(0, GAS, files).astype(int).tolist() + [GAS]
        for k in range(files):
            if k in drop:
                continue
            with h5py.File(out / f"snap_{SNAP:03d}.{k}.hdf5", "w") as f:
                part = slice(cuts[k], cuts[k + 1])
                header(f, False, (cuts[k + 1] - cuts[k], 0), (GAS, 0), files)
                for name in columns if cuts[k + 1] > cuts[k] else ():
                    v = self.gas[name] if order is None else self.gas[name][order]
                    f[f"PartType0/{name}"] = v[part]
        return out

    def grid(self, name, kind=np.float32):
        return np.fromfile(f"{self.root}.a_{name}", kind).reshape(N, N, N).astype(np.float64)

    def run(self, *args, **more):
        return lamina("tng-fields", self.root, *args, **more)


def samples(g):
    """sample_point of nearest_grid.cc: a point in each cell of a g^3 grid"""
    s = np.arange(g ** 3, dtype=np.uint64)
    out = []
    at = np.stack(np.unravel_index(np.arange(g ** 3), (g, g, g)), 1)
    with np.errstate(over="ignore"):
        for d in range(3):
            s = s + np.uint64(0x9E3779B97F4A7C15)
            z = (s ^ (s >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            out.append((at[:, d] + ((z ^ (z >> np.uint64(31))) >> np.uint64(11)).astype(np.float64) * 2.0 ** -53) / g)
    return np.stack(out, 1), at


def reference(gas, side):
    """The gas grids by the nearest cell of each sample"""
    g = N * side
    x = (gas["Coordinates"] / KPC_H).astype(np.float32)
    x[x >= 1] = 0
    p, at = samples(g)
    owner = cKDTree(x.astype(np.float64), boxsize=1.0).query(p)[1]
    cell = np.ravel_multi_index((at // side).T, (N, N, N))
    hits = np.bincount(owner, minlength=GAS)
    lone = np.flatnonzero(hits == 0)
    own = np.ravel_multi_index(np.minimum(N - 1, (x[lone].astype(np.float64) * N).astype(int)).T, (N, N, N))
    m = gas["Masses"].astype(np.float64)
    u, e = gas["InternalEnergy"].astype(np.float64), gas["ElectronAbundance"].astype(np.float64)
    t = 2 / 3 * u * 1e10 / 1.380650e-16 * 4 / (1 + 3 * 0.76 + 4 * 0.76 * e) * 1.672622e-24
    t[gas["StarFormationRate"] > 0] = 1e4
    v = m / gas["Density"].astype(np.float64)
    b2 = (gas["MagneticField"].astype(np.float64) ** 2).sum(1) * (H / A ** 2 * FIELD) ** 2

    def put(q):
        share = q / np.maximum(hits, 1)
        return np.bincount(cell, share[owner], N ** 3) + np.bincount(own, q[lone], N ** 3)
    mass = put(m)
    return {"gasDen": (mass / mass.mean()).reshape(N, N, N), "gasTemp": (put(m * t) / mass).reshape(N, N, N),
            "gasMetal": (put(m * gas["GFM_Metallicity"] / SOLAR) / mass).reshape(N, N, N),
            "gasB": np.sqrt(put(v * b2) / put(v)).reshape(N, N, N)}, len(lone)


GRIDS = ("gasDen", "gasTemp", "gasMetal", "gasB", "tngPhi", "tngVelDisp")
FIELDS = "gas_density,gas_temperature,gas_metallicity,gas_magnetic,tng_potential,tng_dispersion"


def worst(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30)))


def t_gas():
    s = Snapshot("gas")
    s.chunks("gas", ["Coordinates", "Masses", "ParticleIDs", "InternalEnergy", "Density"])
    s.chunks("columns", ["ElectronAbundance", "StarFormationRate", "GFM_Metallicity", "MagneticField", "ParticleIDs"], files=4)
    rc, log = s.run()
    check("tng-fields: exit 0, all six fields", rc == 0 and all(Path(f"{s.root}.a_{g}").exists() for g in GRIDS), log[-800:])
    side = int(np.ceil(4 * GAS ** (1 / 3) / N))
    ref, lone = reference(s.gas, side)
    check("some gas cells hold no sample, most do", 100 < lone < GAS / 2, lone)
    for g, want in ref.items():
        off = worst(s.grid(g), want)
        check(f"a_{g}: scipy's nearest cells give the same grid", off < 2e-6, off)
    check("a_gasDen: the mean is 1", abs(s.grid("gasDen").mean() - 1) < 1e-6)
    before = {g: Path(f"{s.root}.a_{g}").read_bytes() for g in GRIDS}
    rc, log = s.run()
    check("again: up to date", rc == 0 and "up to date (tng_potential, tng_dispersion, gas_density" in log and "samples" not in log, log[-500:])
    rc, log = s.run("--threads", 1, "--force")
    check("1 thread: the same bytes", rc == 0 and all(Path(f"{s.root}.a_{g}").read_bytes() == before[g] for g in GRIDS), log[-300:])
    rc, log = s.run("--fields", "gas_density", "--samples", 2)
    ref2, _ = reference(s.gas, 2)
    check("--samples 2 --fields gas_density", rc == 0 and worst(s.grid("gasDen"), ref2["gasDen"]) < 2e-6, log[-300:])
    check("... nothing else is written again", Path(f"{s.root}.a_gasB").read_bytes() == before["gasB"])
    rc, log = s.run()
    again = Path(f"{s.root}.a_gasDen").read_bytes() == before["gasDen"]
    check("the default samples again: that grid alone is made anew", rc == 0 and again and "up to date (tng_potential, tng_dispersion, gas_temp" in log, log[-500:])
    left = [p.name for p in s.dir.iterdir() if ".part" in p.name or "partial" in p.name]
    check("no half files stay behind", not left, left)


def t_uniform():
    s = Snapshot("uniform", np.float64)
    s.gas["MagneticField"][:] = np.float32([0.3, 0.0, 0.4])
    s.gas["InternalEnergy"][:] = 1000
    s.gas["ElectronAbundance"][:] = 1.1
    s.gas["StarFormationRate"][:] = 0
    s.chunks("columns", list(s.gas))
    with h5py.File(s.dir / f"combined_{SNAP:03d}.hdf5", "a") as f:
        f["PartType1/SubfindVelDisp"][:] = 120
        f["PartType1/Potential"][:] = -3e6
    rc, log = s.run()
    check("beside a float64 output: float64", rc == 0 and Path(f"{s.root}.a_gasB").stat().st_size == 8 * N ** 3, log[-500:])
    b, t = s.grid("gasB", np.float64), s.grid("gasTemp", np.float64)
    check("a uniform field: h / a^2 x 2.6e-6 G", worst(b, np.full_like(b, 0.5 * H / A ** 2 * FIELD)) < 1e-6, b.mean())
    want = 2 / 3 * 1000 * 1e10 * 4 / (3.28 + 3.04 * 1.1) * 1.672622e-24 / 1.380650e-16
    check("... and temperature", worst(t, np.full_like(t, want)) < 1e-6, (t.mean(), want))
    d, p = s.grid("tngVelDisp", np.float64), s.grid("tngPhi", np.float64)
    check("a constant dispersion squared, a constant potential 0", worst(d, np.full_like(d, 14400.0)) < 1e-6 and np.abs(p).max() < 1e-2, (d.mean(), np.abs(p).max()))
    check("the potential's mean is said", "-4.5e+06 (km/s)²" in log, log[-500:])


def t_dark():
    s = Snapshot("dark")
    rc, log = s.run()
    check("dark matter only: its two fields, exit 0", rc == 0 and [g for g in GRIDS if Path(f"{s.root}.a_{g}").exists()] == ["tngPhi", "tngVelDisp"], log[-500:])
    check("... and the rest is named", "not made: gas_density (no PartType0/Coordinates)" in log, log[-500:])
    phi, disp = s.grid("tngPhi"), s.grid("tngVelDisp")
    check("a_tngPhi: its mean is 0", abs(phi.mean()) < 1, phi.mean())
    x = (np.arange(N) + 0.5) / N
    soft = np.sinc(1 / N), np.sinc(2 / N)
    wave = (1e5 / A) * (soft[0] * np.cos(2 * np.pi * x)[:, None, None] + 0.5 * soft[1] * np.sin(4 * np.pi * x)[None, :, None]) * np.ones((N, N, N))
    check("a wave in the potential, over a", (phi - wave).std() < 0.02 * wave.std(), (phi - wave).std() / wave.std())
    check("the dispersion lies between the particles' own", disp.min() >= 2500 * (1 - 1e-6) and disp.max() <= 8100 * (1 + 1e-6), (disp.min(), disp.max()))
    if DTFE.exists():
        for name, grid, values in (("Potential", phi, s.dm["Potential"] / A), ("SubfindVelDisp", disp, s.dm["SubfindVelDisp"].astype(np.float64) ** 2)):
            f = TMP / f"scalar_{name}.hdf5"
            shutil.copy(s.dir / f"combined_{SNAP:03d}.hdf5", f)
            middle = values.astype(np.float64).mean()
            with h5py.File(f, "a") as h:
                h["PartType1/Own"] = (values - middle).astype(np.float32)
            out = TMP / f"scalar_{name}"
            p = subprocess.run([str(DTFE), str(f), str(out), "--grid", str(N), "--periodic", "--field", "scalar_a", "--scalar-dataset", "Own"],
                               capture_output=True, text=True)
            ref = np.fromfile(f"{out}.a_scalar", np.float32).reshape(N, N, N).astype(np.float64) if p.returncode == 0 else np.zeros((N, N, N))
            ref = ref - ref.mean() if name == "Potential" else ref + middle
            off = np.abs(grid - ref).max() / np.ptp(ref)
            check(f"{name}: ./DTFE --scalar-dataset gives the same grid", p.returncode == 0 and off < 1e-5, (off, p.stdout[-300:] + p.stderr[-300:]))


def t_limits():
    """What the tessellation of the dark matter has to take: few particles, a crowd, a ball at the box's edge, a full disk"""
    rng = np.random.default_rng(8)
    ball = rng.normal(0, 1, (22 ** 3, 3))
    ball *= 0.02 * rng.random((len(ball), 1)) ** (1 / 3) / np.linalg.norm(ball, axis=1)[:, None]
    crowd = rng.random((300000, 3))
    crowd[:270000] = 0.506 + 0.002 * crowd[:270000]
    for name, x, more in (("20^3 particles", rng.random((20 ** 3, 3)), {}), ("all particles in a ball across the box's edge", ball % 1.0, {}),
                          ("nine in ten particles in a crowd, little memory", crowd, {"LAMINA_FREE_GB": "1.12"})):
        s = Snapshot(name.replace(" ", "_").replace("'", ""), dark=x)
        rc, log = s.run("--fields", "tng_dispersion", **more)
        d = s.grid("tngVelDisp") if rc == 0 else np.zeros(1)
        check(f"{name}: made", rc == 0 and d.min() >= 2500 * (1 - 1e-6) and d.max() <= 8100 * (1 + 1e-6), log[-600:])
        if more:
            check("... with a warning", "the densest part of the box needs" in log and "expect swapping" in log, log[-600:])
            rc, log = s.run("--fields", "tng_dispersion", "--force", LAMINA_FREE_GB="8")
            off = np.abs(s.grid("tngVelDisp") - d).max()
            check("... the same grid as with memory", rc == 0 and "expect swapping" not in log and off < 0.01, (off, log[-300:]))

    s = Snapshot("too_many")
    many = 2 ** 32 + 5
    with h5py.File(s.dir / f"combined_{SNAP:03d}.hdf5", "r+") as f:
        for k, v in s.dm.items():
            del f[f"PartType1/{k}"]
            f.create_dataset(f"PartType1/{k}", (many, *v.shape[1:]), v.dtype, chunks=(2 ** 20, *v.shape[1:]))      # (no chunk is written)
        f["Header"].attrs.update({"NumPart_ThisFile": np.array([0, many, 0, 0, 0, 0], np.uint64), "NumPart_Total": np.array([0, many % 2 ** 32, 0, 0, 0, 0], np.uint32),
                                  "NumPart_Total_HighWord": np.array([0, 1, 0, 0, 0, 0], np.uint32)})
    rc, log = s.run("--fields", "tng_dispersion")
    check("more than 2^32 particles: said, before anything is read", rc == 1 and f"particles, and these are {many}" in log, log[-600:])

    def small_disk():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (3 * N ** 3, 3 * N ** 3))
    s = Snapshot("full")
    p = subprocess.run([str(LAMINA), "tng-fields", str(s.root), "--fields", "tng_dispersion"], capture_output=True, text=True, preexec_fn=small_disk)
    log = p.stdout + p.stderr
    left = [f.name for f in s.dir.iterdir() if "tngVelDisp" in f.name]
    check("a file that cannot be written: said as such, nothing half stays", p.returncode == 1 and "a_tngVelDisp" in log and "tessellation of the dark matter failed" not in log and not left, (left, log[-600:]))


def t_columns():
    s = Snapshot("columns")
    rc, log = s.run("--fields", "gas_temperature")
    check("a named field without its columns: an error", rc == 1 and "gas_temperature (no PartType0/Coordinates)" in log and "--tng-fields" in log, log)
    (s.dir / "gas").symlink_to(TMP / "unplugged")
    rc, log = s.run("--fields", "gas_density")
    check("a link to a disk that is not there: said, no download advised", rc == 1 and "a link to" in log and "which is not there" in log and "fetches" not in log, log)
    (s.dir / "gas").unlink()
    s.chunks("columns", list(s.gas), files=4, drop=(1,))
    rc, log = s.run("--fields", "gas_density")
    check("a chunk is missing: said, not used", rc == 1 and "3 of 4 files" in log, log)
    rc, log = s.run("--fields", "gas_density", "--columns", s.dir / f"columns/snap_{SNAP:03d}.0.hdf5")
    check("one chunk given as if it were the snapshot: not used", rc == 1 and f"{GAS // 3} of {GAS} rows" in log, log)
    rc, log = s.run("--fields", "tng_dispersion,gas_density")
    there = [g for g in GRIDS if Path(f"{s.root}.a_{g}").exists()]
    check("one of two named fields lacks its columns: the other one is made, exit 1", rc == 1 and there == ["tngVelDisp"], log)
    s.chunks("columns", list(s.gas), files=4)
    s.chunks("gas", ["Coordinates", "ParticleIDs"], order=np.arange(GAS)[::-1])
    rc, log = s.run("--fields", "gas_density")
    check("rows in another order: refused", rc == 1 and "not in the order of" in log, log)
    rc, log = s.run("--fields", "tng_potential")
    check("... which does not concern the dark matter", rc == 0 and Path(f"{s.root}.a_tngPhi").exists(), log)
    shutil.rmtree(s.dir / "gas")
    elsewhere = TMP / "elsewhere"
    shutil.move(s.dir / "columns", elsewhere)
    rc, log = s.run("--fields", "gas_density", "--columns", elsewhere)
    check("--columns: a folder of its own", rc == 0 and Path(f"{s.root}.a_gasDen").exists(), log)
    before = Path(f"{s.root}.a_gasDen").read_bytes()
    s.gas["Masses"] *= 1 + np.linspace(0, 1, GAS, dtype=np.float32)
    other = shutil.move(s.chunks("columns", list(s.gas), files=4), TMP / "other")
    for f in other.iterdir():
        os.utime(f, (1.6e9, 1.6e9))
    rc, log = s.run("--fields", "gas_density", "--columns", other)
    check("--columns: another folder, of older files: made anew", rc == 0 and Path(f"{s.root}.a_gasDen").read_bytes() != before, log)
    (TMP / "none").mkdir()
    rc, log = s.run("--fields", "gas_density", "--columns", TMP / "none")
    check("--columns: a folder without the snapshot's files is an error", rc == 1 and "no columns of snapshot 050" in log, log)
    with h5py.File(s.dir / f"combined_{SNAP:03d}.hdf5") as f, h5py.File(TMP / "later.hdf5", "w") as g:
        for k in ("Header", "PartType1"):
            f.copy(k, g)
        g["Header"].attrs.update({"Time": 1.0, "Redshift": 0.0})
    rc, log = s.run("--fields", "tng_potential", "--columns", TMP / "later.hdf5")
    check("--columns: of another redshift: refused", rc == 1 and "at z = 0, the grid's snapshot is at z = 0.5" in log, log)
    shutil.move(elsewhere, s.dir / "columns")
    assert s.run()[0] == 0
    apart = TMP / "apart"
    apart.mkdir()
    for p in s.dir.glob("output.a_den*"):
        shutil.copy(p, apart / p.name)
    (apart / "output.gui.json").write_text(json.dumps({"input_file": str(s.dir / f"combined_{SNAP:03d}.hdf5"), "mpc_unit": 1000.0}))
    rc, log = lamina("tng-fields", apart / "output")
    same = all(Path(f"{apart}/output.a_{k}").read_bytes() == Path(f"{s.root}.a_{k}").read_bytes() for k in ("tngPhi", "gasDen") if rc == 0)
    check("an output that stands apart from its snapshot", rc == 0 and same, log)
    # the run read a copy of the snapshot on another disk; the columns lie beside the output
    copy = TMP / "copy" / f"snapdir_{SNAP:03d}"
    copy.mkdir(parents=True)
    shutil.copy(s.dir / f"combined_{SNAP:03d}.hdf5", copy)
    Path(f"{s.root}.gui.json").write_text(json.dumps({"input_file": str(copy / f"combined_{SNAP:03d}.hdf5"), "mpc_unit": 1000.0}))
    rc, log = s.run("--force", "--fields", "gas_density")
    check("columns beside the output, the snapshot read elsewhere", rc == 0 and "gas density" in log, log)
    Path(f"{s.root}.gui.json").unlink()
    stopped = Path(f"{s.root}.a_gasDen.unfinished.4194400")
    stopped.write_bytes(b"0")
    rc, log = s.run("--fields", "gas_density")
    check("a stopped run's half file goes, also when all is up to date", rc == 0 and "up to date" in log and not stopped.exists(), log)
    s.gas["Masses"][5] = np.nan
    s.chunks("columns", list(s.gas))
    Path(f"{s.root}.a_gasDen").unlink()
    rc, log = s.run("--fields", "gas_density")
    check("a mass that is not a number: an error, no grid", rc == 1 and not Path(f"{s.root}.a_gasDen").exists(), log)
    rc, log = s.run("--fields", "gas_colour")
    check("an unknown field: exit 2 with the names", rc == 2 and FIELDS.split(",")[0] in log, log)
    rc, log = s.run("--samples", 99)
    check("--samples 99: exit 2", rc == 2, log)


def t_averages():
    """Over more cells: the temperature and the metallicity by the gas's mass"""
    s = Snapshot("averages")
    s.chunks("columns", list(s.gas))
    assert s.run()[0] == 0
    rho, k = s.grid("gasDen"), N // 5
    rc, log = lamina("coarse", s.root, "--levels", 5)

    def blocks(v):
        return v.reshape(5, k, 5, k, 5, k).sum((1, 3, 5))
    asked = {"output": str(s.root), "component": "value", "axis": 2, "index": 7, "thickness": 6}
    for name, grid in (("gas_temperature", "gasTemp"), ("gas_metallicity", "gasMetal"), ("gas_density", "gasDen")):
        v = s.grid(grid)
        by = np.ones_like(rho) if grid == "gasDen" else rho
        copy = np.fromfile(s.dir / f"coarse5/output.a_{grid}", np.float32).reshape(5, 5, 5)
        check(f"{name}: its coarse copy", rc == 0 and worst(copy, blocks(v * by) / blocks(by)) < 1e-6, log[-300:])
        p = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(TMP)], input=json.dumps([{**asked, "name": name}]), capture_output=True, text=True)
        slab = np.array(json.loads(p.stdout)[0]["values"], float).reshape(N, N) if p.returncode == 0 else np.zeros((N, N))
        want = ((v * by)[:, :, 5:11].sum(2) / by[:, :, 5:11].sum(2))
        check(f"{name}: a map six cells thick", min(worst(slab, want), worst(slab, want.T)) < 1e-6, p.stderr[-300:])
        req = {"op": "average", "output": str(s.root), "name": name, "component": "value", "lo": [0] * 3, "hi": [BOX] * 3, "detail": 10, "out": str(TMP / "avg.f32")}
        p = subprocess.run([str(LAMINA), "explore", "volume", "--root", str(TMP)], input=json.dumps([req]), capture_output=True, text=True)
        got = np.fromfile(TMP / "avg.f32", np.float32).reshape(10, 10, 10)
        k3 = N // 10
        mean = (v * by).reshape(10, k3, 10, k3, 10, k3).sum((1, 3, 5)) / by.reshape(10, k3, 10, k3, 10, k3).sum((1, 3, 5))
        check(f"{name}: the 3D view's blocks", p.returncode == 0 and worst(got, mean) < 1e-6, (p.stdout + p.stderr)[-300:])


def t_driver():
    if not DTFE.exists():
        print("  SKIP lamina run dtfe: ./DTFE is not built")
        return

    def run(s, **more):
        env = {"LAMINA_DATA_ROOT": str(TMP), "LAMINA_REPO": str(REPO), "THREADS": "2", "FIELDS": "density_a", "VOIDS": "0", "KEEP_TESSELLATION": "0", **more}
        return lamina("run", "dtfe", "-s", s.dir.parent.name, "-g", N, SNAP, **env)

    def there(s):
        return [g for g in GRIDS if Path(f"{s.root}.a_{g}").exists()]

    def planned(s, fields):
        rc, log = lamina("diskplan", "--tng-fields", fields, "--", DTFE, s.dir / f"combined_{SNAP:03d}.hdf5", s.root, "--grid", N, "--periodic", "--field", "density_a")
        rows = [ln.split("\t") for ln in log.splitlines() if ln.startswith("DISK-PLAN\t")]
        return {Path(r[4]).name.split(".a_")[-1]: int(r[1]) for r in rows if r[2] == "meanfield-extra"} if rc == 0 else log
    s = Snapshot("driver-1")
    Path(f"{s.root}.a_den").unlink()
    columns = s.chunks("columns", list(s.gas))
    plan = planned(s, "all")
    check("the disk plan: the six files, of the sizes they get", plan == dict.fromkeys(GRIDS, 4 * N ** 3), plan)
    check("... and only those asked for", planned(s, "gas_density") == {"gasDen": 4 * N ** 3})
    rc, log = run(s, TNG_FIELDS="all")
    check("lamina run dtfe with TNG_FIELDS=all: the six grids after the run", rc == 0 and "not written" not in log and "left out" not in log and len(there(s)) == 6, log[-1500:])
    check("... of the planned sizes", all(Path(f"{s.root}.a_{g}").stat().st_size == plan.get(g) for g in there(s)))
    rc, log = run(s, TNG_FIELDS="all")
    check("again: the run and its six grids up to date", rc == 0 and "RUNNING:" not in log and "up to date (tng_potential, tng_dispersion, gas_density" in log, log[-1500:])
    Path(f"{s.root}.a_gasB").unlink()
    rc, log = run(s, TNG_FIELDS="gas_magnetic")
    check("a field asked for later: made beside the run that is up to date", rc == 0 and "RUNNING:" not in log and len(there(s)) == 6, log[-1500:])
    shutil.move(columns, TMP / "driver columns")
    rc, log = run(s, TNG_FIELDS="gas_density")
    check("without the columns: a warning, exit 0", rc == 0 and "WARNING: not all of TNG's own fields were written" in log and "gas_density (no PartType0/Coordinates)" in log, log[-1500:])
    rc, log = run(s, FORCE="1")
    aside = sorted(p.name.split(".a_")[-1] for p in s.dir.glob("output.superseded/*/output.a_*") if p.name.split(".a_")[-1] in GRIDS)
    check("another run: the earlier one's are moved aside with it", rc == 0 and not there(s) and aside == sorted(GRIDS), (aside, log[-1500:]))
    dark = Snapshot("driver-1-Dark")
    check("a -Dark simulation: planned are the two of dark matter", planned(dark, "all") == dict.fromkeys(("tngPhi", "tngVelDisp"), 4 * N ** 3), planned(dark, "all"))
    rc, log = run(dark, TNG_FIELDS="gas_density tng_dispersion")
    check("... of those named, none of gas", rc == 0 and there(dark) == ["tngVelDisp"] and "driver-1-Dark has no gas" in log and "not written" not in log, log[-1500:])


if __name__ == "__main__":
    for t in (t_gas, t_uniform, t_dark, t_limits, t_columns, t_averages, t_driver):
        t()
    sys.exit(summary())
