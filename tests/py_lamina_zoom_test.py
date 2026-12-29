"""lamina zoom (src/analysis/{tools/tool_zoom,sim/zoom_ics,halos/halo_so,sim/treepm_run}.cc) on a small DMO run made here
in numpy: 32^3 particles whose displacements are a sum of plane waves, evolved by 'lamina dmo --code tree'.
  * the cluster list: the mass and radius of its first entries against a count of the particles around their centres.
  * the initial conditions: every fine lattice site in exactly one particle, the mass whole, each particle as large as
    its ID and type say, all matter that ends in the cluster in the finest particles, no jump of more than one size
    between neighbours, the particles of the parent's own size where the parent has them, the parent's waves kept (its
    displacement field at the fine sites, from the plane waves) and small ones added; the same whatever the threads.
  * the run: the cluster's mass and place again, no larger particle in it, momentum kept, the sites and 'Zoom' in the
    snapshots, a run stopped and continued == one that never stopped, --at, --report and the refusals.
  * PS-DTFE and DTFE (when built) read all of a zoom's particle types by themselves and keep its mass.
Usage:  python3 tests/py_lamina_zoom_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy)"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from _harness import REPO, check_ok, setup, summary

TMP = Path(setup("lamina_zoom_", paths=("tests",)))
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



def check(name, ok, detail=""):
    check_ok(name, bool(ok), detail)
    return bool(ok)


ENV = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}


def lamina(*args, **env):
    p = subprocess.run([str(LAMINA), *map(str, args)], capture_output=True, text=True, env={**ENV, **env})
    return p.returncode, p.stdout, p.stderr


# ---- the parent: Zel'dovich displacements of the plane waves below the lattice's Nyquist cube ----
n, L, z0, OM, H = 32, 60.0, 49.0, 0.3089, 0.6774
a0, mean = 1 / (1 + z0), 27.7536627 * OM
rng = np.random.default_rng(5)                          # (its heaviest cluster is one round clump, today and at z = 1:
                                                        # which clump of a merger is found changes with a run's last bits)
ks = np.array([(i, j, k) for i in range(-9, 10) for j in range(-9, 10) for k in range(0, 10)
               if (k > 0 or j > 0 or (j == 0 and i > 0)) and i * i + j * j + k * k <= 81])
kk = 2 * np.pi / L * np.sqrt((ks**2).sum(1))
q_ = kk / 0.2
power = kk * (np.log(1 + 2.34 * q_) / (2.34 * q_)) ** 2 / np.sqrt(1 + 3.89 * q_ + (16.1 * q_) ** 2 + (5.46 * q_) ** 3 + (6.71 * q_) ** 4)
amp = np.sqrt(power) * rng.rayleigh(size=len(ks))
amp *= 1.6 / 40 / np.sqrt((amp**2).sum() / 2)            # the density's rms at the start, 1.6 today if it grew linearly
phase = rng.uniform(0, 2 * np.pi, len(ks))


def displacement(q):
    """Mpc/h at the points q (Mpc/h); div s = -delta, delta = sum amp cos(k q + phase)"""
    out = np.zeros_like(q)
    for lo in range(0, len(q), 4096):
        arg = 2 * np.pi / L * (q[lo:lo + 4096] @ ks.T) + phase
        out[lo:lo + 4096] = -(np.sin(arg) * amp / kk) @ (ks / np.sqrt((ks**2).sum(1))[:, None])
    return out


g = np.arange(n) * L / n
q = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
s = displacement(q)
rate = 100 * np.sqrt(OM / a0**3 + 1 - OM)                # H(a), with f = Omega_m(a)^0.55
f = (OM / a0**3 / (OM / a0**3 + 1 - OM)) ** 0.55
dmo = TMP / "dmo"
(dmo / "ics").mkdir(parents=True)
with h5py.File(dmo / "ics/ics.hdf5", "w") as h:
    hd = h.create_group("Header")
    for k, v in (("BoxSize", L), ("Time", a0), ("Redshift", z0), ("NumFilesPerSnapshot", 1), ("Omega0", OM), ("OmegaLambda", 1 - OM), ("HubbleParam", H)):
        hd.attrs[k] = v
    hd.attrs["NumPart_ThisFile"] = hd.attrs["NumPart_Total"] = np.array([0, n**3, 0, 0, 0, 0], np.uint64)
    hd.attrs["MassTable"] = np.array([0, mean * (L / n) ** 3, 0, 0, 0, 0])
    p1 = h.create_group("PartType1")
    p1["Coordinates"] = np.mod(q + s, L)
    p1["Velocities"] = (np.sqrt(a0) * f * rate * s).astype(np.float32)
    p1["ParticleIDs"] = np.arange(1, n**3 + 1, dtype=np.uint32)
made = ("--sim", "custom", "--box", L, "--seed", 1, "--particles", n, "--zstart", z0, "--code", "tree")
rc, _, log = lamina("dmo", dmo, *made, "--redshifts", "1,0", "--reuse-ics")
if not check("the parent: a 32^3 DMO run to z = 1 and 0", rc == 0, log[-600:]):
    sys.exit(summary())
with h5py.File(dmo / "output/snapshot_001.hdf5") as h:
    order = np.argsort(h["PartType1/ParticleIDs"][...])
    x_end = h["PartType1/Coordinates"][...].astype(float)[order]


def away(x, c):
    d = x - np.asarray(c)
    return np.sqrt(((d - L * np.round(d / L)) ** 2).sum(-1))


# ---- the clusters ----
rc, out, log = lamina("zoom", dmo, "--list", "--json", "--number", 5)
clusters = json.loads(out)["clusters"] if rc == 0 else []
ok = len(clusters) > 1
for c in clusters:
    r = np.sort(away(x_end, c["x_mpc_h"]))
    inside = mean * (L / n) ** 3 * np.searchsorted(r, c["r200c_mpc_h"])
    want = 4 / 3 * np.pi * 200 * 27.7536627 * c["r200c_mpc_h"] ** 3
    ok &= abs(inside * 1e10 / H / c["m200c_msun"] - 1) < 0.02 and abs(want * 1e10 / H / c["m200c_msun"] - 1) < 1e-3
check(f"--list: {len(clusters)} clusters, M200c from the particles within R200c ({', '.join('%.2e' % c['m200c_msun'] for c in clusters[:3])} Msun)", ok, log[-400:])
check("  heaviest first, and kept in the parent run's folder", [c["m200c_msun"] for c in clusters] == sorted((c["m200c_msun"] for c in clusters), reverse=True)
      and (dmo / "clusters_001.json").exists())
one = clusters[0]
short = []
for k in (1, 2):
    (dmo / "clusters_001.json").unlink()
    rc, out, log = lamina("zoom", dmo, "--list", "--json", "--number", k)
    short.append(json.loads(out)["clusters"] if rc == 0 else [])
check("  a shorter list is the beginning of a longer one", short == [clusters[:1], clusters[:2]], str(short)[:300])
shutil.copytree(dmo, TMP / "params")
(TMP / "params/clusters_001.json").unlink()
for file in ("ics/ics.hdf5", "output/snapshot_001.hdf5"):
    with h5py.File(TMP / "params" / file, "a") as h:
        own = {k: h["Header"].attrs.pop(k) for k in ("Omega0", "OmegaLambda", "HubbleParam")}
        if file.startswith("output"):
            h.create_group("Parameters").attrs.update(own)
rc, out, log = lamina("zoom", TMP / "params", "--list", "--json", "--number", 2)
check("  a Gadget-4 DMO run's, which has its cosmology in /Parameters alone: the same clusters", rc == 0 and json.loads(out)["clusters"] == clusters[:2], log[-300:])
rc, _, log = lamina("zoom", dmo, "--halo", 1, "--refine", 2, "--write-only")
check("--write-only: says the particles, the memory and the disk, writes nothing", rc == 0 and "\nlamina zoom: cluster 1 " in "\n" + log and "(built " not in log and "memory: " in log and " GB in all, " in log
      and not dmo.with_name(dmo.name + "-zoom-halo1-2x").exists(), log[-400:])
check("  memory, disk, the force mesh, the particles, then the warnings", re.search(r"  memory: .*; disk: .*\n  force mesh: \d+\^3\n  particles: .*\n  WARNING: ", log), log[-600:])
log = lamina("zoom", dmo, "--halo", 1, "--refine", 2, "--write-only", LAMINA_RAM_GB="64", LAMINA_FREE_GB="0.01")[2]
check("  too little free memory is said", "WARNING: only 0.01 GB of memory is free now: quit other programs first" in log, log[-400:])
# the disk: the initial conditions (68 bytes a particle), the snapshots (56) and two restart files (56 each)
number = sum(int(n) for n in re.findall(r"(\d+) (?:fine|of [\d.e+]+ times their mass|larger still)", log))
size = {}
for z in ("0", "2,1,0"):
    rc, _, log = lamina("zoom", dmo, "--halo", 1, "--refine", 2, "--write-only", "--redshifts", z)
    size[z] = [float(v) for v in re.search(r"disk: ([\d.e-]+) GB in all, ([\d.e-]+) GB a snapshot", log).groups()] if rc == 0 else [0, 0]
check("  the whole zoom's room on the disk", number > 0 and all(abs(size[z][0] / (1e-9 * number * (68 + 56 * k + 112)) - 1) < 0.01
      and abs(size[z][1] / (56e-9 * number) - 1) < 0.01 for z, k in (("0", 1), ("2,1,0", 3))), f"{number} {size}")
many = ",".join(f"{1 + k / 1000:.3f}" for k in range(20000))                  # (more snapshots than a disk holds)
full = dmo.with_name("a full disk")
rc, _, log = lamina("zoom", dmo, "--halo", 1, "--refine", 8, "--redshifts", many, "--out", full, "--write-only")
rc2, _, log2 = lamina("zoom", dmo, "--halo", 1, "--refine", 8, "--redshifts", many, "--out", full)
check("  one that does not fit is said, and refused before its folder is made", rc == 0 and "GB free on that disk: fewer --redshifts or another folder" in log
      and rc2 == 1 and "GB free; this zoom needs about" in log2 and not full.exists(), log[-400:] + log2[-400:])

# ---- the initial conditions ----
small = ("--trace", 2.5, "--grow", 1, "--redshifts", "1,0")                    # (a small region: the box is small)


def read(file, *names):
    out = {k: [] for k in names}
    with h5py.File(file) as h:
        table, kinds = h["Header"].attrs["MassTable"], []
        for t in range(1, 6):
            if f"PartType{t}" not in h:
                continue
            p = h[f"PartType{t}"]
            for k in names:
                out[k].append(np.full(len(p["ParticleIDs"]), table[t]) if k == "Masses" and k not in p else p[k][...])
            kinds.append(np.full(len(p["ParticleIDs"]), t))
        return {k: np.concatenate(v) for k, v in out.items()} | {"type": np.concatenate(kinds), "zoom": dict(h["Zoom"].attrs) if "Zoom" in h else {}}


for m in (2, 4):
    zoom = TMP / f"ics{m}"
    rc, _, log = lamina("zoom", dmo, "--halo", 1, "--refine", m, "--ics-only", "-o", zoom, *small)
    if not check(f"--refine {m} --ics-only", rc == 0, log[-600:]):
        continue
    d = read(zoom / "ics/ics.hdf5", "Coordinates", "LatticeCoordinates", "ParticleIDs", "Masses", "Velocities")
    nf, unit = n * m, mean * (L / n / m) ** 3
    ids = d["ParticleIDs"].astype(np.int64)
    first = np.stack([ids // nf**2, ids // nf % nf, ids % nf], -1)
    side = np.round(np.cbrt(d["Masses"] / unit)).astype(int)
    cube = d["type"] < 5
    filled = np.zeros((nf,) * 3, np.int32)
    largest = np.zeros((nf,) * 3, np.int32)
    # (the sites a particle stands for: cubes of its side; type 5 may be oblong: from its mass, checked by the total)
    for w in np.unique(side[cube]):
        at = first[cube & (side == w)]
        for i in range(w):
            for j in range(w):
                for k in range(w):
                    np.add.at(filled, tuple(((at + (i, j, k)) % nf).T), 1)
                    largest[tuple(((at + (i, j, k)) % nf).T)] = w
    whole = filled.sum() + d["Masses"][~cube].sum() / unit
    check(f"  every fine site in one particle ({len(ids)} particles of {len(np.unique(side))} sizes), the mass whole to {abs(whole / nf**3 - 1):.1e}",
          filled.max() == 1 and abs(whole / nf**3 - 1) < 1e-6 and len(np.unique(ids)) == len(ids) and (cube.all() == (filled.min() == 1)))
    centre = (first[cube] + 0.5 * side[cube, None]) / m - 0.5
    off = d["LatticeCoordinates"][cube] / (L / n) - centre
    check("  LatticeCoordinates are the middles of those sites", np.abs(off - n * np.round(off / n)).max() < 1e-9)
    ends = np.nonzero(away(x_end, one["x_mpc_h"]) < 2.5 * one["r200c_mpc_h"])[0]
    fine = np.ones((nf,) * 3, bool) if m == 1 else largest == 1
    blocks = fine.reshape(n, m, n, m, n, m).all(axis=(1, 3, 5))
    check(f"  the {len(ends)} parent particles that end within 2.5 R200c are all refined ({blocks.sum()} sites are)", blocks.ravel()[ends].all())
    jump = max(np.max(np.maximum(largest, np.roll(largest, 1, ax)) / np.maximum(1, np.minimum(largest, np.roll(largest, 1, ax)))) for ax in range(3)) if cube.all() else 2
    check(f"  neighbours differ by at most a factor {jump:g} in side", jump <= 2)
    move = d["Coordinates"] - d["LatticeCoordinates"]
    move -= L * np.round(move / L)
    same = cube & (side == m)                            # the parent's own particle size: its own particles
    i, j, k = (first[same] // m).T
    old = s[(i * n + j) * n + k]
    check(f"  the {same.sum()} particles of the parent's size sit where the parent has them (to {np.abs(move[same] - old).max():.1e} Mpc/h)", same.sum() > 0 and np.abs(move[same] - old).max() < 1e-4)
    one_ = np.nonzero(d["type"] == 1)[0]
    pick = one_[rng.choice(len(one_), min(3000, len(one_)), replace=False)]
    exact = displacement(d["LatticeCoordinates"][pick])
    extra = move[pick] - exact
    ratio, share = np.sqrt((extra**2).sum(1).mean()), np.sqrt((exact**2).sum(1).mean())
    slope = (move[pick] * exact).sum() / (exact**2).sum()
    check(f"  the finest carry the parent's waves (amplitude {slope:.3f} of them) and small ones besides ({ratio / share:.3f} of their rms)", abs(slope - 1) < 0.03 and 0.005 < ratio / share < 0.5)
    p = (d["Masses"][:, None] * d["Velocities"]).sum(0) / (d["Masses"].sum() * np.sqrt((d["Velocities"] ** 2).sum(1).mean()))
    check(f"  no net motion ({np.abs(p).max():.1e} of the rms velocity)", np.abs(p).max() < 0.02)
    if m == 2:
        beside = dmo.with_name(dmo.name + "-zoom-halo1-2x")           # (also for a folder given with a '/' at its end)
        rc, _, log = lamina("zoom", f"{dmo}/", "--halo", 1, "--refine", 2, "--ics-only", "--threads", 1, *small)
        e = read(beside / "ics/ics.hdf5", "Coordinates", "ParticleIDs", "Velocities")
        check("  the same with one thread, in a folder of its own beside the parent's", rc == 0 and all(np.array_equal(e[k], d[k]) for k in e if k not in ("zoom", "type")), log[-300:])
        rc, _, log = lamina("zoom", dmo, "--halo", 1, "--refine", 2, "--ics-only", "-o", TMP / "seed", "--zoom-seed", 2, *small)
        e = read(TMP / "seed/ics/ics.hdf5", "Coordinates")
        far = d["type"] > 1
        check("  another --zoom-seed: other small waves, the same large particles", rc == 0 and np.array_equal(e["Coordinates"][far], d["Coordinates"][far])
              and np.abs(e["Coordinates"][~far] - d["Coordinates"][~far]).max() > 1e-3, log[-300:])

# ---- the run ----
zoom = TMP / "ics2"
rc, _, log = lamina("zoom", zoom, "--continue")
snap = zoom / "output/snapshot_001.hdf5"
if check("--continue runs what --ics-only made, to z = 1 and 0", rc == 0 and snap.exists() and not (zoom / "tree/restart.hdf5").exists(), log[-800:]):
    d = read(snap, "Coordinates", "InitialCoordinates", "ParticleIDs", "Masses", "Velocities")
    b = read(zoom / "ics/ics.hdf5", "LatticeCoordinates", "ParticleIDs", "Masses")
    check("  its snapshot keeps the order, the masses, the lattice sites and the group Zoom", np.array_equal(d["ParticleIDs"], b["ParticleIDs"])
          and np.allclose(d["Masses"], b["Masses"], rtol=1e-6) and np.abs(d["InitialCoordinates"] - b["LatticeCoordinates"]).max() < 1e-4 and d["zoom"].get("Refinement") == 2)
    p = (d["Masses"][:, None] * d["Velocities"]).sum(0) / (d["Masses"].sum() * np.sqrt((d["Velocities"] ** 2).sum(1).mean()))
    check(f"  the net momentum stays small ({np.abs(p).max():.1e} of the rms)", np.abs(p).max() < 0.02)
    rc, out, log = lamina("zoom", zoom, "--report", "--json")
    r = json.loads(out) if rc == 0 else {}
    zc = r.get("zoom", {})
    within = away(d["Coordinates"], zc.get("x_mpc_h", [0, 0, 0])) < zc.get("r200c_mpc_h", 0)
    count = d["Masses"][within].sum() * 1e10 / H
    check(f"  --report: M200c {zc.get('m200c_msun', 0):.3e} Msun is the mass within R200c ({count:.3e}); the parent's {one['m200c_msun']:.3e}",
          rc == 0 and abs(count / zc["m200c_msun"] - 1) < 0.01 and abs(zc["m200c_msun"] / one["m200c_msun"] - 1) < 0.4 and r["offset_mpc_h"] < one["r200c_mpc_h"], log[-400:])
    # (inside, 250 particles do not tell a cluster's mass well; the matter around it is the same in both)
    for w in (2, 3):
        old, new = mean * (L / n) ** 3 * (away(x_end, one["x_mpc_h"]) < w).sum(), d["Masses"][away(d["Coordinates"], one["x_mpc_h"]) < w].sum()
        check(f"  the mass within {w} Mpc/h of the parent's cluster: {new / old:.3f} times the parent's", abs(new / old - 1) < 0.15)
    check(f"  no larger particle in it (the nearest at {zc.get('nearest_coarse_particle_r200c', 0):.2f} R200c)", (d["type"][within] == 1).all() and zc.get("nearest_coarse_particle_r200c", 0) > 1)
    log = lamina("zoom", dmo, "--halo", 1, "--refine", 2, "--write-only", "-o", TMP / "timed", *small)[2]
    check("  --write-only then says the time of such a zoom", "  time: about " in log, log[-400:])
    check("  cluster.json holds the same", json.loads((zoom / "cluster.json").read_text()) == r)
    # at z = 1 the cluster is elsewhere: found from its matter, beside the parent's of that time
    rc, out, log = lamina("zoom", zoom, "--report", "--json", "--snapshot", 0)
    r = json.loads(out) if rc == 0 else {}
    young, x_then = r.get("zoom", {}), r.get("parent", {}).get("x_mpc_h", one["x_mpc_h"])
    moved, e = away(np.array([x_then]), one["x_mpc_h"])[0], read(zoom / "output/snapshot_000.hdf5", "Coordinates", "Masses")
    old, new = mean * (L / n) ** 3 * (away(read(dmo / "output/snapshot_000.hdf5", "Coordinates")["Coordinates"], x_then) < 3).sum(), e["Masses"][away(e["Coordinates"], x_then) < 3].sum()
    check(f"  --report --snapshot 0: the cluster at z = 1 ({young.get('m200c_msun', 0):.2e} Msun, {moved:.1f} Mpc/h from where it ends), {r.get('offset_mpc_h', 9):.2f} Mpc/h from the parent's; the mass within 3 Mpc/h {new / old:.3f} times",
          rc == 0 and abs(r["redshift"] - 1) < 1e-3 and young["m200c_msun"] < 1.2 * zc["m200c_msun"] and r["offset_mpc_h"] < 1 and abs(new / old - 1) < 0.2, log[-400:] + out[-300:])
    lamina("zoom", zoom, "--report")

    # a run killed after its first restart file and continued ends where the other did
    again = TMP / "again"
    again.mkdir()
    shutil.copytree(zoom / "ics", again / "ics")
    (again / "zoom.json").write_text((zoom / "zoom.json").read_text())
    (again / "output").mkdir()
    p = subprocess.Popen([str(LAMINA), "zoom", str(again), "--continue", "--restart-minutes", "0.02"], env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rest, t = again / "tree/restart.hdf5", time.time()
    while p.poll() is None and not rest.exists() and time.time() - t < 120:
        time.sleep(0.05)
    p.send_signal(signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
    p.wait()
    done = (again / "output/snapshot_001.hdf5").exists()
    rc, _, log = lamina("zoom", again, "--continue")
    e = read(again / "output/snapshot_001.hdf5", "Coordinates") if rc == 0 else None
    off = np.abs(away(e["Coordinates"], d["Coordinates"])) if e else np.array([np.inf])
    check(f"  killed after a restart file and continued: the same end ({np.median(off):.1e} Mpc/h apart in the median)", rc == 0 and not done and "going on at z" in log and np.median(off) < 2e-2, log[-500:])
    rc, _, log = lamina("zoom", zoom, "--continue")
    check("  refused: --continue of a finished run", rc != 0 and "is done" in log, log[-300:])
    (again / "output/snapshot_001.hdf5").unlink()
    rc, _, log = lamina("zoom", again, "--continue")
    e = read(again / "output/snapshot_001.hdf5", "Coordinates") if rc == 0 else {"Coordinates": d["Coordinates"] + 9}
    check("  a run without its restart file starts again from its initial conditions", rc == 0 and "starts again" in log and np.median(away(e["Coordinates"], d["Coordinates"])) < 2e-2, log[-500:])

rc, _, log = lamina("zoom", dmo, "--at", "10,20,30", "--radius", 6, "--refine", 2, "--ics-only", "-o", TMP / "place")
z = json.loads((TMP / "place/zoom.json").read_text()) if rc == 0 else {}
check("--at x,y,z --radius: a place instead of a cluster", rc == 0 and z["target"]["x_mpc_h"] == [10, 20, 30] and "cluster" not in z, log[-400:])
rc, _, log = lamina("zoom", dmo, "--mass", clusters[1]["m200c_msun"] * 1.001, "--refine", 2, "--code", "gadget4", "-o", TMP / "g4", *small)
par = (TMP / "g4/gadget4/param.txt").read_text() if rc == 0 else ""
check("--mass picks the closest cluster; --code gadget4 writes its settings and runs nothing", rc == 0 and json.loads((TMP / "g4/zoom.json").read_text())["target"]["halo"] == 2
      and "InitCondFile ics/ics\n" in par and "SofteningClassOfPartType5 4\n" in par and "NSOFTCLASSES=5" in (TMP / "g4/gadget4/Config.sh").read_text()
      and "ArtBulkViscConst 1.0\n" in par and "MinEgySpec 0\n" in par and "MaxMemSize 2000\n" in par and not list((TMP / "g4/output").iterdir()), log[-400:])
rc, _, log = lamina("zoom", TMP / "g4", "--continue")
check("refused: --continue of a zoom for Gadget-4", rc != 0 and "run_zoom.sh" in log and not list((TMP / "g4/output").iterdir()), log[-300:])
rc, _, log = lamina("zoom", dmo, "--mass", 1e15, "--write-only", "--refine", 2)
check("--mass says when the closest cluster is far off", rc == 0 and "WARNING: the cluster closest to 1.00e+15" in log, log[-400:])
for why, args in (("no target", ()), ("two targets", ("--halo", 1, "--mass", 1e14)), ("--at without --radius", ("--at", "1,2,3")), ("--halo 99999", ("--halo", 99999)),
                  ("--refine 3", ("--halo", 1, "--refine", 3)), ("--softening 1", ("--halo", 1, "--softening", 1)), ("--redshifts x", ("--halo", 1, "--redshifts", "x")),
                  ("the place of a finished zoom", ("--halo", 1, "--refine", 2, "-o", zoom)), ("a region of half the box", ("--at", "1,2,3", "--radius", 20)),
                  ("the folder of another zoom", ("--halo", 2, "--refine", 2, "-o", TMP / "ics4")), ("an output before the start", ("--halo", 1, "--redshifts", "60,0"))):
    rc, _, log = lamina("zoom", dmo, *args)
    check(f"refused: {why}", rc != 0 and not dmo.with_name(dmo.name + "-zoom-halo1-4x").exists(), log[-300:])
rc, _, log = lamina("zoom", TMP, "--list")
check("refused: a folder that is no DMO run", rc != 0 and "ics.hdf5" in log, log[-300:])

# ---- a DMO run that was stopped: it goes on in its own universe only ----
other = TMP / "w07"
other.mkdir()
shutil.copytree(dmo / "ics", other / "ics")
p = subprocess.Popen([str(LAMINA), "dmo", str(other), *map(str, made), "--redshifts", "0", "--reuse-ics", "--w0", "-0.7", "--restart-minutes", "0.02"], env=ENV, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)
rest, t = other / "tree/restart.hdf5", time.time()
while p.poll() is None and not rest.exists() and time.time() - t < 120:
    time.sleep(0.05)
p.kill()
p.wait()
if check("lamina dmo --code tree --w0 -0.7, killed after a restart file", rest.exists()):
    for why, args in (("the Lambda universe", ()), ("another --accuracy", ("--w0", -0.7, "--accuracy", "high")), ("other output redshifts", ("--w0", -0.7, "--redshifts", 0.5))):
        rc, _, log = lamina("dmo", other, *made, "--continue", *args)
        check(f"  refused: --continue in {why}" if not args else f"  refused: --continue with {why}", rc != 0 and "is of a run with" in log, log[-300:])
    rc, _, log = lamina("dmo", other, *made, "--continue", "--w0", -0.7)
    ok = rc == 0 and (other / "output/snapshot_000.hdf5").exists()
    if ok:
        with h5py.File(other / "output/snapshot_000.hdf5") as h:
            ok = h["Header"].attrs["DarkEnergyW0"] == -0.7
    check("  --continue --w0 -0.7 finishes it", ok, log[-500:])

    # a batch job's time limit: it stops with a restart file (exit 75), and goes on from it
    (other / "output/snapshot_000.hdf5").unlink(missing_ok=True)
    job = {"SLURM_JOB_ID": "1", "SLURM_JOB_END_TIME": str(int(time.time()) + 600)}
    rc, _, log = lamina("dmo", other, *made, "--redshifts", 0, "--reuse-ics", "--w0", -0.7, "--time-reserve", 599.9 / 60, **job)
    ok = check("  a time limit stops it with a restart file, exit code 75", rc == 75 and rest.exists() and not (other / "tree/restart.hdf5.part").exists(), log[-500:])
    rc, _, log = lamina("dmo", other, *made, "--continue", "--w0", -0.7)
    check("  and --continue finishes it", ok and rc == 0 and (other / "output/snapshot_000.hdf5").exists() and not rest.exists(), log[-500:])
gpc = TMP / "gpc"
(gpc / "tree").mkdir(parents=True)
with h5py.File(gpc / "tree/restart.hdf5", "w") as h:
    h.create_group("Run").attrs["Version"] = 0
rc, _, log = lamina("dmo", gpc, "--sim", "Gpc", "--particles", 32, "--redshifts", 0, "--continue")
check("a stopped tree run of the Gpc box goes on as one without --code (its default is pm)", rc != 0 and "tree/restart.hdf5: another version" in log, log[-300:])

# ---- the figure ----
p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_zoom.py"), str(zoom), "--out", str(TMP / "figs")], capture_output=True, text=True,
                   env={**ENV, "MPLBACKEND": "Agg", "LAMINA_BIN": str(LAMINA)})
check("plot_zoom.py draws both profiles, a PNG and a PDF", p.returncode == 0 and all((TMP / f"figs/zoom_cluster_profile.{e}").exists() for e in ("png", "pdf")), p.stderr[-500:])

if (Path(os.environ.get("LAMINA_BIN_DIR") or REPO) / "PS-DTFE").exists():
    def maps(option="--parent-map"):
        return subprocess.run([sys.executable, str(REPO / "python/plot/plot_zoom.py"), str(zoom), option, "--cells", "48", "--out", str(TMP / "figs")],
                              capture_output=True, text=True, env={**ENV, "MPLBACKEND": "Agg", "LAMINA_BIN": str(LAMINA)})
    p = maps()
    kept = sorted((zoom / "maps").glob("*"))
    ok = p.returncode == 0 and [k.name[:-8] for k in kept] == ["density_parent", "density_zoom"]
    check("  --parent-map: a map of the zoom and one of the parent run, PNG and PDF, only the maps kept", ok and all((TMP / f"figs/cluster_density_{n}.{e}").exists() for n in ("parent", "zoom") for e in ("png", "pdf")),
          (p.stdout + p.stderr)[-500:] + str(kept))
    # each map against its snapshot's particles, in 12 x 12 columns through the window (the place of the densest cell says
    # little: which clump of a small cluster is the densest changes with a run's last bits)
    window = np.reshape(json.loads((zoom / "zoom.json").read_text())["window"]["mpc_h"], (3, 2))
    for k, file in zip(kept, (dmo / "output/snapshot_001.hdf5", snap)) if ok else []:
        with np.load(k) as f:
            rho, e = f["density"], f["extent"] * H + window[:2].mean(1).repeat(2)
        d = read(file, "Coordinates", "Masses")
        x = window[:, 0] + np.mod(d["Coordinates"] - window[:, 0], L)
        x, m = (v[x[:, 2] < window[2, 1]] for v in (x, d["Masses"]))
        edges = [np.linspace(e[2 * i], e[2 * i + 1], 13) for i in range(2)]
        columns = np.histogram2d(x[:, 0], x[:, 1], edges, weights=m)[0] / (mean * np.diff(edges[0])[0] * np.diff(edges[1])[0] * np.ptp(window[2]))
        cells = [(np.linspace(*edges[i][[0, -1]], 2 * rho.shape[i] + 1)[1::2]) for i in range(2)]
        coarse = [np.histogram2d(*(c.ravel() for c in np.meshgrid(*cells, indexing="ij")), edges, weights=w)[0] for w in (rho.ravel(), None)]
        coarse = coarse[0] / coarse[1]
        alike = np.corrcoef(coarse.ravel(), columns.ravel())[0, 1]
        check(f"    {k.stem}: {rho.shape[0]} cells a side, like the particles in 12 x 12 columns (correlation {alike:.3f}, mean {coarse.mean() / columns.mean():.3f} of theirs)",
              min(rho.shape) >= 48 and alike > 0.8 and abs(coarse.mean() / columns.mean() - 1) < 0.25 and rho.max() > 20 and (rho > 0).all())
    for k in kept[:1]:
        k.replace(k.with_name(k.name.replace("parent", "twin")))                   # (as kept before 2027)
    p = maps("--twin-map")
    check("    drawn again from the kept maps, also those of an earlier version", p.returncode == 0 and "PS-DTFE on" not in p.stdout
          and sorted((zoom / "maps").glob("*")) == kept, (p.stdout + p.stderr)[-300:])

# ---- the density programs ----
for name in ("PS-DTFE", "DTFE"):
    binary = Path(os.environ.get("LAMINA_BIN_DIR") or REPO) / name
    if not binary.exists() or not snap.exists():
        print(f"  SKIP: {binary} not built")
        continue
    p = subprocess.run([str(binary), str(snap), str(TMP / name), "--periodic", "--mpc-unit", "1", "--grid", "32", "--field", "density_a"], capture_output=True, text=True, env=ENV)
    log = p.stdout + p.stderr
    rho = np.fromfile(TMP / f"{name}.a_den", np.float32) if p.returncode == 0 else np.zeros(1)
    check(f"{name} reads every particle type of the zoom by itself: mean density {rho.mean():.5f}", p.returncode == 0 and "zoom simulation" in log and rho.size == 32**3 and abs(rho.mean() - 1) < 1e-3, log[-600:])
    if name == "PS-DTFE":
        c = np.floor(np.array(zc["x_mpc_h"]) / (L / 32)).astype(int) % 32
        near = [rho.reshape(32, 32, 32)[tuple((c + np.array(o)) % 32)] for o in np.ndindex(3, 3, 3)] if rho.size == 32**3 else [0]
        check(f"  with the cluster where it is ({max(near):.0f} times the mean)", max(near) > 20)

sys.exit(summary())
