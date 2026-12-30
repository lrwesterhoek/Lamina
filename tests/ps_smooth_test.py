#!/usr/bin/env python3
"""PS-DTFE '--ps-elements smooth' (src/smooth_sheet.cc, src/io/smooth_sites.cc): the smooth sheet through particles that did
not start on a lattice, against the flow they were drawn from.
  S1  particles scattered over a flow of long waves (1 and 3 streams): the density, streams, velocity and divergence are those
      of the flow itself (a lattice run with 8 times the particles) to a few per cent, many times closer than the Delaunay
      tetrahedra through the same particles; the mean density is 1
  S2  the initial conditions' own displacement: files that hold the particles at z = 127 give the grids of the true starts, in
      comoving Mpc/h and in kpc without h, in a SWIFT file and with GADGET-4's header; '--ps-starts-as-given' leaves the
      displacement in; velocities or units that do not fit are refused, on a lattice start too
  S3  the same particles in another order, in several files, compressed, with IDs that skip numbers, or with their starting
      positions in the snapshot, on more threads, or with the box moved by half its side: the same grids
  S4  the box solved in 2^3 and 3^3 blocks: the same grids
  S5  a window, across the box's edge too, holds the whole run's cells; the sheet kept in '--tessellation-cache' is read
      instead of the snapshot, and one with other sites is not
  S6  '--ps-smooth-sites' and '--ps-subdivide' (by itself finer in a deep zoom); '--ps-annihilation'; '--auto-tune-report' reads no particles
  S7  refusals
  S8  scripts/run_ps_dtfe.sh with PS_ELEMENTS=smooth: 'ps_smooth.*' without the caustics, the sheet kept; keeping it or not is no
      new run, other starts are, and a sheet that is not kept is said (needs ./lamina, single precision)
Usage: tests/ps_smooth_test.py [--no-build] [--binary PS-DTFE]"""

import argparse
import os
import re
import shutil
import subprocess
import sys

import h5py
import numpy as np

from ps_test_helpers import DOUBLE, binary, make_cmd, require

TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "ps_smooth_test")
N, BOX, GRID = 32, 40.0, 32            # particles per axis, Mpc/h, cells per axis
OM, H = 0.3089, 0.6774
REAL = np.float64 if DOUBLE else np.float32
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


WAVES = [((1, 0, 0), 5.2, .3), ((0, 1, 0), 4.4, 1.7), ((0, 0, 1), 4.8, 4.), ((1, 1, 0), 2.8, 2.2), ((0, 1, -1), 2.6, .9), ((2, 0, 1), 1.6, 5.1),
         ((1, -2, 1), 1., 3.3)]


def flow(q):
    """displacement (Mpc/h) of the starting positions q: a few long waves, some of which have crossed"""
    s = np.zeros_like(q)
    for k, a, phase in WAVES:
        k = np.array(k, float)
        s += (a * k / np.linalg.norm(k)) * np.sin(2 * np.pi / BOX * (q @ k) + phase)[:, None]
    return s


VEL = 90.0                             # km/s per Mpc/h of displacement


def lattice(n):
    i = (np.arange(n) + .5) * BOX / n
    return np.stack(np.meshgrid(i, i, i, indexing="ij"), -1).reshape(-1, 3)


def write(path, x, v, ids, a=1.0, parts=1, hfree=False, start=None, mass=1.0, dtype=np.float32, packed=False, code="gadget", box=1.0, **skip):
    unit = 1000 / H if hfree else 1.0
    n = len(x)
    for p in range(parts):
        s = slice(p * n // parts, (p + 1) * n // parts)
        with h5py.File(path + (f".{p}.hdf5" if parts > 1 else ".hdf5"), "w") as f:
            h = f.create_group("Header")
            c = np.zeros(6, np.uint32)
            c[1] = s.stop - s.start
            h.attrs["NumPart_ThisFile"] = c
            c[1] = n
            h.attrs["NumPart_Total"] = c
            h.attrs["NumPart_Total_HighWord"] = np.zeros(6, np.uint32)
            h.attrs["NumFilesPerSnapshot"] = np.int32(parts)
            m = np.zeros(6)
            m[1] = mass
            h.attrs["MassTable"] = m
            h.attrs["Time"], h.attrs["Redshift"], h.attrs["BoxSize"] = a, 1 / a - 1, BOX * unit * box
            if code == "swift":        # (the time in Gyr, v = a dx/dt)
                h.attrs["Code"], h.attrs["Time"], h.attrs["Scale-factor"] = np.bytes_("SWIFT"), 0.01, a
                f.create_group("Cosmology").attrs.update({"Omega_m": OM, "Omega_lambda": 1 - OM, "h": H})
                f.create_group("Units").attrs["Unit length in cgs (U_L)"] = 3.08567758e24 / H
            else:
                keep = h if code == "gadget" else f.create_group("Parameters")
                keep.attrs["Omega0"], keep.attrs["OmegaLambda"], keep.attrs["HubbleParam"] = OM, 1 - OM, H
            if hfree:
                h.attrs["HFreeUnits"] = 1
            g = f.create_group("PartType1")
            z = dict(compression="gzip", shuffle=True, chunks=(1000, 3)) if packed else {}
            g.create_dataset("Coordinates", data=(np.mod(x[s], BOX) * unit).astype(dtype), **z)
            if "velocities" not in skip:
                g.create_dataset("Velocities", data=v[s].astype(np.float32), **z)
            g.create_dataset("ParticleIDs", data=ids[s].astype(np.uint64))
            if start is not None:
                g.create_dataset("InitialCoordinates", data=(np.mod(start[s], BOX) * unit).astype(dtype))
    return path + (".%i.hdf5" if parts > 1 else ".hdf5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--binary", default=None)
    args = ap.parse_args()
    ps = args.binary or binary("PS-DTFE")
    if not args.no_build and not args.binary:
        subprocess.run(make_cmd(), check=True, stdout=subprocess.DEVNULL)
    require(ps)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n PS-DTFE --ps-elements smooth against the flow the particles were drawn from\n" + "=" * 60)
    at = lambda name: os.path.join(TMP, name)

    def call(tag, *options, unit=1, **env):
        """the run's exit status, its log in '<tag>.log'"""
        p = subprocess.run([ps, options[0], at(tag), "--input-format", "105", "--mpc-unit", str(unit), *map(str, options[1:])], capture_output=True, text=True,
                           env={**os.environ, "LAMINA_LATTICE_CACHE_MIN_GB": "0", "OMP_NUM_THREADS": "2", **{k: str(v) for k, v in env.items()}})
        with open(at(tag) + ".log", "w") as f:
            f.write(p.stdout + p.stderr)
        return p.returncode, p.stdout + p.stderr

    COMMON = ["--periodic", "--exact", "--grid", GRID, "--field", "density_a", "velocity_a", "divergence_a"]
    SMOOTH = ["--ps-elements", "smooth"]

    def grids(tag, *options, **more):
        rc, log = call(tag, options[0], *COMMON, *options[1:], **more)
        if rc:
            print("\n".join("      | " + line for line in log.splitlines()[-12:]))
            check(f"run '{tag}'", False, f"exit {rc}")
            sys.exit(1)
        g = {e: np.fromfile(f"{at(tag)}.{e}", REAL).astype(float) for e in ("a_den", "a_streams", "a_vel", "a_velDiv")}
        g["a_vel"] = g["a_vel"].reshape(-1, 3)
        return g

    def apart(a, b):
        """per field the rms difference over the rms of b's own variation"""
        return {e: float(np.sqrt(np.mean((a[e] - b[e]) ** 2)) / np.std(b[e])) for e in b}

    def said(d):
        return ", ".join(f"{name} {d[e]:.1e}" for e, name in (("a_den", "density"), ("a_streams", "streams"), ("a_vel", "velocity"), ("a_velDiv", "divergence")))

    rng = np.random.default_rng(5)
    n3 = N ** 3
    q = np.mod(lattice(N) + rng.uniform(-.35, .35, (n3, 3)) * BOX / N, BOX)
    ids = 1000 + np.arange(n3)
    psi = flow(q)
    snap = write(at("snap"), q + psi, VEL * psi, ids, dtype=np.float64)
    starts = write(at("starts"), q, 0 * q, ids, a=1 / 128, dtype=np.float64)
    ICS = lambda f: ["--ps-lagrangian-input", f]

    # S1
    fine = lattice(2 * N)
    s = flow(fine)
    truth = grids("truth", write(at("fine"), fine + s, VEL * s, np.arange(len(fine)), start=fine, dtype=np.float64), "--ps-elements", "quadratic")
    smooth = grids("smooth", snap, *SMOOTH, *ICS(starts))
    today = grids("today", snap, "--ps-vertex-mass", "--per-tet-gradient", *ICS(starts))
    d, t = apart(smooth, truth), apart(today, truth)
    check("S1 the smooth sheet gives the flow's own grids", d["a_den"] < .08 and d["a_streams"] < .08 and d["a_vel"] < .03 and d["a_velDiv"] < .15, said(d))
    check("S1 closer than the Delaunay tetrahedra through the same particles", all(d[e] < .4 * t[e] for e in ("a_den", "a_vel", "a_velDiv")), "those: " + said(t))
    check("S1 the mean density is 1", abs(smooth["a_den"].mean() - 1) < 2e-6, f"{smooth['a_den'].mean():.9f}")
    check("S1 some cells hold 3 streams", smooth["a_streams"].max() > 2.5, f"at most {smooth['a_streams'].max():.2f}")

    # S2: at a = 1/128 the particles have gone g of the way already, at the velocity of linear theory
    a = 1 / 128
    E = np.sqrt(OM / a ** 3 + 1 - OM)
    f = (OM / a ** 3 / E ** 2) ** .55
    g = .03
    v = g * psi * a * 100 * E * f / np.sqrt(a)
    ic = write(at("z127"), q + g * psi, v, ids, a=a)
    z = grids("z127_run", snap, *SMOOTH, *ICS(ic))
    left = grids("z127_left", snap, *SMOOTH, *ICS(ic), "--ps-starts-as-given")
    d, t = apart(z, smooth), apart(left, smooth)
    check("S2 starts at z = 127 with their displacement taken out: the true starts' grids", max(d.values()) < 2e-3, said(d))
    check("S2 --ps-starts-as-given leaves it in", t["a_den"] > 10 * d["a_den"], said(t))
    kpc = grids("kpc_run", write(at("kpc"), q + psi, VEL * psi, ids, hfree=True, dtype=np.float64), *SMOOTH,
                *ICS(write(at("kpc_ics"), q + g * psi, v, ids, a=a, hfree=True, dtype=np.float64)), unit=1000)
    d = {e: apart(kpc, smooth)[e] for e in ("a_den", "a_streams", "a_vel")}
    check("S2 the same in kpc without h", max(d.values()) < 2e-3, ", ".join(f"{e} {x:.1e}" for e, x in d.items()))
    for label, words in (("swift", "in a SWIFT file"), ("gadget4", "with the cosmology among GADGET-4's parameters")):
        d = apart(grids(label, snap, *SMOOTH, *ICS(write(at(label + "_ics"), q + g * psi, v * (np.sqrt(a) if label == "swift" else 1), ids, a=a, code=label))), smooth)
        check("S2 the same " + words, max(d.values()) < 2e-3, said(d))
    even = np.floor(lattice(N) * N / BOX) * BOX / N        # (a lattice start: the sites on the edges of the cells it is checked on)
    s = flow(even)
    on_lattice = write(at("even"), even + s, VEL * s, ids, dtype=np.float64)
    for label, at_rest, there, factor in (("reversed", q, snap, -1), ("without the root of the scale factor", q, snap, np.sqrt(a)), ("with an h too many", q, snap, 1 / H),
                                          ("tripled, from a lattice", even, on_lattice, 3), ("reversed, from a lattice", even, on_lattice, -1)):
        s = flow(at_rest)
        rc, log = call("z127_wrong", there, *COMMON, *SMOOTH, *ICS(write(at("wrong"), at_rest + g * s, factor * g * s * a * 100 * E * f / np.sqrt(a), ids, a=a)))
        check(f"S2 velocities {label} are refused", rc != 0 and "do not belong to their positions" in log, "" if rc else "it ran")
    rc, log = call("z127_kpc", snap, *COMMON, *SMOOTH, *ICS(write(at("other_box"), q + g * psi, v, ids, a=a, box=1 / H)))
    check("S2 a box in another unit is refused", rc != 0 and "both must be in the same unit" in log)
    rc, log = call("z127_bare", snap, *COMMON, *SMOOTH, *ICS(write(at("bare"), q + g * psi, v, ids, a=a, velocities=False)))
    check("S2 none: a warning, and the positions as they are", rc == 0 and "lack the velocities" in log)

    # S3
    p = rng.permutation(n3)
    skip = ids * 3 + 7
    d = apart(grids("parts_run", write(at("parts"), (q + psi)[p], (VEL * psi)[p], skip[p], parts=3, dtype=np.float64, packed=True), *SMOOTH,
                    *ICS(write(at("parts_ics"), q, 0 * q, skip, a=a, parts=2, dtype=np.float64))), smooth)
    check("S3 shuffled, in 3 files, compressed, with IDs that skip numbers", max(d.values()) < 1e-3, said(d))
    d = apart(grids("own_run", write(at("own"), (q + psi)[p], (VEL * psi)[p], ids[p], start=q[p], dtype=np.float64), *SMOOTH), smooth)
    check("S3 the snapshot's own starting positions", max(d.values()) < 1e-3, said(d))
    d = apart(grids("threads", snap, *SMOOTH, *ICS(starts), OMP_NUM_THREADS=5), smooth)
    check("S3 5 threads instead of 2", max(d.values()) < 1e-3, said(d))

    far = grids("moved_run", write(at("moved"), q + psi + BOX / 2, VEL * psi, ids, dtype=np.float64), *SMOOTH, *ICS(starts))
    d = apart({e: np.roll(x.reshape(GRID, GRID, GRID, -1), (GRID // 2,) * 3, (0, 1, 2)).reshape(smooth[e].shape) for e, x in far.items()}, smooth)
    check("S3 the box moved by half its side", max(d.values()) < 1e-3, said(d))

    # S4: more particles, as the blocks' borders of 8 spacings must leave something between them
    m = 44
    q2 = np.mod(lattice(m) + rng.uniform(-.35, .35, (m ** 3, 3)) * BOX / m, BOX)
    more = [write(at("more"), q2 + flow(q2), VEL * flow(q2), np.arange(m ** 3), dtype=np.float64), *SMOOTH,
            *ICS(write(at("more_starts"), q2, 0 * q2, np.arange(m ** 3), a=a, dtype=np.float64))]
    one = grids("blocks1", *more)
    for b in (2, 3):
        d = apart(grids(f"blocks{b}", *more, LAMINA_TEST_SHEET_BLOCKS=b), one)
        check(f"S4 {b}^3 blocks", f"{b ** 3} blocks" in open(at(f"blocks{b}") + ".log").read() and 0 < max(d.values()) < 5e-3, said(d))

    # S5: cells 24..39 of x (across the edge), 3..12 of y, all of z
    c = BOX / GRID
    window = ["--grid-window", 24 * c, 40 * c, 3 * c, 13 * c, 0, BOX]
    os.makedirs(at("kept"))
    kept = ["--tessellation-cache", at("kept")]
    whole = {e: smooth[e].reshape(GRID, GRID, GRID, -1)[np.arange(24, 40) % GRID][:, 3:13] for e in smooth}
    d = apart(dict(zip(whole, [x.reshape(whole[e].shape) for e, x in grids("window1", snap, *SMOOTH, *ICS(starts), *window, *kept).items()])), whole)
    check("S5 a window across the edge holds the whole run's cells", max(d.values()) < 1e-3, said(d))
    first = grids("window2", snap, *SMOOTH, *ICS(starts), *window, *kept)
    log = open(at("window2") + ".log").read()
    d = apart(dict(zip(whole, [x.reshape(whole[e].shape) for e, x in first.items()])), whole)
    check("S5 the next one reads the sheet kept", "Lattice cached" in log and "for the smooth sheet" not in log and max(d.values()) < 1e-3, said(d))
    grids("window3", snap, *SMOOTH, "--ps-smooth-sites", 1.5, *ICS(starts), *window, *kept)
    check("S5 other sites make a sheet of their own", "Lattice cached" not in open(at("window3") + ".log").read()
          and sum(x.startswith("lattice_") for x in os.listdir(at("kept"))) == 2)

    # S6
    for tag, options in (("sites1.5", ["--ps-smooth-sites", 1.5]), ("sites3", ["--ps-smooth-sites", 3, "--ps-subdivide", 1]), ("cut1", ["--ps-subdivide", 1])):
        d = apart(grids(tag, snap, *SMOOTH, *ICS(starts), *options), truth)
        check("S6 " + " ".join(map(str, options)), d["a_den"] < .12 and d["a_vel"] < .05, said(d))
    # (by itself finer in a deep zoom: 8 cells a site want 4 sub-cubes, 2.3 cells each at most)
    deep, h = [snap, "--periodic", "--exact", "--grid", 16 * N, "--field", "density_a", *SMOOTH, *ICS(starts)], BOX / (16 * N)
    deep += ["--grid-window", 100.5 * h, 131.5 * h, 40.5 * h, 71.5 * h, 7.25 * h, 7.75 * h]
    cuts, zooms = [], []
    for tag, options in (("deep", []), ("deep4", ["--ps-subdivide", 4]), ("deep2", ["--ps-subdivide", 2])):
        rc, log = call(tag, *deep, *options)
        cuts.append(re.findall(r"(\d+) sub-cubes per spacing", log))
        zooms.append(np.fromfile(at(tag) + ".a_den", REAL) if rc == 0 else np.zeros(0))
    whole_cut = re.findall(r"(\d+) sub-cubes per spacing", open(at("cut1") + ".log").read() + open(at("sites1.5") + ".log").read())
    check("S6 the cut follows the grid in a deep zoom", cuts == [["4"], ["4"], ["2"]] and whole_cut == ["1", "2"] and zooms[0].size == 32 * 32
          and np.abs(zooms[1] / zooms[0] - 1).max() < 1e-9 and np.abs(zooms[2] / zooms[0] - 1).max() < .05, f"cuts {cuts} {whole_cut}, {[z.size for z in zooms]} cells")
    if not DOUBLE:                     # (the annihilation signal, of the sheet's own cut)
        got = []
        for tag, there in (("squares", [at("snap.hdf5"), *SMOOTH, *ICS(starts)]), ("squares_true", [at("fine.hdf5"), "--ps-elements", "quadratic"])):
            rc, log = call(tag, there[0], "--periodic", "--grid", GRID, "--ps-annihilation", *there[1:])
            got.append(np.fromfile(at(tag) + ".a_annihilation", np.float32).astype(float) if rc == 0 else np.zeros(1))
            check(f"S6 --ps-annihilation plans its memory ({tag})", rc == 0 and "nan" not in log.lower() and "inf GB" not in log, "" if rc == 0 else log[-300:])
        ratio = got[0] / got[1]
        check("S6 --ps-annihilation as the flow's", len(ratio) == GRID ** 3 and abs(np.median(ratio) - 1) < .03 and np.mean(abs(ratio - 1) < .15) > .8,
              f"median {np.median(ratio):.3f}, within 15% {np.mean(abs(ratio - 1) < .15):.2f} of the cells")
    rc, log = call("report", snap, *COMMON, *SMOOTH, *ICS(starts), "--auto-tune-report")
    check("S6 --auto-tune-report", rc == 0 and "for the smooth sheet" not in log and not os.path.exists(at("report.a_den")))

    # S7
    def refused(label, words, *options, **more):
        rc, log = call("refused", *options, **more)
        check("S7 " + label, rc != 0 and words in log, "" if rc and words in log else f"exit {rc}: " + " ".join(log.split())[-300:])

    base = [snap, *COMMON, *SMOOTH, *ICS(starts)]
    refused("no periodic box", "needs a periodic box", snap, *(o for o in COMMON if o != "--periodic"), *SMOOTH, *ICS(starts))
    refused("no starting positions", "InitialCoordinates", snap, *COMMON, *SMOOTH)
    refused("--ps-lattice-ids", "drop '--ps-lattice-ids'", *base, "--ps-lattice-ids")
    refused("--partition", "cannot be combined", *base, "--partition", 2)
    refused("--ps-stack", "cannot be combined", *base, "--ps-stack", at("none.h5"))
    refused("--sampled", "exact", snap, *(o for o in COMMON if o != "--exact"), "--sampled", *SMOOTH, *ICS(starts))
    refused("more memory than the machine has", "GB. '--ps-smooth-sites 1' takes less", *base, LAMINA_RAM_GB=0.0205)
    refused("5 sites a spacing", "1 to 4", *base, "--ps-smooth-sites", 5)
    refused("--ps-smooth-sites alone", "go with '--ps-elements smooth'", snap, *COMMON, "--ps-smooth-sites", 2, *ICS(starts))
    refused("initial conditions of fewer particles", "count mismatch", snap, *COMMON, *SMOOTH, *ICS(write(at("few"), q[:-5], 0 * q[:-5], ids[:-5])))
    refused("other particles' IDs", "not found", snap, *COMMON, *SMOOTH, *ICS(write(at("others"), q, 0 * q, ids + 9)))
    twice = ids.copy()
    twice[7] = twice[70]
    ball = np.linalg.norm(q - BOX / 2, axis=1) < .25 * BOX
    for label, part in (("in a part of the box", ball), ("with a hole", ~ball)):
        refused("starting positions " + label, "fill the box evenly", write(at("some"), (q + psi)[part], (VEL * psi)[part], ids[part]), *COMMON, *SMOOTH,
                *ICS(write(at("some_ics"), q[part], 0 * q[part], ids[part])))
    refused("two particles with one ID", "repeat an ID", write(at("twice"), q + psi, VEL * psi, twice), *COMMON, *SMOOTH, *ICS(starts))

    # S8
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if DOUBLE or args.binary or not os.access(os.path.join(repo, "lamina"), os.X_OK):
        print("   SKIP  S8 the driver (needs ./lamina and ./PS-DTFE in single precision)")
    else:
        sim = at("TNG/SIM")
        os.makedirs(os.path.join(sim, "snapdir_099"))
        write(os.path.join(sim, "combined_ics"), q + g * psi, v, ids, a=a, hfree=True, dtype=np.float64)
        write(os.path.join(sim, "snapdir_099", "combined_099"), q + psi, VEL * psi, ids, hfree=True, dtype=np.float64)
        root, cache = os.path.join(sim, "snapdir_099", "ps_smooth"), os.path.join(sim, "snapdir_099", ".lamina-tessellation-cache")
        knobs = {k: x for k, x in os.environ.items() if not k.startswith("PS_") and k not in ("OUTPUT_PREFIX", "FIELDS", "FORCE", "LAMINA_SIM")}

        def drive(**env):
            p = subprocess.run([os.path.join(repo, "scripts", "run_ps_dtfe.sh"), "-s", "SIM", "-g", str(GRID), "99"], capture_output=True, text=True,
                               env={**knobs, "OMP_NUM_THREADS": "2", "LAMINA_DATA_ROOT": at("TNG"), "LAMINA_CACHE_DIR": at("cache"), "PS_ELEMENTS": "smooth", "KEEP_TESSELLATION": "1", "FIELDS": "density_a velocity_a", "VOIDS": "0", "MEAN_FIELD_GRIDS": "0",
                                    "LAMINA_LATTICE_CACHE_MIN_GB": "0", **env})
            return p.returncode, p.stdout + p.stderr

        rc, log = drive(AUTO_TUNE_REPORT="plan")
        check("S8 the driver's plan makes no folder", rc == 0 and "AUTO-TUNE-REPORT" in log and not os.path.exists(cache), "" if rc == 0 else log[-400:])
        planned = [int(w.split("=")[1]) for w in log.split() if w.startswith("tessellation_b=")]
        rc, log = drive(LAMINA_VERBOSE="1")
        made = np.fromfile(root + ".a_den", np.float32) if rc == 0 else np.zeros(1)
        check("S8 the driver's run", rc == 0 and np.abs(made - smooth["a_den"]).max() < 1e-3 * smooth["a_den"].max() and os.path.getsize(root + ".caustic") == 4 * GRID ** 3
              and len(os.listdir(cache)) == 1 and "not kept" not in log, "" if rc == 0 else log[-400:])
        kept = sum(os.path.getsize(os.path.join(cache, name)) for name in os.listdir(cache))
        check("S8 the plan knew how much disk the sheet takes", len(planned) == 1 and abs(planned[0] - kept) < .01 * kept, f"{planned} planned, {kept} kept")
        log = open(root + ".runlog").read()
        check("S8 its short log says how many particles, and what was taken out of the starting positions",
              f"Reading {n3} particles from '" in log and "less the displacement their velocities give" in log)
        rc, log = drive(KEEP_TESSELLATION="0")
        check("S8 without KEEP_TESSELLATION: up to date", rc == 0 and "Up to date" in log)
        for name in os.listdir(cache):
            os.remove(os.path.join(cache, name))
        rc, log = drive()
        check("S8 a sheet that is gone: up to date, and said", rc == 0 and "Up to date" in log and "the smooth sheet is not kept" in log)
        rc, log = drive(PS_STARTS_AS_GIVEN="1", LAMINA_LATTICE_CACHE_MIN_GB="1e6")
        check("S8 other starts: a new run; no room for the sheet: said", rc == 0 and "Up to date" not in log and "the smooth sheet is not kept" in log
              and not np.array_equal(made, np.fromfile(root + ".a_den", np.float32)))

    print("=" * 60)
    print("ALL SMOOTH-SHEET CHECKS PASSED" if not failed else f"{failed} SMOOTH-SHEET CHECK(S) FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
