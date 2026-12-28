#!/usr/bin/env python3
"""The start of a run: a snapshot and its initial positions read by every thread, and the passes over the particles before the first
tetrahedron (src/h5_rows.h, src/io/snapshot_rows.cc, src/particle_passes.h, src/dtfe/setup.cc).
  R1  (single) rows of a dataset read from the file itself == HDF5's, whatever its layout, filter and type, and in a time that grows
      with the rows, not with the chunks of the whole dataset; the sum of equal masses == the loop's, bit for bit; the facts of a
      particle list on 1 and 3 threads
  R2  PS-DTFE: every layout of the snapshot and of the initial positions gives the bytes of the general reader
      (LAMINA_SNAPSHOT_STREAM=0), on 1 and 3 threads, with blocks of any size, from memory and from the particle store
  R3  ... IDs from 0, from 1, past 32 bits, shuffled, with gaps; one repeated, one missing, one file longer than the other: an error
  R4  DTFE: the same
  R5  the mean density is the masses' sum in the snapshot's order, equal masses or not, and every other global the same on any thread
  R6  Eulerian positions any number of boxes away are unwrapped to the same tetrahedra
Usage: tests/reading_test.py [--no-build]"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

import h5py
import numpy as np

from ps_test_helpers import DOUBLE, ROOT, binary, make_cmd, require

TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "reading_test")
BOX, SIDE = 100., 16
N = SIDE ** 3
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def layouts(rows):
    """How a dataset may lie in its file: name -> the arguments of h5py's create_dataset for (N, 3)."""
    return {"contiguous": {}, "chunks": dict(chunks=(rows, 3)), "a chunk a column": dict(chunks=(rows, 1)), "chunks of 2 columns": dict(chunks=(rows, 2)),
            "gzip": dict(chunks=(rows, 3), compression="gzip"), "shuffle and gzip": dict(chunks=(rows, 3), compression="gzip", shuffle=True),
            "shuffle": dict(chunks=(rows, 3), shuffle=True), "gzip and a checksum": dict(chunks=(rows, 3), compression="gzip", fletcher32=True)}


def put(group, name, data, how):
    how = dict(how)
    if data.ndim == 1 and "chunks" in how:
        how["chunks"] = how["chunks"][:1]
    group.create_dataset(name, data=data, **how)


def unit_checks():
    print("\nR1  rows, sums and facts")
    made = os.path.join(TMP, "reading_check")
    p = subprocess.run(["make", "-s", "-f", "Makefile", "-f", "tests/reading_check.mk", f"READING_CHECK={made}", made + "-DTFE", made + "-PS-DTFE"],
                       cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        return check("tests/reading_check.cpp compiles", False, (p.stdout + p.stderr)[-1500:])
    for name in ("DTFE", "PS-DTFE"):
        p = subprocess.run([made + "-" + name, "sums"], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "3"})
        check(f"sums and facts as {name} takes them", p.returncode == 0, p.stdout.strip()[-300:])
    rng = np.random.default_rng(1)
    n = 60003
    x, ids = rng.random((n, 3)) * 75000., rng.permutation(n).astype("u8") + 5000000000
    sets = []

    def fill(f):
        for name, how in layouts(7001).items():
            g = f.create_group(name)
            for d, data in (("f8", x), ("f4", x.astype("f4")), ("big-endian", x.astype(">f4")), ("u8", ids), ("u4", (ids - 5000000000).astype("u4")), ("i8", ids.astype("i8"))):
                put(g, d, data, how)
                sets.append(f"{name}/{d}")
            g.create_dataset("never written", shape=(n, 3), dtype="f4", fillvalue=3., **how)
            sets.append(f"{name}/never written")
        d = f.create_dataset("partly written", shape=(n, 3), dtype="f4", fillvalue=7., chunks=(7001, 3))
        d[:20000] = x[:20000]
        sets.append("partly written")

    for tag, how in (("plain", {}), ("a user block before it", dict(userblock_size=1024))):
        sets.clear()
        path = os.path.join(TMP, "rows.hdf5")
        with h5py.File(path, "w", **how) as f:
            fill(f)
        p = subprocess.run([made + "-DTFE", "rows", path, str(n), *sets], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "3"})
        want = "from the file itself" if not how and os.name != "nt" else "by HDF5"
        check(f"{len(sets)} datasets of a file ({tag})", p.returncode == 0 and want in p.stdout, p.stdout.strip()[-300:])
        os.unlink(path)

    path = os.path.join(TMP, "many.hdf5")
    x = (rng.random((640000, 3)) * 75.).astype("f4")
    with h5py.File(path, "w") as f:
        f.create_dataset("gzip", data=x, chunks=(64, 1), compression=1, shuffle=True)
        f.create_dataset("raw", data=x, chunks=(64, 1))
    p = subprocess.run([made + "-DTFE", "chunks", path, "gzip", "raw"], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "3"})
    check("30,000 chunks a dataset: no search through all of them for each one", p.returncode == 0, p.stdout.strip().replace("\n", "; ")[-900:])
    os.unlink(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()
    if not args.no_build and not DOUBLE:
        subprocess.run(make_cmd(), check=True, stdout=subprocess.DEVNULL)
    require(binary("PS-DTFE"))
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(os.path.join(TMP, "store"))
    print("=" * 60 + "\n The start of a run: the reading and the first passes\n" + "=" * 60)
    if not DOUBLE:
        unit_checks()

    # a folded sheet on a glass-like start, the snapshot in cells and the initial positions in an order of their own
    rng = np.random.default_rng(7)
    g = (np.arange(SIDE) + .5) * BOX / SIDE
    q = np.stack([a.ravel() for a in np.meshgrid(g, g, g, indexing="ij")], 1) + rng.uniform(-.3, .3, (N, 3)) * BOX / SIDE
    k = 2 * np.pi / BOX
    psi = 1.4 / k * np.stack([np.sin(k * q[:, (d + 1) % 3]) + .8 * np.sin(k * q[:, d]) for d in range(3)], 1)
    x = (q + psi) % BOX
    v = (80. * psi).astype("f4")
    mass = (.05 * (1. + .2 * rng.standard_normal(N))).astype("f4")
    snap, ic = np.lexsort(tuple(np.floor(x[:, d] / BOX * 5) for d in range(3))), rng.permutation(N)
    ordered = np.arange(1, N + 1, dtype="u8")

    def write(name, order, pos, ids, vel=None, masses=None, how=None, **file):
        path = os.path.join(TMP, name + ".hdf5")
        with h5py.File(path, "w", **file) as h:
            H = h.create_group("Header").attrs
            count = np.zeros(6, "u4"); count[1] = len(order)
            table = np.zeros(6); table[1] = 0. if masses is not None else .05
            H["NumPart_ThisFile"] = count; H["NumPart_Total"] = count; H["MassTable"] = table
            H["NumFilesPerSnapshot"] = 1; H["BoxSize"] = BOX; H["Time"] = 1.; H["Redshift"] = 0.
            H["Omega0"] = .3; H["OmegaLambda"] = .7; H["HubbleParam"] = .7
            G = h.create_group("PartType1")
            for what, data in (("Coordinates", pos), ("ParticleIDs", ids), ("Velocities", vel), ("Masses", masses)):
                if data is not None:
                    put(G, what, data[order], how or {})
        return path

    def program(name, tag, *options, **env):
        """The run's grids by their endings (bytes), and what it said; none where it ended with an error."""
        for file in glob.glob(os.path.join(TMP, tag + ".*")):
            shutil.rmtree(file) if os.path.isdir(file) else os.unlink(file)
        p = subprocess.run([binary(name), *map(str, options[:1]), os.path.join(TMP, tag), "--input-format", "105", "--mpc-unit", "1", "--periodic", "--exact",
                            "--grid", "20", "--field", "density_a", "velocity_a", *map(str, options[1:])], capture_output=True, text=True,
                           env={**os.environ, "LAMINA_GPU": "0", "LAMINA_DEPOSIT_THREADS": "1", **{a: str(b) for a, b in env.items()}})
        files = {}
        for file in sorted(glob.glob(os.path.join(TMP, tag + ".a_*"))):
            with open(file, "rb") as f:
                files[file.rsplit(".", 1)[1]] = f.read()
        return ({} if p.returncode else files), p.stdout + p.stderr

    ps = ("--partition", 2, 2, 1, "--ps-lagrangian-padding", 3, "--max-concurrent", 2, "--ps-vertex-mass")
    store = ("--particle-store", os.path.join(TMP, "store"))
    general = dict(LAMINA_SNAPSHOT_STREAM=0, OMP_NUM_THREADS=3)

    def alike(label, want, *runs):
        """Every run ended well with the grids 'want'."""
        off = [i for i, (files, _) in enumerate(runs) if files != want]
        check(label, bool(want) and not off, "" if want and not off else f"runs {off} of {len(runs)}: " + (runs[off[0]][1][-300:] if off else "no grids"))

    print("\nR2  PS-DTFE: the layouts")
    for dtype in ("f8", "f4"):
        want = None
        for i, (name, how) in enumerate(layouts(611).items()):
            a = write("snap", snap, x.astype(dtype), ordered, v, how=how)
            b = write("ic", ic, q.astype(dtype), ordered if i % 2 else ordered.astype("u4"), how=how)
            run = (a, "--ps-lagrangian-input", b, *ps)
            if want is None:
                want = program("PS-DTFE", "general", *run, **general)[0]
            alike(f"{dtype}, {name}", want, program("PS-DTFE", "t", *run, OMP_NUM_THREADS=3), program("PS-DTFE", "t", *run, OMP_NUM_THREADS=1, LAMINA_STREAM_ROWS=700),
                  program("PS-DTFE", "t", *run, *store, OMP_NUM_THREADS=3, LAMINA_STREAM_ROWS=1500, LAMINA_PARTICLE_STORE_KEEP_GB=0))
        a = write("snap", snap, x.astype(dtype), ordered, v, userblock_size=512)
        b = write("ic", ic, q.astype(">" + dtype), ordered.astype(">u8"), userblock_size=512)
        alike(f"{dtype}, a user block, big-endian initial positions", want, program("PS-DTFE", "t", a, "--ps-lagrangian-input", b, *ps, OMP_NUM_THREADS=3))

    print("\nR3  the IDs")
    want = None
    for name, ids in (("1 .. N", ordered), ("0 .. N-1", ordered - 1), ("from 2^40 + 5", ordered + (1 << 40) + 5), ("shuffled, from 3 N - 7", rng.permutation(N).astype("u8") + 3 * N - 7),
                      ("one gap in the middle", ordered + (ordered > N // 2)), ("gaps, past 32 bits", ordered * 400000 + 7), ("one far away", np.where(ordered == 77, 1 << 50, ordered))):
        a, b = write("snap", snap, x, ids, v), write("ic", ic, q, ids)
        run = (a, "--ps-lagrangian-input", b, *ps)
        want = want or program("PS-DTFE", "general", *run, **general)[0]
        runs = [program("PS-DTFE", "t", *run, OMP_NUM_THREADS=3, LAMINA_STREAM_ROWS=900), program("PS-DTFE", "t", *run, *store, OMP_NUM_THREADS=2, LAMINA_PARTICLE_STORE_KEEP_GB=0)]
        alike(name, want, *runs)
        far = np.ptp(ids) + 1 != N
        check("... " + ("sorted" if far else "found by their place"), ("using sort-based matching" in runs[0][1]) == far and ("using direct indexing" in runs[0][1]) != far)
    a, b = write("snap", snap, x, ordered, v), write("ic", ic, q, ordered)
    for name, ids, why in (("an ID twice (every other in its place)", np.where(ordered == 9, 8, ordered), "repeat an ID"), ("an ID the snapshot has and the file has not", np.where(ordered == 9, 5 * N, ordered), "not found")):
        files, said = program("PS-DTFE", "t", a, "--ps-lagrangian-input", write("bad", ic, q, ids), *ps, OMP_NUM_THREADS=3)
        check(name + ": an error", not files and why in said, "" if why in said else said[-300:])
    files, said = program("PS-DTFE", "t", a, "--ps-lagrangian-input", write("bad", ic[:-3], q, ordered), *ps, OMP_NUM_THREADS=3)
    check("a file with fewer particles: an error", not files and "count mismatch" in said, "" if "count mismatch" in said else said[-300:])

    if os.path.isfile(binary("DTFE")):
        print("\nR4  DTFE: the layouts")
        # (the double build's sums follow the threads)
        want = None
        for name, how in layouts(611).items():
            a = write("snap", snap, x, ordered, v, mass, how=how)
            want = want or program("DTFE", "general", a, **general)[0]
            alike(name, want, program("DTFE", "t", a, OMP_NUM_THREADS=3), program("DTFE", "t", a, OMP_NUM_THREADS=3 if DOUBLE else 1, LAMINA_STREAM_ROWS=700))

    print("\nR5  the run's globals")
    for name, m in (("equal masses", None), ("masses that differ", mass)):
        a, b = write("snap", snap, x, ordered, v, m), write("ic", ic, q, ordered)
        total = 0.
        for w in (np.full(N, np.float64(.05) if DOUBLE else np.float32(.05)) if m is None else m)[snap].tolist():
            total += w
        texts = []
        for how in (dict(OMP_NUM_THREADS=1), dict(OMP_NUM_THREADS=3), general, None):
            cache = os.path.join(TMP, "cache")
            shutil.rmtree(cache, ignore_errors=True)
            os.makedirs(cache)
            files, said = program("PS-DTFE", "t", a, "--ps-lagrangian-input", b, *ps, "--tessellation-cache", cache, *(store if how is None else ()),
                                  **(how or dict(OMP_NUM_THREADS=2, LAMINA_PARTICLE_STORE_KEEP_GB=0)))
            records = glob.glob(os.path.join(cache, "globals_*.txt"))
            texts.append(sorted(line for line in open(records[0]).read().splitlines()) if records else [])
        shutil.rmtree(cache, ignore_errors=True)
        exact = [line.split("=")[1] for line in texts[0] if line.startswith("averageDensityExact=")]
        check(f"{name}: the mean density is the loop's", bool(exact) and float.fromhex(exact[0]) == total / BOX ** 3, "" if exact else f"no record: {said[-300:]}")
        check(f"{name}: the record of 1 thread, of 3, of the general reader and of the store", bool(texts[0]) and all(t == texts[0] for t in texts))

    print("\nR6  the unwrapping")
    away = x + BOX * rng.integers(-3, 4, x.shape)
    b = write("ic", ic, q, ordered)
    grids = [program("PS-DTFE", "t", write("snap", snap, pos, ordered, v), "--ps-lagrangian-input", b, *ps, OMP_NUM_THREADS=t)[0] for pos, t in ((x, 1), (away, 1), (away, 3))]
    real = np.float64 if DOUBLE else np.float32
    if all(grids):
        a, c = (np.frombuffer(f["a_den"], real) for f in grids[:2])
        check("positions up to 3 boxes away: the same density", np.abs(c / a - 1.).max() < 1e-5, f"off by {np.abs(c / a - 1.).max():.1e} at most")
        check("... and the same bytes on 1 and 3 threads", grids[1] == grids[2])
    else:
        check("positions up to 3 boxes away: the runs end well", False)

    shutil.rmtree(TMP, ignore_errors=True)
    print("\n" + ("ALL PASSED" if not failed else f"{failed} FAILED"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
