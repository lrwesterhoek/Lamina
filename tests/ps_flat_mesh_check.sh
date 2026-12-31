#!/usr/bin/env bash
# PS-DTFE '--serve --flat-mesh': point values from the partitions' flat meshes (ps_flat_mesh.h) instead of their cached tessellations.
# Bit-identical to those as long as there are any, and by F30 to F33 near the answers that CGAL's tessellations gave, which are
# stored (tests/golden/grids/ps_flat_mesh_check.npz: _grids.py; how near: limits() and zoomed() below).
#   F1 the first session writes one flat mesh per partition and answers bit-identically to the cached composite (every output:
#      per-stream records, IDs, gradients, caustics, scalars, Lagrangian positions), for a walk, an image plane (the mesh's cell
#      index) and a small request
#   F2 a second session maps the meshes and writes nothing; still bit-identical
#   F3 --ps-vertex-mass from meshes written without it == the cached composite with it
#   F4 a damaged mesh is not read: it is written again, and the answers stay bit-identical
#   F5 with the cached tessellations gone, the meshes alone still answer, bit-identically
#   F6 refusals: --flat-mesh without --tessellation-cache, in a window run, with --ps-flat-tets or lattice elements in a grid
#      run, and in the standard binary
# ... and '--flat-mesh' in a grid run, which leaves its partitions' meshes in the cache itself, on a snapshot with two haloes
# collapsed to 1e-4 of a cell, one of them on the corner of the box, and with every particle's Eulerian place kept to double:
#   F7 the run leaves 8 meshes, no tessellation, and the grids of a run without it (to rounding); a run on 1 thread the same files
#   F8 a server answers from them bit-identically to the cached composite of the CGAL tessellations, at random points, in the
#      haloes, on the box's faces and on the partitions' edges; with --ps-vertex-mass to 1e-12
#   F9 a server with nothing cached makes the same meshes from its own Delaunay, and no tessellation file
#   F10 an exact zoom ('--grid-window') on the meshes alone equals the one on the cached tessellations (to the last digit's rounding)
#      (interior, corner of the box, slab), reads a part of the files, and never the snapshot
#   F11 partitions the own Delaunay leaves (a NaN velocity) get their mesh from CGAL's, with the same answers; a server makes particles with one start one
#      vertex, with the answers of the one particle that they are together
#   F12 sample points and a scalar in the run (which take CGAL's tessellation): its files unchanged, the scalar served and zoomed
#   F13 a damaged mesh: a zoom says so and builds the partition or stops, a second grid run leaves the good ones and writes it again
#   F14 no room: the grids are the same bytes, no mesh or part of one is left, and the run says why
#   F15 a run that is not split keeps nothing and says so
#   F16 four partitions in flight and room for one and a half meshes: one is refused while another is being written
#   F17 '--interlace': the run reports its meshes once (its second pass, on shifted particles, keeps none)
#   F18 a server given no partition takes the split of meshes with its own scalar dataset, and makes its own beside meshes with another
# ... and flat meshes that stay in memory, for a server without a cache folder and for '--sample-points' in a grid run:
#   F19 a server without a cache holds its partitions as flat meshes; bit-identical to the cached composite of the CGAL tessellations, for
#      large and small requests, 1 and 4 threads; --ps-vertex-mass to 1e-12; partitions with NaN velocities go to CGAL
#   F20 points of a grid run read from its flat partitions, before their deposit: the bytes of a run on CGAL's tessellations, for scattered
#      points, repeated ones, planes and a cube of points, in the haloes, on the box's faces and the partitions' edges
#   F21 a server given neither a partition nor a cache splits a box of 262,144 particles by itself, into flat meshes; == CGAL's
#   F22 a box that is not periodic, with particles and points beyond its sides: the same answers as CGAL's, at the first request and later ones
#   F23 --ps-flat-tets: bit-identical to CGAL's in a halo, and no list of all its cells for every point
#   F24 grids of points of 4 to 13 a side, in the box and across its corner: bit-identical, and not much slower than as single points
#   F25 a box of 5 particles, several requests to one server: the answers of a new server for each
#   F26 partitions with and without a cell index in one request, by turns: a new server's answers
#   F27 a point that is no finite number is refused
#   F28 --ps-flat-tets with a sheet pressed flat onto the border of the cell index's buckets: small grids of points on it, at the
#      first request and later ones, have the streams that they have among many others in CGAL's tessellations
#   F29 small grids of points in a halo of many streams: bit-identical, and in less time than as single points
#   F30 the stored answers: folded waves with a scalar, with and without --ps-vertex-mass, from flat meshes
#   F31 ... the snapshot with haloes, in them and elsewhere: from a grid run's meshes, from meshes in memory, and at the points of a grid run
#   F32 ... an exact zoom on the meshes alone, on a halo inside the box and across the box's corner; the dispersion without a gradient too,
#       and in one sweep of the window without and beside one
#   F33 ... a box that a server splits by itself
# ... and what a folder gets without '--flat-mesh' ('--tessellation-cache' alone):
#   F35 compact copies too, whatever the box's size: from a sweep of averages, of values at the cell centres or of both, and from a server
#   F36 nothing more, where it holds the tessellation that CGAL made of this snapshot, whole or in a cube of partitions; a server reads that
# Usage: tests/ps_flat_mesh_check.sh [--no-build] [--write [KEY ...]]   (needs numpy and h5py; --write: with a program that has CGAL's way)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"

TMP="${LAMINA_TEST_TMP}"
# tessellation caches (and so the flat meshes) must live on a LOCAL, non-synced volume
WORK="$(mktemp -d "${TMPDIR:-/tmp}/dtfe-flat.XXXXXX")"
trap 'rm -rf "${WORK}"' EXIT
SNAP="${TMP}/flat_input.hdf5"

echo "============================================================"
echo " flat-mesh point values check"
echo "============================================================"
if [ "${1:-}" != "--no-build" ] && ! precision_double; then
    make DTFE    $(cat o/.build_mode 2>/dev/null || true) >/dev/null
    make PS-DTFE $(cat o_ps/.build_mode 2>/dev/null || true) >/dev/null
fi
precision_require "${PS_BIN}" "${DTFE_BIN}"

"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP}" --n 32 --box 100 --amplitude-factor 1.5 --crossed-waves >/dev/null
"${PY}" - "${SNAP}" <<'PY'
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r+") as f:     # a scalar per particle, for --pts-scalar
    x = f["PartType1/Coordinates"][:].astype(np.float64)
    f["PartType1"].create_dataset("Potential", data=(np.sin(x[:, 0] / 7) + np.cos(x[:, 1] / 5) * x[:, 2] / 50).astype(np.float32))
PY

PYTHONPATH="${ROOT}/python:${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${PY}" - "${SNAP}" "${WORK}" "${PS_BIN}" "${DTFE_BIN}" "${LAMINA_TEST_PRECISION}" "$@" <<'PY'
import glob, os, shutil, subprocess, sys
import numpy as np
from _grids import Stored, close
from dtfelib import Estimator as _Estimator
snap, work, psbin, dtbin, prec = sys.argv[1:6]
class Estimator(_Estimator):
    def __init__(self, *a, **kw):
        kw.setdefault("precision", prec)
        super().__init__(*a, **kw)

fails = []
def check(tag, ok, msg):
    print(f"   {'OK  ' if ok else 'FAIL'} {tag} {msg}")
    if not ok:
        fails.append(tag)

kw = dict(mpc_unit=1, per_stream=True, per_stream_ids=True, lagrangian_positions=True, scalar_dataset="Potential",
          density_gradient=True, velocity_gradient=True, caustics=True)
rng = np.random.default_rng(3)
P = rng.uniform(0, 100, (20000, 3))
u = (np.arange(160) + 0.5) * 100 / 160
U, V = np.meshgrid(u, u)
plane = np.stack([U.ravel(), V.ravel(), np.full(U.size, 37.0)], 1)   # thin: the cell index

def arrays(f):
    return {k: v for k, v in vars(f).items() if isinstance(v, np.ndarray)}
def same(a, b):
    fa, fb = arrays(a), arrays(b)
    return fa.keys() == fb.keys() and all(np.array_equal(fa[k], fb[k], equal_nan=True) for k in fa)
def ask(est):
    return est(P), est(plane), est(P[:30])
stored = Stored("ps_flat_mesh_check")
def limits(name):       # (the program's numbers are 64 bits, a stored one is off by 5e-7 of itself or 4e-6 of the rms)
    if name in ("streams", "stream_ids", "offsets", "caustic", "a_hidden_streams", "causticClass"):
        return "count", 0, 0
    if "density" in name and "gradient" not in name or name in ("a_den", "a_streams"):
        return "own", 1e-5, 2e-6
    return "rms", 2e-5, 1e-5
def zoomed(name):       # (on kept tessellations and meshes the dispersion of a zoom beside a gradient is up to 3e-2 off the brute force in a cell, another number from each compiler; alone, and in one sweep, 1e-5)
    if "Disp" in name:
        return "rms", 1e-1, 5e-3
    return ("rms", 2e-2, 3e-3) if name == "a_massFluxDiv" else ("rms", 1e-4, 2e-5) if limits(name)[0] == "rms" else limits(name)
def as_stored(key, mine, theirs, limits=limits):     # arrays by their names against the stored ones; 'theirs()' has CGAL's way make those
    def grids(found):
        return {k: np.asarray(a).reshape(len(a), 1, 1, -1) for k, a in found.items() if np.size(a)}
    if stored.writing(key):
        found = grids(theirs())
        stored.keep(key, found, own=[k for k in found if limits(k)[0] != "rms"], fine=found)
    why = stored.missing(key)
    return (False, why) if why else close(stored.whole(key), grids(mine), limits)
def all_same(x, y):
    return all(same(a, b) for a, b in zip(x, y))
def files(d):
    return {f: os.stat(f).st_mtime_ns for f in glob.glob(f"{d}/*")}

tess = f"{work}/tess"
os.makedirs(tess)
CGAL = {"LAMINA_FLAT_PARTITION": "0"}
THEIRS = dict(resident=1, env=CGAL)        # a server that keeps CGAL's tessellations in its folder, one of them in memory
with Estimator(snap, partition=2, tessellation_cache=tess, **THEIRS, **kw) as est:
    ref = ask(est)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, progress=True,
               log_path=f"{work}/f1.log", **kw) as est:
    a = ask(est)
    resident = est.resident
flats = sorted(glob.glob(f"{tess}/*.flat"))
log = open(f"{work}/f1.log").read()
check("F1", all_same(ref, a) and len(flats) == 8 and resident == 8 and log.count("flat mesh written") == 8,
      f"first session: {len(flats)} flat meshes written, {resident} of 8 partitions mapped; walk, image plane and small "
      f"request bit-identical to the cached composite (every output)")

before = files(tess)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, progress=True,
               log_path=f"{work}/f2.log", **kw) as est:
    b = ask(est)
log = open(f"{work}/f2.log").read()
check("F2", all_same(ref, b) and before == files(tess) and log.count(": flat mesh,") == 8 and "loading" not in log,
      "second session: every partition mapped from its flat mesh, nothing written or loaded; bit-identical")

with Estimator(snap, partition=2, tessellation_cache=tess, **THEIRS, options=["--ps-vertex-mass"], **kw) as est:
    vref = ask(est)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, options=["--ps-vertex-mass"], **kw) as est:
    v = ask(est)
check("F3", all_same(vref, v) and not np.array_equal(vref[0].density, ref[0].density),
      "--ps-vertex-mass from flat meshes written without it == the cached composite with it (and differs from the default)")

victim = flats[3]
with open(victim, "r+b") as fh:
    fh.truncate(os.path.getsize(victim) // 2)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, progress=True,
               log_path=f"{work}/f4.log", **kw) as est:
    c = ask(est)
log = open(f"{work}/f4.log").read()
check("F4", all_same(ref, c) and log.count("flat mesh written") == 1,
      "a truncated flat mesh is written again (1 partition); answers bit-identical")

for t in glob.glob(f"{tess}/*.tess"):
    os.remove(t)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, **kw) as est:
    d = ask(est)
check("F5", all_same(ref, d) and not glob.glob(f"{tess}/*.tess"),
      "the cached tessellations deleted: the flat meshes alone answer, bit-identically")

def refused(cmd, text):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode != 0 and text in (p.stdout + p.stderr)
out = f"{work}/out"
r1 = refused([psbin, snap, out, "--serve", "--flat-mesh", "--partition", "2", "2", "2"], "give '--tessellation-cache DIR'")
grid8 = [psbin, snap, out, "--flat-mesh", "--tessellation-cache", tess, "--grid", "8"]
r2 = refused(grid8 + ["--grid-window", "10", "20", "10", "20", "10", "20"], "What a whole run kept is read by itself")
r3 = refused([dtbin, snap, out, "--serve", "--flat-mesh", "--tessellation-cache", tess], "standard DTFE keeps no compact copies")
r4 = refused(grid8 + ["--ps-flat-tets"], "drop one of the two")
r5 = refused(grid8 + ["--ps-elements", "quadratic"], "makes no tessellation to keep")
r6 = refused([psbin, snap, out, "--flat-mesh", "--grid", "8"], "give '--tessellation-cache DIR'")
check("F6", r1 and r2 and r3 and r4 and r5 and r6, f"refused: no cache {r1} {r6}, a window {r2}, standard binary {r3}, "
      f"--ps-flat-tets {r4}, --ps-elements {r5}")
# ---------------------------------------------------------------- '--flat-mesh' in a grid run
import h5py, time
def write_snap(path, q, x, v):
    n = len(q)
    with h5py.File(path, "w") as f:
        h = f.create_group("Header")
        count = np.array([0, n, 0, 0, 0, 0])
        for k, val in dict(BoxSize=100.0, MassTable=np.array([0, 1.0, 0, 0, 0, 0]), NumPart_ThisFile=count.astype(np.int32),
                           NumPart_Total=count.astype(np.uint32), NumFilesPerSnapshot=1, Time=1.0, Redshift=0.0, Omega0=0.3,
                           OmegaLambda=0.7, HubbleParam=1.0).items():
            h.attrs[k] = val
        g = f.create_group("PartType1")
        g["Coordinates"], g["InitialCoordinates"] = np.mod(x, 100.0), q
        g["Velocities"], g["ParticleIDs"] = v.astype(np.float32), np.arange(1, n + 1, dtype=np.uint64)
        g["Potential"] = np.sin(q[:, 0] / 7).astype(np.float32)
n = 32          # (with a larger padding the copies beyond 128 would show CGAL's way, which keeps their Lagrangian places as floats)
a = (np.arange(n) + 0.5) * 100 / n
q = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
q = np.mod(q + rng.uniform(-0.2, 0.2, q.shape) * 100 / n, 100)
k = 2 * np.pi / 100
x, v = q + 1.5 / k * np.sin(k * q), 100 * np.cos(k * q) + rng.normal(0, 30, q.shape)
centres = np.array([[50.0, 50.0, 50.0], [0.02, 99.99, 30.0]])
for c, r in zip(centres, (13.0, 11.0)):
    d = q - c
    d -= 100 * np.round(d / 100)
    m = (d ** 2).sum(1) < r * r
    x[m] = c + rng.normal(0, 3e-4, (m.sum(), 3))
halo = f"{work}/halo.hdf5"
write_snap(halo, q, x, v)

edge = rng.uniform(0, 100, (6000, 3))                                # the box's faces and the partitions' (at 50)
for d in range(3):
    edge[2000 * d:2000 * (d + 1), d] = np.tile([0.0, 1e-7, np.nextafter(100.0, 0), 50.0], 500)
inner = (centres[rng.integers(0, 2, 6000)] + rng.normal(0, 4e-4, (6000, 3))) % 100
asked = [rng.uniform(0, 100, (6000, 3)), inner, edge, plane[::4]]
FULL = ["--periodic", "--input-format", "105", "--mpc-unit", "1", "--padding", "50", "--grid", "32", "--exact",
        "--field", "density_a", "velocity_a", "gradient_a", "--ps-caustics", "--ps-vertex-mass", "--ps-no-stream-average"]
VALUES = ["--scalar-dataset", "Potential", "--field", "scalar_a"]    # (a run with a scalar takes CGAL's tessellations)
def grid_run(name, source, *more, threads=2, env=None, fail=False):
    out = f"{work}/{name}"
    p = subprocess.run([psbin, source, out, *FULL, "--partition", "2", "2", "2", *more], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS=str(threads), **(env or {})))
    if (p.returncode != 0) != fail:
        print(p.stdout[-3000:], p.stderr[-2000:])
        raise SystemExit(f"FAIL {name}: exit status {p.returncode}")
    return out, p.stdout + p.stderr
def bytes_of(out):
    return {f[len(out):]: open(f, "rb").read() for f in sorted(glob.glob(out + ".*")) if ".runlog" not in f}
def near(a, b):         # the largest difference over the rms, and the integer grids' bytes
    A, B, worst = bytes_of(a), bytes_of(b), 0.0
    same_names = A.keys() == B.keys() and len(A) > 5
    for s in A:
        if A[s] == B.get(s):
            continue
        if "caustic" in s or "hidden" in s or len(A[s]) != len(B.get(s, b"")):
            return False, s
        real = np.float32 if prec == "single" else np.float64
        u, w = np.frombuffer(A[s], real).astype(float), np.frombuffer(B[s], real).astype(float)
        worst = max(worst, float(np.abs(u - w).max() / np.sqrt(np.mean(u * u))))
    return same_names, worst
def cache(name):
    os.makedirs(f"{work}/{name}")
    return f"{work}/{name}"
def kinds(d):
    names = os.listdir(d)
    return (sum(f.endswith(".flat") for f in names), sum(f.endswith(".tess") for f in names), sum(".part" in f for f in names))
def answers(source, d, vertex_mass=False, values=None, **more):
    with Estimator(source, partition=2, tessellation_cache=d, options=["--ps-vertex-mass"] if vertex_mass else [],
                   **dict(kw, scalar_dataset=values, **more)) as est:
        return [est(p) for p in asked]
def rounding(xs, ys):   # the largest relative difference of the densities; every array that is no density or made of one the same
    worst = 0.0
    for f, g in zip(xs, ys):
        F, G = arrays(f), arrays(g)
        for name in F:
            if np.array_equal(F[name], G[name], equal_nan=True):
                continue
            if "density" not in name and "dispersion" not in name:
                return np.inf
            if name in ("density", "stream_density"):
                worst = max(worst, float(np.nanmax(np.abs(F[name] - G[name]) / np.abs(F[name]))))
    return worst

kept, ref = cache("kept"), cache("ref")
base, _ = grid_run("base", halo)
out7, log7 = grid_run("run7", halo, "--tessellation-cache", kept, "--flat-mesh")
one = cache("one")
grid_run("run7b", halo, "--tessellation-cache", one, "--flat-mesh", threads=1)
ok, worst = near(base, out7)
alike = all(open(f, "rb").read() == open(f.replace(kept, one), "rb").read() for f in glob.glob(f"{kept}/*.flat"))
check("F7", ok and worst < 2e-2 and kinds(kept) == (8, 0, 0) and alike and "compact copies: 8 written, 0 there already" in log7,
      f"a grid run leaves {kinds(kept)[0]} flat meshes and no tessellation; its grids are a plain run's to {worst:.1e} of their rms "
      f"(counts and caustics the same); on 1 thread the same files: {alike}")

cgal = answers(halo, ref, **THEIRS)
mine = answers(halo, kept, flat_mesh=True)
rel = rounding(answers(halo, ref, True, **THEIRS), answers(halo, kept, True, flat_mesh=True))
check("F8", all_same(cgal, mine) and rel < 1e-12 and kinds(kept) == (8, 0, 0) and kinds(ref)[1] == 8,
      f"served from the run's meshes: bit-identical to CGAL's cached composite (haloes, faces, partition edges); "
      f"--ps-vertex-mass to {rel:.1e}")

alone = cache("alone")
own = answers(halo, alone, flat_mesh=True)
single = prec == "single"        # (the own Delaunay serves the single-precision build; a double one keeps CGAL's files)
check("F9", all_same(cgal, own) and kinds(alone) == ((8, 0, 0) if single else (8, 8, 0)),
      f"a server with an empty cache makes them itself: {kinds(alone)[0]} meshes, {kinds(alone)[1]} tessellations, bit-identical")

ZOOM = ["--periodic", "--mpc-unit", "1", "--grid", "64", "--exact", "--field", "density_a", "velocity_a", "dispersion_a", "gradient_a",
        "--ps-caustics", "--partition", "2", "2", "2"]
def zoom(name, source, d, window, *more, options=ZOOM, env=None, fail=False):
    out = f"{work}/{name}"
    p = subprocess.run([psbin, source, out, *options, *(["--tessellation-cache", d] if d else []), "--grid-window", *map(str, window), *more],
                       capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2", LAMINA_WINDOW_LOAD_PROFILE="1", **(env or {})))
    if (p.returncode != 0) != fail:
        print(p.stdout[-3000:], p.stderr[-2000:])
        raise SystemExit(f"FAIL {name}: exit status {p.returncode}")
    return bytes_of(out), p.stdout + p.stderr
def same_zoom(u, w, vertex_mass=False):
    # Byte for byte in single precision. But the dispersion to 1e-6 of its largest: a small difference of the sums, which CGAL's
    # tetrahedra (their corners in another order) round differently; with --ps-vertex-mass so the densities too. A double grid shows
    # that rounding in every field but the whole numbers: 1e-12
    real, most = (np.float32, 1e-6) if single else (np.float64, 1e-12)
    def close(a, b):
        A, B = np.frombuffer(a, real).astype(float), np.frombuffer(b, real).astype(float)
        return A.shape == B.shape and np.abs(A - B).max() <= most * np.abs(A).max()
    def rounded(s):
        return "Disp" in s or (vertex_mass and "a_den" in s) if single else not ("caustic" in s or "hidden" in s)
    return u.keys() == w.keys() and all(u[s] == w[s] or (rounded(s) and close(u[s], w[s])) for s in u)
equal, loads, share, i = [], 0, [], 0
for window in ((44, 56, 44, 56, 48, 52), (96, 104, 95, 105, 25, 35), (0, 100, 0, 100, 29, 31)):
    for more in (["--face-gradient", "--ps-vertex-mass"], ["--per-tet-gradient"]):
        i += 1
        u, _ = zoom(f"zr{i}", halo, ref, window, *more)
        w, logz = zoom(f"zk{i}", halo, kept, window, *more)
        equal.append(len(u) > 8 and same_zoom(u, w, more[-1] == "--ps-vertex-mass"))
        reads = [ln.split("read ")[1].split() for ln in logz.splitlines() if ln.startswith("LAMINA_WINDOW_LOAD_PROFILE: flat mesh")]
        loads += len(reads)
        share.append(sum(float(r[0]) for r in reads) / max(1e-9, sum(float(r[2]) for r in reads)))
check("F10", all(equal) and loads > 6 and kinds(kept) == (8, 0, 0),
      f"{len(equal)} zooms on the meshes alone: the cached tessellations' grids {sum(equal)} of {len(equal)}; {loads} partitions read, "
      f"{100 * min(share):.0f} to {100 * max(share):.0f}% of their files")

pairs = rng.choice(len(q), 60, replace=False)
q2, x2 = q.copy(), x.copy()
q2[pairs[30:]], x2[pairs[30:]] = q[pairs[:30]], x[pairs[:30]]
v4 = v.copy()
v4[pairs[:30]] = 0.5 * (v[pairs[:30]].astype(np.float32).astype(float) + v[pairs[30:]].astype(np.float32))
alone4 = np.setdiff1d(np.arange(len(q)), pairs[30:])
write_snap(f"{work}/together.hdf5", q[alone4], x[alone4], v4[alone4])
v2 = v.copy()
v2[rng.choice(len(q), 8, replace=False), 1] = np.nan
def as_one(xs, ys):      # what the points are given (a stream's IDs and place in the list may be others)
    for F, G in ((arrays(f), arrays(g)) for f, g in zip(xs, ys)):
        if not np.array_equal(F["streams"], G["streams"]):
            return False
        for name in F:
            if not name.startswith("stream") and name != "offsets" and F[name].dtype.kind == "f":
                if np.nanmax(np.abs(F[name] - G[name])) > (1e-4 if name == "density_gradient" else 1e-5) * np.sqrt(np.nanmean(F[name].astype(float) ** 2)):
                    return False
    return True
good = []
for name, (qq, xx, vv) in {"equal": (q2, x2, v), "nan": (q, x, v2)}.items():
    f = f"{work}/{name}.hdf5"
    write_snap(f, qq, xx, vv)
    dk, dr = cache(name + "_kept"), cache(name + "_ref")
    _, log = grid_run(name, f, "--tessellation-cache", dk, "--flat-mesh")
    merged = single and name == "equal"
    theirs, alike = answers(f, dr, **THEIRS), all_same
    good.append(("8 by CGAL" in log or not single) and kinds(dk) == (8, 0, 0) and all_same(theirs, answers(f, dk, flat_mesh=True)))
    if merged:          # (a server's own tessellations hold two particles with one start as one)
        theirs, alike = answers(f"{work}/together.hdf5", cache("together_ref"), **THEIRS), as_one
    said, dn = f"{work}/{name}.serve", cache(name + "_own")       # (a server with an empty cache does the same, and says why)
    good.append(alike(theirs, answers(f, dn, flat_mesh=True, progress=True, log_path=said)) and kinds(dn) == ((8, 0, 0) if merged else (8, 8, 0))
                and (not single or open(said).read().count(": tessellated with CGAL (") == (0 if merged else 8)))
check("F11", all(good), f"NaN velocities: the partitions CGAL tessellates leave their meshes too, in a run and in a server, which says why; served "
      f"bit-identically; two particles with one start: a server's own are one particle with their mean velocity {good}")

pts = f"{work}/pts.bin"
rng.uniform(0, 100, (3000, 3)).astype(np.float64).tofile(pts)
withpts = cache("pts")
r1, _ = grid_run("p1", halo, *VALUES, "--sample-points", pts)
r2, _ = grid_run("p2", halo, *VALUES, "--sample-points", pts, "--tessellation-cache", withpts, "--flat-mesh")
valued = cache("valued")
same12 = all_same(answers(halo, valued, values="Potential", **THEIRS), answers(halo, withpts, values="Potential", flat_mesh=True))
u, _ = zoom("zv1", halo, valued, (44, 56, 44, 56, 48, 52), *VALUES)
w, logz = zoom("zv2", halo, withpts, (44, 56, 44, 56, 48, 52), *VALUES)
check("F12", bytes_of(r1) == bytes_of(r2) and kinds(withpts) == (8, 0, 0) and same12 and same_zoom(u, w) and any("scalar" in s.lower() for s in u)
      and "LAMINA_WINDOW_LOAD_PROFILE: flat mesh" in logz,
      "with sample points and a scalar: the run's grids and points the same bytes, 8 meshes, served and zoomed the same bytes")

flats = sorted(glob.glob(f"{kept}/*.flat"))
whole = open(flats[2], "rb").read()
with open(flats[2], "r+b") as fh:
    fh.truncate(len(whole) * 2 // 3)
slab = (0, 100, 0, 100, 29, 31)
u, _ = zoom("zd1", halo, ref, slab, "--per-tet-gradient")
w, _ = zoom("zd2", halo, kept, slab, "--per-tet-gradient")
stamps = files(kept)
_, log13 = grid_run("run13", halo, "--tessellation-cache", kept, "--flat-mesh")
after = files(kept)
left = [f for f in flats if f != flats[2] and after[f] == stamps[f]]
check("F13", same_zoom(u, w) and "compact copies: 1 written, 7 there already" in log13 and len(left) == 7 and open(flats[2], "rb").read() == whole,
      "a mesh cut short: the zoom builds that partition (the same grids); a grid run writes it again and leaves the other 7")

none = cache("none")
out14, log14 = grid_run("run14", halo, "--tessellation-cache", none, "--flat-mesh", env={"LAMINA_TEST_CACHE_FREE": "1e6"})
check("F14", bytes_of(out14) == bytes_of(out7) and kinds(none) == (0, 0, 0) and "partitions were not kept: one needs" in " ".join(log14.split()),
      "no room on the cache's disk: the grids are complete, no mesh nor a part of one, and the run says why")

whole1 = cache("whole")
p = subprocess.run([psbin, halo, f"{work}/w1", *FULL, "--partition", "1", "1", "1", "--tessellation-cache", whole1, "--flat-mesh"],
                   capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="2"))
check("F15", p.returncode == 0 and kinds(whole1) == (0, 0, 0) and "one tessellation of the whole box, which is not kept" in " ".join(p.stdout.split()),
      "a run in one piece keeps nothing, and says so")

own = float(" ".join(log14.split()).split(" GB of which the run's own files take")[0].split()[-1]) * 1e9
room, least = int(1.01 * own + 1.5 * max(os.path.getsize(f) for f in glob.glob(f"{kept}/*.flat"))), 8
for k in range(12):              # (two copies must be under way at the same time: each waits before it is written)
    two = cache(f"two{k}")
    out16, log16 = grid_run(f"run16_{k}", halo, "--tessellation-cache", two, "--flat-mesh", "--max-concurrent", "4",
                            env={"LAMINA_TEST_CACHE_FREE": str(room), "LAMINA_TEST_CACHE_HOLD_S": "0.5"})
    least = min(least, kinds(two)[0])
    good = bytes_of(out16) == bytes_of(out7) and kinds(two)[1:] == (0, 0)
    if least < 8 or not good:
        break
check("F16", good and 0 < least < 8 and f"{8 - least} of the 8 partitions were not kept" in " ".join(log16.split()),
      f"four partitions at once and room for 1.5 meshes: {least} of 8 written, the grids the same bytes, no part of a mesh left")

both = cache("both")
p = subprocess.run([psbin, halo, f"{work}/run17", *(a for a in FULL if a != "--ps-caustics"), "--partition", "2", "2", "2", "--interlace",
                    "--tessellation-cache", both, "--flat-mesh"], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="2"))
check("F17", p.returncode == 0 and p.stdout.count("compact copies: 8 written") == 1 and p.stdout.count("compact copies:") == 1 and kinds(both) == (8, 0, 0),
      "with '--interlace': 8 meshes, reported once")

splits = []
for values in ("Potential", None):
    with Estimator(halo, tessellation_cache=withpts, flat_mesh=True, **dict(kw, scalar_dataset=values)) as est:
        splits.append((est.n_partitions, *kinds(withpts)))
check("F18", splits[0] == (8, 8, 0, 0) and (splits[1] == (splits[1][0], 8 + splits[1][0], 0, 0) if single else splits[1][0] != 8), "no partition given, 8 meshes with a scalar: a server with it takes "
      f"these {splits[0][0]}, one without it makes {splits[1][0]} of its own")
# ---------------------------------------------------------------- flat meshes that stay in memory
class setenv:
    def __init__(self, **kv):
        self.kv = kv
    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        os.environ.update(self.kv)
    def __exit__(self, *_):
        for k, v in self.old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
def held(source, vertex_mass=False, threads=2, parts=2):
    said = f"{work}/held.log"
    with setenv(OMP_NUM_THREADS=str(threads)):
        with Estimator(source, partition=parts, progress=True, log_path=said, options=["--ps-vertex-mass"] if vertex_mass else [],
                       **dict(kw, scalar_dataset=None)) as est:
            got = [est(p) for p in asked] + [est(asked[1][:20]), est(asked[2][:1])]
            return got, est.n_partitions, open(said).read()
few = [asked[1][:20], asked[2][:1]]
with Estimator(halo, partition=2, tessellation_cache=ref, **THEIRS, **dict(kw, scalar_dataset=None)) as est:
    theirs = cgal + [est(p) for p in few]
runs19 = [held(halo, threads=t) for t in (1, 4)]
ok19 = [all_same(theirs, got) and log.count("built as a flat mesh") == (8 if single else 0) for got, _, log in runs19]
rel = rounding(answers(halo, ref, True, **THEIRS), held(halo, True)[0][:len(asked)])
odd = []
for name in ("equal", "nan"):
    got, _, log = held(f"{work}/{name}.hdf5")
    merged = single and name == "equal"
    odd.append((as_one if merged else all_same)(answers(f"{work}/{'together' if merged else name}.hdf5", f"{work}/{'together' if merged else name}_ref", **THEIRS), got[:len(asked)])
               and (not single or log.count(": tessellated with CGAL (") == (0 if merged else 8)))
check("F19", all(ok19) and rel < 1e-12 and all(odd), f"a server without a cache: {8 if single else 0} of 8 partitions are flat meshes in "
      f"memory; bit-identical to the cached composite on 1 and 4 threads {ok19}, --ps-vertex-mass to {rel:.1e}, equal starts and NaN "
      f"velocities {odd}")

g = (np.arange(24) + 0.5) * 100 / 24
cube = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
sets = {"scattered": np.concatenate([*asked, asked[1][::-1], np.repeat(asked[2][:5], 40, 0)]), "plane": plane, "cube": cube, "one": edge[:1]}
EXTRA = ["--ps-per-stream", "--ps-per-stream-ids", "--ps-per-stream-lagrangian", "--pts-den-grad", "--pts-vel-grad"]
equal20, sizes, off = [], [], 0.0
PLAIN = [w for w in FULL if w != "--ps-vertex-mass"]
def run_points(options, f, env, threads):
    out = f"{work}/p20"
    for old in glob.glob(out + ".*"):
        os.remove(old)
    p = subprocess.run([psbin, halo, out, *options, "--partition", "2", "2", "2", "--sample-points", f], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS=str(threads), **env))
    if p.returncode:
        raise SystemExit(f"FAIL p20: {p.stdout[-2000:]} {p.stderr[-2000:]}")
    return {s: b for s, b in bytes_of(out).items() if ".pts_" in s}
for name, points in sets.items():
    f = f"{work}/{name}.bin"
    points.astype(np.float64).tofile(f)
    for more in ([], EXTRA):
        theirs = run_points(PLAIN + more, f, CGAL, 2)
        mine = [run_points(PLAIN + more, f, {}, t) for t in (1, 4)]
        sizes.append(len(theirs))
        equal20.append(all(m == theirs for m in mine))
    u, w = (np.frombuffer(run_points(FULL, f, env, 2)[".pts_den"], float) for env in (CGAL, {}))
    off = max(off, float(np.abs(u - w).max() / np.abs(u).max()), float((np.abs(u - w) / np.maximum(np.abs(u), 1e-300)).max()))
check("F20", all(equal20) and min(sizes) >= 3 and max(sizes) > min(sizes) + 3 and off < 1e-12,
      f"points of a grid run: the bytes of CGAL's tessellations in {sum(equal20)} of {len(equal20)} runs ({min(sizes)} to {max(sizes)} "
      f"outputs), --ps-vertex-mass to {off:.1e}")

n = 64
a = (np.arange(n) + 0.5) * 100 / n
q = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
q = np.mod(q + rng.uniform(-0.2, 0.2, q.shape) * 100 / n, 100)
large = f"{work}/large.hdf5"
k = 2 * np.pi / 100
write_snap(large, q, q + 1.5 / k * np.sin(k * q), 100 * np.cos(k * q))
got, nparts, log = held(large, parts=None)
side = round(nparts ** (1 / 3))
with setenv(LAMINA_FLAT_PARTITION="0"):
    theirs = held(large, parts=side)[0] if nparts > 1 else []
flat = log.count("built as a flat mesh")
check("F21", (nparts > 1 and side ** 3 == nparts and flat == nparts and all_same(theirs, got)) if single else flat == 0,
      f"neither partition nor cache, {n ** 3} particles: {nparts} partitions, {flat} of them flat meshes, bit-identical to CGAL's")

def peak(est):
    return next(int(l.split()[1]) / 1e6 for l in open(f"/proc/{est._proc.pid}/status") if l.startswith("VmHWM")) if os.path.exists("/proc/self/status") else 0.0
def requests(source, points, d=None, **more):   # the answers of one server, one after the other
    with Estimator(source, partition=more.pop("partition", 2), tessellation_cache=d, **{**kw, "scalar_dataset": None, **more}) as est:
        return [est(p) for p in points]

ajar = f"{work}/ajar.hdf5"
inside = np.stack(np.meshgrid(*[(np.arange(24) + 0.5) / 24] * 3, indexing="ij"), -1).reshape(-1, 3)
m = 24
q3 = 20 + (np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5 + rng.uniform(-0.2, 0.2, (m ** 3, 3))) * 60 / m
with h5py.File(halo, "r") as f:
    head = dict(f["Header"].attrs)
with h5py.File(ajar, "w") as f:             # a clump that reaches over the box's side at x = 100 (particles are not wrapped)
    h, count = f.create_group("Header"), np.array([0, len(q3), 0, 0, 0, 0])
    for key, val in {**head, "NumPart_ThisFile": count.astype(np.int32), "NumPart_Total": count.astype(np.uint32)}.items():
        h.attrs[key] = val
    g = f.create_group("PartType1")
    g["Coordinates"] = 50 + 12 * np.sin((q3 - 50) / 9) + np.array([46.0, 0, 0])
    g["InitialCoordinates"], g["Velocities"] = q3, np.cos(q3 / 7).astype(np.float32)
    g["ParticleIDs"] = np.arange(1, len(q3) + 1, dtype=np.uint64)
low, span = np.array([85.0, 36, 36]), np.array([22.0, 28, 28])
U, V = np.meshgrid(*[(np.arange(120) + 0.5) * 28 / 120 + 36] * 2)
beyond = [low + span * rng.uniform(0, 1, (3000, 3)), np.stack([np.full(U.size, 102.0), U.ravel(), V.ravel()], 1), low + span * inside]
ajar_ref = requests(ajar, beyond, cache("ajar_ref"), **THEIRS, periodic=False)
got22 = [requests(ajar, [p] * 6, cache(f"ajar{i}"), flat_mesh=True, periodic=False) for i, p in enumerate(beyond)]
out = [int((f.streams[p[:, 0] > 100] > 0).sum()) for f, p in zip(ajar_ref, beyond)]
check("F22", all(same(f, r) for fs, r in zip(got22, ajar_ref) for f in fs) and min(out[0], out[2]) > 0,
      f"not periodic, particles and points beyond the box: 6 requests of points, a plane and a cube each, all as CGAL's ({out} points beyond with streams)")

n = 32
q4 = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) * 100 / n] * 3, indexing="ij"), -1).reshape(-1, 3) + rng.uniform(-0.3, 0.3, (n ** 3, 3))
tight = (np.abs(q4 - 50) < 41).all(1)      # half of all particles in one small smooth clump
x4 = np.where(tight[:, None], 50.3 + (q4 - 50) / 41 * 0.03, q4)
dense = f"{work}/dense.hdf5"
write_snap(dense, np.mod(q4, 100), x4, np.zeros_like(q4))
core = 50.3 + 0.03 * rng.uniform(-0.9, 0.9, (2048, 3))
flat_tets = dict(partition=(2, 1, 1), options=["--ps-flat-tets"], per_stream=False, per_stream_ids=False, lagrangian_positions=False)
theirs = requests(dense, [core], cache("dense_ref"), **THEIRS, **flat_tets)[0]
with setenv(OMP_NUM_THREADS="2"):
    with Estimator(dense, tessellation_cache=cache("dense"), flat_mesh=True, **{**kw, "scalar_dataset": None, **flat_tets}) as est:
        est(rng.uniform(0, 100, (2000, 3)))
        before23 = peak(est)
        mine = est(core)
        grown = peak(est) - before23
check("F23", same(theirs, mine) and grown < 0.18, f"--ps-flat-tets in a clump of {tight.sum()} particles: bit-identical to CGAL's, {grown:.2f} GB more at the peak")

ref24, own24, slow = cache("ref24"), cache("own24"), []
sides = [np.stack(np.meshgrid(*[lo + (np.arange(c) + 0.5) * wide / c] * 3, indexing="ij"), -1).reshape(-1, 3)
         for c, lo, wide in ((4, 0, 100), (8, 0, 100), (12, 0, 100), (13, 0, 100), (8, -1, 2), (8, 49, 2))]
few24 = dict(per_stream=False, per_stream_ids=False, lagrangian_positions=False, scalar_dataset=None)
theirs = requests(large, sides, ref24, **THEIRS, **few24)
with Estimator(large, partition=2, tessellation_cache=own24, flat_mesh=True, **{**kw, **few24}) as est:
    mine = [est(p) for p in sides]
    single24 = []
    for p, f in zip(sides, mine):
        both24 = [[], []]
        for _ in range(7):
            for k, points in enumerate((p, np.concatenate([p, rng.uniform(0, 100, (1, 3))]))):
                t0 = time.perf_counter()
                g = est(points)
                both24[k].append(time.perf_counter() - t0)
        single24.append(all(np.array_equal(a, arrays(g)[name][:len(a)], equal_nan=True) for name, a in arrays(f).items()))      # (one more point: each by itself)
        slow.append(np.median(both24[0]) / np.median(both24[1]))
check("F24", all(map(same, theirs, mine)) and all(single24) and max(slow) < 6, "grids of 4 to 13 points a side, and two of 8 over 2 Mpc, one of them across the box's corner: "
      f"bit-identical, {' '.join(f'{s:.1f}' for s in slow)} times as long as with one more point, off the grid")

five = np.array([[1, 1, 1], [9, 1, 1], [1, 9, 1], [1, 1, 9], [9, 9, 9]], float)
asked25 = [rng.uniform(0, 10, (c, 3)) for c in (6000, 6000, 6000, 4000)]
def tiny():
    return Estimator.from_arrays(five, velocities=five, lagrangian=five, box=((0, 0, 0), (10, 10, 10)), periodic=False)
with tiny() as est:
    mine = [est(p) for p in asked25]
fresh = []
for p in asked25:
    with tiny() as est:
        fresh.append(est(p))
check("F25", all(map(same, fresh, mine)) and all((f.streams > 0).any() for f in fresh), f"5 particles, 4 requests: {[int((f.streams > 0).sum()) for f in mine]} points inside, as from a new server each")

slabs, corner = cache("slabs"), np.stack([5 + 0.01 * rng.uniform(0, 1, 40), *(rng.uniform(0, 100, (2, 40)))], 1)
wide = plane[:, [2, 0, 1]] * [0, 1, 1] + [37.0, 0, 0]
across = plane[rng.permutation(len(plane))]
one26 = dict(partition=(8, 1, 1), resident=8)
mine = requests(halo, [corner] * 12 + [across, plane, across[:700], wide, across], slabs, **one26)[-5:]
fresh = [requests(halo, [p], slabs, **one26)[0] for p in (across, plane, across[:700], wide, across)]
check("F26", all(map(same, fresh, mine)), "8 slabs, after small requests to one of them: planes and points as from a new server each")

bad = P[:100].copy()
bad[7, 1] = np.inf
bad.tofile(f"{work}/bad.bin")
refused27 = refused([psbin, halo, out14, *FULL, "--sample-points", f"{work}/bad.bin"], "finite")
try:
    requests(halo, [bad], slabs, **one26)
    refused27 = False
except ValueError as err:
    refused27 = refused27 and "finite" in str(err)
check("F27", refused27, "a coordinate that is infinite is refused, by a run and by a server")

n = 64
q6 = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) * 100 / n] * 3, indexing="ij"), -1).reshape(-1, 3) + rng.uniform(-0.15, 0.15, (n ** 3, 3))
x6, pressed = q6.copy(), f"{work}/pressed.hdf5"
sheet = np.abs(q6[:, 2] - 50) < 10
x6[sheet, 2] = 50 + (q6[sheet, 2] - 50) * 1e-8
write_snap(pressed, np.mod(q6, 100), np.mod(x6, 100), np.zeros_like(q6))
def layers(c, m):
    return np.stack(np.meshgrid(*[(np.arange(c) + 0.5) * 100 / c] * 2, np.arange(m) * 100 / m + 1e-7, indexing="ij"), -1).reshape(-1, 3)
asked28 = [layers(12, 10), layers(14, 14), layers(8, 4)]
some = dict(per_stream=False, per_stream_ids=False, lagrangian_positions=False, options=["--ps-flat-tets"])
with setenv(LAMINA_FLAT_PARTITION="0"):
    many = requests(pressed, [np.concatenate([p, rng.uniform(0, 100, (200000, 3))]) for p in asked28], **some)
    few28 = requests(pressed, asked28 * 2, **some)
got28 = [f for i, p in enumerate(asked28) for f in requests(pressed, [p] * 5, cache(f"pressed{i}"), flat_mesh=True, **some)]
off28 = [int((f.streams != many[i // 5].streams[:len(f.streams)]).sum()) for i, f in enumerate(got28)]
off28 += [int((f.streams != many[i % 3].streams[:len(f.streams)]).sum()) for i, f in enumerate(few28)]
check("F28", not any(off28) and all(f.streams[:len(p)].max() > 2 for f, p in zip(many, asked28)),
      f"--ps-flat-tets, a sheet flat to 1e-8: {sum(off28)} points of {len(off28)} small requests with other streams than in a large one of CGAL's")

centre, reach = np.array([25., 30, 35]), 20.
d29 = q6 - centre
r29 = np.sqrt((d29 ** 2).sum(1))
clump = r29 < reach
x7 = q6.copy()
x7[clump] = centre + 0.2 * np.sin(d29[clump] / reach * np.pi * 1.7) * (r29[clump, None] / reach)
folded = f"{work}/folded.hdf5"
write_snap(folded, np.mod(q6, 100), np.mod(x7, 100), np.zeros_like(q6))
v = lambda c, w: (np.arange(c) + 0.5) / c * w - w / 2
zooms = [centre + np.stack(np.meshgrid(*a, indexing="ij"), -1).reshape(-1, 3) for a in ((v(60, 0.4), v(60, 0.4), [0.]), [v(12, 0.4)] * 3, [v(6, 0.3)] * 3)]
theirs, slow = requests(folded, zooms, cache("folded_ref"), **THEIRS, **few24), []
mine, single29, own29 = [], [], cache("folded")
for held29 in (True, False) if single else (False,):        # trees of the cells from the start, or the files' own index
    for p in zooms:
        with Estimator(folded, partition=2, tessellation_cache=None if held29 else own29, flat_mesh=not held29, **{**kw, **few24}) as est:
            took = [[], []]
            for i in range(8):
                for k, points in enumerate((p, np.concatenate([p, p[:1] + 1e-3]))):     # (one more off the grid: single points)
                    if k and i > 4:
                        continue
                    t0 = time.perf_counter()
                    f = est(points)
                    took[k].append(time.perf_counter() - t0)
                    if k == 0 and i in (0, 7):
                        mine.append(f)
                    if k:
                        single29.append(all(np.array_equal(a, arrays(f)[name][:len(a)], equal_nan=True) for name, a in arrays(mine[-1]).items()))
        if len(p) > 1000:                   # (few points take no longer one by one)
            slow.append(np.median(took[0]) / np.median(took[1]))
check("F29", all(same(theirs[i // 2 % 3], f) for i, f in enumerate(mine)) and all(single29) and max(slow) < 0.7, f"grids of {', '.join(str(len(p)) for p in zooms)} points in a halo of "
      f"{max(f.streams.max() for f in theirs):.0f} streams: bit-identical, {' '.join(f'{s:.2f}' for s in slow)} times as long as as single points")
# ---------------------------------------------------------------- against the stored answers
def ask_one(source, points, d=None, **more):
    return arrays(requests(source, [points], d, scalar_dataset=more.pop("scalar_dataset", None), **more)[0])
if single:
    some30, told30 = np.concatenate([P[:200], plane[::400]]), []
    for i, options in enumerate(([], ["--ps-vertex-mass"])):
        told30.append(as_stored("waves" + " vertex mass" * i, ask_one(snap, some30, tess, flat_mesh=True, options=options, scalar_dataset="Potential"),
                                lambda: ask_one(snap, some30, cache(f"theirs30{i}"), **THEIRS, options=options, scalar_dataset="Potential")))
    check("F30", all(ok for ok, _ in told30), "the stored answers, folded waves: " + "; --ps-vertex-mass: ".join(line for _, line in told30))
    told31 = []
    for name, points in (("elsewhere", np.concatenate([asked[0][:200], edge[::60], plane[::400]])), ("haloes", inner[:200])):
        def theirs31():
            return ask_one(halo, points, ref, **THEIRS)
        for d in (kept, None):
            told31.append(as_stored(name, ask_one(halo, points, d, **({"flat_mesh": True} if d else {})), theirs31))
        points.astype(np.float64).tofile(f"{work}/thin.bin")
        made = run_points(PLAIN + EXTRA, f"{work}/thin.bin", {}, 2)
        n31, files31 = len(points), {"density": ("den", "<f8"), "velocity": ("vel", "<f8"), "dispersion": ("velDisp", "<f8"), "streams": ("streams", "<i4"), "density_gradient": ("denGrad", "<f8")}
        whole31 = stored.whole(name) if not stored.missing(name) else {}
        told31.append(close({k: whole31[k] for k in files31 if k in whole31}, {k: np.frombuffer(made[".pts_" + s], kind).reshape(n31, 1, 1, -1) for k, (s, kind) in files31.items()}, limits))
    check("F31", all(ok for ok, _ in told31), "the stored answers, haloes and elsewhere, from a run's meshes, in memory, at a run's points: " + "; ".join([line for ok, line in told31 if not ok] or [told31[0][1]]))
    told32 = []
    for i, window in enumerate(((44, 56, 44, 56, 48, 52), (96, 104, 95, 105, 25, 35))):
        def cells(d, *more, options=ZOOM, only="", env=None):
            made, _ = zoom(f"zs{i}", halo, d, window, "--ps-vertex-mass", *more, options=options, env=env)
            n32 = len(made[".a_den"]) // 4
            return {s[1:]: np.frombuffer(b, "<f4").reshape(n32, -1) for s, b in made.items() if len(b) % (4 * n32) == 0 and not s.endswith(".json") and only in s}
        told32.append(as_stored(f"zoom {i}", cells(kept, "--face-gradient"), lambda: cells(ref, "--face-gradient"), zoomed))
        single32 = dict(options=[a for a in ZOOM if a != "gradient_a"], only="Disp")
        told32.append(as_stored(f"zoom {i} dispersion", cells(kept, **single32), lambda: cells(ref, **single32)))
        for left32 in ("gradient_a", ""):       # (without '--partition' the window goes in one sweep)
            told32.append(as_stored(f"zoom {i} dispersion", cells(None, options=[a for a in ZOOM[:-4] if a != left32], only="Disp", env={"LAMINA_SWEEP_ONLY": "1"}), lambda: cells(ref, **single32)))
    check("F32", all(ok for ok, _ in told32), "the stored grids of zooms: " + "; ".join(line for _, line in told32))
    def alone33():
        with setenv(LAMINA_FLAT_PARTITION="0"):
            return ask_one(large, P[:200], partition=side)
    ok, line = as_stored("split by itself", ask_one(large, P[:200], partition=None), alone33)
    check("F33", ok, "the stored answers of a box that a server splits by itself: " + line)
    left = stored.finish()
    check("F34", not left, left or "every stored answer was asked for")
# ---------------------------------------------------------------- '--tessellation-cache' alone
def swept(name, d, *fields, env=None):
    p = subprocess.run([psbin, halo, f"{work}/{name}", "--periodic", "--mpc-unit", "1", "--grid", "24", "--field", *fields, "--tessellation-cache", d],
                       capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="2", LAMINA_RAM_GB="64", LAMINA_FREE_GB="64", **(env or {})))
    return p.returncode == 0, " ".join((p.stdout + p.stderr).split()), bytes_of(f"{work}/{name}")
if single:
    strict, good35, told35 = {"LAMINA_SWEEP_ONLY": "1"}, [], []
    for i, fields in enumerate((["density_a"], ["density", "velocity"], ["density", "density_a", "gradient_a"])):
        d = cache(f"alone35_{i}")
        ok, said, _ = swept(f"run35_{i}", d, *fields, env=strict)
        n35, stamps = kinds(d), files(d)
        again = swept(f"run35_{i}", d, *fields, env=strict)[0]
        with Estimator(halo, tessellation_cache=d, **dict(kw, scalar_dataset=None)) as est:
            near35 = rounding(cgal[:1], [est(asked[0])])
            told35.append(f"{n35[0]} of {est.n_partitions}")
            good35.append(ok and again and n35 == (est.n_partitions, 0, 0) and files(d) == stamps and near35 < 1e-9)
    d = cache("alone35")
    with Estimator(halo, tessellation_cache=d, **dict(kw, scalar_dataset=None)) as est:
        near35 = rounding(cgal[:1], [est(asked[0])])
        good35.append(kinds(d) == (est.n_partitions, 0, 0) and est.n_partitions > 1 and near35 < 1e-9)
        told35.append(f"{kinds(d)[0]} of {est.n_partitions}")
    check("F35", all(good35), f"compact copies of a box of 32^3, from averages, centres, both, and a server: {', '.join(told35)}; a second run and a server add no file "
          f"{good35}")
    good36 = []
    for parts in (1, 2):
        d = cache(f"theirs36_{parts}")
        requests(halo, [asked[0][:5]], d, partition=parts, **THEIRS)
        stamps = files(d)
        ok, said, made = swept(f"run36_{parts}", d, "density_a", env=strict)
        with Estimator(halo, tessellation_cache=d, **dict(kw, scalar_dataset=None)) as est:
            mine = [est(p) for p in asked]
            good36.append(ok and "has the tessellation of this snapshot: this run keeps no other" in said and files(d) == stamps and kinds(d)[0] == 0 and est.n_partitions == parts ** 3
                          and (parts == 1 or all_same(cgal, mine)))
    check("F36", all(good36), f"a folder with CGAL's tessellation, whole and in 8 partitions: a run and a server write no file, and the server reads it {good36}")
print("-" * 60)
print("RESULT:", "FAIL " + " ".join(fails) if fails else "PASS  (flat meshes answer bit-identically to the cached tessellations)")
sys.exit(1 if fails else 0)
PY
echo "============================================================"
echo " flat-mesh check PASSED"
echo "============================================================"
