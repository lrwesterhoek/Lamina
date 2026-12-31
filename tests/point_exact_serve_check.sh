#!/usr/bin/env bash
# Exact point location and the '--serve' / dtfelib.Estimator contract, both binaries.
# Single-tessellation runs pass --partition 1 1 1: the auto-tuner splits small sets, and a split's sums differ from one
# tessellation's at float rounding; serve == sample-points holds for the SAME partitioning.
#   X  EXACT, TIE-CONSISTENT STREAM COUNTING (PS-DTFE --sample-points)
#   D  THE GRID DEPOSIT uses the same exact test for its sub-samples
#   S  STANDARD DTFE --sample-points: coverage is exactly 1 at every cell centre AND
#   V  --serve through dtfelib.Estimator, both binaries (V6: a large image plane goes through the cell index)
#   C  COMPOSITE SERVER (C6: --ps-vertex-mass on partitions read back from the cache, in parallel or one at a time)
#   L  PER-STREAM LAGRANGIAN POSITIONS AND SCALARS
#   A  Estimator.from_arrays: numpy arrays in, bit-identical to the snapshot-file server
#   B  PECULIAR VELOCITIES: the same particles at a = 0.25 in Gadget HDF5, SWIFT and binary (formats 1 and 2, both byte orders)
#   T  the tessellation cache keys on --periodic
#   P  THE STANDARD SERVER'S PADDING: dtfelib.Estimator passes '--padding 15' to the standard binary
# Usage: tests/point_exact_serve_check.sh [--no-build]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair

N="${N:-32}"; GRID="${GRID:-64}"; BOX=100.0
TMP="${LAMINA_TEST_TMP}"
# tessellation caches must live on a LOCAL, non-synced volume (the binary refuses iCloud Drive)
TESS_BASE="$(mktemp -d "${TMPDIR:-/tmp}/dtfe-pxs-tess.XXXXXX")"
trap 'rm -rf "${TESS_BASE}"' EXIT
SNAP="${TMP}/pxs_input_crossed.hdf5"
CENTRES="${TMP}/pxs_input_centres.bin"
PARTS="${TMP}/pxs_input_particles.bin"
PLANE="${TMP}/pxs_input_plane.bin"

echo "============================================================"
echo " exact point location + --serve check   N=${N}^3  grid=${GRID}^3"
echo "============================================================"

if [ "${1:-}" != "--no-build" ] && ! precision_double; then
    echo ">> building DTFE + PS-DTFE ..."
    make DTFE    $(cat o/.build_mode 2>/dev/null || true) >/dev/null
    make PS-DTFE $(cat o_ps/.build_mode 2>/dev/null || true) >/dev/null
fi
precision_require "${DTFE_BIN}" "${PS_BIN}"
for b in "${DTFE_BIN}" "${PS_BIN}"; do [ -x "$b" ] || { echo "FAIL: $b not built"; exit 1; }; done

echo ">> generating crossed waves (streams 1/3/9/27) + cell-centre and particle point sets ..."
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 1.5 --crossed-waves >/dev/null
"${PY}" - "${SNAP}" "${CENTRES}" "${PARTS}" "${GRID}" "${BOX}" "${PLANE}" <<'PY'
import sys
import h5py
import numpy as np
snap, centres, parts, grid, box = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
c = (np.arange(grid) + 0.5) * box / grid
x, y, z = np.meshgrid(c, c, c, indexing="ij")
np.stack([x.ravel(), y.ravel(), z.ravel()], 1).astype(np.float64).tofile(centres)
# an image plane of 192^2 pixel centres at z = 0.37 box (V6): too many points for the cell index by count, thin by shape
u = (np.arange(192) + 0.5) * box / 192
U, V = np.meshgrid(u, u)
np.stack([U.ravel(), V.ravel(), np.full(U.size, 0.37 * box)], 1).astype(np.float64).tofile(sys.argv[6])
with h5py.File(snap, "r+") as f:    # the particles' own float32 positions, exactly
    np.asarray(f["PartType1/Coordinates"][:], dtype=np.float64).tofile(parts)
    q = f["PartType1/InitialCoordinates"][:].astype(np.float64)
    # a smooth PERIODIC per-particle scalar for --pts-scalar (L2)
    f["PartType1"].create_dataset("Potential", data=np.sin(2*np.pi*q[:, 0]/box) + 0.5*np.cos(2*np.pi*q[:, 1]/box))
PY

run() {  # $1 = binary, $2 = output root, rest = extra args
    local bin="$1" out="$2"; shift 2
    rm -f "${out}".*
    local log="${out}.log"
    set +e
    "${bin}" "${SNAP}" "${out}" --grid "${RUN_GRID:-16}" --periodic --field density --input-format 105 --mpc-unit 1 \
        --verbose 1 "$@" > "$log" 2>&1
    local rc=$?
    set -e
    die_on_failed_run "$rc" "$log" "${bin}"
}

echo ">> PS-DTFE runs: serial, --partition 2 2 2, 1 thread; standard DTFE runs"
run "${PS_BIN}" "${TMP}/pxs_ps_c"    --sample-points "${CENTRES}"
run "${PS_BIN}" "${TMP}/pxs_ps_p"    --sample-points "${PARTS}"
run "${PS_BIN}" "${TMP}/pxs_ps_c_P2" --sample-points "${CENTRES}" --partition 2 2 2
run "${PS_BIN}" "${TMP}/pxs_ps_p_P2" --sample-points "${PARTS}"   --partition 2 2 2
LAMINA_PTS_THREADS=1 run "${PS_BIN}" "${TMP}/pxs_ps_c_T1" --sample-points "${CENTRES}"
# (at the standard server's padding, dtfelib.estimator.STANDARD_PADDING: V5 compares them with it bit for bit)
run "${DTFE_BIN}"    "${TMP}/pxs_st_c"    --sample-points "${CENTRES}" --padding 15
run "${DTFE_BIN}"    "${TMP}/pxs_st_p"    --sample-points "${PARTS}"   --padding 15
# the grid deposit on the cell-centre grid itself (nSub=1: one sample per cell, at its centre)
RUN_GRID="${GRID}" run "${PS_BIN}" "${TMP}/pxs_dep"    --partition 1 1 1
RUN_GRID="${GRID}" run "${PS_BIN}" "${TMP}/pxs_dep_P2" --partition 2 2 2
# reference outputs for the --serve round trip: every optional point output switched on
run "${PS_BIN}" "${TMP}/pxs_ps_full" --sample-points "${PARTS}" --ps-per-stream --ps-per-stream-ids --partition 1 1 1 \
    --pts-den-grad --pts-vel-grad
# --ps-vertex-mass through the composite's cache (C6)
run "${PS_BIN}" "${TMP}/pxs_ps_vm_P2" --sample-points "${PARTS}" --partition 2 2 2 --ps-vertex-mass
# the image plane (V6): one tessellation, and the composite's split
run "${PS_BIN}" "${TMP}/pxs_ps_plane"    --sample-points "${PLANE}" --partition 1 1 1 --pts-vel-grad
run "${PS_BIN}" "${TMP}/pxs_ps_plane_P2" --sample-points "${PLANE}" --partition 2 2 2 --pts-vel-grad
# references for the composite server (C) and the per-stream Lagrangian/scalar outputs (L)
run "${PS_BIN}" "${TMP}/pxs_ps_comp_ref" --sample-points "${PARTS}" --ps-per-stream --ps-per-stream-ids \
    --ps-per-stream-lagrangian --pts-scalar --scalar-dataset Potential --partition 2 2 2
# (T) cache identity: a periodic run writes the cache, a non-periodic one must not load it
TESS_T="${TESS_BASE}/T"; mkdir -p "${TESS_T}"
run "${DTFE_BIN}" "${TMP}/pxs_T_per" --tessellation-cache "${TESS_T}"
set +e
"${DTFE_BIN}" "${SNAP}" "${TMP}/pxs_T_np" --grid 16 --field density --input-format 105 --mpc-unit 1 \
    --tessellation-cache "${TESS_T}" --verbose 1 > "${TMP}/pxs_T_np.log" 2>&1
set -e

echo ">> checks"
PYTHONPATH="${ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}" \
"${PY}" - "${TMP}" "${SNAP}" "${CENTRES}" "${PARTS}" "${BOX}" "${N}" "${TESS_BASE}" "${PLANE}" <<'PY'
import sys
import h5py
import numpy as np
import os as _os; REAL = np.dtype(_os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh

tmp, snap, centres, parts = sys.argv[1:5]
fails = []

def check(tag, ok, msg):
    print(f"   {'OK  ' if ok else 'FAIL'} {tag} {msg}")
    if not ok:
        fails.append(tag)

def pts(root, ext, dtype=np.float64):
    return np.fromfile(f"{tmp}/{root}.pts_{ext}", dtype=dtype)

s_c = pts("pxs_ps_c", "streams", np.int32)
s_p = pts("pxs_ps_p", "streams", np.int32)
check("X1", (s_c % 2 == 0).sum() == 0,
      f"cell centres: {(s_c % 2 == 0).sum()} even stream counts of {s_c.size} (must be 0); "
      f"counts {dict(zip(*[a.tolist() for a in np.unique(s_c, return_counts=True)]))}")
check("X2", (s_p % 2 == 0).sum() == 0 and s_p.mean() < 12.,
      f"particle positions: {(s_p % 2 == 0).sum()} even of {s_p.size}, mean streams "
      f"{s_p.mean():.2f} (must be 0 and < 12; the vertex star is ~25)")
same_c = np.array_equal(s_c, pts("pxs_ps_c_P2", "streams", np.int32))
same_p = np.array_equal(s_p, pts("pxs_ps_p_P2", "streams", np.int32))
check("X3", same_c and same_p, f"--partition 2 2 2 stream counts byte-identical: "
      f"centres {same_c}, particles {same_p}")
same_t = all(np.array_equal(pts("pxs_ps_c", e), pts("pxs_ps_c_T1", e))
             for e in ("den", "vel", "velDisp"))
check("X4", same_t, "1 thread vs the default pool: den/vel/velDisp byte-identical")

g1 = np.fromfile(f"{tmp}/pxs_dep.streams", dtype=REAL)
g2 = np.fromfile(f"{tmp}/pxs_dep_P2.streams", dtype=REAL)
nd = int((np.rint(g1).astype(np.int32) != s_c).sum())
check("D1", g1.size == s_c.size and nd == 0 and np.array_equal(g1, np.rint(g1)),
      f"grid deposit '.streams' (nSub=1) vs the exact counts at the cell centres: {nd} of "
      f"{g1.size} cells differ (must be 0)")
check("D2", np.array_equal(g1, g2), f"--partition 2 2 2 grid '.streams' byte-identical: "
      f"{int((g1 != g2).sum())} cells differ")

st_c = pts("pxs_st_c", "streams", np.int32)
st_p = pts("pxs_st_p", "streams", np.int32)
check("S1", st_c.min() == 1 and st_c.max() == 1,
      f"standard DTFE coverage at cell centres: min {st_c.min()} max {st_c.max()} (must be exactly 1)")
check("S2", st_p.min() == 1 and st_p.max() == 1,
      f"standard DTFE coverage at particle positions: min {st_p.min()} max {st_p.max()} (must be exactly 1)")

from dtfelib import Estimator as _Estimator
import os as _os2
PREC = _os2.environ.get("LAMINA_TEST_PRECISION", "single")      # tests/precision.sh
PSBIN = "./PS-DTFE-double" if PREC == "double" else "./PS-DTFE"
class Estimator(_Estimator):          # every server of this suite (from_arrays too) runs the precision under test
    def __init__(self, *a, **kw):
        kw.setdefault("precision", PREC)
        super().__init__(*a, **kw)

P = np.fromfile(parts).reshape(-1, 3)
C = np.fromfile(centres).reshape(-1, 3)
with Estimator(snap, mpc_unit=1, per_stream=True, per_stream_ids=True, density_gradient=True,
               velocity_gradient=True) as est:
    f = est(P)                                   # walks the whole tessellation
    ok = (np.array_equal(f.density, pts("pxs_ps_full", "den"))
          and np.array_equal(f.velocity.ravel(), pts("pxs_ps_full", "vel"))
          and np.array_equal(f.dispersion.ravel(), pts("pxs_ps_full", "velDisp"))
          and np.array_equal(f.streams, pts("pxs_ps_full", "streams", np.int32))
          and np.array_equal(f.density_gradient.ravel(), pts("pxs_ps_full", "denGrad"))
          and np.array_equal(f.velocity_gradient.ravel(), pts("pxs_ps_full", "velGrad"))
          and np.array_equal(f.offsets, pts("pxs_ps_full", "stream_offsets", np.uint64))
          and np.array_equal(np.column_stack([f.stream_density, f.stream_velocity]).ravel(),
                             pts("pxs_ps_full", "stream_records"))
          and np.array_equal(f.stream_ids.ravel(), pts("pxs_ps_full", "stream_ids", np.uint64))
          and np.array_equal(f.stream_density_gradient.ravel(), pts("pxs_ps_full", "stream_dengrad")))
    check("V1", ok, "PS --serve, all optional outputs: bit-identical to --sample-points")

    rng = np.random.default_rng(3)
    sel = rng.choice(len(P), 50, replace=False)  # few points -> the server's cell index
    g = est(P[sel])
    lo, hi = f.offsets[sel], f.offsets[sel + 1]
    ok = (np.array_equal(g.density, f.density[sel]) and np.array_equal(g.streams, f.streams[sel])
          and np.array_equal(g.velocity, f.velocity[sel])
          and all(np.array_equal(g.stream_ids[g.stream_slice(i)], f.stream_ids[lo[i]:hi[i]])
                  for i in range(len(sel))))
    check("V2", ok, "PS --serve, 50-point request (cell index) == the same points of a full walk")

    try:
        est([[np.nan, 1.0, 2.0]])
        rejected = False
    except ValueError:
        rejected = True
    alive = est(P[:3]).density
    check("V3", rejected and np.array_equal(alive, f.density[:3]),
          "a NaN request is rejected and the session keeps answering")

    xs = np.linspace(5., 95., 4)
    q = est.grid(xs, xs, [50.])
    check("V4", q.density.shape == (4, 4, 1) and q.velocity.shape == (4, 4, 1, 3)
          and q.streams.shape == (4, 4, 1), f"grid() shapes {q.density.shape} {q.velocity.shape}")

# V6: a request of image points is answered through the cell index whatever its size (ps_serve.cc requestShare: its points
# fill a thin layer of the box); the answers equal --sample-points on the same plane, with no partition given to rounding and the composite's
# split, whose partitions are flat meshes in memory (single precision), or with LAMINA_FLAT_PARTITION=0 CGAL's tessellations
# (they earn their index after 8 walks: the 9th and 10th requests go through it, the log says so)
PL = np.fromfile(sys.argv[8]).reshape(-1, 3)
def same_plane(f, root):
    return (np.array_equal(f.density, pts(root, "den")) and np.array_equal(f.streams, pts(root, "streams", np.int32))
            and np.array_equal(f.velocity.ravel(), pts(root, "vel"))
            and np.array_equal(f.dispersion.ravel(), pts(root, "velDisp"))
            and np.array_equal(f.velocity_gradient.ravel(), pts(root, "velGrad")))
with Estimator(snap, mpc_unit=1, velocity_gradient=True) as est:       # (another split than the run's: other last digits)
    g = est(PL)
    ok1 = np.array_equal(g.streams, pts("pxs_ps_plane", "streams", np.int32)) and all(
        np.abs(a.ravel() - b).max() < 1e-11 * np.sqrt((b * b).mean()) for a, b in ((g.density, pts("pxs_ps_plane", "den")), (g.velocity, pts("pxs_ps_plane", "vel")),
        (g.dispersion, pts("pxs_ps_plane", "velDisp")), (g.velocity_gradient, pts("pxs_ps_plane", "velGrad"))))
plane_log = f"{tmp}/pxs_plane_server.log"
def plane_session(flat):
    if not flat:
        _os.environ["LAMINA_FLAT_PARTITION"] = "0"
    try:
        with Estimator(snap, mpc_unit=1, velocity_gradient=True, partition=2, progress=True, log_path=plane_log) as est:
            answers = [est(PL) for _ in range(10)]
    finally:
        _os.environ.pop("LAMINA_FLAT_PARTITION", None)
    return all(same_plane(a, "pxs_ps_plane_P2") for a in answers), open(plane_log).read()
ok2, log2 = plane_session(False)
ok3, log3 = plane_session(True)
indexed = "building its cell index" in log2
meshes = log3.count("built as a flat mesh")
check("V6", ok1 and ok2 and indexed and ok3 and meshes == (0 if PREC == "double" else 8),
      f"PS --serve, a {len(PL)}-point image plane: == --sample-points, with no partition given to 1e-11 of the rms ({ok1}) and the composite 2x2x2 over 10 "
      f"requests, its partitions CGAL's ({ok2}), answering through their cell indices ({indexed}), and {meshes} flat meshes in memory ({ok3})")

# V7: with memory for the streams of a small part of the points only, a request is taken in parts (ps_serve.cc servePoints)
_os.environ["LAMINA_POINT_RECORDS_GB"] = "0.002"
try:
    with Estimator(snap, mpc_unit=1, per_stream=True, per_stream_ids=True, density_gradient=True, velocity_gradient=True) as est:
        g = est(P)
    ok1 = all(np.array_equal(getattr(g, k), getattr(f, k)) for k in ("density", "velocity", "dispersion", "streams", "density_gradient",
              "velocity_gradient", "offsets", "stream_density", "stream_velocity", "stream_ids", "stream_density_gradient"))
    ok2, log2 = plane_session(True)
    # (many streams first, then few: the parts grow while fewer points are left than would fit)
    deep, thin = int(np.argmax(f.streams)), np.flatnonzero(f.streams == 1)
    at = np.concatenate([np.full(66000 // int(f.streams[deep]), deep), np.resize(thin, 8000)])
    with Estimator(snap, mpc_unit=1) as est:
        g = [est(P[at]) for _ in range(2)]
    ok3 = all(np.array_equal(h.density, f.density[at]) and np.array_equal(h.streams, f.streams[at]) for h in g)
finally:
    del _os.environ["LAMINA_POINT_RECORDS_GB"]
parts_taken = log2.count("[request done]") / 10
check("V7", ok1 and ok2 and ok3 and (parts_taken > 3 or PREC == "double"),
      f"PS --serve, 2 MB for the streams: the same answers, every optional output ({ok1}) and the image plane in {parts_taken:g} parts ({ok2}), "
      f"a crowded place before an empty one ({ok3})")

with Estimator(snap, mpc_unit=1, phase_space=False) as est:
    a = est(C)
    b = est(C[::997])
    ok = (np.array_equal(a.density, pts("pxs_st_c", "den"))
          and np.array_equal(a.streams, st_c)
          and np.array_equal(b.density, a.density[::997]))
    check("V5", ok, "standard --serve: full walk and cell-index requests bit-identical to --sample-points")
    st_cmd = list(est.command)

# ---------------- P: the standard server's padding
from dtfelib.estimator import STANDARD_PADDING
def paddings(cmd):
    return [cmd[i + 1] for i, a in enumerate(cmd) if a in ("--padding", "--padding-mpc")]
with Estimator(snap, mpc_unit=1, phase_space=False, options=["--padding", "20"]) as est:
    own = paddings(est.command)
with Estimator(snap, mpc_unit=1) as est:
    ps_pad = paddings(est.command)
check("P1", paddings(st_cmd) == [f"{STANDARD_PADDING:g}"] and STANDARD_PADDING == 15.0 and own == ["20"]
      and ps_pad == [], f"Estimator --padding: standard default {paddings(st_cmd)}, a caller's own {own} (once), "
      f"PS-DTFE {ps_pad} (the binary's own)")
import subprocess
demo = _os.path.join(_os.getcwd(), "demo", "z0_64.gadget")
STBIN = "./DTFE-double" if PREC == "double" else "./DTFE"
if _os.path.isfile(demo):
    u = (np.arange(200) + 0.5) * 100.0 / 200
    Y, Z = np.meshgrid(u, u, indexing="ij")
    F = np.concatenate([np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], 1) for x in (0.05, 99.95)])
    F.tofile(f"{tmp}/pxs_faces.bin")
    ref, said = {}, {}
    import re as _re
    for pad in (None, 5, 15, 30):   # None: no '--padding', the binary's own default (P3)
        tag = "def" if pad is None else pad
        r = subprocess.run([STBIN, demo, f"{tmp}/pxs_face_p{tag}", "--grid", "8", "--periodic", "--field", "density",
                            "--input-format", "101", "--sample-points", f"{tmp}/pxs_faces.bin"]
                           + ([] if pad is None else ["--padding", str(pad)]), capture_output=True, text=True)
        ref[pad] = pts(f"pxs_face_p{tag}", "den") if r.returncode == 0 else None
        m = _re.search(r"number padding particles: *([0-9.]+)", r.stdout + r.stderr)
        said[pad] = m.group(1) if m else None   # the header's padding
    with Estimator(demo, phase_space=False, input_type=101) as est:
        got = est(F)
    if any(v is None for v in ref.values()):
        check("P2", False, "a --sample-points reference run on demo/z0_64 failed")
    else:
        rel = lambda a, b: np.abs(a - b) / np.abs(b)
        off5 = rel(ref[5], ref[30])
        ok = (np.array_equal(got.density, ref[15]) and float(rel(got.density, ref[30]).max()) < 1e-10
              and got.streams.min() == 1 and float(off5.max()) > 1e-3)
        check("P2", ok, f"demo/z0_64 face planes: the default server == --padding 15 bit for bit "
              f"({np.array_equal(got.density, ref[15])}), max rel {float(rel(got.density, ref[30]).max()):.1e} from "
              f"--padding 30; '--padding 5': {int((off5 > 1e-6).sum())} of {F.shape[0]} points off by up to "
              f"{100 * float(off5.max()):.1f}%, coverage still {got.streams.min()}..{got.streams.max()}")
        # P3: the standard binary's own padding is 15 (the server's): a run without '--padding' says so in its header
        # and answers the face points of '--padding 15' bit for bit, which '--padding 5' moves (P2's off5)
        ok = (said[None] == "15" and said[5] == "5" and np.array_equal(ref[None], ref[15])
              and not np.array_equal(ref[None], ref[5]) and float(off5.max()) > 1e-3)
        check("P3", ok, f"demo/z0_64 face planes, no '--padding': the header's 'number padding particles: "
              f"{said[None]}' (15; '--padding 5' says {said[5]}), the points of '--padding 15' bit for bit "
              f"({np.array_equal(ref[None], ref[15])}), not those of '--padding 5' (off by up to "
              f"{100 * float(off5.max()):.1f}%)")
else:
    print("   SKIP P2, P3 (demo/z0_64.gadget is not here)")

# ---------------- C: the composite server
kw = dict(mpc_unit=1, per_stream=True, per_stream_ids=True, lagrangian_positions=True,
          scalar_dataset="Potential")
def same_as_ref(f, root):
    return (np.array_equal(f.density, pts(root, "den")) and np.array_equal(f.streams, pts(root, "streams", np.int32))
            and np.array_equal(f.velocity.ravel(), pts(root, "vel"))
            and np.array_equal(f.offsets, pts(root, "stream_offsets", np.uint64))
            and np.array_equal(np.column_stack([f.stream_density, f.stream_velocity]).ravel(), pts(root, "stream_records"))
            and np.array_equal(f.stream_ids.ravel(), pts(root, "stream_ids", np.uint64))
            and np.array_equal(f.scalar, pts(root, "scalar")) and np.array_equal(f.stream_scalar, pts(root, "stream_scalar"))
            and np.array_equal(f.stream_lagrangian.ravel(), pts(root, "stream_lagpos")))
with Estimator(snap, partition=2, **kw) as est:
    comp = est(P)
    check("C1", est.n_partitions == 8 and same_as_ref(comp, "pxs_ps_comp_ref"),
          f"PS composite ({est.n_partitions} partitions in memory) == --sample-points --partition 2 2 2, every output")
import os, shutil, glob
# the partitions of a cached composite: compact copies, all mapped at once, or with LAMINA_FLAT_PARTITION=0 CGAL's
# tessellations (so in double precision), in memory by the budget and with an occupancy file each
CGAL = {"LAMINA_FLAT_PARTITION": "0"}
for tess, env, ends in ((f"{sys.argv[7]}/flat", {}, "tess" if PREC == "double" else "flat"), (f"{sys.argv[7]}/C", CGAL, "tess")):
    shutil.rmtree(tess, ignore_errors=True); os.makedirs(tess)
    with Estimator(snap, partition=2, tessellation_cache=tess, resident=1, env=env, **kw) as est:
        a = est(P); b = est(P[:40])
        ok1 = est.resident == (8 if ends == "flat" else 1) and same_as_ref(a, "pxs_ps_comp_ref") and np.array_equal(b.density, a.density[:40])
    kept, occ = glob.glob(f"{tess}/*.{ends}"), glob.glob(f"{tess}/*.occ")
    stamps = {f: os.stat(f).st_mtime_ns for f in glob.glob(f"{tess}/*")}
    with Estimator(snap, partition=2, tessellation_cache=tess, resident=1, env=env, **kw) as est:
        c = est(P)
    untouched = stamps == {f: os.stat(f).st_mtime_ns for f in glob.glob(f"{tess}/*")}
    check("C2", ok1 and same_as_ref(c, "pxs_ps_comp_ref") and len(kept) == 8 and len(occ) == (0 if ends == "flat" else 8) and untouched,
          f"out-of-core composite bit-identical; a second session starts from the {len(kept)} '.{ends}' and {len(occ)} occupancy files "
          f"without rewriting any ({untouched})")
with h5py.File(snap) as fh:
    Xp = fh["PartType1/Coordinates"][:].astype(np.float64)
Q = np.vstack([C[::7], Xp[::3]])
with Estimator(snap, mpc_unit=1, phase_space=False) as est:
    single = est(Q)
ok, msg = True, []
for part in (2, (3, 2, 1)):
    with Estimator(snap, mpc_unit=1, phase_space=False, partition=part) as est:
        f = est(Q)
    rel = float(np.max(np.abs(f.density - single.density) / single.density))
    ok &= bool(f.streams.min() == 1 and f.streams.max() == 1 and rel < 1e-5)
    msg.append(f"{part}: coverage {f.streams.min()}..{f.streams.max()}, max rel {rel:.1e}")
check("C3", ok, "standard composite, " + "; ".join(msg))
import subprocess
os.environ["LAMINA_MEM_BUDGET_GB"] = "0.02"
try:
    os.makedirs(f"{sys.argv[7]}/A")
    with Estimator(snap, mpc_unit=1, tessellation_cache=f"{sys.argv[7]}/A") as est:
        auto = est(P)
        nparts = est.n_partitions
finally:
    del os.environ["LAMINA_MEM_BUDGET_GB"]
side = round(nparts ** (1 / 3))
ref = subprocess.run([PSBIN, snap, f"{tmp}/pxs_auto_ref", "--grid", "16", "--periodic", "--field", "density",
                      "--input-format", "105", "--mpc-unit", "1", "--sample-points", parts, "--partition",
                      str(side), str(side), str(side)], capture_output=True, text=True)
same = ref.returncode == 0 and np.array_equal(auto.density, pts("pxs_auto_ref", "den")) \
    and np.array_equal(auto.streams, pts("pxs_auto_ref", "streams", np.int32))
check("C4", nparts > 1 and side ** 3 == nparts and same,
      f"a budget too small for one tessellation: the server chose {nparts} partitions by itself; answers "
      f"== --sample-points --partition {side} {side} {side}: {same}")

import re
def budget_session(budget_gb, requests, name):
    """a composite session from CGAL's tessellations of C2 under LAMINA_SERVE_BUDGET_GB; its answers, its reported
    resident count and its progress log"""
    log = f"{sys.argv[7]}/{name}.log"
    os.environ["LAMINA_SERVE_BUDGET_GB"] = repr(float(budget_gb))
    try:
        with Estimator(snap, partition=2, tessellation_cache=tess, progress=True, log_path=log, env=CGAL, **kw) as est:
            outs = [est(q) for q in requests]
            nres = est.resident
    finally:
        del os.environ["LAMINA_SERVE_BUDGET_GB"]
    return outs, nres, open(log, errors="replace").read()
def loaded_per_request(text):
    return [int(v) for v in re.findall(r"\[request done\] \d+ points, \d+ of \d+ partitions, (\d+) loaded", text)]
_, _, text = budget_session(1000., [P[:5]], "c5_probe")
nv = sorted(int(v) for v in re.findall(r"\[partitions \d+/\d+\] partition \d+: [^,]+, (\d+) vertices", text))
TB, IB = 666 / 2 ** 30, 192 / 2 ** 30         # GB per vertex: tessellation, index estimate (ps_point_eval.cc)
small = [P[i:i + 5] for i in range(0, 50, 5)]  # few points: the cell-index path once a partition earned it
ok5, msg5 = len(nv) == 8, [f"{len(nv)} partitions"]
if ok5:
    # (a) everything fits: nothing reloads, and the indexes get built once earned
    (ra, _, *_), nres_a, ta = budget_session(1000., [P, P] + small, "c5_all")
    la = loaded_per_request(ta)
    built_a = ta.count("building its cell index")
    # (b) the 8 tessellations fit but no index on top: all stay resident, every request walks
    gb_b = TB * sum(nv) + 0.5 * IB * nv[0]
    (rb, _, *_), nres_b, tb = budget_session(gb_b, [P, P] + small, "c5_noindex")
    lb = loaded_per_request(tb)
    # (c) room for the 3 largest only: requests needing all 8 evict and reload, answers unchanged
    gb_c = TB * sum(nv[-3:]) * 1.0001
    (rc, rc2), nres_c, tc = budget_session(gb_c, [P, P], "c5_three")
    # the handshake reports how many of the LARGEST partition fit
    fits = lambda gb: max(1, min(8, int(gb * 2 ** 30 // (666. * nv[-1]))))
    lc = loaded_per_request(tc)
    ok5 = (nres_a == 8 and la[1] == 0 and built_a >= 1
           and nres_b == fits(gb_b) and lb[1] == 0 and tb.count("building its cell index") == 0
           and tb.count("would not fit in memory, walking") >= 1
           and nres_c == fits(gb_c) and 1 <= lc[1] <= 5
           and same_as_ref(ra, "pxs_ps_comp_ref") and same_as_ref(rb, "pxs_ps_comp_ref")
           and same_as_ref(rc, "pxs_ps_comp_ref") and same_as_ref(rc2, "pxs_ps_comp_ref"))
    msg5 = [f"ample: {nres_a} resident, 2nd request loaded {la[1]}, {built_a} index(es) built",
            f"tessellations only: all stay ({nres_b} of the largest fit), 2nd loaded {lb[1]}, indexes skipped "
            f"{tb.count('would not fit in memory, walking')}x",
            f"3 largest: {nres_c} of the largest fit, 2nd loaded {lc[1]}", "answers bit-identical"]
check("C5", ok5, "automatic resident set by bytes: " + "; ".join(msg5))

# C6: --ps-vertex-mass on CGAL's partitions read back from the cache: the parallel loads (the automatic resident set: every needed
# partition fits) and the one-at-a-time loads (resident 1) run the vertex-mass pass as an in-memory partition does (a
# parallel load once skipped it: every point density read 0)
vm = {}
for label, extra in (("parallel", {}), ("one at a time", {"resident": 1})):
    tess6 = f"{sys.argv[7]}/C6_{len(vm)}"
    shutil.rmtree(tess6, ignore_errors=True); os.makedirs(tess6)
    with Estimator(snap, mpc_unit=1, partition=2, tessellation_cache=tess6, env=CGAL, options=["--ps-vertex-mass"], **extra) as est:
        vm[label] = est(P)
ok6 = all(np.array_equal(f.density, pts("pxs_ps_vm_P2", "den")) and np.array_equal(f.dispersion.ravel(), pts("pxs_ps_vm_P2", "velDisp"))
          for f in vm.values())
check("C6", ok6 and float(vm["parallel"].density.min()) > 0.0,
      "--ps-vertex-mass on cached partitions == --sample-points --partition 2 2 2 --ps-vertex-mass: "
      + ", ".join(f"{k} loads min density {float(f.density.min()):.3g}" for k, f in vm.items()))

# ---------------- L: per-stream Lagrangian positions and scalars
L = float(sys.argv[5])
counts = np.diff(comp.offsets.astype(np.int64))
X = np.repeat(P, counts, axis=0)
s = X - comp.stream_lagrangian
s -= L * np.round(s / L)
err = float(np.abs(s - comp.stream_velocity / 100.).max())
check("L1", err < 5e-5 and comp.stream_lagrangian.min() >= 0 and comp.stream_lagrangian.max() < L,
      f"x - q(x) = v/100 on every stream: max error {err:.1e} Mpc (float rounding); q inside the box")
qq = comp.stream_lagrangian
e2 = float(np.abs(comp.stream_scalar - (np.sin(2*np.pi*qq[:, 0]/L) + 0.5*np.cos(2*np.pi*qq[:, 1]/L))).max())
h = L / float(sys.argv[6])
bound = 1.5 * (h*np.sqrt(3))**2 / 8 * (2*np.pi/L)**2
seg = np.repeat(np.arange(len(P)), counts)
mean = np.bincount(seg, comp.stream_scalar, len(P)) / counts
w = comp.stream_density
wmean = np.bincount(seg, w*comp.stream_scalar, len(P)) / np.bincount(seg, w, len(P))
check("L2", e2 < bound and np.allclose(comp.scalar, mean, rtol=1e-12, atol=1e-12),
      f"per-stream scalar vs f(q): max error {e2:.2g} (linear-interpolation bound {bound:.2g}); point "
      f"value = the plain mean over the streams ({int((counts > 1).sum())} multi-stream points, where the "
      f"density-weighted mean is up to {float(np.abs(wmean - mean).max()):.2g} away)")

# ---------------- A: Estimator.from_arrays
with h5py.File(snap) as fh:
    g = fh["PartType1"]
    ax, av, aq, ai, apot = (g[k][:] for k in ("Coordinates", "Velocities", "InitialCoordinates", "ParticleIDs", "Potential"))
with Estimator(snap, mpc_unit=1, peculiar=False, per_stream=True, per_stream_ids=True,
               lagrangian_positions=True, scalar_dataset="Potential") as est:
    r1 = est(P[:500])
with Estimator.from_arrays(ax, velocities=av, lagrangian=aq, ids=ai, values=apot, box=L,
                           per_stream=True, per_stream_ids=True, lagrangian_positions=True) as est:
    r2 = est(P[:500])
    tmpdir = est._owned_dir
same = all(np.array_equal(getattr(r1, k), getattr(r2, k)) for k in
           ("density", "velocity", "streams", "scalar", "stream_scalar", "stream_lagrangian", "stream_ids", "offsets"))
rng = np.random.default_rng(5)
cloud = rng.uniform(-3, 7, (3000, 3))
with Estimator.from_arrays(cloud, masses=rng.uniform(0.5, 2, 3000), values=cloud[:, 0]) as est:
    lin = est(np.array([[2., 2., 2.], [0., 1., 5.]]))
check("A1", same and not tmpdir.exists() and lin.streams.min() == 1
      and float(np.abs(lin.scalar - [2., 0.]).max()) < 1e-5,
      "from_arrays: bit-identical to the snapshot server (PS); temp file removed; a negative-"
      "coordinate standard cloud reproduces a linear field")

# ---------------- B: the velocities of a snapshot at a = 0.25, whatever its format
sys.path.insert(0, "tests")
import _quijote_sim as Q
from pathlib import Path
a, boxb, nb = 0.25, 100.0, 16
qb = Q.lattice(nb, 2, boxb)
xb, vb = Q.particles(qb, boxb, a, 8.0, 0.3)      # crosses its shells: a dispersion too
idb = np.arange(1, nb ** 3 + 1, dtype="<u4")
head = Q.header(nb ** 3, nb ** 3, 1, boxb, a, 1.0, 0.3, 0.7)
ic = Path(tmp) / "pxs_b_ic.hdf5"
Q.write_hdf5(ic, head, qb.astype("<f4"), vb, idb, False)
files = {"HDF5": Path(tmp) / "pxs_b.hdf5", "SWIFT": Path(tmp) / "pxs_b_swift.hdf5"}
Q.write_hdf5(files["HDF5"], head, xb, vb, idb, False)
Q.write_hdf5(files["SWIFT"], {**head, "Code": np.bytes_("SWIFT"), "Time": 0.01, "Scale-factor": [a]}, xb,
             (vb * np.sqrt(a)).astype("<f4"), idb, False)
with h5py.File(files["SWIFT"], "r+") as fh:
    fh.create_group("Cosmology").attrs.update({"Omega_m": [0.3], "Omega_lambda": [0.7], "h": [0.7]})
for fmt in (1, 2):
    for order, name in (("<", "little"), (">", "big")):
        files[f"binary {fmt}, {name} endian"] = Path(tmp) / f"pxs_b_{fmt}_{name}"
        Q.write_binary(files[f"binary {fmt}, {name} endian"], head, xb, vb, idb, fmt, order)
at = np.random.default_rng(8).uniform(0, boxb, (300, 3))
VEL = {"velocity": 0.5, "stream_velocity": 0.5, "velocity_gradient": 0.5, "dispersion": 1.0}      # exponent of a
def ask(phase_space, path, **kw):
    if phase_space:
        kw.update(per_stream=True, lagrangian_input=ic)
    with Estimator(path, mpc_unit=1, phase_space=phase_space, velocity_gradient=True, partition=1, **kw) as est:
        return est(at)
for phase_space in (True, False):
    raw, said = ask(phase_space, files["HDF5"], peculiar=False), []
    names = [k for k in VEL if getattr(raw, k) is not None and np.any(getattr(raw, k))]
    for name, path in files.items():
        got = ask(phase_space, path)
        off = max(float(np.abs(getattr(got, k) / a ** VEL[k] - getattr(raw, k)).max() / np.abs(getattr(raw, k)).max()) for k in names)
        said += [] if off < (1e-5 if name == "SWIFT" else 1e-14) else [f"{name}: off by {off:.3g}"]
    check("B1" if phase_space else "B2", not said and len(names) == (4 if phase_space else 2),
          f"{'PS-DTFE' if phase_space else 'DTFE'}, {', '.join(names)} at a = {a}: peculiar in {', '.join(files)}"
          + (f" -- {'; '.join(said)}" if said else ""))
timeless = Path(tmp) / "pxs_b_timeless.hdf5"
Q.write_hdf5(timeless, {k: v for k, v in head.items() if k != "Time"}, xb, vb, idb, False)
zero = Path(tmp) / "pxs_b_zero"
Q.write_binary(zero, {**head, "Time": 0.0}, xb, vb, idb)
def refusal(path, **kw):
    try:
        ask(False, path, **kw)
    except ValueError as e:
        return str(e)
    return ""
given = ask(False, timeless, scale_factor=a).velocity
check("B3", "scale_factor" in refusal(timeless) and "scale_factor" in refusal(zero) and "scale_factor" in refusal(timeless, scale_factor=-1)
      and np.array_equal(given, ask(False, files["HDF5"]).velocity) and np.array_equal(ask(False, timeless, peculiar=False).velocity, raw.velocity),
      "a header without a (or with 0) is an error that names scale_factor; scale_factor=a and peculiar=False go without it")

# ---------------- T: the cache keys on --periodic
np_log = open(f"{tmp}/pxs_T_np.log").read()
d_per = np.fromfile(f"{tmp}/pxs_T_per.den", dtype=REAL)
d_np = np.fromfile(f"{tmp}/pxs_T_np.den", dtype=REAL)
check("T1", "cache hit" not in np_log and d_np.size == d_per.size and not np.array_equal(d_np, d_per),
      "a non-periodic run does not load the tessellation a periodic run cached (its densities "
      "differ, as they must; the old cache key had no 'periodic' and served the periodic ones)")

print("------------------------------------------------------------")
if fails:
    print(f"RESULT: FAIL ({', '.join(fails)})")
    sys.exit(1)
print("RESULT: PASS  (exact tie-consistent point location in both binaries; --serve answers "
      "bit-identical to --sample-points; composite servers, per-stream q(x)/scalars, from_arrays; "
      "the standard server's padding)")
PY

echo "============================================================"
echo " exact point location + --serve check PASSED"
echo "============================================================"
