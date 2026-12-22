#!/usr/bin/env bash
# PS-DTFE grid deposit: the exact conservative deposit ('--exact', r3d) against the sampled one ('--sampled'),
# on a multi-stream Zel'dovich pancake.
# Usage: tests/ps_deposit_check.sh [--no-build]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair

N="${N:-24}"; GRID="${GRID:-48}"; BOX="${BOX:-100.0}"
BIN="${PS_BIN}"
precision_require "${BIN}"
TMP="${LAMINA_TEST_TMP}"
SNAP_PAN="${TMP}/pdep_input_pancake.hdf5"

echo "============================================================"
echo " PS-DTFE deposit check   N=${N}^3  grid=${GRID}^3"
echo "============================================================"

build_target "${1:-}" PS-DTFE o_ps
[ -x "${BIN}" ] || { echo "FAIL: ${BIN} not built"; exit 1; }
GPU_BUILT=0
[ -f o_ps/.gpu_mode_off ] || GPU_BUILT=1
# capture FIRST -- piping the binary straight into grep -q would SIGPIPE it under pipefail
FULL_HELP="$("${BIN}" --full-help 2>/dev/null)" || { echo "FAIL: ${BIN} --full-help exited non-zero"; exit 1; }
# '--sampled' marks a binary with a flag for each deposit ('--exact', the default for an '_a' field, and '--sampled');
# an older one may lack the exact deposit, which every section here needs
grep -q -- '--sampled' <<<"${FULL_HELP}" || skip_or_fail "this PS-DTFE has no --exact / --sampled."
SAMPLED="--sampled --subsamples 3"      # the sampled deposit at nSub 3 (the binary's default count is 1)

echo ">> generating the test snapshot ..."
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_PAN}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 1.8 >/dev/null

run() {  # $1 = output root, $2 = input snapshot, rest = extra flags
    # out right after the input: multitoken options (--partition X Y Z) must not be able
    # to swallow the trailing positional
    local out="$1" snap="$2"; shift 2
    rm -f "${out}".*
    local log="${out}.log"
    set +e
    "${BIN}" "${snap}" "${out}" --grid "${GRID}" --field density velocity density_a \
        --input-format 105 --mpc-unit 1 --verbose 1 --ps-tet-touch "$@" > "$log" 2>&1   # ('.tetTouch' is opt-in)
    local rc=$?
    set -e
    die_on_failed_run "$rc" "$log"
}

# run 1: the sampled deposit at nSub 3 ('density_a' alone would select the exact one): the sampled mass floor of
# A and the nSub = 3 rung of its convergence ladder
echo ">> run 1: pancake, sampled deposit (nSub 3)"
run "${TMP}/pdep_pan_u" "${SNAP_PAN}" --periodic ${SAMPLED}
echo ">> run 2: pancake, --exact"
run "${TMP}/pdep_pan_ex" "${SNAP_PAN}" --periodic --exact
echo ">> run 3: pancake, --exact, --partition 2 2 2, 1 thread"
OMP_NUM_THREADS=1 run "${TMP}/pdep_pan_ex_p1" "${SNAP_PAN}" --periodic --exact --partition 2 2 2
echo ">> run 4: pancake, --exact, --partition 2 2 2, all threads"
run "${TMP}/pdep_pan_ex_pN" "${SNAP_PAN}" --periodic --exact --partition 2 2 2
echo ">> runs 5-6: pancake, sampled '.a_den' at nSub 1/5 (3 is run 1) for the convergence ladder"
run "${TMP}/pdep_pan_ns1" "${SNAP_PAN}" --periodic --subsamples 1
run "${TMP}/pdep_pan_ns5" "${SNAP_PAN}" --periodic --subsamples 5
if [ "${GPU_BUILT}" -eq 1 ]; then
    echo ">> runs 7-8: exact deposit + dispersion, CPU vs --gpu (float32 exact-clip parity)"
    # dedicated pair (with the dispersion field run() does not request): the GPU exact
    # deposit is a hand-written float32 z-sweep (not r3d), and this pair is its parity coverage in the suite
    for tag in exd exg; do
        GPUFLAG=""; [ "${tag}" = "exg" ] && GPUFLAG="--gpu"
        rm -f "${TMP}/pdep_pan_${tag}".*
        set +e
        "${BIN}" "${SNAP_PAN}" "${TMP}/pdep_pan_${tag}" --grid "${GRID}" \
            --field density velocity dispersion --input-format 105 --mpc-unit 1 --verbose 1 \
            --periodic --exact ${GPUFLAG} > "${TMP}/pdep_pan_${tag}.log" 2>&1
        rc=$?
        set -e
        if [ "${rc}" -ne 0 ]; then
            echo "   ERROR: PS-DTFE exited with code ${rc} -- last 25 lines:"
            tail -n 25 "${TMP}/pdep_pan_${tag}.log" | sed 's/^/      | /'
            exit 1
        fi
    done
    echo ">> run 9: exact deposit --gpu (its pipelines and the mass audit: B)"
    LAMINA_MASS_AUDIT=1 LAMINA_GPU_TIMING=1 run "${TMP}/pdep_pan_exug" "${SNAP_PAN}" --periodic --exact --gpu --partition 1 1 1
else
    echo ">> runs 7-9 skipped (CPU-only build: no exact-deposit GPU parity to check)"
fi

echo ">> C: a binary Gadget snapshot, named ('--input-format 101') and found, with '--ps-lagrangian-input': the HDF5 snapshot's own grid"
# the pancake as a binary snapshot (positions, velocities, IDs, one mass), which has no initial positions; those as
# snapshots of their own, HDF5 and binary (big-endian, format 2), matched by ID; and a text file, whose particles have no
# IDs: refused
"${PY}" - "${SNAP_PAN}" "${TMP}" <<'PY'
import struct, sys
import h5py, numpy as np
def binary(path, box, mass, blocks, order="<", names=False):
    n = len(blocks[0][1])
    head = struct.pack(order + "6i6d2d2i6i2i4d", 0, n, 0, 0, 0, 0, 0, mass, 0, 0, 0, 0, 1.0, 0.0, 0, 0,
                       0, n, 0, 0, 0, 0, 0, 1, box, 0.3, 0.7, 0.7).ljust(256, b"\0")
    with open(path, "wb") as o:
        for name, d in [(b"HEAD", head)] + [(k, v.astype(order + t).tobytes()) for k, v, t in blocks]:
            if names:
                o.write(struct.pack(order + "i4sii", 8, name, len(d) + 8, 8))
            o.write(struct.pack(order + "I", len(d)) + d + struct.pack(order + "I", len(d)))


tmp = sys.argv[2]
with h5py.File(sys.argv[1]) as f:
    g, box, mass = f["PartType1"], float(f["Header"].attrs["BoxSize"]), float(f["Header"].attrs["MassTable"][1])
    x, v, i, q = (g[k][:] for k in ("Coordinates", "Velocities", "ParticleIDs", "InitialCoordinates"))
    binary(tmp + "/pan.gadget", box, mass, [(b"POS ", x, "f4"), (b"VEL ", v, "f4"), (b"ID  ", i, "u4")])
    p = np.random.default_rng(3).permutation(len(i))
    binary(tmp + "/pan_ics.gadget", box, mass, [(b"POS ", q[p], "f4"), (b"VEL ", v[p], "f4"), (b"ID  ", i[p], "u4")], ">", True)
    with h5py.File(tmp + "/pan_ics.hdf5", "w") as o:
        f.copy("Header", o)
        o["PartType1/Coordinates"], o["PartType1/ParticleIDs"] = q[p], i[p]
with open(tmp + "/pan.txt", "w") as o:
    o.write(f"{len(x)}\n0 {box} 0 {box} 0 {box}\n")
    np.savetxt(o, x)
PY
run "${TMP}/pdep_lag0" "${SNAP_PAN}" --periodic --exact
run "${TMP}/pdep_lag1" "${TMP}/pan.gadget" --periodic --exact --input-format 101 --ps-lagrangian-input "${TMP}/pan_ics.hdf5"
run "${TMP}/pdep_lag2" "${TMP}/pan.gadget" --periodic --exact --ps-lagrangian-input "${TMP}/pan_ics.gadget"
LAG_SAME=1
for tag in pdep_lag1 pdep_lag2; do cmp -s "${TMP}/pdep_lag0.a_den" "${TMP}/${tag}.a_den" || LAG_SAME=0; done
LAG_REFUSED=0
LAG_RC=0
"${BIN}" "${TMP}/pan.txt" "${TMP}/pdep_lagt" --grid "${GRID}" --field density_a --input-format 112 \
    --ps-lagrangian-input "${SNAP_PAN}" --verbose 1 > "${TMP}/pdep_lagt.log" 2>&1 || LAG_RC=$?
[ "${LAG_RC}" -ne 0 ] && grep -qF -e "'--ps-lagrangian-input' needs a Gadget snapshot, HDF5 or binary" "${TMP}/pdep_lagt.log" \
    && [ ! -e "${TMP}/pdep_lagt.a_den" ] && LAG_REFUSED=1

echo ">> checking the numbers ..."
"${PY}" - "${TMP}" "${GRID}" "${GPU_BUILT}" "${LAG_REFUSED}" "${LAG_RC}" "${LAG_SAME}" <<'PY'
import sys
import numpy as np
import os as _os; REAL = np.dtype(_os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh

tmp, grid, gpu = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lag_refused, lag_rc, lag_same = int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
ncell = grid ** 3
fails = []

def check(name, ok, detail):
    print(f"   {'OK  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        fails.append(name)

def load(root, ext, ncomp=1):
    d = np.fromfile(root + ext, dtype=REAL).astype(np.float64)
    assert d.size == ncell * ncomp, (root + ext, d.size)
    return d

# ---------- (A) exact conservative deposit (--exact, r3d) ----------
du = load(f"{tmp}/pdep_pan_u", ".den")                 # the sampled deposit (run 1)
su = np.fromfile(f"{tmp}/pdep_pan_u.streams", dtype=REAL)
ex = load(f"{tmp}/pdep_pan_ex", ".den")
exa = load(f"{tmp}/pdep_pan_ex", ".a_den")
du_mean_err = abs(du.mean() - 1.0)                     # sampled-deposit floor (run 1)
check("A mass conserved (exact <= sampled floor)",
      abs(ex.mean() - 1.0) <= du_mean_err + 1e-7,
      f"|mean-1| = {abs(ex.mean()-1.0):.3e} (sampled: {du_mean_err:.3e})")
check("A .den == .a_den (nSub-independent)",
      np.array_equal(ex, exa), "the exact deposit is the nSub->infinity limit")
# '.tetTouch': the RAW INTEGER count of tetrahedra with a nonzero cell intersection.
# This is the field that carries the integer stream-count contract.
tx = np.fromfile(f"{tmp}/pdep_pan_ex.tetTouch", dtype=REAL).astype(np.float64)
# 'integer-valued' alone is vacuous -- any int < 2^24 casts exactly, so an all-zero or
# scrambled grid would pass it. Pin the count to >= 1 as well
check("A exact tetTouch integer-valued and >= 1",
      bool(np.allclose(tx, np.round(tx), atol=1e-6)) and tx.min() >= 1,
      f"max frac dev = {np.abs(tx - np.round(tx)).max():.2e}, "
      f"touch range = [{tx.min():.0f}, {tx.max():.0f}]")
t1 = np.fromfile(f"{tmp}/pdep_pan_ex_p1.tetTouch", dtype=REAL)
tN = np.fromfile(f"{tmp}/pdep_pan_ex_pN.tetTouch", dtype=REAL)
check("A partitioned tetTouch thread-invariant (bit-exact)", np.array_equal(t1, tN),
      "same split, 1 vs all threads (integer counts merge order-independently)")

# '.streams' is the VOLUME-WEIGHTED multiplicity (1/V_cell) sum V_int -- a float, so
# neither integer-valued nor bit-exact (float shares sum order-dependently).
sx = np.fromfile(f"{tmp}/pdep_pan_ex.streams", dtype=REAL).astype(np.float64)
# The pancake folds into exactly 3 streams behind the caustic.
check("A exact streams max == analytic 3", abs(sx.max() - 3.0) < 0.01,
      f"max = {sx.max():.6f} (analytic 3.00; the sampled deposit gives {su.max():.2f})")
# Outside the caustic the tessellation covers each cell exactly once, so those cells
# must read exactly 1.0 -- and every cell is covered at least once (space-filling).
near1 = np.abs(sx - 1.0) < 1e-3
check("A exact streams single-stream cells == 1.0",
      sx.min() > 1.0 - 1e-3 and near1.mean() > 0.5,
      f"min = {sx.min():.6f}, {near1.mean()*100:.2f}% of cells within 1e-3 of 1.0")
# ties the two fields together: each touching tet contributes exactly 1 to '.tetTouch' and
# its volume share V_int/V_cell <= 1 to '.streams', so streams <= tetTouch pointwise.
viol = int(np.sum(sx > tx + 1e-6))
check("A exact streams <= tetTouch (pointwise)", viol == 0,
      f"{viol} cells violate; min slack = {(tx - sx).min():.6f}")
# partition split: same tolerance form as the density check just below
s1 = np.fromfile(f"{tmp}/pdep_pan_ex_p1.streams", dtype=REAL)
sN = np.fromfile(f"{tmp}/pdep_pan_ex_pN.streams", dtype=REAL)
smax = np.abs(s1.astype(np.float64) - sN).max() / (np.abs(s1).max() + 1e-30)
check("A partitioned streams thread-invariant", smax < 1e-5, f"max rel = {smax:.3e}")
d1 = load(f"{tmp}/pdep_pan_ex_p1", ".den")
dN = load(f"{tmp}/pdep_pan_ex_pN", ".den")
dmax = np.abs(d1 - dN).max() / (np.abs(d1).max() + 1e-30)
check("A partitioned density thread-invariant", dmax < 1e-5, f"max rel = {dmax:.3e}")
# sampled '.a_den' must approach the exact grid MONOTONICALLY with nSub
l1 = {}   # nSub=3 is the count run 1 gives (pdep_pan_u)
for ns, root in ((1, "pdep_pan_ns1"), (3, "pdep_pan_u"), (5, "pdep_pan_ns5")):
    l1[ns] = np.abs(load(f"{tmp}/{root}", ".a_den") - exa).mean()
check("A sampled a_den converges to exact (L1, nSub 1>3>5)",
      l1[1] > l1[3] > l1[5],
      f"L1 = {l1[1]:.4e} (nSub=1) > {l1[3]:.4e} (nSub=3) > {l1[5]:.4e} (nSub=5)")
# float32 exact-clip parity: the GPU exact deposit (depositExactItems in metal/ps_deposit.metal, clipping
# with sweep_moments from metal/exact_clip.metal.inc) vs the CPU double r3d
if gpu:
    for ext, nc, tol in ((".den", 1, 1e-4), (".vel", 3, 1e-4), (".velDisp", 1, 1e-4)):
        c = load(f"{tmp}/pdep_pan_exd", ext, nc)
        g = load(f"{tmp}/pdep_pan_exg", ext, nc)
        mrel = np.abs(c - g).mean() / (np.abs(c).max() + 1e-30)
        check(f"A exact GPU{ext} matches CPU", mrel < tol, f"mean rel = {mrel:.3e}")
    sc = np.fromfile(f"{tmp}/pdep_pan_exd.streams", dtype=REAL).astype(np.float64)
    sg = np.fromfile(f"{tmp}/pdep_pan_exg.streams", dtype=REAL).astype(np.float64)
    srel = np.abs(sc - sg).max() / (np.abs(sc).max() + 1e-30)
    check("A exact GPU streams match CPU", srel < 1e-3,
          f"max rel = {srel:.3e} (float volume-weighted multiplicity)")

    # ---------- (B) run 9: which pipeline ran each item pass (LAMINA_GPU_TIMING), and the mass audit of every pass ----------
    import re
    num = r"([-+]?(?:nan|inf|[0-9.]+(?:[eE][-+]?[0-9]+)?))"
    with open(f"{tmp}/pdep_pan_exug.log") as fh:
        text = fh.read()
    # passes on the two-pipeline pair, and on the run-time-pass pipeline (which only the removed linear deposit used)
    nd = len(re.findall(r"PS-DTFE Metal: depositExactItems\s", text))
    nl = len(re.findall(r"PS-DTFE Metal: exactItems linear\s", text))
    check("B exact GPU: its item passes on the two pipelines", nd >= 2 and nl == 0,
          f"{nd} pass(es) on 'depositExactItems', {nl} on 'exactItems linear' (want none there)")
    rows = []                # [(handed, handed-deferred-fixed)] of every pass line with a GPU part
    for line in text.splitlines():
        if not line.startswith("PS mass audit: partition"):
            continue
        h, x = re.search(r"gpu handed " + num, line), re.search(r"handed-deferred-fixed " + num, line)
        if h and x:
            rows.append((float(h.group(1)), float(x.group(1))))
    worst = max((abs(x) / h if h > 0 else float("inf") for h, x in rows), default=float("inf"))
    check("B exact GPU: mass audit", len(rows) > 0 and worst <= 1e-7,
          f"|handed-deferred-fixed| / handed = {worst:.2e} over {len(rows)} pass(es) (<= 1e-7: the shares' rounding)")
else:
    print("   SKIP A exact GPU parity, B (CPU-only build)")

# ---------- (C) a Lagrangian input needs a reader that gives the IDs ----------
check("C a binary Gadget snapshot with '--ps-lagrangian-input' gives the HDF5 snapshot's density, bit for bit",
      lag_same == 1, f"the type named and found in the file (logs: {tmp}/pdep_lag1.log, pdep_lag2.log)")
check("C '--ps-lagrangian-input' on a text file stops the run with its message, no grid written",
      lag_refused == 1, f"exit {lag_rc} (log: {tmp}/pdep_lagt.log)")

print("-" * 60)
if fails:
    print("RESULT: FAIL")
    for f in fails:
        print("  - " + f)
    sys.exit(1)
print("RESULT: PASS  (the exact deposit conserves mass, is nSub-independent and the sampled deposit's limit)")
PY

echo "============================================================"
echo " deposit check PASSED"
echo "============================================================"
