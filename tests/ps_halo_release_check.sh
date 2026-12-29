#!/usr/bin/env bash
# PS-DTFE --ps-halo-release correctness on the Zel'dovich pancake and a --crossed-waves snapshot.
#   A releases tetrahedra, mean density kept   B single-stream cells bit-identical   C partition/thread invariance
# Usage: tests/ps_halo_release_check.sh [--no-build]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair

N="${N:-32}"; GRID="${GRID:-64}"; BOX="${BOX:-100.0}"; D="${D:-2}"
BIN="${PS_BIN}"
precision_require "${BIN}"
TMP="${LAMINA_TEST_TMP}"
SNAP_PAN="${TMP}/phr_input_pancake.hdf5"
SNAP_CRW="${TMP}/phr_input_crossed.hdf5"
NPROC="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"

echo "============================================================"
echo " PS-DTFE --ps-halo-release check   N=${N}^3  grid=${GRID}^3  D=${D}"
echo "============================================================"

build_target "${1:-}" PS-DTFE o_ps
[ -x "${BIN}" ] || { echo "FAIL: ${BIN} not built"; exit 1; }

# capture FIRST -- piping the binary straight into grep -q would SIGPIPE it under pipefail
# a help that fails is a broken binary, not a missing feature (skip_or_fail, tests/lib.sh)
FULL_HELP="$("${BIN}" --full-help 2>/dev/null)" || { echo "FAIL: ${BIN} --full-help exited non-zero"; exit 1; }
if ! grep -q -- '--ps-halo-release' <<<"${FULL_HELP}"; then
    skip_or_fail "this PS-DTFE has no --ps-halo-release support."
fi

echo ">> generating test snapshots ..."
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_PAN}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 1.8 >/dev/null
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_CRW}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 1.8 --crossed-waves >/dev/null

run() {  # $1 = threads, $2 = output root, $3 = input snapshot, rest = extra flags
    # out comes right after the input: multitoken options (--partition X Y Z) must not swallow the trailing positional.
    # The sampled deposit at nSub 3 ('density_a' would select the exact one)
    local threads="$1" out="$2" snap="$3"; shift 3
    rm -f "${out}".*
    local log="${out}.log"
    set +e
    OMP_NUM_THREADS="${threads}" "${BIN}" "${snap}" "${out}" --grid "${GRID}" \
        --field density velocity density_a --sampled --subsamples 3 --input-format 105 --mpc-unit 1 --verbose 2 "$@" \
        > "$log" 2>&1
    local rc=$?
    set -e
    die_on_failed_run "$rc" "$log"
}

echo ">> run 1: pancake, base deposit"
run 1 "${TMP}/phr_pan_base" "${SNAP_PAN}" --periodic
echo ">> run 2: pancake, --ps-halo-release ${D}"
run 1 "${TMP}/phr_pan_rel" "${SNAP_PAN}" --periodic --ps-halo-release "${D}"
echo ">> run 3: crossed-waves, base deposit"
run 1 "${TMP}/phr_crw_base" "${SNAP_CRW}" --periodic
echo ">> run 4: crossed-waves, --ps-halo-release ${D}"
run 1 "${TMP}/phr_crw_rel" "${SNAP_CRW}" --periodic --ps-halo-release "${D}"
echo ">> run 5: pancake, released, --partition 2 2 2, 1 thread"
run 1 "${TMP}/phr_pan_p1" "${SNAP_PAN}" --periodic --ps-halo-release "${D}" --partition 2 2 2
echo ">> run 6: pancake, released, --partition 2 2 2, ${NPROC} threads"
run "${NPROC}" "${TMP}/phr_pan_pN" "${SNAP_PAN}" --periodic --ps-halo-release "${D}" --partition 2 2 2

released_count() {  # sum of the per-pass 'released N halo-interior' lines in a log
    grep -o 'released [0-9]* halo-interior' "$1" 2>/dev/null | awk '{s+=$2} END {print s+0}'
}
REL_PAN="$(released_count "${TMP}/phr_pan_rel.log")"
REL_CRW="$(released_count "${TMP}/phr_crw_rel.log")"

echo ">> checking the numbers ..."
"${PY}" - "${TMP}" "${GRID}" "${REL_PAN}" "${REL_CRW}" <<'PY'
import sys
import numpy as np
import os as _os; REAL = np.dtype(_os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh

tmp, grid, rel_pan, rel_crw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ncell = grid ** 3
fails = []

def check(name, ok, detail):
    print(f"   {'OK  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        fails.append(name)

def load(root, ext, ncomp=1):
    d = np.fromfile(root + ext, dtype=REAL)
    assert d.size == ncell * ncomp, (root + ext, d.size)
    return d.reshape((grid, grid, grid) if ncomp == 1 else (grid, grid, grid, ncomp))

for tag, rel in (("pan", rel_pan), ("crw", rel_crw)):
    base, flag = f"{tmp}/phr_{tag}_base", f"{tmp}/phr_{tag}_rel"
    # ---------- (A) releases happen; mass conservation exact ----------
    check(f"A [{tag}] tetrahedra released", rel > 0, f"{rel} released (both passes)")
    db, df = load(base, ".den"), load(flag, ".den")
    ab, af = load(base, ".a_den"), load(flag, ".a_den")
    check(f"A [{tag}] .den mean unchanged", abs(float(df.mean()) - float(db.mean())) < 1e-6,
          f"base {db.mean():.8f} vs released {df.mean():.8f}")
    check(f"A [{tag}] .a_den mean unchanged", abs(float(af.mean()) - float(ab.mean())) < 1e-6,
          f"base {ab.mean():.8f} vs released {af.mean():.8f}")
    # 1e-3 absolute: the crossed-waves base deposit already sits ~5e-4 below 1 (dropped degenerate cells).
    # Exact conservation of the release is the mean-unchanged check above.
    check(f"A [{tag}] mass conserved", abs(float(df.mean()) - 1.0) < 1e-3,
          f"mean rho/rho_bar = {df.mean():.6f}")
    changed = int((af != ab).sum())
    check(f"A [{tag}] deposit actually changed", changed > 0,
          f"{changed} .a_den cells differ (release must not be a no-op at D used here)")
    # ---------- (B) single-stream cells are bit-identical ----------
    sb, sf = load(base, ".streams"), load(flag, ".streams")
    vb, vf = load(base, ".vel", 3), load(flag, ".vel", 3)
    ub = load(base, ".hidden_streams")
    m = (sb == 1) & (ub == 0)
    check(f"B [{tag}] single-stream .den identical", np.array_equal(db[m], df[m]),
          f"{int(m.sum())} cells with streams==1 and resolved "
          f"({int(((sb == 1) & (ub != 0)).sum())} more hold sub-sample mass or hidden streams)")
    check(f"B [{tag}] single-stream .vel identical", np.array_equal(vb[m], vf[m]),
          "released tets must live elsewhere")
    check(f"B [{tag}] single-stream .streams identical", np.array_equal(sb[m], sf[m]),
          "no released centroid may land in a single-stream cell")

# ---------- (C) partition/thread invariance with the flag ----------
s1, sN = load(f"{tmp}/phr_pan_p1", ".streams"), load(f"{tmp}/phr_pan_pN", ".streams")
# integer-valued cells hold sample counts only: bit-exact; a released fraction is a float32 sum
released = (np.abs(s1 - np.round(s1)) > 0) | (np.abs(sN - np.round(sN)) > 0)
check("C partitioned streams thread-invariant (sample counts)", np.array_equal(s1[~released], sN[~released]),
      f"{int((s1[~released] != sN[~released]).sum())} integer cells differ: possible race in the deposit path")
dr = float(np.abs(s1[released] - sN[released]).max()) if released.any() else 0.0
check("C partitioned streams thread-invariant (released fractions, float sums)", dr < 1e-5,
      f"{int(released.sum())} released cells, max |diff| = {dr:.2e} (summation order only)")
for ext, nc in ((".den", 1), (".a_den", 1), (".vel", 3)):
    f1, fN = load(f"{tmp}/phr_pan_p1", ext, nc), load(f"{tmp}/phr_pan_pN", ext, nc)
    scale = float(np.abs(f1).max()) + 1e-30
    dmax = float(np.abs(f1 - fN).max()) / scale
    check(f"C partitioned{ext} thread-invariant", dmax < 1e-3, f"max rel = {dmax:.3e}")

print("-" * 60)
if fails:
    print("RESULT: FAIL")
    for f in fails:
        print("  - " + f)
    sys.exit(1)
print("RESULT: PASS  (--ps-halo-release conserves mass exactly, leaves single-stream cells"
      " bit-identical, and stays partition/thread invariant)")
PY

echo "============================================================"
echo " halo-release check PASSED"
echo "============================================================"
