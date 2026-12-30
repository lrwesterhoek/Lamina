#!/usr/bin/env bash
# PS-DTFE --ps-vertex-mass (vertex mass = sum of particleMass/degree over a tet's vertices; the production default).
# Checks mass conservation, degree-pass idempotency, the perturbed-IC bias and dropped tets; runs print their own labels.
# Usage: tests/ps_vertex_mass_check.sh [--no-build]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair

N="${N:-24}"; GRID="${GRID:-48}"; BOX="${BOX:-100.0}"; ALPHA="${ALPHA:-0.1645}"
BIN="${PS_BIN}"
precision_require "${BIN}"
TMP="${LAMINA_TEST_TMP}"
SNAP_UNI="${TMP}/pvm_input_uniform.hdf5"
SNAP_PAN="${TMP}/pvm_input_pancake.hdf5"
SNAP_LIN="${TMP}/pvm_input_linear.hdf5"       # single-stream pancake (true ICs)
SNAP_PIC="${TMP}/pvm_input_perturbed.hdf5"    # same, ICs displaced by alpha*(x-q)

echo "============================================================"
echo " PS-DTFE --ps-vertex-mass check   N=${N}^3  grid=${GRID}^3  alpha=${ALPHA}"
echo "============================================================"

build_target "${1:-}" PS-DTFE o_ps
[ -x "${BIN}" ] || { echo "FAIL: ${BIN} not built"; exit 1; }
# capture FIRST -- piping the binary straight into grep -q would SIGPIPE it under pipefail
# a help that fails is a broken binary, not a missing feature (skip_or_fail, tests/lib.sh)
FULL_HELP="$("${BIN}" --full-help 2>/dev/null)" || { echo "FAIL: ${BIN} --full-help exited non-zero"; exit 1; }
if ! grep -q -- '--ps-vertex-mass' <<<"${FULL_HELP}"; then
    skip_or_fail "this PS-DTFE has no --ps-vertex-mass support."
fi

echo ">> generating test snapshots ..."
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_UNI}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 0 --jitter-frac 0.3 >/dev/null
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_PAN}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 1.8 >/dev/null
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_LIN}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 0.8 >/dev/null
SNAP_CRW="${TMP}/pvm_input_crossed.hdf5"
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_CRW}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 1.8 --crossed-waves >/dev/null

echo ">> deriving the perturbed-IC snapshot (InitialCoordinates = q + alpha*(x-q)) ..."
"${PY}" - "${SNAP_LIN}" "${SNAP_PIC}" "${ALPHA}" "${BOX}" <<'PY'
import shutil
import sys

import h5py
import numpy as np

src, dst, alpha, box = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
shutil.copyfile(src, dst)
with h5py.File(dst, "r+") as f:
    q = f["PartType1/InitialCoordinates"][...].astype(np.float64)
    x = f["PartType1/Coordinates"][...].astype(np.float64)
    # min-image displacement: x-q wraps at the periodic faces
    d = x - q
    d -= box * np.round(d / box)
    f["PartType1/InitialCoordinates"][...] = ((q + alpha * d) % box).astype(np.float32)
print(f"   perturbed ICs written (max |alpha*d| = {np.abs(alpha*d).max():.3f} Mpc)")
PY

run() {  # $1 = output root, $2 = input snapshot, rest = extra flags
    local out="$1" snap="$2"; shift 2
    rm -f "${out}".*
    local log="${out}.log"
    set +e
    "${BIN}" "${snap}" "${out}" --grid "${GRID}" --field density velocity density_a \
        --input-format 105 --mpc-unit 1 --verbose 1 --exact --periodic "$@" > "$log" 2>&1
    local rc=$?
    set -e
    die_on_failed_run "$rc" "$log"
}

echo ">> run 1: uniform box, --ps-vertex-mass"
run "${TMP}/pvm_uni_vm" "${SNAP_UNI}" --ps-vertex-mass
echo ">> run 2: pancake, --ps-vertex-mass"
run "${TMP}/pvm_pan_vm" "${SNAP_PAN}" --ps-vertex-mass
echo ">> run 2, in partitions: the fields with and without '_a' from one tessellation"
run "${TMP}/pvm_pan_part" "${SNAP_PAN}" --ps-vertex-mass --partition 1 1 1
echo ">> run 3: single-stream pancake, true ICs, default masses"
run "${TMP}/pvm_lin_true" "${SNAP_LIN}"
echo ">> run 4: single-stream pancake, perturbed ICs, default masses (the bias)"
run "${TMP}/pvm_lin_pic" "${SNAP_PIC}"
echo ">> run 5: single-stream pancake, perturbed ICs, --ps-vertex-mass (the fix)"
run "${TMP}/pvm_lin_picvm" "${SNAP_PIC}" --ps-vertex-mass
echo ">> run 6: crossed waves (DROPS degenerate cells), --ps-vertex-mass"
run "${TMP}/pvm_crw_vm" "${SNAP_CRW}" --ps-vertex-mass

echo ">> checking the numbers ..."
"${PY}" - "${TMP}" "${GRID}" "${ALPHA}" <<'PY'
import sys

import numpy as np
import os as _os; REAL = np.dtype(_os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh

tmp, grid, alpha = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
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

# ---------- (A) mass conservation with the flag ----------
for root, tag in (("pvm_uni_vm", "uniform"), ("pvm_pan_vm", "pancake")):
    d = load(f"{tmp}/{root}", ".a_den")
    check(f"A mass conserved [{tag}]", abs(d.mean() - 1.0) < 1e-4,
          f"mean rho/rho_bar = {d.mean():.6f}")

# ---------- (B) degree-pass idempotency across the shared u/a triangulation ----------
du = load(f"{tmp}/pvm_pan_part", ".den")
da = load(f"{tmp}/pvm_pan_part", ".a_den")
check("B a-pass mass conserved too", abs(da.mean() - 1.0) < 1e-4,
      f"mean = {da.mean():.6f} (a non-reset degree pass would double every degree -> halve it)")
# (in an exact run in partitions '.den' is the same average)
check("B .den == .a_den", np.array_equal(du, da),
      "both passes recount degrees on the SHARED dt; any leak between them breaks this")

# ---------- (C) the IC-Lagrangian bias and its removal ----------
# transfer slope of the perturbed-IC contrast against the true-IC contrast, over covered cells
dt = load(f"{tmp}/pvm_lin_true", ".a_den") - 1.0
dp = load(f"{tmp}/pvm_lin_pic", ".a_den") - 1.0
dv = load(f"{tmp}/pvm_lin_picvm", ".a_den") - 1.0
m = np.abs(dt) > 0.02                      # regress where there is actual contrast
slope_bias = float(np.dot(dp[m], dt[m]) / np.dot(dt[m], dt[m]))
slope_fix  = float(np.dot(dv[m], dt[m]) / np.dot(dt[m], dt[m]))
check("C default masses show the 1-alpha suppression",
      abs(slope_bias - (1.0 - alpha)) < 0.05,
      f"transfer slope = {slope_bias:.4f} (expected ~{1.0-alpha:.4f}) over {int(m.sum())} cells")
check("C --ps-vertex-mass removes it",
      abs(slope_fix - 1.0) < 0.05,
      f"transfer slope = {slope_fix:.4f} (expected ~1)")
check("C the fix beats the bias", abs(slope_fix - 1.0) < abs(slope_bias - 1.0),
      f"|{slope_fix:.4f}-1| < |{slope_bias:.4f}-1|")
# and the perturbed-IC runs conserve mass either way (the bias reshapes contrast, not mass)
check("C perturbed-IC mass conserved (default)", abs((dp + 1).mean() - 1.0) < 1e-4,
      f"mean = {(dp+1).mean():.6f}")
check("C perturbed-IC mass conserved (vertex-mass)", abs((dv + 1).mean() - 1.0) < 1e-4,
      f"mean = {(dv+1).mean():.6f}")

# ---------- (E) mass survives dropped tets: deg(v) counts only DEPOSITING tets ----------
# Crossed waves drop a few degenerate cells; their vertex shares renormalize onto the kept tets (the total stays sum(m_v)).
dc = load(f"{tmp}/pvm_crw_vm", ".a_den")
check("E crossed-waves mass survives dropped tets", abs(dc.mean() - 1.0) < 5e-5,
      f"mean = {dc.mean():.8f} (counting every tet: ~0.99942)")

print("-" * 60)
if fails:
    print("RESULT: FAIL")
    for f in fails:
        print("  - " + f)
    sys.exit(1)
print("RESULT: PASS  (--ps-vertex-mass conserves mass, keeps the shared-triangulation degree"
      " pass idempotent, and removes the perturbed-IC contrast suppression)")
PY

echo "============================================================"
echo " vertex-mass check PASSED"
echo "============================================================"
