#!/usr/bin/env bash
# PS-DTFE build + run smoke test: generate a Zel'dovich pancake, run PS-DTFE, check the output is sane.
# Usage: tests/ps_smoke_test.sh [--no-build]   (N=48 GRID=96 BOX=100 override the size; needs numpy and h5py)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair

# Parameters (override via environment).
N="${N:-32}"                 # particles per side (total N^3)
GRID="${GRID:-64}"           # output grid per side (GRID^3)
BOX="${BOX:-100.0}"          # box size in Mpc
AMP="${AMP:-1.8}"            # Zel'dovich amplitude factor (>1 => shell crossing)
BIN="${BIN:-${PS_BIN}}"
TMP_DIR="${TMP_DIR:-${LAMINA_TEST_TMP}}"
INPUT_H5="${TMP_DIR}/ps_zeldovich.hdf5"
OUT_ROOT="${TMP_DIR}/ps_out"

DO_BUILD=1
[ "${1:-}" = "--no-build" ] && DO_BUILD=0
precision_double && DO_BUILD=0
precision_require "${BIN}"

echo "============================================================"
echo " PS-DTFE smoke test"
echo "   root      : ${ROOT_DIR}"
echo "   particles : ${N}^3   grid: ${GRID}^3   box: ${BOX} Mpc"
echo "============================================================"

if [ "${DO_BUILD}" -eq 1 ]; then
    echo ">> [1/4] Building PS-DTFE ..."
    # macOS SDK handling (MACOS_ISYSROOT) lives in the Makefile.
    BUILD_MODE="$(cat o_ps/.build_mode 2>/dev/null || true)"
    make PS-DTFE ${BUILD_MODE:+"$BUILD_MODE"}
else
    echo ">> [1/4] Skipping build (--no-build)"
fi
[ -x "${BIN}" ] || { echo "FAIL: '${BIN}' not found or not executable."; exit 1; }

echo ">> [2/4] Generating synthetic Zel'dovich pancake ..."
mkdir -p "${TMP_DIR}"
GEN_OUT="$("${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" \
    --out "${INPUT_H5}" --n "${N}" --box "${BOX}" --amplitude-factor "${AMP}")"
printf '%s\n' "${GEN_OUT}"
EXPECTED_MEAN="$(printf '%s\n' "${GEN_OUT}" | awk -F': ' '/expected mean density/ {print $2}' | awk '{print $1}')"

# Run PS-DTFE (the density averaged over the cells, and the stream count at their centres, which the double program takes from samples;
# coordinates already in Mpc).
echo ">> [3/4] Running PS-DTFE ..."
rm -f "${OUT_ROOT}.a_den" "${OUT_ROOT}.streams"
SAMPLES=(); precision_double && SAMPLES=(--sampled --subsamples 1)
"${BIN}" "${INPUT_H5}" "${OUT_ROOT}" \
    --grid "${GRID}" --periodic --field density_a density --input-format 105 --mpc-unit 1 --verbose 2 ${SAMPLES[@]+"${SAMPLES[@]}"}

echo ">> [4/4] Checking outputs ..."
"${PY}" - "${OUT_ROOT}.a_den" "${OUT_ROOT}.streams" "${GRID}" "${EXPECTED_MEAN}" <<'PY'
import sys
import numpy as np

den_file, streams_file, grid, expected_mean = sys.argv[1:5]
grid = int(grid)
expected_mean = float(expected_mean)
ncells = grid ** 3
failures = []


def load(path):
    """Load a raw DTFE binary field, inferring float32/float64 from file size."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size == ncells * 4:
        return raw.view(np.float32).astype(np.float64)
    if raw.size == ncells * 8:
        return raw.view(np.float64)
    sys.exit(f"FAIL: {path} has {raw.size} bytes, "
             f"expected {ncells*4} (f32) or {ncells*8} (f64) for {grid}^3.")


# Density: '.a_den' is mean-normalized (rho/rho_bar), so the mass-conserving deposit must give a grid mean of ~1
# whatever the input's physical units.
den = load(den_file)
n_finite = np.isfinite(den).sum()
mean = den.mean()
nonzero_frac = (den > 0).mean()

print(f"  density : cells={den.size}  finite={n_finite}/{den.size}")
print(f"            min={den.min():.4g}  max={den.max():.4g}  mean={mean:.4g}")
print(f"            non-zero cells={nonzero_frac*100:.1f}%  "
      f"(output is rho/rho_bar; physical rho_bar = {expected_mean:.6g})")

if n_finite != den.size:
    failures.append("density contains non-finite (NaN/Inf) values")
if den.min() < -1e-3 * max(abs(mean), 1e-30):
    failures.append(f"density has significantly negative values (min={den.min():.4g})")
if nonzero_frac < 0.10:
    failures.append(f"density field is mostly empty ({nonzero_frac*100:.1f}% non-zero)")
if not (0.95 <= mean <= 1.05):
    failures.append(f"normalized mean density is not ~1 -- the deposit lost/gained mass (mean={mean:.4g})")

# Stream count.
streams = load(streams_file)
max_streams = streams.max()
multi_frac = (streams > 1).mean()
near_int = np.allclose(streams, np.round(streams), atol=1e-4)

print(f"  streams : max={max_streams:.0f}  "
      f"multi-stream cells={multi_frac*100:.1f}%  integer-valued={near_int}")

if streams.min() < -1e-6:
    failures.append("stream count has negative values")
if not near_int:
    failures.append("stream count is not integer-valued")
if max_streams < 2:
    failures.append("no multi-stream regions detected (expected >=3 for a pancake)")

# Verdict.
print("------------------------------------------------------------")
if failures:
    print("RESULT: FAIL")
    for f in failures:
        print("  - " + f)
    sys.exit(1)
print("RESULT: PASS  (build runs; density and stream-count outputs are sane)")
PY

echo "============================================================"
echo " PS-DTFE smoke test PASSED"
echo "   outputs: ${OUT_ROOT}.a_den , ${OUT_ROOT}.streams"
echo "============================================================"
