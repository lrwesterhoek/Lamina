#!/usr/bin/env bash
# The tree solver's forces (src/analysis/sim/treepm.cc, 'lamina zoom') against an exact Ewald sum over all particles and
# their periodic images, for clustered particles of three masses (tests/treepm_force_check.cpp); its GPU's (Metal on
# Apple silicon) where there is one, and on Linux the GPU's kernels run on the CPU (tests/treepm_gpu_emulated.cc), also
# when that GPU gives up on the way and the CPU takes over.
# Usage: tests/treepm_force_check.sh [snapshot.hdf5 [options]]   (needs what 'make lamina' needs; builds its objects if missing)
# With a snapshot or options: that one check only.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
BIN="${TMP}/treepm_force_check"
MADE=()     # the flags of ./lamina's objects: with others make would compile all of them again
while IFS= read -r v; do MADE+=( "$v" ); done < <(cat o_lamina/.flags_* 2>/dev/null)
build() {
    make -s -f Makefile -f tests/treepm_force_check.mk TREEPM_CHECK_BIN="$BIN" "$1" \
        ${MADE[@]+"${MADE[@]}"} -j"${JOBS:-2}" || { echo "FAIL: $(basename "$1") does not build"; exit 1; }
}
build "$BIN"
if [ $# -gt 0 ]; then "$BIN" "$@"; exit; fi
FAIL=0
"$BIN" --gpu || { echo "FAIL: the forces"; FAIL=1; }
if [ "$(uname -s)" != Linux ]; then echo "SKIP: the GPU's kernels on the CPU (tests/metal_shim is for Linux)"; exit $FAIL; fi
build "${BIN}_emulated"
echo "the GPU's kernels on the CPU:"
"${BIN}_emulated" --gpu --size 0.3 --sample 200 || { echo "FAIL: the GPU's kernels"; FAIL=1; }
for N in 2 11 16; do   # the second wait; one in the middle of the base step; its last one, with the mesh force in between
    echo "... and when that GPU fails:"
    OUT="$(LAMINA_TEST_GPU_FAIL=$N "${BIN}_emulated" --gpu-only --size 0.1 --sample 100)" || { echo "FAIL: the forces after a GPU gave up"; FAIL=1; }
    echo "$OUT"
    grep -q "gave up: a failure made up" <<< "$OUT" || { echo "FAIL: the GPU that fails was not noticed"; FAIL=1; }
done
exit $FAIL
