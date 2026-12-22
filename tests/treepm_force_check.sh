#!/usr/bin/env bash
# The tree solver's forces (src/analysis/treepm.cc, 'lamina zoom') against an exact Ewald sum over all particles and
# their periodic images, for clustered particles of three masses (tests/treepm_force_check.cpp).
# Usage: tests/treepm_force_check.sh [snapshot.hdf5 [options]]   (needs what 'make lamina' needs; builds its objects if missing)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
make -s -f Makefile -f tests/treepm_force_check.mk TREEPM_CHECK_BIN="${TMP}/treepm_force_check" "${TMP}/treepm_force_check" \
    ${ARCH_FLAGS+ARCH_FLAGS="$ARCH_FLAGS"} -j"${JOBS:-2}" || { echo "FAIL: treepm_force_check.cpp does not build"; exit 1; }
"${TMP}/treepm_force_check" "$@"
