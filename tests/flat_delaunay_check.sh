#!/usr/bin/env bash
# The flat tessellation (src/CGAL_triangulation/flat_delaunay.h) against CGAL's, tetrahedron by tetrahedron, and the tetrahedra of
# the sweep over a periodic box (std_sweep.h), whose faces have to close up (tests/flat_delaunay_check.cpp says what is checked).
# Compiled here with the Makefile's compiler and folders; no program or data needed.
# Usage: tests/flat_delaunay_check.sh [--no-build]   (the flag is accepted for the battery; this always compiles)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
make -s test-platform > "$TMP/info" 2>/dev/null
of() { sed -n "s/^$1: //p" "$TMP/info"; }
CXX="${CXX:-$(of Compiler)}"
read -r -a FOLDERS <<< "$(of 'Include flags') $(of 'Compile flags' | tr ' ' '\n' | grep -A1 '^-isysroot' | tr '\n' ' ')"
read -r -a LIBS <<< "$(of Libraries | tr ' ' '\n' | grep '^-L' | tr '\n' ' ') -lgmp -lmpfr"
FLAGS=( -std=c++17 -O3 -Wall -Wextra -Wno-psabi -pthread -frounding-math "${FOLDERS[@]}" -Isrc/CGAL_triangulation ${EXTRA_FLAGS:-} )
FAST=( -ffp-contract=fast -fno-rounding-math -fno-math-errno )      # (the Makefile's FAST_FLOAT)
compile() { "$CXX" "${FLAGS[@]}" "$@" || { echo "FAIL: does not compile: $*"; exit 1; }; }
compile "${FAST[@]}" -c src/CGAL_triangulation/flat_delaunay.cc -o "$TMP/flat_delaunay.o"
compile "${FAST[@]}" -c src/CGAL_triangulation/std_sweep.cc -o "$TMP/std_sweep.o"
compile "${FAST[@]}" -c src/CGAL_triangulation/point_raster.cc -o "$TMP/point_raster.o"
compile -c src/CGAL_triangulation/flat_predicates.cc -o "$TMP/flat_predicates.o"
compile tests/flat_delaunay_check.cpp "$TMP/flat_delaunay.o" "$TMP/std_sweep.o" "$TMP/point_raster.o" "$TMP/flat_predicates.o" "${LIBS[@]}" -o "$TMP/check"
"$TMP/check"
