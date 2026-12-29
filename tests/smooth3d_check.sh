#!/usr/bin/env bash
# The grid operations of the void and critical-point tools (src/analysis/{grids/smooth3d,grids/spectrum3d}.cc, grids/local_extrema.h) against
# the plain ways they stand for (tests/smooth3d_check.cpp): for this CPU as Lamina is built, and for a plain one (4 lines at a time).
# Usage: tests/smooth3d_check.sh [--no-build]   (the flag is accepted for the battery; this always compiles)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
FLAGS=( -std=c++20 -O3 -Wall -Wno-sign-compare -ffp-contract=off -D_USE_MATH_DEFINES ${EXTRA_FLAGS:-} )
native=-march=native
if [ "$(uname -s)" = Darwin ]; then   # the compiler and OpenMP of the Makefile: Homebrew's
    brew="$( [ -d /opt/homebrew ] && echo /opt/homebrew || echo /usr/local )"
    CXX="${CXX:-$( [ -x "$brew/opt/llvm/bin/clang++" ] && echo "$brew/opt/llvm/bin/clang++" || command -v clang++ )}"
    [ "$(uname -m)" = arm64 ] && native=-mcpu=native
    sdk="$(xcrun --show-sdk-path 2>/dev/null)"; [ -d "$sdk" ] && FLAGS+=( -isysroot "$sdk" )
    FLAGS+=( -fopenmp=libomp -I"$brew/opt/libomp/include" -I"$brew/opt/fftw/include" -L"$brew/opt/libomp/lib" -L"$brew/opt/fftw/lib" )
else
    CXX="${CXX:-$(command -v g++ || command -v clang++)}"
    FLAGS+=( -fopenmp )
    if [ -n "${EBROOTFFTW:-}" ]; then FLAGS+=( -I"$EBROOTFFTW/include" -L"$EBROOTFFTW/lib" ); fi
fi
fails=0
for arch in "$native" ""; do
    echo "== ${arch:-the plain instruction set}"
    if ! "$CXX" "${FLAGS[@]}" ${arch:+"$arch"} tests/smooth3d_check.cpp src/analysis/grids/smooth3d.cc src/analysis/grids/spectrum3d.cc src/analysis/grids/spectral.cc src/analysis/base/batch_fft.cc -lfftw3f_threads -lfftw3_threads -lfftw3f -lfftw3 -lm -o "$TMP/check"; then
        echo "   FAIL  does not compile"; fails=$((fails+1)); continue
    fi
    "$TMP/check" || fails=$((fails+1))
done
if [ "$fails" -gt 0 ]; then echo "RESULT: FAIL ($fails)"; exit 1; fi
echo "RESULT: PASS  (the smoothing has the bits of the direct sums; extrema, Hessians and potentials match the plain ways)"
