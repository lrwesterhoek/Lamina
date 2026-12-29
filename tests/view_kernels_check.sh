#!/usr/bin/env bash
# What Explore's maps are computed with (src/analysis: base/line_filter.h, base/line_sums.cc, explore/derived_cube.cc) against the plain formulas
# in double precision (tests/view_kernels_check.cpp): for this CPU as Lamina is built, and for a plain one.
# Usage: tests/view_kernels_check.sh [--no-build]   (the flag is accepted for the battery; this always compiles)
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
    FLAGS+=( -fopenmp=libomp -isystem "$brew/opt/boost/include" -I"$brew/opt/libomp/include" -L"$brew/opt/libomp/lib" )     # (Boost: explore_data.h)
else
    CXX="${CXX:-$(command -v g++ || command -v clang++)}"
    FLAGS+=( -fopenmp )
fi
fails=0
for arch in "$native" ""; do
    echo "== ${arch:-the plain instruction set}"
    if ! "$CXX" "${FLAGS[@]}" ${arch:+"$arch"} tests/view_kernels_check.cpp src/analysis/{explore/derived_cube,base/line_sums,base/batch_fft}.cc -lm -o "$TMP/check"; then
        echo "   FAIL  does not compile"; fails=$((fails+1)); continue
    fi
    "$TMP/check" || fails=$((fails+1))
done
if [ "$fails" -gt 0 ]; then echo "RESULT: FAIL ($fails)"; exit 1; fi
echo "RESULT: PASS  (the line filters, line sums and derived fields of Explore's maps match the plain formulas)"
