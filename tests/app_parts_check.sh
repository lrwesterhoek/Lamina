#!/usr/bin/env bash
# The parts several of the app's panels share (tests/app_parts_check.cpp): the thread that makes the newest job, and the finds
# of an overlay's searches. Needs a C++ compiler, no Qt.
# Usage: tests/app_parts_check.sh [--no-build]   (the flag is accepted for the battery; this always compiles)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
CXX="${CXX:-$(command -v g++ || command -v clang++)}"
fails=0
"$CXX" -std=c++20 -O1 -g -Wall -Wno-sign-compare -pthread -Isrc/app tests/app_parts_check.cpp -o "$TMP/check" && "$TMP/check" || fails=1
if [ "$fails" -gt 0 ]; then echo "RESULT: FAIL"; exit 1; fi
echo "RESULT: PASS  (the app's worker thread and an overlay's finds)"
