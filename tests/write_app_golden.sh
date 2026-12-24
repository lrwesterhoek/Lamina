#!/usr/bin/env bash
# Write the app's golden texts again, tests/golden/app/<suite>.json (tests/_app_golden.py), for all suites or those named:
#   tests/write_app_golden.sh [py_lamina_tabs_test ...]
# Then review 'git diff tests/golden/app': it is the list of what the owner sees changed.
set -u
cd "$(dirname "$0")/.." || exit 1
[ $# -gt 0 ] || set -- $(grep -l "= AppGolden(" tests/*_test.py)
failed=0
for s in "$@"; do
    s=$(basename "$s" .py)
    echo "== $s"
    LAMINA_TEST_REQUIRED=1 MPLBACKEND=Agg "${PYTHON:-python3}" "tests/$s.py" --write | grep -E "^ +(FAIL|SKIP|written:)" || failed=1
    [ "${PIPESTATUS[0]}" -eq 0 ] || failed=1
done
exit $failed
