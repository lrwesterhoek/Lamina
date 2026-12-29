#!/usr/bin/env bash
# Write the golden files again, for all suites or those named: the app's texts, tests/golden/app/<suite>.json (tests/_app_golden.py),
# and lamina's answers, tests/golden/answers/<suite>.json (tests/_answers.py):
#   tests/write_app_golden.sh [py_lamina_tabs_test ...]
# Then review 'git diff tests/golden': it is the list of what the owner sees changed, and of the commands and numbers that are others.
set -u
cd "$(dirname "$0")/.." || exit 1
[ $# -gt 0 ] || set -- $(grep -lE "= (AppGolden|Answers)\(" tests/*_test.py)
failed=0
for s in "$@"; do
    s=$(basename "$s" .py)
    echo "== $s"
    LAMINA_TEST_REQUIRED=1 MPLBACKEND=Agg "${PYTHON:-python3}" "tests/$s.py" --write | grep -E "^ +(FAIL|SKIP|written:|[^ ].* -> |[0-9]+ answers)" || failed=1
    [ "${PIPESTATUS[0]}" -eq 0 ] || failed=1
done
exit $failed
