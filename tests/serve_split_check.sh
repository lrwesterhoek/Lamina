#!/usr/bin/env bash
# The partitions a server serves (auto_tune.h autoTuneServe) when no '--partition' is given.
#   A nothing cached: compact copies of a split of its own   B a complete split of this snapshot is read, no file added   C another snapshot's
#   split ignored   D a cached split too coarse for the memory is not reused   E a split cached under another partition padding is ignored
# Usage: tests/serve_split_check.sh [--no-build]
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
source "${SCRIPT_DIR}/precision.sh"
BIN="${PS_BIN}"
precision_require "${BIN}"
if [ "${1:-}" != "--no-build" ] && ! precision_double; then
    make PS-DTFE $(cat o_ps/.build_mode 2>/dev/null || true) >/dev/null
fi
TMP="${LAMINA_TEST_TMP}/serve_split"; rm -rf "$TMP"; mkdir -p "$TMP"
echo "============================================================"
echo " composite server split check"
echo "============================================================"
"$PY" tests/generate_ps_test_data.py --out "$TMP/a.hdf5" --n 40 --box 100 >/dev/null
"$PY" tests/generate_ps_test_data.py --out "$TMP/b.hdf5" --n 40 --box 100 --seed 7 >/dev/null
COMMON=( --periodic --mpc-unit 1 )
seed() {   # seed <cache> <snapshot> <n> [args]: a grid run with --partition n n n writes that split's partitions
    "$BIN" "$2" "$TMP/g" --grid 16 "${COMMON[@]}" --field density --partition "$3" "$3" "$3" \
        --tessellation-cache "$1" "${@:4}" > "$TMP/seed.log" 2>&1
}
serve() {  # serve <cache>: the auto split of a.hdf5's server; prints "<n>|<what it says of them>|<partitions built>|<compact copies in the folder>"
    LAMINA_MEM_BUDGET_GB=0.075 "$BIN" "$TMP/a.hdf5" "$TMP/srv" "${COMMON[@]}" --serve --tessellation-cache "$1" \
        < /dev/null > "$TMP/srv.log" 2>&1
    local line; line="$(grep -a -F 'AUTO-TUNE (serve)' "$TMP/srv.log")"
    local n; n="$(sed -nE 's/.*composite of ([0-9]+)(\^3| x ).*/\1/p' <<<"$line")"
    local why; why="$(sed -n -e 's/.*partitions (\([^;]*\);.*/\1/p' -e 's/.*partitions \(kept as [^,]*\),.*/\1/p' <<<"$line")"
    echo "$n|$why|$(grep -a -c 'built,' "$TMP/srv.log")|$(find "$1" -name '*.flat' | wc -l | tr -d ' ')"
}
fails=0
# check_yes <1 = pass> <text> (it counts a failure in fails): tests/lib.sh

own() {     # n, what it says, copies (the double-precision build holds CGAL's in memory instead and writes none before it is asked something)
    if precision_double; then [ "${1:-0}" -ge 3 ] && [[ "$2" == *about\ 8\ partitions\ held\ in\ memory* ]] && [ "$3" = 0 ] && echo 1
    else [ "${1:-0}" -ge 2 ] && [[ "$2" == kept\ as\ compact\ copies* ]] && [ "$3" = $(( $1 * $1 * $1 )) ] && echo 1; fi
}

mkdir -p "$TMP/c_empty"
IFS='|' read -r nA whyA builtA flatA <<<"$(serve "$TMP/c_empty")"
check_yes "$(own "$nA" "$whyA" "$flatA")" "A nothing cached: ${nA}^3 partitions ${whyA}, ${flatA} files"

mkdir -p "$TMP/c_same"; seed "$TMP/c_same" "$TMP/a.hdf5" 3
IFS='|' read -r nB whyB builtB flatB <<<"$(serve "$TMP/c_same")"
check_yes "$([ "$nB" = 3 ] && [ "$builtB" = 0 ] && [ "$flatB" = 0 ] && [[ "$whyB" == *fully\ in\ the\ tessellation\ cache* ]] && echo 1)" \
      "B this snapshot's 3^3 set cached: reused (${nB}^3, ${builtB} partitions built)"

mkdir -p "$TMP/c_other"; seed "$TMP/c_other" "$TMP/b.hdf5" 3
IFS='|' read -r nC whyC builtC flatC <<<"$(serve "$TMP/c_other")"
check_yes "$(own "$nC" "$whyC" "$flatC")" "C another snapshot's 3^3 set: ignored (${nC}^3 ${whyC})"

mkdir -p "$TMP/c_coarse"; seed "$TMP/c_coarse" "$TMP/a.hdf5" 2
IFS='|' read -r nD whyD builtD flatD <<<"$(serve "$TMP/c_coarse")"
check_yes "$(own "$nD" "$whyD" "$flatD")" "D this snapshot's 2^3 set, too coarse for the budget: not reused (${nD}^3 ${whyD})"

mkdir -p "$TMP/c_pad0"; seed "$TMP/c_pad0" "$TMP/a.hdf5" 3 --ps-lagrangian-padding 0
IFS='|' read -r nE whyE builtE flatE <<<"$(serve "$TMP/c_pad0")"
check_yes "$(own "$nE" "$whyE" "$flatE")" \
      "E this snapshot's 3^3 set under the Eulerian padding ('--ps-lagrangian-padding 0'): ignored (${nE}^3 ${whyE})"

echo "------------------------------------------------------------"
if [ "$fails" -gt 0 ]; then echo "RESULT: FAIL ($fails)"; exit 1; fi
echo "RESULT: PASS  (the server reads a cached split of the same snapshot that fits, else keeps compact copies of its own)"
