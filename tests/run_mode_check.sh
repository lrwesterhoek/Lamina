#!/usr/bin/env bash
# The run modes: '--run-mode gentle|balanced|performance' (or LAMINA_RUN_MODE), and the run log's line that says what was set.
# Thread budgets are src/run_mode.h runModeCoreBudget recomputed from this machine; runs on a synthetic 16^3 crossed-waves snapshot, grid 16.
# Usage: tests/run_mode_check.sh [--no-build]   (--no-build is accepted and ignored: the binaries are used as built)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
precision_require "${PS_BIN}" "${DTFE_BIN}"
for b in "${PS_BIN}" "${DTFE_BIN}"; do [ -x "$b" ] || { echo "FAIL: $b is not built"; exit 1; }; done
PS="$(cd "$(dirname "${PS_BIN}")" && pwd)/$(basename "${PS_BIN}")"
STD="$(cd "$(dirname "${DTFE_BIN}")" && pwd)/$(basename "${DTFE_BIN}")"
TMP="${LAMINA_TEST_TMP}/run_mode_check"
rm -rf "$TMP"; mkdir -p "$TMP"
TMP="$(cd "$TMP" && pwd -P)"
# what the cases set themselves: the thread count, a batch job's names and what steers the plan. The mode stays
# tests/lib.sh's pin, performance (UNPIN unsets it).
unset OMP_NUM_THREADS OMP_THREAD_LIMIT SLURM_JOB_ID PBS_JOBID LAMINA_MASS_AUDIT \
      LAMINA_MEM_BUDGET_GB LAMINA_MEM_FRACTION LAMINA_TEST_PLAN_MC LAMINA_AUTO_TUNE_DEBUG
UNPIN=(-u LAMINA_RUN_MODE)
SNAP="$TMP/waves.hdf5"
"$PY" tests/generate_ps_test_data.py --out "$SNAP" --n 16 --box 100 --crossed-waves --seed 7 >/dev/null \
    || { echo "FAIL data gen"; exit 1; }
# check / check_result, has, mode_of, key_of: tests/lib.sh

# ---- the machine, and the budgets the formula gives it
case "$(uname -s)" in
    Darwin) N0="$(sysctl -n hw.logicalcpu 2>/dev/null)"; PERF="$(sysctl -n hw.perflevel0.logicalcpu 2>/dev/null)" ;;
    *)      N0="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null)"; PERF=0 ;;
esac
[ "${N0:-0}" -ge 1 ] 2>/dev/null || N0=1
[ "${PERF:-0}" -ge 0 ] 2>/dev/null || PERF=0
PERF="${PERF:-0}"
# budget <mode>: src/run_mode.h runModeCoreBudget for N0 and PERF (lround(base/4) of a base >= 0 is (base+2)/4)
budget() {
    local base="$N0" r
    [ "$PERF" -gt 0 ] && [ "$PERF" -lt "$N0" ] && base="$PERF"
    case "$1" in
        gentle)   r=$((base / 2)); [ "$r" -ge 1 ] || r=1 ;;
        balanced) r=$(((base + 2) / 4)); [ "$r" -ge 1 ] || r=1; [ "$r" -le 4 ] || r=4
                  r=$((base - r)); [ "$r" -ge 1 ] || r=1 ;;
        *)        r="$N0" ;;
    esac
    echo "$r"
}
G="$(budget gentle)"; B="$(budget balanced)"
LINUX=0; [ "$(uname -s)" = Linux ] && LINUX=1
# gentle's priority note on Linux (src/user_options.cc applyRunMode: nice 10, never lowered); none on macOS
CUR_NICE=0; NICE_NOTE=""
if [ "$LINUX" = 1 ]; then
    CUR_NICE="$(nice 2>/dev/null)"; [ "${CUR_NICE:-x}" -eq "${CUR_NICE:-x}" ] 2>/dev/null || CUR_NICE=0
    if [ "$CUR_NICE" -lt 10 ]; then NICE_NOTE="nice 10"; else NICE_NOTE="nice $CUR_NICE kept"; fi
fi
echo ">> this machine: N0 = $N0 threads, $PERF performance cores: gentle $G, balanced $B, performance $N0 threads${NICE_NOTE:+ (gentle: $NICE_NOTE)}"

# go <out> <binary> <args...>: one run, stdout and stderr in <out>.log, with RUN_ENV in its environment and RUN_WRAP
# ('nice -n 15') in front; the exit status is the binary's
RUN_ENV=(); RUN_WRAP=()
go() {
    local out="$1" bin="$2"; shift 2
    { env ${RUN_ENV[@]+"${RUN_ENV[@]}"} ${RUN_WRAP[@]+"${RUN_WRAP[@]}"} "$bin" "$SNAP" "$out" "$@" > "$out.log" 2>&1; } 2>/dev/null
}
# no_nice <log>: the log has a 'run mode' line and it names no nice (a missing line fails: M8 must see one)
no_nice()  { local m; m="$(mode_of "$1" 2>/dev/null)"; [ -n "$m" ] && case "$m" in *nice*) false ;; *) true ;; esac; }
# want <mode> <source> <threads>: the value the 'run mode' line should have (gentle adds the priority note on Linux)
want() {
    local w="$1 ($2; $3"
    [ "$1" = gentle ] && [ -n "$NICE_NOTE" ] && w="$w; $NICE_NOTE"
    echo "$w)"
}
of_n() { echo "$1 of $N0 threads"; }
# is_mode <log> <value>: the 'run mode' line reads exactly that (else both are printed)
is_mode() {
    local got; got="$(mode_of "$1")"
    [ "$got" = "$2" ] && return 0
    echo "    ${1##*/}: run mode : '$got'"; echo "    expected : '$2'"; return 1
}
# mc_of <log>: the concurrency of its AUTO-TUNE-REPORT line
mc_of() { LC_ALL=C sed -n 's/^AUTO-TUNE-REPORT partition=[0-9]* mc=\([0-9]*\) .*/\1/p' "$1" | head -n 1; }
# the error texts
E_MODE="Unknown value 'fast' for '--run-mode'; use 'gentle', 'balanced' (the default) or 'performance'."
E_ENV="Unknown value 'fast' for LAMINA_RUN_MODE; use gentle, balanced or performance (in any case), or leave it unset (or 'auto') for the default."

A=(--input-format 105 --mpc-unit 1 --periodic --grid 16 --verbose 2 --field density_a velocity_a)
DEF="--run-mode balanced, the default"
BATCH="--run-mode performance, the default inside a batch job"

echo ">> M1: no flag, LAMINA_RUN_MODE (tests/lib.sh's pin), SLURM_JOB_ID, PBS_JOBID and OMP_NUM_THREADS unset"
for b in PS STD; do
    bin="$PS"; [ "$b" = STD ] && bin="$STD"
    RUN_ENV=("${UNPIN[@]}"); go "$TMP/M1_$b" "$bin" "${A[@]}" --auto-tune-report; rc=$?; RUN_ENV=()
    [ "$rc" = 0 ] && is_mode "$TMP/M1_$b.log" "$(want balanced "$DEF" "$(of_n "$B")")"
    check "M1 $b: 'run mode : balanced ($DEF; $B of $N0 threads)' (exit $rc)" $?
done

echo ">> M1b: inside a batch job (SLURM_JOB_ID or PBS_JOBID set and not empty) the default is performance"
for b in PS STD; do
    bin="$PS"; [ "$b" = STD ] && bin="$STD"
    RUN_ENV=("${UNPIN[@]}" SLURM_JOB_ID=1);             go "$TMP/M1b_${b}_slurm" "$bin" "${A[@]}" --auto-tune-report; r1=$?
    RUN_ENV=("${UNPIN[@]}" PBS_JOBID=1);                go "$TMP/M1b_${b}_pbs" "$bin" "${A[@]}" --auto-tune-report; r2=$?
    RUN_ENV=("${UNPIN[@]}" SLURM_JOB_ID=1 PBS_JOBID=1); go "$TMP/M1b_${b}_both" "$bin" "${A[@]}" --auto-tune-report; r3=$?
    RUN_ENV=("${UNPIN[@]}" SLURM_JOB_ID= PBS_JOBID=);   go "$TMP/M1b_${b}_empty" "$bin" "${A[@]}" --auto-tune-report; r4=$?
    RUN_ENV=(SLURM_JOB_ID=1 LAMINA_RUN_MODE=gentle);      go "$TMP/M1b_${b}_env" "$bin" "${A[@]}" --auto-tune-report; r5=$?
    RUN_ENV=(SLURM_JOB_ID=1 PBS_JOBID=1 LAMINA_RUN_MODE=gentle)
    go "$TMP/M1b_${b}_flag" "$bin" "${A[@]}" --auto-tune-report --run-mode balanced; r6=$?
    RUN_ENV=()
    [ "$r1$r2$r3" = 000 ] && is_mode "$TMP/M1b_${b}_slurm.log" "$(want performance "$BATCH (SLURM_JOB_ID)" "$(of_n "$N0")")" \
        && is_mode "$TMP/M1b_${b}_pbs.log" "$(want performance "$BATCH (PBS_JOBID)" "$(of_n "$N0")")" \
        && is_mode "$TMP/M1b_${b}_both.log" "$(want performance "$BATCH (SLURM_JOB_ID)" "$(of_n "$N0")")"
    check "M1b $b: SLURM_JOB_ID=1 and PBS_JOBID=1 are '$BATCH (<name>); $N0 of $N0 threads', both set name SLURM_JOB_ID (exit $r1, $r2, $r3)" $?
    [ "$r4" = 0 ] && is_mode "$TMP/M1b_${b}_empty.log" "$(want balanced "$DEF" "$(of_n "$B")")"
    check "M1b $b: SLURM_JOB_ID= and PBS_JOBID= (set, empty) give M1's line (exit $r4)" $?
    [ "$r5$r6" = 00 ] && is_mode "$TMP/M1b_${b}_env.log" "$(want gentle "--run-mode gentle from LAMINA_RUN_MODE=gentle" "$(of_n "$G")")" \
        && is_mode "$TMP/M1b_${b}_flag.log" "$(want balanced "--run-mode balanced" "$(of_n "$B")")"
    check "M1b $b: LAMINA_RUN_MODE=gentle beats SLURM_JOB_ID=1, and '--run-mode balanced' beats both (exit $r5, $r6)" $?
done

echo ">> M2: --run-mode balanced and gentle"
for m in balanced gentle; do
    k="$B"; [ "$m" = gentle ] && k="$G"
    RUN_ENV=(LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000)
    go "$TMP/M2_PS_$m" "$PS" "${A[@]}" --partition 3 3 3 --auto-tune-report --run-mode "$m"; rc=$?
    RUN_ENV=()
    mc=$(( k < 27 ? k : 27 )); got="$(mc_of "$TMP/M2_PS_$m.log")"
    [ "$rc" = 0 ] && is_mode "$TMP/M2_PS_$m.log" "$(want "$m" "--run-mode $m" "$(of_n "$k")")" \
        && grep -aEq "^AUTO-TUNE-REPORT partition=3 mc=$mc .*over_budget=[01]$" "$TMP/M2_PS_$m.log"
    check "M2 PS $m: '$k of $N0 threads', and the plan of --partition 3 3 3 runs mc=$mc (mc=${got:-none}; exit $rc)" $?
    go "$TMP/M2_STD_$m" "$STD" "${A[@]}" --auto-tune-report --run-mode "$m"; rc=$?
    [ "$rc" = 0 ] && is_mode "$TMP/M2_STD_$m.log" "$(want "$m" "--run-mode $m" "$(of_n "$k")")"
    check "M2 STD $m: '$k of $N0 threads' (exit $rc)" $?
done

echo ">> M3: LAMINA_RUN_MODE (any case; 'auto' and empty = not given)"
for b in PS STD; do
    bin="$PS"; [ "$b" = STD ] && bin="$STD"
    RUN_ENV=(LAMINA_RUN_MODE=GENTLE); go "$TMP/M3_${b}_up" "$bin" "${A[@]}" --auto-tune-report; r1=$?
    RUN_ENV=(LAMINA_RUN_MODE=auto);   go "$TMP/M3_${b}_auto" "$bin" "${A[@]}" --auto-tune-report; r2=$?
    RUN_ENV=(LAMINA_RUN_MODE=);       go "$TMP/M3_${b}_empty" "$bin" "${A[@]}" --auto-tune-report; r3=$?
    RUN_ENV=()
    [ "$r1" = 0 ] && is_mode "$TMP/M3_${b}_up.log" "$(want gentle "--run-mode gentle from LAMINA_RUN_MODE=GENTLE" "$(of_n "$G")")"
    check "M3 $b: LAMINA_RUN_MODE=GENTLE is '--run-mode gentle from LAMINA_RUN_MODE=GENTLE' (exit $r1)" $?
    [ "$r2$r3" = 00 ] && is_mode "$TMP/M3_${b}_auto.log" "$(want balanced "$DEF" "$(of_n "$B")")" \
        && is_mode "$TMP/M3_${b}_empty.log" "$(want balanced "$DEF" "$(of_n "$B")")"
    check "M3 $b: LAMINA_RUN_MODE=auto and LAMINA_RUN_MODE= give M1's line (exit $r2, $r3)" $?
done

echo ">> M4: the flag beats LAMINA_RUN_MODE"
for b in PS STD; do
    bin="$PS"; [ "$b" = STD ] && bin="$STD"
    RUN_ENV=(LAMINA_RUN_MODE=gentle); go "$TMP/M4_$b" "$bin" "${A[@]}" --auto-tune-report --run-mode performance; rc=$?
    RUN_ENV=()
    [ "$rc" = 0 ] && is_mode "$TMP/M4_$b.log" "$(want performance "--run-mode performance" "$(of_n "$N0")")"
    check "M4 $b: LAMINA_RUN_MODE=gentle with --run-mode performance is '(--run-mode performance; ...)' (exit $rc)" $?
done

echo ">> M5: refused values"
for b in PS STD; do
    bin="$PS"; [ "$b" = STD ] && bin="$STD"
    go "$TMP/M5_${b}_flag" "$bin" "${A[@]}" --auto-tune-report --run-mode fast; rc=$?
    [ "$rc" != 0 ] && has "$TMP/M5_${b}_flag.log" "$E_MODE"
    check "M5 $b: '--run-mode fast' is refused with the --run-mode text (exit $rc)" $?
    RUN_ENV=(LAMINA_RUN_MODE=fast); go "$TMP/M5_${b}_env" "$bin" "${A[@]}" --auto-tune-report; rc=$?; RUN_ENV=()
    [ "$rc" != 0 ] && has "$TMP/M5_${b}_env.log" "$E_ENV"
    check "M5 $b: LAMINA_RUN_MODE=fast is refused with the LAMINA_RUN_MODE text (exit $rc)" $?
    go "$TMP/M5_${b}_twice" "$bin" "${A[@]}" --auto-tune-report --run-mode gentle --run-mode balanced; rc=$?
    [ "$rc" != 0 ] && has "$TMP/M5_${b}_twice.log" "'--run-mode' cannot be specified more than once"
    check "M5 $b: '--run-mode' twice is refused (boost: 'cannot be specified more than once'; exit $rc)" $?
done

echo ">> M6: OMP_NUM_THREADS=2 keeps its count under gentle"
RUN_ENV=(OMP_NUM_THREADS=2 LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000)
go "$TMP/M6_PS" "$PS" "${A[@]}" --partition 3 3 3 --auto-tune-report --run-mode gentle; r1=$?
go "$TMP/M6_STD" "$STD" "${A[@]}" --auto-tune-report --run-mode gentle; r2=$?
RUN_ENV=()
KEPT="2 threads (kept: OMP_NUM_THREADS=2 was given)"
mc="$(mc_of "$TMP/M6_PS.log")"
[ "$r1" = 0 ] && is_mode "$TMP/M6_PS.log" "$(want gentle "--run-mode gentle" "$KEPT")" && [ -n "$mc" ] && [ "$mc" -le 2 ]
check "M6 PS: '$KEPT', and the plan runs at most 2 partitions at once (mc=${mc:-none}; exit $r1)" $?
[ "$r2" = 0 ] && is_mode "$TMP/M6_STD.log" "$(want gentle "--run-mode gentle" "$KEPT")"
check "M6 STD: '$KEPT' (exit $r2)" $?

echo ">> M7: a --max-concurrent above gentle's threads raises them"
K=$((G + 1))
if [ "$K" -le "$N0" ]; then
    RUN_ENV=(LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000)
    go "$TMP/M7_PS" "$PS" "${A[@]}" --partition 3 3 3 --max-concurrent "$K" --auto-tune-report --run-mode gentle; r1=$?
    go "$TMP/M7_STD" "$STD" "${A[@]}" --partition 2 2 2 --max-concurrent "$K" --auto-tune-report --run-mode gentle; r2=$?
    RUN_ENV=()
    RAISED="$(of_n "$K") (raised: --max-concurrent $K was given)"
    [ "$r1" = 0 ] && is_mode "$TMP/M7_PS.log" "$(want gentle "--run-mode gentle" "$RAISED")"
    check "M7 PS: gentle with --max-concurrent $K reads '$RAISED' (exit $r1)" $?
    [ "$r2" = 0 ] && is_mode "$TMP/M7_STD.log" "$(want gentle "--run-mode gentle" "$RAISED")"
    check "M7 STD: the same (exit $r2)" $?
else
    echo "  SKIP M7: gentle's $G threads + 1 is more than this machine's $N0"
fi

echo ">> M7b: a pinned LAMINA_TRIANGULATION_THREADS keeps its count under gentle"
# delaunayTriangulation: the pin is an explicit lever, like OMP_NUM_THREADS and '--max-concurrent': capped by the
# machine's threads shared among builds in flight, not by the mode's lowered budget
if [ "$K" -le "$N0" ]; then
    PINNED="(parallel, TBB, $K threads)"
    RUN_ENV=(LAMINA_TRIANGULATION_THREADS="$K")
    go "$TMP/M7b_PS_perf" "$PS" "${A[@]}" --partition 1 1 1 --run-mode performance; r0=$?
    go "$TMP/M7b_PS" "$PS" "${A[@]}" --partition 1 1 1 --run-mode gentle; r1=$?
    RUN_ENV=()
    if [ "$r0" = 0 ] && has "$TMP/M7b_PS_perf.log" "$PINNED"; then
        [ "$r1" = 0 ] && has "$TMP/M7b_PS.log" "$PINNED"
        check "M7b PS: gentle with LAMINA_TRIANGULATION_THREADS=$K inserts on $K threads, as performance does (exit $r1)" $?
    else
        echo "  SKIP M7b PS: no '$PINNED' line under performance (a build without the parallel insert; exit $r0)"
    fi
    # the standard team under gentle: NP sub-domains, the largest 2^a*3^b <= G (src/subpartition.h parallelGrid),
    # each on min(K, N0/NP) threads
    NP=1; a=1
    while [ "$a" -le "$G" ]; do
        b=$a; while [ "$b" -le "$G" ]; do [ "$b" -gt "$NP" ] && NP=$b; b=$((b * 3)); done
        a=$((a * 2))
    done
    T=$((N0 / NP)); [ "$T" -le "$K" ] || T="$K"
    RUN_ENV=(OMP_NUM_THREADS=2 LAMINA_TRIANGULATION_THREADS=2)
    go "$TMP/M7b_STD_probe" "$STD" "${A[@]}" --run-mode performance; r0=$?
    RUN_ENV=(LAMINA_TRIANGULATION_THREADS="$K")
    go "$TMP/M7b_STD" "$STD" "${A[@]}" --run-mode gentle; r2=$?
    RUN_ENV=()
    if [ "$N0" -ge 4 ] && [ "$T" -ge 2 ] && [ "$r0" = 0 ] && has "$TMP/M7b_STD_probe.log" "(parallel, TBB, 2 threads)"; then
        [ "$r2" = 0 ] && has "$TMP/M7b_STD.log" "(parallel, TBB, $T threads)"
        check "M7b STD: gentle's team of $NP with LAMINA_TRIANGULATION_THREADS=$K inserts on $T threads each (exit $r2)" $?
    else
        echo "  SKIP M7b STD: no '(parallel, TBB, 2 threads)' line from a team of 2 under performance (a build without the parallel insert, or fewer than 4 threads; exit $r0)"
    fi
else
    echo "  SKIP M7b: gentle's $G threads + 1 is more than this machine's $N0"
fi

echo ">> M8: the priority (Linux: gentle at nice 10; macOS: none)"
if [ "$LINUX" = 1 ]; then
    got="$(mode_of "$TMP/M2_PS_gentle.log")"
    case "$got" in *"; $NICE_NOTE)") rc=0 ;; *) rc=1; echo "    run mode : '$got'" ;; esac
    check "M8 gentle ends with '; $NICE_NOTE)' (this shell's niceness: $CUR_NICE)" $rc
    N15=$((CUR_NICE + 15)); [ "$N15" -le 19 ] || N15=19
    RUN_WRAP=(nice -n 15); go "$TMP/M8_nice15" "$PS" "${A[@]}" --auto-tune-report --run-mode gentle; rc=$?; RUN_WRAP=()
    got="$(mode_of "$TMP/M8_nice15.log")"
    [ "$rc" = 0 ] && case "$got" in *"; nice $N15 kept)") true ;; *) echo "    run mode : '$got'"; false ;; esac
    check "M8 under 'nice -n 15' gentle ends with '; nice $N15 kept)' (exit $rc)" $?
    no_nice "$TMP/M2_PS_balanced.log" && no_nice "$TMP/M4_PS.log"   # (M4: '--run-mode performance')
    check "M8 balanced and performance name no nice" $?
else
    rc=0
    for l in "$TMP"/M1_*.log "$TMP"/M2_*.log "$TMP"/M6_*.log; do
        no_nice "$l" || { echo "    ${l##*/}: run mode : '$(mode_of "$l" 2>/dev/null)'"; rc=1; }
    done
    check "M8 not Linux: no mode's line names a nice" $rc
fi

echo ">> M9a: OMP_NUM_THREADS=2, all three modes: byte-identical outputs"
PSX=(--exact --partition 2 2 2 --max-concurrent 2)
RUN_ENV=(OMP_NUM_THREADS=2)
for m in gentle balanced performance; do
    go "$TMP/M9a_PS_$m" "$PS" "${A[@]}" "${PSX[@]}" --run-mode "$m"; eval "rp_$m=\$?"
    go "$TMP/M9a_STD_$m" "$STD" "${A[@]}" --exact --partition 1 --run-mode "$m"; eval "rs_$m=\$?"
done
RUN_ENV=()
[ "$rp_gentle$rp_balanced$rp_performance" = 000 ] && same "$TMP/M9a_PS_performance" "$TMP/M9a_PS_gentle" \
    && same "$TMP/M9a_PS_performance" "$TMP/M9a_PS_balanced"
check "M9a PS --exact --partition 2 2 2 --max-concurrent 2: every output byte-identical across the modes (exit $rp_gentle, $rp_balanced, $rp_performance)" $?
[ "$rs_gentle$rs_balanced$rs_performance" = 000 ] && same "$TMP/M9a_STD_performance" "$TMP/M9a_STD_gentle" \
    && same "$TMP/M9a_STD_performance" "$TMP/M9a_STD_balanced"
check "M9a STD --exact --partition 1: every output byte-identical across the modes (exit $rs_gentle, $rs_balanced, $rs_performance)" $?

echo ">> M9b: no thread pin, gentle against performance (single precision)"
if precision_double; then
    echo "  SKIP M9b: the double build's CPU sums follow the thread count"
else
    go "$TMP/M9b_gentle" "$PS" "${A[@]}" "${PSX[@]}" --run-mode gentle; r1=$?
    go "$TMP/M9b_performance" "$PS" "${A[@]}" "${PSX[@]}" --run-mode performance; r2=$?
    [ "$r1$r2" = 00 ] && same "$TMP/M9b_performance" "$TMP/M9b_gentle"
    check "M9b PS: $G against $N0 threads, every output byte-identical (exit $r1, $r2)" $?
fi

echo ">> M10: killed under gentle, resumed under performance"
RUN_ENV=(OMP_NUM_THREADS=2 LAMINA_TEST_EXIT_AFTER_PARTITIONS=3)
go "$TMP/M10" "$PS" "${A[@]}" "${PSX[@]}" --run-mode gentle; r1=$?
RUN_ENV=(OMP_NUM_THREADS=2)
KEY="$(key_of "$TMP/M10")"
mv "$TMP/M10.log" "$TMP/M10.killed.log"
[ -n "$KEY" ] || no_checkpoint_why "$TMP/M10.killed.log" "$TMP"
go "$TMP/M10" "$PS" "${A[@]}" "${PSX[@]}" --resume --run-mode performance; r2=$?
RUN_ENV=()
[ "$r1" = 137 ] && [ "$r2" = 0 ] && has "$TMP/M10.log" "--resume: " && same "$TMP/M9a_PS_performance" "$TMP/M10"
check "M10 killed after 3 partitions (exit $r1), resumed under --run-mode performance (exit $r2): the uninterrupted outputs" $?
grep -q '^opt ' <<< "$KEY" && ! grep -q 'run-mode' <<< "$KEY"
check "M10 the checkpoint's settings key has no 'run-mode' line" $?

echo ""
check_result
