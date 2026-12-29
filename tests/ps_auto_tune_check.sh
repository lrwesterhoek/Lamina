#!/usr/bin/env bash
# Auto-tune (src/auto_tune.h) behaviour: drives the REAL binary through the env overrides (LAMINA_RAM_GB simulates the RAM,
# LAMINA_AUTO_MINN lowers the particle-count gate) so every scenario is fast, deterministic and allocation-safe.
# Usage: tests/ps_auto_tune_check.sh [--no-build]

set -euo pipefail
unset LAMINA_TRIANGULATION_THREADS   # the insert's own switch moves the plans: the suite sets it itself
unset LAMINA_FACE_GRADIENT   # the gradient route's pin moves the PS plans: the runs name their route, T reads the default

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
# the plans asserted here assume the sampled deposit: pin it for every run (both binaries read the pin; W's own '--exact' beats it).
export LAMINA_EXACT_AVERAGE=0

N="${N:-64}"; BOX="${BOX:-100.0}"
BIN="${PS_BIN}"
precision_require "${BIN}"
TMP="${LAMINA_TEST_TMP}"
SNAP="${TMP}/at_input_pancake.hdf5"

echo "============================================================"
echo " auto-tune check   N=${N}^3"
echo "============================================================"

if [ "${1:-}" != "--no-build" ] && ! precision_double; then
    echo ">> building PS-DTFE ..."
    BUILD_MODE="$(cat o_ps/.build_mode 2>/dev/null || true)"
    make PS-DTFE ${BUILD_MODE:+"$BUILD_MODE"} >/dev/null
    echo ">> building DTFE (section R) ..."
    make DTFE $(cat o/.build_mode 2>/dev/null || true) >/dev/null
fi
[ -x "${BIN}" ] || { echo "FAIL: ${BIN} not built"; exit 1; }

echo ">> generating test snapshot ..."
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 1.8 >/dev/null

FAILS=0
# check_ok <label> <1 = ok> (it counts a failure in FAILS), agrep <label> <pattern> <file>: tests/lib.sh

# ---------- (A) over-budget refusal: grid term alone exceeds a simulated 0.046 GB machine ----------
echo ">> A: simulated over-budget run (LAMINA_RAM_GB=0.046, production field set)"
LOG_A="${TMP}/at_a.log"
LAMINA_RAM_GB=0.046 "${BIN}" "${SNAP}" "${TMP}/at_a" --grid 64 \
    --field density_a velocity_a gradient_a divergence_a shear_a vorticity_a dispersion_a \
    --input-format 105 --mpc-unit 1 --verbose 2 --periodic --subsamples 1 \
    > "${LOG_A}" 2>&1 || true
agrep "A refusal names the real cause"          "does not fit in memory, and --partition cannot fix it" "${LOG_A}"
agrep "A quantifies the irreducible grid term"  "full-resolution output grids need"                     "${LOG_A}"
agrep "A suggests --scratch-dir as the way out" "--scratch-dir <local dir>"                             "${LOG_A}"
agrep "A suggests the max feasible in-RAM grid" "largest that fits at these fields is about"            "${LOG_A}"
agrep "A warns off the broken escape hatches"   "--partition-index'/'--region' are NOT a way out"                "${LOG_A}"
# the misleading blame-the-split message must not appear
if grep -q "even a single .*-split partition is predicted to exceed the memory budget" "${LOG_A}"; then
    check_ok "A no blame-the-split warning" 0
else
    check_ok "A no blame-the-split warning" 1
fi
# Over budget with a LARGE particle set (LAMINA_AUTO_MINN=1000 makes this one count as large): the
# fallback must still SPLIT -- one partition at a time.
LOG_A2="${TMP}/at_a2.log"
LAMINA_RAM_GB=0.046 LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP}" "${TMP}/at_a2" --grid 64 \
    --field density_a velocity_a gradient_a divergence_a shear_a vorticity_a dispersion_a \
    --input-format 105 --mpc-unit 1 --verbose 2 --periodic --subsamples 1 \
    > "${LOG_A2}" 2>&1 || true
agrep "A over budget + large N: a real split at --max-concurrent 1" \
      "OVER BUDGET: --partition [2-6] [2-6] [2-6] --max-concurrent 1" "${LOG_A2}"

# ---------- (B) normal tuning at a comfortable simulated budget ----------
echo ">> B: normal tuning (LAMINA_RAM_GB=64, LAMINA_AUTO_MINN=1000)"
LOG_B="${TMP}/at_b.log"
LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP}" "${TMP}/at_b" --grid 128 \
    --field density_a velocity_a --input-format 105 --mpc-unit 1 --verbose 2 --periodic \
    --subsamples 1 > "${LOG_B}" 2>&1
agrep "B picks a partition and concurrency" "AUTO-TUNE: .* -> --partition [0-9]+ [0-9]+ [0-9]+ --max-concurrent [0-9]+" "${LOG_B}"
agrep "B prints a predicted peak" "predicted peak ~[0-9.]+ GB" "${LOG_B}"

# ---------- (C) conservative contract: predicted >= measured on a REAL partitioned run ----------
echo ">> C: predicted >= measured (256^3, volume-weighted dispersion, real run)"
LOG_C="${TMP}/at_c.log"
# The peak RSS comes from getrusage(RUSAGE_CHILDREN) in a python parent, not '/usr/bin/time -l' (macOS
# only; GNU time spells it -v and is not even installed on a bare Ubuntu)
peak_rss_run() {  # $1 = log; the rest = the command. Appends 'PEAK_RSS_BYTES <n>' to the log; exits as the command
    "${PY}" - "$@" <<'PYEOF'
import subprocess, sys
with open(sys.argv[1], "w") as log:
    if sys.platform == "win32":
        # (no getrusage: the largest peak working set of the command's processes, sampled while they run)
        import psutil, time
        p = subprocess.Popen(sys.argv[2:], stdout=log, stderr=subprocess.STDOUT)
        peak, me = 0, psutil.Process(p.pid)
        while p.poll() is None:
            try:
                for q in [me, *me.children(recursive=True)]:
                    peak = max(peak, q.memory_info().peak_wset)
            except psutil.Error:
                pass
            time.sleep(0.02)
        rc = p.returncode
        log.write(f"\nPEAK_RSS_BYTES {peak}\n")
    else:
        import resource
        rc = subprocess.call(sys.argv[2:], stdout=log, stderr=subprocess.STDOUT)
        kb_or_b = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        log.write(f"\nPEAK_RSS_BYTES {kb_or_b if sys.platform == 'darwin' else kb_or_b * 1024}\n")
sys.exit(rc)
PYEOF
}
peak_rss_run "${LOG_C}" env LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP}" "${TMP}/at_c" --grid 256 \
    --field density_a velocity_a dispersion_a --input-format 105 --mpc-unit 1 --verbose 2 --periodic \
    --subsamples 1
if "${PY}" - "${LOG_C}" <<'PYEOF'
import re, sys
log = open(sys.argv[1]).read()
mp = re.search(r"predicted peak ~([0-9.]+) GB", log)
mm = re.search(r"PEAK_RSS_BYTES (\d+)", log)
assert mp and mm, "missing predicted-peak or peak-RSS output"
pred, meas = float(mp.group(1)), int(mm.group(1)) / 2**30
print(f"   .... predicted {pred:.2f} GB vs measured {meas:.2f} GB")
sys.exit(0 if pred >= meas else 1)
PYEOF
then check_ok "C model errs HIGH (predicted >= measured peak RSS)" 1
else check_ok "C model errs HIGH (predicted >= measured peak RSS)" 0; fi

# ---------- (D) explicit flags always win ----------
echo ">> D: explicit --partition/--max-concurrent are respected"
LOG_D="${TMP}/at_d.log"
LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP}" "${TMP}/at_d" --grid 128 \
    --field density_a --input-format 105 --mpc-unit 1 --verbose 2 --periodic --subsamples 1 \
    --partition 2 2 2 --max-concurrent 2 > "${LOG_D}" 2>&1
if grep -q "partition grid of {2, 2, 2}" "${LOG_D}" || grep -Eq "2,2,2|2 2 2" "${LOG_D}"; then
    check_ok "D user partition survives" 1
else
    check_ok "D user partition survives" 0
fi
if grep -Eq "AUTO-TUNE: .* -> --partition 2 2 2 --max-concurrent 2 \(predicted peak ~[0-9.]+ GB.*Both are given" "${LOG_D}" \
   && grep -q "building up to 2 partition triangulation(s) concurrently" "${LOG_D}"; then
    check_ok "D both flags given: the plan is predicted as given (--partition 2 2 2 --max-concurrent 2) and run so" 1
else
    check_ok "D both flags given: the plan is predicted as given (--partition 2 2 2 --max-concurrent 2) and run so" 0
fi
# '--partition 1 1 1' asks for ONE triangulation. It leaves partitionOn false (nothing is split),
# which the auto-tuner must not read as "not given" (and then split the data anyway).
LOG_D1="${TMP}/at_d1.log"
LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP}" "${TMP}/at_d1" --grid 128 \
    --field density_a --input-format 105 --mpc-unit 1 --verbose 2 --periodic --subsamples 1 \
    --partition 1 1 1 > "${LOG_D1}" 2>&1
if grep -Eq "AUTO-TUNE: .* -> --partition ([2-9]|[1-9][0-9])" "${LOG_D1}"; then
    check_ok "D '--partition 1 1 1' keeps one triangulation (no auto split)" 0
else
    check_ok "D '--partition 1 1 1' keeps one triangulation (no auto split)" 1
fi

# ---------- (E) the memory budget ----------
echo ">> E: memory budget rules"
LOG_E="${TMP}/at_e.log"
run_e() {
    env "$@" LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP}" "${TMP}/at_e" --grid 128 --field density_a velocity_a \
        --input-format 105 --mpc-unit 1 --verbose 2 --periodic --subsamples 1 > "${LOG_E}" 2>&1
}
run_e LAMINA_RAM_GB=64
agrep "E default budget = 60% of RAM (simulated 64 GB: no live term)" \
      "memory budget: 38\.4 GB = 60% of 64 GB RAM$" "${LOG_E}"
run_e LAMINA_RAM_GB=64 LAMINA_MEM_FRACTION=0.5
agrep "E LAMINA_MEM_FRACTION sets the share" "memory budget: 32 GB = 50% of 64 GB RAM" "${LOG_E}"
run_e LAMINA_RAM_GB=64 LAMINA_MEM_BUDGET_GB=20
agrep "E LAMINA_MEM_BUDGET_GB sets the budget outright" "memory budget: 20 GB set by LAMINA_MEM_BUDGET_GB" "${LOG_E}"
run_e PATH="${PATH}"
agrep "E a live run states its budget (60% of RAM, or less when other programs use memory)" \
      "memory budget: [0-9.]+ GB( = 60% of|: other programs leave)" "${LOG_E}"

# ---------- (F) --auto-tune-report ----------
echo ">> F: --auto-tune-report"
LOG_F="${TMP}/at_f.log"
run_f() {
    env "$@" LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP}" "${TMP}/at_f" --grid 64 \
        --field density_a velocity_a --input-format 105 --mpc-unit 1 --verbose 2 --periodic --subsamples 1 \
        --auto-tune-report ${F_ARGS[@]+"${F_ARGS[@]}"} > "${LOG_F}" 2>&1
}
F_ARGS=()
rm -f "${TMP}"/at_f.*
run_f PATH="${PATH}" && rc=0 || rc=$?       # (a bare 'run_f; rc=$?' aborts under set -e before the check)
check_ok "F exits 0" "$([ "${rc}" = "0" ] && echo 1 || echo 0)"
check_ok "F prints exactly one report line" "$([ "$(grep -c '^AUTO-TUNE-REPORT ' "${LOG_F}")" = "1" ] && echo 1 || echo 0)"
agrep "F the line carries the decision, prediction and budget" \
      "^AUTO-TUNE-REPORT partition=[0-9]+ mc=[0-9]+ predicted_gb=[0-9.]+ budget_gb=38\.40 .*over_budget=[01]$" "${LOG_F}"
check_ok "F nothing is written next to the output root" \
      "$([ -z "$(ls "${TMP}"/at_f.* 2>/dev/null | grep -v 'at_f.log$')" ] && echo 1 || echo 0)"
F_ARGS=(--partition 2 2 2 --max-concurrent 3)
run_f PATH="${PATH}"
agrep "F a hand-set split and concurrency are reported as given" "^AUTO-TUNE-REPORT partition=2 mc=3 " "${LOG_F}"
F_ARGS=()
run_f PATH="${PATH}"
p0=$(sed -n 's/.* pts_gb=\([0-9.]*\) .*/\1/p' "${LOG_F}")
run_f LAMINA_AUTO_PTS_N=4000000 LAMINA_AUTO_PTS_VEL_GRAD=1
p1=$(sed -n 's/.* pts_gb=\([0-9.]*\) .*/\1/p' "${LOG_F}")
check_ok "F LAMINA_AUTO_PTS_N sizes a plane that is not on disk (pts ${p0} -> ${p1} GB)" \
      "$(awk -v a="${p0:-x}" -v b="${p1:-0}" 'BEGIN{print (a == 0 && b > 0.5) ? 1 : 0}')"

# ---------- (G) the stream estimate of a NON-periodic cloud with a smaller output region ----------
echo ">> G: non-periodic stream estimate with a region smaller than the cloud"
SNAP_G="${TMP}/at_input_clump.hdf5"
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_G}" --n 48 --box "${BOX}" \
    --amplitude-factor 1.0 --margin-frac 0.2 >/dev/null
env LAMINA_RAM_GB=64 LAMINA_AUTO_PTS_N=1000000 "${BIN}" "${SNAP_G}" "${TMP}/at_g" --grid 16 --field density \
    --input-format 105 --mpc-unit 1 --verbose 2 --box 40 60 40 60 40 60 --auto-tune-report > "${TMP}/at_g.log" 2>&1
sg=$(sed -n 's/.* streams_est=\([0-9.]*\) .*/\1/p' "${TMP}/at_g.log")
# (below 1 is fine: for a non-periodic cloud the Eulerian/Lagrangian volume ratio is its mean
# compression -- this clump's is ~0.5 -- and the budget clamps the estimate at 1 stream per point)
check_ok "G the estimate stays physical: 0 < ${sg:-none} < 20 streams/point" \
      "$(awk -v s="${sg:-0}" 'BEGIN{print (s > 0 && s < 20) ? 1 : 0}')"

# ---------- (H) the time-aware split of a small set ----------
echo ">> H: time-aware split for small sets (speed, not memory)"
COMMON_H=(--input-format 105 --mpc-unit 1 --verbose 2 --auto-tune-report)
# H1: a slice of the 64^3 box (4.2M points, 16^3 grid) is triangulation-bound -> 2^3 partitions. The split pays
# only with enough threads (on 4 it rightly stays one domain).
env OMP_NUM_THREADS=10 LAMINA_RAM_GB=64 LAMINA_AUTO_PTS_N=4194304 "${BIN}" "${SNAP}" "${TMP}/at_h1" --grid 16 --field density --periodic \
    "${COMMON_H[@]}" > "${TMP}/at_h1.log" 2>&1
agrep "H1 a triangulation-bound small run is split for speed" "^AUTO-TUNE-REPORT partition=[23] mc=[2-9]|^AUTO-TUNE-REPORT partition=[23] mc=[1-9][0-9]" "${TMP}/at_h1.log"
# H2: a 256^3 sampled grid (3^3 sub-points per cell) is deposit-bound -> one domain, and its predicted peak is sane
env LAMINA_RAM_GB=64 "${BIN}" "${SNAP}" "${TMP}/at_h2" --grid 256 --field density_a velocity_a --periodic --subsamples 3 \
    "${COMMON_H[@]}" > "${TMP}/at_h2.log" 2>&1
agrep "H2 a deposit-bound small run keeps one domain" "^AUTO-TUNE-REPORT partition=1 " "${TMP}/at_h2.log"
ph=$(sed -n 's/.* predicted_gb=\([0-9.]*\) .*/\1/p' "${TMP}/at_h2.log")
check_ok "H2 the single-domain report predicts a sane peak: ${ph:-none} GB < 12" \
      "$(awk -v p="${ph:-99}" 'BEGIN{print (p > 0 && p < 12) ? 1 : 0}')"
# H4: the non-periodic clump (48^3) makes no periodic copies, so its single domain is cheap
# enough to keep (charged the periodic 1.7x it would be split)
env LAMINA_RAM_GB=64 LAMINA_AUTO_PTS_N=4194304 "${BIN}" "${SNAP_G}" "${TMP}/at_h4" --grid 16 --field density \
    "${COMMON_H[@]}" > "${TMP}/at_h4.log" 2>&1
agrep "H4 a non-periodic small cloud is costed without periodic copies (one domain)" "^AUTO-TUNE-REPORT partition=1 " "${TMP}/at_h4.log"
# H5: two auto-split runs (a 16^3 grid of the 64^3 box: triangulation-bound -> 2^3, with H1's threads) give bit-identical grids
for r in a b; do
    env OMP_NUM_THREADS=10 "${BIN}" "${SNAP}" "${TMP}/at_h5$r" --grid 16 --field density --input-format 105 --mpc-unit 1 --periodic --verbose 0 > "${TMP}/at_h5$r.log" 2>&1
done
env OMP_NUM_THREADS=10 LAMINA_RAM_GB=64 "${BIN}" "${SNAP}" "${TMP}/at_h5r" --grid 16 --field density --periodic "${COMMON_H[@]}" > "${TMP}/at_h5r.log" 2>&1
agrep "H5 the 16^3 grid run is a speed split" "^AUTO-TUNE-REPORT partition=[23] " "${TMP}/at_h5r.log"
if cmp -s "${TMP}/at_h5a.den" "${TMP}/at_h5b.den" && cmp -s "${TMP}/at_h5a.streams" "${TMP}/at_h5b.streams"; then
    check_ok "H5 two auto-split runs are bit-identical (.den, .streams: ordered merge)" 1
else
    check_ok "H5 two auto-split runs are bit-identical (.den, .streams: ordered merge)" 0
fi
rm -f "${TMP}"/at_h*.den "${TMP}"/at_h*.streams "${TMP}"/at_h*.hidden_streams

# ---------- (I) very fine grids: a small set's memory ----------
echo ">> I: very fine grids (1700^3, grids on scratch)"
ISCR="${TMPDIR:-/tmp}/dtfe-at-scratch"; mkdir -p "${ISCR}"
COMMON_I=(--grid 1700 --periodic --field density_a --subsamples 3 --input-format 105 --mpc-unit 1 --verbose 2 --scratch-dir "${ISCR}"
          --auto-tune-report)
env LAMINA_RAM_GB=64 "${BIN}" "${SNAP}" "${TMP}/at_i_cpu" "${COMMON_I[@]}" > "${TMP}/at_i_cpu.log" 2>&1
pi=$(sed -n 's/^AUTO-TUNE-REPORT partition=\([0-9]*\) .*/\1/p' "${TMP}/at_i_cpu.log" | head -1)
ob=$(sed -n 's/^AUTO-TUNE-REPORT .*over_budget=\([01]\).*/\1/p' "${TMP}/at_i_cpu.log" | head -1)
# The start-up peak: under --scratch-dir each full grid is zero-filled in anonymous memory
# before its file is mapped over it, so the prediction is at least particles + the grids on the heap + the largest grid.
su=$(grep -c 'the predicted peak is the start-up one' "${TMP}/at_i_cpu.log" || true)
check_ok "I a small set on a 1700^3 grid splits for memory (partition ${pi:-none}, over_budget ${ob:-none}; over budget only with the start-up peak named, ${su} line(s))" \
      "$([ -n "${pi}" ] && [ "${pi}" -ge 2 ] && { [ "${ob}" = "0" ] || [ "${su:-0}" -ge 1 ]; } && echo 1 || echo 0)"
rm -rf "${ISCR}"

# ---------- (J) the machine's free memory over a plan ----------
# An explicit budget must not skip the free-memory rule
echo ">> J: an explicit budget capped by the free memory; the partition memory gate"
run_e LAMINA_FREE_GB=10 LAMINA_MEM_BUDGET_GB=40
agrep "J1 LAMINA_MEM_BUDGET_GB above the free memory is capped (10 GB free - 4 GB headroom = 6 GB), saying so" \
      "memory budget: 6 GB: LAMINA_MEM_BUDGET_GB asks 40 GB, but the other programs leave 10 GB free, minus 4 GB headroom" "${LOG_E}"
run_e LAMINA_FREE_GB=10 LAMINA_MEM_BUDGET_GB=5
agrep "J2 a budget the free memory holds stays as set" "memory budget: 5 GB set by LAMINA_MEM_BUDGET_GB" "${LOG_E}"
run_e LAMINA_FREE_GB=44.2 LAMINA_MEM_BUDGET_GB=40.5
agrep "J2b ... and so does one the free memory would trim by under 0.5 GB (44.2 - 4 vs 40.5): no 'but' line" \
      "memory budget: 40.5 GB set by LAMINA_MEM_BUDGET_GB" "${LOG_E}"
agrep "J2c ... naming the free memory it was set against" \
      "memory budget: 40.5 GB set by LAMINA_MEM_BUDGET_GB \(the other programs leave 44.2 GB free: 40.2 GB after the 4 GB headroom\)$" "${LOG_E}"
run_e LAMINA_FREE_GB=60
agrep "J2d the RAM-share budget names the free memory too when it does not cut it" \
      "memory budget: [0-9.]+ GB = 60% of [0-9.]+ GB RAM \(the other programs leave 60 GB free: 56 GB after the 4 GB headroom\)$" "${LOG_E}"
run_e LAMINA_RAM_GB=64 LAMINA_FREE_GB=10 LAMINA_MEM_BUDGET_GB=40
agrep "J3 a simulated machine (LAMINA_RAM_GB) skips the live cap: tests stay deterministic" \
      "memory budget: 40 GB set by LAMINA_MEM_BUDGET_GB" "${LOG_E}"
# the gate: a hand-set split with the concurrency left to the tuner (its report sizes one partition), the
# same run with ~no free memory: every partition beyond the first waits, the run completes, the grids agree
run_j() {
    env "$@" LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP}" "${TMP}/at_j" --grid 64 --field density_a \
        --input-format 105 --mpc-unit 1 --verbose 2 --periodic --subsamples 1 --partition 2 2 2 > "${TMP}/at_j.log" 2>&1
}
run_j LAMINA_FREE_GB=1000                      # ample by decree: the live reading would make J5b depend on the machine
for f in a_den a_streams; do cp "${TMP}/at_j.${f}" "${TMP}/at_j_free.${f}" 2>/dev/null || true; done
cp "${TMP}/at_j.log" "${TMP}/at_j_free.log"
rm -f "${TMP}"/at_j.a_*                      # a gated run that writes nothing must not compare the free one
run_j LAMINA_FREE_GB=0.001 && rc=0 || rc=$?    # (a bare 'run_j; rc=$?' aborts under set -e: J4 could never fail)
mcj=$(sed -n 's/.*building up to \([0-9]*\) partition triangulation.*/\1/p' "${TMP}/at_j.log" | head -1)
if [ "${mcj:-1}" -ge 2 ]; then
    check_ok "J4 low free memory: the run still completes (exit ${rc})" "$([ "${rc}" = "0" ] && echo 1 || echo 0)"
    agrep "J5 ... partitions wait for one in flight to finish, and it says so" "PS-DTFE memory gate: partition [0-9]+ waits" "${TMP}/at_j.log"
    if grep -q "PS-DTFE memory gate" "${TMP}/at_j_free.log"; then
        check_ok "J5b with the memory free the gate holds nothing" 0
    else
        check_ok "J5b with the memory free the gate holds nothing" 1
    fi
    if "${PY}" - "${TMP}" <<'PYEOF'
import os, sys, numpy as np
t = sys.argv[1]
real = np.dtype(os.environ.get("LAMINA_TEST_REAL", "float32"))   # the grids are float64 in double mode
worst = 0.0
for f in ("a_den", "a_streams"):
    a = np.fromfile(f"{t}/at_j_free.{f}", real)
    b = np.fromfile(f"{t}/at_j.{f}", real)
    assert a.size == b.size and a.size > 0, f
    worst = max(worst, float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-30))))
print(f"   .... gated vs free: max rel {worst:.1e} (the merge's float sums, in index order)")
sys.exit(0 if worst < 1e-5 else 1)
PYEOF
    then check_ok "J6 ... and its grids equal the ungated run's to float rounding" 1
    else check_ok "J6 ... and its grids equal the ungated run's to float rounding" 0; fi
else
    echo "   SKIP  J4-J6 (the tuner ran this split one partition at a time: nothing to gate)"
fi

# ---------- (K) partitions in flight never outnumber the threads ----------
echo ">> K: partitions in flight are capped at the threads"
run_k() {
    env "$@" OMP_NUM_THREADS=2 LAMINA_RAM_GB=64 LAMINA_FREE_GB=1000 "${BIN}" "${SNAP}" "${TMP}/at_k" --grid 16 --field density \
        --input-format 105 --mpc-unit 1 --verbose 2 --periodic --partition 4 4 4 ${K_ARGS[@]+"${K_ARGS[@]}"} > "${TMP}/at_k.log" 2>&1
}
for k in K1 K2; do
    if [ "${k}" = K1 ]; then K_ARGS=(); what="a hand-set split, the concurrency left to the tuner"
    else K_ARGS=(--max-concurrent 0); what="'--max-concurrent 0'"; fi
    run_k PATH="${PATH}" && rc=0 || rc=$?
    mck=$(sed -n 's/.*building up to \([0-9]*\) partition triangulation.*/\1/p' "${TMP}/at_k.log" | head -1)
    check_ok "${k} ${what}: at most 2 of the 64 partitions at once on 2 threads (${mck:-none}, exit ${rc})" \
          "$([ "${rc}" = "0" ] && [ -n "${mck}" ] && [ "${mck}" -le 2 ] && echo 1 || echo 0)"
done
K_ARGS=()
rm -f "${TMP}"/at_k.*

# ---------- (N) the stream estimate on the sample points' slab ----------
echo ">> N: the sample-point stream estimate on the plane's own slab"
SNAP_N="${TMP}/at_input_pancake80.hdf5"
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_N}" --n 80 --box "${BOX}" \
    --amplitude-factor 1.8 --jitter-frac 0.02 --seed 7 >/dev/null
"${PY}" - "${TMP}" "${BOX}" <<'PYEOF'
import numpy as np, sys
tmp, box = sys.argv[1], float(sys.argv[2])
u = (np.arange(64) + 0.5) * box / 64
Y, Z = np.meshgrid(u, u, indexing="ij")
for name, x in (("far", 0.1 * box), ("fold", 0.5 * box)):    # outside / through the 3-stream band
    np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], 1).astype(np.float64).tofile(f"{tmp}/at_n_{name}.bin")
PYEOF
est_n() {  # $1 = plane, $2 = LAMINA_AUTO_PTS_BOXMEAN
    env LAMINA_RAM_GB=64 LAMINA_AUTO_PTS_BOXMEAN="$2" "${BIN}" "${SNAP_N}" "${TMP}/at_n" --grid 32 --periodic --input-format 105 \
        --mpc-unit 1 --field density_a --subsamples 3 --sample-points "${TMP}/at_n_$1.bin" --auto-tune-report 2>/dev/null \
        | sed -n 's/^AUTO-TUNE-REPORT .* streams_est=\([0-9.]*\) .*/\1/p'
}
nf=$(est_n far 0); nd=$(est_n fold 0); nb=$(est_n far 1)
check_ok "N a plane outside the fold estimates ${nf:-none} streams/point (true 1, within 10%)" \
      "$(awk -v s="${nf:-0}" 'BEGIN{print (s > 0.9 && s < 1.1) ? 1 : 0}')"
check_ok "N a plane through the fold estimates ${nd:-none} streams/point (true 3, within 10%)" \
      "$(awk -v s="${nd:-0}" 'BEGIN{print (s > 2.7 && s < 3.3) ? 1 : 0}')"
check_ok "N the box-wide estimate (LAMINA_AUTO_PTS_BOXMEAN=1) is the box mean, ${nb:-none} (true 1.33)" \
      "$(awk -v s="${nb:-0}" 'BEGIN{print (s > 1.2 && s < 1.45) ? 1 : 0}')"
rm -f "${TMP}"/at_n*

# ---------- (O) the parallel insert's transient ----------
echo ">> O: --parallel-triangulation is in the predicted peak"
if grep -aq "parallel, TBB" "${BIN}"; then   # the insert's own message: only in a build with TBB
    pred_o() {
        env LAMINA_RAM_GB=64 "${BIN}" "${SNAP}" "${TMP}/at_o" --grid 32 --periodic --input-format 105 --mpc-unit 1 --field density \
            --partition 2 2 2 --max-concurrent 2 --auto-tune-report "$@" 2>/dev/null \
            | sed -n 's/^AUTO-TUNE-REPORT .*predicted_gb=\([0-9.]*\) .*/\1/p'
    }
    o0=$(pred_o); o1=$(pred_o --parallel-triangulation)
    check_ok "O the parallel insert raises the predicted peak (${o0:-none} -> ${o1:-none} GB)" \
          "$(awk -v a="${o0:-0}" -v b="${o1:-0}" 'BEGIN{print (a > 0 && b > a) ? 1 : 0}')"
    if awk -v a="${o0:-0}" -v b="${o1:-0}" 'BEGIN{exit !(a > 0 && b > a)}'; then
        # O2: LAMINA_TRIANGULATION_THREADS is the insert's own switch (triangulation.cpp): a count forces the parallel
        # insert at any size, and 1 keeps it sequential beside '--parallel-triangulation'; the plan books what runs
        o2=$(LAMINA_TRIANGULATION_THREADS=2 pred_o); o3=$(LAMINA_TRIANGULATION_THREADS=1 pred_o --parallel-triangulation)
        check_ok "O2 LAMINA_TRIANGULATION_THREADS=2 books the forced insert's copies (${o2:-none} = ${o1} GB), =1 beside --parallel-triangulation none (${o3:-none} = ${o0} GB)" \
              "$([ "${o2}" = "${o1}" ] && [ "${o3}" = "${o0}" ] && echo 1 || echo 0)"
        # O3: the split search's own count books the copies too. The concurrency left to the tuner (grid 256, planned
        # for memory: LAMINA_AUTO_MINN=1000)
        rep_o() {  # prints 'mc over_budget predicted_gb'
            env LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP}" "${TMP}/at_o" --grid 256 --periodic --input-format 105 \
                --mpc-unit 1 --field density --partition 2 2 2 --auto-tune-report "$@" 2>/dev/null \
                | sed -n 's/^AUTO-TUNE-REPORT .* mc=\([0-9]*\) predicted_gb=\([0-9.]*\) .*over_budget=\([01]\)$/\1 \3 \2/p'
        }
        read -r _ _ s1 <<< "$(rep_o --max-concurrent 1)"
        read -r _ _ s2 <<< "$(rep_o --max-concurrent 2)"
        read -r _ _ f2 <<< "$(rep_o --max-concurrent 2 --parallel-triangulation)"
        # A = a lane, T = its copies; the budget is 2 lanes + x beside the grids and particles, x = min(A, 2 T)/2
        ob=$(awk -v a="${s1:-0}" -v b="${s2:-0}" -v f="${f2:-0}" 'BEGIN{A = b - a; T = (f - b)/2; x = (A < 2*T ? A : 2*T)/2;
            if (a > 0 && x > 0.02 && A + x - T > 0.03) printf "%.3f", b + x}')
        if [ -n "${ob}" ]; then
            read -r om oo _ <<< "$(LAMINA_MEM_BUDGET_GB="${ob}" rep_o --parallel-triangulation)"
            check_ok "O3 a budget of ${ob} GB (2 in flight fit without the insert's copies, 1 with them): ${om:-none} in flight, over_budget=${oo:-none}" \
                  "$([ "${om:-}" = 1 ] && [ "${oo:-}" = 0 ] && echo 1 || echo 0)"
        else
            check_ok "O3 the budget between the two bookings (not formed from ${s1:-none}, ${s2:-none}, ${f2:-none} GB)" 0
        fi
        # O4: ... and at one partition in flight: the split left to the tuner on one thread (OMP_NUM_THREADS=1, so one
        # in flight at every split, and the search stops at the first split that has it).
        SNAP_O4="${TMP}/at_o4_pancake128.hdf5"
        "${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_O4}" --n 128 --box "${BOX}" --amplitude-factor 1.8 \
            >/dev/null
        rep_o4() {  # prints 'partition mc over_budget predicted_gb'
            env OMP_NUM_THREADS=1 LAMINA_RAM_GB=64 LAMINA_AUTO_MINN=1000 "${BIN}" "${SNAP_O4}" "${TMP}/at_o" --grid 256 --periodic \
                --input-format 105 --mpc-unit 1 --field density --auto-tune-report "$@" 2>/dev/null \
                | sed -n 's/^AUTO-TUNE-REPORT partition=\([0-9]*\) mc=\([0-9]*\) predicted_gb=\([0-9.]*\) .*over_budget=\([01]\)$/\1 \2 \4 \3/p'
        }
        read -r _ _ _ u2 <<< "$(rep_o4 --partition 2 2 2 --max-concurrent 1)"
        read -r _ _ _ c2 <<< "$(rep_o4 --partition 2 2 2 --max-concurrent 1 --parallel-triangulation)"
        read -r _ _ _ c3 <<< "$(rep_o4 --partition 3 3 3 --max-concurrent 1 --parallel-triangulation)"
        # the budget half way between one 2^3 partition without and with the copies, above one 3^3 one with them
        b4=$(awk -v a="${u2:-0}" -v b="${c2:-0}" -v c="${c3:-0}" 'BEGIN{x = (b - a)/2;
            if (a > 0 && c > 0 && x > 0.02 && a + x - c > 0.02) printf "%.3f", a + x}')
        if [ -n "${b4}" ]; then
            read -r op om oo _ <<< "$(LAMINA_MEM_BUDGET_GB="${b4}" rep_o4 --parallel-triangulation)"
            check_ok "O4 a budget of ${b4} GB (one 2^3 partition ${u2} GB, with the insert's copies ${c2} GB; one 3^3 with them ${c3} GB): --partition ${op:-none}, ${om:-none} in flight, over_budget=${oo:-none}" \
                  "$([ "${op:-0}" -ge 3 ] 2>/dev/null && [ "${om:-}" = 1 ] && [ "${oo:-}" = 0 ] && echo 1 || echo 0)"
        else
            check_ok "O4 the budget between the two bookings (not formed from ${u2:-none}, ${c2:-none}, ${c3:-none} GB)" 0
        fi
        rm -f "${SNAP_O4}"
    else
        echo "   SKIP  O2, O3, O4 (the forced insert books nothing here: fewer than 4 threads)"
    fi
else
    echo "   SKIP  O (no TBB in this build)"
fi

# ---------- (P) the default Lagrangian padding is what the tuner models ----------
# A hand-set 4^3 split of the 64^3 set (report path, runs nothing)
echo ">> P: the tuner models the default '--ps-lagrangian-padding 8'"
pred_p() {
    env LAMINA_RAM_GB=64 "${BIN}" "${SNAP}" "${TMP}/at_p" --grid 32 --periodic --input-format 105 --mpc-unit 1 --field density \
        --partition 4 4 4 --max-concurrent 4 --auto-tune-report "$@" 2>/dev/null \
        | sed -n 's/^AUTO-TUNE-REPORT .*predicted_gb=\([0-9.]*\) .*/\1/p'
}
pd=$(pred_p); p8=$(pred_p --ps-lagrangian-padding 8); p0=$(pred_p --ps-lagrangian-padding 0)
check_ok "P the default predicts like '--ps-lagrangian-padding 8' (${pd:-none} = ${p8:-none} GB), not like 0 (${p0:-none} GB)" \
      "$(awk -v d="${pd:-x}" -v e="${p8:-y}" -v z="${p0:-x}" 'BEGIN{print (d != "x" && d == e && d != z) ? 1 : 0}')"

# ---------- (R) standard DTFE --region: the tuner plans the region, not the snapshot ----------
# A '--region'/'--region-mpc' run triangulates only the region plus its padding.
echo ">> R: standard DTFE --region plans the region's particles (${DTFE_BIN})"
if [ -x "${DTFE_BIN}" ]; then
    # (every R run names '--padding 5', the binary's padding when these plans were set; its default is 15 since, whose
    # shell around the 10 x 10 x 2 Mpc region holds many times the particles of the one at 5)
    std_r() {  # $1 = log, rest = extra args (report mode: nothing is written)
        local log="$1"; shift
        env LAMINA_RAM_GB=0.2 "${DTFE_BIN}" "${SNAP}" "${TMP}/at_r" --grid 16 16 1 --periodic --input-format 105 --mpc-unit 1 \
            --padding 5 --field density_a --auto-tune-report "$@" > "${log}" 2>&1 || true
    }
    std_r "${TMP}/at_r_box.log"
    std_r "${TMP}/at_r_reg.log" --region-mpc 40 50 40 50 49 51
    std_r "${TMP}/at_r_all.log" --region 0 1 0 1 0 1
    agrep "R control: the whole box needs a split on this simulated machine" \
          "AUTO-TUNE: .* -> --partition [2-6] [2-6] [2-6]" "${TMP}/at_r_box.log"
    r_reg="$(grep -o 'AUTO-TUNE: .*' "${TMP}/at_r_reg.log" || true)"
    check_ok "R a 10x10x2 Mpc region keeps one domain and every thread (no AUTO-TUNE line; got: '${r_reg}')" \
          "$([ -z "${r_reg}" ] && grep -q 'AUTO-TUNE-REPORT' "${TMP}/at_r_reg.log" && echo 1 || echo 0)"
    r_box="$(grep -o 'AUTO-TUNE: .*' "${TMP}/at_r_box.log" || true)"
    r_all="$(grep -o 'AUTO-TUNE: .*' "${TMP}/at_r_all.log" || true)"
    check_ok "R a region that is the whole box plans exactly like the box" \
          "$([ -n "${r_box}" ] && [ "${r_box}" = "${r_all}" ] && echo 1 || echo 0)"
    run_r() {  # $1 = output root, rest = extra args: a real (CPU) region run on the same simulated machine
        local out="$1"; shift
        env LAMINA_RAM_GB=0.2 "${DTFE_BIN}" "${SNAP}" "${out}" --grid 32 32 4 --periodic --input-format 105 --mpc-unit 1 \
            --padding 5 --field density_a velocity_a --region-mpc 30 60 30 60 45 50 "$@" > "${out}.log" 2>&1 || true
    }
    run_r "${TMP}/at_r_auto"
    run_r "${TMP}/at_r_p1" --partition 1 1 1
    check_ok "R a real region run left to the tuner == the same run with '--partition 1 1 1', byte for byte" \
          "$([ -s "${TMP}/at_r_auto.a_den" ] && cmp -s "${TMP}/at_r_auto.a_den" "${TMP}/at_r_p1.a_den" \
             && cmp -s "${TMP}/at_r_auto.a_vel" "${TMP}/at_r_p1.a_vel" && ! grep -q 'AUTO-TUNE:' "${TMP}/at_r_p1.log" \
             && echo 1 || echo 0)"
    rm -f "${TMP}"/at_r*
else
    echo "   SKIP  R (${DTFE_BIN} is not built)"
fi

# The debug switch LAMINA_MASS_AUDIT (the binary reads empty and 0/false/no/off as unset) changes what a plan books
# and what a run may do: set, the run keeps the plan's partitions in flight (Y: those sums follow the thread order)
SW_SET=""
case "$(printf '%s' "${LAMINA_MASS_AUDIT:-0}" | tr '[:upper:]' '[:lower:]')" in
    0|false|no|off) ;;
    *) SW_SET=LAMINA_MASS_AUDIT ;;
esac

# ---------- (S) one domain.
echo ">> S: one domain (the 768^3 report; a real 256^3 run)"
SNAP_W="${TMP}/at_input_waves.hdf5"
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_W}" --n 64 --crossed-waves >/dev/null
env OMP_NUM_THREADS=10 LAMINA_RAM_GB=64 "${BIN}" "${SNAP_W}" "${TMP}/at_s1" --grid 768 --periodic --input-format 105 --mpc-unit 1 \
    --subsamples 1 --field density_a velocity_a --partition 1 1 1 --auto-tune-report > "${TMP}/at_s1.log" 2>&1
ps1=$(sed -n 's/^AUTO-TUNE-REPORT .*predicted_gb=\([0-9.]*\) .*/\1/p' "${TMP}/at_s1.log" | head -1)
if precision_double; then ms1=26.18; else ms1=24.49; fi
check_ok "S1 one domain at 768^3 predicts ${ps1:-none} GB: at least the measured ${ms1} GB, at most 15% above it" \
      "$(awk -v p="${ps1:-0}" -v m="${ms1}" 'BEGIN{print (p >= m && p <= 1.15*m) ? 1 : 0}')"
"${BIN}" "${SNAP_W}" "${TMP}/at_s2" --grid 256 --periodic --input-format 105 --mpc-unit 1 --verbose 2 \
    --subsamples 1 --field density_a velocity_a --partition 1 1 1 > "${TMP}/at_s2.log" 2>&1 || true
ms2=$("${PY}" - "${TMP}/at_s2.log" <<'PYEOF'
import re, sys
m = re.search(r"memory model\s*:\s*([\d.]+) GB predicted \(auto-tune\) vs ([\d.]+) GB measured", open(sys.argv[1]).read())
print(f"{m.group(1)} {m.group(2)}" if m else "none none")
PYEOF
)
check_ok "S2 a real one-domain 256^3 run stays under its prediction (predicted / measured GB: ${ms2})" \
      "$(echo "${ms2}" | awk '$1 != "none" && $1 >= $2 {ok=1} END{print ok ? 1 : 0}')"
rm -f "${SNAP_W}" "${TMP}"/at_s1* "${TMP}"/at_s2.*[a-z]

# ---------- (W) --grid-window: the window's grids ----------
# Under --grid-window every partition deposits into the whole window.
echo ">> W: --grid-window books the whole window, its deposit's grids once"
run_w() {  # $1 = log; the rest = extra flags
    local log="$1"; shift
    "${BIN}" "${SNAP}" "${TMP}/at_w" --grid 2048 --periodic --input-format 105 --mpc-unit 1 --verbose 2 --field density_a \
        --ps-vertex-mass --exact --partition 2 2 2 --max-concurrent 1 \
        --grid-window 0 "${BOX}" 0 "${BOX}" "$(awk -v b="${BOX}" 'BEGIN{print b/2}')" "$(awk -v b="${BOX}" 'BEGIN{print b/2 + 1e-4}')" \
        "$@" > "${log}" 2>&1 || true
}
run_w "${TMP}/at_w.log"
mw=$("${PY}" - "${TMP}/at_w.log" <<'PYEOF'
import os, re, sys
m = re.search(r"memory model\s*:\s*([\d.]+) GB predicted \(auto-tune\) vs ([\d.]+) GB measured", open(sys.argv[1]).read())
threads = int(os.environ.get("OMP_NUM_THREADS", "").split(",")[0] or os.cpu_count())
print(f"{m.group(1)} {m.group(2)} {1.5 * float(m.group(2)) + threads * 20 / 1024:.2f}" if m else "none none none")
PYEOF
)
# (20 MB a thread are booked for the deposit's own blocks; macOS gives them back sooner, and counts 4 MB)
check_ok "W a window+exact run's prediction covers its peak (predicted / measured / most GB: ${mw}; at most 1.5x and 20 MB a thread)" \
      "$(echo "${mw}" | awk '$1 != "none" && $1 >= $2 && $1 <= $3 {ok=1} END{print ok ? 1 : 0}')"
rm -f "${TMP}"/at_w*

# ---------- (Y) dynamic concurrency: more partitions in flight when the memory holds them, same grids ----------
echo ">> Y: dynamic concurrency (LAMINA_TEST_PLAN_MC=1: a plan of one partition at a time)"
if precision_double; then
    echo "   SKIP  Y (the double build keeps the plan's concurrency: the single pass's Y6 checks it)"
else
SNAP_Y="${TMP}/at_y.hdf5"
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_Y}" --n 48 --box 100 --amplitude-factor 1.8 >/dev/null
Y_ARGS=(--input-format 105 --mpc-unit 1 --periodic --grid 96 --field density_a velocity_a divergence_a --subsamples 3
        --partition 3 3 3 --verbose 2)
run_y() {  # $1 = tag, then 'VAR=value' assignments, then '--' and extra options
    local tag="$1"; shift
    local envs=()
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
    [ $# -gt 0 ] && shift
    env LAMINA_RAM_GB=64 ${envs[@]+"${envs[@]}"} "${BIN}" "${SNAP_Y}" "${TMP}/at_y_${tag}" "${Y_ARGS[@]}" "$@" \
        > "${TMP}/at_y_${tag}.log" 2>&1 || true
}
y_same() { cmp -s "${TMP}/at_y_ref.a_den" "${TMP}/at_y_$1.a_den" && cmp -s "${TMP}/at_y_ref.a_vel" "${TMP}/at_y_$1.a_vel" \
           && cmp -s "${TMP}/at_y_ref.a_velDiv" "${TMP}/at_y_$1.a_velDiv"; }
y_most() { sed -n 's/.*dynamic concurrency: at most \([0-9]*\) partitions in flight.*/\1/p' "${TMP}/at_y_$1.log" | tail -1; }
run_y ref -- --max-concurrent 1
run_y dyn LAMINA_TEST_PLAN_MC=1 LAMINA_FREE_GB=1000 --
m=$(y_most dyn)
if [ -n "${SW_SET}" ]; then   # those sums follow the thread order, so the run keeps the plan's count (DTFE.cpp orderFree)
    check_ok "Y1 with ${SW_SET} set the run keeps the plan's one partition at a time, the grids of '--max-concurrent 1'" \
          "$(grep -q "building up to 1 partition.*dynamic concurrency not started: the double build" "${TMP}/at_y_dyn.log" \
             && [ -z "${m}" ] && y_same dyn && echo 1 || echo 0)"
else
check_ok "Y1 a plan of one partition at a time with the memory for more: up to ${m:-?} in flight, the grids of '--max-concurrent 1'" \
      "$([ -n "${m}" ] && [ "${m}" -gt 1 ] && y_same dyn && echo 1 || echo 0)"
fi
run_y low LAMINA_TEST_PLAN_MC=1 LAMINA_FREE_GB=4.02 --
check_ok "Y2 free memory for no second partition (4.02 GB less the 4 GB headroom): the plan's 1, same grids" \
      "$(grep -q "building up to 1 partition" "${TMP}/at_y_low.log" && [ -z "$(y_most low)" ] && y_same low && echo 1 || echo 0)"
run_y user LAMINA_FREE_GB=1000 -- --max-concurrent 1
check_ok "Y3 a user's --max-concurrent keeps its one partition at a time with the memory for more, same grids" \
      "$(grep -q "building up to 1 partition.*(--max-concurrent)" "${TMP}/at_y_user.log" && [ -z "$(y_most user)" ] \
         && y_same user && echo 1 || echo 0)"
# a binding limit: all threads reach the gate at once, and it admits only as far as the free memory goes.
if [ -n "${SW_SET}" ]; then
    echo "   SKIP  Y5 (${SW_SET} is set: the run keeps the plan's count, Y1)"
else
run_y room LAMINA_TEST_PLAN_MC=1 LAMINA_FREE_GB=4.2 --
m=$(y_most room)
check_ok "Y5 room for about five partitions: ${m:-?} in flight at most (2..6, not every thread at once), the same grids" \
      "$([ -n "${m}" ] && [ "${m}" -ge 2 ] && [ "${m}" -le 6 ] && y_same room && echo 1 || echo 0)"
fi
# the double build sums per-thread copies in thread order: its grids would follow the count, so it keeps the plan's
if [ -x "${PS_BIN_DOUBLE:-./PS-DTFE-double}" ]; then
    env LAMINA_RAM_GB=64 LAMINA_TEST_PLAN_MC=1 LAMINA_FREE_GB=1000 "${PS_BIN_DOUBLE:-./PS-DTFE-double}" "${SNAP_Y}" "${TMP}/at_y_dbl" \
        "${Y_ARGS[@]}" > "${TMP}/at_y_dbl.log" 2>&1 || true
    agrep "Y6 the double build keeps the plan's one partition at a time (its sums follow the thread order)" \
          "building up to 1 partition.*dynamic concurrency not started: the double build" "${TMP}/at_y_dbl.log"
else
    echo "   SKIP  Y6 (no double build)"
fi
run_y kill LAMINA_TEST_PLAN_MC=1 LAMINA_FREE_GB=1000 LAMINA_TEST_EXIT_AFTER_PARTITIONS=3 --
run_y kill LAMINA_TEST_PLAN_MC=1 LAMINA_FREE_GB=1000 -- --resume
check_ok "Y4 a dynamic run killed after 3 partitions and resumed: the same grids" \
      "$(grep -q -- "--resume: 3 of 27 partitions" "${TMP}/at_y_kill.log" && y_same kill && echo 1 || echo 0)"
rm -rf "${SNAP_Y}" "${TMP}"/at_y_*
fi

# ---------- (X) the partition sub-grid the plan books >= the largest the run allocates ----------
echo ">> X: the booked partition sub-grid against the run's own (LAMINA_AUTO_TUNE_DEBUG)"
SNAP_XC="${TMP}/at_x_clump.hdf5"; SNAP_XW="${TMP}/at_x_waves.hdf5"; SNAP_XP="${TMP}/at_x_pancake.hdf5"
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_XC}" --n 32 --box 100 --margin-frac 0.3 >/dev/null
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_XW}" --n 32 --box 100 --amplitude-factor 2.5 --crossed-waves >/dev/null
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP_XP}" --n 48 --box 100 --amplitude-factor 1.8 >/dev/null
run_x() {  # $1 = label, $2 = snapshot, rest = options: the booked sub-grid covers the largest real one
    local label="$1" snap="$2"; shift 2
    LAMINA_AUTO_TUNE_DEBUG=1 "${BIN}" "${snap}" "${TMP}/at_x" --input-format 105 --mpc-unit 1 --field density_a --subsamples 3 \
        --grid 64 "$@" \
        > "${TMP}/at_x.log" 2>&1 || true
    local r
    r="$("${PY}" - "${TMP}/at_x.log" <<'PYEOF'
import re, sys
t = open(sys.argv[1], errors="replace").read()
b = re.findall(r"booked sub-grid: (\d+) cells", t)
a = [int(x) for x in re.findall(r"AUTO-TUNE-DEBUG sub-grid:.*= (\d+) cells", t)]
print(f"{int(b[-1])} {max(a)}" if b and a else "none none")
PYEOF
)"
    local booked="${r% *}" real="${r#* }"
    echo "   .... ${label}: booked ${booked}, largest real ${real}"
    check_ok "X ${label}: the booked sub-grid covers the largest real one" \
          "$([ "${booked}" != none ] && [ "${booked}" -ge "${real}" ] && echo 1 || echo 0)"
    rm -f "${TMP}"/at_x.a_* "${TMP}"/at_x.den* "${TMP}"/at_x.*streams*
}
run_x "one domain, non-periodic clump" "${SNAP_XC}" --partition 1 1 1
run_x "2^3, non-periodic clump" "${SNAP_XC}" --partition 2 2 2
run_x "2^3, crossed waves, --ps-lagrangian-padding 0" "${SNAP_XW}" --periodic --ps-lagrangian-padding 0 --partition 2 2 2
run_x "3^3, crossed waves, --ps-lagrangian-padding 0" "${SNAP_XW}" --periodic --ps-lagrangian-padding 0 --partition 3 3 3
run_x "2^3, crossed waves" "${SNAP_XW}" --periodic --partition 2 2 2
run_x "1 2 2, pancake" "${SNAP_XP}" --periodic --partition 1 2 2
run_x "2 3 4, pancake" "${SNAP_XP}" --periodic --partition 2 3 4
run_x "4 1 1, pancake" "${SNAP_XP}" --periodic --partition 4 1 1
rm -f "${SNAP_XC}" "${SNAP_XW}" "${SNAP_XP}" "${TMP}"/at_x*

# ---------- (T) the face gradient's default is what the plan books ----------
echo ">> T: the face gradient's default is what the plan books"
run_t() {  # $1 = log, rest = options
    local log="$1"; shift
    env LAMINA_RAM_GB=64 LAMINA_FREE_GB=1000 "${BIN}" "${SNAP}" "${TMP}/at_t" --grid 256 \
        --field density_a velocity_a gradient_a divergence_a --input-format 105 --mpc-unit 1 \
        --verbose 2 --periodic --partition 2 2 2 --max-concurrent 2 --auto-tune-report "$@" > "${log}" 2>&1 || true
}
t_line() { grep -m1 '^AUTO-TUNE-REPORT ' "$1" || true; }
t_gb() { t_line "$1" | sed -n 's/.* predicted_gb=\([0-9.]*\) .*/\1/p'; }
run_t "${TMP}/at_t_d.log" --exact
run_t "${TMP}/at_t_f.log" --exact --face-gradient
run_t "${TMP}/at_t_p.log" --exact --per-tet-gradient
run_t "${TMP}/at_t_sd.log" --sampled --subsamples 3
run_t "${TMP}/at_t_sp.log" --sampled --subsamples 3 --per-tet-gradient
t_def=f
if grep -qF "is not PS-DTFE's default" "${TMP}/at_t_d.log"; then t_def=p; fi   # the default the header names
t_dl="$(t_line "${TMP}/at_t_d.log")"; t_rl="$(t_line "${TMP}/at_t_${t_def}.log")"
check_ok "T1 a qualifying run without a flag plans as its default route (${t_def}: the run with that route's flag)" \
      "$([ -n "${t_dl}" ] && [ "${t_dl}" = "${t_rl}" ] && echo 1 || echo 0)"
t_fg="$(t_gb "${TMP}/at_t_f.log")"; t_pg="$(t_gb "${TMP}/at_t_p.log")"
check_ok "T2 the face sums are booked: --face-gradient ${t_fg} GB > --per-tet-gradient ${t_pg} GB" \
      "$(awk -v f="${t_fg}" -v p="${t_pg}" 'BEGIN{print (f != "" && p != "" && f + 0 > p + 0) ? 1 : 0}')"
t_sl="$(t_line "${TMP}/at_t_sd.log")"; t_ql="$(t_line "${TMP}/at_t_sp.log")"
check_ok "T3 a sampled run without a flag plans as --per-tet-gradient and names why in its header" \
      "$([ -n "${t_sl}" ] && [ "${t_sl}" = "${t_ql}" ] \
         && grep -qF "velocity gradient      : the stream average of each stream" "${TMP}/at_t_sd.log" \
         && echo 1 || echo 0)"
rm -f "${TMP}"/at_t*

# ---------- (AA) the memory split at a budget between two plans ----------
echo ">> AA: the memory split at a budget between two plans"
# The CPU exact deposit ('--exact' beats the suite's sampled pin) without the face sums (no gradient field),
# performance on 10 threads; LAMINA_AUTO_MINN=1000 makes the 64^3 set a large one, as in the tune set. No sample points:
AA_ARGS=(--grid 64 --input-format 105 --mpc-unit 1 --verbose 2 --periodic --auto-tune-report
         --field density_a velocity_a --exact --run-mode performance)
run_aa() {  # $1 = tag, $2 = LAMINA_RAM_GB, then the options: one report run
    local tag="$1" ram="$2"; shift 2
    env OMP_NUM_THREADS=10 LAMINA_RAM_GB="${ram}" LAMINA_AUTO_MINN=1000 \
        "${BIN}" "${SNAP}" "${TMP}/at_aa_${tag}" "${AA_ARGS[@]}" "$@" > "${TMP}/at_aa_${tag}.log" 2>&1 || true
}
aa_gb() { sed -n "s/^AUTO-TUNE-REPORT .* predicted_gb=\([0-9.]*\) .*/\1/p" "${TMP}/at_aa_$1.log" | head -1; }
if precision_double; then
    echo "   SKIP  AA (the double build)"
elif [ -n "${SW_SET}" ]; then
    echo "   SKIP  AA (${SW_SET} is set: it changes what a plan books)"
else
    run_aa q24 64 --partition 2 2 2 --max-concurrent 4
    run_aa q28 64 --partition 2 2 2 --max-concurrent 8
    run_aa q310 64 --partition 3 3 3 --max-concurrent 10
    q24="$(aa_gb q24)"; q28="$(aa_gb q28)"; q310="$(aa_gb q310)"
    ur="$(awk -v a="${q24:-0}" -v b="${q28:-0}" -v c="${q310:-0}" 'BEGIN{m = (a > c ? a : c);
        if (a > 0 && c > 0 && b - m >= 0.1) printf "%.4f", (m + b) / 2 / 0.6}')"
    if [ -n "${ur}" ]; then
        ubud="$(awk -v r="${ur}" 'BEGIN{printf "%.2f", 0.6*r}')"
        run_aa m "${ur}"
        check_ok "AA a budget of ${ubud} GB (2^3 x 4: ${q24} GB, 3^3 x 10: ${q310} GB, 2^3 x 8: ${q28} GB): the plan is 3^3 x 10 in flight within it, not 2^3 with fewer" \
              "$(grep -Eq '^AUTO-TUNE-REPORT partition=3 mc=10 .*over_budget=0$' "${TMP}/at_aa_m.log" && echo 1 || echo 0)"
    else
        check_ok "AA a budget between two plans: 2^3 x 4 and 3^3 x 10 (${q24:-?} / ${q310:-?} GB) at least 0.1 GB below 2^3 x 8 (${q28:-?} GB)" 0
    fi
fi
rm -f "${TMP}"/at_aa_*

echo "------------------------------------------------------------"
if [ "${FAILS}" -gt 0 ]; then
    echo "RESULT: FAIL (${FAILS} check(s))"
    exit 1
fi
echo "RESULT: PASS  (auto-tune refuses honestly when the grid cannot fit, tunes when it can,"
echo "               its predictions bound the measured peak, splits a small set only when that"
echo "               is faster, and it keeps to a 60%-of-RAM budget that also leaves room for"
echo "               what other programs use)"
echo "============================================================"
