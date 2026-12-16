#!/usr/bin/env bash
# Every PS-DTFE grid is an exact, order-independent fixed-point sum; this checks byte identity of the moment grids on 32^3 crossed waves.
#   F1  two --gpu runs with different PS_GPU_CHUNK are byte-identical (GPU builds)
#   F2  CPU deposit on 1 thread, 6 in copy mode and 6 in slab mode are byte-identical (single build only)
# Usage: tests/ps_fixed_moments_check.sh [--no-build]   (--no-build is accepted and ignored)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
precision_require "${PS_BIN}"
[ -x "${PS_BIN}" ] || { echo "FAIL: ${PS_BIN} is not built"; exit 1; }
OBJ="$PS_OBJ"
GPU=0                                                     # any one GPU backend stamp will do (gpu_mass_check.sh)
if [ -d "$OBJ" ] && [ ! -f "$OBJ/.gpu_mode_off" ]; then
    [ -n "$(gpu_backend_of "$OBJ")" ] && GPU=1
fi
TMP="${LAMINA_TEST_TMP}/ps_fixed_moments_check"
mkdir -p "$TMP"
SNAP="$TMP/waves32.hdf5"
[ -f "$SNAP" ] || "$PY" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "$SNAP" --n 32 --box 100 --amplitude-factor 1.8 \
    --jitter-frac 0.02 --seed 7 --crossed-waves >/dev/null || { echo "FAIL data gen"; exit 1; }
# run <out> <command...>: a non-zero exit fails the suite; a GPU run (GPUOK=1) must not fall back to the CPU
run() { local out="$1"; shift; "$@" > "$out.log" 2>&1 || { echo "FAIL: $(basename "$out") (see $out.log)"; exit 1; }
        if [ "${GPUOK:-0}" = "1" ] && grep -q "using the CPU deposit\|deposit unavailable\|ran on the CPU instead" "$out.log"; then
            echo "FAIL: $(basename "$out") fell back to the CPU (see $out.log)"; exit 1; fi; return 0; }
C=(--grid 32 --periodic --input-format 105 --mpc-unit 1 --verbose 2 --field density_a velocity_a dispersion_a gradient_a
   --subsamples 2)
VARIANTS="samp ex hr"
opts() { case "$1" in samp) ;; ex) echo --exact --per-tet-gradient ;;
         hr) echo --ps-halo-release 50 ;; esac; }

echo "============================================================"
echo " PS-DTFE exact moment grids (${PS_BIN}; GPU: $([ $GPU = 1 ] && echo yes || echo 'no GPU build: F1 SKIP'))"
echo "============================================================"
t0=$SECONDS
unset PS_GPU_CHUNK
for v in $VARIANTS; do
    # shellcheck disable=SC2046
    O=($(opts "$v"))
    echo ">> $v: ${O[*]+${O[*]}} ($v)"
    if [ "$GPU" = 1 ]; then
        GPUOK=1 run "$TMP/g1_$v" env PS_GPU_CHUNK=2000 "${PS_BIN}" "$SNAP" "$TMP/g1_$v" "${C[@]}" ${O[@]+"${O[@]}"} --gpu
        GPUOK=1 run "$TMP/g2_$v" env PS_GPU_CHUNK=25000 "${PS_BIN}" "$SNAP" "$TMP/g2_$v" "${C[@]}" ${O[@]+"${O[@]}"} --gpu
    fi
    run "$TMP/c1_$v" env LAMINA_DEPOSIT_THREADS=1 "${PS_BIN}" "$SNAP" "$TMP/c1_$v" "${C[@]}" ${O[@]+"${O[@]}"}
    if ! precision_double; then
        run "$TMP/c6_$v" env LAMINA_DEPOSIT_THREADS=6 LAMINA_DEPOSIT_SLABS=0 "${PS_BIN}" "$SNAP" "$TMP/c6_$v" "${C[@]}" ${O[@]+"${O[@]}"}
        run "$TMP/s6_$v" env LAMINA_DEPOSIT_THREADS=6 LAMINA_DEPOSIT_SLABS=1 "${PS_BIN}" "$SNAP" "$TMP/s6_$v" "${C[@]}" ${O[@]+"${O[@]}"}
    fi
done
P=(--partition 2 2 2 --max-concurrent 1)
echo ">> F4: --partition 2 2 2 --max-concurrent 1"
if [ "$GPU" = 1 ]; then
    GPUOK=1 run "$TMP/pg1" env PS_GPU_CHUNK=2000 "${PS_BIN}" "$SNAP" "$TMP/pg1" "${C[@]}" "${P[@]}" --gpu
    GPUOK=1 run "$TMP/pg2" "${PS_BIN}" "$SNAP" "$TMP/pg2" "${C[@]}" "${P[@]}" --gpu
fi
if ! precision_double; then
    run "$TMP/pc1" env LAMINA_DEPOSIT_THREADS=1 "${PS_BIN}" "$SNAP" "$TMP/pc1" "${C[@]}" "${P[@]}"
    run "$TMP/pc6" env LAMINA_DEPOSIT_THREADS=6 LAMINA_DEPOSIT_SLABS=0 "${PS_BIN}" "$SNAP" "$TMP/pc6" "${C[@]}" "${P[@]}"
fi
N5=0
if ! precision_double; then
    N5=1
    echo ">> F5: the non-finite guard (LAMINA_TEST_NAN_SHARE=50: about one tetrahedron in 50 with a NaN mass)"
    run "$TMP/n_cpu" env LAMINA_TEST_NAN_SHARE=50 "${PS_BIN}" "$SNAP" "$TMP/n_cpu" "${C[@]}"
    if [ "$GPU" = 1 ]; then
        GPUOK=1 run "$TMP/n_gpu" env LAMINA_TEST_NAN_SHARE=50 "${PS_BIN}" "$SNAP" "$TMP/n_gpu" "${C[@]}" --gpu
    fi
fi
F6=0
if ! precision_double; then
    F6=1
    echo ">> F6: the bound walk's sums (LAMINA_TEST_FX_BOUNDS=1) at 1, 3 and 6 threads, exact with the face sums"
    FW=(--exact --face-gradient)
    WIN=(--grid-window 0.01 99.99 0.01 99.99 50.1 53.0)
    for t in 1 3 6; do
        run "$TMP/w$t" env LAMINA_DEPOSIT_THREADS=$t LAMINA_DEPOSIT_SLABS=0 LAMINA_TEST_FX_BOUNDS=1 \
            "${PS_BIN}" "$SNAP" "$TMP/w$t" "${C[@]}" "${FW[@]}"
    done
    for t in 1 6; do
        run "$TMP/ww$t" env LAMINA_DEPOSIT_THREADS=$t LAMINA_DEPOSIT_SLABS=0 LAMINA_TEST_FX_BOUNDS=1 \
            "${PS_BIN}" "$SNAP" "$TMP/ww$t" "${C[@]}" "${FW[@]}" "${WIN[@]}"
    done
fi
D2=0
if ! precision_double && [ -x ./PS-DTFE-2d ]; then
    D2=1
    SNAP2="$TMP/pancake2d.hdf5"
    [ -f "$SNAP2" ] || "$PY" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "$SNAP2" --n 64 --dim 2 >/dev/null 2>&1 \
        || { echo "  (no 2D data generator option: the 2D check is skipped)"; D2=0; }
    if [ "$D2" = 1 ]; then
        echo ">> 2D: 1 vs 6 CPU threads"
        C2=(--grid 32 --periodic --input-format 105 --mpc-unit 1 --verbose 2 --field density_a velocity_a dispersion_a gradient_a --subsamples 2)
        run "$TMP/d2_1" env LAMINA_DEPOSIT_THREADS=1 ./PS-DTFE-2d "$SNAP2" "$TMP/d2_1" "${C2[@]}"
        run "$TMP/d2_6" env LAMINA_DEPOSIT_THREADS=6 LAMINA_DEPOSIT_SLABS=0 ./PS-DTFE-2d "$SNAP2" "$TMP/d2_6" "${C2[@]}"
    fi
fi

GPU="$GPU" D2="$D2" N5="$N5" F6="$F6" VARIANTS="$VARIANTS" "$PY" - "$TMP" <<'PYEOF'
import numpy as np, os, re, sys
from pathlib import Path
tmp = Path(sys.argv[1]); fails = 0
REAL = np.dtype(os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh
double = os.environ.get("LAMINA_TEST_PRECISION") == "double"
gpu = os.environ.get("GPU") == "1"
nchecks = 0
def check(tag, ok, msg):
    global fails, nchecks
    nchecks += 1
    fails += not ok
    print(f"  {'PASS' if ok else 'FAIL'} {tag} {msg}")
def grids(name):
    return sorted(p.name[len(name) + 1:] for p in tmp.glob(name + ".*")
                  if not p.name.endswith((".log", ".runlog", ".json", ".txt")))
def same(a, b, what, tag):
    ea, eb = grids(a), grids(b)
    if not ea or ea != eb:
        check(tag, False, f"{what}: outputs {ea} vs {eb}")
        return
    diff = [e for e in ea if (tmp / f"{a}.{e}").read_bytes() != (tmp / f"{b}.{e}").read_bytes()]
    check(tag, not diff, f"{what}: {len(ea)} grids byte-identical" + (f" -- DIFFER: {diff}" if diff else ""))
for v in os.environ["VARIANTS"].split():
    if gpu:
        same(f"g1_{v}", f"g2_{v}", f"{v}: two GPU runs (chunks 2000 / 25000)", "F1")
    if not double:
        same(f"c1_{v}", f"c6_{v}", f"{v}: CPU 1 thread vs 6 (copy mode)", "F2")
        same(f"c1_{v}", f"s6_{v}", f"{v}: CPU 1 thread vs 6 (slab mode)", "F2")
if gpu:
    same("pg1", "pg2", "--partition 2 2 2: two GPU runs", "F4")
if not double:
    same("pc1", "pc6", "--partition 2 2 2: CPU 1 thread vs 6", "F4")
if os.environ.get("D2") == "1":
    same("d2_1", "d2_6", "2D: CPU 1 thread vs 6 (copy mode)", "F2")
DROP = re.compile(r"(\d+) share\(s\) of the exact fixed-point sums were not finite.*?\((.*?)\)\.")
if os.environ.get("N5") == "1":
    for run in ["n_cpu"] + (["n_gpu"] if gpu else []):
        log = (tmp / f"{run}.log").read_text(errors="replace")
        m = DROP.findall(log)
        mass = re.search(r"mass \(density\) grid (\d+)", m[-1][1]) if m else None
        check("F5", len(m) == 1 and int(m[0][0]) > 0 and mass is not None and int(mass.group(1)) > 0,
              f"{run}: the run reports its dropped shares once, by grid: "
              + (f"{m[0][0]} ({m[0][1]})" if m else "NO such warning"))
        den = np.fromfile(tmp / f"{run}.a_den", dtype=REAL)
        check("F5", den.size > 0 and bool(np.isfinite(den).all()), f"{run}: '.a_den' finite everywhere ({den.size} cells)")
    clean = [r for r in (["c1_samp"] + (["g1_samp"] if gpu else [])) if DROP.search((tmp / f"{r}.log").read_text(errors="replace"))]
    check("F5", not clean, "runs without the hook report no dropped share" + (f" -- they do: {clean}" if clean else ""))
WALK = re.compile(r"^LAMINA_TEST_FX_BOUNDS: bound walk on (\d+) thread\(s\), (\d+ blocks; sums .*)$", re.M)
if os.environ.get("F6") == "1":
    for what, runs in (("whole box", ("w1", "w3", "w6")), ("--grid-window", ("ww1", "ww6"))):
        walks = {r: WALK.findall((tmp / f"{r}.log").read_text(errors="replace")) for r in runs}
        first = walks[runs[0]]
        check("F6", all(walks[r] for r in runs),
              f"{what}: every run prints its bound walks ({', '.join(f'{r} {len(walks[r])}' for r in runs)})")
        if not all(walks[r] for r in runs):
            continue
        teams = [int(t) for t, _ in walks[runs[-1]]]
        check("F6", min(teams) > 1, f"{what}: the {runs[-1]} walks run on teams of {teams} threads (more than one)")
        sums = {r: [s for _, s in walks[r]] for r in runs}
        diff = [r for r in runs[1:] if sums[r] != sums[runs[0]]]
        check("F6", not diff, f"{what}: the {len(first)} walk(s) give the same 13 sums, word for word, at "
              + ", ".join(r.lstrip("w") + " thread(s)" for r in runs) + (f" -- DIFFER: {diff}" if diff else ""))
        face = [float.fromhex(v) for v in first[0][1].split()[-3:]]
        check("F6", all(v > 0. for v in face), f"{what}: the face bounds are summed ({first[0][1].split()[-3:]})")
        same(runs[0], runs[-1], f"{what}: exact with the face sums, 1 thread vs {runs[-1].lstrip('w')}", "F6")
if not nchecks:   # the double build without a GPU: F1 and F4 need a GPU, the other checks the single build
    print("RESULT: PASS  (the runs completed; this build has no check of its own: the double build without a GPU)")
else:
    print("RESULT:", "PASS  (every grid of a pass is an exact sum: run- and thread-count independent)"
          if not fails else f"FAIL ({fails} check(s))")
sys.exit(1 if fails else 0)
PYEOF
rc=$?
echo "(${SECONDS}s since start; $((SECONDS - t0))s of runs and checks)"
exit $rc
