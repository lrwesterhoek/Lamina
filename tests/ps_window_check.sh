#!/bin/bash
# --grid-window: a window run equals the full run's window cells (sampled, exact, vertex mass, halo release, partitions, resume).
# Also the text formats, the launcher's zoom shape, the window's own fixed-point units (single build only) and the
# occupancy-map skip. Labels name each run.
# Usage: tests/ps_window_check.sh [--no-build]   (--no-build is accepted and ignored)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
precision_require "$PS_BIN"
[ -x "$PS_BIN" ] || { echo "FAIL: $PS_BIN is not built"; exit 1; }
OBJ_PS="$PS_OBJ"     # the build whose GPU mode counts
GPU=0; [ -d $OBJ_PS ] && [ ! -f $OBJ_PS/.gpu_mode_off ] && ls $OBJ_PS/.gpu_mode_* >/dev/null 2>&1 && GPU=1
TMP="${LAMINA_TEST_TMP}/window_check"
mkdir -p "$TMP"
SNAP="$TMP/waves.hdf5"
[ -f "$SNAP" ] || "$PY" tests/generate_ps_test_data.py --out "$SNAP" --n 32 --box 100 --seed 9 --crossed-waves >/dev/null || { echo "FAIL data gen"; exit 1; }
G=64
# --per-tet-gradient: this suite checks the deposit's window; the face sums' window is ps_face_gradient_check's P6/P9
BASE=(--periodic --mpc-unit 1 --field density velocity dispersion gradient --ps-caustics --max-concurrent 1
      --per-tet-gradient)
# window A: cells [8,24) x [40,52) x [30,31) (dx = 100/64 = 1.5625 Mpc); window B straddles the seam along x:
# cells [56,64)+[0,8), i.e. x in [87.5, 112.5) -- given as a box beyond the period, which the option wraps
WA=(--grid-window 12.5 37.5 62.5 81.25 46.875 48.4375)
WB=(--grid-window 87.5 112.5 62.5 81.25 46.875 48.4375)
run() { local out="$1"; shift; local t0=$SECONDS; "$@" > "$out.log" 2>&1 || { echo "FAIL: $* (see $out.log)"; exit 1; }; echo "   $(basename "$out"): $((SECONDS - t0)) s"; }
for mode in sampled exact; do
    EXTRA=(--subsamples 2); [ $mode = exact ] && EXTRA=(--exact --ps-tet-touch)   # (a whole-box run's .tetTouch is opt-in)
    echo ">> $mode deposit: full run, window, seam window, --partition 2 2 2 (full and window), vertex mass + volume weighted"
    run "$TMP/${mode}_full"     "$PS_BIN" "$SNAP" "$TMP/${mode}_full"     --grid $G "${BASE[@]}" "${EXTRA[@]}"
    run "$TMP/${mode}_win"      "$PS_BIN" "$SNAP" "$TMP/${mode}_win"      --grid $G "${BASE[@]}" "${EXTRA[@]}" "${WA[@]}"
    run "$TMP/${mode}_seam"     "$PS_BIN" "$SNAP" "$TMP/${mode}_seam"     --grid $G "${BASE[@]}" "${EXTRA[@]}" "${WB[@]}"
    run "$TMP/${mode}_fullpart" "$PS_BIN" "$SNAP" "$TMP/${mode}_fullpart" --grid $G "${BASE[@]}" "${EXTRA[@]}" --partition 2 2 2
    run "$TMP/${mode}_part"     "$PS_BIN" "$SNAP" "$TMP/${mode}_part"     --grid $G "${BASE[@]}" "${EXTRA[@]}" --partition 2 2 2 "${WA[@]}"
    run "$TMP/${mode}_fullvm"   "$PS_BIN" "$SNAP" "$TMP/${mode}_fullvm"   --grid $G "${BASE[@]}" "${EXTRA[@]}" --ps-vertex-mass
    run "$TMP/${mode}_winvm"    "$PS_BIN" "$SNAP" "$TMP/${mode}_winvm"    --grid $G "${BASE[@]}" "${EXTRA[@]}" --ps-vertex-mass "${WA[@]}"
    # --ps-halo-release with a window: a released tetrahedron deposits whole at its centroid cell,
    # which the window keeps or drops like any cell (D=2 releases plenty on these waves)
    run "$TMP/${mode}_fullhr"   "$PS_BIN" "$SNAP" "$TMP/${mode}_fullhr"   --grid $G "${BASE[@]}" "${EXTRA[@]}" --ps-halo-release 2
    run "$TMP/${mode}_winhr"    "$PS_BIN" "$SNAP" "$TMP/${mode}_winhr"    --grid $G "${BASE[@]}" "${EXTRA[@]}" --ps-halo-release 2 "${WA[@]}"
    nrel=$(sed $'s/\x1b\[[0-9;]*m//g' "$TMP/${mode}_winhr.log" | grep -o 'released [0-9]* halo-interior' | awk '{s+=$2} END {print s+0}')
    [ "$nrel" -gt 0 ] && echo "  PASS $mode: the halo-release window run released $nrel tetrahedra" \
        || { echo "  FAIL $mode: the halo-release window run released none (the pair is not exercised)"; exit 1; }
    if [ $GPU = 1 ]; then
        run "$TMP/${mode}_wingpu" "$PS_BIN" "$SNAP" "$TMP/${mode}_wingpu" --grid $G "${BASE[@]}" "${EXTRA[@]}" "${WA[@]}" --gpu
        grep -q "using the CPU deposit\|deposit unavailable" "$TMP/${mode}_wingpu.log" && { echo "FAIL: the GPU window run fell back to the CPU"; exit 1; }
        run "$TMP/${mode}_seamgpu" "$PS_BIN" "$SNAP" "$TMP/${mode}_seamgpu" --grid $G "${BASE[@]}" "${EXTRA[@]}" "${WB[@]}" --gpu
        run "$TMP/${mode}_winhrgpu" "$PS_BIN" "$SNAP" "$TMP/${mode}_winhrgpu" --grid $G "${BASE[@]}" "${EXTRA[@]}" --ps-halo-release 2 "${WA[@]}" --gpu
        # --ps-vertex-mass on the GPU computes the vertex degrees lazily for the window's tetrahedra:
        # the self-check compares every one with the full pass
        LAMINA_TEST_DEGREES=1 "$PS_BIN" "$SNAP" "$TMP/${mode}_degchk" --grid $G "${BASE[@]}" "${EXTRA[@]}" "${WA[@]}" \
            --gpu --ps-vertex-mass > "$TMP/${mode}_degchk.log" 2>&1 \
            || { echo "FAIL: the lazy-degree self-check failed (see $TMP/${mode}_degchk.log)"; exit 1; }
        nchk=$(grep -c "differ" "$TMP/${mode}_degchk.log"); nbad=$(grep "differ" "$TMP/${mode}_degchk.log" | grep -vc ", 0 differ")
        [ "$nchk" -ge 1 ] && [ "$nbad" = 0 ] && echo "  PASS $mode: the GPU window's lazy vertex degrees equal the full pass ($nchk checks)" \
            || { echo "  FAIL $mode: lazy vertex degrees ($nchk checks, $nbad differ)"; exit 1; }
    fi
done
echo ">> the text formats of a window run (112 with the grid index, 113 with the position): 4x5x20 cells, and across the box edge in x"
TEXT=(--periodic --mpc-unit 1 --field density_a --exact --grid 20)
run "$TMP/text_full" "$PS_BIN" "$SNAP" "$TMP/text_full" "${TEXT[@]}" --output-format 101
for f in 112 113; do
    run "$TMP/text_in_$f"   "$PS_BIN" "$SNAP" "$TMP/text_in_$f"   "${TEXT[@]}" --output-format $f --grid-window 20 40 50 75 0 100
    run "$TMP/text_seam_$f" "$PS_BIN" "$SNAP" "$TMP/text_seam_$f" "${TEXT[@]}" --output-format $f --grid-window 90 110 50 75 0 100
done
"$PY" - "$TMP" <<'PYEOF3' || exit 1
import numpy as np, sys
import os as _os; REAL = np.dtype(_os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh
t, bad = sys.argv[1], 0
full = np.fromfile(f"{t}/text_full.a_den", REAL).reshape(20, 20, 20)
for w, lo in (("in", 4), ("seam", 18)):
    n = np.stack(np.meshgrid(np.arange(4), np.arange(5), np.arange(20), indexing="ij"), -1).reshape(-1, 3)      # counted from the window's first cell
    at = n + [lo, 10, 0]
    want = full[at[:, 0] % 20, at[:, 1], at[:, 2]]
    for f, x in (("112", n), ("113", 5. * (at + 0.5))):
        a = np.loadtxt(f"{t}/text_{w}_{f}.a_den")
        ok = a.shape == (400, 4) and np.abs(a[:, :3] - x).max() < 1e-3 and np.abs(a[:, 3] / want - 1.).max() < 1e-4
        print(f"  {'PASS' if ok else 'FAIL'} format {f}, window '{w}': {len(a)} rows that name their own cells, the first {a[0, :3]} (to be {x[0]})")
        bad += not ok
sys.exit(1 if bad else 0)
PYEOF3
echo ">> a window run split 2x2x2 (--max-concurrent 2, two threads, exact deposit): killed after 2 partitions, resumed"
# its own options ('--max-concurrent 2' in place of BASE's 1); a stale checkpoint or output of an earlier pass of the
# suite would stand in for this one's, so they go first
RW=(--input-format 105 --mpc-unit 1 --periodic --grid $G --partition 2 2 2 --max-concurrent 2 --exact "${WA[@]}"
    --field density_a velocity_a)
rm -rf "$TMP"/winres_ref.* "$TMP"/winres.*
run "$TMP/winres_ref" env OMP_NUM_THREADS=2 "$PS_BIN" "$SNAP" "$TMP/winres_ref" "${RW[@]}"
# (the shell's own 'Killed: 9' line is not output)
{ env OMP_NUM_THREADS=2 LAMINA_TEST_EXIT_AFTER_PARTITIONS=2 "$PS_BIN" "$SNAP" "$TMP/winres" "${RW[@]}" \
    > "$TMP/winres_killed.log" 2>&1; } 2>/dev/null
rk=$?
nk="$(merged_count "$TMP/winres.runlog.checkpoint" 2>/dev/null)"
[ "$rk" = 137 ] && [ "${nk:-0}" = 2 ] && [ ! -e "$TMP/winres.a_den" ] \
    && echo "  PASS the window run killed after 2 partitions (exit $rk) left a checkpoint of 2 of 8 and no output" \
    || { echo "  FAIL the killed window run: exit $rk, ${nk:-no} merged partitions in its checkpoint (see $TMP/winres_killed.log)"; exit 1; }
run "$TMP/winres" env OMP_NUM_THREADS=2 "$PS_BIN" "$SNAP" "$TMP/winres" "${RW[@]}" --resume
grep -q -- "--resume: 2 of " "$TMP/winres.log" && [ ! -e "$TMP/winres.runlog.checkpoint" ] \
    && same "$TMP/winres_ref" "$TMP/winres" \
    && echo "  PASS '--resume' read the 2 partitions back: every output the uninterrupted window run's bytes, the checkpoint removed" \
    || { echo "  FAIL the resumed window run differs from the uninterrupted one (see $TMP/winres.log)"; exit 1; }
echo ">> the launcher's zoom shape: grid 256x256x16, exact deposit, window = cells [64,192)x[64,192)x[8,9) (one coarse slice)"
run "$TMP/zoom_full" "$PS_BIN" "$SNAP" "$TMP/zoom_full" --grid 256 256 16 "${BASE[@]}" --exact --ps-tet-touch   # (as above: the window writes .tetTouch)
run "$TMP/zoom_win"  "$PS_BIN" "$SNAP" "$TMP/zoom_win"  --grid 256 256 16 "${BASE[@]}" --exact --grid-window 25 75 25 75 50 56.25
if [ $GPU = 1 ]; then
    run "$TMP/zoom_wingpu" "$PS_BIN" "$SNAP" "$TMP/zoom_wingpu" --grid 256 256 16 "${BASE[@]}" --exact --grid-window 25 75 25 75 50 56.25 --gpu
    # the units of a GPU and a CPU window pass: both must bound the same tets (the window's), else the units differ.
    # Single build only (the double build's CPU sums are doubles)
    precision_double && echo ">> GPU vs CPU window units: SKIP (the double build's CPU sums are doubles)"
    precision_double || echo ">> GPU vs CPU window: the same fixed-point units per pass (--partition 2 2 2, --verbose 3)"
    precision_double || for v in "sampled:--subsamples 2" "exact:--exact --ps-vertex-mass" "hr:--ps-halo-release 2"; do
        tag="${v%%:*}"; read -r -a O <<< "${v#*:}"
        for dev in cpu gpu; do
            D=(); [ $dev = gpu ] && D=(--gpu)
            # (the CPU skips a pass no tetrahedron reaches before its units; the GPU makes them: every pass on both here)
            run "$TMP/units_${tag}_$dev" env LAMINA_TEST_NO_EMPTY_SKIP=1 "$PS_BIN" "$SNAP" "$TMP/units_${tag}_$dev" --grid $G \
                "${BASE[@]}" "${O[@]}" --partition 2 2 2 --verbose 3 "${WA[@]}" ${D[@]+"${D[@]}"}
            sed -n 's/^PS-DTFE fixed-point units ([CG]PU): //p' "$TMP/units_${tag}_$dev.log" > "$TMP/units_${tag}_$dev.txt"
        done
        grep -q "using the CPU deposit\|deposit unavailable" "$TMP/units_${tag}_gpu.log" && { echo "FAIL: the GPU units run fell back to the CPU"; exit 1; }
        n=$(wc -l < "$TMP/units_${tag}_cpu.txt" | tr -d ' ')
        if [ "$n" = 8 ] && cmp -s "$TMP/units_${tag}_cpu.txt" "$TMP/units_${tag}_gpu.txt" && grep -q "mass 2^" "$TMP/units_${tag}_cpu.txt"; then
            echo "  PASS $tag: the GPU and the CPU window take the same units in all $n passes ($(grep -m1 'mass 2^' "$TMP/units_${tag}_cpu.txt"))"
        else
            echo "  FAIL $tag: the window passes' units differ ($n CPU lines; diff below)"; diff "$TMP/units_${tag}_cpu.txt" "$TMP/units_${tag}_gpu.txt" | head -8; exit 1
        fi
    done
fi
echo ">> the tessellation cache + occupancy maps: a window run skips the partitions that never reach the window"
# the cache must live on a local, non-synced volume (the option refuses iCloud Drive)
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/dtfe-window-check.XXXXXX")" || { echo "FAIL: no temp dir"; exit 1; }
trap 'rm -rf "$CACHE_ROOT"' EXIT
CACHE="$CACHE_ROOT/serve"; mkdir -p "$CACHE"
# a composite server builds and caches its 2x2x2 partitions (tessellation + occupancy map each), then
# exits when stdin closes -- exactly what the launcher's query server leaves on disk
"$PS_BIN" "$SNAP" "$TMP/serve" --serve --periodic --mpc-unit 1 --partition 2 2 2 --tessellation-cache "$CACHE" \
    --ps-per-stream --verbose 1 < /dev/null > "$TMP/serve.log" 2>&1 || { echo "FAIL: the composite server did not build its cache (see $TMP/serve.log)"; exit 1; }
nt=$(ls "$CACHE"/*.tess 2>/dev/null | wc -l | tr -d ' '); no=$(ls "$CACHE"/*.tess.occ 2>/dev/null | wc -l | tr -d ' ')
[ "$nt" = 8 ] && [ "$no" = 8 ] && echo "  PASS the server cached 8 tessellations + 8 occupancy maps" || { echo "  FAIL the server cached $nt tessellations, $no maps"; exit 1; }
ng=$(ls "$CACHE"/globals_*.txt 2>/dev/null | wc -l | tr -d ' ')
[ "$ng" = 1 ] && echo "  PASS ... and the snapshot's globals record (particle count, mean density, initial-position box)" \
    || { echo "  FAIL the server left $ng globals records"; exit 1; }
gv=$(head -1 "$(ls "$CACHE"/globals_*.txt | head -1)")
[ "$gv" = "globals=2" ] && echo "  PASS ... version 2 ('globals=2')" \
    || { echo "  FAIL the globals record starts '$gv', not 'globals=2'"; exit 1; }
# a run's run-wide units line: one line, or empty (PS-DTFE prints none)
runits() { grep -a -o 'fixed-point units (run-wide): .*' "$1" | head -1; }
PART=(--partition 2 2 2)
# (the log line names the option by its canonical name, '--grid-window:', whichever spelling the run used)
skipped() { sed -n 's/.*--grid-window: \([0-9]*\) of \([0-9]*\) partitions never reach.*/\1/p' "$1" | head -1; }
for mode in sampled exact; do
    EXTRA=(--subsamples 2); [ $mode = exact ] && EXTRA=(--exact --ps-tet-touch)   # (a whole-box run's .tetTouch is opt-in)
    for w in A B; do
        WIN=("${WA[@]}"); [ $w = B ] && WIN=("${WB[@]}")
        run "$TMP/${mode}_${w}_nocache" "$PS_BIN" "$SNAP" "$TMP/${mode}_${w}_nocache" --grid $G "${BASE[@]}" "${EXTRA[@]}" "${PART[@]}" "${WIN[@]}"
        run "$TMP/${mode}_${w}_cached"  "$PS_BIN" "$SNAP" "$TMP/${mode}_${w}_cached"  --grid $G "${BASE[@]}" "${EXTRA[@]}" "${PART[@]}" "${WIN[@]}" --tessellation-cache "$CACHE"
        grep -q "the snapshot is not read" "$TMP/${mode}_${w}_cached.log" && echo "  PASS $mode window $w: every needed partition cached, the snapshot was not read" \
            || { echo "  FAIL $mode window $w: the run read the snapshot although its record and partitions are cached"; exit 1; }
        k=$(skipped "$TMP/${mode}_${w}_cached.log")
        [ -n "$k" ] && [ "$k" -gt 0 ] && echo "  PASS $mode window $w: $k of 8 partitions skipped by the server's maps" \
            || { echo "  FAIL $mode window $w: no partition skipped ('$k')"; exit 1; }
        grep -q "Reused the cached tessellation" "$TMP/${mode}_${w}_cached.log" && echo "  PASS $mode window $w: the processed partitions were loaded from the cache" \
            || { echo "  FAIL $mode window $w: no cache hit"; exit 1; }
        uc=$(runits "$TMP/${mode}_${w}_cached.log"); un=$(runits "$TMP/${mode}_${w}_nocache.log")
        if [ -z "$uc" ] && [ -z "$un" ]; then   # (each pass takes its own units)
            echo "  PASS $mode window $w: neither the run started from the record nor the uncached one prints a run-wide units line"
        else
            echo "  FAIL $mode window $w: a run-wide units line (cached: '$uc'; uncached: '$un')"; exit 1
        fi
        for f in den vel velDisp velDispTensor velGrad streams hidden_streams caustic causticClass; do
            cmp -s "$TMP/${mode}_${w}_nocache.$f" "$TMP/${mode}_${w}_cached.$f" || { echo "  FAIL $mode window $w: .$f differs between the cached (skipping) run and the uncached one"; exit 1; }
        done
        echo "  PASS $mode window $w: every grid identical bytes to the uncached run"
    done
done
# maps written by a BATCH run (no server): the first window run builds, caches and maps; the second skips
CACHE2="$CACHE_ROOT/batch"; mkdir -p "$CACHE2"
run "$TMP/batch1" "$PS_BIN" "$SNAP" "$TMP/batch1" --grid $G "${BASE[@]}" --subsamples 2 "${PART[@]}" "${WA[@]}" --tessellation-cache "$CACHE2"
grep -q "8 without a map yet" "$TMP/batch1.log" && echo "  PASS the first batch run saw no maps" || { echo "  FAIL the first batch run's map count (see $TMP/batch1.log)"; exit 1; }
no=$(ls "$CACHE2"/*.tess.occ 2>/dev/null | wc -l | tr -d ' ')
[ "$no" = 8 ] && echo "  PASS the batch run left 8 occupancy maps beside its 8 tessellations" || { echo "  FAIL the batch run left $no maps"; exit 1; }
run "$TMP/batch2" "$PS_BIN" "$SNAP" "$TMP/batch2" --grid $G "${BASE[@]}" --subsamples 2 "${PART[@]}" "${WA[@]}" --tessellation-cache "$CACHE2"
k1=$(skipped "$TMP/sampled_A_cached.log"); k2=$(skipped "$TMP/batch2.log")
[ "$k2" = "$k1" ] && echo "  PASS the second batch run skips the same $k2 partitions as with the server's maps" || { echo "  FAIL skips: batch maps $k2, server maps $k1"; exit 1; }
for f in den vel velDisp streams caustic; do
    cmp -s "$TMP/sampled_A_nocache.$f" "$TMP/batch2.$f" || { echo "  FAIL .$f differs after skipping by the batch maps"; exit 1; }
done
echo "  PASS ... with identical grids"
# the launcher's vertex masses (per partition, from its padded tessellation) beside the volume-weighted moments --
# skipping a partition must not touch them either
VM=(--exact --ps-vertex-mass "${PART[@]}" "${WA[@]}")
run "$TMP/vm_nocache" "$PS_BIN" "$SNAP" "$TMP/vm_nocache" --grid $G "${BASE[@]}" "${VM[@]}"
run "$TMP/vm_cached"  "$PS_BIN" "$SNAP" "$TMP/vm_cached"  --grid $G "${BASE[@]}" "${VM[@]}" --tessellation-cache "$CACHE"
for f in den vel velDisp streams hidden_streams caustic; do
    cmp -s "$TMP/vm_nocache.$f" "$TMP/vm_cached.$f" || { echo "  FAIL .$f differs with vertex masses + volume weights when partitions are skipped"; exit 1; }
done
echo "  PASS with --ps-vertex-mass: $(skipped "$TMP/vm_cached.log") skipped, identical grids"
# LAMINA_CACHED_PARTITION_GB: a run whose partitions all come from the cache books at most that much per partition in flight
# in the memory gate (the tuner's lane is a build's). The free memory pinned just above the headroom: the small booking
# admits every partition (no wait), a larger one leaves the tuner's, a run that reads the snapshot ignores it; same bytes
GATE=(--grid $G --periodic --mpc-unit 1 --field density velocity --ps-caustics --per-tet-gradient --exact "${PART[@]}" "${WA[@]}"
      --max-concurrent 2 --verbose 2)
run "$TMP/gate_tuner" env LAMINA_FREE_GB=4.02 "$PS_BIN" "$SNAP" "$TMP/gate_tuner" "${GATE[@]}" --tessellation-cache "$CACHE"
run "$TMP/gate_small" env LAMINA_FREE_GB=4.02 LAMINA_CACHED_PARTITION_GB=0.005 "$PS_BIN" "$SNAP" "$TMP/gate_small" "${GATE[@]}" --tessellation-cache "$CACHE"
run "$TMP/gate_large" env LAMINA_FREE_GB=4.02 LAMINA_CACHED_PARTITION_GB=1000 "$PS_BIN" "$SNAP" "$TMP/gate_large" "${GATE[@]}" --tessellation-cache "$CACHE"
run "$TMP/gate_read"  env LAMINA_FREE_GB=4.02 LAMINA_CACHED_PARTITION_GB=0.005 "$PS_BIN" "$SNAP" "$TMP/gate_read" "${GATE[@]}"
gw() { grep -c "PS-DTFE memory gate: partition [0-9]* waits" "$1"; }
grep -q "memory gate: 0.005 GB per cached partition in flight" "$TMP/gate_small.log" && [ "$(gw "$TMP/gate_small.log")" = 0 ] \
    && echo "  PASS LAMINA_CACHED_PARTITION_GB=0.005: the gate books it for the cached partitions and none waits (tuner's booking: $(gw "$TMP/gate_tuner.log") waits)" \
    || { echo "  FAIL LAMINA_CACHED_PARTITION_GB=0.005 (see $TMP/gate_small.log)"; exit 1; }
if grep -q "per cached partition in flight" "$TMP/gate_large.log" "$TMP/gate_read.log" "$TMP/gate_tuner.log"; then
    echo "  FAIL LAMINA_CACHED_PARTITION_GB raised the booking, applied to a run that read the snapshot, or showed unset"; exit 1
fi
echo "  PASS ... a larger value keeps the tuner's booking, and a run that reads the snapshot keeps it too"
for f in den vel streams caustic; do
    for r in gate_small gate_large gate_read; do
        cmp -s "$TMP/gate_tuner.$f" "$TMP/$r.$f" || { echo "  FAIL .$f differs between gate_tuner and $r"; exit 1; }
    done
done
echo "  PASS ... with identical grids"
# The GPU split (GPU builds): the extraction walk on 4 threads makes the 1 thread's records (LAMINA_TEST_WALK compares them byte
# for byte) and grids; '--gpu-share live' gives the free device each partition and logs the 'list:' value that replays it byte
# for byte; a live run killed after 2 partitions resumes with the checkpoint's live split
if [ $GPU = 1 ]; then
    SPLIT=(--grid $G --periodic --mpc-unit 1 --field density velocity --ps-caustics --per-tet-gradient --exact "${PART[@]}" "${WA[@]}"
           --gpu --run-mode performance)
    run "$TMP/walk1" env LAMINA_WALK_THREADS=1 "$PS_BIN" "$SNAP" "$TMP/walk1" "${SPLIT[@]}" --max-concurrent 2 --gpu-share 1 --ps-vertex-mass
    run "$TMP/walk4" env LAMINA_WALK_THREADS=4 LAMINA_TEST_WALK=1 "$PS_BIN" "$SNAP" "$TMP/walk4" "${SPLIT[@]}" --max-concurrent 2 --gpu-share 1 --ps-vertex-mass
    grep -q "using the CPU deposit\|deposit unavailable" "$TMP/walk4.log" && { echo "  FAIL the walk check fell back to the CPU"; exit 1; }
    nw=$(grep -c "LAMINA_TEST_WALK:" "$TMP/walk4.log"); nwb=$(grep "LAMINA_TEST_WALK:" "$TMP/walk4.log" | grep -vc ": 0 of 8")
    [ "$nw" -ge 1 ] && [ "$nwb" = 0 ] && echo "  PASS the extraction walk on 4 threads makes the 1 thread's records ($nw partition passes checked)" \
        || { echo "  FAIL the threaded walk's records ($nw checks, $nwb differ; see $TMP/walk4.log)"; exit 1; }
    for f in den vel streams caustic; do
        cmp -s "$TMP/walk1.$f" "$TMP/walk4.$f" || { echo "  FAIL .$f differs between the walk on 1 and on 4 threads"; exit 1; }
    done
    echo "  PASS ... with identical grids"
    run "$TMP/live" "$PS_BIN" "$SNAP" "$TMP/live" "${SPLIT[@]}" --max-concurrent 3 --gpu-share live
    L=$(sed $'s/\x1b\[[0-9;]*m//g' "$TMP/live.log" | sed -n "s/.*'--gpu-share \(list:[0-9,]*\)' replays it.*/\1/p" | head -1)
    grep -q "partition deposit seconds" "$TMP/live.log" && [ -n "$L" ] \
        && echo "  PASS the live split ran and logged its split ($L) and each partition's deposit seconds" \
        || { echo "  FAIL the live run did not log its split (see $TMP/live.log)"; exit 1; }
    run "$TMP/replay" "$PS_BIN" "$SNAP" "$TMP/replay" "${SPLIT[@]}" --max-concurrent 3 --gpu-share "$L"
    for f in den vel streams caustic; do
        cmp -s "$TMP/live.$f" "$TMP/replay.$f" || { echo "  FAIL .$f: '--gpu-share $L' did not replay the live run"; exit 1; }
    done
    echo "  PASS '--gpu-share $L' replays the live run byte for byte"
    rm -rf "$TMP"/liveres.*
    { env OMP_NUM_THREADS=2 LAMINA_TEST_EXIT_AFTER_PARTITIONS=2 "$PS_BIN" "$SNAP" "$TMP/liveres" "${SPLIT[@]}" --max-concurrent 2 \
        --gpu-share live > "$TMP/liveres_killed.log" 2>&1; } 2>/dev/null
    run "$TMP/liveres" env OMP_NUM_THREADS=2 "$PS_BIN" "$SNAP" "$TMP/liveres" "${SPLIT[@]}" --max-concurrent 2 --resume
    grep -q "the GPU split (live) is the checkpoint's" "$TMP/liveres.log" && grep -q -- "--resume: 2 of " "$TMP/liveres.log" \
        && [ ! -e "$TMP/liveres.runlog.checkpoint" ] \
        && echo "  PASS a live run killed after 2 partitions resumes with the checkpoint's live split" \
        || { echo "  FAIL the live resume (see $TMP/liveres.log)"; exit 1; }
    "$PS_BIN" "$SNAP" "$TMP/badlist" "${SPLIT[@]}" --gpu-share list:1,,2 > "$TMP/badlist.log" 2>&1 \
        && { echo "  FAIL '--gpu-share list:1,,2' was accepted"; exit 1; }
    grep -q "Unknown value 'list:1,,2'" "$TMP/badlist.log" && echo "  PASS a malformed 'list:' value is refused with the reason" \
        || { echo "  FAIL the malformed list's message (see $TMP/badlist.log)"; exit 1; }
fi
# the globals record without the tessellations: the run starts without the particles, finds the needed
# partitions missing, reads them after all and rebuilds those partitions -- the same bytes
LATE="$CACHE_ROOT/late"; mkdir -p "$LATE"; cp "$CACHE"/globals_*.txt "$CACHE"/*.occ "$LATE"/
run "$TMP/late" "$PS_BIN" "$SNAP" "$TMP/late" --grid $G "${BASE[@]}" --subsamples 2 "${PART[@]}" "${WA[@]}" --tessellation-cache "$LATE"
grep -q "reading the particles after all" "$TMP/late.log" && echo "  PASS needed partitions missing from the cache: the particles are read after all" \
    || { echo "  FAIL the late read did not happen (see $TMP/late.log)"; exit 1; }
for f in den vel velDisp streams hidden_streams caustic causticClass; do
    cmp -s "$TMP/sampled_A_nocache.$f" "$TMP/late.$f" || { echo "  FAIL .$f differs after the late read"; exit 1; }
done
echo "  PASS ... with identical grids"
# no record: the ordinary read (the cache without its globals record)
NOREC="$CACHE_ROOT/norec"; mkdir -p "$NOREC"; cp "$CACHE"/*.tess "$CACHE"/*.occ "$NOREC"/
run "$TMP/norec" "$PS_BIN" "$SNAP" "$TMP/norec" --grid $G "${BASE[@]}" --subsamples 2 "${PART[@]}" "${WA[@]}" --tessellation-cache "$NOREC"
if grep -q "Particles deferred" "$TMP/norec.log"; then echo "  FAIL deferred the particles without a record"; exit 1; fi
grep -q "Reading GADGET" "$TMP/norec.log" && cmp -s "$TMP/sampled_A_nocache.den" "$TMP/norec.den" \
    && echo "  PASS without a globals record the snapshot is read as before, the same bytes" \
    || { echo "  FAIL the run without a record (see $TMP/norec.log)"; exit 1; }
# a cached partition is LOADED, so its particles are never selected: a cache file whose header still
# matches but whose body is damaged must stop the run with the reason -- never yield an empty partition
BAD="$CACHE_ROOT/damaged"; cp -R "$CACHE" "$BAD"
for f in "$BAD"/*.tess; do head -c 4096 "$f" > "$f.cut" && mv "$f.cut" "$f"; done
if "$PS_BIN" "$SNAP" "$TMP/bad" --grid $G "${BASE[@]}" --subsamples 2 "${PART[@]}" "${WA[@]}" --tessellation-cache "$BAD" > "$TMP/bad.log" 2>&1; then
    echo "  FAIL a damaged cached tessellation was accepted (see $TMP/bad.log)"; exit 1
fi
grep -q "could not be read back" "$TMP/bad.log" && echo "  PASS a damaged cached tessellation stops the run with the reason" \
    || { echo "  FAIL the damaged-cache run failed without naming the cause (see $TMP/bad.log)"; exit 1; }
# a window across the whole box in the plane and a third of it in depth reaches every partition
run "$TMP/wide" "$PS_BIN" "$SNAP" "$TMP/wide" --grid $G "${BASE[@]}" --subsamples 2 "${PART[@]}" --tessellation-cache "$CACHE" \
    --grid-window 0 100 0 100 33.0 67.0
[ "$(skipped "$TMP/wide.log")" = 0 ] && echo "  PASS a window across the box skips no partition" || { echo "  FAIL the wide window skipped $(skipped "$TMP/wide.log")"; exit 1; }
# a partition's grid is cropped to the part of the window its occupancy map reaches (psOccupancyWindowCrop): a stack-shaped
# window (the whole plane, three cells deep) over 4x4x4 cached partitions, and a seam window: the same bytes as the whole
# window (LAMINA_TEST_NO_WINDOW_CROP=1), every tet reaching the window inside the crop (LAMINA_TEST_CHECK_WINDOW_CROP's own walk)
echo ">> each partition's grid cropped to its occupancy footprint in the window: the same bytes as the whole window"
CACHE4="$CACHE_ROOT/p444"; mkdir -p "$CACHE4"
P4=(--partition 4 4 4)
cropped() { sed $'s/\x1b\[[0-9;]*m//g' "$1" | sed -n 's/.*--grid-window: \([0-9]*\) of \([0-9]*\) partitions cropped.*; \([0-9.]*\)% of the window.*/\1 of \2, \3%/p' | head -1; }
run "$TMP/crop_build" "$PS_BIN" "$SNAP" "$TMP/crop_build" --grid $G "${BASE[@]}" --exact "${P4[@]}" --tessellation-cache "$CACHE4" \
    --grid-window 0 100 0 100 46.875 51.5625
CROPDEV=(cpu); [ $GPU = 1 ] && CROPDEV=(cpu gpu)
for dev in "${CROPDEV[@]}"; do
    D=(); [ $dev = gpu ] && D=(--gpu)
    for v in "exact_stack:--exact:0 100 0 100 46.875 51.5625" "sampled_stack:--subsamples 2:0 100 0 100 46.875 51.5625" \
             "exact_seam:--exact --ps-vertex-mass:87.5 112.5 62.5 81.25 46.875 48.4375" \
             "sampled_wrap:--subsamples 2 --ps-halo-release 2:87.5 112.5 0 100 90 110"; do
        IFS=: read -r tag opts box <<< "$v"; read -r -a O <<< "$opts"; read -r -a WC <<< "$box"
        t="crop_${tag}_$dev"
        run "$TMP/${t}_on"  env LAMINA_TEST_CHECK_WINDOW_CROP=1 "$PS_BIN" "$SNAP" "$TMP/${t}_on" --grid $G "${BASE[@]}" "${O[@]}" "${P4[@]}" \
            --tessellation-cache "$CACHE4" --grid-window "${WC[@]}" ${D[@]+"${D[@]}"}
        run "$TMP/${t}_off" env LAMINA_TEST_NO_WINDOW_CROP=1 "$PS_BIN" "$SNAP" "$TMP/${t}_off" --grid $G "${BASE[@]}" "${O[@]}" "${P4[@]}" \
            --tessellation-cache "$CACHE4" --grid-window "${WC[@]}" ${D[@]+"${D[@]}"}
        [ $dev = gpu ] && grep -q "using the CPU deposit\|deposit unavailable" "$TMP/${t}_on.log" && { echo "FAIL: the GPU crop run fell back to the CPU"; exit 1; }
        c=$(cropped "$TMP/${t}_on.log")
        nchk=$(grep -ac "LAMINA_TEST_CHECK_WINDOW_CROP: crop" "$TMP/${t}_on.log"); nbad=$(grep -a "LAMINA_TEST_CHECK_WINDOW_CROP: crop" "$TMP/${t}_on.log" | grep -vc " 0 of them outside")
        [ -n "$c" ] && [ "${c%% *}" -gt 0 ] && [ "$nchk" -gt 0 ] && [ "$nbad" = 0 ] \
            || { echo "  FAIL $tag ($dev): crops '$c', $nchk self-checks, $nbad with tets outside the crop (see $TMP/${t}_on.log)"; exit 1; }
        nf=0
        for f in den vel velDisp velDispTensor velGrad streams hidden_streams caustic causticClass tetTouch; do
            [ -e "$TMP/${t}_off.$f" ] || continue
            nf=$((nf + 1))
            cmp -s "$TMP/${t}_off.$f" "$TMP/${t}_on.$f" || { echo "  FAIL $tag ($dev): .$f differs between the cropped and the whole-window run"; exit 1; }
        done
        echo "  PASS $tag ($dev): $c of the window's cells, $nchk self-checks clean, $nf grids identical bytes to the whole window"
    done
done
# ... and without a map to plan by (the run that builds the cache, or one without --tessellation-cache): the map each
# partition's tessellation makes once built crops it (psOccupancyAfterBuild; LAMINA_TEST_LATE_CROP_ALL=1: also a window this
# small without a cache), the same bytes as the whole window
echo ">> no occupancy map yet: the map a partition's tessellation makes crops its grid, the same bytes"
lateCropped() { sed $'s/\x1b\[[0-9;]*m//g' "$1" | sed -n 's/.*partitions cropped.*(\([0-9]*\) by the map their tessellation made in this run.*/\1/p' | head -1; }
lateNone() { sed $'s/\x1b\[[0-9;]*m//g' "$1" | sed -n 's/.*made in this run, \([0-9]*\) of them reaching no window cell.*/\1/p' | head -1; }
for dev in "${CROPDEV[@]}"; do
    D=(); [ $dev = gpu ] && D=(--gpu)
    # the stack window reaches every partition; the seam window leaves some partitions with no window cell (cropped to one)
    for v in "stack:--exact:0 100 0 100 46.875 51.5625" "seam:--exact --ps-vertex-mass:87.5 112.5 62.5 81.25 46.875 48.4375"; do
        IFS=: read -r tag opts box <<< "$v"; read -r -a O <<< "$opts"; read -r -a WC <<< "$box"
        ref="$TMP/crop_exact_${tag}_${dev}_off"
        CACHEL="$CACHE_ROOT/p444_late_${tag}_$dev"; rm -rf "$CACHEL"; mkdir -p "$CACHEL"
        for how in build nocache; do
            t="late_${tag}_${how}_$dev"; C=(--tessellation-cache "$CACHEL"); [ $how = nocache ] && C=()
            run "$TMP/$t" env LAMINA_TEST_CHECK_WINDOW_CROP=1 LAMINA_TEST_LATE_CROP_ALL=1 "$PS_BIN" "$SNAP" "$TMP/$t" --grid $G \
                "${BASE[@]}" "${O[@]}" "${P4[@]}" ${C[@]+"${C[@]}"} --grid-window "${WC[@]}" ${D[@]+"${D[@]}"}
            nl=$(lateCropped "$TMP/$t.log"); nn=$(lateNone "$TMP/$t.log"); nn=${nn:-0}
            nchk=$(grep -ac "LAMINA_TEST_CHECK_WINDOW_CROP: crop" "$TMP/$t.log"); nbad=$(grep -a "LAMINA_TEST_CHECK_WINDOW_CROP: crop" "$TMP/$t.log" | grep -vc " 0 of them outside")
            [ -n "$nl" ] && [ "$nl" -gt 0 ] && [ "$nchk" -gt 0 ] && [ "$nbad" = 0 ] \
                || { echo "  FAIL $tag $how ($dev): '$nl' partitions cropped by their own map, $nchk self-checks, $nbad with tets outside (see $TMP/$t.log)"; exit 1; }
            [ $tag = seam ] && [ "$nn" = 0 ] && { echo "  FAIL $tag $how ($dev): no partition was cropped to one cell for reaching no window cell (see $TMP/$t.log)"; exit 1; }
            nf=0
            for f in den vel velDisp velDispTensor velGrad streams hidden_streams caustic causticClass tetTouch; do
                [ -e "$ref.$f" ] || continue
                nf=$((nf + 1))
                cmp -s "$ref.$f" "$TMP/$t.$f" || { echo "  FAIL $tag $how ($dev): .$f differs from the whole-window run"; exit 1; }
            done
            echo "  PASS $tag $how ($dev): $nl partitions cropped by the map their tessellation made ($nn of them reaching no window cell), $nchk self-checks clean, $nf grids identical"
        done
        [ "$(ls "$CACHEL" | grep -c '\.occ$')" -gt 0 ] || { echo "  FAIL the cache-building run left no occupancy maps in $CACHEL"; exit 1; }
    done
done
echo ">> the auto-tuner sizes a window run by its window: a 65536x65536x64 virtual grid, one 128^2 window"
run "$TMP/huge" "$PS_BIN" "$SNAP" "$TMP/huge" --grid 65536 65536 64 "${BASE[@]}" --exact "${PART[@]}" \
    --grid-window 50 50.1953125 50 50.1953125 50 51.5625
if grep -q "does not fit in memory" "$TMP/huge.log"; then echo "  FAIL the auto-tuner judged the virtual grid, not the window"; exit 1; fi
[ "$(wc -c < "$TMP/huge.den" | tr -d ' ')" = $((128*128*REAL_BYTES)) ] && echo "  PASS ran within budget and wrote the 128^2 window" \
    || { echo "  FAIL the huge-grid window's density has the wrong size"; exit 1; }

if [ $GPU = 1 ]; then
    echo ">> the GPU exact deposit on a fine virtual grid (32768^2 x 64: 3 kpc cells) agrees with the CPU"
    # the GPU clips each piece in a frame near the piece (exact_clip.metal.inc); in the tetrahedron's
    # vertex-0 frame a 3 kpc piece Mpc away would lose its volume to float cancellation (20% per cell here)
    FW=(--grid 32768 32768 64 "${BASE[@]}" --exact "${PART[@]}" --grid-window 40 40.390625 40 40.390625 50 51.5625)
    run "$TMP/fine_cpu" "$PS_BIN" "$SNAP" "$TMP/fine_cpu" "${FW[@]}"
    run "$TMP/fine_gpu" "$PS_BIN" "$SNAP" "$TMP/fine_gpu" "${FW[@]}" --gpu
    "$PY" - "$TMP" <<'PYEOF2' || exit 1
import numpy as np, sys
import os as _os; REAL = np.dtype(_os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh
t = sys.argv[1]; bad = 0
for f in ("den", "vel", "velDisp"):
    a = np.fromfile(f"{t}/fine_cpu.{f}", REAL).astype(float); b = np.fromfile(f"{t}/fine_gpu.{f}", REAL).astype(float)
    p = float(np.abs(a - b).max() / np.abs(a).max())
    print(f"  {'PASS' if p < 1e-4 else 'FAIL'} fine-grid GPU {f:8s} peak-rel={p:.2e} (< 1e-4)"); bad += p >= 1e-4
sys.exit(1 if bad else 0)
PYEOF2
fi

"$PY" - "$TMP" "$G" "$GPU" <<'PYEOF'
import numpy as np, sys
import os as _os; REAL = np.dtype(_os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh
from pathlib import Path
tmp = Path(sys.argv[1]); G = int(sys.argv[2]); gpu = sys.argv[3] == "1"
fails = 0
FIELDS = (("den", 1), ("vel", 3), ("velDisp", 1), ("velDispTensor", 6), ("velGrad", 9), ("streams", 1),
          ("hidden_streams", 1), ("caustic", 1), ("causticClass", 1))
EXACT_ONLY = ("streams", "hidden_streams", "caustic", "causticClass", "tetTouch")   # identical bytes on the CPU; the GPU's
# exact multiplicity ('.streams', a float volume share) takes the parity class and its '.tetTouch' is not compared
def cube(prefix, name, ncomp, shape):
    p = tmp / f"{prefix}.{name}"
    n = int(np.prod(shape)) * ncomp
    if not p.is_file() or p.stat().st_size != n * REAL.itemsize:
        return None
    return np.fromfile(p, dtype=REAL).reshape(tuple(shape) + ((ncomp,) if ncomp > 1 else ()))
def window_of(full, lo, dims):
    """the full grid's cells of the window at lo (wrapping each axis)"""
    idx = [np.arange(lo[d], lo[d] + dims[d]) % full.shape[d] for d in range(3)]
    return full[np.ix_(*idx)]
def compare(tag, fullp, winp, lo, dims, shape, cls):
    """cls: 'window' (the sampled CPU window: counts and masks identical, summed grids to the rounding of the pass's
    own units or of the double sums), 'tight' (exact CPU: moments to float rounding), 'gpu' (the parity class)"""
    global fails
    fields = FIELDS + ((("tetTouch", 1),) if "exact" in tag or "zoom" in tag else ())
    for name, nc in fields:
        full = cube(fullp, name, nc, shape)
        b = cube(winp, name, nc, dims)
        if full is None or b is None:
            print(f"  FAIL {tag} {name}: missing or wrongly sized ({'full' if full is None else 'window'})"); fails += 1; continue
        a = window_of(full, lo, dims)
        if cls == "gpu" and name == "tetTouch":
            continue            # the raw tet-touch count: a float clip can find or lose a sliver piece
        if name in EXACT_ONLY and not (cls == "gpu" and name == "streams"):
            ok = np.array_equal(a, b)
            print(f"  {'PASS' if ok else 'FAIL'} {tag} {name:15s} identical bytes" + ("" if ok else f" (max |diff| {np.abs(a-b).max():.3e})"))
        else:
            sc = max(float(np.abs(a).max()), 1e-30); d = np.abs(a - b)
            p = d.max() / sc; fr = float(np.mean(d > 1e-3 * sc))
            if cls in ("tight", "window"):
                tol = 1e-8 if cls == "window" else 1e-3 if name in ("velDisp", "velDispTensor") else 1e-5   # the dispersion cancels E[v^2]-E[v]^2
                ok = p < tol
                print(f"  {'PASS' if ok else 'FAIL'} {tag} {name:15s} peak-rel={p:.2e} (< {tol:g})")
            else:
                ok = p < 5e-2 or fr < (2e-3 if name == "velGrad" else 1e-3)
                print(f"  {'PASS' if ok else 'FAIL'} {tag} {name:15s} peak-rel={p:.2e} frac>1e-3={fr:.2e}")
        fails += not ok
LO, DIMS, SHAPE = (8, 40, 30), (16, 12, 1), (G, G, G)
SEAM = (56, 40, 30)
for mode, cls in (("sampled", "window"), ("exact", "tight")):
    compare(f"{mode} window == full",                        f"{mode}_full",     f"{mode}_win",   LO,   DIMS, SHAPE, cls)
    compare(f"{mode} seam window == full (wrapped cells)",   f"{mode}_full",     f"{mode}_seam",  SEAM, DIMS, SHAPE, cls)
    compare(f"{mode} window, partition 2 2 2 == full, partition 2 2 2", f"{mode}_fullpart", f"{mode}_part", LO, DIMS, SHAPE, cls)
    compare(f"{mode} window (vertex mass, volume weighted) == full", f"{mode}_fullvm", f"{mode}_winvm", LO, DIMS, SHAPE, cls)
    compare(f"{mode} window (halo release D=2) == full",   f"{mode}_fullhr",   f"{mode}_winhr", LO, DIMS, SHAPE, cls)
    if gpu:
        compare(f"{mode} GPU window ~ CPU full",             f"{mode}_full",     f"{mode}_wingpu",  LO,   DIMS, SHAPE, "gpu")
        compare(f"{mode} GPU seam window ~ CPU full",        f"{mode}_full",     f"{mode}_seamgpu", SEAM, DIMS, SHAPE, "gpu")
        compare(f"{mode} GPU halo-release window ~ CPU full", f"{mode}_fullhr",  f"{mode}_winhrgpu", LO, DIMS, SHAPE, "gpu")
        # the GPU window against the CPU window of the same pass (the same units, checked above)
        compare(f"{mode} GPU window ~ CPU window",           f"{mode}_win",      f"{mode}_wingpu",  (0, 0, 0), DIMS, DIMS, "gpu")
        compare(f"{mode} GPU seam window ~ CPU seam window", f"{mode}_seam",     f"{mode}_seamgpu", (0, 0, 0), DIMS, DIMS, "gpu")
ZLO, ZDIMS, ZSHAPE = (64, 64, 8), (128, 128, 1), (256, 256, 16)
compare("zoom-shaped exact window == full", "zoom_full", "zoom_win", ZLO, ZDIMS, ZSHAPE, "tight")
if gpu:
    compare("zoom-shaped exact GPU window ~ CPU full", "zoom_full", "zoom_wingpu", ZLO, ZDIMS, ZSHAPE, "gpu")
print("ps_window_check:", "ALL PASS" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
PYEOF
