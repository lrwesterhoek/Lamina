#!/bin/bash
# Window-only loading of cached tessellations (LAMINA_WINDOW_LOAD, default on): a --grid-window run that loads its partitions
# from --tessellation-cache builds only the cells within reach of the window. Every output must equal the full load's bytes
# (LAMINA_WINDOW_LOAD=0) for interior, seam, corner and slab windows, sampled and exact deposits, the launcher's zoom fields,
# uneven partitions and every deposit thread mode; runs that need every cell (no occupancy map, the mass audit, caustic
# cusps) must load in full. Labels name each run.
# Usage: tests/ps_window_load_check.sh [--no-build]   (--no-build is accepted and ignored)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
source "${SCRIPT_DIR}/precision.sh"
precision_require "$PS_BIN"
[ -x "$PS_BIN" ] || { echo "FAIL: $PS_BIN is not built"; exit 1; }
TMP="${LAMINA_TEST_TMP}/window_load_check"
rm -rf "$TMP"; mkdir -p "$TMP"
SNAP="$TMP/waves.hdf5"
"$PY" tests/generate_ps_test_data.py --out "$SNAP" --n 32 --box 100 --seed 11 --crossed-waves >/dev/null || { echo "FAIL data gen"; exit 1; }
G=64
COMMON=(--periodic --mpc-unit 1 --grid $G --max-concurrent 1)
EXACT=(--exact --field density velocity dispersion gradient --ps-caustics --per-tet-gradient)
SAMPLED=(--subsamples 2 --field density velocity dispersion gradient --ps-caustics --per-tet-gradient)
ZOOM=(--exact --field density_a velocity_a dispersion_a gradient_a --ps-caustics --face-gradient --ps-vertex-mass)
# windows (dx = 100/64 = 1.5625): A interior, one slice; B across the x seam (given beyond the period, which the option
# wraps); C across all three seams at the corner; D a full xy slab one slice thick (the stack's shape); E half the box wide
WA=(--grid-window 12.5 37.5 62.5 81.25 46.875 48.4375)
WB=(--grid-window 87.5 112.5 62.5 81.25 46.875 48.4375)
WC=(--grid-window 93.75 106.25 95.3125 104.6875 98.4375 101.5625)
WD=(--grid-window 0 100 0 100 50 51.5625)
WE=(--grid-window 10 60 0 100 31.25 40.625)
run() { local out="$1"; shift; local t0=$SECONDS; "$@" > "$out.log" 2>&1 || { echo "FAIL: $* (see $out.log)"; exit 1; }; echo "   $(basename "$out"): $((SECONDS - t0)) s"; }
# (LAMINA_WINDOW_LOAD_PROFILE=1 prints one line per window load even where partitions running at once keep quiet)
nwin() { grep -a -c '^LAMINA_WINDOW_LOAD_PROFILE: ' "$1.log"; }
nreused() { sed -n 's/.*tessellation load (--tessellation-cache hit): .* over \([0-9]*\) call(s).*/\1/p' "$1.log" | head -1; }
# pair <label> <cache> <env...> -- <options...>: the full load and the window load from the same cache, every output compared
pair() {
    local label="$1" cache="$2"; shift 2
    local envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    run "$TMP/${label}_full" env "${envs[@]}" LAMINA_WINDOW_LOAD_PROFILE=1 LAMINA_WINDOW_LOAD=0 "$PS_BIN" "$SNAP" "$TMP/${label}_full" "$@" --tessellation-cache "$cache"
    run "$TMP/${label}_win"  env "${envs[@]}" LAMINA_WINDOW_LOAD_PROFILE=1                    "$PS_BIN" "$SNAP" "$TMP/${label}_win"  "$@" --tessellation-cache "$cache"
    local nf nw nr
    nf=$(nwin "$TMP/${label}_full"); nw=$(nwin "$TMP/${label}_win"); nr=$(nreused "$TMP/${label}_win")
    [ "$nf" = 0 ] || { echo "  FAIL $label: LAMINA_WINDOW_LOAD=0 still loaded $nf partitions window-only"; exit 1; }
    [ "$nr" -ge 1 ] && [ "$nw" = "$nr" ] || { echo "  FAIL $label: $nw of the $nr cached partitions loaded window-only (see $TMP/${label}_win.log)"; exit 1; }
    same "$TMP/${label}_full" "$TMP/${label}_win" || { echo "  FAIL $label: the window load's outputs differ from the full load's"; exit 1; }
    local pct
    pct=$(sed -n 's/^LAMINA_WINDOW_LOAD_PROFILE: .* \([0-9]*\) of \([0-9]*\) cells;.*/\1 \2/p' "$TMP/${label}_win.log" | awk '{printf "%.1f%% ", 100*$1/$2}')
    echo "  PASS $label: $nw partitions loaded window-only (cells built: ${pct% }), every output the full load's bytes"
}

echo ">> the caches: a 2x2x2 and a 3x2x1 split, tessellations + occupancy maps (built by full-load window runs)"
CACHE="$TMP/cache222"; CACHE3="$TMP/cache321"; mkdir -p "$CACHE" "$CACHE3"
run "$TMP/build222" env LAMINA_WINDOW_LOAD=0 "$PS_BIN" "$SNAP" "$TMP/build222" "${COMMON[@]}" "${EXACT[@]}" "${WA[@]}" --partition 2 2 2 --tessellation-cache "$CACHE"
run "$TMP/build321" env LAMINA_WINDOW_LOAD=0 "$PS_BIN" "$SNAP" "$TMP/build321" "${COMMON[@]}" "${EXACT[@]}" "${WA[@]}" --partition 3 2 1 --tessellation-cache "$CACHE3"
nt=$(ls "$CACHE"/*.tess 2>/dev/null | wc -l | tr -d ' '); no=$(ls "$CACHE"/*.tess.occ 2>/dev/null | wc -l | tr -d ' ')
nt3=$(ls "$CACHE3"/*.tess 2>/dev/null | wc -l | tr -d ' '); no3=$(ls "$CACHE3"/*.tess.occ 2>/dev/null | wc -l | tr -d ' ')
[ "$nt" = 8 ] && [ "$no" = 8 ] && [ "$nt3" = 6 ] && [ "$no3" = 6 ] \
    && echo "  PASS the caches hold 8 + 6 tessellations, each with its occupancy map" \
    || { echo "  FAIL the caches hold $nt + $nt3 tessellations, $no + $no3 maps"; exit 1; }
sum0="$(cat "$CACHE"/*.tess "$CACHE"/*.tess.occ | cksum)"

echo ">> exact deposit, 2x2x2: windows A (interior), B (x seam), C (corner, all seams), D (xy slab), E (half the box)"
for w in A B C D E; do
    eval "WIN=(\"\${W$w[@]}\")"
    pair "exact_$w" "$CACHE" OMP_NUM_THREADS=3 -- "${COMMON[@]}" "${EXACT[@]}" "${WIN[@]}" --partition 2 2 2
done
echo ">> sampled deposit, 2x2x2: windows A, C"
for w in A C; do
    eval "WIN=(\"\${W$w[@]}\")"
    pair "sampled_$w" "$CACHE" OMP_NUM_THREADS=3 -- "${COMMON[@]}" "${SAMPLED[@]}" "${WIN[@]}" --partition 2 2 2
done
echo ">> the launcher's zoom fields (averaged fields, face gradient, vertex mass), 2x2x2 and 3x2x1: windows A, B"
pair zoom_A   "$CACHE"  OMP_NUM_THREADS=3 -- "${COMMON[@]}" "${ZOOM[@]}" "${WA[@]}" --partition 2 2 2
pair zoom_B   "$CACHE"  OMP_NUM_THREADS=3 -- "${COMMON[@]}" "${ZOOM[@]}" "${WB[@]}" --partition 2 2 2
pair zoom3_B  "$CACHE3" OMP_NUM_THREADS=3 -- "${COMMON[@]}" "${ZOOM[@]}" "${WB[@]}" --partition 3 2 1
pair zoom3_D  "$CACHE3" OMP_NUM_THREADS=3 -- "${COMMON[@]}" "${ZOOM[@]}" "${WD[@]}" --partition 3 2 1
echo ">> the deposit's thread modes: one thread, slabs forced, 4 pinned threads without slabs, two partitions at once"
pair thr1   "$CACHE" OMP_NUM_THREADS=1 -- "${COMMON[@]}" "${EXACT[@]}" "${WE[@]}" --partition 2 2 2
pair slabs  "$CACHE" OMP_NUM_THREADS=4 LAMINA_DEPOSIT_SLABS=1 -- "${COMMON[@]}" "${EXACT[@]}" "${WE[@]}" --partition 2 2 2
pair pin4   "$CACHE" OMP_NUM_THREADS=4 LAMINA_DEPOSIT_SLABS=0 LAMINA_DEPOSIT_THREADS=4 -- "${COMMON[@]}" "${ZOOM[@]}" "${WE[@]}" --partition 2 2 2
pair conc2  "$CACHE" OMP_NUM_THREADS=4 -- --periodic --mpc-unit 1 --grid $G --max-concurrent 2 "${ZOOM[@]}" "${WD[@]}" --partition 2 2 2
echo ">> the window load matches a run without any cache"
run "$TMP/nocache_A" "$PS_BIN" "$SNAP" "$TMP/nocache_A" "${COMMON[@]}" "${EXACT[@]}" "${WA[@]}" --partition 2 2 2
same "$TMP/nocache_A" "$TMP/exact_A_win" && echo "  PASS window A: the window load's outputs equal the uncached run's bytes" \
    || { echo "  FAIL window A: the window load differs from the uncached run"; exit 1; }

echo ">> a stack's slices (--ps-no-diagnostics: the deposit by the tetrahedra's faces), windows A, C, D: cached, loaded in full, built new"
STACK=(--exact --field density_a velocity_a --ps-caustics --ps-no-diagnostics --ps-vertex-mass)
for w in A C D; do
    eval "WIN=(\"\${W$w[@]}\")"
    pair "stack_$w" "$CACHE" OMP_NUM_THREADS=3 -- "${COMMON[@]}" "${STACK[@]}" "${WIN[@]}" --partition 2 2 2
    run "$TMP/stack_${w}_new"  "$PS_BIN" "$SNAP" "$TMP/stack_${w}_new" "${COMMON[@]}" "${STACK[@]}" "${WIN[@]}" --partition 2 2 2
    run "$TMP/stack_${w}_loop" env LAMINA_MESH_DEPOSIT=0 "$PS_BIN" "$SNAP" "$TMP/stack_${w}_loop" "${COMMON[@]}" "${STACK[@]}" "${WIN[@]}" --partition 2 2 2
    same "$TMP/stack_${w}_new" "$TMP/stack_${w}_win" || { echo "  FAIL stack_$w: a partition built new gives other bytes than one loaded for the window"; exit 1; }
    "$PY" - "$TMP/stack_${w}_new" "$TMP/stack_${w}_loop" "$LAMINA_TEST_REAL" <<'PYEOF' || { echo "  FAIL stack_$w: not the grids of the loop over the cells"; exit 1; }
import sys, numpy as np
a, b, real = sys.argv[1:]
worst = 0.
for s in ("a_den", "a_vel", "a_streams"):
    x, y = (np.fromfile(f"{r}.{s}", real).astype(float) for r in (a, b))
    worst = max(worst, float(np.abs(x - y).max() / np.abs(y).max()))
apart = float(np.mean(np.fromfile(f"{a}.causticClass", "u2") != np.fromfile(f"{b}.causticClass", "u2")))
print(f"   the loop's grids to {worst:.1e} of their largest value, its caustic classes but in {apart:.1e} of the cells")
sys.exit(not (worst < 1e-5 and apart < 1e-3))
PYEOF
    echo "  PASS stack_$w: a partition built new gives the same bytes, and the loop over the cells the same grids"
done

echo ">> runs that need every cell load in full: no occupancy map, LAMINA_MASS_AUDIT=1, --ps-caustic-cusps"
NOOCC="$TMP/cache_noocc"; mkdir -p "$NOOCC"; cp "$CACHE"/*.tess "$NOOCC"/
for f in "$CACHE"/*; do case "$f" in *.tess|*.tess.occ) ;; *) cp -R "$f" "$NOOCC"/ ;; esac; done
run "$TMP/noocc" env LAMINA_WINDOW_LOAD_PROFILE=1 OMP_NUM_THREADS=3 "$PS_BIN" "$SNAP" "$TMP/noocc" "${COMMON[@]}" "${EXACT[@]}" "${WA[@]}" --partition 2 2 2 --tessellation-cache "$NOOCC"
[ "$(nwin "$TMP/noocc")" = 0 ] && [ "$(nreused "$TMP/noocc")" -ge 1 ] && same "$TMP/exact_A_full" "$TMP/noocc" \
    && echo "  PASS without occupancy maps the cached partitions load in full (same bytes)" \
    || { echo "  FAIL without occupancy maps: $(nwin "$TMP/noocc") window loads, $(nreused "$TMP/noocc") cached (see $TMP/noocc.log)"; exit 1; }
run "$TMP/audit" env LAMINA_WINDOW_LOAD_PROFILE=1 OMP_NUM_THREADS=3 LAMINA_MASS_AUDIT=1 "$PS_BIN" "$SNAP" "$TMP/audit" "${COMMON[@]}" "${EXACT[@]}" "${WA[@]}" --partition 2 2 2 --tessellation-cache "$CACHE"
[ "$(nwin "$TMP/audit")" = 0 ] && [ "$(nreused "$TMP/audit")" -ge 1 ] \
    && echo "  PASS LAMINA_MASS_AUDIT=1 loads the cached partitions in full" \
    || { echo "  FAIL LAMINA_MASS_AUDIT=1 loaded $(nwin "$TMP/audit") partitions window-only"; exit 1; }
run "$TMP/cusps" env LAMINA_WINDOW_LOAD_PROFILE=1 OMP_NUM_THREADS=3 "$PS_BIN" "$SNAP" "$TMP/cusps" "${COMMON[@]}" "${EXACT[@]}" --ps-caustic-cusps "${WA[@]}" --partition 2 2 2 --tessellation-cache "$CACHE"
[ "$(nwin "$TMP/cusps")" = 0 ] && [ "$(nreused "$TMP/cusps")" -ge 1 ] \
    && echo "  PASS --ps-caustic-cusps loads the cached partitions in full" \
    || { echo "  FAIL --ps-caustic-cusps loaded $(nwin "$TMP/cusps") partitions window-only"; exit 1; }
# a window load leaves the cache as it was: every tessellation and map unchanged
[ "$(cat "$CACHE"/*.tess "$CACHE"/*.tess.occ | cksum)" = "$sum0" ] \
    && echo "  PASS the window runs left the cached tessellations and maps unchanged" \
    || { echo "  FAIL the window runs changed the cache"; exit 1; }
echo "ps_window_load_check: ALL PASS"
