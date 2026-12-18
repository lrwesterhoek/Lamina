#!/bin/bash
# The volume-only exact deposit's cell volumes from the faces in projection (exact_proj.h, LAMINA_TEST_EXACT_R3D=0, the default)
# against r3d's clipping (LAMINA_TEST_EXACT_R3D=1): the same grids to float rounding, the same counts and flags but in grazed
# cells, the same mass; a window and a partition split give the same cells as the full run.
#   J1  density, '.streams' (exact multiplicity), gradient: projection vs r3d to float rounding (peak-rel < 1e-5)
#   J2  '.tetTouch', '.caustic', '.causticClass', '.hidden_streams': projection vs r3d differ in at most 1e-4 of the cells
#   J3  the total mass: projection vs r3d to 1e-6
#   J4  a window, a seam window and a 2x2x2 split window == the projection's full run (counts and flags identical bytes)
#   J5  a 2x2x2 split full run == the one-domain full run: counts and flags identical bytes, sums to float rounding (as r3d's)
#   J6  with velocity (order-1 moments) and with the dispersion (order 2): projection vs r3d to float rounding (the
#       dispersion, E[v^2] - E[v]^2, to 1e-3 of its peak), counts and flags but in grazed cells; a window and a seam window
#       of the order-2 run == its full run
#   J7  a window across the z seam == the full run; and the windows' column skip (exact_proj.h SlabFoot) changes no byte:
#       each window with LAMINA_TEST_EXACT_NO_FOOTPRINT=1 gives the same files
# Usage: tests/ps_exact_proj_check.sh [--no-build]   (--no-build is accepted and ignored)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
precision_require "$PS_BIN"
[ -x "$PS_BIN" ] || { echo "FAIL: $PS_BIN is not built"; exit 1; }
TMP="${LAMINA_TEST_TMP}/exact_proj_check"
mkdir -p "$TMP"
SNAP="$TMP/waves.hdf5"
[ -f "$SNAP" ] || "$PY" tests/generate_ps_test_data.py --out "$SNAP" --n 32 --box 100 --seed 9 --crossed-waves >/dev/null || { echo "FAIL data gen"; exit 1; }
G=64
# volume only: density, the multiplicity and counts, the caustics, the per-tetrahedron gradient (LAMINA_GPU=0: the CPU's deposit)
BASE=(--grid $G --periodic --mpc-unit 1 --field density gradient --ps-caustics --per-tet-gradient --exact --max-concurrent 1
      --ps-tet-touch)   # (a whole-box run's '.tetTouch' is opt-in; J2 compares it)
WA=(--grid-window 12.5 37.5 62.5 81.25 46.875 48.4375)
WB=(--grid-window 87.5 112.5 62.5 81.25 46.875 48.4375)
WZ=(--grid-window 12.5 37.5 62.5 81.25 96.875 103.125)   # across the z seam: z cells 62, 63, 0, 1
run() { local out="$1"; shift; local t0=$SECONDS; env LAMINA_GPU=0 "$@" > "$out.log" 2>&1 || { echo "FAIL: $* (see $out.log)"; exit 1; }; echo "   $(basename "$out"): $((SECONDS - t0)) s"; }
echo ">> volume-only exact deposits: projection (default) and r3d, full, windows, a 2x2x2 split"
run "$TMP/proj"      "$PS_BIN" "$SNAP" "$TMP/proj"      "${BASE[@]}"
run "$TMP/r3d"       env LAMINA_TEST_EXACT_R3D=1 "$PS_BIN" "$SNAP" "$TMP/r3d" "${BASE[@]}"
run "$TMP/proj_win"  "$PS_BIN" "$SNAP" "$TMP/proj_win"  "${BASE[@]}" "${WA[@]}"
run "$TMP/proj_seam" "$PS_BIN" "$SNAP" "$TMP/proj_seam" "${BASE[@]}" "${WB[@]}"
run "$TMP/proj_part" "$PS_BIN" "$SNAP" "$TMP/proj_part" "${BASE[@]}" --partition 2 2 2
run "$TMP/proj_partwin" "$PS_BIN" "$SNAP" "$TMP/proj_partwin" "${BASE[@]}" --partition 2 2 2 "${WA[@]}"
run "$TMP/proj_zseam" "$PS_BIN" "$SNAP" "$TMP/proj_zseam" "${BASE[@]}" "${WZ[@]}"
# (the column skip on and off at 128^3 too: there the tetrahedra span 4-5 cells, past its size gate)
BASE128=("${BASE[@]}"); BASE128[1]=128
for w in win seam zseam; do
    case $w in win) W=("${WA[@]}");; seam) W=("${WB[@]}");; zseam) W=("${WZ[@]}");; esac
    run "$TMP/proj_${w}_nofoot" env LAMINA_TEST_EXACT_NO_FOOTPRINT=1 "$PS_BIN" "$SNAP" "$TMP/proj_${w}_nofoot" "${BASE[@]}" "${W[@]}"
    run "$TMP/p128_${w}" "$PS_BIN" "$SNAP" "$TMP/p128_${w}" "${BASE128[@]}" "${W[@]}"
    run "$TMP/p128_${w}_nofoot" env LAMINA_TEST_EXACT_NO_FOOTPRINT=1 "$PS_BIN" "$SNAP" "$TMP/p128_${w}_nofoot" "${BASE128[@]}" "${W[@]}"
done
echo ">> with velocity (order-1 moments) and the dispersion (order 2): projection and r3d"
V1=(--grid $G --periodic --mpc-unit 1 --field density velocity --ps-caustics --per-tet-gradient --exact --max-concurrent 1 --ps-tet-touch)
V2=(--grid $G --periodic --mpc-unit 1 --field density velocity dispersion gradient --ps-caustics --per-tet-gradient --exact --max-concurrent 1 --ps-tet-touch)
run "$TMP/vel1"     "$PS_BIN" "$SNAP" "$TMP/vel1" "${V1[@]}"
run "$TMP/vel0"     env LAMINA_TEST_EXACT_R3D=1 "$PS_BIN" "$SNAP" "$TMP/vel0" "${V1[@]}"
run "$TMP/disp1"    "$PS_BIN" "$SNAP" "$TMP/disp1" "${V2[@]}"
run "$TMP/disp0"    env LAMINA_TEST_EXACT_R3D=1 "$PS_BIN" "$SNAP" "$TMP/disp0" "${V2[@]}"
run "$TMP/disp1win" "$PS_BIN" "$SNAP" "$TMP/disp1win" "${V2[@]}" "${WA[@]}"
run "$TMP/disp1seam" "$PS_BIN" "$SNAP" "$TMP/disp1seam" "${V2[@]}" "${WB[@]}"
run "$TMP/disp1zseam" "$PS_BIN" "$SNAP" "$TMP/disp1zseam" "${V2[@]}" "${WZ[@]}"
run "$TMP/disp1zseam_nofoot" env LAMINA_TEST_EXACT_NO_FOOTPRINT=1 "$PS_BIN" "$SNAP" "$TMP/disp1zseam_nofoot" "${V2[@]}" "${WZ[@]}"

"$PY" - "$TMP" "$G" <<'PYEOF'
import numpy as np, sys
import os as _os; REAL = np.dtype(_os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh
from pathlib import Path
tmp = Path(sys.argv[1]); G = int(sys.argv[2])
fails = 0
def say(ok, msg):
    global fails
    print(f"  {'PASS' if ok else 'FAIL'} {msg}"); fails += not ok
def grid(prefix, name, ncomp=1, shape=(G, G, G)):
    p = tmp / f"{prefix}.{name}"
    n = int(np.prod(shape)) * ncomp
    if not p.is_file():
        return None
    dt = REAL if p.stat().st_size == n * REAL.itemsize else None
    if dt is None:
        for cand in (np.dtype(np.uint32), np.dtype(np.uint16), np.dtype(np.uint8), np.dtype(np.int32)):
            if p.stat().st_size == n * cand.itemsize:
                dt = cand; break
    if dt is None:
        return None
    return np.fromfile(p, dtype=dt).reshape(tuple(shape) + ((ncomp,) if ncomp > 1 else ()))
SUMMED = (("den", 1), ("streams", 1), ("velGrad", 9))
COUNTS = ("tetTouch", "caustic", "causticClass", "hidden_streams")
# J1, J2, J3: projection vs r3d
for name, nc in SUMMED:
    a, b = grid("r3d", name, nc), grid("proj", name, nc)
    if a is None or b is None:
        say(False, f"J1 {name}: missing or wrongly sized"); continue
    a = a.astype(float); b = b.astype(float)
    p = float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-30))
    say(p < 1e-5, f"J1 {name:15s} projection vs r3d peak-rel={p:.2e} (< 1e-5)")
for name in COUNTS:
    a, b = grid("r3d", name), grid("proj", name)
    if a is None or b is None:
        say(False, f"J2 {name}: missing or wrongly sized"); continue
    n = int(np.count_nonzero(a != b)); fr = n / a.size
    say(fr <= 1e-4, f"J2 {name:15s} projection vs r3d: {n} of {a.size} cells differ ({fr:.1e} <= 1e-4)")
a, b = grid("r3d", "den").astype(float).sum(), grid("proj", "den").astype(float).sum()
say(abs(a - b) <= 1e-6 * abs(a), f"J3 total mass: projection {b:.9e} vs r3d {a:.9e} (rel {abs(a - b) / abs(a):.1e} <= 1e-6)")
# J4: windows == the projection's full run
def window_of(full, lo, dims):
    idx = [np.arange(lo[d], lo[d] + dims[d]) % full.shape[d] for d in range(3)]
    return full[np.ix_(*idx)]
LO, SEAM, DIMS = (8, 40, 30), (56, 40, 30), (16, 12, 1)
for tag, full_p, win_p, lo in (("window", "proj", "proj_win", LO), ("seam window", "proj", "proj_seam", SEAM),
                               ("2x2x2 window", "proj_part", "proj_partwin", LO)):
    for name, nc in SUMMED + tuple((c, 1) for c in COUNTS):
        f = grid(full_p, name, nc); w = grid(win_p, name, nc, DIMS)
        if f is None or w is None:
            say(False, f"J4 {tag} {name}: missing or wrongly sized"); continue
        a = window_of(f, lo, DIMS)
        if name in COUNTS:
            say(np.array_equal(a, w), f"J4 {tag} == full {name:15s} identical bytes")
        else:
            p = float(np.abs(a.astype(float) - w).max() / max(np.abs(a).max(), 1e-30))
            say(p < 1e-5, f"J4 {tag} == full {name:15s} peak-rel={p:.2e} (< 1e-5)")
# J5: a 2x2x2 split full run == the one-domain run (a split moves the sums by an ulp, r3d's as well)
for name, nc in SUMMED + tuple((c, 1) for c in COUNTS):
    a, b = grid("proj", name, nc), grid("proj_part", name, nc)
    if a is None or b is None:
        say(False, f"J5 {name}: missing or wrongly sized"); continue
    if name in COUNTS:
        say(np.array_equal(a, b), f"J5 2x2x2 split == one domain {name:15s} identical bytes")
    else:
        p = float(np.abs(a.astype(float) - b).max() / max(np.abs(a).max(), 1e-30))
        say(p < 1e-6, f"J5 2x2x2 split == one domain {name:15s} peak-rel={p:.2e} (< 1e-6)")
# J6: with velocity (order 1) and the dispersion (order 2)
MOMENTS = (("den", 1, 1e-5), ("vel", 3, 1e-5), ("streams", 1, 1e-5), ("velDisp", 1, 1e-3), ("velDispTensor", 6, 1e-3),
           ("velGrad", 9, 1e-5))
for tag, a_p, b_p in (("order 1", "vel0", "vel1"), ("order 2", "disp0", "disp1")):
    for name, nc, tol in MOMENTS:
        a, b = grid(a_p, name, nc), grid(b_p, name, nc)
        if a is None and b is None:
            continue                      # (not a grid of this run)
        if a is None or b is None:
            say(False, f"J6 {tag} {name}: missing or wrongly sized"); continue
        p = float(np.abs(a.astype(float) - b).max() / max(np.abs(a).max(), 1e-30))
        say(p < tol, f"J6 {tag} {name:15s} projection vs r3d peak-rel={p:.2e} (< {tol:g})")
    for name in COUNTS:
        a, b = grid(a_p, name), grid(b_p, name)
        if a is None or b is None:
            say(False, f"J6 {tag} {name}: missing or wrongly sized"); continue
        n = int(np.count_nonzero(a != b)); fr = n / a.size
        say(fr <= 1e-4, f"J6 {tag} {name:15s} projection vs r3d: {n} of {a.size} cells differ ({fr:.1e} <= 1e-4)")
for tag, win_p, lo in (("window", "disp1win", LO), ("seam window", "disp1seam", SEAM)):
    for name, nc, tol in MOMENTS:
        f = grid("disp1", name, nc); w = grid(win_p, name, nc, DIMS)
        if f is None or w is None:
            say(False, f"J6 order-2 {tag} {name}: missing or wrongly sized"); continue
        a = window_of(f, lo, DIMS)
        p = float(np.abs(a.astype(float) - w).max() / max(np.abs(a).max(), 1e-30))
        say(p < tol, f"J6 order-2 {tag} == full {name:15s} peak-rel={p:.2e} (< {tol:g})")
    for name in COUNTS:
        f = grid("disp1", name); w = grid(win_p, name, 1, DIMS)
        ok = f is not None and w is not None and np.array_equal(window_of(f, lo, DIMS), w)
        say(ok, f"J6 order-2 {tag} == full {name:15s} identical bytes")
# J7: across the z seam, and the column skip on and off
ZSEAM, ZDIMS = (8, 40, 62), (16, 12, 4)
for name, nc in SUMMED + tuple((c, 1) for c in COUNTS):
    f = grid("proj", name, nc); w = grid("proj_zseam", name, nc, ZDIMS)
    if f is None or w is None:
        say(False, f"J7 z-seam window {name}: missing or wrongly sized"); continue
    a = window_of(f, ZSEAM, ZDIMS)
    if name in COUNTS:
        say(np.array_equal(a, w), f"J7 z-seam window == full {name:15s} identical bytes")
    else:
        p = float(np.abs(a.astype(float) - w).max() / max(np.abs(a).max(), 1e-30))
        say(p < 1e-5, f"J7 z-seam window == full {name:15s} peak-rel={p:.2e} (< 1e-5)")
for on, off in (("proj_win", "proj_win_nofoot"), ("proj_seam", "proj_seam_nofoot"), ("proj_zseam", "proj_zseam_nofoot"),
                ("disp1zseam", "disp1zseam_nofoot"), ("p128_win", "p128_win_nofoot"), ("p128_seam", "p128_seam_nofoot"),
                ("p128_zseam", "p128_zseam_nofoot")):
    files = sorted(q.name[len(on) + 1:] for q in tmp.glob(on + ".*") if not q.name.endswith(".log"))
    same = [n for n in files if (tmp / f"{off}.{n}").is_file()
            and (tmp / f"{on}.{n}").read_bytes() == (tmp / f"{off}.{n}").read_bytes()]
    say(len(files) > 2 and len(same) == len(files),
        f"J7 {on}: column skip on == off, {len(same)} of {len(files)} files identical bytes")
print("ps_exact_proj_check:", "ALL PASS" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
PYEOF
