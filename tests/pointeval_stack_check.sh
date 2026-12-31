#!/usr/bin/env bash
# ./lamina stack, both methods, on the crossed-waves test snapshot.
#   E1  --method exact over the whole box, in runs of 5 slices, stopped after 7 and resumed: every slice of every field
#       equals the full exact grid's cells (density, streams, caustic bit for bit; velocity, sigma_3D, velDiv to float
#       rounding), and the run takes the partition split already in the tessellation cache
#   E2  the exact stack's mean over all slices is the full grid's mean along the axis (the slabs tile the box)
#   E3  an exact sub-stack (--window, --range) along x equals the matching block of a full grid of the same cells
#   E4  a --window whose cells do not tile the box is refused for exact averages, with the way that takes it: --method point
#   E5  a stack folder of the other method is refused (exit 3), and a sidecar written before '--method' reads as point
#   E6  stream counts above the cap (65535; lowered to 1 here) are stored capped and kept exactly in streams.u16.over:
#       an exact stack's slices, rows and columns (also from the column copy) read the full grid's counts, and a point
#       stack's read the counts of an uncapped run
#   E7  one sweep of the box (the default; E1-E6 name a '--slices-per-run', so they check the window runs) equals the full
#       exact grid along z, x and y and in a sub-window, densities to float rounding and the counts and classes exactly,
#       and with every field at once the velocity, sigma_3D and velDiv too; stopped after 7 slices and resumed, on one
#       thread, with the particles on disk, or with other planes and partitions held it gives the same stack; counts above
#       the cap go to the overflow file; '--window-runs' and too little memory take the window runs; a stack that takes
#       several sweeps tells of each and, stopped between two of them before any slice is whole, goes on after them
#   E8  the time of each finished stack is kept, by the way it was made, for the app's expected times; not of one that
#       found its tessellations built
#   E9  a stopped stack goes on with its own snapshot and initial positions only (also when the snapshot got more columns),
#       and is refused (exit 3) when another file is at either path; a stack.json that does not name the files only warns
#   E10 without '--method' a stopped stack goes on with its own method, given its folder or in the usual one beside the
#       snapshot, and a new stack is exact
# Usage: tests/pointeval_stack_check.sh [--no-build]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"

TMP="${LAMINA_TEST_TMP}/pointeval_stack"
rm -rf "${TMP}"
mkdir -p "${TMP}"
CACHE="$(mktemp -d "${TMPDIR:-/tmp}/dtfe-stack-tess.XXXXXX")"   # a local, non-synced volume, as the cache needs
trap 'rm -rf "${CACHE}"' EXIT
export LAMINA_CACHE_DIR="${TMP}/lamina"
SNAP="${TMP}/snap.hdf5"
BARE=(./lamina stack --combined "${SNAP}" --mpc-unit 1 --padding 15 --binary "${PS_BIN}" --no-caffeinate)
TOOL=("${BARE[@]}" --cache "${CACHE}")

echo "============================================================"
echo " stack tool: point and exact methods"
echo "============================================================"
build_target "${1:-}" PS-DTFE "${PS_OBJ}"
build_target "${1:-}" lamina o_lamina
precision_require "${PS_BIN}"
[ -x "${PS_BIN}" ] || { echo "FAIL: ${PS_BIN} not built"; exit 1; }
[ -x ./lamina ] || { echo "FAIL: ./lamina not built (make lamina)"; exit 1; }

"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP}" --n 32 --box 100 --amplitude-factor 1.5 \
    --crossed-waves >/dev/null

ref() {  # $1 = output root, $2 = grid "nx ny nz", rest = fields and switches
    local out="$1" grid="$2"; shift 2
    set +e
    # shellcheck disable=SC2086
    "${PS_BIN}" "${SNAP}" "${out}" --grid ${grid} --periodic --exact --ps-vertex-mass --input-format 105 --mpc-unit 1 \
        --padding 15 --partition 2 2 2 --tessellation-cache "${CACHE}" --verbose 1 "$@" > "${out}.log" 2>&1
    local rc=$?
    set -e
    die_on_failed_run "$rc" "${out}.log"
}
echo ">> full exact grids (64x64x32 every field, 32x64x64 density): the references, and the cached partitions"
# (E1 asks for the bytes: the window runs cut every tetrahedron by itself, so this one must too)
export LAMINA_MESH_DEPOSIT=0
ref "${TMP}/ref" "64 64 32" --field density_a velocity_a dispersion_a gradient_a --ps-caustics --face-gradient \
    --ps-no-mass-flux --ps-no-stream-average
unset LAMINA_MESH_DEPOSIT
ref "${TMP}/ref2" "32 64 64" --field density_a --ps-caustics

ALL=(density streams caustic velocity dispTrace velDiv)
echo ">> E1: exact stack of 32 slices of 64^2 in runs of 5: 7 slices, then the rest"
set +e
"${TOOL[@]}" --method exact --nu 64 --slices 32 --fields "${ALL[@]}" --slices-per-run 5 --max-slices 7 \
    -o "${TMP}/E" > "${TMP}/E1a.log" 2>&1
rc1=$?
"${TOOL[@]}" --method exact --nu 64 --slices 32 --fields "${ALL[@]}" --slices-per-run 5 \
    -o "${TMP}/E" > "${TMP}/E1b.log" 2>&1
rc2=$?
set -e
die_on_failed_run "$rc1" "${TMP}/E1a.log" "lamina stack"
die_on_failed_run "$rc2" "${TMP}/E1b.log" "lamina stack"
agrep "E1 the run takes the cached 2 x 2 x 2 split" "partitions 2 x 2 x 2 from" "${TMP}/E1a.log"
agrep "E1 the second invocation goes on with the 25 slices left" "25 of 32 slices to compute" "${TMP}/E1b.log"

echo ">> E3: exact sub-stack along x (y, z window 25..75 at 32 pixels, x range 0..50 at 16 slices)"
set +e
"${TOOL[@]}" --method exact --axis x --nu 32 --slices 16 --window 25 75 25 75 --range 0 50 \
    --slices-per-run 6 -o "${TMP}/S" > "${TMP}/E3.log" 2>&1
rc=$?
set -e
die_on_failed_run "$rc" "${TMP}/E3.log" "lamina stack"

echo ">> E4, E5: refusals"
set +e
E4=("${TOOL[@]}" --nu 31 --slices 16 --window 25 75 25 75 --estimate)
"${E4[@]}" --method exact > "${TMP}/E4.log" 2>&1; rc4=$?
"${E4[@]}" > "${TMP}/E4n.log" 2>&1; rc4="${rc4} $?"
"${E4[@]}" --method point > "${TMP}/E4p.log" 2>&1; rc4="${rc4} $?"
"${TOOL[@]}" --method point --nu 64 --slices 32 --fields "${ALL[@]}" -o "${TMP}/E" > "${TMP}/E5.log" 2>&1
rc5=$?
"${TOOL[@]}" --method point --nu 64 --slices 32 --partition 2 --max-slices 1 -o "${TMP}/P" > "${TMP}/P1.log" 2>&1
rcp1=$?
set -e
die_on_failed_run "$rcp1" "${TMP}/P1.log" "lamina stack"
"${PY}" - "${TMP}/P/stack.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
s.pop("method")                      # as a stack written before '--method'
json.dump(s, open(sys.argv[1], "w"))
PY
set +e
"${TOOL[@]}" --nu 64 --slices 32 --partition 2 --max-slices 1 -o "${TMP}/P" > "${TMP}/P2.log" 2>&1
rcp2=$?
set -e
echo ">> E10: stacks without '--method'"
beside="${TMP}/pointeval_stack_z64x32"
set +e
"${TOOL[@]}" --method point --nu 64 --slices 32 --partition 2 --max-slices 1 > "${TMP}/E10a.log" 2>&1
rc10a=$?
"${TOOL[@]}" --nu 64 --slices 32 --partition 2 --max-slices 1 > "${TMP}/E10b.log" 2>&1
rc10b=$?
"${TOOL[@]}" --nu 64 --slices 32 --fields density --max-slices 1 -o "${TMP}/N" > "${TMP}/E10c.log" 2>&1
rc10c=$?
set -e
check_ok "E10 a stopped point stack beside the snapshot goes on as one (exits ${rc10a} ${rc10b})" \
    "$([ "${rc10a}${rc10b}" = 00 ] && has "${TMP}/E10b.log" "2/32 slices written" && [ -d "${beside}" ] && [ ! -e "${TMP}/exact_stack_z64x32" ] && echo 1 || echo 0)"
check_ok "E10 a new stack is exact (exit ${rc10c})" "$([ "${rc10c}" = 0 ] && grep -qE '"method": *"exact"' "${TMP}/N/stack.json" && echo 1 || echo 0)"
echo ">> E6: stream counts above the cap (lowered to 1: the waves' 3-stream cells) kept exactly"
set +e
LAMINA_STACK_STREAMS_CAP=1 "${TOOL[@]}" --method exact --nu 64 --slices 32 --fields density streams \
    --slices-per-run 8 -o "${TMP}/C" > "${TMP}/E6.log" 2>&1
rc6=$?
LAMINA_STACK_STREAMS_CAP=1 "${TOOL[@]}" --method point --nu 64 --slices 32 --partition 2 --max-slices 2 \
    -o "${TMP}/Q" > "${TMP}/E6q.log" 2>&1
rc6q=$?
set -e
die_on_failed_run "$rc6" "${TMP}/E6.log" "lamina stack"
die_on_failed_run "$rc6q" "${TMP}/E6q.log" "lamina stack"
agrep "E6 the log says how many counts went to the overflow file" "above 1 .exact in the .over file" "${TMP}/E6.log"
echo ">> E7: exact stacks in one sweep"
sweep() {  # $1 = name, rest = options and environment settings (NAME=value first)
    local name="$1" env=(); shift
    while [[ "${1:-}" == *=* && "$1" != -* ]]; do env+=("$1"); shift; done
    set +e
    env ${env[@]+"${env[@]}"} "${TOOL[@]}" --method exact "$@" -o "${TMP}/${name}" > "${TMP}/${name}.log" 2>&1
    local rc=$?
    set -e
    die_on_failed_run "$rc" "${TMP}/${name}.log" "lamina stack"
}
SW="one PS-DTFE run for"
sweep V --nu 64 --slices 32
agrep "E7 the default is one sweep" "${SW} 32 slices" "${TMP}/V.log"
sweep Vr --nu 64 --slices 32 --max-slices 7
sweep Vr --nu 64 --slices 32
agrep "E7 the second invocation sweeps the 25 slices left" "${SW} 25 slices" "${TMP}/Vr.log"
sweep Vt OMP_NUM_THREADS=1 --nu 64 --slices 32
sweep Vp LAMINA_STACK_PLANES=16 LAMINA_STACK_PARTITIONS=3 --nu 64 --slices 32
sweep W --nu 64 --slices 32 --fields "${ALL[@]}"
agrep "E7 every field in one sweep" "${SW} 32 slices" "${TMP}/W.log"
sweep Wr --nu 64 --slices 32 --fields "${ALL[@]}" --max-slices 9
sweep Wr --nu 64 --slices 32 --fields "${ALL[@]}"
sweep Vx --axis x --nu 64 --slices 32
sweep Vy --axis y --nu 32 --slices 32 --window 50 100 25 75 --range 25 75
sweep Vc LAMINA_STACK_STREAMS_CAP=1 --nu 64 --slices 32 --fields density streams
agrep "E7 the log says how many counts went to the overflow file" "above 1 .exact in the .over file" "${TMP}/Vc.log"
sweep Vw --nu 64 --slices 32 --window-runs --max-slices 2
for f in speed accuracy; do sweep "Vf_${f}" --nu 64 --slices 32 --favor "${f}"; done
check_ok "E7 '--favor' of an older script is accepted and changes nothing" \
    "$(for f in speed accuracy; do has "${TMP}/Vf_${f}.log" "${SW} 32 slices" \
         && cmp -s "${TMP}/V/density.f32" "${TMP}/Vf_${f}/density.f32" || { echo 0; exit; }; done; echo 1)"
sweep Vg --nu 64 --slices 32 --gpu-split share --gpu-share 0.4
check_ok "E7 '--gpu-split' and '--gpu-share' of an older script: one line says that the stack is made on the CPU, the same bytes" \
    "$([ "$(grep -axcF "the GPU deposit was removed: this runs on the CPU" "${TMP}/Vg.log")" = 1 ] && has "${TMP}/Vg.log" "${SW} 32 slices" \
         && cmp -s "${TMP}/V/density.f32" "${TMP}/Vg/density.f32" && echo 1 || echo 0)"
sweep Vm LAMINA_MEM_BUDGET_GB=0.01 --nu 64 --slices 32
sweep Vq LAMINA_MEM_BUDGET_GB=0.001 --nu 64 --slices 32 --max-slices 1
if [ "${LAMINA_TEST_PRECISION:-single}" != double ]; then
    few=(--nu 64 --slices 32 --fields "${ALL[@]}")
    sweep Ws LAMINA_MEM_BUDGET_GB=0.045 "${few[@]}"
    check_ok "E7 several sweeps: a line tells of each, and the log of the run speaks of one run" \
        "$([ "$(grep -acE '^sweep [0-9]+/[0-9]+ [|] [0-9]+/32 written' "${TMP}/Ws.log")" -gt 2 ] && has "${TMP}/Ws/exact.log" "  32 slices in one run" && echo 1 || echo 0)"
    LAMINA_MEM_BUDGET_GB=0.045 "${PY}" - "${TOOL[@]}" --method exact "${few[@]}" -o "${TMP}/Wt" > "${TMP}/Wt.log" 2>&1 <<'PY'
import signal, subprocess, sys
p = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
    if line.startswith("sweep 2/"):
        p.send_signal(signal.SIGINT)
p.wait()
PY
    check_ok "E7 ... stopped after two sweeps: no slice is whole" "$(! od -An -v -tu1 "${TMP}/Wt/done.u8" | grep -q '[1-9]' && [ -f "${TMP}/Wt/rows.begun" ] && echo 1 || echo 0)"
    sweep Wt "${few[@]}"
    agrep "E7 ... the next run has their rows" "rows of slices 0 to 31 are there from a run that was stopped" "${TMP}/Wt/exact.log"
    check_ok "E7 ... and no file of them is left" "$([ ! -e "${TMP}/Wt/rows.begun" ] && [ ! -e "${TMP}/Ws/rows.begun" ] && echo 1 || echo 0)"
fi
why="one sweep would take"   # (the sweep is of the single-precision programs: the double ones always leave the stack to the window runs)
[ "${LAMINA_TEST_PRECISION:-single}" != double ] || why="the double-precision build has no sweep"
agrep "E7 with too little memory the window runs make the stack" "the sweep cannot make this stack: ${why}" "${TMP}/Vm.log"
agrep "E7 ... and where it does not even hold the particles they stay on the disk" "the sweep cannot make this stack: ${why}" "${TMP}/Vq.log"
[ "${LAMINA_TEST_PRECISION:-single}" = double ] || agrep "E7 ... as the program's log says" "particle store: the list of 32768 particles" "${TMP}/Vq/exact.log"
check_ok "E7 --window-runs makes no sweep, nor does --slices-per-run" \
    "$(! has "${TMP}/Vw.log" "${SW}" && ! has "${TMP}/E1a.log" "${SW}" && echo 1 || echo 0)"
echo ">> E8: a stack of points and one of window runs, each with a cache of its own, then again with the tessellations there"
mv "${LAMINA_CACHE_DIR}/run-times.jsonl" "${LAMINA_CACHE_DIR}/run-times.jsonl.E7"
for n in 1 2; do
    set +e
    { "${BARE[@]}" --cache "${CACHE}/points" --method point --nu 64 --slices 32 --partition 2 --max-slices 1 -o "${TMP}/T${n}" \
      && "${BARE[@]}" --cache "${CACHE}/runs" --method exact --window-runs --nu 64 --slices 32 --max-slices 2 -o "${TMP}/U${n}"; } \
        > "${TMP}/E8${n}.log" 2>&1
    rc=$?
    set -e
    die_on_failed_run "$rc" "${TMP}/E8${n}.log" "lamina stack"
done
mv "${LAMINA_CACHE_DIR}/run-times.jsonl" "${LAMINA_CACHE_DIR}/run-times.jsonl.E8"
echo ">> E9: a stopped stack whose snapshot or initial positions are replaced"
cat > "${TMP}/e9.py" <<'PY'
import json, os, sys
import h5py, numpy as np
what, d = sys.argv[1], sys.argv[2]
snap, ics, side = f"{d}/snap9.hdf5", f"{d}/ics9.hdf5", f"{d}/R/stack.json"
def keep_time(path, change):
    t = os.stat(path)
    change()
    os.utime(path, ns=(t.st_atime_ns, t.st_mtime_ns))
def scale(path, z=None):                      # another state of the same particles, in a file of the same size
    with h5py.File(path, "r+") as f:
        f["PartType1/Coordinates"][...] = f["PartType1/Coordinates"][...] * 0.999
        if z is not None:
            f["Header"].attrs["Redshift"] = z
def column():
    with h5py.File(snap, "r+") as f:
        f["PartType1/Extra"] = np.zeros(len(f["PartType1/Coordinates"]), dtype="f4")
if what == "make":
    with h5py.File(f"{d}/snap.hdf5") as f, h5py.File(snap, "w") as s, h5py.File(ics, "w") as i:
        for o in (s, i):
            f.copy("Header", o)
            for k in ("Coordinates", "Velocities", "ParticleIDs"):
                src = "InitialCoordinates" if o is i and k == "Coordinates" else k
                f.copy(f"PartType1/{src}", o, name=f"PartType1/{k}")
elif what == "column":
    keep_time(snap, column)
elif what == "snapshot":
    scale(snap)
elif what == "ics":
    scale(ics)
elif what == "redshift":                      # (the file's time kept: the header tells)
    keep_time(snap, lambda: scale(snap, 1.0))
elif what == "old":                           # a stack.json without the files' stamps
    j = json.load(open(side))
    j = {k: v for k, v in j.items() if not k.endswith("_stamp")}
    json.dump(j, open(side, "w"))
PY
nine() {  # $1 = log name, $2 = change made first; prints the exit code
    "${PY}" "${TMP}/e9.py" "$2" "${TMP}"
    set +e
    ./lamina stack --combined "${TMP}/snap9.hdf5" --ics "${TMP}/ics9.hdf5" --mpc-unit 1 --padding 15 --binary "${PS_BIN}" \
        --no-caffeinate --cache "${CACHE}/nine" --method exact --nu 32 --slices 16 --fields density --max-slices 2 \
        -o "${TMP}/R" > "${TMP}/E9$1.log" 2>&1
    local rc=$?
    set -e
    echo "$rc"
}
r1="$(nine a make)"; r2="$(nine b none)"; r3="$(nine c column)"
check_ok "E9 the same files, and a snapshot with one more column: the stack goes on (exits ${r1} ${r2} ${r3})" \
    "$([ "${r1}${r2}${r3}" = 000 ] && has "${TMP}/E9c.log" "6/16 slices written" && ! has "${TMP}/E9c.log" "does not say" && echo 1 || echo 0)"
r1="$(nine d redshift)"
check_ok "E9 a snapshot of another redshift is refused (exit ${r1})" \
    "$([ "$r1" = 3 ] && has "${TMP}/E9d.log" "redshift: the folder has" && echo 1 || echo 0)"
rm -rf "${TMP}/R"; r1="$(nine e none)"; r2="$(nine f snapshot)"
check_ok "E9 another snapshot at the same path is refused (exit ${r2})" "$([ "${r1}${r2}" = 03 ] && has "${TMP}/E9f.log" "snapshot: the file at" && echo 1 || echo 0)"
rm -rf "${TMP}/R"; r1="$(nine g none)"; r2="$(nine h ics)"
check_ok "E9 other initial positions at the same path are refused (exit ${r2})" \
    "$([ "${r1}${r2}" = 03 ] && has "${TMP}/E9h.log" "initial_positions: the file at" && echo 1 || echo 0)"
r1="$(nine i old)"
check_ok "E9 a stack.json that does not name the files warns and goes on (exit ${r1})" \
    "$([ "$r1" = 0 ] && has "${TMP}/E9i.log" "does not say which files" && has "${TMP}/E9i.log" "4/16 slices written" && echo 1 || echo 0)"
ref "${TMP}/refx" "32 64 64" --field density_a --ps-caustics
ref "${TMP}/refy" "64 64 64" --field density_a --ps-caustics

check_ok "E4 a window that does not tile the box is refused, also without --method; the message names --method point, which takes it (exits ${rc4})" \
    "$([ "$rc4" = "1 1 0" ] && has "${TMP}/E4.log" "do not tile the box" && has "${TMP}/E4n.log" "or --method point, which takes any window" && echo 1 || echo 0)"
check_ok "E5 the point method refuses the exact stack's folder (exit 3)" "$([ "$rc5" -eq 3 ] && has "${TMP}/E5.log" "method: the folder has 'exact'" && echo 1 || echo 0)"
check_ok "E5 a sidecar without 'method' goes on as a point stack, also where the command does not name one" "$([ "$rcp2" -eq 0 ] && has "${TMP}/P2.log" "2/32 slices written" && echo 1 || echo 0)"

set +e
"${PY}" - "${TMP}" <<'PY'
import json
import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "python")
from dtfelib.pointstack import PointStack
tmp = Path(sys.argv[1])
DOUBLE = os.environ.get("LAMINA_TEST_PRECISION") == "double"
real = np.float64 if __import__("os").environ.get("LAMINA_TEST_REAL") == "float64" else np.float32
fails = 0
def ok(label, cond):
    global fails
    print(f"   {'OK  ' if cond else 'FAIL'} {label}")
    fails += 0 if cond else 1
def grid(root, sfx, shape, comps=1):
    return np.fromfile(tmp / f"{root}.{sfx}", dtype=real).reshape(shape + ((comps,) if comps > 1 else ())).astype(np.float64)
def zyx(g):           # a grid (x, y, z[, c]) as a z stack (w = z, v = y, u = x)
    return np.transpose(g, (2, 1, 0) + ((3,) if g.ndim == 4 else ()))
E = PointStack(tmp / "E")
sh = (64, 64, 32)
want = {
    "density":   zyx(grid("ref", "a_den", sh)),
    "streams":   np.minimum(np.rint(zyx(grid("ref", "a_streams", sh))), 65535),
    "caustic":   (np.rint(zyx(grid("ref", "causticClass", sh))).astype(np.int64) & 0xFF),
    "velocity":  zyx(grid("ref", "a_vel", sh, 3)),
    "dispTrace": np.sqrt(np.maximum(zyx(grid("ref", "a_velDisp", sh)), 0.0)),
    "velDiv":    (lambda g: g[..., 0] + g[..., 4] + g[..., 8])(zyx(grid("ref", "a_velGrad", sh, 9))),
}
ok("E1 the stack is complete", E.complete and E.method == "exact")
for n, w in want.items():
    have = np.asarray(E.array(n), dtype=np.float64)
    if n in ("density", "streams", "caustic"):
        ok(f"E1 {n}: every slice equals the full exact grid (bit for bit as float32)",
           np.array_equal(have.astype(np.float32), w.astype(np.float32)))
    else:
        err = float(np.abs(have - w).max()) / max(1e-30, float(np.abs(w).max()))
        ok(f"E1 {n}: every slice equals the full exact grid to float rounding (max rel {err:.1e})", err < 1e-5)
ok("E2 the mean over the slices is the full grid's mean along z",
   np.allclose(E.project("density"), want["density"].mean(axis=0), rtol=1e-6, atol=0))
S = PointStack(tmp / "S")
blk = grid("ref2", "a_den", (32, 64, 64))[0:16, 16:48, 16:48]       # x 0..50, y 25..75, z 25..75
ok("E3 the sub-stack along x equals the full grid's block (bit for bit as float32)",
   S.complete and np.array_equal(np.asarray(S.array("density")), np.transpose(blk, (0, 2, 1)).astype(np.float32)))
from dtfelib import pointstack as PSM
C = PointStack(tmp / "C")
true = np.rint(zyx(grid("ref", "a_streams", sh)))
stored = np.asarray(C.array("streams"))
over = tmp / "C" / "streams.u16.over"
ok(f"E6 exact: stored counts capped at 1, {C.overflow()[0].size} larger ones in streams.u16.over",
   C.complete and stored.max() == 1 and true.max() > 1 and np.array_equal(stored, np.minimum(true, 1))
   and over.stat().st_size == C.overflow()[0].size * 12 and C.overflow()[0].size == int((true > 1).sum()))
ok("E6 exact: every slice, row and column reads the full grid's counts (uint32)",
   all(np.array_equal(C.slice("streams", k), true[k]) for k in range(32)) and C.slice("streams", 0).dtype == np.uint32
   and all(np.array_equal(C.row("streams", j), true[:, j, :]) for j in range(0, 64, 7))
   and all(np.array_equal(C.column("streams", i), true[:, :, i]) for i in range(0, 64, 7)))
import subprocess
subprocess.run(["./lamina", "columns", str(tmp / "C")], check=True, stdout=subprocess.DEVNULL)
C2 = PointStack(tmp / "C")
ok("E6 exact: columns from the column copy read the exact counts too", C2.columns_ready("streams")
   and all(np.array_equal(C2.column("streams", i), true[:, :, i]) for i in range(0, 64, 5)))
ok("E6 exact: the mean over slices uses the exact counts", np.allclose(C.project("streams"), true.mean(axis=0)))
Q, P = PointStack(tmp / "Q"), PointStack(tmp / "P")
qo = Q.overflow()
ok(f"E6 point: stored counts capped at 1, the {0 if qo is None else qo[0].size} larger ones exact: the slices equal an "
   "uncapped run's", Q.done()[:2].all() and P.done()[:2].all() and qo is not None and qo[0].size > 0
   and np.asarray(Q.array("streams"))[:2].max() == 1
   and all(np.array_equal(Q.slice("streams", k), P.slice("streams", k)) for k in range(2)))
ok("E6 a stack without an overflow file reads its streams as stored (uint16)", E.overflow() is None
   and E.slice("streams", 0).dtype == np.uint16)
def close(label, name, w, streams, cls):          # a sweep's stack against a full grid's cells
    s = PointStack(tmp / name)
    d = np.asarray(s.array("density"), dtype=np.float64)
    err = float((np.abs(d - w) / np.maximum(w, 1e-3)).max())
    n = int((np.asarray(s.array("streams")) != np.minimum(np.rint(streams), 65535)).sum())
    c = int((np.asarray(s.array("caustic")) != (np.rint(cls).astype(np.int64) & 0xFF)).sum())
    ok(f"E7 {label}: the full exact grid's cells (densities within {err:.1e}, {n} counts and {c} classes differ)",
       s.complete and err < 1e-6 and n == 0 and c == 0)
def same(label, a, b, names=("density", "streams", "caustic")):
    a, b = PointStack(tmp / a), PointStack(tmp / b)
    ok(f"E7 {label}", a.complete and b.complete and all(np.array_equal(a.array(n), b.array(n)) for n in names))
close("along z", "V", want["density"], zyx(grid("ref", "a_streams", sh)), zyx(grid("ref", "causticClass", sh)))
xs = (32, 64, 64)
swap = lambda g: np.transpose(g, (0, 2, 1))                                                  # w = x, v = z, u = y
close("along x", "Vx", *(swap(grid("refx", n, xs)) for n in ("a_den", "a_streams", "causticClass")))
def ysub(g):                                                         # w = y 25..75 in 32 slices, the window's axes u, v
    s = PointStack(tmp / "Vy")
    u, v = s.side["u_axis"], s.side["v_axis"]
    lo = {"u": 32, "v": 16}
    cut = {u: slice(lo["u"], lo["u"] + 32), v: slice(lo["v"], lo["v"] + 32), "y": slice(16, 48)}
    b = g[cut["x"], cut["y"], cut["z"]]
    return np.transpose(b, (1, 2, 0) if u == "x" else (1, 0, 2))
yall = [grid("refy", n, (64, 64, 64)) for n in ("a_den", "a_streams", "causticClass")]
close("a window along y", "Vy", *(ysub(g) for g in yall))
same("stopped and resumed: the same bytes", "V", "Vr")
close("every field at once", "W", want["density"], zyx(grid("ref", "a_streams", sh)), zyx(grid("ref", "causticClass", sh)))
for n in ("velocity", "dispTrace", "velDiv"):
    have = np.asarray(PointStack(tmp / "W").array(n), dtype=np.float64)
    err = float(np.abs(have - want[n]).max()) / float(np.abs(want[n]).max())
    ok(f"E7 ... {n}: the full exact grid's to float rounding (max rel {err:.1e})", err < 1e-5)
if DOUBLE:                                        # (window runs: a window's edge cuts the faces elsewhere, which can move a derivative's last digit)
    a, b = (np.asarray(PointStack(tmp / n).array("velDiv"), dtype=np.float64) for n in ("W", "Wr"))
    ok("E7 velDiv, stopped and resumed: the same to float rounding", np.abs(a - b).max() < 1e-6 * np.abs(a).max())
same("every field, stopped and resumed: the same bytes", "W", "Wr", tuple(n for n in want if not (DOUBLE and n == "velDiv")))
if (tmp / "Ws").exists():
    same("every field in several sweeps: the same bytes", "W", "Ws", tuple(want))
    same("... stopped between two of them and resumed: the same bytes", "W", "Wt", tuple(want))
same("on one thread: the same bytes", "V", "Vt")
p, q = np.asarray(PointStack(tmp / "V").array("density"), float), np.asarray(PointStack(tmp / "Vp").array("density"), float)
ok("E7 with 16 planes and 27 partitions: the same to float rounding", np.allclose(p, q, rtol=3e-7, atol=0))
same("... and the same counts and classes", "V", "Vp", ("streams", "caustic"))
Vc = PointStack(tmp / "Vc")
ok(f"E7 counts capped at 1, {Vc.overflow()[0].size} larger ones in the overflow file", Vc.complete
   and np.asarray(Vc.array("streams")).max() == 1 and all(np.array_equal(Vc.slice("streams", k), true[k]) for k in range(32)))
ok("E7 a sweep without larger counts leaves no overflow file", not (tmp / "V" / "streams.u16.over").exists())
Vm = PointStack(tmp / "Vm")
ok("E7 the stack made with too little memory is the window runs'", Vm.complete
   and np.allclose(np.asarray(Vm.array("density"), float), np.asarray(E.array("density"), float), rtol=5e-7, atol=0)   # (other runs)
   and np.array_equal(np.asarray(Vm.array("streams")), np.asarray(E.array("streams"))))
def stacks(name):
    kept = [t for t in map(json.loads, (tmp / "lamina" / f"run-times.jsonl.{name}").read_text().splitlines()) if t["kind"] == "stack"]
    return kept, [t["like"].split(",")[0] for t in kept]
kept, ways = stacks("E7")
whole = [t for t in kept if t["like"].startswith("one sweep") and t["cells"] == 32 * 64 * 64]
sweeps = real is np.float32              # (the double programs leave every stack to the window runs)
ok(f"E8 {len(whole)} times of whole sweeps kept", bool(whole) == sweeps and all(t["peak_gb"] > 0 for t in whole)
   and all(t["seconds"] > 0 and t["particles"] > 0 and t["machine"] and "density" in t["fields"] for t in kept))
ways = stacks("E8")[1]
ok(f"E8 a stack that found its tessellations built is not kept: {', '.join(ways)}", ways == ["points", "runs of slices"])
sys.exit(1 if fails else 0)
PY
rc=$?
set -e
[ "$FAILS" = 0 ] && [ "$rc" = 0 ] && { echo "RESULT: OK"; exit 0; }
echo "RESULT: FAIL"; exit 1
