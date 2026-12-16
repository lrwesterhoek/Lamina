#!/usr/bin/env bash
# The standard-DTFE GPU deposit ('--gpu', ./DTFE): chunk checkpoints, cause-aware retry and exact fixed-point sums that make
# runs byte-identical. LAMINA_GPU_FAULT_AT=<k>[:innocent|timeout|oom|persist] fails the k-th buffer AFTER it ran, so only a
# correct restore keeps the grids exact. PS twin: tests/gpu_retry_check.sh. Pinned chunks (LAMINA_GPU_CHUNK 4096), checkpoint every 2 buffers.
#   R5  the failed buffers are counted in the deposit's summary lines
#   R6  the run's closing 'GPU deposit retries: N' line counts the retries by cause
# Usage: tests/dtfe_gpu_retry_check.sh [--no-build]   (--no-build is accepted and ignored)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
precision_require "${DTFE_BIN}"
[ -x "${DTFE_BIN}" ] || { echo "FAIL: ${DTFE_BIN} is not built"; exit 1; }
OBJ="$DTFE_OBJ"
require_gpu_backend "$OBJ"                                # SKIP without a Metal build (tests/lib.sh)
TMP="${LAMINA_TEST_TMP}/dtfe_gpu_retry_check"
mkdir -p "$TMP"
SNAP="$TMP/waves.hdf5"
[ -f "$SNAP" ] || "$PY" tests/generate_ps_test_data.py --out "$SNAP" --n 48 --box 100 --amplitude-factor 1.8 \
    --jitter-frac 0.02 --seed 7 --crossed-waves >/dev/null || { echo "FAIL data gen"; exit 1; }
# run <out> <command...>: a non-zero exit fails the suite; so does a CPU fallback unless ALLOW_CPU=1
run() { local out="$1"; shift; "$@" > "$out.log" 2>&1 || { echo "FAIL: $(basename "$out") (see $out.log)"; exit 1; }
        grep -q " GPU (" "$out.log" || { echo "FAIL: $(basename "$out") did not attempt the GPU (see $out.log)"; exit 1; }
        [ "${ALLOW_CPU:-0}" = "1" ] && return 0
        grep -q "using the CPU interpolation\|ran on the CPU instead" "$out.log" \
            && { echo "FAIL: $(basename "$out") fell back to the CPU (see $out.log)"; exit 1; }; return 0; }
# pinned opening chunks (the controller rescales by elapsed time from there; every chunk starts at a multiple of
# 256 items, which the exact sums need) and a checkpoint every 2 buffers
export LAMINA_GPU_CHUNK=4096 LAMINA_GPU_CHECKPOINT_CHUNKS=2
unset LAMINA_GPU_FAULT_AT LAMINA_GPU_ITEMS
C=(--grid 32 --periodic --input-format 105 --mpc-unit 1 --verbose 2 --field density_a velocity_a gradient_a --partition 1 1 1)
ONE=(--max-concurrent 1)                 # one sub-domain: one batch, so 'buffer k' is a buffer of that batch
# The kernels of E1's item and per-tet runs, R1, R3, R7 and N1 are the Monte-Carlo ones, so those runs and E2's CPU
# run pass '--sampled' (the exact average is the default).
echo ">> E1: two fault-free runs with different opening chunks (item kernel over 9 sub-domains, per-tet kernel, exact)"
run "$TMP/a1" env LAMINA_GPU_TIMING=1 "${DTFE_BIN}" "$SNAP" "$TMP/a1" "${C[@]}" --gpu --sampled
run "$TMP/a2" env LAMINA_GPU_CHUNK=65536 "${DTFE_BIN}" "$SNAP" "$TMP/a2" "${C[@]}" --gpu --sampled
run "$TMP/k1" env LAMINA_GPU_ITEMS=0 "${DTFE_BIN}" "$SNAP" "$TMP/k1" "${C[@]}" --gpu --sampled
run "$TMP/k2" env LAMINA_GPU_ITEMS=0 LAMINA_GPU_CHUNK=25088 "${DTFE_BIN}" "$SNAP" "$TMP/k2" "${C[@]}" --gpu --sampled
run "$TMP/x1" env LAMINA_GPU_TIMING=1 "${DTFE_BIN}" "$SNAP" "$TMP/x1" "${C[@]}" --gpu --exact
run "$TMP/x2" env LAMINA_GPU_CHUNK=1024 "${DTFE_BIN}" "$SNAP" "$TMP/x2" "${C[@]}" --gpu --exact
echo ">> E2: the CPU"
"${DTFE_BIN}" "$SNAP" "$TMP/c1" "${C[@]}" --sampled > "$TMP/c1.log" 2>&1 || { echo "FAIL: the CPU run (see $TMP/c1.log)"; exit 1; }
echo ">> R1: one batch, without and with an innocent-victim fault at buffer 3"
run "$TMP/t0" "${DTFE_BIN}" "$SNAP" "$TMP/t0" "${C[@]}" "${ONE[@]}" --gpu --sampled
run "$TMP/t1" env LAMINA_GPU_FAULT_AT=3 "${DTFE_BIN}" "$SNAP" "$TMP/t1" "${C[@]}" "${ONE[@]}" --gpu --sampled
echo ">> R2: --exact, without and with an out-of-memory fault at buffer 3"
run "$TMP/e0" "${DTFE_BIN}" "$SNAP" "$TMP/e0" "${C[@]}" "${ONE[@]}" --gpu --exact
run "$TMP/e1" env LAMINA_GPU_FAULT_AT=3:oom "${DTFE_BIN}" "$SNAP" "$TMP/e1" "${C[@]}" "${ONE[@]}" --gpu --exact
echo ">> R3: --partition 2 2 2 over 9 threads, without and with a watchdog fault at buffer 9"
P=(--grid 32 --periodic --input-format 105 --mpc-unit 1 --verbose 2 --field density_a velocity_a gradient_a --partition 2 2 2)
run "$TMP/p0" "${DTFE_BIN}" "$SNAP" "$TMP/p0" "${P[@]}" --gpu --sampled
run "$TMP/p1" env LAMINA_GPU_FAULT_AT=9:timeout "${DTFE_BIN}" "$SNAP" "$TMP/p1" "${P[@]}" --gpu --sampled
echo ">> R7: the same watchdog fault, then the pace recovers after a clean stretch (set to 0 s)"
run "$TMP/p2" env LAMINA_GPU_FAULT_AT=9:timeout LAMINA_GPU_PACE_RECOVER_SEC=0 "${DTFE_BIN}" "$SNAP" "$TMP/p2" "${P[@]}" --gpu --sampled
echo ">> R4: --exact, a persistent fault from buffer 3 on: the sub-domain goes to the CPU"
ALLOW_CPU=1 run "$TMP/y1" env LAMINA_GPU_FAULT_AT=3:persist "${DTFE_BIN}" "$SNAP" "$TMP/y1" "${C[@]}" "${ONE[@]}" --gpu --exact
echo ">> R8: a --sample-points plane with --exact, a persistent fault: every partition on the threaded CPU average"
"$PY" - "$TMP/plane.bin" <<'PYEOF' || { echo "FAIL: R8 points"; exit 1; }
import sys, numpy as np
c = (np.arange(48) + 0.5) * 100. / 48           # a 48^2 plane across the 100 Mpc box, off the grid planes
X, Y = np.meshgrid(c, c, indexing="ij")
np.stack([X.ravel(), Y.ravel(), np.full(X.size, 50.3)], 1).astype(np.float64).tofile(sys.argv[1])
PYEOF
PL=(--grid 32 --periodic --input-format 105 --mpc-unit 1 --verbose 2 --padding 15 --field density_a velocity_a gradient_a
    --exact --partition 2 2 2 --max-concurrent 1 --sample-points "$TMP/plane.bin" --pts-vel-grad)
ALLOW_CPU=1 run "$TMP/v1" env LAMINA_GPU_FAULT_AT=3:persist LAMINA_DEPOSIT_THREADS=4 "${DTFE_BIN}" "$SNAP" "$TMP/v1" "${PL[@]}" --gpu
env LAMINA_DEPOSIT_THREADS=1 "${DTFE_BIN}" "$SNAP" "$TMP/v0" "${PL[@]}" > "$TMP/v0.log" 2>&1 \
    || { echo "FAIL: the one-thread CPU plane run (see $TMP/v0.log)"; exit 1; }
echo ">> N1: the non-finite guard (LAMINA_TEST_NAN_SHARE=50: NaN vertex densities in about one tetrahedron in 50)"
run "$TMP/n1" env LAMINA_TEST_NAN_SHARE=50 "${DTFE_BIN}" "$SNAP" "$TMP/n1" "${C[@]}" "${ONE[@]}" --gpu --sampled
echo ">> N2: the same under --exact (the run-wide 128-bit words)"
run "$TMP/n2" env LAMINA_TEST_NAN_SHARE=50 "${DTFE_BIN}" "$SNAP" "$TMP/n2" "${C[@]}" "${ONE[@]}" --gpu --exact
"$PY" - "$TMP" <<'PYEOF'
import numpy as np, re, sys
import os as _os; REAL = np.dtype(_os.environ.get("LAMINA_TEST_REAL", "float32"))   # tests/precision.sh
from pathlib import Path
tmp = Path(sys.argv[1]); fails = 0
GRIDS = ("a_den", "a_vel", "a_velGrad")
def check(tag, ok, msg):
    global fails
    fails += not ok
    print(f"  {'PASS' if ok else 'FAIL'} {tag} {msg}")
def log(name):
    return (tmp / f"{name}.log").read_text(errors="replace")
def rd(name, ext):
    return np.fromfile(tmp / f"{name}.{ext}", dtype=REAL).astype(np.float64)
def same(a, b):        # the three grids byte for byte: (all identical, 'a_den=... a_vel=...' detail)
    out = []
    for ext in GRIDS:
        x, y = (tmp / f"{a}.{ext}").read_bytes(), (tmp / f"{b}.{ext}").read_bytes()
        out.append((ext, len(x) > 0 and x == y))
    return all(ok for _, ok in out), " ".join(f"{e}={'same' if ok else 'DIFFERENT'}" for e, ok in out)
def peak(a, b, ext):   # max |a - b| / max |a|
    x, y = rd(a, ext), rd(b, ext)
    return float(np.abs(x - y).max() / max(np.abs(x).max(), 1e-300)) if x.size == y.size else float("inf")
def failed_buffers(text):
    return sum(int(x) for x in re.findall(r"after (\d+) failed buffer\(s\)", text))
def by_cause(name):   # the last 'GPU deposit retries:' line of the run, as (N, innocent, timeout, oom, other)
    m = re.findall(r"GPU deposit retries: (\d+) \(innocent (\d+), timeout (\d+), oom (\d+), other (\d+)\)", log(name))
    return tuple(int(x) for x in m[-1]) if m else None

for a, b, what in (("a1", "a2", "item kernel, 9 sub-domains, opening chunk 4096 vs 65536"),
                   ("k1", "k2", "per-tet kernel (LAMINA_GPU_ITEMS=0), opening chunk 4096 vs 25088"),
                   ("x1", "x2", "--exact, opening chunk 4096 vs 1024")):
    ok, detail = same(a, b)
    check("E1", ok, f"{what}: byte-identical grids ({detail})")
L = log("a1")
check("E1", "fixed-point sums" in L and "float sums" not in L,
      "the default sums are the exact ones (every batch's timing line of a1, a sampled run, says 'fixed-point sums')")
L = log("x1")
nx, nw = len(re.findall(r"DTFE Metal timing: exact kernel", L)), L.count("run-wide 128-bit fixed-point sums")
check("N2", nx > 0 and nw == nx,
      f"--exact sums in the run-wide 128-bit words: {nw} of {nx} batch timing lines of x1 say so")
for ext in ("a_den", "a_vel"):
    c, g = rd("c1", ext), rd("a1", ext)
    m = abs(float(c.mean()) - float(g.mean())) / max(float(np.abs(c).max()), 1e-300)
    check("E2", m < 1e-5, f"GPU against the CPU: '.{ext}' box means {m:.1e} of the peak apart (< 1e-5)")

for tag, ref, run, what, cause, pace in (
        ("R1", "t0", "t1", "item kernel, one batch", "innocent victim", "250 ms"),
        ("R2", "e0", "e1", "--exact", "resource", "62 ms"),
        ("R3", "p0", "p1", "--partition 2 2 2, 9 threads", "watchdog", None)):
    L = log(run)
    resumed = re.search(r"\[" + cause + r"\] -- resuming from the (checkpoint|pass start) at thread", L)
    check(tag, resumed is not None and "recovered on the GPU" in L,
          f"{what}: the fault is classified as '{cause}' and the batch resumes on the GPU"
          + (f" (from the {resumed.group(1)})" if resumed else ""))
    if pace:
        check(tag, re.search(f"target {pace} buffers", L) is not None,
              f"{what}: the retry runs at {pace} ({'same pace' if cause == 'innocent victim' else 'escalated'})")
    ok, detail = same(ref, run)
    check(tag, ok, f"{what}: grids byte-identical to the run without the fault ({detail})")
check("R1", "resuming from the checkpoint at thread" in log("t1"),
      "the retry starts from a periodic checkpoint, not from the batch's start")
L = log("y1")
check("R4", "3 failures of the same chunk" in L and "gave up" in L and "using the CPU interpolation" in L
      and "1 sub-domain deposit(s) were meant for the GPU and ran on the CPU instead" in L,
      "persistent fault: 3 failures of the same chunk, the CPU interpolation, and the run's count of such sub-domains")
p = peak("e0", "y1", "a_den")
check("R4", p < 1e-4, f"persistent fault: the CPU's '.a_den' agrees with the GPU's to {p:.1e} of the peak (< 1e-4)")
n1, n2, ny = failed_buffers(log("t1")), failed_buffers(log("e1")), failed_buffers(log("y1"))
check("R5", (n1, n2, ny) == (1, 1, 3), f"failed buffers counted: {n1}, {n2}, {ny} (expected 1, 1, 3)")
for name, want in (("t0", None), ("a1", None), ("t1", (1, 1, 0, 0, 0)), ("e1", (1, 0, 0, 1, 0)),
                   ("p1", (1, 0, 1, 0, 0)), ("y1", (3, 3, 0, 0, 0))):
    got = by_cause(name)
    check("R6", got == want, f"{name}: retries by cause {got} (expected {want})")
# from performance's pace (the suites' run mode: tests/lib.sh), 250 ms buffers / 8 ms gaps
esc_gap, def_gap = "24", "8"
L3, L7 = log("p1"), log("p2")
eased = re.findall(r"pace eased to (\d+) ms buffers, (\d+) ms gaps", L7)
check("R7", re.search(r"\[watchdog\].*target 62 ms buffers, " + esc_gap + r" ms gaps", L7) is not None
      and eased[-1:] == [("250", def_gap)] and "(the run mode's)" in L7,
      f"a watchdog fault escalates to 62 ms / {esc_gap} ms and a clean stretch eases it back to {eased[-1:]} "
      f"(expected 250 ms / {def_gap} ms)")
check("R7", "pace eased" not in L3,
      "with the default 90 s recovery interval the escalation holds through the rest of a short run (R3)")
ok, detail = same("p0", "p2")
check("R7", ok, f"grids byte-identical to the run without the fault after the pace recovered ({detail})")
L = log("v1")
nfall, nthr = L.count("using the CPU interpolation"), len(re.findall(r"exact average on 4 CPU threads", L))
check("R8", nfall == 8 and nthr == 8 and "exact average on" not in log("v0"),
      f"planes + exact average, persistent fault: {nfall} of 8 partitions fell back, {nthr} of them on the threaded "
      "CPU exact average (4 threads); the one-thread run says nothing of the kind")
outs = sorted(p.name[3:] for p in tmp.glob("v0.*") if p.name[3:] not in ("log", "runlog") and not p.name.endswith((".json", ".txt")))
diff = [e for e in outs if not (tmp / f"v1.{e}").is_file() or (tmp / f"v0.{e}").read_bytes() != (tmp / f"v1.{e}").read_bytes()]
check("R8", len(outs) >= 6 and any(e.startswith("pts_") for e in outs) and not diff,
      f"the fallback's grids and point answers byte-identical to a one-thread CPU run ({len(outs)} outputs"
      + (f"; DIFFER: {diff})" if diff else ")"))
m = re.findall(r"(\d+) share\(s\) of the exact fixed-point sums were not finite.*?density grid (\d+)", log("n1"))
check("N1", len(m) == 1 and int(m[0][1]) > 0,
      "NaN vertex densities: the run reports its dropped density shares once"
      + (f" ({m[0][1]})" if m else " -- NO such warning"))
den = rd("n1", "a_den")
check("N1", den.size > 0 and bool(np.isfinite(den).all()), f"NaN vertex densities: '.a_den' finite everywhere ({den.size} cells)")
check("N1", not re.search(r"share\(s\) of the exact fixed-point sums", log("a1")), "a run without the hook reports no dropped share")
m = re.findall(r"(\d+) share\(s\) of the exact fixed-point sums were not finite.*?density grid (\d+)", log("n2"))
check("N2", len(m) == 1 and int(m[0][1]) > 0,
      "--exact, NaN vertex densities: the run reports its dropped density shares once"
      + (f" ({m[0][1]})" if m else " -- NO such warning"))
den = rd("n2", "a_den")
check("N2", den.size > 0 and bool(np.isfinite(den).all()),
      f"--exact, NaN vertex densities: '.a_den' finite everywhere ({den.size} cells)")
check("N2", not re.search(r"share\(s\) of the exact fixed-point sums", log("x1")),
      "an exact run without the hook reports no dropped share")
print("RESULT:", "PASS  (two GPU runs write the same grids, and a failed GPU buffer resumes from its checkpoint with "
      "exact grids, by cause; only a persistent failure reaches the CPU)" if not fails else f"FAIL ({fails} check(s))")
sys.exit(1 if fails else 0)
PYEOF
