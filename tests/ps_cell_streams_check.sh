#!/usr/bin/env bash
# PS-DTFE '--ps-cell-streams' on the Delaunay tetrahedra: each cell's streams from their pieces of it (ps_cell_streams.h), in one sweep of
# the box (dtfe/ps_cell_streams_sweep.cc) and in partitions (dtfe/ps_cell_streams_finish.cc). C1, C2, C4 and C7 hold on both. Crossed sine waves, x_d = q_d + A sin(k q_d): the number of streams at a point
# is the product of the three 1-D preimage counts, so a cell inside constant 1-D counts has that many streams.
#   C1  the streams' densities and volume fractions add up to '.a_den' and '.a_streams'; the density grid is unchanged
#   C2  single-stream cells hold one stream (99.5%); cells of constant 1-D counts mostly hold their product (80%)
#   C3  --partition 2 2 2: the same counts, the records to float rounding; and the sweep has the partitions' streams
#   C4  --grid-window: the window's cells hold the whole box's counts
#   C5  a tiny memory budget (LAMINA_CELL_STREAMS_GB): the slabs spill to files, each is reduced in groups of cells
#       that fit the budget, and the counts and records stay the same
#   C6  LAMINA_CELL_STREAMS_JOIN=cubes (the Lagrangian-cube join): sums exact, counts mostly right
#   C7  the per-stream maps (src/cell_stream_maps.h): '.a_cellStreams', '.a_cellStreamsMajor', '.a_stream1Den',
#       '.a_stream2Den', '.a_stream1Share' hold what the records say, in the window and past a small cap too (the
#       count found, the heaviest records first, the last one kept holding the rest); './lamina streams' makes the
#       same maps again from the records alone, finding the cap; the output plan names every file the run wrote
#   C8  a disk that is full while the grids are written (a limit on a file's size, which the gradient meets and the records do not):
#       the run fails and leaves none of its unfinished files
# Usage: tests/ps_cell_streams_check.sh [--no-build]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
BIN="${PS_BIN}"
precision_require "${BIN}"
TMP="${LAMINA_TEST_TMP}/ps_cell_streams_check"
rm -rf "${TMP}"; mkdir -p "${TMP}"
echo "============================================================"
echo " PS-DTFE --ps-cell-streams (Delaunay) check (${BIN})"
echo "============================================================"
build_target "${1:-}" PS-DTFE o_ps
[ -x "${BIN}" ] || { echo "FAIL: ${BIN} not built"; exit 1; }
FULL_HELP="$("${BIN}" --full-help 2>/dev/null)" || { echo "FAIL: ${BIN} --full-help exited non-zero"; exit 1; }
grep -q -- '--ps-cell-streams' <<<"${FULL_HELP}" || skip_or_fail "this PS-DTFE has no --ps-cell-streams."
N=24; BOX=100; AMP=1.4; G=32
SNAP="${TMP}/crossed.hdf5"
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP}" --n ${N} --box ${BOX} --crossed-waves --jitter-frac 0.05 \
    --amplitude-factor ${AMP} >/dev/null
COMMON=(--periodic --input-format 105 --mpc-unit 1000 --exact --field density_a velocity_a --grid ${G})
run() {   # run TAG EXTRA...
    local tag=$1; shift
    "${BIN}" "${SNAP}" "${TMP}/${tag}" "${COMMON[@]}" "$@" > "${TMP}/${tag}.log" 2>&1 \
        || { echo "FAIL: run ${tag} exited non-zero (log ${TMP}/${tag}.log)"; exit 1; }
}
run plain
run box --ps-cell-streams 64
export LAMINA_PS_SWEEP=0
run box0 --ps-cell-streams 64
run part --ps-cell-streams 64 --partition 2 2 2
# the window: cells 8..23 of 32 along each axis (output coordinates in Mpc: box 0.1, cell 0.003125)
WINDOW=(--grid-window 0.025 0.075 0.025 0.075 0.025 0.075)
run win0 --ps-cell-streams 64 "${WINDOW[@]}"
run cap30 --ps-cell-streams 3
LAMINA_CELL_STREAMS_GB=0.00002 run spill --ps-cell-streams 64
LAMINA_CELL_STREAMS_JOIN=cubes run cubes --ps-cell-streams 64
unset LAMINA_PS_SWEEP
run win --ps-cell-streams 64 "${WINDOW[@]}"
run cap3 --ps-cell-streams 3
if [ "${LAMINA_TEST_PRECISION:-}" != double ]; then       # (it has no sweep)
    for t in box win cap3; do
        grep -q "one sweep of the box" "${TMP}/${t}.log" || { echo "FAIL: run ${t} went in partitions (log ${TMP}/${t}.log)"; exit 1; }
    done
fi
# C8
full_rc=0
( trap '' XFSZ; ulimit -f 800      # (KB: the gradient takes 1152, the records of one stream a cell 640)
  "${BIN}" "${SNAP}" "${TMP}/full" "${COMMON[@]}" --field density_a gradient_a --ps-cell-streams 1 > "${TMP}/full.log" 2>&1 ) || full_rc=$?
# C7: the maps again from the records (./lamina streams), beside the run's own
LAMINA="${LAMINA_BIN:-${ROOT}/lamina}"
MAPS_AGAIN=0
if [ -x "${LAMINA}" ]; then
    mkdir -p "${TMP}/again"
    for t in box cap3; do
        cp "${TMP}/${t}.a_stream_n" "${TMP}/${t}.a_stream_rec" "${TMP}/${t}.a_den" "${TMP}/again/"
        "${LAMINA}" streams "${TMP}/again/${t}" > "${TMP}/again-${t}.log" 2>&1 \
            || { echo "FAIL: lamina streams exited non-zero (log ${TMP}/again-${t}.log)"; exit 1; }
    done
    MAPS_AGAIN=1
else
    echo "   (no ./lamina: the maps are not made again)"
fi
"${BIN}" "${SNAP}" "${TMP}/plan" "${COMMON[@]}" --ps-cell-streams 64 --list-outputs > "${TMP}/plan.txt" 2>&1
"${PY}" - "${TMP}" ${N} ${BOX} ${AMP} ${G} ${MAPS_AGAIN} ${full_rc} <<'PY'
import re, sys
import numpy as np
tmp, n, box, amp, G = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
ok = True
def check(label, cond, detail):
    global ok
    print(f"   {'OK  ' if cond else 'FAIL'} {label}: {detail}")
    ok &= bool(cond)
import os
REAL = np.dtype(os.environ.get("LAMINA_TEST_REAL", "float32"))   # the grids: tests/precision.sh
def grid(tag, sfx="a_den"): return np.fromfile(f"{tmp}/{tag}.{sfx}", REAL).astype(np.float64)
def streams(tag, cap=64):
    ns = np.fromfile(f"{tmp}/{tag}.a_stream_n", np.uint32).astype(np.int64)
    rec = np.fromfile(f"{tmp}/{tag}.a_stream_rec", np.float32).reshape(-1, 5).astype(np.float64)
    return ns, rec, np.repeat(np.arange(ns.size), np.minimum(ns, cap))
# 1-D preimage counts at fine x points: sign changes of x(q) - x0 along q (x(q) = q + A sin kq)
k = 2 * np.pi / box; A = amp / k
q = (np.arange(20_000) + 0.5) * box / 20_000
xq = q + A * np.sin(k * q)
fine = 4096
xb = (np.arange(fine) + 0.5) * box / fine
cnt = np.zeros(fine, np.int64)
for i0 in range(0, fine, 256):
    f = np.mod(xq[None, :] - xb[i0:i0 + 256, None] + box / 2, box) - box / 2
    flip = (np.signbit(f[:, :-1]) != np.signbit(f[:, 1:])) & (np.abs(f[:, :-1] - f[:, 1:]) < box / 2)
    wrap = (np.signbit(f[:, -1]) != np.signbit(f[:, 0])) & (np.abs(f[:, -1] - f[:, 0]) < box / 2)
    cnt[i0:i0 + 256] = flip.sum(1) + wrap
per = cnt.reshape(G, fine // G)
const = (per.min(1) == per.max(1)); c1 = per[:, 0]
cx, cy, cz = np.meshgrid(np.arange(G), np.arange(G), np.arange(G), indexing="ij")
m = const[cx] & const[cy] & const[cz]
prod = (c1[cx] * c1[cy] * c1[cz])[m]
multi = prod > 1
def maps_of(ns, rec, cap=64):
    # the count found; the records heaviest first (past the cap the last one kept holds the lighter rest)
    k = np.minimum(ns, cap)
    start = np.concatenate([[0], np.cumsum(k)])
    out = np.zeros((5, ns.size))
    out[0] = ns
    for c in range(ns.size):
        r = rec[start[c]:start[c + 1]]
        out[1, c] = np.sum(r[:, 1] >= 0.05)
        if len(r):
            out[2, c] = r[0, 0] / r[0, 1] if r[0, 1] > 0 else 0.
            out[4, c] = r[0, 0] / r[:, 0].sum() if r[:, 0].sum() > 0 else 0.
            if len(r) > 1:
                out[3, c] = r[1, 0] / r[1, 1] if r[1, 1] > 0 else 0.
    return out
SFX = ["a_cellStreams", "a_cellStreamsMajor", "a_stream1Den", "a_stream2Den", "a_stream1Share"]
def both_ways(way):
    # what holds in the sweep (way "") and in partitions ("0"); the box's streams
    print(f"   -- {'in partitions' if way else 'the default way'}")
    box_, win, cap3 = "box" + way, "win" + way, "cap3" + way
    ns, rec, cell = streams(box_)
    den, st = grid(box_), grid(box_, "a_streams")
    worst = np.max(np.abs(den - grid("plain")) / np.maximum(den, 1e-9))    # (the partitions cut by tetrahedra here, by faces without the option)
    check("C1 the density grid is unchanged to rounding", worst < 1e-6, f"{box_} run vs plain run: max rel {worst:.1e}")
    check("C1 records = kept streams", len(rec) == len(cell), f"{len(rec)} records")
    sd = np.bincount(cell, rec[:, 0], ns.size); sv = np.bincount(cell, rec[:, 1], ns.size)
    check("C1 stream densities add up", np.max(np.abs(sd - den) / np.maximum(den, 1e-9)) < 1e-5,
          f"max rel {np.max(np.abs(sd - den) / np.maximum(den, 1e-9)):.2e}")
    check("C1 volume fractions add up", np.max(np.abs(sv - st)) < 1e-4, f"max abs {np.max(np.abs(sv - st)):.2e}")
    single = st < 1. + 1e-4
    # (the face join splits 0.01% of them here; the cube join below about 1%)
    fsplit = np.mean(ns[single] != 1)
    check("C2 single-stream cells hold one stream", fsplit < 0.005,
          f"{single.sum()} cells, {np.sum(ns[single] != 1)} ({fsplit*100:.2f}%) split")
    here = ns.reshape(G, G, G)[m][multi]
    frac = np.mean(here == prod[multi])
    check("C2 constant-count multi-stream cells hold the product", frac > 0.8,
          f"{frac*100:.1f}% of {multi.sum()} cells (mean found {here.mean():.2f}, expected {prod[multi].mean():.2f})")
    nw, _, _ = streams(win)
    lo = int(re.search(r"window of \d+x\d+x\d+ cells at \((\d+),", open(f"{tmp}/{win}.log").read()).group(1))
    w = round(len(nw) ** (1 / 3))
    sub = ns.reshape(G, G, G)[lo:lo+w, lo:lo+w, lo:lo+w].ravel()
    check("C4 --grid-window: the box's counts", np.array_equal(sub, nw), f"{w}^3 cells at {lo}")
    # C7: the maps from the records, cell by cell
    ordered = all(np.all(np.diff(rec[s:s + n, 0]) <= 0) for s, n in zip(np.concatenate([[0], np.cumsum(ns)[:-1]]), ns))
    check("C7 the records come heaviest first", ordered, f"{box_}, every cell")
    for tag, (nt, rt), cap in ((box_, (ns, rec), 64), (win, streams(win)[:2], 64), (cap3, streams(cap3, 3)[:2], 3)):
        want = maps_of(nt, rt, cap)
        got = np.array([grid(tag, s) for s in SFX])
        err = np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-6))
        check(f"C7 {tag}: the five maps hold what the records say", got.shape == want.shape and err < 1e-5,
              f"{nt.size} cells, max rel {err:.1e}; cells of 2+ streams {np.mean(got[0] > 1)*100:.1f}%, 2+ covering 5% "
              f"{np.mean(got[1] > 1)*100:.1f}%, over the cap {np.mean(nt > cap)*100:.1f}%")
    check("C7 the small cap is reached", np.mean(streams(cap3, 3)[0] > 3) > 0.01, "cells over 3 streams")
    check("C7 the cap changes the count map not at all", np.array_equal(grid(cap3, "a_cellStreams"), grid(box_, "a_cellStreams")),
          "cap 3 vs 64")
    check("C7 counts are the records' counts", np.array_equal(grid(box_, "a_cellStreams"), ns.astype(np.float64)), box_)
    return ns, rec, den, single
new, new_rec, _, _ = both_ways("")
ns, rec, den, single = both_ways("0")
np_, rp, _ = streams("part")
rel = np.max(np.abs(rp - rec) / (np.abs(rec) + 1e-3)) if len(rp) == len(rec) else np.inf
check("C3 --partition 2 2 2: the same streams", np.array_equal(np_, ns) and rel < 1e-2,
      f"counts {'equal' if np.array_equal(np_, ns) else 'DIFFER'}, records max rel {rel:.1e}")
# (streams of equal weight may change places, and a piece that is nothing but rounding may be there or not: those above a billionth of a cell, one by one)
def real(ns, rec):
    cell = np.repeat(np.arange(ns.size), ns)
    good = rec[:, 1] > 1e-9
    order = np.lexsort((rec[good, 2], np.round(rec[good, 0], 3), cell[good]))
    return cell[good][order], rec[good][order]
(ca, a), (cb, b) = real(new, new_rec), real(ns, rec)
off = np.max(np.abs(a[:, :2] - b[:, :2])) if len(a) == len(b) else np.inf
check("C3 the default way has the partitions' streams", np.array_equal(ca, cb) and off < 1e-3, f"{len(a)} and {len(b)} streams, the densities and volumes within {off:.1e}")
nsp, rsp, _ = streams("spill")
slog = open(f"{tmp}/spill.log").read()
spilled = "spilled to" in slog
mg = re.search(r"(\d+) x slab\(s\) of \d+ layers, reduced in (\d+) group", slog)
check("C5 a slab over the budget is reduced in groups", mg is not None and int(mg.group(2)) > int(mg.group(1)),
      f"{mg.group(1)} slabs, {mg.group(2)} groups" if mg else "no log line")
rel = np.max(np.abs(rsp - rec) / (np.abs(rec) + 1e-3)) if len(rsp) == len(rec) else np.inf
check("C5 spilled slabs: the same streams", spilled and np.array_equal(nsp, ns) and rel < 1e-4,
      f"spilled {spilled}, counts {'equal' if np.array_equal(nsp, ns) else 'DIFFER'}, records max rel {rel:.1e}")
nq, rq, cq = streams("cubes")
sdq = np.bincount(cq, rq[:, 0], nq.size)
fq = np.mean(nq.reshape(G, G, G)[m][multi] == prod[multi])
check("C6 LAMINA_CELL_STREAMS_JOIN=cubes: sums exact, counts mostly right",
      np.max(np.abs(sdq - den) / np.maximum(den, 1e-9)) < 1e-5 and np.mean(nq[single] != 1) < 0.02 and fq > 0.8,
      f"single split {np.mean(nq[single] != 1)*100:.2f}%, constant-count cells right {fq*100:.1f}%")
import glob
left = sorted(os.path.basename(p) for p in glob.glob(f"{tmp}/full.*") if not p.endswith(".log"))
check("C8 a full disk: the run fails and leaves no unfinished file", int(sys.argv[7]) != 0 and not [f for f in left if ".unfinished" in f], f"exit status {sys.argv[7]}, left: {left}")
check("C5 the spill files are removed", not glob.glob(f"{tmp}/*streams-spill*") and not glob.glob(f"{tmp}/*.unfinished.*"), "none left")
if int(sys.argv[6]):
    same = all(open(f"{tmp}/again/{t}.{s}", "rb").read() == open(f"{tmp}/{t}.{s}", "rb").read()
               for s in SFX for t in ("box", "cap3"))
    check("C7 lamina streams makes the same maps from the records", same, "byte for byte, cap 64 and 3 (found)")
plan = open(f"{tmp}/plan.txt").read()
listed = set(re.findall(r"OUTPUT-PLAN \d+ (\S+) ", plan))
for t in ("box", "box0"):
    written = {"." + p.split(f"/{t}.")[1] for p in glob.glob(f"{tmp}/{t}.*") if not p.endswith(".log")}
    check("C7 the output plan names every file the run wrote", written <= listed, f"{t}: missing {sorted(written - listed)}")
sys.exit(0 if ok else 1)
PY
rc=$?
echo "------------------------------------------------------------"
[ ${rc} -eq 0 ] && echo "RESULT: PASS  (--ps-cell-streams: sums exact, counts right, partition/window/spill alike, maps right)" || echo "RESULT: FAIL"
exit ${rc}
