#!/usr/bin/env bash
# PS-DTFE '--serve --flat-mesh': point values from the partitions' flat meshes (ps_flat_mesh.h) instead of their cached tessellations.
#   F1 the first session writes one flat mesh per partition and answers bit-identically to the cached composite (every output:
#      per-stream records, IDs, gradients, caustics, scalars, Lagrangian positions), for a walk, an image plane (the mesh's cell
#      index) and a small request
#   F2 a second session maps the meshes and writes nothing; still bit-identical
#   F3 --ps-vertex-mass from meshes written without it == the cached composite with it
#   F4 a damaged mesh is not read: it is written again, and the answers stay bit-identical
#   F5 with the cached tessellations gone, the meshes alone still answer, bit-identically
#   F6 refusals: --flat-mesh without --tessellation-cache or without --serve, and in the standard binary
# Usage: tests/ps_flat_mesh_check.sh [--no-build]   (needs numpy and h5py)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"

TMP="${LAMINA_TEST_TMP}"
# tessellation caches (and so the flat meshes) must live on a LOCAL, non-synced volume
WORK="$(mktemp -d "${TMPDIR:-/tmp}/dtfe-flat.XXXXXX")"
trap 'rm -rf "${WORK}"' EXIT
SNAP="${TMP}/flat_input.hdf5"

echo "============================================================"
echo " flat-mesh point values check"
echo "============================================================"
if [ "${1:-}" != "--no-build" ] && ! precision_double; then
    make DTFE    $(cat o/.build_mode 2>/dev/null || true) >/dev/null
    make PS-DTFE $(cat o_ps/.build_mode 2>/dev/null || true) >/dev/null
fi
precision_require "${PS_BIN}" "${DTFE_BIN}"

"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP}" --n 32 --box 100 --amplitude-factor 1.5 --crossed-waves >/dev/null
"${PY}" - "${SNAP}" <<'PY'
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r+") as f:     # a scalar per particle, for --pts-scalar
    x = f["PartType1/Coordinates"][:].astype(np.float64)
    f["PartType1"].create_dataset("Potential", data=(np.sin(x[:, 0] / 7) + np.cos(x[:, 1] / 5) * x[:, 2] / 50).astype(np.float32))
PY

PYTHONPATH="${ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}" "${PY}" - "${SNAP}" "${WORK}" "${PS_BIN}" "${DTFE_BIN}" "${LAMINA_TEST_PRECISION}" <<'PY'
import glob, os, shutil, subprocess, sys
import numpy as np
from dtfelib import Estimator as _Estimator
snap, work, psbin, dtbin, prec = sys.argv[1:6]
class Estimator(_Estimator):
    def __init__(self, *a, **kw):
        kw.setdefault("precision", prec)
        super().__init__(*a, **kw)

fails = []
def check(tag, ok, msg):
    print(f"   {'OK  ' if ok else 'FAIL'} {tag} {msg}")
    if not ok:
        fails.append(tag)

kw = dict(mpc_unit=1, per_stream=True, per_stream_ids=True, lagrangian_positions=True, scalar_dataset="Potential",
          density_gradient=True, velocity_gradient=True, caustics=True)
rng = np.random.default_rng(3)
P = rng.uniform(0, 100, (20000, 3))
u = (np.arange(160) + 0.5) * 100 / 160
U, V = np.meshgrid(u, u)
plane = np.stack([U.ravel(), V.ravel(), np.full(U.size, 37.0)], 1)   # thin: the cell index

def arrays(f):
    return {k: v for k, v in vars(f).items() if isinstance(v, np.ndarray)}
def same(a, b):
    fa, fb = arrays(a), arrays(b)
    return fa.keys() == fb.keys() and all(np.array_equal(fa[k], fb[k], equal_nan=True) for k in fa)
def ask(est):
    return est(P), est(plane), est(P[:30])
def all_same(x, y):
    return all(same(a, b) for a, b in zip(x, y))
def files(d):
    return {f: os.stat(f).st_mtime_ns for f in glob.glob(f"{d}/*")}

tess = f"{work}/tess"
os.makedirs(tess)
with Estimator(snap, partition=2, tessellation_cache=tess, resident=1, **kw) as est:
    ref = ask(est)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, progress=True,
               log_path=f"{work}/f1.log", **kw) as est:
    a = ask(est)
    resident = est.resident
flats = sorted(glob.glob(f"{tess}/*.flat"))
log = open(f"{work}/f1.log").read()
check("F1", all_same(ref, a) and len(flats) == 8 and resident == 8 and log.count("flat mesh written") == 8,
      f"first session: {len(flats)} flat meshes written, {resident} of 8 partitions mapped; walk, image plane and small "
      f"request bit-identical to the cached composite (every output)")

before = files(tess)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, progress=True,
               log_path=f"{work}/f2.log", **kw) as est:
    b = ask(est)
log = open(f"{work}/f2.log").read()
check("F2", all_same(ref, b) and before == files(tess) and log.count(": flat mesh,") == 8 and "loading" not in log,
      "second session: every partition mapped from its flat mesh, nothing written or loaded; bit-identical")

with Estimator(snap, partition=2, tessellation_cache=tess, resident=1, options=["--ps-vertex-mass"], **kw) as est:
    vref = ask(est)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, options=["--ps-vertex-mass"], **kw) as est:
    v = ask(est)
check("F3", all_same(vref, v) and not np.array_equal(vref[0].density, ref[0].density),
      "--ps-vertex-mass from flat meshes written without it == the cached composite with it (and differs from the default)")

victim = flats[3]
with open(victim, "r+b") as fh:
    fh.truncate(os.path.getsize(victim) // 2)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, progress=True,
               log_path=f"{work}/f4.log", **kw) as est:
    c = ask(est)
log = open(f"{work}/f4.log").read()
check("F4", all_same(ref, c) and log.count("flat mesh written") == 1,
      "a truncated flat mesh is written again (1 partition); answers bit-identical")

for t in glob.glob(f"{tess}/*.tess"):
    os.remove(t)
with Estimator(snap, partition=2, tessellation_cache=tess, flat_mesh=True, **kw) as est:
    d = ask(est)
check("F5", all_same(ref, d) and not glob.glob(f"{tess}/*.tess"),
      "the cached tessellations deleted: the flat meshes alone answer, bit-identically")

def refused(cmd, text):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode != 0 and text in (p.stdout + p.stderr)
out = f"{work}/out"
r1 = refused([psbin, snap, out, "--serve", "--flat-mesh", "--partition", "2", "2", "2"], "give '--tessellation-cache DIR'")
r2 = refused([psbin, snap, out, "--flat-mesh", "--tessellation-cache", tess, "--grid", "8"], "only applies to '--serve'")
r3 = refused([dtbin, snap, out, "--serve", "--flat-mesh", "--tessellation-cache", tess], "the standard binary has no flat mesh")
check("F6", r1 and r2 and r3, f"refused: no cache {r1}, no server {r2}, standard binary {r3}")
print("-" * 60)
print("RESULT:", "FAIL " + " ".join(fails) if fails else "PASS  (flat meshes answer bit-identically to the cached tessellations)")
sys.exit(1 if fails else 0)
PY
echo "============================================================"
echo " flat-mesh check PASSED"
echo "============================================================"
