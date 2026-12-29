#!/usr/bin/env bash
# The double-precision pair (DTFE-double / PS-DTFE-double, 'make DTFE PS-DTFE DOUBLE=1') against the
# single-precision pair on the same crossed-wave snapshot:
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
source "${SCRIPT_DIR}/lib.sh"   # PY: the python with numpy and h5py
# a pair missing is a SKIP, or a FAILURE under LAMINA_TEST_REQUIRED=1, which ci_suite.sh's double stage sets after
# building both pairs (skip_or_fail, tests/lib.sh; no precision.sh: this suite runs both precisions)
for b in DTFE PS-DTFE DTFE-double PS-DTFE-double; do
    [ -x "./$b" ] || skip_or_fail "./$b is not built (make DTFE PS-DTFE DOUBLE=1 builds the double pair)"
done
TMP="${LAMINA_TEST_TMP:-${TMPDIR:-/tmp}/dtfe-tests}/double_check"
mkdir -p "$TMP"
SNAP="$TMP/waves.hdf5"
[ -f "$SNAP" ] || "$PY" tests/generate_ps_test_data.py --out "$SNAP" --n 48 --box 100 --amplitude-factor 1.8 \
    --jitter-frac 0.02 --seed 7 --crossed-waves >/dev/null || { echo "FAIL data gen"; exit 1; }
"$PY" - "$TMP" <<'PYEOF'
import numpy as np, sys
from pathlib import Path
tmp = Path(sys.argv[1]); n = 64
pts = np.stack(np.meshgrid(np.linspace(0.5, 99.5, n), np.linspace(0.5, 99.5, n), [50.0], indexing="ij"), -1).reshape(-1, 3)
pts.astype(np.float64).tofile(tmp / "slice.bin")
PYEOF
G=48
COMMON=(--grid $G --periodic --input-format 105 --mpc-unit 1 --verbose 1)
run() { local out="$1"; shift; "$@" > "$out.log" 2>&1 || { echo "FAIL run $(basename "$out") (see $out.log)"; exit 1; }; }
echo ">> phase-space grids and slices, both pairs"
run "$TMP/ps_f"  ./PS-DTFE        "$SNAP" "$TMP/ps_f"  "${COMMON[@]}" --field density_a velocity_a --subsamples 2 --ps-caustics
run "$TMP/ps_d"  ./PS-DTFE-double "$SNAP" "$TMP/ps_d"  "${COMMON[@]}" --field density_a velocity_a --subsamples 2 --ps-caustics
run "$TMP/pts_f" ./PS-DTFE        "$SNAP" "$TMP/pts_f" --grid 16 --periodic --input-format 105 --mpc-unit 1 --verbose 1 --field density --sample-points "$TMP/slice.bin"
run "$TMP/pts_d" ./PS-DTFE-double "$SNAP" "$TMP/pts_d" --grid 16 --periodic --input-format 105 --mpc-unit 1 --verbose 1 --field density --sample-points "$TMP/slice.bin"
echo ">> standard DTFE cell averages, both pairs"
# the sampled average (an '_a' field would select the exact one): D4 holds it to the parity class of its
# sample flips, as the PS runs above with their count
run "$TMP/dt_f"  ./DTFE        "$SNAP" "$TMP/dt_f" "${COMMON[@]}" --field density_a velocity_a --sampled
run "$TMP/dt_d"  ./DTFE-double "$SNAP" "$TMP/dt_d" "${COMMON[@]}" --field density_a velocity_a --sampled
"$PY" - "$TMP" "$G" "$ROOT" <<'PYEOF'
import json, subprocess, sys, numpy as np
from pathlib import Path
tmp, G, root = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
ok = True
def check(name, cond, detail=""):
    global ok
    print(("   OK   " if cond else "   FAIL ") + name + ("" if cond or not detail else f"  [{detail}]"))
    ok = ok and cond
def rd(path, ncomp=1, want=None):
    """A raw grid, dtype from the file size (G^3 * ncomp values); also returns the bytes per value."""
    size = Path(path).stat().st_size
    per = size // (G ** 3 * ncomp)
    assert per in (4, 8) and size == G ** 3 * ncomp * per, f"{path}: {size} bytes for {G}^3 x {ncomp}"
    a = np.fromfile(path, dtype=np.float32 if per == 4 else np.float64).astype(np.float64)
    return (a.reshape(-1, ncomp) if ncomp > 1 else a), per
def cmp(a, b):
    sc = float(np.max(np.abs(a))) or 1.0
    d = np.abs(a - b)
    return abs(float(a.mean() - b.mean())) / sc, float(d.max()) / sc, float((d > 1e-3 * sc).mean())
def close(m, p, f):      # the parity class (sample flips, not a different estimator)
    return m < 1e-5 and p < 5e-2 and f < 1e-3
# D1 dtype
for name, per_want in (("ps_f.a_den", 4), ("ps_d.a_den", 8), ("dt_f.a_den", 4), ("dt_d.a_den", 8)):
    _, per = rd(tmp / name)
    check(f"D1 {name} is written with {per_want} bytes per value", per == per_want, str(per))
# D2 phase-space grids: double vs single
fd, _ = rd(tmp / "ps_f.a_den"); dd, _ = rd(tmp / "ps_d.a_den")
m, p, f = cmp(fd, dd)
check("D2 PS density, double vs single: mean 1e-5, per cell 5e-2 of peak outside a 1e-3 fraction", close(m, p, f), f"mean-rel {m:.1e} peak-rel {p:.1e} frac {f:.1e}")
# ... and cell by cell: the Eulerian positions are double in both builds (17 Dec), so a caustic cell no longer moves
# with float-rounded vertex positions (before: up to 11% in a cell here, 101 cells off by more than 1e-3)
pos = dd > 0
rel = np.abs(fd - dd)[pos] / dd[pos]
check("D2 PS exact density, double vs single: every cell to 1e-5 of its own value", pos.any() and float(rel.max()) < 1e-5,
      f"max rel {float(rel.max()):.1e}, {int((rel > 1e-5).sum())} cells above")
fs, _ = rd(tmp / "ps_f.a_streams"); ds, _ = rd(tmp / "ps_d.a_streams")
check("D2 PS stream counts identical", np.array_equal(fs, ds), f"{(fs != ds).sum()} cells differ")
fv, _ = rd(tmp / "ps_f.a_vel", 3); dv, _ = rd(tmp / "ps_d.a_vel", 3)
m, p, f = cmp(fv, dv)
check("D2 PS velocity, double vs single in the parity class", close(m, p, f), f"mean-rel {m:.1e} peak-rel {p:.1e} frac {f:.1e}")
fc, _ = rd(tmp / "ps_f.caustic"); dc, _ = rd(tmp / "ps_d.caustic")
check("D2 PS caustic flags identical", np.array_equal(fc, dc), f"{(fc != dc).sum()} cells differ")
# D3 point evaluation (float64 in both builds)
pf = np.fromfile(tmp / "pts_f.pts_den"); pd = np.fromfile(tmp / "pts_d.pts_den")
sf = np.fromfile(tmp / "pts_f.pts_streams", dtype=np.int32); sd = np.fromfile(tmp / "pts_d.pts_streams", dtype=np.int32)
m, p, f = cmp(pf, pd)
check("D3 point densities, double vs single in the parity class", pf.shape == pd.shape and close(m, p, f), f"mean-rel {m:.1e} peak-rel {p:.1e} frac {f:.1e}")
check("D3 point stream counts identical", np.array_equal(sf, sd))
# D4 standard DTFE
fd, _ = rd(tmp / "dt_f.a_den"); dd, _ = rd(tmp / "dt_d.a_den")
m, p, f = cmp(fd, dd)
check("D4 standard-DTFE density, double vs single in the parity class", close(m, p, f), f"mean-rel {m:.1e} peak-rel {p:.1e} frac {f:.1e}")
# D5 Explore's reader (./lamina, which ci_suite.sh builds before this suite)
if (root / "lamina").is_file():
    ask = [{"output": str(tmp / "ps_d"), "name": "density", "axis": 2, "index": G // 2, "component": "value"}]
    out = subprocess.run([str(root / "lamina"), "explore", "slice", "--dir", str(tmp)], input=json.dumps(ask), capture_output=True, text=True)
    plane = np.array((json.loads(out.stdout or "[{}]")[0]).get("values", []), float)
    want = rd(tmp / "ps_d.a_den")[0].reshape(G, G, G)[:, :, G // 2]
    check("D5 lamina explore slice reads a plane of the float64 grids", plane.size == G * G and np.allclose(plane.ravel(), want.ravel(), rtol=1e-12, atol=0),
          (out.stderr or out.stdout)[-300:])
else:
    print("   SKIP  D5 lamina explore slice: ./lamina is not built")
print("RESULT:", "PASS  (the double pair matches the single pair to float rounding and writes float64)" if ok else "FAIL")
sys.exit(0 if ok else 1)
PYEOF
