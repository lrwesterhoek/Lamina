#!/usr/bin/env bash
# PS-DTFE --ps-flat-tets: tetrahedra flatter than the degeneracy tolerance (|det| < 1e-6 edge^3, at folds) are kept,
# thickened along their normal, instead of dropped.
#   F1  default masses: dropping loses their mass, keeping them makes the mean density exactly 1
#   F2  the run log counts them (kept with the option, dropped without)
#   F3  --ps-vertex-mass: the mean is 1 either way (the degrees count the kept tets alike)
#   F4  the volume-weighted grids (streams) barely move: a flat tet has (almost) no volume
# Usage: tests/ps_flat_tets_check.sh [--no-build]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
BIN="${PS_BIN}"
precision_require "${BIN}"
TMP="${LAMINA_TEST_TMP}/ps_flat_tets_check"
rm -rf "${TMP}"; mkdir -p "${TMP}"
echo "============================================================"
echo " PS-DTFE --ps-flat-tets check (${BIN})"
echo "============================================================"
build_target "${1:-}" PS-DTFE o_ps
[ -x "${BIN}" ] || { echo "FAIL: ${BIN} not built"; exit 1; }
FULL_HELP="$("${BIN}" --full-help 2>/dev/null)" || { echo "FAIL: ${BIN} --full-help exited non-zero"; exit 1; }
grep -q -- '--ps-flat-tets' <<<"${FULL_HELP}" || skip_or_fail "this PS-DTFE has no --ps-flat-tets."
SNAP="${TMP}/crossed32j.hdf5"   # jittered crossed waves: a few hundred tets squashed flat at the folds
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP}" --n 32 --box 100 --crossed-waves --jitter-frac 0.05 >/dev/null
COMMON=(--periodic --input-format 105 --mpc-unit 1000 --exact --field density_a velocity_a --grid 48)
for tag in drop keep drop_vm keep_vm; do
    extra=()
    case "${tag}" in keep*) extra+=(--ps-flat-tets) ;; esac
    case "${tag}" in *_vm) extra+=(--ps-vertex-mass) ;; esac
    "${BIN}" "${SNAP}" "${TMP}/${tag}" "${COMMON[@]}" ${extra[@]+"${extra[@]}"} > "${TMP}/${tag}.log" 2>&1 \
        || { echo "FAIL: run ${tag} exited non-zero (log ${TMP}/${tag}.log)"; exit 1; }
done
"${PY}" - "${TMP}" <<'PY'
import re, sys
import numpy as np
tmp = sys.argv[1]
ok = True
def check(label, cond, detail):
    global ok
    print(f"   {'OK  ' if cond else 'FAIL'} {label}: {detail}")
    ok &= bool(cond)
import os
REAL = np.dtype(os.environ.get("LAMINA_TEST_REAL", "float32"))   # the grids: tests/precision.sh
def grid(tag, sfx): return np.fromfile(f"{tmp}/{tag}.{sfx}", REAL).astype(np.float64)
def counts(tag):
    m = re.search(r"flat tetrahedra[^:]*: (\d+) kept thickened.*?, (\d+) dropped", open(f"{tmp}/{tag}.log").read())
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)
kd, dd = counts("drop"); kk, dk = counts("keep")
check("F2 the log counts the flat tets", kd == 0 and dd and dd > 0 and kk == dd and dk == 0,
      f"without the option {kd} kept / {dd} dropped, with it {kk} kept / {dk} dropped")
md, mk = grid("drop", "a_den").mean(), grid("keep", "a_den").mean()
check("F1 dropping loses mass", md < 1. - 1e-4, f"mean rho/rho_bar = {md:.8f}")
check("F1 keeping them conserves it", abs(mk - 1.) < 1e-7, f"mean rho/rho_bar = {mk:.10f}")
mdv, mkv = grid("drop_vm", "a_den").mean(), grid("keep_vm", "a_den").mean()
check("F3 --ps-vertex-mass conserves mass either way", abs(mdv - 1.) < 1e-7 and abs(mkv - 1.) < 1e-7,
      f"means {mdv:.10f} (dropped) and {mkv:.10f} (kept)")
sd, sk = grid("drop", "a_streams"), grid("keep", "a_streams")
rel = np.max(np.abs(sk - sd) / sd)
check("F4 the streams barely move", rel < 1e-4, f"max rel change {rel:.2e}")
sys.exit(0 if ok else 1)
PY
rc=$?
echo "------------------------------------------------------------"
[ ${rc} -eq 0 ] && echo "RESULT: PASS  (--ps-flat-tets keeps the flat tets' mass)" || echo "RESULT: FAIL"
exit ${rc}
