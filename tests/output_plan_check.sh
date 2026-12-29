#!/usr/bin/env bash
# '--list-outputs' (src/output_plan.h) names every file a run writes, at its size: the drivers' disk check reads it.
# For each configuration below, the binary's plan is compared with the files a real run of the same command leaves:
#   every 'sure' file exists at exactly the planned size, a 'maybe' file may be missing, and the run writes no file the
#   plan does not name. Both binaries, grid and point outputs, both '_a' deposits, the face gradient's twins, caustics,
#   dispersion, a scalar, the header and text formats, a partitioned run, a window, the stack windows' --ps-no-diagnostics
#   and the '.tetTouch' of --ps-diagnostics.
#   Then 'lamina diskplan' (the drivers' disk check) against a run followed by 'lamina meanfield' and 'lamina coarse',
#   file by file, and its refusal text.
# Usage: tests/output_plan_check.sh [--no-build]   (needs numpy and h5py)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair

N="${N:-16}"; GRID="${GRID:-16}"; BOX="${BOX:-100.0}"
precision_require "${PS_BIN}" "${DTFE_BIN}"
TMP="${LAMINA_TEST_TMP}/output_plan"
rm -rf "${TMP}"
mkdir -p "${TMP}/logs" "${TMP}/runs"
SNAP="${TMP}/in_crossed.hdf5"
PTS="${TMP}/in_points.txt"
PTSBIN="${TMP}/in_points.bin"

echo "============================================================"
echo " --list-outputs against real runs   N=${N}^3  grid=${GRID}^3"
echo "============================================================"

build_target "${1:-}" PS-DTFE o_ps
build_target "${1:-}" DTFE o
[ -x "${PS_BIN}" ] || { echo "FAIL: ${PS_BIN} not built"; exit 1; }
[ -x "${DTFE_BIN}" ] || { echo "FAIL: ${DTFE_BIN} not built"; exit 1; }

echo ">> the crossed waves (with a scalar 'Potential') and two point files ..."
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP}" --n "${N}" --box "${BOX}" \
    --amplitude-factor 1.3 --crossed-waves >/dev/null
"${PY}" - "${SNAP}" "${PTS}" "${PTSBIN}" "${BOX}" <<'PY'
import sys
import h5py
import numpy as np
snap, pts, ptsbin, box = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
with h5py.File(snap, "r+") as f:
    x = f["PartType1/Coordinates"][...]
    f["PartType1"].create_dataset("Potential", data=np.cos(x[:, 0] * 2 * np.pi / box).astype(np.float32))
rng = np.random.default_rng(3)
p = rng.uniform(0.0, box, size=(37, 3))
np.savetxt(pts, p, fmt="%.6f")          # 37 text points
p[:29].astype(np.float64).tofile(ptsbin)  # 29 raw points
PY

FAILS=0; PASS=0
# case_ <name> <binary> <options...>: the plan, then the run, then the comparison (the run root is runs/<name>)
case_() {
    local name="$1" bin="$2"; shift 2
    if [ -n "${ONLY:-}" ] && [[ " ${ONLY} " != *" ${name} "* ]]; then return; fi   # ONLY='name ...': those cases alone
    local out="${TMP}/runs/${name}" log="${TMP}/logs/${name}.log" plan="${TMP}/logs/${name}.plan"
    local args=("${SNAP}" "${out}" --grid "${GRID}" --input-format 105 --mpc-unit 1 --periodic --verbose 1 "$@")
    rm -f "${out}".*
    if ! "${bin}" "${args[@]}" --list-outputs > "${plan}" 2> "${log}.plan-err"; then
        echo "  FAIL ${name}: --list-outputs failed"; sed 's/^/      | /' "${log}.plan-err" | tail -n 15
        FAILS=$((FAILS+1)); return
    fi
    set +e
    "${bin}" "${args[@]}" > "${log}" 2>&1
    local rc=$?
    set -e
    die_on_failed_run "${rc}" "${log}" "${bin}"
    if "${PY}" - "${plan}" "${out}" <<'PY'
import os
import sys
plan, root = sys.argv[1], sys.argv[2]
d, base = os.path.dirname(root), os.path.basename(root)
lines = [l.split(None, 6) for l in open(plan) if l.startswith("OUTPUT-PLAN ")]
total = [l.split() for l in open(plan) if l.startswith("OUTPUT-PLAN-TOTAL ")]
bad = []
want = {}
for w in lines:
    size, sfx, values, cells, how = int(w[1]), w[2], int(w[3]), int(w[4]), w[5]
    why = w[6].strip() if len(w) > 6 else ""
    want[sfx] = (size, how, why)
if len(total) != 1 or int(total[0][1]) != sum(v[0] for v in want.values()) or int(total[0][2]) != len(want):
    bad.append("the OUTPUT-PLAN-TOTAL line does not add up")
whole = any("the whole grid counted" in why for _, _, why in want.values())
# the run's files: '<root>.*' less the run's own logs and sidecars ('.runlog*')
have = {}
for n in os.listdir(d):
    if n.startswith(base + ".") and ".runlog" not in n:
        have["." + n[len(base) + 1:]] = os.path.getsize(os.path.join(d, n))
for sfx, size in sorted(have.items()):
    if sfx not in want:
        bad.append(f"{sfx}: written ({size} B) but not in the plan")
for sfx, (size, how, why) in sorted(want.items()):
    if sfx not in have:
        if how == "sure":
            bad.append(f"{sfx}: planned 'sure' but not written")
        continue
    got = have[sfx]
    if how == "sure" and got != size:
        bad.append(f"{sfx}: planned {size} B, written {got} B")
    elif how == "maybe" and (whole or "estimated" in why):
        if not (0 < got <= size):                          # a text size, a window's cells: the plan is an upper bound
            bad.append(f"{sfx}: estimated at most {size} B, written {got} B")
    elif how == "maybe" and "streams per point" not in why and got != size:
        bad.append(f"{sfx}: planned {size} B (maybe), written {got} B")
for b in bad:
    print("      " + b)
print(f"      {len(have)} files, {sum(have.values())} B; plan {len(want)} files")
sys.exit(1 if bad else 0)
PY
    then echo "  PASS ${name}"; PASS=$((PASS+1))
    else echo "  FAIL ${name}"; FAILS=$((FAILS+1)); fi
}

ALL_A=(density_a velocity_a divergence_a shear_a vorticity_a gradient_a)

echo ">> a part of the box: what covers it is noted beside the grids"
case_ dtfe_region "${DTFE_BIN}" --field density_a velocity_a --region 0.25 0.75 0.25 0.75 0.25 0.75
case_ dtfe_box "${DTFE_BIN}" --field density_a velocity_a --box 0 "${BOX}" 0 "${BOX}" 0 "${BOX}"

echo ">> PS-DTFE"
case_ ps_driver_default "${PS_BIN}" --field "${ALL_A[@]}" --ps-no-stream-average
case_ ps_twins_all "${PS_BIN}" --field "${ALL_A[@]}"
case_ ps_twins_some "${PS_BIN}" --field "${ALL_A[@]}" --ps-stream-twins divergence shear
case_ ps_no_mass_flux "${PS_BIN}" --field density_a velocity_a divergence_a --ps-no-mass-flux
case_ ps_per_tet "${PS_BIN}" --field density_a velocity_a gradient_a vorticity_a --per-tet-gradient
case_ ps_sampled "${PS_BIN}" --field density_a velocity_a gradient_a --sampled --subsamples 2
case_ ps_unaveraged "${PS_BIN}" --field density velocity divergence density_a
case_ ps_caustics "${PS_BIN}" --field density_a velocity_a --ps-caustics
case_ ps_no_diagnostics "${PS_BIN}" --field density_a velocity_a --ps-caustics --exact --ps-no-diagnostics
precision_double || case_ ps_map "${PS_BIN}" --field density_a --ps-map
precision_double || case_ ps_annihilation "${PS_BIN}" --ps-annihilation
case_ ps_diagnostics "${PS_BIN}" --field density_a velocity_a --exact --ps-diagnostics
case_ ps_window "${PS_BIN}" --field density_a velocity_a --exact --ps-caustics --grid-window 0 25 0 25 0 25
case_ ps_window_over_edge "${PS_BIN}" --field density_a --grid-window -6.25 18.75 -6.25 18.75 -6.25 18.75
case_ ps_dispersion "${PS_BIN}" --field density_a dispersion_a dispersion
case_ ps_scalar "${PS_BIN}" --field density_a scalar_a scalarGradient_a --scalar-dataset Potential
case_ ps_points "${PS_BIN}" --field density_a --sample-points "${PTS}" --pts-den-grad --pts-vel-grad --ps-caustics \
    --ps-per-stream --ps-per-stream-ids --ps-per-stream-lagrangian
case_ ps_points_raw "${PS_BIN}" --field density --sample-points "${PTSBIN}"
case_ ps_partitioned "${PS_BIN}" --field "${ALL_A[@]}" --ps-no-stream-average --partition 2 2 2
case_ ps_curved_cells "${PS_BIN}" --field "${ALL_A[@]}" dispersion_a --ps-caustics --ps-elements quadratic
case_ ps_smooth_sheet "${PS_BIN}" --field "${ALL_A[@]}" --ps-caustics --ps-elements smooth --ps-no-stream-average
case_ ps_header_format "${PS_BIN}" --field density_a velocity_a -o 100
case_ ps_text_format "${PS_BIN}" --field density_a velocity_a -o 111

# the points of a slice that does not exist yet (29, as in the raw file): the same files as with its file
if [ -z "${ONLY:-}" ] || [[ " ${ONLY} " == *" ps_points_to_come "* ]]; then
    come=("${SNAP}" "${TMP}/come" --grid "${GRID}" --input-format 105 --mpc-unit 1 --periodic --field density --ps-caustics --list-outputs)
    there="$("${PS_BIN}" "${come[@]}" --sample-points "${PTSBIN}" --pts-vel-grad)"
    if [ "$(grep -c ' \.pts_' <<< "${there}")" = 6 ] \
       && [ "$(LAMINA_AUTO_PTS_N=29 LAMINA_AUTO_PTS_VEL_GRAD=1 "${PS_BIN}" "${come[@]}")" = "${there}" ]; then
        echo "  PASS ps_points_to_come"; PASS=$((PASS+1))
    else echo "  FAIL ps_points_to_come: a slice that does not exist yet has another plan than its file"; FAILS=$((FAILS+1)); fi
fi

echo ">> DTFE"
case_ dtfe_all "${DTFE_BIN}" --field "${ALL_A[@]}"
case_ dtfe_std "${DTFE_BIN}" --field density_a velocity_a velocityStd_a --average-method 2
case_ dtfe_unaveraged "${DTFE_BIN}" --field density velocity gradient shear
case_ dtfe_sampled "${DTFE_BIN}" --field density_a velocity_a --sampled
case_ dtfe_points "${DTFE_BIN}" --field density_a --sample-points "${PTS}" --pts-den-grad --pts-vel-grad
case_ dtfe_cic "${DTFE_BIN}" --field density_a velocity_a --cic
case_ dtfe_partitioned "${DTFE_BIN}" --field "${ALL_A[@]}" --partition 2 2 2
case_ dtfe_header_format "${DTFE_BIN}" --field density_a -o 100

# 'lamina diskplan' (src/analysis/jobs/disk_plan.h): the plan for a run and its after-steps against what the run, then
# 'lamina meanfield' and 'lamina coarse' leave (the drivers' steps). The output sits beside a 'combined_099.hdf5', where
# the mean-field step finds the box.
LAM="${ROOT}/lamina"
if [ -x "${LAM}" ]; then
    echo ">> lamina diskplan: the run, then lamina meanfield and lamina coarse"
    DP="${TMP}/dp/snapdir_099"
    mkdir -p "${DP}"
    ln -sfn "${SNAP}" "${DP}/combined_099.hdf5"
    # dcase_ <name> <mean-field defaults 0|1> <extras> <binary> <options...>
    dcase_() {
        local name="$1" defaults="$2" extra="$3" bin="$4"; shift 4
        if [ -n "${ONLY:-}" ] && [[ " ${ONLY} " != *" ${name} "* ]]; then return; fi
        local out="${DP}/${name}" log="${TMP}/logs/${name}.log" plan="${TMP}/logs/${name}.diskplan"
        local args=("${SNAP}" "${out}" --grid "${GRID}" --input-format 105 --mpc-unit 1 --periodic --verbose 1 "$@")
        rm -rf "${out}".* "${DP}"/coarse*/"${name}".*
        local dp=(--meanfield "${defaults}" --coarse 1 --coarse-levels "8 4")
        [ -n "${extra}" ] && dp+=(--extra "${extra}")
        if ! "${LAM}" diskplan "${dp[@]}" -- "${bin}" "${args[@]}" > "${plan}" 2> "${log}.plan-err"; then
            echo "  FAIL ${name}: lamina diskplan failed"; sed 's/^/      | /' "${log}.plan-err" | tail -n 15
            FAILS=$((FAILS+1)); return
        fi
        set +e
        "${bin}" "${args[@]}" > "${log}" 2>&1
        local rc=$?
        set -e
        die_on_failed_run "${rc}" "${log}" "${bin}"
        local mf=("${out}")
        [ -n "${extra}" ] && mf+=(--extra "${extra}")
        [ "${defaults}" = 1 ] || mf+=(--no-defaults)
        { "${LAM}" meanfield "${mf[@]}" && "${LAM}" coarse "${out}" --levels 8 4; } >> "${log}" 2>&1 \
            || { echo "  FAIL ${name}: the after-steps failed"; tail -n 10 "${log}" | sed 's/^/      | /'; FAILS=$((FAILS+1)); return; }
        if "${PY}" - "${plan}" "${out}" <<'PY'
import os
import sys
plan, root = sys.argv[1], sys.argv[2]
d, base = os.path.dirname(root), os.path.basename(root)
want, stage = {}, 0
for line in open(plan):
    w = line.rstrip("\n").split("\t")
    if w[0] == "DISK-PLAN":
        size, step, how, path = int(w[1]), w[2], w[3], w[4]
        if step == "meanfield-stage":
            stage += size
        else:
            want[os.path.relpath(path, d)] = (size, step, how)
need = [l.rstrip("\n").split("\t") for l in open(plan) if l.startswith("DISK-PLAN-NEED\t")]
bad = []
if not need or int(need[0][1]) != sum(v[0] for v in want.values()) + stage:
    bad.append("the DISK-PLAN-NEED line does not add up")
have = {}
for top, _dirs, files in os.walk(d):
    for n in files:
        if n.startswith(base + ".") and ".runlog" not in n and not n.endswith(".json"):
            p = os.path.join(top, n)
            have[os.path.relpath(p, d)] = os.path.getsize(p)
for rel, size in sorted(have.items()):
    if rel not in want:
        bad.append(f"{rel}: written ({size} B) but not in the plan")
for rel, (size, step, how) in sorted(want.items()):
    if rel not in have:
        if how == "sure":
            bad.append(f"{rel} ({step}): planned but not written")
    elif have[rel] != size:
        bad.append(f"{rel} ({step}): planned {size} B, written {have[rel]} B")
steps = {}
for rel, (size, step, how) in want.items():
    steps[step] = steps.get(step, 0) + 1
for b in bad:
    print("      " + b)
print(f"      {len(have)} files; plan {', '.join(f'{k} {v}' for k, v in sorted(steps.items()))}, stage {stage} B")
sys.exit(1 if bad else 0)
PY
        then echo "  PASS ${name}"; PASS=$((PASS+1))
        else echo "  FAIL ${name}"; FAILS=$((FAILS+1)); fi
    }
    dcase_ dp_ps_face 1 "potential qcriterion helmholtz tidal momentum density_gradient" "${PS_BIN}" \
        --field "${ALL_A[@]}" --ps-no-stream-average
    dcase_ dp_ps_face_some 1 "" "${PS_BIN}" --field density_a velocity_a divergence_a shear_a
    dcase_ dp_ps_per_tet 1 "helicity" "${PS_BIN}" --field density_a velocity_a divergence_a --per-tet-gradient --ps-caustics
    dcase_ dp_dtfe 1 "potential acceleration" "${DTFE_BIN}" --field density_a velocity_a divergence_a
    # the refusal: a grid no disk holds, its share of each step named
    if [ -z "${ONLY:-}" ] || [[ " ${ONLY} " == *" dp_refuse "* ]]; then
        set +e
        "${LAM}" diskplan --check --meanfield 1 --coarse 1 -- "${PS_BIN}" "${SNAP}" "${DP}/big" --grid 8192 --periodic \
            --field density_a velocity_a divergence_a --per-tet-gradient > "${TMP}/logs/dp_refuse.log" 2>&1
        rc=$?
        set -e
        DPN="${DP}"   # (Windows: the program names the folder as 'D:/...')
        if command -v cygpath > /dev/null 2>&1; then DPN="$(cygpath -m "${DP}")"; fi
        if [ "${rc}" = 1 ] && grep -Eq "^  Error: ${DPN} has [0-9.,]+ GB free; this run needs about [0-9.,]+ GB$" "${TMP}/logs/dp_refuse.log"; then
            echo "  PASS dp_refuse"; PASS=$((PASS+1))
        else
            echo "  FAIL dp_refuse (exit ${rc})"; sed 's/^/      | /' "${TMP}/logs/dp_refuse.log"; FAILS=$((FAILS+1))
        fi
    fi
else
    echo "  SKIP lamina diskplan: ./lamina is not built (make lamina)"
fi

echo "RESULT: ${PASS} passed, ${FAILS} failed"
[ "${FAILS}" = 0 ]
