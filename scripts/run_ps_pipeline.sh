#!/usr/bin/env bash
# COMPUTE ONLY: for every snapshot of every simulation in SIMS, run run_ps_dtfe.sh and point-evaluate a full-box
# image plane of the phase-space fields in the same run (one triangulation). No plotting: render the figures with
#     python3 python/plot/plot_pointeval.py --sims all
#
#   SIMS=all ./run_ps_pipeline.sh                   # every simulation and snapshot on disk
#   SIMS="TNG100-3-Dark" ./run_ps_pipeline.sh       # one simulation
#   DRY_RUN=1 ./run_ps_pipeline.sh                  # print the plan, run nothing
#   ./run_ps_pipeline.sh --help                     # this header, nothing run (--version: the revision)
#
# Resumable: a snapshot is skipped when its outputs are newer than its inputs and its run log shows the same settings
# (not the device, run mode, GPU share, split or build); FORCE=1 recomputes everything. The plane file is made once
# per simulation and remade, making every snapshot stale, when its geometry changes. The .pts_* files stay on disk:
# they are the input of every figure.
# Knobs (environment; docs/tng.md's pipeline table): LAMINA_DATA_ROOT and SIMS (both required), SNAPS, NU, AXIS, CENTER,
# PLANES, THICKNESS, SUPERSAMPLE, PLANE_WINDOW, PTS_VEL_GRAD, FORCE, PYTHON; the others (GRID_SIZE, FIELDS, LAMINA_GPU,
# LAMINA_EXACT_AVERAGE, LAMINA_RUN_MODE, ...) go on to run_ps_dtfe.sh.

set -uo pipefail
# The batch driver is 'lamina run pipeline' (src/analysis/tool_run.cc): the options, knobs, outputs and logs above are
# its. This script hands its arguments over untouched ('make lamina' builds it; LAMINA_BIN names another lamina).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"   # the binaries and lamina live one level up
LAMINA_BIN="${LAMINA_BIN:-${REPO_ROOT}/lamina}"
if [ ! -x "${LAMINA_BIN}" ]; then
    echo "Error: no lamina at ${LAMINA_BIN}: this script runs 'lamina run pipeline' ('make lamina' builds it)" >&2
    exit 2
fi
export LAMINA_REPO="${REPO_ROOT}"
exec "${LAMINA_BIN}" run pipeline --as "$0" -- "$@"
