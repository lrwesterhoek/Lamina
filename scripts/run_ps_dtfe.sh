#!/usr/bin/env bash
# Batch-run PS-DTFE over TNG snapshots: each particle needs its position and its initial (Lagrangian) position
# (Gadget HDF5: the snapshot's own or combined_ics.hdf5). Needs LAMINA_DATA_ROOT (or -d, one simulation's folder) and
# the simulation (-s or LAMINA_SIM). It runs 'lamina run ps' (./lamina).
#
# Options: -d DIR (--sim-dir), -s SIM (--sim), -g N (--grid), -n K (--subsamples: k^3 points per cell of the sampled
#   deposit), -m (--gpu: starts the program with LAMINA_GPU=1), -e (--exact, the default) or --sampled, --run-mode MODE
#   (gentle, balanced or performance; auto passes nothing), -h (--help), --version; then snapshot numbers (default 99).
# Defaults: 512^3 cells, the exact deposit, vertex masses, the caustics, the density, the velocity and its divergence
#   and shear, the program's gradient route and GPU share. Every knob (environment) is in docs/tng.md's
#   knob table; DRY_RUN=1 prints the commands and runs nothing, AUTO_TUNE_REPORT=1 prints the auto-tuner's report.
# Outputs: <snapdir>/<OUTPUT_PREFIX>.* (default 'ps_output'; 'ps_smooth' with PS_ELEMENTS=smooth) beside <prefix>.runlog. A rerun moves the earlier run's
#   files it did not write to <prefix>.superseded/; a killed partitioned run resumes from its checkpoint
#   (LAMINA_RESUME=0 starts over); <prefix>.runlog.lock refuses a second driver on the snapshot.

set -uo pipefail
# The batch driver is 'lamina run ps' (src/analysis/tool_run.cc): the options, knobs, outputs and logs above are
# its. This script hands its arguments over untouched ('make lamina' builds it; LAMINA_BIN names another lamina).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"   # the binaries and lamina live one level up
LAMINA_BIN="${LAMINA_BIN:-${REPO_ROOT}/lamina}"
if [ ! -x "${LAMINA_BIN}" ]; then
    echo "Error: no lamina at ${LAMINA_BIN}: this script runs 'lamina run ps' ('make lamina' builds it)" >&2
    exit 2
fi
export LAMINA_REPO="${REPO_ROOT}"
exec "${LAMINA_BIN}" run ps --as "$0" -- "$@"
