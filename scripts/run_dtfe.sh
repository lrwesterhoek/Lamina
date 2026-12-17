#!/usr/bin/env bash
#
# Batch-run standard DTFE over TNG snapshots. Needs LAMINA_DATA_ROOT (or -d, one simulation's folder) and the
# simulation (-s or LAMINA_SIM). It runs 'lamina run dtfe' (./lamina).
#
# Options: -d DIR (--sim-dir), -s SIM (--sim), -g N (--grid), -n K (--subsamples: k^3 Monte-Carlo points per cell),
#   -m (--gpu: starts the program with LAMINA_GPU=1), -e (--exact, the default) or --sampled, --run-mode MODE (gentle,
#   balanced or performance; auto passes nothing), -h (--help), --version; then snapshot numbers (default 99).
# Defaults: 512^3 cells, padding 15, the exact cell average, the density, the velocity and its divergence and shear.
#   Every knob (environment) is in docs/tng.md's knob table; DRY_RUN=1 prints the commands and runs
#   nothing, AUTO_TUNE_REPORT=1 prints the auto-tuner's report per snapshot and computes nothing.
# Outputs: <snapdir>/<OUTPUT_PREFIX>.* (default 'output'; a 'ps_*' prefix is refused) beside <prefix>.runlog. A rerun
#   moves the earlier run's files it did not write to <prefix>.superseded/; a killed partitioned run resumes from its
#   checkpoint (LAMINA_RESUME=0 starts over); <prefix>.runlog.lock refuses a second driver on the snapshot.

set -uo pipefail
# The batch driver is 'lamina run dtfe' (src/analysis/tool_run.cc): the options, knobs, outputs and logs above are
# its. This script hands its arguments over untouched ('make lamina' builds it; LAMINA_BIN names another lamina).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"   # the binaries and lamina live one level up
LAMINA_BIN="${LAMINA_BIN:-${REPO_ROOT}/lamina}"
if [ ! -x "${LAMINA_BIN}" ]; then
    echo "Error: no lamina at ${LAMINA_BIN}: this script runs 'lamina run dtfe' ('make lamina' builds it)" >&2
    exit 2
fi
export LAMINA_REPO="${REPO_ROOT}"
exec "${LAMINA_BIN}" run dtfe --as "$0" -- "$@"
