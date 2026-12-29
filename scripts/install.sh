#!/usr/bin/env bash
# One-command reinstall + full recompile of DTFE and PS-DTFE, platform-aware.
#
#   ./install.sh              install any missing dependencies, wipe the build, and rebuild BOTH binaries (plus every
#                             double or 2D pair already built, which 'make clean' deletes too)
#   ./install.sh --no-deps    skip the dependency-installation step (just clean + rebuild)
#   ./install.sh --docker     build the containerized LINUX image instead (docker build .).
#                             NOTE: a container is a Linux VM even on a Mac. For native macOS binaries run
#                             this script WITHOUT --docker.
#   ./install.sh --jobs N     parallel build jobs (default: all cores)
#   ./install.sh --no-python  skip step 3 (the editable 'pip install -e python' of dtfelib)
#   ./install.sh --no-gui     skip step 4 (the Qt app lamina-app; e.g. on a cluster)
#   ./install.sh --no-app     build the app, but no "Lamina" app / Desktop shortcut
#   ./install.sh --double     ALSO build the double-precision pair (DTFE-double / PS-DTFE-double, DOUBLE=1):
#                             every position and field in double
#
# The app (scripts/gui.sh) is ./lamina-app, built against Qt 6 (step 1 installs it). It never fails the
# install: the binaries come first. Then scripts/install_gui_app.sh makes it launchable like any application: "Lamina.app" in
# /Applications + a Desktop shortcut on macOS (give it Full Disk Access once: the repository and
# the data are on protected locations), a .desktop entry on Linux.
#
# After it, Python can drive the binaries directly:
#     from dtfelib import Estimator
#     est = Estimator("snapshot.hdf5"); est(points).density
#
# Idempotent: safe to re-run any time; the double and 2D pairs already built are rebuilt as well.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."   # run from the repo root (this script lives in scripts/)
source scripts/install_lib.sh            # backup_binaries / restore_binaries / build_failed_hint / term_colours

term_colours
info()  { echo -e "${BLUE}[install]${NC} $1"; }
good()  { echo -e "${GREEN}[install]${NC} $1"; }
warn()  { echo -e "${YELLOW}[install]${NC} $1"; }
fail()  { echo -e "${RED}[install]${NC} $1"; exit 1; }

DO_DEPS=1
USE_DOCKER=0
DO_PYTHON=1
DO_GUI=1
DO_APP=1
PREC_ARG=""
JOBS="$( (sysctl -n hw.ncpu || nproc || echo 4) 2>/dev/null | head -1 )"
while [ $# -gt 0 ]; do
    case "$1" in
        --no-deps) DO_DEPS=0 ;;
        --cpu) ;;                            # (older commands give it)
        --docker)  USE_DOCKER=1 ;;
        --no-python) DO_PYTHON=0 ;;
        --no-gui)  DO_GUI=0 ;;
        --no-app)  DO_APP=0 ;;
        --double)  PREC_ARG="DOUBLE=1" ;;   # the double pair is built in addition
        --jobs)    shift; JOBS="${1:?--jobs needs a number}" ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) fail "unknown option '$1' (see ./install.sh --help)" ;;
    esac
    shift
done

# ---------------------------------------------------------------- docker path (opt-in)
if [ "$USE_DOCKER" -eq 1 ]; then
    command -v docker >/dev/null 2>&1 || fail "docker CLI not found"
    docker info >/dev/null 2>&1 \
        || fail "no running docker daemon (install/start Docker Desktop, OrbStack or colima first)"
    warn "docker builds a LINUX image. For native macOS binaries run ./install.sh without --docker."
    exec docker build -t dtfe .
fi

# ---------------------------------------------------------------- 1/5 dependencies
UNAME_S="$(uname -s)"
if [ "$DO_DEPS" -eq 1 ]; then
    info "step 1/5: installing missing dependencies (skip with --no-deps)"
    rc=0; bash scripts/install_dependencies.sh || rc=$?
    if [ "$rc" -eq 3 ]; then                 # the Xcode Command Line Tools install was just started
        warn "finish the Xcode Command Line Tools installation (its own window), then rerun ./scripts/install.sh"
        exit 3
    elif [ "$rc" -ne 0 ]; then
        warn "install_dependencies.sh failed (exit $rc); nothing was built"
        exit "$rc"
    fi
else
    info "step 1/5: skipped (--no-deps)"
fi
make deps-check
# optional: the tbb library lets the 3D binaries (DTFE and PS-DTFE) insert large tessellations in parallel (Makefile
# TBB=auto detects it)
TBB_INC="$([ "$UNAME_S" = "Darwin" ] && echo "$(brew --prefix tbb 2>/dev/null)/include" || echo /usr/include)"
if [ -f "$TBB_INC/tbb/task_arena.h" ] || [ -f "$TBB_INC/oneapi/tbb/task_arena.h" ]; then
    info "tbb found: the 3D programs build large tessellations in parallel (TBB=0: off)"
else
    warn "tbb not found: the programs tessellate on one core (optional: brew install tbb / apt-get install libtbb-dev)"
fi
# optional: libdeflate compresses/decompresses the tessellation files faster than zlib (Makefile LIBDEFLATE=auto)
DEFL_INC="$([ "$UNAME_S" = "Darwin" ] && echo "$(brew --prefix libdeflate 2>/dev/null)/include" || echo /usr/include)"
if [ -f "$DEFL_INC/libdeflate.h" ]; then
    info "libdeflate found: used for the tessellation files"
else
    warn "libdeflate not found: the tessellation files are written slower (optional: brew install libdeflate / apt-get install libdeflate-dev)"
fi
# optional: c-blosc reads snapshots stored with HDF5's Blosc filter (Makefile BLOSC=auto)
BLOSC_INC="$([ "$UNAME_S" = "Darwin" ] && echo "$(brew --prefix c-blosc 2>/dev/null)/include" || echo /usr/include)"
if [ -f "$BLOSC_INC/blosc.h" ]; then
    info "c-blosc found: Quijote's and CAMELS' compressed snapshots are read as they are"
else
    warn "c-blosc not found: Quijote's and CAMELS' compressed snapshots cannot be read (optional: brew install c-blosc / apt-get install libblosc-dev)"
fi

# ---------------------------------------------------------------- 2/5 clean rebuild
# The binaries already there are kept aside until the new ones have LINKED; the build goes through a log, and on
# a failure its tail and the usual causes are printed and the old binaries come back.
info "step 2/5: make clean + rebuild (jobs: ${JOBS})"
# 'make clean' deletes EVERY binary set, the double and 2D ones too: the sets already built are noted first
# and rebuilt below.
EXTRA_SETS=()                              # make arguments per extra set, after the single pair
EXTRA_NAMES=""
if [ -n "$PREC_ARG" ] || [ -f DTFE-double ] || [ -f PS-DTFE-double ]; then
    EXTRA_SETS+=("DOUBLE=1"); EXTRA_NAMES="${EXTRA_NAMES} ./DTFE-double ./PS-DTFE-double"
fi
if [ -f DTFE-2d ] || [ -f PS-DTFE-2d ]; then
    EXTRA_SETS+=("DIM=2"); EXTRA_NAMES="${EXTRA_NAMES} ./DTFE-2d ./PS-DTFE-2d"
fi
if [ -f DTFE-2d-double ] || [ -f PS-DTFE-2d-double ]; then
    EXTRA_SETS+=("DIM=2 DOUBLE=1"); EXTRA_NAMES="${EXTRA_NAMES} ./DTFE-2d-double ./PS-DTFE-2d-double"
fi
[ -n "$EXTRA_NAMES" ] && info "also to be rebuilt (built already, or asked for):${EXTRA_NAMES}"
BUILD_LOG="$(mktemp -t dtfe-install-build.XXXXXX)"
BACKUP_DIR="$(mktemp -d -t dtfe-install-backup.XXXXXX)"
kept="$(backup_binaries "$BACKUP_DIR")"
[ "$kept" -gt 0 ] && info "programs built before stay in place until the new ones are ready ($kept)"
on_build_error() {
    warn "the build FAILED (log: ${BUILD_LOG})"
    build_failed_hint "$BUILD_LOG" 20
    if [ "$(restore_binaries "$BACKUP_DIR")" -gt 0 ]; then
        warn "the previous programs are back in place (nothing of yours was lost)"
    fi
    exit 1
}
trap on_build_error ERR
make clean >/dev/null
make DTFE    -j"$JOBS" 2>&1 | tee -a "$BUILD_LOG"
make PS-DTFE -j"$JOBS" 2>&1 | tee -a "$BUILD_LOG"
# ./lamina (voids, stacks, coarse copies, image planes, merges)
make lamina -j"$JOBS" 2>&1 | tee -a "$BUILD_LOG"
# the double and 2D sets noted above: their own object directories and binary names; inside the trap, so a
# failure brings the old binaries back
for set_args in ${EXTRA_SETS[@]+"${EXTRA_SETS[@]}"}; do
    # shellcheck disable=SC2086  # set_args is deliberately word-split ("DIM=2 DOUBLE=1", ...)
    make DTFE    $set_args -j"$JOBS" 2>&1 | tee -a "$BUILD_LOG"
    # shellcheck disable=SC2086
    make PS-DTFE $set_args -j"$JOBS" 2>&1 | tee -a "$BUILD_LOG"
done
trap - ERR
rm -rf "$BACKUP_DIR"

# ---------------------------------------------------------------- 3/5 python package
if [ "$DO_PYTHON" -eq 1 ]; then
    PY="${PYTHON:-python3}"
    info "step 3/5: pip install -e python  (dtfelib, editable; skip with --no-python)"
    if ! command -v "$PY" >/dev/null 2>&1; then
        warn "no '$PY' found; skipped. Install dtfelib later with: python3 -m pip install -e python"
    elif "$PY" -m pip install -e python; then
        good "dtfelib installed: 'from dtfelib import Estimator' works from any directory"
    else
        # e.g. PEP 668 'externally-managed-environment' on a Homebrew/system interpreter
        warn "pip could not install dtfelib into '$PY' (see above). The programs are built;"
        warn "install dtfelib inside a virtual environment instead:"
        warn "    python3 -m venv .venv && . .venv/bin/activate && pip install -e python"
    fi
else
    info "step 3/5: skipped (--no-python)"
fi

# ---------------------------------------------------------------- 4/5 the app
GUI_STATE="not built (--no-gui)"
if [ "$DO_GUI" -eq 1 ]; then
    info "step 4/5: the app -> ./lamina-app (Qt 6; skip with --no-gui)"
    GUI_STATE="NOT built (see the warnings of step 4)"
    if ! make lamina-app -j"$JOBS"; then
        warn "could not build lamina-app: it needs Qt 6 (brew install qt / apt-get install qt6-base-dev"
        warn "qt6-base-private-dev qt6-shadertools-dev for the 3D view on the GPU); the programs are built"
    elif ! QT_QPA_PLATFORM=offscreen ./lamina-app --help >/dev/null 2>&1; then
        warn "lamina-app is built but Qt's libraries do not load. On Debian/Ubuntu:"
        warn "    sudo apt-get install libegl1 libgl1 libxkbcommon0 libfontconfig1 libdbus-1-3 libxcb-cursor0"
        GUI_STATE="built, but Qt does not load"
    else
        GUI_STATE="ready"
        good "app ready: scripts/gui.sh"
    fi
    if [ "$GUI_STATE" = "ready" ] && [ "$DO_APP" -eq 1 ]; then
        if bash scripts/install_gui_app.sh; then
            GUI_STATE="ready (Lamina: Applications + Desktop)"
        else
            warn "could not make the Lamina app (see above); scripts/gui.sh still works"
        fi
    fi
else
    info "step 4/5: skipped (--no-gui)"
fi

# ---------------------------------------------------------------- 5/5 report + verify hints
good "step 5/5: done -- ./DTFE, ./PS-DTFE${EXTRA_NAMES} and ./lamina rebuilt; app: ${GUI_STATE}"
if [ -n "$PREC_ARG" ]; then
    info "double-precision pair: ./DTFE-double and ./PS-DTFE-double (objects in o_d/ and o_ps_d/);"
    info "the run scripts pick it with LAMINA_PRECISION=double, the app with its precision setting"
fi
info "verify with the fast checks:"
info "    tests/ps_smoke_test.sh --no-build"
info "    tests/ps_point_eval_check.sh --no-build"
case "$GUI_STATE" in ready*) info "    python3 tests/py_lamina_tabs_test.py   (the app's job tabs)" ;; esac
exit 0
