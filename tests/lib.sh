# Sourced by tests/precision.sh and by the suites that skip it: the python the suites run and the helpers several suites share.
# Prints nothing when sourced and runs only the python probe; the suite's own set -e / -u apply.

# The '_a' average's pin (both binaries and the drivers read it): an export from the caller's shell would steer
# every run that names no '--exact' / '--sampled'.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/legacy_env.sh"   # DTFE_* settings from before the rename
unset LAMINA_EXACT_AVERAGE
# The run mode and the device: the suites' runs were written for the programs' earlier defaults (performance, and the
# CPU unless '--gpu'), so both are pinned here, which also overrides a login export.
export LAMINA_RUN_MODE=performance
export LAMINA_GPU=0
# The whole log: the suites read its details (short_log_test.py: the short one).
export LAMINA_VERBOSE=3
# Checkpoints from the first partition on: the suites that stop and resume runs are far shorter than the 5 minutes before a first one.
export LAMINA_CHECKPOINT_EVERY=0

# A python with numpy and a WORKING h5py: $PYTHON, else the probe in scripts/h5py_python.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/h5py_python.sh"
PY="$(h5py_python)"

# build_target <the suite's first argument> <make target> <object folder>: unless the argument is --no-build or the
# suite runs the double pair (built by 'make ... DOUBLE=1', never here).
build_target() {
    if [ "${1:-}" != "--no-build" ] && ! precision_double; then
        echo ">> building $2 ..."
        BUILD_MODE="$(cat "$3/.build_mode" 2>/dev/null || true)"
        make "$2" ${BUILD_MODE:+"$BUILD_MODE"} >/dev/null
    fi
}

# gpu_backend_of <object folder>: the GPU backend stamp the Makefile's mode check left there ('metal', the only
# backend), empty when there is none.
gpu_backend_of() {
    if [ -f "$1/.gpu_mode_metal" ]; then echo metal; else echo ""; fi
}

# require_gpu_backend <object folder>: exits 0 with a SKIP line unless the folder exists without '.gpu_mode_off' and
# carries the Metal stamp.
require_gpu_backend() {
    if [ ! -d "$1" ] || [ -f "$1/.gpu_mode_off" ]; then echo "SKIP: $1 carries no GPU stamp (build with METAL=1)"; exit 0; fi
    if [ -z "$(gpu_backend_of "$1")" ]; then echo "SKIP: $1 is not a Metal build"; exit 0; fi
}

# A suite that cannot run (a binary or a feature missing) exits 0 with a SKIP line.
skip_or_fail() {
    if [ "${LAMINA_TEST_REQUIRED:-0}" = "1" ]; then echo "FAIL (required): $*" >&2; exit 1; fi
    echo "SKIP: $*"; exit 0
}

# die_on_failed_run <exit status> <log> [<program>]: for a run that exited non-zero, the program (default PS-DTFE),
# the status and the log's last 25 lines, then exit 1.
die_on_failed_run() {
    if [ "$1" -ne 0 ]; then
        echo "   ERROR: ${3:-PS-DTFE} exited with code $1 -- last 25 lines of $2:"
        tail -n 25 "$2" | sed 's/^/      | /'
        exit 1
    fi
}

# The PASS / OK / FAIL lines of the suites that count their checks:
#   check <label> <status>    '  PASS <label>' when the status is 0, else '  FAIL <label>'.
PASS=0; FAILS=0; FAIL=0
check() { if [ "$2" = 0 ]; then PASS=$((PASS+1)); echo "  PASS $1"; else FAILS=$((FAILS+1)); echo "  FAIL $1"; fi; }
check_result() { echo "RESULT: $PASS passed, $FAILS failed"; [ "$FAILS" = 0 ] || exit 1; exit 0; }
check_yes() { if [ "$1" = "1" ]; then echo "   PASS  $2"; else echo "   FAIL  $2"; fails=$((fails+1)); fi; }
check_rc() { if [ "$1" = "0" ]; then printf '   PASS  %s\n' "$2"; else printf '   FAIL  %s\n' "$2"; fails=$((fails+1)); fi; }
check_ok() { if [ "$2" -eq 1 ]; then echo "   OK   $1"; else echo "   FAIL $1"; FAILS=$((FAILS+1)); fi; }
pass() { echo "   PASS  $*"; }
fail() { echo "   FAIL  $*"; FAIL=1; }
# has <file> <text>: true when the file holds the literal text; has01 <file> <pattern>.
has() { grep -aqF -- "$2" "$1"; }
has01() { grep -aqE -e "$2" "$1" && echo 0 || echo 1; }
# agrep <label> <pattern> <file>: 'check_ok <label> 1' when the extended regex matches the file, else
# 'check_ok <label> 0' (a grep that finds nothing fails the check, not the suite under set -e)
agrep() { if grep -Eq -- "$2" "$3"; then check_ok "$1" 1; else check_ok "$1" 0; fi; }

# same <a> <b> [pattern]: every output of run a ('<a>.<pattern>', default every '<a>.*') has a byte-identical twin in
# run b, and there is at least one; the logs, the run logs and the staging files ('.part.<pid>') are not outputs.
same() {
    local n=0 f
    for f in "$1".${3:-*}; do
        case "$f" in *.log|*.runlog*|*.part.*) continue ;; esac
        cmp -s "$f" "$2${f#"$1"}" || { echo "    differs: ${f#"$1"}"; return 1; }
        n=$((n+1))
    done
    [ "$n" -gt 0 ]
}
# merged_count <checkpoint folder>: how many partitions its 'checkpoint' file says are merged; merged_bits.
merged_count() { grep -a -m1 '^merged_count' "$1/checkpoint" | awk '{print $2}'; }
merged_bits() { grep -a -m1 '^merged ' "$1/checkpoint" | awk '{print $2}'; }
merged_list() { merged_bits "$1" | fold -w1 | grep -n 1 | cut -d: -f1 | awk '{print $1-1}' | tr '\n' ' '; }
points_list() { ls "$1" 2>/dev/null | sed -n 's/^points\.\([0-9]*\)$/\1/p' | sort -n | tr '\n' ' '; }
# native_path <path>: the path as a native program prints it (Windows' MSYS2: 'D:/...' for '/tmp/...'; else as it is)
native_path() {
    if command -v cygpath > /dev/null 2>&1; then cygpath -m "$1"; else printf '%s\n' "$1"; fi
}
# on_windows: true under Windows' MSYS2 / Git bash (the programs are Windows programs there)
on_windows() { case "$(uname -s)" in MINGW* | MSYS* | UCRT* | CLANG*) return 0 ;; esac; return 1; }
# windows_skip <label> <why>: the SKIP line of a check that cannot hold on Windows (it builds a POSIX-only setting:
# symbolic links, signals to a process, file size limits, deleting an open file ...); never counted as passed
windows_skip() { echo "   SKIP  $1  (not on Windows: $2)"; }
# posix_check_rc <why not on Windows> <rc> <label>: check_rc elsewhere; on Windows the SKIP line with the reason
posix_check_rc() { local why="$1"; shift; if on_windows; then windows_skip "$2" "${why}"; else check_rc "$@"; fi; }
# ps_checkpoint_dir <output root> [<scratch dir>]: where a partitioned run keeps its checkpoint, for PS-DTFE and
# standard DTFE alike, worked out on its own so the checks test the binaries' and lamina run's place
# (src/partition_checkpoint.h directoryFor, tool_run.cc checkpoint_dir): '<output>.runlog.checkpoint'
# beside the outputs, or '<scratch>/<basename>.<FNV-1a 64 of the absolute output path, 16 hex>.runlog.checkpoint'.
# The absolute path is the one the binary sees (a relative output is taken from 'pwd -P').
ps_checkpoint_dir() {
    local out="$1" scratch="${2:-}"
    if [ -z "${scratch}" ]; then
        printf '%s.runlog.checkpoint\n' "${out}"
        return 0
    fi
    case "${out}" in /*) ;; *) out="$(pwd -P)/${out}" ;; esac
    # Windows (MSYS2's bash): the programs get the path as 'D:/...' and hash that
    case "$(uname -s)" in MINGW* | MSYS* | UCRT* | CLANG*) out="$(cygpath -m "${out}")" ;; esac
    local LC_ALL=C h=-3750763034362895579 i c   # the FNV-1a offset basis 14695981039346656037, as a signed 64-bit
    for (( i = 0; i < ${#out}; i++ )); do
        printf -v c '%d' "'${out:i:1}"
        h=$(( (h ^ (c & 255)) * 1099511628211 ))   # bash wraps at 64 bits, as the C++ uint64_t does
    done
    while [ "${scratch}" != "/" ] && [ "${scratch%/}" != "${scratch}" ]; do scratch="${scratch%/}"; done
    printf '%s/%s.%016x.runlog.checkpoint\n' "${scratch}" "${out##*/}" "${h}"
}
# key_of <output>: the settings key block of its checkpoint (the header is text; the grids follow it)
key_of() { LC_ALL=C sed -n '/^key-begin$/,/^key-end$/p;/^header-end$/q' "$1.runlog.checkpoint/checkpoint" 2>/dev/null; }
# mode_of <log>: the value of the 'run mode' line (the last one: a later line replaces the header's); share_of <log>: of
# the header's 'GPU share' line
mode_of()  { LC_ALL=C sed -n 's/^[[:space:]]*run mode *: //p' "$1" | tail -n 1; }
share_of() { LC_ALL=C sed -n 's/^[[:space:]]*GPU share *: //p' "$1" | head -n 1; }
# no_checkpoint_why <child log> [folder]: for a kill case that found no checkpoint, the binary's own reason (its
# 'could not be written' warning carries the room rule's 'only N GB free' text) and the volume's free space.
no_checkpoint_why() {
    local log="$1" dir="${2:-$(dirname "$1")}" w
    w="$(grep -a -m1 'partition checkpoint could not be written' "$log" 2>/dev/null | cut -c1-1000)"
    if [ -n "$w" ]; then echo "    NOTE  no checkpoint was left; the binary said: $w"
    else echo "    NOTE  no checkpoint was left and ${log##*/} has no 'could not be written' warning (killed before the first write?)"; fi
    echo "    NOTE  free space in $dir: $(df -k "$dir" 2>/dev/null | tail -1)"
    return 0
}
