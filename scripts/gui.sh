#!/usr/bin/env bash
# Lamina's desktop app (lamina-app, Qt 6): the job tabs, the run queue, Runs, the figures and Explore.
#
#   scripts/gui.sh            open the window
#   scripts/gui.sh --setup    open the first-run setup dialog again
#   scripts/gui.sh --help     this text (lamina-app --help: the app's own options)
#
# Builds ./lamina and ./lamina-app first when either is missing (make lamina lamina-app; Qt 6 from pkg-config:
# brew install qt / apt-get install qt6-base-dev), and ./PS-DTFE and ./DTFE when older than ./lamina. On macOS, when scripts/install_gui_app.sh has made the app, it runs
# inside that app's bundle (~/Library/Application Support/Lamina/Lamina.app) so the Dock and Cmd-Tab say "Lamina",
# copying a rebuilt ./lamina-app into the bundle first.

set -euo pipefail
case "${1:-}" in
    -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/legacy_env.sh"   # DTFE_* settings from before the rename
cd "${REPO_ROOT}"
export LAMINA_REPO="${REPO_ROOT}"

# opened from the Dock or Applications there is no terminal that shows a build: a window says why nothing opens yet (after 5 s: most are shorter)
NOTICE=""
no_terminal() { [ "$(uname -s)" = "Darwin" ] && [ ! -t 2 ]; }
say_wait() {
    if [ -n "${NOTICE}" ] || ! no_terminal; then return 0; fi
    { sleep 5; exec osascript -e 'display dialog "Lamina is being brought up to date. It opens by itself when that is done, in a few minutes." with title "Lamina" buttons {"OK"} default button 1 giving up after 3600'; } >/dev/null 2>&1 &
    NOTICE=$!
}
end_wait() {
    if [ -n "${NOTICE}" ]; then kill "${NOTICE}" 2>/dev/null || true; fi
    NOTICE=""
}
trap end_wait EXIT

if [ ! -x ./lamina-app ] || [ ! -x ./lamina ]; then
    say_wait
    echo "building lamina and lamina-app (first start) ..." >&2
    if ! make lamina lamina-app -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)" >&2; then
        end_wait
        echo "the build failed (see above). The app needs Qt 6: brew install qt / apt-get install qt6-base-dev" >&2
        if no_terminal; then osascript -e 'display alert "Lamina could not be built" message "The reason is in ~/Library/Logs/Lamina.log" as critical' >/dev/null 2>&1 || true; fi
        exit 1
    fi
fi

# the grid programs (Explore's zoom and Point values run PS-DTFE / DTFE as their server) rebuilt, in their own build
# mode (o_ps/.build_mode, o/.build_mode: TBB=1 ...), when older than ./lamina from the same checkout: a newer lamina
# passes them options an older build does not know (the Mac, 18 Dec: a 14 Dec PS-DTFE beside an 18 Dec lamina, whose
# Point values passed --flat-mesh, and whose exact zoom would rebuild tessellation caches of the old format). make only
# rebuilds what changed; LAMINA_NO_PROGRAM_BUILD=1 leaves them as they are
if [ -x ./lamina ] && [ -z "${LAMINA_NO_PROGRAM_BUILD:-}" ]; then
    for prog in PS-DTFE DTFE; do
        objdir=o; [ "${prog}" = PS-DTFE ] && objdir=o_ps
        if [ ! -x "./${prog}" ] || [ "./${prog}" -ot ./lamina ]; then
            say_wait
            echo "make ${prog} (older than ./lamina; only what changed is rebuilt) ..." >&2
            # shellcheck disable=SC2046  # (the build mode's words, e.g. 'DOUBLE=1 TBB=1', split on purpose)
            if make "${prog}" $(cat "${objdir}/.build_mode" 2>/dev/null || true) \
                -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)" >&2; then
                touch "./${prog}"     # (up to date with its sources: not looked at again until lamina is rebuilt)
            else
                echo "WARNING: ${prog} did not build (see above): Explore's zoom and Point values may fail" >&2
            fi
        fi
    done
fi

end_wait                                         # (exec runs no trap)

HOST_APP="${LAMINA_APP_BUNDLE:-${HOME}/Library/Application Support/Lamina/Lamina.app}"
HOST="${HOST_APP}/Contents/MacOS/lamina-app"
if [ "$(uname -s)" = "Darwin" ] && [ -x "${HOST}" ]; then
    # the bundle runs a copy (an executable outside its bundle would be named by its file, not the bundle):
    # refreshed whenever ./lamina-app was rebuilt, unless the bundle carries its own Qt (install_gui_app.sh
    # --standalone: its copy is linked against that Qt, and a fresh build would load a second one). The signing
    # changes the copy, so the build it came from is told by a stamp (size, time, inode of ./lamina-app), not by
    # comparing the files: a launch with nothing rebuilt copies and signs nothing (the stamp sits beside the bundle:
    # a file added inside it after the signing would break the signature's seal)
    STAMP="${HOST_APP%/}.from"
    FROM="$(stat -f '%z %m %i' ./lamina-app 2>/dev/null || true)"
    if [ ! -e "${HOST_APP}/Contents/Resources/standalone" ] && [ "$(cat "${STAMP}" 2>/dev/null || true)" != "${FROM}" ]; then
        cp ./lamina-app "${HOST}.new" && mv -f "${HOST}.new" "${HOST}"
        codesign --force --sign - "${HOST_APP}" >/dev/null 2>&1 || true
        printf '%s\n' "${FROM}" > "${STAMP}" 2>/dev/null || true
    fi
    exec "${HOST}" "$@"
fi
exec ./lamina-app "$@"
