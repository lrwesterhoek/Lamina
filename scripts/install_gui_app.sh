#!/usr/bin/env bash
# Make Lamina's app launchable like any other application.
#
#   scripts/install_gui_app.sh               macOS: "Lamina.app" in /Applications (or
#                                            ~/Applications when /Applications is not writable)
#                                            + a shortcut to it on the Desktop.
#                                            Linux: a .desktop entry in ~/.local/share/applications
#                                            + a copy on the Desktop.
#   scripts/install_gui_app.sh --apps-dir D  put the app in D instead
#   scripts/install_gui_app.sh --no-desktop  no Desktop shortcut
#   scripts/install_gui_app.sh --remove      take both away again (macOS: the app goes to the Trash)
#
#   scripts/install_gui_app.sh --no-register macOS: leave Launch Services alone (a test copy; LAMINA_APP_BUNDLE puts
#                                            the app's own bundle elsewhere, LAMINA_GUI_VENV the old host it removes)
#   scripts/install_gui_app.sh --standalone  macOS: also copy Qt into the app (macdeployqt), so it runs without
#                                            Homebrew's Qt; then a rebuilt lamina-app is not picked up until this
#                                            script runs again
#
# The app is the Qt app lamina-app of THIS repository (built here when missing: make lamina lamina-app, Qt 6) and must
# be re-made if the repository moves. The app reads PATH and the settings (DTFE_*, LAMINA_*, TNG_API_KEY, PYTHON)
# from the user's login shell, so the app runs the same python3, wget and data root as the terminal. Its output goes
# to ~/Library/Logs/Lamina.log. Re-running replaces the app it made before (and only that), and takes away an app it
# made under the name "DTFE Launcher" and the Python launcher's host bundle (~/.venvs/dtfe-gui/Lamina.app).
#
# macOS privacy protection: an app started from Finder may not read iCloud Drive or an external drive until it
# is given access, and macOS refuses without asking. Give it Full Disk Access once (System Settings > Privacy &
# Security > Full Disk Access > +); Lamina explains this and opens that pane when it is refused.
# macOS gives that access to the PROCESS that is the app, so the bundle's executable is a small compiled program
# that stays alive as the parent of everything the app starts (a shell script would be /bin/bash to macOS).
# The bundle is ad-hoc signed and rebuilt byte-identically (launcher.sh only hands over to scripts/gui.sh, so it does
# not change with the app), so the access survives re-running this script.
#
# The app itself runs in a second bundle, ~/Library/Application Support/Lamina/Lamina.app, holding a copy of
# lamina-app (scripts/gui.sh refreshes it after a rebuild), so the Dock and Cmd-Tab say "Lamina" with its icon. It
# lives outside the first bundle so the first one's signature, and with it the access, stays the same.

set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO/scripts/legacy_env.sh"   # DTFE_* settings from before the rename (DTFE_GUI_VENV ...)
NAME="Lamina"
OLD_NAME="DTFE Launcher"     # the apps this script made under that name are taken away (same identifiers)
BUNDLE_ID="local.dtfe.launcher"
APPS_DIR=""
DESKTOP=1
REMOVE=0
STANDALONE=0
REGISTER=1
while [ $# -gt 0 ]; do
    case "$1" in
        --apps-dir)   shift; APPS_DIR="${1:?--apps-dir needs a directory}" ;;
        --no-desktop) DESKTOP=0 ;;
        --standalone) STANDALONE=1 ;;
        --no-register) REGISTER=0 ;;
        --remove)     REMOVE=1 ;;
        -h|--help)    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option '$1' (see --help)" >&2; exit 1 ;;
    esac
    shift
done

OLD_VENV="${LAMINA_GUI_VENV:-$HOME/.venvs/dtfe-gui}"   # the Python launcher's environment (its host bundle goes)
need_app() {   # ./lamina-app (and ./lamina, which its jobs run), built when missing
    if [ ! -x "$REPO/lamina-app" ] || [ ! -x "$REPO/lamina" ]; then
        echo "building lamina and lamina-app ..."
        make -C "$REPO" lamina lamina-app -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)" \
            || { echo "could not build lamina-app (it needs Qt 6: brew install qt / apt-get install qt6-base-dev)" >&2; exit 1; }
    fi
}

# ================================================================== Linux: a .desktop entry
if [ "$(uname -s)" != "Darwin" ]; then
    APPS="${APPS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/applications}"
    DESKDIR="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
    ID=lamina
    [ -e "$APPS/dtfe-launcher.desktop" ] && ID=dtfe-launcher     # (an entry made under the older name is kept up)
    ENTRY="$APPS/$ID.desktop"
    DESK="$DESKDIR/$ID.desktop"
    if [ "$REMOVE" -eq 1 ]; then
        for id in lamina dtfe-launcher; do rm -f "$APPS/$id.desktop" "$DESKDIR/$id.desktop" "$APPS/$id.png"; done
        echo "removed the $NAME entries"; exit 0
    fi
    need_app
    mkdir -p "$APPS"
    QT_QPA_PLATFORM=offscreen "$REPO/lamina-app" --make-icon "$APPS/$ID.png"
    cat > "$ENTRY" <<EOF
[Desktop Entry]
Type=Application
Name=$NAME
Comment=Run DTFE / PS-DTFE, the pipeline and the figures
Exec="$REPO/scripts/gui.sh"
Path=$REPO
Icon=$APPS/$ID.png
Terminal=false
Categories=Science;Education;
EOF
    chmod +x "$ENTRY"
    if [ "$DESKTOP" -eq 1 ] && [ -d "$(dirname "$DESK")" ]; then
        cp "$ENTRY" "$DESK" && chmod +x "$DESK"
        # GNOME only launches Desktop entries it was told to trust
        command -v gio >/dev/null 2>&1 && gio set "$DESK" metadata::trusted true 2>/dev/null || true
    fi
    echo "installed: $ENTRY"
    exit 0
fi

# ================================================================== macOS: an app bundle
if [ -z "$APPS_DIR" ]; then
    if [ -w /Applications ]; then APPS_DIR=/Applications; else APPS_DIR="$HOME/Applications"; fi
fi
APP="$APPS_DIR/$NAME.app"
LINK="$HOME/Desktop/$NAME.app"
LSREGISTER=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister

HOST_ID="local.dtfe.launcher.gui"
HOST_APP="${LAMINA_APP_BUNDLE:-$HOME/Library/Application Support/Lamina/$NAME.app}"
OLD_HOST_APP="$OLD_VENV/$NAME.app"          # the Python launcher's host (an embedded Python; same identifier)
ours() {   # an app bundle this script made (never touch someone else's app of the same name)
    [ -f "$1/Contents/Info.plist" ] \
        && [ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$1/Contents/Info.plist" 2>/dev/null)" = "${2:-$BUNDLE_ID}" ]
}
to_trash() {
    local dest="$HOME/.Trash/$(basename "$1")"
    [ -e "$dest" ] && dest="$HOME/.Trash/$(basename "$1" .app) $(date +%H.%M.%S).app"
    mv "$1" "$dest"
}
remove_old_name() {   # the app, shortcut and GUI host this script made under OLD_NAME
    [ "$DESKTOP" -eq 1 ] && [ -L "$HOME/Desktop/$OLD_NAME.app" ] && rm "$HOME/Desktop/$OLD_NAME.app" && echo "removed the Desktop shortcut to $OLD_NAME"
    if ours "$APPS_DIR/$OLD_NAME.app"; then
        "$LSREGISTER" -u "$APPS_DIR/$OLD_NAME.app" >/dev/null 2>&1 || true
        to_trash "$APPS_DIR/$OLD_NAME.app" && echo "moved $APPS_DIR/$OLD_NAME.app to the Trash"
    fi
    if ours "$OLD_VENV/$OLD_NAME.app" "$HOST_ID"; then rm -rf "$OLD_VENV/$OLD_NAME.app" && echo "removed the GUI host $OLD_VENV/$OLD_NAME.app"; fi
    if ours "$OLD_HOST_APP" "$HOST_ID"; then rm -rf "$OLD_HOST_APP" && echo "removed the Python launcher's host $OLD_HOST_APP"; fi
}

if [ "$REMOVE" -eq 1 ]; then
    [ -L "$LINK" ] && rm "$LINK" && echo "removed the Desktop shortcut"
    if ours "$APP"; then
        "$LSREGISTER" -u "$APP" >/dev/null 2>&1 || true
        to_trash "$APP" && echo "moved $APP to the Trash"
    else
        echo "no $NAME.app of ours in $APPS_DIR"
    fi
    if ours "$HOST_APP" "$HOST_ID"; then
        "$LSREGISTER" -u "$HOST_APP" >/dev/null 2>&1 || true
        rm -rf "$HOST_APP" && echo "removed the app's bundle $HOST_APP"
    fi
    remove_old_name
    exit 0
fi

need_app
remove_old_name
if [ -e "$APP" ] && ! ours "$APP"; then
    echo "$APP exists and was not made by this script; not replacing it" >&2
    exit 1
fi
mkdir -p "$APPS_DIR"
BUILD="$(mktemp -d -t dtfe-launcher)"
trap 'rm -rf "$BUILD"' EXIT
B="$BUILD/$NAME.app/Contents"
mkdir -p "$B/MacOS" "$B/Resources"

QT_QPA_PLATFORM=offscreen "$REPO/lamina-app" --make-icon "$B/Resources/AppIcon.png" --iconset "$BUILD/AppIcon.iconset"
iconutil -c icns "$BUILD/AppIcon.iconset" -o "$B/Resources/AppIcon.icns"

cat > "$B/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>                 <string>$NAME</string>
    <key>CFBundleDisplayName</key>          <string>$NAME</string>
    <key>CFBundleIdentifier</key>           <string>$BUNDLE_ID</string>
    <key>CFBundleExecutable</key>           <string>$NAME</string>
    <key>CFBundleIconFile</key>             <string>AppIcon</string>
    <key>CFBundlePackageType</key>          <string>APPL</string>
    <key>CFBundleShortVersionString</key>   <string>2.0.0</string>
    <key>CFBundleVersion</key>              <string>1</string>
    <key>LSApplicationCategoryType</key>    <string>public.app-category.education</string>
    <key>NSHighResolutionCapable</key>      <true/>
    <key>LSUIElement</key>                  <true/>
</dict>
</plist>
EOF
plutil -lint "$B/Info.plist" >/dev/null

# the launch script (Resources/launcher.sh): $REPO is baked in (quoted: the path may hold spaces)
{
    echo '#!/bin/bash'
    echo "# $NAME -- made by scripts/install_gui_app.sh; re-run it if the repository moves."
    echo "# Run by the app's executable, which stays its parent (see install_gui_app.sh)."
    printf 'REPO=%q\n' "$REPO"
    cat <<'EOF'
LOG="$HOME/Library/Logs/Lamina.log"
mkdir -p "$(dirname "$LOG")"
echo "=== $(date '+%Y-%m-%d %H:%M:%S') launch ===" >> "$LOG"
alert() {
    echo "launcher: $1" >> "$LOG"
    /usr/bin/osascript -e 'on run argv' -e 'display alert "Lamina" message (item 1 of argv) as critical' \
        -e 'end run' "$1" >/dev/null 2>&1
}
settings_alert() {   # the macOS privacy refusal: say why, offer the pane where access is given
    local a
    echo "launcher: no access to the repository (Full Disk Access?)" >> "$LOG"
    a="$(/usr/bin/osascript -e 'on run argv' \
        -e 'display alert "Lamina needs access to your files" message (item 1 of argv) buttons {"Cancel", "Open Settings"} default button 2' \
        -e 'end run' "$1" 2>/dev/null)"
    case "$a" in *"Open Settings"*) /usr/bin/open "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles" ;; esac
}
if [ ! -x "$REPO/scripts/gui.sh" ]; then
    alert "The repository is not where Lamina expects it: $REPO -- run scripts/install_gui_app.sh from its new location."
    exit 1
fi
if ! head -c 1 "$REPO/scripts/gui.sh" >/dev/null 2>&1; then
    settings_alert "macOS has not given Lamina access to the repository ($REPO) -- iCloud Drive and external drives are protected. In System Settings > Privacy & Security > Full Disk Access, add Lamina (the + button, then Applications) and switch it on, then open Lamina again."
    exit 1
fi
# Finder starts apps with a bare PATH: take PATH and the settings from the login shell (capped at 15 s so a
# profile that waits for input cannot hang it).
SH="${SHELL:-/bin/zsh}"
ENVFILE="$(mktemp -t dtfe-launcher-env)"
"$SH" -ilc 'command env' </dev/null >"$ENVFILE" 2>/dev/null &
pid=$!
for _ in $(seq 150); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
kill "$pid" 2>/dev/null
while IFS= read -r line; do
    case "$line" in
        PATH=*|DTFE_*=*|LAMINA_*=*|TNG_API_KEY=*|PYTHON=*) export "$line" ;;
    esac
done < "$ENVFILE"
rm -f "$ENVFILE"
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"      # in case the profile sets neither
cd "$REPO"
# everything about the app itself is in scripts/gui.sh (this file stays the same, and so does the app's signature)
exec "$REPO/scripts/gui.sh" "$@" >> "$LOG" 2>&1
EOF
} > "$B/Resources/launcher.sh"

# the executable: runs launcher.sh as its CHILD and waits, so it stays the process macOS asks about file access.
# It also runs an invisible AppKit event loop: a second double-click makes macOS "reopen" THIS app, which then
# brings the GUI forward.
command -v cc >/dev/null 2>&1 || { echo "no C compiler (xcode-select --install)" >&2; exit 1; }
cat > "$BUILD/launcher.m" <<'EOF'
#import <AppKit/AppKit.h>
#include <errno.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>

extern char **environ;
static pid_t child = 0;

static int exitCode(int status) { return WIFEXITED(status) ? WEXITSTATUS(status) : 1; }

@interface LauncherDelegate : NSObject <NSApplicationDelegate>
@end

@implementation LauncherDelegate
- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender hasVisibleWindows:(BOOL)flag {
    (void)flag;
    /* the GUI is the child itself (launcher.sh and gui.sh exec into it); without that, the GUI
       host's bundle */
    NSRunningApplication *gui = [NSRunningApplication runningApplicationWithProcessIdentifier:child];
    if (gui == nil)
        gui = [[NSRunningApplication runningApplicationsWithBundleIdentifier:
                   [NSString stringWithUTF8String:HOST_ID]] firstObject];
    if (gui != nil) {
        if ([sender respondsToSelector:@selector(yieldActivationToApplication:)])
            [sender yieldActivationToApplication:gui];          /* macOS 14+: cooperative activation */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [gui activateWithOptions:NSApplicationActivateAllWindows];
#pragma clang diagnostic pop
    }
    return NO;
}
@end

int main(int argc, char **argv) {
    char exe[PATH_MAX], real[PATH_MAX], script[PATH_MAX + 32];
    uint32_t size = sizeof exe;
    if (_NSGetExecutablePath(exe, &size) != 0 || realpath(exe, real) == NULL) return 1;
    snprintf(script, sizeof script, "%s/../Resources/launcher.sh", dirname(real));
    char **args = calloc((size_t)argc + 2, sizeof *args);
    if (args == NULL) return 1;
    args[0] = "/bin/bash";
    args[1] = script;
    for (int i = 1; i < argc; i++) args[i + 1] = argv[i];
    if (posix_spawn(&child, "/bin/bash", NULL, NULL, args, environ) != 0) return 1;

    /* leave with the child's status as soon as it ends: a watch on its exit, armed before the
       check below, so an end in between is caught by one or the other */
    dispatch_source_t ended = dispatch_source_create(DISPATCH_SOURCE_TYPE_PROC, (uintptr_t)child,
                                                     DISPATCH_PROC_EXIT, dispatch_get_main_queue());
    dispatch_source_set_event_handler(ended, ^{
        int status = 0;
        while (waitpid(child, &status, 0) < 0)
            if (errno != EINTR) exit(1);
        exit(exitCode(status));
    });
    dispatch_resume(ended);
    int status = 0;
    if (waitpid(child, &status, WNOHANG) == child) return exitCode(status);

    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        LauncherDelegate *delegate = [LauncherDelegate new];
        app.delegate = delegate;
        [app run];
    }
    return 0;
}
EOF
cc -O2 -Wall -Wextra -fobjc-arc -DHOST_ID="\"$HOST_ID\"" -framework AppKit \
    -o "$B/MacOS/$NAME" "$BUILD/launcher.m"

# ad-hoc signature: a stable identity for macOS's privacy settings (the same bytes give the same signature)
codesign --force --sign - "$BUILD/$NAME.app" >/dev/null 2>&1 || echo "note: could not sign the app (codesign)" >&2

# replace the previous version (ours, checked above: a bundle this script regenerates in full),
# register it for Spotlight / Launchpad
if [ -e "$APP" ]; then rm -rf "$APP"; fi
mv "$BUILD/$NAME.app" "$APP"
[ "$REGISTER" -eq 0 ] || "$LSREGISTER" -f "$APP" >/dev/null 2>&1 || true
echo "installed: $APP"
echo "first launch: give it Full Disk Access (System Settings > Privacy & Security) -- macOS"
echo "protects iCloud Drive and external drives, and refuses instead of asking for this app"

# ---- the app's own bundle (see the header): the process the app runs in, named and drawn by this bundle
if [ -e "$HOST_APP" ] && ! ours "$HOST_APP" "$HOST_ID"; then
    echo "note: $HOST_APP exists and was not made by this script; left as it is (the Dock will say lamina-app)" >&2
else
    HB="$BUILD/host/$NAME.app"
    mkdir -p "$HB/Contents/MacOS" "$HB/Contents/Resources"
    cp "$APP/Contents/Resources/AppIcon.icns" "$HB/Contents/Resources/"
    cp "$REPO/lamina-app" "$HB/Contents/MacOS/lamina-app"
    printf '%s\n' "$REPO" > "$HB/Contents/Resources/repo-path"      # lamina-app's checkout without LAMINA_REPO
    sed -e "s|<string>$BUNDLE_ID</string>|<string>$HOST_ID</string>|" \
        -e '/<key>CFBundleExecutable<\/key>/s|<string>[^<]*</string>|<string>lamina-app</string>|' \
        -e '/<key>LSUIElement<\/key>/d' "$APP/Contents/Info.plist" > "$HB/Contents/Info.plist"
    plutil -lint "$HB/Contents/Info.plist" >/dev/null
    if [ "$STANDALONE" -eq 1 ]; then
        # Qt's frameworks and plugins into the bundle, then what macdeployqt misses (libraries loaded through
        # @rpath, e.g. boost's libboost_container) and without the plugins the app never uses (bundle_fixup.py);
        # gui.sh then leaves its copy of lamina-app alone
        DEPLOY="$(command -v macdeployqt || true)"
        [ -n "$DEPLOY" ] || DEPLOY="$(brew --prefix qt 2>/dev/null)/bin/macdeployqt"
        if [ ! -x "$DEPLOY" ]; then
            echo "error: --standalone needs macdeployqt (brew install qt)" >&2
            exit 1
        fi
        BREW_LIB="$(brew --prefix 2>/dev/null)/lib"
        DEPLOY_LOG="$BUILD/macdeployqt.log"
        "$DEPLOY" "$HB" -libpath="$BREW_LIB" >"$DEPLOY_LOG" 2>&1 || true   # (it exits 0 on its own errors)
        if ! python3 "$REPO/scripts/bundle_fixup.py" "$HB" "$BREW_LIB"; then
            echo "error: the standalone bundle is not complete; macdeployqt said:" >&2
            grep -i "error" "$DEPLOY_LOG" | head -20 >&2
            exit 1
        fi
        : > "$HB/Contents/Resources/standalone"
    fi
    codesign --force --deep --sign - "$HB" >/dev/null 2>&1 || true
    if [ "$STANDALONE" -eq 1 ]; then
        if ! out="$(QT_QPA_PLATFORM=offscreen "$HB/Contents/MacOS/lamina-app" --help 2>&1)"; then
            echo "error: the standalone bundle's lamina-app does not start:" >&2
            printf '%s\n' "$out" | tail -8 >&2
            exit 1
        fi
        echo "standalone: Qt and the libraries it needs copied into the app ($(du -sh "$HB" | cut -f1))"
    fi
    if "$HB/Contents/MacOS/lamina-app" --help >/dev/null 2>&1; then
        mkdir -p "$(dirname "$HOST_APP")"
        rm -rf "$HOST_APP"
        mv "$HB" "$HOST_APP"
        # the build its copy came from (gui.sh copies and signs again only after a rebuild)
        stat -f '%z %m %i' "$REPO/lamina-app" > "${HOST_APP%/}.from" 2>/dev/null || rm -f "${HOST_APP%/}.from"
        [ "$REGISTER" -eq 0 ] || "$LSREGISTER" -f "$HOST_APP" >/dev/null 2>&1 || true
        echo "app bundle: $HOST_APP (the Dock and Cmd-Tab say $NAME)"
    else
        echo "note: the bundle's lamina-app does not start; left out (scripts/gui.sh runs ./lamina-app)" >&2
    fi
fi

if [ "$DESKTOP" -eq 1 ]; then
    if [ -L "$LINK" ] || [ ! -e "$LINK" ]; then
        ln -sfn "$APP" "$LINK"
        echo "Desktop shortcut: $LINK"
    else
        echo "not making the Desktop shortcut: $LINK exists and is not a shortcut" >&2
    fi
fi
