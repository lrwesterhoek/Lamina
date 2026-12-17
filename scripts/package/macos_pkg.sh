#!/usr/bin/env bash
# Build Lamina-<version>-macOS-<arch>.pkg: an installer that puts a self-contained Lamina.app in /Applications (Qt,
# the libraries from Homebrew, lamina, DTFE / PS-DTFE and their double and 2D pairs, the scripts, the figure scripts,
# wget for the downloads and, with --python, a Python for the figures). Nothing else needs installing.
#
#   scripts/package/macos_pkg.sh [--version V] [--python DIR] [--out DIR] [--no-build]
#
#   --version V   the version in the app and the file name (default: git describe, else 'dev')
#   --python DIR  carry this relocatable Python (scripts/package/bundle_python.sh) for the figures
#   --out DIR     where the .pkg goes (default dist/)
#   --no-build    use the programs already built in the repository
#
# Needs Homebrew with the build dependencies (scripts/install_dependencies.sh; also wget). The app and the installer
# are ad-hoc signed, not notarized (that needs a paid Apple Developer account): the first time, macOS refuses to open
# the .pkg and System Settings > Privacy & Security offers "Open Anyway". The app it installs then opens normally
# (an installer's files carry no quarantine). Runs on the macOS version it was built on and newer (Homebrew's
# libraries are built for it). On Apple Silicon the 3D programs are built with the Metal GPU code (METAL=1).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION=""; PYRT=""; OUT="$REPO/dist"; BUILD=1
while [ $# -gt 0 ]; do
    case "$1" in
        --version) shift; VERSION="${1:?}" ;;
        --python) shift; PYRT="$(cd "${1:?}" && pwd)" ;;
        --out) shift; OUT="${1:?}" ;;
        --no-build) BUILD=0 ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option '$1' (see --help)" >&2; exit 1 ;;
    esac
    shift
done
[ "$(uname -s)" = Darwin ] || { echo "error: this builds the macOS installer (Linux: linux_appimage.sh)" >&2; exit 1; }
[ -n "$VERSION" ] || VERSION="$(git -C "$REPO" describe --tags --always 2>/dev/null || echo dev)"
VERSION="${VERSION#v}"
NUMERIC="$(printf '%s' "$VERSION" | sed -E 's/^([0-9]+(\.[0-9]+){0,2}).*/\1/')"   # CFBundleShortVersionString
case "$NUMERIC" in [0-9]*) ;; *) NUMERIC=0.0.0 ;; esac
ARCH="$(uname -m)"
BUNDLE_ID="io.github.lrwesterhoek.lamina"
BREW="$(brew --prefix)"
if [ "$ARCH" = arm64 ]; then
    ARCH_FLAGS="${ARCH_FLAGS:--mcpu=apple-m1}"; GPU=(METAL=1)
else
    ARCH_FLAGS="${ARCH_FLAGS:--march=x86-64-v3 -mtune=generic}"; GPU=()
fi
JOBS="$(sysctl -n hw.ncpu)"
# our programs for this macOS version on (Homebrew's libraries are built for it too); the installer's minimum is
# the highest of the bundle's binaries (below)
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-$(sw_vers -productVersion | cut -d. -f1).0}"

cd "$REPO"
if [ "$BUILD" -eq 1 ]; then
    make DTFE PS-DTFE lamina lamina-app ${GPU[@]+"${GPU[@]}"} ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
    make DTFE PS-DTFE DOUBLE=1 ${GPU[@]+"${GPU[@]}"} ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
    make DTFE PS-DTFE DIM=2 ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
fi
[ -x ./lamina-app ] || { echo "error: ./lamina-app is not built" >&2; exit 1; }
DEPLOY="$(command -v macdeployqt || echo "$(brew --prefix qt)/bin/macdeployqt")"
[ -x "$DEPLOY" ] || { echo "error: macdeployqt not found (brew install qt)" >&2; exit 1; }

WORK="$(mktemp -d -t lamina-pkg)"
trap 'rm -rf "$WORK"' EXIT
APP="$WORK/root/Lamina.app"
C="$APP/Contents"
TREE="$C/Resources/lamina"
mkdir -p "$C/MacOS" "$C/Resources"

# ---- the bundle: lamina-app is the app's executable; the repository-shaped tree it works in is in Resources
"$REPO/scripts/package/stage_tree.sh" "$TREE"
cp ./lamina-app "$C/MacOS/lamina-app"
printf 'lamina\n' > "$C/Resources/repo-path"          # relative to Resources (lamina-app: repo_of_exe)
mkdir -p "$TREE/bin"                                 # the downloads' wget (macOS has none)
WGET="$(command -v wget || true)"
if [ -n "$WGET" ]; then cp "$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$WGET")" "$TREE/bin/wget"
else echo "note: no wget (brew install wget): the Data tab's downloads will need one on the PATH" >&2; fi
# Homebrew's wget looks for certificates under Homebrew; the system's bundle serves it (and the Python) instead
printf '%s\n' "PATH+=@REPO@/bin" "SSL_CERT_FILE=/etc/ssl/cert.pem" >> "$TREE/package.env"

QT_QPA_PLATFORM=offscreen ./lamina-app --make-icon "$C/Resources/AppIcon.png" --iconset "$WORK/AppIcon.iconset"
iconutil -c icns "$WORK/AppIcon.iconset" -o "$C/Resources/AppIcon.icns"
rm -f "$C/Resources/AppIcon.png"
MINOS="$MACOSX_DEPLOYMENT_TARGET"                  # (raised below to what the bundle's binaries need)
WHY="Lamina reads simulation snapshots and writes the fields, catalogues and figures where you choose."
cat > "$C/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>                   <string>Lamina</string>
    <key>CFBundleDisplayName</key>            <string>Lamina</string>
    <key>CFBundleIdentifier</key>             <string>$BUNDLE_ID</string>
    <key>CFBundleExecutable</key>             <string>lamina-app</string>
    <key>CFBundleIconFile</key>               <string>AppIcon</string>
    <key>CFBundlePackageType</key>            <string>APPL</string>
    <key>CFBundleShortVersionString</key>     <string>$NUMERIC</string>
    <key>CFBundleVersion</key>                <string>$VERSION</string>
    <key>LSMinimumSystemVersion</key>         <string>$MINOS</string>
    <key>LSApplicationCategoryType</key>      <string>public.app-category.education</string>
    <key>NSHighResolutionCapable</key>        <true/>
    <key>NSDocumentsFolderUsageDescription</key>   <string>$WHY</string>
    <key>NSDesktopFolderUsageDescription</key>     <string>$WHY</string>
    <key>NSDownloadsFolderUsageDescription</key>   <string>$WHY</string>
    <key>NSRemovableVolumesUsageDescription</key>  <string>$WHY</string>
    <key>NSNetworkVolumesUsageDescription</key>    <string>$WHY</string>
</dict>
</plist>
PLIST
plutil -lint "$C/Info.plist" >/dev/null

# ---- Qt into the bundle, then every other library the programs load (Homebrew's), referenced through @rpath so the
# programs in Resources/lamina find them too (bundle_fixup.py --rpath)
"$DEPLOY" "$APP" -libpath="$BREW/lib" > "$WORK/macdeployqt.log" 2>&1 || true
# the offscreen platform too (macdeployqt leaves it out): the window drawn without a screen, for the checks below
OFF="$(brew --prefix qt)/share/qt/plugins/platforms/libqoffscreen.dylib"
if [ -f "$OFF" ]; then mkdir -p "$C/PlugIns/platforms" && cp "$OFF" "$C/PlugIns/platforms/" && chmod 755 "$C/PlugIns/platforms/libqoffscreen.dylib"; fi
if ! python3 "$REPO/scripts/bundle_fixup.py" --rpath "$APP" "$BREW/lib"; then
    echo "error: the bundle still loads libraries from outside itself; macdeployqt said:" >&2
    grep -i error "$WORK/macdeployqt.log" | head -20 >&2
    exit 1
fi
# the Python goes in after the fix-up: it is relocatable as it is, and its own libraries stay where its wheels put them
if [ -n "$PYRT" ]; then
    cp -R "$PYRT" "$TREE/python-runtime"
    "$TREE/python-runtime/bin/python3" -m compileall -q -j 0 "$TREE/python" "$TREE/tests" >/dev/null
    printf '%s\n' "PYTHON=@REPO@/python-runtime/bin/python3" "PYTHONNOUSERSITE=1" >> "$TREE/package.env"
fi
# the oldest macOS the app runs on: the highest minimum of any binary in it (LC_BUILD_VERSION minos)
MINOS="$(find "$C" -type f \( -perm -u+x -o -name '*.dylib' -o -name '*.so' \) -print0 | xargs -0 otool -l 2>/dev/null \
    | awk '/cmd LC_BUILD_VERSION/{b=1} b && $1=="minos"{print $2; b=0} /cmd LC_VERSION_MIN_MACOSX/{v=1} v && $1=="version"{print $2; v=0}' \
    | sort -t. -k1,1n -k2,2n -k3,3n | tail -1)"
[ -n "$MINOS" ] || MINOS="$(sw_vers -productVersion | cut -d. -f1).0"
plutil -replace LSMinimumSystemVersion -string "$MINOS" "$C/Info.plist"
echo "the app needs macOS $MINOS or later"

# ---- ad-hoc signatures, inside out (install_name_tool broke the copies' own; Apple Silicon runs no unsigned code)
is_macho() { file -b "$1" 2>/dev/null | grep -q "Mach-O"; }
find "$C/Frameworks" -maxdepth 1 -name '*.framework' -print0 | while IFS= read -r -d '' f; do
    codesign --force --sign - "$f" >/dev/null
done
find "$C" -type f ! -path '*.framework/*' ! -path "$C/MacOS/lamina-app" -print0 | while IFS= read -r -d '' f; do
    if is_macho "$f"; then codesign --force --sign - "$f" >/dev/null; fi
done
codesign --force --sign - --identifier "$BUNDLE_ID" "$APP"
codesign --verify --strict "$APP" || { echo "error: the app's signature does not verify" >&2; exit 1; }

# ---- does it start, with nothing from Homebrew? (a renamed prefix would be surer; otool says what it loads)
if otool -L "$C/MacOS/lamina-app" "$TREE"/lamina "$TREE"/DTFE* "$TREE"/PS-DTFE* | grep -E "^\s+$BREW/" ; then
    echo "error: a program still loads from $BREW (above)" >&2; exit 1
fi
for b in "$C/MacOS/lamina-app" "$TREE/lamina" "$TREE/DTFE" "$TREE/PS-DTFE"; do
    QT_QPA_PLATFORM=offscreen "$b" --help >/dev/null 2>&1 || { echo "error: $b does not start" >&2; "$b" --help 2>&1 | tail -5 >&2; exit 1; }
done
# a real run, not only --help: the demo's snapshot by the bundled Python, PS-DTFE on it (on the CPU: a build machine
# may have no GPU), lamina voids on the grids (a library copied twice, two HDF5s in one process, shows only here)
if [ -n "$PYRT" ]; then
    R="$WORK/smoke"; mkdir -p "$R"
    env -i HOME="$R" PATH=/usr/bin:/bin PYTHONNOUSERSITE=1 "$TREE/python-runtime/bin/python3" -c "import numpy, scipy, h5py, matplotlib.pyplot" \
        && env -i HOME="$R" PATH=/usr/bin:/bin PYTHONNOUSERSITE=1 "$TREE/python-runtime/bin/python3" "$TREE/tests/generate_ps_test_data.py" \
            --out "$R/cw16.hdf5" --n 16 --box 100 --amplitude-factor 1.5 --crossed-waves >/dev/null \
        && env -i HOME="$R" PATH=/usr/bin:/bin LAMINA_GPU=0 "$TREE/PS-DTFE" "$R/cw16.hdf5" "$R/demo" --grid 16 --input-format 105 --mpc-unit 1 \
            --periodic --field density_a velocity_a --exact > "$R/ps.log" 2>&1 \
        && env -i HOME="$R" PATH=/usr/bin:/bin "$TREE/lamina" voids "$R/demo" --box-mpc 100 --cache-dir "$R/voids" > "$R/voids.log" 2>&1 \
        || { echo "error: the demo run from the app failed:" >&2; tail -20 "$R"/*.log >&2 2>/dev/null; exit 1; }
    echo "demo run from the app: snapshot, PS-DTFE, lamina voids OK"
fi

# ---- the installer: Lamina.app into /Applications (never moved to wherever an older copy happens to be)
pkgbuild --analyze --root "$WORK/root" "$WORK/component.plist" >/dev/null
plutil -replace 0.BundleIsRelocatable -bool NO "$WORK/component.plist"
pkgbuild --root "$WORK/root" --component-plist "$WORK/component.plist" --install-location /Applications \
    --identifier "$BUNDLE_ID.pkg" --version "$NUMERIC" "$WORK/Lamina-component.pkg"
mkdir -p "$WORK/resources"
cat > "$WORK/resources/welcome.html" <<HTML
<html><body style="font-family: -apple-system, Helvetica; font-size: 13px">
<p>This installs <b>Lamina $VERSION</b> in your Applications folder: the app, the DTFE and PS-DTFE programs and
everything they need. Nothing else has to be installed.</p>
<p>When Lamina first reads a folder in Documents, on iCloud Drive or on an external drive, macOS asks whether it
may; say <b>Allow</b>.</p>
<p>To remove Lamina later, drag it from Applications to the Bin.</p>
</body></html>
HTML
cat > "$WORK/distribution.xml" <<XML
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>Lamina $VERSION</title>
    <welcome file="welcome.html" mime-type="text/html"/>
    <options customize="never" require-scripts="false" hostArchitectures="$ARCH"/>
    <volume-check><allowed-os-versions><os-version min="$MINOS"/></allowed-os-versions></volume-check>
    <domains enable_localSystem="true"/>
    <choices-outline><line choice="default"><line choice="$BUNDLE_ID"/></line></choices-outline>
    <choice id="default"/>
    <choice id="$BUNDLE_ID" visible="false"><pkg-ref id="$BUNDLE_ID.pkg"/></choice>
    <pkg-ref id="$BUNDLE_ID.pkg" version="$NUMERIC" onConclusion="none">Lamina-component.pkg</pkg-ref>
</installer-gui-script>
XML
mkdir -p "$OUT"
FILE="$OUT/Lamina-$VERSION-macOS-$ARCH.pkg"
productbuild --distribution "$WORK/distribution.xml" --resources "$WORK/resources" --package-path "$WORK" "$FILE"
echo "built $FILE ($(du -h "$FILE" | cut -f1)); the app inside: $(du -sh "$APP" | cut -f1)"
if [ -n "${LAMINA_PACKAGE_KEEP_APP:-}" ]; then
    rm -rf "$LAMINA_PACKAGE_KEEP_APP/Lamina.app"; mkdir -p "$LAMINA_PACKAGE_KEEP_APP"
    cp -R "$APP" "$LAMINA_PACKAGE_KEEP_APP/" && echo "kept a copy of the app in $LAMINA_PACKAGE_KEEP_APP"
fi
