#!/usr/bin/env bash
# Build Lamina-<version>-x86_64.AppImage: one file that runs the app (lamina-app, with lamina, DTFE / PS-DTFE and
# their double and 2D pairs, the scripts, the figure scripts and, with --python, a Python for them) on a Linux
# desktop without installing anything. The release workflow (.github/workflows/release.yml) runs it on Ubuntu 24.04,
# so it runs on distributions with glibc 2.39 or newer (Ubuntu 24.04, Debian 13, Fedora 40 and later).
#
#   scripts/package/linux_appimage.sh [--version V] [--python DIR] [--out DIR] [--no-build]
#
#   --version V   the version in the file name (default: git describe, else 'dev')
#   --python DIR  carry this relocatable Python (scripts/package/bundle_python.sh) for the figures
#   --out DIR     where the AppImage goes (default dist/)
#   --no-build    use the programs already built in the repository
#
# The programs are built for x86-64-v3 (AVX2, every x86 PC since about 2015; ARCH_FLAGS overrides it); the AppImage
# says so and stops on an older processor. Tools: linuxdeploy, its Qt plugin and appimagetool, downloaded into
# ~/.cache/lamina-package the first time (or LAMINA_PACKAGE_TOOLS). Needs patchelf and a Qt 6: LAMINA_QT_PREFIX
# names one (the release uses conda-forge's Qt 6.10: Qt's RHI and Shader Tools, so the AppImage's 3D view runs on the
# GPU through Vulkan); else the system's (qt6-base-dev, qmake6; Ubuntu 24.04's Qt 6.4 has no RHI: the CPU does that
# work).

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
[ "$(uname -s)" = Linux ] || { echo "error: this builds the Linux AppImage (macOS: macos_pkg.sh)" >&2; exit 1; }
[ "$(uname -m)" = x86_64 ] || { echo "error: x86_64 only for now" >&2; exit 1; }
[ -n "$VERSION" ] || VERSION="$(git -C "$REPO" describe --tags --always 2>/dev/null || echo dev)"
VERSION="${VERSION#v}"
ARCH_FLAGS="${ARCH_FLAGS:--march=x86-64-v3 -mtune=generic}"
JOBS="$(nproc)"

cd "$REPO"
QT_MAKE=()
if [ -n "${LAMINA_QT_PREFIX:-}" ]; then
    [ -x "$LAMINA_QT_PREFIX/bin/qmake6" ] || { echo "error: no $LAMINA_QT_PREFIX/bin/qmake6 (LAMINA_QT_PREFIX)" >&2; exit 1; }
    QT_MAKE=(QT_PKG_CONFIG="PKG_CONFIG_PATH=$LAMINA_QT_PREFIX/lib/pkgconfig pkg-config")
    export QMAKE="${QMAKE:-$LAMINA_QT_PREFIX/bin/qmake6}"
fi
if [ "$BUILD" -eq 1 ]; then
    make DTFE PS-DTFE lamina ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
    make lamina-app "${QT_MAKE[@]}" ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
    make DTFE PS-DTFE DOUBLE=1 ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
    make DTFE PS-DTFE DIM=2 ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
fi
[ -x ./lamina-app ] || { echo "error: ./lamina-app is not built" >&2; exit 1; }

# ---- the tools
TOOLS="${LAMINA_PACKAGE_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/lamina-package}"
mkdir -p "$TOOLS"
fetch() {   # name url
    if [ ! -s "$TOOLS/$1" ]; then
        echo "downloading $1"
        curl -fsSL --retry 3 -o "$TOOLS/$1.part" "$2" && mv "$TOOLS/$1.part" "$TOOLS/$1"
    fi
    chmod +x "$TOOLS/$1"
}
GH=https://github.com
fetch linuxdeploy-x86_64.AppImage "$GH/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-x86_64.AppImage"
fetch linuxdeploy-plugin-qt-x86_64.AppImage "$GH/linuxdeploy/linuxdeploy-plugin-qt/releases/download/continuous/linuxdeploy-plugin-qt-x86_64.AppImage"
fetch appimagetool-x86_64.AppImage "$GH/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
fetch runtime-x86_64 "$GH/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64"
export PATH="$TOOLS:$PATH"
# without FUSE (containers, CI runners) the tools run extracted
[ -e /dev/fuse ] && command -v fusermount >/dev/null 2>&1 || export APPIMAGE_EXTRACT_AND_RUN=1

# ---- the AppDir: lamina-app in usr/bin (linuxdeploy's AppRun starts it), everything else in usr/share/lamina
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
APPDIR="$WORK/Lamina.AppDir"
TREE="$APPDIR/usr/share/lamina"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share"
if [ -n "$PYRT" ]; then "$REPO/scripts/package/stage_tree.sh" "$TREE" --python "$PYRT"
else "$REPO/scripts/package/stage_tree.sh" "$TREE"; fi
cp ./lamina-app "$APPDIR/usr/bin/lamina-app"
QT_QPA_PLATFORM=offscreen ./lamina-app --make-icon "$WORK/icon.png" --iconset "$WORK/iconset"
cp "$WORK/iconset/icon_256x256.png" "$WORK/lamina.png"      # (linuxdeploy takes up to 512 px)
cat > "$WORK/lamina.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=Lamina
Comment=Density and phase-space fields of simulations: run DTFE / PS-DTFE, analyse voids, draw figures, explore
Exec=lamina-app
Icon=lamina
Terminal=false
Categories=Science;Education;
DESK
# run before the app (linuxdeploy's AppRun sources every hook): the repository the app works in, and the processor
mkdir -p "$APPDIR/apprun-hooks"
cat > "$APPDIR/apprun-hooks/lamina-hook.sh" <<'HOOK'
export LAMINA_REPO="$APPDIR/usr/share/lamina"
if [ -r /proc/cpuinfo ] && ! grep -qw avx2 /proc/cpuinfo; then
    msg="Lamina needs a processor with AVX2 (an x86 PC from about 2015 or later); this one has none."
    echo "$msg" >&2
    command -v zenity >/dev/null 2>&1 && zenity --error --title=Lamina --text="$msg" 2>/dev/null
    exit 1
fi
HOOK

EXES=()
for b in "$TREE"/lamina "$TREE"/DTFE* "$TREE"/PS-DTFE*; do EXES+=(--executable "$b"); done
QMAKE="${QMAKE:-$(command -v qmake6 || echo /usr/lib/qt6/bin/qmake6)}" \
EXTRA_PLATFORM_PLUGINS="${EXTRA_PLATFORM_PLUGINS:-libqoffscreen.so}" \
    linuxdeploy-x86_64.AppImage --appdir "$APPDIR" --executable "$APPDIR/usr/bin/lamina-app" "${EXES[@]}" \
        --desktop-file "$WORK/lamina.desktop" --icon-file "$WORK/lamina.png" --plugin qt

# (Explore saves figures as .svg and .tif with them: src/app/figure_io.cc)
for f in lib/libQt6Svg.so.6 plugins/imageformats/libqtiff.so; do
    [ -e "$APPDIR/usr/$f" ] || { echo "error: no usr/$f in the AppDir (Qt's SVG module and image formats; docs/building.md)" >&2; exit 1; }
done

# every program in the tree finds the libraries linuxdeploy copied into usr/lib
for b in "$TREE"/lamina "$TREE"/DTFE* "$TREE"/PS-DTFE*; do
    patchelf --set-rpath '$ORIGIN/../../lib' "$b"
done
# a check of the AppDir before packing: every program starts
for b in usr/bin/lamina-app usr/share/lamina/lamina usr/share/lamina/DTFE usr/share/lamina/PS-DTFE; do
    if ! env -i HOME="$WORK" QT_QPA_PLATFORM=offscreen APPDIR="$APPDIR" LD_LIBRARY_PATH= \
        QT_PLUGIN_PATH="$APPDIR/usr/plugins" "$APPDIR/$b" --help >/dev/null 2>&1; then
        echo "error: $b does not start from the AppDir:" >&2
        env -i HOME="$WORK" QT_QPA_PLATFORM=offscreen "$APPDIR/$b" --help 2>&1 | tail -5 >&2
        exit 1
    fi
done

# a real run, not only --help: the bundled Python's packages, the demo's snapshot (lamina demo-snapshot, as the app
# makes it), PS-DTFE on it, lamina voids on the grids
if [ -n "$PYRT" ]; then
    R="$WORK/smoke"; mkdir -p "$R"
    PYB="$TREE/python-runtime/bin/python3"
    env -i HOME="$R" PATH=/usr/bin:/bin PYTHONNOUSERSITE=1 "$PYB" -c "import numpy, scipy, h5py, matplotlib.pyplot" \
        && env -i HOME="$R" PATH=/usr/bin:/bin "$TREE/lamina" demo-snapshot \
            --out "$R/cw16.hdf5" --n 16 --box 100 --amplitude-factor 1.5 --crossed-waves >/dev/null \
        && env -i HOME="$R" PATH=/usr/bin:/bin "$TREE/PS-DTFE" "$R/cw16.hdf5" "$R/demo" --grid 16 --input-format 105 \
            --mpc-unit 1 --periodic --field density_a velocity_a --exact > "$R/ps.log" 2>&1 \
        && env -i HOME="$R" PATH=/usr/bin:/bin "$TREE/lamina" voids "$R/demo" --box-mpc 100 --cache-dir "$R/voids" \
            > "$R/voids.log" 2>&1 \
        || { echo "error: the demo run from the AppDir failed:" >&2; tail -20 "$R"/*.log >&2 2>/dev/null; exit 1; }
    echo "demo run from the AppDir: snapshot, PS-DTFE, lamina voids OK"
fi

mkdir -p "$OUT"
FILE="$OUT/Lamina-$VERSION-x86_64.AppImage"
ARCH=x86_64 appimagetool-x86_64.AppImage --runtime-file "$TOOLS/runtime-x86_64" "$APPDIR" "$FILE"
echo "built $FILE ($(du -h "$FILE" | cut -f1))"
