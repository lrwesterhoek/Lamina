#!/usr/bin/env bash
# Build Lamina-<version>-windows-x86_64.zip: one folder that runs the app (lamina-app.exe, with lamina.exe,
# DTFE.exe / PS-DTFE.exe and their double and 2D pairs, the scripts, the figure scripts and, with --python, a Python
# for them) on Windows 10 or 11 without installing anything: unzip, open the Lamina folder, double-click
# lamina-app.exe. Run it in an MSYS2 UCRT64 shell (docs/windows.md: the packages it needs); the release workflow
# (.github/workflows/release.yml) runs it on GitHub's windows-2022 runner.
#
#   scripts/package/windows_zip.sh [--version V] [--python DIR] [--out DIR] [--no-build]
#
#   --version V   the version in the file name (default: git describe, else 'dev')
#   --python DIR  carry this relocatable Python (scripts/package/bundle_python.sh) for the figures
#   --out DIR     where the zip goes (default dist/)
#   --no-build    use the programs already built in the repository
#
# The programs are built for x86-64-v3 (AVX2, every x86 PC since about 2015; ARCH_FLAGS overrides it): on an older
# processor they say so and stop. The DLLs come from MSYS2 (ldd), Qt's plugins from windeployqt; the 3D view uses
# Direct3D 11.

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
case "$(uname -s)" in
    MINGW64*|UCRT64*|MINGW*) ;;
    *) echo "error: run this in an MSYS2 UCRT64 shell on Windows (Linux: linux_appimage.sh; macOS: macos_pkg.sh)" >&2
       exit 1 ;;
esac
PREFIX="${MINGW_PREFIX:-/ucrt64}"
[ -n "$VERSION" ] || VERSION="$(git -C "$REPO" describe --tags --always 2>/dev/null || echo dev)"
VERSION="${VERSION#v}"
ARCH_FLAGS="${ARCH_FLAGS:--march=x86-64-v3 -mtune=generic}"
JOBS="$(nproc)"

cd "$REPO"
if [ "$BUILD" -eq 1 ]; then
    make DTFE PS-DTFE lamina lamina-app ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
    make DTFE PS-DTFE DOUBLE=1 ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
    make DTFE PS-DTFE DIM=2 ARCH_FLAGS="$ARCH_FLAGS" -j"$JOBS"
fi
[ -x ./lamina-app.exe ] || { echo "error: ./lamina-app.exe is not built" >&2; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PKG="$WORK/Lamina"
# the tree the app works in is the folder lamina-app.exe sits in (app_main.cc repo_of_exe)
if [ -n "$PYRT" ]; then "$REPO/scripts/package/stage_tree.sh" "$PKG" --python "$PYRT"
else "$REPO/scripts/package/stage_tree.sh" "$PKG"; fi
cp ./lamina-app.exe "$PKG/"

# Qt's own DLLs and plugins (platforms, styles, image formats), then every other DLL each program loads from MSYS2
WDQ="$(command -v windeployqt6 || command -v windeployqt-qt6 || command -v windeployqt || true)"
[ -n "$WDQ" ] || WDQ="$(ls "$PREFIX"/bin/windeployqt*.exe "$PREFIX"/share/qt6/bin/windeployqt*.exe 2>/dev/null | head -1)"
[ -n "$WDQ" ] || { echo "error: no windeployqt (pacman -S $MINGW_PACKAGE_PREFIX-qt6-tools)" >&2; exit 1; }
"$WDQ" --no-translations --no-compiler-runtime --dir "$PKG" "$PKG/lamina-app.exe"
copy_dlls() {   # every DLL the given programs load from $PREFIX, into $PKG (ldd: MSYS2's, which reads PE files)
    local pass
    for pass in 1 2 3; do      # (a DLL copied in may itself need more)
        { ldd "$@" "$PKG"/*.dll 2>/dev/null || true; } | awk '{print $3}' | tr -d '\r' | sort -u | while read -r d; do
            case "$d" in
                "$PREFIX"/*|/ucrt64/*|/mingw64/*) [ -e "$PKG/$(basename "$d")" ] || cp "$d" "$PKG/" ;;
            esac
        done
    done
}
copy_dlls "$PKG"/*.exe "$PKG"/platforms/*.dll "$PKG"/imageformats/*.dll
# (Explore saves figures as .svg and .tif with them: src/app/figure_io.cc)
for f in Qt6Svg.dll imageformats/qtiff.dll; do
    [ -e "$PKG/$f" ] || { echo "error: no $f in the folder (pacman -S $MINGW_PACKAGE_PREFIX-{qt6-svg,qt6-imageformats}, then build lamina-app again)" >&2; exit 1; }
done

# bash, wget and the few commands the scripts use (scripts/download_snapshots.sh: the Data tab's downloads; any
# run_*.sh that is not a wrapper of lamina run), from MSYS2's own /usr, in tools/usr/bin: their runtime takes tools/
# as its root, so its certificates are tools/usr/ssl. On PATH before Windows' own folders (package.env): System32's
# bash.exe would start WSL
T="$PKG/tools/usr/bin"
mkdir -p "$T" "$PKG/tools/tmp" "$PKG/tools/usr/ssl/certs"
for c in bash sh env cat cp mv rm mkdir rmdir ls ln head tail tr cut sort uniq wc date sleep basename dirname mktemp \
         stat touch tee readlink realpath printf test expr seq du df id uname nproc find xargs sed grep gawk awk gzip \
         wget; do
    if [ -e "/usr/bin/$c.exe" ]; then cp "/usr/bin/$c.exe" "$T/"
    else echo "note: no /usr/bin/$c.exe (pacman -S coreutils sed grep gawk findutils gzip wget)" >&2; fi
done
for pass in 1 2 3; do       # the MSYS2 runtime DLLs they load (msys-2.0.dll and the rest), and what those load
    # (ldd fails on a pattern nothing matched yet, and on a file it cannot read: what it did list still counts)
    { ldd "$T"/*.exe $(ls "$T"/*.dll 2>/dev/null) 2>/dev/null || true; } | awk '{print $3}' | tr -d '\r' | sort -u | while read -r d; do
        case "$d" in /usr/bin/*) [ -e "$T/$(basename "$d")" ] || cp "$d" "$T/" ;; esac
    done
done
CA=/usr/ssl/certs/ca-bundle.crt
[ -e "$CA" ] && cp "$CA" "$PKG/tools/usr/ssl/certs/" || echo "note: no $CA (pacman -S ca-certificates)" >&2
echo "PATH+=@REPO@/tools/usr/bin" >> "$PKG/package.env"

# a check of the folder before packing: every program starts with only Windows' own folders on PATH
SYS="$(cygpath -u "${SYSTEMROOT:-C:\\Windows}")"
for b in lamina-app lamina DTFE PS-DTFE; do
    if ! env -i HOME="$WORK" PATH="$SYS/System32:$SYS" SYSTEMROOT="${SYSTEMROOT:-C:\\Windows}" QT_QPA_PLATFORM=offscreen \
        "$PKG/$b.exe" --help >/dev/null 2>"$WORK/$b.err"; then
        echo "error: $b.exe does not start from the packed folder:" >&2
        tail -5 "$WORK/$b.err" >&2
        exit 1
    fi
done

# the bundled bash runs the download script (its usage text: no network) and finds wget, started the way the app
# starts it: by a native Windows program (the bundled Python here) with tools\usr\bin first on a Windows PATH
if [ -n "$PYRT" ]; then
    env -i HOME="$WORK" PATH="$SYS/System32:$SYS" SYSTEMROOT="${SYSTEMROOT:-C:\\Windows}" PYTHONNOUSERSITE=1 \
        "$PKG/python-runtime/python.exe" - "$(cygpath -w "$T")" "$(cygpath -w "$PKG/scripts/download_snapshots.sh")" <<'PYEOF' \
        || { echo "error: the bundled bash / wget do not run from the packed folder" >&2; exit 1; }
import os, subprocess, sys
tools, script = sys.argv[1], sys.argv[2]
env = {"PATH": tools + ";" + os.environ["PATH"], "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows")}
bash = os.path.join(tools, "bash.exe")
for cmd in ([bash, "-c", "wget --version | head -1; command -v sed grep stat"], [bash, script, "--help"]):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    print("$", " ".join(cmd[1:])[:80], "->", p.returncode)
    print("\n".join((p.stdout + p.stderr).splitlines()[:4]))
    if p.returncode != 0:
        sys.exit(1)
PYEOF
fi

# a real run, not only --help: the bundled Python's packages, the demo's snapshot (lamina demo-snapshot, as the app
# makes it), PS-DTFE on it, lamina voids on the grids
if [ -n "$PYRT" ]; then
    R="$WORK/smoke"; mkdir -p "$R"
    PYB="$PKG/python-runtime/python.exe"
    E=(env -i HOME="$R" PATH="$SYS/System32:$SYS" SYSTEMROOT="${SYSTEMROOT:-C:\\Windows}" PYTHONNOUSERSITE=1)
    # (the figure scripts find the programs beside them, and lamina answers one)
    "${E[@]}" "$PYB" -c "import numpy, scipy, h5py, matplotlib.pyplot" \
        && "${E[@]}" "$PYB" -c "import sys; sys.path.insert(0, sys.argv[1]); from dtfelib import estimator, lamina
lamina.run('voids', '--help'); print(lamina.program('PS-DTFE'), estimator.find_binary())" "$(cygpath -w "$PKG/python")" > "$R/figures.log" 2>&1 \
        && "${E[@]}" "$PKG/lamina.exe" demo-snapshot \
            --out "$(cygpath -w "$R/cw16.hdf5")" --n 16 --box 100 --amplitude-factor 1.5 --crossed-waves >/dev/null \
        && "${E[@]}" "$PKG/PS-DTFE.exe" "$R/cw16.hdf5" "$R/demo" --grid 16 --input-format 105 \
            --mpc-unit 1 --periodic --field density_a velocity_a --exact > "$R/ps.log" 2>&1 \
        && "${E[@]}" "$PKG/lamina.exe" voids "$R/demo" --box-mpc 100 --cache-dir "$R/voids" > "$R/voids.log" 2>&1 \
        || { echo "error: the demo run from the packed folder failed:" >&2; tail -20 "$R"/*.log >&2 2>/dev/null; exit 1; }
    echo "demo run from the packed folder: snapshot, PS-DTFE, lamina voids OK"
fi

cat > "$PKG/README-Windows.txt" <<'TXT'
Lamina for Windows (10 or 11, 64-bit, a processor with AVX2)

Open this folder and double-click lamina-app.exe. Nothing is installed: the folder holds everything, so keep it
where you can write (your Documents, not Program Files) or move it as a whole. Figures go to
%USERPROFILE%\Lamina\figures, caches to %LOCALAPPDATA%\Lamina\cache.

The command-line programs (lamina.exe, DTFE.exe, PS-DTFE.exe) run from a terminal in this folder. tools\ holds the
bash and wget (from MSYS2) the Data tab's downloads run with.
More: docs\windows.md.
TXT

mkdir -p "$OUT"
FILE="$OUT/Lamina-$VERSION-windows-x86_64.zip"
rm -f "$FILE"
( cd "$WORK" && if command -v zip >/dev/null 2>&1; then zip -qr -9 "$FILE" Lamina
  else powershell -NoProfile -Command "Compress-Archive -Path Lamina -DestinationPath '$(cygpath -w "$FILE")'"; fi )
echo "built $FILE ($(du -h "$FILE" | cut -f1))"
