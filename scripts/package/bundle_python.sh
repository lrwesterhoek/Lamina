#!/usr/bin/env bash
# Make a relocatable Python with the packages the figures and analyses import (numpy, scipy, h5py, matplotlib,
# psutil) in DEST, for the installers to carry (stage_tree.sh --python DEST): the app's Plots then work on a
# computer without a Python of its own.
#
#   scripts/package/bundle_python.sh DEST [VERSION]      (VERSION default 3.12)
#
# The interpreter is a python-build-standalone build (relocatable, no system libraries beyond libc), fetched by uv
# (installed with pip when missing). Needs the network: github.com (the build) and pypi.org (uv, the packages).
set -euo pipefail
# say where it stopped: a step that fails quietly (or with its output cut by --quiet) still names its line
trap 'rc=$?; echo "bundle_python.sh: stopped at line $LINENO (exit $rc)" >&2; exit $rc' ERR
DEST="${1:?usage: bundle_python.sh DEST [VERSION]}"
VER="${2:-3.12}"
[ ! -e "$DEST" ] || { echo "error: $DEST exists" >&2; exit 1; }
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
UV="$(command -v uv || true)"
if [ -z "$UV" ]; then
    python3 -m pip install --quiet --target "$WORK/uvpkg" uv
    # (not `ls uv uv.exe | head`: ls exits 2 for the one that is missing, which pipefail turns into a silent exit)
    for c in "$WORK/uvpkg/bin/uv" "$WORK/uvpkg/bin/uv.exe"; do
        if [ -x "$c" ]; then UV="$c"; break; fi
    done
    [ -n "$UV" ] || { echo "error: pip installed no uv in $WORK/uvpkg/bin" >&2; exit 1; }
fi
echo "uv: $UV ($("$UV" --version))"
# UV_PYTHON_BIN_DIR: uv would otherwise also link python$VER into ~/.local/bin, pointing into $WORK (gone at exit)
UV_PYTHON_INSTALL_DIR="$WORK/py" UV_PYTHON_BIN_DIR="$WORK/bin" "$UV" python install "$VER"
# a real folder, not a minor-version link to one (cp -R would copy the link)
SRC="$(find "$WORK/py" -mindepth 1 -maxdepth 1 -type d -name "cpython-$VER*" | sort | head -1)"
PYREL=bin/python3                      # (Windows' python-build-standalone has python.exe at the top)
[ -x "$SRC/$PYREL" ] || PYREL=python.exe
[ -x "$SRC/$PYREL" ] || { echo "error: no python3 or python.exe in $SRC" >&2; exit 1; }
cp -R "$SRC" "$DEST"
PY="$DEST/$PYREL"
LIB="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["stdlib"])')"
rm -f "$LIB/EXTERNALLY-MANAGED"
"$PY" -m pip install --quiet --no-cache-dir --upgrade pip
"$PY" -m pip install --quiet --no-cache-dir numpy scipy h5py matplotlib psutil
# what nothing here uses: the standard library's own tests, IDLE, Tk (the figures draw with Agg)
rm -rf "$LIB/test" "$LIB/idlelib" "$LIB/tkinter" "$LIB/turtledemo" "$LIB/lib2to3/tests"
"$PY" - <<'PYEOF'
import numpy, scipy, h5py, matplotlib, psutil
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.figure(); plt.plot([0, 1]); plt.close()
print("bundled python", ".".join(map(str, __import__("sys").version_info[:3])), "numpy", numpy.__version__,
      "scipy", scipy.__version__, "h5py", h5py.__version__, "matplotlib", matplotlib.__version__)
PYEOF
echo "python in $DEST ($(du -sh "$DEST" | cut -f1))"
