#!/usr/bin/env bash
# Copy what the installed app runs into DEST, laid out like the repository (the app finds everything relative to
# it: lamina-app's "repo"): the programs, scripts/, python/, figure_sets.json, the demo's data generator, the docs
# and licences, and package.env (the defaults a read-only install needs; lamina-app reads it at start).
#
#   scripts/package/stage_tree.sh DEST [--python DIR]
#
#   DEST          the folder to fill (made; must be empty or absent)
#   --python DIR  a relocatable Python with the analysis packages (scripts/package/bundle_python.sh) to copy in as
#                 DEST/python-runtime; package.env then names it as the analysis Python
#
# The programs must be built first (make DTFE PS-DTFE lamina lamina-app; the DOUBLE=1 and DIM=2 pairs are copied
# when built). Run by linux_appimage.sh and macos_pkg.sh; the platform's cache and figure folders go in package.env.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${1:?usage: stage_tree.sh DEST [--python DIR]}"
shift
PYRT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --python) shift; PYRT="${1:?--python needs a folder}" ;;
        *) echo "unknown option '$1'" >&2; exit 1 ;;
    esac
    shift
done
if [ -e "$DEST" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then
    echo "error: $DEST is not empty" >&2; exit 1
fi
mkdir -p "$DEST"
X=""                                   # the programs' suffix: .exe on Windows (MSYS2)
case "$(uname -s)" in MINGW*|MSYS*|UCRT*|CLANG*|CYGWIN*) X=.exe ;; esac

# the programs (lamina-app itself is placed by the caller: inside the tree on Linux, in Contents/MacOS on macOS)
for b in lamina DTFE PS-DTFE; do
    [ -x "$REPO/$b$X" ] || { echo "error: $REPO/$b$X is not built (make DTFE PS-DTFE lamina)" >&2; exit 1; }
    cp "$REPO/$b$X" "$DEST/$b$X"
done
for b in DTFE-double PS-DTFE-double DTFE-2d PS-DTFE-2d; do
    if [ -x "$REPO/$b$X" ]; then cp "$REPO/$b$X" "$DEST/$b$X"; else echo "note: $b not built, left out" >&2; fi
done

# what each pair was built with, as the app reads it (jobs.cc gpu_built / tbb_built: the build's stamp files in its
# object folder; Metal GPU code, parallel triangulation)
for d in o o_ps o_d o_ps_d o_2d o_ps_2d; do
    for f in "$REPO/$d"/.gpu_mode_* "$REPO/$d"/.tbb_*; do
        [ -e "$f" ] || continue
        mkdir -p "$DEST/$d" && cp "$f" "$DEST/$d/"
    done
done

# the scripts the jobs run (drivers, downloads) and the Python the figures and analyses use
mkdir -p "$DEST/scripts" "$DEST/python" "$DEST/src/analysis" "$DEST/tests"
for f in config.sh legacy_env.sh h5py_python.sh run_dtfe.sh run_ps_dtfe.sh run_ps_pipeline.sh download_snapshots.sh; do
    cp "$REPO/scripts/$f" "$DEST/scripts/$f"
done
( cd "$REPO/python" && tar cf - --exclude='__pycache__' --exclude='*.pyc' --exclude='./figures' --exclude='./cache' \
    --exclude='*.egg-info' . ) | ( cd "$DEST/python" && tar xf - )
cp "$REPO/src/analysis/figure_sets.json" "$DEST/src/analysis/"
cp "$REPO/tests/generate_ps_test_data.py" "$DEST/tests/"          # the Custom job's demo snapshot
for f in README.md LICENSE COPYRIGHT AUTHORS CITATION.cff; do [ -f "$REPO/$f" ] && cp "$REPO/$f" "$DEST/"; done
cp -R "$REPO/docs" "$DEST/docs"

PYREL=bin/python3                      # the bundled Python's interpreter (python-build-standalone's layout)
[ -n "$X" ] && PYREL=python.exe
if [ -n "$PYRT" ]; then
    [ -x "$PYRT/$PYREL" ] || { echo "error: $PYRT/$PYREL not found" >&2; exit 1; }
    cp -R "$PYRT" "$DEST/python-runtime"
    # the scripts compiled now: the installed folder is read-only, so Python could not keep its own .pyc files
    "$DEST/python-runtime/$PYREL" -m compileall -q -j 0 "$DEST/python" "$DEST/tests" >/dev/null
fi

# defaults a checkout finds in itself but a read-only install cannot hold (lamina-app: apply_package_env)
if [ "$(uname -s)" = Darwin ]; then CACHE="~/Library/Caches/lamina"
elif [ -n "$X" ]; then CACHE="~/AppData/Local/Lamina/cache"
else CACHE="~/.cache/lamina"; fi
{
    echo "# Read by lamina-app at start: each line applies only where the variable is unset (your own settings win)."
    echo "LAMINA_REPO=@REPO@"
    echo "LAMINA_FIGURES_ROOT=~/Lamina/figures"
    echo "LAMINA_ANALYSIS_CACHE=$CACHE/analysis"
    # (Windows: Python reads and writes text as UTF-8, as on Linux and macOS, not in the ANSI code page)
    [ -n "$X" ] && echo "PYTHONUTF8=1"
    if [ -n "$PYRT" ]; then
        echo "PYTHON=@REPO@/python-runtime/$PYREL"
        echo "PYTHONNOUSERSITE=1"      # the bundled Python ignores packages a user installed with pip --user
    fi
} > "$DEST/package.env"
echo "staged the app's files in $DEST ($(du -sh "$DEST" | cut -f1))"
