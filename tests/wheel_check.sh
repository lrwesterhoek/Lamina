#!/usr/bin/env bash
# dtfelib as 'pip install ./python' gives it, not the editable install: its wheel in an empty environment of $PYTHON (pip
# fetches numpy, h5py, scipy and matplotlib), with nothing of this repository on the path. Every module loads and FieldSet reads a grid.
# Usage: tests/wheel_check.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
WORK="$(mktemp -d "${TMPDIR:-/tmp}/dtfelib-wheel.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
# from a copy: setuptools leaves its build/ and *.egg-info beside the sources
mkdir "$WORK/python"
cp -R python/pyproject.toml python/dtfelib "$WORK/python/"
"${PYTHON:-python3}" -m venv "$WORK/env"
BIN="$WORK/env/bin"; [ -d "$BIN" ] || BIN="$WORK/env/Scripts"      # (Windows)
"$BIN/python" -m pip install --quiet --disable-pip-version-check "$WORK/python"
rm -rf "$WORK/python"
cd "$WORK"
env -u PYTHONPATH -u LAMINA_TEST_ORACLE MPLBACKEND=Agg "$BIN/python" - <<'PY'
import importlib, pkgutil, sys
import h5py, numpy as np
import dtfelib
from dtfelib import FieldSet
for m in pkgutil.iter_modules(dtfelib.__path__):
    importlib.import_module(f"dtfelib.{m.name}")
np.arange(8, dtype="f4").tofile("output.a_den")
with h5py.File("combined_004.hdf5", "w") as f:
    f.create_group("Header").attrs.update(BoxSize=1e5, NumPart_ThisFile=[0, 8, 0, 0, 0, 0], MassTable=[0, 1., 0, 0, 0, 0],
                                          HubbleParam=0.7, Redshift=0., HFreeUnits=1)
assert FieldSet(".").load("density")[1, 1, 1] == 7
print(f"   PASS  Python {sys.version.split()[0]}: dtfelib's wheel in {dtfelib.__path__[0]}: {len(list(pkgutil.iter_modules(dtfelib.__path__)))} modules load, FieldSet reads a grid")
PY
