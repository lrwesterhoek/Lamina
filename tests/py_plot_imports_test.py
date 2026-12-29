#!/usr/bin/env python3
"""The figure scripts only draw: lamina (C++) computes every number they show, and reads every grid and catalogue.
  * python/plot/*.py import from dtfelib only the drawing side (DRAWING: config, cli, figures, lamina, settings,
    names, pointeval, fieldmaps, drawn), anywhere in the file, and none of scipy, h5py or sklearn;
  * those modules import nothing else of dtfelib, so the scripts cannot reach the analysis code through them;
  * importing each script loads no other dtfelib module (dtfelib's own __init__ loads FieldSet and the rest lazily);
  * dtfelib holds no module and no function that only the tests use: those are tests/oracle/dtfelib's.
Usage:  python3 tests/py_plot_imports_test.py      (exit 0 = pass)"""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check, summary

PLOT = REPO / "python" / "plot"
DTFELIB = REPO / "python" / "dtfelib"
DRAWING = {"config", "cli", "figures", "lamina", "settings", "names", "pointeval", "fieldmaps", "drawn", "_legacy_env"}
FORBIDDEN = {"scipy", "h5py", "sklearn"}
SCRIPTS = sorted(PLOT.glob("*.py"))


def dtfelib_imports(path: Path, package: bool = False) -> list:
    """(line, module) of every dtfelib module the file imports, at any depth ('from dtfelib import a, b',
    'from dtfelib.a import x', 'import dtfelib.a'; in the package itself 'from . import a', 'from .a import x')."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if package and node.level == 1:
                mod = "dtfelib" + (f".{mod}" if mod else "")
            if mod == "dtfelib":
                out += [(node.lineno, a.name) for a in node.names]
            elif mod.startswith("dtfelib."):
                out.append((node.lineno, mod.split(".")[1]))
        elif isinstance(node, ast.Import):
            out += [(node.lineno, a.name.split(".")[1]) for a in node.names if a.name.startswith("dtfelib.")]
    return out


def other_imports(path: Path) -> list:
    out = []
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name.split(".")[0]) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.append((node.lineno, node.module.split(".")[0]))
    return out


def t_scripts_static():
    bad = []
    for p in SCRIPTS:
        bad += [f"{p.name}:{ln} dtfelib.{m}" for ln, m in dtfelib_imports(p) if m not in DRAWING]
        bad += [f"{p.name}:{ln} {m}" for ln, m in other_imports(p) if m in FORBIDDEN]
    assert not bad, "the figure scripts import analysis code (lamina computes it):\n  " + "\n  ".join(bad)
    assert len(SCRIPTS) >= 30, [p.name for p in SCRIPTS]


def t_drawing_modules_static():
    bad = []
    for m in sorted(DRAWING):
        p = DTFELIB / f"{m}.py"
        bad += [f"{p.name}:{ln} dtfelib.{x}" for ln, x in dtfelib_imports(p, package=True) if x not in DRAWING]
        bad += [f"{p.name}:{ln} {x}" for ln, x in other_imports(p) if x in FORBIDDEN - {"h5py"}]
    # lamina.py reads lamina's own HDF5 tables (h5py); nothing else of the drawing side touches a file format
    bad += [f"{m}.py:{ln} h5py" for m in sorted(DRAWING - {"lamina"}) for ln, x in other_imports(DTFELIB / f"{m}.py")
            if x == "h5py"]
    assert not bad, "a drawing module reaches the analysis code:\n  " + "\n  ".join(bad)


PROBE = r"""
import importlib, json, sys
sys.path[:0] = [sys.argv[1] + "/python/plot", sys.argv[1] + "/python"]
import matplotlib
matplotlib.use("Agg")
out = {}
for name in sys.argv[2:]:
    try:
        importlib.import_module(name)
        out[name] = sorted(m for m in sys.modules if m.startswith("dtfelib."))
    except BaseException as e:
        out[name] = f"{type(e).__name__}: {e}"
print(json.dumps(out))
"""


def t_scripts_loaded():
    env = dict(os.environ, LAMINA_SIM=os.environ.get("LAMINA_SIM") or "TNG50-4-Dark", MPLBACKEND="Agg")
    env.pop("LAMINA_TEST_ORACLE", None)          # the scripts run without the tests' oracle (tests/oracle/dtfelib)
    bad = []
    for p in SCRIPTS:
        r = subprocess.run([sys.executable, "-c", PROBE, str(REPO), p.stem], capture_output=True, text=True,
                           timeout=300, env=env, cwd=REPO)
        assert r.returncode == 0, (p.name, r.stderr[-800:])
        got = json.loads(r.stdout.strip().splitlines()[-1])[p.stem]
        if isinstance(got, str):
            bad.append(f"{p.name}: import failed: {got}")
            continue
        extra = sorted(m for m in got if m.split(".")[1] not in DRAWING)
        if extra:
            bad.append(f"{p.name}: {', '.join(extra)}")
    assert not bad, "importing a figure script loads analysis code:\n  " + "\n  ".join(bad)


# what python/ is for: the figure scripts, analyze.py, selftest.py, and the package's own front end for users (the
# Estimator, the FieldSet / PointPlane loaders, a slice stack's PointStack; docs/launcher.md, docs/running.md, docs/tng.md)
PUBLIC = {"estimator", "io", "pointstack", "pointeval", "__init__", "_legacy_env"}
ENTRIES = SCRIPTS + [REPO / "python" / "analyze.py", REPO / "python" / "selftest.py"]


def t_no_test_only_module():
    """Every module of python/dtfelib is reached from an entry point or the public front end: an analysis module only
    the tests still import belongs in tests/oracle/dtfelib (the old Python analysis, the tests' reference)."""
    reach = set(PUBLIC)
    for p in ENTRIES:
        reach |= {m for _, m in dtfelib_imports(p)}
    todo = list(reach)
    while todo:
        m = todo.pop()
        f = DTFELIB / f"{m}.py"
        for _, x in (dtfelib_imports(f, package=True) if f.is_file() else []):
            if x not in reach:
                reach.add(x)
                todo.append(x)
    have = {p.stem for p in DTFELIB.glob("*.py")}
    assert not have - reach, f"python/dtfelib modules no entry point uses (move them to tests/oracle/dtfelib): " \
                             f"{sorted(have - reach)}"
    assert not (REPO / "python" / "tools").exists(), "python/tools is gone: its void_outlines.py is tests/oracle/tools'"


# functions nothing in python/ calls, kept for whoever imports dtfelib: a caustic mask's A4 bit, the slice stacks of a
# folder; and what the setup window asks about a cache in iCloud Drive (its twin is jobs_setup.cc's)
FOR_USERS = {"caustic_is_swallowtail", "find_stacks", "icloud_cache_offer"}


def t_no_test_only_function():
    """Every top-level function of python/dtfelib is named somewhere in python/ outside its own definition."""
    text = {p: p.read_text(encoding="utf-8") for p in (REPO / "python").rglob("*.py")}
    unused = set()
    for p in DTFELIB.glob("*.py"):
        lines = text[p].splitlines()
        for f in ast.parse(text[p], str(p)).body:
            if isinstance(f, ast.FunctionDef) and not f.name.startswith("__"):
                rest = "\n".join(lines[:f.lineno - 1] + lines[f.end_lineno:] + [t for q, t in text.items() if q != p])
                if not re.search(rf"\b{f.name}\b", rest):
                    unused.add(f.name)
    assert unused == FOR_USERS, f"only the tests use {sorted(unused - FOR_USERS)} (move them to tests/oracle/dtfelib); " \
                                f"used after all: {sorted(FOR_USERS - unused)}"


def main():
    print("figure scripts: drawing only")
    check("python/plot imports only dtfelib's drawing side, and no scipy / h5py", t_scripts_static)
    check("the drawing modules import no analysis module", t_drawing_modules_static)
    check("importing each figure script loads no analysis module", t_scripts_loaded)
    check("python/dtfelib holds no module only the tests use (those are tests/oracle/dtfelib's)", t_no_test_only_module)
    check("python/dtfelib holds no function only the tests use", t_no_test_only_function)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
