"""The command line help of the programs:
  * lamina --help names every command of tools.h, each once with one short line; every command's own --help answers,
    in a line or two per option;
  * lamina-app --help lists the options of a user, --help-tests every other option the app takes.
Usage:  python3 tests/py_lamina_help_test.py      (exit 0 = pass; needs ./lamina; ./lamina-app where it is built)"""
import os
import re
import subprocess
from pathlib import Path

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_help_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")


def said(*cmd, code=0):
    pr = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
                        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert pr.returncode == code, (cmd, pr.returncode, pr.stdout[-600:], pr.stderr[-600:])
    return pr.stdout if code == 0 else pr.stderr


def overview():
    return re.findall(r"^  (\S+) +(\S.*)$", said(LAMINA, "--help"), re.M)


def commands():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")
    rows = overview()
    names = [n for n, _ in rows]
    header = (REPO / "src/analysis/tools/tools.h").read_text(encoding="utf-8")
    # 'lamina runs list | grids | place' are dispatched by 'runs'
    wanted = {f.replace("_", "-") for f in re.findall(r"^int run_(\w+)\(int argc", header, re.M)
              if f not in ("runs_list", "runs_grids", "runs_place")} | {"voids", "resources"}
    assert len(names) == len(set(names)) and set(names) == wanted, sorted(set(names) ^ wanted)
    long = [(n, w) for n, w in rows if len(n) > 17 or len(w) > 58]
    assert not long, long
    for n in names:
        text = said(LAMINA, n, "--help")
        assert re.search(rf"^(usage: )?lamina {n}\b", text), (n, text[:200])
        options = [" ".join(o.split()) for o in re.split(r"^  (?=-)", text, flags=re.M)[1:]]
        wordy = [o for o in options if len(o) > 200]
        assert not wordy, (n, wordy)
    assert "'no-such'" in said(LAMINA, "no-such", code=2)
    assert re.match(r"lamina \S+ \(built \S+\)$", said(LAMINA, "--version").strip())


def app_options():
    if not APP.is_file():
        raise Skip(f"{APP} is not built")
    source = (REPO / "src/app/app_main.cc").read_text(encoding="utf-8")
    taken = set(re.findall(r'a == "(--[a-z0-9-]+)"', source)) - {"--help"}
    listed = {k: set(re.findall(r"--[a-z][a-z0-9-]+", said(APP, k))) for k in ("--help", "--help-tests")}
    user = {"--root", "--dir", "--setup", "--screenshot", "--version", "--help-tests"}
    assert listed["--help"] == user, listed["--help"] ^ user
    assert listed["--help-tests"] == taken - user, listed["--help-tests"] ^ (taken - user)
    assert re.match(r"Lamina \S+ \(built \S+\)$", said(APP, "--version").strip())


check("lamina --help: every command, one short line each, and each command's own --help", commands)
check("lamina-app --help: a user's options; --help-tests: all others", app_options)
raise SystemExit(summary())
