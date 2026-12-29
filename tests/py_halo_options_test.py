#!/usr/bin/env python3
"""The options of the five halo figures (void-halos, halo-assembly, phase-halos, tidal-torque, satellites) have their
defaults in one place, the lamina command, which prints them with --options-json:
  * the app's settings (src/analysis/jobs/figure_sets.json, its halo sets and the void figures' halo part) have the same
    defaults and choices;
  * a default that an option's help text names is the default;
  * python/plot's scripts offer lamina's options without defaults and hand on what was typed, also a value that is the
    default today;
  * a word that is no choice is refused with the choices;
  * without the lamina program a script says how to make it.
Usage:  python3 tests/py_halo_options_test.py      (exit 0 = pass; needs ./lamina or $LAMINA_BIN)"""

import contextlib
import importlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from _harness import REPO, Skip, check, summary

sys.path[:0] = [str(REPO / "python"), str(REPO / "python" / "plot")]
from dtfelib import lamina  # noqa: E402

COMMANDS = {"voidhalos": "void-halos", "haloassembly": "halo-assembly", "phasehalos": "phase-halos",
            "tidaltorque": "tidal-torque", "satellites": "satellites"}
# the switches, by name: a listing without them (as on a Mac once) would pass every check that walks through what is listed
SWITCHES = {"void-halos": {"keep-overlaps", "python", "sparse"}, "halo-assembly": {"keep-overlaps", "python", "sparse"},
            "phase-halos": {"accretion"}, "tidal-torque": set(), "satellites": {"no-merged"}}
SETS = json.loads((REPO / "src/analysis/jobs/figure_sets.json").read_text(encoding="utf-8"))


def table(cmd) -> dict:
    try:
        return {o["name"]: o for o in lamina.options(cmd)}
    except FileNotFoundError as e:
        raise Skip(e) from e


def differences(cmd, opts) -> list:
    """What the app's settings 'opts' and the options of 'lamina <cmd>' do not agree on."""
    has, wrong = table(cmd), []
    for o in opts:
        name = o["key"].replace("_", "-")
        if name not in has:
            wrong.append(f"{cmd} has no --{name}")
            continue
        mine, theirs = o["default"], has[name]["default"]
        if o["kind"] == "text":                     # numbers behind each other
            mine = [float(x) for x in mine.split()]
        elif o["kind"] == "choice" and mine == "default":
            mine = ""                               # (the command chooses)
        elif o["kind"] == "float":                  # shown with the setting's decimals
            theirs = round(theirs, o["limits"][2])
        if mine != theirs:
            wrong.append(f"{cmd} --{name}: {o['default']!r} in figure_sets.json, {has[name]['default']!r} in lamina")
        words = {c for c in o["choices"] if c != "default"}
        if words != set(has[name].get("choices", ())):
            wrong.append(f"{cmd} --{name}: the choices {sorted(words)} in figure_sets.json, {has[name].get('choices')} in lamina")
    return wrong


def t_settings():
    sets = {s["key"]: s["opts"] for s in SETS["sets"]}
    wrong = [w for key, cmd in COMMANDS.items() for w in differences(cmd, sets[key])]
    wrong += differences("void-halos", SETS["void_halo_opts"])
    assert not wrong, "\n".join(wrong)


def t_help():
    """'(default 0.5 1 2)' or '(default: 5)' in a help text, to the digits it gives"""
    checked, wrong = 0, []
    for cmd in COMMANDS.values():
        for name, o in table(cmd).items():
            said = re.search(r"\(default:? (-?[\d.]+(?:e\d+)?(?: [\d.]+(?:e\d+)?)*)(?=[);:,])", o["help"])
            if not said or not isinstance(o["default"], (int, float, list)) or o["default"] == []:
                continue
            words, held = said[1].split(), o["default"] if isinstance(o["default"], list) else [o["default"]]
            digits = [len(w.partition(".")[2]) if "e" not in w else 0 for w in words]
            checked += 1
            if len(words) != len(held) or any(not math.isclose(float(w), round(h, d)) for w, h, d in zip(words, held, digits)):
                wrong.append(f"{cmd} --{name}: '{said[0]}' of {o['default']}")
    assert checked > 50 and not wrong, f"{checked} checked; {wrong}"


def handed_on(cmd, argv) -> list:
    """What plot_<cmd>.py run with 'argv' gives lamina, up to the figures (the run itself is stood in for)."""
    script = importlib.import_module("plot_" + cmd.replace("-", "_"))
    given, run = [], lamina.run
    lamina.run = lambda *args, **kw: given.append([str(a).replace(out, "OUT") for a in args]) or (_ for _ in ()).throw(RuntimeError("not run"))
    try:
        with tempfile.TemporaryDirectory(prefix="halo_options_") as out, contextlib.redirect_stdout(io.StringIO()):
            script.main(["--data-root", out, "--sim", "BOX", "--snap", "7", "-o", str(Path(out) / "figures"), *argv])
    except SystemExit as e:
        assert e.code == 1 and len(given) == 1, (cmd, e.code, given)
    finally:
        lamina.run = run
    return given[0]


def t_scripts():
    for cmd in COMMANDS.values():
        plain = handed_on(cmd, [])
        assert plain[0] == cmd and not any(a.startswith("--") and a not in ("--gate",) for a in plain), plain
        offered = {n: o for n, o in table(cmd).items() if n not in lamina._SETTLED}
        assert {n for n, o in table(cmd).items() if o["kind"] == "bool" and o["default"] is False} == SWITCHES[cmd], (cmd, sorted(offered))
        assert len(offered) > 12, sorted(offered)
        for name, o in offered.items():
            flag, value = f"--{name}", o["default"]
            typed = [str(v) for v in value] if isinstance(value, list) else [] if o["kind"] == "bool" else [str(value)]
            if o["kind"].endswith("s") and not typed:      # a list that is empty by default
                typed = ["1.0", "2.0"]
            got = handed_on(cmd, [flag, *typed])
            assert got == plain + [flag, *typed], f"{cmd} {flag} {typed}: {got[len(plain):]}"


def t_refused():
    n = 0
    for cmd in COMMANDS.values():
        for name, o in table(cmd).items():
            if o["kind"] != "choice":
                continue
            p = subprocess.run([str(lamina.binary()), cmd, "x", "-o", "x.h5", f"--{name}", "nonsense"], capture_output=True, text=True)
            says = f"lamina {cmd}: --{name} must be {', '.join(o['choices'][:-1])} or {o['choices'][-1]}\n"
            assert p.returncode == 2 and p.stderr == says, (says, p.returncode, p.stderr)
            n += 1
    assert n > 20, n


def t_unbuilt():
    script = REPO / "python" / "plot" / "plot_phase_halos.py"
    p = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, env={**os.environ, "LAMINA_BIN": "/nowhere/lamina"})
    assert p.returncode == 1 and "is not built: run 'make lamina'" in p.stderr and "Traceback" not in p.stderr, (p.returncode, p.stderr)


def main():
    check("the app's settings have lamina's defaults and choices", t_settings)
    check("the defaults in the help texts are the defaults", t_help)
    check("the scripts hand on what was typed, and only that", t_scripts)
    check("a word that is no choice", t_refused)
    check("no lamina program", t_unbuilt)
    return summary()


if __name__ == "__main__":
    os.environ.pop("LAMINA_SMOOTH_MPC", None)
    sys.exit(main())
