#!/usr/bin/env python3
"""The steps that several analysis commands share stand once in src/analysis:
  * one definition each of the voids' sample, the halo tables' searches and bins, the statistics of a sample (median,
    16/84% band, bootstrap, histogram) and the small text and file helpers; a copy in a tool's own file fails here;
  * the files' includes make no large circle: a helper that several modules share stands below all of them; and none goes
    to a folder above the file's own (docs/developing.md);
  * no function is longer than 300 lines of code: a command's work is cut into its stages;
  * what stops cancelled work is one kind of exception (lamina::Cancelled), told by its type and never by its words;
  * a wrong option reads the same from every command that takes the shared parser: 'lamina <command>: error: ...', exit 2;
  * a suite runs the checks alone that its command line names, and fails on a name that no check has.
Usage:  python3 tests/py_shared_helpers_test.py      (exit 0 = pass; needs ./lamina or $LAMINA_BIN)"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from _harness import REPO, Skip, check, summary

SRC = {p: p.read_text(encoding="utf-8") for p in sorted((REPO / "src" / "analysis").glob("*/*")) if p.suffix in (".cc", ".h")}
# a helper's name -> the names a copy of it goes by
ONCE = {"void_sample": "distinct_mask|followed_rows", "distinct_rows": "", "void_spheres": "", "nearest_voids": "",
        "snap_number": "", "increasing": "", "open_bin": "mass_bin", "mass_decades": "", "even_edges": "linspace",
        "finite_median": "", "band": "", "bootstrap": "", "histogram": "abundance_histogram", "histogram_share": "",
        "fmt_g": "gfmt|g10|g_format", "joined": "", "name_of": "path_name", "is_file": "", "is_dir": "", "is_program": "",
        "list_dir": "", "expand_user": "expanduser|expand", "sim_less": "sim_name_less",
        "file_header_value": "header_number|hdf5_redshift", "binary_name": "", "local_cache_dir": ""}
# functions of such a name that do something else: numpy's linspace to its last bit, a tent about a drawn level, a number of
# an open header
OTHERS = {"even_edges": "explore_flow.cc", "band": "volume3d.cc", "file_header_value": "tng_columns.cc"}
# src/analysis' folders from the ground up
FOLDERS = ("base", "runs", "grids", "voids", "halos", "sim", "explore", "jobs", "tools")
# the functions that may still be longer than 300 lines
LONG = {"tool_run.cc", "tool_stack.cc", "explore_flow.cc"}


def definitions(name):
    """The functions of this name or a copy's that src/analysis defines at a file's or namespace's level: [file:line]."""
    names = "|".join(filter(None, (name, ONCE[name])))
    at = re.compile(r"^(?=\w)(?!using\b)(?:[\w:<>,&* ]+[ &*>])(?:" + names + r")\([^;{}]*\)\s*(?:const\s*)?\{", re.M)
    return [f"{p.name}:{text.count(chr(10), 0, m.start()) + 1}" for p, text in SRC.items() for m in at.finditer(text)
            if p.name != OTHERS.get(name)]


def t_one_definition():
    copies = {name: found for name in ONCE if len(found := definitions(name)) != 1}
    assert not copies, f"not defined once: {copies}"
    lists = [p.name for p, text in SRC.items() if re.search(r"^(?:struct|class) \w*CellList\b[^;]*\{", text, re.M)]
    assert lists == ["halo_env.h"], f"the halos' cell list: {lists}"


def t_include_circles():
    goes = {}
    for p, text in SRC.items():
        goes.setdefault(p.stem, set()).update(re.findall(r'^\s*#\s*include "(?:\.\./\w+/)?(\w+)\.h"', text, re.M))
    goes = {m: to & goes.keys() for m, to in goes.items()}
    reach = {}
    for m in goes:
        seen, open_ = set(), [m]
        while open_:
            new = goes[open_.pop()] - seen
            seen |= new
            open_ += new
        reach[m] = seen
    circles = {tuple(sorted(n for n in reach[m] if m in reach[n])) for m in goes}
    large = [c for c in circles if len(c) > 3]
    assert not large, f"modules that include each other: {large}"


def t_folders():
    up, seen = [], set()
    for p, text in SRC.items():
        for d in re.findall(r'^\s*#\s*include "\.\./(\w+)/\w+\.h"', text, re.M):
            if d in FOLDERS:
                seen.add(d)
                if FOLDERS.index(d) >= FOLDERS.index(p.parent.name):
                    up.append(f"{p.parent.name}/{p.name} -> {d}")
    assert {p.parent.name for p in SRC} == set(FOLDERS) and len(seen) == len(FOLDERS) - 1, seen
    assert not up, f"files that include one of a folder above their own: {up}"


def t_function_length():
    head = re.compile(r"^(?P<by>(?:    )?)(?!(?:namespace|struct|class|public|private|if|for|while|switch)\b)(?=[\w~])[^=;{}]*\)[^;{}]*\{$", re.M)
    count, long = 0, []
    for p, text in SRC.items():
        for m in head.finditer(text):
            body = text[m.end():text.find(f"\n{m['by']}}}", m.end())]
            n = sum(1 for line in body.split("\n") if line.strip() and not line.lstrip().startswith("//"))
            count += 1
            if n > 300 and p.name not in LONG:
                long.append((f"{p.name}:{text.count(chr(10), 0, m.start()) + 1}", n))
    assert count > 2000, f"only {count} functions seen"
    assert not long, f"functions of more than 300 lines of code: {long}"


def t_one_cancelled():
    kinds, words = {}, []
    for p in sorted((REPO / "src").rglob("*")):
        if p.suffix not in (".cc", ".h"):
            continue
        text = p.read_text(encoding="utf-8")
        for name, base in re.findall(r"^struct (\w*Cancelled) : ([\w:]+)", text, re.M):
            kinds[f"{p.name}:{name}"] = base
        words += [f"{p.name}: {m}" for m in re.findall(r'.*(?:[=!]= "cancelled"|runtime_error\("cancelled"\)|kCancelled).*', text)]
    assert kinds.pop("cancel.h:Cancelled") == "std::runtime_error", kinds
    assert len(kinds) == 3 and all(b.split("::")[-1] == "Cancelled" for b in kinds.values()), kinds
    assert not words, words


def t_wrong_option():
    lamina = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
    if not lamina.is_file():
        raise Skip(f"{lamina} is not built (make lamina)")
    commands = {m for text in SRC.values() for m in re.findall(r'cli_parse\("([\w-]+)"', text)}
    assert {"voids", "void-halos", "halos"} <= commands and len(commands) > 40, commands
    for c in sorted(commands):
        p = subprocess.run([str(lamina), c, "--nope"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert p.returncode == 2 and p.stderr == f"lamina {c}: error: unrecognised option '--nope'\n", (c, p.returncode, p.stderr)


def t_checks_by_name():
    with tempfile.TemporaryDirectory() as tmp:
        suite = Path(tmp) / "suite.py"
        suite.write_text(f"import sys\nsys.path.insert(0, {str(REPO / 'tests')!r})\nfrom _harness import check, check_ok, summary\n"
                         "def t_open():\n    pass\ndef t_open_file():\n    pass\n"
                         "check('t_open', t_open)\ncheck('a file is opened', t_open_file)\ncheck('a file is saved', lambda: None)\n"
                         "check_ok('its bytes', True)\nraise SystemExit(summary())\n", "utf-8")
        for names, code, want in (((), 0, ["t_open", "a file is opened", "a file is saved", "its bytes"]), (("t_open",), 0, ["t_open"]),
                                  (("t_open_file", "Bytes"), 0, ["a file is opened", "its bytes"]), (("a file",), 0, ["a file is opened", "a file is saved"]),
                                  (("t_open", "t_opne"), 1, ["t_open"])):
            p = subprocess.run([sys.executable, str(suite), *names], capture_output=True, text=True)
            ran = re.findall(r"^ +PASS +(.+)$", p.stdout, re.M)
            assert p.returncode == code and ran == want and ("no check here is named 't_opne'" in p.stdout) == bool(code), (names, p.stdout, p.stderr)


if __name__ == "__main__":
    check("each shared step and helper is defined once", t_one_definition)
    check("no large circle of includes", t_include_circles)
    check("a folder of src/analysis includes only folders below it", t_folders)
    check("no function of more than 300 lines of code", t_function_length)
    check("every kind of cancelled work is a lamina::Cancelled; no words are compared", t_one_cancelled)
    check("a wrong option: the same words from every command, exit 2", t_wrong_option)
    check("a suite's checks run alone by name; a name that no check has fails", t_checks_by_name)
    sys.exit(summary())
