#!/usr/bin/env python3
"""The steps that several analysis commands share stand once in src/analysis:
  * one definition each of the voids' sample, the halo tables' searches and bins, the statistics of a sample (median,
    16/84% band, bootstrap, histogram) and the small text and file helpers; a copy in a tool's own file fails here;
  * what stops cancelled work is one kind of exception (lamina::Cancelled), told by its type and never by its words;
  * a wrong option reads the same from every command that takes the shared parser: 'lamina <command>: error: ...', exit 2.
Usage:  python3 tests/py_shared_helpers_test.py      (exit 0 = pass; needs ./lamina or $LAMINA_BIN)"""

import os
import re
import subprocess
import sys
from pathlib import Path

from _harness import REPO, Skip, check, summary

SRC = {p: p.read_text(encoding="utf-8") for p in sorted((REPO / "src" / "analysis").iterdir()) if p.suffix in (".cc", ".h")}
# a helper's name -> the names a copy of it goes by
ONCE = {"void_sample": "distinct_mask|followed_rows", "distinct_rows": "", "void_spheres": "", "nearest_voids": "",
        "snap_number": "", "increasing": "", "open_bin": "mass_bin", "mass_decades": "", "even_edges": "linspace",
        "finite_median": "", "band": "", "bootstrap": "", "histogram": "abundance_histogram", "histogram_share": "",
        "fmt_g": "gfmt|g10|g_format", "joined": "", "name_of": "path_name", "is_file": "", "is_dir": "", "is_program": "",
        "list_dir": "", "expand_user": "expanduser|expand"}
# functions of such a name that do something else: numpy's linspace to its last bit, a tent about a drawn level
OTHERS = {"even_edges": "explore_flow.cc", "band": "volume3d.cc"}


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


if __name__ == "__main__":
    check("each shared step and helper is defined once", t_one_definition)
    check("every kind of cancelled work is a lamina::Cancelled; no words are compared", t_one_cancelled)
    check("a wrong option: the same words from every command, exit 2", t_wrong_option)
    sys.exit(summary())
