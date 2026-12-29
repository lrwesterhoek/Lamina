#!/usr/bin/env python3
"""The app's own words: no typed number of time, speed, memory or disk (NUMBERS: '64 GB', 'a minute', '20 times faster'; the
app works such a number out for the settings at hand, or leaves it out) and one name for each thing (NAMES).

Read are the string literals of the sources the app's texts come from (SOURCES; adjacent ones joined, comments left out),
the texts of figure_sets.json, and what the owner sees in the golden files (tests/golden/app/*.json): there only words that
no literal of SOURCES has (they come from elsewhere: a program's help), and a number only if a source has it typed.
ALLOWED is what is right as it is, with the reason; anything else fails.

    python3 tests/app_words_check.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGURES = "src/analysis/jobs/figure_sets.json"
SOURCES = ("src/app/*.cc", "src/app/*.h", "src/app/drive/*.cc", *(f"src/analysis/{f}" for f in (
    "jobs/job*.cc", "jobs/job*.h", "jobs/sim_jobs.cc", "jobs/launcher_text.cc", "runs/runlog.cc", "runs/machine.cc", "runs/run_layout.cc",
    "base/disk_speed.cc", *(f"explore/{e}" for e in (
        "explore_*.cc", "explore_*.h", "coarse_preview.cc", "cube_*.cc", "derivative_planes.cc", "grid_planes.cc", "grid_reads.cc",
        "gauss3d.cc", "running_loads.cc", "smoothed_cube.cc", "vector_field.cc", "whole_loads.cc", "work_turns.cc", "volume3d.cc", "presets3d.cc", "caustic_skeleton.cc")))))
PROGRAMS = ("src/**/*.cc", "src/**/*.h", "src/*.cpp")      # (where else a typed number in a golden file can come from)

N = r"(?<![\w.,^/%-])~?\d[\d.,]*(?:\s?(?:-|–|to|or)\s?\d[\d.,]*)?"
LONG = r"minutes?|hours?|days?|weeks?|seconds|second(?=\s*(?:$|[),.;:]|(?:a|per|or|at|for|after)\s))"
SOME = r"an?|the|one|two|three|few|several|some|many|half|tens of|hundreds of|for|within|takes?|in|every"
NUMBERS = [re.compile(p) for p in (
    N + r"\s?(?:[kKMGTP]i?B|bytes?)\b(?:/s\b)?",
    N + rf"[\s-]?(?:ms|s|sec|min|h|{LONG})\b",
    rf"\b(?:{SOME})\s(?:[kMGTP]B|{LONG})\b",
    rf"(?:{N}\s?(?:times|[x×])|\b(?:twice|half|(?:two|three|four|ten|several|many) times))(?:\s(?:as|the|more|less))?"
    r"\s(?:fast|slow|long|memory|time|room|disk|big|much)\w*",
)]
NAMES = {name: re.compile(p) for name, p in {               # the name of the thing: what it is not called
    "Data folder": r"(?i:\bdata (?:root|director(?:y|ies))\b)",
    "Scratch folder": r"(?i:\bscratch (?:director(?:y|ies)|dis[kc]s?)\b)",
    "Own file": r"(?i:\bcustom[- ](?:snapshots?|tab|file)\b)",
    "Output": r"(?i:\bsets? of grids\b)",
    "Tessellation, tessellation folder": r"(?i:\btriangulat\w*|\btessellation caches?\b)",
    "Hi-res slice, in pixels": r"(?i:\bimage planes?\b|\bsample points\b)|\bM points\b",
    "Point values": r"(?i:\bpoint (?:zooms?|evaluations?)\b)",
    "Exact cell averages": r"(?i:\bexact (?:zooms?|deposits?)\b)",
    "PS-DTFE, standard DTFE, the program": r"(?i:\bphase[- ]space\b|\bbinar(?:y|ies)\b)",
    "Box set": r"(?i:\bsets? of boxes\b)",
    "Smoothing, in Mpc": r"σ|(?i:\bsmoothed as\b|\bproduction\b)",
    "Out of date": r"(?i:\bstale\b|\boutdated\b)",
    "Open in Explore": r"(?i:\bshow in explore\b)",
    "Save image…": r"(?i:\bsave (?:the )?(?:figure|map|grid)\b)",
    "Lamina": r"(?i:\blauncher\b)|\bGUI\b",
    "Halos": r"(?i:\bhaloes\b)",
    "Exact, Sampled": r"\bFast\b(?!-)",
    "this computer": r"(?i:\bmachines?\b)",
    "why there is no such picture: needs a whole periodic box, the box's size, PS-DTFE's streams, an output":
        r"needs (?:a|the) whole (?:cubic )?box\b|\bneeds the box size\b|\bneeds the (?:stream count|number of streams)\b|\bno stream counts?\b|^no output$",
}.items()}
ALLOWED = {re.compile(p): why for p, why in {
    r"^lamina-app: .*": "the messages of the app's test drivers, on a terminal",
    r"under 0\.1 s|^0\.0 s$|< 0\.1 GB": "the least that a worked out time or size says",
    r"[Tt]wice the memory": "float64 beside float32: a ratio, the same on every computer",
    r"Gadget(?: HDF5)?(?: or|,)?(?: Gadget)? binary|binary file": "the format of a file",
    r"PS-DTFE \(phase space\)|(?:Halos|Wall) in phase space": "what PS stands for, and phase space itself as a figure's subject",
    r"[Ss]ample points (?:file|per pixel)|(?:take no|outputs need) sample points": "points of a file of one's own, or in a pixel",
    r"Gaussian σ|σ8|\(σ\)|σ: the smoothing length|dispersion σ": "the width of a Gaussian, σ8, a number of standard deviations, a field",
    r"^(?:no data root|no data folder|data root not found| sample points from ')$": "words that a program's log is searched for",
    r"[Mm]achine use": "the name of a setting",
    r"^exact zoom$": "the name its times are kept under, in the file of the runs' times",
}.items()}

# ------------------------------------------------------------------------------------------------------ the texts
TOKEN = re.compile(r"""(?P<skip>//[^\n]*|/\*.*?\*/|\s+)|R"(?P<d>[^()\\ ]*)\((?P<raw>.*?)\)(?P=d)"|"(?P<lit>(?:\\.|[^"\\\n])*)"|"""
                   r"""'(?:\\.|[^'\\])+'|[^"'/\s]+|.""", re.S)


def unescape(s):
    def one(m):
        e = m[1]
        return chr(int(e[1:], 16)) if e[0] == "x" else chr(int(e, 8)) if e[0] in "01234567" else {"n": "\n", "t": "\t"}.get(e, e)
    b = re.sub(r"\\(x[0-9A-Fa-f]{1,2}|[0-7]{1,3}|.)", one, s.encode().decode("latin-1"), flags=re.S)
    return b.encode("latin-1", "replace").decode("utf-8", "replace")


def literals(code):
    """[(line, text)] of the string literals of a C++ source, adjacent ones as one."""
    code = re.sub(r"^[ \t]*#[ \t]*include.*$", "", code, flags=re.M)
    out, open_ = [], False
    for m in TOKEN.finditer(code):
        if m["skip"] is not None:
            continue
        text = m["raw"] if m["raw"] is not None else unescape(m["lit"]) if m["lit"] is not None else None
        if text is not None and open_:
            out[-1][1] += text
        elif text is not None:
            out.append([code.count("\n", 0, m.start()) + 1, text])
        open_ = text is not None
    return [(ln, text) for ln, text in out]


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, (list, dict)):
        for y in x.values() if isinstance(x, dict) else x:
            yield from strings(y)


def is_text(s):
    """Words for a reader: not a key, a flag or a format."""
    return bool(re.search(r"[^\W\d_]\S* \S*[^\W\d_]|^[A-Z][a-z]|…", s))


def names_text(s):
    """The text without what is typed as it is: options, paths, file names, variables."""
    return re.sub(r"(?<!\w)--[\w-]+|\S*[/_=]\S*|\S+\.(?:py|sh|cc|json)\b", " ", s)


def hits(text):
    """[(words, the rule, the words around them)] of the typed numbers and the forbidden names in one text."""
    def of(s, rules):
        spans = [m.span() for p in ALLOWED for m in p.finditer(s)]
        for rule, p in rules:
            for m in p.finditer(s):
                if not any(a <= m.start() and m.end() <= b for a, b in spans):
                    around = re.search(r"(?:\S+ ){0,2}\S*$", s[:m.start()])[0] + m[0] + re.match(r"\S*(?: \S+)?", s[m.end():])[0]
                    yield m[0], rule, around
    text = re.sub(r"\s+", " ", text)
    return [*of(text, [("a typed number", p) for p in NUMBERS]),
            *(of(names_text(text), [(f"it is called {n}", p) for n, p in NAMES.items()]) if is_text(text) else [])]


def files(patterns):
    return sorted({p for g in patterns for p in ROOT.glob(g)})


def golden_lines():
    for p in files(["tests/golden/app/*.json"]):
        for where, seen in json.loads(p.read_text(encoding="utf-8")).items():
            text = seen if isinstance(seen, str) else "\n".join(seen)
            for line in re.sub(r"\n *\| ", " ", text).split("\n"):
                if not re.match(r"[-+> ]*log: ", line):              # (a program's log)
                    yield str(p.relative_to(ROOT)), where, line


def found():
    """{(file, words): [where, the rule, the words around them]} of every text."""
    out = {}
    for p in files(SOURCES):
        for line, text in literals(p.read_text(encoding="utf-8")):
            for words, rule, around in hits(text):
                out.setdefault((str(p.relative_to(ROOT)), words), [line, rule, around])
    for text in strings(json.loads((ROOT / FIGURES).read_text(encoding="utf-8"))):
        for words, rule, around in hits(text):
            out.setdefault((FIGURES, words), ["", rule, around])
    in_sources = {words for _, words in out}
    typed = None
    for file, where, line in golden_lines():
        for words, rule, around in hits(line):
            if words in in_sources:
                continue
            if rule == "a typed number":
                if typed is None:
                    typed = "\n".join(re.sub(r"\s+", " ", t) for p in files(PROGRAMS)
                                      for _, t in literals(p.read_text(encoding="utf-8", errors="replace")))
                if around not in typed:
                    continue
            out.setdefault((file, words), [where, rule, around])
    return out


# ------------------------------------------------------------------------------------------------------ the checks
def self_check():
    """The reader and the rules on a source with known faults."""
    code = r'''
#include "64 GB.h"
// "a comment of 12 GB"
const char* k = "data_root"; /* "3 hours" */ char q = '"';
label("Takes 5" " min on this" /* why */ " machine", R"(the "launcher" waits)", "σ \xE2\x80\xA6 a\tb", " minutes ago", "stale");
tip("about " + gb + " GB free", "takes about a minute", "a second run", "20 times faster, 1 s per GB", "The Data root");
'''
    got = [t for _, t in literals(code)]
    want = ["data_root", "Takes 5 min on this machine", 'the "launcher" waits', "σ … a\tb", " minutes ago", "stale", "about ",
            " GB free", "takes about a minute", "a second run", "20 times faster, 1 s per GB", "The Data root"]
    assert got == want, [x for x in zip(got, want) if x[0] != x[1]]
    said = [w for t in got for w, _, _ in hits(t)]
    assert said == ["5 min", "machine", "launcher", "σ", "a minute", "1 s", "20 times faster", "Data root"], said
    for s in ("Double takes twice the memory", "lamina-app: not drawn within 2 minutes", "4096³ grid, 10 cells, 25 Mpc", "Machine use",
              "the second-most mass", "--data-root /data/root", "launcher", "Make Fast-Read Copies"):
        assert not hits(s), (s, hits(s))


def main():
    self_check()
    wrong = found()
    for (file, words), (where, rule, around) in sorted(wrong.items()):
        print(f"   FAIL  {file}:{where}: '{words}' ({rule}): … {around} …")
    print(f"   {'PASS' if not wrong else 'FAIL'}  the app's words: no typed number, one name for each thing"
          + (f" ({len(wrong)} places)" if wrong else ""))
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
