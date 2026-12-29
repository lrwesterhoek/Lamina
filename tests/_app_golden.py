"""What the app says: its windows, menus and messages as golden files, tests/golden/app/<suite>.json, one text a line.

A suite with such texts makes one AppGolden and checks them in functions of their own (words.check): keys say where a text is
('Grids tab, fresh'), the lines stand in the order of the screen, and a second state of a screen holds only the lines in which
it differs from the first ('beside'). What reaches a run (commands, settings, numbers) stands in _answers.py's files.

    python3 tests/<suite>.py --write        writes the suite's file again (and runs nothing else of the suite)
    tests/write_app_golden.sh [suite ...]   ... for all of them

Review the diff of a written file: it is the list of what the owner sees changed.

Nothing of the machine may be in a file: the app runs in plain_env() (an empty home folder, a job of 6 GB and 4 cores,
1000 GB of memory and 2000 GB of disk free), and the temporary folder, the repository, the home folder and
Python are written as <TMP>, <REPO>, ~ and <PYTHON>."""
import difflib
import json
import os
import re
import shutil
import site
import subprocess
import sys
from pathlib import Path

import _harness
from _harness import REPO

FOLDER = REPO / "tests" / "golden" / "app"
HOME = "plain_home"
WINDOWS = "the app's texts are checked on Linux and macOS"
# what the app calls the same thing on another system: written as the first of each
SYSTEMS = (("Show in Finder", "Show folder"), ("\u0304", "\u0305"),       # (the bar of ρ̄: src/app/text.h)
           ("See the log.", "Give Lamina Full Disk Access in System Settings > Privacy & Security."))
PROGRAMS = ("DTFE", "PS-DTFE")
# what the programs' own logs say of the machine
LOGS = ((r" \(limited: this job's [^()]*\)", ""),)


class AppGolden:
    def __init__(self, suite, tmp, subs=(), mask=(), alike=(), folder=FOLDER, ending=".json"):
        """subs: more (literal, token) to write; mask: (pattern, token); alike: names that make no other kind of message."""
        self.path = folder / (suite + ending)
        self.suite, self.write, self.tmp = suite, _harness.WRITE, Path(tmp)
        self.want = self.read()
        self.got, self.full, self.skipped, self.alike = {}, {}, False, list(alike)
        lits = [(tmp, "<TMP>"), (os.path.realpath(tmp), "<TMP>"), (REPO, "<REPO>"), (os.path.realpath(REPO), "<REPO>"),
                (sys.executable, "<PYTHON>"), (Path.home(), "~"), (Path(tmp) / HOME, "~"), *subs]
        lits = sorted({(str(a), t) for a, t in lits if len(str(a)) > 1}, key=lambda s: -len(s[0]))
        self.subs = [(re.compile(r"(?<![\w>.-])" + re.escape(a) + r"(?![\w-])"), t) for a, t in lits]
        self.mask = [(re.compile(a), b) for a, b in ((r"<TMP>(?:/[\w ]+)*/plain bin/python3", "<PYTHON>"), *LOGS, *mask)]
        _harness.AT_END.append(self.finish)

    def read(self):
        return json.loads(self.path.read_text("utf-8")) if self.path.is_file() else {}

    def dump(self, out):
        self.path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")

    def check(self, name, fn, windows=WINDOWS, **kw):
        """A check of this file's texts (the only ones that run under --write). windows=None: one that holds more than texts,
        and runs there without them."""
        before = len(_harness.SKIP)
        _harness.check(name, fn, windows=windows, words=True, **kw)
        self.skipped = self.skipped or len(_harness.SKIP) > before

    def norm(self, text):
        for rx, tok in self.subs:
            text = rx.sub(tok, text)
        text = re.sub(r"<TMP>(?:/[\w ]+?)*/" + HOME + r"(?![\w-])", "~", text)       # (plain_env() of a folder in it)
        text = re.sub(r"'(~/[\w./*-]*)'", r"\1", text)            # (quoted for a space in the home folder's own name)
        for names in SYSTEMS:
            for n in names[1:]:
                text = text.replace(n, names[0])
        for rx, tok in self.mask:
            text = rx.sub(tok, text)
        return text

    def say(self, key, seen, beside=None):
        """Hold what the app says under 'key' against the file: a text, a list of texts, or a widget dump
        (src/app/widget_dump.cc); beside: the key of another state of that screen, of which this one says the difference."""
        if sys.platform == "win32":
            return
        lines = [ln for x in ([seen] if isinstance(seen, str) else seen if is_lines(seen) else outline(seen)) for ln in split(self.norm(x))]
        assert key not in self.got, f"two cases share the golden key {key!r}"
        self.full[key] = lines
        if beside is not None:
            lines = [f"as {beside}, but:", *changes(self.full[beside], lines)] if lines != self.full[beside] else [f"as {beside}"]
        self.got[key] = lines
        if self.write:
            return
        want = self.want.get(key)
        assert want is not None, f"{key!r} is not in {self.path.name} ({self.how()})"
        assert lines == want, (f"{key!r} says other words ({self.how()}):\n"
                               + "\n".join(list(difflib.unified_diff(want, lines, self.path.name, "the app", lineterm="", n=1))[:80]))

    def messages(self, key, said, beside=None):
        """Many jobs' messages under one key: each kind once (the first one's numbers), with how often it is said."""
        kinds = {}
        for text in said:
            text = self.norm(text)
            kinds.setdefault(kind_of(text, self.alike), [text, 0])[1] += 1
        self.say(key, [f"{text}   ({n}x)" for text, n in kinds.values()], beside)

    def how(self):
        return f"meant? python3 tests/{self.suite}.py --write, then review its diff"

    def finish(self):
        """At the end of the suite: the file written (--write), or a text in it that nothing says any more reported."""
        left = [k for k in self.want if k not in self.got]
        whole = not self.skipped and not _harness.FAIL and not _harness.ONLY
        if self.write:
            out = {**({} if whole else self.want), **self.got}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.dump(out)
            print(f"        written: {self.path.relative_to(REPO)}, {len(self.got)} texts and screens")
        elif left and whole and self.got:
            _harness.check_ok(f"no text in {self.path.name} that no check says", False, f"{left[:5]}; {self.how()}")


def kind_of(text, alike=()):
    """The text without its numbers, simulations and the names 'alike': what messages of one kind share."""
    for name in alike:
        text = text.replace(name, "#")
    text = re.sub(r"\bTNG\d+[\w-]*|\b(flatsim|empty-sim|nosuch|mysim)\b|\d+(?:[.,]\d+)*", "#", text)
    return re.sub(r"#(,? #)+", "#", text)


def plain_home(tmp):
    """An empty home folder for the suite itself, for the Python that it runs and for the app alike: before anything asks
    for Path.home()."""
    if sys.platform == "win32":
        return
    os.environ.update(PYTHONUSERBASE=site.getuserbase(), MPLCONFIGDIR=_fonts(tmp))
    (Path(tmp) / HOME).mkdir(exist_ok=True)
    os.environ["HOME"] = str(Path(tmp) / HOME)


def _own_home():
    import pwd
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def _fonts(tmp):
    """matplotlib's folder with the lists of fonts that this machine has already: a plot job that makes one says so in its log."""
    folder = Path(tmp) / "plain mpl"
    if not folder.is_dir():
        folder.mkdir(parents=True)
        for f in (f for d in (".matplotlib", ".cache/matplotlib") for f in (_own_home() / d).glob("fontlist-*.json")):
            shutil.copy(f, folder)
    return str(folder)


def plain_env(tmp, pids=(), **more):
    """The environment in which the app says the same on every machine. pids: the DTFE runs of the test's own, which it may see."""
    if sys.platform == "win32":                             # (no texts are checked there)
        return {**os.environ, "QT_QPA_PLATFORM": "offscreen", "LAMINA_REPO": str(REPO), **{k: str(v) for k, v in more.items()}}
    d = _plain_bin(tmp, pids)
    (Path(tmp) / HOME).mkdir(exist_ok=True)
    own = os.environ.get("HOME", "") != str(_own_home())     # (the suite has set one of its own)
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "HOME": os.environ["HOME"] if own else str(Path(tmp) / HOME),
           "PYTHONUSERBASE": site.getuserbase(), "MPLCONFIGDIR": _fonts(tmp),
           "LAMINA_GPU": "0", "LAMINA_FREE_GB": "1000", "LAMINA_FREE_DISK_GB": "2000", "LAMINA_REPO": str(plain_repo(tmp)),
           "TZ": "UTC", "SLURM_JOB_ID": "1", "SLURM_MEM_PER_NODE": "6144", "SLURM_CPUS_ON_NODE": "4",
           "LAMINA_CGROUP_ROOT": "/nonexistent-lamina-cgroups", "LAMINA_PROC_SELF_CGROUP": os.devnull,
           "PATH": f"{d}{os.pathsep}{os.environ['PATH']}", "PYTHON": str(d / "python3")}
    for k in ("LAMINA_DATA_ROOT", "LAMINA_MEM_BUDGET_GB", "OMP_NUM_THREADS", "TNG_API_KEY"):
        env.pop(k, None)
    return {**env, **{k: str(v) for k, v in more.items()}}


def draw_figure(tmp, folder, out, **env):
    """A saved figure's folder drawn by the app into 'out': what it says of it."""
    app = os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app"
    p = subprocess.run([str(app), "--draw-figure", str(folder), str(out)], capture_output=True, text=True, timeout=300, env=plain_env(tmp, **env))
    assert p.stdout, p.stderr[-2000:]
    said = json.loads(p.stdout)
    assert said["status"] == "written", said
    return said


def only_programs(tmp, pids):
    """The PATH on which pgrep finds these of DTFE's programs only."""
    if sys.platform == "win32":
        return os.environ["PATH"]
    return f"{_plain_bin(tmp, pids)}{os.pathsep}{os.environ['PATH']}"


def _plain_bin(tmp, pids):
    """A folder with a pgrep that finds no run of the machine's own (as _harness.hide_dtfe_runs, for the app alone) and
    this Python as python3, which the app then calls by that name, and a wget."""
    mine = "||".join(f"$1=={p}" for p in pids)
    pgrep = f"'{shutil.which('pgrep')}' \"$@\" | awk '{mine}'" if pids else "exit 1"
    d = Path(tmp) / "plain bin"
    d.mkdir(parents=True, exist_ok=True)
    for name, line in (("pgrep", pgrep), ("wget", "exit 0"), ("python3", f"exec '{sys.executable}' \"$@\"")):
        (d / name).write_text(f"#!/bin/sh\n{line}\n")
        (d / name).chmod(0o755)
    return d


def plain_repo(tmp, tbb=False):
    """This repository: links to all of it but the object folders, every program there; tbb: built with it."""
    repo = REPO if sys.platform == "win32" else Path(tmp) / ("tbb repo" if tbb else "plain repo")
    if repo.is_dir():
        return repo
    repo.mkdir(parents=True)
    for p in sorted(REPO.iterdir()):
        if not re.fullmatch(r"o(_\w+)?|(PS-)?DTFE.*|\.git", p.name):
            (repo / p.name).symlink_to(p)
    for name in PROGRAMS:
        obj = repo / ("o_ps" if name == "PS-DTFE" else "o")
        for tail, sub in (("", ""), ("-double", "_d"), ("-2d", "_2d"), ("-2d-double", "_2d_d")):
            if (REPO / name).is_file():
                (repo / (name + tail)).symlink_to(REPO / name)
            else:
                (repo / (name + tail)).touch()
            Path(str(obj) + sub).mkdir()
            if tbb:
                Path(str(obj) + sub, ".tbb_1").touch()
    return repo


# ---------------------------------------------------------------------------------------------------- a screen as lines
def is_lines(seen):
    return isinstance(seen, (list, tuple)) and all(isinstance(x, str) for x in seen)


def split(text):
    """A text of several lines: '  | ' before each after the first."""
    first, *more = text.split("\n")
    return [first, *(re.match(" *", first)[0] + "  | " + x for x in more)]


def changes(a, b):
    """The lines of b that are not a's and the other way round, each run of them under the row and group it is in."""
    out, last = [], None
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        at = where(b, j0) if j1 > j0 else where(a, i0)
        if at and at != last:
            out.append("@ " + at)
        last = at
        out += ["- " + x for x in a[i0:i1]] + ["+ " + x for x in b[j0:j1]]
    return out


def where(lines, i):
    """The lines that line i stands under: 'group Grids to plot > row Estimator'."""
    depth = lambda s: len(s) - len(s.lstrip(" "))                                             # noqa: E731
    up, d = [], depth(lines[i]) if i < len(lines) else 0
    for x in reversed(lines[:i]):
        if depth(x) < d:
            up.append(x.strip())
            d = depth(x)
    return " > ".join(reversed(up))


def outline(o):
    """A widget dump as lines, a level of indentation for what is inside: 'group Output', 'row Folder', '[x] Contours',
    '(o) PS-DTFE', 'button Run (grey)', then its 'tip: ' and 'more: ' (What's This)."""
    out = []
    _lines({**o, "hidden": False} if isinstance(o, dict) else o, 0, True, out)          # (a window that is not shown itself)
    return out


def _lines(o, d, on, out):
    if o is None:
        return
    if isinstance(o, list):
        for x in o:
            _lines(x, d, on, out)
        return
    pad = "  " * d
    if "kind" not in o:
        if "item" in o:
            _lines(o["item"], d, on, out)
        elif "layout" in o:
            _lines(o["layout"], d, on, out)
        else:                                                 # a form's row
            lab = o.get("label")
            text = (lab or {}).get("text", "") if (lab or {}).get("kind") == "label" else ""
            out.append(f"{pad}row {text}".rstrip() + ("" if o.get("visible", True) else "  (hidden)"))
            if lab:
                _tips(lab, d + 1, out)
                if not text:
                    _lines(lab, d + 1, on, out)
            field = o.get("field")
            if lab and field and field.get("kind") == "widget" and field["tip"] == lab["tip"]:
                field = {**field, "tip": ""}                  # (said once)
            _lines(field, d + 1, on, out)
            if o.get("span") != o.get("field"):
                _lines(o.get("span"), d + 1, on, out)
        return
    kind, enabled = o["kind"], o.get("enabled", True)
    state = ("  (hidden)" if o.get("hidden") else "") + ("  (grey)" if on and not enabled else "")
    tick = lambda box: ("[x]" if box else "[ ]")                                               # noqa: E731
    head, below = None, []
    if kind == "group":
        head = (f"group {o['title']}" + (f" {tick(o['checked'])}" if "checked" in o else "")).rstrip()
    elif kind in ("check", "radio"):
        head = (tick(o["checked"]) if kind == "check" else "(o)" if o["checked"] else "( )") + " " + o["text"]
    elif kind in ("button", "tool"):
        head = "button " + (o["text"] or ("(arrow)" if "arrow" in o else "")) + ("  (down)" if o.get("checked") else "")
        below = ["  - " + x for x in o.get("menu", ())]
    elif kind == "slider":
        head = "slider"
    elif kind == "label":
        head = "text " + o["text"]
    elif kind == "edit":
        head = ("field " + o["text"]).rstrip()
        below = ["  hint: " + o["placeholder"]] if o["placeholder"] else []
    elif kind == "combo":
        head = "list " + o["text"]
        for text, data, tip in o["items"]:
            below.append(f"  - {text}" + (f"  = {data}" if isinstance(data, (str, int, float)) and str(data) not in ("", text) else ""))
            below += ["      tip: " + tip] if tip else []
    elif kind in ("int", "double"):
        lo, hi = o["range"][:2]
        shown = o["special"] if o["special"] and o["value"] == lo else f"{o['value']:g}{o['suffix']}"
        head = f"number {shown}  ({lo:g} to {hi:g})"
    elif kind == "list":
        head = "list"
        for it in o["items"]:
            box = tick(it["check"]) + " " if "check" in it else ""
            below.append(f"  - {box}{it['text']}" + ("" if it.get("enabled", True) else "  (grey)"))
            below += ["      tip: " + it["tip"]] if it.get("tip") else []
    elif kind == "table":
        head = "table " + " | ".join(o["head"])
        for r in o["rows"]:
            below.append("  - " + " | ".join("" if c is None else (tick(c["check"]) + " " if "check" in c else "") + c["text"] for c in r))
            below += ["      tip: " + c["tip"] for c in r if c and c.get("tip")]
    elif kind == "text":
        head = "lines"
        below = ["  | " + x for x in o["text"].splitlines()]
    elif kind == "tabbar":
        head = "tabs"
        for k, (text, tip) in enumerate(o["tabs"]):
            below.append(f"  - {text}" + ("  (shown)" if k == o["current"] else ""))
            below += ["      tip: " + tip] if tip else []
    if head is not None:
        out.append(pad + head + state)
        _tips(o, d + 1, out)
        out += [pad + x for x in below]
        d += 1
    inside = on and enabled
    if kind in ("tabs", "stack"):
        for k, p in enumerate(o["pages"]):
            out.append(f"{pad}page {p['text'] if kind == 'tabs' else k + 1}" + ("  (shown)" if k == o["current"] else ""))
            if p.get("tip") and kind == "tabs":
                out.append(f"{pad}  tip: {p['tip']}")
            _lines({**(p["page"] if kind == "tabs" else p), "hidden": False}, d + 1, inside, out)
        _lines(o.get("corner"), d, inside, out)
    elif kind == "scroll":
        _lines(o.get("inner"), d, inside, out)
    elif "layout" in o:
        if head is None and state:                            # (a plain box says it for all that it holds)
            out.append(pad + "box" + state)
            d += 1
        if head is None:
            _tips(o, d, out)
        _lines(o["layout"], d, inside, out)


def _tips(o, d, out):
    for key, name in (("tip", "tip"), ("whats", "more")):
        if o.get(key):
            out.append("  " * d + f"{name}: {o[key]}")
