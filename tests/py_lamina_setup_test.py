"""The app's Settings window and the steps of its first start (src/app/setup_dialog.cc, src/analysis/jobs_setup.cc). The
steps against the launcher's (tests/reference/gui/setup_wizard.py SetupDialog): the build commands, the cache-move command,
the API key saved or not, the demo job and the analysis Python. Each page as the owner sees it is in
tests/golden/app/py_lamina_setup_test.json (_app_golden.py).
HOME is a temp folder for both (the API key file, ~/Lamina, ~/DTFE-data), so nothing of the user's is read or
written; the programs are the repository's own builds.
Usage:  python3 tests/py_lamina_setup_test.py      (exit 0 = pass; needs ./lamina-app)"""
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

from _app_golden import AppGolden, outline, plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_setup_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
HOME = TMP / "home"
HOME.mkdir(exist_ok=True)
os.environ.pop("LAMINA_DATA_ROOT", None)
os.environ.pop("TNG_API_KEY", None)
os.environ["HOME"] = str(HOME)                           # before runspec reads Path.home()
os.environ["USERPROFILE"] = str(HOME)     # (Windows: Path.home() reads this, not HOME)
os.environ["XDG_CONFIG_HOME"] = str(HOME / ".config")    # the cache setting: none (never the user's)
os.environ["XDG_CACHE_HOME"] = str(HOME / ".cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "cache")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import _job_reports  # noqa: E402
import _reference_patches  # noqa: E402
import runspec as rs  # noqa: E402

KEY = HOME / ".tng_api_key"


def old_folder(case):
    """~/DTFE-data, the folder an earlier version proposed: there in the case that names it alone."""
    old = HOME / "DTFE-data"
    old.mkdir(exist_ok=True)
    if case.get("home") != old.name:
        old.rmdir()


def python_side(qa, case):
    import setup_wizard as SW
    from dtfelib import config
    _reference_patches.apply_setup(SW)
    old_folder(case)
    KEY.unlink(missing_ok=True)
    if case.get("cache") is not None:
        config.CACHE_DIR = Path(case["cache"])
    dlg = SW.SetupDialog(None, case.get("data_root", ""))
    key = case.get("key")
    for p in case.get("pages", []):
        if key is not None and dlg.pages.currentIndex() == 2 and p == 3 and key.strip():
            SW.save_api_key(key)                          # (the app's Next saves a key typed in; the launcher has a button)
        dlg._go(p - dlg.pages.currentIndex())
    offer = config.icloud_cache_offer()
    out = {"build": [SW.build_command(), SW.build_command(double=True), SW.build_command(dim=2)],
           "cache_move": SW.cache_move_command("~/caches"),
           "demo": rs.demo_spec().to_dict(), "python": rs.PYTHON,
           "offer": None if offer is None else str(offer), "data_root": dlg.data_root()}
    dlg.deleteLater()
    qa.processEvents()
    config.CACHE_DIR = Path(os.environ["LAMINA_ANALYSIS_CACHE"])
    return out, key_state()


def app_side(case, env=None):
    KEY.unlink(missing_ok=True)
    old_folder(case)
    req = TMP / "setup.json"
    req.write_text(json.dumps(case))
    env = dict(env or {**os.environ, "LAMINA_REPO": str(REPO), "PYTHON": rs.PYTHON})
    if case.get("cache") is not None:
        env["LAMINA_ANALYSIS_CACHE"] = case["cache"]
    if sys.platform == "win32":   # how each program's '--version' ended (the programs page, Windows CI)
        env["LAMINA_DEBUG_CAPTURE"] = "1"
    pr = subprocess.run([str(APP), "--dump-setup", str(req)], capture_output=True, text=True, timeout=300, env=env)
    assert pr.returncode == 0, pr.stderr[-800:]
    if sys.platform == "win32":
        seen = [l for l in pr.stderr.splitlines() if l.startswith("run_capture:")]
        for l in sorted(set(seen)):
            print(f"        {l}")
    return json.loads(pr.stdout), key_state()


def key_state():
    if not KEY.exists():
        return None
    return KEY.read_text(), oct(stat.S_IMODE(KEY.stat().st_mode))


def make_root(name, sims):
    root = TMP / name
    for s in sims:
        d = root / s.split("-")[0] / s / "snapdir_099"
        d.mkdir(parents=True, exist_ok=True)
        (d / "combined_099.hdf5").write_bytes(b"")
    root.mkdir(exist_ok=True)
    return str(root)


def cases():
    one = make_root("root1", ["TNG100-3-Dark"])
    many = make_root("root7", [f"TNG{n}-{k}-Dark" for n in (50, 100, 300) for k in (1, 2, 3)][:7])
    empty = make_root("root0", [])
    return [
        {"name": "a data folder with one simulation, every page", "data_root": one, "pages": [0, 1, 2, 3]},
        {"name": "seven simulations (the list cut at five)", "data_root": many, "pages": [0]},
        {"name": "an empty folder", "data_root": empty, "pages": [0, 3, 2]},
        {"name": "no data folder (the default ~/Lamina, not there yet)", "data_root": "", "pages": [0, 1]},
        {"name": "no data folder, an earlier version's ~/DTFE-data there", "data_root": "", "pages": [0], "home": "DTFE-data"},
        {"name": "a configured folder that is gone", "data_root": str(TMP / "unplugged"), "pages": [0]},
        {"name": "a key saved by Next (spaces stripped, 0600)", "data_root": one, "pages": [2, 3, 2], "key": "  abc123XYZ \n"},
        {"name": "an empty key: none saved", "data_root": one, "pages": [2, 3, 2], "key": "   "},
        # the caches in the repository: the iCloud offer shows on a Mac whose checkout is in iCloud Drive
        {"name": "the caches inside the repository", "data_root": one, "pages": [0],
         "cache": str(REPO / "python" / "cache")},
    ]


def t_setup(qa):
    bad = []
    for case in cases():
        there = Path(os.environ["HOME"]) / case.get("home", "")
        there.mkdir(exist_ok=True)
        (py, py_key), (cc, cc_key) = python_side(qa, case), app_side(case)
        if "home" in case:
            there.rmdir()
            assert cc["data_root"] == str(there), cc["data_root"]
        assert cc.pop("pressed") == []
        cc.pop("pages")
        diff = _job_reports.settings_differ({"custom": cc.pop("demo")}, {"custom": py.pop("demo")})
        if diff or cc != py or py_key != cc_key:
            bad.append((case["name"], diff, cc, py, py_key, cc_key))
    assert not bad, json.dumps(bad, indent=1, default=str)[:4000]
    return f"{len(cases())} cases"


def t_setup_words():
    env = plain_env(TMP)
    first = None
    for case in cases():
        pages = app_side(case, env)[0]["pages"]
        for k, (at, page) in enumerate(zip(case["pages"], pages)):
            key = f"{case['name']}: page {at + 1}" + (" again" if at in case["pages"][:k] else "")
            words.say(key, page, beside=first)
            first = first or key


def t_key_not_saved():
    """A key that cannot be saved: Next stays on its page, which says why."""
    KEY.unlink(missing_ok=True)
    KEY.mkdir()
    try:
        r = subprocess.run([str(APP), "--dump-setup", "/dev/stdin"], input=json.dumps({"pages": [2, 3], "key": "abc"}),
                           capture_output=True, text=True, timeout=300, env=plain_env(TMP))
    finally:
        KEY.rmdir()
    before, after = json.loads(r.stdout)["pages"]
    stack = next(w for w in after["layout"] if w.get("kind") == "stack")
    assert stack["current"] == 2 and '"abc"' in json.dumps(stack["pages"][2]), stack["pages"][2]
    words.say("a key that cannot be saved: before Next", before)
    words.say("a key that cannot be saved: after it", after, beside="a key that cannot be saved: before Next")


def t_settings():
    """The Settings window: its pages; Cancel changes nothing; OK makes the folders that are new, saves the key and moves the
    caches; a folder it cannot use, or a move that fails, keeps it open and says why; Run the demo is OK and the demo."""
    root, there = make_root("root1", ["TNG100-3-Dark"]), TMP / "folders"
    there.mkdir(exist_ok=True)
    (there / "a file").write_text("")
    moved, bin_ = there / "moved", there / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "python").write_text(f"#!/bin/sh\necho \"$*\" > '{moved}'\ncase \"$*\" in *full*) echo '!! no room'; exit 1;; esac\n")
    (bin_ / "python").chmod(0o755)

    def ask(env=None, **req):
        KEY.unlink(missing_ok=True)
        moved.unlink(missing_ok=True)
        plain = {k: v for k, v in plain_env(TMP).items() if k != "LAMINA_ANALYSIS_CACHE"}
        r = subprocess.run([str(APP), "--dump-setup", "/dev/stdin"], input=json.dumps({"first": False, "data_root": root, **req}),
                           capture_output=True, text=True, timeout=300, env={**plain, "PYTHON": str(bin_ / "python"), **(env or {})})
        assert r.returncode == 0, (req, r.stderr[-500:])
        return json.loads(r.stdout)

    now = {"scratch": str(there / "gone"), "tessellation": "", "figures": "", "monofonic": "", "notify": False}
    got = ask(settings=now, pages=[0, 1, 2], env=plain_env(TMP))
    for name, page in zip(("Folders", "Programs", "TNG key"), got["pages"]):
        words.say(f"Settings: {name}", page, beside=None if name == "Folders" else "Settings: Folders")
    first = ask(data_root="", pages=[0], env=plain_env(TMP))
    words.say("Settings: Folders with nothing chosen", first["pages"][0], beside="Settings: Folders")
    many = ["TNG100-1-Dark", "TNG300-3-Dark", "TNG50-4-Dark"]
    for name, sims, count in (("root3", many, "3 simulations"), ("root none", [], "no simulations")):
        page = "\n".join(outline(ask(data_root=make_root(name, sims), pages=[0], env=plain_env(TMP))["pages"][0]))
        assert f"text {count} · " in page and all(s in page.split(count)[1].split("Scratch folder")[0] for s in sims), page[:600]

    new = {"scratch_folder": str(there / "s"), "tessellation_folder": str(there / "t"), "figures_folder": str(there / "f"),
           "monofonic": "/opt/monofonIC", "notify": True}
    want = {"scratch": new["scratch_folder"], "tessellation": new["tessellation_folder"], "figures": new["figures_folder"],
            "monofonic": "/opt/monofonIC", "notify": True}
    got = ask(settings=now, set=new, press="skip")
    assert not got["ok"] and not got["open"] and not (there / "s").exists(), got
    got = ask(settings=now, set={**new, "data_folder": str(there / "d")}, press="next")
    assert got["ok"] and not got["demo"] and got["settings"] == want and got["data_root"] == str(there / "d"), got
    assert all((there / d).is_dir() for d in "dstf") and not moved.exists(), sorted(there.iterdir())
    got = ask(settings=now, press="demo")            # (a folder that is gone and was not changed stops nothing)
    assert got["ok"] and got["demo"] and got["settings"] == now and not (there / "gone").exists(), got
    for field, value in (("scratch_folder", there / "a file"), ("data_folder", there / "a file" / "x"),
                         ("tessellation_folder", there / "Mobile Documents" / "t")):
        got = ask(settings=now, set={field: str(value)}, press="next")
        assert got["open"] and got["page"] == 0 and got["said"], got
        words.say(f"Settings: a {field.replace('_', ' ')} it cannot use", got["said"])
    got = ask(set={"cache_folder": str(there / "c")}, press="next")
    assert got["ok"] and str(there / "c") in moved.read_text(), got
    got = ask(set={"cache_folder": str(there / "full")}, press="demo")
    assert got["open"] and not got["demo"], got
    words.say("Settings: the caches cannot be moved", got["said"])


def t_busy():
    """While the programs are built or the caches move: Finish, Skip and closing the window off, and what goes on beside
    Finish; the build's own button stops it; the dialog gone during a build takes make and its compilers along, and one gone
    during a move waits for it."""
    repo = TMP / "Mobile Documents" / "com~apple~CloudDocs" / "repo"          # (in iCloud Drive: the caches' row is offered)
    bin_, kid, moved = TMP / "bin", TMP / "compiler", TMP / "moved"
    for d in (repo / "python", repo / "caches", bin_):
        d.mkdir(parents=True, exist_ok=True)
    (repo / "Makefile").write_text("")
    for name, text in (("make", f"sleep 60 &\necho $! >> '{kid}'\necho compiling $(grep -c . '{kid}')\nwait\n"),
                       ("python", f"[ \"$2\" = cache ] || exit 1\necho copying\nsleep 1\ntouch '{moved}'\n")):
        (bin_ / name).write_text("#!/bin/sh\n" + text)
        (bin_ / name).chmod(0o755)
    build, stop, again = [1, "build", "compiling 1"], [1, "build", "Stopped"], [1, "build", "compiling 2"]
    move = [0, "move_caches", "Moving"]
    off, on = [False, False, True], [True, True, False]             # Skip, Finish, the dialog stays open when closed
    for what, press, want in (("a build", [build, stop, again], [off, on, off]), ("a move of the caches", [move], [off])):
        r = subprocess.run([str(APP), "--dump-setup", "/dev/stdin"], input=json.dumps({"press": press}), capture_output=True,
                           text=True, timeout=300, env={**os.environ, "LAMINA_REPO": str(repo), "PYTHON": str(bin_ / "python"),
                                                        "LAMINA_ANALYSIS_CACHE": str(repo / "caches"),
                                                        "PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}"})
        assert r.returncode == 0, (what, r.returncode, r.stderr[-500:])
        got = json.loads(r.stdout)["pressed"]
        assert [[g[0], g[1], g[4]] for g in got] == want, (what, got)
        words.say(f"Setup during {what}", [f"{g[2]}: {g[3]}" for g in got])
    pids = kid.read_text().split()
    left = [p for p in pids if subprocess.run(["ps", "-o", "stat=", "-p", p], capture_output=True, text=True).stdout.strip()[:1] not in ("", "Z")]
    assert len(pids) == 2 and not left, f"still compiling: {left} of {pids}"
    assert moved.exists(), "the move of the caches was cut off"


def t_older():
    """A program made before a file it is compiled from says so (the files its objects' .d files list), others do not."""
    repo = TMP / "older"
    for d in ("src", "o", "o_ps", "o_lamina"):
        (repo / d).mkdir(parents=True, exist_ok=True)
    (repo / "o" / "a.d").write_text("o/a.o: src/a.cc \\\n src/new.h /usr/include/stdio.h\nsrc/new.h:\n")
    (repo / "o_ps" / "a.d").write_text("o_ps/a.o: src/a.cc src/gone.h\n")
    for k, name in enumerate(("src/a.cc", "DTFE", "PS-DTFE", "lamina", "src/new.h")):
        (repo / name).write_text("#!/bin/sh\necho $(basename $0) 1.0\n")
        (repo / name).chmod(0o755)
        os.utime(repo / name, (1e9 + 100 * k,) * 2)
    r = subprocess.run([str(APP), "--dump-setup", "/dev/stdin"], input=json.dumps({"pages": [1]}), capture_output=True, text=True,
                       timeout=300, env={**os.environ, "LAMINA_REPO": str(repo)})
    said = next(w["text"] for w in _texts(json.loads(r.stdout)["pages"][0]) if "PS-DTFE" in w["text"]).split("\n")
    assert said[:3] == ["✔ PS-DTFE 1.0 · CPU only · no TBB: slower", "⚠ DTFE 1.0 · CPU only · older than the source", "✔ lamina 1.0"], said


def _texts(w):
    """Every widget of a dump that has a text."""
    if isinstance(w, dict):
        if isinstance(w.get("text"), str):
            yield w
        for v in w.values():
            yield from _texts(v)
    elif isinstance(w, list):
        for v in w:
            yield from _texts(v)


def t_programs_end():
    """Very short runs, four at a time: on Windows some never ended (killed at the start of a thread that held winpthreads' lock)."""
    names = [b for b in ("DTFE", "PS-DTFE") if (REPO / b).is_file()]
    if not names:
        raise Skip("DTFE and PS-DTFE are not built")
    stuck = 0
    for i in range(50):
        ps = [subprocess.Popen([str(REPO / names[k % len(names)]), "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               stdin=subprocess.DEVNULL) for k in range(4)]
        for p in ps:
            try:
                assert p.wait(timeout=20) == 0, p.returncode
            except subprocess.TimeoutExpired:
                stuck += 1
                p.kill()
                p.wait()
        if stuck > 3:
            break
    assert not stuck, f"{stuck} of {4 * (i + 1)} runs of --version did not end"
    return f"{4 * (i + 1)} runs of --version, all ended"


words = AppGolden("py_lamina_setup_test", TMP, mask=[(r"⚠ (\S+ \S+ \(built [^|\n]*?) · older than the source", r"✔ \1"),
                                                  (r"(DTFE\S*|lamina) \S+ \(built [^)]*\)", r"\1 <build>"), (r" -j\d+", " -j<n>")])


def main():
    check("a very short run of DTFE and PS-DTFE always ends", t_programs_end)
    if not APP.is_file():
        raise Skip("./lamina-app is not built (make lamina-app)")
    from PySide6.QtWidgets import QApplication
    qa = QApplication.instance() or QApplication([])
    check("the Setup dialog: the build and cache-move commands, the API key saved or not, the data folder, the demo job, "
          "the analysis Python (the Qt app == the launcher)", lambda: t_setup(qa), required=True)
    words.check("the Setup dialog's pages: data folder notes, programs, API key saved or not, demo", t_setup_words, required=True)
    posix = "a shell script stands in for make"
    words.check("a key that cannot be saved: Setup stays on its page", t_key_not_saved, required=True, windows="no /dev/stdin")
    words.check("the Settings window: Cancel and OK, its folders made, one it cannot use, the caches moved, the demo", t_settings,
                required=True, windows=posix)
    check("a program older than its source files says so", t_older, required=True, windows=posix)
    words.check("Setup during a build or a move of the caches: Finish, Skip and closing off; the build stopped by its button and with "
          "the dialog", t_busy, required=True, windows=posix)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
