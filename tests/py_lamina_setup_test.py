"""The Qt app's Setup dialog (src/app/setup_dialog.cc, src/analysis/jobs_setup.cc) against the launcher's
(tests/reference/gui/setup_wizard.py SetupDialog), which it replaces: each page widget by widget in layout order (the data
folder and its note: simulations found, free space, a missing or new folder; the programs' status; the API key saved
or refused; the demo), the build commands, the cache-move command, the demo job and the analysis Python.
HOME is a temp folder for both (the API key file, ~/DTFE-data, ~/DTFE-output), so nothing of the user's is read or
written; the programs are the repository's own builds.
Usage:  python3 tests/py_lamina_setup_test.py      (exit 0 = pass; needs ./lamina-app)"""
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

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

import runspec as rs  # noqa: E402
from py_lamina_tabs_test import diff, dump_widget  # noqa: E402

KEY = HOME / ".tng_api_key"
FREE = re.compile(r"(\d+) GB free")


PY_LINE = re.compile(r"(?m)^(.)( [^\n]*?: )(numpy, h5py, matplotlib, scipy MISSING \(pip install numpy h5py matplotlib scipy\)|"
                     r"cannot run it \(set PYTHON[^\n]*|[a-z0-9, ]+ MISSING \(pip install[^\n]*)$")


def masked(dump):
    """The free space (read twice, a moment apart) out of the dumps: compared to within 1 GB on its own. A Python
    without the packages: the app names the missing ones (the launcher calls all four missing), so only the mark and
    the Python are compared there."""
    gbs = []

    def walk(v):
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, str):
            gbs.extend(int(x) for x in FREE.findall(v))
            return PY_LINE.sub(lambda m: m.group(1) + m.group(2) + "<missing>", FREE.sub("N GB free", v))
        return v
    return walk(dump), gbs


def python_side(qa, case):
    import _reference_patches
    import setup_wizard as SW
    _reference_patches.apply_setup(SW)
    from dtfelib import config
    KEY.unlink(missing_ok=True)
    if case.get("cache") is not None:
        config.CACHE_DIR = Path(case["cache"])
    dlg = SW.SetupDialog(None, case.get("data_root", ""))
    pages = []
    for p in case.get("pages", []):
        dlg._go(p - dlg.pages.currentIndex())
        if p == 2 and "key" in case:
            dlg.key.setText(case["key"])
            dlg.key_btn.click()
        pages.append(dump_widget(dlg))
    offer = config.icloud_cache_offer()
    out = {"pages": pages,
           "build": [SW.build_command(), SW.build_command(double=True), SW.build_command(dim=2)],
           "cache_move": SW.cache_move_command("~/caches"),
           "demo": rs.demo_spec().to_dict(), "python": rs.PYTHON,
           "offer": None if offer is None else str(offer), "data_root": dlg.data_root()}
    dlg.deleteLater()
    qa.processEvents()
    config.CACHE_DIR = Path(os.environ["LAMINA_ANALYSIS_CACHE"])
    return out, key_state()


def app_side(case):
    KEY.unlink(missing_ok=True)
    req = TMP / "setup.json"
    req.write_text(json.dumps(case))
    env = {**os.environ, "LAMINA_REPO": str(REPO), "PYTHON": rs.PYTHON}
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
        {"name": "a data root with one simulation, every page", "data_root": one, "pages": [0, 1, 2, 3]},
        {"name": "seven simulations (the list cut at five)", "data_root": many, "pages": [0]},
        {"name": "an empty folder", "data_root": empty, "pages": [0, 3, 2]},
        {"name": "no data root (the default ~/DTFE-data, not there yet)", "data_root": "", "pages": [0, 1]},
        {"name": "a configured folder that is gone", "data_root": str(TMP / "unplugged"), "pages": [0]},
        {"name": "a key saved (spaces stripped, 0600)", "data_root": one, "pages": [2], "key": "  abc123XYZ \n"},
        {"name": "an empty key refused", "data_root": one, "pages": [2], "key": "   "},
        # the caches in the repository: the iCloud offer shows on a Mac whose checkout is in iCloud Drive
        {"name": "the caches inside the repository", "data_root": one, "pages": [0],
         "cache": str(REPO / "python" / "cache")},
    ]


def t_setup(qa):
    bad = []
    for case in cases():
        (py, py_key), (cc, cc_key) = python_side(qa, case), app_side(case)
        (pm, pf), (cm, cf) = masked(py), masked(cc)
        d = diff(pm, cm)
        if d or len(pf) != len(cf) or any(abs(a - b) > 1 for a, b in zip(pf, cf)) or py_key != cc_key:
            bad.append((case["name"], d[:6], (pf, cf), (py_key, cc_key)))
    assert not bad, json.dumps(bad, indent=1, default=str)[:4000]
    return f"{len(cases())} cases, all pages equal"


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


def main():
    check("a very short run of DTFE and PS-DTFE always ends", t_programs_end)
    if not APP.is_file():
        raise Skip("./lamina-app is not built (make lamina-app)")
    from PySide6.QtWidgets import QApplication
    qa = QApplication.instance() or QApplication([])
    check("the Setup dialog: every page's widgets (data folder notes, programs, API key saved / refused, demo), the "
          "build and cache-move commands, the demo job, the analysis Python (the Qt app == the launcher)",
          lambda: t_setup(qa), required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
