"""The shared harness of the Python suites (tests/py_*_test.py): PASS / FAIL / SKIP lists, check(), check_ok() and the
RESULT line. Import it before any python/ module and call setup() first (the figure root must point at a temp folder
before config is imported). Standard library only."""

import atexit
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PASS, FAIL, SKIP = [], [], []


class Skip(Exception):
    """Raised by a check that cannot run here (its data or binary is not on disk): a SKIP line, not a failure."""


def setup(prefix, paths=("python", "python/plot"), mpl_agg=True, figures_sub=None):
    """The suites' preamble: each of 'paths' (repo-relative) put at the front of sys.path, a fresh temp folder
    (mkdtemp 'prefix') as LAMINA_FIGURES_ROOT (or its subfolder 'figures_sub') and lamina's cache folder, removed at
    exit. Returns the temp folder."""
    for p in paths:
        sys.path.insert(0, str(REPO / p))
    if "tests/reference/gui" in paths:
        _renamed_reference()
    tmp = tempfile.mkdtemp(prefix=prefix)
    os.environ["LAMINA_FIGURES_ROOT"] = str(Path(tmp) / figures_sub) if figures_sub else tmp
    # lamina's own cache (catalogues of read-only folders, the fate links) in the temp folder: a suite never writes
    # the user's (a test that wants another sets LAMINA_CACHE_DIR after this)
    os.environ["LAMINA_CACHE_DIR"] = str(Path(tmp) / "lamina_cache")
    if mpl_agg:
        os.environ.setdefault("MPLBACKEND", "Agg")
    atexit.register(shutil.rmtree, tmp, True)
    return tmp


def _renamed_reference():
    """The frozen reference (tests/reference/gui) predates the DTFE_* -> LAMINA_* rename (python/dtfelib/_legacy_env.py):
    its modules are imported with each renamed variable's old name replaced by the new one, so it reads and writes the
    variables the app does. The files on disk stay as they were."""
    import importlib.machinery
    import importlib.util
    import re
    if any(getattr(f, "_lamina_renamed", False) for f in sys.meta_path):
        return
    spec = importlib.util.spec_from_file_location("_lamina_legacy_env", REPO / "python" / "dtfelib" / "_legacy_env.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    new_of = {old: new for new, old in table.RENAMED.items()}
    ref = str(REPO / "tests" / "reference" / "gui") + os.sep

    def renamed(src):
        return re.sub(r"\bDTFE_[A-Z0-9_]*[A-Z0-9]\b", lambda m: new_of.get(m.group(0), m.group(0)), src)

    class Loader(importlib.machinery.SourceFileLoader):
        def get_code(self, fullname):
            return compile(renamed(Path(self.path).read_text()), self.path, "exec", dont_inherit=True)

    class Finder:
        _lamina_renamed = True

        @staticmethod
        def find_spec(name, path=None, target=None):
            found = importlib.machinery.PathFinder.find_spec(name, path)
            if found is not None and (found.origin or "").startswith(ref) and found.origin.endswith(".py"):
                found.loader = Loader(found.name, found.origin)
            return found

    sys.meta_path.insert(0, Finder)


def data_root():
    """The folder the data-backed checks read: $LAMINA_DATA_ROOT (~ expanded). Unset, the check is a SKIP: the data
    tiers never fail for want of data (dtfelib.cli.require_data_root has no default either)."""
    root = os.environ.get("LAMINA_DATA_ROOT")
    if not root:
        raise Skip("no data root: LAMINA_DATA_ROOT is unset")
    return Path(root).expanduser()


def check(name, fn, missing=(), data_backed=False, required=False, crash_traceback=True):
    """Run fn() and print one PASS / SKIP / FAIL line: SKIP on Skip (a FAIL when 'required' and LAMINA_TEST_REQUIRED=1),
    FAIL on an AssertionError. A 'missing'-type exception or NoDataRoot is a SKIP when data_backed, else a FAIL.
    Any other exception is this check's FAIL, with the traceback's last six lines unless crash_traceback is False."""
    try:
        fn()
        PASS.append(name)
        print(f"  PASS  {name}")
    except Skip as e:
        if required and os.environ.get("LAMINA_TEST_REQUIRED", "0") == "1":
            FAIL.append(name)
            print(f"  FAIL  {name}: required but skipped: {e}")
        else:
            SKIP.append(name)
            print(f"  SKIP  {name}  ({e})")
    except AssertionError as e:
        FAIL.append(name)
        print(f"  FAIL  {name}: {e}")
    except Exception as e:
        no_data = isinstance(e, missing) or type(e).__name__ == "NoDataRoot"     # (by name: stdlib only here)
        if no_data and data_backed:
            SKIP.append(name)
            print(f"  SKIP  {name}  (data not on disk: {e})")
            return
        if isinstance(e, missing):  # a synthetic test builds its own inputs: a missing file or key is a FAILURE
            FAIL.append(name)
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
            return
        FAIL.append(name)
        print(f"  FAIL  {name}: {type(e).__name__}: {e}")
        if crash_traceback:
            print("".join("        " + line for line in traceback.format_exc().splitlines(True)[-6:]), end="")


def check_ok(name, ok, detail=""):
    """The launcher suites' check of a value: PASS / FAIL by 'ok', the detail shown on a failure only."""
    (PASS if ok else FAIL).append(name)
    print(f"   {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))


def summary(blank_line=False, show_zero_skips=True):
    """Print 'RESULT: <p> passed, <f> failed, <s> skipped' (after an empty line when blank_line; without ', 0
    skipped' when show_zero_skips is False) and return the exit code: 1 when a check failed."""
    line = f"RESULT: {len(PASS)} passed, {len(FAIL)} failed"
    if show_zero_skips or SKIP:
        line += f", {len(SKIP)} skipped"
    print(("\n" if blank_line else "") + line)
    return 1 if FAIL else 0
