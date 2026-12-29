"""The shared harness of the Python suites (tests/py_*_test.py): PASS / FAIL / SKIP lists, check(), check_ok() and the
RESULT line. Import it before any python/ module and call setup() first (the figure root must point at a temp folder
before config is imported). Standard library only."""

import atexit
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PASS, FAIL, SKIP = [], [], []
WRITE = "--write" in sys.argv[1:]        # the suite's golden files are written again: only their checks run (_app_golden.py)
AT_END = []                              # what is left to do before the RESULT line


def _windows_sysconf(name):
    """os.sysconf for the Python references on Windows, whose Python has none (they read the machine's RAM and cores
    through it): the page size, the physical pages as GlobalMemoryStatusEx gives them (what lamina reads), the cores."""
    import ctypes
    import mmap

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                   [(f, ctypes.c_ulonglong) for f in ("total", "avail", "total_pf", "avail_pf", "total_v", "avail_v",
                                                      "avail_ext")]
    if name in ("SC_PAGE_SIZE", "SC_PAGESIZE"):
        return mmap.PAGESIZE
    if name in ("SC_PHYS_PAGES", "SC_AVPHYS_PAGES"):
        st = _Status()
        st.dwLength = ctypes.sizeof(_Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise OSError("GlobalMemoryStatusEx failed")
        return (st.total if name == "SC_PHYS_PAGES" else st.avail) // mmap.PAGESIZE
    if name in ("SC_NPROCESSORS_ONLN", "SC_NPROCESSORS_CONF"):
        return os.cpu_count() or 1
    raise ValueError(f"unrecognized configuration name: {name}")


if sys.platform == "win32" and not hasattr(os, "sysconf"):
    os.sysconf = _windows_sysconf
# Windows: lamina takes HOME as the home folder when it is set (MSYS2's bash sets it), USERPROFILE otherwise; Python's
# Path.home() reads USERPROFILE only. The references then name the same home as lamina.
if sys.platform == "win32" and os.environ.get("HOME"):
    os.environ["USERPROFILE"] = os.environ["HOME"]


class Skip(Exception):
    """Raised by a check that cannot run here (its data or binary is not on disk): a SKIP line, not a failure."""


def setup(prefix, paths=("python", "python/plot"), mpl_agg=True, figures_sub=None):
    """The suites' preamble: each of 'paths' (repo-relative) put at the front of sys.path, a fresh temp folder
    (mkdtemp 'prefix') as LAMINA_FIGURES_ROOT (or its subfolder 'figures_sub') and lamina's cache folder, removed at
    exit. Returns the temp folder."""
    for p in paths:
        sys.path.insert(0, str(REPO / p))
    _oracle()
    if "tests/reference/gui" in paths:
        _renamed_reference()
    tmp = tempfile.mkdtemp(prefix=prefix)
    os.environ["LAMINA_FIGURES_ROOT"] = str(Path(tmp) / figures_sub) if figures_sub else tmp
    # lamina's own cache (catalogues of read-only folders, the fate links) in the temp folder: a suite never writes
    # the user's (a test that wants another sets LAMINA_CACHE_DIR after this)
    os.environ["LAMINA_CACHE_DIR"] = str(Path(tmp) / "lamina_cache")
    os.environ["LAMINA_VERBOSE"] = "3"        # the whole log: the suites read its details (short_log_test.py: the short one)
    if mpl_agg:
        os.environ.setdefault("MPLBACKEND", "Agg")
    atexit.register(shutil.rmtree, tmp, True)
    return tmp


def app_layout():
    """Whether this matplotlib places text as the app does: as 3.11. Before it, titles, names and lines of text lie some pixels off."""
    from importlib.metadata import version
    return tuple(int(v) for v in version("matplotlib").split(".")[:2]) >= (3, 11)


ORACLE = REPO / "tests" / "oracle"


def _oracle():
    """The old Python analysis, the tests' reference: tests/oracle/dtfelib joins the dtfelib package (its __init__
    reads LAMINA_TEST_ORACLE, also in every process a test starts) and tests/oracle/tools (void_outlines, the frozen
    launcher's helper) is importable, here and through PYTHONPATH in child processes."""
    os.environ["LAMINA_TEST_ORACLE"] = str(ORACLE / "dtfelib")
    tools = str(ORACLE / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    pp = os.environ.get("PYTHONPATH", "")
    if tools not in pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = tools + (os.pathsep + pp if pp else "")
    pkg = sys.modules.get("dtfelib")
    if pkg is not None and str(ORACLE / "dtfelib") not in list(pkg.__path__):
        pkg.__path__.append(str(ORACLE / "dtfelib"))


def _renamed_reference():
    """The frozen reference (tests/reference/gui) predates the DTFE_* -> LAMINA_* rename (python/dtfelib/_legacy_env.py):
    its modules are imported with each renamed variable's old name replaced by the new one, so it reads and writes the
    variables the app does (and finds what only it uses in tests/oracle). The files on disk stay as they were."""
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
        # and python/tools/void_outlines.py, which lives on as the oracle's (tests/oracle/tools)
        src = src.replace('"python" / "tools"', '"tests" / "oracle" / "tools"')
        # and the names of dtfelib that live on as the oracle's (tests/oracle/dtfelib)
        for old, new in (("from dtfelib.io import", "from dtfelib.records import"), ("dtfelib import fields", "dtfelib import gridtools"),
                         ("from dtfelib import config\n        c = config.", "from dtfelib import spectra\n        c = spectra.")):
            src = src.replace(old, new)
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


def hide_dtfe_runs(tmp) -> None:
    """Put a pgrep that finds nothing first on PATH (this process and its children): the suite then sees no DTFE /
    PS-DTFE run of the machine's own (17 Dec: a TNG300 run's resident memory, read once by the C++ side and once by
    the Python reference, differed by 0.1 GB in the 'already running' line). Not on Windows (no pgrep there)."""
    if sys.platform == "win32":
        return
    d = Path(tmp) / "no_dtfe_runs"
    d.mkdir(exist_ok=True)
    f = d / "pgrep"
    f.write_text("#!/bin/sh\nexit 1\n")
    f.chmod(0o755)
    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


_XVFB = []


def gpu_env():
    """The environment of a window system the GPU can draw in: offscreen on macOS and Windows (Metal, Direct3D 11), else
    an X display (Vulkan); without one Xvfb's, on a number that is free, until the suite ends. None: no X display here."""
    env = {"LC_ALL": "C.UTF-8"}
    if sys.platform in ("darwin", "win32"):
        return dict(env, QT_QPA_PLATFORM="offscreen")
    display = os.environ.get("DISPLAY") or "".join(_XVFB)
    if not display:
        if not shutil.which("Xvfb"):
            return None
        r, w = os.pipe()
        xvfb = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1600x1000x24"], pass_fds=[w],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(xvfb.terminate)
        os.close(w)
        with os.fdopen(r) as f:
            number = f.readline().strip()           # (written once it takes windows)
        if not number:
            return None
        display = ":" + number
        _XVFB.append(display)
    return dict(env, DISPLAY=display, QT_QPA_PLATFORM="xcb")


_PEAK = """import os, subprocess, sys
p = subprocess.Popen(sys.argv[2:])
_, status, use = os.wait4(p.pid, 0)
with open(sys.argv[1], "w") as f:
    f.write(str(use.ru_maxrss))
sys.exit(1 if status else 0)"""


def peak_bytes(cmd, tmp, env=None):
    """The most memory a run of the program 'cmd' held, in bytes (its number passes through the folder 'tmp'); an error with
    the run's output when it fails. A small process of its own starts it: a child's peak begins at its parent's size, and a
    suite's own grids would hide it."""
    if not hasattr(os, "wait4"):
        raise Skip("no wait4 here (a program's peak memory)")
    note = Path(tmp) / "peak"
    p = subprocess.run([sys.executable, "-S", "-c", _PEAK, str(note), *map(str, cmd)], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    assert p.returncode == 0, p.stdout[-600:] + p.stderr[-600:]
    return int(note.read_text()) * (1 if sys.platform == "darwin" else 1024)


def data_root():
    """The folder the data-backed checks read: $LAMINA_DATA_ROOT (~ expanded). Unset, the check is a SKIP: the data
    tiers never fail for want of data (dtfelib.cli.require_data_root has no default either)."""
    root = os.environ.get("LAMINA_DATA_ROOT")
    if not root:
        raise Skip("no data folder: LAMINA_DATA_ROOT is unset")
    return Path(root).expanduser()


# Windows: numpy's float64 exp/log/pow take its own SIMD code on an AVX-512 processor and the C runtime's elsewhere,
# while lamina (MinGW) always calls the runtime's; the two differ in the last bit now and then, so a comparison
# that is bit for bit on Linux and macOS allows this many units in the last place there (by the runner's processor).
LIBM_ULP = 4 if sys.platform == "win32" else 0


def same_floats(a, b):
    """a == b element by element (NaN == NaN), or within LIBM_ULP units in the last place on Windows."""
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if np.array_equal(a, b, equal_nan=True):
        return True
    if not LIBM_ULP or a.dtype.kind != "f" or b.dtype.kind != "f" or a.dtype != b.dtype:
        return False
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    m = ~np.isnan(a)
    gap = np.abs(a[m] - b[m])
    return bool(np.all((a[m] == b[m]) | (gap <= LIBM_ULP * np.spacing(np.maximum(np.abs(a[m]), np.abs(b[m]))))))


def check(name, fn, missing=(), data_backed=False, required=False, crash_traceback=True, windows=None, words=False):
    """Run fn() and print one PASS / SKIP / FAIL line: SKIP on Skip (a FAIL when 'required' and LAMINA_TEST_REQUIRED=1),
    FAIL on an AssertionError. A 'missing'-type exception or NoDataRoot is a SKIP when data_backed, else a FAIL.
    Any other exception is this check's FAIL, with the traceback's last six lines unless crash_traceback is False.
    windows: why the check cannot hold on Windows (a POSIX-only setting it builds, or a reference that only runs
    elsewhere); there it is a SKIP saying so, never run. words: a check of the app's texts (_app_golden.py)."""
    if WRITE and not words:
        return
    if windows and sys.platform == "win32":
        SKIP.append(name)
        print(f"  SKIP  {name}  (not on Windows: {windows})")
        return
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


def slow_reads(folder, suffix, mb_s):
    """The environment in which a program reads the files whose names end in 'suffix' at mb_s MB/s
    (its small library made in 'folder')."""
    if not sys.platform.startswith("linux") or not shutil.which("cc"):
        raise Skip("slow reads: Linux with a C compiler")
    c, so = Path(folder) / "slow.c", Path(folder) / "slow.so"
    c.write_text("""#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
static pthread_mutex_t disk = PTHREAD_MUTEX_INITIALIZER;
static void wait_for(int fd, ssize_t got) {
    char link[64], path[4096];
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    const ssize_t n = got > 0 ? readlink(link, path, sizeof path) : -1, m = sizeof SUFFIX - 1;
    if (n < m || memcmp(path + n - m, SUFFIX, m)) return;
    pthread_mutex_lock(&disk);
    usleep((useconds_t)(got / MB_S));
    pthread_mutex_unlock(&disk);
}
#define SLOW(name, off) \
    ssize_t name(int fd, void* b, size_t n, off at) { \
        ssize_t (*f)(int, void*, size_t, off) = (ssize_t (*)(int, void*, size_t, off))dlsym(RTLD_NEXT, #name); \
        const ssize_t got = f(fd, b, n, at); \
        wait_for(fd, got); \
        return got; \
    }
SLOW(pread, off_t)
SLOW(pread64, off64_t)
""")
    subprocess.run(["cc", "-shared", "-fPIC", f'-DSUFFIX="{suffix}"', f"-DMB_S={mb_s}", str(c), "-o", str(so), "-ldl",
                    "-lpthread"], check=True, capture_output=True)
    return {"LD_PRELOAD": str(so)}


def plain_machine_env(env=None):
    """os.environ (or env) as on a machine outside any batch job or container limit: no SLURM_* variables, and lamina's
    cgroup reader pointed at nothing. For tests that compare lamina's memory and CPU numbers with a Python reference
    that reads the physical RAM (tests/reference/gui/runspec.py knows no job or cgroup limit; src/machine_limits.h)."""
    out = {k: v for k, v in (os.environ if env is None else env).items() if not k.startswith("SLURM_")}
    out.update({"LAMINA_CGROUP_ROOT": "/nonexistent-lamina-cgroups", "LAMINA_PROC_SELF_CGROUP": os.devnull})
    return out


def check_ok(name, ok, detail="", windows=None):
    """The launcher suites' check of a value: PASS / FAIL by 'ok', the detail shown on a failure only; windows: as
    check's (a SKIP there, saying why)."""
    if WRITE:
        return
    if windows and sys.platform == "win32":
        SKIP.append(name)
        print(f"   SKIP  {name}  (not on Windows: {windows})")
        return
    (PASS if ok else FAIL).append(name)
    print(f"   {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))


def summary(blank_line=False, show_zero_skips=True):
    """Print 'RESULT: <p> passed, <f> failed, <s> skipped' (after an empty line when blank_line; without ', 0
    skipped' when show_zero_skips is False) and return the exit code: 1 when a check failed."""
    for last in AT_END:
        last()
    line = f"RESULT: {len(PASS)} passed, {len(FAIL)} failed"
    if show_zero_skips or SKIP:
        line += f", {len(SKIP)} skipped"
    print(("\n" if blank_line else "") + line)
    return 1 if FAIL else 0
