"""Where the Qt app leaves the launcher's Python on purpose, applied to the frozen reference (tests/reference/gui) by the
suites that compare against it, so each such change is made once and named here."""
import dataclasses
import os
from pathlib import Path

from _harness import REPO

import runspec as rs
import runspec_plot as rp

CACHE = None


def apply(tmp):
    """Patch the reference: call once, after importing runspec / runspec_plot. Sets LAMINA_ANALYSIS_CACHE (the analysis cache
    both sides then name) to a folder under 'tmp' unless the suite set one."""
    global CACHE
    if getattr(rs, "_lamina_patched", False):
        return
    rs._lamina_patched = True
    CACHE = Path(os.environ.get("LAMINA_ANALYSIS_CACHE") or Path(tmp) / "analysis cache")   # (a suite's own one kept)
    os.environ["LAMINA_ANALYSIS_CACHE"] = str(CACHE)
    rs.FIGURE_SETS = tuple(dataclasses.replace(fs, **VOIDCAT) if fs.key == "voidcat" else fs for fs in rs.FIGURE_SETS)
    rs.FIGURE_SET.clear()
    rs.FIGURE_SET.update({fs.key: fs for fs in rs.FIGURE_SETS})
    rp.PlotSpec.steps = lambda spec: [_voidcat_step(spec, st) for st in _py_steps(spec)]
    rp.PlotSpec.problems = _problems


# Where the Qt app leaves the launcher on purpose: the 'Void catalogue build' set runs lamina voids into lamina's
# cache, LAMINA_CACHE_DIR/voids (lamina's own catalogue, the Runs tab's Build void catalogue) instead of the launcher's void_cache.py, which built
# the old Python catalogue nothing reads any more. The reference is changed to say the same, and nothing else.
VOIDCAT = dict(script="lamina voids",
               about="Builds the void catalogue of each selected snapshot's grids with lamina voids into lamina's "
                     "cache, where the command line finds it too (block-averaged first when the memory is not free), as the Runs tab's Build void "
                     "catalogue, so Explore's outlines need not wait for it. The estimator and grid prefix are this "
                     "tab's.")
_py_steps, _py_problems = rp.PlotSpec.steps, rp.PlotSpec.problems


def _voidcat_step(spec, st):
    a = st.argv
    if len(a) < 3 or a[1] != str(rs.REPO_ROOT / "python" / "lamina voids"):
        return st
    opt = {a[i]: a[i + 1] for i in range(3, len(a) - 1) if a[i].startswith("--")}
    sd = Path(spec.sim_path()) / f"snapdir_{int(opt['--snap']):03d}"
    argv = [str(REPO / "lamina"), "voids"]
    argv += [str(sd / opt["--prefix"])] if "--prefix" in opt else [str(sd), "--estimator", opt["--estimator"]]
    return dataclasses.replace(st, argv=argv + ["--cache-dir", str(Path(os.environ["LAMINA_CACHE_DIR"]) / "voids")])


def _problems(spec):
    out = []
    for kind, text in _py_problems(spec):
        if text.startswith("not in this checkout: "):
            names = [n for n in text[len("not in this checkout: "):].split(", ") if n != "lamina voids"]
            if not names:
                continue
            text = "not in this checkout: " + ", ".join(names)
        out.append((kind, text))
    return out



def python_said(v):
    """The reference's texts as the app says them where the patches above change them (the figure set's program in a
    tooltip: 'lamina voids', not 'python/lamina voids'), anywhere in a JSON-like value."""
    if isinstance(v, str):
        return v.replace("python/lamina voids", "lamina voids")
    if isinstance(v, dict):
        return {k: python_said(x) for k, x in v.items()}
    if isinstance(v, list):
        return [python_said(x) for x in v]
    if isinstance(v, tuple):
        return tuple(python_said(x) for x in v)
    return v
