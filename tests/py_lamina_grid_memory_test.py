#!/usr/bin/env python3
"""The memory of the lamina tools that read whole grids, against what they plan with:
  * 1024^3 cells (files of that size with nothing in them) and 2 GB free: each says at once how much it needs and how much
    there is, and writes no table;
  * what a cell adds to the most memory a run holds, between 64^3 and 128^3 cells: the bytes a cell in that refusal, at most a
    tenth and half a byte more, and over 3/4 of them, so that a grid which fits is not refused; of the tools that average
    blocks of cells where a grid does not fit, no more than the plan's bytes likewise.
Usage:  python3 tests/py_lamina_grid_memory_test.py      (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, peak_bytes, setup, summary

TMP = Path(setup("lamina_grid_memory_", paths=("python", "tests"), mpl_agg=False))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_DATA_ROOT"] = str(TMP)
os.environ["OMP_NUM_THREADS"] = "2"
# a freed grid given back at once (glibc does so by itself with one of 512^3 cells; macOS's allocator keeps freed blocks)
os.environ.update(MALLOC_MMAP_THRESHOLD_="65536", MallocLargeCache="0")

import _halo_sim as hsim   # noqa: E402

SINGLE, DOUBLE = "HALOS-Dark", "DOUBLE"            # float32 grids beside a group catalogue; float64 grids
SMALL, LARGE, HUGE = 64, 128, 1024
FIELDS = {"a_den": 1, "a_vel": 3, "a_velDiv": 1, "a_velDisp": 1, "a_velShear": 5, "a_streams": 1, "causticClass": 1}

# name: (grids, arguments, the plan's bytes a cell where it averages blocks of cells instead of a refusal)
SMOOTH = ("--smooth-cells", "4")                   # (blocks of 2 cells would be too coarse for it)
TOOLS = {
    "spectrum": (SINGLE, (), None),
    "spectrum, float64": (DOUBLE, (), None),
    "veldiv": (SINGLE, (), None),
    "veldiv, float64": (DOUBLE, (), None),
    "veldiv, a divergence grid": (SINGLE, ("--ps-gradient", "stored", "--sample", "1000"), None),
    "veldiv, a float64 divergence grid": (DOUBLE, ("--ps-gradient", "stored", "--sample", "1000", "--smooth", "2"), None),
    "compare": (SINGLE, (), None),
    "compare, float64": (DOUBLE, (), None),
    "phase-halos": (SINGLE, ("--particles", "no"), None),
    "shear": (SINGLE, ("--stats", "cube"), None),
    "shear, a shear grid": (SINGLE, ("--ps-gradient", "stored", "--stats", "cube"), None),
    "voids": (SINGLE, SMOOTH, 29),
    "fields": (SINGLE, SMOOTH, None),
    "fieldstats": (SINGLE, (*SMOOTH, "--force"), None),
    "phi-voids": (SINGLE, (*SMOOTH, "--null-draws", "10"), 25),
    "convergence": (SINGLE, (*SMOOTH, "--factors", "2", "--points", "50", "--n-boot", "10"), 21),
    "profiles": (SINGLE, (*SMOOTH, "--points", "50"), 20),
    "environment": (SINGLE, SMOOTH, 20),
    "meanfield": (SINGLE, (), None),               # (last: 'shear' would read what it writes)
}


def outputs(n):
    """The two simulations' snapshot with grids of n^3 cells (HUGE: files of that size with nothing in them), and a second
    set of some of them, 10% off cell by cell."""
    from scipy import ndimage
    rng = np.random.default_rng(1)

    def noise():
        return rng.standard_normal((n, n, n)).astype(np.float32)

    def field(sigma):
        g = ndimage.gaussian_filter(noise(), sigma, mode="wrap")
        return g / g.std()
    values = {}
    if n != HUGE:
        g = field(2.0)
        rho = np.exp(g)
        rho /= rho.mean(dtype=np.float64)
        values = {"a_den": rho, "a_vel": np.stack([200 * field(3.0)] * 3, axis=-1), "a_velDiv": -50 * g, "a_velDisp": 100 * rho,
                  "a_velShear": np.stack([20 * field(3.0)] * 5, axis=-1),
                  "a_streams": np.where(rho > 2, 3, 1), "causticClass": np.where(rho > 2, 12, 0)}
    for sim, kind in ((SINGLE, np.float32), (DOUBLE, np.float64)):
        for prefix, names in (("ps_output", FIELDS), ("ps_sampled", ("a_den", "a_velDiv", "a_velDisp"))):
            for f in snapdir(sim).glob(f"{prefix}.*"):
                f.unlink()
            for name in names:
                with open(snapdir(sim) / f"{prefix}.{name}", "wb") as f:
                    if n == HUGE:
                        f.truncate(n ** 3 * FIELDS[name] * kind().itemsize)
                    else:
                        f.write((values[name] if prefix == "ps_output" else values[name] * (1 + 0.1 * noise())).astype(kind))


def snapdir(sim):
    return TMP / sim / f"snapdir_{hsim.SNAP:03d}"


def command(tool, out):
    sim, args, _ = TOOLS[tool]
    name = tool.split(",")[0]
    if name == "compare":
        return [LAMINA, name, "--sim", sim, "--snap", hsim.SNAP, *args]
    where = snapdir(sim) if name in ("spectrum", "veldiv", "shear") else snapdir(sim) / "ps_output"
    return [LAMINA, name, where, *(() if name in ("fields", "meanfield") else ("-o", out)), *args]


def ready():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    if not (TMP / SINGLE).is_dir():
        import shutil
        hsim.Sim(TMP, SINGLE)
        snapdir(DOUBLE).mkdir(parents=True)
        shutil.copy(next(snapdir(SINGLE).glob("combined_*.hdf5")), snapdir(DOUBLE))


PLANNED = {}


def t_refused():
    ready()
    outputs(HUGE)
    table = TMP / "huge.h5"
    for tool, (_, _, plan) in TOOLS.items():
        if plan:
            PLANNED[tool] = plan
            continue
        p = subprocess.run([str(a) for a in command(tool, table)], capture_output=True, text=True, timeout=60,
                           env={**os.environ, "LAMINA_FREE_GB": "2"})
        said = re.search(r"needs? ([\d.]+) GB of memory for a 1024\^3 grid, ([\d.]+) GB is available", p.stderr)
        assert p.returncode == 1 and said and float(said[2]) <= 2 and not table.exists(), (tool, p.returncode, p.stderr[-600:])
        PLANNED[tool] = float(said[1])             # (2^30 cells: as many GB as bytes a cell)


def t_peaks():
    ready()
    peak = {}
    for n in (SMALL, LARGE):
        outputs(n)
        for tool in TOOLS:
            peak[tool, n] = peak_bytes(command(tool, TMP / "table.h5"), TMP)
    wrong = []
    for tool, plan in PLANNED.items():
        cell = (peak[tool, LARGE] - peak[tool, SMALL]) / (LARGE ** 3 - SMALL ** 3)
        ok = cell <= 1.1 * plan + 0.5 and (TOOLS[tool][2] or cell > 0.75 * plan)      # (planes and buffers: less, a cell, of a larger grid)
        print(f"    {tool}: {cell:.1f} bytes a cell, {plan:g} planned{'' if ok else '  <-'}")
        if not ok:
            wrong.append(tool)
    assert not wrong, wrong


check("1024^3 cells with 2 GB free: refused with the memory needed and there is, no table", t_refused,
      windows="files of 1024^3 cells with nothing in them would fill the disk")
check("the most memory of a run, a cell: what the tool plans with", t_peaks)
raise SystemExit(summary())
