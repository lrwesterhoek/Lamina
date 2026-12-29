#!/usr/bin/env python3
"""lamina compare: two grid sets of one snapshot set against each other (src/analysis/tools/tool_compare.cc). Its report for two
random sets, one with empty cells, holds numpy's own numbers: the means, the empty cells and the other set's median there,
the percentiles of |B - A| / A over every cell and over the voids, the cells below a density, the mean neighbour difference
and the voids' scatter; for float32 and float64 grids, on one thread and on several.
Usage:  python3 tests/py_lamina_compare_test.py      (exit 0 = pass; needs ./lamina)"""
import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_compare_", paths=("python",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, BOX = 45, 100.0


def grids(sim, dtype):
    import h5py
    d = TMP / sim / "snapdir_050"
    d.mkdir(parents=True)
    r = np.random.default_rng(3)
    a = np.exp(r.standard_normal((N, N, N)))
    b = a * np.exp(0.1 * r.standard_normal(a.shape))
    a[r.random(a.shape) < 0.01] = 0
    a, b = a.astype(dtype), b.astype(dtype)
    a.tofile(d / "ps_sampled.a_den")
    b.tofile(d / "ps_output.a_den")
    with h5py.File(d / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = 0.0
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / N ** 3 * 10.0, 0, 0, 0, 0])
    return a.astype(np.float64), b.astype(np.float64)


def report(sim, threads):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    env = dict(os.environ, LAMINA_DATA_ROOT=str(TMP), OMP_NUM_THREADS=str(threads))
    p = subprocess.run([str(LAMINA), "compare", "--sim", sim, "--snap", "50"], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout


def t_numbers():
    for sim, dtype in (("single", np.float32), ("double", np.float64)):
        a, b = grids(sim, dtype)
        out = report(sim, 1)
        assert out == report(sim, 4), "the report depends on the thread count"

        def line(name):
            return next(x for x in out.splitlines() if x.strip().startswith(name))
        want = [f"A {a.mean():.6f}      B {b.mean():.6f}"]
        lost = (a <= 1e-12) & (b > 1e-12)
        want.append(f"empty in A, filled in B: {lost.sum():,} cells; there B has median rho/rho_bar = {np.median(b[lost]):.4g}")
        for w in want:
            assert w in out, (w, out)
        void = a < 0.2
        for name, sel in (("all cells", a > 1e-12), ("voids (rho<0.2)", void & (a > 1e-12))):
            x = np.abs(b[sel] - a[sel]) / a[sel]
            p = np.percentile(x, [50, 90, 99])
            assert line(name).split()[-7::2] == [f"{v:.2e}" for v in (*p, x.max())], (line(name), p)
        for t in (0.05, 0.1, 0.2, 0.3, 0.5):
            assert line(f"{t:.2f}").split()[1:3] == [f"{np.mean(a < t):.6f}", f"{np.mean(b < t):.6f}"], line(f"{t:.2f}")
        for tag, x in (("A:", a), ("B:", b)):
            near = np.mean([np.abs(np.diff(x, axis=k)).mean() for k in range(3)])
            got = line(tag).split()
            assert got[4] == f"{near:.5f}" and got[-1] == f"{x[void].std() / x[void].mean():.5f}", (got, near)


check("the report's numbers are numpy's, at any thread count", t_numbers)

raise SystemExit(summary())
