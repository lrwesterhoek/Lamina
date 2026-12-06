"""Coarse copies of a 3D output's grids, for the launcher's Explore: a 1024^3 z-plane is a pass over the whole file
(22 s for a 21.5 GB shear grid on an external disk), so Explore shows the plane from a small copy at once and the full
plane when its read is done, and the 3D view averages the small copy instead of the whole grid.

    python3 python/tools/coarse_grids.py '<data root>/TNG100/TNG100-1-Dark/snapdir_099/ps_output1024' [...]

Each argument is an output '<snapshot dir>/<prefix>'. For each level L of --levels (default 512 256) below the grid's
N and dividing it, every grid file '<prefix>.<suffix>' gets a copy '<snapshot dir>/coarse<L>/<prefix>.<suffix>' at
L^3, then '<snapshot dir>/coarse<L>/<prefix>.coarse.json', which makes them trusted while the full grids stay as they
are (dtfelib.io.coarse_files). A copy is the mean over each block of (N/L)^3 cells -- for the cell averages a run
writes (density, velocity, the face gradient) the exact cell average at L^3 -- a bitwise OR over the block for the
bitmasks and flags, and the block's first cell for the web classes (dtfelib.io.coarse_mode). The full grids are only
read. One pass over each file makes every level; memory: a few x-layers of the grid. An output whose copies are up to
date is skipped (--force writes them again). The run drivers call this after each run (COARSE_GRIDS=0: not).
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python/ on sys.path

import numpy as np  # noqa: E402

from dtfelib import io as IO  # noqa: E402

SLAB_BYTES = 256 << 20                  # the full grid read this many bytes of x-layers at a time (at least one block)
NO_GRID = (".json", ".runlog", ".partial", ".lock", ".tmp", ".failed", ".txt", ".log", ".csv", ".png", ".hdf5")


def _grid_suffixes() -> list[str]:
    """Every suffix a grid file of an output can have: dtfelib's fields (averaged and not, and the renamed ones), the
    mean-field grids (tools/mean_field_grids.py) and the launcher's extra fields (the per-particle scalar, standard
    DTFE's velocity spread)."""
    base = [sfx for sfx, _n, _ps in IO.FIELDS.values()] + list(IO.LEGACY_SUFFIX.values()) \
        + ["scalar", "scalarGrad", "velStd"] + [f"vel{s}" for s in IO.MEAN_FIELD_FILES.values()]
    return sorted({p + s for s in base for p in ("a_", "")})


def _shape(root: Path) -> tuple[int, np.dtype] | None:
    """(N, dtype) of the 3D output '<root>', from its density grid (float32 or float64 N^3); None for none or 2D."""
    for sfx in ("a_den", "den"):
        p = root.parent / f"{root.name}.{sfx}"
        if p.is_file():
            size = p.stat().st_size
            for dt in (np.dtype(np.float32), np.dtype(np.float64)):
                n = round((size / dt.itemsize) ** (1 / 3))
                if n > 0 and n ** 3 * dt.itemsize == size:
                    return n, dt
            return None
    return None


def _sum_blocks(a: np.ndarray, f: int) -> np.ndarray:
    """(f*m, f*p, f*q, c) -> (m, p, q, c): each f^3 block's sum in float64, one axis at a time (the first axis first:
    the later ones then work on an f-times smaller array)."""
    x = a[0::f].astype(np.float64)
    for k in range(1, f):
        x += a[k::f]
    m, n1, n2, c = x.shape
    x = x.reshape(m, n1 // f, f, n2, c).sum(axis=2)
    return x.reshape(m, n1 // f, n2 // f, f, c).sum(axis=3)


def _or_blocks(a: np.ndarray, f: int) -> np.ndarray:
    """(f*m, f*p, f*q, c) -> (m, p, q, c): the bitwise OR over each f^3 block, as int64."""
    v = a.astype(np.int64)
    k, n1, n2, c = v.shape
    v = np.bitwise_or.reduce(v.reshape(k // f, f, n1, n2, c), axis=1)
    v = np.bitwise_or.reduce(v.reshape(k // f, n1 // f, f, n2, c), axis=2)
    return np.bitwise_or.reduce(v.reshape(k // f, n1 // f, n2 // f, f, c), axis=3)


def _coarsen_file(src: Path, outs: dict, n: int, dt: np.dtype, ncomp: int, mode: str) -> None:
    """One pass over the full grid 'src' writing each level's copy, outs: {level: open file}. The finest level comes
    from the full grid, each coarser one from the level before it (sums of sums, ORs of ORs, every other cell)."""
    item = dt.itemsize
    order = sorted(outs, reverse=True)                  # the finest level first
    fmax = n // order[-1]                               # the coarsest level's block: every slab holds whole blocks of it
    layer = n * n * ncomp * item
    step = max(fmax, (SLAB_BYTES // layer) // fmax * fmax)
    with open(src, "rb") as f:
        for s in range(0, n, step):
            k = min(step, n - s)
            a = np.fromfile(f, dtype=dt, count=k * n * n * ncomp)
            if a.size != k * n * n * ncomp:
                raise ValueError(f"{src}: shorter than {n}^3 x {ncomp}")
            x, side = a.reshape(k, n, n, ncomp), n
            for lv in order:
                g = side // lv
                if mode == "ngp":
                    x = x[::g, ::g, ::g]
                    y = x
                elif mode == "or":
                    x = _or_blocks(x, g) if g > 1 else x
                    y = x
                else:                                   # x holds sums of (n / side)^3 cells
                    x = _sum_blocks(x, g) if g > 1 else x
                    y = x / float((n // lv) ** 3)
                side = lv
                np.ascontiguousarray(y.astype(dt)).tofile(outs[lv])


def write_output(root: Path, levels, force: bool) -> str:
    """Write one output's coarse copies (or say why not); one line of what was done."""
    shape = _shape(root)
    if shape is None:
        return f"{root}: no 3D density grid: nothing to do"
    n, dt = shape
    levels = [int(lv) for lv in levels if 0 < int(lv) < n and n % int(lv) == 0]
    if not levels:
        return f"{root}: a {n}^3 grid: no coarser level of --levels divides it"
    grids = {}
    for sfx in _grid_suffixes():
        p = root.parent / f"{root.name}.{sfx}"
        if p.is_file() and not p.name.endswith(NO_GRID):
            size = p.stat().st_size
            if size % (n ** 3 * dt.itemsize) == 0 and size > 0:
                grids[sfx] = p
    todo = []
    for lv in levels:
        have = IO.coarse_files(root, lv)
        if force or any(sfx not in have for sfx in grids):
            todo.append(lv)
    if not todo:
        return f"{root}: up to date ({', '.join(f'{lv}^3' for lv in levels)})"
    need = sum(p.stat().st_size for p in grids.values()) * sum((lv / n) ** 3 for lv in todo)
    if shutil.disk_usage(root.parent).free < need + 1e9:
        raise SystemExit(f"{root}: {root.parent} needs {need / 1e9:.1f} GB free")
    t0 = time.perf_counter()
    for lv in todo:
        IO.coarse_dir(root, lv).mkdir(exist_ok=True)
        IO.coarse_stamp_path(root, lv).unlink(missing_ok=True)    # nothing old stays trusted while this writes
    stamps = {lv: {} for lv in todo}
    for sfx, p in grids.items():
        st = p.stat()
        ncomp = st.st_size // (n ** 3 * dt.itemsize)
        part = {lv: IO.coarse_dir(root, lv) / f"{root.name}.{sfx}.partial" for lv in todo}
        outs = {lv: open(part[lv], "wb") for lv in todo}
        try:
            _coarsen_file(p, outs, n, dt, ncomp, IO.coarse_mode(sfx))
        finally:
            for f in outs.values():
                f.close()
        st2 = p.stat()
        if (st2.st_size, st2.st_mtime_ns) != (st.st_size, st.st_mtime_ns):     # written meanwhile: not vouched for
            for q in part.values():
                q.unlink(missing_ok=True)
            continue
        for lv in todo:
            os.replace(part[lv], IO.coarse_dir(root, lv) / f"{root.name}.{sfx}")
            stamps[lv][sfx] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "mode": IO.coarse_mode(sfx)}
    for lv in todo:                                      # last: the copies are complete
        stamp = IO.coarse_stamp_path(root, lv)
        tmp = stamp.with_name(stamp.name + ".partial")
        tmp.write_text(json.dumps({"prefix": root.name, "level": lv, "n": n, "itemsize": dt.itemsize,
                                   "files": stamps[lv]}, indent=1) + "\n")
        os.replace(tmp, stamp)
    return (f"{root}: {len(grids)} grids at {', '.join(f'{lv}^3' for lv in todo)} "
            f"({need / 1e9:.2f} GB) in {time.perf_counter() - t0:.0f} s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outputs", nargs="+", type=Path, help="'<snapshot dir>/<prefix>', e.g. .../snapdir_099/ps_output1024")
    ap.add_argument("--levels", type=int, nargs="+", default=list(IO.COARSE_LEVELS),
                    help="the coarse grids' cells a side (default: 512 256; only those below N that divide it)")
    ap.add_argument("--force", action="store_true", help="write copies that are up to date again")
    args = ap.parse_args(argv)
    for root in args.outputs:
        print(write_output(root, args.levels, args.force), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
