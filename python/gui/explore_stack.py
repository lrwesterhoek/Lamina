"""Slice STACKS in Explore (python/tools/pointeval_stack.py writes them: dtfelib.pointstack): a stack of an output's
snapshot is listed in the "Hi-res slice" menu beside the point-evaluated planes, and shown like the output's own grid,
along any of the three axes: the slice spin box and slider step through the stack's cells along the axis shown -- its
slices along its own axis, its pixel columns or rows across it. A stack is a 3D grid (nu x nv x slices), so a plane
across its slices is a cut of that grid, no new evaluation: its cells are the slice spacing thick along the stack's axis
(shown as that many square pixels), and a plane at fixed u reads fast only with the stack's column copy
(tools/stack_columns.py). A point stack holds the fields at the pixel centres; an exact stack each cell's exact average.
Explore keeps the request's 'index' the grid cell that holds the plane (the overlays, the remembered place) and passes
the stack's own index along the axis as 'stack_index'."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

import grids as G
from dtfelib import pointstack as PS

PREFIX = "stack:"                    # the menu's data of a stack: PREFIX + its folder
MAX_SIDE = 4096                      # a wider slice is shown block-averaged to this many pixels (as a hi-res plane)
SLOW_COLUMN = 2 << 30                # a plane at fixed u that would read more than this without a column copy: refused
AXES = ("x", "y", "z")
# Explore field -> the stack's field (the dispersion is stored as sigma_3D: the map shows sigma^2, the grid's
# '.velDisp'; the caustic as the class bits: the map shows the fold flag)
FIELDS = {"density": "density", "streams": "streams", "velocity": "velocity", "dispersion": "dispTrace",
          "divergence": "velDiv", "caustic": "caustic"}
_OPEN: dict = {}                     # folder -> (the sidecar's mtime, PointStack)


def is_stack(data) -> bool:
    return isinstance(data, str) and data.startswith(PREFIX)


def open_stack(data) -> PS.PointStack:
    """The stack a menu entry names (cached while its sidecar is unchanged; done() reads the disk each time)."""
    path = Path(str(data)[len(PREFIX):] if is_stack(data) else str(data))
    mtime = (path / PS.SIDECAR).stat().st_mtime
    hit = _OPEN.get(str(path))
    if hit is None or hit[0] != mtime:
        hit = (mtime, PS.PointStack(path))
        _OPEN[str(path)] = hit
    return hit[1]


def kind(st: PS.PointStack) -> str:
    return "exact stack" if st.method == "exact" else "point stack"


def snapshot_dirs(o, roots=()) -> list:
    """The folders of output 'o''s snapshot: its own, then the same snapshot's under each of 'roots' (the runs' scratch
    disks, the data root's namesake on every mounted disk: grids.ic_search_roots) -- <root>/<family>/<sim>/snapdir_NNN
    or <root>/<sim>/snapdir_NNN -- where a stack may have been written when the grids are elsewhere."""
    own = Path(o.dir)
    out, seen = [], set()
    for d in [own] + [Path(r) / rel for r in roots
                      for rel in (Path(own.parent.parent.name) / own.parent.name / own.name,
                                  Path(own.parent.name) / own.name)]:
        try:
            key = str(d.resolve())
            if key in seen or not d.is_dir():
                continue
        except OSError:                                  # a disk that went away, a folder it may not read
            continue
        seen.add(key)
        out.append(d)
    return out


def _where_label(path: Path, own: Path) -> str:
    """'' for a stack in the output's own snapshot folder, else ', on <disk>' (or the folder holding it)."""
    if path.parent == own:
        return ""
    parts = path.parts
    return f", on {parts[2]}" if len(parts) > 2 and parts[1] == "Volumes" else f", in {path.parent}"


def entries(o, roots=()) -> list:
    """(label, menu data) of the stacks of output 'o''s snapshot, for a 3D output: in its own folder and in the same
    snapshot's folder under each of 'roots' (snapshot_dirs)."""
    if o is None or getattr(o, "dim", 3) != 3:
        return []
    out = []
    for d in snapshot_dirs(o, roots):
        for st in PS.find_stacks(d):
            n = int(st.done().sum())
            out.append((f"{st.nu}×{st.nv} {kind(st)}, {st.slices} {st.axis}-slices"
                        + ("" if n == st.slices else f" ({n} written)") + _where_label(st.path, Path(o.dir)),
                        PREFIX + str(st.path)))
    return out


def axis_of(data) -> int:
    """The stack's own axis (its slices are perpendicular to it)."""
    return PS.AXES[open_stack(data).axis]


def slices_of(data) -> int:
    return open_stack(data).slices


def _span(st: PS.PointStack, a: int) -> tuple[float, float, int]:
    """(lo, hi, cells) of the stack along axis index a."""
    s = st.side
    if a == PS.AXES[st.axis]:
        return float(s["w0"]), float(s["w1"]), st.slices
    if a == PS.AXES[s["u_axis"]]:
        return float(s["u0"]), float(s["u1"]), st.nu
    return float(s["v0"]), float(s["v1"]), st.nv


def _axis(data, axis) -> int:
    return axis_of(data) if axis is None else int(axis)


def cells(data, axis=None) -> int:
    """The stack's cells along an axis (its slices along its own)."""
    return _span(open_stack(data), _axis(data, axis))[2]


def position(data, k: int, axis=None) -> float:
    """The centre of the stack's cell k along an axis."""
    st, a = open_stack(data), _axis(data, axis)
    lo, hi, n = _span(st, a)
    k = max(0, min(n - 1, int(k)))
    if a == PS.AXES[st.axis]:
        return float(st.coords[k])
    return lo + (k + 0.5) * (hi - lo) / n


def index_at(data, pos: float, axis=None) -> int:
    """The stack's cell along an axis that holds position 'pos' (the nearest slice along its own axis)."""
    st, a = open_stack(data), _axis(data, axis)
    if a == PS.AXES[st.axis]:
        return st.index_of(float(pos))
    lo, hi, n = _span(st, a)
    return int(max(0, min(n - 1, np.floor((float(pos) - lo) / (hi - lo) * n))))


def grid_index(o, data, k: int, axis=None) -> int:
    """The cell of output 'o' along an axis (the stack's own by default) that holds the stack's cell k."""
    a = _axis(data, axis)
    w = position(data, k, a)
    return int(max(0, min(o.n - 1, np.floor((w - float(o.lo[a])) / float(o.length[a]) * o.n))))


def stack_index(o, data, index: int, axis=None) -> int:
    """The stack's cell along an axis nearest the centre of cell 'index' of output 'o'."""
    a = _axis(data, axis)
    return index_at(data, float(o.lo[a]) + (int(index) + 0.5) * float(o.length[a]) / o.n, a)


def fraction(data, k: int, axis=None) -> float:
    """Cell k's place along an axis as a fraction of the box (the remembered place of a slice)."""
    st, a = open_stack(data), _axis(data, axis)
    lo, hi, _ = _span(st, a)
    box = float(st.side.get("box") or (hi - lo))
    return position(data, k, a) / box if box > 0 else 0.5


def side(st: PS.PointStack, k: int, axis=None) -> dict:
    """Stack cell k along an axis as a hi-res plane's sidecar (Explore's geometry, read-out, title and file names read
    these keys): along the stack's own axis its slice, in the slice's (u, v) orientation; across it the cut, in the
    grid's orientation (the two other axes in order)."""
    s, own = st.side, PS.AXES[st.axis]
    a = own if axis is None else int(axis)
    lo, hi, n = _span(st, a)
    spacing = (float(s["w1"]) - float(s["w0"])) / st.slices
    if a == own:
        return {"axis": s["axis"], "u_axis": s["u_axis"], "v_axis": s["v_axis"], "u0": s["u0"], "u1": s["u1"],
                "v0": s["v0"], "v1": s["v1"], "nu": st.nu, "nv": st.nv, "center": float(st.coords[k]),
                "stack": st.method, "slice": int(k), "slices": st.slices, "spacing": spacing,
                "stack_axis": s["axis"]}
    r0, r1 = [b for b in range(3) if b != a]
    (a0, b0, n0), (a1, b1, n1) = _span(st, r0), _span(st, r1)
    return {"axis": AXES[a], "u_axis": AXES[r0], "v_axis": AXES[r1], "u0": a0, "u1": b0, "v0": a1, "v1": b1,
            "nu": n0, "nv": n1, "center": position_of(st, k, a), "stack": st.method, "slice": int(k), "slices": n,
            "spacing": spacing, "stack_axis": s["axis"], "cell": [(b0 - a0) / n0, (b1 - a1) / n1, (hi - lo) / n]}


def position_of(st: PS.PointStack, k: int, a: int) -> float:
    lo, hi, n = _span(st, a)
    return float(st.coords[k]) if a == PS.AXES[st.axis] else lo + (int(k) + 0.5) * (hi - lo) / n


def _to_map(arr: np.ndarray, field: str, component: str) -> np.ndarray:
    """A stack field's values -> the map's quantity: the same as the grid's field where both exist. float32, as the
    stack stores it (half the memory of float64 for the planes Explore keeps ready: explore_ahead)."""
    if field == "dispersion":
        return np.asarray(arr, dtype=np.float32) ** 2                  # sigma_3D^2 = the trace, the grid's '.velDisp'
    if field == "caustic":
        return ((np.asarray(arr).astype(np.int64) & 3) == 3).astype(np.float32)     # both parity bits: a fold
    if arr.ndim == 3:
        comps = G.components("velocity", 3, 3)
        if component in comps[1:]:
            return np.asarray(arr[..., comps.index(component) - 1], dtype=np.float32)
        return np.sqrt((np.asarray(arr, dtype=np.float32) ** 2).sum(axis=-1))
    return np.asarray(arr, dtype=np.float32)


def _blocked(arr: np.ndarray, field: str, max_side: int = MAX_SIDE) -> tuple[np.ndarray, int]:
    """Block mean (a mask: any) down to 'max_side' pixels on the longer side; (array, factor)."""
    f = max(1, int(np.ceil(max(arr.shape) / max(1, int(max_side)))))
    if f > 1:
        n0, n1 = (arr.shape[0] // f) * f, (arr.shape[1] // f) * f
        blocks = arr[:n0, :n1].reshape(n0 // f, f, n1 // f, f)
        if field == "caustic":
            with warnings.catch_warnings():                            # a block of unwritten slices: NaN, quietly
                warnings.simplefilter("ignore", RuntimeWarning)
                arr = np.nanmax(blocks, axis=(1, 3))
        elif np.isnan(arr).any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                arr = np.nanmean(blocks, axis=(1, 3), dtype=np.float64).astype(np.float32)
        else:                                                          # (no NaN: the plain mean, several times faster)
            arr = blocks.mean(axis=(1, 3), dtype=np.float64).astype(np.float32)
    return arr, f


def _square(plane: np.ndarray, sd: dict) -> np.ndarray:
    """A cut's cells are thicker along the stack's axis than across: repeat them so the map's pixels are square
    (the canvas keeps the image's aspect), each cell shown as that many pixels."""
    d0 = (float(sd["u1"]) - float(sd["u0"])) / plane.shape[0]
    d1 = (float(sd["v1"]) - float(sd["v0"])) / plane.shape[1]
    if d0 > 1.5 * d1:
        return np.repeat(plane, int(round(d0 / d1)), axis=0)
    if d1 > 1.5 * d0:
        return np.repeat(plane, int(round(d1 / d0)), axis=1)
    return plane


def plane(data, k: int, field: str, component: str, axis=None, max_side: int = MAX_SIDE):
    """(plane[u, v] for the map, the sidecar dict of stack cell k along 'axis' (the stack's own by default), the block
    factor): the same quantity as the grid's field where both exist, as a hi-res plane's (explore.pts_plane). Across
    the stack's axis a cut, the slices not written yet blank (NaN). 'max_side': block-averaged to at most that many
    pixels a side (a quick preview while scrolling fast: 1024)."""
    st = open_stack(data)
    own = PS.AXES[st.axis]
    a = own if axis is None else int(axis)
    k = int(k)
    n = _span(st, a)[2]
    if not 0 <= k < n:
        raise ValueError(f"the stack has {AXES[a]} cells 0..{n - 1}, not {k}")
    name = FIELDS.get(field)
    if name is None or name not in st.fields:
        held = ", ".join(G.FIELD_LABELS.get(f, f) for f, s in FIELDS.items() if s in st.fields)
        raise ValueError(f"this {kind(st)} has no {field.replace('_', ' ')}; it holds {held}")
    done = st.done()
    if a == own:
        if not done[k]:
            raise ValueError(f"slice {k + 1} of this {kind(st)} is not written yet ({int(done.sum())} of {st.slices} "
                             f"are): its run is still going or was stopped; the same command goes on from where it was")
        arr, f = _blocked(_to_map(np.asarray(st.slice(name, k)), field, component), field, max_side)
        return arr.T, side(st, k), f            # [u, v], as a hi-res plane (a view: the worker's image is its rows)
    if not done.any():
        raise ValueError(f"no slice of this {kind(st)} is written yet: its run is still going or was stopped")
    if a == PS.AXES[st.side["u_axis"]]:                                # fixed u: (slices, nv), one column of each
        if not st.columns_ready(name) and st.column_cost(name) > SLOW_COLUMN:
            raise ValueError(f"{'an' if AXES[a] == 'x' else 'a'} {AXES[a]}-plane through this {kind(st)} reads the whole "
                             f"{st.column_cost(name) / 1e9:.0f} GB {name} file without its column copy: make it once "
                             f"with  python3 python/tools/stack_columns.py \"{st.path}\"  (or look along "
                             f"{st.side['v_axis']} or {st.axis})")
        raw, other = st.column(name, k), PS.AXES[st.side["v_axis"]]
    else:                                                              # fixed v: (slices, nu), one row of each
        raw, other = st.row(name, k), PS.AXES[st.side["u_axis"]]
    arr = _to_map(np.asarray(raw), field, component)
    arr[~done] = np.nan                                                # unwritten slices: no value
    if own > other:                                                    # rows = the first of the plane's axes
        arr = arr.T
    sd = side(st, k, a)
    arr, f = _blocked(arr, field, max_side)
    return _square(arr, sd), sd, f


def where(sd: dict, units=None, factor: int = 1) -> str:
    """The title's place of a stack plane: 'exact stack: z = 37.52 Mpc (slice 348 of 1024), 4096×4096 cells ...', or
    across the slices 'exact stack across its z-slices: x = 55.36 Mpc (2049 of 4096), 4096×1024 cells of ...'."""
    c, unit = float(sd.get("center", 0.0)), "Mpc"
    if units is not None and sd.get("axis") in AXES:
        c, unit = units(AXES.index(sd["axis"]), c)
    exact = sd.get("stack") == "exact"
    what = "exact" if exact else "point"
    shown = f" (shown {factor}×{factor}-averaged)" if factor > 1 else ""
    if sd.get("cell"):                                                 # a cut across the slices
        d = [float(x) * 1000 for x in sd["cell"]]
        return (f"{what} stack across its {sd.get('stack_axis')}-slices: {sd.get('axis')} = {c:.2f} {unit} "
                f"({int(sd['slice']) + 1} of {int(sd['slices'])}), {sd['nu']}×{sd['nv']} "
                f"{'cells' if exact else 'points'}{shown}, "
                + (f"exact averages over cells of {d[0]:.0f}×{d[1]:.0f} kpc, {d[2]:.0f} kpc thick" if exact
                   else f"{d[0]:.0f}×{d[1]:.0f} kpc apart, point evaluation"))
    return (f"{what} stack: {sd.get('axis')} = {c:.2f} {unit} (slice {int(sd['slice']) + 1} "
            f"of {int(sd['slices'])}), {sd['nu']}×{sd['nv']} {'cells' if exact else 'points'}" + shown
            + (f", exact averages over {float(sd['spacing']) * 1000:.0f} kpc slabs" if exact else ", point evaluation"))
