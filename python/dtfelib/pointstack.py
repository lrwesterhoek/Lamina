"""STACKS of image planes ('lamina stack' writes them): 'slices' parallel planes of nu x nv pixels through
the box, or through a slab of it. A point stack ('method' "point") holds the phase-space fields evaluated at every pixel
centre by the query server, the same point evaluation as a '--sample-points' image plane (dtfelib.pointeval), for a whole
volume; an exact stack ('method' "exact") holds each pixel's EXACT cell average over the pixel x pixel x slice-spacing
cell (the Exact deposit of the '_a' grids), so its slabs tile the volume and a mean over slices is the slab's average.

A stack is a folder holding one raw little-endian array per field, C order (slices, nv, nu[, components]), memory-mapped by
the readers, beside 'stack.json' (the geometry, the fields, the server's options) and 'done.u8' (one byte per slice, 1 once
the slice is written). A stack still being written is readable: an unfinished slice reads as zeros and done() says which.

    from dtfelib.pointstack import PointStack
    st = PointStack("<snapdir>/pointeval_stack_z4096x512")
    rho = st.slice("density", 255)             # (nv, nu) float32, rho/rho_bar
    side = st.cut("density", v=0.5)            # (slices, nu): the perpendicular plane through the stack at v = half way
    slab = st.project("density", 240, 272)     # (nv, nu): the mean over slices 240..271, a thick-slab map

An exact stack is a whole 3D grid of cells (nu x nv x slices), so a plane through it along either other axis is a cut of
that grid: row(name, j) at fixed v reads one row of every slice (fast), column(name, i) at fixed u one value per row of
every slice, which in the slice layout reads the whole file. 'lamina columns <stack folder>' writes a
COLUMN COPY of a field beside it, '<file>.cols' in C order (nu, slices, nv[, components]), so a column is one contiguous
read; 'columns.json' records the slices written when it was made, and the copy is used only while that is still so.

Stream counts are stored as uint16. A count above 65535 (the cores of massive halos at fine resolution) is stored as
65535 in 'streams.u16', and its exact value is kept in 'streams.u16.over' beside it: records of (the cell's flat index in
the (slices, nv, nu) array as uint64, the count as uint32), appended as slices are written. slice(), row(), column() and
project() put the exact counts in (as uint32) when the stack has that file; array() is the stored, capped values.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

FORMAT = "lamina-pointstack-1"
SIDECAR = "stack.json"
DONE = "done.u8"
AXES = {"x": 0, "y": 1, "z": 2}

#: field -> (file name, numpy dtype, components, unit, meaning). The names follow dtfelib.pointeval.STYLES, so a stack
#: slice renders exactly like a '--sample-points' plane.
FIELDS = {
    "density":   ("density.f32",   "<f4", 1, "rho/rho_bar", "the total density over the streams"),
    "streams":   ("streams.u16",   "<u2", 1, "",            "the stream count (above 65535: exact in its .over file)"),
    "caustic":   ("caustic.u8",    "u1",  1, "",            "caustic mask, the bits of '.causticClass' (both parity bits: on a fold)"),
    "velocity":  ("velocity.f32",  "<f4", 3, "km/s",        "the streams' plain mean peculiar velocity"),
    "dispTrace": ("dispTrace.f32", "<f4", 1, "km/s",        "sigma_3D, the square root of the dispersion tensor's trace"),
    "velDiv":    ("velDiv.f32",    "<f4", 1, "km/s/Mpc",    "the divergence of the streams' mean velocity gradient"),
}
DEFAULT_FIELDS = ("density", "streams", "caustic")
COLUMNS = "columns.json"             # the column copies' record ('lamina columns')
COLUMN_SUFFIX = ".cols"              # '<field file>.cols': the field in (nu, slices, nv[, components]) order
STREAMS_MAX = 65535                  # the largest count streams.u16 holds; larger ones go to its overflow file
OVERFLOW_SUFFIX = ".over"            # '<streams file>.over': the exact counts above STREAMS_MAX
OVERFLOW_DTYPE = np.dtype([("i", "<u8"), ("v", "<u4")])     # (flat index in (slices, nv, nu), the count)
#: what a field holds in an exact stack (the cell averages of PS-DTFE's '--exact' '_a' grids)
EXACT_MEANING = {
    "density":   "the exact average of the total density over the cell",
    "streams":   "the cell's stream count (the '_a' grid's '.a_streams'; above 65535 exact in its .over file)",
    "caustic":   "caustic mask of the cell, the bits of '.causticClass' (both parity bits: a fold crosses it)",
    "velocity":  "the cell's exact average velocity, peculiar (the '_a' grid's volume-weighted moment)",
    "dispTrace": "sigma_3D of the cell, the square root of the '_a' dispersion's trace",
    "velDiv":    "the mean flow's divergence in the cell (exact face sums, '--face-gradient')",
}


def meaning(name: str, method: str = "point") -> str:
    """What field 'name' holds in a stack made by 'method' ("point" or "exact")."""
    return EXACT_MEANING[name] if method == "exact" else FIELDS[name][4]


def plane_axes(axis: str) -> tuple[int, int, int]:
    """(w, u, v) axis indices of a plane perpendicular to 'axis': cyclic, as 'lamina plane' (z -> x, y)."""
    w = AXES[axis]
    return w, (w + 1) % 3, (w + 2) % 3


def slice_coords(w0: float, w1: float, n: int) -> np.ndarray:
    """The n slice positions across [w0, w1]: cell centres, so n = 512 over the box puts slice k at the centre of cell k
    of a 512^3 grid."""
    return w0 + (np.arange(n) + 0.5) * (w1 - w0) / n


def field_bytes(name: str, slices: int, nv: int, nu: int) -> int:
    _, dt, comps, _, _ = FIELDS[name]
    return slices * nv * nu * comps * np.dtype(dt).itemsize


def field_shape(name: str, slices: int, nv: int, nu: int) -> tuple:
    comps = FIELDS[name][2]
    return (slices, nv, nu) + ((comps,) if comps > 1 else ())


class PointStack:
    """A stack folder (see the module docstring), read-only."""

    def __init__(self, path):
        self.path = Path(path)
        side = json.loads((self.path / SIDECAR).read_text())
        if side.get("format") != FORMAT:
            raise ValueError(f"{self.path / SIDECAR} is not a {FORMAT} sidecar")
        self.side = side
        self.axis = side["axis"]
        self.slices, self.nv, self.nu = int(side["slices"]), int(side["nv"]), int(side["nu"])
        self.fields = list(side["fields"])
        self.coords = np.asarray(side["slice_coords"], dtype=np.float64)
        self.redshift = side.get("redshift")
        self.method = side.get("method", "point")
        self._maps = {}

    # ------------------------------------------------------------------ layout
    @property
    def extent(self) -> list:
        """[u0, u1, v0, v1] of a slice, for imshow(origin='lower')."""
        s = self.side
        return [s["u0"], s["u1"], s["v0"], s["v1"]]

    @property
    def axes(self) -> tuple[str, str, str]:
        """(w, u, v) axis names: the stack runs along w, a slice's columns along u, its rows along v."""
        return self.side["axis"], self.side["u_axis"], self.side["v_axis"]

    def done(self) -> np.ndarray:
        """Boolean (slices,): which slices are written."""
        d = np.fromfile(self.path / DONE, dtype=np.uint8)
        return d[: self.slices].astype(bool) if d.size >= self.slices else np.zeros(self.slices, bool)

    @property
    def complete(self) -> bool:
        return bool(self.done().all())

    def available(self) -> list:
        out = list(self.fields)
        if "velocity" in out:
            out.append("speed")
        return out

    def array(self, name: str) -> np.memmap:
        """The whole field as stored, memory-mapped read-only: (slices, nv, nu[, 3]) (streams capped at STREAMS_MAX:
        the exact larger counts are overflow())."""
        if name not in self.fields:
            raise KeyError(f"the stack has no {name!r}; it holds {', '.join(self.fields)}")
        if name not in self._maps:
            fname, dt = FIELDS[name][0], FIELDS[name][1]
            self._maps[name] = np.memmap(self.path / fname, dtype=dt, mode="r",
                                         shape=field_shape(name, self.slices, self.nv, self.nu))
        return self._maps[name]

    def _derived(self, name: str, sel) -> np.ndarray:
        if name == "speed":
            v = np.asarray(self.array("velocity")[sel], dtype=np.float32)
            return np.sqrt((v ** 2).sum(axis=-1))
        return np.asarray(self.array(name)[sel])

    # ------------------------------------------------------------------ stream counts above STREAMS_MAX
    def overflow(self, name: str = "streams"):
        """The exact counts above STREAMS_MAX: (flat indices in (slices, nv, nu), sorted, as int64; counts as uint32),
        or None when the stack has none (no overflow file). A cell written twice (a slice run again after a stop)
        keeps its last record."""
        if name != "streams" or "streams" not in self.fields:
            return None
        path = self.path / (FIELDS["streams"][0] + OVERFLOW_SUFFIX)
        try:
            st = path.stat()
        except OSError:
            return None
        key = (st.st_size, st.st_mtime_ns)
        hit = self._maps.get(OVERFLOW_SUFFIX)
        if hit is not None and hit[0] == key:
            return hit[1]
        rec = np.fromfile(path, dtype=OVERFLOW_DTYPE, count=st.st_size // OVERFLOW_DTYPE.itemsize)
        idx = rec["i"].astype(np.int64)[::-1]                 # the last record of a cell first ...
        idx, first = np.unique(idx, return_index=True)         # ... is the one np.unique keeps (sorted by index)
        out = (idx, rec["v"][::-1][first].astype(np.uint32))
        self._maps[OVERFLOW_SUFFIX] = (key, out)
        return out

    def _exact(self, name: str, arr: np.ndarray, k=None, j=None, i=None) -> np.ndarray:
        """Stream counts with the exact values above STREAMS_MAX put in (uint32), for slice k (nv, nu), row j
        (slices, nu) or column i (slices, nv); other fields, and stacks without an overflow file, as they are."""
        ov = self.overflow(name) if name == "streams" else None
        if ov is None:
            return arr
        idx, val = ov
        out = arr.astype(np.uint32)
        plane = self.nv * self.nu
        if k is not None:
            lo, hi = np.searchsorted(idx, [int(k) * plane, (int(k) + 1) * plane])
            out.reshape(-1)[idx[lo:hi] - int(k) * plane] = val[lo:hi]
        elif j is not None:
            sel = (idx // self.nu) % self.nv == int(j)
            out[idx[sel] // plane, idx[sel] % self.nu] = val[sel]
        elif i is not None:
            sel = idx % self.nu == int(i)
            out[idx[sel] // plane, (idx[sel] // self.nu) % self.nv] = val[sel]
        return out

    def _read(self, fname: str, shape: tuple, dt, offsets, step: int) -> np.ndarray:
        """Read len(offsets) runs of 'step' bytes at those byte offsets of file 'fname' straight into one array of
        'shape' (one read call per run: far faster than faulting a memory map's pages in, on an external disk)."""
        out = np.empty(shape, dtype=dt)
        buf = memoryview(out.reshape(-1).view(np.uint8))
        fd = os.open(self.path / fname, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            for n, off in enumerate(offsets):
                piece = buf[n * step:(n + 1) * step]
                got = os.preadv(fd, [piece], int(off)) if hasattr(os, "preadv") else None
                if got is None and hasattr(os, "readv"):
                    os.lseek(fd, int(off), os.SEEK_SET)
                    got = os.readv(fd, [piece])
                if got is None:                 # (Windows: neither call)
                    os.lseek(fd, int(off), os.SEEK_SET)
                    data = os.read(fd, step)
                    got = len(data)
                    piece[:got] = data
                if got < step:                  # past the end of a file still growing: zeros, as the map reads
                    piece[got:] = b"\0" * (step - got)
        finally:
            os.close(fd)
        return out

    def _base(self, name: str) -> tuple:
        base = "velocity" if name == "speed" else name
        if base not in self.fields:
            raise KeyError(f"the stack has no {base!r}; it holds {', '.join(self.fields)}")
        fname, dt, comps = FIELDS[base][0], np.dtype(FIELDS[base][1]), FIELDS[base][2]
        return base, fname, dt, comps

    @staticmethod
    def _speed(name: str, arr: np.ndarray) -> np.ndarray:
        if name == "speed":
            v = np.asarray(arr, dtype=np.float32)
            return np.sqrt((v ** 2).sum(axis=-1))
        return arr

    # ------------------------------------------------------------------ views
    def slice(self, name: str, k: int) -> np.ndarray:
        """Slice k of a field, (nv, nu[, 3]) (rows along v): one read."""
        base, fname, dt, comps = self._base(name)
        shape = (self.nv, self.nu) + ((comps,) if comps > 1 else ())
        step = self.nv * self.nu * comps * dt.itemsize
        return self._exact(name, self._speed(name, self._read(fname, shape, dt, [int(k) * step], step)), k=k)

    def row(self, name: str, j: int) -> np.ndarray:
        """Row j (fixed v) of every slice: (slices, nu[, 3]), the plane through the stack along u. One read per slice."""
        base, fname, dt, comps = self._base(name)
        step = self.nu * comps * dt.itemsize
        per = self.nv * step
        shape = (self.slices, self.nu) + ((comps,) if comps > 1 else ())
        return self._exact(name, self._speed(name, self._read(fname, shape, dt,
                                                              [k * per + int(j) * step for k in range(self.slices)],
                                                              step)), j=j)

    def _done_key(self) -> str:
        return hashlib.sha1(self.done().tobytes()).hexdigest()

    def columns_ready(self, name: str) -> bool:
        """Whether field 'name' has a column copy made with the slices written now (write_columns)."""
        base = "velocity" if name == "speed" else name
        try:
            rec = json.loads((self.path / COLUMNS).read_text())
        except (OSError, ValueError):
            return False
        ent = rec.get("fields", {}).get(base)
        return bool(ent) and ent.get("done") == self._done_key() and \
            (self.path / (FIELDS[base][0] + COLUMN_SUFFIX)).is_file()

    def column(self, name: str, i: int) -> np.ndarray:
        """Column i (fixed u) of every slice: (slices, nv[, 3]), the plane through the stack along v. From the column
        copy when it is current (one contiguous read), else out of the slices (which reads the whole field file)."""
        i = int(i)
        if self.columns_ready(name):
            base, fname, dt, comps = self._base(name)
            step = self.slices * self.nv * comps * dt.itemsize
            shape = (self.slices, self.nv) + ((comps,) if comps > 1 else ())
            return self._exact(name, self._speed(name, self._read(fname + COLUMN_SUFFIX, shape, dt, [i * step], step)),
                               i=i)
        return self._exact(name, self._derived(name, (slice(None), slice(None), i)), i=i)

    def column_cost(self, name: str) -> int:
        """Bytes a column read touches: one column's own size with a current column copy, else the whole field file."""
        base = "velocity" if name == "speed" else name
        if self.columns_ready(name):
            return field_bytes(base, self.slices, self.nv, 1)
        return field_bytes(base, self.slices, self.nv, self.nu)

    def index_of(self, w: float) -> int:
        """The slice nearest the position w along the stack's axis."""
        return int(np.argmin(np.abs(self.coords - float(w))))

    def cut(self, name: str, u: float | None = None, v: float | None = None) -> np.ndarray:
        """The plane through the stack perpendicular to a slice: at the fraction v of the slice's height a (slices, nu)
        image (rows = slices), or at the fraction u of its width a (slices, nv) one. Reads one row or column per slice."""
        if (u is None) == (v is None):
            raise ValueError("give exactly one of u or v (a fraction 0..1 of the slice's width or height)")
        if v is not None:
            return self.row(name, min(self.nv - 1, max(0, int(float(v) * self.nv))))
        return self.column(name, min(self.nu - 1, max(0, int(float(u) * self.nu))))

    def project(self, name: str, k0: int = 0, k1: int | None = None) -> np.ndarray:
        """The mean of a field over slices k0..k1-1 (written ones only): with closely spaced slices the slab's volume
        average, a projected map (an exact stack's density: the slab's exact average). The caustic mask is OR-ed, as a
        bitmask must never be averaged; the dispersion is the slab's over its mass (_project_dispersion)."""
        k1 = self.slices if k1 is None else int(k1)
        ks = [k for k in range(int(k0), k1) if self.done()[k]]
        if not ks:
            raise ValueError(f"no written slice in {k0}..{k1 - 1}")
        if name == "caustic":
            out = np.zeros((self.nv, self.nu), np.uint8)
            for k in ks:
                out |= self.slice(name, k)
            return out
        if name == "dispTrace":
            return self._project_dispersion(ks)
        acc = None
        for k in ks:
            s = self.slice(name, k).astype(np.float64)
            acc = s if acc is None else acc + s
        return (acc / len(ks)).astype(np.float32)

    def _project_dispersion(self, ks: list) -> np.ndarray:
        """sigma_3D of the slab over its mass, as the coarse copies and the 3D view average the dispersion:
        sqrt(sum rho (sigma^2 + |v - V|^2) / sum rho) along each pixel's column, V its density-weighted velocity (a stack
        without velocity: sqrt(sum rho sigma^2 / sum rho); without density, or a column without mass: the root of the
        plain mean of sigma^2)."""
        shape = (self.nv, self.nu)
        has_den, has_vel = "density" in self.fields, "velocity" in self.fields and "density" in self.fields
        m, plain, w = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        big_v = None
        if has_vel:
            p = np.zeros(shape + (3,))
            for k in ks:
                rho = self.slice("density", k).astype(np.float64)
                m += rho
                p += rho[..., None] * self.slice("velocity", k)
            with np.errstate(invalid="ignore", divide="ignore"):
                big_v = np.where(m[..., None] > 0, p / m[..., None], 0.0)
            del p
            m[:] = 0.0
        for k in ks:
            s2 = np.square(self.slice("dispTrace", k).astype(np.float64))
            plain += s2
            if has_den:
                rho = self.slice("density", k).astype(np.float64)
                m += rho
                if big_v is not None:
                    dv = self.slice("velocity", k) - big_v
                    s2 = s2 + (dv * dv).sum(axis=-1)
                w += rho * s2
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(m > 0, w / m, plain / len(ks)) if has_den else plain / len(ks)
        return np.sqrt(np.maximum(out, 0.0)).astype(np.float32)

    def __repr__(self) -> str:
        n = int(self.done().sum())
        return (f"PointStack({self.path.name}: {self.method}, {self.slices} x {self.nu} x {self.nv}, axis {self.axis}, "
                f"{n}/{self.slices} slices written, fields {', '.join(self.fields)})")


def find_stacks(snapdir) -> list:
    """The stack folders in a snapshot folder (point and exact ones with a readable sidecar), sorted by name."""
    out = []
    folders = list(Path(snapdir).glob("pointeval_stack_*")) + list(Path(snapdir).glob("exact_stack_*"))
    for p in sorted(folders):
        try:
            out.append(PointStack(p))
        except (OSError, ValueError, KeyError):
            continue
    return out
