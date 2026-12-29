"""Grids held against others: the engines' suites against stored ones (tests/golden/grids/<suite>.npz), against a brute force's
(_ps_moments_ref.py, _std_moments_ref.py) or another run's, and any two outputs (tests/_compare_grids.py).

The measure is one for all: the difference cell by cell over the rms of the field that it is held against ('own': over the cell's own
value; 'count': how many cells differ, for flags and classes). No averages over blocks: they hide mass that moved to the next cell.
tests/compare_grids_test.py holds that each kind of comparison turns red when a cell's mass moves to its neighbour, a tile is
missing or a plane comes twice.

Stored are whole grids, of small boxes, or of a larger one the sums of every plane and some planes whole. They come from the programs of
tree 648db39e, whose grids were made in partitions, on CGAL's tessellations or on flat meshes: each suite says which it asked for. They are
the witness of the sweeps that took their place, so 'python tests/<suite>.py --write' adds what is missing and leaves the rest; name a key
after it to write that one again, and say in the commit why."""
import sys
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent / "golden" / "grids"
OWN, FINE, BITS = 20, 17, 14        # a stored number is within 2^-21 of itself ('own'), or 2^-18 ('fine') or 2^-15 of the field's rms
EDGE = 1 + np.modf(np.arange(1 << 20) * 0.6180339887498949)[0]        # the weights of a plane's second sum: no two cells near each other alike


def size_of(a):
    """The rms of a field, over all its parts."""
    return float(np.sqrt(np.mean(np.square(a, dtype=float)))) if a.size else 0.0


def off(want, got, measure="rms", unit=None):
    """How far 'got' is from 'want' ([x][y][z] or [x][y][z][part]): (rms, largest, where the largest is). unit: another field's rms."""
    want, got = np.asarray(want, float), np.asarray(got, float)
    if want.shape != got.shape:
        return np.inf, np.inf, f"{got.shape} for {want.shape}"
    d = np.abs(got - want)
    d = np.where(np.isnan(want) & np.isnan(got), 0.0, np.where(np.isnan(d), np.inf, d))
    if measure == "count":
        n = float((d > 0).sum())
        return n, n, str(np.unravel_index(int(np.argmax(d)), d.shape))
    if measure == "own":
        d = d / np.maximum(np.abs(want), 1e-30)
        d = np.where((want == 0) & (got == 0), 0.0, d)
    else:
        d = d / (unit or size_of(np.where(np.isfinite(want), want, 0.0)) or 1.0)
    return float(np.sqrt(np.mean(d * d))), float(d.max(initial=0.0)), str(tuple(int(i) for i in np.unravel_index(int(np.argmax(d)), d.shape))) if d.size else ""


def close(want, got, limits, units={}):
    """Fields by their names against others: (all within their limits, a line that says how far). limits(name): the measure, the largest
    difference of a cell that may be, and that of the rms. units: the rms of the whole field where 'want' is a part of one."""
    ok, told = bool(want), [f"no {k}" for k in want if k not in got] or ([] if want else ["nothing to hold it against"])
    ok = ok and want.keys() <= got.keys()
    for name in want.keys() & got.keys():
        measure, most, most_rms = limits(name)
        rms, largest, where = off(want[name], got[name], measure, units.get(name))
        fine = largest <= most and (measure == "count" or rms <= most_rms)
        ok = ok and fine
        line = f"{name} {largest:.0f} of {np.size(want[name])}" if measure == "count" and np.isfinite(largest) else f"{name} {largest:.1e}"
        told.append(line if fine else line + f" at {where}, rms {rms:.1e} (up to {most:g}, {most_rms:g})")
    return ok, ", ".join(sorted(told))


def parts(g):
    """The divergence, shear (without its trace) and vorticity of a velocity gradient [..][3][3], as the program has them"""
    trace = np.trace(g, axis1=1, axis2=2)
    s = (g + np.swapaxes(g, 1, 2)) / 2
    shear = np.stack([s[:, 0, 0] - trace / 3, s[:, 0, 1], s[:, 0, 2], s[:, 1, 1] - trace / 3, s[:, 1, 2]], 1)
    return trace, shear, np.stack([(g[:, i, j] - g[:, j, i]) / 2 for i, j in ((0, 1), (0, 2), (1, 2))], 1)


def followers(grids):
    """The files that follow from some of these grids [x][y][z][part], by their names: the parts of a velocity gradient, the trace of a
    dispersion"""
    out = {}
    for name, a in grids.items():
        start, found, end = name.partition("velGrad")
        if found and a.ndim == 4:
            for part, b in zip(("velDiv", "velShear", "velVort"), parts(a.astype(float).reshape(-1, 3, 3))):
                out[start + part + end] = b.reshape(*a.shape[:3], -1)
        if name == "a_velDispTensor" and a.ndim == 4:
            out["a_velDisp"] = a[..., [0, 3, 5]].astype(float).sum(-1, keepdims=True)
    return out


def plane_sums(a):
    """Of each plane along x, then y, then z: the sum of its cells and one with a weight for each cell, by part. [plane][2][part]"""
    a = np.asarray(a, float)
    a = a.reshape(*a.shape[:3], -1)
    out = []
    for axis in range(3):
        p = np.moveaxis(a, axis, 0).reshape(a.shape[axis], -1, a.shape[3])
        out.append(np.stack([p.sum(1), np.einsum("ijk,j->ik", p, EDGE[:p.shape[1]])], 1))
    return np.concatenate(out)


def off_sums(want, got, shape, rms=None):
    """How far two plane_sums are from each other: the largest difference, over what every cell of the plane off by the rms would give
    with signs at random (a cell with one rms too much is 1 / sqrt(cells of a plane)); without an rms over the plane's own sum, as a
    density's cells are off by a part of themselves."""
    if want.shape != got.shape:
        return np.inf
    if rms is None:
        return float((np.abs(want - got) / np.maximum(np.abs(want), 1e-30)).max())
    cells = np.repeat([shape[1] * shape[2], shape[0] * shape[2], shape[0] * shape[1]], shape[:3])
    return float((np.abs(want - got).max((1, 2)) / (np.sqrt(cells) * (rms or 1.0))).max())


# ---------------------------------------------------------------- the stored ones
def shorten(a, bits):
    """32-bit numbers with the last digits dropped: 'bits' of each number itself (OWN), or down to 2^-bits of the field's rms"""
    a = np.asarray(a, "<f4").astype(float)
    step = 2.0 ** (np.floor(np.log2(np.maximum(np.abs(a), 1e-300) if bits == OWN else max(size_of(a), 1e-300))) - bits)
    return (np.rint(a / step) * step).astype("<f4")


def pack(a):
    """The bytes of 32-bit numbers [x][y][z][part], part by part, all the first bytes, then all the second ones, ...: two thirds of the size
    once they are compressed"""
    return np.frombuffer(np.moveaxis(a, 3, 0).astype("<f4").tobytes(), np.uint8).reshape(-1, 4).T.copy()


def unpack(b, shape):
    return np.moveaxis(np.frombuffer(b.T.tobytes(), "<f4").reshape(shape[3], *shape[:3]), 0, 3)


class Stored:
    """The answers of one suite. 'write': the words after its option --write (told or found on the command line), keys to be stored anew
    beside those that are missing; None without the option."""

    def __init__(self, suite, write=None):
        if write is None and "--write" in sys.argv:
            write = [a for a in sys.argv[sys.argv.index("--write") + 1:] if not a.startswith("-")]
        self.path = FOLDER / f"{suite}.npz"
        self.suite, self.write, self.again = suite, write is not None, write or []
        self.want = {}
        if self.path.is_file():
            with np.load(self.path) as f:
                self.want = {k: f[k] for k in f.files}
        self.got, self.asked = {}, set()

    def writing(self, key):
        """Whether the grids at hand are to be stored under a key: the first ones asked for under it"""
        return self.write and f"{key}/box" not in self.got and (key in self.again or f"{key}/box" not in self.want)

    def keep(self, key, grids, box=0, planes=None, own=(), fine=()):
        """Store fields under a key: whole ones, or with 'planes' (along x) the sums of every plane and those planes; of the ones that
        follow from another only the names. box: the checksum of the particles; own, fine: the fields that keep more digits."""
        for k in [k for k in self.want if k.startswith(key + "/")]:
            del self.want[k]
        follow = sorted(followers(grids).keys() & grids.keys())
        new = {f"{key}/box": np.array([box], np.uint32), f"{key}/follow": np.array(follow, "U32")}
        for name, a in grids.items():
            if name in follow:
                continue
            a = np.asarray(a)
            a = a.reshape(*a.shape, *([1] * (4 - a.ndim)))
            some = a if planes is None else a[list(planes)]
            new[f"{key}/{name}"] = pack(shorten(some, OWN if name in own else FINE if name in fine else BITS))
            new[f"{key}/{name}/shape"] = np.array(a.shape, np.int32)
            if planes is not None:
                new[f"{key}/{name}/planes"] = np.array(planes, np.int32)
                new[f"{key}/{name}/sums"] = plane_sums(a).astype("<f8" if name in own else "<f4")
                new[f"{key}/{name}/rms"] = np.array([size_of(a)])
        self.want.update(new)
        self.got.update(new)

    def missing(self, key, box=None):
        """Why nothing can be held against a key; '' where it can. box: the particles' checksum."""
        self.asked.add(key)
        if f"{key}/box" not in self.want:
            return f"nothing stored under {key!r} in {self.path.name} (python tests/{self.suite}.py --write)"
        if box is not None and int(self.want[f"{key}/box"][0]) != box:
            return "the box itself is another one than the stored answer's: do numpy's random numbers differ?"
        return ""

    def files(self, key):
        """The files that a key holds: (those stored, those that follow from them)"""
        return [k.split("/")[1] for k in self.want if k.startswith(key + "/") and k.endswith("/shape")], list(map(str, self.want[f"{key}/follow"]))

    def whole(self, key):
        """The whole fields stored under a key, [x][y][z][part], and those that follow from them"""
        stored, follow = self.files(key)
        out = {name: unpack(self.want[f"{key}/{name}"], self.want[f"{key}/{name}/shape"]) for name in stored}
        return {**out, **{name: a for name, a in followers(out).items() if name in follow}}

    def hold(self, key, grids, limits, only=None, block=None, sums=1e-4, own_sums=3e-6):
        """A run's grids against the ones stored under a key ('only': these files; else each of its files, and no other), as close(). block:
        the run made this part of the grid. Where the sums of all planes are stored and some planes whole, the files that follow from another
        are held against what the run's own gives. sums: the limit of off_sums in the field's rms (numbers that are all rounded one way add
        up to 3e-5 on 64 x 64 cells); own_sums: in the plane's own sum, for the fields that limits() holds by their cells' own values."""
        stored, follow = self.files(key)
        strangers = (set(only) if only else grids.keys()) - {*stored, *follow}
        if strangers:
            return False, f"not among the stored: {sorted(strangers)}"
        if f"{key}/{stored[0]}/planes" not in self.want:
            want = {k: a for k, a in self.whole(key).items() if not only or k in only}
            units = {k: size_of(a) for k, a in want.items()}
            return close({k: a[np.ix_(*block)] for k, a in want.items()} if block else want, grids, limits, units)
        want, now, worst, told, made = {}, dict(grids), 0.0, [], followers(grids)
        for name in only or [*stored, *follow]:
            entry, a = f"{key}/{name}", grids.get(name)
            if a is None or name in follow:
                want[name] = made.get(name, 0)
                continue
            shape, planes = tuple(self.want[f"{entry}/shape"]), self.want[f"{entry}/planes"]
            a = np.asarray(a).reshape(shape) if np.size(a) == np.prod(shape) else np.full(shape, np.nan)
            want[name], now[name] = unpack(self.want[entry], (len(planes), *shape[1:])), a[planes]
            rms, most = (None, own_sums) if limits(name)[0] == "own" else (float(self.want[f"{entry}/rms"][0]), sums)
            far = off_sums(self.want[f"{entry}/sums"], plane_sums(a), shape, rms)
            worst = max(worst, far / most) if far == far else np.inf
            if not far <= most:
                told.append(f"{name} {far:.1e} (up to {most:g})")
        ok, line = close(want, now, limits)
        return ok and not told, f"{line}; the sums of all planes " + (", ".join(told) or f"at {worst:.2f} of their limits")

    def finish(self):
        """At the end of a suite: the file written, or the keys that no check asked for (as a line, '' if none)."""
        if self.write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.path, **dict(sorted(self.want.items())))
            print(f"written: {self.path.name}, {len({k.split('/')[0] for k in self.got})} answers, {self.path.stat().st_size / 1e6:.2f} MB in all")
            return ""
        left = sorted({k.split("/")[0] for k in self.want} - self.asked)
        return f"stored, but asked for by no check: {left}" if left else ""
