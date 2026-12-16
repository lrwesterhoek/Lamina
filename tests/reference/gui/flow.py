"""Flow lines over an Explore map: where the matter on the slice streams, at one snapshot and across the redshifts of
one simulation. Pure numpy and matplotlib (no Qt): explore_flow.py runs compute() on a worker thread and draws what it
returns.

Three kinds, all of the mean velocity v (peculiar km/s) of the outputs' velocity grids:
  streamlines  the lines along the in-plane velocity on the slice, at the snapshot shown: the arrows' field drawn as
               evenly spaced lines (matplotlib's streamplot), an arrow halfway along each;
  path lines   the trajectories of matter: seeds on the slice at the snapshot shown, carried through the velocity of
               every snapshot between it and another redshift (forward or back in time), in 3D, drawn projected on
               the slice from the earlier end (faint) to the later one (arrow);
  streaklines  the matter that passes fixed points of the slice: released from each seed all through those snapshots
               and drawn as it lies at the later one, newest at the seed (dot), oldest at the far end (arrow) -- the
               line a dye released at the seed would draw.
In a steady flow the three coincide; where they differ, the flow changed between the snapshots.

Comoving positions x (Mpc) move with dx/da = v / (a^2 H(a)). Between two snapshots that rate is interpolated linearly
in a (linear theory keeps it at dD/da times the displacement: constant while matter dominates, slowly falling once
Lambda does), in space trilinearly on the flow grid: the velocity block-averaged to at most FLOW_N cells a side, read
from the output's coarse copy where one holds the velocity (dtfelib.io.coarse_files), else from the grid itself in
slabs (a 1024^3 velocity grid is a 12.9 GB pass: its flow grid is then kept in the user cache, CACHE_DIR, for the next
time). Periodic boxes wrap; in a non-periodic one a line stops at the box's face. Steps of RK2 (midpoint) move the
matter at most CFL flow cells."""

from __future__ import annotations

import hashlib
import itertools
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

import grids as G
from dtfelib.io import COARSE_LEVELS

MODES = ("stream", "path", "streak")
FLOW_N = 256                # the flow grid's cells a side at most (a coarse256 copy is read as it is)
SLAB_BYTES = 256 << 20      # a full grid is averaged this many bytes of x-layers at a time
CACHE_MIN_BYTES = 512 << 20  # a flow grid averaged from a full grid of at least this many bytes is kept on disk
CACHE_DIR = None            # where those are kept: None = the user cache (tests pin a temp one)
CFL = 0.5                   # a step moves matter at most this many flow cells
MAX_STEPS = 6000            # a path's steps, all its intervals together (a coarser step past this)
PATH_POINTS = 96            # the points a path line keeps (evenly in its steps)
RELEASES = 40               # a streakline's release times (evenly in a)
STREAM_SAMPLES = 160        # streamlines: the in-plane field sampled on this many points a side of the window
ALPHA = {"stream": (0.85, 0.85), "path": (0.2, 1.0), "streak": (1.0, 0.3)}   # a line's opacity at its start, its end
BANDS = 5                   # a line drawn in this many pieces of one opacity each (start -> end)


def flow_memo_bytes() -> int:
    """The memory the flow grids kept between requests may take: an eighth of the machine's, 1 to 4 GB."""
    try:
        ram = G.machine_ram_bytes()
    except Exception:
        ram = 16 << 30
    return int(min(4e9, max(1e9, ram / 8)))


# ---------------------------------------------------------------------- the cosmology
def cosmology(o) -> dict:
    """{'H0' (km/s/Mpc, h-free: 100 h), 'Om', 'OL'} of an output: its snapshot header's HubbleParam, Omega0 and
    OmegaLambda where it has them, else config.COSMOLOGY (IllustrisTNG's Planck 2015)."""
    memo = getattr(o, "_flow_cosmo", None)
    if memo is not None:
        return memo
    out = None
    src = G.snapshot_file(o)
    if src and str(src).endswith((".hdf5", ".h5")):
        try:
            import h5py
            with h5py.File(src, "r") as f:
                a = f["Header"].attrs
                if "Omega0" in a and "HubbleParam" in a:
                    om = float(a["Omega0"])
                    ol = float(a["OmegaLambda"]) if "OmegaLambda" in a else 1.0 - om
                    h = float(a["HubbleParam"])
                    if 0.0 < om <= 1.5 and 0.1 < h < 2.0:
                        out = {"H0": 100.0 * h, "Om": om, "OL": ol}
        except Exception:
            out = None
    if out is None:
        from dtfelib import config
        c = config.COSMOLOGY
        out = {"H0": float(c["H0"]), "Om": float(c["Omega_m"]), "OL": float(c["Omega_Lambda"])}
    try:
        o._flow_cosmo = out
    except AttributeError:
        pass
    return out


def hubble_rate(a, cosmo: dict):
    """H(a) in km/s/Mpc (radiation left out: negligible after z ~ 100)."""
    a = np.asarray(a, dtype=np.float64)
    ok = 1.0 - cosmo["Om"] - cosmo["OL"]
    return cosmo["H0"] * np.sqrt(cosmo["Om"] / a ** 3 + ok / a ** 2 + cosmo["OL"])


# ---------------------------------------------------------------------- one snapshot's velocity: the flow grid
class FlowGrid:
    """The velocity of one output on the flow grid: v of shape (m,)*d + (d,), float32 peculiar km/s, at cell centres
    lo + (i + 0.5) * h; 'a' its scale factor, 'periodic' whether the box wraps."""

    def __init__(self, v: np.ndarray, lo, length, a: float, periodic: bool = True, z: float | None = None,
                 source: str = ""):
        self.v = v
        self.d = v.ndim - 1
        self.m = int(v.shape[0])
        self.lo = np.asarray(lo, float)[: self.d]
        self.length = np.asarray(length, float)[: self.d]
        self.h = self.length / self.m
        self.a, self.z = float(a), z
        self.periodic = bool(periodic)
        self.source = source                    # what it was read from: 'coarse256 copy', 'the 1024^3 grid', ...
        flat = v.reshape(-1, self.d)
        self.vmax = float(np.sqrt(np.max(np.einsum("ij,ij->i", flat, flat, dtype=np.float64)))) if flat.size else 0.0
        self._flat = flat
        self._strides = np.array([self.m ** (self.d - 1 - k) for k in range(self.d)], dtype=np.int64)

    @property
    def nbytes(self) -> int:
        return int(self.v.nbytes)

    def sample(self, x: np.ndarray) -> np.ndarray:
        """The velocity at positions x (k, d) in Mpc, (k, d) float64: trilinear between the cell centres; a periodic
        box wraps, else the edge cells' values reach the faces."""
        x = np.asarray(x, dtype=np.float64)
        u = (x - self.lo) / self.h - 0.5
        i0 = np.floor(u).astype(np.int64)
        f = u - i0
        out = np.zeros((x.shape[0], self.d))
        for corner in itertools.product((0, 1), repeat=self.d):
            idx = i0 + np.asarray(corner, dtype=np.int64)
            idx = np.mod(idx, self.m) if self.periodic else np.clip(idx, 0, self.m - 1)
            w = np.ones(x.shape[0])
            for k, c in enumerate(corner):
                w *= f[:, k] if c else 1.0 - f[:, k]
            out += w[:, None] * self._flat[idx @ self._strides]
        return out


def flow_level(n: int) -> int:
    """The flow grid's cells a side for an n-cell grid: n up to FLOW_N, else n / f for the smallest whole f that
    takes it to FLOW_N or below."""
    n = int(n)
    if n <= FLOW_N:
        return n
    f = -(-n // FLOW_N)
    while n % f:
        f += 1
    return n // f


def flow_source(o):
    """(the output the velocity is read from, its block factor to the flow grid, its words): the smallest coarse copy
    holding the velocity whose cells the flow grid's divide (a 1024^3 run's coarse256 copy is the flow grid itself),
    else the output's own grid."""
    m = flow_level(o.n)
    if o.dim == 3 and o.n > m:
        for level in sorted(COARSE_LEVELS):
            if level < m or level % m:
                continue
            c = G.coarse_output(o, level)
            if c is not None and "velocity" in c.files:
                return c, level // m, f"its coarse{level} copy"
    return o, o.n // m, f"the {o.n}{'³' if o.dim == 3 else '²'} grid"


def cache_dir() -> Path:
    if CACHE_DIR is not None:
        return Path(CACHE_DIR)
    base = Path.home() / ("Library/Caches" if sys.platform == "darwin" else ".cache")
    return base / "DTFE" / "flow"


def _cache_path(path: Path, st, m: int) -> Path:
    key = f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}|{m}"
    return cache_dir() / f"{Path(path).name}.{m}.{hashlib.sha1(key.encode()).hexdigest()[:16]}.npy"


def _read_blocks(src, f: int) -> np.ndarray:
    """The velocity grid of output 'src' as stored (u-units), block-averaged by f along every axis: (m,)*d + (d,)
    float32, m = n / f. Read in slabs of x-layers, reported to this thread's progress (grids.watched; its 'cancel'
    stops it)."""
    ff = src.files["velocity"]
    n, d, dt = int(src.n), int(src.dim), np.dtype(src.dtype)
    if f == 1:
        return np.asarray(G.read_grid(ff.path, dt, (n,) * d + (d,)), dtype=np.float32)
    m = n // f
    layer = n ** (d - 1) * d                    # values per x-layer
    k = max(1, SLAB_BYTES // (f * layer * dt.itemsize))
    out = np.empty((m,) * d + (d,), dtype=np.float32)
    with open(ff.path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        if size != n * layer * dt.itemsize:
            raise ValueError(f"{ff.path.name}: {size} bytes is not a {n}^{d} velocity grid")
        for b0 in range(0, m, k):
            b1 = min(m, b0 + k)
            arr = G._read_values(fh, dt, (b1 - b0) * f * layer, ff.path.name, done=b0 * f * layer * dt.itemsize,
                                 total=size)
            shape = [b1 - b0, f]
            for _ in range(d - 1):
                shape += [m, f]
            arr = arr.reshape(shape + [d])
            out[b0:b1] = arr.mean(axis=tuple(range(1, 2 * d, 2)), dtype=np.float64)
    return out


_MEMO: "OrderedDict[tuple, FlowGrid]" = OrderedDict()
_MEMO_LOCK = threading.Lock()


def drop_flow_grids() -> None:
    with _MEMO_LOCK:
        _MEMO.clear()


def flow_why(o, across: bool = False) -> str:
    """Why the output 'o' has no flow lines ('' when it has): a velocity grid and a box in Mpc; across redshift
    (path lines, streaklines) its redshift too."""
    if o is None:
        return "no map shown"
    ff = getattr(o, "files", {}).get("velocity")
    if ff is None or ff.ncomp != o.dim:
        return "this output has no velocity grid"
    if o.box is None:
        return "this output's box is not known (its positions are in cells, its velocity in km/s)"
    if across and o.redshift is None:
        return "this output's redshift is not known"
    return ""


def flow_grid(o) -> FlowGrid:
    """The flow grid of output 'o' (flow_source, flow_level): from memory when it was read already, else from the
    user cache when a full grid's pass made it before, else read (and, after a pass over a large full grid, kept in
    the user cache). Peculiar km/s (the stored u-units times the output's velocity_factor)."""
    why = flow_why(o)
    if why:
        raise ValueError(why)
    src, f, words = flow_source(o)
    path = src.files["velocity"].path
    st = path.stat()
    m = int(src.n) // f
    z = None if o.redshift is None else float(o.redshift)
    key = (str(path), st.st_size, st.st_mtime_ns, m, z)
    with _MEMO_LOCK:
        hit = _MEMO.get(key)
        if hit is not None:
            _MEMO.move_to_end(key)
            return hit
    v = None
    keep = src is o and f > 1 and st.st_size >= CACHE_MIN_BYTES
    cp = _cache_path(path, st, m) if keep else None
    if cp is not None and cp.is_file():
        try:
            v = np.load(cp)
            if v.shape != (m,) * o.dim + (o.dim,) or v.dtype != np.float32:
                v = None
        except (OSError, ValueError):
            v = None
    if v is None:
        v = _read_blocks(src, f)
        if cp is not None:
            try:
                cp.parent.mkdir(parents=True, exist_ok=True)
                tmp = cp.with_name(cp.name + f".{os.getpid()}.tmp")
                with open(tmp, "wb") as fh:
                    np.save(fh, v)
                os.replace(tmp, cp)
            except OSError:
                pass
    v = v * np.float32(o.velocity_factor("velocity"))      # u-units -> peculiar km/s
    periodic = bool((G.sidecar(o.root) or {}).get("periodic", True))
    grid = FlowGrid(v, o.lo, o.length, 1.0 if z is None else 1.0 / (1.0 + z), periodic, z,
                    f"{words}" + (f", {f}³-averaged to {m}³" if f > 1 and o.dim == 3 else
                                  f", {f}²-averaged to {m}²" if f > 1 else ""))
    with _MEMO_LOCK:
        _MEMO[key] = grid
        budget = flow_memo_bytes()
        while len(_MEMO) > 1 and sum(g.nbytes for g in _MEMO.values()) > budget:
            _MEMO.popitem(last=False)
    return grid


# ---------------------------------------------------------------------- the snapshots of one simulation
def series(o, outputs) -> list:
    """The outputs a path line or streakline of output 'o' runs through: one per redshift, earliest first, 'o' itself
    at its own -- the other snapshots of its simulation (for the custom runs and opened files: any of them) on the
    same box with a velocity grid and a redshift; of several at one redshift the one most like 'o' (its prefix, its
    estimator, its grid). [] when 'o' has no flow lines across redshift (flow_why)."""
    if flow_why(o, across=True):
        return []
    est = G.estimator_label(o)
    best: dict = {}
    for b in [o] + [b for b in outputs if b is not o]:
        if flow_why(b, across=True) or b.dim != o.dim or getattr(b, "sim", "") != getattr(o, "sim", "") \
                or not np.allclose(b.lo, o.lo) or not np.allclose(b.length, o.length):
            continue
        zk = round(float(b.redshift), 4)
        score = (str(b.root) != str(o.root), b.prefix != o.prefix, G.estimator_label(b) != est, b.n != o.n,
                 str(b.root))
        if zk not in best or score < best[zk][0]:
            best[zk] = (score, b)
    return [best[z][1] for z in sorted(best, reverse=True)]


def series_gap(o, outputs) -> str:
    """Why path lines and streaklines of output 'o' have no other snapshot to run to, in words ('' when they have
    one): this redshift alone has grids, or what each other snapshot of the simulation lacks (a velocity grid, a
    redshift, the same box)."""
    why = flow_why(o, across=True)
    if why:
        return why
    if len(series(o, outputs)) > 1:
        return ""
    sim = getattr(o, "sim", "")
    name = sim or "the custom outputs"
    others = [b for b in outputs if str(b.root) != str(o.root) and getattr(b, "sim", "") == sim
              and (b.redshift is None or abs(float(b.redshift) - float(o.redshift)) > 1e-4)]
    if not others:
        return (f"{name} has grids at this redshift only: run the grids of another snapshot (PS-DTFE writes its "
                f"velocity) and look for outputs again (↻)")
    lacks: dict = {}
    for b in others:
        if flow_why(b, across=True).endswith("no velocity grid"):
            r = "no velocity grid (" + ", ".join(f for f in b.fields()[:3]) + " only)" if b.fields() else \
                "no velocity grid"
        elif b.redshift is None:
            r = "no redshift (no combined_NNN.hdf5 header beside it)"
        elif b.box is None:
            r = "no box (no combined_NNN.hdf5 header beside it)"
        else:
            r = "another box"
        where = f"z = {float(b.redshift):.2f}" if b.redshift is not None else b.prefix
        lacks.setdefault(r, set()).add(where)
    parts = [f"{', '.join(sorted(w, key=lambda t: (len(t), t)))}: {r}" for r, w in lacks.items()]
    return f"no other snapshot of {name} can be used ({'; '.join(parts)})"


def between(chain: list, z0: float, z1: float) -> list:
    """The outputs of a series whose redshift lies between z0 and z1 (both included), earliest first."""
    lo, hi = sorted((float(z0), float(z1)))
    return [b for b in chain if lo - 1e-6 <= float(b.redshift) <= hi + 1e-6]


# ---------------------------------------------------------------------- the time-dependent flow
class Flow:
    """dx/da through a run of snapshots: the flow grids of 'grids' (any order), each sampled trilinearly and scaled
    by 1 / (a^2 H(a)), and linearly interpolated in a between the two snapshots around 'a'."""

    def __init__(self, grids: list, cosmo: dict):
        self.grids = sorted(grids, key=lambda g: g.a)
        self.a = np.array([g.a for g in self.grids])
        self.k = [1.0 / (g.a ** 2 * float(hubble_rate(g.a, cosmo))) for g in self.grids]
        self.d = self.grids[0].d
        self.lo, self.length = self.grids[0].lo, self.grids[0].length
        self.periodic = all(g.periodic for g in self.grids)
        self.hmin = float(min(np.min(g.h) for g in self.grids))

    def rate(self, x: np.ndarray, a: float) -> np.ndarray:
        """dx/da (Mpc per unit a) at positions x (k, d) and scale factor a."""
        if len(self.grids) == 1:
            return self.k[0] * self.grids[0].sample(x)
        j = int(np.clip(np.searchsorted(self.a, a, side="right") - 1, 0, len(self.grids) - 2))
        w = float(np.clip((a - self.a[j]) / (self.a[j + 1] - self.a[j]), 0.0, 1.0))
        out = 0.0
        if w < 1.0:
            out = (1.0 - w) * self.k[j] * self.grids[j].sample(x)
        if w > 0.0:
            out = out + w * self.k[j + 1] * self.grids[j + 1].sample(x)
        return out

    def steps(self, a0: float, a1: float) -> np.ndarray:
        """The scale factors from a0 to a1 (either way) a path is stepped through: in each interval between two
        snapshots, steps that move the fastest matter at most CFL flow cells (MAX_STEPS in all at most)."""
        lo, hi = sorted((float(a0), float(a1)))
        knots = np.unique(np.concatenate([[lo, hi], self.a[(self.a > lo) & (self.a < hi)]]))
        parts, counts = [], []
        for s, e in zip(knots[:-1], knots[1:]):
            j = int(np.clip(np.searchsorted(self.a, 0.5 * (s + e), side="right") - 1, 0, len(self.grids) - 1))
            g = [j] + ([j + 1] if j + 1 < len(self.grids) else [])
            fastest = max(self.k[i] * self.grids[i].vmax for i in g)
            counts.append(max(1, int(math.ceil((e - s) * fastest / (CFL * self.hmin)))) if fastest > 0 else 1)
            parts.append((s, e))
        total = sum(counts)
        if total > MAX_STEPS:
            counts = [max(1, int(c * MAX_STEPS / total)) for c in counts]
        a = [lo] + [x for (s, e), c in zip(parts, counts) for x in np.linspace(s, e, c + 1)[1:]]
        a = np.asarray(a)
        return a if a1 >= a0 else a[::-1]

    def advance(self, x: np.ndarray, a: float, b: float, alive: np.ndarray | None = None) -> np.ndarray:
        """x moved from a to b by one midpoint (RK2) step; in a non-periodic box matter that would leave it stays
        where it was and is no longer 'alive' (updated in place)."""
        da = b - a
        k1 = self.rate(x, a)
        k2 = self.rate(x + 0.5 * da * k1, a + 0.5 * da)
        new = x + da * k2
        if not self.periodic:
            out = np.any((new < self.lo) | (new > self.lo + self.length), axis=1)
            if alive is not None:
                out |= ~alive
                alive &= ~out
            new[out] = x[out]
        return new


def _check(progress: dict | None) -> None:
    if progress is not None and progress.get("cancel"):
        raise G.LoadCancelled("flow lines: no longer wanted")


def path_lines(flow: Flow, seeds: np.ndarray, a_seed: float, a_other: float, keep: int = PATH_POINTS,
               progress: dict | None = None) -> np.ndarray:
    """The trajectories of matter at 'seeds' (k, d) at scale factor a_seed, carried to a_other (either way):
    (k, P, d) positions, earliest first, unwrapped (a periodic box's paths run on past its faces)."""
    steps = flow.steps(a_seed, a_other)
    x = np.array(seeds, dtype=np.float64)
    alive = np.ones(len(x), dtype=bool)
    rec = set(np.unique(np.round(np.linspace(0, len(steps) - 1, min(keep, len(steps)))).astype(int)).tolist())
    out = [x.copy()]
    for s in range(len(steps) - 1):
        if s % 50 == 0:
            _check(progress)
        x = flow.advance(x, steps[s], steps[s + 1], alive)
        if s + 1 in rec:
            out.append(x.copy())
    paths = np.stack(out, axis=1)
    return paths if a_other >= a_seed else paths[:, ::-1]


def streak_lines(flow: Flow, seeds: np.ndarray, a_early: float, a_late: float, releases: int = RELEASES,
                 progress: dict | None = None) -> np.ndarray:
    """The matter released from each of 'seeds' (k, d) at 'releases' scale factors from a_early to a_late (evenly
    in a), as it lies at a_late: (k, R, d), newest first (the one released at a_late, still at its seed), oldest
    last."""
    rel = np.linspace(float(a_early), float(a_late), int(releases))
    steps = np.unique(np.concatenate([flow.steps(a_early, a_late), rel]))
    k, d = len(seeds), seeds.shape[1]
    x = np.repeat(np.asarray(seeds, dtype=np.float64)[:, None, :], len(rel), axis=1).reshape(-1, d)
    born = np.tile(rel, k)
    alive = np.ones(len(x), dtype=bool)
    for s in range(len(steps) - 1):
        if s % 50 == 0:
            _check(progress)
        moving = born <= steps[s] + 1e-12
        if not moving.any():
            continue
        al = alive[moving]
        x[moving] = flow.advance(x[moving], steps[s], steps[s + 1], al)
        alive[moving] = al
    return x.reshape(k, len(rel), d)[:, ::-1]


# ---------------------------------------------------------------------- the slice
def plane_rates(grid: FlowGrid, axis: int, position: float, rest, lo, hi, side: int):
    """The in-plane velocity on a side x side lattice over the window lo..hi (Mpc, along the rest axes) of the plane
    at 'position' along 'axis': (centres along rest[0], along rest[1], u[i, j], v[i, j]) in km/s."""
    c0 = lo[0] + (np.arange(side) + 0.5) * (hi[0] - lo[0]) / side
    c1 = lo[1] + (np.arange(side) + 0.5) * (hi[1] - lo[1]) / side
    A, B = np.meshgrid(c0, c1, indexing="ij")
    pts = np.zeros((A.size, grid.d))
    pts[:, rest[0]], pts[:, rest[1]] = A.ravel(), B.ravel()
    if grid.d == 3:
        pts[:, axis] = position
    vel = grid.sample(pts)
    return c0, c1, vel[:, rest[0]].reshape(side, side), vel[:, rest[1]].reshape(side, side)


def stream_lines(grid: FlowGrid, axis: int, position: float, rest, lo, hi, count: int) -> list:
    """Evenly spaced streamlines of the in-plane velocity over the window (matplotlib's streamplot, its density
    from 'count' lines a side): a list of (K, 2) arrays in Mpc along the rest axes, each running with the flow."""
    from matplotlib.figure import Figure
    side = int(min(max(STREAM_SAMPLES, 4 * count), 400))
    c0, c1, u, v = plane_rates(grid, axis, position, rest, lo, hi, side)
    if not (np.any(u) or np.any(v)):
        return []
    fig = Figure()
    ax = fig.add_subplot()
    import inspect
    fine = ({"integration_max_step_scale": 0.25}           # shorter steps, smoother lines (matplotlib 3.10 on)
            if "integration_max_step_scale" in inspect.signature(ax.streamplot).parameters else {})
    sp = ax.streamplot(c0, c1, u.T, v.T, density=max(0.2, count / 30.0), color="k", linewidth=1.0,
                       integration_direction="both", **fine)
    lines = [_with_flow(np.asarray(s, dtype=np.float64), grid, axis, position, rest)
             for s in sp.lines.get_segments() if len(s) >= 2]
    return [ln for ln in lines if len(ln) >= 2]


def _with_flow(line: np.ndarray, grid: FlowGrid, axis: int, position: float, rest) -> np.ndarray:
    """A streamline as matplotlib gives it, cleaned: its repeated points dropped (it repeats most of them), and only
    its longest stretch that runs with the in-plane velocity kept (where the flow stalls, at a sink or source of the
    in-plane flow, its integrator steps back and forth until its length runs out)."""
    keep = np.concatenate([[True], np.any(np.diff(line, axis=0) != 0, axis=1)])
    line = line[keep]
    if len(line) < 2:
        return line
    step = np.diff(line, axis=0)
    mid = _lift(0.5 * (line[:-1] + line[1:]), grid.d, axis, rest, position)
    vel = grid.sample(mid)
    good = np.concatenate([[False], step[:, 0] * vel[:, rest[0]] + step[:, 1] * vel[:, rest[1]] > 0, [False]])
    edges = np.flatnonzero(np.diff(good.astype(np.int8)))
    if len(edges) < 2:
        return line[:0]
    starts, ends = edges[::2], edges[1::2]          # segments starts[i] .. ends[i] - 1 run with the flow
    seg = np.hypot(step[:, 0], step[:, 1])
    best = int(np.argmax([seg[a:b].sum() for a, b in zip(starts, ends)]))
    return line[starts[best]:ends[best] + 1]


def seed_points(lo, hi, count: int, rng_seed: int = 0) -> np.ndarray:
    """count x count seeds over the window lo..hi (Mpc along the rest axes): a lattice shaken by up to a quarter of
    its spacing (no moire against the map's cells), the same every time."""
    rng = np.random.default_rng(rng_seed)
    t = (np.arange(count) + 0.5) / count
    A, B = np.meshgrid(t, t, indexing="ij")
    jit = rng.uniform(-0.25, 0.25, size=(2, count, count)) / count
    s0 = lo[0] + (A + jit[0]) * (hi[0] - lo[0])
    s1 = lo[1] + (B + jit[1]) * (hi[1] - lo[1])
    return np.column_stack([s0.ravel(), s1.ravel()])


def _lift(seeds2: np.ndarray, d: int, axis: int, rest, position: float) -> np.ndarray:
    """Seeds in the plane (rest axes) as d-dimensional positions on the slice."""
    out = np.zeros((len(seeds2), d))
    out[:, rest[0]], out[:, rest[1]] = seeds2[:, 0], seeds2[:, 1]
    if d == 3:
        out[:, axis] = position
    return out


def _head(line: np.ndarray) -> tuple:
    """The arrowhead at a line's end: (x, y, dx, dy, length), its direction the last step that moved."""
    steps = np.diff(line, axis=0)
    moved = np.flatnonzero(np.hypot(steps[:, 0], steps[:, 1]) > 0)
    d = steps[moved[-1]] if len(moved) else np.zeros(2)
    return (*line[-1], *d, float(np.hypot(steps[:, 0], steps[:, 1]).sum()))


def compute(req: dict) -> dict:
    """The flow lines a request asks for. req: 'mode' (MODES), 'output' (the map's), 'axis', 'rest' (the in-plane
    axes), 'position' (the slice's place along 'axis', Mpc), 'window' ((lo0, lo1), (hi0, hi1)) Mpc, 'count' (lines a
    side), for path lines and streaklines 'chain' (series()) and 'other' (the other end's output); 'progress' (a
    grids.watched dict: 'flow_text' says the step, 'cancel' stops it). Returns 'lines' [(K, 2) Mpc along the rest
    axes, in drawing order: with the flow, earliest to latest, seed to oldest], 'heads' [(x, y, dx, dy, length)]
    Mpc (the tip, its direction, the length of its line), 'dots' (k, 2) or None, and what the note says."""
    t0 = time.monotonic()
    mode, o = req["mode"], req["output"]
    prog = req.get("progress")
    axis, rest, pos = int(req["axis"]), list(req["rest"]), float(req["position"])
    lo, hi = (np.asarray(w, float) for w in req["window"])
    count = int(req["count"])
    res = {"mode": mode, "key": req.get("key"), "window": (lo, hi), "dots": None}
    if mode == "stream":
        if prog is not None:
            prog["flow_text"] = "reading the velocity"
        grid = flow_grid(o)
        _check(prog)
        lines = stream_lines(grid, axis, pos, rest, lo, hi, count)
        heads = []
        for ln in lines:                    # halfway along, as matplotlib does: on the step that holds the middle
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ln, axis=0).T))])
            if s[-1] <= 0:
                continue
            j = int(np.clip(np.searchsorted(s, s[-1] / 2.0), 1, len(ln) - 1))
            heads.append((*ln[j], *(ln[j] - ln[j - 1]), float(s[-1])))
        res.update(lines=lines, heads=heads, grids=[grid.source], snapshots=1, z=(o.redshift,))
    else:
        other, chain = req["other"], req["chain"]
        z_now, z_other = float(o.redshift), float(other.redshift)
        run = between(chain, z_now, z_other)
        if len(run) < 2:
            raise ValueError("no other snapshot of this simulation to run the lines to")
        grids = []
        for i, b in enumerate(run):
            if prog is not None:
                prog["flow_text"] = f"reading the velocity at z = {b.redshift:.2f} ({i + 1} of {len(run)})"
            with G.watched(prog):
                grids.append(flow_grid(b))
            _check(prog)
        if prog is not None:
            prog["flow_text"] = f"carrying the matter through {len(run)} snapshots"
        flow = Flow(grids, cosmology(o))
        a_now, a_other = 1.0 / (1.0 + z_now), 1.0 / (1.0 + z_other)
        if mode == "path":
            seeds2 = seed_points(lo, hi, count)
            seeds = _lift(seeds2, flow.d, axis, rest, pos)
            paths = path_lines(flow, seeds, a_now, a_other, progress=prog)
            proj = paths[..., rest] if flow.d == 3 else paths
            lines = [p for p in proj]
            heads = [_head(p) for p in proj if len(p) >= 2]
        else:
            seeds2 = seed_points(lo, hi, max(3, (count + 1) // 2), rng_seed=1)
            seeds = _lift(seeds2, flow.d, axis, rest, pos)
            a_early, a_late = sorted((a_now, a_other))
            streaks = streak_lines(flow, seeds, a_early, a_late, progress=prog)
            proj = streaks[..., rest] if flow.d == 3 else streaks
            lines = [p for p in proj]
            heads = [_head(p) for p in proj if len(p) >= 2]
            res["dots"] = seeds2
        res.update(lines=lines, heads=heads, grids=[g.source for g in grids], snapshots=len(run),
                   z=(max(z_now, z_other), min(z_now, z_other)), z_other=z_other)
        # how far the matter moved, in the plane and out of it (the projection hides the latter)
        ends = paths if mode == "path" else streaks
        disp = ends[:, -1, :] - ends[:, 0, :]
        res["moved"] = float(np.median(np.linalg.norm(disp[:, rest] if flow.d == 3 else disp, axis=1)))
        res["out_of_plane"] = float(np.median(np.abs(disp[:, axis]))) if flow.d == 3 else 0.0
    res["seconds"] = time.monotonic() - t0
    return res


# ---------------------------------------------------------------------- for the canvas
def to_fractions(pts: np.ndarray, lo, hi) -> np.ndarray:
    """Positions (k, 2) in Mpc along the rest axes -> fractions of the map's image: x from its left edge, y from its
    TOP (the image is the plane drawn upward)."""
    pts = np.asarray(pts, dtype=np.float64)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    out = np.empty_like(pts)
    out[:, 0] = (pts[:, 0] - lo[0]) / (hi[0] - lo[0])
    out[:, 1] = 1.0 - (pts[:, 1] - lo[1]) / (hi[1] - lo[1])
    return out


def bands(lines: list, mode: str, lo, hi, n: int = BANDS) -> list:
    """The lines as n pieces of one opacity each: [(alpha, segments (k, 2, 2) in image fractions)], the first piece
    of every line in the first entry; the opacity runs from ALPHA[mode][0] at a line's start to [1] at its end."""
    a0, a1 = ALPHA.get(mode, (0.85, 0.85))
    per = [[] for _ in range(n)]
    for ln in lines:
        if len(ln) < 2:
            continue
        f = to_fractions(ln, lo, hi)
        segs = np.stack([f[:-1], f[1:]], axis=1)
        b = np.minimum(n - 1, (np.arange(len(segs)) * n) // len(segs))
        for i in range(n):
            sel = segs[b == i]
            if len(sel):
                per[i].append(sel)
    out = []
    for i in range(n):
        if per[i]:
            out.append((a0 + (a1 - a0) * (i + 0.5) / n, np.concatenate(per[i])))
    return out


def head_fractions(heads, lo, hi) -> list:
    """Arrowheads (x, y, dx, dy, length) in Mpc -> (fx, fy, dfx, dfy, flen) in image fractions (dy flipped: the image
    runs down; the length in widths of the image)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = hi - lo
    out = []
    for x, y, dx, dy, length in heads:
        if dx == 0 and dy == 0:
            continue
        out.append(((x - lo[0]) / span[0], 1.0 - (y - lo[1]) / span[1], dx / span[0], -dy / span[1],
                    length / span[0]))
    return out
