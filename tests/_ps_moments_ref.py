"""PS-DTFE's cell averages by brute force, for tests/ps_flat_partition_test.py, tests/ps_fields_test.py and others: scipy's Delaunay
tessellation of the periodic sheet, every tetrahedron cut into tetrahedra of one cell each (numpy, double precision), and plain sums over
those. Shares nothing with the program but its rule for flat tetrahedra. (Standard DTFE's: _std_moments_ref.py.)"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay

from _grids import parts

PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def together(q, m, *values):
    """Particles with one start made one: their masses added, everything else weighted by mass. (q, m, *values) of what is left"""
    _, first, of = np.unique(q, axis=0, return_index=True, return_inverse=True)
    if len(first) == len(q):
        return (q, m, *values)
    order = np.argsort(first)                       # (in the order of the first ones)
    rank = np.empty(len(first), int)
    rank[order] = np.arange(len(first))
    of = rank[of.ravel()]
    mass = np.bincount(of, m)

    def mean(a):
        flat = a.reshape(len(a), -1)
        return np.stack([np.bincount(of, m * column) / mass for column in flat.T], 1).reshape(len(first), *a.shape[1:])
    return (q[first[order]], mass, *(mean(a) for a in values))


def particles(q, x, v, side, m=None, s=None):
    """(q, m, x, v, s), in double precision, the starts in the box and x beside its start, those with one start made one"""
    q, x, v = (np.asarray(a, float) for a in (q, x, v))
    q = np.mod(q, side)
    m = np.ones(len(q)) if m is None else np.asarray(m, float)
    s = np.zeros(len(q)) if s is None else np.asarray(s, float)
    return together(q, m, x + side * np.round((q - x) / side), v, s)


def images(p, side, h):
    """The points with their copies up to h beyond the box's faces, and whose each one is"""
    points, who, far = [], [], np.ceil(h / np.broadcast_to(side, 3)).astype(int)
    for s in np.ndindex(*(2 * far + 1)):
        there = p + (np.array(s) - far) * side
        k = ((there > -h) & (there < side + h)).all(1)
        points.append(there[k])
        who.append(np.flatnonzero(k))
    return np.concatenate(points), np.concatenate(who)


def volumes(P):
    return np.abs(np.linalg.det(P[:, 1:] - P[:, :1])) / 6


def spheres(P):
    """The circumspheres of tetrahedra: centres and radii"""
    e = P[:, 1:] - P[:, :1]
    c = np.linalg.solve(e, (e ** 2).sum(2)[..., None] / 2)[..., 0]
    return P[:, 0] + c, np.sqrt((c ** 2).sum(1))


def tetrahedra(q, x, side, m, pad=5.0, by_volume=False):
    """The tetrahedra of the sheet (centroid in the box): corners' places, whose corners they are, masses, and volumes at the start.
    Each particle's mass is shared evenly by its tetrahedra, or (by_volume) the box's by their volume at the start. Those flatter than
    1e-6 of their size cubed get none, as in the program. 'pad' mean spacings of copies around the box, or as many more as it takes
    for the sphere of each to lie within them"""
    h = pad * side / round(len(q) ** (1 / 3))
    while True:
        points, who = images(q, side, h)
        t = Delaunay(points).simplices
        c = points[t].mean(1)
        t = t[((c >= 0) & (c < side)).all(1)]
        there = volumes(points[t]) > 1e-9 * (np.ptp(points[t], 1).max(1)) ** 3     # (a flat one of a lattice has no sphere to tell)
        o, r = spheres(points[t[there]])
        if (o - r[:, None] > -h).all() and (o + r[:, None] < side + h).all():
            break
        h *= 1.5
    p, start, t = (x[who] + points - q[who])[t], volumes(points[t]), who[t]
    size = ((p[:, :, None] - p[:, None, :]) ** 2).sum(-1).sum(2).max(1) / 3
    keep = 6 * volumes(p) >= 1e-6 * size ** 1.5
    share = m / np.bincount(t[keep].ravel(), minlength=len(q))
    return p, t, np.where(keep, m.sum() * start / side ** 3 if by_volume else share[t].sum(1), 0.0), start


def cut(P, V, m, r, C, axis):
    """All of them cut at the planes of an axis until each lies in one cell (C); V: values at the corners, linear between them; m the masses,
    r carried along"""
    done = []
    while len(m):
        rows, o = np.arange(len(m))[:, None], np.argsort(P[:, :, axis], 1, kind="stable")
        P, V = P[rows, o], V[rows, o]
        z = P[:, :, axis]
        a = np.floor(z[:, 0])
        b = np.maximum(a, np.ceil(z[:, 3]) - 1)
        one = a == b
        inside = C[one].copy()
        inside[:, axis] = a[one]
        done.append((P[one], V[one], m[one], r[one], inside))
        P, V, m, r, C, z, a, b = (w[~one] for w in (P, V, m, r, C, z, a, b))
        plane = a + np.floor((b - a + 1) / 2)
        below = (z < plane[:, None]).sum(1)
        out = []

        def part(s, i, j):
            return (plane[s] - z[s, i]) / (z[s, j] - z[s, i])

        def on(s, i, j):
            w = part(s, i, j)[:, None]
            p = P[s, i] + w * (P[s, j] - P[s, i])
            p[:, axis] = plane[s]
            return p, V[s, i] + w * (V[s, j] - V[s, i])

        def add(s, corners, mass):
            out.append((np.stack([c[0] for c in corners], 1), np.stack([c[1] for c in corners], 1), mass, r[s], C[s]))

        def wedge(s, c, masses):
            for four, mass in zip(((0, 1, 2, 5), (0, 1, 4, 5), (0, 3, 4, 5)), masses):
                add(s, [c[i] for i in four], mass)

        for side in (1, 3):   # one corner alone on its side
            s = np.flatnonzero(below == side)
            k, *o = (0, 1, 2, 3) if side == 1 else (3, 0, 1, 2)
            f, c = [part(s, k, i) for i in o], [on(s, k, i) for i in o]
            add(s, [(P[s, k], V[s, k]), *c], m[s] * f[0] * f[1] * f[2])
            wedge(s, [*c, *((P[s, i], V[s, i]) for i in o)], (m[s] * f[0] * f[1] * (1 - f[2]), m[s] * f[0] * (1 - f[1]), m[s] * (1 - f[0])))
        s = np.flatnonzero(below == 2)
        w = [(P[s, i], V[s, i]) for i in range(4)]
        a, b, c, d = part(s, 0, 2), part(s, 0, 3), part(s, 1, 2), part(s, 1, 3)
        A, B, G, D = on(s, 0, 2), on(s, 0, 3), on(s, 1, 2), on(s, 1, 3)
        wedge(s, [w[0], A, B, w[1], G, D], (m[s] * a * b * (1 - d), m[s] * a * (1 - c) * d, m[s] * c * d))
        wedge(s, [w[2], A, G, w[3], B, D], (m[s] * (1 - a) * (1 - c) * d, m[s] * (1 - a) * b * (1 - d), m[s] * (1 - b) * (1 - d)))
        P, V, m, r, C = (np.concatenate([o[i] for o in out]) for i in range(5))
        P, V, m, r, C = (w[m > 0] for w in (P, V, m, r, C))
    return [np.concatenate([d[i] for d in done]) for i in range(5)]


def pieces(P, V, m, grid, wrap=True, step=500):
    """Every tetrahedron (P in cells) in tetrahedra of one cell each, some thousands at a time: corners, the values there, masses, whose
    piece it is, the cell on each axis and its number (round the box, or without wrap -1 for a cell outside)"""
    for a in range(0, len(m), step):
        s = slice(a, a + step)
        d = (P[s], V[s], m[s], np.arange(a, min(a + step, len(m))), np.zeros((len(m[s]), 3)))
        for axis in range(3):
            d = cut(*d, axis)
        p, u, w, k, c = d
        out = ((c < 0) | (c >= grid)).any(1)
        c = np.mod(c, grid).astype(np.int64)
        i = (c[:, 0] * grid[1] + c[:, 1]) * grid[2] + c[:, 2]
        yield p, u, w, k, c, i if wrap else np.where(out, -1, i)


def slopes(P, V):
    """The gradient of each value in each tetrahedron: [tetrahedron][value][axis]"""
    return np.swapaxes(np.linalg.solve(P[:, 1:] - P[:, :1], V[:, 1:] - V[:, :1]), 1, 2)


def gradients(names, g):
    """A velocity gradient with its parts, under the names given for the gradient, divergence, shear and vorticity"""
    return dict(zip(names, (g.reshape(len(g), 9), *parts(g))))


def averages(q, x, v, side, grid, m=None, s=None, by_volume=False):
    """The program's grids by their file names. m: the particles' masses (all 1); s: a scalar; by_volume: masses as without
    '--ps-vertex-mass'. The dispersion is summed about each cell's own mean velocity, found in a pass before"""
    q, m, x, v, s = particles(q, x, v, side, m, s)
    P, t, w0, _ = tetrahedra(q, x, side, m, by_volume=by_volume)
    P, t, w0 = P[w0 > 0] * grid / side, t[w0 > 0], w0[w0 > 0]
    V = np.concatenate([v, s[:, None]], 1)[t]
    rho, own = w0 / volumes(P), slopes(P, V)
    cells, shape = grid ** 3, (grid,) * 3
    M, MV, MM = np.zeros(cells), np.zeros((cells, 3)), np.zeros((cells, 6))
    W, WV, WG = np.zeros(cells), np.zeros((cells, 4)), np.zeros((cells, 4, 3))    # volume; volume x velocity and scalar; x their gradients
    # through each cell's three lower faces, summed over the streams: area and area x velocity, the same times the density
    A, AV, R, RV = np.zeros((cells, 3)), np.zeros((cells, 3, 3)), np.zeros((cells, 3)), np.zeros((cells, 3, 3))
    for p, u, w, k, c, i in pieces(P, V, w0, (grid,) * 3):
        volume, mean = w / rho[k], u.mean(1)
        M += np.bincount(i, w, cells)
        W += np.bincount(i, volume, cells)
        for j in range(4):
            WV[:, j] += np.bincount(i, volume * mean[:, j], cells)
            for axis in range(3):
                WG[:, j, axis] += np.bincount(i, volume * own[k, j, axis], cells)
        for j in range(3):
            MV[:, j] += np.bincount(i, w * mean[:, j], cells)
        for axis in range(3):
            on = p[:, :, axis] == np.floor(p[:, :, axis].min(1))[:, None]
            f = np.flatnonzero(on.sum(1) == 3)
            o, rows = np.argsort(~on[f], 1, kind="stable")[:, :3], np.arange(len(f))[:, None]
            t, tu = p[f][rows, o], u[f][rows, o].mean(1)
            e, h = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            b, g = (axis + 1) % 3, (axis + 2) % 3
            area = 0.5 * np.abs(e[:, b] * h[:, g] - e[:, g] * h[:, b])
            for S, SV, a in ((A, AV, area), (R, RV, area * rho[k[f]])):
                S[:, axis] += np.bincount(i[f], a, cells)
                for j in range(3):
                    SV[:, axis, j] += np.bincount(i[f], a * tu[:, j], cells)
    mean = MV / np.maximum(M, 1e-300)[:, None]
    for _, u, w, _, _, i in pieces(P, V, w0, (grid,) * 3):
        u = u[:, :, :3] - mean[i][:, None, :]
        total = u.sum(1)
        for k, (e, f) in enumerate(PAIRS):
            MM[:, k] += np.bincount(i, w / 20 * (total[:, e] * total[:, f] + (u[:, :, e] * u[:, :, f]).sum(1)), cells)
    unit, dx = cells / m.sum(), side / grid

    def above(a, axis):
        return np.roll(a.reshape(*shape, -1), -1, axis).reshape(a.shape)
    flow, heavy, density, flux = np.empty((cells, 3, 3)), np.empty((cells, 3, 3)), np.empty((cells, 3)), np.zeros(cells)
    for axis in range(3):
        for S, SV, out in ((A, AV, flow), (R, RV, heavy)):
            n = S[:, axis, None]
            out[:, :, axis] = (above(SV[:, axis], axis) / above(n, axis) - SV[:, axis] / n) / dx
        density[:, axis] = (above(R[:, axis], axis) - R[:, axis]) * unit / dx
        flux += (above(RV[:, axis, axis], axis) - RV[:, axis, axis]) * unit / dx
    sigma, thick = MM / np.maximum(M, 1e-300)[:, None], np.maximum(W, 1e-300)[:, None]
    WG = WG / thick[:, :, None] / dx
    out = {"a_den": M * unit, "a_streams": W, "a_vel": WV[:, :3] / thick, "a_scalar": WV[:, 3:] / thick, "a_scalarGrad": WG[:, 3], "a_momentum": MV * unit,
           "a_velRho": mean, "a_velDispTensor": sigma, "a_velDisp": sigma[:, 0] + sigma[:, 3] + sigma[:, 5], "a_denGrad": density, "a_massFluxDiv": flux,
           **gradients(("a_velGrad", "a_velDiv", "a_velShear", "a_velVort"), flow),
           **gradients(("a_velGradStreams", "a_velDivStreams", "a_velShearStreams", "a_velVortStreams"), WG[:, :3]),
           **gradients(("a_velGradRho", "a_velDivRho", "a_velShearRho", "a_velVortRho"), heavy)}
    return {name: a.reshape(*shape, -1) for name, a in out.items()}


def cell_streams(q, x, v, side, grid, m=None):
    """The streams of each cell as '--ps-cell-streams' has them: the tetrahedra with a part in the cell, of one orientation, from face to face.
    (cell, rows) of all of them, the cells in order and each one's heaviest first: density, volume, mean velocity by mass"""
    q, m, x, v, _ = particles(q, x, v, side, m)
    P, t, w, _ = tetrahedra(q, x, side, m)
    P, t, w = P[w > 0] * grid / side, t[w > 0], w[w > 0]
    start = P * side / grid - (x - q)[t]                        # (an edge can be longer than half the box)
    turned = np.linalg.det(start[:, 1:] - start[:, :1]) * np.linalg.det(P[:, 1:] - P[:, :1]) < 0
    # each tetrahedron's neighbours over its faces, those of its own orientation
    faces = np.concatenate([np.sort(np.delete(t, k, 1), 1) for k in range(4)])
    whose, order = np.tile(np.arange(len(t)), 4), np.lexsort(faces.T)
    faces, whose = faces[order], whose[order]
    pair = (faces[1:] == faces[:-1]).all(1) & (turned[whose[1:]] == turned[whose[:-1]])
    beside = np.stack([whose[1:][pair], whose[:-1][pair]], 1)
    rho, parts_ = w / volumes(P), []
    for _, u, w1, k, _, i in pieces(P, v[t], w, (grid,) * 3):
        key, of = np.unique(i * len(t) + k, return_inverse=True)
        parts_.append((key, np.stack([np.bincount(of, a) for a in (w1, w1 / rho[k], *(w1[:, None] * u.mean(1)).T)], 1)))
    key, sums = (np.concatenate([p[k] for p in parts_]) for k in range(2))
    order = np.argsort(key)
    key, sums = key[order], sums[order]
    cell, who = key // len(t), key % len(t)
    first, second = [], []
    order = np.argsort(beside[:, 0], kind="stable")
    start = np.searchsorted(beside[order, 0], np.arange(len(t) + 1))
    for n in range(4):                                           # (the n-th neighbour of each, where it has a part in the same cell)
        some = np.flatnonzero(start[who] + n < start[who + 1])
        there = cell[some] * len(t) + beside[order[start[who[some]] + n], 1]
        at = np.minimum(np.searchsorted(key, there), len(key) - 1)
        first.append(some[key[at] == there])
        second.append(at[key[at] == there])
    first, second = np.concatenate(first), np.concatenate(second)
    _, stream = connected_components(coo_matrix((np.ones(len(first)), (first, second)), (len(key), len(key))), directed=False)
    out = np.stack([np.bincount(stream, a) for a in sums.T], 1)
    of = np.empty(len(out), int)
    of[stream] = cell
    out[:, 2:] /= out[:, :1]
    out[:, 0] *= grid ** 3 / m.sum()
    order = np.lexsort((-out[:, 0], of))
    return of[order], out[order]


def hold_streams(cells, truth, many, records):
    """Whether the files of '--ps-cell-streams' (each cell's number of streams, and their rows) have cell_streams' streams, those of a millionth of a cell and
    more, and a line that says how far. (A cell whose streams meet in a corner of a tetrahedron as small as the rounding can have one more or less)"""
    cell, rows = truth
    records = records.reshape(-1, 5).astype(float)
    mine = np.repeat(np.arange(cells), many)
    a, b = (np.bincount(c[r[:, 1] > 1e-6], minlength=cells) for c, r in ((cell, rows), (mine, records)))
    good = a == b
    left, right = (r[(r[:, 1] > 1e-6) & good[c]] for c, r in ((cell, rows), (mine, records)))
    left, right = (r[np.lexsort((r[:, 0], np.repeat(np.arange(cells)[good], a[good])))] for r in (left, right))
    worst = np.abs(left - right).max(0) / np.sqrt((left ** 2).mean(0)) if len(left) else np.full(5, np.inf)
    return (~good).mean() < 2e-3 and worst.max() < 1e-3, f"up to {a.max()} in a cell, {(~good).sum()} of {cells} cells with another number, differences up to " + " ".join(f"{w:.1e}" for w in worst) + " of the rms"


def same_stream(q, x, side, grid, m=None):
    """The mean of each tetrahedron's density squared in a cell, summed over them, in units of the mean density's square ('a_annihilationSame')"""
    q, m, x, _, _ = particles(q, x, x, side, m)
    P, _, w, _ = tetrahedra(q, x, side, m)
    P, w = P[w > 0] * grid / side, w[w > 0] * grid ** 3 / m.sum()
    rho, out = w / volumes(P), np.zeros(grid ** 3)
    for _, _, w1, k, _, i in pieces(P, P, w, (grid,) * 3):
        out += np.bincount(i, w1 * rho[k], len(out))
    return out.reshape(grid, grid, grid, 1)


def along_x(q, x, v, side, grid):
    """averages() where places and velocities depend on q_x alone, for equal masses on a lattice: line pieces in place of tetrahedra, so the
    choice among a lattice's equal ones is no matter. 'grid' cells along x of any width across: [x][1][1][part]"""
    _, k = np.unique(q[:, 0], return_index=True)
    a, b, u = (np.asarray(p, float) for p in (q[k, 0], x[k], v[k]))
    unit = grid / side
    start, end = a * unit, np.append(a[1:], a[0] + side) * unit
    p = np.append(b[:, 0] + side * np.round((a - b[:, 0]) / side), 0.0) * unit
    p[-1], u = p[0] + grid, np.append(u, u[:1], 0)
    W, M, A, R = np.zeros((4, grid))                             # volume, mass; through the lower faces the streams and their density
    WV, MV, AV, MM = np.zeros((grid, 3)), np.zeros((grid, 3)), np.zeros((grid, 3)), np.zeros((grid, 3, 3))
    for i in range(len(a)):
        lo, hi = sorted(p[i:i + 2])
        rho = (end[i] - start[i]) / (hi - lo)
        for c in range(int(np.floor(lo)), int(np.ceil(hi))):
            ends = np.array([max(lo, c), min(hi, c + 1.0)])
            there, wide, g = u[i] + (ends[:, None] - p[i]) / (p[i + 1] - p[i]) * (u[i + 1] - u[i]), ends[1] - ends[0], c % grid
            mean, step = there.mean(0), there[1] - there[0]
            W[g], M[g] = W[g] + wide, M[g] + rho * wide
            WV[g] += wide * mean
            MV[g] += rho * wide * mean
            MM[g] += rho * wide * (np.outer(mean, mean) + np.outer(step, step) / 12)
            if lo <= c:
                A[g], R[g] = A[g] + 1, R[g] + rho
                AV[g] += there[0]
    mean, flow = MV / M[:, None], AV / A[:, None]
    sigma = MM / M[:, None, None] - mean[:, :, None] * mean[:, None, :]
    density, slope = np.zeros((grid, 3)), np.zeros((grid, 9))
    density[:, 0] = (np.roll(R, -1) - R) * unit
    slope[:, ::3] = (np.roll(flow, -1, 0) - flow) * unit
    out = {"a_den": M, "a_streams": W, "a_vel": WV / W[:, None], "a_momentum": MV, "a_velRho": mean, "a_denGrad": density, "a_velGrad": slope,
           "a_velDispTensor": np.stack([sigma[:, e, f] for e, f in PAIRS], 1)}
    return {name: f.reshape(grid, 1, 1, -1) for name, f in out.items()}


def window(q, x, v, side, grid, first, cells, m=None):
    """The density and the sums weighted by it in the 'cells' (3) cells from 'first' (3) on alone of a grid of any size: the density, the
    momentum, the density-weighted velocity and the dispersion of averages(), masses shared by the particles"""
    q, m, x, v, _ = particles(q, x, v, side, m)
    P, t, w, _ = tetrahedra(q, x, side, m)
    P, t, w = P[w > 0] * grid / side, t[w > 0], w[w > 0]
    here = [(P + (np.array(s) - 2) * grid - np.array(first), np.arange(len(P))) for s in np.ndindex(5, 5, 5)]
    here = [(p[k], i[k]) for p, i in here for k in [((p.max(1) > 0) & (p.min(1) < cells)).all(1)]]
    P, k, n = np.concatenate([p for p, _ in here]), np.concatenate([i for _, i in here]), int(np.prod(cells))
    M, MV, MM = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 6))
    inside = [(u[i >= 0], w1[i >= 0], i[i >= 0]) for _, u, w1, _, _, i in pieces(P, v[t[k]], w[k], np.array(cells), wrap=False)]
    for u, w1, i in inside:
        M += np.bincount(i, w1, n)
        MV += np.stack([np.bincount(i, w1 * u[:, :, j].mean(1), n) for j in range(3)], 1)
    mean = MV / np.maximum(M, 1e-300)[:, None]
    for u, w1, i in inside:
        u = u - mean[i][:, None, :]
        MM += np.stack([np.bincount(i, w1 / 20 * (u[:, :, e].sum(1) * u[:, :, f].sum(1) + (u[:, :, e] * u[:, :, f]).sum(1)), n) for e, f in PAIRS], 1)
    sigma, unit = MM / np.maximum(M, 1e-300)[:, None], grid ** 3 / m.sum()
    out = {"a_den": M * unit, "a_momentum": MV * unit, "a_velRho": mean, "a_velDispTensor": sigma, "a_velDisp": sigma[:, 0] + sigma[:, 3] + sigma[:, 5]}
    return {name: a.reshape(*cells, -1) for name, a in out.items()}


def inside_one(q, x, v, side, grid, first, cells):
    """The dispersion (its trace) of the cells of window() that lie in one tetrahedron alone, where it is that of an even gradient,
    sum (dv_j / dx_i)^2 / 12 of the cell's side; nan in the others. For cells far smaller than a tetrahedron"""
    q, m, x, v, _ = particles(q, x, v, side)
    P, t, _, _ = tetrahedra(q, x, side, m)
    P = P * grid / side - np.array(first)
    P -= grid * np.round((P[:, :1] - np.array(cells) / 2) / grid)
    here = (P.max(1) > 0).all(1) & (P.min(1) < cells).all(1)
    corners = np.stack(np.meshgrid(*[np.arange(k + 1) for k in cells], indexing="ij"), -1).reshape(-1, 3)
    out, sheets = np.full(cells, np.nan), np.zeros(cells, int)
    for p, u in zip(P[here], v[t[here]]):
        back = np.linalg.inv(p[1:] - p[0])
        b = (corners - p[0]) @ back                        # (its barycentric coordinates there, but the first's)
        within = ((b >= 0).all(1) & (b.sum(1) <= 1)).reshape([k + 1 for k in cells])
        for axis in range(3):
            within = np.logical_and(*(np.take(within, np.arange(cells[axis]) + d, axis) for d in (0, 1)))
        sheets += within
        out[within] = ((back @ (u[1:] - u[0])) ** 2).sum() / 12
    return np.where(sheets == 1, out, np.nan)[..., None]


def middles(P, grid, wrap=True):
    """The middles of cells that lie in each tetrahedron (P in cells; without wrap, those of the box alone): whose each one is, its
    barycentric weights there, and the cell's number. One on a face comes with both its tetrahedra"""
    lo, hi = np.ceil(P.min(1) - 0.5).astype(int), np.floor(P.max(1) - 0.5).astype(int)
    if not wrap:
        lo, hi = np.maximum(lo, 0), np.minimum(hi, grid - 1)
    n = np.maximum(hi - lo + 1, 0)
    many = n.prod(1)
    k = np.repeat(np.arange(len(P)), many)
    j = np.arange(len(k)) - np.repeat(np.cumsum(many) - many, many)
    c = np.stack([j // (n[k, 1] * n[k, 2]), j // n[k, 2] % n[k, 1], j % n[k, 2]], 1) + lo[k]
    inverse = np.linalg.inv(np.swapaxes(P[:, 1:] - P[:, :1], 1, 2))
    b = np.einsum("nij,nj->ni", inverse[k], c + 0.5 - P[k, 0])
    b = np.concatenate([1 - b.sum(1)[:, None], b], 1)
    here = b.min(1) > -1e-9
    c = c[here] % grid
    return k[here], b[here], (c[:, 0] * grid[1] + c[:, 1]) * grid[2] + c[:, 2]


def at_centres(q, x, v, side, grid, m=None, s=None, by_volume=False):
    """The values at the cells' middles, by the endings of '--sample-points'. The density is linear between the particles and summed over
    the streams there. At a particle it is the volume of its tetrahedra at the start over that now, times the mean of their mass over
    their volume at the start (of the flat ones, which have no mass, neither). Velocity, scalar and velocity gradient are the streams'
    plain mean, the dispersion is about the mean weighted by density"""
    q, m, x, v, s = particles(q, x, v, side, m, s)
    P, t, w, start = tetrahedra(q, x, side, m, by_volume=by_volume)
    before, now, mass, volume = (np.bincount(t.ravel(), np.repeat(a, 4), len(q)) for a in (start, volumes(P), w, start * (w > 0)))
    P, t = P[w > 0], t[w > 0]
    V = np.concatenate([(before / now * mass / np.maximum(volume, 1e-300) * side ** 3 / m.sum())[:, None], v, s[:, None]], 1)[t]
    G, cells = slopes(P, V), grid ** 3
    k, b, i = middles(P * grid / side, np.full(3, grid))
    at = np.einsum("nc,ncj->nj", b, V[k])

    def total(a):
        return np.stack([np.bincount(i, column, cells) for column in a.reshape(len(a), -1).T], 1)
    streams, den, u = total(np.ones(len(i))), total(at[:, 0]), at[:, 1:4]
    mean = total(at[:, :1] * u) / den
    sigma = np.stack([at[:, 0] * (u[:, e] - mean[i, e]) * (u[:, f] - mean[i, f]) for e, f in PAIRS], 1)
    out = {"streams": streams, "den": den, "vel": total(u) / streams, "velRho": mean, "scalar": total(at[:, 4]) / streams, "velDisp": total(sigma) / den,
           "denGrad": total(G[k, 0]), "velGrad": total(G[k, 1:4]) / streams}
    return {name: a.reshape(grid, grid, grid, -1) for name, a in out.items()}
