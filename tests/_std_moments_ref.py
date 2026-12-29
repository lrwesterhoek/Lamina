"""Standard DTFE by brute force, for tests/dtfe_fields_test.py and tests/dtfe_sweep_test.py: scipy's Delaunay tessellation of the particles
and their periodic copies, the density at each particle four times its mass over the volume of its tetrahedra, linear between the
particles; the cells' averages from every tetrahedron cut into tetrahedra of one cell each (_ps_moments_ref.py), and the values at the
cells' centres. Shares nothing with the program."""
import numpy as np
from scipy.spatial import ConvexHull, Delaunay, Voronoi, cKDTree

from _ps_moments_ref import gradients, images, middles, pieces, slopes, together, volumes


def tetrahedra(x, m, values, side, pad):
    """The tetrahedra that reach into the box: corners' places, and there the density (over the box's mean) and the values"""
    spacing = (side.prod() / len(x)) ** (1 / 3)
    points, who = images(x, side, pad * spacing)
    t = Delaunay(points).simplices
    p = points[t]
    volume = volumes(p)
    around = np.bincount(t.ravel(), np.repeat(volume, 4), len(points))
    # (a copy at the edge of the padding lacks some of its tetrahedra: each particle's own, in the box, has them all)
    own = np.flatnonzero(((points >= 0) & (points < side)).all(1))
    star = np.empty(len(x))
    star[who[own]] = around[own]
    density = 4 * m / star * side.prod() / m.sum()
    near = ((p.max(1) > 0) & (p.min(1) < side)).all(1) & (volume > 0)
    t, p = t[near], p[near]
    return p, np.concatenate([density[:, None], values], 1)[who[t]]


def fields(x, v, side, grid, m=None, s=None, pad=5.0, averages=True, centres=False):
    """The program's grids by their file names: 'a_*' the averages, the others the values at the centres"""
    side, grid = np.broadcast_to(np.asarray(side, float), 3), np.broadcast_to(np.asarray(grid), 3)
    x, m = np.asarray(x, float), np.ones(len(x)) if m is None else np.asarray(m, float)
    s = np.zeros(len(x)) if s is None else np.asarray(s, float)
    x, m, v, s = together(x, m, np.asarray(v, float), s)
    p, V = tetrahedra(x, m, np.concatenate([v, s[:, None]], 1), side, pad)
    P, G = p * grid / side, slopes(p, V)
    out = {}
    if averages:
        out.update({"a_" + name: a for name, a in means(P, V, G, grid).items()})
    if centres:
        out.update(at_centres(P, V, G, grid))
    return {name: a.reshape(*grid, -1) for name, a in out.items()}


def named(at, slope):
    """Values [place][density, vx, vy, vz, scalar] and their gradients by the fields' names"""
    return {"den": at[:, 0], "vel": at[:, 1:4], "scalar": at[:, 4], "denGrad": slope[:, 0], "scalarGrad": slope[:, 4],
            **gradients(("velGrad", "velDiv", "velShear", "velVort"), slope[:, 1:4])}


def means(P, V, G, grid):
    """Integrals over each cell: of the values, their gradients, and the density times the velocity. (Those of the gradients are the
    differences of the faces' means: the values have no jumps)"""
    cells = int(grid.prod())
    inside = ((P.max(1) > 0) & (P.min(1) < grid)).all(1)
    P, V, G = P[inside], V[inside], G[inside]
    whole = volumes(P)
    at, slope, flow = np.zeros((cells, 5)), np.zeros((cells, 5, 3)), np.zeros((cells, 3))
    for p, u, w, k, c, i in pieces(P, V, whole, grid, wrap=False):
        here = i >= 0
        u, w, k, i = u[here], w[here], k[here], i[here]
        total = u.sum(1)
        for j in range(5):
            at[:, j] += np.bincount(i, w / 4 * total[:, j], cells)
            for axis in range(3):
                slope[:, j, axis] += np.bincount(i, w * G[k, j, axis], cells)
        for j in range(3):
            flow[:, j] += np.bincount(i, w / 20 * (total[:, 0] * total[:, 1 + j] + (u[:, :, 0] * u[:, :, 1 + j]).sum(1)), cells)
    return {**named(at, slope), "momentum": flow}


def at_centres(P, V, G, grid):
    """The values at the middle of each cell, from the tetrahedron around it"""
    k, b, i = middles(P, grid, wrap=False)
    order = np.lexsort((b.min(1), i))               # (a middle on a face lies in two tetrahedra: the one it is deepest in)
    last = np.flatnonzero(np.append(i[order][1:] != i[order][:-1], True))
    k, b, i = k[order][last], b[order][last], i[order][last]
    assert (i == np.arange(grid.prod())).all(), "a cell's middle lies in no tetrahedron"
    return named(np.einsum("nc,ncj->nj", b, V[k]), G[k])


def complete(x, side, grid):
    """In a box that is not periodic, the cells that no point beyond its faces could change: those filled by tetrahedra that share no corner
    with one whose circumsphere leaves the box"""
    side, grid, x = np.broadcast_to(np.asarray(side, float), 3), np.broadcast_to(np.asarray(grid), 3), np.asarray(x, float)
    t = Delaunay(x).simplices
    edges = x[t[:, 1:]] - x[t[:, :1]]
    middle = np.linalg.solve(2 * edges, (edges ** 2).sum(-1)[..., None])[..., 0]
    radius = np.sqrt((middle ** 2).sum(1))[:, None]
    middle += x[t[:, 0]]
    open_ones = t[((middle < radius) | (middle > side - radius)).any(1)]
    P, share = x[t[~np.isin(t, open_ones).any(1)]] * grid / side, np.zeros(grid.prod())
    for _, _, w, _, _, i in pieces(P, P, volumes(P), grid, wrap=False):
        share += np.bincount(i, w, len(share))
    return (share > 1 - 1e-9).reshape(*grid, 1)


def voronoi(x, side, grid, m, pad=6.0):
    """'--voronoi': in each cell the mass of the particle nearest to its middle over the volume of that one's Voronoi cell"""
    side, grid = np.broadcast_to(np.asarray(side, float), 3), np.broadcast_to(np.asarray(grid), 3)
    x, m, _, _ = together(np.asarray(x, float), np.asarray(m, float), np.zeros((len(x), 3)), np.zeros(len(x)))
    points, who = images(x, side, pad * (side.prod() / len(x)) ** (1 / 3))
    middle = (np.stack(np.meshgrid(*[np.arange(n) for n in grid], indexing="ij"), -1).reshape(-1, 3) + 0.5) * side / grid
    near = cKDTree(points).query(middle)[1]
    cells, volume = Voronoi(points), {}
    for i in np.unique(near):
        volume[i] = ConvexHull(cells.vertices[cells.regions[cells.point_region[i]]]).volume
    density = np.array([m[who[i]] / volume[i] for i in near]) * side.prod() / m.sum()
    return density.reshape(*grid, 1)
