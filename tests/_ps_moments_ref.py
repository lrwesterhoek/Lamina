"""PS-DTFE's cell averages by brute force, for tests/ps_flat_partition_test.py: scipy's Delaunay tessellation of the periodic sheet, every
tetrahedron cut into tetrahedra of one cell each (numpy, double precision), and plain sums over those. Shares nothing with the program
but its rule for flat tetrahedra."""
import numpy as np
from scipy.spatial import Delaunay

PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def tetrahedra(q, x, v, side, pad=5.0):
    """The tetrahedra of the sheet (centroid in the box): corners' positions, velocities, masses (each particle's mass 1, shared evenly
    by its tetrahedra). Those flatter than 1e-6 of their size cubed are left out, as the program does"""
    n = len(q)
    h = pad * side / round(n ** (1 / 3))
    x = x + side * np.round((q - x) / side)
    points, who = [], []
    for s in np.ndindex(3, 3, 3):
        p = q + (np.array(s) - 1) * side
        k = ((p > -h) & (p < side + h)).all(1)
        points.append(p[k])
        who.append(np.flatnonzero(k))
    points, who = np.concatenate(points), np.concatenate(who)
    t = Delaunay(points).simplices
    c = points[t].mean(1)
    t = t[((c >= 0) & (c < side)).all(1)]
    p = (x[who] + points - q[who])[t]
    size = ((p[:, :, None] - p[:, None, :]) ** 2).sum(-1).sum(2).max(1) / 3
    keep = np.abs(np.linalg.det(p[:, 1:] - p[:, :1])) >= 1e-6 * size ** 1.5
    t, p = t[keep], p[keep]
    share = 1.0 / np.bincount(who[t].ravel(), minlength=n)
    return p, v[who][t], share[who[t]].sum(1)


def cut(P, V, m, r, C, axis):
    """All of them cut at the planes of an axis until each lies in one cell (C); m the masses, r carried along"""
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


def averages(q, x, v, side, grid, step=2000):
    """The program's grids by their file names: density, momentum, density-weighted velocity and its divergence, dispersion, density
    gradient. The dispersion is summed about each cell's own mean velocity, found in a pass before"""
    P, V, m = tetrahedra(q, x, v, side)
    P = P * grid / side
    rho = m / (np.abs(np.linalg.det(P[:, 1:] - P[:, :1])) / 6)
    cells = grid ** 3
    M, MV, MM = np.zeros(cells), np.zeros((cells, 3)), np.zeros((cells, 6))
    R, RV = np.zeros((cells, 3)), np.zeros((cells, 3, 3))   # the density and the momentum through each cell's three lower faces
    mean = None
    for second in (False, True):
        for a in range(0, len(m), step):
            s = slice(a, a + step)
            d = (P[s], V[s], m[s], rho[s], np.zeros((len(m[s]), 3)))
            for axis in range(3):
                d = cut(*d, axis)
            p, u, w, r, c = d
            c = np.mod(c, grid).astype(np.int64)
            i = (c[:, 0] * grid + c[:, 1]) * grid + c[:, 2]
            if second:
                u = u - mean[i][:, None, :]
                total = u.sum(1)
                for k, (e, f) in enumerate(PAIRS):
                    MM[:, k] += np.bincount(i, w / 20 * (total[:, e] * total[:, f] + (u[:, :, e] * u[:, :, f]).sum(1)), cells)
                continue
            M += np.bincount(i, w, cells)
            for j in range(3):
                MV[:, j] += np.bincount(i, w * u[:, :, j].mean(1), cells)
            for axis in range(3):
                on = p[:, :, axis] == np.floor(p[:, :, axis].min(1))[:, None]
                k = np.flatnonzero(on.sum(1) == 3)
                o, rows = np.argsort(~on[k], 1, kind="stable")[:, :3], np.arange(len(k))[:, None]
                t, tu = p[k][rows, o], u[k][rows, o]
                e, f = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
                b, g = (axis + 1) % 3, (axis + 2) % 3
                area = 0.5 * np.abs(e[:, b] * f[:, g] - e[:, g] * f[:, b]) * r[k]
                R[:, axis] += np.bincount(i[k], area, cells)
                for j in range(3):
                    RV[:, axis, j] += np.bincount(i[k], area * tu[:, :, j].mean(1), cells)
        if mean is None:
            mean = MV / np.maximum(M, 1e-300)[:, None]
    unit, dx = cells / len(q), side / grid
    gradient, divergence = np.empty((cells, 3)), np.zeros(cells)
    for axis in range(3):
        f, fv = R[:, axis].reshape(grid, grid, grid), RV[:, axis, axis].reshape(grid, grid, grid)
        above, abovev = np.roll(f, -1, axis), np.roll(fv, -1, axis)
        gradient[:, axis] = ((above - f) * unit / dx).ravel()
        divergence += ((abovev / above - fv / f) / dx).ravel()
    sigma = MM / np.maximum(M, 1e-300)[:, None]
    return {"a_den": M * unit, "a_momentum": MV * unit, "a_velRho": mean, "a_velDispTensor": sigma, "a_velDisp": sigma[:, 0] + sigma[:, 3] + sigma[:, 5],
            "a_denGrad": gradient, "a_velDivRho": divergence}
