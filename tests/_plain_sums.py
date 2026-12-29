"""Plain NumPy and SciPy sums that the suites hold lamina's void analysis against: the LambdaCDM background, shells of a sphere
on a periodic grid, the derivatives and the critical points of a field, bootstrap bands, the contrast enclosed by a profile."""
import numpy as np
from scipy import integrate, ndimage

H0, OMEGA_M, OMEGA_L = 67.74, 0.3089, 0.6911          # Planck 2015, as IllustrisTNG has them


def background(z, h0=H0, om=OMEGA_M, ol=OMEGA_L):
    """(a, H in km/s/Mpc, f = dlnD / dlna) at redshift z, D proportional to H int_0^a da' / (a' H)^3."""
    a, ok = 1 / (1 + z), 1 - om - ol
    e = lambda x: np.sqrt(om / x ** 3 + ol + ok / x ** 2)      # noqa: E731
    d = integrate.quad(lambda x: (x * e(x)) ** -3, 0, a, epsrel=1e-12)[0]
    return a, h0 * e(a), (1 / (a ** 2 * d * e(a)) - 1.5 * om / a ** 3 - ok / a ** 2) / e(a) ** 2


def redshifts(anchors):
    """The redshift of every snapshot from the first of {snapshot: redshift} to 99 or the last: between two of them linear in ln a."""
    known = sorted(anchors)
    every = np.arange(known[0], max(99, known[-1]) + 1)
    return dict(zip(every.tolist(), (np.exp(np.interp(every, known, [np.log(1 + anchors[s]) for s in known])) - 1).tolist()))


def sphere(m):
    """(m, 3) directions spread evenly over the sphere, the Fibonacci lattice around y."""
    i = np.arange(m) + 0.5
    y = 1 - 2 * i / m
    r, phi = np.sqrt(1 - y * y), i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), y, r * np.sin(phi)], axis=1)


def shells(grid, centres, radii, m, order=1):
    """'grid' at m points of each sphere: centres (n, 3) in cells with cell i at i, radii (n, k) in cells -> (n, k, m), between
    the cells linearly (order 1) or the nearest one's (0). Of a vector grid, the component along the radius."""
    dirs = sphere(m)
    at = np.moveaxis(np.asarray(centres, float)[:, None, None] + np.asarray(radii, float)[..., None, None] * dirs, -1, 0)
    if order == 0:
        return np.asarray(grid)[tuple(np.floor(at + 0.5).astype(int) % len(grid))].astype(float)
    if grid.ndim == 4:
        return sum(shells(grid[..., k], centres, radii, m) * dirs[:, k] for k in range(3))
    return ndimage.map_coordinates(np.asarray(grid, float), at % len(grid), order=1, mode="grid-wrap")


def within(grid, centre, radius):
    """The cells of a periodic grid whose centres lie within 'radius' (cells) of the cell 'centre', one on the sphere included."""
    n = len(grid)
    d = [(np.arange(n) - c + n // 2) % n - n // 2 for c in centre]
    d2 = sum(x.reshape([-1 if j == i else 1 for j in range(3)]) ** 2 for i, x in enumerate(d))
    return np.asarray(grid)[d2 <= radius ** 2 * (1 + 1e-12)]


def held(at, centres, radii, followed=None):
    """(points, spheres): whether each point lies in each sphere, all in units of the periodic box. With 'followed', the number of
    spheres that come before the others, in one sphere at most: the nearest in units of its radius, the followed ones first."""
    d = at[:, None] - centres
    r2 = ((d - np.rint(d)) ** 2).sum(axis=-1)
    inside = r2 <= radii ** 2
    if followed is None:
        return inside
    q = np.where(inside, np.sqrt(r2) / radii + 2.0 * (np.arange(len(radii)) >= followed), np.inf).astype(np.float32)
    return inside & (np.arange(len(radii)) == q.argmin(axis=1)[:, None])


def apart(at, radii, order, n, touch=False):
    """The rows left when, taken in the order given, one is dropped if its centre lies in the sphere of a row kept before it
    (touch: if the two spheres overlap), on a periodic grid of n cells; a row without a radius takes no part."""
    at, radii, kept = np.asarray(at, float), np.asarray(radii, float), []
    for i in order:
        d = at[kept] - at[i]
        d -= n * np.rint(d / n)
        if np.isfinite(radii[i]) and not (np.sqrt((d ** 2).sum(axis=1)) < radii[kept] + touch * radii[i]).any():
            kept.append(i)
    return np.array(sorted(kept), int)


def spectrum(delta, box, edges, window=False, of=()):
    """(the number of modes with edges[i] <= |k| < edges[i + 1], the means over them of |k|, of P(k), and of each function of |k|) of a
    contrast on a periodic grid; window: P over that of a cell, the product of sinc^2(k_i h / 2)."""
    n = len(delta)
    k = 2 * np.pi * np.fft.fftfreq(n, d=box / n)
    power = np.abs(np.fft.fftn(delta)) ** 2 * box ** 3 / float(n) ** 6
    if window:
        s = np.sinc(k * box / n / (2 * np.pi)) ** 2                # np.sinc(x) = sin(pi x) / (pi x)
        power /= s[:, None, None] * s[:, None] * s
    size = np.sqrt(k[:, None, None] ** 2 + k[:, None] ** 2 + k ** 2)
    bins = np.digitize(size, edges) - 1
    bins[0, 0, 0] = -1                                             # (k = 0 is the mean)
    order = np.argsort(bins, axis=None, kind="stable")
    parts = np.split(order, np.searchsorted(bins.ravel()[order], np.arange(len(edges))))[1:-1]
    modes = np.array([len(p) for p in parts])
    mean = lambda x: np.array([np.mean(x.ravel()[p]) if len(p) else np.nan for p in parts])         # noqa: E731
    sizes, back = np.unique(size, return_inverse=True)
    return modes, mean(size), mean(power), *(mean(np.append(0, f(sizes[1:]))[back]) for f in of)


def smoothed(density, sigma):
    """The contrast of a density on a periodic grid, smoothed over sigma cells, in the density's precision."""
    mean = density.mean()
    return ndimage.gaussian_filter((density - mean) / mean, sigma, mode="wrap")


def derivatives(field):
    """(the size of the gradient, the Hessian (n, n, n, 3, 3)) of a field on a periodic grid, per cell, by the transform."""
    k = 2 * np.pi * np.fft.fftfreq(len(field))
    ks, f = (k[:, None, None], k[:, None], k), np.fft.fftn(field)
    back = lambda x: np.fft.ifftn(x).real                          # noqa: E731
    hessian = np.stack([np.stack([back(-a * b * f) for b in ks], -1) for a in ks], -1)
    return np.sqrt(sum(back(1j * a * f) ** 2 for a in ks)), hessian


def potential(contrast, box):
    """phi of nabla^2 phi = 4 pi contrast on a periodic box (G and the mean density 1), with mean 0."""
    k = 2 * np.pi * np.fft.fftfreq(len(contrast), d=box / len(contrast))
    k2 = k[:, None, None] ** 2 + k[:, None] ** 2 + k ** 2
    k2[0, 0, 0] = np.inf
    return np.fft.ifftn(-4 * np.pi * np.fft.fftn(contrast) / k2).real


def minima(field, footprint):
    """The cells of a periodic field that are the lowest of the box of 'footprint' cells around them, as a mask."""
    return field == ndimage.minimum_filter(field, footprint, mode="wrap")


def critical_points(field, footprint, flat=0.1):
    """{kind: its cells} of a periodic field: the extrema of boxes of 'footprint' cells, and as saddles the other cells where the
    gradient is the smallest of the box and below 'flat' of the largest, by the number of the Hessian's negative eigenvalues."""
    gradient, hessian = derivatives(field)
    low, high = minima(field, footprint), minima(-field, footprint)
    rest = np.argwhere(minima(gradient, footprint) & (gradient < flat * gradient.max()) & ~low & ~high)
    falls = (np.linalg.eigvalsh(hessian[tuple(rest.T)]) < 0).sum(axis=1)
    return {"minima": np.argwhere(low), "maxima": np.argwhere(high), "saddle1": rest[falls == 1], "saddle2": rest[falls == 2]}


def enclosed(x, density):
    """Delta(<x) of profiles (..., len(x)) of rho / rho_bar at the shells x: linear between them, flat within the first."""
    x, d = np.asarray(x, float), np.asarray(density, float) - 1
    slope = np.diff(d) / np.diff(x)
    part = [(d[..., i] - slope[..., i] * x[i]) * (x[i + 1] ** 3 - x[i] ** 3) / 3 + slope[..., i] * (x[i + 1] ** 4 - x[i] ** 4) / 4
            for i in range(len(x) - 1)]
    inside = d[..., :1] * x[0] ** 3 / 3
    return 3 * np.concatenate([inside, inside + np.cumsum(np.stack(part, -1), -1)], -1) / x ** 3


def band(values, n_boot, draw, of=np.nanmean):
    """The 16th and 84th percentile over n_boot bootstrap resamples (from the generator 'draw') of the rows' mean."""
    again = of(values[draw.integers(0, len(values), size=(n_boot, len(values)))], axis=1)
    return np.nanpercentile(again, [16, 84], axis=0)
