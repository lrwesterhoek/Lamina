"""Linear theory as the papers write it, which the suites hold lamina's void and halo statistics against: the spectrum of Eisenstein
& Hu (1998, without wiggles), the variance in top-hat spheres, the void size function (Sheth & van de Weygaert 2004; volume
conserving, Jennings, Li & Hu 2013), the shapes of a Gaussian field's minima (Bardeen, Bond, Kaiser & Szalay 1986, BBKS) and
Halofit (Takahashi et al. 2012).
Lengths in Mpc without h. The integrals take lamina's steps, so that the numbers agree to 1e-8."""
from functools import lru_cache

import numpy as np
from scipy.integrate import simpson, trapezoid
from scipy.optimize import brentq
from scipy.special import erf

DELTA_V, DELTA_C = 2.71, 1.686                      # the linear thresholds of a void's shell crossing and of collapse
R_OVER_RL = 0.2 ** (-1 / 3)                         # a void of delta = -0.8: its radius over the Lagrangian one


class Linear:
    """The linear theory of one cosmology, Planck 2015 unless said otherwise."""

    def __init__(self, om=0.3089, ol=0.6911, ob=0.0486, h=0.6774, s8=0.8159, ns=0.9667):
        self.om, self.ol, self.ob, self.h, self.ns = om, ol, ob, h, ns
        k = np.geomspace(1e-5, 1e3, 20000)
        self.amplitude = 1.0
        self.amplitude = s8 ** 2 / self.variance(k, self.power(k), 8 / h)
        self.k = np.geomspace(1e-5, 1e3, 6000)
        self.p0 = self.power(self.k)

    def hubble(self, a):
        """H(a) / H_0."""
        return np.sqrt(self.om / a ** 3 + self.ol + (1 - self.om - self.ol) / a ** 2)

    def growth(self, z):
        """D(z) with D(0) = 1: H(a) int_0^a da' / (a' H)^3."""
        def grown(a):
            x = np.linspace(1e-8, a, 4000)
            return self.hubble(a) * trapezoid((x * self.hubble(x)) ** -3, x)
        return grown(1 / (1 + z)) / grown(1)

    def power(self, k, z=None):
        """P(k), today without a z: k^ns T(k)^2, Eisenstein & Hu's equations 26 and 28 to 31, scaled to sigma_8."""
        om, ob = self.om * self.h ** 2, self.ob * self.h ** 2
        s = 44.5 * np.log(9.83 / om) / np.sqrt(1 + 10 * ob ** 0.75)
        alpha = 1 - 0.328 * np.log(431 * om) * ob / om + 0.38 * np.log(22.3 * om) * (ob / om) ** 2
        gamma = self.om * self.h * (alpha + (1 - alpha) / (1 + (0.43 * k * s) ** 4))
        q = k / self.h * (2.7255 / 2.7) ** 2 / gamma
        log = np.log(2 * np.e + 1.8 * q)
        p = self.amplitude * k ** self.ns * (log / (log + (14.2 + 731 / (1 + 62.5 * q)) * q * q)) ** 2
        return p if z is None else p * self.growth(z) ** 2

    def halofit(self, k, z):
        """The nonlinear P(k) of Takahashi et al., equations A4 to A13, for a cosmological constant. The scale k_sigma where the variance
        in a Gaussian is 1, and there the slope n and the curvature c, by finite differences of Simpson sums."""
        grid = np.geomspace(1e-5, 1e3, 40001)
        d2 = self.power(grid, z) * grid ** 3 / (2 * np.pi ** 2)
        log = lambda r: np.log(simpson(d2 * np.exp(-(grid * np.exp(r)) ** 2), x=np.log(grid)))         # noqa: E731
        r, e = brentq(log, np.log(1e-2), np.log(10 ** 3.5), xtol=1e-13), 1e-3
        n, c = -3 - (log(r + e) - log(r - e)) / (2 * e), -(log(r + e) - 2 * log(r) + log(r - e)) / e ** 2
        a = 1 / (1 + z)
        om, ol = self.om / a ** 3 / self.hubble(a) ** 2, self.ol / self.hubble(a) ** 2
        an = 10 ** (1.5222 + 2.8553 * n + 2.3706 * n ** 2 + 0.9903 * n ** 3 + 0.2250 * n ** 4 - 0.6038 * c)
        bn = 10 ** (-0.5642 + 0.5864 * n + 0.5716 * n ** 2 - 1.5474 * c)
        cn = 10 ** (0.3698 + 2.0404 * n + 0.8161 * n ** 2 + 0.5869 * c)
        gn = 0.1971 - 0.0843 * n + 0.8460 * c
        alpha = abs(6.0835 + 1.3373 * n - 0.1959 * n ** 2 - 5.5274 * c)
        beta = 2.0379 - 0.7354 * n + 0.3157 * n ** 2 + 1.2490 * n ** 3 + 0.3980 * n ** 4 - 0.1682 * c
        nu = 10 ** (5.2105 + 3.6902 * n)
        flat = ol / (1 - om)                          # (1 in a flat universe)
        f1, f2, f3 = (flat * om ** i + (1 - flat) * om ** j for i, j in ((-0.0307, -0.0732), (-0.0585, -0.1423), (0.0743, 0.0725)))
        k = np.asarray(k, float)
        linear, y = self.power(k, z) * k ** 3 / (2 * np.pi ** 2), k * np.exp(r)
        two_haloes = linear * (1 + linear) ** beta / (1 + alpha * linear) * np.exp(-(y / 4 + y ** 2 / 8))
        one_halo = an * y ** (3 * f1) / (1 + bn * y ** f2 + (f3 * cn * y) ** (3 - gn)) / (1 + nu / y ** 2)
        return (two_haloes + one_halo) * 2 * np.pi ** 2 / k ** 3

    @staticmethod
    def variance(k, power, r):
        x = np.outer(r, k)
        with np.errstate(invalid="ignore"):
            w = np.where(x > 1e-6, 3 * (np.sin(x) - x * np.cos(x)) / x ** 3, 1.0)
        return trapezoid(power * w ** 2 * k ** 3 / (2 * np.pi ** 2), np.log(k), axis=1)

    def sigma(self, r, z=0.0):
        """The rms contrast in spheres of radius r."""
        return np.sqrt(self.variance(self.k, self.p0, np.atleast_1d(r))) * self.growth(z)

    def moments(self, smooth, z=0.0):
        """(sigma_0, sigma_1, sigma_2) of the field smoothed with a Gaussian (BBKS 4.6a), and gamma = sigma_1^2 / (sigma_0 sigma_2)."""
        k = self.k
        s = [np.sqrt(trapezoid(self.p0 * np.exp(-(k * smooth) ** 2) * k ** (3 + 2 * j) / (2 * np.pi ** 2), np.log(k))) for j in range(3)]
        return *(self.growth(z) * x for x in s), s[1] ** 2 / (s[0] * s[2])

    def dn_dlnr(self, r, z=0.0, model="vdn"):
        """Voids of radius r per Mpc^3 and lnR."""
        r = np.atleast_1d(np.asarray(r, float))
        linear = r / R_OVER_RL
        slope = (np.log(self.sigma(linear * np.exp(-1e-3), z)) - np.log(self.sigma(linear * np.exp(1e-3), z))) / 2e-3
        return crossing(self.sigma(linear, z)) * slope / (4 / 3 * np.pi * (r if model == "vdn" else linear) ** 3)

    def dn_dlnr_binned(self, edges, z=0.0, model="vdn"):
        """dn/dlnR averaged in lnR over each bin, which is what a histogram measures."""
        return np.array([self.dn_dlnr(np.geomspace(a, b, 21), z, model).mean() for a, b in zip(edges, edges[1:])])

    def number_between(self, lo, hi, z=0.0, model="vdn"):
        r = np.geomspace(lo, hi, 81)
        return trapezoid(self.dn_dlnr(r, z, model), np.log(r))

    def number_above(self, r, z=0.0, model="vdn"):
        """n(>R) for each of the radii, to 100 times the largest."""
        grid = np.geomspace(min(r), 100 * max(r), 1200)
        f, x = self.dn_dlnr(grid, z, model), np.log(grid)
        parts = (f[1:] + f[:-1]) / 2 * np.diff(x)
        return np.interp(np.log(r), x, np.append(np.cumsum(parts[::-1])[::-1], 0))

    def draw(self, rng, box, lo, hi):
        """The radii and centres of the voids between lo and hi in a box today, drawn from the volume-conserving function."""
        r = np.geomspace(lo, hi, 400)
        f = self.dn_dlnr(r)
        above = np.append(0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(np.log(r))))
        n = rng.poisson(box ** 3 * above[-1])
        return np.exp(np.interp(rng.uniform(0, above[-1], n), above, np.log(r))), rng.uniform(0, box, size=(n, 3))


def crossing(sigma):
    """The share of random walks per ln(1/sigma) that first cross the void's threshold and not the cloud's before it (Sheth & van
    de Weygaert), its one-barrier limit where the series would need many terms."""
    sigma = np.asarray(sigma, float)
    share = DELTA_V / (DELTA_C + DELTA_V)
    x = share * sigma / DELTA_V
    one = np.sqrt(2 / np.pi) * DELTA_V / sigma * np.exp(-0.5 * (DELTA_V / sigma) ** 2)
    j = np.pi * np.arange(1, 42)[:, None]
    series = 2 * (np.exp(-0.5 * (j * x) ** 2) * j * x ** 2 * np.sin(j * share)).sum(axis=0)
    return np.maximum(np.where(x < 0.1, one, series), 0)


# ---- the ellipticity e and prolateness p of the minima of a Gaussian field

CURVATURE = np.linspace(0.02, 8, 400)


def peak_curvatures(heights=None, gamma=0.5):
    """How often each CURVATURE x occurs, of all peaks or of those of the heights nu given (BBKS A14, A15)."""
    x, a = CURVATURE, np.sqrt(2.5)
    f = ((x ** 3 - 3 * x) / 2 * (erf(a * x) + erf(a * x / 2))
         + np.sqrt(2 / (5 * np.pi)) * ((31 * x * x / 4 + 1.6) * np.exp(-5 * x * x / 8) + (x * x / 2 - 1.6) * np.exp(-2.5 * x * x))).clip(0)
    if heights is None:
        w = f * np.exp(-x * x / 2)
        return w / w.sum()
    w = f * np.exp(-0.5 * (x - gamma * np.asarray(heights, float)[:, None]) ** 2 / (1 - gamma ** 2))
    w = (w / w.sum(axis=1, keepdims=True)).mean(axis=0)
    return w / w.sum()


@lru_cache
def shape_pdfs(n):
    """(e, p, and per CURVATURE the share of the peaks in each cell of e and p), BBKS 7.6 on n x 2n cells."""
    e, p = (np.arange(n) + 0.5) / (2 * n), (np.arange(2 * n) + 0.5) / (2 * n) - 0.5
    at, ap = e[:, None], p
    inside = (ap <= at) & (ap >= np.where(at <= 0.25, -at, 3 * at - 1))
    w = np.where(inside, at * (at ** 2 - ap ** 2) * (1 - 2 * ap) * ((1 + ap) ** 2 - 9 * at ** 2), 0).clip(0)
    parts = (w * np.exp(-2.5 * x * x * (3 * at ** 2 + ap ** 2)) for x in CURVATURE)
    return e, p, [q / q.sum() for q in parts]


def shape_pdf(heights=None, gamma=0.5, n=241):
    """(e, p, the share of the minima in each cell of e and p)."""
    e, p, parts = shape_pdfs(n)
    return e, p, sum(w * q for w, q in zip(peak_curvatures(heights, gamma), parts))


def shape_percentiles(heights=None, gamma=0.5):
    """The 16th, 50th and 84th percentile of e and of p."""
    e, p, pdf = shape_pdf(heights, gamma)
    out = []
    for grid, share in ((e, pdf.sum(axis=1)), (p, pdf.sum(axis=0))):
        half = (grid[1] - grid[0]) / 2
        out.append(np.interp((0.16, 0.5, 0.84), np.append(0, np.cumsum(share)) / share.sum(), np.append(grid - half, grid[-1] + half)))
    return out
