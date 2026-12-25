#!/usr/bin/env python3
"""Tests for ./lamina phase-halos (src/analysis/tool_phasehalos.cc) on the synthetic simulation of tests/_halo_sim.py,
against Python's own numbers:
  * the cells' stream classes (single-stream by io.single_stream_mask's rule: the 1e-3 tolerance and the hidden-streams
    bit, then the --stream-edges bins; --streams cell_streams counts <= 1 as single) and the collapse classes of the
    caustic bitmask, with the volume and the grid's mass in each;
  * the halos (groups, centrals or subhalos, from the catalogue chunks or the trees) and their R200, the stream class
    of the centre's cell, the counts and masses per halo-mass bin;
  * the mean stream count and the multi-stream fraction within R200, the profiles in shells of r / R200, the radius
    where the multi-stream fraction first falls below a level, and the stacks per mass bin with their bootstrap bands
    (drawn as numpy's Generator draws them);
  * the log-spaced profiles of the stream count and the grid's density (means on Fibonacci spheres, trilinear) and of
    the particles' density (counts in log shells), their Savitzky-Golay log slopes and steepest points (the boundary
    by default; the splashback radius), the median stacks per mass and Gamma bin with bands (their own draws); the
    finder on a profile whose steepest point is known;
  * the FoF mass of the catalogue against the box, and every particle in its cell split by FoF membership;
  * --accretion: Gamma_dyn over Diemer's crossing time (Python's quadrature) and Gamma over ln 1.5 from the group's
    M200m along the main branch (walked here), nu200m (the oracle's sigma), the stacks per Gamma bin, Spearman's rank
    correlation, More et al.'s and Diemer 2020's R_sp / R200m (the replica checked against Colossus' numbers); with
    --gamma dlna --gamma-mass subhalo, lamina halo-assembly's Gamma for the same central;
  * the options, what happens without the caustic grid or the particles, the refusals; plot_phase_halos.py drawing
    the table.
Usage:  python3 tests/py_lamina_phase_halos_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_phase_halos_", paths=("python", "python/plot", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")

import _halo_sim as hsim   # noqa: E402

SIM = hsim.Sim(TMP / "data")
SNAPDIR = SIM.sim / f"snapdir_{hsim.SNAP:03d}"
H, N = hsim.H, hsim.N
NAN = float("nan")


def lamina(*args, check_rc=True, snapdir=SNAPDIR):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), "phase-halos", str(snapdir), *map(str, args)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina phase-halos failed ({p.returncode}): {p.stderr.strip()[-800:]}"
    return p


def read_table(path):
    import h5py
    with h5py.File(path, "r") as f:
        t = {k: f[k][()] for k in f}
        t.update({f"@{k}": (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()})
    return t


def close(name, a, b, rel=1e-10, atol=0.0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{name}: NaN in other places ({int(np.isnan(a).sum())} vs " \
                                                     f"{int(np.isnan(b).sum())}; first {np.argwhere(np.isnan(a) != np.isnan(b))[0]})"
    f = np.isfinite(a)
    err = np.abs(a[f] - b[f]) - atol
    bad = err > rel * np.maximum(np.abs(b[f]), 1e-300)
    assert not bad.any(), f"{name} differs at {int(bad.sum())} of {int(f.sum())} (first: {a[f][bad][0]!r} vs {b[f][bad][0]!r})"


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    nan = a.dtype.kind == "f" and b.dtype.kind == "f"
    assert a.shape == b.shape and np.array_equal(a, b, equal_nan=nan), f"{name}: {a.ravel()[:8]} vs {b.ravel()[:8]} " \
                                                        f"(shapes {a.shape}, {b.shape})"


def names(t, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in t[key]]


# ------------------------------------------------------------------------------------------------- Python's numbers

def stream_bins(field="streams", edges=(3.0, 10.0, 30.0, 100.0)):
    """0 single-stream, 1 + b the multi-stream bin b, per cell (C order as the grids are stored)."""
    if field == "cell_streams":
        S = SIM.cell_streams
        single = S <= np.float32(1.0)
    else:
        S = SIM.streams
        single = np.abs(S - np.float32(1.0)) <= np.float32(1e-3)
        single &= (np.rint(SIM.hidden).astype(np.int64) & 1) == 0
    b = (1 + np.searchsorted(np.asarray(edges, float), S.astype(np.float64), side="right")).astype(np.int64)
    b[single] = 0
    return S, b


def caustic_classes():
    m = np.rint(SIM.cls).astype(np.int64)
    k = np.zeros(m.shape, np.int64)
    for j in range(4):
        k[(m & (1 << (2 + j))) != 0] = j + 1
    return k


def halos(kind="groups", mass="", minp=100, box=hsim.BOX):
    """ids, particle counts, masses (Msun), positions (Mpc) and R200 (Mpc, NaN where none) of the kept halos."""
    G, S = SIM.G, SIM.S
    to_mpc = 1.0 / H / 1000.0
    mass = mass or ("m200c" if kind == "groups" else "subhalo")
    rcol = "Group_R_Mean200" if mass == "m200m" else "Group_R_Crit200"
    gm = {"m200c": "Group_M_Crit200", "m200m": "Group_M_Mean200", "fof": "GroupMass"}
    if kind == "groups":
        ids = np.arange(len(G["GroupLen"]))
        n, pos, m, r = G["GroupLen"].astype(np.int64), G["GroupPos"], G[gm[mass]], G[rcol]
    else:
        ids = np.arange(len(S["SubhaloLen"]))
        grnr = S["SubhaloGrNr"].astype(np.int64)
        central = SIM.first[grnr] == ids
        n, pos = S["SubhaloLen"].astype(np.int64), S["SubhaloPos"]
        m = S["SubhaloMass"] if mass == "subhalo" else G[gm[mass]][grnr]
        r = np.where(central, G[rcol][grnr], 0.0)
        if kind == "centrals":
            ids, n, pos, m, r = ids[central], n[central], pos[central], m[central], r[central]
    keep = n >= minp
    p = np.mod(pos[keep].astype(np.float64) * to_mpc, box)
    rr = r[keep].astype(np.float64)
    return dict(id=ids[keep], n=n[keep], mass=m[keep].astype(np.float64) * (1e10 / H), pos=p,
                r200=np.where(rr > 0, rr * to_mpc, NAN))


def around(S, sbin, p, R, prof, x_max, nx, box):
    """Within R200: (mean streams, multi fraction); the shells: (mean streams, multi fraction) as float32, as the
    tool walks the cells about the halo."""
    cell = box / N
    cg = p / cell
    reach = (x_max if prof else 1.0) * R
    ax = []
    for a in range(3):
        lo = int(np.floor(cg[a] - reach / cell - 0.5))
        hi = int(np.ceil(cg[a] + reach / cell))
        idx = np.arange(lo, hi + 1)
        ax.append((idx, (idx + 0.5 - cg[a]) * cell))
    (ii, di), (jj, dj), (kk, dk) = ax
    x = np.sqrt(di[:, None, None] * di[:, None, None] + dj[None, :, None] * dj[None, :, None]
                + dk[None, None, :] * dk[None, None, :]) / R
    s = S[np.ix_(ii % N, jj % N, kk % N)].astype(np.float64)
    multi = sbin[np.ix_(ii % N, jj % N, kk % N)] != 0
    inside = x < 1.0
    res = [NAN, NAN, None, None]
    if inside.any():
        res[0] = s[inside].sum() / inside.sum()
        res[1] = multi[inside].sum() / inside.sum()
    if prof:
        pm = np.full(nx, np.nan, np.float32)
        pf = np.full(nx, np.nan, np.float32)
        ok = x < x_max
        sh = np.minimum(nx - 1, (x[ok] / x_max * nx).astype(np.int64))
        cnt = np.bincount(sh, minlength=nx)
        ssum = np.bincount(sh, weights=s[ok], minlength=nx)
        smul = np.bincount(sh, weights=multi[ok].astype(float), minlength=nx)
        has = cnt > 0
        pm[has] = (ssum[has] / cnt[has]).astype(np.float32)
        pf[has] = (smul[has] / cnt[has]).astype(np.float32)
        res[2], res[3] = pm, pf
    return res


def boundary_of(pf, x_mid, level=0.5):
    prev_x = prev_f = NAN
    for j in range(len(pf)):
        f = float(pf[j])
        if not np.isfinite(f):
            continue
        if f < level:
            return prev_x + (prev_f - level) / (prev_f - f) * (x_mid[j] - prev_x) if np.isfinite(prev_f) else x_mid[j]
        prev_x, prev_f = x_mid[j], f
    return NAN


GOLDEN = np.pi * (3.0 - np.sqrt(5.0))


def trilinear(g, x, cell):
    """Cell-centred periodic trilinear interpolation of grid g at points x (Mpc, (n, 3))."""
    n = g.shape[0]
    u = x / cell - 0.5
    i0 = np.floor(u).astype(np.int64)
    f = u - i0
    v = np.zeros(len(x))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                v += w * g[(i0[:, 0] + dx) % n, (i0[:, 1] + dy) % n, (i0[:, 2] + dz) % n]
    return v


def sphere_profiles(S, rho, den_mean, p, R, cell, x_mid):
    """The tool's log-spaced profiles: means over a Fibonacci lattice on the sphere at each bin's radius (about two
    points per cell area, 32 to 20000), trilinear; the density over the grid's mean; bins inside half a cell NaN.
    float32 like the table."""
    ps, pr = np.full(len(x_mid), np.nan, np.float32), np.full(len(x_mid), np.nan, np.float32)
    for j, xm in enumerate(x_mid):
        r = xm * R
        if r < 0.5 * cell:
            continue
        m = int(np.clip(int(np.ceil(8.0 * np.pi * (r / cell) * (r / cell))), 32, 20000))
        k = np.arange(m, dtype=np.float64)
        z = 1.0 - (2.0 * k + 1.0) / m
        rh = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        phi = GOLDEN * k
        pts = np.stack([p[0] + r * rh * np.cos(phi), p[1] + r * rh * np.sin(phi), p[2] + r * z], axis=1)
        ps[j] = np.float32(trilinear(S, pts, cell).sum() / m)
        pr[j] = np.float32(trilinear(rho, pts, cell).sum() / m / den_mean)
    return ps, pr


def satellite_particles():
    """The particles of every group's satellite subhalos: the snapshot comes in group order, each group's subhalos the
    central first, then its fuzz."""
    gl = SIM.G["GroupLenType"][:, 1].astype(np.int64)
    first, nsub = SIM.G["GroupFirstSub"].astype(np.int64), SIM.G["GroupNsubs"].astype(np.int64)
    sl = SIM.S["SubhaloLenType"][:, 1].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(gl)[:-1]])
    m = np.zeros(len(SIM.particles), bool)
    for g in range(len(gl)):
        if nsub[g] >= 2:
            m[off[g] + sl[first[g]]:off[g] + sl[first[g]:first[g] + nsub[g]].sum()] = True
    return m


def particle_profiles(h, sel, box, xl_edges, nl, satellites=True):
    """rho / rho_bar in the log shells about the halos 'sel' from every particle (min image, ckpc/h), or without the
    satellites' (satellites=False): the count over the box's mean count (of all particles) in the shell."""
    box_h = box * H * 1000.0
    to_h = H * 1000.0
    P = SIM.particles.astype(np.float64)
    nbar = len(P) / (box_h * box_h * box_h)
    if not satellites:
        P = P[~satellite_particles()]
    lx0, lx1 = xl_edges[0], xl_edges[-1]
    dlnx = np.log(lx1 / lx0) / nl
    out = np.full((len(sel), nl), np.nan, np.float32)
    for k, q in enumerate(sel):
        c, R = h["pos"][q] * to_h, h["r200"][q] * to_h
        d = P - c
        d -= box_h * np.rint(d / box_h)
        d2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
        ok = (d2 < (lx1 * R) * (lx1 * R)) & (d2 >= (lx0 * R) * (lx0 * R))
        b = np.floor(np.log(np.sqrt(d2[ok]) / (lx0 * R)) / dlnx).astype(np.int64)
        cnt = np.bincount(b[(b >= 0) & (b < nl)], minlength=nl)
        v = 4.0 / 3.0 * np.pi * R ** 3 * (xl_edges[1:] ** 3 - xl_edges[:-1] ** 3)
        out[k] = (cnt / (nbar * v)).astype(np.float32)
    return out


def savgol_slope(y, dx, window=15, order=4):
    """d y / d ln x at each window's centre (the last axis), NaN where the window leaves the array or holds a NaN."""
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.signal import savgol_coeffs
    c = savgol_coeffs(window, order, deriv=1, delta=dx, use="dot")
    y = np.asarray(y, np.float64)
    m = window // 2
    out = np.full(y.shape, np.nan)
    out[..., m:y.shape[-1] - m] = sliding_window_view(y, window, axis=-1) @ c
    return out


def steepest(lnx, slope, x_min):
    """The deepest local minimum of the slope beyond x_min (finite neighbours, at most both), refined by the parabola
    through them; NaN without one or when the outermost finite slope beyond it is steeper."""
    best = None
    for j in range(1, len(slope) - 1):
        if not lnx[j] >= np.log(x_min) or not np.isfinite(slope[j - 1:j + 2]).all():
            continue
        if not (slope[j] <= slope[j - 1] and slope[j] <= slope[j + 1]):
            continue
        if best is None or slope[j] < slope[best]:
            best = j
    if best is None:
        return NAN, NAN
    outer = [j for j in range(best + 1, len(slope)) if lnx[j] >= np.log(x_min) and np.isfinite(slope[j])]
    if outer and slope[outer[-1]] < slope[best]:
        return NAN, NAN
    a, b, c = slope[best - 1], slope[best], slope[best + 1]
    den = a - 2 * b + c
    d = 0.5 * (a - c) / den if den > 0 else 0.0
    d = max(-0.5, min(0.5, d))
    return float(np.exp(lnx[best] + d * (lnx[best + 1] - lnx[best]))), float(b - 0.25 * (a - c) * d)


def steepest_of(prof, lnx, dlnx, window=15, order=4, x_min=0.8):
    y = np.full(len(prof), np.nan)
    ok = np.isfinite(prof) & (prof > 0)
    y[ok] = np.log(prof[ok].astype(np.float64))
    return steepest(lnx, savgol_slope(y, dlnx, window, order), x_min)


def ln_pos(v):
    y = np.full(np.shape(v), np.nan)
    ok = np.asarray(v) > 0
    y[ok] = np.log(np.asarray(v)[ok])
    return y


def log_stacks(kinds, rows, lnx, dlnx, n_boot, seed, min_count, window, order, sp_min, coverage=0.8):
    """Per row (a boolean mask over the kept halos): the median log-spaced profile, its log slope, the steepest point,
    and bootstrap bands of the profile and of the steepest point, drawn from their own Generator (seed + 1), kinds
    then rows."""
    import warnings
    rng = np.random.default_rng(seed + 1)
    nl, NR = len(lnx), len(rows)
    out = {}
    for name, P, row_of in kinds:
        if P is None:
            continue
        P64 = P.astype(np.float64)
        prof3, slope = np.full((NR, nl, 3), NAN), np.full((NR, nl), NAN)
        sp3, smin, cnt = np.full((NR, 3), NAN), np.full(NR, NAN), np.zeros(NR, np.int64)
        for r, inn in enumerate(rows):
            rws = row_of[(row_of >= 0) & inn]
            cnt[r] = len(rws)
            if len(rws) < min_count:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(P64[rws], axis=0)
            med[np.isfinite(P64[rws]).sum(axis=0) < coverage * len(rws)] = NAN     # most of the halos in each bin
            sl = savgol_slope(ln_pos(med), dlnx, window, order)
            prof3[r, :, 0], slope[r] = med, sl
            sp3[r, 0], smin[r] = steepest(lnx, sl, sp_min)
            m = len(rws)
            draws = rng.integers(0, m, n_boot * m).reshape(n_boot, m)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bmed = np.nanmedian(P64[rws[draws]], axis=1)
            bmed[np.isfinite(P64[rws[draws]]).sum(axis=1) < coverage * m] = NAN
            bsl = savgol_slope(ln_pos(bmed), dlnx, window, order)
            for j in range(nl):
                prof3[r, j, 1:] = band(bmed[:, j])
            sp3[r, 1:] = point_band(sp3[r, 0], [steepest(lnx, bsl[b], sp_min)[0] for b in range(n_boot)])
        out[name] = (prof3, slope, sp3, smin, cnt)
    return out


def fmed(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return np.median(v) if v.size else NAN


def fmean(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return v.mean() if v.size else NAN


def band(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return tuple(np.percentile(v, [16, 84])) if v.size >= 2 else (NAN, NAN)


def point_band(point, draws):
    """A steepest point's band: none without the point or when fewer than half of the draws find one."""
    d = np.asarray(draws, float)
    return band(d) if np.isfinite(point) and 2 * np.isfinite(d).sum() >= d.size else (NAN, NAN)


# Diemer & Kravtsov 2014's profile (rho / rho_mean against x = r / R200) as lamina fits it: the outer power law capped
# smoothly at 1000 (Colossus' outer term), the parameters rho_s x_s x_t alpha beta gamma b_e s_e
DK_LO = np.array([-4.6, -4.6, -1.2, -3.5, 0.0, -0.7, -6.9, 0.1])
DK_HI = np.array([18.4, 0.7, 1.61, -0.5, 3.0, 3.4, 4.6, 6.0])


def dk14_rho(x, v):
    rs, xs, xt, al, be, ga, b_e, s_e = v
    inner = rs * np.exp(-2.0 / al * ((x / xs) ** al - 1.0))
    T = b_e * (x / 5.0) ** (-s_e)
    return inner * (1.0 + (x / xt) ** be) ** (-ga / be) + 1.0 + 1.0 / (1.0 / T + 1.0 / 1000.0)


def dk14_slope(x, v):
    rs, xs, xt, al, be, ga, b_e, s_e = v
    inner = rs * np.exp(-2.0 / al * ((x / xs) ** al - 1.0))
    u = (x / xt) ** be
    tr = (1.0 + u) ** (-ga / be)
    T = b_e * (x / 5.0) ** (-s_e)
    C = 1.0 / (1.0 / T + 1.0 / 1000.0)
    return (inner * tr * (-2.0 * (x / xs) ** al - ga * u / (1.0 + u)) - s_e * C * C / T) / (inner * tr + 1.0 + C)


DK_TRUNC_SLOPE = 0.25


def dk14_steepest(v, lo, hi, x_min, n=4000):
    """The model's minimum slope on n points uniform in ln x from max(lo, x_min) to hi, refined by the parabola; NaN
    at either end, and NaN where the truncation term adds less than 0.25 to the slope."""
    a, b = np.log(max(lo, x_min)), np.log(hi)
    if not b > a:
        return NAN, NAN
    h = (b - a) / (n - 1)
    s = dk14_slope(np.exp(a + np.arange(n) * h), v)
    k = int(np.argmin(s))
    if k == 0 or k == n - 1:
        return NAN, NAN
    sa, sb, sc = s[k - 1], s[k], s[k + 1]
    den = sa - 2 * sb + sc
    d = max(-0.5, min(0.5, 0.5 * (sa - sc) / den if den > 0 else 0.0))
    x = float(np.exp(a + (k + d) * h))
    u = (x / v[2]) ** v[4]
    if not v[5] * u / (1.0 + u) >= DK_TRUNC_SLOPE:    # the truncation adds too little: not a splashback steepening
        return NAN, NAN
    return x, float(sb - 0.25 * (sa - sc) * d)


def dk14_table_checks(t, pre, kind, gamma_rows, free=False):
    """The table's Diemer & Kravtsov fits of the stacks 'pre'+'kind': the model and its slope from the parameters,
    beta/gamma/alpha as the fixed fit holds them, the reduced chi-square from the stacked median and its band (the
    errors), R_sp where the model is steepest beyond --sp-min (NaN when pinned), and no free parameter that improves
    the fit when nudged (a converged fit). Returns the rows fitted."""
    xm = np.asarray(t["x_log_mid"], float)
    P, prof = t[f"{pre}dk14_params_{kind}"], t[f"{pre}log_{kind}"]
    pin, nu = t[f"{pre}dk14_pinned_{kind}"].astype(bool), t[f"{pre}dk14_nu_{kind}"]
    sp_min = float(t["@sp_min"])
    rows = 0
    for k in range(P.shape[0]):
        v = P[k]
        if not np.isfinite(v).all():
            assert not np.isfinite(t[f"{pre}dk14_rsp_{kind}"][k, 0]), (pre, kind, k)
            continue
        rows += 1
        close(f"{pre}{kind} {k} model", t[f"{pre}dk14_model_{kind}"][k], dk14_rho(xm, v), rel=1e-12)
        close(f"{pre}{kind} {k} slope", t[f"{pre}dk14_slope_{kind}"][k], dk14_slope(xm, v), rel=1e-9)
        if not free:
            assert (v[4], v[5]) == ((6.0, 4.0) if gamma_rows else (4.0, 8.0)), (pre, kind, k, v)
            if np.isfinite(nu[k]):
                close(f"{pre}{kind} {k} alpha", v[3], 0.155 + 0.0095 * nu[k] ** 2, rel=1e-12)
        fixed = np.zeros(8, bool) if free else np.array([0, 0, 0, np.isfinite(nu[k]), 1, 1, 0, 0], bool)
        md, lo, hi = prof[k, :, 0], prof[k, :, 1], prof[k, :, 2]
        use = (md > 0) & (lo > 0) & (hi > 0)
        y = np.log(md[use])
        sg = np.maximum(0.5 * (np.log(hi[use]) - np.log(lo[use])), float(t["@dk14_sigma_floor"]))

        def chi2(vv):
            return float((((np.log(dk14_rho(xm[use], vv)) - y) / sg) ** 2).sum())
        c0 = chi2(v)
        close(f"{pre}{kind} {k} chi2", t[f"{pre}dk14_chi2_{kind}"][k], c0 / (use.sum() - (~fixed).sum()), rel=1e-9)
        tt = np.where(np.arange(8) == 7, v, np.log(np.where(np.arange(8) == 7, 1.0, v)))
        for i in np.flatnonzero(~fixed):
            for step in (-1e-3, 1e-3):
                t2 = tt.copy()
                t2[i] += step
                if not DK_LO[i] <= t2[i] <= DK_HI[i]:
                    continue
                v2 = np.where(np.arange(8) == 7, t2, np.exp(t2))
                assert chi2(v2) >= c0 * (1 - 1e-5), (pre, kind, k, i, step, chi2(v2), c0)
        at = (tt[:3] <= DK_LO[:3] + 1e-6) | (tt[:3] >= DK_HI[:3] - 1e-6)
        assert bool(pin[k]) == bool((at & ~fixed[:3]).any()), (pre, kind, k, tt[:3] - DK_LO[:3], DK_HI[:3] - tt[:3], pin[k])
        rsp = t[f"{pre}dk14_rsp_{kind}"][k]
        if pin[k]:
            assert not np.isfinite(rsp[0]), (pre, kind, k, rsp)
        else:
            x_sp, s_sp = dk14_steepest(v, xm[use][0], xm[use][-1], sp_min)
            close(f"{pre}{kind} {k} R_sp", rsp[0], x_sp, rel=1e-9)
            close(f"{pre}{kind} {k} slope at R_sp", t[f"{pre}dk14_slope_min_{kind}"][k], s_sp, rel=1e-9)
        if np.isfinite(rsp[1]) and np.isfinite(rsp[2]):
            assert rsp[1] <= rsp[2], (pre, kind, k, rsp)
    return rows


def dk14_check_fit(start, fixed, lnx, y, sg, mode="fixed"):
    """lamina's own fit (the hidden --dk14-check) of ln rho at ln x: R_sp, its slope, chi2, pinned, the parameters."""
    f = TMP / "dk14_check.txt"
    with open(f, "w") as fh:
        fh.write(" ".join(repr(float(a)) for a in start) + " " + " ".join(str(int(b)) for b in fixed) + "\n")
        for row in zip(lnx, y, sg):
            fh.write(" ".join(repr(float(a)) for a in row) + "\n")
    p = subprocess.run([str(LAMINA), "phase-halos", "--dk14-check", str(f), "--dk14", mode], capture_output=True,
                       text=True)
    v = [float(a) for a in p.stdout.split()]
    return v[0], v[1], v[2], bool(v[3]), np.array(v[4:12])


def dk14_recovery():
    """Profiles of known parameters (a fast accretor, a slow one with Gamma-selected beta/gamma, a concentrated one):
    the fit finds their steepest point to 0.1% without noise and 3% with 3% noise; a pure power law has none."""
    lnx = np.log(0.1) + (np.arange(60) + 0.5) * np.log(60.0) / 60
    x = np.exp(lnx)
    rng = np.random.default_rng(11)
    for truth in ((3000, 0.2, 1.0, 0.18, 4, 8, 1.0, 1.5), (3000, 0.2, 1.6, 0.18, 6, 4, 1.5, 1.4),
                  (12000, 0.1, 1.3, 0.16, 4, 8, 2.0, 1.6)):
        truth = np.array(truth, float)
        x_true, s_true = dk14_steepest(truth, x[0], x[-1], 0.8, n=200001)
        start = [1.0, 0.2, 1.5, truth[3], truth[4], truth[5], 1.0, 1.5]
        fx = [0, 0, 0, 1, 1, 1, 0, 0]
        r = dk14_check_fit(start, fx, lnx, np.log(dk14_rho(x, truth)), np.full(60, 0.02))
        assert abs(r[0] / x_true - 1) < 1e-3 and abs(r[1] / s_true - 1) < 1e-3 and not r[3], (truth, r, x_true)
        close("recovered parameters", r[4], truth, rel=1e-3)
        y = np.log(dk14_rho(x, truth)) + rng.normal(0, 0.03, 60)
        for mode, tol in (("fixed", 0.03), ("free", 0.05)):
            r = dk14_check_fit(start, fx, lnx, y, np.full(60, 0.03), mode)
            assert abs(r[0] / x_true - 1) < tol and not r[3], (mode, truth, r[:4], x_true)
    r = dk14_check_fit([1.0, 0.2, 1.5, 0.18, 4, 8, 1.0, 1.5], [0, 0, 0, 1, 1, 1, 0, 0], lnx,
                       np.log(1.0 + 50.0 * x ** -2.5), np.full(60, 0.02))
    assert not np.isfinite(r[0]), r[:4]          # no steepening to find (pinned, or the minimum at an end)
    # TNG300-3's slowest-accreting stack (run 7): the model's slope beyond 0.8 is steepest at 0.81, where the inner
    # profile meets the outer term and the truncation (x_t = 2.1) adds 0.01: no R_sp, though the fit itself is fine
    v = np.array([31766.512, 0.063, 2.112, 0.165, 6.0, 4.0, 1.05, 0.976])
    assert not np.isfinite(dk14_steepest(v, x[0], x[-1], 0.8, n=4000)[0])
    r = dk14_check_fit([1.0, 0.2, 1.5, 0.165, 6, 4, 1.0, 1.5], [0, 0, 0, 1, 1, 1, 0, 0], lnx, np.log(dk14_rho(x, v)),
                       np.full(60, 0.02))
    assert not np.isfinite(r[0]) and not r[3] and r[2] < 1e-3, r[:4]



def reference(t, kind="groups", mass="", field="streams", edges=(3.0, 10.0, 30.0, 100.0), minp=100, x_max=3.0, nx=15,
              pmc=2.0, n_boot=200, seed=0, min_count=5, gamma=None, gamma_edges=None, lx=(0.1, 6.0), nl=60, sg=(15, 4),
              sp_min=0.8, rho_min=1000, method="steepest", level=0.5, coverage=0.8, satellites=True):
    """Every number of the table, from the sim's own arrays."""
    box = float(t["@box_mpc"])
    cell = box / N
    S, sb = stream_bins(field, edges)
    cc = caustic_classes()
    rho = SIM.rho.astype(np.float64)
    nsb = len(edges) + 2
    out = dict(bin_cells=np.bincount(sb.ravel(), minlength=nsb), bin_mass=np.bincount(sb.ravel(), rho.ravel(), nsb),
               class_cells=np.bincount(cc.ravel(), minlength=5), class_mass=np.bincount(cc.ravel(), rho.ravel(), 5))
    h = halos(kind, mass, minp, box)
    nh = len(h["id"])
    out.update(halo_id=h["id"], halo_n_particles=h["n"], halo_mass_msun=h["mass"], halo_r200_mpc=h["r200"])
    me = np.asarray(t["mass_edges"], float)
    nmb = len(me)
    mb = np.searchsorted(me, h["mass"], side="right") - 1
    mb[~(h["mass"] >= me[0])] = -1
    c0 = np.minimum(N - 1, np.floor(h["pos"] / cell).astype(np.int64))
    out["centre_streams"] = S[c0[:, 0], c0[:, 1], c0[:, 2]].astype(np.float64)
    cb = sb[c0[:, 0], c0[:, 1], c0[:, 2]]
    ck = cc[c0[:, 0], c0[:, 1], c0[:, 2]]
    out["centre_bin"], out["centre_class"] = cb, ck
    hb, hbm = np.zeros((nmb + 1, nsb), np.int64), np.zeros((nmb + 1, nsb))
    hc, hcm = np.zeros((nmb + 1, 5), np.int64), np.zeros((nmb + 1, 5))
    for q in range(nh):
        for row in ((mb[q], nmb) if mb[q] >= 0 else (nmb,)):
            hb[row, cb[q]] += 1
            hbm[row, cb[q]] += h["mass"][q]
            hc[row, ck[q]] += 1
            hcm[row, ck[q]] += h["mass"][q]
    out.update(halo_bin_count=hb, halo_bin_mass=hbm, halo_class_count=hc, halo_class_mass=hcm)
    x_edges = x_max * np.arange(nx + 1) / nx
    x_mid = 0.5 * (x_edges[:-1] + x_edges[1:])
    in_mean, in_multi, bnd_frac = np.full(nh, NAN), np.full(nh, NAN), np.full(nh, NAN)
    prof = np.zeros(nh, np.uint8)
    pm, pf = np.full((nh, nx), np.nan, np.float32), np.full((nh, nx), np.nan, np.float32)
    ci = (c0[:, 0], c0[:, 1], c0[:, 2])
    for q in range(nh):
        R = h["r200"][q]
        if not R > 0:
            continue
        prof[q] = R >= pmc * cell
        a = around(S, sb, h["pos"][q], R, bool(prof[q]), x_max, nx, box)
        if np.isfinite(a[0]):
            in_mean[q], in_multi[q] = a[0], a[1]
        else:                                  # R200 inside one cell: the centre's
            in_mean[q], in_multi[q] = float(S[ci][q]), float(sb[ci][q] != 0)
        if prof[q]:
            pm[q], pf[q] = a[2], a[3]
            bnd_frac[q] = boundary_of(pf[q], x_mid, level)
    # the log-spaced profiles on spheres, their steepest slopes; the boundary the stream count's (or the fraction's)
    window, order = sg
    dlnx = np.log(lx[1] / lx[0]) / nl
    xl_edges = lx[0] * np.exp(np.arange(nl + 1) * dlnx)
    lnx = np.log(lx[0]) + (np.arange(nl) + 0.5) * dlnx
    log_index = np.flatnonzero(prof)
    den_mean = rho.sum() / rho.size
    lg_s = np.full((len(log_index), nl), np.nan, np.float32)
    lg_r = np.full((len(log_index), nl), np.nan, np.float32)
    sp = {k: np.full(nh, NAN) for k in ("sp_streams_x", "sp_streams_slope", "sp_rho_grid_x", "sp_rho_grid_slope",
                                         "sp_rho_part_x", "sp_rho_part_slope")}
    for k, q in enumerate(log_index):
        lg_s[k], lg_r[k] = sphere_profiles(S, rho, den_mean, h["pos"][q], h["r200"][q], cell, np.exp(lnx))
        sp["sp_streams_x"][q], sp["sp_streams_slope"][q] = steepest_of(lg_s[k], lnx, dlnx, window, order, sp_min)
        sp["sp_rho_grid_x"][q], sp["sp_rho_grid_slope"][q] = steepest_of(lg_r[k], lnx, dlnx, window, order, sp_min)
    bnd = sp["sp_streams_x"].copy() if method == "steepest" else bnd_frac
    out.update(x_edges=x_edges, x_mid=x_mid, r200_mean_streams=in_mean, r200_multi_fraction=in_multi, profiled=prof,
               profile_mean_streams=pm, profile_multi_fraction=pf, boundary_x=bnd, boundary_fraction_x=bnd_frac,
               x_log_edges=xl_edges, x_log_mid=np.exp(lnx), log_index=log_index, log_streams=lg_s, log_rho_grid=lg_r)
    rng = np.random.default_rng(seed)
    bnd32 = bnd.astype(np.float32).astype(np.float64)
    sm, sf, sbx = np.full((nmb + 1, nx, 3), NAN), np.full((nmb + 1, nx, 3), NAN), np.full((nmb + 1, 3), NAN)
    cnt, nob = np.zeros(nmb + 1, np.int64), np.zeros(nmb + 1, np.int64)
    for row in range(nmb + 1):
        mem = np.flatnonzero(prof.astype(bool) & ((mb == row) | (row == nmb)))
        cnt[row] = len(mem)
        nob[row] = int((~np.isfinite(bnd[mem])).sum())
        if len(mem) < min_count:
            continue
        m = len(mem)
        draws = rng.integers(0, m, n_boot * m)
        picks = [mem[draws[b * m:(b + 1) * m]] for b in range(n_boot)]
        for j in range(nx):
            b1 = band([fmed(pm[pk, j]) for pk in picks])
            b2 = band([fmean(pf[pk, j]) for pk in picks])
            sm[row, j] = (fmed(pm[mem, j]), *b1)
            sf[row, j] = (fmean(pf[mem, j]), *b2)
        sbx[row] = (fmed(bnd32[mem]), *band([fmed(bnd32[pk]) for pk in picks]))
    out.update(stack_count=cnt, stack_no_boundary=nob, stack_mean_streams=sm, stack_multi_fraction=sf,
               stack_boundary_x=sbx)
    if gamma is not None:                      # the Gamma bins, the draws going on from the mass bins'
        ge = np.asarray(gamma_edges, float)
        gb = np.where(np.isfinite(gamma), np.searchsorted(ge, np.nan_to_num(gamma), side="right"), -1)
        NG = len(ge) + 1
        gm, gf, gx = np.full((NG, nx, 3), NAN), np.full((NG, nx, 3), NAN), np.full((NG, 3), NAN)
        gc, gn, gmed = np.zeros(NG, np.int64), np.zeros(NG, np.int64), np.full(NG, NAN)
        g32 = gamma.astype(np.float32).astype(np.float64)
        for g in range(NG):
            mem = np.flatnonzero(prof.astype(bool) & (gb == g))
            gc[g] = len(mem)
            gn[g] = int((~np.isfinite(bnd[mem])).sum())
            if not len(mem):
                continue
            gmed[g] = fmed(g32[mem])
            if len(mem) < min_count:
                continue
            m = len(mem)
            draws = rng.integers(0, m, n_boot * m)
            picks = [mem[draws[b * m:(b + 1) * m]] for b in range(n_boot)]
            for j in range(nx):
                gm[g, j] = (fmed(pm[mem, j]), *band([fmed(pm[pk, j]) for pk in picks]))
                gf[g, j] = (fmean(pf[mem, j]), *band([fmean(pf[pk, j]) for pk in picks]))
            gx[g] = (fmed(bnd32[mem]), *band([fmed(bnd32[pk]) for pk in picks]))
        out.update(halo_gamma_bin=gb.astype(np.int8), gamma_stack_count=gc, gamma_stack_no_boundary=gn,
                   gamma_stack_median=gmed, gamma_stack_mean_streams=gm, gamma_stack_multi_fraction=gf,
                   gamma_stack_boundary_x=gx)
        from scipy.stats import spearmanr
        ok = prof.astype(bool) & np.isfinite(gamma) & np.isfinite(bnd)
        out["@gamma_boundary_n"] = int(ok.sum())
        out["@gamma_boundary_spearman"] = float(spearmanr(gamma[ok], bnd[ok])[0])
        z = float(t["@redshift"])
        a3 = 0.3089 * (1 + z) ** 3
        om = a3 / (a3 + 0.6911)
        out["@omega_m_z"] = om
        gg = 0.1 * np.arange(61)
        out["more15_gamma"] = gg
        out["more15_rsp_r200m"] = 0.54 * (1 + 0.53 * om) * (1 + 1.36 * np.exp(-gg / 3.04))
        out["more15_at_median"] = 0.54 * (1 + 0.53 * om) * (1 + 1.36 * np.exp(-gmed / 3.04))
        out["more15_mean_rsp_r200m"] = 0.58 * (1 + 0.63 * om) * (1 + 1.08 * np.exp(-gg / 2.26))
    # the particles in their cells, split by FoF membership
    G = SIM.G
    n_fof = int(G["GroupLen"].astype(np.int64).sum())
    box_h = box * H * 1000.0
    f = np.fmod(SIM.particles.astype(np.float64) / box_h, 1.0)
    f[f < 0] += 1.0
    c = np.minimum(N - 1, (f * N).astype(np.int64))
    pb, pk = sb[c[:, 0], c[:, 1], c[:, 2]], cc[c[:, 0], c[:, 1], c[:, 2]]
    out_of = (np.arange(len(c)) >= n_fof).astype(np.int64)
    out["particle_bin_counts"] = np.bincount(pb * 2 + out_of, minlength=nsb * 2).reshape(nsb, 2)
    out["particle_class_counts"] = np.bincount(pk * 2 + out_of, minlength=10).reshape(5, 2)
    out["@n_fof_particles"] = n_fof
    out["@n_particles"] = len(c)
    out["@fof_mass_msun"] = (G["GroupMass"].astype(np.float64) * (1e10 / H)).sum()
    out["@single_volume_fraction"] = out["bin_cells"][0] / sb.size
    out["@single_mass_fraction"] = out["bin_mass"][0] / out["bin_mass"].sum()
    out["@single_mass_fraction_particles"] = out["particle_bin_counts"][0].sum() / len(c)
    out["@outside_fof_fraction_particles"] = 1.0 - n_fof / len(c)
    # the density from the particles in the log shells of the halos with rho_min particles whose shells fit the box
    mp = float(t["@particle_mass_msun"])                  # the size in particles by the binning mass
    rho_index = np.array([q for q in range(nh) if h["mass"][q] / mp >= rho_min and h["r200"][q] > 0
                          and lx[1] * h["r200"][q] <= 0.5 * box], np.int64)
    lg_p = particle_profiles(h, rho_index, box, xl_edges, nl, satellites)
    for k, q in enumerate(rho_index):
        sp["sp_rho_part_x"][q], sp["sp_rho_part_slope"][q] = steepest_of(lg_p[k], lnx, dlnx, window, order, sp_min)
    out.update(sp, rho_index=rho_index, log_rho_part=lg_p)
    # the stacks of the log-spaced profiles: the mass rows, then the Gamma rows
    rows = [(mb == r) | (r == nmb) for r in range(nmb + 1)]
    if gamma is not None:
        rows += [gb == g for g in range(len(gamma_edges) + 1)]
    kinds = []
    for name, P, idx in (("streams", lg_s, log_index), ("rho_grid", lg_r, log_index), ("rho_part", lg_p, rho_index)):
        row_of = np.full(nh, -1, np.int64)
        row_of[idx] = np.arange(len(idx))
        kinds.append((name, P, row_of))
    for name, (prof3, slope, sp3, smin, n) in log_stacks(kinds, rows, lnx, dlnx, n_boot, seed, min_count, window, order,
                                                          sp_min, coverage).items():
        for pre, sl in (("stack_", slice(0, nmb + 1)), ("gamma_stack_", slice(nmb + 1, None))):
            if pre == "gamma_stack_" and gamma is None:
                continue
            out.update({f"{pre}log_{name}": prof3[sl], f"{pre}slope_{name}": slope[sl], f"{pre}sp_{name}": sp3[sl],
                        f"{pre}slope_min_{name}": smin[sl], f"{pre}n_{name}": n[sl]})
    return out


EXACT = {"bin_cells", "class_cells", "halo_id", "halo_n_particles", "centre_bin", "centre_class", "halo_bin_count",
         "halo_class_count", "profiled", "profile_multi_fraction", "stack_count", "stack_no_boundary",
         "particle_bin_counts", "particle_class_counts", "@n_fof_particles", "@n_particles", "halo_gamma_bin",
         "gamma_stack_count", "gamma_stack_no_boundary", "@gamma_boundary_n", "log_index", "rho_index",
         "stack_n_streams", "stack_n_rho_grid", "stack_n_rho_part", "gamma_stack_n_streams", "gamma_stack_n_rho_grid",
         "gamma_stack_n_rho_part"}
# the sphere means sum the points in another order (float32 in the table), the slopes and steepest points follow them
LOOSE = {"profile_mean_streams": 2e-7, "halo_mass_msun": 1e-12, "@fof_mass_msun": 1e-12, "log_streams": 2e-7,
         "log_rho_grid": 2e-7, "log_rho_part": 2e-7}
for _k in ("sp_streams", "sp_rho_grid", "sp_rho_part"):
    LOOSE[_k + "_x"] = LOOSE[_k + "_slope"] = 1e-5
for _pre in ("stack_", "gamma_stack_"):
    for _k in ("streams", "rho_grid", "rho_part"):
        for _what in ("log_", "slope_", "sp_", "slope_min_"):
            LOOSE[_pre + _what + _k] = 1e-5
for _k in ("boundary_x", "stack_boundary_x", "gamma_stack_boundary_x"):
    LOOSE[_k] = 1e-5


def compare(t, ref, skip=()):
    for k, v in ref.items():
        if k in skip:
            continue
        assert k in t, f"{k} not in the table"
        if k in EXACT:
            same(k, t[k], v)
        else:
            close(k, t[k], v, rel=LOOSE.get(k, 1e-12))


# ---------------------------------------------------------------------------------------------------------- checks

def t_default():
    out = TMP / "default.h5"
    lamina("-o", out)
    t = read_table(out)
    assert t["@format"] == "lamina-phase-halos-1" and t["@halos"] == "groups" and t["@mass"] == "m200c" \
        and t["@halo_source"] == "catalogue" and t["@stream_field"] == "streams" and bool(t["@caustic_classes"]), \
        (t["@halos"], t["@mass"], t["@stream_field"])
    assert names(t, "stream_bin_names") == ["1", "1-3", "3-10", "10-30", "30-100", ">=100"], names(t, "stream_bin_names")
    assert names(t, "class_names")[0] == "none" and len(t["class_names"]) == 5
    close("mass edges", t["mass_edges"], [1e12, 1e13, 1e14], rel=1e-6)
    ref = reference(t)
    compare(t, ref)
    # the fixture reaches every branch: hidden folds in bin '1-3', the tolerance, every class, halos in several bins
    assert ref["bin_cells"][1] > 0 and ref["bin_cells"][0] > 0 and (ref["class_cells"] > 0).all(), ref["bin_cells"]
    assert ((np.abs(SIM.streams - 1) > 0) & (ref["bin_cells"][0] > 0)).any()
    assert len(np.unique(ref["centre_bin"])) >= 2, np.unique(ref["centre_bin"])
    assert 0 < ref["profiled"].sum() < len(ref["profiled"]), ref["profiled"].sum()
    close("box mass", t["@box_mass_msun"], len(SIM.particles) * 1e10, rel=1e-6)
    close("outside FoF (catalogue)", t["@outside_fof_fraction"],
          1.0 - ref["@fof_mass_msun"] / float(t["@box_mass_msun"]), rel=1e-12)
    assert t["@particles"] == "every particle", t["@particles"]


def t_profiles():
    out = TMP / "profiles.h5"
    lamina("-o", out, "--profile-min-cells", "0.3", "--x-max", "8", "--x-bins", "16", "--n-boot", "60", "--seed", "4",
           "--min-count", "4")
    t = read_table(out)
    ref = reference(t, x_max=8.0, nx=16, pmc=0.3, n_boot=60, seed=4, min_count=4)
    compare(t, ref)
    p = ref["profiled"].astype(bool)
    assert p.sum() > 100, p.sum()
    bf = ref["boundary_fraction_x"][p]
    assert np.isfinite(bf).sum() > 20 and (~np.isfinite(bf)).sum() > 0, np.isfinite(bf).sum()
    assert np.isfinite(ref["stack_mean_streams"][:, :, 1]).sum() > 10
    fill = ref["stack_multi_fraction"][-1, :, 0]
    assert fill[0] > fill[-1], fill                    # multi-stream near the halos, single-stream far out
    # the steepest slopes: the boundary is the stream count's; the fixture's halos end in a sharp drop of the
    # particles' density about 2-3 R200 (most halos and the stack find it), the smooth grids rarely have one
    assert np.array_equal(np.isfinite(ref["boundary_x"]), np.isfinite(ref["sp_streams_x"]))
    assert np.isfinite(ref["sp_streams_x"][p]).sum() >= 1
    sp = ref["sp_rho_part_x"][ref["rho_index"]]
    assert len(sp) >= 10 and np.isfinite(sp).sum() >= 0.5 * len(sp), sp
    st = ref["stack_sp_rho_part"][-1]
    assert 1.5 < st[0] < 4 and st[1] <= st[0] <= st[2] and ref["stack_slope_min_rho_part"][-1] < -3, \
        (st, ref["stack_slope_min_rho_part"])
    # the Diemer & Kravtsov fits of the stacks (the fixture's Gaussian halos pin them) and of known profiles
    assert t["@dk14"] == "fixed"
    assert sum(dk14_table_checks(t, "stack_", k, False) for k in ("rho_part", "rho_grid")) >= 4
    dk14_recovery()
    # the finder on a profile whose steepest point is known (a truncated isothermal core on a shallow outer term):
    # the 15-bin filter smooths the dip (Diemer & Kravtsov's choice of window), 2-3% at the default binning
    lnx = np.log(0.1) + (np.arange(60) + 0.5) * np.log(60.0) / 60
    rho = lambda x: x ** -2.0 * (1.0 + (x / 2.0) ** 4) ** -2.0 + 0.05 * x ** -1.5
    fine = np.linspace(np.log(0.5), np.log(6.0), 200001)
    sl = np.gradient(np.log(rho(np.exp(fine))), fine)
    x_true, s_true = np.exp(fine[np.argmin(sl)]), sl.min()
    x_est, s_est = steepest_of(rho(np.exp(lnx)), lnx, np.log(60.0) / 60)
    assert abs(x_est / x_true - 1) < 0.03 and abs(s_est / s_true - 1) < 0.03, (x_est, x_true, s_est, s_true)
    # two dips (a slowly accreting stack: the halo steepens about 0.65 R200m, more than at its splashback 1.5): from
    # 0.8 the outer one, from 0.5 the deeper inner one
    s2 = -2.5 - 0.6 * np.exp(-((lnx - np.log(0.65)) / 0.15) ** 2) - 0.4 * np.exp(-((lnx - np.log(1.5)) / 0.15) ** 2)
    assert abs(steepest(lnx, s2, 0.8)[0] / 1.5 - 1) < 0.03 and abs(steepest(lnx, s2, 0.5)[0] / 0.65 - 1) < 0.03, \
        (steepest(lnx, s2, 0.8), steepest(lnx, s2, 0.5))


# Diemer 2020's R_sp / R200m fit (Colossus 1.4, halo/splashback.py: modelDiemerRspMsp, mdp['diemer20']['RspR200m'])
D20 = dict(mean=dict(a0=0.659745, b0=0.556171, b_om=0.114053, b_nu=0.069775, c0=-0.850819, c_om=18.446356,
                     c_nu=-0.333245, c_om2=-10.059591, c_nu2=0.047432),
           perc=dict(a0=0.307107, b0=0.250844, b_om=0.152731, b_nu=0.195627, c0=-1.221448, c_om=17.537448, c_nu=0.0,
                     c_om2=-10.315817, c_nu2=-0.018938, a0_p=0.642779, b0_p=0.507395, b_om_p=0.0, b_om_p2=0.0,
                     b_nu_p=-0.212788, c_om_p=0.002358, c_om_p2=9.711469, c_om2_p=-0.000550, c_om2_p2=10.762591,
                     c_nu_p=-0.473487, c_nu2_p=0.094019))


def diemer20(gamma, nu, om, definition="p75"):
    if definition == "mean":
        q, p = dict(D20["mean"], a0_p=0, b0_p=0, b_om_p=0, b_om_p2=0, b_nu_p=0, c_om_p=0, c_om_p2=0, c_om2_p=0,
                    c_om2_p2=0, c_nu_p=0, c_nu2_p=0), -1.0
    else:
        q, p = D20["perc"], float(definition[1:]) / 100.0
    A = q["a0"] + p * q["a0_p"]
    B = (q["b0"] + p * q["b0_p"] + (q["b_om"] + q["b_om_p"] * np.exp(p * q["b_om_p2"])) * om) \
        * (1.0 + (q["b_nu"] + p * q["b_nu_p"]) * nu)
    C = (q["c0"] + (q["c_om"] + q["c_om_p"] * np.exp(p * q["c_om_p2"])) * om
         + (q["c_om2"] + q["c_om2_p"] * np.exp(p * q["c_om2_p2"])) * om * om) \
        * (1.0 + (q["c_nu"] + p * q["c_nu_p"]) * nu + (q["c_nu2"] + p * q["c_nu2_p"]) * nu * nu)
    return A + B * np.exp(-np.asarray(gamma, float) / np.maximum(C, 1e-4))


OM, OL = 0.3089, 0.6911                                  # the fixture's header


def e_of_z(z):
    return np.sqrt(OM * (1 + z) ** 3 + (1 - OM - OL) * (1 + z) ** 2 + OL)


def cosmic_time(a):
    from scipy.integrate import quad
    return 977.792221 / (100 * H) * quad(lambda x: 1.0 / (x * e_of_z(1.0 / x - 1.0)), 0.0, a, epsabs=0, epsrel=1e-13,
                                         limit=200)[0]


def crossing(z0):
    """Diemer 2017's dynamical time 2 R200m / V200m (Gyr) at z0, and the ln a it spans back from there."""
    from scipy.optimize import brentq
    om_z = OM * (1 + z0) ** 3 / e_of_z(z0) ** 2
    tc = 2 ** 1.5 * 977.792221 / (100 * H * e_of_z(z0)) / np.sqrt(200 * om_z)
    a0 = 1 / (1 + z0)
    target = cosmic_time(a0) - tc
    a = brentq(lambda x: cosmic_time(x) - target, 1e-6, a0, xtol=1e-15, rtol=1e-15)
    return tc, np.log(a0 / a)


def m200m_branches(subfinds):
    """Per subhalo at SNAP: the snapshots, SubhaloMass and the group M200m where the node is its group's central
    (NaN where a satellite) along its main branch, from the tree files."""
    import h5py
    cols = ("SubhaloID", "SubhaloIDRaw", "FirstProgenitorID", "SnapNum", "SubhaloMass", "Group_M_Mean200",
            "FirstSubhaloInFOFGroupID")
    parts = {c: [] for c in cols}
    for f in sorted((SIM.sim / "Merger Trees").glob("tree_extended.*.hdf5")):
        with h5py.File(f, "r") as h5:
            for c in cols:
                parts[c].append(h5[c][()])
    T = {c: np.concatenate(v) for c, v in parts.items()}
    row_of = {int(i): r for r, i in enumerate(T["SubhaloID"])}
    raw_row = {}
    for r, raw in enumerate(T["SubhaloIDRaw"]):
        raw_row.setdefault(int(raw), r)
    out = []
    for sf in subfinds:
        r = raw_row.get(hsim.SNAP * 10 ** 12 + int(sf)) if sf >= 0 else None
        if r is None:
            out.append(None)
            continue
        br = [r]
        while T["FirstProgenitorID"][br[-1]] != -1:
            br.append(row_of[int(T["FirstProgenitorID"][br[-1]])])
        central = T["FirstSubhaloInFOFGroupID"][br] == T["SubhaloID"][br]
        out.append((T["SnapNum"][br].astype(np.int64), T["SubhaloMass"][br].astype(np.float64),
                    np.where(central, T["Group_M_Mean200"][br].astype(np.float64), NAN)))
    return out


def gamma_of(snaps, m, dlna):
    """(ln M0 - ln M(ln a0 - dlna)) / dlna, ln M linear in ln a between the nodes; NaN off the branch or at a
    satellite node."""
    lna = -np.log1p(np.array([hsim.ZOF[int(x)] for x in snaps]))
    L = len(m)
    if not m[0] > 0:
        return NAN
    tl = lna[0] - dlna
    j = 1
    while j < L and lna[j] > tl:
        j += 1
    if not (j < L and m[j] > 0 and m[j - 1] > 0):
        return NAN
    t = (lna[j - 1] - tl) / (lna[j - 1] - lna[j])
    return (np.log(m[0]) - (np.log(m[j - 1]) + t * (np.log(m[j]) - np.log(m[j - 1])))) / dlna


def t_accretion():
    args = ("--profile-min-cells", "0.3", "--x-max", "8", "--x-bins", "16", "--n-boot", "60", "--seed", "4",
            "--min-count", "4")
    out = TMP / "accretion.h5"
    lamina("-o", out, *args, "--accretion", "--gamma-edges", "0.3", "1")
    t = read_table(out)
    assert bool(t["@accretion"]) and "Diemer" in t["@splashback_reference"]
    assert t["@gamma_definition"] == "dyn" and t["@gamma_mass"] == "m200m", (t["@gamma_definition"], t["@gamma_mass"])
    assert sum(dk14_table_checks(t, "gamma_stack_", k, True) for k in ("rho_part", "rho_grid")) >= 3
    # the crossing time and the ln a it spans (Python's quadrature and root)
    z0 = float(t["@redshift"])
    tc, dl = crossing(z0)
    close("t_crossing_gyr", t["@t_crossing_gyr"], tc, rel=1e-12)
    close("dlna_dyn", t["@dlna_dyn"], dl, rel=1e-8)
    close("omega_m_z", t["@omega_m_z"], OM * (1 + z0) ** 3 / e_of_z(z0) ** 2, rel=1e-14)
    # Gamma_dyn and Gamma over ln 1.5 from M200m along the main branches (central nodes only), walked here
    br = m200m_branches(t["halo_subfind"])
    gd = np.array([gamma_of(b[0], b[2], float(t["@dlna_dyn"])) if b else NAN for b in br])
    gl = np.array([gamma_of(b[0], b[2], np.log(1.5)) if b else NAN for b in br])
    m200 = np.array([b[2][0] * 1e10 / H if b and b[2][0] > 0 else NAN for b in br])
    close("halo_gamma_dyn", t["halo_gamma_dyn"], gd, rel=1e-12)
    close("halo_gamma_dlna", t["halo_gamma_dlna"], gl, rel=1e-12)
    close("halo_gamma = halo_gamma_dyn", t["halo_gamma"], t["halo_gamma_dyn"], rel=0)
    close("halo_m200m_msun", t["halo_m200m_msun"], m200, rel=1e-12)
    assert np.isfinite(gd).sum() > 50 and np.isfinite(m200).all() and int(t["@no_branch"]) == 0, \
        (np.isfinite(gd).sum(), int(t["@no_branch"]))
    # nu200m: delta_c over sigma of the linear spectrum in the Lagrangian radius of M200m (the oracle's sigma_tophat)
    from dtfelib import theory
    rho_m0 = OM * 2.77536627e11 * H * H
    nu = 1.68647 / theory.sigma_tophat(np.cbrt(3 * m200 / (4 * np.pi * rho_m0)), z0)
    close("halo_nu200m", t["halo_nu200m"], nu, rel=1e-9)
    g = np.asarray(t["halo_gamma"], float)
    assert len(np.unique(t["halo_gamma_bin"][np.isfinite(g)])) == 3, np.unique(t["halo_gamma_bin"])
    ref = reference(t, x_max=8.0, nx=16, pmc=0.3, n_boot=60, seed=4, min_count=4, gamma=g, gamma_edges=(0.3, 1.0))
    compare(t, ref)
    assert (ref["gamma_stack_count"] >= 4).sum() >= 2, ref["gamma_stack_count"]
    # the peak heights per Gamma bin and over the sample; Diemer 2020 there (the replica checked against Colossus)
    for gam, nu_, om_, d, want in ((1.5, 1.0, 0.3089, "p75", 1.2051606833608688), (1.5, 1.0, 0.3089, "mean", 1.0283259332747163),
                                   (0.5, 1.0, 0.3089, "p75", 1.3793918579841589), (0.5, 1.0, 0.3089, "mean", 1.188142916918541),
                                   (3.0, 2.0, 0.3089, "p75", 0.955869677014997)):
        close(f"Diemer 2020 {d} at Gamma {gam}, nu {nu_}", diemer20(gam, nu_, om_, d), want, rel=1e-12)
    close("Diemer 2020 at z = 0.5", diemer20(1.5, 1.0, 0.60123, "p75"), 1.3405388640504428, rel=2e-5)
    nu32 = nu.astype(np.float32).astype(np.float64)
    prof = t["profiled"].astype(bool)
    nu_bins = np.array([fmed(nu32[prof & (t["halo_gamma_bin"] == k)]) for k in range(3)])
    close("gamma_stack_nu200m", t["gamma_stack_nu200m"], nu_bins, rel=1e-12)
    # the bins' median R200m / R200, from M200m and the mean matter density
    r200m = (np.cbrt(3 * m200 / (4 * np.pi * 200 * rho_m0)) / np.where(t["halo_r200_mpc"] > 0, t["halo_r200_mpc"], NAN)).astype(np.float32)
    close("gamma_stack_r200m", t["gamma_stack_r200m"], [fmed(r200m[prof & (t["halo_gamma_bin"] == k)]) for k in range(3)], rel=1e-6)
    nu_all = np.median(nu[np.isfinite(g) & np.isfinite(nu)])
    close("nu200m_median", t["@nu200m_median"], nu_all, rel=1e-12)
    om = float(t["@omega_m_z"])
    gg = 0.1 * np.arange(61)
    close("diemer20_p75_rsp_r200m", t["diemer20_p75_rsp_r200m"], diemer20(gg, nu_all, om, "p75"), rel=1e-12)
    close("diemer20_mean_rsp_r200m", t["diemer20_mean_rsp_r200m"], diemer20(gg, nu_all, om, "mean"), rel=1e-12)
    gmed = np.asarray(t["gamma_stack_median"], float)
    close("diemer20_p75_at_median", t["diemer20_p75_at_median"],
          [diemer20(a, b, om, "p75") if np.isfinite(a) and np.isfinite(b) else NAN for a, b in zip(gmed, nu_bins)],
          rel=1e-12)
    # the mass bins' numbers are those of the run without --accretion (the streams' log stacks draw first)
    plain = TMP / "profiles.h5"
    if not plain.is_file():
        lamina("-o", plain, *args)
    b = read_table(plain)
    for k in ("stack_mean_streams", "stack_multi_fraction", "stack_boundary_x", "boundary_x", "sp_rho_part_x",
              "stack_log_streams", "stack_sp_streams"):
        close(k, t[k], b[k], rel=0)
    close("stack_log_rho_grid medians", t["stack_log_rho_grid"][..., 0], b["stack_log_rho_grid"][..., 0], rel=0)
    assert "halo_gamma" not in b and "gamma_stack_log_streams" not in b and not bool(b["@accretion"])
    # Gamma over ln 1.5 from SubhaloMass: lamina halo-assembly's for the same central (that one is checked against
    # Python's walk of the trees); nu200m from the group's M200m all the same
    out = TMP / "accretion_dlna.h5"
    lamina("-o", out, *args, "--accretion", "--gamma-edges", "0.3", "1", "--gamma", "dlna", "--gamma-mass", "subhalo")
    t2 = read_table(out)
    assert t2["@gamma_definition"] == "dlna" and t2["@gamma_mass"] == "subhalo"
    ha = TMP / "assembly.h5"
    p = subprocess.run([str(LAMINA), "halo-assembly", str(SNAPDIR), "-o", str(ha), "--halos", "groups", "--web", "none",
                        "--min-particles", "1"], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-600:]
    a = read_table(ha)
    by_sub = dict(zip(a["halo_subfind"].tolist(), a["gamma"].tolist()))
    want = np.array([by_sub.get(int(s), NAN) if s >= 0 else NAN for s in t2["halo_subfind"]])
    close("gamma (subhalo mass, ln 1.5)", t2["halo_gamma"], want, rel=1e-12)
    close("gamma_dlna = gamma", t2["halo_gamma_dlna"], t2["halo_gamma"], rel=0)
    close("nu200m (subhalo Gamma)", t2["halo_nu200m"], t["halo_nu200m"], rel=0)
    sd = np.array([gamma_of(b_[0], b_[1], float(t2["@dlna_dyn"])) if b_ else NAN for b_ in br])
    close("gamma_dyn from SubhaloMass", t2["halo_gamma_dyn"], sd, rel=1e-12)


def t_options():
    out = TMP / "opts.h5"
    lamina("-o", out, "--streams", "cell_streams", "--stream-edges", "2", "5", "--halos", "centrals", "--mass", "m200m",
           "--mass-edges", "5e11", "5e12", "--min-particles", "60", "--profile-min-cells", "0.4", "--x-bins", "6",
           "--n-boot", "30", "--seed", "9", "--min-count", "3")
    t = read_table(out)
    assert t["@halos"] == "centrals" and t["@mass"] == "m200m" and t["@stream_field"] == "cell_streams"
    assert names(t, "stream_bin_names") == ["1", "1-2", "2-5", ">=5"], names(t, "stream_bin_names")
    ref = reference(t, kind="centrals", mass="m200m", field="cell_streams", edges=(2.0, 5.0), minp=60, nx=6, pmc=0.4,
                    n_boot=30, seed=9, min_count=3)
    compare(t, ref)
    out = TMP / "subhalos.h5"
    lamina("-o", out, "--halos", "subhalos", "--min-particles", "20", "--profile-min-cells", "0.3", "--dk14", "none")
    t = read_table(out)
    assert t["@dk14"] == "none" and not any("dk14_" in k for k in t), [k for k in t if "dk14_" in k][:3]
    ref = reference(t, kind="subhalos", minp=20, pmc=0.3)
    compare(t, ref)
    sat = ~np.isfinite(ref["halo_r200_mpc"])
    assert sat.sum() > 10 and not ref["profiled"][sat].any(), sat.sum()
    # the boundary from the multi-stream fraction; the log-spaced profiles and the slope's options
    out = TMP / "logopts.h5"
    lamina("-o", out, "--boundary", "fraction", "--boundary-level", "0.3", "--log-x-min", "0.2", "--log-x-max", "5",
           "--log-bins", "30", "--sg-window", "9", "--sg-order", "3", "--sp-min", "0.6", "--rho-min-particles", "300",
           "--stack-coverage", "0.5", "--rho-satellites", "remove", "--dk14", "free",
           "--profile-min-cells", "0.5", "--x-max", "8", "--n-boot", "40", "--seed", "2", "--min-count", "4")
    t = read_table(out)
    assert t["@boundary_method"] == "fraction" and int(t["@sg_window"]) == 9 and int(t["@rho_min_particles"]) == 300
    sat = satellite_particles()
    assert t["@rho_satellites"] == "remove" and int(t["@n_satellite_particles"]) == sat.sum() > 1000, \
        (t["@rho_satellites"], t["@n_satellite_particles"], sat.sum())
    ref = reference(t, x_max=8.0, pmc=0.5, n_boot=40, seed=2, min_count=4, lx=(0.2, 5.0), nl=30, sg=(9, 3), sp_min=0.6,
                    rho_min=300, method="fraction", level=0.3, coverage=0.5, satellites=False)
    compare(t, ref)
    assert t["@dk14"] == "free" and dk14_table_checks(t, "stack_", "rho_part", False, free=True) >= 2
    # without the satellites the shells hold fewer particles, never more
    box = float(t["@box_mpc"])
    xl = np.asarray(t["x_log_edges"], float)
    full = particle_profiles(halos("groups", "", 100, box), ref["rho_index"], box, xl, 30)
    lp = np.asarray(t["log_rho_part"], float)
    assert (lp <= full + 1e-6).all() and (lp < full - 1e-3).any(), "satellites not removed"
    close("boundary = fraction", t["boundary_x"], t["boundary_fraction_x"], rel=0)
    assert np.isfinite(ref["boundary_x"]).sum() > 10 and len(ref["rho_index"]) > 30, len(ref["rho_index"])


def t_sources():
    a = read_table(TMP / "default.h5") if (TMP / "default.h5").is_file() else None
    if a is None:
        lamina("-o", TMP / "default.h5")
        a = read_table(TMP / "default.h5")
    out = TMP / "trees.h5"
    lamina("-o", out, "--halo-source", "trees")
    t = read_table(out)
    assert t["@halo_source"] == "trees", t["@halo_source"]
    for k in ("halo_id", "halo_n_particles", "halo_mass_msun", "halo_r200_mpc", "centre_bin", "r200_mean_streams",
              "boundary_x", "halo_bin_count", "stack_count", "particle_bin_counts"):
        close(k, t[k], a[k], rel=1e-12) if np.asarray(t[k]).dtype.kind == "f" else same(k, t[k], a[k])


def t_missing():
    """Without the caustic grid no class arrays; without the particle chunks no particle split (auto), and
    --particles yes refuses; --particles no skips the particles."""
    out = TMP / "nopart.h5"
    lamina("-o", out, "--particles", "no")
    t = read_table(out)
    assert "particle_bin_counts" not in t and t["@particles"] == "not asked" and int(t["@n_particles"]) == -1
    assert np.isnan(float(t["@single_mass_fraction_particles"]))
    chunks = sorted(SNAPDIR.glob(f"snap_{hsim.SNAP:03d}.*.hdf5"))
    moved = [(p, p.with_name("_" + p.name)) for p in chunks + [SNAPDIR / "ps_output.causticClass"]]
    for a, b in moved:
        a.rename(b)
    try:
        out = TMP / "missing.h5"
        lamina("-o", out)
        t = read_table(out)
        assert not bool(t["@caustic_classes"]) and "class_cells" not in t and "centre_class" not in t
        assert "particle_bin_counts" not in t and t["@particles"].startswith("skipped"), t["@particles"]
        ref = reference(t)
        compare(t, ref, skip={k for k in ref if "class" in k or k.startswith("particle") or "particles" in k
                              or "rho_part" in k or k in ("@n_fof_particles", "@n_particles", "rho_index")})
        assert "log_rho_part" not in t and "stack_log_rho_part" not in t and int(t["@n_rho_profiles"]) == 0
        assert not np.isfinite(t["sp_rho_part_x"]).any()
        p = lamina("-o", TMP / "x.h5", "--particles", "yes", check_rc=False)
        assert p.returncode == 1 and "--particles yes" in p.stderr, (p.returncode, p.stderr[-300:])
    finally:
        for a, b in moved:
            b.rename(a)


def t_blocks():
    """The particles read in blocks of another size: the same table."""
    t = []
    for k, extra in enumerate((("--threads", "4"), ("--threads", "4", "--particle-block", "7001"))):
        lamina("-o", TMP / f"blocks{k}.h5", "--profile-min-cells", "0.3", "--n-boot", "20", "--min-count", "4", "--particles", "yes", *extra)
        t.append(read_table(TMP / f"blocks{k}.h5"))
    assert t[0].keys() == t[1].keys()
    for k in t[0]:
        a, b = np.asarray(t[0][k]), np.asarray(t[1][k])
        assert a.dtype == b.dtype and (a.tobytes() == b.tobytes() if a.dtype != object else (a == b).all()), k


def t_refusals():
    for args, words in ((("--streams", "x"), "--streams"), (("--particles", "maybe"), "--particles"),
                        (("--stream-edges", "0.5", "3"), "--stream-edges"), (("--stream-edges", "5", "3"), "--stream-edges"),
                        (("--x-max", "0"), "--x-max"), (("--mass-edges", "1e13", "1e12"), "--mass-edges"),
                        (("--halos", "subhalos", "--mass", "m200c"), "subhalos"),
                        (("--gamma-edges", "2", "1"), "--gamma-edges"), (("--accretion-dlna", "0"), "--accretion-dlna"),
                        (("--boundary", "edge"), "--boundary"), (("--boundary-level", "1"), "--boundary-level"),
                        (("--log-x-min", "2", "--log-x-max", "1"), "--log-x-min"), (("--log-bins", "10"), "--log-bins"),
                        (("--sg-window", "8"), "--sg-window"), (("--sg-order", "15"), "--sg-order"),
                        (("--sp-min", "0"), "--sp-min"), (("--gamma", "fast"), "--gamma"),
                        (("--gamma-mass", "fof"), "--gamma-mass"), (("--rho-min-particles", "0"), "--rho-min-particles"),
                        (("--stack-coverage", "0"), "--stack-coverage"), (("--stack-coverage", "1.5"), "--stack-coverage"),
                        (("--rho-satellites", "drop"), "--rho-satellites"), (("--dk14", "loose"), "--dk14")):
        p = lamina("-o", TMP / "x.h5", *args, check_rc=False)
        assert p.returncode != 0 and words in p.stderr, (args, p.returncode, p.stderr[-300:])
    p = subprocess.run([str(LAMINA), "phase-halos", str(SNAPDIR)], capture_output=True, text=True)
    assert p.returncode == 2 and "-o" in p.stderr


def t_published_radii():
    """The published splashback radii, in R200m, on the figure's axis in R200c: at each Gamma bin's median times the halos'
    median R200m / R200c, here halos of one NFW profile whose two radii are known; as they are on an axis in R200m, and named
    so where the table has no ratio"""
    import shutil

    import h5py
    import plot_phase_halos as P
    from scipy.optimize import brentq
    z, c = hsim.ZOF[hsim.SNAP], 5.0

    def m(x):
        return np.log(1 + x) - x / (1 + x)
    om_z = OM * (1 + z) ** 3 / e_of_z(z) ** 2
    ratio = brentq(lambda y: m(c * y) / m(c) - om_z * y ** 3, 1, 5)          # R200m / R200c
    assert 1.2 < ratio < 1.3, ratio
    sim = TMP / "nfw" / SIM.sim.name
    shutil.copytree(SIM.sim, sim)
    for f in (sim / f"groups_{hsim.SNAP:03d}").glob("*.hdf5"):
        with h5py.File(f, "r+") as h5:
            g = h5["Group"]
            msun = g["Group_M_Crit200"][()].astype(float) * 1e10 / H
            r = np.cbrt(3 * msun / (800 * np.pi * 2.77536627e11 * H ** 2 * e_of_z(z) ** 2)) * (1 + z)       # comoving Mpc
            g["Group_R_Crit200"][...] = r * H * 1000
            g["Group_M_Mean200"][...] = g["Group_M_Crit200"][()] * m(c * ratio) / m(c)
    for f in (sim / "Merger Trees").glob("*.hdf5"):
        with h5py.File(f, "r+") as h5:                                     # (1.1 M200c in the fixture)
            h5["Group_M_Mean200"][...] = h5["Group_M_Mean200"][()] / 1.1 * m(c * ratio) / m(c)
    drawn, line = {}, P.style.line

    def published(t):
        drawn.clear()
        P.style.line = lambda ax, x, y, **kw: (drawn.__setitem__(str(kw.get("label")), np.array(y)), line(ax, x, y, **kw))[1]
        try:
            assert P.plot_accretion(t, ("test", "$z=0.5$"), TMP / "published.png")
        finally:
            P.style.line = line
        return {k: v for k, v in drawn.items() if k.startswith(("More", "Diemer"))}
    args = ("--profile-min-cells", "0.3", "--n-boot", "10", "--min-count", "4", "--log-x-max", "3", "--accretion", "--gamma-edges", "0.3", "1")
    lamina("-o", TMP / "nfw.h5", *args, snapdir=sim / SNAPDIR.name)
    lamina("-o", TMP / "nfw_m200m.h5", *args, "--mass", "m200m", snapdir=sim / SNAPDIR.name)
    c200, m200 = read_table(TMP / "nfw.h5"), read_table(TMP / "nfw_m200m.h5")
    fits = {"More et al. (2015)": "more15_rsp_r200m", "Diemer (2020)": "diemer20_p75_rsp_r200m"}
    for t, want in ((c200, ratio), (m200, 1.0)):
        got = published(t)
        assert sorted(got) == sorted(fits), got.keys()
        for name, key in fits.items():
            close(f"{name} on the axis of {t['@mass']}", got[name], want * t[key], rel=1e-6)
    close("gamma_stack_r200m", c200["gamma_stack_r200m"], [ratio] * 3, rel=1e-6)
    got = published({k: v for k, v in c200.items() if k != "gamma_stack_r200m"})
    assert sorted(got) == sorted(f"{name} in $R_\\mathrm{{200m}}$" for name in fits), got.keys()
    np.testing.assert_array_equal(next(iter(got.values())), c200["more15_rsp_r200m"])
    return f"R200m / R200c {ratio:.3f}: {got.popitem()[0]}"


def t_plot():
    import plot_phase_halos as P
    for name, args in (("profiles.h5", ("--profile-min-cells", "0.3", "--x-max", "8", "--x-bins", "16", "--n-boot",
                                        "60", "--seed", "4", "--min-count", "4")), ("missing_plot.h5", None)):
        path = TMP / name
        if args is not None and not path.is_file():
            lamina("-o", path, *args)
        if args is None:
            lamina("-o", path, "--particles", "no", "--halos", "subhalos", "--min-particles", "20")
        figs = TMP / f"figs_{path.stem}"
        texts, save = {}, P.style.save_figure

        def spy(fig, to, **kw):
            texts[Path(to).stem] = [t for ax in fig.axes for t in (ax.get_ylabel(), *(x.get_text() for x in (ax.get_legend().get_texts() if ax.get_legend() else ())))]
            return save(fig, to, **kw)
        P.style.save_figure = spy
        try:
            drawn = P.draw(P.lamina.read_table(path), figs / "phase", "test")
        finally:
            P.style.save_figure = save
        # cells above 1 stream, not those with 2 or more: the labels say so
        assert not any("several streams" in x for v in texts.values() for x in v), texts
        if args is not None:
            assert "share of the shell touched by a fold" in texts["phase_profiles_multi"], texts
            assert "share of its volume touched by a fold" in texts["phase_halos_streams"], texts
        pngs = sorted(p.name for p in figs.glob("*.png"))
        assert len(drawn) >= 3 and all(any(p.startswith(f"phase_{s}") for p in pngs) for s in drawn), (pngs, drawn)
        assert P.summary(P.lamina.read_table(path))
    acc = TMP / "accretion.h5"
    if not acc.is_file():
        lamina("-o", acc, "--profile-min-cells", "0.3", "--x-max", "8", "--x-bins", "16", "--n-boot", "60", "--seed", "4",
               "--min-count", "4", "--accretion", "--gamma-edges", "0.3", "1")
    drawn = P.draw(P.lamina.read_table(acc), TMP / "figs_accretion" / "phase", "test")
    assert "accretion" in drawn and (TMP / "figs_accretion" / "phase_accretion_radius.png").is_file(), drawn


check("defaults: stream and caustic classes, halos, centres, within R200, particles split by FoF", t_default)
check("profiles in r / R200, the phase-space boundary and the stacks with bands", t_profiles)
check("--accretion: Gamma, the stacks per Gamma bin, the rank correlation, More et al.'s splashback radius", t_accretion)
check("options: cell streams, stream edges, centrals with R200m, mass edges, subhalos", t_options)
check("halos from the trees", t_sources)
check("the particles in smaller blocks: the same table", t_blocks)
check("without the caustic grid or the particles; --particles yes / no", t_missing)
check("bad arguments refused", t_refusals)
check("plot_phase_halos.py draws the table", t_plot)
check("the published splashback radii on the figure's axis (an NFW halo's R200m / R200c)", t_published_radii)
raise SystemExit(summary())
