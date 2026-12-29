#!/usr/bin/env python3
"""Tests for ./lamina tidal-torque (src/analysis/tools/tool_tidaltorque.cc) on the Zel'dovich universe of tests/_tidal_sim.py,
against Python's own numbers:
  * the halos (FoF groups through their central subhalo, or the centrals themselves) and their particle ranges;
  * per halo the final spin, the Lagrangian patch found by ParticleID in the initial conditions (raw ckpc/h, or an
    h-free combined file; IDs permuted, the file in another order), its centre, inertia tensor and spin j_IC;
  * the initial contrast from the velocities' divergence (or the particles' density), cloud in cell, numpy FFTs; its
    tidal tensor top-hat smoothed at the smoothing levels and interpolated in ln R; j_TTT; the cosines and ratios; the
    linear growth's time; the inertia axes against the tidal axes; the scan over smoothing factors;
  * the stacks per mass bin with their bootstrap bands (numpy's Generator draws) and the histograms;
  * the physics the fixture knows: in Zel'dovich motion the final spin lies along j_IC, grown as a^2 dD/dt exactly
    (linear growth reaches the final amplitude at the output's own time), and on this smooth field the tidal-torque
    expansion gives j_IC's direction closely;
  * raw chunks against a combined snapshot, the options and refusals; plot_tidal_torque.py drawing the table.
Usage:  python3 tests/py_lamina_tidal_torque_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_tidal_torque_", paths=("python", "python/plot", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")

import _tidal_sim as ts   # noqa: E402

SIM = ts.Sim(TMP / "data")
SIM_B = ts.Sim(TMP / "data_b", layout="chunks", seed=11, n=40, box=36.0)
SNAPDIR = SIM.sim / f"snapdir_{ts.SNAP:03d}"
H = ts.H


def lamina(*args, snapdir=SNAPDIR, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), "tidal-torque", str(snapdir), *map(str, args)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina tidal-torque failed ({p.returncode}): {p.stderr.strip()[-800:]}"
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
                                                     f"{int(np.isnan(b).sum())})"
    f = np.isfinite(a)
    err = np.abs(a[f] - b[f]) - atol
    bad = err > rel * np.maximum(np.abs(b[f]), 1e-300)
    assert not bad.any(), f"{name} differs at {int(bad.sum())} of {int(f.sum())} (first: {a[f][bad][0]!r} vs " \
                          f"{b[f][bad][0]!r})"


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and np.array_equal(a, b), f"{name}: {a[:8]} vs {b[:8]} (shapes {a.shape}, {b.shape})"


# ------------------------------------------------------------------------------------------------- Python's numbers

def read_particles(sim):
    """The output's particles (Mpc, raw velocities, IDs) in snapshot order, and the ICs' (Mpc wrapped as the tool
    wraps them, raw velocities, IDs) in file order, from the files as written."""
    import h5py
    sd = sim.sim / f"snapdir_{ts.SNAP:03d}"
    comb = sd / f"combined_{ts.SNAP:03d}.hdf5"
    if comb.is_file():
        with h5py.File(comb, "r") as f:
            x = f["PartType1/Coordinates"][()].astype(np.float64) * H / (H * 1000.0)
            u = f["PartType1/Velocities"][()]
            ids = f["PartType1/ParticleIDs"][()]
    else:
        xs, us, iss = [], [], []
        for k in range(2):
            with h5py.File(sd / f"snap_{ts.SNAP:03d}.{k}.hdf5", "r") as f:
                xs.append(f["PartType1/Coordinates"][()].astype(np.float64) / (H * 1000.0))
                us.append(f["PartType1/Velocities"][()])
                iss.append(f["PartType1/ParticleIDs"][()])
        x, u, ids = np.concatenate(xs), np.concatenate(us), np.concatenate(iss)
    with h5py.File(sim.ic_path, "r") as f:
        hfree = "HFreeUnits" in f["Header"].attrs
        to_mpc = (1.0 if hfree else 1.0 / H) / 1000.0
        xi = f["PartType1/Coordinates"][()].astype(np.float64) * to_mpc
        ui = f["PartType1/Velocities"][()]
        idi = f["PartType1/ParticleIDs"][()]
    box = sim.box
    xi = np.fmod(xi, box)
    xi = np.where(xi < 0, xi + box, xi)
    xi = np.where(xi >= box, 0.0, xi)
    return x, u, ids, xi, ui, idi


def moments(x, u, box, a):
    """patch_moments: the centre (wrapped), j, <dx dx> (00 01 02 11 12 22), rms and extent, unwrapped about the
    first particle."""
    x = np.asarray(x, np.float64)
    u = np.asarray(u, np.float64)
    d = x - x[0]
    d -= box * np.round(d / box)
    mean = d.mean(0)
    centre = np.mod(x[0] + mean, box)
    d = d - mean
    v = u - u.mean(0)
    j = np.cross(d, v).sum(0) * a * np.sqrt(a) / len(x)
    q = np.array([(d[:, 0] * d[:, 0]).sum(), (d[:, 0] * d[:, 1]).sum(), (d[:, 0] * d[:, 2]).sum(),
                  (d[:, 1] * d[:, 1]).sum(), (d[:, 1] * d[:, 2]).sum(), (d[:, 2] * d[:, 2]).sum()]) / len(x)
    return centre, j, q, np.sqrt((q[0] + q[3] + q[5])), np.abs(d).max()


def tophat(x):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = 3.0 * (np.sin(x) - x * np.cos(x)) / x ** 3
    return np.where(x < 1e-3, 1.0 - x * x / 10.0, w)


def initial_contrast(xi, ui, box, ng, a_ic, by_velocity):
    """The tool's initial contrast on ng^3 cells: cloud in cell (float32 sums), then -div v / (a H f) through numpy's
    double FFTs (each derivative rounded to float32), or the density's contrast."""
    cell = box / ng
    g = xi / cell - 0.5
    fl = np.floor(g)
    c0 = (fl.astype(np.int64) % ng + ng) % ng
    w = (g - fl).astype(np.float32)
    gm = np.zeros(ng ** 3, np.float32)
    gp = [np.zeros(ng ** 3, np.float32) for _ in range(3)]
    one = np.float32(1.0)
    for bx in (0, 1):
        cx = (c0[:, 0] + bx) % ng
        fx = w[:, 0] if bx else one - w[:, 0]
        for by in (0, 1):
            cy = (c0[:, 1] + by) % ng
            fy = w[:, 1] if by else one - w[:, 1]
            for bz in (0, 1):
                cz = (c0[:, 2] + bz) % ng
                wgt = (fx * fy * (w[:, 2] if bz else one - w[:, 2])).astype(np.float32)
                c = (cx * ng + cy) * ng + cz
                np.add.at(gm, c, wgt)
                if by_velocity:
                    for a in range(3):
                        np.add.at(gp[a], c, (wgt * ui[:, a]).astype(np.float32))
    if not by_velocity:
        return (gm.astype(np.float64) / (len(xi) / ng ** 3) - 1.0).astype(np.float32).reshape(ng, ng, ng), 0
    k1 = 2 * np.pi * np.fft.fftfreq(ng, cell)
    kh = 2 * np.pi * np.fft.rfftfreq(ng, cell)
    ks = (k1[:, None, None], k1[None, :, None], kh[None, None, :])
    theta = np.zeros((ng, ng, ng), np.float32)
    vf = np.float32(np.sqrt(a_ic))
    for a in range(3):
        va = np.where(gm > 0, gp[a] / np.where(gm > 0, gm, 1) * vf, 0).astype(np.float32).reshape(ng, ng, ng)
        F = np.fft.rfftn(va.astype(np.float64))
        d = np.fft.irfftn(1j * ks[a] * F, s=(ng, ng, ng), axes=(0, 1, 2)).astype(np.float32)
        theta += d
    scale = -1.0 / (a_ic * ts.hubble(a_ic) * ts.rate(a_ic))
    return (theta.astype(np.float64) * scale).astype(np.float32), int((gm <= 0).sum())


def sample_periodic(g, f):
    n = g.shape[0]
    x = np.mod(f, 1.0) * n - 0.5
    lo = np.floor(x)
    w = x - lo
    i0 = (lo.astype(np.int64) % n + n) % n
    i1 = (i0 + 1) % n
    out = 0.0
    for bx in (0, 1):
        for by in (0, 1):
            for bz in (0, 1):
                ix = i1[0] if bx else i0[0]
                iy = i1[1] if by else i0[1]
                iz = i1[2] if bz else i0[2]
                wt = (w[0] if bx else 1 - w[0]) * (w[1] if by else 1 - w[1]) * (w[2] if bz else 1 - w[2])
                out += wt * float(g[ix, iy, iz])
    return out


def tidal_at(delta, box, levels, ratio, centres, radii):
    """T (00 01 02 11 12 22) at each centre, top-hat smoothed at radius R: interpolated linearly in ln R between the
    two smoothing levels around R (each level's T rounded to float32 on the grid, sampled trilinearly)."""
    ng = delta.shape[0]
    cell = box / ng
    F = np.fft.rfftn(delta.astype(np.float64))
    k1 = 2 * np.pi * np.fft.fftfreq(ng, cell)
    kh = 2 * np.pi * np.fft.rfftfreq(ng, cell)
    K = np.meshgrid(k1, k1, kh, indexing="ij")
    k2 = K[0] ** 2 + K[1] ** 2 + K[2] ** 2
    kk = np.sqrt(k2)
    nlev = len(levels)
    x = np.log(radii / levels[0]) / np.log(ratio)
    j = np.clip(np.floor(x).astype(int), 0, nlev - 2)
    lw = np.clip(x - j, 0.0, 1.0)
    out = np.zeros((len(radii), 6))
    comp = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    need = sorted(set(j.tolist()) | set((j + 1).tolist()))
    for lv in need:
        W = tophat(kk * levels[lv])
        for ci, (a, b) in enumerate(comp):
            with np.errstate(divide="ignore", invalid="ignore"):
                fac = np.where(k2 > 0, K[a] * K[b] / k2 * W, 0.0)
            T = np.fft.irfftn(F * fac, s=(ng, ng, ng), axes=(0, 1, 2)).astype(np.float32)
            for h in range(len(radii)):
                wgt = (1 - lw[h]) if j[h] == lv else (lw[h] if j[h] + 1 == lv else 0.0)
                if wgt:
                    out[h, ci] += wgt * sample_periodic(T, centres[h] / box)
    return out


def ttt(t6, i6, k):
    T = np.array([[t6[0], t6[1], t6[2]], [t6[1], t6[3], t6[4]], [t6[2], t6[4], t6[5]]])
    I = np.array([[i6[0], i6[1], i6[2]], [i6[1], i6[3], i6[4]], [i6[2], i6[4], i6[5]]])  # noqa: E741
    M = T @ I
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
    return -k * np.einsum("abc,cb->a", eps, M)


def cosv(v, w):
    a, b = np.linalg.norm(v), np.linalg.norm(w)
    return np.clip(np.dot(v, w) / (a * b), -1, 1) if a > 0 and b > 0 else np.nan


def a_of_growth(target, a_ic, a_hi=2.0):
    from scipy.optimize import brentq
    g_ic = ts.torque_growth(a_ic)
    f = lambda a: ts.torque_growth(a) / g_ic - target   # noqa: E731
    if not np.isfinite(target) or f(a_ic) > 0 or f(a_hi) < 0:
        return np.nan
    return brentq(f, a_ic, a_hi, xtol=1e-12)


def reference(sim, t, members="groups", by_velocity=True, smooth_factor=1.0, scan=(0.5, 0.71, 1.0, 1.41, 2.0),
              grid=0, min_particles=300):
    """Python's per-halo numbers for the tool's table t (its halos, levels and grid as given there)."""
    x, u, ids, xi, ui, idi = read_particles(sim)
    box = sim.box
    a0 = 1.0
    # the halos: groups with their central, in catalogue order, at least min_particles
    sel = []
    for gi in range(len(sim.glen)):
        lo = int(sim.members[gi][0])
        n = int(sim.glen[gi]) if members == "groups" else int(sim.sublen[sim.first[gi]])
        if n >= min_particles:
            sel.append((gi, lo, n))
    same("halo_id", t["halo_id"], [s[0] for s in sel] if members == "groups" else [int(sim.first[s[0]]) for s in sel])
    same("halo_offset", t["halo_offset"], [s[1] for s in sel])
    same("halo_n_particles", t["halo_n_particles"], [s[2] for s in sel])
    pos_of = {int(i): r for r, i in enumerate(idi)}
    nh = len(sel)
    R = dict(fin_c=np.zeros((nh, 3)), j_f=np.zeros((nh, 3)), lag_c=np.zeros((nh, 3)), j_ic=np.zeros((nh, 3)),
             inertia=np.zeros((nh, 6)), r_lag=np.zeros(nh), lag_rms=np.zeros(nh), fin_rms=np.zeros(nh))
    for h, (gi, lo, n) in enumerate(sel):
        c, j, q, rms, _ = moments(x[lo:lo + n], u[lo:lo + n], box, a0)
        R["fin_c"][h], R["j_f"][h], R["fin_rms"][h] = c, j, rms
        rows = np.array([pos_of[int(i)] for i in ids[lo:lo + n]])
        xl = xi[rows].astype(np.float32).astype(np.float64)
        c, j, q, rms, _ = moments(xl, ui[rows], box, ts.A_IC)
        R["lag_c"][h], R["j_ic"][h], R["inertia"][h], R["lag_rms"][h] = c, j, q, rms
        R["r_lag"][h] = box * np.cbrt(3.0 * n / (4.0 * np.pi * len(idi)))
    ng = int(t["@grid_n"])
    if grid:
        assert ng == grid, (ng, grid)
    delta, empty = initial_contrast(xi, ui, box, ng, ts.A_IC, by_velocity)
    levels = np.asarray(t["smooth_levels_mpc"], float)
    ratio = float(t["@level_ratio"])
    factors = (smooth_factor,) + tuple(scan)
    lo_r = min(f * r for f in factors for r in R["r_lag"])
    hi_r = max(f * r for f in factors for r in R["r_lag"])
    nl = 1 + int(np.ceil(np.log(hi_r / lo_r) / np.log(1.25) - 1e-12))
    close("smooth levels", levels, lo_r * 1.25 ** np.arange(max(nl, 2)), rel=1e-12)
    R["tidal"] = [tidal_at(delta, box, levels, ratio, R["lag_c"], f * R["r_lag"]) for f in factors]
    R["empty"] = empty
    k = ts.A_IC ** 2 * ts.hubble(ts.A_IC) * ts.rate(ts.A_IC)
    R["j_ttt"] = np.array([ttt(R["tidal"][0][h], R["inertia"][h], k) for h in range(nh)])
    return R


def check_against(t, R, tol_t=2e-4):
    nh = len(t["halo_id"])
    close("final centre", t["final_pos_mpc"], R["fin_c"], rel=1e-9, atol=1e-9)
    close("final spin", t["j_final"], R["j_f"], rel=1e-7, atol=1e-9 * np.abs(R["j_f"]).max())
    close("Lagrangian centre", t["lag_pos_mpc"], R["lag_c"], rel=1e-9, atol=1e-9)
    close("initial spin", t["j_ic"], R["j_ic"], rel=1e-6, atol=1e-7 * np.abs(R["j_ic"]).max())
    close("inertia", t["inertia"], R["inertia"], rel=1e-7, atol=1e-9)
    close("Lagrangian radius", t["r_lag_mpc"], R["r_lag"], rel=1e-12)
    close("rms sizes", np.c_[t["lag_rms_mpc"], t["final_rms_mpc"]], np.c_[R["lag_rms"], R["fin_rms"]], rel=1e-7)
    scale = np.abs(R["tidal"][0]).max()
    close("tidal tensor", t["tidal"], R["tidal"][0], rel=0, atol=tol_t * scale)
    for k in range(len(R["tidal"]) - 1):
        close(f"tidal tensor at scan factor {k}", t["tidal_scan"][:, k, :], R["tidal"][k + 1], rel=0, atol=tol_t * scale)
    jt = t["j_ttt"]
    assert all(cosv(jt[h], R["j_ttt"][h]) > 1 - 1e-6 for h in range(nh)), "j_TTT's direction"
    close("|j_TTT|", np.linalg.norm(jt, axis=1), np.linalg.norm(R["j_ttt"], axis=1), rel=5e-4)
    # the comparisons from the table's own vectors
    jic, jf = t["j_ic"], t["j_final"]
    close("cos TTT-IC", t["cos_ttt_ic"], [cosv(jt[h], jic[h]) for h in range(nh)], rel=1e-12, atol=1e-14)
    close("cos TTT-final", t["cos_ttt_final"], [cosv(jt[h], jf[h]) for h in range(nh)], rel=1e-12, atol=1e-14)
    close("cos IC-final", t["cos_ic_final"], [cosv(jic[h], jf[h]) for h in range(nh)], rel=1e-12, atol=1e-14)
    close("|TTT| / |IC|", t["ratio_ttt_ic"], np.linalg.norm(jt, axis=1) / np.linalg.norm(jic, axis=1), rel=1e-12)
    close("|final| / |IC|", t["ratio_final_ic"], np.linalg.norm(jf, axis=1) / np.linalg.norm(jic, axis=1), rel=1e-12)
    a_ic = np.array([a_of_growth(r, ts.A_IC) for r in t["ratio_final_ic"]])
    close("linear growth's a (IC)", t["a_lin_ic"], a_ic, rel=2e-5)
    a_t = np.array([a_of_growth(r, ts.A_IC) for r in np.linalg.norm(jf, axis=1) / np.linalg.norm(jt, axis=1)])
    close("linear growth's a (TTT)", t["a_lin_ttt"], a_t, rel=2e-5)
    t0 = ts.age(1.0)
    close("linear growth's time (IC)", t["t_lin_ic"], [ts.age(a) / t0 if np.isfinite(a) else np.nan for a in t["a_lin_ic"]], rel=1e-9)
    # the axes: |cos| between the inertia tensor's eigenvectors (major first) and the tidal tensor's (largest first)
    for h in range(nh):
        def eig(s6):
            m = np.array([[s6[0], s6[1], s6[2]], [s6[1], s6[3], s6[4]], [s6[2], s6[4], s6[5]]])
            w, v = np.linalg.eigh(m)
            return v[:, ::-1].T
        ei, et = eig(t["inertia"][h]), eig(t["tidal"][h])
        close(f"axes of halo {h}", t["axes_cos"][h], np.abs(ei @ et.T), rel=1e-6, atol=1e-6)


def check_stacks(t):
    """The stacks from the table's own per-halo values, with numpy's bootstrap draws."""
    usable = t["halo_usable"].astype(bool)
    me = np.asarray(t["mass_edges"], float)
    m = t["halo_mass_msun"]
    mb = np.where(m >= me[0], np.searchsorted(me, m, side="right") - 1, -1)
    same("mass bins", t["halo_mass_bin"], mb)
    NM = len(me) + 1
    rng = np.random.default_rng(int(t["@seed"]))
    nb, mc = int(t["@n_boot"]), int(t["@min_count"])
    vals = [t["cos_ttt_ic"], t["ratio_ttt_ic"], t["cos_ttt_final"], t["cos_ic_final"]]

    def med(v):
        v = v[np.isfinite(v)]
        return np.median(v) if len(v) else np.nan

    def ang(c):
        c = c[np.isfinite(c)]
        return np.degrees(np.arccos(c)).mean() if len(c) else np.nan

    def stats(ix):
        return [med(vals[0][ix]), med(vals[1][ix]), med(vals[2][ix]), med(vals[3][ix]), ang(t["cos_ttt_ic"][ix]),
                ang(t["cos_ttt_final"][ix]), ang(t["cos_ic_final"][ix]), med(t["t_lin_ic"][ix]), med(t["t_lin_ttt"][ix])]

    def band(v):
        v = np.asarray(v)[np.isfinite(v)]
        return np.percentile(v, [16, 84]) if len(v) >= 2 else [np.nan, np.nan]

    ce = t["cos_edges"]
    for row in range(NM):
        mem = np.nonzero(usable & ((row == NM - 1) | (mb == row)))[0]
        assert t["count"][row] == len(mem), (row, t["count"][row], len(mem))
        if len(mem) < mc:
            assert np.isnan(t["stat"][row]).all()
            continue
        n = len(mem)
        draws = rng.integers(0, n, size=nb * n)
        full = stats(mem)
        boots = np.array([stats(mem[draws[b * n:(b + 1) * n]]) for b in range(nb)])
        for s in range(len(full)):
            close(f"stat {s} row {row}", t["stat"][row, s, 0], full[s], rel=1e-12, atol=1e-12)
            close(f"band {s} row {row}", t["stat"][row, s, 1:], band(boots[:, s]), rel=1e-12, atol=1e-12)
        ns = t["scan_cos_ttt_ic"].shape[1]
        for k in range(ns):
            for w, key in enumerate(("scan_cos_ttt_ic", "scan_cos_ttt_final", "scan_ratio_ttt_ic")):
                v = t[key][:, k]
                close(f"scan {key} {k} row {row}", t["scan_stat"][row, k, w, 0], med(v[mem]), rel=1e-12, atol=1e-12)
                bb = [med(v[mem[draws[b * n:(b + 1) * n]]]) for b in range(nb)]
                close(f"scan band {key} {k} row {row}", t["scan_stat"][row, k, w, 1:], band(bb), rel=1e-12, atol=1e-12)
        for p, key in enumerate(("cos_ttt_ic", "cos_ttt_final", "cos_ic_final")):
            v = t[key][mem]
            v = v[np.isfinite(v)]
            close(f"hist {key} row {row}", t["hist_cos"][row, p], np.histogram(v, ce)[0] / (len(v) * np.diff(ce)), rel=1e-12)
        lr = np.log10(t["ratio_ttt_ic"][mem])
        lr = lr[np.isfinite(lr)]
        re = t["log_ratio_edges"]
        close(f"hist ratio row {row}", t["hist_log_ratio"][row], np.histogram(lr, re)[0] / (len(lr) * np.diff(re)), rel=1e-12)
        close(f"axes median row {row}", t["axes_cos_median"][row], np.median(t["axes_cos"][mem], axis=0), rel=1e-12)


# ------------------------------------------------------------------------------------------------- the checks

def t_default():
    out = TMP / "default.h5"
    lamina("-o", out, "--min-particles", "100", "--min-count", "4", "--n-boot", "40")
    t = read_table(out)
    assert t["@format"] == "lamina-tidal-torque-1" and t["@halos"] == "groups" and t["@mass"] == "fof"
    assert t["@id_lookup"] == "dense" and int(t["@n_missing_particles"]) == 0 and int(t["@empty_cells"]) == 0
    assert int(t["@grid_n"]) == 48 and abs(float(t["@z_ic"]) - 127) < 1e-9
    R = reference(SIM, t, min_particles=100)
    check_against(t, R)
    check_stacks(t)
    # the physics: in Zel'dovich motion the spin grows along j_IC as a^2 dD/dt, exactly
    assert np.nanmin(t["cos_ic_final"]) > 1 - 1e-8, np.nanmin(t["cos_ic_final"])
    g = ts.torque_growth(1.0) / ts.torque_growth(ts.A_IC)
    close("final / initial amplitude = linear growth", t["ratio_final_ic"], np.full(len(t["halo_id"]), g), rel=2e-5)
    close("linear growth reaches it at the output's time", t["t_lin_ic"], np.ones(len(t["halo_id"])), rel=1e-4)
    # ... and on this smooth field the second-order expansion follows j_IC closely
    assert np.nanmedian(t["cos_ttt_ic"]) > 0.99 and np.nanmin(t["cos_ttt_ic"]) > 0.7, t["cos_ttt_ic"]
    assert 0.85 < np.nanmedian(t["ratio_ttt_ic"]) < 1.1, np.nanmedian(t["ratio_ttt_ic"])


def t_smooth_field():
    """A nearly quadratic potential over each patch (a field smooth on three times the patches' size): the expansion
    is close to exact, j_TTT along j_IC for every halo, the amplitudes equal on average."""
    sim = ts.Sim(TMP / "data_q", seed=3, r_smooth=14.0, n=40, box=60.0)
    out = TMP / "quad.h5"
    lamina("-o", out, "--min-particles", "100", "--scale-scan", "1", snapdir=sim.sim / f"snapdir_{ts.SNAP:03d}")
    t = read_table(out)
    assert np.nanmin(t["cos_ttt_ic"]) > 0.98 and np.nanmedian(t["cos_ttt_ic"]) > 0.998, t["cos_ttt_ic"]
    assert abs(np.nanmedian(t["ratio_ttt_ic"]) - 1) < 0.03, np.nanmedian(t["ratio_ttt_ic"])
    close("main = scan column at the same factor", t["tidal"], t["tidal_scan"][:, 0, :], rel=0, atol=0)


def t_layouts():
    """Raw chunks (a group split between them) and an h-free combined_ics.hdf5; the sorted ID lookup."""
    out = TMP / "chunks.h5"
    sd = SIM_B.sim / f"snapdir_{ts.SNAP:03d}"
    lamina("-o", out, "--min-particles", "120", "--min-count", "3", "--n-boot", "30", snapdir=sd)
    t = read_table(out)
    assert t["@ics"].endswith("combined_ics.hdf5"), t["@ics"]
    R = reference(SIM_B, t, min_particles=120)
    check_against(t, R)
    check_stacks(t)
    # IDs far apart: the sorted lookup, the same numbers
    sim = ts.Sim(TMP / "data_ids", seed=7, ids_offset=10 ** 12, id_stride=1000)
    out2 = TMP / "sparse_ids.h5"
    lamina("-o", out2, "--min-particles", "100", "--min-count", "4", "--n-boot", "40",
           snapdir=sim.sim / f"snapdir_{ts.SNAP:03d}")
    t2 = read_table(out2)
    assert t2["@id_lookup"] == "sorted", t2["@id_lookup"]
    if not (TMP / "default.h5").is_file():
        lamina("-o", TMP / "default.h5", "--min-particles", "100", "--min-count", "4", "--n-boot", "40")
    t1 = read_table(TMP / "default.h5")
    for k in ("j_ic", "j_final", "tidal", "j_ttt", "stat", "hist_cos"):
        close(f"{k} with other IDs", t2[k], t1[k], rel=0, atol=0)


def t_options():
    # the contrast from the density: close to the velocities' on this field
    out = TMP / "density.h5"
    lamina("-o", out, "--min-particles", "100", "--tidal-from", "density", "--grid", "32", "--min-count", "4",
           "--n-boot", "40")
    t = read_table(out)
    assert t["@tidal_from"] == "density" and int(t["@grid_n"]) == 32
    R = reference(SIM, t, by_velocity=False, grid=32, min_particles=100)
    check_against(t, R)
    t1 = read_table(TMP / "default.h5")
    c = [cosv(a, b) for a, b in zip(t["j_ttt"], t1["j_ttt"])]
    assert np.median(c) > 0.95, np.median(c)
    # centrals, other mass bins, factors
    out = TMP / "centrals.h5"
    lamina("-o", out, "--halos", "centrals", "--min-particles", "150", "--mass-edges", "1e12", "3e12",
           "--smooth-factor", "0.8", "--scale-scan", "0.6", "1.2", "--min-count", "3", "--n-boot", "25", "--seed", "4")
    t = read_table(out)
    assert t["@halos"] == "centrals" and t["@mass"] == "subhalo"
    same("mass edges", t["mass_edges"], [1e12, 3e12])
    R = reference(SIM, t, members="centrals", smooth_factor=0.8, scan=(0.6, 1.2), min_particles=150)
    check_against(t, R)
    check_stacks(t)


def t_threads():
    """The same table at one thread and at four (the odd grid too, where no mode is its own opposite but k = 0)."""
    for grid in ("0", "45"):
        t = []
        for n in ("1", "4"):
            lamina("-o", TMP / f"threads{n}.h5", "--min-particles", "100", "--min-count", "4", "--n-boot", "20", "--grid", grid,
                   "--threads", n)
            t.append(read_table(TMP / f"threads{n}.h5"))
        assert t[0].keys() == t[1].keys()
        for k in t[0]:
            a, b = np.asarray(t[0][k]), np.asarray(t[1][k])
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes() if a.dtype != object else (a == b).all(), k


def t_refusals():
    for args, words in ((("--halos", "subhalos"), "--halos"), (("--tidal-from", "x"), "--tidal-from"),
                        (("--mass", "subhalo"), "--mass subhalo"), (("--grid", "4"), "--grid"),
                        (("--smooth-factor", "0"), "--smooth-factor"), (("--scale-scan", "1", "0"), "--scale-scan"),
                        (("--mass-edges", "2e12", "1e12"), "--mass-edges"), (("--min-particles", "5"), "--min-particles")):
        p = lamina("-o", TMP / "x.h5", *args, check_rc=False)
        assert p.returncode == 2 and words in p.stderr, (args, p.returncode, p.stderr[-300:])
    p = subprocess.run([str(LAMINA), "tidal-torque", str(SNAPDIR)], capture_output=True, text=True)
    assert p.returncode == 2 and "-o" in p.stderr
    # no initial conditions; ICs of another simulation; not a snapshot folder
    p = lamina("-o", TMP / "x.h5", "--ics", TMP / "none.hdf5", check_rc=False)
    assert p.returncode == 1 and "no initial conditions" in p.stderr, p.stderr[-300:]
    other = ts.Sim(TMP / "data_other", seed=9, ids_offset=5_000_000)
    p = lamina("-o", TMP / "x.h5", "--ics", other.ic_path, "--min-particles", "100", check_rc=False)
    assert p.returncode == 1 and "not the snapshot's" in p.stderr, p.stderr[-300:]
    p = lamina("-o", TMP / "x.h5", snapdir=SIM.sim, check_rc=False)
    assert p.returncode == 1 and "snapdir_NNN" in p.stderr, p.stderr[-300:]


def t_plot():
    import plot_tidal_torque as P
    t_path = TMP / "default.h5"
    if not t_path.is_file():
        lamina("-o", t_path, "--min-particles", "100", "--min-count", "4", "--n-boot", "40")
    figs = TMP / "figs"
    drawn = P.draw(P.lamina.read_table(t_path), figs / "tidal", "test")
    pngs = sorted(p.name for p in figs.glob("*.png"))
    assert len(drawn) >= 4 and all(any(p.startswith(f"tidal_{s}") for p in pngs) for s in drawn), (pngs, drawn)
    assert "halos" in P.summary(P.lamina.read_table(t_path))


check("defaults: halos, final and initial spins, inertia, the velocities' tidal tensor at the smoothing levels, "
      "j_TTT, cosines, linear growth's time, axes, stacks with bands, histograms; Zel'dovich physics", t_default)
check("a nearly quadratic potential: the tidal-torque expansion gives j_IC", t_smooth_field)
check("raw chunks and an h-free combined_ics.hdf5; IDs far apart", t_layouts)
check("options: the density's contrast on another grid, centrals, mass bins, factors, seed", t_options)
check("the same table at 1 and 4 threads, on an even and on an odd grid", t_threads)
check("bad arguments, missing or foreign initial conditions refused", t_refusals)
check("plot_tidal_torque.py draws the table", t_plot)
raise SystemExit(summary())
