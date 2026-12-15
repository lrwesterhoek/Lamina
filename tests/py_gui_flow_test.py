#!/usr/bin/env python3
"""Explore's flow lines (python/gui/flow.py, explore_flow.py): the integrator against exact answers, path lines
against the exact trajectories of a Zel'dovich flow deposited on grids at five redshifts, the flow grids' reads
(block means, the coarse copy, the user cache), and the 'Flow lines' row in the Explore tab (offscreen)."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "gui"))
sys.path.insert(0, str(ROOT / "python"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["DTFE_GUI_NO_NOTIFY"] = "1"
TMP = Path(tempfile.mkdtemp(prefix="gui_flow_"))
os.environ["DTFE_FIGURES_ROOT"] = str(TMP / "figures")     # BEFORE runspec is imported: no test figure in the real root

import flow as F  # noqa: E402
import grids as G  # noqa: E402

F.CACHE_DIR = TMP / "flow cache"
PASS, FAIL = [], []
COSMO = {"H0": 67.74, "Om": 0.3089, "OL": 0.6911}
SIM = "ZELDOVICH-1-Dark"
SNAPS = ((25, 3.0), (33, 2.0), (50, 1.0), (67, 0.5), (99, 0.0))
N, BOX = 64, 100.0


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   [{detail}]"))


# ---------------------------------------------------------------------- the Zel'dovich fixture
def growth(a):
    """Linear growth D(a) of flat LambdaCDM, D(1) = 1, and dD/da: D ∝ H(a) ∫_0^a da' / (a' H(a'))^3."""
    a = np.atleast_1d(np.asarray(a, float))
    H = lambda x: F.hubble_rate(x, COSMO)       # noqa: E731

    def raw(x):
        t = np.linspace(1e-4, x, 4000)
        return H(x) * np.trapezoid(1.0 / (t * H(t)) ** 3, t) if hasattr(np, "trapezoid") else \
            H(x) * np.trapz(1.0 / (t * H(t)) ** 3, t)
    d1 = raw(1.0)
    D = np.array([raw(x) / d1 for x in a])
    eps = 1e-4
    dD = np.array([(raw(x + eps) - raw(x - eps)) / (2 * eps * d1) for x in a])
    return D, dD


def displacement(n=N, box=BOX, rms=2.5, seed=11):
    """psi(q) on an n^3 lattice: a Gaussian random displacement field (a red spectrum), rms 'rms' Mpc a component."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    K2[0, 0, 0] = 1.0
    phik = np.fft.fftn(rng.normal(size=(n, n, n))) / K2 ** 1.7
    phik[0, 0, 0] = 0.0
    psi = np.stack([np.real(np.fft.ifftn(-1j * Kc * phik)) for Kc in (KX, KY, KZ)], -1)
    return psi * (rms / psi.std())


def deposit(x, w, n, box):
    """CIC deposit of weights w (k,) or (k, c) at periodic positions x (k, 3) on an n^3 grid of cell centres."""
    w = w if w.ndim == 2 else w[:, None]
    out = np.zeros((n, n, n, w.shape[1]))
    u = x / (box / n) - 0.5
    i0 = np.floor(u).astype(int)
    f = u - i0
    for c in np.ndindex(2, 2, 2):
        idx = np.mod(i0 + np.array(c), n)
        wt = np.prod(np.where(np.array(c), f, 1.0 - f), axis=1)
        np.add.at(out, (idx[:, 0], idx[:, 1], idx[:, 2]), wt[:, None] * w)
    return out


def zeldovich_set(data: Path, psi, sim=SIM, snaps=SNAPS, n=N, box=BOX, prefix="ps_output"):
    """One output per snapshot: the Zel'dovich particles x = q + D(a) psi(q) deposited (CIC) as density and
    mass-weighted velocity v = a^2 H dD/da psi, the velocity stored in u-units (v / sqrt(a)) as the binaries write
    it, a combined header (box, redshift, cosmology)."""
    import h5py
    q = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * box / n
    ps = psi.reshape(-1, 3)
    for snap, z in snaps:
        a = 1.0 / (1.0 + z)
        D, dD = growth(a)
        x = np.mod(q + D[0] * ps, box)
        v = a * a * F.hubble_rate(a, COSMO) * dD[0] * ps
        m = deposit(x, np.ones(len(x)), n, box)[..., 0]
        mv = deposit(x, v, n, box)
        vel = np.where(m[..., None] > 1e-9, mv / np.maximum(m, 1e-9)[..., None], 0.0)
        d = data / sim / f"snapdir_{snap:03d}"
        d.mkdir(parents=True, exist_ok=True)
        with h5py.File(d / f"combined_{snap:03d}.hdf5", "w") as f:
            h = f.create_group("Header").attrs
            h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = box * 1000.0, float(z), 0.6774, 1
            h["Omega0"], h["OmegaLambda"] = COSMO["Om"], COSMO["OL"]
            h["NumPart_ThisFile"], h["MassTable"] = np.array([0, n ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
            h["NumPart_Total"] = np.array([0, n ** 3, 0, 0, 0, 0])
        m.astype(np.float32).tofile(str(d / f"{prefix}.a_den"))
        (vel / np.sqrt(a)).astype(np.float32).tofile(str(d / f"{prefix}.a_vel"))
        np.ones((n, n, n), np.float32).tofile(str(d / f"{prefix}.a_streams"))
    return q


# ---------------------------------------------------------------------- pure parts
def pure():
    print("pure parts")
    check("H(a): H0 today, the matter era's a^-3/2 early",
          abs(F.hubble_rate(1.0, COSMO) - 67.74) < 1e-9
          and abs(F.hubble_rate(0.01, COSMO) / (67.74 * np.sqrt(0.3089) * 0.01 ** -1.5) - 1) < 1e-3)
    check("flow_level: n up to 256, else n / f for the smallest whole f (1024 -> 256, 1000 -> 250, 768 -> 256)",
          [F.flow_level(n) for n in (64, 256, 512, 1024, 1000, 768)] == [64, 256, 256, 256, 250, 256])
    m, L = 16, 32.0
    i = (np.arange(m) + 0.5) * L / m
    X, Y, Z = np.meshgrid(i, i, i, indexing="ij")
    v = np.stack([3.0 * X + 2.0 * Y - Z, np.zeros_like(X), np.full_like(X, 7.0)], -1).astype(np.float32)
    g = F.FlowGrid(v, (0, 0, 0), (L, L, L), 1.0, periodic=False)
    pts = np.array([[5.3, 7.1, 9.9], [10.0, 20.0, 30.0], [2.2, 3.3, 4.4]])
    want = np.column_stack([3 * pts[:, 0] + 2 * pts[:, 1] - pts[:, 2], np.zeros(3), np.full(3, 7.0)])
    check("FlowGrid.sample: trilinear between the cell centres is exact on a linear field",
          np.allclose(g.sample(pts), want, atol=1e-4), f"{g.sample(pts)} vs {want}")
    gp = F.FlowGrid(np.sin(2 * np.pi * X / L)[..., None].repeat(3, -1).astype(np.float32), (0, 0, 0), (L, L, L),
                    1.0, periodic=True)
    check("FlowGrid.sample: a periodic box wraps (x and x + L give the same velocity)",
          np.allclose(gp.sample(pts), gp.sample(pts + [L, -L, 2 * L]), atol=1e-6))
    # a flow whose dx/da = v / (a^2 H) is the same constant c at every snapshot: the paths are straight, c * da long
    c = np.array([4.0, -2.0, 1.0])
    grids = []
    for z in (3.0, 1.0, 0.0):
        a = 1.0 / (1.0 + z)
        vv = np.broadcast_to(c * a * a * F.hubble_rate(a, COSMO), (m, m, m, 3)).astype(np.float32)
        grids.append(F.FlowGrid(np.ascontiguousarray(vv), (0, 0, 0), (L, L, L), a, periodic=True))
    fl = F.Flow(grids, COSMO)
    seeds = np.array([[1.0, 2.0, 3.0], [30.0, 31.0, 0.5]])
    p = F.path_lines(fl, seeds, 1.0, 0.25)
    check("path_lines back from a = 1 to 0.25 in a flow of constant dx/da: earliest first, ending at the seeds, "
          "displaced by c * 0.75 (exact)",
          p.shape[0] == 2 and p.shape[2] == 3 and np.allclose(p[:, -1], seeds)
          and np.allclose(p[:, -1] - p[:, 0], 0.75 * c, rtol=1e-6), f"{p[:, -1] - p[:, 0]}")
    pf = F.path_lines(fl, seeds, 0.25, 1.0)
    check("... and forward from 0.25 to 1: starting at the seeds, the same displacement",
          np.allclose(pf[:, 0], seeds) and np.allclose(pf[:, -1] - pf[:, 0], 0.75 * c, rtol=1e-6))
    st = F.streak_lines(fl, seeds, 0.25, 1.0, releases=5)
    ages = 1.0 - np.linspace(0.25, 1.0, 5)[::-1]           # newest first: released at 1.0, 0.8125, ..., 0.25
    check("streak_lines: newest first (at the seed), each released particle carried c * (a_late - its release)",
          st.shape == (2, 5, 3) and np.allclose(st[:, 0], seeds)
          and np.allclose(st - seeds[:, None, :], ages[None, :, None] * c[None, None, :], atol=1e-9))
    # a steady pattern (dx/da the same field at every snapshot): streaklines, path lines and streamlines coincide
    rot = np.stack([-(Y - L / 2), X - L / 2, np.zeros_like(X)], -1) * 0.2
    steady = []
    for z in (2.0, 0.0):
        a = 1.0 / (1.0 + z)
        steady.append(F.FlowGrid((rot * a * a * F.hubble_rate(a, COSMO)).astype(np.float32), (0, 0, 0), (L, L, L),
                                 a, periodic=False))
    fs = F.Flow(steady, COSMO)
    seed = np.array([[L / 2 + 6.0, L / 2, 16.0]])
    streak = F.streak_lines(fs, seed, 1.0 / 3.0, 1.0, releases=30)[0]
    path = F.path_lines(fs, seed, 1.0 / 3.0, 1.0)[0]
    r_streak = np.hypot(streak[:, 0] - L / 2, streak[:, 1] - L / 2)
    check("a steady rotation: the streakline lies on the path line's circle (radius 6 Mpc, both)",
          np.allclose(r_streak, 6.0, atol=0.05) and np.allclose(np.hypot(path[:, 0] - L / 2, path[:, 1] - L / 2), 6.0,
                                                                  atol=0.05), f"{r_streak.min()} {r_streak.max()}")
    # a non-periodic box: matter carried out of it stops at the last place inside
    out = [F.FlowGrid(np.broadcast_to(np.array([50.0, 0, 0]) * (1.0 / (1 + z)) ** 2 * F.hubble_rate(1.0 / (1 + z), COSMO),
                                      (m, m, m, 3)).astype(np.float32).copy(), (0, 0, 0), (L, L, L), 1.0 / (1 + z),
                      periodic=False) for z in (1.0, 0.0)]
    po = F.path_lines(F.Flow(out, COSMO), np.array([[20.0, 5.0, 5.0]]), 0.5, 1.0)
    check("a non-periodic box: a path that would leave it stops inside", po[0, -1, 0] <= L and po[0, -1, 0] > 30.0,
          f"{po[0, -1]}")
    # the canvas's pieces
    lines = [np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0], [10.0, 12.0]]), np.array([[1.0, 1.0], [2.0, 1.0]])]
    b = F.bands(lines, "path", (0.0, 0.0), (10.0, 20.0), n=3)
    segs = sum(len(s) for _a, s in b)
    check("bands: every segment once, opacity rising along a path line, the image's y from its top",
          segs == 4 and [round(a, 3) for a, _s in b] == sorted(round(a, 3) for a, _s in b)
          and np.allclose(b[0][1][0], [[0.0, 1.0], [0.5, 0.75]]), f"{b}")
    hf = F.head_fractions([(10.0, 10.0, 1.0, 1.0, 5.0)], (0.0, 0.0), (10.0, 20.0))
    check("head_fractions: tip, direction (y flipped), length in image widths",
          np.allclose(hf[0], (1.0, 0.5, 0.1, -0.05, 0.5)), f"{hf}")


def zeldovich():
    print("path lines against exact Zel'dovich trajectories")
    data = TMP / "zel"
    psi = displacement()
    q = zeldovich_set(data, psi)
    outs = [o for _t, o in G.find_outputs(data)]
    o = next(b for b in outs if b.snap == 99)
    chain = F.series(o, outs)
    check("series: the five snapshots, earliest first, the output shown at its own redshift",
          [b.redshift for b in chain] == [3.0, 2.0, 1.0, 0.5, 0.0] and chain[-1] is o,
          f"{[b.redshift for b in chain]}")
    grids = [F.flow_grid(b) for b in chain]
    check("flow grids in peculiar km/s: the stored u-units times sqrt(a) (the velocity_factor)",
          all(abs(g.a - 1.0 / (1.0 + b.redshift)) < 1e-12 for g, b in zip(grids, chain)) and grids[-1].vmax > 0)
    fl = F.Flow(grids, F.cosmology(o))
    check("cosmology from the snapshot header", F.cosmology(o) == {"H0": 67.74, "Om": COSMO["Om"], "OL": COSMO["OL"]},
          f"{F.cosmology(o)}")
    # single-stream particles (no shell crossing by z = 0): their Eulerian mean velocity is their own
    n = N
    k = np.fft.fftfreq(n) * n * 2 * np.pi / BOX
    KK = np.meshgrid(k, k, k, indexing="ij")
    jac = np.empty((n, n, n, 3, 3))
    for i in range(3):
        for j in range(3):
            jac[..., i, j] = np.real(np.fft.ifftn(1j * KK[j] * np.fft.fftn(psi[..., i])))
    lam = np.linalg.eigvalsh(0.5 * (jac + np.swapaxes(jac, -1, -2))).reshape(-1, 3)
    calm = np.flatnonzero(lam.min(axis=1) > -0.5)           # far from shell crossing (1 + D lambda > 0.5)
    pick = np.random.default_rng(0).choice(calm, 300, replace=False)
    D0, _ = growth(0.25)
    ps = psi.reshape(-1, 3)[pick]
    x_now = np.mod(q[pick] + ps, BOX)
    x_then = q[pick] + D0[0] * ps
    back = F.path_lines(fl, x_now, 1.0, 0.25)
    err_b = np.linalg.norm((back[:, 0] - x_then + BOX / 2) % BOX - BOX / 2, axis=1)
    move = np.linalg.norm((1.0 - D0[0]) * ps, axis=1)
    fwd = F.path_lines(fl, np.mod(x_then, BOX), 0.25, 1.0)
    err_f = np.linalg.norm((fwd[:, -1] - x_now + BOX / 2) % BOX - BOX / 2, axis=1)
    rel_b, rel_f = np.median(err_b) / np.median(move), np.median(err_f) / np.median(move)
    print(f"      median move {np.median(move):.2f} Mpc; median error back {np.median(err_b):.3f} Mpc "
          f"({100 * rel_b:.1f}%), forward {np.median(err_f):.3f} Mpc ({100 * rel_f:.1f}%); grid cell {BOX / N:.2f} Mpc")
    check("path lines through five CIC velocity grids follow the exact trajectories x = q + D(a) psi (z 3 -> 0, both "
          "ways): median error under 10% of the move and under half a cell",
          rel_b < 0.10 and rel_f < 0.10 and np.median(err_b) < 0.5 * BOX / N and np.median(err_f) < 0.5 * BOX / N,
          f"{rel_b:.3f} {rel_f:.3f}")
    # without the snapshots in between (z = 3 and z = 0 only) the time interpolation is coarser, still close
    fl2 = F.Flow([grids[0], grids[-1]], F.cosmology(o))
    back2 = F.path_lines(fl2, x_now, 1.0, 0.25)
    err2 = np.median(np.linalg.norm((back2[:, 0] - x_then + BOX / 2) % BOX - BOX / 2, axis=1))
    check("... and through the two end snapshots alone: under 15% (the snapshots in between help)",
          err2 / np.median(move) < 0.15 and err2 >= np.median(err_b) * 0.9, f"{err2 / np.median(move):.3f}")
    # the request as Explore makes it
    res = F.compute({"mode": "path", "output": o, "other": chain[0], "chain": chain, "axis": 0, "rest": [1, 2],
                     "position": 50.0, "window": ((0.0, 0.0), (BOX, BOX)), "count": 10, "progress": {}})
    check("compute('path'): count^2 lines in the plane's axes, a head at each later end, the moves said",
          len(res["lines"]) == 100 and res["lines"][0].shape[1] == 2 and len(res["heads"]) == 100
          and res["snapshots"] == 5 and res["moved"] > 0 and res["out_of_plane"] > 0
          and np.allclose([h[:2] for h in res["heads"]], [ln[-1] for ln in res["lines"]]))
    res = F.compute({"mode": "streak", "output": o, "other": chain[0], "chain": chain, "axis": 2, "rest": [0, 1],
                     "position": 30.0, "window": ((20.0, 20.0), (60.0, 60.0)), "count": 10, "progress": {}})
    check("compute('streak'): (count / 2)^2 seeds over the window, each line starting at its dot",
          len(res["lines"]) == 25 and np.allclose([ln[0] for ln in res["lines"]], res["dots"])
          and np.all((res["dots"] > 20.0) & (res["dots"] < 60.0)))
    res = F.compute({"mode": "stream", "output": o, "axis": 2, "rest": [0, 1], "position": 30.0,
                     "window": ((0.0, 0.0), (BOX, BOX)), "count": 24, "progress": {}})
    check("compute('stream'): streamlines over the window", len(res["lines"]) > 20 and res["snapshots"] == 1)
    prog = {"cancel": True}
    try:
        F.path_lines(fl, x_now, 1.0, 0.25, progress=prog)
        stopped = False
    except G.LoadCancelled:
        stopped = True
    check("a request no longer wanted stops ('cancel')", stopped)
    return data


# ---------------------------------------------------------------------- all three kinds against the exact flow
def lagrangian(psi, jac):
    """The exact Zel'dovich map's inverse: q with x = q + D psi(q) (periodic, Newton from q = x - D psi(x)), psi and
    its Jacobian between the lattice points by periodic cubic splines; also the smallest eigenvalue of grad psi at q
    (1 + D lambda_min > 0 is a single stream there)."""
    from scipy.ndimage import map_coordinates, spline_filter
    h = BOX / N
    cp = [spline_filter(psi[..., c], order=3, mode="grid-wrap") for c in range(3)]
    cj = [[spline_filter(jac[..., i, j], order=3, mode="grid-wrap") for j in range(3)] for i in range(3)]

    def at(coef, q):
        u = (np.mod(q, BOX) / h - 0.5).T
        return map_coordinates(coef, u, order=3, mode="grid-wrap", prefilter=False)

    def psi_at(q):
        return np.stack([at(c, q) for c in cp], -1)

    def jac_at(q):
        return np.stack([np.stack([at(cj[i][j], q) for j in range(3)], -1) for i in range(3)], -2)

    def solve(x, D):
        q = x - D * psi_at(x)
        for _ in range(40):
            r = q + D * psi_at(q) - x
            q = q - np.linalg.solve(np.eye(3) + D * jac_at(q), r[..., None])[..., 0]
        ok = np.linalg.norm(q + D * psi_at(q) - x, axis=1) < 1e-6
        lam = np.linalg.eigvalsh(0.5 * (jac_at(q) + np.swapaxes(jac_at(q), -1, -2)))[:, 0]
        return q, ok, lam
    return solve, psi_at


def wrap(d):
    return (d + BOX / 2) % BOX - BOX / 2


def angle(u, v):
    """The angle (degrees) between 2D directions u and v (k, 2)."""
    c = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-30)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def modes(data: Path):
    """compute() as Explore asks it, for each kind, against the exact Zel'dovich flow on the same slice: path lines
    (both ways), streaklines point by point, streamlines' directions; each where the matter is a single stream."""
    print("streamlines, path lines and streaklines on a slice against the exact Zel'dovich flow")
    psi = displacement()
    k = np.fft.fftfreq(N) * N * 2 * np.pi / BOX
    KK = np.meshgrid(k, k, k, indexing="ij")
    jac = np.empty((N, N, N, 3, 3))
    for i in range(3):
        for j in range(3):
            jac[..., i, j] = np.real(np.fft.ifftn(1j * KK[j] * np.fft.fftn(psi[..., i])))
    solve, psi_at = lagrangian(psi, jac)
    outs = [o for _t, o in G.find_outputs(data)]
    o = next(b for b in outs if b.snap == 99)
    early = next(b for b in outs if b.snap == 25)
    chain = F.series(o, outs)
    axis, rest, pos = 2, [0, 1], 37.0
    win = ((0.0, 0.0), (BOX, BOX))
    rms = psi.std()
    D3 = growth(0.25)[0][0]

    def lift(p2):
        return F._lift(np.asarray(p2), 3, axis, rest, pos)

    def req(mode, shown, other, count):
        return {"mode": mode, "output": shown, "other": other, "chain": chain, "axis": axis, "rest": rest,
                "position": pos, "window": win, "count": count, "progress": {}}

    # path lines back from z = 0 to z = 3: each ends at its seed, starts where its matter was at z = 3
    res = F.compute(req("path", o, early, 20))
    seeds = np.array([ln[-1] for ln in res["lines"]])
    q, ok, lam = solve(lift(seeds), 1.0)
    calm = ok & (1.0 + lam > 0.5)
    exact = (q + D3 * psi_at(q))[:, rest]
    start = np.array([ln[0] for ln in res["lines"]])
    move = np.linalg.norm(wrap(exact - seeds), axis=1)
    err = np.linalg.norm(wrap(start - exact), axis=1)
    rel = np.median(err[calm]) / np.median(move[calm])
    heads = np.array([h[2:4] for h in res["heads"]])
    ang = angle(heads, psi_at(q)[:, rest])
    fast = calm & (np.linalg.norm(psi_at(q)[:, rest], axis=1) > 0.3 * rms)
    print(f"      path lines back ({calm.sum()} of {len(calm)} single-stream): median move {np.median(move[calm]):.2f} "
          f"Mpc, start error {np.median(err[calm]):.3f} Mpc ({100 * rel:.1f}%); heads vs the exact velocity "
          f"{np.median(ang[fast]):.1f} deg median, {np.percentile(ang[fast], 90):.1f} deg p90")
    check("path lines on the slice, back from z = 0 to z = 3: each ends at its seed and starts where its matter "
          "was (median error under 10% of the move); the heads point along the exact velocity (median under 10 deg)",
          calm.sum() > 200 and rel < 0.10 and np.median(ang[fast]) < 10.0
          and np.allclose(seeds, F.seed_points(*win, 20)), f"{rel:.3f} {np.median(ang[fast]):.1f}")
    # forward, shown at z = 3 to z = 0: each starts at its seed, ends where its matter goes
    res = F.compute(req("path", early, o, 20))
    seeds = np.array([ln[0] for ln in res["lines"]])
    q, ok, lam = solve(lift(seeds), D3)
    calm = ok & (1.0 + lam > 0.5)
    exact = (q + psi_at(q))[:, rest]
    end = np.array([ln[-1] for ln in res["lines"]])
    move = np.linalg.norm(wrap(exact - seeds), axis=1)
    relf = np.median(np.linalg.norm(wrap(end - exact), axis=1)[calm]) / np.median(move[calm])
    print(f"      path lines forward: end error {100 * relf:.1f}% of the move")
    check("... and forward, shown at z = 3 to z = 0: each starts at its seed, ends where its matter goes (under 10%)",
          calm.sum() > 200 and relf < 0.10 and np.allclose(seeds, F.seed_points(*win, 20)), f"{relf:.3f}")
    # streaklines from z = 3 to z = 0: the matter that passed each seed, where it is at z = 0
    res = F.compute(req("streak", o, early, 30))
    dots = res["dots"]
    rel_a = np.linspace(0.25, 1.0, F.RELEASES)[::-1]                 # newest first, as streak_lines gives them
    exact = np.empty((len(dots), len(rel_a), 2))
    calm = np.ones(len(dots), bool)
    for r, a in enumerate(rel_a):
        q, ok, lam = solve(lift(dots), growth(a)[0][0])
        calm &= ok & (1.0 + lam > 0.5)                              # a single stream until z = 0
        exact[:, r] = (q + psi_at(q))[:, rest]
    got = np.array(res["lines"])
    length = np.linalg.norm(wrap(exact[:, -1] - dots), axis=1)
    err = np.linalg.norm(wrap(got - exact), axis=2)                   # (seed, release)
    rels = np.median(err[calm].max(axis=1)) / np.median(length[calm])
    print(f"      streaklines ({calm.sum()} of {len(calm)} single-stream all along): median length "
          f"{np.median(length[calm]):.2f} Mpc, largest error along each {np.median(err[calm].max(axis=1)):.3f} Mpc "
          f"median ({100 * rels:.1f}%)")
    check("streaklines from z = 3 to z = 0: every released particle where the exact flow puts it at z = 0 (each "
          "line's largest error, median under 10% of its length), each line starting at its dot",
          calm.sum() > 60 and rels < 0.10 and np.allclose(got[:, 0], dots), f"{rels:.3f}")
    # streamlines at z = 0: along the exact in-plane velocity of the slice
    res = F.compute(req("stream", o, None, 24))
    segs = np.concatenate([np.stack([ln[:-1], ln[1:]], 1) for ln in res["lines"]])
    mid, dirs = segs.mean(axis=1), segs[:, 1] - segs[:, 0]
    q, ok, lam = solve(lift(mid), 1.0)
    vel = psi_at(q)[:, rest]
    own = F.flow_grid(o).sample(lift(mid))[:, rest]
    use = ok & (1.0 + lam > 0.5) & (np.linalg.norm(vel, axis=1) > 0.3 * rms)
    ang, ang_own, grid_off = angle(dirs, vel), angle(dirs, own), np.mean(angle(own, vel)[use] > 90)
    print(f"      streamlines: {len(res['lines'])} lines; along the grid's own velocity {np.median(ang_own):.1f} deg "
          f"median, {100 * np.mean(ang_own > 90):.1f}% against it; along the exact velocity ({use.sum()} single-stream "
          f"segments) {np.median(ang[use]):.1f} deg median, {100 * np.mean(ang[use] > 90):.1f}% against it, where the "
          f"CIC grid itself is against it {100 * grid_off:.1f}%")
    check("streamlines at z = 0: along the in-plane velocity they are drawn from, never against it (median under 5 "
          "deg); along the exact velocity (median under 10 deg), against it only where the grid is",
          use.sum() > 200 and np.median(ang_own) < 5.0 and not np.any(ang_own > 90) and np.median(ang[use]) < 10.0
          and np.mean(ang[use] > 90) <= grid_off + 0.01, f"{np.median(ang_own):.1f} {np.median(ang[use]):.1f}")
    hd = np.array([h[2:4] for h in res["heads"]])
    hq, hok, hlam = solve(lift([h[:2] for h in res["heads"]]), 1.0)
    hv = psi_at(hq)[:, rest]
    huse = hok & (1.0 + hlam > 0.5) & (np.linalg.norm(hv, axis=1) > 0.3 * rms)
    hang = angle(hd, hv)
    # the heads follow the grid they are drawn from; against the exact velocity only where that grid is (matplotlib
    # before 3.10 integrates in longer steps, so its lines reach more of the cells where the CIC grid is off)
    hown = F.flow_grid(o).sample(lift(np.array([h[:2] for h in res["heads"]])))[:, rest]
    hang_own, hgrid_off = angle(hd, hown), np.mean(angle(hown, hv)[huse] > 90)
    print(f"      streamline arrowheads: {len(hd)} for {len(res['lines'])} lines, none without a direction: "
          f"{int(np.sum(np.hypot(hd[:, 0], hd[:, 1]) > 0))}; along the grid's own velocity {np.median(hang_own):.1f} "
          f"deg median; vs the exact velocity {np.median(hang[huse]):.1f} deg median, {int(np.sum(hang[huse] > 90))} "
          f"of {int(huse.sum())} against it, where the grid itself is against it {100 * hgrid_off:.1f}%")
    check("streamlines: an arrowhead on every line, each with a direction (none dropped from the map), along the "
          "flow", len(hd) == len(res["lines"]) and np.all(np.hypot(hd[:, 0], hd[:, 1]) > 0)
          and len(F.head_fractions(res["heads"], *win)) == len(res["lines"]) and np.median(hang_own) < 5.0
          and np.median(hang[huse]) < 10.0 and np.mean(hang[huse] > 90) <= hgrid_off + 0.02,
          f"{len(hd)} {len(res['lines'])} {np.median(hang_own):.1f} {np.median(hang[huse]):.1f} "
          f"{np.mean(hang[huse] > 90):.3f} {hgrid_off:.3f}")


def reads(data: Path):
    print("flow grids: block means, the coarse copy, the user cache")
    outs = [o for _t, o in G.find_outputs(data)]
    o = next(b for b in outs if b.snap == 50)
    raw = np.fromfile(o.files["velocity"].path, np.float32).reshape(N, N, N, 3)
    want = raw.reshape(32, 2, 32, 2, 32, 2, 3).mean(axis=(1, 3, 5)) * np.sqrt(0.5)
    old = (F.FLOW_N, F.CACHE_MIN_BYTES, F.SLAB_BYTES)
    F.FLOW_N, F.CACHE_MIN_BYTES, F.SLAB_BYTES = 32, 0, 1 << 20       # 2^3 blocks, kept on disk, several slabs
    try:
        F.drop_flow_grids()
        g = F.flow_grid(o)
        check("a grid above FLOW_N: its 2^3 block means, read in slabs, in km/s", g.m == 32
              and np.allclose(g.v, want, rtol=1e-5, atol=1e-3) and "64³ grid" in g.source, g.source)
        cached = list(Path(F.CACHE_DIR).glob("*.npy"))
        check("... kept in the user cache", len(cached) == 1 and cached[0].name.startswith("ps_output.a_vel.32."),
              f"{cached}")
        F.drop_flow_grids()
        np.save(cached[0], np.full((32, 32, 32, 3), 9.0, np.float32))       # the cache answers the next time
        check("... and read from it the next time", np.allclose(F.flow_grid(o).v, 9.0 * np.sqrt(0.5)))
        cached[0].unlink()
        # a coarse copy of the velocity ('lamina coarse' at level 32) is read as it is: each block's momentum over
        # its mass (the copy's rule beside a density grid)
        r = subprocess.run([str(ROOT / "lamina"), "coarse", str(o.root), "--levels", "32"], capture_output=True,
                           text=True)
        F.COARSE_LEVELS = (32,)
        F.drop_flow_grids()
        g = F.flow_grid(o)
        rho = np.clip(np.fromfile(o.files["density"].path, np.float32).astype(np.float64), 0, None)
        rho = rho.reshape(32, 2, 32, 2, 32, 2, 1)
        mom = (rho * raw.reshape(32, 2, 32, 2, 32, 2, 3)).sum(axis=(1, 3, 5))
        want_mass = mom / rho.sum(axis=(1, 3, 5)) * np.sqrt(0.5)
        check("an output with a coarse copy of its velocity: the copy (mass-weighted), no pass over the grid, "
              "nothing cached",
              r.returncode == 0 and g.source.startswith("its coarse32 copy") and np.allclose(g.v, want_mass,
                                                                                         rtol=1e-4, atol=1e-3)
              and not list(Path(F.CACHE_DIR).glob("*.npy")), f"{r.stderr[-300:]} {g.source}")
    finally:
        F.FLOW_N, F.CACHE_MIN_BYTES, F.SLAB_BYTES = old
        import dtfelib.io as IO
        F.COARSE_LEVELS = IO.COARSE_LEVELS
        F.drop_flow_grids()
    # series: another prefix at one redshift is used only where the output's own prefix has none
    d = next(b for b in outs if b.snap == 33).dir
    for sfx in ("a_den", "a_vel", "a_streams"):
        shutil.copy(d / f"ps_output.{sfx}", d / f"other.{sfx}")
    shutil.copy(d / "ps_output.a_vel", d / "solo.a_vel")
    shutil.copy(d / "ps_output.a_den", d / "solo.a_den")
    outs = [o for _t, o in G.find_outputs(data)]
    o = next(b for b in outs if b.snap == 99)
    chain = F.series(o, outs)
    check("series: one output per redshift, the shown output's prefix preferred",
          len(chain) == 5 and all(b.prefix == "ps_output" for b in chain), f"{[(b.redshift, b.prefix) for b in chain]}")
    check("flow_why: an output without a velocity grid has no flow lines",
          F.flow_why(next(b for b in outs if b.prefix == "ps_output")) == ""
          and "velocity" in F.flow_why(type("O", (), {"files": {}, "dim": 3, "box": None, "redshift": 0.0})()))
    for p in d.glob("other.*"):
        p.unlink()
    for p in d.glob("solo.*"):
        p.unlink()


# ---------------------------------------------------------------------- the Explore tab
def wait_for(qa, cond, timeout=30.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        qa.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    qa.processEvents()
    return cond()


def gui(data: Path):
    try:
        from PySide6.QtWidgets import QApplication, QFormLayout
    except ImportError as e:
        print(f"SKIP (GUI part): PySide6 is not importable ({e})")
        return
    import explore as E
    print("the Flow lines row")
    qa = QApplication.instance() or QApplication([])
    view = E.ExploreView()
    x = E.ExploreControls(view, lambda: str(data), lambda: [])
    view.resize(900, 800)
    try:
        x.refresh_outputs()
        ok = wait_for(qa, lambda: not x._busy and x.current is not None and x._plane is not None, 30)
        check("a snapshot is shown", ok)
        form = getattr(x, "_compare_form", x._out_form_map)   # (the Compare tab, under the fixed Map group)
        r_cmp = form.getWidgetPosition(x.compare)[0] if form.getWidgetPosition(x.compare)[0] >= 0 else \
            next(i for i in range(form.rowCount()) if form.itemAt(i, QFormLayout.LabelRole) is not None
                 and form.itemAt(i, QFormLayout.LabelRole).widget().text() == "Compare with")
        lab = form.itemAt(r_cmp + 1, QFormLayout.LabelRole)
        row = form.itemAt(r_cmp + 1, QFormLayout.FieldRole).layout()
        check("the 'Flow lines' row sits right under 'Compare with': the kind, the other redshift, how many",
              lab is not None and lab.widget().text() == "Flow lines" and row.indexOf(x.flow_mode) >= 0
              and row.indexOf(x.flow_from) >= 0 and row.indexOf(x.flow_count) >= 0
              and [x.flow_mode.itemData(i) for i in range(x.flow_mode.count())] == [None, "stream", "path", "streak"])
        j = next(i for i in range(x.snap_combo.count()) if "0.00" in x.snap_combo.itemText(i))
        x.snap_combo.setCurrentIndex(j)
        wait_for(qa, lambda: not x._busy and x.current.redshift == 0.0, 30)
        items = [x.flow_from.itemText(i) for i in range(x.flow_from.count())]
        check("at z = 0 the other end is any earlier snapshot, the earliest chosen",
              items == ["from z = 3.00", "from z = 2.00", "from z = 1.00", "from z = 0.50"]
              and x.flow_from.currentIndex() == 0 and not x.flow_from.isEnabled(), f"{items}")
        check("off: no lines, no note", view.canvas.flow is None and x.flow_note.text() == "")
        for mode, word in (("stream", "streamlines"), ("path", "path lines"), ("streak", "streaklines")):
            x.flow_mode.setCurrentIndex(x.flow_mode.findData(mode))
            ok = wait_for(qa, lambda: x._flow_res is not None and x._flow_res["mode"] == mode
                          and x._flow_job is None, 60)
            fl = view.canvas.flow
            check(f"{word}: drawn on the map (painter paths in image fractions, heads), the note says what",
                  ok and fl is not None and fl["paths"] and fl["heads"] and word in x.flow_note.text()
                  and (fl["dots"] is not None) == (mode == "streak") and x.flow_from.isEnabled() == (mode != "stream"),
                  x.flow_note.text())
            view.canvas._redraw()
        before = x._flow_key
        x.index.setValue((x.index.value() + 7) % N)
        ok = wait_for(qa, lambda: x._flow_key is not None and x._flow_key != before and x._flow_job is None, 60)
        check("another slice: new lines (the old ones on screen until they are in)", ok and view.canvas.flow is not None)
        x.flow_from.setCurrentIndex(2)
        ok = wait_for(qa, lambda: x._flow_res is not None and x._flow_res["z"][0] == 1.0 and x._flow_job is None, 60)
        check("another redshift: from z = 1, through three snapshots", ok and x._flow_res["snapshots"] == 3,
              x.flow_note.text())
        png = TMP / "flow.png"
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        figs, orig = [], plt.close
        # (matplotlib before 3.8 also calls close("all") when it first picks its backend: not a figure)
        plt.close = lambda fig=None: figs.append(fig) if fig is not None and not isinstance(fig, str) else None
        try:
            written = x.save_png(png)
        finally:
            plt.close = orig
        n_lc = sum(isinstance(c, LineCollection) for ax in (figs[0].axes if figs else []) for c in ax.collections)
        check("Save image draws the streaklines (white over dark, as on screen) and names them",
              written == [str(png)] and png.stat().st_size > 10000 and n_lc >= 2
              and x.save_stem().endswith("streaklines"), f"{n_lc} {x.save_stem()}")
        for f in figs:
            orig(f)
        # an earlier snapshot shown: a later one is the other end ('to'), path lines run forward
        j = next(i for i in range(x.snap_combo.count()) if "2.00" in x.snap_combo.itemText(i))
        x.snap_combo.setCurrentIndex(j)
        wait_for(qa, lambda: not x._busy and x.current.redshift == 2.0, 30)
        items = [x.flow_from.itemText(i) for i in range(x.flow_from.count())]
        check("at z = 2: 'from' the earlier, 'to' the later snapshots; the redshift chosen before kept (z = 1)",
              items == ["from z = 3.00", "to z = 1.00", "to z = 0.50", "to z = 0.00"]
              and x.flow_from.currentText() == "to z = 1.00", f"{items} {x.flow_from.currentText()}")
        x.flow_mode.setCurrentIndex(x.flow_mode.findData("path"))
        ok = wait_for(qa, lambda: x._flow_res is not None and x._flow_res["mode"] == "path" and x._flow_job is None
                      and abs(x._flow_res["z"][1] - 1.0) < 1e-9, 60)
        check("path lines forward to z = 1: they start on the slice (the seeds) and end where the matter goes",
              ok and np.allclose([ln[0] for ln in x._flow_res["lines"]],
                                 F.seed_points(*x._flow_res["window"], x.flow_count.value())), x.flow_note.text())
        x.flow_mode.setCurrentIndex(0)
        qa.processEvents()
        check("off again: the lines go", view.canvas.flow is None and x._flow_res is None)
        # a simulation whose other snapshots have no velocity grid: streaklines can be chosen, and say what is missing
        lone = data / "LONE-1-Dark"
        shutil.copytree(data / SIM / "snapdir_099", lone / "snapdir_099")
        shutil.copytree(data / SIM / "snapdir_050", lone / "snapdir_050")
        (lone / "snapdir_050" / "ps_output.a_vel").unlink()
        x.refresh_outputs()
        wait_for(qa, lambda: not x._busy and x.current is not None, 30)
        j = next(i for i in range(x.sim_combo.count()) if x.sim_combo.itemText(i).startswith("LONE"))
        x.sim_combo.setCurrentIndex(j)
        wait_for(qa, lambda: not x._busy and x.current is not None and x.current.sim == "LONE-1-Dark", 30)
        j = next((i for i in range(x.snap_combo.count()) if "0.00" in x.snap_combo.itemText(i)), 0)
        x.snap_combo.setCurrentIndex(j)
        wait_for(qa, lambda: not x._busy and x.current.redshift == 0.0, 30)
        x.flow_mode.setCurrentIndex(x.flow_mode.findData("streak"))
        qa.processEvents()
        note = x.flow_note.text()
        check("no other snapshot with a velocity grid: streaklines can still be chosen, the note says which snapshot "
              "lacks what (z = 1.00: no velocity grid), no lines drawn",
              x.flow_mode.currentData() == "streak" and x.flow_from.count() == 0 and not x.flow_from.isEnabled()
              and "No streaklines" in note and "z = 1.00: no velocity grid" in note and view.canvas.flow is None, note)
        shutil.rmtree(lone / "snapdir_050")
        x.refresh_outputs()
        wait_for(qa, lambda: not x._busy and x.current is not None, 30)
        x.flow_mode.setCurrentIndex(0)
        x.flow_mode.setCurrentIndex(x.flow_mode.findData("path"))
        qa.processEvents()
        note = x.flow_note.text()
        check("... and a simulation with grids at one redshift only says so",
              x.current.sim == "LONE-1-Dark" and "at this redshift only" in note and "No path lines" in note, note)
    finally:
        x.shutdown()
        check("shutdown: the flow thread is gone", x._flow_thread is None)


def main():
    try:
        pure()
        data = zeldovich()
        modes(data)
        reads(data)
        gui(data)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"\nRESULT: {len(PASS)} passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
