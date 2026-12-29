#!/usr/bin/env python3
"""Tests for the additions of ./lamina halos (src/analysis/tools/tool_halos.cc, halo_env.cc) on the synthetic simulation of
tests/_halo_sim.py (grids at two snapshots of the branches, particles in FoF-group order whose groups are ellipsoids
1.7 : 1 : 0.55 turned at random), against Python's own numbers:
  * --env-smooth: the density smoothed by scipy's Gaussian (periodic) on each radius, trilinear at the halo, at every
    snapshot of the branch with grids (NaN elsewhere, those snapshots listed);
  * --tidal-smooth: the tidal tensor by numpy FFTs at the halo's cell, its eigenvalues, axes and web class, and the
    spin and the shape's major and minor axes against the axes;
  * --voids: the nearest distinct well-resolved void of each snapshot's catalogue (written to --void-cache-dir) in
    its radius, and whether the halo is inside it;
  * --shape-iterative: the iterative reduced inertia tensor (volume kept, or the major axis kept) of each subhalo's
    particles from R200c (a satellite: from its farthest particle), its passes and particles used; the ellipsoids'
    true axis ratios recovered;
  * --shape-radii: the iterative shape within each fraction of R200c; --images: the FoF group's particles binned in the
    frame of the latest shape's axes (right-handed), the ellipsoids' shadows on its planes, the axes and the spin in
    it; --tree: the whole merger tree above a mass cut, depth first, its diagram rows (no two branches crossing on a
    row), the environment additions at its nodes, and --tree-max-nodes keeping the heaviest with their descendants;
  * the tracker's own numbers unchanged by the additions; refusals; plot_halo_tracking.py's environment figure.
Usage:  python3 tests/py_lamina_halos_extras_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
import time
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_halos_extras_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ["LAMINA_FIGURES_ROOT"] = str(TMP / "figures")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")

import _halo_sim as hsim   # noqa: E402

DATA = TMP / "data"
SIM = hsim.Sim(DATA)
N, BOX, H = hsim.N, hsim.BOX, hsim.H
GRIDS = {hsim.SNAP: SIM.rho, hsim.GRID2: SIM.rho2}
VC = TMP / "voidcache"
ALL = ("--env-smooth", "0", "2", "5", "--tidal-smooth", "3", "--voids", "--void-smooth-mpc", "2", "--void-cache-dir", VC,
       "--shape-iterative")


def lamina(*args, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), "halos", "--sim", SIM.sim.name, "--data-root", str(DATA), "--start-snap", str(hsim.SNAP),
            *map(str, args)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina halos failed ({p.returncode}): {p.stderr.strip()[-800:]}"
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
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{name}: NaN in other places ({a.ravel()[:6]} vs {b.ravel()[:6]})"
    f = np.isfinite(a)
    err = np.abs(a[f] - b[f]) - atol
    bad = err > rel * np.maximum(np.abs(b[f]), 1e-300)
    assert not bad.any(), f"{name} differs at {int(bad.sum())} of {int(f.sum())} (first: {a[f][bad][0]!r} vs {b[f][bad][0]!r})"


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    nan = a.dtype.kind == "f" and b.dtype.kind == "f"
    assert a.shape == b.shape and np.array_equal(a, b, equal_nan=nan), f"{name}: {a.ravel()[:8]} vs {b.ravel()[:8]}"


# ------------------------------------------------------------------------------------------------- Python's numbers

def sample_periodic(g, f):
    n = g.shape[0]
    x = np.mod(f, 1.0) * n - 0.5
    lo = np.floor(x).astype(np.int64)
    w = x - lo
    i0 = np.mod(lo, n)
    i1 = (i0 + 1) % n
    out = 0.0
    for bx in (0, 1):
        for by in (0, 1):
            for bz in (0, 1):
                wgt = (w[0] if bx else 1 - w[0]) * (w[1] if by else 1 - w[1]) * (w[2] if bz else 1 - w[2])
                out += float(g[(i1 if bx else i0)[0], (i1 if by else i0)[1], (i1 if bz else i0)[2]]) * wgt
    return out


def grid_pos(t, pos_h):
    """The halo positions (ckpc/h) in Mpc of the grids' box, as the tool forms them."""
    f = np.fmod(np.asarray(pos_h, float) / float(t["@box_ckpc_h"]), 1.0)
    f[f < 0] += 1.0
    return f * BOX


def smoothed(rho, radius):
    from scipy import ndimage
    if radius <= 0:
        return rho.astype(np.float64)
    return ndimage.gaussian_filter(rho.astype(np.float64), radius / (BOX / rho.shape[0]), mode="wrap")


def tidal(rho, pos, smooth):
    n = rho.shape[0]
    delta = rho.astype(np.float64) - 1.0
    cell = BOX / n
    k1 = 2 * np.pi * np.fft.fftfreq(n, d=cell)
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        fac = np.where(k2 > 0, -np.exp(-0.5 * k2 * smooth * smooth) / k2, 0.0)
    P = np.fft.fftn(delta) * fac
    c = np.minimum(n - 1, np.floor(np.mod(pos / BOX, 1.0) * n).astype(int))
    ks = (kx, ky, kz)
    Hm = np.zeros((len(pos), 3, 3))
    for a in range(3):
        for b in range(a, 3):
            g = np.fft.ifftn(-ks[a] * ks[b] * P).real
            Hm[:, a, b] = Hm[:, b, a] = g[c[:, 0], c[:, 1], c[:, 2]]
    w, v = np.linalg.eigh(Hm)
    return w[:, ::-1], np.transpose(v[:, :, ::-1], (0, 2, 1))     # rows: e_1 (largest) .. e_3


def catalogue_nearest(path, pos, key="r_v_cells"):
    import h5py
    with h5py.File(path, "r") as f:
        v = {k: f["voids"][k][()] for k in f["voids"]}
        cell = float(f.attrs["cell_mpc"])
    r = v[key] * cell
    sel = v["well_resolved"].astype(bool) & v["distinct"].astype(bool) & np.isfinite(r) & (r > 0) & (r <= 0.5 * BOX)
    rows = np.flatnonzero(sel)
    centre = (v["coords"][rows] + 0.5) / N * BOX
    d = pos[:, None, :] - centre[None, :, :]
    d -= BOX * np.rint(d / BOX)
    x = np.sqrt((d ** 2).sum(-1)) / r[rows][None, :]
    a = np.argmin(x, axis=1)
    return rows[a], x[np.arange(len(pos)), a], r[rows][a]


def subhalo_particles(sf):
    """The particles (ckpc/h, float64 of the stored float32) of subhalo sf at SNAP, as the catalogue's ranges give
    them: its group's offset, then the subhalos before it in the group."""
    G, S = SIM.G, SIM.S
    glen = G["GroupLenType"][:, 1].astype(np.int64)
    slen = S["SubhaloLenType"][:, 1].astype(np.int64)
    g = int(S["SubhaloGrNr"][sf])
    off = int(glen[:g].sum()) + int(slen[int(G["GroupFirstSub"][g]):sf].sum())
    return SIM.particles[off:off + slen[sf]].astype(np.float64)


def iterative(xyz, centre, box, r0, keep_volume=False, tol=1e-3, max_iter=100, min_n=300, reduced=False, shell=False,
              shell_dex=0.1):
    """The iterative shape tensor: enclosed ellipsoid (volume or major semi-axis kept) or ellipsoidal shell of shell_dex
    about r0 (major semi-axis kept); reduced (1 / r_ell^2) or unweighted."""
    d = xyz - centre
    d -= box * np.rint(d / box)
    q = s = 1.0
    a = r0
    E = np.eye(3)
    lo2, hi2 = (10.0 ** -shell_dex, 10.0 ** shell_dex) if shell else (0.0, 1.0)
    out = dict(q=np.nan, s=np.nan, n=0, it=0, conv=False, axes=np.full((3, 3), np.nan))
    if len(d) < min_n:                                     # too few particles at all: no pass
        return out
    for it in range(1, max_iter + 1):
        p = d @ E.T
        r2 = p[:, 0] ** 2 + p[:, 1] ** 2 / q ** 2 + p[:, 2] ** 2 / s ** 2
        ok = (r2 < hi2 * a * a) & (r2 >= lo2 * a * a) & (r2 > 0)
        out.update(it=it, n=int(ok.sum()))
        if ok.sum() < min_n:
            out.update(q=np.nan, s=np.nan, conv=False)
            return out
        w = a * a / r2[ok] if reduced else np.ones(int(ok.sum()))
        M = (d[ok, :, None] * d[ok, None, :] * w[:, None, None]).sum(0)
        lam, vec = np.linalg.eigh(M)
        lam, vec = lam[::-1], vec[:, ::-1].T
        qn, sn = np.sqrt(lam[1] / lam[0]), np.sqrt(lam[2] / lam[0])
        done = it > 1 and abs(qn - q) <= tol * q and abs(sn - s) <= tol * s
        q, s, E = qn, sn, vec
        out.update(q=q, s=s, axes=vec, major=a)
        if done:
            out["conv"] = True
            return out
        if keep_volume and not shell:
            a = r0 / np.cbrt(q * s)
    return out


def power_r_conv(xyz, centre, box, r200, weight=1.0):
    """Power et al. (2003) eq. 20: the largest r inside R200 where sqrt(N N200) / (8 ln N) (r / R200)^1.5 < 1."""
    if not r200 > 0:
        return np.nan
    d = xyz - centre
    d -= box * np.rint(d / box)
    r = np.sort(np.sqrt((d ** 2).sum(1)))
    n200 = weight * np.searchsorted(r, r200, side="left")
    if not n200 > 1:
        return np.nan
    best = 0.0
    for i, ri in enumerate(r):
        N = weight * (i + 1)
        if not ri > 0:
            continue
        if ri > r200:
            break
        kappa = np.sqrt(N * n200) / (8 * np.log(N)) * (ri / r200) ** 1.5 if N > 1 else 0.0
        if kappa < 1:
            best = ri
    return best


def unit_abs_cos(u, v):
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return abs(float(np.dot(u, v)) / n) if n > 0 else np.nan


# ---------------------------------------------------------------------------------------------------------- checks

def check_extras(t, radii=(0.0, 2.0, 5.0), smooth=3.0, keep_volume=False, tol=1e-3, reduced=False):
    assert [int(s) for s in t["extras_sampled_snaps"]] == sorted(GRIDS, reverse=True), t["extras_sampled_snaps"]
    files = [x.decode() if isinstance(x, bytes) else str(x) for x in t["void_catalogues"]]
    assert all(Path(f).parent == VC for f in files), files
    n_in = n_shape = n_tidal = 0
    for w in range(int(t["@n_halos"])):
        pre = f"halo{w}_"
        snaps = t[pre + "snap"]
        pos = t[pre + "pos_ckpc_h"]
        for i, s in enumerate(snaps):
            s = int(s)
            if s not in GRIDS:
                for k in ("env_smooth", "tidal_eigenvalues", "void_x"):
                    assert np.isnan(t[pre + k][i]).all(), (w, s, k)
                assert t[pre + "web_class"][i] == -1 and t[pre + "void_row"][i] == -1
                continue
            rho = GRIDS[s]
            p = grid_pos(t, pos[i:i + 1])
            f = p[0] / BOX
            want = [sample_periodic(smoothed(rho, r), f) for r in radii]
            close(f"env_smooth {w} {s}", t[pre + "env_smooth"][i], want, rel=1e-7)      # (stored in float32)
            ev, vec = tidal(rho, p, smooth)
            close(f"tidal eigenvalues {w} {s}", t[pre + "tidal_eigenvalues"][i], ev[0], rel=1e-9, atol=1e-12)
            ax = t[pre + "tidal_axes"][i]
            gaps = np.abs(np.diff(ev[0]))
            for k in range(3):
                if min(gaps[max(k - 1, 0):k + 1].min(), 1.0) > 1e-2:
                    assert abs(abs(np.dot(ax[k], vec[0, k])) - 1) < 1e-4, (w, s, k, ax[k], vec[0, k])
            if np.all(np.abs(ev[0]) > 1e-4):
                assert t[pre + "web_class"][i] == int((ev[0] > 0).sum()), (w, s, ev[0], t[pre + "web_class"][i])
            spin = t[pre + "spin"][i]
            close(f"spin alignment {w} {s}", t[pre + "spin_tidal_cos"][i], [unit_abs_cos(spin, ax[k]) for k in range(3)],
                  rel=1e-12)
            it_ax = t[pre + "it_axes"][i]
            if np.isfinite(t[pre + "it_b_over_a"][i]):
                close(f"major alignment {w} {s}", t[pre + "major_tidal_cos"][i],
                      [unit_abs_cos(it_ax[0], ax[k]) for k in range(3)], rel=1e-12)
                close(f"minor alignment {w} {s}", t[pre + "minor_tidal_cos"][i],
                      [unit_abs_cos(it_ax[2], ax[k]) for k in range(3)], rel=1e-12)
            else:
                assert np.isnan(t[pre + "major_tidal_cos"][i]).all()
            n_tidal += 1
            row, x, r = catalogue_nearest(files[sorted(GRIDS, reverse=True).index(s)], p)
            assert int(t[pre + "void_row"][i]) == int(row[0]), (w, s, t[pre + "void_row"][i], row)
            close(f"void x {w} {s}", t[pre + "void_x"][i], x[0], rel=1e-9)
            close(f"void radius {w} {s}", t[pre + "void_r_mpc"][i], r[0], rel=1e-12)
            # inside: within the underdense interior (R_v where the mean density inside is 0.2 of the mean)
            _, xi, _ = catalogue_nearest(files[sorted(GRIDS, reverse=True).index(s)], p, key="r_v_delta08_cells")
            close(f"void x interior {w} {s}", t[pre + "void_x_interior"][i], xi[0], rel=1e-9)
            assert bool(t[pre + "in_void"][i]) == (xi[0] < 1), (w, s)
            n_in += xi[0] < 1
        # the iterative shape at SNAP (the particles are there)
        i = int(np.flatnonzero(snaps == hsim.SNAP)[0])
        sf = int(t[pre + "subfind_id"][i])
        xyz = subhalo_particles(sf)
        if len(xyz) < 50:
            assert np.isnan(t[pre + "it_b_over_a"][i])
            continue
        centre = pos[i].astype(np.float64)
        box_h = float(t["@box_ckpc_h"])
        g = int(SIM.S["SubhaloGrNr"][sf])
        central = int(SIM.first[g]) == sf
        r0 = float(SIM.G["Group_R_Crit200"][g]) if central else 0.0
        if not r0 > 0:
            d = xyz - centre
            d -= box_h * np.rint(d / box_h)
            r0 = float(np.sqrt((d ** 2).sum(1)).max())
        close(f"start radius {w}", t[pre + "it_r0_ckpc"][i] * float(t["@hubble"]), r0, rel=1e-12)
        ref = iterative(xyz, centre, box_h, r0, keep_volume=keep_volume, tol=tol, reduced=reduced)
        assert int(t[pre + "it_iterations"][i]) == ref["it"] and int(t[pre + "it_n_used"][i]) == ref["n"] \
            and bool(t[pre + "it_converged"][i]) == ref["conv"], (w, sf, t[pre + "it_iterations"][i], ref["it"],
                                                                 t[pre + "it_n_used"][i], ref["n"])
        close(f"iterative b/a {w}", t[pre + "it_b_over_a"][i], ref["q"], rel=1e-9)
        close(f"iterative c/a {w}", t[pre + "it_c_over_a"][i], ref["s"], rel=1e-9)
        for k in range(3):
            assert abs(abs(np.dot(t[pre + "it_axes"][i][k], ref["axes"][k])) - 1) < 1e-8, (w, k)
        n_shape += 1
    return n_in, n_shape, n_tidal


def t_default():
    out = TMP / "extras.h5"
    lamina("--n-halos", "8", "-o", out, *ALL)
    t = read_table(out)
    assert bool(t["@shape_iterative"]) and bool(t["@voids"]) and float(t["@tidal_smooth_mpc"]) == 3.0
    close("env smoothing radii", t["env_smooth_mpc"], [0, 2, 5])
    n_in, n_shape, n_tidal = check_extras(t)
    assert n_shape >= 6 and n_tidal >= 10, (n_shape, n_tidal)
    # the halos are ellipsoids 1.7 : 1 : 0.55: the iterative tensor finds them
    big = [w for w in range(8) if t[f"halo{w}_it_n_used"][0] > 2000]
    assert big, [t[f"halo{w}_it_n_used"][0] for w in range(8)]
    for w in big:
        assert abs(t[f"halo{w}_it_b_over_a"][0] - 1 / 1.7) < 0.04 and abs(t[f"halo{w}_it_c_over_a"][0] - 0.55 / 1.7) < 0.04, \
            (w, t[f"halo{w}_it_b_over_a"][0], t[f"halo{w}_it_c_over_a"][0])
    # the tracker's own numbers do not change
    plain = TMP / "plain.h5"
    lamina("--n-halos", "8", "-o", plain)
    p = read_table(plain)
    for k, v in p.items():
        if k.startswith("halo") and not k.startswith("@"):
            same(k, t[k], v)
    assert "halo0_env_smooth" not in p and "halo0_it_b_over_a" not in p and "extras_sampled_snaps" not in p


def t_options():
    """A satellite (its farthest particle starts the iterative shape), the reduced tensor with the volume kept and a
    finer tolerance, one smoothing radius."""
    S = SIM.S
    sats = sorted((s for s in range(len(S["SubhaloLen"])) if SIM.first[S["SubhaloGrNr"][s]] != s and S["SubhaloLen"][s] >= 200),
                  key=lambda s: -int(S["SubhaloLen"][s]))              # the largest: shapes above the particle minimum
    assert sats, "no satellite with 200 particles"
    cen = [int(SIM.first[S["SubhaloGrNr"][s]]) for s in sats[:2]]
    out = TMP / "opts.h5"
    lamina("--subhalos", *sats[:2], *cen, "-o", out, "--env-smooth", "1.5", "--tidal-smooth", "3", "--voids",
           "--void-smooth-mpc", "2", "--void-cache-dir", VC, "--shape-iterative", "--shape-keep", "volume",
           "--shape-weight", "reduced", "--shape-tol", "1e-6")
    t = read_table(out)
    assert t["@shape_keep"] == "volume" and t["@shape_weight"] == "reduced" and int(t["@shape_min_particles"]) == 300
    check_extras(t, radii=(1.5,), keep_volume=True, tol=1e-6, reduced=True)
    assert not t["halo0_central"][0] and np.isnan(t["halo0_r200c_ckpc"][0])


def group_particles(sf):
    """The particles of subhalo sf's FoF group at SNAP (ckpc/h, float64 of the float32)."""
    glen = SIM.G["GroupLenType"][:, 1].astype(np.int64)
    g = int(SIM.S["SubhaloGrNr"][sf])
    off = int(glen[:g].sum())
    return SIM.particles[off:off + glen[g]].astype(np.float64)


def shadow(L, V, F):
    """The shadow of the ellipsoid (semi-axes L along the rows of V) on the frame F's planes (01, 02, 12)."""
    C = (V.T * np.asarray(L) ** 2) @ V
    Cf = F @ C @ F.T
    out = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        xx, yy, xy = Cf[a, a], Cf[b, b], Cf[a, b]
        tr, det = 0.5 * (xx + yy), np.sqrt(max(0.0, 0.25 * (xx - yy) ** 2 + xy * xy))
        out.append([np.sqrt(max(0.0, tr + det)), np.sqrt(max(0.0, tr - det)), 0.5 * np.arctan2(2 * xy, xx - yy)])
    return np.array(out)


def tree_nodes(sf, ratio):
    """Python's walk of subhalo sf's tree: (snap, subfind, descendant index, main) depth first, the first progenitor
    first; a progenitor branch whose peak mass along its own main branch is below ratio x the halo's mass left out
    whole with its progenitors (the main branch and every branch's continuation kept)."""
    root = next(n for sel in SIM._sels for n in sel if n["snap"] == hsim.SNAP and n["subf"] == sf)
    cut = ratio * float(np.float32(root["mass"]))

    def peak(node):
        m = float(np.float32(node["mass"]))
        while node["children"]:
            node = node["children"][0]
            m = max(m, float(np.float32(node["mass"])))
        return m

    out, stack = [], [(root, -1, True, True)]
    while stack:
        node, desc, main, first = stack.pop()
        if not first and not peak(node) >= cut:
            continue
        me = len(out)
        out.append((node["snap"], node["subf"], desc, main, node, peak(node)))
        ch = node["children"]
        for c in reversed(ch[1:]):
            stack.append((c, me, False, False))
        if ch:
            stack.append((ch[0], me, main, True))
    return out


def t_evolution():
    out = TMP / "evolution.h5"
    radii = (0.3, 0.6, 1.0)
    P = 48
    lamina("--n-halos", "4", "-o", out, *ALL, "--shape-radii", *radii, "--images", P, "--tree", "--tree-min-ratio", "0.05")
    t = read_table(out)
    close("shape radii", t["shape_radii"], radii)
    assert int(t["@images"]) == P and t["@image_scale"] == "r200c" and bool(t["@tree"])
    box_h, h = float(t["@box_ckpc_h"]), float(t["@hubble"])
    files = [x.decode() if isinstance(x, bytes) else str(x) for x in t["void_catalogues"]]
    n_img = n_nodes = n_env = n_shell = 0
    for w in range(int(t["@n_halos"])):
        pre = f"halo{w}_"
        snaps = t[pre + "snap"]
        i = int(np.flatnonzero(snaps == hsim.SNAP)[0])
        assert i == 0
        sf = int(t[pre + "subfind_id"][i])
        xyz = subhalo_particles(sf)
        centre = t[pre + "pos_ckpc_h"][i].astype(np.float64)
        g = int(SIM.S["SubhaloGrNr"][sf])
        r0 = float(SIM.G["Group_R_Crit200"][g]) if int(SIM.first[g]) == sf else 0.0
        if not r0 > 0:
            d = xyz - centre
            d -= box_h * np.rint(d / box_h)
            r0 = float(np.sqrt((d ** 2).sum(1)).max())
        # the shape against radius: the local shape in ellipsoidal shells (unweighted, major semi-axis kept)
        for k, f in enumerate(radii):
            ref = iterative(xyz, centre, box_h, f * r0, shell=True)
            n_shell += np.isfinite(ref["q"])
            close(f"radius shape b/a {w} {f}", t[pre + "sr_b_over_a"][i, k], ref["q"], rel=1e-9)
            close(f"radius shape c/a {w} {f}", t[pre + "sr_c_over_a"][i, k], ref["s"], rel=1e-9)
            assert int(t[pre + "sr_n_used"][i, k]) == ref["n"], (w, f, t[pre + "sr_n_used"][i, k], ref["n"])
            if np.isfinite(ref["q"]):
                close(f"radius shape major {w} {f}", t[pre + "sr_major_ckpc"][i, k] * h, ref["major"], rel=1e-9)
        r200 = float(SIM.G["Group_R_Crit200"][g]) if int(SIM.first[g]) == sf else np.nan
        close(f"convergence radius {w}", t[pre + "r_conv_ckpc"][i] * h, power_r_conv(xyz, centre, box_h, r200), rel=1e-12)
        assert np.isnan(t[pre + "r_conv_ckpc"][1:]).all()
        for k in range(len(radii)):
            if np.isfinite(t[pre + "sr_b_over_a"][i, k]) and np.isfinite(t[pre + "sr_b_over_a"][i, -1]):
                close(f"twist {w} {k}", t[pre + "sr_major_cos"][i, k],
                      unit_abs_cos(t[pre + "sr_axes"][i, k, 0], t[pre + "sr_axes"][i, -1, 0]), rel=1e-12)
            else:
                assert np.isnan(t[pre + "sr_major_cos"][i, k])
        assert np.isnan(t[pre + "sr_b_over_a"][1:]).all()        # no particles before SNAP
        # the frame: the iterative axes at SNAP, right-handed
        F = t[pre + "frame"]
        if not np.isfinite(t[pre + "it_b_over_a"][i]):
            assert t[f"@{pre}frame_source"] == "box" and int(t[f"@{pre}frame_snap"]) == -1 and not t[pre + "image"].any()
            continue
        assert t[f"@{pre}frame_source"] == "iterative" and int(t[f"@{pre}frame_snap"]) == hsim.SNAP
        close(f"frame {w}", F[:2], t[pre + "it_axes"][i][:2], rel=0, atol=0)
        close(f"frame handedness {w}", F[2], np.cross(F[0], F[1]), rel=0, atol=1e-15)
        # the image: the group's particles around the subhalo in the frame, at 1.5 R200c
        half = 1.5 * r0
        close(f"image half-width {w}", t[pre + "image_half_ckpc_h"][i], half, rel=1e-12)
        gx = group_particles(sf)
        d = gx - centre
        d -= box_h * np.rint(d / box_h)
        fp = np.stack([F[b, 0] * d[:, 0] + F[b, 1] * d[:, 1] + F[b, 2] * d[:, 2] for b in range(3)], axis=1)
        ins = (np.abs(fp) < half).all(axis=1)
        img = np.zeros((3, P, P), np.float32)
        for pl, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            ix = np.minimum(P - 1, ((fp[ins, a] + half) * (P / (2 * half))).astype(np.int64))
            iy = np.minimum(P - 1, ((fp[ins, b] + half) * (P / (2 * half))).astype(np.int64))
            np.add.at(img[pl], (iy, ix), np.float32(1.0))
        same(f"image {w}", t[pre + "image"][i], img)
        assert int(t[pre + "image_n"][i]) == len(gx) and not t[pre + "image"][1:].any()
        n_img += 1
        # the ellipsoids' shadows, the axes and the spin in the frame
        for k in range(len(radii)):
            if not np.isfinite(t[pre + "sr_b_over_a"][i, k]):
                assert np.isnan(t[pre + "sr_shadow_ckpc_h"][i, k]).all()
                continue
            a = t[pre + "sr_major_ckpc"][i, k] * h
            L = [a, a * t[pre + "sr_b_over_a"][i, k], a * t[pre + "sr_c_over_a"][i, k]]
            close(f"shadow {w} {k}", t[pre + "sr_shadow_ckpc_h"][i, k], shadow(L, t[pre + "sr_axes"][i, k], F),
                  rel=1e-9, atol=1e-9)
        a = t[pre + "it_major_ckpc"][i] * h
        L = [a, a * t[pre + "it_b_over_a"][i], a * t[pre + "it_c_over_a"][i]]
        close(f"R200c shadow {w}", t[pre + "it_shadow_ckpc_h"][i], shadow(L, t[pre + "it_axes"][i], F), rel=1e-9, atol=1e-9)
        dirs = t[pre + "frame_dirs"]
        close(f"major in frame {w}", np.abs(dirs[i, 0]), np.abs(F @ t[pre + "it_axes"][i][0]), rel=0, atol=1e-12)
        sp = t[pre + "spin"][i].astype(np.float64)
        close(f"spin in frame {w}", dirs[i, 2], F @ sp / np.linalg.norm(sp), rel=0, atol=1e-12)
        for j, s in enumerate(snaps):
            if int(s) in GRIDS:
                for k, e in ((3, 0), (4, 2)):
                    assert abs(abs(np.dot(dirs[j, k], F @ t[pre + "tidal_axes"][j][e])) - 1) < 1e-12, (w, j, k)
        # the merger tree
        ref = tree_nodes(sf, 0.05)
        assert [(int(a), int(b), int(c), bool(m)) for a, b, c, m in zip(t[pre + "tree_snap"], t[pre + "tree_subfind"],
                                                                        t[pre + "tree_desc"], t[pre + "tree_main"])] \
            == [(r[0], r[1], r[2], r[3]) for r in ref], (w, len(ref), len(t[pre + "tree_snap"]))
        close(f"tree masses {w}", t[pre + "tree_mass_msun"],
              [float(np.float32(np.float32(r[4]["mass"]) * np.float32(1e10)) / np.float32(h)) for r in ref], rel=1e-6)
        # the cosmic time at each node: the header's flat LambdaCDM (Omega0 0.3089), quadrature here
        from scipy.integrate import quad
        th = 977.792221 / (100 * H)
        ez = lambda z: np.sqrt(0.3089 * (1 + z) ** 3 + 0.6911)
        tt = [th * quad(lambda a: 1.0 / (a * ez(1.0 / a - 1.0)), 0.0, 1.0 / (1.0 + z), epsabs=0, epsrel=1e-12)[0]
              for z in t[pre + "tree_redshift"]]
        close(f"tree times {w}", t[pre + "tree_time_gyr"], tt, rel=1e-8)
        assert t["@tree_cosmology"] == "header", t["@tree_cosmology"]
        rows = t[pre + "tree_row"]
        main = t[pre + "tree_main"].astype(bool)
        assert (rows[main] == 0).all() and (rows[~main] != 0).all()
        spans = {}                                               # every branch's [earliest, merging snapshot)
        for q, (sn, dsc) in enumerate(zip(t[pre + "tree_snap"], t[pre + "tree_desc"])):
            key = (rows[q], q if dsc < 0 or rows[dsc] != rows[q] else None)
            if key[1] is not None:
                spans[q] = [rows[q], int(sn), int(t[pre + "tree_snap"][dsc]) if dsc >= 0 else int(sn) + 1]
            else:
                head = q
                while t[pre + "tree_desc"][head] >= 0 and rows[t[pre + "tree_desc"][head]] == rows[q]:
                    head = int(t[pre + "tree_desc"][head])
                spans[head][1] = min(spans[head][1], int(sn))
        by_row = {}
        for r, lo, hi in spans.values():
            for lo2, hi2 in by_row.get(r, []):
                assert not (lo < hi2 and lo2 < hi), (w, r, lo, hi, lo2, hi2)
            by_row.setdefault(r, []).append((lo, hi))
        n_nodes += len(ref)
        # the environment at the nodes with grids
        tp = t[pre + "tree_pos_ckpc_h"]
        for q, sn in enumerate(t[pre + "tree_snap"]):
            sn = int(sn)
            if sn not in GRIDS:
                assert np.isnan(t[pre + "tree_env_smooth"][q]).all() and t[pre + "tree_web_class"][q] == -1
                continue
            p = grid_pos(t, tp[q:q + 1])
            want = [sample_periodic(smoothed(GRIDS[sn], r), p[0] / BOX) for r in (0.0, 2.0, 5.0)]
            close(f"tree env {w} {q}", t[pre + "tree_env_smooth"][q], want, rel=1e-7)
            ev, _ = tidal(GRIDS[sn], p, 3.0)
            if np.all(np.abs(ev[0]) > 1e-4):
                assert t[pre + "tree_web_class"][q] == int((ev[0] > 0).sum())
            _, x, _ = catalogue_nearest(files[sorted(GRIDS, reverse=True).index(sn)], p)
            close(f"tree void x {w} {q}", t[pre + "tree_void_x"][q], x[0], rel=1e-9)
            n_env += 1
    assert n_img >= 2 and n_nodes > 8 and n_env > 4 and n_shell >= 2, (n_img, n_nodes, n_env, n_shell)
    # the heaviest nodes, with their descendants, under a cap; the tracker's arrays unchanged
    cap = TMP / "cap.h5"
    lamina("--n-halos", "4", "-o", cap, "--tree", "--tree-min-ratio", "0", "--tree-max-nodes", "4", "--images", "16",
           "--image-scale", "fixed")
    c = read_table(cap)
    assert c["@image_scale"] == "fixed"
    for w in range(4):
        pre = f"halo{w}_"
        ref = tree_nodes(int(c[pre + "subfind_id"][0]), 0.0)
        keys = [(int(a), int(b)) for a, b in zip(c[pre + "tree_snap"], c[pre + "tree_subfind"])]
        assert 1 <= len(keys) <= min(len(ref), 4 + 3), (w, len(keys))
        mass = sorted((r[5] for r in ref), reverse=True)                  # by the branches' peak masses
        heaviest = [(r[0], r[1]) for r in ref if r[5] >= mass[min(len(mass), 4) - 1]]
        assert set(heaviest) <= set(keys) or len(keys) >= 4, (w, heaviest, keys)
        for q in range(len(keys)):
            seen = 0
            while c[pre + "tree_desc"][q] >= 0 and seen <= len(keys):
                q = int(c[pre + "tree_desc"][q])
                seen += 1
            assert q == 0, (w, keys)
        assert "halo0_sr_b_over_a" not in c
        same(f"positions {w}", c[pre + "pos_ckpc_h"], t[pre + "pos_ckpc_h"])


def t_grids():
    """The additions on other grids of the same density: physical units, float64, blocks averaged for a small memory, a
    tidal filter that reaches the grid's Nyquist mode (the whole transform), a kernel wider than the box."""
    sd = SIM.sim / f"snapdir_{hsim.SNAP:03d}"
    import h5py
    with h5py.File(sd / f"combined_{hsim.SNAP:03d}.hdf5", "r+") as f:
        f["Header"].attrs["MassTable"] = np.array([0, 50.0, 0, 0, 0, 0])
    rho_bar = 50.0 * len(SIM.particles) / BOX ** 3         # the snapshot header's, far enough from rho / rho_bar's 1
    phys = (SIM.rho * np.float32(rho_bar)).astype(np.float32)
    phys.tofile(sd / "phys.a_den")
    wide = SIM.rho.astype(np.float64) * (1 + 1e-9)
    wide.tofile(sd / "wide.a_den")
    blocks = lambda k: SIM.rho.astype(np.float64).reshape(N // k, k, N // k, k, N // k, k).mean((1, 3, 5)).astype(np.float32)
    runs = (("phys", ("--prefix", "phys"), None, phys / np.float32(rho_bar), phys / np.float32(rho_bar), 3.0, 1),
            ("wide", ("--prefix", "wide"), None, wide.astype(np.float32), wide.astype(np.float32), 3.0, 1),
            ("blocks", (), 4.001e9, blocks(2), blocks(2), 4.0, 2), ("blocks2", (), 4.0006e9, blocks(2), blocks(4), 7.0, 4),
            ("nyquist", (), None, SIM.rho, SIM.rho, 2.0, 1))
    for name, args, free, g_smooth, g_tidal, smooth, k in runs:
        out = TMP / f"grid_{name}.h5"
        if free:
            os.environ["LAMINA_FREE_GB"] = repr(free / 2 ** 30)              # (the plan keeps 4e9 bytes free)
        try:
            lamina("-o", out, "--n-halos", "4", "--env-smooth", "3", "9", "--tidal-smooth", smooth, *args)
        finally:
            os.environ.pop("LAMINA_FREE_GB", None)
        t = read_table(out)
        at = [int(s) for s in t["extras_sampled_snaps"]].index(hsim.SNAP)
        assert t["extras_coarsen"][at] == k, (name, t["extras_coarsen"])
        maps = [smoothed(g_smooth, r) for r in (3.0, 9.0)]
        for w in range(4):
            p = grid_pos(t, t[f"halo{w}_pos_ckpc_h"][:1])
            close(f"{name}: env_smooth {w}", t[f"halo{w}_env_smooth"][0], [sample_periodic(g, p[0] / BOX) for g in maps], rel=1e-7)
            ev, _ = tidal(g_tidal, p, smooth)
            close(f"{name}: tidal eigenvalues {w}", t[f"halo{w}_tidal_eigenvalues"][0], ev[0], rel=1e-7, atol=1e-9)
    with h5py.File(sd / f"combined_{hsim.SNAP:03d}.hdf5", "r+") as f:
        f["Header"].attrs["MassTable"] = np.array([0, 1.0, 0, 0, 0, 0])


def t_threads():
    """The same file whatever the number of threads, with every k-th particle and satellites of one group too."""
    ids = [int(i) for i in np.argsort(SIM.S["SubhaloLen"])[::-1][:6]]
    for args in (("--n-halos", "6"), ("--max-particles", "1500", "--shape-weight", "reduced", "--shape-keep", "volume", "--subhalos", *ids)):
        files = [TMP / f"threads{n}.h5" for n in (1, 4)]
        for n, f in zip((1, 4), files):
            lamina("-o", f, "--threads", n, *ALL, "--shape-radii", "0.3", "1", "--images", "24", "--tree", *args)
            time.sleep(1.1 * (n == 1))     # (nor does the file hold the time it was made)
        assert files[0].read_bytes() == files[1].read_bytes(), args


def t_refusals():
    for args, words in ((("--env-smooth", "-1"), "--env-smooth"), (("--tidal-smooth", "-2"), "--tidal-smooth"),
                        (("--void-sample", "x"), "--void-sample"), (("--void-radius", "x"), "--void-radius"),
                        (("--void-definition", "x"), "--void-definition"), (("--shape-keep", "x"), "--shape-keep"),
                        (("--shape-tol", "0"), "--shape-tol"), (("--void-gate", "x"), "--void-gate"),
                        (("--void-footprint", "4"), "--void-footprint"), (("--shape-radii", "0"), "--shape-radii"),
                        (("--images", "-1"), "--images"), (("--images", "2000"), "--images"),
                        (("--image-scale", "x"), "--image-scale"), (("--tree-max-nodes", "0"), "--tree-max-nodes"),
                        (("--tree-min-ratio", "-1"), "--tree-min-ratio"), (("--shape-weight", "x"), "--shape-weight"),
                        (("--shape-region", "x"), "--shape-region"), (("--shape-shell-dex", "0"), "--shape-shell-dex"),
                        (("--shape-min-particles", "3"), "--shape-min-particles")):
        p = lamina("-o", TMP / "x.h5", *args, check_rc=False)
        assert p.returncode == 2 and words in p.stderr, (args, p.returncode, p.stderr[-300:])
    assert not (TMP / "x.h5").exists()


def t_script():
    import contextlib
    import io
    import plot_halo_tracking as P
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P.main(["--sim", SIM.sim.name, "--data-root", str(DATA), "--start-snap", str(hsim.SNAP), "--n-halos", "3",
                "--env-smooth", "2", "5", "--tidal-smooth", "3", "--voids", "--shape-iterative", "--shape-radii", "0.3",
                "1", "--images", "32", "--tree", "--tree-min-ratio", "0.01", "--animate", "gif"])
    outdir = P.FIGURE_ROOT / SIM.sim.name
    for kind, n in (("filmstrip_major_minor", 3), ("deformation_path", 3), ("deformation_directions", 3),
                    ("deformation_twist", 1),                   # two halos have too few particles for a second radius
                    ("deformation_c_over_a_radius", 3), ("tree_density", 3), ("tree_web", 3), ("tree_void", 3)):
        assert len(sorted(outdir.glob(f"subhalo*_{kind}.png"))) == n, (kind, sorted(outdir.iterdir()))
    assert not list(outdir.glob("subhalo*_evolution.gif"))      # one snapshot with particles: nothing to animate
    envs = sorted(outdir.glob("subhalo*_environment_tide.png"))
    assert len(envs) == 3 and len(sorted(outdir.glob("subhalo*_extras.npz"))) == 3, (sorted(outdir.iterdir()), buf.getvalue())
    z = np.load(sorted(outdir.glob("subhalo*_extras.npz"))[0])
    assert {"env_smooth", "tidal_eigenvalues", "void_x", "it_b_over_a", "snap", "max_particles"} <= set(z.files), z.files


check("--env-smooth, --tidal-smooth, --voids, --shape-iterative on the n most massive centrals; the tracker unchanged",
      t_default)
check("a satellite's iterative shape by the reduced tensor with the volume kept, one smoothing radius", t_options)
check("--shape-radii, --images (frame, shadows, directions) and --tree (layout, environment at the nodes, cap)",
      t_evolution)
check("the additions on grids in physical units, in float64, averaged over blocks and by the whole transform", t_grids)
check("the same file at 1 and 4 threads", t_threads)
check("bad arguments refused", t_refusals)
check("plot_halo_tracking.py draws the environment along the branch and the evolution figures", t_script)
raise SystemExit(summary())
