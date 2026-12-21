#!/usr/bin/env python3
"""Tests for ./lamina halo-assembly (src/analysis/tool_haloassembly.cc, halo_branches.cc, halo_env.cc) on the synthetic
simulation of tests/_halo_sim.py, against Python's own numbers:
  * the halos (centrals from the catalogue chunks, the trees, or groups through their central subhalo);
  * per halo from its SubLink main branch, walked here from the tree files: the formation redshift (and the lower limits
    where the branch ends first), the accretion rate, major and minor mergers (maxpast ratios), the last major merger,
    the merger exposure and the mass history on the common snapshots;
  * the nearest void in its radius (brute force over the catalogue's distinct well-resolved voids), the tidal tensor at
    the halo (numpy FFTs) and its web class, the collapse class of the caustic grid (--web caustic);
  * the ranks at fixed mass, the expected major mergers, the stacks per mass bin in r / R_v bins and web classes (the
    statistics and their bootstrap bands, drawn as numpy's Generator draws them) and the median mass histories;
  * the options and refusals; plot_halo_assembly.py drawing the table.
Usage:  python3 tests/py_lamina_halo_assembly_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_halo_assembly_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")

import _halo_sim as hsim   # noqa: E402

SIM = hsim.Sim(TMP / "data")
SNAPDIR = SIM.sim / f"snapdir_{hsim.SNAP:03d}"
H, BOX, N = hsim.H, hsim.BOX, hsim.N


def lamina(*args, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), "halo-assembly", str(SNAPDIR), "--smooth-cells", "2.0", *map(str, args)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina halo-assembly failed ({p.returncode}): {p.stderr.strip()[-800:]}"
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
    assert a.shape == b.shape and np.array_equal(a, b), f"{name}: {a[:8]} vs {b[:8]} (shapes {a.shape}, {b.shape})"


# ------------------------------------------------------------------------------------------------- Python's numbers

def load_trees():
    import h5py
    cols = ("SubhaloID", "SubhaloIDRaw", "FirstProgenitorID", "NextProgenitorID", "SnapNum", "SubhaloMass")
    parts = {c: [] for c in cols}
    for k in range(2):
        with h5py.File(SIM.sim / "Merger Trees" / f"tree_extended.{k}.hdf5", "r") as f:
            for c in cols:
                parts[c].append(f[c][()])
    T = {c: np.concatenate(v) for c, v in parts.items()}
    T["SubhaloMass"] = T["SubhaloMass"].astype(np.float64)
    T["row_of"] = {int(i): r for r, i in enumerate(T["SubhaloID"])}
    T["raw_row"] = {}
    for r, raw in enumerate(T["SubhaloIDRaw"]):
        T["raw_row"].setdefault(int(raw), r)
    return T


TREES = load_trees()


def main_branch(row):
    out = [row]
    while TREES["FirstProgenitorID"][out[-1]] != -1:
        out.append(TREES["row_of"][int(TREES["FirstProgenitorID"][out[-1]])])
    return out


def branch_of(subfind):
    """(snaps, masses, mergers [(snap, ratio)]) of a subhalo's main branch, walked from the tree files."""
    row = TREES["raw_row"].get(hsim.SNAP * 10 ** 12 + int(subfind))
    if row is None:
        return None
    br = main_branch(row)
    snaps = TREES["SnapNum"][br].astype(np.int64)
    mass = TREES["SubhaloMass"][br]
    at = dict(zip(snaps.tolist(), mass.tolist()))
    mergers = []
    for r in br:
        fp = TREES["FirstProgenitorID"][r]
        if fp == -1:
            break
        pr = TREES["row_of"][int(fp)]
        s = TREES["NextProgenitorID"][pr]
        while s != -1:
            sr = TREES["row_of"][int(s)]
            sec = main_branch(sr)
            m = TREES["SubhaloMass"][sec]
            best = int(np.argmax(m))
            m_main = at.get(int(TREES["SnapNum"][sec[best]]), TREES["SubhaloMass"][pr])
            mergers.append((int(TREES["SnapNum"][r]), m[best] / m_main))
            s = TREES["NextProgenitorID"][sr]
    return snaps, mass, mergers


def zof(s):
    return hsim.ZOF[int(s)]


def assembly_numbers(subfinds, ff=0.5, dlna=np.log(1.5), major=0.25, minor=0.1, merger_z=2.0):
    z0 = zof(hsim.SNAP)
    lna0 = -np.log1p(z0)
    snapset = set()
    branches = [branch_of(s) for s in subfinds]
    for b in branches:
        if b is not None:
            snapset.update(b[0].tolist())
    snaps = sorted(snapset, reverse=True)
    snap_z = np.array([zof(s) for s in snaps])
    n = len(subfinds)
    out = {k: np.full(n, np.nan) for k in ("z_form", "gamma", "z_last_major")}
    out.update(n_major=np.full(n, -1, np.int64), n_minor=np.full(n, -1, np.int64), censored=np.zeros(n, np.uint8),
               exposure=np.zeros(n), length=np.zeros(n, np.int64), found=np.zeros(n, np.uint8),
               mah=np.full((n, len(snaps)), np.nan, np.float32))
    for q, b in enumerate(branches):
        if b is None:
            continue
        s, m, mergers = b
        out["found"][q] = 1
        L = len(s)
        out["length"][q] = L
        lna = -np.log1p(np.array([zof(x) for x in s]))
        m0 = m[0]
        target = ff * m0
        k = next((k for k in range(1, L) if m[k] < target), None)
        if k is None:
            out["censored"][q] = 1
            out["z_form"][q] = np.expm1(-lna[-1])
        else:
            t = (m[k - 1] - target) / (m[k - 1] - m[k])
            out["z_form"][q] = np.expm1(-(lna[k - 1] + t * (lna[k] - lna[k - 1])))
        tl = lna0 - dlna
        j = next((j for j in range(1, L) if not lna[j] > tl), None)
        if j is not None:
            t = (lna[j - 1] - tl) / (lna[j - 1] - lna[j])
            lm = np.log(m[j - 1]) + t * (np.log(m[j]) - np.log(m[j - 1]))
            out["gamma"][q] = (np.log(m0) - lm) / dlna
        at = 0
        for c, sn in enumerate(snaps):
            zl = -np.log1p(snap_z[c])
            while at + 1 < L and lna[at + 1] >= zl:
                at += 1
            if sn < s[-1]:
                v = 0.0
            elif lna[at] == zl or at + 1 >= L:
                v = m[at] / m0
            else:
                t = (lna[at] - zl) / (lna[at] - lna[at + 1])
                v = (m[at] + t * (m[at + 1] - m[at])) / m0
            out["mah"][q, c] = v
        out["exposure"][q] = max(0.0, min(merger_z, np.expm1(-lna[-1])) - z0)
        na = ni = 0
        for sn, ratio in mergers:
            if not ratio >= minor:
                continue
            z = zof(sn)
            if not z <= merger_z:
                continue
            if ratio >= major:
                na += 1
                if not out["z_last_major"][q] <= z:
                    out["z_last_major"][q] = z
            else:
                ni += 1
        out["n_major"][q], out["n_minor"][q] = na, ni
    out["snaps"], out["snap_z"] = np.array(snaps), snap_z
    return out


def catalogue_voids(t, distinct=True):
    """The voids the nearest-void distance runs over: the catalogue's distinct well-resolved rows with an R_v."""
    import h5py
    with h5py.File(t["@catalogue"], "r") as f:
        v = {k: f["voids"][k][()] for k in f["voids"]}
        cell = float(f.attrs["cell_mpc"])
    r = v["r_v_cells"] * cell
    sel = v["well_resolved"].astype(bool) & np.isfinite(r) & (r > 0)
    if distinct:
        sel &= v["distinct"].astype(bool)
    sel &= r <= 0.5 * BOX
    rows = np.flatnonzero(sel)
    centre = (v["coords"][rows] + 0.5) / N * BOX
    return rows, centre, r[rows]


def nearest(pos, rows, centre, R):
    d = pos[:, None, :] - centre[None, :, :]
    d -= BOX * np.rint(d / BOX)
    x = np.sqrt((d ** 2).sum(-1)) / R[None, :]
    a = np.argmin(x, axis=1)
    return rows[a], x[np.arange(len(pos)), a]


def tidal(pos, smooth=3.0):
    """The tidal tensor's eigenvalues (descending) at the halo cells, by numpy FFTs as tidal_at forms them."""
    delta = (SIM.rho - np.float32(1.0)).astype(np.float64)
    cell = BOX / N
    k1 = 2 * np.pi * np.fft.fftfreq(N, d=cell)
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        fac = np.where(k2 > 0, -np.exp(-0.5 * k2 * smooth * smooth) / k2, 0.0)
    phi = np.fft.ifftn(np.fft.fftn(delta) * fac).real.astype(np.float32)
    P = np.fft.fftn(phi.astype(np.float64))
    c = np.minimum(N - 1, np.floor(np.mod(pos / BOX, 1.0) * N).astype(int))
    ks = (kx, ky, kz)
    Hm = np.zeros((len(pos), 3, 3))
    for a in range(3):
        for b in range(a, 3):
            g = np.fft.ifftn(-ks[a] * ks[b] * P).real
            Hm[:, a, b] = Hm[:, b, a] = g[c[:, 0], c[:, 1], c[:, 2]]
    return np.linalg.eigvalsh(Hm)[:, ::-1]


def ranks(value, mass, dex):
    out = np.full(len(value), np.nan)
    nb = np.where(mass > 0, np.floor(np.log10(np.where(mass > 0, mass, 1.0)) / dex), np.nan)
    for b in np.unique(nb[np.isfinite(nb)]):
        idx = np.flatnonzero((nb == b) & np.isfinite(value))
        idx = idx[np.lexsort((idx, value[idx]))]
        n = len(idx)
        s = 0
        while s < n:
            e = s
            while e + 1 < n and value[idx[e + 1]] == value[idx[s]]:
                e += 1
            out[idx[s:e + 1]] = (0.5 * (s + e) + 0.5) / n
            s = e + 1
    return out


def expected_major(nmaj, exposure, mass, dex):
    nb = np.where(mass > 0, np.floor(np.log10(np.where(mass > 0, mass, 1.0)) / dex), np.nan)
    out = np.full(len(nmaj), np.nan)
    for b in np.unique(nb[np.isfinite(nb)]):
        sel = (nb == b) & (exposure > 0) & (nmaj >= 0)
        if exposure[sel].sum() > 0:
            rate = nmaj[sel].sum() / exposure[sel].sum()
            w = (nb == b) & (exposure > 0)
            out[w] = rate * exposure[w]
    return out


def stats(t, idx):
    def med(a):
        v = a[idx]
        v = v[np.isfinite(v)]
        return np.median(v) if v.size else np.nan
    ex = t["merger_exposure_dz"][idx] > 0
    nm = t["n_major"][idx][ex].astype(float).sum()
    e = t["merger_exposure_dz"][idx][ex].sum()
    xp = t["expected_major"][idx][ex].sum()
    return np.array([med(t["z_form"]), med(t["gamma"]), nm / e if e > 0 else np.nan, med(t["rank_z_form"]),
                     med(t["rank_gamma"]), nm / xp if xp > 0 else np.nan])


def stacks(t, n_boot=200, seed=0, min_count=10, web=True):
    """count, stats [value, 16%, 84%] and median mass histories per (mass row, r / R_v bin) and web class."""
    mass, edges = t["halo_mass_msun"], t["mass_edges"]
    mb = np.searchsorted(edges, mass, side="right") - 1
    mb[~(mass >= edges[0])] = -1
    nmb, xe = len(edges), t["x_edges"]
    xb = np.searchsorted(xe, t["halo_x"], side="right") - 1
    xb[~(t["halo_x"] >= xe[0])] = -1
    found = t["halo_in_trees"].astype(bool)
    rng = np.random.default_rng(seed)
    nx, ns = len(xe), t["mass_history"].shape[1]
    out = dict(count_x=np.zeros((nmb + 1, nx), np.int64), stat_x=np.full((nmb + 1, nx, 6, 3), np.nan),
               mah_x=np.full((nmb + 1, nx, ns), np.nan, np.float32), count_web=np.zeros((nmb + 1, 4), np.int64),
               stat_web=np.full((nmb + 1, 4, 6, 3), np.nan), mah_web=np.full((nmb + 1, 4, ns), np.nan, np.float32),
               mah_all=np.full((nmb + 1, ns), np.nan, np.float32))

    def one(mem, dst, mah_dst):
        full = stats(t, mem)
        n = len(mem)
        draws = rng.integers(0, n, n_boot * n)
        boots = np.array([stats(t, mem[draws[b * n:(b + 1) * n]]) for b in range(n_boot)])
        for s in range(6):
            v = boots[:, s]
            v = v[np.isfinite(v)]
            lo, hi = np.percentile(v, [16, 84]) if v.size >= 2 else (np.nan, np.nan)
            dst[s] = (full[s], lo, hi)
        hist(mem, mah_dst)

    def hist(mem, dst):
        for c in range(ns):
            v = t["mass_history"][mem, c].astype(float)
            v = v[np.isfinite(v)]
            if v.size >= min_count:
                dst[c] = np.median(v)

    for row in range(nmb + 1):
        inrow = found & ((mb == row) | (row == nmb))
        for g in range(nx):
            mem = np.flatnonzero(inrow & (xb == g))
            out["count_x"][row, g] = len(mem)
            if len(mem) >= min_count:
                one(mem, out["stat_x"][row, g], out["mah_x"][row, g])
        if web:
            for g in range(4):
                mem = np.flatnonzero(inrow & (t["web_class"] == g))
                out["count_web"][row, g] = len(mem)
                if len(mem) >= min_count:
                    one(mem, out["stat_web"][row, g], out["mah_web"][row, g])
        mem = np.flatnonzero(inrow)
        if len(mem) >= min_count:
            hist(mem, out["mah_all"][row])
    return out


def centrals(source="catalogue"):
    G, S = SIM.G, SIM.S
    sel = np.flatnonzero(SIM.first[S["SubhaloGrNr"]] == np.arange(len(S["SubhaloLen"])))
    keep = sel[S["SubhaloLen"][sel] >= 100]
    mass = G["Group_M_Crit200"][S["SubhaloGrNr"][keep]].astype(np.float64) * 1e10 / H
    return keep, mass


# ---------------------------------------------------------------------------------------------------------- checks

def check_branches(t, subf, **kw):
    r = assembly_numbers(subf, **kw)
    same("in trees", t["halo_in_trees"], r["found"])
    same("branch length", t["branch_length"], r["length"])
    close("z_form", t["z_form"], r["z_form"])
    same("z_form lower limits", t["z_form_censored"], r["censored"])
    close("gamma", t["gamma"], r["gamma"])
    same("major mergers", t["n_major"], r["n_major"])
    same("minor mergers", t["n_minor"], r["n_minor"])
    close("last major merger", t["z_last_major"], r["z_last_major"])
    close("merger exposure", t["merger_exposure_dz"], r["exposure"])
    same("history snapshots", t["mah_snaps"], r["snaps"])
    close("history redshifts", t["mah_redshift"], r["snap_z"])
    close("mass histories", t["mass_history"], r["mah"], rel=2e-7)
    return r


def t_default():
    out = TMP / "default.h5"
    lamina("-o", out)
    t = read_table(out)
    assert t["@format"] == "lamina-halo-assembly-1" and t["@halos"] == "centrals" and t["@mass"] == "m200c" \
        and t["@halo_source"] == "catalogue" and t["@web"] == "tidal", (t["@halos"], t["@mass"], t["@web"])
    keep, mass = centrals()
    same("halos", t["halo_subfind"], keep)
    same("halo ids", t["halo_id"], keep)
    close("halo masses", t["halo_mass_msun"], mass, rel=1e-6)
    r = check_branches(t, keep)
    assert r["censored"].sum() > 3 and (r["n_major"] > 0).sum() > 3 and (r["n_minor"] > 0).sum() > 3, \
        (r["censored"].sum(), (r["n_major"] > 0).sum())
    # the sim's own record of the mergers (float64 before the trees' float32): the same events
    for q, s in enumerate(keep):
        own = [(sn, ratio) for sn, ratio in SIM.trees[s]["mergers"] if ratio >= 0.1 and zof(sn) <= 2.0]
        assert len(own) == r["n_major"][q] + r["n_minor"][q], (s, own, r["n_major"][q], r["n_minor"][q])
    rows, centre, R = catalogue_voids(t)
    assert int(t["@n_voids"]) == len(rows) > 3, (t["@n_voids"], len(rows))
    vrow, x = nearest(t["halo_pos_mpc"].astype(np.float64), rows, centre, R)
    same("nearest void", t["halo_void"], vrow)
    close("r / R_v", t["halo_x"], x, rel=1e-6)
    assert (x < 1).sum() > 3 and (x > 1).sum() > 3, np.sort(x)
    ev = tidal(t["halo_pos_mpc"].astype(np.float64))
    close("tidal eigenvalues", t["tidal_eigenvalues"], ev, rel=1e-4, atol=1e-6)
    web = (ev > 0).sum(axis=1)
    clear = np.all(np.abs(ev) > 1e-4, axis=1)
    same("web class", t["web_class"][clear], web[clear])
    assert len(np.unique(t["web_class"])) >= 3, np.unique(t["web_class"])
    close("rank z_form", t["rank_z_form"], ranks(t["z_form"], t["halo_mass_msun"], 0.2))
    close("rank gamma", t["rank_gamma"], ranks(t["gamma"], t["halo_mass_msun"], 0.2))
    close("expected major mergers", t["expected_major"],
          expected_major(t["n_major"], t["merger_exposure_dz"], t["halo_mass_msun"], 0.2), rel=1e-12)
    s = stacks(t)
    for k, v in s.items():
        if k.startswith("count"):
            same(k, t[k], v)
        else:
            close(k, t[k], v, rel=1e-12)
    assert np.isfinite(t["stat_x"][-1, :, 0, 0]).sum() >= 2, t["count_x"]


def t_sources():
    keep, _ = centrals()
    a = read_table(TMP / "default.h5") if (TMP / "default.h5").is_file() else None
    if a is None:
        lamina("-o", TMP / "default.h5")
        a = read_table(TMP / "default.h5")
    out = TMP / "trees.h5"
    lamina("-o", out, "--halo-source", "trees")
    t = read_table(out)
    assert t["@halo_source"] == "trees", t["@halo_source"]
    for k in ("halo_subfind", "z_form", "gamma", "n_major", "n_minor", "halo_x", "web_class", "stat_x"):
        close(k, t[k], a[k], rel=1e-12) if np.asarray(t[k]).dtype.kind == "f" else same(k, t[k], a[k])
    out = TMP / "groups.h5"
    lamina("-o", out, "--halos", "groups")
    g = read_table(out)
    G = SIM.G
    gk = np.flatnonzero(G["GroupLen"] >= 100)
    same("groups", g["halo_id"], gk)
    same("their centrals", g["halo_subfind"], G["GroupFirstSub"][gk])
    check_branches(g, G["GroupFirstSub"][gk])


def t_options():
    keep, _ = centrals()
    out = TMP / "opts.h5"
    lamina("-o", out, "--formation-fraction", "0.3", "--accretion-dlna", "0.2", "--major-ratio", "0.3",
           "--minor-ratio", "0.05", "--merger-z", "1.0", "--rank-dex", "0.5", "--x-edges", "0", "1", "2",
           "--n-boot", "50", "--seed", "3", "--min-count", "4")
    t = read_table(out)
    check_branches(t, keep, ff=0.3, dlna=0.2, major=0.3, minor=0.05, merger_z=1.0)
    close("rank z_form", t["rank_z_form"], ranks(t["z_form"], t["halo_mass_msun"], 0.5))
    s = stacks(t, n_boot=50, seed=3, min_count=4)
    for k, v in s.items():
        if k.startswith("count"):
            same(k, t[k], v)
        else:
            close(k, t[k], v, rel=1e-12)
    out = TMP / "caustic.h5"
    lamina("-o", out, "--web", "caustic")
    t = read_table(out)
    c = np.minimum(N - 1, np.floor(np.mod(t["halo_pos_mpc"].astype(np.float64) / BOX, 1.0) * N).astype(int))
    bits = SIM.cls[c[:, 0], c[:, 1], c[:, 2]].astype(np.int64)
    k = np.zeros(len(bits), np.int64)
    for j in (1, 2, 3):
        k[(bits & (1 << (2 + j))) != 0] = j
    same("caustic web class", t["web_class"], k)
    assert "tidal_eigenvalues" not in t
    out = TMP / "noweb.h5"
    lamina("-o", out, "--web", "none")
    t = read_table(out)
    assert "stat_web" not in t and np.all(t["web_class"] == -1)


def t_refusals():
    for args, words in ((("--web", "x"), "--web"), (("--formation-fraction", "1.5"), "--formation-fraction"),
                        (("--minor-ratio", "0.5"), "--minor-ratio"), (("--x-edges", "1", "0"), "--x-edges"),
                        (("--halos", "subhalos", "--mass", "m200c"), "subhalos"),
                        (("--merger-z", "0.3"), "--merger-z")):
        p = lamina("-o", TMP / "x.h5", *args, check_rc=False)
        assert p.returncode != 0 and words in p.stderr, (args, p.returncode, p.stderr[-300:])
    p = subprocess.run([str(LAMINA), "halo-assembly", str(SNAPDIR)], capture_output=True, text=True)
    assert p.returncode == 2 and "-o" in p.stderr


def t_plot():
    import plot_halo_assembly as P
    t_path = TMP / "default.h5"
    if not t_path.is_file():
        lamina("-o", t_path)
    figs = TMP / "figs"
    P.draw(P.lamina.read_table(t_path), figs / "assembly", "test")
    pngs = sorted(p.name for p in figs.glob("*.png"))
    assert len(pngs) >= 3, pngs


check("defaults: halos, branches, mergers, nearest voids, tidal web, ranks, stacks with bands, mass histories", t_default)
check("halos from the trees and groups through their centrals", t_sources)
check("options: fractions, steps, ratios, merger redshift, bins, bootstrap, caustic and no web", t_options)
check("bad arguments refused", t_refusals)
check("plot_halo_assembly.py draws the table", t_plot)
raise SystemExit(summary())
