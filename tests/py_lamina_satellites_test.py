#!/usr/bin/env python3
"""Tests for ./lamina satellites (src/analysis/tool_satellites.cc) on the designed orbits of tests/_satellite_sim.py,
against Python's own numbers from the tree files:
  * the hosts (FoF centrals with an M200 of --host-min-particles) and their satellites: FoF members, and distinct
    halos less massive than a host within --x-max of its R200 (the nearest in units of R200), the particle cut on the
    peak or today's mass;
  * per satellite its orbit beside the host's main branch (minimum image, physical relative velocity with the Hubble
    flow, the host's R200 only where it is its group's central): first infall (interpolated, censored), pericentres
    and the first apocentre (parabolic vertices), the class today, mass loss, pre-processing, the infall mass ratio,
    circularity, energy radius and the merging time of Boylan-Kolchin et al. (2008); the merged satellites (secondary
    progenitors) with their measured merging times; the infall directions against the tidal axes (numpy FFTs);
  * the stacks per host-mass bin with their bootstrap bands over hosts (numpy's Generator draws), the histograms, the
    phase-space diagram and the example orbits;
  * the design: each case's class, infall time, pericentres, censoring and pre-processing as built;
  * raw tree chunks against a merged h-free file, the options and refusals; plot_satellites.py drawing the table.
Usage:  python3 tests/py_lamina_satellites_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_satellites_", paths=("python", "python/plot", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")

import _satellite_sim as ss   # noqa: E402

SIM = ss.Sim(TMP / "data")
SIM_C = ss.Sim(TMP / "data_c", layout="combined", web=False)
SNAP = ss.SNAP
KG, KGYR = 4.30091727e-9, 977.792221


def snapdir(sim):
    return sim.sim / f"snapdir_{SNAP:03d}"


def lamina(*args, sim=SIM, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), "satellites", str(snapdir(sim)), *map(str, args)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina satellites failed ({p.returncode}): {p.stderr.strip()[-800:]}"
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

def load_trees(sim):
    """The tree columns per chunk as lamina reads them (a merged file's floats times divided_by_h, in float64)."""
    import h5py
    td = sim.sim / "Merger Trees"
    files = [td / "combined_tree_extended.hdf5"] if (td / "combined_tree_extended.hdf5").is_file() else \
        sorted(td.glob("tree_extended.*.hdf5"), key=lambda p: int(p.stem.split(".")[1]))
    chunks = []
    for fp in files:
        with h5py.File(fp, "r") as f:
            c = {}
            for k in f:
                v = f[k][()]
                if v.dtype.kind == "f":
                    v = v.astype(np.float64) * (float(f[k].attrs["divided_by_h"]) if "divided_by_h" in f[k].attrs else 1.0)
                else:
                    v = v.astype(np.int64)
                c[k] = v
            chunks.append(c)
    return chunks


def f32(x):
    return np.float64(np.float32(x))


class Ref:
    """Python's copy of lamina satellites."""

    def __init__(self, sim, radius="m200m", select="peak", host_min=1000, min_p=100, x_max=3.0, merged=True,
                 web=True, web_smooth=3.0, x_edges=(0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3),
                 t_edges=(0, 1, 2, 3, 4, 6, 8, 10, 14), mu_edges=(0.003, 0.01, 0.03, 0.1, 0.3, 1), splash_mu=0.03,
                 mass_edges=None, n_boot=200, seed=0, min_count=10, n_examples=8):
        self.sim = sim
        self.chunks = load_trees(sim)
        h = ss.H
        self.to_mpc, self.to_msun = 1.0 / h / 1000.0, 1e10 / h
        self.box = ss.BOX * 1000.0 * ss.H / h / 1000.0
        z = sim.z
        self.a = 1.0 / (1.0 + z)
        self.t = np.array([ss.age(a) for a in self.a])
        zz = 1.0 / self.a - 1.0
        self.hub = 100.0 * h * np.sqrt(ss.OM * (1 + zz) ** 3 + (1 - ss.OM - ss.OL) * (1 + zz) ** 2 + ss.OL)
        self.t_snap = self.t[SNAP]
        mcol = "Group_M_Mean200" if radius == "m200m" else "Group_M_Crit200"
        rcol = "Group_R_Mean200" if radius == "m200m" else "Group_R_Crit200"
        self.mcol, self.rcol = mcol, rcol
        # the subhalos at the snapshot, chunk and row order
        at = [(ci, r) for ci, c in enumerate(self.chunks) for r in np.flatnonzero(c["SnapNum"] == SNAP)]
        col = lambda name: np.array([self.chunks[ci][name][r] for ci, r in at])
        sid, subf, first, mass, ln = col("SubhaloID"), col("SubfindID"), col("FirstSubhaloInFOFGroupID"), \
            col("SubhaloMass"), col("SubhaloLen")
        pos, m200, r200 = col("SubhaloPos"), col(mcol), col(rcol)
        mp_raw = mass[ln > 0].sum() / ln[ln > 0].sum()
        self.mp = mp_raw * self.to_msun
        hosts = [i for i in range(len(at)) if sid[i] == first[i] and r200[i] > 0 and m200[i] >= host_min * mp_raw]
        host_of = {int(sid[i]): k for k, i in enumerate(hosts)}
        nh = len(hosts)
        hpos = np.mod(pos[hosts] * self.to_mpc, self.box)
        hmass, hrad = m200[hosts] * self.to_msun, r200[hosts] * self.to_mpc
        cand = []
        for i in range(len(at)):
            if sid[i] != first[i]:
                if int(first[i]) in host_of:
                    cand.append((i, host_of[int(first[i])], 1))
                continue
            m_own = (m200[i] if m200[i] > 0 else mass[i]) * self.to_msun
            p = np.mod(pos[i] * self.to_mpc, self.box)
            d = hpos - p
            d -= self.box * np.rint(d / self.box)
            dist = np.sqrt((d ** 2).sum(1))
            best, bh = x_max, -1
            for k in range(nh):
                if hosts[k] == i or not hmass[k] > m_own or not dist[k] < x_max * hrad.max():
                    continue
                x = dist[k] / hrad[k]
                if x < best:
                    best, bh = x, k
            if bh >= 0:
                cand.append((i, bh, 0))
        # the branches
        self.raw = {}
        for ci, c in enumerate(self.chunks):
            for r, v in enumerate(c["SubhaloIDRaw"]):
                self.raw.setdefault(int(v), (ci, r))
        min_mass = min_p * mp_raw
        htrack = []
        merged_list = []
        for k in range(nh):
            ci, r = self.raw[SNAP * 10 ** 12 + int(subf[hosts[k]])]
            htrack.append(self.track(ci, r))
        # merged satellites: in chunk order, hosts in index order within a chunk, then along the main branch
        if merged:
            hk = sorted(range(nh), key=lambda k: (self.raw[SNAP * 10 ** 12 + int(subf[hosts[k]])][0], k))
            for k in hk:
                ci, row = self.raw[SNAP * 10 ** 12 + int(subf[hosts[k]])]
                c = self.chunks[ci]
                sidc, fp, npg = c["SubhaloID"], c["FirstProgenitorID"], c["NextProgenitorID"]
                r = row
                while fp[r] != -1:
                    pr = r + (fp[r] - sidc[r])
                    s = npg[pr]
                    while s != -1:
                        srow = r + (s - sidc[r])
                        if self.peak(ci, srow) >= min_mass:
                            merged_list.append((k, int(c["SnapNum"][r]), self.track(ci, srow)))
                        s = npg[srow]
                    r = pr
        sats = []
        for (i, k, member) in cand:
            ci, r = self.raw[SNAP * 10 ** 12 + int(subf[i])]
            keep = self.peak(ci, r) >= min_mass if select == "peak" else self.chunks[ci]["SubhaloMass"][r] >= min_mass
            if keep:
                sats.append((i, k, member, self.track(ci, r)))
        self.nh, self.hosts_subf, self.hmass, self.hrad, self.hpos = nh, subf[hosts], hmass, hrad, hpos
        self.cand_n = len(cand)
        self.host_at = []
        for tr in htrack:
            at_ = {}
            for j, p in enumerate(tr):
                at_.setdefault(p["snap"], j)
            self.host_at.append(at_)
        self.htrack = htrack
        # orbits
        self.S = [dict(subf=int(subf[i]), host=k, member=member, **self.orbit(tr, k)) for (i, k, member, tr) in sats]
        self.M = []
        for (k, smerge, tr) in merged_list:
            o = self.orbit(tr, k)
            o.update(host=k, sid=tr[0]["sid"], snap_last=tr[0]["snap"], snap_merge=smerge, t_merge=self.t[smerge],
                     tau_meas=self.t[smerge] - o["t_inf"])
            self.M.append(o)
        for o in self.S + self.M:
            o["pred"] = int(np.isfinite(o["tau_bk"]) and o["t_inf"] + o["tau_bk"] <= self.t_snap)
        # web
        self.web = web
        self.evec = None
        if web:
            self.evec = self.tidal_vectors(hpos, web_smooth)
        for o in self.S + self.M:
            o["c1"] = o["c3"] = np.nan
            if web and np.isfinite(o["dir"][0]):
                o["c1"] = abs(np.dot(o["dir"], self.evec[o["host"]][0]))
                o["c3"] = abs(np.dot(o["dir"], self.evec[o["host"]][2]))
        self.params = dict(x_edges=np.array(x_edges, float), t_edges=np.array(t_edges, float),
                           mu_edges=np.array(mu_edges, float), splash_mu=splash_mu)
        self.mass_edges = np.array(mass_edges if mass_edges else [f * host_min * self.mp for f in (1, 10, 100)], float)
        self.n_boot, self.seed, self.min_count, self.n_examples, self.x_max = n_boot, seed, min_count, n_examples, x_max

    # ---- trees
    def peak(self, ci, r):
        c = self.chunks[ci]
        m = c["SubhaloMass"][r]
        while c["FirstProgenitorID"][r] != -1:
            r = r + (c["FirstProgenitorID"][r] - c["SubhaloID"][r])
            m = max(m, c["SubhaloMass"][r])
        return m

    def track(self, ci, r):
        c = self.chunks[ci]
        out = []
        while True:
            central = c["FirstSubhaloInFOFGroupID"][r] == c["SubhaloID"][r] and c[self.mcol][r] > 0 and c[self.rcol][r] > 0
            out.append(dict(snap=int(c["SnapNum"][r]), sid=int(c["SubhaloID"][r]),
                            first=int(c["FirstSubhaloInFOFGroupID"][r]), pos=c["SubhaloPos"][r].copy(),
                            vel=np.float32(c["SubhaloVel"][r]).astype(np.float64), mass=f32(c["SubhaloMass"][r]),
                            vmax=f32(c["SubhaloVmax"][r]), m200=f32(c[self.mcol][r]) if central else np.nan,
                            r200=f32(c[self.rcol][r]) if central else np.nan))
            if c["FirstProgenitorID"][r] == -1:
                return out
            r = r + (c["FirstProgenitorID"][r] - c["SubhaloID"][r])

    # ---- one orbit
    @staticmethod
    def vertex(t, r):
        d0, d1, d2 = (t[0] - t[1]) * (t[0] - t[2]), (t[1] - t[0]) * (t[1] - t[2]), (t[2] - t[0]) * (t[2] - t[1])
        A = r[0] / d0 + r[1] / d1 + r[2] / d2
        B = -(r[0] * (t[1] + t[2]) / d0 + r[1] * (t[0] + t[2]) / d1 + r[2] * (t[0] + t[1]) / d2)
        tv = -B / (2 * A) if A != 0 else t[1]
        tv = min(max(tv, t[0]), t[2])
        rv = r[0] * (tv - t[1]) * (tv - t[2]) / d0 + r[1] * (tv - t[0]) * (tv - t[2]) / d1 + \
            r[2] * (tv - t[0]) * (tv - t[1]) / d2
        return tv, rv

    def orbit(self, tr, k, want_x=False):
        nan = np.nan
        o = dict(n_points=0, ever=0, cens=0, cls=-1, pre=-1, n_peri=0, x_now=nan, vr_now=nan, r_now=nan, t_inf=nan,
                 z_inf=nan, t_peri1=nan, x_peri1=nan, t_apo1=nan, x_apo1=nan, mu=nan, m_sat_inf=nan, m_host_inf=nan,
                 eta=nan, xc=nan, tau_dyn=nan, tau_bk=nan, dir=np.full(3, nan))
        o["m_now"] = tr[0]["mass"] * self.to_msun
        o["vmax_now"] = tr[0]["vmax"]
        o["m_peak"] = max(p["mass"] for p in tr) * self.to_msun
        vm = [p["vmax"] for p in tr if np.isfinite(p["vmax"])]
        o["vmax_peak"] = max(vm) if vm else nan
        H, at = self.htrack[k], self.host_at[k]
        q = []
        for p in reversed(tr):
            s = p["snap"]
            if s not in at:
                continue
            hp = H[at[s]]
            a = self.a[s]
            dx = (p["pos"] - hp["pos"]) * self.to_mpc
            dx -= self.box * np.rint(dx / self.box)
            rc = np.sqrt((dx * dx).sum())
            Rc = hp["r200"] * self.to_mpc
            Rp = a * Rc if Rc > 0 else nan
            x = rc / Rc if Rc > 0 else nan
            v = p["vel"] - hp["vel"] + self.hub[s] * a * dx
            vr = (v * dx).sum() / rc if rc > 0 else 0.0
            Mh = hp["m200"] * self.to_msun
            V = np.sqrt(KG * Mh / Rp) if (Mh > 0 and Rp > 0) else nan
            q.append(dict(snap=s, t=self.t[s], a=a, dx=dx, rc=rc, rp=a * rc, Rp=Rp, x=x, v=v, vr=vr, V=V, Mh=Mh,
                          msat=p["mass"] * self.to_msun, sfirst=p["first"], ssid=p["sid"], hfirst=hp["first"]))
        if want_x:
            return [(e["snap"], e["x"]) for e in q]
        K = len(q)
        o["n_points"] = K
        if K == 0:
            return o
        first_in, p = -1, -1
        for kk in range(K):
            if not np.isfinite(q[kk]["x"]):
                continue
            if q[kk]["x"] <= 1:
                o["ever"] = 1
            if p < 0:
                if q[kk]["x"] <= 1:
                    o["cens"], first_in = 1, kk
                    break
                p = kk
                continue
            if q[p]["x"] > 1 and q[kk]["x"] <= 1:
                first_in = kk
                break
            p = kk
        if any(np.isfinite(e["x"]) and e["x"] <= 1 for e in q):
            o["ever"] = 1
        lerp = lambda u, v, w: u + w * (v - u)
        if first_in >= 0 and not o["cens"]:
            A, B = q[p], q[first_in]
            w = (A["x"] - 1) / (A["x"] - B["x"])
            o["t_inf"] = lerp(A["t"], B["t"], w)
            o["z_inf"] = 1 / lerp(A["a"], B["a"], w) - 1
            r = lerp(A["a"] * A["dx"], B["a"] * B["dx"], w)
            v = lerp(A["v"], B["v"], w)
            rn = np.sqrt((r * r).sum())
            vv = (v * v).sum()
            if rn > 0:
                o["dir"] = r / rn
            V, R = lerp(A["V"], B["V"], w), lerp(A["Rp"], B["Rp"], w)
            o["m_host_inf"] = lerp(A["Mh"], B["Mh"], w)
            ms = max(e["msat"] for e in q[:p + 1])
            o["m_sat_inf"] = ms if ms > 0 else nan
            if o["m_host_inf"] > 0 and ms > 0:
                o["mu"] = ms / o["m_host_inf"]
            if V > 0 and R > 0 and rn > 0:
                o["xc"] = rn / R * np.exp(vv / (2 * V * V) - 0.5)
                j = np.sqrt((np.cross(r, v) ** 2).sum())
                o["eta"] = min(1.0, j / (o["xc"] * R * V))
                o["tau_dyn"] = R / V * KGYR
                if o["mu"] > 0:
                    qm = 1 / o["mu"]
                    o["tau_bk"] = o["tau_dyn"] * 0.216 * qm ** 1.3 / np.log1p(qm) * np.exp(1.9 * o["eta"]) * o["xc"]
            o["pre"] = int(any(e["sfirst"] != e["ssid"] and e["sfirst"] != e["hfirst"] for e in q[:p + 1]))

        def radius_at(kk, tv):
            j = kk - 1 if tv <= q[kk]["t"] else kk + 1
            w = (tv - q[kk]["t"]) / (q[j]["t"] - q[kk]["t"])
            return lerp(q[kk]["Rp"], q[j]["Rp"], w)
        k1 = -1
        if first_in >= 0:
            for kk in range(max(1, first_in), K - 1):
                if not (np.isfinite(q[kk]["x"]) and q[kk]["x"] < 1):
                    continue
                if not (q[kk]["rp"] < q[kk - 1]["rp"] and q[kk]["rp"] <= q[kk + 1]["rp"]):
                    continue
                tv, rv = self.vertex([q[kk + d]["t"] for d in (-1, 0, 1)], [q[kk + d]["rp"] for d in (-1, 0, 1)])
                rv = max(rv, 0.0)
                o["n_peri"] += 1
                if k1 < 0:
                    k1 = kk
                    o["t_peri1"], o["x_peri1"] = tv, rv / radius_at(kk, tv)
            if k1 >= 0:
                for kk in range(k1 + 1, K - 1):
                    if not (q[kk]["rp"] > q[kk - 1]["rp"] and q[kk]["rp"] >= q[kk + 1]["rp"]):
                        continue
                    tv, rv = self.vertex([q[kk + d]["t"] for d in (-1, 0, 1)], [q[kk + d]["rp"] for d in (-1, 0, 1)])
                    o["t_apo1"], o["x_apo1"] = tv, rv / radius_at(kk, tv)
                    break
        L = q[-1]
        o["x_now"], o["r_now"] = L["x"], L["rp"]
        o["vr_now"] = L["vr"] / L["V"] if L["V"] > 0 else nan
        if not o["ever"]:
            o["cls"] = 0
        elif np.isfinite(L["x"]) and L["x"] <= 1:
            o["cls"] = 2 if o["n_peri"] >= 1 else 1
        else:
            o["cls"] = 3
        return o

    def tidal_vectors(self, pos, smooth):
        """The tidal tensor's eigenvectors (e_1 first: the largest eigenvalue) at the host cells, numpy FFTs."""
        N, BOX = ss.N, self.box
        delta = (self.sim.rho - np.float32(1.0)).astype(np.float64)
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
        w, v = np.linalg.eigh(Hm)
        return np.stack([v[:, :, 2], v[:, :, 1], v[:, :, 0]], axis=1)   # (n, axis, component), e_1 .. e_3

    # ---- the stacks
    def row_stats(self, Si, Mi):
        P = self.params
        xe, te, me = P["x_edges"], P["t_edges"], P["mu_edges"]
        nx, nt, nmu = len(xe) - 1, len(te) - 1, len(me) - 1

        def bin_of(e, x):
            if not np.isfinite(x) or x < e[0] or x > e[-1]:
                return -1
            return min(int(np.searchsorted(e, x, side="right")) - 1, len(e) - 2)
        n_x, n_ever, n_peri = np.zeros(nx), np.zeros(nx), np.zeros(nx)
        ml, vl, taus = [[] for _ in range(nt)], [[] for _ in range(nt)], [[] for _ in range(nmu)]
        n_mu, n_mg, n_pr = np.zeros(nmu), np.zeros(nmu), np.zeros(nmu)
        xp, apo, ts, c1, c3 = [], [], [[], [], []], [], []
        n_pre = n_known = 0
        for i in Si:
            o = self.S[i]
            b = bin_of(xe, o["x_now"])
            if b >= 0:
                n_x[b] += 1
                n_ever[b] += o["ever"]
                n_peri[b] += o["n_peri"] >= 1
            tsn = self.t_snap - o["t_inf"]
            b = bin_of(te, tsn)
            if b >= 0:
                mr = o["m_now"] / o["m_peak"] if o["m_peak"] > 0 else np.nan
                vr = o["vmax_now"] / o["vmax_peak"] if o["vmax_peak"] > 0 else np.nan
                if np.isfinite(mr):
                    ml[b].append(mr)
                if np.isfinite(vr):
                    vl[b].append(vr)
            if np.isfinite(o["x_peri1"]):
                xp.append(o["x_peri1"])
            if np.isfinite(o["x_apo1"]) and o["mu"] < P["splash_mu"]:
                apo.append(o["x_apo1"])
            if np.isfinite(o["t_inf"]) and np.isfinite(o["tau_bk"]):
                b = bin_of(me, o["mu"])
                if b >= 0:
                    n_mu[b] += 1
                    n_pr[b] += o["pred"]
            if o["cls"] >= 1 and np.isfinite(tsn):
                ts[o["cls"] - 1].append(tsn)
            if o["pre"] >= 0:
                n_known += 1
                n_pre += o["pre"]
            if np.isfinite(o["c1"]):
                c1.append(o["c1"])
            if np.isfinite(o["c3"]):
                c3.append(o["c3"])
        for i in Mi:
            o = self.M[i]
            if np.isfinite(o["x_apo1"]) and o["mu"] < P["splash_mu"]:
                apo.append(o["x_apo1"])
            if np.isfinite(o["t_inf"]) and np.isfinite(o["tau_bk"]):
                b = bin_of(me, o["mu"])
                if b >= 0:
                    n_mu[b] += 1
                    n_mg[b] += 1
                    n_pr[b] += o["pred"]
                    if o["tau_meas"] > 0:
                        taus[b].append(np.log10(o["tau_meas"] / o["tau_bk"]))
            if np.isfinite(o["c1"]):
                c1.append(o["c1"])
            if np.isfinite(o["c3"]):
                c3.append(o["c3"])
        med = lambda v: float(np.median(v)) if len(v) else np.nan
        val, cnt = [], []
        with np.errstate(invalid="ignore", divide="ignore"):
            val += list(np.where(n_x > 0, n_ever / np.where(n_x > 0, n_x, 1), np.nan))
            val += list(np.where(n_x > 0, n_peri / np.where(n_x > 0, n_x, 1), np.nan))
        cnt += list(n_x) + list(n_x)
        val += [med(v) for v in ml] + [med(v) for v in vl]
        cnt += [len(v) for v in ml] + [len(v) for v in vl]
        val.append(med(xp))
        cnt.append(len(xp))
        val += list(np.percentile(apo, [50, 75, 87])) if apo else [np.nan] * 3
        cnt += [len(apo)] * 3
        val += [n_mg[b] / n_mu[b] if n_mu[b] > 0 else np.nan for b in range(nmu)]
        val += [n_pr[b] / n_mu[b] if n_mu[b] > 0 else np.nan for b in range(nmu)]
        cnt += list(n_mu) + list(n_mu)
        val += [med(v) for v in taus]
        cnt += [len(v) for v in taus]
        val += [med(v) for v in ts]
        cnt += [len(v) for v in ts]
        val.append(n_pre / n_known if n_known else np.nan)
        cnt.append(n_known)
        val += [med(c1), med(c3)]
        cnt += [len(c1), len(c3)]
        return np.array(val, float), np.array(cnt, float)

    def stacks(self):
        me = self.mass_edges
        nmb = len(me)
        NM = nmb + 1
        hbin = np.array([int(np.searchsorted(me, m, side="right")) - 1 if m >= me[0] else -1 for m in self.hmass])
        host_sats = [[i for i, o in enumerate(self.S) if o["host"] == k] for k in range(self.nh)]
        host_mrg = [[i for i, o in enumerate(self.M) if o["host"] == k] for k in range(self.nh)]
        rng = np.random.default_rng(self.seed)
        out = dict(hbin=hbin, count_hosts=[], count_sats=[], count_merged=[], count_class=[], count_n_peri=[],
                   stat=[], stat_n=[], hist_x_peri1=[], hist_cos=[], ps_count=[], ps_t=[])
        xe = self.x_max
        for row in range(NM):
            hs = [k for k in range(self.nh) if row == nmb or hbin[k] == row]
            S = [i for k in hs for i in host_sats[k]]
            M = [i for k in hs for i in host_mrg[k]]
            out["count_hosts"].append(len(hs))
            out["count_sats"].append(len(S))
            out["count_merged"].append(len(M))
            cc = np.zeros(4, int)
            cp = np.zeros(7, int)
            for i in S:
                cc[self.S[i]["cls"]] += 1
                cp[min(self.S[i]["n_peri"], 6)] += 1
            out["count_class"].append(cc)
            out["count_n_peri"].append(cp)
            full, fc = self.row_stats(S, M)
            if not hs:                                  # no host: nothing drawn, every statistic NaN
                out["stat"].append(np.full((len(full), 3), np.nan))
                out["stat_n"].append(np.zeros(len(full)))
                out["hist_x_peri1"].append(np.full(20, np.nan))
                out["hist_cos"].append(np.full((2, 10), np.nan))
                out["ps_count"].append(np.zeros((4, 30, 30), int))
                out["ps_t"].append(np.full((30, 30), np.nan))
                continue
            draws = rng.integers(0, len(hs), size=self.n_boot * len(hs))
            boots = []
            for b in range(self.n_boot):
                pick = [hs[d] for d in draws[b * len(hs):(b + 1) * len(hs)]]
                boots.append(self.row_stats([i for k in pick for i in host_sats[k]], [i for k in pick for i in host_mrg[k]])[0])
            boots = np.array(boots)
            st = np.full((len(full), 3), np.nan)
            for j in range(len(full)):
                if fc[j] < self.min_count:
                    continue
                v = boots[:, j][np.isfinite(boots[:, j])]
                lo, hi = (np.percentile(v, [16, 84]) if len(v) >= 2 else (np.nan, np.nan))
                st[j] = (full[j], lo, hi)
            out["stat"].append(st)
            out["stat_n"].append(fc)

            def hist(v, e):
                v = np.array(v, float)
                v = v[np.isfinite(v)]
                h = np.histogram(v[(v >= e[0]) & (v <= e[-1])], bins=e)[0].astype(float)
                return h / (len(v) * np.diff(e)) if len(v) else h
            pe, ce = np.linspace(0, 1, 21), np.linspace(0, 1, 11)
            out["hist_x_peri1"].append(hist([self.S[i]["x_peri1"] for i in S], pe))
            out["hist_cos"].append([hist([self.S[i]["c1"] for i in S] + [self.M[i]["c1"] for i in M], ce),
                                    hist([self.S[i]["c3"] for i in S] + [self.M[i]["c3"] for i in M], ce)])
            pc = np.zeros((4, 30, 30), int)
            cells = [[] for _ in range(900)]
            for i in S:
                o = self.S[i]
                x, vr = o["x_now"], o["vr_now"]
                if not (np.isfinite(x) and np.isfinite(vr)) or x < 0 or x >= xe or vr < -3 or vr >= 3:
                    continue
                ix, iv = min(29, int(x / xe * 30)), min(29, int((vr + 3) / 6 * 30))
                pc[o["cls"], ix, iv] += 1
                tsn = self.t_snap - o["t_inf"]
                if np.isfinite(tsn):
                    cells[ix * 30 + iv].append(tsn)
            out["ps_count"].append(pc)
            out["ps_t"].append(np.array([np.median(c) if len(c) >= 3 else np.nan for c in cells]).reshape(30, 30))
        return out


def check_against(t, ref, stacks=True):
    """Every per-host, per-satellite and per-merger column, and the stacks."""
    assert int(t["@n_hosts"]) == ref.nh and int(t["@n_candidates"]) == ref.cand_n, (t["@n_hosts"], t["@n_candidates"])
    same("host subfind", t["host_subfind"], ref.hosts_subf)
    close("host mass", t["host_mass_msun"], ref.hmass, 1e-12)
    close("host R200", t["host_r200_mpc"], ref.hrad, 1e-12)
    S, M = ref.S, ref.M
    assert len(t["sat_subfind"]) == len(S) and len(t["mrg_host"]) == len(M), (len(t["sat_subfind"]), len(S),
                                                                              len(t["mrg_host"]), len(M))
    same("sat subfind", t["sat_subfind"], [o["subf"] for o in S])
    same("sat host", t["sat_host"], [o["host"] for o in S])
    same("sat member", t["sat_member"], [o["member"] for o in S])
    for key, col in (("n_points", "n_points"), ("cls", "class"), ("ever", "ever_inside"), ("cens", "censored"),
                     ("n_peri", "n_peri"), ("pre", "preprocessed"), ("pred", "merged_predicted")):
        same(f"sat {col}", t[f"sat_{col}"], [o[key] for o in S])
    for key, col in (("x_now", "x"), ("vr_now", "vr"), ("r_now", "r_mpc"), ("m_now", "mass_msun"),
                     ("m_peak", "peak_mass_msun"), ("z_inf", "z_infall"), ("t_inf", "t_infall_gyr"),
                     ("t_peri1", "t_peri1_gyr"), ("x_peri1", "x_peri1"), ("t_apo1", "t_apo1_gyr"),
                     ("x_apo1", "x_apo1"), ("mu", "mu_infall"), ("m_sat_inf", "mass_infall_msun"),
                     ("m_host_inf", "host_mass_infall_msun"), ("eta", "eta"), ("xc", "xc"),
                     ("tau_dyn", "tau_dyn_gyr"), ("tau_bk", "tau_bk08_gyr"), ("c1", "cos_e1"), ("c3", "cos_e3")):
        if col.startswith("cos"):            # the tidal tensor's FFTs: as close as lamina halo-assembly's suite has them
            close(f"sat {col}", t[f"sat_{col}"], [o[key] for o in S], 1e-4, 1e-5)
        else:
            close(f"sat {col}", t[f"sat_{col}"], [o[key] for o in S], 1e-9)
    close("sat t since infall", t["sat_t_since_infall_gyr"], [ref.t_snap - o["t_inf"] for o in S], 1e-9, 1e-12)
    close("sat infall dir", t["sat_infall_dir"], [o["dir"] for o in S], 1e-9, 1e-12)
    close("sat mass ratio", t["sat_mass_ratio"], [o["m_now"] / o["m_peak"] for o in S], 1e-12)
    close("sat vmax ratio", t["sat_vmax_ratio"], [o["vmax_now"] / o["vmax_peak"] for o in S], 1e-12)
    same("mrg host", t["mrg_host"], [o["host"] for o in M])
    same("mrg id", t["mrg_subhalo_id"], [o["sid"] for o in M])
    same("mrg snaps", np.stack([t["mrg_snap_last"], t["mrg_snap_merge"]]), np.array([[o["snap_last"] for o in M],
                                                                                    [o["snap_merge"] for o in M]]))
    for key, col in (("cens", "censored"), ("ever", "ever_inside"), ("n_peri", "n_peri"), ("pre", "preprocessed"),
                     ("pred", "merged_predicted")):
        same(f"mrg {col}", t[f"mrg_{col}"], [o[key] for o in M])
    for key, col in (("t_inf", "t_infall_gyr"), ("t_merge", "t_merge_gyr"), ("tau_meas", "tau_merge_gyr"),
                     ("x_peri1", "x_peri1"), ("x_apo1", "x_apo1"), ("mu", "mu_infall"), ("eta", "eta"),
                     ("xc", "xc"), ("tau_bk", "tau_bk08_gyr"), ("m_peak", "peak_mass_msun")):
        close(f"mrg {col}", t[f"mrg_{col}"], [o[key] for o in M], 1e-9, 1e-12)
    close("mrg cos e1", t["mrg_cos_e1"], [o["c1"] for o in M], 1e-4, 1e-5)
    close("mrg cos e3", t["mrg_cos_e3"], [o["c3"] for o in M], 1e-4, 1e-5)
    if not stacks:
        return
    # the stacks from lamina's own cosines (an FFT's last digits could move one across a bin edge)
    for i, o in enumerate(S):
        o["c1"], o["c3"] = float(t["sat_cos_e1"][i]), float(t["sat_cos_e3"][i])
    for i, o in enumerate(M):
        o["c1"], o["c3"] = float(t["mrg_cos_e1"][i]), float(t["mrg_cos_e3"][i])
    st = ref.stacks()
    close("mass edges", t["mass_edges"], ref.mass_edges, 1e-12)
    same("host bins", t["host_mass_bin"], st["hbin"])
    for k in ("count_hosts", "count_satellites", "count_merged", "count_class", "count_n_peri"):
        same(k, t[k], np.array(st[k.replace("satellites", "sats")]))
    close("stat", t["stat"], np.array(st["stat"]), 1e-9, 1e-12)
    close("stat n", t["stat_n"], np.array(st["stat_n"]), 0)
    close("hist x_peri1", t["hist_x_peri1"], np.array(st["hist_x_peri1"]), 1e-9)
    close("hist cos", t["hist_cos_infall"], np.array(st["hist_cos"]), 1e-9)
    same("phase-space counts", t["ps_count"], np.array(st["ps_count"]))
    close("phase-space t", t["ps_t_since_infall"], np.array(st["ps_t"]), 1e-9)


# ------------------------------------------------------------------------------------------------------- the checks

REF = None


def ref_default():
    global REF
    if REF is None:
        REF = Ref(SIM)
    return REF


def t_default():
    out = TMP / "default.h5"
    lamina("-o", out)
    t = read_table(out)
    assert t["@format"] == "lamina-satellites-1" and t["@radius"] == "m200m" and t["@web"] == "tidal", \
        (t["@format"], t["@radius"], t["@web"])
    r = ref_default()
    check_against(t, r)
    # the example orbits: the most massive host's heaviest satellites, x on every snapshot of their orbit
    ex = int(t["@example_host"])
    assert ex == int(np.argmax(np.where([any(o["host"] == k for o in r.S) for k in range(r.nh)], r.hmass, -1)))
    mine = sorted([i for i, o in enumerate(r.S) if o["host"] == ex and o["n_points"] >= 3],
                  key=lambda i: -r.S[i]["m_peak"])[:8]
    same("example satellites", t["example_sat"], mine)
    xs_ref = []
    for i in mine:
        o = r.S[i]
        ci, row = r.raw[SNAP * 10 ** 12 + o["subf"]]
        x = np.full(len(t["snaps"]), np.nan)
        for s, xv in r.orbit(r.track(ci, row), ex, want_x=True):
            x[list(t["snaps"]).index(s)] = xv
        xs_ref.append(x)
    close("example x", t["example_x"], np.array(xs_ref), 1e-9)
    same("snapshots", t["snaps"], np.arange(SNAP + 1))
    close("snapshot times", t["snap_t_gyr"], r.t, 1e-12)


def t_design():
    """The cases as the simulation built them."""
    t = read_table(TMP / "default.h5") if (TMP / "default.h5").is_file() else (lamina("-o", TMP / "default.h5"),
                                                                                 read_table(TMP / "default.h5"))[1]
    idx = {int(s): i for i, s in enumerate(t["sat_subfind"])}

    def row(name):
        o = SIM.sats[SIM.named[name]]
        return idx.get(o["nodes"][SNAP]["subf"])
    ts_ = SIM.t_snap
    expect = dict(first_approach=1, orbiting=2, backsplash=3, infalling_member=0, infalling_far=0)
    for name, cls in expect.items():
        i = row(name)
        assert i is not None and t["sat_class"][i] == cls, (name, i, None if i is None else t["sat_class"][i])
    assert t["sat_member"][row("backsplash")] == 0 and t["sat_member"][row("infalling_far")] == 0
    assert t["sat_member"][row("infalling_member")] == 1 and t["sat_member"][row("orbiting")] == 1
    i = row("orbiting")
    assert t["sat_n_peri"][i] == 1 and t["sat_x_peri1"][i] < 0.6 and t["sat_x_apo1"][i] > 1.2, \
        (t["sat_n_peri"][i], t["sat_x_peri1"][i], t["sat_x_apo1"][i])
    assert t["sat_n_peri"][row("first_approach")] == 0
    for name, since in (("first_approach", 0.6), ("orbiting", 4.5), ("backsplash", 3.0), ("preprocessed", 5.0),
                        ("gap", 3.5), ("stripped", 6.0)):
        v = t["sat_t_since_infall_gyr"][row(name)]
        assert abs(v - since) < 0.3, (name, v, since)
    i = row("censored")
    assert t["sat_censored"][i] == 1 and t["sat_ever_inside"][i] == 1 and np.isnan(t["sat_t_infall_gyr"][i])
    assert t["sat_preprocessed"][row("preprocessed")] == 1
    for name in ("below_min", "far"):
        assert row(name) is None, name
    assert row("stripped") is not None and t["sat_mass_ratio"][row("stripped")] < 0.15
    # the less massive host is a distinct halo near its neighbour, never inside
    h3 = list(t["host_subfind"]).index(SIM.hosts[3]["nodes"][SNAP]["subf"])
    h4 = list(t["host_subfind"]).index(SIM.hosts[4]["nodes"][SNAP]["subf"])
    i = idx[int(t["host_subfind"][h3])]
    assert t["sat_host"][i] == h4 and t["sat_class"][i] == 0 and t["sat_member"][i] == 0 and \
        abs(t["sat_x"][i] - 2 / 2 ** (1 / 3)) < 0.01, (t["sat_host"][i], t["sat_class"][i], t["sat_x"][i])
    # random satellites whose branch starts before infall: infall at t_c
    for o in SIM.sats:
        if o["host"] > 2 or SIM.t[o["snaps"][0]] >= o["t_c"] - 0.3 or o["t_c"] > ts_ - 0.2:
            continue
        i = idx.get(o["nodes"][SNAP]["subf"])
        if i is None or o["host"] == 1 and o["t_c"] < SIM.t[7]:
            continue
        assert abs(t["sat_t_infall_gyr"][i] - o["t_c"]) < 0.3, (t["sat_t_infall_gyr"][i], o["t_c"])
    # merged: those whose branch reaches the particle cut, the censored one among them
    mp_raw = float(t["@particle_mass_msun"]) * ss.H / 1e10
    n_cut = sum(max(nd["mass"] for nd in m["nodes"].values()) >= np.float32(100 * mp_raw) for m in SIM.merged)
    assert len(t["mrg_host"]) == n_cut and 10 <= n_cut < len(SIM.merged), (len(t["mrg_host"]), n_cut)
    assert t["mrg_censored"].sum() >= 1, t["mrg_censored"]
    # Boylan-Kolchin et al. (2008) from the table's own columns
    f = np.isfinite(t["sat_tau_bk08_gyr"])
    Q = 1 / t["sat_mu_infall"][f]
    bk = t["sat_tau_dyn_gyr"][f] * 0.216 * Q ** 1.3 / np.log(1 + Q) * np.exp(1.9 * t["sat_eta"][f]) * t["sat_xc"][f]
    close("BK08", t["sat_tau_bk08_gyr"][f], bk, 1e-12)
    assert f.sum() > 30 and np.all((t["sat_eta"][f] > 0) & (t["sat_eta"][f] <= 1))


def t_layouts():
    """A merged h-free tree file (the second simulation, no density grid: no web) against its own reference."""
    out = TMP / "combined.h5"
    lamina("-o", out, "--n-boot", "40", sim=SIM_C)
    t = read_table(out)
    assert t["@web"] == "none"
    check_against(t, Ref(SIM_C, web=False, n_boot=40))


def t_options():
    out = TMP / "options.h5"
    lamina("-o", out, "--radius", "m200c", "--select", "now", "--x-max", "2", "--no-merged", "--web", "none",
           "--host-min-particles", "1500", "--min-particles", "150", "--mass-edges", "1e13", "1e14",
           "--x-edges", "0", "0.5", "1", "2", "--t-edges", "0", "3", "6", "14", "--mu-edges", "0.01", "0.1", "1",
           "--splash-mu-max", "0.1", "--n-boot", "30", "--seed", "4", "--min-count", "3", "--n-examples", "3")
    t = read_table(out)
    r = Ref(SIM, radius="m200c", select="now", x_max=2.0, merged=False, web=False, host_min=1500, min_p=150,
            mass_edges=[1e13, 1e14], x_edges=(0, 0.5, 1, 2), t_edges=(0, 3, 6, 14), mu_edges=(0.01, 0.1, 1),
            splash_mu=0.1, n_boot=30, seed=4, min_count=3, n_examples=3)
    check_against(t, r)
    assert len(t["mrg_host"]) == 0 and len(t["example_sat"]) <= 3 and t["@web"] == "none"


def t_refusals():
    for args, words in ((("--radius", "fof"), "--radius"), (("--select", "x"), "--select"), (("--web", "x"), "--web"),
                        (("--x-max", "0.5"), "--x-max"), (("--x-edges", "1", "0"), "--x-edges"),
                        (("--mu-edges", "0", "1"), "--mu-edges"), (("--min-particles", "0"), "--min-particles"),
                        (("--splash-mu-max", "0"), "--splash-mu-max")):
        p = lamina("-o", TMP / "x.h5", *args, check_rc=False)
        assert p.returncode == 2 and words in p.stderr, (args, p.returncode, p.stderr[-300:])
    p = lamina("-o", TMP / "x.h5", "--web", "tidal", sim=SIM_C, check_rc=False)
    assert p.returncode == 1 and "density grid" in p.stderr, p.stderr[-300:]
    p = subprocess.run([str(LAMINA), "satellites", str(SIM.sim)], capture_output=True, text=True)
    assert p.returncode == 2 and "-o" in p.stderr
    p = subprocess.run([str(LAMINA), "satellites", str(SIM.sim), "-o", str(TMP / "x.h5")], capture_output=True, text=True)
    assert p.returncode == 1 and "snapdir" in p.stderr, p.stderr[-300:]
    p = lamina("-o", TMP / "x.h5", "--host-min-particles", "1000000", check_rc=False)
    assert p.returncode == 1 and "no FoF central" in p.stderr, p.stderr[-300:]


def t_plot():
    import plot_satellites as P
    t_path = TMP / "default.h5"
    if not t_path.is_file():
        lamina("-o", t_path)
    figs = TMP / "figs"
    drawn = P.draw(P.lamina.read_table(t_path), figs / "satellites", "test")
    pngs = sorted(p.name for p in figs.glob("*.png"))
    assert len(drawn) >= 6 and all(any(p.startswith(f"satellites_{s}") for p in pngs) for s in drawn), (pngs, drawn)
    assert "satellites" in P.summary(P.lamina.read_table(t_path))


check("defaults: hosts, members and nearby halos, orbits, infall, pericentres, classes, BK08, merged, web, stacks with "
      "bands, phase space, examples", t_default)
check("the designed cases: classes, infall times, censoring, pre-processing, cuts, a host as a satellite", t_design)
check("a merged h-free tree file, no web", t_layouts)
check("options: m200c, cut today, x-max, no merged, bins, bootstrap", t_options)
check("bad arguments refused", t_refusals)
check("plot_satellites.py draws the table", t_plot)
raise SystemExit(summary())
