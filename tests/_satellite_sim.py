"""A synthetic simulation for tests/py_lamina_satellites_test.py: SubLink merger trees of a few hosts at fixed comoving
places and their satellites on designed orbits. Each host's mass grows as a^1.2 with R200m from its mass (R200c, M200c
in fixed ratios); one host is a satellite of another group for its first snapshots (its R200 unknown there), one sits at
the box's edge (its satellites wrap). Each satellite's distance in units of the host's R200 follows

    x(t) = 1 + s_in (t_c - t)                                       before infall (t <= t_c),
    x(t) = 1 - A sin(2 pi (t - t_c) / P) exp(-(t - t_c) / tau_d)    after it,

in a plane turning at a constant rate, so that it falls in at t_c, passes its pericentres inside R200 and its
apocentres outside (backsplash) until it settles; its physical relative velocity is the time derivative of the
physical offset (central differences over its branch), less the Hubble flow (the hosts do not move). Its mass grows to
the peak at t_c and is stripped after; it is a FoF member of the host within 1.5 R200, a central beyond (a distinct
halo), and of another host's group in a pre-processing window when it has one. Designed cases besides the random ones:
first approach, orbiting, backsplash beyond the FoF, infalling member and distinct halo, censored (branch starts
inside), pre-processed, a skipped snapshot, below the particle cut, stripped below it today, beyond --x-max, a host
less massive than its neighbour (so itself a satellite of it). Satellites that merged into two hosts are their
secondary progenitors. Two layouts: two raw tree chunks, or one merged file whose floats are h-free (divided_by_h).
Snapshot headers every 5 snapshots give the redshifts (log a interpolated between, as lamina's table) and a density
grid at the last snapshot the tidal axes. Python's copy of every input the tests use comes from here."""

import numpy as np

H, OM, OL = 0.6774, 0.3089, 0.6911
BOX = 50.0                       # Mpc (h-free)
SNAP = 60
ANCHORS = tuple(range(0, SNAP + 1, 5))
MP_RAW = 0.5                     # 1e10 Msun/h per particle
N = 32                           # the density grid
RHO_M_H = OM * 27.7536627        # mean matter density, 1e10 Msun/h per (Mpc/h)^3
KGYR = 977.792221                # Mpc / (km/s) in Gyr


def hubble(a):
    a = np.asarray(a, float)
    return 100.0 * H * np.sqrt(OM / a ** 3 + (1.0 - OM - OL) / a ** 2 + OL)


def age(a):
    """lamina's theory::age_gyr: int_0^a da' / (a' H) in a' = a s^2, Simpson on 4000 intervals."""
    n = 4000
    i = np.arange(1, n + 1)
    s = i / n
    w = np.where(i == n, 1.0, np.where(i % 2, 4.0, 2.0))
    return float(np.sum(2.0 / (s * hubble(a * s * s)) * w) / (3.0 * n) * KGYR)


def z_anchor(s):
    return 1.0 / float(np.exp(np.log(1 / 20.0) * (1.0 - s / SNAP) ** 1.5)) - 1.0


def redshift_table():
    """lamina's redshift_table over 0..SNAP: log a linear in the snapshot number between the anchors."""
    la = np.array([np.log(1.0 / (1.0 + z_anchor(s))) for s in ANCHORS])
    return np.exp(-np.interp(np.arange(SNAP + 1, dtype=float), np.array(ANCHORS, float), la)) - 1.0


def r200m_ckpc_h(m_raw):
    return 1000.0 * (3.0 * m_raw / (4.0 * np.pi * 200.0 * RHO_M_H)) ** (1.0 / 3.0)


def write_header(f, z):
    hd = f.create_group("Header")
    hd.attrs["BoxSize"] = BOX * 1000.0
    hd.attrs["Redshift"] = z
    hd.attrs["HubbleParam"] = H
    hd.attrs["Time"] = 1.0 / (1.0 + z)
    hd.attrs["Omega0"] = OM
    hd.attrs["OmegaLambda"] = OL
    hd.attrs["HFreeUnits"] = H
    hd.attrs["NumPart_ThisFile"] = np.zeros(6, np.int64)
    hd.attrs["NumPart_Total"] = np.zeros(6, np.int64)
    hd.attrs["MassTable"] = np.array([0, MP_RAW / H, 0, 0, 0, 0])


class Sim:
    """Builds the simulation under 'root/name' and keeps Python's copy of its design (the tests read the trees back)."""

    def __init__(self, root, name="SAT-Dark", seed=3, layout="chunks", web=True):
        import h5py
        self.sim = root / name
        self.sim.mkdir(parents=True)
        rng = np.random.default_rng(seed)
        self.z = redshift_table()
        self.a = 1.0 / (1.0 + self.z)
        self.t = np.array([age(a) for a in self.a])
        self.t_snap = self.t[SNAP]
        for s in ANCHORS:
            d = self.sim / f"snapdir_{s:03d}"
            d.mkdir()
            with h5py.File(d / f"combined_{s:03d}.hdf5", "w") as f:
                write_header(f, z_anchor(s))
        boxh = BOX * 1000.0 * H
        self.boxh = boxh

        # ---- hosts: (place in Mpc, M200m now in raw units, first snapshot)
        specs = [((12.0, 12.0, 12.0), 5.0e4, 2), ((35.0, 14.0, 30.0), 8.0e3, 2), ((49.6, 38.0, 8.0), 2.5e3, 2),
                 ((40.0, 40.0, 40.0), 800.0, 4)]
        r3 = r200m_ckpc_h(800.0) / (1000.0 * H)               # the last host's R200m now, Mpc
        specs.append(((40.0 + 2.0 * r3, 40.0, 40.0), 1600.0, 4))   # its more massive neighbour
        self.hosts = []
        for k, (pmpc, mnow, s0) in enumerate(specs):
            pos = np.array(pmpc) * 1000.0 * H
            nodes = {}
            for s in range(s0, SNAP + 1):
                m = mnow * self.a[s] ** 1.2
                nd = dict(snap=s, pos=pos.copy(), vel=np.zeros(3), mass=1.1 * m, vmax=60.0 * (1.1 * m) ** 0.3,
                          m200m=m, r200m=r200m_ckpc_h(m), m200c=0.75 * m, r200c=0.72 * r200m_ckpc_h(m), central=None,
                          children=[])
                nodes[s] = nd
            self.hosts.append(dict(pos=pos, mnow=mnow, s0=s0, nodes=nodes))
        for s in range(2, 7):                                  # host 1: a satellite of host 2's group early on
            self.hosts[1]["nodes"][s]["central"] = self.hosts[2]["nodes"][s]

        # ---- satellites
        self.sats, self.merged, self.named = [], [], {}
        counts = (40, 15, 8, 5)
        for k, n in enumerate(counts):
            for _ in range(n):
                self.sats.append(self._random_orbit(rng, k, member_only=(k == 3)))
        ts = self.t_snap
        t_of = self.t
        designed = dict(
            first_approach=dict(t_c=ts - 0.6, P=4.0, A=0.6, tau_d=10.0),
            orbiting=dict(t_c=ts - 4.5, P=4.0, A=0.6, tau_d=8.0),
            backsplash=dict(t_c=ts - 3.0, P=4.0, A=0.7, tau_d=10.0),
            infalling_member=dict(t_c=ts + 2.0, s_in=0.2),
            infalling_far=dict(t_c=ts + 3.0, s_in=0.5),
            censored=dict(t_c=t_of[30] - 2.5, s_start=30, P=2.0, A=0.5, tau_d=10.0, tau_s=30.0),   # starts at a pericentre
            preprocessed=dict(t_c=ts - 5.0, pre=(ts - 8.0, ts - 5.5)),
            gap=dict(t_c=ts - 3.5, skip=(40,)),
            below_min=dict(t_c=ts - 3.0, peak=30),
            stripped=dict(t_c=ts - 6.0, peak=300, tau_s=2.5),
            far=dict(t_c=ts + 9.0, s_in=0.45),
        )
        for name, kw in designed.items():
            o = self._random_orbit(rng, 0, **kw)
            self.named[name] = len(self.sats)
            self.sats.append(o)
        # satellites that merged into hosts 0 and 1
        for k, n in ((0, 8), (1, 4)):
            for _ in range(n):
                self.merged.append(self._random_merged(rng, k))
        self.merged.append(self._random_merged(rng, 0, peak=40))                 # below the cut
        mc = self._random_merged(rng, 0, peak=1500.0, censored=True)
        self.merged.append(mc)

        # ---- nodes of the satellites, then the trees
        for o in self.sats + self.merged:
            self._nodes(o)
        for o in self.merged:
            h = self.hosts[o["host"]]["nodes"]
            h[o["s_last"] + 1]["children"].append(o["nodes"][o["s_last"]])
        for h in self.hosts:
            for s in range(h["s0"] + 1, SNAP + 1):
                h["nodes"][s]["children"].insert(0, h["nodes"][s - 1])
        roots = [h["nodes"][SNAP] for h in self.hosts] + [o["nodes"][SNAP] for o in self.sats]
        self._write_trees(roots, layout, rng)
        if web:
            from scipy import ndimage
            g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
            rho = np.exp(1.2 * g / g.std())
            self.rho = (rho / rho.mean()).astype(np.float32)
            self.rho.tofile(self.sim / f"snapdir_{SNAP:03d}" / "ps_output.a_den")

    # --------------------------------------------------------------------------------------------------------- orbits
    def _random_orbit(self, rng, k, member_only=False, **kw):
        ts = self.t_snap
        o = dict(host=k, t_c=rng.uniform(1.5, 1.15 * ts), P=rng.uniform(1.5, 4.0), A=rng.uniform(0.4, 0.85),
                 tau_d=rng.uniform(3.0, 12.0), omega=rng.uniform(0.3, 1.5) * rng.choice((-1.0, 1.0)),
                 s_in=rng.uniform(0.2, 0.6), peak=rng.uniform(100.0, 1200.0), tau_s=rng.uniform(2.0, 8.0),
                 s_start=int(rng.integers(2, 20)), pre=None, skip=())
        if member_only:                                        # within the FoF today: x <= 1.45
            o.update(t_c=rng.uniform(2.0, ts - 1.0), A=rng.uniform(0.2, 0.45), peak=rng.uniform(100.0, 600.0))
        elif o["t_c"] < ts - 0.5 and rng.random() < 0.25:
            o["pre"] = (o["t_c"] - 2.5, o["t_c"] - 0.5)
        o.update(kw)
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        o["u"], o["w"], o["phi0"] = q[:, 0], q[:, 1], rng.uniform(0, 2 * np.pi)
        return o

    def _random_merged(self, rng, k, peak=None, censored=False):
        ts = self.t_snap
        o = self._random_orbit(rng, k, t_c=rng.uniform(1.8, ts - 2.5), pre=None)
        o["peak"] = peak if peak is not None else rng.uniform(100.0, 2000.0)
        t_m = min(o["t_c"] + rng.uniform(1.0, 5.0), self.t[SNAP - 1])
        o["s_last"] = int(np.searchsorted(self.t, t_m)) - 1
        o["s_last"] = max(o["s_last"], int(np.searchsorted(self.t, o["t_c"])) + 1)
        if censored:                                           # its branch starts just after infall: inside
            o.update(P=4.0, A=0.6)
            o["s_start"] = int(np.searchsorted(self.t, o["t_c"]))
            o["s_last"] = max(o["s_last"], o["s_start"] + 3)
        o["s_start"] = min(o["s_start"], o["s_last"] - 2)
        return o

    @staticmethod
    def x_of(o, t):
        if t <= o["t_c"]:
            return 1.0 + o["s_in"] * (o["t_c"] - t)
        tau = t - o["t_c"]
        return 1.0 - o["A"] * np.sin(2 * np.pi * tau / o["P"]) * np.exp(-tau / o["tau_d"])

    def _nodes(self, o):
        host = self.hosts[o["host"]]
        last = o.get("s_last", SNAP)
        snaps = [s for s in range(o["s_start"], last + 1) if s not in o["skip"] and s in host["nodes"]]
        H1000 = 1000.0 * H
        off = {}
        for s in snaps:
            t = self.t[s]
            x = self.x_of(o, t)
            phi = o["phi0"] + o["omega"] * (t - o["t_c"])
            R = r200m_ckpc_h(host["mnow"] * self.a[s] ** 1.2) / H1000           # comoving Mpc, the host's own R200m
            off[s] = x * R * (np.cos(phi) * o["u"] + np.sin(phi) * o["w"])      # comoving Mpc
        nodes = {}
        for j, s in enumerate(snaps):
            t = self.t[s]
            lo, hi = snaps[max(j - 1, 0)], snaps[min(j + 1, len(snaps) - 1)]
            dr = (self.a[hi] * off[hi] - self.a[lo] * off[lo]) / (self.t[hi] - self.t[lo])   # physical Mpc / Gyr
            vrel = dr * KGYR                                                    # km/s (1 Mpc/Gyr = 977.79 km/s)
            vpec = vrel - hubble(self.a[s]) * self.a[s] * off[s]
            m = o["peak"] * MP_RAW * (min(t / o["t_c"], 1.0) ** 0.8 if t <= o["t_c"]
                                      else np.exp(-(t - o["t_c"]) / o["tau_s"]))
            x = self.x_of(o, t)
            central = None
            if o["pre"] is not None and o["pre"][0] <= t <= o["pre"][1]:
                other = self.hosts[(o["host"] + 1) % 4]["nodes"]
                central = other.get(s)
            elif x <= 1.5:
                central = host["nodes"][s]
            nodes[s] = dict(snap=s, pos=np.mod(host["pos"] + off[s] * H1000, self.boxh), vel=vpec, mass=m,
                            vmax=50.0 * m ** 0.3, m200m=0.8 * m, r200m=r200m_ckpc_h(0.8 * m), m200c=0.6 * m,
                            r200c=0.72 * r200m_ckpc_h(0.8 * m), central=central, children=[])
        for j in range(len(snaps) - 1, 0, -1):
            nodes[snaps[j]]["children"].append(nodes[snaps[j - 1]])
        o["nodes"], o["snaps"] = nodes, snaps

    # ---------------------------------------------------------------------------------------------------------- trees
    def _write_trees(self, roots, layout, rng):
        import h5py
        rows_of = ([], [])
        subf_at = {}
        for i, root in enumerate(roots):
            chunk = 1 if i % 3 == 2 else 0
            stack = [root]
            while stack:                                   # depth first, children in order
                nd = stack.pop()
                rows_of[chunk].append(nd)
                stack.extend(reversed(nd["children"]))
        base = 10_000
        for chunk in (0, 1):
            for j, nd in enumerate(rows_of[chunk]):
                nd["sid"] = base + j
            base += len(rows_of[chunk]) + 1000
        for nd in rows_of[0] + rows_of[1]:
            s = nd["snap"]
            nd["subf"] = subf_at.get(s, 0)
            subf_at[s] = nd["subf"] + 1
        cols = []
        for chunk in (0, 1):
            sel = rows_of[chunk]
            n = len(sel)
            c = {}
            c["SubhaloID"] = np.array([nd["sid"] for nd in sel], np.int64)
            c["SnapNum"] = np.array([nd["snap"] for nd in sel], np.int16)
            c["SubfindID"] = np.array([nd["subf"] for nd in sel], np.int64)
            c["SubhaloIDRaw"] = c["SnapNum"].astype(np.int64) * 1_000_000_000_000 + c["SubfindID"]
            fp = np.full(n, -1, np.int64)
            npg = np.full(n, -1, np.int64)
            for j, nd in enumerate(sel):
                ch = nd["children"]
                if ch:
                    fp[j] = ch[0]["sid"]
                    for a, b in zip(ch, ch[1:]):
                        npg[a["sid"] - c["SubhaloID"][0]] = b["sid"]
            c["FirstProgenitorID"], c["NextProgenitorID"] = fp, npg
            cen = [nd["central"] if nd["central"] is not None else nd for nd in sel]
            c["FirstSubhaloInFOFGroupID"] = np.array([g["sid"] for g in cen], np.int64)
            c["SubhaloPos"] = np.array([nd["pos"] for nd in sel], np.float32)
            c["SubhaloVel"] = np.array([nd["vel"] for nd in sel], np.float32)
            c["SubhaloMass"] = np.array([nd["mass"] for nd in sel], np.float32)
            c["SubhaloVmax"] = np.array([nd["vmax"] for nd in sel], np.float32)
            c["SubhaloLen"] = np.array([max(1, int(round(nd["mass"] / MP_RAW))) for nd in sel], np.int32)
            for col, key in (("Group_M_Mean200", "m200m"), ("Group_R_Mean200", "r200m"), ("Group_M_Crit200", "m200c"),
                             ("Group_R_Crit200", "r200c")):
                c[col] = np.array([g[key] for g in cen], np.float32)
            cols.append(c)
        td = self.sim / "Merger Trees"
        td.mkdir()
        hscaled = ("SubhaloPos", "SubhaloMass", "Group_M_Mean200", "Group_R_Mean200", "Group_M_Crit200", "Group_R_Crit200")
        if layout == "chunks":
            for k, c in enumerate(cols):
                with h5py.File(td / f"tree_extended.{k}.hdf5", "w") as f:
                    for name, v in c.items():
                        f[name] = v
        else:
            with h5py.File(td / "combined_tree_extended.hdf5", "w") as f:
                for name in cols[0]:
                    v = np.concatenate([cols[0][name], cols[1][name]])
                    if name in hscaled:
                        f[name] = (v.astype(np.float64) / H).astype(np.float32)
                        f[name].attrs["divided_by_h"] = H
                    else:
                        f[name] = v
        self.layout = layout
