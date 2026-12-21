"""A synthetic simulation for tests/py_lamina_tidal_torque_test.py: a Zel'dovich universe whose answers are known.

A lattice of N^3 particles (jittered a little, as a glass is not a lattice) is displaced by a smooth Gaussian random
field: x = q + D(a) s(q), s = -grad Phi with nabla^2 Phi = -delta_0, and moves with v = a H f D s (Zel'dovich, the
velocities the initial conditions carry). The initial conditions at z = 127 (ICs: raw TNG units, ckpc/h and km/s over
sqrt(a), the IDs a permutation and the file in another order), the output at z = 0 the same displacement grown (a
combined h-free snapshot, or raw chunks), and FoF groups that are Lagrangian patches (ellipsoids about random centres,
none sharing a particle), each a central subhalo with most of its particles, sometimes a satellite, the rest fuzz, in
FoF-group order as TNG writes them (the biggest group first), then the particles of no group. In Zel'dovich motion a
patch's angular momentum grows exactly as a^2 dD/dt (its displacement crossed with itself vanishes), so the final spin
lies along the initial one with the linear growth's amplitude: a test of the growth and of the time the linear growth
reaches the final amplitude. The field is smooth on the patches' scale, so the tidal-torque expansion holds closely."""

import numpy as np

H = 0.6774
OM, OL = 0.3089, 0.6911
SNAP = 99
A_IC = 1.0 / 128.0
MP_RAW = 0.5                       # 1e10 Msun/h per particle


# ------------------------------------------------------------------ linear growth (as the tool: Simpson in a = a s^2)
def e_of(a):
    ok = 1.0 - OM - OL
    return np.sqrt(OM / a ** 3 + ok / a ** 2 + OL)


def growth_integral(a, n=4000):
    s = np.linspace(0.0, 1.0, n + 1)
    ap = a * s * s
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(s > 0, 2.0 * a * s / (ap * e_of(np.where(s > 0, ap, 1.0))) ** 3, 0.0)
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    return float((v * w).sum() / (3.0 * n))


def growth(a):
    return 2.5 * OM * e_of(a) * growth_integral(a)


def rate(a):
    ok = 1.0 - OM - OL
    dlne = -(3.0 * OM / a ** 3 + 2.0 * ok / a ** 2) / (2.0 * e_of(a) ** 2)
    return dlne + 1.0 / (a * a * e_of(a) ** 3 * growth_integral(a))


def hubble(a):
    return 100.0 * H * e_of(a)


def age(a, n=4000):
    s = np.linspace(0.0, 1.0, n + 1)
    with np.errstate(divide="ignore"):
        v = np.where(s > 0, 2.0 / (s * hubble(np.where(s > 0, a * s * s, 1.0))), 0.0)
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    return float((v * w).sum() / (3.0 * n)) * 977.792221


def torque_growth(a):
    return a * a * hubble(a) * rate(a) * growth(a)


def write_header(f, z, box_mpc, npart, h_free):
    hd = f.create_group("Header")
    hd.attrs["BoxSize"] = box_mpc * 1000.0 * (1.0 if h_free else H)
    hd.attrs["Redshift"] = z
    hd.attrs["HubbleParam"] = H
    hd.attrs["Time"] = 1.0 / (1.0 + z)
    hd.attrs["Omega0"] = OM
    hd.attrs["OmegaLambda"] = OL
    if h_free:
        hd.attrs["HFreeUnits"] = H
    hd.attrs["NumPart_ThisFile"] = np.array([0, npart, 0, 0, 0, 0], dtype=np.int64)
    hd.attrs["NumPart_Total"] = np.array([0, npart, 0, 0, 0, 0], dtype=np.int64)
    hd.attrs["MassTable"] = np.array([0, MP_RAW / H if h_free else MP_RAW, 0, 0, 0, 0])


class Sim:
    """The simulation under root/name. layout 'combined': combined_099.hdf5 + raw ics.hdf5; 'chunks': two raw chunks
    (split inside a group) + an h-free combined_ics.hdf5. k_cut: the field's smoothing length in Mpc (large: nearly
    quadratic potentials over the patches)."""

    def __init__(self, root, name="TT-Dark", n=48, box=40.0, seed=7, layout="combined", r_smooth=5.0, n_groups=40,
                 ids_offset=1000, id_stride=1):
        import h5py
        self.sim = root / name
        self.n, self.box = n, box
        rng = np.random.default_rng(seed)
        d = box / n
        idx = np.indices((n, n, n)).reshape(3, -1).T
        q = (idx + 0.5 + rng.uniform(-0.15, 0.15, idx.shape)) * d          # a jittered lattice (Mpc)
        # the displacement field: delta_0 with a smooth spectrum, s_k = i k delta_k / k^2 (div s = -delta)
        k1 = 2 * np.pi * np.fft.fftfreq(n, d)
        kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
        k2 = kx ** 2 + ky ** 2 + kz ** 2
        amp = np.sqrt(np.where(k2 > 0, k2, 1.0)) ** 0.5 * np.exp(-0.5 * k2 * r_smooth ** 2)
        dk = np.fft.fftn(rng.standard_normal((n, n, n))) * amp
        dk[0, 0, 0] = 0
        with np.errstate(divide="ignore", invalid="ignore"):
            sk = [np.where(k2 > 0, 1j * kk * dk / k2, 0) for kk in (kx, ky, kz)]
        sgrid = np.stack([np.real(np.fft.ifftn(c)) for c in sk], axis=-1)
        sgrid *= 3.0 / np.sqrt((sgrid ** 2).sum(-1).mean())                 # 3 Mpc rms at D = 1 (z = 0)
        # the displacement at each particle: the lattice node's (the jitter is a glass's, not the field's)
        s = sgrid.reshape(-1, 3)
        self.q, self.s = q, s
        npart = len(q)
        d_ic, d0 = growth(A_IC) / growth(1.0), 1.0
        self.D_ic = d_ic
        x_ic = np.mod(q + d_ic * s, box)
        u_ic = (A_IC * hubble(A_IC) * rate(A_IC) * d_ic * s) / np.sqrt(A_IC)
        x0 = np.mod(q + d0 * s, box)
        u0 = (1.0 * hubble(1.0) * rate(1.0) * d0 * s)
        # groups: Lagrangian ellipsoids about random centres, no particle in two
        owner = np.full(npart, -1)
        groups = []
        for g in range(n_groups * 4):
            if len(groups) >= n_groups:
                break
            c = rng.uniform(0, box, 3)
            radii = rng.uniform(2.5, 6.0) * np.array([1.0, rng.uniform(0.6, 1.0), rng.uniform(0.4, 0.8)])
            rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
            dq = q - c
            dq -= box * np.round(dq / box)
            y = dq @ rot
            inside = np.nonzero((((y / radii) ** 2).sum(1) <= 1.0) & (owner < 0))[0]
            if len(inside) < 120:
                continue
            owner[inside] = len(groups)
            groups.append(inside)
        groups.sort(key=lambda m: -len(m))                                     # the biggest first, as TNG
        ids = rng.permutation(npart).astype(np.uint64) * np.uint64(id_stride) + np.uint64(ids_offset)
        self.ids = ids
        # snapshot order: group members (central first: the first 85%, a satellite of 8% in every third group,
        # fuzz), then the rest
        order, glen, first, nsubs, sublen, subgr = [], [], [], [], [], []
        for gi, m in enumerate(groups):
            m = m[rng.permutation(len(m))]
            order.append(m)
            glen.append(len(m))
            first.append(len(sublen))
            sat = gi % 3 == 1
            cl = int(0.85 * len(m))
            sublen.append(cl)
            subgr.append(gi)
            if sat:
                sublen.append(int(0.08 * len(m)))
                subgr.append(gi)
            nsubs.append(2 if sat else 1)
        rest = np.setdiff1d(np.arange(npart), np.concatenate(groups))
        order.append(rest[rng.permutation(len(rest))])
        order = np.concatenate(order)
        self.order, self.groups = order, [g for g in groups]
        self.members = []                                                      # snapshot rows of each group
        at = 0
        for L in glen:
            self.members.append(np.arange(at, at + L))
            at += L
        self.glen = np.array(glen)
        self.sublen = np.array(sublen)
        self.first = np.array(first)
        self.nsubs = np.array(nsubs)
        sd = self.sim / f"snapdir_{SNAP:03d}"
        sd.mkdir(parents=True)
        xs, us, idss = x0[order], u0[order], ids[order]
        self.x0, self.u0, self.ids0 = xs, us, idss
        if layout == "combined":
            with h5py.File(sd / f"combined_{SNAP:03d}.hdf5", "w") as f:
                write_header(f, 0.0, box, npart, True)
                p = f.create_group("PartType1")
                p["Coordinates"] = (xs * 1000.0).astype(np.float32)
                p["Velocities"] = us.astype(np.float32)
                p["ParticleIDs"] = idss
        else:
            cut = int(self.glen[0] // 2 + 3)                                   # inside the biggest group
            for k, sl in enumerate((slice(0, cut), slice(cut, npart))):
                with h5py.File(sd / f"snap_{SNAP:03d}.{k}.hdf5", "w") as f:
                    write_header(f, 0.0, box, sl.stop - sl.start, False)
                    p = f.create_group("PartType1")
                    p["Coordinates"] = (xs[sl] * 1000.0 * H).astype(np.float64)
                    p["Velocities"] = us[sl].astype(np.float32)
                    p["ParticleIDs"] = idss[sl]
        # the group catalogue (raw units, one chunk)
        gd = self.sim / f"groups_{SNAP:03d}"
        gd.mkdir()
        ng = len(glen)
        gpos = np.array([(np.mod(q[m].mean(0), box)) for m in groups]) * 1000.0 * H
        lt = lambda v: np.column_stack([np.zeros_like(v), v, np.zeros((len(v), 4), v.dtype)])   # noqa: E731
        G = dict(GroupPos=gpos.astype(np.float32), GroupLen=self.glen.astype(np.int32),
                 GroupLenType=lt(self.glen.astype(np.int32)), GroupMass=(self.glen * MP_RAW).astype(np.float32),
                 Group_M_Crit200=(0.7 * self.glen * MP_RAW).astype(np.float32),
                 Group_M_Mean200=(0.9 * self.glen * MP_RAW).astype(np.float32),
                 Group_R_Crit200=np.full(ng, 300.0, np.float32), Group_R_Mean200=np.full(ng, 400.0, np.float32),
                 GroupFirstSub=self.first.astype(np.int32), GroupNsubs=self.nsubs.astype(np.int32))
        ns = len(sublen)
        S = dict(SubhaloPos=gpos[np.array(subgr)].astype(np.float32), SubhaloLen=self.sublen.astype(np.int32),
                 SubhaloLenType=lt(self.sublen.astype(np.int32)), SubhaloMass=(self.sublen * MP_RAW).astype(np.float32),
                 SubhaloGrNr=np.array(subgr, np.int32))
        self.G, self.S = G, S
        with h5py.File(gd / f"fof_subhalo_tab_{SNAP:03d}.0.hdf5", "w") as f:
            write_header(f, 0.0, box, 0, False)
            f["Header"].attrs["Ngroups_ThisFile"] = ng
            f["Header"].attrs["Nsubgroups_ThisFile"] = ns
            gg, sg = f.create_group("Group"), f.create_group("Subhalo")
            for k, v in G.items():
                gg[k] = v
            for k, v in S.items():
                sg[k] = v
        # the initial conditions, in another order
        ic_order = rng.permutation(npart)
        self.x_ic, self.u_ic = x_ic, u_ic
        if layout == "combined":
            ic_path = self.sim / "ics.hdf5"
            with h5py.File(ic_path, "w") as f:
                write_header(f, 1.0 / A_IC - 1.0, box, npart, False)
                p = f.create_group("PartType1")
                p["Coordinates"] = (x_ic[ic_order] * 1000.0 * H).astype(np.float64)
                p["Velocities"] = u_ic[ic_order].astype(np.float32)
                p["ParticleIDs"] = ids[ic_order]
        else:
            ic_path = self.sim / "combined_ics.hdf5"
            with h5py.File(ic_path, "w") as f:
                write_header(f, 1.0 / A_IC - 1.0, box, npart, True)
                p = f.create_group("PartType1")
                p["Coordinates"] = (x_ic[ic_order] * 1000.0).astype(np.float32)
                p["Velocities"] = u_ic[ic_order].astype(np.float32)
                p["ParticleIDs"] = ids[ic_order]
        self.ic_path = ic_path
        self.ic_order = ic_order
