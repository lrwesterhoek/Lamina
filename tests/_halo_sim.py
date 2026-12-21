"""A synthetic simulation for the halo-analysis suites (tests/py_lamina_halo_assembly_test.py, py_lamina_phase_halos_test.py):
a lognormal density grid with PS-DTFE companions (a stream count that is 1 in the underdense cells and grows with the
density, a hidden-streams grid that hides a fold in a few of those, a caustic-class bitmask), FoF groups with 1-3
subhalos placed where the density is high (a group catalogue in two raw-unit chunks), SubLink trees in two chunks whose
main branches reach back over ten snapshots with secondary progenitors (some peaking in the past, some branches short),
snapshot headers for the redshifts, and the particles in FoF-group order in two raw chunks (each group's members about
its centre, the rest of the box uniform). Python's own copy of every number the tests check comes from here."""

import numpy as np

N, BOX, H = 64, 64.0, 0.6774
SNAP = 50
TREE_SNAPS = (50, 49, 45, 40, 36, 33, 29, 25, 21, 17)
ZOF = {50: 0.5, 49: 0.52, 45: 0.7, 40: 1.0, 36: 1.3, 33: 1.5, 29: 2.0, 25: 3.0, 21: 4.0, 17: 5.0}
MP_RAW = 1.0 * H                       # 1e10 Msun/h per particle: 1e10 Msun
FIELD_PARTICLES = 150_000
GRID2 = 45                             # the other snapshot with grids


def write_header(f, z, h_free=False, npart=0):
    hd = f.create_group("Header")
    hd.attrs["BoxSize"] = BOX * 1000.0 if h_free else BOX * 1000.0 * H
    hd.attrs["Redshift"] = z
    hd.attrs["HubbleParam"] = H
    hd.attrs["Time"] = 1.0 / (1.0 + z)
    hd.attrs["Omega0"] = 0.3089
    hd.attrs["OmegaLambda"] = 0.6911
    if h_free:
        hd.attrs["HFreeUnits"] = H
    hd.attrs["NumPart_ThisFile"] = np.array([0, npart, 0, 0, 0, 0], dtype=np.int64)
    hd.attrs["NumPart_Total"] = np.array([0, npart, 0, 0, 0, 0], dtype=np.int64)
    hd.attrs["MassTable"] = np.array([0, 1.0 if h_free else MP_RAW, 0, 0, 0, 0])
    return hd


class Sim:
    """Builds the simulation under 'root/name' and keeps Python's copy of it."""

    def __init__(self, root, name="HALOS-Dark", seed=5):
        import h5py
        from scipy import ndimage
        self.sim = root / name
        rng = np.random.default_rng(seed)
        g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
        rho = np.exp(1.6 * g / g.std())
        self.rho = (rho / rho.mean()).astype(np.float32)
        r = self.rho
        streams = np.where(r < 1.0, 1.0, 1.0 + 2.0 * np.floor(r ** 1.3)).astype(np.float32)
        streams[(r > 0.8) & (r < 1.0)] = 1.0005          # inside the single-stream tolerance
        hidden = np.zeros(r.shape, np.float32)
        hide = (r < 1.0) & (rng.random(r.shape) < 0.01)
        hidden[hide] = 1.0                                   # bit 1: a fold the count misses
        cls = np.zeros(r.shape, np.float32)
        cls[(r > 0.7) & (r <= 1.0)] = 1 << 2                # k = 0
        cls[r > 1.0] = (1 << 2) | (1 << 3)                   # k = 1
        cls[r > 3.0] = (1 << 3) | (1 << 4)                   # k = 2
        cls[r > 10.0] = (1 << 5) | 3                         # k = 3 with both parity bits
        self.streams, self.hidden, self.cls = streams, hidden, cls
        cell_streams = np.where(r < 1.0, 1, np.minimum(1 + np.floor(r), 40)).astype(np.float32)
        self.cell_streams = cell_streams
        sd = self.sim / f"snapdir_{SNAP:03d}"
        sd.mkdir(parents=True)
        r.tofile(sd / "ps_output.a_den")
        streams.tofile(sd / "ps_output.a_streams")
        hidden.tofile(sd / "ps_output.a_hidden_streams")
        cls.tofile(sd / "ps_output.causticClass")
        cell_streams.tofile(sd / "ps_output.a_cellStreams")
        # groups where the density is high
        w = r.astype(np.float64).ravel() ** 3
        ng = 500
        cells = rng.choice(N ** 3, size=ng, p=w / w.sum())
        ijk = np.stack(np.unravel_index(cells, (N, N, N)), axis=1)
        cell = BOX / N
        gpos_mpc = (ijk + rng.random((ng, 3))) * cell
        glen = np.floor(30 * (1 - rng.random(ng)) ** (-1.0 / 0.9)).astype(np.int64)
        glen = np.minimum(glen, 20000)
        gpos = (gpos_mpc * 1000.0 * H).astype(np.float32)
        gmass = (glen * MP_RAW).astype(np.float32)
        m200c = (0.8 * gmass).astype(np.float32)
        m200m = (1.1 * m200c).astype(np.float32)
        # R200c from M200c at z = 0.5 (ckpc/h), any monotone law will do; a few groups without one
        r200c = (300.0 * (m200c / 100.0) ** (1.0 / 3.0)).astype(np.float32)
        r200c[rng.random(ng) < 0.04] = 0.0
        r200m = (1.3 * r200c).astype(np.float32)
        sub_pos, sub_len, sub_grnr, first = [], [], [], []
        for gi in range(ng):
            first.append(len(sub_len))
            nsat = int(rng.integers(0, 3))
            cl = int(glen[gi] * 0.8) if nsat else int(glen[gi] * 0.95)
            sub_pos.append(gpos[gi])
            sub_len.append(cl)
            sub_grnr.append(gi)
            for _ in range(nsat):
                off = (rng.standard_normal(3) * 300.0).astype(np.float32)
                sub_pos.append(((gpos[gi] + off) % np.float32(BOX * 1000.0 * H)).astype(np.float32))
                sub_len.append(max(1, int(glen[gi] * 0.08)))
                sub_grnr.append(gi)
        sub_pos = np.array(sub_pos, np.float32)
        sub_len = np.array(sub_len, np.int64)
        sub_grnr = np.array(sub_grnr, np.int64)
        sub_mass = (sub_len * MP_RAW).astype(np.float32)
        first = np.array(first, np.int64)
        ns = len(sub_len)
        self.G = dict(GroupPos=gpos, GroupLen=glen.astype(np.int32), GroupMass=gmass, Group_M_Crit200=m200c,
                      Group_M_Mean200=m200m, Group_R_Crit200=r200c, Group_R_Mean200=r200m,
                      GroupFirstSub=first.astype(np.int32))
        self.S = dict(SubhaloPos=sub_pos, SubhaloLen=sub_len.astype(np.int32), SubhaloMass=sub_mass,
                      SubhaloGrNr=sub_grnr.astype(np.int32))
        lt = lambda v: np.column_stack([np.zeros_like(v), v, np.zeros((len(v), 4), v.dtype)])
        self.G["GroupLenType"] = lt(glen.astype(np.int32))
        self.G["GroupNsubs"] = np.diff(np.append(first, ns)).astype(np.int32)
        self.S["SubhaloLenType"] = lt(sub_len.astype(np.int32))
        self.first = first
        gd = self.sim / f"groups_{SNAP:03d}"
        gd.mkdir()
        for k, (gs, ss) in enumerate(((slice(0, ng // 3), slice(0, ns // 2)), (slice(ng // 3, ng), slice(ns // 2, ns)))):
            with h5py.File(gd / f"fof_subhalo_tab_{SNAP:03d}.{k}.hdf5", "w") as f:
                write_header(f, ZOF[SNAP])
                gg, s = f.create_group("Group"), f.create_group("Subhalo")
                for name, v in self.G.items():
                    gg[name] = v[gs]
                for name, v in self.S.items():
                    s[name] = v[ss]
        # the particles in FoF-group order: each group's members about its centre, then the field
        nfof = int(glen.sum())
        sig = 300.0
        rng2 = np.random.default_rng(seed + 1000)
        shape = []                                           # each group an ellipsoid (1.7 : 1 : 0.55) turned at random
        for gi in range(ng):
            q, _ = np.linalg.qr(rng2.standard_normal((3, 3)))
            shape.append(np.diag([1.7, 1.0, 0.55]) @ q.T)
        self.group_axes = np.array(shape)
        parts = [(gpos[gi].astype(np.float64) + (rng.standard_normal((glen[gi], 3)) * sig) @ shape[gi]) for gi in range(ng)]
        field = rng.random((FIELD_PARTICLES, 3)) * BOX * 1000.0 * H
        xyz = np.mod(np.concatenate(parts + [field]), BOX * 1000.0 * H).astype(np.float32)
        self.particles, self.n_fof = xyz, nfof
        cut = len(xyz) // 3 + 17
        for k, sl in enumerate((slice(0, cut), slice(cut, len(xyz)))):
            with h5py.File(sd / f"snap_{SNAP:03d}.{k}.hdf5", "w") as f:
                write_header(f, ZOF[SNAP], npart=sl.stop - sl.start)
                f.create_group("PartType1")["Coordinates"] = xyz[sl]
        with h5py.File(sd / f"combined_{SNAP:03d}.hdf5", "w") as f:
            write_header(f, ZOF[SNAP], h_free=True, npart=len(xyz))
        # headers of the other tree snapshots (the redshifts)
        for s in TREE_SNAPS[1:]:
            d = self.sim / f"snapdir_{s:03d}"
            d.mkdir()
            with h5py.File(d / f"combined_{s:03d}.hdf5", "w") as f:
                write_header(f, ZOF[s], h_free=True)
        self.trees = self._trees(rng, ns, sub_mass, sub_pos, sub_len, sub_grnr, first)
        self._track_columns(rng2, sub_pos)
        # a second snapshot with grids (the branches' earlier positions meet another field there)
        g2 = ndimage.gaussian_filter(rng2.standard_normal((N, N, N)), 2.0, mode="wrap")
        rho2 = np.exp(1.2 * g2 / g2.std())
        self.rho2 = (rho2 / rho2.mean()).astype(np.float32)
        self.rho2.tofile(self.sim / f"snapdir_{GRID2:03d}" / "ps_output.a_den")

    # ---------------------------------------------------------------------------------------------------------- trees
    def _trees(self, rng, ns, sub_mass, sub_pos, sub_len, sub_grnr, first):
        """Per subhalo at SNAP a tree: its main branch (mass histories that dip and recover, some short), secondaries
        merging into it with branches of 1-3 snapshots whose mass may peak in the past. Written depth first in two
        chunks. Returns Python's copy: per subhalo (snaps, masses) of the main branch and the mergers (snap, ratio)."""
        import h5py
        subf_at = {s: 0 for s in TREE_SNAPS}
        subf_at[SNAP] = ns
        trees = []
        info = []
        for s in range(ns):
            length = int(rng.integers(2, len(TREE_SNAPS) + 1)) if rng.random() < 0.85 else int(rng.integers(1, 4))
            snaps = list(TREE_SNAPS[:length])
            if length > 5 and rng.random() < 0.3:
                del snaps[3]                                   # a skipped snapshot
            m0 = float(sub_mass[s])
            masses = [m0]
            for _ in snaps[1:]:
                masses.append(masses[-1] * float(rng.uniform(0.55, 1.08)))
            nodes = [dict(snap=sn, mass=m, children=[]) for sn, m in zip(snaps, masses)]
            for a, b in zip(nodes, nodes[1:]):
                a["children"].append(b)
            mergers = []
            for d in range(len(nodes) - 1):
                for _ in range(int(rng.integers(0, 3))):
                    sec_snaps = [x for x in TREE_SNAPS if x <= nodes[d + 1]["snap"]][:int(rng.integers(1, 4))]
                    sm = nodes[d + 1]["mass"] * float(rng.uniform(0.02, 0.9))
                    sec = [dict(snap=x, mass=sm * (0.8 ** j), children=[]) for j, x in enumerate(sec_snaps)]
                    if len(sec) > 1 and rng.random() < 0.5:
                        sec[1]["mass"] = sec[0]["mass"] * float(rng.uniform(1.1, 2.0))
                    for a, b in zip(sec, sec[1:]):
                        a["children"].append(b)
                    nodes[d]["children"].append(sec[0])
                    peak = max(range(len(sec)), key=lambda j: (sec[j]["mass"], -j))
                    m_main = next((n["mass"] for n in nodes if n["snap"] == sec[peak]["snap"]), nodes[d + 1]["mass"])
                    mergers.append((nodes[d]["snap"], sec[peak]["mass"] / m_main))
            info.append(dict(snaps=np.array(snaps), mass=np.array(masses), mergers=mergers))
            trees.append((s, nodes[0]))
        rows = []

        def visit(node, desc, root_s):
            node["sid"] = len(rows)
            rows.append(node)
            if node["snap"] == SNAP:
                node["subf"] = root_s
            else:
                node["subf"] = subf_at[node["snap"]]
                subf_at[node["snap"]] += 1
            for c in node["children"]:
                visit(c, node, root_s)

        chunks = [[], []]
        for s, root in trees:
            start = len(rows)
            visit(root, None, s)
            chunks[0 if s % 3 else 1].append((start, len(rows)))
        sels = [[rows[i] for a, b in ranges for i in range(a, b)] for ranges in chunks]
        self._sels = sels
        ids, base = {}, 10_000
        for sel in sels:                                     # IDs run on in row order within a chunk
            for j, node in enumerate(sel):
                ids[id(node)] = base + j
            base += len(sel) + 1000
        id_at_snap = {node["subf"]: ids[id(node)] for node in rows if node["snap"] == SNAP}
        td = self.sim / "Merger Trees"
        td.mkdir()
        for k, sel in enumerate(sels):
            n = len(sel)
            row0 = ids[id(sel[0])]
            fp = np.full(n, -1, np.int64)
            npg = np.full(n, -1, np.int64)
            for j, node in enumerate(sel):
                ch = node["children"]
                if ch:
                    fp[j] = ids[id(ch[0])]
                    for a, b in zip(ch, ch[1:]):
                        npg[ids[id(a)] - row0] = ids[id(b)]
            snapn = np.array([node["snap"] for node in sel], np.int16)
            subf = np.array([node["subf"] for node in sel], np.int64)
            mass = np.array([node["mass"] for node in sel], np.float32)
            at0 = snapn == SNAP
            gr = np.where(at0, sub_grnr[np.where(at0, subf, 0)], -1).astype(np.int32)
            sid = np.array([ids[id(node)] for node in sel], np.int64)
            first_id = np.array([id_at_snap[int(first[sub_grnr[node["subf"]]])] if node["snap"] == SNAP else -1
                                 for node in sel], np.int64)
            with h5py.File(td / f"tree_extended.{k}.hdf5", "w") as f:
                f["SubhaloID"] = sid
                f["SubhaloIDRaw"] = snapn.astype(np.int64) * 1_000_000_000_000 + subf
                f["FirstProgenitorID"] = fp
                f["NextProgenitorID"] = npg
                f["SnapNum"] = snapn
                f["SubfindID"] = subf
                f["SubhaloMass"] = mass
                f["SubhaloGrNr"] = gr
                f["FirstSubhaloInFOFGroupID"] = first_id
                pos = np.zeros((n, 3), np.float32)
                ln = np.zeros(n, np.int32)
                pos[at0] = sub_pos[subf[at0]]
                ln[at0] = sub_len[subf[at0]]
                f["SubhaloPos"] = pos
                f["SubhaloLen"] = ln
                g = np.where(at0, gr, 0)
                for col in ("GroupPos", "GroupLen", "GroupMass", "Group_M_Crit200", "Group_M_Mean200", "Group_R_Crit200",
                            "Group_R_Mean200"):
                    v = self.G[col][g]
                    v = np.where(at0[:, None] if v.ndim > 1 else at0, v, 0).astype(self.G[col].dtype)
                    f[col] = v
        return info

    def _track_columns(self, rng, sub_pos):
        """What 'lamina halos' reads along a branch: every node's position (a walk back from its descendant's), its
        half-mass radius and spin, R200c, and each node before SNAP its own FoF central. Kept per node as 'pos'."""
        import h5py
        boxh = np.float32(BOX * 1000.0 * H)
        for k, sel in enumerate(self._sels):
            for node in sel:                                 # depth first: a node before its progenitors
                if node["snap"] == SNAP:
                    node["pos"] = sub_pos[node["subf"]].astype(np.float32)
                for c in node["children"]:
                    c["pos"] = ((node["pos"] + rng.normal(scale=150.0, size=3)) % boxh).astype(np.float32)
            n = len(sel)
            with h5py.File(self.sim / "Merger Trees" / f"tree_extended.{k}.hdf5", "r+") as f:
                at0 = f["SnapNum"][()] == SNAP
                f["SubhaloPos"][...] = np.array([node["pos"] for node in sel], np.float32)
                fid = f["FirstSubhaloInFOFGroupID"][()]
                f["FirstSubhaloInFOFGroupID"][...] = np.where(at0, fid, f["SubhaloID"][()])
                mass = np.array([node["mass"] for node in sel], np.float64)
                r200 = f["Group_R_Crit200"][()]
                f["Group_R_Crit200"][...] = np.where(at0, r200, 300.0 * (0.8 * mass / 100.0) ** (1 / 3)).astype(np.float32)
                m200m = f["Group_M_Mean200"][()]          # each earlier node its own group's central: M200m ~ its mass
                f["Group_M_Mean200"][...] = np.where(at0, m200m, 1.15 * mass).astype(m200m.dtype)
                f["SubhaloHalfmassRad"] = (60.0 * (mass / 100.0) ** (1 / 3) * rng.uniform(0.7, 1.3, n)).astype(np.float32)
                f["SubhaloSpin"] = (rng.standard_normal((n, 3)) * 100.0).astype(np.float32)
