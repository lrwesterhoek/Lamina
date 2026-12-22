"""A small box in Quijote's own on-disk format, for tests/py_lamina_quijote_test.py.

Snapshots/<cosmology>/<realization>/{ICs/ics.K.hdf5, snapdir_NNN/snap_NNN.K.hdf5}: CDM only (PartType1), positions
float32 in kpc/h, velocities float32 in Gadget's units, IDs uint32 from 1 in 2LPTic's order (its glass file is tiled
GlassTileFac^3 times), the mass in the header, 8 files. The snapshots are compressed as Quijote's are since 2023:
HDF5's Blosc filter (transpose + zstd). 'binary' writes the same particles as Gadget's own binary files instead.
The particles follow plane waves that grow with the scale factor, with linear theory's velocities for those displacements,
so that a snapshot at any redshift can be made from the initial grid alone."""
import os
import struct

import h5py
import numpy as np

REDSHIFTS = {0: 3.0, 1: 2.0, 2: 1.0, 3: 0.5, 4: 0.0}


def lattice(n, tiles, box, inside="xyz", among="xyz"):
    """The initial grid in 2LPTic's order: tile by tile, z fastest within a tile and among the tiles; or with the axes in
    another order, slowest first; "random" inside: in none."""
    m = n // tiles
    t = np.stack(np.meshgrid(*[np.arange(tiles)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
    c = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(1, -1, 3)
    if inside == "random":                                  # a start file in no order: the same in every tile
        return ((t * m + c[:, np.random.default_rng(5).permutation(m ** 3)]).reshape(-1, 3)) * (box / n)
    t, c = (d[..., [order.index(k) for k in "xyz"]] for d, order in ((t, among), (c, inside)))
    return ((t * m + c).reshape(-1, 3)) * (box / n)


def particles(q, box, a, amp, omega_m):
    """Positions q + a psi (kpc/h) and Gadget's velocities, a H f a psi / sqrt(a) (km/s), at the scale factor a."""
    k = 2 * np.pi / box
    psi = amp / k * np.stack([np.sin(k * q[:, 0]) + 0.4 * np.sin(2 * k * q[:, 1] + 0.3),
                              np.sin(k * q[:, 1] + 1.0) + 0.3 * np.sin(2 * k * q[:, 2]),
                              np.sin(k * q[:, 2] + 2.0) + 0.3 * np.sin(2 * k * q[:, 0])], -1)
    x = (q + a * psi) % box
    x = np.where(x >= np.float32(box), 0.0, x).astype("<f4")
    x[x >= np.float32(box)] = 0
    e2 = omega_m / a ** 3 + 1 - omega_m
    hf = 0.1 * np.sqrt(e2) * (omega_m / a ** 3 / e2) ** 0.55       # H f in km/s per kpc/h
    return x, (a * hf * a * psi / np.sqrt(a)).astype("<f4")


def header(n_file, n_total, nfiles, box, a, mass, omega_m, h, nu=0, nu_total=0):
    return dict(NumPart_ThisFile=np.array([0, n_file, nu, 0, 0, 0], "i4"),
                NumPart_Total=np.array([0, n_total, nu_total, 0, 0, 0], "u4"),
                NumPart_Total_HighWord=np.zeros(6, "u4"),
                MassTable=np.array([0, mass, 0.01 * mass if nu_total else 0, 0, 0, 0], "f8"),
                Time=a, Redshift=1 / a - 1, BoxSize=float(box), NumFilesPerSnapshot=np.int32(nfiles),
                Omega0=omega_m, OmegaLambda=1 - omega_m, HubbleParam=h, Flag_Sfr=np.int32(0), Flag_Cooling=np.int32(0),
                Flag_StellarAge=np.int32(0), Flag_Metals=np.int32(0), Flag_Feedback=np.int32(0),
                Flag_DoublePrecision=np.int32(0), Flag_IC_Info=np.int32(0))


def write_hdf5(path, head, x, v, ids, blosc):
    """The first NumPart_ThisFile[1] particles are cold dark matter, the rest neutrinos (PartType2)."""
    kw = {}
    if blosc:
        import hdf5plugin
        kw = dict(hdf5plugin.Blosc(cname="zstd", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
    with h5py.File(path, "w") as f:
        g = f.create_group("Header")
        for k, val in head.items():
            g.attrs[k] = val
        n = int(head["NumPart_ThisFile"][1])
        for t, part in ((1, slice(0, n)), (2, slice(n, None))):
            for name, d in (("Coordinates", x[part]), ("Velocities", v[part]), ("ParticleIDs", ids[part])):
                if len(d):
                    chunks = dict(chunks=(min(4096, len(d)),) + d.shape[1:]) if blosc else {}
                    f.create_dataset(f"PartType{t}/{name}", data=d, **kw, **chunks)


def binary_header(head, order="<"):
    npart = head["NumPart_ThisFile"]
    raw = struct.pack(order + "6i6ddd2i6Ii i4d2i6Ii".replace(" ", ""), *map(int, npart), *head["MassTable"], head["Time"],
                      head["Redshift"], 0, 0, *map(int, head["NumPart_Total"]), 0, int(head["NumFilesPerSnapshot"]),
                      head["BoxSize"], head["Omega0"], head["OmegaLambda"], head["HubbleParam"], 0, 0,
                      *map(int, head["NumPart_Total_HighWord"]), 0)
    return raw + b"\0" * (256 - len(raw))


def write_binary(path, head, x, v, ids, fmt=1, order="<"):
    """Gadget's binary format 1 or 2 (4-letter block names), in either byte order."""
    raw = binary_header(head, order)
    with open(path, "wb") as f:
        for name, data in ((b"HEAD", raw), (b"POS ", x.astype(order + "f4").tobytes()),
                           (b"VEL ", v.astype(order + "f4").tobytes()), (b"ID  ", ids.astype(order + "u4").tobytes())):
            if fmt == 2:
                f.write(struct.pack(order + "i4sii", 8, name, len(data) + 8, 8))
            f.write(struct.pack(order + "i", len(data)) + data + struct.pack(order + "i", len(data)))


def make(root, cosmology="fiducial", realization="0", n=16, tiles=2, box=1.0e6, omega_m=0.3175, h=0.6711, snaps=(2, 4),
         nfiles=8, amp=0.06, kind="hdf5", ics_kind=None, blosc=True, fmt=1, order="<", shuffle=True, ics=True, ics_dir="ICs",
         redshifts=REDSHIFTS, single=False, inside="xyz", among="xyz", neutrinos=False, shift=0.0, kms=False):
    """Writes the box; returns (folder, ids-ordered lattice sites in kpc/h). amp: the waves' slope at z = 0 (they fold above
    1; 0.06 moves particles some 10 Mpc/h, as a real box's are). neutrinos: as many of them, their IDs after the others, or
    ("tiles") both kinds numbered tile by tile, as 2LPTic does from one start file with both. shift: the grid's, in cells.
    kms: velocities in km/s, not in Gadget's units."""
    folder = os.path.join(root, cosmology, str(realization))
    q = lattice(n, tiles, box, inside, among)
    q = q + shift * box / n
    ids = np.arange(1, n ** 3 + 1, dtype="<u4")
    beside = n ** 3
    if neutrinos == "tiles":
        beside = (n // tiles) ** 3
        ids = (ids + (ids - 1) // beside * beside).astype("<u4")
    rho = 27.7536627e-9                                     # 1e10 Msun/h per (kpc/h)^3
    mass = omega_m * rho * box ** 3 / n ** 3

    def write(base, a, k, comp):
        x, v = particles(q, box, a, amp, omega_m)
        if kms:
            v = (v * np.sqrt(a)).astype("<f4")
        rng = np.random.default_rng(int(a * 1000))
        perm = rng.permutation(n ** 3) if shuffle else np.arange(n ** 3)
        parts = np.array_split(perm, 1 if single else nfiles)
        for i, p in enumerate(parts):
            xp, vp, ip = x[p], v[p], ids[p]
            if neutrinos:                                   # as many, anywhere
                xp = np.concatenate([xp, rng.uniform(0, box, xp.shape).astype("<f4")])
                vp = np.concatenate([vp, rng.normal(0, 1000, vp.shape).astype("<f4")])
                ip = np.concatenate([ip, ip + beside])
            head = header(len(p), n ** 3, len(parts), box, a, mass, omega_m, h, len(ip) - len(p), (len(ip) > len(p)) * n ** 3)
            name = base + ("" if len(parts) == 1 else f".{i}") + (".hdf5" if k == "hdf5" else "")
            if k == "hdf5":
                write_hdf5(name, head, xp, vp, ip, comp)
            else:
                write_binary(name, head, xp, vp, ip, fmt, order)

    if ics:
        os.makedirs(os.path.join(folder, ics_dir), exist_ok=True)
        write(os.path.join(folder, ics_dir, "ics"), 1 / 128, ics_kind or kind, False)   # not compressed in Quijote either
    for s in snaps:
        os.makedirs(os.path.join(folder, f"snapdir_{s:03d}"), exist_ok=True)
        write(os.path.join(folder, f"snapdir_{s:03d}", f"snap_{s:03d}"), 1 / (1 + redshifts[s]), kind, blosc)
    return folder, q
