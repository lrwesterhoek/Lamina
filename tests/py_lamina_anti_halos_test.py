"""lamina anti-halos (src/analysis/tools/tool_antihalos.cc, fof.cc): a DMO run against its mirror universe, on a mock
pair (one displacement field added to and taken from a 32^3 lattice) with NumPy and scipy's k-d tree as the reference.
  * halos: the friends-of-friends groups of the mirror (sizes, members through centres and masses) == the connected
    pairs of a periodic k-d tree, with a group across the box edge; particle order in the file does not matter.
  * anti-halos: each grid point goes to the nearest particle's halo (volume, density, centre, axes); the halo's, the
    Lagrangian patch's axes and the alignments from second moments.
  * the cross-correlation (-1 on large scales), the spherical model's constants, the volume above each mass.
  * voids: spheres put on anti-halos match them, ones elsewhere do not; the overlaps by counting grid points.
  * history: two run folders, the same particles in an earlier snapshot.
  * the same table with 1 and 4 threads, with other first IDs and from the snapshots of the other codes; refusals (not a
    mirror, another time or box, no lattice, a catalogue of another redshift or of the mirror).
  * plot_anti_halos.py draws the table.
Usage:  python3 tests/py_lamina_anti_halos_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy, scipy)"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok as check, setup, summary

TMP = Path(setup("lamina_anti_"))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
except ImportError as e:
    print(f"SKIP: needs h5py, numpy and scipy ({e})")
    sys.exit(0)

N, BOX, H, OM = 32, 40.0, 0.6774, 0.3089
SITES = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), -1).reshape(-1, 3) * BOX / N
MIN_PART, SHAPE_PART, LINK = 20, 40, 0.35      # (Zel'dovich pancakes: thinner than haloes)


def displacement(seed=1):
    """a random gradient field on the lattice: smooth enough that its collapsed regions are well-populated groups"""
    k = 2 * np.pi * np.fft.fftfreq(N, d=BOX / N)
    K = np.stack(np.meshgrid(k, k, k[:N // 2 + 1], indexing="ij"))
    k2 = (K ** 2).sum(0)
    k2[0, 0, 0] = 1
    dk = np.fft.rfftn(np.random.default_rng(seed).normal(size=(N,) * 3)) * k2 ** -0.1 * np.exp(-k2 * 1.6 ** 2 / 2)
    dk[0, 0, 0] = 0
    psi = np.stack([np.fft.irfftn(1j * K[d] / k2 * dk, s=(N,) * 3, axes=(0, 1, 2)) for d in range(3)], -1).reshape(-1, 3)
    return psi / psi.std()


def write(path, x, a, shuffle=0, box=BOX, ids=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.arange(len(x)) if ids is None else ids
    o = np.random.default_rng(shuffle).permutation(len(x)) if shuffle else np.arange(len(x))
    with h5py.File(path, "w") as f:
        h = f.create_group("Header")
        for k, v in (("BoxSize", box), ("Time", a), ("HubbleParam", H), ("Omega0", OM)):
            h.attrs[k] = v
        f["PartType1/Coordinates"] = x[o].astype(np.float32)
        f["PartType1/ParticleIDs"] = ids[o].astype(np.uint32) + 1
    return path


def run(*args, threads=None):
    env = dict(os.environ, **({"OMP_NUM_THREADS": str(threads)} if threads else {}))
    p = subprocess.run([str(LAMINA), "anti-halos", *map(str, args)], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


def table(path):
    out = {}
    with h5py.File(path) as f:
        f.visititems(lambda k, d: out.__setitem__(k, d[()]) if isinstance(d, h5py.Dataset) else None)
        out.update({"@" + k: v for k, v in f.attrs.items()})
    return out


def wrap(d):
    return d - BOX * np.round(d / BOX)


def ellipsoid(p):
    """centre, semi-axes sqrt(5 lambda) descending and their directions (rows) of a periodic point set, its points
    taken nearest to the set's centre (found once about its first point)"""
    ref = p[0] + wrap(p - p[0]).mean(0)
    d = wrap(p - ref)
    c = d.mean(0)
    w, v = np.linalg.eigh(np.cov((d - c).T, bias=True))
    return np.mod(ref + c, BOX), np.sqrt(5 * w[::-1].clip(0)), v[:, ::-1].T


psi = displacement()
xa = {a: np.mod(SITES + s * psi, BOX).astype(np.float32) for a, s in ((1.0, 1.9), (0.5, 0.95))}
xb = {a: np.mod(SITES - s * psi, BOX).astype(np.float32) for a, s in ((1.0, 1.9), (0.5, 0.95))}
for d in (*xa.values(), *xb.values()):
    d[d >= BOX] = 0
A, B = TMP / "dmo", TMP / "mirror"
for i, a in enumerate((0.5, 1.0)):
    write(A / f"output/snapshot_{i:03d}.hdf5", xa[a], a, shuffle=1 + i)
    write(B / f"output/snapshot_{i:03d}.hdf5", xb[a], a, shuffle=7 + i)

# ---- the reference ----
link = LINK * BOX / N
pairs = cKDTree(xb[1.0].astype(float), boxsize=BOX).query_pairs(link, output_type="ndarray")
lab = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(N ** 3,) * 2), directed=False)[1]
size = np.bincount(lab)
lowest = np.full(len(size), N ** 3)
np.minimum.at(lowest, lab, np.arange(N ** 3))
groups = [g for g in np.lexsort((lowest, -size)) if size[g] >= MIN_PART]
members = [np.flatnonzero(lab == g) for g in groups]
halo_of = np.full(N ** 3, -1)
for h, q in enumerate(members):
    halo_of[q] = h
gp = (np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * BOX / N


def sample_points():
    """One point at random in every cell of the region grid, from the cell's number (splitmix64), as the tool takes them."""
    s, u = np.arange(N ** 3, dtype=np.uint64), []
    with np.errstate(over="ignore"):
        for _ in range(3):
            s = s + np.uint64(0x9e3779b97f4a7c15)
            z = (s ^ (s >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
            u.append(((z ^ (z >> np.uint64(31))) >> np.uint64(11)) * 2.0 ** -53)
    return gp + (np.stack(u, 1) - 0.5) * BOX / N


sp = sample_points()


def region_labels(x):
    return halo_of[cKDTree(x.astype(float), boxsize=BOX).query(np.mod(sp, BOX))[1]]


reg = region_labels(xa[1.0])
nh = len(groups)
edge = sum(np.ptp(xb[1.0][q], axis=0).max() > BOX / 2 for q in members)
check(f"the mock mirror has groups to test on ({nh}, {edge} across the box edge, the largest {size.max()} particles)",
      nh >= 10 and edge >= 1 and size.max() > 200)

# ---- the voids' catalogue: three spheres on anti-halos, two where the box has none ----
cells = np.bincount(reg[reg >= 0], minlength=nh)
big = np.argsort(-cells)[:3]
want_e = [ellipsoid(sp[reg == h]) for h in range(nh)]
centres = np.array([want_e[h][0] for h in big])
radii = np.cbrt(3 * cells[big] / (4 * np.pi))                                   # in cells
free = np.array([(np.abs(wrap(p - np.array([want_e[h][0] for h in range(nh)]))).max(1)).min() for p in gp])
spare = gp[np.argsort(-free)[[0, 60]]]
void_c = np.vstack([np.floor(centres / BOX * N), np.floor(spare / BOX * N)]).astype(int)
void_r = np.concatenate([radii, [1.6, 1.6]])
VOIDS = TMP / "voids.h5"
with h5py.File(VOIDS, "w") as f:
    f.attrs["box_mpc"], f.attrs["cell_mpc"] = BOX / H, BOX / H / N
    g = f.create_group("voids")
    nv = len(void_r) + 2                    # and one unresolved, one overlapping: both left out
    g["coords"] = np.vstack([void_c, void_c[:2]]).astype(np.int64)
    g["r_v_cells"] = np.concatenate([void_r, void_r[:2]])
    g["semi_axes"] = np.tile(np.float32([3, 2, 1]), (nv, 1))
    g["orientations"] = np.tile(np.float32([0, 0, 1, 1, 0, 0, 0, 1, 0]), (nv, 1))      # columns: y, z, x
    g["well_resolved"] = np.uint8([1] * (nv - 2) + [0, 1])
    g["distinct"] = np.uint8([1] * (nv - 2) + [1, 0])
    g["delta_values"] = np.full(nv, -0.7, np.float32)

args = ("--link", LINK, "--min-particles", MIN_PART, "--shape-particles", SHAPE_PART, "--min-count", 2, "--voids", VOIDS, "--n-random", 4)
rc, log = run(A, B, "-o", TMP / "t.h5", *args, "--labels", TMP / "labels.i32")
check("two run folders: exit 0", rc == 0, log[-600:])
if rc != 0:
    sys.exit(summary())
t = table(TMP / "t.h5")

# ---- halos ----
mpc = 1 / H
mp = OM * 2.77536627e11 * H * H * (BOX * mpc) ** 3 / N ** 3
check("halos == the k-d tree's connected pairs: counts and sizes in order", np.array_equal(t["n_particles"], size[groups]),
      f"{t['n_particles'][:8]} against {size[groups][:8]}")
check("halo masses (Msun)", np.allclose(t["mass_msun"], size[groups] * mp, rtol=1e-12))


def compare(name, want, tol=2e-4):
    c = np.abs(wrap(t[name + "_centre_mpc"] / mpc - np.array([w[0] for w in want]))).max()
    ax = np.array([w[1] for w in want])
    da = np.abs(t[name + "_axes_mpc"] / mpc - ax).max()
    # the directions of the axes that are not degenerate
    ok = (ax[:, 0] > 1.05 * ax[:, 1]) & (size[groups] >= SHAPE_PART)
    dots = np.abs(np.einsum("ij,ij->i", t[name + "_directions"][:, 0], np.array([w[2][0] for w in want])))
    return c < tol and da < tol and ok.sum() > 3 and dots[ok].min() > 1 - 1e-4, f"centre {c:.2g}, axes {da:.2g}, major {dots[ok].min():.6f}"


want_h = [ellipsoid(xb[1.0][q].astype(float)) for q in members]
want_p = [ellipsoid(SITES[q]) for q in members]
check("the halos' centres, semi-axes and directions from their second moments", *compare("halo", want_h))
check("the Lagrangian patches'", *compare("patch", want_p))

# ---- anti-halos ----
labels = np.fromfile(TMP / "labels.i32", np.int32)
check("each sampled point has the halo of the particle nearest to it", np.array_equal(labels, reg),
      f"{(labels != reg).sum()} of {reg.size} differ")
check("the anti-halos' volumes and mean densities",
      np.allclose(t["anti_volume_mpc3"], cells * (BOX * mpc / N) ** 3)
      and np.allclose(t["anti_density"], size[groups] / cells, rtol=1e-12))
check("the anti-halos' centres, semi-axes and directions", *compare("anti", want_e))
s = size[groups] >= SHAPE_PART
s &= cells >= SHAPE_PART
dots = np.array([[abs(want_e[h][2][k] @ want_h[h][2][k]) for h in range(nh)] for k in (0, 2)])
check("|cos| between anti-halo and halo axes; NaN below --shape-particles",
      np.allclose(t["cos_major_anti_halo"][s], dots[0][s], atol=2e-3) and np.allclose(t["cos_minor_anti_halo"][s], dots[1][s], atol=2e-3)
      and np.isnan(t["cos_major_anti_halo"][~s]).all() and np.array_equal(t["shaped"].astype(bool), s))
m0 = MIN_PART * mp
v0 = cells.sum() / N ** 3
check("the volume and mass fractions above the smallest mass",
      np.isclose(t["cumulative_volume_fraction"][0], v0) and np.isclose(t["cumulative_mass_fraction"][0], size[groups].sum() / N ** 3))
e = t["mass_edges_msun"]
k = np.searchsorted(e, t["mass_msun"], side="right") - 1
med = [np.median(t["anti_density"][k == b]) if (k == b).sum() >= 2 else np.nan for b in range(len(e))]
check("median density per mass bin", np.allclose(t["bin_anti_density"][:, 1], med, equal_nan=True), f"{t['bin_anti_density'][:, 1]} {med}")

# ---- the spherical model, the cross-correlation ----
dl = 0.15 * (12 * np.pi) ** (2 / 3)
eta = np.linspace(1e-3, 6, 2000001)
i = np.argmin(np.abs(0.15 * (6 * (np.sinh(eta) - eta)) ** (2 / 3) - dl))
rho = 4.5 * (np.sinh(eta[i]) - eta[i]) ** 2 / (np.cosh(eta[i]) - 1) ** 3
check(f"the spherical model: linear contrast {dl:.4f}, the void's density {rho:.4f}",
      np.isclose(t["@delta_collapse"], dl) and np.isclose(t["@spherical_density"], rho, atol=1e-5))


def mesh(x):
    u = x.astype(float) / BOX * N - 0.5
    lo = np.floor(u).astype(int)
    f = u - lo
    d = np.zeros((N,) * 3)
    for c in range(8):
        b = np.array([c & 1, c >> 1 & 1, c >> 2 & 1])
        np.add.at(d, tuple(((lo + b) % N).T), np.prod(np.where(b, f, 1 - f), axis=1))
    return np.fft.fftn(d - 1)


fa, fb = mesh(xa[1.0]), mesh(xb[1.0])
q = np.fft.fftfreq(N) * N
win = np.prod(np.meshgrid(*[np.sinc(q / N)] * 3, indexing="ij"), axis=0) ** 4         # cloud-in-cell, squared
q = np.sqrt(sum(x ** 2 for x in np.meshgrid(q, q, q, indexing="ij")))
r = []
for lo in range(4):
    b = (q >= lo + 0.5) & (q < lo + 1.5)
    pa, pb, pc = [(u[b] / win[b]).sum() for u in (abs(fa) ** 2, abs(fb) ** 2, (fa * fb.conj()).real)]
    r.append(pc / np.sqrt(pa * pb))
check(f"the cross-correlation per |k| shell ({r[0]:+.3f} at the box's own scale)",
      np.allclose(t["cross_correlation"][:4], r, atol=1e-5) and r[0] < -0.9, f"{t['cross_correlation'][:4]} {r}")

# ---- voids ----
who = t["voids/anti_halo"]
check("voids: the unresolved and the overlapping one left out", len(who) == len(void_r) and np.array_equal(t["voids/catalogue_row"], np.arange(len(void_r))))
check("voids put on anti-halos match them, the others do not", np.array_equal(who[:3], big) and t["voids/matched"][:3].all()
      and not t["voids/matched"][3:].any(), f"{who} {t['voids/jaccard']} {t['voids/matched']}")
jac = []
for c, rr in zip(void_c, void_r):
    inside = (wrap(gp - (c + 0.5) * BOX / N) ** 2).sum(1) <= (rr * BOX / N) ** 2
    n_in = np.bincount(reg[inside & (reg >= 0)], minlength=nh)
    jac.append((n_in / (inside.sum() + cells - n_in)).max())
check("the shared volume (Jaccard index) by counting grid points", np.allclose(t["voids/jaccard"], jac, atol=1e-9), f"{t['voids/jaccard']} {jac}")
home = reg.reshape(N, N, N)[tuple(void_c.T)]
check("the anti-halo at each void's minimum, its mass, and the voids' share in anti-halos above each mass",
      np.array_equal(t["voids/home"], home) and np.array_equal(home[:3], big) and t["voids/home_deepest"][:3].all()
      and np.allclose(t["voids/home_mass_msun"], np.where(home >= 0, size[groups][home] * mp, 0))
      and np.allclose(t["voids/cumulative_home_fraction"], [(t["voids/home_mass_msun"] >= m).mean() for m in t["cumulative_mass_msun"]]),
      f"{t['voids/home']} {home}")
lo = t["cumulative_mass_msun"]
b = np.clip(np.searchsorted(lo, t["mass_msun"], side="right") - 1, 0, None)
all_home = reg.reshape(N, N, N)[tuple(np.vstack([void_c, void_c[:2]]).T)]
frac = [np.array([np.isin(np.flatnonzero(b == k), hs).mean() if (b == k).any() else np.nan for k in range(len(lo))]) for hs in (all_home, home)]
check("the share of the anti-halos of each mass with a minimum and with a catalogued void",
      np.allclose(t["voids/anti_halos_with_minimum"], frac[0], equal_nan=True) and np.allclose(t["voids/anti_halos_with_void"], frac[1], equal_nan=True)
      and np.array_equal(t["voids/anti_halos_per_bin"], np.bincount(b, minlength=len(lo))))
want = [abs(want_e[h][2][0][1]) for h in big]            # the mock voids' major axis is y
check("the voids' major axes (the catalogue's columns) against the anti-halos'",
      np.allclose(t["voids/cos_major_anti"][:3], want, atol=2e-3), f"{t['voids/cos_major_anti'][:3]} {want}")
check("the catalogue moved at random: 4 x its voids", t["voids/random_jaccard"].shape == (4, len(void_r)))

# ---- history ----
lab5 = region_labels(xa[0.5])
vol5 = np.bincount(lab5[lab5 >= 0], minlength=nh) * (BOX * mpc / N) ** 3
h5 = np.array([ellipsoid(xb[0.5][q].astype(float))[1] for q in members]) * mpc
check("history: the same particles at z = 1 (volume in the DMO run, axes in the mirror), then the last snapshot",
      np.allclose(t["history_redshift"], [1, 0]) and np.allclose(t["history_anti_volume_mpc3"][0], vol5, rtol=1e-6)
      and np.allclose(t["history_halo_axes_mpc"][0], h5, atol=5e-4)
      and np.allclose(t["history_anti_volume_mpc3"][1], t["anti_volume_mpc3"], rtol=1e-6))

sh = t["shaped"].astype(bool)
ratio = {k: t[f"history_{k}_axes_mpc"][:, sh, 2] / t[f"history_{k}_axes_mpc"][:, sh, 0] for k in ("anti", "halo")}
growth = t["history_anti_volume_mpc3"][:, sh] / (size[groups][sh] * (BOX * mpc / N) ** 3)
check("history, for the figures: the 16, 50 and 84% points of the voids' and halos' c/a and of the voids' growth",
      all(np.allclose(t[f"history_{name}_pct"], np.nanpercentile(x, (16, 50, 84), axis=1).T, rtol=1e-6)
          for name, x in (("anti_ca", ratio["anti"]), ("halo_ca", ratio["halo"]), ("anti_growth", growth))))
label, outline = t["map_label"], t["map_outline"]
check(f"the map's outlines: the labels without crumbs and holes ({(label == outline).mean():.2f} the same)",
      label.shape == outline.shape and (label == outline).mean() > 0.8 and set(np.unique(outline)) <= {-1, *np.unique(label)})

# ---- a DMO run continued past z = 0: the pairing stops where the mirror does ----
later = A / "output/snapshot_002.hdf5"
write(later, xa[1.0], 1.5, shuffle=5)
rc, log = run(A, B, "-o", TMP / "later.h5", *args)
rc1, log1 = run(B, A, "-o", TMP / "later1.h5", *args[:8])
later.unlink()
tl = table(TMP / "later.h5") if rc == 0 else {}
bad = [k for k in t if k not in tl or not np.array_equal(t[k], tl[k], equal_nan=np.asarray(t[k]).dtype.kind == "f")]
check("a DMO run with a later snapshot (z < 0) than its mirror: the same table as without it, in either order",
      rc == rc1 == 0 and not bad and np.allclose(table(TMP / "later1.h5")["history_redshift"], [1, 0]), f"{bad} {(log + log1)[-300:]}")

# ---- a lattice that has hardly moved: the regions fill their share of it (cell centres would favour what expands) ----
early = {}
for d, sign in (("early-dmo", 1), ("early-mirror", -1)):
    x0 = np.mod(SITES + sign * 0.02 * psi, BOX).astype(np.float32)
    x0[x0 >= BOX] = 0
    early[sign] = x0
    write(TMP / d / "output/snapshot_000.hdf5", x0, 0.1, shuffle=3)
    write(TMP / d / "output/snapshot_001.hdf5", (xa if sign > 0 else xb)[1.0], 1.0, shuffle=4)
rc, log = run(TMP / "early-dmo", TMP / "early-mirror", "-o", TMP / "early.h5", *args[:8])
v0 = table(TMP / "early.h5")["history_anti_volume_mpc3"][0].sum() / (size[groups].sum() * (BOX * mpc / N) ** 3) if rc == 0 else np.nan
rnd = np.random.default_rng(5).random((200000, 3)) * BOX
want = (halo_of[cKDTree(early[1].astype(float), boxsize=BOX).query(rnd)[1]] >= 0).mean() * N ** 3 / size[groups].sum()
e = table(TMP / "early.h5") if rc == 0 else {}
bad = []
for h in np.flatnonzero(size[groups] >= SHAPE_PART) if e else []:
    dq = wrap(SITES[members[h]] - SITES[members[h][0]])
    dp = wrap(early[1][members[h]].astype(float) - SITES[members[h]])
    dq, dp = dq - dq.mean(0), dp - dp.mean(0)
    D = np.linalg.lstsq(dq, dp, rcond=None)[0]
    w, vec = np.linalg.eigh((D + D.T) / 2)
    if not (np.allclose(e["strain"][h], w[::-1], atol=1e-6) and abs(vec[:, 2] @ e["strain_directions"][h][0]) > 1 - 1e-4
            and np.isclose(e["cos_strain_anti_major"][h], abs(vec[:, 2] @ e["anti_directions"][h][0]), atol=1e-3, equal_nan=True)
            and np.isclose(e["cos_strain_halo_minor"][h], abs(vec[:, 2] @ e["halo_directions"][h][2]), atol=1e-3, equal_nan=True)):
        bad.append(h)
check("the patches' strain and its axes == NumPy's least squares, from the earliest snapshot (z = 9)",
      bool(e) and not bad and "bin_cos_strain_anti_major" in e and "strain" not in t, f"halos {bad}")
check(f"early on the regions have the patches' volume ({v0:.3f} of it, {want:.3f} by random points)", abs(v0 - want) < 0.03, log[-300:])

# ---- threads, refusals ----
rc1, _ = run(A, B, "-o", TMP / "t1.h5", *args, threads=1)
rc4, _ = run(A, B, "-o", TMP / "t4.h5", *args, threads=4)
t1, t4 = table(TMP / "t1.h5"), table(TMP / "t4.h5")
bad = [k for k in t1 if not np.array_equal(t1[k], t4[k], equal_nan=np.asarray(t1[k]).dtype.kind == "f")]
check("the same table with 1 and 4 threads", rc1 == rc4 == 0 and not bad, str(bad))
for first in (0, 70000):                            # IDs from another first one (the files above: 1), the second in 64 bits
    for name, x in (("a", xa[1.0]), ("b", xb[1.0])):
        write(TMP / f"{name}{first}.hdf5", x, 1.0, shuffle=3, ids=np.arange(N ** 3) + first - 1)
    if first:
        with h5py.File(TMP / f"a{first}.hdf5", "r+") as f:
            ids = f["PartType1/ParticleIDs"][:].astype(np.uint64)
            del f["PartType1/ParticleIDs"]
            f["PartType1/ParticleIDs"] = ids
    rc, log = run(TMP / f"a{first}.hdf5", TMP / f"b{first}.hdf5", "-o", TMP / "first.h5", *args)
    e = table(TMP / "first.h5") if rc == 0 else {}
    bad = [k for k in e if k[0] != "@" and "strain" not in k and not np.array_equal(e[k], t1[k], equal_nan=np.asarray(e[k]).dtype.kind == "f")]
    check(f"IDs from {first}: the same table", bool(e) and not bad, f"{bad} {log[-300:]}")
# the snapshots of the other codes: Gadget-4's cosmology in its Parameters, or only in the DMO run's initial conditions
# or dmo.json; SWIFT's in its Cosmology, its scale factor beside a cosmic Time
rc, _ = run(A, B, "-o", TMP / "pm.h5", *args[:8])
pm = table(TMP / "pm.h5") if rc == 0 else {}
for layout in ("Parameters", "ics.hdf5", "dmo.json", "SWIFT"):
    for name, x in (("dmo", xa), ("mirror", xb)):
        for i, a in enumerate((0.5, 1.0)):
            with h5py.File(write(TMP / layout / name / f"output/snapshot_{i:03d}.hdf5", x[a], a, shuffle=3), "r+") as f:
                own = f["Header"].attrs
                del own["HubbleParam"], own["Omega0"]
                if layout == "Parameters":
                    f.create_group("Parameters").attrs.update(HubbleParam=H, Omega0=OM, BoxSize=BOX)
                elif layout == "SWIFT":
                    f.create_group("Cosmology").attrs.update({"h": [H], "Omega_m": [OM], "Omega_lambda": [1 - OM]})
                    own.update({"BoxSize": [BOX] * 3, "Time": [0.01 * a], "Scale-factor": [a]})
        if layout == "ics.hdf5":
            write(TMP / layout / name / "ics/ics.hdf5", SITES, 0.02)
        (TMP / layout / name / "dmo.json").write_text(json.dumps({"cosmology": {"Omega_m": OM if layout == "dmo.json" else 0.9, "h": H}}))
    rc, log = run(TMP / layout / "dmo", TMP / layout / "mirror", "-o", TMP / "codes.h5", *args[:8])
    e = table(TMP / "codes.h5") if rc == 0 else {}
    bad = [k for k in pm if k not in ("@dmo", "@mirror") and not str(pm[k]).startswith(str(TMP)) and not (k in e and np.array_equal(e[k], pm[k], equal_nan=np.asarray(pm[k]).dtype.kind == "f"))]
    check(f"the cosmology in {layout}: the same table", bool(e) and len(pm) > 20 and not bad, f"{bad} {log[-300:]}")
rc, log = run(A, A, "-o", TMP / "bad.h5")
check("a run against itself is refused as no mirror", rc == 1 and "mirror" in log and not (TMP / "bad.h5").exists(), log[-300:])
rc, log = run(A / "output/snapshot_001.hdf5", B / "output/snapshot_000.hdf5", "-o", TMP / "bad.h5")
check("snapshots of two times are refused", rc == 1 and "one time" in log, log[-300:])
other = write(TMP / "box.hdf5", xb[1.0], 1.0, box=BOX * 1.1)
rc, log = run(A, other, "-o", TMP / "bad.h5")
check("another box is refused", rc == 1 and "same box" in log, log[-300:])
with h5py.File(VOIDS, "r") as f, h5py.File(TMP / "voids1.h5", "w") as g:
    f.copy("voids", g)
    g.attrs["box_mpc"], g.attrs["cell_mpc"] = float(N), 1.0
rc, log = run(A, B, "-o", TMP / "bad.h5", *args[:8], "--voids", TMP / "voids1.h5")
check("a void catalogue of another box (cells of 1 Mpc when it was not told) is refused",
      rc == 1 and "--box-mpc" in log and not (TMP / "bad.h5").exists(), log[-300:])


def catalogue(folder, snapshot, z, moved=False):
    """the voids' catalogue as 'lamina voids' leaves it beside a grid of 'folder', whose settings name the snapshot"""
    d = folder / f"snapdir_{'moved' if moved else '050' if z else '099'}"
    d.mkdir(exist_ok=True)
    (d / "ps_output.a_den").write_bytes(b"")
    (d / "ps_output.gui.json").write_text(json.dumps({"input_file": ("/moved" if moved else "") + str(snapshot), "redshift": z}))
    with h5py.File(VOIDS, "r") as f, h5py.File(d / "ps_output.voids.h5", "w") as g:
        f.copy("voids", g)
        g.attrs.update(f.attrs)
        g.attrs["grid"] = ("/moved" if moved else "") + str(d / "ps_output.a_den")
    return d / "ps_output.voids.h5"


for label, cat, said in (("of the DMO run's snapshot", catalogue(A, A / "output/snapshot_001.hdf5", 0.0), None),
                         ("of the DMO run's snapshot, in a run that was moved", catalogue(A, A / "output/snapshot_001.hdf5", 0.0, moved=True), None),
                         ("that says nothing of its grid", VOIDS, "could not check the redshift and the run")):
    rc, log = run(A, B, "-o", TMP / "cat.h5", *args[:8], "--voids", cat)
    check(f"a catalogue {label} is taken" + (", with a word" if said else ""), rc == 0 and (said in log if said else "could not check" not in log), log[-300:])
for label, cat, word in (("of another redshift", catalogue(A, A / "output/snapshot_000.hdf5", 1.0), "z = 1"),
                         ("of the mirror", catalogue(B, B / "output/snapshot_001.hdf5", 0.0), "the mirror's"),
                         ("of the mirror, moved", catalogue(B, B / "output/snapshot_001.hdf5", 0.0, moved=True), "the mirror's")):
    rc, log = run(A, B, "-o", TMP / "bad.h5", *args[:8], "--voids", cat)
    check(f"a catalogue {label} is refused", rc == 1 and word in log and not (TMP / "bad.h5").exists(), log[-300:])
twice = write(TMP / "ids.hdf5", xb[1.0], 1.0, ids=np.arange(N ** 3) // 2)
rc, log = run(A, twice, "-o", TMP / "bad.h5")
check("particles without lattice IDs are refused", rc == 1 and "IDs" in log, log[-300:])

# ---- the figures ----
sys.path[:0] = [str(REPO / "python/plot"), str(REPO / "python")]
p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_anti_halos.py"), "--table", str(TMP / "t.h5"), "--out", str(TMP / "figs")],
                   capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
drawn = sorted(f.name for f in (TMP / "figs").rglob("*.png"))
check("plot_anti_halos.py draws the table", p.returncode == 0 and len(drawn) >= 5, p.stderr[-600:] + str(drawn))
shutil.copy(TMP / "t.h5", TMP / "old.h5")
with h5py.File(TMP / "old.h5", "a") as f:
    f.move("map_dmo", "map_twin")
p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_anti_halos.py"), "--table", str(TMP / "old.h5"), "--out", str(TMP / "old")],
                   capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
check("... and one made before 2027 (map_twin)", p.returncode == 0 and sorted(f.name for f in (TMP / "old").rglob("*.png")) == drawn, p.stderr[-600:])
p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_anti_halos.py"), "--twin", str(TMP / "none"), "--mirror", str(TMP / "none"), "--out", str(TMP / "old")],
                   capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg", LAMINA_BIN=str(LAMINA)))
check("... --twin is --dmo", p.returncode != 0 and "unrecognized" not in p.stderr and str(TMP / "none") in p.stderr + p.stdout, p.stderr[-600:])

sys.exit(summary())
