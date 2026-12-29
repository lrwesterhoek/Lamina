"""lamina basins (src/analysis/tools/tool_basins.cc) against a NumPy reference.
A random displacement field moves a 32^3 lattice of particles; its larger and smaller amplitudes are the later and the
earlier snapshots, a cloud-in-cell grid each. Checked for every snapshot: the basins (steepest descent of the smoothed
contrast), each void's heir, who lives on in it, the shares and volumes, the core's volume change, shift and contrast, the
classes and their counts, the core's place, the basins' radii; the same table from 1 and 4 threads and from particles in another order; the reference
snapshot in the middle; the numbers of the figures (ages, surroundings, walls, shares by size, surroundings and walls, the maps' slab)
and plot_void_basins.py drawing them; particles missing from a snapshot; the refusals.
Usage:  python3 tests/py_lamina_basins_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy, scipy)"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok as check, setup, summary

TMP = Path(setup("lamina_basins_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
    from scipy.ndimage import gaussian_filter, map_coordinates
except ImportError as e:
    print(f"SKIP: needs h5py, numpy and scipy ({e})")
    sys.exit(0)

N, G, BOX = 32, 64, 64.0          # particles and cells per axis, Mpc
SIGMA, CORE = 4.0, 1.5            # smoothing length in Mpc (4 cells), the core in smoothing lengths
OM, HUB = 0.31, 0.68
rng = np.random.default_rng(7)


def displacement():
    """a curl-free random field with a red spectrum, unit rms per axis"""
    k = 2 * np.pi * np.fft.fftfreq(N)
    kz = 2 * np.pi * np.fft.rfftfreq(N)
    K = np.stack(np.meshgrid(k, k, kz, indexing="ij"))
    k2 = (K**2).sum(0)
    k2[0, 0, 0] = 1
    phi = np.fft.rfftn(rng.normal(size=(N, N, N))) * k2**-1.6 * np.exp(-k2 * 2.0)
    phi[0, 0, 0] = 0
    s = np.stack([np.fft.irfftn(1j * K[a] * phi, (N, N, N), (0, 1, 2)) for a in range(3)], -1).reshape(-1, 3)
    return s / s.std()


def cic(x):
    u = x / BOX * G - 0.5
    i = np.floor(u).astype(int)
    f = u - i
    rho = np.zeros((G, G, G))
    for c in range(8):
        b = [(c >> d) & 1 for d in range(3)]
        w = np.prod([f[:, d] if b[d] else 1 - f[:, d] for d in range(3)], axis=0)
        np.add.at(rho, tuple((i[:, d] + b[d]) % G for d in range(3)), w)
    return (rho / rho.mean()).astype(np.float32)


lattice = (np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * BOX / N
psi = displacement()
SNAPS = {"010": (0.5, 1.2), "020": (1.0, 2.2), "030": (2.0, 3.2), "040": (4.0, 4.4)}   # snapshot: scale factor, rms displacement
POS = {s: np.mod(lattice + amp * psi, BOX) for s, (_, amp) in SNAPS.items()}


def write(root, order=None, drop=None, first=1, corner=0):          # corner: the grids' first cell lies that many cells from 0
    for s, (a, _) in SNAPS.items():
        d = root / f"snapdir_{s}"
        d.mkdir(parents=True, exist_ok=True)
        ids = np.arange(N**3, dtype=np.uint64) + np.uint64(first)
        o = np.arange(N**3) if order is None else order(s)
        if drop and s == drop:
            o = o[:-1000]
        with h5py.File(d / f"combined_{s}.hdf5", "w") as f:
            h = f.create_group("Header")
            h.attrs["BoxSize"], h.attrs["Time"], h.attrs["Redshift"] = BOX * 1000, a, 1 / a - 1
            h.attrs["Omega0"], h.attrs["OmegaLambda"], h.attrs["HubbleParam"] = OM, 1 - OM, HUB
            g = f.create_group("PartType1")
            g["Coordinates"] = POS[s][o] * 1000                                       # kpc, as TNG's
            g["ParticleIDs"] = ids[o]
        np.roll(cic(POS[s]), (-corner,) * 3, (0, 1, 2)).tofile(d / "ps_output.a_den")
        (d / "ps_output.gui.json").write_text(json.dumps({"dim": 3, "periodic": True, "box_mpc": [corner * BOX / G, corner * BOX / G + BOX] * 3}))
    return [str(root / f"snapdir_{s}") for s in SNAPS]


def run(paths, out, *args, sigma=SIGMA, core=CORE):
    p = subprocess.run([str(LAMINA), "basins", *paths, "-o", str(out), "--smooth-mpc", str(sigma), "--core", str(core), *args],
                       capture_output=True, text=True)
    return p.returncode, p.stderr


def table(path):
    with h5py.File(path) as f:
        return {k: f[k][...] for k in f}, {k: f.attrs[k] for k in f.attrs}


# ---- the reference: every step written out in float64 ----
def basins(s, sigma):
    rho = np.fromfile(TMP / f"a/snapdir_{s}/ps_output.a_den", np.float32).reshape(G, G, G).astype(float)
    d = gaussian_filter(rho / rho.mean() - 1, sigma / (BOX / G), mode="wrap")
    best, to = d.copy(), np.arange(G**3).reshape(d.shape)
    idx = to.copy()
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                nb = np.roll(d, (i, j, k), (0, 1, 2))
                m = nb < best
                best[m], to[m] = nb[m], np.roll(idx, (i, j, k), (0, 1, 2))[m]
    to = to.ravel()
    while not np.array_equal(to[to], to):
        to = to[to]
    roots, lab = np.unique(to, return_inverse=True)
    return d, roots, lab.reshape(-1)


def cell(x):
    c = np.minimum((x / BOX * G).astype(int), G - 1)
    return (c[:, 0] * G + c[:, 1]) * G + c[:, 2]


def reference(ref, sigma=SIGMA, core_radius=CORE):
    d0, r0, l0 = basins(ref, sigma)
    nv = len(r0)
    cen = (np.stack(np.unravel_index(r0, (G,) * 3), 1) + 0.5) * BOX / G
    own = l0[cell(POS[ref])]
    rel = POS[ref] - cen[own]
    rel -= BOX * np.round(rel / BOX)
    core = (rel**2).sum(1) <= (core_radius * sigma) ** 2
    nc = np.bincount(own[core], minlength=nv)
    out = {}

    def moments(s):
        e = POS[s] - cen[own]
        e -= BOX * np.round(e / BOX)
        m = np.stack([e[core & (own == v)].mean(0) if nc[v] else np.full(3, np.nan) for v in range(nv)])
        det = np.array([np.linalg.det(np.cov(e[core & (own == v)].T, bias=True)) if nc[v] > 1 else 0. for v in range(nv)])
        return m, det

    det0 = moments(ref)[1]
    for s in SNAPS:
        d, r, lab = basins(s, sigma)
        there = lab[cell(POS[s])]
        pair, matter = np.zeros((nv, len(r)), int), np.zeros((nv, len(r)), int)
        np.add.at(matter, (own, there), 1)
        np.add.at(pair, (own[core], there[core]), 1)
        heir = np.where(nc > 0, pair.argmax(1), -1)
        given = matter[np.arange(nv), heir]
        into = np.array([-1 if heir[v] < 0 else max((w for w in range(nv) if heir[w] == heir[v]), key=lambda w: (given[w], -w))
                         for v in range(nv)])
        m, det = moments(s)
        with np.errstate(all="ignore"):
            cv = np.where((det0 > 0) & (nc >= 10), np.sqrt(np.maximum(det, 0) / det0), np.nan)
        ratio = np.where(heir >= 0, np.bincount(lab, minlength=len(r))[heir] / np.bincount(l0, minlength=nv), np.nan)
        at = np.array([d.ravel()[cell(np.mod(cen[v] + m[v], BOX)[None])[0]] if nc[v] else np.nan for v in range(nv)])
        later = SNAPS[s][0] > SNAPS[ref][0]
        cls = np.array([4 if heir[v] < 0 else 3 if later and (cv[v] < 1 or at[v] >= 0) else 2 if into[v] != v else 0 if ratio[v] >= 1 else 1
                        for v in range(nv)])
        if s == ref:
            cls = np.where(heir < 0, 4, np.where(d0.ravel()[r0] >= 0, 3, 0))
        out[s] = dict(heir=heir, lives_in=into, volume_ratio=ratio, core_volume=cv, core_delta=at, cls=cls,
                      core_share=np.where(nc > 0, pair.max(1) / np.maximum(nc, 1), np.nan),
                      matter_share=np.where(heir >= 0, given / np.maximum(np.bincount(own, minlength=nv), 1), np.nan),
                      core_shift_mpc=np.linalg.norm(m, axis=1), core_pos_mpc=np.mod(cen + m, BOX))
    return dict(n=nv, pos=cen, delta=d0.ravel()[r0], n_core=nc, volume=np.bincount(l0) * (BOX / G) ** 3), out


BALL = (lambda u: u[(u**2).sum(1) <= 1])(2 * (np.stack(np.meshgrid(*[np.arange(32)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) / 32 - 1)


def empty_radii(s, r08, pos, root="a"):
    """Each basin's 'basin_r08_mpc' against the mean of the density in balls about its minimum: a fifth of the mean there,
    less further in; none: no ball about it is so empty. The largest difference, and how many have a radius."""
    rho = np.fromfile(TMP / f"{root}/snapdir_{s}/ps_output.a_den", np.float32).reshape(G, G, G).astype(float)
    rho /= rho.mean()

    def inside(p, r):
        return map_coordinates(rho, ((p + r * BALL) / (BOX / G) - 0.5).T, order=1, mode="grid-wrap").mean()
    worst = 0.
    for p, r in zip(pos, r08):
        if 0 < r < 2 * BOX / G:                                                  # (how the density runs within a cell would count)
            continue
        if np.isfinite(r):
            worst = max(worst, abs(inside(p, r) - 0.2), *(inside(p, k * r) - 0.2 for k in (0.4, 0.7, 0.9)))
        else:
            worst = max(worst, *(0.2 - inside(p, k * BOX / G) for k in (0.5, 1, 2, 4, 8)))
    return worst, int(np.isfinite(r08).sum())


def figure_numbers(t, at, ref, sigma):
    """What the figures show: the ages, the density around each void, the shares by size and by that, the slab of the maps.
    The names of those that differ."""
    bad = []

    def test(name, ok):
        if not ok:
            bad.append(name)

    a = np.array([v[0] for v in SNAPS.values()])
    age = 2 / 3 * 977.7922 / (100 * HUB) / np.sqrt(1 - OM) * np.arcsinh(np.sqrt((1 - OM) / OM * a**3))
    test("age_gyr", np.allclose(t["age_gyr"], age, rtol=2e-3))
    rho = np.fromfile(TMP / f"a/snapdir_{ref}/ps_output.a_den", np.float32).reshape(G, G, G).astype(float)
    k = np.fft.fftfreq(G) * 2 * np.pi
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    wide = np.fft.ifftn(np.fft.fftn(rho / rho.mean() - 1) * np.exp(-0.5 * k2 * (3 * sigma / (BOX / G)) ** 2)).real
    at_minimum = tuple(np.floor(t["pos_mpc"] / BOX * G).astype(int).T)
    test("surroundings", np.allclose(t["surroundings"], wide[at_minimum], atol=1e-4) and at["surroundings_mpc"] == 3 * sigma)
    radius = np.cbrt(3 * t["volume_mpc3"] / (4 * np.pi))
    voids = t["delta"] < 0
    test("radius_mpc", np.allclose(t["radius_mpc"], radius) and at["n_voids"] == voids.sum())

    def shares(c):
        return [(c == 2).mean(), (c == 3).mean(), np.isin(c, (2, 3)).mean()]
    # the way out of each void, as 'lamina void-tree' has it (py_lamina_void_tree_test.py checks that by flooding)
    p = subprocess.run([str(LAMINA), "void-tree", str(TMP / f"a/snapdir_{ref}"), "-o", str(TMP / "tree.h5"), "--smooth-mpc", str(sigma),
                        "--max-wall", "1000"], capture_output=True, text=True)
    tree = table(TMP / "tree.h5")[0]
    ratio = tree["ratio"]
    test("wall", p.returncode == 0 and all(np.array_equal(t[a], tree[b], equal_nan=a == "wall") for a, b in (
        ("wall", "wall"), ("wall_parent", "parent"), ("wall_across", "across"), ("delta", "delta")))
        and np.allclose(t["wall_height"], np.where(np.isinf(ratio), ratio[np.isfinite(ratio)].max(initial=1), ratio) - 1, atol=1e-6))
    for by, x in (("size", radius[voids]), ("surroundings", t["surroundings"][voids]), ("wall", t["wall_height"][voids])):
        edges = t[f"{by}_bin_edges"]
        nb = len(edges) - 1
        test(f"{by} edges", nb == np.clip(voids.sum() // 20, 1, 6) and np.allclose(edges, np.quantile(x, np.linspace(0, 1, nb + 1))))
        b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nb - 1)
        n = np.bincount(b, minlength=nb)
        test(f"{by} bins", np.array_equal(t[f"{by}_bin_count"], n)
             and np.allclose(t[f"{by}_bin_median"], [np.median(x[b == j]) for j in range(nb)]))
        for s in range(len(SNAPS)):
            c = t[f"snap{s}_cls"][voids]
            want = np.array([shares(c[b == j]) for j in range(nb)])
            err = np.sqrt(np.maximum(want * (1 - want), 0.25 / n[:, None]) / n[:, None]) * (s != at["ref"])
            test(f"snap{s} by {by}", np.allclose(t[f"snap{s}_share_by_{by}"], want) and np.allclose(t[f"snap{s}_share_by_{by}_err"], err))
    test("the share of all", np.allclose(t["snap3_share"], [shares(t["snap3_cls"][voids])]))
    # the slab: two smoothing lengths deep, where most of the voids that are gone at the last snapshot had their minimum
    x0, depth = at["map_position_mpc"], at["map_depth_mpc"]
    gone = t["pos_mpc"][voids & np.isin(t["snap3_cls"], (2, 3)), 0]

    def held(x):
        d = gone - x
        return (abs(d - BOX * np.round(d / BOX)) < depth / 2).sum()
    test("the slab", depth == 2 * sigma and held(x0) == max(held(x) for x in np.arange(depth / 2, BOX, depth / 2)) > 0)
    first = int(np.floor((x0 - depth / 2) / BOX * G + 1e-9))
    for s, name in enumerate(SNAPS):
        g = np.fromfile(TMP / f"a/snapdir_{name}/ps_output.a_den", np.float32).reshape(G, G, G).astype(float)
        slab = g[np.arange(first, first + round(depth / BOX * G)) % G].mean(0) / g.mean()
        test(f"snap{s}_map", np.allclose(t[f"snap{s}_map"], slab, rtol=1e-5))
    plane = basins(ref, sigma)[2].reshape(G, G, G)[min(G - 1, int(x0 / BOX * G))]
    alike = (t["map_basin"] == plane).mean()                 # (without the crumbs)
    test(f"map_basin ({alike:.2f})", alike > 0.96 and set(np.unique(t["map_basin"])) <= {-1, *np.unique(plane)})
    return bad


paths = write(TMP / "a")
rc, log = run(paths, TMP / "a.h5", "--threads", "4")
check("lamina basins on four snapshots exits 0", rc == 0, log[-600:])
if rc == 0:
    seen = np.zeros(5, int)
    for ref, tab, sigma, core in (("010", "a.h5", SIGMA, CORE), ("020", "a2.h5", SIGMA, CORE), ("010", "a3.h5", 2.0, 1.0), ("010", "a4.h5", 1.2, 1.5)):
        if tab != "a.h5":
            rc, log = run(paths, TMP / tab, "--ref-snap", ref, sigma=sigma, core=core)
        t, at = table(TMP / tab)
        want, snaps = reference(ref, sigma, core)
        check(f"--ref-snap {ref}, {sigma:g} Mpc: {want['n']} basins, their places, depths, volumes and core particles",
              len(t["delta"]) == want["n"] and np.allclose(t["pos_mpc"], want["pos"]) and np.allclose(t["delta"], want["delta"], atol=2e-6)
              and np.allclose(t["volume_mpc3"], want["volume"]) and np.array_equal(t["n_core"], want["n_core"]) and at["ref"] == list(SNAPS).index(ref),
              f"{len(t['delta'])} {want['n']}")
        bad = figure_numbers(t, at, ref, sigma)
        bins = len(t["wall_bin_count"])
        check("  what the figures show: ages, surroundings, walls, shares by size, surroundings and walls, the slab of the maps "
              f"({bins} bin{'s' * (bins > 1)})", not bad and (bins == 6) == (tab == "a4.h5"), str(bad))
        for i, s in enumerate(SNAPS):
            got = {k: t[f"snap{i}_{k}"] for k in snaps[s]}
            bad = [k for k, v in snaps[s].items() if not (np.array_equal(got[k], v) if v.dtype.kind == "i" else
                                                          np.allclose(got[k], v, rtol=2e-5, atol=5e-6, equal_nan=True))]
            under = want["delta"] < 0
            cc = np.bincount(snaps[s]["cls"][under], minlength=5)
            seen += cc
            check(f"  {ref} -> {s}: heirs, who lives on, shares, volumes, cores and classes (counts {cc.tolist()})",
                  not bad and np.array_equal(t[f"snap{i}_class_counts"], cc), str(bad))
        if tab == "a.h5":
            for i, s in enumerate(SNAPS):
                worst, n = empty_radii(s, t[f"snap{i}_basin_r08_mpc"], t[f"snap{i}_basin_pos_mpc"])
                check(f"  {s}: the radius out to a fifth of the mean density, of {n} of {len(t[f'snap{i}_basin_r08_mpc'])} basins ({worst:.3f})",
                      worst < 0.03 and n > 0)
    # a field as clumpy as a simulation's, cell by cell: the same radii as counted from every cell, of voids of more than four cells
    rough = np.random.default_rng(3)
    pair = write(TMP / "rough")[2:]
    for s in ("030", "040"):
        f = TMP / f"rough/snapdir_{s}/ps_output.a_den"
        d = np.fromfile(f, np.float32) * rough.lognormal(0, 1.5, G**3)
        (d / d.mean()).astype(np.float32).tofile(f)
    rc, log = run(pair, TMP / "rough.h5")
    t = table(TMP / "rough.h5")[0]
    found = []
    for i, s in enumerate(("030", "040")):
        r, pos = t[f"snap{i}_basin_r08_mpc"], t[f"snap{i}_basin_pos_mpc"]
        found.append(empty_radii(s, r[r > 4 * BOX / G], pos[r > 4 * BOX / G], "rough"))
    check(f"the same radius in a clumpy field, of {sum(n for _, n in found)} voids ({max(w for w, _ in found):.4f})",
          rc == 0 and min(n for _, n in found) > 1 and max(w for w, _ in found) < 0.008, log[-300:])
    check(f"the test field has voids of every class ({seen.tolist()})", (seen[:4] > 0).all())
    t, _ = table(TMP / "a.h5")
    merged = [int((t[f"snap{i}_cls"] == 2).sum()) for i in range(4)]
    check(f"the test field has merging voids, more with time ({merged})", merged[0] == 0 and merged[3] >= merged[1] > 0)

    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_void_basins.py"), "--table", str(TMP / "a.h5"), "--beside-table",
                        str(TMP / "a3.h5"), "--labels", "one", "the other", "--out", str(TMP / "figs")], capture_output=True, text=True,
                       env=dict(os.environ, MPLBACKEND="Agg"))
    drawn = {f.name for f in (TMP / "figs").glob("*.p*")}
    want = {f"{n}.{e}" for n in ("voids_gone_over_time", "voids_gone_by_size", "voids_gone_by_wall", "voids_merged_or_crushed", "voids_that_will_go")
            for e in ("png", "pdf")}
    check("plot_void_basins.py draws the tables, each figure as a PNG and a PDF", p.returncode == 0 and want <= drawn,
          p.stderr[-600:] + str(sorted(drawn)))
    shutil.copy(TMP / "a.h5", TMP / "old.h5")
    with h5py.File(TMP / "old.h5", "r+") as f:
        for k in [k for k in f if "wall" in k]:
            del f[k]
    for tabs in (["--table", "old.h5"], ["--table", "a.h5", "--beside-table", "old.h5"]):
        p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_void_basins.py"), *(str(TMP / q) if q.endswith("h5") else q for q in tabs),
                            "--out", str(TMP / "figs")], capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
        check(f"  {' '.join(tabs)}, from before the walls were in it: every figure but theirs", p.returncode == 0
              and not (TMP / "figs/voids_gone_by_wall.png").exists() and (TMP / "figs/voids_that_will_go.png").exists(), p.stderr[-600:])
    sys.path[:0] = [str(REPO / "python"), str(REPO / "python/plot")]
    import plot_void_basins as pb
    axes, save = set(), pb.style.save_figure
    pb.style.save_figure = lambda fig, path, **kw: axes.add((fig.axes[0].get_xlabel()[0], fig.axes[0].get_ylabel()[0]))
    pb.maps(pb.Fates(pb.lamina.read_table(TMP / "a.h5")), TMP)
    kept = []
    walls = pb.lamina.read_table(TMP / "a4.h5")
    bins = len(walls["wall_bin_median"])                                     # (an error bar is a line of its own, of three points a bin)
    pb.style.save_figure = lambda fig, path, **kw: kept.extend(q.get_data() for q in fig.axes[0].lines if len(q.get_xdata()) == bins)
    pb.by_wall([pb.Fates(walls)], TMP)
    check("  voids_gone_by_wall: the walls in per cent of the centre's density, the shares of those bins that merged and that collapsed",
          len(kept) == 2 and all(np.allclose(kept[k], (100 * walls["wall_bin_median"], walls["snap3_share_by_wall"][:, k])) for k in (0, 1)), str(kept))
    kept.clear()
    pb.by_wall([pb.Fates(walls, "one"), pb.Fates(walls, "the other")], TMP)
    check("  of two tables: merged and collapsed together, a line each",
          len(kept) == 2 and all(np.allclose(line[1], walls["snap3_share_by_wall"][:, 2]) for line in kept), str(kept))
    pb.style.save_figure = save
    check("  the maps are cuts across x: y and z on their axes", axes == {("y", "z")}, str(axes))

    # hardly smoothed, the emptiest voids are far below a hundredth of the mean density
    # (on cells twice as large, in two snapshots: there are thousands of voids, and the search for each one's radius goes on to half the box)
    coarse = []
    for q in paths[2:]:
        d = TMP / "coarse" / Path(q).name
        shutil.copytree(q, d)
        np.fromfile(d / "ps_output.a_den", np.float32).reshape((G // 2, 2) * 3).mean((1, 3, 5)).tofile(d / "ps_output.a_den")
        coarse.append(str(d))
    rc, log = run(coarse, TMP / "empty.h5", "--ref-snap", "040", sigma=0.8)
    p = subprocess.run([str(LAMINA), "void-tree", coarse[1], "-o", str(TMP / "empty_tree.h5"), "--smooth-mpc", "0.8"], capture_output=True, text=True)
    t, tree = table(TMP / "empty.h5")[0], table(TMP / "empty_tree.h5")[0]
    ok = np.isfinite(tree["ratio"])
    check("  empty voids: the walls against a centre of 1e-6 at least, as 'lamina void-tree' has them", rc == p.returncode == 0
          and (tree["delta"] < -0.99).sum() > 100 and np.allclose(t["wall_height"][ok], tree["ratio"][ok] - 1, rtol=1e-6, atol=1e-6), log[-300:])

    # 16 cells of a finer grid in the smoothing length: blocks of 2 cells are enough, and a coarse copy has them
    fine = []
    for q in paths[2:]:
        d = TMP / "fine" / Path(q).name
        shutil.copytree(q, d)
        rho = np.fromfile(d / "ps_output.a_den", np.float32).reshape((G,) * 3)
        rho.repeat(4, 0).repeat(4, 1).repeat(4, 2).tofile(d / "ps_output.a_den")
        fine.append(str(d))
    rc, log = run(fine, TMP / "whole.h5", "--ref-snap", "040", "--no-map")            # (the map reads the grid itself)
    for d in fine:
        den = Path(d) / "ps_output.a_den"
        rc += subprocess.run([str(LAMINA), "coarse", str(den.with_name("ps_output")), "--levels", str(2 * G)], capture_output=True).returncode
        at = os.stat(den).st_mtime_ns
        np.fromfile(den, np.float32)[::-1].tofile(den)    # (other values, unseen by the copy's stamp: who reads them is told)
        os.utime(den, ns=(at, at))
    rc2, log2 = run(fine, TMP / "copies.h5", "--ref-snap", "040", "--no-map")
    (whole, _), (off, _) = table(TMP / "whole.h5"), table(TMP / "copies.h5")
    check(f"  the densities are read off their coarse copies where those have cells enough: the same table ({len(whole['delta'])} voids)",
          rc == rc2 == 0 and len(whole["delta"]) == 8 and whole.keys() == off.keys()
          and all(whole[k].shape == off[k].shape and np.allclose(whole[k], off[k], rtol=1e-4, atol=1e-5, equal_nan=True) if whole[k].dtype.kind == "f"
                  else np.array_equal(whole[k], off[k]) for k in whole),
          (log + log2)[-300:])
    shutil.rmtree(TMP / "fine")

    def same(a, b):
        x, y = table(a)[0], table(b)[0]
        return x.keys() == y.keys() and all(np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f") for k in x)

    rc, log = run(paths, TMP / "one.h5", "--threads", "1", "--chunk", "5000")
    check("one thread and small chunks: the same table, byte for byte", rc == 0 and same(TMP / "a.h5", TMP / "one.h5"), log[-300:])
    shuffled = write(TMP / "b", order=lambda s: np.random.default_rng(int(s)).permutation(N**3))
    rc, log = run(shuffled, TMP / "b.h5")
    check("particles in another order in every file (as TNG's): the same table", rc == 0 and same(TMP / "a.h5", TMP / "b.h5"), log[-300:])
    short = write(TMP / "c", drop="010")
    rc, log = run(short, TMP / "c.h5")
    check("particles absent from the reference snapshot are left out and said", rc == 0 and "1000 particles are not in snapshot 010" in log, log[-400:])
    far = write(TMP / "d", first=2**40 + 5, order=lambda s: np.random.default_rng(int(s)).permutation(N**3))
    rc, log = run(far, TMP / "d.h5", "--chunk", "7000")
    check("IDs that do not run from 1 to the number of particles: the same table", rc == 0 and same(TMP / "a.h5", TMP / "d.h5"), log[-300:])
    # a particle stored twice: one ID, followed as often as it is met, also in the reference snapshot itself
    t, at = table(TMP / "a.h5")
    v = int(np.argmin(np.where(t["n_core"] >= 10, t["n_core"], N**3)))
    e = POS["010"] - t["pos_mpc"][v]
    e -= BOX * np.round(e / BOX)
    inside = int(np.argmin((e**2).sum(1)))
    twice = write(TMP / "e", order=lambda s: np.r_[np.arange(N**3), inside] if s == "010" else np.arange(N**3))
    rc, log = run(twice, TMP / "e.h5")
    t2, _ = table(TMP / "e.h5")
    n = t["n_core"][v]
    check("a particle stored twice in the reference snapshot counts once in its core, twice in what the core holds",
          rc == 0 and np.array_equal(t2["n_core"], t["n_core"]) and abs(t2["snap0_core_share"][v] - (n + 1) / n) < 1e-12
          and np.array_equal(np.delete(t2["snap0_core_volume"], v), np.delete(t["snap0_core_volume"], v), equal_nan=True), log[-300:])
    # the same matter in grids that start elsewhere (a run's own --box): each void's row by its place
    rc, log = run(write(TMP / "f", corner=10), TMP / "f.h5")
    m, _ = table(TMP / "f.h5")
    d = m["pos_mpc"][:, None] + 10 * BOX / G - t["pos_mpc"][None]
    d = np.abs(d - BOX * np.round(d / BOX)).max(-1)
    at_ = d.argmin(1)
    check("grids that do not start at 0: every void meets the particles inside it, and becomes the same",
          rc == 0 and len(m["delta"]) == len(t["delta"]) and d.min(1).max() < 1e-9 and np.array_equal(m["n_core"], t["n_core"][at_])
          and all(np.array_equal(m[f"snap{s}_cls"], t[f"snap{s}_cls"][at_]) and np.allclose(m[f"snap{s}_core_delta"], t[f"snap{s}_core_delta"][at_], atol=1e-4, equal_nan=True)
                  for s in range(4)), log[-300:])
    rc, log = run([paths[0], str(TMP / "f/snapdir_020")], TMP / "x.h5")
    check("refused: grids of two boxes", rc == 1 and "another box" in log, log)
    rc, log = run(paths, TMP / "x.h5", "--ref-snap", "050")
    check("refused: a --ref-snap that is none of the outputs", rc == 1 and "none of the outputs" in log, log)
    rc, log = run(paths[:1], TMP / "x.h5")
    check("refused: one output", rc == 2, log)
    (TMP / "b/snapdir_020/combined_020.hdf5").unlink()
    rc, log = run(shuffled, TMP / "x.h5")
    check("refused: no merged particle file", rc == 1 and "lamina merge" in log and not (TMP / "x.h5").exists(), log)

sys.exit(summary())
