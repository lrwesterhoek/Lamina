"""lamina void-tree (src/analysis/tools/tool_voidtree.cc, watershed.cc) against the definition: the density raised cell by cell, and
where two pools meet the one with the shallower minimum becomes part of the other.
Checked on a random field: every void's centre, parent, wall, the wall's place and the basin behind it, the ratio, levels,
the voids inside, the volumes and masses alone and together, --min-ratio's main voids, --max-wall, the network's density, the
curves and the slab of the figures; on fields made by hand: three voids nested as they were built, and a network that
becomes part of one small deep void; on random points: the noise's share, against the theory of Gaussian fields too, and the
number of basins noise makes; the default smoothing, a grid read in blocks, a box whose corner is not at 0, a run with its
own snapshot file, a zoom's particles, empty regions, few voids; --csv; the same table from 1 and 4 threads;
plot_void_tree.py; the refusals.
Usage:  python3 tests/py_lamina_void_tree_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy, scipy)"""
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok as check, setup, summary

try:
    import resource
except ImportError:                        # (Windows)
    resource = None

TMP = Path(setup("lamina_void_tree_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.special import erf
except ImportError as e:
    print(f"SKIP: needs h5py, numpy and scipy ({e})")
    sys.exit(0)

_trapz = getattr(np, "trapezoid", None) or np.trapz          # (numpy 1.26 has only trapz)
G, BOX, SIGMA = 48, 96.0, 4.0              # cells per axis, Mpc, the smoothing length in Mpc (2 cells)
OM, HUB = 0.31, 0.68
MEAN = OM * 2.77536627e11 * HUB**2         # Msun / Mpc^3
rng = np.random.default_rng(11)


def write(root, rho, particles=0, box=BOX, corner=0.0, source=None, om=OM, zoom=False):
    """A snapshot folder with a density grid and, for the particle count, a file with only a header: beside the grid, or
    elsewhere ('source'), as the input file of a run."""
    d = root / "snapdir_099"
    d.mkdir(parents=True, exist_ok=True)
    np.asarray(rho, np.float32).tofile(d / "ps_output.a_den")
    (d / "ps_output.gui.json").write_text(json.dumps({"dim": 3, "periodic": True, "box_mpc": [corner, corner + box] * 3,
                                                      **({"input_file": str(source)} if source else {})}))
    with h5py.File(source or d / "combined_099.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"], h.attrs["Time"], h.attrs["Redshift"] = box * HUB * 1000, 1 / 1.5, 0.5
        h.attrs["Omega0"], h.attrs["OmegaLambda"], h.attrs["HubbleParam"] = om, 1 - om, HUB
        h.attrs["NumPart_Total"] = np.array([0, particles % 2**32, 0, 0, 0, 0], np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.array([0, particles // 2**32, 0, 0, 0, 0], np.uint32)
        if zoom:
            f.create_group("Zoom")
    return str(d)


def run(path, out, *args, sigma=SIGMA):
    p = subprocess.run([str(LAMINA), "void-tree", path, "-o", str(out), *(["--smooth-mpc", str(sigma)] if sigma else []), *map(str, args)],
                       capture_output=True, text=True)
    return p.returncode, p.stderr


def plot(tab, figs):
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_void_tree.py"), "--table", str(tab), "--out", str(figs)],
                       capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    return p, {f.name for f in figs.glob("*.p*")}


def table(path):
    with h5py.File(path) as f:
        return {k: f[k][...] for k in f}, {k: f.attrs[k] for k in f.attrs}


# ---- the reference ----
def around(n):
    i = np.indices((n, n, n)).reshape(3, -1)
    off = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    return np.stack([(((i[0] + a) % n) * n + (i[1] + b) % n) * n + (i[2] + c) % n for a, b, c in off], 1)


def basins(d):
    """Each cell's minimum: down to the lowest of its neighbours for as long as that is lower."""
    v, near = d.ravel(), around(len(d))
    low = near[np.arange(v.size), v[near].argmin(1)]
    to = np.where(v[low] < v, low, np.arange(v.size))
    while not np.array_equal(to[to], to):
        to = to[to]
    return to


def flood(d, to):
    """The cells in order of value, each joined to the pools of its lower neighbours: {minimum: (parent's minimum, pass, the
    minimum of the basin behind it, of the one on its own side)}: the pass's own basin where that pool holds it, else the
    first that touches it."""
    v, near = d.ravel(), around(len(d))
    order = np.argsort(v, kind="stable")
    rank = np.empty(v.size, int)
    rank[order] = np.arange(v.size)
    up = np.full(v.size, -1)

    def pool(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x
    joined = {}
    for c in order:
        lower = near[c][rank[near[c]] < rank[c]]
        pools = sorted({pool(x) for x in lower}, key=lambda p: rank[p])
        up[c] = pools[0] if pools else c
        there = [to[c] if pool(to[c]) == p else min(to[x] for x in lower if pool(x) == p) for p in pools] if len(pools) > 1 else []
        for p, own in zip(pools[1:], there[1:]):
            joined[p] = (pools[0], c, there[0], own)
            up[p] = pools[0]
    return joined


def reference(rho, highest=None, least=1.0, sigma=SIGMA):
    d = gaussian_filter(rho / rho.mean() - 1, sigma / BOX * G, mode="wrap")
    v, to = d.ravel(), basins(d)
    joined = flood(d, to)
    cells, label = np.unique(to, return_inverse=True)
    label = label.reshape(-1)
    n, row = len(cells), {c: i for i, c in enumerate(cells)}
    deeper = np.array([row[joined[c][0]] if c in joined else -1 for c in cells])
    at = np.array([joined[c][1] if c in joined else -1 for c in cells])
    across, beside = (np.array([row[joined[c][i]] if c in joined else -1 for c in cells]) for i in (2, 3))
    wall = np.where(at >= 0, v[at], np.nan)
    vol, mass = np.bincount(label) * (BOX / G) ** 3, np.bincount(label, rho.ravel()) / rho.sum() * MEAN * BOX**3
    order = [i for i in np.argsort(wall) if deeper[i] >= 0]
    # the network: the pass where the two largest groups meet; the largest group's share of the box after each pass
    group, most, network, share = np.bincount(label).astype(float), 0, np.inf, [(0.0, np.bincount(label).max() / G**3)]
    for i in order:
        if min(group[i], group[deeper[i]]) > most:
            most, network = min(group[i], group[deeper[i]]), 1 + wall[i]
        group[deeper[i]] += group[i]
        share.append((1 + wall[i], max(share[-1][1], group[deeper[i]] / G**3)))
    highest = network if highest is None else highest
    parent = np.where(np.nan_to_num(1 + wall, nan=np.inf) < highest, deeper, -1)

    def chain(i, p):
        out = [i]
        while p[out[-1]] >= 0:
            out.append(p[out[-1]])
        return out
    up = [chain(i, parent) for i in range(n)]
    ratio = np.where(deeper >= 0, (1 + wall) / (1 + v[cells]), np.inf)

    def mains(c):
        out = np.arange(n)
        for _ in range(n):
            out = np.where((deeper[out] >= 0) & (ratio[out] < c), across[out], out)
        return out
    pos = (np.stack(np.unravel_index(cells, (G,) * 3), 1) + 0.5) * BOX / G
    wall_pos = np.where(at[:, None] >= 0, (np.stack(np.unravel_index(np.maximum(at, 0), (G,) * 3), 1) + 0.5) * BOX / G, np.nan)
    whole = {k: np.array([sum(x[j] for j in range(n) if i in up[j]) for i in range(n)]) for k, x in (("vol", vol), ("mass", mass))}
    main = mains(least)
    want = dict(pos_mpc=pos, delta=v[cells], parent=parent, wall=wall, wall_pos_mpc=wall_pos, across=across, beside=beside, ratio=ratio,
                level=np.array([len(u) - 1 for u in up]), inside=np.array([sum(i in u for u in up) - 1 for i in range(n)]),
                volume_mpc3=vol, volume_all_mpc3=whole["vol"], radius_mpc=np.cbrt(3 * vol / (4 * np.pi)),
                radius_all_mpc=np.cbrt(3 * whole["vol"] / (4 * np.pi)), mass_msun=mass, mass_all_msun=whole["mass"], main=main,
                main_volume_mpc3=np.bincount(main, vol, n), main_mass_msun=np.bincount(main, mass, n),
                main_radius_mpc=np.cbrt(3 * np.bincount(main, vol, n) / (4 * np.pi)))
    near = around(G)
    touch = {(a, b) for a, b in zip(np.repeat(label, 26), label[near].ravel()) if a != b}
    want["neighbours"] = np.bincount([a for a, _ in touch], minlength=n)
    # the figures' curves
    cut = 10 ** (np.arange(41) / 40)
    under = v[cells] < 0
    keep = [(mains(c) == np.arange(n)) & under for c in cut]
    want["cut_ratio"], want["cut_voids"] = cut, np.array([k.sum() for k in keep])
    want["cut_radius_median_mpc"] = np.array([np.median(np.cbrt(3 * np.bincount(mains(c), vol, n)[k] / (4 * np.pi))) if k.any() else np.nan
                                              for c, k in zip(cut, keep)])
    want["joined_density"] = 0.02 * np.arange(101)
    want["joined_largest_share"] = np.array([max(s for w, s in share if w < x or w == 0) for x in want["joined_density"]])
    return want, network, highest, label.reshape((G,) * 3), up, (ratio, deeper, np.diff(np.sort(np.concatenate([v[cells], wall[at >= 0]]))).min())


def differ(t, want):
    return [k for k, w in want.items() if t[k].shape != w.shape or not (
        np.array_equal(t[k], w) if w.dtype.kind == "i" else np.allclose(t[k], w, rtol=2e-5, atol=2e-6, equal_nan=True))]


# a random field with a red spectrum, as the density of voids and walls
k = 2 * np.pi * np.fft.fftfreq(G)
k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
k2[0, 0, 0] = 1
s = np.fft.ifftn(np.fft.fftn(rng.normal(size=(G,) * 3)) * k2**-0.4).real
rho = np.exp(1.3 * (s - s.mean()) / s.std())
rho /= rho.mean()
box = write(TMP / "a", rho, 5_000_000)

rc, log = run(box, TMP / "a.h5", "--threads", 4, "--csv", TMP / "text/a.csv")
check("lamina void-tree on a box exits 0", rc == 0, log[-600:])
if rc == 0:
    t, at = table(TMP / "a.h5")
    want, network, highest, label, up, (ratio, deeper, gap) = reference(rho)
    n, want_a = len(want["delta"]), want
    check(f"the test field has voids inside voids inside voids and no two passes alike ({n} basins, {want['level'].max() + 1} levels)",
          n > 60 and want["level"].max() >= 2 and gap > 3e-7 and 0 < (want["parent"] >= 0).sum() < n - 2, f"{gap:.1e}")
    bad = differ(t, want)
    check("centres, parents, walls and what is behind them, ratios, levels, voids inside, volumes, masses, neighbours and the "
          "figures' curves as by flooding", not bad, str(bad))
    check(f"  the voids become one network over walls of {network:.2f}", np.isclose(at["network_density"], network, rtol=1e-5)
          and at["max_wall"] == at["network_density"], str(at["network_density"]))
    check("  the basin behind a wall is not always the parent, nor the one before it always the void itself",
          (want["across"] != deeper).sum() > 10 and (want["beside"] != np.arange(n))[deeper >= 0].sum() > 5)
    have = deeper >= 0
    x = int(at["map_void"])
    lo = int(np.floor((want["pos_mpc"][x, 0] - SIGMA) / BOX * G))
    slab = rho[np.arange(lo, lo + 4) % G].mean(0)
    plane = label[int(want["pos_mpc"][x, 0] / BOX * G)]
    check("  the slab of the map: through the void with the most voids inside, two smoothing lengths deep, with the basins of its middle",
          want["inside"][x] == want["inside"].max() and at["map_position_mpc"] == t["pos_mpc"][x, 0] and at["redshift"] == 0.5 and np.allclose(t["map"], slab, rtol=1e-5) and (t["map_basin"] == plane).mean() > 0.95
          and set(np.unique(t["map_basin"])) <= {-1, *np.unique(plane)}, f"{(t['map_basin'] == plane).mean():.2f} {abs(t['map'] - slab).max():.1e}")

    kernel = 5e6 / BOX**3 * (4 * np.pi) ** 1.5 * SIGMA**3
    walls = np.where(have, want["wall"], network - 1)       # the deepest void has none: where the network forms
    above = (walls - want["delta"]) / np.sqrt((1 + (want["delta"] + walls) / 2) / kernel)
    parent_above = np.where(have, (want["delta"] - want["delta"][deeper]) / np.sqrt((1 + (want["delta"] + want["delta"][deeper]) / 2) / kernel), np.nan)
    check("the wall in units of the particles' noise, with the particles counted from the header", at["particles"] == 5e6
          and np.isclose(at["particles_in_kernel"], kernel) and np.allclose(t["above_noise"], above, rtol=1e-3, atol=2e-3)
          and np.allclose(t["above_parent"], parent_above, rtol=1e-3, atol=2e-3, equal_nan=True)
          and np.array_equal(t["noise_voids"], [((above >= x) & (want["delta"] < 0)).sum() for x in t["noise_level"]]))
    # the chance of it: at the levels of the curve the number of noise's basins there, straight in the logarithm between them
    levels, share = t["noise_level"], np.log(t["noise_alone"] / at["noise_basins"])
    check("  noise's share falls smoothly with the level: no number of the table stands out", abs(np.diff(share, 2))[1:].max() < 0.2)
    slope = (share[-1] - share[-2]) / 0.25
    chance = np.exp(np.where(above <= 5, np.interp(above, levels, share), share[-1] + slope * (above - 5)))
    clear = int(((chance * at["noise_basins"] < 1) & (want["delta"] < 0)).sum())
    check(f"  the chance of it, and how many stand out ({clear})", np.allclose(t["noise_chance"], chance, rtol=1e-2)
          and np.isclose(at["noise_basins"], (BOX / SIGMA) ** 3 / 81.1) and 5 < clear < (want['delta'] < 0).sum() - 10 and f", {clear} stand out" in log, log[-300:])
    # past 3.5 the minima of a Gaussian field deeper than 1.2 more: the peaks' density of Bardeen et al. 1986, eqs. for the
    # differential density with gamma^2 = 3/5 (white noise under a Gaussian), and the volume that has one minimum
    x, nu = np.linspace(0, 12, 4001), np.linspace(-6, 14, 4001)
    f = (x**3 - 3 * x) / 2 * (erf(x * 2.5**0.5) + erf(x * 0.625**0.5)) + (2 / (5 * np.pi)) ** 0.5 * (
        (31 * x**2 / 4 + 8 / 5) * np.exp(-5 * x**2 / 8) + (x**2 / 2 - 8 / 5) * np.exp(-5 * x**2 / 2))
    g = np.array([_trapz(f * np.exp(-((x - 0.6**0.5 * v) ** 2) / 0.8) / (0.8 * np.pi) ** 0.5, x) for v in nu])
    peaks = np.exp(-(nu**2) / 2) * g                          # per (2 pi)^2 R*^3, R* = sqrt(6/5) R
    total = _trapz(peaks, nu)
    theory = [_trapz(np.where(nu >= v + 1.2, peaks, 0), nu) / total for v in (3.5, 4.0, 4.5, 5.0)]
    ours = np.exp(np.interp((3.5, 4.0, 4.5, 5.0), levels, share))
    check("  noise's own basins: their volume, and the share of the deep ones, as in the theory of Gaussian fields",
          np.isclose((2 * np.pi) ** 2 * 1.2**1.5 / total, 81.1, rtol=2e-3) and np.allclose(ours, theory, rtol=0.12), f"{ours} {theory}")

    rows = np.genfromtxt(TMP / "text/a.csv", delimiter=",", names=True)
    pairs = dict(delta="delta", parent="parent", wall_delta="wall", ratio="ratio", level="level", inside="inside", radius_mpc="radius_mpc",
                 volume_mpc3="volume_mpc3", mass_msun="mass_msun", radius_all_mpc="radius_all_mpc", above_noise="above_noise",
                 noise_chance="noise_chance", main="main")
    check("--csv: the same voids as text", len(rows) == n and np.allclose(np.stack([rows[a + "_mpc"] for a in "xyz"], 1), t["pos_mpc"], rtol=1e-4)
          and all(np.allclose(rows[a], t[b], rtol=1e-4, equal_nan=True) for a, b in pairs.items()))

    v = gaussian_filter(rho, SIGMA / BOX * G, mode="wrap", truncate=8) - 1
    for most, how in ((24, "blocks of two"), (10, "no whole number of cells in each: their middles")):
        rc, log = run(box, TMP / "cells.h5", "--cells", most)
        tc, ac = table(TMP / "cells.h5")
        x = (np.arange(most) + 0.5) * G / most
        d = (v.reshape(most, 2, most, 2, most, 2).mean((1, 3, 5)) if most == 24 else
             map_coordinates(v, np.stack(np.meshgrid(x, x, x, indexing="ij")) - 0.5, order=1, mode="grid-wrap"))
        check(f"--cells {most}: the basins on that many cells a side ({how})", rc == 0 and ac["cells"] == most and tc["cells_delta"].shape == (most,) * 3
              and np.array_equal(tc["cells_label"], label[np.ix_(*[x.astype(int)] * 3)]) and np.allclose(tc["cells_delta"], d, atol=2e-4), log[-300:])

    for args, kw in ((("--max-wall", 0.5), dict(highest=0.5)), (("--min-ratio", 1.5), dict(least=1.5)), (("--max-wall", 100), dict(highest=100.0))):
        rc, log = run(box, TMP / "b.h5", *args)
        tb, ab = table(TMP / "b.h5")
        wb = reference(rho, **kw)[0]
        void, least = wb["delta"] < 0, kw.get("least", 1.0)
        said = f"{(wb['parent'][void] >= 0).sum()} inside another" + (
            f", {(wb['main'] == np.arange(n))[void].sum()} with a wall {least:g} times" if least > 1 else "")
        bad = differ(tb, wb) + [w for w, ok in (("max_wall", np.isclose(ab["max_wall"], kw.get("highest", network))),
                                                ("min_ratio", ab["min_ratio"] == least), (said, said in log)) if not ok]
        check(f"{args[0]} {args[1]}: {(wb['parent'] >= 0).sum()} voids inside another, {len(np.unique(wb['main']))} main ones, as by flooding",
              rc == 0 and not bad, log[-300:] + str(bad))
    rc, log = run(box, TMP / "light.h5", sigma=1.0)
    light = reference(rho, sigma=1.0)[0]
    met = np.unique(light["wall_pos_mpc"][~np.isnan(light["wall"])], axis=0, return_counts=True)[1]
    bad = differ(table(TMP / "light.h5")[0], light)
    check(f"half a cell of smoothing: {(met > 1).sum()} cells where three voids or more meet, as by flooding", rc == 0 and (met > 1).sum() > 10 and not bad, str(bad))
    rc, log = run(box, TMP / "one.h5", "--threads", 1)
    one = table(TMP / "one.h5")[0]
    check("one thread: the same table, byte for byte", rc == 0 and one.keys() == t.keys()
          and all(np.array_equal(one[k], t[k], equal_nan=t[k].dtype.kind == "f") for k in t), log[-300:])
    rc, log = run(box, TMP / "none.h5", "--particles", 0)
    none = table(TMP / "none.h5")[0]
    check("--particles 0: no noise", rc == 0 and np.isnan(none["above_noise"]).all() and len(none["noise_level"]) == 0 and "noise" not in log, log)

    # the same grid in other surroundings
    rc, log = run(write(TMP / "moved", rho, 5_000_000, corner=-BOX / 2), TMP / "moved.h5")
    moved, am = table(TMP / "moved.h5")
    check("a box whose corner is not at 0: the places count from there, all else the same", rc == 0 and am["map_position_mpc"] == at["map_position_mpc"] - BOX / 2
          and all(np.allclose(moved[k], t[k] - (BOX / 2 if k in ("pos_mpc", "wall_pos_mpc") else 0), equal_nan=True) for k in t), log[-300:])
    rc, log = run(write(TMP / "own", rho, 3 * 2**32 + 5, source=TMP / "mine.h5", om=1.0), TMP / "own.h5")
    own, ao = table(TMP / "own.h5")
    check("a run with its own snapshot file: the masses in that one's cosmology, and its particles, more than 2^32",
          rc == 0 and np.allclose(own["mass_msun"], t["mass_msun"] / OM, rtol=1e-6) and ao["particles"] == 3 * 2**32 + 5
          and ao["omega_m"] == 1 and ao["hubble_h"] == HUB, str(ao["particles"]))
    rc, log = run(write(TMP / "zoom", rho, 1000, zoom=True), TMP / "zoom.h5")
    check("particles of several masses, as a zoom's: no noise, and it says so", rc == 0 and table(TMP / "zoom.h5")[1]["particles"] == 0
          and "--particles" in log, log[-300:])
    g = 96
    k1 = np.fft.fftfreq(g)
    red = np.fft.ifftn(np.fft.fftn(rng.normal(size=(g,) * 3)) * np.exp(-40 * (k1[:, None, None]**2 + k1[None, :, None]**2 + k1[None, None]**2))).real
    red = np.exp(red / red.std())
    fine = red.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    rc, log = run(write(TMP / "coarse", red, 5_000_000), TMP / "coarse.h5", sigma=8.0)
    rc2, log2 = run(write(TMP / "fine", fine, 5_000_000), TMP / "fine.h5", sigma=8.0)
    (ca, _), (fi, af) = table(TMP / "coarse.h5"), table(TMP / "fine.h5")
    check(f"a grid of 16 cells in the smoothing length: read in blocks of 8 cells, the same table ({len(ca['delta'])} voids)",
          rc == rc2 == 0 and af["grid"] == g and len(ca["delta"]) > 8
          and all(ca[k].shape == fi[k].shape and np.allclose(ca[k], fi[k], rtol=1e-4, atol=1e-6, equal_nan=True) for k in t if k != "map"), log2[-300:])
    den = TMP / "fine/snapdir_099/ps_output.a_den"
    p = subprocess.run([str(LAMINA), "coarse", str(den.with_name("ps_output")), "--levels", str(g)], capture_output=True, text=True)
    at, kept = os.stat(den).st_mtime_ns, den.read_bytes()
    fine[::-1].astype(np.float32).tofile(den)             # (other values, unseen by the copy's stamp: who reads them is told)
    os.utime(den, ns=(at, at))
    rc, log = run(TMP / "fine/snapdir_099", TMP / "copy.h5", "--no-map", sigma=8.0)
    os.utime(den)                                         # (a copy of an earlier grid)
    rc2, log2 = run(TMP / "fine/snapdir_099", TMP / "whole.h5", "--copies", sigma=8.0)
    den.write_bytes(kept)
    os.utime(den, ns=(at, at))
    co, wh = table(TMP / "copy.h5")[0], table(TMP / "whole.h5")[0]
    check("  off the coarse copy of those blocks, the same table; the whole grid where the copy is an earlier one's (also with an older script's --copies); --no-map: no map",
          p.returncode == rc == rc2 == 0 and not np.array_equal(wh["pos_mpc"], fi["pos_mpc"]) and set(fi) - set(co) == {"map", "map_basin"}
          and all(co[k].shape == fi[k].shape and np.allclose(co[k], fi[k], rtol=1e-4, atol=1e-6, equal_nan=True) for k in co),
          (p.stderr + log + log2)[-500:])
    rc, log = run(box, TMP / "usual.h5", sigma=None)
    check("without --smooth-mpc: 10 cells of a 512^3 grid of the box", rc == 0 and np.isclose(table(TMP / "usual.h5")[1]["sigma_mpc"], 10 * BOX / 512))

    rc, log = run(TMP / "fine/snapdir_099", TMP / "blocks.h5", sigma=7.0)
    check("  14 cells in it: the grid's own cells", rc == 0 and table(TMP / "blocks.h5")[1]["grid"] == 2 * g)
    both = TMP / "both/snapdir_099"
    write(TMP / "both", rho)
    np.asarray(rho[::-1] ** 0.5, np.float32).tofile(both / "output.a_den")
    (both / "output.gui.json").write_text(json.dumps({"dim": 3, "periodic": True}))
    rc, log = run(both, TMP / "dtfe.h5", "--estimator", "dtfe", "--box-mpc", BOX)
    want = reference(np.asarray(rho[::-1] ** 0.5, np.float32).astype(float))[0]
    bad = differ(table(TMP / "dtfe.h5")[0], want) if rc == 0 else log
    check("--estimator dtfe: the folder's other grids, their box from --box-mpc", rc == 0 and not bad, str(bad))

    # empty regions, a light smoothing: no wall below its centre, every void counts
    lumps = np.zeros((G,) * 3)
    np.add.at(lumps, tuple(np.floor(rng.normal(rng.integers(0, G, (80, 1, 3)), 2.5, (80, 750, 3)).reshape(-1, 3)).astype(int).T % G), 1.0)
    rc, log = run(write(TMP / "lumps", lumps / lumps.mean(), 60000), TMP / "lumps.h5", sigma=0.4 * BOX / G)
    lu, al = table(TMP / "lumps.h5")
    h = np.isfinite(lu["wall"])
    w, d, one = lu["wall"][h], lu["delta"][h], al["particles_in_kernel"]
    check("  the centre's density no less than 1e-6, the noise's no less than of one particle in the kernel", (d < -0.99).sum() > 50
          and np.allclose(lu["ratio"][h], np.maximum(1, (1 + w) / np.maximum(1 + d, 1e-6)), rtol=1e-3)
          and np.allclose(lu["above_noise"][h], (w - d) / np.sqrt(np.maximum(1 + (w + d) / 2, 1 / one) / one), rtol=1e-3, atol=2e-3))
    check("empty regions: ratios of 1 or more, every void counts, the noise a number", rc == 0 and (lu["ratio"] >= 1).all()
          and (lu["main"] == np.arange(len(lu["main"]))).all() and lu["cut_voids"][0] == (lu["delta"] < 0).sum()
          and np.isfinite(lu["above_noise"]).all() and (lumps == 0).mean() > 0.5, log[-300:])
    bad = rho.copy()
    bad[1, 2, 3] = np.nan
    rc, log = run(write(TMP / "nan", bad), TMP / "nan.h5")
    check("refused: a grid with a value that is no number", rc == 1 and "not numbers" in log and not (TMP / "nan.h5").exists(), log[-300:])

    # no room for the table, as on a full disk: said in one line, no crash at the end, nothing left
    def little(room):
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (room, room))
    (TMP / "full").mkdir()
    for room in (4096, 100_000, 600_000) if resource else ():
        p = subprocess.run([str(LAMINA), "void-tree", box, "-o", str(TMP / "full" / "x.h5"), "--smooth-mpc", str(SIGMA), "--cells", str(G)], capture_output=True, text=True,
                           preexec_fn=lambda: little(room))
        said = p.stderr.strip().splitlines()[-1]
        check(f"  a disk with room for {room} bytes", p.returncode == 1 and said.startswith("lamina void-tree: Unable to ") and "File too large)" in said
              and not list((TMP / "full").iterdir()), f"{p.returncode} {p.stderr[-400:]}")

    # three voids made by hand, the middle one inside the deep one, the shallow one inside the middle one; one far away on its own
    x = (np.indices((G,) * 3) + 0.5) * BOX / G
    wells = (((12, 48, 48), .80, 8.), ((42, 48, 48), .65, 7.), ((62, 48, 48), .50, 5.), ((80, 5, 5), .60, 8.))
    made = np.ones((G,) * 3)
    for c, depth, size in wells:
        r = x - np.reshape(c, (3, 1, 1, 1))
        r -= BOX * np.round(r / BOX)
        made -= depth * np.exp(-0.5 * (r**2).sum(0) / size**2)
    rc, log = run(write(TMP / "c", made), TMP / "c.h5", "--max-wall", 0.95, sigma=2.5)
    c, _ = table(TMP / "c.h5")
    near = [int(np.argmin(np.linalg.norm(c["pos_mpc"] - np.array(w[0]), axis=1))) for w in wells]
    deep, middle, shallow, alone = near
    check("a field made by hand: the shallow void lies inside the middle one, that inside the deep one, the far one in none",
          rc == 0 and [c["parent"][v] for v in near] == [-1, deep, middle, -1] and [c["level"][v] for v in near] == [0, 1, 2, 0]
          and c["inside"][deep] == 2 and 12 < c["wall_pos_mpc"][middle, 0] < 42 < c["wall_pos_mpc"][shallow, 0] < 62, str(c["parent"][near]))

    # two rows of three voids each that join into one network, and a small void on its own, the deepest of all: the network
    # becomes part of that one at last, but forms where the two rows meet
    made = np.ones((G,) * 3)
    rows = [((a, b, 48), .62 - .01 * i, 7.5) for i, (a, b) in enumerate([(12, 20), (30, 20), (48, 20), (12, 44), (30, 44), (48, 44)])]
    for c, depth, size in [*rows, ((78, 80, 5), .92, 6.)]:
        r = x - np.reshape(c, (3, 1, 1, 1))
        r -= BOX * np.round(r / BOX)
        made *= 1 - depth * np.exp(-0.5 * (r**2).sum(0) / size**2)
    made *= 1 + 0.02 * np.cos(2 * np.pi * x / BOX + 1.5).sum(0)
    rc, log = run(write(TMP / "net", made), TMP / "net.h5", sigma=2.5)
    want, network = reference(made, sigma=2.5)[:2]
    ne, at_net = table(TMP / "net.h5")
    v = int(np.argmin(ne["delta"]))
    last = 1 + np.nanmax(ne["wall"][ne["delta"] < -0.3])
    check(f"a network and one small deeper void: one network over walls of {network:.2f}, not {last:.2f} where that void takes it in",
          rc == 0 and not differ(ne, want) and np.isclose(at_net["network_density"], network) and np.allclose(ne["pos_mpc"][v], (78, 80, 5), atol=3)
          and network < 0.9 * last and ne["inside"][v] == 0, f"{log[-300:]} {differ(ne, want)} {ne['delta']} {ne['wall']} {ne['parent']}")

    # random points: the noise as it says
    g, points, cells = 96, 3_000_000, 4.0
    got, wide = [], (g / cells) ** 3 / 81.1
    for i in range(3):
        rho_p = np.bincount(rng.integers(0, g**3, points), minlength=g**3).reshape((g,) * 3).astype(float)
        rc, log = run(write(TMP / f"p{i}", rho_p, points, box=float(g)), TMP / "p.h5", sigma=cells)
        got.append(table(TMP / "p.h5"))
    above = np.concatenate([p[0]["above_noise"] for p in got])
    for x in (0.5, 1.0, 2.0):
        i = int(4 * x)
        want_n = 3 * got[0][0]["noise_alone"][i]
        check(f"random points: {(above >= x).sum()} voids stand out {x:g} times the noise, {want_n:.0f} expected",
              abs((above >= x).sum() - want_n) < 4 * np.sqrt(want_n), f"{(above >= x).sum()}")
    check(f"  {len(above) // 3} basins a box, {got[0][1]['noise_basins']:.0f} expected", np.isclose(got[0][1]["noise_basins"], wide)
          and abs(len(above) / 3 / wide - 1) < 0.12)
    clear = [int((p[0]["noise_chance"] * wide < 1).sum()) for p in got]
    check(f"  about one a box stands out as clearly as one in the box should ({clear})", sum(clear) <= 9)
    deepest = [p[0]["above_noise"][np.argmin(p[0]["delta"])] for p in got]
    check(f"  the deepest of each box is noise too ({max(deepest):.1f} times)", max(deepest) < 5)

    p, drawn = plot(TMP / "a.h5", TMP / "figs")
    names = {f"{f}.{e}" for f in ("voids_inside_voids", "void_tree", "voids_by_wall", "voids_join_into_a_network", "voids_above_noise")
             for e in ("png", "pdf")}
    check("plot_void_tree.py draws the table, each figure as a PNG and a PDF", p.returncode == 0 and drawn == names, p.stderr[-600:] + str(sorted(drawn)))
    # the numbers they show
    sys.path[:0] = [str(REPO / "python"), str(REPO / "python/plot")]
    import plot_void_tree as pt
    kept, shown, calls = {}, [], []
    save, outline, measure = pt.style.save_figure, pt.style.outline, pt.lamina.run
    pt.style.save_figure = lambda fig, path, **kw: kept.__setitem__(Path(path).stem, fig.axes[0])
    pt.style.outline = lambda ax, mask, *a, **kw: (shown.append(np.array(mask).tobytes()), outline(ax, mask, *a, **kw))
    pt.lamina.run = lambda cmd, *a: (calls.append([cmd, *map(str, a)]), shutil.copy(TMP / "a.h5", a[a.index("-o") + 1]))
    pt.main(["--sim", "box", "--snap", "33", "--prefix", "ps_mw", "--smooth-mpc", "4", "--data-root", str(TMP), "--out", str(TMP / "figs3")])
    pt.style.save_figure, pt.style.outline, pt.lamina.run = save, outline, measure
    lines = {f: [np.array(x.get_data(), float) for x in ax.lines] for f, ax in kept.items()}
    at_top, image = np.array([u[-1] for u in up]), kept["voids_inside_voids"].images[0]
    top_map = np.where(t["map_basin"] >= 0, at_top[t["map_basin"]], -1)
    inner = [v for v in np.unique(t["map_basin"]) if v >= 0 and want_a["inside"][at_top[v]] > 0]
    masks = [(t["map_basin"] == v).tobytes() for v in inner] + [(top_map == v).tobytes() for v in np.unique(top_map) if v >= 0]
    m, some, first = t["cut_voids"] >= 3, t["noise_voids"] > 0, int(np.argmax(np.where(t["inside"] < pt.MOST, t["inside"], -1)))
    held = [v for v in range(n) if first in up[v]]
    *stems, dots = lines["void_tree"]
    where = {v: dots[0][np.argmin(abs(dots[1] - 1 - t["delta"][v]))] for v in held}
    ends = {(where[v], 1 + t["delta"][v], where[int(t["parent"][v])], 1 + t["wall"][v]) for v in held if v != first}
    ends.add((where[first], 1 + t["delta"][first], where[first], max(1 + t["wall"][v] for v in held if t["parent"][v] == first)))
    drawn_net = lines["voids_join_into_a_network"][0]
    own, alone = kept["voids_above_noise"].lines
    bad = [name for name, ok in (
        ("the map", np.allclose(np.clip(image.get_array(), -1, 1.4), np.clip(np.log10(t["map"].T), -1, 1.4), atol=1e-5)),
        ("its scale", np.allclose(image.get_clim(), np.log10((0.1, 30)))),
        ("the outlines", sorted(shown) == sorted(masks)),
        ("the tree", len(stems) == len(held) and all(min(np.abs(np.array(e) - (x[0][0], x[1][0], x[0][-1], x[1][-1])).max() for x in stems) < 1e-6 for e in ends)),
        ("  no line across another", not any(sorted(a[0][[0, -1]])[0] < b[0][0] < sorted(a[0][[0, -1]])[1] and b[1][0] < a[1][-1] < b[1][1] for a in stems for b in stems)),
        ("voids by wall", np.allclose(lines["voids_by_wall"][0], (t["cut_ratio"][m], t["cut_voids"][m]))),
        ("the network", drawn_net.shape[1] > 20 and np.allclose(drawn_net, (t["joined_density"][:drawn_net.shape[1]], t["joined_largest_share"][:drawn_net.shape[1]]))),
        ("the noise", np.allclose(lines["voids_above_noise"][0], (t["noise_level"][some], t["noise_voids"][some])) and own.get_label() == "voids of the box"
         and np.isin(lines["voids_above_noise"][1][1], t["noise_alone"]).all() and alone.get_label() == "of a box of noise alone"),
        ("what it asks lamina for", calls == [["void-tree", str(TMP / "box/snapdir_033/ps_mw"), "-o", str(TMP / "figs3/void_tree.h5"), "--smooth-mpc", "4.0"]])) if not ok]
    check("  the figures show the table's numbers", not bad, f"{bad} {calls}")
    # few voids: a figure with nothing to show is left out, and one of an earlier run removed
    rc, log = run(box, TMP / "few.h5", sigma=16.0)
    few, _ = table(TMP / "few.h5")
    p, drawn = plot(TMP / "few.h5", TMP / "figs")
    check(f"  {(few['delta'] < 0).sum()} voids: no figure of the walls", rc == 0 and (few["delta"] < 0).sum() < 3 and p.returncode == 0
          and drawn == {f for f in names if "by_wall" not in f and "void_tree" not in f}, p.stderr[-600:] + str(sorted(drawn)))
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_void_tree.py"), box, "--smooth-mpc", str(SIGMA), "--out", str(TMP / "figs2")],
                       capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg", LAMINA_BIN=str(LAMINA)))
    check("  and measures an output itself", p.returncode == 0 and table(TMP / "figs2/void_tree.h5")[1]["sigma_mpc"] == SIGMA, p.stderr[-600:])

for args, code, said in ((("--max-wall", 0), 2, "--max-wall"), (("--min-ratio", 0.5), 2, "--min-ratio"), (("--particles", -5), 2, "--particles")):
    rc, log = run(box, TMP / "x.h5", *args)
    check(f"refused: {args[0]} {args[1]}", rc == code and said in log and not (TMP / "x.h5").exists(), log)
p = subprocess.run([str(LAMINA), "void-tree", box], capture_output=True, text=True)
check("refused: no table named", p.returncode == 2 and "-o" in p.stderr)
rc, log = run(str(TMP), TMP / "x.h5")
check("refused: a folder without grids", rc == 1 and not (TMP / "x.h5").exists(), log)

sys.exit(summary())
