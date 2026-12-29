#!/usr/bin/env python3
"""Tests for ./lamina halos (src/analysis/tools/tool_halos.cc, groupcat.cc, sublink.cc) on a synthetic simulation whose haloes are
known: SubLink trees written depth first (main branches that skip a snapshot, secondary progenitors with branches of their own
whose mass peaks in the past, centrals and satellites), as two chunks with LastProgenitorID and as the merged file with h-free
floats and without it; FoF/Subfind catalogues in chunks (one without groups) and merged; group-ordered particles in raw chunks
(float32 and float64, a missing last chunk, none at all) and in a merged h-free snapshot; PS-DTFE and DTFE grids (float32 and
float64, another grid set, an unaveraged one, a damaged grid, a folder without the units header):
  * every per-snapshot number of every tracked halo against the halo as it was made: size, shape, orientation, spin, mergers,
    environment; the halos chosen (n-halos most massive centrals, or --subhalos with one not in the trees); the tables against
    stored numbers too (tests/_answers.py);
  * --min-ratio, --max-particles, --no-environment, --prefix/--raw, --estimator dtfe;
  * a start snapshot without a group catalogue (the header from a snapshot file); refusals;
  * plot_halo_tracking.py draws the table and keeps its .npz files.
Usage:  python3 tests/py_lamina_halos_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _answers import Answers
from _harness import REPO, Skip, check, setup, summary
from _plain_sums import redshifts

TMP = Path(setup("lamina_halos_", paths=("python", "python/plot"), mpl_agg=True))
answers = Answers("py_lamina_halos_test", TMP)
os.environ["LAMINA_FIGURES_ROOT"] = str(TMP / "figures")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
H = 0.6774
BOX_H = 20000.0                               # ckpc/h
NG = 16                                       # grid cells per side
SIMNAME, SIM2NAME = "HALO-1-Dark", "HALO-2-Dark"
SIM, SIM2 = TMP / SIMNAME, TMP / SIM2NAME
TREE_SNAPS = (99, 91, 84, 78, 72, 67, 59, 50, 40, 33)
ZOF = {99: 0.0, 91: 0.1, 84: 0.2, 78: 0.3, 72: 0.4, 67: 0.5, 59: 0.7, 50: 1.0, 40: 1.5, 33: 2.0}
GROUPCATS = (99, 91, 84, 72, 67, 50)          # 84 merged; 72 has no particles; 33 nothing


class Node:
    def __init__(self, snap, mass, pos):
        self.snap, self.mass, self.pos = snap, mass, pos
        self.children = []                    # the first: the main progenitor
        self.sf = self.id = self.grp = None
        self.central = True
        self.points, self.there = np.zeros((0, 3)), False       # its particles, and whether a snapshot file has them


def build_trees(rng):
    """The trees: 40 roots at snapshot 99 (and 6 at 84 that end there), each with a main branch back in time (some
    skip a snapshot) and secondary progenitors with short branches of their own."""
    roots = []

    def branch(snap0, mass0, pos0, length, skip):
        snaps = [s for s in TREE_SNAPS if s <= snap0][:length]
        if skip and len(snaps) > 4:
            del snaps[2]
        nodes = []
        for d, s in enumerate(snaps):
            p = np.mod(pos0 - np.array([30.0, -12.0, 8.0]) * (snap0 - s) + rng.normal(scale=5.0, size=3) * (d > 0), BOX_H)
            nodes.append(Node(s, mass0 * (0.9 ** d) * rng.uniform(0.95, 1.05), p))
        for a, b in zip(nodes, nodes[1:]):
            a.children.append(b)
        return nodes

    for k in range(46):
        snap0 = 99 if k < 40 else 84
        mass0 = float(np.exp(rng.normal(1.5, 1.2)))
        pos0 = rng.random(3) * BOX_H
        if k in (3, 11):
            pos0[0] = BOX_H - 15.0            # straddles the box edge
        main = branch(snap0, mass0, pos0, int(rng.integers(3, 11)), skip=(k % 5 == 2))
        roots.append(main[0])
        for d in range(len(main) - 1):        # secondaries merging into main[d]
            for _ in range(int(rng.integers(0, 3))):
                sec_len = int(rng.integers(1, 4))
                s0 = main[d + 1].snap
                sec = branch(s0, main[d + 1].mass * rng.uniform(0.03, 0.9), main[d].pos + rng.normal(scale=200.0, size=3),
                             sec_len, skip=False)
                if len(sec) > 1:              # its mass peaks in the past
                    sec[1].mass = sec[0].mass * rng.uniform(1.1, 2.5)
                main[d].children.append(sec[0])
    return roots


def depth_first(roots):
    rows = []

    def visit(n, desc):
        n.desc = desc
        rows.append(n)
        for c in n.children:
            visit(c, n)
        n.last = rows[-1]

    for r in roots:
        visit(r, None)
    return rows


def assign_catalogues(rows, rng):
    """Per snapshot: groups of 1-3 subhalos in a random order, the first one the central; SubfindID = the position."""
    by_snap = {}
    for n in rows:
        by_snap.setdefault(n.snap, []).append(n)
    cats = {}
    for s, nodes in by_snap.items():
        order = [nodes[i] for i in rng.permutation(len(nodes))]
        groups, i = [], 0
        while i < len(order):
            size = int(rng.integers(1, 4))
            groups.append(order[i:i + size])
            i += size
        flat = []
        for g, members in enumerate(groups):
            for j, n in enumerate(members):
                n.sf, n.grp, n.central = len(flat), g, j == 0
                flat.append(n)
        cats[s] = (groups, flat)
    return cats


def particles(n, rng):
    """A subhalo's particles: an ellipsoid of random orientation about its position (some too few for a shape)."""
    count = 0 if n.mass < 0.25 else 30 if n.mass < 0.6 else int(min(1500, 60 + n.mass * 25))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    ax = np.array([40.0, 24.0, 11.0]) * rng.uniform(0.6, 1.4)
    x = n.pos + (rng.normal(size=(count, 3)) * ax) @ q.T
    return np.mod(x, BOX_H)


def write_trees(rows, folder, combined=False):
    import h5py
    folder.mkdir(parents=True, exist_ok=True)
    base = 1000
    for k, n in enumerate(rows):
        n.id = base + k
    first_of = {}
    for n in rows:
        if n.central:
            first_of[(n.snap, n.grp)] = n.id
    rng = np.random.default_rng(9)
    cols = {
        "SubhaloID": np.array([n.id for n in rows], np.int64),
        "SubhaloIDRaw": np.array([n.snap * 10 ** 12 + n.sf for n in rows], np.int64),
        "LastProgenitorID": np.array([n.last.id for n in rows], np.int64),
        "SnapNum": np.array([n.snap for n in rows], np.int16),
        "SubfindID": np.array([n.sf for n in rows], np.int32),
        "FirstProgenitorID": np.array([n.children[0].id if n.children else -1 for n in rows], np.int64),
        "NextProgenitorID": np.array([-1] * len(rows), np.int64),
        "DescendantID": np.array([n.desc.id if n.desc else -1 for n in rows], np.int64),
        "FirstSubhaloInFOFGroupID": np.array([first_of[(n.snap, n.grp)] for n in rows], np.int64),
        "SubhaloGrNr": np.array([n.grp for n in rows], np.int32),
        "SubhaloMass": np.array([n.mass for n in rows], np.float32),
        "SubhaloPos": np.array([n.pos for n in rows], np.float32),
        "SubhaloHalfmassRad": rng.uniform(5, 60, len(rows)).astype(np.float32),
        "SubhaloSpin": rng.normal(size=(len(rows), 3)).astype(np.float32) * 100,
        "Group_R_Crit200": rng.uniform(50, 400, len(rows)).astype(np.float32),
    }
    cols["SubhaloSpin"][5] = 0.0              # a spin of no length: NaN
    idx = {n.id: k for k, n in enumerate(rows)}
    for k, n in enumerate(rows):
        n.r_half, n.spin, n.r200c = (cols[name][k].astype(float) for name in ("SubhaloHalfmassRad", "SubhaloSpin", "Group_R_Crit200"))
    for n in rows:
        for a, b in zip(n.children, n.children[1:]):
            cols["NextProgenitorID"][idx[a.id]] = b.id
    floats = ("SubhaloMass", "SubhaloPos", "SubhaloHalfmassRad", "SubhaloSpin", "Group_R_Crit200")
    if combined:
        with h5py.File(folder / "combined_tree_extended.hdf5", "w") as f:
            for k, v in cols.items():
                if k == "LastProgenitorID":
                    continue                  # the merged file here has none: the whole chunk is read
                if k in floats:
                    f[k] = (v / H).astype(np.float32)
                    f[k].attrs["divided_by_h"] = H
                else:
                    f[k] = v
        return
    roots = [k for k, n in enumerate(rows) if n.desc is None]
    cut = roots[len(roots) // 2]              # whole trees in each chunk
    for c, (lo, hi) in enumerate(((0, cut), (cut, len(rows)))):
        with h5py.File(folder / f"tree_extended.{c}.hdf5", "w") as f:
            for k, v in cols.items():
                f[k] = v[lo:hi]


def write_groupcat(sim, s, groups, flat, rng, merged=False):
    import h5py
    d = sim / f"groups_{s:03d}"
    d.mkdir(parents=True, exist_ok=True)
    plist = [particles(n, rng) for n in flat]
    sub_len = np.array([len(p) for p in plist], np.int32)
    fuzz = rng.integers(0, 12, len(groups))
    g_len = np.array([sum(sub_len[n.sf] for n in m) + fz for m, fz in zip(groups, fuzz)], np.int32)
    lt = lambda v: np.column_stack([np.zeros_like(v), v, np.zeros_like(v), np.zeros_like(v), np.zeros_like(v),
                                    np.zeros_like(v)])
    sub = {"SubhaloLenType": lt(sub_len), "SubhaloGrNr": np.array([n.grp for n in flat], np.int32)}
    grp = {"GroupLenType": lt(g_len), "GroupNsubs": np.array([len(m) for m in groups], np.int32),
           "GroupFirstSub": np.array([m[0].sf for m in groups], np.int32)}
    hdr = {"Redshift": ZOF[s], "HubbleParam": H, "BoxSize": BOX_H, "Time": 1 / (1 + ZOF[s])}
    if merged:
        with h5py.File(d / f"combined_fof_subhalo_tab_{s:03d}.hdf5", "w") as f:
            h = f.create_group("Header").attrs
            for k, v in hdr.items():
                h[k] = v
            h["BoxSize"], h["HFreeUnits"] = BOX_H / H, H
            for k, v in sub.items():
                f[f"Subhalo/{k}"] = v
            for k, v in grp.items():
                f[f"Group/{k}"] = v
    else:                                     # three chunks; the last without groups
        g_cut, s_cut = len(groups) // 2, len(flat) // 3
        parts = (((0, g_cut), (0, s_cut)), ((g_cut, len(groups)), (s_cut, 2 * s_cut)), (None, (2 * s_cut, len(flat))))
        for c, (gr, sr) in enumerate(parts):
            with h5py.File(d / f"fof_subhalo_tab_{s:03d}.{c}.hdf5", "w") as f:
                h = f.create_group("Header").attrs
                for k, v in hdr.items():
                    h[k] = v
                for k, v in sub.items():
                    f[f"Subhalo/{k}"] = v[sr[0]:sr[1]]
                if gr is not None:
                    for k, v in grp.items():
                        f[f"Group/{k}"] = v[gr[0]:gr[1]]
    # the particles in FoF-group order: each group's subhalos in order, then its fuzz
    order = []
    for m, fz in zip(groups, fuzz):
        for n in m:
            n.points, n.end = plist[n.sf], sum(map(len, order)) + len(plist[n.sf])
            order.append(plist[n.sf])
        order.append(np.mod(m[0].pos + rng.normal(scale=300.0, size=(int(fz), 3)), BOX_H))
    return np.concatenate(order)


def write_snapshot(sim, s, xyz, kind, rng):
    import h5py
    d = sim / f"snapdir_{s:03d}"
    d.mkdir(parents=True, exist_ok=True)
    hdr = {"Redshift": ZOF[s], "HubbleParam": H, "BoxSize": BOX_H}
    if kind == "merged":                      # h-free ckpc, as 'lamina merge' writes it
        with h5py.File(d / f"combined_{s:03d}.hdf5", "w") as f:
            h = f.create_group("Header").attrs
            for k, v in hdr.items():
                h[k] = v
            h["BoxSize"], h["HFreeUnits"] = BOX_H / H, 1
            h["NumPart_ThisFile"] = np.array([0, len(xyz), 0, 0, 0, 0], np.int64)
            h["MassTable"] = np.array([0, 0.01, 0, 0, 0, 0])
            f["PartType1/Coordinates"] = (xyz / H).astype(np.float32)
        return
    dtype = np.float64 if kind == "f64" else np.float32
    cuts = [0, len(xyz) // 4, len(xyz) // 2 + 7, len(xyz)]
    for c in range(3):
        if kind == "truncated" and c == 2:
            continue                          # the last chunk never arrived
        with h5py.File(d / f"snap_{s:03d}.{c}.hdf5", "w") as f:
            h = f.create_group("Header").attrs
            for k, v in hdr.items():
                h[k] = v
            n = cuts[c + 1] - cuts[c]
            h["NumPart_ThisFile"] = np.array([0, n, 0, 0, 0, 0], np.int32)
            f["PartType1/Coordinates"] = xyz[cuts[c]:cuts[c + 1]].astype(dtype)


def write_grids(sim, s, rng):
    """The grids and the units header (combined_NNN.hdf5) of the snapshots that have them."""
    import h5py
    from scipy import ndimage
    d = sim / f"snapdir_{s:03d}"
    d.mkdir(parents=True, exist_ok=True)
    if s != 72:                               # 72: grids without the units header (no grid set)
        comb = d / f"combined_{s:03d}.hdf5"
        if not comb.exists():
            with h5py.File(comb, "w") as f:
                h = f.create_group("Header").attrs
                h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = BOX_H / H, ZOF[s], H, 1
                h["NumPart_ThisFile"], h["MassTable"] = np.array([0, NG ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
    g = lambda: ndimage.gaussian_filter(rng.standard_normal((NG, NG, NG)), 1.5, mode="wrap")
    rho = lambda: np.exp(1.4 * g() / g().std()) * 3.7
    if s == 99:
        rho().astype(np.float32).tofile(d / "ps_output.a_den")
        rho().astype(np.float32).tofile(d / "ps_caustic.a_den")
        rho().astype(np.float32).tofile(d / "ps_caustic.den")
        rho().astype(np.float32).tofile(d / "output.a_den")
    elif s == 84:
        rho().astype(np.float64).tofile(d / "ps_output.a_den")          # a DOUBLE=1 run
    elif s == 50:
        rho().astype(np.float32)[:-1].tofile(d / "ps_output.a_den")     # damaged: no n^3 grid
    elif s == 72:
        rho().astype(np.float32).tofile(d / "ps_output.a_den")


def make_sim():
    rng = np.random.default_rng(17)
    roots = build_trees(rng)
    rows = depth_first(roots)
    cats = assign_catalogues(rows, rng)
    SIM.mkdir()
    write_trees(rows, SIM / "Merger Trees")
    for s in GROUPCATS:
        groups, flat = cats[s]
        xyz = write_groupcat(SIM, s, groups, flat, rng, merged=(s == 84))
        kind = {99: "f32", 91: "merged", 84: "f64", 67: "f32", 50: "truncated"}.get(s)
        if kind:
            write_snapshot(SIM, s, xyz, kind, rng)
        for n in flat:                        # (the truncated snapshot ends before the last chunk)
            n.there = bool(kind) and (kind != "truncated" or n.end <= len(xyz) // 2 + 7 or not len(n.points))
    for s in (99, 84, 72, 50):
        write_grids(SIM, s, rng)
    (SIM / "snapdir_067").mkdir(exist_ok=True)
    # the same simulation with the merged trees (h-free floats, no LastProgenitorID)
    shutil.copytree(SIM, SIM2, ignore=shutil.ignore_patterns("Merger Trees"))
    write_trees(rows, SIM2 / "postprocessing" / "trees" / "SubLink", combined=True)
    return rows


ROWS = make_sim()


def lamina(*args, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    p = subprocess.run([str(LAMINA), "halos", *map(str, args)], capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina halos failed ({p.returncode}): {p.stderr.strip()[-1500:]}"
    return p


def read_table(path):
    from dtfelib import lamina as LM
    return LM.read_table(path)


def ends_at(node):
    """A halo and its main progenitors, back in time."""
    out = [node]
    while out[-1].children:
        out.append(out[-1].children[0])
    return out


def cosine(v, w):
    n = np.linalg.norm(v) * np.linalg.norm(w)
    return abs(v @ w) / n if n > 0 else np.nan


def shape(points, centre):
    """b/a, c/a, the triaxiality and the major axis of the particles' second moments about the centre."""
    d = points - centre
    d -= BOX_H * np.rint(d / BOX_H)
    lam, axes = np.linalg.eigh(d.T @ d / len(d))
    c, b, a = np.sqrt(lam)
    return b / a, c / a, (a * a - b * b) / (a * a - c * c), axes[:, 2]


def density_at(snap, pos, name):
    """The grid's density over its mean between the cells around a position."""
    from scipy import ndimage
    path = SIM / f"snapdir_{snap:03d}" / name
    rho = np.fromfile(path, np.float64 if path.stat().st_size == 8 * NG ** 3 else np.float32).reshape((NG,) * 3).astype(float)
    return ndimage.map_coordinates(rho / rho.mean(), np.reshape(pos / BOX_H * NG - 0.5, (3, 1)) % NG, order=1, mode="grid-wrap")[0]


def compare(t, snap=99, top=5, subhalos=None, min_ratio=0.1, most=2_000_000, grid="ps_output.a_den", label=""):
    """The table is that of the haloes as they were made; positions, masses and particles as single precision keeps them."""
    here = {n.sf: n for n in ROWS if n.snap == snap}
    chosen = subhalos or [n.sf for n in sorted((n for n in here.values() if n.central), key=lambda n: -n.mass)[:top]]
    want = dict.fromkeys(s for s in chosen if s in here)
    assert t["asked"].tolist() == list(chosen) and t["not_tracked"].tolist() == [s for s in chosen if s not in here], (label, t["asked"], t["not_tracked"])
    assert int(t["@n_halos"]) == len(want) and np.isclose(t["@hubble"], H) and np.isclose(t["@box_ckpc_h"], BOX_H, rtol=1e-12), (label, t["@n_halos"])
    z = redshifts({s: ZOF[s] for s in GROUPCATS})
    grids = [s for s in (99, 84) if (SIM / f"snapdir_{s:03d}" / grid).is_file()] if grid else []
    counts = np.zeros(3, int)

    def near(q, got, wanted, tol):
        assert np.allclose(got, wanted, rtol=tol, atol=tol, equal_nan=True), (label, w, q, got, wanted)
    for w, sf in enumerate(want):
        pre, branch = f"halo{w}_", ends_at(here[sf])
        assert int(t[f"@{pre}subfind0"]) == sf, (label, w, sf)
        for q, wanted in (("snap", [n.snap for n in branch]), ("subfind_id", [n.sf for n in branch]), ("central", [n.central for n in branch])):
            assert t[pre + q].tolist() == wanted, (label, sf, q)
        near("redshift", t[pre + "redshift"], [z.get(n.snap, np.nan) for n in branch], 1e-12)
        near("pos_ckpc_h", t[pre + "pos_ckpc_h"], [n.pos for n in branch], 1e-6)
        near("mass_msun", t[pre + "mass_msun"] / 1e10, [n.mass / H for n in branch], 2e-7)
        near("r_half_ckpc", t[pre + "r_half_ckpc"], [n.r_half / H for n in branch], 2e-7)
        near("r200c_ckpc", t[pre + "r200c_ckpc"], [n.r200c / H if n.central else np.nan for n in branch], 2e-7)
        near("spin_cos", t[pre + "spin_cos"], [cosine(n.spin, branch[0].spin) for n in branch], 2e-6)
        seen = [n.points[::len(n.points) // most + 1 if len(n.points) > most else 1] if n.there else n.points[:0] for n in branch]
        shapes = [shape(x, n.pos) if len(x) >= 50 else (np.nan,) * 4 for x, n in zip(seen, branch)]
        for k, q in enumerate(("b_over_a", "c_over_a", "triaxiality")):
            near(q, t[pre + q], [s[k] for s in shapes], 1e-3 if k == 2 else 1e-4)
        near("major_axis_cos", t[pre + "major_axis_cos"], [cosine(s[3], shapes[0][3]) if np.ndim(s[3]) and np.ndim(shapes[0][3]) else np.nan for s in shapes], 1e-3)
        assert t[pre + "shape_missing"].astype(bool).tolist() == [not n.there for n in branch], (label, sf, "shape_missing")
        # a merger: another progenitor of the branch, its largest mass over the halo's at that time
        main_mass = {n.snap: n.mass for n in branch}
        mergers = []
        for n in branch:
            for other in n.children[1:]:
                peak = max(ends_at(other), key=lambda m: m.mass)
                mergers.append((n.snap, other.sf, peak.mass, main_mass.get(peak.snap, n.children[0].mass)))
        mergers = [m for m in mergers if m[2] / m[3] >= min_ratio]
        assert t[pre + "merger_snap"].tolist() == [m[0] for m in mergers] and t[pre + "merger_sec_subfind"].tolist() == [m[1] for m in mergers], (label, sf)
        near("mergers", np.stack([t[pre + "merger_" + q] for q in ("sec_mass", "main_mass", "ratio", "redshift")], 1).reshape(-1, 4),
             np.reshape([[a, b, a / b, z.get(s, np.nan)] for s, _, a, b in mergers], (-1, 4)), 3e-7)
        assert (pre + "env_density" in t) == bool(grid), (label, sf)
        if grid:
            near("env_density", t[pre + "env_density"], [density_at(n.snap, n.pos, grid) if n.snap in grids else np.nan for n in branch], 2e-5)
        counts += [sum(np.ndim(s[3]) for s in shapes), len(mergers), sum(n.snap in grids for n in branch)]
    if grid:
        met = {s for w in range(len(want)) for s in t[f"halo{w}_snap"].tolist()}
        assert t["env_sampled_snaps"].tolist() == sorted(met & set(grids), reverse=True), (label, t["env_sampled_snaps"])
        assert t["env_skipped_snaps"].tolist() == sorted(met - set(grids), reverse=True), (label, t["env_skipped_snaps"])
    return counts


def t_default():
    out = TMP / "default.h5"
    p = lamina("--sim", SIMNAME, "--data-root", TMP, "--n-halos", "8", "-o", out)
    t = read_table(out)
    answers.table("the eight most massive", out)
    n_shapes, n_merge, env_ok = compare(t, top=8, label="default")
    assert n_shapes >= 10 and n_merge >= 5 and env_ok >= 8, (n_shapes, n_merge, env_ok)
    r200 = [t[f"halo{w}_r200c_ckpc"] for w in range(8)]
    assert any(np.isfinite(r).any() and np.isnan(r).any() for r in r200)
    assert "particle shapes at" in p.stderr and "merger(s) >= 1:10" in p.stderr and "environment sampled at" in p.stderr
    # every kind of snapshot was met: float32 and float64 density grids sampled, a damaged grid and grids without the
    # units header skipped, folders without grids skipped
    assert {99, 84} <= set(t["env_sampled_snaps"].tolist()) and {72, 50, 67} <= set(t["env_skipped_snaps"].tolist()), t["env_skipped_snaps"]
    print(f"    8 halos: {n_shapes} shapes, {n_merge} mergers, {env_ok} environment samples")


def t_options():
    out = TMP / "opts.h5"
    # --subhalos: one not in the trees (no such SubfindID), one twice; mergers >= 1:3; every 3rd particle and more
    roots = [n for n in ROWS if n.desc is None and n.snap == 99]
    asked = [int(roots[3].sf), int(roots[11].sf), int(roots[0].sf)]     # 3 and 11 straddle the box edge
    subs = asked + [9999, asked[0]]
    lamina("--sim", SIMNAME, "--data-root", TMP, "--subhalos", *subs, "--min-ratio", "0.3", "--max-particles", "200",
           "--no-environment", "-o", out)
    t = read_table(out)
    compare(t, subhalos=subs, min_ratio=0.3, most=200, grid=None, label="options")
    assert t["not_tracked"].tolist() == [9999] and all(np.isfinite(t[f"halo{w}_b_over_a"][0]) for w in range(2)), t["halo0_b_over_a"]
    answers.table("--subhalos, --min-ratio, --max-particles, --no-environment", out)
    # another grid set, unaveraged; the DTFE grids
    for extra, grid in ((["--prefix", "ps_caustic", "--raw"], "ps_caustic.den"), (["--prefix", "ps_caustic"], "ps_caustic.a_den"),
                        (["--estimator", "dtfe"], "output.a_den")):
        out = TMP / f"env_{'_'.join(extra).strip('-')}.h5"
        lamina("--sim", SIMNAME, "--data-root", TMP, "--n-halos", "5", "-o", out, *extra)
        compare(read_table(out), grid=grid, label=" ".join(extra))


def t_merged_trees():
    """The merged trees (h-free floats restored by divided_by_h: float64 sizes; no LastProgenitorID: the whole chunk)."""
    out = TMP / "merged.h5"
    lamina("--sim", SIM2NAME, "--data-root", TMP, "--n-halos", "6", "-o", out)
    t = read_table(out)
    compare(t, top=6, label="merged")
    answers.table("the merged trees", out)
    assert np.asarray(t["halo0_mass_msun"]).dtype == np.float64


def t_start_snapshot():
    """A start snapshot without a group catalogue (78): the header comes from the first snapshot file."""
    out = TMP / "start78.h5"
    lamina("--sim", SIMNAME, "--data-root", TMP, "--start-snap", "78", "--n-halos", "4", "-o", out)
    compare(read_table(out), snap=78, top=4, label="start 78")


def t_errors():
    p = lamina("--sim", "NOPE-Dark", "--data-root", TMP, "-o", TMP / "x.h5", check_rc=False)
    assert p.returncode == 1 and "found under" in p.stderr, p.stderr
    p = lamina("--sim", SIMNAME, "--data-root", TMP, "--start-snap", "12", "-o", TMP / "x.h5", check_rc=False)
    assert p.returncode == 1 and "no subhalos at snapshot 12" in p.stderr, p.stderr
    for bad in (["--estimator", "x"], ["--ps-gradient", "x"], []):
        p = lamina("--sim", SIMNAME, "--data-root", TMP, *bad, *([] if not bad else ["-o", TMP / "x.h5"]), check_rc=False)
        assert p.returncode == 2, (bad, p.returncode, p.stderr)
    assert not (TMP / "x.h5").exists()


KEPT = ("snap", "redshift", "subfind_id", "central", "mass_msun", "r_half_ckpc", "r200c_ckpc", "b_over_a", "c_over_a", "triaxiality",
        "major_axis_cos", "spin_cos", "pos_ckpc_h", "merger_ratio")


def t_script():
    """plot_halo_tracking.py draws lamina's table: four figures and one .npz per halo with the table's numbers."""
    import contextlib
    import io
    import importlib
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    import plot_halo_tracking as P
    importlib.reload(P)
    for extra, tag in (([], ""), (["--prefix", "ps_caustic", "--raw"], "_ps_caustic_raw"), (["--no-environment"], "")):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            P.main(["--sim", SIMNAME, "--data-root", str(TMP), "--start-snap", "99", "--n-halos", "3", *extra])
        outdir = P.FIGURE_ROOT / SIMNAME
        lamina("--sim", SIMNAME, "--data-root", TMP, "--n-halos", "3", "-o", TMP / "script.h5", *extra)
        t = read_table(TMP / "script.h5")
        assert int(t["@n_halos"]) == 3
        for w in range(3):
            sid, pre = int(t[f"@halo{w}_subfind0"]), f"halo{w}_"
            for name in ("mass", "radius", "shape", "orientation"):
                assert (outdir / f"subhalo{sid}_evolution{tag}_{name}.png").is_file(), (sorted(outdir.iterdir()), buf.getvalue())
            z = np.load(outdir / f"subhalo{sid}_branch{tag}.npz")
            kept = {**{k: k for k in KEPT}, "merger_x": "merger_redshift", **({} if "--no-environment" in extra else {"env_density": "env_density"})}
            assert sorted(z.files) == sorted([*kept, "max_particles"]) and int(z["max_particles"]) == 2_000_000, sorted(z.files)
            for k, name in kept.items():
                assert np.array_equal(z[k], t[pre + name], equal_nan=z[k].dtype.kind == "f") and z[k].shape == t[pre + name].shape, k
    print(f"    figures and branches in {outdir}")


def main():
    answers.check("the n most massive centrals: size, shape, orientation, spin, mergers and environment, every snapshot",
          t_default)
    answers.check("--subhalos (one not in the trees, one twice), --min-ratio, --max-particles, --no-environment; "
          "--prefix/--raw, --estimator dtfe", t_options)
    answers.check("the merged trees: h-free floats restored, no LastProgenitorID", t_merged_trees)
    check("a start snapshot without a group catalogue: the header from a snapshot file", t_start_snapshot)
    check("refusals: no trees, no subhalos at the snapshot, bad options", t_errors)
    check("plot_halo_tracking.py draws the table and keeps its .npz files", t_script)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
