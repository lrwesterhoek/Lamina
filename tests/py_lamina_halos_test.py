#!/usr/bin/env python3
"""Tests for ./lamina halos (src/analysis/tool_halos.cc, groupcat.cc, sublink.cc) against the halo tracker
plot_halo_tracking.py ran itself (tests/_halo_tracking_ref.py: its track_one, add_environment and main's selection,
header and mergers), on a synthetic simulation: SubLink trees written depth first (main branches that skip a snapshot,
secondary progenitors with branches of their own whose mass peaks in the past, centrals and satellites), as two chunks
with LastProgenitorID and as the merged file with h-free floats and without it; FoF/Subfind catalogues in chunks (one
without groups) and merged; group-ordered particles in raw chunks (float32 and float64, a missing last chunk, none at
all) and in a merged h-free snapshot; PS-DTFE and DTFE grids (float32 and float64, another grid set, an unaveraged one,
a velocity grid for the mean flow's V-web, a damaged grid, a folder without the units header):
  * every per-snapshot number of every tracked halo: size (float32 as numpy kept it), shape, orientation, spin,
    mergers, environment; the halos chosen (n-halos most massive centrals, or --subhalos with one not in the trees);
  * --min-ratio, --max-particles, --no-environment, --prefix/--raw, --ps-gradient stored, --estimator dtfe;
  * a start snapshot without a group catalogue (the header from a snapshot file); refusals;
  * plot_halo_tracking.py draws the table and keeps its .npz files as before.
Usage:  python3 tests/py_lamina_halos_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_halos_", paths=("python", "python/plot", "tests"), mpl_agg=True))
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
    for n in rows:                            # FoF centrals: the group's first subhalo
        pass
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
    web = lambda: rng.integers(0, 4, (NG, NG, NG)).astype(np.float32)
    if s == 99:
        rho().astype(np.float32).tofile(d / "ps_output.a_den")
        web().tofile(d / "ps_output.a_tweb")
        web().tofile(d / "ps_output.a_velVweb")
        np.stack([g() * 300 for _ in range(3)], axis=-1).astype(np.float32).tofile(d / "ps_output.a_vel")
        rho().astype(np.float32).tofile(d / "ps_caustic.a_den")
        rho().astype(np.float32).tofile(d / "ps_caustic.den")
        web().tofile(d / "ps_caustic.tweb")
        rho().astype(np.float32).tofile(d / "output.a_den")
        web().tofile(d / "output.a_tweb")
        web().tofile(d / "output.a_velVweb")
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


def reference(sim, **kw):
    import _halo_tracking_ref as R
    from dtfelib.cli import use_data_root
    from dtfelib import groupcat as gc
    gc._membership.cache_clear()
    gc.redshift_table.cache_clear()
    use_data_root(TMP)
    try:
        return R.run(sim, **kw)
    finally:
        use_data_root(None)


EXACT = ("snap", "redshift", "subfind_id", "mass_msun", "r_half_ckpc", "r200c_ckpc", "pos_ckpc_h")
CLOSE = ("b_over_a", "c_over_a", "triaxiality", "major_axis_cos")


def compare(t, ref, environment=True, label=""):
    tracks, hubble, box, sampled, skipped, lost, subs = ref
    assert int(t["@n_halos"]) == len(tracks), (label, t["@n_halos"], list(tracks))
    assert [int(x) for x in t["asked"]] == [int(x) for x in subs], (label, t["asked"], subs)
    assert sorted(int(x) for x in t["not_tracked"]) == sorted(lost), (label, t["not_tracked"], lost)
    assert t["@hubble"] == hubble and t["@box_ckpc_h"] == box, (label, t["@hubble"], hubble, t["@box_ckpc_h"], box)
    n_shapes = n_merge = 0
    for w, (sid, r) in enumerate(tracks.items()):
        pre = f"halo{w}_"
        assert int(t[f"@{pre}subfind0"]) == sid, (label, w, sid)
        for q in EXACT:
            a, b = np.asarray(t[pre + q]), np.asarray(r[q])
            assert a.dtype == b.dtype or q in ("snap", "subfind_id"), (label, q, a.dtype, b.dtype)
            assert np.array_equal(a, b, equal_nan=True), (label, sid, q, a, b)
        assert np.array_equal(np.asarray(t[pre + "central"]).astype(bool), r["central"]), (label, sid, "central")
        for q in CLOSE:
            a, b = np.asarray(t[pre + q]), np.asarray(r[q])
            assert np.array_equal(np.isnan(a), np.isnan(b)), (label, sid, q, a, b)
            assert np.allclose(a, b, rtol=1e-11, atol=1e-12, equal_nan=True), (label, sid, q, np.nanmax(np.abs(a - b)))
        a, b = np.asarray(t[pre + "spin_cos"]), r["spin_cos"]
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a, b, rtol=0, atol=2e-6, equal_nan=True), \
            (label, sid, "spin_cos", a, b)
        n_shapes += int(np.isfinite(r["b_over_a"]).sum())
        shape_missing = [int(s) for s, m in zip(t[pre + "snap"], t[pre + "shape_missing"]) if m]
        assert sorted(set(shape_missing)) == r["_missing"], (label, sid, shape_missing, r["_missing"])
        ev = r["_merger_events"]
        assert np.array_equal(t[pre + "merger_snap"], ev["snap"].astype(np.int64)), (label, sid, "merger_snap")
        for q, k in (("merger_ratio", "ratio"), ("merger_sec_mass", "sec_mass"), ("merger_main_mass", "main_mass")):
            assert np.array_equal(t[pre + q], np.asarray(ev[k], dtype=np.float64)), (label, sid, q)
        assert np.array_equal(t[pre + "merger_sec_subfind"], ev["sec_subfind"].astype(np.int64)), (label, sid)
        use_z = np.isfinite(r["redshift"]).any()
        x = np.asarray(t[pre + "merger_redshift"]) if use_z else np.asarray(t[pre + "merger_snap"], float)
        assert np.array_equal(x, r["merger_x"], equal_nan=True), (label, sid, "merger_x")
        n_merge += len(ev["snap"])
        if environment:
            for q in ("env_density", "env_tweb", "env_vweb"):
                assert np.array_equal(t[pre + q], r[q], equal_nan=True), (label, sid, q, t[pre + q], r[q])
        else:
            assert pre + "env_density" not in t
    if environment:
        assert [int(s) for s in t["env_sampled_snaps"]] == sampled, (label, t["env_sampled_snaps"], sampled)
        assert [int(s) for s in t["env_skipped_snaps"]] == skipped, (label, t["env_skipped_snaps"], skipped)
    return n_shapes, n_merge


def t_default():
    out = TMP / "default.h5"
    p = lamina("--sim", SIMNAME, "--data-root", TMP, "--n-halos", "8", "-o", out)
    t = read_table(out)
    ref = reference(SIMNAME, top=8)
    n_shapes, n_merge = compare(t, ref, label="default")
    assert n_shapes >= 10 and n_merge >= 5, (n_shapes, n_merge)
    tracks = ref[0]
    env_ok = sum(int(np.isfinite(r["env_density"]).sum()) for r in tracks.values())
    vweb = sum(int(np.isfinite(r["env_vweb"]).sum()) for r in tracks.values())
    assert env_ok >= 8 and vweb >= 8, (env_ok, vweb)
    assert any(np.isfinite(r["r200c_ckpc"]).any() and np.isnan(r["r200c_ckpc"]).any() for r in tracks.values())
    assert any(len(r["_missing"]) for r in tracks.values())
    assert "particle shapes at" in p.stderr and "merger(s) >= 1:10" in p.stderr and "environment sampled at" in p.stderr
    # every kind of snapshot was met: float32 and float64 density grids sampled, a damaged grid and grids without the
    # units header skipped, folders without grids skipped
    assert {99, 84} <= set(ref[3]) and {72, 50, 67} <= set(ref[4]), (ref[3], ref[4])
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
    import _halo_tracking_ref as R
    ref = reference(SIMNAME, subhalos=subs, min_ratio=0.3, environment=False, max_particles=200)
    assert ref[5] == [9999], ref[5]
    edge = [ref[0][s] for s in asked[:2]]
    assert all(np.isfinite(r["b_over_a"][0]) for r in edge), [r["b_over_a"] for r in edge]
    # the script tracked a SubfindID asked twice once (its dict)
    compare(t, ref, environment=False, label="options")
    # another grid set, unaveraged; the stored PS V-web; the DTFE grids
    for extra, kw in ((["--prefix", "ps_caustic", "--raw"], dict(prefix="ps_caustic", raw=True)),
                      (["--prefix", "ps_caustic"], dict(prefix="ps_caustic")),
                      (["--ps-gradient", "stored"], dict(mean_field=False)),
                      (["--estimator", "dtfe"], dict(method="dtfe"))):
        out = TMP / f"env_{'_'.join(extra).strip('-')}.h5"
        lamina("--sim", SIMNAME, "--data-root", TMP, "--n-halos", "5", "-o", out, *extra)
        compare(read_table(out), reference(SIMNAME, top=5, **kw), label=" ".join(extra))


def t_merged_trees():
    """The merged trees (h-free floats restored by divided_by_h: float64 sizes; no LastProgenitorID: the whole chunk)."""
    out = TMP / "merged.h5"
    lamina("--sim", SIM2NAME, "--data-root", TMP, "--n-halos", "6", "-o", out)
    t = read_table(out)
    compare(t, reference(SIM2NAME, top=6), label="merged")
    assert np.asarray(t["halo0_mass_msun"]).dtype == np.float64


def t_start_snapshot():
    """A start snapshot without a group catalogue (78): the header comes from the first snapshot file."""
    out = TMP / "start78.h5"
    lamina("--sim", SIMNAME, "--data-root", TMP, "--start-snap", "78", "--n-halos", "4", "-o", out)
    compare(read_table(out), reference(SIMNAME, snap=78, top=4), label="start 78")


def t_errors():
    p = lamina("--sim", "NOPE-Dark", "--data-root", TMP, "-o", TMP / "x.h5", check_rc=False)
    assert p.returncode == 1 and "found under" in p.stderr, p.stderr
    p = lamina("--sim", SIMNAME, "--data-root", TMP, "--start-snap", "12", "-o", TMP / "x.h5", check_rc=False)
    assert p.returncode == 1 and "no subhalos at snapshot 12" in p.stderr, p.stderr
    for bad in (["--estimator", "x"], ["--ps-gradient", "x"], []):
        p = lamina("--sim", SIMNAME, "--data-root", TMP, *bad, *([] if not bad else ["-o", TMP / "x.h5"]), check_rc=False)
        assert p.returncode == 2, (bad, p.returncode, p.stderr)
    assert not (TMP / "x.h5").exists()


def t_script():
    """plot_halo_tracking.py draws lamina's table: one figure and one .npz per halo, the .npz holding what the script
    kept before (its arrays and dtypes)."""
    import contextlib
    import io
    import importlib
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    import plot_halo_tracking as P
    importlib.reload(P)
    for extra, tag, kw in (([], "", {}), (["--prefix", "ps_caustic", "--raw"], "_ps_caustic_raw",
                                           dict(prefix="ps_caustic", raw=True)),
                           (["--no-environment"], "", dict(environment=False))):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            P.main(["--sim", SIMNAME, "--data-root", str(TMP), "--start-snap", "99", "--n-halos", "3", *extra])
        outdir = P.FIGURE_ROOT / SIMNAME
        ref = reference(SIMNAME, top=3, **kw)[0]
        for sid, r in ref.items():
            assert (outdir / f"subhalo{sid}_evolution{tag}.png").is_file(), (sorted(outdir.iterdir()), buf.getvalue())
            z = np.load(outdir / f"subhalo{sid}_branch{tag}.npz")
            want = [k for k, v in r.items() if isinstance(v, np.ndarray) and not k.startswith("_")]
            assert sorted(z.files) == sorted(want), (sorted(z.files), sorted(want))
            for k in want:
                assert z[k].dtype == r[k].dtype and z[k].shape == r[k].shape, (k, z[k].dtype, r[k].dtype)
                if k not in ("b_over_a", "c_over_a", "triaxiality", "major_axis_cos", "spin_cos"):
                    assert np.array_equal(z[k], r[k], equal_nan=True), k
        assert "Done." in buf.getvalue()
    print(f"    figures and branches in {outdir}")


def main():
    print("lamina halos: halo tracking against plot_halo_tracking's tracker")
    check("the n most massive centrals: size, shape, orientation, spin, mergers and environment, every snapshot",
          t_default)
    check("--subhalos (one not in the trees, one twice), --min-ratio, --max-particles, --no-environment; "
          "--prefix/--raw, --ps-gradient stored, --estimator dtfe", t_options)
    check("the merged trees: h-free floats restored, no LastProgenitorID", t_merged_trees)
    check("a start snapshot without a group catalogue: the header from a snapshot file", t_start_snapshot)
    check("refusals: no trees, no subhalos at the snapshot, bad options", t_errors)
    check("plot_halo_tracking.py draws the table and keeps its .npz files as before", t_script)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
