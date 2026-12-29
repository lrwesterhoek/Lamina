#!/usr/bin/env python3
"""Tests for ./lamina track (src/analysis/tools/tool_track.cc, src/analysis/halos/sublink.cc) on a synthetic simulation: four snapshot
folders (lognormal densities that drift a little, merged particle files), SubLink merger trees (tracer subhalos drifting back
along main branches that thin out and skip snapshots, secondary progenitors, trees that end early) as two chunks and as the
merged file with h-free floats, and a group catalogue header. Against the same steps in NumPy and stored numbers (_answers.py):
  * --link trees: the tracer pool (--min-mass), the selected tracers, their branches, the walked centre, the matches and every
    tracked quantity; skipped voids (--min-tracers) keep their k;
  * --link particles: the main progenitors of 'lamina fate's links, plain and --exclusive;
  * both links track the same voids: the deepest of the distinct, deep, well-resolved voids with an R_v;
  * the redshift table, the box in ckpc/h, the bands;
  * refusals; plot_void_tracking.py draws the table (both links) and keeps its .npz files.
Usage:  python3 tests/py_lamina_track_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from _answers import Answers, shapes
from _harness import REPO, Skip, check, setup, summary
from _plain_sums import redshifts
from _plain_trees import Trees

TMP = Path(setup("lamina_track_", paths=("python", "python/plot"), mpl_agg=True))
answers = Answers("py_lamina_track_test", TMP)
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
os.environ["LAMINA_FIGURES_ROOT"] = str(TMP / "figures")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, BOX, H = 48, 48.0, 0.6774
SIGMA = 2.0                                   # Mpc = cells
SNAPS = (33, 50, 67, 84)
ZS = (2.0, 1.0, 0.5, 0.2)
NP = 24                                       # NP^3 particles
SIMNAME = "SYN-1"
SIM = TMP / SIMNAME
CACHE = TMP / "links"
SHAPES = {**shapes("band_e", "band_p", *(f"track*_{k}" for k in ("a", "b", "c", "e", "p", "ell", "prol"))), "track*_axis_cos": (3e-3, 1e-2)}
BOX_H = BOX * 1000.0 * H                      # ckpc/h


def snapdir(s):
    return SIM / f"snapdir_{s:03d}"


def make_snapshots():
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(21)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    q = rng.random((NP ** 3, 3))
    ids = rng.permutation(np.arange(7, 7 + NP ** 3, dtype=np.uint64) * 5)
    disp = np.zeros_like(q)
    for j, (s, z) in enumerate(zip(SNAPS, ZS)):
        d = snapdir(s)
        d.mkdir(parents=True)
        drift = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
        field = g + 0.15 * j * drift / drift.std() * g.std()
        rho = np.exp(1.6 * field / field.std())
        (rho / rho.mean()).astype(np.float32).tofile(d / "ps_output.a_den")
        disp += rng.normal(scale=0.008 * (1 + j), size=q.shape)
        jump = rng.random(q.shape[0]) < 0.05 * j
        disp[jump] += rng.random((int(jump.sum()), 3))
        x = np.mod(q + disp, 1.0)
        order = rng.permutation(q.shape[0])
        with h5py.File(d / f"combined_{s:03d}.hdf5", "w") as f:
            h = f.create_group("Header")
            h.attrs["BoxSize"] = BOX * 1000.0
            h.attrs["Redshift"] = z
            h.attrs["HubbleParam"] = H
            h.attrs["HFreeUnits"] = 1
            h.attrs["NumPart_ThisFile"] = np.array([0, NP ** 3, 0, 0, 0, 0], dtype=np.int64)
            h.attrs["MassTable"] = np.array([0, BOX ** 3 / NP ** 3 * 10.0, 0, 0, 0, 0])
            f["PartType1/Coordinates"] = (x[order] * BOX * 1000.0).astype(np.float32)
            f["PartType1/ParticleIDs"] = ids[order]
    # a group catalogue whose header is an anchor of the redshift table (a little off the snapshot's own), and one
    # without Time (no anchor, as groupcat.header raises)
    gd = SIM / "groups_050"
    gd.mkdir()
    with h5py.File(gd / "fof_subhalo_tab_050.0.hdf5", "w") as f:
        h = f.create_group("Header")
        for k, v in (("Redshift", 0.997), ("BoxSize", BOX_H), ("HubbleParam", H), ("Time", 1 / 1.997)):
            h.attrs[k] = v
    gd = SIM / "groups_067"
    gd.mkdir()
    with h5py.File(gd / "fof_subhalo_tab_067.0.hdf5", "w") as f:
        h = f.create_group("Header")
        for k, v in (("Redshift", 0.4), ("BoxSize", BOX_H), ("HubbleParam", H)):
            h.attrs[k] = v


TREE_SNAPS = list(range(84, 3, -4)) + [67, 50, 33]
TREE_SNAPS = sorted(set(TREE_SNAPS), reverse=True)
N_SUB = 900
DRIFT = np.array([45.0, -20.0, 12.0])        # ckpc/h per snapshot number


def make_trees(dirname="Merger Trees", combined=False, folder=None):
    """SubLink trees, depth first: each tree's root (a subhalo at snapshot 84, or an earlier snapshot for one that
    ends early), its main branch, then the secondary progenitors (the deepest attachment first)."""
    import h5py
    rng = np.random.default_rng(5)
    pos84 = rng.random((N_SUB, 3)) * BOX_H
    mass84 = np.exp(rng.normal(0.0, 1.5, N_SUB)).astype(np.float32)
    sf84 = rng.permutation(N_SUB)
    cols = {k: [] for k in ("SubhaloID", "SubhaloIDRaw", "SnapNum", "SubfindID", "SubhaloPos", "SubhaloMass",
                            "FirstProgenitorID", "DescendantID")}
    next_sf = {s: N_SUB for s in TREE_SNAPS}
    next_id = [1000]
    chunk_of_tree = []

    def add_tree(root_snap, root_pos, root_mass, root_sf, chain_len, skip, secondaries):
        snaps = [s for s in TREE_SNAPS if s <= root_snap][:chain_len]
        if skip and len(snaps) > 4:
            del snaps[2]                                     # the branch skips a snapshot
        rows = []
        for d, s in enumerate(snaps):
            noise = rng.normal(scale=25.0, size=3) if d else 0.0
            p = np.mod(root_pos - DRIFT * (root_snap - s) + noise, BOX_H)
            if d == 0:
                sf = root_sf
            else:
                sf = next_sf[s]
                next_sf[s] += 1
            rows.append(dict(snap=s, pos=p, mass=root_mass * (0.97 ** d), sf=sf, desc=d - 1, fprog=d + 1))
        rows[-1]["fprog"] = None
        for d in sorted(secondaries, reverse=True):          # deepest attachment first
            if d + 1 >= len(rows):
                continue
            s = rows[d + 1]["snap"]
            sf = next_sf[s]
            next_sf[s] += 1
            rows.append(dict(snap=s, pos=np.mod(rows[d]["pos"] + rng.normal(scale=300.0, size=3), BOX_H),
                             mass=rows[d]["mass"] * 0.1, sf=sf, desc=d, fprog=None))
        base = next_id[0]
        next_id[0] += len(rows) + 3
        for r in rows:
            cols["SubhaloID"].append(base + len(cols["SubhaloID"]) - start[0])
        for i, r in enumerate(rows):
            cols["SubhaloIDRaw"].append(r["snap"] * 10 ** 12 + r["sf"])
            cols["SnapNum"].append(r["snap"])
            cols["SubfindID"].append(r["sf"])
            cols["SubhaloPos"].append(r["pos"])
            cols["SubhaloMass"].append(r["mass"])
            cols["FirstProgenitorID"].append(-1 if r["fprog"] is None else base + r["fprog"])
            cols["DescendantID"].append(-1 if r["desc"] < 0 else base + r["desc"])
        start[0] += len(rows)

    start = [0]
    for i in range(N_SUB):
        chain = int(rng.integers(3, len(TREE_SNAPS) + 1))
        sec = [int(x) for x in rng.choice(np.arange(chain), size=min(chain, int(rng.integers(0, 3))), replace=False)]
        add_tree(84, pos84[i], mass84[i], int(sf84[i]), chain, bool(rng.random() < 0.3), sec)
        chunk_of_tree.append(start[0])
    for i in range(60):                                      # trees that end before snapshot 84
        s0 = int(rng.choice([67, 50]))
        sf = next_sf[s0]
        next_sf[s0] += 1
        add_tree(s0, rng.random(3) * BOX_H, np.float32(1.0), sf, int(rng.integers(2, 6)), False, [])
        chunk_of_tree.append(start[0])
    n = len(cols["SubhaloID"])
    arr = {k: np.array(v) for k, v in cols.items()}
    arr["SubhaloPos"] = arr["SubhaloPos"].astype(np.float32).reshape(n, 3)
    arr["SubhaloMass"] = arr["SubhaloMass"].astype(np.float32)
    arr["SnapNum"] = arr["SnapNum"].astype(np.int16)
    arr["SubfindID"] = arr["SubfindID"].astype(np.int32)
    for k in ("SubhaloID", "SubhaloIDRaw", "FirstProgenitorID", "DescendantID"):
        arr[k] = arr[k].astype(np.int64)
    out = Path(folder) if folder else SIM / dirname
    out.mkdir(parents=True, exist_ok=True)
    if combined:
        with h5py.File(out / "combined_tree_extended.hdf5", "w") as f:
            for k, v in arr.items():
                if k in ("SubhaloPos", "SubhaloMass"):
                    f[k] = (v.astype(np.float64) / H).astype(np.float32)
                    f[k].attrs["divided_by_h"] = H
                else:
                    f[k] = v
        return out
    cut = chunk_of_tree[len(chunk_of_tree) // 2]             # whole trees in each chunk
    for c, sl in enumerate((slice(0, cut), slice(cut, n))):
        with h5py.File(out / f"tree_extended.{c}.hdf5", "w") as f:
            for k, v in arr.items():
                f[k] = v[sl]
    return out


make_snapshots()
make_trees()
COMBINED = make_trees(combined=True, folder=TMP / "combined_trees")


def footprint():
    from dtfelib import config
    return config.footprint_for(SIGMA / (BOX / N))


def lamina(*args, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    p = subprocess.run([str(LAMINA), "track", *map(str, args)], capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina track failed ({p.returncode}): {p.stderr.strip()[-1500:]}"
    return p


def run(out, *extra, snaps=SNAPS, check_rc=True):
    return lamina(*[snapdir(s) for s in snaps], "--estimator", "ps", "-o", out, "--smooth-mpc", repr(SIGMA),
                  "--footprint", footprint(), "--link-cache", CACHE, *extra, check_rc=check_rc)


def read_table(path):
    from dtfelib import lamina as LM
    return LM.read_table(path)


def catalogues(t):
    from dtfelib import lamina as LM
    files = [x.decode() if isinstance(x, bytes) else str(x) for x in t["catalogue_files"]]
    return {int(s): LM.read_catalogue(p) for s, p in zip(t["catalogue_snaps"], files)}


def picked(cat, n_voids):
    """The deepest of the resolved, distinct voids with an R_v that are deep."""
    rows = np.flatnonzero(cat["well_resolved"] & cat["distinct"] & cat["deep"] & np.isfinite(cat["r_v_cells"]))
    return rows[np.argsort(cat["delta_values"][rows], kind="stable")][:n_voids]


def measured(cat, j, axis0):
    """A void's numbers from its row: the semi-axes 2 cell / sqrt|lambda| of --python, whether or not the gate takes them."""
    lam = np.abs(cat["eigenvalues"][j].astype(float)) + 1e-12
    order = np.argsort(lam)
    a, b, c = 2 * float(cat["cell_mpc"]) / np.sqrt(lam[order])
    axis = cat["eigenvectors"][j][:, order[0]].astype(float)
    return {"r_v": cat["r_v_cells"][j] * float(cat["cell_mpc"]), "r_eff": (a * b * c) ** (1 / 3), "e": cat["bbks_params"][j][0], "p": cat["bbks_params"][j][1],
            "ell": 1 - c / a, "prol": (a * a - b * b) / (a * a - c * c), "delta_min": cat["delta_values"][j], "a": a, "b": b, "c": c,
            "axis_cos": abs(axis @ axis0) / np.sqrt((axis @ axis) * (axis0 @ axis0)), "well_resolved": cat["well_resolved"][j]}


def distances(at, centre):
    """From a centre, in units of the periodic box."""
    d = at - centre
    return np.sqrt(((d - np.rint(d)) ** 2).sum(axis=-1))


def by_trees(t, trees, n_voids=5, sel=1.5, match=0.75, min_mass=0.0, most=200, least=3):
    """The tracks as lamina's text has them: the tracers of a void are the subhaloes within 'sel' of its largest semi-axis, the nearest
    first; its centre moves back in time by the median step of those at both snapshots, until fewer than 'least' are left; at every
    snapshot with a catalogue it is the void nearest to that centre, within 'match' R_eff."""
    cats = catalogues(t)
    last = max(cats)
    at = np.mod(trees["SubhaloPos"].astype(float) / BOX_H, 1.0)
    pool = trees.at(last)
    pool = pool[trees["SubhaloMass"][pool] >= min_mass]
    out = []
    for k, i in enumerate(picked(cats[last], n_voids)):
        centre, axes = (cats[last]["coords"][i] + 0.5) / N, cats[last]["semi_axes"][i].astype(float)
        r_eff, axis0 = np.prod(axes) ** (1 / 3), cats[last]["orientations"][i][:, 0].astype(float)
        d = distances(at[pool], centre)
        near = pool[np.argsort(d)][:np.count_nonzero(d <= sel * axes[0] / BOX)][:most]
        if len(near) < least:
            continue
        branches = [dict(zip(trees["SnapNum"][rows].tolist(), at[rows])) for rows in map(trees.branch, near)]
        centres, here = {last: centre}, last
        for s in sorted({s for b in branches for s in b if s < last}, reverse=True):
            steps = np.array([b[s] - b[here] for b in branches if s in b and here in b])
            if len(steps) < least:
                break
            centres[s] = np.mod(centres[here] + np.median(steps - np.rint(steps), axis=0), 1.0)
            here = s
        track = {}
        for s in sorted({*cats, *centres}, reverse=True):
            track[s] = {"n_tracers": sum(s in b for b in branches) if s in centres else 0, "tree_identity": s >= here}
            if s in cats:
                d = distances((cats[s]["coords"] + 0.5) / N, centres.get(s, centres[here]))
                if d.min() <= match * r_eff / BOX:
                    track[s].update(measured(cats[s], d.argmin(), axis0), match_dist_mpc=d.min() * BOX)
        out.append((k, i, r_eff, track))
    return out, len(pool)


def by_particles(f, t, n_voids=5):
    """... and of the links of 'lamina fate's table f: at each earlier snapshot the void that gave it the most of its particles."""
    cats, snaps = catalogues(t), f["snaps"].tolist()
    out = []
    for k, i in enumerate(picked(cats[snaps[-1]], n_voids)):
        cat0 = cats[snaps[-1]]
        axis0 = cat0["orientations"][i][:, 0].astype(float)
        track = {s: {"n_tracers": 0, "tree_identity": False, "catalog_row": -1} for s in snaps[::-1]}
        q = np.flatnonzero(f[f"snap{len(snaps) - 1}_rows"] == i)[0]
        for step in range(len(snaps) - 1, -1, -1):
            s, j = snaps[step], f[f"snap{step}_rows"][q]
            track[s].update(measured(cats[s], j, axis0), tree_identity=True, catalog_row=j)
            pre = f"int{step - 1}_link_"
            mine = np.flatnonzero(f[pre + "desc"] == q) if step else []
            if not len(mine):
                break
            best = mine[f[pre + "count"][mine].argmax()]
            track[snaps[step - 1]]["link_frac"] = f[pre + "count"][best] / f[pre + "n_desc_members"][q]
            q = f[pre + "prog"][best]
        out.append((k, i, np.prod(cat0["semi_axes"][i].astype(float)) ** (1 / 3), track))
    return out


def compare(t, want, *more):
    """The tracks of the table are those of by_trees or by_particles."""
    z = redshifts({33: 2.0, 50: 0.997, 67: 0.5, 84: 0.2})
    cats = catalogues(t)
    assert int(t["@n_tracks"]) == len(want), (int(t["@n_tracks"]), len(want))
    for w, (k, i, r_eff, track) in enumerate(want):
        pre = f"track{w}_"
        assert (int(t[f"@{pre}k"]), int(t[f"@{pre}catalog_index0"])) == (k, i), (w, k, i)
        assert t[pre + "snap"].tolist() == list(track), (w, t[pre + "snap"], list(track))
        assert np.isclose(t[f"@{pre}r_eff0"], r_eff, rtol=3e-7) and np.allclose(t[pre + "center0_frac"], (cats[max(cats)]["coords"][i] + 0.5) / N, rtol=1e-15), w
        assert np.allclose(t[pre + "redshift"], [z.get(s, np.nan) for s in track], rtol=1e-12, atol=1e-14, equal_nan=True), w
        for key in ("n_tracers", "tree_identity", *more):
            assert np.array_equal(t[pre + key].astype(float), [float(x.get(key, np.nan)) for x in track.values()], equal_nan=True), (w, key, t[pre + key])
        for key in ("well_resolved", "r_v", "r_eff", "e", "p", "ell", "prol", "delta_min", "axis_cos", "a", "b", "c", "match_dist_mpc"):
            b = [float(x.get(key, 0 if key == "well_resolved" else np.nan)) for x in track.values()]
            assert np.allclose(t[pre + key].astype(float), b, rtol=1e-6 if key == "axis_cos" else 1e-9, atol=1e-13, equal_nan=True), (w, key, t[pre + key], b)


def t_trees():
    out = TMP / "trees.h5"
    run(out, "--python")
    answers.table("--link trees --python", out, loose=SHAPES)
    t = read_table(out)
    ref, n_pool = by_trees(t, Trees(sorted((SIM / "Merger Trees").glob("*.hdf5"))))
    assert np.isclose(t["@box_ckpc_h"], BOX_H, rtol=1e-15) and int(t["@n_pool"]) == n_pool == N_SUB, (t["@box_ckpc_h"], n_pool)
    assert len(ref) >= 3, f"only {len(ref)} voids tracked: the synthetic sim needs more deep voids"
    compare(t, ref)
    # the walked centre reaches back past the catalogues (tree-only snapshots are in the track) and freezes
    snaps0 = t["track0_snap"]
    assert set(SNAPS) <= set(snaps0.tolist()) and snaps0.size > len(SNAPS), snaps0
    assert np.isfinite(t["track0_e"]).sum() >= 3, t["track0_e"]
    # the redshift table (groups_050's header is the anchor there, groups_067's without Time is none)
    want = redshifts({33: 2.0, 50: 0.997, 67: 0.5, 84: 0.2})
    assert t["ztab_snaps"].tolist() == list(want) == list(range(33, 100)), t["ztab_snaps"]
    assert np.allclose(t["ztab_redshift"], list(want.values()), rtol=1e-13, atol=1e-15), t["ztab_redshift"]
    # the bands: 16, 50 and 84 per cent of the tracks' values, where half of them have one (and three)
    snaps = t["band_snaps"].tolist()
    assert snaps == sorted({s for *_, track in ref for s in track}, reverse=True), snaps
    for key in ("r_v", "r_eff", "e", "p"):
        vals = [[v for w in range(len(ref)) for v in t[f"track{w}_{key}"][t[f"track{w}_snap"] == s] if np.isfinite(v)] for s in snaps]
        pct = [np.percentile(v, (16, 50, 84)) if len(v) >= max(3, len(ref) // 2) else [np.nan] * 3 for v in vals]
        assert np.allclose(t[f"band_{key}"], np.transpose(pct), rtol=1e-13, atol=0, equal_nan=True), key
    print(f"    {len(ref)} voids, {n_pool} tracers in the pool; void 0 over {snaps0.size} snapshots, matched at "
          f"{int(np.isfinite(t['track0_e']).sum())}")


def t_trees_options():
    # the merged tree file (h-free floats restored), a mass cut, few tracers, a skip by --min-tracers (k kept)
    out = TMP / "trees_c.h5"
    run(out, "--python", "--trees", COMBINED, "--min-mass", "1.5", "--max-tracers", "7", "--n-voids", "6",
        "--sel-factor", "2.5")
    t = read_table(out)
    ref, n_pool = by_trees(t, Trees([COMBINED / "combined_tree_extended.hdf5"]), n_voids=6, sel=2.5, min_mass=1.5, most=7)
    assert 0 < n_pool < N_SUB and int(t["@n_pool"]) == n_pool, n_pool
    compare(t, ref)
    assert all(np.nanmax(t[f"track{w}_n_tracers"]) <= 7 for w in range(int(t["@n_tracks"])))
    # --min-tracers above half of void 0's tracers: its centre freezes where half its branches have ended, and a
    # void with fewer tracers is skipped (the others keep their k)
    t0, trees = read_table(TMP / "trees.h5"), Trees(sorted((SIM / "Merger Trees").glob("*.hdf5")))
    min_tr = int(t0["track0_n_tracers"][0]) // 2 + 1
    out = TMP / "trees_skip.h5"
    run(out, "--python", "--min-tracers", min_tr, "--match-factor", "0.4")
    t = read_table(out)
    ref, _ = by_trees(t, trees, match=0.4, least=min_tr)
    compare(t, ref)
    ks = [int(t[f"@track{w}_k"]) for w in range(int(t["@n_tracks"]))]
    assert ks[0] == 0 and not t["track0_tree_identity"].all() and t["track0_tree_identity"][0], t["track0_tree_identity"]
    # more than the poorest voids have in a smaller sphere: these are left out, the others keep their k
    first = sorted(track[max(SNAPS)]["n_tracers"] for *_, track in by_trees(t0, trees, sel=0.6)[0])
    run(out, "--python", "--sel-factor", "0.6", "--min-tracers", first[2])
    few = read_table(out)
    ref, _ = by_trees(few, trees, sel=0.6, least=first[2])
    compare(few, ref)
    assert len(ref) == sum(n >= first[2] for n in first) < len(first), (len(ref), first)
    print(f"    merged trees: {n_pool} tracers above the mass cut; --min-tracers {min_tr} keeps voids {ks} of 5, "
          f"void 0 frozen below snapshot {int(t['track0_snap'][t['track0_tree_identity'].astype(bool)].min())}")


def fate_table(*extra):
    out = TMP / "fate_ref.h5"
    p = subprocess.run([str(LAMINA), "fate", *[str(snapdir(s)) for s in SNAPS], "--estimator", "ps", "-o", str(out),
                        "--smooth-mpc", repr(SIGMA), "--footprint", str(footprint()), "--link-cache", str(CACHE),
                        *extra], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-800:]
    return read_table(out)


def t_particles():
    for extra in ((), ("--exclusive",)):
        out = TMP / f"particles{len(extra)}.h5"
        p = run(out, "--python", "--link", "particles", *extra)
        answers.table(f"--link particles --python {' '.join(extra)}".strip(), out, loose=SHAPES)
        t = read_table(out)
        assert t["linked_snaps"].tolist() == list(SNAPS)
        ref = by_particles(fate_table("--python", *extra), t)
        compare(t, ref, "link_frac", "catalog_row")
        reached = [int(np.min(t[f"track{w}_snap"][t[f"track{w}_catalog_row"] >= 0])) for w in range(len(ref))]
        assert "(cached)" in p.stderr or "particles" in p.stderr
        print(f"    {'--exclusive' if extra else 'plain'}: {len(ref)} voids, followed back to snapshots {reached}")
    # one output with particles (the reference): its voids alone
    out = TMP / "particles_one.h5"
    run(out, "--link", "particles", snaps=SNAPS[-1:])
    t = read_table(out)
    assert t["linked_snaps"].tolist() == [SNAPS[-1]] and all(
        t[f"track{w}_snap"].tolist() == [SNAPS[-1]] for w in range(int(t["@n_tracks"])))


def t_same_sample():
    """Both links track the same voids, distinct ones (and the table says so): the deepest of all, deep and resolved, are others."""
    a, b = read_table(TMP / "trees.h5"), read_table(TMP / "particles0.h5")
    rows = lambda t: [int(t[f"@track{w}_catalog_index0"]) for w in range(int(t["@n_tracks"]))]       # noqa: E731
    cat0 = catalogues(a)[max(SNAPS)]
    assert rows(a) == rows(b) == picked(cat0, 5).tolist() and len(rows(a)) == 5, (rows(a), rows(b))
    assert a["@n_sample"] == b["@n_sample"] == len(picked(cat0, None)) > 5 and "distinct" in a["@sample"], (a["@n_sample"], b["@n_sample"])
    good = np.flatnonzero(cat0["well_resolved"] & cat0["deep"])
    assert not cat0["distinct"][good[np.argsort(cat0["delta_values"][good])][:5]].all(), "the field has no deep void inside a deeper one"


def t_size_rule():
    """lamina's default catalogue (half-depth sizes): the tracked fit is the catalogue's own rule, ungated: a resolved
    void's semi-axes are its catalogue semi_axes (float32), an unresolved one's cell sqrt(|delta| / |lambda|)."""
    out = TMP / "sizes.h5"
    run(out, "--n-voids", "6")
    t = read_table(out)
    assert t["@size_rule"] == "half_depth" and t["@rules"] == "default"
    cats = catalogues(t)
    checked = unresolved = 0
    for w in range(int(t["@n_tracks"])):
        pre = f"track{w}_"
        for i, (s, j) in enumerate(zip(t[pre + "snap"], t[pre + "catalog_row"])):
            if j < 0:
                continue
            cat = cats[int(s)]
            ev = np.abs(np.asarray(cat["eigenvalues"][j], dtype=np.float64)) + 1e-12
            cell = float(cat["cell_mpc"])
            ax = cell * np.sqrt(abs(float(cat["delta_values"][j])) / np.sort(ev))
            got = np.array([t[pre + "a"][i], t[pre + "b"][i], t[pre + "c"][i]])
            assert np.allclose(got, ax, rtol=1e-14, atol=0), (w, i, got, ax)
            if cat["well_resolved"][j]:
                assert np.array_equal(got.astype(np.float32), cat["semi_axes"][j]), (w, i, got, cat["semi_axes"][j])
                assert np.isclose(t[pre + "r_eff"][i], cat["r_eff_mpc"][j], rtol=1e-6)
                assert np.float32(t[pre + "ell"][i]) == cat["fit_ellipticity"][j]
            else:
                unresolved += 1
            checked += 1
    assert checked >= 8, checked
    print(f"    {checked} tracked catalogue voids ({unresolved} below the gate) sized by the catalogue's half-depth rule")


def t_errors():
    out = TMP / "bad.h5"
    p = run(out, "--exclusive", check_rc=False)
    assert p.returncode == 2 and "--exclusive goes with --link particles" in p.stderr, p.stderr
    p = run(out, "--link", "halos", check_rc=False)
    assert p.returncode == 2, p.stderr
    p = run(out, snaps=(67, 50), check_rc=False)
    assert p.returncode == 2 and "time order" in p.stderr, p.stderr
    p = run(out, "--trees", TMP / "nowhere", check_rc=False)
    assert p.returncode == 1 and "no SubLink tree files" in p.stderr, p.stderr
    bare = TMP / "BARE" / "snapdir_084"
    bare.mkdir(parents=True)
    for f in ("ps_output.a_den", "combined_084.hdf5"):
        os.symlink(snapdir(84) / f, bare / f)
    p = lamina(bare, "--estimator", "ps", "-o", out, "--smooth-mpc", repr(SIGMA), "--footprint", footprint(),
               check_rc=False)
    assert p.returncode == 1 and "no SubLink tree_extended" in p.stderr, p.stderr
    p = lamina(bare.parent / "nothing", "-o", out, check_rc=False)
    assert p.returncode == 1, p.stderr
    assert not out.exists()


def t_script():
    """plot_void_tracking.py on the synthetic folder as a data root (config's frame set to it, as the fate test does):
    lamina track with the script's options, the figures, and each track's .npz equal to the table's."""
    import plot_void_tracking as T
    from dtfelib import config
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    names = ("BOX_SIZE", "FIELD_RESOLUTION", "CELL_SIZE", "SMOOTHING_SIGMA_CELLS", "SMOOTHING_SIGMA_MPC", "FOOTPRINT_SIZE")
    saved = [getattr(config, k) for k in names]
    import contextlib, io
    try:
        config.BOX_SIZE, config.FIELD_RESOLUTION, config.CELL_SIZE = BOX, N, BOX / N
        for extra, tag in (([], "_snap84"), (["--link", "particles"], "_snap84_particles")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                T.main(["--sim", SIMNAME, "--data-root", str(TMP), "--start-snap", "84", "--estimator", "ps",
                        "--smooth-mpc", repr(SIGMA), "--n-voids", "4", *extra])
            outdir = T.FIGURE_ROOT / SIMNAME
            found = sorted(outdir.rglob(f"void*_track{tag}.npz"))
            assert len(found) == 4, (sorted(p.name for p in outdir.rglob("*")), buf.getvalue()[-800:])
            assert all(len(sorted(outdir.rglob(f"void*_evolution{tag}_{name}.png"))) == 4 for name in T.VOID_FIGURES)
            assert (found[0].parent / f"voids_summary{tag}_radius.png").is_file()
            z = np.load(found[0])
            assert int(z["ref_snap"]) == 84 and str(z["link"]) == (extra[1] if extra else "trees")
            assert str(z["method"]) == "ps" and str(z["prefix"]) == "ps_output."
            # the same run by hand: the .npz holds the table's track
            ref = TMP / f"script{tag}.h5"
            run(ref, "--n-voids", "4", *extra)
            t = read_table(ref)
            k = int(found[0].name.split("_")[0][4:])
            w = [int(t[f"@track{i}_k"]) for i in range(int(t["@n_tracks"]))].index(k)
            for q in ("snap", "r_v", "e", "axis_cos", "n_tracers"):
                assert np.array_equal(z[q], t[f"track{w}_{q}"], equal_nan=True), q
    finally:
        for k, v in zip(names, saved):
            setattr(config, k, v)
    print(f"    figures and tracks for both links in {outdir}")


def t_script_names():
    """The files' tag of another set of grids, another snapshot, the particles' link and --exclusive, which the trees refuse."""
    import contextlib
    import io
    import plot_void_tracking as T
    tags = []
    for more, grids in (([], ("ps", "ps_output.")), (["--start-snap", "67"], ("dtfe", "output.")), (["--link", "particles"], ("ps", "ps_mw.")),
                        (["--link", "particles", "--exclusive"], ("ps", "ps_output."))):
        tags.append(T._set_tag(T.parse_args(more), grids))
    assert tags == ["", "_dtfe_snap67", "_ps_mw_particles", "_particles_exclusive"], tags
    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said):
            T.parse_args(["--exclusive"])
    except SystemExit as e:
        assert e.code == 2 and "--exclusive" in said.getvalue(), said.getvalue()
    else:
        raise AssertionError("--exclusive with the trees was taken")


def t_redshifts():
    """lamina redshifts: the headers' redshifts and, for a snapshot folder with no header, the interpolation in ln a."""
    from dtfelib import lamina
    gap = SIM / "snapdir_040"
    gap.mkdir()
    try:
        got, want = lamina.redshift_table(SIMNAME, TMP), redshifts({33: 2.0, 50: 0.997, 67: 0.5, 84: 0.2})
        assert list(got) == list(want) and np.allclose(list(got.values()), list(want.values()), rtol=1e-13, atol=1e-15), got
        assert np.isclose(got[40], 3 * (1.997 / 3) ** (7 / 17) - 1, rtol=1e-13), got[40]
    finally:
        gap.rmdir()


def t_redshifts_past_today():
    """A run that goes on past z = 0: snapshots 100 and 101 keep their headers' redshifts; without them the table
    ends at 99."""
    import h5py
    from dtfelib import lamina
    sim = TMP / "future_root" / "Future-Dark"
    want = {67: 0.5, 99: 0.0, 100: -1 / 3, 101: -0.5}
    try:
        for some in ([67, 99], list(want)):
            for s in some:
                d = sim / f"snapdir_{s:03d}"
                d.mkdir(parents=True, exist_ok=True)
                with h5py.File(d / f"combined_{s:03d}.hdf5", "w") as f:
                    h = f.create_group("Header").attrs
                    h["Redshift"], h["BoxSize"] = want[s], 75.0e3
            got = lamina.redshift_table(sim.name, sim.parent)
            assert list(got) == list(range(67, some[-1] + 1)), list(got)
            assert all(abs(got[s] - want[s]) < 1e-14 for s in some), {s: got[s] for s in some}
            assert all(got[s] > got[s + 1] for s in range(67, some[-1])), got
    finally:
        import shutil
        shutil.rmtree(sim.parent, ignore_errors=True)


def t_headers():
    """lamina redshifts' header columns, which dtfelib.config reads instead of opening headers itself: every
    snapdir's own redshift (its first *.hdf5 by name), the newest combined_*.hdf5's box (config._box_size_mpc), the
    ladder check (config.verify_snapshot_redshifts), the box of grids without a snapshot and the refusal without either."""
    import math
    import h5py
    from dtfelib import config, lamina
    from dtfelib.cli import new_parser, use_data_root
    root = TMP / "headers_root"
    sim = root / "Fake-1-Dark"
    hdr = {"000": ("snap_000.1.hdf5", 20.05, None), "004": ("snap_004.0.hdf5", 9.0, None),
           "008": ("combined_snap_008.hdf5", 8.01, 51.6e3), "017": ("combined_snap_017.hdf5", 6.0, 75.0e3)}
    for snap, (name, z, box) in hdr.items():
        d = sim / f"snapdir_{snap}"
        d.mkdir(parents=True, exist_ok=True)
        with h5py.File(d / name, "w") as f:
            g = f.create_group("Header")
            g.attrs["Redshift"] = z
            if box is not None:
                g.attrs["BoxSize"] = box
    with h5py.File(sim / "snapdir_000" / "snap_000.0.hdf5", "w") as f:
        f.create_group("Header")                                    # first by name, no Redshift: NaN
    (sim / "snapdir_013").mkdir()                                   # no file: not in the header columns
    try:
        t = lamina.headers_table(sim)
        assert list(t["header_snaps"]) == [0, 4, 8, 17], t["header_snaps"]
        assert math.isnan(t["header_redshift"][0]) and list(t["header_redshift"][1:]) == [9.0, 8.01, 6.0], t
        assert t["@box_mpc"] == 75.0, t["@box_mpc"]
        use_data_root(root)
        assert config._box_size_mpc("Fake-1-Dark") == 75.0
        mism = config.verify_snapshot_redshifts(sim)
        want = [(s, config.SNAPSHOT_TO_REDSHIFT[s], z) for s, z in (("004", 9.0), ("017", 6.0))
                if abs(z - config.SNAPSHOT_TO_REDSHIFT[s]) > 0.02]
        assert mism == want and len(want) == 2, (mism, want)
        for f in sim.glob("snapdir_*/combined_*.hdf5"):
            f.unlink()
        t = lamina.headers_table(sim)
        assert math.isnan(t["@box_mpc"]), t["@box_mpc"]
        try:
            config._box_size_mpc("Fake-1-Dark")
        except KeyError as e:
            assert "no snapshot under" in str(e), e
        else:
            raise AssertionError("no box without a combined file")
        # a DMO run's folder holds no snapshots, only grids with their settings beside them: the newest grids' box, and what a
        # figure script's '--sim' works with
        for snap, box in (("008", 100.0), ("017", 302.5)):
            (sim / f"snapdir_{snap}" / "ps_output.gui.json").write_text(json.dumps(
                {"input_file": "/none/snapshot", "box_mpc": [0.0, box] * 3, "redshift": 1.0}))
        assert lamina.headers_table(sim)["@box_mpc"] == 302.5, lamina.headers_table(sim)["@box_mpc"]
        use_data_root(None)
        p = new_parser()
        p.add_argument("--sim"), p.add_argument("--data-root")
        p.parse_args(["--sim", "Fake-1-Dark", "--data-root", str(root)])
        assert (config.SIMULATION, config.BOX_SIZE, config.CELL_SIZE) == ("Fake-1-Dark", 302.5, 302.5 / 512), config.BOX_SIZE
    finally:
        config.use_sim(os.environ["LAMINA_SIM"])
        use_data_root(TMP)
        import shutil
        shutil.rmtree(root, ignore_errors=True)


def main():
    answers.check("--link trees: pool, tracers, branches, walked centre, matches and every quantity; the redshift table and "
          "the bands", t_trees)
    check("--link trees: merged trees (h-free floats), --min-mass, --max-tracers, a centre frozen by --min-tracers", t_trees_options)
    answers.check("--link particles: the main progenitors of lamina fate's links, plain and --exclusive; one output", t_particles)
    check("both links track the same voids: the deepest distinct, deep, well-resolved voids with an R_v", t_same_sample)
    check("lamina's default catalogue: the tracked sizes follow its half-depth rule (resolved: its semi-axes)", t_size_rule)
    check("refusals: --exclusive with trees, a bad --link, time order, no trees", t_errors)
    check("plot_void_tracking.py draws the table (both links) and keeps its .npz files", t_script)
    check("plot_void_tracking.py: the names' tag, --exclusive refused with the trees", t_script_names)
    check("lamina redshifts: the headers' redshift table, a header-less snapshot interpolated", t_redshifts)
    check("lamina redshifts: the headers of snapshots 100 and 101, past z = 0", t_redshifts_past_today)
    check("lamina redshifts: each snapdir's header redshift and the box, for dtfelib.config", t_headers)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
