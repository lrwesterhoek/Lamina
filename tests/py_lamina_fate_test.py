#!/usr/bin/env python3
"""Tests for ./lamina fate (src/analysis/tools/tool_fate.cc) on three synthetic snapshot folders (lognormal densities that drift a
little, merged particle files whose particles move and are stored in another order each time) and on voids whose fate is built in:
  * the followed voids, the descendant pool and its capped spheres, from the catalogues' columns;
  * the links, the classes, the chained survival and the direct link, plain and --exclusive, read in one chunk or many, against
    every particle's distance to every centre (NumPy), and against stored numbers (tests/_answers.py);
  * one void of each fate, one across the box's faces;
  * the link cache: reused, rebuilt with --relink and for other voids; left-out snapshots and refusals; plot_void_fate.py.
Usage:  python3 tests/py_lamina_fate_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import _plain_sums as plain
from _answers import Answers
from _harness import REPO, Skip, check, setup, summary
from _synthetic import dips, snapshot

TMP = Path(setup("lamina_fate_", paths=("python", "python/plot"), mpl_agg=True))
answers = Answers("py_lamina_fate_test", TMP)
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, BOX = 48, 48.0
SIGMA = 2.0                                   # Mpc = cells
SNAPS = (33, 50, 67)
ZS = (2.0, 1.0, 0.5)
NP = 28                                       # NP^3 particles
F32 = 2.5e-7                                  # a float32 step, relative
SIM = TMP / "SIM"
CACHE = TMP / "links"
RADII = {"snap*_pool_radii": (3e-6, 0)}       # (R_eff over the box)
CLASSES = ["survive", "merge", "split", "vanish", "unresolved"]


def snapdir(s):
    return SIM / f"snapdir_{s:03d}"


def make_snapshots():
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(11)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    q = rng.random((NP ** 3, 3))
    ids = rng.permutation(np.arange(5, 5 + NP ** 3, dtype=np.uint64) * 3)
    disp = np.zeros_like(q)
    for j, (s, z) in enumerate(zip(SNAPS, ZS)):
        d = snapdir(s)
        d.mkdir(parents=True)
        drift = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
        field = g + 0.25 * j * drift / drift.std() * g.std()
        rho = np.exp(1.4 * field / field.std())
        (rho / rho.mean()).astype(np.float32).tofile(d / "ps_output.a_den")
        # the particles move a little more each time; some jump far (their voids lose them)
        disp += rng.normal(scale=0.01 * (1 + j), size=q.shape)
        jump = rng.random(q.shape[0]) < 0.08 * j
        disp[jump] += rng.random((int(jump.sum()), 3))
        x = np.mod(q + disp, 1.0)
        order = rng.permutation(q.shape[0])               # each snapshot stores its particles in another order
        with h5py.File(d / f"combined_{s:03d}.hdf5", "w") as f:
            h = f.create_group("Header")
            h.attrs["BoxSize"] = BOX * 1000.0
            h.attrs["Redshift"] = z
            h.attrs["HubbleParam"] = 0.6774
            h.attrs["HFreeUnits"] = 1
            h.attrs["NumPart_ThisFile"] = np.array([0, NP ** 3, 0, 0, 0, 0], dtype=np.int64)
            h.attrs["MassTable"] = np.array([0, BOX ** 3 / NP ** 3 * 10.0, 0, 0, 0, 0])
            f["PartType1/Coordinates"] = (x[order] * BOX * 1000.0).astype(np.float32)
            f["PartType1/ParticleIDs"] = ids[order]


make_snapshots()


def footprint():
    from dtfelib import config
    return config.footprint_for(SIGMA / (BOX / N))


def lamina(*args, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    p = subprocess.run([str(LAMINA), "fate", *map(str, args)], capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina fate failed ({p.returncode}): {p.stderr.strip()[-800:]}"
    return p


def run(out, *extra, snaps=SNAPS, check_rc=True):
    return lamina(*[snapdir(s) for s in snaps], "--estimator", "ps", "-o", out, "--smooth-mpc", repr(SIGMA),
                  "--footprint", footprint(), "--python", "--link-cache", CACHE, *extra, check_rc=check_rc)


def read_table(path):
    import h5py
    with h5py.File(path, "r") as f:
        t = {k: f[k][()] for k in f}
        t.update({f"@{k}": (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()})
    return t


def catalogue(path):
    import h5py
    with h5py.File(path, "r") as f:
        cat = {k: f["voids"][k][()] for k in f["voids"]}
        cat["cell_mpc"] = float(f.attrs["cell_mpc"])
    return cat


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    ok = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)
    if not ok:
        bad = ~((a == b) | (np.isnan(a) & np.isnan(b))) if a.dtype.kind == "f" else a != b
        i = np.argwhere(bad)[0]
        raise AssertionError(f"{name} differs at {int(bad.sum())} of {a.size} (first {tuple(i)}: {a[tuple(i)]!r} vs "
                             f"{b[tuple(i)]!r})")


def spheres(cat, n, sigma_cells):
    """The followed voids' rows, then every other void's with a radius, the centres and the radii in the box's units: R_v for the
    followed, the smaller of R_v and (a b c)^(1/3) for the others; none beyond 15 smoothing lengths."""
    r_v, resolved = cat["r_v_cells"], cat["well_resolved"].astype(bool)
    r_eff = np.where(resolved, np.prod(cat["semi_axes"], axis=1) ** (1 / 3), np.nan) / cat["cell_mpc"]
    followed = np.flatnonzero(resolved & np.isfinite(r_v) & cat["distinct"].astype(bool))
    claim = np.fmin(r_v, r_eff)
    others = np.setdiff1d(np.flatnonzero(claim > 0), followed)
    rows = np.concatenate([followed, others])
    r = np.minimum(np.concatenate([r_v[followed], claim[others]]), 15 * max(sigma_cells, 1.0))
    return len(followed), rows, (cat["coords"][rows] + 0.5) / n, r / n


def particles(path):
    """The positions in the box's units, in the order of their numbers."""
    import h5py
    with h5py.File(path, "r") as f:
        order = np.argsort(f["PartType1/ParticleIDs"][()])
        return np.mod(f["PartType1/Coordinates"][()].astype(float) / f["Header"].attrs["BoxSize"], 1.0)[order]


def fate(count, members, followed):
    """What becomes of each void, from count[void, later void], the members they share, over its own members: a followed void with half
    of them is the descendant, else the void with the most; two voids with one descendant merge; a quarter in each of two is a split."""
    f = count / np.maximum(members, 1)[:, None]
    ranked = np.sort(f, axis=1)[:, ::-1]
    sample = f[:, :followed].max(axis=1)
    desc = np.where(sample >= 0.5, f[:, :followed].argmax(axis=1), f.argmax(axis=1))
    f_desc = f[np.arange(len(f)), desc]
    main = f_desc >= 0.5
    n_main = np.where(main, np.bincount(desc[main], minlength=f.shape[1])[desc], 0)
    n_split = (f >= 0.25).sum(axis=1)
    desc = np.where(f_desc > 0, desc, -1)
    kept = (desc >= 0) & (desc < followed)
    cls = np.select([main & ~kept, main & (n_main > 1), main, n_split > 1], [4, 1, 0, 2], 3)
    return {"cls": cls, "desc": desc, "in_sample": kept, "f_desc": f_desc, "f_max": ranked[:, 0], "f_second": ranked[:, 1], "f_sample": sample,
            "n_split": n_split, "n_main": n_main}


def check_fate(pre, t, a, b):
    """One interval of the table, between two of check_table's snapshots."""
    of_a, of_b = a["held"][:, :a["k"]].astype(int), b["held"].astype(int)
    members, count = of_a.sum(axis=0), of_a.T @ of_b
    want = fate(count, members, b["k"])
    prog, desc = np.nonzero(count)
    for k, v in (("prog", prog), ("desc", desc), ("count", count[prog, desc]), ("n_prog_members", members), ("n_desc_members", of_b.sum(axis=0))):
        same(f"{pre}link_{k}", t[f"{pre}link_{k}"], v)
    assert int(t[f"@{pre}link_n_desc_sample"]) == b["k"], pre
    for k, v in want.items():
        same(f"{pre}{k}", t[f"{pre}{k}"], v)
    cls, d = want["cls"], want["desc"]
    same(f"{pre}class_counts", t[f"{pre}class_counts"], np.bincount(cls, minlength=5))
    gone = want["f_max"][cls == 3]
    same(f"{pre}vanish_f_max_median", t[f"@{pre}vanish_f_max_median"], np.median(gone) if gone.size else np.nan)
    assert int(t[f"@{pre}vanish_no_member"]) == (gone == 0).sum(), pre
    same(f"{pre}survive_fraction", t[f"@{pre}survive_fraction"], np.isin(cls, (0, 1)).mean())
    same(f"{pre}desc_row", t[f"{pre}desc_row"], np.where(d >= 0, b["rows"][d], -1))
    same(f"{pre}desc_in_sample", t[f"{pre}desc_in_sample"], np.where(d >= 0, want["in_sample"], -1))
    near = members / (NP ** 3 * 4 / 3 * np.pi * a["r"][:a["k"]] ** 3) - 1
    assert np.allclose(t[f"{pre}enclosed_delta"], near, rtol=0, atol=1e-12), pre
    return want


def check_census(t):
    """The census figure's class fractions by R_v / sigma and central delta (edges from the data, a bin's fraction 0 when empty)."""
    n = int(t["@n_intervals"])
    sigma = float(t["@snap0_sigma_mpc"])
    assert t["@census_sigma_mpc"] == sigma
    rv = np.concatenate([t[f"snap{i}_r_v_mpc"] / sigma for i in range(n)])
    dc = np.concatenate([t[f"snap{i}_delta_c"] for i in range(n)])
    cls = np.concatenate([t[f"int{i}_cls"] for i in range(n)])
    for key, x, edges in (("rv", rv, np.geomspace(max(np.nanmin(rv), 1e-3), np.nanmax(rv) * 1.0001, 8)
                           if rv.size else np.array([0.0, 1.0])),
                          ("dc", dc, np.linspace(np.nanmin(dc), np.nanmax(dc) * (1 - 1e-9) + 1e-9, 8)
                           if dc.size else np.array([0.0, 1.0]))):
        b = np.digitize(x, edges) - 1
        ok = (b >= 0) & (b < edges.size - 1) & np.isfinite(x)
        cnt = np.bincount(b[ok], minlength=edges.size - 1).astype(float)
        frac = np.zeros((5, edges.size - 1))
        for i in range(5):
            c = np.bincount(b[ok & (cls == i)], minlength=edges.size - 1)
            frac[i] = np.divide(c, cnt, out=np.zeros_like(cnt), where=cnt > 0)
        # numpy's SIMD log10 / pow: geomspace's inner edges can differ in the last bit
        assert np.allclose(t[f"census_{key}_edges"], edges, rtol=1e-14, atol=0), (key, t[f"census_{key}_edges"], edges)
        same(f"census_{key}_n", t[f"census_{key}_n"], cnt)
        same(f"census_{key}_frac", t[f"census_{key}_frac"], frac)
        assert cnt.sum() > 0, key


def check_table(t, exclusive):
    assert list(t["@classes"]) == CLASSES and bool(t["@exclusive"]) == exclusive, t["@classes"]
    check_census(t)
    snaps = []
    for j, s in enumerate(SNAPS):
        pre = f"snap{j}_"
        cat = catalogue(t[f"@{pre}catalogue"])
        k, rows, at, r = spheres(cat, N, float(t[f"@{pre}sigma_cells"]))
        same(pre + "rows", t[pre + "rows"], rows[:k])
        same(pre + "pool_rows", t[pre + "pool_rows"], rows)
        # (R_eff in single precision may be a step off numpy's; within that, the particles are counted with lamina's radii)
        assert np.allclose(t[pre + "pool_radii"], r, rtol=F32, atol=0), j
        r = t[pre + "pool_radii"]
        same(pre + "radii", t[pre + "radii"], r[:k])
        same(pre + "r_v_mpc", t[pre + "r_v_mpc"], cat["r_v_cells"][rows[:k]] * cat["cell_mpc"])
        same(pre + "pos_mpc", t[pre + "pos_mpc"].reshape(-1, 3), (cat["coords"][rows[:k]] + 0.5) * cat["cell_mpc"])
        assert int(t[f"@{pre}n_particles"]) == NP ** 3
        x = particles(snapdir(s) / f"combined_{s:03d}.hdf5")
        snaps.append(dict(k=k, rows=rows, r=r, held=plain.held(x, at, r, k if exclusive else None)))
    assert exclusive == all((s["held"].sum(axis=1) <= 1).all() for s in snaps), "no two spheres share a particle"
    fates = [check_fate(f"int{i}_", t, a, b) for i, (a, b) in enumerate(zip(snaps, snaps[1:]))]
    for i in range(len(fates)):                              # the voids still there after every step from the i-th on
        at, alive = np.arange(snaps[i]["k"]), np.ones(snaps[i]["k"], bool)
        for f in fates[i:]:
            alive &= np.isin(f["cls"][at], (0, 1))
            at = np.where(alive, f["desc"][at], 0)
        assert t["chain_n"][i] == alive.size and t["chain_frac"][i] == alive.mean(), i
    assert t["@has_direct"] and (t["@direct_a"], t["@direct_b"]) == (0, 2)
    check_fate("direct_", t, snaps[0], snaps[2])
    return {CLASSES[c] for f in fates for c in f["cls"]}


def t_links():
    """Plain members, the links read in one chunk and in 1000-particle chunks."""
    out = TMP / "fate.h5"
    run(out, "--ref-snap", 33, "--no-link-cache")
    t = read_table(out)
    answers.table("three snapshots, --python", out, loose=RADII)
    classes = check_table(t, False)
    assert len(classes) >= 3, classes                     # the synthetic run is not all one class
    assert t["snaps"].tolist() == list(SNAPS) and np.allclose(t["redshift"], ZS)
    small = TMP / "fate_chunks.h5"
    run(small, "--ref-snap", 33, "--no-link-cache", "--chunk", 1000)
    u = read_table(small)
    for k in t:
        if not k.startswith("@"):
            same(k, u[k], t[k])
    print(f"        classes seen: {sorted(classes)}")


def t_wide_void():
    """The particles of a void wider than 15 smoothing lengths are those within these; its R_v stays."""
    rho = dips(N, [((24, 24, 24), 8.0, 0.8)], 0)
    x = (24.5 + np.array([[0, 0, 14.9], [14.9, 0, 0], [0, 15.1, 0], [0, 0, -17]])) / N
    t = two_snapshots(TMP / "WIDE", {33: rho, 50: rho}, (x, x), np.random.default_rng(3), 1.0)
    assert len(t["snap0_r_v_mpc"]) == 1 and 18 < t["snap0_r_v_mpc"][0] < 20 and np.allclose(t["snap0_radii"], 15 / N), (t["snap0_r_v_mpc"], t["snap0_radii"])
    assert t["int0_link_n_prog_members"].tolist() == [2] == t["int0_link_count"].tolist() and t["int0_cls"].tolist() == [0], t["int0_link_n_prog_members"]


def t_exclusive():
    """--exclusive: each particle to its nearest centre in R_v units, followed voids first."""
    out = TMP / "fate_excl.h5"
    run(out, "--ref-snap", 33, "--exclusive", "--no-link-cache", "--chunk", 2500)
    answers.table("three snapshots, --python --exclusive", out, loose=RADII)
    check_table(read_table(out), True)


def two_snapshots(root, densities, positions, draw, *rules):
    """The table of two snapshots made by hand: densities by number, the same particles' positions in the box's units, stored in another order."""
    import h5py
    for (snap, rho), x in zip(densities.items(), positions):
        snapshot(root / f"snapdir_{snap:03d}", 2.0 if snap == 33 else 1.0, BOX, density=rho)
        order = draw.permutation(len(x))
        with h5py.File(root / f"snapdir_{snap:03d}" / f"combined_{snap:03d}.hdf5", "r+") as f:
            f["PartType1/Coordinates"] = (x[order] * BOX * 1000).astype(np.float32)
            f["PartType1/ParticleIDs"] = order.astype(np.uint64) + 7
            f["Header"].attrs["NumPart_ThisFile"] = np.array([0, len(x), 0, 0, 0, 0])
    lamina(*(root / f"snapdir_{snap:03d}" for snap in densities), "-o", root / "fate.h5", "--no-link-cache", "--smooth-mpc", *rules)
    return read_table(root / "fate.h5")


def t_known_fates():
    """One void of each fate: its 400 particles are in one later void, with those of another in one, 40 per cent each in two, in a
    minimum above the mean density that is not followed, in none. The first void lies across the box's faces."""
    root = TMP / "KNOWN"
    corner, a, b, c, d, e = (1, 1, 47), (12, 14, 24), (26, 14, 24), (40, 14, 24), (12, 32, 24), (30, 36, 8)
    later = {"kept": (2, 47, 1), "both": (19, 14, 24), "left": (40, 14, 17), "right": (40, 14, 32), "above": (30, 36, 10)}
    empty = (36, 32, 34)
    void = lambda at: (at, 2.0, 0.8)                       # noqa: E731
    clouds = {corner: [("kept", 400)], a: [("both", 400)], b: [("both", 400)], c: [("left", 160), ("right", 160), (empty, 80)],
              d: [(empty, 400)], e: [("above", 400)]}
    draw = np.random.default_rng(3)
    around = lambda at, m: np.mod((np.array(at) + 0.5 + draw.uniform(-0.8, 0.8, (m, 3))) / N, 1.0)       # noqa: E731
    before = np.concatenate([around(at, 400) for at in clouds])
    after = np.concatenate([around(later.get(to, to), m) for to_all in clouds.values() for to, m in to_all])
    densities = {33: dips(N, [void(at) for at in clouds], 0.02),
                 50: dips(N, [*(void(later[k]) for k in ("kept", "both", "left", "right")), (later["above"], 3.0, -1.2), (later["above"], 1.5, 1.3)], 0.02)}
    t = two_snapshots(root, densities, (before, after), draw, 1.5, "--python")
    got = {tuple(at): i for i, at in enumerate((t["snap0_pos_mpc"].reshape(-1, 3) - 0.5).round().astype(int).tolist())}
    assert set(clouds) <= set(got), got
    i = [got[at] for at in clouds]
    assert [CLASSES[c] for c in t["int0_cls"][i]] == ["survive", "merge", "merge", "split", "vanish", "unresolved"], t["int0_cls"][i]
    assert np.allclose(t["int0_f_max"][i], [1, 1, 1, 0.4, 0, 1]) and np.allclose(t["int0_f_second"][i][3], 0.4), t["int0_f_max"][i]
    assert t["int0_n_main"][i].tolist() == [1, 2, 2, 0, 0, 1] and t["int0_n_split"][i].tolist() == [1, 1, 1, 2, 0, 1]
    assert (t["int0_link_n_prog_members"][i] == 400).all() and t["int0_desc"][i[4]] == -1


def t_cache():
    """The links cached and reused (identical table), --relink makes them again, other voids relink."""
    a, b = TMP / "c1.h5", TMP / "c2.h5"
    p = run(a, "--ref-snap", 33)
    assert "link " not in p.stderr and p.stderr.count("streamed") == 2, p.stderr[-600:]
    files = sorted(q.name for q in CACHE.iterdir())
    assert len(files) == 3, files                         # 33->50, 50->67 and the direct 33->67
    p = run(b, "--ref-snap", 33)
    assert sum("  link " in ln and ln.endswith("(cached)") for ln in p.stderr.splitlines()) == 3, p.stderr[-600:]
    assert "streamed" not in p.stderr and "member particles read" not in p.stderr, p.stderr[-600:]
    ta, tb = read_table(a), read_table(b)
    for k in ta:
        if not k.startswith("@"):
            same(k, tb[k], ta[k])
    assert tb["@int0_link_from"] == "cache" and ta["@int0_link_from"] == "particles"
    p = run(b, "--ref-snap", 33, "--relink")
    assert "streamed" in p.stderr and read_table(b)["@int0_link_from"] == "particles"
    p = run(b, "--ref-snap", 33, "--gate", "none")       # other followed voids: every link made again
    assert "relinking" in p.stderr or "streamed" in p.stderr, p.stderr[-600:]


def t_script():
    """plot_void_fate.py on the synthetic folder as a data root: lamina fate run with the script's smoothing and
    options, the census figure, the per-void csv and the npz from its table."""
    import plot_void_fate as F
    from dtfelib import config
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    saved = (config.BOX_SIZE, config.FIELD_RESOLUTION, config.CELL_SIZE, config.SMOOTHING_SIGMA_CELLS,
             config.SMOOTHING_SIGMA_MPC, config.FOOTPRINT_SIZE)
    out = TMP / "script_out"
    try:
        config.BOX_SIZE, config.FIELD_RESOLUTION, config.CELL_SIZE = BOX, N, BOX / N
        F.main(["--sim", "SIM", "--data-root", str(TMP), "--snaps", "67", "33", "50", "--ref-snap", "33",
                "--smooth-mpc", repr(SIGMA), "--out", str(out)])
    finally:
        (config.BOX_SIZE, config.FIELD_RESOLUTION, config.CELL_SIZE, config.SMOOTHING_SIGMA_CELLS,
         config.SMOOTHING_SIGMA_MPC, config.FOOTPRINT_SIZE) = saved
    said = subprocess.run([sys.executable, F.__file__, "--help"], capture_output=True, text=True, check=True).stdout
    assert all(o in said for o in ("--ref-snap", "--snaps", "--out", "--exclusive")), said
    assert [F.name_tag(*g) for g in (("ps", "ps_output."), ("ps", None), ("dtfe", "output."), ("ps", "ps_mw."))] == ["", "", "_dtfe", "_ps_mw"]
    drawn = {f.stem for f in out.glob("*.png")}
    assert drawn == {f"fate_census_{k}" for k in ("counts", "survival", "by_size", "by_depth")} == {f.stem for f in out.glob("*.pdf")}, drawn
    z = np.load(out / "fate_census.npz")
    assert z["snap_a"].tolist() == [33, 50] and z["snap_b"].tolist() == [50, 67] and z["direct_snaps"].tolist() == [33, 67]
    # the same run by hand: the script's numbers are the table's
    ref = TMP / "script_ref.h5"
    lamina(*[snapdir(s) for s in SNAPS], "--estimator", "ps", "-o", ref, "--ref-snap", 33, "--smooth-mpc", repr(SIGMA),
           "--footprint", footprint())
    t = read_table(ref)
    assert z["counts"].tolist() == [t[f"int{i}_class_counts"].tolist() for i in range(2)], z["counts"]
    assert np.array_equal(z["chain_frac"], t["chain_frac"]) and z["direct_counts"].tolist() == t["direct_class_counts"].tolist()
    lines = [ln for ln in (out / "fate_table.csv").read_text().splitlines() if not ln.startswith("#")]
    rows = [dict(zip(lines[0].split(","), ln.split(","))) for ln in lines[1:]]
    assert len(rows) == t["snap0_rows"].size + t["snap1_rows"].size, len(rows)
    first = rows[:t["snap0_rows"].size]
    assert [r["fate"] for r in first] == [F.CLASSES[c] for c in t["int0_cls"]]
    assert [int(r["desc_row"]) for r in first] == t["int0_desc_row"].tolist()
    assert [int(r["row"]) for r in first] == t["snap0_rows"].tolist()
    assert [int(r["n_members"]) for r in first] == t["int0_link_n_prog_members"].tolist()


def t_left_out_and_refusals():
    """A snapshot without its particle file is left out (said); fewer than two, one output, out of order: refused."""
    lone = SIM / "snapdir_080"
    lone.mkdir(exist_ok=True)
    (lone / "ps_output.a_den").write_bytes((snapdir(67) / "ps_output.a_den").read_bytes())
    import shutil
    shutil.copy(next(snapdir(67).glob("combined_*.hdf5")), lone / "combined_067.hdf5.bak")
    out = TMP / "left.h5"
    p = run(out, "--no-link-cache", snaps=(33, 50, 80))
    assert "snapshot 080 left out" in p.stderr, p.stderr[-600:]
    t = read_table(out)
    assert t["snaps"].tolist() == [33, 50] and list(t["@left_out"]) == ["080"], (t["snaps"], t["@left_out"])
    p = run(out, snaps=(50, 80), check_rc=False)
    assert p.returncode == 1 and "fewer than two" in p.stderr, (p.returncode, p.stderr[-400:])
    p = lamina(snapdir(33), "-o", out, check_rc=False)
    assert p.returncode == 2, p.returncode
    p = run(out, "--no-link-cache", snaps=(50, 33), check_rc=False)
    assert p.returncode == 2 and "time order" in p.stderr, (p.returncode, p.stderr[-400:])


def main():
    answers.check("followed voids, pool spheres, streamed links, classes, chains, direct link (1 and many chunks)", t_links)
    answers.check("--exclusive members", t_exclusive)
    check("one void of each fate", t_known_fates)
    check("a void wider than 15 smoothing lengths: its members within these", t_wide_void)
    check("the link cache: reused, --relink, other voids", t_cache)
    check("left-out snapshots and refusals", t_left_out_and_refusals)
    check("plot_void_fate.py draws lamina fate's table (figure, csv, npz)", t_script)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
