#!/usr/bin/env python3
"""Tests for ./lamina fate (src/analysis/tool_fate.cc) against dtfelib/lagrangian.py, the numbers plot_void_fate.py
computed itself, on three synthetic snapshot folders (lognormal densities that drift a little, merged particle files
whose particles move and are stored in another order each time) with catalogues under --python:
  * the followed voids (void_sample), the descendant pool and its capped spheres (void_pool, void_spheres);
  * the links, streamed (link_stream against void_members of the followed spheres), plain and --exclusive, read in
    one chunk or many; the classes (classify), the chained survival (chain_survival) and the direct link;
  * the link cache: reused, rebuilt with --relink and for other voids; left-out snapshots and refusals.
Usage:  python3 tests/py_lamina_fate_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_fate_", paths=("python", "python/plot", "tests"), mpl_agg=True))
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


def reference(t, exclusive):
    """lagrangian.py on lamina's catalogues: the voids, spheres, links (streamed), classes and chains of the table."""
    from dtfelib import lagrangian as L
    snaps = []
    for j in range(int(t["@n_snaps"])):
        cat = catalogue(t[f"@snap{j}_catalogue"])
        n = int(t[f"@snap{j}_n_grid"])
        rows = L.void_sample(cat, n)
        pool_rows, r = L.void_pool(cat, n, rows, sigma_cells=float(t[f"@snap{j}_sigma_cells"]))
        pc, pr = L.void_spheres(cat, n, pool_rows, r)
        # a pool radius from R_eff, (a b c)^(1/3) in float32, may be one float32 step from numpy's (its SIMD pow):
        # within that, the links below are made with lamina's radii, so they test the links alone
        assert np.allclose(t[f"snap{j}_pool_radii"], pr, rtol=F32, atol=0), j
        pr = np.asarray(t[f"snap{j}_pool_radii"], dtype=np.float64)
        path = snapdir(SNAPS[j]) / f"combined_{SNAPS[j]:03d}.hdf5"
        snaps.append(dict(cat=cat, n=n, rows=rows, pool_rows=pool_rows, pc=pc, pr=pr, k=rows.size, path=path))
    for s in snaps:
        s["members"] = L.void_members(s["path"], s["pc"][:s["k"]], s["pr"][:s["k"]], exclusive)
    links, fates = [], []
    for a, b in zip(snaps[:-1], snaps[1:]):
        lk = L.link_stream([a["members"]], b["path"], b["pc"], b["pr"], exclusive, n_sample=b["k"],
                           keep_sample=False)[0][0]
        links.append(lk)
        fates.append(L.classify(lk))
    direct = None
    if t["@has_direct"]:
        a, b = snaps[int(t["@direct_a"])], snaps[int(t["@direct_b"])]
        lk = L.link_stream([a["members"]], b["path"], b["pc"], b["pr"], exclusive, n_sample=b["k"],
                           keep_sample=False)[0][0]
        direct = (lk, L.classify(lk))
    return snaps, links, fates, direct


def check_link(pre, t, lk):
    for k in ("prog", "desc", "count", "n_prog_members", "n_desc_members"):
        same(f"{pre}link_{k}", t[f"{pre}link_{k}"], getattr(lk, k))
    assert int(t[f"@{pre}link_n_desc_sample"]) == lk.n_followed(), pre


def check_fate(pre, t, fate, a, b):
    from dtfelib import lagrangian as L
    for k in ("cls", "desc", "n_split", "n_main"):
        same(f"{pre}{k}", t[f"{pre}{k}"], fate[k])
    same(f"{pre}in_sample", t[f"{pre}in_sample"].astype(bool), fate["in_sample"])
    for k in ("f_desc", "f_max", "f_second", "f_sample"):
        same(f"{pre}{k}", t[f"{pre}{k}"], fate[k])
    same(f"{pre}class_counts", t[f"{pre}class_counts"], [int((fate["cls"] == i).sum()) for i in range(len(L.CLASSES))])
    # the census line's numbers (plot_void_fate's old _vanish_note and direct-link fraction)
    v = fate["cls"] == L.CLASSES.index("vanish")
    med = float(np.median(fate["f_max"][v])) if v.any() else np.nan
    assert np.array_equal(t[f"@{pre}vanish_f_max_median"], med, equal_nan=True), (pre, t[f"@{pre}vanish_f_max_median"], med)
    assert int(t[f"@{pre}vanish_no_member"]) == int((fate["f_max"][v] == 0).sum()), pre
    alive = float(np.isin(fate["cls"], (0, 1)).mean()) if fate["cls"].size else np.nan
    assert np.array_equal(t[f"@{pre}survive_fraction"], alive, equal_nan=True), (pre, t[f"@{pre}survive_fraction"], alive)
    d = fate["desc"]
    same(f"{pre}desc_row", t[f"{pre}desc_row"], np.where(d >= 0, b["pool_rows"][np.maximum(d, 0)], -1))
    same(f"{pre}desc_in_sample", t[f"{pre}desc_in_sample"], np.where(d >= 0, fate["in_sample"].astype(int), -1))


def check_census(t):
    """The census figure's class fractions by R_v / sigma and central delta: plot_void_fate's old numpy (edges from the
    data, np.digitize, a bin's fraction 0 when empty)."""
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
    from dtfelib import lagrangian as L
    assert list(t["@classes"]) == list(L.CLASSES), t["@classes"]
    assert bool(t["@exclusive"]) == exclusive
    check_census(t)
    snaps, links, fates, direct = reference(t, exclusive)
    for j, s in enumerate(snaps):
        pre = f"snap{j}_"
        same(pre + "rows", t[pre + "rows"], s["rows"])
        same(pre + "pool_rows", t[pre + "pool_rows"], s["pool_rows"])
        same(pre + "radii", t[pre + "radii"], s["pr"][:s["k"]])
        cell = float(t[f"@{pre}cell_mpc"])
        same(pre + "r_v_mpc", t[pre + "r_v_mpc"], np.asarray(s["cat"]["r_v_cells"], float)[s["rows"]] * cell)
        same(pre + "pos_mpc", t[pre + "pos_mpc"].reshape(-1, 3), (s["cat"]["coords"][s["rows"]] + 0.5) * cell)
        assert int(t[f"@{pre}n_particles"]) == NP ** 3
    classes = set()
    for i, (lk, fate) in enumerate(zip(links, fates)):
        check_link(f"int{i}_", t, lk)
        check_fate(f"int{i}_", t, fate, snaps[i], snaps[i + 1])
        a = snaps[i]
        vol = 4.0 / 3.0 * np.pi * a["pr"][:a["k"]] ** 3
        # R^3: numpy's pow (SIMD here) and libm's may differ in the last bit
        assert np.allclose(t[f"int{i}_enclosed_delta"], lk.n_prog_members / (NP ** 3 * vol) - 1.0, rtol=0, atol=1e-12)
        classes |= {L.CLASSES[c] for c in fate["cls"]}
    for i in range(len(fates)):
        alive = L.chain_survival(fates[i:])
        assert t["chain_n"][i] == alive.size and t["chain_frac"][i] == (alive.mean() if alive.size else np.nan), i
    assert direct is not None
    check_link("direct_", t, direct[0])
    check_fate("direct_", t, direct[1], snaps[int(t["@direct_a"])], snaps[int(t["@direct_b"])])
    return classes


def t_links():
    """Plain members, the links read in one chunk and in 1000-particle chunks: lagrangian.py's numbers."""
    out = TMP / "fate.h5"
    run(out, "--ref-snap", 33, "--no-link-cache")
    t = read_table(out)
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


def t_exclusive():
    """--exclusive: each particle to its nearest centre in R_v units, followed voids first."""
    out = TMP / "fate_excl.h5"
    run(out, "--ref-snap", 33, "--exclusive", "--no-link-cache", "--chunk", 2500)
    check_table(read_table(out), True)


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
    print("lamina fate against dtfelib/lagrangian.py")
    check("followed voids, pool spheres, streamed links, classes, chains, direct link (1 and many chunks)", t_links)
    check("--exclusive members", t_exclusive)
    check("the link cache: reused, --relink, other voids", t_cache)
    check("left-out snapshots and refusals", t_left_out_and_refusals)
    check("plot_void_fate.py draws lamina fate's table (figure, csv, npz)", t_script)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
