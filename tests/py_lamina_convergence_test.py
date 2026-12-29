#!/usr/bin/env python3
"""Tests for ./lamina convergence (src/analysis/tools/tool_convergence.cc) on a synthetic snapshot folder (lognormal density, a
velocity grid, a snapshot header at z = 0.5; PS-DTFE grids and a perturbed DTFE density), against NumPy sums and stored numbers
(tests/_answers.py):
  * the block-averaged grids at the same smoothing in Mpc, the footprint for it in the coarse cells; a factor that does not
    divide the grid is left out;
  * the distinct voids, the void-by-void match (nearest, distance, mutual) and its summary;
  * the stacked density and radial-velocity profiles at every grid, the coarse velocity volume- or mass-weighted as the run
    log says;
  * a grid that does not fit in memory: its 2^3 block averages take the first level's place;
  * --pair: PS-DTFE against DTFE at the same grid; two PS-DTFE outputs: the matched voids' shapes and their mean difference,
    the multi-stream shares of the box and inside R_v; plot_void_convergence.py's numbers are the table's.
Usage:  python3 tests/py_lamina_convergence_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import _plain_sums as plain
from _answers import Answers, shapes
from _harness import REPO, Skip, check, same_floats, setup, summary
from _synthetic import snapshot

TMP = Path(setup("lamina_convergence_", paths=("python", "python/plot"), mpl_agg=True))
answers = Answers("py_lamina_convergence_test", TMP)
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, BOX, Z = 96, 96.0, 0.5
SIGMA = 3.0                        # Mpc = cells of the full grid
SNAP = TMP / "SIM" / "snapdir_050"
PS, DT = SNAP / "ps_output", SNAP / "output"
POINTS, NBOOT, MATCH = 120, 60, 1.0
RHO = RHO_DT = KMS = None              # the snapshot's grids, the velocity in km/s


def make_snapshot():
    global RHO, RHO_DT, KMS
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(5)
    SNAP.mkdir(parents=True)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.5, mode="wrap")
    rho = np.exp(1.5 * g / g.std())
    RHO = (rho / rho.mean()).astype(np.float32)
    RHO.tofile(f"{PS}.a_den")
    # the other estimator: the same field, perturbed a little (most voids move by under a cell)
    noise = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 1.0, mode="wrap")
    rd = rho * np.exp(0.15 * noise / noise.std())
    RHO_DT = (rd / rd.mean()).astype(np.float32)
    RHO_DT.tofile(f"{DT}.a_den")
    # a smooth velocity field in code units (lamina scales it by a^0.5)
    vel = np.stack([ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 3.0, mode="wrap") * 300.0
                    for _ in range(3)], axis=-1).astype(np.float32)
    vel.tofile(f"{PS}.a_vel")
    KMS = vel * np.float32((1.0 / (1.0 + Z)) ** 0.5)
    with h5py.File(SNAP / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = Z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / N ** 3 * 10.0, 0, 0, 0, 0])


make_snapshot()


def footprint():
    from dtfelib import config
    return config.footprint_for(SIGMA / (BOX / N))


def lamina(*args, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), "convergence", *map(str, args)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina convergence failed ({p.returncode}): {p.stderr.strip()[-600:]}"
    return p


def grid_run(out, *extra):
    return lamina(PS, "-o", out, "--smooth-mpc", repr(SIGMA), "--footprint", footprint(), "--python", "--factors", 2, 4,
                  5, "--points", POINTS, "--n-boot", NBOOT, "--match-sigma", MATCH, *extra)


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
    ok = same_floats(a, b) if a.dtype.kind == "f" else np.array_equal(a, b)
    if not ok:
        bad = ~((a == b) | (np.isnan(a) & np.isnan(b))) if a.dtype.kind == "f" else a != b
        i = np.argwhere(bad)[0]
        raise AssertionError(f"{name} differs at {int(bad.sum())} of {a.size} (first {tuple(i)}: {a[tuple(i)]!r} vs "
                             f"{b[tuple(i)]!r})")


def near(name, a, b, rel=1e-6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.allclose(a, b, rtol=0, atol=rel * np.nanmax(np.abs(b), initial=0), equal_nan=True), f"{name}: {a} vs {b}"


def distinct(cat):
    """The rows of a catalogue's sample: resolved, with an R_v, and distinct."""
    return np.flatnonzero(cat["well_resolved"].astype(bool) & np.isfinite(cat["r_v_cells"]) & cat["distinct"].astype(bool))


def blocks(grid, f):
    """The means of f^3 cells."""
    n = N // f
    return grid.reshape((n, f, n, f, n, f) + grid.shape[3:]).mean(axis=(1, 3, 5), dtype=float)


def check_stack(t, pre, cat, rho, vel):
    """The shells of the sample's voids, POINTS points each, averaged over the voids of the radii at hand; the bootstrap's bands."""
    n, x, r = len(rho), t["bins"], cat["r_v_cells"][distinct(cat)]
    fits = x[-1] * r <= n / 2
    assert int(t[f"@{pre}stack_profiled"]) == fits.sum() and int(t[f"@{pre}stack_dropped"]) == (~fits).sum(), pre
    mine = fits & (r * BOX / n >= t["@rv_lo_mpc"]) & (r * BOX / n < t["@rv_hi_mpc"])
    assert int(t[f"@{pre}stack_count"]) == mine.sum() >= 5, (pre, mine.sum())
    at, draw = cat["coords"][distinct(cat)][mine], np.random.default_rng(0)
    for name, grid in (("density", rho), ("v_r", vel)):
        prof = plain.shells(grid, at, r[mine][:, None] * x, POINTS).mean(-1)
        for part, want in zip(("mean", "lo", "hi"), (prof.mean(axis=0), *plain.band(prof, NBOOT, draw))):
            near(f"{pre}{name} {part}", np.ravel(t[f"{pre}stack_{name}_{part}"]), want)


def check_match(t, pre, ref, n_ref, test, n_test):
    """Each reference void's nearest one around the periodic box, if within MATCH smoothing lengths, and whether it is that one's
    nearest too."""
    rows, others = distinct(ref), distinct(test)
    d = (ref["coords"][rows][:, None] + 0.5) / n_ref - (test["coords"][others] + 0.5) / n_test
    dist = BOX * np.sqrt(((d - np.rint(d)) ** 2).sum(axis=-1))
    j = dist.argmin(axis=1)
    off = dist[np.arange(len(rows)), j]
    ok = off <= MATCH * SIGMA
    same(f"{pre}ref", t[f"{pre}ref"], rows)
    same(f"{pre}test_rows", t[f"{pre}test_rows"], others)
    same(f"{pre}test", t[f"{pre}test"], np.where(ok, others[j], -1))
    near(f"{pre}dist_mpc", t[f"{pre}dist_mpc"], off, 1e-12)
    mutual = ok & (dist[:, j].argmin(axis=0) == np.arange(len(rows)))
    same(f"{pre}mutual", t[f"{pre}mutual"].astype(bool), mutual)
    found = np.isin(np.arange(len(others)), j[ok])
    same(f"{pre}test_matched", t[f"{pre}test_matched"].astype(bool), found)
    pairs = {}
    for k, col in (("r_v", lambda c: c["r_v_cells"] * c["cell_mpc"]), ("delta", lambda c: c["delta_values"].astype(float))):
        pairs[k] = (col(ref)[rows], np.where(ok, col(test)[others[j]], np.nan))
        for side, want in zip(("ref", "test"), pairs[k]):
            near(f"{pre}{k}_{side}", t[f"{pre}{k}_{side}"], want, 1e-12)
    assert [int(t[f"@{pre}n_{k}"]) for k in ("ref", "test", "matched", "mutual")] == [len(rows), len(others), ok.sum(), mutual.sum()], pre
    near(f"{pre}summary", [t[f"@{pre}{k}"] for k in ("frac_ref_unmatched", "frac_test_unmatched", "offset_med_mpc", "offset_med_sigma", "delta_diff_med")],
         [(~ok).mean(), (~found).mean(), np.median(off[ok]), np.median(off[ok]) / SIGMA, np.median((pairs["delta"][1] - pairs["delta"][0])[ok])], 1e-12)
    near(f"{pre}ratio_pct", t[f"{pre}ratio_pct"], np.percentile((pairs["r_v"][1] / pairs["r_v"][0])[ok], (16, 50, 84)), 1e-12)


def t_grid_levels():
    """The full grid and its 2^3 and 4^3 block averages (5 left out): distinct voids, matches, stacks."""
    out = TMP / "grid.h5"
    p = grid_run(out)
    t = read_table(out)
    answers.table("the full grid and two of its averages, --python", out)
    assert "factor 5" in p.stderr and "left out" in p.stderr, p.stderr[-400:]
    same("factors", t["factors"], [1, 2, 4])
    same("left out", t["factors_left_out"], [5])
    assert t["@velocity_weighting"] == "volume" and "no ps_output.runlog" in t["@velocity_weighting_why"], \
        t["@velocity_weighting_why"]
    assert t["@sigma_mpc"] == SIGMA and t["@n_levels"] == 3
    native = catalogue(t["@level0_catalogue"])
    same("level0 rows", t["level0_rows"], distinct(native))
    check_stack(t, "level0_", native, RHO, KMS)
    for L, f, footprint_cells in ((1, 2, 3), (2, 4, 3)):
        pre = f"level{L}_"
        assert int(t[f"@{pre}factor"]) == f and int(t[f"@{pre}n_grid"]) == N // f
        assert t[f"@{pre}catalogue"].endswith(f"_avg{f}_py_light.h5"), t[f"@{pre}catalogue"]
        assert int(t[f"@{pre}footprint_cells"]) == footprint_cells, t[f"@{pre}footprint_cells"]
        cat = catalogue(t[f"@{pre}catalogue"])
        assert int(t[f"@{pre}n_minima"]) == len(cat["coords"])
        same(f"x{f} rows", t[f"{pre}rows"], distinct(cat))
        same(f"x{f} r_v", t[f"{pre}r_v"], (cat["r_v_cells"] * cat["cell_mpc"])[distinct(cat)])
        check_match(t, f"{pre}match_", native, N, cat, N // f)
        assert t[f"@{pre}match_n_matched"] > 0
        check_stack(t, pre, cat, blocks(RHO, f), blocks(KMS, f))


def t_coarse_catalogues():
    """The coarse grids' catalogues are built without the raw-density radii and the extrema, from the density in memory
    where that is what the file's blocks give (factor 2 of a float32 grid, not 3, nor of a float64 grid): each has the
    minima, eigenvalues and radii of the full catalogue 'lamina voids' builds from the file; a full one that is there
    already is taken instead."""
    import h5py
    root = SNAP.parent / "coarse" / "ps_output"
    root.parent.mkdir()
    rng = np.random.default_rng(8)
    wide = RHO.astype(np.float64) * (1.0 + 1e-7 * rng.random(RHO.shape))        # doubles that are not floats
    args = ("--box-mpc", repr(BOX), "--smooth-mpc", repr(SIGMA), "--gate", "none")
    for data, tag in ((RHO, "f4"), (wide, "f8")):
        out = Path(f"{root}{tag}")
        data.tofile(f"{out}.a_den")
        table = TMP / f"coarse_{tag}.h5"
        lamina(out, "-o", table, *args, "--no-velocity", "--factors", 2, 3, "--points", 20, "--n-boot", 5)
        t = read_table(table)
        same("factors", t["factors"], [1, 2, 3])
        for L, f in ((1, 2), (2, 3)):
            light = t[f"@level{L}_catalogue"]
            assert light.endswith(f"_avg{f}_gatenone_light.h5"), light
            full = TMP / f"full_{tag}_{f}.h5"
            p = subprocess.run([str(LAMINA), "voids", str(out), *args, "--coarsen", str(f), "-o", str(full)],
                               capture_output=True, text=True, timeout=600)
            assert p.returncode == 0, p.stderr[-400:]
            with h5py.File(light, "r") as a, h5py.File(full, "r") as b:
                assert int(a.attrs["extrema_searched"]) == 0 and not a["voids/raw08_measured"][()].any(), dict(a.attrs)
                assert int(b.attrs["extrema_searched"]) == 1 and b["voids/raw08_measured"][()].any(), dict(b.attrs)
                assert len(b["voids/coords"]) > 20 and set(a["voids"]) == set(b["voids"]), sorted(a["voids"])
                for k in a["voids"]:
                    if not k.startswith("raw08"):
                        same(f"{tag} x{f} {k}", a["voids"][k][()], b["voids"][k][()])
    # with full ones there, no light one is made
    for x in root.parent.glob("*.voids*"):
        x.unlink()
    p = subprocess.run([str(LAMINA), "voids", f"{root}f4", *args, "--coarsen", "2"], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-400:]
    lamina(f"{root}f4", "-o", table, *args, "--no-velocity", "--factors", 2, "--points", 20, "--n-boot", 5)
    assert read_table(table)["@level1_catalogue"].endswith("_avg2_gatenone.h5"), read_table(table)["@level1_catalogue"]
    assert not list(root.parent.glob("*_light*")), sorted(x.name for x in root.parent.iterdir())


def t_little_memory():
    """A grid that does not fit in memory: the first level is its 2^3 block average, and the table that of an output which
    holds this average; --coarsen 1 keeps the grid's own cells; a pair is matched in the blocks of the first output."""
    averaged = SNAP.parent / "averaged"
    averaged.mkdir()
    half = np.float32(RHO.reshape(N // 2, 2, N // 2, 2, N // 2, 2).mean(axis=(1, 3, 5), dtype=np.float64))
    half.tofile(averaged / "ps_output.a_den")
    args = ("--box-mpc", repr(BOX), "--smooth-mpc", repr(8.5 * BOX / N), "--gate", "none", "--no-velocity", "--points", 20, "--n-boot", 5)

    def run(out, free, *more, of=args):
        os.environ["LAMINA_FREE_GB"] = free
        try:
            p = lamina(out, "-o", TMP / "little.h5", *of, *more)
        finally:
            del os.environ["LAMINA_FREE_GB"]
        return read_table(TMP / "little.h5"), p.stderr
    little = repr(4.01e9 / 2 ** 30)            # 29 bytes a cell beside 4e9 kept free: 48^3 cells fit, not 96^3
    a, said = run(PS, little, "--factors", 2)
    b, _ = run(averaged / "ps_output", "", "--factors", 2)
    assert "blocks of 2 averaged" in said and a["@n_grid"] == N // 2 == a["@level0_n_grid"] and a["@level1_n_grid"] == N // 4, said
    assert set(a) == set(b) and len(a["level0_r_v"]) > 0, set(a) ^ set(b)
    for k in a:
        if k.startswith("level1_"):            # (blocks of 4 of the grid, or of 2 of its float32 averages)
            assert np.allclose(a[k], b[k], rtol=1e-5, atol=1e-6, equal_nan=True), k
        elif not k.startswith("@"):
            same(k, a[k], b[k])
    in_cells = [{"--smooth-mpc": "--smooth-cells", args[3]: 8.5}.get(x, x) for x in args]
    cells, _ = run(PS, little, "--factors", 2, of=in_cells)          # (8.5 of the stored grid's cells)
    same("level1_r_v", cells["level1_r_v"], a["level1_r_v"])         # (the first level's own footprint is another)
    whole, _ = run(PS, little, "--factors", 2, "--coarsen", 1)
    assert whole["@n_grid"] == N and "_avg" not in whole["@catalogue"], whole["@catalogue"]
    os.environ["LAMINA_FREE_GB"] = little
    try:
        lamina(PS, "--pair", DT, "-o", TMP / "little_pair.h5", *args[:6])
    finally:
        del os.environ["LAMINA_FREE_GB"]
    t = read_table(TMP / "little_pair.h5")
    assert t["@n_grid"] == N // 2 and "_avg2" in t["@catalogue"] and "_avg2" in t["@pair_catalogue"], (t["@catalogue"], t["@pair_catalogue"])


def t_mass_weighted():
    """A PS-DTFE run log without the volume-weighted moments line: the coarse velocity is the mass-weighted block
    mean; with the line, the plain mean again."""
    log = Path(f"{PS}.runlog")
    try:
        log.write_text("PS-DTFE run\nvelocity : mass\n")
        out = TMP / "mass.h5"
        grid_run(out, "--factors", 2)
        t = read_table(out)
        assert t["@velocity_weighting"] == "mass", t["@velocity_weighting_why"]
        cat = catalogue(t["@level1_catalogue"])
        mass = blocks(RHO, 2)
        check_stack(t, "level1_", cat, mass, blocks(KMS * RHO[..., None], 2) / mass[..., None])
        try:
            check_stack(t, "level1_", cat, mass, blocks(KMS, 2))
        except AssertionError as e:
            assert "v_r" in str(e), e
        else:
            raise AssertionError("the mass-weighted mean equals the plain one: the test field cannot tell them apart")
        log.write_text("PS-DTFE run\n  velocity moments  :  volume-weighted\n")
        grid_run(out, "--factors", 2)
        assert read_table(out)["@velocity_weighting"] == "volume"
        log.write_text("./dtfe_ps --ps-volume-weighted --grid 96\n")
        grid_run(out, "--factors", 2, "--no-velocity")
        t = read_table(out)
        assert t["@velocity_weighting"] == "" and "level1_stack_v_r_mean" not in t, sorted(t)[:8]
    finally:
        log.unlink(missing_ok=True)


def t_weighting_said():
    """What the run log says of the velocity's weight, and that the table says from which line it knows."""
    grids = dict(density=RHO[:16, :16, :16], velocity=np.zeros((16, 16, 16, 3)))
    folder = TMP / "WEIGHT" / "snapdir_099"
    ps, dtfe = (snapshot(folder, 0.0, 16.0, prefix, **grids) for prefix in ("ps_mw", "output"))
    header = "\t velocity moments       : volume-weighted (the dispersion mass-weighted)\n"
    for root, log, weight, why in (
            (ps, None, "volume", "assumed"), (dtfe, "RUNNING: ./DTFE in out --grid 16\n", "volume", "standard DTFE"),
            (ps, "RUNNING: ./PS-DTFE in out --ps-vertex-mass\n\n" + header, "volume", "'velocity moments"),
            (ps, "RUNNING ./PS-DTFE in out --ps-vertex-mass --ps-volume-weighted --periodic\n", "volume", "--ps-volume-weighted"),
            (ps, "RUNNING ./PS-DTFE in out --periodic\n--ps-volume-weightedness is no option\n", "mass", "an older PS-DTFE run")):
        if log:
            Path(f"{root}.runlog").write_text(log)
        lamina(root, "-o", TMP / "weight.h5", "--smooth-cells", 1, "--factors", 2, "--points", 12, "--n-boot", 2)
        t = read_table(TMP / "weight.h5")
        assert t["@velocity_weighting"] == weight and why in t["@velocity_weighting_why"], (log, t["@velocity_weighting_why"])


def t_pair():
    """--pair: the PS-DTFE catalogue against the DTFE one at the same grid."""
    out = TMP / "pair.h5"
    lamina(PS, "--pair", DT, "-o", out, "--smooth-mpc", repr(SIGMA), "--footprint", footprint(), "--python",
           "--match-sigma", MATCH)
    t = read_table(out)
    ps, dt = catalogue(t["@catalogue"]), catalogue(t["@pair_catalogue"])
    assert t["@method"] == "ps" and t["@pair_method"] == "dtfe", (t["@method"], t["@pair_method"])
    answers.table("PS-DTFE against DTFE, --python", out, loose=shapes(
        "b_a_*", "c_a_*", "e_*", "p_*", "@*b_a_*", "@*c_a_*", "@e_*", "@p_*", "@d_e_*", "@d_p_*", "change"))
    check_match(t, "", ps, N, dt, N)
    assert t["@n_matched"] > 0, t["@n_matched"]
    same("r_v_pair", t["r_v_pair"], (dt["r_v_cells"] * dt["cell_mpc"])[distinct(dt)])
    same("pos_ref_mpc", t["pos_ref_mpc"], ps["coords"][distinct(ps)] * (BOX / N))


def figure_numbers(t, a, b, s_ref, s_pair):
    """What plot_void_pairs.py shows of the pair: the means with their errors, the multi-stream share against the distance,
    how much the same voids differ (medians; their bootstrap spread around them), one void's map in both."""
    ref, test = t["ref"], t["test"]
    ok = test >= 0
    cell = BOX / N

    def mean(name, tag, x):
        x = x[np.isfinite(x)]
        assert np.isclose(t[f"@{name}_mean_{tag}"], x.mean()), (name, tag)
        assert np.isclose(t[f"@{name}_err_{tag}"], x.std(ddof=1) / np.sqrt(x.size), rtol=1e-6), (name, tag)
    both = np.isfinite(t["c_a_ref"]) & np.isfinite(t["c_a_test"])
    for tag in ("ref", "test"):
        mean("c_a", tag, t[f"c_a_{tag}"][both])
    for tag in ("ref", "pair"):
        mean("multi_in_rv", tag, t[f"multi_in_rv_{tag}"])
    change = {k.decode(): v for k, v in zip(t["change_names"], t["change"])}
    assert list(change) == ["r_v", "r_80", "r_eff", "depth", "b_a", "c_a", "multi_volume"], list(change)
    i, j = ref[ok], test[ok]
    for k, x, y in (("r_v", t["r_v_ref"][ok], t["r_v_test"][ok]), ("c_a", t["c_a_ref"][ok], t["c_a_test"][ok]),
                    ("depth", -np.asarray(a["delta_values"], float)[i], -np.asarray(b["delta_values"], float)[j])):
        d = (y / x - 1)[np.isfinite(y / x) & (x > 0) & (y > 0)]
        assert np.isclose(change[k][0], np.median(d), rtol=1e-6, atol=1e-9) and change[k][1] <= change[k][0] <= change[k][2], (k, change[k])
        assert int(t["change_n"][list(change).index(k)]) == d.size, k
    m = change["multi_volume"]
    assert np.isclose(m[0], (s_pair >= 2).mean() / (s_ref >= 2).mean() - 1) and m[1] < m[0] < m[2], m
    # against the distance from the centre: the shells of every void, the mean over the voids
    r, p = t["multi_profile_r"], t["multi_profile_ref"]
    assert np.allclose(r, 0.05 + 0.1 * np.arange(20)) and ((p >= 0) & (p <= 1)).all()
    g = np.arange(N)
    shells = []
    for v, rv in zip(ref, t["r_v_ref"]):
        c = a["coords"][v]
        d = [((g - c[k] + N // 2) % N - N // 2) ** 2 for k in range(3)]
        dist = np.sqrt(d[0][:, None, None] + d[1][None, :, None] + d[2][None, None, :]) * cell / rv
        shells.append((s_ref[(dist > 1.4) & (dist <= 1.6)] >= 2).mean())
    assert abs(np.mean(shells) - p[14:16].mean()) < 0.03, (np.mean(shells), p[14:16])
    # the map: the density of a slab one smoothing length deep around one void, and its multi-stream cells
    v = int(t["@map_void"])
    c, h = a["coords"][ref[v]], (t["map_density_ref"].shape[0] - 1) // 2
    assert ok[v] and np.isclose(t["@map_r_v_mpc"], t["r_v_ref"][v]) and h == min((N - 1) // 2, round(1.6 * t["r_v_ref"][v] / cell))
    planes = max(1, round(SIGMA / cell))
    rows, cols = np.ix_(np.arange(c[1] - h, c[1] + h + 1) % N, np.arange(c[2] - h, c[2] + h + 1) % N)
    for tag, rho, s in (("ref", RHO, s_ref), ("pair", RHO_DT, s_pair)):
        slab = (rho / rho.mean(dtype=float))[np.arange(c[0] - planes // 2, c[0] - planes // 2 + planes) % N].mean(0)
        assert np.allclose(t[f"map_density_{tag}"], slab[rows, cols], rtol=1e-5), tag
        assert np.array_equal(t[f"map_multi_{tag}"] > 0, s[c[0]][rows, cols] >= 2), tag
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_void_pairs.py"), "--table", str(TMP / "pair_streams.h5"),
                        str(TMP / "pair_streams.h5"), "--labels", "", "the other", "--out", str(TMP / "pairs")],
                       capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    drawn = sorted(f.name for f in (TMP / "pairs").glob("*.p*"))
    assert p.returncode == 0 and {"multistream_by_distance.png", "what_changes.pdf", "void_the_first_run.png", "void_the_other.png"} <= set(drawn), (p.stderr[-600:], drawn)


def t_pair_streams():
    """--pair of two PS-DTFE outputs: the matched voids' shapes with their mean difference, and the multi-stream shares
    (mean count of 2 or more; touched: above 1.001) of the box and of the reference's spheres, against numpy."""
    other = SNAP / "ps_curved"
    s_ref = np.where(RHO > 2.5, 3.4, np.where(RHO > 1.2, 1.5, 1.0)).astype(np.float32)
    s_pair = np.where(RHO > 2.0, 3.4, np.where(RHO > 1.2, 1.5, 1.0)).astype(np.float32)
    RHO_DT.tofile(f"{other}.a_den")
    files = [Path(f"{PS}.a_streams"), Path(f"{other}.a_streams")]
    s_ref.tofile(files[0])
    s_pair.tofile(files[1])
    try:
        out = TMP / "pair_streams.h5"
        p = lamina(PS, "--pair", other, "-o", out, "--smooth-mpc", repr(SIGMA), "--match-sigma", MATCH)
    finally:
        for f in files:
            f.unlink()
    assert "multi-stream volume" in p.stderr, p.stderr[-400:]
    t = read_table(out)
    a, b = catalogue(t["@catalogue"]), catalogue(t["@pair_catalogue"])
    ref, test = t["ref"], t["test"]
    ok = test >= 0
    assert ok.sum() > 10, ok.sum()
    for key, col in (("b_a", lambda c: c["axis_ratios"][:, 0]), ("c_a", lambda c: c["axis_ratios"][:, 1]),
                     ("e", lambda c: c["bbks_params"][:, 0]), ("p", lambda c: c["bbks_params"][:, 1]),
                     ("r_eff", lambda c: c["r_eff_mpc"])):
        x, y = np.asarray(col(a), float)[ref], np.full(ref.size, np.nan)
        y[ok] = np.asarray(col(b), float)[test[ok]]
        same(f"{key}_ref", t[f"{key}_ref"], x)
        same(f"{key}_test", t[f"{key}_test"], y)
        d = (y - x)[np.isfinite(y - x)]
        assert np.isclose(t[f"@d_{key}_mean"], d.mean(), rtol=1e-9, atol=1e-12), (key, t[f"@d_{key}_mean"], d.mean())
        assert np.isclose(t[f"@d_{key}_err"], d.std(ddof=1) / np.sqrt(d.size), rtol=1e-6), (key, t[f"@d_{key}_err"])
    i = np.arange(N)
    for tag, s in (("ref", s_ref), ("pair", s_pair)):
        assert np.isclose(t[f"@multi_volume_{tag}"], (s >= 2).mean()) and np.isclose(t[f"@touched_volume_{tag}"], (s > 1.001).mean())
        assert np.isclose(t[f"@streams_mean_{tag}"], s.mean(dtype=float))
        for v in range(0, ref.size, max(1, ref.size // 6)):
            c, r = a["coords"][ref[v]], t["r_v_ref"][v] / (BOX / N)
            if r >= N / 2:
                continue
            d = [((i - c[k] + N // 2) % N - N // 2) ** 2 for k in range(3)]
            ball = d[0][:, None, None] + d[1][None, :, None] + d[2][None, None, :] <= r * r * (1 + 1e-12)
            assert np.isclose(t[f"multi_in_rv_{tag}"][v], (s[ball] >= 2).mean()), (tag, v)
            assert np.isclose(t[f"touched_in_rv_{tag}"][v], (s[ball] > 1.001).mean()), (tag, v)
            assert np.isclose(t[f"streams_in_rv_{tag}"][v], s[ball].mean(dtype=float)), (tag, v)
    figure_numbers(t, a, b, s_ref, s_pair)
    answers.table("two PS-DTFE outputs", out, loose={"change": (1e-9, 1e-6)})       # (R_eff's among them)
    assert t["@multi_volume_pair"] > t["@multi_volume_ref"] and t["@touched_volume_pair"] == t["@touched_volume_ref"]


def t_script_rows():
    """plot_void_convergence.grid_rows / estimator_rows on the synthetic folder as a data root: the script's options
    and smoothing reach lamina (the same table as a direct run with them), and its dicts carry the table's numbers."""
    from argparse import Namespace
    import plot_void_convergence as pc
    from dtfelib import config, lamina as lam
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    config.BOX_SIZE, config.FIELD_RESOLUTION, config.CELL_SIZE = BOX, N, BOX / N        # the folder's frame, as the script sets it
    config.SMOOTHING_SIGMA_CELLS, config.SMOOTHING_SIGMA_MPC = SIGMA / (BOX / N), SIGMA
    config.FOOTPRINT_SIZE, config.VOID_GATE = footprint(), "none"
    # the footprint that goes with the smoothing is lamina's to choose, in the cells of the grid at hand; another is said
    assert lam.catalogue_args() == ["--smooth-mpc", repr(SIGMA), "--gate", "none"], lam.catalogue_args()
    config.FOOTPRINT_SIZE = footprint() + 2
    assert lam.catalogue_args() == ["--smooth-mpc", repr(SIGMA), "--footprint", str(footprint() + 2), "--gate", "none"], lam.catalogue_args()
    config.FOOTPRINT_SIZE = footprint()
    args = Namespace(sim="SIM", method="ps", prefix=None, data_root=TMP, match_sigma=MATCH, rv_range=[2.5, 5.0],
                     points=POINTS, n_boot=NBOOT, velocity=True)
    work = TMP / "script"
    work.mkdir(exist_ok=True)
    said = []
    g = pc.grid_rows(50, args, [2, 4], work, log=said.append)
    est = pc.estimator_rows(50, args, work, log=said.append)
    ref = TMP / "script_ref.h5"
    lamina(PS, "-o", ref, "--smooth-mpc", repr(SIGMA), "--footprint", footprint(), "--factors", 2, 4, "--points",
           POINTS, "--n-boot", NBOOT, "--match-sigma", MATCH)
    t = read_table(ref)
    assert [lev["n_grid"] for lev in g["levels"]] == [N, N // 2, N // 4], [lev["n_grid"] for lev in g["levels"]]
    assert g["sigma"] == SIGMA and g["box"] == BOX and g["levels"][0]["summary"] is None
    for L, lev in enumerate(g["levels"]):
        same(f"level{L} r_v", lev["r_v"], t[f"level{L}_r_v"])
        same(f"level{L} stack", lev["stack"]["density"]["mean"], t[f"level{L}_stack_density_mean"])
        same(f"level{L} v_r", lev["stack"]["v_r"]["mean"], t[f"level{L}_stack_v_r_mean"])
        if L:
            for k in ("ref", "test", "dist_mpc", "r_v_test"):
                same(f"level{L} {k}", lev["match"][k], t[f"level{L}_match_{k}"])
            assert lev["summary"]["n_matched"] == int(t[f"@level{L}_match_n_matched"])
    pair = TMP / "script_pair.h5"
    lamina(PS, "--pair", DT, "-o", pair, "--smooth-mpc", repr(SIGMA), "--footprint", footprint(), "--match-sigma", MATCH)
    tp = read_table(pair)
    assert est is not None and est["snap"] == 50 and est["sets"] == {"ps": "ps", "dtfe": "dtfe"}, said
    same("pair ref", est["match"]["ref"], tp["ref"])
    same("pair test", est["match"]["test"], tp["test"])
    same("pair r_v_dtfe", est["r_v_dtfe"], tp["r_v_pair"])
    same("pair pos", est["pos_ps"], tp["pos_ref_mpc"])
    assert est["summary"]["n_ref"] == int(tp["@n_ref"]) and est["box"] == BOX
    # the numbers the figure and the summary quote, made by lamina: dn/dlnR_v, the median R_v, the ratios, the peaks
    def abundance(r, edges):
        """The counts, the voids per Mpc^3 and per unit of ln R_v, and their Poisson errors."""
        n = np.histogram(r[np.isfinite(r)], bins=edges)[0]
        per = BOX ** 3 * np.log(edges[1:] / edges[:-1])
        return n, n / per, np.sqrt(n) / per
    edges = np.geomspace(0.3 * SIGMA, 30.0 * SIGMA, 16)
    for L, lev in enumerate(g["levels"]):
        d = lev["dn"]
        assert np.allclose(d["edges"], edges, rtol=1e-14, atol=0), (d["edges"], edges)
        cnt, dn, err = abundance(lev["r_v"], d["edges"])
        same(f"level{L} dn count", d["count"], cnt)
        same(f"level{L} dn", d["dn"], dn)
        same(f"level{L} dn err", d["err"], err)
        same(f"level{L} median", lev["r_v_median"], np.median(lev["r_v"]) if lev["r_v"].size else np.nan)
        for k in ("density", "v_r"):
            mean = lev["stack"][k]["mean"][0]
            mx, at = lev["stack"][f"{k}_max"]
            if np.isfinite(mean).any():
                assert mx == np.nanmax(mean) and at == lev["stack"]["bins"][int(np.nanargmax(mean))], (k, mx, at)
            else:
                assert np.isnan(mx) and np.isnan(at)
        if L:
            m = lev["match"]
            ok = m["test"] >= 0
            same(f"level{L} ratio", m["ratio"][ok], m["r_v_test"][ok] / m["r_v_ref"][ok])
            assert np.isnan(m["ratio"][~ok]).all()
    for key, r in (("dn_ps", est["r_v_ps"]), ("dn_dtfe", est["r_v_dtfe"])):
        cnt, dn, err = abundance(r, est[key]["edges"])
        same(f"pair {key}", est[key]["dn"], dn)
        same(f"pair {key} count", est[key]["count"], cnt)


def t_refusals():
    """A coarse catalogue refused without its options, --pair with grid options, a 2D grid, a missing output."""
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    p = lamina(PS, "--pair", DT, "-o", TMP / "x.h5", "--factors", 2, check_rc=False)
    assert p.returncode == 2 and "--pair matches two catalogues" in p.stderr, p.stderr
    p = lamina(PS, "-o", TMP / "x.h5", "--factors", 1, check_rc=False)
    assert p.returncode == 2 and "--factors must be 2 or more" in p.stderr, p.stderr
    p = lamina(PS, "-o", TMP / "x.h5", "--rv-range", 5, 2, check_rc=False)
    assert p.returncode == 2 and "--rv-range" in p.stderr, p.stderr
    p = lamina(TMP / "nowhere", "-o", TMP / "x.h5", check_rc=False)
    assert p.returncode == 1, (p.returncode, p.stderr)


def main():
    answers.check("block-averaged grids: catalogues, rows, matches, stacks", t_grid_levels)
    check("the coarse grids' light catalogues: the full ones' voids, never in their place", t_coarse_catalogues)
    check("the coarse velocity mass- or volume-weighted as the run log says", t_mass_weighted)
    check("the velocity's weighting from the run log's header, its command, or neither", t_weighting_said)
    check("a grid that does not fit in memory: its block averages take the first level's place", t_little_memory)
    answers.check("--pair: PS-DTFE against DTFE void by void", t_pair)
    answers.check("--pair: two PS-DTFE outputs' shapes and multi-stream shares", t_pair_streams)
    check("plot_void_convergence's rows: the script's options reach lamina; its dicts are the table's", t_script_rows)
    check("refusals", t_refusals)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
