#!/usr/bin/env python3
"""Tests for ./lamina convergence (src/analysis/tool_convergence.cc) against dtfelib/convergence.py, the numbers
plot_void_convergence.py computed itself, on a synthetic snapshot folder (lognormal density, a velocity grid, a
snapshot header at z = 0.5; PS-DTFE grids and a perturbed DTFE density) with catalogues under --python:
  * the block-averaged grids' catalogues equal convergence.build_catalog's (the same sigma in Mpc, the footprint for
    the sigma in the coarse cells), a factor that does not divide the grid is left out;
  * the distinct rows, the void-by-void match (nearest, distance, mutual) and its summary (match, match_summary);
  * the stacked density and radial-velocity profiles at every grid (stacked_profile), the coarse velocity volume- or
    mass-weighted as the run log says (block_average_velocity, io.run_velocity_weighting);
  * --pair: PS-DTFE against DTFE at the same grid, as estimator_rows.
Usage:  python3 tests/py_lamina_convergence_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, same_floats, setup, summary

TMP = Path(setup("lamina_convergence_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, BOX, Z = 96, 96.0, 0.5
SIGMA = 3.0                        # Mpc = cells of the full grid
SNAP = TMP / "SIM" / "snapdir_050"
PS, DT = SNAP / "ps_output", SNAP / "output"
POINTS, NBOOT, MATCH = 120, 60, 1.0
RHO = VEL = None


def make_snapshot():
    global RHO, RHO_DT, VEL_RAW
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
    # a smooth velocity field in code units (lamina and FieldSet scale it by a^0.5)
    VEL_RAW = np.stack([ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 3.0, mode="wrap") * 300.0
                        for _ in range(3)], axis=-1).astype(np.float32)
    VEL_RAW.tofile(f"{PS}.a_vel")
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


def frame():
    """config in the test box's frame (convergence.frame sets the grid, cell, sigma and footprint; the box here)."""
    from dtfelib import config
    config.BOX_SIZE, config.FIELD_RESOLUTION, config.CELL_SIZE = BOX, N, BOX / N
    config.SMOOTHING_SIGMA_CELLS, config.SMOOTHING_SIGMA_MPC = SIGMA / (BOX / N), SIGMA
    config.FOOTPRINT_SIZE = footprint()


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    ok = same_floats(a, b) if a.dtype.kind == "f" else np.array_equal(a, b)
    if not ok:
        bad = ~((a == b) | (np.isnan(a) & np.isnan(b))) if a.dtype.kind == "f" else a != b
        i = np.argwhere(bad)[0]
        raise AssertionError(f"{name} differs at {int(bad.sum())} of {a.size} (first {tuple(i)}: {a[tuple(i)]!r} vs "
                             f"{b[tuple(i)]!r})")


def vel_kms():
    """The velocity in km/s as FieldSet.load gives it: the float32 grid times float32(a^0.5) in float32."""
    return VEL_RAW * np.float32((1.0 / (1.0 + Z)) ** 0.5)


def check_level_stack(t, pre, cat, rows, n_level, rho, vel):
    from dtfelib import convergence as cv
    st = cv.stacked_profile(rho, cat, rows, n_level, BOX, [t["@rv_lo_mpc"], t["@rv_hi_mpc"]], velocity=vel, m=POINTS,
                            n_boot=NBOOT)
    assert int(t[f"@{pre}stack_count"]) == int(st["count"][0]), (pre, t[f"@{pre}stack_count"], st["count"])
    assert int(t[f"@{pre}stack_profiled"]) == st["profiled"] and int(t[f"@{pre}stack_dropped"]) == st["dropped"], pre
    for part in ("mean", "lo", "hi"):
        same(f"{pre}density {part}", t[f"{pre}stack_density_{part}"], st["density"][part])
        if vel is not None:
            same(f"{pre}v_r {part}", t[f"{pre}stack_v_r_{part}"], st["v_r"][part])
    return st


def check_match(t, pre, ref, ref_rows, n_ref, test, rows, n_test):
    from dtfelib import convergence as cv
    m = cv.match(ref, ref_rows, n_ref, test, rows, n_test, BOX, MATCH * SIGMA)
    s = cv.match_summary(m, SIGMA)
    for k in ("ref", "test", "test_rows"):
        same(f"{pre}{k}", t[f"{pre}{k}"], m[k])
    for k in ("dist_mpc", "r_v_ref", "r_v_test", "delta_ref", "delta_test"):
        same(f"{pre}{k}", t[f"{pre}{k}"], m[k])
    same(f"{pre}mutual", t[f"{pre}mutual"].astype(bool), m["mutual"])
    same(f"{pre}test_matched", t[f"{pre}test_matched"].astype(bool), m["test_matched"])
    for k in ("n_ref", "n_test", "n_matched", "n_mutual"):
        assert int(t[f"@{pre}{k}"]) == s[k], (pre, k, t[f"@{pre}{k}"], s[k])
    for k in ("frac_ref_unmatched", "frac_test_unmatched", "offset_med_mpc", "offset_med_sigma", "delta_diff_med"):
        same(f"{pre}{k}", t[f"@{pre}{k}"], s[k])
    same(f"{pre}ratio_pct", t[f"{pre}ratio_pct"], s["ratio_pct"])
    return m, s


def t_grid_levels():
    """The full grid and its 2^3 and 4^3 block averages (5 left out): catalogues, distinct rows, matches, stacks."""
    from dtfelib import convergence as cv, catalog
    frame()
    out = TMP / "grid.h5"
    p = grid_run(out)
    t = read_table(out)
    assert "factor 5" in p.stderr and "left out" in p.stderr, p.stderr[-400:]
    same("factors", t["factors"], [1, 2, 4])
    same("left out", t["factors_left_out"], [5])
    assert t["@velocity_weighting"] == "volume" and "no ps_output.runlog" in t["@velocity_weighting_why"], \
        t["@velocity_weighting_why"]
    assert t["@sigma_mpc"] == SIGMA and t["@n_levels"] == 3
    native = catalogue(t["@level0_catalogue"])
    ref_rows = cv.distinct_rows(native, N)
    same("level0 rows", t["level0_rows"], ref_rows)
    vel = vel_kms()
    check_level_stack(t, "level0_", native, ref_rows, N, RHO, vel)
    for L, f in ((1, 2), (2, 4)):
        pre = f"level{L}_"
        assert int(t[f"@{pre}factor"]) == f and int(t[f"@{pre}n_grid"]) == N // f
        assert t[f"@{pre}catalogue"].endswith(f"_avg{f}_py.h5"), t[f"@{pre}catalogue"]
        cat = catalogue(t[f"@{pre}catalogue"])
        # the catalogue: convergence.build_catalog of the block mean at the same sigma in Mpc
        ref = cv.build_catalog(cv.block_average(RHO, f), BOX, SIGMA)
        for k in ("coords", "delta_values", "well_resolved", "r_v_cells", "deep"):
            same(f"x{f} {k}", cat[k], ref[k])
        with cv.frame(N // f, BOX, SIGMA):
            from dtfelib import config
            assert int(t[f"@{pre}footprint_cells"]) == config.FOOTPRINT_SIZE, (t[f"@{pre}footprint_cells"], config.FOOTPRINT_SIZE)
        assert int(t[f"@{pre}n_minima"]) == len(ref["coords"])
        rows = cv.distinct_rows(cat, N // f)
        same(f"x{f} rows", t[f"{pre}rows"], rows)
        same(f"x{f} r_v", t[f"{pre}r_v"], catalog.r_v_mpc(cat)[rows])
        m, s = check_match(t, f"{pre}match_", native, ref_rows, N, cat, rows, N // f)
        assert s["n_matched"] > 0, s
        check_level_stack(t, pre, cat, rows, N // f, cv.block_average(RHO, f),
                          cv.block_average_velocity(vel, RHO, f, "volume"))


def t_mass_weighted():
    """A PS-DTFE run log without the volume-weighted moments line: the coarse velocity is the mass-weighted block
    mean; with the line, the plain mean again."""
    from dtfelib import convergence as cv
    frame()
    log = Path(f"{PS}.runlog")
    try:
        log.write_text("PS-DTFE run\nvelocity : mass\n")
        out = TMP / "mass.h5"
        grid_run(out, "--factors", 2)
        t = read_table(out)
        assert t["@velocity_weighting"] == "mass", t["@velocity_weighting_why"]
        cat = catalogue(t["@level1_catalogue"])
        rows = cv.distinct_rows(cat, N // 2)
        vel = vel_kms()
        check_level_stack(t, "level1_", cat, rows, N // 2, cv.block_average(RHO, 2),
                          cv.block_average_velocity(vel, RHO, 2, "mass"))
        plain = cv.stacked_profile(cv.block_average(RHO, 2), cat, rows, N // 2, BOX,
                                   [t["@rv_lo_mpc"], t["@rv_hi_mpc"]], velocity=cv.block_average(vel, 2), m=POINTS,
                                   n_boot=NBOOT)
        assert not np.array_equal(plain["v_r"]["mean"], t["level1_stack_v_r_mean"], equal_nan=True), \
            "the mass-weighted mean equals the plain one: the test field cannot tell them apart"
        log.write_text("PS-DTFE run\n  velocity moments  :  volume-weighted\n")
        grid_run(out, "--factors", 2)
        assert read_table(out)["@velocity_weighting"] == "volume"
        log.write_text("./dtfe_ps --ps-volume-weighted --grid 96\n")
        grid_run(out, "--factors", 2, "--no-velocity")
        t = read_table(out)
        assert t["@velocity_weighting"] == "" and "level1_stack_v_r_mean" not in t, sorted(t)[:8]
    finally:
        log.unlink(missing_ok=True)


def t_pair():
    """--pair: the PS-DTFE catalogue against the DTFE one at the same grid (estimator_rows)."""
    from dtfelib import convergence as cv, catalog
    frame()
    out = TMP / "pair.h5"
    lamina(PS, "--pair", DT, "-o", out, "--smooth-mpc", repr(SIGMA), "--footprint", footprint(), "--python",
           "--match-sigma", MATCH)
    t = read_table(out)
    ps, dt = catalogue(t["@catalogue"]), catalogue(t["@pair_catalogue"])
    assert t["@method"] == "ps" and t["@pair_method"] == "dtfe", (t["@method"], t["@pair_method"])
    ref_rows, rows = cv.distinct_rows(ps, N), cv.distinct_rows(dt, N)
    m, s = check_match(t, "", ps, ref_rows, N, dt, rows, N)
    assert 0 < s["n_matched"] < s["n_ref"] or s["n_matched"] == s["n_ref"] > 0, s
    same("r_v_pair", t["r_v_pair"], catalog.r_v_mpc(dt)[rows])
    same("pos_ref_mpc", t["pos_ref_mpc"], np.asarray(ps["coords"], float)[ref_rows] * (BOX / N))


def t_script_rows():
    """plot_void_convergence.grid_rows / estimator_rows on the synthetic folder as a data root: the script's options
    and smoothing reach lamina (the same table as a direct run with them), and its dicts carry the table's numbers."""
    from argparse import Namespace
    import plot_void_convergence as pc
    from dtfelib import lamina as lam
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    frame()
    assert lam.catalogue_args() == ["--smooth-mpc", repr(SIGMA), "--footprint", str(footprint())], lam.catalogue_args()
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
    from dtfelib import catalog
    edges = np.geomspace(0.3 * SIGMA, 30.0 * SIGMA, 16)
    for L, lev in enumerate(g["levels"]):
        d = lev["dn"]
        assert np.allclose(d["edges"], edges, rtol=1e-14, atol=0), (d["edges"], edges)
        dn, err, cnt = catalog.void_dn_dlnr(lev["r_v"], BOX, d["edges"])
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
        dn, err, cnt = catalog.void_dn_dlnr(r, BOX, est[key]["edges"])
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
    print("lamina convergence against dtfelib/convergence.py")
    check("block-averaged grids: catalogues, rows, matches, stacks", t_grid_levels)
    check("the coarse velocity mass- or volume-weighted as the run log says", t_mass_weighted)
    check("--pair: PS-DTFE against DTFE void by void", t_pair)
    check("plot_void_convergence's rows: the script's options reach lamina; its dicts are the table's", t_script_rows)
    check("refusals", t_refusals)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
