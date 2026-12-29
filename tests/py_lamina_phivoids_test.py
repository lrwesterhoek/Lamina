#!/usr/bin/env python3
"""'lamina phi-voids' (the potential's maxima among the voids) against the Python plot_phi_delta computed it with
(tests/_phi_delta_ref.py, on pipeline.SnapshotProducts' smoothed contrast and potential), on a synthetic snapshot
folder (lognormal density, a header at z = 0.5):
  * the potential's maxima as SnapshotProducts.phi_maxima and 'lamina fields'; the catalogue's void centres;
  * the match (distances, fraction, median separation) and its band over the same uniform positions (numpy's
    default_rng(seed), draw for draw) exactly; the contrast at the maxima, its float32 mean and the Spearman rank
    correlation exactly, the p-value to the t distribution's rounding;
  * the stacked shell profile and its band over the same random cells to the float32 transforms' rounding, the same
    significant radius; --slices: the contrast's and the potential's planes at the maxima;
  * the default rule, a maximum in a void when within --match-rv times that void's radius R_v of its centre, against
    a brute-force numpy match (every maximum to every void), its band over the same uniform positions, the matched
    void (smallest d / R_v), the completeness over the voids with an R_v; --match-cells keeps the Python's rule;
  * other settings reach the table; the seed moves only the random bands;
  * the profile against a brute-force one in double (numpy transforms, the window at every mode) round a dense core whose
    high modes the smoothing does not empty: every value to 2e-7 of the contrast's rms, at one thread and at two; round
    spheres much wider than the box, to 1e-5 of the band;
  * the maxima taken from the catalogue are those searched here when the catalogue has none; a grid that does not fit in
    memory: the table of its 2^3 block averages, the voids in the same cells, a match distance given in the grid's own;
  * plot_phi_delta draws the table: its figures and its stats table, the numbers from lamina.
Usage:  python3 tests/py_lamina_phivoids_test.py      (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_phivoids_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")      # the Python products' caches: never the real cache folder
N, SIGMA, FOOTPRINT, BOX, Z = 64, 3.0, 5, 64.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"
DRAWS, RMAX, SHELLS, MATCH = 300, 12.0, 16, 6.0


def make_snapshot():
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(5)
    SNAP.mkdir(parents=True)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    rho = np.exp(1.3 * g / g.std())
    (rho / rho.mean()).astype(np.float32).tofile(SNAP / "ps_output.a_den")
    with h5py.File(SNAP / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = Z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / N ** 3 * 10.0, 0, 0, 0, 0])


make_snapshot()


def frame():
    """config set to the synthetic snapshot's frame and smoothing (as a script's --smooth would)."""
    from dtfelib import config
    config.FIELD_RESOLUTION, config.CELL_SIZE, config.BOX_SIZE = N, BOX / N, BOX
    config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE = SIGMA, FOOTPRINT
    config.SMOOTHING_SIGMA_MPC = SIGMA * BOX / N


def products():
    from dtfelib import pipeline
    frame()
    return pipeline.products(50, sim="SIM", method="ps", data_root=str(TMP))


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


def quiet(*_):
    pass


def table(*extra, seed=92, name="t.h5", match=MATCH, draws=DRAWS, rmax=RMAX, shells=SHELLS):
    """The table under the Python's rule (--match-cells 'match'), or with match=None lamina's default rule."""
    from dtfelib import lamina
    out = TMP / name
    rule = [] if match is None else ["--match-cells", repr(match)]
    lamina.run("phi-voids", SNAP / "ps_output", "-o", out, "--smooth-cells", repr(SIGMA), "--footprint",
               str(FOOTPRINT), "--seed", str(seed), *rule, "--null-draws", str(draws),
               "--rmax-mpc", repr(rmax), "--shells", str(shells), *extra, say=quiet)
    return lamina.read_table(out)


def by_radius(pts, centres, radii, f):
    """Brute force: for each point the void it lies deepest in (smallest d / R among d <= f R, periodic distances in
    cells, the first void on a tie) and that d / R; -1 and NaN where none. Voids without an R take no part."""
    ok = np.isfinite(radii) & (radii > 0)
    d = np.abs(pts[:, None, :] - centres[None, :, :].astype(float))
    d = np.where(d > N / 2, N - d, d)
    u = np.sqrt(np.sum(d * d, axis=2)) / np.where(ok, radii, np.nan)[None, :]
    u = np.where(ok[None, :] & (u <= f), u, np.inf)
    j = np.argmin(u, axis=1)
    best = u[np.arange(len(pts)), j]
    inside = np.isfinite(best)
    return np.where(inside, j, -1), np.where(inside, best, np.nan)


def reference(t, seed=92, match=MATCH, draws=DRAWS, rmax=RMAX, shells=SHELLS):
    """The old script's numbers (analyze_snapshot) from SnapshotProducts and the table's own catalogue."""
    import _phi_delta_ref as R
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr
    from dtfelib import lamina
    p = products()
    R.FIELD_RESOLUTION, R.CELL_SIZE = p.fs.grid_n, p.fs.meta.box_mpc / p.fs.grid_n
    R.MATCH_DIST_CELLS, R.NULL_DRAWS, R.PROFILE_RMAX_MPC, R.PROFILE_NBINS = match, draws, rmax, shells
    cat = lamina.read_catalogue(t["@catalogue"])
    pm = p.phi_maxima()
    phi_coords, phi_values = np.asarray(pm["coords"], dtype=int), np.asarray(pm["values"], dtype=float)
    void_coords = np.asarray(cat["coords"], dtype=int)
    delta = p.delta_smoothed
    rng = np.random.default_rng(seed)
    tree = cKDTree(void_coords.astype(float), boxsize=R.FIELD_RESOLUTION)
    out = {"phi_coords": phi_coords, "phi_values": phi_values, "void_coords": void_coords, "tree": tree,
           "delta": delta, "phi": p.phi}
    out["stats"] = R.match_statistics(phi_coords.astype(float), tree, len(void_coords))
    out["null"] = R.null_statistics(len(phi_coords), tree, rng)
    pc = phi_coords % R.FIELD_RESOLUTION
    dam = delta[pc[:, 0], pc[:, 1], pc[:, 2]]
    out["delta_at_max"] = dam
    out["dmean"] = float(np.mean(dam))
    out["frac_neg"] = float(np.mean(dam < 0))
    out["spear"] = spearmanr(phi_values, dam)
    out["radii"], out["profile"], out["lo"], out["hi"] = R.stacked_profiles(delta, phi_coords, rng)
    out["r_sig"] = R.significant_radius(out["radii"], out["profile"], out["lo"])
    return out


_T, _REF = {}, {}


def main_table():
    if "t" not in _T:
        _T["t"] = table("--slices")
        _REF["r"] = reference(_T["t"])
    return _T["t"], _REF["r"]


def t_points():
    need_lamina()
    from dtfelib import pipeline
    t, ref = main_table()
    assert t["@n_phi"] == len(ref["phi_coords"]) > 3, (t["@n_phi"], len(ref["phi_coords"]))
    assert np.array_equal(t["phi_maxima_coords"], ref["phi_coords"]), "the potential's maxima"
    err = float(np.max(np.abs(t["phi_maxima_values"] / ref["phi_values"] - 1)))
    assert err < 1e-6, f"the potential at its maxima differs by {err:.1e}"
    fl = pipeline.fields_of(products(), say=quiet)
    assert np.array_equal(fl["phi_maxima_coords"], t["phi_maxima_coords"]), "not the maxima 'lamina fields' finds"
    assert np.array_equal(fl["phi_maxima_values"], t["phi_maxima_values"]), "not the potential 'lamina fields' has"
    assert t["@n_voids"] == len(ref["void_coords"]) > 3 and np.array_equal(t["void_coords"], ref["void_coords"])
    assert t["@cell_mpc"] == BOX / N and t["@n_grid"] == N and t["@box_mpc"] == BOX


def t_match_as_python():
    need_lamina()
    t, ref = main_table()
    s, nl = ref["stats"], ref["null"]
    assert np.array_equal(t["distances_cells"], s["distances_cells"]), "the nearest-void distances"
    assert np.array_equal(t["matched"].astype(bool), s["matched"]), "the matched maxima"
    assert t["@match_fraction"] == s["match_fraction"] and t["@median_sep_mpc"] == s["median_sep_mpc"]
    assert 0 < s["match_fraction"] < 1, f"a match fraction of {s['match_fraction']} tests little"
    # the nearest void's index: only where two voids are equally near may cKDTree name another one
    d = ref["tree"].query(ref["phi_coords"].astype(float), k=2)[0]
    ties = d[:, 0] == d[:, 1]
    same = t["void_index"] == s["void_index"]
    assert np.all(same | ties), "a nearest void differs where none ties"
    if np.all(same):
        assert t["@completeness"] == s["completeness"], "the completeness"
    assert np.array_equal(t["null_fractions"], nl["fractions"]), "the null's match fractions"
    assert np.array_equal(t["null_medians_mpc"], nl["medians_mpc"]), "the null's median separations"
    for k in ("frac_lo", "frac_hi", "med_lo", "med_hi"):
        assert t[f"@{k}"] == nl[k], f"{k}: {t[f'@{k}']} vs {nl[k]}"


def t_contrast_as_python():
    need_lamina()
    t, ref = main_table()
    assert np.array_equal(t["delta_at_max"], ref["delta_at_max"].astype(float)), "the contrast at the maxima"
    assert t["@delta_at_max_mean"] == ref["dmean"] and t["@frac_neg"] == ref["frac_neg"]
    r, pv = float(ref["spear"].statistic), float(ref["spear"].pvalue)
    assert t["@spear_r"] == r, f"Spearman r {t['@spear_r']} vs {r}"
    assert abs(t["@spear_p"] / pv - 1) < 1e-9, f"Spearman p {t['@spear_p']} vs {pv}"


def t_profile_as_python():
    need_lamina()
    t, ref = main_table()
    assert np.array_equal(t["radii_mpc"], ref["radii"]), "the profile's radii"
    scale = float(np.std(ref["delta"]))
    for k, want in (("profile", ref["profile"]), ("profile_lo", ref["lo"]), ("profile_hi", ref["hi"])):
        err = float(np.max(np.abs(t[k] - want))) / scale
        assert err < 1e-5, f"{k} differs by {err:.1e} of the contrast's spread"
    assert np.isfinite(ref["r_sig"]) == np.isfinite(t["@r_sig"]) and (
        not np.isfinite(ref["r_sig"]) or t["@r_sig"] == ref["r_sig"]), (t["@r_sig"], ref["r_sig"])


def t_slices():
    need_lamina()
    t, ref = main_table()
    zs = np.unique(ref["phi_coords"][:, 2])
    assert np.array_equal(t["slice_z"], zs), "the planes' z"
    assert t["delta_slices"].dtype == np.float32 and t["delta_slices"].shape == (len(zs), N, N)
    for k, z in enumerate(zs):
        assert np.array_equal(t["delta_slices"][k], ref["delta"][:, :, z]), f"the contrast's plane z={z}"
        err = float(np.max(np.abs(t["phi_slices"][k] - ref["phi"][:, :, z])) / np.max(np.abs(ref["phi"])))
        assert err < 1e-6, f"the potential's plane z={z} differs by {err:.1e}"


def t_options():
    need_lamina()
    t = table(seed=7, name="o.h5", match=9.0, draws=120, rmax=10.0, shells=9)
    assert t["@seed"] == 7 and t["@match_cells"] == 9.0 and t["@null_draws"] == 120 and len(t["radii_mpc"]) == 9
    assert t["@match_rule"] == "cells" and np.isnan(t["@match_rv"]) and "match_void" not in t
    assert "delta_slices" not in t, "planes without --slices"
    ref = reference(t, seed=7, match=9.0, draws=120, rmax=10.0, shells=9)
    assert t["@match_fraction"] == ref["stats"]["match_fraction"]
    assert np.array_equal(t["null_fractions"], ref["null"]["fractions"])
    err = float(np.max(np.abs(t["profile_lo"] - ref["lo"]))) / float(np.std(ref["delta"]))
    assert err < 1e-5, f"the profile's band differs by {err:.1e}"


def t_match_by_radius():
    """The default rule: a maximum is in the void whose radius it lies deepest in (d <= f R_v), against brute force,
    the null band over the same uniform positions; the nearest-centre columns and everything else as before."""
    need_lamina()
    from dtfelib import lamina
    t_old, _ = main_table()
    fracs = []
    for f, name in ((1.0, "rv1.h5"), (0.5, "rv05.h5"), (0.3, "rv03.h5")):
        extra = () if f == 1.0 else ("--match-rv", repr(f))
        t = table(*extra, match=None, name=name)
        assert t["@match_rule"] == "rv" and t["@match_rv"] == f and np.isnan(t["@match_cells"]), name
        cat = lamina.read_catalogue(t["@catalogue"])
        centres, radii = np.asarray(cat["coords"], dtype=int), np.asarray(cat["r_v_cells"], dtype=float)
        ok = np.isfinite(radii) & (radii > 0)
        assert t["@n_voids_rv"] == int(ok.sum()) > 3, (t["@n_voids_rv"], int(ok.sum()))
        pts = t["phi_maxima_coords"].astype(float)
        j, u = by_radius(pts, centres, radii, f)
        assert np.array_equal(t["match_void"], j), f"{name}: the matched voids"
        assert np.array_equal(np.isnan(t["match_depth_rv"]), np.isnan(u)) and np.allclose(
            t["match_depth_rv"], u, rtol=1e-15, atol=0, equal_nan=True), f"{name}: d / R_v"
        assert np.array_equal(t["matched"].astype(bool), j >= 0), f"{name}: the matched maxima"
        frac = float(np.mean(j >= 0))
        assert t["@match_fraction"] == frac, (t["@match_fraction"], frac)
        hit = np.unique(j[j >= 0])
        assert t["@completeness"] == len(hit) / int(ok.sum()), (t["@completeness"], len(hit), int(ok.sum()))
        # the null: the same uniform positions (numpy default_rng(seed), first draws), the same rule
        rng = np.random.default_rng(92)
        n_phi = len(pts)
        upts = rng.uniform(0, N, size=(DRAWS * n_phi, 3))
        uj, _ = by_radius(upts, centres, radii, f)
        fr = np.mean((uj >= 0).reshape(DRAWS, n_phi), axis=1)
        assert np.array_equal(t["null_fractions"], fr), f"{name}: the null's match fractions"
        lo, hi = np.percentile(fr, [2.5, 97.5])
        assert t["@frac_lo"] == lo and t["@frac_hi"] == hi, (t["@frac_lo"], lo, t["@frac_hi"], hi)
        # the nearest-centre columns, the median separation, the contrast and the profile do not change with the rule
        for k in ("distances_cells", "void_index", "null_medians_mpc", "delta_at_max", "profile", "profile_lo"):
            assert np.array_equal(t[k], t_old[k]), f"{name}: {k} changed with the rule"
        for k in ("@median_sep_mpc", "@spear_r", "@r_sig", "@med_lo", "@med_hi"):
            assert t[k] == t_old[k] or (np.isnan(t[k]) and np.isnan(t_old[k])), f"{name}: {k}"
        fracs.append(frac)
    assert fracs == sorted(fracs, reverse=True) and any(0 < x < 1 for x in fracs), f"match fractions {fracs} test little"


def t_rule_options():
    need_lamina()
    from dtfelib import lamina
    for bad in (("--match-cells", "5", "--match-rv", "1"), ("--match-rv", "0"), ("--match-cells", "-1")):
        try:
            lamina.run("phi-voids", SNAP / "ps_output", "-o", TMP / "bad.h5", *bad, say=quiet)
        except Exception:
            continue
        raise AssertionError(f"{bad} was accepted")


def dense_snapshot():
    """The snapshot again with one cell of 3e4 times the mean: the smoothing's cut kernel then leaves modes everywhere."""
    d = TMP / "SIM" / "snapdir_051"
    if not d.is_dir():
        import shutil
        d.mkdir()
        shutil.copy(SNAP / "combined_050.hdf5", d / "combined_051.hdf5")
        rho = np.fromfile(SNAP / "ps_output.a_den", np.float32).reshape(N, N, N)
        rho[40, 21, 9] = 3e4
        (rho / rho.mean(dtype=float)).astype(np.float32).tofile(d / "ps_output.a_den")
    return d / "ps_output"


def brute_profile(t, d, seed, draws):
    """The stacked profile and its band from the smoothed contrast 'd': numpy's transforms in double, the window at every
    mode. And |k| along an axis, along the last one, and d's transform."""
    pm = t["phi_maxima_coords"]
    k, kz = 2 * np.pi * np.fft.fftfreq(N), 2 * np.pi * np.fft.rfftfreq(N)
    km = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    f = np.fft.rfftn(d.astype(float))
    rng = np.random.default_rng(seed)
    rng.uniform(0, N, (draws * len(pm), 3))
    cells = rng.integers(0, N, (draws * len(pm), 3))
    radii = t["radii_mpc"] / t["@cell_mpc"]
    at, null = [], []
    for r in radii:
        x = np.where(km > 0, km * r, 1.0)
        g = np.fft.irfftn(f * np.where(km > 0, 3 * (np.sin(x) - x * np.cos(x)) / x ** 3, 1.0), s=(N, N, N), axes=(0, 1, 2))
        at.append(g[tuple(pm.T)].mean())
        null.append(g[tuple(cells.T)].reshape(draws, len(pm)).mean(axis=1))
    vol = radii ** 3

    def shells_of(s):
        s = np.array(s)
        v = vol.reshape((-1,) + (1,) * (s.ndim - 1))
        return np.concatenate([s[:1], (v[1:] * s[1:] - v[:-1] * s[:-1]) / (v[1:] - v[:-1])])
    lo, hi = np.percentile(shells_of(null), [2.5, 97.5], axis=1)
    return {"profile": shells_of(at), "profile_lo": lo, "profile_hi": hi}, k, kz, f


def t_profile_truth():
    need_lamina()
    from dtfelib import lamina
    from scipy import ndimage
    root, sigma, draws, shells, seed = dense_snapshot(), 8.0, 60, 12, 5
    args = ["--smooth-cells", repr(sigma), "--footprint", "5", "--seed", str(seed), "--null-draws", str(draws),
            "--shells", str(shells), "--slices"]
    ts = []
    for threads in ("2", "1"):
        lamina.run("phi-voids", root, "-o", TMP / f"dense{threads}.h5", *args, "--rmax-mpc", "24", "--threads", threads, say=quiet)
        ts.append(lamina.read_table(TMP / f"dense{threads}.h5"))
    t = ts[0]
    rho = np.fromfile(str(root) + ".a_den", np.float32).reshape(N, N, N)
    mean = rho.mean()
    d = ndimage.gaussian_filter((rho - mean) / mean, sigma, mode="wrap")
    assert len(t["phi_maxima_coords"]) > 0, "no maximum"
    assert np.array_equal(t["delta_slices"][0], d[:, :, t["slice_z"][0]]), "the smoothed contrast"
    want, k, kz, f = brute_profile(t, d, seed, draws)
    rms = float(np.sqrt(np.mean(d.astype(float) ** 2)))
    high = np.maximum(np.maximum(abs(k)[:, None, None], abs(k)[None, :, None]), kz[None, None, :]) > 20 / sigma
    w = np.where((kz == 0) | (kz == np.pi), 1.0, 2.0)
    left = float(np.sqrt(np.sum(w * abs(f) ** 2 * high))) / N ** 3 / rms
    assert left > 1e-6, f"the modes beyond 20 / sigma hold {left:.1e} of the rms: the case tests little"
    for name in want:
        err = float(np.max(np.abs(t[name] - want[name]))) / rms
        assert err < 2e-7, f"{name} differs from the brute force by {err:.1e} of the rms"
        assert np.array_equal(ts[1][name], t[name]), f"{name} depends on the threads"
    # spheres up to forty boxes wide, whose window leaves little of the rms: to the digits of what is left
    lamina.run("phi-voids", root, "-o", TMP / "wide.h5", *args, "--rmax-mpc", repr(40 * BOX), say=quiet)
    t = lamina.read_table(TMP / "wide.h5")
    want = brute_profile(t, d, seed, draws)[0]
    for name in want:
        size = np.abs(want["profile_hi"] - want["profile_lo"])
        assert size[-1] < 1e-3 * rms, f"the widest shell's band is {size[-1] / rms:.1e} of the rms: the case tests little"
        err = float(np.max(np.abs(t[name] - want[name]) / size))
        assert err < 1e-5, f"{name} round spheres wider than the box differs from the brute force by {err:.1e} of the band"


def t_maxima_listed():
    """The catalogue's list of the maxima, and a search where it has none."""
    need_lamina()
    import h5py
    a = table(name="listed.h5")
    with h5py.File(a["@catalogue"], "r+") as f:
        assert np.array_equal(f["extrema/potential_maxima/coords"][()], a["phi_maxima_coords"])
        f.move("extrema/potential_maxima", "extrema/other_maxima")
    try:
        b = table(name="searched.h5")
    finally:
        with h5py.File(a["@catalogue"], "r+") as f:
            f.move("extrema/other_maxima", "extrema/potential_maxima")
    same_tables(a, b)


def same_tables(x, y):
    for key in x:
        if key.startswith("@"):
            assert key in ("@catalogue", "@output") or x[key] == y[key] or (x[key] != x[key] and y[key] != y[key]), key
        else:
            assert np.array_equal(x[key], y[key], equal_nan=x[key].dtype.kind == "f"), key


def t_little_memory():
    """A grid that does not fit in memory: to the last bit the table of an output that holds its 2^3 block averages; the
    grid itself where the blocks would be too coarse for the smoothing; refused with the memory it needs where that does not
    fit either."""
    need_lamina()
    import shutil

    from dtfelib import lamina
    averaged = TMP / "AVG" / "SIM" / "snapdir_050"
    averaged.mkdir(parents=True)
    shutil.copy(SNAP / "combined_050.hdf5", averaged)
    rho = np.fromfile(SNAP / "ps_output.a_den", np.float32).reshape(N // 2, 2, N // 2, 2, N // 2, 2)
    rho.mean(axis=(1, 3, 5), dtype=np.float64).astype(np.float32).tofile(averaged / "ps_output.a_den")

    def run(snap, free, *args):
        os.environ["LAMINA_FREE_GB"] = free
        try:
            lamina.run("phi-voids", snap / "ps_output", "-o", TMP / "little.h5", "--seed", "92", "--null-draws", "40", "--slices",
                       "--cache-dir", TMP / f"little{free}", *args, say=quiet)
        finally:
            del os.environ["LAMINA_FREE_GB"]
        return lamina.read_table(TMP / "little.h5")
    little = repr(4.003e9 / 2 ** 30)           # 29 bytes a cell beside 4e9 kept free: 32^3 cells fit, not 64^3
    for rule, half in (((), ()), (("--match-cells", "8"), ("--match-cells", "4"))):
        a = run(SNAP, little, "--smooth-cells", "8", *rule)
        b = run(averaged, "", "--smooth-cells", "4", *half)
        assert a["@n_grid"] == N // 2 and a["@cell_mpc"] == 2 * BOX / N and "_avg2" in a["@catalogue"], (a["@n_grid"], a["@catalogue"])
        assert a.pop("@coarsen") == 2 and set(a) == set(b) and a["@n_phi"] > 0 and a["@n_voids"] > 0, set(a) ^ set(b)
        same_tables(a, b)
    whole = run(SNAP, little, "--smooth-cells", "6")
    assert whole["@n_grid"] == N and "_avg" not in whole["@catalogue"] and "@coarsen" not in whole, whole["@catalogue"]
    same_tables(whole, run(SNAP, "", "--smooth-cells", "6"))
    try:
        run(SNAP, "0.001", "--smooth-cells", "6")
        raise AssertionError("ran without the memory it needs")
    except RuntimeError as e:
        assert f"of memory for a {N}^3 grid" in str(e) and "is available" in str(e), e


def t_seed():
    """The seed moves only the random bands, never the measured numbers."""
    need_lamina()
    a, b = table(seed=1, name="s1.h5"), table(seed=2, name="s2.h5")
    assert not np.array_equal(a["null_fractions"], b["null_fractions"]) or not np.array_equal(
        a["null_medians_mpc"], b["null_medians_mpc"])
    assert not np.array_equal(a["profile_lo"], b["profile_lo"])
    for k in ("distances_cells", "delta_at_max", "profile", "radii_mpc"):
        assert np.array_equal(a[k], b[k]), k
    for k in ("@match_fraction", "@median_sep_mpc", "@spear_r", "@delta_at_max_mean"):
        assert a[k] == b[k], k


def t_script():
    """plot_phi_delta draws the table: its figures and its stats table, the numbers lamina's."""
    need_lamina()
    import importlib
    import sys
    from dtfelib import config
    frame()
    out = TMP / "figs"
    config.figures_path = lambda name, *_: str(out / name)
    sys.modules.pop("plot_phi_delta", None)
    m = importlib.import_module("plot_phi_delta")
    m.OUTPUT_DIR = str(out / "extrema")
    m.NULL_DRAWS, m.PROFILE_RMAX_MPC, m.PROFILE_NBINS, m.MATCH_DIST_CELLS = DRAWS, RMAX, SHELLS, MATCH
    config.SNAPSHOT_TO_REDSHIFT = {"050": Z}
    r = m.analyze_snapshot("050", Z, Path(m.OUTPUT_DIR), sim="SIM", method="ps", data_root=str(TMP))
    assert r is not None, "the snapshot was skipped"
    t = table(seed=config.CORRELATION_SEED + 50, name="script.h5")
    assert r["stats"]["match_fraction"] == t["@match_fraction"] and r["n_phi"] == t["@n_phi"]
    assert r["null"]["frac_lo"] == t["@frac_lo"] and np.array_equal(r["profile"], t["profile"])
    snapdir = Path(m.OUTPUT_DIR) / f"snapshot_050_z{Z:.2f}"
    pngs = sorted(p.name for p in snapdir.glob("*.png"))
    assert f"phi_profile_snap050_z{Z:.2f}.png" in pngs and f"phi_top_hill_snap050_z{Z:.2f}_delta.png" in pngs, pngs
    assert all(sum(n.startswith("phi_max_slice_") and n.endswith(f"_{k}.png") for n in pngs) == t["@n_phi"] for k in ("delta", "potential")), pngs
    # the default rule (config's EXTREMA_MATCH_RV, no cell radius) reaches lamina as --match-rv
    m.MATCH_DIST_CELLS, m.MATCH_RV = config.EXTREMA_MATCH_DISTANCE_CELLS, config.EXTREMA_MATCH_RV
    assert m.MATCH_DIST_CELLS is None and m.match_args() == ["--match-rv", "1.0"], m.match_args()
    r = m.analyze_snapshot("050", Z, Path(m.OUTPUT_DIR), sim="SIM", method="ps", data_root=str(TMP))
    t = table(seed=config.CORRELATION_SEED + 50, name="script_rv.h5", match=None)
    assert r["stats"]["match_fraction"] == t["@match_fraction"] and r["stats"]["completeness"] == t["@completeness"]
    assert r["null"]["frac_hi"] == t["@frac_hi"]
    assert (m.CELL_SIZE, m.FOOTPRINT) == (t["@cell_mpc"], t["@footprint"]), "the voids by a plane: not in the table's cells"
    # a snapshot without grids is skipped
    assert m.analyze_snapshot("099", 0.0, Path(m.OUTPUT_DIR), sim="SIM", method="ps", data_root=str(TMP)) is None


for name, fn in list(globals().items()):
    if name.startswith("t_") and callable(fn):
        check(name, fn)
raise SystemExit(summary())
