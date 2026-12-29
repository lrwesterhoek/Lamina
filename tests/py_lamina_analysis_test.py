#!/usr/bin/env python3
"""Tests for the compiled void analysis, ./lamina profiles and ./lamina environment (src/analysis/voids/void_stats), on a synthetic
snapshot folder (lognormal density, a smooth velocity field, stream counts, a snapshot header at z = 0.5):
  * profiles: the shell means against SciPy's interpolation at the shells' points, the interior single-stream fractions
    against a count of the cells, the stacks and their bootstrap bands against NumPy's, the HSW fits against SciPy's; a
    table of known profiles restacked: the fit finds their parameters, a flat one flows out as linear theory says;
  * environment: each criterion's measure against its integral over the shells, the flags against the measures, the summary
    (fractions, bootstrap band, agreement, per-type percentiles) against the flags; --centres measures given voids;
  * further grids (--fields), --overlay, --restack, --reuse, the header's cosmology;
  * every table against its stored numbers too (tests/_answers.py), with the rules of older catalogues (--python) and today's.
Usage:  python3 tests/py_lamina_analysis_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

import _plain_sums as plain
from _answers import Answers, shapes
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_analysis_", paths=("python", "python/plot"), mpl_agg=True))
answers = Answers("py_lamina_analysis_test", TMP)
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, SIGMA, FOOTPRINT, BOX, Z = 96, 3.0, 5, 96.0, 0.5
SNAP = TMP / "SIM" / "snapdir_050"
ROOT = SNAP / "ps_output"
REL = 1e-13
HSW = ("hsw_*",)         # the fits' numbers: as good as the optimiser's tolerance
SHAPES = shapes("b_over_a", "c_over_a", "e", "p", "*_over_a_?_pct", "e_?_pct", "p_?_pct")
FIELDS = {}              # the snapshot's grids, for the plain sums


def _smooth(rng, shape, s):
    from scipy import ndimage
    g = ndimage.gaussian_filter(rng.standard_normal(shape), s, mode="wrap")
    return g / g.std()


def make_snapshot():
    import h5py
    rng = np.random.default_rng(11)
    SNAP.mkdir(parents=True)
    rho = np.exp(1.2 * _smooth(rng, (N, N, N), 2.0))
    rho = (rho / rho.mean()).astype(np.float32)
    rho.tofile(f"{ROOT}.a_den")
    vel = np.stack([300.0 * _smooth(rng, (N, N, N), 3.0) for _ in range(3)], axis=-1).astype(np.float32)
    vel.tofile(f"{ROOT}.a_vel")
    streams = np.where(rho > 2.0, 3.0, 1.0).astype(np.float32)
    streams[rng.random((N, N, N)) < 0.02] = 1.0004          # within the tolerance: single stream
    streams.tofile(f"{ROOT}.a_streams")
    hidden = (rng.random((N, N, N)) < 0.01).astype(np.float32)
    noted = 2 * (rng.random((N, N, N)) < 0.05).astype(np.float32)           # bit 2: a note on the average, not another stream
    (hidden + noted).tofile(f"{ROOT}.a_hidden_streams")
    FIELDS.update(density=rho, velocity=vel * np.sqrt(1 / (1 + Z)), single=(np.abs(streams - 1) < 1e-3) & (hidden == 0))
    with h5py.File(SNAP / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = Z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / N ** 3 * 10.0, 0, 0, 0, 0])


make_snapshot()


def lamina(cmd, *args, rules=("--python",)):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), cmd, str(ROOT), "--smooth-cells", str(SIGMA), "--footprint", str(FOOTPRINT), *rules, *args]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, f"lamina {cmd} failed ({p.returncode}): {p.stderr.strip()[-600:]}"
    return p


def read_table(path):
    import h5py
    with h5py.File(path, "r") as f:
        t = {k: f[k][()] for k in f}
        t.update({f"@{k}": v for k, v in f.attrs.items()})
    return t


_CAT = {}


def catalogue():
    """The --python catalogue lamina built (the profiles run builds it)."""
    if _CAT:
        return _CAT
    import h5py
    files = sorted(SNAP.glob("ps_output.voids*_py.h5"))
    if not files:
        lamina("voids")
        files = sorted(SNAP.glob("ps_output.voids*_py.h5"))
    with h5py.File(files[0], "r") as f:
        _CAT.update({k: f["voids"][k][()] for k in f["voids"]})
    return _CAT


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    ok = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)
    if not ok:
        bad = ~((a == b) | (np.isnan(a) & np.isnan(b))) if a.dtype.kind == "f" else a != b
        i = np.argwhere(bad)[0]
        raise AssertionError(f"{name} differs at {int(bad.sum())} of {a.size} (first {tuple(i)}: {a[tuple(i)]!r} vs "
                             f"{b[tuple(i)]!r})")


def close(name, a, b, rel=REL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{name}: NaN in other places"
    f = np.isfinite(a)
    err = np.max(np.abs(a[f] - b[f]) / np.maximum(np.abs(b[f]), 1e-300)) if f.any() else 0.0
    assert err <= rel, f"{name} differs by {err:.2e} (relative)"


def stacked(c, values, n_boot=200):
    """The mean of 'values' over the voids of each radius bin of the table, with its bootstrap band; NaN below 5 voids."""
    draw, out = np.random.default_rng(0), []
    for lo, hi in zip(c["edges"], c["edges"][1:]):
        sel = (c["r_mpc"] >= lo) & (c["r_mpc"] < hi)
        some = [v[sel] for v in values]
        out.append([np.stack([v.mean(axis=0), *plain.band(v, n_boot, draw)]) if sel.sum() >= 5 else np.full((3, v.shape[1]), np.nan)
                    for v in some])
    return [np.stack(bins, axis=1) for bins in zip(*out)]           # per quantity (mean / lo / hi, bin, shell)


def t_profiles():
    """The shells' means are the interpolated grids' at 400 points of a sphere (the single-stream cells' share: of the cells the
    points lie in), the interior shares are counts of cells, the stacks NumPy's."""
    out = TMP / "prof.h5"
    lamina("profiles", "-o", str(out))
    c, cat = read_table(out), catalogue()
    assert len(c["index"]) >= 15, f"only {len(c['index'])} voids profiled: the test field is too small"
    sample = cat["well_resolved"].astype(bool) & np.isfinite(cat["r_v_cells"]) & cat["distinct"].astype(bool)
    same("index", c["index"], np.flatnonzero(sample & (3 * cat["r_v_cells"] <= N / 2)))
    same("edges", c["edges"], [0, 7.5, 10.5, 15, 16])                 # 2.5, 3.5, 5 smoothing lengths, a sixth of the box
    at, r = cat["coords"][c["index"]], c["r_mpc"] / (BOX / N)
    close("r_mpc", r, cat["r_v_cells"][c["index"]])
    for k, order in (("density", 1), ("velocity", 1), ("single", 0)):
        want = plain.shells(FIELDS[k], at, r[:, None] * c["bins"], 400, order).mean(-1)
        near(f"profile {k}", c["profile_" + {"velocity": "v_r"}.get(k, k)], want, 1e-6)
    single = [[plain.within(FIELDS["single"], x, q * s).mean() for q in (0.5, 1.0)] for x, s in zip(at, r)]
    close("interior single-stream shares", c["single_interior"], single)
    close("the box's", c["@single_box"], FIELDS["single"].mean())
    assert (c["count"] >= 5).sum() >= 2, f"too few stacked bins: {c['count']}"
    fields = ("density", "v_r", "single")
    for k, want in zip(fields, stacked(c, [c[f"profile_{k}"] for k in fields])):
        close(f"stack of {k}", np.stack([c[f"{k}_{q}"] for q in ("mean", "lo", "hi")]), want)
    answers.table("profiles", out, HSW, loose=shapes())
    answers.hold("profiles, HSW fits", {k: c[k] for k in ("hsw_ok", "hsw_constrained", "hsw_at_bound", "hsw_params", "hsw_chi2_dof")}, 1e-4)


def near(name, a, b, tol=1e-5):
    """Within tol of the largest value: an integral over the shells in lamina's 4000 steps against the exact one."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)), f"{name}: {a} vs {b}"
    assert np.nanmax(np.abs(a - b)) <= tol * np.nanmax(np.abs(b)), f"{name}: {a} vs {b}"


def hsw(x, delta_c, r_s, alpha, beta):
    """The void profile of Hamaus, Sutter & Wandelt (2014), delta at x = r / R_v."""
    return delta_c * (1 - (x / r_s) ** alpha) / (1 + x ** beta)


def linear_v_r(c, i, z=Z):
    """Linear theory's -(1/3) f H a r Delta(<r) of the stacked density of bin i at the bin's mean radius, km/s."""
    sel = (c["r_mpc"] >= c["edges"][i]) & (c["r_mpc"] < c["edges"][i + 1])
    a, h, f = plain.background(z)
    return -f * h * a / 3 * c["bins"] * c["r_mpc"][sel].mean() * plain.enclosed(c["bins"], c["density_mean"][i])


def t_fits_and_linear():
    from scipy.optimize import curve_fit
    if not (TMP / "prof.h5").is_file():
        t_profiles()
    c = read_table(TMP / "prof.h5")
    assert c["hsw_ok"].any(), "no fit to compare"
    x = c["bins"]
    for i, (lo, hi) in enumerate(zip(c["edges"], c["edges"][1:])):
        v = c["profile_density"][(c["r_mpc"] >= lo) & (c["r_mpc"] < hi)] - 1
        assert bool(c["hsw_ok"][i]) == (len(v) >= 5), (i, len(v))
        if len(v) < 5:
            assert np.isnan(c["v_r_linear"][i]).all()
            continue
        near(f"linear v_r, bin {i}", c["v_r_linear"][i], linear_v_r(c, i))
        y, e = v.mean(axis=0), v.std(axis=0, ddof=1) / np.sqrt(len(v))
        e = np.maximum(e, 1e-3 * np.ptp(y))
        want, cov = curve_fit(hsw, x, y, p0=(np.clip(y[0], -0.999, 4.999), 0.9, 2, 8), sigma=e, absolute_sigma=True,
                              bounds=((-1, 0.05, 0.1, 0.5), (0, 5, 20, 40)), maxfev=20000)
        chi2 = (((hsw(x, *want) - y) / e) ** 2).sum() / (len(x) - 4)
        # the same minimum: chi2 no worse than SciPy's, the parameters to the fit's own tolerance
        assert c["hsw_chi2_dof"][i] <= chi2 * (1 + 1e-6) + 1e-12, f"bin {i}: chi2/dof {c['hsw_chi2_dof'][i]}, SciPy's {chi2}"
        assert np.allclose(c["hsw_params"][i], want, rtol=2e-3, atol=1e-4), f"bin {i}: {c['hsw_params'][i]}, SciPy's {want}"
        error = np.sqrt(np.diag(cov))
        free = (want - (-1, 0.05, 0.1, 0.5) > 1e-4 * np.array([1, 4.95, 19.9, 39.5])) & ((0, 5, 20, 40) - want > 1e-4 * np.array([1, 4.95, 19.9, 39.5]))
        assert bool(c["hsw_constrained"][i]) == (free.all() and (error < abs(want)).all()), f"bin {i}: {want} +- {error}"
        if c["hsw_constrained"][i]:
            assert np.allclose(c["hsw_errors"][i], error, rtol=2e-2), f"bin {i}: errors {c['hsw_errors'][i]}, SciPy's {error}"


def t_known_profiles():
    """40 voids of one HSW profile with noise, 3 more (too few for a fit) and 6 flat ones in a table, restacked: the fit finds the
    profile's parameters within 4 of its errors; a flat profile of 0.3 flows out at (1/3) f H a r 0.7 at any redshift."""
    import h5py
    import shutil
    if not (TMP / "prof.h5").is_file():
        t_profiles()
    x = read_table(TMP / "prof.h5")["bins"]
    true, draw = np.array([-0.82, 0.93, 2.4, 8.5]), np.random.default_rng(7)
    density = 1 + hsw(x, *true) + draw.normal(0, 0.05, (43, len(x)))
    known, r = np.concatenate([density, np.full((6, len(x)), 0.3)]), np.repeat([5.0, 12.0, 25.0], [40, 3, 6])
    for z in (0.0, 1.0, 5.0):
        shutil.copy(TMP / "prof.h5", TMP / "known.h5")
        with h5py.File(TMP / "known.h5", "r+") as f:
            for k in [k for k in f if k.startswith("profile_") or k in ("index", "r_mpc", "r_v_mpc", "r_eff_mpc", "delta_c", "single_interior")]:
                del f[k]
            f["profile_density"] = known
            f["profile_v_r"] = np.zeros_like(known)
            for k in ("r_mpc", "r_v_mpc", "r_eff_mpc", "delta_c"):
                f[k] = r
            f["index"] = np.arange(len(r))
            f.attrs["redshift"] = z
        p = subprocess.run([str(LAMINA), "profiles", "--restack", str(TMP / "known.h5"), "-o", str(TMP / "refit.h5"), "--edges", "0", "10", "20", "30"],
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-600:]
        c = read_table(TMP / "refit.h5")
        assert list(c["count"]) == [40, 3, 6] and list(c["hsw_ok"].astype(bool))[:2] == [True, False] and np.isnan(c["hsw_params"][1]).all(), c["count"]
        assert c["hsw_constrained"][0] and (abs(c["hsw_params"][0] - true) < 4 * c["hsw_errors"][0]).all(), (c["hsw_params"][0], c["hsw_errors"][0])
        assert 0.3 < c["hsw_chi2_dof"][0] < 2.5 and c["hsw_mean_r_mpc"][0] == 5, c["hsw_chi2_dof"]
        a, h, f = plain.background(z)
        near(f"outflow at z = {z}", c["v_r_linear"][2], f * h * a / 3 * x * 25 * 0.7)


def t_r_eff_and_options():
    out = TMP / "prof_reff.h5"
    lamina("profiles", "-o", str(out), "--radius", "r_eff", "--n-boot", "50", "--edges", "0", "4", "8", "12")
    c, cat = read_table(out), catalogue()
    r = c["r_mpc"] / (BOX / N)
    close("R_eff = (a b c)^(1/3)", c["r_mpc"], np.prod(cat["semi_axes"][c["index"]].astype(float), axis=1) ** (1 / 3), 1e-6)
    close("profile density (r_eff)", c["profile_density"], plain.shells(FIELDS["density"], cat["coords"][c["index"]], r[:, None] * c["bins"], 400).mean(-1), 1e-6)
    close("stack (r_eff)", np.stack([c["density_mean"], c["density_lo"], c["density_hi"]]),
          stacked(c, [c[f"profile_{k}"] for k in ("density", "v_r", "single")], 50)[0])
    assert "hsw_params" not in c, "a fit in r / R_eff"
    answers.table("profiles --radius r_eff", out, loose={**shapes(), **{name: (1e-4, 1e-9) for name in ("r_mpc", "density_*", "v_r_*", "profile_*")}})
    # the catalogue was reused, and nothing but it and the tables was written
    names = sorted(p.name for p in SNAP.iterdir())
    assert sum(n.startswith("ps_output.voids") for n in names) == 1, names
    for definition in ("ridge", "delta08"):                 # the other radii of the catalogue
        lamina("profiles", "-o", str(out), "--n-boot", "50", "--definition", definition)
        c = read_table(out)
        close(f"R_v, {definition}", c["r_mpc"], cat[f"r_v_{definition}_cells"][c["index"]] * (BOX / N))
        answers.table(f"profiles --definition {definition}", out, HSW, loose=shapes())
    # today's rules: other radii, the same kind of table
    lamina("profiles", "-o", str(out), "--n-boot", "50", rules=())
    answers.table("profiles, today's rules", out, HSW)


CRITERIA = ("velocity", "density_smoothed", "density_raw")
MEASURE = {"velocity": "v_shell_norm", "density_smoothed": "delta_smoothed_enclosed", "density_raw": "delta_enclosed"}


def measures(centres, r):
    """The three criteria at centres (cells) with radii R_v (cells): the mean radial velocity between 2 and 3 R_v over aH R_v, the
    contrast enclosed by 3 R_v of the density smoothed with SIGMA, by 2 R_v of the raw one; 300 points a shell, NaN where the shells
    reach beyond half the box. And the raw profile."""
    from scipy import ndimage
    rho = FIELDS["density"].astype(float)
    smooth = 1 + ndimage.gaussian_filter(rho / rho.mean() - 1, SIGMA, mode="wrap")
    x = np.linspace(2, 3, 11)
    w = x ** 2 * np.r_[0.5, np.ones(9), 0.5]
    v = (plain.shells(FIELDS["velocity"], centres, r[:, None] * x, 300).mean(-1) * w).sum(-1) / w.sum()
    x2, x3 = np.linspace(0.05, 2, 40), np.linspace(0.075, 3, 40)
    raw, soft = (plain.shells(g, centres, r[:, None] * q, 300).mean(-1) for g, q in ((rho, x2), (smooth, x3)))
    v[3 * r > N / 2], soft[3 * r > N / 2] = np.nan, np.nan
    a, h, _ = plain.background(Z)
    return {"v_shell_kms": v, "v_shell_norm": v / (a * h * r * BOX / N), "delta_smoothed_enclosed": plain.enclosed(x3, soft)[:, -1],
            "delta_enclosed": plain.enclosed(x2, raw)[:, -1]}, raw


def t_environment():
    cat = catalogue()
    for criterion in ("velocity", "density-raw"):
        out, name = TMP / f"env_{criterion}.h5", criterion.replace("-", "_")
        lamina("environment", "-o", str(out), "--criterion", criterion)
        c = read_table(out)
        assert len(c["index"]) >= 15, f"only {len(c['index'])} voids typed"
        r = cat["r_v_cells"][c["index"]]
        want, raw = measures(cat["coords"][c["index"]], r)
        close(f"{criterion}: profile", c["profile"], raw, 1e-6)
        for k, v in want.items():
            near(f"{criterion}: {k}", c[k], v)
        near(f"{criterion}: enclosed profile", c["profile_enclosed"], plain.enclosed(c["bins"], c["profile"]), 1e-4)
        # a void in a cloud: infall, or an overdense surrounding; compared where both could be measured
        flags = {k: (c[MEASURE[k]] < 0) if k == "velocity" else (c[MEASURE[k]] > 0) for k in CRITERIA}
        known = {k: np.isfinite(c[MEASURE[k]]) for k in CRITERIA}
        for k in CRITERIA:
            same(f"{criterion}: vic_{k}", c[f"vic_{k}"].astype(bool), flags[k])
            assert c[f"@f_vic_{k}"] == flags[k][known[k]].mean() and c[f"@n_{k}"] == known[k].sum(), f"f_vic_{k}"
        for i, k in enumerate(CRITERIA):
            for other in CRITERIA[i + 1:]:
                both = known[k] & known[other]
                assert c[f"@agree_{k}__{other}"] == (flags[k] == flags[other])[both].mean() and c[f"@agree_{k}__{other}_n"] == both.sum(), (k, other)
        vic = flags[name]
        same(f"{criterion}: vic", c["vic"].astype(bool), vic)
        assert (c["@n"], c["@n_S"], c["@n_R"]) == (len(vic), vic.sum(), (~vic).sum()), criterion
        same(f"{criterion}: f_vic", [c["@f_vic"], c["@f_vic_lo"], c["@f_vic_hi"]], [vic.mean(), *plain.band(vic, 1000, np.random.default_rng(0), np.mean)])
        for t, sel in (("R", ~vic), ("S", vic)):
            assert sel.any(), f"{criterion}: no {t} voids to average"
            for k in ("profile", "profile_enclosed"):
                same(f"{criterion}: {k}_mean_{t}", c[f"{k}_mean_{t}"], np.nanmean(c[k][sel], axis=0))
            for k in ("r_v_mpc", "delta_c", "delta_enclosed", "delta_smoothed_enclosed", "v_shell_norm", "e", "p", "c_over_a"):
                close(f"{criterion}: {k}_{t}_pct", c[f"{k}_{t}_pct"], np.nanpercentile(c[k][sel], [16, 50, 84]))
        answers.table(f"environment, {criterion}", out, loose=SHAPES)


def t_centres():
    """classify_tracks' use: the given centres measured by the criterion's grid alone (and the raw density); a centre
    without an R_v takes its nearest catalogue void's within the match distance, one too far stays untyped."""
    cat = catalogue()
    rows = np.nonzero(cat["distinct"].astype(bool))[0][:6]
    centres = (cat["coords"][rows] + 0.5) / N
    r_v = cat["r_v_cells"][rows] * (BOX / N)
    given_rv = np.array(r_v, dtype=float)
    match = np.full(len(rows), np.nan)
    given_rv[1], match[1] = np.nan, 0.05 * BOX              # matched: its own void, the crossing R_v
    centres[2] = (centres[2] + 0.007) % 1.0
    given_rv[2], match[2] = np.nan, 1e-6                    # no void that near: untyped
    centres[3] = (centres[3] + 0.013) % 1.0                 # off-centre, no match_mpc: --match-frac 0.05
    given_rv[3] = np.nan
    given_rv[4] = 0.4 * BOX                                 # its shells beyond half the box: untyped
    txt = TMP / "centres.txt"
    txt.write_text("".join(f"{float(a)!r} {float(b)!r} {float(c)!r} {float(r)!r}" + ("" if np.isnan(m) else f" {float(m)!r}")
                           + "\n" for (a, b, c), r, m in zip(centres, given_rv, match)))
    away = np.abs((cat["coords"][:, None] + 0.5) / N - centres[None])
    nearest = np.argmin((np.minimum(away, 1 - away) ** 2).sum(-1), axis=0)
    want_rv = given_rv.copy()
    want_rv[[1, 3]] = cat["r_v_cells"][nearest[[1, 3]]] * (BOX / N)
    assert nearest[1] == rows[1] and np.isfinite(want_rv[3]), (nearest, rows, want_rv)
    for criterion in CRITERIA:
        out = TMP / f"env_centres_{criterion}.h5"
        lamina("environment", "-o", str(out), "--criterion", criterion.replace("_", "-"), "--centres", str(txt),
               "--match-frac", "0.05")
        c = read_table(out)
        same(f"{criterion}: given R_v", c["given_r_v_mpc"], want_rv)
        # typed: with a radius, and shells (to 2 R_v in the raw density, else to 3) within half the box
        keep = np.flatnonzero(want_rv * (2 if criterion == "density_raw" else 3) <= BOX / 2)
        assert {1, 3} <= set(keep) and not {2, 4} & set(keep), keep
        want, raw = measures(centres[keep] * N - 0.5, want_rv[keep] / (BOX / N))
        same(f"{criterion}: index", c["index"], keep)
        close(f"{criterion}: profile", c["profile"], raw, 1e-6)
        for k in CRITERIA:
            if k in (criterion, "density_raw"):
                near(f"{criterion}: {k}", c[MEASURE[k]], want[MEASURE[k]])
            else:
                assert np.isnan(c[MEASURE[k]]).all(), f"{criterion}: only the criterion's grid is read"
        m = c[MEASURE[criterion]]
        same(f"{criterion}: vic", c["vic"].astype(bool), m < 0 if criterion == "velocity" else m > 0)
        answers.table(f"environment --centres, {criterion}", out, loose=SHAPES)


def t_overlay_and_restack():
    if not (TMP / "prof.h5").is_file():
        t_profiles()
    base = read_table(TMP / "prof.h5")
    i = int(np.argmax(base["count"]))                       # the fullest radius bin, so the overlay is stacked
    lo, hi = float(base["edges"][i]), float(base["edges"][i + 1])
    out = TMP / "prof_overlay.h5"
    lamina("profiles", "-o", str(out), "--overlay", repr(lo), repr(hi), "--n-boot", "120")
    c = read_table(out)
    for k in ("index", "r_mpc", "profile_density", "profile_v_r", "single_interior", "hsw_params"):
        same(f"{k} (with --overlay)", c[k], base[k])
    # each void's v_r in its own Hubble flow, a H r; the interior shares' own draws
    sel = (c["r_mpc"] >= lo) & (c["r_mpc"] < hi)
    a, h, f = plain.background(Z)
    assert sel.sum() >= 5 and c["@overlay_count"] == sel.sum(), (c["@overlay_count"], sel.sum())
    same("overlay edges", c["overlay_edges"], [lo, hi])
    draw = np.random.default_rng(0)
    for k, v in (("density", c["profile_density"]), ("v_r", c["profile_v_r"] / (a * h * c["r_mpc"][:, None])), ("single", c["profile_single"])):
        close(f"overlay {k}", np.stack([c[f"overlay_{k}_{q}"] for q in ("mean", "lo", "hi")]), np.stack([v[sel].mean(axis=0), *plain.band(v[sel], 120, draw)]), 1e-12)
    near("overlay v_lin", c["overlay_v_lin"], -f / 3 * c["bins"] * plain.enclosed(c["bins"], c["overlay_density_mean"]))
    same("overlay ratio x", c["overlay_ratio_x"], [0.5, 1.0])
    at = lambda v: np.interp([0.5, 1.0], c["bins"], v)       # noqa: E731
    close("overlay v_r / v_lin", c["overlay_ratio"], np.stack([at(c[f"overlay_v_r_{q}"]) / at(c["overlay_v_lin"]) for q in ("mean", "lo", "hi")], axis=1), 1e-12)
    draw, inside = np.random.default_rng(0), c["single_interior"][sel]
    close("overlay interior", c["overlay_interior"], [[inside[:, j].mean(), *plain.band(inside[:, j], 120, draw)] for j in range(2)])
    answers.table("profiles --overlay", out, HSW, loose=shapes())
    # a restack of the saved per-void profiles with the same options is the same table, without grids or catalogue
    re = TMP / "prof_restack.h5"
    p = subprocess.run([str(LAMINA), "profiles", "--restack", str(out), "-o", str(re), "--overlay", repr(lo), repr(hi),
                        "--n-boot", "120"], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-600:]
    r = read_table(re)
    assert r["@restacked_from"] == str(out), r["@restacked_from"]
    for k, v in c.items():
        assert k in r, f"{k} missing from the restack"
        if k.startswith("@"):
            assert np.array_equal(np.asarray(r[k]), np.asarray(v)), f"{k}: {r[k]!r} vs {v!r}"
        else:
            same(f"restack {k}", r[k], v)
    # a restack with other bins: the per-void rows stay, the stacks follow the new edges
    re2 = TMP / "prof_restack2.h5"
    p = subprocess.run([str(LAMINA), "profiles", "--restack", str(out), "-o", str(re2), "--edges", "0", repr(hi), "40"],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-600:]
    r2 = read_table(re2)
    same("restack edges", r2["edges"], [0.0, hi, 40.0])
    same("restack rows", r2["profile_density"], c["profile_density"])
    assert "overlay_edges" not in r2
    want = stacked(r2, [r2[f"profile_{k}"] for k in ("density", "v_r", "single")])[0]
    close("restack density", np.stack([r2[f"density_{q}"] for q in ("mean", "lo", "hi")]), want)
    for flag in ("--radius r_eff", "--sample deep", "--definition ridge", "--points 100", "--smooth-mpc 8", "--smooth-cells 4", "--footprint 21", "--coarsen 2",
                 "--smoothing fourier", "--gate ellipsoid", "--box-mpc 200", "--python"):
        p = subprocess.run([str(LAMINA), "profiles", "--restack", str(out), "-o", str(TMP / "x.h5"), *flag.split()],
                           capture_output=True, text=True)
        assert p.returncode == 2 and "--restack" in p.stderr, (flag, p.returncode, p.stderr)
    assert c["hsw_at_bound"].shape == c["hsw_params"].shape, c["hsw_at_bound"].shape


def shells_of(grid, c):
    """The mean and the median of 'grid' over the 400 points of each shell of the table's voids."""
    v = plain.shells(grid, (catalogue()["coords"][c["index"]] + 0.5) * len(grid) / N - 0.5, c["r_mpc"][:, None] / (BOX / len(grid)) * c["bins"], 400)
    return v.mean(axis=-1), np.median(v, axis=-1)


def t_fields():
    """--fields: each grid's shell means and medians, the dispersion's in (km/s)^2 at z = 0.5; stacked as the density is, and as
    the median over the voids, which stays 0 where most voids have a shell of zeros; the rest of the table does not move.
    --restack keeps them; --reuse takes them from a table that has the same ones."""
    from dtfelib import io
    if not (TMP / "prof.h5").is_file():
        t_profiles()
    base = read_table(TMP / "prof.h5")
    rng = np.random.default_rng(12)
    rho = np.fromfile(f"{ROOT}.a_den", np.float32).reshape(N, N, N)
    heat, cold = np.exp(2 * _smooth(rng, (N, N, N), 2.0)), rho < 1
    made = {"a_gasTemp": 1e5 * rho * heat, "a_velDisp": np.where(cold, 0, 900 * rho * heat).astype(np.float32)}      # (the first in double precision)
    names = ("gas_temperature", "dispersion", "potential")

    def potential():
        p = subprocess.run([str(LAMINA), "meanfield", "--no-defaults", "--force", "--extra", "potential", str(ROOT)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-600:]
        return np.fromfile(f"{ROOT}.a_phi", np.float32).reshape(N, N, N)
    try:
        for suffix, g in made.items():
            g.tofile(f"{ROOT}.{suffix}")
            os.utime(f"{ROOT}.{suffix}", (1e9, 1e9))
        disp = io.FieldSet(SNAP, method="ps").load("dispersion")
        assert np.allclose(disp, made["a_velDisp"] / (1 + Z), rtol=1e-6) and disp.dtype == np.float32
        grids = dict(zip(names, (made["a_gasTemp"].astype(np.float32), disp, potential())))
        out = TMP / "prof_fields.h5"
        p = lamina("profiles", "-o", str(out), "--fields", ",".join(names[:2]) + ", gas_density," + names[2])
        assert "no gas_density grid, left out" in p.stderr, p.stderr[-600:]
        c = read_table(out)
        for k, v in base.items():
            if k != "@made_from":
                same(f"{k} (with --fields)", c[k], v) if isinstance(v, np.ndarray) else same(k, [c[k]], [v])
        parts = ("mean", "lo", "hi", "median", "median_lo", "median_hi")
        assert set(c) - set(base) == {f"{k}_{q}" for k in names for q in parts} | {f"profile_{k}{q}" for k in names for q in ("", "_median")} \
            | {f"@{k}_{q}" for k in names for q in ("label", "unit", "log", "box")} | {"@fields"}, set(c) ^ set(base)
        assert c["@fields"] == ",".join(names) and [c[f"@{k}_log"] for k in names] == [1, 1, 0], c["@fields"]
        assert c["@dispersion_unit"] == "(km/s)²" and c["@gas_temperature_unit"] == "K", c["@dispersion_unit"]
        edges, r = c["edges"], c["r_mpc"]
        for k, g in grids.items():
            mean, median = shells_of(g, c)
            assert np.allclose(c[f"profile_{k}"], mean, rtol=1e-9, atol=1e-9 * g.std()), f"{k}: shell means"
            assert np.allclose(c[f"profile_{k}_median"], median, rtol=1e-9, atol=1e-9 * g.std()), f"{k}: shell medians"
            assert abs(c[f"@{k}_box"] - g.mean(dtype=np.float64)) < 1e-9 * g.std(), f"{k}: the box's mean"
            close(f"{k}: stack", np.stack([c[f"{k}_{q}"] for q in ("mean", "lo", "hi")]), stacked(c, [c[f"profile_{k}"]])[0], 1e-12)
            median = c[f"profile_{k}_median"]
            draw = np.random.default_rng(0)
            for i in range(len(edges) - 1):
                v = median[(r >= edges[i]) & (r < edges[i + 1])]
                if len(v) < 5:
                    assert np.isnan(c[f"{k}_median"][i]).all()
                    continue
                again = np.median(v[draw.integers(0, len(v), size=(200, len(v)))], axis=1)
                same(f"{k} median, bin {i}", c[f"{k}_median"][i], np.median(v, axis=0))
                same(f"{k} median band, bin {i}", [c[f"{k}_median_lo"][i], c[f"{k}_median_hi"][i]], np.percentile(again, [16, 84], axis=0))
        full = np.argmax(c["count"])
        zero = c["dispersion_median"][full] == 0                                  # (most voids have one stream there, not all)
        assert (c["dispersion_mean"][full][zero] > 0).any() and not zero.all(), c["dispersion_median"][full]
        # on averages of 2^3 cells, where the grids do not fit in memory (kVoidPlanSpare: 4e9 bytes stay free)
        lamina("profiles", "-o", str(TMP / "prof_blocks.h5"), "--fields", "dispersion", "--coarsen", "1", "--memory-gb", repr(4.01e9 / 2 ** 30))
        b = read_table(TMP / "prof_blocks.h5")
        assert b["@profile_coarsen"] == 2, b["@profile_coarsen"]
        same("the same voids", b["index"], c["index"])
        mean, median = shells_of(disp.reshape(N // 2, 2, N // 2, 2, N // 2, 2).mean(axis=(1, 3, 5), dtype=np.float64), b)
        assert np.allclose(b["profile_dispersion"], mean, rtol=1e-5, atol=1e-6) and np.allclose(b["profile_dispersion_median"], median, rtol=1e-5, atol=1e-6)
        # restacked, and taken for a request of the same fields alone
        p = subprocess.run([str(LAMINA), "profiles", "--restack", str(out), "-o", str(TMP / "again.h5")], capture_output=True, text=True)
        r2 = read_table(TMP / "again.h5")
        assert p.returncode == 0 and set(r2) == set(c) | {"@restacked_from"}, (p.stderr[-600:], set(r2) ^ set(c))
        for k in c:
            same(f"restack {k}", r2[k], c[k]) if isinstance(c[k], np.ndarray) else same(k, [r2[k]], [c[k]])
        for f in SNAP.glob("ps_output.a_*"):
            os.utime(f, (1e9, 1e9))
        p = lamina("profiles", "-o", str(out), "--fields", ",".join(names))
        assert "the potential grid is not of these grids" in p.stderr and "@potential_unit" not in read_table(out), p.stderr[-600:]     # of other times
        potential()
        time.sleep(3)                          # (--reuse takes nothing of a grid changed under two seconds ago)
        ask = lambda fields: "its profiles are taken" in lamina("profiles", "-o", str(TMP / "again.h5"), "--reuse", str(out), *fields).stderr      # noqa: E731
        lamina("profiles", "-o", str(out), "--fields", ",".join(names))
        c = read_table(out)
        assert ask(["--fields", ",".join(names)]), "the same grids are measured again"
        r2 = read_table(TMP / "again.h5")
        for k in c:
            same(f"reuse {k}", r2[k], c[k]) if isinstance(c[k], np.ndarray) else same(k, [r2[k]], [c[k]])
        assert not ask([]) and not ask(["--fields", names[0]]), "a table with other fields is taken"
        os.utime(f"{ROOT}.a_gasTemp", (1.1e9, 1.1e9))
        assert not ask(["--fields", ",".join(names)]), "a table of an older temperature grid is taken"
    finally:
        for suffix in (*made, "a_phi"):
            Path(f"{ROOT}.{suffix}").unlink(missing_ok=True)


def t_header_cosmology():
    """The snapshot header's cosmology (Omega0, OmegaLambda, HubbleParam) reaches linear theory: v_r_linear and the
    environment's v / (a H R_v) scale by a H(z) f(z) of the header's numbers; the measured profiles do not move. A
    header without them (the fixtures above) keeps Planck 2015."""
    import shutil
    import h5py
    snap2 = TMP / "SIM2" / "snapdir_050"
    snap2.mkdir(parents=True, exist_ok=True)
    for f in SNAP.glob("ps_output.a_*"):
        shutil.copy(f, snap2 / f.name)
    shutil.copy(SNAP / "combined_050.hdf5", snap2 / "combined_050.hdf5")
    with h5py.File(snap2 / "combined_050.hdf5", "a") as f:
        f["Header"].attrs["Omega0"], f["Header"].attrs["OmegaLambda"], f["Header"].attrs["HubbleParam"] = 0.25, 0.75, 0.72
    root2 = snap2 / "ps_output"
    base = read_table(TMP / "prof.h5") if (TMP / "prof.h5").is_file() else None
    if base is None:
        t_profiles()
        base = read_table(TMP / "prof.h5")
    assert base["@cosmology"] == "header+planck2015" and base["@omega_m"] == 0.3089 and base["@hubble_h"] == 0.6774
    out = TMP / "prof_cos.h5"
    full = [str(LAMINA), "profiles", str(root2), "--smooth-cells", str(SIGMA), "--footprint", str(FOOTPRINT),
            "--python", "-o", str(out)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-600:]
    c = read_table(out)
    assert c["@cosmology"] == "header" and (c["@omega_m"], c["@omega_lambda"], c["@hubble_h"]) == (0.25, 0.75, 0.72)
    same("density profiles", c["profile_density"], base["profile_density"])
    (_, h1, f1), (_, h0, f0) = plain.background(Z, 72.0, 0.25, 0.75), plain.background(Z)
    close("v_r_linear in the header's cosmology", c["v_r_linear"], base["v_r_linear"] * (f1 * h1) / (f0 * h0), 1e-6)
    env = TMP / "env_cos.h5"
    p = subprocess.run([str(LAMINA), "environment", str(root2), "--smooth-cells", str(SIGMA), "--footprint",
                        str(FOOTPRINT), "--python", "-o", str(env), "--criterion", "velocity"],
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-600:]
    e, e0 = read_table(env), read_table(TMP / "env_velocity.h5")
    assert e["@cosmology"] == "header" and e0["@cosmology"] == "header+planck2015"
    same("v_shell_kms", e["v_shell_kms"], e0["v_shell_kms"])
    close("v_shell_norm in the header's cosmology", e["v_shell_norm"], e0["v_shell_norm"] * h0 / h1)
    print(f"    H(z) {h1:.3f} vs {h0:.3f} km/s/Mpc, f(z) {f1:.4f} vs {f0:.4f}")


def t_refusals():
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    p = subprocess.run([str(LAMINA), "profiles", str(ROOT)], capture_output=True, text=True)
    assert p.returncode == 2 and "-o" in p.stderr, p.stderr
    p = subprocess.run([str(LAMINA), "profiles", str(ROOT), "--restack", str(TMP / "prof.h5"), "-o",
                        str(TMP / "x.h5")], capture_output=True, text=True)
    assert p.returncode == 2, p.stderr
    for field in ("density", "divergence", "velocity", "fold_class", "gas"):       # measured anyway, in km/s, a vector, a class, unknown
        p = subprocess.run([str(LAMINA), "profiles", str(ROOT), "-o", str(TMP / "x.h5"), "--fields", f"scalar,{field}"], capture_output=True, text=True)
        assert p.returncode == 2 and f"'{field}'" in p.stderr and "gas_temperature" in p.stderr, (field, p.stderr)
    sets = json.loads((REPO / "src/analysis/jobs/figure_sets.json").read_text("utf-8"))["sets"]          # the app's list: all of it is taken
    offered = next(o["choices"] for s in sets if s["key"] == "voidprof" for o in s["opts"] if o["key"] == "fields")
    p = subprocess.run([str(LAMINA), "profiles", str(TMP / "nowhere"), "-o", str(TMP / "x.h5"), "--fields", ",".join(offered[3:])], capture_output=True, text=True)
    assert offered[:3] == ["density", "v_r", "single"] and p.returncode == 1 and "no density grid" in p.stderr, p.stderr
    p = subprocess.run([str(LAMINA), "profiles", "--restack", str(TMP / "prof.h5"), "-o", str(TMP / "x.h5"), "--fields", "scalar"], capture_output=True, text=True)
    assert p.returncode == 2 and "--restack" in p.stderr, p.stderr
    p = subprocess.run([str(LAMINA), "environment", str(ROOT), "-o", str(TMP / "x.h5"), "--criterion", "mass"],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "criterion" in p.stderr, p.stderr


answers.check("profiles: shells, interior shares, stacks and bands as SciPy and NumPy make them", t_profiles)
check("HSW fits to SciPy's tolerance, linear-theory v_r", t_fits_and_linear)
check("known profiles restacked: their HSW parameters, a flat one's outflow at z = 0, 1, 5", t_known_profiles)
answers.check("--overlay: a radius bin in its voids' own Hubble flow; --restack reproduces the table", t_overlay_and_restack)
check("--fields: shell means and medians at z = 0.5, the stacks, zeros; the rest bit for bit; --restack, --reuse", t_fields)
answers.check("--radius r_eff, --edges, --n-boot; the catalogue reused; today's rules", t_r_eff_and_options)
answers.check("environment: every criterion's measure, flags and summary", t_environment)
answers.check("environment --centres measures given voids", t_centres)
check("the snapshot header's cosmology reaches linear theory (profiles, environment)", t_header_cosmology)
check("bad arguments exit 2", t_refusals)
raise SystemExit(summary())
