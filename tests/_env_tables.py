"""The figure script's tests stand in for 'lamina environment' with dtfelib.classify, the Python the tool matches
(tests/py_lamina_analysis_test.py checks that): tables of the same layout from hand-made catalogues and grids, so
plot_void_environment.py's bookkeeping, names and text are tested on known answers."""

import warnings

import numpy as np

from dtfelib import catalog, classify
from dtfelib import voids as V

PCT = (16, 50, 84)
QUANTITIES = ("r_v_mpc", "delta_c", "delta_enclosed", "delta_smoothed_enclosed", "v_shell_norm", "e", "p", "c_over_a")
PER_VOID = ("index", "delta_enclosed", "delta_smoothed_enclosed", "v_shell_kms", "v_shell_norm", "r_v_mpc", "delta_c",
            "e", "p", "b_over_a", "c_over_a", "r_eff_mpc")
DECIDING = {"velocity": "v_shell_norm", "density_smoothed": "delta_smoothed_enclosed", "density_raw": "delta_enclosed"}


def env_table(e, method="ps", prefix="", redshift=0.0, sigma_mpc=1.0, n_boot=1000, seed=0):
    """lamina environment's table of one snapshot from classify's dict 'e' (classify_voids / classify_catalog)."""
    vic = np.asarray(e["vic"], dtype=bool)
    n = vic.size
    t = {k: np.asarray(e[k]) if k in e else np.full(n, np.nan) for k in PER_VOID}
    t["vic"] = vic
    for c in classify.CRITERIA:
        t[f"vic_{c}"] = np.asarray(e.get(f"vic_{c}", np.zeros(n, dtype=bool)), dtype=bool)
    t["bins"] = np.asarray(e["bins"], dtype=float)
    t["profile"] = np.asarray(e["profile"], dtype=float).reshape(n, len(t["bins"]))
    t["profile_enclosed"] = classify.enclosed_contrast(t["bins"], t["profile"]) if n else t["profile"].copy()
    t["shell"] = np.asarray(e["shell"], dtype=float)
    f, lo, hi = classify.vic_fraction(vic, n_boot=n_boot, seed=seed)
    measured = tuple(e.get("measured", (e.get("criterion", "density_raw"),)))
    t.update({"@method": method, "@prefix": prefix, "@redshift": float(redshift), "@sigma_mpc": float(sigma_mpc),
              "@dropped": int(e["dropped"]), "@n": n, "@n_S": int(vic.sum()), "@n_R": int((~vic).sum()),
              "@f_vic": f, "@f_vic_lo": lo, "@f_vic_hi": hi, "@measured": list(measured)})
    for c in classify.CRITERIA:
        m = np.asarray(t[DECIDING[c]], dtype=float)
        ok = np.isfinite(m) if c in measured else np.zeros(n, dtype=bool)
        t[f"@f_vic_{c}"] = float(t[f"vic_{c}"][ok].mean()) if ok.any() else float("nan")
        t[f"@n_{c}"] = int(ok.sum())
    pairs = classify.agreement(e) if "measured" in e else {}
    for i, a in enumerate(classify.CRITERIA):
        for b in classify.CRITERIA[i + 1:]:
            frac, nb = pairs.get((a, b), (float("nan"), 0))
            t[f"@agree_{a}__{b}"], t[f"@agree_{a}__{b}_n"] = frac, nb
    for typ, sel in (("R", ~vic), ("S", vic)):
        if sel.any():
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)            # an all-NaN bin: NaN
                t[f"profile_mean_{typ}"] = np.nanmean(t["profile"][sel], axis=0)
                t[f"profile_enclosed_mean_{typ}"] = np.nanmean(t["profile_enclosed"][sel], axis=0)
    for key in QUANTITIES:
        for typ, sel in (("R", ~vic), ("S", vic)):
            x = np.asarray(t[key], dtype=float)[sel]
            x = x[np.isfinite(x)]
            t[f"{key}_{typ}_pct"] = np.percentile(x, PCT) if x.size else np.full(3, np.nan)
    return t


def centres_table(rows, density, cell, n, criterion, factor=classify.ENV_FACTOR, cat=None, **grids):
    """lamina environment --centres --match-frac 0.05: 'rows' of (centre, R_v or NaN, match distance in Mpc or None);
    a row without R_v takes the crossing R_v of the nearest void of 'cat' within the match distance."""
    centres = np.array([np.asarray(c, dtype=float) for c, _r, _m in rows]).reshape(-1, 3)
    given = np.array([float(r) for _c, r, _m in rows])
    for i, (c, r, m) in enumerate(rows):
        if not np.isfinite(r) and cat is not None:
            j, _d = V.match_catalog_void(cat, c, n, m / (cell * n) if m is not None else 0.05)
            given[i] = float(catalog.r_v_mpc(cat)[j]) if j is not None else float("nan")
    ok = np.isfinite(given)
    t = {"given_r_v_mpc": given}
    if ok.any():
        g = classify.measure_grid(density, centres[ok], given[ok], cell, factor=factor, criterion=criterion, **grids)
        k = np.asarray(g["kept"], dtype=bool)
        t["index"] = np.nonzero(ok)[0][k]
        t["vic"] = np.asarray(g["vic"], dtype=bool)[k]
        for key in ("delta_enclosed", "delta_smoothed_enclosed", "v_shell_kms", "v_shell_norm"):
            t[key] = np.asarray(g[key], dtype=float)[k]
        t["shell"] = np.asarray(g["shell"], dtype=float)
    else:
        t.update(index=np.zeros(0, np.int64), vic=np.zeros(0, bool),
                 shell=np.array({"velocity": (2.0, 3.0), "density_smoothed": (0.0, 3.0)}.get(criterion, (0.0, factor))))
        for key in ("delta_enclosed", "delta_smoothed_enclosed", "v_shell_kms", "v_shell_norm"):
            t[key] = np.zeros(0)
    return t


def figure_files(tag, redshifts=("0.00", "1.00"), tracked=True, without=()):
    """The files of plot_void_environment's figures of a set, each a PNG and a PDF; 'without': the ones a
    set has no numbers for."""
    quantities = ("r_v_mpc", "delta_c", "e", "p", "c_over_a", "delta_enclosed", "delta_smoothed_enclosed", "v_shell_norm")
    stems = [f"environment_evolution{tag}_{k}" for k in ("fraction", "radius", "depth", "ellipticity", "prolateness", "outflow")]
    stems += [f"environment_z{z}{tag}_{k}" for z in redshifts for k in quantities + ("profile", "size", "two_criteria")
              if k not in without]
    stems += [f"environment_tracking{tag}_{k}" for k in ("radius", "depth", "ellipticity", "prolateness") if tracked]
    return [f"{s}.{e}" for s in stems for e in ("pdf", "png")]
