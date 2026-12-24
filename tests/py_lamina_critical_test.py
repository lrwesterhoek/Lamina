#!/usr/bin/env python3
"""lamina critical: the critical points of one field of an output (src/analysis/critical.{h,cc}, tool_critical.cc).
  * analytic: cos x + cos y + cos z (two periods a side, off the grid points) has exactly 8 minima, 24 1-saddles,
    24 2-saddles and 8 maxima where the cosines are +-1; the morse rule finds them all, typed right, the polished
    positions within 0.05 cells, the values and nu right, the Hessian's eigenvalues -+(2 pi / L)^2 per Mpc^2;
  * a lognormal random field: N_min - N_1s + N_2s - N_max = 0 exactly; persistence pairs every minimum but the
    deepest with a 1-saddle (as many paired 1-saddles as minima less one), likewise maxima with 2-saddles; the global
    extrema get the field's range; the footprint-box minima/maxima are exactly the thesis rule's minima/maxima;
  * --method thesis --python gives the same cells as 'lamina fields' (held to the Python pipeline by
    py_lamina_fields_test.py) for all four kinds;
  * the other fields (divergence, potential, dispersion), a field the output lacks (exit 1), the kept result reused.
Usage:  python3 tests/py_lamina_critical_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_critical_", paths=("python",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
KINDS = ("minima", "saddle1", "saddle2", "maxima")


def snapshot(name, rho, box, extra=None):
    import h5py
    d = TMP / name / "snapdir_050"
    d.mkdir(parents=True)
    n = rho.shape[0]
    rho.astype(np.float32).tofile(d / "ps_output.a_den")
    for suffix, arr in (extra or {}).items():
        arr.astype(np.float32).tofile(d / f"ps_output.{suffix}")
    with h5py.File(d / "combined_050.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = box * 1000.0
        h.attrs["Redshift"] = 0.5
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, n ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, box ** 3 / n ** 3 * 10.0, 0, 0, 0, 0])
    return d


def run(snap, *args, code=0):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    pr = subprocess.run([str(LAMINA), "critical", str(snap), *args], capture_output=True, text=True, timeout=300)
    assert pr.returncode == code, (pr.returncode, pr.stderr)
    return (json.loads(pr.stdout) if code == 0 else None), pr.stderr


def pts(res, kind):
    p = res["points"][kind]
    return {k: np.asarray(p[k], dtype=float) if k != "count" else p[k] for k in p} | {
        "pos": np.asarray(p["pos_mpc"], dtype=float).reshape(-1, 3),
        "eig": np.asarray(p["eig_mpc2"], dtype=float).reshape(-1, 3),
        "pers": np.array([np.nan if v is None else v for v in p["persistence_nu"]], dtype=float)}


# ---------------------------------------------------------------- analytic
N_A, PHASE = 48, 0.37          # cell 1 Mpc; the extrema at x = (j * 12 - 0.37 * 12 / pi) + ..., between grid points
x = np.arange(N_A)
k = 2 * np.pi * 2 / N_A        # two periods
cx = np.cos(k * x + PHASE)
f = cx[:, None, None] + cx[None, :, None] + cx[None, None, :]
SNAP_A = snapshot("A", 4.0 + f, float(N_A))


def t_analytic():
    res, _ = run(SNAP_A, "--smooth-cells", "1.5")
    counts = [res["points"][kd]["count"] for kd in KINDS]
    assert counts == [8, 24, 24, 8], counts
    assert res["euler"] == 0
    # where the cosine is +1 (s = 0) or -1 (s = 1) along an axis: k x + PHASE = s pi (mod 2 pi), x in cells; a point's
    # position in Mpc is (x + 0.5) (cell centres at lo + (i + 0.5) cell)
    roots = {}
    for s in (0, 1):
        r = [((s * np.pi + 2 * np.pi * m - PHASE) / k) % N_A for m in range(2)]
        roots[s] = np.array(r)
    for t, kd in enumerate(KINDS):
        p = pts(res, kd)
        for pos in p["pos"]:
            nneg = 0                                   # cos = +1 on an axis: a maximum there (negative curvature)
            for a in range(3):
                c = pos[a] - 0.5
                d0 = np.min(np.abs((c - roots[0] + N_A / 2) % N_A - N_A / 2))
                d1 = np.min(np.abs((c - roots[1] + N_A / 2) % N_A - N_A / 2))
                assert min(d0, d1) < 0.05, (kd, pos, d0, d1)
                nneg += d0 < d1
            assert nneg == t, (kd, pos, nneg)
        # values: the smoothed contrast is a scaled cosine sum, so maxima share one value, minima the opposite
        v = p["value"]
        assert np.ptp(v) < 1e-3 * (abs(v).max() + 1e-12), (kd, v.min(), v.max())
        # eigenvalues per Mpc^2: -/+ k^2 times the smoothing's factor exp(-k^2 sigma^2 / 2) and the contrast's 1/4
        lam = k ** 2 * math.exp(-0.5 * (k * 1.5) ** 2) / 4.0
        want = np.sort([-lam] * t + [lam] * (3 - t))
        assert np.allclose(np.sort(p["eig"], axis=1), want, rtol=0.03, atol=1e-6), (kd, p["eig"][:2], want)
    pmin, pmax = pts(res, "minima"), pts(res, "maxima")
    assert np.allclose(pmin["value"], -pmax["value"], rtol=1e-3), (pmin["value"][:2], pmax["value"][:2])
    assert np.allclose(pmin["nu"], (pmin["value"] - res["mean"]) / res["std"], rtol=1e-4, atol=1e-5)


check("analytic cos field: all 64 points, typed, placed, valued", t_analytic)

# ---------------------------------------------------------------- random
N_R, BOX_R = 64, 64.0
rng = np.random.default_rng(11)
from scipy import ndimage  # noqa: E402
g = ndimage.gaussian_filter(rng.standard_normal((N_R, N_R, N_R)), 2.0, mode="wrap")
rho = np.exp(1.3 * g / g.std())
div = ndimage.gaussian_filter(rng.standard_normal((N_R, N_R, N_R)), 1.5, mode="wrap")
disp = np.abs(ndimage.gaussian_filter(rng.standard_normal((N_R, N_R, N_R)), 1.5, mode="wrap")) + 0.1
SNAP_R = snapshot("R", rho / rho.mean(), BOX_R, {"a_velDiv": div, "a_velDisp": disp})


def t_random():
    for sig in ("2", "3.5"):
        res, err = run(SNAP_R, "--smooth-cells", sig, "--footprint", "5")
        c = {kd: res["points"][kd]["count"] for kd in KINDS}
        assert c["minima"] - c["saddle1"] + c["saddle2"] - c["maxima"] == 0 == res["euler"], c
        assert c["minima"] > 20 and c["saddle1"] > c["minima"], c
        for ext, sad in (("minima", "saddle1"), ("maxima", "saddle2")):
            pe, ps = pts(res, ext), pts(res, sad)
            assert np.all(np.isfinite(pe["pers"])) and np.all(pe["pers"] >= 0), ext
            top = np.argmax(pe["pers"])
            rng_nu = res["points"]  # noqa: F841
            assert np.sum(pe["pers"] == pe["pers"][top]) >= 1
            assert np.count_nonzero(np.isfinite(ps["pers"])) == c[ext] - 1, (ext, np.count_nonzero(np.isfinite(ps["pers"])), c[ext])
            # the pairs' persistences are the same multiset on both sides (each death closes one birth)
            closed = np.sort(np.delete(pe["pers"], top))
            assert np.allclose(closed, np.sort(ps["pers"][np.isfinite(ps["pers"])]), rtol=1e-5, atol=1e-6), ext
        # the box extrema of the morse points are the thesis rule's extrema
        th, _ = run(SNAP_R, "--smooth-cells", sig, "--footprint", "5", "--method", "thesis")
        for kd in ("minima", "maxima"):
            box = pts(res, kd)["box_extremum"].astype(bool)
            assert box.sum() == th["points"][kd]["count"], (kd, box.sum(), th["points"][kd]["count"])
            a = {tuple(np.round(p, 6)) for p in pts(th, kd)["pos"]}
            assert len(a) == th["points"][kd]["count"]


check("random field: Euler sum, persistence pairs, box extrema", t_random)


def t_split():
    """The grid's split points (Luuk, 17 Dec: 'multiple extrema on top of each other'): extrema within 1.5 cells of
    their persistence partners cancelled, each quarter-cell stack resolved by its Euler sum, index-adjacent points
    within 1.5 cells cancelled in pairs; no strong extremum (0.1 in the cut's units) split; the rest has no two such points that close
    and about a Gaussian field's three saddles of each kind per extremum; the cosine field's 64 points are none."""
    res, _ = run(SNAP_A, "--smooth-cells", "1.5")
    assert all(not any(res["points"][kd]["split"]) for kd in KINDS), [sum(res["points"][kd]["split"]) for kd in KINDS]
    res, _ = run(SNAP_R, "--smooth-cells", "2")
    from scipy.spatial import cKDTree
    cell = res["cell_mpc"]
    kept, flagged = {}, {}
    def weak_kept(r, kd, box):
        """a kind's kept points but the strong extrema (persistence >= 0.1 in the Explore cut's units, ln(1 + delta) for
        the density: never split, so they may stand near a saddle); and that no strong extremum is split"""
        p = pts(r, kd)
        sp = np.asarray(r["points"][kd]["split"], bool)
        cut = np.array([np.nan if v is None else v for v in r["points"][kd]["persistence"]], dtype=float)  # (Explore's units)
        strong = np.nan_to_num(cut, nan=0.0) >= 0.1 if kd in ("minima", "maxima") else np.zeros(len(sp), bool)
        assert not (strong & sp).any(), (kd, int((strong & sp).sum()))
        return np.mod(p["pos"][~sp & ~strong], box)
    for kd in KINDS:
        sp = np.asarray(res["points"][kd]["split"], bool)
        assert len(sp) == res["points"][kd]["count"], kd
        kept[kd] = weak_kept(res, kd, BOX_R)
        flagged[kd] = int(sp.sum())
    assert flagged["saddle1"] > 0 and flagged["minima"] > 0, flagged
    for a, b in zip(KINDS, KINDS[1:]):
        dd, _ = cKDTree(kept[b], boxsize=BOX_R).query(kept[a])
        assert dd.min() >= 1.5 * cell - 1e-9, (a, b, dd.min() / cell)
    for kd in KINDS:
        if len(kept[kd]) > 1:
            dd, _ = cKDTree(kept[kd], boxsize=BOX_R).query(kept[kd], k=2)
            assert dd[:, 1].min() >= 0.25 * cell - 1e-9, (kd, dd[:, 1].min() / cell)
    for i, a in enumerate(KINDS):                 # nor two kinds two or three indices apart on one spot (TNG100 had 5)
        for b in KINDS[i + 2:]:
            if len(kept[a]) and len(kept[b]):
                dd, _ = cKDTree(kept[b], boxsize=BOX_R).query(kept[a])
                assert dd.min() >= 0.25 * cell - 1e-9, (a, b, dd.min() / cell)
    every = {kd: int((~np.asarray(res["points"][kd]["split"], bool)).sum()) for kd in KINDS}   # (strong ones too)
    ratio = (every["saddle1"] + every["saddle2"]) / (every["minima"] + every["maxima"])
    assert 2.2 < ratio < 4.0, (ratio, every)
    # an odd grid (the buckets at the periodic seam) and the kinds' signs: no two kept points closer than the rules
    n_o = 37
    go = ndimage.gaussian_filter(np.random.default_rng(3).standard_normal((n_o,) * 3), 1.2, mode="wrap")
    ro, _ = run(snapshot("O", np.exp(go / go.std()), float(n_o)), "--smooth-cells", "1")
    ko = {kd: weak_kept(ro, kd, float(n_o)) for kd in KINDS}
    for i, a in enumerate(KINDS):
        for b in KINDS[i:]:
            if not len(ko[a]) or not len(ko[b]) or (a == b and len(ko[a]) < 2):
                continue
            if a == b:
                d = cKDTree(ko[a], boxsize=float(n_o)).query(ko[a], k=2)[0][:, 1]
            else:
                d = cKDTree(ko[b], boxsize=float(n_o)).query(ko[a])[0]
            near = 1.5 if KINDS.index(b) - i == 1 else 0.25
            assert d.min() >= near - 1e-9, ("odd grid", a, b, d.min())
    return f"flagged {flagged}; kept saddles per extremum {ratio:.2f}"


check("the grid's split points: close pairs cancelled, repeats flagged, ~3 saddles per extremum left", t_split)

# a plain sweep over all points in order (the definition of the pairs) against lamina's basin-graph shortcut
OFFS = [(s * ((b >> 2) & 1), s * ((b >> 1) & 1), s * (b & 1)) for s in (1, -1) for b in range(1, 8)]
N_S = 20
gs = ndimage.gaussian_filter(np.random.default_rng(3).standard_normal((N_S,) * 3), 1.2, mode="wrap")
rho_s = np.exp(gs / gs.std())
SNAP_S = snapshot("S", rho_s / rho_s.mean(), float(N_S))


def sweep_pairs(fv, up):
    flat = fv.ravel()
    order = np.lexsort((np.arange(flat.size), flat))       # by value, ties by index (the rank lamina uses)
    if up:
        order = order[::-1]
    rank = np.empty(flat.size, dtype=np.int64)
    rank[order] = np.arange(flat.size)
    parent = -np.ones(flat.size, dtype=np.int64)

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    pers = []
    for c in order:
        i, j, k = np.unravel_index(c, fv.shape)
        roots = set()
        for o in OFFS:
            m = np.ravel_multi_index(((i + o[0]) % N_S, (j + o[1]) % N_S, (k + o[2]) % N_S), fv.shape)
            if parent[m] >= 0:
                roots.add(root(m))
        if not roots:
            parent[c] = c
            continue
        old = min(roots, key=lambda r: rank[r])
        parent[c] = old
        for r in roots - {old}:
            pers.append(abs(float(flat[c]) - float(flat[r])))
            parent[r] = old
    return np.sort(pers)


def t_sweep():
    res, _ = run(SNAP_S, "--smooth-cells", "1")
    d = rho_s / rho_s.mean()
    d = (d / d.mean() - 1).astype(np.float32)
    fv = ndimage.gaussian_filter(d, 1.0, mode="wrap", truncate=4.0)
    for ext, up in (("minima", False), ("maxima", True)):
        want = sweep_pairs(fv, up)
        p = pts(res, ext)["pers"] * res["std"]
        got = np.sort(p[p < np.max(p)])
        assert len(got) == len(want) and np.allclose(got, want, rtol=1e-4, atol=1e-6), (ext, len(got), len(want))
        # the density's cut unit: ln(1 + delta), a monotone map, so the same pairs measured in its values
        assert res["persistence_unit"] == "ln(1+delta)", res["persistence_unit"]
        want_ln = sweep_pairs(np.log1p(fv.astype(np.float64)), up)
        q = np.asarray([np.nan if v is None else v for v in res["points"][ext]["persistence"]], dtype=float)
        got_ln = np.sort(q[q < np.nanmax(q)])
        assert len(got_ln) == len(want_ln) and np.allclose(got_ln, want_ln, rtol=1e-4, atol=1e-6), (
            ext, "ln", len(got_ln), len(want_ln), np.nanmin(q),
            float(np.max(np.abs(got_ln - want_ln))) if len(got_ln) == len(want_ln) else None)


check("persistence == a plain sweep over every point (in ν, and for the density in ln(1 + δ))", t_sweep)


def t_thesis_vs_fields():
    import h5py
    res, _ = run(SNAP_R, "--smooth-cells", "3", "--footprint", "5", "--method", "thesis", "--python")
    out = TMP / "fields.h5"
    pr = subprocess.run([str(LAMINA), "fields", str(SNAP_R), "--smooth-cells", "3", "--footprint", "5", "--python",
                         "-o", str(out)], capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr
    cell = BOX_R / N_R
    with h5py.File(out, "r") as h:
        for kd in KINDS:
            want = {tuple(c) for c in np.asarray(h[f"{kd}_coords"]).reshape(-1, 3).tolist()}
            got = {tuple(int(round(v / cell - 0.5)) for v in p) for p in pts(res, kd)["pos"]}
            assert got == want, (kd, len(got), len(want), sorted(got ^ want)[:4])
            assert np.allclose(np.sort(pts(res, kd)["value"]), np.sort(np.asarray(h[f"{kd}_values"])), rtol=1e-6,
                               atol=1e-7), kd


check("thesis rule == lamina fields' critical points (all four kinds)", t_thesis_vs_fields)


def t_fields_and_cache():
    for fld in ("divergence", "potential", "dispersion"):
        res, _ = run(SNAP_R, "--field", fld, "--smooth-cells", "2.5")
        assert res["field"] == fld and res["euler"] == 0, (fld, res["euler"])
        assert res["persistence_unit"] == "nu" and all(
            res["points"][kd]["persistence"] == res["points"][kd]["persistence_nu"] for kd in KINDS), fld
        assert all(res["points"][kd]["count"] > 0 for kd in KINDS), fld
        assert res["eig_unit"] == "unit of value per Mpc^2", (fld, res.get("eig_unit"))
    _, err = run(SNAP_R, "--field", "mass_flux_divergence", code=1)
    assert "has no mass_flux_divergence grid" in err, err
    _, err = run(SNAP_R, "--field", "streams", code=2)
    # another file of the output's cells as the field's grid
    own, _ = run(SNAP_R, "--field", "divergence", "--smooth-cells", "2.5")
    other, _ = run(SNAP_R, "--field", "dispersion", "--smooth-cells", "2.5", "--grid", own["grid"])
    assert other["points"] == own["points"] and other["grid"] == own["grid"], (other["grid"], own["grid"])
    _, err = run(SNAP_R, "--grid", own["grid"], code=2)
    _, err = run(SNAP_R, "--field", "divergence", "--grid", str(TMP / "none.a_velDiv"), code=1)
    assert "cannot read" in err, err
    cache = TMP / "keep"
    a, e1 = run(SNAP_R, "--smooth-cells", "2", "--cache-dir", str(cache))
    b, e2 = run(SNAP_R, "--smooth-cells", "2", "--cache-dir", str(cache))
    assert "(kept)" not in e1 and "(kept)" in e2 and a == b, (e1, e2)
    assert "eig_unit" not in a                       # (the contrast's eig_mpc2 is in 1/Mpc^2, as its name says)
    d, e = zip(*(run(SNAP_R, "--field", "divergence", "--smooth-cells", "2", "--cache-dir", str(cache)) for _ in range(2)))
    assert "(kept)" in e[1] and d[0] == d[1] and "eig_unit" in d[1], e
    c, e3 = run(SNAP_R, "--smooth-cells", "2.5", "--cache-dir", str(cache))
    assert "(kept)" not in e3 and c != a
    # the progress lines the app shows while a search runs: rising, every step named, the last at 1
    prog = [ln.split()[3:5] for ln in e1.splitlines() if ln.startswith("lamina critical: progress ")]
    f = [float(x[0]) for x in prog]
    steps = [x[1] for x in prog]
    assert f == sorted(f) and f[-1] == 1.0 and 0 < f[0] < 0.5, f
    for st in ("read", "smooth", "classify", "polish", "minima", "maxima", "boxes", "split", "write"):
        assert st in steps, (st, steps)
    assert not any(ln.startswith("lamina critical: progress ") for ln in e2.splitlines()), e2   # (kept: none)
    # --status: whether a result is kept, nothing found
    s1, _ = run(SNAP_R, "--smooth-cells", "2", "--cache-dir", str(cache), "--status")
    s2, e4 = run(SNAP_R, "--smooth-cells", "3", "--cache-dir", str(cache), "--status")
    assert (s1, s2) == ({"state": "cached"}, {"state": "absent"}) and "progress" not in e4, (s1, s2, e4)
    assert run(SNAP_R, "--smooth-cells", "3", "--cache-dir", str(cache), "--status")[0]["state"] == "absent"


def t_too_large():
    """A grid of 2^31 points or more is refused by its size, before it is read (a sparse file here)."""
    d = TMP / "large"
    d.mkdir()
    n = 1291
    with open(d / "ps_output.a_den", "wb") as f:
        f.truncate(4 * n ** 3)
    (d / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 100, 0, 100, 0, 100]}))
    t = time.time()
    _, err = run(d / "ps_output.a_den", code=1)
    assert "grids over 1290³ are not supported" in err and "progress" not in err, err
    assert time.time() - t < 20, "the grid was read first"


check("other fields, a missing field, the kept result, the progress lines", t_fields_and_cache)
check("a grid over 1290^3: refused before it is read", t_too_large)

raise SystemExit(summary())
