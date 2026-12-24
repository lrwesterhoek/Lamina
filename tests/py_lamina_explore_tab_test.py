"""The Qt app's Explore tab (src/app/explore_tab.cc, explore_canvas.cc; lamina-app --explore-steps), driven offscreen
on made-up runs: the tab shows its map in place of the run panel and lists the runs; the first map is the latest
snapshot's density at the middle x slice, its plane the grid's plane and its colours those `lamina explore view`
gives for the colour range of the whole cube (16 slices, choice 20); the arrow keys step slices (shift: 10) and fields,
not in a number field and not on another tab; smoothing is entered in Mpc (choice 21), a slab is the mean of k slices
(choice 24), a comparison with a coarser run block-averages the finer one onto the coarser cells (choice 23), the
readout names the cell under the mouse, the velocity's arrows are mass-weighted, contour lines are drawn, a 2D run
and the Runs tab's Explore button open their outputs.
Usage:  python3 tests/py_lamina_explore_tab_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_tab_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N, NC = 16, 8                  # the fine and the coarse run's grids
BOX = 35.0                     # Mpc


def snapshot(path, box_kpc=BOX * 1000, z=1.5, h=0.6774):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        hd = f.create_group("Header")
        hd.attrs["BoxSize"] = box_kpc
        hd.attrs["Redshift"] = z
        hd.attrs["Time"] = 1.0 / (1.0 + z)
        hd.attrs["HubbleParam"] = h


def grid(path, n, ncomp=1, dim=3, rng=None, kind="smooth"):
    shape = (n,) * dim + ((ncomp,) if ncomp > 1 else ())
    if kind == "streams":
        a = (1 + 2 * (rng.random(shape) < 0.2)).astype(np.float32)
    else:
        x = np.indices((n,) * dim).astype(float) * (2 * np.pi / n)
        base = sum(np.sin((i + 1) * x[i] + 0.3 * i) for i in range(dim))
        a = base[..., None] * (1 + np.arange(ncomp)) if ncomp > 1 else base
        a = (a + 0.3 * rng.standard_normal(a.shape) + 2.5).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(a.tobytes())
    return a


def build():
    rng = np.random.default_rng(11)
    root = TMP / "data"
    g = {}
    for snap, z in ((3, 2.0), (4, 1.5)):
        sd = root / "TNG50-3-Dark" / f"snapdir_{snap:03d}"
        snapshot(sd / f"combined_{snap:03d}.hdf5", z=z)
        for prefix, n in (("ps_output", N), ("ps_coarse", NC)):
            for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1)):
                g[(snap, prefix, sfx)] = grid(sd / f"{prefix}.{sfx}", n, nc, rng=rng,
                                              kind="streams" if "streams" in sfx else "smooth")
    c1 = TMP / "custom"
    g["plane"] = grid(c1 / "plane.a_den", 32, dim=2, rng=rng)
    grid(c1 / "plane.a_vel", 32, 2, dim=2, rng=rng)
    grid(c1 / "plane.a_streams", 32, dim=2, rng=rng, kind="streams")
    (c1 / "plane.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 10, 0, 10], "dim": 2,
                                                   "redshift": 0.5}))
    return root, c1, g


ROOT, CUSTOM, G = build()
SNAP4 = ROOT / "TNG50-3-Dark" / "snapdir_004"
FINE, COARSE = str(SNAP4 / "ps_output"), str(SNAP4 / "ps_coarse")


def need():
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")


def steps(*st, dirs=(CUSTOM,), env=None):
    need()
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": list(st)}))
    args = [str(APP), "--root", str(ROOT)]
    for d in dirs:
        args += ["--dir", str(d)]
    # (an empty home: the app lists what is in ~/DTFE-output too)
    p = subprocess.run(args + ["--explore-steps", str(f)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "HOME": str(TMP / "home"), "PYTHONUSERBASE": site.getuserbase(),
                            "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen",
                            "LAMINA_ANALYSIS_CACHE": str(TMP / "cache"), **(env or {})})
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def view(req):
    p = subprocess.run([str(LAMINA), "explore", "view"], input=json.dumps([req]), capture_output=True, text=True,
                       check=True)
    return json.loads(p.stdout)[0]


def plane_of(m):
    return np.array([np.nan if v is None else v for v in m["plane"]], float)


def cube_range(a, log=True, clip=0.0):
    """The colour range of the whole cube: 16 x slices at (j + 1/2) n / 16 (lamina's range_planes), cells <= 0
    left out of a log scale, the clip percentiles."""
    n = a.shape[0]
    k = min(n, 16)
    idx = sorted({min(n - 1, int((j + 0.5) * n / k)) for j in range(k)})
    v = np.concatenate([a[i].astype(float).ravel() for i in idx])
    if log:
        v = np.log10(v[v > 0])
    v = v[np.isfinite(v)]
    return float(np.percentile(v, clip)), float(np.percentile(v, 100 - clip))


def t_open():
    d = steps({"tab": 5, "dump": True})[0]
    assert d["tab"] == 5 and d["right"] == "explore", (d["tab"], d["right"])
    assert d["outputs"] == 5, d["outputs"]                  # 2 snapshots x 2 runs + the 2D one
    assert d["output"] == FINE, d["output"]                 # the latest snapshot, its phase-space run
    assert "box 35.0 Mpc" in d["info"], d["info"]
    m = d["map"]
    assert (m["field"], m["axis"], m["index"], m["thickness"]) == ("density", 0, N // 2, 1), m
    a = G[(4, "ps_output", "a_den")]
    np.testing.assert_array_equal(plane_of(m), a[N // 2].astype(float).ravel())
    assert m["cube_range"] and m["log"], m
    lo, hi = cube_range(a)
    assert abs(m["lo"] - lo) < 1e-9 and abs(m["hi"] - hi) < 1e-9, (m["lo"], m["hi"], lo, hi)
    # the picture: the plane transposed, its last column on top, coloured as lamina explore view does
    img = a[N // 2].astype(float).T[::-1].ravel()
    c = view({"op": "colorize", "values": img.tolist(), "cmap": m["cmap"], "log": True, "clip_lo": 0.0,
              "clip_hi": 100.0, "symmetric": False, "vrange": [m["lo"], m["hi"]]})
    assert m["rgb"] == c["rgb"], "colours differ from lamina explore view"
    assert (m["w"], m["h"]) == (N, N)


def t_left_panel():
    """the left panel: one width on every tab (as it starts, after a drag, at its narrowest, in a small window, with every
    group open and every figure set picked), nothing past a page's edge or without its height"""
    tabs = (1, 0, 2, 3, 4, 5)
    st, said = [], []

    def look(what, where=tabs):
        for t in where:
            st.extend([{"tab": t}, {"overflow": True}])
            said.append(f"{what}, tab {t}")

    look("at first")
    st += [{"advanced": True}, {"open_groups": True}]
    look("all open")
    st.append({"drag_left": 620})
    look("dragged to 620")
    st.append({"drag_left": 100})
    look("dragged as far as it goes")
    st.append({"tab": 4})
    for k in range(26):
        st += [{"figure_set": k}, {"overflow": True}]
        said.append(f"figure set {k}")
    st.append({"tab": 5})
    for page in ("Display", "Overlays", "Compare", "Zoom", "3D"):
        st += [{"subtab": page}, {"overflow": True}]
        said.append(f"Explore's {page}")
    st.append({"window": [900, 700]})
    look("a small window")
    st += [{"window": [1400, 900]}, {"drag_left": 500}, {"window": [900, 700]}, {"window": [1400, 900]}]
    look("back from a small window", (1, 5))
    got = [n for n in steps(*st) if "split" in n]
    assert len(got) == len(said), (len(got), len(said))
    least = got[0]["split_min"][0]               # (by the platform's fonts: 413 px on Linux, 608 with the rows on one line)
    assert least <= 540, f"the narrowest page takes {least} px: a long row again"
    for what, n in zip(said, got):
        asked = (460 if what.startswith(("at first", "all open")) else 620 if "620" in what
                 else 500 if what.startswith("back") else 0)
        assert n["split_min"][0] == least and n["split"][0] == max(asked, least), (what, n["split"], n["split_min"], least)
    past = [(what, a["past"]) for what, n in zip(said, got) for a in n["overflow"] if a["past"]]
    assert not past, past[:3]
    # (Qt 6.4 gave a row no height once others of its form were hidden: FormLayout, wrap_row.h)
    cut = [(what, n["cut"]) for what, n in zip(said, got) if n["cut"]]
    assert not cut, cut[:3]
    return f"{len(got)} pages, narrowest {least} px"


def t_keys():
    d = steps({"tab": 5}, {"focus": ""}, {"key": "Right", "dump": True}, {"key": "Shift+Right", "dump": True},
              {"key": "Shift+Left", "dump": True}, {"key": "Left", "dump": True}, {"key": "Down", "dump": True},
              {"focus": "index"}, {"key": "Down", "dump": True}, {"key": "Right", "dump": True},
              {"tab": 1}, {"key": "Right", "dump": True})
    idx = [x["map"]["index"] for x in d]
    assert idx[:4] == [N // 2 + 1, N - 1, N - 11, N - 12], idx
    assert all(x["fired"] for x in d[:5]), [x["fired"] for x in d[:5]]
    assert d[4]["map"]["field"] == d[4]["fields"][1], (d[4]["map"]["field"], d[4]["fields"])
    assert not d[5]["fired"] and d[5]["map"]["field"] == d[4]["map"]["field"], "Down reached a number field's keys"
    assert d[6]["fired"] and d[6]["map"]["index"] == N - 11
    assert not d[7]["fired"] and d[7]["right"] == "panel" and d[7]["tab"] == 1, (d[7]["fired"], d[7]["right"])


def t_smooth_slab():
    from scipy.ndimage import gaussian_filter
    cell = BOX / N
    d = steps({"tab": 5}, {"set": {"smooth": 2 * cell}, "dump": True}, {"set": {"smooth": 0.0, "thickness": 3},
                                                                        "dump": True})
    a = G[(4, "ps_output", "a_den")].astype(float)
    m = d[0]["map"]
    assert abs(m["smooth_mpc"] - 2 * cell) < 0.005, m["smooth_mpc"]     # (the box shows 2 decimals)
    ref = gaussian_filter(a[N // 2], m["smooth_mpc"] / cell, mode="wrap", truncate=4.0)
    np.testing.assert_allclose(plane_of(m), ref.ravel(), rtol=2e-6, atol=1e-9)
    assert "cell" in d[0]["smooth_note"], d[0]["smooth_note"]
    m = d[1]["map"]
    assert m["thickness"] == 3 and not m["cube_range"], (m["thickness"], m["cube_range"])
    i = N // 2
    ref = a[i - 1:i + 2].mean(axis=0)
    np.testing.assert_allclose(plane_of(m), ref.ravel(), rtol=1e-6)


def t_compare():
    d = steps({"tab": 5}, {"set": {"compare": COARSE}, "dump": True}, {"set": {"compare_mode": "ratio"}, "dump": True})
    assert COARSE in d[0]["compare"] and FINE not in d[0]["compare"], d[0]["compare"]
    m = d[0]["map"]
    assert m["compared"] and (m["w"], m["h"]) == (NC, NC), (m["compared"], m["w"], m["h"])
    f = G[(4, "ps_output", "a_den")].astype(float)
    c = G[(4, "ps_coarse", "a_den")].astype(float)
    ic = (N // 2) * NC // N
    blocks = f.reshape(NC, 2, NC, 2, NC, 2).mean(axis=(1, 3, 5))       # the finer run on the coarser cells
    np.testing.assert_allclose(plane_of(m), (blocks[ic] - c[ic]).ravel(), rtol=1e-6, atol=1e-6)
    assert abs(m["lo"] + m["hi"]) < 1e-12, (m["lo"], m["hi"])             # a difference: symmetric about 0
    m = d[1]["map"]
    np.testing.assert_allclose(plane_of(m), np.log10(blocks[ic] / c[ic]).ravel(), rtol=1e-6, atol=1e-6)


def t_readout_arrows_contours():
    d = steps({"tab": 5}, {"hover": [3, 5], "dump": True},
              {"set": {"field": "velocity", "vectors": True}, "dump": True},
              {"set": {"field": "density", "contours": True}, "dump": True})
    a = G[(4, "ps_output", "a_den")]
    cell = BOX / N
    i, j = 3, N - 1 - 5
    want = f"y = {(i + 0.5) * cell:.3f}, z = {(j + 0.5) * cell:.3f} Mpc"
    r = d[0]["readout"]
    assert r.startswith(want), (r, want)
    assert abs(float(r.split("·")[-1]) - float(a[N // 2, i, j])) < 1e-4 * abs(float(a[N // 2, i, j])), r
    # (a phase-space run's velocity is stored as sqrt(a) times the peculiar velocity: the map shows km/s)
    v = np.linalg.norm(G[(4, "ps_output", "a_vel")][N // 2, i, j].astype(float)) * np.sqrt(1 / 2.5)
    assert abs(float(d[1]["readout"].split("·")[-1]) - v) < 1e-4 * v, (d[1]["readout"], v)   # follows the new map
    ar = d[1]["map"].get("arrows")
    assert ar and ar["count"] > 0 and ar["weighting"] == "mass" and ar["ref"] > 0, ar
    ct = d[2]["map"].get("contours")
    assert ct and ct["lines"] > 0 and len(ct["levels"]) >= 3, ct


def t_2d_and_runs():
    d = steps({"tab": 5}, {"select": str(CUSTOM / "plane"), "dump": True},
              {"tab": 1}, {"runs_explore": COARSE, "dump": True})
    assert d[0]["selected"] and d[0]["output"] == str(CUSTOM / "plane"), d[0]["output"]
    m = d[0]["map"]
    assert (m["w"], m["h"], m["axis"]) == (32, 32, 2), (m["w"], m["h"], m["axis"])
    np.testing.assert_array_equal(plane_of(m), G["plane"].astype(float).ravel())
    assert "2D" in d[0]["info"], d[0]["info"]
    assert d[1]["tab"] == 5 and d[1]["right"] == "explore" and d[1]["output"] == COARSE, (d[1]["tab"], d[1]["output"])
    assert d[1]["map"]["w"] == NC


def void_run():
    """A 32^3 density with underdense blobs in a periodic 50 Mpc box (as py_lamina_explore_voids_test)."""
    rng = np.random.default_rng(4)
    n = 32
    x = np.indices((n, n, n)).astype(float)
    rho = np.ones((n, n, n))
    for _ in range(14):
        c = rng.uniform(0, n, 3)
        s = rng.uniform(1.5, 4.0, 3)
        d2 = sum((((x[a] - c[a] + n / 2) % n - n / 2) / s[a]) ** 2 for a in range(3))
        rho -= rng.uniform(0.4, 0.8) * np.exp(-0.5 * d2)
    rho += 0.05 * rng.standard_normal(rho.shape)
    d = TMP / "voidrun"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ps_output.a_den").write_bytes(np.clip(rho, 0.05, None).astype(np.float32).tobytes())
    (d / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 50, 0, 50, 0, 50]}))
    return d / "ps_output"


def python_overlay(root, sigma, shape, dashed, axis, index, rmin=0.0, rmax=0.0, depth=0.0, n=32, box=50.0):
    """What grids.py / explore_voids.py draw for this slice, from lamina's catalogue (the same cache: no search)."""
    import grids as G
    pr = subprocess.run([str(LAMINA), "voids", str(root) + ".a_den", "--json", "--smooth-mpc", repr(sigma),
                         "--cache-dir", str(TMP / "cache" / "lamina")], capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    res = json.loads(pr.stdout.strip().splitlines()[-1])
    res["_centres"] = np.asarray(res["centres_mpc"], dtype=np.float64).reshape(-1, 3)
    res["_r_v"] = np.array([np.nan if v is None else v for v in res["r_v_mpc"]], dtype=np.float64)
    res["_shown"] = np.asarray(res["distinct"], dtype=bool)
    res["_r_eff"] = np.array([np.nan if v is None else v for v in res["r_eff_mpc"]], dtype=np.float64)
    res["_r_ell"] = G.drawn_ellipsoids(res)["r"]
    res["_shown_ell"] = G.ellipsoid_sample(res)
    radius = "_r_ell" if shape == "ellipsoid" else "_r_v"
    keep = np.asarray(res["_shown_ell" if radius == "_r_ell" else "_shown"], dtype=bool).copy()
    r = np.asarray(res[radius], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        if rmin > 0:
            keep &= r >= rmin
        if rmax > 0:
            keep &= r <= rmax
        if depth < 0:                                       # choice 28
            keep &= np.array([np.nan if v is None else v for v in res["delta"]], float) <= depth
    rows = np.nonzero(keep)[0]
    dd = G.drawn_ellipsoids(res)
    M = dd["M"][rows]
    other = (res["_r_v"][rows] if shape == "ellipsoid" else res["_r_eff"][rows]) if dashed else None
    v = {"rows": rows, "centres": res["_centres"][rows], "box": float(res["box_mpc"]), "shape": shape,
         "periodic": bool(res.get("periodic", True)), "r_v": res["_r_v"][rows], "M": M,
         "reach": np.sqrt(np.einsum("kij,kij->ki", M, M)), "other": other}
    cell = box / n
    rest = [a for a in range(3) if a != axis]
    ov = G.void_overlay(v, axis, (index + 0.5) * cell, rest, [0.0, 0.0], [box, box], n, n, cell / 2, v["periodic"])
    res["_v"] = v
    return [int(k) for k in rows], ov, res


def same_overlay(got, want):
    """lamina-app's overlay == grids.void_overlay's (ellipse angles mod 180: an eigenvector's sign)."""
    for kind in ("circles", "dashed", "marks", "ellipses"):
        g, w = got[kind], [list(x) for x in want[kind]]
        assert len(g) == len(w), (kind, len(g), len(w))
        for a, b in zip(g, w):
            if kind == "marks":
                assert np.allclose(a[:2], b[:2], rtol=1e-9, atol=1e-9) and a[2] == b[2] and a[3] == b[3], (kind, a, b)
                continue
            if kind == "ellipses":
                d = (a[4] - b[4]) % 180.0
                assert min(d, 180 - d) < 1e-6 or abs(a[2] - a[3]) < 1e-9, (a, b)
                a, b = a[:4] + a[5:], b[:4] + b[5:]
            assert np.allclose(a, b, rtol=1e-9, atol=1e-9), (kind, a, b)


def t_voids():
    root = void_run()
    sig = 3.2
    # the slice through the first void drawn (its centre's cell along x)
    first = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig}, "dump": True},
                  dirs=(CUSTOM, root.parent))[-1]
    rows0, _ov, res = python_overlay(root, sig, "ellipsoid", False, 0, first["map"]["index"])
    assert rows0, "no voids drawn"
    at = int(np.floor(res["_centres"][rows0[0]][0] / (50.0 / 32))) % 32
    d = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig, "index": at},
                                                  "dump": True},
              {"set": {"void_dashed": True}, "dump": True},
              {"set": {"void_shape": "sphere"}, "dump": True},
              {"set": {"void_shape": "ellipsoid", "void_dashed": False, "void_depth": -0.3}, "dump": True},
              dirs=(CUSTOM, root.parent))
    d = [x for x in d if "outputs" in x]                    # the dumps (not the select step's note)
    v0 = d[0]["voids"]
    assert v0["enabled"] and v0["error"] is None and v0["minima"] > 0, v0
    idx = d[0]["map"]["index"]
    for dump, (shape, dashed, depth) in zip(d, (("ellipsoid", False, 0.0), ("ellipsoid", True, 0.0),
                                                ("sphere", True, 0.0), ("ellipsoid", False, -0.3))):
        rows, ov, res = python_overlay(root, sig, shape, dashed, 0, idx, depth=depth)
        v = dump["voids"]
        assert v["rows"] == rows, (shape, dashed, depth, v["rows"], rows)
        same_overlay(v["overlay"], ov)
    assert len(d[3]["voids"]["rows"]) < len(d[0]["voids"]["rows"]), "the depth filter kept every void"
    # a click on a drawn ellipse names its void; Go to its centre shows the slice through it
    ell = d[0]["voids"]["overlay"]["ellipses"]
    assert ell, "no ellipse on the middle slice"
    x, y, _rx, _ry, _a, k = ell[0]
    d2 = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig}},
               {"set": {"index": at}}, {"click": [x, y], "dump": True}, {"set": {"index": (at + 7) % 32}},
               {"press": "void_go", "dump": True}, dirs=(CUSTOM, root.parent))
    d2 = [x for x in d2 if "outputs" in x]
    v = d2[0]["voids"]
    assert f"void {k}" in v["info"] and v["go_enabled"], v["info"][:200]
    cx = res["_centres"][k][0]
    want = int(np.floor(cx / (50.0 / 32))) % 32
    assert d2[1]["map"]["index"] == want, (d2[1]["map"]["index"], want)
    return f"{v0['minima']} minima, {len(d[0]['voids']['rows'])} drawn, {len(d[3]['voids']['rows'])} at δ ≤ -0.3"


def python_critical(root, sigma, axis, index, persist=0.0, box_only=False, kinds=(0, 1, 2, 3), n=32, box=50.0,
                    split=False):
    """explore_critical._crit_overlay's points [x, y, kind, own, row] from lamina critical's JSON (the same cache)."""
    import grids as G
    pr = subprocess.run([str(LAMINA), "critical", str(root) + ".a_den", "--field", "density", "--smooth-mpc",
                         repr(sigma), "--cache-dir", str(TMP / "cache" / "lamina")],
                        capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    res = json.loads(pr.stdout.strip().splitlines()[-1])
    nan = lambda v: np.array([np.nan if (x is None or isinstance(x, str)) else x for x in v], float)
    cell = box / n
    rest = [a for a in range(3) if a != axis]
    pts = []
    for t, k in enumerate(("minima", "saddle1", "saddle2", "maxima")):
        if t not in kinds:
            continue
        p = res["points"][k]
        keep = np.ones(len(p["nu"]), bool)
        with np.errstate(invalid="ignore"):
            if persist > 0:
                keep &= nan(p["persistence"]) >= persist
        if box_only and k in ("minima", "maxima"):
            keep &= np.asarray(p["box_extremum"], bool)
        if not split:                                   # the grid's split points: hidden unless ticked
            keep &= ~np.asarray(p["split"], bool)
        rows = np.nonzero(keep)[0]
        if not len(rows):
            continue
        c = np.asarray(p["pos_mpc"], float).reshape(-1, 3)[rows]
        for x, y, j, own in G.void_marks(c, np.full(len(rows), float(res["sigma_mpc"])), float(res["box_mpc"]),
                                         axis, (index + 0.5) * cell, rest, [0.0, 0.0], [box, box], n, n, cell / 2,
                                         bool(res.get("periodic", True))):
            pts.append([x, y, t, bool(own), int(rows[j])])
    return pts, res


def t_critical():
    root = void_run()
    sig = 3.2
    d = steps({"tab": 5}, {"select": str(root)}, {"set": {"void_sigma": sig, "crit": True}, "dump": True},
              {"set": {"crit_persist": 0.2}, "dump": True},
              {"set": {"crit_box": True}, "dump": True},
              {"set": {"crit_saddle1": False, "crit_saddle2": False}, "dump": True},
              {"set": {"crit_persist": 0.0, "crit_box": False, "crit_saddle1": True, "crit_saddle2": True,
                       "crit_split": True}, "dump": True},
              dirs=(CUSTOM, root.parent))
    d = [x for x in d if "outputs" in x]
    c0 = d[0]["critical"]
    assert c0["ticked"] and c0["error"] is None and not c0["searching"], c0
    assert c0["suffix"] == " ln(1+δ)", c0["suffix"]           # the density's persistence is in ln(1 + delta)
    m = d[0]["map"]
    for dump, (persist, box_only, kinds, split) in zip(d, ((0.0, False, (0, 1, 2, 3), False),
                                                           (0.2, False, (0, 1, 2, 3), False),
                                                           (0.2, True, (0, 1, 2, 3), False), (0.2, True, (0, 3), False),
                                                           (0.0, False, (0, 1, 2, 3), True))):
        want, res = python_critical(root, sig, m["axis"], m["index"], persist, box_only, kinds, split=split)
        got = dump["critical"]["points"]
        assert len(got) == len(want), (persist, box_only, kinds, len(got), len(want))
        for a, b in zip(got, want):
            assert np.allclose(a[:2], b[:2], rtol=1e-9, atol=1e-9) and a[2:] == b[2:], (a, b)
    n0, n1 = (len(d[k]["critical"]["points"]) for k in (0, 1))
    assert n1 < n0, "the persistence cut kept every point"
    assert len(d[4]["critical"]["points"]) >= n0, "the split points ticked drew fewer"
    assert "Euler" in c0["note"] or "χ" in c0["note"], c0["note"]
    # the readout names the point under the mouse
    x, y, t, _own, row = d[0]["critical"]["points"][0]
    h = steps({"tab": 5}, {"select": str(root)}, {"set": {"void_sigma": sig, "crit": True}},
              {"hover": [int(x), int(y)], "dump": True}, dirs=(CUSTOM, root.parent))
    r = [z for z in h if "outputs" in z][0]["readout"]
    assert any(k in r for k in ("minimum", "1-saddle", "2-saddle", "maximum")) and "ν" in r, r
    # a smoothed map: the points follow the map's own smoothing (default), or the voids' sigma when chosen
    s = steps({"tab": 5}, {"select": str(root)}, {"set": {"void_sigma": sig, "smooth": 2.0, "crit": True}, "dump": True},
              {"set": {"crit_smooth": 1}, "dump": True}, dirs=(CUSTOM, root.parent))
    s = [z for z in s if "outputs" in z]
    ms = s[0]["map"]
    assert ms["smooth_mpc"] > 0 and abs(ms["smooth_mpc"] - sig) > 1e-3, ms["smooth_mpc"]
    c, cv = s[0]["critical"], s[1]["critical"]
    assert c["smooth"] == "map" and abs(c["sigma"] - ms["smooth_mpc"]) < 1e-9, (c["smooth"], c["sigma"])
    want, rm = python_critical(root, ms["smooth_mpc"], ms["axis"], ms["index"], 0.0, False, (0, 1, 2, 3))
    assert abs(float(rm["sigma_mpc"]) - ms["smooth_mpc"]) < 1e-6 and len(c["points"]) == len(want), \
        (rm["sigma_mpc"], len(c["points"]), len(want))
    assert cv["smooth"] == "voids" and abs(cv["sigma"] - sig) < 1e-9, (cv["smooth"], cv["sigma"])
    want, _ = python_critical(root, sig, ms["axis"], ms["index"], 0.0, False, (0, 1, 2, 3))
    assert len(cv["points"]) == len(want), (len(cv["points"]), len(want))
    return (f"{n0} points on the slice, {n1} with persistence >= 0.2, Euler {res['euler']}; "
            f"{len(c['points'])} at the map's sigma {ms['smooth_mpc']:.3g}")


def flow_cpp(req):
    """lamina explore flow's lines for a request (the app must draw the same)."""
    p = subprocess.run([str(LAMINA), "explore", "flow", "--root", str(ROOT), "--dir", str(CUSTOM)],
                       input=json.dumps([req]), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)[0]


def same_lines(got, want):
    num = lambda v: np.nan if v is None or isinstance(v, str) else float(v)
    assert len(got) == len(want), (len(got), len(want))
    for a, b in zip(got, want):
        a = np.array([[num(x) for x in p] for p in a], float)
        b = np.array([[num(x) for x in p] for p in b], float)
        assert a.shape == b.shape and np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True), (a.shape, b.shape)


def t_flow():
    d = steps({"tab": 5}, {"set": {"flow_mode": "stream"}, "dump": True},
              {"set": {"flow_colour": "speed"}, "dump": True},
              {"set": {"flow_mode": "path"}, "dump": True},
              {"set": {"flow_seeds": "area", "flow_colour": "white"}, "dump": True},
              {"set": {"flow_mode": "streak", "flow_colour": "across"}, "dump": True},
              {"set": {"index": 3}, "dump": True},
              {"set": {"flow_mode": "off"}, "dump": True},
              {"set": {"flow_count": 24}, "dump": True}, {"set": {"flow_count": 200}, "dump": True},
              {"set": {"flow_count": 0}, "dump": True}, {"set": {"flow_count": 5}, "dump": True},
              {"set": {"flow_mode": "particles", "flow_count": 300}, "dump": True},
              {"set": {"flow_mode": "stream"}, "dump": True}, {"set": {"flow_mode": "particles"}, "dump": True},
              {"set": {"flow_count": 100}, "dump": True})
    d = [x for x in d if "outputs" in x]
    m = d[0]["map"]
    cell = BOX / N
    rest = [a for a in range(3) if a != m["axis"]]
    base = {"op": "compute", "output": FINE, "axis": m["axis"], "rest": rest, "lo": [0.0, 0.0], "hi": [BOX, BOX],
            "count": 32, "position": (m["index"] + 0.5) * cell}
    other = str(ROOT / "TNG50-3-Dark" / "snapdir_003" / "ps_output")
    reqs = [dict(base, mode="stream"), dict(base, mode="stream"), dict(base, mode="path", other=other),
            dict(base, mode="path", other=other, seeding="area"), dict(base, mode="streak", other=other),
            dict(base, mode="streak", other=other, position=3.5 * cell)]
    for k, (dump, req) in enumerate(zip(d, reqs)):
        f = dump["flow"]
        want = flow_cpp(req)
        assert "error" not in want, want
        assert not f["busy"] and f["lines"], (k, f["note"])
        same_lines(f["lines"], want["lines"])
        assert f["heads"] == len(want["heads"]), (k, f["heads"], len(want["heads"]))
        assert f["segments"] == sum(len(ln) - 1 for ln in want["lines"] if len(ln) >= 2), k
    f0, f1, f2, f3, f4 = (d[k]["flow"] for k in range(5))
    assert f0["from"] == ["from z = 2.00"] and not f0["from_enabled"] and f2["from_enabled"], (f0["from"], f2)
    assert "streamlines of the in-plane velocity at z = 1.50" in f0["note"], f0["note"]
    assert "across the slice" in f0["key_label"] and len({g[1] for g in f0["groups"]}) > 3, f0["groups"][:5]
    assert f1["key_label"].startswith("speed") and f1["key_range"][0] == "0", f1["key_label"]
    assert f2["seeds_enabled"] and "path lines, z = 2.00 → 1.50 through 2 snapshots" in f2["note"], f2["note"]
    assert f2["colour"] == "across" and "distance from the slice" in f2["key_label"], (f2["colour"], f2["key_label"])
    assert f3["key_label"] == "" and {g[1] for g in f3["groups"]} == {"#ffffff"}, f3["groups"]
    alphas = sorted({round(g[0], 3) for g in f3["groups"]})
    assert alphas and set(alphas) <= {0.28, 0.44, 0.6, 0.76, 0.92}, alphas   # a path line fades in to its later end
    assert f4["dots"] > 0 and not f4["seeds_enabled"], f4
    assert d[6]["flow"]["note"] == "" and "lines" not in d[6]["flow"], d[6]["flow"]
    counts = [d[k]["flow"]["count"] for k in range(7, 11)]
    assert f0["count"] == 32 and counts == [24, 128, 1, 5], (f0["count"], counts)   # any whole number, 1 .. 128
    # particle paths go to 256 a side (slow past 128); the other modes stop at 128 and give the choice back after
    pc = [(d[k]["flow"]["count"], d[k]["flow"]["count_max"], d[k]["flow"]["count_suffix"]) for k in range(11, 15)]
    assert pc == [(256, 256, "/side · slow"), (128, 128, "/side"), (256, 256, "/side · slow"), (100, 256, "/side")], pc
    return f"{len(f0['lines'])} streamlines, {len(f2['lines'])} path lines, {len(f4['lines'])} streaklines"


def t_flow_resolution():
    """The Flow resolution menu: the quick level, doubling up to the grid's own cells (sizes, 'slow' tips), lines
    as lamina explore flow makes them at the level chosen (path lines through both snapshots too)."""
    env = {"LAMINA_FLOW_N": "4"}
    d = steps({"tab": 5}, {"set": {"flow_mode": "stream"}, "dump": True},
              {"set": {"flow_res": {"data": 16}}, "dump": True},
              {"set": {"flow_mode": "path"}, "dump": True},
              {"set": {"flow_mode": "particles"}, "dump": True}, env=env)
    d = [x for x in d if "outputs" in x]
    f0, f1, f2, f3 = (x["flow"] for x in d)
    levels = [r["n"] for r in f0["resolutions"]]
    assert levels == [4, 8, 16] and f0["resolution"] == 4 and f0["resolution_enabled"], f0["resolutions"]
    texts = [r["text"] for r in f0["resolutions"]]
    assert texts[0] == "4³ · quick" and texts[2].startswith("16³ (the grid's own) · ") and "GB a snapshot" in texts[1], \
        texts
    assert "read from disk" in f0["resolutions"][2]["tip"], f0["resolutions"][2]["tip"]
    assert f1["resolution"] == 16 and f2["resolution"] == 16 and not f3["resolution_enabled"], (f1, f3)
    m = d[0]["map"]
    cell = BOX / N
    rest = [a for a in range(3) if a != m["axis"]]
    base = {"op": "compute", "output": FINE, "axis": m["axis"], "rest": rest, "lo": [0.0, 0.0], "hi": [BOX, BOX],
            "count": 32, "position": (m["index"] + 0.5) * cell, "flow_n": 4}
    other = str(ROOT / "TNG50-3-Dark" / "snapdir_003" / "ps_output")
    for dump, req in ((d[0], dict(base, mode="stream")), (d[1], dict(base, mode="stream", resolution=16)),
                      (d[2], dict(base, mode="path", other=other, resolution=16))):
        f = dump["flow"]
        want = flow_cpp(req)
        assert "error" not in want, want
        assert not f["busy"] and f["lines"], f["note"]
        same_lines(f["lines"], want["lines"])
    assert "16³" in f1["note"] and "averaged" not in f1["note"], f1["note"]
    return f"levels {levels}; stream at 4 and 16, path lines at 16 = lamina explore flow"


def t_flow_save():
    """A saved map with flow lines: the bundle names its overlays (overlay_words) and the title gets them only with
    the save option 'title_overlays' (and only those its own options draw); the lines at flow_width (default half)."""
    import shutil
    import sys
    bundle = TMP / "fbundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    d = steps({"tab": 5}, {"set": {"flow_mode": "streak"}, "dump": True}, {"save_bundle": {"dir": str(bundle)}})
    assert [x for x in d if "outputs" in x][0]["flow"]["lines"]
    b = json.loads((bundle / "figure.json").read_text())
    words = b["overlay_words"]
    flow = [w for k, w in words if k == "arrows" and "streaklines" in w]
    assert flow and flow[0].startswith("streaklines z = 2.00–1.50"), words
    sys.path.insert(0, str(REPO / "python" / "plot"))
    import figsave
    import plot_explore_figure as PE
    off, on = figsave.options({}), figsave.options({"title_overlays": True})
    assert off["flow_width"] == 0.5 and PE.overlay_words(b, off, {}) == "", off
    got = PE.overlay_words(b, on, {})
    assert " · " + flow[0] in got, got
    assert flow[0] not in PE.overlay_words(b, dict(on, arrows=False), {}), "arrows off: the lines are not drawn"
    return got


def particles(snap, on):
    """Dark-matter particles in (or out of) a snapshot's combined file: 4000 on X0 + S a^2, shuffled, IDs > 2^63."""
    import h5py
    f = ROOT / "TNG50-3-Dark" / f"snapdir_{snap:03d}" / f"combined_{snap:03d}.hdf5"
    with h5py.File(f, "a") as h:
        if "PartType1" in h:
            del h["PartType1"]
        if not on:
            return
        rng = np.random.default_rng(5)
        n = 4000
        ids = np.uint64(2) ** np.uint64(63) + np.arange(n, dtype=np.uint64) * np.uint64(7919)
        x0, sv = rng.uniform(0, BOX, (n, 3)), rng.normal(0, 3.0, (n, 3))
        a = float(h["Header"].attrs["Time"])
        hub = 100 * 0.6774 * np.sqrt(0.3089 / a ** 3 + 0.6911)
        o = np.random.default_rng(snap).permutation(n)
        g = h.create_group("PartType1")
        g["Coordinates"] = (np.mod(x0 + sv * a * a, BOX)[o] * 1000).astype(np.float32)
        g["ParticleIDs"] = ids[o]
        g["Velocities"] = (a * a * hub * 2 * sv * a / np.sqrt(a))[o].astype(np.float32)


def t_flow_particles():
    try:
        particles(4, False)
        particles(3, False)
        d0 = steps({"tab": 5}, {"set": {"flow_mode": "particles"}, "dump": True})
        particles(4, True)
        d1 = steps({"tab": 5}, {"set": {"flow_mode": "particles"}, "dump": True})
        particles(3, True)
        d2 = steps({"tab": 5}, {"set": {"flow_mode": "particles", "flow_colour": "across"}, "dump": True})
    finally:
        particles(4, False)
        particles(3, False)
    f0, f1, f2 = ([x for x in d if "outputs" in x][0]["flow"] for d in (d0, d1, d2))
    assert "No particle paths: combined_004.hdf5 holds no PartType1" in f0["note"] and not f0.get("lines"), f0["note"]
    assert "no particle paths: at z = 2.00" in f1["note"] and "combined_003.hdf5" in f1["note"], f1["note"]
    m = [x for x in d2 if "outputs" in x][0]["map"]
    rest = [a for a in range(3) if a != m["axis"]]
    req = {"op": "compute", "mode": "particles", "output": FINE, "axis": m["axis"], "rest": rest, "lo": [0.0, 0.0],
           "hi": [BOX, BOX], "count": 32, "position": (m["index"] + 0.5) * (BOX / N),
           "other": str(ROOT / "TNG50-3-Dark" / "snapdir_003" / "ps_output")}
    try:
        particles(4, True)
        particles(3, True)
        want = flow_cpp(req)
    finally:
        particles(4, False)
        particles(3, False)
    assert "error" not in want and want["lines"], want.get("error")
    assert not f2["busy"] and f2["lines"], f2["note"]
    same_lines(f2["lines"], want["lines"])
    assert "particle paths (the slice's own particles, by ID), z = 2.00 → 1.50 through 2 snapshots" in f2["note"], \
        f2["note"]
    assert "distance from the slice" in f2["key_label"] and not f2["seeds_enabled"] and f2["from_enabled"], f2
    alphas = sorted({round(g[0], 3) for g in f2["groups"]})
    assert alphas and max(alphas) > min(alphas), alphas          # faded in to the later end, as a path line
    return f"{len(f2['lines'])} particle paths drawn = lamina explore flow; the notes without particle files"


def t_grid():
    d = steps({"tab": 5}, {"press": "grid_fill_z"}, {"set": {"grid_toggle": True}, "dump": True},
              {"set": {"index": 3}, "dump": True},
              {"set": {"grid_shared": False}, "dump": True},
              {"set": {"grid_layout": "2x2"}}, {"press": "grid_fill_f", "dump": True},
              {"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_t", "dump": True},
              {"set": {"grid_merge": True}, "dump": True},
              {"set": {"field": "velocity"}, "dump": True})
    d = [x for x in d if "outputs" in x]
    g0 = d[0]["grid"]
    assert g0["shown"] and not g0["busy"], g0["state"]
    s3, s4 = (str(ROOT / "TNG50-3-Dark" / f"snapdir_00{k}" / "ps_output") for k in (3, 4))
    assert [p["root"] for p in g0["panels"]] == [s3, s4], g0["panels"]
    assert g0["labels"] == ["z = 2.00", "z = 1.50"], g0["labels"]
    cell = BOX / N

    def img(snap, prefix, i):
        return G[(snap, prefix, "a_den")][i].astype(float).T[::-1].ravel()

    # choice 27: one range from both panels' values pooled and clipped once
    for dump, i in ((d[0], N // 2), (d[1], 3)):
        g = dump["grid"]
        assert [p["index"] for p in g["panels"]] == [i, i], g["panels"]
        want = view({"op": "value_range", "values": np.concatenate([img(3, "ps_output", i),
                                                                       img(4, "ps_output", i)]).tolist(),
                     "log": True, "clip": [0.0, 100.0], "symmetric": False})
        for p in g["panels"]:
            assert abs(p["lo"] - want[0]) < 1e-12 and abs(p["hi"] - want[1]) < 1e-12, (p, want)
        assert g["bar"] and abs(g["bar"][0] - want[0]) < 1e-12, g["bar"]
        assert f"x = {(i + 0.5) * cell:.2f} Mpc" in g["state"], g["state"]
    # unticked: every panel on its own range
    for p, snap in zip(d[2]["grid"]["panels"], (3, 4)):
        want = view({"op": "value_range", "values": img(snap, "ps_output", 3).tolist(), "log": True,
                     "clip": [0.0, 100.0], "symmetric": False})
        assert abs(p["lo"] - want[0]) < 1e-12 and abs(p["hi"] - want[1]) < 1e-12, (p, want)
    # this snapshot across fields: four quantities, no shared bar, labels name the fields
    g3 = d[3]["grid"]
    assert len(g3["panels"]) == 4 and len({p["field"] for p in g3["panels"]}) == 4, g3["panels"]
    assert g3["bar"] is None and all(lab for lab in g3["labels"]), g3["labels"]
    # choice 26: the coarse run's panel shows the cell of ITS grid holding the map's place
    g4 = d[4]["grid"]
    assert [p["root"] for p in g4["panels"]] == [FINE, COARSE], g4["panels"]
    pos = (3 + 0.5) * cell
    assert [p["index"] for p in g4["panels"]] == [3, int(pos // (BOX / NC))], g4["panels"]
    assert g4["merge_enabled"] and d[5]["grid"]["size"][3] == 0 and g4["size"][3] == 6, (g4["size"], d[5]["grid"])
    # another field on the map: the map comes back
    assert not d[6]["grid"]["shown"] and d[6]["map"]["field"] == "velocity", d[6]["grid"]
    return f"panels {[p['index'] for p in g4['panels']]} at {pos:.2f} Mpc"


def t_grid_nested():
    """The nested zoom (explore_grid.py): 2 x 2 runs clockwise, each step the middle third of the one before on whole
    cells (at least 4), a drag sets the next step's square, the map's field followed, Reset, the squares and lines,
    the saved figure; squares to evaluate without a tessellation or a particle snapshot say why."""
    import shutil

    import explore  # noqa: F401  (explore_grid imports explore back)
    import explore_grid as EG
    first = steps({"tab": 5}, {"set": {"grid_layout": "2x2"}}, {"set": {"grid_zoom": True}, "dump": True})[-1]["grid"]
    assert first["shown"] and first["zoom"] and not first["merge_enabled"], first["state"]
    T, gap = first["size"][2], first["size"][3]
    order = EG.zoom_order(2, 2)
    assert order == [0, 1, 3, 2] and first["links"]["T"] == T and gap > 0, (order, first["links"], gap)

    def want(rels):
        regs, cells = [EG.ZOOM_FULL], [(0, N, 0, N)]
        for k in range(1, 4):
            r, c = EG.zoom_region(regs[-1], rels.get(k) or EG.ZOOM_DEFAULT, (N, N))
            regs.append(r)
            cells.append(tuple(int(v) for v in c))
        return regs, cells

    def same(g, rels):
        regs, cells = want(rels)
        for k, cell in enumerate(order):
            p = g["panels"][cell]
            assert p["step"] == k and np.allclose(p["region"], regs[k], rtol=0, atol=1e-12), (k, p, regs[k])
            assert tuple(p["cells"]) == cells[k], (k, p["cells"], cells[k])
            assert (p["n0"], p["n1"]) == (cells[k][1] - cells[k][0], cells[k][3] - cells[k][2]), p
        assert len(g["links"]["rects"]) == 3 and len(g["links"]["lines"]) == 6, g["links"]
        assert g["labels"][0].startswith("1") and g["labels"][1].startswith("2"), g["labels"]

    same(first, {})
    bundle = TMP / "nested_bundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    d = steps({"tab": 5}, {"set": {"grid_layout": "2x2"}}, {"set": {"grid_zoom": True}},
              {"drag": [0, 0, T / 2, T / 2], "dump": True},                     # step 0's top-left quarter: step 1
              {"drag": [5, T + gap + 5, 30, T + gap + 30], "dump": True},       # on the last panel: nothing after it
              {"set": {"field": "velocity"}, "dump": True},                     # the panels of the map follow it
              {"set": {"index": 3}, "dump": True},
              {"save_bundle": {"dir": str(bundle)}}, {"save": {"path": str(TMP / "nested.png")}},
              {"press": "grid_zoom_reset", "dump": True},
              {"set": {"grid_zoom_kind": "exact"}, "dump": True},
              {"set": {"grid_zoom_kind": "point"}, "dump": True},
              {"set": {"grid_zoom": False}, "dump": True})
    dumps = [x for x in d if "outputs" in x]
    drag, last, vel, idx, reset, exact, point, off = dumps
    rel = EG.zoom_square(0.0, 0.5, 0.5, 1.0)
    assert np.allclose(drag["grid"]["zoom_rel"]["1"], rel), drag["grid"]["zoom_rel"]
    same(drag["grid"], {1: rel})
    assert "the last panel" in last["grid"]["state"] and last["grid"]["zoom_rel"] == drag["grid"]["zoom_rel"]
    g = vel["grid"]
    assert g["shown"] and all(p["field"] == "velocity" for p in g["panels"]), [p["field"] for p in g["panels"]]
    same(g, {1: rel})
    assert idx["grid"]["shown"] and all(p["index"] == 3 for p in idx["grid"]["panels"]), idx["grid"]["panels"]
    fig = json.loads((bundle / "figure.json").read_text())
    pairs = fig["zoom"]["pairs"]
    assert [(a, b, side) for a, b, _sq, side in pairs] == [(0, 1, "right"), (1, 3, "below"), (3, 2, "left")], pairs
    assert np.allclose(pairs[0][2], rel), pairs[0]
    saved = next(e for e in d if "saved" in e)
    assert saved["saved"] and (TMP / "nested.png").stat().st_size > 1000, saved
    assert reset["grid"]["zoom_rel"] == {}, reset["grid"]["zoom_rel"]
    same(reset["grid"], {})
    # evaluated squares: none can run here (a snapshot without particles, no tessellation): each panel after the
    # first its square magnified, and why
    ge = exact["grid"]
    assert [ge["panels"][c]["zoom_shown"] for c in order[1:]] == ["magnified"] * 3, ge["panels"]
    assert "exact cell averages" in ge["zoom_text"] and ge["zoom_queue"] == 0 and ge["zoom_running"] is None, ge
    gp = point["grid"]
    assert "tessellation" in gp["zoom_text"], gp["zoom_text"]
    assert [gp["panels"][c]["n0"] for c in order[1:]] == [1024] * 3, [p["n0"] for p in gp["panels"]]   # sampled
    assert off["grid"]["shown"] and not off["grid"]["zoom"] and "links" not in off["grid"], off["grid"].keys()
    return f"tile {T}, gap {gap}; steps {want({1: rel})[1]}"


def t_grid_voids():
    """Each grid panel draws its own output's voids (explore_voids._panel_voids), clipped to its tile: the whole
    slice's and a nested zoom square's outlines are grids.void_overlay's over that panel's extent."""
    import explore  # noqa: F401
    import explore_grid as EG
    import grids as G
    root = void_run()
    sig = 3.2
    rows, _ov, res = python_overlay(root, sig, "ellipsoid", False, 0, 16)
    # the slice through the first void drawn, a square on it for the second panel
    k0 = rows[0]
    c = res["_centres"][k0]
    idx = int(np.floor(c[0] / (50.0 / 32))) % 32
    d = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig, "index": idx}},
              {"set": {"grid_layout": "1x2"}}, {"set": {"grid_zoom": True}, "dump": True},
              dirs=(CUSTOM, root.parent))[-1]
    g = d["grid"]
    assert g["shown"] and g["void_outlines"] > 0, (g["state"], g.get("void_outlines"))
    assert d["map"]["index"] == idx, (d["map"]["index"], idx)
    rows, _ov, res = python_overlay(root, sig, "ellipsoid", False, 0, idx)
    v = res["_v"]
    T = g["size"][2]
    cell = 50.0 / 32
    total = 0
    for k, c in enumerate(EG.zoom_order(1, 2)):
        p = g["panels"][c]
        u0, u1, v0, v1 = p["region"]
        ov = G.void_overlay(v, 0, (idx + 0.5) * cell, [1, 2], [u0 * 50, v0 * 50], [u1 * 50, v1 * 50], T, T, cell / 2,
                            v["periodic"])
        n = len(ov["circles"]) + len(ov["ellipses"]) + len(ov["dashed"])
        assert p["voids"] == n, (k, p["voids"], n)
        total += n
    assert g["void_outlines"] == total, (g["void_outlines"], total)
    return f"{g['panels'][0]['voids']} + {g['panels'][1]['voids']} outlines"


def t_rescan_vanished():
    """A run trashed from outside while Explore shows it: after the Runs tab's rescan the output is no longer listed
    (explore.refresh_if_vanished), the map shows another one."""
    import shutil
    gone = TMP / "gone_runs"
    shutil.rmtree(gone, ignore_errors=True)
    gone.mkdir()
    for f in CUSTOM.glob("plane.*"):
        shutil.copy(f, gone / f.name.replace("plane", "trash"))
    root = str(gone / "trash")
    files = [str(f) for f in gone.glob("trash.*")]
    d = steps({"tab": 5}, {"select": root}, {"dump": True}, {"remove": files}, {"rescan": True}, {"dump": True},
              dirs=(CUSTOM, gone))
    before, after = [x for x in d if "outputs" in x]
    removed = next(x for x in d if "removed" in x)
    assert before["output"] == root, before["output"]
    assert removed["removed"] == len(files), removed
    assert after["output"] != root and after["outputs"] == before["outputs"] - 1, (after["output"], after["outputs"])
    return f"{len(files)} files gone; now {Path(after['output']).name}"


def t_open_output():
    """Open Output (explore.open_file, extended: Luuk's choice of 16 Dec): any grid file of an output (not only den/vel)
    or a folder of outputs; listed under 'Opened files' (the figure grid's menus too), an output listed already shown
    where it is, remembered with the state and listed again in the next session, dropped by a rescan once gone."""
    import shutil
    far = TMP / "elsewhere"
    shutil.rmtree(far, ignore_errors=True)
    far.mkdir()
    for f in CUSTOM.glob("plane.*"):
        shutil.copy(f, far / f.name.replace("plane", "far"))
    for f in SNAP4.glob("ps_coarse.*"):
        shutil.copy(f, far / f.name.replace("ps_coarse", "cube"))
    fr, cube = str(far / "far"), str(far / "cube")
    d = steps({"tab": 5}, {"dump": True}, {"open": fr + ".a_streams"}, {"dump": True}, {"open": str(far)},
              {"dump": True}, {"open": FINE + ".a_den"}, {"dump": True}, {"open": str(TMP / "nothing_here")},
              {"set": {"grid_toggle": True}}, {"dump": True}, {"state": True})
    dumps = [x for x in d if "outputs" in x and "groups" in x]
    base = dumps[0]["outputs"]
    opens = [x for x in d if "opened" in x]
    # a streams file (Python's dialog: den/vel only) opens its output under 'Opened files', with the sidecar's box
    assert opens[0]["opened"] and opens[0]["output"] == fr, opens[0]
    a = dumps[1]
    assert a["outputs"] == base + 1 and a["group"] == "Opened files" and "Opened files" in a["groups"], a["groups"]
    assert a["groups"][-1] == "Opened files" and a["output_title"].startswith("opened"), a["output_title"]
    # a folder: every output in it (one of them listed already), the first by name shown
    assert opens[1]["opened"] and opens[1]["output"] == cube and dumps[2]["outputs"] == base + 2, opens[1]
    # an output the search lists: shown where it is, not listed twice
    assert opens[2]["opened"] and opens[2]["output"] == FINE and dumps[3]["outputs"] == base + 2, opens[2]
    assert dumps[3]["group"] == "TNG50-3-Dark", dumps[3]["group"]
    assert opens[3]["opened"] is False, opens[3]
    assert "Opened files" in dumps[4]["grid"]["sims"], dumps[4]["grid"]["sims"]      # (the figure grid's menus too)
    st = d[-1]["state"]
    assert sorted(st["opened"]) == [cube, fr], st["opened"]
    if sys.platform == "win32":     # (the files it holds open cannot be removed under it there: no dropping to see)
        return "file, folder, listed, remembered (dropped once gone: not on Windows, open files are not deleted)"
    # the next session: both listed again before its output is selected; a rescan drops one whose grids have gone
    files = [str(f) for f in far.glob("far.*")]
    e = steps({"tab": 5}, {"restore": dict(st, root=fr)}, {"dump": True}, {"remove": files}, {"rescan": True},
              {"dump": True}, {"state": True})
    r = next(x for x in e if "restored" in x)
    before, after = [x for x in e if "outputs" in x and "groups" in x]
    assert r["restored"] and r["output"] == fr and before["outputs"] == base + 2, (r, before["outputs"])
    assert after["outputs"] == base + 1 and after["output"] != fr, (after["outputs"], after["output"])
    assert e[-1]["state"]["opened"] == [cube], e[-1]["state"]["opened"]
    return f"file, folder ({len(list(far.glob('cube.*')))} cube files), listed, remembered, dropped once gone"


def t_full_load():
    """The map's whole grid loaded in the background (explore.py _maybe_load_full; mapped, Luuk's choice of 16 Dec):
    the note beside the slice's place while it runs, a z-plane waiting for it and equal to the grid's, another field's
    map loading its component cube instead when the file does not fit, nothing loaded for a hi-res or compared map."""
    env = {"LAMINA_GUI_CUBE_GB": "0.00004", "LAMINA_CUBE_EAGER_BYTES": "10000", "LAMINA_SLOW_FULL_LOAD": "1500",
           "LAMINA_NO_PLANE_GATHER": "1"}
    d = steps({"tab": 5}, {"dump": True}, {"set": {"axis": 2, "index": 3}, "dump": True},
              {"set": {"field": "velocity"}, "dump": True}, {"set": {"axis": 1, "index": 5}, "dump": True}, env=env)
    first, z, vel, y = [x for x in d if "full_load" in x]
    fl = first["full_load"]
    assert fl and fl["kind"] == "cube" and "y and z planes loading" in fl["note"], fl
    assert z["full_load"] is None and not z["full_load_error"], (z["full_load"], z["full_load_error"])
    a = G[(4, "ps_output", "a_den")]
    np.testing.assert_array_equal(plane_of(z["map"]), a[:, :, 3].astype(float).ravel())
    assert vel["map"]["field"] == "velocity" and vel["full_load"] is None, vel["full_load"]
    v = G[(4, "ps_output", "a_vel")].astype(np.float64) * np.sqrt(1 / 2.5)      # (stored: sqrt(a) times km/s)
    comp = vel["map"]["component"]
    want = {"norm": np.sqrt((v ** 2).sum(-1)), "x": v[..., 0], "y": v[..., 1], "z": v[..., 2]}[comp]
    got = plane_of(vel["map"])
    assert np.allclose(got, want[:, :, 3].ravel(), rtol=2e-7, atol=0), (comp, float(np.abs(got - want[:, :, 3].ravel()).max()))
    np.testing.assert_allclose(plane_of(y["map"]), want[:, 5, :].ravel(), rtol=2e-7, atol=0)
    if sys.platform == "win32":     # (no mincore there: whether the file is in the file cache is not known, no gather)
        return f"cube note '{fl['note']}', z-plane equal (waited for), velocity {comp} from its component cube"
    # a file in the file cache: the z-plane gathered from it at once, the load still going, the same plane
    g = steps({"tab": 5}, {"dump": True}, {"set": {"axis": 2, "index": 3}, "dump": True},
              env={k: v for k, v in env.items() if k != "LAMINA_NO_PLANE_GATHER"})
    gz = [x for x in g if "full_load" in x][-1]
    assert gz["full_load"] and gz["full_load"]["kind"] == "cube", gz["full_load"]
    np.testing.assert_array_equal(plane_of(gz["map"]), a[:, :, 3].astype(float).ravel())
    return f"cube note '{fl['note']}', z-plane equal (waited for, or gathered from the file cache meanwhile), " \
           f"velocity {comp} from its component cube"


def t_job_memory():
    """A job's start lets go of Explore's caches and caps them while it runs (app_run._begin: grids.drop_cubes +
    cap_cubes): the cube cache at most 1 GB, back to full at the job's end; a download (data) lets go of nothing;
    macOS's memory-pressure warning trims the cache to the run-time cap, critical empties it; the map stays right."""
    d = steps({"tab": 5}, {"set": {"axis": 2, "index": 3}, "dump": True}, {"memory": "job:grids"},
              {"set": {"index": 4}, "dump": True}, {"memory": "job_end"}, {"set": {"index": 5}, "dump": True},
              {"memory": "job:data"}, {"memory": "job_end"}, {"memory": "warn"}, {"memory": "critical"},
              {"set": {"index": 6}, "dump": True})
    mem = [x for x in d if "cube_budget" in x]
    maps = [x for x in d if "map" in x]
    start, end, data, data_end, warn, crit = mem
    full = end["cube_budget"]
    # (the cache emptied: 'freed' counts only the app's own bytes, so a mapped grid's pages, the file's, add nothing)
    assert start["freed"] >= 0 and start["cube_room"] == start["cube_budget"] == min(full, 10 ** 9), (start, end)
    assert data["freed"] == 0 and data["cube_budget"] == full, data
    assert warn["cube_budget"] == full and crit["cube_budget"] == full, (warn, crit)
    a = G[(4, "ps_output", "a_den")]
    for m, k in zip(maps, (3, 4, 5, 6)):
        np.testing.assert_array_equal(plane_of(m["map"]), a[:, :, k].astype(float).ravel())
    return f"job start let go of {start['freed']} B (budget {start['cube_budget']:.3g} during the job, {full:.3g} " \
           f"after), a download nothing, pressure warn {warn['freed']} B / critical {crit['freed']} B, maps equal"


def t_preload_after_job():
    """After a job Explore loads the output's grids ahead again (round 8; the Mac found it never did: the grids were
    marked loaded for good while the job's start had let go of them): the same grids kept after the job's end as before
    its start, with no map asked for in between."""
    st = ({"tab": 5}, {"set": {"field": "density", "axis": 2, "index": 3}}, {"sleep": 2500}, {"memory": "job:data"},
          {"memory": "job:grids"}, {"memory": "job_end"}, {"sleep": 2500}, {"memory": "job:data"})
    env = {"LAMINA_CUBE_EAGER_BYTES": "10000", "LAMINA_GPU_SUMS": "never"}
    mem = [x for x in steps(*st, env=env) if "cube_room" in x]
    before, start, end, after = mem
    assert before["cube_room"] < before["cube_budget"], before        # (grids loaded ahead before the job)
    assert start["cube_room"] == start["cube_budget"], start            # (let go of at its start)
    assert after["cube_room"] == before["cube_room"], (before, after)
    return f"{(before['cube_budget'] - before['cube_room']) / 1e6:.2f} MB kept before the job and again after it"


KEPT_RANGE_GOLD = (-2.4248467415231243, 0.7866811947725318)   # the fixture's density range under "range-code-1"
                                                              # (Linux; compared to 1e-9: another libm's last bits)


def t_kept_ranges():
    """Whole-cube colour ranges kept between sessions (Luuk's choice of 17 Dec): a range found is written to
    '<lamina cache>/explore/ranges-v1.tsv' with its files' identity; the next session draws in the kept range without
    reading its planes again; a grid written again (another identity) has its range found afresh."""
    cache = TMP / "ranges_cache"
    shutil.rmtree(cache, ignore_errors=True)
    env = {"LAMINA_CACHE_DIR": str(cache)}
    m1 = steps({"tab": 5, "dump": True}, env=env)[0]["map"]
    kept = cache / "explore" / "ranges-v1.tsv"
    lines = kept.read_text().splitlines()
    mine = [ln for ln in lines if ln.split("\t")[0].startswith(str(FINE) + "|density|")]
    assert mine, lines
    lo, hi = float(mine[0].split("\t")[3]), float(mine[0].split("\t")[4])
    assert (lo, hi) == (m1["lo"], m1["hi"]), (lo, hi, m1["lo"], m1["hi"])
    # kept ranges are keyed on the range code's version (explore_tab.cc kRangeCode), not on the app's binary: when the
    # fixture's range changes, the range code changed -- bump kRangeCode there and record the new range here
    assert any("\trange-code-" in ln for ln in mine), mine
    assert all(abs(a - b) <= 1e-9 * abs(b) for a, b in zip((m1["lo"], m1["hi"]), KEPT_RANGE_GOLD)), (f"the range code gives ({m1['lo']!r}, {m1['hi']!r}), not "
                                                     f"{KEPT_RANGE_GOLD}: bump kRangeCode in src/app/explore_tab.cc")
    # the kept values are the ones drawn next time: put others there, the same files' identity
    fake = [ln if ln not in mine else "\t".join(ln.split("\t")[:3] + ["0.125", "4.5"]) for ln in lines]
    kept.write_text("\n".join(fake) + "\n")
    m2 = steps({"tab": 5, "dump": True}, env=env)[0]["map"]
    assert (m2["lo"], m2["hi"]) == (0.125, 4.5), (m2["lo"], m2["hi"])
    # the grid written again (its time): the range found afresh, the true one
    den = Path(str(FINE) + ".a_den")
    st = den.stat()
    try:
        os.utime(den, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        m3 = steps({"tab": 5, "dump": True}, env=env)[0]["map"]
    finally:
        os.utime(den, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert (m3["lo"], m3["hi"]) == (m1["lo"], m1["hi"]), (m3["lo"], m3["hi"], m1["lo"], m1["hi"])
    off = steps({"tab": 5, "dump": True}, env=dict(env, LAMINA_NO_KEPT_RANGES="1"))[0]["map"]
    assert (off["lo"], off["hi"]) == (m1["lo"], m1["hi"])
    return f"{len(lines)} ranges kept; the kept one drawn next session; a rewritten grid's found again"


def t_grid_preview():
    """A z-plane of a grid that is not in memory drawn first from the output's coarse copy (explore.py _maybe_preview;
    'lamina coarse'): the copy's picture at once, labelled, no values meanwhile, then the full plane in its place; a
    plane that is quick to read (an x-plane) is not previewed."""
    p = subprocess.run([str(LAMINA), "coarse", FINE, "--levels", str(N // 2)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-1500:]
    try:
        env = {"LAMINA_GUI_CUBE_GB": "0.00004", "LAMINA_CUBE_EAGER_BYTES": "10000", "LAMINA_SLOW_FULL_LOAD": "1500",
               "LAMINA_PREVIEW_MIN_BYTES": "1", "LAMINA_PREVIEW_LEVELS": str(N // 2), "LAMINA_NO_PLANE_GATHER": "1"}
        d = steps({"tab": 5}, {"set": {"field": "density", "axis": 0, "index": 3}, "dump": True},
                  {"scroll": {"widget": "index", "to": [4], "every": 50}},
                  {"scroll": {"widget": "axis", "to": [2], "every": 50}}, {"dump": True}, env=env)
        x_scroll, z_scroll = [e["scroll"] for e in d if "scroll" in e]
        assert not any(e["previewing"] for e in x_scroll), x_scroll           # an x-plane: one block, no preview
        coarse = [e for e in z_scroll if e["previewing"]]
        assert coarse and all(e["coarse"] == N // 2 for e in coarse), z_scroll
        assert not z_scroll[-1]["previewing"], z_scroll                         # the full plane replaced it
        # the preview names the full grid's plane (not the copy's index), its note goes with it
        import re
        where = lambda t: re.findall(r"z = [-0-9.]+", t)
        assert all("coarse" in e["title"] for e in coarse), [e["title"] for e in coarse]
        assert where(z_scroll[-1]["title"]) and all(where(e["title"]) == where(z_scroll[-1]["title"]) for e in coarse), \
            ([e["title"] for e in coarse], z_scroll[-1]["title"])
        assert "coarse" not in z_scroll[-1]["title"] and "coarse" not in z_scroll[-1]["readout"], z_scroll[-1]
        last = [e for e in d if "map" in e][-1]
        assert last["map"]["axis"] == 2 and "coarse" not in last["title"], last["title"]
        a = G[(4, "ps_output", "a_den")]
        np.testing.assert_array_equal(plane_of(last["map"]), a[:, :, 4].astype(float).ravel())
        first_ms = coarse[0]["ms"]
        full_ms = z_scroll[-1]["ms"]
    finally:
        shutil.rmtree(Path(FINE).parent / f"coarse{N // 2}", ignore_errors=True)
        Path(FINE + ".manifest.json").unlink(missing_ok=True)    # (its coarse record)
    return f"coarse {N // 2}³ preview at {first_ms} ms, the full plane at {full_ms} ms"


def t_state():
    d = steps({"tab": 5}, {"set": {"axis": 1, "index": 5, "thickness": 3, "contours": True, "fixed": True,
                                   "vmin": "0.5", "vmax": "2", "void_sigma": 2.5}}, {"state": True})
    st = d[-1]["state"]
    assert st["root"] == FINE and (st["axis"], st["index"], st["thickness"]) == (1, 5, 3), st
    assert st["contours"] is True and st["fixed"] is True and (st["vmin"], st["vmax"]) == ("0.5", "2"), st
    # a new session: the same output, slice, range and settings
    a = steps({"tab": 5}, {"restore": st, "dump": True})[-1]
    m = a["map"]
    assert a["restored"] and a["output"] == FINE, (a["restored"], a["output"])
    assert (m["axis"], m["index"], m["thickness"]) == (1, 5, 3) and m["contours"], m
    assert not m.get("cube_range") and m["log"], (m.get("cube_range"), m["log"])      # (a log map: log10 of the range)
    assert abs(m["lo"] - np.log10(0.5)) < 1e-12 and abs(m["hi"] - np.log10(2.0)) < 1e-12, (m["lo"], m["hi"])
    # another output remembered: it is shown; one no longer listed: the settings kept for every output only
    b = steps({"tab": 5}, {"restore": dict(st, root=COARSE), "dump": True})[-1]
    assert b["restored"] and b["output"] == COARSE and b["map"]["axis"] == 1, (b["output"], b["map"]["axis"])
    c = steps({"tab": 5}, {"restore": dict(st, root=str(TMP / "gone")), "dump": True})[-1]
    assert not c["restored"] and c["output"] == FINE and c["map"]["contours"] and c["map"]["axis"] == 0, c["map"]
    return f"{len(st)} settings"


def t_ahead():
    """Work done ahead (Luuk's choice of 16 Dec: preload, colour ranges, slices ahead): the output's other grid loaded
    while nothing else loads, the neighbouring planes of a grid map made while it is shown, the velocity derivatives'
    whole-cube colour ranges found in the background. Every map and colour range equals the one made without any of
    it (LAMINA_NO_PRELOAD / LAMINA_NO_GRID_AHEAD / LAMINA_NO_RANGE_AHEAD)."""
    st = ({"tab": 5}, {"set": {"field": "density", "axis": 2, "index": 3}}, {"sleep": 2500}, {"dump": True},
          {"set": {"index": 4}, "dump": True}, {"sleep": 600}, {"set": {"index": 5}, "dump": True},
          {"set": {"field": "divergence"}, "dump": True}, {"set": {"field": "velocity"}, "dump": True})
    # (the CPU's passes in both: a GPU's float32 sums differ from them at rounding level, and whether a pass goes to
    # the GPU depends on timing; py_lamina_gpu_sums_test checks those)
    env = {"LAMINA_CUBE_EAGER_BYTES": "10000", "LAMINA_GPU_SUMS": "never"}
    on = [x for x in steps(*st, env=env) if "map" in x]
    off = [x for x in steps(*st, env={**env, "LAMINA_NO_PRELOAD": "1", "LAMINA_NO_GRID_AHEAD": "1",
                                       "LAMINA_NO_RANGE_AHEAD": "1"}) if "map" in x]
    assert len(on) == len(off) == 5, (len(on), len(off))
    for a, b in zip(on, off):
        assert (a["map"]["field"], a["map"]["index"]) == (b["map"]["field"], b["map"]["index"]), (a["map"], b["map"])
        np.testing.assert_array_equal(plane_of(a["map"]), plane_of(b["map"]))
        assert (a["map"]["lo"], a["map"]["hi"]) == (b["map"]["lo"], b["map"]["hi"]), (a["map"]["field"], a["map"], b["map"])
    # a slab and the arrows switched on over a plane made ahead: not the thin map kept without them
    st = [{"tab": 5}, {"set": {"field": "velocity", "axis": 2, "index": 3}}, {"sleep": 1500}, {"set": {"index": 4}}]
    for change in ({"thickness": 5}, {"index": 5}, {"thickness": 1}, {"vectors": True}, {"index": 6}):
        st += [{"set": change, "dump": True}, {"sleep": 600}]
    slabs = [[x["map"] for x in steps(*st, env={**env, **e}) if "map" in x] for e in ({}, {"LAMINA_NO_GRID_AHEAD": "1"})]
    assert [m["thickness"] for m in slabs[1]] == [5, 5, 1, 1, 1], [m["thickness"] for m in slabs[1]]
    for a, b in zip(*slabs):
        np.testing.assert_array_equal(plane_of(a), plane_of(b))
        for k in ("index", "thickness", "lo", "hi", "arrows"):
            assert a.get(k) == b.get(k), (k, a.get(k), b.get(k))
    assert slabs[0][3].get("arrows") and not slabs[0][2].get("arrows")
    hits = on[2]["hires"]["ahead"]["hits"]
    assert hits >= 1, on[2]["hires"]["ahead"]
    assert on[0]["preload"] or on[0]["full_load"] is None, on[0]["preload"]
    return f"5 maps, then slabs and arrows equal with and without; {hits} plane(s) shown from the ones made ahead"


def t_contour_switch():
    """contours switched on and off: the map made once (MapWorker's map_again), the same maps and lines as made afresh"""
    st = ({"tab": 5}, {"set": {"field": "density", "contours": True}, "dump": True},
          {"set": {"contours": False}, "dump": True}, {"set": {"contours": True}, "dump": True},
          {"set": {"index": 5}}, {"set": {"contours": False}, "dump": True},
          {"set": {"contours": True}, "dump": True})
    got = steps(*st)
    want = steps(*st, env={"LAMINA_NO_MAP_AGAIN": "1"})
    assert len(got) == len(want) == 5, (len(got), len(want))      # (the dumps)
    for g, w in zip(got, want):
        assert g["map"] == w["map"], [k for k in w["map"] if g["map"].get(k) != w["map"][k]]
    assert not got[1]["map"].get("contours") and not got[3]["map"].get("contours"), got[1]["map"].get("contours")
    assert all(got[k]["map"]["contours"]["lines"] > 0 for k in (0, 2, 4)), [got[k]["map"].get("contours") for k in (0, 2, 4)]
    assert got[0]["map"]["index"] != got[4]["map"]["index"], got[4]["map"]["index"]
    return f"{len(got)} maps equal"


def t_lines_follow():
    """contours on: the view zoomed by a turned wheel, moved on before its lines are traced, and more levels asked for:
    in the end the lines of the part shown, as traced afresh for it (no map made again on the way), the picture too"""
    on = ({"tab": 5}, {"set": {"field": "density", "contours": True}})
    turn = {"hold": {"zoom": 1.25, "count": 9, "every_ms": 7}}
    back = {"hold": {"zoom": 0.8, "count": 4, "every_ms": 25}}
    st = (*on, {**turn, "dump": True}, {"set": {"detail": 6}, "dump": True}, {"set": {"index": 3}}, {**back, "dump": True})
    got = steps(*st)
    want = steps(*st, env={"LAMINA_NO_MAP_AGAIN": "1", "LAMINA_NO_QUICK_LINES": "1", "LAMINA_NO_GRID_AHEAD": "1"})
    assert len(got) == len(want) == 3, (len(got), len(want))
    for g, w in zip(got, want):
        assert g["map"] == w["map"], [k for k in w["map"] if g["map"].get(k) != w["map"][k]]
        assert g["map"]["contours"]["lines"] > 0, g["map"]["contours"]
    v = [g["view"] for g in got]
    assert v[0] == v[1] and v[0][2] - v[0][0] < 0.6 < v[2][2] - v[2][0], v
    assert got[0]["map"]["contours"] != got[1]["map"]["contours"], got[1]["map"]["contours"]
    return f"{len(got)} maps and their lines equal"


AFRESH = {"LAMINA_NO_RECOLOUR": "1", "LAMINA_NO_MAP_AGAIN": "1", "LAMINA_NO_GRID_MEMO": "1", "LAMINA_NO_STROKE_THREAD": "1"}


def same_picture(x, y):
    """The same picture but for the edges of a label's letters, which Qt draws a little differently from run to run (a
    few pixels, by up to 32 of 255 levels)."""
    if x.shape != y.shape:
        return False
    d = np.abs(x - y).max(-1)
    return d.max() <= 64 and (d > 8).sum() <= 40


def grabbed(st, env, tag):
    """The steps run, a picture of the map's part of the window after each: (the dumps, the pictures)."""
    from PIL import Image
    out = TMP / f"grabs_{tag}"
    out.mkdir(exist_ok=True)
    all_steps = []
    for i, x in enumerate(st):
        all_steps += [x, {"grab": str(out / f"{i:02d}.png")}]
    dumps = [d for d in steps(*all_steps, env=env) if "outputs" in d]
    pics = [np.asarray(Image.open(out / f"{i:02d}.png").convert("RGB")).astype(int) for i in range(len(st))]
    # (not the left panel, nor the status line below: it tells what is loaded ahead)
    return dumps, [p[:-24, 470:] for p in pics]


def t_recoloured_ahead():
    """New colours, clip, scale and contour lines over a map whose neighbours were made ahead: those planes are drawn
    again from their values, and every map stepped to is the one made afresh."""
    st = [{"tab": 5}, {"set": {"field": "velocity", "axis": 0, "index": 5, "smooth": 1.0}}, {"sleep": 1500}]
    for change in ({"cmap": "magma"}, {"contours": True}, {"clip": 2.0}, {"log": True}, {"range_mode": "slice"},
                   {"detail": 6}):
        st += [{"set": change, "dump": True}, {"key": "Right", "dump": True}, {"sleep": 700}, {"key": "Left", "dump": True}]
    quiet = {"LAMINA_NO_PRELOAD": "1"}
    got, a = grabbed(st, quiet, "kept")
    want, b = grabbed(st, {**quiet, **AFRESH, "LAMINA_NO_GRID_AHEAD": "1"}, "afresh")
    assert len(got) == len(want) == 18, (len(got), len(want))
    for g, w in zip(got, want):
        assert g["map"] == w["map"], [k for k in w["map"] if g["map"].get(k) != w["map"][k]]
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if not same_picture(x, y)]
    assert not diff, f"pictures differ after steps {[st[i] for i in diff]}"
    redone = got[-1]["hires"]["ahead"]["redone"]
    assert redone > 0 and want[-1]["hires"]["ahead"]["redone"] == 0, (redone, want[-1]["hires"]["ahead"])
    return f"{len(got)} maps, {len(a)} pictures equal; {redone} planes made ahead drawn again"


def t_grid_kept():
    """The figure grid keeps what its panels were made from: a change makes again only what depends on it, and every
    picture is the one with all the panels made afresh; its lines are stroked per panel, also for another window size."""
    st = [{"tab": 5}, {"set": {"field": "density", "contours": True, "grid_layout": "2x2"}}, {"press": "grid_fill_f"},
          {"set": {"grid_toggle": True}, "dump": True}]
    moves = [{"grid_shared": False}, {"cmap": "magma"}, {"contours": False}, {"contours": True}, {"index": 4},
             {"index": 5}, {"index": 4}, {"clip": 2.0}, {"smooth": 2.0}, {"grid_merge": True}, {"grid_merge": False},
             {"detail": 6}, {"grid_shared": True}, {"smooth": 0.0}, {"grid_zoom": True}, {"cmap": "viridis"},
             {"grid_zoom": False}, {"grid_toggle": False}, {"grid_toggle": True}]
    st += [{"set": m, "dump": True} for m in moves] + [{"window": [1180, 900]}, {"key": "Right", "dump": True}]
    quiet = {"LAMINA_NO_PRELOAD": "1", "LAMINA_NO_GRID_AHEAD": "1", "LAMINA_GPU_SUMS": "never"}
    got, a = grabbed(st, quiet, "grid_kept")
    want, b = grabbed(st, {**quiet, **AFRESH, "LAMINA_NO_QUICK_LINES": "1"}, "grid_afresh")
    assert len(got) == len(want) == len(moves) + 2, (len(got), len(want))
    traced, before = {}, {}
    for m, g, w in zip([{}, *moves, {}], got, want):
        g, w = g["grid"], w["grid"]
        k = json.dumps(m)
        traced[k], before[k] = g.pop("traced", None), w.pop("traced", None)
        assert g == w, (m, [q for q in w if g.get(q) != w[q]])
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if not same_picture(x, y)]
    assert not diff, f"pictures differ after steps {[st[i] for i in diff]}"
    for m in ({"cmap": "magma"}, {"contours": True}, {"grid_merge": False}, {"grid_toggle": True}):
        k = json.dumps(m)
        assert traced[k] == 0 and before[k] > 0, (m, traced[k], before[k])
    assert sum(filter(None, traced.values())) < sum(filter(None, before.values())) / 2, (traced, before)
    return f"{len(a)} pictures equal; lines followed in {sum(filter(None, traced.values()))} panels, afresh in " \
           f"{sum(filter(None, before.values()))}"


check("the tab opens on the latest run's density, its plane and its whole-cube colours", t_open)
check("Explore's state remembered across sessions (explore.py state / restore_state)", t_state)
check("the left panel: one width on every tab, dragged once for all, nothing cut off at its narrowest", t_left_panel)
check("arrow keys step slices and fields (not in a number field, not on another tab)", t_keys)
check("smoothing in Mpc and a slab of 3 slices", t_smooth_slab)
check("a comparison with a coarser run on its cells (difference, log ratio)", t_compare)
check("readout under the mouse, mass-weighted arrows, contour lines", t_readout_arrows_contours)
check("contour lines switched on and off without making the map again: the same maps and lines", t_contour_switch)
check("contour lines follow a turned wheel and the number of levels: those of the part shown in the end", t_lines_follow)
check("a 2D run and the Runs tab's Explore button", t_2d_and_runs)
check("voids: lamina's catalogue drawn as grids.py draws it (ellipsoids, spheres, dashed), the depth filter "
      "(choice 28), a click names a void, Go to its centre", t_voids)
check("critical points: lamina critical's points drawn as explore_critical.py draws them, the persistence and box "
      "filters, the kinds' buttons, the readout names the point under the mouse", t_critical)
check("flow lines: streamlines, path lines (by mass, even) and streaklines as lamina explore flow makes them, "
      "coloured across the slice / by speed / white, faded along a path, gone when off", t_flow)
check("a saved map with flow lines: overlay words for the title, thinner lines", t_flow_save)
check("the Flow resolution menu: levels, sizes, lines at the level chosen", t_flow_resolution)
check("particle paths: the slice's own particles by ID, = lamina explore flow; why not, without particle files",
      t_flow_particles)
check("figure grid: across redshifts / fields / outputs, the same Mpc slice in every panel (choice 26), one range "
      "from all panels' values (choice 27), merged axes, another field brings the map back", t_grid)
check("nested zoom: squares on whole cells as explore_grid.zoom_region, a drag, the map followed, Reset, the saved "
      "squares and lines, why squares are not evaluated", t_grid_nested)
check("each grid panel's own voids, clipped to its tile", t_grid_voids)
check("a run trashed from outside leaves Explore's menus after the Runs tab's rescan", t_rescan_vanished,
      windows="the app holds the grid files open (mapped), and Windows deletes no open file: they cannot vanish under it")
check("Open Output: any grid file or a folder, 'Opened files', remembered across sessions", t_open_output)
check("the map's whole grid loaded in the background (mapped), a z-plane waiting for it, a component cube", t_full_load)
check("a z-plane of a grid not in memory previewed from its coarse copy, then the full plane", t_grid_preview)
check("a job's start lets go of Explore's caches and caps them; memory pressure trims them", t_job_memory)
check("whole-cube colour ranges kept between sessions, found again for a rewritten grid", t_kept_ranges)
check("preload, slices and colour ranges ahead: the same maps and ranges as without", t_ahead)
check("new colours, clip, scale or lines: the planes made ahead are drawn again, the same as made afresh", t_recoloured_ahead)
check("the figure grid remakes only what a change touches, the same pictures as made afresh", t_grid_kept)
check("after a job the output's grids are loaded ahead again (the same kept as before the job)", t_preload_after_job)
raise SystemExit(summary())
