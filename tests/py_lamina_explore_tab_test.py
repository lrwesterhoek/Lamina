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
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_tab_", paths=("python", "python/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("DTFE_DATA_ROOT", None)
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


def steps(*st, dirs=(CUSTOM,)):
    need()
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": list(st)}))
    args = [str(APP), "--root", str(ROOT)]
    for d in dirs:
        args += ["--dir", str(d)]
    p = subprocess.run(args + ["--explore-steps", str(f)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen"})
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def view(req):
    p = subprocess.run([str(LAMINA), "explore", "view"], input=json.dumps([req]), capture_output=True, text=True,
                       check=True)
    return json.loads(p.stdout)[0]


def plane_of(m):
    return np.array([np.nan if v is None else v for v in m["plane"]], float)


def cube_range(a, log=True, clip=1.0):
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
    c = view({"op": "colorize", "values": img.tolist(), "cmap": m["cmap"], "log": True, "clip_lo": 1.0,
              "clip_hi": 99.0, "symmetric": False, "vrange": [m["lo"], m["hi"]]})
    assert m["rgb"] == c["rgb"], "colours differ from lamina explore view"
    assert (m["w"], m["h"]) == (N, N)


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


check("the tab opens on the latest run's density, its plane and its whole-cube colours", t_open)
check("arrow keys step slices and fields (not in a number field, not on another tab)", t_keys)
check("smoothing in Mpc and a slab of 3 slices", t_smooth_slab)
check("a comparison with a coarser run on its cells (difference, log ratio)", t_compare)
check("readout under the mouse, mass-weighted arrows, contour lines", t_readout_arrows_contours)
check("a 2D run and the Runs tab's Explore button", t_2d_and_runs)
raise SystemExit(summary())
