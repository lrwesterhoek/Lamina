"""The Explore map's planes in C++ (src/analysis/explore_slice.cc, `lamina explore slice`) against the launcher's
tests/reference/gui/grids.py, which it replaces: for made-up runs (a phase-space run with stored derivatives, a standard-DTFE run
with the velocity gradient and vorticity, a phase-space run that kept only the velocity so its derivatives are the
mean field computed from it, float64 grids, a 2D run, a run with the caustic class and hidden streams for the exact
fold flag, a non-periodic one) every field's plane along every axis, each component, stored and mean-field
derivatives, with and without the 2D smoothing (grids.map_plane), the files a map reads (source_files), and the arrows
of each vector field (OutputSet.arrow_field).
Stored planes must be equal to the last bit; the mean field computed from the velocity goes through an FFT and is
rounded to the grid's precision, so it may differ by an ulp of float32.
Usage:  python3 tests/py_lamina_explore_slice_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import AppGolden
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_slice_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)

import grids as G  # noqa: E402

words = AppGolden("py_lamina_explore_slice_test", TMP)


def snapshot(path, box_kpc=35000.0, z=1.5, h=0.6774):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        hd = f.create_group("Header")
        hd.attrs["BoxSize"] = box_kpc
        hd.attrs["Redshift"] = z
        hd.attrs["Time"] = 1.0 / (1.0 + z)
        hd.attrs["HubbleParam"] = h


def grid(path, n, ncomp=1, dim=3, dtype=np.float32, rng=None, kind="smooth"):
    shape = (n,) * dim + ((ncomp,) if ncomp > 1 else ())
    if kind == "streams":
        a = (1 + 2 * (rng.random(shape) < 0.2)).astype(dtype)
    elif kind == "class":
        a = rng.integers(0, 4, shape).astype(dtype)
    else:                       # smooth periodic waves plus noise: every component and cell different
        x = np.indices((n,) * dim).astype(float) * (2 * np.pi / n)
        base = sum(np.sin((i + 1) * x[i] + 0.3 * i) for i in range(dim))
        a = base[..., None] * (1 + np.arange(ncomp)) if ncomp > 1 else base
        a = (a + 0.3 * rng.standard_normal(a.shape) + 2.0).astype(dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(a.tobytes())


def build(tmp):
    rng = np.random.default_rng(7)
    root = tmp / "data"
    s4 = root / "TNG50-3-Dark" / "snapdir_004"
    snapshot(s4 / "combined_004.hdf5")
    n = 16
    for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1), ("a_velDiv", 1), ("a_velShear", 5),
                    ("a_velVort", 3), ("a_causticClass", 1),
                    ("a_hidden_streams", 1), ("a_velDisp", 1), ("a_caustic", 1), ("a_velGrad", 9)):
        kind = "streams" if "treams" in sfx else \
            "class" if sfx in ("a_causticClass", "a_caustic") else "smooth"
        grid(s4 / f"ps_output.{sfx}", n, nc, rng=rng, kind=kind)
    for sfx, nc in (("den", 1), ("vel", 3), ("velGrad", 9), ("velVort", 3), ("velDiv", 1), ("velShear", 5)):
        grid(s4 / f"output.{sfx}", n, nc, rng=rng)
    for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1)):     # PS, velocity only: the mean field from it
        grid(s4 / f"ps_mw.{sfx}", n, nc, rng=rng, kind="streams" if "streams" in sfx else "smooth")
    s99 = root / "TNG100-3" / "snapdir_099"
    snapshot(s99 / "combined_099.hdf5", box_kpc=75000.0, z=0.0)
    for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1)):     # float64, odd size
        grid(s99 / f"ps_output.{sfx}", 10, nc, dtype=np.float64, rng=rng,
             kind="streams" if "streams" in sfx else "smooth")
    c1 = tmp / "custom"
    grid(c1 / "plane.a_den", 32, dim=2, rng=rng)
    grid(c1 / "plane.a_vel", 32, 2, dim=2, rng=rng)
    grid(c1 / "plane.a_streams", 32, dim=2, rng=rng, kind="streams")
    (c1 / "plane.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 10, 0, 10], "dim": 2,
                                                   "redshift": 0.5}))
    for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1), ("a_causticClass", 1), ("a_caustic", 1)):
        grid(c1 / f"open.{sfx}", 12, nc, rng=rng, kind="streams" if "streams" in sfx else
             "class" if "austic" in sfx else "smooth")
    (c1 / "open.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 5, 0, 5, 0, 5], "periodic": False}))
    return root, [str(c1)]


def requests(root, dirs, rng):
    reqs = []
    for _title, o in G.find_outputs(str(root), dirs):
        axes = [2] if o.dim == 2 else [0, 1, 2]
        for nm in o.fields():
            comps = G.components(nm, o.ncomp(nm), o.dim)
            grads = ["stored", "mean-field"] if nm in G.GRADIENT_FIELDS else ["stored"]
            for grad in grads:
                for comp in comps:
                    for ax in axes:
                        idx = int(rng.integers(0, o.n))
                        sm = float(rng.choice([0.0, 0.0, 1.5]))
                        reqs.append({"output": str(o.root), "name": nm, "axis": ax, "index": idx,
                                     "component": comp, "gradient": grad, "smooth": sm, "edges": "wrap"})
            ff = o.files.get(nm)
            if ff is not None and ff.ncomp == o.dim:
                for per in (4, 32):
                    ax = int(rng.choice(axes))
                    reqs.append({"output": str(o.root), "name": nm, "axis": ax, "index": int(rng.integers(0, o.n)),
                                 "arrows": per, "smooth": float(rng.choice([0.0, 2.0])), "gradient": "stored",
                                 "edges": "wrap", "weighting": "volume", "scale": "max"})
    return reqs


def python_one(outs, r):
    o = outs[r["output"]]
    try:
        files = list(o.source_files(r["name"], r["gradient"]))
        if "arrows" in r:
            a = o.arrow_field(r["name"], r["axis"], r["index"], r["arrows"], r["smooth"], r["gradient"])
            if a is None:
                return {"arrows": None, "files": files}
            return {"arrows": {k: np.asarray(a[k], float).ravel().tolist() for k in
                               ("x", "y", "dx", "dy", "u", "v", "c0", "c1")} |
                    {"rows": int(a["u"].shape[0]), "cols": int(a["u"].shape[1]), "spacing": a["spacing"],
                     "vmax": a["vmax"], "axes": list(a["axes"])}, "files": files}
        p = G.map_plane(o, r["name"], r["axis"], r["index"], r["component"], r["gradient"], r["smooth"])
        return {"rows": p.shape[0], "cols": p.shape[1], "values": p.ravel().tolist(), "files": files}
    except Exception as e:      # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def as_floats(v):
    return np.array([float(x) for x in v], float)        # 'nan', 'inf', '-inf' as strings


def differs(r, g, w, mean):
    """'' when the answers agree, else why not."""
    if "error" in w or "error" in g:
        return "" if ("error" in w) == ("error" in g) else f"error: C++ {g.get('error')!r}, Python {w.get('error')!r}"
    if g["files"] != w["files"]:
        return f"files {g['files']} != {w['files']}"
    if "arrows" in w:
        ga, wa = g["arrows"], w["arrows"]
        if (ga is None) != (wa is None):
            return "arrows None on one side"
        if wa is None:
            return ""
        for k in ("rows", "cols", "axes"):
            if ga[k] != wa[k]:
                return f"arrows {k} {ga[k]} != {wa[k]}"
        for k in ("x", "y", "dx", "dy", "u", "v", "c0", "c1", "spacing", "vmax"):
            a, b = as_floats(np.atleast_1d(ga[k])), np.asarray(np.atleast_1d(wa[k]), float)
            tol = 1e-12 * max(1.0, float(np.abs(b).max(initial=0)))
            if a.shape != b.shape or not np.allclose(a, b, rtol=1e-12, atol=tol):
                return f"arrows {k} max diff {np.abs(a - b).max() if a.shape == b.shape else 'shape'}"
        return ""
    if (g["rows"], g["cols"]) != (w["rows"], w["cols"]):
        return f"shape {(g['rows'], g['cols'])} != {(w['rows'], w['cols'])}"
    a, b = as_floats(g["values"]), np.asarray(w["values"], float)
    both_nan = np.isnan(a) & np.isnan(b)
    if mean:        # through an FFT and rounded to float32 / float64: a few ulp of the grid's precision
        scale = max(1e-300, float(np.nanmax(np.abs(b), initial=0)))
        bad = ~both_nan & ~(np.abs(a - b) <= 2e-6 * scale + 1e-6 * np.abs(b))
        return "" if not bad.any() else f"{bad.sum()} of {bad.size} cells differ, max {np.nanmax(np.abs(a - b))}"
    eq = both_nan | (a == b) | (np.abs(a - b) <= 1e-13 * np.maximum(1.0, np.abs(b)) if r["smooth"] > 0 else False)
    if not np.all(eq):
        return f"{(~eq).sum()} of {eq.size} cells differ, max {np.nanmax(np.abs(a - b))}"
    return ""


def lamina_slice(root, dirs, reqs):
    pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(root), *sum((["--dir", d] for d in dirs), [])],
                        input=json.dumps(reqs), capture_output=True, text=True, timeout=600)
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def t_slices(tmp):
    root, dirs = build(tmp)
    rng = np.random.default_rng(11)
    reqs = requests(root, dirs, rng)
    outs = {str(o.root): o for _t, o in G.find_outputs(str(root), dirs)}
    want = [python_one(outs, r) for r in reqs]
    got = lamina_slice(root, dirs, reqs)
    assert len(got) == len(want)
    bad = []
    for r, g, w in zip(reqs, got, want):
        mean = outs[r["output"]]._from_velocity(r["name"], r.get("gradient", "stored"))
        why = differs(r, g, w, mean)
        if why:
            bad.append((r, why))
    assert not bad, json.dumps(bad[:12], indent=1, default=str)[:5000] + f"\n... {len(bad)} of {len(reqs)}"
    kinds = {"planes": sum("values" in w for w in want), "arrows": sum("arrows" in w for w in want),
             "mean field": sum(outs[r["output"]]._from_velocity(r["name"], r["gradient"]) and "values" in w
                               for r, w in zip(reqs, want)),
             "fold flag": sum(r["name"] == "caustic" and outs[r["output"]].fold_exact() for r in reqs),
             "errors": sum("error" in w for w in want)}
    return ", ".join(f"{v} {k}" for k, v in kinds.items())


def t_smooth3d(tmp):
    """The map smoothed in 3D (whole cubes, float32 FFTs: equal to float32 rounding), the answers behind its '3D' tick,
    and the coarse copies a z-plane is previewed from ('lamina coarse --levels 8 4' on the 16^3 runs)."""
    root, dirs = build(tmp)
    s4 = root / "TNG50-3-Dark" / "snapdir_004"
    for prefix in ("ps_output", "output"):
        pr = subprocess.run([str(LAMINA), "coarse", str(s4 / prefix), "--levels", "8", "4"], capture_output=True,
                            text=True, timeout=300)
        assert pr.returncode == 0, pr.stderr[-800:]
    os.environ["LAMINA_FREE_GB"] = "64"
    rng = np.random.default_rng(5)
    outs = {str(o.root): o for _t, o in G.find_outputs(str(root), dirs)}
    reqs = []
    for root_s, o in outs.items():
        for nm in o.fields():
            comps = G.components(nm, o.ncomp(nm), o.dim)
            grads = ["stored", "mean-field"] if nm in G.GRADIENT_FIELDS else ["stored"]
            for grad in grads:
                comp = str(rng.choice(comps))
                ax = 2 if o.dim == 2 else int(rng.integers(0, 3))
                base = {"output": root_s, "name": nm, "axis": ax, "index": int(rng.integers(0, o.n)),
                        "component": comp, "gradient": grad}
                reqs.append(base | {"why": True, "smooth": 1.5, "levels": [8, 4], "min_bytes": 4096})
                reqs.append(base | {"smooth": float(rng.choice([1.0, 2.5])), "smooth3d": True})
                if o.dim == 3:
                    reqs.append(base | {"levels": [8, 4], "axis": 2, "index": int(rng.integers(0, 8))})

    real_gauss3d = G.gauss3d
    mirror = {"on": False}

    def gauss3d(cube, sigma, *a, **k):
        """grids.gauss3d; on an open box (not a whole periodic one) each axis mirrored first: lamina's edges there"""
        if not mirror["on"]:
            return real_gauss3d(cube, sigma, *a, **k)
        n0, n1, n2 = cube.shape
        big = np.concatenate([cube, cube[::-1]], 0)
        big = np.concatenate([big, big[:, ::-1]], 1)
        big = np.concatenate([big, big[:, :, ::-1]], 2)
        return np.ascontiguousarray(real_gauss3d(big, sigma, *a, **k)[:n0, :n1, :n2])

    def preview_of(o, nm, grad):
        """grids.preview_output; a field computed from the velocity is previewed from the coarse velocity"""
        derived = nm in G.GRADIENT_FIELDS and o.dim == 3 and o._from_velocity(nm, grad)
        return G.preview_output(o, "velocity") if derived else G.preview_output(o, nm, grad)

    def python_one3(r):
        o = outs[r["output"]]
        nm, grad, comp = r["name"], r["gradient"], r["component"]
        side = G.sidecar(o.root) or {}
        mirror["on"] = not side.get("periodic", True) or bool(side.get("window"))
        try:
            if "why" in r:
                pv = preview_of(o, nm, grad)
                return {"kind": bool(G._smooth3d_kind(o, nm, grad)), "why": bool(G.smooth3d_why(o, nm, grad)),
                        "need": G.smooth3d_need(o, nm) if nm in o.files else None,
                        "kept": G.smoothed3d_kept(o, nm, comp, r["smooth"]) if nm in o.files else False,
                        "ready": G.plane_ready(o, nm, r["axis"], r["index"], grad),
                        "preview": None if pv is None else str(pv.root),
                        "preview_level": None if pv is None else pv.level}
            if "levels" in r:
                pv = preview_of(o, nm, grad)
                if pv is None:
                    return {"preview": None}
                p = G.map_plane(pv, nm, r["axis"], r["index"], comp, grad, 0.0)
                return {"rows": p.shape[0], "cols": p.shape[1], "values": p.ravel().tolist(),
                        "files": list(pv.source_files(nm, grad)), "preview": str(pv.root)}
            p = G.map_plane(o, nm, r["axis"], r["index"], comp, grad, r["smooth"], smooth3d=True)
            return {"rows": p.shape[0], "cols": p.shape[1], "values": p.ravel().tolist(),
                    "files": list(o.source_files(nm, grad))}
        except G.Smooth3DRefused as e:
            return {"refused": str(e)}
        except Exception as e:      # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"}

    levels, min_bytes = G.COARSE_LEVELS, G.PREVIEW_MIN_BYTES
    G.COARSE_LEVELS, G.PREVIEW_MIN_BYTES = (8, 4), 4096
    G.gauss3d = gauss3d
    try:
        want = [python_one3(r) for r in reqs]
    finally:
        G.COARSE_LEVELS, G.PREVIEW_MIN_BYTES = levels, min_bytes
        G.gauss3d = real_gauss3d
        mirror["on"] = False
    got = [g | {k: bool(g[k]) for k in ("kind", "why") if k in g} for g in lamina_slice(root, dirs, reqs)]
    bad = []
    for r, g, w in zip(reqs, got, want):
        if "values" in w and "values" in g and "smooth3d" in r and (g["rows"], g["cols"]) == (w["rows"], w["cols"]):
            a, b = as_floats(g["values"]), np.asarray(w["values"], float)
            scale = max(1e-30, float(np.abs(b).max()))
            ok = g["files"] == w["files"] and np.all(np.abs(a - b) <= 3e-6 * scale)
            why = "" if ok else f"3D smoothing: max diff {np.abs(a - b).max() / scale:.2e} of the largest value"
        elif "values" in w and "values" in g:
            why = differs(r | {"smooth": 0.0}, g, w, False) or ("" if g.get("preview") == w.get("preview") else
                                                                "preview root")
        else:
            if "why" in r and outs[r["output"]]._from_velocity(r["name"], r["gradient"]):
                g["ready"] = w["ready"]                 # (a computed derivative: once its values are found, t_first_picture)
            why = "" if g == w or ("error" in g and "error" in w) else f"{g} != {w}"
        if why:
            bad.append((r, why))
    assert not bad, json.dumps(bad[:10], indent=1, default=str)[:5000] + f"\n... {len(bad)} of {len(reqs)}"
    n3 = sum("smooth3d" in r and "values" in w for r, w in zip(reqs, want))
    n2 = sum("smooth3d" in r and "values" in w and G._smooth3d_kind(outs[r["output"]], r["name"], r["gradient"]) != ""
             for r, w in zip(reqs, want))
    npv = sum("levels" in r and "why" not in r and "values" in w for r, w in zip(reqs, want))
    # refused: a budget too small for the smoothed cube, then too little free memory
    refusals = []
    o = outs[str(s4 / "ps_output")]
    req = [{"output": str(o.root), "name": "density", "axis": 0, "index": 3, "component": "norm",
            "gradient": "stored", "smooth": 2.0, "smooth3d": True}]
    for env, budget in (({"LAMINA_GUI_CUBE_GB": "0.00001"}, 10000), ({"LAMINA_FREE_GB": "3"}, None)):
        saved = G.CUBE_CACHE_BYTES, os.environ.get("LAMINA_FREE_GB")
        if budget is not None:
            G.CUBE_CACHE_BYTES = budget
        os.environ.update(env)
        try:
            G.drop_cubes()
            G.drop_smoothed3d()
            w = python_one3(req[0])
            pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(root)], input=json.dumps(req),
                                capture_output=True, text=True, timeout=300, env=os.environ | env)
            assert pr.returncode == 0, pr.stderr[-800:]
            g = json.loads(pr.stdout)[0]
        finally:
            G.CUBE_CACHE_BYTES = saved[0]
            os.environ["LAMINA_FREE_GB"] = saved[1] or "64"
            os.environ.pop("LAMINA_GUI_CUBE_GB", None)
        assert "refused" in w and g.keys() == w.keys(), (env, g, w)
        refusals.append(g["refused"][:60])
    # a mean-field map: the same short answer before and after its grids are written
    import h5py
    with h5py.File(s4 / "combined_004.hdf5", "a") as f:
        n = np.array([0, 4096, 0, 0, 0, 0], np.uint32)
        f["Header"].attrs.update({"NumPart_ThisFile": n, "NumPart_Total": n, "MassTable": n * 0.01, "Omega0": 0.31,
                                  "OmegaLambda": 0.69})
    req = [{"output": str(o.root), "name": "divergence", "axis": 0, "index": 3, "component": "", "gradient": "mean-field",
            "smooth": 1.5, "why": True}]
    kinds = [lamina_slice(root, dirs, req)[0]["kind"]]
    pr = subprocess.run([str(LAMINA), "meanfield", str(o.root)], capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0 and Path(str(o.root) + ".a_velDivMean").exists(), pr.stderr[-800:]
    kinds.append(lamina_slice(root, dirs, req)[0]["kind"])
    assert kinds[0] and kinds[0] == kinds[1], kinds
    return f"{n3} planes smoothed in 3D ({n2} of them maps smoothed in 2D only), {npv} preview planes, refusals: {refusals}"


def t_words(tmp):
    """Why a map is not smoothed in 3D, beside the tick (short) and in its tip, and what a smoothing that needs too much
    memory says."""
    root, dirs = build(tmp)
    outs = {str(o.root): o for _t, o in G.find_outputs(str(root), dirs)}
    reqs = [{"output": root_s, "name": nm, "axis": 2, "index": 1, "component": G.components(nm, o.ncomp(nm), o.dim)[0],
             "gradient": grad, "smooth": 1.5, "why": True, "levels": [8, 4], "min_bytes": 4096}
            for root_s, o in outs.items() for nm in o.fields() for grad in (["stored", "mean-field"] if nm in G.GRADIENT_FIELDS else ["stored"])]
    got = lamina_slice(root, dirs, reqs)
    words.messages("no smoothing in 3D: beside the tick", [g["kind"] for g in got if g["kind"]])
    words.messages("no smoothing in 3D: why", [g["why"] for g in got if g["why"]])
    said = []
    for env in ({"LAMINA_GUI_CUBE_GB": "0.00001"}, {"LAMINA_FREE_GB": "3"}):
        pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(root)], input=json.dumps(
            [{"output": str(root / "TNG50-3-Dark" / "snapdir_004" / "ps_output"), "name": "density", "axis": 0, "index": 3,
              "component": "norm", "gradient": "stored", "smooth": 2.0, "smooth3d": True}]),
                            capture_output=True, text=True, timeout=300, env=os.environ | env)
        assert pr.returncode == 0, pr.stderr[-800:]
        said.append(json.loads(pr.stdout)[0]["refused"])
    words.say("smoothing in 3D refused: too little memory for the cubes kept, too little free", said)


def t_new_rules(tmp):
    """The reviewed rules (the parity checks above ask for grids.py's): the 2D smoothing wraps on a whole periodic
    box and mirrors on an open one; arrows of the velocity are each block's momentum over its mass, scaled to the
    95th percentile of the block speeds (capped at 1.5 spacings) with a round key; other vectors' arrows stay plain
    means; the velocity's coarse copies are mass-weighted and go stale with the density."""
    from scipy import ndimage
    root, dirs = build(tmp)
    outs = {str(o.root): o for _t, o in G.find_outputs(str(root), dirs)}
    s4 = root / "TNG50-3-Dark" / "snapdir_004"
    per, opn = outs[str(s4 / "ps_output")], outs[str(Path(dirs[0]) / "open")]
    reqs = []
    for o in (per, opn):
        for ax in (0, 2):
            reqs.append({"output": str(o.root), "name": "density", "axis": ax, "index": 3, "component": "value",
                         "smooth": 1.5})
            for name in ("velocity", "vorticity"):
                if name in o.files:
                    for sm, k in ((0.0, 1), (1.5, 1), (0.0, 9), (1.5, 4)):       # (k: a slab's planes)
                        reqs.append({"output": str(o.root), "name": name, "axis": ax, "index": 3, "arrows": 4,
                                     "smooth": sm, "thickness": k, "gradient": "stored"})
    got = lamina_slice(root, dirs, reqs)
    n_ar = 0
    for r, g in zip(reqs, got):
        o = outs[r["output"]]
        wraps = bool((G.sidecar(o.root) or {}).get("periodic", True))
        mode = "wrap" if wraps else "reflect"
        if "arrows" not in r:
            raw = G.map_plane(o, r["name"], r["axis"], r["index"], r["component"], "stored", 0.0)
            want = ndimage.gaussian_filter(raw, r["smooth"], mode=mode)
            assert np.allclose(as_floats(g["values"]), want.ravel(), rtol=1e-12, atol=1e-12 * np.abs(want).max()), r
            continue
        a = g["arrows"]
        rest = [x for x in range(3) if x != r["axis"]]
        mass = r["name"] == "velocity" and "density" in o.files
        k = r["thickness"]
        first = r["index"] - (k - 1) // 2
        first = first if wraps else min(max(0, first), o.n - k)
        mu, mv, ww = 0.0, 0.0, 0.0
        for i in ((first + t) % o.n for t in range(k)):
            src = o._slice_source(r["name"], r["axis"], i, "stored")
            u, v = (o.component_values(r["name"], src, "xyz"[c]) for c in rest)
            w = np.clip(np.nan_to_num(G.map_plane(o, "density", r["axis"], i, "value", "stored", 0.0)), 0, None) \
                if mass else np.ones_like(u)
            mu, mv, ww = mu + u * w, mv + v * w, ww + w
        sm = lambda x: ndimage.gaussian_filter(x, r["smooth"], mode=mode) if r["smooth"] > 0 else x  # noqa: E731
        mu, mv, ww = sm(mu), sm(mv), sm(ww)
        n0, n1 = u.shape
        step = max(1, int(round(max(n0, n1) / 4)))
        m0, m1 = n0 // step * step, n1 // step * step
        blk = lambda x: x[:m0, :m1].reshape(m0 // step, step, m1 // step, step).sum(axis=(1, 3))  # noqa: E731
        ub, vb = blk(mu) / blk(ww), blk(mv) / blk(ww)
        assert a["weighting"] == ("mass" if mass else "volume"), (r, a["weighting"])
        assert np.allclose(as_floats(a["u"]), ub.ravel(), rtol=1e-10, atol=1e-10 * np.abs(ub).max()), r
        assert np.allclose(as_floats(a["v"]), vb.ravel(), rtol=1e-10, atol=1e-10 * np.abs(vb).max()), r
        sp = np.hypot(ub, vb).ravel()
        ref = float(np.percentile(sp, 95))
        assert np.isclose(float(a["ref"]), ref, rtol=1e-12), (a["ref"], ref)
        L = sp / ref
        capped = L > 1.5
        dx, dy = as_floats(a["dx"]), as_floats(a["dy"])
        assert int(a["capped"]) == int(capped.sum())
        assert np.allclose(np.hypot(dx, dy), np.minimum(L, 1.5), rtol=1e-12)
        assert np.allclose(dx[~capped], ub.ravel()[~capped] / ref, rtol=1e-12)
        ks = float(a["key_speed"])
        mant = ks / 10 ** np.floor(np.log10(ks))
        assert any(abs(mant - m) < 1e-9 for m in (1, 2, 5)) and ks <= ref * (1 + 1e-12) and 2.5 * ks > ref, (ks, ref)
        assert np.isclose(float(a["key_length"]), ks / ref, rtol=1e-12)
        n_ar += 1
    # the velocity's coarse copies: momentum over mass, stamped with the density they were weighted by
    import dtfelib.records as IO
    pr = subprocess.run([str(LAMINA), "coarse", str(s4 / "ps_output"), "--levels", "8"], capture_output=True,
                        text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    n = 16
    den = np.fromfile(s4 / "ps_output.a_den", np.float32).astype(float).reshape(n, n, n)
    vel = np.fromfile(s4 / "ps_output.a_vel", np.float32).astype(float).reshape(n, n, n, 3)
    copy = np.fromfile(s4 / "coarse8" / "ps_output.a_vel", np.float32).reshape(8, 8, 8, 3)
    b = lambda x: x.reshape(8, 2, 8, 2, 8, 2, *x.shape[3:]).sum(axis=(1, 3, 5))  # noqa: E731
    w = np.clip(den, 0, None)[..., None]            # (the made-up density dips below 0: no negative mass)
    m = b(w)
    want = np.where(m > 0, b(w * vel) / np.where(m > 0, m, 1), b(vel) / 8)
    assert np.allclose(copy, want, rtol=2e-6, atol=2e-6 * np.abs(want).max())
    stamp = json.loads(IO.manifest_path(s4 / "ps_output").read_text())["coarse"]["8"]   # the output's manifest
    assert not (s4 / "coarse8" / "ps_output.coarse.json").exists(), "the old per-level stamp is gone"
    rec = stamp["files"]["a_vel"]
    assert rec["mode"] == "mass-vel" and "a_den" in rec["deps"], rec
    assert "a_vel" in IO.coarse_files(s4 / "ps_output", 8)
    t = os.stat(s4 / "ps_output.a_den").st_mtime_ns + 10**9
    os.utime(s4 / "ps_output.a_den", ns=(t, t))
    have = IO.coarse_files(s4 / "ps_output", 8)
    assert "a_vel" not in have and "a_den" not in have and "a_streams" in have, sorted(have)
    pr = subprocess.run([str(LAMINA), "coarse", str(s4 / "ps_output"), "--levels", "8"], capture_output=True,
                        text=True, timeout=300)
    assert pr.returncode == 0 and "a_vel" in IO.coarse_files(s4 / "ps_output", 8)
    return f"{len(reqs) - n_ar} smoothed planes, {n_ar} arrow fields, the velocity's coarse copy"


def t_averaged(tmp):
    """Slab maps (k cells averaged along the axis, wrapped on a periodic box, kept inside an open one), a finer output
    averaged onto a coarser one's cells, which outputs compare across resolutions, and the colour range of the whole
    cube; the velocity averaged by mass (the norm of the mean vector), class maps refused."""
    root, dirs = build(tmp)
    s4 = root / "TNG50-3-Dark" / "snapdir_004"
    rng = np.random.default_rng(3)
    for sfx, nc in (("a_den", 1), ("a_vel", 3)):          # the same box at 8^3
        grid(s4 / f"ps_c8.{sfx}", 8, nc, rng=rng)
    outs = {str(o.root): o for _t, o in G.find_outputs(str(root), dirs)}
    per, opn = outs[str(s4 / "ps_output")], outs[str(Path(dirs[0]) / "open")]
    c8, tng100 = outs[str(s4 / "ps_c8")], outs[str(root / "TNG100-3" / "snapdir_099" / "ps_output")]

    def raw(o, name, comp, axis):       # the field's cube in the map's units, (n, n, n) with 'axis' first
        n = o.n
        cube = np.stack([G.map_plane(o, name, 0, i, comp, "stored", 0.0) for i in range(n)])
        return np.moveaxis(cube, axis, 0)

    def mean_vel(o, axis, idx, comp, f=1):
        rho = np.clip(raw(o, "density", "value", axis)[idx], 0, None)
        v = np.stack([raw(o, "velocity", c, axis)[idx] for c in "xyz"], -1)
        n = rho.shape[1] // f
        b = lambda x: x.reshape(x.shape[0], n, f, n, f, *x.shape[3:]).sum(axis=(0, 2, 4))  # noqa: E731
        w = b(rho)[..., None]
        m = np.where(w > 0, b(rho[..., None] * v) / np.where(w > 0, w, 1), b(v) / (len(idx) * f * f))
        return np.linalg.norm(m, axis=-1) if comp == "norm" else m[..., "xyz".index(comp)]

    reqs, wants = [], []
    for o, idx, k, wrap in ((per, 0, 3, True), (per, 7, 4, True), (opn, 0, 3, False), (opn, 11, 5, False)):
        n = o.n
        for ax in (0, 2):
            sel = [(idx - (k - 1) // 2 + t) % n for t in range(k)] if wrap else \
                list(range(min(max(0, idx - (k - 1) // 2), n - k), min(max(0, idx - (k - 1) // 2), n - k) + k))
            reqs.append({"output": str(o.root), "name": "density", "axis": ax, "index": idx, "component": "value",
                         "thickness": k})
            wants.append(raw(o, "density", "value", ax)[sel].mean(axis=0))
            for comp in ("norm", "y"):
                reqs.append({"output": str(o.root), "name": "velocity", "axis": ax, "index": idx, "component": comp,
                             "thickness": k})
                wants.append(mean_vel(o, ax, sel, comp))
    for ax in (0, 1, 2):                                   # the 16^3 run on the 8^3 run's cells
        for idx in (0, 5):
            sel = [2 * idx, 2 * idx + 1]
            reqs.append({"output": str(per.root), "name": "density", "axis": ax, "index": idx, "component": "value",
                         "match": 8})
            d = raw(per, "density", "value", ax)[sel]
            wants.append(d.reshape(2, 8, 2, 8, 2).mean(axis=(0, 2, 4)))
            reqs.append({"output": str(per.root), "name": "velocity", "axis": ax, "index": idx, "component": "x",
                         "match": 8})
            wants.append(mean_vel(per, ax, sel, "x", f=2))
            sel = [(2 * (idx - 1) + t) % 16 for t in range(6)]      # a slab of 3 of the coarser run's cells
            reqs.append({"output": str(per.root), "name": "density", "axis": ax, "index": idx, "component": "value",
                         "match": 8, "thickness": 3})
            wants.append(raw(per, "density", "value", ax)[sel].reshape(6, 8, 2, 8, 2).mean(axis=(0, 2, 4)))
    got = lamina_slice(root, dirs, reqs)
    for r, g, w in zip(reqs, got, wants):
        assert "values" in g, (r, g)
        a = as_floats(g["values"]).reshape(g["rows"], g["cols"])
        assert a.shape == w.shape and np.allclose(a, w, rtol=1e-9, atol=1e-9 * np.abs(w).max()), \
            (r, float(np.abs(a - w).max()))
    refused = lamina_slice(root, dirs, [{"output": str(per.root), "name": "caustic_class", "axis": 0, "index": 2,
                                          "component": "value", "thickness": 3}])[0]
    assert "error" in refused, refused
    cmp = lamina_slice(root, dirs, [{"output": str(per.root), "name": "density", "comparable": str(b.root)}
                                    for b in (c8, outs[str(s4 / "output")], tng100, per)])
    assert [c["comparable"] for c in cmp] == [True, True, False, False], cmp
    # the colour range of the whole cube: percentiles of 16 x-planes spread through it
    rq = [{"output": str(per.root), "name": nm, "component": comp, "range": True, "log": lg, "clip": [1, 99],
           "planes": 4} for nm, comp, lg in (("density", "value", True), ("velocity", "norm", False))]
    for r, g in zip(rq, lamina_slice(root, dirs, rq)):
        planes = [int(i) for i in g["planes"]]
        assert planes == [2, 6, 10, 14], planes
        vals = np.concatenate([G.map_plane(per, r["name"], 0, i, r["component"], "stored", 0.0).ravel()
                               for i in planes])
        vals = np.log10(vals[vals > 0]) if r["log"] else vals
        want = np.percentile(vals[np.isfinite(vals)], [1, 99])
        assert np.allclose([float(x) for x in g["range"]], want, rtol=1e-12), (g["range"], want)
    return f"{len(reqs)} averaged planes, a refusal, 4 comparisons, 2 cube ranges"


def t_density_weighted(tmp):
    """PS-DTFE's density-weighted velocity over a thick slice, on a coarser output's cells and as arrows: by mass, as the
    velocity (three cells of density 0.1, 10, 0.1 at v_y = -300, 100, -300 km/s: 92.16); the fields of classes: one plane."""
    n, rho, vy = 8, np.full(8, 0.1), np.full(8, -300.0)
    rho[3], vy[3] = 10, 100
    den = np.broadcast_to(rho[:, None, None], (n,) * 3).astype(np.float32)
    vel = np.zeros((n,) * 3 + (3,), np.float32)
    vel[..., 1] = vy[:, None, None]
    tmp.mkdir(parents=True)
    for sfx, a in (("a_den", den), ("a_vel", vel), ("a_velRho", vel), ("foldClass", den), ("nexusClass", den)):
        np.ascontiguousarray(a).tofile(tmp / f"w.{sfx}")
    (tmp / "w.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 8] * 3, "periodic": True}))
    r = {"output": str(tmp / "w"), "axis": 0, "index": 3, "component": "y", "gradient": "stored"}
    of = lambda name, more: dict(r, name=name, **more)  # noqa: E731
    slab, block, arrow = {"thickness": 3}, {"match": 4, "index": 1}, {"arrows": 2, "thickness": 3}
    got = lamina_slice(tmp / "nodata", [str(tmp)], [of(name, more) for name in ("velocity", "velocity_rho") for more in (slab, block, arrow)]
                       + [of(name, more) for name in ("fold_class", "nexus_class") for more in (slab, block)])
    assert not any("error" in g for g in got[:6]), got[:6]
    values = [as_floats(g["values"] if "values" in g else g["arrows"]["u"]) for g in got[:6]]
    mean = lambda x, w: float((x * w).sum() / w.sum())  # noqa: E731
    want = [mean(vy[2:5], rho[2:5]), mean(vy[2:4], rho[2:4]), mean(vy[2:5], rho[2:5])] * 2
    assert abs(want[0] - 92.16) < 0.005 and all(np.allclose(v, w, rtol=1e-6) for v, w in zip(values, want)), [v[0] for v in values]
    assert [g["arrows"]["weighting"] for g in (got[2], got[5])] == ["mass", "mass"], got[5]["arrows"]["weighting"]
    assert all("one plane only" in g.get("error", "") for g in got[6:]), [g.get("error") for g in got[6:]]
    return f"{want[0]:.2f} km/s over the slab"


def t_bricks(tmp):
    """A z-plane of a grid with a fast-read copy (bricks.h, written by `lamina bricks`) is read off the copy: the same
    values as grids.py's plane of the grid file; a copy overwritten in place shows (it is what was read), x-planes do
    not use it, LAMINA_NO_BRICKS=1 reads the file, and a grid changed since the copy is read from itself again."""
    rng = np.random.default_rng(9)
    c = tmp / "b"
    n = 40                                   # (not a multiple of 32: the last brick per axis is padded)
    grid(c / "br.a_den", n, rng=rng)
    grid(c / "br.a_vel", n, 3, rng=rng)
    (c / "br.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 20, 0, 20, 0, 20]}))
    root = tmp / "nodata"
    root.mkdir(parents=True, exist_ok=True)
    br = str(c / "br")
    pr = subprocess.run([str(LAMINA), "bricks", br, "--suffixes", "a_den,a_vel"], capture_output=True, text=True,
                        timeout=120)
    assert pr.returncode == 0, pr.stderr[-800:]
    copy = c / "bricks" / "br.a_den"
    assert copy.is_file() and (c / "bricks" / "br.a_vel").is_file(), list(c.rglob("*"))

    def run(reqs, extra=None):
        pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(root), "--dir", str(c)],
                            input=json.dumps(reqs), capture_output=True, text=True, timeout=600,
                            env={**os.environ, **(extra or {})})
        assert pr.returncode == 0, pr.stderr[-800:]
        return json.loads(pr.stdout)

    o = {str(x.root): x for _t, x in G.find_outputs(str(root), [str(c)])}[br]
    planes = [{"output": br, "name": nm, "component": comp, "axis": ax, "index": i, "gradient": "stored",
               "smooth": 0.0, "edges": "wrap"} for nm, comp in (("density", "value"), ("velocity", "x"),
                                                                ("velocity", "norm")) for ax, i in ((2, 7), (2, 39),
                                                                                                    (0, 3))]

    def same(got):
        for r, g in zip(planes, got):
            want = G.map_plane(o, r["name"], r["axis"], r["index"], r["component"], "stored", 0.0)
            a = as_floats(g["values"]).reshape(want.shape)
            if not np.array_equal(a, want):
                return f"{r['name']} {r['component']} axis {r['axis']} index {r['index']}"
        return None

    assert same(run(planes)) is None, same(run(planes))
    # the copy is what a z-plane reads: overwritten (same size, the record still holds), it shows
    copy.write_bytes(np.full(n ** 3 + 0, 0, np.float32).tobytes().ljust(copy.stat().st_size, b"\0"))
    got = run(planes)
    zs = [as_floats(g["values"]) for r, g in zip(planes, got) if r["name"] == "density" and r["axis"] == 2]
    assert all(np.all(z == 0) for z in zs), "the z-planes were not read off the copy"
    xs = [g for r, g in zip(planes, got) if r["name"] == "density" and r["axis"] == 0]
    assert not np.all(as_floats(xs[0]["values"]) == 0), "an x-plane was read off the copy"
    assert same(run(planes, {"LAMINA_NO_BRICKS": "1"})) is None
    # the grid changed since the copy: not vouched for any more, the grid file read
    st = (c / "br.a_den").stat()
    os.utime(c / "br.a_den", ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    assert same(run(planes)) is None
    return f"{len(planes)} planes, n {n}"


def t_full_load(tmp):
    """Whole grids loaded in the background (grids.full_load_plan / load_full; Luuk's choice of 16 Dec: the file
    mapped and read through, no private copy): a grid that fits three quarters of the cube budget is kept mapped, one
    that does not has the map's component computed for every cell (float32); planes from either equal grids.py's
    (float32-rounded for the component); a stopped load keeps nothing; a file cut short under its mapping reads as
    zeros with an error instead of crashing the app (SIGBUS)."""
    rng = np.random.default_rng(5)
    c1 = tmp / "fl"
    n = 32
    grid(c1 / "big.a_den", n, rng=rng)
    grid(c1 / "big.a_vel", n, 3, rng=rng)
    grid(c1 / "big.a_streams", n, rng=rng, kind="streams")
    (c1 / "big.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 20, 0, 20, 0, 20]}))
    c2 = tmp / "cut"
    grid(c2 / "cut.a_den", n, rng=rng)
    (c2 / "cut.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 20, 0, 20, 0, 20]}))
    root = tmp / "nodata"
    root.mkdir(parents=True, exist_ok=True)
    dirs = [str(c1), str(c2)]
    big, cut = str(c1 / "big"), str(c2 / "cut")
    # budget 400 kB (three quarters: 300 kB): the density (131 kB) mapped whole, the velocity (393 kB) as components
    env = {**os.environ, "LAMINA_GUI_CUBE_GB": "0.0004", "LAMINA_CUBE_EAGER_BYTES": "100000"}

    def run(reqs, extra=None):
        pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(root), *sum((["--dir", d] for d in dirs), [])],
                            input=json.dumps(reqs), capture_output=True, text=True, timeout=600, env={**env, **(extra or {})})
        assert pr.returncode == 0, pr.stderr[-800:]
        return json.loads(pr.stdout)

    outs = {str(o.root): o for _t, o in G.find_outputs(str(root), dirs)}
    o = outs[big]
    planes = [{"output": big, "name": nm, "component": comp, "axis": ax, "index": i, "gradient": "stored",
               "smooth": 0.0, "edges": "wrap"} for nm, comp in (("density", "value"), ("velocity", "x"),
                                                                ("velocity", "norm")) for ax, i in ((2, 5), (1, 9))]
    got = run([{"output": big, "name": "density", "component": "value", "full_load": True},
               {"output": big, "name": "density", "component": "value", "full_load": True},
               {"output": big, "name": "velocity", "component": "x", "full_load": True},
               {"output": big, "name": "velocity", "component": "norm", "full_load": {"cancel": True}},
               {"output": big, "name": "streams", "component": "value", "full_load": True}] + planes)
    cube, again, comp, stopped, small = got[:5]
    assert cube["plan"]["kind"] == "cube" and cube["ran"] and cube["kept"] and cube["mapped"], cube
    assert cube["registered"] and not cube["loading"] and cube["done"] == cube["total"] == n ** 3 * 4, cube
    assert again["plan"] is None, again                                  # (kept: nothing to load)
    assert comp["plan"]["kind"] == "component" and comp["ran"] and comp["kept"] and comp["ready"], comp
    assert stopped["cancelled"] and not stopped["kept"] and not stopped["loading"], stopped
    assert small["plan"]["kind"] == "cube" and small["ran"], small
    for r, g in zip(planes, got[5:]):
        want = G.map_plane(o, r["name"], r["axis"], r["index"], r["component"], "stored", 0.0)
        a = as_floats(g["values"]).reshape(want.shape)
        if r["component"] == "x":                                         # the loaded component: float32
            assert np.allclose(a, want, rtol=2e-7, atol=0), (r, float(np.abs(a - want).max()))
        else:
            assert np.array_equal(a, want), (r, float(np.abs(a - want).max()))
    # without mapping (LAMINA_NO_MMAP): the same planes from a copy in memory
    nomap = run([{"output": big, "name": "density", "component": "value", "full_load": True}, planes[0]],
                {"LAMINA_NO_MMAP": "1"})
    assert nomap[0]["ran"] and nomap[0]["kept"] and not nomap[0]["mapped"], nomap[0]
    assert as_floats(nomap[1]["values"]).tolist() == as_floats(got[5]["values"]).tolist()
    if sys.platform == "win32":     # (Windows refuses to cut a file short while it is mapped: no such case there)
        return f"cube {cube['plan']['bytes']} B mapped, component of {comp['plan']['bytes']} B, a stopped load, " \
               f"{len(planes)} planes equal (a file cut under its mapping: not on Windows)"
    # the file cut to a quarter under its mapping: its pages past the end read as zeros, the cube says it is lost
    lost = run([{"output": cut, "name": "density", "component": "value", "lost_check": str(c2 / "cut.a_den")}])[0]
    assert lost["mapped"] and not lost["lost_before"] and lost["lost"] and lost["tail_sum"] == 0, lost
    assert lost["read"] != "ok", lost
    return (f"cube {cube['plan']['bytes']} B mapped, component of {comp['plan']['bytes']} B, a stopped load, "
            f"{len(planes)} planes equal, a cut file: '{lost['read']}'")


def t_load_rules(tmp):
    """Which whole-grid loads Explore starts (round 8, the Mac's T7 analysis): a field computed from the velocity
    (divergence, no mean-field grid) loads the velocity grid whole, its derived planes the same values with and without
    that load; a grid with fast-read copies (bricks) gets no load of its own -- the velocity still does while fields are
    computed from it; LAMINA_SLOW_DISK marks the plans of a slow disk; LAMINA_NO_DERIVED_LOAD turns the first rule off."""
    rng = np.random.default_rng(11)
    c = tmp / "lr"
    n = 32
    grid(c / "lr.a_den", n, rng=rng)
    grid(c / "lr.a_vel", n, 3, rng=rng)
    grid(c / "lr.a_streams", n, rng=rng, kind="streams")
    (c / "lr.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 20, 0, 20, 0, 20]}))
    root = tmp / "nodata"
    root.mkdir(parents=True, exist_ok=True)
    lr = str(c / "lr")
    # budget 1 MB (three quarters: 750 kB): every grid here fits whole; eager reads only up to 100 kB
    env = {**os.environ, "LAMINA_GUI_CUBE_GB": "0.001", "LAMINA_CUBE_EAGER_BYTES": "100000"}

    def run(reqs, extra=None):
        pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(root), "--dir", str(c)],
                            input=json.dumps(reqs), capture_output=True, text=True, timeout=600, env={**env, **(extra or {})})
        assert pr.returncode == 0, pr.stderr[-800:]
        return json.loads(pr.stdout)

    div = [{"output": lr, "name": "divergence", "component": "value", "axis": ax, "index": i, "gradient": "stored",
            "smooth": 0.0, "edges": "wrap"} for ax, i in ((2, 5), (0, 9), (1, 30))]
    load = {"output": lr, "name": "divergence", "component": "value", "gradient": "stored", "full_load": True}
    got = run([load, load] + div)
    first, again = got[:2]
    assert first["plan"] and first["plan"]["kind"] == "cube" and first["plan"]["names"] == ["velocity"], first
    assert first["plan"]["for_derived"] and first["plan"]["feeds_derived"] and first["ran"] and first["kept"], first
    assert first["done"] == first["total"] == n ** 3 * 3 * 4, first
    assert again["plan"] is None, again                                  # (kept: nothing to load)
    cold = run(div, {"LAMINA_NO_DERIVED_LOAD": "1"})
    for r, a, b in zip(div, got[2:], cold):
        assert as_floats(a["values"]).tolist() == as_floats(b["values"]).tolist(), r
    off = run([load], {"LAMINA_NO_DERIVED_LOAD": "1"})[0]
    assert off["plan"] is None, off
    # the density: a load of its own without copies, none with them; the velocity keeps its load (fields read it whole)
    den = {"output": lr, "name": "density", "component": "value", "full_load": True}
    vel = {"output": lr, "name": "velocity", "component": "x", "full_load": True}
    before = run([den, vel], {"LAMINA_SLOW_DISK": "0"})
    assert before[0]["plan"]["names"] == ["density"] and not before[0]["plan"]["feeds_derived"], before[0]
    assert before[1]["plan"]["feeds_derived"] and not before[1]["plan"]["slow_disk"], before[1]
    pr = subprocess.run([str(LAMINA), "bricks", lr, "--suffixes", "a_den,a_vel,a_streams"], capture_output=True,
                        text=True, timeout=120)
    assert pr.returncode == 0, pr.stderr[-800:]
    stm = {"output": lr, "name": "streams", "component": "value", "full_load": True}
    after = run([den, vel, stm], {"LAMINA_SLOW_DISK": "1"})
    assert after[0]["plan"] is None and after[2]["plan"] is None, after
    assert after[1]["plan"]["feeds_derived"] and after[1]["plan"]["slow_disk"] and after[1]["ran"], after[1]
    nob = run([den], {"LAMINA_NO_BRICKS": "1"})[0]
    assert nob["plan"] and nob["plan"]["names"] == ["density"], nob
    return f"derived load {first['plan']['bytes']} B, {len(div)} derived planes equal, bricked grids skipped"


def t_z_windows(tmp):
    """The z-planes of a grid not held whole come several at a time, from the cached file (16) or its fast-read copy (32),
    and are kept for the next ones: every plane in turn, back again and in far jumps is the grid's own, float32 and
    float64, one and three values a cell, in a box that is no multiple of either; a slab and a smoothed plane too."""
    rng = np.random.default_rng(12)
    c = tmp / "zw"
    n = 40
    cubes = {}
    for nm, dt in (("f4", np.float32), ("f8", np.float64)):
        grid(c / f"{nm}.a_den", n, dtype=dt, rng=rng)
        grid(c / f"{nm}.a_vel", n, 3, dtype=dt, rng=rng)
        (c / f"{nm}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 20, 0, 20, 0, 20]}))
        cubes[nm] = {"density": np.fromfile(c / f"{nm}.a_den", dt).reshape(n, n, n).astype(float),
                     "velocity": np.fromfile(c / f"{nm}.a_vel", dt).reshape(n, n, n, 3).astype(float)}
    pr = subprocess.run([str(LAMINA), "bricks", str(c / "f4"), "--suffixes", "a_den,a_vel"], capture_output=True, text=True,
                        timeout=120)
    assert pr.returncode == 0, pr.stderr[-800:]
    root = tmp / "nodata"
    root.mkdir(parents=True, exist_ok=True)
    order = list(range(n)) + list(range(n - 1, -1, -1)) + [3, 31, 5, 39, 0, 33, 17]
    count = 0
    for nm in ("f4", "f8"):
        reqs = [{"output": str(c / nm), "name": f, "component": comp, "axis": 2, "index": i, "gradient": "stored",
                 "smooth": 0.0, "edges": "wrap"} for i in order for f, comp in (("density", "value"), ("velocity", "y"))]
        more = [{**reqs[0], "index": i, "thickness": t, "smooth": sm} for i, t, sm in ((20, 5, 0.0), (1, 17, 0.0), (38, 1, 1.5))]
        # (nothing read whole; a tight cache: 2 MB, of which the kept planes get an eighth)
        got = {}
        for how, extra in (("windows", {}), ("tight", {"LAMINA_GUI_CUBE_GB": "0.002"}), ("no copy", {"LAMINA_NO_BRICKS": "1"}),
                           ("copy only", {"LAMINA_NO_PLANE_GATHER": "1"}),
                           ("neither", {"LAMINA_NO_BRICKS": "1", "LAMINA_NO_PLANE_GATHER": "1"})):
            pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(root), "--dir", str(c)], capture_output=True,
                                input=json.dumps(reqs + more), text=True, timeout=600,
                                env={**os.environ, "LAMINA_CUBE_EAGER_BYTES": "1000", **extra})
            assert pr.returncode == 0, pr.stderr[-800:]
            got[how] = json.loads(pr.stdout)
            for r, g in zip(reqs, got[how]):
                a = cubes[nm][r["name"]][:, :, r["index"]]
                a = a[..., 1] if r["name"] == "velocity" else a
                assert np.array_equal(as_floats(g["values"]).reshape(n, n), a), (how, nm, r)
                count += 1
            for r, g, w in zip(more, got[how][len(reqs):], got["windows"][len(reqs):]):
                assert "error" not in g and g["values"] == w["values"], (how, nm, r)
    return f"{count} planes, n {n}"


def t_smooth3d_sums(tmp):
    """A Gaussian of some cells in 3D by the sums of its neighbours (single precision) and by the transforms (double): both
    the plain transform's cells in double precision, the emptiest beside a cluster too, on a periodic and an open box."""
    rng = np.random.default_rng(5)
    c = tmp / "s3s"
    c.mkdir(parents=True, exist_ok=True)
    (tmp / "nodata").mkdir(parents=True, exist_ok=True)
    n = 72
    d = np.exp(rng.normal(0, 2.0, (n,) * 3)).astype(np.float32)
    d[30:33, 40:43, 20:23] = 3e6
    d.tofile(c / "g.a_den")
    worst = {}
    for periodic in (True, False):
        (c / "g.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 36, 0, 36, 0, 36], "periodic": periodic}))
        x = d.astype(float)
        if not periodic:
            for a in range(3):
                x = np.concatenate([x, np.flip(x, a)], a)
        m = x.shape[0]
        for cells in (2.5, 3.3, 4.0):
            g = np.exp(-0.5 * (2 * np.pi * np.fft.fftfreq(m) * cells) ** 2)
            want = np.fft.ifftn(np.fft.fftn(x) * g[:, None, None] * g[None, :, None] * g[None, None, :]).real[:n, :n, :n]
            reqs = [{"output": str(c / "g"), "name": "density", "component": "value", "axis": a, "index": i,
                     "gradient": "stored", "smooth": cells, "smooth3d": True}
                    for a, i in ((0, 0), (0, 31), (1, 71), (2, 40))]
            for how in ("0", "100"):
                pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(tmp / "nodata"), "--dir", str(c)],
                                    capture_output=True, input=json.dumps(reqs), text=True, timeout=600,
                                    env={**os.environ, "LAMINA_DIRECT_SMOOTH": how})
                assert pr.returncode == 0, pr.stderr[-800:]
                for r, got in zip(reqs, json.loads(pr.stdout)):
                    assert "error" not in got, got
                    w = np.take(want, r["index"], r["axis"])
                    off = np.abs(as_floats(got["values"]).reshape(n, n) / w - 1).max()
                    worst[how] = max(worst.get(how, 0), off)
                    assert off < 1e-6, (periodic, cells, how, r, off)
    d[7, 8, 9] = np.nan                  # (a cell that is no number: the map's every cell, at every width)
    d.tofile(c / "g.a_den")
    for how in ("0", "100"):
        pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(tmp / "nodata"), "--dir", str(c)],
                            capture_output=True, input=json.dumps(reqs[:1]), text=True, timeout=600,
                            env={**os.environ, "LAMINA_DIRECT_SMOOTH": how})
        got = json.loads(pr.stdout)[0]
        assert np.isnan(as_floats(got["values"])).all(), (how, got.get("error"))
    return "at most %.1g (sums) and %.1g (transforms) of a cell off" % (worst["100"], worst["0"])


def t_smooth3d_half(tmp):
    """The same Gaussians through a grid of half the cells a side (widths of 3.3 cells and more): the plain transform's
    cells to 1e-6 of each (1e-5 below 3.7 cells), of a density with a cluster beside voids and of a velocity's component,
    on a periodic and an open box, at the faces too; a cell that is no number: no number in the map."""
    rng = np.random.default_rng(6)
    c = tmp / "s3h"
    c.mkdir(parents=True, exist_ok=True)
    (tmp / "nodata").mkdir(parents=True, exist_ok=True)
    n = 104
    d = np.exp(rng.normal(0, 2.0, (n,) * 3)).astype(np.float32)
    d[30:33, 101:104, 0:3] = 3e6
    d.tofile(c / "g.a_den")
    v = rng.normal(0, 300, (n, n, n, 3)).astype(np.float32)
    v.tofile(c / "g.a_vel")

    def planes(reqs, **env):
        pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(tmp / "nodata"), "--dir", str(c)],
                            capture_output=True, input=json.dumps(reqs), text=True, timeout=600, env={**os.environ, **env})
        assert pr.returncode == 0, pr.stderr[-800:]
        out = json.loads(pr.stdout)
        assert not any("error" in q for q in out), [q.get("error") for q in out]
        return [as_floats(q["values"]).reshape(n, n) for q in out]

    worst = {}
    for periodic in (True, False):
        (c / "g.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 52, 0, 52, 0, 52], "periodic": periodic}))
        spectra = {}
        for name, comp, x in (("density", "value", d), ("velocity", "x", v[..., 0])):
            x = x.astype(float)
            if not periodic:
                for a in range(3):
                    x = np.concatenate([x, np.flip(x, a)], a)
            spectra[name, comp] = np.fft.rfftn(x)
        for cells in (3.3, 3.7, 4.4, 5.0):
            for (name, comp), sp in spectra.items():
                m = sp.shape[0]
                g = np.exp(-0.5 * (2 * np.pi * np.fft.fftfreq(m) * cells) ** 2)
                want = np.fft.irfftn(sp * g[:, None, None] * g[None, :, None] * g[None, None, :m // 2 + 1], s=(m,) * 3, axes=(0, 1, 2))[:n, :n, :n]
                reqs = [{"output": str(c / "g"), "name": name, "component": comp, "axis": a, "index": i, "gradient": "stored",
                         "smooth": cells, "smooth3d": True} for a, i in ((0, 0), (0, 31), (1, 103), (2, 0), (2, 58))]
                got, full = planes(reqs), planes(reqs, LAMINA_HALF_SMOOTH="0")
                assert any((p != q).any() for p, q in zip(got, full)), "both the same way?"
                for r, p in zip(reqs, got):
                    w = np.take(want, r["index"], r["axis"])
                    off = np.abs(p / w - 1).max() if name == "density" else np.abs(p - w).max() / np.abs(want).max()
                    kind = "from 3.7 cells" if cells >= 3.7 else "below"
                    worst[kind] = max(worst.get(kind, 0), off)
                    assert off < (1e-6 if cells >= 3.7 else 1e-5), (periodic, cells, r, off)
    d[7, 8, 9] = np.inf
    d.tofile(c / "g.a_den")
    r = {"output": str(c / "g"), "name": "density", "component": "value", "axis": 0, "index": 50, "gradient": "stored",
         "smooth": 4.0, "smooth3d": True}
    for env in ({}, {"LAMINA_HALF_SMOOTH": "0"}):
        assert not np.isfinite(planes([r], **env)[0]).any(), env
    return ", ".join(f"{k}: at most {x:.1g} off" for k, x in worst.items())


def t_first_picture(tmp):
    """What Explore asks before it draws a map: whether it needs a pass over a whole grid (map_cost), which coarse copy is
    there first (quick_output: none when the map itself is there in time, the finest one that is, else the smallest),
    the smallest copy read ahead and kept beside the grids (warm_preview, not in a cache without room for it), and the two
    planes of a comparison read together, each the plane read alone."""
    rng = np.random.default_rng(13)
    c = tmp / "fp"
    n = 32
    for nm in ("a", "b"):
        grid(c / f"{nm}.a_den", n, rng=rng)
        grid(c / f"{nm}.a_vel", n, 3, rng=rng)
        grid(c / f"{nm}.a_streams", n, rng=rng, kind="streams")
        (c / f"{nm}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 20, 0, 20, 0, 20]}))
        pr = subprocess.run([str(LAMINA), "coarse", str(c / nm), "--levels", "16", "8"], capture_output=True, text=True,
                            timeout=300)
        assert pr.returncode == 0, pr.stderr[-800:]
    root = tmp / "nodata"
    root.mkdir(parents=True, exist_ok=True)
    a, b = str(c / "a"), str(c / "b")

    def run(reqs, extra=None):
        pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(root), "--dir", str(c)], input=json.dumps(reqs),
                            capture_output=True, text=True, timeout=600, env={**os.environ, "LAMINA_FREE_GB": "64", **(extra or {})})
        assert pr.returncode == 0, pr.stderr[-800:]
        return json.loads(pr.stdout)

    den = {"output": a, "name": "density", "component": "value", "axis": 2, "index": 9, "gradient": "stored"}
    div = den | {"name": "divergence"}
    ask = {"cost": True, "levels": [16, 8]}
    slow, soon = ask | {"within": 0.0}, ask | {"within": 1e9}
    got = run([den | soon, den | ask | {"cost": True, "warm": True}, div | slow, div | soon, div | slow | {"other": b},
               den | soon | {"other": b}, div, div | slow, den | slow | {"smooth": 1.5, "smooth3d": True}])
    assert got[0]["quick"] is None and not got[0]["pass"], got[0]
    assert got[1]["warm"] is True and got[1]["read"] in range(0, 4 * n ** 3 + 1), got[1]
    assert got[2]["pass"] and got[2]["quick"] == 8 and got[3]["quick"] is None, got[2:4]
    assert got[4]["quick"] == [8, 8] and got[5]["quick"] == [None, None], got[4:6]
    assert not got[7]["pass"] and got[7]["read"] == 0, got[7]              # (its values are kept now)
    assert got[8]["quick"] == 8, got[8]
    # a coarse copy is kept in memory of its own: the pages of a mapped file go while a large grid is read past them
    got = run([den | {"cost": True, "warm": True, "levels": [8]}, den | {"why": True, "mapped": True, "levels": [8]}])
    assert got[0]["warm"] is True and got[1]["preview_level"] == 8 and got[1]["preview_mapped"] is False, got
    # a derivative's plane is quick once its values are found; made of derivatives within the plane, it needs no pass
    ready = div | {"why": True, "min_bytes": 4096}
    vort = [div | {"name": "vorticity", "component": comp, "axis": ax, "index": 5} for comp in "xyz" for ax in range(3)]
    grad = [div | {"name": "gradient", "component": comp, "axis": ax, "index": 5} for comp in ("xy", "yz", "zz") for ax in range(3)]
    got = run([ready, div, ready] + [v | ask for v in vort + grad])
    assert [g["ready"] for g in (got[0], got[2])] == [False, True], got[:3:2]
    for v, g in zip(vort + grad, got[3:]):
        normal, comp = "xyz"[v["axis"]], v["component"]
        assert g["pass"] == (normal != comp if v["name"] == "vorticity" else normal == comp[1]), (v, g)
    # ... with the values of the pass (the plane's gradient kept: found by the divergence's)
    for v in vort + grad:
        own, off_pass = run([v])[0], run([div | {"axis": v["axis"], "index": 5}, v])[1]
        assert "error" not in own and own["values"] == off_pass["values"], v
    # what a slab, a z-plane, arrows and a grid written of a derivative read, and the written one's copy: the coarse velocity
    small = {"LAMINA_CUBE_EAGER_BYTES": "1000", "LAMINA_NO_MMAP": "1", "LAMINA_NO_BRICKS": "1"}
    import h5py
    with h5py.File(c / "combined_004.hdf5", "w") as f:
        parts = np.array([0, 4096, 0, 0, 0, 0], np.uint32)
        f.create_group("Header").attrs.update({"NumPart_ThisFile": parts, "NumPart_Total": parts, "MassTable": parts * 0.01, "Omega0": 0.31,
                                               "OmegaLambda": 0.69, "BoxSize": 20000.0, "Time": 1.0, "Redshift": 0.0, "HubbleParam": 0.7})
    pr = subprocess.run([str(LAMINA), "meanfield", b], capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0 and Path(b + ".a_velDivMean").exists(), pr.stderr[-800:]
    plane = 4 * n * n
    of_b = {"output": b, "axis": 0, "index": 9}
    for q, want in ((den | {"axis": 0}, plane), (den | {"axis": 0, "thickness": 4}, 4 * plane), (den, n * plane),
                    (den | {"axis": 0, "name": "velocity", "component": "norm", "thickness": 4}, 4 * 4 * plane),
                    (div | of_b, plane), (div | of_b | {"axis": 2}, n * plane), (div | of_b | {"thickness": 3}, 3 * plane)):
        g = run([q | slow], small)[0]
        assert not g["pass"] and g["read"] == want and (q["axis"] < 2 or g["quick"] == 8), (q, want, g)
    # no room beside the grids kept: nothing is read ahead
    assert run([den | ask | {"warm": True}], {"LAMINA_GUI_CUBE_GB": "0.0000001"})[0]["warm"] is False
    # a comparison's two planes
    pairs = [{"output": a, "name": nm, "component": comp, "axis": ax, "index": i, "gradient": "stored", "match": m,
              "thickness": t, "edges": "wrap"} for nm, comp in (("density", "value"), ("velocity", "norm"), ("divergence", "value"))
             for ax, i, m, t in ((2, 5, n, 1), (0, 3, n, 4), (1, 7, 16, 1))]
    both = run([p | {"other": b} for p in pairs])
    alone = run([p | {"output": o} for p in pairs for o in (a, b)])
    for k, (p, g) in enumerate(zip(pairs, both)):
        assert "error" not in g and g["values"] == alone[2 * k]["values"] and g["other"] == alone[2 * k + 1]["values"], (p, g.get("error"))
    return f"{len(pairs)} pairs of planes, copies of {ask['levels']} cells a side"


def t_given_up(tmp):
    """A map given up while it is read or computed (cancel.h: Explore's next map is wanted by then) ends with nothing half
    made: before it starts and at some moments on its way, for every kind of map, from the files and through the
    fast-read copies -- and the same map asked for again has the values of one never given up."""
    rng = np.random.default_rng(14)
    c = tmp / "gu"
    n = 64
    grid(c / "g.a_den", n, rng=rng)
    grid(c / "g.a_vel", n, 3, rng=rng)
    grid(c / "g.a_streams", n, rng=rng, kind="streams")
    (c / "g.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 20, 0, 20, 0, 20]}))
    root = tmp / "nodata"
    root.mkdir(parents=True, exist_ok=True)
    g = str(c / "g")
    base = {"output": g, "axis": 2, "index": 21, "gradient": "stored", "edges": "wrap"}
    maps = [base | {"name": "density", "component": "value"}, base | {"name": "density", "component": "value", "axis": 0},
            base | {"name": "velocity", "component": "norm", "thickness": 9},
            base | {"name": "density", "component": "value", "smooth": 2.0, "smooth3d": True},
            base | {"name": "divergence", "component": "value"}, base | {"name": "vorticity", "component": "norm", "axis": 1},
            base | {"name": "density", "component": "value", "range": True, "log": True},
            base | {"name": "shear", "component": "norm", "range": True},
            base | {"name": "velocity", "component": "norm", "arrows": 8}]

    def run(reqs, extra):
        pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(root), "--dir", str(c)], input=json.dumps(reqs),
                            capture_output=True, text=True, timeout=600, env={**os.environ, "LAMINA_FREE_GB": "64", **extra})
        assert pr.returncode == 0, pr.stderr[-800:]
        return json.loads(pr.stdout)

    for how, extra in (("kept", {}), ("windows", {"LAMINA_CUBE_EAGER_BYTES": "1000"}),
                       ("tight", {"LAMINA_CUBE_EAGER_BYTES": "1000", "LAMINA_GUI_CUBE_GB": "0.004"}), ("copies", {})):
        if how == "copies":
            extra = {"LAMINA_CUBE_EAGER_BYTES": "1000"}
            pr = subprocess.run([str(LAMINA), "bricks", g, "--suffixes", "a_den,a_vel"], capture_output=True, text=True, timeout=120)
            assert pr.returncode == 0, pr.stderr[-800:]
        want = run(maps, extra)
        assert not [w for w in want if "error" in w], [w.get("error") for w in want]
        tries = [0, 0.05, 0.3, 1, 3]
        got = run([m | t for m in maps for t in [{"cancel_ms": ms} for ms in tries] + [{}]], extra)
        for k, (m, w) in enumerate(zip(maps, want)):
            mine = got[k * (len(tries) + 1):(k + 1) * (len(tries) + 1)]
            assert all(x["error"] in (None, "cancelled") for x in mine[:-1]), (how, m, mine[:-1])
            if m["name"] in ("divergence", "vorticity") or "smooth3d" in m:
                assert mine[0]["cancelled"], (how, m, mine[0])
            assert mine[-1] == w, (how, m)
    # a plane made ahead of the user and given up at the moment that a map comes to wait for it: the map's values are whole
    ahead = [base | {"name": "divergence", "component": "value", "axis": a, "index": i, "cancel_ms": 0.05 * (i % 40)}
             for a in (0, 1, 2) for i in range(n)]
    want = run([{k: v for k, v in m.items() if k != "cancel_ms"} for m in ahead], {})
    for m, w, got in zip(ahead, want, run([m | {"ahead": True} for m in ahead], {})):
        assert "error" not in w and got == w, (m, got.get("error"))
    return (f"{len(maps)} kinds of map, each given up at {len(tries)} moments, 4 ways of reading; {len(ahead)} planes wanted "
            "while the work ahead that made them was given up")


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    check("every field's map plane, component, axis, derivative family and smoothing, the files it reads and the "
          "arrows of each vector field (lamina explore slice == grids.map_plane / source_files / arrow_field)",
          lambda: t_slices(TMP), required=True)
    check("the map smoothed in 3D, the answers behind its 3D tick (why not, memory, kept, a quick plane) and the "
          "coarse copies a z-plane is previewed from (grids.map_plane(smooth3d) / smooth3d_why / preview_output)",
          lambda: t_smooth3d(TMP / "s3"), required=True)
    words.check("why a map is not smoothed in 3D, in words", lambda: t_words(TMP / "words"), required=True)
    check("the reviewed rules: smoothing mirrored on an open box, mass-weighted arrows scaled to the 95th percentile "
          "with a key, the velocity's coarse copies by mass", lambda: t_new_rules(TMP / "nr"), required=True)
    check("slab maps, a finer run on a coarser one's cells, comparisons across resolutions, the whole cube's colour "
          "range", lambda: t_averaged(TMP / "av"), required=True)
    check("the density-weighted velocity averaged by mass; the fields of classes in one plane only",
          lambda: t_density_weighted(TMP / "dw"), required=True)
    check("z-planes off the pipeline's fast-read copies (lamina bricks): the grid's values; the copy is what is read; "
          "not when LAMINA_NO_BRICKS is set or the grid changed since", lambda: t_bricks(TMP / "br"), required=True)
    check("smoothing in 3D by sums over the neighbours and by transforms: every cell to 1e-6 of itself",
          lambda: t_smooth3d_sums(TMP), required=True)
    check("smoothing in 3D through half the cells a side: every cell to 1e-6 of itself from 3.7 cells on, 1e-5 from 3.3",
          lambda: t_smooth3d_half(TMP), required=True)
    check("whole grids loaded in the background: mapped (no copy) or the map's component; the planes from them, a "
          "stopped load, a file cut short under its mapping (grids.full_load_plan / load_full)",
          lambda: t_full_load(TMP / "full"), required=True)
    check("which whole-grid loads start: the velocity for a field computed from it, none for a grid with fast-read "
          "copies unless the derived fields need it, slow-disk marks (round 8)", lambda: t_load_rules(TMP / "lr"),
          required=True)
    check("z-planes read several at a time and kept: every plane the grid's own, forwards, backwards and in jumps",
          lambda: t_z_windows(TMP / "zw"), required=True)
    check("before a map is drawn: what it costs, the coarse copy that is there first, that copy read ahead; both planes of a "
          "comparison", lambda: t_first_picture(TMP / "fp"), required=True)
    check("maps given up on their way: they end, and the same maps asked for again have their values",
          lambda: t_given_up(TMP / "gu"), required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
