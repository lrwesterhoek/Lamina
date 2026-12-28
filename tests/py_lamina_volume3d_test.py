"""The 3D view's volume data in C++ (src/analysis/volume3d.cc, `lamina explore volume`) against the launcher's
tests/reference/gui/volume3d.py and volume_gl.py: the window's cells averaged down (plain means, components, the curl, the
exact fold flag, the dispersion over the block's mass; whole box, periodic windows across a face,
uneven blocks), the levels, their counts and range, the coarse copy, level slopes and percentiles, the default range,
the transfer function with contour shells, the basin flood, the GPU's empty-space blocks and half cube, and the slice
plan of the QPainter fallback. Then the ray-march (choice 46), which has no Python original: the CPU's reference
(raymarch_cpu) gives every ray the opacity of its own path through the cube, at any detail, angle and perspective, and
keeps cells without a value out of the colours; the GPU's picture (lamina-app --volume-check: Metal on macOS, Vulkan
here under Xvfb) matches the reference.
Usage:  python3 tests/py_lamina_volume3d_test.py      (exit 0 = pass; needs ./lamina, ./lamina-app for the GPU)"""
import json
import math
import os
import random
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, gpu_env, setup, summary

TMP = Path(setup("lamina_volume3d_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)

import grids as G  # noqa: E402
import view3d as V  # noqa: E402
import volume3d as VOL  # noqa: E402
import volume_gl as VGL  # noqa: E402


def enc(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [enc(x) for x in v]
    v = float(v)
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf") if math.isinf(v) else v


def dec(v):
    if isinstance(v, list):
        return np.array([dec(x) for x in v], dtype=float)
    return float(v) if not isinstance(v, str) else {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}[v]


def snapshot(path, box_kpc=35000.0, z=1.5, h=0.6774):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        hd = f.create_group("Header")
        hd.attrs["BoxSize"] = box_kpc
        hd.attrs["Redshift"] = z
        hd.attrs["Time"] = 1.0 / (1.0 + z)
        hd.attrs["HubbleParam"] = h


def grid(path, n, ncomp=1, dtype=np.float32, rng=None, kind="smooth"):
    shape = (n,) * 3 + ((ncomp,) if ncomp > 1 else ())
    if kind == "streams":
        a = (1 + 2 * (rng.random(shape) < 0.2)).astype(dtype)
    elif kind == "class":
        a = rng.integers(0, 4, shape).astype(dtype)
    elif kind == "density":     # log-normal-ish, some empty cells
        x = np.indices((n,) * 3).astype(float) * (2 * np.pi / n)
        a = np.exp(1.5 * sum(np.sin((i + 1) * x[i] + 0.3 * i) for i in range(3)) + 0.5 * rng.standard_normal(shape))
        a[rng.random(shape) < 0.02] = 0.0
        a = a.astype(dtype)
    else:
        x = np.indices((n,) * 3).astype(float) * (2 * np.pi / n)
        base = sum(np.sin((i + 1) * x[i] + 0.3 * i) for i in range(3))
        a = base[..., None] * (1 + np.arange(ncomp)) if ncomp > 1 else base
        a = (a + 0.3 * rng.standard_normal(a.shape) + 2.0).astype(dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(a.tobytes())


def build():
    rng = np.random.default_rng(11)
    root = TMP / "data"
    s4 = root / "TNG50-3-Dark" / "snapdir_004"
    snapshot(s4 / "combined_004.hdf5")
    n = 24
    for sfx, nc, kind in (("a_den", 1, "density"), ("a_vel", 3, "smooth"), ("a_streams", 1, "streams"),
                          ("a_velDiv", 1, "smooth"), ("a_velVort", 3, "smooth"),
                          ("a_causticClass", 1, "class"), ("a_hidden_streams", 1, "streams"),
                          ("a_velDisp", 1, "smooth"), ("a_caustic", 1, "class")):
        grid(s4 / f"ps_output.{sfx}", n, nc, rng=rng, kind=kind)
    s99 = root / "TNG100-3" / "snapdir_099"
    snapshot(s99 / "combined_099.hdf5", box_kpc=75000.0, z=0.0)
    for sfx, nc, kind in (("den", 1, "density"), ("vel", 3, "smooth")):     # float64, odd size
        grid(s99 / f"output.{sfx}", 21, nc, dtype=np.float64, rng=rng, kind=kind)
    return root


ROOT = build()
OUTS = {Path(o.root).name + "@" + Path(o.root).parent.parent.name: o for _t, o in G.find_outputs(str(ROOT), [])}


def tool(reqs):
    pr = subprocess.run([str(LAMINA), "explore", "volume", "--root", str(ROOT)], input=json.dumps(reqs),
                        capture_output=True, text=True, timeout=900)
    assert pr.returncode == 0, pr.stderr[-800:]
    out = json.loads(pr.stdout)
    for o in out:
        assert not (isinstance(o, dict) and "error" in o), o
    return out


def cases():
    """(output, field, component, lo, hi, detail): whole box at its own cells and at uneven blocks, a window across
    a face (periodic), a small one."""
    out = []
    rng = random.Random(5)
    for key, o in OUTS.items():
        box_lo, box_hi = np.asarray(o.lo, float), np.asarray(o.lo + o.length, float)
        L = float(o.length[0])
        wins = [(box_lo, box_hi), (box_lo + 0.6 * L, box_lo + 1.25 * L), (box_lo + 0.1 * L, box_lo + 0.43 * L)]
        for nm in o.fields():
            if nm in o.derived_fields():
                continue
            comps = G.components(nm, o.ncomp(nm), o.dim)
            for comp in comps[:2] + (["norm"] if "norm" in comps else []):
                for lo, hi in wins:
                    for det in (128, 8, 7, 5):
                        if rng.random() < 0.5:
                            out.append((key, nm, comp, lo, hi, det))
    return out


def t_average():
    """The averaged window bit for bit (float32): plain, component, curl, fold flag, classes, mass-weighted dispersion."""
    cs = cases()
    reqs = [{"op": "average", "output": str(OUTS[k].root), "name": nm, "component": comp, "lo": enc(lo),
             "hi": enc(hi), "detail": d, "out": str(TMP / f"avg{i}.f32")} for i, (k, nm, comp, lo, hi, d) in enumerate(cs)]
    got = tool(reqs)
    bad, kinds, ulps = [], set(), 0
    for i, ((k, nm, comp, lo, hi, d), g) in enumerate(zip(cs, got)):
        w = VOL.average_window(OUTS[k], nm, comp, lo, hi, d)
        want = np.asarray(w["values"], dtype=np.float32)
        mine = np.fromfile(TMP / f"avg{i}.f32", dtype=np.float32).reshape(g["shape"])
        kinds.add(nm)
        if mine.shape != want.shape or not np.allclose(dec(g["lo"]), w["lo"], atol=1e-12) or \
                list(g["cells"]) != list(w["cells"]):
            bad.append((k, nm, comp, d, "shape", mine.shape, want.shape))
            continue
        same = (mine == want) | (np.isnan(mine) & np.isnan(want))
        if not same.all():
            # an ulp at most (float64 sums in another order), in few cells
            diff = np.abs(mine.view(np.int32).astype(np.int64) - want.view(np.int32).astype(np.int64))
            if diff.max() > 1 or (~same).mean() > 0.01:
                bad.append((k, nm, comp, d, "values", int(diff.max()), float((~same).mean())))
            ulps += int((~same).sum())
    assert not bad, f"{len(bad)} of {len(cs)} differ; first: {bad[:3]}"
    return f"{len(cs)} windows, fields {sorted(kinds)}, {ulps} cells an ulp apart"


def t_large_window():
    """A small window of a 4096^3 grid (275 GB, its unwritten parts holes), over the box's edge: its values, from its own
    lines alone (its whole planes would be 4.3 GB: a second or more of processor time)."""
    import resource
    n, m = 4096, 64
    root = ROOT / "Large-Dark" / "snapdir_000" / "ps_output"
    root.parent.mkdir(parents=True)
    root.with_name("ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 409.6] * 3, "redshift": 0.0, "periodic": True}))
    v = np.random.default_rng(2).random((m, m, m)).astype(np.float32) + 1
    at = [np.arange(a, a + m) % n for a in (1000, 4060, 4070)]
    with open(root.with_name("ps_output.a_den"), "wb") as f:
        f.truncate(4 * n ** 3)
        for i, x in enumerate(at[0]):
            for j, y in enumerate(at[1]):
                for part in (at[2] < m, at[2] >= m):
                    f.seek(4 * int((x * n + y) * n + at[2][part][0]))
                    f.write(v[i, j, part].tobytes())
    lo = [100.0, 406.0, 407.0]
    used = lambda: sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])                                     # noqa: E731
    try:
        t = used()
        g = tool([{"op": "average", "output": str(root), "name": "density", "component": "", "lo": lo, "hi": [x + 6.4 for x in lo], "detail": 32,
                   "out": str(TMP / "large.f32")}])[0]
        t = used() - t
    finally:
        root.with_name("ps_output.a_den").unlink()
    assert g["shape"] == [32, 32, 32] and g["cells"] == [m, m, m], g
    want = v.astype(float).reshape(32, 2, 32, 2, 32, 2).mean((1, 3, 5))
    np.testing.assert_allclose(np.fromfile(TMP / "large.f32", np.float32).reshape(want.shape), want, rtol=1e-6)
    assert t < 1.5, f"{t:.2f} s of processor time"                      # (in the cloud 0.7; all of its planes: 7)
    return f"{t:.2f} s"


def py_prep(k, nm, comp, lo, hi, d, log):
    return VOL.prepare(VOL.average_window(OUTS[k], nm, comp, lo, hi, d), log)


def t_levels():
    """levels, counts, range, coarse copy, slopes, percentiles, default range and visible fraction."""
    cs = [c for c in cases() if c[1] in ("density", "velocity", "velDiv")][:40]
    reqs, logs = [], []
    for i, (k, nm, comp, lo, hi, d) in enumerate(cs):
        log = nm == "density"
        sym = nm == "velDiv"
        logs.append((log, sym))
        reqs.append({"op": "prepare", "output": str(OUTS[k].root), "name": nm, "component": comp, "lo": enc(lo),
                     "hi": enc(hi), "detail": d, "log": log, "symmetric": sym, "out": str(TMP / f"q{i}.u8")})
    got = tool(reqs)
    bad, off = [], 0
    for i, ((k, nm, comp, lo, hi, d), (log, sym), g) in enumerate(zip(cs, logs, got)):
        p = py_prep(k, nm, comp, lo, hi, d, log)
        q = np.fromfile(TMP / f"q{i}.u8", dtype=np.uint8).reshape(p["shape"])
        if not np.allclose(dec(g["qrange"]), p["qrange"], rtol=1e-13, atol=1e-13):
            bad.append((k, nm, d, "qrange", g["qrange"], p["qrange"]))
            continue
        ne = q != p["fine"]["q"]
        off += int(ne.sum())
        if ne.mean() > 1e-3 or (np.abs(q.astype(int) - p["fine"]["q"].astype(int)).max() > 1):
            bad.append((k, nm, d, "levels", float(ne.mean())))
        if np.abs(np.array(g["counts"]) - p["counts"]).sum() > 2 * ne.sum():
            bad.append((k, nm, d, "counts"))
        if p["coarse"] is None:
            ok = g["coarse_shape"] is None
        else:
            qc = np.fromfile(str(TMP / f"q{i}.u8") + ".coarse", dtype=np.uint8).reshape(p["coarse"]["shape"])
            ok = (qc != p["coarse"]["stacks"][0]).mean() <= 1e-3
        if not ok:
            bad.append((k, nm, d, "coarse"))
        sl = VOL.level_slopes(dict(p, slopes=None, fine=dict(p["fine"], q=q)))
        gs = dec(g["slopes"])
        if not (np.array_equal(np.isnan(gs), np.isnan(sl)) and np.allclose(gs[~np.isnan(sl)], sl[~np.isnan(sl)],
                                                                         rtol=1e-6)):
            bad.append((k, nm, d, "slopes"))
        pc = dict(p, counts=np.array(g["counts"]))
        dr = VOL.default_range(pc, nm, sym)
        if not np.allclose(dec(g["default_range"]), dr, rtol=1e-12, atol=1e-12):
            bad.append((k, nm, d, "default_range", g["default_range"], dr))
        if abs(dec(g["visible"]) - VOL.visible_fraction(pc, dr[0], sym)) > 1e-12:
            bad.append((k, nm, d, "visible"))
        for pct, gv in zip((0.0, 10.0, 50.0, 70.0, 99.9, 100.0), g["percentiles"]):
            if abs(dec(gv) - VOL.percentile_level(pc["counts"], p["levels"], pct)) > 1e-12:
                bad.append((k, nm, d, "pct", pct))
    assert not bad, f"{len(bad)} differ; first: {bad[:4]}"
    return f"{len(cs)} cubes, {off} cells a level apart"


def t_transfer():
    """the transfer function (log and linear, symmetric, gamma, exponent, shells) and its clear run, uint16 exact."""
    rng = random.Random(9)
    reqs, want = [], []
    for _ in range(60):
        qlo, qhi = sorted([rng.uniform(-4, 3), rng.uniform(-4, 3)])
        levels = VOL.level_values((qlo, qhi + 0.1))
        lo, hi = sorted([rng.uniform(qlo, qhi), rng.uniform(qlo, qhi)])
        sym = rng.random() < 0.3
        cols = np.array([[rng.randrange(256) for _ in range(3)] for _ in range(256)], dtype=np.uint8)
        op, ex, gm = rng.uniform(0.003, 1), rng.uniform(0.2, 4), rng.choice([1.0, 1.6, 2.5])
        shells = None
        if rng.random() < 0.5:
            shells = tuple((rng.uniform(qlo, qhi), rng.randrange(256), rng.randrange(256), rng.randrange(256),
                            rng.uniform(0.01, 0.3), rng.uniform(0.01, 0.2)) for _ in range(rng.randint(1, 4)))
        lut = VOL.transfer(levels, lo, hi, op, ex, cols, sym, gm, shells)
        reqs.append({"op": "transfer", "levels": enc(levels), "lo": lo, "hi": hi, "opacity": op, "exponent": ex,
                     "colours": cols.tolist(), "symmetric": sym, "gamma": gm,
                     "shells": [list(s) for s in shells] if shells else None})
        want.append((VGL._lut_rgba16(lut), VGL.clear_levels(lut)))
    got = tool(reqs)
    bad = 0
    for g, (w, cl) in zip(got, want):
        a = np.array(g["lut"], dtype=np.int64)
        if np.abs(a - w.astype(np.int64)).max() > 1 or tuple(g["clear"]) != tuple(cl):
            bad += 1
    assert not bad, f"{bad} of {len(want)} tables differ"
    return f"{len(want)} tables"


def t_gpu_side():
    """basin flood, empty-space blocks, the half cube: from the same levels, exactly."""
    cs = [c for c in cases() if c[1] == "density" and c[5] in (128, 8)][:8]
    reqs = []
    for i, (k, nm, comp, lo, hi, d) in enumerate(cs):
        base = {"output": str(OUTS[k].root), "name": nm, "component": comp, "lo": enc(lo), "hi": enc(hi), "detail": d,
                "log": True}
        reqs.append(dict(base, op="prepare", out=str(TMP / f"g{i}.u8")))
        reqs.append(dict(base, op="occupancy", out=str(TMP / f"o{i}.u8")))
        reqs.append(dict(base, op="mip", out=str(TMP / f"m{i}.u8")))
        centre = 0.5 * (np.asarray(lo) + np.asarray(hi))
        reqs.append(dict(base, op="basin", centre=enc(centre), top=-0.2, out=str(TMP / f"b{i}.u8")))
    got = tool(reqs)
    bad, basins = [], 0
    for i, (k, nm, comp, lo, hi, d) in enumerate(cs):
        g = got[4 * i:4 * i + 4]
        p = py_prep(k, nm, comp, lo, hi, d, True)
        q = np.fromfile(TMP / f"g{i}.u8", dtype=np.uint8).reshape(p["shape"])
        prep = dict(p, fine=dict(p["fine"], q=q), levels=dec(g[0]["levels"]), qrange=tuple(dec(g[0]["qrange"])))
        rmx, rmn = VGL.occupancy_rows(q)
        occ = VGL.occupancy(rmx, rmn)
        mine = np.fromfile(TMP / f"o{i}.u8", dtype=np.uint8).reshape(occ.shape)
        if not np.array_equal(mine, occ):
            bad.append((k, d, "occupancy"))
        if min(q.shape) >= 2:
            half = VGL.mip_levels(q, prep["levels"], prep["qrange"], True)
            mh = np.fromfile(TMP / f"m{i}.u8", dtype=np.uint8).reshape(half.shape)
            if (mh != half).mean() > 1e-3:
                bad.append((k, d, "mip", float((mh != half).mean())))
        centre = 0.5 * (np.asarray(lo) + np.asarray(hi))
        b = VOL.basin(prep, centre, -0.2)
        if (b is None) != (g[3] is None):
            bad.append((k, d, "basin none", b is None, g[3]))
        elif b is not None:
            basins += 1
            mb = np.fromfile(TMP / f"b{i}.u8", dtype=np.uint8).reshape(b.shape).astype(bool)
            if not np.array_equal(mb, b):
                bad.append((k, d, "basin"))
    assert not bad, f"{len(bad)} differ; first: {bad[:4]}"
    return f"{len(cs)} cubes, {basins} basins"


def t_plan():
    """slice_plan (orthographic and perspective parts, orders, transforms, first slices) and part_ids."""
    rng = random.Random(4)
    reqs, want = [], []
    for _ in range(40):
        lo = np.array([rng.uniform(-10, 10) for _ in range(3)])
        hi = lo + np.array([rng.uniform(5, 50) for _ in range(3)])
        shape = tuple(rng.randint(3, 40) for _ in range(3))
        c = V.Camera(scale=1.0, yaw=rng.uniform(-180, 180), pitch=rng.uniform(-89, 89), width=rng.randint(100, 400),
                     height=rng.randint(100, 400), perspective=rng.random() < 0.6)
        c.bounds = (lo, hi)
        c.fit(lo, hi)
        if c.perspective and rng.random() < 0.5:
            for _ in range(rng.randint(1, 6)):
                c.zoom(2.0, rng.uniform(0, c.width), rng.uniform(0, c.height))
        cj = {"target": enc(c.target), "scale": c.scale, "yaw": c.yaw, "pitch": c.pitch, "width": c.width,
              "height": c.height, "perspective": c.perspective}
        reqs.append({"op": "plan", "cam": cj, "lo": enc(lo), "hi": enc(hi), "shape": list(shape), "ids": [37, 23]})
        want.append((VOL.slice_plan(c, lo, hi, shape), VOL.part_ids(VOL.slice_plan(c, lo, hi, shape), 37, 23),
                     VGL.geometry(c, lo, hi, shape)))
    got = tool(reqs)
    bad = []
    for g, (p, ids, geo) in zip(got, want):
        ok = g["axis"] == p["axis"] and abs(dec(g["exponent"]) - p["exponent"]) <= 1e-12 * abs(p["exponent"])
        ok = ok and len(g["parts"]) == len(p["parts"])
        for gp, wp in zip(g["parts"], p["parts"]):
            ok = ok and gp["axis"] == wp["axis"] and gp["sign"] == wp["sign"] and list(gp["order"]) == list(wp["order"])
            ok = ok and np.allclose(dec(gp["transforms"]), wp["transforms"], rtol=1e-9, atol=1e-9)
            ok = ok and list(gp["size"]) == list(wp["size"])
            ok = ok and ((gp["first"] is None) == (wp["first"] is None))
            if ok and wp["first"] is not None:
                ok = gp["first"][0] == wp["first"][0] and abs(dec(gp["first"][1]) - wp["first"][1]) < 1e-12
        if ids is None:
            ok = ok and g["ids"] == []
        else:
            ok = ok and np.array_equal(np.array(g["ids"]).reshape(ids.shape), ids)
        for kk in ("q0", "qx", "qy", "eye", "dir"):
            ok = ok and np.allclose(dec(g["geometry"][kk]), geo[kk], rtol=1e-10, atol=1e-10)
        if not ok:
            bad.append((g["axis"], p["axis"]))
    assert not bad, f"{len(bad)} of {len(want)} plans differ"
    return f"{len(want)} plans"


def t_edges():
    """block_edges = np.round(np.linspace(0, count, m + 1)) (half to even)."""
    reqs, want = [], []
    for count in (1, 2, 5, 7, 24, 33, 100, 1023, 1024, 4096):
        for m in (1, 2, 3, 5, 7, 8, 128, 160, 512, 1024, 5000):
            reqs.append({"op": "edges", "count": count, "m": m})
            want.append(VOL.block_edges(count, m).tolist())
    got = tool(reqs)
    bad = [(r, g, w) for r, g, w in zip(reqs, got, want) if g != w]
    assert not bad, f"{len(bad)} differ; first {bad[0]}"
    return f"{len(want)} edge sets"


def t_computed():
    """Choice 48: a field the run stored no grid of (the mean-field shear of a PS-DTFE output with a velocity) has a
    volume: at its own cells every plane = the map's plane of it (lamina explore slice), averaged down = the block
    means of those."""
    o = OUTS["ps_output@TNG50-3-Dark"]
    assert "shear" in o.derived_fields(), o.derived_fields()
    n = int(o.n)
    lo, hi = list(map(float, o.lo)), list(map(float, o.lo + o.length))
    comps = G.components("shear", o.ncomp("shear"), 3)
    done = 0
    for comp in comps[:2] + (["norm"] if "norm" in comps else []):
        reqs = [{"output": str(o.root), "name": "shear", "axis": 0, "index": i, "component": comp, "gradient": "mean"}
                for i in range(n)]
        pr = subprocess.run([str(LAMINA), "explore", "slice", "--root", str(ROOT)], input=json.dumps(reqs),
                            capture_output=True, text=True, timeout=600)
        assert pr.returncode == 0, pr.stderr[-800:]
        planes = json.loads(pr.stdout)
        want = np.stack([np.array(dec(p["values"]), float).reshape(n, n) for p in planes])
        scale = float(np.nanmax(np.abs(want)))
        for det, blocks in ((n, 1), (8, 3)):
            f = TMP / "computed.f32"
            meta = tool([{"op": "average", "output": str(o.root), "name": "shear", "component": comp, "lo": lo,
                          "hi": hi, "detail": det, "out": str(f)}])[0]
            got = np.fromfile(f, np.float32).reshape(meta["shape"])
            w = want.reshape(n // blocks, blocks, n // blocks, blocks, n // blocks, blocks).mean(axis=(1, 3, 5))
            err = float(np.max(np.abs(got - w))) / scale
            assert err < 2e-5, (comp, det, err)
            assert meta["keyed"], meta
            done += 1
    return f"{done} computed volumes of the shear = its map planes"


check("block edges", t_edges)
check("averaged windows (every rule) bit for bit", t_average)
check("a small window of a 4096^3 grid", t_large_window, windows="a file of 275 GB with holes, which it fills")
check("levels, counts, range, coarse copy, slopes, default range", t_levels)
check("transfer function and its clear run", t_transfer)
check("basin, empty-space blocks, half cube", t_gpu_side)
check("slice plan and part ids (QPainter fallback), GPU geometry", t_plan)

# ---------------------------------------------------------------------------------------------- the ray-march (46)
def smooth_colours():
    return [[i, int(0.6 * i + 40), 255 - i] for i in range(256)]


def march_levels():
    return [-math.inf] + [float(v) for v in np.linspace(0.0, 1.0, 255)]


def rays(geom, shape, cam, w, h):
    """Each picture pixel's ray as the shader makes it: origin, direction (cell units) and its span inside the cube."""
    q0, qx, qy = (np.array(dec(geom[k])) for k in ("q0", "qx", "qy"))
    xs = (np.arange(w) + 0.5) * cam["width"] / w
    ys = (np.arange(h) + 0.5) * cam["height"] / h
    Q = q0 + xs[None, :, None] * qx + ys[:, None, None] * qy
    if cam.get("perspective"):
        O = np.broadcast_to(np.array(dec(geom["eye"])), Q.shape)
        D = Q - O
        t0 = np.zeros(Q.shape[:2])
    else:
        O = Q
        D = np.broadcast_to(np.array(dec(geom["dir"])), Q.shape)
        t0 = np.full(Q.shape[:2], -np.inf)
    t1 = np.full(Q.shape[:2], np.inf)
    m = np.array(shape, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = -O / D, (m - O) / D
    t0 = np.maximum(t0, np.nanmax(np.minimum(u, v), axis=-1))
    t1 = np.minimum(t1, np.nanmin(np.maximum(u, v), axis=-1))
    return O, D, t0, t1


def march(q, lo, hi, cam, w, h, opacity=0.02, rng=(0.0, 1.0), **kw):
    qf = TMP / "march.q"
    np.ascontiguousarray(q, np.uint8).tofile(qf)
    out = TMP / "march.f32"
    meta = tool([{"op": "march", "q": str(qf), "shape": list(q.shape), "levels": enc(march_levels()),
                  "colours": smooth_colours(), "range": list(rng), "opacity": opacity, "lo": lo, "hi": hi, "cam": cam,
                  "width": w, "height": h, "out": str(out), **kw}])[0]
    return np.fromfile(out, np.float32).reshape(h, w, 4), meta


def ref_alpha(level, opacity=0.02):
    t = tool([{"op": "transfer", "levels": enc(march_levels()), "lo": 0.0, "hi": 1.0, "opacity": opacity,
               "exponent": 1.0, "colours": smooth_colours()}])[0]
    return t["lut"][level][3] / 65535.0


def t_march():
    """A uniform cube: each ray's opacity = 1 - (1 - a)^(its path / the reference thickness), to within one sample,
    orthographic and perspective (off-centre rays included), at two details of the same window, any box shape."""
    L, lo, hi = 180, [0.0, 0.0, 0.0], [40.0, 30.0, 20.0]
    a = ref_alpha(L)
    ref = max(hi) / 128
    done, worst = 0, 0.0
    for m in ((24, 18, 12), (48, 36, 24), (20, 30, 12)):
        q = np.full(m, L, np.uint8)
        cell = np.array(hi) / np.array(m)
        for persp in (False, True):
            for yaw, pitch in ((0.3, 0.2), (1.1, -0.5), (2.6, 0.9)):
                cam = {"target": [20.0, 15.0, 10.0], "scale": 6.0, "yaw": yaw, "pitch": pitch, "width": 320,
                       "height": 240, "perspective": persp}
                img, meta = march(q, lo, hi, cam, 160, 120)
                g = tool([{"op": "plan", "cam": cam, "lo": lo, "hi": hi, "shape": list(m)}])[0]["geometry"]
                O, D, t0, t1 = rays(g, m, cam, 160, 120)
                path = (t1 - t0) * np.linalg.norm(D * cell, axis=-1)
                inside = np.isfinite(path) & (t1 > t0) & (path > 3 * meta["step"])
                got = np.log1p(-np.minimum(img[..., 3][inside], 1 - 1e-7)) / math.log1p(-a)
                want = path[inside] / ref
                err = np.abs(got - want)
                k = dec(meta["k"])
                assert np.all(err <= k * 1.001 + 2e-3 * want), (m, persp, yaw, float(err.max()), float(k))
                worst = max(worst, float(np.max(err / k)))
                done += int(inside.sum())
    return f"{done} rays; largest error {worst:.2f} of a sample"


def t_surfaces():
    """Contour shells as surfaces (choice 49): a radial field's shells are spheres; a ray through one crosses it twice
    (alpha 1 - (1 - a)^2), one past it never; two shells nested; in a region (choice 50) only the crossings inside its
    blocks count."""
    m, R0 = 48, 30.0
    i = np.indices((m, m, m)).astype(float) + 0.5
    r = np.sqrt(((i - m / 2) ** 2).sum(0))
    q = np.clip(np.round(1 + 254 * r / R0), 1, 255).astype(np.uint8)
    lev = lambda rad: 1 + 254 * rad / R0                          # noqa: E731  (a radius as a level position)
    a = 0.4
    lo, hi = [0.0, 0.0, 0.0], [float(m)] * 3
    nb, f = 6, 8
    half = [1 if bx < 3 else 0 for bx in range(nb) for _ in range(nb) for _ in range(nb)]
    checked, worst_r = 0, 0.0
    for yaw, pitch, persp in ((0.4, 0.3, False), (2.1, -0.6, False), (0.9, 0.5, True)):
        cam = {"target": [24.0, 24.0, 24.0], "scale": 4.0, "yaw": yaw, "pitch": pitch, "width": 240, "height": 240,
               "perspective": persp}
        g = tool([{"op": "plan", "cam": cam, "lo": lo, "hi": hi, "shape": [m] * 3}])[0]["geometry"]
        O, D, t0, t1 = rays(g, [m] * 3, cam, 120, 120)
        for radii, region in (((12.0,), None), ((8.0, 12.0), None), ((12.0,), half)):
            kw = {"surfaces": [{"level": lev(rad), "rgb": [0.5, 0.7, 1.0], "alpha": a} for rad in radii]}
            if region:
                kw["region"] = {"blocks": region, "nb": [nb] * 3, "f": f}
            img, _ = march(q, lo, hi, cam, 120, 120, opacity=0.0, rng=(2.0, 3.0), **kw)
            alpha = img[..., 3]
            # the ray's points at distance 'rad' from the centre: t = tc +- sqrt(rad^2 - d^2)
            c = np.full(3, m / 2)
            Dn = D / np.linalg.norm(D, axis=-1, keepdims=True)
            tc = ((c - O) * Dn).sum(-1)
            d = np.linalg.norm(O + tc[..., None] * Dn - c, axis=-1)
            count = np.zeros(alpha.shape)
            unsure = np.zeros(alpha.shape, bool)
            for rad in radii:
                unsure |= np.abs(d - rad) < 1.0
                h = np.sqrt(np.maximum(rad ** 2 - d ** 2, 0.0))
                for sgn in (-1, 1):
                    P = O + (tc + sgn * h)[..., None] * Dn
                    hit = d < rad
                    if persp:
                        hit &= (tc + sgn * h) > 0
                    if region:
                        unsure |= hit & (np.abs(P[..., 0] - nb / 2 * f) < 1.0)
                        hit &= P[..., 0] < nb / 2 * f
                    count += hit
            want = 1 - (1 - a) ** count
            ok = ~unsure
            err = np.abs(alpha - want)[ok]
            assert err.max() < 2e-3, (yaw, pitch, persp, radii, bool(region), float(err.max()), int((err > 2e-3).sum()))
            checked += int(ok.sum())
            worst_r = max(worst_r, float(err.max()))
    return f"{checked} rays: crossings exact (alpha within {worst_r:.1e})"


def t_march_missing():
    """Cells without a value (level 0) give no colour: the colours stay the level's own next to them, the opacity
    fades over the cell between."""
    L = 200
    m = (32, 32, 32)
    q = np.full(m, L, np.uint8)
    x = np.indices(m)
    q[(x[0] + x[1]) % 7 == 0] = 0
    q[:, :, :10] = 0
    cam = {"target": [16.0, 16.0, 16.0], "scale": 8.0, "yaw": 0.7, "pitch": 0.3, "width": 320, "height": 240}
    img, meta = march(q, [0.0, 0.0, 0.0], [32.0, 32.0, 32.0], cam, 160, 120, opacity=0.2)
    assert meta["masked"], meta
    seen = img[..., 3] > 1e-3
    colour = np.array(smooth_colours()[int(round(march_levels()[L] * 255))]) / 255.0
    straight = img[..., :3][seen] / img[..., 3][seen][:, None]
    assert np.allclose(straight, colour, atol=2e-4), np.abs(straight - colour).max()
    return f"{int(seen.sum())} pixels, all the level's colour"


def t_gpu():
    """The GPU's ray-march = raymarch_cpu's picture (8-bit read-back; the GPU's trilinear weights are rounded and a
    few rays get a sample more or less at a face):
    plain, shaded, jittered, perspective, cells without a value, transparent blocks skipped, the half cube."""
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    m = 72
    x = np.indices((m, m, m)).astype(float)
    r = np.sqrt(((x - m / 2) ** 2).sum(0))
    f = np.exp(-(r / (m / 4)) ** 2) + 0.3 * np.sin(x[0] / 5) * np.cos(x[2] / 7)
    q = np.clip(1 + np.round((f - f.min()) / (f.max() - f.min()) * 254), 1, 255).astype(np.uint8)
    masked = q.copy()
    masked[r > m / 2.2] = 0
    clear = q.copy()
    clear[x[0] < 30] = 1
    cam = {"target": [25.0, 25.0, 25.0], "scale": 6.0, "yaw": 0.6, "pitch": 0.4, "width": 320, "height": 240}
    views = [{"cam": cam, "width": 320, "height": 240},
             {"cam": dict(cam, perspective=True), "width": 320, "height": 240},
             {"cam": cam, "width": 320, "height": 240, "shade": True},
             {"cam": dict(cam, yaw=2.2, pitch=-0.7), "width": 320, "height": 240, "jitter": True},
             {"cam": cam, "width": 160, "height": 120, "half": True}]
    views = [dict(v, strips=True) for v in views]            # (as the settled picture of a view that may move again)
    cubes = []
    for name, cube, rng in (("plain", q, (0.2, 1.0)), ("masked", masked, (0.2, 1.0)), ("clear", clear, (0.3, 1.0))):
        cube.tofile(TMP / f"{name}.q")
        cubes.append({"q": str(TMP / f"{name}.q"), "shape": [m] * 3, "levels": enc(march_levels()), "range": list(rng),
                      "opacity": 0.3, "colours": smooth_colours(), "lo": [0, 0, 0], "hi": [50, 50, 50],
                      "views": views if name == "plain" else views[:2]})
    # contour shells as surfaces (49) in a region (50): the same crossings, bisection and lighting on both
    reg = [1 if bx < 5 else 0 for bx in range(9) for _ in range(9) for _ in range(9)]
    cubes.append(dict(cubes[0], range=[0.6, 1.0], views=[views[0], views[1], views[4]],
                      surfaces=[{"level": 60.5, "rgb": [0.8, 0.88, 1.0], "alpha": 0.3},
                                {"level": 110.25, "rgb": [0.25, 0.55, 1.0], "alpha": 0.5}],
                      region={"blocks": reg, "nb": [9, 9, 9], "f": 8}))
    req = TMP / "volume_check.json"
    req.write_text(json.dumps({"cubes": cubes}))
    env = gpu_env()
    if env is None:
        raise Skip("no DISPLAY and no Xvfb: Vulkan needs a window system here")
    pr = subprocess.run([str(APP), "--volume-check", str(req)], capture_output=True, text=True, timeout=600, env={**os.environ, **env})
    assert pr.returncode == 0, pr.stderr[-800:]
    out = json.loads(pr.stdout.strip().splitlines()[-1])
    if not out.get("gpu"):
        raise Skip(f"no GPU here: {out.get('why')}")
    n = 0
    for ci, c in enumerate(out["cubes"]):
        assert "error" not in c, c
        for v in c["views"]:
            # a ray's first or last sample may fall on either side of a face (float division differs): one sample
            # more or less in a few pixels
            if ci < 3:
                assert v["mean"] < 0.6 and v["over2"] < 0.02 and v["over24"] < 5e-4, v
            else:   # surfaces: the GPU takes each level from its 8 cells as the CPU does (no 8-bit filter weights)
                assert v["mean"] < 0.3 and v["over2"] < 2e-3 and v["over24"] < 1e-4, v
            assert abs(v["gpu_alpha"] - v["cpu_alpha"]) < 3e-3, v
            assert v["strips_same"], v
            n += 1
    half = out["cubes"][0]["views"][4]
    assert half["shape"] == [36, 36, 36], half
    assert out["cubes"][1]["views"][0]["masked"] and out["cubes"][2]["views"][0]["clear"][1] > 1, out
    worst = max(v["mean"] for c in out["cubes"] for v in c["views"])
    return f"{out['gpu']} ({out['device']}): {n} pictures, mean difference <= {worst:.2f} of 255"


check("a computed field's volume (48)", t_computed)
check("ray-march: each ray's opacity from its own path", t_march)
check("ray-march: cells without a value", t_march_missing)
check("ray-march: contour shells as surfaces (49), in a region (50)", t_surfaces)
check("ray-march on the GPU = the CPU's reference", t_gpu)
raise SystemExit(summary())
