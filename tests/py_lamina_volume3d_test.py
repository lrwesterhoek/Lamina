"""The 3D view's volume data ('lamina explore volume', src/analysis/explore/volume3d.cc): the window's cells averaged down = the plain
sums numpy makes of the grid (means, components, the curl, the exact fold flag, the dispersion over the block's mass; whole box,
periodic windows across a face, uneven blocks); the levels, their counts and range, the coarse copy, level slopes and
percentiles, the default range, the transfer function with contour shells, the basin flood, the GPU's empty-space blocks and
half cube, and the slice plan of the QPainter fallback: their definitions where one is a line of numpy, all of it as stored.
Then the ray-march: the CPU's reference (raymarch_cpu) gives every ray the opacity of its own path through the cube,
at any detail, angle and perspective, and keeps cells without a value out of the colours; the GPU's picture (lamina-app
--volume-check: Metal on macOS, Vulkan here under Xvfb) matches the reference.
Usage:  python3 tests/py_lamina_volume3d_test.py      (exit 0 = pass; needs ./lamina, ./lamina-app for the GPU)"""
import json
import math
import os
import random
import subprocess
from pathlib import Path

import numpy as np

import _explore_runs
from _answers import Answers, checks, digest
from _harness import REPO, Skip, check, gpu_env, setup, summary

TMP = Path(setup("lamina_volume3d_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
answers = Answers("py_lamina_volume3d_test", TMP, packed=True)

from dtfelib import io  # noqa: E402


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
OUTS = {Path(root).name + "@" + Path(root).parent.parent.name: o for root, o in _explore_runs.runs(LAMINA, ROOT).items()}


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
        box_lo, box_hi = np.asarray(o.lo, float), np.asarray(o.lo, float) + o.length
        L = float(o.length[0])
        wins = [(box_lo, box_hi), (box_lo + 0.6 * L, box_lo + 1.25 * L), (box_lo + 0.1 * L, box_lo + 0.43 * L)]
        for nm in o.fields:
            if nm not in o.files:
                continue                     # (a field no grid of which is stored: t_computed)
            comps = o.per_field[nm]["components"]
            for comp in comps[:2] + (["norm"] if "norm" in comps else []):
                for lo, hi in wins:
                    for det in (128, 8, 7, 5):
                        if rng.random() < 0.5:
                            out.append((key, nm, comp, lo, hi, det))
    return out


def block_edges(count, m):
    """m + 1 edges cutting 'count' cells into m blocks as equal as whole cells allow"""
    return np.round(np.linspace(0, count, min(m, count) + 1)).astype(int)


def window(o, lo, hi, detail):
    """The window's cells per axis (periodic) and the edges of its blocks"""
    cell = np.asarray(o.length, float) / o.n
    i0 = np.floor((np.asarray(lo) - o.lo) / cell + 1e-9).astype(int)
    i1 = np.minimum(np.ceil((np.asarray(hi) - o.lo) / cell - 1e-9).astype(int), i0 + o.n)
    return [np.arange(a, b) % o.n for a, b in zip(i0, i1)], [block_edges(b - a, detail) for a, b in zip(i0, i1)]


def block_sums(a, edges):
    for axis, e in enumerate(edges):
        a = np.add.reduceat(a, e[:-1], axis=axis)
    return a


def averaged(o, name, comp, lo, hi, detail):
    """The window's block means as float64 sums give them: a scalar, a component or the length of a vector, the vorticity as the
    curl it is half of, the fold flag exactly, the dispersion over the mass with the spread of the block's velocities."""
    cells, edges = window(o, lo, hi, detail)
    get = lambda nm: np.asarray(o.grid(nm)).astype(float)[np.ix_(*cells)]                                       # noqa: E731
    size = block_sums(np.ones([len(c) for c in cells]), edges)
    if name == "caustic" and "streams" in o.files:
        fold = io.caustic_is_fold(o.grid("caustic_class"), streams=o.grid("streams"), hidden=o.grid("hidden_streams"))
        return block_sums(fold[np.ix_(*cells)].astype(float), edges) / size
    a = get(name)
    if name == "dispersion" and size.size < a.size:
        rho, v = get("density"), get("velocity")
        mass = block_sums(rho, edges)
        for c in range(3):
            mean = block_sums(rho * v[..., c], edges) / np.where(mass > 0, mass, 1)
            for axis, e in enumerate(edges):
                mean = np.repeat(mean, np.diff(e), axis=axis)
            a = a + (v[..., c] - mean) ** 2
        mean = np.maximum(block_sums(rho * a, edges) / np.where(mass > 0, mass, 1), 0)
        return np.where(mass > 0, mean, block_sums(get(name), edges) / size) * o.factor(name)
    if name == "vorticity":                                 # (stored as W_xy, W_xz, W_yz, half of -w_z, w_y, -w_x)
        a = 2 * np.stack([-a[..., 2], a[..., 1], -a[..., 0]], -1)
    if a.ndim == 4:
        a = a[..., "xyz".index(comp)] if comp in ("x", "y", "z") else np.sqrt((a * a).sum(axis=-1))
    return block_sums(a, edges) / size * o.factor(name)


def t_average():
    """The averaged window (float32): plain, component, curl, fold flag, classes, mass-weighted dispersion."""
    cs = cases()
    got = tool([{"op": "average", "output": str(OUTS[k].root), "name": nm, "component": comp, "lo": enc(lo),
                 "hi": enc(hi), "detail": d, "out": str(TMP / f"avg{i}.f32")} for i, (k, nm, comp, lo, hi, d) in enumerate(cs)])
    kinds = {}
    for i, ((k, nm, comp, lo, hi, d), g) in enumerate(zip(cs, got)):
        o = OUTS[k]
        want = averaged(o, nm, comp, lo, hi, d)
        mine = np.fromfile(TMP / f"avg{i}.f32", dtype=np.float32).reshape(g["shape"])
        cells, _ = window(o, lo, hi, d)
        assert g["cells"] == [len(c) for c in cells] and mine.shape == want.shape, (k, nm, comp, d, g, want.shape)
        at = np.asarray(o.lo) + np.floor((np.asarray(lo) - o.lo) / o.length * o.n + 1e-9) * o.length / o.n
        assert np.allclose(dec(g["lo"]), at, atol=1e-9) and np.allclose(dec(g["hi"]) - at, np.array(g["cells"]) * o.length / o.n, atol=1e-9), g
        off = np.abs(mine - want) / max(1e-30, np.abs(want).max())
        assert np.array_equal(np.isnan(mine), np.isnan(want)) and np.nanmax(off) < 2e-7, (k, nm, comp, lo, hi, d, float(np.nanmax(off)))
        kinds.setdefault(f"{k} {nm} {comp}", {})[f"{i}: {d} cells a side"] = checks(mine)
    for name, of in kinds.items():
        answers.hold(f"average: {name}", of, 1e-6)
    return f"{len(cs)} windows, fields {sorted({c[1] for c in cs})}"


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


def t_levels():
    """levels, counts, range, coarse copy, slopes, percentiles, default range and visible fraction."""
    cs = [c for c in cases() if c[1] in ("density", "velocity", "velDiv", "divergence")][:40]
    reqs = [{"op": "prepare", "output": str(OUTS[k].root), "name": nm, "component": comp, "lo": enc(lo), "hi": enc(hi), "detail": d,
             "log": nm == "density", "symmetric": nm == "divergence", "out": str(TMP / f"q{i}.u8")} for i, (k, nm, comp, lo, hi, d) in enumerate(cs)]
    got = tool(reqs)
    means = tool([dict(r, op="average", out=r["out"] + ".mean") for r in reqs])
    for i, ((k, nm, comp, lo, hi, d), r, g, m) in enumerate(zip(cs, reqs, got, means)):
        what = f"{i}: {k} {nm} {comp}, {d} cells a side"
        mean = np.fromfile(r["out"] + ".mean", dtype=np.float32).astype(float)
        q = np.fromfile(r["out"], dtype=np.uint8)
        qlo, qhi = dec(g["qrange"])
        some = mean > 0 if r["log"] else np.isfinite(mean)
        v = np.log10(mean[some]) if r["log"] else mean[some]
        assert np.isclose(qlo, v.min(), rtol=1e-6) and np.isclose(qhi, v.max(), rtol=1e-6), (what, qlo, qhi, v.min(), v.max())
        step = (qhi - qlo) / 254                                    # level 1 the least, 255 the greatest: the nearest one
        assert np.abs(q[some] - 1 - (v - qlo) / step).max() <= 0.501 and np.all(q[~some] <= 1), (what, "level")
        counts, levels = np.array(g["counts"]), qlo + (np.arange(256) - 1) * step
        assert np.array_equal(counts, np.bincount(q, minlength=256)), (what, "counts")
        q = q.reshape(m["shape"]).astype(float)
        if min(q.shape) >= 3:                                       # the mean |gradient| of the cells of each level
            mid = q[1:-1, 1:-1, 1:-1].astype(int).ravel()
            steep = 0.5 * np.sqrt(sum((np.roll(q, -1, a) - np.roll(q, 1, a))[1:-1, 1:-1, 1:-1] ** 2 for a in range(3))).ravel()
            slopes = np.bincount(mid, steep, 256)[1:] / np.where((n := np.bincount(mid, minlength=256)[1:]) > 0, n, math.nan) * step
            assert np.allclose(dec(g["slopes"])[1:], slopes, rtol=1e-6, equal_nan=True), (what, "slopes", dec(g["slopes"]), slopes)
        at = lambda pct: float(levels[1 + np.searchsorted(np.cumsum(counts[1:]), pct / 100 * counts[1:].sum())])  # noqa: E731
        assert np.allclose(dec(g["percentiles"]), [at(p) for p in (0, 10, 50, 70, 99.9, 100)], atol=1e-9), (what, g["percentiles"])
        first = 0.0 if r["log"] and at(99.9) > 0 else at(70)        # a density from the mean on, another field from its 70th percentile
        want = [0.3 * max(-qlo, qhi), 0.9 * max(-qlo, qhi)] if r["symmetric"] else [first, at(99.9) if at(99.9) > first else levels[-1]]
        assert np.allclose(dec(g["default_range"]), want, atol=1e-9), (what, g["default_range"], want)
        seen = counts[1:][(np.abs(levels[1:]) if r["symmetric"] else levels[1:]) >= dec(g["default_range"])[0] - 1e-9].sum() / counts[1:].sum()
        assert abs(dec(g["visible"]) - seen) < 1e-9, what
        coarse = None if g["coarse_shape"] is None else np.fromfile(r["out"] + ".coarse", dtype=np.uint8).reshape(g["coarse_shape"]).astype(float)
        answers.hold(f"levels {what}", {"range": dec(g["qrange"]), "levels": checks(q), "slopes": dec(g["slopes"]),
                                        "coarse": None if coarse is None else checks(coarse)}, 1e-6)
    return f"{len(cs)} cubes"


def t_transfer():
    """the transfer function (log and linear, symmetric, gamma, exponent, shells) and its clear run."""
    rng = random.Random(9)
    reqs = []
    for _ in range(60):
        qlo, qhi = sorted([rng.uniform(-4, 3), rng.uniform(-4, 3)])
        levels = qlo + (np.arange(256) - 1) / 254 * (qhi + 0.1 - qlo)
        levels[0] = -math.inf
        lo, hi = sorted([rng.uniform(qlo, qhi), rng.uniform(qlo, qhi)])
        sym = rng.random() < 0.3
        cols = [[rng.randrange(256) for _ in range(3)] for _ in range(256)]
        op, ex, gm = rng.uniform(0.003, 1), rng.uniform(0.2, 4), rng.choice([1.0, 1.6, 2.5])
        shells = None
        if rng.random() < 0.5:
            shells = [[rng.uniform(qlo, qhi), rng.randrange(256), rng.randrange(256), rng.randrange(256),
                       rng.uniform(0.01, 0.3), rng.uniform(0.01, 0.2)] for _ in range(rng.randint(1, 4))]
        reqs.append({"op": "transfer", "levels": enc(levels), "lo": lo, "hi": hi, "opacity": op, "exponent": ex,
                     "colours": cols, "symmetric": sym, "gamma": gm, "shells": shells})
    for i, (r, g) in enumerate(zip(reqs, tool(reqs))):
        lut = np.array(g["lut"])
        no, runs, start = lut[:, 3] == 0, [], None
        for j in range(1, 257):                                     # the longest run of levels without a colour, the first of equals
            if j < 256 and no[j]:
                start = j if start is None else start
            elif start is not None:
                runs.append((start, j - 1))
                start = None
        assert tuple(g["clear"]) == max(runs, key=lambda x: (x[1] - x[0], -x[0]), default=(256, 256)), (i, g["clear"], runs)
        if not r["shells"] and not r["symmetric"]:                  # a sample's opacity: none below the range, all of it above
            assert np.all(no[1:][np.array(r["levels"][1:]) < r["lo"]]) and abs(lut[-1, 3] - 65535 * (1 - (1 - r["opacity"]) ** r["exponent"])) <= 1, (i, lut[-1])
        answers.hold(f"transfer {i}", {"clear": g["clear"], "table": checks(lut)}, 1e-7)
    return f"{len(reqs)} tables"


def t_gpu_side():
    """basin flood, empty-space blocks, the half cube, from the same levels."""
    cs = [c for c in cases() if c[1] == "density" and c[5] in (128, 8)][:8]
    reqs = []
    for i, (k, nm, comp, lo, hi, d) in enumerate(cs):
        base = {"output": str(OUTS[k].root), "name": nm, "component": comp, "lo": enc(lo), "hi": enc(hi), "detail": d, "log": True}
        for op, more in (("average", {}), ("prepare", {}), ("occupancy", {}), ("mip", {}), ("basin", {"centre": enc(0.5 * (lo + hi)), "top": -0.2})):
            reqs.append(dict(base, op=op, out=str(TMP / f"{op}{i}.u8"), **more))
    got = tool(reqs)
    read = lambda op, i, shape: np.fromfile(TMP / f"{op}{i}.u8", dtype=np.uint8).reshape(shape)                  # noqa: E731
    basins = 0
    for i, (k, nm, comp, lo, hi, d) in enumerate(cs):
        mean, prep, _, halved, flood = got[5 * i:5 * i + 5]
        q, B = read("prepare", i, mean["shape"]), 4
        nb = [-(-m // B) for m in q.shape]
        occ = read("occupancy", i, (*nb, 2))
        for b in np.ndindex(*nb):           # a block's greatest and least level, a cell past it on every side; 0 has no value
            part = q[tuple(slice(max(0, x * B - 1), (x + 1) * B + 1) for x in b)]
            assert occ[b][0] == part.max() and occ[b][1] == min(part[part > 0], default=0), (k, d, b, occ[b])
        qlo, qhi = dec(prep["qrange"])
        value = np.where(q > 0, 10 ** (qlo + (q.astype(float) - 1) / 254 * (qhi - qlo)), math.nan)
        stored = {"mip": None, "basin": None}
        if min(q.shape) >= 2:
            half = read("mip", i, halved)
            stored["mip"] = checks(half.astype(float))
            edges = [block_edges(m, (m + 1) // 2) for m in q.shape]          # 2^3 cells: the mean of their values
            near = 1 + (np.log10(block_sums(value, edges) / block_sums(np.ones(q.shape), edges)) - qlo) / (qhi - qlo) * 254
            assert half.shape == near.shape and np.all(half[np.isnan(near)] == 0), (k, d, "half cube")
            assert np.abs(half - near)[np.isfinite(near)].max(initial=0) < 0.501, (k, d, "half cube")
        if flood is not None:
            basins += 1
            inside = read("basin", i, q.shape).astype(bool)
            assert inside.any() and np.log10(value[inside]).max() < -0.2, (k, d, "basin")
            stored["basin"] = checks(inside)
        answers.hold(f"levels of {i}: {k}, {d} cells a side", stored, 1e-6)
    assert basins, "no basin among them"
    return f"{len(cs)} cubes, {basins} basins"


def t_plan():
    """slice_plan (orthographic and perspective parts, orders, transforms, first slices) and part_ids."""
    rng = random.Random(4)
    plans, moves = [], []
    for _ in range(40):
        lo = np.array([rng.uniform(-10, 10) for _ in range(3)])
        hi = lo + np.array([rng.uniform(5, 50) for _ in range(3)])
        shape = [rng.randint(3, 40) for _ in range(3)]
        c = {"target": [0, 0, 0], "scale": 1.0, "yaw": rng.uniform(-180, 180), "pitch": rng.uniform(-89, 89), "width": rng.randint(100, 400),
             "height": rng.randint(100, 400), "perspective": rng.random() < 0.6, "bounds": [enc(lo), enc(hi)]}
        steps = [{"do": "fit", "lo": enc(lo), "hi": enc(hi)}]
        if c["perspective"] and rng.random() < 0.5:
            steps += [{"do": "zoom", "factor": 2.0, "x": rng.uniform(0, c["width"]), "y": rng.uniform(0, c["height"])} for _ in range(rng.randint(1, 6))]
        moves.append({"op": "moves", "cam": c, "steps": steps})
        plans.append({"op": "plan", "cam": c, "lo": enc(lo), "hi": enc(hi), "shape": shape, "ids": [37, 23]})
    p = subprocess.run([str(LAMINA), "explore", "view3d"], input=json.dumps(moves), capture_output=True, text=True, timeout=60)
    for r, g in zip(plans, json.loads(p.stdout)):               # (the camera's own moves: py_lamina_view3d_test.py)
        r["cam"] = {k: v for k, v in dict(r["cam"], **g[-1]).items() if k != "bounds"}
    for i, (r, g) in enumerate(zip(plans, tool(plans))):
        for part in g["parts"]:
            step = np.diff(part["order"])                       # its slices back to front: up the axis, or down it
            assert np.all(step == 1) or np.all(step == -1), (i, part["order"])
        geo = g["geometry"]
        if r["cam"]["perspective"]:                             # a pixel's part: the axis its ray crosses most cells along, up or down it
            y, x = np.mgrid[0:23, 0:37] + 0.5
            D = np.array(dec(geo["q0"]))[:, None, None] - dec(geo["eye"])[:, None, None] + x * r["cam"]["width"] / 37 * \
                dec(geo["qx"])[:, None, None] + y * r["cam"]["height"] / 23 * dec(geo["qy"])[:, None, None]
            axis = np.abs(D).argmax(axis=0)
            assert np.array_equal(np.reshape(g["ids"], (23, 37)), 2 * axis + (np.take_along_axis(D, axis[None], 0)[0] < 0)), i
        else:
            assert g["ids"] == [], i
        first = [[-1, -1] if p["first"] is None else p["first"] for p in g["parts"]]
        answers.hold(f"plan {i}", {"axis": g["axis"], "exponent": g["exponent"], "ids": checks(g["ids"]) if g["ids"] else [],
                                   "geometry": digest([dec(geo[k]) for k in ("q0", "qx", "qy", "eye", "dir")]),
                                   "parts": [[p["axis"], p["sign"], p["order"][0], p["size"], f, digest(dec(p["transforms"]))]
                                             for p, f in zip(g["parts"], first)]}, 1e-8)
    return f"{len(plans)} plans"


def t_edges():
    """block_edges = np.round(np.linspace(0, count, m + 1)) (half to even)."""
    reqs = [{"op": "edges", "count": count, "m": m} for count in (1, 2, 5, 7, 24, 33, 100, 1023, 1024, 4096)
            for m in (1, 2, 3, 5, 7, 8, 128, 160, 512, 1024, 5000)]
    for r, g in zip(reqs, tool(reqs)):
        assert g == block_edges(r["count"], r["m"]).tolist(), (r, g)
    return f"{len(reqs)} edge sets"


def t_computed():
    """a field the run stored no grid of (the mean-field shear of a PS-DTFE output with a velocity) has a
    volume: at its own cells every plane = the map's plane of it (lamina explore slice), averaged down = the block
    means of those."""
    o = OUTS["ps_output@TNG50-3-Dark"]
    assert "shear" in o.fields and "shear" not in o.files, o.fields
    n = int(o.n)
    lo, hi = list(map(float, o.lo)), list(map(float, np.asarray(o.lo) + o.length))
    comps = o.per_field["shear"]["components"]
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
answers.check("averaged windows (every rule) = the plain block sums", t_average)
check("a small window of a 4096^3 grid", t_large_window, windows="a file of 275 GB with holes, which it fills")
answers.check("levels, counts, range, coarse copy, slopes, default range", t_levels)
answers.check("transfer function and its clear run", t_transfer)
answers.check("basin, empty-space blocks, half cube", t_gpu_side)
answers.check("slice plan and part ids (QPainter fallback), GPU geometry", t_plan)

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
    """Contour shells as surfaces: a radial field's shells are spheres; a ray through one crosses it twice
    (alpha 1 - (1 - a)^2), one past it never; two shells nested; in a region only the crossings inside its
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
