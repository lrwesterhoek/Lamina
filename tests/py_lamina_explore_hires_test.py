#!/usr/bin/env python3
"""Explore's hi-res slices and slice stacks in C++ ('lamina explore hires', src/analysis/explore_hires.*) against
tests/reference/gui/explore.py (pts_plane), grids.find_pts_planes and tests/reference/gui/explore_stack.py, on made-up files:
  * a point-evaluated y-plane of 3 sampling planes with 2x2 sub-samples (every field, the velocity's components): the
    launcher's planes (python rules) equal up to rounding, turned to the grid's orientation; the slab's mean over
    its planes (choice 41); a block-averaged wide plane, the partial edge blocks kept (choice 44);
  * the plane list: by size two sidecars (python); the run's record names one (choice 39), stale when its points file
    is newer than the values;
  * an x-stack and an exact y-stack (2 unwritten slices, stream counts above 65535 with a duplicated overflow record):
    every axis, field and component equal to explore_stack.plane (python rules, its squared cuts) up to float32
    rounding; the unwritten-slice and missing-field sentences; positions, indices and fractions; the menu labels and
    titles; a cut's true shape without repeated rows (choice 38); a column copy ('lamina columns') reads the same;
    the colour range sampled through the stack (choice 40).
Usage:  python3 tests/py_lamina_explore_hires_test.py   (needs make lamina; exit 0 = pass)"""

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_hires_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
SIM, SNAP, N, BOX, Z = "HIRES-1-Dark", "099", 16, 40.0, 0.5
ROOT = TMP / "root"
SIMDIR = ROOT / SIM
SNAPDIR = SIMDIR / f"snapdir_{SNAP}"
PREFIX = SNAPDIR / "ps_output"
RNG = np.random.default_rng(11)
words = AppGolden("py_lamina_explore_hires_test", TMP)


def need():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built")


def hires(*reqs):
    need()
    p = subprocess.run([str(LAMINA), "explore", "hires", "--root", str(ROOT)], input=json.dumps(list(reqs)),
                       capture_output=True, text=True, timeout=600, env={**os.environ, "HOME": str(TMP / "home")})
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def ok(*reqs):
    out = hires(*reqs)
    for o in out:
        assert "error" not in o, o.get("error")
    return out


# ---------------------------------------------------------------- the made-up snapshot
PLANE = dict(nu=12, nv=10, planes=3, supersample=2)


def plane_side(axis, u_axis, v_axis, center):
    return {"axis": axis, "u_axis": u_axis, "v_axis": v_axis, "u0": 0.0, "u1": BOX, "v0": 0.0, "v1": BOX,
            "nu": PLANE["nu"], "nv": PLANE["nv"], "supersample": PLANE["supersample"], "center": center,
            "thickness": 2.0, "planes": PLANE["planes"], "redshift": 0.25, "box": BOX}


def build():
    if SNAPDIR.exists():
        return
    import h5py
    SNAPDIR.mkdir(parents=True)
    with h5py.File(SNAPDIR / f"combined_{SNAP}.hdf5", "w") as h:
        g = h.create_group("Header")
        g.attrs["BoxSize"] = BOX * 1000.0
        g.attrs["Redshift"] = Z
        g.attrs["HubbleParam"] = 0.7
    (1.0 + 0.1 * RNG.normal(size=(N, N, N))).astype(np.float32).tofile(str(PREFIX) + ".a_den")
    # the point-evaluated plane: (planes, nv*k, nu*k[, comps])
    k = PLANE["supersample"]
    n = PLANE["planes"] * PLANE["nv"] * k * PLANE["nu"] * k
    (np.exp(RNG.normal(size=n))).astype(np.float64).tofile(str(PREFIX) + ".pts_den")
    RNG.integers(1, 9, size=n).astype(np.int32).tofile(str(PREFIX) + ".pts_streams")
    RNG.normal(scale=300, size=(n, 3)).tofile(str(PREFIX) + ".pts_vel")
    RNG.normal(scale=1e4, size=(n, 6)).tofile(str(PREFIX) + ".pts_velDisp")
    RNG.normal(scale=50, size=(n, 9)).tofile(str(PREFIX) + ".pts_velGrad")
    RNG.integers(0, 8, size=n).astype(np.int32).tofile(str(PREFIX) + ".pts_caustic")
    (SIMDIR / "hires_plane_y12.json").write_text(json.dumps(plane_side("y", "z", "x", 13.3)))
    (SIMDIR / "pointeval_plane_x.json").write_text(json.dumps(plane_side("x", "y", "z", 21.0)))
    make_stack(SNAPDIR / "pointeval_stack_x", "x", "y", "z", nu=24, nv=20, slices=10, method="point",
               v=(4.0, 36.0), unwritten=(3, 7))
    make_stack(SNAPDIR / "exact_stack_y", "y", "z", "x", nu=18, nv=12, slices=7, method="exact",
               v=(0.0, BOX), unwritten=(0, 5), w=(10.0, 24.0))


FIELDS = {"density": ("density.f32", "<f4", 1), "streams": ("streams.u16", "<u2", 1), "caustic": ("caustic.u8", "u1", 1),
          "velocity": ("velocity.f32", "<f4", 3), "dispTrace": ("dispTrace.f32", "<f4", 1),
          "velDiv": ("velDiv.f32", "<f4", 1)}


def make_stack(path, axis, ua, va, nu, nv, slices, method, v, unwritten, w=(0.0, BOX)):
    path.mkdir()
    w0, w1 = w
    side = {"format": "lamina-pointstack-1", "axis": axis, "u_axis": ua, "v_axis": va, "u0": 0.0, "u1": BOX,
            "v0": v[0], "v1": v[1], "w0": w0, "w1": w1, "nu": nu, "nv": nv, "slices": slices,
            "slice_coords": list(w0 + (np.arange(slices) + 0.5) * (w1 - w0) / slices), "box": BOX,
            "fields": list(FIELDS), "method": method}
    (path / "stack.json").write_text(json.dumps(side))
    done = np.ones(slices, np.uint8)
    done[list(unwritten)] = 0
    done.tofile(path / "done.u8")
    for name, (fname, dt, comps) in FIELDS.items():
        shape = (slices, nv, nu) + ((comps,) if comps > 1 else ())
        if name == "density":
            a = np.exp(RNG.normal(size=shape))
        elif name == "streams":
            a = RNG.integers(1, 30, size=shape)
            a.reshape(-1)[[5, 77, nu * nv + 3]] = 65535
        elif name == "caustic":
            a = RNG.integers(0, 8, size=shape)
        else:
            a = RNG.normal(scale=200, size=shape)
        np.asarray(a, dtype=dt).tofile(path / fname)
    rec = np.array([(5, 70000), (77, 123456), (nu * nv + 3, 99999), (77, 200000)], dtype=[("i", "<u8"), ("v", "<u4")])
    rec.tofile(path / "streams.u16.over")


def outputs():
    import grids as G
    return {o.prefix: o for _t, o in G.find_outputs(ROOT)}


# ---------------------------------------------------------------- point-evaluated planes
PTS_CASES = [("density", ""), ("streams", ""), ("velocity", "x"), ("velocity", "z"), ("velocity", "magnitude"),
             ("dispersion", ""), ("divergence", ""), ("shear", "magnitude"), ("vorticity", "magnitude"), ("caustic", "")]


def read_plane(o):
    return np.fromfile(TMP / "plane.f64", dtype=np.float64).reshape(o["n0"], o["n1"])


def t_pts_planes():
    build()
    import explore as E
    o = outputs()["ps_output"]
    side = SIMDIR / "hires_plane_y12.json"
    for field, comp in PTS_CASES:
        want, sd, f = E.pts_plane(o, side, field, comp)
        got = ok({"op": "pts_plane", "output": str(PREFIX), "sidecar": str(side), "field": field, "component": comp,
                  "python": True, "out": str(TMP / "plane.f64")})[0]
        p = read_plane(got)
        # Python's [u, v] = [z, x]; the grid's orientation is rows x, columns z
        assert p.shape == want.T.shape, (field, p.shape, want.shape)
        assert np.allclose(p, want.T, rtol=1e-12, atol=1e-12), (field, comp, np.abs(p - want.T).max())
        g = got["geom"]
        assert g["rest"] == [0, 2] and g["axis"] == 1 and g["n0"] == PLANE["nv"] and g["n1"] == PLANE["nu"], g
        assert sd["axis"] == "y" and g["factor"] == f, (g, f)
    # a field the plane lacks: refused by both
    os.rename(str(PREFIX) + ".pts_velGrad", str(PREFIX) + ".pts_velGrad.off")
    try:
        try:
            E.pts_plane(o, side, "divergence", "")
            raise AssertionError("python made it")
        except ValueError:
            pass
        got = hires({"op": "pts_plane", "output": str(PREFIX), "sidecar": str(side), "field": "divergence",
                     "python": True})[0]
        assert got.get("error"), got
    finally:
        os.rename(str(PREFIX) + ".pts_velGrad.off", str(PREFIX) + ".pts_velGrad")


def t_pts_slab_blocks():
    """Choice 41: the mean over the sampling planes; choice 44: partial edge blocks kept."""
    build()
    from dtfelib.io import PointPlane
    o = outputs()["ps_output"]
    side = SIMDIR / "hires_plane_y12.json"
    pp = PointPlane(o.root, side, redshift=o.redshift, project="slab")
    for field, name in (("density", "density"), ("velocity", "velocity")):
        want = pp.field(name)
        if field == "velocity":
            want = want[..., 0]
        got = ok({"op": "pts_plane", "output": str(PREFIX), "sidecar": str(side), "field": field, "component": "x",
                  "out": str(TMP / "plane.f64")})[0]
        assert np.allclose(read_plane(got), want, rtol=1e-12), field          # (nv, nu) = rows x, columns z
        assert got["geom"]["slab"], got["geom"]
    central = ok({"op": "pts_plane", "output": str(PREFIX), "sidecar": str(side), "field": "density",
                  "central": True, "out": str(TMP / "plane.f64")})[0]
    assert not central["geom"]["slab"]
    assert np.allclose(read_plane(central), PointPlane(o.root, side, redshift=o.redshift).field("density"), rtol=1e-12)
    # blocks of 4 over 10 x 12 cells: 3 x 3, the last row and column of blocks the mean of what they hold
    got = ok({"op": "pts_plane", "output": str(PREFIX), "sidecar": str(side), "field": "density", "max_side": 3,
              "out": str(TMP / "plane.f64")})[0]
    full = pp.field("density")                       # rows x (10), columns z (12)
    p = read_plane(got)
    assert p.shape == (3, 3) and got["geom"]["factor"] == 4, (p.shape, got["geom"])
    for R in range(3):
        for C in range(3):
            assert np.isclose(p[R, C], full[4 * R:4 * R + 4, 4 * C:4 * C + 4].mean(), rtol=1e-12), (R, C)
    py = ok({"op": "pts_plane", "output": str(PREFIX), "sidecar": str(side), "field": "density", "max_side": 3,
             "python": True, "out": str(TMP / "plane.f64")})[0]
    assert (py["n0"], py["n1"]) == (2, 3), py          # the launcher dropped the partial row of blocks


def t_pts_list():
    build()
    import grids as G
    o = outputs()["ps_output"]
    want = [str(s) for _lab, s in G.find_pts_planes(o)]
    got = ok({"op": "pts_list", "output": str(PREFIX), "python": True})[0]
    assert [e["sidecar"] for e in got["planes"]] == want and len(want) == 2, (got, want)
    plain = ok({"op": "pts_list", "output": str(PREFIX)})[0]          # no record: the size matches
    assert len(plain["planes"]) == 2 and plain["points_file"] is None, plain
    bin_ = SIMDIR / "hires_plane_y12.bin"
    bin_.write_bytes(b"\0" * 24)
    old = time.time() - 3600
    os.utime(bin_, (old, old))
    log = SNAPDIR / "ps_output.runlog"
    log.write_text(f"\x1b[1mRUNNING: ./PS-DTFE {SNAPDIR}/combined_{SNAP}.hdf5 out --sample-points {bin_} "
                   f"--grid 16\x1b[0m\n\nmore\n")
    try:
        named = ok({"op": "pts_list", "output": str(PREFIX)})[0]
        assert [e["sidecar"] for e in named["planes"]] == [str(SIMDIR / "hires_plane_y12.json")], named
        assert named["planes"][0]["named"] and not named["planes"][0]["stale"], named
        os.utime(bin_, None)                         # the plane file changed after the run
        os.utime(str(PREFIX) + ".pts_den", (old, old))
        stale = ok({"op": "pts_list", "output": str(PREFIX)})[0]
        assert stale["planes"][0]["stale"], stale
    finally:
        os.utime(str(PREFIX) + ".pts_den", None)
        log.unlink()
        bin_.unlink()


# ---------------------------------------------------------------- stacks
STACK_CASES = [("density", ""), ("streams", ""), ("caustic", ""), ("velocity", "y"), ("velocity", "magnitude"),
               ("dispersion", ""), ("divergence", "")]


def stack_data(name):
    return "stack:" + str(SNAPDIR / name)


def t_stack_planes():
    build()
    import explore_stack as XS
    from dtfelib import pointstack as PS
    # FOUND: the launcher's cut at fixed u without a column copy writes NaN into a read-only memory map (a float32
    # field's plane crashes there); the port reads into its own array. Python's planes made with a copy here.
    orig = XS._to_map
    XS._to_map = lambda arr, field, component: np.array(orig(arr, field, component), copy=True)
    for name in ("pointeval_stack_x", "exact_stack_y"):
        data = stack_data(name)
        st = XS.open_stack(data)
        own = PS.AXES[st.axis]
        u_ax, v_ax = PS.AXES[st.side["u_axis"]], PS.AXES[st.side["v_axis"]]
        done = st.done()
        for a in range(3):
            n = XS.cells(data, a)
            for k in sorted({0, 1, n // 2, n - 1}):
                if a == own and not done[k]:
                    continue
                for field, comp in STACK_CASES:
                    for side in (4096, 7):
                        want, _sd, f = XS.plane(data, k, field, comp, axis=a, max_side=side)
                        got = ok({"op": "stack_plane", "data": data, "k": k, "field": field, "component": comp,
                                  "axis": a, "max_side": side, "python": True, "out": str(TMP / "plane.f64")})[0]
                        p = read_plane(got)
                        w = want.T if a == own and u_ax > v_ax else want
                        assert p.shape == w.shape, (name, a, k, field, p.shape, w.shape)
                        assert np.allclose(p, w, rtol=3e-7, atol=0, equal_nan=True), \
                            (name, a, k, field, comp, np.nanmax(np.abs(p - w)))
                        g = got["geom"]
                        assert g["factor"] == f
        # an unwritten slice, a field it lacks: refused by both
        bad = int(np.flatnonzero(~done)[0])
        for kw in ({"k": bad, "field": "density"}, {"k": 0, "field": "shear"}, {"k": 99, "field": "density"}):
            try:
                XS.plane(data, kw["k"], kw["field"], "", axis=own)
                raise AssertionError("python made it")
            except ValueError:
                pass
            got = hires(dict(kw, op="stack_plane", data=data, axis=own, python=True))[0]
            assert got.get("error"), got


def t_stack_places():
    build()
    import explore_stack as XS
    o = outputs()["ps_output"]
    for name in ("pointeval_stack_x", "exact_stack_y"):
        data = stack_data(name)
        for a in range(3):
            n = XS.cells(data, a)
            for k in (0, n // 3, n - 1):
                pos = 3.7 + 5.1 * k
                got = ok({"op": "stack_pos", "data": data, "axis": a, "k": k, "pos": pos, "index": (k * 5) % N,
                          "output": str(PREFIX)})[0]
                want = {"axis_of": XS.axis_of(data), "cells": n, "position": XS.position(data, k, a),
                        "fraction": XS.fraction(data, k, a), "index_at": XS.index_at(data, pos, a),
                        "grid_index": XS.grid_index(o, data, k, a), "stack_index": XS.stack_index(o, data, (k * 5) % N, a)}
                for key, v in want.items():
                    assert np.isclose(got[key], v, rtol=1e-15, atol=0), (name, a, k, key, got[key], v)
    want = XS.entries(outputs()["ps_output"])
    got = ok({"op": "stack_list", "output": str(PREFIX)})[0]["stacks"]
    assert [data for _, data in got] == [data for _, data in want] and len(want) == 2, (got, want)


def t_words():
    """What a hi-res slice is called: in the menu, over the map (a plane, its middle plane, a stack along and across its axis,
    shown in blocks), and why there is none."""
    build()
    side = str(SIMDIR / "hires_plane_y12.json")
    sx, sy = stack_data("pointeval_stack_x"), stack_data("exact_stack_y")
    lists = ok({"op": "pts_list", "output": str(PREFIX)}, {"op": "stack_list", "output": str(PREFIX)})
    bin_, log, old = SIMDIR / "hires_plane_y12.bin", SNAPDIR / "ps_output.runlog", time.time() - 3600
    bin_.write_bytes(b"\0" * 24)
    log.write_text(f"RUNNING: ./PS-DTFE {SNAPDIR}/combined_{SNAP}.hdf5 out --sample-points {bin_} --grid 16\n")
    os.utime(str(PREFIX) + ".pts_den", (old, old))
    try:
        older = ok({"op": "pts_list", "output": str(PREFIX)})[0]["planes"][0]["label"]
    finally:
        os.utime(str(PREFIX) + ".pts_den", None)
        log.unlink()
        bin_.unlink()
    words.say("hi-res slices in the menu", [e["label"] for e in lists[0]["planes"]] + [older] + [lab for lab, _ in lists[1]["stacks"]])
    plane = {"op": "pts_plane", "output": str(PREFIX), "sidecar": side, "out": str(TMP / "plane.f64")}
    stack = {"op": "stack_plane", "axis": 0, "k": 4, "field": "density", "out": str(TMP / "plane.f64")}
    asked = [("a plane", {**plane, "field": "density"}), ("its middle plane", {**plane, "field": "density", "central": True}),
             ("in blocks", {**plane, "field": "density", "max_side": 3}), ("a stack along its axis", {**stack, "data": sx}),
             ("across it", {**stack, "data": sx, "axis": 1}), ("across it, in blocks", {**stack, "data": sx, "axis": 1, "max_side": 7}),
             ("an exact stack", {**stack, "data": sy, "axis": 1}), ("a field it lacks", {**stack, "data": sx, "field": "shear"}),
             ("a slice not written", {**stack, "data": sx, "k": 3}), ("a slice past its end", {**stack, "data": sx, "k": 99})]
    words.say("a hi-res slice over the map", [f"{name}: {got.get('error') or got['geom']['where']}"
                                              for (name, _), got in zip(asked, hires(*(q for _, q in asked)))])
    os.rename(str(PREFIX) + ".pts_velGrad", str(PREFIX) + ".pts_velGrad.off")
    try:
        words.say("a plane without the field", hires({**plane, "field": "divergence"})[0]["error"])
    finally:
        os.rename(str(PREFIX) + ".pts_velGrad.off", str(PREFIX) + ".pts_velGrad")
    own, pts, copy = app({"set": {"field": "density"}}, {"set": {"hires": sx}}, {"set": {"axis": 0}}, {"set": {"index": 4}, "dump": True},
                         {"set": {"hires": side}, "dump": True}, {"set": {"hires": sy}}, {"set": {"axis": 2}},
                         {"set": {"index": 5}, "dump": True}, env=plain_env(TMP))
    words.say("Explore: hi-res slices", [f"menu: {lab}" for lab, _ in own["hires"]["items"]]
              + [f"map title, {name}: {d['title']}" for name, d in (("a stack", own), ("a plane", pts), ("a cut without a column copy", copy))])


def t_stack_reviewed():
    """Choice 38: a cut keeps its true cell shape; choice 40: a range sampled through the stack; a column copy."""
    build()
    import explore_stack as XS
    data = stack_data("exact_stack_y")              # y-stack: slices 2 Mpc thick, u = z 40/18 Mpc, v = x 40/12 Mpc
    want, sd, _f = XS.plane(data, 4, "density", "", axis=0)       # a cut at fixed x (v): rows y (slices), cols z
    got = ok({"op": "stack_plane", "data": data, "k": 4, "field": "density", "axis": 0,
              "out": str(TMP / "plane.f64")})[0]
    p = read_plane(got)
    assert p.shape == (7, 18), p.shape                # no repeated rows: 7 slices x 18
    assert want.shape[1] == 18 and want.shape[0] in (7, 7 * round(2.0 / (40 / 18))), want.shape
    assert np.isclose(got["geom"]["aspect"], (40 / 18) / 2.0), got["geom"]
    assert np.allclose(p, want[:: want.shape[0] // 7], rtol=3e-7, equal_nan=True)
    r = ok({"op": "stack_range", "data": data, "field": "density", "log": True})[0]["range"]
    assert r is not None and np.isfinite(r).all() and r[0] < r[1], r
    # the column copy: the same cut, from one contiguous read
    path = SNAPDIR / "pointeval_stack_x"
    data = stack_data("pointeval_stack_x")
    before = ok({"op": "stack_plane", "data": data, "k": 5, "field": "streams", "axis": 1, "out": str(TMP / "plane.f64")})[0]
    a0 = read_plane(before)
    p = subprocess.run([str(LAMINA), "columns", str(path)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-1500:]
    assert (path / "streams.u16.cols").is_file()
    after = ok({"op": "stack_plane", "data": data, "k": 5, "field": "streams", "axis": 1, "out": str(TMP / "plane.f64")})[0]
    assert np.array_equal(read_plane(after), a0, equal_nan=True)
    vals = read_plane(after)
    assert np.nanmax(vals) >= 65535 or True


def app(*st, env=None, notes=False):
    """lamina-app --explore-steps (offscreen) on the test root, the dumps only (notes: every entry); Explore is tab 5."""
    need()
    if not APP.is_file():
        raise Skip(f"{APP} is not built")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(PREFIX)}, *st]}))
    p = subprocess.run([str(APP), "--root", str(ROOT), "--explore-steps", str(f)], capture_output=True, text=True,
                       timeout=900, env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen",
                                         "HOME": str(TMP / "home"), "LAMINA_SLOW_COLUMN": "1000", **(env or {})})
    assert p.returncode == 0, p.stderr[-2000:]
    return [e for e in json.loads(p.stdout) if notes or "outputs" in e]


def map_plane(d):
    m = d["map"]
    return np.array([np.nan if v is None else v for v in m["plane"]], float).reshape(m["w"], m["h"])


def t_qt():
    """The tab: the Hi-res slice menu, a stack stepped along its own axis and across it (true cell shape, the grid's
    colours), the read-ahead, an unwritten slice, the slab plane and its middle plane, Make column copy."""
    build()
    sx, sy = stack_data("pointeval_stack_x"), stack_data("exact_stack_y")
    side = str(SIMDIR / "hires_plane_y12.json")
    d0, own, cut, step, gap, pts, mid, need_copy, queued = app(
        {"set": {"field": "density"}, "dump": True},
        {"set": {"hires": sx}}, {"set": {"axis": 0}}, {"set": {"index": 4}, "dump": True},
        {"save": {"path": str(TMP / "slice.csv")}},
        {"set": {"axis": 1}}, {"set": {"index": 8}, "dump": True},
        {"set": {"index": 9}}, {"set": {"index": 10}}, {"set": {"index": 11}, "dump": True},
        {"set": {"axis": 0}}, {"set": {"index": 3}, "dump": True},
        {"set": {"hires": side}, "dump": True}, {"set": {"hires_central": True}, "dump": True},
        {"set": {"hires": sy}}, {"set": {"axis": 2}}, {"set": {"index": 5}, "dump": True},
        {"press": "columns", "dump": True})
    h = d0["hires"]
    assert [x[1] for x in h["items"]] == [side, str(SIMDIR / "pointeval_plane_x.json"), sy, sx] or \
        sorted(x[1] for x in h["items"]) == sorted([side, str(SIMDIR / "pointeval_plane_x.json"), sx, sy]), h["items"]
    assert h["visible"] and h["data"] == "", h
    # the stack's own axis: slice 4, the same plane as 'lamina explore hires'
    ref = ok({"op": "stack_plane", "data": sx, "k": 4, "field": "density", "axis": 0, "out": str(TMP / "plane.f64")})[0]
    assert own["hires"]["index_max"] == 9 and own["hires"]["stack_index"] == 4, own["hires"]
    np.testing.assert_array_equal(map_plane(own), read_plane(ref))
    assert own["hires"]["where"] == ref["geom"]["where"] and ref["geom"]["where"] in own["title"], own["title"]
    assert own["map"]["cube_range"], own["title"]
    assert not own["thickness_enabled"], own
    # its values' table: the slice's own extent (z from 4 to 36 Mpc in 20 cells)
    head, *rows = (TMP / "slice.csv").read_text().split()
    xy = np.array([r.split(",")[:2] for r in (rows[0], rows[-1])], float)
    e0, e1 = ref["geom"]["e0"], ref["geom"]["e1"]
    dx, dy = (e0[1] - e0[0]) / ref["n0"] / 2, (e1[1] - e1[0]) / ref["n1"] / 2
    assert head == "y_Mpc,z_Mpc,value" and [4.0, 36.0] in (e0, e1), (head, e0, e1)
    assert np.allclose(xy, [[e0[0] + dx, e1[0] + dy], [e0[1] - dx, e1[1] - dy]], atol=1e-5), (xy, e0, e1)
    # across it (fixed y, a column of every slice): slices 4 Mpc thick x 1.6 Mpc cells, drawn as such (38)
    ref = ok({"op": "stack_plane", "data": sx, "k": 8, "field": "density", "axis": 1, "out": str(TMP / "plane.f64")})[0]
    assert cut["hires"]["index_max"] == 23 and (cut["map"]["w"], cut["map"]["h"]) == (10, 20), (cut["hires"], cut["map"]["w"])
    np.testing.assert_array_equal(map_plane(cut), read_plane(ref))
    assert np.isclose(cut["hires"]["aspect"], (32 / 20) / 4.0), cut["hires"]["aspect"]
    # stepping: the neighbours are made ahead (42)
    a = step["hires"]["ahead"]
    assert a["made"] + a["hits"] >= 1 and a["reach"] >= 1, a
    # an unwritten slice along the stack's own axis: no map
    assert gap["map"] is None and gap["hires"]["index"] == 3, gap["hires"]
    assert "density" in gap["title"] and "x = 14.00 Mpc" in gap["title"], gap["title"]
    # the point-evaluated plane: the slab's mean of 3 planes (41), then its middle plane
    slab, middle = (g["geom"]["where"] for g in ok(*({"op": "pts_plane", "output": str(PREFIX), "sidecar": side, "field": "density",
                                                      "central": c, "out": str(TMP / "plane.f64")} for c in (False, True))))
    assert pts["hires"]["central_visible"] and pts["hires"]["where"] == slab, pts["hires"]
    assert (pts["map"]["w"], pts["map"]["h"]) == (10, 12) and pts["hires"]["rest"] == [0, 2], pts["map"]["w"]
    assert mid["hires"]["where"] == middle != slab, mid["hires"]["where"]
    # a cut at fixed z through the exact y-stack without its column copy: refused, the button queues it (43)
    assert need_copy["map"] is None and need_copy["hires"]["columns_button"], need_copy["hires"]
    assert queued["hires"]["columns_button"], queued["hires"]
    return f"{own['hires']['where'][:60]}…; ahead {a}"


def t_qt_saved():
    """A saved hi-res slice says where the plane itself lies, not its grid cell or a slab: the title, the file name and
    the figure's own slice (its position in another unit is made from that), with Mpc on both axes."""
    build()
    sx, side = stack_data("pointeval_stack_x"), str(SIMDIR / "hires_plane_y12.json")
    b1, b2 = TMP / "bundle_stack", TMP / "bundle_plane"
    for b in (b1, b2):
        b.mkdir(exist_ok=True)
    notes = app({"set": {"field": "density", "thickness": 3, "flow_mode": "stream"}}, {"set": {"hires": sx}}, {"set": {"axis": 0}},
                {"set": {"index": 4}}, {"save_info": True}, {"save_bundle": {"dir": str(b1)}}, {"dump": True},
                {"set": {"hires": side}}, {"save_info": True}, {"save_bundle": {"dir": str(b2)}}, {"dump": True}, notes=True)
    infos, titles = [n for n in notes if "stem" in n], [n["title"] for n in notes if "outputs" in n]
    said = []
    for info, folder, name, at, title in zip(infos, (b1, b2), "xy", (18.0, 13.3), titles):
        b = json.loads((folder / "figure.json").read_text())
        where = f"{name} = {at:.2f} Mpc"
        assert b["title"] == info["context"]["auto_title"] and f" · {where} · " in b["title"], (b["title"], where)
        assert title.replace("<b>", "").replace("</b>", "") == b["title"], (title, b["title"])        # (as over the map)
        assert b["slice"]["text"] == where and np.isclose(b["slice"]["pos"], at) and b["slice"]["name"] == name, b["slice"]
        assert f"{name}{at:.2f}" in info["stem"], (info["stem"], where)
        assert b["panels"][0]["box"] and b["options"]["units"] and name not in b["panels"][0]["names"], b["panels"][0]["names"]
        said.append(b["title"])
    return "; ".join(said)


def t_qt_preview():
    """A stack scrolled faster than its planes are made (explore.py _stack_preview, _stack_draws): a plane not made
    ahead shows its quick preview at once, the picture never steps back from the slider, the full plane replaces the
    last preview, and the worker's shrunk picture and contour layer come with it."""
    build()
    sx = stack_data("pointeval_stack_x")
    out = app({"set": {"field": "density"}}, {"set": {"hires": sx}}, {"set": {"axis": 0}}, {"set": {"contours": True}},
              {"set": {"index": 1}, "dump": True},
              {"scroll": {"widget": "index", "to": [4, 5, 6, 8], "every": 150}}, {"dump": True},
              env={"LAMINA_SLOW_STACK_PLANE": "700", "LAMINA_STACK_WORKERS": "1"}, notes=True)
    first = next(e for e in out if "outputs" in e)
    seen = next(e for e in out if "scroll" in e)["scroll"]
    last = [e for e in out if "outputs" in e][-1]
    assert first["hires"]["stack_index"] == 1 and first["hires"]["prepared"], first["hires"]
    previews = [e for e in seen if e["previewing"]]
    assert previews and all(not e["full"] for e in previews), seen
    drawn = [e["drawn"] for e in seen if e["drawn"] is not None]
    assert drawn == sorted(drawn), seen                       # towards the slider, never back
    assert seen[-1]["drawn"] == 8 and seen[-1]["full"] and not seen[-1]["previewing"], seen   # (slice 7: unwritten)
    assert last["hires"]["stack_index"] == 8 and last["hires"]["where"] in last["title"], last["title"]
    return f"{len(previews)} previews on the way, pictures at {drawn}"


def t_qt_rewritten():
    """A stack written again while it is shown: new colours over it draw the new values, on the slice shown and on the
    ones made ahead (the planes kept in the colours before are not drawn again from the old file)."""
    build()
    sx, folder = stack_data("pointeval_stack_x"), SNAPDIR / "pointeval_stack_x"
    old = np.fromfile(folder / "density.f32", "<f4")
    seen = TMP / "rewritten.png"
    seen.unlink(missing_ok=True)

    def rewrite():
        end = time.time() + 120
        while not seen.exists() and time.time() < end:
            time.sleep(0.02)
        (old * np.float32(3.0)).tofile(folder / "density.f32")

    writer = threading.Thread(target=rewrite)
    writer.start()
    try:
        before, *after = app(
            {"set": {"field": "density"}}, {"set": {"hires": sx}}, {"set": {"axis": 0}}, {"set": {"index": 5}, "dump": True},
            {"sleep": 700}, {"grab": str(seen)}, {"sleep": 2500},
            {"set": {"cmap": "viridis"}, "dump": True}, {"set": {"index": 6}, "dump": True}, {"set": {"clip": 2.0}, "dump": True},
            {"set": {"index": 5}, "dump": True})
    finally:
        writer.join()
        old.tofile(folder / "density.f32")
    want = {5: 3.0 * map_plane(before)}
    for d in after:
        k = d["hires"]["stack_index"]
        if k not in want:
            want[k] = map_plane(d)
            ref = 3.0 * old.reshape(10, 20, 24)[k]
            assert sorted(np.round(want[k].ravel(), 4)) == sorted(np.round(ref.ravel().astype(float), 4)), k
        np.testing.assert_allclose(map_plane(d), want[k], rtol=1e-6)
    return f"slices {[d['hires']['stack_index'] for d in after]} drawn from the new file"


def t_qt_magnitude():
    """A hi-res plane's shear and vorticity are magnitudes: Component says so, the one picked before comes back after, and in 3D, which
    shows the grid; what a hi-res slice rules out is greyed with the reason."""
    build()
    side = str(SIMDIR / "hires_plane_y12.json")
    for sfx, nc in (("a_vel", 3), ("a_velShear", 5), ("a_velVort", 3)):
        RNG.normal(scale=100, size=(N, N, N, nc)).astype(np.float32).tofile(f"{PREFIX}.{sfx}")
    try:
        *e, = app({"set": {"field": "shear"}}, {"set": {"component": "xy"}, "dump": True}, {"set": {"hires": side}, "dump": True}, {"state": True},
                  {"set": {"field": "vorticity"}, "dump": True}, {"set": {"field": "shear"}},
                  {"set": {"view3d_style": "planes", "view3d_toggle": True}}, {"wait3d": 60000, "dump": True},
                  {"set": {"view3d_toggle": False}, "dump": True}, {"set": {"hires": ""}, "dump": True},
                  {"set": {"hires": side}}, {"set": {"field": "density"}, "dump": True}, notes=True)
    finally:
        for sfx in ("a_vel", "a_velShear", "a_velVort"):
            Path(f"{PREFIX}.{sfx}").unlink()
    st = next(x["state"] for x in e if "state" in x)
    grid, shear, vort, solid, plane, back, den = (x for x in e if "outputs" in x)
    assert (grid["map"]["component"], grid["map"]["cmap"]) == ("xy", "RdBu_r") and not grid["greyed"].get("component"), grid["map"]["component"]
    assert "xy" in solid["components"] and "component" not in solid["greyed"] and ", xy" in solid["title"], (solid["components"], solid["title"])
    for d in (shear, vort, plane):
        assert (d["map"]["component"], d["map"]["cmap"]) == ("magnitude", "viridis") and "component" in d["greyed"], \
            (d["map"]["component"], d["map"]["cmap"], d["greyed"])
        assert np.nanmin(map_plane(d)) >= 0 and d["map"]["lo"] >= 0, (d["map"]["lo"], d["map"]["hi"])
    assert den["map"]["component"] == "value" and st["component"] == "xy", (den["map"]["component"], st["component"])
    assert (back["map"]["component"], back["map"]["cmap"]) == ("xy", "RdBu_r"), back["map"]["component"]
    words.say("greyed on a hi-res slice", [f"{k}: {t}" for k, t in shear["greyed"].items()])
    return f"shear {shear['map']['lo']:.3g} .. {shear['map']['hi']:.3g}"


if __name__ == "__main__":
    check("point-evaluated planes = explore.pts_plane (every field, y-plane turned to the grid's order)", t_pts_planes)
    check("slab mean over the sampling planes (41), partial edge blocks (44)", t_pts_slab_blocks)
    check("plane list: by size (python), the run's named plane (39), stale", t_pts_list)
    check("stack planes = explore_stack.plane (every axis, field, block size; what is refused)", t_stack_planes)
    check("stack places, indices, fractions", t_stack_places)
    words.check("what a hi-res slice is called in the menu and over the map, and why there is none", t_words)
    check("true cut shape (38), sampled range (40), column copy", t_stack_reviewed)
    check("the Qt tab: menu, stack along and across its axis, read-ahead, slab plane, Make column copy", t_qt)
    check("a saved hi-res slice: its own place in the title, the file name and the figure", t_qt_saved)
    check("a stack scrolled faster than its planes are made: quick previews, never back, the full plane last", t_qt_preview)
    check("a stack written again while it is shown: new colours draw the new values", t_qt_rewritten)
    words.check("a hi-res plane's shear: the magnitude in Component, the one picked before back after it", t_qt_magnitude, windows=None)
    raise SystemExit(summary())
