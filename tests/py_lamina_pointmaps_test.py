#!/usr/bin/env python3
"""Tests for ./lamina pointmaps (src/analysis/tools/tool_pointmaps.cc) against dtfelib.io.PointPlane and
dtfelib.pointstack.PointStack (the Python readers the point-evaluated map scripts used before they only drew; kept as
the reference), on synthetic '--sample-points' planes and slice stacks:
  * plane: every stored and derived field (|v|, sigma_3D, |sigma^2_ij|, divergence, shear, vorticity, |grad rho|) in
    km/s units, the central plane and the slab's mean, 2x2 sub-samples per pixel averaged (the caustic mask OR-ed),
    the Gaussian-smoothed copies (scipy.ndimage.gaussian_filter, periodic); the sidecar found by its geometry, the
    redshift from the snapshot's header; --panels: the stream count's largest sub-sample of the central plane;
  * stack: slices (the streams' exact counts above 65535, |v|, the fold flag), the cut across the slices at u and v,
    the slab means (the caustic mask OR-ed, the dispersion over the slab's mass), unwritten slices skipped;
  * plot_pointeval_stack draws them: --slice, --cut, --project.
Usage:  python3 tests/py_lamina_pointmaps_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import json
import os
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_pointmaps_", paths=("python", "python/plot"), mpl_agg=True))
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")      # never the user's analysis cache
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
RNG = np.random.default_rng(17)
Z = 1.5
SNAP = TMP / "SIM" / "snapdir_050"


def make_plane(prefix, nu, nv, planes, k, name):
    import h5py
    SNAP.mkdir(parents=True, exist_ok=True)
    if not (SNAP / "combined_050.hdf5").exists():
        with h5py.File(SNAP / "combined_050.hdf5", "w") as f:
            h = f.create_group("Header").attrs
            h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = 100000.0, Z, 0.6774, 1
            h["NumPart_ThisFile"], h["MassTable"] = np.array([0, 8, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
    shape = (planes, nv * k, nu * k)
    RNG.lognormal(0.0, 1.0, size=shape).tofile(f"{prefix}.pts_den")
    RNG.choice([1, 3, 5, 7], size=shape).astype(np.int32).tofile(f"{prefix}.pts_streams")
    RNG.normal(0, 300, size=shape + (3,)).tofile(f"{prefix}.pts_vel")
    RNG.normal(0, 1e4, size=shape + (6,)).tofile(f"{prefix}.pts_velDisp")
    RNG.normal(0, 50, size=shape + (9,)).tofile(f"{prefix}.pts_velGrad")
    RNG.normal(0, 2, size=shape + (3,)).tofile(f"{prefix}.pts_denGrad")
    RNG.integers(0, 512, size=shape).astype(np.int32).tofile(f"{prefix}.pts_caustic")
    side = SNAP.parent / f"pointeval_plane_{name}.json"
    side.write_text(json.dumps({"axis": "y", "u_axis": "z", "v_axis": "x", "u0": 0.0, "u1": 100.0, "v0": 10.0, "v1": 60.0,
                                "nu": nu, "nv": nv, "planes": planes, "supersample": k, "center": 50.0, "thickness": 2.0,
                                "redshift": 0.0}))
    return side


PLANE_FIELDS = ("density", "streams", "speed", "dispTrace", "dispMag", "velDiv", "velShear", "velVort", "denGradMag",
                "caustic")


def maps(*args):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    from dtfelib import lamina
    out = TMP / "maps.h5"
    lamina.run("pointmaps", *map(str, args), "-o", out, say=None)
    return lamina.read_table(out)


def close(a, b, what, rtol=1e-13):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    scale = max(float(np.max(np.abs(b))), 1e-300)
    assert np.allclose(a, b, rtol=rtol, atol=rtol * scale), (what, float(np.max(np.abs(a - b))) / scale)


def t_plane():
    from scipy.ndimage import gaussian_filter
    from dtfelib.io import PointPlane
    # a 3-plane run with 2x2 sub-samples (the sidecar found among others by its geometry), one plane without
    make_plane(SNAP / "other", 5, 3, 1, 1, "a_other")             # sorts first: its geometry does not fit
    side = make_plane(SNAP / "ps_output", 6, 4, 3, 2, "b_this")
    for project in ("plane", "slab"):
        t = maps("plane", SNAP, "--estimator", "ps", "--project", project, "--fields", *PLANE_FIELDS, "--derivative-smooth", "1.5")
        assert t["@plane"] == str(side) and t["@redshift"] == Z and t["@redshift_from_header"] == 1, (t["@plane"], t["@redshift"])
        pp = PointPlane(SNAP / "ps_output", side, project=project)
        assert sorted(t["@available"]) == sorted(set(PLANE_FIELDS)), t["@available"]
        for f in PLANE_FIELDS:
            want = pp.field(f)
            if f == "caustic":
                assert np.array_equal(np.asarray(t[f]).astype(np.int64), want), (project, f)
            else:
                close(t[f], want, (project, f))
            if f in ("velDiv", "velShear", "velVort", "denGradMag"):
                close(t[f"{f}_smooth"], gaussian_filter(want, sigma=1.5, mode="wrap"), (project, f, "smooth"))
        # some of the maps alone (a stored field is read once for all the maps made of it): the same bytes
        for some in (("velVort", "dispMag", "velDiv"), ("denGradMag", "velShear", "density", "dispTrace"), ("caustic", "speed")):
            u = maps("plane", SNAP, "--estimator", "ps", "--project", project, "--fields", *some, "--derivative-smooth", "1.5")
            assert sorted(u["@fields"]) == sorted(some), (some, u["@fields"])
            for f in some:
                assert np.array_equal(u[f], t[f]), (project, some, f)
        assert list(t["extent"]) == [0.0, 100.0, 10.0, 60.0] and (t["@nu"], t["@nv"], t["@supersample"]) == (6, 4, 2)
    # --smooth: every map smoothed; --panels: the central plane's largest stream count, the density's mean
    t = maps("plane", SNAP / "ps_output", "--plane", side, "--fields", "density", "--smooth", "2")
    close(t["density"], gaussian_filter(PointPlane(SNAP / "ps_output", side).field("density"), sigma=2.0, mode="wrap"), "smooth")
    t = maps("plane", SNAP / "ps_output", "--plane", side, "--project", "slab", "--panels", "--fields", "density", "streams")
    st = np.fromfile(SNAP / "ps_output.pts_streams", np.int32).reshape(3, 4, 2, 6, 2)[1].max(axis=(1, 3))
    assert np.array_equal(np.asarray(t["streams"]), st)
    close(t["density"], PointPlane(SNAP / "ps_output", side, project="slab").field("density"), "panels density")
    assert t["@multi_stream_fraction"] == float((st > 1).mean()) and t["@streams_max"] == st.max()
    # no matching sidecar: refused with its reason
    from dtfelib import lamina
    try:
        maps("plane", SNAP / "other", "--plane", side)
        raise AssertionError("a sidecar of another geometry was taken")
    except RuntimeError as e:
        assert "not this run's plane" in str(e), e
    assert lamina                                                    # (imported for the error's type only)
    # values older than the slice's file, which was made again since: refused, with the slice named or found
    points, den = side.with_suffix(".bin"), SNAP / "ps_output.pts_den"
    points.write_bytes(b"")
    made = den.stat().st_mtime
    os.utime(points, (made - 10, made - 10))
    assert maps("plane", SNAP / "ps_output", "--plane", side, "--info")["@plane"] == str(side)
    os.utime(points, (made + 10, made + 10))
    for named in (["--plane", side], []):
        try:
            maps("plane", SNAP / "ps_output", *named, "--info")
            raise AssertionError("values of the slice before this one were taken")
        except RuntimeError as e:
            assert "older than the slice" in str(e), e
    points.unlink()


STACK_FIELDS = {"density": ("density.f32", "<f4", 1), "streams": ("streams.u16", "<u2", 1), "caustic": ("caustic.u8", "u1", 1),
                "velocity": ("velocity.f32", "<f4", 3), "dispTrace": ("dispTrace.f32", "<f4", 1),
                "velDiv": ("velDiv.f32", "<f4", 1)}


def make_stack(path, nu=7, nv=5, slices=6, unwritten=(2,)):
    path.mkdir(parents=True)
    side = {"format": "lamina-pointstack-1", "axis": "z", "u_axis": "x", "v_axis": "y", "u0": 0.0, "u1": 70.0,
            "v0": 0.0, "v1": 50.0, "w0": 0.0, "w1": 60.0, "nu": nu, "nv": nv, "slices": slices,
            "slice_coords": list((np.arange(slices) + 0.5) * 60.0 / slices), "box": 70.0,
            "fields": list(STACK_FIELDS), "method": "point", "redshift": 0.5}
    (path / "stack.json").write_text(json.dumps(side))
    done = np.ones(slices, np.uint8)
    done[list(unwritten)] = 0
    done.tofile(path / "done.u8")
    for name, (fname, dt, comps) in STACK_FIELDS.items():
        shape = (slices, nv, nu) + ((comps,) if comps > 1 else ())
        a = {"density": lambda: np.exp(RNG.normal(size=shape)), "streams": lambda: RNG.integers(1, 30, size=shape),
             "caustic": lambda: RNG.integers(0, 8, size=shape)}.get(name, lambda: RNG.normal(scale=200, size=shape))()
        if name == "streams":
            a.reshape(-1)[[5, nu * nv + 3]] = 65535
        np.asarray(a, dtype=dt).tofile(path / fname)
    np.array([(5, 70000), (nu * nv + 3, 99999)], dtype=[("i", "<u8"), ("v", "<u4")]).tofile(path / "streams.u16.over")


def fold(a):
    return ((np.asarray(a).astype(np.int32) & 3) == 3).astype(np.float32)


def t_stack():
    from dtfelib.pointstack import PointStack
    path = TMP / "stack"
    make_stack(path)
    ps = PointStack(path)
    names = ["density", "streams", "caustic", "dispTrace", "velDiv", "speed"]
    t = maps("stack", path, "--slice", 1, 4, "--fields", *names)
    for k in (1, 4):
        for n in names:
            want = fold(ps.slice(n, k)) if n == "caustic" else ps.slice(n, k).astype(np.float32)
            assert np.array_equal(np.asarray(t[f"{n}_{k}"]), want), (k, n)
    assert np.asarray(t["streams_1"]).max() == 99999 and list(t["done"]) == [1, 1, 0, 1, 1, 1]
    for key, frac in (("v", 0.5), ("u", 0.3)):
        t = maps("stack", path, "--cut", f"{key}={frac}", "--fields", *names)
        for n in names:
            got = ps.cut(n, **{key: frac})
            want = fold(got) if n == "caustic" else got.astype(np.float32)
            assert np.array_equal(np.asarray(t[n]), want), (key, n)
    t = maps("stack", path, "--mean", 0, 5, "--fields", *names)
    for n in names:
        got = ps.project(n, 0, 5)
        want = fold(got) if n == "caustic" else got.astype(np.float32)
        assert np.array_equal(np.asarray(t[n]), want), ("mean", n, np.max(np.abs(np.asarray(t[n]) - want)))
    assert t["@n_written"] == 4
    t = maps("stack", path, "--info")
    assert list(t["@stored"]) == list(STACK_FIELDS) and "density_3" not in t and t["@n_done"] == 5


def t_stack_script():
    import io
    from contextlib import redirect_stdout
    import plot_pointeval_stack as pst
    path = TMP / "stack"
    if not path.is_dir():
        make_stack(path)
    out = TMP / "stack_figs"
    for argv, files in ((["--slice", "3"], [f"stack_{n}_slice0003.png" for n in ("density", "streams", "caustic", "dispTrace", "velDiv", "speed")]),
                        (["--cut", "v=0.5", "--fields", "density"], ["stack_density_cut_y25.00.png"]),
                        (["--project", "0", "6", "--fields", "caustic"], ["stack_caustic_project_0_6.png"])):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = pst.main([str(path), "-o", str(out)] + argv)
        assert code == 0 and all((out / f).is_file() for f in files), (argv, sorted(p.name for p in out.iterdir()), buf.getvalue()[-500:])
    try:
        pst.main([str(path), "-o", str(out), "--slice", "2"])
        raise AssertionError("an unwritten slice was drawn")
    except SystemExit as e:
        assert "not written yet" in str(e), e


def main():
    check("plane: every field (central plane and slab, 2x2 sub-samples, derived, units), smoothed copies, sidecar by geometry, --panels == PointPlane / scipy", t_plane)
    check("stack: slices (exact counts, |v|, fold flag), cuts at u and v, slab means (OR, mass-weighted dispersion) == PointStack", t_stack)
    check("plot_pointeval_stack draws lamina's maps: --slice, --cut, --project; an unwritten slice refused", t_stack_script)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
