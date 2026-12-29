#!/usr/bin/env python3
"""'lamina slices' (the three middle slices of the density, velocity, divergence and shear magnitude plot_DTFE draws)
against numpy and scipy on the whole cubes that dtfelib's FieldSet reads, on synthetic snapshot folders:
  * standard DTFE, float32 at z = 0.5 (the u-units factor), the density smoothed (the slabs round the slices give
    what the whole-cube gaussian_filter gives there): every plane equal to the last bit;
  * float64 grids with a density in physical units (divided by rho_bar), no smoothing;
  * PS-DTFE: the mean flow's divergence and shear derived from the velocity grid (to the transforms' rounding), the
    grids 'lamina meanfield' wrote and '--ps-gradient stored' (to the last bit), a mass-weighted run's arrow
    weights, a face-gradient run's own grids;
  * --fields, a missing grid, errors; plot_DTFE.py draws the table, its arrows (--quiver-step) the block means of the plane;
  * the raw fields without smoothing, read once: every value as numpy's float32 or float64 of the whole cubes, with NaN
    velocities, a density in physical units, the density's slices and statistics from one read, at 1 and 3 threads;
  * plot_PS_DTFE's raw fields (streams, dispersion, the tensor's magnitude, |v|, the cube statistics) as numpy and scipy have
    them of the whole cubes; plot_PS_DTFE.py draws the table.
Usage:  python3 tests/py_lamina_slices_test.py      (exit 0 = pass; ./lamina is built with 'make lamina')"""

import io
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_slices_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
os.environ["LAMINA_FIGURES_ROOT"] = str(TMP / "figures")
BOX = 40.0
H = 0.6774


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


def smooth_random(rng, n, ncomp, amp, dtype, sigma=1.5, offset=0.0):
    from scipy.ndimage import gaussian_filter
    out = [gaussian_filter(rng.standard_normal((n, n, n)), sigma, mode="wrap") for _ in range(ncomp)]
    a = np.stack(out, axis=-1) if ncomp > 1 else out[0]
    return (a / a.std() * amp + offset).astype(dtype)


def make(snapdir, n, z, grids, prefix, runlog=None):
    import h5py
    snapdir.mkdir(parents=True, exist_ok=True)
    for suffix, a in grids.items():
        np.ascontiguousarray(a).tofile(snapdir / f"{prefix}.{suffix}")
    if runlog is not None:
        (snapdir / f"{prefix}.runlog").write_text(runlog)
    with h5py.File(snapdir / f"combined_{snapdir.name[-3:]}.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = z
        h.attrs["HubbleParam"] = H
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, n ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / n ** 3 * 10.0, 0, 0, 0, 0])


def table(snapdir, *extra, name="t.h5"):
    from dtfelib import lamina
    out = TMP / name
    lamina.run("slices", snapdir, "-o", out, *extra, say=None)
    return lamina.read_table(out)


def compare(t, planes, label, approx=(), rtol=0.0):
    """Every plane of the cubes against the table's: equal, or within rtol for the names in 'approx'."""
    got, want = (sorted(k for k in x if not k.startswith("@")) for x in (t, planes))
    assert got == want, (label, got, want)
    for k, b in planes.items():
        a = t[k]
        assert a.dtype == b.dtype and a.shape == b.shape, (label, k, a.dtype, b.dtype, a.shape, b.shape)
        off, most = np.abs(a.astype(float) - b).max(), np.abs(b).max()
        assert np.array_equal(a, b) or k[:-2] in approx and off <= rtol * most, f"{label}: {k} off by {off / most:.1e}"


def middle(cube, axis):
    return cube.take(len(cube) // 2, axis=axis)


def cubes_of(snapdir, method, smooth=0.0, mean_field=True):
    """The middle planes, by the table's names, of the cubes that the maps are of."""
    from scipy.ndimage import gaussian_filter
    from dtfelib import FieldSet
    fs = FieldSet(snapdir, method=method)
    density = fs.density(units="mean")
    cubes = {"density": gaussian_filter(density, smooth, mode="wrap") if smooth else density, "velocity": fs.load("velocity")}
    if fs.velocity_weighting[0] == "mass":
        cubes["weight"] = density
    if fs.has("divergence", mean_field=mean_field):
        cubes["divergence"] = fs.load("divergence", mean_field=mean_field)
    if fs.has("shear", mean_field=mean_field):
        xx, xy, xz, yy, yz = np.moveaxis(fs.load("shear", mean_field=mean_field), -1, 0)
        cubes["shear"] = np.sqrt(xx ** 2 + yy ** 2 + (-(xx + yy)) ** 2 + 2 * (xy ** 2 + xz ** 2 + yz ** 2))
    return {f"{k}_{axis}": middle(c, axis) for k, c in cubes.items() for axis in (0, 1, 2)}


def t_dtfe_float32():
    need_lamina()
    n = 32
    rng = np.random.default_rng(1)
    d = TMP / "dtfe" / "snapdir_050"
    make(d, n, 0.5, {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
                     "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0),
                     "a_velDiv": smooth_random(rng, n, 1, 50.0, np.float32),
                     "a_velShear": smooth_random(rng, n, 5, 40.0, np.float32)}, "output")
    for smooth in (2.0, 0.0, 9.0):                     # 9: the kernel wider than the box (the wrap repeats)
        t = table(d, "--estimator", "dtfe", "--smooth", repr(smooth), name=f"d{smooth}.h5")
        compare(t, cubes_of(d, method="dtfe", smooth=smooth), f"standard DTFE, smooth {smooth}")
    assert t["@velocity_weighting"] == "volume" and t["@density_units"] == "mean" and t["@slice_index"] == n // 2
    assert t["@divergence_source"] == "the stored grid", t["@divergence_source"]


def t_float64_physical():
    need_lamina()
    n = 24
    rng = np.random.default_rng(2)
    d = TMP / "dtfe64" / "snapdir_067"
    rho_bar = 10.0                               # N x MassTable / V (MassTable = V / N x 10), 1e10 Msun / Mpc^3
    make(d, n, 0.2, {"a_den": np.exp(smooth_random(rng, n, 1, 0.5, np.float64)) * rho_bar,
                     "a_vel": smooth_random(rng, n, 3, 200.0, np.float64),
                     "a_velShear": smooth_random(rng, n, 5, 30.0, np.float64)}, "output")
    t = table(d, "--estimator", "dtfe", name="p64.h5")
    assert t["@density_units"] == "physical", t["@density_units"]
    compare(t, cubes_of(d, method="dtfe"), "float64, physical density")
    t = table(d, "--estimator", "dtfe", "--smooth", "1.5", name="p64s.h5")
    compare(t, cubes_of(d, method="dtfe", smooth=1.5), "float64, physical density, smoothed")


def t_ps():
    need_lamina()
    n = 32
    rng = np.random.default_rng(3)
    d = TMP / "ps" / "snapdir_050"
    make(d, n, 0.5, {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
                     "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0),
                     "a_velDiv": smooth_random(rng, n, 1, 50.0, np.float32),
                     "a_velShear": smooth_random(rng, n, 5, 40.0, np.float32)}, "ps_output",
         runlog="PS-DTFE run\n  grid : 32\n")            # no volume-weighting line: an older, mass-weighted run
    t = table(d, "--estimator", "ps", "--smooth", "1.0", name="mf.h5")
    assert t["@velocity_weighting"] == "mass", t["@velocity_weighting"]
    compare(t, cubes_of(d, method="ps", smooth=1.0), "the mean flow's derivatives", approx=("divergence", "shear"),
            rtol=2e-5)
    assert "FFT" in t["@divergence_source"], t["@divergence_source"]
    t = table(d, "--estimator", "ps", "--ps-gradient", "stored", name="st.h5")
    compare(t, cubes_of(d, method="ps", mean_field=False), "--ps-gradient stored")
    p = subprocess.run([str(LAMINA), "meanfield", str(d / "ps_output")], capture_output=True, text=True)
    assert p.returncode == 0 and (d / "ps_output.a_velShearMean").is_file(), p.stderr
    t = table(d, "--estimator", "ps", name="written.h5")
    compare(t, cubes_of(d, method="ps"), "the written mean-field grids")
    # a face-gradient run: its own grids are the mean flow's
    f = TMP / "face" / "snapdir_050"
    make(f, n, 0.5, {"a_den": np.ones((n, n, n), np.float32), "a_vel": smooth_random(rng, n, 3, 200.0, np.float32),
                     "a_velDiv": smooth_random(rng, n, 1, 30.0, np.float32),
                     "a_velShear": smooth_random(rng, n, 5, 40.0, np.float32),
                     "a_velDivStreams": np.zeros((n, n, n), np.float32)}, "ps_output",
         runlog="  velocity moments : volume-weighted\n")
    t = table(f, "--estimator", "ps", name="face.h5")
    assert t["@velocity_weighting"] == "volume" and "face" in t["@divergence_source"], dict(t)
    compare(t, cubes_of(f, method="ps"), "a face-gradient run")


def t_subsets_and_errors():
    need_lamina()
    n = 16
    rng = np.random.default_rng(4)
    d = TMP / "sub" / "snapdir_099"
    make(d, n, 0.0, {"a_den": np.ones((n, n, n), np.float32), "a_vel": smooth_random(rng, n, 3, 100.0, np.float32)},
         "output")
    t = table(d, "--estimator", "dtfe", "--fields", "velocity", "divergence", name="sub.h5")
    assert sorted(k for k in t if not k.startswith("@")) == [f"velocity_{k}" for k in (0, 1, 2)], sorted(t)
    assert list(t["@fields"]) == ["velocity"], t["@fields"]
    t = table(d, "--estimator", "dtfe", name="all.h5")           # no divergence or shear grids: none drawn
    assert list(t["@fields"]) == ["density", "velocity"], t["@fields"]
    for args, rc in ((["--fields", "vorticity"], 2), (["--ps-gradient", "both"], 2), (["--smooth", "-1"], 2)):
        p = subprocess.run([str(LAMINA), "slices", str(d), "-o", str(TMP / "e.h5"), *args], capture_output=True,
                           text=True)
        assert p.returncode == rc, (args, p.returncode, p.stderr)
    (d / "output.a_velShear").write_bytes(b"\0" * 100)        # a damaged grid: an error, not a silent skip
    p = subprocess.run([str(LAMINA), "slices", str(d), "-o", str(TMP / "e.h5"), "--estimator", "dtfe"],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "lamina slices:" in p.stderr, (p.returncode, p.stderr)


def t_script():
    need_lamina()
    n = 24
    rng = np.random.default_rng(5)
    data = TMP / "data"
    d = data / "TNG50-4-Dark" / "snapdir_050"
    make(d, n, 0.5, {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
                     "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0),
                     "a_velDiv": smooth_random(rng, n, 1, 50.0, np.float32),
                     "a_velShear": smooth_random(rng, n, 5, 40.0, np.float32)}, "output")
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_DTFE.py"), "--sim", "TNG50-4-Dark",
                        "--data-root", str(data), "--snaps", "50", "--estimator", "dtfe", "--smooth", "1.5"],
                       capture_output=True, text=True, timeout=300, cwd=REPO)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    pngs = sorted(q.name for q in (TMP / "figures").rglob("*.png"))
    assert len(pngs) == 12 and sum(q.startswith("shear_") for q in pngs) == 3, pngs


def t_up_to_date():
    """A map is drawn again when its grid, its smoothing or the code that draws it changed, when one of its files is gone,
    its last drawing was stopped or it is asked for; else it stays. The unsmoothed maps are the same under any smoothing,
    and another prefix has a folder of its own. A map that has nothing to show leaves no older one."""
    need_lamina()
    from matplotlib.figure import Figure
    from dtfelib import config, fieldmaps
    from dtfelib.cli import make_parser
    n = 16
    rng = np.random.default_rng(12)
    data, figs = TMP / "again", TMP / "againfig"
    d = data / "TNG50-4-Dark" / "snapdir_050"
    grids = {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
             "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0)}
    make(d, n, 0.5, grids, "ps_output", runlog="PS-DTFE run\n  grid : 16\n")
    make(d, n, 0.5, grids, "ps_mw", runlog="PS-DTFE run\n  grid : 16\n")
    old = config.LOCAL_FIGURES_ROOT, fieldmaps._CODE
    config.LOCAL_FIGURES_ROOT = str(figs)
    maps = ["density", "velocity", "divergence"]
    savefig = Figure.savefig

    def stopped(self, path, **kw):
        Path(path).write_bytes(b"half a file")
        raise KeyboardInterrupt

    def draw(*more, force=False):
        p = make_parser("")
        fieldmaps.add_map_args(p, maps)
        with redirect_stdout(io.StringIO()):
            return fieldmaps.draw_snapshot(p.parse_args(["--sim", "TNG50-4-Dark", "--data-root", str(data), *more]), 50, maps, force)

    def run(*more, force=False):
        before = {q: q.stat().st_mtime_ns for q in figs.rglob("*.png")} if figs.is_dir() else {}
        k = draw(*more, force=force)
        now = {q: q.stat().st_mtime_ns for q in figs.rglob("*.png")}
        new = sorted({q.name.split("_xy")[0] for q, t in now.items() if before.get(q) != t and "_xy_" in q.name})
        assert k == 3 * len(new), (k, new)
        return new
    try:
        assert run() == ["density", "divergence", "velocity"] and run() == []
        assert run(force=True) == ["density", "divergence", "velocity"]
        assert run("--smooth-mpc", "2") == ["density_smooth2Mpc"] and run("--smooth-mpc", "2") == [] and run() == []
        assert run("--prefix", "ps_mw") == ["density", "divergence", "velocity"] and run() == []
        assert sorted(q.name for q in (figs / "TNG50-4-Dark").iterdir()) == ["ps", "ps_mw"]
        (grids["a_vel"] * 2).tofile(str(d / "ps_output.a_vel"))
        assert run() == ["divergence", "velocity"] and run() == []
        (grids["a_den"] * 1).tofile(str(d / "ps_output.a_den"))            # written again, and the arrows' weights
        assert run() == ["density", "velocity"]
        extra = TMP / "drawing.py"
        extra.write_text("1")
        fieldmaps._CODE = [*old[1], extra]
        assert run() == ["density", "divergence", "velocity"] and run() == []
        for kind in ("png", "pdf"):
            next((figs / "TNG50-4-Dark/ps").rglob(f"density_xz_plane_*.{kind}")).unlink()
            assert draw() == 1 and draw() == 0, kind
        was = {q: q.read_bytes() for q in figs.rglob("*.p*") if q.suffix in (".png", ".pdf")}
        Figure.savefig = stopped
        try:
            draw(force=True)
        except KeyboardInterrupt:
            Figure.savefig = savefig
        assert {q: q.read_bytes() for q in figs.rglob("*.p*")} == was
        assert draw() == 1 and draw() == 0
        maps[:] = ["streams"]
        for top, count in ((2.0, 3), (0.0, 0)):
            np.full((n, n, n), top, np.float32).tofile(str(d / "ps_output.a_streams"))
            assert draw() == count and len(list(figs.rglob("streams_*"))) == 2 * count, top
        assert draw() == 0
    finally:
        Figure.savefig = savefig
        config.LOCAL_FIGURES_ROOT, fieldmaps._CODE = old
    t = table(d, "--estimator", "ps", "--smooth-mpc", "2", "--fields", "density", name="mpc.h5")
    want = table(d, "--estimator", "ps", "--smooth", repr(2 / (BOX / n)), "--fields", "density", name="cells.h5")
    assert np.array_equal(t["density_0"], want["density_0"]) and t["@smooth_cells"] == want["@smooth_cells"]


def t_arrows():
    """--quiver-step: the maps' arrows (block means of the slice's in-plane velocity, a mass-weighted run's density
    weights, the blocks' centres, half the 95th percentile of the lengths as the scale); plot_velocity draws them, the fastest
    last, none longer than ARROW_LENGTH blocks, about 64 a side."""
    need_lamina()
    from dtfelib import fieldmaps as P
    from dtfelib import FieldSet
    from dtfelib import figures as style
    n, step = 20, 8                                             # 20 = 2 x 8 + 4: remainder blocks at the edge
    assert [P.arrow_step(m) for m in (16, 64, 256, 512, 2048)] == [1, 1, 4, 8, 32]
    starts = np.arange(0, n, step)
    blocks = lambda plane: np.add.reduceat(np.add.reduceat(plane, starts, axis=0), starts, axis=1)      # noqa: E731
    centres = (starts + np.minimum(starts + step, n)) / 2 * BOX / n
    rng = np.random.default_rng(6)
    for weighted, log in ((True, "PS-DTFE run\n  grid : 20\n"), (False, "  velocity moments : volume-weighted\n")):
        d = TMP / f"arrows{int(weighted)}" / "snapdir_033"
        make(d, n, 1.0, {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
                         "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0)}, "ps_output", runlog=log)
        t = table(d, "--estimator", "ps", "--quiver-step", str(step), name=f"arrows{weighted}.h5")
        assert ("weight_0" in t) == weighted, sorted(t)
        fs = FieldSet(d, method="ps")
        vel, den = fs.load("velocity"), fs.density(units="mean")
        seen, old_save = [], style.save_figure
        style.save_figure = lambda fig, path, **kw: seen.append(fig.axes[0].collections[0])
        try:
            for k in (0, 1, 2):
                w = middle(den if weighted else np.ones_like(den), k).astype(float)
                Uq, Vq = ((blocks(w * middle(vel[..., c], k)) / blocks(w)).T for c in range(3) if c != k)
                mag = np.sqrt(Uq ** 2 + Vq ** 2)
                for got, want, what in ((t[f"quiver_u_{k}"], Uq, "U"), (t[f"quiver_v_{k}"], Vq, "V"),
                                        (t[f"quiver_x_{k}"], centres, "x"), (t[f"quiver_y_{k}"], centres, "y"),
                                        (t[f"quiver_mag_{k}"], mag, "mag")):
                    assert np.allclose(got, want, rtol=1e-12, atol=1e-12 * np.abs(want).max()), (k, weighted, what)
                assert abs(t[f"@quiver_scale_{k}"] - np.percentile(mag, 95) * 0.5) <= 1e-12 * np.abs(mag).max(), k
                seen.clear()
                P.plot_velocity(t, k, BOX, 1.0, TMP / "v.png")
                q, order, top = seen[0], np.argsort(mag, axis=None, kind="stable"), np.percentile(mag, 99.5)
                length, block = np.hypot(q.U, q.V) / q.scale, step * BOX / n
                assert np.array_equal(np.ma.getdata(q.get_array()), t[f"quiver_mag_{k}"].ravel()[order]), k
                assert np.allclose(np.arctan2(q.V, q.U), np.arctan2(Vq, Uq).ravel()[order], atol=1e-9), k
                assert np.allclose(length, P.ARROW_LENGTH * block * np.minimum(mag.ravel()[order] / top, 1), rtol=1e-9), k
        finally:
            style.save_figure = old_save


def t_ps_raw_fields():
    """plot_PS_DTFE's raw fields (whole cubes smoothed component by component before a magnitude): the middle slices of streams, dispersion, the dispersion tensor's magnitude,
    |v|, the cube statistics (density, streams, |v|); the script draws the table."""
    need_lamina()
    from scipy.ndimage import gaussian_filter
    from dtfelib import FieldSet
    n, sm = 24, 1.5
    rng = np.random.default_rng(8)
    data = TMP / "psraw"
    d = data / "TNG50-4-Dark" / "snapdir_067"
    grids = {"a_den": np.exp(smooth_random(rng, n, 1, 0.8, np.float64)).astype(np.float32),
             "a_streams": np.abs(smooth_random(rng, n, 1, 2.0, np.float32, offset=1.5)),
             "a_velDisp": np.abs(smooth_random(rng, n, 1, 400.0, np.float32)),
             "a_velDispTensor": smooth_random(rng, n, 6, 200.0, np.float32),
             "a_vel": smooth_random(rng, n, 3, 300.0, np.float32, 2.0)}
    make(d, n, 0.5, grids, "ps_output")
    fields = ["density", "streams", "dispersion", "dispersion_tensor", "velmag"]
    t = table(d, "--estimator", "ps", "--smooth", repr(sm), "--stats", "--fields", *fields, name="psraw.h5")
    assert sorted(t["@fields"]) == sorted(fields), t["@fields"]
    fs = FieldSet(d, method="ps")

    def smooth(f):
        return gaussian_filter(f, sigma=sm, mode="wrap")

    def each(f):
        out = np.empty_like(f)
        for c in range(f.shape[-1]):
            out[..., c] = smooth(f[..., c])
        return out
    dens = smooth(fs.density(units="mean"))
    streams = smooth(fs.load("streams"))
    disp = smooth(fs.load("dispersion"))
    tens = each(fs.load("dispersion_tensor"))
    xx, xy, xz, yy, yz, zz = [tens[..., i] for i in range(6)]
    dmag = np.sqrt(xx ** 2 + yy ** 2 + zz ** 2 + 2 * (xy ** 2 + xz ** 2 + yz ** 2))
    vel = each(fs.load("velocity"))
    vmag = np.sqrt((vel ** 2).sum(axis=-1))
    tol = 2e-6
    for stem, cube in (("streams", streams), ("velDisp", disp), ("velDispMag", dmag), ("velMag", vmag)):
        for k in (0, 1, 2):
            a, b = t[f"{stem}_{k}"], middle(cube, k)
            assert a.shape == b.shape, (stem, k, a.shape, b.shape)
            assert np.allclose(a, b, rtol=tol, atol=tol * np.abs(b).max()), (stem, k, float(np.abs(a - b).max()))
    for attr, want in (("density_min", dens.min()), ("density_max", dens.max()), ("density_mean", dens.mean()),
                       ("streams_max", streams.max()), ("streams_mean", streams.mean()), ("velMag_mean", vmag.mean())):
        assert abs(t["@" + attr] - float(want)) <= tol * abs(float(want)), (attr, t["@" + attr], float(want))
    # the shares of the volume and of each slice: 2 streams or more, and touched by a fold at all (lamina convergence's two)
    for end, of in (("", streams), *((f"_{k}", middle(streams, k)) for k in (0, 1, 2))):
        pre = "streams_slice" if end else "streams"
        multi, touched = np.mean(of >= 2), np.mean(of > 1 + 1e-3)
        assert 0 < multi < touched, (multi, touched)
        assert abs(t[f"@{pre}_multi{end}"] - multi) <= 1.0 / of.size and abs(t[f"@{pre}_touched{end}"] - touched) <= 1.0 / of.size, (end, multi, touched)
        if end:
            assert abs(t[f"@streams_slice_max{end}"] - float(of.max())) <= tol * float(of.max())
    assert "@streams_multi_percent" not in t
    said = subprocess.run([str(LAMINA), "slices", str(d), "-o", str(TMP / "said.h5"), "--estimator", "ps", "--smooth", repr(sm), "--fields", "streams"],
                          capture_output=True, text=True, timeout=300).stderr
    assert f"multi-stream (2 or more) {100 * t['@streams_multi']:.4g}% of the volume, touched by a fold {100 * t['@streams_touched']:.4g}%" in said, said
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_PS_DTFE.py"), "--sim", "TNG50-4-Dark",
                        "--data-root", str(data), "--snap", "67", "--estimator", "ps", "--smooth", repr(sm)],
                       capture_output=True, text=True, timeout=300, cwd=REPO,
                       env={**os.environ, "LAMINA_FIGURES_ROOT": str(TMP / "psfig")})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    for of, pre, end in (("volume", "streams", ""), ("slice", "streams_slice", "_0")):
        shares = f"{100 * t[f'@{pre}_multi{end}']:.2f}% of the {of} multi-stream (2 or more), {100 * t[f'@{pre}_touched{end}']:.2f}% touched by a fold"
        assert shares in p.stdout, (shares, p.stdout[-1500:])
    from dtfelib import fieldmaps                   # a table of an older lamina: its one share by what it was
    assert fieldmaps._shares({"@streams_multi_percent": 33.97}, "streams", "volume") == "33.97% of the volume touched by a fold"
    pngs = sorted((TMP / "psfig").rglob("*.png"))
    assert len(pngs) == 15 and {q.parents[1] for q in pngs} == {TMP / "psfig/TNG50-4-Dark/ps/slices/snapshot_067_z0.50"}, pngs


def t_raw_fields_unsmoothed():
    """The components of a magnitude are read together and the density once for its slices and its statistics: the same
    values as whole cubes in the grids' own precision, a cell with a NaN velocity included."""
    need_lamina()
    from scipy.ndimage import gaussian_filter
    from dtfelib import FieldSet
    n = 22
    rng = np.random.default_rng(12)
    for dtype, snap in ((np.float32, 68), (np.float64, 69)):
        d = TMP / "psraw1" / f"snapdir_{snap:03d}"
        vel = smooth_random(rng, n, 3, 300.0, dtype, 2.0)
        vel[n // 2, 3, 5, 1] = np.nan
        vel[4, n // 2, 6] = 0
        rho = np.exp(smooth_random(rng, n, 1, 0.8, np.float64))
        grids = {"a_den": (rho / rho.mean() * 39.7).astype(dtype), "a_velDispTensor": smooth_random(rng, n, 6, 200.0, dtype), "a_vel": vel}
        make(d, n, 0.5, grids, "ps_output", runlog="PS-DTFE run\n  grid : 22\n")      # an older run: mass-weighted
        fs = FieldSet(d, method="ps")
        v2 = (fs.load("velocity") ** 2)
        speed = np.sqrt(v2[..., 0] + v2[..., 1] + v2[..., 2])
        t2 = fs.load("dispersion_tensor") ** 2
        mag = np.sqrt((t2[..., 0] + t2[..., 3] + t2[..., 5]) + 2 * (t2[..., 1] + t2[..., 2] + t2[..., 4]))
        assert speed.dtype == mag.dtype == dtype
        dens = fs.density(units="mean")
        for sm in (0.0, 1.7):
            smoothed = gaussian_filter(dens, sm, mode="wrap") if sm else dens
            for threads in ("1", "3"):
                t = table(d, "--estimator", "ps", "--smooth", repr(sm), "--stats", "--threads", threads, "--fields", "density",
                          "velocity", *(() if sm else ("dispersion_tensor", "velmag")), name="raw1.h5")
                for k in (0, 1, 2):
                    if not sm:
                        assert np.array_equal(t[f"velMag_{k}"], middle(speed, k), equal_nan=True), ("velMag", k)
                        assert np.array_equal(t[f"velDispMag_{k}"], middle(mag, k)), ("velDispMag", k)
                    assert np.array_equal(t[f"density_{k}"], middle(smoothed, k)), ("density", sm, k)
                    assert np.array_equal(t[f"weight_{k}"], middle(dens, k)), ("weight", sm, k)
                assert t["density_0"].dtype == dtype
                assert sm or np.isnan(t["velMag_0"]).sum() == 1 and np.isnan(t["@velMag_mean"]), t["@velMag_mean"]
                assert (t["@density_min"], t["@density_max"]) == (float(smoothed.min()), float(smoothed.max())), sm
                assert abs(t["@density_mean"] / float(smoothed.mean()) - 1) < 1e-12 or dtype == np.float32 and abs(
                    t["@density_mean"] / float(smoothed.mean()) - 1) < 3e-7, (t["@density_mean"], float(smoothed.mean()))


for name, fn in (("standard DTFE, float32: density (smoothed or not), velocity, divergence, shear to the last bit", t_dtfe_float32),
                 ("float64 grids, a density in physical units", t_float64_physical),
                 ("PS-DTFE: mean-flow derivatives derived, written, stored; mass-weighted arrows; a face-gradient run", t_ps),
                 ("--fields, missing grids, errors", t_subsets_and_errors),
                 ("plot_DTFE.py draws the table", t_script),
                 ("a map is drawn again only when its grid, its smoothing or its code changed, or on --force", t_up_to_date),
                 ("the maps' arrows from the table: block means of the plane's velocity, weighted", t_arrows),
                 ("plot_PS_DTFE's raw fields: whole-cube smoothing, magnitudes, statistics; the script",
                  t_ps_raw_fields),
                 ("the raw fields unsmoothed, read once: numpy's own values, NaN velocities, 1 and 3 threads",
                  t_raw_fields_unsmoothed)):
    check(name, fn)
raise SystemExit(summary())
