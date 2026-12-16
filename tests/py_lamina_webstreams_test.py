#!/usr/bin/env python3
"""'lamina webstreams' (stream multiplicity and caustic class by web class) against the Python plot_web_streams
computed it with (tests/_webstreams_ref.py: dtfelib.webstreams.environment_table), on synthetic PS-DTFE outputs:
  * a grid with known fractions: the classes (a label outside 0..3 is 'other'), the stream bins' edges and the hidden
    bit, the mass weights, the mean multiplicity, the fold (the mask's parity pair, s > 1 + tol or the hidden bit)
    and the collapse bins (the highest bit), cell by cell;
  * random grids at the bins' edges (labels at the rounding's halves, s at 1 +- tol, 3 + tol, 5 + tol, the hidden
    bits, float caustic masks): the T-web and the stored V-web tables equal the Python's to the last bit, with and
    without the hidden streams, the density and the caustic class, and for the unaveraged grids;
  * the mean flow's V-web derived from the velocity grid (float32 and float64) with the run log's --lambda-th: the
    classes as dtfelib's FieldSet.mean_field gives them, but for the cells the transforms' rounding moves across the
    threshold; a face-gradient run's stored grid;
  * errors: no streams grid, a truncated grid, bad options;
  * plot_web_streams draws the sums: its tables are the Python's.
Usage:  python3 tests/py_lamina_webstreams_test.py      (exit 0 = pass; ./lamina is built with 'make lamina')"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_webstreams_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "cache")
os.environ["LAMINA_ANALYSIS_CACHE"] = str(TMP / "pycache")
os.environ["LAMINA_FIGURES_ROOT"] = str(TMP / "figures")
BOX = 40.0


def need_lamina():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


def header(snapdir, n, z):
    import h5py
    snapdir.mkdir(parents=True, exist_ok=True)
    with h5py.File(snapdir / f"combined_{snapdir.name[-3:]}.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = BOX * 1000.0
        h.attrs["Redshift"] = z
        h.attrs["HubbleParam"] = 0.6774
        h.attrs["HFreeUnits"] = 1
        h.attrs["NumPart_ThisFile"] = np.array([0, n ** 3, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["MassTable"] = np.array([0, BOX ** 3 / n ** 3 * 10.0, 0, 0, 0, 0])


def write(snapdir, grids, prefix="ps_output", averaged=True):
    """grids: {name: array}; the PS file names (causticClass has no '_a' variant)."""
    suffix = {"tweb": "tweb", "vweb": "velVweb", "streams": "streams", "hidden": "hidden_streams", "density": "den",
              "caustic": "causticClass", "velocity": "vel", "div_streams": "velDivStreams"}
    for k, a in grids.items():
        avg = "a_" if averaged and k != "caustic" else ""
        np.ascontiguousarray(a).tofile(snapdir / f"{prefix}.{avg}{suffix[k]}")


def table(snapdir, *extra, name="t.h5"):
    from dtfelib import lamina
    from dtfelib import webstreams as ws
    out = TMP / name
    lamina.run("webstreams", snapdir, "-o", out, *extra, say=None)
    t = lamina.read_table(out)
    return ws.table_from_sums(t), t


def reference(web, streams, hidden=None, density=None, caustic=None):
    import _webstreams_ref as R
    return R.environment_table(web, streams, hidden=hidden, density=density, caustic_class=caustic)


def same(a, b):
    """Tables equal to the last bit (JSON: None where undefined)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def t_known():
    """t_webstreams of py_dtfelib_test (which tested the Python), on lamina's sums."""
    need_lamina()
    from dtfelib.io import CAUSTIC_PARITY_POS, CAUSTIC_PARITY_NEG, CAUSTIC_COLLAPSE, caustic_is_fold
    n = 8
    web = np.zeros((n, n, n), dtype=np.float32)
    web[2:4] = 1.0; web[4:6] = 2.0; web[6:] = 3.0           # two planes per class along axis 0
    web[0, 0, 0] = 7.0                                      # a label outside 0..3 -> 'other'
    streams = np.ones((n, n, n), dtype=np.float32)
    streams[0, :, :2] = 0.0                                 # empty cells in the void planes (16 cells)
    streams[1, 0, 0] = 1.0004                               # within the tolerance: single
    streams[2, :, 0] = 1.5                                  # a fractional averaged value: 1 < s <= 3 (8 cells)
    streams[4, 0, :] = 3.0                                  # 3.0 is in 1 < s <= 3 (8 cells)
    streams[4, 1, :] = 4.2                                  # 3 < s <= 5 (8 cells)
    streams[6, 0, :] = 9.0                                  # s > 5 (8 cells)
    hidden = np.zeros((n, n, n), dtype=np.float32)
    hidden[1, 1, 1] = 1.0                                   # bit 1 on a single cell: 'hidden multi'
    hidden[1, 1, 2] = 2.0                                   # bit 2 only: still single
    density = np.ones((n, n, n), dtype=np.float32)
    density[:2] = 0.5
    density[6:] = 4.0
    density[2, 0, 0] = 3.0                                  # the wall's fold cell (s = 1.5) heavier
    density[6, 0, 0] = 8.0                                  # the node's k=3 cell (s = 9) too
    cc = np.zeros((n, n, n), dtype=np.int32)
    cc[2, 0, 0] = CAUSTIC_PARITY_POS | CAUSTIC_PARITY_NEG | CAUSTIC_COLLAPSE[1]    # a fold, k = 1
    cc[2, 0, 1] = CAUSTIC_PARITY_POS | CAUSTIC_COLLAPSE[0]                         # one parity: no fold, k = 0
    cc[6, 0, 0] = CAUSTIC_COLLAPSE[3] | CAUSTIC_COLLAPSE[1]                        # k = 3 (the highest bit wins)
    d = TMP / "known" / "snapdir_050"
    header(d, n, 0.5)
    write(d, {"tweb": web, "streams": streams, "hidden": hidden, "density": density,
              "caustic": cc.astype(np.float32)})
    t, raw = table(d, "--web", "tweb", name="known.h5")
    assert raw["@with_caustic"] == 1 and raw["@mass_weighted"] == 1 and raw["@web"] == "T-web", raw
    assert same(t, reference(web, streams, hidden, density, cc)), "the Python's table"
    c = t["classes"]
    assert list(c) == ["void", "wall", "filament", "node", "other"], list(c)
    assert c["other"]["cells"] == 1 and c["void"]["cells"] == 2 * 64 - 1 and c["wall"]["cells"] == 128
    assert abs(sum(e["volume_fraction"] for e in c.values()) - 1.0) < 1e-12
    assert abs(sum(e["mass_fraction"] for e in c.values()) - 1.0) < 1e-12
    v = c["void"]["stream_bins"]
    assert abs(v["empty"]["volume"] - 15 / 127) < 1e-12 and abs(v["single"]["volume"] - 111 / 127) < 1e-12
    assert abs(v["hidden multi"]["volume"] - 1 / 127) < 1e-12 and v["s > 5"]["volume"] == 0.0
    assert c["other"]["stream_bins"]["empty"]["volume"] == 1.0
    w = c["wall"]["stream_bins"]
    assert abs(w["1 < s <= 3"]["volume"] - 8 / 128) < 1e-12 and abs(w["single"]["volume"] - 120 / 128) < 1e-12
    f = c["filament"]["stream_bins"]
    assert abs(f["1 < s <= 3"]["volume"] - 8 / 128) < 1e-12 and abs(f["3 < s <= 5"]["volume"] - 8 / 128) < 1e-12
    assert abs(c["node"]["stream_bins"]["s > 5"]["volume"] - 8 / 128) < 1e-12
    d64 = density.astype(np.float64)
    wcls = np.where((web >= 0) & (web <= 3), np.rint(web), 4)
    total_m = float(d64.sum())
    for name, lab in (("void", 0), ("wall", 1), ("node", 3)):
        assert abs(c[name]["mass_fraction"] - d64[wcls == lab].sum() / total_m) < 1e-9, name
    wall, node, void = wcls == 1, wcls == 3, wcls == 0
    assert abs(c["wall"]["stream_bins"]["1 < s <= 3"]["mass"] - d64[wall & (streams == 1.5)].sum() / d64[wall].sum()) < 1e-9
    assert abs(c["node"]["mean_streams"] - (8 * 9.0 + 120) / 128) < 1e-9
    assert abs(c["node"]["mean_streams_mass"] - (d64[node] * streams[node]).sum() / d64[node].sum()) < 1e-9
    gfold = caustic_is_fold(cc, streams=streams, hidden=hidden)
    assert abs(c["wall"]["fold_fraction"]["volume"] - 8 / 128) < 1e-12 and abs(c["void"]["fold_fraction"]["volume"] - 1 / 127) < 1e-12
    assert abs(c["wall"]["fold_fraction"]["mass"] - d64[wall & gfold].sum() / d64[wall].sum()) < 1e-12
    assert abs(c["void"]["fold_fraction"]["mass"] - d64[void & gfold].sum() / d64[void].sum()) < 1e-12
    cb = c["wall"]["collapse"]
    assert abs(cb["k=1"]["volume"] - 1 / 128) < 1e-12 and abs(cb["k=0"]["volume"] - 1 / 128) < 1e-12
    assert abs(cb["k=1"]["mass"] - 3.0 / d64[wall].sum()) < 1e-12
    assert abs(c["node"]["collapse"]["k=3"]["volume"] - 1 / 128) < 1e-12
    # the bins' edges and the hidden bit, cell by cell: one plane of 13 cells
    s_ = np.array([1.0, 1.5, 0.0, 1.0 - 4e-4, np.nextafter(np.float32(1), np.float32(0)), 0.5, 2 / 3, 3.0005, 3.002, 5.0,
                   5.0005, 5.002, 1.0], np.float32)
    h_ = np.array([3.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0], np.float32)
    want = [2, 3, 0, 1, 1, 0, 0, 3, 4, 4, 4, 5, 1]
    for i, (s1, h1, b) in enumerate(zip(s_, h_, want)):
        one = TMP / "edge" / f"snapdir_{i:03d}"
        header(one, 1, 0.0)
        write(one, {"tweb": np.zeros((1, 1, 1), np.float32), "streams": np.full((1, 1, 1), s1, np.float32),
                    "hidden": np.full((1, 1, 1), h1, np.float32), "density": np.ones((1, 1, 1), np.float32)})
        tt, raw = table(one, "--web", "tweb", name=f"edge{i}.h5")
        got = int(np.flatnonzero(raw["cells"][0])[0])
        assert got == b, (i, float(s1), float(h1), got, b)


def random_grids(n, seed, dtype=np.float32):
    rng = np.random.default_rng(seed)
    web = rng.integers(0, 4, size=(n, n, n)).astype(np.float32)
    pick = rng.random((n, n, n))
    web[pick < 0.02] = 7.0
    web[(pick >= 0.02) & (pick < 0.04)] = 3.5                 # rint: 4, 'other'
    web[(pick >= 0.04) & (pick < 0.06)] = 2.5                 # rint (half to even): 2
    web[(pick >= 0.06) & (pick < 0.08)] = -0.4                # 0
    web[(pick >= 0.08) & (pick < 0.09)] = -0.6                # -1: 'other'
    choices = np.array([0.0, 1.0, 1.0004, 0.9996, 1.0011, 0.9989, 1.5, 3.0, 3.0005, 3.0011, 5.0, 5.0005, 5.0011, 7.0,
                        2.0, 4.0], np.float32)
    streams = choices[rng.integers(0, len(choices), size=(n, n, n))]
    streams += (rng.random((n, n, n)) < 0.3) * rng.random((n, n, n)).astype(np.float32) * 6.0
    hidden = rng.integers(0, 4, size=(n, n, n)).astype(np.float32)
    density = np.exp(rng.normal(size=(n, n, n))).astype(dtype)
    caustic = rng.integers(0, 64, size=(n, n, n)).astype(np.float32)
    vweb = rng.integers(0, 4, size=(n, n, n)).astype(np.float32)
    return web, streams, hidden, density, caustic, vweb


def t_random_exact():
    need_lamina()
    n = 24
    web, streams, hidden, density, caustic, vweb = random_grids(n, 5)
    d = TMP / "rand" / "snapdir_067"
    header(d, n, 0.2)
    write(d, {"tweb": web, "vweb": vweb, "streams": streams, "hidden": hidden, "density": density, "caustic": caustic})
    t, _ = table(d, "--web", "tweb", name="r1.h5")
    assert same(t, reference(web, streams, hidden, density, caustic)), "T-web"
    t, raw = table(d, "--web", "vweb", "--ps-gradient", "stored", name="r2.h5")
    assert raw["@vweb_source"] == "stored" and raw["@derived"] == 0, raw
    assert same(t, reference(vweb, streams, hidden, density, caustic)), "stored V-web"
    # without the caustic class, then without the hidden streams and the density
    (d / "ps_output.causticClass").unlink()
    t, raw = table(d, "--web", "tweb", name="r3.h5")
    assert raw["@with_caustic"] == 0 and same(t, reference(web, streams, hidden, density)), "no caustic class"
    (d / "ps_output.a_hidden_streams").unlink()
    (d / "ps_output.a_den").unlink()
    (d / "ps_output.a_vel").write_bytes(np.zeros((n, n, n, 3), np.float32).tobytes())   # the grid size from the velocity
    t, raw = table(d, "--web", "tweb", name="r4.h5")
    assert raw["@mass_weighted"] == 0 and same(t, reference(web, streams)), "no hidden streams, no density"
    # the unaveraged grids, a float64 density
    web2, streams2, hidden2, density2, caustic2, _ = random_grids(n, 6, dtype=np.float64)
    r = TMP / "raw" / "snapdir_067"
    header(r, n, 0.2)
    write(r, {"tweb": web2, "streams": streams2, "hidden": hidden2, "density": density2, "caustic": caustic2},
          averaged=False)
    t, raw = table(r, "--web", "tweb", "--raw", name="r5.h5")
    assert raw["@averaged"] == 0 and same(t, reference(web2, streams2, hidden2, density2, caustic2)), "raw, float64"
    # a larger grid: the order of the sums over many cells
    n3 = 64
    w3, s3, h3, d3, c3, _ = random_grids(n3, 7)
    b = TMP / "big" / "snapdir_067"
    header(b, n3, 0.2)
    write(b, {"tweb": w3, "streams": s3, "hidden": h3, "density": d3, "caustic": c3})
    t, _ = table(b, "--web", "tweb", name="r6.h5")
    assert same(t, reference(w3, s3, h3, d3, c3)), "64^3"


def smooth_velocity(n, seed, amp, dtype):
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3):
        f = gaussian_filter(rng.standard_normal((n, n, n)), 2.0, mode="wrap")
        out.append(amp * f / f.std())
    return np.stack(out, axis=-1).astype(dtype)


def t_mean_field():
    need_lamina()
    from dtfelib import FieldSet
    for dtype, seed in ((np.float32, 11), (np.float64, 12)):
        n = 32
        web, streams, hidden, density, caustic, _ = random_grids(n, seed)
        d = TMP / f"mf{np.dtype(dtype).itemsize}" / "snapdir_050"
        header(d, n, 0.5)
        write(d, {"tweb": web, "streams": streams, "hidden": hidden, "density": density.astype(dtype),
                  "velocity": smooth_velocity(n, seed, 250.0, dtype)})
        (d / "ps_output.runlog").write_text("  ./PS-DTFE snap out --lambda-th 0.3 --grid 32\n  ... --lambda-th 0.15\n")
        fs = FieldSet(d, method="ps")
        assert abs(fs.lambda_th - 0.15) < 1e-15, fs.lambda_th
        ref_web = fs.load("vweb", mean_field=True)
        counts = np.bincount(ref_web.astype(np.int64).ravel(), minlength=4)
        assert (counts > n ** 3 // 100).all(), counts                         # every class populated
        t, raw = table(d, "--web", "vweb", name=f"mf{seed}.h5")
        assert raw["@derived"] == 1 and raw["@vweb_source"] == "mean-field" and abs(raw["@lambda_th"] - 0.15) < 1e-15, raw
        ref = reference(ref_web, streams, hidden, density.astype(dtype))
        moved = sum(abs(t["classes"][k]["cells"] - ref["classes"][k]["cells"]) for k in ref["classes"])
        limit = 0 if dtype == np.float64 else max(2, n ** 3 // 5000)
        assert moved <= limit, (dtype, moved, {k: (t["classes"][k]["cells"], ref["classes"][k]["cells"]) for k in ref["classes"]})
        if moved == 0:
            assert same(t, ref), dtype
        print(f"    {np.dtype(dtype).name}: {moved} of {n ** 3} cells in another class than the Python's")
    # a face-gradient run (its divergence of the streams beside the grids): the stored V-web, the mean flow's
    vweb = np.random.default_rng(3).integers(0, 4, size=(n, n, n)).astype(np.float32)
    write(d, {"vweb": vweb, "div_streams": np.zeros((n, n, n), np.float32)})
    t, raw = table(d, "--web", "vweb", name="face.h5")
    assert raw["@derived"] == 0 and raw["@vweb_source"] == "mean-field", raw
    assert same(t, reference(vweb, streams, hidden, density.astype(np.float64))), "face-gradient run"


def t_errors():
    need_lamina()
    n = 8
    d = TMP / "err" / "snapdir_050"
    header(d, n, 0.5)
    write(d, {"tweb": np.zeros((n, n, n), np.float32), "density": np.ones((n, n, n), np.float32)})
    p = subprocess.run([str(LAMINA), "webstreams", str(d), "-o", str(TMP / "e.h5"), "--web", "tweb"],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "no streams grid" in p.stderr, (p.returncode, p.stderr)
    write(d, {"streams": np.ones((n, n, n), np.float32)})
    (d / "ps_output.a_tweb").write_bytes(b"\0" * 100)
    p = subprocess.run([str(LAMINA), "webstreams", str(d), "-o", str(TMP / "e.h5"), "--web", "tweb"],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "lamina webstreams:" in p.stderr, (p.returncode, p.stderr)
    p = subprocess.run([str(LAMINA), "webstreams", str(d), "-o", str(TMP / "e.h5"), "--web", "vweb"],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "velocity" in p.stderr, (p.returncode, p.stderr)      # nothing to derive it from
    for bad in (["--web", "xweb"], ["--ps-gradient", "both"]):
        p = subprocess.run([str(LAMINA), "webstreams", str(d), "-o", str(TMP / "e.h5"), *bad], capture_output=True,
                           text=True)
        assert p.returncode == 2, (bad, p.returncode, p.stderr)


def t_script():
    need_lamina()
    n = 16
    data = TMP / "data"
    sim = data / "TNG50-4-Dark"
    tabs = {}
    for snap, z, seed in ((50, 0.5, 21), (99, 0.0, 22)):
        d = sim / f"snapdir_{snap:03d}"
        header(d, n, z)
        web, streams, hidden, density, caustic, vweb = random_grids(n, seed)
        write(d, {"tweb": web, "vweb": vweb, "streams": streams, "hidden": hidden, "density": density,
                  "caustic": caustic, "velocity": smooth_velocity(n, seed, 250.0, np.float32)})
        tabs[z] = (web, vweb, streams, hidden, density, caustic)
    out = TMP / "fig"
    for grad in ("stored", "mean-field"):
        p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_web_streams.py"), "--sim", "TNG50-4-Dark",
                            "--data-root", str(data), "--snaps", "50", "99", "--out", str(out), "--ps-gradient", grad],
                           capture_output=True, text=True, timeout=300, cwd=REPO)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    names = sorted(q.name for q in out.iterdir())
    for z in ("0.00", "0.50"):
        for w in ("tweb", "vweb", "vweb_stored"):
            assert f"web_streams_{w}_z{z}.json" in names and f"web_streams_{w}_z{z}.png" in names, (w, z, names)
    for z, (web, vweb, streams, hidden, density, caustic) in tabs.items():
        for w, grid in (("tweb", web), ("vweb_stored", vweb)):
            got = json.loads((out / f"web_streams_{w}_z{z:.2f}.json").read_text())
            ref = json.loads(json.dumps(reference(grid, streams, hidden, density, caustic)))
            got = {k: got[k] for k in ref}
            assert same(got, ref), (w, z)
    assert "single_stream_vs_z_tweb.png" in names or any(q.startswith("single_stream_vs_z_tweb") for q in names), names


check("a grid with known fractions: classes, stream bins and their edges, the hidden bit, mass weights, fold and "
      "collapse bins (and the Python's table)", t_known)
check("random grids at the bins' edges: T-web and stored V-web tables equal the Python's, with and without hidden "
      "streams, density and caustic class, unaveraged float64", t_random_exact)
check("the mean flow's V-web from the velocity grid (float32, float64; the run log's --lambda-th) as FieldSet's; a "
      "face-gradient run's stored grid", t_mean_field)
check("no streams grid, a truncated grid, no velocity for the mean-field V-web exit 1; bad options 2", t_errors)
check("plot_web_streams draws lamina's sums: its tables (T-web, stored V-web) are the Python's", t_script)
raise SystemExit(summary())
