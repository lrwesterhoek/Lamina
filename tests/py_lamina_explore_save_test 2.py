"""The Qt app's Save (Luuk's choice 29; src/app/explore_save.cc, python/plot/plot_explore_figure.py), driven offscreen
on made-up runs: the Save options are figsave's (the same defaults, ranges, presets and words), the dialog's presets and
what it enables, the file name offered, the values written as .npy and .csv as explore_save.save_values writes them,
the figure's data (the plane, range and overlays on screen), the figures the script draws in every format and kind
(full resolution = the screen's pixels), a PNG as on screen, a picture too large refused, the figure grid, and the
voids' CSV beside a saved map.
Usage:  python3 tests/py_lamina_explore_save_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import csv
import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_save_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N = 16
BOX = 35.0

import figsave as FS  # noqa: E402


def snapshot(path, z):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        hd = f.create_group("Header")
        hd.attrs["BoxSize"] = BOX * 1000
        hd.attrs["Redshift"] = z
        hd.attrs["Time"] = 1.0 / (1.0 + z)
        hd.attrs["HubbleParam"] = 0.6774


def grid(path, n, ncomp, rng):
    x = np.indices((n,) * 3).astype(float) * (2 * np.pi / n)
    base = sum(np.sin((i + 1) * x[i] + 0.3 * i) for i in range(3))
    a = base[..., None] * (1 + np.arange(ncomp)) if ncomp > 1 else base
    a = (a + 0.3 * rng.standard_normal(a.shape) + 2.5).astype(np.float32)
    path.write_bytes(a.tobytes())
    return a


def build():
    rng = np.random.default_rng(5)
    g = {}
    for snap, z in ((3, 2.0), (4, 1.5)):
        sd = TMP / "data" / "TNG50-3-Dark" / f"snapdir_{snap:03d}"
        snapshot(sd / f"combined_{snap:03d}.hdf5", z)
        for sfx, nc in (("a_den", 1), ("a_vel", 3)):
            g[(snap, sfx)] = grid(sd / f"ps_output.{sfx}", N, nc, rng)
    return g


G = build()


def void_run():
    """A 32^3 density with underdense blobs in a periodic 50 Mpc box (as the tab test's)."""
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


def steps(*st, dirs=()):
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": list(st)}))
    args = [str(APP), "--root", str(TMP / "data")]
    for d in dirs:
        args += ["--dir", str(d)]
    p = subprocess.run(args + ["--explore-steps", str(f)], capture_output=True, text=True, timeout=900,
                       env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen",
                            "LAMINA_ANALYSIS_CACHE": str(TMP / "cache")})
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def mine(o):
    """figsave.options plus the app's own keys (critical points; the flow lines' width and the overlays named in the
    title, python/plot/figsave.py's), as the app keeps them."""
    out = FS.options(o)
    out["critical"] = o["critical"] if isinstance(o.get("critical"), bool) else True
    fw = o.get("flow_width")
    ok = isinstance(fw, (int, float)) and not isinstance(fw, bool) and np.isfinite(fw)
    out["flow_width"] = float(min(max(fw, 0.1), 2.0)) if ok else 0.5
    out["title_overlays"] = o["title_overlays"] if isinstance(o.get("title_overlays"), bool) else False
    return out


def same(a, b):
    assert set(a) == set(b), (sorted(set(a) ^ set(b)))
    for k in a:
        assert a[k] == b[k] and type(a[k]) is type(b[k]) or (isinstance(a[k], float) and a[k] == b[k]), (k, a[k], b[k])


def t_options():
    cases = [{}, {"dpi": 5000, "width": -3, "pad": 9, "font_scale": 0.1}, {"dpi": 150.7, "format": "jpeg"},
             {"kind": "full", "unit": "mpc_h", "voids": 1, "title": False, "nonsense": 3},
             {"dpi": True, "width": 800, "width_unit": "px", "margins": "pad", "pad": 0.25, "critical": False},
             {"title_text": "My map", "title_for": "x", "font_scale": 2},
             {"flow_width": 7, "title_overlays": True}, {"flow_width": 0.25, "title_overlays": 1}]
    st = [{"tab": 5}]
    for c in cases:
        st.append({"save_dialog": {"options": c, "accept": False}})
    for name in ("standard", "publication", "bare", "slide"):       # (the app's Bare image leaves out critical points)
        st += [{"save_dialog": {"options": {**FS.preset(name), "critical": name != "bare"}, "accept": False}},
               {"save_info": True}]
    d = steps(*st)
    for c, got in zip(cases, d[:len(cases)]):
        want = mine(c)
        same({k: v for k, v in got["save_options"].items()}, want)
    for i, name in enumerate(("standard", "publication", "bare", "slide")):
        dlg, info = d[len(cases) + 2 * i], d[len(cases) + 2 * i + 1]
        assert dlg["dialog"]["preset"] == name, (name, dlg["dialog"]["preset"])
        want = FS.describe(FS.preset(name))
        assert info["describe"] == want, (info["describe"], want)
    return f"{len(cases)} option sets, 4 presets"


def t_dialog():
    d = steps({"tab": 5},
              {"save_dialog": {"options": {}, "set": {"preset": "bare"}, "accept": True}},
              {"save_dialog": {"set": {"preset": "publication"}, "accept": True}},
              {"save_dialog": {"set": {"dpi": 450}, "accept": False}},
              {"save_dialog": {"set": {"margins": "none", "match": True}, "accept": False}},
              {"save_dialog": {"set": {"title_edit": "A title"}, "accept": True}},
              {"save_info": True})
    bare = d[0]
    want = mine(FS.preset("bare"))
    want["critical"] = False
    same(bare["save_options"], want)
    en = bare["dialog"]["enabled"]
    assert not en["dpi"] and not en["title"] and not en["unit"] and en["save"], en
    assert bare["dialog"]["note"].startswith(f"Full resolution: the map alone, {N} × {N} pixels"), bare["dialog"]["note"]
    pub = d[1]
    assert pub["dialog"]["preset"] == "publication" and pub["save_options"]["format"] == "pdf", pub["dialog"]
    assert pub["save_options"]["dpi"] == 300 and pub["save_options"]["serif"], pub["save_options"]
    assert d[2]["dialog"]["preset"] == "custom" and not d[2]["accepted"], d[2]["dialog"]["preset"]
    assert d[2]["save_options"]["dpi"] == 300, "a cancelled dialog changed the options"
    assert "unresampled" in d[3]["dialog"]["note"] and not d[3]["dialog"]["enabled"]["dpi"], d[3]["dialog"]
    t = d[4]["save_options"]
    assert t["title_text"] == "A title" and t["title_for"] == d[5]["context"]["auto_title"], t
    return d[5]["context"]["auto_title"]


def t_stem_values():
    out = TMP / "values"
    out.mkdir(exist_ok=True)
    d = steps({"tab": 5}, {"set": {"contours": True}}, {"save_info": True},
              {"save": {"path": str(out / "v.npy")}}, {"save": {"path": str(out / "v.csv")}}, {"dump": True})
    stem = d[0]["stem"]
    pos = (N // 2 + 0.5) * BOX / N
    want = f"TNG50-3-Dark_density_z1.50_ps_output_grid{N}_yz-plane_x{pos:.2f}Mpc_smooth0_log_contours"
    assert stem == want, (stem, want)
    plane = G[(4, "a_den")][N // 2].astype(np.float64)          # [y, z]: rows along y
    v = np.load(out / "v.npy")
    np.testing.assert_array_equal(v, plane.T)
    cell = BOX / N
    xs = (np.arange(N) + 0.5) * cell
    X, Y = np.meshgrid(xs, xs)
    buf = io.StringIO()
    np.savetxt(buf, np.column_stack([X.ravel(), Y.ravel(), plane.T.ravel()]), delimiter=",",
               header="y_Mpc,z_Mpc,value", comments="", fmt="%.8g")
    assert (out / "v.csv").read_text() == buf.getvalue(), "the CSV differs from explore_save.save_values'"
    return stem


def t_bundle():
    b1, b2 = TMP / "b1", TMP / "b2"
    for b in (b1, b2):
        b.mkdir(exist_ok=True)
    d = steps({"tab": 5}, {"set": {"contours": True}, "dump": True}, {"save_bundle": {"dir": str(b1)}},
              {"set": {"field": "velocity", "component": "x", "vectors": True, "contours": False}, "dump": True},
              {"save_bundle": {"dir": str(b2), "options": {"kind": "full"}}})
    assert all(x.get("bundle", True) for x in d), [x.get("error") for x in d]
    d = [x for x in d if "map" in x]
    m = d[0]["map"]
    f = json.loads((b1 / "figure.json").read_text())
    p = f["panels"][0]
    np.testing.assert_array_equal(np.load(b1 / p["values"]), G[(4, "a_den")][N // 2].astype(np.float64).T)
    assert (p["lo"], p["hi"], p["log"], p["cmap"]) == (m["lo"], m["hi"], True, m["cmap"]), p
    assert p["ext"] == [0, BOX, 0, BOX] and p["names"] == ["y", "z"], (p["ext"], p["names"])
    levels = [c["level"] for c in p["overlay"]["contours"]]
    assert np.allclose(levels, m["contours"]["levels"]), (levels, m["contours"]["levels"])
    lines = sum(len(c["lines"]) for c in p["overlay"]["contours"])
    assert lines > 0 and len(p["overlay"]["labels"]) > 0, (lines, len(p["overlay"]["labels"]))
    # a log map's labels in the bar's units, log10 (choice 30)
    texts = {"%.3g" % v for v in levels}
    assert all(lb["text"] in texts for lb in p["overlay"]["labels"]), ([lb["text"] for lb in p["overlay"]["labels"]],
                                                                       texts)
    cell = BOX / N
    for c in p["overlay"]["contours"]:               # (a periodic map's lines may reach a little past its edges)
        for ln in c["lines"]:
            a = np.asarray(ln)
            assert (a >= -cell).all() and (a <= BOX + cell).all(), "a contour point outside the map"
    assert f["slice"]["text"] == f"x = {(N // 2 + 0.5) * BOX / N:.2f} Mpc" and f["hubble"] == 0.6774, f["slice"]
    assert "rgb" not in p, "a figure needs no pixels"
    g = json.loads((b2 / "figure.json").read_text())
    q = g["panels"][0]
    rgb = np.load(b2 / q["rgb"])
    assert rgb.shape == (N, N, 3) and rgb.ravel().tolist() == d[1]["map"]["rgb"], "the pixels are not the screen's"
    ar = q["overlay"]["arrows"]
    assert d[1]["map"]["arrows"]["count"] == len(ar["x"]) > 0 and ar["key"], (d[1]["map"]["arrows"], ar["key"])
    return f"{lines} contour lines, {len(ar['x'])} arrows"


def t_figures():
    out = TMP / "figs"
    out.mkdir(exist_ok=True)
    d = steps({"tab": 5},
              {"save": {"path": str(out / "a.png")}},
              {"save": {"path": str(out / "a.pdf")}},
              {"save": {"path": str(out / "a.svg")}},
              {"save": {"path": str(out / "a.tif")}},
              {"save": {"path": str(out / "w.png"), "options": {"width": 900, "width_unit": "px"}}},
              {"save": {"path": str(out / "full.png"), "options": {"kind": "full"}}},
              {"save": {"path": str(out / "bare.png"), "options": {"margins": "none", "match_data": True}}},
              {"save": {"path": str(out / "screen.png"), "how": "screen"}},
              {"save": {"path": str(out / "big.png"), "options": {"width": 90000, "width_unit": "px"}}},
              {"dump": True})
    from PIL import Image
    for k in range(8):
        assert d[k]["saved"], d[k]["message"]
    assert "PDF" in d[1]["message"] and "PNG" not in d[1]["message"], d[1]["message"]
    assert (out / "a.pdf").read_bytes()[:4] == b"%PDF" and b"<svg" in (out / "a.svg").read_bytes()[:400]
    assert Image.open(out / "a.tif").format == "TIFF"
    assert Image.open(out / "w.png").size[0] == 900, Image.open(out / "w.png").size
    rgb = np.asarray(d[-1]["map"]["rgb"], np.uint8).reshape(N, N, 3)
    for name in ("full.png", "bare.png"):
        im = np.asarray(Image.open(out / name).convert("RGB"))
        np.testing.assert_array_equal(im, rgb)
    assert Image.open(out / "screen.png").size[0] > 100
    big = d[8]
    assert not big["saved"] and "the figure would be" in big["message"], big["message"]
    assert not (out / "big.png").exists(), "a picture too large was replaced by the screen's"
    return Image.open(out / "a.png").size


def t_grid():
    out = TMP / "grid"
    out.mkdir(exist_ok=True)
    d = steps({"tab": 5}, {"set": {"contours": True}}, {"press": "grid_fill_z"}, {"set": {"grid_toggle": True}},
              {"save_info": True},
              {"save": {"path": str(out / "g.pdf")}},
              {"save": {"path": str(out / "full.png"), "options": {"kind": "full"}}},
              {"save": {"path": str(out / "bare.png"), "options": {"margins": "none", "match_data": True}}},
              {"save_bundle": {"dir": str(out), "options": {}}})
    from PIL import Image
    info = d[1]
    assert info["context"]["grid"] and info["context"]["pixels"] == [2 * N + 6, N], info["context"]
    assert info["stem"].endswith(f"figure-grid-1x2_yz-plane_x{(N // 2 + 0.5) * BOX / N:.2f}Mpc_smooth0_log_contours"), \
        info["stem"]
    for k in (2, 3, 4):
        assert d[k]["saved"], d[k]["message"]
    assert Image.open(out / "full.png").size == (2 * N + 6, N) and Image.open(out / "bare.png").size == (2 * N, N)
    f = json.loads((out / "figure.json").read_text())
    assert f["kind"] == "grid" and (f["rows"], f["cols"]) == (1, 2), f
    for p, snap in zip(f["panels"], (3, 4)):
        np.testing.assert_array_equal(np.load(out / p["values"]), G[(snap, "a_den")][N // 2].astype(np.float64).T)
    assert f["panels"][0]["lo"] == f["panels"][1]["lo"], "one range for one field (choice 27)"
    assert f["title"].startswith("slice normal to x at 53% of the box"), f["title"]
    for p in f["panels"]:                          # each panel's contour labels, in log10 (choice 30)
        ov = p["overlay"]
        texts = {"%.3g" % c["level"] for c in ov["contours"]}
        assert ov["labels"] and all(lb["text"] in texts for lb in ov["labels"]), (ov["labels"][:3], texts)
        e = p["ext"]
        assert all(e[0] <= lb["x"] <= e[1] and e[2] <= lb["y"] <= e[3] for lb in ov["labels"]), "a label off its panel"
    return info["stem"]


def t_voids_csv():
    root = void_run()
    out = TMP / "voids"
    out.mkdir(exist_ok=True)
    # the slice through the first void found (its centre's cell along x)
    pr = subprocess.run([str(LAMINA), "voids", str(root) + ".a_den", "--json", "--smooth-mpc", "3.2", "--cache-dir",
                         str(TMP / "cache" / "lamina")], capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    res = json.loads(pr.stdout.strip().splitlines()[-1])
    first = int(np.nonzero(res["distinct"])[0][0])
    at = int(np.floor(np.asarray(res["centres_mpc"], float).reshape(-1, 3)[first][0] / (50.0 / 32))) % 32
    d = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": 3.2, "void_shape": "sphere"}},
              {"set": {"index": at}},
              {"save": {"path": str(out / "m.png")}}, {"save": {"path": str(out / "only.csv"), "how": "voids"}},
              {"dump": True}, dirs=(root.parent,))
    assert d[1]["saved"] and "m_voids.csv" in d[1]["message"], d[1]["message"]
    text = (out / "only.csv").read_text()
    assert text == (out / "m_voids.csv").read_text()
    head, body = text.split("\n", 1)
    assert head.startswith("# ") and "sigma 3.2 Mpc" in head, head
    rows = list(csv.reader(io.StringIO(body)))
    cols = rows[0]
    assert cols[:5] == ["void", "x_mpc", "y_mpc", "z_mpc", "r_v_mpc"] and cols[-4:] == ["ell_a_mpc", "ell_b_mpc",
                                                                                         "ell_c_mpc", "r_ell_mpc"], cols
    ov = d[-1]["voids"]["overlay"]
    drawn = sorted({int(o[-1]) for kind in ("circles", "dashed", "ellipses") for o in ov[kind]}
                   | {int(m[2]) for m in ov["marks"]})
    assert [int(r[0]) for r in rows[1:]] == drawn, ([r[0] for r in rows[1:]], drawn)
    cen = np.asarray(res["centres_mpc"], float).reshape(-1, 3)
    for r in rows[1:]:
        assert np.allclose([float(v) for v in r[1:4]], cen[int(r[0])], rtol=1e-5), (r, cen[int(r[0])])
    return f"{len(rows) - 1} voids, columns {len(cols)}"


def t_flow_scale():
    """Flow lines take the same share of the map in a full-resolution file (4096 px) as in the figure with axes, at
    each Flow line width (Luuk 17 Dec: hairlines in the full-screen file at 25% and 50%, the heads large)."""
    import matplotlib
    matplotlib.use("Agg")
    import importlib.util
    import sys

    import matplotlib.pyplot as plt
    plot = str(REPO / "python" / "plot")         # the app's figure script
    sys.path.insert(0, plot)
    try:
        spec = importlib.util.spec_from_file_location("pef_flow", plot + "/plot_explore_figure.py")
        PEF = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(PEF)
    finally:
        sys.path.remove(plot)
    FSP = PEF.FS

    class UM:
        k = (1.0, 1.0)

        def x(self, v):
            return np.asarray(v)

        def y(self, v):
            return np.asarray(v)

    flow = {"groups": [{"segs": [0.1, 0.5, 0.9, 0.5], "alpha": 1.0, "colour": [1.0, 0.2, 0.2]}]}

    def thick(path):
        a = (plt.imread(str(path))[..., :3] * 255).astype(int)
        rows = np.where(((a[..., 0] - a[..., 1]) > 40).any(1))[0]
        return rows.max() - rows.min() + 1

    out = []
    for w in (0.25, 1.0):
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(np.zeros((8, 8)), extent=[0, 1, 0, 1], cmap="gray", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        PEF.draw_flow(ax, flow, UM(), 6.0, w)
        fig.savefig(str(TMP / "flow_fig.png"), dpi=400)
        fig.canvas.draw()
        side = ax.get_window_extent().width * 400 / fig.dpi
        plt.close(fig)
        share_fig = thick(TMP / "flow_fig.png") / side

        def ov(ax, w=w):
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            PEF.draw_flow(ax, flow, UM(), 6.0, w)
        FSP.write_pixels(TMP / "flow_full.png", np.zeros((4096, 4096, 3), np.uint8), "png", ov)
        share_full = thick(TMP / "flow_full.png") / 4096
        assert 0.7 < share_full / share_fig < 1.4, (w, share_full, share_fig)
        out.append(f"{w:g}: {share_full * 1000:.2f} vs {share_fig * 1000:.2f} per mille")
    return "; ".join(out)


check("the Save options: figsave's defaults, ranges and presets, the words describing them", t_options)
check("the Save options dialog: presets, what each kind enables, its note, a cancel keeps the options, a typed "
      "title", t_dialog)
check("the file name offered and the values as .npy and .csv (explore_save.save_values)", t_stem_values)
check("the figure's data: the plane, range, contour lines and labels, arrows; the screen's pixels", t_bundle)
check("figures: PNG, PDF, SVG, TIFF, a width in pixels, full resolution = the screen's pixels, PNG as on screen, a "
      "picture too large refused", t_figures)
check("the figure grid saved: figure, full resolution, no margins; its data", t_grid)
check("the voids' CSV beside a saved map and on its own", t_voids_csv)
check("flow lines the same share of the map in a full-resolution file as in the figure", t_flow_scale)
raise SystemExit(summary())
