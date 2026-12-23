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
import shutil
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


# the app with no Python at all; matplotlib's DejaVu fonts are the system's on Linux and the user site's on a Mac, and
# Windows has neither here
ALONE = {"PYTHON": "/nonexistent/python3"}
if os.name == "nt":
    import matplotlib
    ALONE["LAMINA_FIGURE_FONTS"] = str(Path(matplotlib.get_data_path()) / "fonts/ttf")


def native_svg():
    """Whether the app writes .svg itself: built with Qt SVG (the Makefile's LAMINA_HAVE_QTSVG; Homebrew's qt has it,
    Debian/Ubuntu need qt6-svg-dev). Without it an .svg save goes to the Python drawer, so the tests that run with no
    Python leave the SVG out."""
    return b"QSvgGenerator" in APP.read_bytes()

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


def steps(*st, dirs=(), env=None):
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
                            "LAMINA_ANALYSIS_CACHE": str(TMP / "cache"), **(env or {})})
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


def t_figures(env=None, sub="figs"):
    out = TMP / sub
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
              {"dump": True}, env=env)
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


def full_vector(pdf, svg, w, h):
    """A full-resolution PDF and SVG drawn by the app: a page of the picture at 100 dpi (exactly its size, as
    matplotlib's page is, though Qt writes whole points), the picture in it, the PDF still readable (svg None: an
    app without Qt SVG, the PDF only)."""
    import re
    b = pdf.read_bytes()
    assert b[:4] == b"%PDF" and b"/Image" in b, "no picture in the PDF"
    box = [float(v) for v in re.search(rb"/MediaBox\s*\[\s*([\d. ]+)\]", b).group(1).split()]
    assert abs(box[2] - w * 0.72) < 1e-3 and abs(box[3] - h * 0.72) < 1e-3, (box, w, h)
    xref = int(re.search(rb"startxref\s+(\d+)", b).group(1))
    assert b[xref:xref + 4] == b"xref", "the PDF's cross-reference table moved"
    if svg is None:
        return
    t = svg.read_text()
    m = re.search(r'<svg width="([\d.]+)pt" height="([\d.]+)pt"', t)
    assert m and abs(float(m.group(1)) - w * 0.72) < 1e-3 and abs(float(m.group(2)) - h * 0.72) < 1e-3, t[:200]
    assert "<image" in t, "no picture in the SVG"


def map_pixels(pdf):
    """The widest picture in a PDF figure, in pixels (the map, resampled at the save's dpi as matplotlib does, not
    at the PDF's own 72 dpi); a TrimBox, if any, is the page."""
    import re
    b = pdf.read_bytes()
    page = [float(v) for v in re.search(rb"/MediaBox\s*\[\s*([\d. ]+)\]", b).group(1).split()]
    trim = re.search(rb"/TrimBox\s*\[\s*([\d. ]+)\]", b)
    assert not trim or [float(v) for v in trim.group(1).split()] == page, (trim.group(0), page)
    widths = [int(w) for w in re.findall(rb"/Subtype\s*/Image[^>]*?/Width\s+(\d+)", b)]
    widths += [int(w) for w in re.findall(rb"/Width\s+(\d+)[^>]*?/Subtype\s*/Image", b)]
    assert widths, "no picture in the PDF"
    return max(widths)


def t_native():
    """The app's own drawer (src/app/figure_draw.cc, the default) with no Python at all: PNG and PDF, a
    width in pixels, full resolution and no margins = the screen's pixels (and as a PDF and an SVG), a picture too large refused, the figure as
    large as the script's; what it cannot draw goes to the script with the figure's data written for it."""
    out = TMP / "native"
    out.mkdir(exist_ok=True)
    alone = {"LAMINA_NATIVE_FIGURES": "1", **ALONE}
    svg = native_svg()
    d = steps({"tab": 5},
              {"save": {"path": str(out / "a.png")}},
              {"save": {"path": str(out / "a.pdf")}},
              {"save": {"path": str(out / "w.png"), "options": {"width": 900, "width_unit": "px"}}},
              {"save": {"path": str(out / "full.png"), "options": {"kind": "full"}}},
              {"save": {"path": str(out / "bare.png"), "options": {"margins": "none", "match_data": True}}},
              {"save": {"path": str(out / "big.png"), "options": {"width": 90000, "width_unit": "px"}}},
              {"dump": True},
              {"save": {"path": str(out / "full.pdf"), "options": {"kind": "full"}}},
              *([{"save": {"path": str(out / "full.svg"), "options": {"kind": "full"}}}] if svg else []), env=alone)
    from PIL import Image
    for k in list(range(5)) + [7] + ([8] if svg else []):
        assert d[k]["saved"] and "as the screen shows it" not in d[k]["message"], d[k]["message"]
    full_vector(out / "full.pdf", out / "full.svg" if svg else None, N, N)
    assert (out / "a.pdf").read_bytes()[:4] == b"%PDF"
    assert Image.open(out / "w.png").size[0] == 900, Image.open(out / "w.png").size
    rgb = np.asarray(d[6]["map"]["rgb"], np.uint8).reshape(N, N, 3)
    for name in ("full.png", "bare.png"):
        np.testing.assert_array_equal(np.asarray(Image.open(out / name).convert("RGB")), rgb)
    big = d[5]
    assert not big["saved"] and "the figure would be" in big["message"], big["message"]
    assert not (out / "big.png").exists()
    # the script's figure of the same map: the same size within a few pixels (matplotlib 3.11's layout, its own
    # fonts: no site matplotlibrc)
    rc = TMP / "mplrc"
    rc.mkdir(exist_ok=True)
    (rc / "matplotlibrc").write_text("")
    s = steps({"tab": 5}, {"save": {"path": str(out / "py.png")}}, {"save": {"path": str(out / "py.pdf")}},
              env={"LAMINA_NATIVE_FIGURES": "1", "LAMINA_TEST_NATIVE_UNSUPPORTED": "1", "MATPLOTLIBRC": str(rc)})
    assert s[0]["saved"] and s[1]["saved"], (s[0]["message"], s[1]["message"])
    # the map in a PDF at the save's dpi, as the script's
    mn, mp = map_pixels(out / "a.pdf"), map_pixels(out / "py.pdf")
    assert abs(mn - mp) <= max(2, 0.1 * mp), (mn, mp)
    wn, hn = Image.open(out / "a.png").size
    wp, hp = Image.open(out / "py.png").size
    assert abs(wn - wp) <= 8 and abs(hn - hp) <= 8, ((wn, hn), (wp, hp))
    # matplotlib's DejaVu fonts found in Python's user site (pip install --user, or a venv that sees it), the only copy
    # there is: the same figure (no system fonts on Linux through an empty fontconfig; a Mac has no DejaVu of its own)
    import matplotlib
    home, win = TMP / "home", TMP / "winpy"
    for site in (home / "Library/Python/3.99/lib/python/site-packages", win / "Lib/site-packages"):
        ttf = site / "matplotlib/mpl-data/fonts/ttf"
        ttf.mkdir(parents=True, exist_ok=True)
        for f in ("DejaVuSans.ttf", "DejaVuSerif.ttf"):
            shutil.copy(Path(matplotlib.get_data_path()) / "fonts/ttf" / f, ttf / f)
    (TMP / "fonts.conf").write_text(f'<?xml version="1.0"?><fontconfig><cachedir>{TMP / "fc"}</cachedir></fontconfig>')
    # and in the analysis Python's own folder when python.exe is at its top (Windows, the installer's Python too)
    for name, env in (("u", {"HOME": str(home)}), ("winpy", {"HOME": str(TMP / "nobody"), "PYTHON": str(win / "python.exe")})):
        u = steps({"tab": 5}, {"save": {"path": str(out / f"{name}.png")}},
                  env={"LAMINA_NATIVE_FIGURES": "1", "PYTHON": ALONE["PYTHON"], "FONTCONFIG_FILE": str(TMP / "fonts.conf"), **env})
        assert u[0]["saved"], u[0]["message"]
        assert Image.open(out / f"{name}.png").size == (wn, hn), (name, Image.open(out / f"{name}.png").size, (wn, hn))
    return f"native {wn}x{hn}, script {wp}x{hp}"



def t_native_grid():
    """The figure grid drawn by the app with no Python: separate panels (tight layout), a width in pixels, PDF, full
    resolution and no margins (the screen's pixels), merged panels and a nested zoom; as large as the script's."""
    out = TMP / "native_grid"
    out.mkdir(exist_ok=True)
    alone = ALONE
    svg = native_svg()
    rc = TMP / "mplrc"
    rc.mkdir(exist_ok=True)
    (rc / "matplotlibrc").write_text("")
    script = {"LAMINA_NATIVE_FIGURES": "0", "MATPLOTLIBRC": str(rc)}
    two = ({"tab": 5}, {"set": {"contours": True}}, {"press": "grid_fill_z"}, {"set": {"grid_toggle": True}})
    saves = [{"save": {"path": str(out / "g.png")}},
             {"save": {"path": str(out / "w.png"), "options": {"width": 800, "width_unit": "px"}}}]
    d = steps(*two, *saves, {"save": {"path": str(out / "g.pdf")}},
              {"save": {"path": str(out / "full.png"), "options": {"kind": "full"}}},
              {"save": {"path": str(out / "bare.png"), "options": {"margins": "none", "match_data": True}}},
              {"save": {"path": str(out / "full.pdf"), "options": {"kind": "full"}}},
              *([{"save": {"path": str(out / "full.svg"), "options": {"kind": "full"}}}] if svg else []),
              env=alone)
    from PIL import Image
    d = [x for x in d if "saved" in x]
    assert len(d) == 6 + svg and all(x["saved"] for x in d), [x["message"] for x in d]
    full_vector(out / "full.pdf", out / "full.svg" if svg else None, 2 * N + 6, N)
    assert (out / "g.pdf").read_bytes()[:4] == b"%PDF"
    assert Image.open(out / "full.png").size == (2 * N + 6, N) and Image.open(out / "bare.png").size == (2 * N, N)
    assert Image.open(out / "w.png").size[0] == 800, Image.open(out / "w.png").size
    py = out / "py"
    py.mkdir(exist_ok=True)
    s = steps(*two, *[{"save": {**x["save"], "path": str(py / Path(x["save"]["path"]).name)}} for x in saves],
              {"save": {"path": str(py / "g.pdf")}}, env=script)
    s = [x for x in s if "saved" in x]
    assert len(s) == 3 and all(x["saved"] for x in s), [x["message"] for x in s]
    # the panels' maps at the save's dpi (not the PDF's 72: a third as many pixels); within 10%, as matplotlib 3.10
    # gives a small grid's panels more room than 3.11, whose layout the app follows (152 against 161 pixels here)
    mn, mp = map_pixels(out / "g.pdf"), map_pixels(py / "g.pdf")
    assert abs(mn - mp) <= max(2, 0.1 * mp), (mn, mp)
    sizes = []
    for name in ("g.png", "w.png"):
        a, b = Image.open(out / name).size, Image.open(py / name).size
        assert abs(a[0] - b[0]) <= 8 and abs(a[1] - b[1]) <= 8, (name, a, b)
        sizes.append(f"{name} {a[0]}x{a[1]} (script {b[0]}x{b[1]})")
    # merged panels and a nested zoom (the squares and the lines between the panels)
    for kind, st in (("merged", ({"tab": 5}, {"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_t"},
                                 {"set": {"grid_merge": True}}, {"set": {"grid_toggle": True}})),
                     ("nested", ({"tab": 5}, {"set": {"grid_layout": "2x2"}}, {"set": {"grid_zoom": True}}))):
        n = [x for x in steps(*st, {"save": {"path": str(out / f"{kind}.png")}}, env=alone) if "saved" in x][0]
        p = [x for x in steps(*st, {"save": {"path": str(py / f"{kind}.png")}}, env=script) if "saved" in x][0]
        assert n["saved"] and p["saved"], (n["message"], p["message"])
        a, b = Image.open(out / f"{kind}.png").size, Image.open(py / f"{kind}.png").size
        assert abs(a[0] - b[0]) <= 8 and abs(a[1] - b[1]) <= 8, (kind, a, b)
        sizes.append(f"{kind} {a[0]}x{a[1]} (script {b[0]}x{b[1]})")
    return ", ".join(sizes)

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
check("the same figures by the Python script (LAMINA_NATIVE_FIGURES=0, and what the app cannot draw itself)",
      lambda: t_figures({"LAMINA_NATIVE_FIGURES": "0"}, "figs_py"))
check("the app's own drawer: PNG, PDF, a width in pixels, full resolution (PNG, PDF, SVG), too large refused, no "
      "Python needed; the script draws what it cannot", t_native)
check("the figure grid saved: figure, full resolution, no margins; its data", t_grid)
check("the figure grid drawn by the app itself: separate panels, a width, PDF, full resolution (PNG, PDF, SVG), no "
      "margins, merged, a nested zoom; as large as the script's", t_native_grid)
check("the voids' CSV beside a saved map and on its own", t_voids_csv)
check("flow lines the same share of the map in a full-resolution file as in the figure", t_flow_scale)
raise SystemExit(summary())
