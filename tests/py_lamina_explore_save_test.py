"""The Qt app's Save (Luuk's choice 29; src/app/explore_save.cc, python/plot/plot_explore_figure.py), driven offscreen
on made-up runs: the Save options are figsave's (the same defaults, ranges and presets), the dialog's presets and
what it enables, the file name offered, the values written as .npy and .csv as explore_save.save_values writes them,
the figure's data (the plane, range and overlays on screen), the figures the script draws in every format and kind
(full resolution = the screen's pixels), a PNG as on screen, a picture too large refused, the figure grid, and the
voids' CSV beside a saved map.
Usage:  python3 tests/py_lamina_explore_save_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import csv
import io
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, setup, slow_reads, summary

TMP = Path(setup("lamina_explore_save_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N = 16
BOX = 35.0
words = AppGolden("py_lamina_explore_save_test", TMP, mask=[(r"(too large:) \d+ [x×] \d+ pixels", r"\1 <size>")])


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
    grid(sd.parent / "snapdir_003" / "ps_output.a_velVort", N, 3, np.random.default_rng(6))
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
                       env=plain_env(TMP, LAMINA_REPO=REPO, LAMINA_ANALYSIS_CACHE=TMP / "cache", **(env or {})))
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
        words.say(f"Save options, the preset {name} in words", info["describe"])
    return f"{len(cases)} option sets, 4 presets"


def t_dialog():
    d = steps({"tab": 5},
              {"save_dialog": {"options": {}, "set": {"preset": "bare"}, "accept": True}},
              {"save_dialog": {"set": {"preset": "publication"}, "accept": True}},
              {"save_dialog": {"set": {"dpi": 450}, "accept": False}},
              {"save_dialog": {"set": {"kind_full": True}, "accept": False}},
              {"save_dialog": {"set": {"title_edit": "A title"}, "accept": True}},
              {"save_info": True}, {"save_dialog": {"options": {"margins": "none", "match_data": True}, "accept": False}},
              {"save_dialog": {"options": {"margins": "none"}, "accept": False}},
              {"save_dialog": {"options": {"dpi": 90}, "set": {"preset": "slide"}, "accept": False}},
              {"set": {"grid_toggle": True}}, {"save_dialog": {"options": {"margins": "none"}, "accept": False}},
              {"save_dialog": {"options": {"match_data": True, "width": 900, "width_unit": "px"}, "accept": False}})
    bare = d[0]
    want = mine(FS.preset("bare"))
    want["critical"] = False
    same(bare["save_options"], want)
    en = bare["dialog"]["enabled"]
    assert not en["dpi"] and not en["title"] and not en["unit"] and en["save"], en
    pub = d[1]
    assert pub["dialog"]["preset"] == "publication" and pub["save_options"]["format"] == "pdf", pub["dialog"]
    assert pub["save_options"]["dpi"] == 300 and pub["save_options"]["serif"], pub["save_options"]
    assert d[2]["dialog"]["preset"] == "custom" and not d[2]["accepted"], d[2]["dialog"]["preset"]
    assert d[2]["save_options"]["dpi"] == 300, "a cancelled dialog changed the options"
    assert not d[3]["dialog"]["enabled"]["dpi"], d[3]["dialog"]
    words.say("Save options, the note", [f"{name}: {x['dialog']['note']}" for name, x in
                                         zip(("bare image", "publication", "450 dpi", "full resolution"), d)])
    # Custom an entry only while it is the state; no margins is a choice for a map as for a figure grid
    named = ["standard", "publication", "bare", "slide"]
    assert [x["dialog"]["presets"] for x in d[:4]] == [named, named, named + ["custom"], named + ["custom"]], d[2]["dialog"]["presets"]
    match, plain, back, grid = (d[k]["dialog"] for k in (6, 7, 8, 9))
    margins = ["tight", "pad", "none"]
    for x in (match, plain):
        assert (x["options"]["kind"], x["options"]["margins"], x["margins"], x["preset"]) == ("figure", "none", margins, "custom"), x
        assert x["enabled"]["width"] and not (x["enabled"]["title"] or x["enabled"]["unit"]), x["enabled"]
    assert (back["preset"], back["presets"]) == ("slide", named), back
    assert (grid["options"]["kind"], grid["options"]["margins"], grid["margins"]) == ("figure", "none", margins), grid
    # (one pixel per cell: a number of pixels typed as well would do nothing)
    assert not d[10]["dialog"]["enabled"]["width"] and d[10]["dialog"]["options"]["width"] == 0, d[10]["dialog"]
    t = d[4]["save_options"]
    assert t["title_text"] == "A title" and t["title_for"] == d[5]["context"]["auto_title"], t
    words.say("a saved map, its own title", d[5]["context"]["auto_title"])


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
    b1, b2, b3, b4 = (TMP / b for b in ("b1", "b2", "b3", "b4"))
    for b in (b1, b2, b3, b4):
        b.mkdir(exist_ok=True)
    d = steps({"tab": 5}, {"set": {"contours": True}, "dump": True}, {"save_bundle": {"dir": str(b1)}},
              {"set": {"field": "velocity", "component": "x", "vectors": True, "contours": False}, "dump": True},
              {"save_bundle": {"dir": str(b2), "options": {"kind": "full"}}},
              {"set": {"field": "density"}, "dump": True}, {"save_bundle": {"dir": str(b4)}},
              {"select": str(TMP / "data" / "TNG50-3-Dark" / "snapdir_003" / "ps_output")},
              {"set": {"field": "vorticity"}, "dump": True}, {"save_bundle": {"dir": str(b3)}})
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
    assert f["hubble"] == 0.6774, f["hubble"]
    assert "rgb" not in p, "a figure needs no pixels"
    g = json.loads((b2 / "figure.json").read_text())
    q = g["panels"][0]
    rgb = np.load(b2 / q["rgb"])
    assert rgb.shape == (N, N, 3) and rgb.ravel().tolist() == d[1]["map"]["rgb"], "the pixels are not the screen's"
    ar = q["overlay"]["arrows"]
    assert d[1]["map"]["arrows"]["count"] == len(ar["x"]) > 0 and ar["key"], (d[1]["map"]["arrows"], ar["key"])
    assert "arrows" in dict(g["overlay_words"]), g["overlay_words"]
    over = json.loads((b4 / "figure.json").read_text())                # over the density: the same arrows of the velocity
    assert over["panels"][0]["overlay"]["arrows"] == ar and d[2]["map"]["arrows"] == d[1]["map"]["arrows"], d[2]["map"].get("arrows")
    vort = json.loads((b3 / "figure.json").read_text())["panels"][0]
    # the arrows' key in the field's own unit
    words.say("a saved map: its slice, its overlays in the title and the arrows' key", [
        f["slice"]["text"], *(w for x in (g, over) for _k, w in x["overlay_words"]),
        *(f"{name}: {re.sub('[0-9.]+', '#', x['overlay']['arrows']['key']['text'])}" for name, x in (("velocity", q), ("vorticity", vort)))])
    return f"{lines} contour lines, {len(ar['x'])} arrows"


def t_save_image():
    """Save image… saves what is on screen: the map, the figure grid, the 3D view; its dialog opens in the folder used last,
    the first time in 'explore' under the figures root (gone again when nothing is saved there)."""
    figs, other = TMP / "figures_first", TMP / "elsewhere"
    other.mkdir(exist_ok=True)
    d = steps({"tab": 5}, {"save_image": {"to": ""}}, {"save_image": {"to": str(other / "a.png")}}, {"save_image": {"to": "b.png"}},
              {"save_image": {"to": "values.npy"}}, {"set": {"grid_toggle": True}}, {"save_image": {"to": "grid.png"}},
              {"set": {"grid_toggle": False}}, {"set": {"view3d_toggle": True}}, {"wait3d": 60000}, {"save_image": {"to": "three.png"}},
              {"set": {"view3d_toggle": False}}, {"save_image": {"to": str(figs / "explore" / "c.png")}}, env={"LAMINA_FIGURES_ROOT": str(figs)})
    none, first, a, npy, grid, v3, last = (x for x in d if "start" in x)
    assert Path(none["start"]).parent == Path(first["start"]).parent == figs / "explore" and "message" not in none, none
    assert not (figs / "explore").exists() and (other / "a.png").is_file(), first
    assert "Not saved" in last["message"], last
    for x, name in ((a, "b.png"), (npy, "values.npy"), (grid, "grid.png"), (v3, "three.png")):
        assert Path(x["start"]).parent == other and (other / name).is_file(), x
    assert len({(other / n).read_bytes() for n in ("b.png", "grid.png", "three.png")}) == 3
    assert v3["filters"] == ["PNG image (*.png)"] and len(a["filters"]) == 7 and len(grid["filters"]) == 4, (v3, a, grid)
    return Path(v3["start"]).name


# no margins at a width of its own: the map alone, to the picture's edges
ALONE_AT = {"margins": "none", "width": 40 * N, "width_unit": "px"}
# and one pixel per cell at a size on paper (0.2 in by the 80 dpi found for it is a hair less than 16 pixels)
ALONE_MATCHED = {"margins": "none", "match_data": True, "width": 0.2, "width_unit": "in"}
LONG_TITLE = {"width": 600, "width_unit": "px", "title_text": "a title of many words, about twice as wide as the picture that is asked for"}


def map_alone(path, rgb):
    from PIL import Image
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    assert im.shape == (40 * N, 40 * N, 3), im.shape
    at = 40 * np.arange(N) + 20                  # each cell's middle, and the picture's very edges
    assert np.abs(im[np.ix_(at, at)] - rgb).max() <= 3, "not the map's colours"
    for edge, cells in ((im[0, at], rgb[0]), (im[-1, at], rgb[-1]), (im[at, 0], rgb[:, 0]), (im[at, -1], rgb[:, -1])):
        assert np.abs(edge - cells).max() <= 3, "a margin around the map"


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
              {"dump": True}, {"save": {"path": str(out / "alone.png"), "options": ALONE_AT}},
              {"save": {"path": str(out / "small.png"), "options": ALONE_MATCHED}}, env=env)
    from PIL import Image
    for k in range(8):
        assert d[k]["saved"], d[k]["message"]
    words.say(f"saved figures ({sub})", [x["message"] for x in d[:9]])
    assert (out / "a.pdf").read_bytes()[:4] == b"%PDF" and b"<svg" in (out / "a.svg").read_bytes()[:400]
    assert Image.open(out / "a.tif").format == "TIFF"
    assert Image.open(out / "w.png").size[0] == 900, Image.open(out / "w.png").size
    rgb = np.asarray(d[9]["map"]["rgb"], np.uint8).reshape(N, N, 3)
    for name in ("full.png", "bare.png"):
        im = np.asarray(Image.open(out / name).convert("RGB"))
        np.testing.assert_array_equal(im, rgb)
    map_alone(out / "alone.png", rgb)
    small = np.asarray(Image.open(out / "small.png").convert("RGB")).astype(int)
    assert small.shape == rgb.shape and np.abs(small - rgb).max() <= 3, small.shape
    assert Image.open(out / "screen.png").size[0] > 100
    big = d[8]
    assert not big["saved"], big["message"]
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
              {"save": {"path": str(out / "alone.png"), "options": ALONE_AT}},
              {"save": {"path": str(out / "small.png"), "options": ALONE_MATCHED}},
              {"save": {"path": str(out / "narrow.png"), "options": LONG_TITLE}},
              *([{"save": {"path": str(out / "full.svg"), "options": {"kind": "full"}}}] if svg else []), env=alone)
    from PIL import Image
    for k in list(range(5)) + [7, 8, 9, 10] + ([11] if svg else []):
        assert d[k]["saved"], d[k]["message"]
    words.say("saved figures, no Python here", [x["message"] for x in d[:6]])
    full_vector(out / "full.pdf", out / "full.svg" if svg else None, N, N)
    assert (out / "a.pdf").read_bytes()[:4] == b"%PDF"
    assert Image.open(out / "w.png").size[0] == 900, Image.open(out / "w.png").size
    rgb = np.asarray(d[6]["map"]["rgb"], np.uint8).reshape(N, N, 3)
    for name in ("full.png", "bare.png"):
        np.testing.assert_array_equal(np.asarray(Image.open(out / name).convert("RGB")), rgb)
    map_alone(out / "alone.png", rgb)
    small = np.asarray(Image.open(out / "small.png").convert("RGB")).astype(int)
    assert small.shape == rgb.shape and np.abs(small - rgb).max() <= 3, small.shape
    big = d[5]
    assert not big["saved"], big["message"]
    assert not (out / "big.png").exists()
    # the script's figure of the same map: the same size within a few pixels (matplotlib 3.11's layout, its own
    # fonts: no site matplotlibrc)
    rc = TMP / "mplrc"
    rc.mkdir(exist_ok=True)
    (rc / "matplotlibrc").write_text("")
    s = steps({"tab": 5}, {"save": {"path": str(out / "py.png")}}, {"save": {"path": str(out / "py.pdf")}},
              {"save": {"path": str(out / "py_narrow.png"), "options": LONG_TITLE}},
              env={"LAMINA_NATIVE_FIGURES": "1", "LAMINA_TEST_NATIVE_UNSUPPORTED": "1", "MATPLOTLIBRC": str(rc)})
    assert s[0]["saved"] and s[1]["saved"], (s[0]["message"], s[1]["message"])
    # the map in a PDF at the save's dpi, as the script's
    mn, mp = map_pixels(out / "a.pdf"), map_pixels(out / "py.pdf")
    assert abs(mn - mp) <= max(2, 0.1 * mp), (mn, mp)
    # a title far wider than the width typed: broken into lines, the map as large as without it
    (w1, h1), (w2, h2) = (Image.open(out / f).size for f in ("narrow.png", "py_narrow.png"))
    assert w1 == w2 == 600 and abs(h1 - h2) <= 30, ((w1, h1), (w2, h2))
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
                     ("nested", ({"tab": 5}, {"set": {"nested_layout": "2x2"}}, {"set": {"view": "nested"}}))):
        n = [x for x in steps(*st, {"save": {"path": str(out / f"{kind}.png")}}, env=alone) if "saved" in x][0]
        p = [x for x in steps(*st, {"save": {"path": str(py / f"{kind}.png")}}, env=script) if "saved" in x][0]
        assert n["saved"] and p["saved"], (n["message"], p["message"])
        a, b = Image.open(out / f"{kind}.png").size, Image.open(py / f"{kind}.png").size
        assert abs(a[0] - b[0]) <= 8 and abs(a[1] - b[1]) <= 8, (kind, a, b)
        sizes.append(f"{kind} {a[0]}x{a[1]} (script {b[0]}x{b[1]})")
    return ", ".join(sizes)

def t_vectors():
    """The velocity's arrows in a saved figure, one map, a figure grid's panels and a nested zoom, also without the option Arrows and
    flow lines: the app's drawing and the script's are the same picture, on white; the figure's data."""
    from PIL import Image
    out = TMP / "vectors"
    kinds = {"figure": {"arrows": False}, "full": {"kind": "full"}, "bare": {"margins": "none", "width": 480, "width_unit": "px"}}
    views = {"map": [], "grid": [{"press": "grid_fill_f"}, {"set": {"grid_layout": "1x2", "grid_0_3": "velocity", "grid_1_3": "density", "view": "grid"}}],
             "nested": [{"set": {"nested_layout": "1x2", "view": "nested"}}]}
    seen, said = {}, []
    rc = TMP / "mplrc"
    rc.mkdir(exist_ok=True)
    (rc / "matplotlibrc").write_text("")
    for who, env in (("app", ALONE), ("script", {"LAMINA_NATIVE_FIGURES": "0", "MATPLOTLIBRC": str(rc)})):
        st = [{"tab": 5}, {"set": {"field": "velocity", "axis": 2}}]
        for v, on in views.items():
            (out / who / v).mkdir(parents=True)
            st += [*on, {"save_bundle": {"dir": str(out / who / v)}},
                   *({"save": {"path": str(out / who / f"{v}-{k}.png"), "options": o}} for k, o in kinds.items())]
        d = steps(*st, env=env)
        assert all(x.get("saved", True) for x in d), [x["message"] for x in d if not x.get("saved", True)]
        for f in (out / who).glob("*.png"):
            seen[who, f.stem] = np.asarray(Image.open(f).convert("RGB")).astype(float)
    for v in views:
        for k in kinds:
            a, b = seen["app", f"{v}-{k}"], seen["script", f"{v}-{k}"]
            assert max(abs(p - q) for p, q in zip(a.shape, b.shape)) <= (0.01 * max(a.shape) if k == "figure" else 0), (v, k, a.shape, b.shape)
            assert (a.min(-1) > 250).mean() > 0.1, (v, k)
            if k != "figure":
                h, w = (m // 8 * 8 for m in a.shape[:2])
                a, b = (x[:h, :w].reshape(h // 8, 8, w // 8, 8, 3).mean((1, 3)) for x in (a, b))
                said.append(float(np.abs(a - b).mean()))
                assert said[-1] < 6, (v, k, said[-1])
    p = json.loads((out / "app" / "map" / "figure.json").read_text())["panels"][0]
    layer, = p["overlay"]["vectors"]
    assert "arrows" not in p["overlay"] and len(layer["x"]) == N * N == len(layer["colours"]) and layer["shaft"] > 0, list(p["overlay"])
    of = json.loads((out / "app" / "grid" / "figure.json").read_text())["panels"]
    assert [len(q["overlay"].get("vectors", [])) for q in of] == [1, 0], [list(q["overlay"]) for q in of]
    return "mean differences " + ", ".join(f"{x:.1f}" for x in said)


def t_vectors_shape():
    """The velocity's arrows of a box with unequal sides and of a part shown: their length in the saved figure, in every unit, kept
    inside the axes; a full-resolution picture large enough to see them, in a figure grid with an edge round them."""
    from PIL import Image
    n, out = 48, TMP / "vectors_shape"
    d, cube, flat = (out / q for q in ("box", "cube", "flat"))
    for q, sides in ((d, [0, 40, 0, 20, 0, 10]), (cube, [0, 40] * 3), (flat, [0, 40] * 2)):
        q.mkdir(parents=True)
        dim = len(sides) // 2
        x = np.indices((n,) * dim) * (2 * np.pi / n)
        np.stack([300 * np.sin(x[1]), 300 * np.cos(x[0]), 0 * x[0]][:dim], -1).astype(np.float32).tofile(q / "ps_output.a_vel")
        np.exp(2 * np.sin(3 * x[0]) + 2 * np.cos(4 * x[1])).astype(np.float32).tofile(q / "ps_output.a_den")
        (q / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": sides, "dim": dim, "periodic": False, "h": 0.7}))
    svg = native_svg()
    save = lambda f, **o: {"save": {"path": str(out / f), "options": o}}                        # noqa: E731
    bare = {"margins": "none", "width": 480, "width_unit": "px"}
    to = lambda f: {"save_bundle": {"dir": str(out / f)}}                                        # noqa: E731
    for f in ("whole", "part", "alone", "panel"):
        (out / f).mkdir()
    start, cubic, plane = ([{"tab": 5}, {"select": str(q / "ps_output")}, {"set": {"field": "velocity"}}, {"set": {"axis": 2}}] for q in (d, cube, flat))
    grid = [{"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_f"}, {"set": {"grid_0_3": "velocity", "grid_1_3": "density", "view": "grid"}}]
    r = steps(*start, to("whole"), {"zoom_view": 4.0}, to("part"), save("part.png", kind="full"), *([save("part.svg")] if svg else []),
              {"zoom_view": 0.01}, *grid, save("grid.png", kind="full"), dirs=(d,), env=ALONE)
    r += steps(*plane[:3], {"set": {"smooth": 3.0}}, to("alone"), *grid, {"set": {"grid_1_3": "velocity"}}, {"set": {"view": "map"}}, *cubic[1:],
               {"set": {"field": "density", "smooth": 3.0, "smooth3d": True}, "dump": True}, {"set": {"view": "grid"}}, to("panel"),
               dirs=(flat, cube), env=ALONE)
    assert [e["map"]["smooth3d"] for e in r if "map" in e] == [True], "the map smoothed in 3D"
    script = {"LAMINA_NATIVE_FIGURES": "0"}
    r += steps(*start, *(save(f"{u}.png", unit=u, **bare) for u in ("mpc", "mpc_h", "cells")), dirs=(d,), env=script)
    r += steps(*cubic, *grid, *(save(f"grid_{u}.png", unit=u, **bare) for u in ("mpc", "cells")), dirs=(cube,), env=script)
    assert all(e.get("saved", True) for e in r), [e["message"] for e in r if not e.get("saved", True)]
    for f in ("whole", "part"):
        p, = json.loads((out / f / "figure.json").read_text())["panels"]
        a, = p["overlay"]["vectors"]
        side = np.diff(np.unique(np.round(a["x"], 6)))[0]
        long = np.hypot(a["u"], a["v"]).max() / side
        assert (3.19 if f == "whole" else 2.5) < long < 3.201 and abs(a["shaft"] / side - 0.19) < 0.001, (f, side, long, a["shaft"])
    a, b, c = (np.asarray(Image.open(out / f"{u}.png").convert("RGB")).astype(float) for u in ("mpc", "mpc_h", "cells"))
    assert a.shape == b.shape and np.abs(a - b).mean() < 0.5, (a.shape, b.shape, np.abs(a - b).mean())
    assert all((q[:, -(q.shape[1] // 8):].min(-1) < 200).mean() > 0.1 for q in (a, b, c)), "arrows up to the edge"
    a, b = (np.asarray(Image.open(out / f"grid_{u}.png").convert("RGB")).astype(float) for u in ("mpc", "cells"))
    assert a.shape == b.shape and np.abs(a - b).mean() < 0.5, ("a figure grid", a.shape, b.shape, np.abs(a - b).mean())
    # a panel of a 2D run beside a map smoothed in 3D: smoothed as the run's own map
    alone, panel = (json.loads((out / f / "figure.json").read_text())["panels"][0]["overlay"]["vectors"][0] for f in ("alone", "panel"))
    assert len(alone["u"]) == len(panel["u"]) == n * n, (len(alone["u"]), len(panel["u"]))
    assert np.hypot(alone["u"], alone["v"]).max() > 1, "arrows"
    np.testing.assert_allclose([alone[k] for k in "xyuv"], [panel[k] for k in "xyuv"], atol=1e-6)
    size = Image.open(out / "part.png").size
    assert max(size) >= 2048, size
    g = np.asarray(Image.open(out / "grid.png").convert("RGB")).astype(int)
    edge = (np.abs(g - 150).max(-1) == 0)
    half = edge[0, :g.shape[1] // 2 - 6].mean(), edge[:, 0].mean()                               # (the arrows over it)
    assert min(half) > 0.3 and not edge[:, -1].any(), half
    if svg:
        text = (out / "part.svg").read_text()
        x0, y0, w, h = (float(v) for v in re.findall(r'<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"/>', text)[1])     # the frame
        # (each arrow a <path d=...>, since Qt 6.12 a <polygon points=...>; those of one colour can share a <g>)
        shapes = [q for g in re.findall(r'<g fill="#(?!000000|ffffff)[^>]*>(.*?)</g>', text, re.S)
                  for q in re.findall(r'<(?:path|polygon)\b[^>]*?\s(?:d|points)="([^"]+)"', g)]
        ends = [np.array(re.findall(r"(-?[\d.]+),(-?[\d.]+)", q), float) for q in shapes]
        assert len(ends) > 50 and all((q >= (x0 - 0.01, y0 - 0.01)).all() and (q <= (x0 + w + 0.01, y0 + h + 0.01)).all() for q in ends), len(ends)
    return f"part shown {size[0]} x {size[1]}"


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
    words.say("a saved figure grid, its title", f["title"])
    for p in f["panels"]:                          # each panel's contour labels, in log10 (choice 30)
        ov = p["overlay"]
        texts = {"%.3g" % c["level"] for c in ov["contours"]}
        assert ov["labels"] and all(lb["text"] in texts for lb in ov["labels"]), (ov["labels"][:3], texts)
        e = p["ext"]
        assert all(e[0] <= lb["x"] <= e[1] and e[2] <= lb["y"] <= e[3] for lb in ov["labels"]), "a label off its panel"
    return info["stem"]


def t_fine_grid():
    """A figure grid of maps with more cells than the figure has pixels, by the app and by the script: every bright line one
    cell wide is there; a class map has the classes' own colours, and 'match the data' the cells'."""
    from PIL import Image
    n, lines = 1024, np.arange(15, 1000, 30)
    d = TMP / "lines"
    d.mkdir(exist_ok=True)
    for k in (1, 2):
        rho, cls = np.ones((n, n), np.float32), np.full((n, n), 4, np.float32)
        rho[lines], cls[lines] = 1000, 8                     # (1 << 3: the classes' next)
        rho.tofile(d / f"p{k}.a_den")
        cls.tofile(d / f"p{k}.causticClass")
        (d / f"p{k}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 10, 0, 10], "dim": 2}))

    def runs(a):
        """the bright lines across a picture's middle row"""
        row = a[a.shape[0] // 2].astype(int).sum(axis=-1)
        on = np.concatenate([[False], row > row.min() + 0.25 * (row.max() - row.min())])
        return int((on[1:] & ~on[:-1]).sum())
    bare = {"margins": "none", "width": 900, "width_unit": "px"}
    for name, env in (("app", ALONE), ("script", {"LAMINA_NATIVE_FIGURES": "0"})):
        out = TMP / f"fine_{name}"
        out.mkdir(exist_ok=True)
        s = []
        for field, saves in (("density", {"grid": bare, "match": {"margins": "none", "match_data": True}}),
                             ("caustic_class", {"class": bare})):
            done = steps({"tab": 5}, {"select": str(d / "p1")}, {"set": {"field": field, "grid_layout": "1x2"}},
                         {"set": {"grid_toggle": True}},
                         *({"save": {"path": str(out / f"{k}.png"), "options": o}} for k, o in saves.items()), dirs=(d,), env=env)
            s += [x for x in done if "saved" in x]
        assert len(s) == 3 and all(x["saved"] for x in s), [x["message"] for x in s]
        pic = {k: np.asarray(Image.open(out / f"{k}.png").convert("RGB")) for k in ("grid", "match", "class")}
        assert pic["grid"].shape[1] == 900 and pic["match"].shape == (n, 2 * n, 3), {k: v.shape for k, v in pic.items()}
        got = [runs(pic["grid"][:, :450]), runs(pic["grid"][:, 450:]), runs(pic["match"][:, :n])]
        assert got == [len(lines)] * 3, (name, got)
        assert len(np.unique(pic["match"].reshape(-1, 3), axis=0)) == 2, "the cells were mixed"
        colours = np.unique(pic["class"][225:].reshape(-1, 3), axis=0)     # (below the panels' names)
        assert len(colours) == 2, (name, "colours that are no class's", colours[:5])


def t_ranges():
    """The colour bars of a nested zoom's figure: one for its panels, which have one range; the script draws one for each
    range a figure's data has."""
    import sys
    out = TMP / "ranges"
    out.mkdir(exist_ok=True)
    d = steps({"tab": 5}, {"set": {"range_mode": "slice", "nested_layout": "1x2", "grid_range_panel": True}},
              {"set": {"view": "nested"}, "dump": True}, {"save_bundle": {"dir": str(out), "options": {}}})
    f = json.loads((out / "figure.json").read_text())
    ranges = [(p["lo"], p["hi"]) for p in f["panels"]]
    grid = next(x["grid"] for x in d if "grid" in x)
    assert ranges[0] == ranges[1] == tuple(grid["bar"][:2]), (ranges, grid["bar"])
    # (the script, saying each bar's range)
    code = ("import sys, plot_explore_figure as P; from matplotlib.figure import Figure as F; bar = F.colorbar\n"
            "F.colorbar = lambda self, im, **kw: (print(*map(float, im.get_clim()), file=sys.stderr), bar(self, im, **kw))[1]\n"
            "raise SystemExit(P.main(sys.argv))")
    for hi in (ranges[0][1], ranges[0][1] - 0.5):
        f["panels"][1]["hi"] = hi
        (out / "figure.json").write_text(json.dumps(f))
        p = subprocess.run([sys.executable, "-c", code, str(out), str(out / "f.png")], capture_output=True, text=True, cwd=REPO / "python" / "plot")
        assert p.returncode == 0, p.stderr[-800:]
        bars = [tuple(map(float, ln.split())) for ln in p.stderr.splitlines()]
        assert bars == sorted({ranges[0], (ranges[1][0], hi)}, reverse=True), (bars, ranges, hi)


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
    assert d[1]["saved"], d[1]["message"]
    text = (out / "only.csv").read_text()
    assert text == (out / "m_voids.csv").read_text()
    head, body = text.split("\n", 1)
    assert head.startswith("# "), head
    words.say("a map saved with its voids: the message, the table's first line", [d[1]["message"], head])
    rows = list(csv.reader(io.StringIO(body)))
    cols = rows[0]
    assert cols[:5] == ["void", "x_mpc", "y_mpc", "z_mpc", "r_v_mpc"], cols
    assert cols[-5:] == ["ell_a_mpc", "ell_b_mpc", "ell_c_mpc", "r_ell_mpc", "r_v_raw08_mpc"], cols
    ov = d[-1]["voids"]["overlay"]
    drawn = sorted({int(o[-1]) for kind in ("circles", "dashed", "ellipses") for o in ov[kind]}
                   | {int(m[2]) for m in ov["marks"]})
    assert [int(r[0]) for r in rows[1:]] == drawn, ([r[0] for r in rows[1:]], drawn)
    cen = np.asarray(res["centres_mpc"], float).reshape(-1, 3)
    for r in rows[1:]:
        assert np.allclose([float(v) for v in r[1:4]], cen[int(r[0])], rtol=1e-5), (r, cen[int(r[0])])
        raw = res["raw08_mpc"][int(r[0])]
        assert r[-1] == "" if raw is None else abs(float(r[-1]) / raw - 1) < 1e-5, (r[-1], raw)
    return f"{len(rows) - 1} voids, columns {len(cols)}"


def t_colours_wait():
    """A map saved while its range is still being read, on screen in its plane's own colours: the figure waits for the range."""
    n, d = 64, TMP / "waits"
    d.mkdir()
    a = 1 + 0.2 * np.random.default_rng(2).random((n, n, n)) + 3 * np.abs(np.sin(np.arange(n) * np.pi / n))[:, None, None]
    for f in ("a_den", "a_streams"):
        a.astype(np.float32).tofile(d / f"ps_output.{f}")
    (d / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 50, 0, 50, 0, 50]}))
    env = {"LAMINA_CUBE_EAGER_BYTES": "1000", "LAMINA_NO_MMAP": "1", "LAMINA_NO_PRELOAD": "1", "LAMINA_NO_QUIET_WORK": "1", "LAMINA_NO_KEPT_RANGES": "1"}
    f = [TMP / f"waits{k}.png" for k in range(2)]
    st = {"tab": 5}, {"select": str(d / "ps_output")}, {"set": {"field": "streams"}, "no_wait": True}
    out = steps(*st, {"sleep": 60000, "until": "provisional", "no_wait": True, "dump": True}, {"save": {"path": str(f[0])}, "no_wait": True}, {"dump": True}, dirs=(d,),
                env={**env, "LAMINA_PROVISIONAL_BYTES": "0", **slow_reads(TMP, "waits/ps_output.a_streams", 8 * n * n * 4 / 4e6)})
    first, then = (x for x in out if "outputs" in x)
    steps(*st, {"dump": True}, {"save": {"path": str(f[1])}}, dirs=(d,), env={**env, "LAMINA_NO_PROVISIONAL": "1"})
    assert "provisional" in first["title"] and "provisional" not in then["title"], (first["title"], then["title"])
    assert f[0].read_bytes() == f[1].read_bytes(), "a map saved while its range was read is another figure"


def t_meanwhile():
    """A file is written beside the window: it holds what was on screen when it was saved, whatever is shown since; values
    saved meanwhile are written too, another figure is refused, and quitting finishes what is under way."""
    alone, busy = TMP / "alone", TMP / "meanwhile"
    for d in (alone, busy):
        d.mkdir(exist_ok=True)

    def save(folder, name, **kw):
        return {"save": {"path": str(folder / name)}, **kw}
    names = ("a.png", "a.csv", "b.npy", "b.png")
    at = {"set": {"index": 3}}
    said = steps({"tab": 5}, save(alone, "a.png"), save(alone, "a.csv"), at, save(alone, "b.npy"), save(alone, "b.png"))
    assert [x["message"].startswith("Saved") for x in said if "saved" in x] == [True] * 4, said
    now = {"no_wait": True}
    steps({"tab": 5}, save(busy, "a.png", **now), save(busy, "a.csv", **now), save(busy, "c.pdf", **now), {**at, **now},
          at, save(busy, "b.npy", **now), save(busy, "b.png", **now))
    for name in names:
        assert (alone / name).read_bytes() == (busy / name).read_bytes(), name
    assert not (busy / "c.pdf").exists(), "two figures at once"
    # what is drawn over the map as well, whatever becomes of it while the file is written
    root = str(void_run())
    show = [{"tab": 5}, {"select": root}, {"set": {"void_sigma": 3.2, "voids": True, "crit": True, "contours": True, "index": 9}}]
    flow = [{"tab": 5}, {"set": {"field": "velocity", "vectors": True, "flow_mode": "stream"}}]
    off = {"voids": False, "crit": False, "contours": False, "vectors": False, "flow_mode": ""}
    for k, on in enumerate((show, flow)):
        name, dirs = f"over{k}.png", (Path(root).parent,)
        assert steps(*on, save(alone, name), dirs=dirs)[-1]["saved"]
        for j, then in enumerate((off, {"index": 11})):
            change = [{"set": {w: v}, **now} for w, v in then.items() if j or w in on[-1]["set"]]
            steps(*on, save(busy, f"{j}{name}", **now), *change, dirs=dirs, env={"MALLOC_PERTURB_": "165"})
            assert (alone / name).read_bytes() == (busy / f"{j}{name}").read_bytes(), (name, then)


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


words.check("the Save options: figsave's defaults, ranges and presets, the words describing them", t_options, windows=None)
words.check("the Save options dialog: presets, what each kind enables, its note, a cancel keeps the options, a typed "
            "title", t_dialog, windows=None)
check("the file name offered and the values as .npy and .csv (explore_save.save_values)", t_stem_values)
check("Save image…: the map, the figure grid, the 3D view as they are on screen; the folder its dialog opens on", t_save_image)
words.check("the figure's data: the plane, range, contour lines and labels, arrows; the screen's pixels", t_bundle, windows=None)
words.check("figures: PNG, PDF, SVG, TIFF, a width in pixels, full resolution = the screen's pixels, PNG as on screen, a "
            "picture too large refused", t_figures, windows=None)
words.check("the same figures by the Python script (LAMINA_NATIVE_FIGURES=0, and what the app cannot draw itself)",
            lambda: t_figures({"LAMINA_NATIVE_FIGURES": "0"}, "figs_py"), windows=None)
words.check("the app's own drawer: PNG, PDF, a width in pixels, full resolution (PNG, PDF, SVG), too large refused, no "
            "Python needed; the script draws what it cannot", t_native, windows=None)
words.check("the figure grid saved: figure, full resolution, no margins; its data", t_grid, windows=None)
check("the figure grid drawn by the app itself: separate panels, a width, PDF, full resolution (PNG, PDF, SVG), no "
      "margins, merged, a nested zoom; as large as the script's", t_native_grid)
check("the velocity's arrows saved: a map, a figure grid, a nested zoom (the app and the script)", t_vectors)
check("the velocity's arrows saved of a box with unequal sides, of a part shown, in other units: their length and their size", t_vectors_shape)
check("the figure grid of maps finer than the figure: thin lines, classes, the data matched (the app and the script)", t_fine_grid)
check("the colour bars of a nested zoom's figure: one for each range", t_ranges)
words.check("the voids' CSV beside a saved map and on its own", t_voids_csv, windows=None)
check("a map saved while its range is read: the figure waits for it", t_colours_wait)
check("files saved while the window goes on: what was on screen when they were saved; quitting finishes them", t_meanwhile)
check("flow lines the same share of the map in a full-resolution file as in the figure", t_flow_scale)
raise SystemExit(summary())
