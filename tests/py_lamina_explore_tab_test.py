"""The Qt app's Explore tab (src/app/explore_tab.cc, explore_canvas.cc; lamina-app --explore-steps), driven offscreen
on made-up runs: the tab shows its map in place of the run panel and lists the runs; the first map is the latest
snapshot's density at the middle x slice, its plane the grid's plane and its colours those `lamina explore view`
gives for the colour range of the whole cube (16 slices, choice 20); the arrow keys step slices (shift: 10) and fields,
not in a number field and not on another tab; smoothing is entered in Mpc (choice 21), a slab is the mean of k slices
(choice 24), a comparison with a coarser run block-averages the finer one onto the coarser cells (choice 23), the
readout names the cell under the mouse, the velocity's arrows are mass-weighted, contour lines are drawn, a 2D run
and the Runs tab's Explore button open their outputs.
Usage:  python3 tests/py_lamina_explore_tab_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import re
import shutil
import site
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from _app_golden import AppGolden, outline, plain_env
from _harness import REPO, Skip, check, setup, slow_reads, summary

TMP = Path(setup("lamina_explore_tab_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N, NC = 16, 8                  # the fine and the coarse run's grids
BOX = 35.0                     # Mpc
words = AppGolden("py_lamina_explore_tab_test", TMP, mask=[(r"\b[\d.]+ ?(ms|s)\b", "<time>")])


def snapshot(path, box_kpc=BOX * 1000, z=1.5, h=0.6774):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        hd = f.create_group("Header")
        hd.attrs["BoxSize"] = box_kpc
        hd.attrs["Redshift"] = z
        hd.attrs["Time"] = 1.0 / (1.0 + z)
        hd.attrs["HubbleParam"] = h


def grid(path, n, ncomp=1, dim=3, rng=None, kind="smooth"):
    shape = (n,) * dim + ((ncomp,) if ncomp > 1 else ())
    if kind == "streams":
        a = (1 + 2 * (rng.random(shape) < 0.2)).astype(np.float32)
    else:
        x = np.indices((n,) * dim).astype(float) * (2 * np.pi / n)
        base = sum(np.sin((i + 1) * x[i] + 0.3 * i) for i in range(dim))
        a = base[..., None] * (1 + np.arange(ncomp)) if ncomp > 1 else base
        a = (a + 0.3 * rng.standard_normal(a.shape) + 2.5).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(a.tobytes())
    return a


def build():
    rng = np.random.default_rng(11)
    root = TMP / "data"
    g = {}
    for snap, z in ((3, 2.0), (4, 1.5)):
        sd = root / "TNG50-3-Dark" / f"snapdir_{snap:03d}"
        snapshot(sd / f"combined_{snap:03d}.hdf5", z=z)
        for prefix, n in (("ps_output", N), ("ps_coarse", NC)):
            for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1)):
                g[(snap, prefix, sfx)] = grid(sd / f"{prefix}.{sfx}", n, nc, rng=rng,
                                              kind="streams" if "streams" in sfx else "smooth")
    c1 = TMP / "custom"
    g["plane"] = grid(c1 / "plane.a_den", 32, dim=2, rng=rng)
    grid(c1 / "plane.a_vel", 32, 2, dim=2, rng=rng)
    grid(c1 / "plane.a_streams", 32, dim=2, rng=rng, kind="streams")
    (c1 / "plane.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 10, 0, 10], "dim": 2,
                                                   "redshift": 0.5}))
    return root, c1, g


ROOT, CUSTOM, G = build()
SNAP4 = ROOT / "TNG50-3-Dark" / "snapdir_004"
FINE, COARSE = str(SNAP4 / "ps_output"), str(SNAP4 / "ps_coarse")


def need():
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")


def steps(*st, dirs=(CUSTOM,), env=None, root=ROOT, log=None):
    need()
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": list(st)}))
    args = [str(APP), "--root", str(root)]
    for d in dirs:
        args += ["--dir", str(d)]
    # (an empty home: the app lists what is in ~/Lamina and ~/DTFE-output too)
    p = subprocess.run(args + ["--explore-steps", str(f)], capture_output=True, text=True, timeout=600,
                       env=plain_env(TMP, HOME=TMP / "home", PYTHONUSERBASE=site.getuserbase(),
                                     LAMINA_ANALYSIS_CACHE=TMP / "cache", **(env or {})))
    assert p.returncode == 0, p.stderr[-2000:]
    if log is not None:
        log.append(p.stderr)
    return json.loads(p.stdout)


def view(req):
    p = subprocess.run([str(LAMINA), "explore", "view"], input=json.dumps([req]), capture_output=True, text=True,
                       check=True)
    return json.loads(p.stdout)[0]


def numbers(text):
    """The numbers in a text of the app's."""
    return [float(v) for v in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", text.replace("−", "-"))]


def plane_of(m):
    return np.array([np.nan if v is None else v for v in m["plane"]], float)


def cube_range(a, log=True, clip=0.0):
    """The colour range of the whole cube: 16 x slices at (j + 1/2) n / 16 (lamina's range_planes), cells <= 0
    left out of a log scale, the clip percentiles."""
    n = a.shape[0]
    k = min(n, 16)
    idx = sorted({min(n - 1, int((j + 0.5) * n / k)) for j in range(k)})
    v = np.concatenate([a[i].astype(float).ravel() for i in idx])
    if log:
        v = np.log10(v[v > 0])
    v = v[np.isfinite(v)]
    return float(np.percentile(v, clip)), float(np.percentile(v, 100 - clip))


def t_open():
    d = steps({"tab": 5, "dump": True})[0]
    assert d["tab"] == 4 and d["right"] == "explore", (d["tab"], d["right"])
    assert d["outputs"] == 5, d["outputs"]                  # 2 snapshots x 2 runs + the 2D one
    assert d["output"] == FINE, d["output"]                 # the latest snapshot, its phase-space run
    m = d["map"]
    assert (m["field"], m["axis"], m["index"], m["thickness"]) == ("density", 0, N // 2, 1), m
    a = G[(4, "ps_output", "a_den")]
    np.testing.assert_array_equal(plane_of(m), a[N // 2].astype(float).ravel())
    assert m["cube_range"] and m["log"], m
    lo, hi = cube_range(a)
    assert abs(m["lo"] - lo) < 1e-9 and abs(m["hi"] - hi) < 1e-9, (m["lo"], m["hi"], lo, hi)
    # the picture: the plane transposed, its last column on top, coloured as lamina explore view does
    img = a[N // 2].astype(float).T[::-1].ravel()
    c = view({"op": "colorize", "values": img.tolist(), "cmap": m["cmap"], "log": True, "clip_lo": 0.0,
              "clip_hi": 100.0, "symmetric": False, "vrange": [m["lo"], m["hi"]]})
    assert m["rgb"] == c["rgb"], "colours differ from lamina explore view"
    assert (m["w"], m["h"]) == (N, N)
    words.say("Explore opened: the output, its line, the map's title", [d["output_title"], d["info"], d["title"]])


def cut(o):
    """The tabs in a widget dump, taken out of it: each page's text and tooltip, its page."""
    if isinstance(o, dict) and o.get("kind") == "tabs":
        pages, o["pages"] = o["pages"], []
        return [(p["text"], [p["tip"]] if p["tip"] else [], p["page"]) for p in pages]
    for x in o.values() if isinstance(o, dict) else o if isinstance(o, list) else ():
        if pages := cut(x):
            return pages
    return []


def t_controls():
    """Every control of Explore, page by page, and the run panel with its tabs (Log, Queue, Figures, Runs, Running now),
    all without a run."""
    seen = next(n for n in steps({"tab": 5}, {"widgets": True}) if "controls" in n)
    for what, part in (("Explore", "controls"), ("run panel", "panel")):
        pages = cut(seen[part])
        assert len(pages) == 5, [p[0] for p in pages]
        words.say(f"{what}: above and below its pages", seen[part])
        for name, tip, page in pages:
            words.say(f"{what}: {name}", [*(f"tip: {t}" for t in tip), *outline(page)])
    words.say("Explore: beside the map", seen["view"])


def t_overlay_rows():
    """An overlay that is off: its own rows not shown, the options beside its tick greyed. One without effect on this map:
    all of it greyed, with the reason."""
    st = [{"set": {"voids": True, "crit": True, "contours": True, "flow_mode": "stream"}}, {"set": {"compare": COARSE}},
          {"set": {"compare": "", "field": "streams"}}, {"set": {"field": "density", "flow_mode": "path"}},
          {"set": {"voids": False, "crit": False, "contours": False, "flow_mode": ""}}]
    d = [x for x in steps({"tab": 5}, {"widgets": True}, *(y for x in st for y in (x, {"widgets": True}))) if "controls" in x]
    pages = [outline(next(p for name, _tip, p in cut(x["controls"]) if name == "Overlays")) for x in d]
    assert pages[0] == pages[-1], "switched on and off again: another page"
    for what, page in zip(("every overlay on", "... on a comparison", "... on the stream count", "... and path lines"), pages[1:]):
        words.say(f"Overlays: {what}", page, beside="Overlays: every overlay on" if "..." in what else "Explore: Overlays")


def t_left_panel():
    """the left panel: one width on every tab (as it starts, after a drag, at its narrowest, in a small window, with every
    group open and every figure set picked), nothing past a page's edge or without its height"""
    tabs = (1, 0, 2, 3, 4)
    st, said = [], []

    def look(what, where=tabs):
        for t in where:
            st.extend([{"tab": t}, {"overflow": True}])
            said.append(f"{what}, tab {t}")

    look("at first")
    st.append({"open_groups": True})
    look("all open")
    st.append({"drag_left": 620})
    look("dragged to 620")
    st.append({"drag_left": 100})
    look("dragged as far as it goes")
    st.append({"tab": 3})
    for k in [s["key"] for s in json.loads((REPO / "src" / "analysis" / "figure_sets.json").read_text("utf-8"))["sets"]]:
        st += [{"figure_set": k}, {"overflow": True}]
        said.append(f"figure set {k}")
    st.append({"tab": 5})
    for page in ("display", "overlays", "compare", "zoom", "3d"):
        st += [{"subtab": page}, {"overflow": True}]
        said.append(f"Explore's {page}")
    st.append({"window": [900, 700]})
    look("a small window")
    st += [{"window": [1400, 900]}, {"drag_left": 500}, {"window": [900, 700]}, {"window": [1400, 900]}]
    look("back from a small window", (1, 4))
    got = [n for n in steps(*st) if "split" in n]
    assert len(got) == len(said), (len(got), len(said))
    least = got[0]["split_min"][0]               # (by the platform's fonts: 413 px on Linux, 608 with the rows on one line)
    assert least <= 540, f"the narrowest page takes {least} px: a long row again"
    for what, n in zip(said, got):
        asked = (460 if what.startswith(("at first", "all open")) else 620 if "620" in what
                 else 500 if what.startswith("back") else 0)
        assert n["split_min"][0] == least and n["split"][0] == max(asked, least), (what, n["split"], n["split_min"], least)
    past = [(what, a["past"]) for what, n in zip(said, got) for a in n["overflow"] if a["past"]]
    assert not past, past[:3]
    # (Qt 6.4 gave a row no height once others of its form were hidden: FormLayout, wrap_row.h)
    cut = [(what, n["cut"]) for what, n in zip(said, got) if n["cut"]]
    assert not cut, cut[:3]
    return f"{len(got)} pages, narrowest {least} px"


def t_keys():
    d = steps({"tab": 5}, {"focus": ""}, {"key": "Right", "dump": True}, {"key": "Shift+Right", "dump": True},
              {"key": "Shift+Left", "dump": True}, {"key": "Left", "dump": True}, {"key": "Down", "dump": True},
              {"focus": "index"}, {"key": "Down", "dump": True}, {"key": "Right", "dump": True},
              {"tab": 1}, {"key": "Right", "dump": True}, {"key": "Ctrl+=", "dump": True}, {"tab": 5}, {"key": "Ctrl+=", "dump": True},
              {"key": "Ctrl+Shift+O", "dump": True})
    idx = [x["map"]["index"] for x in d]
    assert idx[:4] == [N // 2 + 1, N - 1, N - 11, N - 12], idx
    assert all(x["fired"] for x in d[:5]), [x["fired"] for x in d[:5]]
    assert d[4]["map"]["field"] == d[4]["fields"][1], (d[4]["map"]["field"], d[4]["fields"])
    assert not d[5]["fired"] and d[5]["map"]["field"] == d[4]["map"]["field"], "Down reached a number field's keys"
    assert d[6]["fired"] and d[6]["map"]["index"] == N - 11
    assert not d[7]["fired"] and d[7]["right"] == "panel" and d[7]["tab"] == 1, (d[7]["fired"], d[7]["right"])
    # the Explore menu's keys, its menu never opened: they do nothing on another tab
    views = [x["view"] for x in d[7:]]
    assert views[0] == views[1] == views[3] == [0, 0, 1, 1] and views[2][2] < 1 and d[9]["fired"], views
    # as far out as in: the whole slice again, and no step for it
    for n in (1, 2, 3, 5):
        d = steps({"tab": 5}, {"focus": ""}, *[{"key": "Ctrl+="}] * n, *[{"key": "Ctrl+-"}] * (n - 1), {"key": "Ctrl+-", "dump": True})[-1]
        assert d["view"] == [0, 0, 1, 1] and d["line"]["steps"] == [] and not d["can"]["zoom_out"], (n, d["view"], d["line"])


def t_greyed():
    """What does nothing is greyed with the reason, or its row hidden: arrows and 3D smoothing in a comparison or a zoom, a
    comparison's look without one, the choice between two derivatives where a run has one."""
    d = steps({"tab": 5, "dump": True}, {"set": {"field": "velocity"}},
              {"set": {"component": "norm", "vectors": True, "smooth": 3.0, "smooth3d": True}, "dump": True},
              {"set": {"compare": COARSE}, "dump": True}, {"set": {"compare": ""}, "dump": True},
              {"set": {"thickness": 3}, "dump": True}, {"set": {"field": "streams"}, "dump": True},
              {"select": str(CUSTOM / "plane")}, {"set": {"field": "density"}, "dump": True})
    den, vel, cmp, back, thick, streams, flat = (x for x in d if "outputs" in x)
    assert "component" in den["hidden_rows"] and "component" not in vel["hidden_rows"], (den["hidden_rows"], vel["hidden_rows"])
    assert not {"vectors", "smooth3d"} & set(vel["greyed"]) and "arrows" in vel["map"] and vel["map"]["smooth3d"], vel["greyed"]
    assert {"vectors", "smooth3d"} <= set(cmp["greyed"]) and "arrows" not in cmp["map"], cmp["greyed"]
    assert not any("vectors" in x["greyed"] or "arrows" not in x["map"] for x in (streams, flat)), (streams["greyed"], flat["greyed"])
    assert "compare_mode" in vel["hidden_rows"] and "compare_mode" not in cmp["hidden_rows"], (vel["hidden_rows"], cmp["hidden_rows"])
    assert back["greyed"] == vel["greyed"] and "arrows" in back["map"] and back["map"]["smooth3d"], back["greyed"]
    assert "smooth3d" in thick["greyed"] and "arrows" in thick["map"], thick["greyed"]
    # the Compare page's rows keep their height when the comparison's goes
    d = steps({"window": [900, 950]}, {"tab": 5}, {"set": {"axis": 2, "thickness": 4}}, {"set": {"compare": COARSE}},
              {"subtab": "Compare", "dump": True}, {"set": {"compare": ""}, "dump": True})
    assert [x["covered"] for x in d if "covered" in x] == [[], []], [x["covered"] for x in d if "covered" in x]
    # a run whose derivatives are of one kind, one that offers both
    rng = np.random.default_rng(3)
    for name, more in (("fast", ()), ("exact", ("a_velDivStreams",))):
        r = TMP / "families" / name / "ps_output"
        for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_velDiv", 1), *((m, 1) for m in more)):
            grid(Path(f"{r}.{sfx}"), 8, nc, rng=rng)
        Path(f"{r}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 50] * 3, "redshift": 0.0}))
    fam = steps({"tab": 5}, *(x for name in ("fast", "exact") for x in (
        {"select": str(TMP / "families" / name / "ps_output")}, {"set": {"field": "density"}, "dump": True},
        {"set": {"field": "divergence"}, "dump": True})), dirs=(TMP / "families" / "fast", TMP / "families" / "exact"))
    fam = [x for x in fam if "outputs" in x]
    assert ["ps_gradient" in x["hidden_rows"] for x in fam] == [True, False, True, True], [x["hidden_rows"] for x in fam]
    words.say("greyed, and why", [f"{name} · {k}: {t}" for name, x in (("density", den), ("a comparison", cmp), ("3 cells", thick), ("a 2D run", flat))
                                  for k, t in x["greyed"].items()])


def t_classes():
    """The caustic class map: how many axes have collapsed at most, a colour and a name each, cusps, swallowtails and
    umbilics apart where the run has them; no value without a class; the same in a comparison, a 2D run and a saved figure."""
    rng = np.random.default_rng(8)
    d = TMP / "classes"
    n, masks = 8, {}
    for name, dim, flags in (("a", 3, 64 + 128 + 256), ("b", 3, 64), ("flat", 2, 0)):
        m = rng.integers(0, 512, (n,) * dim) & (3 | 4 | 8 | 16 | (32 if dim == 3 else 0) | flags)
        masks[name] = m
        r = d / name / "ps_output"
        r.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{r}.causticClass").write_bytes(m.astype(np.float32).tobytes())
        grid(Path(f"{r}.a_den"), n, 1, dim, rng=rng)
        Path(f"{r}.gui.json").write_text(json.dumps({"estimator": "ps", "dim": dim, "box_mpc": [0, 50] * dim, "redshift": 0.0}))

    def part(m, of):
        k = np.select([(m & b) > 0 for b in (32, 16, 8)], [3, 2, 1], 0) if of == "class" else \
            (m & {"umbilic": 64, "cusp": 128, "swallowtail": 256}[of]) > 0
        return np.where(m & 60, k, np.nan)

    parts = ("class", "umbilic", "cusp", "swallowtail")
    root, fig = {k: str(d / k / "ps_output") for k in masks}, d / "figure"
    fig.mkdir()
    s = steps({"tab": 5}, {"select": root["a"]}, {"set": {"field": "caustic_class", "axis": 0, "index": 3, "smooth": 9.0}},
              *({"set": {"component": c}, "dump": True} for c in parts), {"set": {"component": "class"}}, {"hover": [2, 5], "dump": True},
              {"save_bundle": {"dir": str(fig)}}, {"set": {"compare": root["b"]}, "dump": True}, {"set": {"compare": ""}},
              {"select": root["b"], "dump": True}, {"select": root["flat"], "dump": True}, dirs=[d / k for k in masks])
    s = [x for x in s if "outputs" in x]
    values = [np.array(x["map"]["plane"], dtype=float).reshape(n, n) for x in s]
    for v, c, x in zip(values, parts, s):
        assert np.array_equal(v, part(masks["a"][3], c), equal_nan=True), c
        assert x["map"]["cmap"] == ("classes" if c == "class" else "flag") and x["map"]["nodata"] == np.isnan(v).sum(), (c, x["map"]["cmap"])
        assert (x["map"]["lo"], x["map"]["hi"]) == (-0.5, 3.5 if c == "class" else 1.5) and x["map"]["smooth_mpc"] == 0, x["map"]["hi"]
    assert np.array_equal(values[5], part(masks["a"][3], "class") - part(masks["b"][3], "class"), equal_nan=True) and s[5]["map"]["compared"]
    assert np.array_equal(values[7], part(masks["flat"], "class"), equal_nan=True) and s[7]["map"]["cmap"] == "classes2d"
    p = json.loads((fig / "figure.json").read_text())["panels"][0]
    v = part(masks["a"][3], "class")
    rgb = np.array(s[0]["map"]["rgb"]).reshape(n, n, 3)              # (rows from the top, columns the plane's rows)
    for k, (_, c) in enumerate(p["classes"]):
        assert (rgb[::-1].transpose(1, 0, 2)[v == k] == c).all(), (k, c)
    assert np.array_equal(np.load(fig / "values.npy"), v.T, equal_nan=True)
    words.say("the components of a caustic class", s[0]["components"])
    words.say("... of a run without cusps", s[6]["components"])
    words.say("... of a 2D run", s[7]["components"])
    words.say("a caustic class's bar", [name for name, _ in p["classes"]] + [p["bar_label"]])
    words.say("a caustic class under the mouse", s[4]["readout"].split("   ·   ")[-1])
    words.say("a caustic class's titles", [re.sub("<[^>]*>", "", x["title"]) for x in (s[0], s[2], s[5])])
    words.say("a caustic class, greyed", [f"{k}: {t}" for k, t in s[0]["greyed"].items()])


def t_can():
    """What the Explore menu's items can do: steps end at the first and last slice and field, none in a 2D run; a zoom out
    only of a zoomed map, back a step from it and forward again; a volume has no slice to step."""
    last = steps({"tab": 5, "dump": True})[0]["fields"][-1]
    d = steps({"tab": 5, "dump": True}, {"set": {"index": 0}, "dump": True}, {"set": {"index": N - 1, "field": last}, "dump": True},
              {"key": "Ctrl+=", "dump": True}, {"key": "Ctrl+[", "dump": True}, {"key": "Ctrl+]", "dump": True},
              {"set": {"view": "3d"}}, {"wait3d": 60000, "dump": True},
              {"set": {"view3d_style": "planes"}}, {"wait3d": 60000, "dump": True},
              {"set": {"view": "map"}}, {"select": str(CUSTOM / "plane"), "dump": True})
    can = [{k for k, v in x["can"].items() if v} for x in d if "can" in x]
    every = {"previous_slice", "next_slice", "previous_field", "next_field", "zoom_in", "zoom_out", "whole_slice", "save",
             "step_back", "step_forward"}
    whole = {"zoom_out", "whole_slice", "step_back", "step_forward"}
    assert can[0] == every - {"previous_field"} - whole, can[0]
    assert can[1] == can[0] - {"previous_slice"}, can[1]
    assert can[2] == every - {"next_slice", "next_field"} - whole and can[3] == can[5] == can[2] | whole - {"step_forward"}, can[2:4]
    assert can[4] == can[2] | {"step_forward"}, can[4]
    assert can[7] == can[2] - {"zoom_in"} and can[6] == can[7] - {"previous_slice"}, can[6:8]
    assert not can[8] & {"previous_slice", "next_slice"} and "save" in can[8], can[8]


def t_smooth_slab():
    from scipy.ndimage import gaussian_filter
    cell = BOX / N
    d = steps({"tab": 5}, {"set": {"smooth": 2 * cell}, "dump": True}, {"set": {"smooth": 0.0, "thickness": 3},
                                                                        "dump": True})
    a = G[(4, "ps_output", "a_den")].astype(float)
    m = d[0]["map"]
    assert abs(m["smooth_mpc"] - 2 * cell) < 0.005, m["smooth_mpc"]     # (the box shows 2 decimals)
    ref = gaussian_filter(a[N // 2], m["smooth_mpc"] / cell, mode="wrap", truncate=4.0)
    np.testing.assert_allclose(plane_of(m), ref.ravel(), rtol=2e-6, atol=1e-9)
    words.say("beside Smoothing", d[0]["smooth_note"])
    m = d[1]["map"]
    assert m["thickness"] == 3 and m["cube_range"], (m["thickness"], m["cube_range"])
    i = N // 2
    ref = a[i - 1:i + 2].mean(axis=0)
    np.testing.assert_allclose(plane_of(m), ref.ravel(), rtol=1e-6)
    # in 3D where it can be: a thick slice is smoothed in 2D and shows so, one cell again in 3D
    d = steps({"tab": 5}, {"set": {"smooth": 2 * cell, "smooth3d": True}, "dump": True}, {"set": {"thickness": 3}, "dump": True},
              {"widgets": True}, {"state": True}, {"set": {"thickness": 1}, "dump": True}, {"set": {"smooth2d": True}, "dump": True})
    assert [x["map"]["smooth3d"] for x in d if "map" in x] == [True, False, True, False], [x["map"]["smooth3d"] for x in d if "map" in x]
    assert next(x for x in d if "state" in x)["state"]["smooth3d"]
    page = outline(next(p for name, _tip, p in cut(next(x for x in d if "controls" in x)["controls"]) if name == "Display"))
    words.say("Smoothing on a thick slice, in 3D before", [s.strip() for s in page if "in 2D" in s or "3D" in s])


def t_place():
    """The slice's place in Mpc beside its cell: a place typed goes to the cell that holds it, the arrows of both go cell
    by cell; none in a 2D run. Another output shows the place chosen in its own cells, and the first one the same cell again."""
    cell = BOX / N
    d = steps({"tab": 5, "dump": True}, {"set": {"position": 20.0}, "dump": True}, {"step": {"position": 2}, "dump": True},
              {"step": {"index": -1}, "dump": True}, {"step": {"position": -30}, "dump": True}, {"set": {"position": 35.0}, "dump": True},
              {"key": "Left", "dump": True}, {"set": {"axis": 2, "index": 3}, "dump": True}, {"select": str(CUSTOM / "plane"), "dump": True})
    d = [x for x in d if "outputs" in x]
    at = [x["map"]["index"] for x in d]
    assert at[:8] == [N // 2, int(20 / cell), int(20 / cell) + 2, int(20 / cell) + 1, 0, N - 1, N - 2, 3], at
    assert [x["position"] for x in d] == [f"{(i + 0.5) * cell:.2f} Mpc" for i in at[:8]] + [None], [x["position"] for x in d]
    d = steps({"tab": 5}, {"set": {"index": 6}, "dump": True}, {"select": COARSE, "dump": True}, {"select": FINE, "dump": True},
              {"select": str(CUSTOM / "plane")}, {"select": FINE, "dump": True})
    at = [x["map"]["index"] for x in d if "outputs" in x]
    assert at == [6, 6 * NC // N, 6, 6], at


def t_thickness():
    """The thickness as thick in Mpc on another grid, in its whole cells (one at least), and as it was on the way back; a
    state with cells only, of an older version."""
    fine, coarse = BOX / N, BOX / NC
    for k in (2, 3, 5):
        d = [x for x in steps({"tab": 5}, {"set": {"thickness": k}, "dump": True}, {"select": COARSE, "dump": True},
                              {"select": FINE, "dump": True}, {"set": {"compare": COARSE}, "dump": True}, {"state": True},
                              {"set": {"compare": ""}, "dump": True}) if "outputs" in x or "state" in x]
        st = d.pop(4)["state"]
        there = max(1, int(k * fine / coarse + 0.5))
        assert [x["thickness"] for x in d] == [x["map"]["thickness"] for x in d] == [k, there, k, there, k], (k, [x["thickness"] for x in d])
        for x, mpc in zip(d, (k * fine, there * coarse, k * fine, there * coarse, k * fine)):
            assert abs(numbers(x["slab_note"])[0] - mpc) < 0.006, (k, x["slab_note"], mpc)
    # another session, the comparison left there
    old = {a: b for a, b in st.items() if a != "thickness_mpc"}
    for s, back in ((st, 5), (old, there * 2)):
        d = steps({"tab": 5}, {"restore": s, "dump": True}, {"set": {"compare": ""}, "dump": True})
        assert [x["thickness"] for x in d if "outputs" in x] == [there, back], (back, [x["thickness"] for x in d if "outputs" in x])


def t_zoom_range():
    """Range "this zoom": the colours of the part shown, found again once a moved map stands still; gone with the zoom and
    back with the next one; the fixed numbers are those of what is on screen."""
    a = G[(4, "ps_output", "a_den")].astype(float)
    own = np.log10(np.where(a > 0, a, np.nan))

    def part(x):
        v, a = x["view"], own[x["map"]["index"]]
        r0, r1, c0, c1 = v[0] * N, v[2] * N, (1 - v[3]) * N, (1 - v[1]) * N
        a = a[int(r0 + 1e-9):int(np.ceil(r1 - 1e-9)), int(c0 + 1e-9):int(np.ceil(c1 - 1e-9))]
        return np.nanmin(a), np.nanmax(a)

    d = steps({"tab": 5, "dump": True}, {"zoom_view": 3.0}, {"dump": True}, {"set": {"range_mode": "zoom"}, "dump": True}, {"key": "Right", "dump": True},
              {"hold": {"zoom": 0.95, "count": 8, "every_ms": 10}}, {"dump": True}, {"press": "step_0", "dump": True}, {"zoom_view": 2.0}, {"dump": True},
              {"set": {"range_mode": "fixed"}, "dump": True}, {"press": "take_range", "dump": True},
              {"set": {"range_mode": "zoom"}, "dump": True}, {"press": "step_0", "dump": True}, {"state": True},
              {"set": {"range_mode": "slice"}, "dump": True}, {"zoom_view": 2.0}, {"set": {"range_mode": "slice"}, "dump": True},
              {"press": "step_0"}, {"zoom_view": 2.0}, {"dump": True})
    held = next(x["hold"] for x in d if "hold" in x)
    st = next(x["state"] for x in d if "state" in x)
    d = [x for x in d if "outputs" in x]
    whole, magnified, zoomed, stepped, moved, out, again, fixed, taken, over, left, slice_, zoom_slice, last = d
    span = lambda x: (x["map"]["lo"], x["map"]["hi"])
    assert [x["range"]["mode"] for x in d] == ["cube", "cube", "zoom", "zoom", "zoom", "cube", "zoom", "fixed", "fixed", "zoom", "fixed",
                                               "slice", "slice", "slice"], [x["range"]["mode"] for x in d]
    assert span(whole) == span(magnified) == span(out), (span(whole), span(magnified), span(out))
    for x in (zoomed, stepped, moved, again, over):
        np.testing.assert_allclose(span(x), part(x), rtol=1e-9)
    assert held["drawn"] <= 1 and span(moved) != span(stepped), held
    np.testing.assert_allclose(span(taken), part(taken), rtol=1e-5)
    assert span(left) == span(taken) and st["ranges"]["density"]["zoom"] and st["range_mode"] == "cube", (span(left), st["ranges"])
    plane = own[last["map"]["index"]]
    np.testing.assert_allclose(span(zoom_slice), (np.nanmin(plane), np.nanmax(plane)), rtol=1e-9)
    # why it cannot be chosen
    d = steps({"tab": 5, "dump": True}, {"zoom_view": 3.0}, {"dump": True}, {"set": {"grid_toggle": True}, "dump": True})
    assert [x["zoom_range_why"] for x in d if "outputs" in x] == ["Zoom in first", "", "Not in the figure grid"], [x["zoom_range_why"] for x in d if "outputs" in x]


def t_slab_range():
    """The whole cube's range of slab maps (slabs spread evenly through it) and of maps smoothed in 3D (16 planes of the
    smoothed cube): one for every slice, kept between sessions, the same with and without the work ahead; the title names
    the colours only where they do not follow the Range setting."""
    from scipy.ndimage import gaussian_filter
    cache = TMP / "slab_ranges"
    shutil.rmtree(cache, ignore_errors=True)
    env = {"LAMINA_CACHE_DIR": str(cache)}
    three = {"smooth": 5.0, "smooth3d": True, "thickness": 1}
    st = [{"tab": 5}, {"set": {"field": "density", "axis": 0, "index": 3, "thickness": 3}, "dump": True},
          {"set": {"index": 9}, "dump": True}, {"set": {"axis": 2}, "dump": True},
          {"set": {"smooth": 5.0}, "dump": True}, {"set": {"index": 4}, "dump": True}, {"set": three, "dump": True},
          {"set": {"index": 11}, "dump": True},
          {"set": {"smooth": 0.0, "thickness": 3, "field": "velocity"}}, {"set": {"component": "z"}, "dump": True},
          {"set": {"field": "divergence"}, "dump": True}, {"set": {"index": 2}, "dump": True}]
    d = steps(*st, env=env)
    maps = [x["map"] for x in d]
    span = [(m["lo"], m["hi"]) for m in maps]
    assert all(m["cube_range"] for m in maps), [x["title"] for x in d]
    words.say("map titles, slabs and maps smoothed in 3D", [x["title"] for x in d])
    assert span[0] == span[1] == span[2] and span[3] == span[4] and span[5] == span[6] and span[8] == span[9], span
    a = G[(4, "ps_output", "a_den")].astype(float)
    mid = [int((j + 0.5) * N / 10) for j in range(10)]
    slab = lambda v: np.stack([np.take(v, [(i + k) % N for k in (-1, 0, 1)], axis=0).sum(axis=0) for i in mid])
    logs = lambda v: (np.log10(v[v > 0].min()), np.log10(v.max()))
    np.testing.assert_allclose(span[0], logs(slab(a) / 3), rtol=1e-6)
    cube = gaussian_filter(a, maps[5]["smooth_mpc"] / (BOX / N), mode="wrap", truncate=6.0)
    np.testing.assert_allclose(span[5], logs(cube), rtol=1e-4)
    # a component of the velocity: its slabs along the axis shown (z), by mass
    vz, mass = np.moveaxis(G[(4, "ps_output", "a_vel")][..., 2].astype(float), 2, 0), np.moveaxis(np.maximum(a, 0), 2, 0)
    mean = slab(mass * vz) / slab(mass) * 2.5 ** -0.5                 # (a snapshot's velocities times √a: z = 1.5)
    np.testing.assert_allclose(span[7], (mean.min(), mean.max()), rtol=1e-6)
    plain = steps(*st, env={**env, "LAMINA_CACHE_DIR": str(TMP / "slab_ranges2"), "LAMINA_NO_RANGE_AHEAD": "1",
                            "LAMINA_NO_GRID_AHEAD": "1"})
    for x, y in zip(d, plain):
        np.testing.assert_array_equal(plane_of(x["map"]), plane_of(y["map"]))
        assert (x["map"]["lo"], x["map"]["hi"]) == (y["map"]["lo"], y["map"]["hi"]), (x["map"]["field"], x["title"])
    kept = cache / "explore" / "ranges-v1.tsv"
    lines = kept.read_text().splitlines()
    mine = [ln for ln in lines if ln.split("\t")[0].startswith(FINE + "|density|") and ln.split("\t")[0].endswith("|3x|")]
    assert mine and any(ln.split("\t")[0].endswith("|3d|") for ln in lines), lines
    kept.write_text("\n".join(ln if ln not in mine else "\t".join(ln.split("\t")[:3] + ["0.125", "4.5"]) for ln in lines) + "\n")
    again = steps(*st[:2], env=env)[0]["map"]
    assert (again["lo"], again["hi"]) == (0.125, 4.5), (again["lo"], again["hi"])
    return f"density {span[0][0]:.3g} .. {span[0][1]:.3g} on every slab of 3 cells"


def t_colours_first():
    """A map whose whole-cube range takes long to read off the disk is drawn at once in the plane's own colours, which
    the title says, and again in the cube's range once it is found: the same plane and range as without that first
    picture; with the range known (the next slice) there is none."""
    def run(cache, **env):
        shutil.rmtree(TMP / cache, ignore_errors=True)
        d = steps({"tab": 5}, {"set": {"field": "density", "axis": 0, "index": 3}, "dump": True},
                  {"scroll": {"widget": "axis", "to": [1], "every": 50}}, {"dump": True},
                  {"scroll": {"widget": "index", "to": [4], "every": 50}}, {"dump": True},
                  env={"LAMINA_CACHE_DIR": str(TMP / cache), "LAMINA_NO_KEPT_RANGES": "1", "LAMINA_NO_QUIET_WORK": "1",
                       "LAMINA_NO_MMAP": "1", "LAMINA_NO_PRELOAD": "1", **env})
        return [e["scroll"] for e in d if "scroll" in e], [e["map"] for e in d if "map" in e]
    (axis, index), maps = run("colours_first", LAMINA_PROVISIONAL_BYTES="0")
    (_, _), plain = run("colours_plain", LAMINA_NO_PROVISIONAL="1")
    now = ["colours: provisional" in e["title"] for e in axis]
    assert not now[-1] and not any("provisional" in e["title"] for e in index), (axis, index)
    for m, p in zip(maps, plain, strict=True):
        np.testing.assert_array_equal(plane_of(m), plane_of(p))
        assert (m["lo"], m["hi"], m["cube_range"]) == (p["lo"], p["hi"], True), (m["lo"], m["hi"], p["lo"], p["hi"])
    return f"{sum(now)} of {len(now)} pictures in colours for now"


def t_compare():
    k = 4
    d = steps({"tab": 5}, {"set": {"compare": COARSE}, "dump": True}, {"set": {"compare_mode": "ratio"}, "dump": True},
              {"set": {"compare_mode": "diff", "thickness": k}, "dump": True}, {"set": {"compare": ""}, "dump": True})
    assert COARSE in d[0]["compare"] and FINE not in d[0]["compare"], d[0]["compare"]
    m = d[0]["map"]
    assert m["compared"] and (m["w"], m["h"]) == (NC, NC), (m["compared"], m["w"], m["h"])
    f = G[(4, "ps_output", "a_den")].astype(float)
    c = G[(4, "ps_coarse", "a_den")].astype(float)
    ic = (N // 2) * NC // N
    blocks = f.reshape(NC, 2, NC, 2, NC, 2).mean(axis=(1, 3, 5))       # the finer run on the coarser cells
    np.testing.assert_allclose(plane_of(m), (blocks[ic] - c[ic]).ravel(), rtol=1e-6, atol=1e-6)
    assert abs(m["lo"] + m["hi"]) < 1e-12, (m["lo"], m["hi"])             # a difference: symmetric about 0
    m = d[1]["map"]
    np.testing.assert_allclose(plane_of(m), np.log10(blocks[ic] / c[ic]).ravel(), rtol=1e-6, atol=1e-6)
    # a slab: the same coarse cells of both, its range in the title
    m, i0 = d[2]["map"], ic - (k - 1) // 2
    sel = [(i0 + t) % NC for t in range(k)]
    np.testing.assert_allclose(plane_of(m), (blocks[sel] - c[sel]).mean(axis=0).ravel(), rtol=1e-5, atol=1e-6)
    assert {round(i0 * BOX / NC, 2), round((i0 + k) * BOX / NC, 2)} <= set(numbers(d[2]["title"])), d[2]["title"]
    assert numbers(d[2]["slab_note"]) == [round(k * BOX / NC, 2)], d[2]["slab_note"]
    assert numbers(d[3]["slab_note"]) == [round(k * BOX / NC, 2)] and d[3]["thickness"] == k * N // NC, (d[3]["slab_note"], d[3]["thickness"])
    words.say("map titles, a comparison: difference, ratio, a slab", [x["title"] for x in d[:3]])      # (Range says the whole cube)
    # every slice of the finer grid in one cell of the coarser shows that cell, and is at its place
    d = steps({"tab": 5}, {"set": {"compare": COARSE}}, *(x for i in (8, 9) for x in ({"set": {"index": i}, "dump": True}, {"save_info": True})))
    maps, stems = [x for x in d if "outputs" in x], [x["stem"] for x in d if "stem" in x]
    at = f"{(8 * NC // N + 0.5) * BOX / NC:.2f}"
    assert maps[0]["map"]["plane"] == maps[1]["map"]["plane"] and [x["map"]["index"] for x in maps] == [8, 9], maps[1]["map"]["index"]
    assert all(f"x = {at} Mpc" in x["title"] for x in maps) and all(f"x{at}Mpc" in s for s in stems), (at, [x["title"] for x in maps], stems)
    # a fixed range: the numbers typed for a comparison as they are, negative ones too, apart from the field's own
    d = steps({"tab": 5}, {"set": {"vmin": "0.1", "vmax": "100", "range_mode": "fixed"}, "dump": True},
              {"set": {"compare": COARSE}, "dump": True}, {"set": {"vmin": "-0.5", "vmax": "2", "range_mode": "fixed"}, "dump": True},
              {"state": True}, {"set": {"compare_mode": "ratio"}, "dump": True}, {"press": "take_range", "dump": True},
              {"set": {"index": 3}, "dump": True}, {"set": {"compare_mode": "diff"}, "dump": True},
              {"set": {"compare": ""}, "dump": True})
    st = next(x["state"] for x in d if "state" in x)
    own, free, typed, ratio, taken, step, diff, back = ((x["map"]["lo"], x["map"]["hi"]) for x in d if "map" in x)
    assert own == back == (-1.0, 2.0) and typed == diff == (-0.5, 2.0), (own, back, typed, diff)
    assert free[0] == -free[1] and free[1] != 2 and ratio[0] == -ratio[1], (free, ratio)
    assert np.allclose(taken, ratio, rtol=1e-5) and step == taken and taken[0] < 0, (ratio, taken, step)
    assert st["ranges"] == {"density": {"on": True, "min": "0.1", "max": "100"},
                            "density|diff": {"on": True, "min": "-0.5", "max": "2"}}, st["ranges"]
    # the 3D view beside a comparison shows the field itself, and so do the boxes: its own range typed and remembered there
    d = steps({"tab": 5}, {"set": {"compare": COARSE}}, {"set": {"vmin": "-0.5", "vmax": "2", "range_mode": "fixed"}, "dump": True},
              {"set": {"view3d_style": "planes"}}, {"set": {"view3d_toggle": True}}, {"press": "take_range"}, {"state": True},
              {"set": {"vmin": "0.5", "vmax": "2", "range_mode": "fixed"}}, {"wait3d": 60000, "dump": True}, {"state": True},
              {"set": {"view3d_toggle": False}, "dump": True}, {"set": {"compare": ""}, "dump": True})
    first, st = (x["state"] for x in d if "state" in x)
    before, v, after, own = (x for x in d if "outputs" in x)
    assert "density" not in first["ranges"], first["ranges"]
    np.testing.assert_allclose(v["view3d"]["vrange"], np.log10([0.5, 2]), rtol=1e-12)
    assert st["ranges"]["density"] == {"on": True, "min": "0.5", "max": "2"}, st["ranges"]
    assert before["map"]["compared"] and after["map"]["compared"] and not own["map"]["compared"]
    assert [before["map"][k] for k in ("lo", "hi")] == [after["map"][k] for k in ("lo", "hi")] == [-0.5, 2.0], after["map"]
    np.testing.assert_allclose([own["map"]["lo"], own["map"]["hi"]], np.log10([0.5, 2]), rtol=1e-12)
    # the voids and the critical points: greyed on a comparison, which says why; back with the output's own map
    o = steps({"tab": 5}, {"set": {"compare": COARSE}}, {"set": {"voids": True, "crit": True}, "dump": True},
              {"set": {"compare": ""}, "dump": True}, {"set": {"field": "divergence"}, "dump": True})
    v, k = o[0]["voids"], o[0]["critical"]
    assert v["ticked"] and not v["enabled"] and v["tip"] and not v["note"] and not v["count"], v
    assert k["ticked"] and not k["enabled"] and k["tip"] and not k["note"], k
    why = [v["tip"], k["tip"]]
    v, k = o[1]["voids"], o[1]["critical"]
    assert v["enabled"] and v["error"] is None and v["minima"] > 0 and v["count"], v
    assert k["enabled"] and k["error"] is None and k["points"], k
    k = o[2]["critical"]                                      # (the mean field, from the velocity: not written yet)
    assert not k["enabled"] and k["error"] is None, k
    words.say("why no voids or critical points: a comparison, a derivative not written", [*why, k["tip"]])


def waves(n, box, comps=3):
    """A velocity of one sine along each axis (km/s) and its divergence, at the cells of a periodic grid."""
    x = 2 * np.pi * (np.arange(n) + 0.5) / n
    at = np.meshgrid(x, x, x, indexing="ij")
    k = 2 * np.pi / box
    return np.stack([100.0 * (c + 1) * np.sin(at[c]) for c in range(comps)], -1), sum(100.0 * (c + 1) * k * np.cos(at[c]) for c in range(comps))


def t_compare_derivatives():
    """A comparison of a velocity derivative takes the mean field on both sides where both have it, whichever is A; else
    the title and the bar say which each side holds."""
    vel, div = waves(8, 50.0)
    root = {}
    for name, est, files in (("dtfe", "dtfe", {"vel": vel, "velDiv": div, "den": div * 0 + 1}),
                             ("ps", "ps", {"a_vel": vel, "a_velDiv": div + 40, "a_den": div * 0 + 1}),
                             ("bare", "ps", {"a_velDiv": div + 40, "a_den": div * 0 + 1})):
        d = TMP / "derivatives" / name
        d.mkdir(parents=True, exist_ok=True)
        root[name] = str(d / ("output" if est == "dtfe" else "ps_output"))
        for sfx, a in files.items():
            Path(f"{root[name]}.{sfx}").write_bytes(np.ascontiguousarray(a, np.float32).tobytes())
        Path(f"{root[name]}.gui.json").write_text(json.dumps({"estimator": est, "box_mpc": [0, 50] * 3, "redshift": 0.0}))
    see = lambda a, b, **kw: ({"set": {"compare": ""}}, {"select": root[a]}, {"set": {"field": "divergence", "axis": 2, "index": 1, **kw}},  # noqa: E731
                              {"set": {"compare": root[b]}, "dump": True})
    fig = TMP / "derivatives" / "figure"
    fig.mkdir()
    d = steps({"tab": 5}, *see("dtfe", "ps"), *see("ps", "dtfe", ps_gradient="stored"), *see("dtfe", "bare"), {"save_bundle": {"dir": str(fig)}},
              dirs=[TMP / "derivatives" / k for k in root])
    ab, ba, bare = (x for x in d if "outputs" in x)
    for x in (ab, ba):
        assert x["map"]["compared"] and np.abs(plane_of(x["map"])).max() < 1e-3 * 40, (x["title"], np.abs(plane_of(x["map"])).max())
        assert "mean field" in x["title"] and "stream average" not in x["title"], x["title"]
    assert np.allclose(plane_of(ab["map"]), -plane_of(ba["map"]), atol=1e-4) and "ps_gradient" in ba["greyed"], ba["greyed"]
    assert np.allclose(plane_of(bare["map"]), -40, atol=1e-3), plane_of(bare["map"])[:3]
    bar = json.loads((fig / "figure.json").read_text())["panels"][0]["bar_label"]
    for text in (bare["title"], bar):
        assert "(A: ∇⟨v⟩, B: ⟨∇v⟩)" in text, text
    words.say("a comparison of derivatives of one kind, of two", [ab["title"], ba["greyed"]["ps_gradient"], bare["title"], bar])


def t_files_changed():
    """A run made again under the same name while the app shows it: after Refresh its colour range, contour levels and flow
    lines are the new grids', as in a session started then. On a larger grid: nothing of it is read as the old one's."""
    d, new = TMP / "again", TMP / "again_new"
    rng = np.random.default_rng(6)
    root = d / "ps_output"
    for sfx, nc in (("a_den", 1), ("a_vel", 3)):
        a = grid(Path(f"{root}.{sfx}"), N, nc, rng=rng)
        new.mkdir(exist_ok=True)
        (new / f"ps_output.{sfx}").write_bytes((10 * a if nc == 1 else 20 * a[..., ::-1]).tobytes())
    Path(f"{root}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 3, "redshift": 0.0}))
    show = {"set": {"field": "density", "contours": True, "flow_mode": "stream"}, "dump": True}
    x = steps({"tab": 5}, {"select": str(root)}, show, {"copy": [[str(new / f.name), str(f)] for f in d.glob("*.a_*")]},
              {"refresh": True}, {"dump": True}, dirs=(d,), env={"LAMINA_CACHE_DIR": str(TMP / "again_cache")})
    fresh = steps({"tab": 5}, {"select": str(root)}, show, dirs=(d,), env={"LAMINA_CACHE_DIR": str(TMP / "again_cache2")})[-1]
    old, now = (e for e in x if "outputs" in e)
    assert now["map"]["plane"] == fresh["map"]["plane"] != old["map"]["plane"]
    look = lambda e: (e["map"]["lo"], e["map"]["hi"], e["map"]["contours"]["levels"])  # noqa: E731
    assert look(now) == look(fresh) != look(old), (look(old)[:2], look(now)[:2], look(fresh)[:2])
    assert now["flow"]["key_range"] == fresh["flow"]["key_range"] != old["flow"]["key_range"], (old["flow"]["key_range"], now["flow"]["key_range"])
    same_lines(now["flow"]["lines"], fresh["flow"]["lines"])
    d, new = TMP / "larger", TMP / "larger_new"
    grid(d / "ps_output.a_den", N, rng=rng)
    b = grid(new / "ps_output.a_den", 24, rng=rng).copy()
    shutil.copy(f"{root}.gui.json", d / "ps_output.gui.json")
    x = steps({"tab": 5}, {"select": str(d / "ps_output")}, {"set": {"index": 5}}, {"copy": [[str(new / "ps_output.a_den"), str(d / "ps_output.a_den")]]},
              {"set": {"index": 15}, "dump": True}, {"refresh": True}, {"set": {"index": 15}, "dump": True}, dirs=(d,))      # (not one made ahead)
    between, after = (e for e in x if "outputs" in e)
    assert between["map"] is None and "a_den was made again" in between["status_bar"], between["status_bar"]
    np.testing.assert_array_equal(plane_of(after["map"]), b[15].astype(float).ravel())
    return f"density range {look(old)[0]:.2f} .. {look(old)[1]:.2f}, then {look(now)[0]:.2f} .. {look(now)[1]:.2f}"


def t_class_fields():
    """A map of void, wall, filament and halo (fold_class, nexus_class) holds classes only: no thickness, smoothing or
    contour lines, whatever another field had."""
    d = TMP / "class_fields"
    rng = np.random.default_rng(4)
    a = {"foldClass": rng.integers(0, 4, (N,) * 3), "nexusClass": rng.integers(0, 4, (N,) * 3)}
    grid(d / "ps_output.a_den", N, rng=rng)
    for sfx, m in a.items():
        (d / f"ps_output.{sfx}").write_bytes(m.astype(np.float32).tobytes())
    (d / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 3, "redshift": 0.0}))
    x = steps({"tab": 5}, {"select": str(d / "ps_output")}, {"set": {"axis": 0, "index": 5, "thickness": 3, "smooth": 5.0, "contours": True}, "dump": True},
              *({"set": {"field": f}, "dump": True} for f in ("fold_class", "nexus_class")), {"set": {"thickness": 1, "smooth3d": True}, "dump": True},
              {"set": {"field": "density", "smooth2d": True, "grid_layout": "2x2", "grid_range_panel": True}}, {"press": "grid_fill_f", "dump": True},
              {"set": {"grid_layout": "1x2", "thickness": 3, "contours": True}}, {"set": {"grid_1_3": "nexus_class", "field": "nexus_class"}, "dump": True},
              {"set": {"grid_1_3": "density"}, "dump": True}, dirs=(d,))
    den, *classes, figure, alone, beside = (e for e in x if "outputs" in e)
    assert den["map"]["thickness"] == 3 and den["map"]["smooth_mpc"] == 5 and "contours" in den["map"], den["map"]["thickness"]
    for e, sfx in zip(classes, ("foldClass", "nexusClass", "nexusClass")):
        m = e["map"]
        assert np.array_equal(plane_of(m), a[sfx][5].ravel()), (sfx, np.unique(plane_of(m))[:5])
        assert (m["thickness"], m["smooth_mpc"], m["smooth3d"]) == (1, 0, False) and "contours" not in m, (m["thickness"], m["smooth_mpc"])
        assert {"thickness", "smooth", "smooth3d"} <= set(e["greyed"]), e["greyed"]
    span = {p["field"]: (p["lo"], p["hi"]) for p in figure["grid"]["panels"] if p}
    assert span["fold_class"] == span["nexus_class"] == (-0.5, 3.5), span               # (the figure grid beside a smoothed density)
    can = [(x["contours_enabled"], x["thickness_enabled"], "smooth" not in x["greyed"]) for x in (alone, beside)]
    assert can == [(False,) * 3, (True,) * 3], can                                 # (what a panel beside it takes)
    assert [p["thickness"] for p in beside["grid"]["panels"]] == [1, 3] and beside["grid"]["contour_layers"] > 0, beside["grid"]["panels"]
    words.say("a field of classes, greyed", [f"{k}: {t}" for k, t in classes[0]["greyed"].items()])


def t_unequal_sides():
    """A box with unequal sides: every position, thickness and cell by its own axis's side; no smoothing."""
    d, n = TMP / "unequal", 32
    rng = np.random.default_rng(9)
    a = grid(d / "output.den", n, rng=rng)
    (d / "output.gui.json").write_text(json.dumps({"estimator": "dtfe", "box_mpc": [0, 40, 0, 20, 0, 10], "periodic": False}))
    x = steps({"tab": 5}, {"select": str(d / "output")}, {"set": {"field": "density", "axis": 2, "index": 16, "thickness": 4, "smooth": 3.0}},
              {"hover": [31, 0], "dump": True}, {"set": {"grid_toggle": True}}, {"save_info": True}, {"set": {"grid_toggle": False}},
              {"set": {"axis": 0, "thickness": 1}}, {"hover": [31, 0], "dump": True}, dirs=(d,))
    z, along_x = (e for e in x if "outputs" in e)
    stem = next(e["stem"] for e in x if "stem" in e)
    assert "slab1.25Mpc" in stem, stem
    assert "z = 4.69–5.94 Mpc (4 cells)" in z["title"] and numbers(z["slab_note"]) == [1.25], (z["title"], z["slab_note"])
    assert numbers(z["readout"])[:2] == [39.375, 19.688] and numbers(along_x["readout"])[:2] == [19.688, 9.844], (z["readout"], along_x["readout"])
    assert "x = 20.62 Mpc" in along_x["title"] and "40.0 × 20.0 × 10.0 Mpc" in z["info"], (along_x["title"], z["info"])
    assert z["map"]["smooth_mpc"] == 0 and "smooth" in z["greyed"], z["greyed"]
    np.testing.assert_allclose(plane_of(z["map"]), a[:, :, 15:19].astype(float).mean(axis=2).ravel(), rtol=1e-6)
    words.say("a box with unequal sides", [z["info"], z["title"], z["readout"], *(f"{k}: {t}" for k, t in z["greyed"].items())])


def t_unequal_arrows():
    """The velocity's arrows in a box with unequal sides, on the screen and in a saved picture: at their cells, along the velocity."""
    from PIL import Image
    d, n = TMP / "unequal_arrows", 32
    vel = np.zeros((n,) * 3 + (3,), np.float32)
    vel[:, n // 2:, :, :2] = 1000                                    # (only in the upper half, at 45 degrees)
    (d / "figure").mkdir(parents=True)
    (d / "output.vel").write_bytes(vel.tobytes())
    (d / "output.den").write_bytes(np.ones((n,) * 3, np.float32).tobytes())
    (d / "output.gui.json").write_text(json.dumps({"estimator": "dtfe", "box_mpc": [0, 40, 0, 20, 0, 10], "periodic": False}))
    steps({"tab": 5}, {"select": str(d / "output")}, {"set": {"field": "velocity", "axis": 2}}, {"set": {"component": "norm", "vectors": True}},
          {"grab": str(d / "seen.png")},
          {"save_bundle": {"dir": str(d / "figure")}}, dirs=(d,))
    ar = json.loads((d / "figure" / "figure.json").read_text())["panels"][0]["overlay"]["arrows"]
    x, y, u, v = (np.array(ar[k]) for k in "xyuv")
    there = np.hypot(u, v) > 0
    assert there.any() and (y[there] > 10).all() and not (y[~there] > 10).any() and np.allclose(u, v), (u[there][:3], v[there][:3])
    assert ar["key"]["text"] == "1000 km/s", ar["key"]
    pic = np.asarray(Image.open(d / "seen.png").convert("RGB")).astype(int)
    still, moving = ((np.abs(pic - c).max(-1) <= 2).nonzero() for c in ((68, 1, 84), (253, 231, 37)))       # (viridis: its ends)
    middle = int(still[0].min())                                     # the map's row where the velocity ends
    top, bottom = int(np.bincount(moving[0]).argmax()), middle + (middle - int(moving[0].min())) // 2
    white = (pic[:, 480:].min(-1) >= 250).sum(1)
    assert white[top:middle].sum() > 100 and not white[middle + 12:bottom].any(), (top, middle, bottom, white[top:middle].sum(), white[middle:bottom])
    return f"{there.sum()} arrows in the upper half"


def t_arrow_key():
    """The arrows' key stays over flow lines drawn with them."""
    from PIL import Image
    shots = [str(TMP / f"arrow_key{k}.png") for k in range(3)]
    steps({"tab": 5}, {"set": {"flow_mode": "off"}}, {"grab": shots[0]}, {"set": {"vectors": True}}, {"grab": shots[1]},
          {"set": {"flow_mode": "stream", "flow_count": 128, "flow_spread": "area"}}, {"grab": shots[2]})
    bare, arrows, both = (np.asarray(Image.open(f).convert("RGB")).astype(int) for f in shots)
    new = (bare != arrows).any(-1)
    right = int(np.flatnonzero(new.sum(0) > 60).max())               # (the dark box the key stands on)
    rows = np.flatnonzero(new[:, right - 40:right].all(1))
    key = np.s_[rows.min():rows.max(), right - 40:right]
    before, after = arrows[key].mean(-1), both[key].mean(-1)         # (means: Linux can give white letters coloured edges)
    text = before > 200
    assert text.sum() > 30 and (both != arrows).any() and after[text].min() > 150, (text.sum(), after[text].min())


def t_readout_arrows_contours():
    d = steps({"tab": 5}, {"hover": [3, 5], "dump": True},
              {"set": {"field": "velocity"}}, {"set": {"component": "norm", "vectors": True}, "dump": True},
              {"set": {"field": "density", "contours": True}, "dump": True},
              {"set": {"field": "velocity", "contours": False, "thickness": 5}}, {"set": {"component": "norm"}, "dump": True},
              {"set": {"field": "streams"}, "dump": True}, {"set": {"field": "vorticity", "thickness": 1}, "dump": True})
    a = G[(4, "ps_output", "a_den")]
    cell = BOX / N
    i, j = 3, N - 1 - 5
    r = numbers(d[0]["readout"])
    np.testing.assert_allclose(r[:2], [(i + 0.5) * cell, (j + 0.5) * cell], atol=6e-4)
    assert abs(r[-1] - float(a[N // 2, i, j])) < 1e-4 * abs(float(a[N // 2, i, j])), r
    # (a phase-space run's velocity is stored as sqrt(a) times the peculiar velocity: the map shows km/s)
    v = np.linalg.norm(G[(4, "ps_output", "a_vel")][N // 2, i, j].astype(float)) * np.sqrt(1 / 2.5)
    assert abs(numbers(d[1]["readout"])[-1] - v) < 1e-4 * v, (d[1]["readout"], v)   # follows the new map
    words.say("the readout under the mouse, density and velocity", [x["readout"] for x in d[:2]])
    ar = d[1]["map"].get("arrows")
    assert ar and ar["count"] > 0 and ar["weighting"] == "mass" and ar["ref"] > 0, ar
    slab = d[3]["map"]["arrows"]                # the mean over the map's slab, not its middle plane's
    assert slab["weighting"] == "mass" and abs(slab["ref"] / ar["ref"] - 1) > 1e-3, (slab, ar)
    # over another field the velocity's, over a vector field its own
    assert d[2]["map"]["arrows"] == ar and d[4]["map"]["arrows"] == slab and ar["of"] == "velocity", (d[2]["map"].get("arrows"), ar)
    curl = d[5]["map"]["arrows"]
    assert (curl["of"], curl["weighting"]) == ("vorticity", "volume") and curl["count"] == ar["count"], curl
    ct = d[2]["map"].get("contours")
    assert ct and ct["lines"] > 0 and len(ct["levels"]) >= 3, ct


def vector_run(n=96):
    """A DTFE-like run of n^3 cells: (its root, density, velocity, shear, divergence)."""
    d = TMP / "vector_run"
    root, rng = d / "ps_output", np.random.default_rng(21)
    x = np.indices((n,) * 3) * (2 * np.pi / n)
    wave = [np.sin(x[(k + 1) % 3] + k) + np.cos(2 * x[(k + 2) % 3] - x[k]) for k in range(3)]
    fields = {"a_den": np.exp(wave[0] + 0.5 * rng.standard_normal((n,) * 3)),
              "a_vel": np.stack([150 * w + 20 * rng.standard_normal((n,) * 3) for w in wave], -1),
              "a_velShear": rng.standard_normal((n, n, n, 5)) * 30 * np.exp(wave[1])[..., None],
              "a_velDiv": rng.standard_normal((n,) * 3) * 40 * np.exp(wave[2]) - 20}
    d.mkdir(exist_ok=True)
    for sfx, a in fields.items():
        fields[sfx] = a.astype(np.float32)
        fields[sfx].tofile(f"{root}.{sfx}")
    Path(f"{root}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 48] * 3, "redshift": 0.0}))
    return root, *(a.astype(float) for a in fields.values())


def mean_blocks(u, v, w, s):
    """The means of u and v by w over blocks of s x s cells."""
    lo = np.arange(0, len(u), s)
    total = lambda a: np.add.reduceat(np.add.reduceat(a, lo, 0), lo, 1)                    # noqa: E731
    return total(w * u) / total(w), total(w * v) / total(w)


def t_vector_map():
    """The velocity as a vector field, the first of its components: an arrow a block of cells, the density-weighted mean in the
    slice, its length and its colour the speed; smaller blocks zoomed in; a colour range of the whole cube's arrows; a slab,
    smoothed in 3D; no arrows in a comparison, in 3D and in the other components."""
    root, den, vel, *_ = vector_run()
    n = len(den)

    def blocks(axis, index, s):
        """The velocity along x and z of a slice, blocks of s x s cells: their middles, their means."""
        at = [np.take(a, index, axis) for a in (den, vel[..., 0], vel[..., 2])]
        lo = np.arange(0, n, s)
        mid = (lo + np.minimum(lo + s, n)) / 2
        return *np.meshgrid(mid, mid, indexing="ij"), *mean_blocks(at[1], at[2], at[0], s)

    fast = np.concatenate([np.hypot(*blocks(0, int((k + 0.5) * n / 16), 2)[2:]) for k in range(16)])
    d = [x for x in steps({"tab": 5}, {"select": str(root)}, {"set": {"axis": 1, "index": 30}}, {"set": {"field": "velocity"}},
                          {"hover": [20, 40], "dump": True},
                          {"zoom_view": 3.0}, {"dump": True}, {"zoom_view": 0.01}, {"set": {"log": True}, "dump": True}, {"set": {"log": False}},
                          {"set": {"component": "x"}, "dump": True}, {"set": {"field": "density"}}, {"set": {"field": "velocity"}, "dump": True},
                          {"set": {"component": "vectors"}}, {"set": {"view3d_style": "planes", "view3d_toggle": True}}, {"wait3d": 60000, "dump": True},
                          {"set": {"view3d_toggle": False}, "dump": True}, {"set": {"component": "norm"}}, {"set": {"view3d_toggle": True}}, {"wait3d": 60000},
                          {"set": {"view3d_toggle": False}, "dump": True}, dirs=(root.parent,)) if "outputs" in x]
    whole, zoomed, log, one, again, solid, back, norm = d
    assert whole["components"] == ["vectors", "norm", "x", "y", "z"] and "velocity, in-plane" in whole["title"], (whole["components"], whole["title"])
    assert "vectors" in whole["greyed"] and "arrows" not in whole["map"], whole["greyed"]
    for x, s, scale in ((whole, 2, "lin"), (zoomed, 1, "lin"), (log, 2, "log")):
        m, a = x["map"], {k: np.array(v) for k, v in x["map"]["vectors"].items()}
        span = np.percentile(np.log10(fast) if scale == "log" else fast, (0.5, 99.5))
        assert a["spacing"] == s and m["component"] == "vectors" and m["cube_range"], (a["spacing"], m["component"])
        if x is not zoomed:
            np.testing.assert_allclose((m["lo"], m["hi"]), span, rtol=1e-6)
        r, c, u, v = blocks(1, 30, s)
        speed = np.hypot(u, v)
        # each arrow the block's that it stands on
        i, j = np.round(a["x"] / s - 0.5).astype(int), np.round((n - a["y"]) / s - 0.5).astype(int)
        assert len(set(zip(i, j))) == len(i) and (x is zoomed or len(i) == speed.size), len(i)
        np.testing.assert_allclose((a["x"], n - a["y"]), (r[i, j], c[i, j]))
        assert (np.diff(speed[i, j]) >= -1e-9).all(), "the fastest on top"
        top = 10 ** m["hi"] if scale == "log" else m["hi"]
        size = 3.2 * np.minimum(speed[i, j] / top, 1) / speed[i, j]
        np.testing.assert_allclose((a["dx"], a["dy"]), (u[i, j] * size, -v[i, j] * size), rtol=1e-5, atol=1e-6)
        rgb = view({"op": "colorize", "values": speed[i, j].tolist(), "cmap": "viridis", "log": scale == "log", "clip_lo": 0.0, "clip_hi": 100.0,
                    "symmetric": False, "vrange": [m["lo"], m["hi"]]})["rgb"]
        off = np.abs(np.array(rgb).reshape(-1, 3) - np.stack([a["colours"] >> 16 & 255, a["colours"] >> 8 & 255, a["colours"] & 255], -1))
        assert off.max() <= 3, off.max()                             # (the file's float32 against these sums)
        np.testing.assert_allclose(plane_of(m), np.hypot(*np.moveaxis(np.delete(vel[:, 30], 1, -1), -1, 0)).ravel(), rtol=1e-6)
    x0, y0, x1, y1 = zoomed["view"]
    shown = [(i, j) for i in range(int(x0 * n), int(np.ceil(x1 * n))) for j in range(int((1 - y1) * n), int(np.ceil((1 - y0) * n)))]
    at = {(int(p), int(n - q)) for p, q in zip(zoomed["map"]["vectors"]["x"], zoomed["map"]["vectors"]["y"])}
    assert len(shown) >= 32 ** 2 and set(shown) <= at, (len(shown), len(at))
    # its other components are pictures; another field and back: arrows; its length chosen: that, also after 3D, which has no arrows
    assert (one["map"]["component"], one["map"]["cmap"]) == ("x", "viridis") and "vectors" not in one["map"], one["map"]["component"]
    assert again["map"]["component"] == back["map"]["component"] == "vectors" and "vectors" not in solid["components"], (again["map"]["component"], back["map"]["component"])
    assert "in-plane" not in solid["title"] and norm["map"]["component"] == "norm" and "vectors" not in norm["map"], (solid["title"], norm["map"]["component"])
    # its length kept for it, also by way of a field without one
    st = {"set": {"field": "density"}}, {"set": {"field": "velocity"}, "dump": True}
    length, *thick, one, two, smooth, flat = [x["map"] for x in steps(
        {"tab": 5}, {"select": str(root)}, {"set": {"axis": 1, "index": 30, "field": "velocity"}}, {"set": {"component": "norm"}}, *st, {"set": {"component": "vectors"}},
        {"set": {"thickness": 5}, "dump": True}, {"set": {"thickness": 12}, "dump": True}, {"set": {"thickness": 1, "smooth": 1.5, "smooth3d": True}},
        {"set": {"component": "x"}, "dump": True}, {"set": {"component": "z"}, "dump": True}, {"set": {"component": "vectors"}, "dump": True}, {"set": {"smooth2d": True}, "dump": True},
        dirs=(root.parent,)) if "map" in x]
    assert length["component"] == "norm", length["component"]

    def drawn(m, u, v, w):
        a = {k: np.array(x) for k, x in m["vectors"].items()}
        bu, bv = mean_blocks(u, v, w, 2)
        i, j = np.round(a["x"] / 2 - 0.5).astype(int), np.round((n - a["y"]) / 2 - 0.5).astype(int)
        size = 3.2 * np.minimum(np.hypot(bu, bv)[i, j] / m["hi"], 1) / np.hypot(bu, bv)[i, j]
        np.testing.assert_allclose((a["dx"], -a["dy"]), (bu[i, j] * size, bv[i, j] * size), rtol=1e-4, atol=1e-4)
        assert len(i) == bu.size, len(i)
    # a slab: the mean by mass through it, the colours those of slabs all through the cube
    for m, t in zip(thick, (5, 12)):
        def slab(at):
            rows = np.arange(at - (t - 1) // 2, at - (t - 1) // 2 + t) % n
            rho, vx, vz = (np.take(a, rows, 1) for a in (den, vel[..., 0], vel[..., 2]))
            return (rho * vx).sum(1) / rho.sum(1), (rho * vz).sum(1) / rho.sum(1), rho.sum(1)
        drawn(m, *slab(30))
        speeds = np.concatenate([np.hypot(*mean_blocks(*slab(int((k + 0.5) * n / 16)), 2)).ravel() for k in range(16)])
        np.testing.assert_allclose((m["lo"], m["hi"]), np.percentile(speeds, (0.5, 99.5)), rtol=1e-6)
    # smoothed in 3D: its two components' maps smoothed so, by the density of the slice
    drawn(smooth, *(plane_of(m).reshape(n, n) for m in (one, two)), den[:, 30])
    assert smooth["smooth3d"] and not flat["smooth3d"] and smooth["vectors"]["dx"] != flat["vectors"]["dx"], (smooth["smooth3d"], flat["smooth3d"])
    c = [x["map"] for x in steps({"tab": 5}, {"set": {"field": "velocity"}}, {"set": {"compare": COARSE}, "dump": True}, {"set": {"compare": ""}, "dump": True}) if "map" in x]
    assert c[0]["compared"] and "vectors" not in c[0] and c[1]["vectors"]["x"], [list(x) for x in c]
    words.say("the velocity as arrows", [whole["title"], whole["readout"], *(f"{k}: {t}" for k, t in whole["greyed"].items())])
    return f"{len(whole['map']['vectors']['x'])} arrows, {len(at)} zoomed in"


def t_own_looks():
    """The shear as its magnitude, plasma on a log scale, 0.5% left out at each end; a component of it and the divergence blue to
    red on a linear scale around 0, 2% left out; each field's clipping kept apart; a session of an older version."""
    root, _, _, shear, div = vector_run()
    n = len(div)
    xx, xy, xz, yy, yz = np.moveaxis(shear, -1, 0)
    size = np.sqrt(xx ** 2 + yy ** 2 + (xx + yy) ** 2 + 2 * (xy ** 2 + xz ** 2 + yz ** 2))
    stored = {"ps_gradient": "stored"}
    d = [x for x in steps({"tab": 5}, {"select": str(root)}, {"set": {"axis": 0, "index": 40}}, {"set": {"field": "shear"}}, {"set": stored, "dump": True},
                          {"set": {"component": "xy"}, "dump": True}, {"set": {"field": "divergence"}, "dump": True}, {"set": {"clip": 5.0}, "dump": True},
                          {"set": {"field": "density"}, "dump": True}, {"set": {"field": "divergence"}, "dump": True}, {"state": True}, dirs=(root.parent,))
         if "outputs" in x or "state" in x]
    st = d.pop()["state"]
    maps = [x["map"] for x in d]
    planes = [int((k + 0.5) * n / 16) for k in range(16)]

    def span(a, clip, log=False):
        v = a[planes].ravel()
        lo, hi = np.percentile(np.log10(v) if log else v, (clip, 100 - clip))
        return (lo, hi) if log or a.min() >= 0 else (-max(-lo, hi), max(-lo, hi))
    want = (("magnitude", "plasma", True, size, 0.5), ("xy", "RdBu_r", False, xy, 2), ("value", "RdBu_r", False, div, 2), ("value", "RdBu_r", False, div, 5))
    for m, (comp, cmap, log, a, clip) in zip(maps, want):
        assert (m["component"], m["cmap"], m["log"]) == (comp, cmap, log), (m["component"], m["cmap"], m["log"])
        np.testing.assert_allclose(plane_of(m), a[40].ravel(), rtol=1e-6)
        np.testing.assert_allclose((m["lo"], m["hi"]), span(a, clip, log), rtol=1e-6)
    assert d[0]["components"] == ["magnitude", "xx", "xy", "xz", "yy", "yz"], d[0]["components"]
    assert [m["clip"] for m in maps] == [0.5, 2, 2, 5, 0, 5], [m["clip"] for m in maps]
    assert st["looks"] == {"divergence": {"cmap": "RdBu_r", "log": False, "clip": 5.0}}, st["looks"]
    # an older version kept one clipping for all fields, and showed the velocity's length and the shear's first component
    old = {**{k: v for k, v in st.items() if k != "looks"}, "clip": 1.0, "looks": {"density": {"cmap": "inferno", "log": True}}}
    for field, comp, now in (("velocity", "norm", "vectors"), ("shear", "xx", "magnitude"), ("velocity", "y", "y"), ("gradient", "xx", "xx")):
        m = steps({"tab": 5}, {"select": str(root)}, {"restore": {**old, "field": field, "component": comp}, "dump": True}, dirs=(root.parent,))[-1]
        assert m["restored"] and m["map"]["component"] == now, (field, m["map"]["component"])


def t_2d_and_runs():
    d = steps({"tab": 5}, {"select": str(CUSTOM / "plane"), "dump": True},
              {"tab": 1}, {"runs_explore": COARSE, "dump": True})
    assert d[0]["selected"] and d[0]["output"] == str(CUSTOM / "plane"), d[0]["output"]
    m = d[0]["map"]
    assert (m["w"], m["h"], m["axis"]) == (32, 32, 2), (m["w"], m["h"], m["axis"])
    np.testing.assert_array_equal(plane_of(m), G["plane"].astype(float).ravel())
    words.say("a 2D output, its line", d[0]["info"])
    assert d[1]["tab"] == 4 and d[1]["right"] == "explore" and d[1]["output"] == COARSE, (d[1]["tab"], d[1]["output"])
    assert d[1]["map"]["w"] == NC


def t_enter():
    """Enter on a run of the Runs tab, and in All runs after a filter and the down arrow: that run in Explore, as a double click."""
    d = steps({"tab": 1}, {"runs": {}}, {"runs": {"filter": "ps_coarse 003", "enter": True}}, {"tab": 1}, {"results": "Runs"}, {"rescan": True},
              {"results": "Runs", "row": 0, "enter": True},
              {"tab": 1}, {"runs": {"filter": "nothing like it", "enter": True}})
    every, found, tab, none = (x for x in d if "output" in x or "rows" in x)
    assert [r[5] for r in found["rows"]] == ["ps_coarse"] and found["output"] == COARSE.replace("004", "003"), found
    assert tab["tab"] == 4 and tab["output"] != found["output"] and tab["output"].endswith("/" + every["rows"][0][5]), (tab, every["rows"][0])
    assert none["rows"] == [] and none["output"] == tab["output"], none


def t_new_outputs():
    """A job that made grids: Explore lists them at its end, and the map, the figure grid and the 3D view stay; the output on screen made
    again is shown as it is now. The green box opens the job's output; a failed job's red box stays beside it."""
    from PIL import Image
    root, own = TMP / "new outputs", TMP / "own outputs"
    folders = {n: root / "MINI" / f"snapdir_{n:03d}" for n in (3, 4, 5)}
    for d in folders.values():
        d.mkdir(parents=True, exist_ok=True)
        file = d / ("snap_005.0.hdf5" if d == folders[5] else f"combined_{d.name[-3:]}.hdf5")
        subprocess.run([str(LAMINA), "demo-snapshot", "--n", "16", "--out", str(file)], check=True, capture_output=True)
    before = grid(folders[3] / "ps_output.a_den", 16, rng=np.random.default_rng(5)).copy()
    grid(folders[3] / "ps_output.a_streams", 16, kind="streams", rng=np.random.default_rng(6))

    def job(*snaps, **more):
        return {"job": {"kind": "grids", "spec": {"data_root": str(root), "sim": "MINI", "snapshots": snaps, "grid": 16, **more}}}

    def file(name, what):
        return {"job": {"kind": "custom", "spec": {"input_file": str(what), "output_dir": str(own), "output_name": name, "grid": 16}}}
    merge = {"job": {"kind": "data", "spec": {"data_root": str(root), "sim": "MINI", "snapshots": [5], "merge_snapshots": True, "download_snapshots": False}}}
    flat, panels, solid = ({"set": {"axis": 1, "index": 5}}, {"set": {"grid_layout": "1x2", "grid_toggle": True}},
                           {"set": {"grid_toggle": False, "view3d_style": "planes", "view3d_toggle": True}})
    shots = {k: str(TMP / f"new-{k}.png") for k in ("map", "map after", "grid", "grid after", "3D", "3D after")}
    d = steps({"tab": 5}, flat, {"dump": True}, {"grab": shots["map"]}, job(4), {"dump": True}, {"grab": shots["map after"]},
              panels, {"dump": True}, {"grab": shots["grid"]}, file("bad", root / "none.hdf5"), file("mine", folders[3] / "combined_003.hdf5"),
              {"dump": True}, {"grab": shots["grid after"]},
              solid, {"wait3d": 60000}, {"grab": shots["3D"]}, file("mine too", folders[3] / "combined_003.hdf5"), {"wait3d": 60000}, {"grab": shots["3D after"]},
              {"set": {"view3d_toggle": False}}, job(3, start_over=True), {"dump": True},
              {"job": True, "next": "Open in Explore"}, merge, {"job": True, "next": "Use on the Grids tab"},
              file("mine", folders[3] / "combined_003.hdf5"), {"job": True, "next": "Open in Explore"}, {"dump": True}, root=root, dirs=())
    maps, jobs = [x for x in d if "map" in x], [x for x in d if "green" in x]
    first, second, grid_on, grid_after, again, opened = maps
    made, bad, mine, too, remade, _, merged, used, _, _ = jobs
    np.testing.assert_array_equal(plane_of(first["map"]), before[:, 5, :].astype(float).ravel())
    assert len(made["listed"]) == 2 and second["outputs"] == first["outputs"] + 1 and grid_after["outputs"] == grid_on["outputs"] + 1, (made, second["outputs"])
    assert {x["output"] for x in maps[:-1]} == {str(folders[3] / "ps_output")}, [x["output"] for x in maps]
    diff = {k: (v, grid_after["grid"].get(k)) for k, v in grid_on["grid"].items() if grid_after["grid"].get(k) != v}
    assert grid_on["grid"]["panels"] and list(diff) == ["sims"], diff          # (the menu of its rows has the new one too)
    for view in ("map", "grid", "3D"):
        a, b = (np.asarray(Image.open(shots[k]).convert("RGB")).astype(int)[:-24, 470:] for k in (view, f"{view} after"))
        assert a.shape == b.shape and np.abs(a - b).max() < 32 and len(np.unique(a)) > 20, (view, np.abs(a - b).max())   # (an outlined word: its edge)
    now = np.fromfile(folders[3] / "ps_output.a_den", "f4").reshape((16,) * 3)
    assert not np.array_equal(now, before)
    np.testing.assert_array_equal(plane_of(again["map"]), now[:, 5, :].astype(float).ravel())
    assert not made["red"] and bad["red"] and not bad["green"] and "bad" not in bad["red"], bad
    assert mine["red_while_running"] == mine["red"] == used["red"] and "/bad: <b>The run failed" in mine["red"], mine
    assert used["job_tab"] == 1 and used["job_snapshots"] == [5] and opened["output"] == str(own / "mine") and opened["tab"] == 4, (used, opened["output"])
    # made again with other values or cells: each view that shows it reads the file of now
    old = [grid(folders[k] / "ps_output.a_den", 16, rng=np.random.default_rng(k)).copy() for k in (3, 4)]
    over, under = ({"hover": [x, 40], "dump": True} for x in (40, 400))
    d = steps({"tab": 5}, {"select": str(folders[3] / "ps_output")}, {"set": {"index": 5, "grid_layout": "1x2"}}, {"press": "grid_fill_z", "dump": True},
              under, job(4, start_over=True), under, over, job(3, start_over=True, grid=24), over, {"set": {"nested_layout": "1x2", "view": "nested"}}, over,
              {"set": {"view": "map"}}, {"hover": [3, 3], "dump": True}, root=root, dirs=())
    new = [np.fromfile(folders[k] / "ps_output.a_den", "f4").reshape((n,) * 3) for k, n in ((3, 24), (4, 16))]
    d = [x for x in d if "outputs" in x][1:]
    for x, cube, view in zip(d, (old[1], new[1], old[0], new[0], new[0], new[0]), ("grid", "grid", "grid", "grid", "nested", "map")):
        *_, i, j, k, v = numbers(x["readout"])
        assert x["line"]["view"] == view and abs(v - cube[int(i), int(j), int(k)]) < 1e-4 * abs(v), (view, x["readout"], cube[int(i), int(j), int(k)])
        assert view == "map" or [p["n"] for p in x["grid"]["panels"]] == [len(cube), 24 if view == "nested" else 16], x["grid"]["panels"]
    words.say("the box after a job", [re.sub("<[^>]*>", "", x) for x in (made["green"], bad["red"], mine["red"].replace("<br>", " / "), mine["green"], merged["green"])])


def t_made_again():
    """A job that makes outputs on screen again: the comparison's and the figure grid's other output are shown as they are now, a
    zoomed region is, to be evaluated again, and on another grid the map itself, and the map after the 3D view and the figure grid."""
    root = TMP / "made again"
    a, b = (root / "MINI" / f"snapdir_{n:03d}" / "ps_output" for n in (3, 4))
    for o, seed in ((a, 5), (b, 7)):
        o.parent.mkdir(parents=True)
        subprocess.run([str(LAMINA), "demo-snapshot", "--n", "16", "--out", str(o.parent / f"combined_{o.parent.name[-3:]}.hdf5")],
                       check=True, capture_output=True)
        grid(Path(f"{o}.a_den"), 16, rng=np.random.default_rng(seed))

    def job(snap, n):
        return {"job": {"kind": "grids", "spec": {"data_root": str(root), "sim": "MINI", "snapshots": [snap], "grid": n, "start_over": True}}}

    def now(o, n, index):
        return np.fromfile(f"{o}.a_den", "f4").reshape((n,) * 3)[:, index, :].astype(float).ravel()

    def seen(*st):
        return [x for x in steps({"tab": 5}, {"select": str(a)}, {"set": {"axis": 1, "index": 5}}, *st, root=root, dirs=()) if "map" in x]
    dump, before = {"dump": True}, now(b, 16, 5)
    first, second = seen({"set": {"compare": str(b)}}, {"set": {"compare_mode": "diff"}}, dump, job(4, 16), dump)
    np.testing.assert_allclose(plane_of(first["map"]), now(a, 16, 5) - before, atol=1e-6)
    np.testing.assert_allclose(plane_of(second["map"]), now(a, 16, 5) - now(b, 16, 5), atol=1e-6)
    rows = [{"row": i, "root": str(o), "field": "density", "component": "value"} for i, o in enumerate((a, b))]
    panels = [[p["n"] for p in x["grid"]["panels"]] for x in seen({"restore": {"grid_rows": rows}}, {"set": {"grid_layout": "1x2", "grid_toggle": True}},
                                                                  dump, job(4, 24), dump)]
    assert panels == [[16, 16], [16, 24]], panels
    exact = {"zoom_kind_exact": True, "zoom_res": 32}
    evaluated, zoomed = seen({"set": exact}, {"drag": [4.0, 4.0, 10.0, 10.0]}, dump, job(3, 16), dump)
    was, z = evaluated["zoom"], zoomed["zoom"]
    assert was["shown"] and "shown" not in z and (z["state"], z["evaluate"]) == ("The output has changed: evaluate the zoom again", "") and z["steps"][0]["at"] == was["steps"][0]["at"], (was, z)
    np.testing.assert_array_equal(plane_of(zoomed["map"]), now(a, 16, 5))
    for n, on, off in ((24, {"view3d_style": "planes", "view3d_toggle": True}, {"view3d_toggle": False}),
                       (16, {"grid_layout": "1x2", "grid_toggle": True}, {"grid_toggle": False}), (24, {"axis": 1}, {"axis": 1})):
        x = seen({"set": on}, *[{"wait3d": 60000}] * ("view3d_toggle" in on), dump, job(3, n), {"set": off}, dump)[-1]
        assert x["info"].startswith(f"{n}³ grid") and x["map"]["w"] == n, (on, x["info"])
        np.testing.assert_array_equal(plane_of(x["map"]), now(a, n, x["map"]["index"]), err_msg=str(on))


def void_run():
    """A 32^3 density with underdense blobs in a periodic 50 Mpc box (as py_lamina_explore_voids_test)."""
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


def python_overlay(root, sigma, shape, dashed, axis, index, rmin=0.0, rmax=0.0, depth=0.0, n=32, box=50.0):
    """What grids.py / explore_voids.py draw for this slice, from lamina's catalogue (the same cache: no search)."""
    import grids as G
    pr = subprocess.run([str(LAMINA), "voids", str(root) + ".a_den", "--json", "--smooth-mpc", repr(sigma),
                         "--cache-dir", str(TMP / "cache" / "lamina")], capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    res = json.loads(pr.stdout.strip().splitlines()[-1])
    res["_centres"] = np.asarray(res["centres_mpc"], dtype=np.float64).reshape(-1, 3)
    res["_r_v"] = np.array([np.nan if v is None else v for v in res["r_v_mpc"]], dtype=np.float64)
    res["_shown"] = np.asarray(res["distinct"], dtype=bool)
    res["_r_eff"] = np.array([np.nan if v is None else v for v in res["r_eff_mpc"]], dtype=np.float64)
    res["_r_ell"] = G.drawn_ellipsoids(res)["r"]
    res["_shown_ell"] = G.ellipsoid_sample(res)
    radius = "_r_ell" if shape == "ellipsoid" else "_r_v"
    keep = np.asarray(res["_shown_ell" if radius == "_r_ell" else "_shown"], dtype=bool).copy()
    r = np.asarray(res[radius], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        if rmin > 0:
            keep &= r >= rmin
        if rmax > 0:
            keep &= r <= rmax
        if depth < 0:                                       # choice 28
            keep &= np.array([np.nan if v is None else v for v in res["delta"]], float) <= depth
    rows = np.nonzero(keep)[0]
    dd = G.drawn_ellipsoids(res)
    M = dd["M"][rows]
    other = (res["_r_v"][rows] if shape == "ellipsoid" else res["_r_eff"][rows]) if dashed else None
    v = {"rows": rows, "centres": res["_centres"][rows], "box": float(res["box_mpc"]), "shape": shape,
         "periodic": bool(res.get("periodic", True)), "r_v": res["_r_v"][rows], "M": M,
         "reach": np.sqrt(np.einsum("kij,kij->ki", M, M)), "other": other}
    cell = box / n
    rest = [a for a in range(3) if a != axis]
    ov = G.void_overlay(v, axis, (index + 0.5) * cell, rest, [0.0, 0.0], [box, box], n, n, cell / 2, v["periodic"])
    res["_v"] = v
    return [int(k) for k in rows], ov, res


def same_overlay(got, want):
    """lamina-app's overlay == grids.void_overlay's (ellipse angles mod 180: an eigenvector's sign)."""
    for kind in ("circles", "dashed", "marks", "ellipses"):
        g, w = got[kind], [list(x) for x in want[kind]]
        assert len(g) == len(w), (kind, len(g), len(w))
        for a, b in zip(g, w):
            if kind == "marks":
                assert np.allclose(a[:2], b[:2], rtol=1e-9, atol=1e-9) and a[2] == b[2] and a[3] == b[3], (kind, a, b)
                continue
            if kind == "ellipses":
                d = (a[4] - b[4]) % 180.0
                assert min(d, 180 - d) < 1e-6 or abs(a[2] - a[3]) < 1e-9, (a, b)
                a, b = a[:4] + a[5:], b[:4] + b[5:]
            assert np.allclose(a, b, rtol=1e-9, atol=1e-9), (kind, a, b)


def void_clicks(root, sig, at, ov, spheres, res):
    """A click inside an outline chooses the void: marked on the map with its number, not on saved images, and a line under
    the map with Go to its centre and Close up; a click outside every outline lets it go and asks for the streams."""
    from PIL import Image
    ell, n = ov["ellipses"], 32
    assert ell, "no ellipse on the slice"
    x, y, *_, k = ell[0]

    def outside(px, py):
        t = [(px - e[0], py - e[1], e[2] + 1, e[3] + 1, np.radians(e[4])) for e in ell]
        return all(((u * np.cos(a) + v * np.sin(a)) / rx) ** 2 + ((v * np.cos(a) - u * np.sin(a)) / ry) ** 2 > 1 for u, v, rx, ry, a in t) and \
            all(np.hypot(px - m[0], py - m[1]) > 3 for m in ov["marks"])
    free = next([i + 0.5, j + 0.5] for i in range(4, 28) for j in range(4, 28) if outside(i + 0.5, j + 0.5))
    marked, clean = TMP / "marked.png", TMP / "clean.png"
    grab = {name: str(TMP / f"void {name}.png") for name in ("in", "out")}
    shapes = [x for shape in ("ellipsoid", "sphere") for x in                        # (settings saved with the tick 'R_v too (dashed)')
              ({"restore": {"root": str(root), "void_shape": shape, "void_dashed": True}}, {"state": True})]
    d = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig}}, {"set": {"index": at}},
              {"click": [x, y], "dump": True}, {"grab": grab["in"]}, {"save": {"path": str(marked), "how": "screen"}},
              {"click": free, "dump": True}, {"grab": grab["out"]}, {"save": {"path": str(clean), "how": "screen"}},
              {"click": [x, y]}, {"set": {"index": (at + 7) % n}}, {"press": "void_go", "dump": True}, {"press": "void_close_up", "dump": True},
              {"press": "step_0"}, {"set": {"void_shape": "both"}, "dump": True}, {"set": {"void_rmin": 999.0}, "dump": True},
              {"set": {"void_rmin": 0.0}}, {"click": [x, y]}, {"set": {"grid_layout": "1x2", "grid_toggle": True}, "dump": True},
              {"click": free, "dump": True}, {"set": {"grid_toggle": False}, "dump": True},
              {"set": {"void_shape": "radii"}}, {"click": spheres["circles"][0][:2], "dump": True}, *shapes, dirs=(CUSTOM, root.parent))
    assert [e["state"]["void_shape"] for e in d if "state" in e] == ["both", "radii"], [e.get("state") for e in d]
    into, out, there, near, both, hidden, grid, grid_click, back, rings = (e for e in d if "outputs" in e)
    c, v = into["void_chosen"], into["voids"]
    assert v["info"].startswith(f"<b>void {k}</b>") and c["line"].startswith(f"<b>void {k}</b>"), (v["info"][:200], c["line"])
    r_ell, delta = res["_r_ell"][k], res["delta"][k]
    assert np.allclose(numbers(c["line"].split("</b>")[1]), [r_ell, delta], atol=0.0051), (c["line"], r_ell, delta)
    assert c["mark"] == str(k) and c["outlines"] == sum(e[5] == k for e in ell), c
    assert into["server"]["answer"] == "", into["server"]["answer"]          # (no snapshot here: the void alone)
    o = out["void_chosen"]
    assert not o["line"] and not o["mark"] and not out["voids"]["info"] and out["server"]["answer"], (o, out["server"])
    assert o["canvas_height"] == c["canvas_height"], "the map's size changes with a click"
    words.say("Voids: a void clicked", v["info"])
    words.say("Voids: under the map, inside an outline, outside, with R_v", [c["line"], f"{out['server']['answer']}  [{out['server']['answer_button']}]",
                                                                             both["void_chosen"]["line"]])
    shot = {name: np.asarray(Image.open(f).convert("RGB")) for name, f in grab.items()}
    area = np.s_[60:out["void_chosen"]["canvas_height"] * 3 // 4, shot["in"].shape[1] * 2 // 5:]
    assert (shot["in"][area] != shot["out"][area]).any(), "the void chosen is not marked on the map"
    saved = [np.asarray(Image.open(f).convert("RGB")).astype(int) for f in (marked, clean)]
    assert np.abs(saved[0] - saved[1]).max() < 16, "the void chosen is marked on a saved image"     # (letters drawn again: a few levels)
    centre, cell = res["_centres"][k], 50.0 / n
    for e in (there, near):
        assert e["map"]["index"] == int(np.floor(centre[0] / cell)) % n, (e["map"]["index"], centre)
    x0, y0, x1, y1 = near["view"]
    assert there["view"] == [0, 0, 1, 1] and np.isclose(x1 - x0, y1 - y0) and 2 * r_ell <= (x1 - x0) * 50.0 < 50.0, (near["view"], r_ell)
    assert x0 < centre[1] / 50.0 < x1 and y0 < 1 - centre[2] / 50.0 < y1, (near["view"], centre)
    assert not hidden["void_chosen"]["line"] and not hidden["void_chosen"]["mark"], hidden["void_chosen"]      # (left out by its size)
    for e in (grid, grid_click):
        assert not e["void_chosen"]["line"] and not e["void_chosen"]["mark"] and not e["server"]["answer"], (e["void_chosen"], e["server"])
    assert back["void_chosen"]["mark"] == str(k), back["void_chosen"]
    j = int(rings["void_chosen"]["mark"])                 # (R_v and, dashed, R_eff)
    assert np.allclose(numbers(rings["void_chosen"]["line"].split("</b>")[1]), [res["_r_v"][j], res["_r_eff"][j], res["delta"][j]], atol=0.0051), rings["void_chosen"]
    assert rings["void_chosen"]["outlines"] == sum(e[-1] == j for e in spheres["circles"] + spheres["dashed"]), (rings["void_chosen"], spheres)
    # the same void clicked again: the map, with all its outlines, is not drawn again
    log, again = [], [{"click": [x, y]}, {"sleep": 100}]
    steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig, "index": at}}, *again, *again, *again, dirs=(CUSTOM, root.parent),
          env={"LAMINA_PAINT_TIMES": "1", "LAMINA_STEP_LOG": "1"}, log=log)
    drawn = [t.count("paint ms") for t in log[0].split("\nstep ")]
    assert sum(drawn[-6:-4]) >= 1 and not any(drawn[-4:]), drawn
    # Close up on a void about as large as its box: its centre, on the whole slice
    big = ({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": 7.0, "void_shape": "sphere", "index": 10}, "dump": True})
    ring = steps(*big, dirs=(CUSTOM, root.parent))[-1]["voids"]["overlay"]["circles"][0]
    whole = steps(*big, {"click": ring[:2], "dump": True}, {"press": "void_close_up", "dump": True}, dirs=(CUSTOM, root.parent))[-2:]
    assert whole[0]["map"]["index"] != whole[1]["map"]["index"] and whole[1]["void_chosen"]["mark"] == str(ring[-1]), whole[1]["void_chosen"]
    assert not whole[1]["line"]["steps"] and whole[1]["view"] == [0, 0, 1, 1], (whole[1]["line"]["steps"], whole[1]["view"])
    return f"void {k} chosen, close up {(x1 - x0) * 50:.1f} Mpc wide"


def t_voids():
    """The voids on the map are lamina's, filtered by size and depth; the boxes say the standard smoothing in Mpc (10
    cells of a 512^3 grid of the box) and 'any' where nothing is left out."""
    root = void_run()
    sig = 3.2
    # the slice through the first void drawn (its centre's cell along x)
    first = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig}, "dump": True},
                  dirs=(CUSTOM, root.parent))[-1]
    rows0, _ov, res = python_overlay(root, sig, "ellipsoid", False, 0, first["map"]["index"])
    assert rows0, "no voids drawn"
    at = int(np.floor(res["_centres"][rows0[0]][0] / (50.0 / 32))) % 32
    d = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig, "index": at},
                                                  "dump": True},
              {"set": {"void_shape": "both"}, "dump": True},
              {"set": {"void_shape": "sphere"}, "dump": True},
              {"set": {"void_shape": "ellipsoid", "void_depth": -0.3}, "dump": True},
              {"set": {"void_depth": -1.0}, "dump": True}, {"set": {"void_sigma": 0.0}, "dump": True},
              {"set": {"void_shape": "radii", "void_depth": 0.0, "void_sigma": sig}, "dump": True},
              dirs=(CUSTOM, root.parent))
    d = [x for x in d if "outputs" in x]                    # the dumps (not the select step's note)
    v0 = d[0]["voids"]
    assert not d[4]["voids"]["rows"] and numbers(d[4]["voids"]["count"])[0] == 0, d[4]["voids"]["count"]
    assert numbers(d[5]["voids"]["sigma_text"]) == [0.977], d[5]["voids"]["sigma_text"]
    words.say("Voids: the smoothing's box, set and standard", [x["voids"]["sigma_text"] for x in (d[0], d[5])])
    words.say("Voids: the depth's box and the count", [f"{x['voids']['depth_text']}: {x['voids']['count']}" for x in d[2:5]])
    assert v0["enabled"] and v0["error"] is None and v0["minima"] > 0, v0
    idx = d[0]["map"]["index"]
    for dump, (shape, dashed, depth) in zip([*d[:4], d[6]], (("ellipsoid", False, 0.0), ("ellipsoid", True, 0.0), ("sphere", False, 0.0),
                                                             ("ellipsoid", False, -0.3), ("sphere", True, 0.0))):
        rows, ov, res = python_overlay(root, sig, shape, dashed, 0, idx, depth=depth)
        v = dump["voids"]
        assert v["rows"] == rows, (shape, dashed, depth, v["rows"], rows)
        same_overlay(v["overlay"], ov)
        assert bool(v["overlay"]["dashed"]) == dashed, (shape, dashed)
    assert len(d[3]["voids"]["rows"]) < len(d[0]["voids"]["rows"]), "the depth filter kept every void"
    said = void_clicks(root, sig, at, d[0]["voids"]["overlay"], d[6]["voids"]["overlay"], res)
    # the field the voids are found in, one press away; not possible (memory): greyed, the reason as its tooltip
    st = ({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig, "thickness": 3, "smooth": 1.0}, "dump": True},
          {"press": "void_density", "dump": True}, {"set": {"smooth2d": True}, "dump": True})
    a, b, c = (x for x in steps(*st, dirs=(CUSTOM, root.parent)) if "outputs" in x)
    assert a["voids"]["density_button"] == c["voids"]["density_button"] and not b["voids"]["density_button"], b["voids"]
    m = b["map"]
    assert (m["field"], m["thickness"]) == ("density", 1) and abs(m["smooth_mpc"] - sig) < 1e-9, m
    low = [x for x in steps(*st, dirs=(CUSTOM, root.parent), env={"LAMINA_FREE_GB": "4"}) if "outputs" in x][0]["voids"]
    words.say("Voids: the button of the density they are found in, why not", [low["density_button"], low["density_why"]])
    return f"{v0['minima']} minima, {len(d[0]['voids']['rows'])} drawn, {len(d[3]['voids']['rows'])} at δ ≤ -0.3; {said}"


def python_critical(root, sigma, axis, index, persist=0.0, box_only=False, kinds=(0, 1, 2, 3), n=32, box=50.0,
                    field="density", grid=None):
    """explore_critical._crit_overlay's points [x, y, kind, own, row] from lamina critical's JSON (the same cache)."""
    import grids as G
    pr = subprocess.run([str(LAMINA), "critical", str(root) + ".a_den", "--field", field, "--smooth-mpc",
                         repr(sigma), "--cache-dir", str(TMP / "cache" / "lamina"),
                         *(["--grid", str(grid)] if grid else [])],
                        capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    res = json.loads(pr.stdout.strip().splitlines()[-1])
    nan = lambda v: np.array([np.nan if (x is None or isinstance(x, str)) else x for x in v], float)
    cell = box / n
    rest = [a for a in range(3) if a != axis]
    pts = []
    for t, k in enumerate(("minima", "saddle1", "saddle2", "maxima")):
        if t not in kinds:
            continue
        p = res["points"][k]
        keep = np.ones(len(p["nu"]), bool)
        with np.errstate(invalid="ignore"):
            if persist > 0:
                keep &= nan(p["persistence"]) >= persist
        if box_only and k in ("minima", "maxima"):
            keep &= np.asarray(p["box_extremum"], bool)
        keep &= ~np.asarray(p["split"], bool)           # the grid's split points: not drawn
        rows = np.nonzero(keep)[0]
        if not len(rows):
            continue
        c = np.asarray(p["pos_mpc"], float).reshape(-1, 3)[rows]
        for x, y, j, own in G.void_marks(c, np.full(len(rows), float(res["sigma_mpc"])), float(res["box_mpc"]),
                                         axis, (index + 0.5) * cell, rest, [0.0, 0.0], [box, box], n, n, cell / 2,
                                         bool(res.get("periodic", True))):
            pts.append([x, y, t, bool(own), int(rows[j])])
    return pts, res


def t_critical():
    root = void_run()
    sig = 3.2
    d = steps({"tab": 5}, {"select": str(root)}, {"set": {"void_sigma": sig, "crit": True}, "dump": True},
              {"set": {"crit_persist": 0.2}, "dump": True},
              {"set": {"crit_box": True}, "dump": True},
              {"set": {"crit_saddle1": False, "crit_saddle2": False}, "dump": True},
              dirs=(CUSTOM, root.parent))
    d = [x for x in d if "outputs" in x]
    c0 = d[0]["critical"]
    assert c0["ticked"] and c0["error"] is None and not c0["searching"], c0
    m = d[0]["map"]
    for dump, (persist, box_only, kinds) in zip(d, ((0.0, False, (0, 1, 2, 3)), (0.2, False, (0, 1, 2, 3)),
                                                    (0.2, True, (0, 1, 2, 3)), (0.2, True, (0, 3)))):
        want, res = python_critical(root, sig, m["axis"], m["index"], persist, box_only, kinds)
        got = dump["critical"]["points"]
        assert len(got) == len(want), (persist, box_only, kinds, len(got), len(want))
        for a, b in zip(got, want):
            assert np.allclose(a[:2], b[:2], rtol=1e-9, atol=1e-9) and a[2:] == b[2:], (a, b)
    n0, n1 = (len(d[k]["critical"]["points"]) for k in (0, 1))
    assert n1 < n0, "the persistence cut kept every point"
    shown = [sum(1 for _ in r) for r in c0["rows"]]           # (the note counts what is drawn; nothing counts beside it)
    assert set(shown) <= set(numbers(c0["note"])), (shown, c0["note"])
    # the readout names the point under the mouse
    x, y, t, _own, row = d[0]["critical"]["points"][0]
    h = steps({"tab": 5}, {"select": str(root)}, {"set": {"void_sigma": sig, "crit": True}},
              {"hover": [int(x), int(y)], "dump": True}, dirs=(CUSTOM, root.parent))
    r = [z for z in h if "outputs" in z][0]["readout"]
    words.say("critical points: the persistence's unit, the note, the status bar, the readout on a point",
              [c0["suffix"], c0["note"], d[0]["status_bar"], r])       # (the density's persistence is in ln(1 + delta))
    # a smoothed map: the points follow the map's own smoothing (default), or the voids' sigma when chosen
    s = steps({"tab": 5}, {"select": str(root)}, {"set": {"void_sigma": sig, "smooth": 2.0, "crit": True}, "dump": True},
              {"set": {"crit_smooth": 1}, "dump": True}, dirs=(CUSTOM, root.parent))
    s = [z for z in s if "outputs" in z]
    ms = s[0]["map"]
    assert ms["smooth_mpc"] > 0 and abs(ms["smooth_mpc"] - sig) > 1e-3, ms["smooth_mpc"]
    c, cv = s[0]["critical"], s[1]["critical"]
    assert c["smooth"] == "map" and abs(c["sigma"] - ms["smooth_mpc"]) < 1e-9, (c["smooth"], c["sigma"])
    want, rm = python_critical(root, ms["smooth_mpc"], ms["axis"], ms["index"], 0.0, False, (0, 1, 2, 3))
    assert abs(float(rm["sigma_mpc"]) - ms["smooth_mpc"]) < 1e-6 and len(c["points"]) == len(want), \
        (rm["sigma_mpc"], len(c["points"]), len(want))
    assert cv["smooth"] == "voids" and abs(cv["sigma"] - sig) < 1e-9, (cv["smooth"], cv["sigma"])
    want, _ = python_critical(root, sig, ms["axis"], ms["index"], 0.0, False, (0, 1, 2, 3))
    assert len(cv["points"]) == len(want), (len(cv["points"]), len(want))
    return (f"{n0} points on the slice, {n1} with persistence >= 0.2, Euler {res['euler']}; "
            f"{len(c['points'])} at the map's sigma {ms['smooth_mpc']:.3g}")


def t_overlay_look():
    """The overlays' colours, dashes and markers are one table: the field's own extrema are of the same amber on the screen and in a
    figure, and a figure's description carries the table to the script, which draws with nothing else."""
    from PIL import Image
    src, out = void_run(), TMP / "look"
    out.mkdir(exist_ok=True)
    root = out / "ps_output"
    for end in (".a_den", ".gui.json"):
        shutil.copy(f"{src}{end}", f"{root}{end}")
    x = np.indices((32,) * 3) * (2 * np.pi / 32)
    (200 * np.sin(x[0]) * np.sin(x[1] + 1) * np.sin(2 * x[2])).astype(np.float32).tofile(f"{root}.a_velDiv")
    on = {"field": "divergence", "voids": True, "void_sigma": 3.2}
    for i in (8, 24):
        (out / str(i)).mkdir()
    each = [s for i in (8, 24) for s in ({"set": {**on, "index": i}, "dump": True}, {"grab": str(out / f"{i}.png")}, {"save_bundle": {"dir": str(out / str(i))}})]
    steps({"tab": 5}, {"select": str(root)}, *each, dirs=(CUSTOM, out))
    figures = {i: json.loads((out / str(i) / "figure.json").read_text()) for i in (8, 24)}
    i, f = next((i, f) for i, f in figures.items() if any(own for *_, own in f["panels"][0]["overlay"]["voids"]["points"]))
    style = f["style"]
    assert style["amber"] == [1.0, 0.75, 0.2] and (style["dash"], style["dots"]) == ([4, 3], [1, 2]) and [k for k, _ in style["critical"]] == list("ox^+"), style

    def amber(path, rgb=(255, 191, 51)):
        return int((np.abs(np.asarray(Image.open(path).convert("RGB")).astype(int) - rgb).max(-1) <= 2).sum())
    screen = amber(out / f"{i}.png")
    assert screen > 3 and not amber(out / f"{i}.png", (255, 196, 0)), (screen, amber(out / f"{i}.png", (255, 196, 0)))
    folder, drawn = out / str(i), {}
    p = subprocess.run([str(APP), "--draw-figure", str(folder), str(out / "app.png")], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-800:]
    for name, colour in (("as it is", style["amber"]), ("green", [0.0, 1.0, 0.0])):
        (folder / "figure.json").write_text(json.dumps({**f, "style": {**style, "amber": colour}}))
        p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_explore_figure.py"), str(folder), str(out / f"{name}.png")], capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stderr[-800:]
        drawn[name] = amber(out / f"{name}.png"), amber(out / f"{name}.png", (0, 255, 0))
    assert amber(out / "app.png") > 3 and drawn["as it is"][0] > 3 and not drawn["as it is"][1] and not drawn["green"][0] and drawn["green"][1] > 3, (amber(out / "app.png"), drawn)
    return f"{screen} amber pixels on the screen, {amber(out / 'app.png')} in the app's figure, {drawn['as it is'][0]} in the script's"


def t_critical_grids():
    """A divergence map's critical points are those of the derivative it shows (the mean field's grid, none before it is
    written; the stored stream average), the potential's those of its own grid; the curvature is in the map's unit."""
    import h5py
    src, sig, z = void_run(), 3.2, 1.0
    d = TMP / "critgrids"
    d.mkdir(exist_ok=True)
    root = d / "ps_output"
    shutil.copy(f"{src}.a_den", f"{root}.a_den")
    snapshot(d / "combined_000.hdf5", 50e3, z)          # (the units lamina meanfield reads)
    with h5py.File(d / "combined_000.hdf5", "a") as f:
        f["Header"].attrs.update(HFreeUnits=1, NumPart_ThisFile=[0, 32 ** 3, 0, 0, 0, 0], MassTable=[0, 1.0, 0, 0, 0, 0],
                                 Omega0=0.3, OmegaLambda=0.7)
    k = np.fft.fftfreq(32)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    k2[0, 0, 0] = 1
    rng = np.random.default_rng(12)
    a = [np.fft.ifftn(np.fft.fftn(rng.standard_normal((32,) * 3)) / k2).real for _ in range(4)]
    np.stack(a[:3], -1).astype(np.float32).tofile(f"{root}.a_vel")
    a[3].astype(np.float32).tofile(f"{root}.a_velDiv")
    Path(f"{root}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 50] * 3, "redshift": z}))

    def look(*sets):
        """The critical dump of each step, the points' readout for the first point drawn, and the maps."""
        st = [{"tab": 5}, {"select": str(root)}, {"set": {"void_sigma": sig, "crit": True}}]
        out = [x for x in steps(*st, *({"set": s, "dump": True} for s in sets), dirs=(d,)) if "outputs" in x]
        pt = out[-1]["critical"]["points"]
        h = steps(*st, *({"set": s} for s in sets), {"hover": [int(pt[0][0]), int(pt[0][1])], "dump": True},
                  dirs=(d,)) if pt else []
        return out, next((x["readout"] for x in h if "outputs" in x), "")

    def same(dump, field, grid=None):
        m, c = dump["map"], dump["critical"]
        want, res = python_critical(root, sig, m["axis"], m["index"], field=field, grid=grid)
        assert want and len(c["points"]) == len(want), (field, grid, len(c["points"]), len(want), c["note"])
        for p, q in zip(c["points"], want):
            assert np.allclose(p[:2], q[:2], rtol=1e-9, atol=1e-9) and p[2:] == q[2:], (field, grid, p, q)
        return res

    def curvature(readout, res, unit, scale):
        got = re.search(r"\(([^()]*,[^()]*,[^()]*)\) (\S.*)$", readout)
        assert got[2] == unit, readout
        got = [float(v) for v in got[1].split(",")]
        eig = np.concatenate([np.asarray(p["eig_mpc2"], float).reshape(-1, 3) for p in res["points"].values()])
        assert np.min(np.max(np.abs(eig * scale / np.asarray(got) - 1), axis=1)) < 0.01, (got, unit)

    (none,), _ = look({"field": "divergence"})
    assert not none["critical"]["points"] and "mean-field" in none["critical"]["tip"], none["critical"]
    pr = subprocess.run([str(LAMINA), "meanfield", str(root), "--extra", "potential"], capture_output=True, text=True,
                        timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    (mean, stored), readout = look({"field": "divergence"}, {"ps_gradient": "stored"})
    same(mean, "divergence", f"{root}.a_velDivMean")
    res = same(stored, "divergence")
    curvature(readout, res, "km/s/Mpc³", (1 + z) ** -0.5)
    _, res = python_critical(root, sig, 0, 0, field="potential", grid=f"{root}.a_phi")
    at = int(res["points"]["saddle1"]["pos_mpc"][0] / (50 / 32))           # (a slice with a point on it)
    (phi,), readout = look({"field": "potential", "axis": 0, "index": at})
    curvature(readout, same(phi, "potential", f"{root}.a_phi"), "(km/s)²/Mpc²", 1.0)
    # the persistence limit: one per unit, each "any" until it is set
    limits = [x["critical"]["persist"] for x in look({"crit_persist": 0.3}, {"field": "potential"}, {"crit_persist": 1.5},
                                                     {"field": "density"}, {"field": "potential"})[0]]
    assert limits == ["0.30 ln(1+δ)", "any", "1.50 σ", "0.30 ln(1+δ)", "1.50 σ"], limits


def t_search_times():
    """A search for the voids or the critical points says how long the last ones like it took, asks first when that is
    long, and says the seconds alone when there was none."""
    root = void_run()
    own = TMP / "search times"
    env = {"LAMINA_CACHE_DIR": str(own), "LAMINA_NO_OVERLAYS_AHEAD": "1"}
    subprocess.run([str(LAMINA), "critical", f"{root}.a_den", "--smooth-cells", "2"], check=True, capture_output=True, timeout=300,
                   env=plain_env(TMP, **env))
    store = own / "run-times.jsonl"
    line = json.loads(store.read_text())
    assert line["like"] == "density, smoothed over 2 cells" and line["cells"] == 32 ** 3, line
    store.write_text(json.dumps({**line, "seconds": 3000}) + "\n" + json.dumps({**line, "kind": "voids", "like": "smoothed over 2 cells", "seconds": 1200}) + "\n")

    def notes(sigma):
        d = steps({"tab": 5}, {"select": str(root)}, {"set": {"void_sigma": sigma, "voids": True}, "no_wait": True, "dump": True},
                  {"set": {"voids": False, "crit": True}, "no_wait": True, "dump": True}, dirs=(CUSTOM, root.parent), env=env)
        voids, crit = [x for x in d if "outputs" in x]
        return [voids.get("asked", ""), voids["voids"]["note"].split("\n")[0], crit["critical"]["note"].split("\n")[0]]
    for cells, sigma, found in ((2, 3.2, True), (4, 6.4, False)):          # (none has run at 4 cells)
        asked, voids, crit = got = notes(sigma)
        assert bool(asked) == found, got
        assert [numbers(text)[-1] == want for text, want in ((voids, 20), (crit, 50))] == [found, found], got       # (min)
        words.say(f"a search over {cells} cells, {'one like it took long' if found else 'none like it before'}: the question, the voids, the critical points", got)


def t_overlay_memory():
    """A search that needs more than is free asks first: No is said on the page and starts nothing; a kept result
    draws without a question; voids found on a coarser grid say so as long as they are shown."""
    root = void_run()
    sig = 3.2
    subprocess.run([str(LAMINA), "critical", f"{root}.a_den", "--smooth-mpc", str(sig), "--cache-dir",
                    os.environ["LAMINA_CACHE_DIR"]], check=True, capture_output=True, timeout=300)      # (kept)
    env = {"LAMINA_FREE_GB": "0.0001", "LAMINA_NO_OVERLAYS_AHEAD": "1"}
    d = steps({"tab": 5}, {"select": str(root)}, {"heavy": False},
              {"set": {"void_sigma": sig, "crit": True}, "dump": True},
              {"set": {"void_sigma": 3.4}, "dump": True}, {"set": {"voids": True}, "dump": True},
              dirs=(CUSTOM, root.parent), env=env)
    kept, crit, voids = [x for x in d if "outputs" in x]
    assert kept["critical"]["points"] and "asked_heavy" not in kept, (kept["critical"]["note"], kept.get("asked_heavy"))
    assert not crit["critical"]["points"] and not voids["voids"]["rows"], (crit["critical"], voids["voids"])
    words.say("a search that memory is short for: the question, then the note",
              [crit["asked_heavy"], crit["critical"]["note"], voids["asked_heavy"], voids["voids"]["note"]])
    d = steps({"tab": 5}, {"select": str(root)}, {"set": {"void_sigma": 12.5, "voids": True}, "dump": True},
              {"set": {"index": 3, "void_depth": -0.01}, "dump": True}, dirs=(CUSTOM, root.parent),
              env={**env, "LAMINA_FREE_GB": str((4e9 + 5e5) / 2 ** 30)})
    said = []
    for x in [x for x in d if "outputs" in x]:
        v = x["voids"]
        assert v["minima"] > 0 and "asked_heavy" not in x, v
        said.append(v["note"])
    words.say("voids found on a coarser grid", said)


def t_overlay_ahead():
    """A search ahead of the tick that fails is not started again by itself: one try each for the critical points and
    the voids; the tick tries once more and says the error."""
    if sys.platform == "win32":
        raise Skip("a shell script stands in for lamina")
    root = void_run()
    repo = TMP / "repo"
    repo.mkdir(exist_ok=True)
    for f in REPO.iterdir():
        if f.name != "lamina" and not (repo / f.name).exists():
            (repo / f.name).symlink_to(f)
    log = TMP / "searches"
    log.write_text("")
    (repo / "lamina").write_text(f"#!/bin/sh\ncase $1 in voids|critical) echo $1 >> '{log}'; echo 'no luck' >&2; exit 1;; "
                                 f"esac\nexec '{LAMINA}' \"$@\"\n")
    (repo / "lamina").chmod(0o755)
    env = {"LAMINA_REPO": str(repo), "LAMINA_FREE_GB": "16"}
    os.environ.pop("LAMINA_NO_OVERLAYS_AHEAD", None)
    d = steps({"tab": 5}, {"select": str(root)}, {"sleep": 6000}, {"dump": True}, {"set": {"crit": True}, "dump": True},
              dirs=(CUSTOM, root.parent), env=env)
    a, b = [x for x in d if "outputs" in x]
    said = log.read_text().split()
    assert said[:2] == ["critical", "voids"] and said.count("voids") == 1, said
    assert said.count("critical") == 2, said                  # (ahead, and ticked)
    assert not a["critical"]["note"] and "no luck" in b["critical"]["note"], (a["critical"]["note"], b["critical"]["note"])


def logged_searches(name, first="exec"):
    """A folder with a lamina that writes each of its searches ('ahead' or 'asked', then its words) to a log: (its environment,
    the log)."""
    if sys.platform == "win32":
        raise Skip("a shell script stands in for lamina")
    repo, log = TMP / name, TMP / f"{name}.log"
    repo.mkdir(exist_ok=True)
    for f in REPO.iterdir():
        if f.name != "lamina" and not (repo / f.name).exists():
            (repo / f.name).symlink_to(f)
    log.write_text("")
    (repo / "lamina").write_text(f"#!/bin/sh\ncase $1 in voids|critical) echo ${{LAMINA_BACKGROUND:+ahead}} \"$@\" >> '{log}';; "
                                 f"esac\n{first} '{LAMINA}' \"$@\"\n")
    (repo / "lamina").chmod(0o755)
    return {"LAMINA_REPO": str(repo), "LAMINA_FREE_GB": "16", "LAMINA_CACHE_DIR": str(TMP / f"{name} cache")}, log


def t_next_searches():
    """Critical points ticked: those of the smoothing one step on are found ahead, so that step starts no search and shows
    the points that a search of its own finds; a value typed over at once starts at most one more."""
    root = void_run()
    env, log = logged_searches("next searches")
    os.environ.pop("LAMINA_NO_OVERLAYS_AHEAD", None)
    st = [{"tab": 5}, {"select": str(root)}, {"set": {"smooth": 2.0, "crit": True}}, {"set": {"smooth": 2.25}, "dump": True}]
    d = steps(*st, {"sleep": 9000}, {"set": {"smooth": 2.5}, "dump": True}, dirs=(CUSTOM, root.parent), env=env)
    before, after = [x["critical"] for x in d if "outputs" in x]
    searches = lambda: [x.split() for x in log.read_text().splitlines() if "--status" not in x]
    said = searches()
    ahead = [x for x in said if x[0] == "ahead"]
    at = lambda x: float(x[x.index("--smooth-mpc") + 1]) if "--smooth-mpc" in x else 0.0
    assert [at(x) for x in said if x[0] == "critical"][-1] == 2.25 and 2.5 in [at(x) for x in ahead], said
    assert not [x for x in said if x[0] == "critical" and at(x) == 2.5], said
    alone = steps(*st[:2], {"set": {"smooth": 2.5, "crit": True}, "dump": True}, dirs=(CUSTOM, root.parent),
                  env={**env, "LAMINA_CACHE_DIR": str(TMP / "next alone"), "LAMINA_NO_OVERLAYS_AHEAD": "1"})
    alone = [x["critical"] for x in alone if "outputs" in x][0]
    assert after["points"] and after == alone and after != before, (len(after["points"]), len(alone["points"]))
    log.write_text("")
    d = steps(*st[:2], *({"set": {"void_sigma": 3 + 0.5 * k, "voids": True}, "no_wait": True} for k in range(6)),
              {"set": {"void_sigma": 6.0}, "dump": True}, dirs=(CUSTOM, root.parent), env={**env, "LAMINA_NO_OVERLAYS_AHEAD": "1"})
    v = [x["voids"] for x in d if "outputs" in x][0]
    said = searches()
    assert v["rows"] and at(said[-1]) == 6.0 and len(said) <= 2, (said, v["note"])
    # voids ticked: once their smoothing is stepped, the next one that way is found ahead; after a value typed none is
    log.write_text("")
    start = (*st[:2], {"set": {"void_sigma": 3.4, "voids": True}}, {"sleep": 6000}, {"step": {"void_sigma": 1}})
    d = steps(*start, {"sleep": 9000}, {"step": {"void_sigma": 1}}, {"sleep": 1500}, {"set": {}, "dump": True}, dirs=(CUSTOM, root.parent), env=env)
    v, dump = [x["voids"] for x in d if "outputs" in x][0], searches()
    found = [(x[0], at(x)) for x in dump if "voids" in x[:2]]                   # ("ahead", or "voids": asked for)
    assert [k for k, _ in found[:3]] == ["voids", "voids", "ahead"], found
    assert np.allclose([q for _, q in found[:3]], 3.4 + 50 / 32 * np.arange(3), rtol=0, atol=1.1e-3), found      # (three decimals)
    assert ("voids", found[2][1]) not in found and v["rows"], (found, v["note"])
    alone = steps(*st[:2], {"set": {"void_sigma": found[2][1], "voids": True}, "dump": True}, dirs=(CUSTOM, root.parent),
                  env={**env, "LAMINA_CACHE_DIR": str(TMP / "voids alone"), "LAMINA_NO_OVERLAYS_AHEAD": "1"})
    assert v == [x["voids"] for x in alone if "outputs" in x][0], v
    return f"{len(after['points'])} points shown without a search; {len(said)} search(es) for 7 values"


def flow_cpp(req):
    """lamina explore flow's lines for a request (the app must draw the same)."""
    p = subprocess.run([str(LAMINA), "explore", "flow", "--root", str(ROOT), "--dir", str(CUSTOM)],
                       input=json.dumps([req]), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)[0]


def same_lines(got, want):
    num = lambda v: np.nan if v is None or isinstance(v, str) else float(v)
    assert len(got) == len(want), (len(got), len(want))
    for a, b in zip(got, want):
        a = np.array([[num(x) for x in p] for p in a], float)
        b = np.array([[num(x) for x in p] for p in b], float)
        assert a.shape == b.shape and np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True), (a.shape, b.shape)


def t_flow():
    d = steps({"tab": 5}, {"set": {"flow_mode": "stream"}, "dump": True},
              {"set": {"flow_colour": "speed"}, "dump": True},
              {"set": {"flow_mode": "path", "flow_colour": "across"}, "dump": True},
              {"set": {"flow_mode": "streak"}, "dump": True},
              {"set": {"index": 3}, "dump": True},
              {"set": {"flow_mode": "off"}, "dump": True},
              {"set": {"flow_count": 24}, "dump": True}, {"set": {"flow_count": 200}, "dump": True},
              {"set": {"flow_count": 0}, "dump": True}, {"set": {"flow_count": 5}, "dump": True},
              {"set": {"flow_mode": "particles", "flow_count": 300}, "dump": True},
              {"set": {"flow_mode": "stream"}, "dump": True}, {"set": {"flow_mode": "particles"}, "dump": True},
              {"set": {"flow_count": 100}, "dump": True})
    d = [x for x in d if "outputs" in x]
    m = d[0]["map"]
    cell = BOX / N
    rest = [a for a in range(3) if a != m["axis"]]
    base = {"op": "compute", "output": FINE, "axis": m["axis"], "rest": rest, "lo": [0.0, 0.0], "hi": [BOX, BOX],
            "count": 32, "position": (m["index"] + 0.5) * cell}
    other = str(ROOT / "TNG50-3-Dark" / "snapdir_003" / "ps_output")
    reqs = [dict(base, mode="stream"), dict(base, mode="stream"), dict(base, mode="path", other=other),
            dict(base, mode="streak", other=other),
            dict(base, mode="streak", other=other, position=3.5 * cell)]
    for k, (dump, req) in enumerate(zip(d, reqs)):
        f = dump["flow"]
        want = flow_cpp(req)
        assert "error" not in want, want
        assert not f["busy"] and f["lines"], (k, f["note"])
        same_lines(f["lines"], want["lines"])
        assert f["heads"] == len(want["heads"]), (k, f["heads"], len(want["heads"]))
        assert f["segments"] == sum(len(ln) - 1 for ln in want["lines"] if len(ln) >= 2), k
    f0, f1, f2, f4 = (d[k]["flow"] for k in range(4))
    assert len(f0["from"]) == 1 and not f0["from_enabled"] and f2["from_enabled"], (f0["from"], f2)
    assert f0["key_label"] and len({g[1] for g in f0["groups"]}) > 3, f0["groups"][:5]
    assert numbers(f1["key_range"][0]) == [0], f1["key_range"]
    assert all(f["colour_shown"] and f["spread_shown"] for f in (f0, f1, f2, f4))
    assert not d[5]["flow"]["colour_shown"] and not d[5]["flow"]["spread_shown"]
    words.say("flow lines: the snapshot they start from, then each kind's note and its key", [
        *f0["from"], *(f"{name}: {x['note']}" + (f" (key: {x['key_label']})" if x["key_label"] else "") for name, x in
                       zip(("streamlines", "by speed", "path lines", "streaklines"), (f0, f1, f2, f4)))])
    guess = "no Omega0 in the snapshot's header: Planck 2015's"            # what the times of the moving kinds are made with
    assert guess in f2["note"] and guess in f4["note"] and "Planck" not in f0["note"] + f1["note"], [f["note"] for f in (f0, f1, f2, f4)]
    assert "distance" in f2["key_label"], f2["key_label"]
    alphas = sorted({round(g[0], 3) for g in f2["groups"]})
    assert alphas and set(alphas) <= {0.28, 0.44, 0.6, 0.76, 0.92}, alphas   # a path line fades in to its later end
    assert f4["dots"] > 0, f4
    assert d[5]["flow"]["note"] == "" and "lines" not in d[5]["flow"], d[5]["flow"]
    counts = [d[k]["flow"]["count"] for k in range(6, 10)]
    assert f0["count"] == 32 and counts == [24, 128, 1, 5], (f0["count"], counts)   # any whole number, 1 .. 128
    # particle paths go to 256 a side; the other modes stop at 128 and give the choice back after
    pc = [(d[k]["flow"]["count"], d[k]["flow"]["count_max"]) for k in range(10, 14)]
    assert pc == [(256, 256), (128, 128), (256, 256), (100, 256)], pc
    words.say("flow lines: the number of particle paths, after it", [f"{d[k]['flow']['count']}{d[k]['flow']['count_suffix']}" for k in range(10, 14)])
    return f"{len(f0['lines'])} streamlines, {len(f2['lines'])} path lines, {len(f4['lines'])} streaklines"


def t_flow_next():
    """Streamlines on: those of the next two slices the way stepped are made in the quiet, and every step shows the lines of
    its own slice as they are made when nothing is made ahead or kept; new colours keep the lines."""
    st = [{"tab": 5}, {"set": {"flow_mode": "stream", "index": 5}}, {"key": "Left", "dump": True}, {"quiet": 60000},
          {"key": "Left", "dump": True}, {"key": "Left", "dump": True}, {"key": "Right", "dump": True},
          {"set": {"flow_colour": "speed"}, "dump": True}, {"set": {"flow_mode": "path"}, "dump": True}]
    got, want = steps(*st), steps(*st, env={"LAMINA_NO_QUIET_WORK": "1"})
    made = {float(k.split("|")[-1]) * N / BOX - 0.5 for x in got for k in x.get("quiet_made", []) if k.startswith("flow:")}
    assert {3, 2} <= {round(k, 6) for k in made} <= {4, 3, 2}, made
    got, want = ([x["flow"] for x in y if "outputs" in x] for y in (got, want))
    assert len(got) == len(want) == 6 and got == want and all(x["lines"] for x in got), [x["note"] for x in got]
    assert got[0]["lines"] != got[1]["lines"] and got[1]["lines"] == got[3]["lines"] == got[4]["lines"], len(got[0]["lines"])


def t_flow_future():
    """Path lines to a snapshot past z = 0: the next session draws them to the same one, not to the earliest."""
    root, rng = TMP / "future", np.random.default_rng(15)
    outs = []
    for snap, z in ((0, 1.0), (1, 0.0), (2, -1 / 3), (3, -0.5)):
        sd = root / "TNG50-4-Dark" / f"snapdir_{snap:03d}"
        snapshot(sd / f"combined_{snap:03d}.hdf5", z=z)
        grid(sd / "ps_output.a_den", NC, rng=rng), grid(sd / "ps_output.a_vel", NC, 3, rng=rng)
        outs.append(str(sd / "ps_output"))
    for k, z in ((2, -1 / 3), (3, -0.5)):
        d = steps({"tab": 5}, {"select": outs[1]}, {"set": {"flow_mode": "path", "flow_from": outs[k]}, "dump": True}, {"state": True},
                  dirs=(), root=root)
        st, was = d[-1]["state"], d[-2]["flow"]
        assert was["from_root"] == outs[k] and was["lines"] and abs(st["flow"]["redshift"] - z) < 1e-9, (was["from_root"], st["flow"])
        now = steps({"tab": 5}, {"restore": st, "dump": True}, {"state": True}, dirs=(), root=root)
        assert now[0]["flow"]["from_root"] == outs[k] and now[0]["flow"]["lines"] == was["lines"], (now[0]["flow"]["from_root"], outs[k])
        assert now[1]["state"]["flow"] == st["flow"], (now[1]["state"]["flow"], st["flow"])


def flow_pieces(x, want):
    """How many pieces of the lines have each colour, worked out from lamina explore flow's values: each piece the mean
    of its ends (its direction from its ends), in 32 colours over the key's range (speed: to the 95th percentile)."""
    import colorsys
    num = lambda v: np.nan if v is None else float(v)
    lines = [np.array([[num(v) for v in p] for p in ln]) for ln in want["lines"]]
    mid = lambda v: 0.5 * (v[1:] + v[:-1])
    key = x["key_range"]
    hues = lambda a, b: 255 * np.array([colorsys.hsv_to_rgb((a + (i + 0.5) / 256 * (b - a)) % 1, 0.75, 1.0) for i in range(256)])
    if x["colour"] == "direction":
        vals = [np.degrees(np.arctan2(*np.diff(ln, axis=0).T[::-1])) for ln in lines]
        lo, hi = -180.0, 180.0
        lut = hues(0.5, 1.5)
    else:
        if x["colour"] == "when":
            vals = [mid(np.array(want["when"], float))] * len(lines)
            lo, hi = min(want["when"]), max(want["when"])
            assert [numbers(k)[0] for k in key] == [round(1 / a - 1, 2) for a in (lo, hi)], (key, lo, hi)
        else:
            per = [np.array([num(v) for v in vs]) for vs in want[x["colour"]]]
            size = np.sort(np.abs(np.concatenate(per)))
            hi = size[int(0.95 * (len(size) - 1))]
            lo = -hi if x["colour"] == "across" else 0.0
            assert numbers(key[1])[0] == float(f"{hi:.2g}") and numbers(key[0])[0] == (0 if lo == 0 else -float(f"{hi:.2g}")), (key, hi)
            vals = [mid(v) for v in per]
        lut = hues(0.6, 0.15) if x["colour"] == "when" else \
            np.array(view({"op": "lut", "cmap": {"across": "coolwarm", "speed": "viridis"}[x["colour"]]})).reshape(256, 3)
    out = {}
    for v in np.concatenate(vals):
        c = min(31, max(0, int(np.floor((v - lo) / (hi - lo) * 32))))
        e = int(np.floor((c + 0.5) / 32 * 255 + 0.5))
        out[c] = (out.get(c, (0,))[0] + 1, lut[e])
    return out


def t_flow_looks():
    """Every kind of flow line in each of its colours (white: one colour, no key) and in both spreads, which draw the
    lines of lamina explore flow with that seeding. One colour choice for all kinds, a spread for each."""
    kinds = ("stream", "path", "streak", "particles")
    names = dict(zip(kinds, ("streamlines", "path lines", "streaklines", "particle paths")))
    keys = {"stream": ("across", "speed", "direction", "white"), "path": ("across", "speed", "direction", "when", "white"),
            "streak": ("across", "speed", "when", "white"), "particles": ("across", "speed", "direction", "when", "white")}
    own = {"stream": "area", "path": "mass", "streak": "area", "particles": "mass"}
    turned = {"mass": "area", "area": "mass"}
    st = [{"set": {"flow_mode": k, "flow_count": 12, "flow_colour": c}, "dump": True} for k in kinds for c in keys[k]]
    st += [{"set": {"flow_mode": k}, "dump": True} for k in kinds]                                   # (white stays)
    st += [{"set": {"flow_mode": k, "flow_spread": turned[own[k]]}, "dump": True} for k in kinds]
    st += [{"set": {"flow_mode": k}, "dump": True} for k in kinds] + [{"set": {"flow_colour": "when"}}, {"state": True}]
    try:
        particles(4, True)
        particles(3, True)
        d = steps({"tab": 5}, *st)
        m = next(x for x in d if "outputs" in x)["map"]
        base = {"op": "compute", "output": FINE, "axis": m["axis"], "rest": [a for a in range(3) if a != m["axis"]], "lo": [0.0, 0.0],
                "hi": [BOX, BOX], "count": 12, "position": (m["index"] + 0.5) * BOX / N,
                "other": str(ROOT / "TNG50-3-Dark" / "snapdir_003" / "ps_output")}
        want = {(k, s): flow_cpp(dict(base, mode=k, seeding=s)) for k in kinds for s in ("mass", "area")}
        state = d[-1]["state"]
        back = steps({"tab": 5}, {"restore": state, "dump": True}, {"state": True}, {"set": {"flow_mode": "stream"}, "dump": True},
                     {"set": {"flow_mode": "path"}, "dump": True})
    finally:
        particles(4, False)
        particles(3, False)
    f = [x["flow"] for x in d if "outputs" in x]
    said, at = [], 0
    for k in kinds:
        said.append(f"{names[k]}: {', '.join(f[at]['colours'])}")
        for c in keys[k]:
            x, at = f[at], at + 1
            assert (x["mode"], x["colour"], x["spread"], x["busy"]) == (k, c, own[k], False), (k, c, x["colour"], x["spread"], x["note"])
            same_lines(x["lines"], want[k, own[k]]["lines"])
            colours = {g[1] for g in x["groups"]}
            if c == "white":
                assert colours == {"#ffffff"} and x["key_label"] == "", (k, colours, x["key_label"])
            else:
                assert x["key_label"], (k, c)
                expect, drawn = flow_pieces(x, want[k, own[k]]), {}
                for _alpha, name, n in x["groups"]:
                    drawn[name] = drawn.get(name, 0) + n
                off = 0
                for n, rgb in expect.values():
                    near = [m for m in drawn if max(abs(int(m[1 + 2 * i:3 + 2 * i], 16) - rgb[i]) for i in range(3)) <= 1.5]
                    off += abs(n - sum(drawn[m] for m in near))
                total = sum(n for n, _rgb in expect.values())
                assert sum(drawn.values()) == total and off <= 0.02 * total, (k, c, off, total)
                assert len(expect) > 3 or (k, c) == ("path", "when"), (k, c, len(expect))     # (one step between the two snapshots)
                said.append(f"  {x['key_label']}: {' to '.join(x['key_range'])}" if c in ("direction", "when") else f"  {x['key_label']}")
    words.say("flow lines: the colours of each kind, their keys", said)
    n = len(kinds)
    assert [x["colour"] for x in f[at:at + n]] == ["white"] * n and all({g[1] for g in x["groups"]} == {"#ffffff"} for x in f[at:at + n])
    for i, k in enumerate(kinds):
        for x in (f[at + n + i], f[at + 2 * n + i]):
            assert x["spread"] == turned[own[k]] and not x["busy"], (k, x["spread"], x["note"])
            same_lines(x["lines"], want[k, turned[own[k]]]["lines"])
        assert want[k, "mass"]["lines"] != want[k, "area"]["lines"], k
    assert state["flow"]["spread"] == {k: turned[own[k]] for k in kinds} and state["flow"]["colour"] == "when", state["flow"]
    assert back[1]["state"] == state, back[1]["state"]["flow"]
    b = [x["flow"] for x in back if "outputs" in x]
    # streamlines have no time: their first colour, and the choice comes back with path lines
    assert [(x["mode"], x["colour"], x["spread"]) for x in b] == \
        [("particles", "when", "area"), ("stream", "across", "mass"), ("path", "when", "area")], b
    # a 2D run: nothing across it
    flat = TMP / "flat2d"
    grid(flat / "ps_output.a_den", 16, dim=2, rng=np.random.default_rng(6))
    grid(flat / "ps_output.a_vel", 16, 2, dim=2, rng=np.random.default_rng(7))
    (flat / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 2, "dim": 2, "redshift": 0.0}))
    p = steps({"tab": 5}, {"select": str(flat / "ps_output")}, {"set": {"flow_mode": "stream"}, "dump": True}, dirs=(flat,))[-1]["flow"]
    assert (p["colour"], p["key_label"]) == ("white", "") and p["lines"], (p["colour"], p["colours"], p["note"])
    words.say("flow lines of a 2D run: the colours", p["colours"])
    return f"{at} looks; both spreads of {n} kinds = lamina explore flow"


def t_flow_resolution():
    """The Flow resolution menu: the quick level, doubling up to the grid's own cells, each named by the cells the
    lines read; lines as lamina explore flow makes them at the level chosen (path lines through both snapshots too).
    A grid with one level: no menu; its speeds in the key as plain numbers."""
    env = {"LAMINA_FLOW_N": "4"}
    d = steps({"tab": 5}, {"set": {"flow_mode": "stream"}, "dump": True},
              {"set": {"flow_res": {"data": 16}}, "dump": True},
              {"set": {"flow_mode": "path"}, "dump": True},
              {"set": {"flow_mode": "particles"}, "dump": True}, env=env)
    d = [x for x in d if "outputs" in x]
    f0, f1, f2, f3 = (x["flow"] for x in d)
    levels = [r["n"] for r in f0["resolutions"]]
    assert levels == [4, 8, 16] and f0["resolution"] == 4, f0["resolutions"]
    words.say("the Flow resolutions", [r["text"] for r in f0["resolutions"]])
    assert f0["resolution_shown"], f0
    levels3, at16 = f0["resolutions"], f1["note"]
    assert f1["resolution"] == 16 and f2["resolution"] == 16 and not f3["resolution_shown"], (f1, f3)
    m = d[0]["map"]
    cell = BOX / N
    rest = [a for a in range(3) if a != m["axis"]]
    base = {"op": "compute", "output": FINE, "axis": m["axis"], "rest": rest, "lo": [0.0, 0.0], "hi": [BOX, BOX],
            "count": 32, "position": (m["index"] + 0.5) * cell, "flow_n": 4}
    other = str(ROOT / "TNG50-3-Dark" / "snapdir_003" / "ps_output")
    for dump, req in ((d[0], dict(base, mode="stream")), (d[1], dict(base, mode="stream", resolution=16)),
                      (d[2], dict(base, mode="path", other=other, resolution=16))):
        f = dump["flow"]
        want = flow_cpp(req)
        assert "error" not in want, want
        assert not f["busy"] and f["lines"], f["note"]
        same_lines(f["lines"], want["lines"])
    # at most 6 cells a side of 16: blocks of 4, so 4³; at most 12: 8³
    six = steps({"tab": 5, "dump": True}, env={"LAMINA_FLOW_N": "6"})[0]["flow"]["resolutions"]
    assert [r["n"] for r in six] == [6, 12, 16], six
    fast = TMP / "fast"
    grid(fast / "ps_output.a_den", 8, rng=np.random.default_rng(2))
    v = grid(fast / "ps_output.a_vel", 8, 3, rng=np.random.default_rng(3))
    (fast / "ps_output.a_vel").write_bytes((v * 100).tobytes())
    (fast / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 3, "redshift": 0.0}))
    near = TMP / "near100"                                      # 99.7 km/s everywhere: two digits make it 100
    near.mkdir()
    for f in ("a_den", "gui.json"):
        shutil.copy(fast / f"ps_output.{f}", near / f"ps_output.{f}")
    (near / "ps_output.a_vel").write_bytes(np.full((8, 8, 8, 3), 99.7 / 3 ** 0.5, np.float32).tobytes())
    d = steps({"tab": 5}, {"select": str(fast / "ps_output")}, {"set": {"flow_mode": "stream"}, "dump": True},
              {"set": {"flow_colour": "speed"}, "dump": True}, {"select": str(near / "ps_output"), "dump": True},
              dirs=(fast, near))
    f0, f1, f2 = (x["flow"] for x in d if "outputs" in x)
    assert f2["colour"] == "speed" and [numbers(x) for x in f2["key_range"]] == [[0], [100]], f2["key_range"]
    assert not f0["resolution_shown"], f0["resolutions"]
    words.say("flow lines: the resolutions, at most 4 and 6 cells a side at first, a grid of 8", [
        " | ".join(r["text"] for r in rs) for rs in (levels3, six, f0["resolutions"])])
    words.say("flow lines at the grid's own resolution", at16)
    (lo, hi), (zero, top) = f0["key_range"], f1["key_range"]
    (lo,), (hi,), (zero,), (top,) = map(numbers, (lo, hi, zero, top))
    assert lo == -hi and hi % 10 == 0 and 100 <= hi < 2000, f0["key_range"]
    assert zero == 0 and top % 10 == 0 and 100 <= top < 3000, f1["key_range"]
    words.say("flow lines: the key's ends, across, speed, a speed of 99.7 km/s everywhere", [" to ".join(x["key_range"]) for x in (f0, f1, f2)])
    return f"levels {levels}; stream at 4 and 16, path lines at 16 = lamina explore flow"


def t_flow_save():
    """A saved map with flow lines: the bundle names its overlays (overlay_words) and the title gets them only with
    the save option 'title_overlays' (and only those its own options draw); the lines at flow_width (default half)."""
    import shutil
    import sys
    bundle = TMP / "fbundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    d = steps({"tab": 5}, {"set": {"flow_mode": "streak"}, "dump": True}, {"save_bundle": {"dir": str(bundle)}})
    assert [x for x in d if "outputs" in x][0]["flow"]["lines"]
    b = json.loads((bundle / "figure.json").read_text())
    flow = [w for k, w in b["overlay_words"] if k == "arrows"]
    words.say("a saved map with flow lines, its overlays in the title", flow)
    sys.path.insert(0, str(REPO / "python" / "plot"))
    import figsave
    import plot_explore_figure as PE
    off, on = figsave.options({}), figsave.options({"title_overlays": True})
    assert off["flow_width"] == 0.5 and PE.overlay_words(b, off, {}) == "", off
    got = PE.overlay_words(b, on, {})
    assert " · " + flow[0] in got, got
    assert flow[0] not in PE.overlay_words(b, dict(on, arrows=False), {}), "arrows off: the lines are not drawn"
    return got


def particles(snap, on):
    """Dark-matter particles in (or out of) a snapshot's combined file: 4000 on X0 + S a^2, shuffled, IDs > 2^63."""
    import h5py
    f = ROOT / "TNG50-3-Dark" / f"snapdir_{snap:03d}" / f"combined_{snap:03d}.hdf5"
    with h5py.File(f, "a") as h:
        if "PartType1" in h:
            del h["PartType1"]
        if not on:
            return
        rng = np.random.default_rng(5)
        n = 4000
        ids = np.uint64(2) ** np.uint64(63) + np.arange(n, dtype=np.uint64) * np.uint64(7919)
        x0, sv = rng.uniform(0, BOX, (n, 3)), rng.normal(0, 3.0, (n, 3))
        a = float(h["Header"].attrs["Time"])
        hub = 100 * 0.6774 * np.sqrt(0.3089 / a ** 3 + 0.6911)
        o = np.random.default_rng(snap).permutation(n)
        g = h.create_group("PartType1")
        g["Coordinates"] = (np.mod(x0 + sv * a * a, BOX)[o] * 1000).astype(np.float32)
        g["ParticleIDs"] = ids[o]
        g["Velocities"] = (a * a * hub * 2 * sv * a / np.sqrt(a))[o].astype(np.float32)


def t_flow_particles():
    try:
        particles(4, False)
        particles(3, False)
        d0 = steps({"tab": 5}, {"set": {"flow_mode": "particles"}, "dump": True})
        particles(4, True)
        d1 = steps({"tab": 5}, {"set": {"flow_mode": "particles"}, "dump": True})
        particles(3, True)
        d2 = steps({"tab": 5}, {"set": {"flow_mode": "particles"}, "dump": True})
    finally:
        particles(4, False)
        particles(3, False)
    f0, f1, f2 = ([x for x in d if "outputs" in x][0]["flow"] for d in (d0, d1, d2))
    assert not f0.get("lines"), f0["note"]
    m = [x for x in d2 if "outputs" in x][0]["map"]
    rest = [a for a in range(3) if a != m["axis"]]
    req = {"op": "compute", "mode": "particles", "output": FINE, "axis": m["axis"], "rest": rest, "lo": [0.0, 0.0],
           "hi": [BOX, BOX], "count": 32, "position": (m["index"] + 0.5) * (BOX / N),
           "other": str(ROOT / "TNG50-3-Dark" / "snapdir_003" / "ps_output")}
    try:
        particles(4, True)
        particles(3, True)
        want = flow_cpp(req)
    finally:
        particles(4, False)
        particles(3, False)
    assert "error" not in want and want["lines"], want.get("error")
    assert not f2["busy"] and f2["lines"], f2["note"]
    same_lines(f2["lines"], want["lines"])
    note = f2["note"].removesuffix(" · " + want["note"])                 # (whose cosmology it is, where the snapshots have none)
    assert numbers(note) == [2, round(want["moved"], 1), round(want["out_of_plane"], 1)], (f2["note"], want["moved"], want["out_of_plane"])
    words.say("particle paths: no particles, none in the earlier snapshot, drawn", [f0["note"], f1["note"], f2["note"], f2["key_label"]])
    assert f2["from_enabled"], f2
    alphas = sorted({round(g[0], 3) for g in f2["groups"]})
    assert alphas and max(alphas) > min(alphas), alphas          # faded in to the later end, as a path line
    return f"{len(f2['lines'])} particle paths drawn = lamina explore flow; the notes without particle files"


def t_grid():
    d = steps({"tab": 5}, {"set": {"range_mode": "slice"}}, {"press": "grid_fill_z", "dump": True},
              {"set": {"index": 3}, "dump": True},
              {"set": {"grid_range_panel": True}, "dump": True},
              {"set": {"grid_layout": "2x2"}}, {"press": "grid_fill_f", "dump": True},
              {"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_t", "dump": True},
              {"set": {"grid_merge": True}, "dump": True},
              {"set": {"field": "velocity"}, "dump": True})
    d = [x for x in d if "outputs" in x]
    g0 = d[0]["grid"]
    assert g0["shown"] and not g0["busy"], g0["state"]
    s3, s4 = (str(ROOT / "TNG50-3-Dark" / f"snapdir_00{k}" / "ps_output") for k in (3, 4))
    assert [p["root"] for p in g0["panels"]] == [s3, s4], g0["panels"]
    words.say("figure grid: the panels' labels, what it shows", [*g0["labels"], g0["state"]])
    cell = BOX / N

    def img(snap, prefix, i):
        return G[(snap, prefix, "a_den")][i].astype(float).T[::-1].ravel()

    # choice 27: one range from both panels' values pooled and clipped once
    for dump, i in ((d[0], N // 2), (d[1], 3)):
        g = dump["grid"]
        assert [p["index"] for p in g["panels"]] == [i, i], g["panels"]
        want = view({"op": "value_range", "values": np.concatenate([img(3, "ps_output", i),
                                                                       img(4, "ps_output", i)]).tolist(),
                     "log": True, "clip": [0.0, 100.0], "symmetric": False})
        for p in g["panels"]:
            assert abs(p["lo"] - want[0]) < 1e-12 and abs(p["hi"] - want[1]) < 1e-12, (p, want)
        assert g["bar"] and abs(g["bar"][0] - want[0]) < 1e-12, g["bar"]
        assert round((i + 0.5) * cell, 2) in numbers(g["state"]), g["state"]
    # unticked: every panel on its own range
    for p, snap in zip(d[2]["grid"]["panels"], (3, 4)):
        want = view({"op": "value_range", "values": img(snap, "ps_output", 3).tolist(), "log": True,
                     "clip": [0.0, 100.0], "symmetric": False})
        assert abs(p["lo"] - want[0]) < 1e-12 and abs(p["hi"] - want[1]) < 1e-12, (p, want)
    # this snapshot across fields: four quantities, no shared bar, labels name the fields
    g3 = d[3]["grid"]
    assert len(g3["panels"]) == 4 and len({p["field"] for p in g3["panels"]}) == 4, g3["panels"]
    assert g3["bar"] is None and all(lab for lab in g3["labels"]), g3["labels"]
    # choice 26: the coarse run's panel shows the cell of ITS grid holding the map's place
    g4 = d[4]["grid"]
    assert [p["root"] for p in g4["panels"]] == [FINE, COARSE], g4["panels"]
    pos = (3 + 0.5) * cell
    assert [p["index"] for p in g4["panels"]] == [3, int(pos // (BOX / NC))], g4["panels"]
    assert g4["merge_enabled"] and d[5]["grid"]["size"][3] == 0 and g4["size"][3] == 6, (g4["size"], d[5]["grid"])
    # another field on the map: the panels that showed the old one take it
    assert d[6]["grid"]["shown"] and [p["field"] for p in d[6]["grid"]["panels"]] == ["velocity"] * 2, d[6]["grid"]
    return f"panels {[p['index'] for p in g4['panels']]} at {pos:.2f} Mpc"


def t_grid_first():
    """The figure grid while its planes are read: a coarse copy stands in for a panel, marked so and without values, then all of them
    are there, as without a copy; the next slice the way last stepped is made ahead in the quiet, and is the same picture."""
    p = subprocess.run([str(LAMINA), "coarse", FINE, "--levels", str(N // 2)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-1500:]
    grid = [{"tab": 5}, {"set": {"field": "density", "axis": 0, "index": 3}}, {"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_z", "dump": True}]
    last = lambda d: [{k: x["grid"][k] for k in ("panels", "labels", "size", "bar", "state")} for x in d if "outputs" in x][-1]
    try:
        env = {"LAMINA_GUI_CUBE_GB": "0.00004", "LAMINA_CUBE_EAGER_BYTES": "10000", "LAMINA_SLOW_FULL_LOAD": "1000",
               "LAMINA_PREVIEW_MIN_BYTES": "1", "LAMINA_PREVIEW_LEVELS": str(N // 2), "LAMINA_NO_PLANE_GATHER": "1"}
        d = steps(*grid, {"scroll": {"widget": "axis", "to": [2], "every": 50}}, {"dump": True}, env=env)
        seen = [x["scroll"] for x in d if "scroll" in x][0]
        assert any("coarse" in e["panels"] for e in seen) and seen[-1]["panels"] == ["", ""], seen
        plain = steps(*grid, {"set": {"axis": 2}, "dump": True})
        assert last(d) == last(plain), (last(d), last(plain))
        # a range fixed while a copy stands in is the figure's own; leaving the grid while it is drawn leaves nothing to wait for
        own, fix = {"set": {"range_mode": "slice"}}, {"set": {"range_mode": "fixed"}}
        d = steps(*grid, own, {"set": {"axis": 2}, "no_wait": True}, {"sleep": 400, "no_wait": True}, {**fix, "no_wait": True}, {"dump": True},
                  env={**env, "LAMINA_NO_QUIET_WORK": "1"})
        now, then = last(d), last(steps(*grid, own, {"set": {"axis": 2}}, fix, {"dump": True}))
        now, then = ([[p["lo"], p["hi"]] for p in g["panels"]] for g in (now, then))
        assert np.allclose(now, then, atol=1e-5), (now, then)            # (to the digits the boxes show)
        # ... and so while a panel is still being read
        slow = {"LAMINA_GUI_CUBE_GB": "0.00004", "LAMINA_CUBE_EAGER_BYTES": "1000", "LAMINA_NO_PRELOAD": "1", "LAMINA_NO_PLANE_GATHER": "1", "LAMINA_NO_MMAP": "1",
                "LAMINA_NO_QUIET_WORK": "1", "LAMINA_NO_BRICKS": "1", **slow_reads(TMP, "snapdir_003/ps_output.a_den", N**3 * 4 / 2.5e6)}
        at6 = {"set": {"axis": 2, "index": 6}}
        d = steps(*grid, own, {**at6, "no_wait": True}, {"sleep": 900, "no_wait": True, "dump": True}, {**fix, "no_wait": True}, {"dump": True}, env=slow)
        half = [x["grid"]["panels"] for x in d if "outputs" in x][-2]
        now, then = last(d), last(steps(*grid, own, at6, fix, {"dump": True}))
        now, then = ([[p["lo"], p["hi"]] for p in g["panels"]] for g in (now, then))
        assert None in half and np.allclose(now, then, atol=1e-5), (half, now, then)
        ranges = {"set": {"range_mode": "cube", "grid_range_panel": True, "contours": True}}
        steps(*grid, ranges, *({"set": {"index": k}, "no_wait": True} for k in (4, 5)), {"sleep": 20, "no_wait": True}, {"set": {"view": "map"}}, {"dump": True})
    finally:
        shutil.rmtree(Path(FINE).parent / f"coarse{N // 2}", ignore_errors=True)
    d = steps(*grid, {"set": {"index": 4}}, {"quiet": 60000}, {"set": {"index": 5}, "dump": True}, {"set": {"index": 4}}, {"quiet": 60000})
    made = [[m for m in x["quiet_made"] if m.startswith("grid:")] for x in d if "quiet_made" in x]
    assert made[0][:2] == ["grid:5", "grid:3"] and "grid:3" in made[1], made
    assert last(d) == last(steps(*grid, {"set": {"index": 5}, "dump": True}, env={"LAMINA_NO_QUIET_WORK": "1"}))


def t_for_now():
    """A map drawn in its own colours because the smoothed cube was let go of is not kept so: seen again it is in the cube's range."""
    look = [{"tab": 5}, {"set": {"smooth": 5.0, "smooth3d": True}}, {"set": {"index": 8}}]
    other = {"set": {"contours": True}, "dump": True}, {"set": {"index": 9}}, {"set": {"index": 8}, "dump": True}
    d = steps(*look, {"memory": "critical"}, {"set": {"clip": 5.0}, "dump": True}, *other, env={"LAMINA_NO_QUIET_WORK": "1", "LAMINA_NO_KEPT_RANGES": "1"})
    lo_hi = lambda x: [x["map"]["lo"], x["map"]["hi"]]
    got = [lo_hi(x) for x in d if "outputs" in x]
    own = lo_hi([x for x in steps(*look, {"set": {"clip": 5.0}, "dump": True}) if "outputs" in x][0])
    assert got[-1] == own, (got, own)


def t_from_explore():
    """The Grids tab's From Explore: the shown map's axis, middle, thickness and window for a new hi-res slice; grey with the
    reason where Explore shows no single map of this simulation."""
    press = {"job_tabs": [{"tab": 1}, {"click": "from_explore"}]}
    sim = {"fields": [{"simulation": "TNG50-3-Dark"}]}
    d = steps({"tab": 5}, sim, {"set": {"axis": 1, "index": 10}}, press, {"tab": 5}, {"set": {"thickness": 3}}, {"dump": True}, press,
              {"tab": 5}, {"zoom_view": 2.0}, press, {"tab": 5}, {"set": {"axis": 0, "index": 2}}, press,
              {"tab": 5}, {"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_t", "dump": True}, press,
              {"tab": 5}, {"set": {"field": "velocity"}}, {"set": {"view3d_toggle": True}}, {"wait3d": 60000}, press,
              {"tab": 5}, {"set": {"view3d_toggle": False}}, {"select": str(CUSTOM / "plane"), "dump": True}, press)
    did = [x["job_tabs"][1] for x in d if "job_tabs" in x]
    assert all(x["button"]["enabled"] for x in did[:4]) and not any(x["button"]["enabled"] for x in did[4:]), [x["button"] for x in did]
    assert [x["button"]["tip"] for x in did[4:]] == ["Explore shows several maps", "Explore is in 3D", "This map has no box in Mpc"], did[4:]
    got = [{k: x["jobs"]["pipeline"].get(k) for k in ("axis", "center", "planes", "thickness", "window")} for x in did]
    assert all(x["jobs"]["pipeline"].get("slice", True) for x in did)       # (New slice; written only when it is not)
    cell = BOX / N
    one, thick, near, corner = got[:4]
    assert (one["axis"], float(one["center"]), one["planes"], one["window"]) == ("y", round(10.5 * cell, 4), 1, ""), one
    # three cells about slice 10: a slab of 16 planes at least
    assert (thick["axis"], float(thick["center"]), thick["planes"], thick["window"]) == ("y", round(10.5 * cell, 4), 16, ""), thick
    assert abs(thick["thickness"] - 3 * cell) < 1e-4, thick
    # the middle half on screen: the box from a quarter to three quarters along both axes, z first for a slice along y
    assert (near["axis"], near["thickness"]) == ("y", thick["thickness"]) and \
        np.allclose(numbers(near["window"]), [BOX / 4, 3 * BOX / 4] * 2, atol=0.05 * BOX), near
    assert corner["axis"] == "x" and abs(float(corner["center"]) - 2.5 * cell) < 1e-3 and corner["window"] == "", corner
    assert got[4:] == [corner] * 3, got[4:]


def t_grid_map_settings():
    """The figure grid's panels in the map's colour range (the whole cube's, or the one typed for a panel's field) and
    thickness (as many Mpc on each panel's grid), a field's own colours and scale with it: each as the map of its own
    output draws it."""
    def maps(**sets):
        return {r: [x["map"] for x in steps({"tab": 5}, {"select": r}, {"set": dict(sets, thickness=k)}, {"dump": True}) if "map" in x][-1]
                for r, k in ((FINE, sets.get("thickness", 1)), (COARSE, max(1, sets.get("thickness", 1) // 2)))}

    d = [x for x in steps({"tab": 5}, {"press": "grid_fill_z", "dump": True}, {"set": {"grid_range_panel": True}, "dump": True},
                          {"press": "grid_fill_t", "dump": True}, {"set": {"thickness": 4}, "dump": True},
                          {"set": {"thickness": 1, "vmin": "0.5", "vmax": "4", "range_mode": "fixed"}, "dump": True},
                          {"press": "grid_fill_f", "dump": True}, {"set": {"range_mode": "cube", "grid_range_field": True}, "dump": True},
                          {"set": {"nested_layout": "1x2", "view": "nested"}, "dump": True}) if "outputs" in x]
    g = [x["grid"] for x in d]
    span = [[(p["lo"], p["hi"]) for p in x["panels"]] for x in g]
    own = [cube_range(G[(k, "ps_output", "a_den")]) for k in (3, 4)]
    np.testing.assert_allclose(span[0], [(min(own[0][0], own[1][0]), max(own[0][1], own[1][1]))] * 2, rtol=1e-12)
    np.testing.assert_allclose(span[1], own, rtol=1e-12)
    for x, thick in ((g[2], 1), (g[3], 4)):
        want = maps(thickness=thick)
        assert [p["root"] for p in x["panels"]] == [FINE, COARSE] and [p["thickness"] for p in x["panels"]] == [thick, max(1, thick // 2)]
        for p, colour in zip(x["panels"], x["centres"]):
            m = want[p["root"]]
            assert (p["lo"], p["hi"]) == (m["lo"], m["hi"]), (p, m["lo"], m["hi"])
            at = 3 * (p["n0"] // 2 * p["n0"] + p["n0"] // 2)
            assert colour == m["rgb"][at:at + 3], (p, colour)
    np.testing.assert_allclose(span[4], [np.log10([0.5, 4])] * 2, rtol=1e-12)
    np.testing.assert_allclose(span[5][0], np.log10([0.5, 4]), rtol=1e-12)
    assert not np.allclose(span[5][1], np.log10([0.5, 4])), span[5]      # (another field: its own)
    np.testing.assert_allclose(span[6][0], own[1], rtol=1e-12)
    np.testing.assert_allclose(span[7], [own[1]] * 2, rtol=1e-12)        # (the nested zoom's squares too)
    words.say("figure grid: where a slab lies", [g[3]["state"], d[3]["title"]])
    # the panel of another field: that field's range, colour map and scale, picked while the map showed it
    d = [x for x in steps({"tab": 5}, {"set": {"field": "velocity", "vmin": "10", "vmax": "300", "range_mode": "fixed", "cmap": "cividis",
                                               "log": True}, "dump": True},
                          {"set": {"field": "density", "grid_layout": "2x2"}}, {"press": "grid_fill_f", "dump": True}) if "outputs" in x]
    p, m = d[1]["grid"]["panels"][2], d[0]["map"]
    assert p["field"] == "velocity" and p["log"] and (p["lo"], p["hi"]) == (m["lo"], m["hi"]) == (1, np.log10(300)), (p, m["lo"], m["hi"])
    at = 3 * (p["n0"] // 2 * p["n0"] + p["n0"] // 2)
    assert d[1]["grid"]["centres"][2] == m["rgb"][at:at + 3], d[1]["grid"]["centres"]
    # "fixed" beside panels of other fields: from the panels of the map's own field; the table no higher than its rows
    d = [x for x in steps({"tab": 5}, {"subtab": "compare"}, {"set": {"grid_layout": "2x2"}}, {"press": "grid_fill_f"}, {"set": {"field": "velocity"}, "dump": True},
                          {"set": {"range_mode": "fixed"}, "dump": True}, {"set": {"view": "nested"}, "dump": True},
                          {"set": {"range_mode": "cube"}, "dump": True}, {"set": {"range_mode": "fixed"}, "dump": True}) if "outputs" in x]
    first = [x["grid"]["panels"][0] for x in d]
    assert {p["field"] for p in first} == {"velocity"} and np.ptp([(p["lo"], p["hi"]) for p in first], axis=0).max() < 1e-4 * first[0]["hi"], first
    assert all(0 <= x["grid"]["table_spare"] < 4 for x in d), [x["grid"]["table_spare"] for x in d]


def t_views():
    """The four views over the picture: exactly one shown, whatever switched it (its button, the menu and its keys, Ctrl+G,
    the figure grid's Fill), the map as it was behind the others; its page opened the first time only; one that cannot be
    shown greyed with the reason; in a narrow window the title below, the four buttons whole."""
    look = {"dump": True}
    d = steps({"tab": 5}, {"window": [1500, 900]}, {"drag": [2, 2, 12, 12], **look}, {"menu": True}, {"press": "view_grid", **look},
              {"subtab": "overlays"}, {"key": "Ctrl+G", **look}, {"key": "Ctrl+G", **look}, {"press": "view_nested", **look},
              {"key": "Ctrl+4"}, {"wait3d": 60000, **look}, {"menu": True}, {"press": "view_map", **look}, {"subtab": "display"},
              {"key": "Ctrl+2", **look}, {"key": "Ctrl+1"}, {"press": "grid_fill_f", **look}, {"key": "Ctrl+1", **look},
              {"window": [900, 700]}, look, {"select": str(CUSTOM / "plane")}, {"press": "view_3d", **look}, {"menu": True})
    seen, menus = [x for x in d if "outputs" in x], [x for x in d if "menu" in x]
    assert [(x["line"]["view"], x["page"]) for x in seen] == [
        ("map", "display"), ("grid", "compare"), ("map", "overlays"), ("grid", "overlays"), ("nested", "zoom"), ("3d", "3d"), ("map", "3d"),
        ("nested", "display"), ("grid", "display"), ("map", "display"), ("map", "display"), ("map", "display")], [(x["line"]["view"], x["page"]) for x in seen]
    assert [(x.get("grid", {}).get("shown", False), x["view3d"]["shown"]) for x in seen[:6]] == [
        (False, False), (True, False), (False, False), (True, False), (True, False), (False, True)]
    maps = [x for x in seen[:10] if x["line"]["view"] == "map"]
    assert len({json.dumps([x["view"], x["line"]["steps"], x["line"]["at"]]) for x in maps}) == 1 and maps[0]["line"]["at"] == 1, [x["line"] for x in maps]
    assert all(x["line"]["steps"] == (maps[0]["line"]["steps"] if x["line"]["view"] in ("map", "grid") else []) for x in seen[:9]), [x["line"] for x in seen]
    assert [m["marked"] for m in menus] == [["Map"], ["3D"], ["Map"]] and "3D" in menus[0]["menu"] and "3D" not in menus[2]["menu"], menus
    wide, narrow, flat = (x["line"] for x in seen[-3:])
    assert wide["one_row"] and not narrow["one_row"] and narrow["height"] > wide["height"] and narrow["least"] < 480, (wide, narrow)
    assert wide["greyed"] == {} and list(flat["greyed"]) == ["3d"], flat["greyed"]
    bare = TMP / "bare"
    bare.mkdir(exist_ok=True)
    none = steps({"tab": 5}, {"press": "view_grid", **look}, dirs=(), root=bare)[-1]["line"]
    assert none["view"] == "map" and list(none["greyed"]) == ["nested", "grid", "3d"] and not none["steps"], none
    words.say("the four views", [": ".join(filter(None, v)) for v in wide["views"]])
    words.say("views that cannot be shown", [f"a 2D run · {k}: {t}" for k, t in flat["greyed"].items()] + [f"no grids · {k}: {t}" for k, t in none["greyed"].items()])
    words.say("the title of each view", [re.sub("<[^>]*>", "", x["title"]) for x in (seen[0], seen[4], seen[1], seen[5])])


def t_steps():
    """A magnified zoom's steps over the map: a drag adds one after the step shown, whose followers go, the wheel changes the
    last, a double click goes back one, a step is gone to by its button; more than fit behind "…"; another slice axis
    clears them. The Zoom page: Evaluate only of a part of the slice, a size of any number, its arrows halving and doubling."""
    d, look = TMP / "wide", {"dump": True}
    grid(d / "output.den", 64, rng=np.random.default_rng(4))
    (d / "output.gui.json").write_text(json.dumps({"estimator": "dtfe", "box_mpc": [0, 64] * 3, "periodic": True}))
    deeper = [{"drag": [32 - w, 32 - w, 32 + w, 32 + w], **look} for w in (16, 10, 8, 6, 4)]
    x = [y for y in steps({"tab": 5}, {"window": [1500, 900]}, {"select": str(d / "output"), **look}, *deeper, {"press": "step_2", **look},
                          {"double_click": True, **look}, {"press": "step_5", **look}, {"zoom_view": 0.8, **look}, {"press": "step_3", **look},
                          {"drag": [4, 4, 24, 24], **look}, {"press": "step_0", **look}, {"drag": [20, 20, 60, 60], **look},
                          {"drag": [30, 30, 50, 50]}, {"zoom_view": 0.001, **look}, {"zoom_view": 2, **look}, {"set": {"index": 3}, **look}, {"set": {"axis": 1}, **look}, dirs=(d,))
         if "outputs" in y]
    at = [(y["line"]["steps"][1:], y["line"]["at"]) for y in x]
    five = ["×2.0", "×3.2", "×4.0", "×5.3", "×8.0"]
    assert at[:6] == [(five[:k], k) for k in range(6)], at[:6]
    assert at[6:9] == [(five, 2), (five, 1), (five, 5)], at[6:9]
    assert at[9] == (five[:4] + ["×6.4"], 5) and at[10] == (at[9][0], 3), at[9:11]
    assert at[11:14] == [(five[:3] + ["×3.2"], 4), (five[:3] + ["×3.2"], 0), (["×1.6"], 1)], at[11:14]
    assert at[14:] == [(["×1.6"], 0), (["×2.0"], 1), (["×2.0"], 1), ([], 0)], at[14:]
    size = [y["view"][2] - y["view"][0] for y in x]
    assert np.allclose(size[:6], [1, 1 / 2, 20 / 64, 1 / 4, 12 / 64, 1 / 8]) and size[6] == size[2] and size[7] == size[1] and size[8] == size[5], size
    assert x[4]["line"]["line"] == ["Whole slice", "…", "×4.0", "×5.3"] and x[4]["line"]["menu"] == ["×2.0", "×3.2"], x[4]["line"]
    assert x[3]["line"]["line"] == ["Whole slice", *five[:3]] and x[3]["line"]["menu"] == [], x[3]["line"]
    assert x[0]["line"]["line"] == [] and x[0]["zoom"]["evaluate"] == "Zoom in first" and x[1]["zoom"]["evaluate"] == "", (x[0]["zoom"], x[1]["zoom"])
    words.say("where a step lies", x[1]["line"]["tips"][1])
    press = lambda k: {"step": {"zoom_res": k}, **look}
    box = steps({"tab": 5, **look}, press(1), press(-1), press(-1), {"set": {"zoom_res": 1000}, **look}, press(1), press(-1), {"set": {"zoom_res": 1000}},
                press(-1), press(-9))
    size = [y["zoom"]["res"] for y in box if "outputs" in y]
    assert size == [4096, 4096, 2048, 1024, 1000, 1024, 512, 512, 64], size


def t_grid_nested():
    """The nested zoom (explore_grid.py): 2 x 2 runs clockwise, each step the middle third of the one before on whole
    cells (at least 4), a drag sets the next step's square, the map's field followed, Reset, the squares and lines,
    the saved figure; squares to evaluate without a tessellation or a particle snapshot say why."""
    import shutil

    import explore  # noqa: F401  (explore_grid imports explore back)
    import explore_grid as EG
    first = steps({"tab": 5}, {"set": {"nested_layout": "2x2"}}, {"set": {"view": "nested"}, "dump": True})[-1]["grid"]
    assert first["shown"] and first["zoom"] and not first["merge_enabled"], first["state"]
    T, gap = first["size"][2], first["size"][3]
    order = EG.zoom_order(2, 2)
    assert order == [0, 1, 3, 2] and first["links"]["T"] == T and gap > 0, (order, first["links"], gap)

    def want(rels):
        regs, cells = [EG.ZOOM_FULL], [(0, N, 0, N)]
        for k in range(1, 4):
            r, c = EG.zoom_region(regs[-1], rels.get(k) or EG.ZOOM_DEFAULT, (N, N))
            regs.append(r)
            cells.append(tuple(int(v) for v in c))
        return regs, cells

    def same(g, rels):
        regs, cells = want(rels)
        for k, cell in enumerate(order):
            p = g["panels"][cell]
            assert p["step"] == k and np.allclose(p["region"], regs[k], rtol=0, atol=1e-12), (k, p, regs[k])
            assert tuple(p["cells"]) == cells[k], (k, p["cells"], cells[k])
            assert (p["n0"], p["n1"]) == (cells[k][1] - cells[k][0], cells[k][3] - cells[k][2]), p
        assert len(g["links"]["rects"]) == 3 and len(g["links"]["lines"]) == 6, g["links"]
        assert [numbers(lab)[0] for lab in g["labels"][:2]] == [1, 2], g["labels"]

    same(first, {})
    bundle = TMP / "nested_bundle"
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir()
    d = steps({"tab": 5}, {"set": {"nested_layout": "2x2"}}, {"set": {"view": "nested"}},
              {"drag": [0, 0, T / 2, T / 2], "dump": True},                     # step 0's top-left quarter: step 1
              {"drag": [5, T + gap + 5, 30, T + gap + 30], "dump": True},       # on the last panel: nothing after it
              {"set": {"field": "velocity"}, "dump": True},                     # the panels of the map follow it
              {"set": {"index": 3}, "dump": True},
              {"save_bundle": {"dir": str(bundle)}}, {"save": {"path": str(TMP / "nested.png")}},
              {"press": "grid_zoom_reset", "dump": True},
              {"set": {"zoom_kind_exact": True}}, {"press": "zoom_run", "dump": True},
              {"set": {"zoom_kind_point": True}}, {"press": "zoom_run", "dump": True},
              {"set": {"view": "grid"}, "dump": True})
    dumps = [x for x in d if "outputs" in x]
    drag, last, vel, idx, reset, exact, point, off = dumps
    rel = EG.zoom_square(0.0, 0.5, 0.5, 1.0)
    assert np.allclose(drag["grid"]["zoom_rel"]["1"], rel), drag["grid"]["zoom_rel"]
    same(drag["grid"], {1: rel})
    assert last["grid"]["zoom_rel"] == drag["grid"]["zoom_rel"]
    g = vel["grid"]
    assert g["shown"] and all(p["field"] == "velocity" for p in g["panels"]), [p["field"] for p in g["panels"]]
    same(g, {1: rel})
    assert idx["grid"]["shown"] and all(p["index"] == 3 for p in idx["grid"]["panels"]), idx["grid"]["panels"]
    fig = json.loads((bundle / "figure.json").read_text())
    pairs = fig["zoom"]["pairs"]
    assert [(a, b, side) for a, b, _sq, side in pairs] == [(0, 1, "right"), (1, 3, "below"), (3, 2, "left")], pairs
    assert np.allclose(pairs[0][2], rel), pairs[0]
    # (axes in cells count the whole slice's: 0 at its edge)
    assert all((p["n"], p["corner"], p["length"]) == (N, [0, 0], [BOX, BOX]) for p in fig["panels"]), fig["panels"]
    saved = next(e for e in d if "saved" in e)
    assert saved["saved"] and (TMP / "nested.png").stat().st_size > 1000, saved
    assert reset["grid"]["zoom_rel"] == {}, reset["grid"]["zoom_rel"]
    same(reset["grid"], {})
    # evaluated squares: none can run here (a snapshot without particles, no tessellation): each panel after the
    # first its square magnified, and why
    ge = exact["grid"]
    assert [ge["panels"][c]["zoom_shown"] for c in order[1:]] == ["magnified"] * 3, ge["panels"]
    assert ge["zoom_queue"] == 0 and ge["zoom_running"] is None, ge
    gp = point["grid"]
    words.say("nested zoom: labels, a drag on the last panel, why no exact cells and no point values", [
        *drag["grid"]["labels"], last["grid"]["zoom_text"], ge["zoom_text"], gp["zoom_text"]])
    assert [gp["panels"][c]["n0"] for c in order[1:]] == [1024] * 3, [p["n0"] for p in gp["panels"]]   # sampled
    assert off["grid"]["shown"] and not off["grid"]["zoom"] and "links" not in off["grid"], off["grid"].keys()
    # its panels share one range, that of the bar, whatever 'Colour range' says, which comes back after
    d = steps({"tab": 5}, {"set": {"range_mode": "slice", "nested_layout": "2x2", "grid_range_panel": True}}, {"set": {"view": "nested"}, "dump": True},
              {"set": {"view": "grid"}, "dump": True})
    zoomed, off = (x["grid"] for x in d if "outputs" in x)
    assert {(p["lo"], p["hi"]) for p in zoomed["panels"]} == {tuple(zoomed["bar"][:2])}, (zoomed["bar"], [(p["lo"], p["hi"]) for p in zoomed["panels"]])
    assert zoomed["shared"] and not off["shared"], (zoomed["shared"], off["shared"])
    # the figure grid keeps its own layout and panels beside it
    d = steps({"tab": 5}, {"set": {"grid_layout": "2x2", "nested_layout": "1x3"}}, {"press": "grid_fill_f"}, {"set": {"view": "grid"}, "dump": True},
              {"set": {"view": "nested"}, "dump": True}, {"set": {"view": "grid"}, "dump": True})
    mine, zoomed, back = (x["grid"] for x in d if "outputs" in x)
    assert len({r[3] for r in mine["rows"]}) == 4 and len({r[3] for r in zoomed["rows"]}) == 1, (mine["rows"], zoomed["rows"])
    assert (len(mine["panels"]), len(zoomed["panels"]), mine["layout"], zoomed["nested_layout"]) == (4, 3, "2x2", "1x3"), (mine, zoomed)
    assert back["rows"] == mine["rows"] and [p["field"] for p in back["panels"]] == [p["field"] for p in mine["panels"]], back
    return f"tile {T}, gap {gap}; steps {want({1: rel})[1]}"


def t_grid_nested_drag():
    """A square drawn in the nested zoom while its picture is replaced under the mouse (contour lines come after the picture, a picture
    after the one before it): the square ends where the mouse was let go."""
    mouse = lambda *e: {"gesture": {"on": "map", "mouse": [list(x) for x in e]}, "no_wait": True}
    start, end = mouse(("press", 200, 300), ("move", 230, 330)), mouse(("move", 300, 400), ("release", 300, 400))
    first = [{"window": [1400, 900]}, {"tab": 5}, {"set": {"nested_layout": "1x2", "detail": 3}}, {"set": {"view": "nested"}}, {"sleep": 500}]
    calm, busy = (steps(*first, start, *between, end, {"dump": True})[-1]["grid"] for between in
                  ((), ({"set": {"contours": True}}, {"set": {"index": 5}}, {"set": {"index": 6}, "no_wait": True})))
    assert calm["zoom_rel"]["1"] == busy["zoom_rel"]["1"], (calm["zoom_rel"], busy["zoom_rel"])
    assert busy["panels"][1]["index"] == 6 and busy["traced"], busy


def runs_of_three():
    """Three simulations: two of one box, the second on a finer grid at redshifts of its own, the third of a larger box."""
    root, g = TMP / "three", {}
    rng = np.random.default_rng(23)
    for sim, box, n, snaps, prefixes in (("TNG50-3-Dark", BOX, N, ((3, 2.0), (4, 1.0)), ("ps_output", "ps_coarse")),
                                         ("TNG50-4-Dark", BOX, 24, ((7, 2.2), (9, 0.9)), ("ps_output",)),
                                         ("TNG100-3-Dark", 50.0, N, ((4, 1.0),), ("ps_output",))):
        for snap, z in snaps:
            d = root / sim / f"snapdir_{snap:03d}"
            if not d.exists():
                snapshot(d / f"combined_{snap:03d}.hdf5", box * 1000, z=z)
            for prefix in prefixes:
                m = NC if prefix == "ps_coarse" else n
                for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1)):
                    g[(sim, snap, prefix, sfx)] = grid(d / f"{prefix}.{sfx}", m, nc, rng=rng, kind="streams" if "streams" in sfx else "smooth")
    return root, g


def panel_values(folder, k):
    """Panel k of a grid's saved bundle: its values, rows along the first axis, its entry in figure.json."""
    p = json.loads((folder / "figure.json").read_text())["panels"][k]
    return np.load(folder / p["values"]).T, p


def t_grid_part():
    """A figure grid opened from a magnified map shows that part of the slice in every panel: the same place in Mpc on
    another grid and in another simulation of the box, the same fractions of another box, in the colours of the whole
    slice, with its contour lines; the steps over the picture; a saved figure's data and axes; the map as it was."""
    root, g = runs_of_three()
    at = lambda sim, snap, prefix="ps_output": str(root / sim / f"snapdir_{snap:03d}" / prefix)
    a, look = "TNG50-3-Dark", {"dump": True}
    out = {k: TMP / f"part_{k}" for k in ("grid", "whole", "map")}
    for f in out.values():
        shutil.rmtree(f, ignore_errors=True)
        f.mkdir()
    bundle = lambda k: {"save_bundle": {"dir": str(out[k]), "options": {}}}
    said = steps({"tab": 5}, {"select": at(a, 4)}, {"set": {"range_mode": "slice", "index": 5, "contours": True, "detail": 3}},
                          {"drag": [3, 2, 11, 8], **look}, bundle("map"), {"set": {"grid_layout": "2x2"}}, {"press": "grid_fill_z"},
                          {"set": {"grid_range_panel": True, "grid_0_0": "TNG50-4-Dark", "grid_2_0": "TNG100-3-Dark"}},
                          {"set": {"grid_3_0": a}}, {"set": {"grid_3_1": 1, "grid_3_2": 1}, **look}, bundle("grid"), {"save_info": True},
                          {"press": "step_0", **look}, bundle("whole"), {"save_info": True}, {"key": "Ctrl+[", **look}, {"key": "Ctrl+]", **look},
                          {"key": "Ctrl+Shift+O", **look}, {"press": "step_1"}, {"set": {"axis": 1}, **look}, {"set": {"axis": 0}, **look},
                          {"set": {"view": "map"}, **look}, dirs=(), root=root)
    d = [x for x in said if "outputs" in x]
    mine, part, whole, back, forth, out_of, axis, again, last = d
    stems = [x["stem"] for x in said if "stem" in x]                   # (hundredths of the box: panels of two boxes)
    assert "_zoom-y18.75to68.75-z43.75to93.75pct" in stems[0] and stems[0].replace("_zoom-y18.75to68.75-z43.75to93.75pct", "") == stems[1], stems
    step = [x["line"]["steps"] for x in d]
    assert step[:6] == [["Whole slice", "×2.0"]] * 6 and step[6:] == [[]] * 3, step
    assert [x["line"]["at"] for x in d[:6]] == [1, 1, 0, 0, 1, 0], [x["line"]["at"] for x in d]
    p = part["grid"]["panels"]
    assert [q["root"] for q in p] == [at("TNG50-4-Dark", 9), at(a, 4), at("TNG100-3-Dark", 4), at(a, 4, "ps_coarse")], [q["root"] for q in p]
    f = np.array([3, 11, 7, 15]) / 16                                  # (its columns, and its rows counted from the bottom)
    assert all(np.allclose(q["region"], f, rtol=0, atol=1e-12) for q in p), [q["region"] for q in p]
    size, high = part["grid"]["size"], part["grid"]["tile_h"]
    assert high == size[2] and size[1] == 2 * high + size[3], (size, high)
    for k, (sim, snap, prefix, box) in enumerate(((("TNG50-4-Dark", 9, "ps_output", BOX)), (a, 4, "ps_output", BOX),
                                                  ("TNG100-3-Dark", 4, "ps_output", 50.0), (a, 4, "ps_coarse", BOX))):
        cube = g[(sim, snap, prefix, "a_den")]
        n = cube.shape[0]
        plane = cube[int(5.5 / 16 * BOX / box * n)].astype(float)
        v, saved = panel_values(out["grid"], k)
        # each value the cell's of the panel's own grid there
        i, j = (np.floor((lo + (np.arange(m) + 0.5) / m * (hi - lo)) * n).astype(int) for m, lo, hi in ((v.shape[0], *f[:2]), (v.shape[1], *f[2:])))
        np.testing.assert_array_equal(v, plane[np.ix_(i, j)])
        assert v.shape[0] == v.shape[1] >= 8 * n / 16 and v.shape == (p[k]["n0"], p[k]["n1"]), v.shape
        assert np.allclose(saved["ext"], f * box), saved["ext"]
        assert (saved["n"], saved["corner"], saved["length"]) == (n, [0, 0], [box, box]), saved["length"]
        lo, hi = np.log10(plane[plane > 0].min()), np.log10(plane.max())   # (its own range: the whole slice's)
        assert np.allclose((p[k]["lo"], p[k]["hi"]), (lo, hi), rtol=0, atol=1e-6), (p[k], lo, hi)
        assert whole["grid"]["panels"][k]["lo"] == p[k]["lo"] and whole["grid"]["panels"][k]["n0"] == n, whole["grid"]["panels"][k]
        assert "region" not in whole["grid"]["panels"][k]
    assert p[1]["cells"] == [3, 11, 7, 15] and "cells" not in p[0], (p[1], p[0])
    m = mine["map"]
    assert part["grid"]["centres"][1] == m["rgb"][3 * (5 * 16 + 7):][:3], part["grid"]["centres"]
    # the contour lines: the magnified map's inside the part, cut at its edge
    def points(folder, k):
        ext = f * BOX
        c = json.loads((folder / "figure.json").read_text())["panels"][k]["overlay"]["contours"]
        xy = np.array([q for lv in c for ln in lv["lines"] for q in ln])
        assert k == 0 or ((xy >= ext[[0, 2]] - 1e-9) & (xy <= ext[[1, 3]] + 1e-9)).all(), (xy.min(0), xy.max(0), ext)
        inside = ((xy > ext[[0, 2]] + 1e-6) & (xy < ext[[1, 3]] - 1e-6)).all(1)
        return {tuple(q) for q in np.round(xy[inside], 6)}
    on_map, on_grid = points(out["map"], 0), points(out["grid"], 1)
    assert len(on_map) > 20 and on_map == on_grid, (len(on_map), len(on_grid), len(on_map & on_grid))
    keys = ("size", "tile_h", "panels", "centres")
    assert [forth["grid"][k] for k in keys] == [part["grid"][k] for k in keys] and all(back["grid"][k] == out_of["grid"][k] == whole["grid"][k] for k in keys)
    assert axis["grid"]["shown"] and all("region" not in q for q in axis["grid"]["panels"] + again["grid"]["panels"])      # (another slice)
    assert last["view"] == [0, 0, 1, 1]
    # opened by a fill, closed by its button: the map at the step it was, whichever the grid showed
    d = [x for x in steps({"tab": 5}, {"select": at(a, 4)}, {"drag": [3, 2, 11, 8]}, {"drag": [4, 3, 9, 7], **look}, {"press": "step_1", **look},
                          {"press": "grid_fill_z", **look}, {"press": "step_2", **look}, {"press": "view_map", **look}, {"set": {"view": "grid"}}, {"refresh": True, **look},
                          {"set": {"view": "nested"}, **look}, {"refresh": True, **look}, dirs=(), root=root) if "outputs" in x]
    assert [x["line"]["at"] for x in d[:6]] == [2, 1, 1, 2, 1, 1] and d[4]["view"] == d[1]["view"], [x["line"] for x in d]
    assert [x["line"]["view"] for x in d[5:]] == ["grid", "nested", "nested"], [x["line"] for x in d[5:]]      # (the list read again: still there)
    for a_, b_ in ((d[2], d[5]), (d[6], d[7])):
        assert [a_["grid"][k] for k in keys] == [b_["grid"][k] for k in keys], (a_["grid"], b_["grid"])
    u0, v0, u1, v1 = np.array(d[0]["view"]) * 16                       # (whole cells round the part magnified further)
    want = [np.floor(u0), np.ceil(u1), 16 - np.ceil(v1), 16 - np.floor(v0)]
    assert d[2]["grid"]["panels"][0]["cells"] == [3, 11, 7, 15] and d[3]["grid"]["panels"][0]["cells"] == want != [3, 11, 7, 15], (d[3]["grid"]["panels"], want)
    return f"{size[2]} × {high} pixels each, {len(on_map)} points of the lines equal"


def t_grid_follow():
    """The map's field, component, output or slice changed while the figure grid is shown: the panels that showed the old
    one show the new one, each with what else it showed; none did: the first one; the others stay. Two panels made alike
    by it do not stay together."""
    root, _g = runs_of_three()
    a, b, c = "TNG50-3-Dark", "TNG50-4-Dark", "TNG100-3-Dark"
    at = lambda sim, snap, prefix="ps_output": str(root / sim / f"snapdir_{snap:03d}" / prefix)

    def shown(*st, layout="1x2"):
        d = steps({"tab": 5}, {"select": at(a, 4)}, {"set": {"grid_layout": layout}}, *(dict(x, dump=True) for x in st), dirs=(), root=root)
        d = [x for x in d if "outputs" in x]
        assert all(x["grid"]["shown"] and x["line"]["view"] == "grid" for x in d), [x["line"]["view"] for x in d]
        name = {at(s, k, p): (s, k, p) for s, k, p in ((a, 3, "ps_output"), (a, 4, "ps_output"), (a, 3, "ps_coarse"), (a, 4, "ps_coarse"),
                                                       (b, 7, "ps_output"), (b, 9, "ps_output"), (c, 4, "ps_output"))}
        return [[(*name[q["root"]], q["field"] + ("" if q["component"] == "value" else "." + q["component"])) for q in x["grid"]["panels"]] for x in d]
    out = "ps_output"
    # across redshifts: a field goes to both, a redshift to the map's own, which goes on alone; another simulation to
    # both, each at the nearest redshift there
    fill, vel, comp, z3, z4, sim, box = shown({"press": "grid_fill_z"}, {"set": {"field": "velocity"}}, {"set": {"component": "y"}},
                                              {"set": {"snap": 0}}, {"set": {"snap": 1}}, {"set": {"sim": b}}, {"set": {"sim": c}})
    assert fill == [(a, 3, out, "density"), (a, 4, out, "density")], fill
    assert vel == [(a, 3, out, "velocity.vectors"), (a, 4, out, "velocity.vectors")] and comp == [(a, 3, out, "velocity.y"), (a, 4, out, "velocity.y")], (vel, comp)
    assert z3 == [comp[0], comp[0]] and z4 == comp, (z3, z4)
    assert sim == [(b, 7, out, "velocity.y"), (b, 9, out, "velocity.y")] and box == [(c, 4, out, "velocity.y")] * 2, (sim, box)
    # across fields: the map's field to its panel alone, a redshift to all
    fill, vel, back, z3 = shown({"press": "grid_fill_f"}, {"set": {"field": "velocity"}}, {"set": {"field": "density"}}, {"set": {"snap": 0}}, layout="1x3")
    fields = [q[3] for q in fill]
    assert len(set(fields)) == 3 and "velocity.vectors" in fields[1:] and [q[3] for q in vel] == ["velocity.vectors", *fields[1:]] and back == fill, (fill, vel, back)
    assert z3 == [(a, 3, *q[2:]) for q in fill], z3
    # across outputs: another type to the panel of the old one; a redshift to both, each of its own type
    fill, z3, kind = shown({"press": "grid_fill_t"}, {"set": {"snap": 0}}, {"set": {"prefix": "ps_coarse"}})
    assert fill == [(a, 4, out, "density"), (a, 4, "ps_coarse", "density")] and z3 == [(a, 3, *q[2:]) for q in fill], (fill, z3)
    assert kind == [z3[1], z3[1]], kind
    # no panel of the map's: the first takes it; a panel chosen in the table stays
    none, more = shown({"press": "grid_fill_z"}, {"set": {"grid_0_3": "velocity", "grid_1_3": "velocity"}}, {"set": {"field": "streams"}},
                       {"set": {"field": "density"}})[2:]
    assert none == [(a, 4, out, "streams"), (a, 4, out, "velocity.vectors")] and more == [(a, 4, out, "density"), none[1]], (none, more)


def t_grid_panels():
    """The figure grid's panels: a small colour bar in each where their fields or ranges differ, one under them where they
    are one; the place, cell and value under the mouse in the panel it points at, in the nested zoom too; the Colour range
    row, whose choice is kept with the view."""
    look, a = {"dump": True}, G[(4, "ps_output", "a_den")].astype(float)
    cell, bars = BOX / N, lambda x: x["grid"]["bars"]
    d = [x for x in steps({"tab": 5}, {"set": {"index": 5, "grid_layout": "2x2"}}, {"press": "grid_fill_f", **look}, {"hover": [1, 1], **look},
                          {"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_z", **look}, {"set": {"grid_range_panel": True}, **look},
                          {"hover": [300, 40], **look}, {"set": {"field": "velocity"}, **look}, {"set": {"field": "density", "grid_merge": True}, **look},
                          {"set": {"grid_merge": False}, **look}, {"hover": [258, 40], **look}, {"set": {"nested_layout": "1x2", "view": "nested"}, **look},
                          {"hover": [400, 40], **look}, {"set": {"grid_1_3": "velocity"}, **look}, {"set": {"view": "map"}, **look}) if "outputs" in x]
    fields, over, one, own, right, vel, merged, apart, between, nested, in_nested, mixed, after = d
    assert fields["grid"]["bar"] is None and [b[:3] for b in bars(fields)] == [[p["lo"], p["hi"], p["log"]] for p in fields["grid"]["panels"]], bars(fields)
    assert one["grid"]["bar"] and bars(one) == [None, None] and one["grid"]["shared"], bars(one)
    assert own["grid"]["bar"] is None and None not in bars(own) and bars(own)[0][:2] != bars(own)[1][:2] and not own["grid"]["shared"], bars(own)
    assert merged["grid"]["bar"] and merged["grid"]["shared"] and bars(merged) == [None, None], merged["grid"]
    assert not apart["grid"]["shared"] and None not in bars(apart) and nested["grid"]["bar"] and None not in bars(mixed), (apart["grid"], bars(mixed))

    # under the mouse, also once the panel shows another field
    def said(text, want_cell, value):
        x, y, *ijk, v = numbers(text)
        assert ijk == want_cell and abs(v - value) < 1e-4 * abs(value), (text, want_cell, value)
        assert np.allclose((x, y), ((ijk[1] + 0.5) * cell, (ijk[2] + 0.5) * cell), rtol=0, atol=1e-3), text
    said(over["readout"], [5, 0, N - 1], a[5, 0, N - 1])
    T, gap = right["grid"]["size"][2:]
    i, j = (300 - T - gap) * N // T, N - 1 - 40 * N // T
    said(right["readout"], [5, i, j], a[5, i, j])
    said(vel["readout"], [5, i, j], np.linalg.norm(G[(4, "ps_output", "a_vel")][5, i, j, 1:].astype(float)) * np.sqrt(1 / 2.5))   # (km/s, in the plane)
    assert between["readout"].strip() == "", between["readout"]                 # (between two panels)
    T, gap = in_nested["grid"]["size"][2:]
    r = in_nested["grid"]["panels"][1]["cells"]
    i, j = r[0] + (400 - T - gap) * (r[1] - r[0]) // T, r[3] - 1 - 40 * (r[3] - r[2]) // T
    said(in_nested["readout"], [5, i, j], a[5, i, j])
    words.say("figure grid: under the mouse", [over["readout"], right["readout"], in_nested["readout"]])
    words.say("figure grid: the panels' colour bars", [str(b[3]) for b in bars(fields)])
    # kept with the view
    st = steps({"tab": 5}, {"set": {"grid_range_panel": True}}, {"state": True})[-1]["state"]
    assert st["grid"]["shared"] is False, st["grid"]
    again = steps({"tab": 5}, {"restore": st, "dump": True}, {"restore": {**st, "grid": {**st["grid"], "shared": True}}, "dump": True})
    assert [x["grid"]["shared"] for x in again if "outputs" in x] == [False, True], again


def t_grid_greyed():
    """What the figure grid and the nested zoom do not draw is greyed with the reason while they are shown, its rows where
    they were; back on the map all as before."""
    everything = {"contours": True, "voids": True, "void_sigma": 3.2, "crit": True, "flow_mode": "stream", "field": "velocity", "vectors": True,
                  "thickness": 2, "grid_range_panel": True, "grid_layout": "1x2", "nested_layout": "1x2"}
    look = {"widgets": True}
    d = [outline(x["controls"]) for x in steps(
        {"tab": 5}, {"set": everything}, {"press": "grid_fill_z"}, {"set": {"view": "map"}}, look, {"set": {"view": "grid"}}, look,
        {"set": {"view": "map", "compare": COARSE}}, look, {"set": {"view": "grid"}}, look, {"set": {"view": "nested"}}, look,
        {"set": {"zoom_kind_point": True}}, look, {"set": {"zoom_kind_view": True}}, {"set": {"view": "grid", "grid_merge": True}}, look,
        {"set": {"view": "map", "grid_merge": False}}, look, {"set": {"compare": ""}}, look) if "controls" in x]
    rows = [{} for _ in d]
    for x, r in zip(d, rows):
        for k, line in enumerate(x):
            if ("(grey)" in line or "- this zoom" in line) and "(hidden)" not in line:
                tip = x[k + 1].strip() if k + 1 < len(x) else ""
                r[line.strip()] = tip if tip.startswith("tip:") else ""
    alone, only, before, grid_, nested, points, merged, after, last = rows
    assert before == after and alone == last, (set(before.items()) ^ set(after.items()), set(alone.items()) ^ set(last.items()))
    for what, r, there in (("the figure grid", grid_, before), ("its panels merged", merged, grid_), ("the nested zoom", nested, before),
                           ("the nested zoom's point values", points, nested)):
        words.say(f"greyed in {what}", [f"{k} · {t}" for k, t in r.items() if there.get(k) != t])
    # (a row's name has no colon, on every page)
    colons = {k.strip() for x in d for k in x if k.replace("(grey)", "").rstrip().endswith(":")}
    assert not colons, colons
    # nothing hidden or added by it
    there = [[k.replace("(grey)", "").rstrip() for k in x if not k.strip().startswith(("tip:", "page "))] for x in d]
    assert there[0] == there[1] and len(only) > len(alone), sorted(set(there[0]) ^ set(there[1]))


def t_grid_voids():
    """Each grid panel draws its own output's voids (explore_voids._panel_voids), clipped to its tile: the whole
    slice's and a nested zoom square's outlines are grids.void_overlay's over that panel's extent."""
    import explore  # noqa: F401
    import explore_grid as EG
    import grids as G
    root = void_run()
    sig = 3.2
    rows, _ov, res = python_overlay(root, sig, "ellipsoid", False, 0, 16)
    # the slice through the first void drawn, a square on it for the second panel
    k0 = rows[0]
    c = res["_centres"][k0]
    idx = int(np.floor(c[0] / (50.0 / 32))) % 32
    d = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig, "index": idx}},
              {"set": {"nested_layout": "1x2"}}, {"set": {"view": "nested"}, "dump": True},
              dirs=(CUSTOM, root.parent))[-1]
    g = d["grid"]
    assert g["shown"] and g["void_outlines"] > 0, (g["state"], g.get("void_outlines"))
    assert d["map"]["index"] == idx, (d["map"]["index"], idx)
    rows, _ov, res = python_overlay(root, sig, "ellipsoid", False, 0, idx)
    v = res["_v"]
    T = g["size"][2]
    cell = 50.0 / 32
    total = 0
    for k, c in enumerate(EG.zoom_order(1, 2)):
        p = g["panels"][c]
        u0, u1, v0, v1 = p["region"]
        ov = G.void_overlay(v, 0, (idx + 0.5) * cell, [1, 2], [u0 * 50, v0 * 50], [u1 * 50, v1 * 50], T, T, cell / 2,
                            v["periodic"])
        n = len(ov["circles"]) + len(ov["ellipses"]) + len(ov["dashed"])
        assert p["voids"] == n, (k, p["voids"], n)
        total += n
    assert g["void_outlines"] == total, (g["void_outlines"], total)
    # a slab of five cells: the centres within it filled
    g = steps({"tab": 5}, {"select": str(root)}, {"set": {"voids": True, "void_sigma": sig, "index": idx, "thickness": 5}},
              {"set": {"grid_layout": "1x2", "grid_toggle": True}, "dump": True}, dirs=(CUSTOM, root.parent))[-1]["grid"]
    marks = [len(G.void_overlay(v, 0, (idx + 0.5) * cell, [1, 2], [0, 0], [50, 50], T, T, h * cell / 2, v["periodic"])["marks"])
             for h in (1, 5)]
    assert g["void_marks"] == 2 * marks[1], (g["void_marks"], marks)
    return f"{g['panels'][0]['voids']} + {g['panels'][1]['voids']} outlines"


def t_first_open():
    """Explore opened in a new session: the output of last time as it was, in one map, found in its own folder before the
    others are; then all are listed. One that is asked for meanwhile is shown in its place, in one map too."""
    st = steps({"tab": 5}, {"set": {"field": "velocity", "axis": 1, "index": 5, "contours": True}},
               {"set": {"component": "x", "cmap": "cividis"}}, {"set": {"compare": COARSE}}, {"state": True})[-1]["state"]
    want = steps({"tab": 5}, {"restore": st, "dump": True}, {"state": True})
    got = steps({"restore": st, "dump": True}, {"state": True})
    assert got[0]["maps"] == 1 and got[0]["restored"] and want[0]["restored"], (got[0]["maps"], got[0]["output"])
    assert got[1] == want[1], {k: (v, got[1]["state"].get(k)) for k, v in want[1]["state"].items() if v != got[1]["state"].get(k)}
    for k in ("outputs", "output", "simulation_menu", "snapshot_menu", "output_menu", "compare", "map", "info", "title"):
        assert got[0].get(k) == want[0].get(k), k
    # a session of an older app, its nested zoom on: its rows are the nested zoom's, however the session is opened
    old = dict(st, grid={**st["grid"], "nested": True}, grid_rows=[{"row": i, "root": o, "field": "density", "component": "value"} for i, o in enumerate((FINE, COARSE))])
    a, b = (steps(*tab, {"restore": old, "dump": True})[-1]["grid"] for tab in ([{"tab": 5}], []))
    assert a == b and not any("density" in r for r in a["rows"]), (a["rows"], b["rows"])
    # the one remembered has gone: the settings for every output, on the output listed first
    gone = dict(st, root=str(TMP / "gone"), compare=0)
    a, b = steps({"tab": 5}, {"restore": gone, "dump": True})[-1], steps({"restore": gone, "dump": True})[-1]
    assert b["maps"] == 1 and (b["output"], b["map"], b["outputs"]) == (a["output"], a["map"], a["outputs"]), (b["maps"], b["output"])
    # Open in Explore before anything was listed: that output, at the field and the place of last time
    c = steps({"restore": st, "no_wait": True}, {"explore": COARSE, "dump": True})[-1]
    d = steps({"tab": 5}, {"restore": st}, {"explore": COARSE, "dump": True})[-1]
    assert c["maps"] == 1 and c["output"] == COARSE and (c["map"], c["outputs"]) == (d["map"], d["outputs"]), (c["maps"], c["output"])


def t_rescan_vanished():
    """A run trashed from outside while Explore shows it: after the Runs tab's rescan the output is no longer listed
    (explore.refresh_if_vanished), the map shows another one."""
    import shutil
    gone = TMP / "gone_runs"
    shutil.rmtree(gone, ignore_errors=True)
    gone.mkdir()
    for f in CUSTOM.glob("plane.*"):
        shutil.copy(f, gone / f.name.replace("plane", "trash"))
    root = str(gone / "trash")
    files = [str(f) for f in gone.glob("trash.*")]
    d = steps({"tab": 5}, {"select": root}, {"dump": True}, {"remove": files}, {"rescan": True}, {"dump": True},
              dirs=(CUSTOM, gone))
    before, after = [x for x in d if "outputs" in x]
    removed = next(x for x in d if "removed" in x)
    assert before["output"] == root, before["output"]
    assert removed["removed"] == len(files), removed
    assert after["output"] != root and after["outputs"] == before["outputs"] - 1, (after["output"], after["outputs"])
    return f"{len(files)} files gone; now {Path(after['output']).name}"


def t_open_output():
    """Open Output (explore.open_file, extended: Luuk's choice of 16 Dec): any grid file of an output (not only den/vel)
    or a folder of outputs; listed under 'Opened files' (the figure grid's menus too), an output listed already shown
    where it is, remembered with the state and listed again in the next session, dropped by a rescan once gone."""
    import shutil
    far = TMP / "elsewhere"
    shutil.rmtree(far, ignore_errors=True)
    far.mkdir()
    for f in CUSTOM.glob("plane.*"):
        shutil.copy(f, far / f.name.replace("plane", "far"))
    for f in SNAP4.glob("ps_coarse.*"):
        shutil.copy(f, far / f.name.replace("ps_coarse", "cube"))
    fr, cube = str(far / "far"), str(far / "cube")
    d = steps({"tab": 5}, {"dump": True}, {"open": fr + ".a_streams"}, {"dump": True}, {"open": str(far)},
              {"dump": True}, {"open": FINE + ".a_den"}, {"dump": True}, {"open": str(TMP / "nothing_here")},
              {"set": {"grid_toggle": True}}, {"dump": True}, {"state": True})
    dumps = [x for x in d if "outputs" in x and "groups" in x]
    base = dumps[0]["outputs"]
    opens = [x for x in d if "opened" in x]
    # a streams file (Python's dialog: den/vel only) opens its output under 'Opened files', with the sidecar's box
    assert opens[0]["opened"] and opens[0]["output"] == fr, opens[0]
    a = dumps[1]
    assert a["outputs"] == base + 1 and a["group"] == a["groups"][-1] and a["group"] not in dumps[0]["groups"], a["groups"]
    words.say("an output opened: the groups, its title", [*a["groups"], a["output_title"]])
    # a folder: every output in it (one of them listed already), the first by name shown
    assert opens[1]["opened"] and opens[1]["output"] == cube and dumps[2]["outputs"] == base + 2, opens[1]
    # an output the search lists: shown where it is, not listed twice
    assert opens[2]["opened"] and opens[2]["output"] == FINE and dumps[3]["outputs"] == base + 2, opens[2]
    assert dumps[3]["group"] == "TNG50-3-Dark", dumps[3]["group"]
    assert opens[3]["opened"] is False, opens[3]
    assert a["group"] in dumps[4]["grid"]["sims"], dumps[4]["grid"]["sims"]      # (the figure grid's menus too)
    st = d[-1]["state"]
    assert sorted(st["opened"]) == [cube, fr], st["opened"]
    if sys.platform == "win32":     # (the files it holds open cannot be removed under it there: no dropping to see)
        return "file, folder, listed, remembered (dropped once gone: not on Windows, open files are not deleted)"
    # the next session: both listed again before its output is selected; a rescan drops one whose grids have gone
    files = [str(f) for f in far.glob("far.*")]
    e = steps({"tab": 5}, {"restore": dict(st, root=fr)}, {"dump": True}, {"remove": files}, {"rescan": True},
              {"dump": True}, {"state": True})
    r = next(x for x in e if "restored" in x)
    before, after = [x for x in e if "outputs" in x and "groups" in x]
    assert r["restored"] and r["output"] == fr and before["outputs"] == base + 2, (r, before["outputs"])
    assert after["outputs"] == base + 1 and after["output"] != fr, (after["outputs"], after["output"])
    assert e[-1]["state"]["opened"] == [cube], e[-1]["state"]["opened"]
    # a folder and then a file before the folder's grids are all found: all of them listed, the file's on screen. Another output
    # chosen meanwhile stays on screen
    alone = TMP / "alone"
    shutil.rmtree(alone, ignore_errors=True)
    alone.mkdir()
    for f in CUSTOM.glob("plane.*"):
        shutil.copy(f, alone / f.name.replace("plane", "solo"))
        shutil.copy(f, far / f.name.replace("plane", "far"))
    said, now = steps({"tab": 5}, {"open": [str(far), str(alone / "solo.a_den")]}, {"dump": True})[-2:]
    assert said["opened"] and now["output"] == str(alone / "solo") and now["outputs"] == base + 3, (said, now["outputs"])
    said, now = steps({"tab": 5}, {"open": str(far), "meanwhile": COARSE}, {"dump": True})[-2:]
    assert said["opened"] and now["output"] == COARSE and now["outputs"] == base + 2, (said, now["outputs"])
    return f"file, folder ({len(list(far.glob('cube.*')))} cube files), listed, remembered, dropped once gone"


def t_copies_made_since():
    """Fast-read copies made while Explore lists the output (Runs > Make missing files, or a run in another program): the next
    z-slice is read off them, not off the grid (what is remembered of an output without copies holds as long as its record). The
    same for a copy that comes back where its record stayed (its folder was elsewhere)."""
    d, aside = TMP / "copies_since", TMP / "copies_aside"
    for x in (d, aside):
        shutil.rmtree(x, ignore_errors=True)
        x.mkdir()
    grid(d / "since.a_den", 40, rng=np.random.default_rng(3))
    (d / "since.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 20] * 3}))
    pr = subprocess.run([str(REPO / "lamina"), "bricks", str(d / "since"), "--suffixes", "a_den"], capture_output=True, text=True, timeout=120)
    assert pr.returncode == 0, pr.stderr[-800:]
    record, copy = d / "since.manifest.json", d / "bricks" / "since.a_den"
    copy.write_bytes(np.full(copy.stat().st_size // 4, 7, np.float32).tobytes())        # (what is read shows)
    env = {"LAMINA_CUBE_EAGER_BYTES": "10000", "LAMINA_NO_PLANE_GATHER": "1", "LAMINA_NO_PRELOAD": "1", "LAMINA_GUI_CUBE_GB": "0.0001",
           "LAMINA_NO_GRID_AHEAD": "1"}
    a = np.fromfile(d / "since.a_den", np.float32).reshape(40, 40, 40)
    for gone in ((copy, record), (copy,)):
        moves = []
        for f in gone:
            shutil.move(f, aside / f.name)
            moves.append([str(aside / f.name), str(f)])
        before, after = [x for x in steps({"tab": 5}, {"select": str(d / "since")}, {"set": {"axis": 2, "index": 3}}, {"sleep": 2500}, {"dump": True},
                                          {"copy": moves}, {"set": {"index": 36}}, {"dump": True}, dirs=(CUSTOM, d), env=env) if "outputs" in x]
        np.testing.assert_allclose(plane_of(before["map"]), a[:, :, 3].ravel())
        assert np.all(plane_of(after["map"]) == 7), f"the z-slice was not read off the copy made since ({len(gone)} files)"


def t_full_load():
    """The map's whole grid loaded in the background (explore.py _maybe_load_full; mapped, Luuk's choice of 16 Dec):
    the note beside the slice's place while it runs, a z-plane waiting for it and equal to the grid's, another field's
    map loading its component cube instead when the file does not fit, nothing loaded for a hi-res or compared map."""
    env = {"LAMINA_GUI_CUBE_GB": "0.00004", "LAMINA_CUBE_EAGER_BYTES": "10000", "LAMINA_SLOW_FULL_LOAD": "4000",
           "LAMINA_NO_PLANE_GATHER": "1"}
    d = steps({"tab": 5}, {"dump": True}, {"set": {"axis": 2, "index": 3}, "dump": True},
              {"set": {"field": "velocity"}, "dump": True}, {"set": {"axis": 1, "index": 5}, "dump": True}, env=env)
    first, z, vel, y = [x for x in d if "full_load" in x]
    fl = first["full_load"]
    assert fl and fl["kind"] == "cube" and fl["note"], fl
    words.say("the whole grid loading, beside the slice's place", re.sub("[0-9.]+", "#", fl["note"]))
    # (the load over: its bytes all read; the window may hear of the plane first and of the load a moment later)
    over = lambda job: job is None or job["done"] >= job["bytes"]          # noqa: E731
    assert over(z["full_load"]) and not z["full_load_error"], (z["full_load"], z["full_load_error"])
    a = G[(4, "ps_output", "a_den")]
    np.testing.assert_array_equal(plane_of(z["map"]), a[:, :, 3].astype(float).ravel())
    assert vel["map"]["field"] == "velocity" and over(vel["full_load"]), vel["full_load"]
    v = G[(4, "ps_output", "a_vel")].astype(np.float64) * np.sqrt(1 / 2.5)      # (stored: sqrt(a) times km/s)
    comp = vel["map"]["component"]
    assert comp == y["map"]["component"] == "vectors", comp
    got, want = plane_of(vel["map"]), np.hypot(v[:, :, 3, 0], v[:, :, 3, 1]).ravel()       # (the speed in the slice)
    assert np.allclose(got, want, rtol=2e-7, atol=0), float(np.abs(got - want).max())
    np.testing.assert_allclose(plane_of(y["map"]), np.hypot(v[:, 5, :, 0], v[:, 5, :, 2]).ravel(), rtol=2e-7, atol=0)
    if sys.platform == "win32":     # (no mincore there: whether the file is in the file cache is not known, no gather)
        return f"cube note '{fl['note']}', z-plane equal (waited for), velocity {comp} from its component cube"
    # a file in the file cache: the z-plane gathered from it at once, the load still going, the same plane
    g = steps({"tab": 5}, {"dump": True}, {"set": {"axis": 2, "index": 3}, "dump": True},
              env={k: v for k, v in env.items() if k != "LAMINA_NO_PLANE_GATHER"})
    gz = [x for x in g if "full_load" in x][-1]
    assert gz["full_load"] and gz["full_load"]["kind"] == "cube", gz["full_load"]
    np.testing.assert_array_equal(plane_of(gz["map"]), a[:, :, 3].astype(float).ravel())
    return f"cube note '{fl['note']}', z-plane equal (waited for, or gathered from the file cache meanwhile), " \
           f"velocity {comp} from its component cube"


def t_job_memory():
    """A job's start lets go of Explore's caches and caps them while it runs (app_run._begin: grids.drop_cubes +
    cap_cubes): the cube cache at most 1 GB, back to full at the job's end; a download (data) lets go of nothing;
    macOS's memory-pressure warning trims the cache to the run-time cap, critical empties it; the map stays right."""
    d = steps({"tab": 5}, {"set": {"axis": 2, "index": 3}, "dump": True}, {"memory": "job:grids"},
              {"set": {"index": 4}, "dump": True}, {"memory": "job_end"}, {"set": {"index": 5}, "dump": True},
              {"memory": "job:data"}, {"memory": "job_end"}, {"memory": "warn"}, {"memory": "critical"},
              {"set": {"index": 6}, "dump": True})
    mem = [x for x in d if "cube_budget" in x]
    maps = [x for x in d if "map" in x]
    start, end, data, data_end, warn, crit = mem
    full = end["cube_budget"]
    # (the cache emptied: 'freed' counts only the app's own bytes, so a mapped grid's pages, the file's, add nothing)
    assert start["freed"] >= 0 and start["cube_room"] == start["cube_budget"] == min(full, 10 ** 9), (start, end)
    assert data["freed"] == 0 and data["cube_budget"] == full, data
    assert warn["cube_budget"] == full and crit["cube_budget"] == full, (warn, crit)
    a = G[(4, "ps_output", "a_den")]
    for m, k in zip(maps, (3, 4, 5, 6)):
        np.testing.assert_array_equal(plane_of(m["map"]), a[:, :, k].astype(float).ravel())
    return f"job start let go of {start['freed']} B (budget {start['cube_budget']:.3g} during the job, {full:.3g} " \
           f"after), a download nothing, pressure warn {warn['freed']} B / critical {crit['freed']} B, maps equal"


def t_ahead_after_short():
    """The maps made ahead after a job during which the memory ran short: as many slices ahead as before it at once (a
    window halved while nothing was held in it had shrunk to nothing, and grew back a slice at a time)."""
    on = [{"set": {"field": "density", "axis": 0, "index": k}, "dump": True} for k in (3, 4)]
    d = steps({"tab": 5}, on[0], {"memory": "job:grids"}, {"memory": "warn"}, {"memory": "job_end"}, on[1])
    before, after = (x["hires"]["ahead"] for x in d if "map" in x)
    assert after["reach"] == before["reach"] > 1 and after["budget"] == before["budget"], (before, after)
    return f"{after['reach']} slices a side, before and after"


def t_kept_limit():
    """Explore's caches together: over 60% of the memory (a pretended one) the quickest to make again go, down to it, and
    the others stay; where the memory free falls under a tenth they let go of what the map shown does not need, under
    4% of all of it. The map stays right."""
    st = ({"tab": 5}, {"set": {"field": "density", "axis": 0, "index": 3, "voids": True, "flow_mode": "stream"}},
          {"quiet": 20000}, {"sleep": 500}, {"memory": {}})

    def after(gb, event):
        # (macOS says itself when the memory is short, and the app waits for that: its event is sent here)
        said = [{"memory": event}] if event and sys.platform == "darwin" else []
        d = steps(*st, {"memory": gb}, *said, {"sleep": 3500}, {"memory": {}}, {"set": {"index": 5}, "dump": True},
                  env={"LAMINA_NO_KEPT_RANGES": "1"})
        before, _, then = (x["kept"] for x in d if set(x) == {"kept"})
        np.testing.assert_array_equal(plane_of(d[-1]["map"]), G[(4, "ps_output", "a_den")][5].astype(float).ravel())
        return before, then
    whole, low = after({"free_gb": 0.5}, "warn")                             # (of the 6 GB that plain_env gives)
    quick, slow = ("maps ahead", "maps", "colour ranges"), ("flow lines", "grids", "voids")
    assert all(whole[k] > 0 for k in quick + slow), whole
    assert low["maps"] == low["colour ranges"] == low["flow lines"] == 0 and low["maps ahead"] < whole["maps ahead"], (whole, low)
    # (small grids; the voids shown stay, those found ahead go and may be back by now)
    assert low["grids"] > 0 and 0 < low["voids"] <= whole["voids"], (whole, low)
    _, none = after({"free_gb": 0.2}, "critical")
    assert not any(none[k] for k in quick + ("flow lines", "grids")) and 0 < none["voids"] <= whole["voids"], (whole, none)
    most = sum(whole.values()) - whole["maps ahead"] - whole["maps"] / 2
    held, then = after({"ram_gb": most / 0.6 / 2**30}, None)
    assert sum(held.values()) > most * 1.05 and sum(then.values()) <= most, (most, held, then)
    assert then["maps"] == 0 and all(then[k] >= held[k] for k in slow), (most, held, then)       # (a search ahead goes on)
    return f"{sum(held.values()) / 1e6:.2f} MB kept, {sum(then.values()) / 1e6:.2f} MB under a limit of {most / 1e6:.2f} MB; " \
           f"{sum(low.values()) / 1e6:.2f} MB with 8% of the memory free, {sum(none.values()) / 1e6:.2f} MB with 3%"


def t_preload_after_job():
    """After a job Explore loads the output's grids ahead again (round 8; the Mac found it never did: the grids were
    marked loaded for good while the job's start had let go of them): the same grids kept after the job's end as before
    its start, with no map asked for in between."""
    st = ({"tab": 5}, {"set": {"field": "density", "axis": 2, "index": 3}}, {"sleep": 2500}, {"memory": "job:data"},
          {"memory": "job:grids"}, {"memory": "job_end"}, {"sleep": 2500}, {"memory": "job:data"})
    env = {"LAMINA_CUBE_EAGER_BYTES": "10000"}
    mem = [x for x in steps(*st, env=env) if "cube_room" in x]
    before, start, end, after = mem
    assert before["cube_room"] < before["cube_budget"], before        # (grids loaded ahead before the job)
    assert start["cube_room"] == start["cube_budget"], start            # (let go of at its start)
    assert after["cube_room"] == before["cube_room"], (before, after)
    return f"{(before['cube_budget'] - before['cube_room']) / 1e6:.2f} MB kept before the job and again after it"


KEPT_RANGE_GOLD = (-2.4248467415231243, 0.7866811947725318)   # the fixture's density range under "range-code-1"
                                                              # (Linux; compared to 1e-9: another libm's last bits)


def t_kept_ranges():
    """Whole-cube colour ranges kept between sessions (Luuk's choice of 17 Dec): a range found is written to
    '<lamina cache>/explore/ranges-v1.tsv' with its files' identity; the next session draws in the kept range without
    reading its planes again; a grid written again (another identity) has its range found afresh."""
    cache = TMP / "ranges_cache"
    shutil.rmtree(cache, ignore_errors=True)
    env = {"LAMINA_CACHE_DIR": str(cache)}
    m1 = steps({"tab": 5, "dump": True}, env=env)[0]["map"]
    kept = cache / "explore" / "ranges-v1.tsv"
    lines = kept.read_text().splitlines()
    mine = [ln for ln in lines if ln.split("\t")[0].startswith(str(FINE) + "|density|")]
    assert mine, lines
    lo, hi = float(mine[0].split("\t")[3]), float(mine[0].split("\t")[4])
    assert (lo, hi) == (m1["lo"], m1["hi"]), (lo, hi, m1["lo"], m1["hi"])
    # kept ranges are keyed on the range code's version (explore_tab.cc kRangeCode), not on the app's binary: when the
    # fixture's range changes, the range code changed -- bump kRangeCode there and record the new range here
    assert any("\trange-code-" in ln for ln in mine), mine
    assert all(abs(a - b) <= 1e-9 * abs(b) for a, b in zip((m1["lo"], m1["hi"]), KEPT_RANGE_GOLD)), (f"the range code gives ({m1['lo']!r}, {m1['hi']!r}), not "
                                                     f"{KEPT_RANGE_GOLD}: bump kRangeCode in src/app/explore_tab.cc")
    # the kept values are the ones drawn next time: put others there, the same files' identity
    fake = [ln if ln not in mine else "\t".join(ln.split("\t")[:3] + ["0.125", "4.5"]) for ln in lines]
    kept.write_text("\n".join(fake) + "\n")
    m2 = steps({"tab": 5, "dump": True}, env=env)[0]["map"]
    assert (m2["lo"], m2["hi"]) == (0.125, 4.5), (m2["lo"], m2["hi"])
    # the grid written again (its time): the range found afresh, the true one
    den = Path(str(FINE) + ".a_den")
    st = den.stat()
    try:
        os.utime(den, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        m3 = steps({"tab": 5, "dump": True}, env=env)[0]["map"]
    finally:
        os.utime(den, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert (m3["lo"], m3["hi"]) == (m1["lo"], m1["hi"]), (m3["lo"], m3["hi"], m1["lo"], m1["hi"])
    off = steps({"tab": 5, "dump": True}, env=dict(env, LAMINA_NO_KEPT_RANGES="1"))[0]["map"]
    assert (off["lo"], off["hi"]) == (m1["lo"], m1["hi"])
    return f"{len(lines)} ranges kept; the kept one drawn next session; a rewritten grid's found again"


def t_grid_preview():
    """A z-plane of a grid that is not in memory drawn first from the output's coarse copy (explore.py _maybe_preview;
    'lamina coarse'): the copy's picture at once, labelled, no values meanwhile, then the full plane in its place; a
    plane that is quick to read (an x-plane) is not previewed."""
    p = subprocess.run([str(LAMINA), "coarse", FINE, "--levels", str(N // 2)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-1500:]
    try:
        env = {"LAMINA_GUI_CUBE_GB": "0.00004", "LAMINA_CUBE_EAGER_BYTES": "10000", "LAMINA_SLOW_FULL_LOAD": "4000",
               "LAMINA_PREVIEW_MIN_BYTES": "1", "LAMINA_PREVIEW_LEVELS": str(N // 2), "LAMINA_NO_PLANE_GATHER": "1"}
        d = steps({"tab": 5}, {"set": {"field": "density", "axis": 0, "index": 3}, "dump": True},
                  {"scroll": {"widget": "index", "to": [4], "every": 50}},
                  {"scroll": {"widget": "axis", "to": [2], "every": 50}}, {"dump": True}, env=env)
        x_scroll, z_scroll = [e["scroll"] for e in d if "scroll" in e]
        assert not any(e["previewing"] for e in x_scroll), x_scroll           # an x-plane: one block, no preview
        coarse = [e for e in z_scroll if e["previewing"]]
        assert coarse and all(e["coarse"] == N // 2 for e in coarse), z_scroll
        assert not z_scroll[-1]["previewing"], z_scroll                         # the full plane replaced it
        # the preview names the full grid's plane (not the copy's index), its note goes with it
        full = z_scroll[-1]
        assert {e["title"] for e in coarse} == {coarse[0]["title"]} != {full["title"]}, ([e["title"] for e in coarse], full)
        words.say("map title and readout: the coarse copy first, then the full plane",
                  [x for e in (coarse[0], full) for x in (e["title"], e["readout"])])
        last = [e for e in d if "map" in e][-1]
        assert last["map"]["axis"] == 2 and last["title"] == full["title"], last["title"]
        a = G[(4, "ps_output", "a_den")]
        np.testing.assert_array_equal(plane_of(last["map"]), a[:, :, 4].astype(float).ravel())
        first_ms = coarse[0]["ms"]
        full_ms = z_scroll[-1]["ms"]
    finally:
        shutil.rmtree(Path(FINE).parent / f"coarse{N // 2}", ignore_errors=True)
        Path(FINE + ".manifest.json").unlink(missing_ok=True)    # (its coarse record)
    return f"coarse {N // 2}³ preview at {first_ms} ms, the full plane at {full_ms} ms"


def t_compare_preview():
    """A comparison of two outputs on a slow disk: their coarse copies' difference first, in the difference's own colours and scale."""
    other = str(Path(FINE).parents[1] / "snapdir_003" / "ps_output")
    subprocess.run([str(LAMINA), "coarse", FINE, "--levels", str(N // 2)], capture_output=True, check=True)
    subprocess.run([str(LAMINA), "coarse", other, "--levels", str(N // 2)], capture_output=True, check=True)
    try:
        env = {"LAMINA_GUI_CUBE_GB": "0.00004", "LAMINA_CUBE_EAGER_BYTES": "1000", "LAMINA_PREVIEW_MIN_BYTES": "1", "LAMINA_NO_PRELOAD": "1",
               "LAMINA_PREVIEW_LEVELS": str(N // 2), "LAMINA_NO_PLANE_GATHER": "1", "LAMINA_NO_MMAP": "1", "LAMINA_NO_QUIET_WORK": "1",
               **slow_reads(TMP, "snapdir_003/ps_output.a_den", N**3 * 4 / 1.5e6)}
        d = steps({"tab": 5}, {"set": {"field": "density", "axis": 0, "index": 3}}, {"set": {"compare": other}},
                  {"scroll": {"widget": "axis", "to": [2], "every": 50}}, env=env)
    finally:
        for o in (FINE, other):
            shutil.rmtree(Path(o).parent / f"coarse{N // 2}", ignore_errors=True)
            Path(o + ".manifest.json").unlink(missing_ok=True)
    seen = [x["scroll"] for x in d if "scroll" in x][0]
    bars = [e["bar"] for e in seen if e["previewing"]]
    assert bars and not seen[-1]["previewing"] and all(np.isclose(lo, -hi) and not log for lo, hi, log in (*bars, seen[-1]["bar"])), seen
    return f"{len(bars)} pictures of the copies"


def t_late_preview():
    """A map expected at once whose disk turns out to be busy: its coarse copy after a moment, then the map as ever. Slices
    stepped through come in full all the same, a slab on screen stays there while the range of its colours is read, a slice
    whose range is asked for while it is read comes in full before that range, and a view zoomed on the copy stays as it is."""
    level = N // 4
    subprocess.run([str(LAMINA), "coarse", FINE, "--levels", str(level)], capture_output=True, check=True)
    env = {"LAMINA_GUI_CUBE_GB": "0.000001", "LAMINA_CUBE_EAGER_BYTES": "1000", "LAMINA_NO_PRELOAD": "1", "LAMINA_PREVIEW_LEVELS": str(level),
           "LAMINA_NO_PLANE_GATHER": "1", "LAMINA_NO_MMAP": "1", "LAMINA_NO_QUIET_WORK": "1", "LAMINA_NO_KEPT_RANGES": "1"}
    first = {"tab": 5}, {"set": {"range_mode": "slice", "field": "density", "axis": 0, "index": 3}}
    z = *first, {"scroll": {"widget": "axis", "to": [2], "every": 50}}, {"dump": True}
    steps_z = *first, {"set": {"axis": 2}}, {"scroll": {"widget": "index", "to": [4, 5, 6, 7], "every": 260}}
    slab = *first, {"set": {"thickness": 8}}, {"scroll": {"widget": "range_mode", "to": [0], "every": 50}}
    ranged = *first, {"set": {"thickness": 8}}, {"set": {"index": 12}, "no_wait": True}, {"sleep": 200, "no_wait": True}, {"scroll": {"widget": "range_mode", "to": [0], "every": 50}}
    near = *first, {"set": {"thickness": 8}}, {"zoom_view": 2.0}, {"set": {"index": 12}, "no_wait": True}, {"sleep": 300, "no_wait": True}, {"zoom_view": 1.0, "no_wait": True}, {"scroll": {"widget": "index", "to": []}}, {"dump": True}
    slow = lambda s: slow_reads(TMP, "snapdir_004/ps_output.a_den", N**3 * 4 / (s * 1e6)) if s else {}      # (the grid in s seconds)
    try:
        plain, late, *more = (steps(*st, env={**env, **slow(s)}) for st, s in ((z, 0), (z, 1.5), (steps_z, 0.3), (slab, 1.5), (ranged, 1.5), (near, 1.5)))
    finally:
        shutil.rmtree(Path(FINE).parent / f"coarse{level}", ignore_errors=True)
        Path(FINE + ".manifest.json").unlink(missing_ok=True)
    seen, stepped, kept, asked, close = ([x["scroll"] for x in d if "scroll" in x][0] for d in (late, *more))
    copy = [e for e in seen if e["previewing"]]
    assert copy and copy[0]["ms"] >= 150, seen
    ends = [[x for x in d if "map" in x][-1] for d in (plain, late)]
    assert ends[0]["title"] == ends[1]["title"] and ends[0]["map"] == ends[1]["map"], ends
    full = {e["title"] for e in stepped if not e["previewing"]}
    assert any(e["previewing"] for e in stepped) and len(full) >= 3, stepped
    assert kept[-1]["ms"] > 150 and not any(e["previewing"] for e in kept), kept
    whole = [e for e in asked if not e["previewing"]]
    assert asked[0]["previewing"] and len(whole) == 2 and whole[1]["ms"] - whole[0]["ms"] > 1000 and asked[-2:] == whole, asked
    view = more[-1][-1]["view"]
    assert close[0]["previewing"] and not close[-1]["previewing"] and np.allclose(view, [0.25, 0.25, 0.75, 0.75]), (close, view)
    return f"the coarse copy at {copy[0]['ms']} ms, the map at {seen[-1]['ms']} ms"


def t_ahead_reads():
    """What is read while the view rests: the whole cube's range of the fields computed from the velocity (a pass over that grid)
    for the output shown alone, and never for a slab, which would take one for every 16 of its planes."""
    passes = []
    for k in (1, 4):
        d = steps({"tab": 5}, {"set": {"field": "velocity", "axis": 0, "index": 3, "thickness": k}}, {"quiet": 60000})
        passes.append([m for x in d if "quiet_made" in x for m in x["quiet_made"] if m.startswith("map:range|")])
    assert passes[0] and all(FINE + "|" in m for m in passes[0]) and not passes[1], passes
    return f"{len(passes[0])} for a slice"


def t_copies():
    """Once a z-slice had to read a whole grid file: Make fast-read copies beside the z-slices of that output, a job of the
    queue once."""
    env = {"LAMINA_GUI_CUBE_GB": "0.000001", "LAMINA_NO_PRELOAD": "1", "LAMINA_NO_PLANE_GATHER": "1", "LAMINA_WHOLE_READ_BYTES": "10000"}
    d = steps({"queued": "paused"}, {"tab": 5, "dump": True}, {"set": {"axis": 2}, "dump": True}, {"set": {"axis": 0}, "dump": True}, {"set": {"axis": 2}, "dump": True},
              {"press": "copies", "dump": True}, {"press": "copies"}, {"queued": True}, {"select": COARSE, "dump": True}, {"select": FINE, "dump": True},
              env=env)
    said = [x["copies_button"] for x in d if "outputs" in x]
    q = [x["queue"] for x in d if "queue" in x][-1]
    assert said[0] is said[2] is None and said[1] == said[3] and said[4] == said[6] != said[3] and said[5] != said[4], said
    assert len(q) == 1 and q[0]["kind"] == "copies" and q[0]["spec"]["root"] == FINE, q
    words.say("a slow z-slice", [said[3], said[4], q[0]["title"]])


def t_range():
    """The Range menu: only the boxes that apply, fixed from what is on screen, a bad number red, each field's own."""
    d = steps({"tab": 5, "dump": True}, {"set": {"range_mode": "fixed"}, "dump": True}, {"set": {"vmin": "0.5", "vmax": "2"}, "dump": True},
              *({"set": {"vmin": lo, "vmax": hi}, "dump": True} for lo, hi in (("abc", "2"), ("0", "2"), ("3", "2"), ("0.5", ""))),
              {"set": {"vmax": "2"}}, {"set": {"field": "velocity"}, "dump": True}, {"set": {"component": "x"}, "dump": True},
              {"set": {"range_mode": "fixed", "vmin": "-3", "vmax": "5"}, "dump": True}, {"set": {"component": "norm"}, "dump": True},
              {"set": {"range_mode": "slice"}, "dump": True}, {"set": {"field": "density"}, "dump": True},
              {"press": "take_range", "dump": True}, {"set": {"field": "velocity", "component": "x"}, "dump": True})
    cube, first, typed, *bad, vel, x, x_fixed, norm, slice_, back, taken, x_back = d
    assert cube["range"] == {"mode": "cube", "min": "", "max": "", "numbers": False, "clip": True, "bad": []}, cube["range"]
    r = first["range"]
    np.testing.assert_allclose(np.log10([float(r["min"]), float(r["max"])]), [cube["map"]["lo"], cube["map"]["hi"]], atol=1e-5)
    assert (r["mode"], r["numbers"], r["clip"], r["bad"]) == ("fixed", True, False, []), r
    np.testing.assert_allclose([typed["map"]["lo"], typed["map"]["hi"]], np.log10([0.5, 2]), rtol=1e-12)
    assert [b["range"]["bad"] for b in bad] == [["min"], ["min"], ["max"], ["max"]], [b["range"] for b in bad]
    for b in bad:                                                 # (such a range is not used: the whole cube's)
        assert [b["map"][k] for k in ("lo", "hi", "cube_range")] == [cube["map"][k] for k in ("lo", "hi", "cube_range")], b["map"]
    assert vel["range"]["mode"] == x["range"]["mode"] == norm["range"]["mode"] == "cube", (vel["range"], x["range"])
    assert (x_fixed["map"]["lo"], x_fixed["map"]["hi"]) == (-3, 5) == (x_back["map"]["lo"], x_back["map"]["hi"]), x_fixed["map"]
    assert slice_["range"]["mode"] == "slice" and not slice_["map"]["cube_range"]
    assert back["range"]["mode"] == "fixed" and (back["map"]["lo"], back["map"]["hi"]) == (typed["map"]["lo"], typed["map"]["hi"])
    own = G[(4, "ps_output", "a_den")][N // 2].astype(float)
    own = np.log10(own[own > 0])
    np.testing.assert_allclose([taken["map"]["lo"], taken["map"]["hi"]], [own.min(), own.max()], rtol=1e-5)
    return "density 0.5 .. 2, velocity x -3 .. 5"


def t_state():
    d = steps({"tab": 5}, {"set": {"axis": 1, "index": 5, "thickness": 3, "contours": True, "range_mode": "fixed",
                                   "vmin": "0.5", "vmax": "2", "void_sigma": 2.5}}, {"state": True})
    st = d[-1]["state"]
    assert st["root"] == FINE and (st["axis"], st["index"], st["thickness"]) == (1, 5, 3), st
    assert st["contours"] is True and st["ranges"] == {"density": {"on": True, "min": "0.5", "max": "2"}}, st
    # a new session: the same output, slice, range and settings
    a = steps({"tab": 5}, {"restore": st, "dump": True})[-1]
    m = a["map"]
    assert a["restored"] and a["output"] == FINE, (a["restored"], a["output"])
    assert (m["axis"], m["index"], m["thickness"]) == (1, 5, 3) and m["contours"], m
    assert not m.get("cube_range") and m["log"], (m.get("cube_range"), m["log"])      # (a log map: log10 of the range)
    assert abs(m["lo"] - np.log10(0.5)) < 1e-12 and abs(m["hi"] - np.log10(2.0)) < 1e-12, (m["lo"], m["hi"])
    # a fixed range as an older version kept it
    old = dict({k: v for k, v in st.items() if k != "ranges"}, fixed=True, vmin="0.5", vmax="2")
    o = steps({"tab": 5}, {"restore": old, "dump": True})[-1]
    assert (o["map"]["lo"], o["map"]["hi"], o["range"]["mode"]) == (m["lo"], m["hi"], "fixed"), (o["map"], o["range"])
    # the Display page's settings, a comparison with its output, colours and log for each field; the field's own look otherwise
    st2 = steps({"tab": 5}, {"set": {"clip": 1.5, "smooth": 3.0, "smooth3d": True, "vectors": False, "range_mode": "slice", "cmap": "inferno"}},
                {"set": {"field": "velocity", "clip": 3.0}}, {"set": {"component": "norm", "vectors": True, "log": True}},
                {"set": {"component": "x", "cmap": "cividis"}},
                {"set": {"compare_mode": "ratio", "compare": COARSE}}, {"state": True})[-1]["state"]
    assert st2["looks"] == {"density": {"cmap": "inferno", "log": True, "clip": 1.5}, "velocity": {"cmap": "viridis", "log": True, "clip": 0.0},
                            "velocity|vectors": {"cmap": "viridis", "log": False, "clip": 3.0},
                            "velocity|component": {"cmap": "cividis", "log": False, "clip": 0.0}}, st2["looks"]
    r = steps({"tab": 5}, {"restore": st2, "dump": True}, {"state": True}, {"set": {"compare": ""}, "dump": True},
              {"set": {"component": "norm"}, "dump": True}, {"set": {"field": "density"}, "dump": True},
              {"set": {"field": "streams"}, "dump": True})
    assert r[1]["state"] == st2, {k: (v, r[1]["state"].get(k)) for k, v in st2.items() if r[1]["state"].get(k) != v}
    now = [x["map"] for x in r if "map" in x]
    assert now[0]["compared"] and [(x["field"], x["component"], x["cmap"], x["log"]) for x in now[1:]] == \
        [("velocity", "x", "cividis", False), ("velocity", "norm", "viridis", True), ("density", "value", "inferno", True),
         ("streams", "value", "viridis", False)], [(x["field"], x["component"], x["cmap"], x["log"]) for x in now]
    assert "arrows" in now[2] and now[3]["arrows"]["of"] == "velocity" and not any(x["cube_range"] for x in now), [x.keys() for x in now]
    # another output remembered: it is shown; one no longer listed: the settings kept for every output only
    b = steps({"tab": 5}, {"restore": dict(st, root=COARSE), "dump": True})[-1]
    assert b["restored"] and b["output"] == COARSE and b["map"]["axis"] == 1, (b["output"], b["map"]["axis"])
    c = steps({"tab": 5}, {"restore": dict(st, root=str(TMP / "gone")), "dump": True})[-1]
    assert not c["restored"] and c["output"] == FINE and c["map"]["contours"] and c["map"]["axis"] == 0, c["map"]
    # the critical points, the flow lines and the figure grid's rows: as they were, and nothing else changed on the way
    more = steps({"tab": 5}, {"set": {"crit": True, "crit_maxima": False, "crit_persist": 0.4, "crit_box": True, "crit_smooth": 1}},
                 {"set": {"flow_mode": "path", "flow_count": 9, "flow_colour": "speed"}}, {"set": {"field": "divergence"}},
                 {"set": {"crit_persist": 1.5}}, {"press": "grid_fill_z"},
                 {"set": {"grid_toggle": False, "grid_1_3": "velocity"}}, {"set": {"grid_1_4": "x"}},
                 {"state": True})[-1]["state"]
    assert (more["critical"]["persistence_ln"], more["critical"]["persistence_sigma"]) == (0.4, 1.5), more["critical"]
    assert more["critical"]["kinds"] == ["minima", "saddle1", "saddle2"] and more["flow"]["count"] == 9, more
    assert [(r["row"], r["field"], r["component"]) for r in more["grid_rows"]] == [(0, "divergence", "value"), (1, "velocity", "x")], more["grid_rows"]
    back = steps({"tab": 5}, {"restore": more, "dump": True}, {"state": True})
    assert back[-1]["state"] == more, {k: (v, back[-1]["state"].get(k)) for k, v in more.items() if v != back[-1]["state"].get(k)}
    assert back[0]["critical"]["ticked"] and back[0]["flow"]["mode"] == "path", (back[0]["critical"], back[0]["flow"]["mode"])
    # ... of another output: their options, neither drawn
    other = steps({"tab": 5}, {"restore": dict(more, root=str(TMP / "gone"))}, {"state": True})[-1]["state"]
    assert (other["critical"], other["flow"]) == (dict(more["critical"], on=False), dict(more["flow"], mode="")), other
    # with its disk away, nothing listed: what was kept stays kept, and comes back with the disk
    disk, off = TMP / "disk", TMP / "disk_away"
    shutil.rmtree(disk, ignore_errors=True)
    shutil.copytree(ROOT, disk)
    here = str(disk / Path(FINE).relative_to(ROOT))
    left = steps({"tab": 5}, {"select": here}, {"set": {"axis": 1, "index": 5, "thickness": 3, "contours": True, "void_sigma": 3.3}},
                 {"set": {"compare": str(disk / Path(COARSE).relative_to(ROOT))}}, {"state": True}, dirs=(), root=disk)[-1]["state"]
    assert (left["root"], left["index"], left["thickness"]) == (here, 5, 2) and left["compare"], left     # (3 cells, in the coarser run's)
    files = [str(f) for f in disk.rglob("ps_*") if f.is_file()]
    disk.rename(off)
    flag = TMP / "disk_flag"
    flag.touch()

    def mount():
        while flag.exists():
            time.sleep(0.02)
        off.rename(disk)
    t = threading.Thread(target=mount, daemon=True)
    t.start()
    d = steps({"tab": 5}, {"restore": left}, {"dump": True}, {"state": True}, {"remove": [str(flag)]}, {"sleep": 1500}, {"tab": 0}, {"tab": 5},
              {"dump": True}, {"state": True}, *([] if sys.platform == "win32" else [
                  {"set": {"view": "3d"}}, {"wait3d": True}, {"subtab": "display"}, {"remove": files}, {"rescan": True, "dump": True}]),
              dirs=(), root=disk)
    away, there, *gone = [x for x in d if "outputs" in x]
    for x in gone:                         # (3D gives way to the empty map: none of the four can be pressed then)
        assert (x["outputs"], x["line"]["view"], x["view3d"]["shown"], x["map"]) == (0, "map", False, None), (x["line"], x["map"])
        assert x["snapshot_menu"] == x["output_menu"] == [] and not x["can"]["save"], (x["snapshot_menu"], x["output_menu"], x["can"])
    assert away["outputs"] == 0 and away["map"] is None and there["outputs"] > 0, (away["outputs"], there["outputs"])
    assert there["output"] == here and there["map"]["index"] == 5 and there["map"]["compared"], (there["output"], there["map"])
    for x in (x["state"] for x in d if "state" in x):
        assert x == left, {k: (v, x.get(k)) for k, v in left.items() if v != x.get(k)}
    # the page beside the map is kept by its name in the program, whatever its title says; a title kept by an older version too
    assert st["page"] == "display", st["page"]
    pages = [x["state"]["page"] for x in steps({"tab": 5}, *(x for p in ("overlays", "3d", "Overlays", "3D", "Display", "none", "zoom")
                                                             for x in ({"restore": dict(st, page=p)}, {"state": True}))) if "state" in x]
    assert pages == ["overlays", "3d", "overlays", "3d", "display", "display", "zoom"], pages
    return f"{len(st)} settings"


def t_ahead():
    """Work done ahead (Luuk's choice of 16 Dec: preload, colour ranges, slices ahead): the output's other grid loaded
    while nothing else loads, the neighbouring planes of a grid map made while it is shown, the velocity derivatives'
    whole-cube colour ranges found in the background. Every map and colour range equals the one made without any of
    it (LAMINA_NO_PRELOAD / LAMINA_NO_GRID_AHEAD / LAMINA_NO_RANGE_AHEAD)."""
    st = ({"tab": 5}, {"set": {"field": "density", "axis": 2, "index": 3}}, {"sleep": 2500}, {"dump": True},
          {"set": {"index": 4}, "dump": True}, {"sleep": 600}, {"set": {"index": 5}, "dump": True},
          {"set": {"field": "divergence"}, "dump": True}, {"set": {"field": "velocity"}, "dump": True})
    env = {"LAMINA_CUBE_EAGER_BYTES": "10000"}
    on = [x for x in steps(*st, env=env) if "map" in x]
    off = [x for x in steps(*st, env={**env, "LAMINA_NO_PRELOAD": "1", "LAMINA_NO_GRID_AHEAD": "1",
                                       "LAMINA_NO_RANGE_AHEAD": "1"}) if "map" in x]
    assert len(on) == len(off) == 5, (len(on), len(off))
    for a, b in zip(on, off):
        assert (a["map"]["field"], a["map"]["index"]) == (b["map"]["field"], b["map"]["index"]), (a["map"], b["map"])
        np.testing.assert_array_equal(plane_of(a["map"]), plane_of(b["map"]))
        assert (a["map"]["lo"], a["map"]["hi"]) == (b["map"]["lo"], b["map"]["hi"]), (a["map"]["field"], a["map"], b["map"])
    # a slab and the arrows switched on over a plane made ahead: not the thin map kept without them
    # (the velocity as arrows and as its length)
    def played(component, *changes):
        st = [{"tab": 5}, {"set": {"field": "velocity", "axis": 2, "index": 3}}, {"set": {"component": component}}, {"sleep": 1500}, {"set": {"index": 4}}]
        for change in changes:
            st += [{"set": change, "dump": True}, {"sleep": 600}]
        return [[x["map"] for x in steps(*st, env={**env, **e}) if "map" in x] for e in ({}, {"LAMINA_NO_GRID_AHEAD": "1"})]

    for a, b in zip(*played("vectors", {"thickness": 5}, {"index": 5}, {"thickness": 1}, {"index": 6}, {"index": 7})):
        assert a == b and a["component"] == "vectors" and a["vectors"]["x"], [k for k in b if a.get(k) != b[k]]
    slabs = played("norm", {"thickness": 5}, {"index": 5}, {"thickness": 1}, {"vectors": True}, {"index": 6}, {"field": "density"}, {"index": 7})
    assert [m["thickness"] for m in slabs[1]] == [5, 5, 1, 1, 1, 1, 1], [m["thickness"] for m in slabs[1]]
    for a, b in zip(*slabs):
        np.testing.assert_array_equal(plane_of(a), plane_of(b))
        for k in ("index", "thickness", "lo", "hi", "arrows"):
            assert a.get(k) == b.get(k), (k, a.get(k), b.get(k))
    assert slabs[0][3].get("arrows") and slabs[0][6].get("arrows") and not slabs[0][2].get("arrows")
    # over the density of a grid that takes a long read the map does not wait for the velocity's planes
    late = steps({"tab": 5}, {"set": {"field": "density", "vectors": True, "axis": 2, "index": 7}, "dump": True},
                 env={"LAMINA_GUI_CUBE_GB": "0.00004", "LAMINA_NO_PRELOAD": "1", "LAMINA_PREVIEW_MIN_BYTES": "1", "LAMINA_NO_GRID_AHEAD": "1"})[-1]
    assert late["map"]["arrows"] == slabs[1][6]["arrows"] and late["arrows_late"] > 0, (late["arrows_late"], late["map"].get("arrows"))
    hits = on[2]["hires"]["ahead"]["hits"] + on[2]["kept_maps"]["hits"]
    assert hits >= 1, (on[2]["hires"]["ahead"], on[2]["kept_maps"])
    assert on[0]["preload"] or on[0]["full_load"] is None, on[0]["preload"]
    return f"5 maps, then slabs and arrows equal with and without; {hits} plane(s) shown from the ones made ahead"


def t_contour_switch():
    """contours switched on and off: the map made once (MapWorker's map_again), the same maps and lines as made afresh"""
    st = ({"tab": 5}, {"set": {"field": "density", "contours": True}, "dump": True},
          {"set": {"contours": False}, "dump": True}, {"set": {"contours": True}, "dump": True},
          {"set": {"index": 5}}, {"set": {"contours": False}, "dump": True},
          {"set": {"contours": True}, "dump": True})
    got = steps(*st)
    want = steps(*st, env={"LAMINA_NO_MAP_AGAIN": "1"})
    assert len(got) == len(want) == 5, (len(got), len(want))      # (the dumps)
    for g, w in zip(got, want):
        assert g["map"] == w["map"], [k for k in w["map"] if g["map"].get(k) != w["map"][k]]
    assert not got[1]["map"].get("contours") and not got[3]["map"].get("contours"), got[1]["map"].get("contours")
    assert all(got[k]["map"]["contours"]["lines"] > 0 for k in (0, 2, 4)), [got[k]["map"].get("contours") for k in (0, 2, 4)]
    assert got[0]["map"]["index"] != got[4]["map"]["index"], got[4]["map"]["index"]
    return f"{len(got)} maps equal"


def t_lines_follow():
    """contours on: the view zoomed by a turned wheel, moved on before its lines are traced, and more levels asked for:
    in the end the lines of the part shown, as traced afresh for it (no map made again on the way), the picture too"""
    on = ({"tab": 5}, {"set": {"field": "density", "contours": True}})
    turn = {"hold": {"zoom": 1.25, "count": 9, "every_ms": 7}}
    back = {"hold": {"zoom": 0.8, "count": 4, "every_ms": 25}}
    st = (*on, {**turn, "dump": True}, {"set": {"detail": 6}, "dump": True}, {"set": {"index": 3}}, {**back, "dump": True})
    got = steps(*st)
    want = steps(*st, env={"LAMINA_NO_MAP_AGAIN": "1", "LAMINA_NO_QUICK_LINES": "1", "LAMINA_NO_GRID_AHEAD": "1"})
    assert len(got) == len(want) == 3, (len(got), len(want))
    for g, w in zip(got, want):
        assert g["map"] == w["map"], [k for k in w["map"] if g["map"].get(k) != w["map"][k]]
        assert g["map"]["contours"]["lines"] > 0, g["map"]["contours"]
    v = [g["view"] for g in got]
    assert v[0] == v[1] and v[0][2] - v[0][0] < 0.6 < v[2][2] - v[2][0], v
    assert got[0]["map"]["contours"] != got[1]["map"]["contours"], got[1]["map"]["contours"]
    return f"{len(got)} maps and their lines equal"


def t_next_maps():
    """The maps one click away are made while the view rests (QuietWork) and those seen before are kept: every map and
    picture is the one made on demand without either (LAMINA_NO_QUIET_WORK, LAMINA_NO_KEPT_MAPS), and a grid written again
    meanwhile is read again."""
    moves = [{"axis": 0}, {"field": "streams"}, {"field": "density"}, {"smooth": 0.5}, {"contours": True}, {"index": 4},
             {"contours": False}, {"smooth": 0.0}, {"field": "velocity"}, {"component": "x"}, {"axis": 1}, {"index": 9},
             {"cmap": "magma"}, {"field": "divergence"}, {"field": "velocity"}, {"axis": 0}, {"field": "density"}]
    st = [{"tab": 5}, {"set": {"field": "density", "axis": 2, "index": 3}}, {"quiet": 20000}]
    for m in moves:
        st += [{"set": m, "dump": True}, {"quiet": 20000}]
    got, a = grabbed(st, {}, "next")
    want, b = grabbed(st, {**AFRESH, "LAMINA_NO_QUIET_WORK": "1", "LAMINA_NO_KEPT_MAPS": "1", "LAMINA_NO_GRID_AHEAD": "1",
                           "LAMINA_NO_RANGE_AHEAD": "1", "LAMINA_NO_PRELOAD": "1"}, "on_demand")
    assert len(got) == len(want) == len(moves), (len(got), len(want))
    for m, g, w in zip(moves, got, want):
        assert g["map"] == w["map"], (m, [k for k in w["map"] if g["map"].get(k) != w["map"][k]])
    diff = [st[i] for i, (x, y) in enumerate(zip(a, b)) if not same_picture(x, y)]
    assert not diff, f"pictures differ after steps {diff}"
    hits = [g["kept_maps"]["hits"] for g in got]
    ready = sum(y > x for x, y in zip([0, *hits], hits))
    assert ready >= len(moves) - 4 and want[-1]["kept_maps"] == {"maps": 0, "bytes": 0, "hits": 0}, (hits, want[-1]["kept_maps"])
    # a grid written again: neither its map nor its colours come from memory
    root = TMP / "next_maps"
    shutil.copytree(SNAP4.parent, root / "TNG50-3-Dark")
    den = root / "TNG50-3-Dark" / "snapdir_004" / "ps_output.a_den"
    old, seen = np.fromfile(den, np.float32), {}
    def rewrite():
        (old * 3 + 1).astype(np.float32).tofile(den)
    look = [{"tab": 5}, {"set": {"field": "density", "axis": 0, "index": 3}}, {"quiet": 20000}, {"set": {"field": "streams"}}, {"quiet": 20000}]
    marker = TMP / "next_maps_now.png"
    def later():
        while not marker.exists():
            time.sleep(0.05)
        rewrite()
    th = threading.Thread(target=later)
    th.start()
    seen = steps(*look, {"grab": str(marker)}, {"sleep": 1500}, {"set": {"field": "density"}, "dump": True}, dirs=(), root=root)[-1]["map"]
    th.join()
    np.testing.assert_allclose(plane_of(seen), (old * 3 + 1).astype(np.float32).reshape(N, N, N)[3].ravel(), rtol=1e-6)
    return f"{len(moves)} maps and {len(a)} pictures equal; {ready} of them ready before they were asked for; a grid written again is read again"


def t_compared_keys():
    """Every setting of a map counts in the keys its neighbours made ahead are kept under: those of a comparison are other
    maps than those of the map alone."""
    d = steps({"tab": 5}, {"set": {"field": "density", "axis": 2, "index": 3}}, {"quiet": 20000}, {"set": {"compare": COARSE}},
              {"quiet": 20000})
    before, both = (x["quiet_made"] for x in d if "quiet_made" in x)
    alone, compared = ({k for k in keys if re.match(r"map:(?!range\||copy\|)", k)} for keys in (before, both[len(before):]))
    assert alone and compared, (alone, compared)
    assert not alone & compared, sorted(alone & compared)
    return f"{len(alone)} maps ahead of the map alone, {len(compared)} of the comparison, no key of both"


def t_kept_shared():
    """The maps kept of one plane, a contour set for each part of it shown, hold that plane and its picture once."""
    n, folder = 1024, TMP / "kept_shared"
    grid(folder / "wide.a_den", n, dim=2, rng=np.random.default_rng(5))
    (folder / "wide.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 10, 0, 10], "dim": 2, "redshift": 0.5}))
    views = [{"zoom_view": z, "dump": True} for z in (2.0, 1.5, 1.5, 1.5, 1.5, 1.5)]
    d = steps({"tab": 5}, {"select": str(folder / "wide")}, {"set": {"contours": True, "detail": 3}, "dump": True}, *views,
              dirs=(folder,), env={"LAMINA_NO_QUIET_WORK": "1"})
    kept = [x["kept_maps"] for x in d if "kept_maps" in x]
    maps, held = kept[-1]["maps"] - kept[0]["maps"], kept[-1]["bytes"] - kept[0]["bytes"]
    assert maps >= 4, kept
    assert held / maps < 4 * n * n, kept               # (a plane of doubles and its picture: 11 bytes a cell)
    return f"{maps} more maps of a {n} x {n} plane take {held / maps / 1e6:.1f} MB each, the plane {8 * n * n / 1e6:.1f} MB"


AFRESH = {"LAMINA_NO_RECOLOUR": "1", "LAMINA_NO_MAP_AGAIN": "1", "LAMINA_NO_GRID_MEMO": "1", "LAMINA_NO_STROKE_THREAD": "1"}


def same_picture(x, y):
    """The same picture but for the edges of a label's letters, which Qt draws a little differently from run to run (a
    few pixels, by up to 32 of 255 levels)."""
    if x.shape != y.shape:
        return False
    d = np.abs(x - y).max(-1)
    return d.max() <= 64 and (d > 8).sum() <= 40


def grabbed(st, env, tag, dirs=(CUSTOM,)):
    """The steps run, a picture of the map's part of the window after each: (the dumps, the pictures)."""
    from PIL import Image
    out = TMP / f"grabs_{tag}"
    out.mkdir(exist_ok=True)
    all_steps = []
    for i, x in enumerate(st):
        all_steps += [x, {"grab": str(out / f"{i:02d}.png")}]
    dumps = [d for d in steps(*all_steps, env=env, dirs=dirs) if "outputs" in d]
    pics = [np.asarray(Image.open(out / f"{i:02d}.png").convert("RGB")).astype(int) for i in range(len(st))]
    # (not the left panel, nor the status line below: it tells what is loaded ahead)
    return dumps, [p[:-24, 470:] for p in pics]


def t_recoloured_ahead():
    """New colours, clip, scale and contour lines over a map whose neighbours were made ahead: those planes are drawn
    again from their values, and every map stepped to is the one made afresh."""
    st = [{"tab": 5}, {"set": {"field": "velocity", "axis": 0, "index": 5, "smooth": 1.0}}, {"sleep": 1500}]
    for change in ({"cmap": "magma"}, {"contours": True}, {"clip": 2.0}, {"log": True}, {"range_mode": "slice"},
                   {"detail": 6}):
        st += [{"set": change, "dump": True}, {"key": "Right", "dump": True}, {"sleep": 700}, {"key": "Left", "dump": True}]
    quiet = {"LAMINA_NO_PRELOAD": "1"}
    got, a = grabbed(st, quiet, "kept")
    want, b = grabbed(st, {**quiet, **AFRESH, "LAMINA_NO_GRID_AHEAD": "1"}, "afresh")
    assert len(got) == len(want) == 18, (len(got), len(want))
    for g, w in zip(got, want):
        assert g["map"] == w["map"], [k for k in w["map"] if g["map"].get(k) != w["map"][k]]
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if not same_picture(x, y)]
    assert not diff, f"pictures differ after steps {[st[i] for i in diff]}"
    redone = got[-1]["hires"]["ahead"]["redone"]
    assert redone > 0 and want[-1]["hires"]["ahead"]["redone"] == 0, (redone, want[-1]["hires"]["ahead"])
    return f"{len(got)} maps, {len(a)} pictures equal; {redone} planes made ahead drawn again"


def t_layers():
    """Hundreds of critical points and voids, dense flow lines, arrows and contour lines over a map larger than the screen
    shows: after each step (the view zoomed and back, a slice, an overlay off and on) the picture is the one painted on the
    window's thread."""
    n, rng, d = 96, np.random.default_rng(7), TMP / "layers"
    d.mkdir(exist_ok=True)
    k = np.fft.fftfreq(n)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    a = [np.fft.ifftn(np.fft.fftn(rng.standard_normal((n,) * 3)) * np.exp(-60 * k2)).real for _ in range(4)]
    np.exp(4 * a[0] / a[0].std() / 4).astype(np.float32).tofile(d / "ps_output.a_den")
    (200 * np.stack(a[1:], -1) / a[1].std()).astype(np.float32).tofile(d / "ps_output.a_vel")
    (d / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 50] * 3, "redshift": 0.5}))
    st = [{"tab": 5}, {"select": str(d / "ps_output")}, {"set": {"void_sigma": 0.8, "crit": True}}, {"zoom_view": 2.0},
          {"set": {"voids": True}}, {"zoom_view": 1.6}, {"set": {"flow_mode": "stream", "flow_count": 64}}, {"zoom_view": 0.4},
          {"key": "Right"}, {"set": {"vectors": True}}, {"zoom_view": 3.0}, {"set": {"crit": False}}, {"set": {"contours": True}},
          {"set": {"crit": True}}, {"zoom_view": 0.2, "dump": True}, {"window": [1130, 860]}, {"set": {"flow_mode": "off"}},
          {"set": {"field": "velocity"}}, {"zoom_view": 2.5}, {"key": "Left"}]
    quiet = {"LAMINA_NO_PRELOAD": "1", "LAMINA_NO_GRID_AHEAD": "1", "LAMINA_NO_OVERLAYS_AHEAD": "1"}
    dirs = (d,)
    got, a = grabbed(st, quiet, "layers", dirs)
    want, b = grabbed(st, {**quiet, "LAMINA_NO_STROKE_THREAD": "1"}, "painted", dirs)
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if not same_picture(x, y)]
    assert not diff, f"pictures differ after steps {[(i, st[i]) for i in diff]}"
    points = len(got[0]["critical"]["points"])
    assert points == len(want[0]["critical"]["points"]) > 160, points
    return f"{len(a)} pictures equal, with {points} critical points"


def t_grid_kept():
    """The figure grid keeps what its panels were made from: a change makes again only what depends on it, and every
    picture is the one with all the panels made afresh; its lines are stroked per panel, also for another window size."""
    st = [{"tab": 5}, {"set": {"field": "density", "contours": True, "grid_layout": "2x2"}}, {"press": "grid_fill_f"},
          {"set": {"grid_toggle": True}, "dump": True}]
    moves = [{"grid_range_panel": True}, {"cmap": "magma"}, {"contours": False}, {"contours": True}, {"index": 4},
             {"index": 5}, {"index": 4}, {"clip": 2.0}, {"smooth": 2.0}, {"grid_merge": True}, {"grid_merge": False},
             {"detail": 6}, {"grid_range_field": True}, {"smooth": 0.0}, {"view": "nested"}, {"cmap": "viridis"},
             {"view": "grid"}, {"grid_toggle": False}, {"grid_toggle": True}]
    st += [{"set": m, "dump": True} for m in moves] + [{"window": [1180, 900]}, {"key": "Right", "dump": True}]
    quiet = {"LAMINA_NO_PRELOAD": "1", "LAMINA_NO_GRID_AHEAD": "1"}
    got, a = grabbed(st, quiet, "grid_kept")
    want, b = grabbed(st, {**quiet, **AFRESH, "LAMINA_NO_QUICK_LINES": "1"}, "grid_afresh")
    assert len(got) == len(want) == len(moves) + 2, (len(got), len(want))
    traced, before = {}, {}
    for m, g, w in zip([{}, *moves, {}], got, want):
        g, w = g["grid"], w["grid"]
        k = json.dumps(m)
        traced[k], before[k] = g.pop("traced", None), w.pop("traced", None)
        assert g == w, (m, [q for q in w if g.get(q) != w[q]])
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if not same_picture(x, y)]
    assert not diff, f"pictures differ after steps {[st[i] for i in diff]}"
    for m in ({"cmap": "magma"}, {"contours": True}, {"grid_merge": False}, {"grid_toggle": True}):
        k = json.dumps(m)
        assert traced[k] == 0 and before[k] > 0, (m, traced[k], before[k])
    assert sum(filter(None, traced.values())) < sum(filter(None, before.values())) / 2, (traced, before)
    return f"{len(a)} pictures equal; lines followed in {sum(filter(None, traced.values()))} panels, afresh in " \
           f"{sum(filter(None, before.values()))}"


words.check("the tab opens on the latest run's density, its plane and its whole-cube colours", t_open, windows=None)
words.check("a z-slice that read a whole grid: Make fast-read copies, queued once", t_copies, windows=None)
check("a comparison on a slow disk: the coarse copies' difference first, in its own colours and scale", t_compare_preview)
check("a map whose disk turns out to be busy: its coarse copy after a moment, then the map as ever", t_late_preview)
check("what is read while the view rests: passes over the velocity for the output shown alone, none for a slab", t_ahead_reads)
check("the Range menu: only the boxes that apply, a number that is none red, a fixed range for each field", t_range)
check("Explore's state remembered across sessions (explore.py state / restore_state)", t_state)
check("the left panel: one width on every tab, dragged once for all, nothing cut off at its narrowest", t_left_panel)
check("arrow keys step slices and fields (not in a number field, not on another tab); the Explore menu's keys before it was opened", t_keys)
check("what the Explore menu's items can do now: the ends of the slices and fields, a zoomed map, 3D, a 2D run", t_can)
words.check("what does nothing is greyed with the reason, or its row hidden", t_greyed, windows=None)
words.check("the caustic class map: named classes in their own colours, cusps, swallowtails and umbilics apart", t_classes, windows=None)
words.check("every control of Explore's five pages and of the run panel's tabs", t_controls, required=True)
words.check("an overlay's options: only where they have an effect", t_overlay_rows, required=True)
words.check("smoothing in Mpc and a slab of 3 slices", t_smooth_slab, windows=None)
check("the slice's place in Mpc and its cell follow each other", t_place)
check("the thickness as thick in Mpc on another grid, as it was on the way back", t_thickness)
check('the Range "this zoom": the colours of the part of the map shown', t_zoom_range)
words.check("the whole cube's colour range of slab maps and of maps smoothed in 3D", t_slab_range, windows=None)
words.check("a map in its own colours first where the cube's range takes long to read", t_colours_first, windows=None)
words.check("a comparison with a coarser run on its cells (difference, log ratio)", t_compare, windows=None)
words.check("a comparison of a velocity derivative: the mean field on both sides, or each side's named", t_compare_derivatives, windows=None)
check("a run made again under the same name: Refresh finds its colour range, contour levels and flow lines again", t_files_changed)
words.check("a field of classes: one plane, not smoothed, no contour lines", t_class_fields, windows=None)
words.check("a box with unequal sides: positions and thickness by each axis's own side", t_unequal_sides, windows=None)
check("the velocity's arrows in a box with unequal sides", t_unequal_arrows)
check("the arrows' key over flow lines", t_arrow_key)
words.check("the velocity as a vector field: an arrow a block of cells, its length and colour the speed", t_vector_map, windows=None)
check("the colours, scale and clipping of shear and divergence; the clipping of each field apart", t_own_looks)
words.check("readout under the mouse, mass-weighted arrows, contour lines", t_readout_arrows_contours, windows=None)
check("contour lines switched on and off without making the map again: the same maps and lines", t_contour_switch)
check("contour lines follow a turned wheel and the number of levels: those of the part shown in the end", t_lines_follow)
words.check("a 2D run and the Runs tab's Explore button", t_2d_and_runs, windows=None)
check("Enter on a run in the Runs table: that run in Explore", t_enter)
words.check("a job that made grids: Explore lists them at once, what it shows stays; the green box leads to them, the red one stays",
            t_new_outputs, windows=None)
check("a job that makes outputs on screen again: the map, the comparison and the figure grid of the files as they are now", t_made_again, windows=None)
words.check("voids: lamina's catalogue drawn as grids.py draws it (ellipsoids, spheres, dashed), the depth filter "
            "(choice 28), a click chooses a void: its mark, its line, its centre, its close-up", t_voids, windows=None)
words.check("critical points: lamina critical's points drawn as explore_critical.py draws them, the persistence and box "
            "filters, the kinds' buttons, the readout names the point under the mouse", t_critical, windows=None)
check("critical points of the grid the map shows: the mean field or stream average of a divergence, the potential's own; "
      "the curvature in the map's unit", t_critical_grids)
check("the overlays' colours and markers: the same on the screen, in the app's figures and in the script's", t_overlay_look)
words.check("a voids or critical points search asks for the memory it takes, not for a kept result", t_overlay_memory, windows=None)
words.check("a search for voids or critical points: the time of the last ones like it, asked first when long", t_search_times, windows=None)
check("a failed search ahead is not started again until ticked", t_overlay_ahead)
check("critical points of the next smoothing found ahead; a value typed over starts no search of its own", t_next_searches)
words.check("flow lines: streamlines, path lines and streaklines as lamina explore flow makes them, "
            "coloured across the slice / by speed, faded along a path, gone when off", t_flow, windows=None)
check("the next slices' streamlines made ahead, the lines made last kept: the same lines", t_flow_next)
check("path lines to a snapshot past z = 0 come back in the next session", t_flow_future)
words.check("a saved map with flow lines: overlay words for the title, thinner lines", t_flow_save, windows=None)
words.check("flow lines: the colours and the two spreads of every kind, white for all, kept with the view", t_flow_looks, windows=None)
words.check("the Flow resolution menu: levels, sizes, lines at the level chosen", t_flow_resolution, windows=None)
words.check("particle paths: the slice's own particles by ID, = lamina explore flow; why not, without particle files", t_flow_particles, windows=None)
words.check("figure grid: across redshifts / fields / outputs, the same Mpc slice in every panel (choice 26), one range "
            "from all panels' values (choice 27), merged axes, the map's next field in its panels", t_grid, windows=None)
check("the figure grid while its planes are read: coarse copies first; the next slice made ahead", t_grid_first)
words.check("figure grid: the map's thickness and colour range in every panel", t_grid_map_settings, windows=None)
check("the nested zoom: a square drawn while the picture under the mouse is replaced", t_grid_nested_drag)
check("a map in its own colours for now (the smoothed cube was let go of) is not kept so", t_for_now)
check("the Grids tab's From Explore: the axis, position, thickness and window of the map shown, why it is grey", t_from_explore)
words.check("the four views over the picture: one shown, the map kept behind them, their pages, in a narrow window", t_views, windows=None)
words.check("a zoom's steps over the map: dragged, by the wheel, back and forth; Evaluate and the size on the Zoom page", t_steps, windows=None)
words.check("nested zoom: squares on whole cells as explore_grid.zoom_region, a drag, the map followed, Reset, the saved "
            "squares and lines, why squares are not evaluated", t_grid_nested, windows=None)
check("figure grid: the part of the slice the map was magnified to, in every panel; the steps over it; saved", t_grid_part)
check("figure grid: the map's next field, component, output and simulation in the panels that showed the last", t_grid_follow)
words.check("figure grid: each panel's colour bar, the value under the mouse, the Colour range row", t_grid_panels, windows=None)
words.check("what the figure grid and the nested zoom do not draw is greyed while they are shown", t_grid_greyed, windows=None)
check("each grid panel's own voids, clipped to its tile", t_grid_voids)
check("Explore opened: the output of last time as it was, in one map; one asked for meanwhile in its place", t_first_open)
check("a run trashed from outside leaves Explore's menus after the Runs tab's rescan", t_rescan_vanished,
      windows="the app holds the grid files open (mapped), and Windows deletes no open file: they cannot vanish under it")
check("fast-read copies made since the list was read serve the next z-slice", t_copies_made_since)
words.check("Open Output: any grid file or a folder, 'Opened files', remembered across sessions", t_open_output, windows=None)
words.check("the map's whole grid loaded in the background (mapped), a z-plane waiting for it, a component cube", t_full_load, windows=None)
words.check("a z-plane of a grid not in memory previewed from its coarse copy, then the full plane", t_grid_preview, windows=None)
check("a job's start lets go of Explore's caches and caps them; memory pressure trims them", t_job_memory)
check("as many maps are made ahead after a job short of memory as before it", t_ahead_after_short)
check("the caches together: a limit of the memory, the quickest to make again go first; low memory lets go of them", t_kept_limit)
check("whole-cube colour ranges kept between sessions, found again for a rewritten grid", t_kept_ranges)
check("preload, slices and colour ranges ahead: the same maps and ranges as without", t_ahead)
check("the maps one click away made while the view rests, those seen before kept: the same maps as on demand", t_next_maps)
check("the maps made ahead of a comparison are kept apart from those of the map alone", t_compared_keys)
check("the maps kept of one plane hold it once", t_kept_shared)
check("new colours, clip, scale or lines: the planes made ahead are drawn again, the same as made afresh", t_recoloured_ahead)
check("the figure grid remakes only what a change touches, the same pictures as made afresh", t_grid_kept)
check("lines, arrows, voids and critical points painted off the window's thread: the same pictures", t_layers)
check("after a job the output's grids are loaded ahead again (the same kept as before the job)", t_preload_after_job)
raise SystemExit(summary())
