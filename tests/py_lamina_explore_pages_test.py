"""The figure grid's pages (src/app/explore_preset_pages.cc, the difference panels of explore_grid_ui.cc, src/analysis/
twin_match.cc) and the names of the cosmic web's classes, on small runs made here:
  * a map of the fold or the NEXUS+ class: four named colours, the class under the mouse by its name, in both drawers;
  * Cosmic web definitions: the density and the classes there are, on the map's slice; each title's void share is numpy's;
    one key; 'none' puts the panels back; another field ends it; remembered; why an output cannot have it;
  * a page that was on is on in a new session;
  * either page chosen again after another layout: dressed again; its density in its own colours;
  * counts of streams have the map preset's colours and numbers;
  * Twins at equal growth: the twin is the output of the run from the same initial conditions with as much linear growth
    (integrated here); the ratio of the densities and what has folded in only one of the two are numpy's, also on grids of
    two sizes; one range for the two densities; its values under the mouse; a run from other initial conditions, or of
    unequal growth, is no twin.
Usage:  python3 tests/py_lamina_explore_pages_test.py      (exit 0 = pass; needs ./lamina-app)"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import plain_env
from _harness import REPO, Skip, app_layout, check, setup, summary

TMP = Path(setup("lamina_explore_pages_", paths=("python", "tests"), mpl_agg=True))
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N, NP, SIDE, H = 24, 12, 27.096, 0.6774         # cells, particles a side, box in Mpc/h, h
BOX = SIDE / H
OM, OL = 0.3089, 0.6911
SUFFIX = {"density": "a_den", "streams": "a_streams", "caustic_class": "causticClass", "fold_class": "a_foldClass", "nexus_class": "a_nexusClass"}
DATA = TMP / "data"
G = {}


# ------------------------------------------------------------------------------------------------- the runs
def growth(z, om=OM, ol=OL):
    """The linear growth of matter with a cosmological constant, or alone (no curvature), D -> a early."""
    a = 1 / (1 + z)
    x = (np.arange(200000) + 0.5) / 200000 * a
    e = lambda s: np.sqrt(om / s ** 3 + ol)  # noqa: E731
    return 2.5 * om * e(a) * np.sum(1 / (x * e(x)) ** 3) * a / 200000


def z_of_growth(d, om, ol):
    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if growth(mid, om, ol) > d else (lo, mid)
    return lo


def particles(path, z, ol, seed=1, move=0.0, order=None):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    q = (np.indices((NP,) * 3).reshape(3, -1).T + 0.5) * SIDE / NP
    x = q + 0.05 * np.random.default_rng(seed).standard_normal(q.shape) + move
    ids = np.arange(len(q), dtype=np.int64)
    order = ids if order is None else order
    with h5py.File(path, "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["Redshift"], h["HubbleParam"], h["Time"], h["Omega0"], h["OmegaLambda"] = SIDE, z, H, 1 / (1 + z), OM, ol
        if ol == 0:
            h["OmegaCurvature"] = 0.0
        h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, len(q), 0, 0, 0, 0], np.int64)
        f["PartType1/Coordinates"], f["PartType1/ParticleIDs"] = np.mod(x, SIDE)[order], ids[order]


def output(run, snap, z, ol, rng, names, n=N, prefix="ps_output"):
    d = DATA / run / f"snapdir_{snap:03d}"
    d.mkdir(parents=True, exist_ok=True)
    x = np.indices((n,) * 3) * 2 * np.pi / n
    g = {}
    for f in names:
        if f == "density":
            v = np.exp(np.sin(x[0]) + np.cos(2 * x[1]) * np.sin(x[2]) + 0.3 * rng.standard_normal((n,) * 3))
        elif f == "streams":
            v = rng.choice([1, 1, 1, 1.6, 3, 5], (n,) * 3)
        elif f == "caustic_class":                                       # flags: the bits of 0 to 3 collapsed axes
            v = 4.0 * 2.0 ** rng.choice(4, (n,) * 3, p=[0.7, 0.15, 0.1, 0.05]) + 64 * rng.integers(0, 2, (n,) * 3)
        else:
            v = rng.choice(4, (n,) * 3, p=[0.55, 0.25, 0.15, 0.05] if f == "fold_class" else [0.8, 0.1, 0.07, 0.03])
        g[f] = v.astype(np.float32)
        (d / f"{prefix}.{SUFFIX[f]}").write_bytes(g[f].tobytes())
    snapshot = DATA / run / "output" / f"snapshot_{snap:03d}.hdf5"
    if not snapshot.exists():
        particles(snapshot, z, ol)
    (d / f"{prefix}.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(snapshot), "box_mpc": [0, BOX] * 3, "mpc_unit": 1,
                                                       "redshift": z, "dim": 3, "periodic": True}))
    root = str(d / prefix)
    G[root] = g
    return root


def run(name, ol, seed=7, ics=1, **places):
    d = DATA / name
    particles(d / "ics" / "ics.hdf5", 63.0, ol, seed=ics, **places)
    (d / "twin.json").write_text(json.dumps({"made_by": "lamina twin", "box_mpc_h": SIDE, "seed": seed, "particles": NP, "zstart": 63, "inverted": False,
                                             "code": "pm", "cosmology": {"Omega_m": OM, "Omega_L": ol, "h": H, "sigma_8": 0.8159}, "redshifts": [0.0]}))


ALL = ("density", "streams", "caustic_class", "fold_class", "nexus_class")
Z_EQUAL = z_of_growth(growth(0.0), OM, 0.0)      # where matter alone has grown as much as Lambda's universe today
Z_FAR = z_of_growth(1.06 * growth(1.0), OM, 0.0)      # ... 6% more than at its z = 1


def build():
    rng = np.random.default_rng(3)
    order = rng.permutation(NP ** 3)
    run("Pair-Dark", OL)
    run("Pair-NoDE", 0.0, order=order)           # (the same particles, written in another order)
    run("Seed-NoDE", 0.0, ics=2)                 # (its twin.json says the same; its particles start elsewhere)
    roots = {"now": output("Pair-Dark", 1, 0.0, OL, rng, ALL), "early": output("Pair-Dark", 0, 1.0, OL, rng, ("density", "streams", "caustic_class")),
             "twin": output("Pair-NoDE", 1, Z_EQUAL, 0.0, rng, ("density", "streams")), "far": output("Pair-NoDE", 0, Z_FAR, 0.0, rng, ("density", "streams")),
             "curved": output("Pair-Dark", 1, 0.0, OL, rng, ("density", "streams", "fold_class", "nexus_class"), prefix="ps_curved"),
             "seed": output("Seed-NoDE", 0, Z_EQUAL + 0.0001, 0.0, rng, ("density", "streams")),
             "bare": output("Pair-Dark", 1, 0.0, OL, rng, ("density",), prefix="ps_bare")}
    return roots


R = build()


def steps(*st, env=None, tab=({"tab": 5},)):
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [*tab, *st]}))
    p = subprocess.run([str(APP), "--root", str(DATA), "--explore-steps", str(f)], capture_output=True, text=True, timeout=600,
                       env=plain_env(TMP, LAMINA_REPO=REPO, LAMINA_ANALYSIS_CACHE=TMP / "cache", **(env or {})))
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def dumps(x):
    return [e for e in x if "outputs" in e]


def draw(folder, name):
    """A saved figure by both of its drawers, as arrays."""
    from PIL import Image
    a, b = folder / f"{name}_app.png", folder / f"{name}_py.png"
    for args in ([str(APP), "--draw-figure"], [sys.executable, str(REPO / "python/plot/plot_explore_figure.py")]):
        p = subprocess.run([*args, str(folder), str(a if len(args) == 2 and args[1] == "--draw-figure" else b)], capture_output=True, text=True,
                           env={**plain_env(TMP), "QT_QPA_PLATFORM": "offscreen"})
        assert p.returncode == 0, p.stderr[-1500:]
    return [np.asarray(Image.open(p).convert("RGB")).astype(int) for p in (a, b)]


def saved(out):
    """Two saves: the figure as it is, and its panels alone (as many pixels of both drawers)."""
    (out / "bare").mkdir(parents=True)
    return ({"save_bundle": {"dir": str(out)}}, {"save_bundle": {"dir": str(out / "bare"), "options": {"margins": "none", "width": 480, "width_unit": "px"}}})


def alike(out, name):
    """Both drawers' pictures: the panels' in blocks of 8 pixels; of the whole figure, as much of every class's colour (maps and key)."""
    a, b = draw(out / "bare", name)
    h, w = (m // 8 * 8 for m in a.shape[:2])
    x, y = (p[:h, :w].reshape(h // 8, 8, w // 8, 8, 3).mean((1, 3)) for p in (a, b))
    assert a.shape == b.shape and np.abs(x - y).mean() < (6 if app_layout() else 12), (name, a.shape, b.shape, np.abs(x - y).mean())
    a, b = draw(out, name)
    assert max(abs(p - q) for p, q in zip(a.shape, b.shape)) <= 0.02 * max(a.shape), (name, a.shape, b.shape)
    for p in json.loads((out / "figure.json").read_text())["panels"]:
        for word, colour in (p or {}).get("classes") or []:
            one, other = ((np.abs(q - np.array(colour)).max(2) <= 2).sum() for q in (a, b))
            assert one > 100 and abs(one / other - 1) < 0.05, (name, word, colour, one, other)


def bundle(folder):
    f = json.loads((folder / "figure.json").read_text())
    return f, [None if p is None else np.load(folder / p["values"]).T for p in f["panels"]]


def collapsed(flags):
    m = flags.astype(int)
    return np.where(m & 32, 3, np.where(m & 16, 2, np.where(m & 8, 1, 0)))


# ------------------------------------------------------------------------------------------------- the classes
def t_names():
    """The fold and the NEXUS+ class on the map: in the four colours of the caustic class, named."""
    out = TMP / "names"
    fold, nexus = G[R["now"]]["fold_class"], G[R["now"]]["nexus_class"]
    x = steps({"select": R["now"]}, {"set": {"field": "caustic_class", "axis": 2, "index": 4}, "dump": True}, {"set": {"field": "fold_class"}, "dump": True},
              *saved(out), {"hover": [5, 7], "dump": True}, {"set": {"field": "nexus_class"}, "dump": True}, {"hover": [5, 7], "dump": True})
    caustic, a, at, b, bt = dumps(x)
    colours = {}
    for e, grid in ((caustic, collapsed(G[R["now"]]["caustic_class"])), (a, fold), (b, nexus)):
        m = e["map"]
        plane = grid[:, :, 4]
        assert (m["lo"], m["hi"], m["log"]) == (-0.5, 3.5, False), (m["field"], m["lo"], m["hi"], m["log"])
        rgb = np.array(m["rgb"]).reshape(N, N, 3)[::-1].transpose(1, 0, 2)
        for k in range(4):
            seen = {tuple(c) for c in rgb[plane == k]}
            assert len(seen) == 1 and colours.setdefault(k, seen) == seen, (m["field"], k, seen, colours[k])
        assert "cmap" in e["greyed"], e["greyed"]
    words = ["void", "wall", "filament", "halo"], ["void", "wall", "filament", "node"]
    for e, grid, name, w in ((at, fold, "fold class", words[0]), (bt, nexus, "NEXUS+ class", words[1])):
        want = f"{name}: {w[int(grid[5, N - 1 - 7, 4])]}"
        assert want in e["readout"], (want, e["readout"])
    f = json.loads((out / "figure.json").read_text())["panels"][0]
    assert [n for n, _ in f["classes"]] == words[0] and [tuple(c) for _, c in f["classes"]] == [next(iter(colours[k])) for k in range(4)], f["classes"]
    assert not {tuple(c) for _, c in f["classes"]} & set(WEB), f["classes"]                   # (those are the page's below)
    alike(out, "fold")
    return ", ".join(f"{n} {next(iter(colours[k]))}" for k, n in enumerate(words[1]))


# the page's own four colours (explore_view.cc): voids nearly white, walls light blue, filaments orange, nodes dark red
WEB = [(238, 241, 246), (143, 193, 227), (242, 165, 65), (140, 28, 43)]


def t_web():
    """Cosmic web definitions: four panels of the map's slice, their void shares, one key; and three without the caustic class."""
    from PIL import Image
    out, png = TMP / "web", TMP / "web.png"
    g = G[R["now"]]
    x = steps({"select": R["now"]}, {"set": {"field": "streams", "axis": 1, "index": 9, "grid_layout": "1x2"}},
              {"set": {"grid_toggle": True}, "dump": True}, {"set": {"grid_preset": "web_definitions"}, "dump": True}, {"grab": str(png)}, *saved(out),
              {"save_info": True}, {"hover": [300, 40]}, {"dump": True}, {"set": {"index": 13}, "dump": True}, {"state": 1},
              {"select": R["curved"]}, {"dump": True}, {"set": {"grid_preset": ""}, "dump": True})
    before, on, at, moved, three, after = dumps(x)
    p = on["grid"]["panels"]
    assert [q["field"] for q in p] == ["density", "caustic_class", "fold_class", "nexus_class"] and on["grid"]["layout"] == "2x2", p
    clipped = np.percentile(np.log10(g["density"]), (0.5, 99.5))                            # (else its densest cell makes the panel dark)
    assert np.allclose((p[0]["lo"], p[0]["hi"]), clipped, atol=0.03), (p[0], clipped)
    assert {q["index"] for q in p} == {9} and {q["index"] for q in moved["grid"]["panels"]} == {13}, p
    share = [100 * np.mean(v == 0) for v in (collapsed(g["caustic_class"]), g["fold_class"], g["nexus_class"])]
    want = ["Density ρ/ρ̄", *(f"{n}: {round(s)}% void" for n, s in zip(("Caustic class", "Fold class", "NEXUS+ class"), share))]
    assert on["grid"]["labels"] == want, (on["grid"]["labels"], want)
    assert [b is None for b in on["grid"]["bars"]] == [False, True, True, True] and on["grid"]["bar"] == [-0.5, 3.5, ""], (on["grid"]["bars"], on["grid"]["bar"])
    f, v = bundle(out)
    for a, name in zip(v, ("density", "caustic_class", "fold_class", "nexus_class")):
        true = g[name][:, 9, :]
        np.testing.assert_array_equal(a, collapsed(true) if name == "caustic_class" else true)
    assert [n for n, _ in f["panels"][1]["classes"]] == ["void", "wall", "filament", "node or halo"] and f["merged"], f["panels"][1]["classes"]
    assert all([tuple(c) for _, c in q["classes"]] == WEB for q in f["panels"][1:]), f["panels"][3]["classes"]
    seen = np.asarray(Image.open(png).convert("RGB")).reshape(-1, 3)
    seen = np.array([(seen == c).all(1).sum() for c in WEB])
    part = np.array([sum((a == c).sum() for a in v[1:]) for c in range(4)])
    assert (seen > 1000).all() and np.abs(seen / seen.sum() - part / part.sum()).max() < 0.1, (seen, part)           # on the window
    assert f["title"].startswith("Pair-Dark · z = 0.00"), f["title"]
    alike(out, "web")
    stem = next(e["stem"] for e in x if "stem" in e)
    assert "cosmic-web-definitions" in stem and "Pair-Dark" in stem, stem
    # the caustic class's panel under the mouse
    tile, gap = on["grid"]["size"][2:]
    i, j = (300 - tile - gap) * N // tile, N - 1 - 40 * N // tile
    k = collapsed(g["caustic_class"][:, 9, :])[i, j]
    assert f"axes collapsed: {k}" in at["readout"], (k, at["readout"])
    # an output without the caustic class: three panels; 'none': the panels and the field there were, gone along to this output
    assert [q["field"] for q in three["grid"]["panels"]] == ["density", "fold_class", "nexus_class"] and three["grid"]["layout"] == "1x3", three["grid"]["layout"]
    assert three["presets"]["on"] == "web_definitions" and after["presets"]["on"] is None, (three["presets"]["on"], after["presets"]["on"])
    assert after["grid"]["layout"] == "1x2" and [r[3:] for r in after["grid"]["rows"]] == [[*r[3:5], R["curved"]] for r in before["grid"]["rows"]], after["grid"]["rows"]
    return "; ".join(want[1:]) + f" (numpy {', '.join(f'{s:.2f}' for s in share)})"


def t_web_state():
    """The page is remembered, another field or row ends it, and an output with fewer than two classes says what it needs."""
    x = steps({"select": R["now"]}, {"set": {"field": "density", "grid_preset": "web_definitions"}}, {"state": 1}, {"set": {"field": "streams"}, "dump": True},
              {"set": {"grid_preset": "web_definitions"}}, {"set": {"grid_1_3": "streams"}, "dump": True}, {"select": R["early"], "dump": True}, {"select": R["bare"], "dump": True})
    field, row, early, bare = dumps(x)
    assert field["presets"]["on"] is None and row["presets"]["on"] is None, (field["presets"]["on"], row["presets"]["on"])
    says = [next(t for i, t, ok in e["presets"]["grid"] if i == "web_definitions" and not ok) for e in (early, bare)]
    assert says == ["Cosmic web definitions (needs the fold or NEXUS+ class)", "Cosmic web definitions (needs the fold and NEXUS+ classes)"], says
    state = next(e["state"] for e in x if "state" in e)
    y = steps({"select": R["now"]}, {"restore": state, "dump": True}, {"set": {"grid_toggle": True}, "dump": True}, {"set": {"grid_preset": ""}, "dump": True})
    _, back, none = dumps(y)
    assert back["presets"]["on"] == "web_definitions" and "% void" in back["grid"]["labels"][1], (back["presets"]["on"], back["grid"].get("labels"))
    assert none["presets"]["on"] is None, none["presets"]["on"]


def t_new_session():
    """A page that was on is on in a new session, which shows its output before the others are listed: a twin is among those."""
    for page in ("equal_growth", "web_definitions"):
        *_, was, st = steps({"select": R["now"]}, {"set": {"field": "density", "grid_preset": page}, "dump": True}, {"state": 1})
        first, now, again = steps({"restore": st["state"], "dump": True}, {"set": {"grid_toggle": True}, "dump": True}, {"state": 1}, tab=())
        assert was["presets"]["on"] == now["presets"]["on"] == page and first["restored"], (page, now["presets"]["on"])
        assert now["presets"] == was["presets"], (now["presets"], was["presets"])
        for k in ("panels", "labels", "title", "layout"):
            assert now["grid"][k] == was["grid"][k], (page, k, now["grid"][k], was["grid"][k])
        assert again["state"]["preset"] == st["state"]["preset"], (again["state"]["preset"], st["state"]["preset"])


def t_again():
    """A page chosen again after its layout was changed: its panels, the same as before, are dressed again; both density pages in the
    density preset's colours whatever the map had, which 'none' puts back."""
    look = {"cmap": "viridis", "log": False, "clip": 0.0}
    x = steps({"select": R["now"]}, {"set": look}, *(s for page in ("web_definitions", "equal_growth") for s in (
        {"set": {"grid_preset": page}, "dump": True}, {"set": {"grid_layout": "1x2"}, "dump": True}, {"set": {"grid_preset": page}, "dump": True})),
        {"set": {"grid_preset": ""}, "dump": True})
    *pages, none = dumps(x)
    for name, (first, changed, again) in zip(("web_definitions", "equal_growth"), (pages[:3], pages[3:])):
        assert changed["presets"]["on"] is None and again["presets"]["on"] == first["presets"]["on"] == name, (name, again["presets"]["on"])
        assert again["grid"]["labels"] == first["grid"]["labels"] and again["grid"]["title"] == first["grid"]["title"], (name, again["grid"]["labels"])
        assert again["grid"]["panels"] == first["grid"]["panels"], (name, again["grid"]["panels"])
        p, cells = first["grid"]["panels"][0], np.log10(G[R["now"]]["density"])
        want = np.quantile(cells, [0.005, 0.995])
        assert p["log"] and max(abs(p["lo"] - want[0]), abs(p["hi"] - want[1])) < 0.05, (name, p, want)
    m, cells = none["map"], G[R["now"]]["density"]
    assert not m["log"] and m["lo"] == cells.min() and m["hi"] == cells.max(), (m["log"], m["lo"], m["hi"])


def t_stream_bars():
    """Counts of streams in the figure grid: the flat colours and the numbers of the map preset 'Density and streams', on screen and saved."""
    out = TMP / "streams"
    (out / "map").mkdir(parents=True)
    x = steps({"select": R["now"]}, {"set": {"grid_preset": "equal_growth"}, "dump": True}, {"save_bundle": {"dir": str(out)}}, {"set": {"grid_preset": ""}},
              {"set": {"view": "map"}}, {"set": {"map_preset": "density_streams"}}, {"save_bundle": {"dir": str(out / "map")}})
    on, = dumps(x)
    numbers = ["1", "3", "5", "7", "9", "≥ 11"]
    assert [on["grid"]["bar_ticks"][i] for i in (3, 4)] == [numbers] * 2, on["grid"]["bar_ticks"]
    f, m = (json.loads((d / "figure.json").read_text())["panels"] for d in (out, out / "map"))
    assert m[0]["cmap"] == f[3]["cmap"] == f[4]["cmap"] == "streams", (m[0]["cmap"], f[3]["cmap"])
    assert m[0]["bar_ticks"] == f[3]["bar_ticks"] == f[4]["bar_ticks"] and [t for _, t in m[0]["bar_ticks"]] == numbers, (m[0]["bar_ticks"], f[3]["bar_ticks"])
    assert [(p["lo"], p["hi"]) for p in (m[0], f[3], f[4])] == [(0, 12)] * 3, [(p["lo"], p["hi"]) for p in (m[0], f[3], f[4])]


# ------------------------------------------------------------------------------------------------- the twins
def t_twins():
    """Twins at equal growth: which output it finds, and the two difference panels."""
    from scipy.ndimage import gaussian_filter
    out = TMP / "twins"
    x = steps({"select": R["now"]}, {"set": {"axis": 0, "index": 5, "grid_preset": "equal_growth"}, "dump": True}, *saved(out),
              {"save_info": True}, {"hover": [2 * 264 + 100, 60], "dump": True}, {"hover": [2 * 264 + 100, 264 + 60], "dump": True})
    on, ratio_at, fold_at = dumps(x)
    assert on["presets"]["on"] == "equal_growth", on["presets"]["grid"]
    p = on["grid"]["panels"]
    assert [q["root"] for q in p] == [R["now"], R["twin"], R["twin"]] * 2 and [q.get("versus") for q in p] == [None, None, R["now"]] * 2, p
    a, b = G[R["now"]], G[R["twin"]]
    f, v = bundle(out)
    smooth = [gaussian_filter(g["density"][5].astype(float), 1.0, mode="wrap") for g in (a, b)]        # (a cell is more than 0.25 Mpc)
    ratio = np.log10(smooth[1] / smooth[0])
    np.testing.assert_allclose(v[2], ratio, rtol=0, atol=1e-12)
    assert on["grid"]["labels"][2] == f"Pair-NoDE / Pair-Dark\ndensity ρ/ρ̄ · smoothed {BOX / N:.2g} Mpc", on["grid"]["labels"]
    one, other = a["streams"][5] >= 2, b["streams"][5] >= 2
    folded = np.where(one & other, 1, np.where(one, 2, np.where(other, 3, 0)))
    np.testing.assert_array_equal(v[5], folded)
    assert [n for n, _ in f["panels"][5]["classes"]] == ["neither", "both", "Pair-Dark only", "Pair-NoDE only"], f["panels"][5]["classes"]
    assert abs(p[2]["hi"] - np.log10(2)) < 1e-12 and p[2]["lo"] == -p[2]["hi"], (p[2]["lo"], p[2]["hi"])
    ends = np.percentile(np.log10([a["density"], b["density"]]), (0.5, 99.5), axis=(1, 2, 3))
    assert np.allclose((p[0]["lo"], p[0]["hi"]), (ends[0].min(), ends[1].max()), atol=0.03), (p[0], ends)
    assert (p[0]["lo"], p[0]["hi"]) == (p[1]["lo"], p[1]["hi"]) and (p[3]["lo"], p[3]["hi"]) == (p[4]["lo"], p[4]["hi"]) == (0, 12), p[:2]
    bars = [(q["quantity"], q["bar_label_merged"]) for q in f["panels"]]
    assert bars[2][1] == "log₁₀ density ρ/ρ̄\nPair-NoDE / Pair-Dark" and len({q for q, _ in bars}) == 4 and f["title"].startswith("Linear growth equal within 0.1% · x = "), (bars, f["title"])
    alike(out, "twins")
    stem = next(e["stem"] for e in x if "stem" in e)
    assert "twins-at-equal-growth" in stem and "Pair-Dark" in stem, stem
    # under the mouse
    tile, gap = on["grid"]["size"][2:]
    assert gap == 0 and tile == 264, (tile, gap)
    i, j = 100 * N // tile, N - 1 - 60 * N // tile
    said = float(re.search(r"Pair-NoDE / Pair-Dark = ([-+.\de]+)", ratio_at["readout"])[1])
    assert abs(said / 10 ** ratio[i, j] - 1) < 1e-3, (said, 10 ** ratio[i, j])
    assert "folded in " + ["neither", "both", "Pair-Dark only", "Pair-NoDE only"][folded[i, j]] in fold_at["readout"], (folded[i, j], fold_at["readout"])
    d = growth(Z_EQUAL, OM, 0.0) / growth(0.0) - 1
    return f"z = 0 and z = {Z_EQUAL:.4f}, growth {100 * d:+.3f}%"


def t_no_twin():
    """The menu says why there is none: unequal growth, no run from the same start; and a page on follows to an output with one."""
    x = steps({"select": R["early"], "dump": True}, {"select": R["seed"], "dump": True}, {"select": R["twin"], "dump": True},
              {"set": {"grid_preset": "equal_growth"}, "dump": True}, {"select": R["now"], "dump": True}, {"select": R["early"], "dump": True},
              {"select": R["bare"], "dump": True})
    early, seed, _, twin, now, gone, bare = dumps(x)
    say = lambda e: next(t for i, t, _ in e["presets"]["grid"] if i == "equal_growth")  # noqa: E731
    assert say(early) == "Twins at equal growth (the nearest twin's growth is 6% off)", say(early)
    assert say(seed) == "Twins at equal growth (needs a twin at equal growth)", say(seed)
    assert say(bare) == "Twins at equal growth (needs PS-DTFE's streams)", say(bare)
    assert [q["root"] for q in twin["grid"]["panels"][:2]] == [R["twin"], R["now"]], twin["grid"]["panels"][:2]
    assert now["presets"]["on"] == "equal_growth" and [q["root"] for q in now["grid"]["panels"][:2]] == [R["now"], R["twin"]], now["grid"]["panels"][:2]
    assert gone["presets"]["on"] is None, gone["presets"]["on"]


def t_twin_comes():
    """A twin written while the app is open: the menu has the page once the outputs are looked for again."""
    aside, there = TMP / "aside", Path(R["twin"])
    aside.mkdir()
    files = [(aside / f.name, f) for f in sorted(there.parent.glob(there.name + ".*"))]
    for a, f in files:
        f.rename(a)
    try:
        x = steps({"select": R["now"], "dump": True}, {"copy": [[str(a), str(f)] for a, f in files]}, {"refresh": True, "dump": True},
                  {"set": {"grid_preset": "equal_growth"}, "dump": True})
    finally:
        for a, f in files:
            a.replace(f)
    before, after, on = dumps(x)
    say = lambda e: next(q[1:] for q in e["presets"]["grid"] if q[0] == "equal_growth")  # noqa: E731
    assert say(before)[0] != "Twins at equal growth" and not say(before)[1], say(before)
    assert after["output"] == R["now"] and after["outputs"] == before["outputs"] + 1, (after["output"], before["outputs"], after["outputs"])
    assert say(after) == ["Twins at equal growth", True], say(after)
    assert [q["root"] for q in on["grid"]["panels"][:2]] == [R["now"], R["twin"]], on["grid"]["panels"][:2]


def t_sizes():
    """A twin on a grid of twice the cells: compared on the coarser one's, each the mean of eight; smoothed more than the ratio's by
    hand: that, and no word of it in the label."""
    from scipy.ndimage import gaussian_filter
    out = TMP / "sizes"
    (out / "more").mkdir(parents=True)
    rng = np.random.default_rng(8)
    run("Fine-Dark", OL, seed=9, ics=5)
    run("Fine-NoDE", 0.0, seed=9, ics=5)
    a, b = output("Fine-Dark", 0, 0.0, OL, rng, ("density", "streams")), output("Fine-NoDE", 0, Z_EQUAL, 0.0, rng, ("density", "streams"), n=2 * N)
    x = steps({"select": a}, {"set": {"axis": 2, "index": 6, "grid_preset": "equal_growth"}, "dump": True}, {"save_bundle": {"dir": str(out)}},
              {"set": {"smooth": 3.0}, "dump": True}, {"save_bundle": {"dir": str(out / "more")}})
    p = dumps(x)[0]["grid"]["panels"]
    assert [(q["root"], q["n"]) for q in p[:3]] == [(a, N), (b, 2 * N), (b, N)], p[:3]
    mean = G[b]["density"].astype(float).reshape(N, 2, N, 2, N, 2).mean((1, 3, 5))[:, :, 6]
    for d, cells in ((out, 1.0), (out / "more", 3.0 * N / BOX)):
        one, other = (gaussian_filter(g.astype(float), cells, mode="wrap") for g in (G[a]["density"][:, :, 6], mean))
        np.testing.assert_allclose(bundle(d)[1][2], np.log10(other / one), rtol=0, atol=1e-6)
    said = [e["grid"]["labels"][2].split("\n")[1] for e in dumps(x)]
    assert said == [f"density ρ/ρ̄ · smoothed {BOX / N:.2g} Mpc", "density ρ/ρ̄"], said


if __name__ == "__main__":
    for t in (t_names, t_web, t_web_state, t_new_session, t_again, t_stream_bars, t_twins, t_no_twin, t_twin_comes, t_sizes):
        check(t.__name__, t)
    raise SystemExit(summary())
