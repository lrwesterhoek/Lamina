"""Two fields in one map (src/app/explore_tab.cc "Brightness from density") and the flow in a void's own frame, with the
three presets made of them (src/app/explore_preset_maps.cc), on a small box made here whose voids and stream counts are known:
  * the brightness is numpy's from the density grid (the slice, a slab, each axis, with the smoothing of the map), the colours
    the field's own through its colour map; the pixels on screen and of both saved pictures are their product;
  * Density and streams: each count its own flat colour, the bar's words on the bands; Expanding and collapsing: red where the
    velocity spreads, blue where it closes;
  * Flow in a void: the motion taken off is the mean velocity of the cells within half the void's radius (numpy's, over the
    box's faces too), also read off a large grid in place; the lines follow the velocity less that motion; so do the arrows; the
    window is four radii wide and the circle is the void's; another void clicked and another axis are followed;
  * 'none' puts everything back; the tick, the frame and the preset are remembered; the tick is not there for the density,
    in 2D or without a density, and greyed in a comparison; the presets a run cannot have are greyed with why.
Usage:  python3 tests/py_lamina_explore_two_fields_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_two_fields_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N, BOX = 48, 60.0
CELL = BOX / N
ROOT, BARE, FLAT, FINE = [TMP / k / "ps_output" for k in ("run", "bare", "flat", "fine")]
VOIDS = np.array([[15.0, 14.0, 20.0, 9.0], [44.0, 40.0, 41.0, 8.0], [14.0, 45.0, 47.0, 7.0], [45.0, 12.0, 57.0, 6.5]])
BULK = np.array([260.0, -180.0, 90.0])
FLOOR, SIGNED, POWER = 0.12, 0.3, 0.8             # (explore_view.h kLightFloor, kLightFloorSigned, kLightPower)
G = {}


def build():
    """Four round voids of 0.05 of the mean that matter flows out of, one across a face, each with a motion of its own; the
    whole box moves; streams of the odd counts 1 to 15 in slabs, and means between them."""
    rng = np.random.default_rng(1)
    c = (np.indices((N, N, N)) + 0.5) * CELL
    rho, vel = np.full((N, N, N), 1.3), np.zeros((N, N, N, 3))
    for k, (x, y, z, r) in enumerate(VOIDS):
        d = np.stack([(c[a] - p + BOX / 2) % BOX - BOX / 2 for a, p in enumerate((x, y, z))], -1)
        far = np.sqrt((d ** 2).sum(-1))
        rho = np.minimum(rho, 0.05 + 1.25 / (1 + np.exp(-(far - r) / 0.7)))
        vel += (30.0 * d + np.roll([80.0, -50.0, 20.0], k)) * np.exp(-0.5 * (far / r) ** 4)[..., None]
    rho *= np.exp(0.15 * rng.standard_normal(rho.shape))
    count = 1 + 2 * ((np.indices((N, N, N))[1] // 3) % 8)
    count = count + np.where(rng.random((N, N, N)) < 0.2, rng.random((N, N, N)) * 1.9, 0.0)
    G.update(den=rho.astype(np.float32), vel=(vel + BULK).astype(np.float32), streams=count.astype(np.float32))
    for root, grids in ((ROOT, ("den", "vel", "streams")), (BARE, ("den",)), (FINE, ("den", "streams"))):
        root.parent.mkdir(parents=True)
        for g in grids:
            root.with_name(f"ps_output.a_{g}").write_bytes(G[g].tobytes())
        root.with_name("ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 3, "redshift": 0.0}))
    FLAT.parent.mkdir()
    for g in ("den", "vel"):
        a = G[g][:, :, 0]
        FLAT.with_name(f"ps_output.a_{g}").write_bytes((a if g == "den" else a[..., :2]).astype(np.float32).tobytes())
    FLAT.with_name("ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 2, "redshift": 0.0}))


build()


def app(*st, home="cache", root=ROOT):
    if not APP.exists() or not LAMINA.exists():
        raise Skip("./lamina and ./lamina-app are not built")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(root)}, *st]}))
    args = [str(APP), "--root", str(TMP / "data")]
    for d in (ROOT, BARE, FLAT, FINE):
        args += ["--dir", str(d.parent)]
    (TMP / "data").mkdir(exist_ok=True)
    p = subprocess.run([*args, "--explore-steps", str(f)], capture_output=True, text=True, timeout=600,
                       env=plain_env(TMP, LAMINA_REPO=REPO, LAMINA_ANALYSIS_CACHE=TMP / home))
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)[1:]


def dumps(out):
    return [s for s in out if "map" in s]


def bundle(name):
    d = TMP / "bundles" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def read(d):
    fig = json.loads((d / "figure.json").read_text())
    p = fig["panels"][0]
    return fig, p, np.load(d / p["values"]).astype(float), np.load(d / p["light"]) if p.get("light") else None


def lightness(rho, lo, hi, floor=FLOOR):
    t = np.clip((np.log10(np.maximum(rho, 1e-30)) - lo) / (hi - lo), 0, 1)
    return floor + (1 - floor) * t ** POWER


def bright(rgb):
    """A colour at full brightness: its hue and saturation, the largest of its three at 255."""
    rgb = np.asarray(rgb, float)
    return np.round(rgb * 255 / np.maximum(rgb.max(-1, keepdims=True), 1))


def smooth2d(a, sigma):
    """A periodic plane smoothed with a Gaussian of 'sigma' cells, in Fourier space."""
    k = 2 * np.pi * np.fft.fftfreq(a.shape[0])
    g = np.exp(-0.5 * sigma ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    return np.fft.ifft2(np.fft.fft2(a) * g).real


def screen(m):
    return np.array(m["rgb"], np.uint8).reshape(m["h"], m["w"], 3)


def png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


def drawn(folder, name, fmt="png"):
    """The bundle drawn by the app and by the Python script."""
    out = []
    for who, cmd in (("app", [str(APP), "--draw-figure"]), ("py", [sys.executable, str(REPO / "python/plot/plot_explore_figure.py")])):
        f = TMP / f"{name}-{who}.{fmt}"
        p = subprocess.run([*cmd, str(folder), str(f)], capture_output=True, text=True, env=plain_env(TMP, LAMINA_REPO=REPO), timeout=300)
        assert p.returncode == 0 and f.exists(), p.stderr[-1500:] + p.stdout[-500:]
        out.append(f)
    return out


# ------------------------------------------------------------------------------------------------- the brightness
def t_light():
    """Its values, for a slice, a slab along each axis and a smoothed map, are numpy's of the density grid's same cells."""
    cases = [("one", {"axis": 0, "index": 17, "thickness": 1}), ("slab", {"axis": 1, "index": 30, "thickness": 4}), ("z", {"axis": 2, "index": 5, "thickness": 1})]
    st = [{"set": {"field": "streams", "light": True}}]
    for name, s in cases:
        st += [{"set": s}, {"save_bundle": {"dir": str(bundle(name))}}, {"dump": True}]
    st += [{"set": {"smooth": 2 * CELL}}, {"save_bundle": {"dir": str(bundle("smooth"))}}, {"dump": True}]
    worst = 0.0
    out = dumps(app(*st))
    for (name, s), d in zip([*cases, ("smooth", cases[-1][1])], out):
        _, p, values, light = read(bundle(name))
        a, i, n = s["axis"], s["index"], s["thickness"]
        lo_cell = i - n // 2 if n > 1 else i
        cells = [(lo_cell + k) % N for k in range(n)]
        if n > 1:                                  # the slab the app took: the one its own values are the mean of
            takes = [[(i - j + k) % N for k in range(n)] for j in range(n)]
            cells = min(takes, key=lambda t: np.abs(np.take(G["streams"], t, a).mean(a).T - values).max())
        take = [np.take(G[g].astype(float), cells, a).mean(a) for g in ("streams", "den")]
        if name == "smooth":
            take = [smooth2d(x, 2.0) for x in take]
        assert np.abs(values - take[0].T).max() < (2e-3 if name == "smooth" else 1e-5), (name, np.abs(values - take[0].T).max())
        lo, hi = d["light"]["lo"], d["light"]["hi"]
        off = np.abs(light - lightness(take[1].T, lo, hi)).max()
        assert light.shape == values.shape and light.dtype == np.float64 and off < (2e-3 if name == "smooth" else 1e-6), (name, off)
        assert p["light_bar"]["label"] == "density ρ/ρ̄" and FLOOR <= light.min() and light.max() <= 1
        worst = max(worst, off)
    whole = np.percentile(np.log10(G["den"]), [1, 99])
    got = [out[0]["light"][k] for k in ("lo", "hi")]
    assert np.abs(whole - got).max() < 0.02, (whole, got)
    assert out[0]["light"] == out[2]["light"], "the range is the whole cube's, one for every slice"
    return f"off by {worst:.1e} at most; dark to light over log10 {got[0]:.3f} to {got[1]:.3f} (numpy's 1 and 99 %: {whole[0]:.3f}, {whole[1]:.3f})"


def t_hires():
    """A slice evaluated at points: the brightness is its own density's, over the same range as on the grid."""
    n, slices = 60, 4
    rng = np.random.default_rng(3)
    d = FINE.parent / "pointeval_stack_z"
    d.mkdir()
    rho, count = np.exp(rng.normal(scale=1.5, size=(slices, n, n))).astype("<f4"), rng.integers(1, 12, size=(slices, n, n)).astype("<u2")
    rho.tofile(d / "density.f32")
    count.tofile(d / "streams.u16")
    np.ones(slices, np.uint8).tofile(d / "done.u8")
    side = {"format": "lamina-pointstack-1", "axis": "z", "u_axis": "x", "v_axis": "y", "u0": 0.0, "u1": BOX, "v0": 0.0, "v1": BOX,
            "w0": 0.0, "w1": BOX, "nu": n, "nv": n, "slices": slices, "slice_coords": list((np.arange(slices) + 0.5) * BOX / slices),
            "box": BOX, "fields": ["density", "streams"], "method": "point"}
    (d / "stack.json").write_text(json.dumps(side))
    b = bundle("hires")
    whole, fine = dumps(app({"set": {"field": "streams", "axis": 2, "index": 5, "light": True}}, {"dump": True}, {"set": {"hires": "stack:" + str(d)}},
                            {"set": {"index": 2}}, {"dump": True}, {"save_bundle": {"dir": str(b)}}, root=FINE))
    _, _, values, light = read(b)
    assert np.array_equal(values, count[2]) and fine["light"] == whole["light"], (values.shape, fine["light"], whole["light"])
    off = np.abs(light - lightness(rho[2].astype(float), fine["light"]["lo"], fine["light"]["hi"])).max()
    assert off < 1e-6, off
    return f"{n} x {n} points, off by {off:.1e} at most"


def t_pixels():
    """The pixels: the colour map's colour at full brightness times the density's, on screen and in both full-resolution files;
    the tick off is the plain map again, without another reading."""
    b = bundle("pixels")
    st = [{"set": {"field": "divergence", "light": True, "range_mode": "fixed", "vmin": "-40", "vmax": "40", "cmap": "RdBu_r", "log": False, "index": 20}},
          {"dump": True}, {"save_bundle": {"dir": str(b), "options": {"kind": "full"}}}, {"grab": str(TMP / "screen.png")},
          {"set": {"light": False}}, {"dump": True}]
    lit, plain = dumps(app(*st))
    m = lit["map"]
    v = np.array(m["plane"], float).reshape(m["w"], m["h"]).T[::-1]
    import matplotlib
    table = np.round(matplotlib.colormaps["RdBu_r"](np.arange(256))[:, :3] * 255)
    at = np.clip(np.floor((v + 40) / 80 * 256), 0, 255).astype(int)
    light = lightness(np.take(G["den"].astype(float), 20, m["axis"]).T[::-1], lit["light"]["lo"], lit["light"]["hi"], SIGNED)
    near = [np.clip(at + k, 0, 255) for k in (-1, 0, 1)]          # (a value at the very edge of a colour: the next one's too)
    off = np.min([np.abs(screen(m) - bright(table)[a] * light[..., None]).max(-1) for a in near], 0)
    assert off.max() <= 1.51, off.max()
    assert np.min([np.abs(screen(plain["map"]) - table[a]).max(-1) for a in near], 0).max() <= 1 and plain["light"] is None
    window = png(TMP / "screen.png")                              # the bar under the map: the same colours, all in one row
    ends = np.abs(window[:, :, None] - bright(table)[[8, 60, 195, 247]]).max(-1).min(1)
    assert ends.max(-1).min() <= 4, ("the bar on screen", ends.max(-1).min())
    for f in drawn(b, "full"):
        got = png(f)
        k = got.shape[0] // N
        assert got.shape[0] == got.shape[1] and k * N == got.shape[0], got.shape
        far = np.abs(got[k // 2::k, k // 2::k] - screen(m)).max(-1)
        assert far.max() <= 5 and np.mean(far > 1) < 0.05, (f.name, far.max(), np.mean(far > 1))
    return f"screen within {off.max():.1f} of 255"


def t_files():
    """The figure with its two bars as PDF and SVG by both drawers (SVG by the app where it has it)."""
    b = bundle("one")
    sizes = []
    for fmt in ("png", "pdf", "svg"):
        try:
            files = drawn(b, "figure", fmt)
        except AssertionError as e:
            if fmt == "svg" and "svg" in str(e).lower():
                continue
            raise
        sizes += [f.stat().st_size for f in files]
        if fmt == "png":
            for f in files:                        # under the colours: a grey bar from dark to light, at the right
                a = png(f)
                x = a[int(0.86 * a.shape[0]), int(0.83 * a.shape[1]):]
                assert (np.ptp(x, axis=1) == 0).all(), f"{f.name}: colours in the density's bar"
    assert min(sizes) > 5000, sizes
    return f"{len(sizes)} files"


# ------------------------------------------------------------------------------------------------- the presets
def t_streams():
    """Density and streams: counts 1, 3, 5, 7, 9 and 11 or more have six flat colours, a cell's mean between two counts the
    colour of the lower; the bar says the counts; the range is the map's own and its boxes are greyed."""
    b = bundle("streams")
    d, = dumps(app({"set": {"map_preset": "density_streams"}}, {"save_bundle": {"dir": str(b)}}, {"dump": True}))
    _, p, values, light = read(b)
    m = d["map"]
    assert d["presets"]["on"] == "density_streams" and (m["lo"], m["hi"], m["cmap"], m["log"]) == (0, 12, "streams", False), m["cmap"]
    assert [t[1] for t in p["bar_ticks"]] == ["1", "3", "5", "7", "9", "≥ 11"] and [t[0] for t in p["bar_ticks"]] == [1, 3, 5, 7, 9, 11]
    assert "range_mode" in d["greyed"], d["greyed"]
    raw = np.take(G["streams"], m["index"], m["axis"]).T
    np.testing.assert_allclose(values, raw, atol=1e-6)
    band = np.where(np.abs(raw[::-1] % 2 - 1) < 0.95, np.clip(raw[::-1] // 2, 0, 5), -1)     # (one of 256 colours each: not at a band's very edge)
    rgb, seen = screen(m).astype(float) / light[::-1][..., None], []
    for k in range(6):
        c = rgb[(band == k) & (light[::-1] > 0.4)]
        assert len(c) and np.ptp(c, axis=0).max() < 6, (k, np.ptp(c, axis=0))
        seen.append(c.mean(0))
    apart = min(np.abs(a - b).max() for i, a in enumerate(seen) for b in seen[:i])
    assert apart > 60, seen
    return f"{len(np.unique(raw))} values in 6 colours, {apart:.0f} of 255 apart at least"


def t_expansion():
    """Expanding and collapsing: the divergence of the velocity grid, red where it is positive, blue where negative."""
    d, = dumps(app({"set": {"axis": 2, "index": int(VOIDS[0][2] / CELL), "map_preset": "expansion"}}, {"set": {"smooth": 0}}, {"dump": True}))
    m = d["map"]
    v = G["vel"].astype(float)
    k = 2 * np.pi * np.fft.fftfreq(N, CELL)
    k[N // 2] = 0                                  # (the derivative in Fourier space, as the app's)
    div = np.fft.ifftn(1j * sum(np.fft.fftn(v[..., a]) * k.reshape([-1 if a == b else 1 for b in range(3)]) for a in range(3))).real
    here = np.array(m["plane"], float).reshape(m["w"], m["h"])
    np.testing.assert_allclose(here, np.take(div, m["index"], m["axis"]), rtol=1e-4, atol=1e-2)
    most = 1.5 * 0.3089 ** 0.55 * 67.74            # (1.5 f a H, the growth rate f to a percent)
    assert abs(m["hi"] - most) < 1 and m["lo"] == -m["hi"] and (m["cmap"], d["presets"]["on"]) == ("RdBu_r", "expansion"), (m["lo"], m["hi"], most)
    rgb, up = screen(m).astype(int), here.T[::-1]
    assert (rgb[up > 8][:, 0] > rgb[up > 8][:, 2]).all() and (rgb[up < -8][:, 2] > rgb[up < -8][:, 0]).all()
    assert (up > 8).sum() > 100 and (up < -8).sum() > 100
    # ... red in the darkest of a void too, not black: the emptiest tenth of the cells that expand
    empty = np.take(G["den"], m["index"], m["axis"]).T[::-1]
    deep = rgb[(up > 0.4 * most) & (empty <= np.quantile(empty[up > 0.4 * most], 0.1))]
    assert rgb.max(-1).min() >= int(255 * SIGNED) and (deep[:, 0] > 1.5 * deep[:, 1:].max(-1)).all(), (rgb.max(-1).min(), deep[:5])
    return f"{(up > 8).sum()} cells red, {(up < -8).sum()} blue; the darkest {rgb.max(-1).min()} of 255"


# ------------------------------------------------------------------------------------------------- a void's frame
def motion(centre, radius):
    """The mean velocity of the cells whose centres are within 'radius', over the box's faces."""
    c = (np.arange(N) + 0.5) * CELL
    d = [(c - centre[a] + BOX / 2) % BOX - BOX / 2 for a in range(3)]
    near = d[0][:, None, None] ** 2 + d[1][None, :, None] ** 2 + d[2][None, None, :] ** 2 <= radius ** 2
    return G["vel"][near].astype(float).mean(0), int(near.sum())


def velocity(x):
    """Trilinear between the cells' centres."""
    f = x / CELL - 0.5
    i = np.floor(f).astype(int)
    w, out = f - i, np.zeros_like(x)
    for k in np.ndindex(2, 2, 2):
        out += np.prod(np.where(k, w, 1 - w), -1)[:, None] * G["vel"][tuple(((i + k) % N).T)]
    return out


def follows(d, v0):
    """How well each piece of the lines shown lies along the velocity less 'v0' in the slice, and their speeds."""
    axis, rest = d["map"]["axis"], [a for a in range(3) if a != d["map"]["axis"]]
    cos = []
    for ln in d["flow"]["lines"]:
        ln = np.array(ln)
        mid, dx = 0.5 * (ln[1:] + ln[:-1]), np.diff(ln, axis=0)
        x = np.zeros((len(mid), 3))
        x[:, rest], x[:, axis] = mid, (d["map"]["index"] + 0.5) * CELL
        v = (velocity(x) - v0)[:, rest]
        size = np.hypot(*v.T) * np.hypot(*dx.T)
        cos.append(((v * dx).sum(1) / np.maximum(size, 1e-30))[np.hypot(*v.T) > 20])
    return np.concatenate(cos)


def t_void():
    """Flow in a void: the largest first, then the one across the box's face clicked, then along another axis: the motion, the
    lines, the window, the circle; 'none' puts back the controls, the slice whole."""
    before = {"field": "streams", "cmap": "viridis", "axis": 2, "index": 9}
    b = bundle("void")
    full = bundle("void-full")
    first = [{"set": before}, {"dump": True}, {"set": {"map_preset": "void_flow"}}, {"dump": True}, {"save_bundle": {"dir": str(b)}},
             {"save_bundle": {"dir": str(full), "options": {"kind": "full"}}}]
    out = app(*first)
    old, one = dumps(out)
    assert one["presets"]["on"] == "void_flow" and not one["voids"]["ticked"] and one["void_chosen"], one["presets"]
    fig, p, *_ = read(b)
    of = lambda key: np.array([float(x) for x in key.split("|")[10].split(",")])
    seen = []
    # (the frame the lines were made in is in their key: the void's centre and half its radius)
    x, y, z, half = of(one["flow"]["key"])
    want, cells = motion((x, y, z), half)
    np.testing.assert_allclose(one["flow"]["motion"], want, atol=1e-3)
    k = int(np.argmin([np.abs((np.array([x, y, z]) - v[:3] + BOX / 2) % BOX - BOX / 2).max() for v in VOIDS]))
    assert np.abs((np.array([x, y, z]) - VOIDS[k][:3] + BOX / 2) % BOX - BOX / 2).max() < 2 * CELL and abs(2 * half - VOIDS[k][3]) < 2.0, (x, y, z, half)
    cos = follows(one, want)
    assert np.mean(cos > 0.99) > 0.97 and len(cos) > 500, (np.mean(cos > 0.99), len(cos))
    assert np.mean(follows(one, 0 * want) > 0.99) < 0.7, "the lines are those of the box's frame"
    view = np.array(one["view"])
    width = np.array([view[2] - view[0], view[3] - view[1]]) * BOX
    np.testing.assert_allclose(width, 8 * half, atol=0.05)
    seen.append((k, 2 * half, cells))
    ring = np.array(p["overlay"]["marks"][0]["lines"][0]["segs"])
    c = np.array([x, y, z])
    off = np.hypot(ring[:, 0] - c[0], ring[:, 1] - c[1])      # (the slice is z = the centre's cell)
    assert np.abs(off - 2 * half).max() < 0.05 * 2 * half and not p["overlay"]["marks"][0]["lines"][0]["dashed"], (off.min(), off.max(), 2 * half)
    said = re.search(r"</b> · δ = −0\.8 radius ([0-9.]+) Mpc", one["void_chosen"]["line"])      # (the circle's, not another of the void's radii)
    assert said and abs(float(said[1]) - 2 * half) < 0.01, (one["void_chosen"], half)
    key = p["overlay"]["flow"]["key"]
    assert key["label"] == "speed in the void's frame" and key["hi"].endswith("km/s"), key["label"]
    assert old["map"]["field"] == "streams"
    # at full resolution: the few cells shown, enlarged so that the lines and their key can be read
    _, p, *_ = read(full)
    rgb = np.load(full / p["rgb"])
    (c0, r0), (c1, r1) = np.floor(np.array(one["view"][:2]) * N + 1e-6).astype(int), np.ceil(np.array(one["view"][2:]) * N - 1e-6).astype(int)
    k = rgb.shape[0] // (r1 - r0)
    assert rgb.shape[0] >= 2048 and np.array_equal(rgb, screen(one["map"])[r0:r1, c0:c1].repeat(k, 0).repeat(k, 1)), (rgb.shape, k)
    np.testing.assert_allclose(p["rgb_ext"], [c0 * CELL, c1 * CELL, BOX - r1 * CELL, BOX - r0 * CELL], atol=1e-6)
    assert [png(f).shape for f in drawn(full, "void-full")] == [rgb.shape] * 2
    # another void clicked, on a slice through it: the picture goes there
    k = 3
    at = [VOIDS[k][0] / CELL, N - VOIDS[k][1] / CELL]
    out = app(*first[:1], {"set": {"index": int(VOIDS[k][2] / CELL), "map_preset": "void_flow"}}, {"set": {"index": int(VOIDS[k][2] / CELL)}},
              {"press": "step_0"}, {"click": at}, {"dump": True}, {"set": {"axis": 0}}, {"dump": True},
              {"click": [1.0, 1.0]}, {"dump": True}, {"set": {"map_preset": "none"}}, {"dump": True})
    clicked, turned, beside, none = dumps(out)
    for d, axis in ((clicked, 2), (turned, 0)):
        x, y, z, half = of(d["flow"]["key"])
        assert np.abs((np.array([x, y, z]) - VOIDS[k][:3] + BOX / 2) % BOX - BOX / 2).max() < 2 * CELL, (x, y, z)
        want, cells = motion((x, y, z), half)
        np.testing.assert_allclose(d["flow"]["motion"], want, atol=1e-3)
        assert d["map"]["axis"] == axis and abs((d["map"]["index"] + 0.5) * CELL - (x, y, z)[axis]) <= CELL and len(d["zoom"]["steps"]) == 1, d["map"]["index"]
        assert np.mean(follows(d, want) > 0.99) > 0.95
        seen.append((k, 2 * half, cells))
    assert beside["void_chosen"] == turned["void_chosen"], "a click beside the voids leaves the one shown"
    m = none["map"]
    assert (m["field"], m["cmap"], m["axis"], m["index"]) == ("streams", "viridis", 2, int(VOIDS[k][2] / CELL)), (m["cmap"], m["axis"], m["index"])
    assert none["presets"]["on"] is None and none["flow"]["mode"] == "" and none["zoom"]["at"] == 0 and not none["zoom"]["steps"], none["zoom"]["steps"]
    return "; ".join(f"void {k}: r {r:.1f} Mpc, {n} cells" for k, r, n in seen)


def t_in_place():
    """The motion of a grid too large for the flow grid, read off its own cells where they lie: the same mean, to numpy."""
    centre, radius = [45.3, 12.2, 58.6], 7.0
    want, cells = motion(centre, radius)
    got = []
    for flow_n in (48, 16):
        req = {"op": "compute", "output": str(ROOT), "axis": 2, "rest": [0, 1], "position": 30.0, "lo": [0, 0], "hi": [BOX, BOX],
               "count": 8, "flow_n": flow_n, "cache_dir": str(TMP / "flow"), "frame": [*centre, radius]}
        got.append(flow(req)["motion"])
        np.testing.assert_allclose(got[-1], want, atol=1e-3)
    return f"{cells} cells: {', '.join(f'{x:.2f}' for x in want)} km/s"


def flow(req):
    p = subprocess.run([str(LAMINA), "explore", "flow", "--root", str(TMP / "data"), "--dir", str(ROOT.parent)], input=json.dumps([req]),
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-1500:]
    out, = json.loads(p.stdout)
    assert "error" not in out, out
    return out


def t_arrows():
    """The velocity's arrows over the density: each the mean velocity of its block (by mass) less the void's motion, and the key
    says so; the streamlines switched off by hand end the preset."""
    b, c = bundle("arrows"), bundle("arrows-box")
    i = int(VOIDS[0][2] / CELL)
    out = dumps(app({"set": {"map_preset": "void_flow"}}, {"set": {"flow_mode": ""}}, {"dump": True},
                    {"set": {"frame": "box", "voids": True, "field": "density", "smooth": 0, "axis": 2, "index": i}},
                    {"click": [VOIDS[0][0] / CELL, N - VOIDS[0][1] / CELL]}, {"set": {"vectors": True}}, {"save_bundle": {"dir": str(c)}},
                    {"set": {"flow_mode": "stream", "frame": "void"}}, {"dump": True}, {"save_bundle": {"dir": str(b)}}))
    assert out[0]["presets"]["on"] is None and out[0]["flow"]["mode"] == "", "the preset ends with its lines"
    x, y, z, half = [float(v) for v in out[1]["flow"]["key"].split("|")[10].split(",")]
    v0, _ = motion((x, y, z), half)
    w, v = G["den"][:, :, i].astype(float), G["vel"][:, :, i].astype(float)
    block = lambda a: a.reshape(N // 2, 2, N // 2, 2).sum((1, 3))
    mean = np.stack([block(w * v[..., a]) / block(w) for a in range(2)], -1)
    for folder, less, words in ((c, 0 * v0, "km/s"), (b, v0, "km/s in the void's frame")):
        a = json.loads((folder / "figure.json").read_text())["panels"][0]["overlay"]["arrows"]
        speed, unit = a["key"]["text"].split(" ", 1)
        assert unit == words, a["key"]["text"]
        at = tuple((np.array([a["x"], a["y"]]) / (2 * CELL)).astype(int))
        got = np.array([a["u"], a["v"]]).T * float(speed) / a["key"]["length"]
        want = mean[at] - less[:2]
        size = np.hypot(*want.T)
        drawn_whole = size < 1.001 * np.hypot(*got.T).max()          # (a longer one is drawn at most so long)
        assert len(got) > 400 and drawn_whole.mean() > 0.8, (len(got), drawn_whole.mean())
        np.testing.assert_allclose(got[drawn_whole], want[drawn_whole], atol=0.02 * size.max())
    return f"{len(got)} arrows; the void moves with {', '.join(f'{q:.0f}' for q in v0)} km/s"


LOOK = """
import json, sys
sys.path.insert(0, sys.argv[1])
import figsave as FS, plot_explore_figure as P
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text
def look(fig, *a, **k):
    fig.draw_without_rendering()
    ax, r = fig.axes[0], fig.canvas.get_renderer()
    box = lambda q: [round(float(v), 2) for v in q.get_window_extent(r).extents]
    texts = [t for t in fig.findobj(Text) if t.get_text() and t.get_visible()]
    print("LOOK" + json.dumps([box(ax), [[t.get_text(), box(t)] for t in texts if t.get_color() == "white"], [box(q) for q in ax.patches if isinstance(q, FancyBboxPatch)],
                               [[t.get_text(), box(t)] for t in texts if t.get_rotation() == 90]]))
FS.savefig = look
P.main(sys.argv[1:])
"""


def t_column():
    """In a figure as wide as a paper's column the two bars' labels stand apart, and the keys' words inside the map, each on
    its dark ground."""
    import re
    from matplotlib.textpath import TextPath
    from PIL import Image
    b, c, i = bundle("diverging"), bundle("keys"), int(VOIDS[0][2] / CELL)
    app({"set": {"field": "divergence", "light": True, "cmap": "RdBu_r", "log": False, "index": 20}}, {"save_bundle": {"dir": str(b)}},
        {"set": {"map_preset": "void_flow"}}, {"set": {"axis": 2, "index": i, "vectors": True}}, {"save_bundle": {"dir": str(c)}})
    seen = []
    for folder in (b, c):
        f = json.loads((folder / "figure.json").read_text())
        f["options"]["width"] = 3.4
        (folder / "figure.json").write_text(json.dumps(f))
        across = [Image.open(x).width for x in drawn(folder, folder.name)]
        assert all(abs(x - 3.4 * f["options"]["dpi"]) <= 1 for x in across), across
        p = subprocess.run([sys.executable, "-c", LOOK, str(REPO / "python/plot"), str(folder), str(TMP / "look.png")], capture_output=True, text=True,
                           env=plain_env(TMP, LAMINA_REPO=REPO), timeout=300)
        assert p.returncode == 0, p.stderr[-2000:]
        seen.append(json.loads(next(x for x in p.stdout.splitlines() if x.startswith("LOOK"))[4:]))
    # the script's: the labels of the two bars, the words of the keys
    side = {t.split()[0]: box for t, box in seen[0][3]}
    assert side["velocity"][1] >= side["density"][3], side
    ax, words, grounds, _ = seen[1]
    inside = lambda q, box: q[0] >= box[0] - 1 and q[1] >= box[1] - 1 and q[2] <= box[2] + 1 and q[3] <= box[3] + 1      # noqa: E731
    assert len(words) >= 3 and len(grounds) == 2 and all(inside(g, ax) for g in grounds), (words, grounds)       # (the arrows' own word is no part of the axes)
    for text, box in words:
        assert inside(box, ax) and any(inside(box, g) for g in grounds), (text, box, ax, grounds)
    # the app's labels, from its SVG: turned texts run up from their places
    try:
        svg = drawn(b, "labels", "svg")[0].read_text()
    except AssertionError as e:
        if "svg" not in str(e).lower():
            raise
        return "without the app's SVG"
    at = {t: float(y) for y, t in re.findall(r'matrix\(0,-1,1,0,[^,]+,([^)]+)\)"[^>]*>\s*<text[^>]*>([^<]+)</text>', svg)}
    small = next(t for t in at if t.startswith("density"))
    top = at[small] - TextPath((0, 0), small, size=10).get_extents().width
    lines = [y for t, y in at.items() if t.startswith(("velocity", "("))]
    assert len(lines) == 2 and max(lines) < top, at
    return f"{len(words)} words of the keys; {top - max(lines):.1f} points between the labels"


# ------------------------------------------------------------------------------------------------- remembered, refused
def t_state():
    """The tick, the frame and the preset are remembered; a preset's void is found again at the next start."""
    out = app({"set": {"map_preset": "void_flow"}}, {"state": True}, {"set": {"map_preset": "none"}},
              {"set": {"field": "streams", "light": True, "flow_mode": "stream", "frame": "void"}}, {"state": True}, {"dump": True})
    states = [s["state"] for s in out if "state" in s]
    own, tick = states
    assert tick["light"] is True and tick["frame"] == "void", {k: tick.get(k) for k in ("light", "frame")}
    assert dumps(out)[0]["frame_note"] == "no void chosen", dumps(out)[0]["frame_note"]
    again, = dumps(app({"restore": own}, {"dump": True}))
    assert again["presets"]["on"] == "void_flow" and again["void_chosen"] and again["flow"]["motion"] and again["zoom"]["at"] == 1, again["presets"]
    lit, = dumps(app({"restore": tick}, {"dump": True}))
    assert lit["light"] and lit["map"]["field"] == "streams" and lit["flow"]["mode"] == "stream" and not lit["flow"].get("motion")
    return "the preset, the tick and the frame"


def t_not_there():
    """No tick for the density itself, for arrows on white, in 2D; greyed beside a comparison; the presets greyed with why."""
    here = app({"set": {"field": "streams", "light": True}}, {"dump": True}, {"set": {"field": "density"}}, {"dump": True},
               {"set": {"field": "streams"}}, {"dump": True})
    streams, density, back = dumps(here)
    assert "light" not in streams["hidden_rows"] and streams["light"] and "light" in density["hidden_rows"] and density["light"] is None and back["light"]
    why = lambda d: {i: (t, on) for i, t, on in d["presets"]["map"]}
    bare, = dumps(app({"dump": True}, root=BARE))
    flat, = dumps(app({"dump": True}, root=FLAT))
    for d, words in ((bare, {"expansion": "needs the divergence", "density_streams": "needs PS-DTFE's streams", "void_flow": "needs the velocity"}),
                     (flat, dict.fromkeys(("expansion", "density_streams", "void_flow"), "needs a 3D output"))):
        for i, w in words.items():
            text, on = why(d)[i]
            assert not on and text.endswith(f"({w})"), (i, text, on)
    assert "light" in flat["hidden_rows"]
    assert all(why(streams)[i][1] for i in ("expansion", "density_streams", "void_flow")), why(streams)
    return "greyed with why"


if __name__ == "__main__":
    check("the brightness of a slice, a slab and a smoothed map is numpy's from the density", t_light)
    check("the brightness of a slice evaluated at points is its own density's", t_hires)
    check("the pixels are the colours at full brightness times the density's, on screen and saved", t_pixels)
    check("the figure with both bars, by both drawers, as PNG, PDF and SVG", t_files)
    check("Density and streams: flat colours on the counts, and their words", t_streams)
    check("Expanding and collapsing: the divergence, red where positive", t_expansion)
    check("Flow in a void: its motion, its lines, its circle, another void, another axis, none", t_void)
    check("the void's motion off a large grid in place", t_in_place)
    check("arrows in the void's frame", t_arrows)
    check("a figure as wide as a column", t_column)
    check("what is remembered", t_state)
    check("where the tick and the presets are not", t_not_there)
    sys.exit(summary())
