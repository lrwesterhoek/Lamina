"""How the Explore tab draws a plane (src/analysis/explore/explore_view.cc, `lamina explore view`). Against matplotlib, numpy and scipy:
the colour tables, the log scale and the colour range from percentiles (NaN, the infinities, zeros and negatives, symmetric
maps, fixed ranges), the colours themselves, the 2D smoothing. Against stored answers
(tests/golden/answers/py_lamina_explore_view_test.json.xz, _answers.py): the round ticks of the axes and the colour bar with their labels.
Usage:  python3 tests/py_lamina_explore_view_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import math
import os
import random
import subprocess
from pathlib import Path

import numpy as np

from _answers import Answers
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_view_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")


answers = Answers("py_lamina_explore_view_test", TMP, packed=True)

CMAPS = ["viridis", "magma", "inferno", "cividis", "plasma", "RdBu_r", "coolwarm", "gray", "gray_r", "tab10"]


def enc(v):
    v = float(v)
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf") if math.isinf(v) else v


def dec(v):
    return float(v) if not isinstance(v, str) else {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}[v]


def close(a, b):
    """Equal, or within a few ulp (numpy's log10 is not libm's on x86: an ulp apart in some values)."""
    return a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 4e-16 * max(abs(a), abs(b), 1e-300) * 4)


def close_pair(g, w):
    """A colour range: each end within a few ulp of the range's scale (a constant map's vmax = vmin + 1 carries vmin's
    ulp into a value near 0)."""
    scale = max(abs(x) for x in list(g) + list(w) if math.isfinite(x)) if any(math.isfinite(x) for x in g) else 1.0
    return all(a == b or abs(a - b) <= 2e-15 * max(scale, 1e-300) for a, b in zip(g, w))


def view(reqs):
    pr = subprocess.run([str(LAMINA), "explore", "view"], input=json.dumps(reqs), capture_output=True, text=True,
                        timeout=600)
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def table(cmap):
    """A colour table's 256 colours, of matplotlib."""
    import matplotlib
    return (matplotlib.colormaps[cmap](np.linspace(0, 1, 256))[:, :3] * 255 + 0.5).astype(np.uint8)


def scaled(v, log):
    """What a map shows: log10 of the values above 0, the rest at the least of them."""
    if not log:
        return v
    return np.log10(np.where(v > 0, v, np.where(np.isnan(v), np.nan, v[v > 0].min() if (v > 0).any() else 1.0)))


def value_range(data, clip, symmetric, given=None):
    """The ends of the colours: percentiles of the finite values, or the ends given."""
    finite = data[np.isfinite(data)]
    lo, hi = given or (np.percentile(finite, clip) if finite.size else (0.0, 1.0))
    if symmetric:                                             # (all percentiles 0: the largest value)
        m = max(abs(lo), abs(hi)) or (np.abs(finite).max() if finite.size and not given else 0.0) or 1.0
        lo, hi = -m, m
    return [float(lo), float(hi) if hi > lo else float(lo) + 1.0]


def colours(data, cmap, ends):
    at = np.clip((data - ends[0]) / (ends[1] - ends[0]) * 255.0, 0, 255)
    return table(cmap)[np.where(np.isfinite(at), at, 0).astype(np.uint8)]


def random_values(rng, n):
    kind = rng.choice(["normal", "lognormal", "zeros", "const", "mixed", "ints", "tiny"])
    if kind == "normal":
        v = np.random.default_rng(rng.randint(0, 10**6)).normal(rng.uniform(-5, 5), rng.uniform(0.01, 100), n)
    elif kind == "lognormal":
        v = np.random.default_rng(rng.randint(0, 10**6)).lognormal(0, 2, n)
    elif kind == "zeros":
        v = np.zeros(n)
        v[rng.randrange(n)] = rng.choice([0.0, 1e-3, -2.0])
    elif kind == "const":
        v = np.full(n, rng.uniform(-3, 3))
    elif kind == "ints":
        v = np.random.default_rng(rng.randint(0, 10**6)).integers(0, 4, n).astype(float)
    elif kind == "tiny":
        v = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 1e-12, n)
    else:
        v = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 1, n) * 10.0 ** rng.randint(-3, 3)
    v = v.astype(float)
    for _ in range(rng.choice([0, 0, 1, 3])):
        v[rng.randrange(n)] = rng.choice([math.nan, math.inf, -math.inf, 0.0, -1.0])
    if rng.random() < 0.05:
        v[:] = math.nan
    return v


def t_streams_colours():
    """Lamina's own colour map: six flat bands over 0 to 12."""
    t = np.asarray(view([{"op": "lut", "cmap": "streams"}])[0]).reshape(-1, 3)
    want = [[20, 22, 28], [43, 76, 140], [42, 157, 143], [233, 196, 106], [244, 128, 60], [214, 40, 57]]
    band = ((np.arange(256) + 0.5) / 256 * 6).astype(int)
    assert (t == np.asarray(want)[band]).all()
    return "one flat colour for 1, 3, 5, 7, 9 and 11 or more streams"


def t_colour():
    rng = random.Random(7)
    reqs, want = [], []
    for cm in CMAPS:
        reqs.append({"op": "lut", "cmap": cm})
        want.append(table(cm).ravel().tolist())
    reqs.append({"op": "lut", "cmap": "no such map"})
    want.append(np.repeat(np.arange(256), 3).tolist())        # (a ramp of greys)
    for _ in range(600):
        n = rng.choice([1, 2, 7, 64, 300])
        v = random_values(rng, n)
        cm = rng.choice(CMAPS)
        log, sym = rng.random() < 0.4, rng.random() < 0.3
        clip = rng.choice([(1.0, 99.0), (0.0, 100.0), (5.0, 95.0), (0.5, 99.5)])
        vr = rng.choice([None, None, (rng.uniform(-3, 0), rng.uniform(0, 3)), (2.0, 2.0), (0.0, 0.0)])
        reqs.append({"op": "colorize", "values": [enc(x) for x in v], "cmap": cm, "log": log, "symmetric": sym,
                     "clip": list(clip), "nodata": False, **({"vrange": list(vr)} if vr else {})})
        data = scaled(v, log)
        a, b = value_range(data, clip, sym, vr)
        rgb = colours(data, cm, (a, b))
        want.append({"rgb": rgb.ravel().tolist(), "vmin": a, "vmax": b})
        reqs.append({"op": "value_range", "values": [enc(x) for x in v], "log": log, "symmetric": sym,
                     "clip": list(clip), "nodata": False})
        want.append(value_range(data, clip, sym))
    got = view(reqs)
    bad, ulp_pixels, ulp_maps = [], 0, 0
    for i, (g, w) in enumerate(zip(got, want)):
        r = reqs[i]
        if r["op"] == "lut":
            if g != w:
                bad.append(("lut", r["cmap"]))
            continue
        if r["op"] == "value_range":
            if not close_pair([dec(a) for a in g], w):
                bad.append(("value_range", i, g, w))
            continue
        if g.get("nodata"):
            bad.append(("grey cells with nodata off", i, g["nodata"]))
            continue
        if not close_pair([dec(g["vmin"]), dec(g["vmax"])], [w["vmin"], w["vmax"]]):
            bad.append(("range", i, g["vmin"], g["vmax"], w))
            continue
        if g["rgb"] == w["rgb"]:
            continue
        # numpy's log10 (its own SIMD code on x86) and libm's differ by an ulp in some values: a pixel whose colour
        # index sits on a bin edge may then fall in the next bin -- allowed there only
        data = scaled(np.array([dec(x) for x in r["values"]]), r["log"])
        f = (data - w["vmin"]) / (w["vmax"] - w["vmin"]) * 255.0
        gp, wp = np.asarray(g["rgb"]).reshape(-1, 3), np.asarray(w["rgb"]).reshape(-1, 3)
        diff = np.flatnonzero(np.any(gp != wp, axis=1))
        edge = np.abs(f[diff] - np.round(f[diff])) < 1e-9 * np.maximum(1.0, np.abs(f[diff]))
        if not edge.all():
            bad.append(("colorize", i, diff[~edge][:5].tolist(), f[diff[~edge]][:5].tolist()))
        ulp_pixels += diff.size
        ulp_maps += 1
    assert not bad, f"{len(bad)} of {len(want)} differ: {bad[:3]}"
    return (f"{len(CMAPS)} colour tables, {len(want) - len(CMAPS) - 1} maps and ranges ({ulp_pixels} pixels of "
            f"{ulp_maps} maps on a bin edge, an ulp of log10 apart)")


def t_nodata():
    """a log map's cells <= 0 (and NaN) have no value: grey, left out of the colour range's percentiles; the rest
    coloured as before"""
    from scipy import ndimage  # noqa: F401  (the harness's scipy)
    rng = np.random.default_rng(13)
    reqs, cases = [], []
    for k in range(40):
        n = int(rng.choice([5, 64, 300]))
        v = np.exp(rng.normal(0, 1.5, n))
        v[rng.random(n) < 0.2] = 0.0
        v[rng.random(n) < 0.05] = -rng.random()
        v[rng.random(n) < 0.05] = np.nan
        cm = str(rng.choice(["viridis", "magma", "gray"]))
        reqs.append({"op": "colorize", "values": [enc(x) for x in v], "cmap": cm, "log": True})
        reqs.append({"op": "value_range", "values": [enc(x) for x in v], "log": True})
        reqs.append({"op": "colorize", "values": [enc(x) for x in v], "cmap": cm, "log": False})
        cases.append((v, cm))
    got = view(reqs)
    grey = np.array([128, 128, 128])
    for i, (v, cm) in enumerate(cases):
        g_log, g_range, g_lin = got[3 * i], got[3 * i + 1], got[3 * i + 2]
        none = ~(v > 0)
        pos = np.log10(v[~none])
        want = (float(np.percentile(pos, 1)), float(np.percentile(pos, 99))) if pos.size else (0.0, 1.0)
        if not want[1] > want[0]:
            want = (want[0], want[0] + 1.0)
        assert close_pair([dec(x) for x in g_range], list(want)), (g_range, want)
        assert close_pair([dec(g_log["vmin"]), dec(g_log["vmax"])], list(want))
        px = np.asarray(g_log["rgb"]).reshape(-1, 3)
        assert g_log["nodata"] == int(none.sum()) and (px[none] == grey).all(), (g_log["nodata"], int(none.sum()))
        rgb = colours(scaled(np.where(none, np.nan, v), True), cm, want)
        same_px = (px[~none] == rgb[~none]).all(axis=1)
        assert same_px.mean() > 0.99, same_px.mean()     # (numpy's log10: an ulp on bin edges)
        lin = np.asarray(g_lin["rgb"]).reshape(-1, 3)
        nan = np.isnan(v)
        assert g_lin["nodata"] == int(nan.sum()) and (lin[nan] == grey).all()
    return f"{len(cases)} log maps with empty / negative / NaN cells"


def t_smooth():
    """the 2D smoothing: scipy's 'wrap' (a whole periodic plane), else 'reflect' (a window, an open box)"""
    from scipy import ndimage
    rng = random.Random(9)
    reqs, want = [], []
    for k in range(80):
        r, c = rng.choice([1, 3, 8, 17, 64]), rng.choice([1, 4, 8, 33, 64])
        a = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 1, (r, c)) * 10.0 ** rng.randint(-2, 3)
        sigma = rng.choice([0.0, 0.3, 1.0, 1.5, 2.0, 4.7, 10.0])
        if k % 2:
            reqs.append({"op": "smooth", "rows": r, "cols": c, "values": a.ravel().tolist(), "sigma": sigma,
                         "edges": "mirror"})
            want.append((ndimage.gaussian_filter(a, sigma, mode="reflect") if sigma > 0 else a).ravel())
            continue
        reqs.append({"op": "smooth", "rows": r, "cols": c, "values": a.ravel().tolist(), "sigma": sigma})
        want.append((ndimage.gaussian_filter(a, sigma, mode="wrap") if sigma > 0 else a).ravel())
    got = view(reqs)
    worst = max(float(np.max(np.abs(np.asarray(g) - w) / np.maximum(1e-300, np.max(np.abs(w)))))
                for g, w in zip(got, want))
    exact = sum(1 for g, w in zip(got, want) if np.array_equal(np.asarray(g), w))
    assert worst < 1e-13, worst
    return f"{len(want)} planes; {exact} bit-equal, the rest within {worst:.1e} of the largest value"


def t_smooth_fft():
    """a colour range's planes smoothed by one 2D FFT (smooth_periodic_fft): scipy's 'wrap' sums at rounding level,
    also a kernel wider than the plane; a plane holding NaN or an infinity declined (the direct sums keep it local)"""
    from scipy import ndimage
    rng = random.Random(11)
    reqs, want = [], []
    for k in range(40):
        r, c = rng.choice([1, 3, 8, 17, 64, 96]), rng.choice([1, 4, 8, 33, 64, 100])
        a = np.random.default_rng(rng.randint(0, 10**6)).lognormal(0, 1.5, (r, c)) * 10.0 ** rng.randint(-2, 3)
        sigma = rng.choice([0.0, 0.7, 2.6, 4.7, 10.0, 30.0])
        reqs.append({"op": "smooth", "rows": r, "cols": c, "values": a.ravel().tolist(), "sigma": sigma, "fft": True})
        want.append(ndimage.gaussian_filter(a, sigma, mode="wrap").ravel() if sigma > 0 else a.ravel())
    bad = np.ones((8, 8))
    bad[3, 4] = np.nan
    reqs.append({"op": "smooth", "rows": 8, "cols": 8, "values": [enc(x) for x in bad.ravel()], "sigma": 3.0,
                 "fft": True})
    got = view(reqs)
    assert got[-1] is None, got[-1]
    worst = max(float(np.max(np.abs(np.asarray(g) - w) / np.maximum(1e-300, np.max(np.abs(w)))))
                for g, w in zip(got[:-1], want))
    assert worst < 1e-13, worst
    return f"{len(want)} planes within {worst:.1e} of scipy's largest value; a NaN plane declined"


def t_large_range():
    """the colour range of more than 2^20 values (a whole-cube range's 16 planes): the one-pass selection gives
    numpy's percentiles exactly (log, symmetric, NaN, infinities, zeros and negatives, a narrow clip)"""
    rng = np.random.default_rng(5)
    n = (1 << 20) + 4097
    cases = []
    v = rng.lognormal(0, 2, n)
    v[rng.integers(0, n, 5000)] = 0.0
    v[rng.integers(0, n, 300)] = np.nan
    cases.append((v, True, (1.0, 99.0), False))
    v = rng.normal(0.3, 5, n)
    v[rng.integers(0, n, 300)] = np.inf
    v[rng.integers(0, n, 300)] = -np.inf
    cases.append((v, False, (1.0, 99.0), True))
    cases.append((rng.integers(-3, 4, n).astype(float), False, (0.1, 99.9), False))
    cases.append((np.repeat(rng.normal(0, 1, 64), n // 64 + 1)[:n], False, (5.0, 95.0), False))
    reqs, want = [], []
    for v, log, clip, sym in cases:
        reqs.append({"op": "value_range", "values": [enc(x) for x in v], "log": log, "symmetric": sym,
                     "clip": list(clip)})
        finite = v[np.isfinite(v) & ((v > 0) if log else True)]
        lo, hi = np.percentile(np.log10(finite) if log else finite, clip)
        if sym:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        want.append((float(lo), float(hi)))
    got = view(reqs)
    for g, w in zip(got, want):
        assert close_pair([dec(x) for x in g], list(w)), (g, w)
    return f"{len(cases)} ranges of {n} values: numpy's percentiles"


def t_downscale():
    """a large picture shrunk by area: each target pixel the mean of the source area it covers (fractional edges);
    a 1-pixel stripe pattern becomes grey within a few levels (sampling it leaves stripes of ±55)"""
    rng = np.random.default_rng(21)

    def area(a, tw, th):           # the exact box filter, by an integer upsample to a common multiple
        h, w = a.shape[:2]
        up = np.repeat(np.repeat(a.astype(float), th, 0), tw, 1)
        return up.reshape(th, h, tw, w, 3).mean(axis=(1, 3))
    reqs, wants = [], []
    for w, h, tw, th in ((7, 5, 3, 2), (64, 48, 64, 48), (100, 30, 37, 11), (90, 90, 13, 13), (5, 9, 1, 1)):
        a = rng.integers(0, 256, (h, w, 3)).astype(np.uint8)
        reqs.append({"op": "downscale", "rgb": a.ravel().tolist(), "w": w, "h": h, "tw": tw, "th": th})
        wants.append(area(a, tw, th))
    stripes = np.zeros((300, 300, 3), np.uint8)
    stripes[:, ::2] = 255
    reqs.append({"op": "downscale", "rgb": stripes.ravel().tolist(), "w": 300, "h": 300, "tw": 70, "th": 70})
    got = view(reqs)
    for g, w, r in zip(got, wants, reqs):
        g = np.asarray(g, float).reshape(r["th"], r["tw"], 3)
        assert np.abs(g - w).max() <= 0.5 + 1e-9, (r["w"], r["tw"], np.abs(g - w).max())
    s = np.asarray(got[-1], float)
    assert s.std() < 10.0 and abs(s.mean() - 127.5) < 1.5, (s.mean(), s.std())     # (sampling: ~55)
    return f"{len(wants)} pictures exact to rounding; stripes: grey {s.mean():.1f} ± {s.std():.1f}"


def t_ticks():
    rng = random.Random(11)
    reqs, spans = [], []
    for _ in range(1500):
        lo = rng.choice([0.0, rng.uniform(-1, 1) * 10.0 ** rng.randint(-6, 6), float(rng.randint(-50, 50))])
        hi = lo + rng.choice([rng.uniform(0, 1) * 10.0 ** rng.randint(-7, 7), 0.0, -1.0, float(rng.randint(1, 600))])
        spans.append((lo, hi))
    spans += [(math.nan, 1.0), (0.0, math.inf), (0.0, 16.0), (0.0, 512.0), (-0.5, 3.5), (0.0, 1.0), (1e-300, 2e-300)]
    for lo, hi in spans:
        n = rng.choice([1, 3, 5, 7, 0])
        reqs.append({"op": "ticks", "lo": enc(lo), "hi": enc(hi), "n": n, "integer": rng.random() < 0.3})
        log = rng.random() < 0.5 and max(abs(lo), abs(hi)) < 300     # (10 ** 400 overflows in Python)
        reqs.append({"op": "colorbar", "lo": enc(lo), "hi": enc(hi), "log": log, "n": max(n, 1)})
        reqs.append({"op": "nice_length", "span": enc(hi - lo), "frac": rng.choice([0.2, 0.25, 0.1])})
    got = view(reqs)
    texts = [{"op": "tick_text", "values": t, "ticks": t} for t in got[::3]] + [{"op": "decade", "k": k} for k in range(-15, 16)]
    said = view(texts)
    rows = []                                                    # (places as parts of their range: a tick of a narrow one far from 0 counts too)
    for i, (lo, hi) in enumerate(spans):
        def part(v):
            return (v - lo) / (hi - lo)
        ticks, bar, length = got[3 * i:3 * i + 3]
        rows.append([lo, hi, [part(v) for v in ticks], [[part(v), s] for v, s in bar], length / (hi - lo) if length else length, said[i]])
    answers.hold("ranges", rows)
    answers.hold("decades", said[len(spans):])
    return f"{len(spans)} ranges: ticks, labels, colour bars, scale bars; decades"


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    check("the colour map of the number of streams is the plot script's", t_streams_colours, required=True)
    check("colour tables == matplotlib's; log scales, ranges and colours of 600 random maps (NaN, infinities, zeros, symmetric, "
          "fixed ranges) == numpy's", t_colour, required=True)
    check("log maps: cells <= 0 and NaN grey, out of the colour range", t_nodata, required=True)
    check("pictures shrunk by area (no moire)", t_downscale, required=True)
    check("2D smoothing of 80 random planes: wrapped == scipy wrap, mirrored == scipy reflect", t_smooth,
          required=True)
    check("a colour range's planes smoothed by 2D FFT == scipy wrap at rounding level; NaN declined", t_smooth_fft,
          required=True)
    check("colour ranges of more than 2^20 values (one-pass selection) == numpy's percentiles", t_large_range,
          required=True)
    answers.check("round ticks, tick labels, colour-bar ticks (log and linear) and scale-bar lengths of 1500 random ranges",
                  t_ticks, required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
