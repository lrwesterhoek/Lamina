"""The Explore map's voids (src/analysis/explore/explore_voids.cc, `lamina explore voids`) against stored answers
(tests/golden/answers/py_lamina_explore_voids_test.json.xz, _answers.py): for a real 'lamina voids --json' catalogue of a made-up
grid and for made-up catalogues (rows without an ellipsoid, no eigenvalues, a non-periodic region, no 'deep', needles,
extrema), the ellipsoids drawn at half the depth, the ellipsoid sample, every slice's outlines (spheres, ellipsoid
sections, dashed radii, centre marks; image pixels and a saved figure's Mpc frame) within a Sizes range, picks, the
field extrema drawn with them, stretched ellipses and the inspector's texts.
Usage:  python3 tests/py_lamina_explore_voids_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from _answers import Answers, checks
from _app_golden import AppGolden
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_voids_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")


words = AppGolden("py_lamina_explore_voids_test", TMP)
answers = Answers("py_lamina_explore_voids_test", TMP, packed=True)
TEXTS = ("info_short", "info", "ellipsoid")


def real_catalogue(tmp):
    """'lamina voids --json' of a 32^3 density with a few underdense blobs (periodic box of 50 Mpc)."""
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
    d = tmp / "real"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ps_output.a_den").write_bytes(np.clip(rho, 0.05, None).astype(np.float32).tobytes())
    (d / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 50, 0, 50, 0, 50]}))
    pr = subprocess.run([str(LAMINA), "voids", str(d / "ps_output.a_den"), "--json", "--box-mpc", "50",
                         "--smooth-cells", "1.5", "--cache-dir", str(tmp / "cache"), "-o", str(d / "voids.h5")],
                        capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    path = d / "catalogue.json"
    path.write_text(pr.stdout)
    return path


def fake_catalogue(tmp, name, rng, n=60, periodic=True, deep=True, eig=True, box=100.0):
    """A catalogue with every kind of row: no ellipsoid, a needle, overdense, nested minima."""
    centres = rng.uniform(0, box, (n, 3))
    centres[5] = centres[4] + 0.5                       # nested: a shallower minimum inside a deeper one
    rot = []
    for _ in range(n):
        q, _r = np.linalg.qr(rng.standard_normal((3, 3)))
        rot.append(q.T)
    ev = rng.uniform(0.02, 0.6, (n, 3))
    ev[7] = [0.001, 0.3, 0.3]                           # a needle (axis ratio > 10)
    delta = rng.uniform(-0.95, -0.2, n)
    delta[4] = -0.99
    delta[8] = 0.1                                      # overdense: no ellipsoid
    r_v = rng.uniform(2, 15, n)
    r_v[9] = np.nan
    semi = [None if k % 6 == 3 else list(rng.uniform(2, 12, 3)) for k in range(n)]
    axes = [None if k == 10 else [list(r) for r in rot[k]] for k in range(n)]
    res = {"coarsened": 1, "periodic": periodic, "box_mpc": box, "lo_mpc": [0.0, 0.0, 0.0], "cell_mpc": box / 64,
           "n_grid": 64, "sigma_mpc": 3.0, "centres_mpc": centres.tolist(),
           "r_v_mpc": [None if np.isnan(v) else v for v in r_v], "r_eff_mpc": list(rng.uniform(1, 10, n)),
           "resolved": [bool(v) for v in rng.random(n) < 0.7], "distinct": [bool(v) for v in rng.random(n) < 0.6],
           "delta": [None if k == 11 else float(delta[k]) for k in range(n)],
           "r_v_defs": {"crossing": list(r_v), "delta08": list(rng.uniform(1, 9, n)),
                        "ridge": [None if k == 2 else v for k, v in enumerate(rng.uniform(5, 20, n))]},
           "semi_axes_mpc": semi, "ellipsoid_axes": axes,
           "extrema": {"velocity_divergence_maxima": {"centres_mpc": rng.uniform(0, box, (20, 3)).tolist(),
                                                      "values": list(rng.random(20))},
                       "single_stream_regions": {"centres_mpc": rng.uniform(0, box, (15, 3)).tolist(),
                                                 "values": list(rng.random(15)),
                                                 "radius_mpc": list(rng.uniform(1, 8, 15))}}}
    if deep:
        res["deep"] = [bool(v) for v in rng.random(n) < 0.8]
    if eig:
        res["eigenvalues_cells"] = [None if k == 12 else list(ev[k]) for k in range(n)]
    path = tmp / f"{name}.json"
    def nulls(x):           # lamina writes null, never NaN
        if isinstance(x, dict):
            return {k: nulls(v) for k, v in x.items()}
        if isinstance(x, list):
            return [nulls(v) for v in x]
        return None if isinstance(x, float) and x != x else x
    path.write_text("lamina voids: some progress text\n" + json.dumps(nulls(res), allow_nan=False) + "\n")
    return path


def requests(path, rng, box):
    slices = []
    for _ in range(14):
        axis = int(rng.integers(0, 3))
        lo0 = rng.uniform(-0.2, 0.3) * box
        span = rng.uniform(0.3, 1.0) * box
        lo1 = rng.uniform(-0.2, 0.3) * box
        shape = str(rng.choice(["ellipsoid", "sphere"]))
        n0, n1 = int(rng.integers(64, 700)), int(rng.integers(64, 700))
        slices.append({"axis": axis, "position": float(rng.uniform(-0.1, 1.1) * box), "lo": [lo0, lo1],
                       "hi": [lo0 + span, lo1 + span * rng.uniform(0.7, 1.3)], "n0": n0, "n1": n1,
                       "half": float(rng.uniform(0.2, 2.0)), "shape": shape, "dashed": bool(rng.random() < 0.5),
                       "radius": str(rng.choice(["", "_r_v", "_r_ell"])) or None,
                       "rmin": float(rng.choice([0.0, 0.0, 3.0])), "rmax": float(rng.choice([0.0, 10.0])),
                       "field": str(rng.choice(["density", "divergence", "streams", "hidden_streams"])),
                       "picks": rng.uniform(0, max(n0, n1), (25, 2)).tolist()})
    scale = [[float(rng.uniform(1, 20)), float(rng.uniform(0.5, 1)) * 10, float(rng.uniform(-180, 180)),
              float(rng.uniform(0.5, 2)), float(rng.choice([1.0, rng.uniform(0.5, 2)]))] for _ in range(20)]
    return {"catalogue": str(path), "slices": slices, "scale": scale}


def lamina_voids(reqs):
    pr = subprocess.run([str(LAMINA), "explore", "voids"], input=json.dumps(reqs), capture_output=True, text=True,
                        timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def numbers_in(x):
    """NaN and inf come back from lamina as strings."""
    if isinstance(x, dict):
        return {k: numbers_in(v) for k, v in x.items()}
    if isinstance(x, list):
        return [numbers_in(v) for v in x]
    if isinstance(x, str) and x in ("nan", "inf", "-inf"):
        return float(x)
    return x


def outline(x):
    """An answer to store: each ellipse (half axes a, b, angle t) by its matrix, which no choice of the angle changes, and a
    list of rows of numbers as _answers.checks has it."""
    def matrix(a, b, t):
        c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
        return [a * a * c * c + b * b * s * s, a * a * s * s + b * b * c * c, (a * a - b * b) * c * s]

    if isinstance(x, dict):
        return {k: outline([[*e[:2], *matrix(*e[2:5]), *e[5:]] for e in v] if k == "ellipses" else [matrix(*e) for e in v] if k == "scale" else v)
                for k, v in x.items()}
    if isinstance(x, list) and x and all(isinstance(row, list) and row and not isinstance(row[0], (list, dict)) for row in x):
        rows = [[np.nan if v is None else v for v in row] for row in x]
        return [len(x), checks(np.concatenate(rows))] if not any(isinstance(v, str) for row in rows for v in row) else x
    return [outline(v) for v in x] if isinstance(x, list) else x


def t_voids(tmp):
    rng = np.random.default_rng(9)
    cats = [(real_catalogue(tmp), 50.0)]
    for name, kw in (("fake", {}), ("open", {"periodic": False}), ("nodeep", {"deep": False}),
                     ("noeig", {"eig": False}), ("small", {"n": 14, "box": 20.0})):
        cats.append((fake_catalogue(tmp, name, rng, **kw), kw.get("box", 100.0)))
    reqs = [requests(p, rng, box) for p, box in cats]
    got = [{k: v for k, v in numbers_in(g).items() if k not in TEXTS} for g in lamina_voids(reqs)]
    assert not any("error" in g for g in got), [g.get("error") for g in got]
    for (p, _b), g in zip(cats, got):
        answers.hold(p.stem, outline(g), 1e-6 if p.stem == "catalogue" else 1e-9)         # (the search's own sums in the real one)
    n_out = sum(len(s["overlay"][k]) for g in got for s in g["slices"] for k in ("circles", "ellipses", "marks", "dashed"))
    picks = sum(p[0] is not None for g in got for s in g["slices"] for p in s["picks"])
    return (f"{len(cats)} catalogues (the real one: {len(got[0]['ok'])} minima, {sum(got[0]['shown_ell'])} drawn as "
            f"ellipsoids), {n_out} outlines and marks, {picks} picks hit")


def t_words(tmp):
    """What the inspector says of a minimum, short and long, and of its ellipsoid (the made-up catalogue's first ones: one
    without each of the numbers)."""
    got = lamina_voids([{"catalogue": str(fake_catalogue(tmp, "words", np.random.default_rng(9))), "slices": [], "scale": []}])[0]
    for k in range(14):
        words.say(f"void {k}", [got["info_short"][k], *got["info"][k].split("<br>"), f"ellipsoid: {got['ellipsoid'][k]}"])


def block_size(rows):
    """The cells averaged into one a side before a search, (n, sigma in cells, free GB) each."""
    pr = subprocess.run([str(LAMINA), "explore", "view"], input=json.dumps(
        [{"op": "void_search", "n": n, "sigma": s, "free": free} for n, s, free in rows]), capture_output=True, text=True, timeout=120)
    assert pr.returncode == 0, pr.stderr[-500:]
    said = json.loads(pr.stdout)
    assert not any(time for time, _block in said), said                      # (no search yet, so no time)
    return [block for _time, block in said]


def t_applicable(tmp):
    rows = [(n, s, free) for n in (64, 256, 512, 1024, 2048) for s in (0.5, 2.0, 5.0, 10.0, 40.0) for free in (None, 3.0, 8.0, 30.0, 200.0)]
    got = block_size(rows)
    answers.hold("block size", {f"{n}^3, {s:g} cells, {free} GB": k for (n, s, free), k in zip(rows, got)})
    return f"{len(rows)} grids, smoothings and free memories"


def t_search_time(tmp):
    """A search's time from the searches before: the median of the last three alike; another size and other smoothings apart."""
    store = Path(tmp) / "times" / "run-times.jsonl"
    store.parent.mkdir(exist_ok=True)
    env = {**os.environ, "LAMINA_CACHE_DIR": str(store.parent)}
    grid = Path(tmp) / "times" / "g.a_den"
    np.random.default_rng(2).lognormal(0, 1, 32 ** 3).astype("f4").tofile(grid)
    subprocess.run([str(LAMINA), "critical", str(grid.with_suffix("")), "--smooth-cells", "2", "--box", "32"],
                   env=env, check=True, capture_output=True, timeout=300)
    line = json.loads(store.read_text().splitlines()[-1])
    assert line["kind"] == "critical points" and line["cells"] == 32 ** 3 and line["seconds"] > 0, line
    runs = [(512, 2, 900)] * 3 + [(512, 2, 130), (512, 2, 120), (512, 2, 125), (512, 10, 60), (512, 30, 60), (512, 12, 48)]
    with open(store, "a") as f:
        f.write('{"kind": "voids", "seco')                                         # (a line cut short)
        for i, (n, s, sec) in enumerate(runs):
            like = "smoothed over 8 cells or more" if s >= 8 else f"smoothed over {s} cells"
            f.write("\n" * (not i) + json.dumps({**line, "kind": "voids", "like": like, "cells": n ** 3, "seconds": sec, "when": i}) + "\n")
    ask = [(512, 2), (512, 20), (1024, 20), (512, 5)]
    pr = subprocess.run([str(LAMINA), "explore", "view"], input=json.dumps([{"op": "void_search", "n": n, "sigma": s} for n, s in ask]),
                        env=env, capture_output=True, text=True, timeout=120)
    said = [text for text, _block in json.loads(pr.stdout)]
    assert [text and int("".join(filter(str.isdigit, text))) for text in said] == [2, 60, 8, None], said          # (min, s, min)
    words.say("a void search's time: 512^3 over 2 and 20 cells, 1024^3 over 20, 512^3 over 5", [text or "-" for text in said])


def t_memory(tmp):
    """The memory the app asks for before a search is the peak of the search it then starts: lamina voids' at the block
    size lamina chooses from the machine's RAM (never from what is free now), lamina critical's by the smoothing and
    the field; measured on a 256^3 grid."""
    def asked(rows):
        pr = subprocess.run([str(LAMINA), "explore", "view"], input=json.dumps(
            [{"op": "search_gb", "n": n, "sigma": s} for n, s in rows]), capture_output=True, text=True, timeout=120)
        assert pr.returncode == 0, pr.stderr[-500:]
        return json.loads(pr.stdout)
    os.environ.pop("LAMINA_FREE_GB", None)
    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        ram = float(os.sysconf("SC_PHYS_PAGES")) * os.sysconf("SC_PAGE_SIZE")
        for limit in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            if Path(limit).is_file() and Path(limit).read_text().strip().isdigit():
                ram = min(ram, float(Path(limit).read_text()))
        plan = 0.6 * ram / 1e9
        rows = [(n, s) for n in (512, 1024, 2048) for s in (10.0, 20.0, 40.0)]
        for (n, s), got, k in zip(rows, asked(rows), block_size([(n, s, plan) for n, s in rows])):
            m, c = n / k, s / k
            per_cell = 28 if 0.008 * m**2 > 40 * max(c, 0.5) ** 3 else 20   # 8 more with many minima
            assert np.isclose(got[0], per_cell * m**3 / 2 ** 30), (n, s, k, got)
    if not Path("/proc/self/status").exists():
        raise Skip("the peaks are read from /proc (Linux): the block sizes checked")
    n, box = 256, 100.0
    d = tmp / "memory"
    d.mkdir()
    rho = np.exp(0.5 * np.random.default_rng(5).standard_normal((n,) * 3)).astype(np.float32)
    rho.tofile(d / "ps_output.a_den")
    (d / "ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, box] * 3}))
    said = []
    for what, sigma, k in (("voids", 5.0, 0), ("density", 2.0, 1), ("potential", 5.0, 2)):
        cmd = [str(LAMINA), "voids" if what == "voids" else "critical", str(d / "ps_output.a_den"), "--smooth-mpc",
               repr(sigma * box / n), "--cache-dir", str(d / "cache")] + (["--json"] if what == "voids" else ["--field", what])
        with open(d / "out", "w") as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.DEVNULL)
            peak = 0.0
            while p.poll() is None:
                try:
                    hwm = [ln for ln in Path(f"/proc/{p.pid}/status").read_text().splitlines() if ln.startswith("VmHWM")]
                except OSError:
                    hwm = []
                if hwm:
                    peak = max(peak, float(hwm[0].split()[1]) * 1024 / 2 ** 30)
                time.sleep(0.01)
        assert p.returncode == 0, what
        need = asked([(n, sigma)])[0][k]
        assert 0.85 < peak / need < 1.25, (what, f"took {peak:.3f} GB, asked for {need:.3f} GB")
        said.append(f"{what} {peak:.2f} of {need:.2f} GB")
    return ", ".join(said)


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    answers.check("a real and five made-up catalogues: drawn ellipsoids, the ellipsoid sample, every slice's outlines in pixels "
                  "and Mpc, picks, extrema, stretched ellipses (lamina explore voids)", lambda: t_voids(TMP), required=True)
    words.check("the inspector's texts of a void", lambda: t_words(TMP), required=True)
    answers.check("the block size for a void search", lambda: t_applicable(TMP), required=True)
    words.check("a void search's time, from the searches before", lambda: t_search_time(TMP), windows=None, required=True)
    check("the memory asked for before a search is what the search takes", lambda: t_memory(TMP), required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
