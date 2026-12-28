"""The Explore map's presets "Caustic skeleton" and "Tides around voids", and the two Overlays rows they tick
(src/app/explore_preset_overlays.cc, src/analysis/slice_marks.cc), driven offscreen on a small box made here:
  * the skeleton: its lines and dots are where NumPy cuts every triangle and filament of lamina skeleton-mesh with the
    plane, on each axis, at the box's edges and at another smoothing; nothing folded yet is said;
  * the tides: every bar is the first eigenvector of the traceless Hessian of NumPy's own potential, projected on the
    slice, as long as its eigenvalue; also from an averaged grid, and on a finer lattice in a magnified view; across a wall,
    towards a void outside it, around a halo;
  * the rows and the menu: grey with the reason (no initial conditions, a comparison, a 2D output, only a part of a box),
    remembered, 'none' puts the picture back, freed for a job and made again, asked for where memory is short, there once
    the initial conditions are chosen;
  * saved figures: the app's own drawer and the script draw the same lines, dots and key.
Usage:  python3 tests/py_lamina_explore_marks_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_marks_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
NP, N, BOX, H0 = 48, 96, 60.0, 0.6774            # particles and cells a side
SIM = TMP / "data" / "Waves-Dark"
ROOT, EARLY = (SIM / f"snapdir_{k:03d}" / "ps_output" for k in (1, 0))
BARE, SMALL, SHAPES, FLAT = (TMP / "data" / d / "ps_output" for d in ("Bare", "Small", "Shapes", "Flat"))
AXES = ((1, 2), (0, 2), (0, 1))                  # the axes a slice across x, y, z shows, across and up
RUNNING = []                                     # (the stand-in of t_little_memory: no other run of this computer counts)
# the colours of explore_preset_overlays.cc
WALL, SWALLOWTAIL, UMBILIC = (224, 60, 50), (47, 125, 225), (31, 174, 91)
TIDES = ((240, 157, 84), (235, 112, 37), (214, 74, 9), (171, 40, 2))      # under a quarter, a half, the whole of a strong one, over


# ------------------------------------------------------------------------------------------------- the box
def growth(a, om=0.3089):
    """The linear growth of a flat universe, D(1) = 1."""
    def integral(x):
        s = np.linspace(0, 1, 20001)[1:]
        ap = x * s * s
        e = np.sqrt(om / ap ** 3 + 1 - om)
        return np.sum(2 * x * s / (ap * e) ** 3) / 20000
    e = np.sqrt(om / a ** 3 + 1 - om)
    return e * integral(a) / integral(1.0)


def snapshot(path, x, ids, z):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["Redshift"], h["HubbleParam"], h["Time"] = BOX * 1000.0, z, H0, 1 / (1 + z)
        h["HFreeUnits"], h["Omega0"], h["OmegaLambda"] = H0, 0.3089, 0.6911
        h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, len(ids), 0, 0, 0, 0], np.int64)
        h["MassTable"] = np.array([0, 0.5, 0, 0, 0, 0])
        h["NumFilesPerSnapshot"] = 1
        f["PartType1/Coordinates"] = (np.mod(x, BOX) * 1000).astype(np.float64)
        f["PartType1/Velocities"] = np.zeros_like(x, np.float32)
        f["PartType1/ParticleIDs"] = ids


def output(root, rho, z=0.0, dim=3, box=None):
    root.parent.mkdir(parents=True, exist_ok=True)
    root.with_name("ps_output.a_den").write_bytes(rho.astype(np.float32).tobytes())
    root.with_name("ps_output.gui.json").write_text(json.dumps(
        {"estimator": "ps", "box_mpc": box or [0, BOX] * dim, "dim": dim, "redshift": z}))


def build():
    """Three crossed waves of matter, bent, so that all of a skeleton is there (walls that end, both kinds of filament), at
    z = 0 and long before; densities of many waves; a wall, a void and a halo."""
    rng = np.random.default_rng(3)
    q = (np.indices((NP,) * 3).reshape(3, -1).T + 0.5) * BOX / NP
    k = 2 * np.pi / BOX
    s = np.zeros_like(q)
    for amp, n, turn in ((1.6, (1, 0, 0), 1.9), (1.2, (0, 1, 0), 2.4), (1.2, (1, 1, 0), 0.9), (0.8, (0, 1, 1), 0.3)):
        n = np.array(n, float)
        s -= amp / k / (n @ n) * np.sin(k * (q @ n) - turn)[:, None] * n
    ids = rng.permutation(NP ** 3).astype(np.uint64) + np.uint64(1)
    snapshot(SIM / "combined_ics.hdf5", q + growth(1 / 200.0) * s, ids, 199.0)
    snapshot(SIM / "snapdir_001" / "combined_001.hdf5", q + s, ids, 0.0)
    snapshot(SIM / "snapdir_000" / "combined_000.hdf5", q + growth(0.1) * s, ids, 9.0)
    w = np.fft.fftfreq(N, BOX / N) * 2 * np.pi
    k2 = w[:, None, None] ** 2 + w[None, :, None] ** 2 + w[None, None, : N // 2 + 1] ** 2
    k2[0, 0, 0] = 1
    amp = np.fft.rfftn(rng.standard_normal((N,) * 3)) * k2 ** -0.8 * np.exp(-0.5 * k2 * 0.8 ** 2)
    amp[0, 0, 0] = 0
    g = np.fft.irfftn(amp, (N,) * 3, axes=(0, 1, 2))
    rho = np.exp(1.2 * g / g.std())
    output(ROOT, rho)
    output(EARLY, np.exp(0.2 * g / g.std()), 9.0)
    output(BARE, rho)
    output(SMALL, np.tile(rho[::2, ::2, ::2], (2, 2, 2)))
    x = (np.indices((N,) * 3) + 0.5) * BOX / N
    far = lambda c: sum(((x[a] - c[a] + BOX / 2) % BOX - BOX / 2) ** 2 for a in range(3))      # noqa: E731
    shapes = 1 - 0.9 * np.exp(-0.5 * far((40, 15, 30)) / 3 ** 2) + 30 * np.exp(-0.5 * far((40, 45, 30)) / 1.0 ** 2)
    shapes += 0.4 * np.exp(-0.5 * (x[0] - 10) ** 2 / 1.0 ** 2)
    output(SHAPES, shapes)
    output(FLAT, rho[:, :, 5], dim=2)
    return rho.astype(np.float32).astype(float), shapes.astype(np.float32).astype(float)


RHO, WVH = build()


def lamina(*args):
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")
    p = subprocess.run([str(LAMINA), *map(str, args)], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


def run(*args, env=None):
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    p = subprocess.run([str(APP), *map(str, args)], capture_output=True, text=True, timeout=900,
                       env=plain_env(TMP, RUNNING, LAMINA_REPO=REPO, LAMINA_ANALYSIS_CACHE=TMP / "cache", **(env or {})))
    assert p.returncode == 0, (p.stdout + p.stderr)[-2000:]
    return p.stdout


def steps(*st, root=ROOT, dirs=(), env=None):
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(root)}, *st]}))
    out = json.loads(run("--root", TMP / "none", *(x for d in (*(r.parent for r in (ROOT, EARLY, BARE, SMALL, SHAPES, FLAT)), *dirs) for x in ("--dir", d)),
                         "--explore-steps", f, env=env))
    assert out[0].get("selected"), str(out[0])[:300]
    return out[1:]


def dumps(d):
    return [x for x in d if "outputs" in x]


def bundle(name):
    d = TMP / "figures" / name
    d.mkdir(parents=True, exist_ok=True)
    return {"save_bundle": {"dir": str(d), "options": {}}}


def rgb(colour):
    return tuple(int(round(255 * v)) for v in colour)


def marks(name):
    """What a saved figure's data has over its map: the plane, and the marks in Mpc."""
    f = json.loads((TMP / "figures" / name / "figure.json").read_text())
    a = "xyz".index(f["slice"]["name"])
    return f["slice"]["pos"], a, f["panels"][0]["overlay"]["marks"], f


# ------------------------------------------------------------------------------------------------- the skeleton
def mesh(smoothing, snap=None):
    import h5py
    out = TMP / f"mesh_{smoothing}.hdf5"
    lamina("skeleton-mesh", snap or SIM / "snapdir_001" / "combined_001.hdf5", "--ics", SIM / "combined_ics.hdf5", "--box-mpc", BOX,
           "--smoothing", smoothing, "-o", out)
    with h5py.File(out, "r") as f:
        return {k: f[k][()].astype(float) for k in ("Corners", "Triangles", "Swallowtail", "Umbilic")}


def images(p):
    """Points or lines (.., 2) in every neighbouring box."""
    return np.concatenate([p + np.array([i, j]) * BOX for i in (-1, 0, 1) for j in (-1, 0, 1)])


def cut(m, axis, at):
    """Every triangle, and every piece of a filament, cut with the plane: lines (n, 2, 2) and two sets of points, in Mpc."""
    rest = list(AXES[axis])
    x = m["Corners"].reshape(-1, 3)[m["Triangles"].astype(int).reshape(-1, 3)] * BOX
    x[:, 1:] -= BOX * np.round((x[:, 1:] - x[:, :1]) / BOX)
    lines = []
    for shift in (-BOX, 0, BOX):
        h = x[..., axis] + shift - at
        some = (h < 0).any(1) & (h >= 0).any(1)
        t, h = x[some], h[some]
        ends = [np.where(((h[:, i] < 0) != (h[:, j] < 0))[:, None], t[:, i] + (h[:, i] / np.where(h[:, i] == h[:, j], 1, h[:, i] - h[:, j]))[:, None]
                         * (t[:, j] - t[:, i]), np.nan) for i, j in ((0, 1), (1, 2), (2, 0))]
        e = np.stack(ends, 1)[..., rest]
        lines.append(e[~np.isnan(e[..., 0])].reshape(-1, 2, 2))
    points = []
    for k in ("Swallowtail", "Umbilic"):
        p, found = m[k].reshape(-1, 2, 3) * BOX, []
        for shift in (-BOX, 0, BOX):
            h = p[..., axis] + shift - at
            on = (h[:, 0] < 0) != (h[:, 1] < 0)
            a, b, h = p[on, 0], p[on, 1], h[on]
            found.append((a + (h[:, 0] / (h[:, 0] - h[:, 1]))[:, None] * (b - a))[:, rest])
        p = images(np.concatenate(found))
        points.append(p[((p >= 0) & (p <= BOX)).all(1)])
    return images(np.concatenate(lines)), *points


def along(lines, step=0.1):
    """Points along lines, and those inside the picture."""
    p = np.concatenate([a + np.linspace(0, 1, int(np.hypot(*(b - a)) / step) + 2)[:, None] * (b - a) for a, b in lines])
    return p[((p >= -1e-9) & (p <= BOX + 1e-9)).all(1)]


def off(p, lines):
    """How far each point is from the nearest of the lines."""
    d = np.full(len(p), np.inf)
    for a, b in lines:
        t = np.clip((p - a) @ (b - a) / max(((b - a) ** 2).sum(), 1e-30), 0, 1)
        d = np.minimum(d, np.hypot(*(p - a - t[:, None] * (b - a)).T))
    return d


def ordered(p):
    p = np.asarray(p, float).reshape(-1, 2)
    return p[np.lexsort(np.round(p, 5).T)]


def t_skeleton():
    """The preset's lines and dots against NumPy's cut of the same mesh; the lines bend no less than a thirtieth of its cells."""
    st, seen = [{"set": {"map_preset": "caustic_skeleton"}}], []
    for j, (axis, index, smoothing) in enumerate(((2, 48, 0), (2, 0, 0), (1, 95, 0), (0, 40, 0), (0, 41, 3.0))):
        st += [{"set": {"axis": axis, "index": index, **({"skeleton_smooth": smoothing} if smoothing else {})}}, bundle(f"skeleton{j}")]
    d = steps(*st, {"dump": True})
    assert dumps(d)[0]["presets"]["on"] == "caustic_skeleton", dumps(d)[0]["presets"]
    meshes = {}
    for j in range(5):
        at, axis, over, f = marks(f"skeleton{j}")
        s = float(dict(f["overlay_words"])["marks"].removeprefix("caustic skeleton at ").removesuffix(" Mpc"))
        assert s == (3.0 if j == 4 else 2.0) and len(over) == 1, (s, len(over))
        m = meshes[s] = meshes.get(s) or mesh(s)
        lines, *dots = cut(m, axis, at)
        got = np.array(over[0]["lines"][0]["segs"]).reshape(-1, 2, 2)
        assert ((got >= -1e-9) & (got <= BOX + 1e-9)).all(), (got.min(), got.max())
        near = lines[((lines.max(1) >= -1) & (lines.min(1) <= BOX + 1)).all(1)]
        there, back = off(along(near), got).max(), off(along(got), near).max()
        cell = BOX / max(16.0, 6 * BOX / s)                          # (about: kNodesPerLength of caustic_skeleton.cc)
        assert there < 0.05 * cell and back < 0.05 * cell, (j, there, back, cell)
        assert len(got) < 0.6 * len(near), (len(got), len(near))
        key = {k[2]: k[0] for k in over[0]["key"]}
        had = {k: p["at"] for k, p in zip([k[2] for k in over[0]["key"] if k[1] == "o"], over[0]["dots"])}
        for name, p in zip(("filament (swallowtail)", "filament (umbilic)"), dots):
            assert (name in key) == (len(p) > 0), (name, key, len(p))
            assert np.shape(ordered(had.get(name, []))) == p.shape and np.allclose(ordered(had.get(name, [])), ordered(p), atol=1e-5), (j, name, p)
            seen += [name] * len(p)
    assert seen.count("filament (swallowtail)") > 3 and "filament (umbilic)" in seen, seen
    return f"{len(got)} pieces of line, {len(seen)} dots"


def t_not_folded():
    """Long before: nothing has folded, and the row says so; the map stays as it is. The status line says it too, on every
    page, until the preset ends or something is drawn."""
    on, off, again, later = dumps(steps({"set": {"map_preset": "caustic_skeleton"}}, {"dump": True}, {"set": {"map_preset": ""}}, {"dump": True},
                                        {"set": {"map_preset": "caustic_skeleton"}}, {"dump": True}, {"select": str(ROOT)}, {"dump": True}, root=EARLY))
    d = on["marks"]["skeleton"]
    assert d["there"] and d["note"] == "nothing has folded yet at 2 Mpc" and d["lines"] == [], d
    assert on["status_bar"] == "Caustic skeleton: nothing has folded yet at 2 Mpc" and off["status_bar"] == "", (on["status_bar"], off["status_bar"])
    assert again["status_bar"] == on["status_bar"] and later["status_bar"] == "" and later["marks"]["skeleton"]["lines"], (again["status_bar"], later["status_bar"])
    # (the row ticked by hand before, so also after: its note stays, not the preset's words)
    on, off = dumps(steps({"set": {"skeleton": True}}, {"set": {"map_preset": "caustic_skeleton"}}, {"select": str(EARLY)}, {"dump": True},
                          {"set": {"map_preset": ""}}, {"dump": True}))
    assert on["status_bar"] == "Caustic skeleton: nothing has folded yet at 2 Mpc" and off["status_bar"] == "", (on["status_bar"], off["status_bar"])
    assert off["marks"]["skeleton"]["on"] and off["marks"]["skeleton"]["note"] == "nothing has folded yet at 2 Mpc", off["marks"]["skeleton"]


# ------------------------------------------------------------------------------------------------- the tides
def tensor(rho, smoothing):
    """k_a k_b / k^2 of the smoothed contrast, its trace taken out, on the cells (n, n, n, 3, 3)."""
    n = len(rho)
    w = np.fft.fftfreq(n, BOX / n) * 2 * np.pi
    k = np.meshgrid(w, w, w[: n // 2 + 1], indexing="ij")
    k2 = sum(a * a for a in k)
    k2[0, 0, 0] = 1
    d = np.fft.rfftn(rho / rho.mean() - 1) * np.exp(-0.5 * k2 * smoothing ** 2)
    d[0, 0, 0] = 0
    t = np.array([[np.fft.irfftn(d * (k[a] * k[b] / k2 - (a == b) / 3), (n,) * 3, axes=(0, 1, 2)) for b in range(3)] for a in range(3)])
    return np.moveaxis(t, (0, 1), (3, 4))


def at_places(t, x):
    """The tensor at places (Mpc), by cubic splines between the cells' centres."""
    from scipy.ndimage import map_coordinates
    u = (np.asarray(x) / (BOX / len(t)) - 0.5).T
    return np.stack([[map_coordinates(t[..., a, b], u, order=3, mode="grid-wrap") for b in range(3)] for a in range(3)]).transpose(2, 0, 1)


def compare_bars(name, rho, within, some=0.9):
    """Each bar of a saved figure's data against NumPy's: its middle, its direction and its length (in Mpc), but for places
    where two directions are compressed alike ('some': the others are more than this)."""
    pos, axis, over, f = marks(name)
    s = float(dict(f["overlay_words"])["marks"].removeprefix("tides at ").removesuffix(" Mpc"))
    rest = list(AXES[axis])
    b = np.concatenate([np.array(line["segs"]).reshape(-1, 2, 2) for line in over[-1]["lines"]])
    ink = np.concatenate([[TIDES.index(rgb(line["colour"]))] * len(line["segs"]) for line in over[-1]["lines"]])
    text, length = over[-1]["key"][0][2:4]
    per = length / float(text.removeprefix("tidal compression "))                       # the length of a strength of 1
    x = np.zeros((len(b), 3))
    x[:, rest], x[:, axis] = b.mean(1), pos
    t = tensor(rho, s)
    w, v = np.linalg.eigh(at_places(t, x))
    gaps = np.diff(np.unique(np.round(x[:, rest[0]], 6)))
    apart = np.median(gaps)
    want = v[:, rest, 2] * np.minimum(per * w[:, 2], 1.5 * apart)[:, None]
    got = b[:, 1] - b[:, 0]
    want *= np.where((want * got).sum(1) < 0, -1, 1)[:, None]
    err, clear = np.hypot(*(want - got).T) / apart, w[:, 2] - w[:, 1] > 0.05 * np.percentile(w[:, 2], 95)
    assert clear.mean() > some and err[clear].max() < within, (name, clear.mean(), err[clear].max(), np.median(err))
    strong = np.percentile(np.linalg.eigvalsh(t[1::3, 1::3, 1::3])[..., 2], 95)
    assert abs(per * strong / (1.25 * apart) - 1) < 0.05, (per * strong, apart)              # 1 in 20 is a longest bar or more
    part = per * w[:, 2] / (1.25 * apart)
    sure = np.abs(part[:, None] / (0.25, 0.5, 1) - 1).min(1) > 0.05
    assert (ink == np.digitize(part, (0.25, 0.5, 1)))[sure].all(), "a bar's ink is not its strength's"
    return apart, x[:, rest], got


def t_tides():
    """The preset's bars: on three axes, for another smoothing, from an averaged grid, and in a magnified view."""
    st = [{"set": {"map_preset": "tides"}}, {"set": {"axis": 2, "index": 48}}, {"dump": True}, bundle("tides0")]
    for j, (axis, index, smoothing) in enumerate(((1, 95, 2.3), (0, 0, 4.0), (0, 30, 13.0))):
        st += [{"set": {"axis": axis, "index": index, "tides_smooth": smoothing}}, bundle(f"tides{j + 1}")]
    d = steps(*st, {"set": {"tides_smooth": 2.3}}, {"zoom_view": 3}, {"dump": True}, bundle("tides4"), {"set": {"cmap": "magma"}}, bundle("dark"))
    first, last = dumps(d)
    assert first["presets"]["on"] == "tides" and first["marks"]["tides"]["smoothing"] == 2.3, first["marks"]         # twice 60 / 51.2
    assert first["voids"]["ticked"] and sum(first["marks"]["tides"]["lines"]) == 36 ** 2, first["marks"]
    for j in range(4):                       # (at 13 Mpc on 48^3 averages of 2^3 cells)
        apart, x, _ = compare_bars(f"tides{j}", RHO, 0.02)
        assert abs(apart - BOX / 36) < 1e-6 and len(x) == 36 ** 2, (apart, len(x))
    apart, x, _ = compare_bars("tides4", RHO, 0.02)
    view = marks("tides4")[3]["view"]
    assert abs(apart - BOX / 108) < 1e-6 and 36 ** 2 <= len(x) <= 39 ** 2, (apart, len(x), view)       # 36 over what is shown, always
    assert np.allclose(np.mod(x * 108 / BOX, 1), 0.5, atol=1e-5), "the bars' places move with the view"
    assert sum(last["marks"]["tides"]["lines"]) == len(x), last["marks"]["tides"]
    light, dark = ([r[6:] for r in marks(name)[3]["panels"][0]["overlay"]["voids"]["rings"]] for name in ("tides0", "dark"))
    assert light and all(r == [2, True] for r in light), light                               # the voids dark on a light map, wider
    assert dark and not any(dark), dark                                                     # and white on a dark one


def largest(root):
    """The spheres of lamina's distinct voids out to where the mean density inside is a fifth of the cosmic one, the largest first,
    each 0.8 times their two radii or more from those before it: rows, radii, centres."""
    c = json.loads(lamina("voids", f"{root}.a_den", "--json", "--cache-dir", TMP / "voids").splitlines()[-1])
    r = np.array([np.nan if x is None else x for x in c["raw08_mpc"]], float)
    x, rows = np.array(c["centres_mpc"]), []
    for k in np.argsort(-np.nan_to_num(r), kind="stable"):
        d = np.abs(x[rows] - x[k])
        if r[k] > 0 and c["distinct"][k] and (np.linalg.norm(np.minimum(d, BOX - d), axis=-1) >= 0.8 * (r[k] + r[rows])).all():
            rows.append(int(k))
    return rows, r, x


def t_void_sizes():
    """The preset's voids: the largest spheres of delta = -0.8 that hardly overlap, as large as lets a slice cut six (the same matter
    at half the size, eight times over: smaller ones); a radius typed stays; those of the ellipsoids where most are not so empty."""
    d = dumps(steps({"set": {"map_preset": "tides"}}, {"dump": True}, {"set": {"axis": 2, "index": 70}}, {"dump": True}, {"select": str(SMALL)}, {"dump": True},
                    {"set": {"void_rmin": 3.0}}, {"dump": True}, {"set": {"void_rmin": 5.0}}, {"select": str(ROOT)}, {"dump": True}, {"select": str(EARLY)}, {"dump": True}))
    assert all(x["presets"]["on"] == "tides" and row(x, "tides")["smoothing"] == 2.3 for x in d), [x["presets"]["on"] for x in d]
    first, other, small, few, typed, early = [x["voids"] for x in d]
    assert not any(v["overlay"]["ellipses"] for v in (first, other, small, few, typed, early)), "ellipsoids"
    cut = []
    for (v, root), at in zip(((first, ROOT), (other, ROOT), (small, SMALL), (typed, ROOT)), (d[0], d[1], d[2], d[4])):
        (rows, r, x), axis, index = largest(root), at["map"]["axis"], at["map"]["index"]
        assert set(v["rows"]) <= set(rows) and len(v["rows"]) == sum(r[k] >= min(r[j] for j in v["rows"]) - 1e-9 for k in rows), (v["rows"], rows)
        if v is not typed:
            across = 2 * r[v["rows"]].sum() / BOX
            assert 6 <= across < 9 or v is not small and len(v["rows"]) == len(rows), across     # (the slices' mean number of them)
        off = np.abs(x[:, axis] - (index + 0.5) * BOX / N)
        want = {k: np.sqrt(r[k] ** 2 - h ** 2) * N / BOX for k in v["rows"] if (h := min(off[k], BOX - off[k])) < r[k]}
        got = {c[4]: c[2] for c in v["overlay"]["circles"]}
        assert got.keys() <= want.keys() and all(abs(got[k] - want[k]) < 1e-3 for k in got) and all(want[k] < 2 for k in want.keys() - got.keys()), (got, want)
        cut.append(len(got))
    for v, root, least in ((few, SMALL, 3), (typed, ROOT, 5)):
        rows, r, _ = largest(root)
        assert set(v["rows"]) == {k for k in rows if r[k] >= least} != set(rows), (least, len(v["rows"]), len(rows))
    assert early["rows"] and early["overlay"]["circles"], early["note"]
    assert [v["shape"] for v in (first, small, early)] == ["largest spheres of δ = −0.8"] * 2 + ["largest spheres of R_ell"], (first["shape"], early["shape"])
    # a click on one: the radius of its circle in the line under the map and in its details
    (cx, cy, _, _, k), r = max(first["overlay"]["circles"], key=lambda c: c[2]), largest(ROOT)[1]
    d = dumps(steps({"set": {"map_preset": "tides"}}, {"click": [cx, cy]}, {"dump": True}))[0]
    assert d["void_chosen"]["line"].startswith(f"<b>void {k}</b> · δ = −0.8 radius {r[k]:.2f} Mpc"), d["void_chosen"]
    assert f"{r[k]:.2f} Mpc (δ = −0.8, unsmoothed density)" in d["voids"]["info"], d["voids"]["info"]
    return f"{len(first['rows'])} and {len(small['rows'])} voids, {cut} on the slices"


def t_which_way():
    """Across a wall, towards a void outside it, around a halo."""
    steps({"set": {"tides": True, "axis": 2, "index": 48, "tides_smooth": 1.5}}, bundle("way"), root=SHAPES)
    apart, x, b = compare_bars("way", WVH, 0.02, some=0.03)
    size = np.hypot(*b.T)
    b = b / size[:, None]
    wall = np.abs(x[:, 0] - 10) < 1
    assert wall.sum() > 30 and np.abs(b[wall, 0]).min() > 0.99, np.abs(b[wall, 0]).min()
    for c, lo, hi, sign in (((40, 15), 8, 11, 1), ((40, 45), 4, 7, -1)):
        d = x - c
        r = np.hypot(*d.T)
        on = (r > lo) & (r < hi) & (size > 0.3 * apart)              # (a short one points out of the slice)
        toward = np.abs((d[on] / r[on, None] * b[on]).sum(1))
        assert on.sum() > 7 and (np.percentile(toward, 10) > 0.9 if sign > 0 else np.percentile(toward, 90) < 0.35), (c, on.sum(), np.percentile(toward, (10, 50, 90)))


# ------------------------------------------------------------------------------------------------- the rows, the menu
def row(d, name):
    return d["marks"][name]


def menu(d):
    return {k: (text, on) for k, text, on in d["presets"]["map"]}


def t_reasons():
    """What cannot be had is grey, with the reason; back on the first output both are drawn again."""
    d = dumps(steps({"set": {"skeleton": True, "tides": True}}, {"dump": True}, {"select": str(BARE)}, {"dump": True}, {"select": str(FLAT)}, {"dump": True},
                    {"select": str(ROOT)}, {"set": {"compare": str(EARLY)}}, {"dump": True}, {"set": {"compare": ""}}, {"dump": True},
                    {"set": {"grid_toggle": True}}, {"dump": True}))
    both, bare, flat, compared, again, grid = d
    for x in (both, again):
        assert row(x, "skeleton")["enabled"] and row(x, "skeleton")["lines"] and row(x, "tides")["enabled"] and row(x, "tides")["lines"], x["marks"]
        assert x["mark_layers"] == 2 and menu(x)["caustic_skeleton"] == ("Caustic skeleton", True), menu(x)
    assert menu(bare)["caustic_skeleton"] == ("Caustic skeleton (needs the snapshot)", False), menu(bare)
    assert menu(bare)["tides"] == ("Tides around voids", True) and bare["mark_layers"] == 1, menu(bare)
    assert not row(bare, "skeleton")["enabled"] and row(bare, "skeleton")["tip"].endswith("needs the snapshot"), row(bare, "skeleton")
    assert menu(flat)["tides"] == ("Tides around voids (needs a 3D output)", False) and flat["mark_layers"] == 0, menu(flat)
    assert not row(flat, "tides")["enabled"] and not row(flat, "skeleton")["enabled"], flat["marks"]
    for x, word in ((compared, "comparison"), (grid, "figure grid")):
        assert x["mark_layers"] == 0, (word, x["mark_layers"])
        assert not row(x, "tides")["enabled"] and word in row(x, "tides")["tip"] and not row(x, "skeleton")["enabled"], x["marks"]


def t_presets_and_state():
    """'none' puts back the picture that was there; a hand change of what the picture needs ends the preset; the state brings
    back the ticks, the smoothing lengths and the preset."""
    look = lambda x: (x["map"]["cmap"], x["map"]["log"], x["map"]["smooth_mpc"], x["voids"]["ticked"], row(x, "skeleton")["on"], row(x, "tides")["on"])  # noqa: E731
    d = steps({"set": {"smooth": 0.5}}, {"dump": True}, {"set": {"map_preset": "caustic_skeleton"}}, {"dump": True}, {"set": {"map_preset": "tides"}},
              {"dump": True}, {"set": {"map_preset": ""}}, {"dump": True}, {"set": {"map_preset": "tides"}}, {"set": {"tides_smooth": 5.0}},
              {"dump": True}, {"state": True}, {"set": {"tides": False}}, {"dump": True})
    was, one, two, none, mine, ended = dumps(d)
    assert look(one) == ("gray_r", True, 0, False, True, False) and look(two) == ("gray_r", True, 0, True, False, True), (look(one), look(two))
    assert look(none) == look(was) and none["mark_layers"] == 0 and none["presets"]["on"] is None, (look(none), look(was))
    assert ended["presets"]["on"] is None and ended["mark_layers"] == 0 and look(ended) == ("gray_r", True, 0, True, False, False), look(ended)
    assert mine["presets"]["on"] == "tides" and row(mine, "tides")["smoothing"] == 5.0, row(mine, "tides")
    state = next(x["state"] for x in d if "state" in x)
    assert state["marks"] == {"skeleton": {"on": False, "smoothing": None}, "tides": {"on": True, "smoothing": 5.0}}, state["marks"]
    back = dumps(steps({"restore": state}, {"dump": True}, {"set": {"map_preset": ""}}, {"dump": True}))
    assert back[0]["presets"]["on"] == "tides" and row(back[0], "tides")["smoothing"] == 5.0 and back[0]["mark_layers"] == 1, back[0]["marks"]
    assert back[1]["mark_layers"] == 0 and look(back[1]) == look(was), (look(back[1]), look(was))
    # chosen on a comparison: that is left, and comes back with 'none'
    was, on, none = dumps(steps({"set": {"compare": str(EARLY)}}, {"dump": True}, {"set": {"map_preset": "caustic_skeleton"}}, {"dump": True},
                                {"set": {"map_preset": ""}}, {"dump": True}))
    assert was["map"]["compared"] and not on["map"]["compared"] and on["mark_layers"] == 1, (on["presets"]["on"], on["mark_layers"])
    assert none["map"]["compared"] and none["mark_layers"] == 0, none["map"]["compared"]
    d = dumps(steps({"set": {"compare": str(EARLY)}}, {"set": {"map_preset": "tides"}}, {"dump": True}))[-1]
    assert not d["map"]["compared"] and d["mark_layers"] == 1 and d["voids"]["overlay"]["circles"], (d["mark_layers"], d["voids"])


def t_lost_meanwhile():
    """The preset was on in the last session, and its initial conditions are gone since: the picture that was there before it, once
    the disk has said so."""
    look = lambda x: (x["map"]["field"], x["map"]["cmap"], x["map"]["log"], x["map"]["smooth_mpc"], x["map"]["index"], x["mark_layers"], row(x, "skeleton")["on"])  # noqa: E731
    lost = TMP / "lost" / "snapdir_001" / ROOT.name
    lost.parent.mkdir(parents=True)
    for f in ROOT.parent.iterdir():
        if f.name.startswith((f"{ROOT.name}.", "combined_")):
            (lost.parent / f.name).write_bytes(f.read_bytes())
    own = {"set": {"smooth": 0.5, "cmap": "viridis"}}
    was, on = dumps(steps(own, {"state": True, "dump": True}, {"set": {"map_preset": "caustic_skeleton"}}, {"state": True, "dump": True}))
    assert on["presets"]["on"] == "caustic_skeleton" and on["mark_layers"] == 1, on["presets"]["on"]
    f, ini = TMP / "steps.json", TMP / "kept.ini"
    ini.write_text("[General]\nexplore=" + json.dumps(json.dumps(on["state"]).replace(str(ROOT), str(lost))) + "\nsetup_done=true\n")
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"state": True, "dump": True}]}))
    d = dumps(json.loads(run("--settings", ini, "--root", TMP / "none", "--dir", lost.parent, "--explore-steps", f)))[-1]
    assert d["state"]["root"] == str(lost) and menu(d)["caustic_skeleton"] == ("Caustic skeleton (needs the initial conditions)", False), menu(d)
    assert d["presets"]["on"] is None and d["state"]["preset"] is None and look(d) == look(was), (look(d), look(was))


def t_job():
    """A job that starts takes the memory: what was made is forgotten, and made again when asked for; what is being made ends,
    until it is ticked again."""
    d = dumps(steps({"set": {"skeleton": True, "tides": True}}, {"dump": True}, {"memory": "job:ps"}, {"dump": True}, {"memory": "job_end"},
                    {"set": {"index": 20}}, {"dump": True}))
    assert d[0]["mark_layers"] == 2 and d[2]["mark_layers"] == 2, [x["mark_layers"] for x in d]
    now = {"no_wait": True}
    d = dumps(steps({"set": {"skeleton": True}, **now}, {"memory": "job:grids", **now}, {"dump": True}, {"memory": "job_end"}, {"set": {"index": 20}},
                    {"dump": True}, {"set": {"skeleton": False}}, {"set": {"skeleton": True}}, {"dump": True},
                    env={"LAMINA_CACHE_DIR": TMP / "job_memory"}))
    assert [(x["mark_layers"], row(x, "skeleton")["note"]) for x in d] == [(0, "stopped for the job: tick again to start")] * 2 + [(1, "")], \
        [(x["mark_layers"], row(x, "skeleton")["note"]) for x in d]
    # its preset: that is chosen again, which has no tick
    stopped, again = dumps(steps({"set": {"map_preset": "caustic_skeleton"}, **now}, {"memory": "job:grids", **now}, {"memory": "job_end"}, {"dump": True},
                                 {"press": "map_preset"}, {"dump": True}, env={"LAMINA_CACHE_DIR": TMP / "job_memory_2"}))
    assert (stopped["mark_layers"], stopped["status_bar"]) == (0, "Caustic skeleton: stopped for the job: choose the preset again"), stopped["status_bar"]
    assert (again["presets"]["on"], again["mark_layers"], again["status_bar"]) == ("caustic_skeleton", 1, ""), (again["mark_layers"], again["status_bar"])


def t_little_memory():
    """Too little memory is said, for a later try; beside a run the skeleton is asked for once: No is good until it is ticked again."""
    again = [{"set": {"skeleton": False}}, {"set": {"skeleton": True}}, {"dump": True}]
    short = steps({"set": {"skeleton": True}}, {"dump": True}, *again, env={"LAMINA_FREE_GB": "0.5", "LAMINA_CACHE_DIR": TMP / "kept_memory"})
    for x in dumps(short):
        assert row(x, "skeleton")["note"].startswith("needs ") and row(x, "skeleton")["note"].endswith(", 0.5 GB free"), row(x, "skeleton")
    if sys.platform == "win32" or not shutil.which("pgrep"):
        return
    exe = TMP / "fake_run" / "PS-DTFE"
    exe.parent.mkdir(exist_ok=True)
    shutil.copy(shutil.which("sleep"), exe)
    if sys.platform == "darwin":        # macOS kills a copy of a system program unless it is signed again (ad hoc)
        subprocess.run(["codesign", "-f", "-s", "-", str(exe)], check=True, capture_output=True)
    going = subprocess.Popen([str(exe), "600"])
    RUNNING.append(going.pid)
    try:
        d = steps({"heavy": False, "open": 200}, {"set": {"skeleton": True}}, {"dump": True}, {"set": {"index": 20}}, {"dump": True},
                  {"heavy": True}, *again, env={"LAMINA_FREE_GB": "4.1", "LAMINA_CACHE_DIR": TMP / "kept_memory"})
    finally:
        going.terminate()
        going.wait()
        RUNNING.clear()
    no, still, yes = dumps(d)
    for x in (no, still):
        assert row(x, "skeleton")["note"] == "not started beside the run: tick again to start" and x["mark_layers"] == 0, row(x, "skeleton")
    asked = [x["asked_heavy"] for x in d if "asked_heavy" in x]
    assert len(asked) == 2 and all(a.startswith("Caustic skeleton: ") for a in asked), asked
    assert row(yes, "skeleton")["note"] == "" and yes["mark_layers"] == 1, row(yes, "skeleton")


def t_other_file():
    """Initial conditions chosen by hand: the row and the preset can be had at once, also after the settings were restored."""
    start = TMP / "apart" / "start.hdf5"
    start.parent.mkdir(exist_ok=True)
    shutil.copy(SIM / "combined_ics.hdf5", start)
    alone = TMP / "alone" / "Waves" / "snapdir_001" / "ps_output"
    output(alone, RHO)
    shutil.copy(SIM / "snapdir_001" / "combined_001.hdf5", alone.parent)
    side = alone.with_name("ps_output.gui.json")
    side.write_text(json.dumps(dict(json.loads(side.read_text()), input_file=str(alone.parent / "combined_001.hdf5"), input_type=105)))
    d = steps({"dump": True}, {"ics": str(start)}, {"set": {"map_preset": "caustic_skeleton"}}, {"dump": True}, {"state": True}, root=alone, dirs=[alone.parent])
    before, there = dumps(d)
    assert menu(before)["caustic_skeleton"] == ("Caustic skeleton (needs the initial conditions)", False), menu(before)
    assert menu(there)["caustic_skeleton"][1] and there["presets"]["on"] == "caustic_skeleton" and row(there, "skeleton")["lines"], there["presets"]
    state = next(x["state"] for x in d if "state" in x)
    back = dumps(steps({"restore": state}, {"dump": True}, root=alone, dirs=[alone.parent]))[0]
    assert back["presets"]["on"] == "caustic_skeleton" and back["mark_layers"] == 1, (back["presets"], row(back, "skeleton"))


# ------------------------------------------------------------------------------------------------- saved figures
def ink(path, colour, within=60):
    """How much of a picture is of about this colour."""
    from PIL import Image
    return (np.abs(np.asarray(Image.open(path).convert("RGB")).astype(int) - colour).sum(-1) < within).mean()


def t_figures():
    """The app's own drawer and the script: as much of each colour, at the same places."""
    draw = TMP / "drawn"
    draw.mkdir(exist_ok=True)
    out = []
    for name, colours in (("skeleton0", (WALL, SWALLOWTAIL, UMBILIC)), ("tides0", TIDES[2:]), ("tides4", TIDES[2:])):
        folder = TMP / "figures" / name
        if not (folder / "figure.json").exists():
            raise Skip("the checks before made no figure")
        run("--draw-figure", folder, draw / f"{name}_app.png")
        p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_explore_figure.py"), str(folder), str(draw / f"{name}_py.png")],
                           capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stderr[-2000:]
        has = {rgb(m["colour"]) for o in marks(name)[2] for m in o["lines"] + o["dots"]}
        for c in (c for c in colours if c in has):
            a, b = (ink(draw / f"{name}_{who}.png", c) for who in ("app", "py"))
            assert a > 5e-5 and 0.7 < a / b < 1.4, (name, c, a, b)
            out.append(f"{a / b:.2f}")
    assert len(out) >= 4, out
    return "the app's ink over the script's: " + ", ".join(out)


if __name__ == "__main__":
    for t in (t_skeleton, t_not_folded, t_tides, t_void_sizes, t_which_way, t_reasons, t_presets_and_state, t_lost_meanwhile, t_job, t_little_memory,
              t_other_file, t_figures):
        if len(sys.argv) > 1 and t.__name__ not in sys.argv[1:]:
            continue
        check(t.__name__, t)
    raise SystemExit(summary())
