"""The figure grid's panels with places of their own, and the two presets made of them (src/app/explore_preset_grids.cc,
explore_grid_ui.cc: GridPlace, GridLevel), on a small run made here: eight snapshots of voids that move and grow, one over
the box's edge, two of which merge and one of which is filled again.
  * Void through time: at most six redshifts, evenly in the scale factor, the one shown among them; each panel centred on
    the void where it is then (the known tracks), one window; the values are the grids' own cells, wrapped (numpy), also of
    a slab, smoothed and with the slice moved; the circle's radius holds a fifth of the mean density (numpy), none where
    the void never was so empty; the line lies where the number of streams is 2; "merged" and "collapsed";
  * One void, six fields: the same cells of each; the arrows are the density-weighted block means less the void's own
    velocity (numpy); the fixed ranges, from 1.5 f a H worked out here;
  * the readout says the true place and value of a cell beyond the box's edge;
  * the saved figure: its values and axes, by the app and by plot_explore_figure.py alike; full resolution pixel for pixel;
  * a void clicked on the map is the page's; a row changed by hand ends the preset; none puts back what was there; the
    state brings it back; a run without the data greys it and says why;
  * a job that starts ends the search for the voids' fates, which the page says; the picture says what it waits for.
Usage:  python3 tests/py_lamina_explore_grid_places_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import re
import site
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_grid_places_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
N, BOX, NP = 48, 60.0, 40                   # cells and particles a side, Mpc
CELL = BOX / N
OM, HUB = 0.3089, 0.6774
A = [0.25, 0.3, 0.4, 0.52, 0.6, 0.7, 0.85, 1.0]          # the snapshots' scale factors
SIM = TMP / "data" / "Voids-Dark"
ROOT = [SIM / f"snapdir_{k:03d}" / "ps_output" for k in range(len(A))]
LONE = TMP / "lone" / "ps_output"            # one snapshot, its shear not stored
BARE = TMP / "bare" / "ps_output"            # one without its velocity
BULK = np.array([260.0, -180.0, 90.0])
# a void's place at a = 1, how far it moves until then from a = 0, its radius at a = 1
EDGE, LARGE, SMALL, HEIR, GUEST, FILLED = range(6)
VOIDS = {EDGE: ([58.5, 3.0, 30.0], [4.0, -3.0, 5.0], 9.0), LARGE: ([20.0, 30.0, 45.0], [0.0, 3.0, -2.0], 10.0),
         SMALL: ([38.0, 14.0, 10.0], [-3.0, 0.0, 0.0], 7.0), HEIR: ([31.0, 48.0, 22.0], [0.0, 0.0, 0.0], 12.0),
         GUEST: ([31.0, 56.5, 22.0], [0.0, 0.0, 0.0], 0.0), FILLED: ([8.0, 20.0, 50.0], [0.0, 0.0, 0.0], 0.0)}


def near(d):
    return (np.asarray(d) + BOX / 2) % BOX - BOX / 2


def track(v, a):
    c, d, _ = VOIDS[v]
    return np.array(c) + np.array(d) * (a - 1)


def radius(v, a):
    if v == HEIR:
        return 12.0 if a > 0.8 else 4.2
    if v in (GUEST, FILLED):
        return 0.0 if a > 0.8 else 4.2
    return VOIDS[v][2] * a ** 0.7


def spread(v, a):
    """How far a void's matter is from its centre, of that at a = 1."""
    return 0.5 if v == FILLED and a > 0.8 else 0.7 + 0.3 * a


def header(f, a, n):
    h = f.create_group("Header").attrs
    h["BoxSize"], h["Redshift"], h["Time"], h["HubbleParam"] = BOX * 1000, 1 / a - 1, a, HUB
    h["HFreeUnits"], h["Omega0"], h["OmegaLambda"] = HUB, OM, 1 - OM
    h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, n, 0, 0, 0, 0], np.int64)
    h["MassTable"] = np.array([0, 0.5, 0, 0, 0, 0])


def build():
    """Grids and particles of every snapshot: round voids, a fifth of the mean only from a = 0.7 on; matter that streams out."""
    import h5py
    rng = np.random.default_rng(5)
    x1 = rng.random((NP ** 3, 3)) * BOX
    ids = rng.permutation(NP ** 3).astype(np.uint64) + np.uint64(1)
    c = (np.indices((N, N, N)) + 0.5) * CELL
    fields = []
    for k, a in enumerate(A):
        rho, vel = np.full((N, N, N), 1.3), np.zeros((N, N, N, 3)) + BULK
        floor = max(0.05, 0.6 - 0.6 * a)
        for v in VOIDS:
            d = near(np.stack([c[i] - p for i, p in enumerate(track(v, a))], -1))
            far, r = np.sqrt((d ** 2).sum(-1)), radius(v, a)
            if r > 0:
                inside = floor + 0.15 * (far / r) ** 2
                rho = np.minimum(rho, inside + (1.3 - inside) / (1 + np.exp(-(far - r) / 0.8)))
                vel += (30.0 * d + 20.0 * (v + 1)) * np.exp(-0.5 * (far / r) ** 4)[..., None]
            elif v == FILLED:
                rho += 6 * np.exp(-0.5 * (far / 3) ** 2)
        rho = rho * np.exp(0.01 * rng.standard_normal(rho.shape))
        f = {"den": rho / rho.mean(), "streams": 1 + 2 * (rng.random(rho.shape) < 0.3) + 2.0 * (rho > 1.25),
             "vel": vel + rng.standard_normal(vel.shape)}
        if k in (4, 7):
            f |= {"velDiv": 60 * rng.standard_normal(rho.shape), "velShear": 40 * rng.standard_normal((*rho.shape, 5)),
                  "velVort": 20 * rng.standard_normal((*rho.shape, 3))}
        f = {n: x.astype(np.float32) for n, x in f.items()}
        x = x1.copy()
        for v in VOIDS:
            d = near(x1 - track(v, 1.0))
            own = (d ** 2).sum(1) < 7.0 ** 2
            x[own] = track(v, a) + d[own] * spread(v, a)
        turn = rng.permutation(len(ids))
        for root in [ROOT[k]] + [LONE, BARE] * (k == 7):
            root.parent.mkdir(parents=True, exist_ok=True)
            for n, y in f.items():
                if (root, n) not in ((LONE, "velShear"), (BARE, "vel")):
                    root.with_name(f"ps_output.a_{n}").write_bytes(y.tobytes())
            root.with_name("ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX] * 3, "redshift": 1 / a - 1,
                                                                        "periodic": True}))
        with h5py.File(ROOT[k].with_name(f"combined_{k:03d}.hdf5"), "w") as h:
            header(h, a, len(ids))
            h["PartType1/Coordinates"], h["PartType1/ParticleIDs"] = np.mod(x[turn], BOX) * 1000, ids[turn]
        fields.append({n: y.astype(float) for n, y in f.items()})
    return fields


F = build()


# ------------------------------------------------------------------------------------------------- the app
def steps(*st, env=None, root=None):
    for p in (LAMINA, APP):
        if not p.exists():
            raise Skip(f"./{p.name} is not built (make {p.name})")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, *([] if root else [{"select": str(ROOT[7])}, {"set": {"index": 5}}]), *st]}))
    p = subprocess.run([str(APP), "--root", str(root or TMP / "data"), "--dir", str(LONE.parent), "--dir", str(BARE.parent), "--explore-steps", str(f)], capture_output=True, text=True, timeout=600,
                       env=plain_env(TMP, **{"HOME": TMP / "home", "PYTHONUSERBASE": site.getuserbase(), "LAMINA_ANALYSIS_CACHE": TMP / "cache", **(env or {})}))
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def dumps(out):
    return [x for x in out if "outputs" in x]


def bundle(name):
    (TMP / name).mkdir(exist_ok=True)
    return {"save_bundle": {"dir": str(TMP / name), "options": {}}}


def saved(name):
    return json.loads((TMP / name / "figure.json").read_text())


TIME, SIX = {"set": {"grid_preset": "void_through_time"}}, {"set": {"grid_preset": "one_void_six_fields"}}


def at_snap(panel):
    return [str(r) for r in ROOT].index(panel["root"])


# ------------------------------------------------------------------------------------------------- numpy's own
def cut(cube, axis, index, first, m):
    """m x m cells of a slice from cell first[0], first[1] on, over the box's edge; rows along the vertical axis."""
    p = np.take(cube, index % N, axis)
    return np.take(np.take(p, np.arange(first[0], first[0] + m), 0, mode="wrap"), np.arange(first[1], first[1] + m), 1, mode="wrap")


def values(name, k):
    fig = saved(name)
    return np.load(TMP / name / fig["panels"][k]["values"]).swapaxes(0, 1)          # [vertical, horizontal], from the bottom


def places(name, dump):
    """Every panel of a page: its cells about its own centre, a window all share; the axes count from the centre."""
    fig, panels, out = saved(name), dump["grid"]["panels"], []
    half = {p["place"]["half"] for p in panels}
    assert len(half) == 1 and fig["slice"] is None, (half, fig["slice"])
    half = half.pop()
    m = round(2 * half / CELL)
    assert m % 2 == 1 and abs(m * CELL - 2 * half) < 1e-9, half
    for p, q in zip(panels, fig["panels"]):
        axis = "xyz".index((set("xyz") - {q["names"][0][0], q["names"][1][0]}).pop())
        rest = [i for i in range(3) if i != axis]
        c = np.array(p["place"]["centre"])
        first = [round((c[i] - half) / CELL) for i in rest]
        assert p["cells"] == [first[0], first[0] + m, first[1], first[1] + m] and p["index"] == int(c[axis] // CELL) % N, (p, first)
        np.testing.assert_allclose(q["ext"], [-half, half, -half, half], atol=1e-9)
        assert q["names"] == [f"{'xyz'[i]} − {'xyz'[i]}ᵥ" for i in rest], q["names"]
        out.append((p, q, axis, first, m, c))
    return out


def enclosed(k, centre, r):
    """The mean density within r of a place, from the cells' values between their centres."""
    from scipy.ndimage import map_coordinates
    u = 2 * (np.indices((40, 40, 40)).reshape(3, -1).T + 0.5) / 40 - 1
    u = u[(u ** 2).sum(1) <= 1]
    return map_coordinates(F[k]["den"], ((np.asarray(centre) + r * u) / CELL - 0.5).T, order=1, mode="grid-wrap").mean()


def streams_on_line(q, k, axis, index, c):
    """The number of streams along a panel's line, between the cells' centres."""
    from scipy.ndimage import map_coordinates
    rest = [i for i in range(3) if i != axis]
    layer = [x for x in q["overlay"]["contours"] if x["level"] is None]
    assert len(layer) == 1 and layer[0]["lines"], [x["level"] for x in q["overlay"]["contours"]]
    pts = np.concatenate([np.array(x) for x in layer[0]["lines"]]) + [c[i] for i in rest]
    inner = np.abs(pts - [c[i] for i in rest]).max(1) < q["ext"][1] - CELL
    return map_coordinates(np.take(F[k]["streams"], index, axis), (pts[inner] / CELL - 0.5).T, order=1, mode="grid-wrap")


# ------------------------------------------------------------------------------------------------- the checks
def followed(page, name, v, shown=7):
    """A page of 'Void through time' about void v: where it is at each redshift, its cells, its circle, the line."""
    d = page["grid"]
    a = [A[at_snap(p)] for p in d["panels"]]
    for p, q, axis, first, m, c in places(name, page):
        k = at_snap(p)
        # (its deepest point after smoothing, on the grid's cells)
        assert np.abs(near(c - track(v, A[k]))).max() <= 1.6 * CELL, (v, A[k], c, track(v, A[k]))
        np.testing.assert_array_equal(values(name, d["panels"].index(p)), cut(F[k]["den"], axis, p["index"], first, m))
        rings = q["overlay"]["voids"]["rings"] if q["overlay"]["voids"] else []
        assert rings or A[k] < 0.65, A[k]
        if not rings:                                               # (nowhere as empty as a fifth of the mean, or in no more than a cell)
            assert enclosed(k, c, CELL) > 0.19, (A[k], enclosed(k, c, CELL))
        else:
            (x, y, r, *_), = rings
            assert abs(x) < 1e-6 and abs(y) < 1e-6 and abs(enclosed(k, c, r) - 0.2) < 0.012, (A[k], x, y, r, enclosed(k, c, r))
        on = streams_on_line(q, k, axis, p["index"], c)
        assert len(on) > 8 and np.abs(on - 2).max() < 1e-4, np.abs(on - 2).max()
    return a


def t_time():
    """Void through time: the largest void that lives, the redshifts, its places, a slab, smoothing, another slice and axis."""
    from scipy.ndimage import gaussian_filter
    out = steps(TIME, {"dump": True}, bundle("t0"), {"set": {"thickness": 3}}, {"dump": True}, bundle("t1"),
                {"set": {"thickness": 1, "smooth": 2.0}}, {"dump": True}, bundle("t2"), {"set": {"smooth": 0.0}}, {"step": {"index": 3}}, {"dump": True}, bundle("t3"),
                {"set": {"axis": 2}}, {"dump": True}, bundle("t4"), {"set": {"snap": 4}}, {"dump": True}, bundle("t5"))
    first, slab, smooth, moved, turned, sixth = dumps(out)
    g = first["grid"]
    assert first["presets"]["on"] == "void_through_time" and not first["presets"]["waiting"] and g["layout"] == "2x3", first["presets"]
    a = followed(first, "t0", HEIR)
    # six, evenly in the scale factor: the snapshot nearest to each of 0.25, 0.4, .. 1
    assert a == [0.25, 0.4, 0.52, 0.7, 0.85, 1.0], a
    assert g["labels"] == ["z = 3.00", "z = 1.50", "z = 0.92", "z = 0.43", "z = 0.18", "z = 0.00"], g["labels"]
    r = saved("t0")["panels"][5]["overlay"]["voids"]["rings"][0][2]
    assert f"void of radius {r:.1f} Mpc at z = 0.00" in g["title"] and g["title"].endswith("line at 2 streams"), g["title"]
    assert abs(g["panels"][0]["place"]["half"] - 2 * r) <= CELL, (g["panels"][0]["place"], r)
    lo, hi = ({p[k] for p in g["panels"]} for k in ("lo", "hi"))
    assert len(lo) == len(hi) == 1, (lo, hi)
    for page, name, of in ((slab, "t1", lambda d, i: np.mean([np.roll(d, 1 - j, 0) for j in range(3)], 0)),
                           (smooth, "t2", lambda d, i: np.stack([gaussian_filter(p, 2.0 / CELL, mode="wrap", truncate=4.0) for p in d])),
                           (moved, "t3", lambda d, i: d)):
        for j, (p, q, axis, start, m, c) in enumerate(places(name, page)):
            k = at_snap(p)
            np.testing.assert_allclose(values(name, j), cut(of(F[k]["den"], p["index"]), axis, p["index"], start, m), rtol=1e-6)
    step = [(q["index"] - p["index"]) % N for p, q in zip(g["panels"], moved["grid"]["panels"])]
    assert step == [3] * 6 and "x − xᵥ = +3.8 Mpc" in moved["grid"]["title"], (step, moved["grid"]["title"])
    assert followed(turned, "t4", HEIR) == a and saved("t4")["panels"][0]["names"] == ["x − xᵥ", "y − yᵥ"], turned["grid"]["title"]
    # another snapshot: the same void, that snapshot among the panels
    a = followed(sixth, "t5", HEIR)
    assert a == [0.25, 0.4, 0.6, 0.7, 0.85, 1.0] and "at z = 0.00 " in sixth["grid"]["title"], (a, sixth["grid"]["title"])
    return f"r = {r:.2f} Mpc"


def clicked(v, a):
    """The steps that choose a void on the map: its slice, a click on its centre."""
    c = np.mod(track(v, a), BOX)
    return [{"set": {"view": "map"}}, {"set": {"voids": True, "index": int(c[0] // CELL)}}, {"click": [c[1] / CELL, N - c[2] / CELL]}]


def t_picked():
    """A void clicked on the map is the page's: one over the box's edge, the true place under the mouse; one that merges
    and one that is filled."""
    out = steps(TIME, *clicked(EDGE, 1.0), {"set": {"view": "grid"}}, {"dump": True}, bundle("p0"), {"hover": [3, 3]}, {"dump": True},
                {"set": {"snap": 4}}, *clicked(GUEST, 0.6), {"set": {"view": "grid"}}, {"dump": True}, bundle("p1"),
                *clicked(FILLED, 0.6), {"set": {"view": "grid"}}, {"dump": True}, bundle("p2"))
    edge, readout, guest, filled = dumps(out)
    followed(edge, "p0", EDGE)
    p = edge["grid"]["panels"][0]
    scale = edge["grid"]["size"][2] / p["n0"]
    i, j = (p["cells"][0] + int(3 // scale)) % N, (p["cells"][3] - 1 - int(3 // scale)) % N
    want = f"y = {(i + 0.5) * CELL:.3f}, z = {(j + 0.5) * CELL:.3f} Mpc   ·   cell ({p['index']}, {i}, {j})   ·   "
    assert readout["readout"].startswith(want), (readout["readout"], want)
    assert abs(float(readout["readout"][len(want):]) - F[0]["den"][p["index"], i, j]) < 1e-4, readout["readout"]
    assert p["cells"][0] < 0 or p["cells"][1] > N or p["cells"][3] > N, p["cells"]           # (over the edge)
    for page, name, v, word in ((guest, "p1", GUEST, "merged"), (filled, "p2", FILLED, "collapsed")):
        labels = page["grid"]["labels"]
        assert [word in x for x in labels] == [False] * 4 + [True] * 2, labels
        for p, q, axis, first, m, c in places(name, page):          # (where its own matter is, also when it is no void)
            assert np.abs(near(c - track(v, A[at_snap(p)]))).max() <= 1.6 * CELL, (word, c)
    rings = saved("p1")["panels"][5]["overlay"]["voids"]["rings"]
    x, y, r = rings[0][:3]                                          # the void it is part of now: that one's own centre
    assert np.hypot(x - (track(HEIR, 1) - track(GUEST, 1))[1], y) < 3 * CELL and r > 8, rings
    assert not saved("p2")["panels"][5]["overlay"]["voids"], "a circle about a void that is filled"


def t_job():
    """A run that starts while the voids are being followed: the page says so, the void where it is now in every panel; chosen
    again it is made."""
    ask, again = {**TIME, "no_wait": True}, ({"set": {"grid_preset": ""}}, TIME, {"dump": True})
    d = dumps(steps({"set": {"voids": True}}, ask, {"memory": "job:grids", "no_wait": True}, {"dump": True}, {"memory": "job_end"}, *again,
                    env={"LAMINA_CACHE_DIR": TMP / "cache_job"}))
    places = [p["place"]["centre"] for p in d[0]["grid"]["panels"]]
    assert not d[0]["presets"]["waiting"] and "stopped for the job" in d[0]["status_bar"], (d[0]["presets"]["waiting"], d[0]["status_bar"])
    assert all(c == places[0] for c in places), places
    assert ["not followed" in x["grid"]["title"] for x in d] == [True, False], [x["grid"]["title"] for x in d]
    assert d[1]["presets"]["on"] == "void_through_time" and "stopped" not in d[1]["status_bar"], d[1]["status_bar"]


def t_waits():
    """The picture says what it waits for while the voids are found, and no longer once it is there."""
    if sys.platform == "win32":
        raise Skip("the slow search is a shell script")
    repo = TMP / "slow repo"
    repo.mkdir()
    for p in REPO.iterdir():
        if p.name != "lamina":
            (repo / p.name).symlink_to(p)
    (repo / "lamina").write_text(f'#!/bin/sh\n[ "$1" = voids ] && sleep 3\nexec "{LAMINA}" "$@"\n')
    (repo / "lamina").chmod(0o755)
    out = steps({**SIX, "no_wait": True}, {"sleep": 1500, "peek": ["busy"], "no_wait": True}, {"dump": True}, {"sleep": 1, "peek": ["busy"]},
                env={"LAMINA_REPO": repo, "LAMINA_CACHE_DIR": TMP / "cache_waits"})
    said = [x["peek"]["busy"] for x in out if "peek" in x]
    assert re.fullmatch(r"Finding the voids: \d+ s (so far|of .*)", said[0]) and said[1] == "", said
    assert not dumps(out)[0]["presets"]["waiting"]


def rate(a):
    """1.5 f a H (km/s/Mpc) of the flat universe: the growth rate from the growth integral itself."""
    e = lambda x: np.sqrt(OM / x ** 3 + 1 - OM)                                                 # noqa: E731

    def growth(x):
        s = (np.arange(200000) + 0.5) / 200000 * x
        return e(x) * np.sum(1 / (s * e(s)) ** 3) * x / 200000
    h = 1e-4
    f = (np.log(growth(a * (1 + h))) - np.log(growth(a * (1 - h)))) / (2 * h)
    return 1.5 * f * a * 100 * HUB * e(a)


def six_page(page, name, v, k):
    """A page of 'One void, six fields': the void's cells of each field, the arrows in its own frame, the ranges."""
    den = F[k]["den"]
    most, r = rate(A[k]), saved(name)["panels"][0]["overlay"]["voids"]["rings"][0][2]
    to_kms = np.sqrt(A[k])
    shown = places(name, page)
    assert [p["field"] for p, *_ in shown] == ["density", "streams", "velocity", "divergence", "shear", "vorticity"], shown
    c = np.array(shown[0][5])
    assert np.abs(near(c - track(v, A[k]))).max() <= 1.6 * CELL and abs(enclosed(k, c, r) - 0.2) < 0.02, (c, r, enclosed(k, c, r))
    s = np.moveaxis(F[k]["velShear"], -1, 0)
    cubes = {0: den, 1: F[k]["streams"], 3: F[k]["velDiv"] * to_kms,
             4: np.sqrt(s[0] ** 2 + s[3] ** 2 + (s[0] + s[3]) ** 2 + 2 * (s[1] ** 2 + s[2] ** 2 + s[4] ** 2)) * to_kms}
    for i, (p, q, axis, first, m, _) in enumerate(shown):
        assert q["overlay"]["voids"]["rings"][0][:3] == saved(name)["panels"][0]["overlay"]["voids"]["rings"][0][:3], i
        if i in cubes:
            np.testing.assert_allclose(values(name, i), cut(cubes[i], axis, p["index"], first, m), rtol=1e-6)
    p, q, axis, first, m, _ = shown[5]
    ratio = values(name, 5) / cut(np.linalg.norm(F[k]["velVort"], axis=-1), axis, p["index"], first, m)
    assert ratio.std() < 1e-5 * ratio.mean(), "the vorticity's cells are others"
    # the frame: the mean velocity of the cells within half the radius
    p, q, axis, first, m, _ = shown[2]
    x = near(np.stack([(np.indices((N, N, N))[i] + 0.5) * CELL - c[i] for i in range(3)], -1))
    frame = F[k]["vel"][(x ** 2).sum(-1) <= (r / 2) ** 2].mean(0) * to_kms
    np.testing.assert_allclose(p["place"]["frame"], frame, atol=3.0)
    assert np.linalg.norm(frame) > 200 * to_kms, frame                         # (the whole box moves)
    # the arrows: each block's mean by density, less the frame; their length by the range's top
    rest = [i for i in range(3) if i != axis]
    u, w = (cut(F[k]["vel"][..., i] * to_kms, axis, p["index"], first, m) - p["place"]["frame"][i] for i in rest)
    rho = cut(den, axis, p["index"], first, m)
    (arrows,) = q["overlay"]["vectors"]
    ax, ay, au, av = (np.array(arrows[i]) for i in "xyuv")
    b = round(np.diff(np.unique(np.round(ax, 6)))[0] / CELL)
    lo = np.arange(0, m, b)
    mean = [np.add.reduceat(np.add.reduceat(rho * f, lo, 0), lo, 1) / np.add.reduceat(np.add.reduceat(rho, lo, 0), lo, 1) for f in (u, w)]
    i, j = (((t + q["ext"][1]) / CELL // b).astype(int) for t in (ax, ay))
    mu, mw = mean[0][i, j], mean[1][i, j]
    speed = np.hypot(mu, mw)
    assert len(set(zip(i, j))) == len(i) == mean[0].size, (len(i), mean[0].size)
    size = np.hypot(au, av) / np.minimum(speed / p["hi"], 1)
    np.testing.assert_allclose(au * speed, mu * np.hypot(au, av), atol=1e-3 * speed.max())
    np.testing.assert_allclose(av * speed, mw * np.hypot(au, av), atol=1e-3 * speed.max())
    np.testing.assert_allclose(size[speed > 1], np.median(size), rtol=1e-3)
    # the ranges, fixed
    got = [(p["lo"], p["hi"]) for p, *_ in shown]
    np.testing.assert_allclose(got[1:], [(0, 12), (0, 2 * r * most / 3), (-most, most)] + 2 * [(np.log10(most) - 1.5, np.log10(most) + 1)], rtol=2e-3)
    return most


def t_six():
    """One void, six fields: the largest void, one over the edge, another snapshot."""
    out = steps(SIX, {"dump": True}, bundle("s0"), *clicked(EDGE, 1.0), {"set": {"view": "grid"}}, {"dump": True}, bundle("s1"),
                {"set": {"axis": 1}}, {"dump": True}, bundle("s2"), {"set": {"snap": 4}}, {"dump": True})
    first, edge, turned, early = dumps(out)
    assert first["presets"]["on"] == "one_void_six_fields" and first["grid"]["layout"] == "2x3", first["presets"]
    assert first["grid"]["labels"] == ["Density ρ/ρ̄", "Stream count", "Velocity in the void's frame", "Divergence", "Shear", "Vorticity"], first["grid"]["labels"]
    most = six_page(first, "s0", HEIR, 7)
    for page, name in ((edge, "s1"), (turned, "s2")):
        six_page(page, name, EDGE, 7)
    # the same void at another redshift, the ranges of that time
    p = early["grid"]["panels"]
    assert at_snap(p[0]) == 4 and np.abs(near(np.array(p[0]["place"]["centre"]) - track(EDGE, A[4]))).max() <= 1.6 * CELL, p[0]
    np.testing.assert_allclose(p[3]["hi"], rate(A[4]), rtol=2e-3)
    return f"1.5 f a H = {most:.2f} km/s/Mpc"


def t_drawn():
    """The saved figures: the app's and the script's alike, with the axes' names, in every format; full resolution, whose
    pixels are the cells in the colour map's colours."""
    import re

    from matplotlib import colormaps
    from PIL import Image
    steps(TIME, bundle("d0"), bundle("d2"), SIX, bundle("d1"))
    # axes from -20.1 to 20.1 Mpc, side by side: one label where two panels meet
    fig = saved("d2")
    for q in fig["panels"]:
        q["ext"], q["overlay"] = [-20.1, 20.1, -20.1, 20.1], {**q["overlay"], "contours": []}
    (TMP / "d2" / "figure.json").write_text(json.dumps(fig))
    for tag, cmd in (("app", [str(APP), "--draw-figure"]), ("script", [sys.executable, str(REPO / "python/plot/plot_explore_figure.py")])):
        f = TMP / f"d2_{tag}.svg"
        p = subprocess.run([*cmd, str(TMP / "d2"), str(f)], capture_output=True, text=True, env=plain_env(TMP, MPLBACKEND="Agg"))
        assert p.returncode == 0, p.stderr[-1500:]
        said = re.findall(r">([−\d]+)</text>", f.read_text(encoding="utf-8"))
        # (three columns and two rows of panels: five axes with numbers, three seams)
        assert said.count("−20") == 5 and said.count("20") == 2, (tag, said)
    off = []
    for name in ("d0", "d1"):
        pictures = []
        for tag, cmd in (("app", [str(APP), "--draw-figure"]), ("script", [sys.executable, str(REPO / "python/plot/plot_explore_figure.py")])):
            f = TMP / f"{name}_{tag}.png"
            p = subprocess.run([*cmd, str(TMP / name), str(f)], capture_output=True, text=True, env=plain_env(TMP, MPLBACKEND="Agg"))
            assert p.returncode == 0 and f.exists(), p.stderr[-1500:]
            pictures.append(Image.open(f).convert("RGB"))
        a, b = pictures
        assert abs(a.size[0] - b.size[0]) <= 60 and abs(a.size[1] - b.size[1]) <= 60, (a.size, b.size)          # (other fonts, other margins)
        small = [np.asarray(im.resize((150, 150), Image.Resampling.BOX)).astype(float) for im in pictures]
        off.append(np.abs(small[0] - small[1]).mean())
        assert off[-1] < 14, (name, off)
    full = TMP / "full.png"
    out = steps(TIME, {"dump": True}, {"save": {"path": str(full), "options": {"kind": "full", "margins": "none", "voids": False, "title": False,
                                                                                    "panel_titles": False, "colorbar": False}}},
                *({"save": {"path": str(TMP / f"figure.{e}"), "options": {}}} for e in ("pdf", "svg")), {"save_info": True})
    assert all(x["saved"] for x in out if "saved" in x), out
    assert (TMP / "figure.pdf").read_bytes()[:4] == b"%PDF" and b"<svg" in (TMP / "figure.svg").read_bytes()[:3000]
    page = dumps(out)[0]
    c = page["grid"]["panels"][5]["place"]["centre"]
    assert "_void-through-time-at-{:.1f}-{:.1f}-{:.1f}Mpc".format(*c) in out[-1]["stem"], out[-1]["stem"]
    rgb, m = np.asarray(Image.open(full).convert("RGB")).astype(int), page["grid"]["panels"][0]["n0"]
    assert rgb.shape[0] % (2 * m) == 0 and rgb.shape[0] * 3 == rgb.shape[1] * 2 >= 2 * 3 * 1024, (rgb.shape, m)
    e = rgb.shape[0] // (2 * m)                                     # (each cell enlarged to so many pixels)
    rgb = rgb[e // 2::e, e // 2::e]
    for j, p in enumerate(page["grid"]["panels"]):
        k, c = at_snap(p), np.array(p["place"]["centre"])
        v = np.log10(cut(F[k]["den"], 0, p["index"], (p["cells"][0], p["cells"][2]), m)).T[::-1]
        want = 255 * colormaps["magma"](np.clip((v - p["lo"]) / (p["hi"] - p["lo"]), 0, 1))[..., :3]
        got = rgb[j // 3 * m:(j // 3 + 1) * m, j % 3 * m:(j % 3 + 1) * m]
        d = np.abs(got - want).max(-1)
        # (the line at 2 streams is drawn over them)
        assert np.median(d) <= 3 and (d <= 4).mean() > 0.35, (j, np.median(d), (d <= 4).mean())
    return "app against script: {:.1f} and {:.1f} of 255".format(*off)


def t_kept():
    """None puts back the panels, the layout and the controls; a panel changed by hand ends the preset and stays; the state
    brings the page back; what is missing greys it, in words."""
    before = {"set": {"grid_layout": "1x3", "grid_0_1": 2, "grid_merge": True, "cmap": "viridis", "grid_toggle": True}}
    out = steps(before, {"dump": True}, bundle("k0"), TIME, {"dump": True}, SIX, {"dump": True}, {"set": {"grid_preset": ""}}, {"dump": True}, bundle("k1"),
                TIME, {"set": {"grid_1_1": 0}}, {"dump": True}, *clicked(EDGE, 1.0), {"set": {"view": "grid"}}, TIME, {"dump": True}, {"state": True},
                {"select": str(BARE)}, {"dump": True}, {"select": str(LONE)}, SIX, {"dump": True}, bundle("k2"),
                {"set": {"grid_preset": ""}}, {"set": {"view": "map"}}, {"set": {"field": "shear", "component": "magnitude", "index": int(VOIDS[HEIR][0][0] // CELL)}}, {"dump": True}, bundle("k3"))
    was, time, six, none, hand, kept, bare, lone, shear = dumps(out)
    rows = lambda x: [r[-1] for r in x["grid"]["rows"]] + [r[3] for r in x["grid"]["rows"]]          # noqa: E731
    assert time["grid"]["layout"] == six["grid"]["layout"] == "2x3" and rows(six) != rows(time) != rows(was), rows(time)
    assert none["presets"]["on"] is None and none["grid"]["layout"] == "1x3" and rows(none) == rows(was), (none["grid"]["layout"], rows(none), rows(was))
    k0, k1 = saved("k0"), saved("k1")
    assert k0 == k1 and k0["panels"][0]["cmap"] == "viridis" and none["grid"]["panels"][0]["index"] == 5 and not none["voids"]["ticked"], "another figure"
    assert not any(p.get("place") for p in none["grid"]["panels"] if p) and none["grid"]["labels"] == was["grid"]["labels"], none["grid"]["labels"]
    assert hand["presets"]["on"] is None and hand["grid"]["layout"] == "2x3" and not any(p.get("place") for p in hand["grid"]["panels"] if p), hand["presets"]
    state = next(x["state"] for x in out if "state" in x)
    again = dumps(steps({"restore": state}, {"set": {"view": "grid"}}, {"dump": True}))[-1]     # (Explore opens on the map)
    assert again["presets"]["on"] == "void_through_time" and again["grid"]["labels"] == kept["grid"]["labels"], again["presets"]
    assert [p["place"] for p in again["grid"]["panels"]] == [p["place"] for p in kept["grid"]["panels"]], again["grid"]["title"]
    assert np.abs(near(np.array(again["grid"]["panels"][5]["place"]["centre"]) - track(EDGE, 1.0))).max() <= 1.6 * CELL, again["grid"]["title"]
    assert bare["presets"]["on"] is None, bare["presets"]
    why = {i: (text, on) for i, text, on in bare["presets"]["grid"]}
    assert why["void_through_time"] == ("Void through time (needs another snapshot)", False), why
    assert why["one_void_six_fields"] == ("One void, six fields (needs the velocity)", False), why
    # a shear worked out from the velocity: the map's cells
    p, q, axis, first, m, c = places("k2", lone)[4]
    whole = np.load(TMP / "k3" / "values.npy").swapaxes(0, 1)
    want = np.take(np.take(whole, np.arange(first[0], first[0] + m), 0, mode="wrap"), np.arange(first[1], first[1] + m), 1, mode="wrap")
    assert shear["map"]["index"] == p["index"] and whole.shape == (N, N), (shear["map"]["index"], p["index"])
    np.testing.assert_allclose(values("k2", 4), want, rtol=1e-6)


def part_of(name, snaps, bare=(), without=()):
    """Another run of the same snapshots: links to those, the ones in 'bare' without their particles, all without the fields."""
    for k in snaps:
        d = TMP / "more" / name / f"snapdir_{k:03d}"
        d.mkdir(parents=True)
        for f in ROOT[k].parent.iterdir():
            if not (f.name.startswith("combined_") and k in bare) and not f.name.endswith(tuple(without)):
                (d / f.name).symlink_to(f)
    return [str(TMP / "more" / name / f"snapdir_{k:03d}" / "ps_output") for k in snaps]


def t_lacking():
    """A snapshot without its particles is left out and the void is followed to the others; without streams the title names no
    line; the panels' state names no slice when each has its own; what cannot be followed says why."""
    some = part_of("Some-Dark", (3, 5, 6, 7), bare=(5,), without=("a_streams",))
    lone = part_of("Lone-Dark", (6, 7), bare=(6,))
    broken = part_of("Broken-Dark", (6, 7), bare=(6,))
    (TMP / "more" / "Broken-Dark" / "snapdir_006" / "combined_006.hdf5").write_bytes(b"no particles")
    out = steps({"select": broken[1]}, {"set": {"index": 5}}, TIME, {"dump": True}, {"select": some[3]}, TIME, {"dump": True}, SIX, {"dump": True}, {"select": lone[1]}, {"dump": True}, {"select": lone[0]}, {"dump": True}, root=TMP / "more")
    not_read, page, six, one, bare = dumps(out)
    # (its voids cannot be followed: the page is about the void of now, the slice through it, and says so)
    g = not_read["grid"]
    assert "not followed" in g["title"] and not_read["status_bar"].startswith("Void through time: "), (g["title"], not_read["status_bar"])
    assert [p["index"] for p in g["panels"]] == [int(g["panels"][1]["place"]["centre"][0] // CELL)] * 2 and "xᵥ" not in g["title"], (g["panels"], g["title"])
    g = page["grid"]
    assert [p["root"] for p in g["panels"]] == [some[i] for i in (0, 2, 3)] and page["presets"]["on"] == "void_through_time", g["panels"]
    for p, a in zip(g["panels"], (A[3], A[6], A[7])):
        assert np.abs(near(np.array(p["place"]["centre"]) - track(HEIR, a))).max() <= 1.6 * CELL, (a, p["place"])
    assert "followed" not in g["title"] and "streams" not in g["title"] and not page["status_bar"], (g["title"], page["status_bar"])
    assert g["state"] == ("3 panels" if len({p["index"] for p in g["panels"]}) > 1 else f"3 panels at x = {(g['panels'][2]['index'] + 0.5) * CELL:.2f} Mpc"), g["state"]
    why = [{i: t for i, t, _ in d["presets"]["grid"]} for d in (page, six, one, bare)]
    assert why[1]["one_void_six_fields"] == "One void, six fields (needs PS-DTFE's streams)", why[1]
    assert why[2]["void_through_time"] == "Void through time (needs another snapshot's particles)", why[2]
    assert why[3]["void_through_time"] == "Void through time (needs the particles beside the grids)", why[3]


def t_left():
    """The page while its voids are followed: about the void of now, the slice through it; left meanwhile, the helper ends; no other
    panel's catalogue is searched for, by the page or when it goes."""
    voids, page = {"set": {"view": "map", "voids": True}}, {"set": {"grid_preset": "void_through_time"}, "no_wait": True}
    made, soon = [], [{"sleep": 150, "dump": True, "no_wait": True}] * 6
    for k, then in enumerate((soon, [{"set": {"grid_preset": ""}}])):
        cache = {name: TMP / f"cache{k}" for name in ("LAMINA_ANALYSIS_CACHE", "LAMINA_CACHE_DIR")}
        out = steps(voids, page, *then, {"dump": True}, env=cache)
        said = {d["grid"]["title"] for d in dumps(out) if d["grid"].get("title")}
        assert k or not any("xᵥ" in title for title in said), said
        made.append((len(list((TMP / f"cache{k}" / "voids").iterdir())), len(list((TMP / f"cache{k}").rglob("fates*")))))
    assert made == [(1, 1), (1, 0)], made


check("Void through time: places, cells, circles and the line at 2 streams", t_time)
check("voids clicked on the map: over the edge, merged, collapsed", t_picked)
check("stopped for a job, chosen again", t_job)
check("what it waits for", t_waits)
check("One void, six fields: cells, the void's own frame, fixed ranges", t_six)
check("the saved figures of both", t_drawn)
check("none, a panel changed by hand, the state, what is missing", t_kept)
check("a run with snapshots that lack their particles, or streams", t_lacking)
check("left while the voids are followed", t_left)
sys.exit(summary())
