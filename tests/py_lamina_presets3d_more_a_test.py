"""Two more presets of the 3D view (src/analysis/explore/presets3d.cc), on a small box made here:
  * Formation time of walls: one wave whose strength changes along its crest, so that the wall's folding is known at every
    place: each corner's colour is the redshift numpy finds from D(folded) = D(now) / l1, the bar's ticks stand where they
    should, the line of what folds now runs along the wall's two edges, at another snapshot the times stay the same;
  * Flow into clusters: R200c, M200c and the centre measured from the grid against a profile known in closed form, across the
    box's face; the lines run along the flow in the cluster's own frame, end at R200c and are coloured by their infall speed,
    around one cluster and around all of the box; with a group catalogue its heaviest halos and the neighbours near them;
  * why one is not there; the graphics card's picture is the CPU's;
  * the app: the menu, the whole box, a cluster from its menu and by a double click, the state, a run without the data, the
    saved picture's bar and name.
Usage:  python3 tests/py_lamina_presets3d_more_a_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from _app_golden import only_programs
from _harness import REPO, Skip, check, gpu_env, setup, summary

TMP = Path(setup("lamina_presets3d_a_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)
os.environ["LAMINA_CACHE_DIR"] = str(TMP / "kept")
NP, NG, BOX, H0, OM, Z = 48, 96, 24.0, 0.6774, 0.3089, 0.5
SIM = TMP / "data" / "One-Dark"                         # the wave's particles, the clusters' grids and a group catalogue
ROOT = SIM / "snapdir_001" / "ps_output"
LATER = SIM / "snapdir_002" / "ps_output"               # (the same matter at z = 0)
PEAKS = TMP / "peaks" / "ps_output"                     # the grids alone
BARE = TMP / "bare" / "ps_output"                       # the density alone
CORNER = np.dtype([("x", "<f4", 3), ("n", "u1", 4), ("c", "u1", 4)])
LINE = np.dtype([("a", "<f4", 3), ("b", "<f4", 3), ("ca", "u1", 4), ("cb", "u1", 4)])
BALL = np.dtype([("x", "<f4", 3), ("r", "<f4"), ("c", "u1", 4)])
RIM = [255, 116, 92]
_trapz = getattr(np, "trapezoid", None) or np.trapz          # (numpy 1.26 has only trapz)


# ------------------------------------------------------------------------------------------------- the box
def growth(z):
    """The linear growth of a flat universe with a cosmological constant (Heath's integral), D(z = 0) = 1."""
    def integral(a):
        s = np.linspace(0, 1, 20001)
        ap = a * s * s
        with np.errstate(divide="ignore", invalid="ignore"):
            f = 2 * a * s / (ap * np.sqrt(OM / ap ** 3 + 1 - OM)) ** 3
        f[0] = 0
        return np.sqrt(OM / a ** 3 + 1 - OM) * _trapz(f, s)
    return np.array([integral(1 / (1 + v)) for v in np.atleast_1d(z)]) / integral(1.0)


ZS = np.concatenate([np.linspace(0, 6, 1201), np.linspace(6.1, 60, 200)])
DS = growth(ZS)


def folded_at(l1, now):
    """The redshift at which what is folded l1 times over now folded first."""
    return np.interp(-np.interp(now, ZS, DS) / np.maximum(np.asarray(l1, float), 1), -DS, ZS)


def header(f, z, n):
    h = f.create_group("Header").attrs
    h["BoxSize"], h["Redshift"], h["HubbleParam"], h["Time"] = BOX * 1000.0, z, H0, 1 / (1 + z)
    h["HFreeUnits"], h["Omega0"], h["OmegaLambda"] = H0, OM, 1 - OM
    h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, n, 0, 0, 0, 0], np.int64)
    h["MassTable"] = np.array([0, 0.5, 0, 0, 0, 0])


def snapshot(path, x, ids, z):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        header(f, z, len(ids))
        f["PartType1/Coordinates"] = (np.mod(x, BOX) * 1000).astype(np.float64)
        f["PartType1/Velocities"] = np.zeros_like(x, np.float32)
        f["PartType1/ParticleIDs"] = ids


K, A, EPS, X0, Y0, SMOOTH = 2 * np.pi / BOX, 1.6, 0.45, 7.13, 10.37, 1.0
S1, S2 = np.exp(-0.5 * (K * SMOOTH) ** 2), np.exp(-(K * SMOOTH) ** 2)        # the smoothing of a wave (K, 0) and of (K, K)


def motion(q):
    """At z = Z: the gradient of A / K² cos(K x) (1 + EPS cos(K y)), about the crest at (X0, Y0)."""
    x, y = K * (q[..., 0] - X0), K * (q[..., 1] - Y0)
    return np.stack([-A / K * np.sin(x) * (1 + EPS * np.cos(y)), -A * EPS / K * np.cos(x) * np.sin(y), 0 * x], -1)


# two clusters (centre, core, density in its middle, infall speed), the first across the box's face
CLUSTERS = [((0.35, 23.6, 12.1), 0.45, 9000.0, 520.0), ((12.0, 9.0, 5.0), 0.40, 6000.0, 300.0)]
BULK = np.array([310.0, -240.0, 120.0])
# the group catalogue: centre, R200c (comoving Mpc), log10 M200c (Msun): the clusters, a neighbour of the first, one too light, one far
HALOS = [(*CLUSTERS[0][0], 1.6, 14.1), (*CLUSTERS[1][0], 1.2, 13.7), (3.4, 22.0, 13.5, 0.5, 12.6), (22.0, 1.0, 11.0, 0.1, 10.4), (12.0, 13.0, 18.0, 0.6, 12.8)]


def near(d):
    return (np.asarray(d, float) + BOX / 2) % BOX - BOX / 2


def profile(r, core, top):
    return 1 + top * (1 + (r / core) ** 2) ** -2


def grids():
    """Clusters on a mean of about 1; the matter falls straight in, U r / R0 / (1 + (r / R0)²) at r, while the whole box moves."""
    c = (np.indices((NG, NG, NG)) + 0.5) * BOX / NG
    rho, vel = np.ones((NG, NG, NG)), np.zeros((NG, NG, NG, 3))
    for x, core, top, speed in CLUSTERS:
        # (a cell's mean: 6³ points in it)
        for e in np.ndindex(6, 6, 6):
            r2 = sum(near(c[k] + ((e[k] + 0.5) / 6 - 0.5) * BOX / NG - x[k]) ** 2 for k in range(3))
            rho += (profile(np.sqrt(r2), core, top) - 1) / 216
        d = np.stack([near(c[k] - x[k]) for k in range(3)], -1)
        r = np.sqrt((d ** 2).sum(-1))[..., None]
        vel -= 2 * speed * d / 2.0 / (1 + (r / 2.0) ** 2) * np.exp(-(r / 9.0) ** 8)
    return rho, vel + BULK


def build():
    import h5py
    q = (np.indices((NP, NP, NP)).reshape(3, -1).T + 0.5) * BOX / NP
    ids = np.arange(NP ** 3, dtype=np.uint64) + np.uint64(1)
    d = np.interp([799.0, Z, 0.0], np.append(ZS, 799.0), np.append(DS, growth(799.0)))
    snapshot(SIM / "combined_ics.hdf5", q + d[0] / d[1] * motion(q), ids, 799.0)
    rho, vel = grids()
    for root, z, fields in ((ROOT, Z, "dv"), (LATER, 0.0, "d"), (PEAKS, Z, "dv"), (BARE, Z, "d")):
        root.parent.mkdir(parents=True, exist_ok=True)
        if root in (ROOT, LATER):
            snapshot(root.parent / f"combined_{root.parent.name[-3:]}.hdf5", q + (1.0 if z else d[2] / d[1]) * motion(q), ids, z)
        root.with_name("ps_output.a_den").write_bytes(rho.astype(np.float32).tobytes())
        if "v" in fields:
            root.with_name("ps_output.a_vel").write_bytes((vel * np.sqrt(1 + Z)).astype(np.float32).tobytes())      # (as GADGET keeps it)
        root.with_name("ps_output.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, BOX, 0, BOX, 0, BOX], "redshift": z}))
    g, h = SIM / "groups_001", np.array(HALOS)
    g.mkdir()
    n = len(h)
    with h5py.File(g / "fof_subhalo_tab_001.0.hdf5", "w") as f:
        header(f, Z, 0)
        f["Header"].attrs["BoxSize"] = BOX * 1000 * H0
        del f["Header"].attrs["HFreeUnits"]
        f["Header"].attrs["Ngroups_ThisFile"], f["Header"].attrs["Nsubgroups_ThisFile"] = n, n
        G, S = f.create_group("Group"), f.create_group("Subhalo")
        order = [3, 0, 4, 1, 2]                          # (not sorted by mass)
        h = h[order]
        m = (10 ** h[:, 4] / 1e10 * H0).astype(np.float32)
        G["GroupPos"] = (h[:, :3] * 1000 * H0).astype(np.float32)
        G["Group_M_Crit200"], G["Group_M_Mean200"], G["GroupMass"] = m, 1.2 * m, 1.1 * m
        G["Group_R_Crit200"], G["Group_R_Mean200"] = [(k * h[:, 3] * 1000 * H0).astype(np.float32) for k in (1, 1.4)]
        G["GroupLen"], G["GroupFirstSub"], G["GroupNsubs"] = np.full(n, 100, np.int32), np.arange(n, dtype=np.int32), np.ones(n, np.int32)
        G["GroupLenType"] = np.tile(np.array([0, 100, 0, 0, 0, 0], np.int32), (n, 1))
        S["SubhaloPos"], S["SubhaloMass"], S["SubhaloLen"] = G["GroupPos"][()], m, np.full(n, 100, np.int32)
        S["SubhaloLenType"], S["SubhaloGrNr"] = G["GroupLenType"][()], np.arange(n, dtype=np.int32)
    return rho, vel


RHO, VEL = build()


# ------------------------------------------------------------------------------------------------- the shapes
def preset(pid, root=ROOT, **more):
    if not LAMINA.exists():
        raise Skip("./lamina is not built (make lamina)")
    r = {"op": "preset", "id": pid, "output": str(root), "lo": [0, 0, 0], "hi": [BOX] * 3, "detail": 128, **more}
    p = subprocess.run([str(LAMINA), "explore", "volume", "--dir", str(root.parent)], input=json.dumps([r]), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout)
    return (out["results"] if isinstance(out, dict) and "results" in out else out)[0]


def shapes(pid, root=ROOT, **more):
    p = TMP / f"shapes_{pid}"
    r = preset(pid, root, shapes=str(p), **more)
    assert "why" not in r and "error" not in r, r
    read = lambda ext, kind: np.fromfile(f"{p}.{ext}", kind)      # noqa: E731
    return r, read("corners", CORNER), read("tri", "<u4").reshape(-1, 3), read("lines", LINE), read("balls", BALL)


def bar_place(bar, colour):
    """Where the colours stand on the bar (0 to 1), and how far off its colours they are."""
    d = np.abs(np.asarray(colour, int)[:, None, :3] - np.array(bar["colours"])[None]).sum(-1)
    return d.argmin(1) / 255, d.min(1)


def wall_y(grown=1.0):
    """Where the wall's matter stands, and how far it has folded there (l1, linear theory with the smoothing); 'grown': since Z."""
    q = np.linspace(-BOX / 2, BOX / 2, 20001)
    y = q + grown * motion(np.stack([0 * q + X0, q + Y0], -1))[:, 1]
    return y, grown * A * (S1 + EPS * S2 * np.cos(K * q))


def t_ages():
    """The wall at the wave's crest: each corner's colour, the ticks, the edges, the area older than the pale end."""
    r, c, t, l, _ = shapes("ages", smoothing=SMOOTH)
    b = r["bar"]
    assert b["label"] == "folded at z" and b["lo"] == 0 and b["hi"] == 1 and r["note"] == "" and r["key"][0] == {"rgb": RIM, "text": "Folding now"}, (r["note"], r["key"])
    x = c["x"].astype(float)
    assert len(t) > 2000 and np.abs(near(x[:, 0] - X0)).max() < 0.1, (len(t), np.abs(near(x[:, 0] - X0)).max())
    y, l1 = wall_y()
    want = folded_at(np.interp(near(x[:, 1] - Y0), y, l1), Z)
    top = float(b["ticks"][-1][1])
    D = lambda z: np.interp(z, ZS, DS)      # noqa: E731
    place = lambda z: np.sqrt(np.clip((1 - D(z) / D(Z)) / (1 - D(top) / D(Z)), 0, 1))      # noqa: E731
    assert float(b["ticks"][0][1]) == Z and b["ticks"][-1][0] == 1 and 5 <= len(b["ticks"]) <= 9, b["ticks"]
    for at, text in b["ticks"]:
        assert abs(at - place(float(text))) < 1e-3 and len(text) <= 4, (at, text, place(float(text)))
    got, off = bar_place(b, c["c"])
    assert off.max() <= 3, off.max()                     # (every colour is one of the bar's)
    # (near the edge the root is steep: compared as growth, which the colours are the root of)
    miss = np.abs(got ** 2 - place(want) ** 2)
    assert miss.max() < 0.012, np.percentile(miss, [50, 95, 100])
    assert want.max() > 1.5 and got[want.argmax()] > 0.85 and got[want < Z + 0.02].max() < 0.35, (want.max(), top, got[want.argmax()])
    # a fiftieth of the wall's area at most is older than the pale end
    p = x[t]
    p = p[:, :1] + near(p - p[:, :1])
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    old = area[(want[t] > top).all(1)].sum() / area.sum()
    assert old < 0.021, old
    # older matter is less clear, never hidden
    assert c["c"][:, 3].min() > 90 and c["c"][:, 3].max() < 170, (c["c"][:, 3].min(), c["c"][:, 3].max())
    # the line of what folds now: along both of the wall's edges, once
    l = l[(l["ca"][:, :3] == RIM).all(1)]
    half = np.interp(1, l1[len(l1) // 2:][::-1], y[len(y) // 2:][::-1])
    e = near(l["a"][:, 1] - Y0)
    assert np.abs(np.abs(e) - half).max() < 0.15 and (e > 0).any() and (e < 0).any(), (half, np.abs(e).min(), np.abs(e).max())
    assert abs(np.linalg.norm(near(l["b"] - l["a"].astype(float)), axis=1).sum() / (2 * BOX) - 1) < 0.05, len(l)
    # the normals: all to one side
    n = (c["n"][:, :3].astype(float) - 127.5) / 127.5
    assert (n[:, 0] > 0.9).all(), n[:, 0].min()


def t_ages_later():
    """At z = 0 the same matter folded at the same times; what has folded since is new wall; nothing where nothing folded."""
    r, c, _, _, _ = shapes("ages", LATER, smoothing=SMOOTH)
    b = r["bar"]
    assert float(b["ticks"][0][1]) == 0, b["ticks"]
    x = c["x"].astype(float)
    assert np.abs(near(x[:, 0] - X0)).max() < 0.1, np.abs(near(x[:, 0] - X0)).max()
    y, l1 = wall_y(1 / np.interp(Z, ZS, DS))
    want = folded_at(np.interp(near(x[:, 1] - Y0), y, l1), 0.0)
    top = float(b["ticks"][-1][1])
    D = lambda z: np.interp(z, ZS, DS)      # noqa: E731
    got, _ = bar_place(b, c["c"])
    miss = np.abs(got ** 2 - np.clip((1 - D(want)) / (1 - D(top)), 0, 1))
    assert miss.max() < 0.012 and want.min() < 0.3 < Z < want.max(), (miss.max(), want.min(), want.max())
    r = preset("ages", smoothing=9.0)
    assert r["note"].startswith("nothing has folded yet at 9 Mpc") and r["scene"]["triangles"] == 0 and "bar" not in r, r


def r200c(core, top):
    """Of the profile: where the mean density within is 200 times the critical density at z = Z."""
    over = 200 * (OM * (1 + Z) ** 3 + 1 - OM) / (1 + Z) ** 3 / OM
    r = np.linspace(1e-4, 5, 200001)
    mass = np.cumsum(profile(r, core, top) * 4 * np.pi * r ** 2) * (r[1] - r[0])
    R = r[np.nonzero(mass > over * 4 / 3 * np.pi * r ** 3)[0][-1]]
    return R, 4 / 3 * np.pi * R ** 3 * over * OM * 2.77536627e11 * H0 ** 2


def ball_of(c, r):
    """The sphere drawn: its centre and radius (also the window's corner taken off)."""
    x = c["x"].astype(float)
    lo, hi = x.min(0), x.max(0)
    return 0.5 * (lo + hi) + np.array(r["window"][0]), 0.5 * (hi - lo).max()


def t_cluster_measured():
    """Without a group catalogue: the densest first, their R200c and M200c from the grid, a window of 9 R200c around them."""
    for k, (x, core, top, _) in enumerate(CLUSTERS):
        r, c, _, _, b = shapes("cluster", PEAKS, cluster=k + 1)
        R, M = r200c(core, top)
        at, got = ball_of(c, r)
        assert np.abs(near(at - x)).max() < 0.05 and abs(got / R - 1) < 0.03, (k, at, x, got, R)
        assert r["note"].startswith("no group catalogue: the densest peaks") and len(b) == 0, r["note"]
        assert [k["text"] for k in r["key"]] == ["R₂₀₀c"], r["key"]
        m = r["subject"].replace("M₂₀₀c = ", "").split("×")
        said = float(m[0]) * 10 ** int(m[1].split(" ")[0][2:].translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")))
        assert abs(said / M - 1) < 0.1, (r["subject"], M)
        lo, hi = np.array(r["window"])
        assert np.abs((hi - lo) / (2 * 4.5 * R) - 1).max() < 0.12 and np.abs(near(0.5 * (lo + hi) - x)).max() < 0.3, (lo, hi)
        assert ("coarse grid" in r["note"]) == (R < 4 * BOX / NG), (r["note"], R)
        assert r["cluster"] == k + 1 and len(r["clusters"]) == 2 and r["clusters"][k] == f"{k + 1} · {r['subject'][8:]} · R₂₀₀c {got:.2f} Mpc", (r["clusters"], r["subject"])


def t_infall():
    """The lines: along the flow without the cluster's own motion, from 0.94 x 4.5 R200c to R200c, coloured by the speed inward."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    x, core, top, _ = CLUSTERS[0]
    r, c, _, l, _ = shapes("cluster", PEAKS, cluster=1)
    at, R = ball_of(c, r)
    glass = (l["ca"][:, :3] == [230, 245, 255]).all(1)     # (the circles around R200c)
    ring = np.linalg.norm(l["a"][glass] + np.array(r["window"][0]) - at, axis=1)
    assert glass.sum() == 180 and np.abs(ring / R - 1).max() < 0.01, (glass.sum(), ring.min() / R, ring.max() / R)
    l = l[~glass]
    a, b = [l[k].astype(float) + r["window"][0] - at for k in "ab"]
    ra, rb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    assert ra.max() < 4.24 * R and ra.max() > 4.2 * R and min(ra.min(), rb.min()) > 0.95 * R, (ra.max() / R, rb.min() / R)
    ends = np.linalg.norm(b[:-1] - a[1:], axis=1) > 1e-4             # (where one line stops and the next starts)
    assert ends.sum() + 1 == 360 and np.abs(rb[:-1][ends] / R - 1).max() < 0.05, (ends.sum() + 1, rb[:-1][ends].max() / R)
    # straight in: the box's own motion is off (with it the lines would bend across)
    inward = -((b - a) * a).sum(1) / np.linalg.norm(b - a, axis=1) / ra
    assert np.percentile(inward, 1) > 0.99, np.percentile(inward, [0, 1, 50])
    # the speed: numpy's, of the same smoothed field
    h = BOX / NG
    f = [gaussian_filter(VEL[..., k] - BULK[k], max(1.0, 0.2 * R / h), mode="wrap") for k in range(3)]
    u = (np.mod(a + at, BOX) / h - 0.5).T
    v = np.stack([map_coordinates(g, u, order=1, mode="grid-wrap") for g in f], -1)
    speed = -(v * a).sum(1) / ra
    got, off = bar_place(r["bar"], l["ca"])
    assert off.max() <= 3 and r["bar"]["label"] == "infall speed [km/s]" and r["bar"]["lo"] == 0, (off.max(), r["bar"]["label"])
    fast = r["bar"]["hi"]
    miss = np.abs(got * fast - np.clip(speed, 0, fast))
    assert miss.max() < 0.03 * fast and 0.6 * fast < speed.max() < 1.1 * fast, (miss.max(), fast, speed.max())


def t_infall_everywhere():
    """The whole box: the same clusters as balls of R200c, each with lines straight in, in its own frame, ending there."""
    r, _, _, l, b = shapes("cluster", PEAKS)
    assert r["cluster"] == 0 and r["note"].endswith("the 2 heaviest") and r["window"][0] == [0, 0, 0], (r["cluster"], r["note"], r["window"])
    R = np.array([r200c(core, top)[0] for _, core, top, _ in CLUSTERS])
    at = np.array([x for x, *_ in CLUSTERS])
    assert np.abs(near(b["x"] - at)).max() < 0.05 and np.abs(b["r"] / R - 1).max() < 0.03, (b, R)      # (the heaviest first)
    a, e = l["a"].astype(float), l["b"].astype(float)
    d = np.array([near(a - x) for x in at])
    far = np.linalg.norm(d, axis=2)
    of = (far / R[:, None]).argmin(0)
    d, far = d[of, np.arange(len(l))], far[of, np.arange(len(l))]
    assert min((of == k).sum() for k in (0, 1)) > 100 and (far > 0.95 * R[of]).all(), ((of == 0).sum(), (of == 1).sum(), (far / R[of]).min())
    inward = -((e - a) * d).sum(1) / np.linalg.norm(e - a, axis=1) / far
    assert np.percentile(inward, 2) > 0.95, np.percentile(inward, [0, 2, 50])


def t_catalogue():
    """The group catalogue's heaviest halos, by mass; its R200c and M200c; the others near it as balls, none far or tiny."""
    r, c, _, _, b = shapes("cluster", cluster=1)
    at, R = ball_of(c, r)
    assert np.abs(near(at - HALOS[0][:3])).max() < 0.01 and abs(R / HALOS[0][3] - 1) < 0.01, (at, R)
    assert r["subject"] == "M₂₀₀c = 1.3×10¹⁴ M☉" and r["note"] == "", (r["subject"], r["note"])
    assert r["clusters"][:3] == ["1 · 1.3×10¹⁴ M☉ · R₂₀₀c 1.60 Mpc", "2 · 5.0×10¹³ M☉ · R₂₀₀c 1.20 Mpc", "3 · 6.3×10¹² M☉ · R₂₀₀c 0.60 Mpc"], r["clusters"]
    assert len(b) == 1 and np.abs(near(b["x"][0] + np.array(r["window"][0]) - HALOS[2][:3])).max() < 0.01 and abs(b["r"][0] - 0.5) < 1e-3, b
    assert [k["text"] for k in r["key"]] == ["R₂₀₀c", "Halos"], r["key"]
    # one without its radii: said, and the density's peaks instead
    import h5py
    f = SIM / "groups_001" / "fof_subhalo_tab_001.0.hdf5"
    keep = f.read_bytes()
    try:
        with h5py.File(f, "a") as h:
            del h["Group/Group_R_Crit200"]
        r = preset("cluster")
        assert r["note"].startswith("no halos: ") and r["scene"]["lines"] > 1000 and len(r["clusters"]) == 2, r
    finally:
        f.write_bytes(keep)


def t_why_not():
    """What each needs, in a word."""
    assert preset("cluster", BARE)["why"] == "needs the velocity" and "needs the " in preset("ages", PEAKS)["why"], (preset("cluster", BARE), preset("ages", PEAKS))


# ------------------------------------------------------------------------------------------------- the app
def app(args, env):
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    e = {**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen", "LAMINA_ANALYSIS_CACHE": str(TMP / "cache"),
         "PATH": only_programs(TMP, []), **(env or {})}
    return subprocess.run([str(APP), *map(str, args)], capture_output=True, text=True, timeout=900, env=e)


def t_gpu():
    """The graphics card draws what the CPU draws (the pixels at an outline may differ), quick and full."""
    env = gpu_env()
    if env is None:
        raise Skip("no X display and no Xvfb")
    f = TMP / "scenes.json"
    rs = [{"id": p, "root": str(ROOT.parent), "output": str(ROOT), "lo": [0, 0, 0], "hi": [BOX] * 3, "detail": 128, "voids": [], "row": 0, "smoothing": SMOOTH, "cluster": k,
           "cam_before": {"yaw": 50, "pitch": -20, "width": 360, "height": 300, "scale": 9.0, "target": [12, 12, 12]},
           "cam": {"yaw": -35, "pitch": 25, "width": 360, "height": 300}, "fit": 0.92, "width": 360, "height": 300,
           "back": [0.1, 0.1, 0.12], "out": str(TMP / f"{p}{k}.gpu"), "quick": quick} for p, k in (("ages", 0), ("cluster", 0), ("cluster", 1)) for quick in (False, True)]
    f.write_text(json.dumps({"scenes": rs}))
    p = app(["--volume-check", f], env)
    if "no GPU" in p.stdout + p.stderr or "no RHI" in p.stdout + p.stderr:
        raise Skip((p.stdout + p.stderr).strip().splitlines()[-1][:200])
    assert p.returncode == 0, (p.stdout + p.stderr)[-2000:]
    j = json.loads(p.stdout[p.stdout.index("{"):])
    if not j.get("gpu"):
        raise Skip(str(j)[:200])
    assert len(j["scenes"]) == len(rs), len(j["scenes"])
    for s in j["scenes"]:
        assert "error" not in s and s["mean"] < 0.5 and s["over2"] < 0.02 and s["over24"] < 2e-3, (j["gpu"], s)


def steps(*st, env=None, root=ROOT):
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"tab": 5}, {"select": str(root)}, {"subtab": "3D"}] + list(st)}))
    p = app(["--root", TMP / "none", "--dir", ROOT.parent, "--dir", LATER.parent, "--dir", PEAKS.parent, "--dir", BARE.parent, "--explore-steps", f], env or {"LAMINA_RHI": "none"})
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout[p.stdout.index("["):])
    assert out[0].get("selected"), out[0]
    return out[1:]


def dumps(d):
    return [x["view3d"] for x in d if "outputs" in x]


SHOW = [{"set": {"view3d_toggle": True}}, {"wait3d": 60000, "dump": True}]
WAIT = {"wait3d": 120000, "dump": True}


def pick(name, **more):
    return {"set": {"view3d_preset": name, **{f"view3d_{k}": v for k, v in more.items()}}}


def t_app():
    """The menu's two entries, the clusters one by one, the whole box, a smoothing for the walls' times alone, the state and back."""
    d = steps(*SHOW, pick("Flow into clusters"), WAIT, {"set": {"view3d_cluster": 1}}, WAIT, {"set": {"view3d_cluster": 2}}, WAIT, {"state": True},
              {"set": {"view3d_cluster": 0}}, WAIT, pick("Formation time of walls"), WAIT, {"set": {"view3d_smoothing": 1.4}}, WAIT, pick("The map's field"), WAIT)
    first, whole, one, two, back, ages, wide, last = dumps(d)
    assert {"Formation time of walls", "Flow into clusters"} <= set(first["presets"]), first["presets"]
    for v in (whole, back):
        assert v["built"]["cluster"] == 0 and v["cluster"] == "Whole box" and v["lo"] == first["lo"] and v["hi"] == first["hi"] and v["settled"], v
    assert back["built"] == whole["built"], back["built"]
    at = lambda v, row: next([x, y] for k, x, y in v["void_outlines"] if k == row)      # noqa: E731
    hit = [[what, *at(whole, 2)] for what in ("move", "press", "release", "double", "release")]          # (a double click on the second)
    v = dumps(steps(*SHOW, pick("Flow into clusters"), {"wait3d": 120000}, {"gesture": {"on": "3d", "mouse": hit}}, WAIT))[-1]
    assert v["built"] == two["built"] and v["cluster"] == two["cluster"], v
    middle = lambda v: 0.5 * (np.array(v["lo"]) + v["hi"])      # noqa: E731
    for v, k in ((one, 0), (two, 1)):
        assert v["settled"] and v["built"]["cluster"] == k + 1 and v["cluster"] == v["built"]["clusters"][k] and "smoothing" not in v, v
        assert np.abs(near(middle(v) - HALOS[k][:3])).max() < 0.3 and v["title"].endswith(v["built"]["subject"]), (middle(v), v["title"])
        assert np.abs(np.array(v["camera"]["target"]) - middle(v)).max() < 0.3, (v["camera"], middle(v))
    assert ages["built"]["id"] == "ages" and ages["built"]["bar"] == ["folded at z", 0, 1] and ages["built"]["ticks"][0] == "0.5" and "cluster" not in ages, ages["built"]
    assert wide["smoothing"][0] == 1.4 and wide["built"]["shapes"] != ages["built"]["shapes"] and ages["settled"] and wide["settled"], wide["built"]
    assert last["preset"] == "" and "cluster" not in last and "built" not in last and last["tf"] == first["tf"], last
    s = [x["state"] for x in d if "state" in x][0]
    assert s["view3d_preset"] == "cluster" and s["view3d_one_cluster"] == 2, s
    v = dumps(steps({"restore": s}, {"set": {"view3d_toggle": True}}, WAIT))[0]
    assert v["built"]["cluster"] == 2 and v["built"]["shapes"] == two["built"]["shapes"] and v["lo"] == two["lo"], v
    # the third lies in the second's outskirts, nothing falls into it: said, and another can still be chosen
    none, on = dumps(steps({"restore": s}, {"set": {"view3d_toggle": True}}, {"wait3d": 120000}, {"set": {"view3d_cluster": 3}}, WAIT,
                           {"set": {"view3d_cluster": 2}}, WAIT))
    assert none["message"] == "Flow into clusters: nothing falls in here" and none["cluster"].startswith("3 · ") and on["built"] == two["built"], (none, on)
    v = dumps(steps({"restore": dict(s, view3d_one_cluster=3)}, {"set": {"view3d_toggle": True}}, {"wait3d": 120000}, pick("The map's field"), {"wait3d": 60000},
                    pick("Flow into clusters"), WAIT))[0]
    assert v["built"]["cluster"] == 0, v


def t_app_follows():
    """Another output while a preset is on: its own cluster, or why not, and back; the times at another snapshot."""
    d = dumps(steps(*SHOW, pick("Flow into clusters"), WAIT, {"set": {"view3d_cluster": 1}}, WAIT, {"select": str(PEAKS)}, WAIT, {"select": str(BARE)}, WAIT, {"select": str(ROOT)}, WAIT,
                    pick("Formation time of walls"), WAIT, {"select": str(LATER)}, WAIT, {"select": str(PEAKS)}, WAIT))
    _, _, one, peaks, bare, again, ages, later, none = d
    assert one["cluster"].startswith("1 · 1.3×10¹⁴") and peaks["cluster"].startswith("1 · 2.1×10¹⁴"), (one["cluster"], peaks["cluster"])
    assert bare["message"] == "Flow into clusters: needs the velocity" and "built" not in bare, bare
    assert "Flow into clusters (needs the velocity)" in bare["presets"], bare["presets"]
    assert again["built"]["shapes"] == one["built"]["shapes"], again["built"]
    assert ages["built"]["ticks"][0] == "0.5" and later["built"]["ticks"][0] == "0", (ages["built"], later["built"])
    assert none["message"].startswith("Formation time of walls: needs the ") and any(p.startswith("Formation time of walls (needs the ") for p in none["presets"]), none


def t_saved():
    """The saved pictures: a name of their own, the bar with its colours and ticks under the picture."""
    env = gpu_env()
    if env is None:
        raise Skip("no X display and no Xvfb")
    st = SHOW[:]
    for n, f in (("Formation time of walls", "ages"), ("Flow into clusters", "cluster")):
        st += [pick(n), {"wait3d": 120000}, *([{"set": {"view3d_cluster": 1}}, {"wait3d": 120000}] if f == "cluster" else []), {"save_info": True}, {"save_dialog": {"accept": False}}, {"save3d": {"path": str(TMP / f"{f}.png"), "side": 1500}}, WAIT]
    d = steps(*st, env=env)
    stems = [x["stem"] for x in d if "stem" in x]
    assert "_Formation-time-of-walls_" in stems[0] and "_Flow-into-clusters_" in stems[1] and stems[1].endswith("_cluster1"), stems
    assert all(x["dialog"]["enabled"]["colorbar"] for x in d if "dialog" in x)
    from PIL import Image
    for f, pid in (("ages", "ages"), ("cluster", "cluster")):
        a = np.asarray(Image.open(TMP / f"{f}.png").convert("RGB")).astype(int)
        r = preset(pid, **({"smoothing": SMOOTH} if pid == "ages" else {"cluster": 1}))
        ramp = np.array(r["bar"]["colours"])[8:248:8]
        # a row under the picture that runs through the bar's colours from left to right
        rows = a[int(0.85 * len(a)):]
        near_one = [(np.abs(rows[:, None, :, :] - c[None, None, None]).max(-1) <= 6).any(-1)[:, 0] for c in ramp]
        assert np.all(near_one, 0).sum() > 5, (f, np.sum(near_one, 0).max())


if __name__ == "__main__":
    for t in (t_ages, t_ages_later, t_cluster_measured, t_infall, t_infall_everywhere, t_catalogue, t_why_not, t_gpu, t_app, t_app_follows, t_saved):
        check(t.__name__, t)
    raise SystemExit(summary())
