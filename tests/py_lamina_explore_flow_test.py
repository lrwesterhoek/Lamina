"""Explore's flow lines in C++ (src/analysis/explore_flow.cc, `lamina explore flow`), reviewed against the launcher's
tests/reference/gui/flow.py, which they replace. Where they keep flow.py's rules they must equal it: numpy's default_rng jitter of
the seeds (SeedSequence + PCG64), the flow grid averaged by volume (block means, units, the trilinear sample, the .npy
kept in the cache: the same file names, each side reads the other's), the snapshots a line runs through and why there
are none, the steps in a, path lines and streaklines from flow.py's even seed lattice, with the canvas's opacity bands
and arrowheads. Where they changed (Luuk's choices, 15 Dec): the flow grid averaged by mass (sum rho v / sum rho, against
numpy), seeds placed by mass (their share of the window's mass), and evenly spaced streamlines (Jobard & Lefer) checked
by what they must do: follow the flow, keep their spacing, fill the window, close around a vortex, stay straight in a
uniform flow; each line's per-point flow across the slice and speed.
Usage:  python3 tests/py_lamina_explore_flow_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from _app_golden import AppGolden
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_flow_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)

import flow as F  # noqa: E402
import grids as G  # noqa: E402

words = AppGolden("py_lamina_explore_flow_test", TMP)

FLOW_N = 16
F.FLOW_N = FLOW_N
F.SLAB_BYTES = 40000          # several slabs per grid
F.CACHE_MIN_BYTES = 100000    # the 32^3 grids are kept
PY_CACHE = TMP / "py_cache"
CPP_CACHE = TMP / "cpp_cache"
F.CACHE_DIR = str(PY_CACHE)
SETTINGS = {"flow_n": FLOW_N, "slab_bytes": 40000, "cache_min_bytes": 100000, "cache_dir": str(CPP_CACHE),
            "weighting": "volume", "seeding": "area"}         # flow.py's rules
MASS = dict(SETTINGS, weighting="mass", seeding="mass", cache_dir=str(TMP / "cpp_mass_cache"))


def snapshot(path, box_kpc=35000.0, z=1.5, h=0.6774, om=0.3089, ol=0.6911):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        hd = f.create_group("Header")
        hd.attrs["BoxSize"] = box_kpc
        hd.attrs["Redshift"] = z
        hd.attrs["Time"] = 1.0 / (1.0 + z)
        hd.attrs["HubbleParam"] = h
        if om is not None:
            hd.attrs["Omega0"] = om
            hd.attrs["OmegaLambda"] = ol


def velocity(n, dim, rng, amp, phase, dtype=np.float32):
    """A smooth periodic flow with sinks, sources and vortices plus noise: (n,)*dim + (dim,)."""
    x = np.indices((n,) * dim).astype(float) * (2 * np.pi / n)
    comps = []
    for k in range(dim):
        o = (k + 1) % dim
        c = amp * (np.sin(x[k] + phase) + 0.6 * np.cos(2 * x[o] - phase) + 0.3 * np.sin(x[k] + x[o]))
        comps.append(c + 0.05 * amp * rng.standard_normal(c.shape))
    return np.stack(comps, axis=-1).astype(dtype)


def write(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.ascontiguousarray(a).tobytes())


def build(tmp):
    rng = np.random.default_rng(11)
    root = tmp / "data"
    sim = root / "TNG50-3-Dark"
    for snap, z, n in ((33, 2.0, 16), (50, 1.0, 32), (67, 0.5, 16), (99, 0.0, 16)):
        d = sim / f"snapdir_{snap:03d}"
        snapshot(d / f"combined_{snap:03d}.hdf5", z=z)
        write(d / "ps_output.a_den", (rng.random((n,) * 3) + 0.5).astype(np.float32))
        write(d / "ps_output.a_vel", velocity(n, 3, rng, 300.0 * (1 + z) ** -0.5, 0.2 * snap))
    # a DTFE run at z = 1 too (the PS one is picked), and one without a velocity grid at z = 3
    write(sim / "snapdir_050" / "output.den", (rng.random((16,) * 3) + 0.5).astype(np.float32))
    write(sim / "snapdir_050" / "output.vel", velocity(16, 3, rng, 250.0, 1.0))
    snapshot(sim / "snapdir_025" / "combined_025.hdf5", z=3.0)
    write(sim / "snapdir_025" / "ps_output.a_den", (rng.random((16,) * 3) + 0.5).astype(np.float32))
    # another simulation with one snapshot only, float64, no cosmology in its header
    s2 = root / "TNG100-3-Dark" / "snapdir_099"
    snapshot(s2 / "combined_099.hdf5", box_kpc=75000.0, z=0.0, om=None)
    write(s2 / "ps_output.a_den", (rng.random((12,) * 3) + 0.5).astype(np.float64))
    write(s2 / "ps_output.a_vel", velocity(12, 3, rng, 400.0, 0.7, np.float64))
    c1 = tmp / "custom"
    for name, z in (("plane_a", 1.0), ("plane_b", 0.0)):       # 2D, open box, two redshifts
        write(c1 / f"{name}.a_den", (rng.random((24, 24)) + 0.5).astype(np.float32))
        write(c1 / f"{name}.a_vel", velocity(24, 2, rng, 200.0, z))
        (c1 / f"{name}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 10, 0, 10], "dim": 2,
                                                         "redshift": z, "periodic": False}))
    c2 = tmp / "shapes"                       # designed 2D flows on an open 20 Mpc box, z = 0
    n = 64
    x = (np.indices((n, n)).astype(float) + 0.5) * (20.0 / n) - 10.0
    flows = {"uniform": (np.full((n, n), 120.0), np.full((n, n), 50.0)),
             "vortex": (-x[1] * 30.0, x[0] * 30.0),
             "saddle": (x[0] * 25.0, -x[1] * 25.0)}
    for name, (u, v) in flows.items():
        write(c2 / f"{name}.a_vel", np.stack([u, v], -1).astype(np.float32))
        write(c2 / f"{name}.a_den", np.exp(x[0] / 4.0).astype(np.float32))         # mass piled up at high x
        (c2 / f"{name}.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 20, 0, 20], "dim": 2,
                                                         "redshift": 0.0, "periodic": False}))
    return root, [str(c1), str(c2)]


def lamina(args, reqs, **env):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} not built")
    p = subprocess.run([str(LAMINA), "explore", *args], input=json.dumps(reqs), capture_output=True, text=True,
                       timeout=900, env=dict(os.environ, **env))
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def num(x):
    return float(x) if isinstance(x, str) else (np.nan if x is None else float(x))


def arr(a):
    return np.array([[num(v) for v in p] for p in a], float).reshape(-1, 2) if len(a) else np.zeros((0, 2))


def eq(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


ROOT, DIRS = build(TMP)
ARGS = ["flow", "--root", str(ROOT)] + [x for d in DIRS for x in ("--dir", d)]
OUTS = [o for _t, o in G.find_outputs(str(ROOT), DIRS)]
BY_ROOT = {str(o.root): o for o in OUTS}


def t_seeds():
    rng = np.random.default_rng(3)
    reqs, want = [], []
    for _ in range(60):
        lo = rng.uniform(-50, 50, 2)
        hi = lo + rng.uniform(0.5, 80, 2)
        count, seed = int(rng.integers(1, 40)), int(rng.choice([0, 1, 2, 7, 12345, 2 ** 40 + 3, 2 ** 52 + 5]))
        reqs.append({"op": "seeds", "lo": lo.tolist(), "hi": hi.tolist(), "count": count, "seed": seed})
        want.append(F.seed_points(lo, hi, count, rng_seed=seed))
    got = lamina(ARGS, reqs)
    for r, g, w in zip(reqs, got, want):
        assert eq(arr(g["seeds"]), w), (r, arr(g["seeds"])[:3], w[:3])
    return f"{len(reqs)} seed lattices bit-equal (numpy's SeedSequence + PCG64)"


def t_grid():
    rng = np.random.default_rng(5)
    reqs, want = [], []
    for o in OUTS:
        why = F.flow_why(o)
        pts = None
        if not why:
            lo, ln = np.asarray(o.lo, float)[: o.dim], np.asarray(o.length, float)[: o.dim]
            pts = np.concatenate([lo + rng.uniform(-0.3, 1.3, (200, o.dim)) * ln,
                                  lo + (np.arange(4)[:, None] / 4.0) * ln])        # outside the box, at its faces
        reqs.append(dict(SETTINGS, op="grid", output=str(o.root), values=True,
                         points=[] if pts is None else pts.ravel().tolist()))
        if why:
            want.append({"error": why})
            continue
        g = F.flow_grid(o)
        c = F.cosmology(o)
        want.append({"m": g.m, "vmax": g.vmax, "a": g.a, "periodic": g.periodic, "source": g.source,
                     "samples": g.sample(pts).ravel(), "values": g.v.ravel().astype(float),
                     "cosmo": [c["H0"], c["Om"], c["OL"]], "level": F.flow_level(o.n)})
    got = lamina(ARGS, reqs)
    kept = 0
    for r, g, w in zip(reqs, got, want):
        if "error" in w:
            assert g.get("error"), (r["output"], w["error"])
            continue
        assert "error" not in g, (r["output"], g["error"])
        for k in ("m", "periodic", "source", "level"):
            assert g[k] == w[k], (r["output"], k, g[k], w[k])
        for k in ("vmax", "a"):
            assert num(g[k]) == w[k], (r["output"], k, g[k], w[k])
        assert eq([num(x) for x in g["cosmo"]], w["cosmo"]), (r["output"], g["cosmo"], w["cosmo"])
        assert eq([num(x) for x in g["values"]], w["values"]), (r["output"], "values")
        assert eq([num(x) for x in g["samples"]], w["samples"]), (r["output"], "samples")
    py_files = sorted(p.name for p in PY_CACHE.glob("*.npy"))
    cpp_files = sorted(p.name for p in CPP_CACHE.glob("*.npy") if not p.name.endswith(".rho.npy"))
    assert py_files and py_files == cpp_files, (py_files, cpp_files)
    for name in py_files:                          # each side's file is the other's, to the byte
        assert (PY_CACHE / name).read_bytes() == (CPP_CACHE / name).read_bytes(), name
        kept += 1
    # C++ reads Python's file (its own removed), Python reads C++'s
    for p in CPP_CACHE.glob("*.npy"):
        if not p.name.endswith(".rho.npy"):
            p.write_bytes((PY_CACHE / p.name).read_bytes())
    again = lamina(ARGS, reqs)
    assert all(a.get("values") == b.get("values") for a, b in zip(again, got))
    # without a cache_dir: lamina's own cache (LAMINA_CACHE_DIR/flow), as its void catalogues
    own = Path(os.environ["LAMINA_CACHE_DIR"]) / "flow"
    lamina(ARGS, [{k: v for k, v in r.items() if k != "cache_dir"} for r in reqs])
    own_files = sorted(p.name for p in own.glob("*.npy") if not p.name.endswith(".rho.npy"))
    assert own_files == py_files, ("not in lamina's cache", own_files, py_files)
    return f"{len(reqs)} outputs: values, samples, units, sources equal; {kept} cached flow grids identical files"


def t_cache_cap():
    """The flow grids kept on disk stay within their size cap (cache_cap_bytes; LAMINA_FLOW_CACHE_GB, 5 GB by
    default): once one is written, the least recently used go first -- never one used in the last 10 minutes -- and a
    grid read from the cache counts as used then."""
    cap_dir = TMP / "cap_cache"
    shutil.rmtree(cap_dir, ignore_errors=True)
    o = next(o for o in OUTS if o.n == 32 and not F.flow_why(o))
    base = dict(SETTINGS, op="grid", output=str(o.root), cache_dir=str(cap_dir))
    lamina(ARGS, [base])
    mine = sorted(p.name for p in cap_dir.glob("*.npy"))
    assert mine, "nothing kept"
    size = sum((cap_dir / p).stat().st_size for p in mine)
    # four older files (an hour and more ago) and one from 5 minutes ago
    now = time.time()
    for i, age in enumerate((7200, 5400, 3600, 3700, 300)):
        f = cap_dir / f"old{i}.npy"
        f.write_bytes(b"x" * size)
        os.utime(f, (now - age, now - age))
    # a grid written anew (its file removed): the cap applies, the oldest go first, the recent one stays
    for p in mine:
        (cap_dir / p).unlink()
    lamina(ARGS, [dict(base, cache_cap_bytes=3 * size)])
    left = sorted(p.name for p in cap_dir.glob("*.npy"))
    assert set(mine) <= set(left) and "old4.npy" in left, left
    assert "old0.npy" not in left and "old1.npy" not in left, left
    assert sum((cap_dir / p).stat().st_size for p in left) <= 3 * size, left
    # read from the cache: its time is now (used), so it outlives older ones
    for p in mine:
        os.utime(cap_dir / p, (now - 9000, now - 9000))
    lamina(ARGS, [base])
    assert all((cap_dir / p).stat().st_mtime > now - 60 for p in mine)
    return f"cap {3 * size} B: kept {left}"


def t_series():
    reqs = [{"op": "series", "output": str(o.root)} for o in OUTS] + [{"op": "series", "output": ""}]
    got = lamina(ARGS, reqs)
    for r, g, o in zip(reqs, got, OUTS + [None]):
        want = [str(b.root) for b in F.series(o, OUTS)] if o is not None else []
        assert g["series"] == want, (r["output"], g["series"], want)
        for k, why in (("gap", F.series_gap(o, OUTS)), ("why", F.flow_why(o)), ("why_across", F.flow_why(o, across=True))):
            assert bool(g[k]) == bool(why), (r["output"], k, g[k], why)
    return f"{len(reqs)} outputs: the series, and which have none or a gap, or no flow"


def t_words():
    """Why an output has no flow lines, or none across the redshifts."""
    got = lamina(ARGS, [{"op": "series", "output": str(o.root)} for o in OUTS] + [{"op": "series", "output": ""}])
    for k, what in (("why", "no flow lines"), ("why_across", "no flow across redshifts"), ("gap", "a gap in the redshifts")):
        words.messages(what, [g[k] for g in got if g[k]])


def t_steps():
    rng = np.random.default_rng(8)
    reqs, want = [], []
    for o in OUTS:
        chain = F.series(o, OUTS)
        if len(chain) < 2:
            continue
        zs = [float(b.redshift) for b in chain]
        for _ in range(6):
            z0, z1 = rng.choice(zs, 2, replace=False)
            run = F.between(chain, z0, z1)
            flow = F.Flow([F.flow_grid(b) for b in run], F.cosmology(o))
            a0, a1 = 1 / (1 + z0), 1 / (1 + z1)
            ar = float(rng.uniform(min(a0, a1) - 0.05, max(a0, a1) + 0.05))
            lo, ln = np.asarray(o.lo, float)[: o.dim], np.asarray(o.length, float)[: o.dim]
            pts = lo + rng.uniform(0, 1, (30, o.dim)) * ln
            reqs.append(dict(SETTINGS, op="steps", output=str(o.root), z0=float(z0), z1=float(z1), a0=a0, a1=a1,
                             a_rate=ar, points=pts.ravel().tolist()))
            want.append((flow.steps(a0, a1), flow.k, flow.hmin, flow.rate(pts, ar).ravel()))
    got = lamina(ARGS, reqs)
    for r, g, (st, k, hmin, rate) in zip(reqs, got, want):
        assert "error" not in g, g
        assert eq([num(x) for x in g["steps"]], st), (r, len(g["steps"]), len(st))
        assert eq([num(x) for x in g["k"]], k), (r, g["k"], k)
        assert num(g["hmin"]) == hmin
        assert eq([num(x) for x in g["rate"]], rate), r
    return f"{len(reqs)} runs between redshifts: steps, 1/(a^2 H), the rate dx/da equal"


def python_compute(r):
    o = BY_ROOT[r["output"]]
    req = {"mode": r["mode"], "output": o, "axis": r["axis"], "rest": r["rest"], "position": r["position"],
           "window": (r["lo"], r["hi"]), "count": r["count"], "chain": F.series(o, OUTS),
           "other": BY_ROOT.get(r.get("other", ""))}
    try:
        res = F.compute(req)
    except Exception as e:      # noqa: BLE001
        return {"error": f"{e}"}
    lo, hi = np.asarray(r["lo"], float), np.asarray(r["hi"], float)
    res["bands"] = F.bands(res["lines"], r["mode"], lo, hi)
    res["head_fractions"] = F.head_fractions(res["heads"], lo, hi)
    return res


def compare_compute(r, g, w):
    if "error" in w:
        assert "error" in g, (r, "C++ drew lines where Python raised", w["error"])
        return 0
    assert "error" not in g, (r, g["error"])
    assert len(g["lines"]) == len(w["lines"]), (r, len(g["lines"]), len(w["lines"]))
    for i, (gl, wl) in enumerate(zip(g["lines"], w["lines"])):
        assert eq(arr(gl), np.asarray(wl, float)), (r, "line", i, len(gl), len(wl))
    gh = np.array([[num(v) for v in h] for h in g["heads"]], float).reshape(-1, 5)
    assert eq(gh, np.asarray(w["heads"], float).reshape(-1, 5)), (r, "heads")
    assert g["grids"] == w["grids"] and g["snapshots"] == w["snapshots"], (g["grids"], w["grids"])
    assert eq([num(x) for x in g["z"]], [np.nan if x is None else float(x) for x in w["z"]]), (g["z"], w["z"])
    if w["dots"] is None:
        assert g["dots"] is None
    else:
        assert eq(arr(g["dots"]), w["dots"])
    for k in ("moved", "out_of_plane", "z_other"):
        if k in w:
            assert num(g[k]) == float(w[k]), (r, k, g[k], w[k])
    assert len(g["bands"]) == len(w["bands"]), (r, "bands")
    for gb, (alpha, segs) in zip(g["bands"], w["bands"]):
        assert num(gb["alpha"]) == alpha
        assert eq(np.array([[num(v) for v in s] for s in gb["segments"]], float).reshape(-1, 4),
                  np.asarray(segs).reshape(-1, 4)), (r, "band segments")
    gf = np.array([[num(v) for v in h] for h in g["head_fractions"]], float).reshape(-1, 5)
    assert eq(gf, np.asarray(w["head_fractions"], float).reshape(-1, 5)), (r, "head fractions")
    return len(w["lines"])


def compute_requests(rng, modes):
    reqs = []
    for o in OUTS:
        if F.flow_why(o):
            continue
        chain = F.series(o, OUTS)
        lo3, ln3 = np.asarray(o.lo, float), np.asarray(o.length, float)
        for mode in modes:
            others = [b for b in chain if b is not o] if mode != "stream" else [None]
            if mode != "stream" and not others:
                others = [None]
            for other in others[:2]:
                axis = int(rng.integers(0, 3)) if o.dim == 3 else 2
                rest = [a for a in range(3) if a != axis] if o.dim == 3 else [0, 1]
                f0, f1 = sorted(rng.uniform(-0.1, 1.1, 2)), sorted(rng.uniform(-0.1, 1.1, 2))
                lo = [lo3[rest[0]] + f0[0] * ln3[rest[0]], lo3[rest[1]] + f1[0] * ln3[rest[1]]]
                hi = [lo3[rest[0]] + max(f0[1], f0[0] + 0.2) * ln3[rest[0]],
                      lo3[rest[1]] + max(f1[1], f1[0] + 0.2) * ln3[rest[1]]]
                pos = float(lo3[axis] + rng.uniform(0, 1) * ln3[axis]) if o.dim == 3 else 0.0
                reqs.append(dict(SETTINGS, op="compute", mode=mode, output=str(o.root),
                                 other="" if other is None else str(other.root), axis=axis, rest=rest,
                                 position=pos, lo=lo, hi=hi, count=int(rng.choice([3, 6, 12, 25]))))
    return reqs


def t_paths():
    rng = np.random.default_rng(21)
    reqs = compute_requests(rng, ("path", "streak"))
    got = lamina(ARGS, reqs)
    lines = sum(compare_compute(r, g, python_compute(r)) for r, g in zip(reqs, got))
    return f"{len(reqs)} requests, {lines} path lines and streaklines bit-equal (bands, heads, dots, medians too)"


def t_mass_grid():
    o = next(o for o in OUTS if o.n == 32)          # the 32^3 output: 2^3 blocks
    g = lamina(ARGS, [dict(MASS, op="grid", output=str(o.root), values=True, points=[])])[0]
    vel = np.fromfile(o.files["velocity"].path, np.float32).reshape(32, 32, 32, 3).astype(float)
    rho = np.fromfile(o.files["density"].path, np.float32).reshape(32, 32, 32).astype(float)
    b = lambda a: a.reshape(16, 2, 16, 2, 16, 2, *a.shape[3:]).sum(axis=(1, 3, 5))       # noqa: E731
    want = (b(vel * rho[..., None]) / b(rho)[..., None]).astype(np.float32) * np.float32(o.velocity_factor("velocity"))
    got = np.array([num(x) for x in g["values"]], float).reshape(want.shape)
    err = np.max(np.abs(got - want) / (np.abs(want) + 1e-3))
    assert err < 1e-5, err
    assert "by mass" in g["source"], g["source"]
    vol = lamina(ARGS, [dict(SETTINGS, op="grid", output=str(o.root), values=True, points=[])])[0]
    moved = np.max(np.abs(got - np.array([num(x) for x in vol["values"]]).reshape(want.shape)))
    assert moved > 1.0, moved          # the weighting changes these noisy blocks by km/s
    return f"mass-weighted 2^3 blocks == numpy's sum(rho v) / sum(rho) to {err:.1e}; {moved:.1f} km/s from the volume mean"


def t_mass_seeds():
    o = BY_ROOT[str(Path(DIRS[1]) / "uniform")]
    for count in (5, 12):
        r = dict(MASS, op="mass_seeds", output=str(o.root), axis=2, rest=[0, 1], position=0.0, lo=[2.0, 3.0],
                 hi=[18.0, 17.0], count=count, seed=0)
        a, b = lamina(ARGS, [r, r])
        assert a == b, "not the same every time"
        s = arr(a["seeds"])
        assert len(s) == count * count
        assert np.all((s >= [2, 3]) & (s <= [18, 17])), "a seed outside the window"
        # the density exp(x / 4) over x in [-8, 8] (box coordinates 2..18): the share of seeds right of the middle
        xs = s[:, 0] - 10.0
        want = (np.exp(2.0) - 1.0) / (np.exp(2.0) - np.exp(-2.0))
        got = float(np.mean(xs > 0))
        assert abs(got - want) < 1.5 / count, (got, want)
    lamina(ARGS, [dict(r, seeding="area", op="mass_seeds", output=str(BY_ROOT[str(Path(DIRS[0]) / "plane_a")].root))])
    return f"seeds follow the mass ({got:.2f} of them where {want:.2f} of the mass is), the same every time"


def stream(name, count=10, lo=(0.5, 0.5), hi=(19.5, 19.5)):
    o = BY_ROOT[str(Path(DIRS[1]) / name)]
    r = dict(MASS, op="compute", mode="stream", output=str(o.root), axis=2, rest=[0, 1], position=0.0,
             lo=list(lo), hi=list(hi), count=count)
    g = lamina(ARGS, [r])[0]
    assert "error" not in g, g
    return o, g, [arr(l) for l in g["lines"]]


def t_even_streamlines():
    notes = []
    # a uniform flow: straight parallel lines, d_sep apart, along (120, 50)
    _o, g, lines = stream("uniform")
    dsep = 19.0 / 10
    d = np.array([120.0, 50.0]) / 130.0
    for ln in lines:
        steps = np.diff(ln, axis=0)
        assert np.all(steps @ d > 0), "a line runs against the flow"
        cross = np.abs(steps[:, 0] * d[1] - steps[:, 1] * d[0])
        assert cross.max() < 1e-9, cross.max()
    offs = np.sort([ln[0] @ np.array([-d[1], d[0]]) for ln in lines])
    gaps = np.diff(offs)
    assert gaps.min() > 0.45 * dsep and np.median(gaps) < 1.3 * dsep, (gaps.min(), np.median(gaps), dsep)
    notes.append(f"uniform: {len(lines)} straight lines, gaps {np.median(gaps):.2f} (d_sep {dsep:.2f})")
    # a vortex: lines close into circles about the centre, the radius steady along each
    _o, g, lines = stream("vortex")
    closed = 0
    for ln in lines:
        rad = np.hypot(ln[:, 0] - 10, ln[:, 1] - 10)
        if len(ln) > 20 and np.hypot(*(ln[0] - ln[-1])) < 0.6 * dsep:
            closed += 1
            assert np.ptp(rad) < 0.05 * rad.mean() + 0.05, (np.ptp(rad), rad.mean())
        steps = np.diff(ln, axis=0)
        mid = 0.5 * (ln[1:] + ln[:-1]) - 10.0
        assert np.all(steps[:, 0] * -mid[:, 1] + steps[:, 1] * mid[:, 0] > 0), "against the vortex"
    assert closed >= 3, closed
    notes.append(f"vortex: {closed} closed circles of {len(lines)}")
    # spacing and coverage everywhere: no two lines closer than d_sep / 2 (less a step); every lattice point within
    # 1.5 d_sep of a line (the saddle's stagnation point aside)
    for name in ("uniform", "vortex", "saddle"):
        _o, g, lines = stream(name)
        pts = np.concatenate([np.c_[ln, np.full(len(ln), i)] for i, ln in enumerate(lines)])
        from scipy.spatial import cKDTree
        tree = cKDTree(pts[:, :2])
        pairs = tree.query_pairs(0.5 * dsep * 0.9, output_type="ndarray")
        other = pairs[pts[pairs[:, 0], 2] != pts[pairs[:, 1], 2]]
        assert len(other) == 0, (name, len(other))
        lat = (np.indices((12, 12)).reshape(2, -1).T + 0.5) * (19.0 / 12) + 0.5
        far = tree.query(lat)[0]
        if name == "saddle":
            far = far[np.hypot(lat[:, 0] - 10, lat[:, 1] - 10) > 2.0]
        assert far.max() < 1.5 * dsep, (name, far.max())
        assert len(g["across"]) == len(lines) and all(len(a) == len(l) for a, l in zip(g["across"], lines))
        sp = np.concatenate([[num(v) for v in s] for s in g["speed"]])
        assert np.all(sp > 0)
        notes.append(f"{name}: {len(lines)} lines, gaps kept, window filled")
    return "; ".join(notes)


def t_paths_mass():
    rng = np.random.default_rng(31)
    reqs = [dict(r, **{k: v for k, v in MASS.items()}) for r in compute_requests(rng, ("path", "streak")) if r["other"]][:6]
    got = lamina(ARGS, reqs)
    for r, g in zip(reqs, got):
        assert "error" not in g, (r, g["error"])
        o = BY_ROOT[r["output"]]
        assert len(g["across"]) == (len(g["lines"]) if o.dim == 3 else 0)
        for ln, off in zip(g["lines"], g["across"]):
            assert len(ln) == len(off)
    return f"{len(reqs)} path/streak requests with mass seeds and the flow grid by mass run, offsets per point"


def t_resolution():
    """The flow resolution: path lines and streaklines read two snapshots at a time (hold_bytes) equal the ones that
    hold every snapshot, also by mass; 'resolution' at flow_n equals the default, above it the grid's own cells."""
    rng = np.random.default_rng(41)
    base = [r for r in compute_requests(rng, ("path", "streak")) if r["other"]][:6]
    base += [dict(r, **MASS) for r in base[:3]]
    held = lamina(ARGS, base)
    two = lamina(ARGS, [dict(r, hold_bytes=1) for r in base])
    for r, a, b in zip(base, held, two):
        assert "error" not in a and "error" not in b, (r, a.get("error"), b.get("error"))
        assert len(a["lines"]) == len(b["lines"]) > 0, r
        for la, lb in zip(a["lines"], b["lines"]):
            assert eq(arr(la), arr(lb)), (r, "two at a time != all held")
        assert all("two held at a time" in g for g in b["grids"]) and not any("two held" in g for g in a["grids"]), \
            (a["grids"], b["grids"])
    # again: the fastest speeds now come from the cache
    again = lamina(ARGS, [dict(r, hold_bytes=1) for r in base[:2]])
    for a, b in zip(held, again):
        assert all(eq(arr(la), arr(lb)) for la, lb in zip(a["lines"], b["lines"]))
    o = next(o for o in OUTS if o.n == 32 and not F.flow_why(o))
    r0 = dict(SETTINGS, op="compute", mode="stream", output=str(o.root), axis=2, rest=[0, 1],
              position=float(o.lo[2] + 0.4 * o.length[2]), lo=[float(o.lo[0]), float(o.lo[1])],
              hi=[float(o.lo[0] + o.length[0]), float(o.lo[1] + o.length[1])], count=8)
    d, same, full = lamina(ARGS, [r0, dict(r0, resolution=FLOW_N), dict(r0, resolution=32)])
    assert d["grids"] == same["grids"] and all(eq(arr(x), arr(y)) for x, y in zip(d["lines"], same["lines"]))
    assert "32³" in full["grids"][0] and "averaged" not in full["grids"][0], full["grids"]
    assert len(full["lines"]) > 0
    return f"{len(base)} path/streak requests equal two at a time (vmax cached), stream at {FLOW_N} = default, at 32: " \
           f"{full['grids'][0]}"


def t_in_place():
    """A resolution above the quick one, grids at their own cells: the velocity files are read only where the lines pass
    (block_reader.h) and streamlines take the two planes round their slice; every line equals the ones off the whole
    files, the first time (the fastest speeds found) as well as later (kept)."""
    rng = np.random.default_rng(43)
    cache = TMP / "in_place_cache"
    small = dict(flow_n=8, resolution=32, cache_dir=str(cache))
    reqs = [dict(r, **small) for _ in range(3) for r in compute_requests(rng, ("stream", "path", "streak"))]
    reqs = [r for r in reqs if r["mode"] == "stream" or r["other"]]
    whole = lamina(ARGS, reqs, LAMINA_NO_BLOCK_READS="1")
    shutil.rmtree(cache, ignore_errors=True)
    first = lamina(ARGS, reqs)
    kept = sorted(cache.glob("vmax/*.txt"))
    assert kept, "the fastest speeds were not kept"
    again = lamina(ARGS, reqs)
    copied = lamina(ARGS, reqs, LAMINA_NO_MMAP="1")
    lines = 0
    for r, w, *others in zip(reqs, whole, first, again, copied):
        assert "error" not in w, (r, w["error"])
        for g in others:
            assert g == w, (r, {k for k in w if g.get(k) != w[k]})
        lines += len(w["lines"])
    modes = {m: sum(r["mode"] == m for r in reqs) for m in ("stream", "path", "streak")}
    return f"{lines} lines of {modes} requests identical read in parts, whole and without a mapping"


# ---------------------------------------------------------------------- particle paths (matched by ID)
P_H, P_OM, P_OL, P_BOX = 0.6774, 0.3089, 0.6911, 35000.0       # the merged files' h-free kpc box


def p_hubble(a):
    return 100.0 * P_H * np.sqrt(P_OM / a ** 3 + (1.0 - P_OM - P_OL) / a ** 2 + P_OL)


def mix64(z):
    z = np.asarray(z, np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return z ^ (z >> np.uint64(31))


def p_build(tmp, counted=False):
    """Dark-matter particles on X(a) = X0 + S a^2 (Mpc, periodic), stored as TNG's merged files store them: h-free
    ckpc float32 positions, sqrt(a) times the peculiar velocity, uint64 IDs, in a different order in every snapshot.
    The particle file at z = 2 has no PartType1 (an end without particles). 'counted': the IDs are 1 to n, as TNG's."""
    import h5py
    rng = np.random.default_rng(41 + counted)
    n, L = 6000, P_BOX / 1000.0
    ids = np.unique(rng.integers(0, 2 ** 63, n + 50, dtype=np.uint64))[:n] * np.uint64(2) + np.uint64(1)   # high bit too
    ids = np.arange(1, n + 1, dtype=np.uint64) if counted else ids
    ids = ids[rng.permutation(n)]
    x0 = rng.uniform(0, L, (n, 3))
    sv = rng.normal(0, 4.0, (n, 3))                 # up to ~15 Mpc between z = 1 and 0: many cross the box's faces
    root = tmp / ("pdata1" if counted else "pdata")
    sim = root / "TNG50-3-Dark"
    for snap, z in ((33, 2.0), (50, 1.0), (67, 0.5), (99, 0.0)):
        d = sim / f"snapdir_{snap:03d}"
        f = d / f"combined_{snap:03d}.hdf5"
        snapshot(f, box_kpc=P_BOX, z=z, h=P_H, om=P_OM, ol=P_OL)
        write(d / "ps_output.a_den", (rng.random((16,) * 3) + 0.5).astype(np.float32))
        write(d / "ps_output.a_vel", velocity(16, 3, rng, 300.0, 0.1 * snap))
        if snap == 33:
            continue
        a = 1.0 / (1.0 + z)
        x = np.mod(x0 + sv * a * a, L)
        vpec = a * a * p_hubble(a) * 2.0 * sv * a
        o = rng.permutation(n)
        with h5py.File(f, "a") as h:
            g = h.create_group("PartType1")
            g["Coordinates"] = (x[o] / L * P_BOX).astype(np.float32)
            g["ParticleIDs"] = ids[o]
            g["Velocities"] = (vpec[o] / np.sqrt(a)).astype(np.float32)
    outs = [o for _t, o in G.find_outputs(str(root), [])]
    return root, {round(float(o.redshift), 3): str(o.root) for o in outs}, (ids, x0, sv)


def p_read(path):
    import h5py
    with h5py.File(path, "r") as h:
        a = 1.0 / (1.0 + float(h["Header"].attrs["Redshift"]))
        box = float(h["Header"].attrs["BoxSize"])
        pt = h["PartType1"]
        return a, np.asarray(pt["ParticleIDs"][:]), np.mod(pt["Coordinates"][:].astype(float) / box, 1.0), \
            pt["Velocities"][:].astype(float) * np.sqrt(a)


def p_expect(files, a_shown, axis, rest, pos, hw, lo, hi, count, truth):
    """The lines particle_paths must draw, worked out here from the files alone, and the true X0 + S a^2 curves."""
    L = P_BOX / 1000.0
    snaps = sorted((p_read(f) for f in files), key=lambda s: s[0])
    at = int(np.argmin([abs(s[0] - a_shown) for s in snaps]))
    _a, ids, fr, _v = snaps[at]
    x = fr * L
    off = np.mod(x[:, axis] - pos + 0.5 * L, L) - 0.5 * L
    keep = np.abs(off) <= hw
    for j in range(2):
        v = lo[j] + np.mod(x[:, rest[j]] - lo[j], L)
        keep &= v <= hi[j]
        x[:, rest[j]] = v
    x[:, axis] = pos + off
    idx = np.nonzero(keep)[0]
    idx = idx[np.argsort(mix64(ids[idx]), kind="stable")][:count * count]
    idx = idx[np.argsort(ids[idx])]
    a_s = np.array([s[0] for s in snaps])
    t = np.linspace(a_s[0], a_s[-1], 96)
    lines, true = [], []
    tid, tx0, tsv = truth
    for i in idx:
        X, M = [], []
        for a, sid, sfr, svel in snaps:
            r = int(np.nonzero(sid == ids[i])[0][0])
            X.append(sfr[r] * L)
            M.append(svel[r] / (a * a * p_hubble(a)))
        X[at] = x[i].copy()
        for j in range(at + 1, len(X)):
            X[j] = X[j] - L * np.rint((X[j] - X[j - 1]) / L)
        for j in range(at - 1, -1, -1):
            X[j] = X[j] - L * np.rint((X[j] - X[j + 1]) / L)
        X, M = np.array(X), np.array(M)
        j = np.clip(np.searchsorted(a_s, t, side="left") - 1, 0, len(a_s) - 2)
        h = a_s[j + 1] - a_s[j]
        u = np.clip((t - a_s[j]) / h, 0, 1)[:, None]
        c = ((1 + 2 * u) * (1 - u) ** 2 * X[j] + u * (1 - u) ** 2 * h[:, None] * M[j] + u * u * (3 - 2 * u) * X[j + 1]
             + u * u * (u - 1) * h[:, None] * M[j + 1])
        lines.append(c[:, rest])
        k = int(np.nonzero(tid == ids[i])[0][0])
        q = tx0[k] + tsv[k] * t[:, None] ** 2
        q += x[i] - (tx0[k] + tsv[k] * a_s[at] ** 2)            # the shown position as picked (a box shift)
        true.append(q[:, rest])
    return lines, true


def t_particles():
    n, slices = 0, 0
    for counted in (False, True):
        k, m = particles_of(counted)
        n, slices = n + k, slices + m
    return f"{n} particle paths over {slices} slices: the picked particles, their IDs followed through shuffled " \
           f"files, the Hermite curves (= X0 + S a^2 within 2e-3 Mpc), chunked reads equal, slices moved after the " \
           f"first (off the rows kept), IDs from 1 to n and of any size, an end without particles"


def particles_of(counted):
    proot, by_z, truth = p_build(TMP, counted)
    pargs = ["flow", "--root", str(proot)]
    files = {z: str(next(Path(r).parent.glob("combined_*.hdf5"))) for z, r in by_z.items() if z < 2}
    cases = [(0.5, 0.0, 2, 3.0, 0.8, [-4.0, 5.0], [20.0, 30.0], 7),     # z 0.5 -> 0, a window over the box's face
             (0.5, 1.0, 0, 30.0, 1.5, [0.0, 0.0], [35.0, 35.0], 12),     # z 0.5 -> 1 (the shown end is the late one)
             (0.0, 1.0, 1, 17.5, 0.0, [10.0, 10.0], [25.0, 25.0], 30),   # three snapshots; half_width: half a cell
             # the same snapshots again, the slice moved: across the box's faces, few and all of its particles, a window
             (0.0, 1.0, 1, 0.0, 1.1, [0.0, 0.0], [35.0, 35.0], 6),
             (0.0, 1.0, 1, 34.9, 0.4, [0.0, 0.0], [35.0, 35.0], 60),
             (0.0, 1.0, 1, 35.0, 0.4, [20.0, 30.0], [40.0, 41.0], 9),
             (0.0, 1.0, 1, 12.0, 17.4, [0.0, 0.0], [35.0, 35.0], 40),    # nearly the whole box
             (0.5, 0.0, 2, 30.2, 0.3, [0.0, 0.0], [35.0, 35.0], 11),
             ]
    reqs = []
    for z, z2, axis, pos, hw, lo, hi, count in cases:
        rest = [a for a in range(3) if a != axis]
        reqs.append(dict(SETTINGS, op="compute", mode="particles", output=by_z[z], other=by_z[z2], axis=axis,
                         rest=rest, position=pos, half_width=hw, lo=lo, hi=hi, count=count))
    by_row = [dict(r, row_cost=0) for r in reqs]        # (the rows kept are used however small the file)
    chunked = [dict(r, particle_chunk=7) for r in reqs]
    bad = dict(reqs[0], other=by_z[2.0])
    got = lamina(pargs, by_row + reqs + chunked + [bad])
    kept, got = got[:len(reqs)], got[len(reqs):]
    n = 0
    for r, g, gc, gr in zip(reqs, got, got[len(reqs):], kept):
        assert "error" not in g, (r, g["error"])
        assert g == gc, "particle_chunk changes the result"
        assert g == gr, "the rows kept change the result"
        z, z2 = [k for k, v in by_z.items() if v == r["output"]][0], [k for k, v in by_z.items() if v == r["other"]][0]
        use = [files[k] for k in sorted(files) if min(z, z2) <= k <= max(z, z2)]
        hw = r["half_width"] or 0.5 * P_BOX / 1000.0 / 16
        want, true = p_expect(use, 1.0 / (1.0 + z), r["axis"], r["rest"], r["position"], hw, r["lo"], r["hi"],
                              r["count"], truth)
        assert len(g["lines"]) == len(want) > 0, (r, len(g["lines"]), len(want))
        assert g["snapshots"] == len(use) and sorted(g["grids"]) == sorted(Path(f).name for f in use), g["grids"]
        for gl, wl, tl in zip(g["lines"], want, true):
            gl = arr(gl)
            assert np.max(np.abs(gl - wl)) < 1e-9, (r, np.max(np.abs(gl - wl)))
            assert np.max(np.abs(gl - tl)) < 2e-3, (r, "far from X0 + S a^2", np.max(np.abs(gl - tl)))
        assert len(g["across"]) == len(g["lines"]) and len(g["bands"]) > 0
        n += len(want)
    e = got[-1].get("error", "")
    assert "z = 2.00" in e and "positions and IDs" in e, e
    # the IDs in a file of their own (an HDF5 external link)
    import h5py
    f = Path(files[0.5])
    with h5py.File(f, "a") as h, h5py.File(f.parent / "ids.hdf5", "w") as h2:
        h2["pad"], h2["ids"] = np.arange(1000.0), h["PartType1/ParticleIDs"][:]
        del h["PartType1/ParticleIDs"]
        h["PartType1/ParticleIDs"] = h5py.ExternalLink("ids.hdf5", "/ids")
    linked = lamina(pargs, by_row)
    assert [g.get("lines") for g in linked] == [g["lines"] for g in kept], "IDs in a linked file"
    return n, len(reqs)


def main():
    check("seeds: numpy's default_rng jitter (lamina explore flow seeds == flow.seed_points)", t_seeds)
    check("the flow grid: block averages, units, samples, the cached .npy shared with Python", t_grid)
    check("the flow grids kept on disk within their size cap, the least recently used let go first", t_cache_cap)
    check("the snapshots a line runs through, and why there are none (series, series_gap, flow_why)", t_series)
    words.check("why there are none, in words", t_words)
    check("the time steps and the rate dx/da between snapshots (Flow.steps, Flow.rate)", t_steps)
    check("path lines and streaklines, opacity bands and arrowheads (flow.compute == C++)", t_paths)
    check("the flow grid averaged by mass (sum rho v / sum rho)", t_mass_grid)
    check("seeds placed by mass", t_mass_seeds)
    check("evenly spaced streamlines: follow the flow, keep apart, fill the window, close around a vortex", t_even_streamlines)
    check("path lines and streaklines with seeds and the flow grid by mass, offsets from the slice", t_paths_mass)
    check("the flow resolution: two snapshots at a time = all held; resolution above flow_n", t_resolution)
    check("a grid at its own cells above the quick resolution, read only where the lines pass", t_in_place)
    check("particle paths: the slab's particles matched by ID through the snapshot files, Hermite curves in a", t_particles)
    raise SystemExit(summary())


if __name__ == "__main__":
    main()
