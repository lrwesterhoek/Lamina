"""One cosmology for every reader of a snapshot (src/analysis/base/h5util.cc snapshot_value, theory.cc find_cosmology): mock runs whose
codes keep it in different places (Gadget-4 in /Parameters, SWIFT in /Cosmology as arrays of one, with a w0 of its own, TNG and
the built-in solvers in the Header, a file without it beside a twin.json), a cluster's grids and initial conditions beside each.
  * lamina veldiv and Explore take the same numbers from the same place: Omega_m, Omega_Lambda and h, H(z) of the flow lines, the
    R200c of the cluster preset and the caustic skeleton's growth, each against its closed form or the growth equation here.
  * what Explore remembers of a header is not read again, and an absence remembered by a version that looked in the Header alone is
    not the last word.
  * lamina merge finds h there as well, and what reads the merged snapshot after it; only a file without any takes --hubble's.
  * a file without any: Planck 2015's, and Explore says so beside what it goes into, and nowhere else.
Usage:  python3 tests/py_lamina_cosmology_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy, scipy)"""
import json
import os
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok, setup, summary

TMP = Path(setup("lamina_cosmology_", paths=("python", "tests")))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
    from scipy.integrate import solve_ivp

    import _quijote_sim
    from dtfelib.io import FieldSet
except ImportError as e:
    print(f"SKIP: needs h5py, numpy and scipy ({e})")
    sys.exit(0)

BOX, NG, NP, Z, Z_ICS = 24.0, 64, 24, 0.5, 199.0             # Mpc; cells and particles a side
CORE, TOP = 0.45, 9000.0                                     # the cluster: a mean of 1 and TOP (1 + (r / CORE)^2)^-2
PLANCK = dict(om=0.3089, ol=0.6911, h=0.6774, w0=-1.0)


def check(what, ok, detail=""):
    check_ok(what, bool(ok), str(detail)[:900])


def rate(a, om, ol, w0, **_):
    return np.sqrt(om / a ** 3 + ol * a ** (-3 * (1 + w0)))


def growth(a, **c):
    """D(a), a early, from D'' + (2 + dlnE/dlna) D' = 1.5 Omega_m / (a^3 E^2) D in ln a"""
    def slope(t, y):
        s = np.exp(t)
        e2 = rate(s, **c) ** 2
        dlne = -1.5 * (c["om"] / s ** 3 + (1 + c["w0"]) * (e2 - c["om"] / s ** 3)) / e2
        return [y[1], 1.5 * c["om"] / (s ** 3 * e2) * y[0] - (2 + dlne) * y[1]]
    return solve_ivp(slope, (np.log(1e-6), np.log(a)), [1e-6, 1e-6], rtol=1e-9, atol=1e-14).y[0, -1]


def profile(r):
    return 1 + TOP * (1 + (r / CORE) ** 2) ** -2


def r200c(om, ol, w0, **_):
    over = 200 * rate(1 / (1 + Z), om, ol, w0) ** 2 / (1 + Z) ** 3 / om
    r = np.linspace(1e-4, 5, 200001)
    mass = np.cumsum(profile(r) * 4 * np.pi * r ** 2) * (r[1] - r[0])
    return r[np.nonzero(mass > over * 4 / 3 * np.pi * r ** 3)[0][-1]]


def grids():
    c = (np.indices((NG, NG, NG)) + 0.5) * BOX / NG - BOX / 2
    rho = np.zeros((NG, NG, NG))
    for e in np.ndindex(6, 6, 6):                                  # (a cell's mean)
        rho += profile(np.sqrt(sum((c[k] + ((e[k] + 0.5) / 6 - 0.5) * BOX / NG) ** 2 for k in range(3)))) / 216
    r2 = (c ** 2).sum(0)
    return rho.astype(np.float32), (np.moveaxis(-c, 0, -1) * (400 / (1 + r2 / 4))[..., None]).astype(np.float32)


RHO, VEL = grids()


def header(f, layout, z, c):
    """The numbers of 'c' where this layout's code writes them, and the header every code has"""
    h = f.create_group("Header").attrs
    side = BOX * c["h"]                                            # Mpc/h, as the lattice twins
    h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, NP ** 3, 0, 0, 0, 0], np.int64)
    h["MassTable"], h["NumFilesPerSnapshot"] = np.array([0, 1.0, 0, 0, 0, 0]), 1
    if layout == "swift":
        h["BoxSize"], h["Redshift"], h["Scale-factor"], h["Time"] = [side] * 3, [z], [1 / (1 + z)], [0.0087]
        g = f.create_group("Cosmology").attrs
        for k, v in (("h", "h"), ("Omega_m", "om"), ("Omega_lambda", "ol"), ("w_0", "w0")):
            g[k] = [c[v]]
        g["w_a"], g["Omega_b"] = [0.0], [0.0486]
        return
    h["BoxSize"], h["Redshift"], h["Time"] = side, z, 1 / (1 + z)
    if layout in ("gadget4", "tng"):
        (f.create_group("Parameters").attrs if layout == "gadget4" else h).update(Omega0=c["om"], OmegaLambda=c["ol"], HubbleParam=c["h"])


def run_folder(name, layout, c, marker=False):
    """<name>/snapdir_050/ps_output of its own snapshot, the initial conditions beside; 'marker': a twin.json"""
    d = TMP / name
    (d / "ics").mkdir(parents=True), (d / "output").mkdir(), (d / "snapdir_050").mkdir()
    q = (np.indices((NP, NP, NP)).reshape(3, -1).T + 0.5) * BOX / NP
    move = np.zeros_like(q)
    move[:, 0] = -2.0 * BOX / 2 / np.pi * np.sin(2 * np.pi * q[:, 0] / BOX)
    for path, z, by in ((d / "ics/ics.hdf5", Z_ICS, 1 / growth(1 / (1 + Z), **c) * growth(1 / (1 + Z_ICS), **c)), (d / "output/snapshot_000.hdf5", Z, 1.0)):
        with h5py.File(path, "w") as f:
            header(f, layout, z, c)
            f["PartType1/Coordinates"] = np.mod(q + by * move, BOX) * c["h"]
            f["PartType1/Velocities"] = np.zeros((len(q), 3), np.float32)
            f["PartType1/ParticleIDs"] = np.arange(1, len(q) + 1, dtype=np.uint32)
    if marker:
        (d / "twin.json").write_text(json.dumps({"cosmology": {"h": c["h"], "Omega_m": c["om"], "Omega_L": c["ol"]}}))
    root = d / "snapdir_050/ps_output"
    RHO.tofile(f"{root}.a_den"), VEL.tofile(f"{root}.a_vel")
    (RHO * 0 - 50 + RHO / RHO.max()).tofile(f"{root}.a_velDiv")
    Path(f"{root}.gui.json").write_text(json.dumps({"estimator": "ps", "dim": 3, "periodic": True, "box_mpc": [0, BOX] * 3, "redshift": Z,
                                                    "input_file": str(d / "output/snapshot_000.hdf5")}))
    return root


def lamina(*args, stdin=None, cache=TMP / "cache"):
    p = subprocess.run([str(LAMINA), *map(str, args)], input=stdin, capture_output=True, text=True, env=dict(os.environ, LAMINA_CACHE_DIR=str(cache)))
    return p.returncode, p.stdout, p.stderr


def explored(what, root, requests, cache=TMP / "cache"):
    where = ("--root", TMP) if what == "flow" else ("--dir", root.parent)
    rc, out, err = lamina("explore", what, *where, stdin=json.dumps([{"output": str(root), **r} for r in requests]), cache=cache)
    got = json.loads(out) if rc == 0 else [{"error": err[-300:]}]
    return got["results"][0] if isinstance(got, dict) and "results" in got else got[0]


def flow(root, **more):
    return explored("flow", root, [{"op": "grid", "points": []}], **more)


def cluster(root):
    """the cluster preset: its picture's words, and the radius of the sphere drawn"""
    p = TMP / "shapes"
    r = explored("volume", root, [{"op": "preset", "id": "cluster", "cluster": 1, "lo": [0, 0, 0], "hi": [BOX] * 3, "detail": 128, "voids": [], "shapes": str(p)}])
    if "window" not in r:
        return r, np.nan
    x = np.fromfile(f"{p}.corners", np.dtype([("x", "<f4", 3), ("n", "u1", 4), ("c", "u1", 4)]))["x"].astype(float)
    return r, 0.5 * (x.max(0) - x.min(0)).max()


def skeleton(root):
    rc, out, err = lamina("skeleton-mesh", root, "--ics", root.parent.parent / "ics/ics.hdf5", "--smoothing", 2, "--json", "-o", TMP / "mesh.h5")
    return json.loads(out)["growth"] if rc == 0 else err[-300:]


def table(root, tool="veldiv"):
    out = TMP / f"{tool}.h5"
    rc, _, err = lamina(tool, root.parent, *(("--estimator", "dtfe", "--raw") if tool == "spectrum" else ()), "-o", out)
    with h5py.File(out if rc == 0 else TMP / "none.h5", "r" if rc == 0 else "w") as f:
        at = {k: v.decode() if isinstance(v, bytes) else v for k, v in f.attrs.items()}
    out.unlink(missing_ok=True)
    return at, err


NOTE = "no cosmology in the snapshot's header: Planck 2015's"
OPEN = dict(om=0.25, ol=0.75, h=0.7, w0=-1.0)
for name, layout, c, marker, source in (("gadget4", "gadget4", OPEN, False, "header"), ("swift", "swift", {**PLANCK, "w0": -0.7}, False, "header"),
                                        ("tng", "tng", dict(PLANCK), False, "header"), ("twin", "none", OPEN, True, "twin.json"),
                                        ("nothing", "none", dict(PLANCK), False, "planck2015")):
    root = run_folder(name, layout, c, marker)
    at, said = table(root)
    want = [c["om"], c["ol"], c["h"], c["w0"]]
    check(f"{name}: lamina veldiv takes Omega_m, Omega_Lambda, h, w0 = {want} from: {source}", at.get("cosmology") == source
          and [at.get("omega_m"), at.get("omega_lambda"), at.get("hubble_h"), at.get("dark_energy_w0", -1.0)] == want and ("Planck" in said) == (name == "nothing"), str(at) + said[-300:])
    g = flow(root)
    H = 100 * c["h"] * rate(1 / (1 + Z), **c)
    check(f"  Explore's flow lines too, H(z = {Z}) = {H:.3f} km/s/Mpc", g.get("cosmo_from") == source and g["cosmo"] == [100 * c["h"], c["om"], c["ol"]]
          and abs(g["hubble"] / H - 1) < 1e-12 and abs(g["hubble"] / at.get("H_z", 0) - 1) < 1e-12, {k: v for k, v in g.items() if k != "samples"})
    r, R = cluster(root)
    check(f"  the cluster preset: R200c = {R:.3f} Mpc of its own critical density (the profile's {r200c(**c):.3f}, Planck 2015's {r200c(**PLANCK):.3f})",
          abs(R / r200c(**c) - 1) < 0.02 and (NOTE in r["note"]) == (name == "nothing"), str(r)[:600])
    d = skeleton(root)
    want = growth(1 / (1 + Z), **c) / growth(1 / (1 + Z_ICS), **c)
    check(f"  the caustic skeleton's growth from z = {Z_ICS:g}: {d} (the growth equation's {want:.4f}, Planck 2015's "
          f"{growth(1 / (1 + Z), **PLANCK) / growth(1 / (1 + Z_ICS), **PLANCK):.4f})", isinstance(d, float) and abs(d / want - 1) < 2e-4, d)

# ---- what is remembered ----
root, snap = TMP / "gadget4/snapdir_050/ps_output", TMP / "gadget4/output/snapshot_000.hdf5"
line = "\t".join((str(snap), str(snap.stat().st_size), str(snap.stat().st_mtime_ns))) + "\t"
for what, memory, om in (("an absence in the Header, as versions that looked there alone left it", [f"header-first2:{k}\t-" for k in ("Omega0", "OmegaLambda", "HubbleParam")], OPEN["om"]),
                         ("a value: the file is not read for it again", ["header-first2:Omega0\t-", "beside-header:Omega0\t0.4"], 0.4)):
    cache = TMP / f"cache_{om}"
    (cache / "explore").mkdir(parents=True)
    (cache / "explore/values-v1.tsv").write_text("".join(f"{line}{m}\n" for m in memory))
    g = flow(root, cache=cache)
    check(f"remembered: {what}", g.get("cosmo", [0, 0])[1] == om, g)

# ---- a snapshot merged: h-free by its own h, and the tools that read the merged one ----
for name, layout, h in (("gadget4", "gadget4", OPEN["h"]), ("nothing", "none", 0.6)):
    d = TMP / name
    chunk = d / "snapdir_050/snap_050.0.hdf5"
    chunk.write_bytes((d / "output/snapshot_000.hdf5").read_bytes())
    rc, out, err = lamina("merge", "-d", d, "--snaps", 50, "--hubble", 0.6)
    merged = d / "snapdir_050/combined_050.hdf5"
    with h5py.File(merged if merged.exists() else TMP / "none.h5", "a") as f:
        at = dict(f["Header"].attrs) if "Header" in f else {}
    side = float(np.ravel(at.get("BoxSize", 0))[0])
    c = OPEN if name == "gadget4" else PLANCK
    check(f"lamina merge, {name}: the box without h = {BOX * c['h'] / h:.4f}, h = {h}" + (", said" if name == "nothing" else ""), rc == 0
          and abs(side - BOX * c["h"] / h) < 1e-6 and abs(at.get("HFreeUnits", 0) - h) < 1e-12 and ("no HubbleParam" in out + err) == (name == "nothing"), f"{at} {out[-300:]} {err[-300:]}")
for tool in ("spectrum", "veldiv"):
    out = TMP / f"merged_{tool}.h5"
    rc, _, err = lamina(tool, TMP / "gadget4/snapdir_050", "-o", out)
    check(f"  lamina {tool} beside the merged Gadget-4 snapshot", rc == 0 and out.exists(), err[-300:])
meta = {name: FieldSet(TMP / name / "snapdir_050").meta for name in ("gadget4", "nothing")}
check("  dtfelib's FieldSet of the merged snapshots: each its own h", abs(meta["gadget4"].hubble_h - OPEN["h"]) < 1e-12
      and abs(meta["nothing"].hubble_h - 0.6) < 1e-12 and abs(meta["gadget4"].box_mpc * 1000 - BOX) < 1e-6, meta)

# ---- a binary Gadget snapshot: its redshift, its box and its scale factor from its own header ----
RAW, A_BINARY = 200.0, 0.25                                  # the velocity in the file (over sqrt(a)), the same everywhere; z = 3
if not (REPO / "DTFE").exists():
    print("   SKIP  binary Gadget snapshots: DTFE is not built")
for fmt, order in ((1, "<"), (2, ">")) if (REPO / "DTFE").exists() else ():
    d = TMP / f"binary {fmt}"
    d.mkdir()
    snap, root = d / "snap", d / "output"
    q = _quijote_sim.lattice(12, 1, BOX * 1000) + 500.0
    q[:, 0] += 900 * np.sin(2 * np.pi * q[:, 0] / BOX / 1000)
    v = np.tile(np.float32([RAW, 0, 0]), (len(q), 1))
    head = _quijote_sim.header(len(q), len(q), 1, BOX * 1000, A_BINARY, 1.0, 0.3, 0.7)
    _quijote_sim.write_binary(snap, head, q, v, np.arange(1, len(q) + 1), fmt, order)
    p = subprocess.run([str(REPO / "DTFE"), str(snap), str(root), "--grid", "16", "--field", "density", "velocity", "--periodic",
                        "--input-format", "101", "--mpc-unit", "1000"], capture_output=True, text=True)
    check(f"DTFE on a binary Gadget snapshot, format {fmt} {'little' if order == '<' else 'big'}-endian", p.returncode == 0, (p.stdout + p.stderr)[-600:])
    side = {"estimator": "dtfe", "dim": 3, "periodic": True, "mpc_unit": 1000, "input_type": 101, "input_file": str(snap)}
    for what, more in (("settings written before it was read, with a null", {"redshift": None}), ("settings without a redshift", {})):
        Path(f"{root}.gui.json").write_text(json.dumps({**side, **more}))
        r = explored("slice", root, [{"name": "velocity", "comp": 0, "axis": 2, "index": 8}])
        got = np.array(r.get("values", [np.nan]), float)
        check(f"  {what}: Explore's velocity map is the file's times sqrt(a)", np.allclose(got, RAW * A_BINARY ** 0.5, rtol=1e-5), str(r)[:300])
    rc, out, err = lamina("explore", "server", "--root", TMP, "--dir", d, stdin=json.dumps([
        {"op": "points", "output": str(root), "repo": str(REPO), "cache_dir": str(d / "cache"), "points": [[4.0, 5.0, 6.0]]}]))
    r = json.loads(out)[0] if rc == 0 else {"error": err[-300:]}
    check("  the value at a point too, from a = 0.25", r.get("scale_factor") == A_BINARY and np.allclose(r["velocity"], [RAW * A_BINARY ** 0.5, 0, 0], atol=1e-3), str(r)[:400])
    rc, _, err = lamina("fieldstats", root, "-o", d / "stats.h5")
    check("  a table tool takes its box from there", rc == 0, err[-300:])
    Path(f"{root}.gui.json").write_text(json.dumps({**side, "box_mpc": [0, BOX] * 3}))
    for source, said, om, ol, h in (("header", "", 0.3, 0.7, 0.7), ("planck2015", ", but for a header left empty", *(PLANCK[k] for k in ("om", "ol", "h")))):
        if said:
            _quijote_sim.write_binary(snap, {**head, "Omega0": 0.0, "OmegaLambda": 0.0, "HubbleParam": 0.0}, q, v, np.arange(1, len(q) + 1), fmt, order)
        (at, note), g = table(root, "spectrum"), flow(root)
        check(f"  Omega_m, Omega_Lambda and h of the tables and of Explore are the header's{said}", at.get("cosmology") == source == g.get("cosmo_from")
              and [at.get(k) for k in ("omega_m", "omega_lambda", "hubble_h")] == [om, ol, h] and np.allclose(g["cosmo"], [100 * h, om, ol], rtol=1e-12)
              and ("Planck" in note) == bool(said), str(at) + note[-200:] + str(g)[:300])

sys.exit(summary())
