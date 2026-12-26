"""The Explore tab's data side in C++ (src/analysis/explore_data.cc, `lamina explore`) against the launcher's
tests/reference/gui/grids.py, which it replaces: the field tables, and for a data root and custom output folders full of
made-up runs (TNG layouts with and without a group folder, standard and phase-space prefixes, a- and plain grids,
float32 and float64, 2D planes, sizes that read as a plane and as a cube, an interrupted file, settings sidecars with
a box, a window, no periodicity, a dimension, a scalar dataset) every run found, its files, dimension, cells, precision,
box, redshift, fields, derived fields, components and velocity-derivative families. The titles, labels, help and units are
in tests/golden/app/py_lamina_explore_data_test.json.
Usage:  python3 tests/py_lamina_explore_data_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from _app_golden import AppGolden
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_explore_data_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
os.environ.pop("LAMINA_DATA_ROOT", None)
words = AppGolden("py_lamina_explore_data_test", TMP)
TEXTS = ("title", "otitle", "label", "estimator", "type_label", "help", "unit", "colourbar", "scalar_unit")

import grids as G  # noqa: E402

_py_box = G.custom_box


def _box_of(settings):
    """Where lamina leaves grids.py: a --grid-window output fills its window (Mpc), out to whole cells of the box's grid,
    not the whole box."""
    w = settings.get("window") or []
    dim = settings.get("dim") if settings.get("dim") in (2, 3) else 3
    full = _py_box(settings)
    if len(w) != 2 * dim:
        return full
    if not full or not settings.get("grid") or set(full[0]) != {0.0} or len(set(full[1])) != 1:
        return tuple(w[0::2]), tuple(w[1::2])
    dx = full[1][0] / settings["grid"]
    return (tuple(np.floor(a / dx + 1e-6) * dx for a in w[0::2]), tuple(np.ceil(b / dx - 1e-6) * dx for b in w[1::2]))


G.custom_box = _box_of


def snapshot(path, box_kpc=35000.0, z=1.5, h=0.6774, hfree=False, scalar=None):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        hd = f.create_group("Header")
        hd.attrs["BoxSize"] = box_kpc
        hd.attrs["Redshift"] = z
        hd.attrs["Time"] = 1.0 / (1.0 + z)
        if h is not None:
            hd.attrs["HubbleParam"] = h
        if hfree:
            hd.attrs["HFreeUnits"] = h if h is not None else 0.7
        if scalar:
            ds = f.create_group("PartType1").create_dataset(scalar, data=np.zeros(4, np.float32))
            ds.attrs["a_scaling"] = -1.0
            ds.attrs["h_power_applied"] = 0.0


def grid(path, n, ncomp=1, dim=3, dtype=np.float32, rng=None, kind="smooth", cut=0):
    shape = (n,) * dim + ((ncomp,) if ncomp > 1 else ())
    if kind == "streams":
        a = (1 + 2 * (rng.random(shape) < 0.2)).astype(dtype)
    else:
        x = np.indices((n,) * dim).sum(0) * 0.1
        a = np.sin(x)[..., None].repeat(ncomp, -1) if ncomp > 1 else np.sin(x)
        a = (a + 2.0).astype(dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    b = a.tobytes()
    path.write_bytes(b[:len(b) - cut] if cut else b)


def build(tmp):
    rng = np.random.default_rng(3)
    root = tmp / "data"
    # a TNG layout with a group folder: a phase-space run with derivatives, a DTFE run, a second PS prefix
    s4 = root / "TNG50" / "TNG50-3-Dark" / "snapdir_004"
    snapshot(s4 / "combined_004.hdf5")
    for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1), ("a_velDiv", 1), ("a_velShear", 5),
                    ("a_velDivStreams", 1), ("a_causticClass", 1)):
        grid(s4 / f"ps_output.{sfx}", 16, nc, rng=rng, kind="streams" if "streams" in sfx else "smooth")
    for sfx, nc in (("den", 1), ("vel", 3), ("velGrad", 9), ("velVort", 3)):
        grid(s4 / f"output.{sfx}", 16, nc)
    for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1)):     # a PS run that kept only the velocity
        grid(s4 / f"ps_mw.{sfx}", 16, nc, rng=rng, kind="streams" if "streams" in sfx else "smooth")
    grid(s4 / "ps_mw.a_velDisp", 16, 1, cut=4)                          # interrupted: left out
    (s4 / "ps_mw.runlog").write_text("PS-DTFE ...\n  --scalar-dataset Potential --field scalar_a\n")
    grid(s4 / "ps_mw.a_scalar", 16)
    # face-gradient runs without the stream-average twins (PS_STREAM_TWINS=none): '.a_massFluxDiv' marks one, the run
    # log's 'velocity gradient' line the other
    for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1), ("a_velDiv", 1), ("a_velShear", 5),
                    ("a_massFluxDiv", 1)):
        grid(s4 / f"ps_flux.{sfx}", 16, nc, rng=rng, kind="streams" if "streams" in sfx else "smooth")
    for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_streams", 1), ("a_velDiv", 1)):
        grid(s4 / f"ps_log.{sfx}", 16, nc, rng=rng, kind="streams" if "streams" in sfx else "smooth")
    (s4 / "ps_log.runlog").write_text("PS-DTFE ...\n\t velocity gradient      : from EXACT FACE sums, the gradient of "
                                      "the volume-weighted MEAN velocity (the default where it applies)\n")
    # no group folder, float64, no header file (no box, no redshift)
    s99 = root / "TNG100-3" / "snapdir_099"
    for sfx, nc in (("a_den", 1), ("a_vel", 3)):
        grid(s99 / f"ps_output.{sfx}", 8, nc, dtype=np.float64)
    # a snapshot folder name that is not a number
    sx = root / "Other" / "snapdir_final"
    snapshot(sx / "combined_007.hdf5", box_kpc=100000.0, z=0.0, h=None)
    grid(sx / "run.den", 8)
    # custom output folders
    c1 = tmp / "custom one"
    grid(c1 / "plane.a_den", 32, dim=2)                                 # a 2D run: the velocity file tells
    grid(c1 / "plane.a_vel", 32, 2, dim=2)
    (c1 / "plane.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 10, 0, 10], "dim": 2,
                                                   "redshift": 0.5}))
    grid(c1 / "amb.a_den", 64, dim=2)                                    # 64^2 = 16^3: reads both ways
    grid(c1 / "cubeamb.a_den", 16, dim=3)                                # ... a real cube of the same size
    (c1 / "cubeamb.gui.json").write_text(json.dumps({"estimator": "dtfe", "periodic": True}))
    grid(c1 / "streamamb.a_den", 64, dim=2)                              # float32 plane vs float64 cube? (64^2*4 B
    grid(c1 / "streamamb.a_streams", 64, dim=2, rng=rng, kind="streams")  # = 2^14 B: not 8 * m^3) -- a plane
    snapshot(c1 / "input.hdf5", box_kpc=50.0, z=2.0, h=0.7, hfree=True, scalar="Potential")
    for sfx, nc in (("a_den", 1), ("a_vel", 3), ("a_scalar", 1)):
        grid(c1 / f"demo.{sfx}", 16, nc)
    (c1 / "demo.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(c1 / "input.hdf5"),
                                                  "mpc_unit": 1.0, "input_type": 105, "scalar_dataset": "Potential"}))
    for sfx, nc in (("a_den", 1), ("a_vel", 3)):
        grid(c1 / f"win.{sfx}", 16, nc)
    (c1 / "win.gui.json").write_text(json.dumps({"estimator": "ps", "box": [0, 20, 0, 20, 0, 20], "mpc_unit": 2.0,
                                                 "window": [1, 2, 1, 2, 1, 2]}))
    for sfx, nc in (("a_den", 1), ("a_vel", 3)):
        grid(c1 / f"open.{sfx}", 16, nc)
    (c1 / "open.gui.json").write_text(json.dumps({"estimator": "ps", "box_mpc": [0, 5, 0, 5, 0, 6], "periodic": False}))
    for sfx, nc in (("a_den", 1), ("a_vel", 3)):
        grid(c1 / f"ps_rect.{sfx}", 16, nc)
    (c1 / "ps_rect.gui.json").write_text(json.dumps({"box_mpc": [0, 5, 0, 5, 0, 6]}))
    c2 = tmp / "custom two"
    grid(c2 / "d.den", 12)
    grid(c2 / "d.vel", 12, 3)
    (c2 / "d.gui.json").write_text("not json")
    return root, [str(c1), str(c2), str(tmp / "missing dir")]


def python_outputs(root, dirs):
    out = []
    for title, o in G.find_outputs(str(root), dirs):
        per = {}
        for nm in o.fields():
            comps = G.components(nm, o.ncomp(nm), o.dim)
            fam = {g: o.gradient_family(nm, g) for g in ("stored", "mean-field")}
            per[nm] = {"ncomp": o.ncomp(nm), "components": comps, "family": fam,
                       "label": {g: G.field_label(o, nm, fam[g]) for g in fam},
                       "from_velocity": {g: o._from_velocity(nm, g) for g in fam},
                       "diverging": {c: G.diverging(o, nm, c) for c in comps},
                       "log": G.log_default(o, nm), "key": G.field_key(o, nm), "factor": o.velocity_factor(nm)}
        box = None if o.box is None else [list(map(float, o.box[0])), list(map(float, o.box[1]))]
        out.append({"title": title, "root": str(o.root), "otitle": o.title, "sim": o.sim, "snap": o.snap,
                    "dim": o.dim, "n": o.n, "dtype": str(o.dtype),
                    "files": {nm: [str(ff.path), ff.ncomp, ff.averaged] for nm, ff in o.files.items()},
                    "box": box, "redshift": o.redshift, "lo": [float(v) for v in o.lo],
                    "length": [float(v) for v in o.length], "fields": o.fields(), "derived": o.derived_fields(),
                    "estimator": G.estimator_label(o), "type_label": G.type_label(o),
                    "mean_field_reason": o.mean_field_reason(), "face_gradient": o.face_gradient,
                    "scalar_dataset": G.scalar_dataset(o), "scalar_unit": G.scalar_units(o)[1],
                    "snapshot_file": G.snapshot_file(o), "hubble": G.hubble(o), "header_hubble": G.header_hubble(o),
                    "per_field": per})
    return out


def lamina(*args):
    pr = subprocess.run([str(LAMINA), "explore", *args], capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def bare(x):
    """The answer without its texts (a reason that there is one)."""
    if isinstance(x, dict):
        return {k: bool(v) if k == "mean_field_reason" else bare(v) for k, v in x.items() if k not in TEXTS}
    return [bare(v) for v in x] if isinstance(x, list) else x


def close(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
    return a == b


NEWER = {"annihilation": "annihilation", "annihilation_same": "annihilationSame", "fold_class": "foldClass", "nexus_class": "nexusClass",
         "tng_potential": "tngPhi", "tng_dispersion": "tngVelDisp", "gas_density": "gasDen", "gas_temperature": "gasTemp",
         "gas_metallicity": "gasMetal", "gas_magnetic": "gasB"}   # (made since: grids.py has none of them)


def t_fields():
    got = lamina("fields")
    new = {g["name"]: g for g in got if g["name"] in NEWER}
    assert {k: g["suffix"] for k, g in new.items()} == NEWER and all(g["label"] and g["help"] and g["ncomp3"] == 1 for g in new.values()), new
    got = bare([g for g in got if g["name"] not in NEWER])
    want = []
    for nm in G.FIELD_LABELS:
        want.append({"name": nm, "suffix": G.FIELDS[nm][0], "ncomp3": G.ncomp_of(nm, 3), "ncomp2": G.ncomp_of(nm, 2),
                     "components3": G.components(nm, G.ncomp_of(nm, 3), 3),
                     "components2": G.components(nm, G.ncomp_of(nm, 2), 2),
                     "diverging": nm in G.DIVERGING, "log": nm in G.LOG_DEFAULT})
    bad = [(w["name"], {k: (g.get(k), w[k]) for k in w if g.get(k) != w[k]}) for g, w in zip(got, want) if g != w]
    assert len(got) == len(want) and not bad, bad[:3]
    return f"{len(want)} fields"


def t_words(tmp):
    """The fields' labels, units, help and colour bar text; each run's title, estimator and the names of its fields."""
    words.say("fields", [ln for f in lamina("fields") for ln in (f"{f['name']}: {f['label']}   [{f['unit']}]   colour bar: {f['colourbar']}",
                                                                 f"  help: {f['help']}")])
    root, dirs = build(tmp)
    lines, named = [], set()
    for o in lamina("outputs", "--root", str(root), *sum((["--dir", d] for d in dirs), [])):
        lines += [f"{o['title']}   ({Path(o['root']).name}): {o['otitle']} / {o['type_label']} / {o['estimator']}"]
        lines += [f"  no mean-field maps: {o['mean_field_reason']}"] if o["mean_field_reason"] else []
        lines += [f"  its scalar in {o['scalar_unit']}"] if o["scalar_unit"] else []
        for name, f in o["per_field"].items():
            says = tuple(f["label"].values())
            if (name, says) not in named:
                lines.append(f"  {name}: " + " / ".join(dict.fromkeys(says)))
                named.add((name, says))
    words.say("runs found", lines)


def t_outputs(tmp):
    root, dirs = build(tmp)
    got, want = lamina("outputs", "--root", str(root), *sum((["--dir", d] for d in dirs), [])), \
        python_outputs(root, dirs)
    assert [g["root"] for g in got] == [w["root"] for w in want], ([g["title"] for g in got], [w["title"] for w in want])
    names = [w["title"] for w in want]
    got, want = bare(got), bare(json.loads(json.dumps(want)))
    bad = []
    for name, g, w in zip(names, got, want):
        if not close(g, w):
            bad.append((name, {k: (g.get(k), w[k]) for k in w if not close(g.get(k), w[k])}))
    assert not bad, json.dumps(bad, indent=1, ensure_ascii=False, default=str)[:4000]
    face = {Path(w["root"]).name: w["face_gradient"] for w in want if Path(w["root"]).parent.name == "snapdir_004"}
    assert face.get("ps_output") and face.get("ps_flux") and face.get("ps_log") and not face.get("ps_mw"), face
    # an empty data root names none (not the working directory)
    assert lamina("outputs", "--root", "") == [] == G.find_outputs("", [])
    return f"{len(got)} runs: " + ", ".join(sorted({f"{g['dim']}D" for g in got}))


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    check("the field tables: suffixes, components in 3D and 2D, diverging and log defaults (lamina explore fields == "
          "grids.py)", t_fields, required=True)
    check("every run under a made-up data root and two custom folders: files, dimension, cells, precision, box, redshift, "
          "fields, derived fields, components, families, factors (lamina explore outputs == grids.find_outputs)",
          lambda: t_outputs(TMP), required=True)
    words.check("what the fields and the runs are called", lambda: t_words(TMP), required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
