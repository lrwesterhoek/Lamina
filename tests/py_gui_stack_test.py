#!/usr/bin/env python3
"""Slice stacks (python/tools/pointeval_stack.py) in the Explore tab: listed in the Hi-res slice menu of their
snapshot's output, shown along any axis with the slice controls stepping through their cells along it (explore_stack),
and the stack's column copy (dtfelib.pointstack.write_columns, tools/stack_columns.py) that makes x-cuts fast."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "gui"))
sys.path.insert(0, str(ROOT / "python"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["DTFE_GUI_NO_NOTIFY"] = "1"
TMP = Path(tempfile.mkdtemp(prefix="gui_stack_"))
os.environ["DTFE_FIGURES_ROOT"] = str(TMP / "figures")

import grids as G  # noqa: E402
from dtfelib import pointstack as PS  # noqa: E402

PASS, FAIL = [], []
SIM = "SYNSTACK-1-Dark"
N, BOX = 64, 64.0


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   [{detail}]"))


def make_snapdir(data: Path, snap: int = 50) -> Path:
    """data/SIM/snapdir_NNN: a combined header and an N^3 PS-DTFE set (density, velocity, streams)."""
    import h5py
    d = data / SIM / f"snapdir_{snap:03d}"
    d.mkdir(parents=True, exist_ok=True)
    with h5py.File(d / f"combined_{snap:03d}.hdf5", "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = BOX * 1000.0, 0.0, 0.6774, 1
        h["NumPart_ThisFile"], h["MassTable"] = np.array([0, N ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
        h["NumPart_Total"] = np.array([0, N ** 3, 0, 0, 0, 0])
    rho = 1.0 + 0.02 * np.random.default_rng(3).normal(size=(N, N, N))
    rho.astype(np.float32).tofile(str(d / "ps_output.a_den"))
    np.zeros((N, N, N, 3), np.float32).tofile(str(d / "ps_output.a_vel"))
    np.ones((N, N, N), np.float32).tofile(str(d / "ps_output.a_streams"))
    return d


def make_stack(snapdir: Path, name: str, method: str | None, nu: int, slices: int, written: int, fields) -> Path:
    """A stack folder as pointeval_stack.py writes it: slice k's density 1 + k + a ramp along u, its streams k + 1,
    its velocity (k, -k, 2k), sigma_3D 3, caustic bits 3 (a fold) on the first row; the first 'written' slices done."""
    out = snapdir / name
    out.mkdir()
    nv = nu
    side = {"format": PS.FORMAT, "snapshot": str(snapdir / "combined_050.hdf5"), "initial_positions": None,
            "mpc_unit": 1000.0, "box": BOX, "redshift": 0.0, "axis": "z", "u_axis": "x", "v_axis": "y",
            "u0": 0.0, "u1": BOX, "v0": 0.0, "v1": BOX, "w0": 0.0, "w1": BOX, "nu": nu, "nv": nv, "slices": slices,
            "slice_coords": PS.slice_coords(0.0, BOX, slices).tolist(), "fields": list(fields),
            "server_options": ["--periodic"]}
    if method is not None:                      # (None: a sidecar written before '--method', a point stack)
        side["method"] = method
    (out / PS.SIDECAR).write_text(json.dumps(side))
    ramp = np.linspace(0.0, 0.5, nu, dtype=np.float32)[None, :]
    for f in fields:
        arr = np.zeros(PS.field_shape(f, slices, nv, nu), dtype=np.dtype(PS.FIELDS[f][1]))
        for k in range(written):
            if f == "density":
                arr[k] = 1.0 + k + ramp
            elif f == "streams":
                arr[k] = k + 1
            elif f == "caustic":
                arr[k, 0] = 3
            elif f == "velocity":
                arr[k] = (k, -k, 2 * k)
            elif f == "dispTrace":
                arr[k] = 3.0
        arr.tofile(out / PS.FIELDS[f][0])
    done = np.zeros(slices, np.uint8)
    done[:written] = 1
    done.tofile(out / PS.DONE)
    return out


def wait_for(qa, cond, limit):
    end = time.time() + limit
    while time.time() < end:
        qa.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def pure(snapdir: Path, exact: Path, point: Path):
    import explore_stack as XS
    print("explore_stack")
    o = G.OutputSet(snapdir / "ps_output", box=((0.0, 0.0, 0.0), (BOX, BOX, BOX)))
    labels = dict((d, lab) for lab, d in XS.entries(o))
    check("both stacks of the snapshot are listed, the exact one says how many slices are written",
          XS.PREFIX + str(exact) in labels and XS.PREFIX + str(point) in labels
          and labels[XS.PREFIX + str(exact)] == "128×128 exact stack, 32 z-slices (20 written)"
          and labels[XS.PREFIX + str(point)] == "64×64 point stack, 16 z-slices", str(labels))
    e = XS.PREFIX + str(exact)
    plane, sd, f = XS.plane(e, 7, "density", "value")
    want = (1.0 + 7 + np.linspace(0.0, 0.5, 128, dtype=np.float32)[None, :]).repeat(128, 0).T
    check("a slice's density, as the map's plane[u, v], with its sidecar (centre, slice, method)",
          plane.shape == (128, 128) and np.allclose(plane, want) and f == 1 and sd["center"] == 15.0
          and sd["slice"] == 7 and sd["stack"] == "exact" and sd["slices"] == 32 and sd["axis"] == "z",
          f"{sd} {plane[:2, :2]}")
    disp = XS.plane(e, 3, "dispersion", "value")[0]
    fold = XS.plane(e, 3, "caustic", "value")[0]
    vx = XS.plane(e, 3, "velocity", G.components("velocity", 3, 3)[2])[0]
    vn = XS.plane(e, 3, "velocity", G.components("velocity", 3, 3)[0])[0]
    check("dispersion = sigma_3D^2 (the grid's '.velDisp'), caustic = the fold flag, velocity a component or the norm",
          np.allclose(disp, 9.0) and fold[:, 0].min() == 1.0 and fold[:, 1:].max() == 0.0 and np.allclose(vx, -3.0)
          and np.allclose(vn, np.sqrt(9 + 9 + 36)), f"{disp[0, 0]} {fold[0, :3]} {vx[0, 0]} {vn[0, 0]}")
    try:
        XS.plane(e, 25, "density", "value")
        msg = ""
    except ValueError as err:
        msg = str(err)
    check("an unwritten slice says so", "not written yet (20 of 32 are)" in msg, msg)
    try:
        XS.plane(e, 3, "shear", "value")
        msg = ""
    except ValueError as err:
        msg = str(err)
    check("a field the stack does not hold says what it holds", "has no shear" in msg and "density" in msg, msg)
    check("grid cell <-> stack slice: slice 15 (z = 31) is in cell 31 of 64, cell 30's centre is nearest slice 15",
          XS.grid_index(o, e, 15) == 31 and XS.stack_index(o, e, 30) == 15 and abs(XS.fraction(e, 15) - 31 / 64) < 1e-12)
    st = XS.open_stack(e)
    check("the title's place: method, position, slice number, cells and slab thickness",
          XS.where(XS.side(st, 15)) == "exact stack: z = 31.00 Mpc (slice 16 of 32), 128×128 cells, exact averages "
          "over 2000 kpc slabs", XS.where(XS.side(st, 15)))
    scratch = TMP / "scratch"
    other = make_stack(make_snapdir(scratch), "exact_stack_z32x8", "exact", 32, 8, 8, ("density",))
    labels = dict((d, lab) for lab, d in XS.entries(o, [scratch, TMP / "gone"]))
    check("a stack of the same snapshot on a scratch disk is listed too, saying where",
          labels.get(XS.PREFIX + str(other)) == f"32×32 exact stack, 8 z-slices, in {other.parent}"
          and len(labels) == 3 and len(XS.entries(o, [data_root(snapdir)])) == 2, str(labels))
    columns(exact)
    across(o, e)
    ahead(o, e)
    overflow(exact)


def ahead(o, e):
    """The render-ahead window (explore_ahead) with a stand-in renderer."""
    import explore_ahead as AH
    print("render-ahead")
    made = []

    def render(r):
        made.append(r["stack_index"])
        if r["stack_index"] == 9:
            raise ValueError("not written")
        return {"rgb": np.zeros((10, 10, 3), np.uint8), "plane": np.full((10, 10), float(r["stack_index"])),
                "request": r}

    a = AH.Ahead(render, ahead=2, budget=1e9, workers=1)
    req = {"output": o, "pts": e, "stack_index": 5, "axis": 2, "field": "density", "cmap": "viridis", "log": True,
           "progress": {"t0": 1.0}, "index": 11}

    def settle(w=None):
        w = a if w is None else w
        end = time.time() + 10
        while time.time() < end:
            with w._cv:
                busy = bool(w._making) or w._next()[1] is not None
            if not busy:
                return
            time.sleep(0.01)

    a.want(req)
    settle()
    check("a plane shown: its neighbours made, nearest first, both sides", made == [6, 4, 7, 3], str(made))
    hit = a.take(dict(req, stack_index=6, progress={}))
    check("the next plane comes from the window, with the request asked", hit is not None and hit["plane"][0, 0] == 6.0
          and hit["request"]["progress"] == {} and a.take(dict(req, stack_index=6, cmap="magma")) is None)
    made.clear()
    a.want(dict(req, stack_index=7))
    settle()
    check("stepping up: the planes above first (8, then 9 cannot be made), then below (6 kept already, 5)",
          made == [8, 9, 5] and a.take(dict(req, stack_index=9)) is None, str(made))
    made.clear()
    a.want(dict(req, stack_index=7, cmap="magma"))
    settle()
    check("another colour map: a new window, the old planes gone", made == [8, 6, 9, 5]
          and a.take(dict(req, stack_index=6)) is None and len(a._kept) == 3, f"{made} {len(a._kept)}")
    two = AH.Ahead(render, ahead=3, budget=1e9, workers=2)
    made.clear()
    two.want(dict(req, stack_index=20))
    settle(two)
    check("two workers fill the window: the 6 neighbours, each made once", sorted(made) == [17, 18, 19, 21, 22, 23]
          and len(two._threads) == 2 and sorted(k for _, k in two._kept) == [17, 18, 19, 21, 22, 23], str(made))
    made.clear()
    two.want(dict(req, stack_index=30))
    settle(two)
    check("at the end of the stack: only the slices that exist (27..31)", sorted(made) == [27, 28, 29, 31]
          and sorted(k for _, k in two._kept if k >= 27) == [27, 28, 29, 31], str(made))
    two.clear()
    small = AH.Ahead(render, ahead=3, budget=4 * 900, workers=1)  # each stand-in plane: 300 + 800 bytes
    small.budget = 3 * 1100
    small.want(dict(req, stack_index=20))
    settle(small)
    time.sleep(0.2)
    keys = sorted(k for _, k in small._kept)
    check("over its memory: the window narrows to the planes that fit (3 with the one shown), none made twice",
          keys == [19, 21] and small.made == 2 and small.reach() == 1, f"{keys} {small.made} {small.reach()}")
    small.want(dict(req, stack_index=21))
    settle(small)
    time.sleep(0.2)
    keys = sorted(k for _, k in small._kept)
    check("a step: the planes beside the new one made, the farthest one gone", keys == [20, 21, 22]
          and small.made == 4, f"{keys} {small.made}")
    big = AH.Ahead(render, ahead=256, budget=24e9, workers=1)
    big.budget = 0.25 * 64 * 2 ** 30
    check("before a plane is made the window is 16 a side, at most 'ahead'", big.reach() == 16
          and AH.Ahead(render, ahead=2, budget=1e9, workers=1).reach() == 2)
    big._plane_bytes = 4096 * 4096 * (3 + 4)                      # a 4096^2 plane: its colours and float32 values
    check("4096^2 planes in a quarter of 64 GB: 72 a side", big.reach() == 72, str(big.reach()))
    big._plane_bytes = 1024 * 1024 * 7
    check("1024^2 planes: at most 'ahead' (256) a side", big.reach() == 256, str(big.reach()))
    env = dict(os.environ)
    try:
        os.environ.update(DTFE_STACK_AHEAD="40", DTFE_STACK_WORKERS="6", DTFE_STACK_RAM_SHARE="x")
        check("settings from the environment; a bad one keeps the default",
              AH._env("DTFE_STACK_AHEAD", 256, int) == 40 and AH._env("DTFE_STACK_WORKERS", 4, int) == 6
              and AH._env("DTFE_STACK_RAM_SHARE", 0.25) == 0.25 and AH._env("DTFE_STACK_NONE", 3, int) == 3)
    finally:
        os.environ.clear()
        os.environ.update(env)
    a.clear()
    small.clear()
    settle(small)                               # (its last plane, if one was being made)
    m = AH.Ahead(render, ahead=2, budget=1e9, workers=1)
    made.clear()
    r12 = dict(req, stack_index=12)
    first = m.make(r12, render)
    again = m.make(dict(r12, progress={}), render)
    check("the slice worker's plane: made once, kept, ready; its neighbour is not", made == [12] and m.ready(r12)
          and not m.ready(dict(req, stack_index=13)) and again["plane"][0, 0] == 12.0 and m.hits == 1
          and first["plane"][0, 0] == 12.0, f"{made} {m.hits}")
    gate = threading.Event()

    def slow(r):
        gate.wait(5)
        return render(r)

    m2 = AH.Ahead(render, ahead=2, budget=1e9, workers=1)
    made.clear()
    t = threading.Thread(target=m2.make, args=(dict(req, stack_index=12), slow))
    t.start()
    time.sleep(0.05)
    m2.want(dict(req, stack_index=11))          # its window holds 12, which the slice worker is making
    time.sleep(0.2)
    gate.set()
    t.join(5)
    settle(m2)
    check("a plane the slice worker is making is not made by a worker too", made.count(12) == 1
          and sorted(made) == [9, 10, 12, 13], str(made))
    m.clear()
    m2.clear()


def overflow(exact: Path):
    """Stream counts above 65535: stored as 65535, exact in streams.u16.over (a copy of the exact stack)."""
    import explore_stack as XS
    print("stream counts above 65535")
    o = TMP / "over_stack"
    shutil.copytree(exact, o)
    nv = nu = 128
    arr = np.memmap(o / "streams.u16", dtype="<u2", mode="r+", shape=(32, nv, nu))
    arr[5, 7, 9] = arr[12, 3, 9] = 65535
    arr.flush()
    del arr
    rec = np.zeros(3, PS.OVERFLOW_DTYPE)
    rec["i"] = [5 * nv * nu + 7 * nu + 9, 5 * nv * nu + 7 * nu + 9, 12 * nv * nu + 3 * nu + 9]
    rec["v"] = [70000, 70001, 123456]           # slice 5's cell written twice (a slice run again): the last counts
    rec.tofile(o / "streams.u16.over")
    st = PS.PointStack(o)
    s5 = st.slice("streams", 5)
    check("a slice reads the exact count above 65535 (the cell's last record), as uint32",
          s5.dtype == np.uint32 and s5[7, 9] == 70001 and s5[7, 8] == 6, f"{s5.dtype} {s5[7, 8:10]}")
    check("rows and columns across the slices too (the column copy's included)", st.columns_ready("streams")
          and st.row("streams", 7)[5, 9] == 70001 and st.column("streams", 9)[12, 3] == 123456
          and st.column("streams", 9)[5, 7] == 70001 and st.column("streams", 8)[5, 7] == 6)
    check("the stored values stay capped (array)", int(np.asarray(st.array("streams"))[5, 7, 9]) == 65535)
    plane = XS.plane(XS.PREFIX + str(o), 5, "streams", "value")[0]
    cut = XS.plane(XS.PREFIX + str(o), 9, "streams", "value", axis=0)[0]       # x cell 9: (y, z), 4 pixels a slice
    check("Explore's map of the slice and of the x cut show them", plane[9, 7] == 70001.0 and cut[3, 48] == 123456.0,
          f"{plane[9, 7]} {cut[3, 48]}")


def data_root(snapdir: Path) -> Path:
    return snapdir.parent.parent


def columns(exact: Path):
    """The reader's rows and columns, and the column copy."""
    print("column copy")
    st = PS.PointStack(exact)
    arr = st.array("density")
    check("row j and column i of every slice, as the slices hold them", np.array_equal(st.row("density", 5), arr[:, 5, :])
          and np.array_equal(st.column("density", 10), arr[:, :, 10]) and not st.columns_ready("density")
          and st.column_cost("density") == arr.nbytes)
    tool = ROOT / "python" / "tools" / "stack_columns.py"
    r = subprocess.run([sys.executable, str(tool), str(exact), "--check"], capture_output=True, text=True)
    check("stack_columns.py --check: no copy yet, the space it takes", r.returncode == 0
          and "density: no current column copy" in r.stdout and "20 of 32 slices written" in r.stdout
          and not (exact / "density.f32.cols").exists(), r.stdout + r.stderr)
    r = subprocess.run([sys.executable, str(tool), str(exact)], capture_output=True, text=True)
    st = PS.PointStack(exact)
    ok = all(np.array_equal(st.column(f, i), st.array(f)[:, :, i]) for f in st.fields for i in (0, 10, 127))
    check("stack_columns.py writes a current copy of every field; its columns equal the slices'", r.returncode == 0
          and all(st.columns_ready(f) for f in st.fields) and ok and st.column_cost("density") == arr.nbytes // 128
          and (exact / "density.f32.cols").stat().st_size == arr.nbytes and not list(exact.glob("*.tmp")),
          r.stdout + r.stderr)
    r = subprocess.run([sys.executable, str(tool), str(exact)], capture_output=True, text=True)
    check("run again: the current copies are kept", r.returncode == 0 and "to write: 0.0 GB" in r.stdout, r.stdout)
    done = np.fromfile(exact / PS.DONE, dtype=np.uint8)
    later = done.copy()
    later[20] = 1
    later.tofile(exact / PS.DONE)
    check("once another slice is written the copy is not current, and columns read the slices again",
          not st.columns_ready("density") and np.array_equal(st.column("density", 3), arr[:, :, 3]))
    done.tofile(exact / PS.DONE)
    check("... and current again with the slices it was made from", st.columns_ready("density"))


def across(o, e):
    """Planes across a z-stack's slices: x and y cuts of its 3D grid."""
    import explore_stack as XS
    print("across the slices")
    ramp = np.linspace(0.0, 0.5, 128, dtype=np.float32)
    plane, sd, f = XS.plane(e, 10, "density", "value", axis=0)          # x cell 10 of 128: x = 5.25
    want = np.full((128, 32), np.nan)
    want[:, :20] = (1.0 + np.arange(20) + ramp[10])[None, :]
    want = want.repeat(4, axis=1)                                     # 2 Mpc thick slices, 0.5 Mpc pixels: 4 each
    check("an x-plane: (y, z), the slices' column 10, each 2 Mpc slice 4 square pixels, unwritten slices blank",
          plane.shape == (128, 128) and np.allclose(plane, want, equal_nan=True) and f == 1
          and sd["axis"] == "x" and sd["u_axis"] == "y" and sd["v_axis"] == "z" and sd["nu"] == 128 and sd["nv"] == 32
          and sd["center"] == 5.25 and sd["slices"] == 128 and sd["slice"] == 10, f"{plane.shape} {sd}")
    plane, sd, f = XS.plane(e, 5, "density", "value", axis=1)           # y cell 5
    want = np.full((128, 32), np.nan)
    want[:, :20] = 1.0 + np.arange(20)[None, :] + ramp[:, None]
    check("a y-plane: (x, z), row 5 of every slice", plane.shape == (128, 128)
          and np.allclose(plane, want.repeat(4, axis=1), equal_nan=True) and sd["axis"] == "y" and sd["u_axis"] == "x"
          and sd["v_axis"] == "z" and sd["center"] == 2.75, f"{plane.shape} {sd}")
    fold = XS.plane(e, 3, "caustic", "value", axis=0)[0]
    check("the caustic across: the folds of row v = 0 at y = 0, written slices only", np.all(fold[0, :80] == 1)
          and np.all(fold[1:, :80] == 0) and np.isnan(fold[:, 80:]).all(), str(fold[:2, 78:82]))
    check("cells along each axis, and grid cell <-> stack cell across the slices (x = 33.25: grid cell 33)",
          XS.cells(e, 0) == 128 and XS.cells(e, 2) == 32 and XS.index_at(e, 5.3, 0) == 10
          and XS.position(e, 66, 0) == 33.25 and XS.grid_index(o, e, 66, 0) == 33 and XS.stack_index(o, e, 33, 0) == 67
          and abs(XS.fraction(e, 66, 0) - 33.25 / 64) < 1e-12)
    st = XS.open_stack(e)
    check("the title of a cut: across the z-slices, its place and cells", XS.where(XS.side(st, 66, 0)) ==
          "exact stack across its z-slices: x = 33.25 Mpc (67 of 128), 128×32 cells, exact averages over cells of "
          "500×2000 kpc, 500 kpc thick", XS.where(XS.side(st, 66, 0)))
    full = XS.plane(e, 10, "density", "value")[0]
    quick, sd, f = XS.plane(e, 10, "density", "value", max_side=32)
    check("a quick preview of a slice: block means down to 32 pixels a side, float32 like the full plane",
          quick.shape == (32, 32) and f == 4 and quick.dtype == np.float32 and full.dtype == np.float32
          and np.allclose(quick, full.reshape(32, 4, 32, 4).mean(axis=(1, 3)), rtol=1e-6), f"{quick.shape} {f}")
    cut = XS.plane(e, 10, "density", "value", axis=0)[0][:, ::4]       # (y, z): one column per slice
    quick, sd, f = XS.plane(e, 10, "density", "value", axis=0, max_side=32)
    want = cut.reshape(32, 4, 8, 4).mean(axis=(1, 3))                  # blocks of 4 slices: 20.. unwritten (NaN)
    check("... and of a cut: the written slices' means, unwritten blocks blank, square pixels",
          quick.shape == (32, 32) and np.isnan(quick[:, 20:]).all() and np.allclose(quick[:, :20], want[:, :5].repeat(4,
          axis=1), rtol=1e-6), f"{quick.shape} {np.isnan(quick).sum()}")
    keep = XS.SLOW_COLUMN
    cols = st.path / "density.f32.cols"
    cols.rename(cols.with_suffix(".away"))
    XS.SLOW_COLUMN = 0
    try:
        XS.plane(e, 10, "density", "value", axis=0)
        msg = ""
    except ValueError as err:
        msg = str(err)
    finally:
        XS.SLOW_COLUMN = keep
        cols.with_suffix(".away").rename(cols)
    check("an x-plane that would read a big file without its column copy says how to make it",
          "stack_columns.py" in msg and "column copy" in msg, msg)


def gui(data: Path, exact: Path, point: Path):
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as e:
        print(f"SKIP (GUI part): PySide6 is not importable ({e})")
        return
    import explore as E
    import explore_save as ES
    import explore_stack as XS
    import runspec as rs
    print("Explore")
    qa = QApplication.instance() or QApplication([])
    view = E.ExploreView()
    x = E.ExploreControls(view, lambda: str(data), lambda: [], ic_roots_fn=lambda: [str(TMP / "scratch")])
    view.resize(900, 800)
    real_procs = rs.dtfe_processes
    rs.dtfe_processes = lambda max_age=2.0: {"runs": [], "servers": []}
    e, p = XS.PREFIX + str(exact), XS.PREFIX + str(point)
    try:
        x.refresh_outputs()
        ok = wait_for(qa, lambda: not x._busy and x.current is not None and x._plane is not None, 30)
        check("the synthetic output is shown", ok and x.current.sim == SIM, str(x.current and x.current.root))
        items = [x.pts_combo.itemData(i) for i in range(x.pts_combo.count())]
        other = XS.PREFIX + str(TMP / "scratch" / SIM / "snapdir_050" / "exact_stack_z32x8")
        check("the Hi-res slice row is shown and lists both stacks, and the one on the scratch disk",
              x._out_form_map.isRowVisible(x.pts_combo) and e in items and p in items and other in items, str(items))
        x.axis.setCurrentIndex(2)
        x.index.setValue(30)                    # z cell 30 of 64: centre 30.5 Mpc
        wait_for(qa, lambda: not x._busy and x._req is not None and x._req["index"] == 30, 30)
        x.pts_combo.setCurrentIndex(x.pts_combo.findData(e))
        ok = wait_for(qa, lambda: not x._busy and x._req is not None and x._req.get("pts") == e
                      and x._plane is not None, 30)
        check("the exact stack chosen: axis z, free; the slice controls step through its 32 slices from the one nearest "
              "the slice shown (15, z = 31)", ok and x.axis.currentIndex() == 2 and x.axis.isEnabled()
              and x.index.isEnabled() and x.slider.isEnabled() and x.index.maximum() == 31 and x.slider.maximum() == 31
              and x.index.value() == 15 and x._req["stack_index"] == 15 and x._req["index"] == 31,
              f"axis {x.axis.currentIndex()} max {x.index.maximum()} value {x.index.value()} req {x._req.get('index')}")
        check("the map is the stack's slice 15 (density 16 + the ramp)", x._plane is not None
              and np.allclose(x._plane, XS.plane(e, 15, "density", "value")[0]), str(x._plane[:1, :2]))
        title = view.title.text()
        check("the title names the exact stack, the slice's place and number", "exact stack: z = 31.00 Mpc (slice 16 "
              "of 32), 128×128 cells" in title, title)
        x.index.setValue(16)
        ok = wait_for(qa, lambda: not x._busy and x._req.get("stack_index") == 16 and x._plane is not None
                      and abs(float(x._plane[0, 0]) - 17.0) < 1e-6, 30)
        check("the next slice: the stack's slice 16", ok, str(x._plane[:1, :1] if x._plane is not None else None))
        import explore_ahead as AH
        end = time.time() + 30
        while time.time() < end and not any(k == 17 for _, k in E.AHEAD._kept):
            qa.processEvents()
            time.sleep(0.02)
        hits = E.AHEAD.hits
        x.index.setValue(17)
        ok = wait_for(qa, lambda: not x._busy and x._req.get("stack_index") == 17 and x._plane is not None
                      and abs(float(x._plane[0, 0]) - 18.0) < 1e-6, 30)
        check("the next slice was made ahead in the background and comes from there",
              ok and E.AHEAD.hits == hits + 1 and np.array_equal(x._plane, XS.plane(e, 17, "density", "value")[0]),
              f"hits {hits} -> {E.AHEAD.hits}")
        x.index.setValue(16)
        wait_for(qa, lambda: not x._busy and x._req.get("stack_index") == 16 and x._plane is not None, 30)
        pt = x._point(10, 20)
        check("the read-out's position is the slice's own (z = 33)", pt is not None and abs(pt[0][2] - 33.0) < 1e-9
              and abs(pt[1] - float(x._plane[pt[2]])) < 1e-12, str(pt))
        check("the remembered place is the slice's (33 of 64 Mpc)", abs(x._keep["frac"] - 33.0 / 64.0) < 1e-9,
              str(x._keep))
        stem = ES.map_stem(x._req, x._geometry(), None, x._pts_side)
        check("Save image's name says the stack and the slice", "exact-stack128x128x32-slice16" in stem
              and "_z33.00Mpc_" in stem, stem)
        x.field.setCurrentIndex(x.field.findData("streams"))
        ok = wait_for(qa, lambda: not x._busy and x._req["field"] == "streams" and x._plane is not None
                      and float(x._plane.max()) == 17.0, 30)
        check("another field on the same slice: the stack's stream count", ok, str(x._plane.max() if x._plane is not None
                                                                                    else None))
        x.field.setCurrentIndex(x.field.findData("density"))
        x.axis.setCurrentIndex(0)
        ok = wait_for(qa, lambda: not x._busy and x._req.get("axis") == 0 and x._plane is not None, 30)
        check("axis x on the stack: its 128 x cells, at the same place (x = 33.25, cell 66), the cut across its slices",
              ok and x.index.maximum() == 127 and x.index.value() == 66 and x._req["stack_index"] == 66
              and x._req["index"] == 33 and x._plane.shape == (128, 128)
              and np.allclose(x._plane, XS.plane(e, 66, "density", "value", axis=0)[0], equal_nan=True),
              f"{x.index.maximum()} {x.index.value()} {x._req.get('index')}")
        title = view.title.text()
        check("its title: across the z-slices at x = 33.25", "exact stack across its z-slices: x = 33.25 Mpc (67 of 128)"
              in title, title)
        pt = x._point(10, 20)
        img = view.canvas._img
        grey = img is not None and img.pixelColor(127, 0).getRgb()[:3] == E.NAN_GREY
        check("the read-out is at x = 33.25; unwritten slices are grey", pt is not None and abs(pt[0][0] - 33.25) < 1e-9
              and grey, f"{pt} {img.pixelColor(127, 0).getRgb() if img is not None else None}")
        x.index.setValue(67)
        ok = wait_for(qa, lambda: not x._busy and x._req.get("stack_index") == 67 and x._plane is not None, 30)
        check("the next x cell: 67", ok and x._req["index"] == 33)
        x.axis.setCurrentIndex(2)
        ok = wait_for(qa, lambda: not x._busy and x._req.get("axis") == 2 and x._plane is not None, 30)
        check("back to z: the 32 slices, the one at the same fraction of the box (33.75 -> slice 16)",
              ok and x.index.maximum() == 31 and x.index.value() == 16 and x._plane.shape == (128, 128),
              f"{x.index.maximum()} {x.index.value()}")
        x.index.setValue(25)
        ok = wait_for(qa, lambda: not x._busy and x._plane is None and "not written yet" in view.canvas.text(), 30)
        check("an unwritten slice: the map says so", ok, view.canvas.text())
        x.index.setValue(16)
        wait_for(qa, lambda: not x._busy and x._plane is not None, 30)
        if x.zoom_kind.value() == "view":           # (the default zoom kind)
            x._dragged(10, 10, 40, 40)
            qa.processEvents()
            check("Magnify works on a stack slice (a drag magnifies the picture)", view.canvas.view is not None,
                  str(view.canvas.view))
            view.canvas.reset_view()
        x.pts_combo.setCurrentIndex(x.pts_combo.findData(p))
        ok = wait_for(qa, lambda: not x._busy and x._req.get("pts") == p and x._plane is not None, 30)
        check("from the exact stack to the point stack: its 16 slices, from the one nearest z = 33 (slice 8)",
              ok and x.index.maximum() == 15 and x.index.value() == 8 and x._req["stack_index"] == 8
              and "point stack: z = 34.00 Mpc (slice 9 of 16), 64×64 points" in view.title.text()
              and "point evaluation" in view.title.text(), f"{x.index.maximum()} {x.index.value()} {view.title.text()}")
        x.pts_combo.setCurrentIndex(0)
        ok = wait_for(qa, lambda: not x._busy and not x._req.get("pts") and x._plane is not None, 30)
        check("off again: the grid's 64 cells, at the cell holding the slice (34 Mpc: cell 34), axis free",
              ok and x.index.maximum() == N - 1 and x.index.value() == 34 and x.axis.isEnabled()
              and x._req["index"] == 34, f"{x.index.maximum()} {x.index.value()}")
        x.pts_combo.setCurrentIndex(x.pts_combo.findData(e))
        wait_for(qa, lambda: not x._busy and x._req.get("pts") == e and x._plane is not None, 30)
        x.refresh_outputs()                     # the same output again (a new object): the stack and its slice stay
        ok = wait_for(qa, lambda: not x._busy and x._req is not None and x._req.get("pts") == e and x._plane is not None,
                      30)
        check("a refresh keeps the stack and its slice", ok and x.index.maximum() == 31
              and x.index.value() == XS.stack_index(x.current, e, 34), f"{x.index.maximum()} {x.index.value()}")
        scrolling(qa, x, view, e)
    finally:
        rs.dtfe_processes = real_procs
        x.shutdown()


def scrolling(qa, x, view, e):
    """Scrolling faster than the full slices are made (each made 0.4 s slow here): a quick preview of a slice not made
    yet at once, the pictures following the slider and never going back, the full slice when it stops."""
    import explore as E
    import explore_stack as XS
    real = E.SliceWorker.result
    side, ahead, render = E.STACK_PREVIEW_SIDE, E.AHEAD.ahead, E.AHEAD._render

    def slow(req):
        if req.get("preview_of") is None:
            time.sleep(0.4)
        return real(req)

    drawn, ranges = [], []
    set_rgb, preview_drawn = view.canvas.set_rgb, x._stack_preview_drawn

    def rec(rgb):
        set_rgb(rgb)
        if rgb is not None and x._stack_drawn is not None:
            drawn.append((x._stack_drawn[1], x._stack_drawn[2], tuple(rgb.shape[:2])))

    def rec_preview(res, full):
        ranges.append(res["vrange"])
        preview_drawn(res, full)

    E.SliceWorker.result = staticmethod(slow)
    E.STACK_PREVIEW_SIDE, E.AHEAD.ahead, E.AHEAD._render = 32, 1, slow
    E.AHEAD.clear()
    view.canvas.set_rgb, x._stack_preview_drawn = rec, rec_preview
    try:
        last = x._stack_range[1] if x._stack_range else None
        x.index.setValue(4)
        ok = wait_for(qa, lambda: "quick 32×32 preview" in view.title.text(), 10)
        check("a slice not made yet: a quick 32×32 preview of it at once, in the last map's colours; values wait",
              ok and drawn[-1:] == [(4, False, (32, 32))] and ranges[-1:] == [last] and x._plane is None
              and "quick preview" in view.readout.text(), f"{drawn} {ranges} {last} {view.title.text()}")
        ok = wait_for(qa, lambda: not x._busy and x._plane is not None, 10)
        check("... then the full slice replaces it", ok and drawn[-1] == (4, True, (128, 128))
              and "quick" not in view.title.text() and np.allclose(x._plane, XS.plane(e, 4, "density", "value")[0]),
              f"{drawn} {view.title.text()}")
        drawn.clear()
        for k in range(5, 17):
            x.index.setValue(k)
            wait_for(qa, lambda: False, 0.06)   # ~16 slices a second
        ok = wait_for(qa, lambda: not x._busy and x._plane is not None and x._req.get("stack_index") == 16
                      and drawn[-1:] == [(16, True, (128, 128))], 15)
        idx = [d[0] for d in drawn]
        quick = {d[0] for d in drawn if not d[1]}
        check("scrolling faster than slices are made: quick pictures of the slices passed, never back, then the full "
              "last one", ok and idx == sorted(idx) and len(quick) >= 4 and drawn[-1] == (16, True, (128, 128)),
              str(drawn))
    finally:
        E.SliceWorker.result = staticmethod(real)
        E.STACK_PREVIEW_SIDE, E.AHEAD.ahead, E.AHEAD._render = side, ahead, render
        view.canvas.set_rgb, x._stack_preview_drawn = set_rgb, preview_drawn
        E.AHEAD.clear()


def grid_on_stack(data: Path, exact: Path):
    """The figure grid and its nested zoom on the map's hi-res slice stack: the panels of the map's output read the
    stack's plane at the map's stack cell (the zoom's steps cropped from it at the stack's resolution), the other
    panels and an unwritten slice the grid's; the slice controls' stack cell is turned into the grid's for them."""
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as e:
        print(f"SKIP (grid on a stack): PySide6 is not importable ({e})")
        return
    import explore as E
    import explore_grid as XG
    import explore_stack as XS
    import runspec as rs
    print("figure grid on a stack")
    qa = QApplication.instance() or QApplication([])
    view = E.ExploreView()
    x = E.ExploreControls(view, lambda: str(data), lambda: [], ic_roots_fn=lambda: [str(TMP / "scratch")])
    view.resize(900, 800)
    real_procs = rs.dtfe_processes
    rs.dtfe_processes = lambda max_age=2.0: {"runs": [], "servers": []}
    e = XS.PREFIX + str(exact)
    idle = lambda: x._grid_shown and not x._grid_busy and x._grid_pending is None    # noqa: E731
    try:
        x.refresh_outputs()
        wait_for(qa, lambda: not x._busy and x.current is not None and x._plane is not None, 30)
        x.field.setCurrentIndex(x.field.findData("density"))
        x.axis.setCurrentIndex(1)                       # y-planes: cuts across the z-slices, 128 cells along y
        wait_for(qa, lambda: not x._busy and x._req is not None and x._req["axis"] == 1 and x._req["field"] == "density", 30)
        x.pts_combo.setCurrentIndex(x.pts_combo.findData(e))
        x.index.setValue(100)                           # y cell 100 of the stack's 128 (beyond the grid's 64)
        ok = wait_for(qa, lambda: not x._busy and x._req is not None and x._req.get("stack_index") == 100
                      and x._plane is not None, 30)
        x.grid_set_layout(2, 2)
        x.grid_zoom.setChecked(True)
        ok = ok and wait_for(qa, lambda: idle() and view.canvas.links is not None, 30)
        req = x.grid_request()
        items = XG.grid_items(req)
        want, sd, _f = XS.plane(e, 100, "density", "value", axis=1)
        st = {it["zoom_step"]: it for it in items if it is not None}
        c1 = st[1]["cells"]
        check("a y-cut of the stack beyond the grid's cells: the nested zoom shows (no failure), every panel on the "
              "stack's plane, the zoom's squares cropped from it at the stack's resolution",
              ok and x._grid_shown and req["index"] == 50 and all(p["hires"] == {"data": e, "k": 100}
                                                                   for p in req["panels"])
              and st[0]["plane"].shape == want.shape and np.allclose(st[0]["plane"], want, equal_nan=True)
              and np.allclose(st[1]["plane"], want[c1[0]:c1[1], c1[2]:c1[3]], equal_nan=True)
              and "on the hi-res slice (128×128 exact stack)" in x.grid_state.text(),
              f"{ok} {x._grid_shown} {req['index']} {want.shape} {st[0]['plane'].shape} {x.grid_state.text()!r}")
        check("... its extent is the stack's (the box, Mpc), the title's position the stack cell's",
              st[0]["ext"] == [0.0, 64.0, 0.0, 64.0] and abs(req["position_at"][1] - XS.position(e, 100, 1)) < 1e-9,
              f"{st[0]['ext']} {req['position_at']}")
        # a z-plane past the written slices: the grid's slice instead, the grid stays
        x.axis.setCurrentIndex(2)
        wait_for(qa, lambda: not x._busy and x.index.maximum() == 31, 30)
        x.index.setValue(25)                            # slice 26 of 32: not written (20 are)
        ok = wait_for(qa, lambda: idle() and x.grid_request()["panels"][0]["hires"]["k"] == 25, 30)
        items = XG.grid_items(x.grid_request())
        check("an unwritten stack slice: the panels fall back to the grid's slice, the grid stays shown",
              ok and x._grid_shown and all("hires" not in it for it in items if it is not None)
              and items[0]["plane"].shape == (64, 64), f"{ok} {x._grid_shown}")
        x.index.setValue(10)
        ok = wait_for(qa, lambda: idle() and x.grid_request()["panels"][0]["hires"]["k"] == 10, 30)
        items = XG.grid_items(x.grid_request())
        st = {it["zoom_step"]: it for it in items if it is not None}
        check("a written z-slice: the stack's 128 x 128 plane (density 11 + the ramp), its steps cropped from it",
              ok and st[0]["plane"].shape == (128, 128) and abs(float(st[0]["plane"][0, 0]) - 11.0) < 1e-6,
              f"{st[0]['plane'].shape} {st[0]['plane'][0, 0]}")
        # the squares as point values: asked for on the stack slice's own plane (its position, not the grid cell's)
        sent = []
        x._to_zoom.disconnect(x._server.zoom)
        x._to_zoom.connect(sent.append)
        x._server_running, x._server_output = True, x.current
        try:
            x.grid_zoom_kind.setCurrentIndex(x.grid_zoom_kind.findData("point"))
            ok = wait_for(qa, lambda: idle() and len(sent) == 1, 30)
            r = sent[0] if sent else {}
            at = float(XS.position(e, 10, 2))
            check("point values on the stack's slice: the square asked for at the stack plane's position (z = "
                  f"{at:.2f}), not the grid cell's centre", ok and abs(float(r["coords"][2][0]) - at) < 1e-9
                  and r["index"] == x.grid_request()["index"] and r["grid_zoom"][0] == ("at", round(at, 9)),
                  f"{r.get('coords') and r['coords'][2]} {at}")
        finally:
            x._to_zoom.disconnect(sent.append)
            x._to_zoom.connect(x._server.zoom)
            x._server_running, x._server_output = False, None
            x.grid_zoom_kind.setCurrentIndex(x.grid_zoom_kind.findData("view"))
            wait_for(qa, idle, 30)
        # the plain figure grid too: the map's own output on the stack, another field the stack lacks on the grid
        x.grid_zoom.setChecked(False)
        x.grid_set_row(3, x.current, "velocity", "x")
        ok = wait_for(qa, lambda: idle() and view.canvas.links is None and x.grid_row(3)[1] == "velocity", 30)
        req = x.grid_request()
        flags = [bool(p and p.get("hires")) for p in req["panels"]]
        shrunk = XG._shrink(np.arange(256 * 256, dtype=np.float32).reshape(256, 256), 64, "density")
        check("the plain figure grid: every panel of the map's output on the stack (another field it holds, the "
              "velocity's x component, too); a plane four times the tile shown as its 4 x 4 block means",
              ok and flags == [True, True, True, True] and shrunk.shape == (64, 64)
              and abs(float(shrunk[0, 0]) - float(np.arange(256 * 256).reshape(256, 256)[:4, :4].mean())) < 1e-3,
              f"{flags} {shrunk.shape}")
        x.pts_combo.setCurrentIndex(0)
        ok = wait_for(qa, lambda: idle() and not any(p and p.get("hires") for p in x.grid_request()["panels"]), 30)
        check("hi-res slice off: every panel on the grid again", ok and x._grid_shown)
        x.show_grid(False)
        wait_for(qa, lambda: not x._busy and not x._grid_shown, 30)
    finally:
        rs.dtfe_processes = real_procs
        x.shutdown()


def main():
    try:
        data = TMP / "data"
        snapdir = make_snapdir(data)
        exact = make_stack(snapdir, "exact_stack_z128x32", "exact", 128, 32, 20,
                           ("density", "streams", "caustic", "velocity", "dispTrace"))
        point = make_stack(snapdir, "pointeval_stack_z64x16", None, 64, 16, 16, ("density", "streams", "caustic"))
        pure(snapdir, exact, point)
        gui(data, exact, point)
        grid_on_stack(data, exact)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"\nRESULT: {len(PASS)} passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
