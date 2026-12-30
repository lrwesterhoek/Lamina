"""How Explore's presets of the map, the zoom and the figure grid end (src/app/explore_presets_ui.cc), on a small run made here:
  * after 'none' everything that a person can set is as it was before the preset: the state that the window remembers, the
    zoom's steps, no title, marks or rows left, whatever was set before (own ranges, zooms, panels, overlays);
  * the same after another output was shown meanwhile, one on another grid or without the data among them;
  * what was changed by hand while it was on stays;
  * the window closed with a preset on: the next session has it, or for a zoom's the controls as before it; 'none' there;
  * the remembered output is gone, or the preset's data are: the settings as before it;
  * the outputs read again with it on, 'none' from another view, the data's disk away for a while;
  * a preset whose search a job stopped, chosen again;
  * the void chosen before a preset that chooses one itself, or draws only others;
  * the remembered one while the outputs are still being listed (a slow disk): another chosen meanwhile, a slice moved.
Usage:  python3 tests/py_lamina_explore_preset_ends_test.py      (exit 0 = pass; needs ./lamina and ./lamina-app)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from _app_golden import plain_env
from _harness import REPO, Skip, check, setup, summary
from _slow_disk import SlowDisk

TMP = Path(setup("lamina_preset_ends_", paths=("python", "tests"), mpl_agg=True))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
N, BOX, NP = 32, 60.0, 48                    # cells and particles a side, Mpc (so many: a wall stands out from their noise)
RUN = TMP / "data" / "Voids-Dark"
A = [0.5, 1.0]                               # the snapshots' scale factors
EARLY, LATE = (RUN / f"snapdir_{k:03d}" / "ps_output" for k in range(2))
FINE, BARE = TMP / "data" / "Fine-Dark" / "snapdir_000" / "ps_output", TMP / "data" / "Bare-Dark" / "snapdir_000" / "ps_output"
SMALL = TMP / "data" / "Small-Dark" / "snapdir_000" / "ps_output"      # ... in a smaller box
PLAIN = LATE.with_name("output")             # the late one without the number of streams
FLAT = TMP / "data" / "Flat-Dark" / "snapdir_000" / "ps_output"        # a 2D one
ROUGH = TMP / "data" / "Rough-Dark" / "snapdir_000" / "ps_output"      # half as many cells
VOIDS = [((40, 38, 36), 9.0), ((20, 20, 20), 7.0), ((22, 45, 12), 6.0), ((50, 10, 48), 6.0), ((36, 20, 21), 6.0)]
MENUS = {"map_preset": ("expansion", "density_streams", "void_flow", "tides"), "zoom_preset": ("lowest_wall", "box_void_wall_fold"),
         "grid_preset": ("void_through_time", "one_void_six_fields")}
PRESETS = [(menu, name) for menu, names in MENUS.items() for name in names]
# those that look at the voids' own shapes (here where all of the presets are tried)
SHAPES = [(menu, name) for menu, names in {
    "map_preset": ("voids", "void_basins", "void_depths", "void_surroundings", "void_expansion"), "zoom_preset": ("into_wall", "into_void", "void_close"),
    "grid_preset": ("void_three_sides", "largest_voids", "void_smoothings", "smoothed_and_full")}.items() for name in names]
NONE = {"set": {"map_preset": 0, "zoom_preset": 0, "grid_preset": 0}}
VOID = {"set": {"map_void": 1}}                 # (the Void menu of Flow out of voids: the largest)
NOTE = {"state": 1, "dump": True}


def build():
    """Round voids that empty with time in uneven matter, matter that streams out of them, folds between them."""
    import h5py
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(3)
    x1, ids = rng.random((NP ** 3, 3)) * BOX, np.arange(1, NP ** 3 + 1, dtype=np.uint64)
    for root, a, n in ((EARLY, A[0], N), (LATE, A[1], N), (FINE, 1.0, 2 * N), (ROUGH, 1.0, N // 2), (BARE, 1.0, N)):
        c = (np.indices((n, n, n)) + 0.5) * BOX / n
        noise = gaussian_filter(rng.standard_normal((n, n, n)), 1.5 * n / N, mode="wrap")
        ln, vel = 0.3 * noise / noise.std(), np.zeros((n, n, n, 3))
        for p, r in VOIDS:
            d = np.stack([(c[k] - p[k] + BOX / 2) % BOX - BOX / 2 for k in range(3)], -1)
            shape = np.exp(-0.5 * (d ** 2).sum(-1) / (0.5 * r) ** 2)
            ln -= (1 + 2 * a) * shape
            vel += 25 * d * shape[..., None]
        rho = np.exp(ln)
        root.parent.mkdir(parents=True)
        fields = {"den": rho / rho.mean()}
        if root != BARE:
            fields |= {"vel": vel + 20 * rng.standard_normal(vel.shape), "streams": 1 + 2 * (ln > 0.3) + 2 * (ln > 0.6)}
        for f, y in fields.items():
            root.with_name(f"ps_output.a_{f}").write_bytes(y.astype(np.float32).tobytes())
        info = {"estimator": "ps", "box_mpc": [0, BOX] * 3, "redshift": 1 / a - 1, "periodic": True}
        root.with_name("ps_output.gui.json").write_text(json.dumps(info))
        if root in (EARLY, LATE):
            with h5py.File(root.with_name(f"combined_{root.parent.name[-3:]}.hdf5"), "w") as f:
                h = f.create_group("Header").attrs
                h["BoxSize"], h["Redshift"], h["Time"], h["HubbleParam"], h["HFreeUnits"] = BOX * 1000, 1 / a - 1, a, 0.7, 0.7
                h["Omega0"], h["OmegaLambda"], h["MassTable"] = 0.3, 0.7, np.array([0, 0.5, 0, 0, 0, 0])
                h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, NP ** 3, 0, 0, 0, 0], np.int64)
                f["PartType1/Coordinates"], f["PartType1/ParticleIDs"] = x1 * 1000, ids
    SMALL.parent.mkdir(parents=True)
    SMALL.with_name("ps_output.a_den").write_bytes(BARE.with_name("ps_output.a_den").read_bytes())
    SMALL.with_name("ps_output.gui.json").write_text(json.dumps(info | {"box_mpc": [0, 0.8 * BOX] * 3}))
    for f in ("den", "vel"):
        PLAIN.with_name(f"output.a_{f}").write_bytes(LATE.with_name(f"ps_output.a_{f}").read_bytes())
    PLAIN.with_name("output.gui.json").write_text(json.dumps(info))
    FLAT.parent.mkdir(parents=True)
    np.fromfile(BARE.with_name("ps_output.a_den"), np.float32).reshape(N, N, N)[:, :, 5].tofile(FLAT.with_name("ps_output.a_den"))
    FLAT.with_name("ps_output.gui.json").write_text(json.dumps(info | {"box_mpc": [0, BOX] * 2, "dim": 2}))


build()


def app(*st, data=TMP / "data", **env):
    """The app's answers to the steps that ask for the state."""
    for p in (LAMINA, APP):
        if not p.exists():
            raise Skip(f"./{p.name} is not built (make {p.name})")
    f = TMP / "steps.json"
    f.write_text(json.dumps({"steps": [{"window": [1400, 900]}, {"tab": 5}, *st]}))
    p = subprocess.run([str(APP), "--root", str(data), "--explore-steps", str(f)], capture_output=True, text=True, timeout=900,
                       env=plain_env(TMP, **{"LAMINA_ANALYSIS_CACHE": TMP / "cache"} | env))
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout[p.stdout.index("["):])
    assert all(x["selected"] for x in out if "selected" in x), [x for x in out if "selected" in x]
    return [x for x in out if "state" in x]


def flat(x, name=""):
    if isinstance(x, dict) and x:
        return {k: v for key, y in x.items() for k, v in flat(y, f"{name}.{key}" if name else key).items()}
    return {name: x}


def person(note):
    """What a person can set and sees set, of a note: the state but the page of controls open, and the zoom's steps."""
    d = flat({k: v for k, v in note["state"].items() if k not in ("page", "tessellation", "preset")})
    return d | {"view": note["line"]["view"], "steps": note["line"]["steps"], "step": note["zoom"]["at"], "kept zoom": note["kept_zoom"]}


def same(was, now, but=(), of=""):
    a, b = person(was), person(now)
    other = {k: (a.get(k), b.get(k)) for k in {*a, *b} if a.get(k) != b.get(k) and k.split(".")[0] not in but}
    assert not other, (of, other)


def nothing_left(note, of=""):
    p, d = note["presets"], note.get("marks", {"skeleton": {"on": False}, "tides": {"on": False}})
    assert p["on"] is None and not p["waiting"] and not p["zooms"]["line"] and not note["phase"] and note["state"]["preset"] is None, (of, p["on"])
    assert (note.get("mark_layers") or 0) == sum(bool(d[k]["on"]) for k in ("skeleton", "tides")), (of, note.get("mark_layers"))
    assert "wall:" not in note["title"] and "void's frame" not in note["title"], (of, note["title"])


OWN = [{"set": {"field": "density"}}, {"set": {"cmap": "viridis", "clip": 1.0}}, {"set": {"smooth": 3.0, "axis": 1}},
       {"set": {"index": 10, "thickness": 2, "void_sigma": 3.0}}]
WAYS = {                                     # what was set before the preset
    "an own look and slice": OWN,
    "a fixed range over a slice's": [{"set": {"field": "density"}}, {"set": {"range_mode": "slice"}}, {"set": {"range_mode": "fixed"}},
                                     {"set": {"vmin": "0.1", "vmax": "30"}}],
    "a zoom in a zoom, a fixed range there": [{"set": {"field": "density"}}, {"set": {"range_mode": "fixed"}}, {"set": {"vmin": "0.2", "vmax": "20"}},
                                              {"zoom_view": 2.0}, {"set": {"range_mode": "zoom"}}, {"zoom_view": 1.7}],
    "overlays on another field": [{"set": {"field": "divergence"}}, {"set": {"light": True, "contours": True, "vectors": True}},
                                  {"set": {"voids": True, "void_shape": "basin", "void_shade": "size"}},
                                  {"set": {"flow_mode": "stream", "flow_count": 16, "frame": "void"}}],
    "many particle paths, not shown": [{"set": {"flow_mode": "particles"}}, {"set": {"flow_count": 150}}, {"set": {"flow_mode": 0}}],
    "a page of the figure grid": [{"set": {"view": "grid"}}, {"set": {"grid_layout": 2}}, {"press": "grid_fill_f"}, {"set": {"grid_merge": True}}],
    "ranges per panel, of panels that cannot be merged": [
        {"restore": {"root": str(LATE), "grid": {"layout": "1x2", "shared": False, "merge": True},
                     "grid_rows": [{"row": k, "root": str(r), "field": "density", "component": "value"} for k, r in enumerate((LATE, SMALL))]}}],
    "a nested zoom": [{"set": {"field": "streams"}}, {"set": {"view": "nested"}}, {"set": {"nested_layout": 1}}, {"drag": [100, 100, 220, 220]}],
}


def t_none():
    """Every preset and 'none' after each of the ways above."""
    for way, own in WAYS.items():
        notes = app({"select": str(LATE)}, *own, NOTE, *(s for menu, name in PRESETS + SHAPES for s in ({"set": {menu: name}}, NOTE, NONE, NOTE)))
        for k, (_, name) in enumerate(PRESETS + SHAPES):
            on = notes[2 * k + 1]["presets"]
            assert on["on"] == name and bool(on["zooms"]["line"]) == (name in ("lowest_wall", "into_wall")), (way, name, on["on"], on["zooms"]["line"])
            same(notes[0], notes[2 * k + 2], of=(way, name))
            nothing_left(notes[2 * k + 2], (way, name))


check("none: all that a person sets is as before the preset", t_none)


def t_after_another():
    """A preset chosen while another is on, and 'none': as before the first of them."""
    for way in ("an own look and slice", "overlays on another field", "a page of the figure grid"):
        for step in (1, 3):
            pairs = [(p, PRESETS[(k + step) % len(PRESETS)]) for k, p in enumerate(PRESETS)]
            notes = app({"select": str(LATE)}, *WAYS[way], NOTE,
                        *(s for a, b in pairs for s in ({"set": {a[0]: a[1]}}, {"set": {b[0]: b[1]}}, NONE, NOTE)))
            for (a, b), note in zip(pairs, notes[1:]):
                same(notes[0], note, of=(way, a[1], b[1]))
                nothing_left(note, (way, a[1], b[1]))


check("one preset after another, and none", t_after_another)


def t_since():
    """What was changed by hand while the preset was on stays, also in the next session; the rest is as before it."""
    names = [name for menu, name in PRESETS if menu == "map_preset"]
    notes = app({"select": str(LATE)}, *OWN, NOTE, *(s for name in names for s in ({"set": {"map_preset": name}}, {"set": {"smooth": 4.0, "contours": True}}, NOTE, NONE, NOTE,
                                                                                  {"set": {"smooth": 3.0, "contours": False}})))
    later = app(*(s for on in notes[1::2] for s in ({"select": str(EARLY)}, {"select": str(LATE)}, {"restore": on["state"]}, NONE, NOTE)))
    for name, on, *ends in zip(names, notes[1::2], notes[2::2], later):
        assert on["presets"]["on"] == name, (name, on["presets"]["on"])
        for note in ends:
            assert (note["state"]["smooth"], note["state"]["contours"]) == (4.0, True), (name, note["state"]["smooth"], note["state"]["contours"])
            same(notes[0], note, but=("smooth", "contours"), of=name)
            nothing_left(note, name)


check("changed by hand with a preset on, and none", t_since)


def t_elsewhere():
    """Another output shown while the preset is on, 'none' there, and back: as without the preset."""
    # (the figure grid goes along with the output)
    zoomed, page = WAYS["a zoom in a zoom, a fixed range there"], WAYS["a page of the figure grid"]
    for there, ways in ((EARLY, (OWN, zoomed, page)), (FINE, (OWN, zoomed)), (ROUGH, (OWN,)), (BARE, (OWN, zoomed))):
        go, back = {"select": str(there)}, {"select": str(LATE)}
        for own in ways:
            notes = app(back, *own, go, NOTE, back, NOTE, *(s for menu, name in PRESETS for s in ({"set": {menu: name}}, go, NONE, NOTE, back, NOTE)))
            for k, (_, name) in enumerate(PRESETS):
                for where in (0, 1):
                    same(notes[where], notes[2 * k + 2 + where], of=(there.parts[-3], name, "there" if where == 0 else "back"))
                    nothing_left(notes[2 * k + 2 + where], name)


check("none on another output, on another grid, on one without the data", t_elsewhere)


def t_lacking():
    """An output without the field that the preset shows, and a 2D one, shown while it is on: the field, its component and the slice that
    the user had, there and back."""
    own = [{"set": {"field": "velocity"}}, {"set": {"component": "y"}}, {"set": {"axis": 1}}, {"set": {"index": 10}}]
    for there in (PLAIN, FLAT):
        go, back = {"select": str(there)}, {"select": str(LATE)}
        notes = app(back, *own, go, NOTE, back, NOTE,
                    *(s for menu, name in PRESETS + SHAPES for s in (*own, {"set": {menu: name}}, go, NONE, NOTE, back, NOTE)))
        for k, (_, name) in enumerate(PRESETS + SHAPES):
            for where in (0, 1):
                same(notes[where], notes[2 * k + 2 + where], of=(there.name, name, "there" if where == 0 else "back"))
                nothing_left(notes[2 * k + 2 + where], name)


    # (... with a nested zoom of one's own)
    fold, look = {"set": {"zoom_preset": "box_void_wall_fold"}}, [{"select": str(LATE)}, {"set": {"view": "nested"}}, NOTE]
    want, note = app({"select": str(LATE)}, *WAYS["a nested zoom"], {"set": {"view": "map"}}, {"select": str(FLAT)}, *look, {"set": {"view": "map"}}, fold,
                     {"select": str(FLAT)}, *look)
    same(want, note, of="a nested zoom")


check("an output without the preset's field, and a 2D one", t_lacking)


def t_hires():
    """A slice of a hi-res stack, and one hi-res plane, shown before the preset: those again after it."""
    n, slices, rng = 40, 2 * N, np.random.default_rng(5)
    d, plane = LATE.with_name("pointeval_stack_z"), RUN / "hires_plane_y20.json"
    d.mkdir()
    np.exp(rng.normal(size=(slices, n, n))).astype("<f4").tofile(d / "density.f32")
    rng.integers(1, 12, size=(slices, n, n)).astype("<u2").tofile(d / "streams.u16")
    np.ones(slices, np.uint8).tofile(d / "done.u8")
    whole = {"u0": 0.0, "u1": BOX, "v0": 0.0, "v1": BOX, "nu": n, "nv": n, "box": BOX}
    (d / "stack.json").write_text(json.dumps(whole | {
        "format": "lamina-pointstack-1", "axis": "z", "u_axis": "x", "v_axis": "y", "w0": 0.0, "w1": BOX, "slices": slices,
        "slice_coords": list((np.arange(slices) + 0.5) * BOX / slices), "fields": ["density", "streams"], "method": "point"}))
    np.exp(rng.normal(size=n * n)).astype(np.float64).tofile(LATE.with_name("ps_output.pts_den"))
    plane.write_text(json.dumps(whole | {"axis": "y", "u_axis": "z", "v_axis": "x", "supersample": 1, "center": 20.0, "thickness": 0.0, "planes": 1,
                                         "redshift": 0.0}))
    try:
        for data, place in ((f"stack:{d}", [{"set": {"axis": 2}}, {"set": {"index": 41}}]), (str(plane), [])):
            own = [{"set": {"field": "density", "axis": 0, "index": 7}}, {"set": {"hires": data}}, *place]
            notes = app({"select": str(LATE)}, *own, NOTE, *(s for menu, name in PRESETS for s in ({"set": {menu: name}}, NONE, NOTE, *own)))
            assert notes[0]["state"]["hires"] == data, notes[0]["state"]["hires"]
            for (_, name), note in zip(PRESETS, notes[1:]):
                same(notes[0], note, of=(Path(data).name, name))
                nothing_left(note, name)
            # (... a zoom on it; and the grid's slice chosen by hand meanwhile, at once and in the next session)
            notes = app({"select": str(LATE)}, *own, {"zoom_view": 2.0}, NOTE, *(s for menu, name in PRESETS for s in ({"set": {menu: name}}, NONE, NOTE)))
            assert len(notes[0]["line"]["steps"]) == 2, notes[0]["line"]
            for (_, name), note in zip(PRESETS, notes[1:]):
                same(notes[0], note, of=(Path(data).name, "zoomed", name))
            # (... zoomed out by hand while a preset that leaves the slice there was on; the plane has no stream counts to show)
            on, none = app({"select": str(LATE)}, *own, {"zoom_view": 2.0}, *([{"set": {"map_preset": "density_streams"}}] if place else []), {"zoom_view": 0.2}, NOTE, NONE, NOTE)
            assert bool(on["presets"]["on"]) == bool(place) and not on["line"]["steps"] and not none["line"]["steps"], (on["line"]["steps"], none["line"]["steps"])
            for menu, name in (("zoom_preset", "lowest_wall"), ("grid_preset", "one_void_six_fields")):
                on, none = app({"select": str(LATE)}, *own, {"set": {menu: name}}, {"set": {"axis": 2}}, {"set": {"index": 13}}, NOTE, NONE, NOTE)
                later = app({"select": str(EARLY)}, {"select": str(LATE)}, {"restore": on["state"]}, NONE, NOTE)[0]
                assert not place or abs(none["state"]["index"] - 27) <= 1, none["state"]["index"]      # (of 64)
                same(none, later, of=(Path(data).name, "by hand", name))
    finally:
        for f in (plane, LATE.with_name("ps_output.pts_den"), *d.iterdir()):
            f.unlink()
        d.rmdir()


check("a hi-res slice, and a slice of a stack, before the preset", t_hires)


def t_by_hand():
    """Another view opened while the preset is on stays after 'none'; so does the slices' axis, at the place it was on, also in the next session."""
    for menu, name in PRESETS:
        other = "3d" if menu != "grid_preset" else "map"
        note = app({"select": str(LATE)}, *OWN, {"set": {menu: name}}, {"set": {"view": other}}, NONE, NOTE)[0]
        assert note["line"]["view"] == other, (name, note["line"]["view"])
    six = {"set": {"grid_preset": "one_void_six_fields"}}
    want, on, none = app({"select": str(LATE)}, *OWN, {"set": {"axis": 0}}, NOTE, {"set": {"axis": 1}}, {"set": {"index": 10}}, six, {"set": {"axis": 0}}, NOTE, NONE, NOTE)
    later = app({"select": str(EARLY)}, {"select": str(LATE)}, {"restore": on["state"]}, NONE, NOTE)[0]
    assert on["presets"]["on"] == "one_void_six_fields", on["presets"]["on"]
    for of, note in (("at once", none), ("the next session", later)):
        same(want, note, of=of)


check("another view, another axis by hand", t_by_hand)


def t_as_without():
    """What went on while the preset was on, the same clicks without it: another output with the field, the panels, the view or the slice
    of before; also when the session ended in between."""
    late, early, plain, flat_, small, fine, rough, bare = ({"select": str(r)} for r in (LATE, EARLY, PLAIN, FLAT, SMALL, FINE, ROUGH, BARE))
    see = {name: {"set": {"view": name}} for name in ("map", "grid", "nested", "3d")}
    pair, streams = [see["grid"], {"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_f"}], {"set": {"field": "streams"}}
    rows = lambda *fields: {"restore": {"root": str(LATE), "grid": {"layout": "1x2"},
                                        "grid_rows": [{"row": k, "root": str(LATE), "field": f, "component": "value"} for k, f in enumerate(fields)]}}
    nested = {"restore": rows("density", "streams")["restore"] | {"grid": {"nested": True, "layout": "1x2"}}}
    maps = [{"set": {"map_preset": name}} for name in ("expansion", "tides", "void_flow")]
    walls = [{"set": {"zoom_preset": name}} for name in MENUS["zoom_preset"]]
    six, times = ({"set": {"grid_preset": name}} for name in ("one_void_six_fields", "void_through_time"))
    tides, turned = maps[1], [{"set": {"axis": k}} for k in range(3)]
    ways = [                                     # before it, the presets, since, and what is looked at after 'none'
        ("a field that the other output lacks", [streams], [maps[0], tides], [plain], []),
        ("the figure grid, then a 2D output from the 3D view", [*pair, see["3d"]], [six, tides], [flat_], []),
        ("the nested zoom's other panels", [nested, see["nested"]], [tides, six, *walls], [early], []),
        ("the nested zoom, not shown", [nested, see["nested"], see["map"]], walls, [early], [see["nested"]]),
        ("panels of a field that the other output lacks", [rows("streams", "density"), streams, see["grid"]], [tides, *walls], [plain], []),
        ("... that gives way to the map at a 2D output", [*pair], [six, tides, *walls[:1]], [see["3d"], flat_], [see["grid"]]),
        ("the figure grid, left by hand", [*pair], [six, tides], [early, see["map"]], [see["grid"]]),
        ("the figure grid, shown by hand", [rows("density", "streams"), {"set": {"field": "velocity"}}, see["grid"]], [tides, *walls],
         [see["grid"], early, see["map"]], [see["grid"]]),
        ("the figure grid at the whole slice", [{"set": {"field": "density"}}, {"zoom_view": 2.0}, see["grid"], {"press": "step_0"}], [tides, *walls, six], [], []),
        # (the presets' own slices lie across y, the fold's across x)
        ("a 2D output after the axis was turned", OWN, [six, times, *walls], [turned[0], turned[2], flat_, late], []),
        ("the axis turned", OWN, [six, times, *walls], [turned[0], turned[2]], []),
        ("... then an output of fewer cells", OWN, [six, times], [turned[0], turned[2], rough], [late]),
        ("the nested zoom, ended by a 2D output", [{"set": {"field": "divergence"}}, see["nested"]], walls[:1], [small, flat_, fine], []),
        ("the nested zoom of a zoom, ended on another output", [{"zoom_view": 2.0}, see["nested"]], walls, [fine, rough], [late, see["nested"]]),
        ("the nested zoom, left and opened by hand", [see["nested"]], maps[:2], [see["nested"], fine, early], [late]),
        ("the figure grid, opened by hand after another output", [*pair], maps[:2], [early, see["grid"], fine], []),
        ("... whose panels are of other fields than the preset", [rows("streams", "divergence"), streams, see["grid"]], [tides, maps[0]], [see["grid"], fine], [late]),
        ("... its zoom gone with the axis", [{"set": {"field": "density"}}, {"zoom_view": 2.0}, see["grid"]], maps[:2], [turned[0], turned[2]], []),
        ("... the nested zoom's squares likewise", [{"set": {"field": "density"}}, {"zoom_view": 2.0}, see["nested"]], maps[:2], [turned[0], turned[2]], []),
        ("... there and back", [{"set": {"field": "density"}}, turned[0], {"zoom_view": 2.0}, see["nested"]], [*maps[:2], walls[1]], [turned[1], turned[0]], []),
        ("... the map's zoom", [{"set": {"field": "density"}}, turned[0], {"zoom_view": 2.0}], [tides, six, walls[1]], [turned[1], turned[0]], []),
        ("... behind another view: the squares stay", [{"set": {"field": "density"}}, turned[0], {"zoom_view": 2.0}, see["nested"]], maps[:2],
         [see["grid"], turned[1], turned[0]], [see["map"], see["nested"]]),
        ("... of the panels at one redshift those that go with the map", [see["grid"], {"set": {"grid_layout": "1x2"}}, {"press": "grid_fill_z"}, early],
         [six, tides], [late], []),
        ("the nested zoom, then the 3D view", [see["nested"]], [maps[1], *walls[:1]], [small, bare, see["3d"], small], [see["nested"]]),
        ("the nested zoom, opened by hand", [], [six, times], [see["nested"], bare, flat_, early], []),
        ("the figure grid, opened on the preset's zoom", OWN, walls, [see["grid"]], [late]),
        ("... on a void of its menu", OWN, [[maps[2], VOID]], [see["grid"]], [late]),
        ("... then another output", OWN, walls, [see["grid"], fine], []),
        ("... on a zoom before it", [*OWN, {"zoom_view": 2.0}], walls, [see["grid"]], []),
        ("the user's panels, shown by hand on the preset's map", [rows("streams", "density"), streams, see["grid"]], [tides, walls[1]], [see["grid"], early, plain], []),
        ("... that show another output", [bare, see["grid"], see["map"], late, streams, see["grid"]], [tides], [see["grid"], fine], []),
        ("the nested zoom, visited", [streams, see["nested"]], [tides], [see["nested"], see["map"], early], [see["nested"]]),
        ("Open in Explore", [*pair], [tides, six, *walls], [{"explore": str(EARLY)}], [see["grid"]]),
        ("a field chosen by hand", [rows("streams", "density"), streams, see["grid"]], maps[2:], [{"set": {"field": "velocity"}}, early], []),
        ("the figure grid, left and opened by hand", [{"set": {"field": "density"}}, *pair], [tides, *walls], [see["map"], see["grid"], early], []),
    ]
    for of, own, presets, since, look in ways:
        # (each in a session of its own: the panels are not set back between them)
        presets = [on if isinstance(on, list) else [on] for on in presets]
        notes = [app(late, *own, *on, *since, NONE, *look, NOTE)[0] for on in ([], *presets)]
        for on, note in zip(presets, notes[1:]):
            name = (of, *on[0]["set"].values())
            same(notes[0], note, of=name)
            nothing_left(note, name)
            for k in ("rows", "nested_layout", "shown", "zoom", "zoom_rel"):
                assert note["grid"][k] == notes[0]["grid"][k], (name, k, notes[0]["grid"][k], note["grid"][k])
            assert note["line"]["at"] == notes[0]["line"]["at"], (name, notes[0]["line"], note["line"])
    # (the session ended while a page was on: its panels go along in the next)
    want, on = app(late, *pair, early, NOTE, late, *pair, six, NOTE)
    none = app(early, late, {"restore": on["state"]}, see["grid"], early, NONE, NOTE)[0]
    assert want["grid"]["rows"] == none["grid"]["rows"], (want["grid"]["rows"], none["grid"]["rows"])
    # (... and those that went along before it ended; and those behind a second preset)
    want, on, two = app(late, *pair, early, NOTE, late, *pair, six, early, NOTE, late, *pair, six, early, see["map"], tides, NONE, see["grid"], NOTE)
    none = app(early, late, {"restore": on["state"]}, NONE, see["grid"], NOTE)[0]
    assert want["grid"]["rows"] == none["grid"]["rows"] == two["grid"]["rows"], (want["grid"]["rows"], none["grid"]["rows"], two["grid"]["rows"])
    # (a panel of the field that an output in between lacked: that field again, as the menu has it; not the one that showed the other's)
    was, none = app(late, rows("streams", "density"), streams, see["grid"], NOTE, tides, plain, late, NONE, NOTE)
    same(was, none, of="a field lacked in between")
    assert was["grid"]["rows"] == none["grid"]["rows"], (was["grid"]["rows"], none["grid"]["rows"])
    # (the axis turned by hand is the preset's again: what lay across the user's comes back with it)
    again = {"void_flow": [VOID, turned[2]], "lowest_wall": [turned[2], early, late]}
    for on, view in ((on, view) for on in (maps[2], walls[0]) for view in ([see["nested"], {"drag": [100, 100, 220, 220]}], [see["grid"], {"press": "step_0"}])):
        own = [{"set": {"field": "density"}}, turned[0], {"zoom_view": 2.0}, *view]
        was, none = app(late, *own, NOTE, on, *again[next(iter(on["set"].values()))], NONE, NOTE)
        same(was, none, of=(on, "turned"))
        assert was["grid"]["zoom_rel"] == none["grid"]["zoom_rel"] and was["line"]["at"] == none["line"]["at"], (on, was["grid"]["zoom_rel"], none["grid"]["zoom_rel"])
    # (of the user's two panels the one that led in the grid visited by hand)
    two = {"restore": rows("density")["restore"] | {"grid_rows": [{"row": k, "root": str(r), "field": "density", "component": "value"} for k, r in enumerate((LATE, EARLY))]}}
    want, none = (app(late, two, see["grid"], *since, late, NONE, NOTE)[0]["grid"]["rows"] for since in ([early], [walls[1], see["grid"], early, see["nested"]]))
    assert want == none and want[0] != want[1], (want, none)
    # (a zoom made by hand on the wall's slice stays there, also past a 2D output)
    on, none = app(late, *OWN, turned[0], {"set": {"zoom_preset": "lowest_wall"}}, {"drag": [10, 10, 22, 22]}, NOTE, flat_, late, NOTE)
    at = [(x["title"].split(" · ")[1].split(" = ")[0], x["position"], x["zoom"]["steps"]) for x in (on, none)]
    assert on["presets"]["on"] and not none["presets"]["on"] and at[0] == at[1] and at[0][0] == "y" and len(at[0][2]) == 2, at


check("the same clicks without the preset", t_as_without)


def on_at_the_end():
    return app({"select": str(LATE)}, *OWN, NOTE, *(s for menu, name in PRESETS for s in ({"set": {menu: name}}, NOTE, NONE)))


def t_next_session():
    """The state of a window closed with a preset on, in the next session, and 'none' there."""
    first = on_at_the_end()
    own, closed = first[0], first[1:]
    notes = app({"select": str(EARLY)}, *(s for d in closed for s in ({"select": str(LATE)}, {"restore": d["state"]}, NOTE, NONE, NOTE)))
    for k, (menu, name) in enumerate(PRESETS):
        again, none = notes[2 * k], notes[2 * k + 1]
        if menu == "zoom_preset":                # (a zoom's steps are not kept, so neither is the preset)
            same(own, again, of=name)
        else:
            assert again["presets"]["on"] == name, (name, again["presets"]["on"])
            if menu == "map_preset":             # (the window opens with the map)
                assert again["title"] == closed[k]["title"], (again["title"], closed[k]["title"])
        same(own, none, of=name)
        nothing_left(none, name)
    # (... on another grid: the slice at the user's place in the box)
    names = [k for k, (menu, _) in enumerate(PRESETS) if menu != "zoom_preset"]
    there = {"select": str(FINE)}
    want, *notes = app({"select": str(LATE)}, *OWN, there, NOTE,
                       *(s for k in names for s in ({"select": str(LATE)}, {"restore": closed[k]["state"]}, there, NONE, NOTE)))
    for k, note in zip(names, notes):
        same(want, note, but=("grid_rows",), of=(PRESETS[k][1], "on another grid"))
        nothing_left(note, PRESETS[k][1])
    # (about a void clicked: that one again, on its slice)
    drawn = app({"select": str(LATE)}, {"set": {"voids": True}}, NOTE)[0]["voids"]["overlay"]["ellipses"]
    for x, y, *_ in drawn[:4]:
        closed = app({"select": str(LATE)}, {"set": {"voids": True}}, {"click": [x, y]}, {"set": {"map_preset": "void_flow"}}, NOTE)[0]
        again, none = app({"restore": json.loads(json.dumps(closed["state"]))}, NOTE, NONE, NOTE)
        for of in ("title", "zoom", "state"):
            assert again[of] == closed[of], (of, again[of], closed[of])
        assert again["voids"]["info"] == closed["voids"]["info"] and not none["voids"]["info"], (again["voids"]["info"], closed["voids"]["info"], none["voids"]["info"])
    # (the colours alone: the map is drawn in them)
    look = app({"select": str(LATE)}, {"set": {"cmap": "viridis", "log": False}}, NOTE)[0]
    again = app({"restore": look["state"]}, NOTE)[0]
    drawn = [{k: d["map"][k] for k in ("cmap", "log", "lo", "hi")} for d in (look, again)]
    assert drawn[0] == drawn[1], drawn


check("closed with a preset on: the next session", t_next_session)


def t_gone():
    """The next session without the output, or without what the preset needs."""
    first = on_at_the_end()
    own, closed = first[0], first[1:]
    for root in (str(TMP / "data" / "Gone-Dark" / "snapdir_000" / "ps_output"), str(BARE)):
        states = [json.loads(json.dumps(d["state"]).replace(str(LATE), root)) for d in closed]
        notes = app(*(s for d in states for s in ({"select": str(BARE)}, {"restore": d}, NOTE)))
        for (_, name), note in zip(PRESETS, notes):
            if note["presets"]["on"]:            # (it can be had there: the density is enough for it)
                assert root == str(BARE) and name in ("tides", "lowest_wall"), (name, root)
                continue
            its = ("root", "field", "component", "axis", "index", "compare", "thickness", "thickness_mpc", "void_sigma")
            same(own, note, but=its if root != str(BARE) else ("root",), of=(root, name))       # (what belongs to the output that is gone)
            nothing_left(note, name)


check("the remembered output or the preset's data are gone", t_gone)


def t_other_view():
    """A part magnified by the user before the preset; the outputs read again, and 'none' chosen from the figure grid."""
    own = [*OWN, {"zoom_view": 2.0}]
    menus = [p for p in PRESETS if p[0] != "grid_preset"]
    after = ({"refresh": True}, {"set": {"view": "grid"}}, NONE, {"set": {"view": "map"}}, NOTE)
    notes = app({"select": str(LATE)}, *own, NOTE, *(s for menu, name in menus for s in ({"set": {menu: name}}, *after)))
    assert notes[0]["line"]["steps"] == ["Whole slice", "×2.0"], notes[0]["line"]["steps"]
    for (_, name), note in zip(menus, notes[1:]):
        same(notes[0], note, but=("grid_rows",), of=name)      # (the panels: filled by opening the grid by hand)
        nothing_left(note, name)


check("the outputs read again, and none from another view", t_other_view)


def t_away():
    """Every output goes while a preset is on and is there again later: none puts all back, and a zoom's is over at once."""
    here = TMP / "away" / "Voids-Dark"
    pairs = [(str(f), str(here / f.relative_to(RUN))) for f in RUN.rglob("*") if f.is_file()]
    for _, to in pairs:
        Path(to).parent.mkdir(parents=True, exist_ok=True)
    for menu, name in PRESETS:
        gone, there = [{"remove": [to for _, to in pairs]}, {"refresh": True}], [{"copy": [list(p) for p in pairs]}, {"refresh": True}]
        first = (*there, {"select": str(here / LATE.relative_to(RUN))}, *OWN, NOTE)
        own, away, again, none = app(*first, {"set": {menu: name}}, *gone, NOTE, *there, NOTE, NONE, NOTE, data=TMP / "away")
        assert away["presets"]["on"] is None and not away["presets"]["waiting"], (name, away["presets"])
        assert again["presets"]["on"] == (None if menu == "zoom_preset" else name), (name, again["presets"]["on"])
        same(own, none, of=name)
        nothing_left(none, name)


check("the outputs gone for a while", t_away)


def t_job():
    """A heavy job starts while a preset waits for the voids or a void table: chosen again after it, it is there."""
    for menu, name in (("map_preset", "void_flow"), ("zoom_preset", "lowest_wall"), ("grid_preset", "one_void_six_fields")):
        meanwhile = [s | {"no_wait": True} for s in ({"set": {menu: name}}, {"memory": "job:grids"}, {"memory": "job_end"}, NOTE)]
        st = [{"select": str(LATE)}, *meanwhile, {"press": menu}, NOTE, NONE, NOTE]
        stopped, again, none = app(*st, LAMINA_CACHE_DIR=TMP / f"cold_{name}")
        assert stopped["presets"]["on"] == name and not stopped["line"]["steps"], (name, stopped["presets"]["on"], stopped["line"]["steps"])
        assert again["presets"]["on"] == name and not again["presets"]["waiting"], name
        assert again["title"].startswith("<b>One void") or again["line"]["steps"] or again["flow"].get("own_frames"), (name, again["title"])
        nothing_left(none, name)


check("a job in the middle, and the same preset chosen again", t_job)


def t_void_chosen():
    """The void chosen under a click before the preset is chosen again after it; one that the preset chose itself goes with it."""
    def chosen(note): return note["voids"]["info"].split("</b>")[0]
    st = [{"select": str(LATE)}, {"set": {"voids": True, "axis": 2}}, {"set": {"index": 4}}]
    tides, flow, wall = {"set": {"map_preset": "tides"}}, {"set": {"map_preset": "void_flow"}}, {"set": {"zoom_preset": "lowest_wall"}}
    drawn = [(s["x"], s["y"]) for s in app(*st, NOTE)[0]["voids"]["overlay"]["shapes"]]
    notes = app(*st, *(s for x, y in drawn for s in ({"click": [x, y]}, NOTE, tides, NOTE, NONE, NOTE)))
    was, on, none = ([chosen(x) for x in notes[k::3]] for k in range(3))
    assert all(was) and none == was == on, (was, on, none)
    x, y = drawn[0]
    notes = app(*st, {"click": [x, y]}, NOTE, tides, wall, NOTE, NONE, NOTE)
    assert [chosen(x) for x in notes] == [was[0]] * 3, [chosen(x) for x in notes]
    was, on, wall_on, none = (chosen(x) for x in app(*st, NOTE, flow, VOID, NOTE, wall, NOTE, NONE, NOTE))
    assert not was and on and wall_on == on and not none, (was, on, wall_on, none)
    # (another of its menu, which the Sizes leave out: none has the one before)
    few = [{"select": str(LATE)}, {"set": {"voids": True, "axis": 2}}, {"set": {"void_rmin": 7.0}}, {"set": {"index": 19}}]
    x, y = [(s["x"], s["y"]) for s in app(*few, NOTE)[0]["voids"]["overlay"]["shapes"]][0]
    was, on, none = (chosen(x) for x in app(*few, {"click": [x, y]}, NOTE, flow, {"set": {"map_void": 4}}, NOTE, NONE, NOTE))
    assert was and on and on != was and none == was, (was, on, none)


check("the void chosen before a preset", t_void_chosen)


def t_void_menu():
    """Flow out of voids: the menu to one void, to another, to the whole slice, to another output; 'none' after each: as before. What is
    set by hand on the way stays."""
    late, early = ({"select": str(r)} for r in (LATE, EARLY))
    on, two, whole = {"set": {"map_preset": "void_flow"}}, {"set": {"map_void": 2}}, {"set": {"map_void": 0}}
    clicked = [{"set": {"voids": True, "axis": 2}}, {"set": {"index": 36}}, {"click": [40, 25]}]
    ways = {"one": [on, VOID], "another": [on, VOID, two], "the whole slice again": [on, VOID, whole], "after another output": [on, VOID, early, late],
            "there": [on, early, VOID, whole, late], "another axis": [on, VOID, {"set": {"axis": 0}}, two, {"set": {"axis": 1}}],
            "and other presets": [on, VOID, {"set": {"map_preset": "tides"}}, {"set": {"zoom_preset": "lowest_wall"}}, on, whole]}
    for of, own in (*WAYS.items(), ("a void clicked", clicked)):
        was, *notes = app(late, *own, NOTE, *(s for way in ways.values() for s in (*way, NOTE, NONE, NOTE)))
        for k, way in enumerate(ways):
            there, none = notes[2 * k], notes[2 * k + 1]
            assert there["presets"]["on"] == "void_flow" and there["presets"].get("void") and not none["presets"].get("void"), (of, way, there["presets"])
            assert there["flow"]["own_frames"] == (there["presets"]["void"]["now"] == "Whole slice") == (not there["flow"].get("motion")), (of, way, there["flow"])
            same(was, none, of=(of, way))
            assert was["voids"]["info"] == none["voids"]["info"], (of, way, was["voids"]["info"], none["voids"]["info"])
            nothing_left(none, (of, way))
    # (the slice moved and the colours chosen by hand while it is on: these stay)
    note = app(late, *OWN, on, VOID, {"set": {"cmap": "magma"}}, whole, {"set": {"index": 21}}, NONE, NOTE)[0]
    assert (note["map"]["cmap"], note["map"]["index"]) == ("magma", 21), (note["map"]["cmap"], note["map"]["index"])


check("the Void menu of a preset", t_void_menu)


def t_void_and_sizes():
    """Flow out of voids where the Sizes leave none: the slice's voids are there. A void of its menu stays whatever they are set to, is
    found again at another smoothing and in the session after one that kept its place alone. 'none': the person's own Sizes."""
    on, sizes = {"set": {"map_preset": "void_flow"}}, {"set": {"void_rmax": 0.5, "void_depth": 3.0}}
    rings = lambda x: len((x["voids"]["overlay"] or {}).get("shapes", []))      # noqa: E731
    was, all_, none = app({"select": str(LATE)}, {"set": {"voids": True, "axis": 2}}, {"set": {"index": 19}}, sizes, NOTE, on, NOTE, NONE, NOTE)
    assert rings(was) == 0 and rings(all_) > 0 and all_["flow"]["own_frames"], (rings(was), rings(all_))
    same(was, none)
    one, small, other = app({"select": str(LATE)}, on, VOID, NOTE, {"set": {"void_rmin": 25.0}}, NOTE, {"set": {"void_sigma": 5.0}}, NOTE)
    now = lambda x: x["presets"]["void"]["now"]      # noqa: E731
    assert now(one) == now(small) != "Whole slice" and small["flow"]["motion"] == one["flow"]["motion"] and small["voids"]["info"] == one["voids"]["info"], small["voids"]
    assert now(other).startswith("void ") and other["flow"]["motion"] != one["flow"]["motion"], other["presets"]
    kept = json.loads(json.dumps(one["state"]))
    assert kept["preset"]["set"]["void"].pop("box") == BOX, kept["preset"]
    again, = app({"restore": kept}, NOTE)
    assert now(again) == now(one) and again["flow"]["motion"] == one["flow"]["motion"], again["presets"]


check("Flow out of voids and the Sizes, another smoothing, an older session", t_void_and_sizes)


def t_while_listed():
    """The next session of a window closed with a page of the figure grid on, where a disk keeps the list of outputs waiting: the
    output remembered is shown, the preset waits for the others. A preset chosen meanwhile and 'none': as before the first one.
    What it needs is not there when the list is: the settings as before it, but for the slice moved meanwhile."""
    own, on = app({"select": str(LATE)}, *OWN, NOTE, {"set": {"grid_preset": "void_through_time"}}, NOTE)
    disk, slow, new = SlowDisk(TMP / "slow", TMP / "sleeping", longest=60), TMP / "sleeping" / "Other-Dark", TMP / "new"
    slow.mkdir(parents=True)
    alone = TMP / "alone" / "Voids-Dark" / LATE.parent.name
    alone.mkdir(parents=True)
    for f in LATE.parent.iterdir():
        (alone / f.name).write_bytes(f.read_bytes())
    app({"select": str(alone / LATE.name)}, NOTE, data=TMP / "alone")                      # (its headers are known)

    def session(data, state, *meanwhile):
        ini, f = TMP / "kept.ini", TMP / "steps.json"
        for wait in (3000, 8000, 20000):         # (a busy computer: once more, with more time)
            ini.write_text("[General]\nexplore=" + json.dumps(json.dumps(state)) + "\nsetup_done=true\n")
            disk.reset()
            new.write_text("")                   # (a folder changed since the start: it is read again)
            start = {"job_tabs": [{"rename": [str(new), str(slow / "new")]}, disk.sleep()]}
            now = [s | {"no_wait": True} for s in ({"window": [1400, 900]}, start, {"tab": 5}, {"sleep": wait}, {"dump": True}, *meanwhile,
                                                   {"sleep": 500}, NOTE, {"job_tabs": [disk.wake()]})]
            f.write_text(json.dumps({"steps": [*now, NOTE, NONE, NOTE]}))
            p = subprocess.run([str(APP), "--settings", str(ini), "--root", str(data), "--dir", str(slow), "--explore-steps", str(f)],
                               capture_output=True, text=True, timeout=600, env=disk.env(plain_env(TMP, LAMINA_ANALYSIS_CACHE=TMP / "cache")))
            assert p.returncode == 0, p.stderr[-2000:]
            first, then, listed, none = [x for x in json.loads(p.stdout[p.stdout.index("["):]) if "presets" in x]
            if first["outputs"]:
                break
        assert first["presets"]["on"] is None and first["outputs"] in (1, 2), (first["presets"]["on"], first["outputs"])
        return then, listed, none

    then, listed, none = session(TMP / "data", on["state"], {"set": {"map_preset": "density_streams"}})
    assert then["presets"]["on"] == listed["presets"]["on"] == "density_streams", (then["presets"]["on"], listed["presets"]["on"])
    same(own, none, of="another one meanwhile")
    nothing_left(none)
    _, listed, none = session(TMP / "data", on["state"])
    assert listed["presets"]["on"] == "void_through_time", listed["presets"]["on"]
    same(own, none, of="it is there when they are listed")
    nothing_left(none)
    # (closed before they are listed: what was changed until then is the user's in the session after)
    closed = session(TMP / "data", on["state"], {"set": {"smooth": 4.0}})[0]
    note = app({"select": str(EARLY)}, {"select": str(LATE)}, {"restore": closed["state"]}, NONE, NOTE)[0]
    assert note["state"]["smooth"] == 4.0, note["state"]["smooth"]
    same(own, note, but=("smooth",), of="closed while it waits")
    there = json.loads(json.dumps(on["state"]).replace(str(RUN), str(alone.parent)))
    _, listed, none = session(TMP / "alone", there, {"set": {"index": 21}})
    for note in (listed, none):
        assert note["state"]["index"] == 21, note["state"]["index"]
        same(own, note, but=("root", "index"), of="without the other snapshot")
        nothing_left(note)


check("the remembered preset waits for the list of outputs", t_while_listed)
sys.exit(summary())
