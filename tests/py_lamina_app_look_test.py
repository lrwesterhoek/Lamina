"""The look of the app, measured: where every control of the tabs, pages and windows stands (LAMINA_PLACES, src/app/drive/places.cc).
  * one height for every button, menu, field and number, on every tab and in every window;
  * the controls of a row beside each other: the middles in line, one gap;
  * every form's labels in one column and its fields in the next, at the same place on every tab, a label beside its field's middle;
  * the titled boxes of a page as wide as each other; nothing cut off, nothing past an edge;
  * the windows of the simulations no higher than what is in them; which button of a window is blue, and its buttons at one place;
  * a label greyed where none of its controls can be used; the rows of every table and list as high as each other;
  * one kind of letters in all of them.
Not measured: the critical points' Distributions; and that macOS's smaller letters for some controls are evened out
(AppStyle::put_on), as Qt's offscreen screen has one kind of letters of 9 points for all.
Usage:  python3 tests/py_lamina_app_look_test.py   (exit 0 = pass; needs ./lamina, ./lamina-app, h5py)"""
import json
import os
import subprocess
import sys
from pathlib import Path

from _app_golden import plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_look_", paths=("tests",)))
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
ROOT, OUT = TMP / "data", TMP / "seen"
SIM = ROOT / "TNG50" / "TNG50-3-Dark"
CONTROLS = {"push", "tool", "combo", "spin", "edit"}
BESIDE = 8                          # sizes::kBeside of src/app/app_style.h

try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)


def data_root():
    rng = np.random.default_rng(1)
    for n, z in ((33, 2.0), (67, 0.5), (99, 0.0)):
        d = SIM / f"snapdir_{n:03d}"
        d.mkdir(parents=True, exist_ok=True)
        with h5py.File(d / f"combined_{n:03d}.hdf5", "w") as f:
            f.create_group("Header").attrs.update(BoxSize=51700.0, Redshift=z, Time=1 / (1 + z), HubbleParam=0.6774, Omega0=0.3089,
                                                  OmegaLambda=0.6911, NumPart_Total=[0, 540**3, 0, 0, 0, 0])
        if n != 33:
            for name, parts in (("a_den", 1), ("a_vel", 3), ("a_streams", 1)):
                (d / f"ps_output.{name}").write_bytes(rng.random(16**3 * parts, "f4").tobytes())
            (d / "ps_output.runlog").write_text(f"RUNNING: ./PS-DTFE {d}/combined_{n:03d}.hdf5 {d}/ps_output --grid 16\n"
                                                "  run mode : balanced\n  total wall time: 3s\n")
    return str(ROOT)


def app(name, *args):
    p = subprocess.run([str(APP), *args], capture_output=True, text=True, timeout=300,
                       env=plain_env(TMP, LAMINA_REPO=REPO, LAMINA_PLACES=1, PYTHON=sys.executable))
    assert p.returncode == 0, (name, p.stderr[-800:])


def given(name, what):
    f = TMP / f"{name}.json"
    f.write_text(json.dumps(what))
    return str(f)


SEEN = {}


def seen():
    """{name: the places of a picture} of the tabs, pages and windows, once."""
    if SEEN:
        return SEEN
    if not APP.is_file():
        raise Skip(f"{APP} is not built")
    OUT.mkdir(exist_ok=True)
    root, shot = data_root(), lambda name: {"grab": str(OUT / f"{name}.png")}
    pages = ("Display", "Overlays", "Compare", "Zoom", "3D")
    st = [{"window": [1500, 940]}]
    for t, name in enumerate(("Data", "Grids", "Own file", "Plots")):
        st += [{"tab": t}, shot(name)]
    for r in ("Queue", "Figures", "Runs", "Running now"):
        st += [{"tab": 1}, {"results": r}, shot(f"Grids beside {r}")]
    st.append({"tab": 4})
    for p in pages:
        st += [{"subtab": p}, shot(f"Explore {p}")]
    st += [{"open_groups": True}, {"window": [1500, 2000]}]
    for t, name in enumerate(("Data", "Grids", "Own file", "Plots")):
        st += [{"tab": t}, shot(f"{name}, all open")]
    sets = [s["key"] for s in json.loads((REPO / "src" / "analysis" / "jobs" / "figure_sets.json").read_text("utf-8"))["sets"] if not s.get("old")]
    for key in sets:
        st += [{"figure_set": key}, shot(f"Plots, {key}")]
    st += [{"figure_set": ["fields", "voidprof", "voidpop", "pk", "voidhalos"]}, shot("Plots, five ticked")]      # (every shared option)
    st.append({"tab": 4})
    for p in pages:
        st += [{"subtab": p}, shot(f"Explore {p}, all open")]
    st += [{"save_dialog": {**shot("Save options"), "accept": False}}, {"runs": shot("All runs")}]
    st += [{"results": "Runs", "row": 0, "button": b, "dialog": str(OUT / f"{b[:-1]}.png")} for b in ("Make missing files…", "Move to Trash…")]
    st += [{"add_preset": {"menu": "map", "id": "x", "name": "Classes", "needs": ["nexus_class", "potential"]}}, {"dump": True},
           {"missing": "map", "dialog": str(OUT / "Missing for presets.png")}]
    st += [{"item": i, "picture": str(OUT / f"{i}.png")} for i in ("Lamina help", "About Lamina")]
    app("tabs", "--root", root, "--explore-steps", given("tabs", {"steps": st}))
    app("settings", "--dump-setup", given("settings", {"first": False, "data_root": root, "pages": [0, 1, 2], "grab": str(OUT / "Settings")}))
    app("first", "--dump-setup", given("first", {"data_root": root, "pages": [0, 1, 2, 3], "grab": str(OUT / "First start")}))
    for make in ("twin", "gpc", "set"):
        app(make, "--dump-twin", given(make, {"data_root": root, "make": make, **shot(f"New simulation, {make}")}))
    app("zoom", "--dump-twin", given("zoom", {"zoom": {"data_root": root, **shot("Zoom in on a cluster")}}))
    app("quijote", "--dump-quijote", given("quijote", {"data_root": root, **shot("Quijote box")}))
    app("export", "--dump-tabs", given("export", {"jobs": {"spec": {"data_root": root, "sim": "TNG50-3-Dark", "snapshots": [99]}},
                                                  "export": {"tab": 1, "settings": str(TMP / "export.ini"), **shot("Export commands")}}))
    SEEN.update({f.stem: json.loads(f.read_text("utf-8")) for f in sorted(OUT.glob("*.json"))})
    assert len(SEEN) == 4 + 4 + 5 + 4 + len(sets) + 1 + 5 + 2 + 2 + 1 + 2 + 3 + 4 + 3 + 2 + 1, sorted(SEEN)
    return SEEN


def controls(place):
    return [c for c in place["controls"] if c["kind"] in CONTROLS]


def right(c):
    return c["at"][0] + c["at"][2]


def is_window(name):
    return not name.startswith(("Data", "Grids", "Own", "Plots", "Explore"))


def t_heights():
    heights, letters, n = {}, {}, 0
    for name, place in seen().items():
        for c in controls(place):
            heights.setdefault(c["at"][3], []).append((name, c["kind"], c["text"], c["at"]))
            n += 1
        for c in place["controls"]:                              # (a text to copy can be typewriting, or smaller)
            if c["kind"] != "text":
                letters.setdefault(c["font"], []).append((name, c["kind"], c["text"]))
    assert len(heights) == 1, {h: (len(v), v[:3]) for h, v in heights.items()}
    assert len(letters) == 1, {h: (len(v), v[:3]) for h, v in letters.items()}
    return f"{n} controls in {len(SEEN)} pictures, each {next(iter(heights))} px high"


def t_rows():
    n = 0
    view = {"Map", "Nested zoom", "Figure grid", "3D"}          # (the buttons of one choice over the picture are joined)
    for name, place in seen().items():
        row = controls(place) + [c for c in place["controls"] if c["kind"] in ("check", "radio")]
        for a in row:
            top, low = a["at"][1], a["at"][1] + a["at"][3]
            beside = [b for b in row if b is not a and b["in"] == a["in"] and b["at"][0] >= a["at"][0] and b["at"][0] - right(a) < 40
                      and min(low, b["at"][1] + b["at"][3]) > max(top, b["at"][1])]
            if not beside:
                continue
            b = min(beside, key=lambda c: c["at"][0])
            if any(c["kind"] == "label" and right(a) <= c["at"][0] < b["at"][0] and top < c["mid"] < low for c in place["controls"]):
                continue
            n += 1
            assert b["mid"] == a["mid"], (name, a, b)
            # (a longer gap parts two kinds of them; a window's Close stands at its right edge)
            gap = b["at"][0] - right(a)
            assert gap in (BESIDE, 2 * BESIDE) or (gap == 0 and {a["text"], b["text"]} <= view) or b["text"] == "Close", (name, gap, a, b)
    assert n > 200, n
    return f"{n} pairs of neighbours"


def t_forms():
    fields, labels, n = {}, {}, 0
    for name, place in seen().items():
        window, own = is_window(name), {}
        for form in place["forms"]:
            depth = len(form["in"])
            if form["label"] is not None and name != "Save options":
                (own if window else labels).setdefault(depth, {}).setdefault(form["label"], []).append((name, form["in"]))
            for r in form["rows"]:
                if r["under"]:
                    continue
                n += 1
                assert abs(r["label"] - r["field"]) <= 1, (name, form["in"], r)      # (a list's first line can be a pixel lower)
                assert r["x"] == form["field"], (name, form["in"], r["text"], r["x"], form["field"])
            # a tick that is no row's label; not the Settings' last one, which is in no form, nor those of the options for a saved
            # figure that say what is drawn: they are what their boxes are about
            texts, starts = {r["text"] for r in form["rows"]}, sorted((r["label"], r["under"]) for r in form["rows"])
            for c in place["controls"]:
                if c["kind"] == "check" and c["in"] == form["in"] and form["field"] and c["text"] not in texts and "ings-" not in name:
                    under = [u for at, u in starts if at < c["mid"]][-1:]         # (... of a row whose controls stand under its label)
                    assert c["at"][0] >= form["field"] or under == [True] or {"Axes", "Colour bar and overlays"} & set(c["in"]), (name, c)
            if not window and form["field"] is not None:
                fields.setdefault(form["field"], []).append((name, form["in"]))
        if window and name != "Save options":
            assert len({f["field"] for f in place["forms"]}) <= 1, (name, [(f["in"], f["field"]) for f in place["forms"]])
        assert all(len(x) == 1 for x in own.values()), (name, own)
    assert len(fields) == 1, {x: v[:3] for x, v in fields.items()}
    assert labels and all(len(x) == 1 for x in labels.values()), {d: {x: v[:3] for x, v in at.items()} for d, at in labels.items()}
    assert n > 200, n
    return f"{n} rows, the fields of every tab {next(iter(fields))} px from the left"


def t_boxes():
    n = 0
    for name, place in seen().items():
        ends = {}
        for c in place["controls"]:
            if c["kind"] == "group":
                ends.setdefault((c["in"][0] if c["in"] else "", len(c["in"])), {}).setdefault((c["at"][0], right(c)), []).append(c["text"])
                n += 1
        for at in ends.values():         # (Save options: two columns of boxes)
            assert len(at) == (2 if name == "Save options" else 1), (name, at)
    assert n > 90, n
    return f"{n} boxes"


def t_whole():
    for name, place in seen().items():
        for c in place["controls"]:
            assert not c.get("cut"), (name, c)
            assert c["at"][0] >= 0 and right(c) <= place["size"][0], (name, place["size"], c)
            # (the pages of the tabs scroll)
            assert not is_window(name) or (c["at"][1] >= 0 and c["at"][1] + c["at"][3] <= place["size"][1]), (name, place["size"], c)


def t_grey():
    n = 0
    for name, place in seen().items():
        for form in place["forms"]:
            for r in form["rows"]:
                if "off" in r:
                    n += r["off"][1]
                    assert r["off"][0] == r["off"][1], (name, form["in"], r)
    assert n > 4, n
    return f"{n} rows that can't be used now"


def t_tables():
    rows, menus = {}, []
    for name, place in seen().items():
        for c in place["controls"]:
            table = c.get("table", {})
            assert not table.get("striped"), (name, c)
            if table.get("menus"):                               # (the figure grid's panels)
                menus.append(name)
            elif row := table.get("row") or c.get("row"):
                rows.setdefault(row, []).append((name, c["kind"], c.get("id")))
    assert len(rows) == 1 and len(next(iter(rows.values()))) > 30, {r: (len(v), v[:3]) for r, v in rows.items()}
    assert menus and all(n.startswith("Explore Compare") for n in menus), menus
    return f"each row {next(iter(rows))} px high"


def t_main():
    """What a window is for is its one blue button, the one that Return presses; in a question about files that is Cancel."""
    blue = {name: [c["text"] for c in place["controls"] if c.get("main")] for name, place in seen().items() if is_window(name)}
    assert all(len(b) <= 1 for b in blue.values()), blue
    want = {"Move to Trash": "Cancel", "Save options": "Save…", "Export commands": "Save", "Make missing files": "Add to queue", "Missing for presets": "Make"}
    want.update({n: "Run" for n in blue if n.startswith(("New simulation", "Zoom in", "Quijote"))})
    assert len(want) == 10 and all(blue[n] == [b] for n, b in want.items()), blue
    return str(blue)


def t_buttons():
    near = {}
    for name in [n for n in seen() if is_window(n) and n != "All runs"]:
        push = [c for c in SEEN[name]["controls"] if c["kind"] == "push"]
        top = max(c["at"][1] for c in push)
        row = [c for c in push if c["at"][1] == top]
        above = max(c["at"][1] + c["at"][3] for c in SEEN[name]["controls"] if c["at"][1] + c["at"][3] <= top)
        width, height = SEEN[name]["size"]
        assert (width - max(map(right, row)), height - top - row[0]["at"][3]) == (14, 14), name           # (sizes::kWindow)
        near[name] = top - above
    least = min(near.values())
    assert least == 12 and all(d == least for n, d in near.items() if not n.startswith("First")), near    # (sizes::kBetween)


def t_room():
    most = {}
    for name in [n for n in seen() if n.startswith(("New simulation", "Zoom in", "Quijote"))]:
        spans = sorted((c["at"][1], c["at"][1] + c["at"][3]) for c in SEEN[name]["controls"] if c["kind"] != "group")
        end, empty = 0, 0
        for top, bottom in spans:
            empty, end = max(empty, top - end), max(end, bottom)
        most[name] = max(empty, SEEN[name]["size"][1] - end)
        buttons = max(top for top, _ in spans)
        above = buttons - max(bottom for _, bottom in spans if bottom <= buttons)
        assert above < 24, f"{name}: {above} px empty above the buttons"
    assert len(most) == 5 and max(most.values()) < 60, most
    return f"at most {max(most.values())} px empty in one place"


check("every button, menu, field and number has one height and one size of letters", t_heights, required=True)
check("the controls of a row: in line, with one gap", t_rows, required=True)
check("one column of labels and one of fields on every tab, a label in line with its field", t_forms, required=True)
check("the boxes of a page start and end at the same place", t_boxes, required=True)
check("nothing cut off, nothing past the window's edge", t_whole, required=True)
check("a window's buttons at one distance from what is above them and from its edges", t_buttons, required=True)
check("a label is greyed where none of its controls can be used, and only there", t_grey, required=True)
check("the rows of every table and list as high as each other", t_tables, required=True)
check("one blue button in a window at most, the right one", t_main, required=True)
check("no large empty room in the windows of the simulations", t_room, required=True)
sys.exit(summary())
