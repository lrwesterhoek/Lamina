"""The launcher's run tabs in C++ (src/analysis/launcher_text.cc; the Qt app's tabs, src/app/job_tabs*.cc) against
the launcher's Python (tests/reference/gui/presets.py, app_tabs.py, app_specs.py, app.py's refresh), which the Qt app replaces.
  * words: textwrap's wrapping of thousands of random texts (hyphenated words, dashes, tabs, long words, Unicode), the
    programs' help parsed, made plain, cut to a first sentence and shortened, every option's tooltip from the built
    programs, the tooltip line counts, and the presets applied to random jobs;
  * the tabs: the Qt app's five run tabs and the shared data panel against the PySide6 launcher's, widget by widget in
    layout order (kind, text, tooltip, What's This, value, items, enabled, hidden), for fresh windows and random jobs
    loaded into both, and the jobs read back from the widgets.
Usage:  python3 tests/py_lamina_tabs_test.py      (exit 0 = pass; needs ./lamina, the tab part needs ./lamina-app)"""
import json
import os
import random
import subprocess
import textwrap
from pathlib import Path

from _harness import REPO, Skip, check, hide_dtfe_runs, setup, summary

TMP = Path(setup("lamina_tabs_", paths=("python", "tests/reference/gui", "tests"), mpl_agg=True))
hide_dtfe_runs(TMP)                      # a run of the machine's own is not part of these checks
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
os.environ.pop("LAMINA_DATA_ROOT", None)

import presets as P  # noqa: E402
import runspec as rs  # noqa: E402
import _reference_patches  # noqa: E402

_reference_patches.apply(TMP)

WORDS = ["word", "a", "the", "well-known", "x-y", "co-op", "a-b-c", "--flag", "--", "---", "foo--bar", "e.g.", "i.e.",
         "ρ/ρ̄", "σ", "4096³", "—", "–", "…", "·", "naïve", "Ångström", "μ", "x_y", "-", "--x", "a-", "-a", "ab-cd-ef",
         "abc--def", "(=8)", "'quoted'", "\"q\"", "1-2", "a1-b2", "ab-1", "Δ-x", "self-consistent-field",
         "supercalifragilisticexpialidocious-and-more-hyphens", "x" * 40, "-" * 12, "Mpc/h", "1e-5", "[a-b]",
         "ends.", "Next", "(Bracket", "approx.", "vs.", "etc.", "cf.", "stop!", "why?", "co-", "-op"]
SPACES = [" ", " ", " ", "  ", "\t", "\n", " \n ", "\x0b", "\xa0", "\r\n"]


def random_text(rng, n=None):
    n = n if n is not None else rng.randint(0, 30)
    out = []
    for i in range(n):
        if i:
            out.append(rng.choice(SPACES))
        out.append(rng.choice(WORDS))
    if rng.random() < 0.2:
        out.insert(0, rng.choice(SPACES))
    if rng.random() < 0.2:
        out.append(rng.choice(SPACES))
    return "".join(out)


def lamina_texts(req):
    pr = subprocess.run([str(LAMINA), "job", "texts"], input=json.dumps(req), capture_output=True, text=True,
                        timeout=300, env={**os.environ, "LAMINA_REPO": str(REPO)})
    assert pr.returncode == 0, pr.stderr[-500:]
    return json.loads(pr.stdout)


def help_texts():
    """The built programs' own help (the tooltips' source), and nonsense variants of its lines."""
    out = []
    for b in ("PS-DTFE", "DTFE", "PS-DTFE-2d", "DTFE-2d"):
        exe = REPO / b
        if exe.is_file():
            out.append(subprocess.run([str(exe), "--full-help"], capture_output=True, text=True, timeout=20,
                                      cwd=str(REPO)).stdout)
    return out


def t_words():
    rng = random.Random(5)
    texts = [random_text(rng) for _ in range(3000)]
    wrap = [[t, rng.choice([1, 2, 3, 5, 8, 12, 20, 40, 88, 90]), rng.random() < 0.6] for t in texts]
    helps = help_texts()
    assert helps, "no program built to read the help of"
    descs = sorted({d for h in helps for d in P.parse_help(h).values()})
    mutated = []
    lines = [ln for h in helps for ln in h.splitlines()]
    for _ in range(400):
        chunk = lines[rng.randrange(len(lines)):][:rng.randint(1, 12)]
        chunk = [ln if rng.random() < 0.8 else ln.replace("  ", " ", 1) if rng.random() < 0.5 else ln.replace(" arg", " arg (=1", 1)
                 for ln in chunk]
        mutated.append("\n".join(chunk))
    sentences = descs + texts[:800] + [P.plain_help(d) for d in descs]
    req = {"wrap": wrap,
           "shorten": [[t, rng.choice([20, 40, 88, 90]), rng.choice([1, 2, 3])] for t in sentences],
           "first_sentence": sentences, "plain_help": descs + texts[:500], "parse_help": helps + mutated,
           "tip_lines": texts[:1000] + descs,
           "tooltip": [[k, b] for k in list(P.OPTION_TEXT) + ["no_such_key"] for b in ("PS-DTFE", "DTFE", "nope")]}
    got = lamina_texts(req)
    bad = []
    for (t, w, h), g in zip(wrap, got["wrap"]):
        want = textwrap.wrap(t, w, break_on_hyphens=h)
        if g != want:
            bad.append(("wrap", t, w, h, g, want))
    for (t, w, n), g in zip(req["shorten"], got["shorten"]):
        if g != P.shorten(t, w, n):
            bad.append(("shorten", t, w, n, g, P.shorten(t, w, n)))
    for t, g in zip(sentences, got["first_sentence"]):
        if g != P.first_sentence(t):
            bad.append(("first_sentence", t, g, P.first_sentence(t)))
    for t, g in zip(req["plain_help"], got["plain_help"]):
        if g != P.plain_help(t):
            bad.append(("plain_help", t, g, P.plain_help(t)))
    for t, g in zip(req["parse_help"], got["parse_help"]):
        if g != P.parse_help(t):
            want = P.parse_help(t)
            bad.append(("parse_help", t[:300], {k: (g.get(k), want.get(k)) for k in set(g) | set(want)
                                                if g.get(k) != want.get(k)}))
    import app_widgets as AW
    for t, g in zip(req["tip_lines"], got["tip_lines"]):
        if g != AW.tip_lines(t):
            bad.append(("tip_lines", t, g, AW.tip_lines(t)))
    for (k, b), g in zip(req["tooltip"], got["tooltip"]):
        want = [P.tooltip(k, b), P.short_tooltip(k, b)]
        if g != want:
            bad.append(("tooltip", k, b, g, want))
    assert not bad, f"{len(bad)} differ, e.g. {bad[:3]!r}"
    print(f"        {len(wrap)} wrapped, {len(helps)} help texts + {len(mutated)} variants parsed, {len(descs)} option "
          f"descriptions, {len(req['tooltip'])} tooltips")


def t_presets():
    rng = random.Random(9)
    planes_dir = TMP / "planes"
    planes_dir.mkdir(exist_ok=True)
    planes = []
    for i, size in enumerate([24, 240, 48, 240]):
        p = planes_dir / f"pointeval_plane_{i}.bin"
        p.write_bytes(b"\0" * size)
        planes.append(str(p))
    cases = []
    for i in range(300):
        spec = rs.RunSpec(grid=rng.choice([128, 512, 1024]), quality=rng.choice(["exact", "fast"]),
                          fields=rng.sample([f for f, _ in rs.PS_FIELDS], rng.randint(0, 4)),
                          caustics=rng.random() < 0.5, slice_plane=rng.choice(["", planes[1]]))
        d = spec.to_dict() if rng.random() < 0.7 else rs.CustomSpec(grid=rng.choice([64, 128])).to_dict()
        name = rng.choice(list(P.BUILTIN_PRESETS) + ["mine"])
        settings = (P.BUILTIN_PRESETS[name][1] if name != "mine" else
                    {"grid": rng.choice([128, 128.0, 256]), "quality": "fast", "run_mode": "gentle", "bogus": 1,
                     "caustics": rng.choice([0, 1, False]), "fields": ["density_a"], "estimator": "dtfe"})
        cases.append({"spec": d, "settings": dict(settings), "planes": rng.choice([[], planes, planes[:1]])})
    got = lamina_texts({"presets": cases})["presets"]
    bad = []
    for c, g in zip(cases, got):
        is_run = "estimator" in c["spec"] and "sim" in c["spec"]
        spec = (rs.RunSpec if is_run else rs.CustomSpec).from_dict(json.loads(json.dumps(c["spec"])))
        before = spec.to_dict()
        changed = P.apply_preset(spec, c["settings"], c["planes"])
        want = {"changed": changed, "capture": P.capture((rs.RunSpec if is_run else rs.CustomSpec).from_dict(
                    json.loads(json.dumps(c["spec"])))), "names": P.preset_names(c["settings"])}
        after = spec.to_dict()
        gspec = g["spec"]
        diff = {k: (gspec.get(k), after.get(k)) for k in set(after) | set(gspec) if gspec.get(k) != after.get(k)
                and before.get(k) == c["spec"].get(k)}
        if {k: g[k] for k in want} != want or diff:
            bad.append((c["settings"], {k: (g[k], want[k]) for k in want if g[k] != want[k]}, diff))
    assert not bad, f"{len(bad)} differ: {bad[:2]!r}"


# ---------------------------------------------------------------------------------------------------- the tabs
def _variant(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def _color(v):
    if v is None:
        return None
    return (v.color() if hasattr(v, "color") else v).name()


def dump_layout(lay):
    from PySide6.QtWidgets import QFormLayout, QGridLayout
    out = []

    def item(it):
        if it is None:
            return None
        if it.widget() is not None:
            return dump_widget(it.widget())
        if it.layout() is not None:
            return {"layout": dump_layout(it.layout())}
        return None
    if isinstance(lay, QFormLayout):
        for r in range(lay.rowCount()):
            row = {}
            for key, role in (("label", QFormLayout.ItemRole.LabelRole), ("field", QFormLayout.ItemRole.FieldRole),
                              ("span", QFormLayout.ItemRole.SpanningRole)):
                it = lay.itemAt(r, role)
                if it is not None:
                    row[key] = item(it)
            row["visible"] = lay.isRowVisible(r)
            out.append(row)
        return out
    if isinstance(lay, QGridLayout):
        cells = []
        for i in range(lay.count()):
            r, c, _rs, _cs = lay.getItemPosition(i)
            cells.append((r, c, i))
        for r, c, i in sorted(cells):
            v = item(lay.itemAt(i))
            if v is not None:
                out.append({"at": [r, c], "item": v})
        return out
    for i in range(lay.count()):
        v = item(lay.itemAt(i))
        if v is not None:
            out.append(v)
    return out


def dump_widget(w):
    """A widget tree in layout order, as src/app/widget_dump.cc writes it."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (QAbstractButton, QCheckBox, QComboBox, QDoubleSpinBox, QGroupBox, QLabel,
                                   QLineEdit, QListWidget, QPlainTextEdit, QRadioButton, QScrollArea, QSizePolicy,
                                   QSpinBox, QStackedWidget, QTabBar, QTableWidget, QTabWidget, QToolButton)
    o = {"hidden": w.isHidden(), "enabled": w.isEnabled(), "tip": w.toolTip(), "whats": w.whatsThis()}
    if w.styleSheet():
        o["style"] = w.styleSheet()
    if isinstance(w, QScrollArea):
        o["kind"] = "scroll"
        if w.widget() is not None:
            o["inner"] = dump_widget(w.widget())
        return o
    if isinstance(w, QGroupBox):
        o["kind"] = "group"
        o["title"] = w.title()
        if w.isCheckable():
            o["checked"] = w.isChecked()
    elif isinstance(w, QAbstractButton):
        o["kind"] = ("radio" if isinstance(w, QRadioButton) else "check" if isinstance(w, QCheckBox)
                     else "tool" if isinstance(w, QToolButton) else "button")
        o["text"] = w.text()
        if w.isCheckable():
            o["checked"] = w.isChecked()
        if isinstance(w, QToolButton) and w.arrowType() != Qt.NoArrow:
            o["arrow"] = int(w.arrowType().value)
        return o
    elif isinstance(w, QLabel):
        o["kind"] = "label"
        if w.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored:
            o["text"] = w.text()
        o["wrap"] = w.wordWrap()
        return o
    elif isinstance(w, QLineEdit):
        o.update(kind="edit", text=w.text(), placeholder=w.placeholderText())
        return o
    elif isinstance(w, QComboBox):
        o.update(kind="combo", items=[[w.itemText(i), _variant(w.itemData(i)), w.itemData(i, Qt.ToolTipRole) or ""]
                                      for i in range(w.count())],
                 current=w.currentIndex(), editable=w.isEditable(), text=w.currentText())
        return o
    elif isinstance(w, QDoubleSpinBox):
        o.update(kind="double", value=w.value(), range=[w.minimum(), w.maximum(), w.decimals(), w.singleStep()],
                 suffix=w.suffix(), special=w.specialValueText())
        return o
    elif isinstance(w, QSpinBox):
        o.update(kind="int", value=w.value(), range=[w.minimum(), w.maximum(), w.singleStep()], suffix=w.suffix(),
                 special=w.specialValueText())
        return o
    elif isinstance(w, QListWidget):
        items = []
        for i in range(w.count()):
            it = w.item(i)
            io = {"text": it.text(), "data": _variant(it.data(Qt.UserRole)), "color": _color(it.data(Qt.ForegroundRole))}
            if it.flags() & Qt.ItemIsUserCheckable:
                io["check"] = int(it.checkState().value)
            if it.toolTip():
                io["tip"] = it.toolTip()
            items.append(io)
        o.update(kind="list", items=items, current=w.currentRow())
        return o
    elif isinstance(w, QTableWidget):
        head = [w.horizontalHeaderItem(c).text() if w.horizontalHeaderItem(c) else "" for c in range(w.columnCount())]
        rows = []
        for r in range(w.rowCount()):
            row = []
            for c in range(w.columnCount()):
                it = w.item(r, c)
                if it is None:
                    row.append(None)
                    continue
                io = {"text": it.text(), "color": _color(it.data(Qt.ForegroundRole))}
                if it.flags() & Qt.ItemIsUserCheckable:
                    io["check"] = int(it.checkState().value)
                if it.data(Qt.UserRole) is not None:
                    io["data"] = _variant(it.data(Qt.UserRole))
                row.append(io)
            rows.append(row)
        o.update(kind="table", head=head, rows=rows)
        return o
    elif isinstance(w, QPlainTextEdit):
        o.update(kind="text", text=w.toPlainText())
        return o
    elif isinstance(w, QStackedWidget):
        o.update(kind="stack", current=w.currentIndex(), pages=[dump_widget(w.widget(i)) for i in range(w.count())])
        return o
    elif isinstance(w, QTabBar):
        o.update(kind="tabbar", tabs=[[w.tabText(i), w.tabToolTip(i)] for i in range(w.count())],
                 current=w.currentIndex())
        return o
    elif isinstance(w, QTabWidget):
        o.update(kind="tabs", pages=[{"text": w.tabText(i), "tip": w.tabToolTip(i), "page": dump_widget(w.widget(i))}
                                     for i in range(w.count())], current=w.currentIndex())
        return o
    else:
        o["kind"] = "widget"
    if w.layout() is not None:
        o["layout"] = dump_layout(w.layout())
    return o


def python_tabs(qa, A, jobs, which, advanced=None, check=None, load_run=None, click=None):
    w = A.MainWindow(rs.RunSpec.from_dict(jobs["spec"]), remember=False,
                     pipeline=rs.PipelineSpec.from_dict(jobs["pipeline"]), plots=rs.PlotSpec.from_dict(jobs["plots"]),
                     data=rs.DataSpec.from_dict(jobs["data"]), custom=rs.CustomSpec.from_dict(jobs["custom"]))
    w.show()
    qa.processEvents()
    if advanced is not None:            # View > Advanced Settings, by the user
        w.advanced_action.setChecked(advanced)
        qa.processEvents()
    if click is not None:               # a page shown, then its button clicked
        from PySide6.QtWidgets import QPushButton
        w.tabs.setCurrentIndex(click["tab"])
        qa.processEvents()
        for b in w.findChildren(QPushButton):
            if b.text() == click["text"]:
                b.click()
        qa.processEvents()
    loaded = ""
    if load_run is not None:            # the Runs tab's Load settings on one run
        import results as R
        said = []
        keep = w.status_message
        w.status_message = said.append
        for rec in R.scan_runs(load_run["root"], load_run.get("dirs", [])):
            if str(rec.path) == load_run["path"]:
                w._load_run_settings(rec)
        w.status_message = keep
        loaded = said[-1] if said else ""
        qa.processEvents()
    checked = {}
    if check is not None:               # Check memory on that tab, every pass waited for
        import time
        w.tabs.setCurrentIndex(check)
        qa.processEvents()
        w.check_memory()
        t0 = time.time()
        while w._mcheck is not None and time.time() - t0 < 120:
            qa.processEvents()
            time.sleep(0.005)
        checked = {"status": w.status.text(), "results": {key: {json.dumps(list(k)): r for k, r in recs.items()}
                               for key, recs in w.mem_results.items()},
                   "log": w.log.toPlainText(), "plan": w.pipe.plan, "plan_key": w.pipe.plan_key,
                   "running": w._mcheck is not None}
    out = []
    for i in which:
        w.tabs.setCurrentIndex(i)
        qa.processEvents()
        p = w
        button = lambda b: {"text": b.text(), "enabled": b.isEnabled(), "hidden": b.isHidden()}  # noqa: E731
        panel = {"checks": [[p.checks.item(r).text(), p.checks.item(r).foreground().color().name()]
                            for r in range(p.checks.count())],
                 "estimate": p.estimate.text(), "command_title": p.cmd_title.text(),
                 "commands": p.cmd_view.toPlainText(), "export": p.export_btn.isEnabled(),
                 "run": button(p.run_btn), "queue": button(p.queue_btn), "memory": button(p.mem_btn),
                 "stop": button(p.stop_btn)}
        out.append({"tab": i, "bar": dump_widget(w.tab_bar), "data_panel": dump_widget(w._data_form.parentWidget()),
                    "page": dump_widget(w.tabs.widget(i)), "panel": panel})
    w._read_widgets()
    jobs_out = {"spec": w.spec.to_dict(), "pipeline": w.pipe.to_dict(), "plots": w.plots.to_dict(),
                "data": w.data.to_dict(), "custom": w.custom.to_dict()}
    w.close()
    w.deleteLater()
    qa.processEvents()
    return _reference_patches.python_said({"tabs": out, "jobs": json.loads(json.dumps(jobs_out)),
                                           "check": json.loads(json.dumps(checked)), "loaded": loaded})


def app_tabs(jobs, which, tmp, advanced=None, check=None, env=None, load_run=None, click=None):
    req = tmp / "tabs.json"
    req.write_text(json.dumps({"jobs": jobs, "tabs": which, **({} if advanced is None else {"advanced": advanced}),
                               **({} if click is None else {"click": click}),
                               **({} if check is None else {"check": check}),
                               **({} if load_run is None else {"load_run": load_run})}))
    pr = subprocess.run([str(APP), "--dump-tabs", str(req)], capture_output=True, text=True, timeout=300,
                        env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen",
                             "PYTHON": rs.PYTHON, **(env or {})})
    assert pr.returncode == 0, pr.stderr[-800:]
    return json.loads(pr.stdout)


def diff(a, b, path="", out=None, limit=12):
    """Where two dumps differ: [(path, a, b)]."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in list(dict.fromkeys(list(a) + list(b))):
            diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-9 * max(1, abs(a))):
        out.append((path, a if not isinstance(a, (list, dict)) else f"<{type(a).__name__} {len(a)}>",
                    b if not isinstance(b, (list, dict)) else f"<{type(b).__name__} {len(b)}>"))
    return out


def tab_root(tmp):
    """A data root with one simulation of three snapshots (headers with their redshift), grids for one, an image
    plane, a Data job's chunks, and a snapshot file of one's own."""
    import h5py
    import numpy as np
    root = tmp / "tab root"
    sim = root / "TNG50" / "TNG50-3-Dark"
    for n, z in ((4, 10.0), (33, 2.0), (99, 0.0)):
        d = sim / f"snapdir_{n:03d}"
        d.mkdir(parents=True, exist_ok=True)
        with h5py.File(d / f"combined_{n:03d}.hdf5", "w") as h:
            h.create_group("Header").attrs["Redshift"] = z
    for ext in ("a_den", "a_vel"):
        (sim / "snapdir_033" / f"ps_output.{ext}").write_bytes(b"")
    (sim / "snapdir_099" / "ps_output.pts_den").write_bytes(b"")
    (sim / "pointeval_plane_z8192.bin").write_bytes(b"\0" * 24 * 1000)
    (sim / "pointeval_plane_z8192.json").write_text(json.dumps({"nu": 8192, "planes": 1, "thickness": 2.0}))
    (sim / "snapdir_050").mkdir(exist_ok=True)
    (sim / "snapdir_050" / "snap_050.0.hdf5").write_bytes(b"")
    own = tmp / "own"
    own.mkdir(exist_ok=True)
    with h5py.File(own / "snap.hdf5", "w") as h:
        h.create_group("Header").attrs["BoxSize"] = 25.0
        h.create_dataset("PartType1/Coordinates", data=np.zeros((8, 2), "f4"))
    (own / "points.bin").write_bytes(b"\0" * 24 * 10)
    return root, own


def tab_cases(root, own):
    sim = "TNG50-3-Dark"
    plane = str(root / "TNG50" / sim / "pointeval_plane_z8192.bin")
    fresh = {k: c().to_dict() for k, c in (("spec", rs.RunSpec), ("pipeline", rs.PipelineSpec), ("plots", rs.PlotSpec),
                                         ("data", rs.DataSpec), ("custom", rs.CustomSpec))}
    for d in fresh.values():
        d["data_root"] = "" if "data_root" in d else None
    fresh = {k: {kk: vv for kk, vv in d.items() if vv is not None} for k, d in fresh.items()}
    cases = [("fresh", fresh)]
    base = json.loads(json.dumps(fresh))
    for d in base.values():
        if "data_root" in d:
            d["data_root"] = str(root)
    base["spec"].update(sim=sim, snapshots=[4, 33], slice_plane=plane, fields=["density_a", "vorticity_a"])
    base["plots"].update(sim=sim, snapshots=[33], sets=["fields", "voidcat"])
    base["pipeline"].update(sims=[sim], planes=4, supersample=2)
    base["data"].update(sim=sim, snapshots=[50, 99], download_groupcats=True, merge_trees=True)
    base["custom"].update(input_file=str(own / "snap.hdf5"), sample_points=str(own / "points.bin"), grid=256)
    cases.append(("a data root with a simulation", base))
    other = json.loads(json.dumps(base))
    other["spec"].update(estimator="dtfe", quality="fast", grid=1024, scratch_dir="/tmp/s", output_prefix="mine",
                         start_over=True, run_mode="gentle", fields=["density_a", "dispersion_a"])
    other["custom"].update(estimator="dtfe", dim=2, periodic=False, box=[0, 25, 0, 25], window=[1, 2, 3, 4],
                           lagrangian="separate", extra_args="--foo 1", precision="double")
    other["pipeline"].update(plan_only=True, render=False, quality="fast", adaptive=True, window="1 2 3 4")
    other["plots"].update(method="ps", prefix="abc", smooth=1.5, sets=["pointeval", "voidpop"])
    cases.append(("standard DTFE, Fast, 2D custom, plan only", other))
    stack = json.loads(json.dumps(base))
    stack["spec"].update(output="stack", stack_method="point", stack_fields=["density", "velocity"], stack_columns=True)
    stack["custom"].update(caustics=False, input_type=111, input_file=str(own / "x.txt"))
    cases.append(("a slice stack, a text snapshot", stack))
    # the Advanced groups: a load with overrides turns the switch on (values the rows do not offer kept); the switch
    # turned on by hand on a job without any; and turned off after a load, which puts every override back to Automatic
    adv = json.loads(json.dumps(base))
    adv["spec"]["advanced"] = {"gpu": False, "partition": 4, "mem_budget_gb": 8, "nsub": 3, "bogus": 1}
    adv["custom"]["advanced"] = {"precision": "double", "ordered_merge": False, "max_concurrent": 2, "gpu": True}
    adv["pipeline"]["advanced"] = {"face_gradient": False, "parallel_triangulation": True, "partition": 99}
    cases.append(("Advanced overrides loaded", adv, None))
    fast = json.loads(json.dumps(other))
    fast["spec"]["advanced"] = {"nsub": 2, "face_gradient": True}
    cases.append(("Advanced overrides, standard DTFE / Fast", fast, None))
    cases.append(("Advanced switched on by hand", base, True))
    cases.append(("Advanced switched off after a load", adv, False))
    return [c if len(c) == 3 else (*c, None) for c in cases]


def t_tabs(qa, A, tmp):
    root, own = tab_root(tmp)
    bad = []
    n = 0
    for name, jobs, advanced in tab_cases(root, own):
        which = [0, 1, 2, 3, 4]
        want = python_tabs(qa, A, jobs, which, advanced)
        got = app_tabs(jobs, which, tmp, advanced)
        for wt, gt in zip(want["tabs"], got["tabs"]):
            for part in ("bar", "data_panel", "page", "panel"):
                n += 1
                d = diff(gt[part], wt[part], f"{name}: tab {wt['tab']} {part}")
                bad.extend(d[:4])
        d = diff(got["jobs"], want["jobs"], f"{name}: jobs read back")
        bad.extend(d[:6])
    assert not bad, f"{len(bad)} differences (C++, Python): " + "\n".join(repr(b)[:400] for b in bad[:24])
    print(f"        {n} panels compared")


def t_tng_file(qa, A, tmp):
    """A file of one's own on the Grids tab that is a snapshot of a simulation in the data root: the note under the
    File row says which, and its button puts the Grids page on that simulation with that snapshot ticked; a file
    elsewhere has no note (the Qt app == the launcher with the Grids tab's two inputs)."""
    root, own = tab_root(tmp)
    base = tab_cases(root, own)[1][1]
    bad = []
    for name, file, click in (("a TNG snapshot", root / "TNG50" / "TNG50-3-Dark" / "snapdir_099" / "combined_099.hdf5",
                               None),
                              ("its button", root / "TNG50" / "TNG50-3-Dark" / "snapdir_099" / "combined_099.hdf5",
                               {"tab": 2, "text": "Use the simulation"}),
                              ("a file elsewhere", own / "snap.hdf5", None)):
        jobs = json.loads(json.dumps(base))
        jobs["custom"]["input_file"] = str(file)
        want = python_tabs(qa, A, jobs, [2, 1], click=click)
        got = app_tabs(jobs, [2, 1], tmp, click=click)
        for wt, gt in zip(want["tabs"], got["tabs"]):
            for part in ("bar", "data_panel", "page", "panel"):
                bad.extend(diff(gt[part], wt[part], f"{name}: tab {wt['tab']} {part}")[:4])
        bad.extend(diff(got["jobs"], want["jobs"], f"{name}: jobs read back")[:6])
        note = got["tabs"][0]["data_panel"]["layout"][-1]
        shown = not note["field"]["hidden"]
        assert shown == (name != "a file elsewhere"), (name, note)       # (tab 2 dumped first: the file's page)
        if shown:
            assert note["field"]["layout"][0]["text"] == "This is snapshot 099 of TNG50-3-Dark in the data root.", note
        if click:
            assert got["jobs"]["spec"]["sim"] == "TNG50-3-Dark" and got["jobs"]["spec"]["snapshots"] == [99], \
                got["jobs"]["spec"]
    assert not bad, f"{len(bad)} differences (C++, Python): " + "\n".join(repr(b)[:400] for b in bad[:24])


def check_snapshot(own):
    """A 16³ lattice in a 25 Mpc box (Gadget HDF5, no initial positions): the standard DTFE's report reads it, PS-DTFE's
    fails (no Lagrangian positions), so both a fitting / over-budget pass and a failed one."""
    import h5py
    import numpy as np
    n = 16 ** 3
    path = own / "lattice.hdf5"
    with h5py.File(path, "w") as h:
        hd = h.create_group("Header")
        hd.attrs.update(BoxSize=25.0, NumPart_Total=np.array([0, n, 0, 0, 0, 0], "u4"),
                        NumPart_ThisFile=np.array([0, n, 0, 0, 0, 0], "u4"), NumPart_Total_HighWord=np.zeros(6, "u4"),
                        MassTable=np.array([0, 1.0, 0, 0, 0, 0]), Redshift=0.0, NumFilesPerSnapshot=1)
        g = np.stack(np.meshgrid(*[np.arange(16) * 25 / 16.0] * 3, indexing="ij"), -1).reshape(-1, 3)
        h.create_dataset("PartType1/Coordinates", data=g.astype("f4"))
        h.create_dataset("PartType1/Velocities", data=np.zeros((n, 3), "f4"))
        h.create_dataset("PartType1/ParticleIDs", data=np.arange(n, dtype="u8") + 1)
    return path


def t_check(qa, A, tmp):
    """Check memory on the Custom snapshot, Grids and Pipeline tabs (the real programs' --auto-tune-report, at a fixed
    memory budget): the status line, the records kept, the log of a failed pass, the Pipeline plan, and the tab's
    checks and 'Runs on' line after it."""
    root, own = tab_root(tmp)
    snap = check_snapshot(own)
    base = dict(tab_cases(root, own)[1][1])
    base = json.loads(json.dumps(base))
    base["custom"].update(input_file=str(snap), estimator="dtfe", grid=64, output_dir=str(tmp / "check out"),
                          sample_points="")
    big = json.loads(json.dumps(base))
    big["custom"]["grid"] = 256
    cases = [("Custom, standard DTFE, fits", base, 2, "6"), ("Custom, standard DTFE, over budget", big, 2, "0.05")]
    ps = json.loads(json.dumps(base))
    ps["custom"]["estimator"] = "ps"
    cases.append(("Custom, PS-DTFE, fails", ps, 2, "6"))
    cases.append(("Grids, a pass that fails", base, 1, "6"))
    cases.append(("Pipeline", base, 3, "6"))
    none = json.loads(json.dumps(base))
    none["spec"]["snapshots"] = []
    cases.append(("Grids, no snapshots", none, 1, "6"))
    bad, done = [], []
    old = os.environ.get("LAMINA_MEM_BUDGET_GB")
    try:
        for name, jobs, tab, budget in cases:
            os.environ["LAMINA_MEM_BUDGET_GB"] = budget
            want = python_tabs(qa, A, jobs, [tab], check=tab)
            got = app_tabs(jobs, [tab], tmp, check=tab, env={"LAMINA_MEM_BUDGET_GB": budget})
            gc = got["check"]
            gc["results"] = {k: {json.dumps(json.loads(kk)): vv for kk, vv in v.items()} for k, v in
                             gc["results"].items()}
            wc = want["check"]
            done.append(f"{name}: {wc['status']!r}")
            bad.extend(diff(gc, wc, f"{name}: check")[:6])
            for wt, gt in zip(want["tabs"], got["tabs"]):
                for part in ("page", "panel"):
                    bad.extend(diff(gt[part], wt[part], f"{name}: tab {wt['tab']} {part}")[:4])
            bad.extend(diff(got["jobs"], want["jobs"], f"{name}: jobs read back")[:4])
    finally:
        if old is None:
            os.environ.pop("LAMINA_MEM_BUDGET_GB", None)
        else:
            os.environ["LAMINA_MEM_BUDGET_GB"] = old
    assert not bad, f"{len(bad)} differences (C++, Python): " + "\n".join(repr(b)[:600] for b in bad[:24])
    for d in done:
        print("       ", d)


RUN_HEAD = """Build: {binary} 3d90216 (built 2026-12-14T21:05:07Z)
RUNNING: {cmd}
  run mode            : {mode} (--run-mode {mode}, the default; ...)
  grid deposit        : {avg}
  avg sub-samples (nSub) : {nsub}
  velocity gradient   : {grad}
  PS deposit          : {dev}
  total wall time     : 1h 12m 3.5s
"""


def t_load_settings(qa, A, tmp):
    """The Runs tab's Load settings: TNG runs' options into the Grids tab (Exact, a sampled run whose count Fast
    does not take, standard DTFE), a custom run's sidecar with its Advanced settings into the Custom tab, the tab's
    own overrides dropped or replaced, and the refusals (no command, an older log, no sidecar): the jobs, the tab, the
    status line and the widgets after it (the Qt app == the launcher)."""
    root, own = tab_root(tmp)
    sim = root / "TNG50" / "TNG50-3-Dark"
    logs = {}

    def run(name, folder, text):
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        logs[name + str(folder)] = str(p)
        return str(p)
    exact = run("ps_output.runlog", sim / "snapdir_033", RUN_HEAD.format(
        binary="PS-DTFE", mode="gentle", avg="EXACT tetrahedron-cell intersection moments (...)", nsub=1,
        grad="from EXACT FACE sums", dev="CPU", cmd=f"./PS-DTFE {sim}/snapdir_033/combined_033.hdf5 "
        f"{sim}/snapdir_033/ps_output --grid 1024 --exact --ps-vertex-mass --ps-merge=completion-order "
        "--ps-alpha-shape 1.5 --field density_a velocity_a --ps-caustics --parallel-triangulation"))
    sampled = run("ps_s.runlog", sim / "snapdir_004", RUN_HEAD.format(
        binary="PS-DTFE", mode="balanced", avg="SAMPLED on nSub^3 sub-points", nsub=3, grad="stream average",
        dev="CPU", cmd=f"./PS-DTFE {sim}/snapdir_004/combined_004.hdf5 {sim}/snapdir_004/ps_s --grid 512 "
        "--subsamples 3 --per-tet-gradient --field density_a"))
    dtfe = run("output.runlog", sim / "snapdir_099", "Build: DTFE r1 (built 2026-11-01)\nRUNNING: ./DTFE "
               f"{sim}/snapdir_099/combined_099.hdf5 {sim}/snapdir_099/output --grid 256 --field density_a "
               "velocity_a\n  run mode : performance\n  total wall time: 58m 11s\n")
    nocmd = run("bare.runlog", sim / "snapdir_099", "  run mode : balanced\n  total wall time: 3s\n")
    older = run("old.runlog", sim / "snapdir_099", f"RUNNING: ./PS-DTFE a {sim}/snapdir_099/old --grid 64\n")
    cdir = tmp / "custom runs"
    side = {"input_file": str(own / "snap.hdf5"), "grid": 128, "estimator": "ps", "run_mode": "gentle",
            "quality": "fast", "advanced": {"partition": 2, "ordered_merge": False}}
    (cdir).mkdir(exist_ok=True)
    (cdir / "mine.gui.json").write_text(json.dumps(side))
    custom = run("mine.runlog", cdir, RUN_HEAD.format(
        binary="PS-DTFE", mode="gentle", avg="SAMPLED", nsub=2, grad="x", dev="CPU",
        cmd=f"./PS-DTFE {own}/snap.hdf5 {cdir}/mine --grid 128 --subsamples 2"))
    lone = run("lone.runlog", cdir, RUN_HEAD.format(binary="PS-DTFE", mode="gentle", avg="x", nsub=1, grad="x",
                                                   dev="CPU", cmd=f"./PS-DTFE {own}/snap.hdf5 {cdir}/lone --grid 64"))
    base = tab_cases(root, own)[1][1]
    with_adv = json.loads(json.dumps(base))
    with_adv["spec"]["advanced"] = {"partition": 3}
    with_adv["custom"]["advanced"] = {"max_concurrent": 4}
    bad, done = [], []
    for name, jobs, path in (("Exact PS-DTFE run", base, exact), ("sampled run, the tab's overrides", with_adv, sampled),
                             ("standard DTFE run", base, dtfe), ("no command", base, nocmd),
                             ("an older log", base, older), ("custom run with Advanced", base, custom),
                             ("custom run, the tab's overrides", with_adv, custom), ("custom run, no sidecar", base, lone)):
        lr = {"root": str(root), "dirs": [str(cdir)], "path": path}
        want = python_tabs(qa, A, jobs, [1, 2], load_run=lr)
        got = app_tabs(jobs, [1, 2], tmp, load_run=lr)
        done.append(f"{name}: {want['loaded']!r}")
        if got["loaded"] != want["loaded"]:
            bad.append((f"{name}: status", got["loaded"], want["loaded"]))
        for wt, gt in zip(want["tabs"], got["tabs"]):
            for part in ("page", "panel"):
                bad.extend(diff(gt[part], wt[part], f"{name}: tab {wt['tab']} {part}")[:4])
        bad.extend(diff(got["jobs"], want["jobs"], f"{name}: jobs")[:6])
    assert not bad, f"{len(bad)} differences (C++, Python): " + "\n".join(repr(b)[:600] for b in bad[:24])
    for d in done:
        print("       ", d)


def t_menus(qa, A, tmp):
    """The menu bar: File, Edit, View, Run, Queue, Figures, Runs and Help hold the launcher's items, in its order, with
    its shortcuts (the Runs menu adds 'Build Void Catalogue', 'Write Mean-Field Grids' and 'Make Fast-Read Copies', the
    Explore menu 'Open Output Folder…' and 'All Runs…', the Figures menu the two exports), and a Simulations menu for the
    app's own windows."""
    from PySide6.QtGui import QKeySequence
    jobs = tab_cases(*tab_root(tmp))[0][1]
    req = tmp / "menus.json"
    req.write_text(json.dumps({"jobs": jobs, "tabs": [], "menus": True}))
    pr = subprocess.run([str(APP), "--dump-tabs", str(req)], capture_output=True, text=True, timeout=300,
                        env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen"})
    assert pr.returncode == 0, pr.stderr[-500:]
    got = {title: items for title, items in json.loads(pr.stdout)["menus"]}
    w = A.MainWindow(rs.RunSpec(), remember=False)
    import time
    t0 = time.time()
    while time.time() - t0 < 1.5:       # (its background scan answers before the window goes)
        qa.processEvents()
        time.sleep(0.01)
    want = {}
    for m in w.menuBar().actions():
        want[m.text()] = ["-" if a.isSeparator() else [a.text(), a.shortcut().toString(), a.isCheckable()]
                          for a in m.menu().actions()]
    w.close()
    w.deleteLater()
    qa.processEvents()
    sims = [it if it == "-" else it[0] for it in got.pop("Simulations")]            # (the app's own: sim_window.h)
    assert sims == ["Twin of a TNG Box…", "1 Gpc Box…", "Set of Boxes…", "-", "Zoom In on a Cluster…", "-", "Quijote Box…"], sims
    assert list(got) == list(want), (list(got), list(want))
    got["Runs"] = [it for it in got["Runs"] if it == "-" or it[0] not in ("Build Void Catalogue", "Write Mean-Field Grids",
                                                                          "Make Fast-Read Copies")]
    got["Figures"] = [it for it in got["Figures"] if it == "-" or it[0] not in ("Export Figure…", "Export All Figures…")]
    got["Explore"] = [it for it in got["Explore"] if it == "-" or it[0] not in ("Open Output Folder…", "All Runs…")]   # (the app's own)
    bad = [(t, got[t], want[t]) for t in got if got[t] != want[t]]
    assert not bad, "menus differ (C++, Python): " + "\n".join(repr(b) for b in bad)
    del QKeySequence


def _tiny_png(n):
    """A valid n x 1 grey PNG (the preview reads it without complaint)."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0" + bytes(range(n)))) + chunk(b"IEND", b""))


def t_figures(qa, A, tmp):
    """The Figures tab after a run: what the run wrote since it started under the figures roots (newest first, paths
    relative to their root), a filter, all figures, nothing yet (== the launcher's FigureBrowser)."""
    import time
    from app_widgets import FigureBrowser
    figs = tmp / "figtest roots"
    old, new = time.time() - 3600, time.time() - 10
    made = []
    for k, (rel, mt) in enumerate((("a/snap099/density.png", new), ("a/snap099/notes.txt", new),
                                   ("b/voids_SIZE.PDF", new - 5), ("b/old.png", old), ("c d/x.svg", new - 2),
                                   ("c d/y.jpeg", new - 1))):
        p = figs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_tiny_png(k + 1))
        os.utime(p, (mt, mt))
        made.append(p)
    other = tmp / "figtest other"
    (other / "z").mkdir(parents=True, exist_ok=True)
    (other / "z" / "plot.jpg").write_bytes(b"jpg")
    os.utime(other / "z" / "plot.jpg", (new - 3, new - 3))
    since = time.time() - 60
    jobs = tab_cases(*tab_root(tmp))[0][1]
    bad = []
    for name, q in (("from the run", {"since": since, "roots": [str(figs), str(other)], "filter": "figtest"}),
                    ("a filter", {"since": since, "roots": [str(figs), str(other)], "filter": "figtest snap099"}),
                    ("all figures", {"since": since, "roots": [str(figs)], "filter": "figtest", "mode": 1}),
                    ("nothing new", {"since": time.time() + 60, "roots": [str(figs)], "filter": "figtest"})):
        fb = FigureBrowser()
        count = fb.show_run(q["since"], q["roots"])
        fb.filter.setText(q["filter"])
        if "mode" in q:
            fb.mode.setCurrentIndex(q["mode"])
        want = {"items": [[fb.list.item(i).text(), fb.list.item(i).data(0x0100)] for i in range(fb.list.count())],
                "open": fb.open_btn.isEnabled()}
        fb.deleteLater()
        req = tmp / "figs.json"
        req.write_text(json.dumps({"jobs": jobs, "tabs": [], "figures": q}))
        pr = subprocess.run([str(APP), "--dump-tabs", str(req)], capture_output=True, text=True, timeout=300,
                            env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen"})
        assert pr.returncode == 0, pr.stderr[-500:]
        got = json.loads(pr.stdout)["figures"]
        got.pop("count")
        if got != want:
            bad.append((name, got, want))
        del count
    assert not bad, "figure lists differ (C++, Python): " + "\n".join(repr(b)[:800] for b in bad)


def t_export(qa, A, tmp):
    """The Figures tab's export: one figure into a file, some or all of them into a folder, as PNG, PDF or both. A figure
    saved as a PNG and a PDF is one line and keeps its own files; an image alone becomes a PDF page of its size; the
    subfolders stay; what is there already is replaced only when asked."""
    import time
    figs, to = tmp / "export roots", tmp / "exported"
    now = time.time()
    for k, (rel, mt) in enumerate((("run/z0/voids.png", now), ("run/z0/voids.pdf", now), ("run/z1/voids.png", now - 1),
                                   ("run/z1/voids.pdf", now - 9000), ("run/only.pdf", now - 2), ("run/z0/photo.jpg", now - 3))):
        p = figs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_tiny_png(k + 200) if p.suffix != ".pdf" else b"%PDF own " + rel.encode())
        os.utime(p, (mt, mt))
    taken = to / "kept" / "z0" / "voids.png"
    taken.parent.mkdir(parents=True)
    taken.write_bytes(b"mine")
    ask = [{"to": str(to / "one.pdf"), "format": "PDF", "rows": [0], "file": True, "replace": True},
           {"to": str(to / "image.pdf"), "format": "PDF", "rows": [1], "file": True, "replace": True},
           {"to": str(to / "png"), "format": "PNG", "all": True},
           {"to": str(to / "both"), "format": "PNG and PDF", "all": True},
           {"to": str(to / "two"), "format": "PNG", "rows": [0, 3]},
           {"to": str(to / "kept"), "format": "PNG", "all": True}]
    jobs = tab_cases(*tab_root(tmp))[0][1]
    req = tmp / "export.json"
    req.write_text(json.dumps({"jobs": jobs, "tabs": [], "figures": {"since": now - 60, "roots": [str(figs)], "filter": "export roots",
                                                                 "export": ask}}))
    pr = subprocess.run([str(APP), "--dump-tabs", str(req)], capture_output=True, text=True, timeout=300,
                        env={**os.environ, "LAMINA_REPO": str(REPO), "QT_QPA_PLATFORM": "offscreen"})
    assert pr.returncode == 0, pr.stderr[-500:]
    got = json.loads(pr.stdout)["figures"]
    real = os.path.realpath(figs / "run")               # (the app lists real paths; macOS's temporary folder is a link)
    rows = [os.path.relpath(p, real) for _, p in got["items"]]
    assert rows == ["z0/voids.png", "z1/voids.png", "only.pdf", "z0/photo.jpg"], rows
    said = [s for _, s in got["export"]]
    assert [b for b, _ in got["export"]] == ["Export…", "Export…", "Export…", "Export…", "Export 2…", "Export…"], got["export"]
    own = (figs / "run/z0/voids.pdf").read_bytes()
    assert (to / "one.pdf").read_bytes() == own and "Exported 1 file to " in said[0], said[0]
    page = (to / "image.pdf").read_bytes()              # (the old PDF beside z1's image is another figure's)
    assert page.startswith(b"%PDF-") and b"/Image" in page and "holds the image" in said[1], said[1]

    def tree(d):
        return sorted(str(p.relative_to(to / d)) for p in (to / d).rglob("*") if p.is_file())
    assert tree("png") == ["only.pdf", "z0/photo.png", "z0/voids.png", "z1/voids.png"], tree("png")
    assert (to / "png/z0/voids.png").read_bytes() == (figs / "run/z0/voids.png").read_bytes()
    assert "Only there as a PDF" in said[2], said[2]
    assert tree("both") == ["only.pdf", "z0/photo.pdf", "z0/photo.png", "z0/voids.pdf", "z0/voids.png", "z1/voids.pdf",
                            "z1/voids.png"], tree("both")
    assert (to / "both/z0/voids.pdf").read_bytes() == own and "Exported 7 files" in said[3], said[3]
    assert tree("two") == ["photo.png", "voids.png"], tree("two")
    assert taken.read_bytes() == b"mine" and "Left alone, already there: 1 file." in said[5], said[5]


def app_part():
    if not APP.is_file():
        raise Skip("./lamina-app is not built (make lamina-app)")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    qa = QApplication.instance() or QApplication([])
    import app as A
    _reference_patches.apply_app(A)       # (the Grids tab's two inputs, as the Qt app lays them out)
    tmp = TMP / "app"
    tmp.mkdir(exist_ok=True)
    check("the job tabs (the Grids tab's two inputs: its pages for a TNG simulation and for a file of one's own), the "
          "data panel and the run panel's checks: the Qt app's widgets == the launcher's, widget by widget (fresh, a "
          "data root with a simulation, standard DTFE / Fast / 2D / plan only, a slice stack, the Advanced groups "
          "loaded, switched on and off), and the jobs read back from the widgets",
          lambda: t_tabs(qa, A, tmp), required=True)
    check("a file of one's own that is a snapshot of a simulation in the data root: the note under the File row, its "
          "button (that simulation and snapshot on the Grids page), no note for a file elsewhere (the Qt app == the "
          "launcher)", lambda: t_tng_file(qa, A, tmp), required=True)
    check("Check memory on the Custom snapshot, Grids and Pipeline tabs (the programs' own reports at a fixed budget: "
          "fits, over budget, a failed pass, nothing to check): status, records, log, plan, the tab's checks after it "
          "(the Qt app == the launcher)", lambda: t_check(qa, A, tmp), required=True)
    check("the Runs tab's Load settings: TNG runs into the Grids tab, custom runs' sidecars into the Custom tab, the "
          "Advanced settings and the refusals (the Qt app == the launcher)", lambda: t_load_settings(qa, A, tmp),
          required=True)
    check("the Figures tab after a run: what it wrote under the figures roots, a filter, all figures, nothing new "
          "(== the launcher's FigureBrowser)", lambda: t_figures(qa, A, tmp), required=True)
    check("the Figures tab's export: one figure, several, all; PNG, PDF, both; a folder that holds some already",
          lambda: t_export(qa, A, tmp), required=True)
    check("the menu bar: File, Edit, View, Run, Explore, Queue, Figures, Runs, Help items, order and shortcuts (== the launcher's)",
          lambda: t_menus(qa, A, tmp), required=True)


def main():
    if not LAMINA.is_file():
        raise Skip("./lamina is not built (make lamina)")
    check("the run tabs' words: textwrap's wrapping of 3000 random texts, the programs' help parsed (and nonsense "
          "variants), made plain, first sentences, shortened tooltips, tooltip line counts, every option's tooltip "
          "from the built programs (lamina job texts == presets.py)", t_words)
    check("300 presets applied to random Grids and Custom jobs: the settings changed, the largest image plane, the "
          "captured settings, the preset names (== presets.py)", t_presets)
    try:
        app_part()
    except Skip as e:
        check("the Qt app's job tabs", lambda err=e: (_ for _ in ()).throw(err), required=True)
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
