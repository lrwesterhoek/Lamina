"""Where the Qt app leaves the launcher's Python on purpose, applied to the frozen reference (tests/reference/gui) by the
suites that compare against it, so each such change is made once and named here."""
import dataclasses
import os
from pathlib import Path

from _harness import REPO

import runspec as rs
import runspec_plot as rp

CACHE = None


def apply(tmp):
    """Patch the reference: call once, after importing runspec / runspec_plot. Sets LAMINA_ANALYSIS_CACHE (the analysis cache
    both sides then name) to a folder under 'tmp' unless the suite set one."""
    global CACHE
    if getattr(rs, "_lamina_patched", False):
        return
    rs._lamina_patched = True
    CACHE = Path(os.environ.get("LAMINA_ANALYSIS_CACHE") or Path(tmp) / "analysis cache")   # (a suite's own one kept)
    os.environ["LAMINA_ANALYSIS_CACHE"] = str(CACHE)
    rs.FIGURE_SETS = tuple(dataclasses.replace(fs, **VOIDCAT) if fs.key == "voidcat" else fs for fs in rs.FIGURE_SETS)
    rs.FIGURE_SET.clear()
    rs.FIGURE_SET.update({fs.key: fs for fs in rs.FIGURE_SETS})
    rp.PlotSpec.steps = lambda spec: [_voidcat_step(spec, st) for st in _py_steps(spec)]
    rp.PlotSpec.problems = _problems
    apply_force()


def apply_force():
    """'Start over' also runs a snapshot that is up to date again (FORCE=1 right after the resume knob; the up-to-date
    check came with lamina run, after the launcher). Alone for the job suites, which patch nothing else."""
    if getattr(rs, "_lamina_force", False):
        return
    rs._lamina_force = True
    py_ps_env, py_command = rs.ps_run_env, rs.RunSpec.command
    rs.ps_run_env = lambda spec: _with_force(py_ps_env(spec), spec.start_over)

    def command(self):
        argv, env = py_command(self)
        return argv, _with_force(env, self.start_over)
    rs.RunSpec.command = command


def _with_force(env, start_over):
    if not start_over or "FORCE" in env:
        return env
    out = {}
    for k, v in env.items():
        out[k] = v
        if k.endswith("_RESUME"):
            out["FORCE"] = "1"
    return out


# Where the Qt app leaves the launcher on purpose: the 'Void catalogue build' set runs lamina voids into lamina's
# cache, LAMINA_CACHE_DIR/voids (lamina's own catalogue, the Runs tab's Build void catalogue) instead of the launcher's void_cache.py, which built
# the old Python catalogue nothing reads any more. The reference is changed to say the same, and nothing else.
VOIDCAT = dict(script="lamina voids",
               about="Builds the void catalogue of each selected snapshot's grids with lamina voids into lamina's "
                     "cache, where the command line finds it too (block-averaged first when the memory is not free), as the Runs tab's Build void "
                     "catalogue, so Explore's outlines need not wait for it. The estimator and grid prefix are this "
                     "tab's.")
_py_steps, _py_problems = rp.PlotSpec.steps, rp.PlotSpec.problems


def _voidcat_step(spec, st):
    a = st.argv
    if len(a) < 3 or a[1] != str(rs.REPO_ROOT / "python" / "lamina voids"):
        return st
    opt = {a[i]: a[i + 1] for i in range(3, len(a) - 1) if a[i].startswith("--")}
    sd = Path(spec.sim_path()) / f"snapdir_{int(opt['--snap']):03d}"
    argv = [str(REPO / "lamina"), "voids"]
    argv += [str(sd / opt["--prefix"])] if "--prefix" in opt else [str(sd), "--estimator", opt["--estimator"]]
    return dataclasses.replace(st, argv=argv + ["--cache-dir", str(Path(os.environ["LAMINA_CACHE_DIR"]) / "voids")])


def _problems(spec):
    out = []
    for kind, text in _py_problems(spec):
        if text.startswith("not in this checkout: "):
            names = [n for n in text[len("not in this checkout: "):].split(", ") if n != "lamina voids"]
            if not names:
                continue
            text = "not in this checkout: " + ", ".join(names)
        out.append((kind, text))
    return out



def python_said(v):
    """The reference's texts as the app says them where the patches above change them (the figure set's program in a
    tooltip: 'lamina voids', not 'python/lamina voids'), anywhere in a JSON-like value."""
    if isinstance(v, str):
        return v.replace("python/lamina voids", "lamina voids")
    if isinstance(v, dict):
        return {k: python_said(x) for k, x in v.items()}
    if isinstance(v, list):
        return [python_said(x) for x in v]
    if isinstance(v, tuple):
        return tuple(python_said(x) for x in v)
    return v


# Where the Qt app's layout leaves the launcher on purpose: the Custom snapshot tab is the Grids tab's other input.
# One Grids tab on the bar; a switch at the top of the data panel ('Input': IllustrisTNG simulation / Snapshot file of
# your own) picks the page under it (GRIDS or OWN, the pages unchanged in number). On the file's page the data panel
# holds the File row in place of the data root (and a note with a button when that file is a snapshot of a simulation
# in the data root); the page has the Snapshot group (the Estimator group's Lagrangian and per-particle rows moved
# into it, the Lagrangian row hidden for standard DTFE as the initial positions' row is), then the Grids page's order:
# preset, 'Estimator and quality' (the estimator radios its first row), fields, phase space, points and window, output.
GRIDS_TIP = ("Run DTFE / PS-DTFE: on an IllustrisTNG simulation's snapshots, or on a snapshot file of your own (the "
             "switch at the top)")


def apply_app(app_module):
    """Patch the reference window (tests/reference/gui/app.py) to the Qt app's Grids tab: call once, after importing
    app."""
    mw = app_module.MainWindow
    if getattr(mw, "_lamina_patched", False):
        return
    mw._lamina_patched = True
    build, tab_view, refresh = mw._build_left_pane, mw._tab_view, mw.refresh
    GRIDS, OWN = app_module.GRIDS, app_module.OWN

    def _build_left_pane(self):
        left = build(self)
        _merge_own_tab(self, GRIDS, OWN)
        return left

    def _tab_view(self, tab):
        tab_view(self, tab)
        f = self._data_form
        f.setRowVisible(self._src, tab in (GRIDS, OWN))
        f.setRowVisible(self._root_row, tab != OWN)
        f.setRowVisible(self._file_row, tab == OWN)
        f.setRowVisible(self._own_tng, tab == OWN and self._own_tng_snap is not None)

    def _refresh(self):
        _detect_tng_file(self, OWN)
        refresh(self)
        self.o_lag_box.setEnabled(True)
        self.o_snap_form.setRowVisible(self.o_lag_box, self.custom.estimator == "ps")

    mw._build_left_pane, mw._tab_view, mw.refresh = _build_left_pane, _tab_view, _refresh
    more = mw._more_group

    def _more_group(self, tab, *rows):
        # the Grids and Pipeline tabs' 'Keep each snapshot's tessellation' tick (KEEP_TESSELLATION, Luuk's choice of
        # 16 Dec), right after the tessellation cache's row; on by default, the job's 'keep_tess' (written when off)
        g = more(self, tab, *rows)
        from PySide6.QtWidgets import QCheckBox as _QCheckBox
        import app_tabs as _app_tabs
        for cb in g.findChildren(_QCheckBox):      # 'Start over' also runs an up-to-date snapshot again (FORCE=1)
            if cb.text().startswith("Start over:"):
                cb.setText("Start over: run again from the beginning, even if up to date")
                _app_tabs.tip(cb, "Ticked, every snapshot is run from the beginning: a killed run's checkpoint is "
                                  "replaced\n(LAMINA_RESUME=0) and a snapshot already made with these settings is run "
                                  "again (FORCE=1), both run scripts.",
                              "A partitioned run that was killed keeps a checkpoint of its finished partitions, and "
                              "the next run of the same job continues from it; a snapshot whose run log, settings and "
                              "files say it is up to date is skipped. Starting over is needed when the settings "
                              "changed since, as the program then refuses to resume, or to remake grids that are up "
                              "to date.")
        if tab != "custom":
            from PySide6.QtWidgets import QCheckBox
            import app_tabs
            keep = QCheckBox("Keep each snapshot's tessellation for Explore's zoom")
            keep.setChecked(True)
            app_tabs.tip(keep,
                         "Ticked, after each snapshot the run builds the tessellation that Explore's zoom and point "
                         "values\nload, where Explore looks for it, so the app never waits for it (KEEP_TESSELLATION, "
                         "both run scripts).",
                         "It is left out when it is there already, or when it would leave less than 100 GB of its disk "
                         "free (the run then says so, and Explore builds it on its first zoom). A split tessellation "
                         "takes about 0.6 kB a particle, its compact copies half as much again.")
            keep.toggled.connect(self._changed)
            g.form.insertRow(g.form.rowCount() - len(rows), "", keep)
            bricks = QCheckBox("Keep fast-read copies of the density and velocity for Explore")
            bricks.setChecked(True)
            app_tabs.tip(bricks,
                         "Ticked, after each snapshot of 512³ or more the run writes the density and velocity again as "
                         "32³\nbricks (BRICK_GRIDS, both run scripts), from which Explore reads any z-plane at once.",
                         "A z-plane of a grid file is a pass over all of it (seconds on a disk); off the copy it is a "
                         "few MB. The copies take as much room as the grids (about 16 GB at 1024³ in float32) and are "
                         "left out when they would leave less than 100 GB of their disk free; ./lamina bricks writes them "
                         "for older runs.")
            bricks.toggled.connect(self._changed)
            g.form.insertRow(g.form.rowCount() - len(rows), "", bricks)
            mf = QCheckBox("Write the mean-field grids (divergence, shear, vorticity, gradient)")
            mf.setChecked(True)
            app_tabs.tip(mf,
                         "Ticked, after each PS-DTFE snapshot the run writes the mean-field divergence, shear, vorticity and\ngradient as grids of their own (MEAN_FIELD_GRIDS, both run scripts), which Explore and the analysis read.",
                         "Unticked, Explore computes them from the velocity on each map (the first one reads the whole velocity grid); they take 18 cubes, about 77 GB a snapshot at 1024³ in float32, counted in the run's disk check; the Runs tab's Write mean-field grids writes them later.")
            mf.toggled.connect(self._changed)
            g.form.insertRow(g.form.rowCount() - len(rows), "", mf)
            # the optional mean-field fields written after each snapshot (MEAN_FIELD_EXTRA; Luuk's choice of 16 Dec:
            # none by default, a tick each), 3 to a row
            from PySide6.QtWidgets import QGridLayout, QWidget
            box = QWidget()
            grid = QGridLayout(box)
            grid.setContentsMargins(0, 0, 0, 0)
            for i, (_opt, label, short) in enumerate(MEAN_FIELD_EXTRAS):
                cb = QCheckBox(label)
                app_tabs.tip(cb, short,
                             "Written after each snapshot beside the mean-field grids, none by default "
                             "(MEAN_FIELD_EXTRA, both run scripts; ./lamina meanfield --extra), in the run's "
                             "precision: a cube is 4.3 GB at 1024³ float32. Explore lists each one written.")
                cb.toggled.connect(self._changed)
                grid.addWidget(cb, i // 3, i % 3)
            g.form.insertRow(g.form.rowCount() - len(rows), "Extra mean-field fields", box)
            # the face gradient's stream-average twins, per field (PS_STREAM_TWINS; Luuk's choice of 16 Dec: none by
            # default, a tick each)
            from PySide6.QtWidgets import QHBoxLayout
            tbox = QWidget()
            trow = QHBoxLayout(tbox)
            trow.setContentsMargins(0, 0, 0, 0)
            for _opt, label, short in STREAM_TWINS:
                cb = QCheckBox(label)
                app_tabs.tip(cb, short,
                             "PS-DTFE with the exact deposit (the face gradient) writes the mean flow's derivatives; a "
                             "tick also writes the average of each stream's own beside it, none by default "
                             "(PS_STREAM_TWINS, run_ps_dtfe.sh). A twin takes its field's size again on disk and in "
                             "memory to the output. With none ticked no stream average is deposited at all, which is "
                             "faster.")
                cb.toggled.connect(self._changed)
                trow.addWidget(cb)
            trow.addStretch(1)
            g.form.insertRow(g.form.rowCount() - len(rows), "Stream-average twins", tbox)
            # PS-DTFE's density-weighted velocity and its derivatives (PS_DENSITY_WEIGHTED; Luuk's choice of 17 Dec:
            # optional ticks, none by default)
            rbox = QWidget()
            rrow = QHBoxLayout(rbox)
            rrow.setContentsMargins(0, 0, 0, 0)
            for _opt, label, short in DENSITY_WEIGHTED:
                cb = QCheckBox(label)
                app_tabs.tip(cb, short,
                             "PS-DTFE weighs the streams at a point equally in its velocity; a tick also writes the "
                             "velocity with each stream weighted by its density (Hahn, Angulo & Abel 2015), or its "
                             "derivative, none by default (PS_DENSITY_WEIGHTED, run_ps_dtfe.sh). Made by the exact "
                             "deposit on the CPU only: a run on the GPU (Speed) leaves them out. Asking for them runs a "
                             "snapshot made without them again.")
                cb.toggled.connect(self._changed)
                rrow.addWidget(cb)
            rrow.addStretch(1)
            g.form.insertRow(g.form.rowCount() - len(rows), "Density-weighted", rbox)
        return g

    mw._more_group = _more_group


# the Grids and Pipeline tabs' optional mean-field ticks (src/app/job_tabs_build.cc): option, label, tooltip
MEAN_FIELD_EXTRAS = [
    ("potential", "potential φ", "The peculiar gravitational potential of the density contrast, in (km/s)² (.a_phi, 1 cube)."),
    ("qcriterion", "Q-criterion", "(|Ω|² − |S|²)/2 of the mean-field velocity gradient: where rotation beats strain (.a_velQ, 1 cube)."),
    ("helicity", "helicity", "v·(∇×v) of the mean-field velocity (.a_velHelicity, 1 cube)."),
    ("helmholtz", "Helmholtz split", "The velocity's curl-free and rotational parts, which add up to it (.a_velCurlFree, .a_velRot, 6 cubes)."),
    ("tidal", "tidal tensor", "∂ᵢ∂ⱼ∇⁻²δ, its trace the density contrast (.a_tidal, 6 cubes)."),
    ("acceleration", "acceleration", "The peculiar acceleration −∇φ, in (km/s)²/Mpc (.a_accel, 3 cubes)."),
    ("velocity_linear", "linear velocity", "The linear-theory velocity −aHf∇∇⁻²δ, in km/s, to set beside the velocity (.a_velLin, 3 cubes)."),
    ("momentum", "momentum", "ρ/ρ̄ times the velocity (.a_momentum, 3 cubes). A grid run deposits it exactly (on the CPU); for a finished output it comes from the grids."),
    ("density_gradient", "density gradient", "∇δ, per Mpc (.a_denGrad, 3 cubes). A grid run deposits it exactly (on the CPU); for a finished output it comes from the grids."),
]


# the Grids and Pipeline tabs' stream-average twin ticks (src/app/mean_field_extras.h kStreamTwins)
STREAM_TWINS = [
    ("divergence", "divergence", "The stream average of each stream's own divergence (.a_velDivStreams, 1 cube)."),
    ("gradient", "gradient", "The stream average of each stream's own velocity gradient, where the gradient is written (.a_velGradStreams, 9 cubes)."),
    ("shear", "shear", "The stream average of each stream's own shear, where the shear is written (.a_velShearStreams, 5 cubes)."),
    ("vorticity", "vorticity", "The stream average of each stream's own vorticity, where the vorticity is written (.a_velVortStreams, 3 cubes)."),
]


# the Grids and Pipeline tabs' density-weighted ticks (src/app/mean_field_extras.h kDensityWeighted)
DENSITY_WEIGHTED = [
    ("velocity", "velocity", "The streams' velocities weighted by their density, Σρv/Σρ: the cell's momentum over its mass (.a_velRho, 3 cubes)."),
    ("divergence", "divergence", "The divergence of the density-weighted velocity, from the momentum and density through the cell faces (.a_velDivRho, 1 cube)."),
    ("shear", "shear", "The shear of the density-weighted velocity, from the momentum and density through the cell faces (.a_velShearRho, 5 cubes)."),
    ("vorticity", "vorticity", "The vorticity of the density-weighted velocity, from the momentum and density through the cell faces (.a_velVortRho, 3 cubes)."),
]


def _merge_own_tab(w, GRIDS, OWN):
    from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget
    from app_widgets import ChoiceRadios, _note
    # the bar: one Grids tab for both pages
    bar, tabs = w.tab_bar, w.tabs
    bar.currentChanged.disconnect(tabs.setCurrentIndex)
    tabs.currentChanged.disconnect(bar.setCurrentIndex)
    bar.removeTab(OWN)
    tabs.setTabToolTip(GRIDS, GRIDS_TIP)
    tabs.setTabToolTip(OWN, GRIDS_TIP)
    bar.setTabToolTip(GRIDS, GRIDS_TIP)
    w._own_page = False
    bar.currentChanged.connect(lambda b: tabs.setCurrentIndex(
        (OWN if w._own_page else GRIDS) if b == GRIDS else b if b < GRIDS else b + 1))
    w._src = ChoiceRadios([
        ("tng", "IllustrisTNG simulation", "A simulation in the data root (the Data tab downloads them): its snapshots "
                                           "by number, slice stacks and sample planes"),
        ("file", "Snapshot file of your own", "Any snapshot file (Gadget HDF5, Gadget binary or text): its format, "
                                              "units, box and output folder are set below")])

    def page_changed(page):
        if page in (GRIDS, OWN):
            w._own_page = page == OWN
            w._src.set_value("file" if w._own_page else "tng")
        bar.blockSignals(True)
        bar.setCurrentIndex(page if page <= GRIDS else page - 1)
        bar.blockSignals(False)
    tabs.currentChanged.connect(page_changed)
    w._src.changed.connect(lambda: tabs.setCurrentIndex(OWN if w._src.value() == "file" else GRIDS))
    # the data panel: the switch first, the file (and its note) last
    f = w._data_form
    f.insertRow(0, "Input", w._src)
    w._root_row = f.itemAt(1, f.ItemRole.FieldRole).layout()
    snap = w.o_snap_form
    r = snap.takeRow(0)                                   # File
    w._file_row = r.fieldItem.layout()
    f.addRow(r.labelItem.widget(), w._file_row)
    w._own_tng = QWidget()
    tl = QHBoxLayout(w._own_tng)
    tl.setContentsMargins(0, 0, 0, 0)
    w._own_tng_note = _note()
    w._own_tng_note.setWordWrap(True)
    use = QPushButton("Use the simulation")
    use.setToolTip("Switch the input to IllustrisTNG simulation, with this file's simulation and snapshot ticked (its "
                   "slice stacks, sample planes and the Pipeline then apply)")
    use.clicked.connect(lambda: _run_as_tng(w, GRIDS))
    tl.addWidget(w._own_tng_note, 1)
    tl.addWidget(use)
    f.addRow("", w._own_tng)
    w._own_tng_key, w._own_tng_snap = "\x1e", None
    # the page: the Estimator group's rows into Snapshot and the quality group, then the Grids page's order
    est_group = w.o_ps.parentWidget()
    ef = est_group.layout()
    est = ef.takeRow(0).fieldItem.layout()
    for _ in range(2):                                    # Lagrangian, Per-particle value
        r = ef.takeRow(0)
        snap.addRow(r.labelItem.widget(), r.fieldItem.widget())
    col = tabs.widget(OWN).widget().layout()
    items = [col.itemAt(i).widget() for i in range(col.count()) if col.itemAt(i).widget() is not None]
    snapshot, _est, preset, quality, ps, points, fields, output, more = items
    quality.setTitle("Estimator and quality")
    quality.layout().insertRow(0, "Estimator", est)
    col.removeWidget(est_group)
    est_group.setParent(None)
    est_group.deleteLater()
    for k, g in enumerate((snapshot, preset, quality, fields, ps, points, output, more)):
        col.removeWidget(g)
        col.insertWidget(k, g)


def _detect_tng_file(w, OWN):
    """JobTabs::detect_tng_file: a file of one's own that is snapshot NNN of a simulation listed in the data root."""
    f, root = w.o_file.text().strip(), w.root_edit.text().strip()
    key = f + "\x1f" + root
    if key == w._own_tng_key:
        return
    w._own_tng_key, w._own_tng_snap = key, None
    if f and root:
        file = Path(os.path.expanduser(f)).resolve()
        d = file.parent.name
        if d.startswith("snapdir_") and len(d) > 8 and d[8:].isdigit():
            for sim in rs.simulations(root):
                if Path(rs.sim_dir(sim, root)).resolve() == file.parent.parent:
                    w._own_tng_snap = (sim, int(d[8:]))
                    break
    if w._own_tng_snap:
        w._own_tng_note.setText(f"This is snapshot {w._own_tng_snap[1]:03d} of {w._own_tng_snap[0]} in the data root.")
    w._data_form.setRowVisible(w._own_tng, w.tabs.currentIndex() == OWN and w._own_tng_snap is not None)


def _run_as_tng(w, GRIDS):
    """JobTabs::run_as_tng: the note's simulation and snapshot on the Grids page."""
    if w._own_tng_snap is None:
        return
    sim, n = w._own_tng_snap
    w.sim_combo.setCurrentText(sim)          # (_sim_changed: the other simulation's ticks dropped)
    w.spec.snapshots = [n]
    w.tabs.setCurrentIndex(GRIDS)            # (_tab_changed: the list filled with that tick, a refresh)
    w._changed()


DOUBLE_PAIR = ("Also build the double-precision pair (every position and field in float64; about twice the memory per "
               "run; picked per run on the Grids tab for a file of your own)")


def apply_setup(setup_module):
    """The Setup dialog says where the precision is picked now (the Grids tab's file page, no Custom snapshot tab)."""
    dlg = setup_module.SetupDialog
    if getattr(dlg, "_lamina_patched", False):
        return
    dlg._lamina_patched = True
    init = dlg.__init__

    def __init__(self, *a, **k):
        init(self, *a, **k)
        self.build_double.setText(DOUBLE_PAIR)
    dlg.__init__ = __init__
