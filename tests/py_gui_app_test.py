#!/usr/bin/env python3
"""End-to-end check of the PySide6 GUI (python/gui/app.py), offscreen, on a synthetic per-family data root: discovery
and the command preview; REAL runs through the Run button of all three tabs.
Usage: ~/.venvs/dtfe-gui/bin/python tests/py_gui_app_test.py"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from _harness import REPO as ROOT, check_ok as check, setup, summary

setup("gui_app_figs_", paths=("python/gui",), mpl_agg=False)    # BEFORE runspec is imported
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["DTFE_GUI_NO_NOTIFY"] = "1"          # no desktop notifications from a test run
# the program this suite starts itself (the partitioned query server that fills a tessellation cache): the binaries'
# earlier defaults, as tests/lib.sh pins them for the shell suites (performance, the CPU unless '--gpu'); a caller's
# own value stays. The launcher's jobs, its zoom and its server pin both themselves
os.environ.setdefault("DTFE_RUN_MODE", "performance")
os.environ.setdefault("DTFE_GPU", "0")
REQUIRED = os.environ.get("DTFE_GUI_TEST_REQUIRED") == "1"

try:
    from PySide6.QtCore import QEventLoop, QSettings, QTimer
    from PySide6.QtWidgets import QApplication
except ImportError as e:
    print(f"SKIP: PySide6 is not importable ({e}) -- python3 -m venv ~/.venvs/dtfe-gui "
          "--system-site-packages; ~/.venvs/dtfe-gui/bin/pip install PySide6")
    sys.exit(1 if REQUIRED else 0)

import app as A  # noqa: E402
import explore as E  # noqa: E402
import grids as G  # noqa: E402
from PySide6.QtCore import QPointF  # noqa: E402
from PySide6.QtGui import QAction  # noqa: E402
from PySide6.QtWidgets import QFormLayout  # noqa: E402
from app_widgets import tip_lines  # noqa: E402
import runspec as rs  # noqa: E402

SIM = "GUITEST-1-Dark"
DL_SIM = "GUIDL-1-Dark"
SECRET = "gui-test-secret-key-0123"
# the grey 'Runs on' line of a job on Automatic before a memory check of its settings, and on a build without the GPU
RUNS_ON_PICKS = "Runs on: the device the program picks ('Check memory' names it)"
RUNS_ON_NO_GPU = "Runs on: the CPU (this build has no GPU)"
RUNS_ON_SPEED = "Runs on: the CPU and the GPU together (Speed)"     # PS-DTFE's Exact on a GPU build, at Speed
RUNS_ON_ACCURACY = "Runs on: the CPU (Accuracy)"     # ... at Accuracy, the default

# Stands in for wget, as scripts/download_snapshots.sh calls it (never touches the network):
#  - '-O - <listing>?format=json' prints the product's JSON listing, one link per fixture chunk of the
#    snapshot, over plain http:// as the real API links them (2026-11); no fixture = exit 8 (a failed listing);
#  - '-i -' reads the chunk links from stdin, REFUSES a plain-http one (exit 9: the script must upgrade them),
#    copies each fixture chunk into -P <dir> and prints wget -nv's one line per file.
FAKE_WGET = r"""#!/usr/bin/env bash
dest=""; url=""; out=""; list=""
while [ $# -gt 0 ]; do
    case "$1" in -P) dest="$2"; shift ;; -O) out="$2"; shift ;; -i) list="$2"; shift ;; http*) url="$1" ;; esac
    shift
done
refuse() { case "$1" in https://*) ;; *) echo "fake wget: refusing non-https $1" >&2; exit 9 ;; esac; }
if [ "$out" = "-" ]; then
    refuse "$url"
    ep=$(echo "$url" | sed -n 's|.*/files/\([^/]*\)/.*|\1|p')
    [ -d "@FIXTURES@/$ep" ] || { echo "fake wget: no fixture for $url" >&2; exit 8; }
    base=$(echo "${url%%\?*}" | sed 's|^https://|http://|; s|/$||')
    printf '{"files": ['; sep=""
    for f in "@FIXTURES@/$ep"/*.hdf5; do
        [ -e "$f" ] || continue
        k=$(basename "$f" .hdf5); k="${k##*.}"
        printf '%s"%s.%s.hdf5"' "$sep" "$base" "$k"; sep=", "
    done
    printf ']}\n'
    exit 0
fi
[ "$list" = "-" ] || { echo "fake wget: expected '-i -' (the listing's links on stdin), got $url" >&2; exit 2; }
while read -r u; do
    refuse "$u"
    f="${u##*/}"; ep="${f%%.*}"; k="${f#*.}"; k="${k%.hdf5}"
    src=""
    for c in "@FIXTURES@/$ep"/*."$k".hdf5; do [ -e "$c" ] && src="$c" && break; done
    [ -n "$src" ] || { echo "fake wget: 404 for $u" >&2; exit 8; }
    cp "$src" "$dest/"
    b=$(wc -c < "$src" | tr -d ' ')
    echo "2026-09-29 12:00:00 URL:$u [$b/$b] -> \"$dest/$(basename "$src")\" [1]"
done
"""

def make_raw_chunks(folder: Path, n: int, chunks: int, per_chunk: int = 2048, h: float = 0.6774):
    """TNG-like raw snapshot chunks (h-units, float64 coordinates) for lamina merge."""
    import h5py
    import numpy as np
    folder.mkdir(parents=True)
    rng = np.random.default_rng(n)
    for c in range(chunks):
        with h5py.File(folder / f"snap_{n:03d}.{c}.hdf5", "w") as f:
            hd = f.create_group("Header").attrs
            hd["BoxSize"], hd["HubbleParam"] = 75000.0, h
            hd["Redshift"] = {50: 1.0, 67: 0.5, 99: 0.0}[n]
            hd["Time"] = 1.0 / (1.0 + hd["Redshift"])
            hd["MassTable"] = np.array([0, 0.5, 0, 0, 0, 0], dtype=float)
            hd["NumPart_ThisFile"] = np.array([0, per_chunk, 0, 0, 0, 0], dtype=np.int64)
            hd["NumPart_Total"] = np.array([0, per_chunk * chunks, 0, 0, 0, 0], dtype=np.int64)
            hd["NumFilesPerSnapshot"] = chunks
            p = f.create_group("PartType1")
            p["Coordinates"] = rng.uniform(0, 75000.0, (per_chunk, 3))
            p["ParticleIDs"] = np.arange(c * per_chunk, (c + 1) * per_chunk, dtype=np.uint64)
            p["Velocities"] = rng.normal(0, 100, (per_chunk, 3)).astype(np.float32)


def wait_idle(w, limit):
    loop, t0 = QEventLoop(), time.time()
    poll = QTimer(interval=50)
    poll.timeout.connect(lambda: (w.proc is None or time.time() - t0 > limit) and loop.quit())
    poll.start()
    loop.exec()
    return time.time() - t0


def wait_queue(w, limit):
    """Until the queue has stopped (finished, paused or stopped at a failure) and nothing runs."""
    loop, t0 = QEventLoop(), time.time()
    poll = QTimer(interval=100)
    poll.timeout.connect(lambda: ((not w._queue_running and w.proc is None) or time.time() - t0 > limit)
                         and loop.quit())
    poll.start()
    loop.exec()
    return time.time() - t0


def wait_check(w, limit):
    """Until the memory check has finished."""
    loop, t0 = QEventLoop(), time.time()
    poll = QTimer(interval=100)
    poll.timeout.connect(lambda: (w._mcheck is None or time.time() - t0 > limit) and loop.quit())
    poll.start()
    loop.exec()
    return time.time() - t0


def main():
    if not (ROOT / "PS-DTFE").exists():
        print("SKIP: ./PS-DTFE is not built (make PS-DTFE)")
        return 1 if REQUIRED else 0
    qa = QApplication([])
    tmp = Path(tempfile.mkdtemp(prefix="gui_app_"))
    data = tmp / "fam root"                                   # a space, like an external disk's name
    repo_figs = rs.FIGURES_ROOT / "fields" / SIM
    try:
        sim = data / "GUITEST" / SIM
        for n in (50, 99):
            (sim / f"snapdir_{n:03d}").mkdir(parents=True)
        subprocess.run([sys.executable, str(ROOT / "tests" / "generate_ps_test_data.py"),
                        "--out", str(sim / "snapdir_099" / "combined_099.hdf5"), "--n", "24",
                        "--box", "100.0"], check=True, capture_output=True)
        shutil.copy(sim / "snapdir_099" / "combined_099.hdf5", sim / "snapdir_050" / "combined_050.hdf5")

        # (Exact, the default: its device and split the program's, as for any job on Automatic)
        spec = rs.RunSpec(data_root=str(data), sim=SIM, snapshots=[50, 99], grid=32, output_prefix="ps_gui")
        pipe = rs.PipelineSpec(sims=[SIM], nu=64, grid=32, figures_root=str(tmp / "figs"))
        w = A.MainWindow(spec, remember=False, pipeline=pipe, plots=rs.PlotSpec(sets=[]))
        w.show()
        qa.processEvents()

        _window(qa, w, spec)
        _form_widths(qa, w)
        seen, tick = _grids_run(w, sim)
        _slice_stack(qa, w, tmp, sim)
        _plots_run(qa, w)
        _pipeline_run(qa, w, sim)
        _pipeline_options(qa, w, tmp, sim, seen, tick)
        _data_download_merge(qa, w, tmp, data, seen, tick)
        _memory_check(qa, w, sim)
        _queue(qa, w, tmp, data, repo_figs, sim)
        new_user_features(qa, w, tmp, data, sim)
        launcher_run_log(qa, w, tmp)
        _stop(qa, w)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(repo_figs, ignore_errors=True)       # only the synthetic simulation's figures
    print("-" * 60)
    return summary(show_zero_skips=False)


def _window(qa, w, spec):
    """The main window: discovery, the command preview, the estimator switch and the snapshot ticks."""
    print("window:")
    check("simulation discovered in the per-family root",
          [w.sim_combo.itemText(i) for i in range(w.sim_combo.count())] == [SIM])
    check("both snapshots listed and ticked, none done yet",
          [(w.snap_list.item(i).data(0x0100), w.snap_list.item(i).checkState().value)
           for i in range(w.snap_list.count())] == [(50, 2), (99, 2)]
          and "done" not in w.snap_list.item(0).text())
    check("the command preview is the RunSpec's shell line", w.cmd_view.toPlainText() == spec.shell_line())
    check("Run is enabled for a valid spec", w.run_btn.isEnabled())
    w.dtfe_radio.setChecked(True)
    qa.processEvents()
    check("DTFE mode hides the Phase space group (empty for standard DTFE: hidden, not greyed), keeps the hi-res slice "
          "(it works with both estimators) and switches script",
          w.ps_group.isHidden() and w.slice_group.isEnabled() and not w.slice_group.isHidden()
          and "scripts/run_dtfe.sh" in w.cmd_view.toPlainText())
    w.ps_radio.setChecked(True)
    qa.processEvents()
    check("... and PS-DTFE shows it again", not w.ps_group.isHidden() and "scripts/run_ps_dtfe.sh" in w.cmd_view.toPlainText())
    w.snap_list.item(0).setCheckState(w.snap_list.item(0).checkState().Unchecked)
    w.snap_list.item(1).setCheckState(w.snap_list.item(1).checkState().Unchecked)
    qa.processEvents()
    check("no snapshots ticked blocks Run, with a neutral hint (not a red error)", not w.run_btn.isEnabled()
          and any(w.checks.item(i).text().startswith("→") and "tick the snapshots" in w.checks.item(i).text()
                  for i in range(w.checks.count()))
          and not any(w.checks.item(i).text().startswith("✖") for i in range(w.checks.count())))
    w._select_snaps("all")
    qa.processEvents()
    check("'All' re-ticks them and re-enables Run", w.spec.snapshots == [50, 99] and w.run_btn.isEnabled())


def _form_widths(qa, w):
    """Every tab's form fits its pane (the forms scroll only vertically; a wider one is cut off at the right edge):
    folded."""
    print("form widths:")
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtWidgets import QScrollArea
    from app_widgets import Collapsible
    size, tab = w.size(), w.tabs.currentIndex()
    w.resize(1100, 750)
    qa.processEvents()

    def too_wide(tabs, tag=""):
        out = []
        for i in tabs:
            w.tabs.setCurrentIndex(i)
            qa.processEvents()
            s = w.tabs.widget(i)
            if isinstance(s, QScrollArea) and s.widget().minimumSizeHint().width() > s.viewport().width():
                out.append(f"{tag}{w.tabs.tabText(i)} {s.widget().minimumSizeHint().width()} > {s.viewport().width()}")
        return out
    wide = too_wide(range(w.tabs.count()))
    import app_tabs as T
    from PySide6.QtWidgets import QComboBox
    sized = all(c.sizeAdjustPolicy() == QComboBox.AdjustToMinimumContentsLengthWithIcon
                for c in [w._shared(t, "run_mode") for t in T.RUN_TABS] + [w.o_prec])
    check("every tab's form fits its pane at 1100 px (no right edge cut off; the Machine use selector sized like the "
          "precision menu)", not wide and sized, "; ".join(wide))
    groups = w.findChildren(Collapsible)
    was_open, built, key = [g.is_open() for g in groups], rs.gpu_built, None
    rs.gpu_built = lambda *a, **k: False
    try:
        for g in groups:
            g.set_open(True)
        w.refresh()
        noted = all(w._shared(t, "runs_on").text() == "Runs on: the CPU (this build has no GPU)" for t in T.RUN_TABS)
        wide = too_wide(range(w.tabs.count()), "open, no GPU: ")
        w.tabs.setCurrentIndex(A.OWN)
        w.o_dim.setCurrentIndex(w.o_dim.findData(2))
        qa.processEvents()
        flat = (w.custom.dim == 2 and w.o_runs_on.text() == "Runs on: the CPU (the 2D programs have no GPU)"
                and w.o_grid_cells.text().startswith("²"))
        wide += too_wide([A.OWN], "open, 2D: ")
        w.o_dim.setCurrentIndex(w.o_dim.findData(3))
        rs.gpu_built = built
        # the longest line: a Custom job whose extra options give a GPU share, after a memory check of these settings
        # that reported the GPU (in the window's memory only, its record with the build, as app_check stores it)
        w.o_extra.setText("--gpu-share mixed")
        w.o_extra.editingFinished.emit()
        qa.processEvents()
        key = w.custom.memory_key()
        w.mem_results[key] = {("x", 0, None): {"predicted_gb": 1.0, "device": "gpu",
                                               "gpu_built": rs.job_gpu_built(w.custom)}}
        w.refresh()
        longest = w.o_runs_on.text()
        wide += too_wide([A.OWN], "open, the longest line: ")
        w.mem_results.pop(key, None)
    finally:
        rs.gpu_built = built
        w.mem_results.pop(key, None)
        w.o_extra.setText("")
        w.o_extra.editingFinished.emit()
        for g, on in zip(groups, was_open):
            g.set_open(on)
        w.refresh()
        qa.processEvents()
    check("... and with every group open on a build without the GPU (the grey 'Runs on' lines say so), with the "
          "longest 'Runs on' line (a Custom job whose extra options give a GPU share, after a memory check that "
          "reported the GPU, on a GPU build), the Custom tab in 2D too",
          groups and noted and flat and not wide and w.custom.dim == 3 and w.custom.extra_args == ""
          and ("(as the memory check reported, with their GPU share)" in longest) == rs.gpu_built("ps"),
          "; ".join(wide) or f"{len(groups)} groups, notes {noted}, 2D {flat}, {longest!r}")
    w.tabs.setCurrentIndex(A.TAB_NAMES.index("pipeline"))
    qa.processEvents()

    def rect(x):
        return QRect(x.mapTo(w, QPoint(0, 0)), x.size())
    lam = w.p_fields_box.lambda_spin
    check("Pipeline: the quality, grid and machine use have their own group; the grid row and the T-web threshold "
          "row do not overlap", not w.p_fields_box.isAncestorOf(w.p_grid) and not w.p_fields_box.isAncestorOf(w.p_quality)
          and not rect(w.p_grid).intersects(rect(lam)) and not rect(w.p_runs_on).intersects(rect(lam)),
          f"{rect(w.p_grid)} {rect(lam)}")
    w.resize(size)
    w.tabs.setCurrentIndex(tab)
    qa.processEvents()


def _grids_run(w, sim):
    """A real two-snapshot PS-DTFE run from the Run button: progress, log, exit summary and 'done' marks."""
    print("run:")
    seen = set()
    tick = QTimer(interval=20)
    tick.timeout.connect(lambda: w.proc is not None and seen.add((w.bar.value(), w.bar.maximum(),
                                                                   w.snap_label.text())))
    tick.start()
    # ... and every bar change as it happens: on a tiny run the last partition and the end of
    # the run can fall between two 20 ms samples (missed 8/8 once on Ubuntu)
    w.bar.valueChanged.connect(lambda v: w.proc is not None
                               and seen.add((v, w.bar.maximum(), w.snap_label.text())))
    w.run_btn.click()
    dt = wait_idle(w, 300)
    tick.stop()
    log = w.log.toPlainText()
    check(f"a real two-snapshot run finishes ({dt:.0f} s)", w.status.text() == "Finished", w.status.text())
    check("the exit summary is shown", w.snap_label.text() == "2 processed, 0 skipped, 0 failed.",
          w.snap_label.text())
    check("the partition bar reached 8/8", (8, 8) in {(v, m) for v, m, _ in seen}, str(sorted(seen)[-3:]))
    check("the snapshot counter stepped 1/2 -> 2/2",
          {"snapshot 1/2", "snapshot 2/2"} <= {s for _, _, s in seen})
    check("progress fragments kept out of the log, results kept in",
          "[partitions" not in log and log.count("processed successfully") == 2)
    check("both snapshots now marked done",
          all("done" in w.snap_list.item(i).text() for i in range(w.snap_list.count())))
    check("outputs written with the chosen prefix",
          all((sim / f"snapdir_{n:03d}" / "ps_gui.a_den").is_file() for n in (50, 99)))
    return seen, tick


def _slice_stack(qa, w, tmp, sim):
    """The Grids tab's Output: Slice stack: its own groups and rows, the stack tool's command per snapshot, the estimate;
    a REAL stack from the Run button (the slice bar, the stack on disk), the same job again (complete), other fields
    refused, the column copy after it; then back to the grid files."""
    print("slice stack:")
    w.tabs.setCurrentIndex(A.GRIDS)
    w.grid_combo.setCurrentText("16")
    w.output_pair.set_value("stack")
    qa.processEvents()
    s = w.spec
    check("Output: Slice stack shows the stack's fields (the stack tool's three ticked) in place of the Fields, Phase "
          "space and Hi-res slice groups, a grey line naming the stack folder; no output prefix, start over, scratch "
          "folder or memory check",
          s.is_stack() and s.stack_fields == ["density", "streams", "caustic"]
          and [n for n, cb in w.stack_checks.items() if cb.isChecked()] == ["density", "streams", "caustic"]
          and not w.stack_box.isHidden() and w.fields_box.isHidden() and w.ps_group.isHidden()
          and w.slice_group.isHidden() and not w.output_note.isHidden() and "exact_stack_z16x16" in w.output_note.text()
          and w.prefix_edit.isHidden() and w.so_check.isHidden() and w.scratch_edit.isHidden()
          and not w.tess_edit.isHidden() and w.mem_btn.isHidden(), w.output_note.text())
    cmd = w.cmd_view.toPlainText()
    check("the command is the stack tool's, one per ticked snapshot (exact, the grid, the stack's fields); the estimate "
          "gives the stack's size and the free disk",
          cmd.count("/lamina stack ") == 2 and "--snap 50" in cmd and "--snap 99" in cmd
          and "--method exact --grid 16 --fields density streams caustic" in cmd
          and w.estimate.text().startswith("slice stack 16³") and "free" in w.estimate.text()
          and w.run_btn.isEnabled(), cmd + " | " + w.estimate.text())
    w.snap_list.item(0).setCheckState(w.snap_list.item(0).checkState().Unchecked)     # snapshot 050 off
    w.tess_edit.setText(str(tmp / "stack cache"))        # (not the data root's: the Explore checks build that one)
    w.tess_edit.editingFinished.emit()
    qa.processEvents()
    seen = set()
    w.bar.valueChanged.connect(lambda v: w.proc is not None and seen.add((v, w.bar.maximum(), w.bar.format())))
    w.run_btn.click()
    dt = wait_idle(w, 300)
    folder = sim / "snapdir_099" / "exact_stack_z16x16"
    done = (folder / "done.u8").read_bytes() if (folder / "done.u8").is_file() else b""
    log = w.log.toPlainText()
    check(f"a real stack from the Run button finishes ({dt:.0f} s): the slice bar reached 16/16, every slice marked "
          "done, the tessellation cache in the folder the tab names",
          w.status.text() == "Finished" and (16, 16, "slices %v/%m") in seen and done == b"\x01" * 16
          and "16/16 slices written" in log and (tmp / "stack cache").is_dir(),
          f"{w.status.text()} {sorted(seen)[-2:]} {done!r}")
    qa.processEvents()
    lines = [w.checks.item(i).text() for i in range(w.checks.count())]
    check("... then the checks say it is complete: nothing to compute", any("is complete" in t for t in lines),
          " | ".join(lines))
    w.stack_checks["velocity"].setChecked(True)
    qa.processEvents()
    lines = [w.checks.item(i).text() for i in range(w.checks.count())]
    check("other fields than the stack folder holds: an error, Run off (the folder is never overwritten)",
          any("other fields (density, streams, caustic)" in t for t in lines) and not w.run_btn.isEnabled(),
          " | ".join(lines))
    w.stack_checks["velocity"].setChecked(False)
    w.stack_cols.setChecked(True)
    qa.processEvents()
    check("the column copy: a step after the stack ('lamina columns' on its folder), counted in the estimate",
          "/lamina columns " in w.cmd_view.toPlainText() and "column copy" in w.estimate.text()
          and [st.after for st in w.spec.steps()] == ["", "exact stack GUITEST-1-Dark 099"], w.cmd_view.toPlainText())
    w.run_btn.click()
    dt = wait_idle(w, 300)
    log = w.log.toPlainText()
    check(f"... run: the complete stack computes nothing, the copy is written ({dt:.0f} s)",
          w.status.text() == "Finished" and "nothing to do" in log
          and all((folder / f).is_file() for f in ("density.f32.cols", "streams.u16.cols", "caustic.u8.cols")),
          w.status.text() + " " + log[-400:])
    w.stack_cols.setChecked(False)
    # Point values: the group's other choice (the words of Explore's zoom), a stack of its own folder
    w.stack_method.set_value("point")
    qa.processEvents()
    pfolder = sim / "snapdir_099" / "pointeval_stack_z16x16"
    check("Point values in the stack group: the grey line names pointeval_stack_z16x16, the command '--method point'",
          w.spec.stack_method == "point" and "pointeval_stack_z16x16" in w.output_note.text()
          and "--method point --grid 16 --fields density streams caustic" in w.cmd_view.toPlainText()
          and w.run_btn.isEnabled(), w.output_note.text() + " | " + w.cmd_view.toPlainText())
    w.run_btn.click()
    dt = wait_idle(w, 300)
    pdone = (pfolder / "done.u8").read_bytes() if (pfolder / "done.u8").is_file() else b""
    check(f"... a real point stack from the Run button finishes ({dt:.0f} s): every slice marked done, the exact "
          "stack beside it untouched", w.status.text() == "Finished" and pdone == b"\x01" * 16
          and (folder / "done.u8").read_bytes() == b"\x01" * 16, w.status.text() + " " + w.log.toPlainText()[-400:])
    w.stack_method.set_value("exact")
    shutil.rmtree(pfolder, ignore_errors=True)
    w.tess_edit.setText("")
    w.tess_edit.editingFinished.emit()
    w.output_pair.set_value("grids")
    w.grid_combo.setCurrentText("32")
    w._select_snaps("all")
    qa.processEvents()
    shutil.rmtree(folder, ignore_errors=True)
    shutil.rmtree(tmp / "stack cache", ignore_errors=True)
    check("back to the grid files: the Fields, Phase space and Hi-res slice groups, the prefix row, the memory check and "
          "the run script's command again",
          not w.spec.is_stack() and not w.fields_box.isHidden() and not w.ps_group.isHidden()
          and not w.slice_group.isHidden() and w.stack_box.isHidden() and w.output_note.isHidden()
          and not w.prefix_edit.isHidden() and not w.mem_btn.isHidden()
          and w.cmd_view.toPlainText() == w.spec.shell_line() and w.spec.grid == 32 and w.spec.snapshots == [50, 99])


def _plots_run(qa, w):
    """A real plot run per snapshot from the Plots tab, its figures in the browser, the Figures menu."""
    print("plots:")
    w.tabs.setCurrentIndex(A.PLOTS)
    qa.processEvents()
    marks = lambda: ["grids" in w.snap_list.item(i).text() for i in range(w.snap_list.count())]  # noqa: E731
    check("the default prefix finds no grids (the run wrote 'ps_gui')", marks() == [False, False])
    check("no figure set ticked blocks Run", not w.run_btn.isEnabled())
    w.fig_list.item(0).setCheckState(w.fig_list.item(0).checkState().Checked)     # Field slice maps
    w.pl_method.setCurrentIndex(w.pl_method.findData("ps"))
    w.pl_prefix.setText("ps_gui")
    w.pl_prefix.editingFinished.emit()
    qa.processEvents()
    check("... the 'ps_gui' prefix marks both snapshots as having grids", marks() == [True, True])
    steps = w.plots.steps()
    check("one plot_PS_DTFE.py call per snapshot, with estimator and prefix",
          [st.argv[2:] for st in steps] == [["--sim", SIM, "--snap", str(n), "--estimator", "ps", "--prefix",
                                             "ps_gui"] for n in (50, 99)]
          and all(st.env["MPLBACKEND"] == "Agg" and st.env["DTFE_SIM"] == SIM for st in steps),
          str([st.argv[2:] for st in steps]))
    check("the preview lists both commands", w.cmd_view.toPlainText() == rs.script_text(steps))
    w.run_btn.click()
    dt = wait_idle(w, 300)
    n_figs = w.figures.list.count()
    check(f"both plot steps succeed ({dt:.0f} s)", w.status.text() == "Finished"
          and w.snap_label.text() == "2/2 steps OK", f"{w.status.text()} | {w.snap_label.text()}")
    check("the figures they wrote are listed and the browser is shown",
          n_figs > 0 and w.results.currentWidget() is w.figures
          and w.results.tabText(w.results.indexOf(w.figures)) == f"Figures ({n_figs} new)"
          and all(SIM in w.figures.list.item(i).text() for i in range(n_figs)), f"{n_figs} figures")
    check("the first figure is previewed", w.figures.preview.pixmap() is not None
          and not w.figures.preview.pixmap().isNull())
    check("the Figures menu can open or reveal the selected figure, like the buttons",
          w.fig_open_action.isEnabled() and w.fig_reveal_action.isEnabled()
          and w.fig_mode_actions[0].isChecked())
    w.results.setCurrentIndex(w.results.indexOf(w.log))
    qa.processEvents()
    check("... but not while the browser is off screen", not w.fig_open_action.isEnabled()
          and not w.fig_reveal_action.isEnabled() and w.fig_refresh_action.isEnabled())
    w.fig_mode_actions[1].trigger()               # Figures > All Figures
    qa.processEvents()
    check("Figures > All Figures brings the browser up, listing every figure",
          w.results.currentWidget() is w.figures and w.figures.mode.currentIndex() == 1
          and w.figures.list.count() >= n_figs and w.fig_open_action.isEnabled())
    w.figures.mode.setCurrentIndex(0)
    qa.processEvents()
    check("choosing in the drop-down ticks the menu's choice", w.fig_mode_actions[0].isChecked()
          and not w.fig_mode_actions[1].isChecked() and w.figures.list.count() == n_figs)
    w.results.setCurrentIndex(w.results.indexOf(w.log))
    w.fig_refresh_action.trigger()                # Figures > Refresh Figures
    qa.processEvents()
    check("Figures > Refresh Figures brings the browser up too",
          w.results.currentWidget() is w.figures and w.figures.list.count() == n_figs)


def _pipeline_run(qa, w, sim):
    """The Pipeline tab: a plan-only run, then the two steps of the real pipeline."""
    print("pipeline:")
    w.tabs.setCurrentIndex(A.PIPELINE)
    qa.processEvents()
    check("the pipeline tab disables the snapshot list and plans both snapshots",
          not w.snap_list.isEnabled() and f"{SIM}: 2 of 2 snapshots to compute" in w.estimate.text(),
          w.estimate.text())
    w.p_plan.setChecked(True)
    qa.processEvents()
    check("plan only: one DRY_RUN step, no render", len(w.pipe.steps()) == 1
          and w.pipe.steps()[0].env.get("DRY_RUN") == "1" and not w.p_render.isEnabled())
    w.run_btn.click()
    wait_idle(w, 60)
    check("the plan announces both snapshots and computes nothing",
          w.status.text() == "Finished" and "run_ps_dtfe.sh" in w.log.toPlainText()
          and not (sim / "hires_plane_z64.bin").exists(), w.status.text())
    w.p_plan.setChecked(False)
    qa.processEvents()
    check("the real pipeline is two steps: pipeline, then plot_pointeval.py on its own plane",
          [st.label for st in w.pipe.steps()] == [f"run_ps_pipeline.sh {SIM}", f"plot_pointeval.py {SIM}"]
          and str(sim / "hires_plane_z64.json") in w.pipe.steps()[1].argv)


def _pipeline_options(qa, w, tmp, sim, seen, tick):
    """The Pipeline tab's options in its environment, render step, estimate and memory check; a real run."""
    print("pipeline options:")
    # the caustic classes are on by default (run_ps_dtfe.sh's default, the production runs'), so the
    # cusps box is enabled (unticked) from the start; Exact (the default), the device the program's
    check("the run options show the scripts' defaults; cusps wait for caustics, the slab and projection for planes",
          w.p_quality.value() == "exact" and w.pipe.quality == "exact"
          and w.pipe.mode().gpu is (False if rs.favor_applies(w.pipe) else None)    # (Accuracy: the CPU)
          and w.p_ca.isChecked()
          and w.p_cu.isEnabled() and not w.p_cu.isChecked() and w.p_planes.value() == 1
          and not w.p_thick.isEnabled() and w.p_super.value() == 1 and not w.p_rproject.isEnabled()
          and w.p_render_box.isEnabled() and w.p_rsmoothd.value() == rs.POINTEVAL_DERIVATIVE_SMOOTH)
    w.p_quality.button("fast").setChecked(True)          # Fast: the sampled deposit, its count in the environment below
    qa.processEvents()
    check("... Fast is the sampled deposit at its one count (no control for it)", w.pipe.quality == "fast"
          and w.pipe.mode().deposit == "sampled" and w.pipe.command()[1]["SUBSAMPLES"] == "1"
          and w.p_quality_note.text() == rs.QUALITY_TEXT["ps"]["fast"])
    w.p_ca.setChecked(True)
    w.p_cu.setChecked(True)
    w.p_planes.setValue(4)
    qa.processEvents()
    texts = lambda: [w.checks.item(i).text() for i in range(w.checks.count())]  # noqa: E731
    check("a handful of planes warns of ghosting; cusps do not warn on Automatic (only a Device GPU set in Advanced "
          "does: they are a CPU-deposit pass)",
          any("ghosts" in t for t in texts()) and not any("cusps" in t for t in texts()), str(texts()))
    check("the Checks list says what Fast leaves out: the stream-average derivatives (the production fields hold "
          "divergence and shear), the caustic classes per sample point",
          "ℹ  Fast: PS-DTFE's velocity derivatives are the stream average" in texts()
          and "ℹ  Fast with caustics: the classes are recorded per sample point; some fold cells show none" in texts(),
          str(texts()))
    w.p_planes.setValue(16)
    w.p_thick.setValue(3.0)
    w.p_super.setValue(2)
    w.p_rfields.setText("density, streams")
    w.p_rfields.editingFinished.emit()
    w.p_rproject.setCurrentIndex(w.p_rproject.findData("slab"))
    w.p_rfixed.setChecked(True)
    qa.processEvents()
    env = w.pipe.command()[1]
    st = w.pipe.steps()

    def _maps(argv):        # the words after '--maps' up to the next option: the whole list, not a prefix of it
        out = []
        for t in argv[argv.index("--maps") + 1:]:
            if t.startswith("--"):
                break
            out.append(t)
        return out
    check("the options reach the pipeline's environment, the render step and the estimate",
          w.p_cu.isEnabled() and w.p_thick.isEnabled() and w.p_rproject.isEnabled()
          and [env[k] for k in ("PS_CAUSTICS", "PS_CAUSTIC_CUSPS", "DTFE_GPU", "SUBSAMPLES", "PLANES", "THICKNESS",
                                "SUPERSAMPLE")] == ["1", "1", "auto", "1", "16", "3", "2"]
          and _maps(st[1].argv) == ["density", "streams"]
          and st[1].argv[st[1].argv.index("--project") + 1] == "slab" and "--fixed-range" in st[1].argv
          and "× 16 planes" in w.estimate.text() and f"{16 * 64 * 64 * 4 / 1e6:.1f}M points" in w.estimate.text(),
          f"{env} | {st[1].argv} | {w.estimate.text()}")
    mstep = w.pipe.check_step(SIM, [99], 64)
    check("the memory check of these settings carries them, sized by the planned points, no -m (the program picks the "
          "device)",
          "-m" not in mstep.argv and mstep.env["DTFE_GPU"] == "auto" and mstep.env["PS_CAUSTICS"] == "1"
          and mstep.env["SUBSAMPLES"] == "1"
          and mstep.env.get("DTFE_AUTO_PTS_N") == str(16 * 64 * 64 * 4), f"{mstep.argv} {mstep.env}")
    check("at 16 planes the ghosting warning is gone", not any("ghosts" in t for t in texts()), str(texts()))
    w.p_ca.setChecked(False)
    qa.processEvents()
    check("unticking caustics greys the (still ticked) cusps box without blocking the run",
          not w.p_cu.isEnabled() and w.p_cu.isChecked() and not w.pipe.caustic_cusps
          and not any("cusps" in t for t in texts()), str(texts()))
    w.p_ca.setChecked(True)
    qa.processEvents()
    check("... and ticking it again brings the cusps back", w.pipe.caustic_cusps and w.p_cu.isEnabled())
    w.p_quality.button("exact").setChecked(True)
    qa.processEvents()
    penv = w.pipe.command()[1]
    acc = rs.favor_applies(w.pipe)                      # a GPU build: Accuracy, the default, pins the CPU
    check("Exact: the exact deposit (no sample count), the device the program's (DTFE_GPU=auto; on a GPU build "
          "Accuracy's CPU, DTFE_GPU=0); the grey lines say what it is and where it runs",
          w.pipe.quality == "exact" and w.pipe.mode().gpu is (False if acc else None)
          and penv["DTFE_EXACT_AVERAGE"] == "1"
          and penv["SUBSAMPLES"] == "" and penv["DTFE_GPU"] == ("0" if acc else "auto")
          and w.p_quality_note.text() == rs.QUALITY_TEXT["ps"]["exact"]
          and w.p_runs_on.text() == rs.runs_on_text(w.pipe, w.mem_results)
          and not any("Fast" in t for t in texts()), str(penv))
    for cb in (w.p_ca, w.p_cu, w.p_rfixed):
        cb.setChecked(False)
    w.p_quality.button("fast").setChecked(True)
    w.p_planes.setValue(1)
    w.p_super.setValue(1)
    w.p_rfields.setText("")
    w.p_rfields.editingFinished.emit()
    w.p_rproject.setCurrentIndex(0)
    qa.processEvents()
    check("back at the earlier options (Fast, the program's device): the same two steps",
          [st.label for st in w.pipe.steps()] == [f"run_ps_pipeline.sh {SIM}", f"plot_pointeval.py {SIM}"]
          and w.pipe.command()[1]["DTFE_GPU"] == "auto" and w.pipe.planes == 1
          and w.pipe.render_fields == "")
    seen.clear()
    tick.start()
    w.run_btn.click()
    dt = wait_idle(w, 600)
    tick.stop()
    check(f"pipeline + render succeed ({dt:.0f} s)", w.status.text() == "Finished", w.status.text())
    check("the pipeline's snapshot plan drove the counter (2 planned)",
          any(s.endswith("/2") for _, _, s in seen), str({s for _, _, s in seen}))
    check("slices written, and nothing left to compute",
          all((sim / f"snapdir_{n:03d}" / "ps_output.pts_den").is_file() for n in (50, 99))
          and f"{SIM}: 0 of 2 snapshots to compute" in w.estimate.text(), w.estimate.text())
    pe = rs.figures([tmp / "figs"])
    check("the point-evaluated figures are in the browser",
          len(pe) > 0 and w.figures.list.count() == len(pe), f"{len(pe)} on disk, {w.figures.list.count()} listed")


def _data_download_merge(qa, w, tmp, data, seen, tick):
    """The Data tab: download + merge through a fake wget, a short download and a failed one."""
    print("data (download + merge, with a fake wget -- no network):")
    fixtures, fakebin = tmp / "fixtures", tmp / "bin"
    for n in (50, 99):
        make_raw_chunks(fixtures / f"snapshot-{n}", n, chunks=2)
    fakebin.mkdir()
    (fakebin / "wget").write_text(FAKE_WGET.replace("@FIXTURES@", str(fixtures)))
    (fakebin / "wget").chmod(0o755)
    os.environ["PATH"] = f"{fakebin}:{os.environ['PATH']}"
    os.environ["TNG_API_KEY"] = SECRET
    (data / "GUIDL").mkdir()                       # an (empty) family folder for the new run
    w.tabs.setCurrentIndex(A.DATA)
    w.d_sim.setCurrentText(DL_SIM)
    w.d_sim.lineEdit().editingFinished.emit()
    qa.processEvents()
    rows = {w.d_table.item(r, 0).data(0x0100): r for r in range(w.d_table.rowCount())}
    check("the Data tab lists the redshift ladder for a simulation not on disk yet",
          {0, 50, 99} <= set(rows) and "(new folder)" in w.d_target.text()
          and w.d_target.text().startswith(f"GUIDL/{DL_SIM}")
          and w.d_target.toolTip().startswith(str(data / "GUIDL" / DL_SIM)), w.d_target.text())
    for n in (50, 99):
        w.d_table.item(rows[n], 0).setCheckState(w.d_table.item(rows[n], 0).checkState().Checked)
    qa.processEvents()
    check("download + merge of the ticked snapshots, as two steps",
          [st.label for st in w.data.steps()] == ["download snapshots 50 99", "merge snapshots 50 99"]
          and w.run_btn.isEnabled(), str([st.label for st in w.data.steps()]))
    check("the API key is on no command line", SECRET not in w.cmd_view.toPlainText()
          and all(SECRET not in " ".join(st.argv) + str(st.env) for st in w.data.steps()))
    seen.clear()
    tick.start()
    w.run_btn.click()
    dt = wait_idle(w, 120)
    tick.stop()
    sd = data / "GUIDL" / DL_SIM
    check(f"download + merge succeed ({dt:.0f} s)", w.status.text() == "Finished", w.status.text())
    check("the downloaded files were counted", any("4 files" in s for _, _, s in seen),
          str({s for _, _, s in seen}))
    check("the merge showed its chunk progress", (2, 2) in {(v, m) for v, m, _ in seen})
    check("both combined files verify against the header totals",
          all((sd / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5").is_file() for n in (50, 99))
          and w.log.toPlainText().count("Particles merged: [4096]") == 2
          and "MISMATCH" not in w.log.toPlainText(), w.log.toPlainText()[-600:])
    check("the key never reached the log", SECRET not in w.log.toPlainText())
    rows = {w.d_table.item(r, 0).data(0x0100): r for r in range(w.d_table.rowCount())}
    check("the table now shows them merged, chunks kept",
          all(w.d_table.item(rows[n], 2).text() == "merged (+2 chunks)" for n in (50, 99)))
    check("the new simulation appears in the shared simulation list",
          DL_SIM in [w.sim_combo.itemText(i) for i in range(w.sim_combo.count())])
    check("running it again has nothing left to do (merged items are never re-merged)",
          not w.run_btn.isEnabled() and w.data.steps() == [])
    # a download that stopped early: the fixture serves 2 chunks of a snapshot whose header promises 3
    make_raw_chunks(fixtures / "snapshot-67", 67, chunks=3)
    (fixtures / "snapshot-67" / "snap_067.2.hdf5").unlink()
    w.d_table.item(rows[67], 0).setCheckState(w.d_table.item(rows[67], 0).checkState().Checked)
    qa.processEvents()
    steps67 = w.data.steps()
    check("snapshot 67 ticked: download + merge, the merge chained to its download", [st.label for st in steps67]
          == ["download snapshots 67", "merge snapshots 67"] and steps67[1].after == "download snapshots 67",
          str([(st.label, st.after) for st in steps67]))
    (sd / "snapdir_067").mkdir(parents=True, exist_ok=True)
    (sd / "snapdir_067" / "combined_067.hdf5.partial").write_text("stale")       # a merge stopped half-way before
    w.run_btn.click()
    wait_idle(w, 120)
    st67 = rs.snapshot_state(sd, 67)
    check("2 of the header's 3 chunks: the merge step FAILS (it merged what was there and called it done)",
          w.status.text() == "Finished: 1 of 2 steps failed", w.status.text())
    check("... no combined file, the chunks kept, the stale .partial gone and no new one",
          st67 == {"chunks": 2, "merged": False, "gc_chunks": 0, "gc_merged": False}
          and not list((sd / "snapdir_067").glob("*.partial")), str(st67))
    check("... the log names the missing chunk and the header's count",
          "snap_067.2.hdf5" in w.log.toPlainText() and "the header promises 3" in w.log.toPlainText(),
          w.log.toPlainText()[-500:])
    rows = {w.d_table.item(r, 0).data(0x0100): r for r in range(w.d_table.rowCount())}
    check("the table does not show it merged", "merged" not in w.d_table.item(rows[67], 2).text(),
          w.d_table.item(rows[67], 2).text())
    w.d_table.item(rows[67], 0).setCheckState(w.d_table.item(rows[67], 0).checkState().Unchecked)
    qa.processEvents()
    # a download that fails outright (no fixture: the fake wget exits 8): the merge is skipped, not run on nothing
    w.d_table.item(rows[33], 0).setCheckState(w.d_table.item(rows[33], 0).checkState().Checked)
    qa.processEvents()
    w.run_btn.click()
    wait_idle(w, 120)
    log33 = w.log.toPlainText()
    check("a failed download: its merge step is skipped and counted failed (half a download is never merged)",
          w.status.text() == "Finished: 2 of 2 steps failed" and "merge snapshots 33: skipped, 'download snapshots 33' failed" in log33
          and "Error downloading snapshot-33" in log33 and not rs.snapshot_state(sd, 33)["merged"],
          f"{w.status.text()} | {log33[-400:]}")
    w.d_table.item(rows[33], 0).setCheckState(w.d_table.item(rows[33], 0).checkState().Unchecked)
    qa.processEvents()
    os.environ.pop("TNG_API_KEY")


def _memory_check(qa, w, sim):
    """Check memory for PS-DTFE and standard-DTFE Grids jobs, and the Pipeline tab's adaptive plane size."""
    print("memory check:")
    (sim / "hires_plane_z64.bin").unlink(missing_ok=True)
    import numpy as np
    np.random.default_rng(3).uniform(0, 100, (64 * 64, 3)).tofile(sim / "slice_plane_z64.bin")
    w._fill_sim_dependent()                     # the window lists a simulation's planes when it loads it
    w.tabs.setCurrentIndex(A.GRIDS)
    w.sim_combo.setCurrentText(SIM)
    qa.processEvents()
    w._select_snaps("all")
    w.prefix_edit.setText("ps_mem")
    w.prefix_edit.editingFinished.emit()
    w.grid_combo.setCurrentText("32")
    w.plane_combo.setCurrentIndex(w.plane_combo.findData(str(sim / "slice_plane_z64.bin")))
    qa.processEvents()
    check("the slice is selected", w.spec.slice_plane.endswith("slice_plane_z64.bin"), w.spec.slice_plane)
    lines = lambda: [w.checks.item(i).text() for i in range(w.checks.count())]  # noqa: E731
    check("an unchecked slice run says memory is not checked yet",
          any("memory not checked" in t for t in lines()), str(lines()))
    check("'Check memory' is offered for a PS grids run, in the window and in the Run menu",
          w.mem_btn.isEnabled() and w.mem_action.isEnabled() and w.mem_action.text() == "Check Memory")
    w.mem_btn.click()
    wait_check(w, 120)
    check("the check reports every snapshot fits", any(t.startswith("✔") and "memory: all 2 snapshots fit" in t
                                                        for t in lines()), str(lines()))
    res = w.mem_results[w.spec.memory_key()]
    check("... from the binary's own report (partition, concurrency, prediction, budget)",
          {(SIM, 50, None), (SIM, 99, None)} <= set(res) and all("predicted_gb" in r and "budget_gb" in r
                                                                  for r in res.values()), str(res))
    rep = rs.reported_device(w.spec, w.mem_results)       # (the check names the device, not a share)
    check("... each report names the device the program picked (its header's device line), and the grey 'Runs on' "
          "line says it (a build without the GPU says so instead; PS-DTFE's Exact on a GPU build: the CPU under "
          "Accuracy, the default, and the CPU and the GPU together where the GPU is picked under Speed)",
          rep in ("cpu", "gpu") and all(r.get("device") == rep for r in res.values())
          and w.runs_on_note.text() == rs.runs_on_text(w.spec, w.mem_results)
          and w.runs_on_note.text() == (RUNS_ON_NO_GPU if not rs.gpu_built("ps")
                                        else RUNS_ON_ACCURACY if rs.favor_applies(w.spec)
                                        and w.spec.favor == "accuracy"
                                        else RUNS_ON_SPEED if rep == "gpu" and rs.favor_applies(w.spec)
                                        and w.spec.favor == "speed"
                                        else f"Runs on: the {rep.upper()} (as the memory check reported)"),
          f"{rep} {w.runs_on_note.text()}")
    os.environ["DTFE_MEM_BUDGET_GB"] = "0.0001"             # a machine far too small
    w.mem_action.trigger()                                    # this time from the menu
    check("Run > Check Memory starts the same check (the menu item then cancels it)",
          w._mcheck is not None and w.mem_action.text() == "Cancel Memory Check"
          and w.mem_btn.text() == "Cancel check")
    wait_check(w, 120)
    check("over the budget: a warning per snapshot, naming what lowers it",
          sum("over the" in t and "budget" in t and "smaller slice plane" in t for t in lines()) == 2, str(lines()))
    del os.environ["DTFE_MEM_BUDGET_GB"]
    w.grid_combo.setCurrentText("16")
    qa.processEvents()
    check("changed settings are not covered by the old check", any("memory not checked" in t for t in lines()))
    # standard DTFE too -- run_dtfe.sh AUTO_TUNE_REPORT=1 asks the standard binary's own tuner
    w.dtfe_radio.setChecked(True)
    w.plane_combo.setCurrentIndex(0)                         # no slice: a standard slice needs one triangulation
    qa.processEvents()
    check("'Check memory' is offered for a standard-DTFE grids run too",
          w.spec.estimator == "dtfe" and w.mem_btn.isEnabled() and w.mem_action.isEnabled())
    w.mem_btn.click()
    wait_check(w, 120)
    res = w.mem_results.get(w.spec.memory_key(), {})
    check("... and its report covers both snapshots, which fit", {(SIM, 50, None), (SIM, 99, None)} <= set(res)
          and any(t.startswith("✔") and "memory: all 2 snapshots fit" in t for t in lines()), str(lines()))
    check("... from run_dtfe.sh, writing nothing beside the data",
          not list((sim / "snapdir_099").glob("output.*")) and not list((sim / "snapdir_050").glob("output.*")),
          str(list((sim / "snapdir_099").glob("output.*"))))
    os.environ["DTFE_MEM_BUDGET_GB"] = "0.0001"
    w.mem_btn.click()
    wait_check(w, 120)
    check("... over the budget: a warning per snapshot with the standard run's own remedies (only what the tab can "
          "change: no padding, which is the launcher's)",
          sum("over the" in t and "budget" in t and "(fewer fields or a scratch directory lower it)" in t
              and "slice plane" not in t and "padding" not in t for t in lines()) == 2, str(lines()))
    del os.environ["DTFE_MEM_BUDGET_GB"]
    w.ps_radio.setChecked(True)
    qa.processEvents()

    rs.ADAPTIVE_MIN_NU, min_nu = 64, rs.ADAPTIVE_MIN_NU      # small planes for a small box
    w.tabs.setCurrentIndex(A.PIPELINE)
    w.p_nu.setCurrentText("1024")
    w.p_grid.setCurrentText("32")
    w.p_prefix.setText("ps_mem")
    w.p_prefix.editingFinished.emit()
    w.p_render.setChecked(False)
    qa.processEvents()
    # Planes large enough that their points, not the tessellation, set the difference. The budget must sit between the
    # two sizes' SMALLEST possible footprints: the tuner splits a small particle set whose one domain does not fit.
    steps = {nu: w.pipe.check_step(SIM, [99], nu) for nu in (1024, 512)}

    def report(nu, budget=None):
        env = dict(os.environ, **steps[nu].env)
        if budget is not None:
            env["DTFE_MEM_BUDGET_GB"] = budget
        r = subprocess.run(steps[nu].argv, env=env, capture_output=True, text=True, cwd=str(ROOT))
        return rs.parse_reports(r.stdout).get(99, {})

    fixed = max(report(nu).get("fixed_gb", 0.) for nu in steps)
    outs = {nu: report(nu, f"{fixed + 0.01:.4f}").get("predicted_gb") for nu in steps}
    check("a larger plane needs more memory, even split as finely as the tuner goes",
          outs[1024] and outs[512] and outs[1024] - outs[512] > 0.05, str(outs))
    os.environ["DTFE_MEM_BUDGET_GB"] = f"{(outs[1024] + outs[512]) / 2:.4f}"
    w.p_adaptive.setChecked(True)
    qa.processEvents()
    check("adaptive without a check is refused", not w.run_btn.isEnabled()
          and any("run 'Check memory' first" in t for t in lines()), str(lines()))
    w.mem_btn.click()
    wait_check(w, 300)
    check("the check halves the plane where it does not fit, and plans the fitting size",
          w.pipe.plan.get(SIM) == {"050": 512, "099": 512} and w.run_btn.isEnabled(), str(w.pipe.plan))
    check("the pipeline then runs at that size, on those snapshots",
          [(st.env.get("NU"), st.env.get("SNAPS")) for st in w.pipe.steps()] == [("512", "50 99")],
          str([(st.env.get("NU"), st.env.get("SNAPS")) for st in w.pipe.steps()]))
    w.p_adaptive.setChecked(False)
    qa.processEvents()
    check("without Adaptive the over-budget size is a warning that names the size that fits",
          any("at 1024² needs" in t and "512² fits" in t for t in lines()), str(lines()))
    del os.environ["DTFE_MEM_BUDGET_GB"]
    rs.ADAPTIVE_MIN_NU = min_nu


def _queue(qa, w, tmp, data, repo_figs, sim):
    """The job queue: order, a failed job, resume, waiting for other runs and checks, restarts and saved states."""
    print("queue:")
    w.q_wait.setChecked(False)           # (a real DTFE run may be going on this machine)
    w.q_stop_on_fail.setChecked(True)
    w.tabs.setCurrentIndex(A.GRIDS)
    w.sim_combo.setCurrentText(SIM)
    qa.processEvents()
    w.prefix_edit.setText("ps_q1")
    w.prefix_edit.editingFinished.emit()
    w.grid_combo.setCurrentText("16")
    w._select_snaps("none")
    w.snap_list.item(0).setCheckState(w.snap_list.item(0).checkState().Checked)          # 050 only
    qa.processEvents()
    w.queue_btn.click()                                                                    # job 1: grids
    check("'Add to queue' queues the Grids job and shows the queue",
          len(w.queue) == 1 and w.queue[0].kind == "grids" and w.queue[0].state == "waiting"
          and w.results.currentWidget() is w.queue_tab and "050" in w.queue[0].title, str(w.queue))
    w.tabs.setCurrentIndex(A.PLOTS)
    qa.processEvents()
    w.pl_prefix.setText("ps_q1")                  # grids that job 1 has not written yet
    w.pl_prefix.editingFinished.emit()           # (snapshots shared with the Grids tab: 050)
    qa.processEvents()
    check("a plot of grids a queued job will write can be queued (a warning, not a refusal)",
          w.queue_btn.isEnabled())
    w.queue_btn.click()                                                                    # job 2: plots
    fields_item, core_item = w.fig_list.item(0), w.fig_list.item(len(rs.FIGURE_SETS) - 1)
    fields_item.setCheckState(fields_item.checkState().Unchecked)
    core_item.setCheckState(core_item.checkState().Checked)
    w.opt_widgets[("core", "mode")][1].setCurrentText("check")     # exits 1: no DTFE grids here
    qa.processEvents()
    w.queue_btn.click()                                                                    # job 3: fails
    core_item.setCheckState(core_item.checkState().Unchecked)
    fields_item.setCheckState(fields_item.checkState().Checked)
    w.opt_widgets[("fields", "pointeval_only")][1].setChecked(True)
    qa.processEvents()
    vmin_w, vmax_w = w.opt_widgets[("panels", "vmin")][1], w.opt_widgets[("panels", "vmax")][1]
    vmax_w.setValue(2.3e5)
    vmin_w.setValue(0.003)
    check("the panels' density limits hold real densities (TNG100 z=0 peaks at 2.3e5; voids go below 0.01; the "
          "default float box stopped at 1000 and 0.01)", vmax_w.value() == 2.3e5 and abs(vmin_w.value() - 0.003) < 1e-9,
          f"{vmin_w.value()} {vmax_w.value()}")
    vmax_w.setValue(0.0)
    vmin_w.setValue(0.0)
    check("Run > Add to Queue is offered like the button", w.queue_action.isEnabled())
    w.queue_action.trigger()                                                               # job 4, from the menu
    check("four jobs queued, all waiting", [j.state for j in w.queue] == ["waiting"] * 4
          and w.results.tabText(w.results.indexOf(w.queue_tab)) == "Queue (4 waiting)")
    titles = [j.title for j in w.queue]
    w.q_list.setCurrentRow(3)
    qa.processEvents()
    check("the Queue menu offers what the buttons offer for the selected (last) job",
          all(getattr(w, f"q_{k}_action").isEnabled() == getattr(w, f"q_{k}").isEnabled()
              for k in ("start", "up", "down", "remove", "clear"))
          and w.q_up_action.isEnabled() and not w.q_down_action.isEnabled()
          and w.q_start_action.text() == "Start Queue")
    w.q_up_action.trigger()                       # Queue > Move Job Up
    moved = [j.title for j in w.queue]
    w.q_down_action.trigger()                     # ... and back down
    check("Move Job Up / Down reorder the queue", moved == titles[:2] + [titles[3], titles[2]]
          and [j.title for j in w.queue] == titles, str(moved))
    check("the queue's options are ticked in the menu like on the tab",
          w.q_stop_on_fail_action.isChecked() and not w.q_wait_action.isChecked())
    w.q_wait_action.setChecked(True)
    check("... and ticking one in the menu ticks the tab's box (and back)", w.q_wait.isChecked())
    w.q_wait.setChecked(False)
    check("...", not w.q_wait_action.isChecked())
    w.results.setCurrentIndex(w.results.indexOf(w.log))
    qa.processEvents()
    check("with the Queue tab not on screen: no moving or removing, but the queue can start",
          not w.q_up_action.isEnabled() and not w.q_remove_action.isEnabled() and w.q_start_action.isEnabled())
    w.q_start_action.trigger()                    # Queue > Start Queue
    check("Queue > Start Queue starts it (its log comes up, as with the button)",
          w._queue_running and w.results.currentWidget() is w.log and not w.q_start_action.isEnabled())
    dt = wait_queue(w, 600)
    states = [j.state for j in w.queue]
    check(f"the queue runs in order and stops at the failed job ({dt:.0f} s)",
          states == ["done", "done", "failed", "waiting"] and "failed" in w.status.text(),
          f"{states} | {w.status.text()}")
    check("job 2 plotted the grids job 1 wrote",
          (sim / "snapdir_050" / "ps_q1.a_den").is_file()
          and len(rs.figures([repo_figs / "snap050"], since=w._figs_since)) > 0)
    log = w.log.toPlainText()
    check("one log for the whole queue, with a header per job",
          all(f"Queue job {k}/4" in log for k in (1, 2, 3)) and "Queue job 4/4" not in log)
    check("the failed job's note says how far it got, and how long it took",
          w.queue[2].note.startswith("0/1 steps OK, took ") and w.queue[2].note.endswith(" s"), w.queue[2].note)
    w.q_stop_on_fail.setChecked(False)
    qa.processEvents()
    check("the button offers to resume (and so does the menu)", w.q_start.text() == "Resume queue"
          and w.q_start.isEnabled() and w.q_start_action.text() == "Resume Queue" and w.q_start_action.isEnabled())
    w.q_start.click()
    wait_queue(w, 300)
    check("resumed: the last job ran too", [j.state for j in w.queue] == ["done", "done", "failed", "done"]
          and w.status.text().startswith("Queue finished"), w.status.text())

    orig_jobs = rs.running_jobs
    rs.running_jobs = lambda max_age=2.0: [(424242, "PS-DTFE")]     # pretend another run is going
    try:
        check("Queue > Clear Finished Jobs is offered for a finished queue", w.q_clear_action.isEnabled())
        w.q_clear_action.trigger()
        check("'Clear finished' empties a finished queue", w.queue == [] and not w.q_clear_action.isEnabled())
        w.q_wait.setChecked(True)
        w._wait_poll_ms = 200
        w.tabs.setCurrentIndex(A.GRIDS)
        w.prefix_edit.setText("ps_q2")
        w.prefix_edit.editingFinished.emit()
        qa.processEvents()
        w.queue_btn.click()
        w.q_start.click()
        loop = QEventLoop()
        QTimer.singleShot(1000, loop.quit)
        loop.exec()
        check("a grids job waits while another PS-DTFE runs",
              w.proc is None and w.queue[0].state == "waiting" and "waiting for PS-DTFE (pid 424242)"
              in w.status.text() and w.stop_btn.isEnabled(), w.status.text())
        w.stop_btn.click()
        check("Stop while waiting pauses the queue", not w._queue_running and w.status.text() == "Queue paused")
    finally:
        rs.running_jobs = orig_jobs
    w.q_wait.setChecked(False)
    w.q_start.click()
    wait_queue(w, 300)
    check("resumed once free, the job runs", w.queue[0].state == "done"
          and (sim / "snapdir_050" / "ps_q2.a_den").is_file(), w.queue[0].note)
    # a queued job never starts beside a memory check (it polls until the check is over), and a
    # Pipeline job that finds nothing to compute (a simulation folder without merged snapshots) fails:
    # run_ps_pipeline.sh exits 1 and the render chained to it is skipped, not run on nothing
    empty = data / "GUIEMPTY" / "GUIEMPTY-1-Dark"
    empty.mkdir(parents=True)
    ep = rs.PipelineSpec(data_root=str(data), sims=["GUIEMPTY-1-Dark"], nu=64, grid=32,
                         figures_root=str(tmp / "figs"))
    lab = [st.label for st in ep.steps()]
    w.queue.append(rs.QueuedJob.of("pipeline", ep))
    w._refresh_queue()
    poll_ms = w._wait_poll_ms
    w._wait_poll_ms, w._mcheck, w._queue_running = 100, {"proc": None}, True     # a check going on
    try:
        w._next_queued()
        spin(500)                                     # five polls
        held = (w.proc is None and w.queue[-1].state == "waiting"
                and w.status.text().startswith("Queue: waiting for the memory check to finish"))
        status_held = w.status.text()
    finally:
        w._mcheck = None
    check("a queued job waits while a memory check runs (no process started; it looks again)", held
          and not [e for lvl, e in ep.problems() if lvl == "error"], status_held)
    wait_queue(w, 60)                                 # the next poll starts it: nothing else calls _next_queued
    log = w.log.toPlainText()
    check("... the check over, it starts; finding no snapshot, the pipeline exits 1, the render is skipped and the "
          "job counts as failed", w.queue[-1].state == "failed" and w._results == [(lab[0], 1), (lab[1], 1)]
          and "!! nothing to compute" in log and w.queue[-1].note.startswith("0/2 steps OK")
          and f"!! {lab[1]}: skipped, '{lab[0]}' failed (run the job again)" in log,
          f"{w.queue[-1].state} {w._results} {log[-500:]}")
    shutil.rmtree(data / "GUIEMPTY")
    w._wait_poll_ms = poll_ms
    del w.queue[-1]
    w._refresh_queue()
    w._save_queue()

    ini = QSettings(str(tmp / "gui.ini"), QSettings.IniFormat)
    w2 = A.MainWindow(remember=True, settings=ini)
    w2.queue = [rs.QueuedJob.of("grids", w.spec), rs.QueuedJob.of("plots", w.plots)]
    w2.queue[1].state = "running"
    w2.q_wait.setChecked(False)
    w2._save_queue()
    w3 = A.MainWindow(remember=True, settings=QSettings(str(tmp / "gui.ini"), QSettings.IniFormat))
    check("the queue and its options survive a restart (a job left running comes back 'stopped')",
          [(j.kind, j.state) for j in w3.queue] == [("grids", "waiting"), ("plots", "stopped")]
          and w3.queue[0].spec == w.spec.to_dict() and not w3.q_wait.isChecked(),
          str([(j.kind, j.state) for j in w3.queue]))
    w2.close()
    w3.close()
    # a saved state whose jobs (the tabs' and a queued one) hold a key the launcher does not know and lack one it
    # knows: each job loads with the default for it (the quality: Exact), without an error, and is saved back without
    # the unknown key
    import json as _json
    odd = lambda job: dict({k: v for k, v in job.to_dict().items() if k != "quality"}, no_such_setting=1)  # noqa: E731
    ini = str(tmp / "gui_mig.ini")
    mig = QSettings(ini, QSettings.IniFormat)
    mig.setValue("spec", _json.dumps(odd(rs.RunSpec(data_root=str(data), estimator="dtfe"))))
    mig.setValue("pipeline", _json.dumps(odd(rs.PipelineSpec())))
    mig.setValue("custom", _json.dumps(odd(rs.CustomSpec(estimator="ps"))))
    queued = rs.QueuedJob.of("grids", rs.RunSpec(data_root=str(data), sim=SIM, snapshots=[99])).to_dict()
    queued["spec"] = odd(rs.RunSpec(data_root=str(data), sim=SIM, snapshots=[99]))
    mig.setValue("queue", _json.dumps([queued]))
    mig.sync()
    wm = A.MainWindow(remember=True, settings=QSettings(ini, QSettings.IniFormat))
    loaded = (wm.spec.quality, wm.pipe.quality, wm.custom.quality, wm.quality_pair.value(), wm.p_quality.value(),
              wm.o_quality.value())
    qjob = wm.queue[0] if wm.queue else None
    wm._save()
    saved = {k: _json.loads(QSettings(ini, QSettings.IniFormat).value(k)) for k in ("spec", "pipeline", "custom")}
    wm.close()
    check("a remembered state's jobs (the tabs' and a queued one): an unknown key is dropped (saved back without it) "
          "and a missing one takes its default (Exact, the Quality pairs too), without an error; the queued job's "
          "command builds",
          loaded == ("exact",) * 6 and qjob is not None and "no_such_setting" not in qjob.spec
          and qjob.build().command()[0][0].endswith("run_ps_dtfe.sh")
          and not any("no_such_setting" in v for v in saved.values())
          and all(v.get("quality") == "exact" for v in saved.values()), f"{loaded} {qjob and qjob.spec} {saved}")


def _stop(qa, w):
    """Run > Stop ends every process of a running job."""
    print("stop:")
    w.tabs.setCurrentIndex(A.GRIDS)
    qa.processEvents()
    w.quality_pair.button("exact").setChecked(True)  # Exact, the exact deposit at 256^3: a few seconds
    w.grid_combo.setCurrentText("256")
    w.prefix_edit.setText("ps_gui_stop")
    w.prefix_edit.editingFinished.emit()
    qa.processEvents()
    check("Run > Run is offered like the button, Stop is not (nothing running)",
          w.run_action.isEnabled() and not w.stop_action.isEnabled())
    w.run_action.trigger()                        # from the menu this time
    check("... and starts the run: now Stop is offered and Run is not",
          w.proc is not None and w.stop_action.isEnabled() and not w.run_action.isEnabled())
    pid = int(w.proc.processId())
    # poll for the binary rather than wait a fixed time: the run lasts only a few seconds, and a fixed wait could
    # sample the tree after it had exited
    names = []
    for _ in range(100):                          # up to 10 s
        spin(100)
        tree = A._descendants(pid)
        names = subprocess.run(["ps", "-o", "comm=", "-p", ",".join(map(str, tree))],
                               capture_output=True, text=True).stdout.split()
        if any(n.endswith("PS-DTFE") for n in names):
            break
    check("the run's process tree reaches the PS-DTFE binary",
          any(n.endswith("PS-DTFE") for n in names), str(names))
    w.stop_action.trigger()                       # Run > Stop
    wait_idle(w, 30)
    # a process takes a moment to die (tearing down GBs of memory in a VM: it was still 'R' at
    # the instant the shell exited, on Ubuntu), so allow the GUI's 5 s grace + its SIGKILL;
    # a ZOMBIE (state Z) has exited and only waits for its parent to collect it -- where PID 1
    # never does (a docker RUN shell), a killed orphan stays listed that way; it is not running
    deadline = time.time() + 10
    while True:
        rows = subprocess.run(["ps", "-o", "pid=,stat=,comm=", "-p", ",".join(map(str, tree))],
                              capture_output=True, text=True).stdout.splitlines()
        alive = [r.strip() for r in rows if r.split() and not r.split()[1].startswith("Z")]
        if not alive or time.time() > deadline:
            break
        loop = QEventLoop()
        QTimer.singleShot(250, loop.quit)       # keep the GUI's timers (its SIGKILL) running
        loop.exec()
    check("Stop ends every process of the run", not alive and w.status.text() == "Stopped",
          f"alive={alive} all={[r.strip() for r in rows]} status={w.status.text()}")


def spin(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def region_mean(x, r0, c0, r1, c1):
    """The slice's mean over the rectangle the test drags (image rows/cols -> plane cells, as the
    explore tab maps them), from the plane on screen now -- call it BEFORE the drag."""
    plane = x._plane
    n0, n1 = plane.shape
    rows = sorted((c0, c1))
    cols = sorted((n1 - 1 - r1, n1 - 1 - r0))
    return float(np.nanmean(plane[rows[0]:rows[1] + 1, cols[0]:cols[1] + 1]))


def zoom_command(x, *args):
    """x.exact_zoom_command, its temporary output folder (tempfile.mkdtemp(prefix=rs.ZOOM_DIR_PREFIX)) removed: these
    checks only read the command, and a folder left behind piles up in $TMPDIR at every run."""
    cmd, root, grid, edges = x.exact_zoom_command(*args)
    if cmd is not None and Path(root).parent.name.startswith(rs.ZOOM_DIR_PREFIX):
        shutil.rmtree(Path(root).parent, ignore_errors=True)
    return cmd, root, grid, edges


def wait_for(cond, limit):
    t0 = time.time()
    while not cond() and time.time() - t0 < limit:
        spin(100)
    return cond()


def new_user_features(qa, w, tmp, data, sim):
    import presets as P
    import setup_wizard as SW
    _layout(qa, w)
    _presets(qa, w, P)
    _machine_use(qa, w, P)
    _favor_and_grid_buttons(qa, w)
    demo, root, json = _custom_snapshot(qa, w, tmp, P)
    _runs(qa, w)
    x, s99, QTest = _explore(qa, w, tmp, sim, root)
    _map_axes(w, tmp, root, x)
    img = _figure_grid(qa, w, tmp, sim, json, x, s99)
    _zoom(qa, w, x, QTest, img)
    _zoom_progress(w, tmp, x, img)
    cmd, sq = _exact_zoom(w, tmp, x, img)
    _exact_zoom_partitioned(qa, w, tmp, demo, root, cmd, x, sq)
    two_d_gui(qa, w, tmp)                             # (Explore still alive: it shuts down next)
    x.shutdown()
    _failure_advice(qa, w, tmp)
    _setup_dialog(w, tmp, data, SW)
    _job_clock(qa, w, tmp, data, demo, root)


def _layout(qa, w):
    """The window's layout: tick boxes, painted tabs, field widths, no '--' in its texts, the commands box, menus."""
    print("layout:")
    views = (w.snap_list, w.d_table, w.p_sims, w.fig_list)
    check("every checkable list and table draws its own tick boxes (macOS draws only the current row's)",
          all(isinstance(v.itemDelegate(), A.CheckDelegate) for v in views))
    for i in range(A.EXPLORE):          # paint every tab: the delegate's drawing path runs
        w.tabs.setCurrentIndex(i)
        qa.processEvents()
        check(f"tab {i} paints", not w.grab().isNull())
    forms = w.findChildren(QFormLayout)
    check("every form lets its fields take the available width (paths are not squeezed)",
          forms and all(f.fieldGrowthPolicy() == QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
                        for f in forms), f"{len(forms)} forms")
    # the window's own words never contain '--' (flags live in the commands, which are exempt)
    def visible_texts():
        from PySide6.QtWidgets import (QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit,
                                       QListWidget, QTableWidget, QTabWidget, QWidget)
        exempt = {w.cmd_view, w.log, w.q_detail}
        out = []
        for wd in w.findChildren(QWidget):
            if wd in exempt:
                continue
            out.append(("tooltip", wd.toolTip()))
            out.append(("what's this", wd.whatsThis()))
            if isinstance(wd, (QLabel, QAbstractButton)):
                out.append(("text", wd.text()))
            if isinstance(wd, QGroupBox):
                out.append(("title", wd.title()))
            if isinstance(wd, QLineEdit):
                out.append(("placeholder", wd.placeholderText()))
            if isinstance(wd, QComboBox):
                out += [("item", wd.itemText(i)) for i in range(wd.count())]
                out += [("item tip", str(wd.itemData(i, 3) or "")) for i in range(wd.count())]
            if isinstance(wd, QListWidget):
                out += [("list", wd.item(i).text() + " " + wd.item(i).toolTip()) for i in range(wd.count())]
            if isinstance(wd, QTableWidget):
                out += [("cell", wd.item(r, c).text()) for r in range(wd.rowCount()) for c in range(wd.columnCount())
                        if wd.item(r, c) is not None]
            if isinstance(wd, QTabWidget):
                out += [("tab", wd.tabText(i) + " " + wd.tabToolTip(i)) for i in range(wd.count())]
        return [(k, t) for k, t in out if "--" in t]
    bad = []
    for i in range(A.EXPLORE + 1):
        w.tabs.setCurrentIndex(i)
        qa.processEvents()
        bad += visible_texts()
    w.dtfe_radio.setChecked(True)
    qa.processEvents()
    bad += visible_texts()
    w.ps_radio.setChecked(True)
    qa.processEvents()
    check("no '--' in any label, title, tooltip, What's This, placeholder, list, table or check message",
          not bad, str(bad[:5]))

    w.tabs.setCurrentIndex(A.DATA)
    qa.processEvents()
    f = w._data_form
    check("Data tab: the shared simulation and snapshot rows are hidden (one picker, the tab's own)",
          not f.isRowVisible(w.snap_list) and not f.isRowVisible(w.sim_combo) and f.isRowVisible(0))
    w.tabs.setCurrentIndex(A.GRIDS)
    qa.processEvents()
    check("Grids tab: shown again", f.isRowVisible(w.snap_list) and f.isRowVisible(w.sim_combo))
    check("the commands are hidden by default (title row too), but kept up to date",
          w.cmd_box.isHidden() and not w.show_cmds_action.isChecked()
          and w.cmd_view.toPlainText().startswith("DTFE_DATA_ROOT"))
    check("the menus can still export and copy them",
          w.export_action.isEnabled() and w.copy_action.isEnabled())
    file_menu = w.menuBar().actions()[0].menu()
    opened = []
    w.run_setup = lambda page=0: opened.append(page) or False     # (not the real, modal dialog)
    w.setup_action.trigger()
    del w.run_setup
    check("File > Setup… opens the setup dialog, kept in the File menu (not moved to the app menu)",
          opened == [0] and file_menu.actions()[0] is w.setup_action and w.setup_action.text() == "Setup…"
          and w.setup_action.menuRole() == QAction.MenuRole.NoRole)
    w.show_cmds_action.trigger()
    qa.processEvents()
    check("View > Show Commands shows them", not w.cmd_box.isHidden() and w.show_commands
          and w.cmd_title.text().startswith("Command"))
    w.cmd_hide.click()
    qa.processEvents()
    check("'Hide' hides them again and unticks the menu item",
          w.cmd_box.isHidden() and not w.show_cmds_action.isChecked() and not w.show_commands)
    check("the options' tooltips are the first sentence of the binary's own --full-help text (at most two lines), "
          "its whole text their What's This, in plain prose",
          w.ca_check.toolTip().startswith("PS-DTFE only") and tip_lines(w.ca_check.toolTip()) <= 2
          and w.ca_check.whatsThis().startswith("PS-DTFE only") and len(w.ca_check.whatsThis()) > 200
          and "--" not in w.ca_check.toolTip() + w.ca_check.whatsThis(), w.ca_check.toolTip())
    _polish(qa, w)


def _polish(qa, w):
    """The launcher."""
    print("polish:")
    import atexit
    import json as _json
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QAbstractButton, QComboBox, QGroupBox, QLabel, QWidget
    import app_tabs as T
    import presets as P
    from app_widgets import OPEN_KEY, ChoiceRadios, tip_lines

    def y_of(wd):
        return wd.mapTo(w, QPoint(0, 0)).y()
    tab0, tops = w.tabs.currentIndex(), []
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        qa.processEvents()
        tops.append((w.tab_bar.currentIndex(), y_of(w.tab_bar)))
    w.tab_bar.setCurrentIndex(A.PLOTS)
    qa.processEvents()
    followed = w.tabs.currentIndex() == A.PLOTS
    w.tabs.setCurrentIndex(A.GRIDS)
    qa.processEvents()
    check("the tab bar sits above the data panel, at the same height on every tab, and follows the tabs both ways "
          "(the tab widget's own bar hidden)",
          [t for t, _ in tops] == list(range(w.tabs.count())) and len({y for _, y in tops}) == 1 and followed
          and w.tab_bar.currentIndex() == A.GRIDS and w.tabs.tabBar().isHidden() and y_of(w.tab_bar) < y_of(w.root_edit)
          and [w.tab_bar.tabText(i) for i in range(w.tab_bar.count())]
          == [w.tabs.tabText(i) for i in range(w.tabs.count())]
          and w.tab_bar.tabToolTip(A.OWN) == w.tabs.tabToolTip(A.OWN), str(tops))
    check("Setup… sits in the data root's row", abs((y_of(w.setup_btn) + w.setup_btn.height() / 2)
                                                  - (y_of(w.root_edit) + w.root_edit.height() / 2)) < 6
          and w.setup_btn.text() == "Setup…")
    groups = [w._shared(t, "more") for t in T.RUN_TABS]
    check("the three run tabs' More groups start folded; folded, their fields stay in the form, not hidden themselves",
          all(g is not None and not g.is_open() and g.body.isHidden() and not g.summary.isHidden() for g in groups)
          and not any(x.isHidden() for x in (w.scratch_edit, w.so_check, w.p_tess, w.o_extra)))
    w.scratch_edit.setText(str(Path(tempfile.gettempdir()) / "scratch"))
    w.tess_edit.setText(str(Path(tempfile.gettempdir()) / "tess"))
    w.so_check.setChecked(True)
    w.o_extra.setText("--verbose")
    w.o_extra.editingFinished.emit()
    qa.processEvents()
    summ, own = w.more_group.summary_text(), w.o_more_group.summary_text()
    for edit in (w.scratch_edit, w.tess_edit, w.o_extra):
        edit.setText("")
    w.so_check.setChecked(False)
    w.o_extra.editingFinished.emit()
    qa.processEvents()
    check("... each with a one-line summary of what it holds",
          summ == f"prefix {w.spec.output_prefix} · grids on scratch disk · tessellation cache · start over"
          and own == "grids in RAM · extra options" and "--" not in summ
          and w.more_group.summary_text() == f"prefix {w.spec.output_prefix} · grids in RAM"
          and w.p_more_group.summary_text() == f"prefix {w.pipe.output_prefix} · grids in RAM"
          and w.more_group.summary.toolTip() == w.more_group.summary_text(), f"{summ!r} {own!r}")
    w.more_group.set_open(True)
    qa.processEvents()
    check("... and opens on a click: the fields show", w.more_group.is_open() and w.scratch_edit.isVisible()
          and not w.more_group.body.isHidden())
    w.more_group.set_open(False)
    folder = tempfile.mkdtemp(prefix="gui_sections_")
    atexit.register(shutil.rmtree, folder, True)
    ini = str(Path(folder) / "sections.ini")
    w1 = A.MainWindow(remember=True, settings=QSettings(ini, QSettings.IniFormat))
    w1.p_more_group.set_open(True)
    w1.close()
    saved = _json.loads(QSettings(ini, QSettings.IniFormat).value(OPEN_KEY, "{}"))
    w2 = A.MainWindow(remember=True, settings=QSettings(ini, QSettings.IniFormat))
    w3 = A.MainWindow(remember=False, settings=QSettings(ini, QSettings.IniFormat))
    check("an opened group is open again at the next start (one settings key); a window that does not remember "
          "starts folded", saved == {"pipeline.more": True} and w2.p_more_group.is_open()
          and not w2.more_group.is_open() and not w3.p_more_group.is_open(), str(saved))
    # a fresh window: on each run tab the Quality pair, Exact first and ticked, Fast second, on the row 'Quality',
    # the grey line of its estimator's Exact right below it; every job Exact
    pairs = [w3._shared(t, "quality") for t in T.RUN_TABS]

    def row_of(x):
        form = x.parentWidget().layout()
        return form.getWidgetPosition(x)[0]
    fresh = all(isinstance(pr, ChoiceRadios) and [b.text() for b in pr.radios] == ["Exact", "Fast"]
                and pr.layout().indexOf(pr.radios[0]) < pr.layout().indexOf(pr.radios[1])
                and pr.radios[0].isChecked() and not pr.radios[1].isChecked() and pr.value() == "exact"
                and [b.toolTip() for b in pr.radios] == [rs.QUALITY_TIP["exact"], rs.QUALITY_TIP["fast"]]
                and pr.parentWidget().layout().labelForField(pr).text() == P.LABELS["quality"]
                and row_of(w3._shared(t, "quality_note")) == row_of(pr) + 1
                for t, pr in zip(T.RUN_TABS, pairs))
    lines = [w3._shared(t, "quality_note").text() for t in T.RUN_TABS]
    check("a fresh window: each run tab has the Quality pair, Exact first and ticked, Fast second (their tips without "
          "a timing), the grey line of the estimator's Exact right below; every job Exact",
          fresh and (w3.spec.quality, w3.pipe.quality, w3.custom.quality) == ("exact",) * 3
          and lines == [rs.QUALITY_TEXT[w3.spec.estimator]["exact"], rs.QUALITY_TEXT[w3.custom.estimator]["exact"],
                        rs.QUALITY_TEXT["ps"]["exact"]], str(lines))
    w2.close()
    w3.close()
    # the shared groups are one table: each role a widget of the right kind on every tab that has it
    kinds = {r: type(w._shared("grids", r)) for r in T.SHARED_WIDGETS}
    check("the run tabs' shared widgets come from one table, under each tab's own names",
          all(w._shared(t, r) is None or type(w._shared(t, r)) is kinds[r] for t in T.RUN_TABS for r in T.SHARED_WIDGETS)
          and w.o_quality is w._shared("custom", "quality") and w.p_fields is w._shared("pipeline", "fields")
          and w._shared("custom", "start_over") is None and w._shared("custom", "prefix") is None
          and not w.fields_box.isAncestorOf(w.cu_check) and w.ps_group.isAncestorOf(w.cu_check)
          and w.ps_group.title() == P.LABELS["ps_options"] and w.o_ps_group.isAncestorOf(w.o_halo)
          and w.p_render_box.isAncestorOf(w.p_rfixed) and w.o_points_box.isAncestorOf(w.o_pstream)
          and w.o_more_group.isAncestorOf(w.o_extra))
    # the Quality pair on each run tab: switching it changes the grey line (the estimator's text) and the job only in
    # its quality, and the command exactly as the golden rule says: Exact today's default job (the exact cell
    # average), Fast today's sampled job (PS-DTFE at one point per cell axis), no device flag and DTFE_GPU=auto (the
    # program picks)
    keep = [type(j).from_dict(j.to_dict()) for j in (w.spec, w.pipe, w.custom)]
    w.custom = rs.CustomSpec(input_file=str(ROOT / "README.md"), input_type=111)       # (a text file: never read)
    w._load_into_widgets()
    w.refresh()
    got, bad = [], []
    for est in ("ps", "dtfe"):
        (w.ps_radio if est == "ps" else w.dtfe_radio).setChecked(True)
        (w.o_ps if est == "ps" else w.o_dtfe).setChecked(True)
        for q in rs.QUALITIES:
            before = [j.to_dict() for j in (w.spec, w.custom, w.pipe)]           # (the order of T.RUN_TABS)
            for t in T.RUN_TABS:
                w._shared(t, "quality").button(q).setChecked(True)
            qa.processEvents()
            for t, job, b in zip(T.RUN_TABS, (w.spec, w.custom, w.pipe), before):
                if t == "pipeline" and est == "dtfe":
                    continue
                bare = type(job).from_dict(b | {"quality": q})        # the same job with that quality, no window
                if t == "custom":                                       # (its command is the binary's argv alone)
                    argv, env = job.command(), job.run_env()
                    same = (argv, env) == (bare.command(), bare.run_env())
                else:
                    argv, env = job.command()
                    same = (argv, env) == bare.command()
                e = getattr(job, "estimator", "ps")
                dev = "0" if rs.favor_applies(job) and rs.job_favor(job) == "accuracy" else "auto"  # (Accuracy: CPU)
                same = same and job.to_dict() == dict(b, quality=q)
                if t == "grids":
                    flags = (("-e" in argv) == (q == "exact")
                             and (("-n" in argv and argv[argv.index("-n") + 1] == "1") == (q == "fast" and e == "ps"))
                             and "-m" not in argv and env.get("DTFE_GPU") == dev
                             and env.get("DTFE_EXACT_AVERAGE") == ("1" if q == "exact" else "0"))
                elif t == "pipeline":
                    flags = (env["DTFE_EXACT_AVERAGE"] == ("1" if q == "exact" else "0")
                             and env["SUBSAMPLES"] == ("" if q == "exact" else "1")
                             and env["DTFE_GPU"] == dev)
                else:
                    flags = (("--exact" in argv) == (q == "exact") and ("--sampled" in argv) == (q == "fast")
                             and ("--subsamples" in argv) == (q == "fast" and e == "ps")
                             and "--gpu" not in argv and env.get("DTFE_GPU") == dev)
                line = w._shared(t, "quality_note").text() == rs.QUALITY_TEXT[e][q]
                got.append((t, e, q, same, flags, line))
                if not (same and flags and line):
                    bad.append((t, e, q, same, flags, line, argv))
    w.ps_radio.setChecked(True)
    w.spec, w.pipe, w.custom = keep
    w._load_into_widgets()
    w.refresh()
    qa.processEvents()
    check("switching the Quality pair (Grids and Custom: both estimators; Pipeline: PS-DTFE) changes only the job's "
          "quality, the grey line to the estimator's text, and the command as the mode says: Exact -e / --exact, "
          "Fast the sampled average (PS-DTFE: -n 1 / --subsamples 1), no device flag and DTFE_GPU=auto (the program "
          "picks; on a GPU build PS-DTFE's Exact at Accuracy, the default, DTFE_GPU=0)",
          len(got) == 10 and not bad, str(bad[:2]))
    # the controls the two modes replaced are gone: no widget, label or window attribute of theirs is left
    old_names = ["deposit_combo", "o_deposit", "p_deposit", "nsub_spin", "o_nsub", "p_nsub", "gpu_check", "o_gpu",
                 "p_gpu", "vm_check", "o_vm", "p_vm", "vw_check", "o_vw", "p_vw", "ld_check", "o_ld", "p_ld", "fg_check",
                 "o_fg", "p_fg", "part_spin", "o_part", "p_part", "conc_spin", "o_conc", "p_conc", "pt_check", "o_pt",
                 "p_pt", "om_check", "o_om", "p_om", "prec_combo", "p_prec", "budget_spin", "o_budget", "p_budget",
                 "pc_combo", "o_pc", "p_pc", "o_sdens", "res_group", "o_res_group", "p_res_group", "adv_group",
                 "o_adv_group", "p_adv_group", "_deposit_kept", "_gpu_by_hand", "_gpu_auto_setting",
                 "_deposit_changed", "_estimator_switched", "_gpu_set_by_hand", "_gpu_auto_set", "_exact_device_text",
                 "_deposit_texts", "_tab_particles", "_run_mode_changed", "_resources_group", "_advanced_group"]
    left = [n for n in old_names if hasattr(w, n)]
    left += [n for n in ("NO_GPU", "NO_TBB", "_pts_conventions_combo", "PTS_CONVENTIONS_TIP") if hasattr(A, n)]
    left += [n for n in ("EXPERT_OPTIONS",) if hasattr(T, n)]
    left += [n for n in ("ADVANCED_SHORT", "noted_label") if hasattr(P, n)]
    # (row labels and group titles whole; the ticks' labels by a phrase of their own)
    whole = ("Cell average", "Partition", "Concurrent triangulations", "Memory budget", "Plane conventions",
             "Stream density", "Resources and output", "Advanced", "Grid and cell average", "Estimator and grid",
             "Phase-space options")
    phrases = ("sub-samples per axis", "Use the GPU", "Volume-weighted velocities", "Parallel triangulation",
               "Merge the partitions", "Linear density inside", "Gradient of the mean velocity",
               "Tetrahedron masses from the particles", "auto plan", "auto concurrency")
    texts = []
    for i in (A.GRIDS, A.OWN, A.PIPELINE):
        page = w.tabs.widget(i).widget()
        for wd in page.findChildren(QWidget):
            if isinstance(wd, (QLabel, QAbstractButton)):
                texts.append(wd.text())
            if isinstance(wd, QGroupBox):
                texts.append(wd.title())
            if isinstance(wd, QComboBox):
                texts += [wd.itemText(k) for k in range(wd.count())]
    found = sorted({t for t in texts if t in whole or any(ph in t for ph in phrases)})
    check("the controls the two modes replaced are gone: no attribute, helper, label or title of theirs on the window "
          "(the run tabs' widgets, the window's methods, the modules' tables)", not left and not found,
          f"{left} {found[:5]}")
    long_tips = []
    for i in range(A.EXPLORE):
        page = w.tabs.widget(i).widget()
        for wd in [page] + page.findChildren(QWidget):
            texts = [wd.toolTip()] + ([str(wd.itemData(k, 3) or "") for k in range(wd.count())]
                                      if isinstance(wd, QComboBox) else [])
            # (a folder shown whole -- the figures root, the data root's simulation folder -- is a location, not prose)
            long_tips += [t for t in texts if tip_lines(t) > 2 and str(rs.FIGURES_ROOT) not in t
                          and not (w.root_edit.text() and w.root_edit.text() in t)]
    check("every tooltip of the job tabs takes at most two lines (the long explanations are What's This)",
          not long_tips, str(long_tips[:2]))
    w.tabs.setCurrentIndex(tab0)
    qa.processEvents()


def _presets(qa, w, P):
    """The Grids tab's presets, and the Quality pair in the words of each estimator, kept across a switch."""
    print("presets:")
    combo = w._preset_grids[0]
    builtins = [combo.itemData(i) for i in range(1, combo.count()) if combo.itemData(i) in P.BUILTIN_PRESETS]
    check("three built-in presets, in this order: Quick look, Standard, Publication ('Exact deposit' gone: Exact is "
          "the default of every job)",
          builtins == ["Quick look", "Standard", "Publication"] == list(P.BUILTIN_PRESETS)
          and combo.findData("Exact deposit") < 0, str(builtins))
    combo.setCurrentIndex(combo.findData("Quick look"))
    w._apply_preset("grids")
    qa.processEvents()
    check("'Quick look' sets 128^3 and density + velocity in the form and the command",
          w.spec.grid == 128 and w.spec.fields == ["density_a", "velocity_a"] and w.grid_combo.currentText() == "128"
          and "-g 128" in w.cmd_view.toPlainText() and w._preset_grids[2].text() != "")
    check("... and its quality, Fast, on the Quality pair (the preset's cell average); the device is the program's "
          "pick, the grey line says so",
          w.spec.quality == "fast" and w.quality_pair.value() == "fast"
          and w.spec.mode().gpu is None and w.runs_on_note.text() == rs.runs_on_text(w.spec, w.mem_results)
          and w.runs_on_note.text() == (RUNS_ON_PICKS if rs.gpu_built("ps") else RUNS_ON_NO_GPU),
          w.runs_on_note.text())
    # standard DTFE: the same pair is its cell average (run_dtfe.sh -e = the exact one), with its own grey line; the
    # choice stays as it is across an estimator switch (Exact and Fast mean the same for both)
    def dtfe_e(text):
        return any("run_dtfe.sh" in ln and " -e " in ln + " " for ln in text.splitlines())
    w.quality_pair.button("exact").setChecked(True)
    w.dtfe_radio.setChecked(True)
    qa.processEvents()
    check("standard DTFE, Exact: its exact cell average, -e and DTFE_EXACT_AVERAGE=1 on the run_dtfe.sh line, the grey "
          "line 'The exact cell average.'",
          w.quality_pair.isEnabled() and w.spec.estimator == "dtfe" and w.spec.quality == "exact"
          and w.quality_note.text() == rs.QUALITY_TEXT["dtfe"]["exact"]
          and dtfe_e(w.cmd_view.toPlainText()) and "DTFE_EXACT_AVERAGE=1" in w.cmd_view.toPlainText(),
          w.cmd_view.toPlainText())
    w.quality_pair.button("fast").setChecked(True)
    qa.processEvents()
    check("... Fast: the Monte-Carlo average, DTFE_EXACT_AVERAGE=0 and no -e; its grey line says the derivatives stay "
          "exact",
          w.spec.quality == "fast" and "DTFE_EXACT_AVERAGE=0" in w.cmd_view.toPlainText()
          and not dtfe_e(w.cmd_view.toPlainText()) and w.quality_note.text() == rs.QUALITY_TEXT["dtfe"]["fast"],
          w.cmd_view.toPlainText())
    w.ps_radio.setChecked(True)
    qa.processEvents()
    cmd = w.cmd_view.toPlainText()
    check("... and back on PS-DTFE the choice stays Fast: the sampled deposit at its one count (-n 1, no -e), the grey "
          "line PS-DTFE's",
          w.spec.estimator == "ps" and w.spec.quality == "fast" and w.quality_pair.value() == "fast"
          and " -n 1 " in cmd and not any("run_ps_dtfe.sh" in ln and " -e " in ln + " " for ln in cmd.splitlines())
          and w.quality_note.text() == rs.QUALITY_TEXT["ps"]["fast"], cmd)
    w.quality_pair.button("exact").setChecked(True)
    qa.processEvents()
    w.user_presets["mine"] = P.capture(w.spec)
    w._fill_presets("grids")
    check("a saved preset is offered next to the built-in ones, with the quality",
          combo.findData("mine") > len(P.BUILTIN_PRESETS) - 1 and w.user_presets["mine"].get("quality") == "exact")
    combo.setCurrentIndex(combo.findData("mine"))
    w._delete_preset("grids")
    check("... and can be deleted", combo.findData("mine") < 0 and "mine" not in w.user_presets)


def _machine_use(qa, w, P):
    """The machine use on the three run tabs: the selector after the grid row, the grey 'Runs on' line right below it,
    its texts, the spec, the command; a preset leaves it alone. Ends where it began: balanced everywhere, the Grids
    tab on PS-DTFE's Exact."""
    print("machine use:")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QComboBox
    import app_tabs as T
    combos = [w._shared(t, "run_mode") for t in T.RUN_TABS]
    lines = [w._shared(t, "runs_on") for t in T.RUN_TABS]

    def placed(combo, line):                # the quality group's form: the grid row, the selector, its grey line
        form = combo.parentWidget().layout()
        row = form.getWidgetPosition(combo)[0]
        above = form.itemAt(row - 1, QFormLayout.LabelRole)
        if combo is w.run_mode_combo:       # (the Grids tab: its Output row and grey line between)
            out = form.itemAt(row - 2, QFormLayout.LabelRole)
            if not (form.itemAt(row - 1, QFormLayout.FieldRole).widget() is w.output_note
                    and out.widget().text() == "Output" and form.labelForField(w.output_pair) is out.widget()):
                return False
            above = form.itemAt(row - 3, QFormLayout.LabelRole)
        return (form.getWidgetPosition(line)[0] == row + 1 and form.labelForField(combo).text() == "Machine use"
                and above is not None and above.widget() is not None and above.widget().text() == "Grid")
    tips = [str(c.itemData(i, Qt.ToolTipRole) or "") for c in combos for i in range(c.count())]
    check("the Machine use selector sits below the grid row on the Grids (its Output row between), Custom snapshot and "
          "Pipeline tabs, its grey "
          "'Runs on' line right below it: one kind of widget, the three modes in order, balanced at the start, each "
          "item with its tip (at most two lines, no '--'); the tooltip the first sentence of the binary's own help",
          all(isinstance(c, QComboBox) and placed(c, ln) for c, ln in zip(combos, lines))
          and all([c.itemData(i) for i in range(c.count())] == list(rs.RUN_MODES) and c.currentData() == "balanced"
                  for c in combos)
          and tips == [rs.RUN_MODE_TEXT[m][1] for m in rs.RUN_MODES] * 3
          and all(tip_lines(t) <= 2 and "--" not in t for t in tips)
          and all("--" not in c.itemText(i) for c in combos for i in range(c.count()))
          and all(c.toolTip() == P.short_tooltip("run_mode") and tip_lines(c.toolTip()) <= 2 for c in combos)
          and combos[0].toolTip().startswith("How hard the run may lean on the machine"),
          f"{combos[0].toolTip()!r} {tips[:1]}")
    dt_gpu, ps_gpu = rs.gpu_built("dtfe"), rs.gpu_built("ps")
    w.tabs.setCurrentIndex(A.GRIDS)
    w.dtfe_radio.setChecked(True)
    w.quality_pair.button("fast").setChecked(True)             # standard DTFE's Fast: the Monte-Carlo average
    qa.processEvents()
    start = (w.spec.mode().gpu, w.runs_on_note.text(), rs.runs_on_text(w.spec, w.mem_results))
    w.run_mode_combo.setCurrentIndex(w.run_mode_combo.findData("performance"))
    qa.processEvents()
    perf = (w.spec.run_mode, w.spec.mode().gpu, w.runs_on_note.text(), rs.shell(*w.spec.command()))
    w.run_mode_combo.setCurrentIndex(w.run_mode_combo.findData("gentle"))
    qa.processEvents()
    gentle = (w.spec.run_mode, w.spec.mode().gpu, w.runs_on_note.text(), rs.shell(*w.spec.command()))
    auto = lambda built: RUNS_ON_PICKS if built else RUNS_ON_NO_GPU      # noqa: E731
    check("Grids: a new machine use reaches the spec and the command (DTFE_RUN_MODE); standard DTFE's Fast names no "
          "device in any machine use (no -m; the grey line says the program picks)",
          start[0] is None and start[1] == start[2] == auto(dt_gpu)
          and perf[:3] == ("performance", None, auto(dt_gpu)) and " DTFE_RUN_MODE=performance " in f" {perf[3]} "
          and (" -m " in f" {perf[3]} ") is False
          and gentle[:3] == ("gentle", None, auto(dt_gpu)) and (" -m " in f" {gentle[3]} ") is False
          and " DTFE_RUN_MODE=gentle " in f" {gentle[3]} ", f"{start} {perf[:3]} {gentle[:3]}")
    w.ps_radio.setChecked(True)
    w.quality_pair.button("exact").setChecked(True)
    w.run_mode_combo.setCurrentIndex(w.run_mode_combo.findData("performance"))
    qa.processEvents()
    mixed = (w.spec.mode().gpu, w.runs_on_note.text(), rs.shell(*w.spec.command()), w.runs_on_note.toolTip())
    check("PS-DTFE's Exact in performance: on a GPU build at Accuracy, the default, the CPU alone (DTFE_GPU=0; the grey "
          "line says so, no tooltip), elsewhere the program picks the device; its job passes GPU_SHARE=auto and "
          "DTFE_RUN_MODE=performance",
          mixed[0] is (False if ps_gpu else None) and mixed[1] == (RUNS_ON_ACCURACY if ps_gpu else auto(ps_gpu))
          and mixed[3] == "" and " GPU_SHARE=auto " in f" {mixed[2]} " and (" DTFE_GPU=0 " in f" {mixed[2]} ") == ps_gpu
          and " DTFE_RUN_MODE=performance " in f" {mixed[2]} ", str(mixed[:2]))
    if ps_gpu:                                              # Speed: the CPU and the GPU together, Speed's share
        w.favor_pair.button("speed").setChecked(True)
        qa.processEvents()
        mixed = (w.spec.mode().gpu, w.runs_on_note.text(), rs.shell(*w.spec.command()), w.runs_on_note.toolTip())
        w.favor_pair.button("accuracy").setChecked(True)
        qa.processEvents()
        check("... at Speed the program picks the device: the CPU and the GPU together (the grey line and its tooltip "
              "say so), the job passes Speed's GPU share",
              mixed[0] is None and mixed[1] == RUNS_ON_SPEED and mixed[3] != ""
              and f" GPU_SHARE={rs.FAVOR_GPU_SHARE} " in f" {mixed[2]} "
              and " DTFE_RUN_MODE=performance " in f" {mixed[2]} " and w.spec.favor == "accuracy", str(mixed[:2]))
    w.o_run_mode.setCurrentIndex(w.o_run_mode.findData("gentle"))
    w.p_run_mode.setCurrentIndex(w.p_run_mode.findData("performance"))
    qa.processEvents()
    own, penv = w.custom.command(), w.pipe.command()[1]
    check("Custom snapshot and Pipeline: the machine use reaches the spec, the Custom command ('--run-mode') and the "
          "pipeline's environment (DTFE_RUN_MODE, GPU_SHARE=auto); their grey lines follow",
          w.custom.run_mode == "gentle" and own[own.index("--run-mode") + 1] == "gentle"
          and w.pipe.run_mode == "performance" and penv["DTFE_RUN_MODE"] == "performance" and penv["GPU_SHARE"] == "auto"
          and w.o_runs_on.text() == rs.runs_on_text(w.custom, w.mem_results)
          and w.p_runs_on.text() == rs.runs_on_text(w.pipe, w.mem_results),
          f"{own} {penv}")
    combo = w._preset_grids[0]
    combo.setCurrentIndex(combo.findData("Quick look"))
    w._apply_preset("grids")
    combo = w._preset_custom[0]
    combo.setCurrentIndex(combo.findData("Standard"))
    w._apply_preset("custom")
    qa.processEvents()
    check("a preset leaves the machine use alone (Grids and Custom snapshot tabs)",
          (w.spec.run_mode, w.run_mode_combo.currentData(), w.custom.run_mode, w.o_run_mode.currentData())
          == ("performance", "performance", "gentle", "gentle"))
    for c in combos:
        c.setCurrentIndex(c.findData("balanced"))
    w.quality_pair.button("exact").setChecked(True)
    qa.processEvents()
    check("... and back at balanced on every tab", (w.spec.run_mode, w.pipe.run_mode, w.custom.run_mode)
          == ("balanced",) * 3 and w.spec.estimator == "ps" and w.spec.quality == "exact")


def _favor_and_grid_buttons(qa, w):
    """PS-DTFE Exact's 'Exact deposit' row (Speed: the CPU and the GPU together; Accuracy: the CPU alone) on the three
    run tabs, on a GPU build (faked) and without one; the Grid row's size buttons. Ends where it began: Accuracy (the
    default), PS-DTFE Exact, the grids as they were."""
    print("exact deposit favor, grid buttons:")
    import app_tabs as T
    built = rs.gpu_built
    pairs = [w._shared(t, "favor") for t in T.RUN_TABS]
    shown = lambda f: f.parentWidget().layout().isRowVisible(f)          # noqa: E731
    w.tabs.setCurrentIndex(A.GRIDS)
    w.ps_radio.setChecked(True)
    w.quality_pair.button("exact").setChecked(True)
    p_quality = w.p_quality.value()                  # (the Pipeline tab is on Fast after its own tests)
    w.p_quality.button("exact").setChecked(True)
    qa.processEvents()
    try:
        rs.gpu_built = lambda est, precision="single", dim=3: dim != 2
        w.refresh()
        qa.processEvents()
        start = ([p.value() for p in pairs], [s.favor for s in (w.spec, w.custom, w.pipe)], [shown(p) for p in pairs])
        cmd, env, penv = rs.shell(*w.spec.command()), w.spec.command()[1], w.pipe.command()[1]
        check("a GPU build: the 'Exact deposit' row on the three run tabs, Accuracy at the start: the CPU alone "
              "(DTFE_GPU=0, no GPU share of its own), in the spec, the command, the pipeline's environment and the "
              "grey line",
              start == (["accuracy"] * 3, ["accuracy"] * 3, [True] * 3)
              and " DTFE_GPU=0 " in f" {cmd} " and env["GPU_SHARE"] == "auto"
              and w.runs_on_note.text() == "Runs on: the CPU (Accuracy)" and w.runs_on_note.toolTip() == ""
              and penv["DTFE_GPU"] == "0" and penv["GPU_SHARE"] == "auto", f"{start} {cmd}")
        w.favor_pair.button("speed").setChecked(True)
        w.p_favor.button("speed").setChecked(True)
        qa.processEvents()
        env, penv = w.spec.command()[1], w.pipe.command()[1]
        speed = (w.runs_on_note.text(), w.runs_on_note.toolTip(), env["GPU_SHARE"], penv["GPU_SHARE"],
                 env["DTFE_GPU"], penv["DTFE_GPU"])
        check(f"... Speed: a GPU share of {rs.FAVOR_GPU_SHARE} in the jobs, the device the program's (DTFE_GPU=auto), "
              "the grey line says the CPU and the GPU together; the Custom tab keeps its own choice",
              w.spec.favor == "speed" and w.pipe.favor == "speed"
              and speed[0] == "Runs on: the CPU and the GPU together (Speed)" and speed[1] != ""
              and speed[2] == speed[3] == rs.FAVOR_GPU_SHARE and speed[4] == speed[5] == "auto"
              and w.custom.favor == "accuracy" and w.o_favor.value() == "accuracy", str(speed))
        w.quality_pair.button("fast").setChecked(True)
        qa.processEvents()
        fast = shown(w.favor_pair)
        w.dtfe_radio.setChecked(True)
        w.quality_pair.button("exact").setChecked(True)
        qa.processEvents()
        dtfe = shown(w.favor_pair)
        w.ps_radio.setChecked(True)
        qa.processEvents()
        check("... the row only for PS-DTFE's Exact (hidden for Fast and for standard DTFE); the choice stays",
              not fast and not dtfe and shown(w.favor_pair) and w.favor_pair.value() == "speed", f"{fast} {dtfe}")
        rs.gpu_built = lambda *a, **k: False
        w.refresh()
        qa.processEvents()
        check("a build without the GPU: no 'Exact deposit' row on any tab, the job the CPU's as before",
              not any(shown(p) for p in pairs) and w.spec.command()[1]["GPU_SHARE"] == "auto"
              and w.runs_on_note.text() == "Runs on: the CPU (this build has no GPU)", w.runs_on_note.text())
    finally:
        rs.gpu_built = built
        w.favor_pair.button("accuracy").setChecked(True)
        w.p_favor.button("accuracy").setChecked(True)
        w.p_quality.button(p_quality).setChecked(True)
        w.refresh()
        qa.processEvents()
    check("... and back at Accuracy", [s.favor for s in (w.spec, w.custom, w.pipe)] == ["accuracy"] * 3
          and w.spec.estimator == "ps" and w.spec.quality == "exact" and w.pipe.quality == p_quality)
    combos = [w._shared(t, "grid") for t in T.RUN_TABS]
    was = [c.currentText() for c in combos]
    texts = [[b.text() for b in c.presets] for c in combos]
    w.grid_combo.presets[2].click()                  # 2048
    w.p_grid.presets[3].click()                      # 4096
    qa.processEvents()
    clicked = (w.spec.grid, w.grid_combo.currentText(), [b.isChecked() for b in w.grid_combo.presets],
               w.pipe.grid, [b.isChecked() for b in w.p_grid.presets], w.custom.grid)
    w.grid_combo.setCurrentText("300")
    qa.processEvents()
    typed = (w.spec.grid, [b.isChecked() for b in w.grid_combo.presets])
    w.grid_combo.setCurrentText("512")
    qa.processEvents()
    picked = [b.isChecked() for b in w.grid_combo.presets]
    check("the Grid row: a button per usual size (512, 1024, 2048, 4096) on the three run tabs; a click sets the grid "
          "(the spec, the combo), the button of the size in the combo shows pressed, none for another size",
          texts == [["512", "1024", "2048", "4096"]] * 3
          and clicked == (2048, "2048", [False, False, True, False], 4096, [False, False, False, True], int(was[1]))
          and typed == (300, [False] * 4) and picked == [True, False, False, False], f"{texts[0]} {clicked} {typed}")
    for c, t in zip(combos, was):
        c.setCurrentText(t)
    qa.processEvents()
    check("... and back at the grids it had", [c.currentText() for c in combos] == was
          and str(w.spec.grid) == was[0] and str(w.pipe.grid) == was[2], f"{was}")


def _custom_snapshot(qa, w, tmp, P):
    """The Custom snapshot tab: the demo run, its settings, the Quality pair across the estimators, padding, alpha
    shape, the grey 'Runs on' line and the memory check."""
    print("custom snapshot:")
    demo = rs.demo_spec(tmp / "demo")
    w.custom = demo
    w._load_into_widgets()
    w.tabs.setCurrentIndex(A.OWN)
    qa.processEvents()
    check("the demo in the Custom snapshot tab: make its folder, generate, run -- all shown and runnable",
          w.run_btn.isEnabled() and "generate_ps_test_data.py" in w.cmd_view.toPlainText()
          and w.cmd_title.text().startswith("Commands (3"), w.cmd_view.toPlainText())
    w.run_btn.click()
    dt = wait_idle(w, 300)
    root = demo.output_root()
    runlog = Path(str(root) + ".runlog")
    side = Path(str(root) + ".gui.json")
    import json
    check(f"the demo runs ({dt:.0f} s): grids, a run log copied from the output, the settings sidecar",
          w.status.text() == "Finished" and Path(str(root) + ".a_den").is_file()
          and "total wall time" in runlog.read_text() and json.loads(side.read_text())["box_mpc"] == [0, 100] * 3,
          w.status.text())
    keep_custom = rs.CustomSpec.from_dict(w.custom.to_dict())
    w.custom = rs.CustomSpec(run_mode="gentle")
    w._load_into_widgets()
    w._load_run_settings(A.R.parse_runlog(runlog))
    check("Runs > Load settings of a custom run fills the Custom tab from its settings file, and leaves the tab's "
          "machine use as it was (the run's balanced is about then, not now)",
          w.tabs.currentIndex() == A.OWN and Path(w.custom.input_file) == Path(demo.input_file)
          and w.custom.grid == demo.grid and w.custom.output_name == demo.output_name
          and Path(w.o_file.text()) == Path(demo.input_file)
          and json.loads(side.read_text())["run_mode"] == "balanced"
          and w.custom.run_mode == "gentle" and w.o_run_mode.currentData() == "gentle", w.custom.input_file)
    w.custom = keep_custom
    w._load_into_widgets()
    # the Custom tab's standard run pads with 15 mean spacings, named (the standard binary's own default too; an older
    # binary's 5 leaves wrong values near the box faces); PS-DTFE keeps its own padding. The Quality pair stays as it
    # is across an estimator switch
    w.o_dtfe.setChecked(True)
    qa.processEvents()
    cmd = w.cmd_view.toPlainText()
    check("Custom tab: standard DTFE at the demo's Exact (its exact cell average, in its own words); its command passes "
          "--exact and '--padding 15'; the PS-only Phase space group and Initial positions row are hidden",
          w.custom.estimator == "dtfe" and w.custom.quality == "exact" and w.o_quality.value() == "exact"
          and w.o_quality_note.text() == rs.QUALITY_TEXT["dtfe"]["exact"]
          and "--exact" in cmd.split() and "--padding 15" in cmd and "--sampled" not in cmd.split()
          and w.o_ps_group.isHidden() and not w.o_snap_form.isRowVisible(w.o_init_pos), cmd)
    w.o_ps.setChecked(True)
    qa.processEvents()
    cmd = w.cmd_view.toPlainText()
    check("... back on PS-DTFE: the demo's Exact again (the exact deposit), no '--padding', no sub-sample count; the "
          "PS-only rows back",
          w.custom.estimator == "ps" and w.custom.quality == "exact" and "--padding" not in cmd
          and "--exact" in cmd.split() and "--subsamples" not in cmd and "--sampled" not in cmd.split()
          and not w.o_ps_group.isHidden() and w.o_snap_form.isRowVisible(w.o_init_pos), cmd)
    w.o_quality.button("fast").setChecked(True)
    w.o_dtfe.setChecked(True)
    w.o_ps.setChecked(True)
    qa.processEvents()
    cmd = w.cmd_view.toPlainText().split()
    check("Custom tab: Fast stays across a switch to standard DTFE and back, PS-DTFE's sampled deposit named with its "
          "one count ('--sampled --subsamples 1')",
          w.custom.estimator == "ps" and w.custom.quality == "fast" and "--sampled" in cmd
          and "--exact" not in cmd and cmd[cmd.index("--subsamples") + 1] == "1", " ".join(cmd))
    check("a periodic box: no alpha-shape row", not w.o_snap_form.isRowVisible(w.o_alpha)
          and "ps-alpha-shape" not in w.cmd_view.toPlainText())
    w.o_periodic.setChecked(False)
    qa.processEvents()
    check("a non-periodic cloud: the alpha shape appears, at the default 3 (no flag emitted)",
          w.o_snap_form.isRowVisible(w.o_alpha) and w.o_alpha.value() == 3.0
          and "ps-alpha-shape" not in w.cmd_view.toPlainText())
    w.o_alpha.setValue(2.5)
    qa.processEvents()
    check("... another value reaches the command", w.custom.alpha_shape == 2.5
          and "--ps-alpha-shape 2.5" in w.cmd_view.toPlainText(), w.cmd_view.toPlainText())
    w.o_alpha.setValue(3.0)
    w.o_periodic.setChecked(True)
    qa.processEvents()
    w._own_last_file = ""
    w.o_file.setText(str(demo.input_file))
    w._own_file_changed()
    qa.processEvents()
    auto = RUNS_ON_PICKS if rs.gpu_built("ps") else RUNS_ON_NO_GPU
    check("Fast on a chosen file: the program picks the device (no '--gpu'), the grey line says so",
          w.custom.quality == "fast" and w.custom.run_mode == "balanced" and w.custom.mode().gpu is None
          and w.o_runs_on.text() == auto and "--gpu" not in w.custom.command(), w.o_runs_on.text())
    combo = w._preset_custom[0]
    combo.setCurrentIndex(combo.findData("Quick look"))
    w._apply_preset("custom")
    qa.processEvents()
    check("a preset on the custom target: Quick look is Fast, the device the program's",
          w.custom.grid == 128 and w.custom.quality == "fast" and w.custom.mode().gpu is None)
    init0 = (w.custom.vertex_mass, w.o_init_pos.value())
    combo.setCurrentIndex(combo.findData("Standard"))
    w._apply_preset("custom")
    qa.processEvents()
    acc = rs.favor_applies(w.custom)                    # (a GPU build: Accuracy, the default, the CPU alone)
    check("... and Standard is Exact: PS-DTFE's exact deposit, the device the program's (on a GPU build at Accuracy, "
          "the default, the CPU alone); the pair and the grey lines follow",
          w.custom.quality == "exact" and w.o_quality.value() == "exact"
          and w.custom.mode().gpu is (False if acc else None)
          and w.o_runs_on.text() == (RUNS_ON_ACCURACY if rs.gpu_built("ps") else auto)
          and w.o_quality_note.text() == rs.QUALITY_TEXT["ps"]["exact"], w.o_runs_on.text())
    for name in ("Quick look", "Standard", "Publication"):
        combo.setCurrentIndex(combo.findData(name))
        w._apply_preset("custom")
    qa.processEvents()
    check("... no built-in preset changes the Custom tab's initial positions (a description of the file)",
          (w.custom.vertex_mass, w.o_init_pos.value()) == init0, f"{init0} {w.custom.vertex_mass}")
    w.custom = rs.demo_spec(tmp / "demo")
    w._load_into_widgets()
    w._changed()
    qa.processEvents()
    check("the custom tab offers 'Check memory' for an existing PS snapshot file",
          w.mem_btn.isVisible() and w.mem_btn.isEnabled() and w.mem_action.isEnabled())
    w.mem_btn.click()
    qa.processEvents()
    wait_check(w, 120)
    lines = [w.checks.item(i).text() for i in range(w.checks.count())]
    check("... and the binary's report says it fits, with the auto-tuner's split",
          any("memory: fits" in t and "auto-tuner plans" in t for t in lines), str(lines))
    w.custom.estimator = "dtfe"                       # the standard binary reports too
    w._load_into_widgets()
    w._changed()
    qa.processEvents()
    check("the custom tab offers 'Check memory' for a standard-DTFE run of the file too",
          w.custom.estimator == "dtfe" and w.mem_btn.isVisible() and w.mem_btn.isEnabled())
    w.mem_btn.click()
    qa.processEvents()
    wait_check(w, 120)
    lines = [w.checks.item(i).text() for i in range(w.checks.count())]
    check("... and the standard binary's report fits, its plan said as standard DTFE runs it (threads per domain)",
          any("memory: fits" in t and ("one domain," in t or "one after another" in t) for t in lines), str(lines))
    w.custom.estimator = "ps"
    w._load_into_widgets()
    w._changed()
    qa.processEvents()
    return demo, root, json


def _runs(qa, w):
    """The Runs browser: its menu actions, the listed runs and Load settings."""
    print("runs:")
    w.results.setCurrentIndex(w.results.indexOf(w.log))
    w.tabs.setCurrentIndex(A.EXPLORE)
    qa.processEvents()
    check("the Runs menu's run actions are off while the browser is not on screen",
          w.runs_refresh_action.isEnabled() and not any(
              a.isEnabled() for a in (w.runs_log_action, w.runs_load_action, w.runs_explore_action,
                                      w.runs_reveal_action, w.runs_trash_action)))
    w.runs_refresh_action.trigger()                   # Runs > Refresh Runs, from Explore
    qa.processEvents()
    check("Runs > Refresh Runs brings the browser up (leaving Explore for the last run-panel tab)",
          w.tabs.currentIndex() == A.OWN and w.results.currentWidget() is w.runs, str(w.tabs.currentIndex()))
    rows = [(r.sim, r.prefix) for r in w.runs._rows]
    check("the Runs browser lists the TNG-layout runs and the custom-snapshot run",
          ("", "demo") in rows and (SIM, "ps_gui") in rows, str(rows))
    rec = next(r for r in w.runs._rows if r.prefix == "ps_gui")
    check("... with their build stamp, grid and wall time",
          rec.build_rev != "" and rec.grid == 32 and rec.wall_seconds is not None and rec.ok, str(rec))
    check("nothing selected: the menu's run actions are off, like the buttons",
          not w.runs_load_action.isEnabled() and not w.runs.b_load.isEnabled())
    w.runs.table.selectRow(w.runs._rows.index(rec))
    qa.processEvents()
    check("a run selected: the menu offers what its buttons offer",
          all(getattr(w, f"runs_{k}_action").isEnabled() == getattr(w.runs, f"b_{k}").isEnabled()
              for k in ("log", "load", "explore", "reveal", "trash"))
          and w.runs_load_action.isEnabled() and w.runs_trash_action.isEnabled())
    w.runs_load_action.trigger()                      # Runs > Load Settings
    qa.processEvents()
    check("'Load settings' puts the run's settings into the Grids tab",
          w.tabs.currentIndex() == A.GRIDS and w.spec.grid == 32 and w.spec.snapshots == [rec.snap]
          and w.spec.output_prefix == "ps_gui" and w.grid_combo.currentText() == "32")
    w._runs_scanned = 0.0
    w.refresh()
    check("the estimate line has the time of the earlier identical runs",
          "earlier run" in w.estimate.text() and "per snapshot" in w.estimate.text(), w.estimate.text())


def _explore(qa, w, tmp, sim, root):
    """The Explore tab: output menus, void outlines, several outputs of a snapshot, arrow keys, vectors, server."""
    print("explore:")
    w._explore_output(str(root))
    qa.processEvents()
    ok = wait_for(lambda: w.explore._plane is not None and not w.explore._busy, 30)
    x = w.explore
    if E.LAMINA_BIN.is_file():          # './lamina voids' takes any 3D output with a density, a custom snapshot's too
        check("a custom snapshot's 3D output has void outlines too (./lamina voids)", w.explore.voids.isEnabled()
              and w.explore.voids_applicable(w.explore.current) == "", w.explore.voids.toolTip())
    else:                               # the Python helper: a simulation snapshot's grids only
        check("a custom snapshot has no void outlines, and says why", not w.explore.voids.isEnabled()
              and "simulation snapshot" in w.explore.voids.toolTip(), w.explore.voids.toolTip())
    check("Explore opens the demo output and draws a slice",
          ok and w.tabs.currentIndex() == A.EXPLORE and x.current is not None and str(x.current.root) == str(root)
          and w.right.currentWidget() is w.explore_view and w.explore_view.canvas._img is not None)
    sims = [x.sim_combo.itemText(i) for i in range(x.sim_combo.count())]
    check("the Output menus: the simulation list (natural order, then the custom snapshots), the demo under "
          "'Custom snapshots' by its run name, no third menu for a single output",
          sims == [SIM, "Custom snapshots"] and x.sim_combo.currentData() == E.GROUP_CUSTOM
          and x._out_form.labelForField(x.snap_combo).text() == "Run"
          and x.snap_combo.currentText().startswith(Path(root).name) and x.snap_combo.currentData() == str(root)
          and not x._out_form.isRowVisible(x.prefix_combo), f"{sims} {x.snap_combo.currentText()}")
    x.sim_combo.setCurrentIndex(x.sim_combo.findData(SIM))
    ok = wait_for(lambda: not x._busy and x.current is not None and x.current.sim == SIM, 30)
    zs = [x.snap_combo.itemText(i) for i in range(x.snap_combo.count())]
    names99 = [x.prefix_combo.itemText(i) for i in range(x.prefix_combo.count())]
    check("choosing the simulation lists its snapshots by redshift, earliest first, and shows the latest (the "
          "production prefix ps_output when that snapshot has it, else its only one)",
          ok and x._out_form.labelForField(x.snap_combo).text() == "Redshift"
          and zs == ["z = 0.00   ·   snapshot 050", "z = 0.00   ·   snapshot 099"]
          and x.snap_combo.currentData() == 99 and x.current.snap == 99
          and x.current.prefix == ("ps_output" if "ps_output" in names99 else "ps_gui")
          and x._out_form.isRowVisible(x.prefix_combo) == (len(names99) > 1)
          and "z = 0.00" in x.info.text(), f"{zs} {names99} {x.current and x.current.root}")
    x.snap_combo.setCurrentIndex(0)
    ok = wait_for(lambda: not x._busy and x.current is not None and x.current.snap == 50, 30)
    check("choosing a redshift shows that snapshot's output", ok and x.current.dir.name == "snapdir_050"
          and w.explore_view.canvas._img is not None, str(x.current and x.current.root))
    # the void outlines: over a simulation snapshot's 3D grids, the analysis pipeline's catalogue found
    # by tools/void_outlines.py in its own process (its cache pinned to a temp folder)
    E.VOID_CACHE_DIR = tmp / "void cache"
    check("the void outlines apply to a simulation snapshot's 3D grids", x.voids.isEnabled()
          and not x.voids_applicable(x.current) and "--" not in E.VOID_TIP, x.voids.toolTip())
    x.voids.setChecked(True)
    ok = wait_for(lambda: x._void_proc is None and bool(x._void_cache), 180)
    res = next(iter(x._void_cache.values()), {})
    if E.LAMINA_BIN.is_file():      # lamina voids: the run's own catalogue beside the grids (VOIDS=1), else the cache's
        stored = any((sim / "snapdir_050").glob("*.voids*.h5")) or any((tmp / "void cache").rglob("*.h5"))
    else:                           # the pipeline's catalogue, in the cache folder given
        stored = any((tmp / "void cache").rglob("*_voids.npz"))
    check("... ticked: a helper process finds the snapshot's voids (its catalogue beside the grids or in the cache "
          "folder given) while the window keeps running", ok and "error" not in res and res.get("n_grid") == 32
          and res.get("snap") == 50 and stored,
          str(res.get("error", sorted(res)))[:300] + f" {sorted(p.name for p in (sim / 'snapdir_050').glob('*voids*'))}")
    c = w.explore_view.canvas
    # something must be found AND drawn: 'the canvas holds what _void_circles gives' alone would pass with no void at
    # all ([] == []). The fixture (24^3 pancake, seed 42, 32^3 grid) has 38 distinct voids, and 14 or more of
    # them cut every slice along every axis, so both slices tried must show circles
    n_distinct = int(np.sum(res.get("distinct", [])))
    check(f"... and outlines the distinct ones over the map ({n_distinct} distinct, "
          f"{len(c.circles or [])} cutting this slice)", n_distinct > 0 and isinstance(c.circles, list)
          and len(c.circles) > 0 and c.circles == x._void_circles(), f"{n_distinct} distinct, circles {c.circles!r}")
    i0 = x.index.value()
    x.index.setValue((i0 + 8) % 32)
    wait_for(lambda: not x._busy and x._req["index"] == (i0 + 8) % 32, 30)
    check("another slice: its own outlines, from the same catalogue (no second search)",
          isinstance(c.circles, list) and len(c.circles) > 0 and c.circles == x._void_circles()
          and x._void_proc is None and len(x._void_cache) == 1, f"circles {c.circles!r}")
    x.voids.setChecked(False)
    qa.processEvents()
    check("unticked: no outlines", c.circles is None and x._void_circles() is None)
    x.index.setValue(i0)
    wait_for(lambda: not x._busy and x._req["index"] == i0, 30)
    w._explore_output(str(root))
    ok = wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(root), 30)
    check("Runs > Explore (select_root) sets all the menus back to the demo", ok
          and x.sim_combo.currentData() == E.GROUP_CUSTOM and x.snap_combo.currentData() == str(root)
          and x.prefix_combo.currentData() == str(root))
    trash_and_vanish(qa, w, x, tmp, root)
    texts = sims + zs + [x._out_form.labelForField(x.snap_combo).text(), x.sim_combo.toolTip(), x.snap_combo.toolTip(),
                         x.prefix_combo.toolTip()]
    check("no '--' in the Output menus' texts", not [t for t in texts if "--" in t])
    # a second output of the same snapshot: the third menu appears; the chosen prefix survives a refresh
    # and stepping through the snapshots; one output again hides the menu
    x.sim_combo.setCurrentIndex(x.sim_combo.findData(SIM))
    wait_for(lambda: not x._busy and x.current is not None and x.current.sim == SIM and x.current.snap == 99, 30)
    s99 = sim / "snapdir_099"
    for sfx in ("a_den", "a_streams", "a_hidden_streams"):
        if (s99 / f"ps_gui.{sfx}").is_file():
            shutil.copy(s99 / f"ps_gui.{sfx}", s99 / f"ps_dup.{sfx}")
    i_before, pref_before = x.index.value(), x.current.prefix
    x.refresh_outputs()
    ok = wait_for(lambda: not x._busy and x.current is not None and x.current.snap == 99, 30)
    prefixes = [x.prefix_combo.itemText(i) for i in range(x.prefix_combo.count())]
    check("a snapshot with several outputs shows the third menu; a refresh keeps the output and the slice shown",
          ok and x._out_form.isRowVisible(x.prefix_combo) and "ps_dup" in prefixes and len(prefixes) >= 2
          and prefixes == sorted(prefixes) and x.current.prefix == pref_before and x.index.value() == i_before,
          f"{prefixes} {x.current and x.current.prefix} (before: {pref_before})")
    x.prefix_combo.setCurrentIndex(x.prefix_combo.findData(str(s99 / "ps_dup")))
    wait_for(lambda: not x._busy and x.current is not None and x.current.prefix == "ps_dup", 30)
    x.snap_combo.setCurrentIndex(0)                     # snapshot 050 (no ps_dup there)
    wait_for(lambda: not x._busy and x.current is not None and x.current.snap == 50, 30)
    menu_ok_050 = x._out_form.isRowVisible(x.prefix_combo) == (x.prefix_combo.count() > 1) and x.current.prefix != "ps_dup"
    x.snap_combo.setCurrentIndex(1)                     # back to 099
    ok = wait_for(lambda: not x._busy and x.current is not None and x.current.snap == 99, 30)
    check("the chosen output prefix is kept when stepping through the snapshots (the menu shows exactly where "
          "there are several)", ok and menu_ok_050 and x.current.prefix == "ps_dup"
          and x._out_form.isRowVisible(x.prefix_combo), str(x.current and x.current.root))
    for p_ in s99.glob("ps_dup.*"):
        p_.unlink()
    x.refresh_outputs()
    ok = wait_for(lambda: not x._busy and x.current is not None and x.current.snap == 99 and x.current.prefix != "ps_dup", 30)
    check("... its files gone, a refresh falls back to a remaining output (the menu stays only for several)",
          ok and x._out_form.isRowVisible(x.prefix_combo) == (x.prefix_combo.count() > 1)
          and "ps_dup" not in [x.prefix_combo.itemText(i) for i in range(x.prefix_combo.count())],
          str(x.current and x.current.root))
    n_before = len(x.outputs)
    ok = x.open_file(str(root) + ".a_den")
    check("opening a grid file of a listed output selects it in place: no 'Opened files' entry, nothing listed twice",
          ok and len(x.outputs) == n_before and x.sim_combo.findData(E.GROUP_OPENED) < 0
          and str(x.current.root) == str(root) and x.sim_combo.currentData() == E.GROUP_CUSTOM)
    check("on Explore (no run panel) the Run menu offers no Run, Add to Queue or memory check",
          not w.run_action.isEnabled() and not w.queue_action.isEnabled() and not w.mem_action.isEnabled())
    check("... while the Explore menu offers Save Image… and Build Tessellation, like the Source group's button",
          w.save_image_action.isEnabled() and w.server_action.isEnabled()
          and w.server_action.text() == "Build Tessellation" and x.server_btn.isEnabled()
          and x.server_btn.text() == "Build tessellation", f"{w.server_action.text()!r} {x.server_btn.text()!r}")
    from PySide6.QtTest import QTest
    w.activateWindow()
    x.field.setFocus()
    qa.processEvents()
    i0 = x.index.value()
    QTest.keyClick(x.field, A.Qt.Key_Right)
    qa.processEvents()
    check("→ shows the next slice (focus on a drop-down list)", x.index.value() == i0 + 1
          and x.slider.value() == i0 + 1, f"{i0} -> {x.index.value()}")
    QTest.keyClick(x.field, A.Qt.Key_Left, A.Qt.ShiftModifier)
    qa.processEvents()
    check("shift+← goes back 10 slices", x.index.value() == i0 - 9, str(x.index.value()))
    x.cache_edit.setFocus()
    QTest.keyClick(x.cache_edit, A.Qt.Key_Right)
    qa.processEvents()
    check("in a text field the arrows stay the cursor's", x.index.value() == i0 - 9)
    x.index.setValue(i0)
    x.field.setFocus()
    qa.processEvents()
    f0 = x.field.currentIndex()
    QTest.keyClick(x.field, A.Qt.Key_Down)
    qa.processEvents()
    check("↓ shows the next field", x.field.count() > 1 and x.field.currentIndex() == f0 + 1,
          f"{f0} -> {x.field.currentIndex()} of {x.field.count()}")
    QTest.keyClick(x.field, A.Qt.Key_Up)
    qa.processEvents()
    check("↑ the previous one", x.field.currentIndex() == f0)
    QTest.keyClick(x.field, A.Qt.Key_Up)
    qa.processEvents()
    if f0 == 0:
        check("... and stops at the top of the list", x.field.currentIndex() == 0)
    x.field.setCurrentIndex(f0)
    x.index.setFocus()
    qa.processEvents()
    QTest.keyClick(x.index, A.Qt.Key_Up)
    qa.processEvents()
    check("in the slice-number field ↑ still steps its value (not the field)",
          x.index.value() == i0 + 1 and x.field.currentIndex() == f0, f"{x.index.value()} {x.field.currentIndex()}")
    x.index.setValue(i0)
    x.field.setFocus()
    w.tabs.setCurrentIndex(A.PLOTS)
    qa.processEvents()
    w.pl_prefix.setFocus()
    w.tabs.setFocus()
    QTest.keyClick(w.tabs, A.Qt.Key_Right)
    qa.processEvents()
    check("off the Explore tab the arrows leave the slices alone", x.index.value() == i0)
    w.tabs.setCurrentIndex(A.EXPLORE)
    qa.processEvents()
    x.field.setCurrentIndex(x.field.findData("velocity"))
    x.component.setCurrentText("z")
    x.axis.setCurrentIndex(0)
    ok = wait_for(lambda: not x._busy and x._req and x._req["field"] == "velocity" and x._req["axis"] == 0, 30)
    check("a vector field component on another axis", ok and x._plane is not None and x._plane.shape == (64, 64))
    arrows = w.explore_view.canvas.arrows
    check("velocity opens as a vector field: its in-plane arrows (y, z for an x slice) over the map",
          x.vectors.isEnabled() and x.vectors.isChecked() and arrows is not None
          and arrows["axes"] == (1, 2) and len(arrows["x"]) == 32 * 32 and arrows["vmax"] > 0)
    x.vectors.setChecked(False)
    ok = wait_for(lambda: not x._busy and x._req is not None and not x._req["arrows"], 30)
    check("... and without 'vectors' the plain map", ok and w.explore_view.canvas.arrows is None)
    x.vectors.setChecked(True)
    x.field.setCurrentIndex(x.field.findData("density"))
    x.axis.setCurrentIndex(2)
    wait_for(lambda: not x._busy and x._req["field"] == "density" and x._req["axis"] == 2, 30)
    check("a scalar field offers no vectors", not x.vectors.isEnabled() and w.explore_view.canvas.arrows is None)
    x.cache_edit.setText(str(tmp / "tess"))
    x._cache_user_set = True
    w.server_action.trigger()                         # Explore > Build Tessellation
    check("... which starts it (the menu item then cancels the load)",
          x._server_starting and w.server_action.text() == "Cancel Tessellation Load")
    wait_for(lambda: not x._server_starting, 120)
    check("the tessellation loads from the output's own snapshot; the Source line says so (never 'server')",
          x._server_running and x.server_state.text().startswith("Tessellation: loaded (")
          and "server" not in x.server_state.text().lower(), x.server_state.text())
    check("... and the menu item now unloads it", w.server_action.text() == "Unload Tessellation"
          and w.server_action.isEnabled() and x.server_btn.text() == "Unload")
    img = w.explore_view.canvas._img
    x._click(img.height() // 2, img.width() // 3)
    wait_for(lambda: w.explore_view.streams.rowCount() > 0 or "⚠" in w.explore_view.answer_title.text(), 30)
    title = w.explore_view.answer_title.text()
    check("a click lists the streams at that point, each with its Lagrangian origin",
          "stream" in title and "Mpc" in title and w.explore_view.streams.rowCount() >= 1
          and w.explore_view.streams.item(0, 4).text().startswith("("), title)
    i_before = x.index.value()
    x.refresh_outputs()                                # new OutputSet objects for the same files
    ok = wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(root), 30)
    w.explore_view.streams.setRowCount(0)
    w.explore_view.answer_title.setText("")
    x._click(img.height() // 2, img.width() // 3)
    wait_for(lambda: "asking" not in w.explore_view.answer_title.text() and "Loading" not in
             w.explore_view.answer_title.text() and (w.explore_view.streams.rowCount() > 0
                                                      or "⚠" in w.explore_view.answer_title.text()
                                                      or "Build tessellation" in w.explore_view.answer_title.text()), 60)
    check("looking for outputs again keeps the slice and the loaded tessellation's answers",
          ok and x.index.value() == i_before and x._server_running and w.explore_view.streams.rowCount() >= 1
          and "Build tessellation" not in w.explore_view.answer_title.text(), w.explore_view.answer_title.text())
    # Unload: the memory back; the tessellation stays on disk (the folder set above), so the Source line says it is
    # ready and a plain click loads it again by itself, then answers
    w.server_action.trigger()
    ok = wait_for(lambda: x.server_phase() == "stopped", 30)
    check("Unload frees it; the Source line then says the tessellation is ready on disk and the button loads it",
          ok and x.server_state.text().startswith("Tessellation: ready, ") and x.server_btn.text() == "Load"
          and w.server_action.text() == "Load Tessellation", f"{x.server_state.text()!r} {x.server_btn.text()!r}")
    w.explore_view.streams.setRowCount(0)
    x._click(img.height() // 2, img.width() // 3)
    loading = "Loading the tessellation" in w.explore_view.answer_title.text() and x._server_starting
    ok = wait_for(lambda: w.explore_view.streams.rowCount() > 0 or "⚠" in w.explore_view.answer_title.text(), 120)
    check("a click with nothing loaded loads the tessellation by itself, then lists the streams at that point",
          loading and ok and x._server_running and w.explore_view.streams.rowCount() >= 1
          and "stream" in w.explore_view.answer_title.text(), w.explore_view.answer_title.text())
    return x, s99, QTest


def _map_axes(w, tmp, root, x):
    """The map's axes and colour bar, difference maps, a fixed range, Save image and a hi-res slice."""
    print("map axes, colour bar, difference map:")
    from PySide6.QtGui import QFontMetrics
    cv, cb, o = w.explore_view.canvas, w.explore_view.colorbar, x.current
    keep_field = x.field.currentData()
    rest_ = [a for a in range(3) if a != x.axis.currentIndex()]
    ax_, t_ = cv.axes, cv._target()
    check("the map has axes in its output's frame (Mpc with a box, else cells), the image inside their margins",
          ax_ is not None and abs(ax_["x"][0] - o.lo[rest_[0]]) < 1e-9 and abs(ax_["y"][1] - (o.lo + o.length)[rest_[1]]) < 1e-9
          and ax_["unit"] == ("Mpc" if o.box is not None else "cells") and t_.left() > 20 and t_.bottom() < cv.height() - 20,
          f"{ax_} {t_}")
    fm = QFontMetrics(cb.font())
    spans = sorted((l_, l_ + fm.horizontalAdvance(tx)) for _, l_, tx in cb.tick_labels(400))
    check("the colour bar: round ticks plus its two ends, no two labels overlapping, the quantity on a row of its own",
          len(spans) >= 3 and all(b[0] >= a[1] + 6 for a, b in zip(spans, spans[1:])) and cb.height() >= 14 + 2 * fm.height(),
          str(cb.tick_labels(400)))
    cb.set("magma", (-1.2, 3.7), "log₁₀ density", True)
    texts = [tx for _, _, tx in cb.tick_labels(600)]
    check("... a log map's ticks are whole decades written 10^k, the bar then drops 'log₁₀ ' (Save image keeps it)",
          "10²" in texts and "1" in texts and cb.shown_label() == "density" and cb.label == "log₁₀ density", str(texts))
    twin = o.dir / "cmp2"                              # the same cells, its density doubled: A - B = -A exactly
    made = []
    for f_ in o.dir.glob(o.prefix + ".*"):
        dst_ = o.dir / ("cmp2" + f_.name[len(o.prefix):])
        if f_.name.endswith(".a_den"):
            (np.fromfile(f_, dtype=o.dtype) * 2).astype(o.dtype).tofile(dst_)
        elif not f_.name.startswith(o.prefix + ".runlog"):    # by name: '.runlog.failed' / '.partial' are logs too
            shutil.copy(f_, dst_)
        else:
            continue
        made.append(dst_)
    try:
        x.refresh_outputs()
        wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(root), 30)
        x.field.setCurrentIndex(x.field.findData("density"))
        wait_for(lambda: not x._busy, 30)
        listed = [x.compare.itemData(i) for i in range(1, x.compare.count())]
        check("'Compare with' lists the other runs on the same cells, and only those",
              str(twin) in listed and all(E.ExploreControls.comparable(x.current, x._by_root[r_], "density") for r_ in listed),
              str(listed))
        x.compare.setCurrentIndex(x.compare.findData(str(twin)))
        ok = wait_for(lambda: not x._busy and x._planes is not None, 30)
        a_, b_ = x._planes if x._planes is not None else (None, None)
        lo_, hi_ = cb.vrange
        check("A − B: the cell-by-cell difference on a 0-centred RdBu_r scale; the colour controls are off; the "
              "bar, the title and the hover say A − B / A and B",
              ok and np.allclose(b_, 2 * a_, rtol=1e-6) and np.allclose(x._plane, a_ - b_) and x._req["cmap"] == "RdBu_r"
              and not x._req["log"] and abs(lo_ + hi_) <= 1e-9 * max(1.0, abs(hi_)) and not x.cmap.isEnabled()
              and not x.log.isEnabled() and cb.label.startswith("A − B") and "B = " in w.explore_view.title.text(),
              f"{cb.label} {cb.vrange} {w.explore_view.title.text()}")
        x._hover(cv._img.height() // 2, cv._img.width() // 2)
        check("... the hover reads A and B beside the difference", "(A = " in w.explore_view.readout.text(),
              w.explore_view.readout.text())
        x.compare_mode.setCurrentIndex(x.compare_mode.findData("ratio"))
        ok = wait_for(lambda: not x._busy and x._req.get("compare_mode") == "ratio", 30)
        pos = x._planes[0] > 0
        img_nan = ~np.isfinite(x._plane.T[::-1])
        check("log₁₀ A/B: −log₁₀ 2 wherever A > 0, NaN elsewhere -- drawn grey, not as the scale's end",
              ok and np.allclose(x._plane[pos], -np.log10(2.0), atol=1e-5) and np.isnan(x._plane[~pos]).all()
              and (not img_nan.any() or (cv._buf[img_nan] == E.NAN_GREY).all()), f"{int((~pos).sum())} empty cells")
        signed = next((f for f in ("velocity", "divergence", "vorticity") if f in x.current.files), None)
        if signed:
            x.field.setCurrentIndex(x.field.findData(signed))
            wait_for(lambda: not x._busy, 30)
            check(f"a signed field ({signed}) offers A − B only", not x.compare_mode.model().item(1).isEnabled()
                  and x.compare_mode.currentData() == "diff")
        x.compare.setCurrentIndex(0)
        ok = wait_for(lambda: not x._busy and x._planes is None, 30)
        check("compare off: the plain map and its colour controls back", ok and x.cmap.isEnabled() and x.log.isEnabled()
              and "A − B" not in cb.label)
        x.field.setCurrentIndex(x.field.findData("density"))
        wait_for(lambda: not x._busy, 30)
        x.vmin_edit.setText("0.5")
        x.vmax_edit.setText("4")
        x.fixed.setChecked(True)
        ok = wait_for(lambda: not x._busy and x._req.get("vrange") is not None, 30)
        want = (np.log10(0.5), np.log10(4.0)) if x.log.isChecked() else (0.5, 4.0)
        check("a fixed colour range: the map and its bar on exactly that range (log10 on a log map), the clip off",
              ok and np.allclose(cb.vrange, want) and not x.clip.isEnabled(), f"{cb.vrange} {want}")
        st = x.state()
        x.fixed.setChecked(False)
        wait_for(lambda: not x._busy, 30)
        back = x.restore_state(st)
        wait_for(lambda: not x._busy, 30)
        check("Explore's state round-trips (the output, field, slice and the fixed range: what a restart restores)",
              back and x.fixed.isChecked() and x.vmin_edit.text() == "0.5" and x.field.currentData() == "density"
              and x.index.value() == st["index"], str(st))
        npy, csv = tmp / "slice_values.npy", tmp / "slice_values.csv"
        x.save_values(npy)
        x.save_values(csv)
        arr, lines = np.load(npy), csv.read_text().splitlines()
        check("Save image… also writes the values: .npy as drawn (rows from the bottom), .csv x, y, value per cell",
              arr.shape == x._plane.T.shape and np.allclose(arr, x._plane.T) and lines[0].endswith(",value")
              and len(lines) == 1 + x._plane.size, f"{arr.shape} {lines[0]} {len(lines)}")
        x.fixed.setChecked(False)
        wait_for(lambda: not x._busy, 30)
    finally:
        for f_ in made:
            f_.unlink(missing_ok=True)
        x.refresh_outputs()
        wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(root), 30)
        x.field.setCurrentIndex(x.field.findData(keep_field))
        wait_for(lambda: not x._busy, 30)
    # a point-evaluated hi-res slice ('.pts_den' + its plane sidecar) in place of the grid slice
    import json as _json
    pts_den, side_ = Path(str(root) + ".pts_den"), Path(str(root)).parent / "pointeval_plane_16_z.json"
    np.arange(16 * 16, dtype=np.float64).tofile(pts_den)            # the value at (v, u) is 16 v + u
    side_.write_text(_json.dumps({"nu": 16, "nv": 16, "planes": 1, "supersample": 1, "axis": "z", "u_axis": "x",
                                  "v_axis": "y", "u0": 0, "u1": 100, "v0": 0, "v1": 100, "center": 50.0, "box": 100.0}))
    keep_axis = x.axis.currentIndex()
    try:
        x.field.setCurrentIndex(x.field.findData("density"))
        wait_for(lambda: not x._busy, 30)
        x.axis.setCurrentIndex(0)               # the menu at x: a z-plane labelled from the menu would read y, z
        wait_for(lambda: not x._busy, 30)
        x._pts_fill()
        j = x.pts_combo.findData(str(side_))
        x.pts_combo.setCurrentIndex(max(j, 0))
        ok = wait_for(lambda: not x._busy and bool(x._req.get("pts")) and x._pts_side is not None, 30)
        check("a hi-res slice: listed when its sidecar matches, shown in place of the grid slice (plane[u, v], "
              "its own Mpc axes; the slice axis and position greyed)",
              ok and j > 0 and x._plane.shape == (16, 16) and np.allclose(x._plane, np.arange(256.0).reshape(16, 16).T)
              and "hi-res slice" in w.explore_view.title.text() and w.explore_view.canvas.axes["x"][:2] == (0.0, 100.0)
              and not x.axis.isEnabled(), w.explore_view.title.text())
        x._hover(0, 0)
        check("... the hover names the hi-res point at the plane's position", "hi-res point" in w.explore_view.readout.text()
              and "z = 50.00" in w.explore_view.readout.text(), w.explore_view.readout.text())
        running, x._server_running = x._server_running, False     # the server runs here: _click reads only this
        try:
            x._click(0, 0)
        finally:
            x._server_running = running
        check("... a click with no server names the hi-res point, not a grid cell",
              "hi-res point" in w.explore_view.answer_title.text(), w.explore_view.answer_title.text())
        import types as _types
        from matplotlib.axes import Axes as _Axes
        labels, png = [], tmp / "pts_map.png"
        orig_x, orig_y, orig_dlg = _Axes.set_xlabel, _Axes.set_ylabel, E.QFileDialog.getSaveFileName
        _Axes.set_xlabel = lambda self_, s, *a, **k: (labels.append(s), orig_x(self_, s, *a, **k))[1]
        _Axes.set_ylabel = lambda self_, s, *a, **k: (labels.append(s), orig_y(self_, s, *a, **k))[1]
        E.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(png), ""))
        try:
            x._save_image()
        finally:
            _Axes.set_xlabel, _Axes.set_ylabel, E.QFileDialog.getSaveFileName = orig_x, orig_y, orig_dlg
        check("... Save image labels the plane's own axes (x, y of a z-plane), not the greyed menu's (y, z)",
              png.is_file() and [s.split()[0] for s in labels[:2]] == ["x", "y"], str(labels))
        late = {"output": x.current, "axis": 2, "index": 0, "a0": (20.0, 30.0), "a1": (40.0, 50.0), "res": 8,
                "depth": 1, "memo": True, "seconds": 0.0}
        x._zoomed(late, _types.SimpleNamespace(density=np.ones((8, 8, 1)), streams=None, caustic=None, velocity=None,
                                               dispersion=None, sigma=None, velocity_gradient=None, offsets=None))
        check("... a zoom that lands while the hi-res slice shows is kept in memory, not drawn in the slice's frame",
              not x.is_zoomed() and w.explore_view.canvas.axes["x"][:2] == (0.0, 100.0), str(w.explore_view.canvas.axes))
        x.pts_combo.setCurrentIndex(0)
        ok = wait_for(lambda: not x._busy and not x._req.get("pts"), 30)
        check("... and off again: the grid slice", ok and x._plane.shape != (16, 16) or x.current.n == 16)
    finally:
        pts_den.unlink(missing_ok=True)
        side_.unlink(missing_ok=True)
        x._pts_fill()
        x.axis.setCurrentIndex(keep_axis)
        x.field.setCurrentIndex(x.field.findData(keep_field))
        wait_for(lambda: not x._busy, 30)
    # the scalar field in a zoom (an exact zoom of a run with a scalar dataset), the server's settings, and the
    # server button after a restore (judged once the snapshots are back, not by refresh_outputs before)
    import types as _types
    saved_zoom = (x._zoom, x._zoom_fields)
    x._zoom = {"axis": 2, "output": x.current}
    x._zoom_fields = _types.SimpleNamespace(density=np.ones((4, 4, 1)), scalar=np.full((4, 4, 1), 7.0))
    sp = x._zoom_plane("scalar", "")
    x._zoom = {"axis": 2, "output": _types.SimpleNamespace(dim=3, velocity_factor=lambda name: 2.0)}
    sp_phys = x._zoom_plane("scalar", "")         # an output whose map shows the scalar times a^a_scaling = 2
    x._zoom, x._zoom_fields = saved_zoom
    sroot = tmp / "scalar_zoom"
    np.ones(8, dtype=np.float32).tofile(str(sroot) + ".a_den")
    np.full(8, 3.0, dtype=np.float32).tofile(str(sroot) + ".a_scalar")
    ez = E.load_exact_planes(sroot, (2, 2, 2))
    check("a zoom shows the scalar field (the exact zoom's '.a_scalar' is read; the server's answer has none), in the "
          "map's units (times the output's factor)",
          sp is not None and np.all(sp == 7.0) and getattr(ez, "scalar", None) is not None and np.all(ez.scalar == 3.0)
          and sp_phys is not None and np.all(sp_phys == 14.0))


def _figure_grid(qa, w, tmp, sim, json, x, s99):
    """The figure grid: tiles, the composer's rows and menus, opened files, snapshot keys, sidecars, a job's finish."""
    print("figure grid:")
    cur_root, cur_field = str(x.current.root), x.field.currentData()
    x.grid_set_layout(1, 2)
    x.grid_fill("fields")
    rows = [x.grid_row(i) for i in range(2)]
    check("'this snapshot across fields' fills a 1 × 2 grid with the map's output, starting at its field",
          all(r is not None and str(r[0].root) == cur_root for r in rows) and rows[0][1] == cur_field
          and rows[1][1] != cur_field, str([(str(r[0].root), r[1], r[2]) if r else None for r in rows]))
    x.grid_toggle.setChecked(True)
    ok = wait_for(lambda: x._grid_shown and x._grid_index is not None and not x._grid_busy, 30)
    check("the grid's tiles come from the worker and replace the map (two fields: no colour bar below; the title "
          "names it; the menu offers the way back)", ok and w.explore_view.canvas._img is not None
          and not w.explore_view.colorbar.isVisible() and "Figure grid" in w.explore_view.title.text()
          and w.grid_action.text() == "Back to the Map" and w.explore_view.canvas.labels, x.grid_state.text())
    gpng, gpdf = tmp / "grid.png", tmp / "grid.pdf"
    x.save_grid(str(gpng))
    x.save_grid(str(gpdf))
    check("Save figure writes the grid as PNG and as PDF", gpng.is_file() and gpng.stat().st_size > 20_000
          and gpdf.is_file() and gpdf.stat().st_size > 2_000, f"{gpng.stat().st_size if gpng.is_file() else 0}")
    x._dragged(1, 1, 5, 5)
    check("a drag on the picture does nothing (the grid has no cells under the mouse)", not x.is_zoomed() and x._grid_shown)
    # the worker's tiles: resampled before colouring, the same pixels as colouring the whole plane first
    import grids as Gm
    req0 = x.grid_request()
    items = E.grid_items(req0)
    n0 = items[0]["img"].shape[0]
    rng = np.random.default_rng(3)
    items[0]["img"] = np.where(rng.random((2 * n0, 2 * n0)) < 0.1, 0.0, rng.random((2 * n0, 2 * n0)) * 5)
    items[0]["img"][::7, ::5] = np.nan                            # a log panel with empty cells and NaNs,
    items[0]["log"] = True                                         # twice the size of the other
    items[1]["img"] = -np.abs(rng.random((n0, n0)))                # no positive value at all (floor 1.0)
    items[1]["log"] = True
    T = n0 // 2
    rgb, _labels, _bar = E.grid_tiles(req0, items, max_tile=T)
    same = True
    for k, it in enumerate(items):                                 # the other order, inline: colour, then resample
        old, _ = Gm.colorize(it["img"], it["cmap"], log=it["log"], clip=(req0["clip"], 100 - req0["clip"]),
                             symmetric=it["symmetric"], vrange=(it["lo"], it["hi"]))
        ri = (np.arange(T) * old.shape[0]) // T
        ci = (np.arange(T) * old.shape[1]) // T
        gap = 0 if req0["merged"] else 6
        tile = rgb[0:T, k * (T + gap):k * (T + gap) + T]
        same = same and np.array_equal(tile, old[ri][:, ci])
    check("grid_tiles resamples before colouring: pixels identical to colouring the full plane first (log panels "
          "with NaN, empty cells, and one with no positive value; mixed sizes)", same and rgb.shape[0] == T)
    # a failed compose with a newer request waiting: the newer one is sent, the grid stays
    x._grid_pending = x.grid_request()
    x._grid_failed("simulated")
    stayed = x._grid_shown and x._grid_busy and x._grid_pending is None
    ok = wait_for(lambda: x._grid_shown and not x._grid_busy, 30)
    check("a failed compose with a newer request pending sends that request and keeps the grid",
          stayed and ok and x._grid_shown and not x.grid_state.text().startswith("⚠"), x.grid_state.text())
    x._grid_failed("simulated")
    ok = wait_for(lambda: not x._grid_shown and x._plane is not None and not x._busy, 30)
    check("a failed compose with nothing pending leaves the grid for the map and says why",
          ok and not x.grid_toggle.isChecked() and "simulated" in x.grid_state.text(), x.grid_state.text())
    x.grid_toggle.setChecked(True)
    ok = wait_for(lambda: x._grid_shown and x._grid_index is not None and not x._grid_busy, 30)
    check("the grid comes back on request", ok)
    x.field.setCurrentIndex((x.field.currentIndex() + 1) % x.field.count())
    ok = wait_for(lambda: x._plane is not None and not x._busy and not x._grid_shown, 30)
    check("changing the map brings the map back: the grid is off, its toggle too, the colour bar shows",
          ok and not x.grid_toggle.isChecked() and w.explore_view.colorbar.isVisible()
          and w.explore_view.streams.isVisible() and w.grid_action.text() == "Figure Grid")
    x.field.setCurrentIndex(x.field.findData(cur_field))
    wait_for(lambda: x._plane is not None and not x._busy, 30)
    # across redshifts: on the TNG-layout simulation (two snapshots with the same prefix), then back to the demo
    x.sim_combo.setCurrentIndex(x.sim_combo.findData(SIM))
    wait_for(lambda: not x._busy and x.current is not None and x.current.sim == SIM, 30)
    x.grid_set_layout(2, 1)
    x.grid_fill("redshifts")
    rows = [x.grid_row(i) for i in range(2)]
    fld = x.field.currentData()
    check("'this field across redshifts' lists this simulation's snapshots oldest first, the same field and prefix",
          [r[0].snap for r in rows if r] == [50, 99] and {r[1] for r in rows if r} == {fld}
          and len({r[0].prefix for r in rows if r}) == 1, str([(str(r[0].root), r[1]) if r else None for r in rows]))
    x.grid_toggle.setChecked(True)
    ok = wait_for(lambda: x._grid_shown and x._grid_index is not None and not x._grid_busy, 30)
    check("a 2 × 1 grid of two redshifts shows, one quantity: the colour bar below with the shared range",
          ok and w.explore_view.canvas._img is not None and w.explore_view.colorbar.isVisible(), x.grid_state.text())
    check("two snapshots of one box: 'merge the axes' is offered, the shared range stays a free choice",
          x.grid_merge.isEnabled() and x.grid_shared.isEnabled())
    x.grid_merge.setChecked(True)
    ok = wait_for(lambda: x._grid_shown and not x._grid_busy, 30)
    n_axes = len(x.grid_figure()[0].axes)
    check("merged: the saved figure has ONE colour bar (2 panels + 1 bar axes), the shared range implied (ticked, "
          "greyed)", ok and n_axes == 3 and x.grid_shared.isChecked() and not x.grid_shared.isEnabled(), str(n_axes))
    mpng = tmp / "grid_merged.png"
    x.save_grid(str(mpng))
    check("the merged figure saves", mpng.is_file() and mpng.stat().st_size > 20_000)
    i0 = x.index.value()
    x.step_slice(1)                                   # the → key
    ok = wait_for(lambda: x._grid_shown and x._grid_index == i0 + 1 and not x._grid_busy, 10)
    check("→ with the grid shown steps the slice for every panel: new tiles at the new position, the grid stays, "
          "the title says where", ok and x.index.value() == i0 + 1
          and x.position.text() in w.explore_view.title.text() and not x.grid_toggle.text().startswith("Show"),
          f"{ok} {x.index.value()} {x._grid_index} {w.explore_view.title.text()}")
    img1 = w.explore_view.canvas._img
    x.cmap.setCurrentIndex((x.cmap.currentIndex() + 1) % x.cmap.count())
    ok = wait_for(lambda: x._grid_shown and w.explore_view.canvas._img is not img1 and not x._grid_busy, 10)
    check("a colour change keeps the grid and recolours the tiles", ok and x._grid_shown)
    x.step_slice(-1)
    wait_for(lambda: x._grid_index == i0 and not x._grid_busy, 10)
    # the composer's columns: the output split into simulation, redshift and type (DTFE / PS-DTFE / a prefix)
    hdr = [x.grid_table.horizontalHeaderItem(c).text() for c in range(x.grid_table.columnCount())]
    r0 = [x.grid_table.cellWidget(0, c) for c in range(5)]
    check("the composer's rows: Simulation, Redshift, Type, Field, Component -- the output in three menus keyed as "
          "the Output menus are", hdr == list(E.GRID_COLS) and r0[0].currentData() == SIM and r0[1].currentData() == 50
          and r0[2].currentText() == G.type_label(x._by_root[r0[2].currentData()])
          and r0[2].currentData(0x0101) == x.grid_row(0)[0].prefix and r0[2].toolTip().endswith(".*"),
          f"{hdr} {[w_.currentText() for w_ in r0]} {r0[2].toolTip()!r}")
    prev_root = str(x.current.root)
    s50 = sim / "snapdir_050"
    std = s50 / "output"                                  # a standard-DTFE output beside the phase-space ones
    np.full(32 ** 3, 2.0, dtype=np.float32).tofile(str(std) + ".a_den")
    np.full(32 ** 3, 2.0, dtype=np.float32).tofile(str(s99 / "output") + ".a_den")     # ... at both snapshots
    alt_files = []                                        # ps_alt: a phase-space run at both snapshots, never the preferred prefix
    is_log = lambda f_: f_.name.startswith("ps_gui.runlog")    # noqa: E731  (by name: '.runlog.failed' / '.partial' too)
    for sd in (s50, s99):
        for f_ in sd.glob("ps_gui.*"):
            if f_.suffix != ".json" and not is_log(f_):
                shutil.copy(f_, sd / f_.name.replace("ps_gui.", "ps_alt."))
                alt_files.append(sd / f_.name.replace("ps_gui.", "ps_alt."))
    if not (s50 / "ps_output.a_den").exists():            # the production prefix at 050 for certain (type_order's 2nd key);
        for f_ in s50.glob("ps_gui.*"):                   # never over what the pipeline left there
            dst_ = s50 / f_.name.replace("ps_gui.", "ps_output.")
            if f_.suffix != ".json" and not is_log(f_) and not dst_.exists():
                shutil.copy(f_, dst_)
                alt_files.append(dst_)
    x.refresh_outputs()
    x.select_root(str(s50 / "ps_q2"))                     # a prefix that sorts AFTER ps_gui: the fill must keep the map's own run
    ok = wait_for(lambda: x._plane is not None and not x._busy and x.current is not None and x.current.prefix == "ps_q2", 30)
    x.grid_set_layout(1, 2)
    x.grid_fill("types")
    rows = [x.grid_row(i) for i in range(2)]
    typ0 = x.grid_table.cellWidget(0, E._C_TYPE)
    labels = [typ0.itemText(k) for k in range(typ0.count())]
    # the whole menu in type_order: DTFE, the production run, the preferred prefix (ps_q2),
    # then the rest by name -- built from what is listed at 050, so a run an earlier section left there still fits
    at50 = sorted({o_.prefix for _t, o_ in x.outputs if o_.sim == SIM and o_.snap == 50})
    want_types = ["DTFE", "PS-DTFE", "PS-DTFE · ps_q2"] + [f"PS-DTFE · {p}" for p in at50
                                                          if p not in ("output", "ps_output", "ps_q2")]
    check("'this snapshot across outputs': the map's own run (ps_q2, not the alphabetically first ps_*) and the standard "
          "DTFE of that snapshot side by side, DTFE first; the Type menu lists every output of that snapshot, in order: "
          "DTFE, the production PS-DTFE, the preferred ps_q2, then the rest by name",
          ok and [r[0].prefix for r in rows if r] == ["output", "ps_q2"] and labels == want_types and typ0.isEnabled(),
          f"{[r[0].prefix for r in rows if r]} {labels} want {want_types} (preferred {x._pref_prefix})")
    # type_order's 2nd key: from the standard DTFE the other estimator's pick is its DEFAULT prefix (ps_output), not
    # the first by name (ps_alt)
    x.select_root(str(std))
    ok_std = wait_for(lambda: x._plane is not None and not x._busy and x.current is not None and x.current.prefix == "output", 30)
    x.grid_set_layout(1, 2)
    x.grid_fill("types")
    std_rows = [x.grid_row(i) for i in range(2)]
    check("... from the standard DTFE: the production PS-DTFE run (ps_output) beside it, not the first by name (ps_alt)",
          ok_std and [r[0].prefix for r in std_rows if r] == ["output", "ps_output"],
          f"{[r[0].prefix for r in std_rows if r]} (preferred {x._pref_prefix})")
    # ... and the production run stays ABOVE a preferred prefix that sorts before it by name (ps_alt < ps_output): ps_q2
    # sorts after it, so one key ranking both alike would pass the menu check above
    x.select_root(str(s50 / "ps_alt"))
    ok_alt = wait_for(lambda: x._plane is not None and not x._busy and x.current is not None and x.current.prefix == "ps_alt", 30)
    x.grid_set_layout(1, 2)
    x.grid_fill("types")
    alt_rows = [x.grid_row(i) for i in range(2)]
    typ0_alt = x.grid_table.cellWidget(0, E._C_TYPE)
    alt_labels = [typ0_alt.itemText(k) for k in range(typ0_alt.count())]
    want_alt = ["DTFE", "PS-DTFE", "PS-DTFE · ps_alt"] + [f"PS-DTFE · {p}" for p in at50
                                                         if p not in ("output", "ps_output", "ps_alt")]
    check("... from ps_alt (a preferred prefix that sorts BEFORE ps_output): the Type menu still reads DTFE, the "
          "production PS-DTFE, then ps_alt, then the rest by name",
          ok_alt and [r[0].prefix for r in alt_rows if r] == ["output", "ps_alt"] and alt_labels == want_alt,
          f"{[r[0].prefix for r in alt_rows if r]} {alt_labels} want {want_alt} (preferred {x._pref_prefix})")
    x.select_root(str(s50 / "ps_q2"))                     # back to the ps_q2 map and its fill: the steps below use both
    ok = wait_for(lambda: x._plane is not None and not x._busy and x.current is not None and x.current.prefix == "ps_q2", 30)
    x.grid_set_layout(1, 2)
    x.grid_fill("types")
    rows = [x.grid_row(i) for i in range(2)]
    check("... the same box: 'merge the axes' is offered", x.grid_merge.isEnabled())
    x.grid_toggle.setChecked(True)
    ok = wait_for(lambda: x._grid_shown and x._grid_index is not None and not x._grid_busy, 30)
    tile_labels = list(w.explore_view.canvas.labels or [])
    check("the tiles are labelled by estimator, not by the raw prefix ('DTFE' and 'PS-DTFE · ps_q2')",
          ok and any(t[2].endswith("· DTFE") for t in tile_labels) and any(t[2].endswith("· PS-DTFE · ps_q2") for t in tile_labels),
          str(tile_labels))
    sent = []
    x._to_render_grid.connect(lambda req: sent.append(req))
    x.grid_set_row(1, x._by_root[str(s50 / "ps_alt")])   # row 1 = ps_alt (the preferred prefix is ps_q2): one recompose
    ok1 = wait_for(lambda: not x._grid_busy and len(sent) >= 1, 30)
    snap1 = x.grid_table.cellWidget(1, E._C_SNAP)
    snap1.setCurrentIndex(snap1.findData(99))             # row 1 (ps_alt) to z = 0: its type sticks
    ok2 = wait_for(lambda: not x._grid_busy and len(sent) >= 2, 30)
    r1 = x.grid_row(1)
    check("a row's redshift changed: its output type sticks (ps_alt, although snapshot 99 has ps_output and the preferred "
          "ps_q2 is absent there), the field too, and each change recomposes once", ok and ok1 and ok2 and r1 is not None
          and r1[0].snap == 99 and r1[0].prefix == "ps_alt" and r1[1] == rows[1][1] and len(sent) == 2,
          f"{r1 and (r1[0].snap, r1[0].prefix, r1[1])} {len(sent)}")
    snap0 = x.grid_table.cellWidget(0, E._C_SNAP)
    snap0.setCurrentIndex(snap0.findData(99))             # row 0 (DTFE) to z = 0: stays DTFE
    wait_for(lambda: not x._grid_busy and len(sent) >= 3, 30)
    r0_ = x.grid_row(0)
    check("a DTFE row stepped to a snapshot that has a DTFE run stays DTFE (the preferred prefix would say ps_q2)",
          r0_ is not None and r0_[0].snap == 99 and r0_[0].prefix == "output", f"{r0_ and (r0_[0].snap, r0_[0].prefix)}")
    Path(str(s99 / "output") + ".a_den").unlink()         # snapshot 99 loses its DTFE run
    x.refresh_outputs()                                   # (leaves the grid; row 0 at 099 falls back to a phase-space run)
    wait_for(lambda: not x._busy, 30)
    fell = x.grid_row(0)
    snap0 = x.grid_table.cellWidget(0, E._C_SNAP)
    snap0.setCurrentIndex(snap0.findData(50))             # back to z = 1: the row's own choice, DTFE, comes back
    back = x.grid_row(0)
    check("a row's chosen type survives a snapshot without it: at 099 it falls back to a phase-space run, stepped back "
          "to 050 it is DTFE again", fell is not None and fell[0].snap == 99 and G.estimator_label(fell[0]) == "PS-DTFE"
          and back is not None and back[0].snap == 50 and back[0].prefix == "output",
          f"{fell and (fell[0].snap, fell[0].prefix)} {back and (back[0].snap, back[0].prefix)}")
    x.grid_toggle.setChecked(True)
    wait_for(lambda: x._grid_shown and not x._grid_busy, 30)
    sim1 = x.grid_table.cellWidget(1, E._C_SIM)
    sim1.setCurrentIndex(sim1.findData(E.GRID_NONE))
    wait_for(lambda: not x._grid_busy, 30)
    check("a row's simulation set to '—' leaves that panel blank (its redshift and type menus empty)",
          x.grid_row(1) is None and x.grid_table.cellWidget(1, E._C_SNAP).count() == 0
          and x.grid_table.cellWidget(1, E._C_TYPE).count() == 0 and x._grid_shown)
    sim0 = x.grid_table.cellWidget(0, E._C_SIM)
    sim0.setCurrentIndex(sim0.findData(E.GRID_NONE))      # the last panel blanked while the grid is shown
    wait_for(lambda: not x._grid_busy and not x._busy, 30)
    check("the last panel blanked while the grid is shown: the map comes back with the warning, the rows stay blank "
          "(no silent refill from the map)", not x._grid_shown and x.grid_state.text().startswith("⚠ no panel")
          and x.grid_row(0) is None and x.grid_row(1) is None, f"{x._grid_shown} {x.grid_state.text()!r}")
    # a file opened by hand goes straight into a panel; two opened folders of one name are told apart
    opened = []
    for sub_ in ("opened_a", "opened_b"):
        d_ = tmp / sub_ / "elsewhere"
        d_.mkdir(parents=True, exist_ok=True)
        np.full(32 ** 3, 1.5, dtype=np.float32).tofile(str(d_ / "foo.a_den"))
        opened.append(d_ / "foo")
    ok = x.open_file(str(opened[0]) + ".a_den")
    wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(opened[0]), 30)
    x.grid_set_row(0, x._by_root[str(opened[0])])
    got = x.grid_row(0)
    check("a file opened by hand can be placed in a panel at once (its 'Opened files' group is in the row's menu)",
          ok and got is not None and str(got[0].root) == str(opened[0])
          and x.grid_table.cellWidget(0, E._C_SIM).currentData() == E.GROUP_OPENED, f"{ok} {got}")
    x.open_file(str(opened[1]) + ".a_den")
    wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(opened[1]), 30)
    menu = x.grid_table.cellWidget(0, E._C_SNAP)
    texts = [menu.itemText(k) for k in range(menu.count())]
    check("two opened folders named 'elsewhere' read 'opened_a/elsewhere' and 'opened_b/elsewhere' in the Redshift menu, "
          "and the row kept its output", texts == ["opened_a/elsewhere", "opened_b/elsewhere"]
          and x.grid_row(0) is not None and str(x.grid_row(0)[0].root) == str(opened[0]), str(texts))
    # a refresh re-lists row 0's opened file under the custom snapshots (its folder joined them): the row follows its
    # OUTPUT into that group
    w.custom_dirs.append(str(opened[0].parent))
    try:
        x.refresh_outputs()
        wait_for(lambda: not x._busy, 30)
        moved, grp0 = x.grid_row(0), x.grid_table.cellWidget(0, E._C_SIM).currentData()
    finally:
        w.custom_dirs.remove(str(opened[0].parent))
    x.refresh_outputs()                                   # opened_a left every list: opened again, opened_b shown as before
    x.open_file(str(opened[0]) + ".a_den")
    x.select_root(str(opened[1]))
    wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(opened[1]), 30)
    check("a row's opened file whose folder then joins the custom snapshots: after the refresh the row keeps that output, "
          "its Simulation now 'Custom snapshots'", moved is not None and str(moved[0].root) == str(opened[0])
          and grp0 == E.GROUP_CUSTOM, f"{moved and moved[0].root} {grp0}")
    # the snapshot key: a simulation output with no number -> its folder; a custom run -> the snapshot FILE it read
    kd = tmp / "keys"; kd.mkdir(exist_ok=True)
    for nm, side_ in (("a", {"input_file": "~/snaps/one.hdf5"}), ("b", {"input_file": "~/snaps/one.hdf5"}),
                      ("c", {"input_file": "~/snaps/two.hdf5"}), ("d", None)):
        np.full(8, 1.0, dtype=np.float32).tofile(str(kd / f"{nm}.a_den"))
        if side_:
            (kd / f"{nm}.gui.json").write_text(json.dumps(side_))
    ko = {nm: G.OutputSet(kd / nm, box=None) for nm in "abcd"}
    weird = G.OutputSet(kd / "d", box=None, sim="X", snap=None)
    keys = {nm: E.ExploreControls._grid_snap_key(o) for nm, o in ko.items()}
    check("the composer's snapshot key: custom runs of ONE snapshot file share it whatever their names, another file "
          "differs, no sidecar -> the folder, an unnumbered snapdir -> its folder (not '?')",
          keys["a"] == keys["b"] == str(Path("~/snaps/one.hdf5").expanduser().resolve()) and keys["c"] != keys["a"]
          and keys["d"] == str(kd) and E.ExploreControls._grid_snap_key(weird) == str(kd), str(keys))
    # the sidecar at a job's start never overwrites one that describes grids already on disk; the finish does
    sspec = rs.CustomSpec(input_file=str(kd / "one.hdf5"), estimator="dtfe", output_dir=str(kd), output_name="side")
    (kd / "side.gui.json").write_text(json.dumps({"estimator": "ps", "note": "the old PS run"}))
    w._register_custom_output(sspec)
    kept_old = json.loads((kd / "side.gui.json").read_text()).get("note") == "the old PS run"
    w._register_custom_output(sspec, final=True)
    final_ = json.loads((kd / "side.gui.json").read_text())
    (kd / "side.gui.json").unlink()
    w._register_custom_output(sspec)
    fresh = json.loads((kd / "side.gui.json").read_text())
    check("a re-run under an old name keeps the old sidecar at its start (a stopped run leaves the old grids), rewrites it "
          "when it finishes, and a fresh name gets one at the start", kept_old and final_.get("estimator") == "dtfe"
          and "note" not in final_ and fresh.get("estimator") == "dtfe", f"{kept_old} {final_} {fresh}")
    cli_spec = rs.CustomSpec(input_file=str(kd / "one.hdf5"), estimator="ps", output_dir=str(kd), output_name="cli")
    np.ones(8, np.float32).tofile(str(kd / "cli.a_den"))                 # grids a CLI run left, no sidecar
    w._register_custom_output(cli_spec)
    no_side = not (kd / "cli.gui.json").exists()
    w._register_custom_output(cli_spec, final=True)
    check("grids without a sidecar are not described at a job's START (a CLI run's); the finish writes one, with no .tmp left",
          no_side and (kd / "cli.gui.json").is_file() and not (kd / "cli.gui.json.tmp").exists())
    bad_spec = rs.CustomSpec(input_file=str(kd / "one.hdf5"), estimator="ps", output_dir=str(kd), output_name="bad")
    (kd / "bad.gui.json.tmp").mkdir()                                     # the temp file's name taken by a folder: the write fails
    w.log.clear()
    w._register_custom_output(bad_spec)
    check("a sidecar that cannot be written is logged ('!! cannot write the settings sidecar'), not swallowed",
          "!! cannot write the settings sidecar bad.gui.json" in w.log.toPlainText(), w.log.toPlainText()[-200:])
    # ... and through a Run-button job's real start: _begin clears the log FIRST, then writes
    # the sidecar, so the line survives. _next_step held: the finish would write (and log) the sidecar again
    idle = w.proc is None
    w.log.appendPlainText("an earlier job's log")
    w._next_step = lambda: None
    try:
        w._begin([], A.OWN, bad_spec, None)
    finally:
        del w._next_step
    log_ = w.log.toPlainText()
    check("... a job's start (_begin from the Run button) clears the old log, THEN logs the '!! cannot write' line: it survives",
          idle and "an earlier job's log" not in log_ and log_.count("!! cannot write the settings sidecar bad.gui.json") == 1,
          log_[-300:])
    if str(kd) in w.custom_dirs:
        w.custom_dirs.remove(str(kd))
    shutil.rmtree(kd)
    # custom runs of one NAME in two folders (the Custom tab's default name is the input file's
    # stem) -- the row's choice sticks by its root and estimator, duplicate labels get their folder, deep paths tell
    in_dir = tmp / "cust_in"; in_dir.mkdir(exist_ok=True)
    cds = {k: tmp / f"cust_{k}" for k in ("dtfe", "ps", "ps2", "z")}
    for k, d_ in cds.items():
        d_.mkdir(exist_ok=True)
    for k, est in (("dtfe", "dtfe"), ("ps", "ps"), ("ps2", "ps")):
        for nm in ("X", "Y"):
            if k == "ps2" and nm == "Y":
                continue
            np.full(32 ** 3, 1.0 + 0.1 * (nm == "Y"), dtype=np.float32).tofile(str(cds[k] / f"{nm}.a_den"))
            (cds[k] / f"{nm}.gui.json").write_text(json.dumps({"estimator": est, "input_file": str(in_dir / f"{nm}.hdf5"), "box_mpc": [0, 100] * 3}))
    for nm, fam in (("A", "TNG50-3"), ("B", "TNG100-3")):
        np.full(32 ** 3, 1.0, dtype=np.float32).tofile(str(cds["z"] / f"{nm}.a_den"))
        (cds["z"] / f"{nm}.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(in_dir / fam / "snapdir_099" / "combined_099.hdf5"), "box_mpc": [0, 100] * 3}))
    for k in ("dupA", "dupB"):                            # two more PS runs X of X.hdf5, in two folders both named 'out':
        cds[k] = tmp / k / "out"                          # the Type label's third stage (the full folder)
        cds[k].mkdir(parents=True, exist_ok=True)
        np.full(32 ** 3, 1.0, dtype=np.float32).tofile(str(cds[k] / "X.a_den"))
        (cds[k] / "X.gui.json").write_text(json.dumps({"estimator": "ps", "input_file": str(in_dir / "X.hdf5"), "box_mpc": [0, 100] * 3}))
    w.custom_dirs += [str(d_) for d_ in cds.values()]
    x.refresh_outputs()
    x.select_root(str(cds["ps"] / "X"))
    wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(cds["ps"] / "X"), 30)
    x.grid_set_layout(1, 2)
    x.grid_fill("types")
    rows = [x.grid_row(i) for i in range(2)]
    typ1 = x.grid_table.cellWidget(1, E._C_TYPE)
    labels = [typ1.itemText(k) for k in range(typ1.count())]
    check("'across outputs' on a custom PS run named X: the DTFE run X of the same snapshot file (another folder) beside it; "
          "two PS runs of that name are told apart by their folder in the Type menu",
          [str(r[0].root) for r in rows if r] == [str(cds["dtfe"] / "X"), str(cds["ps"] / "X")]
          and "PS-DTFE · X (cust_ps)" in labels and "PS-DTFE · X (cust_ps2)" in labels and "DTFE · X" in labels, f"{rows} {labels}")
    by_label = {typ1.itemText(k): typ1.itemData(k) for k in range(typ1.count())}
    want_dup = {f"PS-DTFE · X ({cds[k]})": str(cds[k] / "X") for k in ("dupA", "dupB")}
    check("... two more of them in two folders both named 'out' read with their FULL folder, each entry its own run; "
          "the told-apart ones keep the short folder",
          all(by_label.get(lab) == root_ for lab, root_ in want_dup.items()) and len(labels) == len(set(labels))
          and by_label.get("PS-DTFE · X (cust_ps)") == str(cds["ps"] / "X"), str(by_label))
    snap1 = x.grid_table.cellWidget(1, E._C_SNAP)
    key_y = E.ExploreControls._grid_snap_key(x._by_root[str(cds["ps"] / "Y")])
    key_x = E.ExploreControls._grid_snap_key(x._by_root[str(cds["ps"] / "X")])
    snap1.setCurrentIndex(snap1.findData(key_y))
    away = x.grid_row(1)
    snap1.setCurrentIndex(snap1.findData(key_x))
    back = x.grid_row(1)
    check("a PS row of name X stepped to Y (PS there) and back comes back as PS X, not the DTFE run of the same name",
          away is not None and str(away[0].root) == str(cds["ps"] / "Y") and back is not None and str(back[0].root) == str(cds["ps"] / "X"),
          f"{away and away[0].root} {back and back[0].root}")
    typ1.setCurrentIndex(typ1.findData(str(cds["ps2"] / "X")))           # the user's own pick: the second PS run
    snap1.setCurrentIndex(snap1.findData(key_y))
    snap1.setCurrentIndex(snap1.findData(key_x))
    check("the user's pick of the second PS run X survives a step away and back (its root is remembered)",
          x.grid_row(1) is not None and str(x.grid_row(1)[0].root) == str(cds["ps2"] / "X"), str(x.grid_row(1) and x.grid_row(1)[0].root))
    texts = [snap1.itemText(k) for k in range(snap1.count())]
    check("two custom runs of 'snapdir_099/combined_099.hdf5' from two simulations read with their simulation folder; X.hdf5 "
          "and Y.hdf5 stay short", "TNG50-3/snapdir_099/combined_099.hdf5" in texts and "TNG100-3/snapdir_099/combined_099.hdf5" in texts
          and "X.hdf5" in texts and "Y.hdf5" in texts, str(texts))
    x.grid_fill("redshifts")
    check("'across redshifts' from a custom PS run keeps to ITS estimator (X and Y of the PS folder, not the DTFE run of X)",
          sorted(str(r[0].root) for r in [x.grid_row(i) for i in range(2)] if r) == sorted([str(cds["ps"] / "X"), str(cds["ps"] / "Y")]),
          str([r and str(r[0].root) for r in [x.grid_row(i) for i in range(2)]]))
    # the newest NUMBERED snapshot is a simulation row's default, not an unnumbered folder; numbers come first
    backup = sim / "snapdir_backup"; backup.mkdir(exist_ok=True)
    shutil.copy(s50 / "ps_gui.a_den", backup / "ps_gui.a_den")
    x.refresh_outputs()
    sim0 = x.grid_table.cellWidget(0, E._C_SIM)
    sim0.setCurrentIndex(sim0.findData(E.GRID_NONE))
    sim0.setCurrentIndex(sim0.findData(SIM))
    snap0 = x.grid_table.cellWidget(0, E._C_SNAP)
    texts = [snap0.itemText(k) for k in range(snap0.count())]
    check("a blank row set to the simulation: the Redshift menu lists the numbers first, then '(snapdir_backup)', and "
          "defaults to the newest number", texts[-1].endswith("(snapdir_backup)") and snap0.currentData() == 99
          and [snap0.itemData(k) for k in range(snap0.count())][:2] == [50, 99], f"{texts} {snap0.currentData()}")
    shutil.rmtree(backup)
    x.refresh_outputs()
    # two estimators at two redshifts: the tiles and the saved figure name the estimator; every cell menu has a tooltip
    x.grid_set_row(0, x._by_root[str(std)])                                   # DTFE at 050
    x.grid_set_row(1, x._by_root[str(s99 / "ps_gui")])                        # PS-DTFE at 099
    x.grid_merge.setChecked(False)                                            # titles per panel (merged: inside labels)
    x.grid_toggle.setChecked(True)
    ok = wait_for(lambda: x._grid_shown and x._grid_index is not None and not x._grid_busy, 30)
    tl = [t[2] for t in (w.explore_view.canvas.labels or [])]
    titles = [a.get_title() for a in x.grid_figure()[0].axes if a.get_title()]
    check("a DTFE panel at z = 1 beside a PS-DTFE one at z = 0: both the tiles and the saved figure's titles name the estimator",
          ok and any("· DTFE" in t for t in tl) and any("PS-DTFE" in t for t in tl)
          and any("DTFE" in t and "PS-DTFE" not in t for t in titles) and any("PS-DTFE" in t for t in titles), f"{tl} {titles}")
    fld0 = x.grid_table.cellWidget(0, E._C_FLD)
    check("every cell menu carries its text as a tooltip (the narrow columns clip it)",
          fld0.toolTip() == fld0.currentText() and x.grid_table.cellWidget(0, E._C_SIM).toolTip() == SIM, f"{fld0.toolTip()!r}")
    sent.clear()                                                              # (the signal is connected above: one slot)
    x.grid_set_row(1, x._by_root[str(s50 / "ps_gui")], field="density", component="value")
    wait_for(lambda: not x._grid_busy, 30)
    spin(200)
    check("grid_set_row with a field and a component while the grid is shown recomposes exactly once",
          len(sent) == 1 and x.grid_row(1) is not None and x.grid_row(1)[1] == "density", str(len(sent)))
    x.grid_toggle.setChecked(False)
    wait_for(lambda: not x._grid_shown and not x._busy, 30)
    for i in range(2):
        simw = x.grid_table.cellWidget(i, E._C_SIM)
        simw.setCurrentIndex(simw.findData(E.GRID_NONE))
    x.grid_toggle.setChecked(True)
    ok = wait_for(lambda: x._grid_shown and not x._grid_busy, 30)
    check("the grid turned on with every panel blank is filled from the map", ok and x.grid_row(0) is not None
          and str(x.grid_row(0)[0].root) == str(x.current.root) and x.grid_row(1) is not None, str(x.grid_row(0)))
    x.grid_toggle.setChecked(False)
    wait_for(lambda: not x._grid_shown and not x._busy, 30)
    # a job's finish: the sidecar is written BEFORE Explore is refreshed, and from a COPY of the spec taken at the start
    old_custom, old_tab = w.custom, w.tabs.currentIndex()  # restored below: the later sections run THE demo again
    demo3 = rs.demo_spec(tmp / "demo3")
    demo3.estimator = "ps"
    root3 = demo3.output_root()
    root3.parent.mkdir(parents=True, exist_ok=True)
    Path(str(root3) + ".gui.json").write_text(json.dumps({"estimator": "dtfe", "note": "an old DTFE run"}))
    w.custom = demo3
    w._load_into_widgets()
    w.tabs.setCurrentIndex(A.OWN)
    qa.processEvents()
    w.run_btn.click()
    spin(300)
    w.o_dtfe.setChecked(True)                              # edited WHILE the job runs: must not reach this job's sidecar
    w.o_name.setText("demo3_edited")
    w.o_name.editingFinished.emit()
    dt = wait_idle(w, 300)
    side3 = json.loads(Path(str(root3) + ".gui.json").read_text())
    o3 = x._by_root.get(str(root3))
    check(f"a PS re-run under an old DTFE name ({dt:.0f} s): the finished sidecar says PS, the edits made during the run "
          "(estimator, name) reached neither it nor a stray file, and Explore's listing (refreshed after the write) calls it PS-DTFE",
          w.status.text() == "Finished" and side3.get("estimator") == "ps" and "note" not in side3
          and not Path(str(root3.parent / "demo3_edited") + ".gui.json").exists()
          and o3 is not None and G.estimator_label(o3) == "PS-DTFE", f"{w.status.text()} {side3} {o3 and G.estimator_label(o3)}")
    w.custom = old_custom
    w._load_into_widgets()
    w.tabs.setCurrentIndex(old_tab)                        # the zoom and server menu actions live on the Explore tab
    qa.processEvents()
    if str(root3.parent) in w.custom_dirs:
        w.custom_dirs.remove(str(root3.parent))
    shutil.rmtree(root3.parent, ignore_errors=True)
    for d_ in cds.values():
        if str(d_) in w.custom_dirs:
            w.custom_dirs.remove(str(d_))
        shutil.rmtree(d_)
    for k in ("dupA", "dupB"):
        shutil.rmtree(tmp / k)
    shutil.rmtree(in_dir)
    for o_ in opened:
        shutil.rmtree(o_.parent.parent)
    Path(str(std) + ".a_den").unlink()
    for f_ in alt_files:
        f_.unlink()
    x.refresh_outputs()
    x.select_root(prev_root)
    wait_for(lambda: x._plane is not None and not x._busy and x.current is not None and str(x.current.root) == prev_root, 30)
    x.grid_set_layout(2, 1)
    x.grid_fill("redshifts")
    x.grid_merge.setChecked(True)
    x.grid_toggle.setChecked(True)
    wait_for(lambda: x._grid_shown and not x._grid_busy, 30)
    x.grid_set_row(1, x._by_root[cur_root])          # the demo run: a box of another size
    ok = wait_for(lambda: not x._grid_busy, 30)
    n_axes = len(x.grid_figure()[0].axes)
    check("a panel from a box of another size greys 'merge the axes' out; the figure falls back to a bar per panel",
          ok and not x.grid_merge.isEnabled() and n_axes == 4 and x.grid_shared.isEnabled(),
          f"{x.grid_merge.isEnabled()} {n_axes}")
    x.grid_merge.setChecked(False)
    x.grid_toggle.setChecked(False)
    x.select_root(cur_root)
    ok = wait_for(lambda: x._plane is not None and not x._busy and x.current is not None
                  and str(x.current.root) == cur_root and not x._grid_shown, 30)
    check("back on the demo output with its map", ok and x.field.currentData() == cur_field, f"{x.current and x.current.root} {x.field.currentData()}")
    plane0 = x._plane
    x._pending = dict(x._req)
    x._render_failed("simulated")
    kept = x._busy and x._plane is plane0 and x._pending is None
    ok = wait_for(lambda: not x._busy and x._plane is not None, 30)
    check("a failed slice with a newer request pending sends that request and keeps the picture meanwhile",
          kept and ok and w.explore_view.canvas._img is not None)
    img = w.explore_view.canvas._img
    return img


def _zoom(qa, w, x, QTest, img):
    """Zooms through the query server: drags, clicks, timing, Back, Zoom Out and late results."""
    print("zoom:")
    x.zoom_res.setValue(96)
    check("no zoom yet: Zoom Out is off in the menu and on the tab", not w.zoom_out_action.isEnabled()
          and not x.zoom_out_btn.isEnabled() and not x.is_zoomed())
    # the default kind, Magnify: the picture magnified, nothing evaluated (no server request, no new plane)
    canvas = w.explore_view.canvas
    plane_before = x._plane
    check("the zoom's default kind is Magnify", x.zoom_kind.value() == "view")
    x._dragged(img.height() // 4, img.width() // 4, img.height() // 2, img.width() // 2)
    qa.processEvents()
    v = canvas.view
    check("Magnify: a drag shows that part of the same picture at once (no request, the same plane), Zoom Out on "
          "in the menu and on the tab, the zoom line says so",
          v is not None and not x._zoom_pending and not x.is_zoomed() and x._plane is plane_before
          and abs(v[0] - 0.25) < 0.02 and abs(v[1] - 0.25) < 0.02 and w.zoom_out_action.isEnabled()
          and x.zoom_out_btn.isEnabled() and x.zoom_state.text().startswith("magnified"), f"{v} {x.zoom_state.text()}")
    x.zoom_out()
    qa.processEvents()
    check("... Zoom Out shows the whole picture again", canvas.view is None and not w.zoom_out_action.isEnabled()
          and not x.zoom_out_btn.isEnabled() and x.zoom_state.text() == "", f"{canvas.view} {x.zoom_state.text()!r}")
    x.zoom_kind.set_value("point")                    # the rest: point values through the query server
    x._dragged(img.height() // 4, img.width() // 4, img.height() // 2, img.width() // 2)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending, 60)
    z = x._zoom
    check("dragging a rectangle evaluates the region through the server at the zoom resolution",
          ok and x._plane.shape == (96, 96) and w.explore_view.canvas._img.width() == 96
          and z["depth"] == 1 and z["a0"][0] > 0 and z["a0"][1] < 100 and z["a1"][0] > 0 and z["a1"][1] < 100
          and "zoom 96²" in w.explore_view.title.text() and w.zoom_out_action.isEnabled() and x.zoom_out_btn.isEnabled(),
          f"{ok} {getattr(x._plane, 'shape', None)} {z}")
    ax_ = w.explore_view.canvas.axes
    check("... and the axes follow the zoomed region", ax_ is not None and abs(ax_["x"][0] - z["a0"][0]) < 1e-9
          and abs(ax_["x"][1] - z["a0"][1]) < 1e-9 and abs(ax_["y"][0] - z["a1"][0]) < 1e-9, str(ax_))
    f0 = x._zoom_fields
    x.field.setCurrentIndex(x.field.findData("velocity"))
    qa.processEvents()
    check("another field inside the zoom comes from the same evaluation (no new query)",
          x._zoom_fields is f0 and x.is_zoomed() and x._plane.shape == (96, 96) and "velocity" in w.explore_view.title.text())
    x.log.setChecked(not x.log.isChecked())
    qa.processEvents()
    check("... and so does a colour change", x._zoom_fields is f0 and x.is_zoomed())
    x.field.setCurrentIndex(x.field.findData("density"))
    qa.processEvents()
    pt = x._point(10, 20)
    check("hovering inside the zoom reports a position inside the zoomed region",
          pt is not None and z["a0"][0] <= pt[0][0] <= z["a0"][1] and z["a1"][0] <= pt[0][1] <= z["a1"][1], str(pt))
    got = []
    w.explore_view.canvas.dragged.connect(lambda *a: got.append(a))
    canvas = w.explore_view.canvas
    t = canvas._target()
    p0 = QPointF(t.left() + t.width() * 0.3, t.top() + t.height() * 0.3).toPoint()
    p1 = QPointF(t.left() + t.width() * 0.6, t.top() + t.height() * 0.6).toPoint()
    QTest.mousePress(canvas, A.Qt.LeftButton, pos=p0)
    QTest.mouseMove(canvas, QPointF(t.left() + t.width() * 0.45, t.top() + t.height() * 0.45).toPoint())
    QTest.mouseMove(canvas, p1)
    QTest.mouseRelease(canvas, A.Qt.LeftButton, pos=p1)
    qa.processEvents()
    ok = wait_for(lambda: x.is_zoomed() and x._zoom["depth"] == 2 and not x._zoom_pending, 60)
    check("a real mouse drag on the map zooms again, one level deeper, inside the first zoom",
          got and ok and x._zoom["a0"][0] >= z["a0"][0] and x._zoom["a0"][1] <= z["a0"][1], f"{got} {x._zoom and x._zoom['depth']}")
    QTest.mousePress(canvas, A.Qt.LeftButton, pos=p0)
    QTest.mouseRelease(canvas, A.Qt.LeftButton, pos=p0)
    qa.processEvents()
    check("a press and release without a drag is still a click (a query, not a zoom)",
          x._zoom["depth"] == 2 and w.explore_view.canvas.marker is not None)
    check("each zoom reports how long it took: the timer beside the progress bar and the state line, the bar gone",
          x.zoom_time.text().endswith(" s") and " s; drag again" in x.zoom_state.text() and not x.zoom_progress.isVisible(),
          f"{x.zoom_time.text()} | {x.zoom_state.text()}")
    f2 = x._zoom_fields
    x.zoom_back_btn.click()
    qa.processEvents()
    check("Back returns to the previous zoom level from memory, without a new evaluation",
          x.is_zoomed() and x._zoom["depth"] == 1 and x._zoom_fields is f0 and x._plane.shape == (96, 96)
          and not x._zoom_pending, str(x._zoom and x._zoom["depth"]))
    x._dragged(*got[0])                               # the same rectangle as the real drag above
    qa.processEvents()
    check("dragging the same rectangle again brings that zoom back from memory at once",
          x.is_zoomed() and x._zoom["depth"] == 2 and x._zoom_fields is f2 and not x._zoom_pending
          and "from memory" in x.zoom_state.text() and x.zoom_time.text() == "from memory", x.zoom_state.text())
    x.zoom_back_btn.click()
    qa.processEvents()
    w.zoom_out_action.trigger()                       # Explore > Zoom Out
    ok = wait_for(lambda: not x.is_zoomed() and not x._busy and x._plane is not None and x._plane.shape == (64, 64), 30)
    check("Zoom Out returns to the slice from disk", ok and not w.zoom_out_action.isEnabled() and x.zoom_state.text() == "")
    check("... and Back is off again (no zoom history on the slice)", not x.zoom_back_btn.isEnabled())
    # a zoom that lands after the slice changed is not drawn in the new slice's frame (it is memoised);
    # with a zoom on screen, a slice result asked for before it landed (or its failure) leaves it; the zoom keeps to
    # the files it was made from (a re-run under the same name drops it). Zoom results stood in for (memo=True)
    import types as _types
    o_, ax0, i0 = x.current, x.axis.currentIndex(), x.index.value()
    shp = [8, 8, 8]
    shp[ax0] = 1                                          # the slice axis is squeezed out
    fz = _types.SimpleNamespace(density=np.full(shp, 3.0), streams=None, caustic=None, velocity=None, dispersion=None,
                                sigma=None, velocity_gradient=None, offsets=None)
    zr = {"output": o_, "rest": [a for a in range(3) if a != ax0], "a0": (20.0, 30.0), "a1": (40.0, 50.0), "res": 8,
          "depth": 1, "memo": True, "seconds": 0.0, "stamp": x._file_stamp(o_)}
    axes0 = w.explore_view.canvas.axes
    x._zoomed(dict(zr, axis=(ax0 + 1) % 3, index=i0), fz)
    other_axis = (x._zoom is None, x.zoom_state.text())
    x._zoomed(dict(zr, axis=ax0, index=(i0 + 1) % o_.n), fz)
    other_index = (x._zoom is None, x.zoom_state.text())
    check("a zoom that finished after the slice axis or index changed is not shown (the map keeps the slice and its "
          "axes), and the state line says so", other_axis[0] and other_index[0] and x._plane.shape == (64, 64)
          and all("finished after the slice changed" in t for t in (other_axis[1], other_index[1]))
          and w.explore_view.canvas.axes == axes0, f"{other_axis} {other_index}")
    x._zoomed(dict(zr, axis=ax0, index=i0), fz)
    zplane = x._plane
    check("... a zoom of the slice on screen is shown", x.is_zoomed() and x._zoom_fields is fz and zplane.shape == (8, 8))
    x._rendered({"request": dict(x._req), "plane": np.zeros((64, 64)), "rgb": None, "vrange": (0.0, 1.0)})
    x._render_failed("simulated")
    zax = w.explore_view.canvas.axes
    check("... while it is, a late slice result and a late slice failure leave the zoom (its plane and its axes)",
          x.is_zoomed() and x._plane is zplane and w.explore_view.canvas._img is not None
          and abs(zax["x"][0] - 20.0) < 1e-9 and abs(zax["x"][1] - 30.0) < 1e-9, str(zax))
    c0 = x.cmap.currentIndex()
    x.cmap.setCurrentIndex((c0 + 1) % x.cmap.count())
    qa.processEvents()
    kept = x.is_zoomed() and x._zoom_fields is fz
    x.cmap.setCurrentIndex(c0)
    qa.processEvents()
    k_ = x._memo_key(o_, ax0, i0, zr["a0"], zr["a1"], 8, True)
    check("... a colour change keeps it (the files unchanged: its stamp matches); the memory key holds the same "
          "stamp at [6] and 'exact' last", kept and x.is_zoomed() and k_[-1] is True and k_[6] == x._file_stamp(o_)
          == zr["stamp"], str(k_))
    g_ = next(iter(o_.files.values())).path
    st_ = g_.stat()
    os.utime(g_, ns=(st_.st_atime_ns, st_.st_mtime_ns + 2_000_000_000))      # a re-run rewrote it (a coarse clock too)
    try:
        x.refresh_outputs()
        ok = wait_for(lambda: not x._busy and x._plane is not None and x._plane.shape == (64, 64), 30)
        check("... after a re-run rewrote the grids, a refresh drops the zoom and shows the new grids' slice",
              ok and x._zoom is None and x.zoom_state.text() == "" and not x.zoom_out_btn.isEnabled(), x.zoom_state.text())
    finally:
        os.utime(g_, ns=(st_.st_atime_ns, st_.st_mtime_ns))


def _zoom_progress(w, tmp, x, img):
    """A composite query server: its settings (no residency from the launcher), a zoom's progress over its
    partitions, cache paths."""
    # a COMPOSITE query server (a large snapshot's): its zoom requests report their progress over the
    # partitions they visit (--serve-progress), which the bar follows and the state line sums up
    print("zoom progress on a composite query server:")
    w.server_action.trigger()                         # stop the single-tessellation server
    ok = wait_for(lambda: x.server_phase() == "stopped", 30)
    # with the server stopped and no partition set: the residency is the binary's, and the button after a restore
    from PySide6.QtWidgets import QLabel
    kw = x.server_kwargs()
    check("the query server gets no partition count and no residency from the launcher (the binary splits a big "
          "snapshot itself and fits the partitions it keeps in memory to the free memory); no 'Partitions in memory' "
          "control is left",
          ok and kw is not None and "resident" not in kw and "partition" not in kw and not hasattr(x, "resident")
          and "resident" not in x.state()
          and not [lab for lab in x.findChildren(QLabel) if "Partitions in memory" in lab.text()], str(kw))
    check("... and the query server runs in balanced, beside the launcher (run_mode='balanced', D25), with DTFE_GPU "
          "pinned to auto (L2: the program picks, and a login shell's export must not reach it)",
          kw is not None and kw.get("run_mode") == "balanced" and kw.get("env") == {"DTFE_GPU": "auto"}, str(kw))
    x.server_state.setText(E.NO_SNAPSHOT_TEXT)
    x.restore_state({"snapshots": {}, "resident": 3})      # an older state, with the residency it once held
    check("a restore re-judges the server button (its stale 'no snapshot known' goes once the snapshot is known); an "
          "older state's residency is not read",
          x.server_btn.isEnabled() and x.server_state.text() != E.NO_SNAPSHOT_TEXT
          and "resident" not in (x.server_kwargs() or {}), x.server_state.text())
    # a phase-space output whose Lagrangian positions cannot be found (its IC file on a disk not mounted): the button
    # is held and the state line says why and where to pick them; ICs chosen by hand are passed, and remembered
    real = G.server_settings
    ps_out = bool((x.server_kwargs() or {}).get("phase_space"))
    try:
        G.server_settings = lambda *a, **k: dict(real(*a, **k), lagrangian_input=str(tmp / "unmounted" / "ics.hdf5"))
        x._refresh_server_button()
        held = (not x.server_btn.isEnabled() and "not there" in x.server_state.text() and "ICs…" in x.server_state.text()
                and not x.ics_btn.isHidden())
        why_held = (x.server_btn.isEnabled(), x.server_state.text(), x.ics_btn.isHidden(), ps_out)
    finally:
        G.server_settings = real
    x._refresh_server_button()
    check("a phase-space output without its ICs is held: the Source line names the missing file and ICs…; once they "
          "are there again the button comes back with the tessellation's state",
          ps_out and held and x.server_btn.isEnabled() and x.server_state.text().startswith("Tessellation: "),
          f"{why_held} {x.server_state.text()}")
    hand = tmp / "hand_ics.hdf5"
    hand.write_bytes(b"ics")
    x._ics[x._ics_key(x.current)] = str(hand)
    check("ICs chosen by hand reach the server's arguments and the remembered state",
          (x.server_kwargs() or {}).get("lagrangian_input") == str(hand)
          and x.state()["ics"] == {x._ics_key(x.current): str(hand)}, str(x.server_kwargs()))
    x._ics.clear()
    x.server_partition = 2
    x.cache_edit.setText(str(tmp / "tess_comp"))
    w.server_action.trigger()
    wait_for(lambda: not x._server_starting, 300)
    check("the demo snapshot's server starts as a 2x2x2 composite", x._server_running and x._server.n_partitions == 8,
          x.server_state.text())
    argv = [str(a) for a in (getattr(x._server.est, "command", None) or [])]
    check("... its binary was started with '--run-mode balanced' (dtfelib's Estimator(run_mode=...))",
          any(argv[i:i + 2] == ["--run-mode", "balanced"] for i in range(len(argv))), " ".join(argv))
    maxima = []
    x.zoom_progress.valueChanged.connect(lambda _v: maxima.append(x.zoom_progress.maximum()))
    x._dragged(img.height() // 4, img.width() // 4, img.height() // 2, img.width() // 2)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending, 120)
    sm = x._zoom.get("summary") if ok else None
    check("the bar runs over the partitions the request visits, and the state line says how many and how many "
          "were loaded from disk",
          ok and sm is not None and sm["total"] == 8 and 1 <= sm["partitions"] <= 8
          and max(maxima or [0]) == sm["partitions"] and f"{sm['partitions']} of 8 partitions" in x.zoom_state.text(),
          f"{x.zoom_state.text()} | {maxima[-3:]} | {sm}")
    # the cache keys hold canonical paths (canonical_path.h): the launcher's lookup must match a symlinked
    # name of the snapshot as well, or its estimate would call cached partitions missing
    import grids as Gm
    kwc = x.server_kwargs() or {}
    snapp = Path(str(kwc.get("snapshot", "")))
    link = tmp / "snaplink"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(snapp.parent)
    sets_abs = Gm.cached_partition_sets(tmp / "tess_comp", snapp, kwc.get("lagrangian_input"), True)
    sets_sym = Gm.cached_partition_sets(tmp / "tess_comp", link / snapp.name, kwc.get("lagrangian_input"), True)
    check("the launcher finds a snapshot's cached partitions through a symlinked path too",
          len(sets_abs.get((2, 2, 2), [])) == 8 and len(sets_sym.get((2, 2, 2), [])) == 8,
          f"{ {k: len(v) for k, v in sets_abs.items()} } vs { {k: len(v) for k, v in sets_sym.items()} }")
    w.zoom_out_action.trigger()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)
    w.server_action.trigger()                         # back to the single-tessellation server for what follows
    wait_for(lambda: x.server_phase() == "stopped", 30)
    x.server_partition = None
    x.cache_edit.setText(str(tmp / "tess"))
    w.server_action.trigger()
    wait_for(lambda: not x._server_starting, 120)
    check("... and the single-tessellation server is back", x._server_running and x._server.n_partitions == 1,
          x.server_state.text())
    # a partition building its cell index (once, ~20 s on a large snapshot) says so on the state line
    saved = (x._server_log, x._zoom_log_pos, x._zoom_pending, x._exact_running)
    fake = tmp / "fake_server.log"
    fake.write_text("[request 1/3] partition 4: in memory\n[request 1/3] partition 4 done in 0.50 s (load 0.00 s, index 0.00 s)\n"
                    "[request 2/3] partition 6: building its cell index\n")
    x._server_log, x._zoom_log_pos, x._zoom_pending, x._exact_running = fake, 0, True, False
    x._read_request_progress()
    shown = x.zoom_state.text()
    x._server_log, x._zoom_log_pos, x._zoom_pending, x._exact_running = saved
    x.zoom_state.setText("")
    check("a server line about building a partition's cell index shows as 'indexing partition k of n'",
          "indexing partition 2 of 3" in shown, shown)


def _exact_zoom(w, tmp, x, img):
    """An exact zoom of the periodic phase-space demo: its planes' redshift factor, command and region mean."""
    print("exact zoom and the standard-DTFE server:")
    # the planes an exact zoom wrote are in u-units; with the output's redshift the loader
    # applies the slice map's (1/(1+z))^exp (velocity 0.5, dispersion 1.0), the density stays
    ez = Path(tempfile.mkdtemp(prefix="gui_exact_")) / "zoom"
    try:
        np.full(4 * 4 * 1, 2.0, dtype=np.float32).tofile(str(ez) + ".a_den")
        np.full(4 * 4 * 1 * 3, 3.0, dtype=np.float32).tofile(str(ez) + ".a_vel")
        np.full(4 * 4 * 1, 5.0, dtype=np.float32).tofile(str(ez) + ".a_velDisp")
        raw = E.load_exact_planes(ez, (4, 4, 1))
        at_z1 = E.load_exact_planes(ez, (4, 4, 1), redshift=1.0)
        # the planes stay in the files' float32 (no float64 copy of every component), so the factor
        # is applied at float32 rounding
        check("an exact zoom's velocity and dispersion planes get the slice map's redshift factor, the density not",
              float(raw.velocity.max()) == 3.0 and abs(float(at_z1.velocity.max()) - 3.0 * 0.5 ** 0.5) < 3e-7
              and raw.sigma is not None and abs(float(at_z1.sigma.max()) - 5.0 * 0.5) < 3e-7
              and float(at_z1.density.max()) == 2.0, f"{raw.velocity.max()} {at_z1.velocity.max()} {at_z1.sigma.max() if at_z1.sigma is not None else None}")
    finally:
        shutil.rmtree(ez.parent)
    x.zoom_kind.set_value("exact")
    geo = x._geometry()
    cmd, _r, grid_, edges = zoom_command(x, x.current, geo[0], geo[1], geo[2], (geo[3][0], geo[4][0]), (geo[3][1], geo[4][1]), 64)
    gi = cmd.index("--grid") if cmd and "--grid" in cmd else -1
    check("the exact zoom's command for a PERIODIC phase-space run: PS-DTFE on the whole periodic box, deposited "
          "into a window of a virtual grid (the run's cells along the slice axis), the exact deposit, no region cut",
          cmd is not None and cmd[0].endswith("PS-DTFE") and "--periodic" in cmd and "--grid-window" in cmd
          and "--exact" in cmd and "--box" not in cmd and "--region-mpc" not in cmd and gi >= 0
          and cmd[gi + 1 + geo[0]] == str(x.current.n) and all(int(cmd[gi + 1 + a]) >= 64 for a in geo[2])
          and grid_[geo[0]] == 1 and edges is not None, str(cmd))
    check("... which reuses the query server's tessellation cache folder, asks for the progress lines and runs "
          "balanced, named (beside the launcher: the binary's own default is performance inside a batch job)",
          "--tessellation-cache" in cmd and cmd[cmd.index("--tessellation-cache") + 1] == str(tmp / "tess")
          and "--verbose" in cmd and cmd[cmd.index("--verbose") + 1] == "2"
          and cmd.count("--run-mode") == 1 and cmd[cmd.index("--run-mode") + 1] == "balanced", str(cmd))
    x.zoom_res.setValue(64)
    # an 8-of-32-cell square: the zoom's virtual grid (64 cells across it) then tiles the box exactly, so the window
    # is the same region as the slice's cells; the demo's exact deposit makes the two region masses agree but for
    # rounding (the 5% bound allows for a sampled demo)
    sq = (img.height() // 4, img.width() // 4, img.height() // 2 - 1, img.width() // 2 - 1)
    ref = region_mean(x, *sq)
    x._dragged(*sq)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending and bool(x._zoom.get("exact")), 300)
    plane = x._plane
    m64 = None if plane is None else float(np.nanmean(plane))
    check("an exact zoom of the PERIODIC phase-space demo runs and shows the region's cells: their mean density "
          "within 5% of the slice's mean over the same region on disk",
          ok and plane is not None and plane.shape == (64, 64) and float(np.nanmin(plane)) >= 0.0
          and m64 is not None and abs(m64 - ref) <= 0.05 * ref and "exact zoom 64²" in w.explore_view.title.text(),
          f"{x.zoom_state.text()} | zoom mean {m64} vs slice region mean {ref}")
    x.field.setCurrentIndex(x.field.findData("streams"))
    wait_for(lambda: not x._busy and x._req["field"] == "streams", 30)
    check("... and its stream count (the demo's folds reach 3 streams)",
          x.is_zoomed() and x._plane is not None and float(np.nanmax(x._plane)) >= 3.0, str(None if x._plane is None else float(np.nanmax(x._plane))))
    x.field.setCurrentIndex(x.field.findData("density"))
    wait_for(lambda: not x._busy and x._req["field"] == "density", 30)
    w.zoom_out_action.trigger()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)
    # the contract: the exact deposit's mass inside a cell-aligned region does not depend on the grid, so the
    # same square at twice the resolution (a virtual grid of 512) has the same mean to float rounding
    x.zoom_res.setValue(128)
    x._dragged(*sq)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending and bool(x._zoom.get("exact")), 300)
    m128 = None if x._plane is None else float(np.nanmean(x._plane))
    check("the same square zoomed at 128² (a finer virtual grid) has the same mean density to 1e-4: the exact "
          "deposit's mass inside a cell-aligned region is grid-independent",
          ok and x._plane is not None and x._plane.shape == (128, 128) and m64 is not None and m128 is not None
          and abs(m128 - m64) <= 1e-4 * m64, f"{x.zoom_state.text()} | {m64} vs {m128}")
    x.zoom_res.setValue(64)
    w.zoom_out_action.trigger()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)
    return cmd, sq


def _exact_zoom_partitioned(qa, w, tmp, demo, root, cmd, x, sq):
    """Exact zooms over a partitioned cache, the long-zoom question, Cancel, standard and non-periodic runs."""
    # a PARTITIONED tessellation cache, as the query server of a large snapshot leaves it (built here
    # by the binary's server, which exits when its stdin closes): an exact zoom then reuses that split,
    # loads the partitions that reach the region and skips the others
    print("exact zoom over a partitioned tessellation cache:")
    pcache = tmp / "tess_parts"
    pcache.mkdir()
    scmd = [cmd[0], cmd[1], str(tmp / "pserve"), "--serve", "--input-format", cmd[cmd.index("--input-format") + 1]]
    for flag in ("--mpc-unit", "--ps-lagrangian-input"):
        if flag in cmd:
            scmd += [flag, cmd[cmd.index(flag) + 1]]
    scmd += ["--periodic", "--partition", "2", "2", "2", "--tessellation-cache", str(pcache), "--ps-per-stream"]
    r = subprocess.run(scmd, stdin=subprocess.DEVNULL, capture_output=True)   # stdout = the binary protocol
    check("a composite server with a 2x2x2 split caches its 8 partitions and their occupancy maps",
          r.returncode == 0 and len(list(pcache.glob("*.tess"))) == 8 and len(list(pcache.glob("*.tess.occ"))) == 8,
          r.stderr.decode(errors="replace")[-300:])
    # a slice a quarter of the way up the box: the demo's waves move nothing along z, so the 4 upper
    # partitions cannot reach it and must be skipped. First the zoom without the partitioned cache, as
    # the reference the cached one must reproduce
    x.index.setValue(x.current.n // 4)
    wait_for(lambda: not x._busy and x._req is not None and x._req["index"] == x.current.n // 4, 30)
    x._dragged(*sq)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending and bool(x._zoom.get("exact")) and not x._exact_running, 300)
    m_ref = None if (not ok or x._plane is None) else float(np.nanmean(x._plane))
    w.zoom_out_action.trigger()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)
    x.cache_edit.setText(str(pcache))
    geo = x._geometry()
    plan = x.exact_zoom_plan(x.current, geo[0], geo[1], geo[2], (geo[3][0], geo[4][0]), (geo[3][1], geo[4][1]), 64)
    shutil.rmtree(Path(plan["root"]).parent, ignore_errors=True)
    est = x.exact_zoom_estimate(plan)
    check("the zoom finds that split in the cache and passes it, with the cache folder",
          plan["partition"] == (2, 2, 2) and "--partition" in plan["cmd"]
          and plan["cmd"][plan["cmd"].index("--tessellation-cache") + 1] == str(pcache)
          and len(plan["sets"].get((2, 2, 2), [])) == 8, str(plan["cmd"]))
    check("its estimate reads the occupancy maps: the 4 upper partitions never reach this slice, the others "
          "are loaded, none is built",
          est is not None and est["n_total"] == 8 and est["n_build"] == 0 and est["n_skip"] == 4
          and est["n_load"] == 4, str(est))
    check("... and finds the snapshot's globals recorded beside them, so it counts no time for reading the snapshot",
          est is not None and est.get("read_skipped") is True, str(est))
    if est is not None:
        print(f"   info: the estimate loads {est['n_load']} and skips {est['n_skip']} of {est['n_total']} partitions, "
              f"about {est['seconds']:.1f} s")
    seen = []
    x._exact_worker.progress.connect(seen.append)
    x._zoom_memo.clear()                             # the reference zoom above is remembered: run it again
    x._dragged(*sq)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending and bool(x._zoom.get("exact")) and not x._exact_running, 300)
    mc = None if x._plane is None else float(np.nanmean(x._plane))
    check("the zoom over the cache shows its progress, skips the 4 partitions the maps rule out (the binary says "
          "so), and gives the uncached zoom's density (to float rounding)",
          ok and mc is not None and m_ref is not None and abs(mc - m_ref) <= 1e-5 * m_ref
          and any("partition " in t for t in seen) and any("4 of 8 partitions skipped" in t for t in seen),
          f"{x.zoom_state.text()} | {mc} vs {m_ref} | {seen[-4:]}")
    check("... and the binary agrees: every partition it needs is cached, so it never read the snapshot",
          any("the snapshot is not read" in t for t in seen), str(seen))
    x._exact_worker.progress.disconnect(seen.append)
    w.zoom_out_action.trigger()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)

    # a long exact zoom asks first, with the estimate; declining starts nothing
    asked = []
    old_limit = E.EXACT_CONFIRM_SECONDS
    E.EXACT_CONFIRM_SECONDS = -1.0                   # every estimate is "long" now
    x.confirm_exact = lambda text: (asked.append(text), False)[1]
    x._zoom_memo.clear()
    x._dragged(*sq)
    qa.processEvents()
    check("an exact zoom estimated to take longer asks first, saying what it will do, and declining starts nothing",
          len(asked) == 1 and "Estimated time" in asked[0] and "partitions reach the region" in asked[0]
          and "--" not in asked[0] and not x._exact_running and x.zoom_state.text() == "exact zoom not started",
          f"{asked[:1]} | {x.zoom_state.text()}")
    E.EXACT_CONFIRM_SECONDS = old_limit
    x.confirm_exact = None

    # progress and Cancel, on a stand-in run that only reads and then waits
    fake_root = tmp / "fake_zoom" / "zoom"
    fake_root.parent.mkdir()
    fake = dict(plan, cmd=[sys.executable, "-c", "import time; print('Reading the snapshot', flush=True); time.sleep(120)"],
                root=str(fake_root), ps=False, cache_dir=None)
    x.exact_zoom_plan = lambda *a: dict(fake)
    x._zoom_memo.clear()
    x._dragged(*sq)
    ok = wait_for(lambda: "reading the snapshot" in x.zoom_state.text(), 30)
    check("a running exact zoom reports what it is doing and offers Cancel", ok and x._exact_running
          and x.zoom_cancel_btn.isEnabled(), x.zoom_state.text())
    x._dragged(*sq)
    qa.processEvents()
    check("... and a second drag meanwhile is refused with the reason (nothing is queued)",
          "still running" in x.zoom_state.text() and x._exact_running, x.zoom_state.text())
    x.zoom_cancel_btn.click()
    ok = wait_for(lambda: not x._exact_running, 30)
    check("Cancel stops it: the state says so, the button is off, no zoom, its temporary folder is gone",
          ok and x.zoom_state.text() == "exact zoom cancelled" and not x.zoom_cancel_btn.isEnabled()
          and not x.is_zoomed() and not fake_root.parent.exists(), x.zoom_state.text())
    del x.exact_zoom_plan                            # the method again
    x.cache_edit.setText(str(tmp / "tess"))
    x.zoom_kind.set_value("point")
    # a standard-DTFE run of the demo snapshot: its server (no streams) and its exact zoom (a region cut
    # from the periodic box, the exact volume average)
    dtfe_spec = rs.CustomSpec(input_file=str(demo.input_file), estimator="dtfe", grid=32,
                              output_dir=str(tmp / "demo_dtfe"), mpc_unit=demo.mpc_unit, periodic=True)
    w.custom = dtfe_spec
    w._load_into_widgets()
    w.tabs.setCurrentIndex(A.OWN)
    qa.processEvents()
    w.run_btn.click()
    wait_idle(w, 300)
    droot = dtfe_spec.output_root()
    check("a standard-DTFE run of the demo snapshot writes its grids", Path(str(droot) + ".a_den").is_file(), w.status.text())
    w._explore_output(str(droot))
    ok = wait_for(lambda: w.explore._plane is not None and not w.explore._busy and x.current is not None
                  and str(x.current.root) == str(droot), 30)
    check("Explore opens it", ok)
    x.cache_edit.setText(str(tmp / "tess_dtfe"))
    x._cache_user_set = True
    if x.server_phase() != "stopped":                  # the phase-space demo's server is still up: the menu item toggles
        w.server_action.trigger()
        wait_for(lambda: x.server_phase() == "stopped", 30)
    w.server_action.trigger()
    check("Explore > Build Tessellation on a standard-DTFE output starts a build", x._server_starting, x.server_state.text())
    wait_for(lambda: not x._server_starting, 120)
    check("the tessellation loads on a standard-DTFE output (no per-stream request to the standard binary)",
          x._server_running, x.server_state.text())
    img = w.explore_view.canvas._img
    x.zoom_res.setValue(64)
    x._dragged(img.height() // 4, img.width() // 4, img.height() // 2, img.width() // 2)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending, 60)
    check("a point-evaluated zoom on the standard-DTFE server", ok and x._plane is not None and x._plane.shape == (64, 64)
          and "zoom 64²" in w.explore_view.title.text(), x.zoom_state.text())
    x.field.setCurrentIndex(x.field.findData("velocity"))
    wait_for(lambda: not x._busy and x._req["field"] == "velocity", 30)
    check("... with the velocity from the same evaluation", x.is_zoomed() and x._plane.shape == (64, 64))
    x.field.setCurrentIndex(x.field.findData("density"))
    wait_for(lambda: not x._busy and x._req["field"] == "density", 30)
    x.zoom_kind.set_value("exact")
    geo = x._geometry()
    cmd, root_, grid_, _e = zoom_command(x, x.current, geo[0], geo[1], geo[2], (geo[3][0], geo[4][0]), (geo[3][1], geo[4][1]), 48)
    check("the exact zoom's command: the standard binary on the region, one slice cell thick, the exact average, "
          "padded by the query server's 15 spacings, named (the standard binary's own default too; an older binary's 5 "
          "is too thin at the region's faces)",
          cmd is not None and cmd[0].endswith("DTFE") and "--region-mpc" in cmd and "--exact" in cmd
          and cmd[cmd.index("--grid") + 1:cmd.index("--grid") + 4].count("1") == 1
          and "--padding" in cmd and cmd[cmd.index("--padding") + 1] == "15"
          and "--run-mode" in cmd and cmd[cmd.index("--run-mode") + 1] == "balanced"
          and "--" not in w.explore_view.title.text(), str(cmd))
    x.zoom_res.setValue(64)                           # (64 is the spin box's minimum)
    ref = region_mean(x, img.height() // 4, img.width() // 4, img.height() // 2, img.width() // 2)
    x._dragged(img.height() // 4, img.width() // 4, img.height() // 2, img.width() // 2)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending and bool(x._zoom.get("exact")), 180)
    plane = x._plane
    got = None if plane is None else float(np.nanmean(plane))
    check("an exact zoom runs the binary on the region and shows its cells: their mean density within 5% of the "
          "slice's mean over the same region on disk",
          ok and plane is not None and plane.shape == (64, 64) and float(np.nanmin(plane)) >= 0.0
          and got is not None and abs(got - ref) <= 0.05 * ref and "exact zoom 64²" in w.explore_view.title.text(),
          f"{x.zoom_state.text()} | zoom mean {got} vs slice region mean {ref}")
    x.field.setCurrentIndex(x.field.findData("gradient"))
    wait_for(lambda: not x._busy and x._req["field"] == "gradient", 30)
    check("... and the velocity gradient of the same run", x.is_zoomed() and x._zoom.get("exact") and x._plane.shape == (64, 64))
    w.zoom_out_action.trigger()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)
    x.field.setCurrentIndex(x.field.findData("density"))
    # the phase-space exact zoom of a NON-periodic run of the demo snapshot (the periodic box read as a
    # finite cloud): the same windowed run, without --periodic
    np_spec = rs.CustomSpec(input_file=str(demo.input_file), estimator="ps", grid=32, quality="exact",
                            output_dir=str(tmp / "demo_np"), mpc_unit=demo.mpc_unit, periodic=False,
                            fields=["density_a", "velocity_a"], caustics=False)
    w.custom = np_spec
    w._load_into_widgets()
    w.tabs.setCurrentIndex(A.OWN)
    qa.processEvents()
    w.run_btn.click()
    wait_idle(w, 300)
    nroot = np_spec.output_root()
    check("a non-periodic phase-space run of the demo snapshot writes its grids", Path(str(nroot) + ".a_den").is_file(),
          w.status.text())
    w._explore_output(str(nroot))
    ok = wait_for(lambda: w.explore._plane is not None and not w.explore._busy and x.current is not None
                  and str(x.current.root) == str(nroot), 30)
    geo = x._geometry()
    cmd, _r, _g, _e = zoom_command(x, x.current, geo[0], geo[1], geo[2], (geo[3][0], geo[4][0]), (geo[3][1], geo[4][1]), 64)
    check("the exact zoom's command for a non-periodic phase-space run: PS-DTFE on the whole cloud, a window, the exact deposit",
          ok and cmd is not None and cmd[0].endswith("PS-DTFE") and "--grid-window" in cmd and "--exact" in cmd
          and "--periodic" not in cmd and "--box" not in cmd, str(cmd))
    img = w.explore_view.canvas._img
    x.zoom_res.setValue(64)
    sq = (img.height() // 4, img.width() // 4, img.height() // 2 - 1, img.width() // 2 - 1)   # 8 of 32 cells
    ref = region_mean(x, *sq)
    x._dragged(*sq)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending and bool(x._zoom.get("exact")), 180)
    plane = x._plane
    got = None if plane is None else float(np.nanmean(plane))
    check("an exact zoom of the non-periodic phase-space run (the exact deposit on disk too): the region's cells, "
          "their mean density equal to the slice's mean over the same cells to 1e-4 (the window IS the full run's "
          "region, on a finer grid)",
          ok and plane is not None and plane.shape == (64, 64) and float(np.nanmin(plane)) >= 0.0
          and got is not None and abs(got - ref) <= 1e-4 * ref,
          f"{x.zoom_state.text()} | zoom mean {got} vs slice region mean {ref}")
    x.field.setCurrentIndex(x.field.findData("streams"))
    wait_for(lambda: not x._busy and x._req["field"] == "streams", 30)
    check("... and its stream count", x.is_zoomed() and x._plane is not None and float(np.nanmax(x._plane)) >= 1.0)
    x.zoom_kind.set_value("point")
    w.zoom_out_action.trigger()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)
    x.field.setCurrentIndex(x.field.findData("density"))
    w._explore_output(str(root))                       # back to the phase-space demo for what follows
    wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(root), 30)
    w.tabs.setCurrentIndex(A.GRIDS)
    qa.processEvents()
    check("off the Explore tab: no Save Image, but the loaded tessellation can still be unloaded",
          not w.save_image_action.isEnabled() and w.server_action.isEnabled())
    w.server_action.trigger()                         # Explore > Unload Tessellation, from the Grids tab
    qa.processEvents()
    check("... which unloads it", not x._server_running
          and w.server_action.text() in ("Build Tessellation", "Load Tessellation") and not w.server_action.isEnabled(),
          w.server_action.text())
    opened = []
    x._open_other = lambda: opened.append(w.tabs.currentIndex())    # (not the real, modal file dialog)
    w.open_output_action.trigger()
    del x._open_other
    check("Explore > Open Output… works from any tab: Explore comes up first",
          opened == [A.EXPLORE] and w.tabs.currentIndex() == A.EXPLORE and w.save_image_action.isEnabled())


def _failure_advice(qa, w, tmp):
    """A failed job's advice and its dismissal."""
    print("failure advice:")
    bad = tmp / "not_a_snapshot.hdf5"
    bad.write_text("this is not HDF5")
    w.custom = rs.CustomSpec(input_file=str(bad), estimator="ps", grid=16, output_dir=str(tmp / "bad"),
                             output_name="bad")      # (PS-DTFE: the one binary every test setup builds)
    w._load_into_widgets()
    w.tabs.setCurrentIndex(A.OWN)
    qa.processEvents()
    w.run_btn.click()
    wait_idle(w, 120)
    check("a failed job shows what probably went wrong, and can be dismissed",
          not w.banner.isHidden() and "failed" in w.banner_text.text().lower(), w.banner_text.text())
    w.banner.hide()


def _setup_dialog(w, tmp, data, SW):
    """The setup dialog: the data folder, programs, the API key and Finish."""
    print("setup:")
    dlg = SW.SetupDialog(w, str(data))
    check("setup: four pages, the configured data folder proposed", dlg.pages.count() == 4
          and dlg.data_root() == str(data))
    dlg._go(1)
    check("setup: the programs page reports the built binaries with their build stamp",
          "PS-DTFE" in dlg.prog_info.text() and "built" in dlg.prog_info.text(), dlg.prog_info.text())
    check("setup: ... and whether PS-DTFE has the TBB parallel triangulation",
          ("parallel triangulation (TBB)" in dlg.prog_info.text()) == rs.tbb_built()
          and dlg.prog_info.text().count("TBB") >= 1, dlg.prog_info.text())
    check("setup: the double-precision pair is listed (built or as the optional pair), with a tick to build it",
          "PS-DTFE-double" in dlg.prog_info.text() and "DTFE-double" in dlg.prog_info.text()
          and dlg.build_double.isChecked() == (rs.binary_built("ps", "double") and rs.binary_built("dtfe", "double"))
          and ("DOUBLE=1" in dlg.build_note.text()) == dlg.build_double.isChecked(), dlg.build_note.text())
    keyfile = tmp / "api_key"
    SW.save_api_key("  test-key-123  ", keyfile)
    check("setup: the API key is saved owner-only (0600), trimmed",
          keyfile.read_text() == "test-key-123\n" and (keyfile.stat().st_mode & 0o777) == 0o600)
    new_root = tmp / "new data root"
    dlg.root.setText(str(new_root))
    for _ in range(3):
        dlg._go(1)
    check("setup: Finish creates the data folder and remembers the demo choice",
          dlg.result() == 1 and new_root.is_dir() and dlg.run_demo)


def _job_clock(qa, w, tmp, data, demo, root):
    """The job clock, find in the log, Copy Log, window geometry, drops, field availability and the job ETA."""
    print("the job clock, the log, the window, drops:")
    check("a job's wall clock: 'took ...' beside the bar once it ends", w.clock.text().startswith("took "), w.clock.text())
    check("clock and duration texts", A.clock_text(7) == "0:07" and A.clock_text(760) == "12:40"
          and A.clock_text(7509) == "2:05:09" and A.took_text(7) == "7 s" and A.took_text(760) == "12m 40s"
          and A.took_text(7500) == "2h 05m")
    w.log.setPlainText("alpha\nbeta one\ngamma\nBETA two\n!! step: exit 1\n")
    found = []
    for back in (False, False, False, True):
        ok = w.find_in_log("beta", back=back)
        found.append((ok, w.log.textCursor().selectedText(), w.log_find_count.text()))
    check("find in the log: the next match (any case), the count, wrapping at the end, and backwards",
          found == [(True, "beta", "1 of 2"), (True, "BETA", "2 of 2"), (True, "beta", "1 of 2"), (True, "BETA", "2 of 2")],
          str(found))
    c_ = w.log.textCursor()
    c_.movePosition(c_.MoveOperation.Start)
    w.log.setTextCursor(c_)
    ok = w.find_in_log(A.PROBLEM_LINES, regex=True)
    check("... '!' goes to the next problem line", ok and w.log.textCursor().selectedText() == "!! ",
          w.log.textCursor().selectedText())
    pos_before = w.log.textCursor().position()
    check("... no match says so, and leaves the log where it was (it keeps following a run)",
          not w.find_in_log("zeta") and w.log_find_count.text() == "no match" and w.log.textCursor().position() == pos_before)
    w.copy_log()
    check("Copy Log puts the whole log on the clipboard", QApplication.clipboard().text() == w.log.toPlainText())
    check("Open Run Log is offered exactly when the newest run's log file exists",
          w.open_log_action.isEnabled() == (bool(w._last_log_path) and Path(w._last_log_path).is_file()),
          w._last_log_path)
    geo_ini = str(tmp / "gui_geometry.ini")
    wg = A.MainWindow(remember=True, settings=QSettings(geo_ini, QSettings.IniFormat))
    wg.show()
    wg.resize(wg.minimumSizeHint().width() + 123, 777)
    qa.processEvents()
    wg.close()
    saved = QSettings(geo_ini, QSettings.IniFormat)
    wh = A.MainWindow(remember=True, settings=QSettings(geo_ini, QSettings.IniFormat))
    wh.show()
    qa.processEvents()
    wf = A.MainWindow(remember=False, settings=QSettings(geo_ini, QSettings.IniFormat))
    # restoreGeometry fits a window onto the current screen -- offscreen that is 800 x 800, smaller than the
    # launcher's minimum width, so the exact size is only seen on a real screen; here: saved, and used
    check("the window's geometry and pane split are saved on close and used at the next start (not by a window "
          "that does not remember: 1400 x 900)",
          saved.value("geometry") is not None and saved.value("splitter") is not None
          and wh.size().toTuple() != (1400, 900) and wf.size().toTuple() == (1400, 900),
          f"{wh.size().toTuple()} {wf.size().toTuple()}")
    wh.close()
    # drops on a window of their own: a dropped folder changes the data root, which the main window's later
    # sections must keep
    did = wf.open_dropped(str(root) + ".a_den")
    check("a grid file dropped on the window opens in Explore", did == "explore" and wf.tabs.currentIndex() == A.EXPLORE
          and str(wf.explore.current.root) == str(root), did)
    snap_file = Path(demo.input_file)
    did = wf.open_dropped(str(snap_file))
    check("... a snapshot file (.hdf5) becomes the Custom tab's input", did == "custom" and wf.tabs.currentIndex() == A.OWN
          and wf.o_file.text() == str(snap_file), did)
    did = wf.open_dropped(str(tmp))
    check("... a folder becomes the data root", did == "root" and wf.root_edit.text() == str(tmp), did)
    (tmp / "notes.txt").write_text("x")
    did = wf.open_dropped(str(tmp / "notes.txt"))
    check("... anything else is refused with a reason", did == "" and "notes.txt" in wf.status.text(), wf.status.text())
    wf.close()                                     # closeEvent shuts its Explore threads down
    wo = A.MainWindow(rs.RunSpec(data_root=str(data), sim=SIM, snapshots=[99]), remember=False,
                      settings=QSettings(str(tmp / "gui_opts.ini"), QSettings.IniFormat))
    wo.dtfe_radio.setChecked(True)
    qa.processEvents()
    lam = wo.fields_box.lambda_spin
    check("standard DTFE keeps the fields it computes tickable (the T-web too); only the dispersion is greyed",
          [n for n, cb in wo.field_checks.items() if not cb.isEnabled()] == ["dispersion_a"])
    for web in ("tweb_a", "vweb_a"):
        wo.field_checks[web].setChecked(False)
    qa.processEvents()
    off = lam.isEnabled()
    wo.field_checks["tweb_a"].setChecked(True)
    qa.processEvents()
    lam.setValue(0.5)
    wo.tess_edit.setText(str(tmp / "tess"))
    wo.tess_edit.editingFinished.emit()
    wo._read_widgets()
    env_ = wo.spec.command()[1]
    check("the T-web threshold is live only with a web class ticked; it, the tessellation cache and the T-web reach the "
          "standard-DTFE run; no memory budget is passed (the code's: the binary's auto-tuner)",
          not off and lam.isEnabled() and env_.get("LAMBDA_TH") == "0.5" and "DTFE_MEM_BUDGET_GB" not in env_
          and env_.get("TESSELLATION_CACHE") == str(tmp / "tess") and "tweb_a" in env_.get("FIELDS", "").split(),
          str(env_))
    wo.custom = rs.CustomSpec(input_file=str(demo.input_file), tess_cache=str(tmp / "tess"))
    wo._load_into_widgets()
    last = wo.custom.steps()[-1]
    check("the Custom tab shows its tessellation cache, and its run passes --tessellation-cache (and no budget)",
          wo.o_tess.text() == str(tmp / "tess") and "--tessellation-cache" in last.argv
          and "DTFE_MEM_BUDGET_GB" not in last.env, f"{last.argv} {last.env}")
    import time as _time
    now_ = _time.monotonic()
    wo._total_snaps, wo._snap_t0s, wo._per_snap_prior = 4, [now_ - 300, now_ - 200], None
    left2 = wo._job_left(now_)
    wo._snap_t0s, wo._per_snap_prior = [now_ - 20], 50.0
    left1 = wo._job_left(now_)
    wo._total_snaps, wo._snap_t0s = 0, []
    check("the job ETA: snapshots left at the pace of the done ones (earlier runs' pace before the first ends), "
          "minus what the current one has run", abs(left2 - 200) < 1e-6 and abs(left1 - (3 * 50 + 30)) < 1e-6,
          f"{left2} {left1}")
    wo.close()


def trash_and_vanish(qa, w, x, tmp, root):
    """Explore drops an output whose grids left the disk (a trashed run left listed would fail its next slice read),
    and the Runs browser's Move to Trash takes every log of the set (a '.runlog.failed' or '.partial' left behind
    would show up as a failed run without outputs)."""
    import types as _types
    import runs_view as RV
    print("trash and vanished outputs:")
    tr = tmp / "trash me"
    tr.mkdir()
    for nm in ("gone", "lost"):
        np.full(32 ** 3, 1.0, dtype=np.float32).tofile(str(tr / f"{nm}.a_den"))
    t0 = time.time() - 600.0
    os.utime(tr / "gone.a_den", (t0 - 10, t0 - 10))
    for sfx, dt_ in ((".runlog", 0.0), (".runlog.partial", 30.0), (".runlog.failed", 60.0)):
        (tr / f"gone{sfx}").write_text("RUNNING: /x/PS-DTFE in.hdf5 gone --grid 32\n"
                                       + ("   total wall time   : 1s\n" if sfx == ".runlog" else ""))
        os.utime(tr / f"gone{sfx}", (t0 + dt_, t0 + dt_))
    w.custom_dirs.append(str(tr))
    try:
        x.refresh_outputs()
        wait_for(lambda: not x._busy, 30)
        listed = {str(tr / "gone"), str(tr / "lost")} <= set(x._by_root)
        same = x.refresh_if_vanished()
        Path(str(tr / "lost") + ".a_den").unlink()       # gone behind Explore's back (the Finder)
        looked = x.refresh_if_vanished()
        wait_for(lambda: not x._busy, 30)
        check("Explore looks for outputs again only when a listed one lost its grids: nothing gone -> no; a grid file "
              "deleted -> yes, and that output is no longer offered (the one shown stays)",
              listed and same is False and looked is True and str(tr / "lost") not in x._by_root
              and str(tr / "gone") in x._by_root and str(x.current.root) == str(root),
              f"{listed} {same} {looked} {sorted(x._by_root)}")
        w.runs.reload()
        rows = [r for r in w.runs._rows if r.path.parent == tr]
        rec = rows[0] if len(rows) == 1 else None
        check("the Runs browser lists that set once: its log of record, its newer failed attempt, one output",
              rec is not None and rec.prefix == "gone" and rec.ok and rec.attempt == "failed"
              and [p.name for p in rec.outputs] == ["gone.a_den"], str(rows))
        w.runs.table.selectRow(w.runs._rows.index(rec))
        qa.processEvents()
        moved = []

        def to_trash(p):
            moved.append(Path(p).name)
            Path(p).unlink()
            return True
        keep = RV.QMessageBox, RV.QFile
        RV.QMessageBox = _types.SimpleNamespace(question=lambda *a, **k: "yes", Yes="yes")
        RV.QFile = _types.SimpleNamespace(moveToTrash=to_trash)
        try:
            w.runs._trash()
        finally:
            RV.QMessageBox, RV.QFile = keep
        qa.processEvents()
        wait_for(lambda: not x._busy, 30)
        check("Move to Trash takes the outputs AND all three logs; the rescan lists nothing there, and Explore drops the "
              "output by itself (the rescan's records reach refresh_if_vanished)",
              sorted(moved) == ["gone.a_den", "gone.runlog", "gone.runlog.failed", "gone.runlog.partial"]
              and not any(r.path.parent == tr for r in w.runs.records) and str(tr / "gone") not in x._by_root
              and not list(tr.iterdir()) and str(x.current.root) == str(root), f"{moved} {sorted(x._by_root)}")
    finally:
        w.custom_dirs.remove(str(tr))
        shutil.rmtree(tr, ignore_errors=True)
        x.refresh_outputs()
        wait_for(lambda: not x._busy and x.current is not None and str(x.current.root) == str(root), 30)


def launcher_run_log(qa, w, tmp):
    """The launcher's own run log keeps the run-log contract: a step with a tee writes '<log>.partial'; exit 0 renames
    it onto '<log>' (a stale '<log>.failed' goes), any other end -- a failure, a program that cannot start, Stop --
    onto '<log>.failed', so the log of the grids still on disk is never truncated."""
    print("the launcher's run log, unbuffered steps:")
    d = tmp / "run log"
    d.mkdir()
    f = d / "job.runlog"
    failed, part = Path(str(f) + ".failed"), Path(str(f) + ".partial")

    def start(argv, tee=True):          # (the printed words are put together: the '$ command' line must not hold them)
        w._begin([rs.Step("a step", argv, {}, tee=str(f) if tee else "")], A.PLOTS, rs.PlotSpec(sets=[]), None)

    f.write_text("OLD")
    start([sys.executable, "-c", "print('attempt ' + 'one'); raise SystemExit(3)"])
    wait_idle(w, 60)
    check("a step that exits 3: the old '.runlog' stays as it was, the attempt's output is its '.runlog.failed', no "
          "'.partial' is left, and Open Run Log names the .failed",
          f.read_text() == "OLD" and failed.is_file() and "attempt one" in failed.read_text() and not part.exists()
          and w._last_log_path == str(failed), f"{f.read_text()!r} {w._last_log_path}")
    start([sys.executable, "-c", "print('attempt ' + 'two')"])
    wait_idle(w, 60)
    check("a step that exits 0: its log replaces the '.runlog', the stale '.failed' goes, Open Run Log names the .runlog",
          "attempt two" in f.read_text() and not failed.exists() and not part.exists() and w._last_log_path == str(f),
          f"{f.read_text()!r} {w._last_log_path}")
    start([str(d / "no such program")])
    wait_idle(w, 30)
    spin(200)
    check("a step that cannot start: a '.failed', the '.runlog' untouched", failed.is_file()
          and "attempt two" in f.read_text() and not part.exists() and "could not start" in w.log.toPlainText(),
          w.log.toPlainText()[-300:])
    failed.unlink()
    start([sys.executable, "-c", "import time; print('sta' + 'rted', flush=True); time.sleep(60)"])
    ok = wait_for(lambda: "started" in w.log.toPlainText(), 30)
    going = part.is_file() and w._last_log_path == str(part) and not failed.exists()
    w.stop_run()
    wait_idle(w, 30)
    check("Stop mid-run: the attempt's log (its '.partial' while it ran) becomes the '.failed', the old '.runlog' stays",
          ok and going and w.status.text() == "Stopped" and failed.is_file() and "started" in failed.read_text()
          and "attempt two" in f.read_text() and not part.exists(), f"{ok} {going} {w.status.text()}")
    start([sys.executable, "-c", "import os; print(os.environ.get('PYTHONUNBUFFERED'))"], tee=False)
    wait_idle(w, 30)
    env_lines = w.log.toPlainText().splitlines()
    start([sys.executable, "-c", "import time; print('fir' + 'st'); time.sleep(3); print('sec' + 'ond')"], tee=False)
    early = wait_for(lambda: "first" in w.log.toPlainText(), 2.5) and w.proc is not None
    wait_idle(w, 30)
    check("every step runs with PYTHONUNBUFFERED=1: a Python step's line reaches the log while it runs (through the "
          "pipe it was block-buffered until the step exited)", "1" in env_lines and early
          and "second" in w.log.toPlainText(), f"{env_lines[-3:]} {early}")
    w.banner.hide()


def two_d_gui(qa, w, tmp):
    """The 2D programs through the launcher: a 2D file is recognised, runs on the -2d binary, and
    Explore shows it as one plane, queries it, zooms into it (point and exact)."""
    import json
    import setup_wizard as SW

    print("2D:")
    if not (rs.binary_built("ps", dim=2) and rs.binary_built("dtfe", dim=2)):
        print("   SKIP  the 2D programs are not built (make DTFE PS-DTFE DIM=2)")
        return
    x = w.explore
    if x.server_phase() != "stopped":
        w.server_action.trigger()
        wait_for(lambda: x.server_phase() == "stopped", 30)
    snap = tmp / "demo2d" / "plane.hdf5"
    snap.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(rs.DEMO_GENERATOR), "--out", str(snap), "--n", "48", "--box", "100",
                    "--amplitude-factor", "1.5", "--crossed-waves", "--dim", "2"], check=True, capture_output=True)
    w.custom = rs.CustomSpec(output_dir=str(tmp / "out2d"), grid=64, estimator="ps",
                             fields=["density_a", "velocity_a", "dispersion_a", "tweb_a"])
    w._load_into_widgets()
    w.tabs.setCurrentIndex(A.OWN)
    qa.processEvents()
    w._own_last_file = ""
    w.o_file.setText(str(snap))
    w._own_file_changed()
    qa.processEvents()
    check("a 2D file sets the dimensions to 2D; the grey line says the 2D programs run on the CPU (whatever the "
          "build), the T-web's on; ² labels",
          w.o_dim.currentData() == 2 and w.custom.dim == 2 and not w.custom.mode().gpu
          and w.o_runs_on.text() == "Runs on: the CPU (the 2D programs have no GPU)"
          and w.o_fields["tweb_a"].isEnabled() and w.o_grid_cells.text() == "² cells" and "zlo" not in w.o_box.toolTip())
    text = w.cmd_view.toPlainText()
    check("... and the command runs PS-DTFE-2d with the T-web, without the GPU",
          "PS-DTFE-2d" in text and "--gpu" not in text and "tweb_a" in text and w.run_btn.isEnabled(), text)
    w.run_btn.click()
    dt = wait_idle(w, 300)
    root = w.custom.output_root()
    side = json.loads(Path(str(root) + ".gui.json").read_text())
    check(f"the 2D run ({dt:.0f} s) writes 64² grids and a sidecar that says 2D",
          w.status.text() == "Finished" and Path(str(root) + ".a_den").stat().st_size == 64 * 64 * 4
          and side["dim"] == 2 and side["box_mpc"] == [0, 100] * 2, w.status.text())
    w._explore_output(str(root))
    ok = wait_for(lambda: x._plane is not None and not x._busy and x.current is not None
                  and str(x.current.root) == str(root), 30)
    o = x.current
    check("Explore shows the 2D output as its one plane: no axis or slice to pick",
          ok and o.dim == 2 and x._plane.shape == (64, 64) and "64² grid (2D)" in x.info.text()
          and not x.axis.isEnabled() and not x.index.isEnabled() and not x.slider.isEnabled()
          and "2D" in x.position.text(), x.info.text())
    check("... and no void outlines (they need 3D grids)", not x.voids.isEnabled() and x._void_circles() is None,
          x.voids.toolTip())
    x.field.setCurrentIndex(x.field.findData("tweb_eigenvalues"))
    wait_for(lambda: not x._busy and x._req["field"] == "tweb_eigenvalues", 30)
    ecomps = [x.component.itemText(i) for i in range(x.component.count())]
    check("the 2D T-web: its classes and two eigenvalues are maps",
          "tweb" in o.fields() and o.files["tweb_eigenvalues"].ncomp == 2 and ecomps == ["λ1", "λ2"]
          and x._plane is not None and x._plane.shape == (64, 64), f"{o.fields()} {ecomps}")
    x.field.setCurrentIndex(x.field.findData("velocity"))
    wait_for(lambda: not x._busy and x._req["field"] == "velocity", 30)
    comps = [x.component.itemText(i) for i in range(x.component.count())]
    check("2D velocity: norm, x, y, and arrows", comps == ["norm", "x", "y"] and x.vectors.isEnabled()
          and w.explore_view.canvas.arrows is not None, str(comps))
    x.field.setCurrentIndex(x.field.findData("density"))
    wait_for(lambda: not x._busy and x._req["field"] == "density", 30)
    x.cache_edit.setText(str(tmp / "tess2d"))
    x._cache_user_set = True
    w.server_action.trigger()
    wait_for(lambda: not x._server_starting, 120)
    check("the query server starts on the 2D snapshot (the -2d binary)", x._server_running, x.server_state.text())
    img = w.explore_view.canvas._img
    w.explore_view.streams.setRowCount(0)             # (the rows of the 3D query above)
    x._click(img.height() // 2, img.width() // 3)
    wait_for(lambda: "asking" not in w.explore_view.answer_title.text()
             and (w.explore_view.streams.rowCount() > 0 or "⚠" in w.explore_view.answer_title.text()), 30)
    title = w.explore_view.answer_title.text()
    q = w.explore_view.streams.item(0, 4).text() if w.explore_view.streams.rowCount() else ""
    check("a click lists the streams at a 2D point, positions and origins with two coordinates",
          "stream" in title and title.split("Mpc")[0].count(",") == 1 and q.startswith("(") and q.count(",") == 1,
          f"{title} | {q}")
    x.zoom_kind.set_value("point")
    x.zoom_res.setValue(64)
    x._dragged(img.height() // 4, img.width() // 4, img.height() // 2, img.width() // 2)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending, 60)
    check("a point zoom of the 2D plane", ok and x._plane.shape == (64, 64) and "zoom 64²" in w.explore_view.title.text(),
          x.zoom_state.text())
    f0 = x._zoom_fields
    shown = {}
    for name in ("velocity", "dispersion", "streams"):
        x.field.setCurrentIndex(x.field.findData(name))
        qa.processEvents()
        shown[name] = x._plane is not None and x._plane.shape == (64, 64) and bool(np.isfinite(x._plane).all())
    check("... every field of the zoom from the one evaluation (2-component velocity, 3-component dispersion)",
          all(shown.values()) and x._zoom_fields is f0, str(shown))
    x.field.setCurrentIndex(x.field.findData("density"))
    qa.processEvents()
    x.zoom_out()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)
    x.zoom_kind.set_value("exact")
    geo = x._geometry()
    cmd, _r, grid_, _e = zoom_command(x, o, geo[0], geo[1], geo[2], (geo[3][0], geo[4][0]),
                                             (geo[3][1], geo[4][1]), 64)
    wi = cmd.index("--grid-window") if cmd and "--grid-window" in cmd else -1
    gi = cmd.index("--grid") if cmd and "--grid" in cmd else -1
    check("the 2D exact zoom's command: PS-DTFE-2d, a 4-number window of a 2-number virtual grid, no GPU",
          cmd is not None and Path(cmd[0]).name == "PS-DTFE-2d" and wi > 0 and cmd[wi + 5] == "--field"
          and gi > 0 and cmd[gi + 3].startswith("--") and "--gpu" not in cmd and grid_ == [64, 64], str(cmd))
    sq = (img.height() // 4, img.width() // 4, img.height() // 2 - 1, img.width() // 2 - 1)
    ref = region_mean(x, *sq)
    x._dragged(*sq)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending and bool(x._zoom.get("exact")) and not x._exact_running, 300)
    m = None if x._plane is None else float(np.nanmean(x._plane))
    check("an exact zoom of the 2D plane: its cells' mean density within 5% of the run's over the same region",
          ok and x._plane.shape == (64, 64) and m is not None and abs(m - ref) <= 0.05 * ref
          and "exact zoom 64²" in w.explore_view.title.text(), f"{x.zoom_state.text()} | {m} vs {ref}")
    x.zoom_out()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)
    w.server_action.trigger()
    wait_for(lambda: x.server_phase() == "stopped", 30)

    d = rs.CustomSpec(input_file=str(snap), dim=2, estimator="dtfe", grid=48, output_dir=str(tmp / "out2d_dtfe"))
    w.custom = d
    w._load_into_widgets()
    w.tabs.setCurrentIndex(A.OWN)
    qa.processEvents()
    w.run_btn.click()
    wait_idle(w, 300)
    droot = d.output_root()
    w._explore_output(str(droot))
    ok = wait_for(lambda: x._plane is not None and not x._busy and x.current is not None
                  and str(x.current.root) == str(droot), 30)
    check("a standard DTFE-2d run opens in Explore as a 48² plane", ok and x.current.dim == 2
          and x._plane.shape == (48, 48), w.status.text())
    geo = x._geometry()
    cmd, _r, grid_, _e = zoom_command(x, x.current, geo[0], geo[1], geo[2], (geo[3][0], geo[4][0]),
                                             (geo[3][1], geo[4][1]), 64)
    ri = cmd.index("--region-mpc") if cmd and "--region-mpc" in cmd else -1
    check("... its exact zoom: DTFE-2d on a 4-number region, a 64 x 64 grid, the exact average",
          cmd is not None and Path(cmd[0]).name == "DTFE-2d" and ri > 0 and cmd[ri + 5] == "--field"
          and cmd[cmd.index("--grid") + 1:cmd.index("--grid") + 3] == ["64", "64"] and "--exact" in cmd
          and "--gpu" not in cmd and "--padding" in cmd and cmd[cmd.index("--padding") + 1] == "15", str(cmd))
    x._dragged(img.height() // 4, img.width() // 4, img.height() // 2, img.width() // 2)
    ok = wait_for(lambda: x.is_zoomed() and not x._zoom_pending and bool(x._zoom.get("exact")) and not x._exact_running, 120)
    check("... which runs and shows 64² positive cells", ok and x._plane.shape == (64, 64)
          and float(np.nanmin(x._plane)) >= 0.0, x.zoom_state.text())
    x.zoom_out()
    wait_for(lambda: not x.is_zoomed() and not x._busy, 30)
    x.zoom_kind.set_value("point")

    dlg = SW.SetupDialog(w, str(tmp))
    dlg._go(1)
    check("setup: the 2D programs are listed, ticked to be rebuilt when they exist (make ... DIM=2)",
          "PS-DTFE-2d" in dlg.prog_info.text() and dlg.build_2d.isChecked() and "DIM=2" in dlg.build_note.text()
          and "METAL" not in [c for c in SW.build_command(dim=2) if c.startswith("METAL")], dlg.build_note.text())
    dlg.reject()


if __name__ == "__main__":
    sys.exit(main())
