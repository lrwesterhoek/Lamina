"""The Explore tab's point evaluator: ServerWorker, a dtfelib.Estimator (PS-DTFE's '--serve') on the snapshot behind an
output, living on its own thread, and the Zoom tab's Source group (the output's tessellation: built once, loaded when a
click or point values need it). The window never says 'server': it says what is loaded, the tessellation."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QFileDialog, QMessageBox, QTableWidgetItem

import explore as _ex
import grids as G
import runspec as rs


def failure_reason(text: str) -> str:
    """The one line that says why the tessellation did not load or answer, from dtfelib's message (its first line,
    the command, then the server log's last lines): the program's own '~~~ ERROR ~~~' text, a kill by a signal (the
    memory), or the log's last line, never only 'exit code 1'."""
    import re
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", str(text or "")).strip()
    if not text:
        return "the point evaluator stopped without a message"
    first = text.splitlines()[0].strip()
    m = re.search(r"~~~ ERROR ~~~\s*(.+?)(?:\s*The program ended uns?uc+es+fully!|$)", text, re.S)
    if m:
        why = " ".join(m.group(1).split())
        return why[:400] + ("…" if len(why) > 400 else "")
    code = re.search(r"\(exit code (-?\d+)\)", first)
    if code and int(code.group(1)) < 0:
        import signal
        try:
            name = signal.Signals(-int(code.group(1))).name
        except ValueError:
            name = f"signal {-int(code.group(1))}"
        return (f"the point evaluator was killed ({name})" + (": most likely the machine ran out of memory"
                                                     if name == "SIGKILL" else ""))
    tail = text.split("last log lines:", 1)[1] if "last log lines:" in text else ""
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip() and not ln.strip().startswith("[")]
    if lines:
        return f"{first.rstrip('.')}: {lines[-1][:300]}"
    return first


class ServerWorker(QObject):
    """A dtfelib.Estimator living on its own thread: start (the tessellation build, possibly long), query
    (milliseconds for a few points), stop. Cancel kills a build in progress."""
    started = Signal(str, object)       # (description, the server's region (3, 2) in Mpc)
    answered = Signal(object, object)   # (points, PointFields)
    zoomed = Signal(object, object)     # (zoom request, PointFields on its plane of points)
    failed = Signal(str)
    failed_detail = Signal(str)         # a start's whole message (the command, the log's last lines): the tooltip
    stopped = Signal()

    def __init__(self):
        super().__init__()
        self.est = None
        self.proc = None
        self.n_partitions = 1           # the running server's split (an exact zoom reuses its cache)

    @Slot(object)
    def start(self, kw: dict):
        self.stop()
        try:
            from dtfelib import Estimator
            kw = dict(kw)
            kw["_on_spawn"] = lambda p: setattr(self, "proc", p)
            self.est = Estimator(**kw)
            self.n_partitions = int(getattr(self.est, "n_partitions", 1) or 1)
            n, held = self.est.n_partitions, self.est.resident
            # flat meshes: every partition mapped from its file (pages read as requests touch them), none reloaded
            parts = "" if n <= 1 else f", {n} partitions, mapped from disk" if kw.get("flat_mesh") and held >= n \
                else f", {n} partitions, {held} held in memory"
            self.started.emit(f"{self.est.n_vertices:,} vertices{parts}", self.est.region.copy())
        except Exception as e:
            self.est = None
            full = str(e).strip() or type(e).__name__
            import sys
            print(f"the tessellation failed to load: {full}", file=sys.stderr, flush=True)   # (the app's log)
            self.failed_detail.emit(full)
            self.failed.emit(failure_reason(full))
        finally:
            self.proc = None

    @Slot(object)
    def query(self, pts):
        if self.est is None:
            self.failed.emit("the tessellation is not loaded")
            return
        try:
            self.answered.emit(pts, self.est(pts))
        except Exception as e:
            self._request_failed("query", e)

    @Slot(object)
    def zoom(self, req: dict):
        """Every field on the tensor-product plane req['coords'] (three 1-D coordinate arrays, one of
        length 1; a 2D server: two): the zoomed region evaluated point by point, grid-free."""
        if self.est is None:
            self.failed.emit("the tessellation is not loaded")
            return
        try:
            self.zoomed.emit(req, self.est.grid(*req["coords"]))
        except Exception as e:
            self._request_failed("zoom", e)

    def _request_failed(self, what: str, e: Exception):
        """A request raised. When the server process itself has exited (killed for memory, crashed), say
        so and stop: the GUI's button then offers a new start instead of 'Stop' on a dead server (where
        every further click would fail the same way)."""
        proc = getattr(self.est, "_proc", None)
        code = proc.poll() if proc is not None else None
        if code is not None:
            self.failed.emit(f"{what} failed: the point evaluator has exited (code {code}); load the tessellation again")
            self.stop()
        else:
            self.failed.emit(f"{what} failed: {failure_reason(str(e))}")

    @Slot()
    def stop(self):
        self.n_partitions = 1
        if self.est is not None:
            try:
                self.est.close()
            except Exception:
                pass
            self.est = None
            self.stopped.emit()

    def cancel(self):
        """From the GUI thread: end a build in progress (its start() then reports the failure)."""
        p = self.proc
        if p is not None and p.poll() is None:
            p.kill()

    def kill(self):
        """From the GUI thread, at shutdown only: end the RUNNING server's process, so a request the
        worker thread is blocked in (a cold composite zoom, tens of seconds) returns at once with EOF
        and the thread can be joined (never dropped while running)."""
        self.cancel()
        p = getattr(self.est, "_proc", None)
        if p is not None and p.poll() is None:
            p.kill()


def _free_gb(path) -> float:
    """Free space on the disk of 'path' (its nearest existing ancestor), in GB; inf when it cannot be read."""
    import shutil as _sh
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return _sh.disk_usage(p).free / 1e9
    except OSError:
        return float("inf")


class ServerMixin:
    # ---------------------------------------------------------------- query server
    def _browse_cache(self):
        d = QFileDialog.getExistingDirectory(self, "Tessellation folder (a local disk with room)",
                                             self.cache_edit.text() or str(Path.home()))
        if d:
            self.cache_edit.setText(d)
            self._cache_user_set = True
            self._refresh_server_button()

    def _ics_key(self, o) -> str:
        """Where a hand-chosen IC file is kept: per simulation for a TNG output (every snapshot and grid of it
        shares the ICs), per output for a custom run."""
        return str(o.root) if G.sidecar(o.root) is not None else str(o.dir.parent)

    def scratch_dirs(self) -> list:
        """The runs' scratch disks (the launcher's specs): where the tessellation cache goes by default."""
        try:
            return [str(r) for r in (self._ic_roots_fn() or []) if str(r or "").strip()]
        except Exception:
            return []

    def ic_roots(self) -> list:
        """The other folders that may hold a simulation's ICs: the runs' scratch disks, the data root's namesake on
        every mounted disk (grids.ic_search_roots)."""
        return G.ic_search_roots(self._data_root(), self.scratch_dirs())

    def server_settings(self, o) -> dict | None:
        """grids.server_settings for output 'o' with this pane's choices: the snapshot and ICs chosen by hand, the
        folders the ICs are looked for in."""
        return G.server_settings(o, self._snapshots.get(str(o.root)), self._ics.get(self._ics_key(o)),
                                 self.ic_roots())

    def server_kwargs(self) -> dict | None:
        o = self.current
        if o is None:
            return None
        kw = self.server_settings(o)
        if kw is None:
            return None
        cache = Path(self.cache_edit.text().strip() or _ex.default_cache_dir(str(o.dir), self.scratch_dirs())).expanduser()
        ps = bool(kw.get("phase_space", True))   # the standard binary has no streams: it refuses --ps-per-stream
        # run_mode balanced: the server runs beside the launcher, as the exact zoom does (explore_zoom.py). DTFE_GPU
        # pinned to auto, the program's pick (runspec.gpu_pin_env(None): the server evaluates points and deposits
        # nothing, so the program keeps it on the CPU), as every program the launcher starts gets its pin
        # flat meshes (PS-DTFE): a composite server answers every partition from a flat file beside its cached tessellation,
        # written the first time, so no partition is reloaded between zooms; LAMINA_FLAT_MESH=0 keeps the reloads
        kw.update(per_stream=ps, lagrangian_positions=ps, caustics=ps, velocity_gradient=True,
                  tessellation_cache=str(cache), verbose=1, progress=True, run_mode="balanced",
                  flat_mesh=ps and os.environ.get("LAMINA_FLAT_MESH", "1") != "0",
                  env=rs.gpu_pin_env(None))
        # chart-independent tet masses as the output's own run took them (and the exact zoom passes them): a custom
        # run's recorded choice, else for a TNG output the batch script's default, on with the converted ICs as the
        # Lagrangian input -- without it the server's densities would use the other mass convention than the map
        side = G.sidecar(o.root)
        if ps and (bool(side.get("vertex_mass")) if side else bool(kw.get("lagrangian_input"))):
            if "--ps-vertex-mass" not in kw.get("options", []):
                kw["options"] = list(kw.get("options", [])) + ["--ps-vertex-mass"]
        if self.server_partition:
            kw["partition"] = int(self.server_partition)
        # (how many partitions a composite server keeps in memory is the binary's: it fits them to the free memory)
        return kw

    def _choose_snapshot(self):
        o = self.current
        if o is None:
            return
        f, _ = QFileDialog.getOpenFileName(self, "The snapshot of this output", str(o.dir),
                                           "Snapshots (*.hdf5 *.h5 *.hdf);;All files (*)")
        if f:
            self._snapshots[str(o.root)] = f
            self.status.emit(f"{Path(f).name}: the snapshot of {o.title} (point values and exact zooms read it)")
            self._refresh_server_button()

    def _choose_ics(self):
        o = self.current
        if o is None:
            return
        kw = self.server_settings(o)
        start = str(Path(kw["lagrangian_input"]).parent) if kw and kw.get("lagrangian_input") else str(o.dir.parent)
        f, _ = QFileDialog.getOpenFileName(self, "The initial conditions of this simulation (combined_ics.hdf5)",
                                           start, "Initial conditions (*.hdf5 *.h5 *.hdf);;All files (*)")
        if f:
            self._ics[self._ics_key(o)] = f
            self.status.emit(f"{f}: the initial conditions of {o.title} (point values and exact zooms read them)")
            self._refresh_server_button()

    def server_phase(self) -> str:
        return "starting" if self._server_starting else "running" if self._server_running else "stopped"

    def cache_dir(self, o) -> Path:
        """The tessellation folder for output 'o': the one typed or picked, else the default (default_cache_dir)."""
        return Path(self.cache_edit.text().strip() or _ex.default_cache_dir(str(o.dir), self.scratch_dirs())).expanduser()

    def tess_state(self, kw: dict | None) -> dict | None:
        """grids.tessellation_state of these server_kwargs (None without them), kept until the folder changes (a file
        added, renamed or removed changes its mtime): the Source line is redrawn on every output change."""
        if not kw:
            return None
        cache = Path(kw["tessellation_cache"])
        try:
            stamp = cache.stat().st_mtime_ns
        except OSError:
            stamp = None
        key = (str(cache), stamp, kw["snapshot"], kw.get("lagrangian_input"), bool(kw.get("phase_space", True)))
        st = self._tess_memo.get(key)
        if st is None:
            st = G.tessellation_state(cache, kw["snapshot"], kw.get("lagrangian_input"),
                                      phase_space=bool(kw.get("phase_space", True)))
            if len(self._tess_memo) > 64:
                self._tess_memo.clear()
            self._tess_memo[key] = st
        return st

    def tess_quick(self, o=None) -> bool:
        """Can output 'o''s tessellation be loaded without asking: built already (every partition's flat mesh on
        disk), or a snapshot small enough to be tessellated whole in memory? A big snapshot not built yet waits for
        Build tessellation (it takes about as long as a grid run, and tens of GB of disk)."""
        o = self.current if o is None else o
        if o is None or not self._same(o, self.current):
            return False
        kw = self.server_kwargs()
        if kw is None or G.ics_problem(kw, o.sim):
            return False
        st = self.tess_state(kw)
        if st and st["ready"]:
            return True
        cost = G.server_cost(kw["snapshot"], kw.get("phase_space", True))
        return cost is not None and not cost["split"]

    def load_then(self, o, then) -> bool:
        """Run 'then()' once output 'o''s tessellation is loaded: at once when it is, after the load when it is loading
        or can load without asking (tess_quick: the load starts here), else False (the caller says to build it)."""
        if self._server_running and self._same(self._server_output, o):
            then()
            return True
        if self._server_starting and self._same(self._server_output, o):
            self._after_load.append((o, then))
            return True
        if self._server_starting or not self.tess_quick(o):
            return False
        self._after_load = [(o, then)]
        self.start_server(confirm=False)
        return self._server_starting

    def tessellation_text(self, kw: dict | None) -> str:
        """The Source group's line on the current output's tessellation (while nothing runs on it)."""
        o = self.current
        if o is None:
            return ""
        if kw is None:
            return _ex.NO_SNAPSHOT_TEXT
        why = G.ics_problem(kw, o.sim)
        if why:
            return why
        st = self.tess_state(kw) or {}
        gb = f"{st.get('bytes', 0) / 1e9:.1f} GB" if st.get("bytes", 0) >= 1e8 else \
            f"{st.get('bytes', 0) / 1e6:.0f} MB"
        if st.get("ready"):
            return f"Tessellation: ready, {gb}. A click on the map or point values load it."
        if st.get("complete"):
            return (f"Tessellation: built, {gb}. Its first load also writes each partition's compact copy (once; "
                    f"later loads take seconds).")
        if st.get("built"):
            return (f"Tessellation: {st['built']} of {st['parts']} partitions built ({gb}); Build tessellation "
                    f"finishes it.")
        cost = G.server_cost(kw["snapshot"], kw.get("phase_space", True))
        if cost and cost["split"]:
            return (f"Tessellation: not built ({cost['particles']:,} particles: ~{cost['cache_gb']:.0f} GB on disk, "
                    f"about as long as a grid run, once).")
        if cost:
            return f"Tessellation: made in memory when needed ({cost['particles']:,} particles)."
        return "Tessellation: not built."

    def _refresh_server_button(self):
        phase = self.server_phase()
        o = self.current
        # the streams table under the map: while a tessellation is loaded (or the table still holds an answer)
        self.view.streams.setVisible(phase == "running" or self.view.streams.rowCount() > 0)
        kw = self.server_settings(o) if o is not None else None
        full = self.server_kwargs() if kw is not None else None
        self.ics_row.setVisible(bool(kw and kw.get("phase_space")))
        self.ics_btn.setVisible(bool(kw and kw.get("phase_space")))
        snap = Path(kw["snapshot"]) if kw else None
        self.snapshot_name.set_full_text(snap.name if snap else "not found")
        self.snapshot_name.setToolTip(str(snap) if snap else "")
        lag = kw.get("lagrangian_input") if kw else None
        self.ics_name.set_full_text(Path(lag).name if lag else "the snapshot's own InitialCoordinates")
        self.ics_name.setToolTip(str(lag or ""))
        if not self._cache_user_set and o is not None:
            self.cache_edit.setPlaceholderText(str(self.cache_dir(o)))
        mine = self._same(self._server_output, o) if o is not None else False
        if phase == "starting":
            self.server_btn.setText(_ex.TESS_CANCEL_TEXT)
            self.server_btn.setEnabled(True)
        elif phase == "running" and mine:
            self.server_btn.setText(_ex.TESS_UNLOAD_TEXT)
            self.server_btn.setEnabled(True)
            self.server_state.setText(f"Tessellation: loaded ({self._server_info}). Click the map for the streams "
                                      "at a point.")
        else:
            why = _ex.NO_SNAPSHOT_TEXT if o is not None and kw is None else G.ics_problem(kw, o.sim if o else "")
            st = self.tess_state(full) if full and not why else None
            quick = bool(st and st["ready"])
            self.server_btn.setText(_ex.TESS_LOAD_TEXT if quick else _ex.TESS_BUILD_TEXT)
            self.server_btn.setEnabled(kw is not None and not why)
            if self._tess_note and self._same(self._tess_note_for, o):
                self.server_state.setText(self._tess_note)
            else:
                self._tess_note = ""
                self.server_state.setText(self.tessellation_text(full) if o is not None else "")
                self.server_state.setToolTip("")
            if phase == "running":              # loaded for another output: its memory is still held
                other = getattr(self._server_output, "title", "another output")
                self.server_state.setText(self.server_state.text() + f" (Loaded now: {other}'s; Unload frees it.)")
                self.server_btn.setText(_ex.TESS_UNLOAD_TEXT)
                self.server_btn.setEnabled(True)
        self.changed.emit()

    def _set_tess_note(self, text: str):
        """An outcome the Source line keeps (a failure, a load held) until the next action on this output."""
        self._tess_note, self._tess_note_for = text, self.current
        self._refresh_server_button()

    def _server_button(self):
        if self._server_starting:
            self._after_load = []
            self._server.cancel()
            return
        if self._server_running:
            self._to_stop.emit()
            self._server_running = False
            self._refresh_server_button()
            return
        self._tess_note = ""
        self.start_server()

    def start_server(self, confirm: bool = True):
        kw = self.server_kwargs()
        if kw is None or self._shut:
            return
        cache = Path(kw["tessellation_cache"])
        cost = G.server_cost(kw["snapshot"], kw.get("phase_space", True))
        st = self.tess_state(kw) or {}
        need = None if not cost else (cost["budget_gb"] if cost["split"] else cost["single_gb"])
        if st.get("ready") and cost and cost["split"]:
            need = None                         # mapped flat meshes: the memory of the pages a request touches
        if not self.heavy_ok("Load the tessellation", f"The tessellation of {Path(kw['snapshot']).name} "
                             f"({cost['particles']:,} particles)" if cost else "The tessellation", need):
            self._after_load = []
            self._set_tess_note("Tessellation: not loaded: a DTFE run is going.")
            return
        free = _free_gb(cache)
        moved = ""
        if cost and not self._cache_user_set and free < 1.1 * cost["cache_gb"] and not st.get("built") \
                and not G.cached_partition_sets(cache, kw["snapshot"], kw.get("lagrangian_input")):
            # the default folder's disk has no room for the tessellations (and holds none of them yet): the roomiest
            # of the other disks that hold simulations (the scratch disk), when it has
            alt = max(((r, _free_gb(r)) for r in self.ic_roots() if r.is_dir() and os.access(r, os.W_OK)
                       and "Mobile Documents" not in str(r)), key=lambda t: t[1], default=None)
            if alt is not None and alt[1] >= 1.1 * cost["cache_gb"]:
                moved = f" (moved from {cache}: {free:.0f} GB free there)"
                cache, free = alt[0] / ".dtfe-tessellation-cache", alt[1]
                kw["tessellation_cache"] = str(cache)
                self.cache_edit.setText(str(cache))
        if confirm and cost and cost["split"] and not st.get("ready"):
            room = "" if free >= 1.1 * cost["cache_gb"] else \
                "\n\n⚠ Not enough room there: choose a tessellation folder on a disk with more free space (…)."
            first = ("every partition is built already: this first load reads each once and writes its compact copy "
                     "beside it; later loads take seconds." if st.get("complete") else
                     f"builds every partition{' still missing' if st.get('built') else ''}, about as long as a grid "
                     f"run of this snapshot; later loads take seconds.")
            text = (f"{cost['particles']:,} particles: one tessellation would need ~{cost['single_gb']:.0f} GB, "
                    f"more than the {cost['budget_gb']:.0f} GB this machine allows a run. It is kept on disk as "
                    f"partitions instead:\n\n"
                    f"  folder  ~{cost['cache_gb']:.0f} GB in {cache}  ({free:.0f} GB free){moved}\n"
                    f"  now  {first}{room}\n\nBuild it?")
            if QMessageBox.question(self, "Build the tessellation", text) != QMessageBox.Yes:
                self._after_load = []
                return
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self._after_load = []
            self._set_tess_note(f"Tessellation: cannot create its folder: {e}")
            return
        import tempfile
        if self._server_log is not None:            # the previous load's log: one file per start piled up
            self._server_log.unlink(missing_ok=True)
        fd, log = tempfile.mkstemp(prefix="dtfe-explore-", suffix=".log")
        os.close(fd)                                # the Estimator opens it by name; the descriptor leaked per start
        self._server_log = Path(log)
        kw["log_path"] = str(self._server_log)
        self._server_output = self.current
        # point zooms remembered from another load are dropped (perhaps other options); exact zooms do not depend
        # on it and stay
        from collections import OrderedDict
        self._zoom_memo = OrderedDict((k, v) for k, v in self._zoom_memo.items() if k[-1])
        self._tess_note = ""
        self._server_starting = True
        self._build_start = time.time()
        self._build_ready = bool(st.get("ready"))
        self._refresh_server_button()
        self.server_state.setText("Tessellation: loading…" if self._build_ready else "Tessellation: building…")
        self._build_timer.start()
        self._threads()
        self._to_start.emit(kw)

    def _poll_build(self):
        """Progress of a load or build from the evaluator's log: the composite's '[partitions k/N]' lines."""
        if not self._server_starting or self._server_log is None:
            self._build_timer.stop()
            return
        try:
            text = self._server_log.read_text(errors="replace")[-20000:]
        except OSError:
            return
        import re
        m = re.findall(r"\[partitions (\d+)/(\d+)\]", text)
        el = time.time() - self._build_start
        verb = "loading" if self._build_ready else "building"
        msg = f"Tessellation: {verb}… {int(el)} s"
        if m:
            msg = f"Tessellation: {verb} partition {m[-1][0]} of {m[-1][1]} ({int(el)} s)"
        elif "AUTO-TUNE (serve)" in text:
            msg = f"Tessellation: too big to hold whole: building it as partitions… {int(el)} s"
        if self._same(self._server_output, self.current):
            self.server_state.setText(msg)

    def _server_started(self, info, region):
        self._server_starting = False
        self._build_timer.stop()
        self._server_running = True
        self._server_info = info
        self._tess_memo.clear()                     # a build or the first load wrote files
        o = self._server_output
        if o is not None and o.box is None and region is not None:
            # the output did not know its box: the evaluator's is authoritative (the same coordinates)
            o.box = (tuple(region[:, 0]), tuple(region[:, 1]))
            if self._same(o, self.current):
                self.current.box = o.box            # (a refresh may have replaced the object meanwhile)
                self._show_output(self.current)
        self._refresh_server_button()
        self.status.emit(f"tessellation loaded ({info})")
        waiting, self._after_load = self._after_load, []
        for wo, then in waiting:                    # a click or a point zoom that asked for it
            if self._same(wo, o):
                then()
        if self._same(o, self.current):
            self._carry_zoom(server_started=True)   # a zoom window kept from another output: evaluated here now
        if self._grid_shown and self._grid_zoom_on():
            self.show_grid(True)                    # a nested zoom's squares: point values now

    def _server_stopped(self):
        self._server_running = False
        self._refresh_server_button()

    def _server_failed_detail(self, full: str):
        """A load that failed: its whole message (the command and the log's last lines) on the Source line's
        tooltip; the line itself says why in one line (failure_reason)."""
        self.server_state.setToolTip(full[-3000:])

    def _server_failed(self, msg):
        if not self._server_starting and self._grid_zoom_job_failed("point", msg):    # a nested zoom's square
            return
        if self._server_starting:
            self._server_starting = False
            self._build_timer.stop()
            self._after_load = []
            tip = self.server_state.toolTip()
            self._tess_note_for = self._server_output
            self._tess_note = "Tessellation: failed: " + msg
            self._tess_memo.clear()
            self._refresh_server_button()
            self.server_state.setToolTip(tip)
            if self._zoom_pending:
                self._zoom_pending = False
                self._end_zoom_progress()
            self.view.answer_title.setText("⚠ the tessellation did not load: " + msg)
        elif self._zoom_pending:
            self._zoom_pending = False
            self._end_zoom_progress()
            self.zoom_state.setText("⚠ " + msg)
            self.changed.emit()
        else:
            self.view.answer_title.setText("⚠ " + msg)

    def _click(self, r, c):
        if self._grid_shown:                 # the grid is a picture: no cells under the mouse
            return
        pt = self._point(r, c)
        if pt is None:
            return
        self.view.canvas.marker = (r, c)
        self.view.canvas.update()            # (the marker: paintEvent)
        k = self._void_pick(r, c)
        if k is not None:                    # the inspector: the whole entry of the void clicked
            self._void_picked = (self._void_cache_key(self.current), k)
            self.void_info.setText(G.void_info(self._void_result(), k))
            self.void_goto.setEnabled(not self.is_zoomed())
        x, value, (row, col) = pt
        o = self._req["output"]
        what = f"hi-res point ({row}, {col})" if self._req.get("pts") else "zoom point" if self.is_zoomed() else \
            f"cell {tuple(int(v) for v in o.plane_point(self._req['axis'], self._req['index'], row, col))}"
        point = np.ascontiguousarray(x[:o.dim]).reshape(1, o.dim)

        def ask():
            self.view.answer_title.setText("asking…")
            self._to_query.emit(point)
        if self._server_running and self._same(self._server_output, o):
            ask()
            return
        self.view.streams.setRowCount(0)
        if self.load_then(o, ask):
            self.view.answer_title.setText(f"<b>{what}</b>: {value:.5g}. Loading the tessellation for the streams "
                                           "at this point…")
            return
        kw = self.server_settings(o)
        why = _ex.NO_SNAPSHOT_TEXT if kw is None else G.ics_problem(kw, o.sim)
        self.view.answer_title.setText(f"<b>{what}</b>: {value:.5g}. " + (
            f"No streams here: {why}" if why else
            "The streams at this point need the tessellation: Build tessellation (Zoom tab, Source), once."))

    def _answered(self, pts, f):
        x = pts[0]
        n = int(f.streams[0])
        caustic = ""
        if f.caustic is not None and int(f.caustic[0]) & 3 == 3:
            caustic = " · on a fold caustic"
        dim = len(x)                                    # 2 for a 2D server's points
        sigma = float(np.sqrt(max(sum(f.dispersion[0][i] for i in G.sym_diag(dim)), 0.0)))
        vec = lambda a, fmt: "(" + ", ".join(format(float(c), fmt) for c in a) + ")"
        self.view.answer_title.setText(
            f"<b>{vec(x, '.2f')} Mpc</b>: {n} stream{'s' if n != 1 else ''} · "
            f"ρ/ρ̄ = {f.density[0]:.4g} · |v̄| = {np.linalg.norm(f.velocity[0]):.1f} km/s · σ = {sigma:.1f} km/s"
            + caustic)
        t = self.view.streams
        t.setRowCount(0)
        if f.offsets is None:
            return
        sl = f.stream_slice(0)
        for k, i in enumerate(range(sl.start, sl.stop)):
            v = f.stream_velocity[i]
            q = f.stream_lagrangian[i] if f.stream_lagrangian is not None else None
            sval = f.stream_scalar[i] if f.stream_scalar is not None else None
            cells = [str(k + 1), f"{f.stream_density[i]:.4g}", vec(v, ".0f"),
                     f"{np.linalg.norm(v):.0f}",
                     "—" if q is None else vec(q, ".2f"),
                     "—" if sval is None else f"{float(np.ravel(sval)[0]):.4g}"]
            t.insertRow(k)
            for c, text in enumerate(cells):
                t.setItem(k, c, QTableWidgetItem(text))
