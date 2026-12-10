"""The Explore tab's flow lines: FlowMixin, the part of ExploreControls that draws where the matter on the map streams
-- the 'Flow lines' row under 'Compare with' (streamlines of this snapshot, or path lines and streaklines across the
redshifts of its simulation), the worker thread that computes them (flow.py) and the overlay it hands the canvas."""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox

import flow as F
import grids as G
from app_widgets import tip_auto

FLOW_ITEMS = (("off", None), ("streamlines", "stream"), ("path lines", "path"), ("streaklines", "streak"))
FLOW_TIP = ("Lines of the flow of matter over the map, from the velocity grids. Streamlines: along the velocity on "
            "this slice at this snapshot (the arrows' field as lines). Path lines: where the matter on this slice was, "
            "or will be, at the redshift chosen beside, carried in 3D through the velocity of every snapshot in "
            "between and drawn projected on the slice, faint at the earlier end, the arrow at the later one. "
            "Streaklines: the matter that passed fixed points of the slice (the dots) between the two redshifts, as it "
            "lies at the later one: the line a dye released there all the while would draw. Where the three differ, "
            "the flow changed between the snapshots. The velocity is read at most 256 cells a side (a coarse copy "
            "where there is one) and kept in memory, so moving the slice is quick once it is read; a 1024³ grid "
            "without a coarse copy is a pass over its 12.9 GB velocity file once, then kept in the user cache")
FLOW_FROM_TIP = ("The other end of the path lines and streaklines: another snapshot of this simulation with a velocity "
                 "grid; the velocity of every snapshot in between is used. An earlier one shows where the matter on "
                 "the slice came from, a later one where it goes")
FLOW_COUNT_TIP = ("How many lines: seeds on a lattice of this many a side over the map (streaklines: half as many a "
                  "side); for streamlines, their spacing")
FLOW_DEFAULT_COUNT = 24


def _explore():
    """The explore module, imported when first needed (explore imports this module while it is being loaded)."""
    import explore
    return explore


class FlowWorker(QObject):
    """Computes one request's flow lines off the GUI thread (flow.compute), and their painter paths."""
    done = Signal(object)
    failed = Signal(object, str)

    @Slot(object)
    def run(self, req: dict):
        try:
            with G.watched(req["progress"]):
                res = F.compute(req)
            from explore_canvas import segments_path
            lo, hi = res["window"]
            res["paths"] = [(alpha, segments_path(segs)) for alpha, segs in F.bands(res["lines"], res["mode"], lo, hi)]
            res["head_fracs"] = F.head_fractions(res["heads"], lo, hi)
            res["dot_fracs"] = None if res.get("dots") is None else F.to_fractions(res["dots"], lo, hi)
            self.done.emit(res)
        except G.LoadCancelled:
            self.failed.emit(req, "")
        except Exception as e:                  # a partial file, a vanished disk
            self.failed.emit(req, _explore().failure_text(e))


class FlowMixin:
    """ExploreControls' flow lines (explore.py builds the row with _build_flow_row and calls _flow_fill when the output
    or field changes, _flow_refresh once a map or a zoom is drawn, _flow_clear when the figure grid replaces it)."""

    def _build_flow_row(self, f):
        """The 'Flow lines' row: the kind, the other redshift, how many; a grey note under it."""
        row = QHBoxLayout()
        self.flow_mode = QComboBox()
        for text, mode in FLOW_ITEMS:
            self.flow_mode.addItem(text, mode)
        tip_auto(self.flow_mode, FLOW_TIP)
        self.flow_mode.currentIndexChanged.connect(self._flow_mode_changed)
        row.addWidget(self.flow_mode)
        self.flow_from = QComboBox()
        self.flow_from.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.flow_from.setMinimumContentsLength(10)
        tip_auto(self.flow_from, FLOW_FROM_TIP)
        self.flow_from.currentIndexChanged.connect(self._flow_from_changed)
        row.addWidget(self.flow_from, 1)
        self.flow_count = QSpinBox()
        self.flow_count.setRange(4, 64)
        self.flow_count.setValue(FLOW_DEFAULT_COUNT)
        self.flow_count.setSuffix("/side")
        self.flow_count.setKeyboardTracking(False)
        tip_auto(self.flow_count, FLOW_COUNT_TIP)
        self.flow_count.valueChanged.connect(lambda *_: self._flow_refresh())
        row.addWidget(self.flow_count)
        f.addRow("Flow lines", row)
        self.flow_note = QLabel("")
        self.flow_note.setWordWrap(True)
        self.flow_note.setStyleSheet("color: gray")
        f.addRow("", self.flow_note)
        f.setRowVisible(self.flow_note, False)
        self._flow_form = f
        self._flow_chain: list = []             # flow.series() of the output shown
        self._flow_gap = ""                     # flow.series_gap(): why it has no other snapshot
        self._flow_z_pref = None                # the other end's redshift the user chose last
        self._flow_job = None                   # the request with the worker
        self._flow_next = None                  # ... and the latest one waiting for it
        self._flow_key = None                   # the request whose lines are on the canvas
        self._flow_res = None                   # ... and its result (Save image draws it too)
        self._flow_thread = None
        self._flow_worker = FlowWorker()
        self._flow_worker.done.connect(self._flow_done)
        self._flow_worker.failed.connect(self._flow_failed)
        self._to_flow.connect(self._flow_worker.run)
        self._flow_tick = QTimer(self, interval=300)
        self._flow_tick.timeout.connect(self._flow_progress)
        self._flow_sync()

    # ---------------------------------------------------------------- the menus
    def _flow_fill(self):
        """The other-redshift menu for the output shown: every other snapshot of its run (flow.series), 'from z' for
        an earlier one and 'to z' for a later one; the one chosen before kept by its redshift, else the earliest."""
        o = self.current
        outs = [b for _, b in self.outputs]
        chain = F.series(o, outs) if o is not None else []
        self._flow_chain = chain
        # why path lines and streaklines cannot run here, said when one is chosen ('' when they can)
        self._flow_gap = F.series_gap(o, outs) if o is not None and len(chain) < 2 else ""
        keep = self._flow_z_pref
        self.flow_from.blockSignals(True)
        self.flow_from.clear()
        zo = float(o.redshift) if chain else None
        for b in chain:
            if b is o or str(b.root) == str(o.root):
                continue
            z = float(b.redshift)
            word = "from" if z > zo else "to"
            other = "" if b.prefix == o.prefix else f" · {G.type_label(b)}"
            self.flow_from.addItem(f"{word} z = {z:.2f}{other}", str(b.root))
            self.flow_from.setItemData(self.flow_from.count() - 1, str(b.root) + ".*", 3)    # Qt.ToolTipRole
        j = -1
        if keep is not None:
            zs = [float(self._by_root[self.flow_from.itemData(i)].redshift) if self.flow_from.itemData(i) in
                  self._by_root else None for i in range(self.flow_from.count())]
            near = [i for i, z in enumerate(zs) if z is not None and abs(z - keep) < 1e-3]
            j = near[0] if near else -1
        if j < 0 and self.flow_from.count():
            j = 0                               # the earliest (the series runs earliest first)
        self.flow_from.setCurrentIndex(j)
        self.flow_from.blockSignals(False)
        self._flow_sync()

    def _flow_sync(self):
        """Grey out what does not apply: the whole row without a velocity grid (its tooltip says why), path lines and
        streaklines without another snapshot, the redshift menu for streamlines."""
        o = self.current
        why = F.flow_why(o) if o is not None else "no map shown"
        self.flow_mode.setEnabled(not why)
        if why:
            self.flow_mode.setToolTip(f"no flow lines: {why}")
        else:
            tip_auto(self.flow_mode, FLOW_TIP)
        other = self.flow_from.count() > 0     # (path lines and streaklines stay choosable: chosen without
        mode = self.flow_mode.currentData()     # another snapshot, the note says what is missing)
        self.flow_from.setEnabled(not why and other and mode in ("path", "streak"))
        self.flow_count.setEnabled(not why and mode is not None)

    def _flow_mode_changed(self, *_):
        self._flow_sync()
        self._flow_refresh()

    def _flow_from_changed(self, *_):
        b = self._by_root.get(self.flow_from.currentData())
        if b is not None:
            self._flow_z_pref = float(b.redshift)
        self._flow_refresh()

    # ---------------------------------------------------------------- requests
    def _flow_request(self) -> dict | None:
        """The flow lines the map on screen wants, or None (off, no velocity, the figure grid or the 3D view)."""
        mode = self.flow_mode.currentData()
        if mode is None or getattr(self, "_shut", False) or self._grid_shown or getattr(self, "_3d_shown", False):
            return None
        g = self._geometry()
        if g is None or self._req is None:
            return None
        o = self._req["output"]
        if F.flow_why(o):
            return None
        axis, _index, rest, lo, hi, _n0, _n1 = g
        pos = self._slice_position()
        if pos is None:
            return None
        other = None
        if mode != "stream":
            other = self._by_root.get(self.flow_from.currentData())
            if other is None:
                return None
        count = int(self.flow_count.value())
        key = (mode, str(o.root), None if other is None else str(other.root), int(axis), tuple(int(r) for r in rest),
               round(float(pos), 9), tuple(np.round(np.asarray(lo, float), 9)), tuple(np.round(np.asarray(hi, float), 9)),
               count)
        return {"mode": mode, "output": o, "other": other, "chain": list(self._flow_chain), "axis": int(axis),
                "rest": [int(r) for r in rest], "position": float(pos),
                "window": (np.asarray(lo, float), np.asarray(hi, float)), "count": count, "key": key,
                "progress": {"t0": time.monotonic()}}

    @staticmethod
    def _flow_same_place(a, b) -> bool:
        """Two requests' lines that differ only in the slice's place: the old ones stay on screen until the new are
        in (scrolling through the slices does not blink)."""
        return a is not None and b is not None and a[:5] == b[:5] and a[6:] == b[6:]

    def _flow_refresh(self, *_):
        """Ask for the flow lines the map on screen wants (none: they go); only the latest request is served, one in
        flight for another is stopped."""
        req = self._flow_request()
        if req is None:
            self._flow_clear()
            mode = self.flow_mode.currentData()
            gap = getattr(self, "_flow_gap", "")
            if mode in ("path", "streak") and gap and self.flow_from.count() == 0 and self.current is not None:
                what = "path lines" if mode == "path" else "streaklines"
                self._flow_say(f"No {what}: they run between two snapshots of one simulation, and {gap}.")
            return
        if req["key"] == self._flow_key:
            return
        if self._flow_key is not None and not self._flow_same_place(self._flow_key, req["key"]):
            self._flow_clear(keep_job=True)     # the old lines belong to another map
        job = self._flow_job
        if job is not None:
            if job["key"] == req["key"]:
                self._flow_next = None
                return
            job["progress"]["cancel"] = True
            self._flow_next = req
            return
        self._flow_start(req)

    def _flow_start(self, req: dict):
        self._flow_job = req
        if self._flow_thread is None:
            self._flow_thread = QThread(self)
            self._flow_worker.moveToThread(self._flow_thread)
            self._flow_thread.start()
        self._to_flow.emit(req)
        self._flow_tick.start()

    def _flow_progress(self):
        """The note while lines are being made (after a moment): the step, and the bytes of a velocity grid read."""
        job = self._flow_job
        if job is None:
            self._flow_tick.stop()
            return
        prog = job["progress"]
        if time.monotonic() - prog["t0"] < 0.4:
            return
        text = prog.get("flow_text", "computing")
        done, total = prog.get("read_done", 0), prog.get("read_total", 0)
        if total and done < total:
            gb = total >= 1e9
            k = 1e9 if gb else 1e6
            text += f", {done / k:.1f} of {total / k:.1f} GB" if gb else f", {done / k:.0f} of {total / k:.0f} MB"
        self._flow_say(f"flow lines: {text}…")

    def _flow_say(self, text: str):
        self.flow_note.setText(text)
        self._flow_form.setRowVisible(self.flow_note, bool(text))

    def _flow_after(self):
        """The worker is free: the request waiting for it goes."""
        self._flow_job = None
        nxt, self._flow_next = self._flow_next, None
        if nxt is not None and not getattr(self, "_shut", False):
            self._flow_start(nxt)
        else:
            self._flow_tick.stop()

    def _flow_done(self, res: dict):
        self._flow_after()
        want = self._flow_request()
        if want is None or want["key"] != res["key"]:
            return                              # the map moved on meanwhile (its own request follows)
        self._flow_key, self._flow_res = res["key"], res
        c = self.view.canvas
        c.flow = {"paths": res["paths"], "heads": res["head_fracs"], "dots": res["dot_fracs"]}
        c._redraw()
        self._flow_say(self._flow_text(res))

    def _flow_failed(self, req: dict, text: str):
        self._flow_after()
        if text:
            want = self._flow_request()
            if want is not None and want["key"] == req["key"]:
                self._flow_clear(keep_job=True)
                self._flow_say(f"flow lines: {text}")

    @staticmethod
    def _flow_text(res: dict) -> str:
        """The note under the row once the lines are drawn: what they are, from what, how far the matter moved."""
        n, t = len(res["lines"]), res.get("seconds", 0.0)
        took = f"{t:.1f} s" if t >= 0.1 else "under 0.1 s"
        src = res["grids"][0] if len(set(res["grids"])) == 1 else "the snapshots' velocity grids"
        if res["mode"] == "stream":
            at = "" if res["z"][0] is None else f" at z = {res['z'][0]:.2f}"
            return f"{n} streamlines of the in-plane velocity{at}, from {src} · {took}"
        z0, z1 = res["z"]
        what = "path lines" if res["mode"] == "path" else "streaklines (released at the dots)"
        moved = ""
        if res.get("moved") is not None:
            moved = f" · median move {res['moved']:.1f} Mpc in the plane"
            if res.get("out_of_plane"):
                moved += f", {res['out_of_plane']:.1f} Mpc across it"
        return f"{n} {what}, z = {z0:.2f} → {z1:.2f} through {res['snapshots']} snapshots, from {src}{moved} · {took}"

    def _flow_clear(self, keep_job: bool = False):
        """No flow lines on the canvas (off, another map, the figure grid); a request in flight stops unless kept."""
        if not keep_job and self._flow_job is not None:
            self._flow_job["progress"]["cancel"] = True
            self._flow_next = None
        had = self.view.canvas.flow is not None
        self.view.canvas.flow = None
        self._flow_key = self._flow_res = None
        if had:
            self.view.canvas._redraw()
        if not keep_job:
            self._flow_say("")

    def _flow_shown(self) -> bool:
        """Flow lines on the map now (Save image draws them with the arrows)."""
        return self._flow_res is not None and self.view.canvas.flow is not None and bool(self._flow_res["lines"])

    def _flow_shutdown(self):
        """The window closes: the request in flight stops and the thread ends."""
        if self._flow_job is not None:
            self._flow_job["progress"]["cancel"] = True
        self._flow_next = None
        self._flow_tick.stop()
        th, self._flow_thread = self._flow_thread, None
        if th is not None:
            th.quit()
            for _ in range(6):
                if th.wait(5000):
                    break

    # ---------------------------------------------------------------- saved figures
    def _flow_mpl(self, ax, um) -> int:
        """The flow lines on screen over a saved map (matplotlib, in the axes' unit map 'um'): white over a dark edge
        as on screen, the same opacities, the arrowheads. Returns the lines drawn."""
        res = self._flow_res
        if not self._flow_shown():
            return 0
        from matplotlib.collections import LineCollection
        a0, a1 = F.ALPHA.get(res["mode"], (0.85, 0.85))
        segs, alphas = [], []
        for ln in res["lines"]:
            if len(ln) < 2:
                continue
            xy = np.column_stack([um.x(ln[:, 0]), um.y(ln[:, 1])])
            s = np.stack([xy[:-1], xy[1:]], axis=1)
            segs.append(s)
            alphas.append(a0 + (a1 - a0) * (np.arange(len(s)) + 0.5) / len(s))
        if not segs:
            return 0
        segs, alphas = np.concatenate(segs), np.concatenate(alphas)
        dark = np.zeros((len(alphas), 4))
        dark[:, 3] = 0.55 * alphas
        white = np.ones((len(alphas), 4))
        white[:, 3] = alphas
        ax.add_collection(LineCollection(segs, colors=dark, linewidths=1.6, capstyle="round", zorder=4))
        ax.add_collection(LineCollection(segs, colors=white, linewidths=0.7, capstyle="round", zorder=5))
        if res["heads"]:
            h = np.asarray(res["heads"], float)
            hx, hy = um.x(h[:, 0]), um.y(h[:, 1])
            d = np.column_stack([um.x(h[:, 0] + h[:, 2]) - hx, um.y(h[:, 1] + h[:, 3]) - hy])
            norm = np.hypot(d[:, 0], d[:, 1])
            ok = norm > 0
            span = abs(float(um.x(res["window"][1][0]) - um.x(res["window"][0][0])))
            ratio = span / max(float(res["window"][1][0] - res["window"][0][0]), 1e-300)   # axes units per Mpc
            size = np.minimum(0.012 * span, 0.4 * h[ok, 4] * ratio)            # no bigger than its line
            d = d[ok] / norm[ok, None] * size[:, None]
            ax.quiver(hx[ok], hy[ok], d[:, 0], d[:, 1], angles="xy", scale_units="xy", scale=1.0, pivot="tip",
                      color="white", edgecolor="black", linewidth=0.3, width=0.0025, headwidth=4.5, headlength=5,
                      headaxislength=4.5, zorder=6)
        if res.get("dots") is not None and len(res["dots"]):
            dts = np.asarray(res["dots"], float)
            ax.scatter(um.x(dts[:, 0]), um.y(dts[:, 1]), s=5, c="white", edgecolors="black", linewidths=0.3,
                       zorder=6)
        return len(res["lines"])
