"""The Explore tab's critical points: CriticalMixin, the part of ExploreControls that finds the shown field's minima,
1-saddles, 2-saddles and maxima ('lamina critical' in a helper process, one at a time, cached per output, field and
smoothing), draws them over the map with a marker per kind, filters them by persistence or by the void catalogue's
footprint-box rule, names the one under the mouse, and shows their distributions (PDF and CDF of nu per kind)."""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import QProcess, QProcessEnvironment, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QToolButton,
                               QVBoxLayout)

import grids as G
from app_widgets import tip_auto
from dtfelib import config

KINDS = ("minima", "saddle1", "saddle2", "maxima")
KIND_NAME = {"minima": "minimum", "saddle1": "1-saddle", "saddle2": "2-saddle", "maxima": "maximum"}
KIND_LABEL = {"minima": "minima", "saddle1": "1-saddles", "saddle2": "2-saddles", "maxima": "maxima"}
KIND_GLYPH = {"minima": "○", "saddle1": "×", "saddle2": "△", "maxima": "+"}
KIND_COLOUR = {"minima": (80, 150, 255), "saddle1": (60, 200, 110), "saddle2": (200, 110, 255), "maxima": (255, 90, 80)}
# the map's field -> the field lamina finds the critical points of (smooth scalars; the T-web's from the potential)
CRIT_FIELDS = {"density": "density", "divergence": "divergence", "divergence_streams": "divergence",
               "dispersion": "dispersion", "mass_flux_divergence": "mass_flux_divergence", "scalar": "scalar",
               "tweb": "potential", "tweb_eigenvalues": "potential"}
FIELD_TEXT = {"density": "the density contrast", "divergence": "the velocity divergence", "dispersion":
              "the velocity dispersion", "mass_flux_divergence": "the mass-flux divergence", "scalar": "the scalar",
              "potential": "the gravitational potential"}
CRIT_BYTES_PER_CELL = 16.0      # lamina critical: the grid, its smoothing, the basin labels (float32 + int32)

CRIT_TIP = ("Draw the shown field's critical points, smoothed in 3D at the voids' σ: minima ○, 1-saddles ×, "
            "2-saddles △ and maxima +, large and filled on this slice's own layer, thin within σ of it. All four are "
            "found by one rule (each grid point against its 14 neighbours of the grid's triangulation), so on a "
            "periodic box minima − 1-saddles + 2-saddles − maxima = 0 exactly; each position is refined below a cell. "
            "In the density, 1-saddles sit in the walls between two voids and 2-saddles on the filaments between two "
            "clusters. Fields: density, velocity divergence, dispersion, mass-flux divergence, a custom scalar, and "
            "the potential for the T-web.")
PERSIST_TIP = ("Hide the minor points: a minimum's persistence is how far its basin fills before it spills over a "
               "1-saddle into a deeper one, a maximum's how far its peak drops before joining a higher one. For the "
               "density it is measured in ln(1 + δ), the log of the density ratio (0.1 = a basin 10% emptier than "
               "its rim: ν units would squeeze every void below 0.4, as δ ≥ −1); for the other fields in units of "
               "the field's spread σ (ν). The saddle that closes such a pair takes its persistence; saddles paired "
               "with another saddle (loops of the web) have none and are hidden while a cut is set. Unlike a box of "
               "cells, the cut means the same on every grid.")
BOX_TIP = ("Only the minima and maxima that are also the extremum of their footprint box: the void catalogue's own "
           "rule (the thesis's), so the minima drawn are the catalogue's voids")


def persist_unit(res: dict | None) -> str:
    """The persistence's unit as the cut shows it: ' in ln(1+δ)' for the density, 'σ' otherwise."""
    return " in ln(1+δ)" if res and res.get("persistence_unit") == "ln(1+delta)" else "σ"


class CritDistDialog(QDialog):
    """The PDF and CDF of nu per kind of the critical points drawn (the filters applied), for the map's field."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.setWindowTitle("Critical points: distributions")
        self.resize(900, 420)
        v = QVBoxLayout(self)
        self.title = QLabel("")
        self.title.setWordWrap(True)
        v.addWidget(self.title)
        self.fig = Figure(figsize=(9, 3.8), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        v.addWidget(self.canvas, 1)
        self.ax_pdf, self.ax_cdf = self.fig.subplots(1, 2)
        self.data: dict | None = None

    def show_data(self, title: str, nus: dict[str, np.ndarray]):
        """nus: kind -> the nu values drawn."""
        self.data = {k: np.asarray(v, dtype=float) for k, v in nus.items()}
        self.title.setText(title)
        a, b = self.ax_pdf, self.ax_cdf
        a.clear()
        b.clear()
        allv = np.concatenate([v for v in self.data.values() if len(v)] or [np.zeros(0)])
        handles = []
        if len(allv):
            lo, hi = np.percentile(allv, [0.5, 99.5]) if len(allv) > 20 else (allv.min(), allv.max())
            pad = 0.05 * (hi - lo + 1e-9)
            lo, hi = lo - pad, hi + pad
            bins = np.linspace(lo, hi, 41)
            for k in KINDS:
                v = self.data.get(k)
                if v is None or not len(v):
                    continue
                col = tuple(c / 255 for c in KIND_COLOUR[k])
                lab = f"{KIND_GLYPH[k]} {KIND_LABEL[k]} (N {len(v)}, mean ν {v.mean():.2f})"
                h, e = np.histogram(v, bins=bins, density=True)
                handles.append(a.stairs(h, e, color=col, lw=1.6, label=lab))
                s = np.sort(v)
                b.step(s, np.arange(1, len(s) + 1) / len(s), where="post", color=col, lw=1.6)
            a.set_xlim(lo, hi)
            b.set_xlim(lo, hi)
        a.set_xlabel("ν = (value − mean) / σ", fontsize=9)
        a.set_ylabel("PDF", fontsize=9)
        b.set_xlabel("ν", fontsize=9)
        b.set_ylabel("CDF", fontsize=9)
        b.set_ylim(0, 1)
        for ax in (a, b):
            ax.grid(alpha=0.25)
            ax.tick_params(labelsize=8)
        for lg in self.fig.legends:
            lg.remove()
        if handles:
            self.fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=8,
                            frameon=False)
        self.canvas.draw_idle()


class CriticalMixin:
    # ---------------------------------------------------------------- the row
    def _build_critical(self, f):
        """The Critical points row of the overlay form 'f': the tick, a button per kind, the persistence cut, the
        box-extrema filter, the distributions; under it a grey line."""
        self.crit = QCheckBox("Critical points")
        tip_auto(self.crit, CRIT_TIP)
        self.crit.toggled.connect(self._crit_toggled)
        row = QHBoxLayout()
        self.crit_kind = {}
        for k in KINDS:
            b = QToolButton()
            b.setText(f"{KIND_GLYPH[k]} {KIND_LABEL[k]}")
            b.setCheckable(True)
            b.setChecked(True)
            r, g, bl = KIND_COLOUR[k]
            b.setStyleSheet(f"QToolButton:checked {{ color: rgb({r},{g},{bl}); font-weight: bold }}")
            b.setToolTip(f"Draw the {KIND_LABEL[k]}")
            b.toggled.connect(self._crit_filters_changed)
            row.addWidget(b)
            self.crit_kind[k] = b
        row.addStretch(1)
        f.addRow(self.crit, row)
        row = QHBoxLayout()
        row.addWidget(QLabel("persistence ≥"))
        self.crit_persist = QDoubleSpinBox()
        self.crit_persist.setRange(0.0, 20.0)
        self.crit_persist.setDecimals(2)
        self.crit_persist.setSingleStep(0.1)
        self.crit_persist.setSuffix(" σ")
        self.crit_persist.setSpecialValueText("any")
        self.crit_persist.setKeyboardTracking(False)
        tip_auto(self.crit_persist, PERSIST_TIP)
        self.crit_persist.valueChanged.connect(self._crit_filters_changed)
        row.addWidget(self.crit_persist)
        self.crit_box = QCheckBox("box extrema only")
        tip_auto(self.crit_box, BOX_TIP)
        self.crit_box.toggled.connect(self._crit_filters_changed)
        row.addWidget(self.crit_box)
        self.crit_dist = QPushButton("PDF / CDF…")
        self.crit_dist.setToolTip("The distributions of ν = (value − mean) / σ of the points drawn, per kind")
        self.crit_dist.clicked.connect(self._crit_show_dist)
        row.addWidget(self.crit_dist)
        row.addStretch(1)
        f.addRow("Keep", row)
        self.crit_note = QLabel("")
        self.crit_note.setWordWrap(True)
        self.crit_note.setStyleSheet("color: gray")
        f.addRow("", self.crit_note)
        f.setRowVisible(self.crit_note, False)
        self._crit_form = f
        self._crit_cache: dict = {}
        self._crit_proc = self._crit_key = None
        self._crit_dialog: CritDistDialog | None = None
        self._crit_enable()

    def _crit_enable(self):
        on = self.crit.isChecked()
        for w in (*self.crit_kind.values(), self.crit_persist, self.crit_box, self.crit_dist):
            w.setEnabled(on)

    # ---------------------------------------------------------------- what applies
    def crit_field(self) -> str | None:
        """The field lamina finds the critical points of for the map now (None: none for this field)."""
        req = getattr(self, "_req", None)
        return CRIT_FIELDS.get((req or {}).get("field")) if req else None

    def crit_applicable(self) -> str:
        """'' when critical points can be drawn over the map now, else why not."""
        o = self.current
        if o is None or self._req is None:
            return "no output shown"
        if _explore().lamina_bin() is None:
            return "they need lamina (make lamina)"
        if getattr(o, "dim", 3) != 3:
            return "they need a 3D output"
        if "density" not in getattr(o, "files", {}):
            return "this output has no density grid"
        fld = self.crit_field()
        if fld is None:
            return (f"the {self._req.get('field')} field has none worth drawing (they are drawn for the density, the "
                    f"velocity divergence, the dispersion, a scalar and the T-web's potential)")
        return ""

    def _crit_cache_key(self, o, fld: str):
        try:
            stamp = o.files["density"].path.stat().st_mtime_ns
        except (KeyError, OSError):
            stamp = None
        return str(o.root), o.n, stamp, fld, round(float(self._void_sigma_now), 6)

    # ---------------------------------------------------------------- the helper
    def _crit_toggled(self, on: bool):
        self._crit_enable()
        if on:
            for key in [k for k, v in self._crit_cache.items() if "error" in v]:
                del self._crit_cache[key]
        self._crit_sync()
        self._crit_redraw()

    def _crit_sync(self):
        """Ask for the map's critical points when ticked and not known or being found."""
        if not self.crit.isChecked() or self.crit_applicable() or getattr(self, "_grid_shown", False):
            self._crit_note()
            return
        o, fld = self.current, self.crit_field()
        key = self._crit_cache_key(o, fld)
        if key in self._crit_cache or (self._crit_proc is not None and self._crit_key == key):
            self._crit_note()
            return
        self._crit_stop()
        n = int(o.n or 0)
        if not self.heavy_ok("Find the critical points", f"Finding the critical points of {o.title} reads and smooths "
                             f"the whole grid; that", CRIT_BYTES_PER_CELL * float(n) ** 3 / 1e9):
            self._crit_cache[key] = {"error": "not started while a DTFE run is going (tick again to retry)"}
            self._crit_note()
            return
        args = ["critical", str(o.files["density"].path), "--field", fld]
        if key[-1] > 0:
            args += ["--smooth-mpc", repr(key[-1])]
        cache = _explore().VOID_CACHE_DIR or (config.CACHE_DIR / "lamina")
        args += ["--cache-dir", str(cache)]
        proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.remove("CLICOLOR_FORCE")
        proc.setProcessEnvironment(env)
        proc.finished.connect(lambda code, _s, k=key, pr=proc, out=o: self._crit_done(k, pr, code, out))
        proc.errorOccurred.connect(lambda err, k=key, pr=proc: self._crit_failed(k, pr, err))
        self._crit_proc, self._crit_key = proc, key
        proc.start(str(_explore().lamina_bin()), args)
        self._crit_note()

    def _crit_stop(self):
        p = self._crit_proc
        self._crit_proc = self._crit_key = None
        if p is not None:
            p.kill()
            p.waitForFinished(2000)
            p.deleteLater()

    def _crit_failed(self, key, proc, err):
        if err != QProcess.FailedToStart or proc is not self._crit_proc:
            return
        self._crit_proc = self._crit_key = None
        self._crit_cache[key] = {"error": f"could not start lamina: {proc.errorString()}"}
        proc.deleteLater()
        self._crit_redraw()

    def _crit_done(self, key, proc, code: int, o):
        if proc is not self._crit_proc:
            proc.deleteLater()
            return
        self._crit_proc = self._crit_key = None
        out = bytes(proc.readAllStandardOutput()).decode(errors="replace").strip().splitlines()
        err = bytes(proc.readAllStandardError()).decode(errors="replace").strip().splitlines()
        proc.deleteLater()
        try:
            if code != 0 or not out:
                raise ValueError(err[-1].removeprefix("lamina critical: ") if err else f"lamina exited with {code}")
            res = json.loads(out[-1])
            if o is not None and o.box is not None and not (
                    np.allclose(res["lo_mpc"], o.lo, rtol=0, atol=1e-6 * float(np.max(o.length)))
                    and abs(float(res["box_mpc"]) - float(o.length[0])) <= 1e-6 * float(o.length[0])):
                raise ValueError("the points' box is not the map's")
            for k in KINDS:
                p = res["points"][k]
                p["_pos"] = np.asarray(p["pos_mpc"], dtype=np.float64).reshape(-1, 3)
                p["_nu"] = np.asarray(p["nu"], dtype=np.float64)
                p["_eig"] = np.asarray(p["eig_mpc2"], dtype=np.float64).reshape(-1, 3)
                p["_pers"] = np.array([np.nan if v is None else v for v in p["persistence"]], dtype=np.float64)
                p["_box"] = np.asarray(p["box_extremum"], dtype=bool)
            self._crit_cache[key] = res
            self.status.emit(f"critical points of {FIELD_TEXT.get(res['field'], res['field'])}: "
                             + ", ".join(f"{res['points'][k]['count']} {KIND_LABEL[k]}" for k in KINDS)
                             + f" (σ {res['sigma_mpc']:.3g} Mpc)")
        except (ValueError, KeyError, TypeError) as e:
            self._crit_cache[key] = {"error": str(e)}
        self._crit_redraw()

    # ---------------------------------------------------------------- what is drawn
    def crit_result(self) -> dict | None:
        """The critical points of the map's output and field now (lamina critical's JSON), or None."""
        if not self.crit.isChecked() or self.crit_applicable() or getattr(self, "_grid_shown", False):
            return None
        res = self._crit_cache.get(self._crit_cache_key(self.current, self.crit_field()))
        return None if not res or "error" in res else res

    def crit_rows(self, res: dict, kind: str) -> np.ndarray:
        """The rows of a kind the filters keep (all kinds' buttons aside)."""
        p = res["points"][kind]
        keep = np.ones(len(p["_nu"]), dtype=bool)
        cut = self.crit_persist.value()
        if cut > 0:
            with np.errstate(invalid="ignore"):
                keep &= p["_pers"] >= cut          # NaN (a saddle paired with a saddle) is not kept
        if self.crit_box.isChecked() and kind in ("minima", "maxima"):
            keep &= p["_box"]
        return np.nonzero(keep)[0]

    def _crit_overlay(self) -> dict | None:
        """The canvas' critical points: {'points': [(x, y, kind index, own, row)]} in image pixels, or None."""
        res = self.crit_result()
        g = self._geometry() if res is not None else None
        if g is None:
            return None
        axis, _index, rest, lo, hi, n0, n1 = g
        pos = self._slice_position()
        if pos is None:
            return None
        o = self.current
        half = 0.5 * float(o.length[axis]) / float(o.n)
        reach_mpc = float(res["sigma_mpc"])
        pts = []
        for t, k in enumerate(KINDS):
            if not self.crit_kind[k].isChecked():
                continue
            rows = self.crit_rows(res, k)
            if not len(rows):
                continue
            c = res["points"][k]["_pos"][rows]
            for x, y, j, own in G.void_marks(c, np.full(len(rows), reach_mpc), float(res["box_mpc"]), axis, pos, rest,
                                             lo, hi, n0, n1, half, bool(res.get("periodic", True))):
                pts.append((x, y, t, own, int(rows[j])))
        return {"points": pts}

    def _crit_redraw(self):
        unit = " ln(1+δ)" if persist_unit(self.crit_result()) != "σ" else " σ"
        if self.crit_persist.suffix() != unit:        # the density's cut is in ln(1 + δ), the other fields' in σ
            self.crit_persist.setSuffix(unit)
        self._crit_note()
        c = getattr(self.view, "canvas", None)
        if c is None:
            return
        c.crit = None if getattr(self, "_grid_shown", False) else self._crit_overlay()
        c._redraw()
        self._crit_dist_refresh()

    def _crit_filters_changed(self, *_):
        self._crit_redraw()

    def _crit_note(self):
        """The grey line under the row: why none, a search running, or what is drawn."""
        text = ""
        if self.crit.isChecked():
            why = self.crit_applicable()
            if why:
                text = f"no critical points: {why}"
            elif self._crit_proc is not None and self._crit_key == self._crit_cache_key(self.current, self.crit_field()):
                text = f"finding the critical points of {FIELD_TEXT.get(self.crit_field())} (a kept result takes a second)"
            else:
                res = self._crit_cache.get(self._crit_cache_key(self.current, self.crit_field()))
                if res and "error" in res:
                    text = f"no critical points: {res['error']}"
                elif res:
                    shown = [f"{len(self.crit_rows(res, k))} {KIND_LABEL[k]}" for k in KINDS
                             if self.crit_kind[k].isChecked()]
                    text = (f"of {FIELD_TEXT.get(res['field'], res['field'])} smoothed at σ {res['sigma_mpc']:.3g} Mpc: "
                            + ", ".join(shown) + f" in the box; Euler sum {res['euler']}")
        self.crit_note.setText(text)
        self._crit_form.setRowVisible(self.crit_note, bool(text))

    def crit_pick(self, r: int, c: int) -> str:
        """A line naming the critical point under image pixel (r, c), or ''."""
        cv = self.view.canvas
        items = (cv.crit or {}).get("points") if getattr(cv, "crit", None) else None
        res = self.crit_result()
        if not items or res is None or cv._img is None:
            return ""
        reach = max(3.0, 0.012 * max(cv._img.width(), cv._img.height()))
        best, bd = None, reach
        for x, y, t, own, row in items:
            d = float(np.hypot(x - (c + 0.5), y - (r + 0.5)))
            if d <= bd:
                best, bd = (t, row), d
        if best is None:
            return ""
        k = KINDS[best[0]]
        p = res["points"][k]
        row = best[1]
        e = p["_eig"][row]
        pers = p["_pers"][row]
        ptext = "" if not np.isfinite(pers) else f", persistence {pers:.2f}{persist_unit(res)}"
        box = " (box extremum)" if k in ("minima", "maxima") and p["_box"][row] else ""
        return (f"{KIND_NAME[k]}{box}: ν {p['_nu'][row]:.2f}{ptext}, λ ({e[0]:.3g}, {e[1]:.3g}, {e[2]:.3g}) Mpc⁻²")

    # ---------------------------------------------------------------- distributions
    def _crit_show_dist(self):
        if self._crit_dialog is None:
            self._crit_dialog = CritDistDialog(self)
        self._crit_dist_refresh(force=True)
        self._crit_dialog.show()
        self._crit_dialog.raise_()

    def _crit_dist_refresh(self, force: bool = False):
        d = self._crit_dialog
        if d is None or (not force and not d.isVisible()):
            return
        res = self.crit_result()
        if res is None:
            d.show_data("No critical points for the map now (tick Critical points; the field must have them).", {})
            return
        nus = {k: res["points"][k]["_nu"][self.crit_rows(res, k)] for k in KINDS if self.crit_kind[k].isChecked()}
        o = self.current
        cut = self.crit_persist.value()
        filt = (f", persistence ≥ {cut:g}{persist_unit(res)}" if cut > 0 else "") + (", box extrema only" if self.crit_box.isChecked()
                                                                    else "")
        d.show_data(f"{o.title}: {FIELD_TEXT.get(res['field'], res['field'])} at σ {res['sigma_mpc']:.3g} Mpc, the "
                    f"whole box{filt}", nus)


def _explore():
    import explore
    return explore


def draw_crit(canvas, p, t):
    """The canvas' critical points (CriticalMixin._crit_overlay) in painter p over the image rectangle t: a marker per
    kind, in its colour over a dark edge, large and thick on the slice's own layer."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPainter, QPen, QPolygonF
    s = t.width() / canvas._img.width()
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setClipRect(canvas._clip(t))
    p.setBrush(Qt.NoBrush)
    dark = QColor(0, 0, 0, 170)
    for x, y, kind, own, _row in canvas.crit.get("points") or ():
        cx, cy = t.left() + x * s, t.top() + y * s
        r = 5.0 if own else 3.2
        col = QColor(*KIND_COLOUR[KINDS[kind]])
        for pen in (QPen(dark, 3.2 if own else 2.4), QPen(col, 1.8 if own else 1.0)):
            p.setPen(pen)
            if kind == 0:                                   # minimum: a circle
                p.drawEllipse(QPointF(cx, cy), r, r)
            elif kind == 3:                                 # maximum: a plus
                p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
                p.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r))
            elif kind == 1:                                 # 1-saddle: a cross
                q = 0.8 * r
                p.drawLine(QPointF(cx - q, cy - q), QPointF(cx + q, cy + q))
                p.drawLine(QPointF(cx - q, cy + q), QPointF(cx + q, cy - q))
            else:                                           # 2-saddle: a triangle
                p.drawPolygon(QPolygonF([QPointF(cx, cy - r), QPointF(cx + 0.87 * r, cy + 0.5 * r),
                                         QPointF(cx - 0.87 * r, cy + 0.5 * r)]))
    p.restore()
