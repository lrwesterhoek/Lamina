"""The Explore tab's drawing widgets (explore.py re-exports them): ImageCanvas, the map -- an RGB array scaled to fit,
with its axes, scale bar, contour lines, vector arrows, flow lines, void outlines and the figure grid's panel labels,
reporting the image pixel under the mouse, clicks and dragged rectangles."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QByteArray, QDataStream, QIODevice, QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget

import contours as C
import grids as G


def segments_path(segs) -> QPainterPath:
    """One QPainterPath of line pieces ((k, 2, 2) arrays, or a list of them): a move to each piece's first end and a
    line to its second."""
    parts = segs if isinstance(segs, (list, tuple)) else [segs]
    arrs = [np.asarray(s, dtype=np.float64).reshape(-1, 2, 2) for s in parts]
    pts = np.concatenate([a.reshape(-1, 2) for a in arrs]) if arrs else np.zeros((0, 2))
    path = QPainterPath()
    n = int(pts.shape[0])
    if n == 0:
        return path
    rec = np.zeros(n, dtype=[("t", ">i4"), ("x", ">f8"), ("y", ">f8")])
    rec["t"][1::2] = 1                              # QPainterPath.MoveToElement = 0, LineToElement = 1
    rec["x"], rec["y"] = pts[:, 0], pts[:, 1]
    raw = QByteArray(np.array([n], ">i4").tobytes() + rec.tobytes() + np.array([n - 2, 0], ">i4").tobytes())
    stream = QDataStream(raw, QIODevice.ReadOnly)   # 'raw' stays referenced while the stream reads it
    stream >> path
    if path.elementCount() != n:
        path = QPainterPath()
        for (x0, y0), (x1, y1) in pts.reshape(-1, 2, 2).tolist():
            path.moveTo(x0, y0)
            path.lineTo(x1, y1)
    return path


def contour_paths(per_level, colours) -> list:
    """The canvas's contour groups: [(QColor, QPainterPath)], one path per line colour (contours.colours: black or
    white) holding every level of that colour, from 'per_level' (one (k, 2, 2) array of image pixels per level).
    Built on the slice worker's thread with the slice; the canvas only strokes them."""
    groups: dict = {}
    for segs, rgba in zip(per_level, colours):
        if np.size(segs):
            groups.setdefault(tuple(int(round(255 * c)) for c in rgba[:3]), []).append(segs)
    return [(QColor(*rgb), segments_path(segs)) for rgb, segs in groups.items()]


def stroke_layer(paths, size: tuple) -> QImage:
    """The contour lines' layer: contour_paths' 'paths' (image pixels) stroked opaque and antialiased on a transparent
    picture of 'size' = (width, height, device pixel ratio, image width, image height[, (x0, y0, w, h)]) -- the layer
    ImageCanvas lays over its map (ImageCanvas.layer_size); the sixth entry, when the canvas shows only a part of the
    image (its view zoom), is that part in image pixels: the layer then covers it alone."""
    w, h, dpr, iw, ih = size[:5]
    x0, y0, sw, sh = size[5] if len(size) > 5 and size[5] is not None else (0.0, 0.0, float(iw), float(ih))
    layer = QImage(int(w), int(h), QImage.Format_ARGB32_Premultiplied)
    layer.fill(Qt.transparent)
    q = QPainter(layer)
    q.setRenderHint(QPainter.Antialiasing, True)
    sx, sy = w / float(sw), h / float(sh)               # image pixels -> the layer's pixels
    shifts = ((0, 0),) if dpr < 1.5 else ((0, 0), (1, 0), (0, 1))
    for colour, path in paths:
        pen = QPen(colour, 1.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        pen.setCosmetic(True)                           # one layer pixel wide, whatever the scale
        for dx, dy in shifts:
            q.resetTransform()
            q.translate(dx, dy)
            q.scale(sx, sy)
            q.translate(-x0, -y0)
            q.strokePath(path, pen)
    q.end()
    layer.setDevicePixelRatio(dpr)
    return layer


class ImageCanvas(QLabel):
    """Shows an RGB array scaled to fit (aspect kept); reports the image pixel under the mouse."""
    hovered = Signal(int, int)       # image row, column (-1, -1 when outside)
    clicked = Signal(int, int)       # a press and release without a drag
    dragged = Signal(int, int, int, int)   # a rectangle dragged out: image rows/cols of two corners
    view_changed = Signal()          # the view zoom changed (zoom_view, a wheel or pinch, a pan, back, reset)

    MIN_VIEW_PX = 4.0                # the view zoom shows at least this many image pixels across

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(240, 240)
        self._img: QImage | None = None
        self._buf = None
        self._press = None                   # where the left button went down (view coordinates)
        self._drag: QRectF | None = None     # the rectangle being dragged out (view coordinates)
        self.marker: tuple[int, int] | None = None
        self.arrows: dict | None = None     # grids.OutputSet.arrow_field(), drawn over the map
        # the flow lines (explore_flow): {'paths': [(alpha, QPainterPath)], 'heads': [(fx, fy, dfx, dfy, flen)],
        # 'dots': (k, 2) or None}, all in FRACTIONS of the image (x from its left, y from its top; a line's length
        # in image widths), whatever its pixels
        self.flow: dict | None = None
        # the void outlines in image pixels (grids.void_overlay): circles [(x, y, rx, ry, k)] -- spheres of R_v -- or
        # the ellipsoids' sections [(x, y, rx, ry, angle, k)], turned by 'angle' degrees (QPainter's sense)
        self.circles: list | None = None
        self.dashed: list | None = None     # the same for the R_eff outlines, drawn dashed
        # the figure grid: per circle (circles, then dashed) the tile (x0, y0, w, h) in image pixels it is clipped to
        self.circle_clips: list | None = None
        # the voids drawn as their ellipsoids: each centre's mark [(x, y, k, own)] in image pixels (filled on the
        # centre's own layer); for the figure grid each one's tile to clip to
        self.marks: list | None = None
        self.mark_clips: list | None = None
        # the shown field's own extrema (lamina voids' catalogue, explore_voids.FIELD_EXTREMA): {'points': [(x, y, k,
        # own)] its maxima within the smoothing of the slice (filled on their own layer), 'regions': [(x, y, rx, ry,
        # k)] where its single-stream regions' spheres cut the slice}, in image pixels
        self.extrema: dict | None = None
        # the map's critical points (explore_critical): {'points': [(x, y, kind index, own, row)]}
        self.crit: dict | None = None
        self.labels: list | None = None     # [(x, y, text)] in image pixels: the figure grid's panel labels
        # the figure grid's nested zoom (explore_grid.grid_zoom_links): {'rects': [(x0, y0, x1, y1)], 'lines':
        # [(xa, ya, xb, yb)], 'tiles': [(x0, y0, w, h)]} in image pixels -- the squares, the lines from each to the panel
        # that shows it, and the panels a square can be dragged on: a drag there stays inside the panel it started on
        # and is a square
        self.links: dict | None = None
        # contour_paths(): [(QColor, QPainterPath in image pixels)], the contour lines under the arrows and outlines
        self.contours: list | None = None
        self._contour_layer = None          # (key, contours, QImage): the lines stroked at this size, kept while held
        # (size, paths, QImage): 'paths' (the very list set as 'contours') stroked by the slice worker at the size it
        # expected (stroke_layer), or None; taken only while it is of the lines shown and of the map's size now
        self.contour_layer: tuple | None = None
        # {"x": (lo, hi, name), "y": (lo, hi, name), "unit": "Mpc"|"cells"}: the axes drawn around the image
        # (x increasing to the right, y UPWARD) and the scale bar; None for the figure grid's tiles
        self.axes: dict | None = None
        # the view zoom: the part of the image shown, as fractions of it (x0, y0, x1, y1; y downward), None = all of
        # it. Only the picture is magnified: no new evaluation, the image's pixels (hover, clicks, drags, overlays)
        # stay what they are. Kept as fractions across a new image of the same region (another slice, field or
        # redshift); the earlier views for Back
        self.view: tuple[float, float, float, float] | None = None
        self._view_back: list = []
        self._pan = None                     # a middle-button pan: (where it started, the view then)
        self._vis: QRectF | None = None      # where the visible part is drawn (the overlays are clipped to it)
        self.setText("Choose an output on the left.")
        self.setStyleSheet("color: gray")

    def set_rgb(self, rgb: np.ndarray | None):
        if rgb is None:
            self._img, self._buf, self.axes = None, None, None
            self.setPixmap(QPixmap())
            return
        self._buf = rgb                    # keep the bytes alive for the QImage
        h, w, _ = rgb.shape
        self._img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self._redraw()

    def _axes_font(self):
        f = self.font()
        f.setPointSizeF(9.0)
        return f

    def _shown_axes(self) -> dict | None:
        """The axes of the part shown: 'axes' narrowed to the view zoom (y upward, the view's fractions downward)."""
        a = self.axes
        if not a or self.view is None:
            return a
        fx0, fy0, fx1, fy1 = self.view
        (x0, x1, xn), (y0, y1, yn) = a["x"], a["y"]
        return dict(a, x=(x0 + fx0 * (x1 - x0), x0 + fx1 * (x1 - x0), xn),
                    y=(y1 - fy1 * (y1 - y0), y1 - fy0 * (y1 - y0), yn))

    def _margins(self) -> tuple[float, float, float, float]:
        """(left, top, right, bottom) kept free around the image for the axes: the tick labels (as wide as
        the widest one) and the axis names."""
        a = self._shown_axes()
        if not a:
            return 0.0, 0.0, 0.0, 0.0
        fm = QFontMetrics(self._axes_font())
        whole = a["unit"] == "cells"
        yt, xt = G.nice_ticks(*a["y"][:2], integer=whole), G.nice_ticks(*a["x"][:2], integer=whole)
        yw = max((fm.horizontalAdvance(G.tick_text(v, yt)) for v in yt), default=0)
        xw = max((fm.horizontalAdvance(G.tick_text(v, xt)) for v in xt), default=0)
        h = fm.height()
        return yw + h + 12.0, h / 2 + 2.0, xw / 2 + 4.0, 2 * h + 10.0

    def _src(self) -> QRectF | None:
        """The part of the image shown, in image pixels: all of it, or the view zoom's part."""
        if self._img is None:
            return None
        w, h = self._img.width(), self._img.height()
        if self.view is None:
            return QRectF(0.0, 0.0, w, h)
        fx0, fy0, fx1, fy1 = self.view
        return QRectF(fx0 * w, fy0 * h, (fx1 - fx0) * w, (fy1 - fy0) * h)

    def _full(self, t: QRectF) -> QRectF:
        """Where the WHOLE image would lie for the part shown to fill 't' (the overlays and the pixel under the mouse
        go through it; with no view zoom it is 't')."""
        src = self._src()
        s = t.width() / src.width()
        return QRectF(t.left() - src.left() * s, t.top() - src.top() * s, self._img.width() * s,
                      self._img.height() * s)

    def _clip(self, r: QRectF) -> QRectF:
        """A clip rectangle of an overlay, inside the part of the image shown."""
        return r.intersected(self._vis) if self._vis is not None else r

    def _target(self) -> QRectF | None:
        """Where the image (or the view zoom's part of it) is drawn: scaled to fit (aspect kept) inside the margins
        the axes need."""
        src = self._src()
        if src is None:
            return None
        w, h = src.width(), src.height()
        left, top, right, bottom = self._margins()
        W, H = self.width() - left - right, self.height() - top - bottom
        if W < 40 or H < 40:                        # too small for axes: the whole widget
            left = top = 0.0
            W, H = self.width(), self.height()
        s = min(W / w, H / h)
        return QRectF(left + (W - w * s) / 2, top + (H - h * s) / 2, w * s, h * s)

    def _redraw(self):
        t = self._target()
        if t is None:
            return
        dpr = self.devicePixelRatioF()          # the axes' text at the screen's resolution (Retina: 2x)
        pm = QPixmap(self.size() * dpr)
        pm.setDevicePixelRatio(dpr)
        pm.fill(QColor(0, 0, 0, 0))
        p = QPainter(pm)
        src = self._src()
        # smooth when shrinking a big slice; crisp cells when a small grid (or a view zoom) is blown up
        p.setRenderHint(QPainter.SmoothPixmapTransform, src.width() > t.width())
        p.drawImage(t, self._img, src)
        # the overlays in image pixels: drawn through where the whole image would lie (the view zoom's part fills
        # 't'), clipped to 't'
        full = self._full(t)
        self._vis = t if self.view is not None else None
        p.save()
        if self._vis is not None:
            p.setClipRect(t)
        if self.contours:
            self._draw_contours(p, t, dpr)
        if self.arrows is not None:
            self._draw_arrows(p, full)
        if self.flow is not None:
            self._draw_flow(p, full)
        if self.circles or self.dashed:
            self._draw_circles(p, full)
        if self.marks:
            self._draw_marks(p, full)
        if self.extrema:
            self._draw_extrema(p, full)
        if self.crit:
            from explore_critical import draw_crit
            draw_crit(self, p, full)
        if self.links:
            self._draw_links(p, full)
        if self.labels:
            self._draw_labels(p, full)
        p.restore()
        if self.axes:
            self._draw_axes(p, t)
        p.end()
        self.setPixmap(pm)          # (the marker and a rectangle being dragged: paintEvent, over this picture)

    def paintEvent(self, e):
        """The picture (_redraw's), then what moves with the mouse over it: the clicked point's marker and the
        rectangle being dragged out -- drawn here so a drag repaints only them, not the whole map."""
        super().paintEvent(e)
        if self._img is None or (self.marker is None and self._drag is None):
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if self.marker is not None:
            t = self._target()
            if t is not None:
                full = self._full(t)
                r, c = self.marker
                s = full.width() / self._img.width()
                x, y = full.left() + (c + 0.5) * s, full.top() + (r + 0.5) * s
                if t.adjusted(-1, -1, 1, 1).contains(QPointF(x, y)):
                    p.setPen(QPen(QColor("white"), 2))
                    p.drawEllipse(QPointF(x, y), 7, 7)
                    p.setPen(QPen(QColor("black"), 1))
                    p.drawEllipse(QPointF(x, y), 9, 9)
        if self._drag is not None:
            p.setRenderHint(QPainter.Antialiasing, False)
            p.setPen(QPen(QColor(0, 0, 0, 180), 3))
            p.drawRect(self._drag)
            p.setPen(QPen(QColor("white"), 1.2))
            p.drawRect(self._drag)
        p.end()

    def layer_size(self, t: QRectF | None = None, dpr: float | None = None) -> tuple | None:
        """The contour layer's size for the map shown now (stroke_layer's 'size': its pixels, the device pixel ratio
        and the image's size), None without a map: the slice worker strokes the next slice's lines at it."""
        t = self._target() if t is None else t
        if t is None:
            return None
        dpr = self.devicePixelRatioF() if dpr is None else dpr
        size = (max(1, math.ceil(t.width() * dpr)), max(1, math.ceil(t.height() * dpr)), float(dpr),
                self._img.width(), self._img.height())
        if self.view is None:
            return size
        src = self._src()                       # the view zoom: a layer of the part shown, at the screen's pixels
        return size + ((round(src.left(), 4), round(src.top(), 4), round(src.width(), 4), round(src.height(), 4)),)

    def _draw_contours(self, p: QPainter, t: QRectF, dpr: float):
        """The contour lines: their layer (stroke_layer) laid over the map at contours.ALPHA -- stroked opaque, as a
        translucent pen would darken every point where two pieces of a line meet."""
        key = (round(t.left(), 3), round(t.top(), 3), round(t.width(), 3), round(t.height(), 3), dpr,
               self._img.width(), self._img.height(), self.view)
        held = self._contour_layer
        if held is None or held[0] != key or held[1] is not self.contours:
            size = self.layer_size(t, dpr)
            ready = self.contour_layer
            fits = ready is not None and ready[0] == size and ready[1] is self.contours
            layer = ready[2] if fits else stroke_layer(self.contours, size)
            self._contour_layer = (key, self.contours, layer)
        p.save()
        p.setOpacity(C.ALPHA)
        p.drawImage(t, self._contour_layer[2])
        p.restore()

    def _draw_links(self, p: QPainter, t: QRectF):
        """The nested zoom's squares and lines: black, on a white edge that keeps them seen over a dark map."""
        s = t.width() / self._img.width()
        p.setRenderHint(QPainter.Antialiasing, True)
        rects = [QRectF(t.left() + x0 * s, t.top() + y0 * s, (x1 - x0) * s, (y1 - y0) * s)
                 for x0, y0, x1, y1 in self.links.get("rects", [])]
        lines = [(QPointF(t.left() + xa * s, t.top() + ya * s), QPointF(t.left() + xb * s, t.top() + yb * s))
                 for xa, ya, xb, yb in self.links.get("lines", [])]
        p.setBrush(Qt.NoBrush)
        for pen in (QPen(QColor(255, 255, 255, 215), 3.4), QPen(QColor("black"), 1.5)):
            p.setPen(pen)
            for r in rects:
                p.drawRect(r)
            for a, b in lines:
                p.drawLine(a, b)

    def _drag_rect(self, pos) -> QRectF | None:
        """The rectangle dragged out from the press to 'pos' (view coordinates), inside the picture; on the nested
        zoom's panels a square inside the panel the drag started on (None when it started on none of them)."""
        t = self._target()
        if t is None:
            return None
        tiles = (self.links or {}).get("tiles")
        if not tiles:
            return QRectF(self._press, pos).normalized().intersected(t)
        full = self._full(t)
        s = full.width() / self._img.width()
        box = next((b for b in (QRectF(full.left() + x * s, full.top() + y * s, w * s, h * s) for x, y, w, h in tiles)
                    if b.contains(self._press)), None)
        if box is None:
            return None
        box = box.intersected(t)
        dx, dy = pos.x() - self._press.x(), pos.y() - self._press.y()
        room_x = box.right() - self._press.x() if dx >= 0 else self._press.x() - box.left()
        room_y = box.bottom() - self._press.y() if dy >= 0 else self._press.y() - box.top()
        side = max(0.0, min(max(abs(dx), abs(dy)), room_x, room_y))
        end = QPointF(self._press.x() + (side if dx >= 0 else -side), self._press.y() + (side if dy >= 0 else -side))
        return QRectF(self._press, end).normalized()

    def _draw_labels(self, p: QPainter, t: QRectF):
        """White text on a translucent box at image positions (the grid's 'z = 1.50' per panel)."""
        s = t.width() / self._img.width()
        p.setRenderHint(QPainter.Antialiasing, True)
        f = p.font()
        f.setPointSizeF(10.0)
        p.setFont(f)
        fm = QFontMetrics(f)
        for x, y, text in self.labels:
            lines = text.split("\n")
            w_ = max(fm.horizontalAdvance(ln) for ln in lines) + 8
            h_ = fm.height() * len(lines) + 4
            box = QRectF(t.left() + x * s, t.top() + y * s, w_, h_)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 135))
            p.drawRoundedRect(box, 3, 3)
            p.setPen(QPen(QColor("white")))
            p.drawText(box.adjusted(4, 2, 0, 0), Qt.AlignLeft | Qt.AlignTop, text)

    def _draw_axes(self, p: QPainter, t: QRectF):
        """The axes around the image (ticks at round values, labels that would collide dropped, the axis
        names) and a scale bar of a round length in its lower-left corner."""
        a = self._shown_axes()
        (x0, x1, xn), (y0, y1, yn), unit = a["x"], a["y"], a["unit"]
        if not (x1 > x0 and y1 > y0):
            return
        f = self._axes_font()
        p.setFont(f)
        fm = QFontMetrics(f)
        h = fm.height()
        p.setRenderHint(QPainter.Antialiasing, False)
        p.setPen(QPen(self.palette().windowText().color(), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(t)
        whole = unit == "cells"                 # whole cells: no tick between two
        xt, last = G.nice_ticks(x0, x1, integer=whole), -1e9
        for v in xt:
            x = t.left() + (v - x0) / (x1 - x0) * t.width()
            p.drawLine(QPointF(x, t.bottom()), QPointF(x, t.bottom() + 4))
            text = G.tick_text(v, xt)
            w_ = fm.horizontalAdvance(text)
            if x - w_ / 2 >= last + 6:
                p.drawText(QRectF(x - w_ / 2 - 1, t.bottom() + 5, w_ + 2, h), Qt.AlignCenter, text)
                last = x + w_ / 2
        yt, last = G.nice_ticks(y0, y1, integer=whole), 1e9
        yw = max((fm.horizontalAdvance(G.tick_text(v, yt)) for v in yt), default=0)
        for v in yt:
            y = t.bottom() - (v - y0) / (y1 - y0) * t.height()
            p.drawLine(QPointF(t.left() - 4, y), QPointF(t.left(), y))
            if y + h / 2 <= last - 2:
                p.drawText(QRectF(0, y - h / 2, t.left() - 6, h), Qt.AlignRight | Qt.AlignVCenter, G.tick_text(v, yt))
                last = y - h / 2
        p.drawText(QRectF(t.left(), t.bottom() + 6 + h, t.width(), h), Qt.AlignHCenter | Qt.AlignTop, f"{xn} [{unit}]")
        p.save()
        p.translate(max(2.0, t.left() - 10 - yw - h), t.center().y())      # just left of the tick labels
        p.rotate(-90)
        p.drawText(QRectF(-t.height() / 2, 0, t.height(), h), Qt.AlignCenter, f"{yn} [{unit}]")
        p.restore()
        length = G.nice_length(x1 - x0)
        px = length / (x1 - x0) * t.width()
        if t.width() >= 120 and px >= 8:
            label = f"{length:g} {unit}"
            bx, by = t.left() + 10, t.bottom() - 10
            wide = max(px, fm.horizontalAdvance(label))
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 135))
            p.drawRoundedRect(QRectF(bx - 4, by - h - 7, wide + 8, h + 11), 3, 3)
            p.setPen(QPen(QColor("white"), 3, Qt.SolidLine, Qt.FlatCap))
            p.drawLine(QPointF(bx, by), QPointF(bx + px, by))
            p.setPen(QPen(QColor("white")))
            p.drawText(QRectF(bx, by - h - 4, wide, h), Qt.AlignLeft | Qt.AlignBottom, label)

    def _draw_arrows(self, p: QPainter, t: QRectF):
        """The vector field: one arrow per block, the longest 0.9 block long, in white over a
        dark outline so it reads on any colour map."""
        a = self.arrows
        s = t.width() / self._img.width()
        length = 0.9 * a["spacing"] * s
        lines = []
        for x, y, dx, dy in zip(a["x"], a["y"], a["dx"], a["dy"]):
            ex, ey = dx * length, dy * length
            n = (ex * ex + ey * ey) ** 0.5
            if n < 0.5:
                continue
            x0, y0 = t.left() + x * s - ex / 2, t.top() + y * s - ey / 2     # centred on the block
            x1, y1 = x0 + ex, y0 + ey
            head = min(0.35 * n, 6.0)
            ux, uy = ex / n, ey / n
            lines += [QLineF(x0, y0, x1, y1),
                      QLineF(x1, y1, x1 - head * (0.87 * ux - 0.5 * uy), y1 - head * (0.87 * uy + 0.5 * ux)),
                      QLineF(x1, y1, x1 - head * (0.87 * ux + 0.5 * uy), y1 - head * (0.87 * uy - 0.5 * ux))]
        if not lines:
            return
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(QColor(0, 0, 0, 170), 2.6, Qt.SolidLine, Qt.RoundCap))
        p.drawLines(lines)
        p.setPen(QPen(QColor("white"), 1.2, Qt.SolidLine, Qt.RoundCap))
        p.drawLines(lines)

    def _draw_flow(self, p: QPainter, t: QRectF):
        """The flow lines: each piece white over a dark edge at its own opacity (a path line fades in towards its
        later end, a streakline out towards its oldest matter), clipped to the map; arrowheads a fixed size on
        screen; a streakline's seed a dot."""
        fl = self.flow
        p.save()
        p.setClipRect(t, Qt.IntersectClip)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.translate(t.left(), t.top())
        p.scale(t.width(), t.height())               # the paths are in fractions of the image
        for alpha, path in fl.get("paths") or ():
            dark = QPen(QColor(0, 0, 0, int(round(150 * alpha))), 2.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            dark.setCosmetic(True)
            p.strokePath(path, dark)
            white = QPen(QColor(255, 255, 255, int(round(255 * alpha))), 1.1, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            white.setCosmetic(True)
            p.strokePath(path, white)
        p.restore()
        p.save()
        p.setClipRect(t, Qt.IntersectClip)
        p.setRenderHint(QPainter.Antialiasing, True)
        heads = []
        for fx, fy, dx, dy, flen in fl.get("heads") or ():
            ex, ey = dx * t.width(), dy * t.height()
            n = math.hypot(ex, ey)
            if n <= 0:
                continue
            ux, uy = ex / n, ey / n
            x1, y1 = t.left() + fx * t.width(), t.top() + fy * t.height()
            head = min(6.0, 0.4 * flen * t.width())       # a short line's head no bigger than the line
            heads += [QLineF(x1, y1, x1 - head * (0.87 * ux - 0.5 * uy), y1 - head * (0.87 * uy + 0.5 * ux)),
                      QLineF(x1, y1, x1 - head * (0.87 * ux + 0.5 * uy), y1 - head * (0.87 * uy - 0.5 * ux))]
        if heads:
            p.setPen(QPen(QColor(0, 0, 0, 170), 2.6, Qt.SolidLine, Qt.RoundCap))
            p.drawLines(heads)
            p.setPen(QPen(QColor("white"), 1.2, Qt.SolidLine, Qt.RoundCap))
            p.drawLines(heads)
        dots = fl.get("dots")
        if dots is not None and len(dots):
            p.setPen(QPen(QColor(0, 0, 0, 170), 0.8))
            p.setBrush(QColor("white"))
            for fx, fy in np.asarray(dots, dtype=np.float64).tolist():
                p.drawEllipse(QPointF(t.left() + fx * t.width(), t.top() + fy * t.height()), 2.2, 2.2)
        p.restore()

    def _draw_circles(self, p: QPainter, t: QRectF):
        """The void outlines: white over a dark outline (as the arrows), clipped to the map -- or, for the figure
        grid, each to its own tile (circle_clips); the R_eff ones (dashed) dashed."""
        s = t.width() / self._img.width()
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setBrush(Qt.NoBrush)
        solid, dashed = list(self.circles or []), list(self.dashed or [])
        clips = self.circle_clips if self.circle_clips and len(self.circle_clips) == len(solid) + len(dashed) else None
        for j, o in enumerate(solid + dashed):
            x, y, rx, ry = o[:4]
            if clips is not None:
                cx, cy, cw, ch = clips[j]
                p.setClipRect(self._clip(QRectF(t.left() + cx * s, t.top() + cy * s, cw * s, ch * s)))
            else:
                p.setClipRect(self._clip(t))
            style = Qt.DashLine if j >= len(solid) else Qt.SolidLine
            turned = len(o) > 5                     # an ellipsoid's section: turned by its angle
            if turned:
                p.save()
                p.translate(t.left() + x * s, t.top() + y * s)
                p.rotate(o[4])
            centre = QPointF(0.0, 0.0) if turned else QPointF(t.left() + x * s, t.top() + y * s)
            for pen in (QPen(QColor(0, 0, 0, 170), 2.6, style), QPen(QColor("white"), 1.2, style)):
                p.setPen(pen)
                p.drawEllipse(centre, rx * s, ry * s)
            if turned:
                p.restore()
        p.restore()

    def _draw_marks(self, p: QPainter, t: QRectF):
        """The voids' centres (the minima drawn as their ellipsoids' sections): a dot filled on the centre's own layer,
        a ring elsewhere, white over a dark edge, clipped to the map or each to its figure-grid tile."""
        s = t.width() / self._img.width()
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        marks = list(self.marks or [])
        mclips = self.mark_clips if self.mark_clips and len(self.mark_clips) == len(marks) else None
        for j, (x, y, _k, own) in enumerate(marks):
            c = mclips[j] if mclips else None
            p.setClipRect(self._clip(t if c is None else QRectF(t.left() + c[0] * s, t.top() + c[1] * s, c[2] * s,
                                                                c[3] * s)))
            c = QPointF(t.left() + x * s, t.top() + y * s)
            p.setPen(QPen(QColor(0, 0, 0, 170), 1.0))
            p.setBrush(QColor("white") if own else Qt.NoBrush)
            p.drawEllipse(c, 3.2, 3.2)
            if not own:
                p.setPen(QPen(QColor("white"), 1.4))
                p.drawEllipse(c, 2.4, 2.4)
        p.restore()

    def _draw_extrema(self, p: QPainter, t: QRectF):
        """The shown field's own extrema: its maxima as crosses (filled-in on their own layer, thin within the
        smoothing of it), its single-stream regions as dotted circles; amber over a dark edge, clipped to the map."""
        s = t.width() / self._img.width()
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setClipRect(self._clip(t))
        p.setBrush(Qt.NoBrush)
        amber = QColor(255, 196, 0)
        for x, y, rx, ry, _k in self.extrema.get("regions") or ():
            c = QPointF(t.left() + x * s, t.top() + y * s)
            for pen in (QPen(QColor(0, 0, 0, 170), 2.4, Qt.DotLine), QPen(amber, 1.2, Qt.DotLine)):
                p.setPen(pen)
                p.drawEllipse(c, rx * s, ry * s)
        for x, y, _k, own in self.extrema.get("points") or ():
            cx, cy, r = t.left() + x * s, t.top() + y * s, 4.5 if own else 3.0
            for pen in (QPen(QColor(0, 0, 0, 170), 3.0 if own else 2.4), QPen(amber, 1.6 if own else 1.0)):
                p.setPen(pen)
                p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
                p.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r))
        p.restore()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._redraw()

    # ---------------------------------------------------------------- the view zoom (the picture only)
    def is_view_zoomed(self) -> bool:
        return self.view is not None

    def _set_view(self, v, remember: bool = True):
        """The part shown (fractions x0, y0, x1, y1), clamped into the image and at least MIN_VIEW_PX image pixels
        across; one that covers the whole image is None. 'remember': the current one goes on the Back list."""
        if v is not None and self._img is not None:
            w, h = self._img.width(), self._img.height()
            x0, y0, x1, y1 = (float(a) for a in v)
            mw, mh = min(1.0, self.MIN_VIEW_PX / w), min(1.0, self.MIN_VIEW_PX / h)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            vw, vh = min(1.0, max(mw, x1 - x0)), min(1.0, max(mh, y1 - y0))
            x0 = min(max(0.0, cx - vw / 2), 1.0 - vw)
            y0 = min(max(0.0, cy - vh / 2), 1.0 - vh)
            v = (x0, y0, x0 + vw, y0 + vh)
            if vw >= 1.0 - 1e-9 and vh >= 1.0 - 1e-9:
                v = None
        if v == self.view:
            return
        if remember:
            self._view_back.append(self.view)
            del self._view_back[:-32]
        self.view = v
        self._contour_layer = None
        self._redraw()
        self.view_changed.emit()

    def zoom_view(self, r0: int, c0: int, r1: int, c1: int):
        """Show only the image pixels of rows r0..r1 and columns c0..c1 (inclusive, either order), magnified."""
        if self._img is None:
            return
        w, h = self._img.width(), self._img.height()
        r0, r1 = sorted((int(r0), int(r1)))
        c0, c1 = sorted((int(c0), int(c1)))
        self._set_view((c0 / w, r0 / h, (c1 + 1) / w, (r1 + 1) / h))

    def zoom_by(self, factor: float, pos=None):
        """Magnify by 'factor' (> 1 in, < 1 out) about the widget position 'pos' (the centre by default): the
        image point under it stays put."""
        t = self._target()
        if t is None or factor <= 0:
            return
        x0, y0, x1, y1 = self.view or (0.0, 0.0, 1.0, 1.0)
        pos = t.center() if pos is None else QPointF(pos)
        ax = x0 + (min(max(pos.x(), t.left()), t.right()) - t.left()) / t.width() * (x1 - x0)
        ay = y0 + (min(max(pos.y(), t.top()), t.bottom()) - t.top()) / t.height() * (y1 - y0)
        k = 1.0 / factor
        self._set_view((ax - (ax - x0) * k, ay - (ay - y0) * k, ax + (x1 - ax) * k, ay + (y1 - ay) * k),
                       remember=False)

    def pan_by(self, dx: float, dy: float):
        """Move the part shown by (dx, dy) widget pixels (the picture follows the hand)."""
        t = self._target()
        if t is None or self.view is None:
            return
        x0, y0, x1, y1 = self.view
        fx, fy = dx / t.width() * (x1 - x0), dy / t.height() * (y1 - y0)
        fx = min(max(fx, x1 - 1.0), x0)
        fy = min(max(fy, y1 - 1.0), y0)
        self._set_view((x0 - fx, y0 - fy, x1 - fx, y1 - fy), remember=False)

    def view_back(self) -> bool:
        """Back to the previous view zoom; False when there is none."""
        if not self._view_back:
            return False
        v = self._view_back.pop()
        self._set_view(v, remember=False)
        return True

    def reset_view(self, emit: bool = True):
        """The whole image again, the Back list emptied (a new region: another axis, a point or exact zoom)."""
        changed = self.view is not None or bool(self._view_back)
        self._view_back = []
        if self.view is not None:
            self.view = None
            self._contour_layer = None
            self._redraw()
        if changed and emit:
            self.view_changed.emit()

    def wheelEvent(self, e):
        """A mouse wheel (or a trackpad with the Command key) zooms about the pointer; a trackpad's two-finger
        scroll pans the zoomed picture."""
        if self._img is None:
            return super().wheelEvent(e)
        pixel = e.pixelDelta()
        trackpad = not pixel.isNull() and not (e.modifiers() & (Qt.ControlModifier | Qt.MetaModifier))
        if trackpad:
            if self.view is not None:
                self.pan_by(pixel.x(), pixel.y())
                e.accept()
            else:
                e.ignore()
            return
        steps = e.angleDelta().y() or e.angleDelta().x()
        if not steps:
            return e.ignore()
        self.zoom_by(1.0015 ** steps, e.position())
        e.accept()

    def event(self, e):
        """A trackpad pinch zooms about the fingers (macOS)."""
        from PySide6.QtCore import QEvent
        if e.type() == QEvent.NativeGesture and self._img is not None:
            if e.gestureType() == Qt.ZoomNativeGesture:
                self.zoom_by(1.0 + float(e.value()), e.position())
                return True
            if e.gestureType() == Qt.SmartZoomNativeGesture:      # a two-finger double tap: the whole image
                self.reset_view()
                return True
        return super().event(e)

    def _pixel(self, pos) -> tuple[int, int]:
        t = self._target()
        if t is None or not t.contains(pos):
            return -1, -1
        full = self._full(t)
        s = full.width() / self._img.width()
        r, c = int((pos.y() - full.top()) / s), int((pos.x() - full.left()) / s)
        return min(max(r, 0), self._img.height() - 1), min(max(c, 0), self._img.width() - 1)

    def _pixel_clamped(self, pos) -> tuple[int, int]:
        """Like _pixel, but a position outside the part shown maps to its nearest pixel."""
        t = self._target()
        full, src = self._full(t), self._src()
        s = full.width() / self._img.width()
        r = int((pos.y() - full.top()) / s)
        c = int((pos.x() - full.left()) / s)
        r0, c0 = int(src.top()), int(src.left())
        r1, c1 = int(math.ceil(src.bottom())) - 1, int(math.ceil(src.right())) - 1
        return max(r0, min(r1, r)), max(c0, min(c1, c))

    def mouseMoveEvent(self, e):
        if self._pan is not None:
            start, v = self._pan
            if v is not None and self._img is not None:
                self.view = v                           # the drag from where it started (no drift)
                d = e.position() - start
                self.pan_by(d.x(), d.y())
            return
        if self._press is not None:
            t = self._target()
            if t is not None and (e.position() - self._press).manhattanLength() > 4:
                self._drag = self._drag_rect(e.position())
                self.update()                       # paintEvent draws it over the picture
        self.hovered.emit(*self._pixel(e.position()))

    def leaveEvent(self, e):
        self.hovered.emit(-1, -1)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._img is not None:
            self._press = e.position()
        elif e.button() == Qt.MiddleButton and self._img is not None and self.view is not None:
            self._pan = (e.position(), self.view)       # a middle-button drag moves the zoomed picture

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MiddleButton:
            self._pan = None
            return
        if e.button() != Qt.LeftButton:
            return
        press, drag, self._press, self._drag = self._press, self._drag, None, None
        if press is None or self._img is None:
            return
        if drag is not None and drag.width() > 2 and drag.height() > 2:
            self.update()
            r0, c0 = self._pixel_clamped(drag.topLeft())
            r1, c1 = self._pixel_clamped(drag.bottomRight())
            self.dragged.emit(r0, c0, r1, c1)
        else:
            r, c = self._pixel(e.position())
            if r >= 0:
                self.clicked.emit(r, c)


class ColorBar(QWidget):
    """The map's colour scale: the gradient; ticks at round values -- whole decades,
    written 10^k, on a log map -- with the two ends as the lowest-priority labels (they say where the bar
    stops); the quantity on a row of its own, elided."""
    BAR = 14                                # the gradient's height; ticks below it, then two text rows

    def __init__(self):
        super().__init__()
        self.setFixedHeight(self.BAR + 4 + 2 * QFontMetrics(self.font()).height() + 6)
        self.cmap, self.vrange, self.label, self.log = "viridis", (0.0, 1.0), "", False
        self.levels = None                  # (positions in the bar's units, (k, 4) RGBA): the contour lines' values
        self.classes: tuple[str, ...] | None = None     # a web-class map: its classes' names, by value

    def set(self, cmap: str, vrange, label: str, log: bool = False, levels=None, classes=None):
        """'label' is the full text ('log₁₀ ' included: Save image labels its log10 data with it); 'log': the range is
        in log10 units, the ticks read 10^k."""
        self.cmap, self.vrange, self.label, self.log = cmap, vrange, label, bool(log)
        self.levels = levels
        self.classes = (tuple(classes) if classes else G.web_classes(3)) if cmap == G.WEB_CMAP else None
        self.update()

    def level_marks(self, width: int | None = None) -> list[tuple[float, tuple]]:
        """(x, RGBA 0..255) of every contour level drawn across the bar (inside it only)."""
        if not self.levels:
            return []
        W = float(width if width is not None else self.width())
        lo, hi = self.vrange
        span = (hi - lo) if hi > lo else 1.0
        pos, cols = self.levels
        out = []
        for v, c in zip(np.asarray(pos, dtype=np.float64).reshape(-1), np.asarray(cols).reshape(-1, 4)):
            x = (float(v) - lo) / span * W
            if 0.0 < x < W:
                out.append((x, tuple(int(round(255 * float(k))) for k in c)))
        return out

    def shown_label(self) -> str:
        """The bar's own text: on a log map the ticks already read 10^k, so 'log₁₀ ' is dropped."""
        if self.log and self.label.startswith("log₁₀ "):
            return self.label[len("log₁₀ "):]
        return self.label

    def tick_labels(self, width: int | None = None) -> list[tuple[float, float, str]]:
        """(tick x, label left, label text) of every label drawn: the round ticks first, then the two ends
        where they do not collide (6 px apart at least)."""
        W = float(width if width is not None else self.width())
        fm = QFontMetrics(self.font())
        lo, hi = self.vrange
        span = (hi - lo) if hi > lo else 1.0
        if self.classes:                    # a class map: each class's name under the middle of its block
            out = []
            for v, name in enumerate(self.classes):
                x = (v - lo) / span * W
                out.append((x, min(max(x - fm.horizontalAdvance(name) / 2, 0.0), W - fm.horizontalAdvance(name)),
                            name))
            return out
        placed, out = [], []

        def place(x, text, left=None):
            w_ = fm.horizontalAdvance(text)
            l_ = min(max(x - w_ / 2, 0.0), W - w_) if left is None else left
            if all(l_ + w_ + 6 <= a or l_ >= b + 6 for a, b in placed):
                placed.append((l_, l_ + w_))
                out.append((x, l_, text))
        for v, text in G.colorbar_ticks(lo, hi, self.log):
            place((v - lo) / span * W, text)
        end = (lambda v: f"{10.0 ** v:.3g}") if self.log else (lambda v: f"{v:.3g}")
        place(0.0, end(lo), left=0.0)
        place(W, end(hi), left=W - fm.horizontalAdvance(end(hi)))
        return out

    def paintEvent(self, _e):
        p = QPainter(self)
        W, B = self.width(), self.BAR
        lut = G.lut(self.cmap)
        if self.classes:                    # a class map: one flat block per class, no gradient between them
            lo, hi = self.vrange
            span = (hi - lo) if hi > lo else 1.0
            for v in range(len(self.classes)):
                x0, x1 = (v - 0.5 - lo) / span * W, (v + 0.5 - lo) / span * W
                c = lut[int(np.clip((v - lo) / span * 255.0, 0, 255))]
                p.fillRect(QRectF(x0, 0, x1 - x0, B), QColor(*[int(k) for k in c]))
        else:
            g = QLinearGradient(0, 0, W, 0)
            for i in range(0, 256, 16):
                g.setColorAt(i / 255, QColor(*[int(v) for v in lut[i]]))
            g.setColorAt(1.0, QColor(*[int(v) for v in lut[255]]))
            p.fillRect(0, 0, W, B, g)
        for x, rgba in self.level_marks(W):     # the contour levels: a thin line across the bar in the line's colour
            p.setPen(QPen(QColor(*rgba), 1.0))
            p.drawLine(QPointF(x, 0), QPointF(x, B))
        p.setPen(self.palette().windowText().color())
        fm = QFontMetrics(self.font())
        h = fm.height()
        for x, left, text in self.tick_labels(W):
            if 0 < x < W:
                p.drawLine(QPointF(x, B), QPointF(x, B + 4))
            p.drawText(QRectF(left, B + 4, fm.horizontalAdvance(text) + 1, h), Qt.AlignLeft | Qt.AlignTop, text)
        p.drawText(QRectF(0, B + 6 + h, W, h), Qt.AlignHCenter | Qt.AlignTop,
                   fm.elidedText(self.shown_label(), Qt.ElideRight, W))
        p.end()
