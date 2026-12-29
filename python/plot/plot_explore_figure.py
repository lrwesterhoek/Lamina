"""Draw a figure the Qt app's Explore tab saved as data (Luuk's choice 29, 15 Dec): the app writes what is on screen --
the map's values, colours and range, its contour lines, arrows, flow lines and void outlines, or the figure grid's
panels -- into a folder (figure.json and .npy arrays), and this script draws it with matplotlib as the launcher's Save
image / Save figure did (the Qt app's src/app/explore_save.cc, explore_grid_ui.cc), with the Save options (figsave.py).

    plot_explore_figure.py FOLDER OUT      (prints one JSON line: {"written": [...], "note": "..."})
"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402

import explore_style as G  # noqa: E402
import figsave as FS  # noqa: E402


def box_of(p: dict):
    """The unit map's view of a panel's output: its box (None: cells), cells a side, low corner and lengths of the
    two in-plane axes (rest = [0, 1])."""
    return SimpleNamespace(box=True if p.get("box") else None, n=int(p.get("n", 1)),
                           lo=np.asarray(p.get("corner", [0.0, 0.0]), float),
                           length=np.asarray(p.get("length", [1.0, 1.0]), float))


def values(folder: Path, p: dict) -> np.ndarray:
    """The plane as drawn: data[iy, ix], origin at the bottom; log10 of the positive cells on a log map."""
    data = np.load(folder / p["values"])
    if p["log"]:
        with np.errstate(divide="ignore", invalid="ignore"):
            data = np.log10(np.where(data > 0, data, np.nan))
    return data


# lamina's own colour map (explore_luts.inc): 1, 3, 5, 7, 9 and 11 or more streams over the range 0 to 12
STREAMS = ["#14161c", "#2b4c8c", "#2a9d8f", "#e9c46a", "#f4803c", "#d62839"]


def cmap_of(p: dict):
    """The panel's colour map, a class map's own colours; NaN cells (no value: a log map's <= 0) in the screen's grey
    (choice 13)."""
    if p.get("classes"):
        cm = matplotlib.colors.ListedColormap([[c / 255 for c in rgb] for _, rgb in p["classes"]])
    elif p["cmap"] == "streams":
        cm = matplotlib.colors.ListedColormap(STREAMS)
    else:
        cm = matplotlib.colormaps[p["cmap"]].copy()
    if p.get("full_bright"):                    # (explore_view full_bright: hue and saturation, as bright as can be)
        rgb = np.round(cm(np.arange(cm.N))[:, :3] * 255)
        most = np.maximum(rgb.max(axis=1, keepdims=True), 1)
        cm = matplotlib.colors.ListedColormap(np.floor((rgb * 510 + most) / (2 * most)) / 255)
    cm.set_bad((0.5, 0.5, 0.5, 1.0))
    return cm


def name_classes(cb, p: dict) -> None:
    """A class map's bar: a name at each colour; one with ticks of its own: those."""
    if p.get("bar_ticks"):
        cb.set_ticks([v for v, _ in p["bar_ticks"]], labels=[t for _, t in p["bar_ticks"]])
    if p.get("classes"):
        cb.set_ticks(range(len(p["classes"])), labels=[name for name, _ in p["classes"]])


def draw_vectors(ax, layers, um) -> None:
    """A map of vectors as on screen: filled arrows in their own colours (a layer's 'clip': cut to its panel's tile)."""
    from matplotlib.patches import Rectangle
    k0, k1 = um.k
    for a in layers or ():
        c = np.asarray(a["colours"], int)
        q = ax.quiver(um.x(np.asarray(a["x"], float)), um.y(np.asarray(a["y"], float)), np.asarray(a["u"], float) * k0,
                      np.asarray(a["v"], float) * k1, color=np.column_stack([c >> 16, c >> 8 & 255, c & 255]) / 255,
                      linewidth=0, angles="xy", scale_units="xy", scale=1.0, pivot="middle", units="x",
                      width=float(a["shaft"]) * abs(k0), zorder=2.5)
        if a.get("clip"):
            x0, x1, y0, y1 = um.ext(a["clip"])
            q.set_clip_path(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=ax.transData))


# the brightness's small bar below the colours': its share of their height, and the gap's
LIGHT_BAR, LIGHT_GAP = 0.16, 0.06


def map_bar(fig, ax, im, p: dict, labels: bool, cax=None):
    """The map's colour bar (in 'cax' where there is one) and, where the density sets the colours' brightness, a small one of
    that below it."""
    small = None if cax else p.get("light_bar")
    share = 1.0 - LIGHT_BAR - LIGHT_GAP if small else 1.0
    kw = {"shrink": share, "aspect": 20 * share, "anchor": (0.0, 1.0)} if small else {}
    cb = fig.colorbar(im, **({"cax": cax} if cax else {"ax": ax}), **kw, **({"label": p["bar_label"]} if labels else {}))
    if small:
        low = cb.ax.inset_axes([0, -(LIGHT_BAR + LIGHT_GAP) / share, 1, LIGHT_BAR / share])
        low.imshow(np.asarray(small["greys"], float)[:, None], origin="lower", extent=(0, 1, 0, 1), aspect="auto", cmap="gray",
                   vmin=0, vmax=1, interpolation="nearest")
        low.set_xticks([])
        low.yaxis.tick_right()
        low.set_yticks([at for at, _ in small["ticks"]], labels=[t for _, t in small["ticks"]])
        if labels:
            low.yaxis.set_label_position("right")
            low.set_ylabel(small["label"])
            cb.lamina_low = low
    return cb


def part_labels(fig, cb, p: dict) -> None:
    """Two bars, one above the other: a label longer than its own bar stops where that does, on the other's side; the colours'
    in two lines then, broken before what it has in brackets or its unit."""
    low = getattr(cb, "lamina_low", None)
    if low is None:
        return
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    share = 1.0 - LIGHT_BAR - LIGHT_GAP
    high, text, label = cb.ax.get_window_extent(r).height, p["bar_label"], cb.ax.yaxis.label

    def long(lab, words=None):
        if words:
            lab.set_text(words)
        return lab.get_window_extent(r).height
    if long(label, text) > high:
        ways = [text] + [text[:i] + "\n" + text[i + 1:] for i in (text.find(b) for b in (" (", " [")) if i > 0]
        label.set_text(min(ways, key=lambda w: long(label, w)))
    label.set_y(max(0.5, 0.5 * long(label) / high))
    label = low.yaxis.label
    label.set_y(min(0.5, 1 - 0.5 * long(label) / (high * LIGHT_BAR / share)))


def light_picture(im, folder: Path, p: dict) -> None:
    """The colours at the brightness the density gives them (the colour bar keeps the full ones)."""
    if p.get("light"):
        rgba = im.to_rgba(im.get_array())
        ok = np.isfinite(np.ma.filled(im.get_array().astype(float), np.nan))
        rgba[..., :3] *= np.where(ok, np.load(folder / p["light"]), 1.0)[..., None]
        twin = im.axes.imshow(rgba, origin="lower", extent=im.get_extent(), interpolation=im.get_interpolation(),
                              aspect=im.axes.get_aspect(), zorder=im.get_zorder())
        twin.set_clip_path(im.axes.patch)
        im.set_visible(False)


def hide_picture(im, p: dict) -> None:
    """A map of vectors is arrows on the page: its picture only gives the colour bar."""
    if (p.get("overlay") or {}).get("vectors"):
        im.set_visible(False)


def dashes(look: dict, name: str) -> tuple:
    return (0, tuple(look[name]))


def draw_contours(ax, contours, um, look: dict) -> None:
    """The contour lines as on screen: each level in its colour, width and dash (data coordinates)."""
    from matplotlib.collections import LineCollection
    for c in contours or ():
        segs = [np.column_stack([um.x(np.asarray(ln, float)[:, 0]), um.y(np.asarray(ln, float)[:, 1])])
                for ln in c["lines"] if len(ln) >= 2]
        if segs:
            ax.add_collection(LineCollection(segs, colors=[tuple(c["colour"])], linewidths=float(c["width"]),
                                             linestyles=dashes(look, "dash") if c["dashed"] else "solid", capstyle="round",
                                             joinstyle="round", zorder=3))


def light(rgb) -> bool:
    r, g, b = (float(v) for v in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b >= 0.5


def draw_labels(ax, labels, um, size: float) -> None:
    """The contour labels as on screen: the level's text along its line, with a halo."""
    import matplotlib.patheffects as pe
    texts = ax.__dict__.setdefault("_lamina_labels", [])
    for lb in labels or ():
        col = tuple(lb["colour"])
        halo = (1, 1, 1, 0.8) if not light(col) else (0, 0, 0, 0.7)
        texts.append(ax.text(float(um.x(lb["x"])), float(um.y(lb["y"])), lb["text"], rotation=float(lb["angle"]),
                rotation_mode="anchor", ha="center", va="center", fontsize=size, color=col, clip_on=True, zorder=4,
                path_effects=[pe.withStroke(linewidth=1.8, foreground=halo)]))


def fit_title(fig, ax, t):
    """A title wider than its axes (a zoom's: the region and the slice) broken at its ' · ' joins into lines that fit,
    so it never runs over the colour bar."""
    text = t.get_text()
    parts = text.split(" · ")
    if len(parts) < 2 or "\n" in text:
        return
    r = fig.canvas.get_renderer()
    room = ax.get_window_extent(r).width
    if t.get_window_extent(r).width <= room:
        return
    lines, cur = [], parts[0]
    for p in parts[1:]:
        t.set_text(cur + " · " + p)
        if t.get_window_extent(r).width <= room:
            cur = cur + " · " + p
        else:
            lines.append(cur)
            cur = p
    lines.append(cur)
    t.set_text("\n".join(lines))


def mark_levels(cb, contours, lo, hi) -> None:
    """The contour levels drawn across the colour bar, each in its line's colour (a level thinned out of every
    panel shown, choice 25, has no line in the figure and no mark)."""
    marks = [(float(c["level"]), tuple(c["colour"]), float(c["width"])) for c in contours or ()
             if c.get("level") is not None and lo < float(c["level"]) < hi and c.get("lines")]
    if marks:
        lv, col, lw = zip(*marks)
        cb.add_lines(list(lv), list(col), list(lw))


def prune_labels(fig, dpi: float) -> None:
    """Contour labels that would overlap one another left out, as the screen leaves them out (first come, kept)."""
    own = fig.dpi
    fig.set_dpi(dpi)
    try:
        r = fig.canvas.get_renderer()
        for ax in fig.axes:
            kept = []
            for t in getattr(ax, "_lamina_labels", ()):
                bb = t.get_window_extent(r)
                if any(bb.overlaps(k) for k in kept):
                    t.set_visible(False)
                else:
                    kept.append(bb)
    finally:
        fig.set_dpi(own)


def map_size(ax) -> tuple[float, float]:
    """The map's width and height on the page (points)."""
    ax.apply_aspect()
    box, (w, h) = ax.get_position(), ax.figure.get_size_inches()
    return 72 * box.width * w, 72 * box.height * h


def text_size(ax, text: str, size: float) -> tuple[float, float]:
    """A text's width and height (points)."""
    t = ax.text(0, 0, text, fontsize=size)
    e = t.get_window_extent(ax.figure.canvas.get_renderer())
    t.remove()
    return e.width * 72 / ax.figure.dpi, e.height * 72 / ax.figure.dpi


SEAM = 2.0           # points between the tick labels of two merged panels


def prune_seams(fig, axes, dpi: float) -> None:
    """Merged panels: a panel's last tick label left out where it meets the first of the panel at its right, or above it."""
    own = fig.dpi
    fig.set_dpi(dpi)
    try:
        fig.draw_without_rendering()
        r = fig.canvas.get_renderer()
        for k, (up, right) in enumerate(((0, 1), (1, 0))):              # along x, along y
            for i, j in np.ndindex(axes.shape):
                if i - up < 0 or j + right >= axes.shape[1] or not axes[i][j].axison or not axes[i - up][j + right].axison:
                    continue
                ends = []
                for ax in (axes[i][j], axes[i - up][j + right]):
                    axis = (ax.xaxis, ax.yaxis)[k]
                    lo, hi = sorted(axis.get_view_interval())
                    lo, hi = lo - 1e-6 * (hi - lo), hi + 1e-6 * (hi - lo)
                    ends.append([t.label1 for t in axis.get_major_ticks() if lo <= t.get_loc() <= hi and t.label1.get_visible() and t.label1.get_text()])
                if len(ends[0]) > 1 and ends[1]:
                    last, first = (np.sort(getattr(t.get_window_extent(r), ("intervalx", "intervaly")[k])) for t in (ends[0][-1], ends[1][0]))
                    if last[1] + (SEAM * dpi / 72 if k == 0 else 0) > first[0]:
                        ends[0][-1].set_visible(False)
    finally:
        fig.set_dpi(own)


def draw_arrows(ax, a, um, size: float) -> None:
    """The arrows as on screen (each block's arrow centred on it, the lengths drawn there) and the key, on a dark ground:
    the arrows are white, a map may be too."""
    if not a or not a.get("x"):
        return
    k0, k1 = um.k
    q = ax.quiver(um.x(np.asarray(a["x"], float)), um.y(np.asarray(a["y"], float)), np.asarray(a["u"], float) * k0,
                  np.asarray(a["v"], float) * k1, color="white", edgecolor="black", linewidth=0.3, angles="xy",
                  scale_units="xy", scale=1.0, pivot="middle", width=0.003, zorder=5)
    key = a.get("key")
    if key:
        from matplotlib.patches import FancyBboxPatch
        wide, high = map_size(ax)
        tw, th = text_size(ax, key["text"], size)
        x0, x1 = ax.get_xlim()
        half = max(tw, float(key["length"]) * k0 / abs(x1 - x0) * wide) / 2 + 0.35 * size
        # (left of its usual place where it would leave the map; the label 0.1 inch above the arrow, 2.5 widths high)
        x, y = min(0.86 * wide, 0.98 * wide - half), 0.05 * high
        low, top = y - 2.5 * 0.003 * wide - 0.35 * size, y + 7.2 + th + 0.35 * size
        ax.add_patch(FancyBboxPatch(((x - half) / wide, low / high), 2 * half / wide, (top - low) / high,
                                    boxstyle="square,pad=0", transform=ax.transAxes, facecolor=(0, 0, 0, 0.47),
                                    edgecolor="none", zorder=5.9, clip_on=False))
        ax.quiverkey(q, x / wide, 0.05, float(key["length"]) * k0, key["text"], labelpos="N", coordinates="axes",
                     color="white", labelcolor="white", fontproperties={"size": size}, zorder=6)


FLOW_REF_IN = 4.34   # the map's side in inches in the standard figure (7 x 6 in, colour bar): flow line widths as set


def flow_scale(ax) -> float:
    """How much larger the map is than in the standard figure: the flow lines' widths (points) are multiplied by it,
    so a full-resolution file (the map alone, 100 px an inch) or a bare figure shows them at the same share of the
    map as the figure with axes; the heads (shares of the axes' width) already scale so."""
    return float(np.sqrt(np.prod(np.maximum(map_size(ax), 1e-4)))) / 72 / FLOW_REF_IN


KEY_BOTTOM = 0.865     # the flow lines' key ends there (of the axes' height), or lower where its words need the room


def draw_flow(ax, f, um, size: float, width: float = 1.0, full: bool = False) -> float:
    """The flow lines as on screen: each piece in its colour over a dark edge at its opacity; arrowheads; a
    streakline's release points; the colour's key at the top right. 'width' scales the lines, heads and dots (the
    save option flow_width: thinner keeps the field underneath visible); at 'full' resolution the key's words grow with
    its box. Returns the key's lower edge."""
    if not f:
        return KEY_BOTTOM
    w = float(width)
    k = flow_scale(ax)                            # points to the map's size: the same look in every format
    bold = float(f.get("width", 1.0))             # these lines' own width, their dark edge as it is
    from matplotlib.collections import LineCollection
    for g in f.get("groups") or ():
        segs = np.asarray(g["segs"], float).reshape(-1, 2, 2)
        if not len(segs):
            continue
        segs = np.stack([np.column_stack([um.x(segs[:, i, 0]), um.y(segs[:, i, 1])]) for i in range(2)], axis=1)
        a = float(g["alpha"])
        col = tuple(g["colour"]) + (a,)
        white = all(float(v) > 0.99 for v in g["colour"])
        # the same pixels, faster: the limits are the map's, set by the caller (no data limits from tens of thousands
        # of pieces), and the line takes the edge's paths instead of making them again (a Path per piece is most of
        # the time of a figure with flow lines)
        edge = LineCollection(segs, colors=[(0, 0, 0, 0.55 * a)], linewidths=((0.7 if white else 1.1) * bold + 0.9) * w * k,
                              capstyle="round", zorder=4)
        line = LineCollection((), colors=[col], linewidths=(0.7 if white else 1.1) * bold * w * k, capstyle="round", zorder=5)
        line._paths = edge.get_paths()
        ax.add_collection(edge, autolim=False)
        ax.add_collection(line, autolim=False)
    if f.get("heads"):
        h = np.asarray(f["heads"], float)
        k0, k1 = um.k
        hx, hy = um.x(h[:, 0]), um.y(h[:, 1])
        d = np.column_stack([h[:, 2] * k0, h[:, 3] * k1])
        norm = np.hypot(d[:, 0], d[:, 1])
        ok = norm > 0
        x0, x1 = ax.get_xlim()
        span = abs(x1 - x0)
        hw = np.sqrt(w)                           # the heads shrink less than the lines: still readable
        sz = np.minimum(0.012 * span * hw, 0.4 * h[ok, 4] * k0)
        d = d[ok] / norm[ok, None] * sz[:, None]
        ax.quiver(hx[ok], hy[ok], d[:, 0], d[:, 1], angles="xy", scale_units="xy", scale=1.0, pivot="tip",
                  color="white", edgecolor="black", linewidth=0.3 * w * k, width=0.0025 * w, headwidth=4.5 / hw,
                  headlength=5 / hw, headaxislength=4.5 / hw, zorder=6)
    if f.get("dots"):
        dts = np.asarray(f["dots"], float)
        ax.scatter(um.x(dts[:, 0]), um.y(dts[:, 1]), s=5 * (w * k) ** 2, c="white", edgecolors="black",
                   linewidths=0.3 * w * k,
                   zorder=6)
    key = f.get("key")
    bottom = KEY_BOTTOM
    if key:
        from matplotlib.patches import FancyBboxPatch
        lut = np.asarray(key["lut"], np.uint8).reshape(1, 256, 3)
        grown = max(1.0, k) if full else 1.0
        # words that need more than its usual place (a figure as wide as a column) make the box wider and higher
        wide, high = map_size(ax)
        (lw, lh), (hw, hh), (tw, th) = (text_size(ax, key[w], grown * size) for w in ("lo", "hi", "label"))
        right, edge, half = 0.97, 0.008, tw / 2 / wide + 0.008
        x1 = min(0.92, right - edge - hw / 2 / wide)
        x1 -= max(0.0, x1 - 0.15 + half - right)
        left = min(0.585, x1 - 0.15 - half, x1 - 0.3 - edge - lw / 2 / wide)
        y1 = min(0.95, 0.99 - (3 * grown + th) / high)
        bottom = min(KEY_BOTTOM, y1 - 0.025 - (2 * grown + max(lh, hh)) / high)
        ax.add_patch(FancyBboxPatch((left, bottom), right - left, 0.99 - bottom, boxstyle="round,pad=0,rounding_size=0.01",
                                    transform=ax.transAxes, facecolor=(0, 0, 0, 0.47), edgecolor="none", zorder=9,
                                    clip_on=False))
        kax = ax.inset_axes([x1 - 0.3, y1 - 0.025, 0.3, 0.025])
        kax.set_zorder(10)
        kax.imshow(lut, aspect="auto")
        kax.set_xticks([0, 255])
        kax.set_xticklabels([key["lo"], key["hi"]], fontsize=grown * size, color="white")
        kax.set_yticks([])
        kax.tick_params(length=0, pad=grown)
        kax.set_title(key["label"], fontsize=grown * size, color="white", pad=2 * grown)
        for sp in kax.spines.values():
            sp.set_edgecolor("white")
            sp.set_linewidth(0.5)
    return bottom


def draw_voids(ax, v, um, look: dict) -> None:
    """The void outlines, centres and the field's own extrema as on screen, in the axes' unit."""
    if not v:
        return
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse
    k0, k1 = um.k
    amber = tuple(look["amber"])
    for rings, colour, dotted in ((v.get("rings") or (), "white", False), (v.get("regions") or (), amber, True)):
        for r in rings:
            x, y, rx, ry, a = (float(t) for t in r[:5])
            dashed = bool(r[5]) if len(r) > 5 else False
            rx2, ry2, a2 = G.scale_ellipse(rx, ry, a, k0, k1)
            ls = dashes(look, "dots") if dotted else dashes(look, "dash") if dashed else "-"
            width, dark = (float(r[6]), bool(r[7])) if len(r) > 7 else (1.0, False)
            for lw, c in ((0.7 * width + 0.9, (*[float(dark)] * 3, 0.65)), (0.7 * width, "black" if dark else colour)):
                ax.add_patch(Ellipse((float(um.x(x)), float(um.y(y))), 2 * rx2, 2 * ry2, angle=a2, fill=False, lw=lw,
                                     ec=c, ls=ls, clip_on=True, zorder=6))
    for x, y, own in v.get("marks") or ():
        for mew, ec in ((1.6, (0, 0, 0, 0.65)), (0.7, "white")):
            ax.add_line(Line2D([um.x(x)], [um.y(y)], ls="none", marker="o", ms=look["centre_size"], mew=mew,
                               mec=ec, mfc="white" if own else "none", clip_on=True, zorder=6))
    for x, y, own in v.get("points") or ():
        for mew, ec in ((2.0, (0, 0, 0, 0.65)), (0.9, amber)):
            ax.add_line(Line2D([um.x(x)], [um.y(y)], ls="none", marker="+", ms=look["extremum_size"][0 if own else 1],
                               mew=mew, mec=ec, clip_on=True, zorder=6))


def draw_critical(ax, pts, um, look: dict) -> None:
    """The critical points as on screen: each kind (minima, 1-saddles, 2-saddles, maxima) with its marker and colour;
    those on the slice's own layer large."""
    if not pts:
        return
    from matplotlib.lines import Line2D
    for x, y, kind, own in pts:
        marker, rgb = look["critical"][int(kind)]
        col = tuple(c / 255 for c in rgb)
        ms = look["critical_size"][0 if own else 1]
        for mew, ec in ((2.2 if own else 1.6, (0, 0, 0, 0.7)), (1.1 if own else 0.7, col)):
            ax.add_line(Line2D([um.x(x)], [um.y(y)], ls="none", marker=marker, ms=ms, mew=mew, mec=ec,
                               mfc="none", clip_on=True, zorder=7))


MARK_WIDTH = 0.7     # the marks' widths and sizes in the standard figure, of those on screen


def draw_mark_dot(ax, x, y, shape: str, size: float, colour, k: float, **kw) -> None:
    """A mark's dot: 'o' filled with a white rim, 'c' a circle, 'x' a cross (over a dark edge)."""
    from matplotlib.lines import Line2D
    if shape == "o":
        ax.add_line(Line2D(x, y, ls="none", marker="o", ms=size, mew=0.9 * k, mec="white", mfc=colour, **kw))
        return
    for mew, c in ((2.4 * k, (0, 0, 0, 0.67)), (1.3 * k, colour)):
        ax.add_line(Line2D(x, y, ls="none", marker="x" if shape == "x" else "o", ms=size, mew=mew, mec=c, mfc="none", **kw))


def draw_marks(ax, layers, um, size: float, look: dict, top: float = 0.98) -> None:
    """Lines, dots and words over the map (the caustic skeleton, tides, a wall between voids) as on screen, and what
    their colours are at the top right ('top': of the axes' height, where that begins)."""
    if not layers:
        return
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch
    k, (dash, gap) = MARK_WIDTH * flow_scale(ax), look["dash"]
    key = []
    for m in layers:
        for ln in m.get("lines") or ():
            segs = np.asarray(ln["segs"], float).reshape(-1, 2, 2)
            if not len(segs):
                continue
            segs = np.stack([np.column_stack([um.x(segs[:, i, 0]), um.y(segs[:, i, 1])]) for i in range(2)], axis=1)
            new = np.r_[True, np.any(segs[1:, 0] != segs[:-1, 1], axis=1)]
            runs = [np.vstack([r[:1, 0], r[:, 1]]) for r in np.split(segs, np.flatnonzero(new)[1:])]
            w = float(ln["width"]) * k
            cap = "butt" if ln.get("dashed") else "round"
            for lw, c in ([(w + k, (0, 0, 0, 0.59))] if ln.get("edge", True) else []) + [(w, tuple(ln["colour"]))]:
                ls = (0, (dash * w / lw, gap * w / lw)) if ln.get("dashed") else "-"
                ax.add_collection(LineCollection(runs, colors=[c], linewidths=lw, linestyles=ls, capstyle=cap,
                                                 joinstyle="round", zorder=5.5), autolim=False)
        for d in m.get("dots") or ():
            at = np.asarray(d["at"], float).reshape(-1, 2)
            if len(at):
                draw_mark_dot(ax, um.x(at[:, 0]), um.y(at[:, 1]), d["shape"], float(d["size"]) * k, tuple(d["colour"]),
                              k, clip_on=True, zorder=5.6)
        x0, x1, y0, y1 = *ax.get_xlim(), *ax.get_ylim()
        for x, y, text in m.get("texts") or ():
            fx, fy = (float(um.x(x)) - x0) / (x1 - x0), (float(um.y(y)) - y0) / (y1 - y0)
            if not (0 <= fx <= 1 and 0 <= fy <= 1):
                continue
            t = ax.annotate(text, (float(um.x(x)), float(um.y(y))), xytext=(6, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=size, color="white", zorder=5.7,
                            bbox=dict(boxstyle="round,pad=0.25", facecolor=(0, 0, 0, 0.59), edgecolor="none"))
            r = ax.figure.canvas.get_renderer()
            if t.get_window_extent(r).x1 > ax.get_window_extent(r).x1:        # no room at its right
                t.set_position((-6, 0))
                t.set_ha("right")
        key += m.get("key") or ()
    if not key:
        return
    wide, high = map_size(ax)
    r = ax.figure.canvas.get_renderer()
    texts = [ax.text(0, 0, t, transform=ax.transAxes, fontsize=size, color="white", va="baseline", zorder=10) for _, _, t, *_ in key]
    # (half a line's length; one to scale has its own)
    x0, x1 = ax.get_xlim()
    scaled = [0.5 * k[3] * um.k[0] / abs(x1 - x0) * wide if len(k) > 3 else 0 for k in key]
    half = max(0.9 * size, *scaled)
    w = max(t.get_window_extent(r).width for t in texts) * 72 / ax.figure.dpi + 1.8 * size + 2 * half
    line, h = 1.6 * size, 1.6 * size * len(key) + 0.6 * size
    left, top = 0.97 * wide - w, top * high
    ax.add_patch(FancyBboxPatch((left / wide, (top - h) / high), w / wide, h / high, boxstyle="square,pad=0",
                                transform=ax.transAxes, facecolor=(0, 0, 0, 0.59), edgecolor="none", zorder=9, clip_on=False))
    for j, ((colour, shape, *_), t) in enumerate(zip(key, texts)):
        x, y, h = left + 0.7 * size + half, top - 0.3 * size - line * (j + 0.5), scaled[j] or 0.9 * size
        t.set_position(((left + 1.3 * size + 2 * half) / wide, (y - 0.36 * size) / high))
        if shape == "-":
            ax.add_line(Line2D([(x - h) / wide, (x + h) / wide], [y / high] * 2, color=tuple(colour),
                               lw=0.2 * size, solid_capstyle="round", transform=ax.transAxes, zorder=10, clip_on=False))
        else:
            draw_mark_dot(ax, [x / wide], [y / high], shape, 0.6 * size, tuple(colour), 0.12 * size,
                          transform=ax.transAxes, zorder=10, clip_on=False)


def overlays(ax, p: dict, opts: dict, um, raw_opts: dict, look: dict, size: float = 6.0, full: bool = False) -> None:
    ov = p.get("overlay") or {}
    below = None                                  # the flow lines' key, the marks' under it
    draw_vectors(ax, ov.get("vectors"), um)
    draw_contours(ax, ov.get("contours"), um, look)
    draw_labels(ax, ov.get("labels"), um, size)
    if opts["arrows"]:
        draw_arrows(ax, ov.get("arrows"), um, size)
        bottom = draw_flow(ax, ov.get("flow"), um, size, opts.get("flow_width", 1.0), full)
        below = bottom - 0.015 if (ov.get("flow") or {}).get("key") else None
    if opts["voids"]:
        draw_voids(ax, ov.get("voids"), um, look)
    if raw_opts.get("critical", True):
        draw_critical(ax, ov.get("critical"), um, look)
    draw_marks(ax, ov.get("marks"), um, size, look, below or 0.98)


def view_ext(ext, view):
    """The part of the extent a view zoom shows (fractions x0, y0, x1, y1 from the top-left)."""
    if not view or list(view) == [0, 0, 1, 1]:
        return list(ext)
    fx0, fy0, fx1, fy1 = view
    x0, x1, y0, y1 = ext
    return [x0 + fx0 * (x1 - x0), x0 + fx1 * (x1 - x0), y1 - fy1 * (y1 - y0), y1 - fy0 * (y1 - y0)]


def shown_title(b: dict, opts: dict, um) -> tuple[str, str]:
    """(auto, shown): the map's own title, and the same with its slice position in the axes' unit."""
    auto = b.get("title", "")
    s = b.get("slice")
    if not s or opts["unit"] == "mpc" or not auto:
        return auto, auto
    o = SimpleNamespace(box=True if s.get("box") else None, n=int(s["n"]), lo=np.asarray([s["lo"]] * 2, float),
                        length=np.asarray([s["length"]] * 2, float))
    val, name = FS.position(o, 0, float(s["pos"]), opts["unit"], b.get("hubble") if opts["unit"] == "mpc_h" else None)
    return auto, auto.replace(s["text"], f"{s['name']} = {val:.2f} {name}")


def overlay_words(b: dict, opts: dict, raw_opts: dict) -> str:
    """' · streamlines · void outlines': what the save draws over the field, in the app's words (overlay_words), when
    the title is to name them (title_overlays); '' otherwise."""
    if not opts.get("title_overlays"):
        return ""
    on = {"contours": True, "arrows": opts["arrows"], "voids": opts["voids"], "critical": raw_opts.get("critical", True)}
    words = [str(w) for k, w in (b.get("overlay_words") or ()) if on.get(k, True) and w]
    return "".join(" · " + w for w in words)


# ---------------------------------------------------------------------- a wall in phase space
# the chart under the map (src/app/phase_chart.h, figure_draw.cc PhasePanel): shares of the figure's width, inches at 7 wide
PHASE_LEFT, PHASE_WIDE, PHASE_BAR, PHASE_BAR_WIDE = 0.125, 0.62, 0.78375, 0.023
PHASE_TOP, PHASE_BOTTOM, PHASE_HIGH, PHASE_GAP = 0.72, 0.66, 2.2, 0.14
MAP_ALONE = "the map alone"                  # without margins, or as the data's own pixels


def phase_type(opts: dict) -> float:
    """How large the type is beside a figure 7 inches wide: in a narrow one it takes more room."""
    return float(opts["font_scale"]) * 7 / (FS.target_width_in(opts, opts["dpi"]) or 7)


def phase_axes(plt, aspect: float, opts: dict):
    """The figure of a map and the chart under it, two panels of one width, each with a bar: (figure, map, its bar,
    chart, its bar)."""
    t = phase_type(opts)
    high, chart, gap = 7 * PHASE_WIDE * aspect, PHASE_HIGH * max(1.0, 0.8 * t), PHASE_GAP * max(1.0, t)
    H = PHASE_TOP + high + gap + chart + PHASE_BOTTOM
    fig = plt.figure(figsize=(7, H))
    up = (PHASE_BOTTOM + chart + gap) / H
    return (fig, fig.add_axes([PHASE_LEFT, up, PHASE_WIDE, high / H]), fig.add_axes([PHASE_BAR, up, PHASE_BAR_WIDE, high / H]),
            fig.add_axes([PHASE_LEFT, PHASE_BOTTOM / H, PHASE_WIDE, chart / H]),
            fig.add_axes([PHASE_BAR, PHASE_BOTTOM / H, PHASE_BAR_WIDE, chart / H]))


def draw_phase(ax, cax, folder: Path, d: dict, opts: dict, um, vext):
    """The velocity along the line in the map of every stream on it, in the colour of its density; grey where there are
    three streams or more. Returns what sizes its marks (they grow with the figure)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    from matplotlib.transforms import ScaledTranslation
    x, v, rho = (np.load(folder / d[k]).ravel() for k in ("x", "v", "density"))
    small = 0.8 * matplotlib.rcParams["font.size"]
    norm = matplotlib.colors.Normalize(d["lo"], d["hi"])
    ax.set_facecolor("none" if opts["transparent"] else "white")
    for a, b in d["folded"]:
        ax.axvspan(um.x(a), um.x(b), fc=(228 / 255, 228 / 255, 231 / 255), ec="none", lw=0, zorder=0.5)
    zero = ax.axhline(0, color=(150 / 255, 150 / 255, 155 / 255), zorder=1)
    edge = ax.scatter(um.x(x), v, color=(25 / 255, 20 / 255, 35 / 255), linewidths=0, zorder=2)
    with np.errstate(divide="ignore"):
        dots = ax.scatter(um.x(x), v, c=np.log10(rho), cmap=d["cmap"], norm=norm, linewidths=0, zorder=2.1)
    ax.set_xlim(vext[0], vext[1])
    ax.set_ylim(*d["speeds"])
    dark = (40 / 255, 40 / 255, 45 / 255)
    kw = {"textcoords": "offset points", "fontsize": small, "color": dark, "zorder": 5}
    if not opts["transparent"]:                 # (readable also over the curve)
        kw["bbox"] = {"fc": (1, 1, 1, 200 / 255), "ec": "none", "lw": 0, "pad": 1.5}
    w = float(d.get("spacing") or 0) * um.k[0] / (vext[1] - vext[0])
    if 0 < w < 0.5:
        at = ax.transAxes + ScaledTranslation(8 / 72, 9 / 72, ax.figure.dpi_scale_trans)
        ax.add_line(Line2D([0, w], [0, 0], transform=at, color=dark, lw=1, solid_capstyle="butt", marker="|", ms=4.4, mew=1, zorder=5))
        ax.annotate(d["spacing_label"], (w, 0), xycoords=at, xytext=(5, 0), ha="left", va="center_baseline", **kw)
    if d.get("note"):
        ax.annotate(d["note"], (1, 1), xytext=(-6, -5), xycoords="axes fraction", ha="right", va="top", **kw)
    FS.style_axes(ax, opts, [d["name"], ""], um.name)
    t = phase_type(opts)
    ax.set_ylabel(FS.axis_label(d["ylabel_short" if t > 1.05 else "ylabel"], d["yunit"], opts))
    if opts["colorbar"]:
        label = d["bar_short" if t > 1.35 else "bar_label"] if opts["colorbar_label"] else None
        ax.figure.colorbar(ScalarMappable(norm, d["cmap"]), cax=cax, label=label)
    else:
        cax.remove()

    def sizes() -> None:
        k = ax.get_position().width * ax.figure.get_size_inches()[0] / 4.34
        zero.set(linewidth=0.6 * k, linestyle=(0, (6, 4)))
        edge.set_sizes([(2.2 * k) ** 2])
        dots.set_sizes([(1.45 * k) ** 2])
    return sizes


# ---------------------------------------------------------------------- the map
def map_file(folder: Path, b: dict, out: str, fmt: str, opts: dict) -> str:
    import matplotlib.pyplot as plt
    raw = b.get("options") or {}
    p = b["panels"][0]
    h = b.get("hubble") if opts["unit"] == "mpc_h" else None
    if FS.writes_pixels(opts):                  # the data's own pixels, the screen's colours (explore_save)
        rgb = np.load(folder / p["rgb"])
        ext = list(p.get("rgb_ext") or p["ext"])            # ('rgb_ext': a picture of the part shown alone)
        v = b.get("view")
        if v and list(v) != [0, 0, 1, 1] and not p.get("rgb_ext"):
            import math
            ih, iw = rgb.shape[:2]
            c0, r0 = int(math.floor(v[0] * iw + 1e-9)), int(math.floor(v[1] * ih + 1e-9))
            c1, r1 = int(math.ceil(v[2] * iw - 1e-9)), int(math.ceil(v[3] * ih - 1e-9))
            rgb = np.ascontiguousarray(rgb[r0:r1, c0:c1])
            x0, x1, y0, y1 = ext
            ext = [x0 + c0 / iw * (x1 - x0), x0 + c1 / iw * (x1 - x0), y1 - r1 / ih * (y1 - y0),
                   y1 - r0 / ih * (y1 - y0)]
        um = FS.UnitMap()
        ov = p.get("overlay") or {}
        need = bool(ov.get("vectors") or ov.get("contours") or ov.get("marks")) or (opts["arrows"] and (ov.get("arrows") or ov.get("flow"))) or \
            (opts["voids"] and ov.get("voids")) or (raw.get("critical", True) and ov.get("critical"))

        def overlay(ax):
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            overlays(ax, p, opts, um, raw, b["style"], full=True)
            prune_labels(ax.figure, FS.FULL_DPI)
        FS.write_pixels(out, rgb, fmt, overlay if need else None, transparent=opts["transparent"])
        return MAP_ALONE if b.get("phase") else ""
    um, note = FS.unit_map(box_of(p), [0, 1], opts["unit"], h)
    ext = um.ext(p["ext"])
    vext = view_ext(ext, b.get("view"))
    s = float(opts["font_scale"])
    bare = opts["margins"] == "none"
    phase = None if bare else b.get("phase")
    if bare and b.get("phase"):
        note = MAP_ALONE
    with matplotlib.rc_context(FS.rc(opts, fmt)):
        if phase:
            fig, ax, bar, chart, chart_bar = phase_axes(plt, (vext[3] - vext[2]) / (vext[1] - vext[0]), opts)
        elif bare:
            aspect = (vext[3] - vext[2]) / (vext[1] - vext[0]) if vext[1] > vext[0] and vext[3] > vext[2] else 1.0
            fig = plt.figure(figsize=(7, 7 * aspect))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_axis_off()
        else:
            fig, ax = plt.subplots(figsize=(7, 6))
        try:
            data = values(folder, p)
            kw = {"interpolation": "nearest"} if opts["match_data"] or p.get("classes") else {}
            if bare:
                kw["aspect"] = "auto"
            im = ax.imshow(data, origin="lower", extent=ext, cmap=cmap_of(p), vmin=p["lo"], vmax=p["hi"], **kw)
            light_picture(im, folder, p)
            hide_picture(im, p)
            if not bare:
                FS.style_axes(ax, opts, p["names"], um.name)
                if opts["title"]:
                    auto, shown = shown_title(b, opts, um)
                    # the axis names' size (Luuk's choice 30; explore_save.py's was 8 * font scale)
                    t = ax.set_title(FS.title_text(opts, auto, shown) + overlay_words(b, opts, raw), fontsize="medium")
                    if opts["width"] > 0 or s != 1.0 or opts["match_data"]:
                        t.set_wrap(True)
                    fit_title(fig, ax, t)
                if phase:                       # (the chart's axis serves both)
                    ax.tick_params(labelbottom=False)
                    ax.set_xlabel("")
                    sizes = draw_phase(chart, chart_bar, folder, phase, opts, um, vext)
                    if not opts["colorbar"]:
                        bar.remove()
                if opts["colorbar"]:
                    cb = map_bar(fig, ax, im, p, bool(opts["colorbar_label"]), bar if phase else None)
                    name_classes(cb, p)
                    mark_levels(cb, (p.get("overlay") or {}).get("contours"), p["lo"], p["hi"])
            ax.set_xlim(vext[0], vext[1])
            ax.set_ylim(vext[2], vext[3])
            cb = cb if opts["colorbar"] and not bare else None
            if cb:
                part_labels(fig, cb, p)
            FS.fit_width(fig, opts, opts["dpi"], (lambda: part_labels(fig, cb, p)) if cb else None)
            if phase:
                sizes()
            overlays(ax, p, opts, um, raw, b["style"], 6.0 * s)       # (their widths and keys are of the figure as wide as it is asked)
            ax.set_xlim(vext[0], vext[1])
            ax.set_ylim(vext[2], vext[3])
            across = data.shape[1] * (vext[1] - vext[0]) / (ext[1] - ext[0]) if ext[1] > ext[0] else data.shape[1]
            dpi = FS.match_dpi(fig, [(ax, max(1, int(round(across))))]) if opts["match_data"] else opts["dpi"]
            prune_labels(fig, dpi)
            FS.savefig(fig, out, opts, dpi, fmt)
        finally:
            plt.close(fig)
    return note


# ---------------------------------------------------------------------- the figure grid
ZOOM_GAP, ZOOM_GAP_AXES = 0.22, 0.34   # explore_grid: between two nested zoom panels (fractions of one), bare / with axes


def zoom_lines(sq, side: str) -> list:
    """explore_grid.zoom_lines: the two lines from a square to the panel that shows it (outer corners joined)."""
    x0, x1, y0, y1 = sq
    return {"right": [((x1, y1), (0.0, 1.0)), ((x1, y0), (0.0, 0.0))],
            "left": [((x0, y1), (1.0, 1.0)), ((x0, y0), (1.0, 0.0))],
            "below": [((x0, y0), (0.0, 1.0)), ((x1, y0), (1.0, 1.0))],
            "above": [((x0, y1), (0.0, 0.0)), ((x1, y1), (1.0, 0.0))]}[side]


def draw_zoom_links(fig, axes, pairs, cols: int, lw: float) -> None:
    """explore_grid.draw_zoom_links_mpl: the squares and the lines to the panels that show them, black with a white
    edge where they cross a map."""
    from matplotlib import patheffects as pe
    from matplotlib.patches import ConnectionPatch, Rectangle
    halo = [pe.withStroke(linewidth=2.6 * lw, foreground="white", alpha=0.85)]
    for a, b, sq, side in pairs:
        axa, axb = axes[a // cols][a % cols], axes[b // cols][b % cols]
        x0, x1, y0, y1 = sq
        r = Rectangle((x0, y0), x1 - x0, y1 - y0, transform=axa.transAxes, fill=False, edgecolor="black", lw=lw,
                      zorder=6)
        r.set_path_effects(halo)
        axa.add_patch(r)
        for fa, fb in zoom_lines(sq, side):
            c = ConnectionPatch(xyA=fa, coordsA=axa.transAxes, xyB=fb, coordsB=axb.transAxes, color="black", lw=lw,
                                zorder=6)
            c.set_path_effects(halo)
            fig.add_artist(c)


def draw_pixel_voids(ax, v, look: dict) -> None:
    """A full-resolution grid's void outlines and centres (picture pixels, y down), each clipped to its panel's tile."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse, Rectangle
    clips: dict = {}

    def clip(c):
        key = tuple(float(t) for t in c)
        if key not in clips:
            clips[key] = Rectangle(key[:2], key[2], key[3], transform=ax.transData, visible=False)
        return clips[key]
    for x, y, rx, ry, a, dashed, c, *line in v.get("rings") or ():
        width, dark = line if line else (1.0, False)
        for lw, col in ((0.7 * width + 0.9, (*[float(dark)] * 3, 0.65)), (0.7 * width, "black" if dark else "white")):
            e = Ellipse((x, y), 2 * rx, 2 * ry, angle=-a, fill=False, lw=lw, ec=col,
                        ls=dashes(look, "dash") if dashed else "-", zorder=6)
            ax.add_patch(e)
            e.set_clip_path(clip(c))
    for x, y, own, c in v.get("marks") or ():
        for mew, ec in ((1.6, (0, 0, 0, 0.65)), (0.7, "white")):
            ln = Line2D([x], [y], ls="none", marker="o", ms=look["centre_size"], mew=mew, mec=ec,
                        mfc="white" if own else "none", zorder=6)
            ax.add_line(ln)
            ln.set_clip_path(clip(c))


def draw_pixel_links(ax, links) -> None:
    """explore_grid.draw_zoom_links_px: the nested zoom's squares and lines over a full-resolution picture."""
    from matplotlib import patheffects as pe
    from matplotlib.patches import Rectangle
    lw = float(links.get("lw", 1.0))
    halo = [pe.withStroke(linewidth=2.6 * lw, foreground="white", alpha=0.85)]
    for x0, y0, x1, y1 in links.get("rects") or ():
        r = Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="black", lw=lw, zorder=6)
        r.set_path_effects(halo)
        ax.add_patch(r)
    for xa, ya, xb, yb in links.get("lines") or ():
        ln, = ax.plot([xa, xb], [ya, yb], color="black", lw=lw, zorder=6, solid_capstyle="butt")
        ln.set_path_effects(halo)


def grid_file(folder: Path, b: dict, out: str, fmt: str, opts: dict) -> str:
    """explore_grid.grid_figure and grid_full_pixels (each panel's voids, the nested zoom's squares and lines)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    panels = b["panels"]
    live = [p for p in panels if p]
    if FS.writes_pixels(opts):
        rgb = np.load(folder / b["rgb"])
        lines = b.get("pixel_contours") or []
        vectors = b.get("pixel_vectors") or []
        pv = b.get("pixel_voids") if opts["voids"] else None
        links = b.get("pixel_links")

        def overlay(ax):
            H, W = rgb.shape[:2]
            ax.set_xlim(0, W)
            ax.set_ylim(H, 0)
            draw_vectors(ax, vectors, FS.UnitMap())
            draw_contours(ax, lines, FS.UnitMap(), b["style"])
            if pv:
                draw_pixel_voids(ax, pv, b["style"])
            if links:
                draw_pixel_links(ax, links)
        FS.write_pixels(out, rgb, fmt, overlay if (vectors or lines or pv or links) else None, transparent=opts["transparent"])
        return ""
    note = ""
    if opts["unit"] == "mpc_h" and not all(p.get("hubble") for p in live):    # grid_unit: one unit in every panel
        opts = dict(opts, unit="mpc")
        note = "h not known for a panel: axes in Mpc"
    rows, cols, merged = int(b["rows"]), int(b["cols"]), bool(b["merged"])
    zoom = b.get("zoom") is not None and not merged
    fs = float(opts["font_scale"])
    bare = opts["margins"] == "none"
    bars_on = opts["colorbar"] and not bare
    # a nested zoom's panels apart, the gaps for its lines, each with its own axes (its own square of the box) and the
    # colour bars in one column at the right
    tile = merged or bare or zoom
    gap = (ZOOM_GAP if bare else ZOOM_GAP_AXES) if zoom else 0.0
    with matplotlib.rc_context(FS.rc(opts, fmt)):
        e0 = live[0]["ext"]
        aspect = (e0[3] - e0[2]) / (e0[1] - e0[0]) if e0[1] > e0[0] and e0[3] > e0[2] else 1.0
        aspect = float(np.clip(aspect, 0.25, 4.0))
        if tile:
            pw, ph = 4.2, 4.2 * aspect
            if bare:                         # (a nested zoom's: room for the panels' frames)
                ml = mr = mb = mt = 0.03 if zoom else 0.0
            else:
                ml, mr, mb, mt = 0.75, (1.3 if bars_on else 0.2), 0.6, (0.55 if opts["title"] else 0.2)
            size_in = (pw * (cols + gap * (cols - 1)) + ml + mr, ph * (rows + gap * (rows - 1)) + mb + mt)
        else:
            size_in = (4.8 * cols, 4.2 * (0.2 + 0.8 * aspect if abs(aspect - 1.0) > 1e-6 else 1.0) * rows)
        fig = Figure(figsize=size_in, dpi=opts["dpi"])
        FigureCanvasAgg(fig)
        W, H = size_in
        if tile:
            left, right_edge, bottom, top = ml / W, 1.0 - mr / W, mb / H, 1.0 - mt / H
            gs = fig.add_gridspec(rows, cols, left=left, right=right_edge, bottom=bottom, top=top, wspace=gap,
                                  hspace=gap)
            axes = gs.subplots(sharex=merged, sharey=merged, squeeze=False)
        else:
            axes = fig.subplots(rows, cols, squeeze=False)
        bars: dict = {}
        px = []
        for k, p in enumerate(panels):
            ax = axes[k // cols][k % cols]
            if not p:
                ax.set_axis_off()
                continue
            um, _n = FS.unit_map(box_of(p), [0, 1], opts["unit"], p.get("hubble") if opts["unit"] == "mpc_h" else None)
            e = um.ext(p["ext"])
            data = values(folder, p)
            px.append((ax, data.shape[1]))
            hi = p["hi"] if p["hi"] > p["lo"] else p["lo"] + 1.0
            kw = {"interpolation": "nearest"} if opts["match_data"] or p.get("classes") else {}
            im = ax.imshow(data, origin="lower", extent=e, cmap=cmap_of(p), vmin=p["lo"], vmax=hi, aspect="equal", **kw)
            light_picture(im, folder, p)
            hide_picture(im, p)
            draw_vectors(ax, (p.get("overlay") or {}).get("vectors"), um)
            draw_contours(ax, (p.get("overlay") or {}).get("contours"), um, b["style"])
            draw_labels(ax, (p.get("overlay") or {}).get("labels"), um, 5.0 * fs)     # choice 30
            if opts["voids"]:                                    # the panel's own voids, as on screen
                draw_voids(ax, (p.get("overlay") or {}).get("voids"), um, b["style"])
            ax.set_xlim(e[0], e[1])
            ax.set_ylim(e[2], e[3])
            if bare and zoom:                # no axes, but each panel framed (its lines end on the frame)
                ax.set_xticks([])
                ax.set_yticks([])
            elif bare:
                ax.set_axis_off()
            else:
                FS.style_axes(ax, opts, p["names"], um.name, fontsize=8 * fs, ticksize=7 * fs)
            if tile:
                if (merged or zoom) and bars_on:
                    bars.setdefault((p["quantity"], p["lo"], p["hi"]), (im, p))
                if opts["panel_titles"]:
                    ax.text(0.03, 0.97, p["label"], transform=ax.transAxes, va="top", ha="left", fontsize=8 * fs,
                            color="white", bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=2))
            else:
                if opts["panel_titles"]:
                    ax.set_title(p["title"], fontsize=9 * fs)
                if bars_on:
                    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                    name_classes(cb, p)
                    if opts["colorbar_label"]:
                        cb.set_label(p["bar_label"], fontsize=8 * fs)
                    cb.ax.tick_params(labelsize=7 * fs)
                    mark_levels(cb, (p.get("overlay") or {}).get("contours"), p["lo"], hi)
        auto = b.get("title", "")
        shown = auto
        s = b.get("slice")
        if s and opts["unit"] != "mpc" and auto:
            first = SimpleNamespace(box=True if s.get("box") else None, n=int(s["n"]),
                                    lo=np.asarray([s["lo"]] * 2, float), length=np.asarray([s["length"]] * 2, float))
            val, name = FS.position(first, 0, float(s["pos"]), opts["unit"],
                                    live[0].get("hubble") if opts["unit"] == "mpc_h" else None)
            shown = auto.replace(s["text"], f"{s['name']} = {val:.2f} {name}")
        if bare:
            pass
        elif merged or zoom:
            # (a nested zoom's panels keep their own tick labels: each shows another part of the box)
            drawn = [[axes[r][c].axison for c in range(cols)] for r in range(rows)]
            for r in range(rows):
                for c in range(cols):
                    ax = axes[r][c]
                    if not ax.axison or zoom:
                        continue
                    lowest = not any(drawn[rr][c] for rr in range(r + 1, rows))
                    leftmost = not any(drawn[r][cc] for cc in range(c))
                    ax.tick_params(labelbottom=lowest and opts["tick_labels"], labelleft=leftmost and opts["tick_labels"])
                    if not lowest:
                        ax.set_xlabel("")
                    if not leftmost:
                        ax.set_ylabel("")
            n = len(bars)
            gap = (0.25 / H) if n > 1 else 0.0
            span = top - bottom
            hh = (span - gap * (n - 1)) / max(n, 1)
            cb_x, cb_w = right_edge + 0.12 / W, 0.16 / W
            for i, (_key, (im, p)) in enumerate(bars.items()):
                cax = fig.add_axes([cb_x, top - (i + 1) * hh - i * gap, cb_w, hh])
                cb = fig.colorbar(im, cax=cax)
                name_classes(cb, p)
                mark_levels(cb, (p.get("overlay") or {}).get("contours"), p["lo"], p["hi"])
                size = 8 * fs * float(np.clip(hh * H / 1.6, 0.6, 1.0))
                if opts["colorbar_label"]:
                    cb.set_label(p["bar_label_merged"], fontsize=size)
                cb.ax.tick_params(labelsize=min(7 * fs, size))
            if opts["title"] and (auto or opts.get("title_text")):
                fig.suptitle(FS.title_text(opts, auto, shown), fontsize=9 * fs, y=1.0 - 0.17 / H)
        else:
            title = FS.title_text(opts, auto, shown) if opts["title"] else ""
            if title:
                fig.suptitle(title, fontsize=9 * fs, y=0.995)
            fig.tight_layout()
        if zoom:                             # the squares and the lines to the panels that show them
            draw_zoom_links(fig, axes, b["zoom"].get("pairs") or [], cols, lw=1.0 * fs)
        FS.fit_width(fig, opts, opts["dpi"], relayout=None if tile else fig.tight_layout)
        dpi = FS.match_dpi(fig, px, relayout=None if tile else fig.tight_layout) if opts["match_data"] else \
            float(opts["dpi"])
        prune_labels(fig, dpi)
        if merged and not bare:
            prune_seams(fig, axes, dpi)
        FS.savefig(fig, out, opts, dpi, fmt)
    return note


def main(argv) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    folder, out = Path(argv[1]), argv[2]
    b = json.loads((folder / "figure.json").read_text())
    opts = FS.options(b.get("options"))
    fmt = FS.format_of(out, opts["format"])
    try:
        note = (grid_file if b["kind"] == "grid" else map_file)(folder, b, out, fmt, opts)
    except FS.TooLarge as e:
        print(json.dumps({"error": str(e), "too_large": True}))
        return 1
    print(json.dumps({"written": [out], "note": note}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
