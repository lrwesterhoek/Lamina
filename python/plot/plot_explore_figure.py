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


def cmap_of(p: dict):
    """The panel's colour map, a class map's own colours; NaN cells (no value: a log map's <= 0) in the screen's grey
    (choice 13)."""
    if p.get("classes"):
        cm = matplotlib.colors.ListedColormap([[c / 255 for c in rgb] for _, rgb in p["classes"]])
    else:
        cm = matplotlib.colormaps[p["cmap"]].copy()
    cm.set_bad((0.5, 0.5, 0.5, 1.0))
    return cm


def name_classes(cb, p: dict) -> None:
    """A class map's bar: a name at each colour."""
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


def hide_picture(im, p: dict) -> None:
    """A map of vectors is arrows on the page: its picture only gives the colour bar."""
    if (p.get("overlay") or {}).get("vectors"):
        im.set_visible(False)


def draw_contours(ax, contours, um) -> None:
    """The contour lines as on screen: each level in its colour, width and dash (data coordinates)."""
    from matplotlib.collections import LineCollection
    for c in contours or ():
        segs = [np.column_stack([um.x(np.asarray(ln, float)[:, 0]), um.y(np.asarray(ln, float)[:, 1])])
                for ln in c["lines"] if len(ln) >= 2]
        if segs:
            ax.add_collection(LineCollection(segs, colors=[tuple(c["colour"])], linewidths=float(c["width"]),
                                             linestyles=(0, (4, 3)) if c["dashed"] else "solid", capstyle="round",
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


def draw_arrows(ax, a, um, size: float) -> None:
    """The arrows as on screen (each block's arrow centred on it, the lengths drawn there) and the key."""
    if not a or not a.get("x"):
        return
    k0, k1 = um.k
    q = ax.quiver(um.x(np.asarray(a["x"], float)), um.y(np.asarray(a["y"], float)), np.asarray(a["u"], float) * k0,
                  np.asarray(a["v"], float) * k1, color="white", edgecolor="black", linewidth=0.3, angles="xy",
                  scale_units="xy", scale=1.0, pivot="middle", width=0.003, zorder=5)
    key = a.get("key")
    if key:
        ax.quiverkey(q, 0.86, 0.05, float(key["length"]) * k0, key["text"], labelpos="N", coordinates="axes",
                     color="white", labelcolor="white", fontproperties={"size": size}, zorder=6)


FLOW_REF_IN = 4.34   # the map's side in inches in the standard figure (7 x 6 in, colour bar): flow line widths as set


def flow_scale(ax) -> float:
    """How much larger the map is than in the standard figure: the flow lines' widths (points) are multiplied by it,
    so a full-resolution file (the map alone, 100 px an inch) or a bare figure shows them at the same share of the
    map as the figure with axes; the heads (shares of the axes' width) already scale so."""
    ax.apply_aspect()
    p = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    side = float(np.sqrt(max(p.width * fw, 1e-6) * max(p.height * fh, 1e-6)))
    return side / FLOW_REF_IN


def draw_flow(ax, f, um, size: float, width: float = 1.0) -> None:
    """The flow lines as on screen: each piece in its colour over a dark edge at its opacity; arrowheads; a
    streakline's release points; the colour's key at the top right. 'width' scales the lines, heads and dots (the
    save option flow_width: thinner keeps the field underneath visible)."""
    if not f:
        return
    w = float(width)
    k = flow_scale(ax)                            # points to the map's size: the same look in every format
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
        edge = LineCollection(segs, colors=[(0, 0, 0, 0.55 * a)], linewidths=(1.6 if white else 2.0) * w * k,
                              capstyle="round", zorder=4)
        line = LineCollection((), colors=[col], linewidths=(0.7 if white else 1.1) * w * k, capstyle="round", zorder=5)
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
    if key:
        from matplotlib.patches import FancyBboxPatch
        lut = np.asarray(key["lut"], np.uint8).reshape(1, 256, 3)
        ax.add_patch(FancyBboxPatch((0.585, 0.865), 0.385, 0.125, boxstyle="round,pad=0,rounding_size=0.01",
                                    transform=ax.transAxes, facecolor=(0, 0, 0, 0.47), edgecolor="none", zorder=9,
                                    clip_on=False))
        kax = ax.inset_axes([0.62, 0.925, 0.3, 0.025])
        kax.set_zorder(10)
        kax.imshow(lut, aspect="auto")
        kax.set_xticks([0, 255])
        kax.set_xticklabels([key["lo"], key["hi"]], fontsize=size, color="white")
        kax.set_yticks([])
        kax.tick_params(length=0, pad=1)
        kax.set_title(key["label"], fontsize=size, color="white", pad=2)
        for sp in kax.spines.values():
            sp.set_edgecolor("white")
            sp.set_linewidth(0.5)


def draw_voids(ax, v, um) -> None:
    """The void outlines, centres and the field's own extrema as on screen, in the axes' unit."""
    if not v:
        return
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse
    k0, k1 = um.k
    amber = (1.0, 0.75, 0.2)
    for rings, colour, dotted in ((v.get("rings") or (), "white", False), (v.get("regions") or (), amber, True)):
        for r in rings:
            x, y, rx, ry, a = (float(t) for t in r[:5])
            dashed = bool(r[5]) if len(r) > 5 else False
            rx2, ry2, a2 = G.scale_ellipse(rx, ry, a, k0, k1)
            ls = (0, (1, 2)) if dotted else (0, (4, 3)) if dashed else "-"
            for lw, c in ((1.6, (0, 0, 0, 0.65)), (0.7, colour)):
                ax.add_patch(Ellipse((float(um.x(x)), float(um.y(y))), 2 * rx2, 2 * ry2, angle=a2, fill=False, lw=lw,
                                     ec=c, ls=ls, clip_on=True, zorder=6))
    for x, y, own in v.get("marks") or ():
        for mew, ec in ((1.6, (0, 0, 0, 0.65)), (0.7, "white")):
            ax.add_line(Line2D([um.x(x)], [um.y(y)], ls="none", marker="o", ms=G.MARK_PT, mew=mew, mec=ec,
                               mfc="white" if own else "none", clip_on=True, zorder=6))
    for x, y, own in v.get("points") or ():
        for mew, ec in ((2.0, (0, 0, 0, 0.65)), (0.9, amber)):
            ax.add_line(Line2D([um.x(x)], [um.y(y)], ls="none", marker="+", ms=6 if own else 4, mew=mew, mec=ec,
                               clip_on=True, zorder=6))


CRIT_MARKER = {0: "o", 1: "x", 2: "^", 3: "+"}
CRIT_COLOUR = {0: (80, 150, 255), 1: (60, 200, 110), 2: (200, 110, 255), 3: (255, 90, 80)}


def draw_critical(ax, pts, um) -> None:
    """The critical points as on screen: minima circles, 1-saddles crosses, 2-saddles triangles, maxima pluses, each
    kind in its colour; those on the slice's own layer large."""
    if not pts:
        return
    from matplotlib.lines import Line2D
    for x, y, kind, own in pts:
        kind = int(kind)
        col = tuple(c / 255 for c in CRIT_COLOUR.get(kind, (255, 255, 255)))
        ms = 5.0 if own else 3.2
        for mew, ec in ((2.2 if own else 1.6, (0, 0, 0, 0.7)), (1.1 if own else 0.7, col)):
            ax.add_line(Line2D([um.x(x)], [um.y(y)], ls="none", marker=CRIT_MARKER.get(kind, "o"), ms=ms, mew=mew,
                               mec=ec, mfc="none", clip_on=True, zorder=7))


def overlays(ax, p: dict, opts: dict, um, raw_opts: dict, size: float = 6.0) -> None:
    ov = p.get("overlay") or {}
    draw_vectors(ax, ov.get("vectors"), um)
    draw_contours(ax, ov.get("contours"), um)
    draw_labels(ax, ov.get("labels"), um, size)
    if opts["arrows"]:
        draw_arrows(ax, ov.get("arrows"), um, size)
        draw_flow(ax, ov.get("flow"), um, size, opts.get("flow_width", 1.0))
    if opts["voids"]:
        draw_voids(ax, ov.get("voids"), um)
    if raw_opts.get("critical", True):
        draw_critical(ax, ov.get("critical"), um)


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
        need = bool(ov.get("vectors") or ov.get("contours")) or (opts["arrows"] and (ov.get("arrows") or ov.get("flow"))) or \
            (opts["voids"] and ov.get("voids")) or (raw.get("critical", True) and ov.get("critical"))

        def overlay(ax):
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            overlays(ax, p, opts, um, raw)
            prune_labels(ax.figure, FS.FULL_DPI)
        FS.write_pixels(out, rgb, fmt, overlay if need else None, transparent=opts["transparent"])
        return ""
    um, note = FS.unit_map(box_of(p), [0, 1], opts["unit"], h)
    ext = um.ext(p["ext"])
    vext = view_ext(ext, b.get("view"))
    s = float(opts["font_scale"])
    bare = opts["margins"] == "none"
    with matplotlib.rc_context(FS.rc(opts, fmt)):
        if bare:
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
                if opts["colorbar"]:
                    cb = fig.colorbar(im, ax=ax, label=p["bar_label"]) if opts["colorbar_label"] else \
                        fig.colorbar(im, ax=ax)
                    name_classes(cb, p)
                    mark_levels(cb, (p.get("overlay") or {}).get("contours"), p["lo"], p["hi"])
            ax.set_xlim(vext[0], vext[1])
            ax.set_ylim(vext[2], vext[3])
            overlays(ax, p, opts, um, raw, 6.0 * s)
            ax.set_xlim(vext[0], vext[1])
            ax.set_ylim(vext[2], vext[3])
            FS.fit_width(fig, opts, opts["dpi"])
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


def draw_pixel_voids(ax, v) -> None:
    """A full-resolution grid's void outlines and centres (picture pixels, y down), each clipped to its panel's tile."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse, Rectangle
    clips: dict = {}

    def clip(c):
        key = tuple(float(t) for t in c)
        if key not in clips:
            clips[key] = Rectangle(key[:2], key[2], key[3], transform=ax.transData, visible=False)
        return clips[key]
    for x, y, rx, ry, a, dashed, c in v.get("rings") or ():
        for lw, col in ((1.6, (0, 0, 0, 0.65)), (0.7, "white")):
            e = Ellipse((x, y), 2 * rx, 2 * ry, angle=-a, fill=False, lw=lw, ec=col,
                        ls=(0, (4, 3)) if dashed else "-", zorder=6)
            ax.add_patch(e)
            e.set_clip_path(clip(c))
    for x, y, own, c in v.get("marks") or ():
        for mew, ec in ((1.6, (0, 0, 0, 0.65)), (0.7, "white")):
            ln = Line2D([x], [y], ls="none", marker="o", ms=G.MARK_PT, mew=mew, mec=ec, mfc="white" if own else "none",
                        zorder=6)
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
            draw_contours(ax, lines, FS.UnitMap())
            if pv:
                draw_pixel_voids(ax, pv)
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
            hide_picture(im, p)
            draw_vectors(ax, (p.get("overlay") or {}).get("vectors"), um)
            draw_contours(ax, (p.get("overlay") or {}).get("contours"), um)
            draw_labels(ax, (p.get("overlay") or {}).get("labels"), um, 5.0 * fs)     # choice 30
            if opts["voids"]:                                    # the panel's own voids, as on screen
                draw_voids(ax, (p.get("overlay") or {}).get("voids"), um)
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
