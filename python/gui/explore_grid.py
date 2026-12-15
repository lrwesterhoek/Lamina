"""The Explore tab's figure grid (Compare): several maps composed as one figure -- a field at several redshifts,
several fields of one snapshot, or the outputs of one snapshot side by side."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QComboBox

import contours as CT
import explore as _ex
import explore_stack as XS
import figsave as FS
import grids as G
from app_widgets import tip_auto
from dtfelib import pointstack as PS


# ==================================================================== the figure grid (pure parts)
# grid_items / grid_tiles run in the slice worker's thread for the screen and on the GUI thread for a save:
# numpy on OutputSets and the request dict only, no widgets.

# the nested zoom (the request's 'zoom'): the panels run around the grid (zoom_order), the first one the whole slice,
# each next one a square of the one before it (its 'rel': fractions of that panel, None = ZOOM_DEFAULT), snapped to
# whole cells of its own grid; a square on the panel before and two lines from it to the panel that shows it
ZOOM_GAP = 0.22             # the gap between the panels (on screen, a save without axes), as a fraction of a panel
ZOOM_GAP_AXES = 0.34        # ... in a saved figure with axes: room for the next panel's tick labels
ZOOM_MIN_CELLS = 4          # a square spans at least this many cells of the grid of the panel that shows it
ZOOM_DEFAULT = (1 / 3, 2 / 3, 1 / 3, 2 / 3)     # a square not chosen yet: the middle third of the panel before
ZOOM_FULL = (0.0, 1.0, 0.0, 1.0)
# the squares' evaluations (point values, exact cell averages) are kept apart from the map's zoom memory: the squares
# of the nested zoom shown are always kept (a 4096² exact square holds ~1.5 GB of fields, the map's zoom memory only
# one of them: each square pushed the one before out, which then ran again), others up to this many bytes
GZ_KEEP_BYTES = 1.5e9


def zoom_order(rows: int, cols: int) -> list[int]:
    """The nested zoom's panels (cells in reading order) step by step: the first row left to right, the next one
    right to left, and so on, so every panel sits beside the one it magnifies (2 x 2: clockwise from the top left)."""
    out = []
    for r in range(rows):
        out += [r * cols + c for c in (range(cols) if r % 2 == 0 else range(cols - 1, -1, -1))]
    return out


def zoom_square(a0: float, a1: float, b0: float, b1: float) -> tuple[float, float, float, float]:
    """A dragged rectangle (fractions of a panel: a along its horizontal axis, b upward) as the square on its centre
    with its longer side, moved inside the panel."""
    side = min(1.0, max(a1 - a0, b1 - b0, 1e-6))
    ca, cb = (a0 + a1) / 2, (b0 + b1) / 2
    a0 = min(max(0.0, ca - side / 2), 1.0 - side)
    b0 = min(max(0.0, cb - side / 2), 1.0 - side)
    return a0, a0 + side, b0, b0 + side


def zoom_region(parent, rel, shape=None):
    """The region of a nested zoom's panel: 'rel' (a square of the panel before, fractions of it) inside 'parent' (that
    panel's region: fractions u0, u1, v0, v1 of the box along the slice's horizontal and vertical axes), snapped to
    whole cells of the panel's grid 'shape' (n0, n1) -- at least ZOOM_MIN_CELLS across, as square as the grid, inside
    the parent. Returns (region, cells (i0, i1, j0, j1) of the plane, or None without a shape: an empty panel)."""
    pu0, pu1, pv0, pv1 = parent
    a0, a1, b0, b1 = rel
    u0, u1 = pu0 + a0 * (pu1 - pu0), pu0 + a1 * (pu1 - pu0)
    v0, v1 = pv0 + b0 * (pv1 - pv0), pv0 + b1 * (pv1 - pv0)
    if shape is None:
        return (u0, u1, v0, v1), None
    n0, n1 = int(shape[0]), int(shape[1])
    lo0, hi0 = int(math.ceil(pu0 * n0 - 1e-6)), int(math.floor(pu1 * n0 + 1e-6))   # the parent's whole cells here
    lo1, hi1 = int(math.ceil(pv0 * n1 - 1e-6)), int(math.floor(pv1 * n1 + 1e-6))
    s0 = max(ZOOM_MIN_CELLS, int(round((u1 - u0) * n0)))
    s1 = max(ZOOM_MIN_CELLS, int(round((v1 - v0) * n1)))
    if n0 == n1:                                # one count of cells for both sides: the square stays square
        s0 = s1 = max(s0, s1)

    def place(lo, hi, s, room_lo, room_hi, n):
        if room_hi - room_lo < 1:               # the parent narrower than one cell of this grid: the cell under it
            c = min(max(int((lo + hi) / 2 * n), 0), n - 1)
            return c, c + 1
        s = min(s, room_hi - room_lo)
        i0 = int(round((lo + hi) / 2 * n - s / 2))
        i0 = min(max(i0, room_lo), room_hi - s)
        return i0, i0 + s
    if n0 == n1:
        s0 = s1 = min(s0, max(1, hi0 - lo0), max(1, hi1 - lo1))
    i0, i1 = place(u0, u1, s0, lo0, hi0, n0)
    j0, j1 = place(v0, v1, s1, lo1, hi1, n1)
    return (i0 / n0, i1 / n0, j0 / n1, j1 / n1), (i0, i1, j0, j1)


def sample_region(plane: np.ndarray, region, res: int) -> np.ndarray:
    """The plane's values at res x res points spread over 'region' (fractions u0, u1, v0, v1 of the plane), nearest
    cell: a square not on whole cells shown magnified (a nested zoom's square while its evaluation is on the way)."""
    n0, n1 = plane.shape[:2]
    t = (np.arange(int(res)) + 0.5) / int(res)
    i = np.clip(((region[0] + t * (region[1] - region[0])) * n0).astype(np.int64), 0, n0 - 1)
    j = np.clip(((region[2] + t * (region[3] - region[2])) * n1).astype(np.int64), 0, n1 - 1)
    return plane[np.ix_(i, j)]


def zoom_regions(rels: list) -> list:
    """The nested zoom's squares as fractions of the box, step by step (not on any grid's cells: an evaluated square
    is the region dragged): the first the whole slice, each next one its 'rel' (None: the middle third) of the one
    before."""
    regs = [ZOOM_FULL]
    for rel in rels[1:]:
        regs.append(zoom_region(regs[-1], rel or ZOOM_DEFAULT)[0])
    return regs


def grid_gap(req: dict, T: int) -> int:
    """The gap between two tiles of the screen's picture (and the full-resolution save): none merged, thin, or room
    for the nested zoom's lines."""
    if req.get("zoom"):
        return max(6, int(round(ZOOM_GAP * T)))
    return 0 if req["merged"] else 6

def hires_plane(hires: dict, field: str, component: str, axis: int, cache: dict | None = None):
    """A panel's plane from the map's hi-res slice stack ('hires': {'data': the menu's stack, 'k': its cell along the
    slice axis}): (plane[i, j] along the slice's first and second axes in order, as a grid slice; extent [lo0, hi0,
    lo1, hi1] in Mpc; the stack's sidecar of it). 'cache' keeps a plane read for another panel of this request."""
    key = (hires["data"], int(hires["k"]), field, component, int(axis))
    if cache is not None and key in cache:
        return cache[key]
    plane, sd, _f = XS.plane(hires["data"], int(hires["k"]), field, component, axis=axis)
    plane = np.asarray(plane, dtype=np.float32)
    ext = [float(sd["u0"]), float(sd["u1"]), float(sd["v0"]), float(sd["v1"])]
    if PS.AXES[sd["u_axis"]] > PS.AXES[sd["v_axis"]]:      # rows = the first of the plane's two axes, as the grid's
        plane, ext = plane.T, ext[2:] + ext[:2]
    out = (plane, ext, sd)
    if cache is not None:
        cache[key] = out
    return out


def _shrink(img: np.ndarray, T: int, field: str) -> np.ndarray:
    """A hi-res panel at least twice the tile: block-averaged (a mask: any) by the whole factor first, so the screen's
    tile shows the plane's mean, not every n-th pixel of it."""
    f = min(img.shape[0], img.shape[1]) // max(1, T)
    if f < 2:
        return img
    out, _f = XS._blocked(img, field, max_side=int(np.ceil(max(img.shape) / f)))
    return out


def grid_items(req: dict) -> list:
    """Per panel of the request: its plane on the slice and the colour range it gets (None for an empty panel)."""
    axis, rel, clip, smooth = req["axis"], req["rel"], req["clip"], req["smooth"]
    grad = req.get("ps_gradient", "stored")
    zoom = req.get("zoom")
    # the squares evaluated again (point values, exact cell averages): their regions as dragged (zoom['regions']), a
    # panel's plane its evaluation ('evaluated') or, until it arrives, its plane sampled over the square
    evaluate = bool(zoom) and zoom.get("kind", "view") != "view"
    items, regions = [], []                 # (nested zoom) each step's region, in fractions of its box
    planes: dict = {}                       # hi-res planes read for this request (the zoom's steps share one)
    for k, p in enumerate(req["panels"]):
        if p is None:
            if zoom:                        # an empty step: the square it would show, for the steps after it
                regions.append(ZOOM_FULL if k == 0 else zoom["regions"][k] if evaluate
                               else zoom_region(regions[-1], zoom["rel"][k] or ZOOM_DEFAULT)[0])
            items.append(None)
            continue
        o, name, comp = p["output"], p["field"], p["component"]
        idx = 0 if o.dim == 2 else int(round(rel * (o.n - 1)))
        hd = None
        if p.get("hires") and o.dim == 3:   # the map's hi-res slice stack, as the map shows it (smoothed in 2D)
            try:
                raw, hext, hd = hires_plane(p["hires"], name, comp, axis, planes)
                plane = G.smoothed(raw, smooth)
            except (OSError, ValueError, KeyError):
                hd = None                   # a slice not written, a stack gone: the grid's slice
        if hd is None:
            # read and smoothed as the map is (in 2D, or the slice of the cube smoothed in 3D: grids.map_plane)
            plane = G.map_plane(o, name, axis, idx, comp, grad, smooth, bool(req.get("smooth3d")))
        cells, ev, shown = None, None, None
        if zoom:                            # the square of the step before, in whole cells of this plane
            if k == 0:
                region, cells = ZOOM_FULL, (0, plane.shape[0], 0, plane.shape[1])
                plane = plane[cells[0]:cells[1], cells[2]:cells[3]]
            elif evaluate:                  # the square as dragged: evaluated, or sampled until it is
                region, ev = zoom["regions"][k], p.get("evaluated")
                if ev is not None:
                    plane, shown = np.asarray(ev["plane"], dtype=np.float64), zoom["kind"]
                else:                       # (its evaluation on the way, or none: no server, not asked for)
                    plane = sample_region(plane, region, min(int(zoom.get("res", 512)), 1024))
                    shown = "pending" if p.get("zoom_wait") else "magnified"
            else:
                region, cells = zoom_region(regions[-1], zoom["rel"][k] or ZOOM_DEFAULT, plane.shape)
                plane = plane[cells[0]:cells[1], cells[2]:cells[3]]
            regions.append(region)
        log, cmap = p["log"], p["cmap"]
        web = cmap == G.WEB_CMAP                            # a class map: its classes over their fixed range
        log = log and not web
        symmetric = G.diverging(o, name, comp) and not log and not web
        img = np.ascontiguousarray(plane.T[::-1])          # the map's orientation: horizontal = first rest axis
        lo, hi = G.WEB_RANGE if web else G.value_range(img, log, (clip, 100 - clip), symmetric)
        finite = bool(np.isfinite(plane).any() and (not log or bool((plane > 0).any())))
        rest = [a for a in range(3) if a != axis] if o.dim == 3 else [0, 1]
        ext = [o.lo[rest[0]], o.lo[rest[0]] + o.length[rest[0]], o.lo[rest[1]], o.lo[rest[1]] + o.length[rest[1]]]
        if hd is not None:
            ext = list(hext)
        if ev is not None:                  # an evaluated square: the region its run gridded (Mpc)
            ext = [float(v) for v in ev["ext"]]
        elif zoom:                          # the square's own extent (its axes in a saved figure, its voids)
            u0, u1, v0, v1 = regions[-1]
            w0, w1 = ext[1] - ext[0], ext[3] - ext[2]
            ext = [ext[0] + u0 * w0, ext[0] + u1 * w0, ext[2] + v0 * w1, ext[2] + v1 * w1]
        items.append({"output": o, "field": name, "component": comp, "plane": plane, "img": img, "lo": lo, "hi": hi,
                      "log": log, "cmap": cmap, "symmetric": symmetric, "ext": ext, "rest": rest, "idx": idx,
                      "finite": finite, "voids": p.get("voids"), "family": o.gradient_family(name, grad)})
        if hd is not None:
            items[-1]["hires"] = hd
        if zoom:
            items[-1].update(zoom_step=k, region=ev["region"] if ev is not None else regions[-1], cells=cells,
                             zoom_shown=shown)
    if zoom:                                # the steps into their cells: everything after works in reading order
        placed = [None] * len(items)
        for k, it in enumerate(items):
            placed[zoom["order"][k]] = it
        items = placed
    qualify = any(it["family"] and G.estimator_label(it["output"]) == "PS-DTFE" for it in items if it is not None)
    for it in items:
        if it is not None:
            it["qualify"] = qualify
    if req["shared"] or req["merged"]:
        groups: dict = {}
        for it in items:
            if it is not None:
                groups.setdefault(quantity(it), []).append(it)
        for its in groups.values():
            full = [i for i in its if i["finite"]] or its        # an all-empty panel takes the others' range
            lo, hi = min(i["lo"] for i in full), max(i["hi"] for i in full)
            if its[0]["symmetric"]:
                m = max(abs(lo), abs(hi))
                lo, hi = -m, m
            for i in its:
                i["lo"], i["hi"] = lo, hi
    if req.get("contours"):                 # each panel's lines on its final range (a class panel gets none)
        for it in items:
            if it is not None:
                it["lines"] = CT.map_lines(it["plane"], it["field"], (it["lo"], it["hi"]), it["log"], it["cmap"],
                                           detail=req.get("contour_detail", CT.DETAIL))
    return items


def quantity(it: dict) -> tuple:
    """What a grid panel shows, for its colour range, colour bar and name: (field -- a per-particle scalar with its
    dataset, grids.field_key --, component, family of velocity derivatives: '' / 'mean' / 'stream')."""
    return G.field_key(it["output"], it["field"]), it["component"], it.get("family", "")


def panel_names(it: dict) -> tuple[str, str, str, str]:
    """(field label, component text, who, when) of a panel; the label says the velocity derivatives' family
    (grids.field_label, the item's 'qualify')."""
    o, name, comp = it["output"], it["field"], it["component"]
    label = G.field_label(o, name, it.get("family", ""), it.get("qualify"))
    ctext = G.component_suffix(comp)
    who = o.sim or o.dir.name
    when = f"z = {o.redshift:.2f}" if o.redshift is not None else (o.title.split(" · ")[1] if " · " in o.title else "")
    return label, ctext, who, when


def unit_text(it: dict) -> str:
    """' [km/s]': a panel's unit for its colour bar (grids.field_unit), '' for a pure number."""
    unit = G.field_unit(it["field"])
    return f" [{unit}]" if unit else ""


def type_tag(o) -> str:
    """What tells two runs apart in a panel's label: the estimator with a non-default prefix
    (grids.type_label: 'DTFE', 'PS-DTFE', 'PS-DTFE · ps_mw' -- the Type column's words, not the raw
    prefix 'output' that says nothing to a reader of the saved figure); the prefix for a bare object."""
    if hasattr(o, "files") and getattr(o, "prefix", ""):
        return G.type_label(o)
    return getattr(o, "prefix", "") or ""


def grid_differences(items: list) -> dict:
    """What differs between the panels: the sets of outputs, simulations, quantities and (who, when);
    'by_prefix' = the run has to be named: outputs of one snapshot (the prefix tells them apart), or
    two estimators in the grid (a DTFE panel next to a PS-DTFE one at another redshift said nothing)."""
    live = [it for it in items if it is not None]
    outs = {str(it["output"].root) for it in live}
    moments = {panel_names(it)[2:] for it in live}
    types = {type_tag(it["output"]) for it in live}
    return {"outs": outs, "sims": {panel_names(it)[2] for it in live},
            "quantities": {quantity(it) for it in live},
            "by_prefix": len(outs) > len(moments) or len(types) > 1}


def panel_label(it: dict, diff: dict) -> str:
    """The short text inside a panel: only what differs between the panels (the redshift, the simulation
    when several, the field when several, the run -- its estimator and prefix -- when two runs of one
    snapshot or two estimators are shown)."""
    label, ctext, who, when = panel_names(it)
    o = it["output"]
    tag = f" · {type_tag(o)}" if diff["by_prefix"] and type_tag(o) else ""
    parts = []
    if len(diff["outs"]) > 1:
        parts.append((f"{who} · " if len(diff["sims"]) > 1 else "") + (when or who) + tag)
    if len(diff["quantities"]) > 1:
        parts.append(label + ctext)
    return "\n".join(parts) or (when or who)


def grid_label(it: dict, diff: dict, numbered: bool = False) -> str:
    """A panel's label on screen and inside a saved figure's panel: panel_label, and a nested zoom's magnification of
    the whole slice ('×9'); 'numbered' (the screen) starts it with the step's number, its row in the table."""
    text = panel_label(it, diff)
    if numbered and "zoom_step" in it:
        text = f"{it['zoom_step'] + 1} · {text}"
    if it.get("zoom_step"):
        u0, u1 = it["region"][:2]
        how = {"point": " · points", "exact": " · exact", "magnified": " · magnified",
               "pending": " · magnified, evaluating…" if numbered else " · magnified"}.get(it.get("zoom_shown") or "", "")
        text += f"\n×{1.0 / max(u1 - u0, 1e-12):.3g}" + how
    return text


def zoom_pairs(req: dict, items: list) -> list:
    """The nested zoom's links (items in cells, grid_items'): per panel that shows a square of the one before it,
    (the cell of the one before, its own cell, the square as fractions of the panel before (x0, x1, y0, y1; y upward),
    where it sits from there: 'right', 'left', 'below' or 'above'). None of an empty panel."""
    z = req.get("zoom")
    if not z:
        return []
    order, cols = z["order"], req["cols"]
    out = []
    for k in range(1, len(order)):
        a, b = items[order[k - 1]], items[order[k]]
        if a is None or b is None:
            continue
        pu0, pu1, pv0, pv1 = a["region"]
        u0, u1, v0, v1 = b["region"]
        sq = ((u0 - pu0) / (pu1 - pu0), (u1 - pu0) / (pu1 - pu0), (v0 - pv0) / (pv1 - pv0), (v1 - pv0) / (pv1 - pv0))
        (ra, ca), (rb, cb) = divmod(order[k - 1], cols), divmod(order[k], cols)
        side = "right" if cb > ca else "left" if cb < ca else "below" if rb > ra else "above"
        out.append((order[k - 1], order[k], sq, side))
    return out


def zoom_lines(sq, side: str) -> list:
    """The two lines from a square (fractions of its panel, y upward) to the panel that shows it, the outer corners
    joined (they never cross the square): [((x, y) on the square's panel, (x, y) on the next one, in its fractions)]."""
    x0, x1, y0, y1 = sq
    return {"right": [((x1, y1), (0.0, 1.0)), ((x1, y0), (0.0, 0.0))],
            "left": [((x0, y1), (1.0, 1.0)), ((x0, y0), (1.0, 0.0))],
            "below": [((x0, y0), (0.0, 1.0)), ((x1, y0), (1.0, 1.0))],
            "above": [((x0, y1), (0.0, 0.0)), ((x1, y1), (1.0, 0.0))]}[side]


def grid_zoom_links(req: dict, items: list, max_tile: int = 1024) -> dict | None:
    """The nested zoom's squares and lines over grid_tiles' picture, in its image pixels (y down):
    {'rects': [(x0, y0, x1, y1)], 'lines': [(xa, ya, xb, yb)], 'tiles': [(x0, y0, T, T)] of the panels (a drag
    stays inside one)}; None without a nested zoom."""
    if not req.get("zoom"):
        return None
    T, _tiles = _grid_tile(req, items, max_tile)
    gap, cols = grid_gap(req, T), req["cols"]

    def px(cell, fx, fy):
        r, c = divmod(cell, cols)
        return c * (T + gap) + fx * T, r * (T + gap) + (1.0 - fy) * T
    rects, lines = [], []
    for a, b, sq, side in zoom_pairs(req, items):
        x0, y1 = px(a, sq[0], sq[2])
        x1, y0 = px(a, sq[1], sq[3])
        rects.append((x0, y0, x1, y1))
        for fa, fb in zoom_lines(sq, side):
            lines.append(px(a, *fa) + px(b, *fb))
    tiles = [(divmod(cell, cols)[1] * (T + gap), divmod(cell, cols)[0] * (T + gap), T, T)
             for cell in req["zoom"]["order"] if items[cell] is not None]
    return {"rects": rects, "lines": lines, "tiles": tiles, "T": T, "gap": gap}


def draw_zoom_links_mpl(fig, axes, req: dict, items: list, lw: float):
    """The nested zoom's squares and lines in the saved figure: black, a white edge where they cross a map."""
    from matplotlib import patheffects as pe
    from matplotlib.patches import ConnectionPatch, Rectangle
    cols = req["cols"]
    halo = [pe.withStroke(linewidth=2.6 * lw, foreground="white", alpha=0.85)]
    for a, b, sq, side in zoom_pairs(req, items):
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


def draw_zoom_links_px(ax, links: dict, lw: float = 1.0):
    """grid_zoom_links' squares and lines on a full-resolution save's overlay (axes in the picture's pixels, y down)."""
    from matplotlib import patheffects as pe
    from matplotlib.patches import Rectangle
    halo = [pe.withStroke(linewidth=2.6 * lw, foreground="white", alpha=0.85)]
    for x0, y0, x1, y1 in links["rects"]:
        r = Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="black", lw=lw, zorder=6)
        r.set_path_effects(halo)
        ax.add_patch(r)
    for xa, ya, xb, yb in links["lines"]:
        ln, = ax.plot([xa, xb], [ya, yb], color="black", lw=lw, zorder=6, solid_capstyle="butt")
        ln.set_path_effects(halo)


def panel_overlay(it: dict, axis: int, n0: float, n1: float) -> dict:
    """A grid panel's voids (it['voids']: explore_voids' set of its own catalogue's rows, the shape chosen) in the
    panel's pixels (n0 x n1 over its extent): grids.void_overlay's circles, dashed, ellipses and marks; all empty
    without a catalogue or in 2D."""
    v = it.get("voids")
    o = it["output"]
    if not v or o.dim != 3:
        return G.void_overlay(None, axis, 0.0, it["rest"], (0, 0), (1, 1), n0, n1, 0.5)
    pos = float(o.lo[axis] + (it["idx"] + 0.5) * o.length[axis] / o.n)
    e = it["ext"]
    return G.void_overlay(v, axis, pos, it["rest"], (e[0], e[2]), (e[1], e[3]), n0, n1,
                          0.5 * float(o.length[axis]) / float(o.n), v.get("periodic", True))


def _grid_tile(req: dict, items: list, max_tile: int):
    """grid_tiles' tile size T and each shown panel's (item, x0, y0) offset in the picture."""
    sizes = [it["img"].shape[0] for it in items if it is not None]
    if not sizes:
        return 0, []
    T = min(max(sizes), max_tile)                   # grid_tiles' tile size and gaps
    gap = grid_gap(req, T)
    return T, [(it, (k % req["cols"]) * (T + gap), (k // req["cols"]) * (T + gap))
               for k, it in enumerate(items) if it is not None]


def grid_tile_circles(req: dict, items: list, max_tile: int = 1024) -> tuple[list, list, list]:
    """The outlines over grid_tiles' picture: (solid, dashed, clips) in its image pixels -- the solid ones circles
    [(x, y, rx, ry, row)] or the ellipsoids' sections [(x, y, rx, ry, angle, row)] -- each panel's offset by its tile
    and clipped to it (clips: one (x0, y0, w, h) per outline, the solid ones first, then the dashed ones)."""
    T, tiles = _grid_tile(req, items, max_tile)
    solid, dashed, clip_s, clip_d = [], [], [], []
    for it, x0, y0 in tiles:
        ov = panel_overlay(it, req["axis"], T, T)
        for o in ov["circles"] + ov["ellipses"]:
            solid.append((x0 + o[0], y0 + o[1]) + tuple(o[2:]))
            clip_s.append((x0, y0, T, T))
        for x, y, rx, ry, row in ov["dashed"]:
            dashed.append((x0 + x, y0 + y, rx, ry, row))
            clip_d.append((x0, y0, T, T))
    return solid, dashed, clip_s + clip_d


def grid_tile_marks(req: dict, items: list, max_tile: int = 1024) -> tuple[list, list]:
    """The voids' centre marks (drawn as their ellipsoids) over grid_tiles' picture, in its image pixels, each panel's
    offset by its tile: (marks [(x, y, row, own)], their clips)."""
    T, tiles = _grid_tile(req, items, max_tile)
    marks, clips = [], []
    for it, x0, y0 in tiles:
        for x, y, row, own in panel_overlay(it, req["axis"], T, T)["marks"]:
            marks.append((x0 + x, y0 + y, row, own))
            clips.append((x0, y0, T, T))
    return marks, clips


def grid_tile_contours(req: dict, items: list, max_tile: int = 1024) -> tuple[list, list, dict | None]:
    """The panels' contour lines over grid_tiles' picture: (pieces, colours, shared) -- one (k, 2, 2) array of the
    picture's pixels per level of every panel (each panel's lines scaled to its tile and offset by it: they lie
    inside it), the levels' colours."""
    cols = req["cols"]
    sizes = [it["img"].shape[0] for it in items if it is not None]
    if not sizes:
        return [], [], None
    T = min(max(sizes), max_tile)                   # grid_tiles' tile size and gaps
    gap = grid_gap(req, T)
    segs, colours, levels = [], [], []
    for k, it in enumerate(items):
        lines = it.get("lines") if it is not None else None
        if not lines:
            continue
        r, c = divmod(k, cols)
        y0, x0 = r * (T + gap), c * (T + gap)
        n0, n1 = lines["shape"]
        for s, rgba in zip(CT.image_segments(lines, T / n0, T / n1), lines["colours"]):
            segs.append(s + np.array([x0, y0], dtype=np.float64) if s.size else s)
            colours.append(rgba)
        levels.append(lines)
    same = bool(levels) and all(np.array_equal(ln["levels"], levels[0]["levels"]) for ln in levels)
    return segs, colours, levels[0] if same else None


def grid_tiles(req: dict, items: list, max_tile: int = 1024) -> tuple[np.ndarray, list, tuple | None]:
    """The screen's picture: every panel coloured straight to pixels (colorize, the single map's way) and
    tiled, thin white gaps unless merged, resampled to one tile size (nearest)."""
    rows, cols, clip = req["rows"], req["cols"], req["clip"]
    sizes = [it["img"].shape[0] for it in items if it is not None]
    T = min(max(sizes), max_tile)
    gap = grid_gap(req, T)
    out = np.full((rows * T + gap * (rows - 1), cols * T + gap * (cols - 1), 3), 255, dtype=np.uint8)
    diff = grid_differences(items)
    labels = []
    for k, it in enumerate(items):
        r, c = divmod(k, cols)
        y0, x0 = r * (T + gap), c * (T + gap)
        if it is None:
            out[y0:y0 + T, x0:x0 + T] = 238
            continue
        img = it["img"]
        if it.get("hires"):                           # a 4096^2 plane on a 1024 tile: its block means
            img = _shrink(img, T, it["field"])
        if img.shape[0] != T or img.shape[1] != T:    # resample first, colour T^2 pixels, not the whole plane
            ri = (np.arange(T) * img.shape[0]) // T
            ci = (np.arange(T) * img.shape[1]) // T
            sub = img[ri][:, ci]
            if it["log"]:                             # the full plane's floor for the empty cells (colorize's
                pos = img[img > 0]                    # own would be the sample's): the full plane's pixels
                sub = np.where(sub > 0, sub, pos.min() if pos.size else 1.0)
            img = sub
        rgb, _ = G.colorize(img, it["cmap"], log=it["log"], clip=(clip, 100 - clip),
                            symmetric=it["symmetric"], vrange=(it["lo"], it["hi"]))
        out[y0:y0 + T, x0:x0 + T] = rgb
        labels.append((x0 + 8, y0 + 8, grid_label(it, diff, numbered=True)))
    bar = None
    if len(diff["quantities"]) == 1 and (req["shared"] or req["merged"] or len(diff["outs"]) == 1):
        it0 = next(it for it in items if it is not None)
        label, ctext, _w, _t = panel_names(it0)
        bar = (it0["cmap"], (it0["lo"], it0["hi"]), ("log₁₀ " if it0["log"] else "") + label + ctext + unit_text(it0),
               it0["log"])
    return out, labels, bar


def grid_unit(items: list, unit: str) -> tuple[str, str]:
    """(the figure grid's axes unit, a note when it is not the one asked for): Mpc/h only when the h of EVERY panel's
    box is known, else Mpc in every panel, said (not one panel in Mpc alone, unsaid,
    beside panels in Mpc/h); the remembered choice stays Mpc/h for the outputs that know h."""
    if unit != "mpc_h" or all(G.hubble(it["output"]) for it in items if it is not None):
        return unit, ""
    return "mpc", "the h of a panel's box is not known: the axes are in Mpc"


def grid_suptitle(req: dict, items: list, position: str | None = None) -> str:
    """The figure grid's own title, what Save figure… writes above the panels: merged, what every panel shares (the
    quantity, the simulation) and the slice; else the slice alone ('' for 2D panels). 'position' in place of the
    request's (the map's 'z = 32.50 Mpc'): a saved figure's in its axes' unit."""
    diff = grid_differences(items)
    pdim = next((it["output"].dim for it in items if it), 3)
    where = f" ({req['position'] if position is None else position})" if req.get("position") else ""
    slice_text = f"slice normal to {_ex.AXES[req['axis']]} at {100 * req['rel']:.0f}% of the box{where}" if pdim == 3 else ""
    if not (req["merged"] or req.get("zoom")):
        return slice_text
    head = []
    if len(diff["quantities"]) == 1:
        label, ctext, _w, _t = panel_names(next(i for i in items if i))
        head.append(label + ctext)
    if len(diff["sims"]) == 1:
        head.append(next(iter(diff["sims"])))
    if slice_text:
        head.append(slice_text)
    return "   ·   ".join(head)


def grid_figure(req: dict, items: list, dpi: float = 200.0, opts: dict | None = None):
    """The full matplotlib figure (what Save figure… writes): axes in Mpc, per-panel titles and colour bars, or
    -- merged -- touching panels with inside labels and the bars in one column at the right, one per
    quantity."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    o_ = FS.options(opts)
    o_["unit"], _note = grid_unit(items, o_["unit"])    # one unit in every panel
    rows, cols, merged, axis = req["rows"], req["cols"], req["merged"], req["axis"]
    zoom = bool(req.get("zoom")) and not merged
    fs = float(o_["font_scale"])
    bare = o_["margins"] == "none"          # the panels fill the figure: no title, axes or colour bars
    bars_on = o_["colorbar"] and not bare
    # panels touching on a gridspec of fixed margins (no tight_layout); a nested zoom's apart, the gaps for its lines,
    # each panel with its own axes (its own square of the box) and the colour bars in one column at the right
    tile = merged or bare or zoom
    gap = (ZOOM_GAP if bare else ZOOM_GAP_AXES) if zoom else 0.0     # between two panels, as a fraction of one
    if tile:                                # cells shaped like the data, no gap at wspace = hspace = 0
        e0 = next(i for i in items if i)["ext"]
        aspect = (e0[3] - e0[2]) / (e0[1] - e0[0]) if e0[1] > e0[0] and e0[3] > e0[2] else 1.0
        pw, ph = 4.2, 4.2 * float(np.clip(aspect, 0.25, 4.0))
        if bare:                             # (a nested zoom's: room for the panels' frames)
            ml = mr = mb = mt = 0.03 if zoom else 0.0
        else:                                # margins in inches: left, the bar column, bottom, top
            ml, mr, mb, mt = 0.75, (1.3 if bars_on else 0.2), 0.6, (0.55 if o_["title"] else 0.2)
        size_in = (pw * (cols + gap * (cols - 1)) + ml + mr, ph * (rows + gap * (rows - 1)) + mb + mt)
    else:
        size_in = (4.8 * cols, 4.2 * rows)
    fig = Figure(figsize=size_in, dpi=dpi)
    FigureCanvasAgg(fig)
    W, H = size_in
    if tile:
        left, right_edge, bottom, top = ml / W, 1.0 - mr / W, mb / H, 1.0 - mt / H
        gs = fig.add_gridspec(rows, cols, left=left, right=right_edge, bottom=bottom, top=top, wspace=gap, hspace=gap)
        axes = gs.subplots(sharex=merged, sharey=merged, squeeze=False)
    else:
        axes = fig.subplots(rows, cols, squeeze=False)
    diff = grid_differences(items)
    shown = 0
    bars: dict = {}                         # merged: (field, component) -> the first panel's image, in order
    for k, it in enumerate(items):
        ax = axes[k // cols][k % cols]
        if it is None:
            ax.set_axis_off()
            continue
        shown += 1
        o = it["output"]
        um, _note = FS.unit_map(o, it["rest"], o_["unit"], G.hubble(o) if o_["unit"] == "mpc_h" else None)
        e = um.ext(it["ext"])
        data = it["plane"].T
        if it["log"]:
            data = np.log10(np.where(data > 0, data, np.nan))
        hi = it["hi"] if it["hi"] > it["lo"] else it["lo"] + 1.0
        im = ax.imshow(data, origin="lower", extent=e, cmap=G.mpl_cmap(it["cmap"]), vmin=it["lo"], vmax=hi,
                       aspect="equal", interpolation="nearest")
        lines = it.get("lines")
        if lines:                           # the panel's contour lines, as on screen
            n0, n1 = lines["shape"]
            G.draw_contours_mpl(ax, lines["segments"], lines["colours"],
                                lambda ij, e=e, n0=n0, n1=n1: np.column_stack(
                                    [e[0] + (ij[:, 0] + 0.5) / n0 * (e[1] - e[0]),
                                     e[2] + (ij[:, 1] + 0.5) / n1 * (e[3] - e[2])]), lw=CT.LINE_WIDTH_PT)
            ax.set_xlim(e[0], e[1])
            ax.set_ylim(e[2], e[3])
        if it.get("voids") and o_["voids"]:  # the panel's own voids, as on screen (one pixel per unit of the axes)
            ov = panel_overlay(it, axis, e[1] - e[0], e[3] - e[2])
            G.draw_void_overlay_mpl(ax, {
                "circles": [(e[0] + x, e[3] - y, rx, k) for x, y, rx, _ry, k in ov["circles"]],
                "dashed": [(e[0] + x, e[3] - y, rx, k) for x, y, rx, _ry, k in ov["dashed"]],
                "ellipses": [(e[0] + x, e[3] - y, rx, ry, -a, k) for x, y, rx, ry, a, k in ov["ellipses"]],
                "marks": [(e[0] + x, e[3] - y, k, own) for x, y, k, own in ov["marks"]]})
        label, ctext, who, when = panel_names(it)
        if bare and zoom:                   # no axes, but each panel framed (its lines end on the frame)
            ax.set_xticks([])
            ax.set_yticks([])
        elif bare:
            ax.set_axis_off()
        else:
            FS.style_axes(ax, o_, (_ex.AXES[it["rest"][0]], _ex.AXES[it["rest"][1]]), um.name, fontsize=8 * fs,
                          ticksize=7 * fs)
        tag = f" · {type_tag(o)}" if diff["by_prefix"] and type_tag(o) else ""
        if tile:
            if (merged or zoom) and bars_on:
                bars.setdefault(quantity(it), (im, it))
            if o_["panel_titles"]:
                ax.text(0.03, 0.97, grid_label(it, diff), transform=ax.transAxes, va="top", ha="left",
                        fontsize=8 * fs, color="white", bbox=dict(facecolor="black", alpha=0.45, edgecolor="none",
                                                                  pad=2))
        else:
            if o_["panel_titles"]:
                ax.set_title(f"{label}{ctext}\n{who}" + (f" · {when}" if when else "") + tag, fontsize=9 * fs)
            if bars_on:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                if o_["colorbar_label"]:
                    cb.set_label(("log₁₀ " if it["log"] else "") + label + ctext + unit_text(it), fontsize=8 * fs)
                cb.ax.tick_params(labelsize=7 * fs)
                G.mark_levels_mpl(cb, lines, it["lo"], hi, CT.LINE_WIDTH_PT)
                if it["cmap"] == G.WEB_CMAP:
                    G.class_colorbar_mpl(cb, o.dim)
    auto = shown = grid_suptitle(req, items)
    first = next((it["output"] for it in items if it is not None), None)
    if o_["unit"] != "mpc" and req.get("position_at") and first is not None:
        # the slice position in the axes' unit, converted with the first panel's box (its h, its cells)
        a, v = req["position_at"]
        val, name = FS.position(first, a, v, o_["unit"], G.hubble(first) if o_["unit"] == "mpc_h" else None)
        shown = grid_suptitle(req, items, f"{_ex.AXES[a]} = {val:.2f} {name}")
    if bare:
        pass                                # nothing around the panels
    elif merged or zoom:
        # merged: tick and axis labels on the outer edges only -- of the panels DRAWN: an empty panel in the bottom
        # row (three outputs in a 2 x 2) must not leave its column without an x axis. A nested zoom's panels keep
        # their own: each shows another part of the box
        drawn = [[axes[r][c].axison for c in range(cols)] for r in range(rows)]
        for r in range(rows):
            for c in range(cols):
                ax = axes[r][c]
                if not ax.axison or zoom:
                    continue
                lowest = not any(drawn[rr][c] for rr in range(r + 1, rows))
                leftmost = not any(drawn[r][cc] for cc in range(c))
                ax.tick_params(labelbottom=lowest and o_["tick_labels"], labelleft=leftmost and o_["tick_labels"])
                if not lowest:
                    ax.set_xlabel("")
                if not leftmost:
                    ax.set_ylabel("")
        n = len(bars)
        gap = (0.25 / H) if n > 1 else 0.0
        span = top - bottom
        h = (span - gap * (n - 1)) / max(n, 1)
        cb_x, cb_w = right_edge + 0.12 / W, 0.16 / W
        for i, (key, (im, it)) in enumerate(bars.items()):
            cax = fig.add_axes([cb_x, top - (i + 1) * h - i * gap, cb_w, h])
            cb = fig.colorbar(im, cax=cax)
            # the quantity's panels share its range, so its levels
            G.mark_levels_mpl(cb, it.get("lines"), it["lo"], it["hi"], CT.LINE_WIDTH_PT)
            label, ctext, _w, _t = panel_names(it)
            text = ("log₁₀ " if it["log"] else "") + label + ("\n" + ctext.strip(", ") if ctext else "") \
                + unit_text(it)
            if it["cmap"] == G.WEB_CMAP:
                G.class_colorbar_mpl(cb, it["output"].dim)
            size = 8 * fs * float(np.clip(h * H / 1.6, 0.6, 1.0))   # a short bar (many of them): smaller text
            if o_["colorbar_label"]:
                cb.set_label(text, fontsize=size)
            cb.ax.tick_params(labelsize=min(7 * fs, size))
        if o_["title"]:
            fig.suptitle(FS.title_text(o_, auto, shown), fontsize=9 * fs, y=1.0 - 0.17 / H)
    else:
        title = FS.title_text(o_, auto, shown) if o_["title"] else ""
        if title:
            fig.suptitle(title, fontsize=9 * fs, y=0.995)
        fig.tight_layout()
    if zoom:                                # the squares and the lines to the panels that show them
        draw_zoom_links_mpl(fig, axes, req, items, lw=1.0 * fs)
    FS.fit_width(fig, o_, o_["dpi"], relayout=None if tile else fig.tight_layout)
    return fig, shown


def grid_dpi(fig, req: dict, items: list, opts: dict) -> float:
    """The dpi to save the grid figure at: the options', or with 'match the data' the one at which the widest
    panel holds its plane pixel for pixel (figsave.match_dpi: panels too small for 72 dpi shrink the figure, the
    separate panels' tight_layout re-run). The panels are the figure's first rows x cols axes."""
    if not opts["match_data"]:
        return float(opts["dpi"])
    panels = fig.axes[:req["rows"] * req["cols"]]
    tile = req["merged"] or opts["margins"] == "none" or bool(req.get("zoom"))  # grid_figure's fixed margins
    return FS.match_dpi(fig, [(ax, it["img"].shape[1]) for ax, it in zip(panels, items) if it is not None],
                        relayout=None if tile else fig.tight_layout)


def grid_full_pixels(req: dict, items: list, opts: dict):
    """The grid at full resolution: (rgb, overlay or None) for figsave.write_pixels -- the screen's tiles (grid_tiles,
    the colours and ranges as shown) with each panel at the largest panel's own pixels instead of 1024 at most, the
    panels' contour lines as on screen, and each panel's void outlines over it, clipped to its tile."""
    sizes = [it["img"].shape[0] for it in items if it is not None]
    T = max(sizes)
    rgb, _labels, _bar = grid_tiles(req, items, max_tile=T)
    segs, colours, _shared = grid_tile_contours(req, items, max_tile=T)
    lines = any(np.size(s) for s in segs)
    solid, dashed, clips = grid_tile_circles(req, items, max_tile=T) if opts["voids"] else ([], [], [])
    marks, mark_clips = grid_tile_marks(req, items, max_tile=T) if opts["voids"] else ([], [])
    links = grid_zoom_links(req, items, max_tile=T)         # a nested zoom's squares and lines
    if not (solid or dashed or lines or marks or links):
        return rgb, None
    # figsave draws the circles (spheres of R_v, and the dashed ones) as it always did; grids the turned sections
    circles = [o for o in solid if len(o) == 5]
    ells = [o for o in solid if len(o) > 5]
    circle_clips = [c for o, c in zip(solid, clips) if len(o) == 5] + clips[len(solid):]
    ell_clips = [c for o, c in zip(solid, clips) if len(o) > 5]

    def overlay(ax):
        H, W = rgb.shape[:2]
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        if lines:                           # the panels' contour lines, in the picture's pixels (y down)
            G.draw_contours_mpl(ax, segs, colours, lambda xy: xy, lw=CT.LINE_WIDTH_PT)
        FS.draw_pixel_circles(ax, rgb.shape, circles, dashed, circle_clips)
        if ells or marks:
            G.draw_pixel_overlay(ax, ells, ell_clips, marks, mark_clips)
        if links:
            draw_zoom_links_px(ax, links, lw=max(1.0, T / 512))
    return rgb, overlay


class GridMixin:
    # ---------------------------------------------------------------- the figure grid (compare)
    def _grid_layout_changed(self, *_):
        self._grid_sync_rows()
        if self._grid_zoom_on() and self.current is not None:     # the nested zoom's new steps: the map too
            rows, cols = self.grid_dims()
            empty = [i for i in range(rows * cols) if self.grid_row(i) is None]
            hold, self._grid_shown_hold = getattr(self, "_grid_shown_hold", False), True
            try:
                for i in empty:
                    self.grid_set_row(i, self.current, self.field.currentData(), self.component.currentText())
            finally:
                self._grid_shown_hold = hold
        self._grid_zoom_header()
        if self._grid_shown:
            self.show_grid(True)

    def _grid_zoom_header(self):
        """The table's row numbers while the nested zoom is on: its steps, as numbered on the panels (they run around
        the grid, not in reading order)."""
        on = self._grid_zoom_on()
        self.grid_table.verticalHeader().setVisible(on)
        if on:
            self.grid_table.setVerticalHeaderLabels([str(i + 1) for i in range(self.grid_table.rowCount())])

    def grid_dims(self) -> tuple[int, int]:
        """The layout as (rows, columns)."""
        r, _x, c = (self.grid_layout.currentData() or "1x2").partition("x")
        return int(r), int(c)

    def grid_set_layout(self, rows: int, cols: int) -> bool:
        j = self.grid_layout.findData(f"{rows}x{cols}")
        if j >= 0:
            self.grid_layout.setCurrentIndex(j)
        return j >= 0

    def _grid_sync_rows(self):
        """One table row per panel of the layout (rows beyond it hidden, their choices kept); the output
        menus list every output known (a refresh keeps each row's choice by its root). Never recomposes
        by itself: the callers do, once."""
        rows, cols = self.grid_dims()
        want = rows * cols
        while self.grid_table.rowCount() < max(want, self.grid_table.rowCount()):
            self._grid_make_row(self.grid_table.rowCount())
        hold, self._grid_shown_hold = getattr(self, "_grid_shown_hold", False), True
        try:
            self._grid_sync_rows_inner(want)
        finally:
            self._grid_shown_hold = hold
        self._grid_update_merge()

    def _grid_sync_rows_inner(self, want: int):
        for i in range(self.grid_table.rowCount()):
            self.grid_table.setRowHidden(i, i >= want)
            self._grid_row_sims(i)

    def _grid_make_row(self, i: int):
        self.grid_table.insertRow(i)
        for c in range(len(_ex.GRID_COLS)):
            w = QComboBox()
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(6 if c < _ex._C_FLD else 8)
            self.grid_table.setCellWidget(i, c, w)
        cw = self.grid_table.cellWidget
        cw(i, _ex._C_SIM).currentIndexChanged.connect(lambda _j, i=i: self._grid_row_snaps(i))
        cw(i, _ex._C_SNAP).currentIndexChanged.connect(lambda _j, i=i: self._grid_row_types(i))
        cw(i, _ex._C_TYPE).currentIndexChanged.connect(lambda _j, i=i: self._grid_type_picked(i))
        cw(i, _ex._C_FLD).currentIndexChanged.connect(lambda _j, i=i: self._grid_components_changed(i))
        cw(i, _ex._C_CMP).currentIndexChanged.connect(lambda _j, i=i: (self._grid_row_tips(i), self._grid_row_edited()))

    def _grid_type_picked(self, i: int):
        """The user chose a row's Type: remembered apart from the menu, so a rebuild's fallback (a snapshot
        without that run) never replaces the choice and stepping back to one that has it brings it back.
        Rebuilds block the menu's signals, so only a user's pick lands here."""
        typ = self.grid_table.cellWidget(i, _ex._C_TYPE)
        if typ.currentData():
            self._grid_type_pref[i] = (typ.currentData(Qt.UserRole + 1), typ.currentData(Qt.UserRole + 2), typ.currentData())
        self._grid_fields_changed(i, keep_field=True)

    def _grid_row_tips(self, i: int):
        """Each cell menu's tooltip = its full text: the five columns share the pane, and a closed Type menu
        clips 'PS-DTFE · ps_vwsh' to the estimator -- the part that tells two runs apart. Type adds the root."""
        for c in range(len(_ex.GRID_COLS)):
            w = self.grid_table.cellWidget(i, c)
            if w is None:
                continue
            tip = w.currentText()
            if c == _ex._C_TYPE and w.currentData():
                tip += f"\n{w.currentData()}.*"
            w.setToolTip(tip)

    @staticmethod
    def _grid_snap_key(o):
        """The Redshift menu's key of an output: the snapshot number in a simulation (a folder whose name
        gives none: the folder itself, so two renamed snapdirs never share one '(?)' entry)."""
        cached = getattr(o, "_grid_key", None)
        if cached is not None:
            return cached
        if o.sim:
            key = o.snap if o.snap is not None else str(o.dir)
        else:
            f = (G.sidecar(o.root) or {}).get("input_file")
            key = str(Path(f).expanduser().resolve()) if f else str(o.dir)
        o._grid_key = key
        return key

    def _grid_row_sims(self, i: int):
        """Row i's Simulation menu: the simulations in natural order, then the custom snapshots and the
        opened files; '—' leaves the panel blank. Keeps the row's choice, and (a refresh) its exact output."""
        sim, typ = self.grid_table.cellWidget(i, _ex._C_SIM), self.grid_table.cellWidget(i, _ex._C_TYPE)
        keep, keep_root = sim.currentData(), typ.currentData()
        kept = self._by_root.get(keep_root or "")
        if kept is not None:                    # a refresh re-lists an opened file under its simulation or the
            keep = self._group(kept)            # custom snapshots: the row follows its output, not its old group
        outs = [o for _, o in self.outputs]
        sim.blockSignals(True)
        sim.clear()
        sim.addItem("—", _ex.GRID_NONE)
        for name in sorted({o.sim for o in outs if o.sim}, key=G.sim_sort_key):
            sim.addItem(name, name)
        for group, text in ((_ex.GROUP_CUSTOM, "Custom snapshots"), (_ex.GROUP_OPENED, "Opened files")):
            if any(self._group(o) == group for o in outs):
                sim.addItem(text, group)
        j = sim.findData(keep) if keep else 0
        sim.setCurrentIndex(j if j >= 0 else 0)
        sim.blockSignals(False)
        self._grid_row_snaps(i, keep_root=keep_root)

    def _grid_row_snaps(self, i: int, keep_root: str | None = None):
        """Row i's Redshift menu for its simulation: the snapshots by redshift, earliest first (today
        last, the default), or the custom snapshots' and opened files' folders by name. Keeps the row's
        snapshot when the new simulation has it; 'keep_root' (a refresh, a fill) picks that output's."""
        sim, snap = self.grid_table.cellWidget(i, _ex._C_SIM), self.grid_table.cellWidget(i, _ex._C_SNAP)
        grp = sim.currentData()
        kept = self._by_root.get(keep_root or "")
        want = self._grid_snap_key(kept) if kept is not None else snap.currentData()
        outs = [o for _, o in self.outputs if grp and grp != _ex.GRID_NONE and self._group(o) == grp]
        snap.blockSignals(True)
        snap.clear()
        first: dict = {}
        for o in outs:
            first.setdefault(self._grid_snap_key(o), o)
        if grp in (_ex.GROUP_CUSTOM, _ex.GROUP_OPENED):
            keys = sorted(first, key=lambda k: (G.sim_sort_key(Path(k).name), k))
            labels = [Path(k).name for k in keys]
            depth = 1                           # two 'snapdir_099/combined_099.hdf5' read with as many parents as it takes
            while len(set(labels)) < len(labels) and depth < 8:
                depth += 1
                labels = [lab if Counter(labels)[lab] == 1 else "/".join(Path(k).parts[-depth:]) for lab, k in zip(labels, keys)]
            for key, lab in zip(keys, labels):
                snap.addItem(lab if len(set(labels)) == len(labels) else key, key)
                snap.setItemData(snap.count() - 1, key, Qt.ToolTipRole)
        else:                                   # snapshot numbers first, then the folders a number was not read from
            for key in sorted(first, key=lambda k: (isinstance(k, str), k if isinstance(k, int) else 0, str(k))):
                o = first[key]
                z = f"z = {o.redshift:.2f} " if o.redshift is not None else ""
                snap.addItem(z + (f"({key:03d})" if isinstance(key, int) else f"({Path(key).name})"), key)
                snap.setItemData(snap.count() - 1, f"snapshot {key:03d}" if isinstance(key, int) else str(key), Qt.ToolTipRole)
        j = snap.findData(want) if want is not None else -1
        if j < 0:                               # the default: the newest NUMBERED snapshot (today), not an unnumbered folder
            nums = [k for k in range(snap.count()) if isinstance(snap.itemData(k), int)]
            j = nums[-1] if nums else snap.count() - 1
        snap.setCurrentIndex(j)
        snap.setEnabled(snap.count() > 0)
        snap.blockSignals(False)
        self._grid_row_types(i, keep_root=keep_root)

    def _grid_row_types(self, i: int, keep_root: str | None = None):
        """Row i's Type menu: the outputs of its snapshot -- the standard DTFE, the phase-space run, other
        prefixes (grids.type_label; two runs with one label get their folder)."""
        sim, snap, typ = (self.grid_table.cellWidget(i, c) for c in (_ex._C_SIM, _ex._C_SNAP, _ex._C_TYPE))
        grp, key = sim.currentData(), snap.currentData()
        prev_prefix, prev_kind, prev_root = self._grid_type_pref.get(
            i, (typ.currentData(Qt.UserRole + 1), typ.currentData(Qt.UserRole + 2), typ.currentData()))
        outs = [o for _, o in self.outputs if grp and grp != _ex.GRID_NONE and key is not None
                and self._group(o) == grp and self._grid_snap_key(o) == key]
        outs.sort(key=lambda o: G.type_order(o, self._pref_prefix))
        labels = [G.type_label(o) for o in outs]
        dup = Counter(labels)
        if any(c > 1 for c in dup.values()):            # two runs of one name and estimator: their folders tell
            labels = [lab if dup[lab] == 1 else f"{lab} ({o.dir.name})" for lab, o in zip(labels, outs)]
            dup2 = Counter(labels)
            labels = [lab if dup2[lab] == 1 else f"{G.type_label(o)} ({o.dir})" for lab, o in zip(labels, outs)]
        typ.blockSignals(True)
        typ.clear()
        for o, lab in zip(outs, labels):
            typ.addItem(lab, str(o.root))
            k = typ.count() - 1
            typ.setItemData(k, o.prefix, Qt.UserRole + 1)
            typ.setItemData(k, G.estimator_label(o), Qt.UserRole + 2)
            typ.setItemData(k, str(o.root) + ".*", Qt.ToolTipRole)
        j = typ.findData(keep_root) if keep_root else -1
        if j < 0 and prev_root:
            j = typ.findData(prev_root)
        if j < 0 and prev_prefix and prev_kind:
            j = next((k for k, o in enumerate(outs) if o.prefix == prev_prefix and G.estimator_label(o) == prev_kind), -1)
        if j < 0 and prev_kind:
            j = next((k for k, o in enumerate(outs) if G.estimator_label(o) == prev_kind), -1)
        if j < 0 and prev_prefix:
            j = next((k for k, o in enumerate(outs) if o.prefix == prev_prefix), -1)
        if j < 0 and outs:
            j = self._preferred_prefix([o.prefix for o in outs])
        typ.setCurrentIndex(j)
        typ.setEnabled(typ.count() > 1)
        typ.blockSignals(False)
        self._grid_fields_changed(i, keep_field=True)

    def _grid_fields_changed(self, i: int, keep_field: bool = False):
        out, fld = self.grid_table.cellWidget(i, _ex._C_TYPE), self.grid_table.cellWidget(i, _ex._C_FLD)
        o = self._by_root.get(out.currentData() or "")
        keep = fld.currentData() if keep_field else None
        fld.blockSignals(True)
        fld.clear()
        if o is not None:
            for name in o.fields():
                fld.addItem(G.field_label(o, name), name)
        j = fld.findData(keep) if keep else -1
        fld.setCurrentIndex(j if j >= 0 else 0)
        fld.setEnabled(o is not None)
        fld.blockSignals(False)
        self._grid_components_changed(i, keep_component=keep_field)

    def _grid_components_changed(self, i: int, keep_component: bool = False):
        out, fld, cmp = (self.grid_table.cellWidget(i, c) for c in (_ex._C_TYPE, _ex._C_FLD, _ex._C_CMP))
        o = self._by_root.get(out.currentData() or "")
        name = fld.currentData()
        keep = cmp.currentText() if keep_component else None
        cmp.blockSignals(True)
        cmp.clear()
        if o is not None and name in o.fields():
            cmp.addItems(G.components(name, o.ncomp(name), o.dim))
        if keep and cmp.findText(keep) >= 0:
            cmp.setCurrentText(keep)
        cmp.setEnabled(cmp.count() > 1)
        cmp.blockSignals(False)
        self._grid_row_tips(i)
        self._grid_row_edited()

    def _grid_row_edited(self):
        self._grid_update_merge()
        if self._grid_shown:
            self.show_grid(True)

    def _grid_refresh_soon(self):
        """The shown grid again (a slice step, a colour change): a request to the worker, which serves
        only the latest one -- a held arrow key cannot pile up."""
        if self._grid_shown and not self._shut:
            self.show_grid(True)

    def _grid_merge_applicable(self) -> bool:
        """Every panel with an output comes from a box of one size along the shown axes (the merged axes and
        the shared colour bar need that); False when no panel has an output."""
        axis = self.axis.currentIndex()
        boxes = set()
        for pnl in self.grid_panels():
            if pnl is None:
                continue
            o = pnl[0]
            rest = [a for a in range(3) if a != axis] if o.dim == 3 else [0, 1]
            boxes.add((o.dim,) + tuple(round(float(v), 6) for v in np.r_[np.asarray(o.lo)[rest], np.asarray(o.length)[rest]]))
        return len(boxes) == 1

    def _grid_update_merge(self):
        """'merge the axes' is offered only for panels from boxes of one size, and not with the nested zoom (its
        panels show different squares, apart for the lines); merged, the shared range is implied."""
        zoom = self._grid_zoom_on()
        ok = self._grid_merge_applicable() and not zoom
        self.grid_merge.setEnabled(ok)
        tip_auto(self.grid_merge, _ex.GRID_MERGE_TIP if ok else
                 ("Greyed out: the nested zoom's panels show different parts of the box, apart for its lines. "
                  if zoom else "Greyed out: the panels come from boxes of different sizes. ") + _ex.GRID_MERGE_TIP)
        merged = ok and self.grid_merge.isChecked()
        self.grid_shared.setEnabled(not merged)
        user = getattr(self, "_grid_shared_user", None)
        if merged and user is None:             # forced on while merged; the user's own choice comes back after
            self._grid_shared_user = self.grid_shared.isChecked()
            self.grid_shared.blockSignals(True)
            self.grid_shared.setChecked(True)
            self.grid_shared.blockSignals(False)
        elif not merged and user is not None:
            self._grid_shared_user = None
            self.grid_shared.blockSignals(True)
            self.grid_shared.setChecked(bool(user))
            self.grid_shared.blockSignals(False)

    def _grid_merge_toggled(self, _on):
        self._grid_update_merge()
        if self._grid_shown:
            self.show_grid(True)

    def grid_row(self, i: int):
        """Panel i as (OutputSet, field, component), or None for an empty panel."""
        out, fld, cmp = (self.grid_table.cellWidget(i, c) for c in (_ex._C_TYPE, _ex._C_FLD, _ex._C_CMP))
        o = self._by_root.get(out.currentData() or "")
        if o is None or fld.currentData() is None:
            return None
        return o, fld.currentData(), cmp.currentText() or "value"

    def grid_set_row(self, i: int, o, field: str | None = None, component: str | None = None):
        """Row i = the output o (None: blank), its simulation, snapshot and type menus set to it, then
        the field and component when given (else the row's own, kept when o has them)."""
        sim, fld, cmp = (self.grid_table.cellWidget(i, c) for c in (_ex._C_SIM, _ex._C_FLD, _ex._C_CMP))
        hold, self._grid_shown_hold = getattr(self, "_grid_shown_hold", False), True
        try:                                    # held: the cascade's recomposes (the old field, the first component) wait
            if o is not None:
                self._grid_type_pref[i] = (o.prefix, G.estimator_label(o), str(o.root))
            else:
                self._grid_type_pref.pop(i, None)
            sim.blockSignals(True)
            j = sim.findData(self._group(o)) if o is not None else 0
            sim.setCurrentIndex(j if j >= 0 else 0)
            sim.blockSignals(False)
            self._grid_row_snaps(i, keep_root=str(o.root) if o is not None else None)
            if field is not None and fld.findData(field) >= 0:
                fld.blockSignals(True)
                fld.setCurrentIndex(fld.findData(field))
                fld.blockSignals(False)
                self._grid_components_changed(i)
            if component is not None and cmp.findText(component) >= 0:
                cmp.blockSignals(True)
                cmp.setCurrentText(component)
                cmp.blockSignals(False)
                self._grid_row_tips(i)
        finally:
            self._grid_shown_hold = hold
        self._grid_row_edited()                 # once, from the final state (nothing under a fill's own hold)

    def grid_panels(self) -> list:
        rows, cols = self.grid_dims()
        return [self.grid_row(i) for i in range(rows * cols)]

    def grid_fill(self, mode: str):
        """Fill the panels from the map: 'map' = this output, field and component in every panel;
        'redshifts' = this field at this simulation's snapshots that have it, the latest ones,
        oldest first."""
        o, name, comp = self.current, self.field.currentData(), self.component.currentText()
        if o is None or name is None:
            return
        rows, cols = self.grid_dims()
        n = rows * cols
        plan: list = []
        if mode == "redshifts":
            sims = [x for _t, x in self.outputs if self._group(x) == self._group(o) and name in x.fields()]
            if o.sim:                           # one output per snapshot: the map's prefix AND estimator
                same = [x for x in sims if x.prefix == o.prefix and G.estimator_label(x) == G.estimator_label(o)]
            else:                               # custom/opened runs: the series run into THIS folder with this estimator
                same = [x for x in sims if str(x.dir) == str(o.dir) and G.estimator_label(x) == G.estimator_label(o)]
            if len(same) > 1:                   # (a custom run's prefix is its name: X in two folders is one snapshot twice)
                sims = same
            sims.sort(key=lambda x: (self._snap_key(x) if x.sim else 0, str(x.root)))
            plan = [(x, name, comp) for x in sims[-n:]]
        elif mode == "fields":
            fields = list(o.fields())
            k = fields.index(name) if name in fields else 0
            fields = fields[k:] + fields[:k]
            plan = [(o, f, None) for f in fields[:n]]
        elif mode == "types":                   # this snapshot's outputs: DTFE, PS-DTFE, other prefixes
            outs = [x for _t, x in self.outputs if self._group(x) == self._group(o)
                    and self._grid_snap_key(x) == self._grid_snap_key(o) and name in x.fields()]
            order = lambda x: G.type_order(x, self._pref_prefix)      # noqa: E731
            outs.sort(key=order)
            # the map's own run first, then the other estimator's best (its default prefix, else the preferred
            # one), then the rest: plain type order would show 'output' beside ps_mw (an A/B run) while the map
            # is on ps_output -- the production run and the map's own run both dropped
            pick = [x for x in outs if self._same(x, o)]
            pick += [x for x in outs if G.estimator_label(x) != G.estimator_label(o)][:1]
            roots = {str(x.root) for x in pick}
            pick += [x for x in outs if str(x.root) not in roots]
            plan = [(x, name, comp) for x in sorted(pick[:n], key=order)]
        else:
            plan = [(o, name, comp)] * n
        with_signals = self._grid_shown
        hold, self._grid_shown_hold = getattr(self, "_grid_shown_hold", False), True
        try:
            for i in range(n):
                if i < len(plan):
                    self.grid_set_row(i, *plan[i])
                else:
                    self.grid_set_row(i, None)
        finally:
            self._grid_shown_hold = hold
        self._grid_update_merge()
        if with_signals:
            self.show_grid(True)

    def _same_as_map(self, o, name: str) -> bool:
        """A panel shows what the map shows (its colours and log tick then carry over): the same field, a
        per-particle scalar of the same dataset."""
        return name == self.field.currentData() and G.field_key(o, name) == G.field_key(self.current, name)

    def _grid_cmap(self, o, name: str) -> str:
        if self._same_as_map(o, name):
            return self.cmap.currentText()
        return "RdBu_r" if G.diverging(o, name, G.components(name, o.ncomp(name), o.dim)[0]) else \
            G.WEB_CMAP if name in G.WEB_FIELDS else \
            "magma" if name in ("density", "dispersion") else "viridis"

    def _grid_log(self, o, name: str) -> bool:
        return self.log.isChecked() if self._same_as_map(o, name) else G.log_default(o, name)

    def grid_request(self) -> dict | None:
        """Everything the grid needs, read from the widgets on the GUI thread: the panels with their colour
        rules, the slice (this map's axis and relative position), the range clip, the smoothing, the
        options. None when no panel has an output."""
        panels = self.grid_panels()
        if not any(panels) or self.current is None:
            return None
        cur = self.current
        rows, cols = self.grid_dims()
        axis, index = self.axis.currentIndex(), self.index.value()
        stack, at, k = self._grid_stack(axis), None, None
        if stack is not None:                   # the slice controls step through the stack's cells: the grid's cell
            k = index                           # holding its plane, for the other panels and the overlays
            index = XS.grid_index(cur, stack, k, axis)
            at = (axis, float(XS.position(stack, k, axis)))
        req = {"panels": [None if p is None else {"output": p[0], "field": p[1], "component": p[2],
                                                   "cmap": self._grid_cmap(p[0], p[1]),
                                                   "log": self._grid_log(p[0], p[1]),
                                                   "voids": self._panel_voids(p[0]),
                                                   "hires": self._grid_hires(p, stack, k) if stack else None}
                          for p in panels],
               "rows": rows, "cols": cols, "axis": axis, "contours": self.contours.isChecked(),
               "contour_detail": self.contour_detail.value(), "contour_layer": self.view.canvas.layer_size(),
               "ps_gradient": self.ps_gradient.currentData() or G.PS_GRADIENT_DEFAULT,
               "rel": 0.5 if cur.n <= 1 or cur.dim == 2 else index / (cur.n - 1),
               "index": index, "clip": self.clip.value(), "smooth": self.smooth.value(),
               "smooth3d": self.smooth3d.isChecked() and self.smooth3d.isEnabled() and self._grid_smooth3d(panels),
               "shared": self.grid_shared.isChecked(),
               "merged": self.grid_merge.isChecked() and self._grid_merge_applicable() and not self._grid_zoom_on(),
               # the nested zoom: the steps' cells and their squares (None: the middle third), how they are shown
               "zoom": self._grid_zoom_request(rows, cols, axis),
               "position": self.position.text() if cur.dim == 3 else "",
               # the same place as a number (Mpc, cells without a box): a saved title's in its unit
               "position_at": at or ((axis, float(cur.lo[axis] + (index + 0.5) * cur.length[axis] / cur.n))
                                     if cur.dim == 3 else None)}
        if req["zoom"] and req["zoom"]["kind"] != "view":
            self._grid_zoom_attach(req, at)
        return req

    def _grid_stack(self, axis: int):
        """The hi-res slice stack the map shows (its menu data), or None: none chosen, a point-evaluated plane, a 2D
        output, a stack that cannot be read."""
        data = self.pts_combo.currentData()
        if not XS.is_stack(data) or self.current is None or self.current.dim != 3:
            return None
        try:
            XS.cells(data, axis)
        except (OSError, ValueError, KeyError):
            return None
        return data

    def _grid_hires(self, p, stack, k: int) -> dict | None:
        """A panel of the map's own output shows the map's hi-res slice stack at its cell k, for a field the stack
        holds ({'data', 'k'}); any other panel (another output, a field it lacks) the grid's slice."""
        o, name = p[0], p[1]
        if not self._same(o, self.current):
            return None
        try:
            held = XS.FIELDS.get(name) in XS.open_stack(stack).fields
        except (OSError, ValueError, KeyError):
            held = False
        return {"data": stack, "k": int(k)} if held else None

    def _grid_smooth3d(self, panels) -> bool:
        """The panels of the map's field are smoothed one way: in 3D only when every one of them can be (a panel whose
        map is computed slice by slice -- a phase-space output's mean field from its velocity -- takes them all to 2D,
        rather than one panel in 2D beside the others in 3D under one colour range)."""
        name = self.field.currentData()
        grad = self.ps_gradient.currentData() or G.PS_GRADIENT_DEFAULT
        return all(not G.smooth3d_why(p[0], p[1], grad) for p in panels if p is not None and p[1] == name)

    def show_grid(self, on: bool):
        """The toggle: the panels as tiles in place of the map (the worker colours them, like the single
        map's slice), or the map back. Shown already, a new request replaces the tiles when it arrives."""
        if getattr(self, "_grid_shown_hold", False):
            return
        self.view.canvas.reset_view()           # the figure grid (or the map again): another picture
        if on and self._3d_shown:
            self.show_3d(False)                 # one picture in the right pane: the 3D view gives way
        if not on:
            if self._grid_shown:
                self._leave_grid()
                self.render()
            return
        if self.current is None:
            self.grid_toggle.blockSignals(True)
            self.grid_toggle.setChecked(False)
            self.grid_toggle.blockSignals(False)
            return
        if not self._grid_shown and not any(self.grid_panels()):
            self.grid_fill("map")               # turned on with nothing chosen: the map in every panel; shown and
        req = self.grid_request()               # every panel blanked by hand: the warning below, not a refill
        if req is None:
            self.grid_state.setText("⚠ no panel has an output (use a Fill button, or choose outputs in the table)")
            if self._grid_shown:
                self._leave_grid()
                self.render()
            else:
                self.grid_toggle.blockSignals(True)
                self.grid_toggle.setChecked(False)
                self.grid_toggle.blockSignals(False)
            return
        if not self._grid_shown:
            self._grid_shown = True
            self.grid_toggle.blockSignals(True)
            self.grid_toggle.setChecked(True)
            self.grid_toggle.blockSignals(False)
            self.grid_toggle.setText("Back to the map")
            self.view.streams.setVisible(False)     # the picture gets the height; a click lists no streams here
            self.view.readout.setText(" ")
            self._compare_sync()
        self._gz_schedule(req)                  # the nested zoom's squares to evaluate (point values, exact runs)
        if self._grid_busy:
            self._grid_pending = req                # only the latest request is served
            return
        self._threads()
        self._grid_emit(req)

    def _grid_emit(self, req: dict):
        """Send the grid's request to the slice worker, with its own progress dict (the busy line)."""
        req["progress"] = {"t0": time.monotonic()}
        self._grid_busy = True
        self._grid_inflight = req
        self._load_tick.start()
        self._to_render_grid.emit(req)

    def _grid_rendered(self, res: dict):
        self._grid_busy = False
        self._grid_inflight = None
        if self._grid_pending is not None:
            req, self._grid_pending = self._grid_pending, None
            self._grid_emit(req)
        self._load_progress()                       # the busy line follows what is in flight now
        if not self._grid_shown or self._shut:
            return
        req = res["request"]
        self._grid_title = res.get("title", "")
        self.view.canvas.setStyleSheet("")
        self.view.canvas.marker = None
        self.view.canvas.arrows = self.view.canvas.circles = self.view.canvas.dashed = None
        self.view.canvas.extrema = None                 # the shown field's extrema: the map's alone
        self.view.canvas.crit = None                    # and its critical points
        self._flow_clear()                                          # the flow lines are the single map's
        self.view.canvas.labels = res["labels"]
        self.view.canvas.contours = res.get("contours") or None     # each panel's own contour lines (and the layer
        self.view.canvas.contour_layer = res.get("contour_layer")   # the worker stroked them on), counted
        self._contour_count(res.get("counts"))
        self.view.canvas.circles = res.get("circles") or None       # each panel's own voids
        self.view.canvas.dashed = res.get("dashed") or None
        self.view.canvas.circle_clips = res.get("clips") or None
        self.view.canvas.marks = res.get("marks") or None             # their centres (drawn as ellipsoids)
        self.view.canvas.mark_clips = res.get("mark_clips") or None
        self._grid_zoom_shown = res.get("links")                    # the nested zoom's squares, lines and tiles
        self.view.canvas.links = self._grid_zoom_shown
        self.view.canvas.axes = None                # tiles of several frames: the saved figure has the axes
        self.view.canvas.set_rgb(np.ascontiguousarray(res["rgb"]))
        bar = res["bar"]
        if bar is not None:                         # one quantity: its bar below, as the single map has
            cmap, vrange, label, log = bar
            shared = res.get("lines")
            self.view.colorbar.set(cmap, vrange, label, log,
                                   levels=(shared["levels"], shared["colours"]) if shared else None)
            self.view.colorbar.setToolTip(CT.describe(shared))
            self.view.colorbar.setVisible(True)
        else:                                       # several: the saved figure carries one bar per quantity
            self.view.colorbar.setVisible(False)
            self.view.colorbar.setToolTip("")
        self._grid_index = req["index"]
        n, rows, cols = res["shown"], req["rows"], req["cols"]
        pos = req["position"]
        self._title_make = None                     # the map's title function: not this title's
        zoom = bool(req.get("zoom"))
        self.view.title.setText(f"<b>{'Nested zoom' if zoom else 'Figure grid'}</b> {rows} × {cols} — "
                                f"{n} panel{'s' if n != 1 else ''}" + (f" — {pos}" if pos else ""))
        hires = [p for p in req["panels"] if p and p.get("hires")]
        hi_text = ""
        if hires:
            try:
                st = XS.open_stack(hires[0]["hires"]["data"])
                hi_text = (f"; {len(hires)} on the hi-res slice ({st.nu}×{st.nv} {XS.kind(st)})" if len(hires) < n
                           else f"; on the hi-res slice ({st.nu}×{st.nv} {XS.kind(st)})")
            except (OSError, ValueError, KeyError):
                hi_text = ""
        self.grid_state.setText(f"{n} panel{'s' if n != 1 else ''}" + (f" at {pos}" if pos else "") + hi_text
                                + ("; drag a square on a panel and the next one shows it" if zoom else "")
                                + "; ← → step the slice for every panel, the slider and the colours apply too; "
                                  "Save figure… makes the full figure (" + FS.describe(self.save_options) + ")")
        self.changed.emit()

    def _grid_failed(self, msg: str):
        self._grid_inflight = None
        self._load_progress()
        self.grid_state.setText(f"⚠ could not compose the grid: {msg}")
        if self._grid_pending is not None:          # a newer request waits (a panel was changed meanwhile): its
            req, self._grid_pending = self._grid_pending, None     # result decides whether the grid stays
            self._grid_emit(req)
            return
        self._grid_busy = False
        if self._grid_shown:                        # a panel that cannot be read: the map, not a stale picture
            self._leave_grid()
            self.render()

    def _leave_grid(self):
        self._grid_shown = False
        self._grid_pending = None
        self._gz_queue = []                     # (a square's run going ends in memory: the grid shows it again)
        self._gz_update_state()
        self.view.canvas.circle_clips = None
        self.view.canvas.links = self._grid_zoom_shown = None
        self.grid_toggle.blockSignals(True)
        self.grid_toggle.setChecked(False)
        self.grid_toggle.blockSignals(False)
        self.grid_toggle.setText("Show the grid")
        self.view.canvas.labels = None
        self.view.colorbar.setVisible(True)
        self.view.streams.setVisible(True)
        self._compare_sync()
        self.changed.emit()                     # the Explore menu's Figure Grid text follows

    # ---------------------------------------------------------------- the nested zoom
    def _grid_zoom_on(self) -> bool:
        w = getattr(self, "grid_zoom", None)            # (asked while the group is being built)
        return w is not None and w.isChecked()

    def _grid_zoom_rels(self, n: int, axis: int) -> list:
        """The squares of the steps (None: not chosen, the middle third); another slice axis is another plane: its
        squares start over."""
        if self._grid_zoom_axis != axis:
            self._grid_zoom_rel = {}
            self._grid_zoom_axis = axis
        return [None] + [self._grid_zoom_rel.get(k) for k in range(1, n)]

    def _grid_zoom_toggled(self, on: bool):
        """Ticked: the map in every panel, shown as the nested zoom; unticked: the grid as it was."""
        self.grid_zoom_reset.setEnabled(on)
        self.grid_zoom_kind.setEnabled(on)
        self._gz_controls()
        if not on:
            self._gz_queue = []
        else:
            self._gz_rearm()                            # exact runs: ticked with them chosen is asking for them
        self._grid_update_merge()
        self._grid_zoom_header()
        if on and self.current is not None:
            self.grid_fill("map")                       # (shows it when the grid is shown already)
            if not self._grid_shown:
                self.show_grid(True)
        elif self._grid_shown:
            self.show_grid(True)

    def grid_zoom_clear(self):
        """Every square back to the middle third of the panel before it."""
        self._grid_zoom_rel = {}
        self._gz_rearm()
        if self._grid_shown:
            self.show_grid(True)

    def grid_zoom_set(self, step: int, rel):
        """The square of the panel before step 'step' that step shows (fractions of that panel: a0, a1 along its
        horizontal axis, b0, b1 upward; made a square on its centre); the steps after it keep theirs, so they move
        along."""
        self._grid_zoom_rels(self.grid_dims()[0] * self.grid_dims()[1], self.axis.currentIndex())
        self._grid_zoom_rel[int(step)] = zoom_square(*rel)
        self._gz_rearm()                                # new squares: evaluated (an exact run asked about first)
        if self._grid_shown:
            self.show_grid(True)

    def _grid_zoom_drag(self, r0: int, c0: int, r1: int, c1: int):
        """A square dragged on the shown nested zoom (image pixels of two corners): the next panel shows it."""
        z = self._grid_zoom_shown
        if not z or not self._grid_shown:
            return
        rows, cols = self.grid_dims()
        T, gap = z["T"], z["gap"]
        cy, cx = (min(r0, r1) + max(r0, r1) + 1) / 2, (min(c0, c1) + max(c0, c1) + 1) / 2
        col, row = int(cx // (T + gap)), int(cy // (T + gap))
        x0, y0 = col * (T + gap), row * (T + gap)
        if not (0 <= row < rows and 0 <= col < cols and cx < x0 + T and cy < y0 + T):
            return                                      # in a gap
        order = zoom_order(rows, cols)
        step = order.index(row * cols + col)
        if step + 1 >= len(order):
            self.grid_state.setText("the last panel: no panel after it shows a square of it (a larger layout has more "
                                    "steps)")
            return
        clamp = lambda f: min(max(f, 0.0), 1.0)         # noqa: E731
        a0, a1 = clamp((min(c0, c1) - x0) / T), clamp((max(c0, c1) + 1 - x0) / T)
        b0, b1 = clamp(1.0 - (max(r0, r1) + 1 - y0) / T), clamp(1.0 - (min(r0, r1) - y0) / T)
        self.grid_zoom_set(step + 1, (a0, a1, b0, b1))

    def _grid_zoom_follow(self, prev: dict, req: dict) -> bool:
        """The map shows another field, component or output while the nested zoom is shown: every panel that showed
        the map's (output, field, component) shows the new one, the squares kept. False (the map comes back, as for
        any figure grid) when no panel showed it."""
        if not (self._grid_shown and self._grid_zoom_on() and prev):
            return False
        old = (prev.get("output"), prev.get("field"), prev.get("component"))
        rows, cols = self.grid_dims()
        hits = [i for i, p in enumerate(self.grid_row(i) for i in range(rows * cols))
                if p is not None and self._same(p[0], old[0]) and p[1] == old[1] and p[2] == old[2]]
        if not hits:
            return False
        hold, self._grid_shown_hold = getattr(self, "_grid_shown_hold", False), True
        try:
            for i in hits:
                self.grid_set_row(i, req["output"], req["field"], req["component"])
        finally:
            self._grid_shown_hold = hold
        self._grid_update_merge()
        self.show_grid(True)
        return True

    # ---------------------------------------------------------------- the nested zoom's squares evaluated again
    # As the map's own zoom (explore_zoom): point values through the running query server, or exact cell averages from
    # a run of the program on the square. A square is one evaluation of its output (every field at once), kept in the
    # zoom's memory under its key (the map's _memo_key: the output as on disk, the slice, the region, the resolution);
    # the squares run one after the other in step order. An exact run starts only on a request for it (choosing it,
    # a drag, Reset, Evaluate): stepping the slice or the redshift shows the squares magnified and starts none, as
    # choosing an output never starts the map's exact zoom. The evaluations are kept in their own store (_gz_store,
    # apart from the map's zoom memory): the squares of the zoom shown are never dropped, and a square once evaluated
    # runs again only on a request (no square is ever re-run by itself, whatever the memory).
    def _grid_zoom_request(self, rows: int, cols: int, axis: int) -> dict | None:
        """The request's 'zoom' (grid_items): the steps' cells and squares, and how the squares are shown ('kind':
        view, point, exact; 'res'; for the evaluated kinds every step's region as fractions of the box)."""
        if not self._grid_zoom_on():
            return None
        rels = self._grid_zoom_rels(rows * cols, axis)
        kind = self.grid_zoom_kind.currentData() or "view"
        zoom = {"order": zoom_order(rows, cols), "rel": rels, "kind": kind, "res": int(self.grid_zoom_res.value())}
        if kind != "view":
            zoom["regions"] = zoom_regions(rels)
        return zoom

    def _gz_job(self, p: dict, zoom: dict, k: int, axis: int, rel: float, at) -> dict:
        """Step k's evaluation for panel 'p': its output, slice, region (Mpc, or cells without a box) and memory key."""
        o, kind, res = p["output"], zoom["kind"], int(zoom["res"])
        rest = [a for a in range(3) if a != axis] if o.dim == 3 else [0, 1]
        idx = 0 if o.dim == 2 else int(round(rel * (o.n - 1)))
        u0, u1, v0, v1 = zoom["regions"][k]
        lo, ln = o.lo, o.length
        a0 = (lo[rest[0]] + u0 * ln[rest[0]], lo[rest[0]] + u1 * ln[rest[0]])
        a1 = (lo[rest[1]] + v0 * ln[rest[1]], lo[rest[1]] + v1 * ln[rest[1]])
        key = self._memo_key(o, axis, idx, a0, a1, res, kind == "exact")
        pos = None
        if o.dim == 3:                      # point values on the plane the panel shows: the hi-res slice's own
            pos = float(at[1]) if (p.get("hires") and at) else float(lo[axis] + (idx + 0.5) * ln[axis] / o.n)
            if kind == "point" and p.get("hires") and at:
                key = (("at", round(pos, 9)),) + key        # (exact last: start_server keeps the exact ones)
        return {"key": key, "kind": kind, "step": k, "output": o, "axis": axis, "index": idx, "rest": rest,
                "a0": a0, "a1": a1, "res": res, "pos": pos}

    def _grid_zoom_attach(self, req: dict, at):
        """Each zoomed step's evaluation from memory ('evaluated': its plane of the panel's field, the region it
        covers, its extent), else its job ('job') and whether it is on the way ('zoom_wait')."""
        zoom = req["zoom"]
        self._gz_current = set()
        for k, p in enumerate(req["panels"]):
            if k == 0 or p is None:
                continue
            job = self._gz_job(p, zoom, k, req["axis"], req["rel"], at)
            self._gz_current.add(job["key"])
            hit = self._gz_get(job["key"])
            if hit is not None:
                zreq, f = hit
                plane = self._zoom_plane(p["field"], p["component"], f, zreq)
                if plane is not None:
                    o, r = zreq["output"], zreq["rest"]
                    a0, a1 = zreq["a0"], zreq["a1"]
                    frac = lambda v, a: (float(v) - float(o.lo[a])) / float(o.length[a])     # noqa: E731
                    p["evaluated"] = {"plane": plane, "ext": [a0[0], a0[1], a1[0], a1[1]],
                                      "region": (frac(a0[0], r[0]), frac(a0[1], r[0]), frac(a1[0], r[1]),
                                                 frac(a1[1], r[1]))}
                    continue
                p["zoom_wait"] = False      # its evaluation has no values of this field: the square magnified
                p["zoom_why"] = "field"
                continue
            p["job"] = job
            why = self._gz_why(job)
            p["zoom_wait"] = why is None
            p["zoom_why"] = why

    def _gz_why(self, job: dict) -> str | None:
        """Why step job['step'] is not evaluated now (None: it is, or is waiting its turn)."""
        if self._gz_running is not None and job["key"] == self._gz_running["key"]:
            return None                     # on its way
        if job["key"] in self._gz_skip:
            return "skipped"
        if job["key"] in self._gz_ran and not self._gz_armed and job["key"] not in self._gz_allowed:
            return "dropped"                # evaluated before, no longer kept: again only on a request
        o = job["output"]
        if job["kind"] == "point":
            if self._server_running and self._same(self._server_output, o):
                return None
            if self._server_starting and self._same(self._server_output, o):
                return "loading"            # evaluated when it is loaded (_server_started shows the grid again)
            if not self._tess_note and self.tess_quick(o):
                # the map's own output, built already (or small): load it, as a click or a point zoom does; a load
                # that failed is not tried again by the squares (the Source line says why; its button retries)
                QTimer.singleShot(0, lambda: self.load_then(o, lambda: None))
                return "loading"
            return "server"
        if o.box is None:
            return "box"
        if not self._gz_armed and job["key"] not in self._gz_allowed:
            return "unasked"
        return None

    def _gz_get(self, key):
        """A square's evaluation kept: (its request, its fields), or None."""
        hit = self._gz_store.get(key)
        if hit is None:
            return None
        self._gz_store.move_to_end(key)
        return hit[0], hit[1]

    def _gz_put(self, key, zreq: dict, f):
        from explore_zoom import _fields_bytes
        self._gz_store[key] = (zreq, f, _fields_bytes(f))
        self._gz_store.move_to_end(key)
        self._gz_trim()

    def _gz_trim(self):
        """Drop the oldest evaluations of squares not shown now while they hold more than GZ_KEEP_BYTES (the squares
        of the nested zoom shown are kept whatever their size)."""
        cur = self._gz_current if self._grid_shown and self._grid_zoom_on() else set()
        old = [k for k in self._gz_store if k not in cur]
        held = sum(self._gz_store[k][2] for k in old)
        for k in old:
            if held <= GZ_KEEP_BYTES:
                break
            held -= self._gz_store.pop(k)[2]

    def _gz_rearm(self):
        """An explicit request for the squares (a drag, Reset, the kind or resolution chosen, Evaluate): the ones
        that failed or were declined are tried again, and the next request's exact runs may start."""
        self._gz_skip.clear()
        self._gz_note = ""
        self._gz_armed = True

    def _gz_schedule(self, req: dict):
        """The squares of the request still to evaluate, in step order (the one running not again); the next starts."""
        zoom = req.get("zoom")
        if not zoom or zoom.get("kind", "view") == "view":
            self._gz_queue = []
            self._gz_armed = False
            self._gz_current = set()
            self._gz_trim()
            self._gz_update_state()
            return
        run = self._gz_running["key"] if self._gz_running else None
        jobs, seen, whys = [], set(), Counter()
        for p in req["panels"]:
            if p is None:
                continue
            if p.get("zoom_why"):
                whys[p["zoom_why"]] += 1
            if "job" not in p or not p.get("zoom_wait"):
                continue
            j = p["job"]
            if j["key"] in seen or j["key"] == run:
                continue
            seen.add(j["key"])
            jobs.append(j)
        self._gz_trim()                         # (the squares shown now kept, older ones up to GZ_KEEP_BYTES)
        if self._gz_armed:
            self._gz_allowed = {j["key"] for j in jobs}     # the runs this request asked for (each starts once)
        self._gz_armed = False
        self._gz_queue = jobs
        self._gz_whys = whys
        self._gz_next()
        self._gz_update_state()

    def _gz_next(self):
        """Start the next square waiting (none while one runs; an exact one waits for the map's exact zoom)."""
        if self._gz_running is not None or self._shut:
            return
        while self._gz_queue:
            job = self._gz_queue[0]
            if job["kind"] == "exact" and self._exact_running:      # the map's exact zoom: after it (_exact_done)
                break
            self._gz_queue.pop(0)
            if self._gz_batch is None:
                self._gz_batch = {"done": 0, "secs": []}
            if self._gz_start_point(job) if job["kind"] == "point" else self._gz_start_exact(job):
                self._gz_tick.start()
                break
        self._gz_update_state()

    def _gz_start_point(self, job: dict) -> bool:
        o, axis, rest, res = job["output"], job["axis"], job["rest"], job["res"]
        if not (self._server_running and self._same(self._server_output, o)):
            return False
        a0, a1 = job["a0"], job["a1"]
        coords = [None, None, None]
        coords[axis] = np.array([job["pos"] if job["pos"] is not None else 0.0])
        coords[rest[0]] = a0[0] + (np.arange(res) + 0.5) / res * (a0[1] - a0[0])
        coords[rest[1]] = a1[0] + (np.arange(res) + 0.5) / res * (a1[1] - a1[0])
        if o.dim == 2:
            coords = coords[:2]
        zreq = {"output": o, "axis": axis, "index": job["index"], "rest": rest, "a0": a0, "a1": a1, "res": res,
                "coords": coords, "depth": 0, "stamp": self._file_stamp(o), "grid_zoom": job["key"]}
        log_pos = 0
        if self._server_log is not None:            # its progress lines: the server's log from here on
            try:
                log_pos = self._server_log.stat().st_size
            except OSError:
                pass
        self._gz_running = dict(job, t0=time.monotonic(), about=None, log_pos=log_pos)
        self._gz_ran.add(job["key"])
        self._gz_allowed.discard(job["key"])
        self._threads()
        self._to_zoom.emit(zreq)
        return True

    def _gz_start_exact(self, job: dict) -> bool:
        import shutil
        o = job["output"]
        plan = self.exact_zoom_plan(o, job["axis"], job["index"], job["rest"], job["a0"], job["a1"], job["res"])
        if plan["cmd"] is None:
            self._gz_skip.add(job["key"])
            self._gz_note = "⚠ exact cell averages: " + plan["note"]
            return False
        drop = lambda: shutil.rmtree(Path(plan["root"]).parent, ignore_errors=True)    # noqa: E731
        same = [j for j in self._gz_queue if j["kind"] == "exact" and self._same(j["output"], o)]
        cost = G.server_cost(plan["snapshot"], True) if plan.get("snapshot") else None
        if not self.heavy_ok("Exact zoom", "An exact zoom runs PS-DTFE over the whole snapshot again; it",
                             None if not cost else min(cost["single_gb"], cost["budget_gb"])):
            drop()
            self._gz_decline([job] + same, "exact cell averages not started: a DTFE run is going")
            return False
        est = self.exact_zoom_estimate(plan)
        if (est is not None and est["seconds"] > _ex.EXACT_CONFIRM_SECONDS and job["key"] not in self._gz_agreed
                and not self._confirm_exact(est, 1 + len(same))):
            drop()
            self._gz_decline([job] + same, "exact cell averages not started (Evaluate asks again)")
            return False
        self._gz_agreed.update([job["key"]] + [j["key"] for j in same])
        a0, a1 = plan["edges"]                          # the region as the run grids it
        zreq = {"output": o, "axis": job["axis"], "index": job["index"], "rest": job["rest"], "a0": a0, "a1": a1,
                "res": job["res"], "depth": 0, "exact": True, "cmd": plan["cmd"], "root": plan["root"],
                "grid": plan["grid"], "cache_dir": plan.get("cache_dir"), "stamp": self._file_stamp(o),
                "mass_weighted_map": bool(plan.get("mass_weighted_map")), "grid_zoom": job["key"]}
        self._gz_running = dict(job, t0=time.monotonic(), about=None if est is None else est["seconds"])
        self._gz_ran.add(job["key"])                    # (a run, once: again only on a request)
        self._gz_allowed.discard(job["key"])
        self._exact_running = True
        self._exact_worker.cancel_requested = False
        self.zoom_cancel_btn.setEnabled(True)
        self._threads()
        self._to_exact.emit(zreq)
        return True

    def _gz_decline(self, jobs: list, note: str):
        for j in jobs:
            self._gz_skip.add(j["key"])
        keys = {j["key"] for j in jobs}
        self._gz_queue = [j for j in self._gz_queue if j["key"] not in keys]
        self._gz_note = note

    def _grid_zoom_evaluated(self, zreq: dict, f):
        """A square's evaluation arrived (ZoomMixin._zoomed): into the zoom's memory, the grid again, the next one."""
        run = self._gz_running
        if zreq.get("exact"):
            self._exact_done()
        sec = None
        if run is not None and run["key"] == zreq["grid_zoom"]:
            sec = time.monotonic() - run["t0"]
            self._gz_running = None
        self._gz_put(zreq["grid_zoom"], dict(zreq, seconds=sec), f)
        if sec is not None:
            what = "exact cell averages" if zreq.get("exact") else "point values"
            self._gz_note = f"square {run['step'] + 1}: {what} in {sec:.1f} s"
            if self._gz_batch is not None:
                self._gz_batch["done"] += 1
                self._gz_batch["secs"].append(sec)
        if self._grid_shown and self._grid_zoom_on() and not self._shut:
            self.show_grid(True)                        # (schedules the next)
        else:
            self._gz_next()

    def _grid_zoom_job_failed(self, kind: str, msg: str) -> bool:
        """A failure of the square running (kind 'point': the point evaluator's, 'exact': the exact run's), else False:
        the map's own zoom's (the server answers in order: the map's zoom asked first fails first)."""
        run = self._gz_running
        if run is None or run["kind"] != kind:
            return False
        if kind == "point" and self._zoom_pending and not self._exact_running:
            return False
        if kind == "exact":
            self._exact_done()
        self._gz_running = None
        self._gz_skip.add(run["key"])
        if msg == "cancelled":                          # (ExactZoomWorker.CANCELLED)
            self._gz_decline(list(self._gz_queue), f"cancelled at square {run['step'] + 1}")
        else:
            self._gz_note = f"⚠ square {run['step'] + 1}: {msg}"
        if self._grid_shown and self._grid_zoom_on() and not self._shut:
            self.show_grid(True)                        # its label: magnified, not evaluating
        else:
            self._gz_next()
        return True

    def _grid_zoom_progress(self, text: str) -> bool:
        """The exact run's progress line, when the run is a square's (True: not the map's zoom line)."""
        run = self._gz_running
        if run is None or run["kind"] != "exact":
            return False
        m = re.search(r"partition (\d+) of (\d+)", text)
        if m and int(m.group(2)) > 0:
            run["frac"] = min(1.0, int(m.group(1)) / int(m.group(2)))
        eta = re.search(r"about ((?:\d+h\s*)?(?:\d+m\s*)?(?:\d+s)?) left", text)   # the program's ETA: '1h 2m 3s'
        if eta and eta.group(1).strip():
            h, m, sec = (re.search(r"(\d+)" + u, eta.group(1)) for u in ("h", "m", "s"))
            run["eta"] = (sum(int(g.group(1)) * f for g, f in ((h, 3600), (m, 60), (sec, 1)) if g),
                          time.monotonic())
        self._gz_update_state()
        return True

    def _gz_tick_update(self):
        """Every half second while a square is evaluated: a point evaluation's partitions from the server's log, the
        bar and the times."""
        run = self._gz_running
        if run is None:
            self._gz_tick.stop()
            self._gz_update_state()
            return
        if run["kind"] == "point" and self._server_log is not None:
            try:
                with open(self._server_log, "rb") as fh:
                    fh.seek(run.get("log_pos", 0))
                    text = fh.read().decode(errors="replace")
            except OSError:
                text = ""
            for line in text.splitlines():
                m = _ex._REQ_LINE.search(line)
                if m and int(m.group(2)) > 0:
                    k, n = int(m.group(1)), int(m.group(2))
                    run["frac"] = (k if m.group(3) is None else k - 1) / n
        self._gz_update_state()

    def _grid_zoom_kind_changed(self, *_):
        """Another way to show the squares, or another resolution: the grid again (an exact run asked about)."""
        self._gz_controls()
        self._gz_rearm()
        if self._grid_shown and self._grid_zoom_on():
            self.show_grid(True)
        else:
            self._gz_update_state()

    def grid_zoom_evaluate(self):
        """Evaluate the squares not evaluated yet (Evaluate): the ones skipped or not asked for too."""
        self._gz_rearm()
        if self._grid_shown and self._grid_zoom_on():
            self.show_grid(True)

    def grid_zoom_cancel_runs(self):
        """Stop the squares' evaluations: the ones waiting, and the exact run going (a point evaluation the server
        has started ends into memory)."""
        self._gz_decline(list(self._gz_queue), "cancelled: the squares not evaluated show the panel before, magnified")
        run = self._gz_running
        if run is not None and run["kind"] == "exact":
            self._exact_worker.cancel()                 # (its failure, 'cancelled', comes back here)
            self._gz_note = "cancelling…"
        if self._grid_shown and self._grid_zoom_on():
            self.show_grid(True)
        else:
            self._gz_update_state()

    def _gz_controls(self):
        on = self._grid_zoom_on()
        kind = self.grid_zoom_kind.currentData() or "view"
        self.grid_zoom_res.setEnabled(on and kind != "view")
        self.grid_zoom_run.setEnabled(on and kind != "view")

    def _gz_update_state(self):
        """The bar beside Evaluate and the line under it while a square is evaluated: which panel (and which of the
        squares asked for), how long it has run, about how long it still takes, the ones after it. Why other squares
        are shown magnified and the last outcome go to the tooltips and the status line."""
        from explore_zoom import _fmt_duration
        on = self._grid_zoom_on() and self._grid_shown and (self.grid_zoom_kind.currentData() or "view") != "view"
        run = self._gz_running
        self.grid_zoom_cancel.setEnabled(bool(self._gz_queue) or (run is not None and run["kind"] == "exact"))
        if run is None and not self._gz_queue:
            self._gz_batch = None
        bar, line = self.grid_zoom_bar, self.grid_zoom_time
        if run is not None:
            b = self._gz_batch or {"done": 0, "secs": []}
            i, total = b["done"] + 1, b["done"] + 1 + len(self._gz_queue)
            el = time.monotonic() - run["t0"]
            frac = run.get("frac")
            left = None
            if run.get("eta"):                                  # the program's own estimate, counted down
                left = max(run["eta"][0] - (time.monotonic() - run["eta"][1]), 0.0)
            elif frac is not None and frac >= 0.05:             # the partitions done so far: the pace
                left = el * (1.0 - frac) / frac
            elif run.get("about"):                              # the run's estimate (exact_zoom_estimate)
                left = max(run["about"] - el, 0.0)
            elif b["secs"]:                                     # as long as the squares before it took
                left = max(sum(b["secs"]) / len(b["secs"]) - el, 0.0)
            if frac is not None:
                bar.setRange(0, 1000)
                bar.setValue(int(round(1000 * frac)))
            elif left is not None and el + left > 0:
                bar.setRange(0, 1000)
                bar.setValue(int(round(1000 * min(el / (el + left), 0.99))))
            else:
                bar.setRange(0, 0)                              # busy: nothing to measure by yet
            what = "exact cell averages" if run["kind"] == "exact" else "point values"
            text = f"Panel {run['step'] + 1} ({i} of {total}), {what}: {int(el) // 60}:{int(el) % 60:02d}"
            if left is not None:
                text += f", about {_fmt_duration(left)} left"
            n = len(self._gz_queue)
            if n:
                # each as long as the ones done took, else as this one will (its pace, its estimate)
                each = (sum(b["secs"]) / len(b["secs"]) if b["secs"] else (el + left) if left is not None
                        else run.get("about"))
                text += f"; then {n} more" + (f", about {_fmt_duration(each * n)}" if each else "")
            line.setText(text)
        bar.setVisible(run is not None)
        line.setVisible(run is not None)
        parts = []
        whys = self._gz_whys if on else Counter()
        names = {"server": "point values need this output's tessellation (Zoom tab, Source: build or load it)",
                 "loading": "the tessellation is loading",
                 "unasked": "press Evaluate for exact cell averages (stepping the slice or redshift starts no run)",
                 "box": "the output's box is unknown", "field": "the evaluation has no values of this field",
                 "skipped": "not evaluated (Evaluate tries again)",
                 "dropped": "evaluated before, no longer kept in memory (Evaluate runs them again)"}
        for why, n in whys.items():
            if why in names:
                parts.append(f"{n} square{'s' if n != 1 else ''} magnified: {names[why]}")
        if self._gz_note:
            parts.append(self._gz_note)
        text = "; ".join(parts) if on else ""
        if text != self._gz_text:
            self._gz_text = text
            if text:
                self.status.emit("nested zoom: " + text)
        tip = text or "Evaluate the squares not evaluated yet"
        for w in (bar, line):
            w.setToolTip(tip)

    def grid_figure(self, options: dict | None = None):
        """The full matplotlib figure of the current panels (axes in Mpc, titles or inside labels, colour
        bars), composed on this thread at 200 dpi, as the Save options say ('options', else the ones chosen):
        what Save figure… writes. Returns (Figure, panel count)."""
        req = self.grid_request()
        if req is None:
            raise ValueError("no panel has an output (use a Fill button, or choose outputs in the table)")
        return grid_figure(req, grid_items(req), opts=self.save_options if options is None else options)

    def save_grid(self, path, options: dict | None = None) -> str:
        """Write the figure of the current panels as the Save options say ('options', else the ones chosen): PNG,
        PDF, SVG or TIFF by the file's suffix, the decorated figure or the panels at full resolution (no margins
        with 'match the data' too: the panels' own pixels, touching as in that figure); the path written."""
        opts = FS.options(self.save_options if options is None else options)
        fmt = FS.format_of(path, opts["format"])
        req = self.grid_request()
        if req is None:
            raise ValueError("no panel has an output (use a Fill button, or choose outputs in the table)")
        items = grid_items(req)
        note = ""
        if FS.writes_pixels(opts):
            # the borderless figure's panels touch: its full-resolution twin has no gaps (merged tiles)
            rgb, overlay = grid_full_pixels(req if opts["kind"] == "full" else dict(req, merged=True), items, opts)
            FS.write_pixels(path, rgb, fmt, overlay)
        else:
            import matplotlib
            _unit, note = grid_unit(items, opts["unit"])
            with matplotlib.rc_context(FS.rc(opts, fmt)):    # the font size and the text kept as text
                fig, _n = grid_figure(req, items, opts=opts)
                dpi = grid_dpi(fig, req, items, opts)
                FS.savefig(fig, str(path), opts, dpi, fmt)     # the pixel guard, the titles' line breaks, savefig
        self.status.emit(f"saved {path}" + (f"; {note}" if note else ""))
        return str(path)

    def _save_grid_dialog(self):
        if self.current is None:
            return
        f, _fmt = self._ask_image_path("Save the figure grid", self.grid_save_stem())
        if not f:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.save_grid(f)
        except Exception as e:
            self.grid_state.setText(f"⚠ could not save the figure: {e}")
        finally:
            QApplication.restoreOverrideCursor()
