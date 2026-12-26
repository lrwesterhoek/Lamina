"""How the Explore tab's saved figures are laid out and written (the Save options, unit maps, axis styling, width and
dpi fitting, full-resolution pixel files). Used by plot_explore_figure.py, which the Qt app runs to draw a figure; the
options dialog itself is the app's (src/app/explore_save.cc)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# format -> (the file dialog's words, the suffixes it owns); vector formats keep their text as text
FORMATS = {"png": ("PNG image", ("png",)), "pdf": ("PDF, vector", ("pdf",)), "svg": ("SVG, vector", ("svg",)),
           "tiff": ("TIFF image", ("tif", "tiff"))}
UNITS = (("mpc", "Mpc"), ("mpc_h", "Mpc/h"), ("cells", "cells"))
MARGINS = (("tight", "Tight crop"), ("pad", "Tight crop with this padding"),
           ("none", "None: the map fills the file"))
DPI_MIN, DPI_MAX = 72, 1200
FULL_DPI = 100.0                # the full-resolution file's nominal dpi: the outlines' line widths, a vector page size
MAX_SIDE_PX = 16384
# a TIFF's compression: LZW, lossless (the same pixels, a test reads them
# back) and read by every TIFF reader (the 'TIFF with LZW' journals ask for); Pillow's libtiff writes it, for the
# full-resolution file directly and for a matplotlib figure through savefig's pil_kwargs
TIFF_COMPRESSION = "tiff_lzw"
# a PNG's zlib level: 3 writes a large figure 2-3 times faster than Pillow's default 6 (a 6000 x 5000 figure 6.3 ->
# 2.8 s), the file a few percent larger, the pixels the same
PNG_COMPRESS_LEVEL = 3

DEFAULTS = {
    "kind": "figure",           # "figure": title, axes and colour bar at a dpi; "full": the map alone at its own pixels
    "format": "png",
    "dpi": 200,
    "match_data": False,        # the dpi that puts one data pixel on one image pixel in the map (not above DPI_MAX)
    "width": 0.0,               # the saved file's width; 0 = the layout's own size (7 in for one map)
    "width_unit": "in",         # "in" or "px"
    "margins": "tight",         # "tight" (matplotlib's 0.1 in), "pad" (the padding below) or "none"
    "pad": 0.1,                 # inches, for "pad"
    "font_scale": 1.0,
    "serif": False,             # serif text with Computer Modern maths
    "transparent": False,
    "title": True,
    "panel_titles": True,       # the figure grid: each panel's title (or its inside label when merged)
    "frame": True,
    "ticks": True,
    "tick_labels": True,
    "axis_names": True,
    "units": True,              # the unit in the axis names: 'x [Mpc]' or 'x'
    "unit": "mpc",              # "mpc" (cells for a grid without a box), "mpc_h" or "cells"
    "colorbar": True,
    "colorbar_label": True,
    "arrows": True,             # as on screen: drawn when the map shows them
    "voids": True,              # as on screen: drawn when the map outlines them
    "flow_width": 0.5,          # flow lines, their heads and dots: this share of the on-screen thickness
    "title_overlays": False,    # the title names what is drawn over the field ('· streamlines · void outlines')
}
# a typed title belongs to the map it was typed for ('title_for' = that map's own title): kept for the session,
# never remembered between sessions, and a new map (another field, slice, output) gets its own title again
SESSION_KEYS = ("title_text", "title_for")
_CHOICES = {"kind": ("figure", "full"), "format": tuple(FORMATS), "width_unit": ("in", "px"),
            "margins": tuple(m for m, _ in MARGINS), "unit": tuple(u for u, _ in UNITS)}
_RANGES = {"dpi": (DPI_MIN, DPI_MAX), "width": (0.0, 100000.0), "pad": (0.0, 2.0), "font_scale": (0.5, 3.0),
           "flow_width": (0.1, 2.0)}

_BARE = {"kind": "full", "margins": "none", "title": False, "panel_titles": False, "frame": False, "ticks": False,
         "tick_labels": False, "axis_names": False, "colorbar": False, "colorbar_label": False, "arrows": False,
         "voids": False}
PRESETS = {"standard": {}, "publication": {"format": "pdf", "dpi": 300, "serif": True}, "bare": _BARE,
           "slide": {"font_scale": 1.8}}
PRESET_NAMES = (("standard", "Standard"), ("publication", "Publication: vector PDF, 300 dpi"),
                ("bare", "Bare image: the map alone, full resolution"), ("slide", "Slide: large fonts"))
PRESET_SHORT = {"standard": "Standard", "publication": "Publication", "bare": "Bare image", "slide": "Slide"}
PRESET_TIPS = {
    "standard": "What Save image and Save figure always wrote: title, axes in Mpc, colour bar, arrows and void "
                "outlines as on screen, PNG at 200 dpi, cropped tight",
    "publication": "Everything on, as a vector PDF (the text stays text, editable) with serif text; a PNG "
                   "or TIFF chosen in the file dialog gets 300 dpi",
    "bare": "Only the map and the contour lines it shows: no frame, axes, title, colour bar, arrows or outlines; one "
            "data pixel per image pixel, the colours and range as on screen",
    "slide": "Everything on with fonts 1.8 times larger, for a projector",
    "last": "The options you used last (remembered between sessions)",
    "custom": "Your changes to a preset",
}


def options(d: dict | None = None) -> dict:
    """The save options from a (remembered, possibly older or hand-edited) dict: unknown keys dropped, wrong types
    and values outside their range replaced by the defaults, the session-only title kept as text."""
    out = dict(DEFAULTS)
    for k, v in (d or {}).items():
        if k in SESSION_KEYS:
            out[k] = str(v or "")
            continue
        if k not in DEFAULTS:
            continue
        dv = DEFAULTS[k]
        if isinstance(dv, bool):
            if isinstance(v, bool):
                out[k] = v
        elif isinstance(dv, (int, float)):
            if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
                lo, hi = _RANGES.get(k, (-np.inf, np.inf))
                out[k] = type(dv)(min(max(v, lo), hi))
        elif isinstance(v, str) and v in _CHOICES.get(k, (v,)):
            out[k] = v
    return out


def persistent(opts: dict) -> dict:
    """What QSettings keeps: the options without the session-only title."""
    return {k: v for k, v in options(opts).items() if k not in SESSION_KEYS}


def dumps(opts: dict) -> str:
    return json.dumps(persistent(opts), sort_keys=True)


def loads(raw) -> dict:
    """options() of a remembered JSON text; the defaults for nothing or something unreadable."""
    try:
        d = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        d = {}
    return options(d if isinstance(d, dict) else {})


def preset(name: str, keep: dict | None = None) -> dict:
    """A preset's options (the defaults with its changes); the session-only title of 'keep' stays."""
    out = options({**DEFAULTS, **PRESETS[name]})
    for k in SESSION_KEYS:
        if keep and keep.get(k):
            out[k] = keep[k]
    return out


def which_preset(opts: dict) -> str | None:
    """The preset these options are, None for any other choice."""
    mine = persistent(opts)
    return next((n for n in PRESETS if persistent(preset(n)) == mine), None)


def describe(opts: dict) -> str:
    """A few words for a tooltip and the status line: the preset or the format, and the resolution."""
    o = options(opts)
    name = PRESET_SHORT.get(which_preset(o) or "", "your options")
    fmt = o["format"].upper()
    if writes_pixels(o):
        return f"{name}: {fmt} at the data's own resolution"
    res = "dpi matched to the data" if o["match_data"] else f"{o['dpi']} dpi"
    return f"{name}: {fmt}, {res}" if fmt not in ("PDF", "SVG") else f"{name}: {fmt} (vector), {res} for the map"


def title_text(opts: dict, auto: str, shown: str | None = None) -> str:
    """The title drawn: the typed one when it was typed for this map (its own title then was 'auto'), else the map's
    own title: 'shown' when given ('auto' with its positions in the axes' unit, Mpc/h or cells; 'auto' stays the
    key a typed title is tied to, so changing the unit never detaches it), else 'auto'."""
    t = (opts.get("title_text") or "").strip()
    return t if t and opts.get("title_for", auto) == auto else (auto if shown is None else shown)


def writes_pixels(opts: dict) -> bool:
    """The save writes the data's own pixels (write_pixels: one image pixel per data pixel, the screen's colours, no
    resampling): full resolution, or no margins with 'match the data' and no width asked."""
    o = options(opts)
    return o["kind"] == "full" or (o["margins"] == "none" and o["match_data"] and not o["width"] > 0)


# ---------------------------------------------------------------------- formats and file names
def format_of(path, fallback: str = "png") -> str:
    """The format a file name asks for by its suffix ('.tif' and '.tiff' are TIFF); 'fallback' without one."""
    suf = Path(path).suffix.lower().lstrip(".")
    return next((f for f, (_t, sfx) in FORMATS.items() if suf in sfx), fallback)


def with_format(path, fmt: str) -> Path:
    """The path with the format's suffix when it has none of its own (a name typed without one)."""
    p = Path(path)
    suf = p.suffix.lower().lstrip(".")
    if any(suf in sfx for _t, sfx in FORMATS.values()) or suf in ("npy", "csv"):
        return p
    return p.with_name(p.name + "." + FORMATS[fmt][1][0])


def file_filters() -> list[tuple[str, str]]:
    """(format, the file dialog's filter text) of every image format, in menu order."""
    return [(f, f"{t} (" + " ".join(f"*.{s}" for s in sfx) + ")") for f, (t, sfx) in FORMATS.items()]


# ---------------------------------------------------------------------- units
class UnitMap:
    """The axes' unit as one affine map per axis, x' = (x - off) k, of the positions as Explore keeps them (h-free
    Mpc of the box, or cells when the output has no box). The identity leaves the numbers untouched (bit for bit:
    the default figure keeps its exact numbers)."""

    def __init__(self, name: str = "Mpc", k=(1.0, 1.0), off=(0.0, 0.0)):
        self.name = name
        self.k = (float(k[0]), float(k[1]))
        self.off = (float(off[0]), float(off[1]))
        self.identity = self.k == (1.0, 1.0) and self.off == (0.0, 0.0)

    def x(self, v):
        return v if self.identity else (np.asarray(v, dtype=np.float64) - self.off[0]) * self.k[0]

    def y(self, v):
        return v if self.identity else (np.asarray(v, dtype=np.float64) - self.off[1]) * self.k[1]

    def ext(self, e) -> list:
        """[x0, x1, y0, y1] of an imshow extent."""
        return list(e) if self.identity else [float(self.x(e[0])), float(self.x(e[1])), float(self.y(e[2])),
                                               float(self.y(e[3]))]


def unit_map(o, rest, unit: str, hubble: float | None = None) -> tuple[UnitMap, str]:
    """(UnitMap, a note when the unit asked for cannot be used) for the in-plane axes 'rest' of output 'o'."""
    if o.box is None:
        return UnitMap("cells"), ("" if unit == "cells" or unit == "mpc" else "box not known: axes in cells")
    if unit == "cells":
        k = [float(o.n) / float(o.length[a]) if o.length[a] > 0 else 1.0 for a in rest]
        return UnitMap("cells", k, [float(o.lo[a]) for a in rest]), ""
    if unit == "mpc_h":
        if hubble:
            return UnitMap("Mpc/h", (hubble, hubble)), ""
        return UnitMap("Mpc"), "h not known: axes in Mpc"
    return UnitMap("Mpc"), ""


def position(o, axis: int, v: float, unit: str, hubble: float | None = None) -> tuple[float, str]:
    """(value, unit name) of position 'v' along axis 'axis' of output 'o', as Explore keeps it (h-free Mpc, cells for
    an output without a box), in the unit the axes get from unit_map (Mpc/h without a known h: Mpc). A saved title's
    slice position and zoom window."""
    um, _note = unit_map(o, [axis, axis], unit, hubble)
    return float(um.x(v)), um.name


# ---------------------------------------------------------------------- axes, fonts, saving
def axis_label(name: str, unit: str, opts: dict) -> str:
    if not opts["axis_names"]:
        return ""
    return f"{name} [{unit}]" if opts["units"] else name


def style_axes(ax, opts: dict, names, unit: str, fontsize=None, ticksize=None) -> None:
    """The axis names, frame, ticks and tick labels of one Axes as the options say. With every option on it only
    sets the names, leaving matplotlib's own frame and ticks."""
    kw = {} if fontsize is None else {"fontsize": fontsize}
    ax.set_xlabel(axis_label(names[0], unit, opts), **kw)
    ax.set_ylabel(axis_label(names[1], unit, opts), **kw)
    if not opts["frame"]:
        for sp in ax.spines.values():
            sp.set_visible(False)
    if not opts["ticks"]:
        ax.tick_params(length=0)
    if not opts["tick_labels"]:
        ax.tick_params(labelbottom=False, labelleft=False)
    if ticksize is not None:
        ax.tick_params(labelsize=ticksize)


def rc(opts: dict, fmt: str = "png") -> dict:
    """matplotlib rcParams for the figure: the font size scaled, and in PDF and SVG the text kept as text (TrueType in
    PDF, real text in SVG: editable in Illustrator or Inkscape); empty for the defaults and a PNG."""
    import matplotlib
    d = {}
    s = float(opts.get("font_scale", 1.0))
    if s != 1.0:
        d["font.size"] = float(matplotlib.rcParams["font.size"]) * s
    if opts.get("serif"):
        d["font.family"] = "serif"
        d["mathtext.fontset"] = "cm"
    if fmt == "pdf":
        d["pdf.fonttype"] = 42
    if fmt == "svg":
        d["svg.fonttype"] = "none"
    return d


def save_kwargs(opts: dict, dpi: float, fmt: str = "png") -> dict:
    """savefig()'s arguments: the dpi, the margins (the default: bbox_inches='tight'), transparency; a
    TIFF compressed losslessly (TIFF_COMPRESSION; matplotlib hands a TIFF to Pillow with pil_kwargs)."""
    kw = {"dpi": dpi}
    if opts["margins"] == "tight":
        kw["bbox_inches"] = "tight"
    elif opts["margins"] == "pad":
        kw.update(bbox_inches="tight", pad_inches=float(opts["pad"]))
    if opts["transparent"]:
        kw["transparent"] = True
    if fmt == "tiff":
        kw["pil_kwargs"] = {"compression": TIFF_COMPRESSION}
    if fmt == "png":
        kw["pil_kwargs"] = {"compress_level": PNG_COMPRESS_LEVEL}
    return kw


def settle_wraps(fig, dpi: float) -> None:
    """Give every wrapped text of 'fig' the line breaks it gets at the figure's current size and 'dpi', as explicit
    newlines with wrapping off."""
    from matplotlib.text import Text
    own = fig.dpi
    fig.set_dpi(dpi)
    try:
        renderer = fig.canvas.get_renderer()
        for t in fig.findobj(Text):
            src = getattr(t, "_figsave_wrap_src", None)
            if src is None:
                if not (t.get_wrap() and t.get_text()):
                    continue
                src = t._figsave_wrap_src = t.get_text()
            t.set_text(src)
            t.set_wrap(True)
            t.get_window_extent(renderer)          # the renderer the line-width measure uses (matplotlib 3.6)
            lines = t._get_wrapped_text()
            t.set_wrap(False)
            t.set_text(lines)
    finally:
        fig.set_dpi(own)


def savefig(fig, path, opts: dict, dpi: float, fmt: str = "png") -> None:
    """Save a matplotlib figure with the options: the pixel guard before Agg allocates it, the wrapped texts' line
    breaks for this size (settle_wraps), then savefig with save_kwargs."""
    check_pixels(*fig.get_size_inches(), dpi)
    settle_wraps(fig, dpi)
    kw = save_kwargs(opts, dpi, fmt)
    box = crop_box(fig, opts, dpi)
    if box is None and kw.get("bbox_inches") == "tight" and fmt in ("png", "tiff"):
        box = tight_box(fig, float(kw.get("pad_inches", 0.1)), dpi)
    if box is not None:
        kw.pop("pad_inches", None)
        kw["bbox_inches"] = box
    fig.savefig(path, **kw)


def tight_box(fig, pad: float, dpi: float):
    """A PNG's or TIFF's tight crop with its padding, in inches, as savefig's bbox_inches='tight' finds it (the same
    pixels), without the extra draw of the whole figure savefig makes for it (the map's colouring and resampling: 1.8
    s of a 4096-cell map at 1000 dpi): measured with Agg at the dpi it is saved at (the text's extent; hinting
    differs). Not for PDF or SVG: there savefig measures the text with the vector backend's own metrics."""
    own = fig.dpi
    fig.set_dpi(dpi)
    try:
        return fig.get_tightbbox(fig.canvas.get_renderer()).padded(pad)
    finally:
        fig.set_dpi(own)


def crop_box(fig, opts: dict, dpi: float):
    """For a figure fit_width sized: the tight crop with its padding, widened about its centre to exactly the width
    asked (the layout can leave it a few pixels short), in inches; None otherwise."""
    target = getattr(fig, "_figsave_width", None)
    if target is None or opts["margins"] not in ("tight", "pad"):
        return None
    from matplotlib.transforms import Bbox
    pad = 0.1 if opts["margins"] == "tight" else float(opts["pad"])
    own = fig.dpi
    fig.set_dpi(dpi)
    try:
        bb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(pad)
    finally:
        fig.set_dpi(own)
    width = max(bb.width, target) + 1e-3 / float(dpi)  # int(w dpi) must not round a whole pixel down
    x0 = 0.5 * (bb.x0 + bb.x1 - width)
    return Bbox.from_bounds(x0, bb.y0, width, bb.height)


class TooLarge(ValueError):
    """A width or dpi that would make a picture of more than MAX_SIDE_PX pixels a side."""


def check_pixels(w_in: float, h_in: float, dpi: float) -> None:
    """Raise TooLarge, before matplotlib allocates it, for a figure of w_in by h_in inches at 'dpi' that is more than
    MAX_SIDE_PX pixels a side."""
    w, h = float(w_in) * float(dpi), float(h_in) * float(dpi)
    if max(w, h) > MAX_SIDE_PX:
        raise TooLarge(f"too large: {w:.0f} × {h:.0f} pixels, at most {MAX_SIDE_PX} a side; choose a smaller width or dpi")


def target_width_in(opts: dict, dpi: float) -> float | None:
    """The width asked for in inches (None: the layout's own)."""
    w = float(opts.get("width") or 0.0)
    if w <= 0:
        return None
    return w if opts["width_unit"] == "in" else w / float(dpi)


def fit_width(fig, opts: dict, dpi: float, relayout=None) -> None:
    """Scale the figure so the SAVED file is as wide as asked: the whole figure when nothing is cropped, else the
    tight crop plus its padding (a few rounds: the text does not scale with the figure). 'relayout' re-runs a
    tight_layout after each resize."""
    target = target_width_in(opts, dpi)
    if target is None:
        return
    if fig._suptitle is not None:
        fig._suptitle.set_wrap(True)                # a long title wraps rather than widening the figure
    W, H = fig.get_size_inches()
    check_pixels(target, H * target / W, dpi)       # a width far too large stops here, before any drawing
    if opts["margins"] == "none":
        eps = 1e-3 / float(dpi)                     # int(w dpi) must not round a whole pixel down
        fig.set_size_inches(target + eps, H * target / W + eps)
        return
    pad = 0.1 if opts["margins"] == "tight" else float(opts["pad"])
    own = fig.dpi
    fig.set_dpi(dpi)                                # the text's extent at the dpi it is saved at (hinting differs)
    fig._figsave_width = target                     # savefig widens the crop to exactly this (crop_box)
    try:
        last = None                                 # the previous round's (figure width, cropped width)
        rounds = []                                 # (cropped width, figure size) of every round
        for _ in range(8):
            check_pixels(*fig.get_size_inches(), dpi)   # every renderer below allocates the whole figure
            if relayout is not None:
                relayout()
            settle_wraps(fig, dpi)                  # measure the title as it will be drawn at this size
            bb = fig.get_tightbbox(fig.canvas.get_renderer())
            have = bb.width + 2 * pad
            W, H = fig.get_size_inches()
            rounds.append((have, (W, H)))
            if abs(have - target) * dpi < 0.5:
                break
            # the cropped width grows slower than the figure (the text keeps its size): the slope of the last two
            # rounds, 1 in the first
            slope = 1.0
            if last is not None and abs(W - last[0]) > 1e-9:
                s = (have - last[1]) / (W - last[0])
                if 0.1 <= s <= 2.0:
                    slope = s
            last = (W, have)
            f = max(0.1, (W + (target - have) / slope) / W)
            fig.set_size_inches(W * f, H * f)
        else:
            # not within half a pixel (the layout can jump: a tick label more or less): the round whose crop is the
            # widest not over the target, which savefig then widens to it; none under it, the narrowest
            under = [r for r in rounds if r[0] <= target + 0.5 / dpi]
            have, size = max(under) if under else min(rounds)
            fig.set_size_inches(*size)
        check_pixels(*fig.get_size_inches(), dpi)
        if relayout is not None:
            relayout()
    finally:
        fig.set_dpi(own)


def match_dpi(fig, axes_px, relayout=None) -> float:
    """The dpi at which the widest data plane fills its axes pixel for pixel: max over (axes, data pixels across) of
    pixels / the axes' drawn width in inches, at most DPI_MAX."""
    import warnings

    def need():                                     # (dpi wanted, data pixels of that axes)
        W = fig.get_size_inches()[0]
        best = (0.0, 0.0)
        for ax, px in axes_px:
            ax.apply_aspect()
            w_in = ax.get_position().width * W
            if w_in > 0 and float(px) / w_in > best[0]:
                best = (float(px) / w_in, float(px))
        return best

    def exact(b, p):                                # the widest-needing axes within 0.02 pixel of its plane
        return b > 0 and abs(p * (1.0 - DPI_MIN / b)) < 0.02
    best, px = need()
    if best >= DPI_MIN or best <= 0:
        return whole_pixels(fig, axes_px, float(min(max(best or DPI_MIN, DPI_MIN), DPI_MAX)))
    own = fig.dpi
    fig.set_dpi(DPI_MIN)                            # the text's extent at the dpi it is saved at (as fit_width)
    try:
        for _ in range(8):
            W, H = fig.get_size_inches()
            f = best / DPI_MIN
            fig.set_size_inches(W * f, H * f)       # the fractions kept: exact
            best, px = need()
            if relayout is None:
                break
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")     # 'tight layout not applied' (too small for the text): no output
                relayout()
            best, px = need()
            if caught or exact(best, px):
                break
        if not exact(best, px):                     # the last tight_layout moved the axes: one more uniform step
            W, H = fig.get_size_inches()
            f = best / DPI_MIN
            fig.set_size_inches(W * f, H * f)
        W, H = fig.get_size_inches()
        eps = 1e-3 / DPI_MIN                        # int(w dpi) must not round a whole pixel down (a borderless map)
        fig.set_size_inches(W + eps, H + eps)
    finally:
        fig.set_dpi(own)
    return whole_pixels(fig, axes_px, float(DPI_MIN))


def whole_pixels(fig, axes_px, dpi: float) -> float:
    """The dpi at which a picture without borders is a whole number of pixels to the last digit, its size set for it: of
    a hair less matplotlib leaves the last pixel out, over a hair more matplotlib 3.10 stretches the map by one."""
    at = np.array([ax.get_position().extents for ax, _ in axes_px])
    if np.abs([*at[:, :2].min(axis=0), *(at[:, 2:].max(axis=0) - 1.0)]).max() > 1e-9:
        return dpi
    n = np.maximum(np.round(fig.get_size_inches() * dpi), 1.0)
    for k in range(200):                            # (n / d * d is not n for every d)
        d = dpi * (1.0 + k * 1e-12)
        if (n / d * d == n).all():
            fig.set_size_inches(n / d)
            return d
    return dpi


def write_pixels(path, rgb: np.ndarray, fmt: str, overlay=None, transparent: bool = False) -> None:
    """The full-resolution file: 'rgb' (rows from the top, uint8) one image pixel per element. 'overlay(ax)' draws on
    an invisible Axes spanning the image exactly (it sets its own limits: arrows, outlines); None writes the array
    as it is (PNG and TIFF straight through Pillow; a TIFF LZW-compressed, TIFF_COMPRESSION)."""
    rgb = np.ascontiguousarray(rgb)
    if overlay is None and fmt in ("png", "tiff"):
        from PIL import Image                       # matplotlib's own dependency: the RGB as it is
        extra = {"compression": TIFF_COMPRESSION} if fmt == "tiff" else {"compress_level": PNG_COMPRESS_LEVEL}
        Image.fromarray(rgb).save(str(path), format=fmt.upper(), dpi=(FULL_DPI, FULL_DPI), **extra)
        return
    if overlay is None:
        import matplotlib.image as mimage
        mimage.imsave(str(path), rgb, format=fmt, dpi=FULL_DPI)
        return
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    H, W = rgb.shape[:2]
    eps = 1e-3                                       # int(w dpi) must not round a whole pixel down
    fig = Figure(figsize=((W + eps) / FULL_DPI, (H + eps) / FULL_DPI), dpi=FULL_DPI, frameon=False)
    FigureCanvasAgg(fig)
    fig.figimage(rgb, origin="upper")               # unresampled: pixel (r, c) of the array is pixel (r, c) of the file
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_zorder(1)                                # over the figure image
    overlay(ax)
    extra = {"pil_kwargs": {"compression": TIFF_COMPRESSION}} if fmt == "tiff" else \
        {"pil_kwargs": {"compress_level": PNG_COMPRESS_LEVEL}} if fmt == "png" else {}
    fig.savefig(str(path), dpi=FULL_DPI, format=fmt, transparent=transparent, **extra)


def draw_pixel_circles(ax, shape, circles, dashed=(), clips=()) -> int:
    """The figure grid's outlines over its full-resolution picture (grid_tile_circles: image pixels, y down), each
    clipped to its tile as on screen; white over a dark edge like grids.draw_void_circles_mpl. The patches drawn."""
    from matplotlib.patches import Ellipse, Rectangle
    H, W = shape[:2]
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    n = 0
    for k, ((x, y, rx, ry, _row), style) in enumerate([(c, "-") for c in circles] + [(c, (0, (4, 3))) for c in dashed]):
        clip = clips[k] if k < len(clips) else None
        for lw, col in ((1.6, (0, 0, 0, 0.65)), (0.7, "white")):
            e = Ellipse((x, y), 2 * rx, 2 * ry, fill=False, lw=lw, ec=col, ls=style)
            ax.add_patch(e)
            if clip is not None:
                e.set_clip_path(Rectangle((clip[0], clip[1]), clip[2], clip[3], transform=ax.transData))
        n += 1
    return n

