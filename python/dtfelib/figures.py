"""The one style of every figure the scripts draw: the look of the field maps Lamina's Explore tab saves. Sans-serif text, a
thin black frame with outward ticks, one short title line, the magma colour map with its bar on the right, no grid; a figure
shows one thing and is saved on its own, as a PNG and a PDF. Also the colour norms and save_figure. Import as
`from dtfelib import figures as style`. Reads config only at call time; the helpers draw numbers they are given."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

from . import config
from .names import STREAM_TOL

MAP, LINES = (7, 6), (7, 5)          # inches: a map with its colour bar (Explore's saved figure), a figure of lines
INK, MUTED = "#191919", "#666666"
# kinds of things, in this order: two colours of the magma map, then a blue and a green (told apart by colour-blind readers)
COLORS = ("#7e2482", "#ee6a3d", "#2c7fb8", "#1b9e77")

# a field's name on the colour bar and its colour map, as Explore has them: magma for the density and the dispersions, blue
# to red through white where the sign matters, viridis for the rest
MAP_LABELS = {
    'density': 'density ρ/ρ̄',
    'delta': 'density contrast δ',
    'density_gradient': 'density gradient |∇ρ/ρ̄| [1/Mpc]',
    'divergence': 'velocity divergence ∇·v [km/s/Mpc]',
    'shear': 'velocity shear |σ| [km/s/Mpc]',
    'triaxiality': 'triaxiality of the shear',
    'vorticity': 'vorticity |ω| [km/s/Mpc]',
    'speed': 'speed |v| [km/s]',
    'dispersion': 'velocity dispersion tr σ² [(km/s)²]',
    'dispersion_tensor': 'dispersion tensor |σ²| [(km/s)²]',
    'sigma': 'velocity dispersion σ [km/s]',
    'streams': 'stream count',
    'caustic': 'fold cells',
    'potential': 'potential φ (grid units)',
}
MAP_CMAPS = {'density': 'magma', 'dispersion': 'magma', 'dispersion_tensor': 'magma', 'sigma': 'magma', 'probability': 'magma',
             'delta': 'RdBu_r', 'divergence': 'RdBu_r', 'residual': 'RdBu_r', 'potential': 'RdBu_r', 'eigenvalue': 'RdBu_r',
             'shear': 'plasma'}             # others: viridis


def apply() -> None:
    """The style into matplotlib's rcParams, whatever was set before: matplotlib's own defaults, which Explore's saved
    figures use, with the colours above, legends without a box and config.DPI."""
    mpl.use("Agg")                                  # files only, never a window
    mpl.rcdefaults()
    mpl.rcParams.update({
        'axes.prop_cycle': mpl.cycler(color=COLORS),
        'axes.titlesize': 'medium',
        'image.cmap': 'magma',
        'legend.frameon': False,
        'legend.fontsize': 9,
        'pdf.fonttype': 42,
        'savefig.bbox': 'tight',
        'savefig.dpi': config.DPI,
    })


def title(ax, *parts) -> None:
    """One line over the axes, the parts that are not empty joined by dots as in Explore's titles; nothing when
    config.SHOW_TITLES is off."""
    if config.SHOW_TITLES:
        ax.set_title(" · ".join(str(p) for p in parts if p))


def part(path: str | Path, name: str) -> Path:
    """'<folder>/<stem>_<name>.png' beside a figure's 'path': one of the figures of a set."""
    path = Path(path)
    return path.with_name(f"{path.stem}_{name}{path.suffix}")


def at_redshift(z: float | None) -> str:
    """'redshift 0.50' for a title ('' without one)."""
    return "" if z is None else f"redshift {round(z, 2) + 0.0:.2f}"            # (+ 0.0: never -0.00)


def save_figure(fig, path: str | Path, dpi: float | None = None, alone: bool | None = None) -> None:
    """Save a figure to 'path' (its folder made first) at 'dpi' (None: config.DPI, read at call time) and close it: a PNG
    with every other format of config.FIGURE_FORMATS beside it, but 'alone' (default) where a finer 'dpi' than config.DPI
    shows every cell of a map (a PDF of those would only be a huge image). Each file is written beside its name and then
    renamed: a drawing that is stopped leaves the older figure whole. Every figure script saves through here."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dpi = config.DPI if dpi is None else dpi
    alone = dpi > config.DPI if alone is None else alone
    for ext in config.FIGURE_FORMATS if path.suffix == ".png" and not alone else (path.suffix[1:],):
        part = path.with_name(f".{path.stem}.{ext}.{os.getpid()}")
        try:
            fig.savefig(part, format=ext, dpi=dpi, bbox_inches="tight")
            part.replace(path.with_suffix(f".{ext}"))
        finally:
            part.unlink(missing_ok=True)
    plt.close(fig)


def remove_figure(path: str | Path) -> None:
    """Remove the files save_figure wrote at 'path', by an earlier run whose figure this one does not draw."""
    for ext in config.FIGURE_FORMATS:
        Path(path).with_suffix(f".{ext}").unlink(missing_ok=True)


# ---------------------------------------------------------------- lines
def shades(n: int) -> list:
    """n colours along the magma map, dark to light: a set with an order (redshifts, sizes, masses)."""
    return [mpl.colormaps['magma'](x) for x in ([0.35] if n == 1 else np.linspace(0.12, 0.78, n))]


def by_redshift(ax, zs) -> list:
    """[(colour, label), ...] per redshift, early dark to late light: the labels for a legend up to five of them, else a
    colour bar on the right and no labels."""
    zs = np.asarray(zs, dtype=float)
    if len(zs) <= 5:
        order = np.argsort(np.argsort(-zs))
        return [(shades(len(zs))[i], at_redshift(z)) for i, z in zip(order, zs)]
    lz = np.log10(1 + zs)
    norm = colors.Normalize(lz.min(), lz.max() if lz.max() > lz.min() else lz.min() + 1)
    cmap = colors.ListedColormap(shades(256)[::-1])
    ticks, labels = redshift_ticks(np.unique(zs), 0.04)
    ax.figure.colorbar(mpl.cm.ScalarMappable(norm, cmap), ax=ax, label="redshift", ticks=np.log10(1 + np.asarray(ticks))
                       ).set_ticklabels(labels)
    return [(cmap(norm(v)), None) for v in lz]


def line_figure(figsize=LINES):
    """(fig, ax) of a figure of lines, bars or points."""
    return plt.subplots(figsize=figsize)


def line(ax, x, y, color=None, label: str | None = None, err=None, band=None, marker: str | None = "o", ls: str = "-", **kw):
    """A line through the finite points (a plain plot() would break it at every NaN), each with its error as a thin
    bar ('err': one size, or those below and above); 'band' = (low, high) shaded instead."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    drawn, = ax.plot(x[ok], y[ok], color=color, label=label if ok.any() else None, marker=marker, ls=ls or "none", **{"lw": 1.8, "ms": 5, "zorder": 3, **kw})
    if err is not None:
        down, up = np.broadcast_to(np.nan_to_num(np.asarray(err, dtype=float)), (2, y.size))
        gap = np.full(ok.sum(), np.nan)              # one broken line, not vlines(): a legend keeps clear of lines only
        ax.plot(np.repeat(x[ok], 3), np.column_stack([(y - down)[ok], (y + up)[ok], gap]).ravel(), color=drawn.get_color(),
                lw=1.2, alpha=0.6, zorder=2, solid_capstyle="butt")
    if band is not None:
        ax.fill_between(x[ok], np.asarray(band[0], dtype=float)[ok], np.asarray(band[1], dtype=float)[ok],
                        color=drawn.get_color(), alpha=0.16, lw=0, zorder=1)
    return drawn


def level(ax, y: float | None = None, label: str | None = None, x: float | None = None) -> None:
    """A thin dashed grey line across the axes at 'y' (or up them at 'x'): a model, a chance level, a threshold."""
    kw = dict(color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1, label=label)
    ax.axhline(y, **kw) if x is None else ax.axvline(x, **kw)


def legend(ax, **kw) -> None:
    """The names of the lines, only where there are two or more to tell apart."""
    if len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(**kw)


def chance_band(ax, x, lo, hi, label: str = "95% of random shuffles") -> None:
    """The grey band chance alone gives."""
    ax.fill_between(x, lo, hi, color="0.55", alpha=0.35, lw=0, label=label, zorder=0)


def dashed(ax, label: str, ls="--") -> None:
    """A grey line in the legend that says what every dashed (or dotted) line of the figure is."""
    ax.plot([], [], color=MUTED, lw=1.2, ls=ls, label=label)


def nothing(ax, text: str) -> None:
    """The words of a figure that has nothing to show."""
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=MUTED)


def bars(ax, edges, counts, color=COLORS[0], label: str | None = None) -> None:
    """A histogram already counted: 'counts' over the bins between 'edges', filled, a white hairline between two bars."""
    ax.bar(edges[:-1], counts, np.diff(edges), align="edge", color=color, ec="white", lw=0.6, label=label)


# ---------------------------------------------------------------- axes
def steps(top: float, most: int = 5) -> list:
    """Round tick values from 0 past 'top', at most 'most' steps."""
    top = top if np.isfinite(top) and top > 0 else 1.0
    e = 10.0 ** np.floor(np.log10(top / most))
    step = next(k * e for k in (1, 2, 2.5, 5, 10, 20) if k * e * most >= top * (1 - 1e-9))
    return [round(i * step, 12) for i in range(int(np.ceil(top / step - 1e-9)) + 1)]


def from_zero(ax, top: float, percent: bool = False) -> None:
    """The y axis from 0 up to a round value past 'top'; 'percent': of a fraction, its ticks in per cent."""
    t = steps(min(100 * top, 100) if percent else top)
    scale, unit = (100, "%") if percent else (1, "")
    ax.set_ylim(0, t[-1] / scale)
    ax.set_yticks([v / scale for v in t], [f"{v:g}{unit}" for v in t])


def percent(axis) -> None:
    """The ticks of an axis of fractions in per cent."""
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.3g}%".replace("-", "−")))


def few_ticks(axis) -> None:
    """At most six steps of 1, 2 or 5 along an axis."""
    axis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))


def log_ticks(axis, plain: bool = True) -> None:
    """Labels at round values of a log axis: the powers of ten, or 1, 2 and 5 times them, or finer steps where fewer than
    two of those fit; written as powers of ten unless 'plain'."""
    lo, hi = sorted(axis.get_view_interval())
    tens = range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
    for digits in ((1,), (1, 2, 5), (1, 2, 3, 5, 7), (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)):
        t = [m * 10.0 ** e for e in tens for m in digits if lo * (1 - 1e-9) <= m * 10.0 ** e <= hi * (1 + 1e-9)]
        if len(t) >= (3 if digits == (1,) else 2):
            break

    def power(v):
        e = int(np.floor(np.log10(v) + 1e-9))
        m = v / 10.0 ** e
        return f"$10^{{{e}}}$" if abs(m - 1) < 1e-6 else rf"${m:.3g}\!\times\!10^{{{e}}}$"

    axis.set_ticks(t, [f"{v:g}" if plain else power(v) for v in t])
    axis.set_minor_formatter(NullFormatter())


# past z = 0: the scale factors 1.25, 1.5, 2, 3, 5 and 10
ROUND_REDSHIFTS = (-0.9, -0.8, -0.67, -0.5, -0.33, -0.2, 0, 0.2, 0.5, 1, 2, 3, 5, 10, 20, 50)


def redshift_ticks(z, gap: float, most: int = 0) -> tuple:
    """(values, labels) for a log axis of 1 + z over the sorted redshifts 'z': themselves up to 'most' of them, else round
    ones; from the one nearest today outwards, no two closer than 'gap' of the axis."""
    ticks = list(z) if len(z) <= most else [v for v in ROUND_REDSHIFTS if z[0] - 0.01 <= v <= max(z[-1] * 1.05, z[-1] + 0.01)]
    ticks = ticks or [z[0], z[-1]]
    span, first = max(np.log10((1 + z[-1]) / (1 + z[0])), 0.1), int(np.argmin(np.abs(ticks)))
    keep = [ticks[first]]
    for side in (ticks[first + 1:], ticks[:first][::-1]):
        last = ticks[first]
        for v in side:
            if abs(np.log10((1 + v) / (1 + last))) > gap * span:
                keep.append(v)
                last = v
    keep.sort()
    return keep, [f"{v:.2g}".replace("-", "\N{MINUS SIGN}") for v in keep]


def redshift_axis(ax, z) -> None:
    """The x axis as 1 + z on a log scale, early times on the left; draw at 1 + z. The ticks are the redshifts 'z', or
    round ones where there are many."""
    z = np.unique(np.round(np.maximum(np.asarray(z, dtype=float), -0.99), 2) + 0.0)          # (+ 0.0: never -0)
    span = max(np.log10((1 + z[-1]) / (1 + z[0])), 0.1)
    ticks, labels = redshift_ticks(z, 0.07, most=7)
    ax.set_xscale("log")
    ax.set_xticks([1 + v for v in ticks], labels)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlim((1 + z[-1]) * 10 ** (0.03 * span), (1 + z[0]) * 10 ** (-0.03 * span))
    ax.set_xlabel("redshift")


def finish(fig, ax, path: str | Path, *heading, dpi: float | None = None) -> str:
    """The last three steps of a figure: its legend (one it has already stays: it may have a title), its title, its files.
    Returns the file's name without its ending."""
    if ax.get_legend() is None:
        legend(ax)
    title(ax, *heading)
    save_figure(fig, path, dpi=dpi, alone=False)
    return Path(path).stem


def categories(ax, labels, xlabel: str) -> None:
    """The x axis with a name at 0, 1, 2, ..."""
    ax.set_xticks(np.arange(len(labels)), labels, rotation=20, ha="right", rotation_mode="anchor")
    ax.set(xlabel=xlabel, xlim=(-0.5, len(labels) - 0.5))


def times(redshift, snap):
    """(x, finish) of something followed through the snapshots: the x values to draw at and finish(ax), which labels the
    axis. The redshift axis; the snapshot numbers when no redshift is known."""
    z = np.asarray(redshift, dtype=float)
    if np.isfinite(z).any():
        return 1.0 + z, lambda ax: redshift_axis(ax, z[np.isfinite(z)])
    return np.asarray(snap, dtype=float), lambda ax: ax.set_xlabel("snapshot")


# ---------------------------------------------------------------- mass and size bins
def mass_text(m: float) -> str:
    """A mass in Msun as math, without the dollars: '10^{12}', '3.2 × 10^{13}'."""
    e = int(np.floor(np.log10(m)))
    c = round(m / 10 ** e, 6)
    if c >= 10:                                        # 1e12 read back as 9.999999e11
        c, e = c / 10, e + 1
    return f"10^{{{e}}}" if abs(c - 1) < 1e-6 else f"{c:.2g} × 10^{{{e}}}"


def mass_labels(edges, everything: str = "all halos") -> list:
    """The labels of the halo-mass bins above these edges (the last one open) and of the row of them all."""
    e = np.asarray(edges, dtype=float)
    return [f"${mass_text(lo)}$ – ${mass_text(hi)}$ $M_⊙$" for lo, hi in zip(e[:-1], e[1:])] + [f"above ${mass_text(e[-1])}$ $M_⊙$", everything]


def bin_colours(n: int) -> list:
    """The colours of n rows of which the last is 'all': shades of one map, then ink."""
    return (shades(n - 1) if n > 1 else []) + [INK]


def bin_name(k: int, n: int, kind: str) -> str:
    """Row k of n in a file name: 'mass1', 'mass2', ... and 'all' for the last."""
    return "all" if k == n - 1 else f"{kind}{k + 1}"


# ---------------------------------------------------------------- how much things change
def changes(rows, label: str, path: str | Path, *heading, errors: bool = False) -> str:
    """A figure with a dot per row on one scale from no change, its value beside it. rows = [(name, value, low, high), ...],
    fractions; 'errors': half of low .. high beside the value too, and the whole range inside the frame."""
    fig, ax = plt.subplots(figsize=(LINES[0], 0.5 * len(rows) + 1))
    ends = [np.array([r[k] for r in rows], dtype=float) for k in ((1, 2, 3) if errors else (1,))]
    least, most = min(np.nanmin(e, initial=0.0) for e in ends), max(np.nanmax(e, initial=0.0) for e in ends)
    big, span = max(most, -least), max(most - least, 1e-6)
    digits = 0 if big >= 0.1 else 1
    level(ax, x=0)
    for i, (_, x, lo, hi) in enumerate(rows):
        if not np.isfinite(x):
            continue
        ax.plot([0, x], [i, i], color=COLORS[0], lw=1.8, alpha=0.35, zorder=2, solid_capstyle="butt")
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [i, i], color=COLORS[0], lw=1.2, zorder=2)
        ax.plot(x, i, "o", ms=7, color=COLORS[0], zorder=3)
        wide = 50 * (hi - lo) if errors and np.isfinite(hi - lo) else None
        of = digits if wide is None else 0 if wide >= 9.5 else 1 if wide >= 0.095 else 2
        s = f"{100 * x:+.{of}f}"
        text = "0" if float(s) == 0 and wide is None else s.replace("-", "\N{MINUS SIGN}")
        if wide is not None:
            text += f" ± {wide:.{of}f}"
        text += "%"
        right = x >= 0 or -x < 0.1 * span            # (a small loss: to the right of the zero line, clear of the frame)
        end = max(x, 0.0, np.nan_to_num(hi, nan=x)) if right else min(x, np.nan_to_num(lo, nan=x))
        ax.annotate(text, (end, i), (8 if right else -8, 0), textcoords="offset points", ha="left" if right else "right", va="center")
    ax.set(ylim=(len(rows) - 0.4, -0.6), xlim=(least - (0.08 if -least < 0.1 * span else 0.2) * span, most + 0.16 * span),
           yticks=range(len(rows)), yticklabels=[r[0] for r in rows], xlabel=label)
    for _ in range(12 if errors else 0):              # room for the texts, which grow with their errors
        fig.draw_without_rendering()
        frame = ax.get_window_extent()
        at = [t.get_window_extent() for t in ax.texts]
        (x0, x1), a_pixel = ax.get_xlim(), np.diff(ax.get_xlim())[0] / frame.width
        out = [max([0.0, *(frame.x0 + 6 - b.x0 for b in at)]), max([0.0, *(b.x1 + 6 - frame.x1 for b in at)])]
        if max(out) < 0.5:
            break
        ax.set_xlim(x0 - 1.1 * out[0] * a_pixel, x1 + 1.1 * out[1] * a_pixel)
    ax.tick_params(length=0, axis="y")
    few_ticks(ax.xaxis)
    percent(ax.xaxis)
    return finish(fig, ax, path, *heading)


# ---------------------------------------------------------------- colour norms
def _finite(data):
    a = np.asarray(data)
    return a[np.isfinite(a)]


def norm_signed_log(data=None, field: str | None = None, vmax: float | None = None) -> colors.SymLogNorm:
    """A symmetric log norm (-vmax .. vmax) for a signed field: vmax from config.FIELD_LIMITS[field], else the
    config.PERCENTILE_CLIP[1] percentile of |data|; the linear threshold config.SYMLOG_LINTHRESH_OVERRIDES[field]
    (at most vmax / 2), else config.SYMLOG_LINTHRESH_FRAC x vmax."""
    if vmax is None:
        fixed = config.FIELD_LIMITS.get(field) if field else None
        if fixed is not None:
            vmax = float(fixed)
        else:
            a = _finite(data)
            vmax = float(np.percentile(np.abs(a), config.PERCENTILE_CLIP[1])) if a.size else 1.0
    if vmax <= 0:
        vmax = 1.0
    override = config.SYMLOG_LINTHRESH_OVERRIDES.get(field)
    if override is not None:
        linthresh = min(override, vmax / 2)
    else:
        linthresh = config.SYMLOG_LINTHRESH_FRAC * vmax
    return colors.SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax, base=10)


def norm_positive_log(data=None, field: str | None = None, vmin: float | None = None,
                      vmax: float | None = None) -> colors.LogNorm:
    """A log norm for a positive field: (vmin, vmax) from config.FIELD_LIMITS[field], else the config.PERCENTILE_CLIP
    percentiles of the positive values of 'data' (1e-6 .. 1 without any); vmin > 0 and vmax > vmin always."""
    if vmin is None or vmax is None:
        fixed = config.FIELD_LIMITS.get(field) if field else None
        if fixed is not None:
            vmin, vmax = (float(fixed[0]), float(fixed[1]))
        else:
            a = _finite(data)
            a = a[a > 0]
            if a.size:
                lo, hi = config.PERCENTILE_CLIP
                vmin = float(np.percentile(a, lo))
                vmax = float(np.percentile(a, hi))
            else:
                vmin, vmax = 1e-6, 1.0
    if vmin <= 0:
        vmin = 1e-12
    if vmax <= vmin:
        vmax = vmin * 10
    return colors.LogNorm(vmin=vmin, vmax=vmax)


def norm_bounded(lo: float = 0.0, hi: float = 1.0, field: str | None = None) -> colors.Normalize:
    """A linear norm lo .. hi (config.FIELD_LIMITS[field] when set): a bounded quantity, a probability."""
    fixed = config.FIELD_LIMITS.get(field) if field else None
    if fixed is not None:
        lo, hi = fixed
    return colors.Normalize(vmin=lo, vmax=hi)


class SignedTwoSlopeLogNorm(colors.Normalize):

    def __init__(self, vmin, vmax, linthresh):
        super().__init__(vmin=float(vmin), vmax=float(vmax))
        self.linthresh = max(float(linthresh), 1e-12)

    def _t(self, x):
        x = np.asarray(x, dtype=float)
        return np.sign(x) * np.log10(1.0 + np.abs(x) / self.linthresh)

    def _tinv(self, y):
        y = np.asarray(y, dtype=float)
        return np.sign(y) * self.linthresh * (10.0 ** np.abs(y) - 1.0)

    def __call__(self, value, clip=None):
        t = self._t(np.clip(value, self.vmin, self.vmax))
        tpos = max(float(self._t(self.vmax)), 1e-12) if self.vmax > 0 else 1.0
        tneg = max(float(-self._t(self.vmin)), 1e-12) if self.vmin < 0 else 1.0
        out = np.where(t >= 0, 0.5 + 0.5 * t / tpos, 0.5 - 0.5 * (-t) / tneg)
        return np.ma.masked_invalid(out)

    def inverse(self, value):
        value = np.asarray(value, dtype=float)
        tpos = max(float(self._t(self.vmax)), 1e-12) if self.vmax > 0 else 1.0
        tneg = max(float(-self._t(self.vmin)), 1e-12) if self.vmin < 0 else 1.0
        t = np.where(value >= 0.5, (value - 0.5) * 2.0 * tpos,
                      -(0.5 - value) * 2.0 * tneg)
        return self._tinv(t)


def norm_signed_centered(data=None, field: str | None = None, vmin: float | None = None,
                         vmax: float | None = None) -> SignedTwoSlopeLogNorm:
    """A two-slope log norm centred on 0 for a skewed signed field (delta): each side spans its own range (from
    config.FIELD_LIMITS[field], else the config.PERCENTILE_CLIP percentiles), log-like beyond the linear threshold."""
    override = config.SYMLOG_LINTHRESH_OVERRIDES.get(field)
    if vmin is None or vmax is None:
        fixed = config.FIELD_LIMITS.get(field) if field else None
        if isinstance(fixed, (list, tuple)):
            vmin, vmax = float(fixed[0]), float(fixed[1])
        else:
            a = _finite(data)
            lo, hi = config.PERCENTILE_CLIP
            vmin = float(np.percentile(a, lo)) if a.size else -1.0
            vmax = float(np.percentile(a, hi)) if a.size else 1.0
    span = max(abs(vmin), abs(vmax), 1e-12)
    vmin = min(vmin, -1e-3 * span)
    vmax = max(vmax, 1e-3 * span)
    linthresh = override if override is not None else config.SYMLOG_LINTHRESH_FRAC * span
    return SignedTwoSlopeLogNorm(vmin=vmin, vmax=vmax, linthresh=linthresh)


def norm_signed_linear(data=None, field: str | None = None, vmax: float | None = None) -> colors.Normalize:
    """A linear norm -vmax .. vmax: vmax from config.FIELD_LIMITS[field] (a scalar), else robust_vmax(data) (1 for
    an empty slice)."""
    if vmax is None:
        fixed = config.FIELD_LIMITS.get(field) if field else None
        if fixed is not None and not isinstance(fixed, (list, tuple)):
            vmax = float(fixed)
        else:
            vmax = robust_vmax(data) or 1.0
    return colors.Normalize(vmin=-vmax, vmax=vmax)


def norm_ticks(norm) -> list[float] | None:
    """Colour-bar ticks of a signed logarithmic norm: 0 and the powers of ten clear of its linear middle; None for any other
    norm (matplotlib's own)."""
    if not isinstance(norm, (SignedTwoSlopeLogNorm, colors.SymLogNorm)):
        return None

    def tens(limit):
        lo = np.log10(3 * norm.linthresh)
        return [10.0 ** k for k in range(int(np.ceil(lo)), int(np.floor(np.log10(limit))) + 1)] if limit > 0 else []
    return sorted({0.0, *(-v for v in tens(-norm.vmin)), *tens(norm.vmax)})


def field_norm(field: str, data=None) -> colors.Normalize:
    """The norm of a field by its kind in config.FIELD_KINDS (signed, signed_centered, signed_linear, positive,
    bounded); KeyError for a field config does not list."""
    kind = config.FIELD_KINDS.get(field)
    if kind == 'signed':
        return norm_signed_log(data=data, field=field)
    if kind == 'signed_centered':
        return norm_signed_centered(data=data, field=field)
    if kind == 'signed_linear':
        return norm_signed_linear(data=data, field=field)
    if kind == 'positive':
        return norm_positive_log(data=data, field=field)
    if kind == 'bounded':
        return norm_bounded(field=field)
    raise KeyError(f"Unknown field type {field!r}; add it to config.FIELD_KINDS")


def robust_vmax(data) -> float:
    """The config.PERCENTILE_CLIP[1] percentile of the finite |data| (0 for none): a colour amplitude that ignores
    the few extreme cells."""
    a = _finite(data)
    return float(np.percentile(np.abs(a), config.PERCENTILE_CLIP[1])) if a.size else 0.0


def symmetric_limits(data, pct: float | None = None) -> tuple[float, float]:
    """(-m, m) for a diverging map centred on 0: m = the 'pct' (default config.PERCENTILE_CLIP[1]) percentile of
    the finite |values|; (-1, 1) when the slice is empty or all zero, so imshow never gets vmin == vmax."""
    a = _finite(data)
    m = float(np.percentile(np.abs(a), config.PERCENTILE_CLIP[1] if pct is None else pct)) if a.size else 0.0
    if not m > 0 and a.size:            # a MOSTLY-zero slice: its percentile is 0, its few values are not
        m = float(np.abs(a).max())     # (sparse or zero-padded data; (-1, 1) would hide every pixel)
    if not m > 0:
        m = 1.0
    return -m, m


def log_limits(data, floor: float = 1e-6) -> tuple[float, float] | None:
    """(vmin, vmax) for a log colour scale: the smallest and largest finite POSITIVE values, vmin at least
    'floor'; None when there is none (an empty slice -- the caller skips the map instead of crashing on
    the min of an empty array, as the shear map did). vmax > vmin always."""
    a = _finite(data)
    a = a[a > 0]
    if not a.size:
        return None
    vmin, vmax = max(float(a.min()), floor), float(a.max())
    if not vmax > vmin:
        vmax = vmin * 10.0
    return vmin, vmax


def sample_hdr_levels(density_at_samples, fractions) -> np.ndarray:
    """The levels of a density estimate (a KDE) whose contours enclose 'fractions' of the samples it was built from:
    level f is the value that a fraction f of the samples lies above (a highest-density region; independent of the
    plotted window). density_at_samples: the estimate at each sample. In the order given: fractions largest first
    give increasing levels, as contour wants them."""
    v = np.asarray(density_at_samples, dtype=np.float64)
    v = v[np.isfinite(v)]
    return np.array([np.quantile(v, 1.0 - float(f)) for f in fractions]) if v.size else np.full(len(fractions), np.nan)


def grid_hdr_levels(pdf, fractions) -> np.ndarray:
    """The levels of a pdf on a regular grid whose upper sets hold 'fractions' of its mass (highest-density
    regions), in the order given (fractions largest first: increasing levels)."""
    z = np.sort(np.ravel(np.asarray(pdf, dtype=np.float64)))[::-1]
    z = z[np.isfinite(z)]
    if not z.size or not z.sum() > 0:
        return np.full(len(fractions), np.nan)
    mass = np.cumsum(z) / z.sum()
    return np.array([z[min(int(np.searchsorted(mass, float(f))), z.size - 1)] for f in fractions])


# ---------------------------------------------------------------- maps
def norm_log_range(data, fixed: tuple | None = None, floor: float = 1e-6) -> colors.LogNorm | None:
    """A LogNorm for a positive field: 'fixed' = (vmin, vmax) with a None end taken from the slice's own
    log_limits; None only when an end must come from a slice with no positive value. The explicit range wins
    over config.FIELD_LIMITS."""
    own = log_limits(data, floor)
    lo, hi = (None, None) if fixed is None else fixed
    if (lo is None or hi is None) and own is None:
        return None
    vmin = float(lo) if lo is not None else own[0]
    vmax = float(hi) if hi is not None else own[1]
    if not vmax > vmin:
        vmax = vmin * 10.0
    return colors.LogNorm(vmin=vmin, vmax=vmax)


def norm_symmetric(data, pct: float | None = None) -> colors.Normalize:
    """A linear norm centred on 0 (symmetric_limits): a divergence, a residual."""
    lo, hi = symmetric_limits(data, pct)
    return colors.Normalize(vmin=lo, vmax=hi)


def norm_streams(data) -> colors.Normalize | None:
    """The stream-count map's norm: 0..1 for a slice with no multi-stream cell (max <= 1 + tol), else a log scale from
    0.5 to max(max, 2); None for a slice without streams (max < tol). '.streams' is a float (STREAM_TOL), never
    compared as an integer."""
    a = _finite(data)
    smax = float(a.max()) if a.size else 0.0
    if smax < STREAM_TOL:
        return None
    if smax <= 1.0 + STREAM_TOL:
        return colors.Normalize(vmin=0.0, vmax=1.0)
    return colors.LogNorm(vmin=0.5, vmax=max(smax, 2.0))


def slice_axes(ax, plane: int, box_mpc: float) -> None:
    """Axis names from config.SLICE_PLANES[plane] in config.AXIS_UNITS, equal aspect, the box as limits."""
    x, y = config.SLICE_PLANES[plane]['axis_labels']
    ax.set(xlabel=f"{x} [{config.AXIS_UNITS}]", ylabel=f"{y} [{config.AXIS_UNITS}]", xlim=(0, box_mpc), ylim=(0, box_mpc), aspect='equal')


def drawn_values(data, norm):
    """The numbers field_image colours: under a log norm the log10 of the values, nothing below its range."""
    return np.log10(np.maximum(np.nan_to_num(data), norm.vmin)) if isinstance(norm, colors.LogNorm) else data


def field_image(ax, data, extent, field: str, norm=None, label: str | None = None, cmap: str | None = None, ticks=None, cax=None,
                **kw):
    """An image with its colour bar on the right (in 'cax' if given), as Explore draws a field: data[row, column] over
    'extent' in the axes' units, in the colours and with the name MAP_CMAPS and MAP_LABELS give 'field' ('label', 'cmap':
    others). A log norm draws the log10 of the values on a plain bar; a cell without a value (NaN) is grey."""
    label = MAP_LABELS.get(field, field) if label is None else label
    cmap = mpl.colormaps[cmap or MAP_CMAPS.get(field, 'viridis')].copy()
    cmap.set_bad('0.5')
    data = drawn_values(data, norm)
    if isinstance(norm, colors.LogNorm):
        norm, label = colors.Normalize(np.log10(norm.vmin), np.log10(norm.vmax)), f"log₁₀ {label}"
    im = ax.imshow(data, origin='lower', cmap=cmap, norm=norm, extent=extent, **kw)
    ax.figure.colorbar(im, ax=ax if cax is None else None, cax=cax, label=label, ticks=norm_ticks(norm) if ticks is None else ticks)
    return im


def map_figure(aspect: float = 1.0):
    """(fig, ax) of a map with room for its colour bar: 7 inches wide, its height after the map's own (height / width)."""
    return plt.subplots(figsize=(MAP[0], min(max(5.64 * aspect + 0.36, 2.2), 12)))


def map_dpi(ax, cells: int) -> float:
    """The dpi that gives a map of 'cells' across two pixels a cell, from config.DPI to 1200: a fine grid stays sharp."""
    return float(np.clip(2 * cells / (ax.get_position().width * ax.figure.get_size_inches()[0]), config.DPI, 1200))


def slice_map(data, box_mpc: float, plane: int, field: str, path: str | Path, norm=None, redshift: float | None = None,
              name: str | None = None, run: str = '', over=None, **kw) -> str:
    """One slice of the box as a map, saved to 'path'. 'data' as imshow wants it (rows vertical: the scripts keep their .T);
    'name' heads it (default: the field's), then the 'run' it is of and the redshift; 'over(ax)' draws on top of it, the rest
    goes to field_image. Saved at map_dpi, cell by cell: nothing blurs them, and a PDF holds each once."""
    fig, ax = map_figure()
    field_image(ax, data, (0, box_mpc, 0, box_mpc), field, norm, **{"interpolation": "none", **kw})
    if over is not None:
        over(ax)
    slice_axes(ax, plane, box_mpc)
    return finish(fig, ax, path, name or MAP_LABELS[field].split(" [")[0], run, at_redshift(redshift), dpi=map_dpi(ax, np.shape(data)[1]))


def region_map(mask, width: float, path: str | Path, *heading, color: str = COLORS[0], over=None, plane: int = 2) -> str:
    """Where a yes/no map (mask[i, j]: i to the right, j up), 'width' Mpc wide, says yes: filled in one colour on white."""
    fig, ax = map_figure()
    z = np.asarray(mask, dtype=float).T
    x = (np.arange(z.shape[0]) + 0.5) * width / z.shape[0]
    ax.contourf(x, x, z, levels=[0.5, 2], colors=[color])
    if over is not None:
        over(ax)
    slice_axes(ax, plane, width)
    return finish(fig, ax, path, *heading)


def outline(ax, mask, width: float, smooth: float = 0.0, color: str = "white") -> None:
    """The edge of a yes/no map of the periodic box as a line over a map of it, the map blurred over 'smooth' Mpc first so
    that the line is smooth, and left open where the region crosses the box's edge."""
    a = np.asarray(mask, dtype=float).T
    n = len(a)
    ky, kx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :]
    a = np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (np.pi * smooth * n / width) ** 2 * (kx**2 + ky**2)), a.shape)
    pad = n // 8
    x = (np.arange(-pad, n + pad) + 0.5) * width / n
    if a.max() > 0.5 > a.min():
        ax.contour(x, x, np.pad(a, pad, mode="wrap"), levels=[0.5], colors=[color], linewidths=1.2)
