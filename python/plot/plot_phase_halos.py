"""Halos in the phase-space fields of a PS-DTFE output: the box's volume and mass by stream count and collapse class,
where the halo centres sit in those per halo-mass bin, the stream count and the multi-stream fraction in shells of
r / R200 around the halos (stacked per mass bin), the phase-space boundary (where the stream count falls most steeply,
the outermost caustic) beside the splashback radius (where the density falls most steeply), with the median profiles
and their log slopes, and the single-stream mass against the mass outside the FoF groups (with the particles: the FoF
and non-FoF mass per stream bin and class). With --accretion the slopes and both radii per bin of the accretion rate
Gamma beside the splashback radius More, Diemer & Kravtsov (2015) and Diemer (2020) give (the splashback test).
'lamina phase-halos' measures everything; this script draws its table and keeps it beside the figures."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root

OUTPUT_DIR = Path(config.figures_path("phase_halos"))

# lamina phase-halos' defaults (the GUI's figure set repeats them; only a changed value is passed on)
DEFAULTS = dict(halo_source="auto", halos="groups", mass="", min_particles=100, streams="streams",
                stream_edges=(3.0, 10.0, 30.0, 100.0), particles="auto", x_max=3.0, x_bins=15, profile_min_cells=2.0,
                n_boot=200, seed=0, min_count=5, boundary="steepest", boundary_level=0.5, log_x_min=0.1, log_x_max=6.0,
                log_bins=60, sg_window=15, sg_order=4, sp_min=0.8, rho_min_particles=1000, stack_coverage=0.8,
                rho_satellites="keep", dk14="fixed")
FLAGS = tuple(DEFAULTS)
ACCRETION_DLNA, GAMMA_EDGES = float(np.log(1.5)), (0.5, 1.5, 3.0)
ACCRETION_DEFAULTS = dict(gamma="dyn", gamma_mass="m200m")


def lamina_args(args) -> list:
    """The phase-halos options of the parsed arguments: each one only when it is not lamina's default."""
    a = []
    for k in FLAGS:
        v, d = getattr(args, k), DEFAULTS[k]
        if isinstance(d, tuple):
            v = tuple(map(float, v))
            if v != d:
                a += ["--" + k.replace("_", "-"), *map(repr, v)]
        elif isinstance(d, float):
            if abs(float(v) - d) > 1e-6 * max(1.0, abs(d)):
                a += ["--" + k.replace("_", "-"), repr(float(v))]
        elif v != d:
            a += ["--" + k.replace("_", "-"), str(v)]
    if args.mass_edges:
        a += ["--mass-edges", *map(repr, map(float, args.mass_edges))]
    if args.trees_dir:
        a += ["--trees-dir", str(args.trees_dir)]
    if args.accretion:
        a.append("--accretion")
        if abs(float(args.accretion_dlna) - ACCRETION_DLNA) > 1e-6:
            a += ["--accretion-dlna", repr(float(args.accretion_dlna))]
        if tuple(map(float, args.gamma_edges)) != GAMMA_EDGES:
            a += ["--gamma-edges", *map(repr, map(float, args.gamma_edges))]
        for k, d in ACCRETION_DEFAULTS.items():
            if getattr(args, k) != d:
                a += ["--" + k.replace("_", "-"), str(getattr(args, k))]
    return [str(x) for x in a]


# ---------------------------------------------------------------------------------------------------------- labels

def _names(t, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in t[key]]


def _frac(v):
    v = np.asarray(v, float)
    s = v.sum(axis=-1, keepdims=True)
    return np.divide(v, s, out=np.zeros_like(v), where=s > 0)


# ---------------------------------------------------------------------------------------------------------- figures

def _splits(t) -> list:
    """The two ways the table splits the box: (name, the parts' names, the x label, the key prefix)."""
    out = [("streams", [n.replace(">=", "≥ ").replace("-", " – ") for n in _names(t, "stream_bin_names")], "number of streams", "bin")]
    if "class_cells" in t:
        out.append(("class", _names(t, "class_names"), "axes collapsed", "class"))
    return out


def plot_box(t, where, path):
    """'<path>_<streams|class>.png': the share of the volume and of the mass per stream bin and per collapse class; with
    the particles '<path>_halos_<streams|class>.png': the mass there inside and outside the FoF groups."""
    def bars(name, labels, xlabel, series, stacked):
        fig, ax = style.line_figure()
        x, below = np.arange(len(labels), dtype=float), np.zeros(len(labels))
        width = 0.7 if stacked else 0.8 / len(series)
        for i, (share, label, color) in enumerate(series):
            at = x if stacked else x + (i - (len(series) - 1) / 2) * width
            ax.bar(at, share, width, bottom=below if stacked else 0, color=color, ec="white", lw=0.6, label=label)
            below = below + share
        ax.set_xticks(x, labels)
        ax.set(xlabel=xlabel, ylabel="share of the box" if not stacked else "share of the mass")
        style.percent(ax.yaxis)
        style.finish(fig, ax, style.part(path, name), "the box by streams" if xlabel != "axes collapsed" else "the box by collapse", *where)

    for name, labels, xlabel, key in _splits(t):
        bars(name, labels, xlabel, [(_frac(t[f"{key}_cells"]), "volume", "#b5b5b5"), (_frac(t[f"{key}_mass"]), "mass", style.COLORS[0])], False)
        p = np.asarray(t.get(f"particle_{key}_counts", np.empty(0)), float)
        if p.sum() > 0:
            bars(f"halos_{name}", labels, xlabel, [(p[:, 0] / p.sum(), "in halos", style.COLORS[0]),
                                                   (p[:, 1] / p.sum(), "outside halos", style.COLORS[1])], True)
    return True


def plot_centres(t, where, path):
    """'<path>_<streams|class>.png': per halo-mass bin the share of the halo centres (by number) in each stream bin and
    collapse class."""
    rows = style.mass_labels(t["mass_edges"])
    for name, labels, xlabel, key in _splits(t):
        if f"halo_{key}_count" not in t:
            continue
        share = _frac(np.asarray(t[f"halo_{key}_count"], float))
        fig, ax = style.line_figure()
        left = np.zeros(len(share))
        for b, (label, color) in enumerate(zip(labels, style.shades(len(labels)))):
            ax.barh(np.arange(len(share)), share[:, b], left=left, color=color, ec="white", lw=0.6, label=label)
            left += share[:, b]
        ax.set_yticks(np.arange(len(share)), rows)
        ax.invert_yaxis()                              # the lightest bin on top, all halos last
        ax.set(xlabel="share of the halos", xlim=(0, 1))
        style.percent(ax.xaxis)
        ax.legend(title=f"{xlabel}\nat the centre", title_fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        style.title(ax, "where the halo centres lie", *where)
        style.save_figure(fig, style.part(path, name))
    return True


def _distance(t) -> str:
    return f"distance from the centre r/${_r_name(t)}$"


def plot_profiles(t, where, path):
    """In shells of r / R200 per mass bin, with bands: '<path>_streams.png' the median of the mean stream count,
    '<path>_multi.png' the mean share of the cells a fold touches, with the median phase-space boundary dotted."""
    counts, multi, boundary = t["stack_mean_streams"], t["stack_multi_fraction"], t["stack_boundary_x"]
    if not np.isfinite(multi[..., 0]).any():
        return False
    rows = style.mass_labels(t["mass_edges"])
    for name, s, ylabel in (("streams", counts, "median number of streams"), ("multi", multi, "share of the shell touched by a fold")):
        fig, ax = style.line_figure()
        for m, color in enumerate(style.bin_colours(len(rows))):
            if np.isfinite(s[m, :, 0]).any():
                style.line(ax, t["x_mid"], s[m, :, 0], color=color, label=rows[m], marker=None, band=(s[m, :, 1], s[m, :, 2]))
                if name == "multi" and np.isfinite(boundary[m, 0]):
                    ax.axvline(boundary[m, 0], color=color, lw=1.2, ls=":")
        if name == "multi":
            if np.isfinite(boundary[:, 0]).any():
                style.dashed(ax, _boundary_text(t), ":")
            ax.set_ylim(0, 1.02)
            style.percent(ax.yaxis)
        else:
            ax.set_yscale("log")
            style.log_ticks(ax.yaxis)
        style.level(ax, x=1)
        ax.set(xlabel=_distance(t), ylabel=ylabel)
        style.finish(fig, ax, style.part(path, name), "streams around the halos", *where)
    return True


def plot_halos(t, where, path):
    """Every halo against its mass: '<path>_streams.png' the mean stream count within R200, '<path>_boundary.png' the
    phase-space boundary in R200."""
    m = t["halo_mass_msun"]
    bx, ms = t["boundary_x"], t["r200_mean_streams"]
    okb = np.isfinite(bx) & (m > 0)
    oks = np.isfinite(ms) & (m > 0)
    if oks.sum() < 3:
        return False
    fig, ax = style.map_figure()
    dots = ax.scatter(m[oks], ms[oks], c=t["r200_multi_fraction"][oks], cmap="magma", s=10, lw=0, vmin=0, vmax=1)
    bar = fig.colorbar(dots, ax=ax, label="share of its volume touched by a fold")
    style.percent(bar.ax.yaxis)
    ax.set_xscale("log")
    ax.set_yscale("log")
    style.log_ticks(ax.yaxis)
    ax.set(xlabel="halo mass [$M_⊙$]", ylabel=f"mean number of streams within ${_r_name(t)}$")
    style.finish(fig, ax, style.part(path, "streams"), "streams in the halos", *where)

    fig, ax = style.line_figure()
    if okb.any():
        ax.scatter(m[okb], bx[okb], s=10, lw=0, color=style.COLORS[0], label="its boundary")
    beyond = t["profiled"].astype(bool) & ~np.isfinite(bx)
    if beyond.any():
        ax.scatter(m[beyond], np.full(beyond.sum(), float(t["@x_max"])), marker="^", s=12, lw=0, color="#b5b5b5", label="farther out")
    style.level(ax, 1)
    ax.set_xscale("log")
    ax.set(xlabel="halo mass [$M_⊙$]", ylabel=f"phase-space boundary / ${_r_name(t)}$")
    style.finish(fig, ax, style.part(path, "boundary"), "edge of the halos in phase space", *where)
    return True


def plot_outside(t, where, path):
    """'<path>.png': the single-stream mass beside the mass outside the FoF groups, from the grid and catalogue and, where
    the table has them, from the particles. How the particles split over both goes to the log."""
    groups = [("one stream", ("@single_mass_fraction", "@single_mass_fraction_particles")),
              ("outside the halos", ("@outside_fof_fraction", "@outside_fof_fraction_particles"))]
    values = np.array([[float(t.get(k, np.nan)) for k in keys] for _name, keys in groups])
    if not np.isfinite(values).any():
        return False
    fig, ax = style.line_figure()
    shown = [(i, label, color) for i, label, color in ((0, "grid and catalogue", style.COLORS[0]), (1, "particles", style.COLORS[1]))
             if np.isfinite(values[:, i]).any()]
    for j, (i, label, color) in enumerate(shown):
        width = 0.7 / len(shown)
        ax.bar(np.arange(2) + (j - (len(shown) - 1) / 2) * width, values[:, i], width, color=color, ec="white", lw=0.6, label=label)
    ax.set_xticks(range(2), [name for name, _keys in groups])
    ax.set(ylabel="share of the mass", ylim=(0, 1))
    style.percent(ax.yaxis)
    if "particle_bin_counts" in t:
        p = np.asarray(t["particle_bin_counts"], float) / np.sum(t["particle_bin_counts"])
        print(f"    particles: one stream {p[0, 0]:.1%} in halos, {p[0, 1]:.1%} outside; touched by a fold {p[1:, 0].sum():.1%} in halos, "
              f"{p[1:, 1].sum():.1%} outside")
    style.finish(fig, ax, path, "mass that has not collapsed", *where)
    return True


def _boundary_text(t):
    """What the table's boundary is: the stream count's steepest fall or a level of the share that a fold touches."""
    if t.get("@boundary_method", "fraction") == "steepest":
        return "steepest fall of the streams"
    return f"{float(t.get('@boundary_level', 0.5)):.0%} touched by a fold"


def _r_name(t):
    return {"m200m": "R_\\mathrm{200m}", "m200c": "R_\\mathrm{200c}"}.get(t["@mass"], "R_\\mathrm{200}")


def _density_kind(t, pre):
    """The density the slopes are drawn from: the particles' where the table has them, else the grid's."""
    for k in ("rho_part", "rho_grid"):
        if f"{pre}log_{k}" in t and np.isfinite(t[f"{pre}log_{k}"][..., 0]).any():
            return k
    return None


def _log_x(ax, t):
    """A log r / R200 axis over the log-spaced profiles' range, plain tick labels."""
    e = np.asarray(t["x_log_edges"], float)
    ax.set_xscale("log")
    ax.set(xlim=(e[0], e[-1]), xlabel=_distance(t))
    style.log_ticks(ax.xaxis)


def _slope_figure(t, pre, kind, labels, colors, path, *heading):
    """The median profiles' log slopes per row, a dot with its bootstrap band where each falls most steeply; dashed,
    where the table has them, the fitted Diemer & Kravtsov (2014) profiles' slopes. False when no row has one."""
    x = np.asarray(t["x_log_mid"], float)
    slope, steepest, low = (t[f"{pre}{k}_{kind}"] for k in ("slope", "sp", "slope_min"))
    if not np.isfinite(slope).any():
        return False
    fig, ax = style.line_figure()
    fitted = np.asarray(t.get(f"{pre}dk14_pinned_{kind}", np.ones(len(slope)))).astype(bool) == 0      # the rows with a fit
    for k, color in enumerate(colors):
        if not np.isfinite(slope[k]).any():
            continue
        style.line(ax, x, slope[k], color=color, label=labels[k], marker=None)
        if fitted[k]:
            style.line(ax, x, np.where(np.isfinite(slope[k]), np.asarray(t[f"{pre}dk14_slope_{kind}"], float)[k], np.nan), color=color,
                       ls="--", lw=1, marker=None)
        if np.isfinite(steepest[k, 0]):
            ax.plot(steepest[k, 0], low[k], "o", ms=7, color=color, zorder=5)
            if np.isfinite(steepest[k, 1:]).all():
                ax.plot(steepest[k, 1:], [low[k]] * 2, color=color, lw=1.2, zorder=4)
    if (fitted & np.isfinite(slope).any(axis=1)).any():
        style.dashed(ax, "fit of Diemer & Kravtsov (2014)")
    style.level(ax, x=1)
    _log_x(ax, t)
    ax.set_ylabel("slope of the density dln ρ/dln r" if kind != "streams" else "slope of the number of streams dln N/dln r")
    style.finish(fig, ax, path, *heading)
    return True


def plot_splashback(t, where, path):
    """Per mass bin against r / R200 on log axes: '<path>_density.png' the median density (particles, else grid) and
    '<path>_streams.png' the median stream count, and '<path>_<density|streams>_slope.png' their log slopes with where
    each falls most steeply (the splashback radius and the outermost caustic)."""
    if "stack_log_streams" not in t:
        return False
    density = _density_kind(t, "stack_")
    if density is None and not np.isfinite(t["stack_log_streams"][..., 0]).any():
        return False
    rows = style.mass_labels(t["mass_edges"])
    colors = style.bin_colours(len(rows))
    x = np.asarray(t["x_log_mid"], float)
    for name, kind, ylabel in (("density", density, "median " + style.MAP_LABELS["density"]), ("streams", "streams", "median number of streams")):
        if kind is None:
            continue
        s = np.asarray(t[f"stack_log_{kind}"], float)
        s = np.where(s > 0, s, np.nan)
        fig, ax = style.line_figure()
        for m, color in enumerate(colors):
            if np.isfinite(s[m, :, 0]).any():
                style.line(ax, x, s[m, :, 0], color=color, label=rows[m], marker=None, band=(s[m, :, 1], s[m, :, 2]))
        style.level(ax, x=1)
        ax.set_yscale("log")
        _log_x(ax, t)
        ax.set_ylabel(ylabel)
        what = "density around the halos" if name == "density" else "streams around the halos"
        style.finish(fig, ax, style.part(path, name), what, *where)
        _slope_figure(t, "stack_", kind, rows, colors, style.part(path, f"{name}_slope"), what, *where)
    return True


def plot_accretion(t, where, path):
    """The splashback test per bin of the accretion rate Gamma, '<path>_<name>.png': the density's and the stream count's
    log slopes (density_slope, streams_slope), the multi-stream fraction (multi), the phase-space boundary against Gamma
    (boundary) and the splashback radius against Gamma beside the fits of More, Diemer & Kravtsov (2015) and Diemer
    (2020, at the sample's median nu200m) (radius). The fits are in R200m: on an axis in R200c they are multiplied by the
    halos' median R200m / R200c, taken linearly in Gamma between the bins' medians."""
    if not bool(t.get("@accretion", False)) or "gamma_stack_multi_fraction" not in t:
        return False
    gf, gb = t["gamma_stack_multi_fraction"], t["gamma_stack_boundary_x"]
    g, bx = np.asarray(t["halo_gamma"], float), np.asarray(t["boundary_x"], float)
    ok = np.asarray(t["profiled"]).astype(bool) & np.isfinite(g) & np.isfinite(bx)
    if not (np.isfinite(gf[..., 0]).any() or ok.any()):
        return False
    r_name = _r_name(t)
    ge = np.asarray(t["gamma_edges"], float)
    labels = [f"Γ below {ge[0]:g}"] + [f"Γ = {a:g} – {b:g}" for a, b in zip(ge[:-1], ge[1:])] + [f"Γ above {ge[-1]:g}"]
    colors = style.shades(len(labels))
    gmed = np.asarray(t["gamma_stack_median"], float)
    density = _density_kind(t, "gamma_stack_")
    heading = ("halos by accretion rate", *where)
    for name, kind in (("density", density), ("streams", "streams")):
        if kind is None or f"gamma_stack_slope_{kind}" not in t \
                or not _slope_figure(t, "gamma_stack_", kind, labels, colors, style.part(path, f"{name}_slope"), *heading):
            print(f"    no {name} slopes per accretion rate")

    if np.isfinite(gf[..., 0]).any():
        fig, ax = style.line_figure()
        for k, color in enumerate(colors):
            if np.isfinite(gf[k, :, 0]).any():
                style.line(ax, t["x_mid"], gf[k, :, 0], color=color, marker=None, label=labels[k], band=(gf[k, :, 1], gf[k, :, 2]))
                if np.isfinite(gb[k, 0]):
                    ax.axvline(gb[k, 0], color=color, lw=1.2, ls=":")
        if np.isfinite(gb[:, 0]).any():
            style.dashed(ax, _boundary_text(t), ":")
        ax.set(xlabel=_distance(t), ylabel="share of the shell touched by a fold", ylim=(0, 1.02))
        style.percent(ax.yaxis)
        style.finish(fig, ax, style.part(path, "multi"), *heading)

    def binned(ax, key, color, marker, label):
        v = np.asarray(t.get(key, np.full((len(gmed), 3), np.nan)), float)
        if np.isfinite(v[:, 0]).any():
            style.line(ax, gmed, v[:, 0], err=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=color, marker=marker, ms=7, ls="", label=label, zorder=5)

    left = min(0.0, float(np.nanmin(g[ok])) if ok.any() else 0.0)
    fig, ax = style.line_figure()
    ax.scatter(g[ok], bx[ok], s=6, color="#c4c4c4", lw=0, label="one halo")
    binned(ax, "gamma_stack_boundary_x", style.COLORS[0], "o", "median of the halos")
    binned(ax, "gamma_stack_sp_streams", style.COLORS[1], "D", "steepest fall of the median profile")
    top = max(2.5, float(np.nanpercentile(bx[ok], 99)) * 1.1) if ok.any() else 2.5
    ax.set(xlabel="accretion rate Γ = dln M/dln a", ylabel=f"phase-space boundary / ${r_name}$", xlim=(left, None), ylim=(0, top))
    style.finish(fig, ax, style.part(path, "boundary"), "edge of the halos in phase space", *where)
    print(f"    {_gamma_text(t)}; Spearman of the accretion rate and the boundary {float(t.get('@gamma_boundary_spearman', np.nan)):.2f} "
          f"({int(t.get('@gamma_boundary_n', 0))} halos)")

    fig, ax = style.line_figure()
    if density is not None:
        binned(ax, f"gamma_stack_sp_{density}", style.COLORS[0], "o", "steepest fall of the density")
        binned(ax, f"gamma_stack_dk14_rsp_{density}", style.COLORS[1], "D", "fit of Diemer & Kravtsov (2014)")
    gg = np.asarray(t["more15_gamma"], float)
    scale, unit = published_scale(t, gg)
    style.line(ax, gg, scale * t["more15_rsp_r200m"], color=style.INK, lw=1.4, marker=None, label="More et al. (2015)" + unit)
    if "diemer20_p75_rsp_r200m" in t and np.isfinite(t["diemer20_p75_rsp_r200m"]).any():
        style.line(ax, gg, scale * t["diemer20_p75_rsp_r200m"], color=style.INK, lw=1.4, ls="--", marker=None,
                   label="Diemer (2020)" + unit)
    ax.set(xlabel="accretion rate Γ = dln M/dln a", ylabel=f"splashback radius / ${r_name}$", xlim=(left, None))
    style.finish(fig, ax, style.part(path, "radius"), "splashback radius", *where)
    return True


def published_scale(t, gamma):
    """What turns a radius in R200m into the figure's R200 at these accretion rates, and what the legend adds where the
    table cannot tell."""
    if t["@mass"] == "m200m":
        return np.ones(len(gamma)), ""
    g, ratio = (np.asarray(t.get(k, []), float) for k in ("gamma_stack_median", "gamma_stack_r200m"))
    ok = np.isfinite(g) & np.isfinite(ratio) if len(ratio) else np.zeros(0, bool)
    if not ok.any():
        return np.ones(len(gamma)), " in $R_\\mathrm{200m}$"
    return np.interp(gamma, g[ok], ratio[ok]), ""


def _gamma_text(t):
    if t.get("@gamma_definition", "dlna") == "dyn":
        return f"accretion rates over one crossing time (dln a = {float(t['@dlna_dyn']):.3g}, {float(t['@t_crossing_gyr']):.2g} Gyr)"
    return f"accretion rates over dln a = {float(t['@accretion_dlna']):.3g}"


def summary(t) -> str:
    parts = [f"{int(t['@n_halos'])} halos ({t['@halos']}, {t['@mass']})",
             f"single-stream {100 * float(t['@single_volume_fraction']):.1f}% of the volume, "
             f"{100 * float(t['@single_mass_fraction']):.1f}% of the mass",
             f"outside FoF {100 * float(t['@outside_fof_fraction']):.1f}%"]
    b = t["stack_boundary_x"][-1]
    if np.isfinite(b[0]):
        parts.append(f"median boundary {b[0]:.2f} R200")
    for k, lab in (("stack_sp_rho_part", "particles"), ("stack_sp_rho_grid", "grid")):
        if k in t and np.isfinite(t[k][-1, 0]):
            parts.append(f"R_sp {t[k][-1, 0]:.2f} R200 ({lab})")
            break
    return "; ".join(parts)


def draw(t, base, sim) -> list:
    """The figures of one table at '<base>_<suffix>_<name>.png'; the suffixes drawn."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    where = (sim, style.at_redshift(float(t["@redshift"])))
    return [suffix for suffix, fn in (("box", plot_box), ("centres", plot_centres), ("profiles", plot_profiles),
                                      ("halos", plot_halos), ("outside", plot_outside), ("splashback", plot_splashback),
                                      ("accretion", plot_accretion))
            if fn(t, where, Path(f"{base}_{suffix}.png"))]


# ---------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = make_parser("Halos against stream count and collapse class, and their splashback boundary.")
    add_snaps_arg(parser, help="snapshots (default: --snap)")
    g = parser.add_argument_group("halos")
    g.add_argument("--halo-source", choices=("auto", "catalogue", "trees"), default=DEFAULTS["halo_source"])
    g.add_argument("--halos", choices=("groups", "centrals", "subhalos"), default=DEFAULTS["halos"])
    g.add_argument("--mass", choices=("", "m200c", "m200m", "fof", "subhalo"), default=DEFAULTS["mass"])
    g.add_argument("--min-particles", type=int, default=DEFAULTS["min_particles"])
    add_list_arg(g, "--mass-edges", kind=float, default=None, metavar="MSUN")
    g.add_argument("--trees-dir", type=Path, default=None)
    g = parser.add_argument_group("phase space")
    g.add_argument("--streams", choices=("streams", "cell_streams"), default=DEFAULTS["streams"])
    add_list_arg(g, "--stream-edges", kind=float, default=list(DEFAULTS["stream_edges"]), metavar="N")
    g.add_argument("--particles", choices=("auto", "yes", "no"), default=DEFAULTS["particles"])
    g = parser.add_argument_group("profiles")
    g.add_argument("--x-max", type=float, default=DEFAULTS["x_max"])
    g.add_argument("--x-bins", type=int, default=DEFAULTS["x_bins"])
    g.add_argument("--profile-min-cells", type=float, default=DEFAULTS["profile_min_cells"])
    g.add_argument("--n-boot", type=int, default=DEFAULTS["n_boot"])
    g.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    g.add_argument("--min-count", type=int, default=DEFAULTS["min_count"])
    g = parser.add_argument_group("boundary and splashback radius")
    g.add_argument("--boundary", choices=("steepest", "fraction"), default=DEFAULTS["boundary"],
                   help="steepest: the steepest fall of the stream count; fraction: where the share touched by a fold falls below --boundary-level")
    g.add_argument("--boundary-level", type=float, default=DEFAULTS["boundary_level"])
    g.add_argument("--log-x-min", type=float, default=DEFAULTS["log_x_min"])
    g.add_argument("--log-x-max", type=float, default=DEFAULTS["log_x_max"])
    g.add_argument("--log-bins", type=int, default=DEFAULTS["log_bins"])
    g.add_argument("--sg-window", type=int, default=DEFAULTS["sg_window"])
    g.add_argument("--sg-order", type=int, default=DEFAULTS["sg_order"])
    g.add_argument("--sp-min", type=float, default=DEFAULTS["sp_min"])
    g.add_argument("--stack-coverage", type=float, default=DEFAULTS["stack_coverage"])
    g.add_argument("--rho-min-particles", type=int, default=DEFAULTS["rho_min_particles"])
    g.add_argument("--dk14", choices=("fixed", "free", "none"), default=DEFAULTS["dk14"],
                   help="Diemer & Kravtsov (2014) fit: some slopes fixed, all free, or none")
    g.add_argument("--rho-satellites", choices=("keep", "remove"), default=DEFAULTS["rho_satellites"],
                   help="density profiles with (keep) or without (remove) satellites")
    g = parser.add_argument_group("accretion")
    g.add_argument("--accretion", action="store_true",
                   help="profiles and boundary by accretion rate")
    g.add_argument("--accretion-dlna", type=float, default=ACCRETION_DLNA)
    add_list_arg(g, "--gamma-edges", kind=float, default=list(GAMMA_EDGES), metavar="GAMMA")
    g.add_argument("--gamma", choices=("dyn", "dlna"), default=ACCRETION_DEFAULTS["gamma"])
    g.add_argument("--gamma-mass", choices=("m200m", "subhalo"), default=ACCRETION_DEFAULTS["gamma_mass"])
    add_out_arg(parser, f"{OUTPUT_DIR}/<sim>")
    args = parser.parse_args(argv)
    style.apply()
    use_data_root(args.data_root)
    lamina.binary()
    snaps = args.snaps if args.snaps else [args.snap]
    out_dir = Path(args.out).expanduser() if args.out else OUTPUT_DIR / args.sim
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = lamina_args(args)
    failed, written = [], []
    for snap in snaps:
        work = out_dir / f".phase_halos_{snap:03d}.h5"
        print(f"  snapshot {snap:03d}:")
        try:
            lamina.run("phase-halos", *lamina.output_args(args.sim, snap, args.method, args.prefix), "-o", work, *opts)
            t = lamina.read_table(work)
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            work.unlink(missing_ok=True)
            failed.append(snap)
            continue
        z = float(t["@redshift"])
        tag = args.prefix or t["@method"]
        base = out_dir / f"phase_halos_{tag}_{t['@halos']}_{t['@mass']}_{t['@stream_field']}_z{z:.2f}"
        work.replace(f"{base}.h5")
        drawn = draw(t, base, args.sim)
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
