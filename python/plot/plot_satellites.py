"""The satellites of the halos of one output, from the merger trees: each satellite's orbit about its host (distance in
units of R200, radial velocity in units of V200) gives its first infall, pericentres and apocentres, its class today
(infalling, first approach, orbiting, backsplash), its mass loss since the peak and whether it was pre-processed in
another group; the satellites that merged into the hosts give measured merging times against Boylan-Kolchin, Ma &
Quataert (2008). Figures: the phase-space diagram (classes, and the median time since infall per cell as Oman et al.
2013 draw it), the census per host-mass bin, the fractions that have been inside and passed a pericentre against
r / R200 today, the mass loss against the time since infall, the pericentres and the first apocentres (Diemer 2017's
splashback radius from apocentres), the merging times, the infall directions against the tidal axes at the host, and
example orbits. 'lamina satellites' measures everything; this script draws its table and keeps it beside the
figures."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root

OUTPUT_DIR = Path(config.figures_path("satellites"))

# lamina satellites' defaults (the GUI's figure set repeats them; only a changed value is passed on)
DEFAULTS = dict(radius="m200m", host_min_particles=1000, min_particles=100, select="peak", x_max=3.0, merged=True,
                web="auto", web_smooth_mpc=3.0, x_edges=(0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3),
                t_edges=(0, 1, 2, 3, 4, 6, 8, 10, 14), mu_edges=(0.003, 0.01, 0.03, 0.1, 0.3, 1), splash_mu_max=0.03,
                n_examples=8, n_boot=200, seed=0, min_count=10)
CLASS_COLORS = ("#b5b5b5", style.COLORS[1], style.COLORS[0], style.COLORS[2])


def lamina_args(args) -> list:
    """The satellites options of the parsed arguments: each one only when it is not lamina's default."""
    a = []
    for k, d in DEFAULTS.items():
        v = getattr(args, k)
        flag = "--" + k.replace("_", "-")
        if k == "merged":
            if not v:
                a.append("--no-merged")
        elif isinstance(d, tuple):
            v = tuple(map(float, v))
            if v != tuple(map(float, d)):
                a += [flag, *map(repr, v)]
        elif isinstance(d, float):
            if abs(float(v) - d) > 1e-6 * max(1.0, abs(d)):
                a += [flag, repr(float(v))]
        elif v != d:
            a += [flag, str(v)]
    if args.mass_edges:
        a += ["--mass-edges", *map(repr, map(float, args.mass_edges))]
    return [str(x) for x in a]


# ---------------------------------------------------------------------------------------------------------- labels

def _names(t, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in t[key]]


def _stat(t, name):
    """The (rows, values, 3) block of one statistic: value, 16% and 84%."""
    names = _names(t, "stat_names")
    off = np.asarray(t["stat_offsets"], int)
    j = names.index(name)
    return np.asarray(t["stat"], float)[:, off[j]:off[j + 1]]


def _rows(t):
    """The host-mass rows with satellites, every row's label and colour."""
    labels = style.mass_labels(t["mass_edges"], "all hosts")
    n = np.asarray(t["count_satellites"])
    return [r for r in range(len(labels)) if n[r] > 0], labels, style.bin_colours(len(labels))


def _err(v):
    """The distances of (..., 3) = (value, 16%, 84%) below and above, for style.line."""
    return [v[..., 0] - v[..., 1], v[..., 2] - v[..., 0]]


def _centres(e):
    e = np.asarray(e, float)
    return 0.5 * (e[1:] + e[:-1])


def _class_names(t):
    return _names(t, "class_names")


def _r200(t):
    return "$R_\\mathrm{200m}$" if t["@radius"] == "m200m" else "$R_\\mathrm{200c}$"


# ---------------------------------------------------------------------------------------------------------- figures

def plot_phase_space(t, where, path):
    """r / R200 against v_r / V200 today: '<path>_classes.png' every satellite coloured by class, '<path>_infall.png' the
    median time since infall per cell (Oman, Hudson & Behroozi 2013's diagram)."""
    x, vr, cls = np.asarray(t["sat_x"], float), np.asarray(t["sat_vr"], float), np.asarray(t["sat_class"], int)
    f = np.isfinite(x) & np.isfinite(vr)
    if not f.any():
        return False
    xm, vm = float(t["@ps_x_max"]), float(t["@ps_vr_max"])
    image = np.asarray(t["ps_t_since_infall"], float)[-1]
    for name in ("classes", "infall"):
        if name == "infall" and not np.isfinite(image).any():
            continue
        fig, ax = style.map_figure()
        if name == "classes":
            for c, (label, color) in enumerate(zip(_class_names(t), CLASS_COLORS)):
                m = f & (cls == c)
                if m.any():
                    ax.scatter(x[m], vr[m], s=8, alpha=0.7, color=color, label=label, lw=0)
        else:
            shown = ax.imshow(image.T, origin="lower", extent=(0, xm, -vm, vm), aspect="auto", cmap="magma")
            fig.colorbar(shown, ax=ax, label="median time since infall [Gyr]")
        style.level(ax, 0)
        style.level(ax, x=1)
        ax.set(xlim=(0, xm), ylim=(-vm, vm), xlabel=f"distance from the host / {_r200(t)}", ylabel="radial velocity / $V_\\mathrm{200}$")
        style.finish(fig, ax, style.part(path, name), "satellites", *where)
    return True


def plot_census(t, where, path):
    """Per host-mass bin: '<path>_classes.png' the classes, '<path>_preprocessed.png' the pre-processed fraction of those
    that fell in, '<path>_infall_time.png' the median time since infall per class."""
    rows, labels, _colors = _rows(t)
    if not rows:
        return False
    names = _class_names(t)
    share = np.asarray(t["count_class"], float)[rows]
    share = share / np.maximum(share.sum(axis=1, keepdims=True), 1)
    xs = np.arange(len(rows), dtype=float)
    shown = [labels[r] for r in rows]

    fig, ax = style.line_figure()
    bottom = np.zeros(len(rows))
    for c, name in enumerate(names):
        ax.bar(xs, share[:, c], 0.7, bottom=bottom, color=CLASS_COLORS[c], ec="white", lw=0.6, label=name)
        bottom += share[:, c]
    style.categories(ax, shown, "host mass")
    ax.set(ylabel="share of the satellites", ylim=(0, 1))
    style.percent(ax.yaxis)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    style.title(ax, "satellites", *where)
    style.save_figure(fig, style.part(path, "classes"))

    pre = _stat(t, "preprocessed")[rows, 0]
    if np.isfinite(pre[:, 0]).any():
        fig, ax = style.line_figure()
        style.line(ax, xs, pre[:, 0], err=_err(pre), color=style.COLORS[0], ls="")
        style.categories(ax, shown, "host mass")
        ax.set(ylabel="satellites once in another group first", ylim=(0, 1))
        style.percent(ax.yaxis)
        style.finish(fig, ax, style.part(path, "preprocessed"), "satellites", *where)

    since = _stat(t, "t_since_infall")[rows]
    if np.isfinite(since[..., 0]).any():
        fig, ax = style.line_figure()
        for j, c in enumerate((1, 2, 3)):
            if np.isfinite(since[:, j, 0]).any():
                style.line(ax, xs + (j - 1) * 0.12, since[:, j, 0], err=_err(since[:, j]), color=CLASS_COLORS[c], ls="", label=names[c])
        style.categories(ax, shown, "host mass")
        ax.set_ylabel("median time since infall [Gyr]")
        style.finish(fig, ax, style.part(path, "infall_time"), "satellites", *where)
    return True


def _per_host(t, x, stat, path, xlabel, ylabel, where, after=None) -> bool:
    """One statistic against x, a line with its bootstrap band per host-mass row; False when none is finite."""
    rows, labels, colors = _rows(t)
    s = _stat(t, stat)
    rows = [r for r in rows if np.isfinite(s[r, :, 0]).any()]
    if not rows:
        return False
    fig, ax = style.line_figure()
    for r in rows:
        style.line(ax, x, s[r, :, 0], color=colors[r], label=labels[r], band=(s[r, :, 1], s[r, :, 2]))
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if after:
        after(ax)
    style.finish(fig, ax, path, "satellites", *where)
    return True


def plot_fractions(t, where, path):
    """Against r / R200 today per host-mass bin: '<path>_ever_inside.png' the fraction that has been inside R200 (beyond
    R200: the backsplash fraction), '<path>_pericentre.png' the fraction that has passed a pericentre."""
    def axes(ax):
        style.level(ax, x=1)
        ax.set_ylim(0, 1.02)
        style.percent(ax.yaxis)

    xlabel = f"distance from the host today / {_r200(t)}"
    drawn = _per_host(t, _centres(t["x_edges"]), "ever_inside", style.part(path, "ever_inside"), xlabel,
                      "satellites that have been inside $R_\\mathrm{200}$", where, axes)
    if drawn:
        _per_host(t, _centres(t["x_edges"]), "peri_passed", style.part(path, "pericentre"), xlabel,
                  "satellites past a pericentre", where, axes)
    return drawn


def plot_mass_loss(t, where, path):
    """Median M / M_peak ('<path>_mass.png') and Vmax / Vmax_peak ('<path>_vmax.png') against the time since infall, per
    host-mass bin."""
    drawn = _per_host(t, _centres(t["t_edges"]), "mass_ratio", style.part(path, "mass"), "time since infall [Gyr]",
                      "median mass / peak mass", where)
    if drawn:
        _per_host(t, _centres(t["t_edges"]), "vmax_ratio", style.part(path, "vmax"), "time since infall [Gyr]",
                  "median $V_\\mathrm{max}$ / its peak", where)
    return drawn


def plot_orbits(t, where, path):
    """Per host-mass bin: '<path>_pericentre.png' the first pericentres in units of R200 at that time, '<path>_count.png'
    the number of pericentres, '<path>_apocentre.png' the first apocentres' percentiles (Diemer 2017: R_sp from the
    75th/87th percentile of the first apocentres)."""
    rows, labels, colors = _rows(t)
    if not rows:
        return False
    hist = np.asarray(t["hist_x_peri1"], float)
    if any(np.nansum(hist[r]) > 0 for r in rows):
        fig, ax = style.line_figure()
        for r in rows:
            if np.nansum(hist[r]) > 0:
                ax.stairs(hist[r], np.asarray(t["peri_edges"], float), color=colors[r], lw=1.8, label=labels[r])
        ax.set(xlabel=f"first pericentre / {_r200(t)}", ylabel="probability density")
        style.finish(fig, ax, style.part(path, "pericentre"), "orbits of the satellites", *where)

    count = np.asarray(t["count_n_peri"], float)
    k = np.arange(count.shape[1])
    fig, ax = style.line_figure()
    for r in rows:
        style.line(ax, k, count[r] / max(count[r].sum(), 1), color=colors[r], label=labels[r])
    ax.set_xticks(k, [str(i) for i in k[:-1]] + [f"{k[-1]} or more"])
    ax.set(xlabel="pericentres passed", ylabel="share of the satellites", ylim=(0, None))
    style.percent(ax.yaxis)
    style.finish(fig, ax, style.part(path, "count"), "orbits of the satellites", *where)

    apo = _stat(t, "x_apo1_pct")[rows]
    if np.isfinite(apo[..., 0]).any():
        pct = np.asarray(t["apo_percentiles"], float)
        fig, ax = style.line_figure()
        for j, color in enumerate(style.shades(len(pct))):
            style.line(ax, np.arange(len(rows)) + (j - 1) * 0.12, apo[:, j, 0], err=_err(apo[:, j]), color=color, ls="",
                       label="median" if pct[j] == 50 else f"{pct[j]:g}% below")
        style.level(ax, 1)
        style.categories(ax, [labels[r] for r in rows], "host mass")
        ax.set_ylabel(f"first apocentre / {_r200(t)}")
        style.finish(fig, ax, style.part(path, "apocentre"), "orbits of the satellites", *where)
    return True


def plot_merging(t, where, path):
    """Merging against Boylan-Kolchin et al. (2008) by infall mass ratio: '<path>_fraction.png' the fraction merged by now
    and the fraction their formula has merged by now (all satellites that fell in, censoring-free), '<path>_ratio.png'
    the measured over predicted merging time of those that merged, '<path>_times.png' each merger's two times."""
    if not _rows(t)[0] or len(t["mrg_host"]) == 0:
        return False
    e = np.asarray(t["mu_edges"], float)
    mu = np.sqrt(e[1:] * e[:-1])
    ratio_label = "satellite mass / host mass at infall"
    merged, predicted = _stat(t, "merged")[-1], _stat(t, "merged_predicted")[-1]
    drawn = np.isfinite(merged[:, 0]).any() or np.isfinite(predicted[:, 0]).any()

    def mass_ratios(ax):
        ax.set_xscale("log")
        style.log_ticks(ax.xaxis)

    if drawn:
        fig, ax = style.line_figure()
        style.line(ax, mu, merged[:, 0], color=style.COLORS[0], label="measured", band=(merged[:, 1], merged[:, 2]))
        style.line(ax, mu, predicted[:, 0], color=style.COLORS[1], label="Boylan-Kolchin et al. (2008)", band=(predicted[:, 1], predicted[:, 2]))
        mass_ratios(ax)
        ax.set(xlabel=ratio_label, ylabel="satellites merged by now", ylim=(0, 1.02))
        style.percent(ax.yaxis)
        style.finish(fig, ax, style.part(path, "fraction"), "mergers of the satellites", *where)

    def ratio_axes(ax):
        style.level(ax, 0)
        mass_ratios(ax)
    _per_host(t, mu, "log_tau_ratio", style.part(path, "ratio"), ratio_label, "log₁₀ merging time measured / predicted", where, ratio_axes)

    tm, tb, m = (np.asarray(t[k], float) for k in ("mrg_tau_merge_gyr", "mrg_tau_bk08_gyr", "mrg_mu_infall"))
    f = np.isfinite(tm) & np.isfinite(tb) & (tm > 0) & (tb > 0)
    if f.any():
        fig, ax = style.map_figure()
        dots = ax.scatter(tb[f], tm[f], c=np.log10(m[f]), s=14, cmap="magma", lw=0)
        fig.colorbar(dots, ax=ax, label="log₁₀ " + ratio_label)
        ends = [min(tb[f].min(), tm[f].min()), max(tb[f].max(), tm[f].max())]
        ax.plot(ends, ends, color=style.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            style.log_ticks(axis)
        ax.set(xlabel="predicted merging time [Gyr]", ylabel="measured merging time [Gyr]")
        style.finish(fig, ax, style.part(path, "times"), "mergers of the satellites", *where)
    return drawn


def plot_infall(t, where, path):
    """The infall directions against the tidal axes at the host (Libeskind et al. 2014: along e_3, the slowest
    collapse, a filament's axis): '<path>_fastest.png' and '<path>_slowest.png', |cos| with e_1 and e_3 against isotropy."""
    if t["@web"] != "tidal":
        return False
    rows, labels, colors = _rows(t)
    h = np.asarray(t["hist_cos_infall"], float)
    if not np.isfinite(h[-1]).any():
        return False
    for p, (name, axis) in enumerate((("fastest", "axis of fastest collapse"), ("slowest", "filament axis"))):
        fig, ax = style.line_figure()
        for r in rows:
            if np.isfinite(h[r, p]).any():
                ax.stairs(h[r, p], np.asarray(t["cos_edges"], float), color=colors[r], lw=1.8, label=labels[r])
        style.level(ax, 1)
        ax.set(xlabel=f"|cos| of the angle between infall and the {axis}", ylabel="satellites / random directions", xlim=(0, 1))
        style.finish(fig, ax, style.part(path, name), "infall of the satellites", *where)
    return True


def plot_examples(t, where, path):
    """'<path>.png', example orbits: r / R200 against time for the heaviest satellites of the most massive host."""
    ex = np.asarray(t["example_x"], float)
    if ex.size == 0 or not np.isfinite(ex).any():
        return False
    names, cls = _class_names(t), np.asarray(t["sat_class"], int)[np.asarray(t["example_sat"], int)]
    fig, ax = style.line_figure()
    for c in np.unique(cls):
        for k, e in enumerate(np.flatnonzero(cls == c)):
            style.line(ax, t["snap_t_gyr"], ex[e], lw=1.4, color=CLASS_COLORS[c], marker=None, label=None if k else names[c])
    style.level(ax, 1)
    ax.set(xlabel="cosmic time [Gyr]", ylabel=f"distance from the host / {_r200(t)}", ylim=(0, max(3.0, float(np.nanmax(ex)) * 1.05)))
    host = int(t["@example_host"])
    style.finish(fig, ax, path, "orbits around one host", f"${style.mass_text(t['host_mass_msun'][host])}$ $M_⊙$", *where)
    return True


def summary(t) -> str:
    cc = np.asarray(t["count_class"])[-1]
    names = _class_names(t)
    pre = _stat(t, "preprocessed")[-1, 0, 0]
    apo = _stat(t, "x_apo1_pct")[-1, :, 0]
    return (f"{int(t['count_satellites'][-1])} satellites of {int(t['count_hosts'][-1])} hosts: "
            + ", ".join(f"{int(n)} {names[c]}" for c, n in enumerate(cc))
            + f"; first apocentres 50/75/87% {apo[0]:.2f}/{apo[1]:.2f}/{apo[2]:.2f} R200; "
            f"pre-processed {pre:.2f}; {int(t['count_merged'][-1])} merged")


def draw(t, base, sim) -> list:
    """The figures of one table at '<base>_<suffix>_<name>.png'; the suffixes drawn."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    where = (sim, style.at_redshift(float(t["@redshift"])))
    return [suffix for suffix, fn in (("phase_space", plot_phase_space), ("census", plot_census),
                                      ("fractions", plot_fractions), ("mass_loss", plot_mass_loss),
                                      ("orbits", plot_orbits), ("merging", plot_merging), ("infall", plot_infall),
                                      ("examples", plot_examples))
            if fn(t, where, Path(f"{base}_{suffix}.png"))]


# ---------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = make_parser("The satellites' orbits from the merger trees: infall, pericentres, backsplash, mass loss, "
                         "pre-processing and merging times (lamina satellites).")
    add_snaps_arg(parser, help="snapshots (default: --snap)")
    g = parser.add_argument_group("hosts and satellites")
    g.add_argument("--radius", choices=("m200m", "m200c"), default=DEFAULTS["radius"])
    g.add_argument("--host-min-particles", type=int, default=DEFAULTS["host_min_particles"])
    g.add_argument("--min-particles", type=int, default=DEFAULTS["min_particles"])
    g.add_argument("--select", choices=("peak", "now"), default=DEFAULTS["select"])
    g.add_argument("--x-max", type=float, default=DEFAULTS["x_max"])
    g.add_argument("--no-merged", dest="merged", action="store_false")
    add_list_arg(g, "--mass-edges", kind=float, default=None, metavar="MSUN")
    g = parser.add_argument_group("web")
    g.add_argument("--web", choices=("auto", "tidal", "none"), default=DEFAULTS["web"])
    g.add_argument("--web-smooth-mpc", type=float, default=DEFAULTS["web_smooth_mpc"])
    g = parser.add_argument_group("statistics")
    add_list_arg(g, "--x-edges", kind=float, default=list(DEFAULTS["x_edges"]), metavar="X")
    add_list_arg(g, "--t-edges", kind=float, default=list(DEFAULTS["t_edges"]), metavar="GYR")
    add_list_arg(g, "--mu-edges", kind=float, default=list(DEFAULTS["mu_edges"]), metavar="MU")
    g.add_argument("--splash-mu-max", type=float, default=DEFAULTS["splash_mu_max"])
    g.add_argument("--n-examples", type=int, default=DEFAULTS["n_examples"])
    g.add_argument("--n-boot", type=int, default=DEFAULTS["n_boot"])
    g.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    g.add_argument("--min-count", type=int, default=DEFAULTS["min_count"])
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
        work = out_dir / f".satellites_{snap:03d}.h5"
        print(f"  snapshot {snap:03d}:")
        try:
            lamina.run("satellites", *lamina.output_args(args.sim, snap, "auto", None), "-o", work, *opts)
            t = lamina.read_table(work)
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            work.unlink(missing_ok=True)
            failed.append(snap)
            continue
        z = float(t["@redshift"])
        base = out_dir / f"satellites_{t['@radius']}_z{z:.2f}"
        work.replace(f"{base}.h5")
        drawn = draw(t, base, args.sim)
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
