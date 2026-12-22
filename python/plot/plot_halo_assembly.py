"""Halo assembly against environment: the formation redshift z_f, the accretion rate Gamma = dlnM/dlna and the major-merger
rate of the halos per halo-mass bin, against the distance to the nearest void in its radius (r / R_v) and per cosmic-web
class; the same at fixed mass (z_f and Gamma ranked among halos of nearly the same mass, the mergers over the mean at
that mass), where an environment effect beyond mass (assembly bias) shows; and the median mass histories M(z) / M0 per
environment. 'lamina halo-assembly' measures everything from the merger trees, the group catalogue and the grids; this
script draws its table and keeps it beside the figures."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np

from dtfelib import config, lamina, settings
from dtfelib import figures as style
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root

OUTPUT_DIR = Path(config.figures_path("halo_assembly"))

# lamina halo-assembly's defaults (the GUI's figure set repeats them; only a changed value is passed on)
DEFAULTS = dict(halo_source="auto", halos="centrals", mass="", min_particles=100, formation_fraction=0.5,
                accretion_dlna=0.405465, major_ratio=0.25, minor_ratio=0.1, merger_z=2.0, web="tidal",
                web_smooth_mpc=3.0, lambda_th=0.0, x_edges=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0), rank_dex=0.2,
                n_boot=200, seed=0, min_count=10)
FLAGS = ("halo_source", "halos", "mass", "min_particles", "formation_fraction", "accretion_dlna", "major_ratio",
         "minor_ratio", "merger_z", "web", "web_smooth_mpc", "lambda_th", "x_edges", "rank_dex", "n_boot", "seed",
         "min_count")
# the figures against an environment: (name, {quantity: (its line's label, ...)}, y label, the level of no effect)
AGAINST = (("formation", {"z_form": None}, "median formation redshift", None),
           ("accretion", {"gamma": None}, "median accretion rate Γ = dln M/dln a", None),
           ("mergers", {"major_merger_rate": None}, "major mergers per unit redshift", None),
           ("fixed_mass_ranks", {"rank_z_form": "formation redshift", "rank_gamma": "accretion rate"}, "rank among halos of the same mass", 0.5),
           ("fixed_mass_mergers", {"major_merger_ratio": None}, "major mergers / mean at that mass", 1.0))


def lamina_args(args) -> list:
    """The halo-assembly options of the parsed arguments: each one only when it is not lamina's default."""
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
    if args.sample != "resolved":
        a += ["--sample", args.sample]
    if args.radius != "r_v":
        a += ["--radius", args.radius]
    if args.keep_overlaps:
        a.append("--keep-overlaps")
    if args.trees_dir:
        a += ["--trees-dir", str(args.trees_dir)]
    return [str(x) for x in a]


# ---------------------------------------------------------------------------------------------------------- labels

def _names(t, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in t[key]]


def _x_centres(t):
    e = np.asarray(t["x_edges"], float)
    last = e[-1] + (e[-1] - e[-2] if len(e) > 1 else 1.0)
    return 0.5 * (e + np.append(e[1:], last)), np.append(e[1:], np.inf)


def _xlabel(t) -> str:
    return "distance to the nearest void / its radius " + ("$R_v$" if t["@radius"] == "r_v" else "$R_\\mathrm{eff}$")


# ---------------------------------------------------------------------------------------------------------- figures

def plot_against(t, where, path, which):
    """'<path>_<formation|accretion|mergers|fixed_mass_ranks|fixed_mass_mergers>.png': per mass row against r / R_v
    (which 'x') or the web class; at fixed mass over all halos."""
    names = _names(t, "stat_names")
    key = "stat_x" if which == "x" else "stat_web"
    if key not in t:
        return False
    st = t[key]
    if not np.isfinite(st[..., 0, 0]).any():
        return False
    rows = style.mass_labels(t["mass_edges"])
    n = st.shape[0]
    xs = _x_centres(t)[0] if which == "x" else np.arange(4, dtype=float)
    for name, quantities, ylabel, level in AGAINST:
        if len(quantities) > 1 or level is not None:           # at fixed mass: every halo
            lines = [(n - 1, k, label, color) for (k, label), color in zip(quantities.items(), style.COLORS)]
        else:
            lines = [(m, k, rows[m], color) for k in quantities for m, color in enumerate(style.bin_colours(n))]
        fig, ax = style.line_figure()
        for i, (m, k, label, color) in enumerate(lines):
            v = st[m, :, names.index(k)]
            aside = 0.0 if which == "x" else (i - (len(lines) - 1) / 2) * 0.1        # side by side in a class
            style.line(ax, xs + aside, v[:, 0], err=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=color, label=label,
                       ls="-" if which == "x" else "")
        if level is not None:
            style.level(ax, level)
        if which == "x":
            style.level(ax, x=1)
            ax.set_xlabel(_xlabel(t))
        else:
            ax.set_xticks(xs, _names(t, "web_names"))
            ax.set(xlabel="place in the cosmic web", xlim=(-0.5, 3.5))
        ax.set_ylabel(ylabel)
        style.finish(fig, ax, style.part(path, name), "halo assembly", *where)
    return True


def plot_histories(t, where, path):
    """'<path>_<rv|web>.png': the median mass history M(z) / M0 of all halos per r / R_v bin and per web class."""
    z = np.asarray(t["mah_redshift"], float)
    if len(z) < 2:
        return False
    e, hi = np.asarray(t["x_edges"], float), _x_centres(t)[1]
    sets = [("rv", t["mah_x"][-1], [f"{a:g} – {b:g} $R_v$" if np.isfinite(b) else f"beyond {a:g} $R_v$" for a, b in zip(e, hi)],
             "distance to a void")]
    if "mah_web" in t:
        sets.append(("web", t["mah_web"][-1], _names(t, "web_names"), None))
    for name, histories, labels, legend_title in sets:
        fig, ax = style.line_figure()
        for h, label, color in zip(histories, labels, style.shades(len(labels))):
            if np.isfinite(h).sum() > 1:
                style.line(ax, 1 + z, h, color=color, label=label, marker=None)
        if np.isfinite(t["mah_all"][-1]).sum() > 1:
            style.line(ax, 1 + z, t["mah_all"][-1], color=style.INK, label="all halos", marker=None, ls="--", lw=1.2)
        style.level(ax, float(t["@formation_fraction"]))
        ax.set_yscale("log")
        style.log_ticks(ax.yaxis)
        style.redshift_axis(ax, z)
        ax.set_ylabel("median mass / mass at the end")
        style.legend(ax, title=legend_title, title_fontsize=9)
        style.title(ax, "how the halos grew", *where)
        style.save_figure(fig, style.part(path, name))
    return True


def plot_halos(t, where, path):
    """Every halo, '<path>_formation.png': z_f against mass coloured by r / R_v; '<path>_rank.png': its fixed-mass rank
    against r / R_v."""
    m, zf, x = t["halo_mass_msun"], t["z_form"], t["halo_x"]
    ok = np.isfinite(zf) & (m > 0) & np.isfinite(x)
    if ok.sum() < 3:
        return False
    late = t["z_form_censored"].astype(bool)
    fig, ax = style.map_figure()
    dots = ax.scatter(m[ok & ~late], zf[ok & ~late], c=np.minimum(x[ok & ~late], 3), cmap="magma", s=10, lw=0, vmin=0, vmax=3)
    if (ok & late).any():
        ax.scatter(m[ok & late], zf[ok & late], color="#b5b5b5", marker="^", s=12, lw=0, label="at least (its branch ends)")
        ax.legend()
    ax.set_xscale("log")
    ax.set(xlabel="halo mass [$M_⊙$]", ylabel="formation redshift")
    fig.colorbar(dots, ax=ax, label=_xlabel(t), extend="max")
    style.title(ax, "when the halos formed", *where)
    style.save_figure(fig, style.part(path, "formation"))

    rank = t["rank_z_form"]
    ok = np.isfinite(rank) & np.isfinite(x) & (x <= 6)
    fig, ax = style.line_figure()
    ax.scatter(x[ok], rank[ok], s=8, alpha=0.5, lw=0, color=style.COLORS[0])
    style.level(ax, 0.5)
    style.level(ax, x=1)
    ax.set(xlabel=_xlabel(t), ylabel="formation redshift's rank at the same mass", xlim=(0, None), ylim=(0, 1))
    style.finish(fig, ax, style.part(path, "rank"), "when the halos formed", *where)
    return True


def summary(t) -> str:
    names = _names(t, "stat_names")
    st = t["stat_x"][-1]
    xs, hi = _x_centres(t)
    e = np.asarray(t["x_edges"], float)
    r = names.index("rank_z_form")
    parts = [f"{int(t['@n_halos'])} halos ({t['@halos']}, {t['@mass']}), {int(t['@n_voids'])} voids, "
             f"{int(t['@n_censored'])} z_f lower limits"]
    parts += [f"z_f rank {e[g]:g}-{hi[g]:g} R: {st[g, r, 0]:.2f}" for g in range(len(e)) if np.isfinite(st[g, r, 0])]
    return "; ".join(parts)


def draw(t, base, sim) -> list:
    """The figures of one table at '<base>_<suffix>_<name>.png'; the suffixes drawn."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    where = (sim, style.at_redshift(float(t["@redshift"])))
    return [suffix for suffix, fn in (("rv", lambda a, b, c: plot_against(a, b, c, "x")),
                                      ("web", lambda a, b, c: plot_against(a, b, c, "web")),
                                      ("histories", plot_histories), ("halos", plot_halos))
            if fn(t, where, Path(f"{base}_{suffix}.png"))]


# ---------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = make_parser("Halo formation, accretion and mergers against r / R_v and the web class, also at fixed mass "
                         "(lamina halo-assembly).")
    add_snaps_arg(parser, help="snapshots (default: --snap)")
    g = parser.add_argument_group("halos")
    g.add_argument("--halo-source", choices=("auto", "catalogue", "trees"), default=DEFAULTS["halo_source"])
    g.add_argument("--halos", choices=("centrals", "groups", "subhalos"), default=DEFAULTS["halos"])
    g.add_argument("--mass", choices=("", "m200c", "m200m", "fof", "subhalo"), default=DEFAULTS["mass"])
    g.add_argument("--min-particles", type=int, default=DEFAULTS["min_particles"])
    add_list_arg(g, "--mass-edges", kind=float, default=None, metavar="MSUN")
    g.add_argument("--trees-dir", type=Path, default=None)
    g = parser.add_argument_group("assembly")
    g.add_argument("--formation-fraction", type=float, default=DEFAULTS["formation_fraction"])
    g.add_argument("--accretion-dlna", type=float, default=DEFAULTS["accretion_dlna"])
    g.add_argument("--major-ratio", type=float, default=DEFAULTS["major_ratio"])
    g.add_argument("--minor-ratio", type=float, default=DEFAULTS["minor_ratio"])
    g.add_argument("--merger-z", type=float, default=DEFAULTS["merger_z"])
    g = parser.add_argument_group("environment")
    g.add_argument("--web", choices=("tidal", "caustic", "none"), default=DEFAULTS["web"])
    g.add_argument("--web-smooth-mpc", type=float, default=DEFAULTS["web_smooth_mpc"])
    g.add_argument("--lambda-th", type=float, default=DEFAULTS["lambda_th"])
    add_list_arg(g, "--x-edges", kind=float, default=list(DEFAULTS["x_edges"]), metavar="X")
    g.add_argument("--sample", choices=("resolved", "deep"), default="resolved")
    g.add_argument("--radius", choices=("r_v", "r_eff"), default="r_v")
    g.add_argument("--keep-overlaps", action="store_true")
    g = parser.add_argument_group("statistics")
    g.add_argument("--rank-dex", type=float, default=DEFAULTS["rank_dex"])
    g.add_argument("--n-boot", type=int, default=DEFAULTS["n_boot"])
    g.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    g.add_argument("--min-count", type=int, default=DEFAULTS["min_count"])
    add_out_arg(parser, f"{OUTPUT_DIR}/<sim>")
    settings.add_smoothing_mpc_arg(parser)
    args = parser.parse_args(argv)
    style.apply()
    settings.apply_smoothing_args(args, "halo-assembly")
    use_data_root(args.data_root)
    lamina.binary()
    snaps = args.snaps if args.snaps else [args.snap]
    out_dir = Path(args.out).expanduser() if args.out else OUTPUT_DIR / args.sim
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = lamina_args(args)
    failed, written = [], []
    for snap in snaps:
        work = out_dir / f".halo_assembly_{snap:03d}.h5"
        print(f"  snapshot {snap:03d}:")
        try:
            lamina.run("halo-assembly", *lamina.output_args(args.sim, snap, args.method, args.prefix), "-o", work,
                       *lamina.catalogue_args(), *opts)
            t = lamina.read_table(work)
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            work.unlink(missing_ok=True)
            failed.append(snap)
            continue
        z = float(t["@redshift"])
        tag = args.prefix or t["@method"]
        kind = f"{t['@halos']}_{t['@mass']}_{t['@web']}" + ("" if t["@sample"] == "resolved" else f"_{t['@sample']}") \
            + (f"_{settings.smoothing_tag()}" if settings.smoothing_tag() else "")
        base = out_dir / f"halo_assembly_{tag}_{kind}_z{z:.2f}"
        work.replace(f"{base}.h5")
        drawn = draw(t, base, args.sim)
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
