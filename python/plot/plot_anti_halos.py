"""A dark-matter-only (DMO) run against its mirror universe (lamina dmo --invert: the same initial field with its sign
flipped), where every void of the run is made of the matter that forms a halo in the mirror (an anti-halo). The two
universes side by side, how opposite they stay, how dense, large and round the anti-halos are for the mass of their halo,
how they grow, and, with a void catalogue, how the DMO run's voids match them. 'lamina anti-halos' measures everything
(src/analysis/tools/tool_antihalos.cc); this script draws its table, one thing per figure, each as a PNG and a PDF, and
keeps the table beside them.

  plot_anti_halos.py --dmo dmo300 --mirror mirror300 [--voids dmo300/grids/ps_output.voids_gatenone.h5] [--out DIR]
  plot_anti_halos.py --table anti_halos.h5 [--out DIR]"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import add_list_arg, new_parser, sim_dir, use_data_root

VOID, HALO, START = style.COLORS[:3]
DENSITY = LogNorm(0.1, 30)                            # one density scale for both maps
OUTLINED = 12                                         # regions outlined on the maps: the most massive ones
PIECE = 1 / 40                                        # and only where they show: at least a disc of this share of the box
TITLE = "voids as inverted halos"


def _mass_axis(ax, label="halo mass [$M_⊙$]"):
    ax.set_xscale("log")
    style.log_ticks(ax.xaxis, plain=False)
    ax.set_xlabel(label)


def _by_mass(ax, t, key, color, label=None, band=False):
    """The median per mass bin; 'band' shades the middle 68% of the halos."""
    y = t["bin_" + key]
    style.line(ax, t["bin_mass_msun"][:, 1], y[:, 1], color=color, label=label, band=(y[:, 0], y[:, 2]) if band else None)


def maps(t, out):
    """The same slab in both universes; the outlines are the same matter: the largest halos of the inverted one."""
    label = t.get("map_outline", t["map_label"])
    box, n = float(t["@box_mpc"]), len(label)
    cells = np.bincount(label[label >= 0].ravel(), minlength=len(t["mass_msun"]))
    top = [h for h in np.argsort(-t["mass_msun"], kind="stable") if cells[h] >= np.pi * (n * PIECE) ** 2][:OUTLINED]

    def outlines(ax):
        for h in top:
            style.outline(ax, label == h, box, box / 200)
    return [style.slice_map(np.asarray(t[key]).T, box, int(t["@map_axis"]), "density", out / f"{name}.png", norm=DENSITY, redshift=t["@redshift"],
                            run=run, over=outlines)
            for key, name, run in (("map_dmo", "universe", ""), ("map_mirror", "inverted_universe", "inverted universe"))]


def opposite(t, out):
    """The correlation of the two density fields against scale, at the first and the last redshift."""
    fig, ax = style.line_figure()
    x = 2 * np.pi / t["k_per_mpc"]
    z = np.atleast_1d(t.get("history_redshift", [float(t["@redshift"])]))
    top = 0.1
    for i, color in {0: HALO, len(z) - 1: VOID}.items():
        r = t.get(f"cross_correlation_z{i}", t["cross_correlation"])
        style.line(ax, x, r, color=color, marker=None, label=style.at_redshift(z[i]))
        top = max(top, r[-1] + 0.05)
    ax.set_xscale("log")
    ax.set_xlim(x.max() * 1.05, x.min())
    style.log_ticks(ax.xaxis)
    style.level(ax, 0, "unrelated")
    ax.set(ylim=(-1.02, top), xlabel="scale [Mpc]", ylabel="cross-correlation coefficient")
    return style.finish(fig, ax, out / "opposite_universes.png", "a universe and its inverse")


def density(t, out):
    fig, ax = style.line_figure()
    _by_mass(ax, t, "anti_density", VOID, "voids", band=True)
    q = t["bin_anti_density"]                         # the band of the smallest halos may leave the figure
    style.from_zero(ax, min(1.05 * np.nanmax(q[:, 2]), 2 * np.nanmax(q[:, 1])))
    _mass_axis(ax)
    style.level(ax, float(t["@spherical_density"]), "spherical model")
    ax.set_ylabel("void density ρ/ρ̄")
    return style.finish(fig, ax, out / "void_density_by_halo_mass.png", TITLE, style.at_redshift(t["@redshift"]))


def radius(t, out):
    fig, ax = style.line_figure()
    _by_mass(ax, t, "anti_radius_mpc", VOID, band=True)
    style.from_zero(ax, 1.02 * np.nanmax(t["bin_anti_radius_mpc"][:, 2]))
    _mass_axis(ax)
    ax.set_ylabel("void radius [Mpc]")
    return style.finish(fig, ax, out / "void_radius_by_halo_mass.png", TITLE, style.at_redshift(t["@redshift"]))


def filled(t, out):
    """The share of the volume, and of the mass, that lies in anti-halos above a mass."""
    fig, ax = style.line_figure()
    top = 0
    for key, color in (("volume", VOID), ("mass", HALO)):
        y = np.where(t[f"cumulative_{key}_fraction"] > 0, t[f"cumulative_{key}_fraction"], np.nan)
        style.line(ax, t["cumulative_mass_msun"], y, color=color, marker=None, label=key)
        top = max(top, y[0])
    style.from_zero(ax, top, percent=True)
    _mass_axis(ax, "minimum halo mass [$M_⊙$]")
    ax.set_ylabel("fraction in voids")
    return style.finish(fig, ax, out / "universe_in_voids.png", TITLE, style.at_redshift(t["@redshift"]))


def shape(t, out):
    if not np.isfinite(t["bin_anti_ca"][:, 1]).any():
        return None
    fig, ax = style.line_figure()
    for key, color, name in (("anti_ca", VOID, "void"), ("halo_ca", HALO, "its halo"), ("patch_ca", START, "their matter at the start")):
        _by_mass(ax, t, key, color, name)
    ax.set(ylim=(0, 1), ylabel="median axis ratio c/a")
    _mass_axis(ax)
    return style.finish(fig, ax, out / "shape_by_halo_mass.png", TITLE, style.at_redshift(t["@redshift"]))


def alignment(t, out):
    """How well the void's long axis and the halo's short axis keep to the direction of the strongest initial expansion."""
    if "bin_cos_strain_anti_major" not in t or not np.isfinite(t["bin_cos_strain_anti_major"][:, 1]).any():
        return None
    fig, ax = style.line_figure()
    for key, color, name in (("cos_strain_anti_major", VOID, "long axis of the void"), ("cos_strain_halo_minor", HALO, "short axis of its halo")):
        _by_mass(ax, t, key, color, name)
    style.level(ax, 0.5, "unrelated directions")
    ax.set(ylim=(0, 1), ylabel="median |cos θ|")
    _mass_axis(ax)
    return style.finish(fig, ax, out / "alignment_by_halo_mass.png", TITLE, "angle to the first expansion axis", style.at_redshift(t["@redshift"]))


def growth(t, out):
    if "history_anti_growth_pct" not in t:
        return None
    fig, ax = style.line_figure()
    q = t["history_anti_growth_pct"]
    style.line(ax, 1 + t["history_redshift"], q[:, 1], color=VOID, band=(q[:, 0], q[:, 2]))
    style.redshift_axis(ax, t["history_redshift"])
    style.from_zero(ax, 1.02 * np.nanmax(q[:, 2]))
    ax.set_ylabel("$V/V_\\mathrm{initial}$")
    return style.finish(fig, ax, out / "void_growth.png", TITLE)


def shape_history(t, out):
    if "history_anti_ca_pct" not in t:
        return None
    fig, ax = style.line_figure()
    for key, color, name in (("anti", VOID, "void"), ("halo", HALO, "its halo")):
        style.line(ax, 1 + t["history_redshift"], t[f"history_{key}_ca_pct"][:, 1], color=color, label=name)
    style.redshift_axis(ax, t["history_redshift"])
    ax.set(ylim=(0, 1), ylabel="median axis ratio c/a")
    return style.finish(fig, ax, out / "shape_over_time.png", TITLE)


def homes(t, out):
    """The share of the DMO run's voids (their minima) in anti-halos above a mass, against random points."""
    if "voids" not in t:
        return None
    fig, ax = style.line_figure()
    x = t["cumulative_mass_msun"]
    style.line(ax, x, t["voids"]["cumulative_home_fraction"], color=VOID, marker=None, label="centres of voids")
    style.line(ax, x, t["cumulative_volume_fraction"], color=style.MUTED, marker=None, ls="--", label="random points")
    style.from_zero(ax, 1, percent=True)
    _mass_axis(ax, "minimum halo mass [$M_⊙$]")
    ax.set_ylabel("fraction in anti-halos")
    return style.finish(fig, ax, out / "voids_are_inverted_halos.png", TITLE, style.at_redshift(t["@redshift"]))


def depth(t, out):
    """Each void's depth against the mass of the halo its matter forms in the inverted universe."""
    if "voids" not in t:
        return None
    v = t["voids"]
    s = v["home_deepest"].astype(bool)
    if s.sum() < 3:
        return None
    fig, ax = style.line_figure()
    ax.scatter(v["home_mass_msun"][s], v["delta"][s], s=12, lw=0, color=VOID, alpha=0.6)
    _mass_axis(ax)
    ax.set(ylim=(np.floor(10 * v["delta"][s].min()) / 10, 0), ylabel="central density contrast δ")
    return style.finish(fig, ax, out / "void_depth_by_halo_mass.png", TITLE, style.at_redshift(t["@redshift"]))


FIGURES = (opposite, density, radius, filled, shape, alignment, growth, shape_history, homes, depth)


def draw(t, out) -> list:
    """Every figure the table holds, into the folder 'out'; their names."""
    style.apply()
    return maps(t, out) + [name for name in (fn(t, out) for fn in FIGURES) if name]


def main(argv=None):
    p = new_parser(description="The voids of a DMO run beside the halos of its inverted universe.")
    p.add_argument("--data-root", type=Path, default=None, help="the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
    p.add_argument("--sim", default=None, help="the DMO run, by its simulation's name")
    p.add_argument("--dmo", type=Path, help="the DMO run's folder, or one of its snapshots")
    p.add_argument("--twin", dest="dmo", type=Path, help=argparse.SUPPRESS)       # (its name before 2027)
    p.add_argument("--mirror", help="the inverted run's folder, or its snapshot of the same redshift")
    p.add_argument("--voids", type=Path, help="the DMO run's void catalogue, to match with the halos")
    p.add_argument("--min-particles", type=int, default=100, help="least particles per halo (default 100)")
    p.add_argument("--shape-particles", type=int, default=300, help="least particles for a shape (default 300)")
    add_list_arg(p, "--mass-edges", kind=float, default=None, metavar="MSUN", help="lower edges of the mass bins")
    p.add_argument("--table", type=Path, help="draw this table instead of measuring")
    p.add_argument("--out", type=Path, default=None, help="folder for the figures and the table")
    args = p.parse_args(argv)
    if not args.table and not ((args.dmo or args.sim) and args.mirror):
        p.error("give --dmo (or --sim) and --mirror, or --table")
    out = (args.out or Path(config.figures_path("anti_halos")) / (args.sim or "")).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    table = args.table
    if not table:
        use_data_root(args.data_root)
        table = out / "anti_halos.h5"
        opts = ["--min-particles", args.min_particles, "--shape-particles", args.shape_particles]
        opts += ["--voids", args.voids] if args.voids else []
        opts += ["--mass-edges", *map(repr, args.mass_edges)] if args.mass_edges else []
        mirror = Path(args.mirror).expanduser()
        dmo = args.dmo or sim_dir(args.sim)
        try:
            lamina.run("anti-halos", dmo, mirror if mirror.exists() or not args.sim else sim_dir(args.mirror), "-o", table, *opts)
        except RuntimeError as e:
            raise SystemExit(str(e))
    t = lamina.read_table(table)
    if "map_twin" in t:                               # a table made before 2027
        t["map_dmo"] = t.pop("map_twin")
    done = draw(t, out)
    if "voids" in t:
        print(f"    {float(t['@home_fraction']):.0%} of {len(t['voids']['delta'])} voids have their centre in an anti-halo")
    print(f"    {len(done)} figure(s) under {out}")


if __name__ == "__main__":
    main()
