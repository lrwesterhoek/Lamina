"""Halo assembly against environment: the formation redshift z_f, the accretion rate Gamma = dlnM/dlna and the major-merger
rate of the halos per halo-mass bin, against the distance to the nearest void in its radius (r / R_v) and per cosmic-web
class; the same at fixed mass (z_f and Gamma ranked among halos of nearly the same mass, the mergers over the mean at
that mass), where an environment effect beyond mass (assembly bias) shows; and the median mass histories M(z) / M0 per
environment. 'lamina halo-assembly' measures everything from the merger trees, the group catalogue and the grids; this
script draws its table and keeps it beside the figures."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import numpy as np

from dtfelib import lamina
from dtfelib import figures as style

# the figures against an environment: (name, {quantity: (its line's label, ...)}, y label, the level of no effect)
AGAINST = (("formation", {"z_form": None}, "median formation redshift", None),
           ("accretion", {"gamma": None}, "median accretion rate Γ", None),
           ("mergers", {"major_merger_rate": None}, "major mergers per unit redshift", None),
           ("fixed_mass_ranks", {"rank_z_form": "formation redshift", "rank_gamma": "accretion rate"}, "rank at fixed mass", 0.5),
           ("fixed_mass_mergers", {"major_merger_ratio": None}, "major mergers / mean at fixed mass", 1.0))


# ---------------------------------------------------------------------------------------------------------- labels

def _names(t, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in t[key]]


def _x_centres(t):
    e = np.asarray(t["x_edges"], float)
    last = e[-1] + (e[-1] - e[-2] if len(e) > 1 else 1.0)
    return 0.5 * (e + np.append(e[1:], last)), np.append(e[1:], np.inf)


def _xlabel(t) -> str:
    return "void distance / " + ("$R_v$" if t["@radius"] == "r_v" else "$R_\\mathrm{eff}$")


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
            ax.set(xlabel="environment", xlim=(-0.5, 3.5))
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
        ax.set_ylabel("median $M(z)/M_0$")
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
    ax.set(xlabel=_xlabel(t), ylabel="formation rank at fixed mass", xlim=(0, None), ylim=(0, 1))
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
    return lamina.draw_figures(t, base, sim, (("rv", lambda a, b, c: plot_against(a, b, c, "x")),
                                              ("web", lambda a, b, c: plot_against(a, b, c, "web")),
                                              ("histories", plot_histories), ("halos", plot_halos)))


# ---------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    lamina.figure_job("halo-assembly", "Formation, accretion and mergers of halos, by nearest void and web class.", draw, summary,
                      lambda t: f"{t['@halos']}_{t['@mass']}_{t['@web']}" + ("" if t["@sample"] == "resolved" else f"_{t['@sample']}"),
                      voids=True, argv=argv)


if __name__ == "__main__":
    main()
