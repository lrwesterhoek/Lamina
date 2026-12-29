"""Halos in and around the voids: halo number profiles n_h(r/R) / n_bar per halo-mass bin beside the matter profile,
the halo bias delta_h / delta_m per shell and fitted, the halo mass function inside the voids against the whole box,
and a per-void census of the halos within 0.5, 1 and 2 R against random spheres of the same radii. 'lamina
void-halos' measures everything from the snapshot's group catalogue (or the merger trees) and the grids; this script
draws its table and keeps it beside the figures."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import numpy as np

from dtfelib import lamina
from dtfelib import figures as style


# ---------------------------------------------------------------------------------------------------------- labels

def size_labels(t) -> list:
    e = np.asarray(t["edges"], float)
    rad = "R_v" if t["@radius"] == "r_v" else "R_{\\rm eff}"
    out = [f"${rad}$ {lo:.3g}–{hi:.3g} Mpc" if np.isfinite(hi) else f"${rad}\\geq${lo:.3g} Mpc"
           for lo, hi in zip(e[:-1], e[1:])]
    return out + ["all voids"]


def _radius(t) -> str:
    return "$R_v$" if t["@radius"] == "r_v" else "$R_\\mathrm{eff}$"


def _xlabel(t) -> str:
    return "$r/R_v$" if t["@radius"] == "r_v" else "$r/R_\\mathrm{eff}$"


def _band(ax, x, s, color, label=None, ls="-", lw=1.8):
    """A stack's value with its 16-84% bootstrap band: s[..., 0] value, s[..., 1:3] band."""
    if np.isfinite(s[:, 0]).any():
        style.line(ax, x, s[:, 0], color=color, label=label, ls=ls, lw=lw, marker=None, band=(s[:, 1], s[:, 2]))


def _rows_with_voids(t) -> list:
    n = np.asarray(t["size_count"])
    return [b for b in range(len(n)) if n[b] >= int(t["@min_count"])]


# ---------------------------------------------------------------------------------------------------------- figures

def plot_profiles(t, where, path):
    """Halo number profiles n_h / n_bar per mass bin with the matter profile dashed: '<path>_size<k>' per void-size row,
    '<path>_all' for every void."""
    rows = _rows_with_voids(t)
    ml, sl = style.mass_labels(t["mass_edges"]), size_labels(t)
    for b in rows:
        fig, ax = style.line_figure()
        for m, color in enumerate(style.bin_colours(len(ml))):
            _band(ax, t["x_mid"], t["stack_halo"][b, m], color, ml[m])
        _band(ax, t["x_mid"], t["stack_matter"][b], style.MUTED, "matter", ls="--")
        style.level(ax, 1)
        style.level(ax, x=1)
        ax.set(xlabel=_xlabel(t), ylabel="halo number density $n/\\bar{n}$", xlim=(0, float(t["@x_max"])))
        style.finish(fig, ax, style.part(path, style.bin_name(b, len(sl), "size")), sl[b], *where)
    return bool(rows)


def plot_bias(t, where, path):
    """Halo bias delta_h / delta_m per shell (where |delta_m| >= the threshold) and its linear fit, dashed:
    '<path>_mass<k>' per mass bin, '<path>_all' for every halo; the fits are in the log."""
    rows = _rows_with_voids(t)
    if not rows:
        return False
    x, sb, fit = t["x_mid"], t["stack_bias"], t["stack_bias_fit"]
    ml, sl = style.mass_labels(t["mass_edges"]), size_labels(t)
    vals = np.concatenate([sb[b, m, :, 0] for b in rows for m in range(len(ml))] + [fit[b, :, 0] for b in rows])
    vals = vals[np.isfinite(vals)]
    for m, name in enumerate(ml):
        fig, ax = style.line_figure()
        for color, b in zip(style.bin_colours(len(sl)), range(len(sl))):
            if b not in rows:
                continue
            _band(ax, x, sb[b, m], color, sl[b])
            if np.isfinite(fit[b, m][0]):
                ax.hlines(fit[b, m][0], 0, float(t["@fit_x"]), color=color, lw=1.2, ls="--")
        style.level(ax, 1)
        style.dashed(ax, "linear fit")
        ax.set(xlabel=_xlabel(t), ylabel="halo bias $δ_h/δ_m$", xlim=(0, float(t["@x_max"])))
        if vals.size:                                  # a shell where delta_m just passes the threshold can spike
            lo, hi = min(-1.0, float(np.percentile(vals, 5))), max(3.0, float(np.percentile(vals, 95)))
            ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        style.finish(fig, ax, style.part(path, style.bin_name(m, len(ml), "mass")), name, *where)
    return True


def _hmf_radius_label(t):
    """The mass function's void radius (older tables: the shells' R)."""
    kind = str(t.get("@hmf_radius", ""))
    return {"delta08": r"$R_{\Delta=-0.8}$", "crossing": r"$R_v$", "ridge": r"$R_\mathrm{ridge}$",
            "r_eff": r"$R_\mathrm{eff}$"}.get(kind, "$R$")


def _poisson_1sigma(n):
    """Gehrels (1986) eqs. 9 and 14: the 1-sigma lower and upper limits of a Poisson count n (fine for small counts;
    a single halo's lower bar stops at 0.17 instead of zero)."""
    n = np.asarray(n, float)
    m = np.maximum(n, 1.0)
    lo = np.where(n > 0, m * (1.0 - 1.0 / (9.0 * m) - 1.0 / (3.0 * np.sqrt(m))) ** 3, 0.0)
    hi = (n + 1.0) * (1.0 - 1.0 / (9.0 * (n + 1.0)) + 1.0 / (3.0 * np.sqrt(n + 1.0))) ** 3
    return lo, hi


def _share_1sigma(k, n):
    """Wilson (1927): the 1-sigma lower and upper limits of the share k / n of k halos that are among the n."""
    p, w = k / n, 1.0 / (1.0 + 1.0 / n)
    half = w * np.sqrt(p * (1.0 - p) / n + 0.25 / n ** 2)
    return w * (p + 0.5 / n) - half, w * (p + 0.5 / n) + half


def plot_hmf(t, where, path):
    """'<path>_counts': dn/dlog10 M of the halos within --hmf-x R of a void (the union of those spheres) and in the whole
    box; '<path>_ratio': the one over the other."""
    e = np.asarray(t["hmf_log10_edges"], float)
    if len(e) < 2:
        return False
    dlog = np.diff(e)
    mass = 10 ** (0.5 * (e[:-1] + e[1:]))
    nb, nv = np.asarray(t["hmf_box_count"], float), np.asarray(t["hmf_void_count"], float)
    vb, vv = float(t["@box_volume_mpc3"]), float(t["@union_volume_mpc3"])
    inside = f"within {float(t['@hmf_x']):g} {_hmf_radius_label(t)} of a void"
    has = np.flatnonzero(nb > 0)

    def mass_axis(ax):
        ax.set_xscale("log")
        ax.set_xlabel("halo mass [$M_⊙$]")
        if has.size:
            ax.set_xlim(10 ** (e[has[0]] - 0.5 * dlog[has[0]]), 10 ** (e[has[-1] + 1] + 0.5 * dlog[has[-1]]))

    fig, ax = style.line_figure()
    for n, vol, c, lab in ((nb, vb, style.INK, "whole box"), (nv, vv, style.COLORS[0], inside)):
        ok = n > 0
        if vol > 0 and ok.any():
            lo, hi = _poisson_1sigma(n)
            style.line(ax, mass, np.where(ok, n / vol / dlog, np.nan), color=c, label=lab,
                       err=[(n - lo) / vol / dlog, (hi - n) / vol / dlog])
    ax.set_yscale("log")
    mass_axis(ax)
    ax.set_ylabel("$dn/d\\log_{10}M$ [Mpc⁻³]")
    style.finish(fig, ax, style.part(path, "counts"), "halo masses", *where)

    ok = (nb > 0) & (nv > 0) & (vv > 0)
    if not ok.any():
        return True                                    # no halo in the voids: nothing to compare
    fig, ax = style.line_figure()
    p, r = nv[ok] / nb[ok], vb / vv
    lo, hi = _share_1sigma(nv[ok], nb[ok])             # (the halos in the voids are among those of the box)
    style.line(ax, mass[ok], r * p, err=[r * (p - lo), r * (hi - p)], color=style.COLORS[0])
    style.level(ax, 1)
    mass_axis(ax)
    ax.set_ylabel("$n_\\mathrm{void}/n_\\mathrm{box}$")
    style.finish(fig, ax, style.part(path, "ratio"), f"halos {inside}", *where)
    return True


def plot_census(t, where, path):
    """'<path>_x<X>' per census radius: the distribution (cumulative) of halo counts within X R of each void centre,
    against random spheres of the same radii (dashed), per mass bin; the empty fractions go to the log."""
    cx = np.asarray(t["census_x"], float)
    cc = np.asarray(t["census_counts"])               # (nv, ncx, NM)
    rc = np.asarray(t["random_counts"]) if "random_counts" in t else None   # (nv, K, ncx, NM)
    empty = np.asarray(t["census_empty_fraction"])                           # (ncx, NM)
    rempty = np.asarray(t["random_empty_fraction"]) if rc is not None else None
    if cc.size == 0:
        return False
    ml = style.mass_labels(t["mass_edges"])
    for j, x in enumerate(cx):
        fig, ax = style.line_figure()
        for m, color in enumerate(style.bin_colours(len(ml))):
            for counts, kw in ((cc[:, j, m], dict(lw=1.8, label=ml[m])), (None if rc is None else rc[:, :, j, m].ravel(), dict(lw=1, ls="--"))):
                if counts is not None:
                    v = np.sort(counts)
                    ax.step(np.concatenate([[0], v]), np.linspace(0, 1, len(v) + 1), where="post", color=color, **kw)
        if rc is not None:
            style.dashed(ax, "around random points")
        top = max(int(cc[:, j, :].max()), int(rc[:, :, j, :].max()) if rc is not None else 0)
        ax.set_xscale("symlog", linthresh=1)
        ax.set(xlabel=f"number of halos within {x:g} {_radius(t)}", ylabel="cumulative fraction", xlim=(-0.2, max(2.0, 1.3 * top)))
        style.percent(ax.yaxis)
        print(f"    without a halo within {x:g} R: " + ", ".join(f"{100 * empty[j, m]:.0f}%" + (f" (random {100 * rempty[j, m]:.0f}%)" if rc is not None else "")
                                                                 for m in range(len(ml))) + " per mass bin, all halos last")
        style.finish(fig, ax, style.part(path, f"x{x:g}"), "halos in the voids", *where)
    return True


def plot_massive(t, where, path):
    """'<path>_mass': the most massive halo within the census's outer radius against the void radius; '<path>_distance':
    how far the nearest halo above each --massive mass lies (cumulative, in R)."""
    mm, R = np.asarray(t["max_mass_msun"], float), np.asarray(t["r_mpc"], float)
    near, thr = np.asarray(t["nearest_massive_x"], float), np.asarray(t["massive_msun"], float)
    if len(R) == 0:
        return False
    fig, ax = style.map_figure()
    ok = np.isfinite(mm)
    dots = ax.scatter(R[ok], mm[ok], s=14, lw=0, c=np.asarray(t["delta_c"], float)[ok], cmap="magma")
    fig.colorbar(dots, ax=ax, label="central density contrast δ")
    ax.set_yscale("log")
    ax.set(xlabel="void radius [Mpc]", ylabel=f"maximum halo mass within {float(np.max(t['census_x'])):g} {_radius(t)} [$M_⊙$]")
    print(f"    {int((~ok).sum())} of {len(R)} voids have no halo there")
    style.finish(fig, ax, style.part(path, "mass"), "largest halo near a void", *where)

    fig, ax = style.line_figure()
    for color, k in zip(style.COLORS, range(len(thr))):
        v = np.sort(near[:, k][np.isfinite(near[:, k])])
        if len(v):
            ax.step(v, np.arange(1, len(v) + 1) / len(R), where="post", lw=1.8, color=color, label=f"above ${style.mass_text(thr[k])}$ $M_⊙$")
    ax.set(xlabel=f"distance to nearest halo / {_radius(t)}", ylabel="cumulative fraction", xlim=(0, None), ylim=(0, 1.02))
    style.percent(ax.yaxis)
    style.finish(fig, ax, style.part(path, "distance"), "nearest large halo", *where)
    return True


def summary(t) -> str:
    fit = t["stack_bias_fit"][len(t["size_count"]) - 1]
    parts = [f"{int(t['@n_voids'])} voids, {int(t['@n_halos'])} halos ({t['@halos']}, {t['@mass']}, "
             f">= {int(t['@min_particles'])} particles, from the {t['@halo_source']})"]
    e = np.asarray(t["mass_edges"], float)
    plain = [f"{lo:.0e}-{hi:.0e}" for lo, hi in zip(e[:-1], e[1:])] + [f">={e[-1]:.0e}", "all"]
    parts += [f"b({lab}) = {f[0]:.2f}" for lab, f in zip(plain, fit) if np.isfinite(f[0])]
    return "; ".join(parts)


# ---------------------------------------------------------------------------------------------------------- main

def draw(t, base, sim) -> list:
    return lamina.draw_figures(t, base, sim, (("profiles", plot_profiles), ("bias", plot_bias), ("hmf", plot_hmf),
                                              ("census", plot_census), ("massive", plot_massive)))


def name(t) -> str:
    return f"{t['@halos']}_{t['@mass']}" + ("" if t["@sample"] == "resolved" else f"_{t['@sample']}") \
        + ("" if t["@radius"] == "r_v" else "_reff") + ("" if t["@distinct"] else "_overlaps")


def main(argv=None):
    lamina.figure_job("void-halos", "Halo numbers, bias and mass function in and around the voids.", draw, summary, name,
                      voids=True, argv=argv)


if __name__ == "__main__":
    main()
