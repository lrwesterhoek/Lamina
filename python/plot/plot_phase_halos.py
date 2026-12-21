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
import matplotlib.pyplot as plt

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root
from dtfelib.figures import save_figure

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

def _mass(m: float) -> str:
    e = int(np.floor(np.log10(m)))
    c = round(m / 10 ** e, 6)
    if c >= 10:                                        # 1e12 read back as 9.999999e11
        c, e = c / 10, e + 1
    return f"10^{{{e}}}" if abs(c - 1) < 1e-6 else f"{c:.2g}\\times10^{{{e}}}"


def mass_labels(t) -> list:
    e = np.asarray(t["mass_edges"], float)
    out = [f"${_mass(lo)}$–${_mass(hi)}\\,M_\\odot$" for lo, hi in zip(e[:-1], e[1:])]
    return out + [f"$\\geq{_mass(e[-1])}\\,M_\\odot$", "all halos"]


def _names(t, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in t[key]]


def _colors(n):
    return plt.cm.viridis(np.linspace(0.1, 0.85, max(n - 1, 1))).tolist()[:n - 1] + ["black"]


def _bin_colors(n):
    return ["#d9d9d9"] + plt.cm.magma(np.linspace(0.85, 0.15, max(n - 1, 1))).tolist()[:n - 1]


def _frac(v):
    v = np.asarray(v, float)
    s = v.sum(axis=-1, keepdims=True)
    return np.divide(v, s, out=np.zeros_like(v), where=s > 0)


# ---------------------------------------------------------------------------------------------------------- figures

def plot_box(t, title, path):
    """The volume and mass fractions per stream bin (and collapse class), with the particles' FoF / non-FoF split."""
    bins = _names(t, "stream_bin_names")
    have_class = "class_cells" in t
    have_part = "particle_bin_counts" in t
    ncol = 2 if have_class else 1
    fig, axes = plt.subplots(1, ncol, figsize=(6.2 * ncol, 4.6), squeeze=False)
    groups = [("stream count", bins, t["bin_cells"], t["bin_mass"], t.get("particle_bin_counts"))]
    if have_class:
        groups.append(("collapse class", _names(t, "class_names"), t["class_cells"], t["class_mass"],
                       t.get("particle_class_counts")))
    for ax, (label, labels, cells, mass, part) in zip(axes[0], groups):
        x = np.arange(len(labels), dtype=float)
        w = 0.27 if have_part else 0.38
        ax.bar(x - w, _frac(cells), w, color="tab:gray", label="volume")
        ax.bar(x, _frac(mass), w, color="tab:blue", label="mass (grid)")
        if have_part:
            p = np.asarray(part, float)
            tot = p.sum()
            ax.bar(x + w, p[:, 0] / tot, w, color="tab:red", label="particles in FoF groups")
            ax.bar(x + w, p[:, 1] / tot, w, bottom=p[:, 0] / tot, color="tab:orange", label="particles outside FoF")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20 if label == "collapse class" else 0)
        ax.set_xlabel(label)
        ax.set_ylabel("fraction of the box")
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-4)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3, axis="y")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_centres(t, title, path):
    """Per halo-mass bin the share of the halo centres (by number) in each stream bin and collapse class."""
    ml = mass_labels(t)
    keys = [("halo_bin_count", _names(t, "stream_bin_names"), "stream count at the centre")]
    if "halo_class_count" in t:
        keys.append(("halo_class_count", _names(t, "class_names"), "collapse class at the centre"))
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 4.6), squeeze=False)
    for ax, (k, labels, xlabel) in zip(axes[0], keys):
        c = np.asarray(t[k], float)
        f = _frac(c)
        colors = _bin_colors(len(labels)) if k == "halo_bin_count" else plt.cm.cividis(np.linspace(0, 1, len(labels)))
        y = np.arange(c.shape[0])
        left = np.zeros(c.shape[0])
        for b, lab in enumerate(labels):
            ax.barh(y, f[:, b], left=left, color=colors[b], edgecolor="white", lw=0.5, label=lab)
            left += f[:, b]
        ax.set_yticks(y)
        ax.set_yticklabels([f"{m} ({int(n)})" for m, n in zip(ml, c.sum(axis=1))], fontsize=8)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()                              # the lightest bin on top, all halos last
        ax.set_xlabel(f"share of the halos: {xlabel}")
        ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_profiles(t, title, path):
    """The stacked mean stream count and multi-stream fraction in shells of r / R200 per mass bin, with bands and
    the median phase-space boundary."""
    sm, sf, sb = t["stack_mean_streams"], t["stack_multi_fraction"], t["stack_boundary_x"]
    if not np.isfinite(sf[..., 0]).any():
        return False
    xm = np.asarray(t["x_mid"], float)
    ml = mass_labels(t)
    colors = _colors(len(ml))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for m in range(sf.shape[0]):
        ok = np.isfinite(sf[m, :, 0])
        if not ok.any():
            continue
        lab = f"{ml[m]} ({int(t['stack_count'][m])})"
        lw = 1.8 if m == sf.shape[0] - 1 else 1.2
        for ax, s in ((a1, sm), (a2, sf)):
            okm = np.isfinite(s[m, :, 0])
            ax.plot(xm[okm], s[m, okm, 0], "-", color=colors[m], lw=lw, label=lab)
            b = okm & np.isfinite(s[m, :, 1]) & np.isfinite(s[m, :, 2])
            if b.any():
                ax.fill_between(xm[b], s[m, b, 1], s[m, b, 2], color=colors[m], alpha=0.18, lw=0)
        if np.isfinite(sb[m, 0]):
            a2.axvline(sb[m, 0], color=colors[m], lw=0.9, ls="--")
    a1.set_yscale("log")
    a1.set_ylabel("median of the mean stream count")
    if t.get("@boundary_method", "fraction") == "fraction":
        a2.axhline(float(t.get("@boundary_level", 0.5)), color="gray", lw=0.7, ls=":")
    a2.set_ylim(0, 1.02)
    a2.set_ylabel("multi-stream fraction (mean; dashed: median " + _boundary_text(t) + ")")
    for ax in (a1, a2):
        ax.axvline(1.0, color="gray", lw=0.7, ls=":")
        ax.set_xlabel("$r / R_{200}$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_halos(t, title, path):
    """Every halo: the phase-space boundary in R200 and the mean stream count within R200 against its mass."""
    m = t["halo_mass_msun"]
    bx, ms = t["boundary_x"], t["r200_mean_streams"]
    okb = np.isfinite(bx) & (m > 0)
    oks = np.isfinite(ms) & (m > 0)
    if oks.sum() < 3:
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    sc = a1.scatter(m[oks], ms[oks], c=t["r200_multi_fraction"][oks], cmap="magma_r", s=8, vmin=0, vmax=1)
    fig.colorbar(sc, ax=a1, label="multi-stream fraction within $R_{200}$")
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_ylabel("mean stream count within $R_{200}$")
    if okb.any():
        a2.scatter(m[okb], bx[okb], s=8, color="tab:blue", label=f"boundary found ({int(okb.sum())})")
    nob = t["profiled"].astype(bool) & ~np.isfinite(bx)
    if nob.any():
        a2.scatter(m[nob], np.full(nob.sum(), float(t["@x_max"])), marker="^", s=10, color="gray",
                   label=f"multi-stream out to {float(t['@x_max']):g} $R_{{200}}$ ({int(nob.sum())})")
    a2.axhline(1.0, color="gray", lw=0.7, ls=":")
    a2.set_xscale("log")
    a2.set_ylabel("phase-space boundary $r / R_{200}$")
    a2.legend(fontsize=7)
    for ax in (a1, a2):
        ax.set_xlabel(f"halo mass ({t['@mass']}) [$M_\\odot$]")
        ax.grid(alpha=0.3, which="both")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_outside(t, title, path):
    """The single-stream mass against the mass outside the FoF groups (grid, catalogue, particles), and with the
    particles the 2 x 2 split single / multi-stream x in / out of a FoF group."""
    have_part = "particle_bin_counts" in t
    vals = [("single-stream\n(grid mass)", float(t["@single_mass_fraction"]), "tab:gray"),
            ("outside FoF\n(catalogue)", float(t["@outside_fof_fraction"]), "tab:orange")]
    if have_part:
        vals.insert(1, ("single-stream\n(particles)", float(t["@single_mass_fraction_particles"]), "tab:gray"))
        vals.append(("outside FoF\n(particles)", float(t["@outside_fof_fraction_particles"]), "tab:orange"))
    vals = [v for v in vals if np.isfinite(v[1])]
    if not vals:
        return False
    fig, axes = plt.subplots(1, 2 if have_part else 1, figsize=(11 if have_part else 5.5, 4.4), squeeze=False)
    ax = axes[0][0]
    ax.bar(range(len(vals)), [v[1] for v in vals], color=[v[2] for v in vals])
    for i, v in enumerate(vals):
        ax.text(i, v[1], f"{100 * v[1]:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels([v[0] for v in vals], fontsize=8)
    ax.set_ylabel("fraction of the mass")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, axis="y")
    if have_part:
        p = np.asarray(t["particle_bin_counts"], float)
        grid = np.array([[p[0, 0], p[0, 1]], [p[1:, 0].sum(), p[1:, 1].sum()]]) / p.sum()
        ax2 = axes[0][1]
        ax2.imshow(grid, cmap="Blues", vmin=0, vmax=max(grid.max(), 1e-9))
        for i in range(2):
            for j in range(2):
                ax2.text(j, i, f"{100 * grid[i, j]:.1f}%", ha="center", va="center", fontsize=11,
                         color="white" if grid[i, j] > 0.5 * grid.max() else "black")
        ax2.set_xticks([0, 1])
        ax2.set_xticklabels(["in a FoF group", "outside FoF"])
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(["single-stream", "multi-stream"])
        ax2.set_title("particles", fontsize=10)
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def _boundary_text(t):
    """What the table's boundary is: the stream count's steepest fall or a multi-stream fraction level."""
    if t.get("@boundary_method", "fraction") == "steepest":
        return "boundary, the stream count's steepest fall"
    return f"boundary, fraction {float(t.get('@boundary_level', 0.5)):g}"


def _r_name(t):
    return {"m200m": "R_{200m}", "m200c": "R_{200c}"}.get(t["@mass"], "R_{200}")


def _density_kind(t, pre):
    """The density the slopes are drawn from: the particles' where the table has them, else the grid's."""
    part = "particles, no satellites" if str(t.get("@rho_satellites", "keep")) == "remove" else "particles"
    for k, lab in (("rho_part", part), ("rho_grid", "grid")):
        if f"{pre}log_{k}" in t and np.isfinite(t[f"{pre}log_{k}"][..., 0]).any():
            return k, lab
    return None, None


def _log_x(ax, t):
    """A log r / R200 axis over the log-spaced profiles' range, plain tick labels."""
    from matplotlib.ticker import NullFormatter
    e = np.asarray(t["x_log_edges"], float)
    ax.set_xscale("log")
    ax.set_xlim(e[0], e[-1])
    ticks = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if e[0] <= v <= e[-1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:g}" for v in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def _dk14(t, pre, kind):
    """The Diemer & Kravtsov fits of the table's stacks of 'kind' (the fitted slope, R_sp and its band, the slope
    there, pinned), or None without them."""
    if f"{pre}dk14_rsp_{kind}" not in t:
        return None
    return (np.asarray(t[f"{pre}dk14_slope_{kind}"], float), np.asarray(t[f"{pre}dk14_rsp_{kind}"], float),
            np.asarray(t[f"{pre}dk14_slope_min_{kind}"], float), np.asarray(t[f"{pre}dk14_pinned_{kind}"]).astype(bool))


def _slope_panel(ax, t, pre, kind, labels, colors, ylab):
    """The median profiles' log slopes per row with the steepest point (marker, band of its bootstrap) drawn; where
    the table has them, the fitted Diemer & Kravtsov profiles' slopes (dashed) and their steepest points (triangles)."""
    xl = np.asarray(t["x_log_mid"], float)
    sl, sp, n = t[f"{pre}slope_{kind}"], t[f"{pre}sp_{kind}"], t[f"{pre}n_{kind}"]
    smin = t[f"{pre}slope_min_{kind}"]
    dk = _dk14(t, pre, kind)
    drawn = fitted = False
    for k in range(sl.shape[0]):
        ok = np.isfinite(sl[k])
        if not ok.any():
            continue
        ax.plot(xl[ok], sl[k, ok], "-", color=colors[k], lw=1.4, label=f"{labels[k]} ({int(n[k])})")
        if dk is not None and not dk[3][k] and (ok & np.isfinite(dk[0][k])).any():
            fo = ok & np.isfinite(dk[0][k])
            ax.plot(xl[fo], dk[0][k, fo], "--", color=colors[k], lw=0.9)
            fitted = True
            if np.isfinite(dk[1][k, 0]):
                ax.plot([dk[1][k, 0]], [dk[2][k]], "^", color=colors[k], ms=6, mec="k", mew=0.5)
        band = np.isfinite(sp[k, 1]) and np.isfinite(sp[k, 2])
        if np.isfinite(sp[k, 0]):
            ax.plot([sp[k, 0]], [smin[k]], "o", color=colors[k], ms=5, mec="k", mew=0.5)
            if band:
                ax.axvspan(sp[k, 1], sp[k, 2], color=colors[k], alpha=0.12, lw=0)
        elif band:      # the median profile still steepens at the edge; its bootstraps find a minimum
            ax.axvspan(sp[k, 1], sp[k, 2], facecolor="none", edgecolor=colors[k], hatch="///", alpha=0.35, lw=0)
        drawn = True
    _log_x(ax, t)
    ax.set_xlabel(f"$r / {_r_name(t)}$")
    ax.set_ylabel(ylab)
    ax.axvline(1.0, color="gray", lw=0.7, ls=":")
    ax.grid(alpha=0.3)
    if drawn:
        h, _ = ax.get_legend_handles_labels()
        if fitted:
            from matplotlib.lines import Line2D
            h.append(Line2D([], [], color="0.4", lw=0.9, ls="--", marker="^", mec="k", mew=0.5,
                            label="Diemer & Kravtsov fit, its steepest"))
        ax.legend(handles=h, fontsize=7)
    return drawn


def plot_splashback(t, title, path):
    """Per mass bin: the median density (particles, else grid) and mean stream count against r / R200 on log axes,
    their log slopes, and where each falls most steeply (the splashback radius and the outermost caustic) with the
    bootstrap band of that radius."""
    if "stack_log_streams" not in t:
        return False
    dk, dlab = _density_kind(t, "stack_")
    if dk is None and not np.isfinite(t["stack_log_streams"][..., 0]).any():
        return False
    ml = mass_labels(t)
    colors = _colors(len(ml))
    xl = np.asarray(t["x_log_mid"], float)
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    for col, (kind, ylab) in enumerate(((dk, rf"median $\rho/\bar\rho$ ({dlab})" if dk else ""),
                                        ("streams", "median of the mean stream count"))):
        top = axs[0, col]
        if kind is None:
            top.set_visible(False)
            axs[1, col].set_visible(False)
            continue
        prof = t[f"stack_log_{kind}"]
        dmod = t.get(f"stack_dk14_model_{kind}")
        dpin = t.get(f"stack_dk14_pinned_{kind}")
        for m in range(prof.shape[0]):
            ok = np.isfinite(prof[m, :, 0]) & (prof[m, :, 0] > 0)
            if not ok.any():
                continue
            top.plot(xl[ok], prof[m, ok, 0], "-", color=colors[m], lw=1.8 if m == prof.shape[0] - 1 else 1.2)
            if dmod is not None and not bool(dpin[m]):
                top.plot(xl[ok], np.asarray(dmod[m], float)[ok], "--", color=colors[m], lw=0.8)
            b = ok & np.isfinite(prof[m, :, 1]) & np.isfinite(prof[m, :, 2]) & (prof[m, :, 1] > 0)
            if b.any():
                top.fill_between(xl[b], prof[m, b, 1], prof[m, b, 2], color=colors[m], alpha=0.18, lw=0)
        _log_x(top, t)
        top.set_yscale("log")
        top.set_ylabel(ylab)
        top.axvline(1.0, color="gray", lw=0.7, ls=":")
        top.grid(alpha=0.3)
        _slope_panel(axs[1, col], t, "stack_", kind, ml, colors,
                     r"$d\ln\rho/d\ln r$ (dot: steepest, $R_{sp}$)" if kind != "streams"
                     else r"$d\ln N_s/d\ln r$ (dot: steepest, the phase-space boundary)")
    style.set_suptitle(fig, title + " — splashback and phase-space boundary")
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def _gamma_text(t):
    if t.get("@gamma_definition", "dlna") == "dyn":
        return (rf"$\Gamma_{{dyn}}$ over one crossing time ($\Delta\ln a$ = {float(t['@dlna_dyn']):.3g}, "
                f"{float(t['@t_crossing_gyr']):.2g} Gyr)")
    return rf"$\Gamma$ over $\Delta\ln a$ = {float(t['@accretion_dlna']):.3g}"


def plot_accretion(t, title, path):
    """The splashback test per bin of the accretion rate Gamma: the density's and the stream count's log slopes with
    their steepest points, the multi-stream fraction, and both radii against Gamma beside each halo's boundary and the
    fits of More, Diemer & Kravtsov (2015) and Diemer (2020, at the sample's median nu200m)."""
    if not bool(t.get("@accretion", False)) or "gamma_stack_multi_fraction" not in t:
        return False
    gf, gb = t["gamma_stack_multi_fraction"], t["gamma_stack_boundary_x"]
    g, bx = np.asarray(t["halo_gamma"], float), np.asarray(t["boundary_x"], float)
    prof = np.asarray(t["profiled"]).astype(bool)
    if not (np.isfinite(gf[..., 0]).any() or (prof & np.isfinite(g) & np.isfinite(bx)).any()):
        return False
    m200m = t["@mass"] == "m200m"
    r_name = _r_name(t)
    ge = np.asarray(t["gamma_edges"], float)
    labels = [rf"$\Gamma<{ge[0]:g}$"] + [rf"${a:g}\leq\Gamma<{b:g}$" for a, b in zip(ge[:-1], ge[1:])] \
        + [rf"$\Gamma\geq{ge[-1]:g}$"]
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(labels)))
    gmed = np.asarray(t["gamma_stack_median"], float)
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.6))
    dk, dlab = _density_kind(t, "gamma_stack_")
    if dk is None or not _slope_panel(axs[0, 0], t, "gamma_stack_", dk, labels, colors,
                                      rf"$d\ln\rho/d\ln r$ ({dlab}; dot: $R_{{sp}}$)"):
        axs[0, 0].text(0.5, 0.5, "no density slopes", transform=axs[0, 0].transAxes, ha="center", color="0.5")
    if "gamma_stack_slope_streams" not in t or not _slope_panel(
            axs[0, 1], t, "gamma_stack_", "streams", labels, colors, r"$d\ln N_s/d\ln r$ (dot: steepest)"):
        axs[0, 1].text(0.5, 0.5, "no stream-count slopes", transform=axs[0, 1].transAxes, ha="center", color="0.5")
    # the multi-stream fraction per Gamma bin
    a1 = axs[1, 0]
    xm = np.asarray(t["x_mid"], float)
    for k in range(gf.shape[0]):
        ok = np.isfinite(gf[k, :, 0])
        if not ok.any():
            continue
        a1.plot(xm[ok], gf[k, ok, 0], "-", color=colors[k], lw=1.4,
                label=f"{labels[k]} ({int(t['gamma_stack_count'][k])}, median {gmed[k]:.2g})")
        b = ok & np.isfinite(gf[k, :, 1]) & np.isfinite(gf[k, :, 2])
        if b.any():
            a1.fill_between(xm[b], gf[k, b, 1], gf[k, b, 2], color=colors[k], alpha=0.18, lw=0)
        if np.isfinite(gb[k, 0]):
            a1.axvline(gb[k, 0], color=colors[k], lw=0.9, ls="--")
    if t.get("@boundary_method", "fraction") == "fraction":
        a1.axhline(float(t.get("@boundary_level", 0.5)), color="gray", lw=0.7, ls=":")
    a1.set_ylim(0, 1.02)
    a1.set_xlabel(f"$r / {r_name}$")
    a1.set_ylabel("multi-stream fraction")
    from matplotlib.lines import Line2D
    h1, _ = a1.get_legend_handles_labels()
    if np.isfinite(gb[:, 0]).any():
        h1.append(Line2D([], [], color="0.4", lw=0.9, ls="--", label="dashed: median " + _boundary_text(t)))
    if h1:
        a1.legend(handles=h1, fontsize=7)
    # the radii against Gamma
    a2 = axs[1, 1]
    ok = prof & np.isfinite(g) & np.isfinite(bx)
    a2.scatter(g[ok], bx[ok], s=5, color="0.6", alpha=0.45, lw=0, label=f"each halo's boundary ({int(ok.sum())})")

    handles = []

    def bins(key, marker, lab, dx):
        v = t.get(key)
        if v is None:
            return
        for k in range(v.shape[0]):
            if np.isfinite(v[k, 0]) and np.isfinite(gmed[k]):
                lo = v[k, 0] - v[k, 1] if np.isfinite(v[k, 1]) else 0.0
                hi = v[k, 2] - v[k, 0] if np.isfinite(v[k, 2]) else 0.0
                a2.errorbar(gmed[k] * dx, v[k, 0], yerr=[[max(lo, 0)], [max(hi, 0)]], fmt=marker, color=colors[k],
                            ms=6, capsize=3, mec="k", mew=0.5)
        handles.append(Line2D([], [], marker=marker, ls="", color="0.45", mec="k", mew=0.5, label=lab))
    bins("gamma_stack_boundary_x", "o", "boundary, the halos' median", 1.0)
    bins("gamma_stack_sp_streams", "D", "stream count, steepest", 1.03)
    if dk is not None:
        bins(f"gamma_stack_sp_{dk}", "s", rf"$R_{{sp}}$, steepest density ({dlab})", 0.97)
        if f"gamma_stack_dk14_rsp_{dk}" in t:
            bins(f"gamma_stack_dk14_rsp_{dk}", "^", r"$R_{sp}$, Diemer & Kravtsov fit", 0.94)
    gg = np.asarray(t["more15_gamma"], float)
    a2.plot(gg, t["more15_rsp_r200m"], "k-", lw=1.3, label="More+15 median fit")
    if "more15_mean_rsp_r200m" in t:
        a2.plot(gg, t["more15_mean_rsp_r200m"], "k--", lw=1.0, label="More+15 mean fit")
    nu = float(t.get("@nu200m_median", np.nan))
    if "diemer20_p75_rsp_r200m" in t and np.isfinite(t["diemer20_p75_rsp_r200m"]).any():
        a2.plot(gg, t["diemer20_p75_rsp_r200m"], "-", color="tab:blue", lw=1.3,
                label=rf"Diemer 2020, p75 ($\nu_{{200m}}$ = {nu:.2g})")
        a2.plot(gg, t["diemer20_mean_rsp_r200m"], "--", color="tab:blue", lw=1.0, label="Diemer 2020, mean")
    rho = float(t.get("@gamma_boundary_spearman", np.nan))
    a2.set_xlabel("accretion rate " + _gamma_text(t))
    a2.set_ylabel(f"$r / {r_name}$" + ("" if m200m else "  (fits in $R_{200m}$: compare the trend)"))
    fin = bx[ok]
    top = max(2.5, float(np.nanpercentile(fin, 99)) * 1.1) if fin.size else 2.5
    a2.set_ylim(0, 1.6 * top)                     # the legend above the points
    a2.set_xlim(left=min(0.0, float(np.nanmin(g[ok])) if ok.any() else 0.0))
    lines, labs = a2.get_legend_handles_labels()
    a2.legend(lines + handles, labs + [h.get_label() for h in handles], fontsize=6.3, loc="upper right", ncol=2,
              title=rf"Spearman($\Gamma$, boundary) = {rho:.2f} ({int(t.get('@gamma_boundary_n', 0))} halos);"
                    r" colour: $\Gamma$ bin", title_fontsize=7)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    style.set_suptitle(fig, title + " — splashback test")
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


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


def draw(t, base, title) -> list:
    """The figures of one table at '<base>_<suffix>.png'; the suffixes drawn."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    return [suffix for suffix, fn in (("box", plot_box), ("centres", plot_centres), ("profiles", plot_profiles),
                                      ("halos", plot_halos), ("outside", plot_outside), ("splashback", plot_splashback),
                                      ("accretion", plot_accretion))
            if fn(t, title, Path(f"{base}_{suffix}.png"))]


# ---------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = make_parser("Halos in the phase-space fields: volume and mass by stream count and collapse class, the "
                         "stream count around halos and their phase-space boundary, single-stream against non-FoF "
                         "mass (lamina phase-halos).")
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
    g = parser.add_argument_group("boundary and splashback radius (log-spaced profiles, their steepest slopes)")
    g.add_argument("--boundary", choices=("steepest", "fraction"), default=DEFAULTS["boundary"],
                   help="steepest: where the stream count falls most steeply; fraction: where the multi-stream "
                        "fraction falls below --boundary-level")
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
                   help="fit Diemer & Kravtsov's profile to the stacked densities (fixed beta, gamma, alpha(nu); free)")
    g.add_argument("--rho-satellites", choices=("keep", "remove"), default=DEFAULTS["rho_satellites"],
                   help="the particles' density profiles with the satellite subhalos' particles (keep) or without")
    g = parser.add_argument_group("accretion (the splashback test)")
    g.add_argument("--accretion", action="store_true",
                   help="each halo's accretion rate from the merger trees; profiles and boundary per Gamma bin")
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
        title = f"{args.sim}  z = {z:.2f}  {t['@method']}  ({int(t['@n_halos'])} {t['@halos']}, {t['@mass']})"
        drawn = draw(t, base, title)
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
