"""Halo assembly against environment: the formation redshift z_f, the accretion rate Gamma = dlnM/dlna and the major-merger
rate of the halos per halo-mass bin, against the distance to the nearest void in its radius (r / R_v) and per cosmic-web
class; the same at fixed mass (z_f and Gamma ranked among halos of nearly the same mass, the mergers over the mean at
that mass), where an environment effect beyond mass (assembly bias) shows; and the median mass histories M(z) / M0 per
environment. 'lamina halo-assembly' measures everything from the merger trees, the group catalogue and the grids; this
script draws its table and keeps it beside the figures."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dtfelib import config, lamina, settings
from dtfelib import figures as style
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root
from dtfelib.figures import save_figure

OUTPUT_DIR = Path(config.figures_path("halo_assembly"))

# lamina halo-assembly's defaults (the GUI's figure set repeats them; only a changed value is passed on)
DEFAULTS = dict(halo_source="auto", halos="centrals", mass="", min_particles=100, formation_fraction=0.5,
                accretion_dlna=0.405465, major_ratio=0.25, minor_ratio=0.1, merger_z=2.0, web="tidal",
                web_smooth_mpc=3.0, lambda_th=0.0, x_edges=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0), rank_dex=0.2,
                n_boot=200, seed=0, min_count=10)
FLAGS = ("halo_source", "halos", "mass", "min_particles", "formation_fraction", "accretion_dlna", "major_ratio",
         "minor_ratio", "merger_z", "web", "web_smooth_mpc", "lambda_th", "x_edges", "rank_dex", "n_boot", "seed",
         "min_count")
STAT_LABELS = {"z_form": "$z_f$ (median)", "gamma": r"$\Gamma = d\ln M / d\ln a$ (median)",
               "major_merger_rate": "major mergers per unit $z$", "rank_z_form": "$z_f$ rank at fixed mass",
               "rank_gamma": r"$\Gamma$ rank at fixed mass", "major_merger_ratio": "major mergers / mean at that mass"}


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


def _x_centres(t):
    e = np.asarray(t["x_edges"], float)
    last = e[-1] + (e[-1] - e[-2] if len(e) > 1 else 1.0)
    return 0.5 * (e + np.append(e[1:], last)), np.append(e[1:], np.inf)


def _xlabel(t) -> str:
    return "nearest void: $r / R_v$" if t["@radius"] == "r_v" else "nearest void: $r / R_{\\rm eff}$"


def _colors(n):
    return plt.cm.viridis(np.linspace(0.1, 0.85, max(n - 1, 1))).tolist()[:n - 1] + ["black"]


# ---------------------------------------------------------------------------------------------------------- figures

def plot_against(t, title, path, which):
    """Four panels (z_f, Gamma, merger rate, the fixed-mass ranks / ratio) per mass row against r / R_v or web class."""
    names = _names(t, "stat_names")
    key = "stat_x" if which == "x" else "stat_web"
    if key not in t:
        return False
    st, cnt = t[key], t["count_x" if which == "x" else "count_web"]
    if not np.isfinite(st[..., 0, 0]).any():
        return False
    ml = mass_labels(t)
    colors = _colors(len(ml))
    if which == "x":
        xs, _ = _x_centres(t)
        ticks = None
    else:
        xs = np.arange(4, dtype=float)
        ticks = _names(t, "web_names")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
    panels = (("z_form",), ("gamma",), ("major_merger_rate",), ("rank_z_form", "rank_gamma", "major_merger_ratio"))
    for ax, keys in zip(axes.ravel(), panels):
        for k in keys:
            s = names.index(k)
            for m in range(st.shape[0]):
                if len(keys) > 1 and m != st.shape[0] - 1:
                    continue                                   # the fixed-mass panel: all halos, three markers
                v = st[m, :, s]
                ok = np.isfinite(v[:, 0])
                if not ok.any():
                    continue
                off = (m - (st.shape[0] - 1) / 2) * (0.03 if which == "x" else 0.06) if len(keys) == 1 else \
                    (keys.index(k) - 1) * (0.04 if which == "x" else 0.1)
                lab = ml[m] if len(keys) == 1 else STAT_LABELS[k]
                c = colors[m] if len(keys) == 1 else ("tab:blue", "tab:orange", "tab:red")[keys.index(k)]
                err = np.abs(np.stack([v[ok, 0] - v[ok, 1], v[ok, 2] - v[ok, 0]]))
                err = np.where(np.isfinite(err), err, 0.0)
                ax.errorbar(xs[ok] + off, v[ok, 0], yerr=err, fmt="o-" if which == "x" else "o", ms=4, lw=1.3 if
                            m == st.shape[0] - 1 else 1.0, capsize=2, color=c, label=lab)
        if len(keys) > 1:
            ax.axhline(0.5, color="gray", lw=0.7, ls=":")
            ax.axhline(1.0, color="gray", lw=0.7, ls="--")
            ax.set_ylabel("at fixed mass (0.5 rank / 1 ratio: typical)")
        else:
            ax.set_ylabel(STAT_LABELS[keys[0]])
        if which == "x":
            ax.axvline(1.0, color="gray", lw=0.7, ls=":")
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        if which == "x":
            ax.set_xlabel(_xlabel(t))
        else:
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{w}\n({int(cnt[-1, i])})" for i, w in enumerate(ticks)])
            ax.set_xlabel(f"web class ({t['@web']}" + (f", {float(t['@web_smooth_mpc']):g} Mpc" if t["@web"] == "tidal" else "")
                          + "; halos)")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_histories(t, title, path):
    """The median mass history M(z) / M0 of all halos per r / R_v bin and per web class."""
    z = np.asarray(t["mah_redshift"], float)
    if len(z) < 2:
        return False
    have_web = "mah_web" in t
    fig, axes = plt.subplots(1, 2 if have_web else 1, figsize=(11 if have_web else 6, 4.6), squeeze=False)
    xs, hi = _x_centres(t)
    e = np.asarray(t["x_edges"], float)
    mx = t["mah_x"][-1]
    colors = plt.cm.coolwarm(np.linspace(0, 1, mx.shape[0]))
    ax = axes[0][0]
    for g in range(mx.shape[0]):
        ok = np.isfinite(mx[g])
        if ok.sum() > 1:
            ax.plot(1 + z[ok], mx[g][ok], "-", color=colors[g], lw=1.4,
                    label=f"{e[g]:g}–{hi[g]:g}" + f" ({int(t['count_x'][-1, g])})")
    ok = np.isfinite(t["mah_all"][-1])
    if ok.sum() > 1:
        ax.plot(1 + z[ok], t["mah_all"][-1][ok], "k--", lw=1.0, label="all")
    ax.set_title(_xlabel(t), fontsize=10)
    if have_web:
        ax2 = axes[0][1]
        wc = ("tab:blue", "tab:green", "tab:orange", "tab:red")
        for g, w in enumerate(_names(t, "web_names")):
            ok = np.isfinite(t["mah_web"][-1, g])
            if ok.sum() > 1:
                ax2.plot(1 + z[ok], t["mah_web"][-1, g][ok], "-", color=wc[g], lw=1.4,
                         label=f"{w} ({int(t['count_web'][-1, g])})")
        ax2.set_title(f"web class ({t['@web']})", fontsize=10)
    for a in axes[0]:
        a.set_xscale("log")
        a.set_yscale("log")
        a.axhline(float(t["@formation_fraction"]), color="gray", lw=0.7, ls=":")
        a.set_xlabel("$1 + z$")
        a.set_ylabel("median $M(z) / M_0$")
        a.legend(fontsize=7)
        a.grid(alpha=0.3, which="both")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_halos(t, title, path):
    """Every halo: z_f against mass coloured by r / R_v, and its fixed-mass rank against r / R_v."""
    m, zf, x = t["halo_mass_msun"], t["z_form"], t["halo_x"]
    ok = np.isfinite(zf) & (m > 0) & np.isfinite(x)
    if ok.sum() < 3:
        return False
    cen = t["z_form_censored"].astype(bool)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    sc = a1.scatter(m[ok & ~cen], zf[ok & ~cen], c=np.minimum(x[ok & ~cen], 3), cmap="coolwarm", s=8, vmin=0, vmax=3)
    a1.scatter(m[ok & cen], zf[ok & cen], c="gray", marker="^", s=10, label="lower limit (branch ends)")
    a1.set_xscale("log")
    a1.set_xlabel(f"halo mass ({t['@mass']}) [$M_\\odot$]")
    a1.set_ylabel("$z_f$")
    fig.colorbar(sc, ax=a1, label=_xlabel(t) + " (capped at 3)")
    a1.legend(fontsize=7)
    r = t["rank_z_form"]
    okr = np.isfinite(r) & np.isfinite(x)
    a2.scatter(np.minimum(x[okr], 6), r[okr], s=6, alpha=0.5, color="tab:blue")
    a2.axhline(0.5, color="gray", lw=0.7, ls=":")
    a2.axvline(1.0, color="gray", lw=0.7, ls=":")
    a2.set_xlabel(_xlabel(t) + " (capped at 6)")
    a2.set_ylabel("$z_f$ rank at fixed mass")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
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


def draw(t, base, title) -> list:
    """The figures of one table at '<base>_<suffix>.png'; the suffixes drawn."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    return [suffix for suffix, fn in (("rv", lambda a, b, c: plot_against(a, b, c, "x")),
                                      ("web", lambda a, b, c: plot_against(a, b, c, "web")),
                                      ("histories", plot_histories), ("halos", plot_halos))
            if fn(t, title, Path(f"{base}_{suffix}.png"))]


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
        title = f"{args.sim}  z = {z:.2f}  {t['@method']}  ({int(t['@n_halos'])} {t['@halos']}, {t['@mass']})"
        drawn = draw(t, base, title)
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
