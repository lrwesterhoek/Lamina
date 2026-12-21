"""Halos in and around the voids: halo number profiles n_h(r/R) / n_bar per halo-mass bin beside the matter profile,
the halo bias delta_h / delta_m per shell and fitted, the halo mass function inside the voids against the whole box,
and a per-void census of the halos within 0.5, 1 and 2 R against random spheres of the same radii. 'lamina
void-halos' measures everything from the snapshot's group catalogue (or the merger trees) and the grids; this script
draws its table and keeps it beside the figures."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dtfelib import config, lamina, settings
from dtfelib import figures as style
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root
from dtfelib.figures import save_figure

OUTPUT_DIR = Path(config.figures_path("void_halos"))

# lamina void-halos' defaults (the GUI's figure set repeats them; only a changed value is passed on)
DEFAULTS = dict(halo_source="auto", halos="groups", mass="", min_particles=100, x_max=3.0, x_bins=30, census=(0.5, 1.0, 2.0),
                randoms=10, massive=(1e13, 1e14), hmf_x=0.5, hmf_radius="crossing", hmf_per_dex=5, fit_x=0.0, bias_min_delta=0.1,
                n_boot=200, seed=0, min_count=5)


def lamina_args(args) -> list:
    """The void-halos options of the parsed arguments: each one only when it is not lamina's default."""
    a = []

    def put(flag, value, default):
        if value != default:
            a.extend([flag, *(map(repr, value) if isinstance(value, (list, tuple)) else [value])])
    put("--halo-source", args.halo_source, DEFAULTS["halo_source"])
    put("--halos", args.halos, DEFAULTS["halos"])
    put("--mass", args.mass, DEFAULTS["mass"])
    put("--min-particles", args.min_particles, DEFAULTS["min_particles"])
    if args.mass_edges:
        a += ["--mass-edges", *map(repr, map(float, args.mass_edges))]
    put("--x-max", float(args.x_max), DEFAULTS["x_max"])
    put("--x-bins", args.x_bins, DEFAULTS["x_bins"])
    put("--census", tuple(map(float, args.census)), DEFAULTS["census"])
    put("--randoms", args.randoms, DEFAULTS["randoms"])
    put("--massive", tuple(map(float, args.massive)), DEFAULTS["massive"])
    put("--hmf-x", float(args.hmf_x), DEFAULTS["hmf_x"])
    put("--hmf-radius", args.hmf_radius, DEFAULTS["hmf_radius"])
    put("--hmf-per-dex", args.hmf_per_dex, DEFAULTS["hmf_per_dex"])
    put("--fit-x", float(args.fit_x), DEFAULTS["fit_x"])
    put("--bias-min-delta", float(args.bias_min_delta), DEFAULTS["bias_min_delta"])
    put("--n-boot", args.n_boot, DEFAULTS["n_boot"])
    put("--seed", args.seed, DEFAULTS["seed"])
    put("--min-count", args.min_count, DEFAULTS["min_count"])
    if args.sample != "resolved":
        a += ["--sample", args.sample]
    if args.radius != "r_v":
        a += ["--radius", args.radius]
    if args.definition != "crossing":
        a += ["--definition", args.definition]
    if args.keep_overlaps:
        a.append("--keep-overlaps")
    if args.edges is not None:
        a += ["--edges", *map(repr, map(float, args.edges))]
    if args.trees_dir:
        a += ["--trees-dir", str(args.trees_dir)]
    return [str(x) for x in a]


# ---------------------------------------------------------------------------------------------------------- labels

def _mass(m: float) -> str:
    e = int(np.floor(np.log10(m)))
    c = m / 10 ** e
    return f"10^{{{e}}}" if abs(c - 1) < 1e-6 else f"{c:.2g}\\times10^{{{e}}}"


def mass_labels(t) -> list:
    """One label per mass row of the stacks: each lower edge's bin (the last open), then every kept halo."""
    e = np.asarray(t["mass_edges"], float)
    out = [f"${_mass(lo)}$–${_mass(hi)}\\,M_\\odot$" for lo, hi in zip(e[:-1], e[1:])]
    out.append(f"$\\geq{_mass(e[-1])}\\,M_\\odot$")
    return out + ["all halos"]


def size_labels(t) -> list:
    e = np.asarray(t["edges"], float)
    rad = "R_v" if t["@radius"] == "r_v" else "R_{\\rm eff}"
    out = [f"${rad}$ {lo:.3g}–{hi:.3g} Mpc" if np.isfinite(hi) else f"${rad}\\geq${lo:.3g} Mpc"
           for lo, hi in zip(e[:-1], e[1:])]
    return out + ["all voids"]


def _xlabel(t) -> str:
    return "$r / R_v$" if t["@radius"] == "r_v" else "$r / R_{\\rm eff}$"


def _band(ax, x, s, color, label=None, ls="-", lw=1.6):
    """A stack's value with its 16-84% bootstrap band: s[..., 0] value, s[..., 1:3] band."""
    ok = np.isfinite(s[:, 0])
    if not ok.any():
        return
    ax.plot(x[ok], s[ok, 0], ls, color=color, lw=lw, label=label)
    b = ok & np.isfinite(s[:, 1]) & np.isfinite(s[:, 2])
    if b.any():
        ax.fill_between(x[b], s[b, 1], s[b, 2], color=color, alpha=0.18, lw=0)


def _rows_with_voids(t) -> list:
    n = np.asarray(t["size_count"])
    return [b for b in range(len(n)) if n[b] >= int(t["@min_count"])]


# ---------------------------------------------------------------------------------------------------------- figures

def plot_profiles(t, title, path):
    """Halo number profiles n_h / n_bar per mass bin, the matter profile dashed, one panel per void-size row."""
    rows = _rows_with_voids(t)
    if not rows:
        return False
    x, sh, sm = t["x_mid"], t["stack_halo"], t["stack_matter"]
    ml, sl = mass_labels(t), size_labels(t)
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(ml) - 1)).tolist() + ["black"]
    fig, axes = plt.subplots(1, len(rows), figsize=(4.6 * len(rows), 4.6), sharey=True, squeeze=False)
    for ax, b in zip(axes[0], rows):
        for m in range(len(ml)):
            _band(ax, x, sh[b, m], colors[m], ml[m], lw=2.2 if m == len(ml) - 1 else 1.5)
        _band(ax, x, sm[b], "gray", "matter", ls="--")
        ax.axhline(1.0, color="gray", lw=0.7, ls=":")
        ax.axvline(1.0, color="gray", lw=0.7, ls=":")
        ax.set_title(f"{sl[b]} ({int(t['size_count'][b])} voids)", fontsize=10)
        ax.set_xlabel(_xlabel(t))
        ax.set_xlim(0, float(t["@x_max"]))
    axes[0][0].set_ylabel(r"$n_h(r) / \bar n_h$  ($\rho / \bar\rho$ dashed)")
    axes[0][0].legend(fontsize=8, loc="lower right")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_bias(t, title, path):
    """Halo bias delta_h / delta_m per shell (where |delta_m| >= the threshold) and its linear fit, per mass bin."""
    rows = _rows_with_voids(t)
    if not rows:
        return False
    x, sb, fit = t["x_mid"], t["stack_bias"], t["stack_bias_fit"]
    ml, sl = mass_labels(t), size_labels(t)
    colors = plt.cm.plasma(np.linspace(0.05, 0.8, max(len(rows) - 1, 1))).tolist()[:len(rows) - 1] + ["black"]
    nm = len(ml)
    fig, axes = plt.subplots(1, nm, figsize=(4.2 * nm, 4.4), sharey=True, squeeze=False)
    fx = float(t["@fit_x"])
    for m, ax in enumerate(axes[0]):
        for c, b in zip(colors, rows):
            _band(ax, x, sb[b, m], c, sl[b], lw=2.0 if b == len(t["size_count"]) - 1 else 1.3)
            f = fit[b, m]
            if np.isfinite(f[0]):
                ax.hlines(f[0], 0, fx, color=c, lw=0.9, ls="--")
        ax.axhline(1.0, color="gray", lw=0.7, ls=":")
        ax.set_title(ml[m], fontsize=10)
        ax.set_xlabel(_xlabel(t))
        ax.set_xlim(0, float(t["@x_max"]))
        f_all = fit[len(t["size_count"]) - 1, m]
        if np.isfinite(f_all[0]):
            ax.text(0.03, 0.95, f"fit (all voids, $x\\leq${fx:g}): $b$ = {f_all[0]:.2f} [{f_all[1]:.2f}, {f_all[2]:.2f}]",
                    transform=ax.transAxes, fontsize=8, va="top", bbox=dict(fc="white", alpha=0.8, lw=0))
    vals = np.concatenate([sb[b, m, :, 0] for b in rows for m in range(nm)] + [fit[b, :, 0] for b in rows])
    vals = vals[np.isfinite(vals)]
    if vals.size:
        lo, hi = min(-1.0, float(np.percentile(vals, 5))), max(3.0, float(np.percentile(vals, 95)))
        pad = 0.1 * (hi - lo)
        axes[0][0].set_ylim(lo - pad, hi + pad)        # a shell where delta_m just passes the threshold can spike
    axes[0][0].set_ylabel(r"$b = \delta_h / \delta_m$" + f"  ($|\\delta_m|\\geq${float(t['@bias_min_delta']):g})")
    axes[0][0].legend(fontsize=8, loc="lower right")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def _hmf_radius_label(t):
    """The mass function's void radius (older tables: the shells' R)."""
    kind = str(t.get("@hmf_radius", ""))
    return {"delta08": r"$R_{\Delta=-0.8}$", "crossing": r"$R_{\Delta=0}$", "ridge": r"$R_\mathrm{ridge}$",
            "r_eff": r"$R_\mathrm{eff}$"}.get(kind, "$R$")


def _poisson_1sigma(n):
    """Gehrels (1986) eqs. 9 and 14: the 1-sigma lower and upper limits of a Poisson count n (fine for small counts;
    a single halo's lower bar stops at 0.17 instead of zero)."""
    n = np.asarray(n, float)
    m = np.maximum(n, 1.0)
    lo = np.where(n > 0, m * (1.0 - 1.0 / (9.0 * m) - 1.0 / (3.0 * np.sqrt(m))) ** 3, 0.0)
    hi = (n + 1.0) * (1.0 - 1.0 / (9.0 * (n + 1.0)) + 1.0 / (3.0 * np.sqrt(n + 1.0))) ** 3
    return lo, hi


def plot_hmf(t, title, path):
    """dn/dlog10 M of the halos within --hmf-x R of a void (the union of those spheres) against the whole box."""
    e = np.asarray(t["hmf_log10_edges"], float)
    if len(e) < 2:
        return False
    dlog = np.diff(e)
    mid = 0.5 * (e[:-1] + e[1:])
    nb, nv = np.asarray(t["hmf_box_count"], float), np.asarray(t["hmf_void_count"], float)
    vb, vv = float(t["@box_volume_mpc3"]), float(t["@union_volume_mpc3"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw=dict(height_ratios=(2.2, 1)))
    for n, vol, c, lab in ((nb, vb, "black", "whole box"),
                           (nv, vv, "tab:blue", f"within {float(t['@hmf_x']):g} {_hmf_radius_label(t)} of a void "
                                                f"({100 * vv / vb:.1f}% of the volume)")):
        ok = n > 0
        if vol > 0 and ok.any():
            y = np.where(ok, n / vol / dlog, np.nan)              # an empty bin breaks the line
            lo, hi = _poisson_1sigma(n)
            a1.errorbar(10 ** mid, y, yerr=[np.where(ok, (n - lo) / vol / dlog, np.nan),
                                            np.where(ok, (hi - n) / vol / dlog, np.nan)],
                        fmt="o-", ms=3, color=c, lw=1.2, capsize=2, label=lab)
    a1.set_xscale("log"); a1.set_yscale("log")
    has = np.flatnonzero(nb > 0)
    if has.size:
        a1.set_xlim(10 ** (e[has[0]] - 0.5 * dlog[has[0]]), 10 ** (e[has[-1] + 1] + 0.5 * dlog[has[-1]]))
    a1.set_ylabel(r"$dn / d\log_{10} M$  [Mpc$^{-3}$]")
    a1.legend(fontsize=9)
    ok = (nb > 0) & (nv > 0) & (vv > 0)
    if ok.any():
        r = (nv[ok] / vv) / (nb[ok] / vb)
        err = r * np.sqrt(1 / nv[ok] + 1 / nb[ok])
        a2.errorbar(10 ** mid[ok], r, yerr=err, fmt="o-", ms=3, color="tab:blue", capsize=2)
    a2.axhline(1.0, color="gray", lw=0.7, ls=":")
    a2.set_xscale("log")
    a2.set_ylabel("void / box")
    a2.set_xlabel(f"halo mass ({t['@mass']}) [$M_\\odot$]")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_census(t, title, path):
    """Per census radius: the distribution of halo counts within x R of each void centre against random spheres of
    the same radii (cumulative), per mass bin; the empty fractions in the legend."""
    cx = np.asarray(t["census_x"], float)
    cc = np.asarray(t["census_counts"])               # (nv, ncx, NM)
    rc = np.asarray(t["random_counts"]) if "random_counts" in t else None   # (nv, K, ncx, NM)
    empty = np.asarray(t["census_empty_fraction"])                           # (ncx, NM)
    rempty = np.asarray(t["random_empty_fraction"]) if rc is not None else None
    if cc.size == 0:
        return False
    ml = mass_labels(t)
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(ml) - 1)).tolist() + ["black"]
    fig, axes = plt.subplots(1, len(cx), figsize=(4.6 * len(cx), 4.4), squeeze=False)
    for j, ax in enumerate(axes[0]):
        for m in range(len(ml)):
            v = np.sort(cc[:, j, m])
            ax.step(np.concatenate([[0], v]), np.linspace(0, 1, len(v) + 1), where="post", color=colors[m], lw=1.6,
                    label=f"{ml[m]}: {100 * empty[j, m]:.0f}% empty"
                          + (f" (random {100 * rempty[j, m]:.0f}%)" if rc is not None else ""))
            if rc is not None:
                r = np.sort(rc[:, :, j, m].ravel())
                ax.step(np.concatenate([[0], r]), np.linspace(0, 1, len(r) + 1), where="post", color=colors[m],
                        lw=1.0, ls="--")
        ax.set_xscale("symlog", linthresh=1)
        top = max(int(cc[:, j, :].max()), int(rc[:, :, j, :].max()) if rc is not None else 0)
        ax.set_xlim(-0.2, max(2.0, 1.3 * top))
        ax.set_xlabel(f"halos within {cx[j]:g} $R$")
        ax.set_title(f"$x$ = {cx[j]:g}" + (" (dashed: random spheres)" if rc is not None else ""), fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    axes[0][0].set_ylabel("fraction of spheres with at most N halos")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_massive(t, title, path):
    """The most massive halo within the census's outer radius against the void radius, and how far the nearest halo
    above each --massive mass lies (cumulative, in R)."""
    mm, R = np.asarray(t["max_mass_msun"], float), np.asarray(t["r_mpc"], float)
    near, thr = np.asarray(t["nearest_massive_x"], float), np.asarray(t["massive_msun"], float)
    within2 = np.asarray(t["nearest_massive_within2"], float)
    if len(R) == 0:
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    ok = np.isfinite(mm)
    sc = a1.scatter(R[ok], mm[ok], s=10, c=np.asarray(t["delta_c"], float)[ok], cmap="viridis", alpha=0.8)
    fig.colorbar(sc, ax=a1, fraction=0.046, pad=0.04).set_label(r"$\delta_c$ at the void centre")
    a1.set_yscale("log")
    a1.set_xlabel("void radius [Mpc]")
    a1.set_ylabel(f"most massive halo within {float(np.max(t['census_x'])):g} $R$ [$M_\\odot$]")
    a1.set_title(f"{int((~ok).sum())} of {len(R)} voids have none", fontsize=10)
    for k, m in enumerate(thr):
        v = np.sort(near[:, k][np.isfinite(near[:, k])])
        if len(v):
            a2.step(v, np.arange(1, len(v) + 1) / len(R), where="post", lw=1.6,
                    label=f"$M\\geq{_mass(m)}\\,M_\\odot$: {100 * within2[k]:.0f}% within 2 $R$")
    a2.set_xlabel("nearest such halo [$R$]")
    a2.set_ylabel("fraction of voids")
    a2.set_xlim(0, None)
    a2.legend(fontsize=8)
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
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

def main(argv=None):
    parser = make_parser("Halos in and around the voids: number profiles, bias, census against random spheres, "
                         "mass function in the voids against the box (lamina void-halos).")
    add_snaps_arg(parser, help="snapshots (default: --snap)")
    g = parser.add_argument_group("halos")
    g.add_argument("--halo-source", choices=("auto", "catalogue", "trees"), default=DEFAULTS["halo_source"],
                   help="auto (default): the snapshot's group catalogue when it has one, else the merger trees")
    g.add_argument("--halos", choices=("groups", "centrals", "subhalos"), default=DEFAULTS["halos"],
                   help="FoF groups (default), each group's central subhalo, or every subhalo")
    g.add_argument("--mass", choices=("", "m200c", "m200m", "fof", "subhalo"), default=DEFAULTS["mass"],
                   help="the halo mass (default: m200c for groups, the subhalo mass otherwise)")
    g.add_argument("--min-particles", type=int, default=DEFAULTS["min_particles"],
                   help="halos with fewer particles are left out (default 100)")
    add_list_arg(g, "--mass-edges", kind=float, default=None, metavar="MSUN",
                 help="lower edges of the mass bins in Msun, the last bin open (default 1, 10, 100 x the "
                      "--min-particles mass)")
    g.add_argument("--trees-dir", type=Path, default=None, help="the merger-tree folder (default: the simulation's)")
    g = parser.add_argument_group("shells and bias")
    g.add_argument("--x-max", type=float, default=DEFAULTS["x_max"], help="outermost shell in R (default 3)")
    g.add_argument("--x-bins", type=int, default=DEFAULTS["x_bins"], help="shells out to --x-max (default 30)")
    g.add_argument("--fit-x", type=float, default=DEFAULTS["fit_x"],
                   help="the linear bias fit uses the shells out to this many R (default 0: --x-max)")
    g.add_argument("--bias-min-delta", type=float, default=DEFAULTS["bias_min_delta"],
                   help="per-shell bias only where |delta_m| is at least this (default 0.1)")
    g = parser.add_argument_group("census and mass function")
    add_list_arg(g, "--census", kind=float, default=list(DEFAULTS["census"]), metavar="X",
                 help="census radii in R (default 0.5 1 2)")
    g.add_argument("--randoms", type=int, default=DEFAULTS["randoms"],
                   help="random spheres per void for the census (default 10; 0 = none)")
    add_list_arg(g, "--massive", kind=float, default=list(DEFAULTS["massive"]), metavar="MSUN",
                 help="masses whose nearest halo each void records (default 1e13 1e14)")
    g.add_argument("--hmf-x", type=float, default=DEFAULTS["hmf_x"],
                   help="the void mass function counts halos within this many R of a void (default 0.5)")
    g.add_argument("--hmf-radius", default=DEFAULTS["hmf_radius"], choices=("crossing", "delta08", "ridge", "r_eff"),
                   help="the void radius of the mass function's spheres (default crossing: R_v)")
    g.add_argument("--hmf-per-dex", type=int, default=DEFAULTS["hmf_per_dex"], help="mass-function bins per decade")
    g = parser.add_argument_group("voids")
    g.add_argument("--sample", choices=("resolved", "deep"), default="resolved",
                   help="deep: only the voids whose centre is below the deep-void threshold")
    g.add_argument("--radius", choices=("r_v", "r_eff"), default="r_v", help="the radius the shells are in units of")
    g.add_argument("--definition", choices=("crossing", "delta08", "ridge"), default="crossing", help="which R_v")
    g.add_argument("--keep-overlaps", action="store_true", help="also the voids inside a deeper void's region")
    add_list_arg(g, "--edges", kind=float, default=None, metavar="MPC",
                 help="void-size bin edges in Mpc (default as the profiles: R_v 0, 2.5, 3.5, 5 smoothing lengths)")
    g.add_argument("--n-boot", type=int, default=DEFAULTS["n_boot"], help="bootstrap resamples (default 200)")
    g.add_argument("--seed", type=int, default=DEFAULTS["seed"], help="seed of the bootstrap and random spheres")
    g.add_argument("--min-count", type=int, default=DEFAULTS["min_count"],
                   help="voids a size bin needs to be stacked (default 5)")
    add_out_arg(parser, f"{OUTPUT_DIR}/<sim>")
    settings.add_smoothing_mpc_arg(parser)
    args = parser.parse_args(argv)
    style.apply()
    settings.apply_smoothing_args(args, "void-halos")
    use_data_root(args.data_root)
    if args.raw:
        raise SystemExit("--raw: lamina void-halos reads the volume-averaged density only")
    lamina.binary()
    snaps = args.snaps if args.snaps else [args.snap]
    out_dir = Path(args.out).expanduser() if args.out else OUTPUT_DIR / args.sim
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = lamina_args(args)
    failed, written = [], []
    for snap in snaps:
        work = out_dir / f".void_halos_{snap:03d}.h5"
        print(f"  snapshot {snap:03d}:")
        try:
            lamina.run("void-halos", *lamina.output_args(args.sim, snap, args.method, args.prefix), "-o", work,
                       *lamina.catalogue_args(), *opts)
            t = lamina.read_table(work)
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            work.unlink(missing_ok=True)
            failed.append(snap)
            continue
        z = float(t["@redshift"])
        tag = args.prefix or t["@method"]
        kind = f"{t['@halos']}_{t['@mass']}" + ("" if t["@sample"] == "resolved" else f"_{t['@sample']}") \
            + ("" if t["@radius"] == "r_v" else "_reff") + ("_overlaps" if args.keep_overlaps else "") \
            + (f"_{settings.smoothing_tag()}" if settings.smoothing_tag() else "")
        base = out_dir / f"void_halos_{tag}_{kind}_z{z:.2f}"
        work.replace(f"{base}.h5")
        title = (f"{args.sim}  z = {z:.2f}  {t['@method']}  ({int(t['@n_voids'])} voids, {int(t['@n_halos'])} "
                 f"{t['@halos']}, {t['@mass']})")
        drawn = [suffix for suffix, fn in (("profiles", plot_profiles), ("bias", plot_bias), ("hmf", plot_hmf),
                                           ("census", plot_census), ("massive", plot_massive))
                 if fn(t, title, Path(f"{base}_{suffix}.png"))]
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
