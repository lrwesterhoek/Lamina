"""Tidal-torque theory tested halo by halo (Porciani, Dekel & Hoffman 2002): each halo's spin predicted from its
Lagrangian patch in the initial conditions (the inertia tensor and the tidal tensor top-hat smoothed at the Lagrangian
radius) against the patch's actual initial spin and against the halo's spin at the output. The cosines' distributions
per mass bin and the mean angles; the amplitudes and the time linear growth must run to reach the final spin; how the
agreement depends on the smoothing radius; the inertia tensor's axes against the tidal tensor's. 'lamina tidal-torque'
measures everything from the group catalogue, the snapshot's particles and the initial conditions; this script draws
its table and keeps it beside the figures."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root
from dtfelib.figures import save_figure

OUTPUT_DIR = Path(config.figures_path("tidal_torque"))

# lamina tidal-torque's defaults (the GUI's figure set repeats them; only a changed value is passed on)
DEFAULTS = dict(halos="groups", mass="", min_particles=300, tidal_from="velocity", grid=0, smooth_factor=1.0,
                scale_scan=(0.5, 0.71, 1.0, 1.41, 2.0), cos_bins=20, n_boot=200, seed=0, min_count=10)
FLAGS = tuple(DEFAULTS)
# Porciani, Dekel & Hoffman (2002, MNRAS 332, 325), method 1 (top-hat at R_L): |j_TTT| / |j_IC| at the initial time,
# mean 0.95, median 0.83; the final spin's direction about 50 degrees off on average; linear growth to about t0 / 3
PDH_RATIO_MEAN, PDH_RATIO_MEDIAN, PDH_ANGLE, PDH_T_LIN = 0.95, 0.83, 50.0, 1.0 / 3.0
PAIRS = (("cos_ttt_ic", "angle_ttt_ic", "TTT vs initial", "tab:blue"),
         ("cos_ttt_final", "angle_ttt_final", "TTT vs final", "tab:red"),
         ("cos_ic_final", "angle_ic_final", "initial vs final", "tab:green"))


def lamina_args(args) -> list:
    """The tidal-torque options of the parsed arguments: each one only when it is not lamina's default."""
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
    if args.ics:
        a += ["--ics", str(args.ics)]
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


def _rows(t):
    """The rows with statistics (enough halos), their labels and colours."""
    ml = mass_labels(t)
    colors = _colors(len(ml))
    cnt = np.asarray(t["count"])
    ok = [r for r in range(len(ml)) if np.isfinite(t["stat"][r, 0, 0])]
    return ok, ml, colors, cnt


def _step(ax, edges, h, **kw):
    ax.stairs(h, edges, **kw)


def _t_snap_label(t) -> str:
    z = float(t["@redshift"])
    return "$t_0$" if abs(z) < 1e-6 else f"$t(z={z:.2g})$"


# ---------------------------------------------------------------------------------------------------------- figures

def plot_alignment(t, title, path):
    """The distributions of the three cosines per mass bin, and the mean angles per mass bin with bootstrap bands."""
    rows, ml, colors, cnt = _rows(t)
    if not rows:
        return False
    names = _names(t, "stat_names")
    edges = np.asarray(t["cos_edges"], float)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for p, (ax, (key, _, lab, _)) in enumerate(zip(axes.ravel()[:3], PAIRS)):
        for r in rows:
            _step(ax, edges, t["hist_cos"][r, p], color=colors[r], lw=1.8 if r == len(ml) - 1 else 1.1,
                  label=f"{ml[r]} ({int(cnt[r])})")
        ax.axhline(0.5, color="gray", lw=0.7, ls=":", label="random directions")
        ax.set_xlabel(f"cos angle, {lab}")
        ax.set_ylabel("halos (density)")
        ax.set_xlim(-1, 1)
        ax.grid(alpha=0.3)
        if p == 0:
            ax.legend(fontsize=7, loc="upper left")
    ax = axes[1, 1]
    xs = np.arange(len(rows), dtype=float)
    for j, (_, akey, lab, c) in enumerate(PAIRS):
        s = names.index(akey)
        v = np.array([t["stat"][r, s] for r in rows])
        err = np.abs(np.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]]))
        err = np.where(np.isfinite(err), err, 0.0)
        ax.errorbar(xs + (j - 1) * 0.12, v[:, 0], yerr=err, fmt="o", ms=5, capsize=2, color=c, label=lab)
    ax.axhline(90.0, color="gray", lw=0.7, ls=":", label="random (90°)")
    ax.axhline(PDH_ANGLE, color="tab:red", lw=0.8, ls="--", label="Porciani et al. 2002: TTT vs final at $z=0$")
    ax.set_xticks(xs)
    ax.set_xticklabels([ml[r].replace("–", "–\n") for r in rows], fontsize=7)
    ax.set_ylabel("mean angle (degrees)")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=7, loc="upper left", framealpha=0.6)
    ax.grid(alpha=0.3)
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_amplitude(t, title, path):
    """|j_TTT| / |j_IC| per mass bin beside Porciani et al.'s, and the time linear growth must run to reach the final
    spin (from j_IC and from j_TTT)."""
    rows, ml, colors, cnt = _rows(t)
    if not rows:
        return False
    names = _names(t, "stat_names")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    re = np.asarray(t["log_ratio_edges"], float)
    for r in rows:
        _step(a1, 10 ** re, t["hist_log_ratio"][r], color=colors[r], lw=1.8 if r == len(ml) - 1 else 1.1,
              label=f"{ml[r]}: median {t['stat'][r, names.index('ratio_ttt_ic'), 0]:.2f}")
    a1.axvline(PDH_RATIO_MEDIAN, color="tab:red", lw=0.8, ls="--",
               label=f"Porciani et al. 2002: median {PDH_RATIO_MEDIAN}, mean {PDH_RATIO_MEAN}")
    a1.axvline(1.0, color="gray", lw=0.7, ls=":")
    a1.set_xscale("log")
    a1.set_xlabel(r"$|j_{\rm TTT}| / |j_{\rm IC}|$ (initial time)")
    a1.set_ylabel(r"halos (density in $\log_{10}$)")
    a1.legend(fontsize=7)
    a1.grid(alpha=0.3)
    te = np.asarray(t["t_lin_edges"], float)
    last = len(ml) - 1
    if np.isfinite(t["hist_t_lin"][last]).any():
        _step(a2, te, t["hist_t_lin"][last, 1], color="tab:red", lw=1.6,
              label=f"from $j_{{\\rm TTT}}$: median {t['stat'][last, names.index('t_lin_ttt'), 0]:.2f}")
        _step(a2, te, t["hist_t_lin"][last, 0], color="tab:blue", lw=1.6,
              label=f"from $j_{{\\rm IC}}$: median {t['stat'][last, names.index('t_lin_ic'), 0]:.2f}")
    if abs(float(t["@redshift"])) < 0.05:
        a2.axvline(PDH_T_LIN, color="tab:red", lw=0.8, ls="--", label="Porciani et al. 2002: about $t_0/3$")
    a2.axvline(1.0, color="gray", lw=0.7, ls=":")
    a2.set_xlabel(f"linear growth reaches the final spin at $t$ / {_t_snap_label(t)}")
    a2.set_ylabel("halos (density), all")
    a2.legend(fontsize=7)
    a2.grid(alpha=0.3)
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_scales(t, title, path):
    """The median cosines and amplitude ratio against the smoothing radius in units of R_L, per mass bin."""
    rows, ml, colors, cnt = _rows(t)
    f = np.asarray(t["scan_factors"], float)
    if not rows or len(f) < 2:
        return False
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    labels = ("median cos, TTT vs initial", "median cos, TTT vs final", r"median $|j_{\rm TTT}| / |j_{\rm IC}|$")
    for w, ax in enumerate(axes):
        for r in rows:
            v = t["scan_stat"][r, :, w]
            ok = np.isfinite(v[:, 0])
            if not ok.any():
                continue
            ax.plot(f[ok], v[ok, 0], "o-", ms=3.5, color=colors[r], lw=1.6 if r == len(ml) - 1 else 1.0,
                    label=ml[r])
            b = ok & np.isfinite(v[:, 1]) & np.isfinite(v[:, 2])
            if b.any():
                ax.fill_between(f[b], v[b, 1], v[b, 2], color=colors[r], alpha=0.15, lw=0)
        ax.axvline(float(t["@smooth_factor"]), color="gray", lw=0.7, ls=":")
        if w == 2:
            ax.axhline(1.0, color="gray", lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(f)
        ax.set_xticklabels([f"{v:g}" for v in f])
        ax.minorticks_off()
        ax.set_xlabel("top-hat radius / $R_L$")
        ax.set_ylabel(labels[w])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_axes(t, title, path):
    """The median |cos| between the inertia tensor's axes and the tidal tensor's (all halos), and the cosine of the
    predicted and final spins against halo mass."""
    rows, ml, colors, cnt = _rows(t)
    if not rows:
        return False
    last = len(ml) - 1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    m = np.asarray(t["axes_cos_median"][last], float)
    im = a1.imshow(m, vmin=0, vmax=1, cmap="magma")
    for i in range(3):
        for j in range(3):
            if np.isfinite(m[i, j]):
                a1.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="white" if m[i, j] < 0.6 else "black")
    a1.set_xticks(range(3))
    a1.set_xticklabels([r"$e_1$ (fastest collapse)", "$e_2$", "$e_3$ (slowest)"], fontsize=8)
    a1.set_yticks(range(3))
    a1.set_yticklabels(["major", "intermediate", "minor"], fontsize=8)
    a1.set_xlabel("tidal tensor's axes")
    a1.set_ylabel("Lagrangian inertia tensor's axes")
    a1.set_title("median |cos| (random: 0.5)", fontsize=10)
    fig.colorbar(im, ax=a1)
    ok = t["halo_usable"].astype(bool) & np.isfinite(t["cos_ttt_final"])
    a2.scatter(t["halo_mass_msun"][ok], t["cos_ttt_final"][ok], s=5, alpha=0.4, color="tab:red", label="TTT vs final")
    a2.scatter(t["halo_mass_msun"][ok], t["cos_ttt_ic"][ok], s=5, alpha=0.4, color="tab:blue", label="TTT vs initial")
    a2.axhline(0, color="gray", lw=0.7, ls=":")
    a2.set_xscale("log")
    a2.set_xlabel(f"halo mass ({t['@mass']}) [$M_\\odot$]")
    a2.set_ylabel("cos angle")
    a2.legend(fontsize=7, markerscale=2)
    a2.grid(alpha=0.3)
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


def summary(t) -> str:
    names = _names(t, "stat_names")
    s = t["stat"][-1]
    if not np.isfinite(s[0, 0]):
        return f"{int(t['@n_halos'])} halos, too few for statistics"
    return (f"{int(t['count'][-1])} halos ({t['@halos']}, {t['@tidal_from']}): TTT vs initial median cos "
            f"{s[names.index('cos_ttt_ic'), 0]:.3f}, |TTT|/|IC| {s[names.index('ratio_ttt_ic'), 0]:.2f}; mean angle "
            f"TTT vs final {s[names.index('angle_ttt_final'), 0]:.0f} deg, initial vs final "
            f"{s[names.index('angle_ic_final'), 0]:.0f} deg; linear growth to t/t_snap "
            f"{s[names.index('t_lin_ttt'), 0]:.2f} (TTT)")


def draw(t, base, title) -> list:
    """The figures of one table at '<base>_<suffix>.png'; the suffixes drawn."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    return [suffix for suffix, fn in (("alignment", plot_alignment), ("amplitude", plot_amplitude),
                                      ("scales", plot_scales), ("axes", plot_axes))
            if fn(t, title, Path(f"{base}_{suffix}.png"))]


# ---------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = make_parser("Tidal-torque theory per halo: the spin predicted from the initial conditions against the "
                         "initial and final spins (lamina tidal-torque).")
    add_snaps_arg(parser, help="snapshots (default: --snap)")
    g = parser.add_argument_group("halos")
    g.add_argument("--halos", choices=("groups", "centrals"), default=DEFAULTS["halos"])
    g.add_argument("--mass", choices=("", "fof", "m200c", "m200m", "subhalo"), default=DEFAULTS["mass"])
    g.add_argument("--min-particles", type=int, default=DEFAULTS["min_particles"])
    add_list_arg(g, "--mass-edges", kind=float, default=None, metavar="MSUN")
    g = parser.add_argument_group("initial conditions")
    g.add_argument("--ics", type=Path, default=None)
    g.add_argument("--tidal-from", choices=("velocity", "density"), default=DEFAULTS["tidal_from"])
    g.add_argument("--grid", type=int, default=DEFAULTS["grid"])
    g.add_argument("--smooth-factor", type=float, default=DEFAULTS["smooth_factor"])
    add_list_arg(g, "--scale-scan", kind=float, default=list(DEFAULTS["scale_scan"]), metavar="F")
    g = parser.add_argument_group("statistics")
    g.add_argument("--cos-bins", type=int, default=DEFAULTS["cos_bins"])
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
        work = out_dir / f".tidal_torque_{snap:03d}.h5"
        print(f"  snapshot {snap:03d}:")
        try:
            lamina.run("tidal-torque", *lamina.output_args(args.sim, snap, "auto", None), "-o", work, *opts)
            t = lamina.read_table(work)
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            work.unlink(missing_ok=True)
            failed.append(snap)
            continue
        z = float(t["@redshift"])
        kind = f"{t['@halos']}_{t['@tidal_from']}"
        base = out_dir / f"tidal_torque_{kind}_z{z:.2f}"
        work.replace(f"{base}.h5")
        title = f"{args.sim}  z = {z:.2f}  ({int(t['@n_usable'])} {t['@halos']}, ICs z = {float(t['@z_ic']):.0f})"
        drawn = draw(t, base, title)
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
