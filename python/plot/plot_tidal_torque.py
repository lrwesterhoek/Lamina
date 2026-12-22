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

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root

OUTPUT_DIR = Path(config.figures_path("tidal_torque"))

# lamina tidal-torque's defaults (the GUI's figure set repeats them; only a changed value is passed on)
DEFAULTS = dict(halos="groups", mass="", min_particles=300, tidal_from="velocity", grid=0, smooth_factor=1.0,
                scale_scan=(0.5, 0.71, 1.0, 1.41, 2.0), cos_bins=20, n_boot=200, seed=0, min_count=10)
FLAGS = tuple(DEFAULTS)
# Porciani, Dekel & Hoffman (2002, MNRAS 332, 325), method 1 (top-hat at R_L): |j_TTT| / |j_IC| at the initial time,
# mean 0.95, median 0.83; the final spin's direction about 50 degrees off on average; linear growth to about t0 / 3
PDH_RATIO_MEAN, PDH_RATIO_MEDIAN, PDH_ANGLE, PDH_T_LIN = 0.95, 0.83, 50.0, 1.0 / 3.0
PAIRS = (("cos_ttt_ic", "angle_ttt_ic", "predicted and initial spin", "predicted_initial", style.COLORS[0]),
         ("cos_ttt_final", "angle_ttt_final", "predicted and final spin", "predicted_final", style.COLORS[1]),
         ("cos_ic_final", "angle_ic_final", "initial and final spin", "initial_final", style.COLORS[2]))
PDH = "Porciani et al. (2002)"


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

def _names(t, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in t[key]]


def _rows(t):
    """The rows with statistics (enough halos), every row's label and colour."""
    labels = style.mass_labels(t["mass_edges"])
    return [r for r in range(len(labels)) if np.isfinite(t["stat"][r, 0, 0])], labels, style.bin_colours(len(labels))


# ---------------------------------------------------------------------------------------------------------- figures

def plot_alignment(t, where, path):
    """'<path>_<predicted_initial|predicted_final|initial_final>.png': the distribution of each cosine per mass bin;
    '<path>_angles.png': the mean angles per mass bin with their bootstrap errors."""
    rows, labels, colors = _rows(t)
    if not rows:
        return False
    names = _names(t, "stat_names")
    for p, (_cos, _angle, pair, name, _color) in enumerate(PAIRS):
        fig, ax = style.line_figure()
        for r in rows:
            ax.stairs(t["hist_cos"][r, p], np.asarray(t["cos_edges"], float), color=colors[r], lw=1.8, label=labels[r])
        style.level(ax, 0.5, "random directions")
        ax.set(xlabel=f"cos of the angle between the {pair}", ylabel="probability density", xlim=(-1, 1))
        ax.legend(loc="upper left")
        style.title(ax, "tidal torques", *where)
        style.save_figure(fig, style.part(path, name))
    fig, ax = style.line_figure()
    for j, (_cos, angle, pair, _name, color) in enumerate(PAIRS):
        v = np.array([t["stat"][r, names.index(angle)] for r in rows])
        style.line(ax, np.arange(len(rows)) + (j - 1) * 0.12, v[:, 0], err=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=color, ls="", label=pair)
    style.level(ax, 90, "random directions")
    ax.axhline(PDH_ANGLE, color=PAIRS[1][4], lw=1.2, ls=":", zorder=1, label=f"predicted and final, {PDH}")
    style.categories(ax, [labels[r] for r in rows], "halo mass")
    ax.set(ylabel="mean angle [°]", ylim=(0, 140), yticks=range(0, 121, 30))
    style.finish(fig, ax, style.part(path, "angles"), "tidal torques", *where)
    return True


def plot_amplitude(t, where, path):
    """'<path>_size.png': |j_TTT| / |j_IC| per mass bin beside Porciani et al.'s median; '<path>_growth_time.png': the time
    linear growth must run to reach the final spin (from j_IC and from j_TTT), all halos. The medians go to the log."""
    rows, labels, colors = _rows(t)
    if not rows:
        return False
    names = _names(t, "stat_names")
    fig, ax = style.line_figure()
    for r in rows:
        ax.stairs(t["hist_log_ratio"][r], 10 ** np.asarray(t["log_ratio_edges"], float), color=colors[r], lw=1.8, label=labels[r])
    print("    median predicted / initial spin: " + ", ".join(f"{t['stat'][r, names.index('ratio_ttt_ic'), 0]:.2f}" for r in rows)
          + f" per mass bin (Porciani et al. 2002: {PDH_RATIO_MEDIAN}, mean {PDH_RATIO_MEAN})")
    style.level(ax, x=PDH_RATIO_MEDIAN, label=f"median of {PDH}")
    ax.set_xscale("log")
    style.log_ticks(ax.xaxis)
    ax.set(xlabel="predicted spin / initial spin", ylabel="probability density")
    style.finish(fig, ax, style.part(path, "size"), "tidal torques", *where)

    hist = np.asarray(t["hist_t_lin"][-1], float)
    if np.isfinite(hist).any():
        fig, ax = style.line_figure()
        for i, key, label, color in ((1, "t_lin_ttt", "from the predicted spin", style.COLORS[0]), (0, "t_lin_ic", "from the initial spin", style.COLORS[1])):
            ax.stairs(hist[i], np.asarray(t["t_lin_edges"], float), color=color, lw=1.8, label=label)
            print(f"    linear growth reaches the final spin {label} at a median {t['stat'][-1, names.index(key), 0]:.2f} of the time")
        if abs(float(t["@redshift"])) < 0.05:
            style.level(ax, x=PDH_T_LIN, label=PDH)
        ax.set(xlabel="time when linear growth reaches the final spin / time of the output", ylabel="probability density")
        style.finish(fig, ax, style.part(path, "growth_time"), "tidal torques", *where)
    return True


def plot_scales(t, where, path):
    """Against the smoothing radius in units of R_L, per mass bin: '<path>_<initial|final|size>.png', the median cosines of
    the predicted with the initial and final spin and the median amplitude ratio."""
    rows, labels, colors = _rows(t)
    f = np.asarray(t["scan_factors"], float)
    if not rows or len(f) < 2:
        return False
    for w, (name, ylabel) in enumerate((("initial", "median cos of predicted and initial spin"), ("final", "median cos of predicted and final spin"),
                                        ("size", "median predicted spin / initial spin"))):
        fig, ax = style.line_figure()
        for r in rows:
            v = np.asarray(t["scan_stat"][r, :, w], float)
            if np.isfinite(v[:, 0]).any():
                style.line(ax, f, v[:, 0], color=colors[r], label=labels[r], band=(v[:, 1], v[:, 2]))
        style.level(ax, x=float(t["@smooth_factor"]))
        ax.set_xscale("log")
        ax.set_xticks(f, [f"{v:g}" for v in f])
        ax.minorticks_off()
        ax.set(xlabel="smoothing radius / radius of the halo's matter at the start", ylabel=ylabel)
        style.finish(fig, ax, style.part(path, name), "tidal torques", *where)
    return True


def plot_axes(t, where, path):
    """'<path>_tensors.png': the median |cos| between the inertia tensor's axes and the tidal tensor's (all halos);
    '<path>_halos.png': the cosine of the predicted and final spins of every halo against its mass."""
    if not _rows(t)[0]:
        return False
    fig, ax = style.map_figure()
    m = np.asarray(t["axes_cos_median"][-1], float)
    shown = ax.imshow(m, vmin=0, vmax=1, cmap="magma")
    for i, j in zip(*np.nonzero(np.isfinite(m))):
        ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="white" if m[i, j] < 0.6 else "black")
    ax.set_xticks(range(3), ["fastest", "intermediate", "slowest"])
    ax.set_yticks(range(3), ["long", "intermediate", "short"], rotation=90, va="center")
    ax.set(xlabel="axis of the tides, by collapse", ylabel="axis of the halo's matter at the start")
    fig.colorbar(shown, ax=ax, label="median |cos| of the angle (random: 0.5)", fraction=0.046, pad=0.04)
    style.title(ax, "tidal torques", *where)
    style.save_figure(fig, style.part(path, "tensors"))

    ok = t["halo_usable"].astype(bool) & np.isfinite(t["cos_ttt_final"])
    fig, ax = style.line_figure()
    ax.scatter(t["halo_mass_msun"][ok], t["cos_ttt_final"][ok], s=6, alpha=0.5, lw=0, color=style.COLORS[1])
    style.level(ax, 0)
    ax.set_xscale("log")
    ax.set(xlabel="halo mass [$M_⊙$]", ylabel="cos of the angle between predicted and final spin", ylim=(-1.02, 1.02))
    style.finish(fig, ax, style.part(path, "halos"), "tidal torques", *where)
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


def draw(t, base, sim) -> list:
    """The figures of one table at '<base>_<suffix>_<name>.png'; the suffixes drawn."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    where = (sim, style.at_redshift(float(t["@redshift"])))
    return [suffix for suffix, fn in (("alignment", plot_alignment), ("amplitude", plot_amplitude),
                                      ("scales", plot_scales), ("axes", plot_axes))
            if fn(t, where, Path(f"{base}_{suffix}.png"))]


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
        drawn = draw(t, base, args.sim)
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
