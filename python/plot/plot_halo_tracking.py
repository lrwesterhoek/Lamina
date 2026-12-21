"""Track (sub)halos along their SubLink main-progenitor branch: SIZE, SHAPE, ORIENTATION, MERGERS and the DTFE / PS-DTFE
FIELD ENVIRONMENT. 'lamina halos' measures them from the merger trees, group catalogues, snapshot chunks and grids; this
script draws its table and keeps each branch as an .npz. With the additions (--env-smooth, --tidal-smooth, --voids,
--shape-iterative) a second figure per halo follows its environment along the branch: the density smoothed on each
scale, the tidal eigenvalues and web class, the nearest void in its radius, the spin and the shape's axes against the
tidal axes, and the iterative shape beside the mass tensor's (kept as subhalo<ID>_extras.npz). With --shape-radii,
--images and --tree the evolution figures of plot_halo_evolution.py follow: a filmstrip of the particles in a fixed
frame with the ellipsoids and tidal axes, the shape's path and the axes on a sphere, the shape against radius over
time, the merger tree coloured by environment, and with --animate a GIF (or MP4) of the filmstrip."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path
import tempfile

import numpy as np
import matplotlib.pyplot as plt

from dtfelib.cli import NoSimulation, make_parser, use_data_root, require_data_root, add_list_arg
from dtfelib import lamina
from dtfelib.figures import plot_finite, save_figure   # plot_finite: a line through the finite samples only
import plot_halo_evolution as evo

FIGURE_ROOT = Path(config.figures_path("halo_tracking"))

# the table's per-snapshot arrays, in the order the .npz files kept them
TRACK_KEYS = ("snap", "redshift", "subfind_id", "central", "mass_msun", "r_half_ckpc", "r200c_ckpc", "b_over_a",
              "c_over_a", "triaxiality", "major_axis_cos", "spin_cos", "pos_ckpc_h")
ENV_KEYS = ("env_density",)
# the additions' per-snapshot arrays (those the table has)
EXTRA_KEYS = ("env_smooth", "tidal_eigenvalues", "tidal_axes", "web_class", "spin_tidal_cos", "major_tidal_cos",
              "minor_tidal_cos", "void_x", "void_x_interior", "void_r_mpc", "void_row", "in_void", "it_b_over_a", "it_c_over_a",
              "it_triaxiality", "it_axes", "it_major_ckpc", "it_r0_ckpc", "it_n_used", "it_iterations", "it_converged",
              "shape_axes", "spin")
WEB_NAMES = ("void", "sheet", "filament", "knot")
WEB_COLORS = ("#dbe9f6", "#d9f0d3", "#fde0c5", "#f4cccc")


def addition_args(args) -> list:
    """The additions' flags of the parsed arguments (none: the tracker's numbers alone)."""
    a = []
    if args.env_smooth:
        a += ["--env-smooth", *map(repr, map(float, args.env_smooth))]
    if args.tidal_smooth > 0:
        a += ["--tidal-smooth", repr(float(args.tidal_smooth))]
        if args.lambda_th != 0:
            a += ["--lambda-th", repr(float(args.lambda_th))]
    if args.voids:
        a.append("--voids")
        try:                                           # the void figures' smoothing, footprint and gate
            cat = lamina.catalogue_args()
        except NoSimulation:                           # no LAMINA_SIM for the settings: lamina's own defaults
            cat = []
        for flag, mine in (("--smooth-mpc", "--void-smooth-mpc"), ("--footprint", "--void-footprint"),
                           ("--gate", "--void-gate")):
            if flag in cat:
                a += [mine, cat[cat.index(flag) + 1]]
    if args.shape_iterative:
        a.append("--shape-iterative")
    if args.shape_radii:
        a += ["--shape-radii", *map(repr, map(float, args.shape_radii))]
        if args.shape_region != "shell":
            a += ["--shape-region", args.shape_region]
    if (args.shape_iterative or args.shape_radii) and args.shape_weight != "unweighted":
        a += ["--shape-weight", args.shape_weight]
    if args.images > 0:
        a += ["--images", str(int(args.images))]
        if args.image_scale != "r200c":
            a += ["--image-scale", args.image_scale]
    if args.tree:
        a.append("--tree")
        if args.tree_min_ratio != 1e-3:
            a += ["--tree-min-ratio", repr(float(args.tree_min_ratio))]
    return a


def halo_table(args, work) -> dict:
    """'lamina halos' for the parsed arguments: its table. SystemExit when lamina refuses."""
    path = Path(work) / "halos.h5"
    cmd = ["--sim", args.sim, "--data-root", str(require_data_root()), "--start-snap", args.snap,
           "--n-halos", args.top, "--min-ratio", repr(float(args.min_ratio)), "-o", path]
    if args.max_particles != 2_000_000:
        cmd += ["--max-particles", args.max_particles]
    if args.subhalo:
        cmd += ["--subhalos", *args.subhalo]
    cmd += addition_args(args)
    if args.no_environment:
        cmd += ["--no-environment"]
    else:
        cmd += ["--estimator", args.method] + (["--prefix", args.prefix] if args.prefix else []) \
            + (["--raw"] if args.raw else [])
    try:
        lamina.run("halos", *cmd, say=print)
    except RuntimeError as e:
        raise SystemExit(f"{args.sim}: {e}")
    return lamina.read_table(path)


def tracks_of(t) -> dict:
    """{subfind0: track} of a 'lamina halos' table, each track the dict of per-snapshot arrays the figures and the .npz
    files take (snapshots descending), with the mergers on the figure's x axis (redshift, or snapshot without any)."""
    out = {}
    for w in range(int(t["@n_halos"])):
        pre = f"halo{w}_"
        tr = {k: np.asarray(t[pre + k]) for k in TRACK_KEYS}
        tr["snap"] = tr["snap"].astype(int)
        tr["subfind_id"] = tr["subfind_id"].astype(int)
        tr["central"] = tr["central"].astype(bool)
        use_z = np.isfinite(tr["redshift"]).any()
        tr["merger_x"] = np.asarray(t[pre + "merger_redshift"], dtype=float) if use_z \
            else np.asarray(t[pre + "merger_snap"]).astype(float)
        tr["merger_ratio"] = np.asarray(t[pre + "merger_ratio"], dtype=float)
        tr["_merger_snap"] = tuple(int(x) for x in t[pre + "merger_snap"])   # a tuple: not in the .npz
        if pre + "env_density" in t:
            tr.update({k: np.asarray(t[pre + k]) for k in ENV_KEYS})
        extras = {k: np.asarray(t[pre + k]) for k in EXTRA_KEYS if pre + k in t}
        if extras:
            if "env_smooth_mpc" in t:
                extras["env_smooth_mpc"] = np.asarray(t["env_smooth_mpc"], float)
            tr["_extras"] = extras
        ev = evo.evolution_of(t, pre)
        if ev:
            tr["_evo"] = ev
        out[int(t[f"@{pre}subfind0"])] = tr
    return out


def plot_one(t: dict, sim: str, subfind0: int, snap0: int, outdir: Path, tag: str = ""):
    x = t["redshift"]
    xlabel = "redshift z"
    if not np.isfinite(x).any():
        x, xlabel = t["snap"], "snapshot"

    have_env = np.isfinite(t.get("env_density", np.array(np.nan))).any()
    npanel = 4 if have_env else 3
    fig, axes_ = plt.subplots(npanel, 1, figsize=(8, 4 * npanel), sharex=True)
    ax1, ax2, ax3 = axes_[0], axes_[1], axes_[2]

    ax1.plot(x, t["mass_msun"], "-", color="tab:blue", lw=1.6, label=r"$M_{\rm sub}$ [$M_\odot$]")
    ax1.set_yscale("log")
    # merger events: tick marks along the top edge (size ~ mass ratio) instead of full-height
    # vertical lines, which drowned the mass curve for merger-rich halos
    mz = np.asarray(t.get("merger_x", np.empty(0)), dtype=float)
    mr = np.asarray(t.get("merger_ratio", np.empty(0)), dtype=float)
    ok_m = np.isfinite(mz)
    if ok_m.any():
        ax1.scatter(mz[ok_m], np.full(int(ok_m.sum()), 0.97), transform=ax1.get_xaxis_transform(),
                    marker="v", s=18 + 60 * np.clip(mr[ok_m], 0, 1), color="crimson",
                    alpha=0.7, clip_on=False,
                    label=f"mergers $\\geq$1:10 (n={int(ok_m.sum())}, size~ratio)")
    ax1b = ax1.twinx()
    plot_finite(ax1b, x, t["r_half_ckpc"], "--", color="tab:orange", lw=1.2, label=r"$r_{1/2}$ [ckpc]")
    plot_finite(ax1b, x, t["r200c_ckpc"], "--", color="tab:green", lw=1.2, label=r"$R_{200c}$ [ckpc]")
    ax1b.set_yscale("log")
    ax1.set_ylabel("mass"); ax1b.set_ylabel("radius [ckpc]")
    ax1.set_title(f"{sim}  subhalo {subfind0} (snap {snap0}) — size / shape / orientation"
                  + (" / environment" if have_env else ""))
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower right")

    plot_finite(ax2, x, t["b_over_a"], "o-", ms=4, label="b/a")
    plot_finite(ax2, x, t["c_over_a"], "s-", ms=4, label="c/a")
    plot_finite(ax2, x, t["triaxiality"], "^--", ms=4, alpha=0.5, label="triaxiality T")
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("axis ratios"); ax2.legend(fontsize=9)
    if not np.isfinite(t["b_over_a"]).any():
        ax2.text(0.5, 0.5, "no particle data on disk for shape\n"
                 "(download groupcats -c and snapshot chunks)",
                 transform=ax2.transAxes, ha="center", va="center", fontsize=10, color="crimson")

    plot_finite(ax3, x, t["major_axis_cos"], "o-", ms=4, label=r"major axis $|\cos\theta|$ vs latest")
    plot_finite(ax3, x, t["spin_cos"], "-", color="tab:orange", lw=0.8, alpha=0.55,
                label=r"spin $|\cos\theta|$ vs latest (per-snapshot, noisy)")
    ax3.set_ylim(0, 1.05); ax3.set_ylabel("orientation drift")
    ax3.legend(fontsize=9)

    if have_env:
        ax4 = axes_[3]
        d = t["env_density"]
        plot_finite(ax4, x, d, "o-", ms=4, color="tab:purple",
                    label=r"$\rho/\bar\rho$ at halo position (%s)" % t.get("env_method", "?"))
        ax4.set_yscale("log")
        ax4.axhline(1.0, color="gray", lw=0.8, ls=":")
        ax4.set_ylabel(r"$\rho/\bar\rho$")
        ax4.legend(fontsize=8, loc="lower right")
        ax4.set_xlabel(xlabel)
    else:
        ax3.set_xlabel(xlabel)

    for ax in axes_:
        ax.grid(alpha=0.3)
    if xlabel.startswith("redshift"):
        axes_[-1].invert_xaxis()

    outdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    save_figure(fig, outdir / f"subhalo{subfind0}_evolution{tag}.png", dpi=config.TRACK_DPI, bbox_inches="tight")
    plt.close(fig)
    np.savez_compressed(outdir / f"subhalo{subfind0}_branch{tag}.npz",
                        **{k: v for k, v in t.items() if isinstance(v, np.ndarray)})


def plot_environment(t: dict, sim: str, subfind0: int, snap0: int, outdir: Path, tag: str = "", attrs=None):
    """The additions along the branch, one panel each where the table has them: the density smoothed on each scale,
    the tidal eigenvalues over the web class, the nearest void in its radius, the spin and shape axes against the
    tidal axes, the iterative shape beside the mass tensor's. False when the table has none."""
    e = t.get("_extras")
    if not e:
        return False
    attrs = attrs or {}
    x = t["redshift"]
    xlabel = "redshift z"
    if not np.isfinite(x).any():
        x, xlabel = t["snap"], "snapshot"
    panels = []
    if "env_smooth" in e and np.isfinite(e["env_smooth"]).any():
        panels.append("density")
    if "tidal_eigenvalues" in e and np.isfinite(e["tidal_eigenvalues"]).any():
        panels += ["tidal", "align"]
    if "void_x" in e and np.isfinite(e["void_x"]).any():
        panels.append("void")
    if "it_b_over_a" in e and np.isfinite(e["it_b_over_a"]).any():
        panels.append("shape")
    if not panels:
        return False
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 3.3 * len(panels)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, p in zip(axes, panels):
        if p == "density":
            sm = e["env_smooth"]
            radii = e.get("env_smooth_mpc", np.arange(sm.shape[1], dtype=float))
            colors = plt.cm.plasma(np.linspace(0.1, 0.8, sm.shape[1]))
            for r in range(sm.shape[1]):
                plot_finite(ax, x, sm[:, r], "o-", ms=3, color=colors[r],
                            label=f"smoothed {radii[r]:g} Mpc" if radii[r] > 0 else "unsmoothed (trilinear)")
            if "env_density" in t:
                plot_finite(ax, x, t["env_density"], ":", color="gray", lw=1.0, label="the tracker's sample")
            ax.set_yscale("log")
            ax.axhline(1.0, color="gray", lw=0.7, ls=":")
            ax.set_ylabel(r"$\rho/\bar\rho$ at the halo")
        elif p == "tidal":
            ev = e["tidal_eigenvalues"]
            web = e["web_class"].astype(int)
            xs = np.asarray(x, float)
            for i in range(len(xs)):                   # the web class as a band about each snapshot
                if web[i] < 0 or not np.isfinite(xs[i]):
                    continue
                gaps = [abs(xs[i] - xs[j]) for j in (i - 1, i + 1) if 0 <= j < len(xs) and np.isfinite(xs[j])]
                half = 0.5 * min(gaps) if gaps else 0.05
                ax.axvspan(xs[i] - half, xs[i] + half, color=WEB_COLORS[web[i]], lw=0)
            for k, (c, lab) in enumerate((("tab:red", r"$\lambda_1$"), ("tab:orange", r"$\lambda_2$"),
                                          ("tab:blue", r"$\lambda_3$"))):
                plot_finite(ax, x, ev[:, k], "o-", ms=3, color=c, label=lab)
            ax.axhline(float(attrs.get("lambda_th", 0.0)), color="gray", lw=0.7, ls=":")
            ax.set_yscale("symlog", linthresh=0.1)
            ax.set_ylabel(f"tidal eigenvalues ({float(attrs.get('tidal_smooth_mpc', 0)):g} Mpc)")
            for w, name in enumerate(WEB_NAMES):
                ax.fill_between([], [], color=WEB_COLORS[w], label=name)
        elif p == "align":
            sc = e["spin_tidal_cos"]
            plot_finite(ax, x, sc[:, 0], "o-", ms=3, color="tab:red", label=r"spin $\cdot e_1$ (collapse)")
            plot_finite(ax, x, sc[:, 2], "o-", ms=3, color="tab:blue", label=r"spin $\cdot e_3$ (filament axis)")
            if np.isfinite(e["major_tidal_cos"]).any():
                plot_finite(ax, x, e["major_tidal_cos"][:, 2], "s--", ms=3, color="tab:green",
                            label=r"major axis $\cdot e_3$")
                plot_finite(ax, x, e["minor_tidal_cos"][:, 0], "^--", ms=3, color="tab:purple",
                            label=r"minor axis $\cdot e_1$")
            ax.axhline(0.5, color="gray", lw=0.7, ls=":")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(r"$|\cos\theta|$ (0.5: random)")
        elif p == "void":
            vx = e["void_x"]
            plot_finite(ax, x, vx, "o-", ms=3, color="tab:blue", label="nearest void")
            if "void_x_interior" in e and np.isfinite(e["void_x_interior"]).any():
                plot_finite(ax, x, e["void_x_interior"], "s--", ms=3, color="tab:cyan",
                            label=r"nearest void, in its underdense radius ($\Delta = -0.8$)")
            inside = e["in_void"].astype(bool) & np.isfinite(vx)
            if inside.any():
                ax.scatter(np.asarray(x)[inside], vx[inside], s=30, facecolor="none", edgecolor="crimson",
                           label="inside a void's underdense interior", zorder=3)
            ax.axhline(1.0, color="gray", lw=0.8, ls="--")
            ax.set_ylabel(r"$r / R_v$" if attrs.get("void_radius", "r_v") == "r_v" else r"$r / R_{\rm eff}$")
        elif p == "shape":
            plot_finite(ax, x, e["it_b_over_a"], "o-", ms=3, color="tab:blue", label="b/a iterative")
            plot_finite(ax, x, e["it_c_over_a"], "s-", ms=3, color="tab:orange", label="c/a iterative")
            plot_finite(ax, x, t["b_over_a"], "+:", ms=7, color="tab:blue", lw=1.0, label="b/a mass tensor")
            plot_finite(ax, x, t["c_over_a"], "+:", ms=7, color="tab:orange", lw=1.0, label="c/a mass tensor")
            unconv = ~e["it_converged"].astype(bool) & np.isfinite(e["it_b_over_a"])
            if unconv.any():
                ax.scatter(np.asarray(x)[unconv], e["it_b_over_a"][unconv], marker="x", color="crimson",
                           label="not converged")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("axis ratios")
        ax.legend(fontsize=7, loc="best", ncol=2)
        ax.grid(alpha=0.3)
    axes[0].set_title(f"{sim}  subhalo {subfind0} (snap {snap0}) — environment along the branch")
    axes[-1].set_xlabel(xlabel)
    if xlabel.startswith("redshift"):
        axes[-1].invert_xaxis()
    outdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    save_figure(fig, outdir / f"subhalo{subfind0}_environment{tag}.png", dpi=config.TRACK_DPI, bbox_inches="tight")
    plt.close(fig)
    keep = {k: v for k, v in e.items() if isinstance(v, np.ndarray)}
    keep.update(snap=t["snap"], redshift=t["redshift"])
    np.savez_compressed(outdir / f"subhalo{subfind0}_extras{tag}.npz", **keep)
    return True


def draw_evolution(t, sim, sid, snap0, outdir, tag="", attrs=None, animate="none") -> list:
    """The evolution figures the table allows (plot_halo_evolution.py): their paths."""
    if "_evo" not in t:
        return []
    outdir.mkdir(parents=True, exist_ok=True)
    out = [evo.filmstrip(t, sim, sid, snap0, outdir, tag, attrs), evo.deformation(t, sim, sid, snap0, outdir, tag, attrs),
           evo.tree_diagram(t, sim, sid, snap0, outdir, tag, attrs)]
    if animate != "none":
        out.append(evo.animation(t, sim, sid, snap0, outdir, tag, attrs, fmt=animate))
    return [p for p in out if p is not None]


def main(argv=None):
    def extra(p):
        p.add_argument("--subhalos", dest="subhalo", type=int, nargs="+", metavar="ID",
                       help="SubfindID(s) at --start-snap to track (default: the --n-halos most massive centrals)")
        p.add_argument("--n-halos", dest="top", type=int, default=5, metavar="N",
                       help="if --subhalos is not given: track the N most massive centrals (default 5)")
        p.add_argument("--min-ratio", type=float, default=0.1,
                       help="minimum secondary/main mass ratio for a merger tick (default 0.1)")
        p.add_argument("--no-environment", action="store_true",
                       help="skip sampling the DTFE/PS-DTFE field environment")
        p.add_argument("--max-particles", type=int, default=2_000_000,
                       help="a shape from every k-th particle above this many (default 2000000)")
        g = p.add_argument_group("additions (each off unless given)")
        add_list_arg(g, "--env-smooth", kind=float, default=None, metavar="MPC",
                     help="the density smoothed on these radii (Mpc) at the halo along the branch")
        g.add_argument("--tidal-smooth", type=float, default=0.0, metavar="MPC",
                       help="the tidal tensor on this smoothing (Mpc): eigenvalues, web class, spin/shape alignment")
        g.add_argument("--lambda-th", type=float, default=0.0, help="the web class's threshold (default 0)")
        g.add_argument("--voids", action="store_true", help="the nearest void of each snapshot in its radius")
        g.add_argument("--shape-iterative", action="store_true",
                       help="the shape by the iterative shape tensor within the R200c ellipsoid as well")
        add_list_arg(g, "--shape-radii", kind=float, default=None, metavar="F",
                     help="the iterative shape at these fractions of R200c at every snapshot (shape against radius)")
        g.add_argument("--shape-region", choices=("shell", "enclosed"), default="shell",
                       help="--shape-radii: the local shape in ellipsoidal shells (default, Zemp et al. 2011) or the "
                            "whole ellipsoid")
        g.add_argument("--shape-weight", choices=("unweighted", "reduced"), default="unweighted",
                       help="the iterative tensor: unweighted (default, Zemp et al. 2011) or reduced (Allgood et al. "
                            "2006; rounder)")
        g.add_argument("--images", type=int, default=0, metavar="PIXELS",
                       help="a filmstrip of the particles in the frame of the latest shape, this many pixels a side")
        g.add_argument("--image-scale", choices=("r200c", "fixed"), default="r200c",
                       help="each image at its own R200c (default) or all at the latest R200c (comoving)")
        g.add_argument("--tree", action="store_true", help="the whole merger tree, coloured by the environment")
        g.add_argument("--tree-min-ratio", type=float, default=1e-3,
                       help="leave out progenitors below this fraction of the halo's mass (default 0.001)")
        g.add_argument("--animate", choices=("none", "gif", "mp4"), default="none",
                       help="with --images: the filmstrip as an animation (mp4 needs ffmpeg, else gif)")
    parser = make_parser("Track subhalo size/shape/orientation/mergers/environment along "
                         "SubLink main-progenitor branches.", snap_option="--start-snap",
                         snap_help="the snapshot the subhalos are chosen at and followed back from (default 99)")
    extra(parser)
    args = parser.parse_args(argv)
    # --data-root for the trees, group catalogues, headers and grids alike
    use_data_root(args.data_root)
    with tempfile.TemporaryDirectory(prefix="halo-track-") as work:
        table = halo_table(args, work)
        tracks = tracks_of(table)
    attrs = {k[1:]: v for k, v in table.items() if k.startswith("@")}

    if not args.no_environment:
        for t in tracks.values():
            t["env_method"] = args.method + (f", {args.prefix}" if args.prefix else "") + (", raw" if args.raw else "")

    outdir = FIGURE_ROOT / args.sim
    # another grid set's environment gets its own files (the default ones keep their names)
    tag = "" if args.no_environment else (f"_{args.prefix.rstrip('.')}" if args.prefix else "") + ("_raw" if args.raw else "")
    for sid, t in tracks.items():
        plot_one(t, args.sim, sid, args.snap, outdir, tag)
        print(f"    -> {outdir / f'subhalo{sid}_evolution{tag}.png'}")
        if plot_environment(t, args.sim, sid, args.snap, outdir, tag, attrs):
            print(f"    -> {outdir / f'subhalo{sid}_environment{tag}.png'}")
        for path in draw_evolution(t, args.sim, sid, args.snap, outdir, tag, attrs, args.animate):
            print(f"    -> {path}")
    print("Done.")


if __name__ == "__main__":
    main()
