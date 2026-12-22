"""Track (sub)halos along their SubLink main-progenitor branch: SIZE, SHAPE, ORIENTATION, MERGERS and the DTFE / PS-DTFE
FIELD ENVIRONMENT. 'lamina halos' measures them from the merger trees, group catalogues, snapshot chunks and grids; this
script draws its table, one figure per quantity, and keeps each branch as an .npz. With the additions (--env-smooth,
--tidal-smooth, --voids, --shape-iterative) more figures follow its environment along the branch: the density smoothed on
each scale, the tidal eigenvalues, the web class, the nearest void in its radius, the spin and the shape's axes against
the tidal axes, and the iterative shape beside the mass tensor's (kept as subhalo<ID>_extras.npz). With --shape-radii,
--images and --tree the evolution figures of plot_halo_evolution.py follow: a filmstrip of the particles in a fixed
frame with the ellipsoids and tidal axes, the shape's path and the axes on a sphere, the shape against radius over
time, the merger tree coloured by environment, and with --animate a GIF (or MP4) of the filmstrip."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path
import tempfile

import numpy as np

from dtfelib.cli import NoSimulation, make_parser, use_data_root, require_data_root, add_list_arg
from dtfelib import lamina
from dtfelib import figures as style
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


def _figures(t: dict, sim: str, path: Path):
    """draw(name, series, ylabel, ...) for one branch: '<path>_<name>.png' with each (y, label) of 'series' that has a
    finite value as a line against redshift; False (no figure) when none has."""
    x, finish = style.times(t["redshift"], t["snap"])

    def draw(name, series, ylabel, colors=style.COLORS, level=None, log=False, ylim=None, over=None, heading="one halo"):
        if not any(np.isfinite(np.asarray(y, dtype=float)).any() for y, _label in series):
            return False
        fig, ax = style.line_figure()
        for color, (y, label) in zip(colors, series):
            style.line(ax, x, y, color=color, label=label, ms=4)
        if level is not None:
            style.level(ax, level)
        if over is not None:
            over(ax, x)
        if log:
            ax.set_yscale("log")
        finish(ax)
        ax.set(ylabel=ylabel, **({"ylim": ylim} if ylim else {}))
        style.legend(ax)
        style.title(ax, heading, sim)
        path.parent.mkdir(parents=True, exist_ok=True)
        style.save_figure(fig, style.part(path, name))
        return True
    return draw


def plot_one(t: dict, sim: str, subfind0: int, outdir: Path, tag: str = ""):
    """subhalo<ID>_evolution<tag>_<mass|radius|shape|orientation|density>.png and the branch as an .npz."""
    draw = _figures(t, sim, outdir / f"subhalo{subfind0}_evolution{tag}.png")
    heading = f"subhalo {subfind0}"

    def mergers(ax, _x):                       # triangles along the top edge, larger for a larger mass ratio
        at, ratio = (np.asarray(t.get(k, np.empty(0)), dtype=float) for k in ("merger_x", "merger_ratio"))
        ok = np.isfinite(at)
        if ok.any():
            ax.scatter(at[ok] + np.isfinite(t["redshift"]).any(), np.full(int(ok.sum()), 0.96), transform=ax.get_xaxis_transform(),
                       marker="v", s=15 + 80 * np.clip(ratio[ok], 0, 1), color=style.COLORS[1], lw=0, label="mergers")

    draw("mass", [(t["mass_msun"], "mass")], "mass [$M_⊙$]", log=True, over=mergers, heading=heading)
    draw("radius", [(t["r200c_ckpc"], "$R_\\mathrm{200c}$"), (t["r_half_ckpc"], "half-mass radius")], "comoving radius [kpc]",
         log=True, heading=heading)
    if not draw("shape", [(t["b_over_a"], "b/a"), (t["c_over_a"], "c/a"), (t["triaxiality"], "triaxiality T")], "shape",
                ylim=(0, 1.05), heading=heading):
        print("    no particle data on disk for the shape (download groupcats -c and snapshot chunks)")
    draw("orientation", [(t["major_axis_cos"], "long axis"), (t["spin_cos"], "spin")], "|cos| of the angle to the last one",
         ylim=(0, 1.05), heading=heading)
    if "env_density" in t:
        draw("density", [(t["env_density"], None)], style.MAP_LABELS["density"] + " at the halo", level=1, log=True, heading=heading)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / f"subhalo{subfind0}_branch{tag}.npz",
                        **{k: v for k, v in t.items() if isinstance(v, np.ndarray)})


def plot_environment(t: dict, sim: str, subfind0: int, outdir: Path, tag: str = "", attrs=None):
    """The additions along the branch, subhalo<ID>_environment<tag>_<density|tide|web|alignment|void|shape>.png where the
    table has them: the density smoothed on each scale, the tidal eigenvalues, the web class, the spin and shape axes
    against the tidal axes, the nearest void in its radius, the iterative shape beside the mass tensor's. False when the
    table has none."""
    e = t.get("_extras")
    if not e:
        return False
    attrs = attrs or {}
    draw = _figures(t, sim, outdir / f"subhalo{subfind0}_environment{tag}.png")
    heading, drawn = f"subhalo {subfind0}", False
    if "env_smooth" in e:
        sm = e["env_smooth"]
        radii = e.get("env_smooth_mpc", np.arange(sm.shape[1], dtype=float))
        drawn |= draw("density", [(sm[:, r], f"smoothed over {radii[r]:g} Mpc" if radii[r] > 0 else "not smoothed") for r in range(sm.shape[1])],
                      style.MAP_LABELS["density"] + " at the halo", colors=style.shades(sm.shape[1]), level=1, log=True, heading=heading)
    if "tidal_eigenvalues" in e and np.isfinite(e["tidal_eigenvalues"]).any():
        drawn |= draw("tide", [(e["tidal_eigenvalues"][:, k], f"$λ_{k + 1}$") for k in range(3)], "eigenvalues of the tidal tensor",
                      level=float(attrs.get("lambda_th", 0.0)), over=lambda ax, _x: ax.set_yscale("symlog", linthresh=0.1), heading=heading)
        web = e["web_class"].astype(float)
        draw("web", [(np.where(web >= 0, web, np.nan), None)], "", heading=heading, ylim=(-0.4, len(WEB_NAMES) - 0.6),
             over=lambda ax, _x: ax.set_yticks(range(len(WEB_NAMES)), WEB_NAMES))
        draw("alignment", [(e["spin_tidal_cos"][:, 0], "spin, axis of fastest collapse"), (e["spin_tidal_cos"][:, 2], "spin, filament axis"),
                           (e["major_tidal_cos"][:, 2], "long axis, filament axis"),
                           (e["minor_tidal_cos"][:, 0], "short axis, axis of fastest collapse")],
             "|cos| of the angle between", level=0.5, ylim=(0, 1.05), heading=heading)
    if "void_x" in e:
        vx = e["void_x"]

        def inside(ax, x):
            within = e["in_void"].astype(bool) & np.isfinite(vx)
            if within.any():
                ax.plot(np.asarray(x)[within], vx[within], "o", ms=9, mfc="none", mec=style.INK, label="inside its underdense part")
        drawn |= draw("void", [(vx, "to its edge"), (e.get("void_x_interior", np.full(len(vx), np.nan)), "to its underdense part")],
                      "distance to the nearest void / its radius", level=1, over=inside, heading=heading)
    if "it_b_over_a" in e and np.isfinite(e["it_b_over_a"]).any():
        def mass_tensor(ax, x):
            for color, k in zip(style.COLORS, ("b_over_a", "c_over_a")):
                style.line(ax, x, t[k], color=color, ls="--", lw=1.2, marker=None)
            style.dashed(ax, "from the mass tensor")
            failed = ~e["it_converged"].astype(bool) & np.isfinite(e["it_b_over_a"])
            if failed.any():
                ax.plot(np.asarray(x)[failed], e["it_b_over_a"][failed], "x", color=style.INK, ms=8, zorder=5, label="not converged")
        drawn |= draw("shape", [(e["it_b_over_a"], "b/a"), (e["it_c_over_a"], "c/a")], "axis ratio", ylim=(0, 1.05), over=mass_tensor, heading=heading)
    if not drawn:
        return False
    keep = {k: v for k, v in e.items() if isinstance(v, np.ndarray)}
    keep.update(snap=t["snap"], redshift=t["redshift"])
    np.savez_compressed(outdir / f"subhalo{subfind0}_extras{tag}.npz", **keep)
    return True


def draw_evolution(t, sim, sid, outdir, tag="", attrs=None, animate="none") -> list:
    """The evolution figures the table allows (plot_halo_evolution.py): their paths."""
    if "_evo" not in t:
        return []
    outdir.mkdir(parents=True, exist_ok=True)
    out = [p for draw in (evo.filmstrip, evo.deformation, evo.tree_diagram) for p in draw(t, sim, sid, outdir, tag, attrs)]
    if animate != "none":
        out += evo.animation(t, sim, sid, outdir, tag, attrs, fmt=animate)
    return out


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
    style.apply()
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
        plot_one(t, args.sim, sid, outdir, tag)
        print(f"    -> {outdir / f'subhalo{sid}_evolution{tag}_*.png'}")
        if plot_environment(t, args.sim, sid, outdir, tag, attrs):
            print(f"    -> {outdir / f'subhalo{sid}_environment{tag}_*.png'}")
        for path in draw_evolution(t, args.sim, sid, outdir, tag, attrs, args.animate):
            print(f"    -> {path}")
    print("Done.")


if __name__ == "__main__":
    main()
