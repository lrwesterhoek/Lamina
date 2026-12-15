"""Void-centred stacked profiles in r / R: density, radial velocity, single-stream fraction. 'lamina profiles' measures
them (one table per snapshot, kept beside the figure); this script draws the table. The dashed lines on the v_r panel
are linear theory from the stacked density itself: what the voids would do if they expanded linearly; the dotted ones
on the density panel the HSW (2014) fit of each radius bin."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dtfelib import lamina, pipeline
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root
from dtfelib import figures as style

OUTPUT_DIR = Path(config.figures_path("void_profiles"))
DEFAULT_POINTS, DEFAULT_N_BOOT = 400, 200


def plot_stack(t, title, path, linear=True):
    """One panel per stacked field of the table 't' (lamina profiles), a curve with its band per radius bin; the
    dashed linear-theory v_r; the dotted HSW fit of each bin on the density panel where it is constrained."""
    panels = [(k, lab) for k, lab in (("density", r"$\rho / \bar\rho$"), ("v_r", r"$v_r$ [km/s]  (positive = outflow)"),
                                      ("single", "single-stream fraction of the shell")) if f"{k}_mean" in t]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.0), squeeze=False)
    edges, count, bins, min_count = t["edges"], t["count"], t["bins"], int(t["@min_count"])
    nbin = len(edges) - 1
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, max(nbin, 1)))
    rlab = r"R_v" if t["@radius"] == "r_v" else r"R_{\rm eff}"
    fitted = "hsw_constrained" in t and bool(np.any(t["hsw_constrained"]))
    for ax, (k, lab) in zip(axes[0], panels):
        for i in range(nbin):
            if count[i] < min_count:
                continue
            label = f"{edges[i]:.3g}-{edges[i + 1]:.3g} Mpc (n = {count[i]})"
            ax.plot(bins, t[f"{k}_mean"][i], color=colors[i], label=label)
            ax.fill_between(bins, t[f"{k}_lo"][i], t[f"{k}_hi"][i], color=colors[i], alpha=0.2, lw=0)
            if k == "density" and fitted and t["hsw_constrained"][i]:
                ax.plot(t["hsw_curve_x"], t["hsw_curve"][i], ":", color=colors[i], lw=1.2)
            if k == "v_r" and linear:
                ax.plot(bins, t["v_r_linear"][i], "--", color=colors[i], lw=1.0)
        ax.axhline(1.0 if k == "density" else 0.0, color="gray", lw=0.7, ls=":")
        ax.axvline(1.0, color="gray", lw=0.7, ls=":")
        ax.set_xlabel(f"$r / {rlab}$")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        if k == "v_r" and linear:
            ax.text(0.03, 0.03, "dashed: linear theory from the stacked density", transform=ax.transAxes, fontsize=7, color="0.3")
        if k == "single":
            ax.set_ylim(0, 1.02)
        if k == "density" and fitted:
            ax.text(0.97, 0.03, "dotted: HSW 2014 fit", transform=ax.transAxes, fontsize=7, color="0.3", ha="right")
    if any(count[i] >= min_count for i in range(nbin)):
        axes[0][0].legend(fontsize=7, title=f"${rlab}$ bin")
    else:
        axes[0][0].text(0.5, 0.5, f"no radius bin with {min_count} voids", transform=axes[0][0].transAxes, ha="center", color="0.4")
    style.set_suptitle(fig, title)
    fig.tight_layout()
    style.save_figure(fig, path)
    plt.close(fig)


def edges_tag(edges, default_edges) -> str:
    """'' for the default radius bins (as lamina computes them, or spelled out to 4 digits), else
    '_edges<e0>-<e1>-...' in Mpc (4 significant digits, '.' kept), so a rerun with other --edges never overwrites the
    default stack under the same name."""
    if [f"{float(e):.4g}" for e in edges] == [f"{float(e):.4g}" for e in default_edges]:
        return ""
    return "_edges" + "-".join(f"{float(e):.4g}" for e in edges)


def main():
    parser = make_parser("Void-centred stacked profiles in r / R_v (r / R_eff with --radius r_eff): density, v_r, single-stream fraction.")
    add_snaps_arg(parser)
    parser.add_argument("--sample", choices=("resolved", "deep"), default="resolved",
                        help="well-resolved voids, or those also deeper than the deep-void threshold")
    parser.add_argument("--radius", choices=("r_v", "r_eff"), default="r_v",
                        help="the void radius the shells and bins are in: r_v, the measured one (default), or r_eff, "
                             "the ellipsoid's")
    parser.add_argument("--keep-overlaps", action="store_true",
                        help="stack every resolved void, not only the distinct ones (none whose centre lies inside a "
                             "deeper void's min(R_v, R_eff))")
    add_list_arg(parser, "--edges", kind=float, default=None, metavar="MPC",
                 help="radius bin edges in Mpc, space-separated (default in smoothing lengths: R_v 0, 2.5, 3.5, 5; "
                      "R_eff 0, 5, 6, 7; and the wrap cap L/6); other edges tag the files '_edges<e0>-<e1>-...'")
    parser.add_argument("--points", type=int, default=DEFAULT_POINTS, help="points per shell")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="bootstrap resamples for the bands")
    parser.add_argument("--no-linear", action="store_true", help="no linear-theory v_r overlay")
    add_out_arg(parser, f"{OUTPUT_DIR}/<sim>")
    pipeline.add_smoothing_mpc_arg(parser)
    args = parser.parse_args()
    style.apply()
    pipeline.apply_smoothing_args(args, "void-profiles")
    use_data_root(args.data_root)
    if args.raw:
        raise SystemExit("--raw: lamina profiles reads the volume-averaged grids only")
    if args.edges is not None and (len(args.edges) < 2 or any(b <= a for a, b in zip(args.edges, args.edges[1:]))):
        raise SystemExit(f"--edges must be at least two increasing numbers, got {' '.join(f'{e:g}' for e in args.edges)}")
    snaps = args.snaps if args.snaps else [args.snap]
    out_dir = Path(args.out).expanduser() if args.out else OUTPUT_DIR / args.sim
    out_dir.mkdir(parents=True, exist_ok=True)
    failed, written = [], []
    for snap in snaps:
        work = out_dir / f".void_profiles_{snap:03d}.h5"
        cmd = [*lamina.output_args(args.sim, snap, args.method, args.prefix), "-o", work, "--sample", args.sample,
               "--radius", args.radius, "--points", args.points, "--n-boot", args.n_boot, *lamina.catalogue_args()]
        if args.keep_overlaps:
            cmd.append("--keep-overlaps")
        if args.edges is not None:
            cmd += ["--edges", *map(repr, map(float, args.edges))]
        print(f"  snapshot {snap:03d}:")
        try:
            lamina.run("profiles", *cmd)
            t = lamina.read_table(work)
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            failed.append(snap)
            continue
        z = float(t["@redshift"])
        tag = args.prefix or t["@method"]                 # named by what it holds, as the pk files are
        kind = args.sample + ("" if args.radius == "r_v" else "_reff") + ("_overlaps" if args.keep_overlaps else "") \
            + edges_tag(t["edges"], t["default_edges"]) \
            + (f"_{pipeline.smoothing_tag()}" if pipeline.smoothing_tag() else "")    # a non-default sigma: its own file
        base = out_dir / f"void_profiles_{tag}_{kind}_z{z:.2f}"    # suffixes APPENDED
        work.replace(f"{base}.h5")
        what = f"{'' if args.keep_overlaps else 'distinct '}{args.sample}"
        title = f"{args.sim}  z = {z:.2f}  {t['@method']}  ({what} voids, {len(t['index'])}, r/{args.radius})"
        plot_stack(t, title, Path(f"{base}.png"), linear=not args.no_linear and "v_r_linear" in t)
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
