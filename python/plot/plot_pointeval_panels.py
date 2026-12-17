"""Publication-resolution continuous-field maps from '--sample-points' output. The maps (the plane or the slab's mean,
each pixel's KxK sub-samples: the density averaged, the stream count's largest) are 'lamina pointmaps''s.

    python3 plot/plot_pointeval_panels.py --root <PS-DTFE output root> --plane plane_100_99.json
"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import argparse
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm

from dtfelib import lamina
from dtfelib.cli import new_parser, add_out_arg, add_list_arg

PANELS = ("density", "sheet", "streams")


def load_maps(prefix: Path, plane: Path, project: str = "plane") -> dict:
    """'lamina pointmaps plane --panels': 'density' (nv, nu) the central plane or the mean over the planes (--project
    slab), 'streams' the central plane's count; a plane made with --supersample K holds KxK sub-samples per pixel: the
    density is their mean (the pixel-area mean), the stream count, a whole number, their largest. Plus the plane's
    geometry and the maps' statistics ('@...')."""
    with tempfile.TemporaryDirectory(prefix="pointeval_panels_") as work:
        out = Path(work) / "maps.h5"
        try:
            lamina.run("pointmaps", "plane", prefix, "--plane", plane, "--project", project, "--panels",
                       "--fields", "density", "streams", "--derivative-smooth", "0", "-o", out, say=None)
        except RuntimeError as e:
            raise SystemExit(f"{e}; wrong --plane or --root?")
        return lamina.read_table(out)


def stream_cmap_norm(smax: int):
    """Discrete odd-count colormap: black for single-stream, magma steps above."""
    upper = max(5, min(int(smax) | 1, 25))            # odd cap, keeps the legend readable
    bounds = np.arange(0, upper + 2, 2)               # [0,2) = 1 stream, [2,4) = 3, ...
    steps = len(bounds) - 1
    colors = [(0, 0, 0, 1)] + [plt.get_cmap("magma")(x)
                               for x in np.linspace(0.35, 0.95, steps - 1)]
    return ListedColormap(colors), BoundaryNorm(bounds, steps), bounds


def main() -> None:
    p = new_parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", dest="prefix", required=True, type=Path,
                   help="output root passed to the binary (reads <root>.pts_den/.pts_streams)")
    p.add_argument("--plane", required=True, type=Path, help="sidecar JSON from 'lamina plane'")
    add_out_arg(p, help="image path (default <root>_pointeval_panels.png)", metavar="PNG")
    add_list_arg(p, "--panels", default=list(PANELS), metavar="PANEL",
                 help=f"space-separated, from {' '.join(PANELS)} (default all three)")
    p.add_argument("--project", choices=("plane", "slab"), default="plane",
                   help="density panels: 'plane' (default) = the central plane, a crisp "
                        "cross-section of the continuous field; 'slab' = average over all "
                        "sampled planes -- a smooth projection ONLY with many planes "
                        "(>= 16): a handful of planes GHOSTS, stamping every inclined "
                        "structure once per plane with the inter-plane offset")
    p.add_argument("--vmin", type=float, default=None,
                   help="density scale min, rho/rho_bar (default: 0.1th percentile -- adapts "
                        "to the snapshot's contrast, so z=20 and z=0 both render well)")
    p.add_argument("--vmax", type=float, default=None,
                   help="density scale max, rho/rho_bar (default: 99.99th percentile)")
    p.add_argument("--dpi", type=int, default=None,
                   help="output dpi (default: native, one image pixel per sample pixel)")
    p.add_argument("--image", action="store_true",
                   help="write pixel-exact PNGs instead of the annotated figure: one file "
                        "per panel, exactly nu x nv pixels (8192 -> true 8K), no axes or "
                        "colorbars -- for zooming, posters and compositing")
    args = p.parse_args()

    panels = list(args.panels)
    bad = set(panels) - set(PANELS)
    if bad or not panels:
        raise SystemExit(f"unknown panels {sorted(bad)}; choose from {PANELS}")

    t = load_maps(args.prefix, args.plane, args.project)
    proj = np.asarray(t["density"])
    s_mid = np.rint(np.asarray(t["streams"])).astype(np.int64)        # pointwise count on the central plane
    side = {k: t[f"@{k}"] for k in ("nu", "nv", "planes", "axis", "u_axis", "v_axis", "center", "thickness", "rho_bar_1e10")
            if f"@{k}" in t}
    if args.project == "slab" and 1 < side["planes"] < 16:
        print(f"WARNING: --project slab over only {side['planes']} planes ghosts inclined "
              f"structures (one copy per plane); regenerate with --planes 16+ or use --project plane")
    extent = [float(x) for x in t["extent"]]
    # percentile auto-stretch: the dynamic range grows by ~4 decades from z=20 (quasi-linear,
    # everything within [0.5, 5]) to z=0; fixed limits cannot serve both. Explicit flags win.
    vmin = args.vmin if args.vmin is not None else max(float(np.percentile(proj, 0.1)), 1e-4)
    vmax = args.vmax if args.vmax is not None else float(np.percentile(proj, 99.99))
    rho_bar = side.get("rho_bar_1e10")                   # 1e10 Msun/Mpc^3 (h-free), may be None

    print(f"density ({args.project}): min {t['@density_min']:.3e}  max {t['@density_max']:.3e}  mean {t['@density_mean']:.4f} (rho/rho_bar)")
    print(f"stretch: [{vmin:.3g}, {vmax:.3g}] rho/rho_bar"
          + (" (auto percentiles)" if args.vmin is None and args.vmax is None else ""))
    print(f"streams (central plane): max {t['@streams_max']:g}  multi-stream fraction {t['@multi_stream_fraction']:.4f}")

    if args.image:
        # pixel-exact export: colormap the raw sample grid directly (uint8 RGBA, one image
        # pixel per sample point), bypassing matplotlib's figure machinery entirely
        base = args.out or args.prefix.with_name(args.prefix.name + "_pointeval_panels.png")
        for name in panels:
            if name == "streams":
                cmap, norm, _ = stream_cmap_norm(s_mid.max())
                rgba = cmap(norm(s_mid), bytes=True)
            else:
                cmap = plt.get_cmap("gray" if name == "density" else "gray_r")
                rgba = cmap(LogNorm(vmin=vmin, vmax=vmax)(np.clip(proj, vmin, vmax)), bytes=True)
            out = base if (len(panels) == 1 and args.out) else \
                base.with_name(f"{base.stem}_{name}{base.suffix}")
            # flip: same origin='lower' as the figure. A COPY: matplotlib < 3.9 hands the reversed view to PIL,
            # which refuses a non-C-contiguous array (CI's numpy 1.26 set)
            plt.imsave(out, np.ascontiguousarray(rgba[::-1]))
            print(f"wrote {out}  ({side['nu']} x {side['nv']} px, pixel-exact, no decorations)")
        return

    width_in = 12.0
    panel_h = width_in * (side["nv"] / side["nu"])
    fig, axes = plt.subplots(len(panels), 1, figsize=(width_in, panel_h * len(panels)),
                             sharex=True, constrained_layout=True, squeeze=False)
    axes = axes.ravel()

    for ax, name in zip(axes, panels):
        if name == "density":
            if rho_bar is not None:                      # physical colorbar like the literature
                im = ax.imshow(proj * rho_bar * 1e10, origin="lower", extent=extent, cmap="gray",
                               norm=LogNorm(vmin=vmin * rho_bar * 1e10, vmax=vmax * rho_bar * 1e10),
                               interpolation="nearest", aspect="equal")
                label = r"$\rho_{\rm DM}\ [M_\odot\,{\rm Mpc}^{-3}]$"
            else:
                im = ax.imshow(proj, origin="lower", extent=extent, cmap="gray",
                               norm=LogNorm(vmin=vmin, vmax=vmax),
                               interpolation="nearest", aspect="equal")
                label = r"$\rho/\bar\rho$"
            fig.colorbar(im, ax=ax, pad=0.01, label=label)
        elif name == "sheet":
            im = ax.imshow(proj, origin="lower", extent=extent, cmap="gray_r",
                           norm=LogNorm(vmin=vmin, vmax=vmax),
                           interpolation="nearest", aspect="equal")
            fig.colorbar(im, ax=ax, pad=0.01, label=r"$\rho/\bar\rho$")
        else:
            cmap, norm, bounds = stream_cmap_norm(s_mid.max())
            im = ax.imshow(s_mid, origin="lower", extent=extent, cmap=cmap, norm=norm,
                           interpolation="nearest", aspect="equal")
            cb = fig.colorbar(im, ax=ax, pad=0.01, label=r"$N_{\rm streams}$",
                              ticks=bounds[:-1] + 1)
            cb.set_ticklabels([str(b + 1) for b in bounds[:-1]])
        ax.set_ylabel(f"${side['v_axis']}$ [Mpc]")
    axes[-1].set_xlabel(f"${side['u_axis']}$ [Mpc]")

    out = args.out or args.prefix.with_name(args.prefix.name + "_pointeval_panels.png")
    # native resolution: the drawn axes span ~all of width_in after constrained_layout;
    # dpi = nu/width gives >= one output pixel per sampled pixel (colorbars add margin)
    dpi = args.dpi or max(200, round(side["nu"] / width_in))
    fig.savefig(out, dpi=dpi)
    print(f"wrote {out}  ({dpi} dpi, {side['nu']} x {side['nv']} pixels per panel, "
          f"slab {side['axis']} = {side['center']:g} +/- {side['thickness'] / 2:g}, "
          f"{side['planes']} planes)")


if __name__ == "__main__":
    main()
