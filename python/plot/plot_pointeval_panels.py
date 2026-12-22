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

from dtfelib import figures as style
from dtfelib import lamina
from dtfelib.cli import new_parser, add_out_arg, add_list_arg
from dtfelib.pointeval import native_dpi

PANELS = ("density", "sheet", "streams")      # sheet: the density dark on white, for --image alone

style.apply()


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
    """One colour per odd count: black for one stream, steps of the magma map above."""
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
    add_out_arg(p, help="image path; each panel is a file of its own, <image>_<panel>.png (default <root>_pointeval_panels.png)", metavar="PNG")
    add_list_arg(p, "--panels", default=None, metavar="PANEL",
                 help=f"space-separated, from {' '.join(PANELS)}; 'sheet', the density dark on white, only with --image "
                      "(default: all there are)")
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

    known = PANELS if args.image else tuple(n for n in PANELS if n != "sheet")
    panels = list(args.panels or known)
    bad = set(panels) - set(known)
    if bad:
        raise SystemExit(f"unknown panels {sorted(bad)}; choose from {known}")

    t = load_maps(args.prefix, args.plane, args.project)
    proj = np.asarray(t["density"])
    s_mid = np.rint(np.asarray(t["streams"])).astype(np.int64)        # pointwise count on the central plane
    side = {k: t[f"@{k}"] for k in ("nu", "nv", "planes", "axis", "u_axis", "v_axis", "center", "thickness")}
    if args.project == "slab" and 1 < side["planes"] < 16:
        print(f"WARNING: --project slab over only {side['planes']} planes ghosts inclined "
              f"structures (one copy per plane); regenerate with --planes 16+ or use --project plane")
    extent = [float(x) for x in t["extent"]]
    # percentile auto-stretch: the dynamic range grows by ~4 decades from z=20 (quasi-linear,
    # everything within [0.5, 5]) to z=0; fixed limits cannot serve both. Explicit flags win.
    vmin = args.vmin if args.vmin is not None else max(float(np.percentile(proj, 0.1)), 1e-4)
    vmax = args.vmax if args.vmax is not None else float(np.percentile(proj, 99.99))

    print(f"density ({args.project}): min {t['@density_min']:.3e}  max {t['@density_max']:.3e}  mean {t['@density_mean']:.4f} (rho/rho_bar)")
    print(f"stretch: [{vmin:.3g}, {vmax:.3g}] rho/rho_bar"
          + (" (auto percentiles)" if args.vmin is None and args.vmax is None else ""))
    print(f"streams (central plane): max {t['@streams_max']:g}  multi-stream fraction {t['@multi_stream_fraction']:.4f}")

    base = args.out or args.prefix.with_name(args.prefix.name + "_pointeval_panels.png")
    where = f"{side['axis']} = {side['center']:g} Mpc" + (f", {side['thickness']:g} Mpc thick" if args.project == "slab" else "")
    if args.image:
        # pixel-exact export: colormap the raw sample grid directly (uint8 RGBA, one image
        # pixel per sample point), bypassing matplotlib's figure machinery entirely
        for name in panels:
            if name == "streams":
                cmap, norm, _ = stream_cmap_norm(s_mid.max())
                rgba = cmap(norm(s_mid), bytes=True)
            else:
                cmap = plt.get_cmap("magma" if name == "density" else "gray_r")
                rgba = cmap(LogNorm(vmin=vmin, vmax=vmax)(np.clip(proj, vmin, vmax)), bytes=True)
            out = base if (len(panels) == 1 and args.out) else \
                base.with_name(f"{base.stem}_{name}{base.suffix}")
            # flip: same origin='lower' as the figure. A COPY: matplotlib < 3.9 hands the reversed view to PIL,
            # which refuses a non-C-contiguous array (CI's numpy 1.26 set)
            plt.imsave(out, np.ascontiguousarray(rgba[::-1]))
            print(f"wrote {out}  ({side['nu']} x {side['nv']} px, pixel-exact, no decorations)")
        return

    for name in panels:
        fig, ax = style.map_figure((extent[3] - extent[2]) / (extent[1] - extent[0]))
        if name == "density":
            style.field_image(ax, proj, extent, "density", LogNorm(vmin, vmax), interpolation="nearest")
        else:
            cmap, norm, bounds = stream_cmap_norm(s_mid.max())
            im = ax.imshow(s_mid, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
            fig.colorbar(im, ax=ax, label=style.MAP_LABELS["streams"], ticks=bounds[:-1] + 1).set_ticklabels(
                [str(b + 1) for b in bounds[:-1]])
        ax.set(xlabel=f"{side['u_axis']} [Mpc]", ylabel=f"{side['v_axis']} [Mpc]")
        style.title(ax, style.MAP_LABELS[name], where)
        out = base.with_name(f"{base.stem}_{name}{base.suffix}")
        dpi = args.dpi or native_dpi(ax, side["nu"])
        style.save_figure(fig, out, dpi)
        print(f"wrote {out}  ({dpi} dpi, {side['nu']} x {side['nv']} pixels, slab {side['axis']} = {side['center']:g} "
              f"+/- {side['thickness'] / 2:g}, {side['planes']} planes)")


if __name__ == "__main__":
    main()
