"""Render POINT-EVALUATED field maps ('--sample-points') for many snapshots at once.

    python3 plot/plot_pointeval.py --sims all               # every sim, every snapshot
    python3 plot/plot_pointeval.py --sims TNG300-3-Dark --snaps 0 4 17 33 --maps density velDiv --force
    python3 plot/plot_pointeval.py --sims all --estimator dtfe   # the standard-DTFE slice (output.pts_*)
"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from dtfelib import config
from dtfelib import figures as style
from dtfelib import pointeval
from dtfelib.cli import NoDataRoot, find_sims, require_data_root, sim_dir, snapdir_path, snapshot_ladder
from dtfelib.cli import new_parser, add_list_arg, add_estimator_arg


style.apply()


def discover_sims(data_root: Path):
    return find_sims(data_root, "snapdir_*/combined_*.hdf5")   # flat or per-family layout


def discover_snaps(sim: str, data_root=None):
    """The snapshots of 'sim' whose snapdir holds a merged combined_*.hdf5, ascending."""
    return snapshot_ladder(sim, data_root, require="combined_*.hdf5")


def main() -> int:
    p = new_parser(description="Hi-res slice maps of many snapshots.")
    p.add_argument("--data-root", type=Path, default=None,
                   help="the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
    add_list_arg(p, "--sims", required=True, metavar="SIM",
                 help="the simulations, or 'all'")
    add_list_arg(p, "--snaps", kind=int, default=None, metavar="N",
                 help="the snapshots (default: all)")
    add_list_arg(p, "--maps", dest="fields", default=None, metavar="MAP",
                 help=f"the maps, from {' '.join(pointeval.STYLES)} (default: all)")
    add_estimator_arg(p, help="whose slice: PS-DTFE, standard DTFE, or auto: what there is")
    p.add_argument("--prefix", default=None,
                   help="another output prefix, such as ps_mw")
    p.add_argument("--plane", type=Path, default=None,
                   help="the slice's .json file; needed when several slices have as many pixels")
    p.add_argument("--figures-root", type=Path, default=Path(config.LOCAL_FIGURES_ROOT),
                   help="the figures folder")
    p.add_argument("--force", action="store_true",
                   help="redraw maps that are up to date")
    p.add_argument("--project", choices=("plane", "slab"), default="plane",
                   help="the central plane (default), or the mean over the slab")
    p.add_argument("--smooth-px", dest="smooth", type=float, default=0.0, metavar="SIGMA",
                   help="Gaussian smoothing of every map, in pixels (default 0)")
    p.add_argument("--smooth-derivatives-px", dest="smooth_derivatives", type=float,
                   default=pointeval.DERIVATIVE_SMOOTH, metavar="SIGMA",
                   help=f"a second map of each gradient field, smoothed by this many pixels (default {pointeval.DERIVATIVE_SMOOTH:g}; 0: none)")
    p.add_argument("--fixed-range", action="store_true",
                   help="the density scale of the grid maps, instead of the slice's own")
    args = p.parse_args()
    try:
        args.data_root = require_data_root(args.data_root)
    except NoDataRoot as e:
        p.error(str(e))

    bad = set(args.fields or ()) - set(pointeval.STYLES)
    if bad:
        sys.exit(f"unknown maps: {', '.join(sorted(bad))}; there are {', '.join(pointeval.STYLES)}")
    fields = list(args.fields or ()) or None
    sims = discover_sims(args.data_root) if args.sims == ["all"] else list(args.sims)
    want = set(args.snaps or ()) or None

    total, failed, skipped = 0, 0, 0
    for sim in sims:
        simdir = sim_dir(sim, args.data_root)
        if not simdir.is_dir():
            print(f"{sim}: not found under {args.data_root}")
            failed += 1
            continue
        snaps = [n for n in discover_snaps(sim, args.data_root) if want is None or n in want]
        if not snaps:
            print(f"{sim}: no such snapshots")
            continue
        print(f"\n{sim}")
        for n in snaps:
            snapdir = snapdir_path(sim, n, args.data_root)
            # 'auto' follows the SLICE on disk, PS-DTFE first (the grids' auto-detection would never find a
            # standard-DTFE slice beside PS-DTFE grids)
            method = args.method
            if method == "auto":
                method = next((m for m, pre in (("ps", "ps_output"), ("dtfe", "output"))
                               if (snapdir / f"{(args.prefix or pre).rstrip('.')}.pts_den").is_file()), "ps")
            prefix = args.prefix or {"ps": "ps_output.", "dtfe": "output."}[method]
            fs = pointeval.Output(snapdir, method, prefix if prefix.endswith(".") else prefix + ".")
            out_dir = args.figures_root / "fields" / sim / f"snap{n:03d}"
            print(f" snapshot {n:03d}")
            try:
                written, up_to_date = pointeval.render_fields(fs, out_dir, fields=fields,
                                                          force=args.force,
                                                          fixed_range=args.fixed_range,
                                                          project=args.project,
                                                          smooth=args.smooth,
                                                          plane=args.plane,
                                                          smooth_derivatives=args.smooth_derivatives)
            except Exception as e:                      # one bad snapshot must not kill the batch
                print(f"  failed: {type(e).__name__}: {e}")
                failed += 1
                continue
            if up_to_date < 0:
                print("  no hi-res slice, left out")
                skipped += 1
            elif not written:
                print("  up to date")
            total += len(written)

    print(f"\n{total} figure(s) written" + (f", {skipped} snapshot(s) left out" if skipped else "")
          + (f", {failed} failed" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
