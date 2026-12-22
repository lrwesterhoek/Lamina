"""Slice-map plots of every raw field the DTFE / PS-DTFE binaries export. Method-, snapshot-
and simulation-agnostic. The grid maps draw a 'lamina slices' table: every component smoothed over the whole cube,
the magnitudes, the middle slices and the cube's statistics (streams, dispersion, |v|) come from
lamina; this script only lays them out (colour ranges are the display's own)."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path

import tempfile

import numpy as np

from dtfelib.cli import NoDataRoot, make_parser, require_data_root, snapdir
from dtfelib import pointeval
from dtfelib import figures as style
from dtfelib import lamina

# which field families to plot (PS-only ones are skipped automatically under --estimator dtfe)
PROCESS_DENSITY = True
PROCESS_STREAMS = True
PROCESS_DISPERSION = True   # velocity dispersion trace + tensor magnitude
PROCESS_VELOCITY = True     # velocity magnitude |v|

SLICE_PLANES_TO_PLOT = [0, 1, 2]
PROCESS_POINTEVAL = True    # point-evaluated ('--sample-points') maps, when present

SLICE_PLANES = config.SLICE_PLANES
FIGURE_ROOT = Path(config.LOCAL_FIGURES_ROOT)

style.apply()

# lamina slices' field names in the order the maps are drawn
GRID_FIELDS = (["density"] if PROCESS_DENSITY else []) + (["streams"] if PROCESS_STREAMS else []) + \
    (["dispersion", "dispersion_tensor"] if PROCESS_DISPERSION else []) + (["velmag"] if PROCESS_VELOCITY else [])


def slices_table(snap_dir, method, prefix, raw, smooth):
    """'lamina slices' of a snapshot's grids: GRID_FIELDS smoothed at 'smooth' cells (whole cubes, each component
    before a magnitude), the density's cube statistics. The table, read into memory."""
    with tempfile.TemporaryDirectory(prefix="plot_ps_dtfe_") as work:
        out = Path(work) / "slices.h5"
        lamina.run("slices", snap_dir, "-o", out, "--estimator", method,
                   *(["--prefix", str(prefix).rstrip(".")] if prefix else []),
                   *(["--raw"] if raw else []), "--smooth", repr(float(smooth)), "--stats",
                   "--fields", *GRID_FIELDS, say=None)
        return lamina.read_table(out)


def plot_density(dens_slice, slice_dim, box_size, redshift=None, save_path=None, run="PS-DTFE"):
    dens_slice = np.asarray(dens_slice).T
    if not (dens_slice > 0).any():
        print(f"    Warning: No positive density values in slice (dim={slice_dim})")
        return
    style.slice_map(dens_slice, box_size, slice_dim, 'density', save_path, redshift=redshift, run=run,
                    norm=style.norm_log_range(dens_slice, config.DENSITY_MAP_RANGE))      # the fixed range, else the slice's own


def plot_streams(stream_slice, slice_dim, box_size, redshift=None, save_path=None, run="PS-DTFE"):
    """The stream-count slice. '.streams' is a float multiplicity, not an integer count (see dtfelib.STREAM_TOL): every
    comparison carries a tolerance (figures.norm_streams), truncating with int() would read a 0.99999 cell as empty."""
    stream_slice = np.asarray(stream_slice).T
    norm = style.norm_streams(stream_slice)
    if norm is None:
        print(f"    Warning: No streams in slice (dim={slice_dim})")
        return
    style.slice_map(stream_slice, box_size, slice_dim, 'streams', save_path, redshift=redshift, run=run, norm=norm)


def plot_scalar_log(fslice, slice_dim, box_size, field, redshift=None, save_path=None, run="PS-DTFE"):
    """Log-scale slice plot for positive scalar fields (dispersion trace, tensor magnitude, |v|)."""
    fslice = np.asarray(fslice).T
    positive = fslice[fslice > 0]
    if positive.size == 0:
        print(f"    Warning: no positive values in slice (dim={slice_dim})")
        return
    norm = style.norm_log_range(fslice, (float(np.percentile(positive, 1)), float(fslice.max())))
    style.slice_map(fslice, box_size, slice_dim, field, save_path, redshift=redshift, run=run, norm=norm)


# ---------------------------------------------------------------- point-evaluated maps
# The '--sample-points' maps live in dtfelib.pointeval (shared with plot_pointeval.py,
# which renders them for every snapshot of every simulation).

def main():
    parser = make_parser("Slice-map plots of all DTFE/PS-DTFE raw fields.")
    parser.add_argument("--pointeval-only", action="store_true",
                        help="render only the point-evaluated ('--sample-points') maps, skipping every grid load")
    args = parser.parse_args()
    try:
        args.data_root = require_data_root(args.data_root)
    except NoDataRoot as e:
        parser.error(str(e))
    snap_dir = snapdir(args)
    out_base = FIGURE_ROOT / "fields" / args.sim / f"snap{args.snap:03d}"
    t = None
    if args.pointeval_only:                         # no grid read: the point-evaluated slice decides the method
        method = args.method if args.method != "auto" else "ps"
    else:
        t = slices_table(snap_dir, args.method, args.prefix, args.raw, args.smooth)
        method = t["@method"]
    label = "PS-DTFE" if method == "ps" else "DTFE"
    print(f"{snap_dir.name}: {label}" + (f", z={t['@redshift']:.2f}, box={t['@box_mpc']:.2f} Mpc" if t is not None else ""))
    print(f"plot smoothing: {args.smooth} cells | figures -> {out_base}")

    if PROCESS_POINTEVAL and method == "ps":
        prefix = args.prefix or "ps_output"
        pointeval.render_fields(pointeval.Output(snap_dir, "ps", prefix.rstrip(".") + "."), out_base, label=label)
    if args.pointeval_only:
        return
    z, box = t["@redshift"], t["@box_mpc"]

    fields = set(t["@fields"])
    if 'density' in fields:
        print(f"  density [rho/rho_bar]: min={t['@density_min']:.4e} max={t['@density_max']:.4e} "
              f"mean={t['@density_mean']:.4e}")
    if 'streams' in fields:
        print(f"  streams: max={t['@streams_max']:.2f} mean={t['@streams_mean']:.2f} "
              f"multi-stream={t['@streams_multi_percent']:.2f}%")
    if 'velmag' in fields:
        print(f"  |v|: mean={t['@velMag_mean']:.4g} km/s")
    if not fields:
        print("No fields found for this method/snapshot. Nothing to plot.")
        return

    for slice_dim in SLICE_PLANES_TO_PLOT:
        plane = SLICE_PLANES[slice_dim]['name']
        plane_dir = out_base / plane
        print(f"  {plane} ...")

        def path(stub):
            return plane_dir / f"{method}_{stub}_{plane}_z{z:.2f}.png"

        def sl(stem):
            return t[f"{stem}_{slice_dim}"]

        if 'density' in fields:
            plot_density(sl('density'), slice_dim, box, z, path('density'), label)
        if 'streams' in fields:
            plot_streams(sl('streams'), slice_dim, box, z, path('streams'), label)
            print(f"    streams in the slice: max={t[f'@streams_slice_max_{slice_dim}']:.2f}, "
                  f"multi-stream={t[f'@streams_slice_multi_percent_{slice_dim}']:.1f}%")
        if 'dispersion' in fields:
            plot_scalar_log(sl('velDisp'), slice_dim, box, 'dispersion', z, path('velDisp'), label)
        if 'dispersion_tensor' in fields:
            plot_scalar_log(sl('velDispMag'), slice_dim, box, 'dispersion_tensor', z, path('velDispTensor'), label)
        if 'velmag' in fields:
            plot_scalar_log(sl('velMag'), slice_dim, box, 'speed', z, path('velMag'), label)

    print(f"Done -> {out_base}")


if __name__ == "__main__":
    main()
