"""Slice-map plots of the standard-DTFE field family (density, velocity, divergence, shear)
across a snapshot series. The numbers are 'lamina slices'' table (the three middle slices of each field, the
density smoothed and in rho/rho_bar, the shear's magnitude; tests/py_lamina_slices_test.py); this script draws it."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path
import tempfile

import numpy as np

from dtfelib import lamina
from dtfelib.cli import make_parser, sim_dir, snapdir_path, add_ps_gradient_arg
from dtfelib import figures as style

style.apply()

OUTPUT_DIR = Path(config.LOCAL_FIGURES_ROOT) / "dtfe"   # not figures_path("dtfe"): ANALYSIS_DIRS maps that key to the legacy dtfe_analysis/

# historical TNG50 output series; snapshots without fields on disk are skipped
SNAPSHOTS = [99]

SLICE_PLANES_TO_PLOT = [0, 1, 2]

PROCESS_DENSITY = True
PROCESS_VELOCITY = True
PROCESS_DIVERGENCE = True
PROCESS_SHEAR = True

VELOCITY_QUIVER_STEP = 8
SLICE_PLANES = config.SLICE_PLANES


def plot_density(dens_slice, slice_dim, box_size, redshift=None, save_path=None, run="DTFE"):
    """dens_slice: the middle slice as stored (rho/rho_bar), drawn transposed."""
    dens_slice = np.asarray(dens_slice).T
    if not (dens_slice > 0).any():                  # as plot_PS_DTFE: the fixed range alone would draw a flat floor
        print(f"  density: no positive value in this slice, map skipped ({save_path})")
        return
    style.slice_map(dens_slice, box_size, slice_dim, 'density', save_path, redshift=redshift, run=run,
                    norm=style.norm_log_range(dens_slice, config.DENSITY_MAP_RANGE))      # the fixed range, else the slice's own


def plot_velocity(t, slice_dim, box_size, redshift=None, save_path=None, run="DTFE"):
    """The velocity slice as arrows, each the MEAN in-plane velocity of a block of cells drawn at the block's centre
    (lamina slices --quiver-step: every cell counts, density-weighted where the run deposited mass-weighted velocities),
    coloured by length, half the 95th percentile of the lengths per unit of the axes."""
    d = slice_dim
    U_q, V_q, mag = t[f"quiver_u_{d}"], t[f"quiver_v_{d}"], t[f"quiver_mag_{d}"]
    X_q, Y_q = np.meshgrid(t[f"quiver_x_{d}"], t[f"quiver_y_{d}"], indexing='xy')
    fig, ax = style.map_figure()
    arrows = ax.quiver(X_q, Y_q, U_q, V_q, mag, angles='xy', scale_units='xy', scale=t[f"@quiver_scale_{d}"], pivot='middle',
                       cmap=style.MAP_CMAPS.get('speed', 'viridis'), width=0.003)
    fig.colorbar(arrows, ax=ax, label=style.MAP_LABELS['speed'])
    style.slice_axes(ax, slice_dim, box_size)
    style.title(ax, "velocity in the slice", run, style.at_redshift(redshift))
    style.save_figure(fig, save_path)


def plot_divergence(div_slice, slice_dim, box_size, redshift=None, save_path=None, run="DTFE"):
    div_slice = np.asarray(div_slice).T
    style.slice_map(div_slice, box_size, slice_dim, 'divergence', save_path, redshift=redshift, run=run,
                    norm=style.norm_symmetric(div_slice))                   # centred on 0: white = no divergence


def plot_shear(shear_slice, slice_dim, box_size, redshift=None, save_path=None, run="DTFE"):
    """shear_slice: the shear's magnitude sqrt(sum_ij s_ij^2) in the middle slice (lamina slices: the traceless
    tensor's 5 stored components, s_zz = -(s_xx + s_yy))."""
    shear_slice = np.asarray(shear_slice).T
    norm = style.norm_log_range(shear_slice)                                # the slice's own positive range
    if norm is None:                                                        # an empty slice crashed on the min of nothing
        print(f"  shear: no positive value in this slice, map skipped ({save_path})")
        return
    style.slice_map(shear_slice, box_size, slice_dim, 'shear', save_path, redshift=redshift, run=run, norm=norm)


def wanted_fields():
    """The fields the PROCESS_* switches ask for, in drawing order."""
    return [name for name, on in (("density", PROCESS_DENSITY), ("velocity", PROCESS_VELOCITY),
                                  ("divergence", PROCESS_DIVERGENCE), ("shear", PROCESS_SHEAR)) if on]


def slices_table(snap_dir, args):
    """'lamina slices' for the snapshot's grids, with this script's settings: the density smoothed by --smooth cells;
    under --estimator ps the divergence and the shear of the MEAN flow by default, the quantities a standard-DTFE
    map shows (a face-gradient run's own grids, else derived from the PS velocity grid; '--ps-gradient stored': the
    binary's PS grids as they are); standard DTFE reads its grids; the arrows' block means. The table, read into
    memory."""
    with tempfile.TemporaryDirectory(prefix="plot_dtfe_") as work:
        out = Path(work) / "slices.h5"
        lamina.run("slices", snap_dir, "-o", out, "--estimator", args.method,
                   *(["--prefix", str(args.prefix).rstrip(".")] if args.prefix else []),
                   *(["--raw"] if args.raw else []), "--ps-gradient", args.ps_gradient,
                   "--smooth", repr(float(args.smooth)), "--fields", *wanted_fields(),
                   "--quiver-step", str(VELOCITY_QUIVER_STEP), say=None)
        return lamina.read_table(out)


def process_snapshot(args, snap):
    snap_dir = snapdir_path(args.sim, snap, args.data_root)   # flat or per-family layout

    try:
        t = slices_table(snap_dir, args)
    except Exception as e:
        print(f"  skipping snapshot {snap:03d} (no {args.method} fields: {e})")
        return False

    redshift = t["@redshift"]
    box_size = t["@box_mpc"]
    print(f"\nProcessing snapshot {snap:03d} (z={redshift:.2f})")

    fields = list(t["@fields"])
    if not fields:
        print(f"  skipping snapshot {snap:03d} (no {t['@method']} fields)")
        return False
    if "velocity" in fields:                      # the quiver's block means: as the deposit weighted the cells
        print(f"  velocity arrows: {t['@velocity_weighting']}-weighted block means of {VELOCITY_QUIVER_STEP}^2 cells "
              f"({t['@velocity_weighting_why']})")

    run = "PS-DTFE" if t["@method"] == "ps" else "DTFE"
    output_base = OUTPUT_DIR / f"snapshot_{snap:03d}_z{redshift:.2f}"

    for slice_dim in SLICE_PLANES_TO_PLOT:
        plane_name = SLICE_PLANES[slice_dim]['name']
        plane_dir = output_base / plane_name

        print(f"  Creating {plane_name} visualizations...")

        try:
            if 'density' in fields:
                save_path = plane_dir / f"density_{plane_name}_z{redshift:.2f}.png"
                plot_density(t[f"density_{slice_dim}"], slice_dim, box_size, redshift, save_path, run)

            if 'velocity' in fields:
                save_path = plane_dir / f"velocity_{plane_name}_z{redshift:.2f}.png"
                plot_velocity(t, slice_dim, box_size, redshift, save_path, run)

            if 'divergence' in fields:
                save_path = plane_dir / f"divergence_{plane_name}_z{redshift:.2f}.png"
                plot_divergence(t[f"divergence_{slice_dim}"], slice_dim, box_size, redshift, save_path, run)

            if 'shear' in fields:
                save_path = plane_dir / f"shear_{plane_name}_z{redshift:.2f}.png"
                plot_shear(t[f"shear_{slice_dim}"], slice_dim, box_size, redshift, save_path, run)

        except Exception as e:
            print(f"  Error: Failed to create plots for {plane_name}: {e}")
            continue

    return True

def main():
    parser = make_parser("Slice-map plots of the standard-DTFE fields "
                         "(density, velocity, divergence, shear) across a snapshot series.")
    parser.set_defaults(method="dtfe", snap=None)
    parser.add_argument("--snaps", type=int, nargs="+", default=None,
                        help="snapshot numbers to process (default: --snap if given, "
                             f"else the full series {SNAPSHOTS})")
    add_ps_gradient_arg(parser)
    args = parser.parse_args()

    if args.snaps is not None:
        snapshots = args.snaps
    elif args.snap is not None:
        snapshots = [args.snap]
    else:
        snapshots = SNAPSHOTS

    fields_to_process = wanted_fields()

    print("Starting DTFE field visualization")
    print(f"Data directory: {sim_dir(args.sim, args.data_root)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Processing {len(snapshots)} snapshots (method={args.method})")
    print(f"Fields: {', '.join(fields_to_process)}")

    success_count = 0
    failed = []

    for snap in snapshots:
        if process_snapshot(args, snap):
            success_count += 1
        else:
            failed.append(snap)

    print(f"\nCompleted: {success_count}/{len(snapshots)} snapshots processed")

    if failed:
        print(f"Failed snapshots: {', '.join(f'{s:03d}' for s in failed)}")

    plots_per_snapshot = len(SLICE_PLANES_TO_PLOT) * len(fields_to_process)
    total_plots = success_count * plots_per_snapshot
    print(f"Total plots created: {total_plots}")
    print(f"Output saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
