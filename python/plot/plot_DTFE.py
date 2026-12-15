"""Slice-map plots of the standard-DTFE field family (density, velocity, divergence, shear)
across a snapshot series. The numbers are 'lamina slices'' table (the three middle slices of each field, the
density smoothed and in rho/rho_bar, the shear's magnitude; tests/py_lamina_slices_test.py); this script draws it."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path
import tempfile

import numpy as np
import matplotlib.pyplot as plt

from dtfelib import FieldSet, lamina
from dtfelib.cli import make_parser, sim_dir, snapdir_path, add_ps_gradient_arg
from dtfelib import figures as style
from dtfelib.fields import block_mean_slice

style.apply()                                   # the house style (serif, SHOW_TITLES, DPI)

OUTPUT_DIR = Path(config.LOCAL_FIGURES_ROOT) / "dtfe"   # not figures_path("dtfe"): ANALYSIS_DIRS maps that key to the legacy dtfe_analysis/

# historical TNG50 output series; snapshots without fields on disk are skipped
SNAPSHOTS = [99]

SLICE_PLANES_TO_PLOT = [0, 1, 2]

PROCESS_DENSITY = True
PROCESS_VELOCITY = True
PROCESS_DIVERGENCE = True
PROCESS_SHEAR = True

VELOCITY_QUIVER_STEP = 8
SLICE_PLANES = config.SLICE_PLANES              # (the maps' axis labels, DPI and units are config's: one copy)


_title = style.z_title                          # 'text (z=..)': the map titles (SHOW_TITLES)

# the velocity components in each slice's plane (extract_velocity_slice's): x = 0, y = 1, z = 2
_IN_PLANE = {0: (1, 2), 1: (0, 2), 2: (0, 1)}


def plot_density(dens_slice, slice_dim, box_size, redshift=None, save_path=None):
    """dens_slice: the middle slice as stored (rho/rho_bar), drawn transposed."""
    dens_slice = np.asarray(dens_slice).T
    if not (dens_slice > 0).any():                  # as plot_PS_DTFE: the fixed range alone would draw a flat floor
        print(f"  density: no positive value in this slice, map skipped ({save_path})")
        return
    norm = style.norm_log_range(dens_slice, config.DENSITY_MAP_RANGE)      # the fixed range, else the slice's own
    style.slice_map(dens_slice, box_size, slice_dim, cmap=style.MAP_CMAPS['density'], norm=norm, floor=True,
                    label=style.MAP_LABELS['density'], title=_title("DTFE Density", redshift), path=save_path)

def plot_velocity(vel_slice, slice_dim, box_size, quiver_step,
                  redshift=None, save_path=None, weight_slice=None):
    """The velocity slice (n, n, 3) as arrows, each the MEAN in-plane velocity of a quiver_step x quiver_step block
    of cells drawn at the block's centre (every cell counts, not every quiver_step-th one). weight_slice: the block
    means are density-weighted (an older PS run's mass-weighted velocity grid: FieldSet.velocity_weighting)."""
    a, b = _IN_PLANE[slice_dim]
    vel_slice = np.asarray(vel_slice)
    U, V = vel_slice[..., a].T, vel_slice[..., b].T
    W = None if weight_slice is None else np.asarray(weight_slice).T

    ny, nx = U.shape
    pixel_size = box_size / nx
    U_q, yc, xc = block_mean_slice(U, quiver_step, W)
    V_q, _, _ = block_mean_slice(V, quiver_step, W)
    X_q, Y_q = np.meshgrid(xc * pixel_size, yc * pixel_size, indexing='xy')

    mag = np.sqrt(U_q**2 + V_q**2)
    scale = np.percentile(mag, 95) * 0.5

    fig, ax = plt.subplots(figsize=(8, 7))
    Q = ax.quiver(
        X_q, Y_q, U_q, V_q, mag,
        angles='xy', scale_units='xy', scale=scale,
        pivot='middle', cmap=style.MAP_CMAPS['velocity'], alpha=0.8, width=0.003
    )
    style.slice_axes(ax, slice_dim, box_size)
    style.set_title(ax, _title("DTFE Velocity", redshift))
    cbar = fig.colorbar(Q, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"velocity [{config.VELOCITY_UNITS}]")
    fig.tight_layout()
    if save_path:
        style.save_figure(fig, save_path, bbox_inches='tight')
    plt.close(fig)

def plot_divergence(div_slice, slice_dim, box_size, redshift=None, save_path=None):
    div_slice = np.asarray(div_slice).T
    style.slice_map(div_slice, box_size, slice_dim, cmap=style.MAP_CMAPS['divergence'],
                    norm=style.norm_symmetric(div_slice),                   # centred on 0: white = no divergence
                    label=style.MAP_LABELS['divergence'], title=_title("DTFE Velocity Divergence", redshift), path=save_path)

def plot_shear(shear_slice, slice_dim, box_size, redshift=None, save_path=None):
    """shear_slice: the shear's magnitude sqrt(sum_ij s_ij^2) in the middle slice (lamina slices: the traceless
    tensor's 5 stored components, s_zz = -(s_xx + s_yy))."""
    shear_slice = np.asarray(shear_slice).T
    norm = style.norm_log_range(shear_slice)                                # the slice's own positive range
    if norm is None:                                                        # an empty slice crashed on the min of nothing
        print(f"  shear: no positive value in this slice, map skipped ({save_path})")
        return
    style.slice_map(shear_slice, box_size, slice_dim, cmap=style.MAP_CMAPS['shear'], norm=norm,
                    label=style.MAP_LABELS['shear'], title=_title("DTFE Velocity Shear", redshift), path=save_path)


def wanted_fields():
    """The fields the PROCESS_* switches ask for, in drawing order."""
    return [name for name, on in (("density", PROCESS_DENSITY), ("velocity", PROCESS_VELOCITY),
                                  ("divergence", PROCESS_DIVERGENCE), ("shear", PROCESS_SHEAR)) if on]


def slices_table(fs, args):
    """'lamina slices' for the grids fs names, with this script's settings: the density smoothed by --smooth cells;
    under --estimator ps the divergence and the shear of the MEAN flow by default, the quantities a standard-DTFE
    map shows (a face-gradient run's own grids, else derived from the PS velocity grid; '--ps-gradient stored': the
    binary's PS grids as they are); standard DTFE reads its grids. The table, read into memory."""
    with tempfile.TemporaryDirectory(prefix="plot_dtfe_") as work:
        out = Path(work) / "slices.h5"
        lamina.run("slices", fs.snapdir, "-o", out, "--estimator", fs.method, "--prefix", fs.prefix.rstrip("."),
                   *([] if fs.averaged else ["--raw"]), "--ps-gradient", args.ps_gradient,
                   "--smooth", repr(float(args.smooth)), "--fields", *wanted_fields(), say=None)
        return lamina.read_table(out)


def process_snapshot(args, snap):
    snap_dir = snapdir_path(args.sim, snap, args.data_root)   # flat or per-family layout

    try:
        fs = FieldSet(snap_dir, method=args.method, averaged=not args.raw, prefix=args.prefix)
    except FileNotFoundError:
        print(f"  skipping snapshot {snap:03d} (no {args.method} fields)")
        return False

    redshift = fs.meta.redshift
    box_size = fs.meta.box_mpc
    print(f"\nProcessing snapshot {snap:03d} (z={redshift:.2f})")

    try:
        t = slices_table(fs, args)
    except Exception as e:
        print(f"  Error: Failed to load data for snapshot {snap:03d}: {e}")
        return False

    fields = list(t["@fields"])
    if not fields:
        print(f"  skipping snapshot {snap:03d} (no {fs.method} fields)")
        return False
    if "velocity" in fields:                      # the quiver's block means: as the deposit weighted the cells
        print(f"  velocity arrows: {t['@velocity_weighting']}-weighted block means of {VELOCITY_QUIVER_STEP}^2 cells "
              f"({t['@velocity_weighting_why']})")

    output_base = OUTPUT_DIR / f"snapshot_{snap:03d}_z{redshift:.2f}"

    for slice_dim in SLICE_PLANES_TO_PLOT:
        plane_name = SLICE_PLANES[slice_dim]['name']
        plane_dir = output_base / plane_name

        print(f"  Creating {plane_name} visualizations...")

        try:
            if 'density' in fields:
                save_path = plane_dir / f"density_{plane_name}_z{redshift:.2f}.png"
                plot_density(t[f"density_{slice_dim}"], slice_dim, box_size, redshift, save_path)

            if 'velocity' in fields:
                save_path = plane_dir / f"velocity_{plane_name}_z{redshift:.2f}.png"
                plot_velocity(t[f"velocity_{slice_dim}"], slice_dim, box_size,
                              VELOCITY_QUIVER_STEP, redshift, save_path, t.get(f"weight_{slice_dim}"))

            if 'divergence' in fields:
                save_path = plane_dir / f"divergence_{plane_name}_z{redshift:.2f}.png"
                plot_divergence(t[f"divergence_{slice_dim}"], slice_dim, box_size, redshift, save_path)

            if 'shear' in fields:
                save_path = plane_dir / f"shear_{plane_name}_z{redshift:.2f}.png"
                plot_shear(t[f"shear_{slice_dim}"], slice_dim, box_size, redshift, save_path)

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
