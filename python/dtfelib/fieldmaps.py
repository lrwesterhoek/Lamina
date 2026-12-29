"""The grid maps: the middle slice of an output's fields across each axis, one figure a field and a plane, in
<figures>/<simulation>/<grids>/slices/snapshot_NNN_zZ/<plane>. The numbers are 'lamina slices'' table (the smoothing over
the whole cube, the magnitudes, the arrows' block means and the cube's statistics); this module draws them, for
plot_PS_DTFE.py and plot_DTFE.py. A map that is up to date (drawn.py) is left as it is."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from . import config, drawn, lamina, names
from . import figures as style
from .cli import no_grids, no_such_grid, snapdir_path

#: the maps by name: the field of 'lamina slices', and whether --smooth / --smooth-mpc applies to it
MAPS = {
    "density":           ("density", True),
    "streams":           ("streams", True),
    "velocity":          ("velocity", False),           # as arrows
    "speed":             ("velmag", True),
    "divergence":        ("divergence", False),
    "shear":             ("shear", False),
    "dispersion":        ("dispersion", True),
    "dispersion_tensor": ("dispersion_tensor", True),
}
PLANES = (0, 1, 2)
ARROWS = 64                     # the velocity's arrows a side, about, and as Explore draws them (src/app/vector_arrows.h):
ARROW_LENGTH, ARROW_SHAFT = 3.2, 0.19       # in blocks: the arrow at the upper end of the colours, none longer; a shaft's width

_HERE = Path(__file__).resolve().parent
_CODE = [_HERE / f for f in ("fieldmaps.py", "figures.py", "config.py", "names.py")] + [_HERE.parents[1] / "src" / "analysis" / "tools" / "tool_slices.cc"]


# ---------------------------------------------------------------- the figures (a slice as stored, drawn transposed)
# each says whether it drew one: a slice with nothing above 0 has none
def plot_density(dens_slice, slice_dim, box_size, redshift=None, save_path=None, run=""):
    """dens_slice: rho/rho_bar."""
    dens_slice = np.asarray(dens_slice).T
    if not (dens_slice > 0).any():                  # the fixed range alone would draw a flat floor
        print("    density: nothing above 0 here, no map")
        return False
    style.slice_map(dens_slice, box_size, slice_dim, 'density', save_path, redshift=redshift, run=run,
                    norm=style.norm_log_range(dens_slice, config.DENSITY_MAP_RANGE))      # the fixed range, else the slice's own
    return True


def plot_streams(stream_slice, slice_dim, box_size, redshift=None, save_path=None, run=""):
    """'.streams' is a float multiplicity, not an integer count (see dtfelib.STREAM_TOL): every comparison carries a
    tolerance (figures.norm_streams), truncating with int() would read a 0.99999 cell as empty."""
    stream_slice = np.asarray(stream_slice).T
    norm = style.norm_streams(stream_slice)
    if norm is None:
        print("    stream count: nothing above 0 here, no map")
        return False
    style.slice_map(stream_slice, box_size, slice_dim, 'streams', save_path, redshift=redshift, run=run, norm=norm)
    return True


def plot_scalar_log(fslice, slice_dim, box_size, field, redshift=None, save_path=None, run=""):
    """A positive field (dispersion trace, tensor magnitude, |v|) on a log scale."""
    fslice = np.asarray(fslice).T
    positive = fslice[fslice > 0]
    if positive.size == 0:
        print(f"    {field}: nothing above 0 here, no map")
        return False
    norm = style.norm_log_range(fslice, (float(np.percentile(positive, 1)), float(fslice.max())))
    style.slice_map(fslice, box_size, slice_dim, field, save_path, redshift=redshift, run=run, norm=norm)
    return True


def arrow_step(n: int) -> int:
    """The cells an arrow stands for along each axis of a grid of n^3."""
    return max(1, round(n / ARROWS))


def plot_velocity(t, slice_dim, box_size, redshift=None, save_path=None, run=""):
    """The velocity slice as arrows, each the MEAN in-plane velocity of a block of cells drawn at the block's centre
    (lamina slices --quiver-step: every cell counts, density-weighted where the run deposited mass-weighted velocities),
    its length and its colour the speed, the fastest on top."""
    d = slice_dim
    mag = np.ravel(t[f"quiver_mag_{d}"])
    lo, top = np.percentile(mag, config.PERCENTILE_CLIP)
    top = top if top > 0 else float(mag.max()) or 1.0
    order = np.argsort(mag, kind="stable")
    X, Y = np.meshgrid(t[f"quiver_x_{d}"], t[f"quiver_y_{d}"], indexing='xy')
    block = t["@quiver_step"] * box_size / t["@n_grid"]
    cut = np.minimum(1.0, top / np.maximum(mag, top))
    x, y, u, v = (np.ravel(a)[order] for a in (X, Y, np.ravel(t[f"quiver_u_{d}"]) * cut, np.ravel(t[f"quiver_v_{d}"]) * cut))
    fig, ax = style.map_figure()
    arrows = ax.quiver(x, y, u, v, mag[order], angles='xy', scale_units='xy', scale=top / (ARROW_LENGTH * block), units='xy',
                       width=ARROW_SHAFT * block, pivot='middle', cmap=style.MAP_CMAPS.get('speed', 'viridis'),
                       clim=(min(lo, 0.999 * top), top))
    fig.colorbar(arrows, ax=ax, label=style.MAP_LABELS['speed'])
    style.slice_axes(ax, slice_dim, box_size)
    style.title(ax, "velocity in the slice", run, style.at_redshift(redshift))
    style.save_figure(fig, save_path)
    return True


def plot_divergence(div_slice, slice_dim, box_size, redshift=None, save_path=None, run=""):
    div_slice = np.asarray(div_slice).T
    style.slice_map(div_slice, box_size, slice_dim, 'divergence', save_path, redshift=redshift, run=run,
                    norm=style.norm_symmetric(div_slice, 98))               # centred on 0: white = no divergence
    return True


def plot_shear(shear_slice, slice_dim, box_size, redshift=None, save_path=None, run=""):
    """shear_slice: the shear's magnitude sqrt(sum_ij s_ij^2) (lamina slices: the traceless tensor's 5 stored
    components, s_zz = -(s_xx + s_yy))."""
    shear_slice = np.asarray(shear_slice).T
    if not (shear_slice > 0).any():
        print("    shear: nothing above 0 here, no map")
        return False
    style.slice_map(shear_slice, box_size, slice_dim, 'shear', save_path, redshift=redshift, run=run,
                    norm=style.norm_positive_log(shear_slice, 'shear'))
    return True


def _shares(t, name, of, end="") -> str:
    """How much of the volume or slice is in cells with 2 streams or more, and in cells that a fold touches at all (the
    only share in a table of an older lamina, there called multi_percent)."""
    if f"@{name}_multi{end}" not in t:
        return f"{t[f'@{name}_multi_percent{end}']:.2f}% of the {of} touched by a fold"
    return (f"{100 * t[f'@{name}_multi{end}']:.2f}% of the {of} multi-stream (2 or more), "
            f"{100 * t[f'@{name}_touched{end}']:.2f}% touched by a fold")


def _draw(name, t, d, box, z, path, run) -> bool:
    if name == "density": return plot_density(t[f"density_{d}"], d, box, z, path, run)
    if name == "streams":
        print(f"    streams: max {t[f'@streams_slice_max_{d}']:.2f}, {_shares(t, 'streams_slice', 'slice', f'_{d}')}")
        return plot_streams(t[f"streams_{d}"], d, box, z, path, run)
    if name == "velocity": return plot_velocity(t, d, box, z, path, run)
    if name == "speed": return plot_scalar_log(t[f"velMag_{d}"], d, box, "speed", z, path, run)
    if name == "divergence": return plot_divergence(t[f"divergence_{d}"], d, box, z, path, run)
    if name == "shear": return plot_shear(t[f"shear_{d}"], d, box, z, path, run)
    if name == "dispersion": return plot_scalar_log(t[f"velDisp_{d}"], d, box, "dispersion", z, path, run)
    return plot_scalar_log(t[f"velDispMag_{d}"], d, box, "dispersion_tensor", z, path, run)


# ---------------------------------------------------------------- a snapshot
def _slices(snap_dir, args, maps, *more):
    """'lamina slices' of the maps 'maps' of a snapshot's grids, read into memory. Under PS-DTFE the divergence and the
    shear are the MEAN flow's by default, what standard DTFE's are ('--ps-gradient stored': the PS grids as they are)."""
    with tempfile.TemporaryDirectory(prefix="fieldmaps_") as work:
        out = Path(work) / "slices.h5"
        lamina.run("slices", snap_dir, "-o", out, "--estimator", args.method,
                   *(["--prefix", str(args.prefix).rstrip(".")] if args.prefix else []),
                   *(["--raw"] if args.raw else []), "--ps-gradient", args.ps_gradient,
                   "--fields", *[MAPS[n][0] for n in maps], *more, say=None)
        return lamina.read_table(out)


def slices_table(snap_dir, args, maps, n):
    """The numbers of the maps 'maps' of grids of n^3: smoothed by --smooth cells or --smooth-mpc, with the arrows."""
    return _slices(snap_dir, args, maps, "--quiver-step", str(arrow_step(n)),
                   *(["--smooth-mpc", repr(float(args.smooth_mpc))] if args.smooth_mpc > 0 else ["--smooth", repr(float(args.smooth))]),
                   *(["--stats"] if "density" in maps else []))


def draw_snapshot(args, snap, maps, force=False) -> int:
    """Draw the maps 'maps' of a snapshot, those its grids hold: how many figures were drawn, -1 when there is nothing to
    draw, -2 when lamina cannot read the grids. args: a map script's (add_map_args)."""
    if args.smooth > 0 and args.smooth_mpc > 0:
        raise SystemExit("give --smooth (cells) or --smooth-mpc, not both")
    snap_dir = snapdir_path(args.sim, snap, args.data_root)
    try:
        info = _slices(snap_dir, args, maps, "--info")
    except RuntimeError as e:
        why = str(e).replace("lamina slices: ", "")
        absent = no_such_grid(e) or not lamina.has_grids(args.sim, snap, args.method, args.prefix, args.data_root)
        print(f"snapshot {snap:03d}: {no_grids(args.method)}, left out" if absent else f"Error: snapshot {snap:03d}: {why}")
        return -1 if absent else -2
    has = [n for n in maps if MAPS[n][0] in info["@fields"]]
    z, ps = info["@redshift"], info["@method"] == "ps"
    label = "PS-DTFE" if ps else "DTFE"
    print(f"snapshot {snap:03d}: {label}, z = {z:.2f}")
    if len(has) < len(maps):
        print(f"  no grid of {', '.join(n.replace('_', ' ') for n in maps if n not in has)}")
    if not has:
        return -1
    size = f"{args.smooth_mpc:g} Mpc" if args.smooth_mpc > 0 else f"{args.smooth:g} cells" if args.smooth > 0 else ""
    grids = names.grids_name([(info["@method"], info["@prefix"])]) + ("_raw" if args.raw else "")
    out = Path(config.figures_path("slices", args.sim, grids)) / f"snapshot_{snap:03d}_z{z:.2f}"
    source = drawn.code(*_CODE)
    todo = {}                                       # (map, plane): (path, digest)
    for n in has:
        smoothed = size if MAPS[n][1] else ""
        name = n + (f"_smooth{smoothed.replace(' ', '')}" if smoothed else "") \
            + ("_stored" if ps and args.ps_gradient == "stored" and n in ("divergence", "shear") else "")
        made_from = drawn.digest(info[f"@inputs_{MAPS[n][0]}"], smooth=smoothed, code=source, z=z, box=info["@box_mpc"])
        for d in PLANES:
            plane = config.SLICE_PLANES[d]["name"]
            path = out / plane / f"{name}_{plane}_z{z:.2f}.png"
            if force or not drawn.current(path, made_from):
                todo[n, d] = (path, made_from)
    if not todo:
        print("  up to date")
        return 0
    t = slices_table(snap_dir, args, [n for n in has if any((n, d) in todo for d in PLANES)], info["@n_grid"])
    box = t["@box_mpc"]
    if "density" in t["@fields"]:
        print(f"  density / mean: min {t['@density_min']:.4e}, max {t['@density_max']:.4e}, mean {t['@density_mean']:.4e}")
    if "streams" in t["@fields"]:
        print(f"  streams: max {t['@streams_max']:.2f}, mean {t['@streams_mean']:.2f}, {_shares(t, 'streams', 'volume')}")
    if "velmag" in t["@fields"]:
        print(f"  speed: mean {t['@velMag_mean']:.4g} km/s")
    if "velocity" in t["@fields"]:                  # the arrows' block means: as the deposit weighted the cells
        print(f"  velocity arrows: {t['@velocity_weighting']}-weighted means of {t['@quiver_step']}^2 cells")
    count = 0
    for d in PLANES:
        print(f"  {config.SLICE_PLANES[d]['name']}")
        for n in has:
            if (n, d) in todo:
                path, made_from = todo[n, d]
                drawn.forget(path)
                if _draw(n, t, d, box, z, path, label + (f" · smoothed over {size}" if size and MAPS[n][1] else "")):
                    drawn.note(path, made_from)
                    count += 1
                else:
                    style.remove_figure(path)       # (an earlier run's, of another grid)
    print(f"Output saved to: {out}/")
    return count


def add_map_args(parser, default) -> None:
    """The options the map scripts share, beside make_parser's: --maps (default: 'default'), --smooth-mpc, --ps-gradient,
    --force."""
    from .cli import add_list_arg, add_ps_gradient_arg
    add_list_arg(parser, "--maps", choices=list(MAPS), default=None, metavar="MAP",
                 help=f"the maps, from {' '.join(MAPS)} (default: {' '.join(default)})")
    parser.add_argument("--smooth-mpc", type=float, default=0.0, metavar="MPC", help="the smoothing in Mpc, instead of cells")
    add_ps_gradient_arg(parser)
    parser.add_argument("--force", action="store_true", help="redraw maps that are up to date")
