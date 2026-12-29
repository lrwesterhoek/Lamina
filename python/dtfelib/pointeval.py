"""Field maps from POINT EVALUATION of the tessellation ('--sample-points'): the field evaluated at each pixel
centre, a zero-width cross-section limited only by the tessellation, not the mass-conserving grid deposit of
the grid maps (fieldmaps.py). An interpolant, so not for mass-weighted statistics. Shared by plot_PS_DTFE and plot_pointeval. The
maps (the plane's fields, sub-samples averaged, the derived fields, the smoothed copies) are 'lamina pointmaps''s;
this module draws them."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import drawn, names

#: the maps by name: the field as dtfelib.figures labels and colours it, and the kind of its colour range (colour_norm)
STYLES = {
    "density":    ("density", "log"),
    "streams":    ("streams", "stream"),
    "speed":      ("speed", "robust"),
    "dispTrace":  ("sigma", "poslog"),
    "dispMag":    ("dispersion_tensor", "poslog"),
    "velDiv":     ("divergence", "signed"),
    "velShear":   ("shear", "poslog"),
    "velVort":    ("vorticity", "poslog"),
    "denGradMag": ("density_gradient", "poslog"),
}

#: projection axis -> the slice-plane name the grid maps use
PLANE_NAME = {"x": "yz_plane", "y": "xz_plane", "z": "xy_plane"}

#: Gradient-derived fields. In DTFE the velocity is piecewise LINEAR over the tessellation, so its gradient is
#: piecewise CONSTANT and shows as flat triangular facets at full resolution. These fields get a SECOND,
#: Gaussian-smoothed rendering ('..._smooth<sigma>.png') alongside the raw one; the other fields are not faceted.
DERIVATIVE_FIELDS = {"velDiv", "velShear", "velVort", "denGradMag"}
DERIVATIVE_SMOOTH = 10.0   # default Gaussian sigma in OUTPUT PIXELS for the smoothed variant

_HERE = Path(__file__).resolve().parent
_CODE = [_HERE / f for f in ("pointeval.py", "figures.py", "config.py", "names.py")] + [_HERE.parents[1] / "src" / "analysis" / "tools" / "tool_pointmaps.cc"]


def colour_norm(kind, data, fixed_range=False):
    """The colour range of a kind of map. 'log' (the density): the 0.1 .. 99.99 percentiles, which follow the contrast
    from redshift to redshift, or the grid maps' config.DENSITY_MAP_RANGE ('fixed_range': it cuts most of the voids
    off). 'stream': 0.9 up, log. 'signed': symmetric and logarithmic (a divergence spans ~6 decades). 'poslog': the 1 ..
    99.99 percentiles of the positive values, at most 5 decades; zeros (single-stream cells) take the lowest colour.
    'robust': 0 .. the 99.9 percentile."""
    import matplotlib.colors as colors
    from . import config, figures as style              # here: 'import dtfelib' must not import config
    if kind == "log":
        if fixed_range:
            return colors.LogNorm(*config.DENSITY_MAP_RANGE)
        lo = max(float(np.percentile(data, 0.1)), 1e-4)
        return colors.LogNorm(lo, max(float(np.percentile(data, 99.99)), lo * 10))
    if kind == "stream":
        return colors.LogNorm(0.9, max(float(np.percentile(data, 99.9)), 2.0))
    if kind == "signed":
        return style.norm_signed_log(data=data)
    if kind == "poslog":
        pos = data[data > 0]
        if pos.size == 0:
            return colors.Normalize(0.0, 1.0)
        hi = float(np.percentile(pos, 99.99))
        return colors.LogNorm(max(min(float(np.percentile(pos, 1.0)), hi / 10.0), hi / 1e5), hi)
    return colors.Normalize(0.0, float(np.percentile(data, 99.9)) or 1.0)


def native_dpi(ax, pixels: int) -> int:
    """The dpi that gives the map at least one output pixel per sample (never under config.DPI)."""
    from . import config
    fig = ax.figure
    return max(config.DPI, int(np.ceil(pixels / (ax.get_position().width * fig.get_size_inches()[0]))))


@dataclass
class Output:
    """An output whose '<snapdir>/<prefix>.pts_*' plane is drawn (a FieldSet serves as well)."""
    snapdir: Path
    method: str = "ps"
    prefix: str = "ps_output."


def _maps(root, *args):
    """'lamina pointmaps plane <root> ...' read back."""
    import tempfile
    from . import lamina
    with tempfile.TemporaryDirectory(prefix="pointmaps_") as work:
        out = Path(work) / "maps.h5"
        lamina.run("pointmaps", "plane", root, "-o", out, *args, say=None)
        return lamina.read_table(out)


def render_fields(fs, out_dir, fields=None, label=None, force=True, quiet=False,
                  fixed_range=False, project="plane", smooth=0.0, plane=None,
                  smooth_derivatives=DERIVATIVE_SMOOTH):
    """Render one figure per available point-evaluated field into out_dir, styled like the grid slice maps. fs: the
    output (snapdir, method, prefix: an Output or a FieldSet); fields restricts the names; force=False skips a map that
    is up to date (drawn.py: its '.pts_*' source, the plane, the settings, this code); fixed_range: the grid maps' density
    range; project 'plane' or 'slab'; smooth: Gaussian sigma in OUTPUT PIXELS; plane: the sidecar, else the one whose
    geometry fits. Returns (written_paths, n_up_to_date), n_up_to_date -1 when there is no plane to draw."""
    root = Path(fs.snapdir) / str(fs.prefix).rstrip(".")
    if not Path(f"{root}.pts_den").is_file():
        return [], -1
    geo = ["--project", project] + (["--plane", plane] if plane is not None else [])
    try:
        info = _maps(root, *geo, "--info")
    except RuntimeError as e:
        print(f"  hi-res slice left out: {str(e).replace('lamina pointmaps: ', '')}")
        return [], -1
    label = label or ("PS-DTFE" if fs.method == "ps" else "DTFE")
    out_dir = Path(out_dir)
    z, nu, nv = float(info["@redshift"]), int(info["@nu"]), int(info["@nv"])
    extent = [float(x) for x in info["extent"]]
    if not quiet:
        k = int(info["@supersample"])
        print(f"  hi-res slice: {nu} x {nv} pixels, {info['@planes']} plane(s)"
              + (f", {k} x {k} sub-samples" if k > 1 else "") + f", across {info['@axis']}, z = {z:.2f}")

    plane_name = PLANE_NAME.get(str(info["@axis"]).lower(), "xy_plane")
    out_dir = out_dir / plane_name
    out_dir.mkdir(parents=True, exist_ok=True)

    def _render(name, data, save_path, sigma):
        from . import figures as style              # here: figures imports config, which 'import dtfelib' must not
        field, kind = STYLES[name]
        fig, ax = style.map_figure((extent[3] - extent[2]) / (extent[1] - extent[0]))
        style.field_image(ax, data, extent, field, colour_norm(kind, data, fixed_range), interpolation="nearest")
        ax.set(xlabel=f"{info['@u_axis']} [Mpc]", ylabel=f"{info['@v_axis']} [Mpc]")
        style.title(ax, style.MAP_LABELS[field].split(" [")[0], label, style.at_redshift(z),
                    f"smoothed over {sigma:g} pixels" if sigma > 0 else "")
        style.save_figure(fig, save_path, native_dpi(ax, nu))

    written, up_to_date = [], 0
    grids = names.grids_name([(fs.method, str(fs.prefix).rstrip(".") + ".")])       # 'ps', 'dtfe' or another prefix
    source = drawn.code(*_CODE)
    side = Path(info["@plane"]).read_text()
    maps = [n for n in STYLES if n in info["@available"]]
    if fields:
        maps = [n for n in maps if n in set(fields)]
    plan = []                                   # (name, path, sigma, the table key, the figure's digest)
    for name in maps:
        src = Path(info[f"@src_{name}"])
        base = f"{grids}_{name}_pointeval_{plane_name}_z{z:.2f}"
        # a non-default rendering gets its own name: under the plane render's, --project
        # slab / --smooth-px / --fixed-range would overwrite it -- or be skipped as 'up to date' against it
        base += ("_slab" if project == "slab" else "") + (f"_smooth{smooth:g}" if smooth > 0 else "") \
            + ("_fixed" if fixed_range else "")
        # the raw (primary) output, plus -- for the faceted gradient fields -- a smoothed
        # companion. A user-supplied global --smooth-px applies to the primary and suppresses
        # the auto companion (they asked for one specific smoothing).
        variants = [(out_dir / f"{base}.png", smooth, name)]
        if name in DERIVATIVE_FIELDS and smooth_derivatives > 0 and smooth == 0:
            variants.append((out_dir / f"{base}_smooth{smooth_derivatives:g}.png", smooth_derivatives, f"{name}_smooth"))
        for path, sigma, key in variants:
            made_from = drawn.digest([src], plane=side, project=project, smooth=sigma, fixed_range=fixed_range, code=source, z=z)
            if not force and drawn.current(path, made_from):
                up_to_date += 1
            else:
                plan.append((name, path, sigma, key, made_from))
    if not maps:
        return [], -1                       # plane exists but holds no renderable field
    if plan:
        need = sorted({n for n, *_ in plan}, key=maps.index)
        t = _maps(root, *geo, "--fields", *need, "--smooth", repr(float(smooth)),
                  "--derivative-smooth", repr(float(smooth_derivatives) if smooth == 0 else 0.0))
        for name, path, sigma, key, made_from in plan:
            drawn.forget(path)
            _render(name, np.asarray(t[key]), path, sigma)
            drawn.note(path, made_from)
            written.append(path)
            if not quiet:
                print(f"    {path}")
    return written, up_to_date
