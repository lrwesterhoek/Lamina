"""The density profile of a zoom simulation's cluster beside the same cluster in the parent run it was taken from, as
'lamina zoom FOLDER --report' measured them (its cluster.json; made here when it is missing). With --map also the
cluster's density, the mean along the line of sight through the zoom's window (zoom.json): PS-DTFE makes it on --cells
cells a side and a few long ones in depth, where the map averages (--ps-map); --parent-map the parent run's own map of
the same place, in the same colours. A PNG and a PDF each.

  plot_zoom.py /path/to/dmo-zoom-halo1-4x [--map | --parent-map] [--cells 2048] [--out DIR]"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import add_out_arg, new_parser

MIN_PARTICLES = 20                                    # in a shell, for a point of the profile
DEPTH_CELLS = 64                                      # at most, along the line of sight; an exact cell average needs one for a mean


def profile(halo: dict, h: float):
    """(radius [Mpc], density in critical densities) of the shells with enough particles."""
    p = halo["profile"]
    ok = np.asarray(p["particles"]) >= MIN_PARTICLES
    return np.asarray(p["r_over_r200c"])[ok] * halo["r200c_mpc_h"] / h, np.asarray(p["density_over_critical"])[ok]


def draw(zoom: dict, report: dict, out: Path) -> str:
    h = zoom["cosmology"]["h"]
    fig, ax = style.line_figure()
    halo = report["zoom"]
    names = [(halo, f"zoom, {zoom['refine']}× finer", style.COLORS[0])]
    if "profile" in report.get("parent", {}):
        names.append((report["parent"], "the parent run", style.COLORS[1]))
    for one, name, color in names:
        style.line(ax, *profile(one, h), color=color, label=name)
    style.level(ax, x=halo["r200c_mpc_h"] / h)
    ax.set(xscale="log", yscale="log", xlabel="$r$ [Mpc]", ylabel="$ρ/ρ_\\mathrm{crit}$")
    style.log_ticks(ax.xaxis)
    ax.text(halo["r200c_mpc_h"] / h, 0.97, " R200c", transform=ax.get_xaxis_transform(), va="top", color=style.MUTED)
    return style.finish(fig, ax, out / "zoom_cluster_profile.png", "density around the cluster", f"${style.mass_text(halo['m200c_msun'])}$ $M_⊙$",
                        style.at_redshift(report["redshift"]))


def depth_cells(box: float, lo: float, hi: float):
    """(the box's cells along z, those in the window, their two ends): as few as put both ends of the window [lo, hi] on cell
    faces to a hundredth of its length. The ends given lie a tenth of a cell inside those faces: PS-DTFE holds a window in
    single precision and takes every cell it touches."""
    best = None
    for inside in range(1, DEPTH_CELLS + 1):
        for n in range(max(inside, int(0.98 * inside * box / (hi - lo))), int(1.02 * inside * box / (hi - lo)) + 2):
            first = round(lo * n / box)
            off = max(abs(first * box / n - lo), abs((first + inside) * box / n - hi)) / (hi - lo)
            if best is None or off < best[0]:
                best = off, n, inside, (first + 0.1) * box / n, (first + inside - 0.1) * box / n
        if best[0] < 0.01:
            break
    return best[1:]


def column_density(zoom: dict, snapshot: Path, options, cells: int, keep: Path):
    """(rho / mean density averaged along z [x, y], its extent in Mpc around the window's middle). Kept in 'keep', and
    read from there when it is of the same snapshot, window and cells."""
    box, h, window = zoom["box_mpc_h"], zoom["cosmology"]["h"], zoom["window"]["mpc_h"]
    depth, inside, *along = depth_cells(box, *window[4:])
    made_of = json.dumps([str(snapshot.resolve()), snapshot.stat().st_mtime_ns, window, cells, depth, *along])
    if keep.exists():
        with np.load(keep) as f:
            if str(f["made_of"]) == made_of:
                return f["density"], tuple(f["extent"])
    n = round(box / (window[1] - window[0]) * cells)
    keep.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="map_", dir=keep.parent))
    try:
        print(f"  PS-DTFE on {snapshot}: {cells} cells of {1e3 * box / n / h:.2g} kpc a side", flush=True)
        p = subprocess.run([str(lamina.program("PS-DTFE")), str(snapshot), str(tmp / "map"), *options, "--periodic", "--mpc-unit", "1", "--field", "density_a", "--ps-map",
                            "--grid", str(n), str(n), str(depth), "--grid-window", *map(str, [*window[:4], *along])], capture_output=True, text=True)
        log = p.stdout + p.stderr
        found = re.search(r"the window of (\d+)x(\d+)x(\d+) cells at \((\d+), (\d+), (\d+)\)", log)
        if p.returncode or not found:
            raise SystemExit(f"PS-DTFE failed on {snapshot}:\n{log[-1500:]}")
        size, first = (np.array(found.groups()[k:k + 3], int) for k in (0, 3))
        if size[2] != inside:
            raise SystemExit(f"PS-DTFE took {size[2]} cells along z, not {inside}")
        rho = np.memmap(tmp / "map.a_den", np.float32, "r", shape=tuple(size)).mean(axis=2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    extent = []
    for d in range(2):
        middle = (window[2 * d] + window[2 * d + 1]) / 2
        extent += [(first[d] * box / n - middle) / h, ((first[d] + size[d]) * box / n - middle) / h]
    np.savez(keep, density=rho, extent=extent, made_of=made_of)
    return rho, tuple(extent)


def draw_maps(folder: Path, zoom: dict, report: dict, parent_too: bool, cells: int, out: Path) -> list:
    """The zoom's map, and the parent run's; the file names."""
    snap = folder / "output" / report["snapshot"]
    species = zoom["ps_dtfe"].split("--periodic")[0].split()                     # the input format and particle types
    ics = [] if zoom["code"] == "tree" else ["--ps-lagrangian-input", str(folder / "ics/ics.hdf5")]
    maps = [("zoom", f"the zoom, {zoom['refine']}× finer", report["zoom"], snap, species + ics)]
    if parent_too:
        if "snapshot" not in report.get("parent", {}):
            raise SystemExit("the parent run has no snapshot of this redshift")
        parent = Path(zoom["parent"]["snapshot"]).with_name(Path(report["parent"]["snapshot"]).name)
        maps.append(("parent", "the parent run", report["parent"], parent, ["--ps-lagrangian-input", zoom["parent"]["ics"]]))
    for old in (folder / "maps").glob("density_twin_*.npz"):              # (the parent's map as named before 2027)
        old.replace(old.with_name(old.name.replace("_twin_", "_parent_")))
    names, limits = [], None
    for name, what, halo, snapshot, options in maps:
        rho, extent = column_density(zoom, snapshot, options, cells, folder / "maps" / f"density_{name}_{snapshot.stem[-3:]}.npz")
        if limits is None:
            limits = np.percentile(rho[rho > 0], [0.5, 99.99])
        fig, ax = style.map_figure()
        style.field_image(ax, rho.T, extent, "density", style.norm_log_range(rho, tuple(limits)))
        half = (zoom["window"]["mpc_h"][1] - zoom["window"]["mpc_h"][0]) / 2 / zoom["cosmology"]["h"]
        ax.set(xlabel="x [Mpc]", ylabel="y [Mpc]", xlim=(-half, half), ylim=(-half, half), aspect="equal")
        style.title(ax, what, f"${style.mass_text(halo['m200c_msun'])}$ $M_⊙$", style.at_redshift(report["redshift"]))
        path = out / f"cluster_density_{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        dpi = max(config.DPI, config.DPI * np.ceil(2 * max(rho.shape) / (ax.get_window_extent().width * config.DPI / fig.dpi)))   # two pixels a cell
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        style.save_figure(fig, path.with_suffix(".pdf"), dpi)
        names.append(path.stem)
    return names


def main(argv=None):
    p = new_parser(description="The density of a zoomed cluster beside the same one in its parent run.")
    p.add_argument("zoom", type=Path, help="the zoom's folder")
    p.add_argument("--map", action="store_true", help="also a map of its density")
    p.add_argument("--parent-map", action="store_true", help="and one of the parent run's")
    p.add_argument("--twin-map", dest="parent_map", action="store_true", help=argparse.SUPPRESS)   # (before 2027)
    p.add_argument("--cells", type=int, default=2048, help="cells a side of the maps (default 2048)")
    add_out_arg(p, "the figure folder's zoom/<name>")
    a = p.parse_args(argv)
    if not (a.zoom / "zoom.json").exists():
        raise SystemExit(f"no zoom in {a.zoom}")
    if a.cells < 16:
        raise SystemExit(f"a map takes 16 cells or more, not {a.cells}")
    if not (a.zoom / "cluster.json").exists():
        subprocess.run([str(lamina.binary()), "zoom", str(a.zoom), "--report"], check=True)
    zoom, report = (json.loads((a.zoom / f).read_text()) for f in ("zoom.json", "cluster.json"))
    if "zoom" not in report:
        raise SystemExit("this zoom is of a place, not of a cluster")
    style.apply()
    out = Path(a.out) if a.out else Path(config.LOCAL_FIGURES_ROOT) / "zoom" / a.zoom.resolve().name
    names = [draw(zoom, report, out)]
    if a.map or a.parent_map:
        names += draw_maps(a.zoom, zoom, report, a.parent_map, a.cells, out)
    for name in names:
        print(f"  {out / name}.png")


if __name__ == "__main__":
    main()
