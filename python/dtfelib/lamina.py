"""The compiled analysis, ./lamina ('make lamina'): the void analysis's numbers come from its subcommands (profiles,
environment, ...), each writing one HDF5 table; the figure scripts run it and only draw the tables."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def exe(p: Path) -> Path:
    """A program's file: on Windows with its '.exe'."""
    return p.with_name(p.name + ".exe") if os.name == "nt" and not p.is_file() else p


def binary() -> Path:
    """The lamina program: $LAMINA_BIN, else the repository's ./lamina. FileNotFoundError when it is not built."""
    p = exe(Path(os.environ.get("LAMINA_BIN") or REPO / "lamina"))
    if not p.is_file():
        raise FileNotFoundError(f"{p} is not built: run 'make lamina' in {REPO}")
    return p


def program(name: str) -> Path:
    """Another of the repository's programs (PS-DTFE, DTFE): in $LAMINA_BIN_DIR, else in the repository."""
    p = exe(Path(os.environ.get("LAMINA_BIN_DIR") or REPO) / name)
    if not p.is_file():
        raise FileNotFoundError(f"{p} is not built: run 'make {name}' in {REPO}")
    return p


def run(cmd: str, *args, say=print) -> str:
    """Run 'lamina <cmd> <args>'; its progress lines go through 'say' (indented). RuntimeError with its last line when
    it fails. Returns what it printed on stderr."""
    p = subprocess.run([str(binary()), cmd, *map(str, args)], capture_output=True, text=True)
    lines = [ln for ln in p.stderr.splitlines() if ln.strip()]
    if say:
        for ln in lines:
            say(f"  {ln}")
    if p.returncode != 0:
        raise RuntimeError(lines[-1] if lines else f"lamina {cmd} exited {p.returncode}")
    return p.stderr


def read_table(path) -> dict:
    """A table written by lamina: every dataset by name, every attribute as '@name' (strings as str), a group as a table
    of its own."""
    import h5py
    import numpy as np

    def text(v):
        return [x.decode() if isinstance(x, bytes) else x for x in v.tolist()]

    def read(node):
        out = {}
        for k, d in node.items():
            if isinstance(d, h5py.Group):
                out[k] = read(d)
                continue
            v = d[()]
            out[k] = np.array(text(v)) if isinstance(v, np.ndarray) and v.dtype.kind == "O" else v
        for k, v in node.attrs.items():
            if isinstance(v, bytes):
                v = v.decode()
            elif isinstance(v, np.ndarray) and v.dtype.kind == "O":
                v = text(v)
            elif isinstance(v, np.generic):
                v = v.item()
            out[f"@{k}"] = v
        return out

    with h5py.File(path, "r") as f:
        return read(f)


def grid_root(path) -> Path:
    """What names one set of grids: a snapshot folder's PS-DTFE set when it has one, else its DTFE set ('<folder>/ps_output'
    or '<folder>/output'); any other path as it is (a set's own '<folder>/<prefix>')."""
    p = Path(path).expanduser()
    if p.is_dir():
        for r in ("ps_output", "output"):
            if any((p / f"{r}.{x}").is_file() for x in ("a_den", "den")):
                return p / r
    return p


def options(cmd: str) -> list:
    """The options of 'lamina <cmd>' as its --options-json prints them: each one's name, kind, default, choices and help."""
    p = subprocess.run([str(binary()), cmd, "--options-json"], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"lamina {cmd} --options-json: {p.stderr.strip() or p.returncode}")
    return json.loads(p.stdout)["options"]


def output_args(sim: str, snap, method: str = "auto", prefix: str | None = None, root=None) -> list:
    """What lamina is given for snapshot 'snap' of 'sim' as the figure scripts name it (--estimator, --prefix): the
    grid set's root for a prefix, else the snapshot folder with its estimator. 'root': the data root (None: the
    process's, cli.require_data_root)."""
    from .cli import snapdir_path
    snapdir = snapdir_path(sim, snap, root)
    if prefix:
        return [str(snapdir / str(prefix).rstrip("."))]
    return [str(snapdir)] + (["--estimator", method] if method in ("ps", "dtfe") else [])


def has_grids(sim: str, snap, method: str = "auto", prefix: str | None = None, root=None) -> bool:
    """Whether snapshot 'snap' of 'sim' holds the density grid of the set output_args names (a snapshot without
    one is no output, as the figure scripts' ladders skip it)."""
    from .cli import snapdir_path
    d = snapdir_path(sim, snap, root)
    roots = [str(prefix).rstrip(".")] if prefix else {"ps": ["ps_output"], "dtfe": ["output"]}.get(method, ["ps_output", "output"])
    return any((d / f"{r}.{x}").is_file() for r in roots for x in ("a_den", "den"))


def headers_table(folder) -> dict:
    """'lamina redshifts' of a simulation folder: 'snaps'/'redshift' (the redshift table), 'header_snaps'/
    'header_redshift' (each snapdir's own header) and '@box_mpc' (the newest combined header's box, else the one said
    beside the newest grids; NaN without either)."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="lamina_z_") as work:
        path = Path(work) / "z.h5"
        run("redshifts", str(folder), "-o", path, say=None)
        return read_table(path)


def redshift_table(sim: str, root=None) -> dict:
    """{snap: redshift} of every snapshot of 'sim' from the headers on disk ('lamina redshifts': the group catalogues'
    first, then the snapshots', log(a) interpolated where a snapshot has none); {} when lamina finds none."""
    from .cli import sim_dir
    folder = sim_dir(sim, root)
    if not folder.is_dir():
        return {}
    t = headers_table(folder)
    return {int(s): float(z) for s, z in zip(t["snaps"], t["redshift"])}


def catalogue_args() -> list:
    """The void catalogue's settings for lamina, as this process has them: the smoothing (config, as --smooth /
    --smooth-mpc / LAMINA_SMOOTH_MPC set it; nothing when it is lamina's own default, 10 cells of a 512^3 grid of the
    box with its footprint, else --smooth-mpc, and --footprint when it is not the one that goes with the smoothing) and
    the gate (LAMINA_VOID_GATE)."""
    from . import config, settings
    gate = ["--gate", settings.void_gate()]
    if (config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE, config.FIELD_RESOLUTION) == (10.0, 11, 512):
        return gate                                # (lamina's default whatever the box, which may not be known here)
    sigma = float(settings.smoothing_length_mpc())
    lam = 10.0 * float(config.BOX_SIZE) / 512.0
    lam_fp = config.footprint_for(round(lam / float(config.CELL_SIZE), 9))
    if abs(sigma - lam) <= 1e-9 * lam and int(config.FOOTPRINT_SIZE) == int(lam_fp):
        return gate
    # a footprint that follows the smoothing is left to lamina: it takes it in the cells of the grid at hand, while
    # config's cells are those of a 512^3 grid (on 1024^3 cells that would be half the window, and more minima)
    follows = config.footprint_for(round(sigma / float(config.CELL_SIZE), 9)) == int(config.FOOTPRINT_SIZE)
    return ["--smooth-mpc", repr(sigma)] + ([] if follows else ["--footprint", str(int(config.FOOTPRINT_SIZE))]) + gate


# the catalogue's yes/no columns, stored as 0/1 bytes: read back as booleans (a uint8 array would index by position)
_FLAGS = ("deep", "well_resolved", "edge", "distinct", "raw08_measured", "raw08_never_below", "raw08_capped",
          "raw08rc_never_below", "raw08rc_capped")


def catalogue_path(stderr: str):
    """The catalogue file 'lamina voids' named in its progress lines ('... -> FILE' when built, 'who: FILE (cached)'
    when reused); None when it named none."""
    for ln in reversed(stderr.splitlines()):
        ln = ln.rstrip()
        if ln.endswith(" (cached)") and ": " in ln:
            return Path(ln[:-len(" (cached)")].split(": ", 1)[1])
        if " -> " in ln and ln.endswith(".h5"):
            return Path(ln.rsplit(" -> ", 1)[1])
    return None


def read_catalogue(path) -> dict:
    """A catalogue lamina wrote, as the Python pipeline's catalogue dict: its 'voids' columns by name (the yes/no
    columns as booleans), the frame ('cell_mpc', 'n_grid', 'box_mpc') and the settings it was built with as '@name'."""
    import h5py
    import numpy as np
    with h5py.File(path, "r") as f:
        cat = {k: f["voids"][k][()] for k in f["voids"]}
        attrs = {k: (v.decode() if isinstance(v, bytes) else v.item() if isinstance(v, np.generic) else v)
                 for k, v in f.attrs.items()}
    for k in _FLAGS:
        if k in cat:
            cat[k] = np.asarray(cat[k]).astype(bool)
    cat["cell_mpc"] = np.float64(attrs["cell_mpc"])
    cat["n_grid"] = np.int64(attrs["n_grid"])
    cat["box_mpc"] = np.float64(attrs["box_mpc"])
    cat.update({f"@{k}": v for k, v in attrs.items()})
    return cat


def voids_of(products, sigma_cells: float | None = None, say=print) -> dict:
    """The void catalogue of a pipeline.SnapshotProducts from lamina ('lamina voids' on its grids with this process's
    smoothing and gate, catalogue_args; reused while grid and settings match), in the Python catalogue's form
    (read_catalogue). The figure scripts take their voids from here instead of products.voids(). 'sigma_cells': another
    smoothing in cells, with this process's footprint (as pipeline.build_void_catalog at that smoothing)."""
    from . import config
    p = products
    method = getattr(p.fs, "method", None) or p.method
    cat_args = catalogue_args()
    if sigma_cells is not None:
        gate = cat_args[cat_args.index("--gate"):] if "--gate" in cat_args else []
        cat_args = ["--smooth-cells", repr(float(sigma_cells)), "--footprint", str(int(config.FOOTPRINT_SIZE))] + gate
    if not has_grids(p.sim, p.snapshot, method, p.prefix, p.data_root):
        raise FileNotFoundError(f"no {method} density grid in snapshot {p.snapshot} of {p.sim}")
    args = output_args(p.sim, p.snapshot, method, p.prefix, p.data_root) + cat_args
    if int(getattr(p, "coarsen", 1)) > 1:
        args += ["--coarsen", str(int(p.coarsen))]
    err = run("voids", *args, say=say)
    path = catalogue_path(err)
    if path is None:
        raise RuntimeError("lamina voids named no catalogue file")
    return read_catalogue(path)


def output_of(sim: str, snap, method: str = "auto", prefix: str | None = None, root=None, coarsen: int = 1):
    """An output as voids_of / export_of take it, named the way the figure scripts name one (no grids read)."""
    from types import SimpleNamespace
    return SimpleNamespace(sim=sim, snapshot=f"{int(snap):03d}", method=method, prefix=prefix, data_root=root,
                           coarsen=int(coarsen), fs=SimpleNamespace(method=method))


def export_of(products, out_dir, formats=("csv", "hdf5"), stem: str | None = None, say=print) -> tuple[list, int]:
    """The void catalogue of an output (output_of, or anything with its attributes) written for other programs
    ('lamina export' on its grids with this process's smoothing and gate, catalogue_args): <stem>.csv and/or <stem>.h5
    under out_dir, one row per void with the units of its columns and the settings the catalogue was built with.
    Returns (paths, number of voids); no formats writes nothing and runs nothing ([], 0)."""
    import h5py
    p = products
    formats = tuple(formats)
    bad = [f for f in formats if f not in ("csv", "hdf5", "h5")]
    if bad:
        raise ValueError(f"unknown export format {bad[0]!r} (csv, hdf5)")
    if not formats:
        return [], 0
    method = getattr(p.fs, "method", None) or p.method
    if not has_grids(p.sim, p.snapshot, method, p.prefix, p.data_root):
        raise FileNotFoundError(f"no {method} density grid in snapshot {p.snapshot} of {p.sim}")
    csv, h5 = "csv" in formats, bool({"hdf5", "h5"} & set(formats))
    args = output_args(p.sim, p.snapshot, method, p.prefix, p.data_root) + catalogue_args()
    if int(getattr(p, "coarsen", 1)) > 1:
        args += ["--coarsen", str(int(p.coarsen))]
    args += ["-o", str(out_dir), "--format", "both" if csv and h5 else "csv" if csv else "hdf5"]
    err = run("export", *args, *(["--stem", stem] if stem else []), say=say)
    last = [ln for ln in err.splitlines() if ln.startswith("lamina export: ") and " voids -> " in ln]
    if not last:
        raise RuntimeError("lamina export named no file")
    head, files = last[-1][len("lamina export: "):].split(" voids -> ", 1)
    paths = [Path(f) for f in files.split(", ")]
    n = int(head)
    if h5:                                          # the count the file holds, not a parse of the progress line
        with h5py.File(next(q for q in paths if q.suffix == ".h5"), "r") as f:
            n = int(f.attrs["n_voids"])
    return paths, n


def fields_args(tidal: bool = False) -> list:
    """lamina fields' settings as this process has them: the catalogue's (catalogue_args), the saddles' gradient
    threshold (config.GRADIENT_THRESHOLD) and --tidal."""
    from . import config
    return catalogue_args() + ["--gradient-threshold", repr(float(config.GRADIENT_THRESHOLD))] + (["--tidal"] if tidal else [])


def fields_at(sim: str, snap, method: str = "auto", prefix: str | None = None, root=None, tidal: bool = False,
              coarsen: int = 1, say=print) -> dict:
    """What the field figure scripts measure on the smoothed contrast of snapshot 'snap' of 'sim', from lamina ('lamina
    fields' on its grids with this process's smoothing, fields_args, or on their averages over blocks of 'coarsen' cells,
    as it takes them itself where the grid does not fit in memory; reused while grid and settings match), as
    read_table gives it: the critical points ('minima', 'maxima', 'saddle1', 'saddle2' _coords/_values/_eigenvalues,
    with '@field_mean' and '@field_std'), the Hessian's eigenvalues on the three middle slices (eig<d>_lambda1..3,
    _trace, _det), the contrast and the potential there (delta_slice<d>, phi_slice<d>), the potential's maxima
    (phi_maxima_coords/_values) and, with 'tidal', the tidal frame at the voids of the catalogue (tidal_coords,
    tidal_eigenvalues, tidal_eigenvectors as numpy.linalg.eigh: ascending, one per column); '@box_mpc', '@n_grid'.
    FileNotFoundError when the snapshot holds no density grid of that set."""
    if not has_grids(sim, snap, method, prefix, root):
        raise FileNotFoundError(f"no {method} density grid in snapshot {snap} of {sim}")
    err = run("fields", *output_args(sim, snap, method, prefix, root), *fields_args(tidal),
              *(["--coarsen", str(int(coarsen))] if coarsen > 1 else []), say=say)
    path = catalogue_path(err)
    if path is None:
        raise RuntimeError("lamina fields named no table file")
    return read_table(path)


def fieldstats_of(sim: str, snap, method: str = "auto", prefix: str | None = None, root=None, tidal: bool = False,
                  seed: int | None = None, sections: bool = False, say=None) -> dict:
    """The field figures' numbers ('lamina fieldstats' on fields_at's table): the critical points' heights nu per kind
    (n_/density_/percent_<kind>, chi, nu_mean_/nu_std_/nu_median_<kind>; pdf_<kind> on pdf_centres with fit_<kind>
    (A, mu, sigma) and fit_curve_<kind> on fine_x; cdf_<kind> at pdf_edges[1:]; normal_cdf; number_density_<kind> on
    threshold_x), the eigenvalue percentiles (eigen_percentiles: rows lambda1..3, columns p0.5, p50, p99.5, |.|p99.5)
    and, with 'tidal', the voids' alignment with the tidal axes (cos_<combo>, cos_hist_<combo> on cos_edges,
    @mean_/@std_/@null_lo_/@null_hi_/@significant_<combo> for major_t3 and minor_t1) under config's permutation
    settings and 'seed' (default config.CORRELATION_SEED); with 'sections', the deep voids on the three middle slices
    (marks<d>: their centres within 5 cells, (u, v) in Mpc; ellipses<d>: (x, y, width, height, angle) where Explore's
    ellipsoids cut slice d; slice_extent_mpc, cell_centres_mpc, '@n_deep'). '@fields' names fields_at's table."""
    from . import config
    extra = fields_args(tidal) + (["--sections"] if sections else [])
    if tidal:
        lo, hi = config.CORRELATION_BAND_PERCENTILES
        extra += ["--seed", str(int(config.CORRELATION_SEED if seed is None else seed)),
                  "--permutations", str(int(config.CORRELATION_N_PERMUTATIONS)), "--band", repr(float(lo)), repr(float(hi))]
    return output_table("fieldstats", sim, snap, method, prefix, root, *extra, catalogue=False, say=say)


def output_table(cmd: str, sim: str, snap, method: str = "auto", prefix: str | None = None, root=None, *extra,
                 catalogue: bool = True, say=None) -> dict:
    """'lamina <cmd>' on snapshot 'snap' of 'sim' (output_args), with this process's void-catalogue settings
    (catalogue_args) unless 'catalogue' is False and the 'extra' arguments, written to a temporary file and read back
    (read_table). FileNotFoundError when the snapshot holds no density grid of that set; RuntimeError when lamina
    fails."""
    import tempfile
    if not has_grids(sim, snap, method, prefix, root):
        raise FileNotFoundError(f"no {method} density grid in snapshot {snap} of {sim}")
    with tempfile.TemporaryDirectory(prefix=f"lamina_{cmd}_") as work:
        path = Path(work) / f"{cmd}.h5"
        run(cmd, *output_args(sim, snap, method, prefix, root), "-o", path,
            *(catalogue_args() if catalogue else []), *map(str, extra), say=say)
        return read_table(path)


def shapes_of(sim: str, snap, method: str = "auto", prefix: str | None = None, root=None,
              sigma_mpc: float | None = None, footprint: int = 11, say=None) -> dict:
    """The void shapes of a snapshot ('lamina shapes': per void b/a, c/a, e, p, T, their statistics, histograms, KDEs
    with their 95/68/50% levels and BBKS's theory pdf) with this process's catalogue settings; 'sigma_mpc': another
    smoothing, its minima found in windows of 'footprint' cells of the grid at hand, where no catalogue is there yet from
    one without the raw-density radii and the fields' extrema (--light-catalogue)."""
    if sigma_mpc is None:
        return output_table("shapes", sim, snap, method, prefix, root, say=say)
    from . import settings
    return output_table("shapes", sim, snap, method, prefix, root, "--smooth-mpc", repr(float(sigma_mpc)),
                        "--footprint", str(int(footprint)), "--light-catalogue", "--gate", settings.void_gate(),
                        catalogue=False, say=say)


# ---------------------------------------------------------------- the scripts of the halo figures

# what figure_job settles: the table, the grids (output_args) and the void catalogue (catalogue_args)
_SETTLED = {"out", "estimator", "box-mpc", "smooth-mpc", "smooth-cells", "footprint", "coarsen", "memory-gb", "cache-dir", "python",
            "sparse", "smoothing", "gate"}


def _add_options(parser, cmd: str) -> list:
    """Register lamina's options for 'cmd' on a script's parser, without a default: only lamina knows them."""
    from .cli import add_list_arg
    kinds = {"int": int, "float": float, "text": str}
    group = parser.add_argument_group(f"lamina {cmd}")
    actions = []
    for o in options(cmd):
        if o["name"] in _SETTLED:
            continue
        kw = {"default": None, "help": o["help"].replace("%", "%%")}
        flag, kind = "--" + o["name"], o["kind"]
        if kind == "bool":
            actions.append(group.add_argument(flag, action="store_true", **kw))
        elif kind == "choice":
            actions.append(group.add_argument(flag, choices=dict.fromkeys([o["default"], *o["choices"]]), **kw))
        elif kind in kinds:
            actions.append(group.add_argument(flag, type=kinds[kind], **kw))
        else:
            actions.append(add_list_arg(group, flag, kind=kinds[kind[:-1]], **kw))
    return actions


def draw_figures(t: dict, base, sim: str, figures) -> list:
    """The figures of one table at '<base>_<name>_<part>.png', from each (name, its function) of 'figures': the names drawn."""
    from . import figures as style
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    where = (sim, style.at_redshift(float(t["@redshift"])))
    return [name for name, draw in figures if draw(t, where, Path(f"{base}_{name}.png"))]


def figure_job(cmd: str, about: str, draw, summary, name, grids: bool = True, voids: bool = False, argv=None) -> None:
    """The whole of a halo figure's script: 'lamina <cmd>' measures each snapshot, with the options that were typed, and
    draw(table, the files' path without an ending, the simulation) draws the table and returns the names of its figures;
    the table stays beside them. name(table): what the files are called after, summary(table): the log's line. 'grids':
    the figure reads the grids that --estimator or --prefix names; 'voids': and the void catalogue, whose smoothing the
    script takes too."""
    from . import config, settings
    from . import figures as style
    from .cli import add_out_arg, add_snaps_arg, make_parser, use_data_root
    stem = cmd.replace("-", "_")
    figures = Path(config.figures_path(stem))
    parser = make_parser(about)
    add_snaps_arg(parser)
    add_out_arg(parser, f"{figures}/<sim>")
    if voids:
        settings.add_smoothing_mpc_arg(parser)
    try:
        offered = _add_options(parser, cmd)
    except (FileNotFoundError, RuntimeError) as e:      # lamina is not built, or older than its scripts
        raise SystemExit(str(e)) from None
    args = parser.parse_args(argv)
    if grids and args.raw:
        raise SystemExit("this figure needs the volume-averaged fields")
    typed = []
    for action in offered:
        value = getattr(args, action.dest)
        if value is not None:
            typed += [action.option_strings[0], *([] if value is True else value if isinstance(value, list) else [value])]
    style.apply()
    if voids:
        settings.apply_smoothing_args(args)
    use_data_root(args.data_root)
    out_dir = Path(args.out).expanduser() if args.out else figures / args.sim
    out_dir.mkdir(parents=True, exist_ok=True)
    failed, written = [], []
    for snap in args.snaps or [args.snap]:
        work = out_dir / f".{stem}_{snap:03d}.h5"
        print(f"  snapshot {snap:03d}:")
        try:
            run(cmd, *output_args(args.sim, snap, *((args.method, args.prefix) if grids else ())), "-o", work,
                *(catalogue_args() if voids else ()), *typed)
            t = read_table(work)
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            work.unlink(missing_ok=True)
            failed.append(snap)
            continue
        called = [stem, (args.prefix or t["@method"]) if grids else "", name(t), settings.smoothing_tag() if voids else ""]
        base = out_dir / f"{'_'.join(filter(None, called))}_z{float(t['@redshift']):.2f}"
        work.replace(f"{base}.h5")
        drawn = draw(t, base, args.sim)
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)
