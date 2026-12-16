"""The compiled analysis, ./lamina ('make lamina'): the void analysis's numbers come from its subcommands (profiles,
environment, ...), each writing one HDF5 table; the figure scripts run it and only draw the tables."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def binary() -> Path:
    """The lamina program: $LAMINA_BIN, else the repository's ./lamina. FileNotFoundError when it is not built."""
    p = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
    if not p.is_file():
        raise FileNotFoundError(f"{p} is not built: run 'make lamina' in {REPO}")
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
    """A table written by lamina: every dataset by name, every attribute as '@name' (strings as str)."""
    import h5py
    import numpy as np
    out = {}
    with h5py.File(path, "r") as f:
        for k in f:
            v = f[k][()]
            if isinstance(v, np.ndarray) and v.dtype.kind == "O":
                v = np.array([x.decode() if isinstance(x, bytes) else x for x in v.tolist()])
            out[k] = v
        for k, v in f.attrs.items():
            if isinstance(v, bytes):
                v = v.decode()
            elif isinstance(v, np.ndarray) and v.dtype.kind == "O":
                v = [x.decode() if isinstance(x, bytes) else x for x in v.tolist()]
            elif isinstance(v, np.generic):
                v = v.item()
            out[f"@{k}"] = v
    return out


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


def catalogue_args() -> list:
    """The void catalogue's settings for lamina, as this process has them: the smoothing (config, as --smooth /
    --smooth-mpc / LAMINA_SMOOTH_MPC set it; nothing when it is lamina's own default, 10 cells of a 512^3 grid of the
    box with its footprint, else --smooth-mpc and --footprint) and the gate (--gate none under LAMINA_VOID_GATE=none)."""
    from . import config, pipeline
    gate = ["--gate", "none"] if pipeline.void_gate() == "none" else []
    sigma = float(pipeline.smoothing_length_mpc())
    lam = 10.0 * float(config.BOX_SIZE) / 512.0
    lam_fp = config.footprint_for(round(lam / float(config.CELL_SIZE), 9))
    if abs(sigma - lam) <= 1e-9 * lam and int(config.FOOTPRINT_SIZE) == int(lam_fp):
        return gate
    return ["--smooth-mpc", repr(sigma), "--footprint", str(int(config.FOOTPRINT_SIZE))] + gate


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


def export_of(products, out_dir, formats=("csv", "hdf5"), stem: str | None = None, say=print) -> tuple[list, int]:
    """The void catalogue of a pipeline.SnapshotProducts written for other programs ('lamina export' on its grids with
    this process's smoothing and gate, catalogue_args): <stem>.csv and/or <stem>.h5 under out_dir, one row per void with
    the units of its columns and the settings the catalogue was built with (dtfelib.catalog.read_csv / read_hdf5 read
    them back). Returns (paths, number of voids); no formats writes nothing and runs nothing ([], 0)."""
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


def fields_of(products, tidal: bool = False, say=print) -> dict:
    """What the field figure scripts measure on a pipeline.SnapshotProducts' smoothed contrast, from lamina ('lamina
    fields' on its grids with this process's smoothing, catalogue_args; reused while grid and settings match), as
    read_table gives it: the critical points ('minima', 'maxima', 'saddle1', 'saddle2' _coords/_values/_eigenvalues,
    with '@field_mean' and '@field_std'), the Hessian's eigenvalues on the three middle slices (eig<d>_lambda1..3,
    _trace, _det), the contrast and the potential there (delta_slice<d>, phi_slice<d>), the potential's maxima
    (phi_maxima_coords/_values) and, with 'tidal', the tidal frame at the voids of voids_of's catalogue
    (tidal_coords, tidal_eigenvalues, tidal_eigenvectors as numpy.linalg.eigh: ascending, one per column)."""
    from . import config
    p = products
    method = getattr(p.fs, "method", None) or p.method
    if int(getattr(p, "coarsen", 1)) > 1:
        raise ValueError("lamina fields measures the grid itself, not a block-averaged one")
    if not has_grids(p.sim, p.snapshot, method, p.prefix, p.data_root):
        raise FileNotFoundError(f"no {method} density grid in snapshot {p.snapshot} of {p.sim}")
    args = output_args(p.sim, p.snapshot, method, p.prefix, p.data_root) + catalogue_args()
    args += ["--gradient-threshold", repr(float(config.GRADIENT_THRESHOLD))]
    if tidal:
        args.append("--tidal")
    err = run("fields", *args, say=say)
    path = catalogue_path(err)
    if path is None:
        raise RuntimeError("lamina fields named no table file")
    return read_table(path)
