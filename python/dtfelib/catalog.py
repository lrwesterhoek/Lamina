"""The void catalogue's derived columns as the analysis takes them (R_eff, the R_v definitions, the distinct voids, the
abundance), the frame checks of the Python catalogue, the figures' grid tag, and the readers of the exported tables
('lamina export', which analyze.py export runs: one row per void, CSV and HDF5, the units and descriptions of its
columns and the settings the catalogue was built with)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import pipeline


def r_eff_mpc(cat) -> np.ndarray:
    """The effective radius (a b c)^(1/3) of every void, NaN where the ellipsoid is not well resolved:
    THE definition of R_eff in this code base (plot_void_population.snapshot_stats)."""
    resolved = np.asarray(cat["well_resolved"]).astype(bool)
    axes = np.asarray(cat["semi_axes"])                     # the stored dtype (float32): the script's exact values
    return np.where(resolved, np.prod(axes, axis=1) ** (1.0 / 3.0), np.nan)


def void_abundance(r_eff_mpc, box_mpc: float, radii_mpc) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cumulative void abundance n(> R) per Mpc^3 (comoving) at every radius of 'radii_mpc', with its
    Poisson error sqrt(N) / V and the counts N: (n, err, N). NaN radii (unresolved voids) are left out."""
    r = np.asarray(r_eff_mpc, dtype=np.float64)
    r = r[np.isfinite(r)]
    radii = np.asarray(radii_mpc, dtype=np.float64)
    counts = np.array([(r > R).sum() for R in radii], dtype=np.int64)
    vol = float(box_mpc) ** 3
    return counts / vol, np.sqrt(counts) / vol, counts


def void_dn_dlnr(r_eff_mpc, box_mpc: float, edges_mpc) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The differential abundance dn / dlnR per Mpc^3 in the bins 'edges_mpc' (counts / (V dlnR)), its
    Poisson error and the counts per bin: (dn, err, N), one value per bin (len(edges) - 1)."""
    r = np.asarray(r_eff_mpc, dtype=np.float64)
    r = r[np.isfinite(r)]
    edges = np.asarray(edges_mpc, dtype=np.float64)
    counts, _ = np.histogram(r, bins=edges)
    dln = np.log(edges[1:] / edges[:-1])
    vol = float(box_mpc) ** 3
    return counts / (vol * dln), np.sqrt(counts) / (vol * dln), counts.astype(np.int64)


def frame_of(products) -> tuple[float, float, int, str]:
    """(cell_mpc, box_mpc, grid_n, 'header') of a snapshot's catalogue: pipeline.snapshot_frame's rule (the
    header's box over the grid must be config.CELL_SIZE, else ValueError; no header = FileNotFoundError)
    -- one rule for the export, the profiles, the population and voids() itself."""
    return pipeline.snapshot_frame(products)


def assert_frame(cat, cell_mpc: float) -> None:
    """Refuse a catalogue dict whose own frame (pipeline.catalog_cell_mpc: its 'cell_mpc', else recovered
    from positions / cell indices) is not 'cell_mpc': built under another LAMINA_SIM. SnapshotProducts.voids
    rebuilds such a cache itself; this guards a dict handed in from elsewhere."""
    if not pipeline.catalog_frame_ok(cat, cell_mpc):
        raise ValueError(f"the catalogue's frame is {pipeline.catalog_cell_mpc(cat):.5g} Mpc per cell, the snapshot's "
                         f"{cell_mpc:.5g}: built under another LAMINA_SIM; load it through SnapshotProducts.voids(), "
                         f"which re-derives its fits in this frame")


# the file-name tag of the grids a void statistic was made from (plot_void_population, plot_void_environment): an
# estimator's OWN grids are named by the estimator, any other prefix by itself
DEFAULT_PREFIX = {"ps": "ps_output.", "dtfe": "output."}         # io's: an estimator's own grids


def output_tag(used, keep_overlaps: bool = False) -> str:
    """The tag a void-population figure or table carries: '' for PS-DTFE's default grids, else '_<grids>' from
    the (method, prefix) pairs of 'used' ('_dtfe', '_ps_mw', '_dtfe+ps'), then '_overlaps' for a run that
    keeps the overlapping minima. It names caches and figures, so another run never overwrites the default."""
    grids = "+".join(sorted({m if p == DEFAULT_PREFIX.get(m) else p.rstrip(".") for m, p in used}))
    return ("" if grids == "ps" else f"_{grids}") + ("_overlaps" if keep_overlaps else "")


# The measured void radii, all from ONE shell loop (pipeline.void_radii_cells) on the smoothed delta:
#   'crossing' the first up-crossing of the mean (0) of the shell-averaged delta: THE R_v
#   'delta08'  where the enclosed contrast first reaches pipeline.R_V_DELTA08 (-0.8; Sheth & van de Weygaert 2004)
#   'ridge'    the maximum of the shell-averaged delta (the compensation ridge) inside the R_v search range
R_V_DEFINITIONS = ("crossing", "delta08", "ridge")
R_V_KEYS = {"crossing": "r_v_cells", "delta08": "r_v_delta08_cells", "ridge": "r_v_ridge_cells"}


def r_v_cells(cat, definition: str = "crossing") -> np.ndarray:
    """R_v in CELLS per catalogue row under 'definition' (R_V_DEFINITIONS), float64; NaN where it is undefined and
    for every row of a catalogue that lacks the key (built before that definition existed)."""
    if definition not in R_V_KEYS:
        raise ValueError(f"R_v definition must be one of {R_V_DEFINITIONS}, got {definition!r}")
    key = R_V_KEYS[definition]
    if key not in cat:
        return np.full(len(np.asarray(cat["coords"])), np.nan)
    return np.asarray(cat[key], dtype=np.float64).reshape(-1)


def r_v_mpc(cat, definition: str = "crossing") -> np.ndarray:
    """The measured void radius R_v in Mpc per catalogue row (r_v_cells x the catalogue's own cell): by default the
    'crossing' radius (where the spherically averaged smoothed density contrast around the minimum first rises to 0);
    NaN where it has none -- and for a catalogue built before that definition existed."""
    cells = r_v_cells(cat, definition)
    if not len(cells):
        return cells
    cell = pipeline.catalog_cell_mpc(cat)
    return cells * (np.nan if cell is None else cell)


def distinct_mask(cat, sample, n_grid: int) -> np.ndarray:
    """The DISTINCT voids among those where 'sample' (bool per row) is True: pipeline.distinct_voids over every
    well-resolved void (so a void without an R_v still blocks the minima in it), then narrowed to 'sample'.
    Made when the sample is; nothing of it is cached."""
    sample = np.asarray(sample, dtype=bool)
    out = np.zeros(len(sample), dtype=bool)
    r_eff = r_eff_mpc(cat)
    rows = np.nonzero(np.asarray(cat["well_resolved"]).astype(bool) & np.isfinite(r_eff))[0]   # the claiming voids
    if rows.size and sample.any():
        cell = pipeline.catalog_cell_mpc(cat)
        r_eff_cells = r_eff[rows] / cell if cell else None               # each claims min(R_v, R_eff) (distinct_voids)
        r_v_cells = np.asarray(cat["r_v_cells"], dtype=np.float64)[rows] if "r_v_cells" in cat \
            else np.full(rows.size, np.nan)                               # a catalogue from before R_v: R_eff claims
        keep = pipeline.distinct_voids(np.asarray(cat["coords"])[rows], np.asarray(cat["delta_values"])[rows],
                                       r_v_cells, int(n_grid), r_eff_cells)
        out[rows[keep]] = True
    return out & sample


# ---------------------------------------------------------------- the exported tables ('lamina export')

# the 0/1 and the integer columns of an exported table; the others are float64
_BOOL = ("well_resolved", "deep", "distinct", "edge")
_INT = ("id", "ix", "iy", "iz")


def read_hdf5(path) -> tuple[dict, dict]:
    """(table, provenance) of an exported void table's .h5: every column its 'columns' attribute names, in that order
    (the 0/1 ones as bools), and the root attributes besides 'columns' (strings as str)."""
    import h5py
    with h5py.File(path, "r") as f:
        prov = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items() if k != "columns"}
        names = [c.decode() if isinstance(c, bytes) else str(c) for c in f.attrs["columns"]]
        table = {}
        for name in names:
            arr = f["voids"][name][()]
            table[name] = arr.astype(bool) if name in _BOOL else arr
    return table, prov


def read_csv(path) -> tuple[dict, dict]:
    """(table, provenance) of an exported void table's .csv: the '# key: value' lines before the columns' own
    '# name [unit]: description' lines (values as text), the columns by the header row as float64 (the integer and the
    0/1 ones cast back by name)."""
    text = Path(path).read_text().splitlines()
    body = [ln for ln in text if not ln.startswith("#")]
    names = body[0].split(",") if body else []
    colnames = set(names)
    prov = {}
    for line in text:
        if not line.startswith("#"):
            break
        entry = line[1:].strip()
        key = entry.split(":", 1)[0].strip()
        if ":" in entry and key not in colnames and key.split(" [", 1)[0] not in colnames:   # not a column's line
            prov[key] = entry.split(":", 1)[1].strip()
    rows = [ln.split(",") for ln in body[1:] if ln.strip()]
    raw = np.array(rows, dtype=object)
    table = {}
    for j, name in enumerate(names):
        col = raw[:, j] if len(rows) else np.zeros(0, dtype=object)
        if name in _BOOL:
            table[name] = np.array([c == "1" for c in col], dtype=bool)
        elif name in _INT:
            table[name] = np.array([int(c) for c in col], dtype=np.int64)
        else:
            table[name] = np.array([float(c) for c in col], dtype=np.float64)
    return table, prov
