"""The names, labels and defaults the figure scripts write with, without the analysis code that uses them: the void
environment's criteria and types, the R_v definitions, the grid sets' file-name tag, the profile fit's parameters, the
raw radius's step and the size function's thresholds. lamina computes with the same numbers; the modules that used to
hold these (classify, catalog, profiles, raw_radius, theory) import them from here, so each is written once."""

from __future__ import annotations

# ---- the stream count's tolerance: a cell is single-stream within it of 1 (io; lamina's kStreamTol)
STREAM_TOL = 1e-3

# ---- the void environment (classify; lamina environment)
ENV_FACTOR = 2.0            # Delta(< ENV_FACTOR x R_v) decides the type (Ceccarelli et al. 2013)
VIC_THRESHOLD = 0.0         # Delta above it: void-in-cloud (S-type); at or below: void-in-void (R-type)
TYPE_NAMES = {"R": "void-in-void", "S": "void-in-cloud"}
CRITERIA = ("velocity", "density_smoothed", "density_raw")
DEFAULT_CRITERION = "velocity"
CRITERION_LABEL = {"velocity": "mean v_r(2-3 R_v) < 0",
                   "density_smoothed": "smoothed Delta(<3 R_v) > 0",
                   "density_raw": "raw Delta(<2 R_v) > 0"}

# ---- the catalogue's radii and the grid sets (catalog)
R_V_DEFINITIONS = ("crossing", "delta08", "ridge")
# the file-name tag of the grids a void statistic was made from (plot_void_population, plot_void_environment): an
# estimator's OWN grids are named by the estimator, any other prefix by itself
DEFAULT_PREFIX = {"ps": "ps_output.", "dtfe": "output."}         # io's: an estimator's own grids


def grids_name(used) -> str:
    """'ps', 'dtfe', a --prefix ('ps_mw') or several ('dtfe+ps'): the grids of the (method, prefix) pairs of 'used'."""
    return "+".join(sorted({m if p == DEFAULT_PREFIX.get(m) else p.rstrip(".") for m, p in used}))


def output_tag(used, keep_overlaps: bool = False) -> str:
    """The tag a void-population figure or table carries: '' for PS-DTFE's default grids, else '_<grids>' from
    the (method, prefix) pairs of 'used' ('_dtfe', '_ps_mw', '_dtfe+ps'), then '_overlaps' for a run that
    keeps the overlapping minima. It names caches and figures, so another run never overwrites the default."""
    grids = grids_name(used)
    return ("" if grids == "ps" else f"_{grids}") + ("_overlaps" if keep_overlaps else "")


# ---- the stacked profiles (profiles; lamina profiles)
DEFAULT_M = 400                                                          # points per shell
HSW_PARAMS = ("delta_c", "r_s", "alpha", "beta")

# ---- the raw radius (raw_radius)
RAW_STEP_CELLS = 0.5        # radial step in cells (the raw field is cell-resolved; the crossing is interpolated)
RAW_REACH_FRAC = 0.45       # reach as a fraction of the box (N cells); the R_v search range's margin below L/2

# ---- the size function's thresholds (theory)
DELTA_V_LINEAR = -2.71        # SvdW's linear shell-crossing threshold (Sheth & van de Weygaert 2004)
DELTA_C = 1.686               # the linear collapse threshold (the void-in-cloud barrier)

# ---- the fate links' cache format (lagrangian; cache.py's prune check): 2 = descendants from the whole pool; a version-1
# link (descendants = the followed sample only) counts the matter in unfollowed minima as vanished, never served
LINK_VERSION = 2
