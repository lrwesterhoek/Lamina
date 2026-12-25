
import os
from pathlib import Path

# The snapshot->redshift ladder and the Planck cosmology below are IDENTICAL for all IllustrisTNG
# runs (same output times, same parameters), so they are simulation-independent constants here.
SNAPSHOT_TO_REDSHIFT = {
    '000': 20.05,
    '004': 10.00,
    '008': 8.01,
    '013': 6.01,
    '017': 5.00,
    '021': 4.01,
    '025': 3.01,
    '033': 2.00,
    '040': 1.50,
    '050': 1.00,
    '067': 0.50,
    '072': 0.40,
    '078': 0.30,
    '084': 0.20,
    '091': 0.10,
    '099': 0.00,
}

PANEL_SNAPSHOTS = ['000', '017', '050', '099']


def panel_snapshots(have, usual=None) -> list:
    """The snapshots of a figure that shows a few: the usual ones where all of them are among 'have' (numbers), else as
    many spread over 'have'."""
    usual = [int(s) for s in (usual or PANEL_SNAPSHOTS)]
    have = sorted({int(s) for s in have}, reverse=usual[0] > usual[-1])
    if len(have) <= len(usual) or set(usual) <= set(have):
        return [s for s in usual if s in have] if set(usual) <= set(have) else have
    return [have[round(i * (len(have) - 1) / (len(usual) - 1))] for i in range(len(usual))]

# ---- Active simulation & box geometry ---------------------------------------------------
# One simulation is analysed at a time: a script's --sim (use_sim), else LAMINA_SIM (None without either; no default). The
# constants of its box are worked out when they are first read (__getattr__, below).
from dtfelib.cli import FIGURES_ROOT, require_sim, sim_dir, smooth_mpc_env
SIMULATION = os.environ.get("LAMINA_SIM") or None

# Comoving box sizes in h-free Mpc (raw BoxSize[ckpc/h] / h / 1000). A simulation not in this table gets its
# box from a combined_*.hdf5 header on disk, else from the settings beside its grids.
SIMULATION_BOX_MPC = {
    "TNG50-3-Dark":  51.668142899320934,
    "TNG50-4-Dark":  51.668142899320934,
    "TNG100-3-Dark": 110.71744906997343,    # 75 Mpc/h / 0.6774 (CI has no snapshot to read it from)
    "TNG300-3-Dark": 302.62769412459404,
}


def _box_size_mpc(sim):
    if sim in SIMULATION_BOX_MPC:
        return SIMULATION_BOX_MPC[sim]
    import math
    from dtfelib import lamina
    root = sim_dir(sim)
    box = float(lamina.headers_table(root)["@box_mpc"]) if root.is_dir() else math.nan
    if math.isnan(box):
        raise KeyError(
            f"unknown simulation {sim!r}: no snapshot under {root} to read its box from")
    return box


FIELD_RESOLUTION = 512     # grid of the C++ field outputs; FieldSet.grid_n reads the true value per file

HUBBLE_H = 0.6774          # identical for every IllustrisTNG run (Planck 2015)
COSMOLOGY = {
    'H0': 67.74,
    'Omega_m': 0.3089,
    'Omega_Lambda': 0.6911,
    'Omega_b': 0.0486,
    'sigma8': 0.8159,
    'n_s': 0.9667,
}


# Gaussian smoothing (grid cells) for the derived-product pipeline (delta, Hessian, void catalogues, critical
# points). 10.0 is the production value; at 0 the catalogues degenerate into single-cell noise dips.
SMOOTHING_SIGMA_CELLS = 10.0

RAW_MAPS_SIGMA = 0.0

SMOOTHING_COMPARISON_SIGMAS = [5.0, 10.0, 20.0]

FOOTPRINT_SIZE = 11
# what every default figure and catalogue is made with: a run at another smoothing tags its outputs
# (dtfelib.pipeline.smoothing_tag) instead of overwriting these
PRODUCTION_SMOOTHING = (SMOOTHING_SIGMA_CELLS, FOOTPRINT_SIZE)


def footprint_for(sigma_cells):
    """The minima finder's footprint for a smoothing length in cells: the odd number of cells nearest 1.1 sigma
    (11 at the production 10), at least 3 -- so a smoothing fixed in Mpc finds minima in the same PHYSICAL window
    in every box (a fixed 11 cells is 3 sigma at TNG300's 3.66-cell 2.16 Mpc and suppresses minima TNG100 keeps)."""
    return max(3, 2 * int(round((1.1 * float(sigma_cells) - 1.0) / 2.0)) + 1)


# A smoothing length FIXED IN Mpc: LAMINA_SMOOTH_MPC (dtfelib.cli.smooth_mpc_env) smooths every box at the same
# physical scale, and the footprint follows it (footprint_for): both are constants of the box then. For the void scripts
# and 'analyze.py export'; analyze.py compute/plot/all refuse to run under it. The cells are rounded to 1e-9 so that
# 10 x CELL_SIZE gives exactly 10.0 cells and the production caches.
_OF_THE_BOX = ("BOX_SIZE", "CELL_SIZE", "SMOOTHING_SIGMA_MPC")
_SMOOTH_MPC_ENV = smooth_mpc_env()
if _SMOOTH_MPC_ENV:
    del SMOOTHING_SIGMA_CELLS, FOOTPRINT_SIZE
    _OF_THE_BOX += ("SMOOTHING_SIGMA_CELLS", "FOOTPRINT_SIZE")


def use_sim(sim: str) -> None:
    """Make 'sim' this process's simulation, whatever LAMINA_SIM names (cli.new_parser, for --sim): the constants of the
    box are its own from here on."""
    global SIMULATION
    if sim != SIMULATION:
        SIMULATION = sim
        for name in _OF_THE_BOX:
            globals().pop(name, None)


# The cross-box comparison's common smoothing length in Mpc: 10.0002 TNG100-3-Dark cells (110.7 Mpc / 512).
# ONE number every Python user imports: it names cache namespaces, so 2.16 next to 2.1625 would make a
# second, unreachable namespace.
CROSSBOX_SMOOTHING_MPC = 2.1625

GRADIENT_THRESHOLD = 0.1

DEEP_VOID_THRESHOLD = -0.1
# The ellipsoid fit's resolution gate (a void's well_resolved flag) as RULES in the field's own scales; in Mpc
# only at call time (dtfelib.pipeline.ellipsoid_cuts_mpc), so a script's --smooth reaches it. The semi-axes
# are curvature lengths of the smoothed field and grow with the smoothing, so a fixed Mpc gate does not transfer.
# Box clause: a semi-axis beyond L/2 overlaps its own periodic image (inert at sigma = 10 cells).
ELLIPSOID_CUT_RULES = {
    'min_axis_cells': 1.0,
    'max_axis_sigma': 10.0,
    'max_axis_box_frac': 0.5,
    'max_axis_ratio': 10.0,
}
# The void sample gate, LAMINA_VOID_GATE: 'none' (default) = the gate above without its max-axis clauses, so the samples
# hold voids of any size; 'ellipsoid' = the whole gate, which leaves out the largest voids (a semi-axis 2 / sqrt(eigenvalue)
# above 10 sigma; outputs tagged 'gateellipsoid').
VOID_GATE = (os.environ.get('LAMINA_VOID_GATE') or 'none').strip().lower()
if VOID_GATE not in ('none', 'ellipsoid'):
    raise ValueError(f"LAMINA_VOID_GATE must be 'none' or 'ellipsoid', got {os.environ.get('LAMINA_VOID_GATE')!r}")

CORRELATION_MAX_SEP = None
CORRELATION_YLIM = 0.75

CORRELATION_N_EVAL = 60
CORRELATION_MIN_PAIRS = 20
CORRELATION_N_PERMUTATIONS = 1000
CORRELATION_BAND_PERCENTILES = (2.5, 97.5)
CORRELATION_M_YLIM = 0.2
CORRELATION_SEED = 42

# Draw the shaded central-95% (2.5-97.5 percentile) Monte-Carlo null envelopes on the correlation / alignment /
# profile plots. Off by default; the null statistics are reported regardless.
SHOW_NULL_BANDS = False

# plot_phi_delta: a potential maximum counts as in a void when within EXTREMA_MATCH_RV times that void's own radius R_v
# of its centre (lamina phi-voids --match-rv). EXTREMA_MATCH_DISTANCE_CELLS, when set, brings back the old rule: the
# nearest void centre within that many grid cells (11 was used; a different distance in Mpc at each grid size).
EXTREMA_MATCH_RV = 1.0
EXTREMA_MATCH_DISTANCE_CELLS = None
EXTREMA_NULL_DRAWS = 1000

PHI_PROFILE_RMAX_MPC = 20.0
PHI_PROFILE_NBINS = 30

SHEAR_MAPS_SIGMA = 1.0


def correlation_max_sep():
    if CORRELATION_MAX_SEP is not None:
        return float(CORRELATION_MAX_SEP)
    return float(3 ** 0.5 / 2 * _box_size_mpc(require_sim(SIMULATION)))

VOID_EIGENVALUE_CRITERION = 'trace'


_PYTHON_DIR = Path(__file__).resolve().parents[1]     # python/ (this file is python/dtfelib/config.py)

LOCAL_FIGURES_ROOT = str(FIGURES_ROOT)     # dtfelib.cli: LAMINA_FIGURES_ROOT, else python/figures

ANALYSIS_DIRS = {
    'dtfe': 'dtfe_analysis',
    'veldiv': 'veldiv_density_analysis',
    'critical_points': 'critical_point_analysis',
    'eigenvalues': 'eigenvalue_analysis',
    'shear': 'shear_analysis',
    'void_analysis': 'void_analysis',
    'void_shapes': 'void_shape_analysis',
    'ellipses': 'void_analysis_plots',
    'correlation': 'correlation_analysis',
    'alignment': 'alignment_analysis',
    'tidal': 'tidal_correlation',
    'extrema': 'extrema_correlation',
}


def figures_path(analysis_key, sim=None, grids=None):
    """The folder of one analysis's figures under the figure root (LOCAL_FIGURES_ROOT, read at call time), with 'sim'
    and 'grids' (cli.grids_read) in their own folders there, so another estimator's figures stay beside them:
    ANALYSIS_DIRS' name for a known key, else the key itself."""
    return "/".join(p for p in (LOCAL_FIGURES_ROOT, sim, grids, ANALYSIS_DIRS.get(analysis_key, analysis_key)) if p)


# Data location: dtfelib.cli (LAMINA_DATA_ROOT, required: require_data_root; the simulation from LAMINA_SIM); every
# plot script can also give them per run with --data-root / --sim.

# LAMINA_ANALYSIS_CACHE moves the derived-product caches (python/cache) elsewhere, e.g. off a cloud-synced folder.
# A persistent per-user setting does the same: the one line of cache_setting_file() (~/.config/lamina/cache_dir; the
# Python launcher's ~/.config/dtfe/cache_dir is still read while the new one is absent), written by
# 'analyze.py cache --move DIR'. Order: the variable, then the setting, then python/cache.
DEFAULT_CACHE_DIR = _PYTHON_DIR / 'cache'


def cache_setting_file():
    """The per-user file holding the cache folder (one line; read at config import, after LAMINA_ANALYSIS_CACHE).
    $XDG_CONFIG_HOME/lamina/cache_dir, else ~/.config/lamina/cache_dir -- read at call time, so a test can point it
    at a temp folder. The setting is written here."""
    return _config_home() / 'lamina' / 'cache_dir'


def _config_home():
    return Path(os.path.expanduser(os.environ.get('XDG_CONFIG_HOME') or os.path.join('~', '.config')))


def read_setting_file():
    """The setting file that is read: cache_setting_file() when it exists, else the Python launcher's
    <config>/dtfe/cache_dir when that exists, else cache_setting_file(). lamina's jobs_find.cc does the same."""
    new, old = cache_setting_file(), _config_home() / 'dtfe' / 'cache_dir'
    return old if not new.exists() and old.exists() else new


def read_cache_setting(path=None):
    """The folder the setting names (~ expanded), or None: no file, an empty or relative line, or unreadable (a
    broken setting must not stop every script: the default is used and the setting can be rewritten)."""
    try:
        line = Path(read_setting_file() if path is None else path).read_text().strip().splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    d = Path(os.path.expanduser(line[0].strip())) if line and line[0].strip() else None
    return d if d is not None and d.is_absolute() else None


def write_cache_setting(folder, path=None):
    """Record 'folder' as the cache folder (atomically: a temp file renamed over the setting). Returns the file."""
    f = Path(cache_setting_file() if path is None else path)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(str(Path(os.path.expanduser(str(folder))).resolve()) + "\n")
    os.replace(tmp, f)
    return f


def _cache_dir_and_source():
    if os.environ.get('LAMINA_ANALYSIS_CACHE'):
        return Path(os.path.expanduser(os.environ['LAMINA_ANALYSIS_CACHE'])), 'LAMINA_ANALYSIS_CACHE'
    d = read_cache_setting()
    if d is not None:
        return d, f"the setting in {read_setting_file()}"
    return DEFAULT_CACHE_DIR, 'default'


CACHE_DIR, CACHE_DIR_SOURCE = _cache_dir_and_source()


ICLOUD_MARKER = os.path.join('Mobile Documents', 'com~apple~CloudDocs')


def in_icloud(path):
    """Whether 'path' lies in iCloud Drive (~/Library/Mobile Documents/com~apple~CloudDocs/...): synced, so a
    cache of gigabytes there is uploaded on every rebuild and may be evicted to the cloud."""
    return ICLOUD_MARKER in str(Path(os.path.expanduser(str(path))).resolve())


def legacy_cache_dir():
    """The folder the Python launcher kept its caches in, when it exists (a cache built there keeps being used):
    ~/Library/Caches/DTFE on macOS; $XDG_CACHE_HOME/dtfe, ~/.cache/dtfe or ~/.cache/DTFE elsewhere. Else None.
    lamina's util.cc legacy_cache_dir -- keep the two in step."""
    import sys
    if sys.platform == 'darwin':
        found = [Path.home() / 'Library' / 'Caches' / 'DTFE']
    else:
        found = [Path(os.environ['XDG_CACHE_HOME']) / 'dtfe'] if os.environ.get('XDG_CACHE_HOME') else []
        found += [Path.home() / '.cache' / 'dtfe', Path.home() / '.cache' / 'DTFE']
    return next((d for d in found if d.is_dir()), None)


def lamina_cache_root():
    """lamina's own cache folder (util.cc cache_root): LAMINA_CACHE_DIR, else ~/Library/Caches/lamina on macOS,
    $XDG_CACHE_HOME/lamina or ~/.cache/lamina elsewhere."""
    import sys
    if os.environ.get('LAMINA_CACHE_DIR'):
        return Path(os.environ['LAMINA_CACHE_DIR'])
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Caches' / 'lamina'
    return Path(os.path.expanduser(os.environ.get('XDG_CACHE_HOME') or os.path.join('~', '.cache'))) / 'lamina'


def local_cache_dir():
    """Where a cache outside the repository goes by default (never synced, never backed up by Time Machine): the
    Python launcher's folder while it exists (legacy_cache_dir), else lamina's own (lamina_cache_root)."""
    return legacy_cache_dir() or lamina_cache_root()


def icloud_cache_offer(repo_root=None, cache_dir=None):
    """The folder to offer for the caches (local_cache_dir) when the repository sits in iCloud Drive AND the cache
    is still inside it (the setup's question); None when there is nothing to offer: the repository is
    not synced, or the cache already lives elsewhere (LAMINA_ANALYSIS_CACHE or the setting)."""
    repo = Path(_PYTHON_DIR.parent if repo_root is None else repo_root)
    cache = Path(CACHE_DIR if cache_dir is None else cache_dir)
    if not in_icloud(repo) or not in_icloud(cache):
        return None
    return local_cache_dir()


PERCENTILE_CLIP = (0.5, 99.5)

SYMLOG_LINTHRESH_FRAC = 0.02
SYMLOG_LINTHRESH_OVERRIDES = {'delta': 0.1}

FIELD_KINDS = {
    'density': 'positive',
    'shear': 'positive',
    'delta': 'signed_centered',
    'divergence': 'signed_linear',
    'residual': 'signed_linear',
    'potential': 'signed',
    'eigenvalue': 'signed',
    'velocity': 'positive',
    'triaxiality': 'bounded',
    'probability': 'bounded',
}

FIELD_LIMITS = {
    'density': None,
    'shear': None,
    'delta': None,
    'divergence': None,
    'residual': None,
    'potential': None,
    'eigenvalue': None,
    'velocity': None,
    'triaxiality': (0.0, 1.0),
    'probability': (0.0, 1.0),
}

AXIS_UNITS = "Mpc"
VELOCITY_UNITS = "km/s"
DPI = 300                   # every figure (dtfelib.figures.save_figure's default)

FIGURE_FORMATS = ("png", "pdf")     # every figure is written as each of these (save_figure)
SHOW_TITLES = True          # the title line over each figure (False: none, for a paper with captions)

# the density slice maps' colour range in rho/rho_bar, the same for both estimators so DTFE and PS-DTFE
# panels compare side by side (None for either end: the slice's own range); shared by plot_DTFE.py and
# plot_PS_DTFE.py
DENSITY_MAP_RANGE = (1e-1, 1e4)

SLICE_PLANES = {
    0: {'name': 'yz_plane', 'axis_labels': ('y', 'z'), 'axes': (1, 2)},
    1: {'name': 'xz_plane', 'axis_labels': ('x', 'z'), 'axes': (0, 2)},
    2: {'name': 'xy_plane', 'axis_labels': ('x', 'y'), 'axes': (0, 1)},
}

def snapshot_items():
    return sorted(SNAPSHOT_TO_REDSHIFT.items(), key=lambda kv: -kv[1])


def get_redshift(snapshot_id):
    return SNAPSHOT_TO_REDSHIFT.get(snapshot_id)


def verify_snapshot_redshifts(base_dir=None, tolerance=0.02):
    """(snap, z in SNAPSHOT_TO_REDSHIFT, z in its snapdir's header) for every snapshot on disk whose header disagrees
    by more than 'tolerance' (the headers read by 'lamina redshifts')."""
    import math
    from dtfelib import lamina
    base = Path(base_dir) if base_dir else sim_dir(require_sim(SIMULATION))
    if not base.is_dir():
        return []
    t = lamina.headers_table(base)
    on_disk = {int(s): float(z) for s, z in zip(t["header_snaps"], t["header_redshift"])}
    mismatches = []
    for snap, z_cfg in SNAPSHOT_TO_REDSHIFT.items():
        z_hdr = on_disk.get(int(snap), math.nan)        # NaN: no header to check against
        if abs(z_hdr - z_cfg) > tolerance:
            mismatches.append((snap, z_cfg, z_hdr))
    return mismatches


def __getattr__(name):
    """A constant of the simulation's box, worked out when it is first read and kept until use_sim names another one.
    NoSimulation without a simulation: there is no default box."""
    if name not in _OF_THE_BOX:
        raise AttributeError(f"module 'dtfelib.config' has no attribute {name!r}")
    from dtfelib import config as own           # (a missing constant is looked up here only through the module)
    if name == "BOX_SIZE":
        value = _box_size_mpc(require_sim(SIMULATION))
    elif name == "CELL_SIZE":
        value = own.BOX_SIZE / FIELD_RESOLUTION
    elif name == "SMOOTHING_SIGMA_CELLS":
        value = round(float(_SMOOTH_MPC_ENV) / own.CELL_SIZE, 9)
    elif name == "FOOTPRINT_SIZE":
        value = footprint_for(own.SMOOTHING_SIGMA_CELLS)
    else:
        value = own.SMOOTHING_SIGMA_CELLS * own.CELL_SIZE
    globals()[name] = value
    return value
