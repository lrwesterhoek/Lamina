"""The settings every script shares, with no analysis in them: the void smoothing (--smooth / --smooth-mpc, the
tag that keeps a non-default run's files apart), the void gate and its cuts in Mpc, the cache namespace, and the
cross-epoch colour limits analyze.py compute records. Plain Python: the plot scripts import it beside config, cli,
figures and lamina, and never the analysis modules (lamina computes every number they draw)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from . import config
from .cli import require_sim


def set_smoothing(cells: float | None = None, mpc: float | None = None) -> float:
    """Set the smoothing length for this process: in cells (--smooth: the footprint stays the PRODUCTION one) or in
    Mpc (--smooth-mpc: the same physical scale in every box, the footprint following it, config.footprint_for).
    Keeps config.SMOOTHING_SIGMA_MPC in step. Returns sigma in cells; neither given (or <= 0): nothing changes."""
    if cells and mpc:
        raise ValueError("give the smoothing in cells or in Mpc, not both")
    if mpc and float(mpc) > 0:
        config.SMOOTHING_SIGMA_CELLS = round(float(mpc) / float(config.CELL_SIZE), 9)
        config.FOOTPRINT_SIZE = config.footprint_for(config.SMOOTHING_SIGMA_CELLS)
    elif cells and float(cells) > 0:
        config.SMOOTHING_SIGMA_CELLS = float(cells)
        config.FOOTPRINT_SIZE = int(config.PRODUCTION_SMOOTHING[1])     # cells: the production footprint, whatever was set
    config.SMOOTHING_SIGMA_MPC = float(config.SMOOTHING_SIGMA_CELLS) * float(config.CELL_SIZE)
    return config.SMOOTHING_SIGMA_CELLS


def add_smoothing_mpc_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The void scripts' --smooth-mpc (beside make_parser's --smooth in cells)."""
    parser.add_argument("--smooth-mpc", type=float, default=0.0, metavar="MPC",
                        help="the voids' smoothing in Mpc, instead of cells")


def apply_smoothing_args(args: argparse.Namespace) -> float:
    """A void script's --smooth (cells) or --smooth-mpc into set_smoothing, said when it changes anything."""
    cells, mpc = getattr(args, "smooth", 0.0) or 0.0, getattr(args, "smooth_mpc", 0.0) or 0.0
    if cells > 0 and mpc > 0:
        raise SystemExit("give --smooth (cells) or --smooth-mpc, not both")
    if cells > 0 or mpc > 0:
        set_smoothing(cells=cells or None, mpc=mpc or None)
        print(f"smoothing: {config.SMOOTHING_SIGMA_CELLS:g} cells = {config.SMOOTHING_SIGMA_MPC:.3g} Mpc")
    return config.SMOOTHING_SIGMA_CELLS


def smoothing_tag() -> str:
    """'' at the production smoothing (config.PRODUCTION_SMOOTHING), else a tag for file and folder names
    ('s2.1625Mpc_f5') so a --smooth / --smooth-mpc run never overwrites the default products. Six significant
    digits, so 2.16 and 2.1625 Mpc stay distinct. A non-default void gate adds 'gateellipsoid'."""
    parts = []
    sig0, fp0 = config.PRODUCTION_SMOOTHING
    if (float(config.SMOOTHING_SIGMA_CELLS), int(config.FOOTPRINT_SIZE)) != (float(sig0), int(fp0)):
        parts.append(f"s{smoothing_length_mpc():.6g}Mpc_f{int(config.FOOTPRINT_SIZE)}")
    if void_gate() != VOID_GATES[0]:
        parts.append(f"gate{void_gate()}")
    return "_".join(parts)


def smoothing_length_mpc() -> float:
    """The smoothing length sigma in Mpc as set NOW (config.SMOOTHING_SIGMA_CELLS x CELL_SIZE; a script's --smooth
    changes it after import) -- the unit of the void cut, the profile bins, the abundance radii and the skeleton's
    cut-out. sigma = 0 (no smoothing: an r512_s0 cache exists) counts as ONE cell, so none of them collapses to 0."""
    return max(float(config.SMOOTHING_SIGMA_CELLS), 1.0) * float(config.CELL_SIZE)


def ellipsoid_cuts_mpc() -> dict[str, float]:
    """config.ELLIPSOID_CUT_RULES in Mpc for the current simulation and smoothing, read at CALL time (the plot
    scripts' --smooth sets config.SMOOTHING_SIGMA_CELLS after import, so an import-time value would hold the
    gate at 100 cells): min_axis_mpc = rule x cell, max_axis_mpc = min(rule x sigma, rule x box), the ratio."""
    r, cell = config.ELLIPSOID_CUT_RULES, float(config.CELL_SIZE)
    return {'min_axis_mpc': float(r['min_axis_cells']) * cell,
            'max_axis_mpc': min(float(r['max_axis_sigma']) * smoothing_length_mpc(),
                                float(r['max_axis_box_frac']) * float(config.BOX_SIZE)),
            'max_axis_ratio': float(r['max_axis_ratio'])}


VOID_GATES = ('none', 'ellipsoid')      # the default first


def void_gate() -> str:
    """The void sample gate for this process (config.VOID_GATE, LAMINA_VOID_GATE): 'none' (default: voids
    of any size) or 'ellipsoid' (well_resolved is the whole ellipsoid cut, its max-axis clause too). Read at call time."""
    g = str(getattr(config, 'VOID_GATE', '') or VOID_GATES[0]).strip().lower()
    if g not in VOID_GATES:
        raise ValueError(f"LAMINA_VOID_GATE must be one of {VOID_GATES}, got {g!r}")
    return g


def gate_cuts_mpc() -> dict[str, float]:
    """The cuts the returned catalogue's well_resolved is taken with under void_gate(): ellipsoid_cuts_mpc(), with
    max_axis_mpc = inf under 'none'."""
    cuts = ellipsoid_cuts_mpc()
    if void_gate() == 'none':
        cuts['max_axis_mpc'] = float('inf')
    return cuts


def _param_hash():
    return (f"r{config.FIELD_RESOLUTION}_s{config.SMOOTHING_SIGMA_CELLS:g}"
            f"_f{config.FOOTPRINT_SIZE}_{config.VOID_EIGENVALUE_CRITERION}"
            f"_g{config.GRADIENT_THRESHOLD:g}_v2")


def cache_dir() -> Path:
    """This process's cache namespace, config.CACHE_DIR / _param_hash() (resolution, smoothing, footprint, criterion,
    gradient threshold, format version), made when it is not there yet."""
    d = Path(config.CACHE_DIR) / _param_hash()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _limits_path(sim=None):
    # one file PER SIMULATION: cache_dir() is hashed on the parameters only, so with one global file
    # compute runs for two simulations would max-merge, a TNG300 series getting
    # the TNG50 amplitudes (sigma is in cells: a different Mpc smoothing, a different scale)
    return cache_dir() / f'global_limits_{require_sim(sim)}.json'


def save_global_limits(limits: dict, sim: str | None = None) -> None:
    """Write the cross-epoch colour limits {field: amplitude} of 'sim' (default LAMINA_SIM) into its
    global_limits_<sim>.json in the cache namespace (record_limits writes them; series_vmax reads them)."""
    with open(_limits_path(sim), 'w') as f:
        json.dump(limits, f, indent=2)


def _snapshot_limits_path(sim=None):
    return cache_dir() / f'snapshot_limits_{require_sim(sim)}.json'


def load_snapshot_limits(sim: str | None = None) -> dict:
    """{snapshot id ('099'): {field: amplitude}} -- what analyze.py compute measured per snapshot of
    'sim' (default: the LAMINA_SIM simulation)."""
    p = _snapshot_limits_path(sim)
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def canonical_snapshot_id(snap: int | str) -> str:
    """'99', 99, '099' -> '099' (config.SNAPSHOT_TO_REDSHIFT's keys); other text unchanged."""
    s = str(snap)
    return f"{int(s):03d}" if s.isdigit() else s


def limits_name(sim: str, method: str | None = "auto", prefix: str | None = None) -> str:
    """The 'sim' of the limits below for grids asked for by name (standard DTFE's, a --prefix): kept apart from the usual."""
    return f"{sim}_{str(prefix).rstrip('.')}" if prefix else f"{sim}_dtfe" if method == "dtfe" else sim


def record_limits(updates: dict | None, canonical=None, sim: str | None = None) -> tuple:
    """analyze.py compute's bookkeeping. 'updates' = {snapshot: {field: amplitude}} for the snapshots just computed
    of 'sim' (default LAMINA_SIM), merged into the per-snapshot store; the global limits are the MAXIMUM over every
    stored snapshot, not one run. Returns (limits, covered, missing): the limits written (None if nothing computed)."""
    canonical = [canonical_snapshot_id(s) for s in (canonical if canonical is not None
                                                     else config.SNAPSHOT_TO_REDSHIFT)]
    store = load_snapshot_limits(sim)
    for snap, amp in (updates or {}).items():
        vals = {k: float(v) for k, v in amp.items() if v is not None and math.isfinite(v)}
        if vals:
            store[canonical_snapshot_id(snap)] = vals
    covered = [s for s in canonical if s in store]
    missing = [s for s in canonical if s not in store]
    if not updates:
        return None, covered, missing
    with open(_snapshot_limits_path(sim), 'w') as f:
        json.dump(store, f, indent=2)
    limits = {}
    for s in covered:
        for field, v in store[s].items():
            limits[field] = max(limits.get(field, v), v)
    save_global_limits(limits, sim)
    return limits, covered, missing


def load_global_limits(sim: str | None = None) -> dict:
    """The cross-epoch colour limits {field: amplitude} recorded for 'sim' (default LAMINA_SIM); {} before any compute."""
    p = _limits_path(sim)
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def series_vmax(field: str, fallback_data=None, sim: str | None = None) -> float | None:
    """The cross-epoch colour amplitude of 'field' for simulation 'sim' (default LAMINA_SIM): a fixed
    config.FIELD_LIMITS entry, else what analyze.py compute recorded for that simulation, else the
    robust maximum of 'fallback_data' (None without it)."""
    fixed = config.FIELD_LIMITS.get(field)
    if fixed is not None:
        return float(fixed)
    gl = load_global_limits(sim)
    if field in gl and gl[field] is not None:
        v = gl[field]
        return float(v if not isinstance(v, (list, tuple)) else v[1])
    from . import figures as style
    return style.robust_vmax(fallback_data) if fallback_data is not None else None
