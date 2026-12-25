"""Shared command-line interface for analysis/plot scripts.

Every script gains the same flags (--sim or LAMINA_SIM, --snap, --estimator, --smooth, ...) from make_parser();
lamina reads the grids they name."""

from __future__ import annotations

import argparse
import numbers
import os
import re
from pathlib import Path


# Same environment variables as lamina run: LAMINA_DATA_ROOT / LAMINA_SIM. Neither has a default: the data
# root is read where data is needed (require_data_root), never at import, so every module imports without it.
# sim_dir() resolves both layouts under it: flat <root>/<sim>, or per family <root>/TNG100/TNG100-3-Dark.
NO_DATA_ROOT = "no data folder: set LAMINA_DATA_ROOT to the folder that holds the simulations"


class NoSimulation(ValueError):
    """No simulation was named: there is no default, a run gives --sim NAME or LAMINA_SIM=NAME."""


class NoDataRoot(ValueError):
    """No data root was named: there is no default, a run sets LAMINA_DATA_ROOT (or gives a script's --data-root)."""


_data_root_override = None          # use_data_root(): a script's --data-root for every helper of this process


def require_data_root(root=None) -> Path:
    """The folder that holds the simulations: 'root' when given, else the one use_data_root() set for this process,
    else $LAMINA_DATA_ROOT (~ expanded). There is no default; without any of them this raises NoDataRoot."""
    if root:
        return Path(root).expanduser()
    if _data_root_override is not None:
        return _data_root_override
    env = os.environ.get("LAMINA_DATA_ROOT")
    if env:
        return Path(env).expanduser()
    raise NoDataRoot(NO_DATA_ROOT)


def require_sim(sim: str | None = None) -> str:
    """The simulation to work on: 'sim' when given, else $LAMINA_SIM. There is no default; without either this raises
    NoSimulation, naming both ways to give one and the simulations found under the data root (when one is set)."""
    sim = sim or os.environ.get("LAMINA_SIM")
    if sim:
        return sim
    try:
        root = require_data_root()
        found = find_sims(root) if root.is_dir() else []
    except (NoDataRoot, OSError):
        root, found = None, []
    raise NoSimulation("no simulation given: pass --sim NAME or set LAMINA_SIM=NAME"
                       + (f" (under {root}: {', '.join(found)})" if found else ""))


# Where every figure goes (config.LOCAL_FIGURES_ROOT): LAMINA_FIGURES_ROOT, else python/figures (git-ignored).
# Not derived from the data root, so the launcher and its scripts look in the same place.
FIGURES_ROOT = Path(os.environ.get("LAMINA_FIGURES_ROOT") or Path(__file__).resolve().parents[1] / "figures")
DEFAULT_SNAP = 99


def sim_dir(sim: str, root=None) -> Path:
    """Directory of simulation `sim` under `root` (default require_data_root()), flat <root>/<sim> or per family
    <root>/<family>/<sim> (family = the name up to its first '-'). An existing directory wins; a new one goes
    into its family folder when that exists. Mirrors lamina run's sim_dir and scripts/config.sh's."""
    root = require_data_root(root)
    flat = root / sim
    family = root / sim.split("-", 1)[0]
    if flat.is_dir():
        return flat
    if family != flat and family.is_dir():
        return family / sim
    return flat


def snapdir_path(sim: str, snap, root=None) -> Path:
    """The folder of snapshot 'snap' of simulation 'sim': sim_dir(sim, root) / 'snapdir_NNN'. An integer is
    zero-padded to three digits (99 -> snapdir_099); a string is used as given (config's ladder keys are already
    '099'). 'root' as sim_dir: None = require_data_root()."""
    name = f"snapdir_{snap:03d}" if isinstance(snap, numbers.Integral) else f"snapdir_{snap}"
    return sim_dir(sim, root) / name


def snapshot_ladder(sim: str, root=None, require=None) -> list[int]:
    """The snapshot numbers of 'sim' on disk, ascending: every snapdir_NNN under sim_dir(sim, root) (an entry
    whose part after 'snapdir_' is not a number is no snapshot and is left out). 'require' narrows it: a glob
    pattern the snapdir must hold a match of (e.g. 'combined_*.hdf5'), or a callable(snapdir) -> bool."""
    out = set()
    for d in sim_dir(sim, root).glob("snapdir_*"):
        part = d.name.split("_")[1]
        if not part.isdigit():
            continue
        if require is not None and not (require(d) if callable(require) else any(d.glob(require))):
            continue
        out.add(int(part))
    return sorted(out)


def use_data_root(root) -> Path | None:
    """Make `root` this process's data root, for every dtfelib helper not handed a root explicitly.
    require_data_root() reads it at call time. None clears it: LAMINA_DATA_ROOT applies again.
    Returns the root now in force, None when none is."""
    global _data_root_override
    _data_root_override = Path(root).expanduser() if root else None
    try:
        return require_data_root()
    except NoDataRoot:
        return None


def find_sims(root=None, pattern: str = "snapdir_*") -> list[str]:
    """Names of the simulations under `root` (default require_data_root()), in either layout, whose
    directory contains something matching `pattern` (e.g. 'snapdir_*/combined_*.hdf5')."""
    root = require_data_root(root)
    if not root.is_dir():
        return []
    names = set()
    for d in list(root.iterdir()) + [c for f in root.iterdir() if f.is_dir() for c in f.iterdir()]:
        if d.is_dir() and any(d.glob(pattern)):
            names.add(d.name)
    return sorted(names)


class _Parser(argparse.ArgumentParser):
    """Its --sim and --data-root, once read, are this process's (config.use_sim, use_data_root): the box, its cells and the
    smoothing in them are those of the simulation asked for, whatever LAMINA_SIM names."""

    def parse_known_args(self, args=None, namespace=None):
        args, rest = super().parse_known_args(args, namespace)
        if getattr(args, "data_root", None):
            use_data_root(args.data_root)
        if getattr(args, "sim", None):
            from . import config
            config.use_sim(args.sim)
        return args, rest


def new_parser(**kw) -> argparse.ArgumentParser:
    """The ArgumentParser every python CLI starts from (make_parser too): allow_abbrev=False, so no option name is
    ever guessed from a prefix: a guess would make a prefix a silent second spelling of an option for good, and an
    option added later could change what an abbreviation meant."""
    kw.setdefault("allow_abbrev", False)
    return _Parser(**kw)


class _ListAction(argparse.Action):
    """A space-separated list option: every value converted to 'kind' (a value it refuses is the parser's
    error); with 'count', exactly that many values."""

    def __init__(self, option_strings, dest, kind=str, count=None, **kw):
        super().__init__(option_strings, dest, **kw)
        self.kind, self.count = kind, count

    def __call__(self, parser, namespace, values, option_string=None):
        out = []
        for v in (values if isinstance(values, list) else [values]):
            v = v.strip()
            if not v:
                continue
            try:
                out.append(self.kind(v))
            except (TypeError, ValueError):
                raise argparse.ArgumentError(self, f"invalid {getattr(self.kind, '__name__', 'list')} value: {v!r}")
        if self.count is not None and len(out) != self.count:
            raise argparse.ArgumentError(self, f"expected {self.count} values, got {len(out)}")
        setattr(namespace, self.dest, out)


def add_list_arg(parser, *names: str, kind=str, nargs: str | int = "+", count: int | None = None,
                 **kw) -> argparse.Action:
    """Register a space-separated list option ('--snaps 0 4 17'; nargs '+' by default) whose values are converted to
    'kind'. 'count': exactly that many values (taken as nargs '+'; the action counts them and says how many it got)."""
    return parser.add_argument(*names, action=_ListAction, kind=kind, nargs="+" if count else nargs, count=count, **kw)


def choice_type(flag: str, choices, internal: dict | None = None):
    """An argparse 'type' for an option whose values are 'choices'; 'internal' maps a value to the name the script
    uses inside (npz keys, figure tags: --criterion density-raw is 'density_raw' there), by default the value itself.
    Give the parser metavar='{a,b,c}' (argparse's own choices list would hold the internal names)."""
    internal = dict(internal or {})

    def convert(text: str):
        if text not in choices:
            raise argparse.ArgumentTypeError(f"invalid choice: {text!r} (choose from {', '.join(choices)})")
        return internal.get(text, text)
    convert.__name__ = flag.lstrip("-")
    return convert


# The void scripts' smoothing length fixed in Mpc, from the environment (the flag is --smooth-mpc). One reader
# -- config.py at import, the cache inventory --, and the name for whoever strips it from a child's environment (the
# Explore void outlines, plot_void_crossbox's workers: their smoothing is the command line's, never the shell's).
SMOOTH_MPC_ENV = "LAMINA_SMOOTH_MPC"
SMOOTH_MPC_ENV_NAMES = (SMOOTH_MPC_ENV,)     # that one name as a tuple (the Explore void outlines strip each)


def smooth_mpc_env(environ=None) -> str:
    """The smoothing in Mpc the environment fixes, as text: LAMINA_SMOOTH_MPC; '' when it is not set (an empty value
    is unset)."""
    env = os.environ if environ is None else environ
    return env.get(SMOOTH_MPC_ENV, "")


def add_sim_arg(parser: argparse.ArgumentParser, help: str | None = None) -> argparse.Action:
    """Register '--sim NAME' the way every script takes it: required unless LAMINA_SIM is set, which is then its
    default (require_sim's rule: there is no default simulation). Returns the action."""
    env_sim = os.environ.get("LAMINA_SIM")
    return parser.add_argument("--sim", default=env_sim, required=not env_sim, help=help)


ESTIMATORS = ("auto", "ps", "dtfe")


def add_estimator_arg(parser: argparse.ArgumentParser, choices=ESTIMATORS, default: str = "auto",
                      help: str = "the grids to read: PS-DTFE, standard DTFE, or auto: what there is") -> argparse.Action:
    """Register '--estimator {auto,ps,dtfe}' (args.method: FieldSet's keyword, the name every script reads). The
    values match the drivers (run_ps_dtfe.sh / run_dtfe.sh) and the binaries (PS-DTFE / DTFE)."""
    return parser.add_argument("--estimator", dest="method", choices=choices, default=default, help=help)


def make_parser(description: str = "", snap_default: int | None = DEFAULT_SNAP,
                snap_help: str | None = None, snap_option: str = "--snap") -> argparse.ArgumentParser:
    """The parser every figure script starts from: --data-root, --sim (add_sim_arg), --snap, --estimator, --prefix,
    --raw and --smooth. snap_default / snap_help set a series script's --snap; snap_option renames it where the
    snapshot means something more particular (always args.snap). No abbreviation is guessed (new_parser)."""
    p = new_parser(description=description)
    p.add_argument("--data-root", type=Path, default=None,
                   help="the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
    add_sim_arg(p, help="the simulation (default: LAMINA_SIM)")
    p.add_argument(snap_option, dest="snap", type=int, default=snap_default,
                   help=snap_help if snap_help is not None else f"snapshot number (default {snap_default})")
    add_estimator_arg(p)
    p.add_argument("--prefix", default=None,
                   help="another output prefix of the grids, such as ps_mw")
    p.add_argument("--raw", action="store_true",
                   help="the unaveraged fields")
    p.add_argument("--smooth", type=float, default=0.0,
                   help="Gaussian smoothing, in grid cells (default 0)")
    return p


def grids_read(args, snaps=None, uses=()) -> str:
    """The name of the grids a run over 'snaps' (default --snap, else config's ladder) reads, for its figures' folder
    (names.grids_name): --prefix's or --estimator's; with 'auto' the ones lamina takes in each snapshot, 'ps' when there
    are none. 'uses': those of "raw" and "smooth" the script heeds, whose figures then have a folder of their own."""
    from . import config, lamina, names
    if uses:
        return grids_read(args, snaps) + ("_raw" if "raw" in uses and args.raw else "") \
            + (f"_smooth{args.smooth:g}cells" if "smooth" in uses and args.smooth > 0 else "")
    if args.prefix:
        return names.grids_name([("dtfe" if args.method == "dtfe" else "ps", str(args.prefix).rstrip(".") + ".")])
    if args.method != "auto":
        return args.method
    if snaps is None:
        snaps = config.SNAPSHOT_TO_REDSHIFT if args.snap is None else [args.snap]
    found = (next((m for m in ("ps", "dtfe") if lamina.has_grids(args.sim, s, m, root=args.data_root)), None) for s in snaps)
    return names.grids_name({(m, names.DEFAULT_PREFIX[m]) for m in found if m}) or "ps"


# The PS-DTFE velocity-gradient family (divergence / shear / vorticity / gradient) is read as the MEAN
# FIELD by default, the quantity standard DTFE stores (FieldSet.load(name, mean_field=True)): a face-gradient
# run's own grids, else the FFT derivatives of the PS velocity grid. '--ps-gradient stored' reads the binary's
# PS grids as they are. Standard-DTFE grids are read as stored either way.
PS_GRADIENT_CHOICES = ("mean-field", "stored")


def no_grids(method: str) -> str:
    """What a log line says of a snapshot without the grids asked for."""
    return {"ps": "no PS-DTFE grids", "dtfe": "no standard DTFE grids"}.get(method, "no grids")


def add_ps_gradient_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register '--ps-gradient {mean-field,stored}' (default mean-field) on a script's parser; returns it."""
    parser.add_argument("--ps-gradient", choices=PS_GRADIENT_CHOICES, default="mean-field",
                        help="PS-DTFE velocity gradients: of the mean velocity (default), or as stored")
    return parser


def add_snaps_arg(parser: argparse.ArgumentParser, help: str = "snapshots (default: --snap)",
                  nargs: str = "*") -> argparse.Action:
    """Register '--snaps N [N ...]' (integers, space-separated; default None = the script's own choice, by default
    --snap)."""
    return add_list_arg(parser, "--snaps", kind=int, nargs=nargs, default=None, metavar="N", help=help)


def add_series_arg(parser: argparse.ArgumentParser) -> argparse.Action:
    """Register '--snaps' on a core figure script's parser: only these snapshots, in place of config's ladder (use_snaps)."""
    return add_snaps_arg(parser, "only these snapshots (default: all)")


def use_snaps(args) -> None:
    """Make --snaps the series this process runs over: config's ladder, each with its redshift (the ladder's, where the
    snapshot's own agrees with it), and the few snapshots of a panel spread over those with grids (config.panel_snapshots).
    A snapshot without a redshift is left out; without --snaps nothing changes."""
    from . import config, lamina
    snaps = sorted({int(s) for s in getattr(args, "snaps", None) or ()})
    if not snaps:
        return
    sim, root = args.sim or config.SIMULATION, getattr(args, "data_root", None)
    try:
        own = lamina.redshift_table(sim, root)
    except (RuntimeError, OSError):
        own = {}
    series = {}
    for n in snaps:
        z, usual = own.get(n), config.SNAPSHOT_TO_REDSHIFT.get(f"{n:03d}")
        if z is None or z != z or (usual is not None and abs(z - usual) < 0.02):
            z = usual
        if z is None:
            print(f"snapshot {n:03d}: redshift not known, left out")
        else:
            series[f"{n:03d}"] = z
    config.SNAPSHOT_TO_REDSHIFT = series
    have = [s for s in series if lamina.has_grids(sim, s, args.method, args.prefix, root)] or list(series)
    config.PANEL_SNAPSHOTS = [f"{n:03d}" for n in config.panel_snapshots(have)]
    if hasattr(args, "snap"):
        args.snap = None


def add_out_arg(parser: argparse.ArgumentParser, default_text: str | None = None,
                help: str | None = None, type=Path, required: bool = False, metavar: str | None = None
                ) -> argparse.Action:
    """Register '-o/--out PATH' (by default a Path: the folder a script writes into instead of its default; 'type',
    'metavar' and 'help' for a script whose -o is a file or a stem). help: the text, by default 'output folder
    (default <default_text>)'."""
    return parser.add_argument("-o", "--out", type=type, default=None, required=required, metavar=metavar,
                               help=help if help is not None else f"output folder (default {default_text})")


def add_rv_definition_arg(parser: argparse.ArgumentParser, choices, help: str,
                          dest: str = "rv_definition") -> argparse.Action:
    """Register '--rv-definition' (default 'crossing'; dest names args' attribute, so a script keeps the one it
    reads)."""
    return parser.add_argument("--rv-definition", dest=dest, choices=choices, default="crossing", help=help)


def mean_field_wanted(args) -> bool:
    """True unless the script was run with '--ps-gradient stored' (a parser without the flag: True)."""
    return getattr(args, "ps_gradient", "mean-field") != "stored"


# ---------------------------------------------------------------- series scripts
# The core figure scripts run one snapshot after the other: snapshot_series names them, run_series runs them,
# report_series prints the closing lines, end_series sets the exit code. The lines are the scripts' own (tests read
# 'Completed: n/m' and 'Successfully processed: n/m'); analyze.py and the launcher go by the exit code. A snapshot's call
# returns False when it failed, None when it is left out (no grids, or nothing in them to draw).

def snapshot_series(args) -> list:
    """The (snapshot id, redshift) pairs a series script runs over: config's whole ladder in its order
    (config.SNAPSHOT_TO_REDSHIFT, read at call time), or only --snap when one is given (zero-padded, its redshift
    from the ladder; None for an id the ladder lacks, which the script handles)."""
    from . import config
    if getattr(args, "snap", None) is None:
        return list(config.SNAPSHOT_TO_REDSHIFT.items())
    snap_id = f"{int(args.snap):03d}"
    return [(snap_id, config.get_redshift(snap_id))]


def run_series(items, fn, catch: bool = False) -> tuple:
    """Run fn(snapshot, redshift) for every pair of 'items', in order. Returns (outcomes, failed). Without
    'catch' a call fails by returning None or False; with it by returning False or by raising an Exception (outcome
    False), reported as 'Failed to process snapshot S (z=Z): why', and the series goes on."""
    outcomes, failed = [], []
    for snapshot, redshift in items:
        if catch:
            try:
                out = fn(snapshot, redshift)
            except Exception as e:
                print(f"Failed to process snapshot {snapshot} (z={redshift:.2f}): {str(e)}")
                out = False
        else:
            out = fn(snapshot, redshift)
        if out is False or (out is None and not catch):
            failed.append((snapshot, redshift))
        outcomes.append(out)
    return outcomes, failed


def report_series(n_done: int, n_total: int, failed, label: str = "snapshots", listed: bool = False) -> None:
    """A series' closing lines: 'Completed: n/m <label> processed' and the failed ones on one line, or with 'listed'
    'Analysis complete', 'Successfully processed: n/m <label>', the failed count and one line per failure."""
    if not listed:
        print(f"\nCompleted: {n_done}/{n_total} {label} processed")
        if failed:
            print(f"Failed {label}: {', '.join(f'{s} (z={z:.2f})' for s, z in failed)}")
        return
    print("\nAnalysis complete")
    print(f"Successfully processed: {n_done}/{n_total} {label}")
    if failed:
        print(f"Failed {label}: {len(failed)}")
        for snapshot, redshift in failed:
            print(f"  Snapshot {snapshot} (z={redshift:.2f})")


def end_series(outcomes, args=None, snapshots=()) -> None:
    """Exit with 1 when a snapshot of the series failed (an outcome False), or when none was drawn although one of
    'snapshots' holds the density grid 'args' asks for."""
    from . import lamina
    if any(out is False for out in outcomes) or (all(out is None for out in outcomes) and any(
            lamina.has_grids(args.sim, s, args.method, args.prefix, args.data_root) for s in snapshots)):
        raise SystemExit(1)


def no_such_grid(error) -> bool:
    """Whether lamina's message says that the snapshot has no grid of a field (left out), not that one is damaged (failed)."""
    return re.match(r"lamina [\w-]+: no [\w/ ]*(grid|fields)", str(error)) is not None


def snapdir(args) -> Path:
    """The snapdir a parsed make_parser() run names: --sim, --snap and --data-root (snapdir_path)."""
    return snapdir_path(args.sim, args.snap, args.data_root)
