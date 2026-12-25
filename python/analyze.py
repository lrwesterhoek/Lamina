"""One driver for the python analysis stack.

    python3 analyze.py check --sim SIM                # data availability + config consistency
    python3 analyze.py compute --sim SIM [--snaps N ...]   # phase 1: shared products -> cache (once)
    python3 analyze.py plot --sim SIM [--snaps N ...] [--only ...]    # phase 2: all figures from the cache
    python3 analyze.py all --sim SIM [--snaps N ...]       # compute (own subprocess), then plot what was computed
    python3 analyze.py export --sim SIM [--snaps N ...]    # the void catalogues as CSV + HDF5 (figures/void_catalog/<sim>/)
    python3 analyze.py voids --sim SIM [--only ...]   # the void-population scripts (VOID_SCRIPTS) for the simulation
    python3 analyze.py cache [--prune [--yes]]        # the cache namespaces, sizes, and which no current setting reaches

The simulation is --sim NAME or LAMINA_SIM, the data folder --data-root or LAMINA_DATA_ROOT; the snapshots are --snaps, the
grids --estimator's or --prefix's.

Phase 1 builds what the core scripts read once per snapshot: lamina's void catalogue and field table ('lamina
fields --tidal'), next to the grids (else in lamina's cache folder), and the series' colour limits; phase 2 draws.
Another smoothing or footprint builds its own files. Without --snaps every phase takes config's ladder where the snapdir
exists.

'voids' runs VOID_SCRIPTS with --sim; a script not in python/plot is skipped with a note.
LAMINA_SMOOTH_MPC is allowed there.

'cache' lists the cache namespaces with their sizes and whether the current code can still reach them. '--prune'
is a dry run; only '--prune --yes' deletes. '--keep-mpc' / '--keep-cells' count more smoothings as current.
'cache --move DIR' copies and verifies every entry, then removes the sources and records DIR as the cache folder;
a dry run without '--yes', refused while a script, Lamina or a run may be using the cache.
"""

import argparse
import subprocess
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _early_env(argv) -> None:
    """--sim NAME / --data-root DIR into LAMINA_SIM / LAMINA_DATA_ROOT, before config is imported: every step this driver
    starts (the compute subprocess, the plot scripts) takes them from the environment. The parser below registers both,
    so they show in --help and are checked there."""
    for flag, var in (("--sim", "LAMINA_SIM"), ("--data-root", "LAMINA_DATA_ROOT")):
        for i, tok in enumerate(argv):
            if tok == "--":
                break
            if tok == flag and i + 1 < len(argv):
                os.environ[var] = argv[i + 1]
            elif tok.startswith(flag + "="):
                os.environ[var] = tok.split("=", 1)[1]


if __name__ == "__main__":
    _early_env(sys.argv[1:])
from dtfelib import config                                                       # noqa: E402
from dtfelib.cli import SMOOTH_MPC_ENV, new_parser, add_estimator_arg, add_out_arg, add_list_arg, use_snaps  # noqa: E402

# Core figure set only: the tracking scripts (plot_PS_DTFE,
# plot_halo_tracking, plot_void_tracking, plot_void_population)
# need PS-DTFE grids and/or merger-tree data and are run separately.
PLOT_SCRIPTS = [
    'plot_DTFE.py',
    'plot_velDiv_den.py',
    'plot_eigenvalues.py',
    'plot_shear_triaxial.py',
    'plot_PDF_CDF.py',
    'plot_contour_filter.py',
    'plot_shape_filter.py',
    'plot_ellipses_contour_3D.py',
    'plot_marked_correlation_BBKS.py',
    'plot_smoothing_comparison.py',
    'plot_phi_delta.py',
    'plot_tidal_correlation.py'
]

# The void-population scripts run by 'voids', in order: catalogue statistics, profiles, evolution, environment,
# fate census, convergence. Registered by name; a missing one is skipped with a note (run_scripts).
VOID_SCRIPTS = [
    'plot_void_population.py',
    'plot_void_profiles.py',
    'plot_void_profile_evolution.py',
    'plot_void_environment.py',
    'plot_void_fate.py',
    'plot_void_convergence.py',
]

# the grids the core scripts read, after the estimator's prefix (ESTIMATOR_PREFIX)
FIELD_FILES = ['a_den', 'a_vel', 'a_velDiv', 'a_velShear']     # the drivers' default fields (no gradient grid:
                                                                  # plot_shear_triaxial reads the shear instead)
ESTIMATOR_PREFIX = {'dtfe': 'output.', 'ps': 'ps_output.'}
ESTIMATOR_NAME = {'dtfe': 'standard DTFE', 'ps': 'PS-DTFE'}


def grid_estimator(d):
    """The estimator the scripts' FieldSet(method='auto') loads from snapdir d: PS-DTFE when any ps_output.* field
    grid is there, else standard DTFE; None for neither (io.FieldSet._detect_method's rule: run logs do not count)."""
    from dtfelib import io
    known = {s for s, _, _ in io.FIELDS.values()}
    for m in ('ps', 'dtfe'):
        pre = ESTIMATOR_PREFIX[m]
        if any(p.name[len(pre):].removeprefix('a_') in known for p in Path(d).glob(pre + '*')):
            return m
    return None


LADDER = list(config.SNAPSHOT_TO_REDSHIFT)          # before --snaps


def no_density(method, prefix, what="no density grid"):
    """What a log line says of a snapshot without the grids asked for."""
    root = str(prefix).rstrip(".") + "." if prefix else ESTIMATOR_PREFIX.get(method)
    return f"{what} ({root}*)" if root else f"{what} (ps_output.* or output.*)"


def snapshots_on_disk():
    """The default snapshot list: config's ladder where the simulation has a snapdir, and the ids it has not. Each
    -3-Dark box has 9 of the 16, so the whole ladder would make compute (and 'all') fail on the 7 absent ones."""
    from dtfelib.cli import snapdir_path
    present = [s for s in config.SNAPSHOT_TO_REDSHIFT if snapdir_path(config.SIMULATION, s).is_dir()]
    return present, [s for s in config.SNAPSHOT_TO_REDSHIFT if s not in present]


# ---------------------------------------------------------------- check

def check_data(method="auto", prefix=None):
    """Per config snapshot: absent (not on disk), or the estimator the scripts load there ('method', 'auto': the one there is)
    and whether its grids are complete. A box with only PS-DTFE grids counts as complete.
    'missing' = the incomplete snapdirs (exit 1), and no snapdir at all."""
    from dtfelib.cli import sim_dir, snapdir_path
    base = sim_dir(config.SIMULATION)
    missing, absent_dirs, used = [], [], set()
    for snap, z in config.snapshot_items():
        d = snapdir_path(config.SIMULATION, snap)
        if not d.is_dir():
            absent_dirs.append(snap)
            print(f"  snapdir_{snap}  (z={z:5.2f})  not on disk")
            continue
        m = method if method != "auto" else "ps" if prefix else grid_estimator(d)
        if m is None:
            missing.append(snap)
            print(f"  snapdir_{snap}  (z={z:5.2f})  INCOMPLETE: no field grids (ps_output.* or output.*)")
            continue
        used.add(m)
        root = str(prefix).rstrip(".") + "." if prefix else ESTIMATOR_PREFIX[m]
        absent = [root + ff for ff in FIELD_FILES if not (d / (root + ff)).exists()]
        if absent:
            missing.append(snap)
            print(f"  snapdir_{snap}  (z={z:5.2f})  INCOMPLETE ({ESTIMATOR_NAME[m]}): missing {', '.join(absent)}")
        else:
            print(f"  snapdir_{snap}  (z={z:5.2f})  OK (all {ESTIMATOR_NAME[m]} fields)")
    mism = config.verify_snapshot_redshifts()
    for snap, z_cfg, z_hdr in mism:
        print(f"  !! snapshot {snap} is at redshift {z_hdr}, not {z_cfg}")
    if len(absent_dirs) == len(config.SNAPSHOT_TO_REDSHIFT):
        missing = absent_dirs                       # nothing on disk at all: every snapshot is missing
        print(f"\n  !! no snapshot of {config.SIMULATION} under {base}")
    elif absent_dirs:
        print(f"\n  not on disk (compute and plot leave them out): {', '.join(absent_dirs)}")
    if missing:
        print(f"\n  -> Re-run DTFE for: {', '.join(missing)}")
    return missing, mism


# ---------------------------------------------------------------- compute (phase 1)

def compute(snaps, method="auto", prefix=None, computed=None):
    """computed: the file that takes the snapshots computed and, on its second line, those left out ('all' reads it)."""
    import numpy as np
    from dtfelib import settings, lamina
    from dtfelib import figures as style
    from dtfelib.cli import snapdir_path

    # ids as config spells them ('99' -> '099'); an id config does not know is reported, not skipped quietly.
    # No ids: the ladder's snapshots ON DISK, the absent ones said (an id given and absent still fails)
    absent = []
    if snaps:
        snaps = [settings.canonical_snapshot_id(s) for s in snaps]
    else:
        snaps, absent = snapshots_on_disk()
    print(f"Phase 1 compute: {len(snaps)} snapshot(s)"
          + (f"; not on disk, left out: {', '.join(absent)}" if absent else ""))
    print(f"  smoothing {config.SMOOTHING_SIGMA_CELLS} cells "
          f"({config.SMOOTHING_SIGMA_MPC:.2f} Mpc), footprint "
          f"{config.FOOTPRINT_SIZE}, criterion {config.VOID_EIGENVALUE_CRITERION}")
    print(f"  cache: {settings.cache_dir()}\n")

    per_snap = {}                       # this run's amplitudes; the series' limits come from the store
    t_total = time.time()
    failed, unknown = [], []

    for snap in snaps:
        z = config.get_redshift(snap)
        if z is None:
            print(f"  !! unknown snapshot {snap}: skipped")
            unknown.append(snap)
            continue
        print(f"snapshot {snap} (z={z:.2f})")
        t0 = time.time()
        d = snapdir_path(config.SIMULATION, snap)
        if not d.is_dir() or not lamina.has_grids(config.SIMULATION, snap, method, prefix):
            why = "snapshot directory not found" if not d.is_dir() else no_density(method, prefix)
            print(f"    data missing, skipped: {why}: {d}")
            failed.append(snap)
            continue
        try:
            # what the core scripts read: lamina's field table and, through --tidal, its void catalogue (lamina reads
            # the grids and the snapshot header: an unreadable one fails here, with its reason)
            fl = lamina.fields_at(config.SIMULATION, snap, method, prefix, tidal=True, say=lambda s: print(f"  {s}"))

            def planes(name):           # the three middle slices, float32 as the field (the table holds them exactly)
                return [np.asarray(fl[name.format(d=d)], dtype=np.float32) for d in (0, 1, 2)]
            per_snap[snap] = {
                'delta': max(style.robust_vmax(a) for a in planes('delta_slice{d}')),
                'eigenvalue': max(style.robust_vmax(a) for k in ('lambda1', 'lambda2', 'lambda3')
                                  for a in planes('eig{d}_' + k)),
                'potential': max(style.robust_vmax(a) for a in planes('phi_slice{d}'))}
        except Exception as e:
            print(f"    FAILED: {e}")
            failed.append(snap)
        print(f"    done in {(time.time() - t0) / 60:.1f} min")

    # the global limits = the maximum over EVERY snapshot computed so far (the per-snapshot store), not
    # over this run's, so a subset run cannot overwrite the series' limits with its own
    name = settings.limits_name(config.SIMULATION, method, prefix)
    limits, covered, missing = settings.record_limits(per_snap, sorted({*LADDER, *settings.load_snapshot_limits(name), *per_snap}), sim=name)
    if limits is not None:
        print(f"\nColour limits of {config.SIMULATION}: {limits}")
        print(f"  from {len(covered)} of {len(covered) + len(missing)} snapshots"
              + (f"; not computed yet: {', '.join(missing)} (run compute for them)" if missing else ""))
    else:
        print("\nNothing computed: the colour limits are left as they are")
    print(f"Total: {(time.time() - t_total) / 60:.1f} min")
    if unknown:
        print(f"Unknown snapshot ids: {', '.join(unknown)} (known: {', '.join(config.SNAPSHOT_TO_REDSHIFT)})")
    if failed:
        print(f"Failed snapshots: {', '.join(failed)}")
    if computed:
        Path(computed).write_text(f"{' '.join(per_snap)}\n{' '.join(failed + unknown)}\n")
    if failed or unknown or not per_snap:
        sys.exit(1)


# ---------------------------------------------------------------- export (void catalogues)

def export(snaps, out_dir=None, formats=("csv", "hdf5"), estimator="auto", prefix=None):
    """One CSV and one HDF5 per snapshot of lamina's void catalogue ('lamina export': built when it is not there yet,
    as the figures take it), with units and the settings it was built with, under figures/void_catalog/<sim>/ (or
    --out). Exit 1 on an unknown id, a failed snapshot or nothing exported (the honest-exit rule)."""
    from dtfelib import settings, lamina
    from dtfelib.cli import snapdir_path
    absent = []
    if snaps:
        snaps = [settings.canonical_snapshot_id(s) for s in snaps]
    else:
        snaps, absent = snapshots_on_disk()         # as compute: the ladder's snapshots on disk
    if absent:
        print(f"Not on disk, left out: {', '.join(absent)}")
    out = Path(out_dir).expanduser() if out_dir else \
        Path(config.figures_path("void_catalog")) / config.SIMULATION / settings.smoothing_tag()   # LAMINA_SMOOTH_MPC: own folder
    print(f"Export: void catalogues of {len(snaps)} snapshot(s) of {config.SIMULATION} -> {out}")
    print(f"  smoothing {config.SMOOTHING_SIGMA_CELLS} cells, footprint {config.FOOTPRINT_SIZE}")
    failed, unknown, written = [], [], []
    t_total = time.time()
    for snap in snaps:
        z = config.get_redshift(snap)
        if z is None:
            print(f"  !! unknown snapshot {snap}: skipped")
            unknown.append(snap)
            continue
        t0 = time.time()
        d = snapdir_path(config.SIMULATION, snap)
        method = estimator if estimator != "auto" else "ps" if prefix else grid_estimator(d) if d.is_dir() else None
        if not d.is_dir() or method is None or ((prefix or estimator != "auto") and not lamina.has_grids(config.SIMULATION, snap, method, prefix)):
            why = "snapshot directory not found" if not d.is_dir() else no_density(estimator, prefix, "no field grids")
            print(f"  snapshot {snap}: data missing, skipped: {why}: {d}")
            failed.append(snap)
            continue
        try:
            stem = f"voids_{config.SIMULATION}_{str(prefix).rstrip('.') if prefix else method}_{snap}_z{z:.2f}"
            paths, n = lamina.export_of(lamina.output_of(config.SIMULATION, snap, method, prefix), out, formats, stem,
                                        say=lambda s: print(f"  {s}"))
        except Exception as e:              # lamina's refusal or failure (RuntimeError), no grid, memory
            print(f"  snapshot {snap}: FAILED: {e}")
            failed.append(snap)
            continue
        written += paths
        print(f"  snapshot {snap} (z={z:.2f}): {n} voids -> {', '.join(q.name for q in paths)} ({time.time() - t0:.1f} s)")
    print(f"\n{len(written)} file(s) under {out}; total {(time.time() - t_total) / 60:.1f} min")
    if unknown:
        print(f"Unknown snapshot ids: {', '.join(unknown)}")
    if failed:
        print(f"Failed snapshots: {', '.join(failed)}")
    if failed or unknown or not written:
        sys.exit(1)


# ---------------------------------------------------------------- cache (list / prune / move the namespaces)

# the code lives in dtfelib.cache ('analyze.py cache' runs it); these five stay reachable as analyze.<name> (the
# command below and the tests use them)
from dtfelib.cache import (CACHE_SMOOTHING_MPC, cache_command, cache_inventory, cache_users,  # noqa: E402,F401
                           move_cache)


# ---------------------------------------------------------------- plot (phase 2)

def run_step(cmd, label, env=None):
    print(f"\n{'=' * 70}\nRunning {label}\n{'=' * 70}")
    t0 = time.time()
    proc = subprocess.run(cmd, env=env)
    dt = time.time() - t0
    print(f"-> {label}: exit {proc.returncode} ({dt / 60:.1f} min)")
    return proc.returncode, dt


def run_scripts(scripts, script_dir, results, env=None, extra=()):
    """Run each plot script (python/plot/<name> + extra, or extra(name)) into 'results' {label: (exit, seconds)}; a script not on
    disk is noted and left out of results (a registered figure whose script is not written yet: not a failure).
    Returns the skipped names."""
    skipped = []
    for script in scripts:
        path = script_dir / 'plot' / script
        if not path.is_file():
            print(f"\n{script}: not in python/plot (yet): skipped")
            skipped.append(script)
            continue
        results[script] = run_step([sys.executable, str(path), *(extra(script) if callable(extra) else extra)], script, env=env)
    return skipped


def main():
    parser = new_parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', nargs='?', default='all',
                        choices=['check', 'compute', 'plot', 'all', 'export', 'voids', 'cache'])
    parser.add_argument('--sim', default=None,
                        help="the simulation (default LAMINA_SIM)")
    parser.add_argument('--data-root', default=None,
                        help="the folder that holds the simulations (default LAMINA_DATA_ROOT)")
    add_list_arg(parser, '--snaps', default=[], metavar='SNAP',
                 help="the snapshots, e.g. --snaps 099 050 (default: every one on disk); not with 'voids'")
    add_estimator_arg(parser)
    parser.add_argument('--prefix', default=None, help="another output prefix of the grids, such as ps_mw")
    parser.add_argument('--only', nargs='*', default=None,
                        help="run only the named plot scripts (in 'voids' mode: these instead of VOID_SCRIPTS)")
    add_out_arg(parser, help="'export': the output folder (default figures/void_catalog/<sim>)", type=str)
    parser.add_argument('--computed', default=None, help=argparse.SUPPRESS)        # compute, for 'all'
    parser.add_argument('--format', default='both', choices=['csv', 'hdf5', 'both'], help="'export': which files")
    parser.add_argument('--prune', action='store_true',
                        help="'cache': list what can go; --yes deletes it")
    parser.add_argument('--yes', action='store_true',
                        help="with --prune: delete; with --move: move")
    parser.add_argument('--move', default=None, metavar='DIR',
                        help="'cache': say what moving the cache to DIR would take; --yes moves it")
    parser.add_argument('--keep-mpc', type=float, nargs='*', default=[], metavar='MPC',
                        help=f"'cache': more smoothings in Mpc to count as current (besides {list(CACHE_SMOOTHING_MPC)} "
                             "and LAMINA_SMOOTH_MPC)")
    parser.add_argument('--keep-cells', type=float, nargs='*', default=[], metavar='CELLS',
                        help="'cache': more smoothings in cells (footprint 11) to count as current")
    args = parser.parse_args()
    if args.mode != 'cache' and not config.SIMULATION:      # the cache modes span every simulation
        parser.error("no simulation: pass --sim NAME or set LAMINA_SIM=NAME (e.g. python3 analyze.py "
                     f"{args.mode} --sim TNG100-3-Dark)")
    if args.yes and not (args.mode == 'cache' and (args.prune or args.move)):
        parser.error("--yes goes with 'cache --prune' or 'cache --move' only")
    if args.mode != 'cache' and (args.prune or args.keep_mpc or args.keep_cells or args.move):
        parser.error("--prune / --move / --keep-mpc / --keep-cells go with 'cache' only")
    if args.move and (args.prune or args.keep_mpc or args.keep_cells):
        parser.error("--move goes alone (prune before or after it)")
    if args.mode == 'voids' and args.snaps:
        parser.error("--snaps does not go with 'voids': its scripts take every snapshot with grids")
    if args.mode == 'cache' and args.move:
        sys.exit(move_cache(args.move, args.yes))
    if args.mode == 'cache':
        # before the banner and the gate/smoothing refusals: it reads no grid and writes no figure
        cache_command(args.prune, args.yes, args.keep_mpc, args.keep_cells)
        return
    script_dir = Path(__file__).resolve().parent
    if args.snaps:
        try:
            use_snaps(argparse.Namespace(sim=config.SIMULATION, snaps=args.snaps, method=args.method, prefix=args.prefix))
        except ValueError as e:
            parser.error(f"--snaps: {e}")
    grids = ['--estimator', args.method] + (['--prefix', args.prefix] if args.prefix else [])
    snaps = ['--snaps', *(str(s) for s in args.snaps)] if args.snaps else []

    if config.SNAPSHOT_TO_REDSHIFT:
        print(f"Snapshots: {len(config.SNAPSHOT_TO_REDSHIFT)} "
              f"(z = {max(config.SNAPSHOT_TO_REDSHIFT.values()):.2f} .. {min(config.SNAPSHOT_TO_REDSHIFT.values()):.2f})")
    print(f"Void criterion: {config.VOID_EIGENVALUE_CRITERION}, "
          f"footprint: {config.FOOTPRINT_SIZE}, "
          f"smoothing: {config.SMOOTHING_SIGMA_CELLS} cells "
          f"({config.SMOOTHING_SIGMA_MPC:.2f} Mpc)")
    print(f"Cache: {config.CACHE_DIR} ({config.CACHE_DIR_SOURCE})\n")

    if args.mode == 'check':
        print("Data check:")
        missing, mism = check_data(args.method, args.prefix)
        sys.exit(1 if (missing or mism) else 0)

    if args.mode == 'export':
        export(args.snaps, args.out, ('csv', 'hdf5') if args.format == 'both' else (args.format,), args.method, args.prefix)
        return
    results, skipped = {}, []
    if args.mode == 'voids':
        # before the smoothing refusal: these scripts tag a non-default smoothing's files and folders themselves
        skipped = run_scripts(args.only if args.only else VOID_SCRIPTS, script_dir, results,
                              extra=('--sim', str(config.SIMULATION), *(grids if args.method != 'auto' else grids[2:])))
        summarize(results, skipped, "Void figures are in per-simulation folders under "
                                    f"{config.LOCAL_FIGURES_ROOT} (void_population/, void_profiles/, ...)")
        return
    from dtfelib import settings as _settings
    try:
        gate = _settings.void_gate()
    except ValueError as e:
        sys.exit(f"refused: {e}")
    if gate != _settings.VOID_GATES[0] and args.mode in ('plot', 'all'):
        # checked apart from the smoothing: smoothing_tag() carries 'gateellipsoid' too, and the smoothing
        # refusal below would blame LAMINA_SMOOTH_MPC at the production smoothing. 'compute' stays allowed: its caches (the
        # void catalogues of the two gates are two files; slices, limits) do not mix them
        sys.exit(f"refused: LAMINA_VOID_GATE={os.environ.get('LAMINA_VOID_GATE', '')!r} is for the void scripts only: "
                 f"unset it for '{args.mode}'")
    sig0, fp0 = config.PRODUCTION_SMOOTHING
    if (float(config.SMOOTHING_SIGMA_CELLS), int(config.FOOTPRINT_SIZE)) != (float(sig0), int(fp0)):
        # the core scripts save under the PRODUCTION names: a left-over
        # LAMINA_SMOOTH_MPC would overwrite them with another smoothing's figures and void_shape_table.txt (the same
        # test as smoothing_tag()'s smoothing part)
        sys.exit(f"refused: {SMOOTH_MPC_ENV}={os.environ.get(SMOOTH_MPC_ENV, '')!r} is for the void scripts and 'export' "
                 f"only: unset it for '{args.mode}'")
    if args.mode == 'compute':
        compute(args.snaps, args.method, args.prefix, args.computed)
        return

    if args.mode == 'all':
        # compute in its own subprocess so its working set is released before plotting
        with tempfile.TemporaryDirectory(prefix="analyze_") as work:
            said = Path(work) / "computed"
            code, dt = run_step([sys.executable, __file__, 'compute', *snaps, *grids, '--computed', str(said)],
                                'analyze.py compute')
            done, left = [x.split() for x in said.read_text().splitlines()] if said.is_file() else ([], [])
        if code != 0 and not done:
            print("\ncompute failed: nothing plotted")
            sys.exit(1)
        if code != 0:
            print(f"\nNot computed, left out of the figures: {', '.join(left)}")
            snaps = ['--snaps', *done]
        results['compute' + (f" (not {', '.join(left)})" if left else "")] = (code, dt)

    if args.mode in ('plot', 'all'):
        skipped = run_scripts(args.only if args.only else PLOT_SCRIPTS, script_dir, results,
                              extra=lambda script: (*snaps, *grids) if script in PLOT_SCRIPTS else ())

    out = f"{config.LOCAL_FIGURES_ROOT}/{config.SIMULATION}"
    summarize(results, skipped, f"Figures are under {out}, those of PS-DTFE in ps and of standard DTFE in dtfe; key numbers "
                                "in void_analysis/void_shape_table.txt and shear_analysis/shear_stats.txt there")


def summarize(results, skipped, done_note):
    """The summary table; exit 1 when a step failed. A skipped (missing) script is listed, not failed."""
    print(f"\n{'=' * 70}\nSummary\n{'=' * 70}")
    failed = []
    for label, (code, dt) in results.items():
        status = 'OK    ' if code == 0 else 'FAILED'
        if code != 0:
            failed.append(label)
        print(f"  {status} {label:38s} {dt / 60:6.1f} min")
    for label in skipped:
        print(f"  SKIP   {label:38s} (not in python/plot)")
    if failed:
        print(f"\n{len(failed)} step(s) failed: {', '.join(failed)}")
        sys.exit(1)
    print("\nAll done. " + done_note)


if __name__ == '__main__':
    main()
