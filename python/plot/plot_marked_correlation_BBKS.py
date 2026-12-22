import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path
#!/usr/bin/env python3

import tempfile

import numpy as np

from dtfelib.cli import make_parser
from dtfelib.cli import snapshot_series
from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina

style.apply()

OUTPUT_DIR = config.figures_path('correlation')

N_EVAL = config.CORRELATION_N_EVAL
MIN_PAIRS = config.CORRELATION_MIN_PAIRS
N_PERM = config.CORRELATION_N_PERMUTATIONS
BAND_LO, BAND_HI = config.CORRELATION_BAND_PERCENTILES
SMOOTH_SIGMA_EVAL = 2.0

# the four statistics of 'lamina correlation': table name, what it says, y label, the value for no correlation
STATS = (
    ('ellipticity_correlation', "correlation of the voids' ellipticity", 'ρ(r) of e', 0.0),
    ('prolateness_correlation', "correlation of the voids' prolateness", 'ρ(r) of p', 0.0),
    ('marked_M_ellipticity', "void pairs marked by their ellipticity", 'marked correlation M(r)', 1.0),
    ('orientation_correlation', "alignment of the voids with each other", 'ξ(r) of the longest axes', 0.0),
)


def correlation_table(snapshot, args, work):
    """'lamina correlation' for one snapshot (the catalogue of args' grids, this process's smoothing and gate, the
    seed CORRELATION_SEED + snapshot): its table. FileNotFoundError when the snapshot has no grids."""
    method = args.method
    if not lamina.has_grids(args.sim, snapshot, method, args.prefix, args.data_root):
        raise FileNotFoundError(f"no {method} density grid in snapshot {snapshot} of {args.sim}")
    cmd = [*lamina.output_args(args.sim, snapshot, method, args.prefix, args.data_root), "-o", work,
           "--seed", str(config.CORRELATION_SEED + int(snapshot)), "--permutations", str(N_PERM),
           "--n-eval", str(N_EVAL), "--min-pairs", str(MIN_PAIRS), "--band-lo", repr(float(BAND_LO)),
           "--band-hi", repr(float(BAND_HI)), "--smooth", repr(SMOOTH_SIGMA_EVAL), *lamina.catalogue_args()]
    if config.CORRELATION_MAX_SEP is not None:
        cmd += ["--max-sep", repr(float(config.CORRELATION_MAX_SEP))]
    lamina.run("correlation", *cmd)
    return lamina.read_table(work)


def significant_ranges(r, curve, lo, hi):
    sig = np.isfinite(curve) & np.isfinite(lo) & ((curve > hi) | (curve < lo))
    ranges, start = [], None
    for k, s in enumerate(sig):
        if s and start is None:
            start = r[k]
        elif not s and start is not None:
            ranges.append((start, r[k - 1]))
            start = None
    if start is not None:
        ranges.append((start, r[-1]))
    return ranges


def plot_panel(r, curve, lo, hi, name, ylabel, null_level, ylim, redshift, output_path):
    fig, ax = style.line_figure()
    if config.SHOW_NULL_BANDS:
        style.chance_band(ax, r, lo, hi)
    style.line(ax, r, curve, label='voids', marker=None)
    style.level(ax, null_level)
    ax.set(xlabel='distance between two voids [Mpc]', ylabel=ylabel, xlim=(0, config.correlation_max_sep()), ylim=ylim)
    style.legend(ax)
    style.title(ax, name, style.at_redshift(redshift))
    style.save_figure(fig, output_path)


def process_snapshot(snapshot, redshift, args):
    try:
        with tempfile.TemporaryDirectory(prefix="correlation_") as work:
            try:
                t = correlation_table(snapshot, args, str(Path(work) / "correlation.h5"))
            except RuntimeError as e:
                if "valid shape marks" in str(e):
                    print(f"\nsnapshot {snapshot}: Warning: {e}; skipping")
                    return False
                raise
    except FileNotFoundError:
        print(f"  skipping snapshot {snapshot} (no {args.method} fields)")
        return None
    except Exception as e:
        print(f"  Error processing snapshot {snapshot}: {e}")
        import traceback
        traceback.print_exc()
        return False
    z = t.get('@redshift')
    redshift = float(z) if z is not None and np.isfinite(z) else redshift
    if redshift is None:
        print(f"\nskipping snapshot {snapshot} (unknown redshift)")
        return None
    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")
    output_dir = Path(OUTPUT_DIR) / f"snapshot_{snapshot}_z{redshift:.2f}"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        n, n_pairs, n_masked = t['@n_voids'], t['@n_pairs'], t['@n_masked']
        r_eval = t['r']
        print(f"  Sample: {n} voids (full catalog, BBKS validity cuts)")
        print(f"  Pairs: {n_pairs}; windows: {len(r_eval)} "
              f"({n_masked} masked, < {t['@min_pairs']} pairs)")

        ylim_sym = (-config.CORRELATION_YLIM, config.CORRELATION_YLIM)
        ylim_m = (1.0 - config.CORRELATION_M_YLIM,
                  1.0 + config.CORRELATION_M_YLIM)
        results = {}
        for stem, name, ylabel, null_level in STATS:
            curve, lo, hi = t[stem], t[stem + '_lo'], t[stem + '_hi']
            results[stem] = (curve, lo, hi, null_level)
            plot_panel(r_eval, curve, lo, hi, name, ylabel, null_level,
                       ylim_m if stem == 'marked_M_ellipticity' else ylim_sym, redshift,
                       output_dir / f'{stem}_snap{snapshot}_z{redshift:.2f}.png')

        lines = [
            "Marked correlation analysis summary",
            f"Snapshot {snapshot}, z = {redshift:.2f}",
            "=" * 60, "",
            "Population: full void catalog, BBKS validity cuts",
            f"  Voids: {n}   Pairs: {n_pairs}",
            f"  Mean ellipticity e: {t['@e_mean']:.3f} "
            f"+/- {t['@e_std']:.3f}",
            f"  Mean prolateness p: {t['@p_mean']:.3f} "
            f"+/- {t['@p_std']:.3f}", "",
            f"Windows: {len(r_eval)} over 0 - "
            f"{t['@max_sep']:.1f} Mpc",
            f"  Pairs per window: min {t['@pairs_min']}, "
            f"median {t['@pairs_median']}, max {t['@pairs_max']}",
            f"  Masked windows (< {t['@min_pairs']} pairs): {n_masked}", "",
            f"Null band: central 95% of {t['@permutations']} mark shuffles "
            f"(seed {config.CORRELATION_SEED})", "",
            "Separations OUTSIDE the null band (significant):",
        ]
        for stem, (curve, lo, hi, _null) in results.items():
            ranges = significant_ranges(r_eval, curve, lo, hi)
            txt = ', '.join(f"{a:.1f}-{b:.1f} Mpc" for a, b in ranges) \
                if ranges else 'none'
            lines.append(f"  {stem:28s}: {txt}")
        (output_dir / f'analysis_summary_snap{snapshot}_z{redshift:.2f}.txt'
         ).write_text('\n'.join(lines) + '\n')

        print(f"  Output saved to: {output_dir}")
        return True

    except Exception as e:
        print(f"  Error processing snapshot {snapshot}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = make_parser(
        "Marked correlation analysis (BBKS marks, permutation null bands).", snap_default=None,
        snap_help=("process only this snapshot "
                   "(default: all snapshots in the config table)"))
    args = parser.parse_args()

    items = snapshot_series(args) if args.snap is not None else config.snapshot_items()

    print("Marked correlation analysis (BBKS marks, permutation null bands)")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Processing {len(items)} snapshots "
          f"(sim {args.sim}, method {args.method})")
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    processed, skipped, failed = 0, 0, []
    for snapshot, redshift in items:
        ok = process_snapshot(snapshot, redshift, args)
        if ok:
            processed += 1
        elif ok is None:
            skipped += 1
        else:
            failed.append((snapshot, redshift))

    print(f"\n{'=' * 60}")
    print(f"Successfully processed: {processed}/"
          f"{len(items)} snapshots ({skipped} skipped)")
    for snapshot, redshift in failed:
        print(f"  FAILED: snapshot {snapshot} (z={redshift:.2f})")
    print(f"Output saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
