"""The critical points' heights per kind: pdf with a Gaussian fit, cdf, number density above a threshold, summary.

Draws 'lamina fieldstats' tables (lamina.fieldstats_of): every number (histograms, fits, cdfs, densities, the Morse
sum, the summary's statistics) comes from lamina; this script only lays them out.
"""
import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
from dtfelib.cli import make_parser, sim_dir
from dtfelib.cli import run_series, report_series
from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina

style.apply()

OUTPUT_DIR = config.figures_path('critical_points')

# (table name, its name in the figures), each kind its own colour everywhere
KINDS = [('minima', 'minima'), ('saddle1', '1-saddles'), ('saddle2', '2-saddles'), ('maxima', 'maxima')]
COLORS = {k: style.COLORS[i] for i, (k, _) in enumerate(KINDS)}
# the summary's names (the old script's keys)
NAMES = {'minima': 'Minima', 'saddle1': '1saddle', 'saddle2': '2saddle', 'maxima': 'Maxima'}
HEIGHT = "height ν = δ/σ"


def _finish(fig, ax, name, redshift, output_path):
    ax.set(xlabel=HEIGHT, xlim=(-4, 4))
    style.legend(ax)
    style.title(ax, name, style.at_redshift(redshift))
    style.save_figure(fig, output_path)


def plot_pdfs(t, redshift, output_path):
    fig, ax = style.line_figure()
    for k, label in KINDS:
        if t[f'@n_{k}']:
            ax.plot(t['pdf_centres'], t[f'pdf_{k}'], "o", ms=2.5, color=COLORS[k], alpha=0.6)
            ax.plot(t['fine_x'], t[f'fit_curve_{k}'], lw=1.8, color=COLORS[k], label=label)
    ax.set_ylabel("probability density")
    ax.set_ylim(0, None)
    _finish(fig, ax, "critical points of the density, with Gaussian fits", redshift, output_path)


def plot_cdfs(t, redshift, output_path):
    fig, ax = style.line_figure()
    for k, label in KINDS:
        if t[f'@n_{k}']:
            ax.plot(t['pdf_edges'][1:], t[f'cdf_{k}'], lw=1.8, color=COLORS[k], label=label)
    ax.plot(t['fine_x'], t['normal_cdf'], color=style.MUTED, lw=1, ls=(0, (4, 3)), label="a normal distribution")
    ax.set_ylabel("share below ν")
    ax.set_ylim(0, 1)
    style.percent(ax.yaxis)
    _finish(fig, ax, "critical points of the density", redshift, output_path)


def plot_number_density_vs_threshold(t, redshift, output_path):
    fig, ax = style.line_figure()
    x = t['threshold_x']
    for k, label in KINDS:
        if t[f'@n_{k}']:
            ax.plot(x, t[f'number_density_{k}'], lw=1.8, color=COLORS[k], label=label)
    ax.plot(x, t['number_density_total'], color=style.MUTED, lw=1.8, ls="--", label="all")
    ax.set_ylabel("number above ν [Mpc⁻³]")
    ax.set_yscale('log')
    _finish(fig, ax, "critical points of the density", redshift, output_path)


def write_summary(t, snapshot, redshift, sim, path):
    total = t['@n_total']
    lines = ["Critical Point Analysis Summary",
             f"Snapshot: {snapshot}, Redshift: {redshift:.2f}",
             # what the numbers were made from: the folder is shared by every simulation and estimator
             f"Simulation: {sim}, estimator: {t['@method']}, grids: {t['@grids']}*",
             "=" * 50, "",
             "Parameters:",
             f"  Box size: {t['@box_mpc']:g} Mpc",
             f"  Grid resolution: {t['@n_grid']}³",
             f"  Smoothing sigma: {t['@sigma_cells']:g} cells ({t['@sigma_mpc']:.4g} Mpc)",
             f"  Gradient threshold (saddles): {t['@gradient_threshold']:g}",
             f"  Footprint / dedup distance: {t['@footprint']}",
             "  Detection: unified pipeline catalog (extrema via footprint filters,",
             "             saddles via gradient candidates + eigenvalue signature)", "",
             "Critical Point Counts:"]
    for k in ('maxima', 'minima', 'saddle1', 'saddle2'):
        lines.append(f"  {NAMES[k].capitalize()}: {t[f'@n_{k}']} ({t[f'@percent_{k}']:.1f}%, "
                     f"{t[f'@density_{k}']:.6e} Mpc⁻³)")
    lines += [f"  Total: {total} ({t['@density_total']:.6e} Mpc⁻³)", "",
              "Morse alternating sum (minima - 1saddle + 2saddle - maxima):",
              f"  chi = {t['@chi']}   (expected ~ 0 on a periodic box; |chi|/total = {t['@chi_fraction']:.3f})"
              if total else f"  chi = {t['@chi']}", "",
              "Data statistics of nu per type (non-parametric):"]
    order = ('minima', 'saddle1', 'saddle2', 'maxima')
    for k in order:
        if t[f'@n_{k}']:
            lines.append(f"  {NAMES[k].capitalize()}: mean={t[f'@nu_mean_{k}']:.4f}, "
                         f"std={t[f'@nu_std_{k}']:.4f}, median={t[f'@nu_median_{k}']:.4f}")
    lines += ["", "Gaussian Fit Parameters (PDF):"]
    for k in order:
        a, mu, sigma = t[f'fit_{k}']
        lines.append(f"  {NAMES[k].capitalize()}: A={a:.4f}, μ={mu:.4f}, σ={sigma:.4f}")
    path.write_text("\n".join(lines) + "\n")


def process_snapshot(snapshot, redshift, args):

    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")

    output_dir = Path(OUTPUT_DIR) / f"snapshot_{snapshot}_z{redshift:.2f}"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        t = lamina.fieldstats_of(args.sim, snapshot, args.method or 'auto', args.prefix, args.data_root, say=print)

        print("  Creating visualizations")
        plot_pdfs(t, redshift=redshift, output_path=output_dir / f"critical_point_pdfs_z{redshift:.2f}.png")
        plot_cdfs(t, redshift=redshift, output_path=output_dir / f"critical_point_cdfs_z{redshift:.2f}.png")
        plot_number_density_vs_threshold(
            t, redshift=redshift, output_path=output_dir / f"number_density_vs_threshold_z{redshift:.2f}.png")
        write_summary(t, snapshot, redshift, args.sim,
                      output_dir / f'critical_point_analysis_summary_z{redshift:.2f}.txt')

        total = t['@n_total']
        print(f"  Found {total} critical points")
        # this snapshot's numbers for the evolution summary, at the precision its summary file carries (the
        # same figures as a summary rebuilt from those files)
        frac = {NAMES[k].lower(): float(f"{t[f'@percent_{k}']:.1f}") for k in ('maxima', 'minima', 'saddle1', 'saddle2')}
        return {"redshift": redshift, "total_density": float(f"{t['@density_total']:.6e}"), **frac}

    except FileNotFoundError:
        method_label = 'ps/dtfe' if args.method == 'auto' else args.method
        print(f"  skipping snapshot {snapshot} (no {method_label} fields)")
        return None
    except Exception as e:
        print(f"  Error: {e}")
        return None

def create_evolution_summary(results):
    """The redshift evolution from THIS run's snapshots (process_snapshot's numbers), not from the
    snapshot_*/critical_point_analysis_summary_z*.txt files of a folder shared by all simulations and estimators,
    where another simulation's older run would fill in points of another box."""
    print("\nCreating evolution summary")

    results = sorted(results, key=lambda r: r["redshift"])
    if not results:
        return
    z = np.array([r["redshift"] for r in results])

    fig, ax = style.line_figure()
    style.line(ax, 1 + z, [r["total_density"] for r in results])
    ax.set_yscale('log')
    style.redshift_axis(ax, z)
    ax.set_ylabel('critical points per Mpc³')
    style.title(ax, 'critical points of the density')
    style.save_figure(fig, Path(OUTPUT_DIR) / 'critical_point_density_evolution.png')

    fig, ax = style.line_figure()
    for k, label in KINDS:
        style.line(ax, 1 + z, [r[NAMES[k].lower()] / 100 for r in results], color=COLORS[k], label=label)
    style.redshift_axis(ax, z)
    style.percent(ax.yaxis)
    ax.set_ylabel('share of the critical points')
    style.legend(ax)
    style.title(ax, 'critical points of the density')
    style.save_figure(fig, Path(OUTPUT_DIR) / 'critical_point_fractions_evolution.png')


def main():
    parser = make_parser("Critical-point PDF/CDF analysis across the snapshot series "
                         "(--snap is ignored: all snapshots in the config table are processed).")
    args = parser.parse_args()

    print("Starting critical point PDF/CDF analysis")
    print(f"Data directory: {sim_dir(args.sim, args.data_root)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Processing {len(config.SNAPSHOT_TO_REDSHIFT)} snapshots")

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    outcomes, failed_snapshots = run_series(list(config.SNAPSHOT_TO_REDSHIFT.items()),
                                            lambda snapshot, redshift: process_snapshot(snapshot, redshift, args))
    results = [r for r in outcomes if r is not None]
    processed_snapshots = len(results)

    if processed_snapshots > 1:
        try:
            create_evolution_summary(results)
        except Exception as e:
            print(f"\nError creating evolution summary: {e}")
    
    report_series(processed_snapshots, len(config.SNAPSHOT_TO_REDSHIFT), failed_snapshots)

    print(f"Output saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
