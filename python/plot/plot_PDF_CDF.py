"""The critical points' heights per kind: pdf with a Gaussian fit, cdf, number density above a threshold, summary.

Draws 'lamina fieldstats' tables (lamina.fieldstats_of): every number (histograms, fits, cdfs, densities, the Morse
sum, the summary's statistics) comes from lamina; this script only lays them out.
"""
import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from dtfelib.figures import save_figure
from dtfelib.cli import make_parser, sim_dir
from dtfelib.cli import run_series, report_series
from dtfelib import config
from dtfelib import figures as style
from dtfelib import lamina

style.apply()

OUTPUT_DIR = config.figures_path('critical_points')

# (table name, label, colour, marker) in the order the pdf and cdf figures draw them
KINDS = [('minima', 'Minima', 'blue', 'o'), ('saddle1', '1-saddle', 'green', 's'),
         ('saddle2', '2-saddle', 'purple', '^'), ('maxima', 'Maxima', 'red', 'd')]
# the summary's names (the old script's keys)
NAMES = {'minima': 'Minima', 'saddle1': '1saddle', 'saddle2': '2saddle', 'maxima': 'Maxima'}


def _finish(ax, title, redshift, output_path, legend_loc):
    if redshift is not None:
        title += f' (z={redshift:.2f})'
    style.set_title(ax, title, fontsize=16)
    ax.legend(loc=legend_loc, framealpha=0.7)
    ax.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    if output_path:
        save_figure(plt.gcf(), output_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_pdfs(t, redshift=None, output_path=None):
    fig, ax = plt.subplots(figsize=(12, 8))
    for k, label, color, marker in KINDS:
        n = t[f'@n_{k}']
        if not n:
            continue
        _a, mu, sigma = t[f'fit_{k}']
        ax.plot(t['pdf_centres'], t[f'pdf_{k}'], marker=marker, ls="", ms=3, color=color, alpha=0.5)
        ax.plot(t['fine_x'], t[f'fit_curve_{k}'], color=color, lw=2.0,
                label=f"{label} Fit (N={n}, μ={mu:.3f}, σ={sigma:.3f})")
    ax.set_xlabel("Normalized Density Threshold ν")
    ax.set_ylabel("Probability Density")
    ax.set_xlim(-4, 4)
    ax.set_ylim(0, None)
    _finish(ax, "Probability Density Functions of Critical Points", redshift, output_path, 'upper right')


def plot_cdfs(t, redshift=None, output_path=None):
    fig, ax = plt.subplots(figsize=(12, 8))
    x = t['pdf_edges'][1:]
    for k, label, color, _marker in KINDS:
        if t[f'@n_{k}']:
            ax.plot(x, t[f'cdf_{k}'], label=f"{label} (N={t[f'@n_{k}']})", color=color, lw=2.0)
    ax.plot(t['fine_x'], t['normal_cdf'], label="Standard Normal", color='black', lw=1.5, ls='--')
    ax.set_xlabel("Normalized Density Threshold ν")
    ax.set_ylabel("Cumulative Probability")
    ax.set_xlim(-4, 4)
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.5, color='black', linestyle=':', alpha=0.5)
    _finish(ax, "Cumulative Distribution Functions of Critical Points", redshift, output_path, 'lower right')


def plot_number_density_vs_threshold(t, redshift=None, output_path=None):
    fig, ax = plt.subplots(figsize=(12, 8))
    x = t['threshold_x']
    for k, label, color in (('maxima', 'Maxima', 'red'), ('saddle1', '1-Saddle', 'green'),
                            ('saddle2', '2-Saddle', 'purple'), ('minima', 'Minima', 'blue')):
        if t[f'@n_{k}']:
            ax.plot(x, t[f'number_density_{k}'], color=color, lw=2.0, label=f"{label} (N={t[f'@n_{k}']})")
    ax.plot(x, t['number_density_total'], color='black', lw=3.0, ls='--', label=f"Total (N={t['@n_total']})")
    ax.set_xlabel("Normalized Density Threshold ν")
    ax.set_ylabel("Number Density (Mpc$^{-3}$)")
    ax.set_xlim(-4, 4)
    ax.set_yscale('log')
    _finish(ax, "Number Density of Critical Points vs. Density Threshold", redshift, output_path, 'upper right')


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

    redshifts = [r["redshift"] for r in results]
    total_densities = [r["total_density"] for r in results]
    maxima_fractions = [r["maxima"] for r in results]
    minima_fractions = [r["minima"] for r in results]
    saddle1_fractions = [r["1saddle"] for r in results]
    saddle2_fractions = [r["2saddle"] for r in results]

    if len(redshifts) > 0:
        sorted_indices = np.argsort(redshifts)
        redshifts = np.array(redshifts)[sorted_indices]
        total_densities = np.array(total_densities)[sorted_indices]
        maxima_fractions = np.array(maxima_fractions)[sorted_indices]
        minima_fractions = np.array(minima_fractions)[sorted_indices]
        saddle1_fractions = np.array(saddle1_fractions)[sorted_indices]
        saddle2_fractions = np.array(saddle2_fractions)[sorted_indices]
        
        zp1 = 1.0 + redshifts

        def _zaxis(ax):
            ax.set_xscale('log')
            ax.set_xticks([1, 2, 3, 6, 11, 21])
            ax.set_xticklabels(['0', '1', '2', '5', '10', '20'])
            ax.invert_xaxis()
            ax.set_xlabel('Redshift $z$')

        fig, ax1 = plt.subplots(figsize=style.FIGSIZE['single'])
        ax1.semilogy(zp1, total_densities, 'ko-', markersize=4)
        _zaxis(ax1)
        ax1.set_ylabel('Total Number Density (Mpc$^{-3}$)')
        style.set_title(ax1, 'Evolution of Critical Point Number Density')
        ax1.grid(True, alpha=0.3)
        plt.tight_layout()
        save_figure(
            fig, Path(OUTPUT_DIR) / 'critical_point_density_evolution.png',
            bbox_inches='tight')
        plt.close(fig)

        fig, ax2 = plt.subplots(figsize=style.FIGSIZE['single'])
        ax2.plot(zp1, maxima_fractions, 'ro-', label='Maxima', markersize=4)
        ax2.plot(zp1, minima_fractions, 'bo-', label='Minima', markersize=4)
        ax2.plot(zp1, saddle1_fractions, 'go-', label='1-Saddle', markersize=4)
        ax2.plot(zp1, saddle2_fractions, 'mo-', label='2-Saddle', markersize=4)
        _zaxis(ax2)
        ax2.set_ylabel('Fraction (%)')
        style.set_title(ax2, 'Evolution of Critical Point Type Fractions')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        save_figure(
            fig, Path(OUTPUT_DIR) / 'critical_point_fractions_evolution.png',
            bbox_inches='tight')
        plt.close(fig)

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
