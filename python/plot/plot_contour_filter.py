import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D
from dtfelib.figures import save_figure
from dtfelib import config
from dtfelib import figures as style
from dtfelib import pipeline
from dtfelib import lamina
from dtfelib import theory
from dtfelib.cli import make_parser, sim_dir
from dtfelib.cli import run_series, report_series

style.apply()

OUTPUT_DIR = config.figures_path('void_analysis')




def get_redshift(snapshot_id):
    return config.SNAPSHOT_TO_REDSHIFT.get(snapshot_id)

def get_distinct_colors(n_colors):
    if n_colors <= 10:
        cmap = mpl.colormaps['tab10']
        colors = [cmap(i) for i in range(n_colors)]
    elif n_colors <= 12:
        cmap = mpl.colormaps['Set3']
        colors = [cmap(i) for i in range(n_colors)]
    else:
        cmap1 = mpl.colormaps['tab10']
        cmap2 = mpl.colormaps['Set3']
        colors = []
        for i in range(n_colors):
            if i < 10:
                colors.append(cmap1(i))
            else:
                colors.append(cmap2((i-10) % 12))
    return colors

def filter_valid_data(data_array, parameter_type='axis_ratios'):
    if len(data_array) == 0:
        return np.array([]).reshape(0, 2), np.array([])
        
    if parameter_type == 'axis_ratios':
        valid_nan = ~(np.isnan(data_array[:, 0]) | np.isnan(data_array[:, 1]))
        
        if np.any(valid_nan):
            valid_data = data_array[valid_nan]
            valid_physical = np.logical_and(
                np.logical_and(valid_data[:, 0] >= 0, valid_data[:, 0] <= 1),
                np.logical_and(valid_data[:, 1] >= 0, valid_data[:, 1] <= 1)
            )
            valid_physical = np.logical_and(valid_physical, valid_data[:, 1] <= valid_data[:, 0])
            
            if np.any(valid_physical):
                return valid_data[valid_physical], valid_physical
        
        return np.array([]).reshape(0, 2), np.array([])
            
    elif parameter_type == 'bbks_params':
        valid_nan = ~(np.isnan(data_array[:, 0]) | np.isnan(data_array[:, 1]))
        
        if np.any(valid_nan):
            valid_data = data_array[valid_nan]
            e_values = valid_data[:, 0]
            p_values = valid_data[:, 1]
            
            valid_physical = np.logical_and(e_values >= 0, 
                                          np.logical_and(p_values >= -e_values, p_values <= e_values))
            
            if np.any(valid_physical):
                return valid_data[valid_physical], valid_physical
        
        return np.array([]).reshape(0, 2), np.array([])
    
    return data_array, np.ones(len(data_array), dtype=bool)

CONTOUR_FRACTIONS = (0.95, 0.68, 0.5)    # the contours enclose these fractions of the voids (outermost first)


def draw_kde_contours(x, y, GX, GY, inside, color):
    """The voids' KDE (Scott's bandwidth) on the grid cells 'inside', drawn as the contours enclosing
    CONTOUR_FRACTIONS of the voids (each level the KDE value that fraction of the voids lies above: highest-density
    regions, the same whatever the plotted window), and their mean as a dot. Returns whether contours were drawn."""
    kde = gaussian_kde([x, y], bw_method='scott')
    Z = np.zeros(GX.size)
    idx = np.where(inside.ravel())[0]
    Z[idx] = kde(np.vstack([GX.ravel(), GY.ravel()])[:, idx])
    Z = np.ma.array(Z.reshape(GX.shape), mask=~inside)
    levels = style.sample_hdr_levels(kde(np.vstack([x, y])), CONTOUR_FRACTIONS)
    drawn = bool(np.all(np.isfinite(levels)) and np.all(np.diff(levels) > 0) and Z.max() > levels[0])
    if drawn:
        print(f"    contours enclosing {', '.join(f'{f:.0%}' for f in CONTOUR_FRACTIONS)} of the voids")
        plt.contour(GX, GY, Z, levels=levels, colors=[color], linewidths=2.0, alpha=0.8)
        plt.contourf(GX, GY, Z, levels=levels, colors=[color], alpha=0.15, extend='max')
    else:
        print("    Warning: no distinct contour levels, only plotting the mean")
    mx, my = np.mean(x), np.mean(y)
    print(f"    Plotting mean at ({mx:.3f}, {my:.3f})")
    plt.scatter(mx, my, color=color, s=120, edgecolor='black', marker='o', linewidths=2.5, zorder=10)
    return drawn

def process_snapshot(snapshot, redshift, sim, method, prefix=None, data_root=None):

    print(f"\nProcessing snapshot {snapshot} (z={redshift:.2f})")

    snapshot_output_dir = Path(OUTPUT_DIR) / f"snapshot_{snapshot}_z{redshift:.2f}"
    snapshot_output_dir.mkdir(parents=True, exist_ok=True)

    try:
        p = pipeline.products(snapshot, redshift, sim=sim, method=method, prefix=prefix, data_root=data_root)
        cat = lamina.voids_of(p)
        p.release()

        if len(cat['coords']) == 0:
            print("  Warning: No valid minima found after filtering")
            return None

        print(f"  {len(cat['coords'])} voids passing the {config.VOID_EIGENVALUE_CRITERION!r} eigenvalue criterion")

        minima_indices = cat['coords']
        eigenvalues = cat['eigenvalues']
        shape_params = {'axis_ratios': cat['axis_ratios'],
                        'bbks_params': cat['bbks_params']}
        density_values = cat['delta_values']
        
        summary_file = snapshot_output_dir / f'void_shape_summary_z{redshift:.2f}.txt'
        
        axis_ratios = shape_params['axis_ratios']
        bbks_params = shape_params['bbks_params']
        
        valid_axis_mask = ~(np.isnan(axis_ratios[:, 0]) | np.isnan(axis_ratios[:, 1]))
        valid_bbks_mask = ~(np.isnan(bbks_params[:, 0]) | np.isnan(bbks_params[:, 1]))
        
        with open(summary_file, 'w') as f:
            f.write("Void Shape Analysis Summary\n")
            f.write(f"Snapshot: {snapshot}, Redshift: {redshift:.2f}\n")
            f.write(f"{'='*50}\n\n")
            f.write("Parameters:\n")
            f.write(f"  Grid resolution: {p.fs.grid_n}³\n")
            f.write(f"  Footprint size: {config.FOOTPRINT_SIZE}\n")
            f.write(f"  Smoothing sigma: {config.SMOOTHING_SIGMA_CELLS} cells ({config.SMOOTHING_SIGMA_MPC:.2f} Mpc)\n")
            f.write(f"  Eigenvalue criterion: {config.VOID_EIGENVALUE_CRITERION}\n")
            f.write("  Method: FFT-based Hessian\n\n")
            f.write("Results:\n")
            f.write(f"  Total minima found: {len(minima_indices)}\n")
            f.write(f"  Valid axis ratios: {np.sum(valid_axis_mask)}\n")
            f.write(f"  Valid BBKS params: {np.sum(valid_bbks_mask)}\n")
            
            if np.any(valid_axis_mask):
                valid_axis_ratios = axis_ratios[valid_axis_mask]
                f.write("  Mean axis ratios:\n")
                f.write(f"    b/a: {np.mean(valid_axis_ratios[:, 0]):.3f} ± {np.std(valid_axis_ratios[:, 0]):.3f}\n")
                f.write(f"    c/a: {np.mean(valid_axis_ratios[:, 1]):.3f} ± {np.std(valid_axis_ratios[:, 1]):.3f}\n")
                t = theory.triaxiality(valid_axis_ratios[:, 0], valid_axis_ratios[:, 1])
                t_pro, t_obl = theory.triaxiality_fractions(valid_axis_ratios[:, 0], valid_axis_ratios[:, 1])
                f.write("  Triaxiality T = (1 - (b/a)^2) / (1 - (c/a)^2):\n")
                f.write(f"    Mean T: {np.nanmean(t):.3f} ± {np.nanstd(t):.3f}\n")
                f.write(f"    Prolate shapes (T > 2/3): {t_pro:.1f}%\n")
                f.write(f"    Oblate shapes (T < 1/3): {t_obl:.1f}%\n")
            
            if np.any(valid_bbks_mask):
                valid_bbks_params = bbks_params[valid_bbks_mask]
                f.write("  BBKS parameters:\n")
                f.write(f"    Mean ellipticity (e): {np.mean(valid_bbks_params[:, 0]):.3f} ± {np.std(valid_bbks_params[:, 0]):.3f}\n")
                f.write(f"    Mean prolateness (p): {np.mean(valid_bbks_params[:, 1]):.3f} ± {np.std(valid_bbks_params[:, 1]):.3f}\n")
                prolate_percentage, oblate_percentage = theory.shape_fractions(valid_bbks_params[:, 1])
                f.write(f"    Prolate shapes (p < -{theory.PROLATE_CUT}): {prolate_percentage:.1f}%\n")
                f.write(f"    Oblate shapes (p > {theory.PROLATE_CUT}): {oblate_percentage:.1f}%\n")
        
        return {
            'minima_indices': minima_indices,
            'minima_eigenvalues': eigenvalues,
            'axis_ratios': shape_params['axis_ratios'],
            'bbks_params': shape_params['bbks_params'],
            'density_values': density_values
        }

    except FileNotFoundError:
        label = method if method != 'auto' else 'DTFE/PS-DTFE'
        print(f"  skipping snapshot {snapshot} (no {label} fields)")
        return None
    except Exception as e:
        print(f"  Error: {e}")
        return None

def plot_contour_axis_ratios(snapshots_data, snapshot_ids, output_path=None):
    plt.figure(figsize=(12, 9))
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.0)
    
    redshift_data = []
    for i, snapshot_id in enumerate(snapshot_ids):
        z = get_redshift(snapshot_id)
        if z is not None and snapshots_data[i] is not None:
            redshift_data.append((z, snapshot_id, snapshots_data[i]))
    
    redshift_data.sort(reverse=True)
    
    if not redshift_data:
        return
    
    colors = get_distinct_colors(len(redshift_data))
    
    x_grid = np.linspace(0, 1.0, 200)
    y_grid = np.linspace(0, 1.0, 200)
    X, Y = np.meshgrid(x_grid, y_grid)
    mask = Y <= X
    
    legend_elements = []
    for i, (redshift, snapshot_id, snapshot_data) in enumerate(redshift_data):
        axis_ratios = snapshot_data['axis_ratios']
        valid_data, _ = filter_valid_data(axis_ratios, 'axis_ratios')

        print(f"  z={redshift:.2f}: {len(valid_data)} valid axis ratio points")

        if len(valid_data) < 10:
            print("    Skipping - too few points (need at least 10)")
            continue

        b_a = valid_data[:, 0]
        c_a = valid_data[:, 1]

        print(f"    b/a range: [{np.min(b_a):.3f}, {np.max(b_a):.3f}]")
        print(f"    c/a range: [{np.min(c_a):.3f}, {np.max(c_a):.3f}]")

        try:
            draw_kde_contours(b_a, c_a, X, Y, mask, colors[i])

            legend_elements.append(Line2D([0], [0], color=colors[i], linewidth=2,
                                          label=f'z = {redshift:.2f}'))
        except Exception as e:
            print(f"    Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.0)
    plt.xlabel('b/a (Intermediate-to-Major Axis Ratio)')
    plt.ylabel('c/a (Minor-to-Major Axis Ratio)')
    style.set_title(plt.gca(), 'Evolution of Void Shape Distribution', fontsize=14)
    
    if legend_elements:
        plt.legend(handles=legend_elements, loc='lower right', title='Redshift')
    
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        save_figure(plt.gcf(), output_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_contour_bbks(snapshots_data, snapshot_ids, output_path=None):
    plt.figure(figsize=(12, 9))
    
    redshift_data = []
    for i, snapshot_id in enumerate(snapshot_ids):
        z = get_redshift(snapshot_id)
        if z is not None and snapshots_data[i] is not None:
            redshift_data.append((z, snapshot_id, snapshots_data[i]))
    
    redshift_data.sort(reverse=True)
    
    if not redshift_data:
        return
    
    colors = get_distinct_colors(len(redshift_data))
    
    max_e = 0.5
    for _, _, snapshot_data in redshift_data:
        bbks_params = snapshot_data['bbks_params']
        valid_data, _ = filter_valid_data(bbks_params, 'bbks_params')
        if len(valid_data) > 0:
            max_e = max(max_e, np.max(valid_data[:, 0]))
    
    max_e *= 1.1
    
    plt.xlim(0, max_e)
    plt.ylim(-max_e, max_e)
    
    e_grid = np.linspace(0, max_e, 200)
    p_grid = np.linspace(-max_e, max_e, 400)
    E, P = np.meshgrid(e_grid, p_grid)
    triangle_mask = np.logical_and(P >= -E, P <= E)
    
    # BBKS's (e, p) of ALL the minima of a Gaussian random field (spectrum-independent; theory.py, as lamina
    # population's shape percentiles): the contours enclosing the same fractions as the voids'
    th = theory.minima_shape_joint_pdf()
    TE, TP = np.meshgrid(th['e'], th['p'], indexing='ij')
    theory_levels = style.grid_hdr_levels(th['pdf'], CONTOUR_FRACTIONS)
    plt.contour(TE, TP, th['pdf'], levels=theory_levels, colors=['gray'],
                linestyles=['--'], alpha=0.6, linewidths=1.0)

    legend_elements = [Line2D([0], [0], color='gray', linestyle='--', linewidth=1.0,
                              label='Gaussian-field minima (BBKS)')]
    for i, (redshift, snapshot_id, snapshot_data) in enumerate(redshift_data):
        bbks_params = snapshot_data['bbks_params']
        valid_data, _ = filter_valid_data(bbks_params, 'bbks_params')

        print(f"  z={redshift:.2f}: {len(valid_data)} valid BBKS points")

        if len(valid_data) < 10:
            print("    Skipping - too few points (need at least 10)")
            continue

        e_values = valid_data[:, 0]
        p_values = valid_data[:, 1]

        print(f"    e range: [{np.min(e_values):.3f}, {np.max(e_values):.3f}]")
        print(f"    p range: [{np.min(p_values):.3f}, {np.max(p_values):.3f}]")

        prolate_percentage, oblate_percentage = theory.shape_fractions(p_values)
        axes_valid, _ = filter_valid_data(snapshot_data['axis_ratios'], 'axis_ratios') \
            if snapshot_data.get('axis_ratios') is not None else (np.empty((0, 2)), None)
        t_pro, t_obl = theory.triaxiality_fractions(axes_valid[:, 0], axes_valid[:, 1])
        t_text = f"; T: Pro={t_pro:.1f}%, Obl={t_obl:.1f}%" if np.isfinite(t_pro) else ""

        try:
            draw_kde_contours(e_values, p_values, E, P, triangle_mask, colors[i])

            legend_elements.append(Line2D([0], [0], color=colors[i], linewidth=2,
                                        label=f'z = {redshift:.2f}: Pro={prolate_percentage:.1f}%, Obl={oblate_percentage:.1f}% (p){t_text}'))
        except Exception as e:
            print(f"    Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    plt.plot([0, max_e], [0, max_e], 'k-', alpha=0.3)
    plt.plot([0, max_e], [0, -max_e], 'k-', alpha=0.3)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.4)
    
    plt.xlim(0, max_e)
    plt.ylim(-max_e, max_e)
    plt.xlabel('e (Ellipticity)')
    plt.ylabel('p (Prolateness)')
    style.set_title(plt.gca(), 'Evolution of Void Shape Distribution', fontsize=14)
    
    if legend_elements:
        plt.legend(handles=legend_elements, loc='lower right', title='Redshift')
    
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        save_figure(plt.gcf(), output_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def compute_snapshot_statistics(snapshots_data, snapshot_ids):
    rows = []
    for i, snapshot_id in enumerate(snapshot_ids):
        data = snapshots_data[i]
        z = get_redshift(snapshot_id)
        if data is None or z is None:
            continue
        ax, _ = filter_valid_data(data['axis_ratios'], 'axis_ratios')
        bbks, _ = filter_valid_data(data['bbks_params'], 'bbks_params')
        if len(ax) == 0 or len(bbks) == 0:
            continue
        e, p = bbks[:, 0], bbks[:, 1]
        rows.append({
            'z': z, 'snapshot': snapshot_id, 'n_voids': len(bbks),
            'mean_ca': np.mean(ax[:, 1]), 'mean_ba': np.mean(ax[:, 0]),
            'std_ca': np.std(ax[:, 1]), 'std_ba': np.std(ax[:, 0]),
            'mean_e': np.mean(e), 'mean_p': np.mean(p),
            'std_e': np.std(e), 'std_p': np.std(p),
            'prolate_frac': theory.shape_fractions(p)[0],
            'mean_T': float(np.nanmean(theory.triaxiality(ax[:, 0], ax[:, 1]))),
            'prolate_frac_T': theory.triaxiality_fractions(ax[:, 0], ax[:, 1])[0],
            'oblate_frac_T': theory.triaxiality_fractions(ax[:, 0], ax[:, 1])[1],
        })
    rows.sort(key=lambda r: -r['z'])
    return rows


def write_summary_table(rows, output_path):
    header = (f"{'z':>7} {'snap':>5} {'N_voids':>8} {'<c/a>':>7} {'s(c/a)':>7} "
              f"{'<b/a>':>7} {'s(b/a)':>7} {'<e>':>7} {'s(e)':>7} "
              f"{'<p>':>7} {'s(p)':>7} {'prolate%':>9} {'<T>':>7} {'T-prol%':>8} {'T-obl%':>7}")
    lines = [header, '-' * len(header)]
    for r in rows:
        lines.append(f"{r['z']:7.2f} {r['snapshot']:>5} {r['n_voids']:8d} "
                     f"{r['mean_ca']:7.3f} {r['std_ca']:7.3f} "
                     f"{r['mean_ba']:7.3f} {r['std_ba']:7.3f} "
                     f"{r['mean_e']:7.3f} {r['std_e']:7.3f} "
                     f"{r['mean_p']:7.3f} {r['std_p']:7.3f} {r['prolate_frac']:9.1f} "
                     f"{r['mean_T']:7.3f} {r['prolate_frac_T']:8.1f} {r['oblate_frac_T']:7.1f}")
    Path(output_path).write_text('\n'.join(lines) + '\n')
    print(f"  Summary table written: {output_path}")


def plot_distribution_evolution(snapshots_data, snapshot_ids, column, xlabel, output_path):
    plt.figure(figsize=style.FIGSIZE['large'])

    redshift_data = []
    for i, snapshot_id in enumerate(snapshot_ids):
        z = get_redshift(snapshot_id)
        if z is not None and snapshots_data[i] is not None:
            redshift_data.append((z, snapshot_id, snapshots_data[i]))
    redshift_data.sort(reverse=True)
    if not redshift_data:
        return

    colors = get_distinct_colors(len(redshift_data))
    x = np.linspace(0, 1, 400)
    for i, (z, snapshot_id, data) in enumerate(redshift_data):
        valid, _ = filter_valid_data(data['axis_ratios'], 'axis_ratios')
        if len(valid) < 10:
            continue
        vals = valid[:, column]
        try:
            kde = gaussian_kde(vals, bw_method='scott')
            plt.plot(x, kde(x), color=colors[i], lw=2, label=f'z = {z:.2f}')
        except Exception as err:
            print(f"    KDE failed for z={z:.2f}: {err}")
            continue

    plt.xlabel(xlabel)
    plt.ylabel('Probability density')
    plt.xlim(0, 1)
    plt.legend(title='Redshift', ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    save_figure(plt.gcf(), output_path, bbox_inches='tight')
    plt.close()


def _evolution_panel(zp1, series, ylabel, output_path):
    fig, ax = plt.subplots(figsize=style.FIGSIZE['single'])
    for y, spread, sem, kwargs in series:
        y = np.asarray(y, dtype=float)
        if sem is not None:
            container = ax.errorbar(zp1, y, yerr=np.asarray(sem, dtype=float),
                                    lw=2, capsize=2, **kwargs)
            line = container[0]
        else:
            line, = ax.plot(zp1, y, lw=2, **kwargs)
        if spread is not None:
            s = np.asarray(spread, dtype=float)
            ax.fill_between(zp1, y - s, y + s, color=line.get_color(),
                            alpha=0.15, lw=0)
    ax.set_ylabel(ylabel)
    ax.set_xlabel('$1 + z$')
    if any(kw.get('label') for *_, kw in series):
        ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale('log')
    ax.invert_xaxis()
    plt.tight_layout()
    save_figure(fig, output_path, bbox_inches='tight')
    plt.close(fig)


def plot_shape_evolution_summary(rows, output_dir):
    if len(rows) < 2:
        return
    zp1 = np.array([1 + r['z'] for r in rows])
    output_dir = Path(output_dir)

    def sem(std_key):
        return [r[std_key] / np.sqrt(r['n_voids']) for r in rows]

    _evolution_panel(zp1, [
        ([r['mean_e'] for r in rows], [r['std_e'] for r in rows],
         sem('std_e'), dict(marker='o', label='ellipticity $e$')),
        ([r['mean_p'] for r in rows], [r['std_p'] for r in rows],
         sem('std_p'), dict(marker='s', label='prolateness $p$')),
    ], 'BBKS shape parameters', output_dir / 'evolution_bbks_parameters.png')

    _evolution_panel(zp1, [
        ([r['mean_ca'] for r in rows], [r['std_ca'] for r in rows],
         sem('std_ca'), dict(marker='o', label='$c/a$')),
        ([r['mean_ba'] for r in rows], [r['std_ba'] for r in rows],
         sem('std_ba'), dict(marker='s', label='$b/a$')),
    ], 'Axis ratios', output_dir / 'evolution_axis_ratios.png')

    prolate_sem = [100.0 * np.sqrt((r['prolate_frac'] / 100.0)
                                   * (1.0 - r['prolate_frac'] / 100.0)
                                   / r['n_voids']) for r in rows]
    prolate_sem_t = [100.0 * np.sqrt((r['prolate_frac_T'] / 100.0)
                                     * (1.0 - r['prolate_frac_T'] / 100.0)
                                     / r['n_voids']) for r in rows]
    _evolution_panel(zp1, [
        ([r['prolate_frac'] for r in rows], None, prolate_sem,
         dict(marker='o', color='tab:red', label=f'BBKS $p < -{theory.PROLATE_CUT}$')),
        ([r['prolate_frac_T'] for r in rows], None, prolate_sem_t,
         dict(marker='s', color='tab:purple', label='axes $T > 2/3$')),
    ], 'Prolate fraction [%]', output_dir / 'evolution_prolate_fraction.png')

    _evolution_panel(zp1, [
        ([r['n_voids'] for r in rows], None, None,
         dict(marker='o', color='tab:gray')),
    ], 'Number of voids', output_dir / 'evolution_void_count.png')


def create_evolution_summary(snapshots_data, snapshot_ids):

    print("\nCreating evolution summary plots")

    valid_data = []
    for i, snapshot_id in enumerate(snapshot_ids):
        if snapshots_data[i] is not None:
            redshift = get_redshift(snapshot_id)
            if redshift is not None:
                valid_data.append((redshift, snapshot_id, snapshots_data[i]))

    if len(valid_data) < 2:
        print("  Need at least 2 valid snapshots")
        return

    valid_data.sort(reverse=True)
    valid_snapshot_ids = [item[1] for item in valid_data]
    valid_snapshots_data = [item[2] for item in valid_data]

    axis_ratios_contour_path = Path(OUTPUT_DIR) / 'axis_ratios_contour.png'
    bbks_contour_path = Path(OUTPUT_DIR) / 'bbks_contour.png'

    plot_contour_axis_ratios(valid_snapshots_data, valid_snapshot_ids, output_path=axis_ratios_contour_path)
    plot_contour_bbks(valid_snapshots_data, valid_snapshot_ids, output_path=bbks_contour_path)

    plot_distribution_evolution(valid_snapshots_data, valid_snapshot_ids, 1,
                                'c/a (Minor-to-Major Axis Ratio)',
                                Path(OUTPUT_DIR) / 'c_a_distribution.png')
    plot_distribution_evolution(valid_snapshots_data, valid_snapshot_ids, 0,
                                'b/a (Intermediate-to-Major Axis Ratio)',
                                Path(OUTPUT_DIR) / 'b_a_distribution.png')

    rows = compute_snapshot_statistics(valid_snapshots_data, valid_snapshot_ids)
    plot_shape_evolution_summary(rows, Path(OUTPUT_DIR))
    write_summary_table(rows, Path(OUTPUT_DIR) / 'void_shape_table.txt')

def main():

    parser = make_parser("Void shape (axis-ratio / BBKS) contour evolution across snapshots.")
    args = parser.parse_args()

    print("Starting void shape evolution analysis")
    print(f"Data directory: {sim_dir(args.sim, args.data_root)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Processing {len(config.SNAPSHOT_TO_REDSHIFT)} snapshots")
    print("Method: FFT-based Hessian computation")

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    items = list(config.SNAPSHOT_TO_REDSHIFT.items())
    snapshots_data, failed_snapshots = run_series(            # None in snapshots_data where a snapshot failed
        items, lambda snapshot, redshift: process_snapshot(snapshot, redshift, args.sim, args.method, args.prefix,
                                                           args.data_root))
    snapshot_ids = [snapshot for snapshot, _ in items]
    processed_snapshots = sum(r is not None for r in snapshots_data)

    if processed_snapshots > 1:
        try:
            create_evolution_summary(snapshots_data, snapshot_ids)
        except Exception as e:
            print(f"\nError creating evolution summary: {e}")
    
    report_series(processed_snapshots, len(config.SNAPSHOT_TO_REDSHIFT), failed_snapshots)

    print(f"Output saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
