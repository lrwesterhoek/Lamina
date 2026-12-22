"""Resolution and estimator convergence of the void statistics: are the R_v distribution, the distinct-void abundance
and the stacked profiles properties of the voids, or of the grid, the particle mass, the field estimator?"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import tempfile
from pathlib import Path

import numpy as np

from dtfelib import config
from dtfelib import settings, lamina
from dtfelib.cli import make_parser, use_data_root, snapshot_ladder, add_out_arg
from dtfelib import figures as style

FIGURE_ROOT = Path(config.figures_path("void_convergence"))
CROSSBOX_ROOT = Path(config.figures_path("void_crossbox"))
DEFAULT_Z = (0.0, 1.0)
DEFAULT_RV_RANGE = (2.5, 5.0)        # the stacks' R_v range in smoothing lengths (plot_void_crossbox's)
DEFAULT_FACTORS = (2, 4)             # block-averaging factors: 512^3 -> 256^3, 128^3 (lamina convergence's)
DEFAULT_MATCH_SIGMA = 1.0            # match radius in smoothing lengths (lamina convergence's)
DEFAULT_POINTS = 400                 # points per profile shell (lamina profiles')
CROSSBOX_SIGMA_MPC = config.CROSSBOX_SMOOTHING_MPC          # plot_void_crossbox.DEFAULT_SIGMA_MPC
Z_TOLERANCE = 0.05
PER_VOLUME = 1.0e6                   # densities per (100 Mpc)^3


def set_name(method, prefix) -> str:
    """The grid set a run reads: the method for its own default grids ('ps_output.' / 'output.'), else
    the prefix -- lagrangian.link_tag's and plot_void_population's name_tag rule. The output names carry it, so a
    --prefix run never replaces the default set's figure, txt and npz."""
    default_prefix = {"ps": "ps_output.", "dtfe": "output."}
    if not prefix or str(prefix).rstrip(".") + "." == default_prefix.get(method):
        return method
    return str(prefix).rstrip(".")


def snap_near(ladder, ztab, z):
    """The snapshot of 'ladder' nearest z within Z_TOLERANCE, or None."""
    best = min(ladder, key=lambda s: abs(float(ztab.get(s, np.inf)) - z), default=None)
    return best if best is not None and abs(float(ztab.get(best, np.inf)) - z) <= Z_TOLERANCE else None


def _match_of(t, pre) -> dict:
    """convergence.match's dict from a 'lamina convergence' table's arrays under 'pre'."""
    m = {k: np.asarray(t[f"{pre}{k}"]) for k in ("ref", "test", "test_rows", "dist_mpc", "r_v_ref", "r_v_test",
                                                  "delta_ref", "delta_test")}
    m["mutual"] = np.asarray(t[f"{pre}mutual"]).astype(bool)
    m["ratio"] = np.asarray(t[f"{pre}ratio"], dtype=float)           # R_v(test) / R_v(ref), NaN unmatched
    m["test_matched"] = np.asarray(t[f"{pre}test_matched"]).astype(bool)
    m["max_dist_mpc"] = float(t[f"@{pre}max_dist_mpc"])
    return m


def _summary_of(t, pre) -> dict:
    """convergence.match_summary's dict from the table."""
    s = {k: int(t[f"@{pre}{k}"]) for k in ("n_ref", "n_test", "n_matched", "n_mutual")}
    s.update({k: float(t[f"@{pre}{k}"]) for k in ("frac_ref_unmatched", "frac_test_unmatched", "offset_med_mpc",
                                                  "offset_med_sigma", "delta_diff_med")})
    s["ratio_pct"] = np.asarray(t[f"{pre}ratio_pct"], dtype=float)
    return s


def _dn_of(t, pre) -> dict:
    """dn/dlnR_v from the table: the bins' edges, the values, their Poisson errors and the counts."""
    return {"edges": np.asarray(t["dn_edges_mpc"], dtype=float), "dn": np.asarray(t[f"{pre}dn_dlnr"], dtype=float),
            "err": np.asarray(t[f"{pre}dn_dlnr_err"], dtype=float), "count": np.asarray(t[f"{pre}dn_count"])}


def grid_of(t) -> dict:
    """(a) from a 'lamina convergence' table: per grid (the full one, then each block average) the distinct voids'
    R_v, the stacked profile, the counts, and the match to the full grid."""
    bins = np.asarray(t["bins"])
    out = {"box": float(t["@box_mpc"]), "n": int(t["@n_grid"]), "sigma": float(t["@sigma_mpc"]), "levels": [],
           "velocity_weighting": str(t["@velocity_weighting"]),
           "velocity_weighting_why": str(t["@velocity_weighting_why"])}
    for L in range(int(t["@n_levels"])):
        pre = f"level{L}_"
        st = {"bins": bins, "count": np.array([int(t[f"@{pre}stack_count"])]),
              "profiled": int(t[f"@{pre}stack_profiled"]), "dropped": int(t[f"@{pre}stack_dropped"]),
              "density": {part: np.asarray(t[f"{pre}stack_density_{part}"]) for part in ("mean", "lo", "hi")}}
        st["density_max"] = (float(t[f"@{pre}stack_density_max"]), float(t[f"@{pre}stack_density_max_at"]))
        if f"{pre}stack_v_r_mean" in t:
            st["v_r"] = {part: np.asarray(t[f"{pre}stack_v_r_{part}"]) for part in ("mean", "lo", "hi")}
            st["v_r_max"] = (float(t[f"@{pre}stack_v_r_max"]), float(t[f"@{pre}stack_v_r_max_at"]))
        lev = {"n_grid": int(t[f"@{pre}n_grid"]), "factor": int(t[f"@{pre}factor"]), "r_v": np.asarray(t[f"{pre}r_v"]),
               "stack": st, "n_minima": int(t[f"@{pre}n_minima"]), "n_resolved": int(t[f"@{pre}n_resolved"]),
               "r_v_median": float(t[f"@{pre}r_v_median"]), "dn": _dn_of(t, pre),
               "summary": None, "match": None}
        if f"{pre}match_ref" in t:
            lev["match"], lev["summary"] = _match_of(t, f"{pre}match_"), _summary_of(t, f"{pre}match_")
        out["levels"].append(lev)
    return out


def grid_rows(snap, args, factors, work, log=print) -> dict:
    """(a) at one snapshot: 'lamina convergence' of its grids (the full grid and the block-averaged ones, matched;
    abundance and stacks)."""
    path = Path(work) / f"convergence_{int(snap):03d}.h5"
    lamina.run("convergence", *lamina.output_args(args.sim, snap, args.method, args.prefix, args.data_root), "-o", path,
               "--factors", *map(int, factors), "--match-sigma", repr(float(args.match_sigma)),
               "--rv-range", *[repr(float(r)) for r in args.rv_range], "--points", int(args.points),
               "--n-boot", int(args.n_boot), *([] if args.velocity else ["--no-velocity"]), *lamina.catalogue_args(),
               say=log)
    return grid_of(lamina.read_table(path))


def estimator_rows(s, args, work=None, log=print):
    """(c) at one snapshot: PS-DTFE (reference) against DTFE, matched ('lamina convergence --pair'); None (said)
    without both grids. The side of the run's --estimator reads the run's --prefix set (else a --prefix run's row (a)
    and row (c) would come from different sets); 'sets' names the two."""
    method, prefix = getattr(args, "method", "ps"), getattr(args, "prefix", None)
    root = getattr(args, "data_root", None)
    pfx = {m: (prefix if m == method else None) for m in ("ps", "dtfe")}
    sets = {m: set_name(m, pfx[m]) for m in ("ps", "dtfe")}
    try:
        have = all(lamina.has_grids(args.sim, s, m, pfx[m], root) for m in ("ps", "dtfe"))
    except Exception as e:                             # no data root, no such simulation
        log(f"  estimator: snapshot {s}: {e}: row (c) not drawn")
        return None
    if not have:
        log(f"  estimator: snapshot {s} lacks one estimator's grids (sets {sets['ps']} and {sets['dtfe']}): row (c) not "
            f"drawn")
        return None
    other = lamina.output_args(args.sim, s, "dtfe", pfx["dtfe"], root)[0]
    with tempfile.TemporaryDirectory(prefix="convergence_") as tmp:
        path = Path(work or tmp) / f"estimator_{int(s):03d}.h5"
        try:
            lamina.run("convergence", *lamina.output_args(args.sim, s, "ps", pfx["ps"], root), "--pair", other, "-o", path,
                       "--match-sigma", repr(float(args.match_sigma)), *lamina.catalogue_args(), say=log)
        except RuntimeError as e:
            log(f"  estimator: {e}: row (c) not drawn")
            return None
        t = lamina.read_table(path)
    m = _match_of(t, "")
    return {"box": float(t["@box_mpc"]), "n": int(t["@n_grid"]), "match": m, "summary": _summary_of(t, ""),
            "r_v_ps": m["r_v_ref"], "r_v_dtfe": np.asarray(t["r_v_pair"]), "pos_ps": np.asarray(t["pos_ref_mpc"]),
            "dn_ps": _dn_of(t, "ref_"), "dn_dtfe": _dn_of(t, "pair_"),
            "snap": int(s), "sets": sets}


def estimator_table(est, path):
    """(c)'s void-by-void table: one line per distinct PS-DTFE void."""
    m = est["match"]
    sets = est.get("sets", {"ps": "ps", "dtfe": "dtfe"})
    lines = [f"# {path.stem}: distinct PS-DTFE voids (grid set {sets['ps']}) matched to distinct DTFE voids (grid set "
             f"{sets['dtfe']}) within {m['max_dist_mpc']:.4g} Mpc",
             "# ps_row dtfe_row  x_mpc   y_mpc   z_mpc   r_v_ps  r_v_dtfe  ratio   offset_mpc  delta_ps  delta_dtfe  mutual"]
    for i in range(m["ref"].size):
        x = est["pos_ps"][i]
        ratio = m["ratio"][i]
        lines.append(f"{m['ref'][i]:7d} {m['test'][i]:8d} {x[0]:7.3f} {x[1]:7.3f} {x[2]:7.3f} {m['r_v_ref'][i]:7.3f} "
                     f"{m['r_v_test'][i]:8.3f} {ratio:7.3f} {m['dist_mpc'][i]:10.3f} {m['delta_ref'][i]:9.4f} "
                     f"{m['delta_test'][i]:10.4f} {int(m['mutual'][i]):6d}")
    path.write_text("\n".join(lines) + "\n")


def load_crossbox(args):
    """(b): the crossbox per-box results at the common sigma UNDER THIS PROCESS'S VOID GATE (plot_void_crossbox's own
    file tag, sigma_tag: '_gateellipsoid' under that gate; one of the other gate is left out); [] (said) when none is
    there. The gate matters: rows (a) and (b) are R_v statistics of one sample, so both must hold the same voids."""
    import plot_void_crossbox as cb
    d = Path(args.crossbox_dir).expanduser()
    tag = cb.sigma_tag(args.crossbox_smooth_mpc)
    out = []
    for p in sorted(d.glob(f"crossbox_*_{args.method}_{tag}.npz")):
        try:
            out.append(cb.load(p))
        except (OSError, ValueError, KeyError) as e:
            print(f"  crossbox: {p.name} unreadable ({e}), left out")
    if not out:
        print(f"  crossbox: no per-box products in {d} at sigma {args.crossbox_smooth_mpc:g} Mpc under the "
              f"{settings.void_gate()} gate (*_{tag}.npz): row (b) not drawn (run plot_void_crossbox.py first with the "
              f"same LAMINA_VOID_GATE, or give --crossbox-dir)")
    return out


def mass_summary(results, z):
    """(b) at z per box: (its crossbox result, the snapshot, its distinct voids' R_v, its row in the per-snapshot
    arrays)."""
    import plot_void_crossbox as cb
    rows = []
    for r in results:
        zz = np.asarray(r["redshift"], float)
        if not np.isfinite(zz).any() or np.nanmin(np.abs(zz - z)) > Z_TOLERANCE:
            continue
        snap = int(r["snaps"][np.nanargmin(np.abs(zz - z))])
        rows.append((r, snap, cb.r_v_at(r, snap), cb.snap_row(r, snap)))
    return rows


SIZES = ("void radius $R_v$ [Mpc]", "$dn/d\\ln R_v$ [(100 Mpc)⁻³]")
RATIO_BINS = np.linspace(0.4, 1.6, 31)


def draw(z, grid, est, cross, args, sigma, path):
    """One figure per question and quantity: '<path>_grid_<radius|offset|sizes|profile>', '_mass_<sizes|radius|evolution|
    profile>' and '_estimator_<radius|offset|sizes|depth>'. A question without its data is said in the log and draws
    nothing; the matched and unmatched counts are in the table beside the figures."""
    at = style.at_redshift(z)

    def done(fig, ax, name, *heading):
        style.legend(ax)
        style.title(ax, *heading)
        style.save_figure(fig, style.part(path, name))

    def sizes(ax, edges, dn, err, count, color, label):
        ok = np.asarray(count) > 0
        style.line(ax, np.sqrt(edges[1:] * edges[:-1])[ok], np.asarray(dn)[ok] * PER_VOLUME, err=np.asarray(err)[ok] * PER_VOLUME,
                   color=color, label=label)

    def sizes_axes(ax):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlabel=SIZES[0], ylabel=SIZES[1])
        style.log_ticks(ax.xaxis)

    def histogram(ax, values, bins, color, label=None, **kw):
        ax.hist(values[np.isfinite(values)], bins=bins, histtype="step", lw=1.8, color=color, label=label, **kw)

    def profile_axes(ax):
        style.level(ax, 1)
        ax.set(xlabel="distance from the centre r/$R_v$", ylabel=style.MAP_LABELS["density"])

    # ---- (a) grid resolution, the same particles
    if grid is None:
        print(f"  (a) grid resolution: no grids at z = {z:g}, no figures")
    else:
        what = ("grid resolution", args.sim, at)
        figs = {k: style.line_figure() for k in ("radius", "offset", "sizes", "profile")}
        for c, lev in zip(style.shades(len(grid["levels"])), grid["levels"]):
            lab = f"{lev['n_grid']}³ grid"
            if lev["summary"] is not None:
                m = lev["match"]
                ok = m["test"] >= 0
                histogram(figs["radius"][1], m["ratio"][ok], RATIO_BINS, c, lab)
                histogram(figs["offset"][1], m["dist_mpc"][ok] / sigma, np.linspace(0, args.match_sigma, 21), c, lab)
            d = lev["dn"]
            sizes(figs["sizes"][1], d["edges"], d["dn"], d["err"], d["count"], c, lab)
            st = lev["stack"]
            if np.isfinite(st["density"]["mean"][0]).any():
                style.line(figs["profile"][1], st["bins"], st["density"]["mean"][0], color=c, label=lab, marker=None,
                           band=(st["density"]["lo"][0], st["density"]["hi"][0]))
        style.level(figs["radius"][1], x=1)
        figs["radius"][1].set(xlabel=f"$R_v$ / $R_v$ on the {grid['levels'][0]['n_grid']}³ grid", ylabel="number of voids")
        figs["offset"][1].set(xlabel="distance between the centres / smoothing length", ylabel="number of voids")
        sizes_axes(figs["sizes"][1])
        profile_axes(figs["profile"][1])
        for name, (fig, ax) in figs.items():
            done(fig, ax, f"grid_{name}", *what)
    # ---- (b) mass resolution (other boxes, common sigma)
    rows = mass_summary(cross, z) if cross else []
    if not rows:
        print("  (b) particle mass: " + ("no products of plot_void_crossbox.py at a smoothing of "
              f"{args.crossbox_smooth_mpc:g} Mpc (--crossbox-dir)" if not cross else f"no box has a snapshot at z = {z:g}") + ", no figures")
    else:
        sig_b = float(cross[0]["sigma_mpc"])
        bc = dict(zip([str(r["sim"]) for r in cross], style.shades(len(cross)) if len(cross) > len(style.COLORS) else style.COLORS))
        figs = {k: style.line_figure() for k in ("sizes", "radius", "evolution", "profile")}
        for r, _snap, rv, j in rows:                     # lamina population's dn/dlnR_v and R_v percentiles
            sim = str(r["sim"])
            sizes(figs["sizes"][1], np.asarray(r["dn_edges_mpc"][j], float), r["dn_dlnr"][j], r["dn_dlnr_err"][j], r["dn_count"][j],
                  bc[sim], sim)
            if rv.size:
                histogram(figs["radius"][1], rv / sig_b, np.linspace(0, 10, 26), bc[sim], sim, density=True)
        zs = []
        for r in cross:
            sim, zz = str(r["sim"]), np.asarray(r["redshift"], float)
            lo, med, hi = np.asarray(r["r_v_pct"], float).T
            zs.extend(zz[np.isfinite(zz)])
            style.line(figs["evolution"][1], 1 + zz, med, color=bc[sim], label=sim, band=(lo, hi))
            i = int(np.argmin(np.abs(np.asarray(r["pz_target"], float) - z)))
            if abs(float(r["pz_target"][i]) - z) < 1e-9 and np.isfinite(r["pz_density_mean"][i]).any():
                style.line(figs["profile"][1], r["pz_bins"], r["pz_density_mean"][i], color=bc[sim], label=sim, marker=None,
                           band=(r["pz_density_lo"][i], r["pz_density_hi"][i]))
        sizes_axes(figs["sizes"][1])
        figs["radius"][1].set(xlabel="void radius $R_v$ / smoothing length", ylabel="probability density")
        style.redshift_axis(figs["evolution"][1], np.unique(zs))
        figs["evolution"][1].set_ylabel("median void radius $R_v$ [Mpc]")
        profile_axes(figs["profile"][1])
        for name, (fig, ax) in figs.items():
            done(fig, ax, f"mass_{name}", "particle mass", None if name == "evolution" else at)
    # ---- (c) estimator
    if est is None:
        print(f"  (c) estimator: no snapshot at z = {z:g} with both DTFE and PS-DTFE grids, no figures")
    else:
        what = ("DTFE and PS-DTFE", args.sim, at)
        m = est["match"]
        ok = m["test"] >= 0
        fig, ax = style.line_figure()
        histogram(ax, m["ratio"][ok], RATIO_BINS, style.COLORS[0])
        style.level(ax, x=1)
        ax.set(xlabel="$R_v$ in DTFE / $R_v$ in PS-DTFE", ylabel="number of voids")
        done(fig, ax, "estimator_radius", *what)
        fig, ax = style.line_figure()
        histogram(ax, m["dist_mpc"][ok] / sigma, np.linspace(0, args.match_sigma, 21), style.COLORS[0])
        ax.set(xlabel="distance between the centres / smoothing length", ylabel="number of voids")
        done(fig, ax, "estimator_offset", *what)
        fig, ax = style.map_figure()
        ax.scatter(m["delta_ref"][ok], m["delta_test"][ok], s=10, lw=0, color=style.COLORS[0], alpha=0.7)
        low = min(-1.0, np.nanmin(m["delta_ref"]) if m["delta_ref"].size else -1.0)
        ax.plot([low, 0], [low, 0], color=style.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set(xlabel=style.MAP_LABELS["delta"] + " at the centre, PS-DTFE", ylabel=style.MAP_LABELS["delta"] + " at the centre, DTFE",
               aspect="equal")
        done(fig, ax, "estimator_depth", *what)
        fig, ax = style.line_figure()
        for d, lab, c in ((est["dn_ps"], "PS-DTFE", style.COLORS[0]), (est["dn_dtfe"], "DTFE", style.COLORS[1])):
            sizes(ax, d["edges"], d["dn"], d["err"], d["count"], c, lab)
        sizes_axes(ax)
        done(fig, ax, "estimator_sizes", *what)


def summary_lines(z, snap, grid, est, cross, sigma):
    L = [f"z = {z:g} (snapshot {snap}), sigma {sigma:.6g} Mpc"]
    if grid is None:
        L.append("  (a) not measured: no grids, or the snapshot refused (see the log)")
    else:
        if grid.get("velocity_weighting"):
            L.append(f"  (a) coarse velocity: {grid['velocity_weighting']}-weighted block means "
                     f"({grid.get('velocity_weighting_why', '')})")
        L.append("  (a) grid    n_grid  minima  resolved  distinct  median R_v  matched  mutual  native_unmatched  "
                 "coarse_unmatched  R_v ratio 16/50/84       offset [Mpc] [sigma]")
        for lev in grid["levels"]:
            s = lev["summary"]
            med = lev["r_v_median"]
            row = (f"           {lev['n_grid']:6d} {lev['n_minima']:7d} {lev['n_resolved']:9d} {lev['r_v'].size:9d} "
                   f"{med:10.3f}")
            if s is not None:
                pc = s["ratio_pct"]
                row += (f" {s['n_matched']:8d} {s['n_mutual']:7d} {s['frac_ref_unmatched']:17.3f} "
                        f"{s['frac_test_unmatched']:17.3f}  {pc[0]:.3f} {pc[1]:.3f} {pc[2]:.3f}"
                        f"       {s['offset_med_mpc']:.3f} {s['offset_med_sigma']:.3f}")
            L.append(row)
            st = lev["stack"]
            mean = st["density"]["mean"][0]
            if np.isfinite(mean).any():
                dmax, dat = st["density_max"]
                vmax, vat = st.get("v_r_max", (np.nan, np.nan))
                L.append(f"             stack: {int(st['count'][0])} voids, rho/rho_bar at r/R_v = 0.1: {mean[0]:.3f}, "
                         f"max {dmax:.3f} at {dat:.2f}"
                         + (f"; v_r max {vmax:.1f} km/s at {vat:.2f}" if np.isfinite(vmax) else ""))
    rows = mass_summary(cross, z) if cross else []
    if not rows:
        L.append("  (b) not drawn: no crossbox products at this z")
    for r, s, rv, j in rows:
        pc = np.asarray(r["r_v_pct"][j], float)
        L.append(f"  (b) {str(r['sim']):14s} snap {s:3d}: {rv.size:5d} distinct, "
                 f"{float(r['counted_per_mpc3'][j]) * PER_VOLUME:7.1f} per (100 Mpc)^3, "
                 f"R_v {pc[0]:.3f} {pc[1]:.3f} {pc[2]:.3f} Mpc")
    if est is None:
        L.append("  (c) not drawn: no snapshot with both estimators' grids")
    else:
        s = est["summary"]
        pc = s["ratio_pct"]
        sets = est.get("sets", {"ps": "ps", "dtfe": "dtfe"})
        if sets != {"ps": "ps", "dtfe": "dtfe"}:
            L.append(f"  (c) grid sets: PS-DTFE {sets['ps']}, DTFE {sets['dtfe']}")
        L.append(f"  (c) PS-DTFE {s['n_ref']} vs DTFE {s['n_test']} distinct: matched {s['n_matched']} ({s['n_mutual']} "
                 f"mutual), unmatched {s['frac_ref_unmatched']:.3f} / {s['frac_test_unmatched']:.3f}, R_v ratio "
                 f"DTFE/PS {pc[0]:.3f} {pc[1]:.3f} {pc[2]:.3f}, central delta DTFE - PS {s['delta_diff_med']:+.4f}")
    return L


def main(argv=None):
    p = make_parser("Resolution (grid, particle mass) and estimator convergence of the void statistics.")
    p.add_argument("--redshifts", dest="z", type=float, nargs="+", default=list(DEFAULT_Z), metavar="Z",
                   help="the redshifts (default 0 1)")
    p.add_argument("--factors", type=int, nargs="+", default=list(DEFAULT_FACTORS),
                   help="block-averaging factors of the grid (default 2 4: 512 -> 256, 128 cells)")
    p.add_argument("--match-sigma", type=float, default=DEFAULT_MATCH_SIGMA,
                   help=f"match radius in smoothing lengths (default {DEFAULT_MATCH_SIGMA:g})")
    p.add_argument("--rv-range", type=float, nargs=2, default=list(DEFAULT_RV_RANGE), metavar=("LO", "HI"),
                   help="the stacks' R_v range in smoothing lengths (default 2.5 5)")
    p.add_argument("--points", type=int, default=DEFAULT_POINTS, help="points per profile shell")
    p.add_argument("--n-boot", type=int, default=200, help="bootstrap resamples of the stacks")
    p.add_argument("--no-velocity", dest="velocity", action="store_false",
                   help="skip the velocity grid (the stacks' v_r, in the txt and npz, is then left out; saves 1.6 GB "
                        "at 512 cubed)")
    p.add_argument("--crossbox-dir", type=Path, default=CROSSBOX_ROOT,
                   help=f"where plot_void_crossbox.py's per-box .npz files are (default {CROSSBOX_ROOT})")
    p.add_argument("--crossbox-smooth-mpc", type=float, default=CROSSBOX_SIGMA_MPC,
                   help=f"their common sigma in Mpc (default {CROSSBOX_SIGMA_MPC})")
    add_out_arg(p, f"{FIGURE_ROOT}/<sim>")
    settings.add_smoothing_mpc_arg(p)
    args = p.parse_args(argv)
    style.apply()
    settings.apply_smoothing_args(args, "void-convergence")
    method = "ps" if args.method == "auto" else args.method
    args.method = method
    name = set_name(method, args.prefix)                 # 'ps' / 'dtfe' for the default grids: untagged names
    tag = "" if name == method else f"_{name}"
    use_data_root(args.data_root)
    ztab = lamina.redshift_table(args.sim)
    ladder = snapshot_ladder(args.sim, args.data_root)
    sigma = settings.smoothing_length_mpc()
    out_dir = (args.out or FIGURE_ROOT / args.sim / settings.smoothing_tag()).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    cross = load_crossbox(args)
    lines, arrays, written = [f"{args.sim} ({name}), sigma {sigma:.6g} Mpc = {config.SMOOTHING_SIGMA_CELLS:g} cells, "
                              f"factors {args.factors}, match within {args.match_sigma:g} sigma"], {}, []
    for z in args.z:
        snap = snap_near(ladder, ztab, z)
        grid = est = None
        print(f"\n== z = {z:g}: snapshot {snap}")
        if snap is not None:
            with tempfile.TemporaryDirectory(prefix="convergence_") as work:
                if not lamina.has_grids(args.sim, snap, method, args.prefix, args.data_root):
                    print(f"  (a): no {method} grids at snapshot {snap}")
                else:
                    try:
                        grid = grid_rows(snap, args, args.factors, work)
                    except RuntimeError as e:          # lamina refused (the header's frame, a grid it can't read): said
                        print(f"  (a): snapshot {snap} REFUSED: {e}")
                est = estimator_rows(snap, args, work)
            if est is not None:
                tab = out_dir / f"estimator_voids_{snap:03d}{tag}.txt"
                estimator_table(est, tab)
                written.append(tab)
        lines += summary_lines(z, snap, grid, est, cross, sigma)
        zt = f"z{z:.2f}"
        if grid is not None:
            if grid.get("velocity_weighting"):
                arrays[f"{zt}_velocity_weighting"] = np.array(grid["velocity_weighting"])
            for lev in grid["levels"]:
                k = f"{zt}_n{lev['n_grid']}"
                arrays[f"{k}_r_v"] = lev["r_v"]
                arrays[f"{k}_stack_density"] = lev["stack"]["density"]["mean"][0]
                if "v_r" in lev["stack"]:
                    arrays[f"{k}_stack_v_r"] = lev["stack"]["v_r"]["mean"][0]
                if lev["summary"] is not None:
                    arrays[f"{k}_ratio_pct"] = lev["summary"]["ratio_pct"]
                    arrays[f"{k}_unmatched"] = np.array([lev["summary"]["frac_ref_unmatched"],
                                                         lev["summary"]["frac_test_unmatched"]])
                    arrays[f"{k}_r_v_matched"] = np.stack([lev["match"]["r_v_ref"], lev["match"]["r_v_test"]])
        if est is not None:
            arrays[f"{zt}_estimator_r_v_matched"] = np.stack([est["match"]["r_v_ref"], est["match"]["r_v_test"]])
        path = out_dir / f"convergence_{name}_{zt}.png"
        draw(z, grid, est, cross, args, sigma, path)
        written.append(path)
    print("\n" + "\n".join(lines))
    table = out_dir / f"convergence_{name}.txt"
    table.write_text("\n".join(lines) + "\n")
    np.savez_compressed(out_dir / f"convergence_{name}.npz", sigma_mpc=sigma, factors=np.array(args.factors),
                        match_sigma=args.match_sigma, grid_set=np.array(name), **arrays)
    print(f"-> {out_dir}: {', '.join(f'{q.stem}_*.png' for q in written)}, {table.name}, convergence_{name}.npz")


if __name__ == "__main__":
    main()
