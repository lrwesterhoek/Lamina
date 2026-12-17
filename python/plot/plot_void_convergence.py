"""Resolution and estimator convergence of the void statistics: are the R_v distribution, the distinct-void abundance
and the stacked profiles properties of the voids, or of the grid, the particle mass, the field estimator?"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    file tag, sigma_tag: '_gatenone' under LAMINA_VOID_GATE=none); [] (said) when none is there. The gate matters:
    rows (a) and (b) are R_v statistics, best taken ungated, so an ungated run must find the ungated files."""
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


def no_panel(ax, text):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=8, color="0.3", wrap=True)
    ax.set_xticks([]); ax.set_yticks([])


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


def draw(z, grid, est, cross, args, sigma, path):
    fig, axes = plt.subplots(3, 4, figsize=(19, 13))
    colors = plt.cm.viridis(np.linspace(0.05, 0.8, 4))
    # ---- (a) grid resolution
    if grid is None:
        for ax in axes[0]:
            no_panel(ax, f"(a) no grids at z = {z:g}")
    else:
        for c, lev in zip(colors, grid["levels"]):
            lab = f"{lev['n_grid']}$^3$" + ("" if lev["factor"] == 1 else f" (x{lev['factor']} block mean)")
            s = lev["summary"]
            if s is not None:
                m = lev["match"]
                ok = m["test"] >= 0
                ratio = m["ratio"][ok]
                axes[0, 0].hist(ratio[np.isfinite(ratio)], bins=np.linspace(0.4, 1.6, 31), histtype="step", lw=1.5,
                                color=c, label=f"{lab}: {s['ratio_pct'][1]:.3f}, {s['n_matched']}/{s['n_ref']} matched")
                axes[0, 1].hist(m["dist_mpc"][ok] / sigma, bins=np.linspace(0, args.match_sigma, 21), histtype="step",
                                lw=1.5, color=c, label=f"{lab}: unmatched {s['frac_ref_unmatched']:.0%} native, "
                                                       f"{s['frac_test_unmatched']:.0%} coarse")
            d = lev["dn"]
            mid = np.sqrt(d["edges"][1:] * d["edges"][:-1])
            ok = d["count"] > 0
            axes[0, 2].errorbar(mid[ok], d["dn"][ok] * PER_VOLUME, yerr=d["err"][ok] * PER_VOLUME, fmt="o-", ms=3, capsize=2,
                                color=c, label=f"{lab} (n={lev['r_v'].size})")
            st = lev["stack"]
            mean = st["density"]["mean"][0]
            if np.isfinite(mean).any():
                axes[0, 3].plot(st["bins"], mean, color=c, lw=1.5, label=f"{lab} ({int(st['count'][0])} voids)")
                axes[0, 3].fill_between(st["bins"], st["density"]["lo"][0], st["density"]["hi"][0], color=c, alpha=0.2)
            else:
                axes[0, 3].plot([], [], color=c, ls=":", label=f"{lab}: too few voids")
        axes[0, 0].axvline(1.0, color="gray", lw=0.7, ls=":")
        axes[0, 0].set_xlabel(r"$R_v$(coarse) / $R_v$(native), matched voids"); axes[0, 0].set_ylabel("voids")
        axes[0, 1].set_xlabel(r"centre offset / $\sigma$"); axes[0, 1].set_ylabel("voids")
        axes[0, 2].set_xscale("log"); axes[0, 2].set_yscale("log")
        axes[0, 2].set_xlabel(r"$R_v$ [Mpc]"); axes[0, 2].set_ylabel(r"$dn/d\ln R_v$ per $(100\,$Mpc$)^3$")
        axes[0, 3].axhline(1.0, color="gray", lw=0.7, ls=":")
        axes[0, 3].set_xlabel(r"$r / R_v$"); axes[0, 3].set_ylabel(r"$\rho/\bar\rho$ (stacked)")
        style.set_title(axes[0, 0], f"(a) grid resolution, same particles, sigma {sigma:.4g} Mpc")
        style.set_title(axes[0, 3], f"R_v {args.rv_range[0]:g}-{args.rv_range[1]:g} sigma")
        for ax in axes[0]:
            ax.grid(alpha=0.3); ax.legend(fontsize=7)
    # ---- (b) mass resolution (other boxes, common sigma)
    rows = mass_summary(cross, z) if cross else []
    if not rows:
        why = "no crossbox products" if not cross else f"no box has a snapshot at z = {z:g}"
        for ax in axes[1]:
            no_panel(ax, f"(b) mass resolution not drawn: {why}\n(plot_void_crossbox.py at sigma "
                         f"{args.crossbox_smooth_mpc:g} Mpc; --crossbox-dir)")
    else:
        sig_b = float(cross[0]["sigma_mpc"])
        bc = dict(zip([r["sim"] for r in cross], plt.cm.tab10(np.arange(len(cross)))))
        for r, snap, rv, j in rows:                      # lamina population's dn/dlnR_v and R_v percentiles
            sim = r["sim"]
            e_b = np.asarray(r["dn_edges_mpc"][j], float)
            m_b = np.sqrt(e_b[1:] * e_b[:-1])
            ok = np.asarray(r["dn_count"][j]) > 0
            axes[1, 0].errorbar(m_b[ok], r["dn_dlnr"][j][ok] * PER_VOLUME, yerr=r["dn_dlnr_err"][j][ok] * PER_VOLUME,
                                fmt="o-", ms=3, capsize=2, color=bc[sim], label=f"{sim} (n={rv.size})")
            if rv.size:
                axes[1, 1].hist(rv / sig_b, bins=np.linspace(0, 10, 26), density=True, histtype="step", lw=1.5,
                                color=bc[sim], label=f"{sim}: median {float(r['r_v_pct'][j][1]):.3g} Mpc")
        for r in cross:
            zz = np.asarray(r["redshift"], float)
            ok = np.isfinite(zz)
            pc = np.asarray(r["r_v_pct"], float)
            axes[1, 2].plot(zz[ok], pc[ok, 1], "o-", ms=4, color=bc[r["sim"]], label=str(r["sim"]))
            axes[1, 2].fill_between(zz[ok], pc[ok, 0], pc[ok, 2], color=bc[r["sim"]], alpha=0.12)
            i = int(np.argmin(np.abs(np.asarray(r["pz_target"], float) - z)))
            if abs(float(r["pz_target"][i]) - z) < 1e-9 and np.isfinite(r["pz_density_mean"][i]).any():
                axes[1, 3].plot(r["pz_bins"], r["pz_density_mean"][i], color=bc[r["sim"]], lw=1.5,
                                label=f"{r['sim']} ({int(r['pz_count'][i])} voids)")
                axes[1, 3].fill_between(r["pz_bins"], r["pz_density_lo"][i], r["pz_density_hi"][i], color=bc[r["sim"]],
                                        alpha=0.2)
        axes[1, 0].set_xscale("log"); axes[1, 0].set_yscale("log")
        axes[1, 0].set_xlabel(r"$R_v$ [Mpc]"); axes[1, 0].set_ylabel(r"$dn/d\ln R_v$ per $(100\,$Mpc$)^3$")
        axes[1, 1].set_xlabel(r"$R_v / \sigma$"); axes[1, 1].set_ylabel("pdf")
        axes[1, 2].set_xlabel("redshift z"); axes[1, 2].set_ylabel(r"median $R_v$ [Mpc] (16-84%)")
        axes[1, 2].invert_xaxis()
        axes[1, 3].axhline(1.0, color="gray", lw=0.7, ls=":")
        axes[1, 3].set_xlabel(r"$r / R_v$"); axes[1, 3].set_ylabel(r"$\rho/\bar\rho$ (stacked)")
        style.set_title(axes[1, 0], f"(b) particle mass: boxes at sigma {sig_b:.5g} Mpc (different ICs)")
        for ax in axes[1]:
            ax.grid(alpha=0.3); ax.legend(fontsize=7)
    # ---- (c) estimator
    if est is None:
        for ax in axes[2]:
            no_panel(ax, f"(c) estimator not drawn: no snapshot at z = {z:g}\nwith both DTFE (output.*) and "
                         "PS-DTFE (ps_output.*) grids")
    else:
        m, s = est["match"], est["summary"]
        ok = m["test"] >= 0
        ratio = m["ratio"][ok]
        axes[2, 0].hist(ratio[np.isfinite(ratio)], bins=np.linspace(0.4, 1.6, 31), histtype="step", lw=1.5,
                        color="tab:blue", label=f"median {s['ratio_pct'][1]:.3f}, {s['n_matched']}/{s['n_ref']} matched")
        axes[2, 0].axvline(1.0, color="gray", lw=0.7, ls=":")
        axes[2, 0].set_xlabel(r"$R_v$(DTFE) / $R_v$(PS-DTFE), matched voids")
        axes[2, 1].scatter(m["delta_ref"][ok], m["delta_test"][ok], s=8, color="tab:blue")
        lim = [min(-1.0, np.nanmin(m["delta_ref"]) if m["delta_ref"].size else -1.0), 0.0]
        axes[2, 1].plot(lim, lim, color="gray", lw=0.7, ls=":")
        axes[2, 1].set_xlabel(r"central $\delta$ PS-DTFE"); axes[2, 1].set_ylabel(r"central $\delta$ DTFE")
        for rv, d, lab, c in ((est["r_v_ps"], est["dn_ps"], "PS-DTFE", "tab:blue"),
                              (est["r_v_dtfe"], est["dn_dtfe"], "DTFE", "tab:orange")):
            mid = np.sqrt(d["edges"][1:] * d["edges"][:-1])
            okd = d["count"] > 0
            axes[2, 2].errorbar(mid[okd], d["dn"][okd] * PER_VOLUME, yerr=d["err"][okd] * PER_VOLUME, fmt="o-", ms=3, capsize=2,
                                color=c, label=f"{lab} (n={rv.size})")
        axes[2, 2].set_xscale("log"); axes[2, 2].set_yscale("log")
        axes[2, 2].set_xlabel(r"$R_v$ [Mpc]"); axes[2, 2].set_ylabel(r"$dn/d\ln R_v$ per $(100\,$Mpc$)^3$")
        axes[2, 3].hist(m["dist_mpc"][ok] / sigma, bins=np.linspace(0, args.match_sigma, 21), histtype="step", lw=1.5,
                        color="tab:blue", label=f"unmatched: {s['frac_ref_unmatched']:.0%} PS, {s['frac_test_unmatched']:.0%} DTFE")
        axes[2, 3].set_xlabel(r"centre offset / $\sigma$")
        sets = est.get("sets", {"ps": "ps", "dtfe": "dtfe"})
        style.set_title(axes[2, 0], f"(c) estimator, snapshot {est['snap']} (grid sets {sets['ps']} / {sets['dtfe']})")
        for ax in axes[2]:
            ax.grid(alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
    style.set_suptitle(fig, f"{args.sim}: void statistics against grid, particle mass and estimator, z = {z:g}")
    fig.tight_layout()
    style.save_figure(fig, path)
    plt.close(fig)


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
    print(f"-> {out_dir}: {', '.join(q.name for q in written)}, {table.name}, convergence_{name}.npz")


if __name__ == "__main__":
    main()
