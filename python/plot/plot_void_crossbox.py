"""The void population of several boxes (TNG50 / TNG100 / TNG300) side by side at ONE physical smoothing length."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dtfelib import config
from dtfelib import figures as style
from dtfelib.cli import add_out_arg, new_parser, add_estimator_arg, SMOOTH_MPC_ENV

DEFAULT_SIGMA_MPC = config.CROSSBOX_SMOOTHING_MPC   # 2.1625 = 10.0002 cells of TNG100-3-Dark (110.7 Mpc / 512;
                                      # production 10 cells = 2.16245 Mpc): the first comparison's, kept so its
                                      # results stay comparable; from config (one number everywhere)
DEFAULT_Z = (0.0, 0.5, 1.0)
DEFAULT_RV_RANGE = (2.5, 5.0)         # the common R_v range of the stacks, in smoothing lengths (profiles' upper bins)
Z_TOLERANCE = 0.05                    # a box's snapshot counts as 'at z' within this
FIGURE_ROOT = Path(config.figures_path("void_crossbox"))
PER_VOLUME = 1.0e6                    # densities per (100 Mpc)^3
# lamina population's per-snapshot numbers the figure and the table draw (densities per Mpc^3)
DENSITY_KEYS = ("resolved_fraction", "counted_per_mpc3", "counted_per_mpc3_err", "total_per_mpc3", "rv_all_per_mpc3")


def sigma_tag(sigma_mpc: float) -> str:
    """'s2.1625Mpc': the sigma in file names, six significant digits as settings.smoothing_tag (whose footprint part
    differs per box: it is in each box's .npz instead). A non-default void gate (LAMINA_VOID_GATE, inherited by the per-box
    workers) adds '_gateellipsoid', as settings.smoothing_tag does; 'load' checks the gate the .npz records."""
    from dtfelib import settings
    gate = settings.void_gate()
    return f"s{float(sigma_mpc):.6g}Mpc" + ("" if gate == settings.VOID_GATES[0] else f"_gate{gate}")


def worker_path(out_dir: Path, sim: str, method: str, sigma_mpc: float) -> Path:
    return Path(out_dir) / f"crossbox_{sim}_{method}_{sigma_tag(sigma_mpc)}.npz"


# ---------------------------------------------------------------------------------------------------------------
# the worker: ONE box, in a process whose config frame is that box's (LAMINA_SIM)
# ---------------------------------------------------------------------------------------------------------------

def measure(sim, method="ps", prefix=None, data_root=None, zs=DEFAULT_Z, rv_range_sigma=DEFAULT_RV_RANGE,
            points=None, n_boot=200, log=print) -> dict:
    """Every snapshot of 'sim' with grids: 'lamina population' (counts, R_v and shapes of the distinct resolved
    voids, dn/dlnR_v, the medians of e and p with their bootstrap interval, the Gaussian-field expectation of the
    shapes); at the snapshots nearest 'zs' (within Z_TOLERANCE) 'lamina profiles' of the distinct resolved voids in
    r/R_v, stacked over rv_range_sigma x sigma. This only collects lamina's tables."""
    import tempfile
    from dtfelib import lamina, settings
    from dtfelib.cli import use_data_root, require_data_root, snapshot_ladder

    use_data_root(data_root)                       # the redshift table and the ladder read it too
    data_root = require_data_root(data_root)
    sigma = settings.smoothing_length_mpc()
    ztab = lamina.redshift_table(sim)
    ladder = snapshot_ladder(sim, data_root)
    rows, refused = [], []
    with tempfile.TemporaryDirectory(prefix="crossbox_") as work:
        work = Path(work)
        for s in ladder:
            if not lamina.has_grids(sim, s, method, prefix):
                continue
            path = work / f"population_{int(s):03d}.h5"
            zs_ = float(ztab.get(s, np.nan))
            try:
                lamina.run("population", *lamina.output_args(sim, s, method, prefix), "-o", path,
                           "--shape-boot", int(n_boot), "--shape-seed", int(s), "--grf", "--grf-redshift", repr(zs_),
                           *lamina.catalogue_args(), say=None)
                t = lamina.read_table(path)
            except RuntimeError as e:                 # an unreadable file, a frame lamina refuses: said, left out
                log(f"  {sim} snap {s:3d}: left out: {e}")
                refused.append(s)
                continue
            st = {k: int(t[f"@{k}"]) for k in ("n_total", "n_bbks", "n_resolved", "n_deep", "n_counted", "n_no_rv",
                                               "n_overlapping", "n_rv_all")}
            st.update({k: float(t[f"@{k}"]) for k in DENSITY_KEYS})
            st.update({k: np.asarray(t[k], dtype=float) for k in ("r_v_pct", "e_pct", "p_pct", "e_med", "p_med",
                                                                  "grf_heights_e_pct", "grf_heights_p_pct",
                                                                  "grf_e_pct", "grf_p_pct", "grf_pdf_e_x", "grf_pdf_e",
                                                                  "edges_mpc", "abundance_dn_dlnr",
                                                                  "abundance_dn_dlnr_err")})
            st["abundance_count_bin"] = np.asarray(t["abundance_count_bin"], dtype=np.int64)
            st.update({f"_{k}": np.asarray(t[k], dtype=float) for k in ("r_v", "e", "p", "delta_valid")})
            rows.append({"snap": s, "z": zs_, "box": float(t["@box_mpc"]), "cell": float(t["@cell_mpc"]),
                         "n": int(t["@n_grid"]), "method": str(t["@method"]), "grf_gamma": float(t["@grf_gamma"]),
                         **st})
        if not rows:
            raise SystemExit(f"{sim}: no {method} void catalogue at any snapshot" + (f" ({len(refused)} refused)" if refused else ""))

        out = {"sim": sim, "method": rows[-1]["method"], "sigma_mpc": float(sigma),
               "sigma_cells": float(config.SMOOTHING_SIGMA_CELLS), "footprint": int(config.FOOTPRINT_SIZE),
               "cache_namespace": settings._param_hash(), "void_gate": settings.void_gate(),
               "box_mpc": rows[-1]["box"], "cell_mpc": rows[-1]["cell"],
               "n_grid": rows[-1]["n"], "refused": np.array(refused, dtype=int),
               "snaps": np.array([r["snap"] for r in rows]), "redshift": np.array([r["z"] for r in rows]),
               "box_per_snap": np.array([r["box"] for r in rows]),
               "r_v_pct": np.array([r["r_v_pct"] for r in rows]),
               "r_v_concat": np.concatenate([r["_r_v"] for r in rows]).astype(np.float64),
               "r_v_count": np.array([r["_r_v"].size for r in rows])}
        for k in ("n_total", "n_resolved", "n_deep", "n_counted", "n_no_rv", "n_overlapping", "n_rv_all", "n_bbks",
                  *DENSITY_KEYS):
            out[k] = np.array([r[k] for r in rows])
        # dn/dlnR_v of the distinct voids per snapshot (lamina's bins: 0.3-30 sigma)
        out.update(dn_edges_mpc=np.array([r["edges_mpc"] for r in rows]),
                   dn_dlnr=np.array([r["abundance_dn_dlnr"] for r in rows]),
                   dn_dlnr_err=np.array([r["abundance_dn_dlnr_err"] for r in rows]),
                   dn_count=np.array([r["abundance_count_bin"] for r in rows]))
        # the shapes: medians with their bootstrap interval, the percentiles, the Gaussian-field null at the
        # sample's own heights (with e's pdf) and over all minima, and the raw e, p (ragged, as r_v) for the
        # distributions
        out.update({k: np.array([r[k] for r in rows]) for k in ("e_med", "p_med", "e_pct", "p_pct")})
        out.update(grf_e_pct=np.array([r["grf_heights_e_pct"] for r in rows]),
                   grf_p_pct=np.array([r["grf_heights_p_pct"] for r in rows]))
        n_pdf = max(r["grf_pdf_e_x"].size for r in rows)
        out.update(grf_all_e_pct=rows[-1]["grf_e_pct"], grf_all_p_pct=rows[-1]["grf_p_pct"],
                   grf_gamma=rows[-1]["grf_gamma"],
                   grf_pdf_e_x=next((r["grf_pdf_e_x"] for r in rows if r["grf_pdf_e_x"].size), np.zeros(0)),
                   grf_pdf_e=np.array([r["grf_pdf_e"] if r["grf_pdf_e"].size else np.full(n_pdf, np.nan) for r in rows]),
                   e_concat=np.concatenate([r["_e"] for r in rows]).astype(np.float64),
                   p_concat=np.concatenate([r["_p"] for r in rows]).astype(np.float64),
                   delta_valid_concat=np.concatenate([r["_delta_valid"] for r in rows]).astype(np.float64),
                   e_count=np.array([r["_e"].size for r in rows]))

        # ---- the stacks at the target redshifts: one common R_v range in Mpc
        lo, hi = (float(k) * sigma for k in rv_range_sigma)
        zs = [float(z) for z in zs]
        out.update(pz_target=np.array(zs), pz_rv_range_mpc=np.array([lo, hi]), pz_rv_range_sigma=np.array(rv_range_sigma, float))
        snap_of = {}
        for zt in zs:
            near = min(rows, key=lambda r: abs(r["z"] - zt) if np.isfinite(r["z"]) else np.inf)
            snap_of[zt] = near["snap"] if np.isfinite(near["z"]) and abs(near["z"] - zt) <= Z_TOLERANCE else -1
        out["pz_snap"] = np.array([snap_of[z] for z in zs])
        out["pz_redshift"] = np.full(len(zs), np.nan)
        out["pz_count"], out["pz_profiled"], out["pz_dropped"] = (np.zeros(len(zs), int) for _ in range(3))
        tables = {}
        for i, zt in enumerate(zs):
            s = snap_of[zt]
            if s < 0:
                log(f"  {sim}: no snapshot within {Z_TOLERANCE} of z = {zt:g}")
                continue
            path = work / f"profiles_{int(s):03d}.h5"
            try:
                lamina.run("profiles", *lamina.output_args(sim, s, method, prefix), "-o", path, "--edges", repr(lo),
                           repr(hi), "--n-boot", int(n_boot), *(["--points", int(points)] if points else []),
                           *lamina.catalogue_args(), say=None)
                tables[i] = t = lamina.read_table(path)
            except RuntimeError as e:
                log(f"  {sim} snap {s:3d}: no profiles: {e}")
                continue
            out["pz_redshift"][i] = float(t["@redshift"])
            out["pz_count"][i] = int(t["count"][0])
            out["pz_profiled"][i] = len(t["index"])
            out["pz_dropped"][i] = int(t["@dropped"])
            log(f"  {sim} snap {s:3d} (z={out['pz_redshift'][i]:.2f}): {out['pz_count'][i]} of {out['pz_profiled'][i]} "
                f"profiled distinct voids with R_v in {lo:.3g}-{hi:.3g} Mpc ({out['pz_dropped'][i]} dropped by the wrap rule)")
        bins = next((np.asarray(t["bins"], dtype=np.float64) for t in tables.values()), np.zeros(0))
        out["pz_bins"] = bins
        for k in ("density", "v_r", "single"):
            for part in ("mean", "lo", "hi"):
                a = np.full((len(zs), bins.size), np.nan)
                for i, t in tables.items():
                    if f"{k}_{part}" in t:
                        a[i] = t[f"{k}_{part}"][0]
                out[f"pz_{k}_{part}"] = a
    return out


def worker_main(argv):
    p = new_parser(description="plot_void_crossbox.py's per-box worker (run by the script itself)")
    p.add_argument("--worker", type=Path, required=True, help="the .npz to write")
    p.add_argument("--sim", required=True)
    add_estimator_arg(p, choices=("ps", "dtfe"), default="ps")
    p.add_argument("--prefix", default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--smooth-mpc", type=float, required=True)
    p.add_argument("--redshifts", dest="z", type=float, nargs="+", default=list(DEFAULT_Z))
    p.add_argument("--rv-range", type=float, nargs=2, default=list(DEFAULT_RV_RANGE))
    p.add_argument("--points", type=int, default=None)
    p.add_argument("--n-boot", type=int, default=200)
    a = p.parse_args(argv)
    from dtfelib import settings
    if os.environ.get("LAMINA_SIM", a.sim) != a.sim:
        raise SystemExit(f"the worker for {a.sim} runs under LAMINA_SIM={os.environ['LAMINA_SIM']}: config's frame is not its")
    settings.apply_smoothing_args(a, f"crossbox {a.sim}")
    res = measure(a.sim, a.method, a.prefix, a.data_root, a.z, a.rv_range, a.points, a.n_boot)
    a.worker.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.worker.with_name(a.worker.name + ".partial.npz")
    np.savez_compressed(tmp, **res)
    tmp.replace(a.worker)                          # whole or not at all: --replot never reads half a file


def run_worker(sim, args, path) -> int:
    """One box in its own process (LAMINA_SIM=sim), its log passed through; the exit code."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(path), "--sim", sim, "--estimator", args.method,
           "--smooth-mpc", repr(float(args.smooth_mpc)), "--redshifts", *[repr(float(z)) for z in args.z],
           "--rv-range", *[repr(float(r)) for r in args.rv_range], "--n-boot", str(args.n_boot)]
    for flag, val in (("--prefix", args.prefix), ("--data-root", args.data_root), ("--points", args.points)):
        if val is not None:
            cmd += [flag, str(val)]
    env = dict(os.environ, LAMINA_SIM=sim)
    env.pop(SMOOTH_MPC_ENV, None)                 # the sigma is --smooth-mpc's, whatever the shell exports
    print(f"\n=== {sim}")
    return subprocess.call(cmd, env=env)


# ---------------------------------------------------------------------------------------------------------------
# the figure
# ---------------------------------------------------------------------------------------------------------------

def load(path) -> dict:
    """A worker's .npz, its scalars (the sim's name, sigma, the box) as Python values. ValueError for one written
    before lamina gave the densities and dn/dlnR, or with another void gate than this process's (one that names none
    has the ellipsoid gate's voids): run the worker again, without --replot."""
    from dtfelib import settings
    with np.load(path, allow_pickle=False) as f:
        res = {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}
    missing = [k for k in (*DENSITY_KEYS, "dn_dlnr") if k not in res]
    if missing:
        raise ValueError(f"{Path(path).name} was written by an older version (no {', '.join(missing)}): run "
                         "plot_void_crossbox.py without --replot to measure the box again")
    if (made := str(res.get("void_gate", "ellipsoid"))) != settings.void_gate():
        raise ValueError(f"{Path(path).name} holds the voids of the {made} gate, not of {settings.void_gate()}: run "
                         "plot_void_crossbox.py without --replot to measure the box again")
    return res


def short(sim: str) -> str:
    return str(sim).split("-")[0]


def r_v_at(res, snap, key="r_v") -> np.ndarray:
    """The R_v of the distinct resolved voids at one snapshot (the worker's ragged concatenation); key 'e', 'p' or
    'delta_valid': the BBKS-valid minima's e, p or depth (counted by 'e_count')."""
    count = res["r_v_count"] if key == "r_v" else res["e_count"]
    ends = np.cumsum(count)
    i = int(np.nonzero(res["snaps"] == snap)[0][0])
    return res[f"{key}_concat"][ends[i] - count[i]:ends[i]]


def summary_lines(results) -> list:
    lines = []
    for r in results:
        lines.append(f"{r['sim']} ({r['method']}): box {float(r['box_mpc']):.4g} Mpc, cell {float(r['cell_mpc']):.4g} Mpc, "
                     f"sigma {float(r['sigma_mpc']):.6g} Mpc = {float(r['sigma_cells']):.4g} cells, footprint "
                     f"{int(r['footprint'])} ({str(r['cache_namespace'])})")
        shapes = "e_med" in r                    # the BBKS e, p medians and the Gaussian-field null
        lines.append("   snap      z   minima  resolved  frac   distinct  per(100Mpc)^3  R_v 16/50/84 [Mpc]"
                     + ("   e (68% CI)            p (68% CI)            GRF e    GRF p" if shapes else ""))
        for j, s in enumerate(r["snaps"]):
            nt, nr, nc = int(r["n_total"][j]), int(r["n_resolved"][j]), int(r["n_counted"][j])
            pc = r["r_v_pct"][j]
            row = (f"   {int(s):4d} {float(r['redshift'][j]):6.2f} {nt:8d} {nr:9d} {float(r['resolved_fraction'][j]):5.3f} "
                   f"{nc:9d} {float(r['counted_per_mpc3'][j]) * PER_VOLUME:14.1f}  {pc[0]:5.2f} {pc[1]:5.2f} {pc[2]:5.2f}")
            if shapes:
                e, p_ = r["e_med"][j], r["p_med"][j]
                row += (f"   {e[0]:.4f} ({e[1]:.4f}-{e[2]:.4f})  {p_[0]:+.4f} ({p_[1]:+.4f}-{p_[2]:+.4f})"
                        f"  {r['grf_e_pct'][j][1]:.4f}  {r['grf_p_pct'][j][1]:+.4f}")
            lines.append(row)
        if shapes:
            lines.append(f"   Gaussian field, all minima: median e {float(r['grf_all_e_pct'][1]):.4f}, p "
                         f"{float(r['grf_all_p_pct'][1]):+.4f}; gamma of the smoothed linear spectrum "
                         f"{float(r['grf_gamma']):.4f}")
    return lines


def snap_row(res, snap) -> int:
    """The row of 'snap' in the worker's per-snapshot arrays."""
    return int(np.nonzero(np.asarray(res["snaps"]) == snap)[0][0])


def box_colours(results) -> dict:
    """{simulation: its colour in every figure}."""
    colors = style.COLORS if len(results) <= len(style.COLORS) else style.shades(len(results))
    return dict(zip([r["sim"] for r in results], colors))


def figure_path(args, out_dir, name) -> Path:
    return out_dir / f"crossbox_{args.method}_{sigma_tag(float(args.smooth_mpc))}_{name}.png"


def draw_evolution(results, args, out_dir) -> list:
    """Against redshift, one figure each: the well-resolved share of the minima, the number of voids, their median
    radius and, unless a worker's .npz predates them, the median shapes."""
    colors, written = box_colours(results), []
    zs = np.unique([z for r in results for z in np.asarray(r["redshift"], float) if np.isfinite(z)])

    def done(fig, ax, name, ylabel, heading):
        style.redshift_axis(ax, zs)
        ax.set_ylabel(ylabel)
        style.legend(ax)
        style.title(ax, heading, f"smoothed over {float(args.smooth_mpc):.3g} Mpc")
        written.append(figure_path(args, out_dir, name))
        style.save_figure(fig, written[-1])

    def per_box(ax, values, err=None, band=None, **kw):
        for r in results:
            x = 1 + np.asarray(r["redshift"], float)
            style.line(ax, x, values(r), color=colors[r["sim"]], label=short(r["sim"]) if kw.get("ls", "-") == "-" else None,
                       err=err(r) if err else None, band=band(r) if band else None, **kw)

    fig, ax = style.line_figure()
    per_box(ax, lambda r: np.asarray(r["resolved_fraction"], float))
    style.percent(ax.yaxis)
    done(fig, ax, "resolved", "well-resolved share of the minima", "voids across boxes")

    # the minima are nearly flat in z: under LAMINA_VOID_GATE=ellipsoid the rise and fall of the distinct count is that
    # gate (the 10 sigma max axis) turning on, not voids forming
    fig, ax = style.line_figure()
    per_box(ax, lambda r: np.asarray(r["counted_per_mpc3"], float) * PER_VOLUME,
            err=lambda r: np.asarray(r["counted_per_mpc3_err"], float) * PER_VOLUME)
    per_box(ax, lambda r: np.asarray(r["total_per_mpc3"], float) * PER_VOLUME, ls=":", marker=None)
    style.dashed(ax, "every minimum", ":")
    ax.set_yscale("log")
    done(fig, ax, "number", "voids per (100 Mpc)³", "voids across boxes")

    fig, ax = style.line_figure()
    pct = {r["sim"]: np.asarray(r["r_v_pct"], float) for r in results}
    per_box(ax, lambda r: pct[r["sim"]][:, 1], band=lambda r: (pct[r["sim"]][:, 0], pct[r["sim"]][:, 2]))
    done(fig, ax, "radius", "median void radius $R_v$ [Mpc]", "voids across boxes")

    if all("e_med" in r for r in results):                    # median, bootstrap 68%; the Gaussian field at the same heights
        for key, name in (("e", "ellipticity"), ("p", "prolateness")):
            fig, ax = style.line_figure()
            med = {r["sim"]: np.asarray(r[f"{key}_med"], float) for r in results}
            per_box(ax, lambda r: med[r["sim"]][:, 0],
                    err=lambda r: [med[r["sim"]][:, 0] - med[r["sim"]][:, 1], med[r["sim"]][:, 2] - med[r["sim"]][:, 0]])
            per_box(ax, lambda r: np.asarray(r[f"grf_{key}_pct"], float)[:, 1], ls="--", marker=None)
            style.dashed(ax, "minima of a Gaussian field")
            done(fig, ax, name, f"median {name} {key}", "shapes across boxes")
    return written


def draw(results, z_target, args, out_dir) -> list:
    """At one redshift: the void size function, the stacked density and outflow, the ellipticities."""
    colors, written = box_colours(results), []
    # the range the stacks were MADE over (the .npz's: a --replot need not repeat --rv-range)
    lo_mpc, hi_mpc = (float(v) for v in results[0]["pz_rv_range_mpc"])
    figs = {k: style.line_figure() for k in ("sizes", "density", "outflow", "ellipticity")}
    sizes, shapes = figs["sizes"][1], figs["ellipticity"][1]
    for r in results:
        c, lab = colors[r["sim"]], short(r["sim"])
        i = int(np.argmin(np.abs(np.asarray(r["pz_target"], float) - z_target)))
        if abs(float(r["pz_target"][i]) - z_target) > 1e-9 or int(r["pz_snap"][i]) < 0:
            print(f"  {lab}: no snapshot at z = {z_target:g}")
            continue
        snap = int(r["pz_snap"][i])
        if "dn_dlnr" in r:                         # lamina population's dn/dlnR_v of this snapshot
            j = snap_row(r, snap)
            edges, ok = np.asarray(r["dn_edges_mpc"][j], float), np.asarray(r["dn_count"][j]) > 0
            style.line(sizes, np.sqrt(edges[1:] * edges[:-1])[ok], r["dn_dlnr"][j][ok] * PER_VOLUME,
                       err=r["dn_dlnr_err"][j][ok] * PER_VOLUME, color=c, label=lab)
        else:
            print(f"  {lab}: no dn/dlnR in its .npz (run the worker again)")
        for name, k in (("density", "density"), ("outflow", "v_r")):
            mean = np.asarray(r[f"pz_{k}_mean"][i], float)
            if np.isfinite(mean).any():
                style.line(figs[name][1], r["pz_bins"], mean, color=c, marker=None, band=(r[f"pz_{k}_lo"][i], r[f"pz_{k}_hi"][i]),
                           label=f"{lab} ({int(r['pz_count'][i])} voids)")
            else:
                print(f"  {lab}: too few voids to stack at z = {z_target:g}")
        e = r_v_at(r, snap, "e") if "e_med" in r else np.empty(0)
        if e.size:
            shapes.hist(e, bins=30, range=(0, 0.6), density=True, histtype="step", lw=1.8, color=c, label=lab)
            if "grf_pdf_e" in r and np.size(r["grf_pdf_e_x"]):      # lamina's Gaussian-field pdf at these heights
                shapes.plot(r["grf_pdf_e_x"], r["grf_pdf_e"][snap_row(r, snap)], "--", lw=1.2, color=c)
    empty = {k for k, (_, ax) in figs.items() if not (ax.lines or ax.patches)}       # no box has these numbers here
    for k in empty:
        plt.close(figs.pop(k)[0])
    if "sizes" in figs:
        sizes.set_xscale("log")
        sizes.set_yscale("log")
        style.log_ticks(sizes.xaxis)
    sizes.set(xlabel="void radius $R_v$ [Mpc]", ylabel="$dn/d\\ln R_v$ [(100 Mpc)⁻³]")
    for name, base, ylabel in (("density", 1, style.MAP_LABELS["density"]), ("outflow", 0, "outflow velocity [km/s]")):
        if name in empty:
            continue
        ax = figs[name][1]
        style.level(ax, base)
        style.level(ax, x=1)
        ax.set(xlabel="distance from the centre r/$R_v$", ylabel=ylabel)
    style.dashed(shapes, "minima of a Gaussian field")
    shapes.set(xlabel="ellipticity e", ylabel="probability density")
    stack = f"voids of {lo_mpc:.3g} – {hi_mpc:.3g} Mpc"
    for name, (fig, ax) in figs.items():
        style.legend(ax)
        style.title(ax, {"sizes": "sizes of the voids", "ellipticity": "ellipticity of the voids"}.get(name, stack), style.at_redshift(z_target))
        written.append(figure_path(args, out_dir, f"z{z_target:.2f}_{name}"))
        style.save_figure(fig, written[-1])
    return written


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--worker" in argv:
        return worker_main(argv)
    p = new_parser(description="Void statistics of several boxes side by side at one smoothing length "
                               "in Mpc (resolved fraction, distinct-void density, R_v, stacked profiles).")
    p.add_argument("--sims", nargs="+", required=True,
                   help="the boxes to compare, e.g. --sims TNG50-3-Dark TNG100-3-Dark TNG300-3-Dark (required)")
    add_estimator_arg(p, choices=("ps", "dtfe"), default="ps", help="the field estimator (default ps)")
    p.add_argument("--prefix", default=None, help="a grid set's output prefix (default the method's)")
    p.add_argument("--data-root", type=Path, default=None,
                   help="the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
    p.add_argument("--smooth-mpc", type=float, default=DEFAULT_SIGMA_MPC, metavar="MPC",
                   help=f"the common smoothing length in Mpc (default {DEFAULT_SIGMA_MPC}: 10.0002 TNG100-3-Dark cells, "
                        "just above its production 10 cells = 2.16245 Mpc)")
    p.add_argument("--redshifts", dest="z", type=float, nargs="+", default=list(DEFAULT_Z), metavar="Z",
                   help="the redshifts of the bottom row, one figure each (default 0 0.5 1)")
    p.add_argument("--rv-range", type=float, nargs=2, default=list(DEFAULT_RV_RANGE), metavar=("LO", "HI"),
                   help="the stacks' common R_v range in smoothing lengths (default 2.5 5)")
    p.add_argument("--points", type=int, default=None, help="points per profile shell (default names.DEFAULT_M)")
    p.add_argument("--n-boot", type=int, default=200, help="bootstrap resamples for the profile bands")
    add_out_arg(p, f"{FIGURE_ROOT}")
    p.add_argument("--replot", action="store_true", help="only redraw from the boxes' saved .npz files")
    args = p.parse_args(argv)
    style.apply()
    if not args.smooth_mpc > 0:
        raise SystemExit("--smooth-mpc must be positive")
    if not 0 <= args.rv_range[0] < args.rv_range[1]:
        raise SystemExit(f"--rv-range must be 0 <= LO < HI, got {args.rv_range}")
    out_dir = (args.out or FIGURE_ROOT).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    failed, results = [], []
    for sim in args.sims:
        path = worker_path(out_dir, sim, args.method, args.smooth_mpc)
        if not args.replot and run_worker(sim, args, path) != 0:
            failed.append(sim)
            continue
        if not path.is_file():
            print(f"{sim}: no {path.name}" + ("" if args.replot else " (the worker wrote nothing)"))
            failed.append(sim)
            continue
        try:
            res = load(path)
        except (OSError, ValueError, KeyError) as e:
            print(f"{sim}: {e}")
            failed.append(sim)
            continue
        if args.replot and [round(float(z), 9) for z in res["pz_target"]] != [round(float(z), 9) for z in args.z]:
            print(f"{sim}: its .npz holds the stacks at z = {list(res['pz_target'])}: the figures follow those")
        results.append(res)
    ranges = {tuple(np.round(r["pz_rv_range_mpc"], 6)) for r in results}
    if len(ranges) > 1:
        print(f"the boxes' stacks were made over different R_v ranges {sorted(ranges)}: the titles give the first's")
    if not results:
        raise SystemExit("no box measured: nothing to draw")
    lines = summary_lines(results)
    print("\n" + "\n".join(lines))
    table = out_dir / f"crossbox_{args.method}_{sigma_tag(args.smooth_mpc)}.txt"
    table.write_text("\n".join(lines) + "\n")
    zs = sorted({round(float(z), 9) for r in results for z in r["pz_target"]})
    written = draw_evolution(results, args, out_dir) + [p for z in zs for p in draw(results, z, args, out_dir)]
    print(f"\n-> {out_dir}: {', '.join(q.name for q in written)}, {table.name}"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
