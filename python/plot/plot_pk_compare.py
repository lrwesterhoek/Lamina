"""Density power spectrum P(k): the estimators' grids against theory. 'lamina spectrum' measures each grid (one HDF5
table: the binned P(k) with the cell window divided out, its Gaussian intervals, and linear and Halofit theory in the
snapshot's cosmology, at the bins and averaged over each bin's modes); this script draws the tables."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path

import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dtfelib import lamina
from dtfelib.cli import make_parser, snapdir_path, add_snaps_arg, add_out_arg
from dtfelib import figures as style

OUTPUT_DIR = Path(config.figures_path("power_spectrum"))
LABEL = {"dtfe": "DTFE", "ps": "PS-DTFE"}


def spectra_of(snapdir, methods, prefix, nbins):
    """{method: spectrum} for the estimators with grids in snapdir ('lamina spectrum''s table: k, P (the cell window
    divided out), P_raw, modes, edges, k_f, k_nyquist, the Gaussian intervals, linear and Halofit theory, the
    cosmology); the redshift and box."""
    out, z, box = {}, None, None
    with tempfile.TemporaryDirectory(prefix="lamina_pk_") as work:
        for m in methods:
            path = Path(work) / f"{m}.h5"
            try:
                lamina.run("spectrum", snapdir, "-o", path, "--estimator", m,
                           *(["--prefix", str(prefix).rstrip(".")] if prefix else []), "--n-bins", str(int(nbins)),
                           say=None)                               # 0: k_f-wide linear bins
            except RuntimeError as e:
                print(f"    {LABEL.get(m, m)}: {e}")
                continue
            t = lamina.read_table(path)
            out[m] = {**{k: v for k, v in t.items() if not k.startswith("@")},
                      "k_f": float(t["@k_f"]), "k_nyquist": float(t["@k_nyquist"]), "growth": float(t["@growth"]),
                      "window": str(t["@window"]), "sigma8": float(t["@sigma8"]), "cosmology": str(t["@cosmology"])}
            box, z = float(t["@box_mpc"]), float(t["@redshift"])
            print(f"    {LABEL.get(m, m)}: {t['@n_grid']}^3 cells, k_f = {out[m]['k_f']:.4f}, k_Ny = {out[m]['k_nyquist']:.3f} /Mpc")
    return out, z, box


def same_edges(a, b) -> bool:
    """Whether two spectra share their k bins (a shape test first: --n-bins 0 gives N-dependent bin counts)."""
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.allclose(a, b)


def theory_at_bins(p):
    """Linear and Halofit theory per bin: averaged over the bin's modes (what a binned measurement of the theory
    gives), else at the bin's mean k where the table has no mode averages."""
    lin, nl = p["P_linear_modes"], p["P_halofit_modes"]
    if not np.isfinite(lin[p["modes"] > 0]).all():
        lin, nl = p["P_linear"], p["P_halofit"]
    return lin, nl


def plot_pk(ps, z, box, title, path, labels=None, note=None, ref=None):
    """The spectra of 'ps' ({method: power_spectrum dict}) against linear and Halofit theory, with each estimator's
    own k_Ny (dashed) and k_Ny/2 (dotted) when the grids differ in size (one grey pair when they agree)."""
    labels = labels or LABEL
    ref_ps, z_ref = ref if ref else ({}, None)
    use_ref = z_ref is not None and abs(z_ref - z) > 1e-6 and any(
        m in ref_ps and same_edges(ref_ps[m]["edges"], ps[m]["edges"]) for m in ps)
    if z_ref is not None and abs(z_ref - z) > 1e-6 and not use_ref:
        print("    no same-realisation panel: the reference snapshot's k bins differ (another grid size?)")
    fig, axes = plt.subplots(3 if use_ref else 2, 1, figsize=(6.4, 9.0 if use_ref else 7.2), sharex=True,
                             gridspec_kw={"height_ratios": (3, 1.4, 1.4) if use_ref else (3, 1.4)})
    ax, axr = axes[0], axes[1]
    axg = axes[2] if use_ref else None
    k_nys = {m: p["k_nyquist"] for m, p in ps.items()}
    k_max = max(k_nys.values())
    finest = max(ps.values(), key=lambda p: p["k_nyquist"])      # linear theory from k_f / 2 to 1.5 k_Ny of the finest
    k, lin = finest["curve_k"], finest["curve_P"]
    ax.plot(k, lin, "k-", lw=1.2, label=f"linear theory, z = {z:.2f} (EH98, $\\sigma_8$ = {finest['sigma8']:g})")
    ax.plot(k, finest["curve_P_halofit"], "k--", lw=1.0, label="nonlinear (Halofit, Takahashi+ 2012)")
    colors = {"dtfe": "#1f5fa8", "ps": "#e4572e"}
    ratios = []
    for i, (m, p) in enumerate(ps.items()):
        ok = p["modes"] > 0
        lo68, hi68 = p["P_lo68"][ok], p["P_hi68"][ok]              # a Gaussian field's 68% (chi-square, M modes)
        err = np.vstack([p["P"][ok] - lo68, hi68 - p["P"][ok]])
        th_lin, th_nl = theory_at_bins(p)
        plin = th_lin[ok]
        r = p["P"][ok] / plin
        ratios.append(r)
        ax.errorbar(p["k"][ok], p["P"][ok], yerr=err, fmt="o-", ms=3, lw=1.0, color=colors.get(m, None), label=labels.get(m, m), capsize=0)
        axr.plot(p["k"][ok], r, "o-", ms=3, lw=1.0, color=colors.get(m, None))
        if i == 0:                              # Halofit over linear at the bins; the band of one Gaussian
            axr.plot(p["k"][ok], th_nl[ok] / plin, "k--", lw=1.0, label="Halofit / linear")   # realisation
            lin_ok = p["k"][ok] ** 3 * plin / (2.0 * np.pi ** 2) < 1.0          # Delta^2_lin < 1: k < ~0.15 /Mpc at z=0
            if lin_ok.any():
                axr.fill_between(p["k"][ok][lin_ok], p["band_lo95"][ok][lin_ok], p["band_hi95"][ok][lin_ok],
                                 color="0.5", alpha=0.2, lw=0,
                                 label="95% of a Gaussian field (cosmic variance)")
        if use_ref and m in ref_ps and same_edges(ref_ps[m]["edges"], p["edges"]):
            g = (p["growth"] / ref_ps[m]["growth"]) ** 2         # D(z)^2 / D(z_ref)^2
            rp = ref_ps[m]["P"][ok] * g
            pos = rp > 0                                # a bin with no reference power has no ratio
            axg.plot(p["k"][ok][pos], p["P"][ok][pos] / rp[pos], "o-", ms=3, lw=1.0, color=colors.get(m, None))
    same = max(k_nys.values()) / min(k_nys.values()) < 1.0 + 1e-9
    for a in axes:
        if same:
            a.axvline(k_max, color="gray", lw=0.8, ls="--")
            a.axvline(k_max / 2, color="gray", lw=0.6, ls=":")
        else:
            for m, kn in k_nys.items():
                a.axvline(kn, color=colors.get(m, "gray"), lw=0.8, ls="--")
                a.axvline(kn / 2, color=colors.get(m, "gray"), lw=0.6, ls=":")
        a.set_xscale("log")
        a.grid(alpha=0.3, which="both")
    ax.set_yscale("log")
    ax.set_ylabel(r"$P(k)$ [Mpc$^3$]")
    if same:
        ax.text(k_max, ax.get_ylim()[1] / 2.0, r" $k_{\rm Ny}$", color="gray", fontsize=8, va="top")
        ax.text(k_max / 2, ax.get_ylim()[0] * 1.5, r"$k_{\rm Ny}/2$: aliased above ", color="gray", fontsize=7, ha="right")
    else:
        for m, kn in k_nys.items():
            ax.text(kn, ax.get_ylim()[1] / 2.0, f" $k_{{\\rm Ny}}$ ({labels.get(m, m)})", color=colors.get(m, "gray"), fontsize=7, va="top")
        ax.text(0.98, 0.98, "dotted: each estimator's $k_{\\rm Ny}/2$, aliased above", transform=ax.transAxes, ha="right", va="top", fontsize=7, color="gray")
    if any(p["window"] == "cell" for p in ps.values()):
        note = "cell window divided out" + (f"; {note}" if note else "")
    if note:
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=7, color="gray")
    ax.legend(fontsize=8, loc="lower left" if not note else "upper right")
    axr.axhline(1.0, color="k", lw=0.8)
    axr.set_ylabel("P / linear")
    axr.legend(fontsize=6, loc="lower right")
    if use_ref:
        axg.axhline(1.0, color="k", lw=0.8)
        axg.set_yscale("log")
        axg.set_ylabel(f"P / [P(z={z_ref:.1f}) grown]")
        axg.set_xlabel(r"$k$ [Mpc$^{-1}$] (comoving, h-free)")
        axg.text(0.02, 0.92, "same realisation: its cosmic variance cancels; 1 = linear growth", transform=axg.transAxes,
                 fontsize=7, color="gray", va="top")
    else:
        axr.set_xlabel(r"$k$ [Mpc$^{-1}$] (comoving, h-free)")
    allr = np.concatenate(ratios) if ratios else np.array([1.0])
    allr = allr[np.isfinite(allr) & (allr > 0)]
    axr.set_yscale("log")
    if allr.size:
        axr.set_ylim(max(0.05, 0.7 * float(allr.min())), 1.5 * float(allr.max()))
    style.set_suptitle(fig, title)
    fig.tight_layout()
    style.save_figure(fig, path)
    plt.close(fig)


DEFAULT_NBINS, DEFAULT_REF_SNAP = 40, 0


def option_tag(args) -> str:
    """'' at the default binning and reference, else '_nb<N>' (--n-bins; '_nb0' = k_f-wide linear bins) and '_ref<S>'
    / '_noref' (--ref-snap), so a rerun with another binning or reference
    never overwrites the default figure and npz (other k bins, another third panel) under the same name."""
    t = "" if int(args.nbins) == DEFAULT_NBINS else f"_nb{int(args.nbins)}"
    if int(args.ref_snap) != DEFAULT_REF_SNAP:
        t += "_noref" if int(args.ref_snap) < 0 else f"_ref{int(args.ref_snap)}"
    return t


def main():
    parser = make_parser("Density power spectrum: DTFE and PS-DTFE grids against linear and Halofit theory.")
    add_snaps_arg(parser)
    parser.add_argument("--n-bins", dest="nbins", type=int, default=DEFAULT_NBINS, metavar="N",
                        help=f"logarithmic k bins from k_f to k_Ny (default {DEFAULT_NBINS}; 0 = k_f-wide linear bins); "
                             "another value tags the files '_nb<N>'")
    parser.add_argument("--ref-snap", type=int, default=DEFAULT_REF_SNAP,
                        help=f"the early snapshot whose growth-scaled P(k) is the same-realisation reference panel "
                             f"(default {DEFAULT_REF_SNAP}; -1 = no panel); another value tags the files '_ref<S>' / '_noref'")
    add_out_arg(parser, f"{OUTPUT_DIR}/<sim>")
    args = parser.parse_args()
    lamina.binary()                                 # FileNotFoundError at once when ./lamina is not built
    style.apply()
    out_dir = Path(args.out).expanduser() if args.out else OUTPUT_DIR / args.sim
    methods = ("dtfe", "ps") if args.method == "auto" and args.prefix is None else (args.method if args.method != "auto" else "ps",)
    labels = dict(LABEL)
    if args.prefix:                                 # the curve is named by what was loaded
        labels = {m: f"{LABEL.get(m, m)} ({args.prefix})" for m in LABEL}
    snaps = args.snaps if args.snaps else [args.snap]
    failed, written = [], []
    ref = None
    if args.ref_snap >= 0:
        print(f"  reference snapshot {args.ref_snap:03d}:")
        rps, rz, _ = spectra_of(snapdir_path(args.sim, args.ref_snap, args.data_root), methods, args.prefix,
                                args.nbins)
        ref = (rps, rz) if rps else None
        if ref is None:
            print("    no grid: no same-realisation panel")
    for snap in snaps:
        print(f"  snapshot {snap:03d}:")
        ps, z, box = spectra_of(snapdir_path(args.sim, snap, args.data_root), methods, args.prefix, args.nbins)
        if not ps:
            print(f"  snapshot {snap:03d}: no density grid of any estimator; skipped")
            failed.append(snap)
            continue
        note = None
        if len(ps) == 1 and len(methods) > 1:
            other = next(m for m in methods if m not in ps)
            print(f"    only {LABEL[next(iter(ps))]} grids here: that estimator against linear theory alone")
            note = f"no {LABEL[other]} grid for this snapshot"
        tag = args.prefix or "+".join(ps)               # the file names what it holds: an --estimator or --prefix rerun
        base = out_dir / f"pk_{tag}{option_tag(args)}_z{z:.2f}"     # would overwrite the default file (suffixes APPENDED)
        base.parent.mkdir(parents=True, exist_ok=True)
        first = next(iter(ps.values()))
        arrays = {"redshift": z, "box_mpc": box, "k_linear": first["wide_k"],      # 1e-3 .. 10 /Mpc, 400 points
                  "prefix": args.prefix or "", "methods": np.array(list(ps))}
        arrays["P_linear"] = first["wide_P"]
        arrays["P_halofit"] = first["wide_P_halofit"]
        for m, p in ps.items():
            for key in ("k", "P", "P_raw", "modes", "edges", "P_linear_modes", "P_halofit_modes"):
                arrays[f"{m}_{key}"] = p[key]
            arrays[f"{m}_k_nyquist"] = p["k_nyquist"]
            if ref is not None and m in ref[0] and same_edges(ref[0][m]["edges"], p["edges"]):
                arrays[f"{m}_ref_P"] = ref[0][m]["P"]          # what the same-realisation panel divides by
        if ref is not None:
            arrays["ref_snapshot"], arrays["ref_redshift"] = args.ref_snap, ref[1]
        np.savez_compressed(f"{base}.npz", **arrays)
        title = f"{args.sim}  z = {z:.2f}  P(k): {' and '.join(LABEL[m] for m in ps)} vs theory"
        plot_pk(ps, z, box, title, Path(f"{base}.png"), labels=labels, note=note, ref=ref)
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
