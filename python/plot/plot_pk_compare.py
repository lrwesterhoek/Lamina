"""Density power spectrum P(k): the estimators' grids against theory. 'lamina spectrum' measures each grid (one HDF5
table: the binned P(k) with the cell window divided out, its Gaussian intervals, and linear and Halofit theory in the
snapshot's cosmology, at the bins and averaged over each bin's modes); this script draws the tables."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path

import tempfile

import numpy as np

from dtfelib import lamina, names
from dtfelib.cli import make_parser, snapdir_path, snapshot_ladder, add_snaps_arg, add_out_arg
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
                      "cells": int(t["@n_grid"]),
                      "window": str(t["@window"]), "sigma8": float(t["@sigma8"]), "cosmology": str(t["@cosmology"])}
            box, z = float(t["@box_mpc"]), float(t["@redshift"])
            print(f"    {LABEL.get(m, m)}: {t['@n_grid']}^3 cells, k from {out[m]['k_f']:.4f} to {out[m]['k_nyquist']:.3f} /Mpc")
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


def plot_pk(ps, z, sim, path, labels=None, ref=None):
    """The spectra of 'ps' ({method: spectrum dict}): '<path>_spectrum.png' against linear and Halofit theory,
    '<path>_ratio.png' over linear theory with the scatter of one Gaussian realisation, and with 'ref' = {method:
    (spectrum, redshift, number) of an early snapshot} '<path>_growth.png' over that spectrum grown linearly. Grey line:
    half the Nyquist wavenumber (of the coarsest grid), above which a grid's power is aliased."""
    labels = labels or LABEL
    colors = dict(zip(("ps", "dtfe"), style.COLORS))
    grown = {}
    for m, (early, z_ref, snap_ref) in (ref or {}).items():
        if abs(z_ref - z) > 1e-6 and same_edges(early["edges"], ps[m]["edges"]):
            grown[m] = early, z_ref, snap_ref
        else:
            print(f"    {labels.get(m, m)} not divided: " + (
                "this is the reference snapshot" if abs(z_ref - z) <= 1e-6 else "the reference snapshot has other k bins"))
    early_ones = {(s, z_ref) for _, z_ref, s in grown.values()}
    where = (sim, style.at_redshift(z))
    figs = {k: style.line_figure() for k in ("spectrum", "ratio") + (("growth",) if grown else ())}
    spectrum, ratio = figs["spectrum"][1], figs["ratio"][1]
    finest = max(ps.values(), key=lambda p: p["k_nyquist"])      # theory from k_f / 2 to 1.5 k_Ny of the finest grid
    spectrum.plot(finest["curve_k"], finest["curve_P"], color=style.MUTED, lw=1.4, ls="--", label="linear theory")
    spectrum.plot(finest["curve_k"], finest["curve_P_halofit"], color=style.MUTED, lw=1.4, label="Halofit")
    seen = []
    for i, (m, p) in enumerate(ps.items()):
        ok = p["modes"] > 0
        k, power = p["k"][ok], p["P"][ok]
        lin, nl = (th[ok] for th in theory_at_bins(p))
        seen.append(power / lin)
        style.line(spectrum, k, power, err=[power - p["P_lo68"][ok], p["P_hi68"][ok] - power], ms=4,     # a Gaussian field's 68%
                   color=colors.get(m), label=labels.get(m, m))
        style.line(ratio, k, power / lin, ms=4, color=colors.get(m), label=labels.get(m, m))
        if i == 0:                              # Halofit over linear at the bins; the band of one Gaussian realisation
            ratio.plot(k, nl / lin, color=style.MUTED, lw=1.4, label="Halofit")
            linear = k ** 3 * lin / (2.0 * np.pi ** 2) < 1.0            # Delta^2_lin < 1: k < ~0.15 /Mpc at z=0
            if linear.any():
                ratio.fill_between(k[linear], p["band_lo95"][ok][linear], p["band_hi95"][ok][linear], color=style.MUTED, alpha=0.16,
                                   lw=0, label="95% of a Gaussian field")
        if m in grown:                          # the same realisation: its cosmic variance cancels, 1 = linear growth
            early, _, snap_ref = grown[m]
            before = early["P"][ok] * (p["growth"] / early["growth"]) ** 2
            style.line(figs["growth"][1], k, np.where(before > 0, power / np.where(before > 0, before, 1.0), np.nan), ms=4,
                       color=colors.get(m), label=labels.get(m, m) + (f" / snapshot {snap_ref}" if len(early_ones) > 1 else ""))
    aliased = min(p["k_nyquist"] for p in ps.values()) / 2
    seen = np.concatenate(seen)
    seen = seen[np.isfinite(seen) & (seen > 0)]
    if seen.size:
        ratio.set_ylim(max(0.05, 0.7 * float(seen.min())), 1.5 * float(seen.max()))
    early_one = "snapshot {} (redshift {:.3g})".format(*next(iter(early_ones))) if len(early_ones) == 1 else "an earlier snapshot"
    for name, ylabel in (("spectrum", "$P(k)$ [Mpc³]"), ("ratio", "$P/P_\\mathrm{linear}$"),
                         ("growth", "$P/(D^2 P_\\mathrm{ref})$")):
        if name not in figs:
            continue
        fig, ax = figs[name]
        ax.set_xscale("log")
        ax.set_yscale("log")
        if name != "spectrum":
            style.level(ax, 1)
            style.log_ticks(ax.yaxis)
        style.level(ax, x=aliased, label="half the Nyquist wavenumber" if name == "spectrum" else None)
        ax.set(xlabel="$k$ [Mpc⁻¹]", ylabel=ylabel)
        style.finish(fig, ax, style.part(path, name), "power spectrum" + (f" against {early_one}" if name == "growth" else ""), *where)


DEFAULT_NBINS = 40


def has_grid_of(args, snap, method, cells) -> bool:
    """Whether a snapshot's density grid of this estimator has 'cells' a side: its file's size, in float32 or float64."""
    root = f"{str(args.prefix).rstrip('.')}." if args.prefix else names.DEFAULT_PREFIX[method]
    files = (snapdir_path(args.sim, snap, args.data_root) / f"{root}{x}" for x in ("a_den", "den"))
    path = next((f for f in files if f.is_file()), None)
    return path is not None and path.stat().st_size in (4 * cells ** 3, 8 * cells ** 3)


def reference_snapshot(args, snap, method, cells):
    """--ref-snap, else the earliest snapshot before 'snap' whose grid of this estimator has as many cells; None for none."""
    if args.ref_snap is not None:
        return args.ref_snap if args.ref_snap >= 0 else None
    return next((s for s in snapshot_ladder(args.sim, args.data_root) if s < snap and has_grid_of(args, s, method, cells)), None)


def option_tag(args) -> str:
    """'' at the default binning and reference, else '_nb<N>' (--n-bins; '_nb0' = k_f-wide linear bins) and '_ref<S>'
    / '_noref' (--ref-snap), so a rerun with another binning or reference
    never overwrites the default figure and npz (other k bins, another third panel) under the same name."""
    t = "" if int(args.nbins) == DEFAULT_NBINS else f"_nb{int(args.nbins)}"
    if args.ref_snap:                               # (0, the first snapshot: the default figure's own name)
        t += "_noref" if args.ref_snap < 0 else f"_ref{args.ref_snap}"
    return t


def main():
    parser = make_parser("Power spectrum against linear and Halofit theory, and against an earlier snapshot.")
    add_snaps_arg(parser)
    parser.add_argument("--n-bins", dest="nbins", type=int, default=DEFAULT_NBINS, metavar="N",
                        help=f"logarithmic k bins (default {DEFAULT_NBINS}; 0: one per fundamental mode)")
    parser.add_argument("--ref-snap", type=int, default=None,
                        help="the earlier snapshot to divide by (default: the earliest; -1: none)")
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
    early = {}                                      # {(snapshot, estimator): (spectrum, redshift)} of the references
    for snap in snaps:
        print(f"  snapshot {snap:03d}:")
        ps, z, box = spectra_of(snapdir_path(args.sim, snap, args.data_root), methods, args.prefix, args.nbins)
        if not ps:
            print(f"  snapshot {snap:03d}: no density grid, left out")
            failed.append(snap)
            continue
        if len(ps) == 1 and len(methods) > 1:
            other = next(m for m in methods if m not in ps)
            print(f"    only {LABEL[next(iter(ps))]} grids here, no {LABEL[other]}")
        ref = {}
        for m, p in ps.items():
            s = reference_snapshot(args, snap, m, p["cells"])
            if s is None:
                if args.ref_snap is None:
                    print(f"    {labels[m]}: no earlier snapshot with a {p['cells']}^3 grid to divide by")
                continue
            print(f"    {labels[m]}: reference snapshot {s:03d}")
            if (s, m) not in early:
                found, z_ref, _ = spectra_of(snapdir_path(args.sim, s, args.data_root), (m,), args.prefix, args.nbins)
                early[s, m] = (found[m], z_ref) if found else None
            if early[s, m]:
                ref[m] = (*early[s, m], s)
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
            if m in ref:
                arrays[f"{m}_ref_redshift"], arrays[f"{m}_ref_snapshot"] = ref[m][1:]
                if same_edges(ref[m][0]["edges"], p["edges"]):
                    arrays[f"{m}_ref_P"] = ref[m][0]["P"]          # what the same-realisation panel divides by
        np.savez_compressed(f"{base}.npz", **arrays)
        plot_pk(ps, z, args.sim, Path(f"{base}.png"), labels=labels, ref=ref)
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
