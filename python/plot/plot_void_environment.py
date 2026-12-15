"""Void-in-void versus void-in-cloud across cosmic time: which voids sit in an overdense region and are expected to
shrink, and how their sizes, depths and shapes differ from the voids that keep expanding. 'lamina environment'
measures and summarises each snapshot (and types the tracked voids, --centres); this script draws its tables."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import re
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dtfelib import config
from dtfelib import pipeline, catalog, classify, lamina
from dtfelib.catalog import output_tag
from dtfelib.cli import make_parser, use_data_root, snapshot_ladder, add_snaps_arg, add_rv_definition_arg
from dtfelib import groupcat as gc
from dtfelib import figures as style
from dtfelib import cli

# --criterion's spellings at the command line (words joined by '-') against classify.CRITERIA's names, which stay
# what they are inside: the npz keys (f_vic_<c>, agree_<a>__<b>, the stored 'criterion') and the figure tags.
CRITERION_ARGS = tuple(c.replace("_", "-") for c in classify.CRITERIA)
criterion_arg = cli.choice_type("--criterion", CRITERION_ARGS,
                                internal={c.replace("_", "-"): c for c in classify.CRITERIA})

FOLDER = "void_environment"
PCT = (16, 50, 84)
TYPE_COLORS = {"R": "tab:blue", "S": "tab:red"}
# the per-void quantities stored and drawn: (key, label, histogram range or None)
QUANTITIES = (("r_v_mpc", r"$R_v$ [Mpc]", None),
              ("delta_c", r"central $\delta$ (smoothed)", (-1.0, 0.2)),
              ("delta_enclosed", r"raw $\Delta(<2R_v)$", None),
              ("delta_smoothed_enclosed", r"smoothed $\Delta(<3R_v)$", None),
              ("v_shell_norm", r"$\bar v_r(2$-$3R_v)\,/\,(H a R_v)$", None),
              ("e", "BBKS ellipticity e", (0.0, 0.6)),
              ("p", "BBKS prolateness p", (-0.4, 0.4)),
              ("c_over_a", "axis ratio c/a", (0.0, 1.0)))
TABLE_KEYS = ("index", "delta_enclosed", "vic", "r_v_mpc", "delta_c", "e", "p", "b_over_a", "c_over_a", "r_eff_mpc",
              "delta_smoothed_enclosed", "v_shell_kms", "v_shell_norm", "vic_velocity", "vic_density_smoothed",
              "vic_density_raw")
# the per-void quantity each criterion thresholds at 0 (the velocity: its sign; shown in units of H a R_v)
DECIDING = {"velocity": "v_shell_norm", "density_smoothed": "delta_smoothed_enclosed", "density_raw": "delta_enclosed"}
# the criterion whose files carry no tag: density_raw, the earlier default -- the untagged
# environment_*.png / environment_stats.npz hold its fraction, and a name must not change
# meaning (plot_void_population's rule), so the default velocity is tagged '_velocity' like the others
UNTAGGED_CRITERION = "density_raw"
CRIT_STYLE = {"velocity": "-", "density_smoothed": "--", "density_raw": ":"}


def criterion_text(criterion, factor=classify.ENV_FACTOR):
    """The criterion and its shell in words for the figures (no option syntax): 'mean v_r(2-3 R_v) < 0' etc."""
    if criterion == "density_raw":
        return f"raw Delta(<{float(factor):g} R_v) > 0"
    return classify.CRITERION_LABEL[criterion]


def agree_key(a, b):
    return f"agree_{a}__{b}"


def summary_of(t):
    """A snapshot's summary as lamina environment wrote it: counts, the void-in-cloud fraction with its bootstrap band
    (1000 resamples, seed 0), every criterion's fraction and their agreement, per type the 16/50/84% of every
    quantity."""
    keys = ["n", "n_S", "n_R", "f_vic", "f_vic_lo", "f_vic_hi", "dropped"]
    keys += [f"{p}_{c}" for c in classify.CRITERIA for p in ("f_vic", "n")]
    keys += [agree_key(a, b) + sfx for i, a in enumerate(classify.CRITERIA) for b in classify.CRITERIA[i + 1:]
             for sfx in ("", "_n")]
    out = {k: t[f"@{k}"] for k in keys}
    for key, _lab, _rng in QUANTITIES:
        for typ in ("R", "S"):
            out[f"{key}_{typ}_pct"] = np.asarray(t[f"{key}_{typ}_pct"], dtype=float)
    return out


def _read(path):
    """A lamina environment table, its per-criterion flags as booleans."""
    t = lamina.read_table(path)
    for k in list(t):
        if k == "vic" or k.startswith("vic_"):
            t[k] = np.asarray(t[k], dtype=bool)
    return t


def _common(args, criterion=None):
    return ["--criterion", (criterion or args.criterion).replace("_", "-"), "--factor", repr(float(args.factor)),
            *lamina.catalogue_args()]


def environment_table(sim, snap, args, work):
    """'lamina environment' for one snapshot (args: --method/--prefix's grids, --criterion, --factor,
    --rv-definition, --keep-overlaps): its table. RuntimeError with lamina's reason when it refuses."""
    cmd = [*lamina.output_args(sim, snap, args.method, args.prefix), "-o", work, *_common(args),
           "--definition", args.r_v_definition] + (["--keep-overlaps"] if args.keep_overlaps else [])
    lamina.run("environment", *cmd)
    return _read(work)


def centres_table(sim, snap, method, prefix, rows, args, work):
    """'lamina environment --centres' for the tracked voids of one reference snapshot: rows of (centre as box
    fractions, R_v in Mpc or NaN, the match distance in Mpc or None: 5% of the box)."""
    txt = Path(f"{work}.txt")
    txt.write_text("".join(" ".join(repr(float(x)) for x in (*c, r)) + ("" if m is None else f" {float(m)!r}") + "\n"
                           for c, r, m in rows))
    cmd = [*lamina.output_args(sim, snap, method, prefix), "-o", work, "--centres", txt, "--match-frac", "0.05",
           *_common(args)]
    lamina.run("environment", *cmd)
    return _read(work)


def name_tag(method_used, prefix_used, keep_overlaps, factor, definition="crossing",
             criterion=classify.DEFAULT_CRITERION):
    """plot_void_population's rule (untagged for PS-DTFE's default grids), plus '_x<factor>' off the default,
    '_rv<definition>' for an R_v other than the crossing one and '_<criterion>' for every criterion but
    UNTAGGED_CRITERION (density_raw), the default velocity included."""
    return (output_tag(((m, prefix_used[s]) for s, m in method_used.items()), keep_overlaps)
            + ("" if float(factor) == classify.ENV_FACTOR else f"_x{float(factor):g}")
            + ("" if definition == "crossing" else f"_rv{definition}")
            + ("" if criterion == UNTAGGED_CRITERION else f"_{criterion}"))


def plot_evolution(sims, z, summ, sim, methods, factor, path, criterion=classify.DEFAULT_CRITERION):
    fig, axes = plt.subplots(5, 1, figsize=(8, 17), sharex=True)
    x = 1.0 + np.asarray(z)
    f = np.array([summ[s]["f_vic"] for s in sims])
    lo = np.array([summ[s]["f_vic_lo"] for s in sims])
    hi = np.array([summ[s]["f_vic_hi"] for s in sims])
    ax = axes[0]
    ax.plot(x, f, "o-", color="k", ms=4, label=f"void-in-cloud: {criterion_text(criterion, factor)}")
    ax.fill_between(x, lo, hi, color="0.5", alpha=0.25, label="16-84% bootstrap")
    for c in classify.CRITERIA:                 # the other criteria, for comparison
        fc = np.array([summ[s].get(f"f_vic_{c}", np.nan) for s in sims], dtype=float)
        if c != criterion and np.isfinite(fc).any():
            ax.plot(x, fc, "s" + CRIT_STYLE[c], color="0.45", ms=3, lw=1.0, label=criterion_text(c, factor))
    for s, xi in zip(sims, x):
        ax.annotate(f"{summ[s]['n']}", (xi, summ[s]["f_vic"]), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7)
    ax.set_ylim(0, 1); ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
    ax.set_ylabel("void-in-cloud fraction"); ax.legend(fontsize=7)
    for ax, key, lab in ((axes[1], "r_v_mpc", r"$R_v$ [Mpc]"), (axes[2], "delta_c", r"central $\delta$"),
                         (axes[3], "e", "BBKS e (solid), p (dashed)"),
                         (axes[4], "v_shell_norm", r"$\bar v_r(2$-$3R_v)\,/\,(H a R_v)$")):
        for t in ("R", "S"):
            pct = np.array([summ[s].get(f"{key}_{t}_pct", np.full(3, np.nan)) for s in sims], dtype=float)
            ax.plot(x, pct[:, 1], "o-", ms=4, color=TYPE_COLORS[t], label=f"{classify.TYPE_NAMES[t]} ({t})")
            ax.fill_between(x, pct[:, 0], pct[:, 2], color=TYPE_COLORS[t], alpha=0.15)
            if key == "e":
                pp = np.array([summ[s][f"p_{t}_pct"] for s in sims])
                ax.plot(x, pp[:, 1], "s--", ms=3, color=TYPE_COLORS[t])
        ax.set_ylabel(lab); ax.legend(fontsize=8)
    axes[3].axhline(0, color="0.6", lw=0.7, ls=":")
    axes[4].axhline(0, color="0.6", lw=0.7, ls=":")
    axes[-1].set_xscale("log"); axes[-1].set_xlabel("1 + z")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    axes[-1].invert_xaxis()
    style.set_suptitle(fig, f"{sim}: void-in-void and void-in-cloud by {criterion_text(criterion, factor)} "
                            f"({'/'.join(methods)}, distinct well-resolved voids)")
    fig.tight_layout()
    style.save_figure(fig, path)
    plt.close(fig)


def plot_snapshot(envd, summ, z, sim, factor, path, criterion=classify.DEFAULT_CRITERION):
    vic = np.asarray(envd["vic"], dtype=bool)
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    flat = axes.ravel()
    deciding = DECIDING[criterion]
    for ax, (key, lab, rng) in zip(flat, QUANTITIES):
        vals = np.asarray(envd.get(key, np.full(vic.size, np.nan)), dtype=float)
        fin = vals[np.isfinite(vals)]
        edges = np.linspace(*(rng or ((fin.min(), fin.max()) if fin.size and np.ptp(fin) > 0 else
                                      ((fin.min() - 0.5, fin.min() + 0.5) if fin.size else (0.0, 1.0)))), 21)
        for t, sel in (("R", ~vic), ("S", vic)):
            v = vals[sel]
            v = v[np.isfinite(v)]
            if v.size:
                ax.hist(v, bins=edges, histtype="step", lw=1.6, color=TYPE_COLORS[t],
                        label=f"{t}: n={v.size}, median {np.median(v):.3g}")
        if key in DECIDING.values():
            ax.axvline(0.0, color="k", lw=1.2 if key == deciding else 0.6, ls="-" if key == deciding else ":")
        ax.set_xlabel(lab.replace("2R_v", f"{factor:g}R_v") if key == "delta_enclosed" else lab)
        ax.set_ylabel("voids")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    ax = flat[len(QUANTITIES)]
    bins = np.asarray(envd["bins"])
    for t, sel in (("R", ~vic), ("S", vic)):
        if sel.any():
            prof = np.asarray(envd["profile"])[sel]
            ax.plot(bins, np.nanmean(prof, axis=0), color=TYPE_COLORS[t], lw=1.6, label=f"{classify.TYPE_NAMES[t]}: rho")
            ax.plot(bins, np.nanmean(np.asarray(envd["profile_enclosed"])[sel], axis=0) + 1.0, color=TYPE_COLORS[t],
                    lw=1.2, ls="--", label=r"$1 + \Delta(<r)$")
    ax.axhline(1, color="0.6", lw=0.7, ls=":")
    ax.set_xlabel(r"$r / R_v$"); ax.set_ylabel(r"raw $\rho/\bar\rho$ (mean over voids)"); ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = flat[len(QUANTITIES) + 1]
    colors = np.where(vic, "tab:red", "tab:blue")
    ax.scatter(envd["r_v_mpc"], envd[deciding], s=10, c=colors, alpha=0.7)
    ax.axhline(0.0, color="k", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xlabel(r"$R_v$ [Mpc]")
    ax.set_ylabel(dict((k, lab) for k, lab, _r in QUANTITIES)[deciding]); ax.grid(alpha=0.3)
    ax = flat[len(QUANTITIES) + 2]
    xs = np.asarray(envd.get("delta_smoothed_enclosed", np.full(vic.size, np.nan)), dtype=float)
    ys = np.asarray(envd.get("v_shell_norm", np.full(vic.size, np.nan)), dtype=float)
    raw = np.asarray(envd.get("vic_density_raw", np.zeros(vic.size, dtype=bool)), dtype=bool)
    for mk, sel, lab in (("o", raw, "raw: void-in-cloud"), ("x", ~raw, "raw: void-in-void")):
        ok = sel & np.isfinite(xs) & np.isfinite(ys)
        if ok.any():
            ax.scatter(xs[ok], ys[ok], s=14, marker=mk, c=colors[ok], alpha=0.7, label=lab)
    ax.axhline(0.0, color="k", lw=0.8, ls=":"); ax.axvline(0.0, color="k", lw=0.8, ls=":")
    ax.set_xlabel(r"smoothed $\Delta(<3R_v)$"); ax.set_ylabel(r"$\bar v_r(2$-$3R_v)\,/\,(H a R_v)$")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, title="colour: chosen type", title_fontsize=7)
    ax = flat[len(QUANTITIES) + 3]
    ax.axis("off")
    # the type's criterion stated in the panel too: the suptitle is off when config.SHOW_TITLES is
    lines = [f"z = {z:.2f}, type by {criterion_text(criterion, factor)}", "", "void-in-cloud fraction"]
    for c in classify.CRITERIA:
        lines.append(f"  {criterion_text(c, factor)}: {summ.get(f'f_vic_{c}', float('nan')):.2f}"
                     f" (n = {summ.get(f'n_{c}', 0)})" + ("  <- chosen" if c == criterion else ""))
    lines.append("agreement (same label)")
    for i, a in enumerate(classify.CRITERIA):
        for b in classify.CRITERIA[i + 1:]:
            lines.append(f"  {a} / {b}: {summ.get(agree_key(a, b), float('nan')):.2f}"
                         f" (n = {summ.get(agree_key(a, b) + '_n', 0)})")
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8, transform=ax.transAxes)
    style.set_suptitle(fig, f"{sim}  z = {z:.2f}, void-in-cloud by {criterion_text(criterion, factor)}: "
                            f"{summ['n_S']} void-in-cloud, {summ['n_R']} void-in-void "
                            f"(f = {summ['f_vic']:.2f}, {summ['dropped']} beyond the wrap rule)")
    fig.tight_layout()
    style.save_figure(fig, path)
    plt.close(fig)


def default_tracking_dir(sim):
    """plot_void_tracking's folder for 'sim' at this smoothing, under the figure root (--tracking-dir names
    another one)."""
    return Path(config.figures_path("void_tracking")) / sim / pipeline.smoothing_tag()


def tracking_files(tdir, tag=""):
    """The void<K>_track<tag>.npz files of one tracking set, by K."""
    pat = re.compile(rf"void(\d+)_track{re.escape(tag)}\.npz$")
    out = {}
    for f in Path(tdir).glob("void*_track*.npz"):
        m = pat.match(f.name)
        if m:
            out[int(m.group(1))] = f
    return dict(sorted(out.items()))


def classify_tracks(files, sim, method, prefix, args, work_dir):
    """Each tracked void's type at its reference snapshot under --criterion (its measure around the void's centre
    there: the 2-3 R_v shell's v_r, the smoothed Delta(<3 R_v) or the raw Delta(<factor R_v)), with R_v from the
    track (its reference row) or, when that is NaN, the R_v of the catalogue's void nearest the centre (within the
    track's largest R_eff, else 5% of the box)."""
    criterion = args.criterion
    by_ref, tracks = {}, {}
    for k, f in files.items():
        with np.load(f, allow_pickle=False) as z:
            t = {key: z[key] for key in z.files}
        ref = int(t["ref_snap"]) if "ref_snap" in t else cli.DEFAULT_SNAP
        tracks[k] = t
        by_ref.setdefault(ref, []).append(k)
    out = {}
    for ref, ks in sorted(by_ref.items()):
        meth = str(tracks[ks[0]].get("method", method))
        pref = tracks[ks[0]].get("prefix")
        pref = None if pref is None or str(pref) in ("ps_output.", "output.") else str(pref)
        rows = []
        for k in ks:
            t = tracks[k]
            row = np.nonzero(np.asarray(t["snap"]) == ref)[0]
            r_v = float(t["r_v"][row[0]]) if row.size else float("nan")
            r_eff = np.asarray(t["r_eff"], dtype=float)
            rows.append((np.asarray(t["center0_frac"], dtype=float), r_v,
                         float(np.nanmax(r_eff)) if np.isfinite(r_eff).any() else None))
        try:
            g = centres_table(sim, ref, meth if pref is None else "ps", pref or prefix, rows, args,
                              Path(work_dir) / f"tracks_{ref:03d}.h5")
        except (RuntimeError, OSError) as e:
            print(f"  tracking: reference snapshot {ref} unusable: {e}")
            continue
        given, kept = np.asarray(g["given_r_v_mpc"], dtype=float), [int(i) for i in g["index"]]
        for i, k in enumerate(ks):
            if not np.isfinite(given[i]):
                print(f"  tracked void {k}: no R_v at snapshot {ref}, not typed")
                continue
            if i not in kept:
                print(f"  tracked void {k}: {float(g['shell'][1]):g} R_v reaches beyond half the box, not typed")
                continue
            j = kept.index(i)
            out[k] = dict(tracks[k], type="S" if g["vic"][j] else "R", delta_enclosed=float(g["delta_enclosed"][j]),
                          ref_snap=ref, r_v_ref=float(given[i]), measure=float(g[DECIDING[criterion]][j]))
    return out


def plot_tracking(typed, sim, factor, path, criterion=classify.DEFAULT_CRITERION):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    specs = ((axes[0, 0], "r_v", r"$R_v$ [Mpc]"), (axes[0, 1], "delta_min", r"central $\delta$"),
             (axes[1, 0], "e", "BBKS e"), (axes[1, 1], "p", "BBKS p"))
    seen = set()
    for k, t in typed.items():
        x = 1.0 + np.asarray(t["redshift"], dtype=float)
        for ax, key, _lab in specs:
            y = np.asarray(t[key], dtype=float)
            ok = np.isfinite(y) & np.isfinite(x)
            lab = None
            if (t["type"], key) not in seen and ax is axes[0, 0]:
                lab = f"{classify.TYPE_NAMES[t['type']]} ({t['type']})"
            seen.add((t["type"], key))
            ax.plot(x[ok], y[ok], "o-", ms=3, lw=1.2, color=TYPE_COLORS[t["type"]], alpha=0.8, label=lab)
        axes[0, 0].annotate(f"{k}", (x[np.isfinite(t['r_v'])][0], t["r_v"][np.isfinite(t["r_v"])][0])
                            if np.isfinite(t["r_v"]).any() else (x[0], 0), fontsize=7)
    for ax, _key, lab in specs:
        ax.set_ylabel(lab); ax.grid(alpha=0.3, which="both"); ax.set_xscale("log")
    for ax in axes[1]:
        ax.set_xlabel("1 + z")
    axes[1, 0].invert_xaxis()
    axes[0, 0].legend(fontsize=8, title=f"type by {criterion_text(criterion, factor)}", title_fontsize=8)
    n_s = sum(t["type"] == "S" for t in typed.values())
    style.set_suptitle(fig, f"{sim}: {len(typed)} tracked voids, {n_s} void-in-cloud at the reference snapshot "
                            f"({criterion_text(criterion, factor)})")
    fig.tight_layout()
    style.save_figure(fig, path)
    plt.close(fig)


def main(argv=None):
    parser = make_parser("Void-in-void versus void-in-cloud across the snapshots (by default: net infall in the "
                         "2-3 R_v shell), with the sizes, depths and shapes of the two types, the agreement of the "
                         "criteria and the tracked voids' trajectories by type.")
    parser.add_argument("--criterion", type=criterion_arg, default=classify.DEFAULT_CRITERION,
                        metavar="{" + ",".join(CRITERION_ARGS) + "}",
                        help="what makes a void void-in-cloud: velocity (default; the mean peculiar radial velocity "
                             "of the 2-3 R_v shell is negative), density-smoothed (the smoothed density contrast "
                             "within 3 R_v is positive) or density-raw (the raw one within 2 R_v, Ceccarelli et al. "
                             "2013); every criterion is measured and compared, this one sets the type")
    parser.add_argument("--factor", type=float, default=classify.ENV_FACTOR,
                        help=f"the raw density criterion's radius: its enclosed contrast is taken within this many "
                             f"R_v (default {classify.ENV_FACTOR:g}, Ceccarelli et al. 2013)")
    add_rv_definition_arg(parser, catalog.R_V_DEFINITIONS,
                          "which R_v: crossing (the mean, default), delta08 (enclosed contrast -0.8) or ridge (the "
                          "compensation ridge); a catalogue without it is rebuilt by the pipeline or gives no void",
                          dest="r_v_definition")
    parser.add_argument("--keep-overlaps", action="store_true",
                        help="every resolved void with a radius, not only the distinct ones")
    add_snaps_arg(parser, help="snapshots (default: every one with grids)")
    parser.add_argument("--tracking-dir", default=None,
                        help="folder of plot_void_tracking's void<K>_track.npz files (default: void_tracking/<sim> "
                             "under the figure root)")
    parser.add_argument("--tracking-tag", default="", help="the tracking set's file tag (default: the untagged set)")
    pipeline.add_smoothing_mpc_arg(parser)
    args = parser.parse_args(argv)
    style.apply()
    pipeline.apply_smoothing_args(args, "void-environment")
    use_data_root(args.data_root)
    ztab = gc.redshift_table(args.sim)
    ladder = snapshot_ladder(args.sim)
    if args.snaps:
        ladder = [s for s in ladder if s in set(args.snaps)]

    work_dir = tempfile.TemporaryDirectory(prefix="void_environment_")
    envs, summ, method_used, prefix_used, zs, refused = {}, {}, {}, {}, {}, []
    for s in ladder:
        if not lamina.has_grids(args.sim, s, args.method, args.prefix):
            continue                                # no grids: silent
        try:
            e = environment_table(args.sim, s, args, Path(work_dir.name) / f"snap_{s:03d}.h5")
        except (RuntimeError, OSError) as err:      # an unreadable snapshot, a bad grid, a refused catalogue
            print(f"  snap {s:3d}: left out: {err}")
            refused.append(s)
            continue
        method_used[s] = str(e["@method"])
        prefix_used[s] = f"{e['@prefix']}." if e["@prefix"] else catalog.DEFAULT_PREFIX.get(method_used[s], "")
        zs[s] = float(ztab.get(s, e["@redshift"]))
        envs[s], summ[s] = e, summary_of(e)
        st = summ[s]
        print(f"  snap {s:3d} (z={zs[s]:6.2f}): {st['n']:4d} voids, {st['n_S']:4d} void-in-cloud, {st['n_R']:4d} "
              f"void-in-void: f_vic = {st['f_vic']:.3f} [{st['f_vic_lo']:.3f}, {st['f_vic_hi']:.3f}]"
              f"  median R_v R {st['r_v_mpc_R_pct'][1]:.2f} / S {st['r_v_mpc_S_pct'][1]:.2f} Mpc"
              + (f"  ({st['dropped']} beyond the wrap rule)" if st["dropped"] else ""))
        print("             f_vic " + ", ".join(f"{c} {st[f'f_vic_{c}']:.3f}" for c in classify.CRITERIA)
              + "; agree " + ", ".join(f"{a}/{b} {st[agree_key(a, b)]:.3f}" for i, a in enumerate(classify.CRITERIA)
                                       for b in classify.CRITERIA[i + 1:]))
    if not envs:
        raise SystemExit(f"no {args.method} field grids for {args.sim} -- nothing to classify"
                         + (f" ({len(refused)} snapshot(s) left out, see above)" if refused else ""))
    snaps = sorted(envs, key=lambda s: -zs[s])            # high z first
    methods = sorted(set(method_used.values()))
    tag = name_tag(method_used, prefix_used, args.keep_overlaps, args.factor, args.r_v_definition, args.criterion)
    outdir = Path(config.figures_path(FOLDER)) / args.sim / pipeline.smoothing_tag()
    outdir.mkdir(parents=True, exist_ok=True)

    plot_evolution(snaps, [zs[s] for s in snaps], summ, args.sim, methods, args.factor,
                   outdir / f"environment_evolution{tag}.png", args.criterion)
    for s in snaps:
        plot_snapshot(envs[s], summ[s], zs[s], args.sim, args.factor, outdir / f"environment_z{zs[s]:.2f}{tag}.png",
                      args.criterion)

    tdir = Path(args.tracking_dir).expanduser() if args.tracking_dir else default_tracking_dir(args.sim)
    files = tracking_files(tdir, args.tracking_tag)
    typed = {}
    if files:
        typed = classify_tracks(files, args.sim, args.method, args.prefix, args, work_dir.name)
        if typed:
            plot_tracking(typed, args.sim, args.factor, outdir / f"environment_tracking{tag}.png", args.criterion)
            print(f"  tracked voids typed by {criterion_text(args.criterion, args.factor)}: "
                  + ", ".join(f"{k}: {t['type']} ({DECIDING[args.criterion]} {t['measure']:+.3f})"
                              for k, t in typed.items()))
    else:
        print(f"  no tracking files in {tdir}: the trajectories by type are skipped (plot_void_tracking.py writes them)")
    if not typed:
        (outdir / f"environment_tracking{tag}.png").unlink(missing_ok=True)   # an earlier run's is not this one's

    arrays = {"snaps": np.array(snaps), "redshift": np.array([zs[s] for s in snaps]),
              "method": np.array([method_used[s] for s in snaps]), "prefix": np.array([prefix_used[s] for s in snaps]),
              "factor": np.float64(args.factor), "vic_threshold": np.float64(classify.VIC_THRESHOLD),
              "distinct": not args.keep_overlaps, "criterion": np.str_(args.criterion),
              "criterion_shell": np.asarray(envs[snaps[0]]["shell"], dtype=np.float64),
              "sigma_mpc": np.float64(envs[snaps[0]]["@sigma_mpc"])}
    pair_keys = [agree_key(a, b) + sfx for i, a in enumerate(classify.CRITERIA) for b in classify.CRITERIA[i + 1:]
                 for sfx in ("", "_n")]
    for key in ("n", "n_S", "n_R", "f_vic", "f_vic_lo", "f_vic_hi", "dropped",
                *[f"f_vic_{c}" for c in classify.CRITERIA], *[f"n_{c}" for c in classify.CRITERIA], *pair_keys):
        arrays[key] = np.array([summ[s][key] for s in snaps])
    for key, _lab, _rng in QUANTITIES:
        for t in ("R", "S"):
            arrays[f"{key}_{t}_pct"] = np.array([summ[s][f"{key}_{t}_pct"] for s in snaps])
    for s in snaps:
        for key in TABLE_KEYS:
            if key in envs[s]:
                arrays[f"snap{s:03d}_{key}"] = np.asarray(envs[s][key])
    if typed:
        arrays["tracked_voids"] = np.array(sorted(typed))
        arrays["tracked_type"] = np.array([typed[k]["type"] for k in sorted(typed)])
        arrays["tracked_delta_enclosed"] = np.array([typed[k]["delta_enclosed"] for k in sorted(typed)])
        arrays["tracked_measure"] = np.array([typed[k]["measure"] for k in sorted(typed)])
    np.savez_compressed(outdir / f"environment_stats{tag}.npz", **arrays)
    work_dir.cleanup()
    print(f"-> {outdir}/environment_evolution{tag}.png, environment_z<z>{tag}.png, "
          + (f"environment_tracking{tag}.png, " if typed else "") + f"environment_stats{tag}.npz")


if __name__ == "__main__":
    main()
