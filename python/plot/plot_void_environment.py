"""Void-in-void versus void-in-cloud across cosmic time: which voids sit in an overdense region and are expected to
shrink, and how their sizes, depths and shapes differ from the voids that keep expanding. 'lamina environment'
measures and summarises each snapshot (and types the tracked voids, --centres); this script draws its tables."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import re
import tempfile
from pathlib import Path

import numpy as np

from dtfelib import config
from dtfelib import lamina, names, settings

from dtfelib.cli import make_parser, use_data_root, snapshot_ladder, add_snaps_arg, add_rv_definition_arg
from dtfelib import figures as style
from dtfelib import cli

# --criterion's spellings at the command line (words joined by '-') against names.CRITERIA's names, which stay
# what they are inside: the npz keys (f_vic_<c>, agree_<a>__<b>, the stored 'criterion') and the figure tags.
CRITERION_ARGS = tuple(c.replace("_", "-") for c in names.CRITERIA)
criterion_arg = cli.choice_type("--criterion", CRITERION_ARGS,
                                internal={c.replace("_", "-"): c for c in names.CRITERIA})

FOLDER = "void_environment"
PCT = (16, 50, 84)
TYPE_COLORS = {"R": style.COLORS[0], "S": style.COLORS[1]}
# the per-void quantities stored and drawn: (key, label, histogram range or None)
QUANTITIES = (("r_v_mpc", "void radius $R_v$ [Mpc]", None),
              ("delta_c", style.MAP_LABELS["delta"] + " at the centre", (-1.0, 0.2)),
              ("delta_enclosed", "mean density contrast within {factor} $R_v$, not smoothed", None),
              ("delta_smoothed_enclosed", "mean density contrast within 3 $R_v$, smoothed", None),
              ("v_shell_norm", "outflow velocity at 2 – 3 $R_v$ / ($aHR_v$)", None),
              ("e", "ellipticity e", (0.0, 0.6)),
              ("p", "prolateness p", (-0.4, 0.4)),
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
# the criteria in words for a legend
CRITERION_WORDS = {"velocity": "matter flows in at 2 – 3 $R_v$", "density_smoothed": "overdense within 3 $R_v$, smoothed",
                   "density_raw": "overdense within {factor} $R_v$, not smoothed"}


def criterion_text(criterion, factor=names.ENV_FACTOR):
    """The criterion and its shell in words for the figures (no option syntax): 'mean v_r(2-3 R_v) < 0' etc."""
    if criterion == "density_raw":
        return f"raw Delta(<{float(factor):g} R_v) > 0"
    return names.CRITERION_LABEL[criterion]


def agree_key(a, b):
    return f"agree_{a}__{b}"


def summary_of(t):
    """A snapshot's summary as lamina environment wrote it: counts, the void-in-cloud fraction with its bootstrap band
    (1000 resamples, seed 0), every criterion's fraction and their agreement, per type the 16/50/84% of every
    quantity."""
    keys = ["n", "n_S", "n_R", "f_vic", "f_vic_lo", "f_vic_hi", "dropped"]
    keys += [f"{p}_{c}" for c in names.CRITERIA for p in ("f_vic", "n")]
    keys += [agree_key(a, b) + sfx for i, a in enumerate(names.CRITERIA) for b in names.CRITERIA[i + 1:]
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
             criterion=names.DEFAULT_CRITERION):
    """plot_void_population's rule (untagged for PS-DTFE's default grids), plus '_x<factor>' off the default,
    '_rv<definition>' for an R_v other than the crossing one and '_<criterion>' for every criterion but
    UNTAGGED_CRITERION (density_raw), the default velocity included."""
    return (names.output_tag(((m, prefix_used[s]) for s, m in method_used.items()), keep_overlaps)
            + ("" if float(factor) == names.ENV_FACTOR else f"_x{float(factor):g}")
            + ("" if definition == "crossing" else f"_rv{definition}")
            + ("" if criterion == UNTAGGED_CRITERION else f"_{criterion}"))


def quantity_label(key, factor):
    return {k: lab for k, lab, _rng in QUANTITIES}[key].format(factor=f"{factor:g}")


def plot_evolution(sims, z, summ, sim, factor, path, criterion=names.DEFAULT_CRITERION):
    """'<path>_<fraction|radius|depth|ellipticity|prolateness|outflow>.png' against redshift."""
    x = 1.0 + np.asarray(z)
    fig, ax = style.line_figure()
    for c, color in zip(names.CRITERIA, style.COLORS):        # the band: the type's own criterion's
        frac = np.array([summ[s].get(f"f_vic_{c}", np.nan) for s in sims], dtype=float)
        band = None
        if c == criterion:
            frac = np.array([summ[s]["f_vic"] for s in sims])
            band = [np.array([summ[s][f"f_vic_{e}"] for s in sims]) for e in ("lo", "hi")]
        if np.isfinite(frac).any():
            style.line(ax, x, frac, color=color, band=band, label=CRITERION_WORDS[c].format(factor=f"{factor:g}"))
    style.redshift_axis(ax, z)
    ax.set(ylabel="voids inside an overdense region", ylim=(0, 1))
    style.percent(ax.yaxis)
    ax.legend()
    style.title(ax, "void-in-cloud fraction", sim)
    style.save_figure(fig, style.part(path, "fraction"))
    for name, key in (("radius", "r_v_mpc"), ("depth", "delta_c"), ("ellipticity", "e"), ("prolateness", "p"),
                      ("outflow", "v_shell_norm")):
        fig, ax = style.line_figure()
        for t in ("R", "S"):
            lo, med, hi = np.array([summ[s].get(f"{key}_{t}_pct", np.full(3, np.nan)) for s in sims], dtype=float).T
            style.line(ax, x, med, color=TYPE_COLORS[t], label=names.TYPE_NAMES[t], band=(lo, hi))
        if key in ("p", "v_shell_norm"):
            style.level(ax, 0)
        style.redshift_axis(ax, z)
        ax.set_ylabel("median " + quantity_label(key, factor))
        ax.legend()
        style.title(ax, "two kinds of voids", sim)
        style.save_figure(fig, style.part(path, name))


def plot_snapshot(envd, summ, z, sim, factor, path, criterion=names.DEFAULT_CRITERION):
    """'<path>_<quantity>.png' (one histogram each), '_profile', '_size' and '_two_criteria'; the agreement of the
    criteria goes to the log."""
    vic = np.asarray(envd["vic"], dtype=bool)
    deciding = DECIDING[criterion]
    kinds = (("R", ~vic), ("S", vic))

    def done(fig, ax, name, heading="two kinds of voids"):
        style.legend(ax)
        style.title(ax, heading, sim, style.at_redshift(z))
        style.save_figure(fig, style.part(path, name))

    for key, _lab, rng in QUANTITIES:
        vals = np.asarray(envd.get(key, np.full(vic.size, np.nan)), dtype=float)
        fin = vals[np.isfinite(vals)]
        if not fin.size:
            continue
        edges = np.linspace(*(rng or ((fin.min(), fin.max()) if np.ptp(fin) > 0 else (fin.min() - 0.5, fin.min() + 0.5))), 21)
        fig, ax = style.line_figure()
        for t, sel in kinds:
            v = vals[sel & np.isfinite(vals)]
            if v.size:
                ax.hist(v, bins=edges, histtype="step", lw=1.8, color=TYPE_COLORS[t], label=f"{names.TYPE_NAMES[t]} ({v.size})")
        if key == deciding:
            style.level(ax, x=0)
        ax.set(xlabel=quantity_label(key, factor), ylabel="number of voids")
        done(fig, ax, key)

    fig, ax = style.line_figure()
    for t, _sel in kinds:
        if f"profile_mean_{t}" in envd:                 # lamina's mean over the type's voids
            style.line(ax, envd["bins"], envd[f"profile_mean_{t}"], color=TYPE_COLORS[t], marker=None, label=names.TYPE_NAMES[t])
    style.level(ax, 1)
    ax.set(xlabel="distance from the centre r/$R_v$", ylabel=style.MAP_LABELS["density"])
    done(fig, ax, "profile", "density around the voids")

    fig, ax = style.line_figure()
    for t, sel in kinds:
        ax.scatter(np.asarray(envd["r_v_mpc"])[sel], np.asarray(envd[deciding])[sel], s=10, lw=0, color=TYPE_COLORS[t],
                   alpha=0.7, label=names.TYPE_NAMES[t])
    style.level(ax, 0)
    ax.set_xscale("log")
    ax.set(xlabel=quantity_label("r_v_mpc", factor), ylabel=quantity_label(deciding, factor))
    style.log_ticks(ax.xaxis)
    done(fig, ax, "size")

    xs, ys = (np.asarray(envd.get(k, np.full(vic.size, np.nan)), dtype=float) for k in ("delta_smoothed_enclosed", "v_shell_norm"))
    if (np.isfinite(xs) & np.isfinite(ys)).any():
        fig, ax = style.line_figure()
        for t, sel in kinds:
            ax.scatter(xs[sel], ys[sel], s=10, lw=0, color=TYPE_COLORS[t], alpha=0.7, label=names.TYPE_NAMES[t])
        style.level(ax, 0)
        style.level(ax, x=0)
        ax.set(xlabel=quantity_label("delta_smoothed_enclosed", factor), ylabel=quantity_label("v_shell_norm", factor))
        done(fig, ax, "two_criteria", "density and flow around the voids")


def default_tracking_dir(sim):
    """plot_void_tracking's folder for 'sim' at this smoothing, under the figure root (--tracking-dir names
    another one)."""
    return Path(config.figures_path("void_tracking")) / sim / settings.smoothing_tag()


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


# the tracked voids' figures: name -> (their key in the tracking file, the quantity on the axis)
TRACKED = {"radius": ("r_v", "r_v_mpc"), "depth": ("delta_min", "delta_c"), "ellipticity": ("e", "e"), "prolateness": ("p", "p")}


def plot_tracking(typed, sim, factor, path):
    """'<path>_<radius|depth|ellipticity|prolateness>.png': each tracked void's line, coloured by its type."""
    for name, (key, quantity) in TRACKED.items():
        fig, ax = style.line_figure()
        seen, zs = set(), []
        for t in typed.values():
            z = np.asarray(t["redshift"], dtype=float)
            zs.extend(z[np.isfinite(z)])
            style.line(ax, 1.0 + z, np.asarray(t[key], dtype=float), color=TYPE_COLORS[t["type"]], lw=1.2, ms=3,
                       label=None if t["type"] in seen else names.TYPE_NAMES[t["type"]])
            seen.add(t["type"])
        style.redshift_axis(ax, np.unique(zs))
        ax.set_ylabel(quantity_label(quantity, factor))
        style.legend(ax)
        style.title(ax, "tracked voids", sim)
        style.save_figure(fig, style.part(path, name))


def main(argv=None):
    parser = make_parser("Void-in-void versus void-in-cloud across the snapshots (by default: net infall in the "
                         "2-3 R_v shell), with the sizes, depths and shapes of the two types, the agreement of the "
                         "criteria and the tracked voids' trajectories by type.")
    parser.add_argument("--criterion", type=criterion_arg, default=names.DEFAULT_CRITERION,
                        metavar="{" + ",".join(CRITERION_ARGS) + "}",
                        help="what makes a void void-in-cloud: velocity (default; the mean peculiar radial velocity "
                             "of the 2-3 R_v shell is negative), density-smoothed (the smoothed density contrast "
                             "within 3 R_v is positive) or density-raw (the raw one within 2 R_v, Ceccarelli et al. "
                             "2013); every criterion is measured and compared, this one sets the type")
    parser.add_argument("--factor", type=float, default=names.ENV_FACTOR,
                        help=f"the raw density criterion's radius: its enclosed contrast is taken within this many "
                             f"R_v (default {names.ENV_FACTOR:g}, Ceccarelli et al. 2013)")
    add_rv_definition_arg(parser, names.R_V_DEFINITIONS,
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
    settings.add_smoothing_mpc_arg(parser)
    args = parser.parse_args(argv)
    style.apply()
    settings.apply_smoothing_args(args, "void-environment")
    use_data_root(args.data_root)
    ztab = lamina.redshift_table(args.sim)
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
        prefix_used[s] = f"{e['@prefix']}." if e["@prefix"] else names.DEFAULT_PREFIX.get(method_used[s], "")
        zs[s] = float(ztab.get(s, e["@redshift"]))
        envs[s], summ[s] = e, summary_of(e)
        st = summ[s]
        print(f"  snap {s:3d} (z={zs[s]:6.2f}): {st['n']:4d} voids, {st['n_S']:4d} void-in-cloud, {st['n_R']:4d} "
              f"void-in-void: f_vic = {st['f_vic']:.3f} [{st['f_vic_lo']:.3f}, {st['f_vic_hi']:.3f}]"
              f"  median R_v R {st['r_v_mpc_R_pct'][1]:.2f} / S {st['r_v_mpc_S_pct'][1]:.2f} Mpc"
              + (f"  ({st['dropped']} beyond the wrap rule)" if st["dropped"] else ""))
        print("             f_vic " + ", ".join(f"{c} {st[f'f_vic_{c}']:.3f}" for c in names.CRITERIA)
              + "; agree " + ", ".join(f"{a}/{b} {st[agree_key(a, b)]:.3f}" for i, a in enumerate(names.CRITERIA)
                                       for b in names.CRITERIA[i + 1:]))
    if not envs:
        raise SystemExit(f"no {args.method} field grids for {args.sim} -- nothing to classify"
                         + (f" ({len(refused)} snapshot(s) left out, see above)" if refused else ""))
    snaps = sorted(envs, key=lambda s: -zs[s])            # high z first
    tag = name_tag(method_used, prefix_used, args.keep_overlaps, args.factor, args.r_v_definition, args.criterion)
    outdir = Path(config.figures_path(FOLDER)) / args.sim / settings.smoothing_tag()
    outdir.mkdir(parents=True, exist_ok=True)

    plot_evolution(snaps, [zs[s] for s in snaps], summ, args.sim, args.factor,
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
            plot_tracking(typed, args.sim, args.factor, outdir / f"environment_tracking{tag}.png")
            print(f"  tracked voids typed by {criterion_text(args.criterion, args.factor)}: "
                  + ", ".join(f"{k}: {t['type']} ({DECIDING[args.criterion]} {t['measure']:+.3f})"
                              for k, t in typed.items()))
    else:
        print(f"  no tracking files in {tdir}: the trajectories by type are skipped (plot_void_tracking.py writes them)")
    if not typed:
        for name in TRACKED:                                                  # an earlier run's are not this one's
            style.remove_figure(outdir / f"environment_tracking{tag}_{name}.png")

    arrays = {"snaps": np.array(snaps), "redshift": np.array([zs[s] for s in snaps]),
              "method": np.array([method_used[s] for s in snaps]), "prefix": np.array([prefix_used[s] for s in snaps]),
              "factor": np.float64(args.factor), "vic_threshold": np.float64(names.VIC_THRESHOLD),
              "distinct": not args.keep_overlaps, "criterion": np.str_(args.criterion),
              "criterion_shell": np.asarray(envs[snaps[0]]["shell"], dtype=np.float64),
              "sigma_mpc": np.float64(envs[snaps[0]]["@sigma_mpc"])}
    pair_keys = [agree_key(a, b) + sfx for i, a in enumerate(names.CRITERIA) for b in names.CRITERIA[i + 1:]
                 for sfx in ("", "_n")]
    for key in ("n", "n_S", "n_R", "f_vic", "f_vic_lo", "f_vic_hi", "dropped",
                *[f"f_vic_{c}" for c in names.CRITERIA], *[f"n_{c}" for c in names.CRITERIA], *pair_keys):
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
    print(f"-> {outdir}/environment_evolution{tag}_*.png, environment_z<z>{tag}_*.png, "
          + (f"environment_tracking{tag}_*.png, " if typed else "") + f"environment_stats{tag}.npz")


if __name__ == "__main__":
    main()
