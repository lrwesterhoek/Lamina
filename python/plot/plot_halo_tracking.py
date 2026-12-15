"""Track (sub)halos along their SubLink main-progenitor branch: SIZE, SHAPE, ORIENTATION, MERGERS and the DTFE / PS-DTFE
FIELD ENVIRONMENT. 'lamina halos' measures them from the merger trees, group catalogues, snapshot chunks and grids; this
script draws its table and keeps each branch as an .npz."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from dtfelib import config
from pathlib import Path
import tempfile

import numpy as np
import matplotlib.pyplot as plt

from dtfelib.cli import make_parser, use_data_root, add_ps_gradient_arg, mean_field_wanted, require_data_root
from dtfelib import lamina
from dtfelib.figures import plot_finite, save_figure   # plot_finite: a line through the finite samples only

FIGURE_ROOT = Path(config.figures_path("halo_tracking"))

WEB_NAMES = {0: "void", 1: "wall", 2: "filament", 3: "node"}
# the table's per-snapshot arrays, in the order the .npz files kept them
TRACK_KEYS = ("snap", "redshift", "subfind_id", "central", "mass_msun", "r_half_ckpc", "r200c_ckpc", "b_over_a",
              "c_over_a", "triaxiality", "major_axis_cos", "spin_cos", "pos_ckpc_h")
ENV_KEYS = ("env_density", "env_tweb", "env_vweb")


def halo_table(args, work) -> dict:
    """'lamina halos' for the parsed arguments: its table. SystemExit when lamina refuses."""
    path = Path(work) / "halos.h5"
    cmd = ["--sim", args.sim, "--data-root", str(require_data_root()), "--start-snap", args.snap,
           "--n-halos", args.top, "--min-ratio", repr(float(args.min_ratio)), "-o", path]
    if args.max_particles != 2_000_000:
        cmd += ["--max-particles", args.max_particles]
    if args.subhalo:
        cmd += ["--subhalos", *args.subhalo]
    if args.no_environment:
        cmd += ["--no-environment"]
    else:
        cmd += ["--estimator", args.method] + (["--prefix", args.prefix] if args.prefix else []) \
            + (["--raw"] if args.raw else []) + ["--ps-gradient", "mean-field" if mean_field_wanted(args) else "stored"]
    try:
        lamina.run("halos", *cmd, say=print)
    except RuntimeError as e:
        raise SystemExit(f"{args.sim}: {e}")
    return lamina.read_table(path)


def tracks_of(t) -> dict:
    """{subfind0: track} of a 'lamina halos' table, each track the dict of per-snapshot arrays the figures and the .npz
    files take (snapshots descending), with the mergers on the figure's x axis (redshift, or snapshot without any)."""
    out = {}
    for w in range(int(t["@n_halos"])):
        pre = f"halo{w}_"
        tr = {k: np.asarray(t[pre + k]) for k in TRACK_KEYS}
        tr["snap"] = tr["snap"].astype(int)
        tr["subfind_id"] = tr["subfind_id"].astype(int)
        tr["central"] = tr["central"].astype(bool)
        use_z = np.isfinite(tr["redshift"]).any()
        tr["merger_x"] = np.asarray(t[pre + "merger_redshift"], dtype=float) if use_z \
            else np.asarray(t[pre + "merger_snap"]).astype(float)
        tr["merger_ratio"] = np.asarray(t[pre + "merger_ratio"], dtype=float)
        if pre + "env_density" in t:
            tr.update({k: np.asarray(t[pre + k]) for k in ENV_KEYS})
        out[int(t[f"@{pre}subfind0"])] = tr
    return out


def plot_one(t: dict, sim: str, subfind0: int, snap0: int, outdir: Path, tag: str = ""):
    x = t["redshift"]
    xlabel = "redshift z"
    if not np.isfinite(x).any():
        x, xlabel = t["snap"], "snapshot"

    have_env = np.isfinite(t.get("env_density", np.array(np.nan))).any()
    npanel = 4 if have_env else 3
    fig, axes_ = plt.subplots(npanel, 1, figsize=(8, 4 * npanel), sharex=True)
    ax1, ax2, ax3 = axes_[0], axes_[1], axes_[2]

    ax1.plot(x, t["mass_msun"], "-", color="tab:blue", lw=1.6, label=r"$M_{\rm sub}$ [$M_\odot$]")
    ax1.set_yscale("log")
    # merger events: tick marks along the top edge (size ~ mass ratio) instead of full-height
    # vertical lines, which drowned the mass curve for merger-rich halos
    mz = np.asarray(t.get("merger_x", np.empty(0)), dtype=float)
    mr = np.asarray(t.get("merger_ratio", np.empty(0)), dtype=float)
    ok_m = np.isfinite(mz)
    if ok_m.any():
        ax1.scatter(mz[ok_m], np.full(int(ok_m.sum()), 0.97), transform=ax1.get_xaxis_transform(),
                    marker="v", s=18 + 60 * np.clip(mr[ok_m], 0, 1), color="crimson",
                    alpha=0.7, clip_on=False,
                    label=f"mergers $\\geq$1:10 (n={int(ok_m.sum())}, size~ratio)")
    ax1b = ax1.twinx()
    plot_finite(ax1b, x, t["r_half_ckpc"], "--", color="tab:orange", lw=1.2, label=r"$r_{1/2}$ [ckpc]")
    plot_finite(ax1b, x, t["r200c_ckpc"], "--", color="tab:green", lw=1.2, label=r"$R_{200c}$ [ckpc]")
    ax1b.set_yscale("log")
    ax1.set_ylabel("mass"); ax1b.set_ylabel("radius [ckpc]")
    ax1.set_title(f"{sim}  subhalo {subfind0} (snap {snap0}) — size / shape / orientation"
                  + (" / environment" if have_env else ""))
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower right")

    plot_finite(ax2, x, t["b_over_a"], "o-", ms=4, label="b/a")
    plot_finite(ax2, x, t["c_over_a"], "s-", ms=4, label="c/a")
    plot_finite(ax2, x, t["triaxiality"], "^--", ms=4, alpha=0.5, label="triaxiality T")
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("axis ratios"); ax2.legend(fontsize=9)
    if not np.isfinite(t["b_over_a"]).any():
        ax2.text(0.5, 0.5, "no particle data on disk for shape\n"
                 "(download groupcats -c and snapshot chunks)",
                 transform=ax2.transAxes, ha="center", va="center", fontsize=10, color="crimson")

    plot_finite(ax3, x, t["major_axis_cos"], "o-", ms=4, label=r"major axis $|\cos\theta|$ vs latest")
    plot_finite(ax3, x, t["spin_cos"], "-", color="tab:orange", lw=0.8, alpha=0.55,
                label=r"spin $|\cos\theta|$ vs latest (per-snapshot, noisy)")
    ax3.set_ylim(0, 1.05); ax3.set_ylabel("orientation drift")
    ax3.legend(fontsize=9)

    if have_env:
        ax4 = axes_[3]
        d = t["env_density"]
        plot_finite(ax4, x, d, "o-", ms=4, color="tab:purple",
                    label=r"$\rho/\bar\rho$ at halo position (%s)" % t.get("env_method", "?"))
        ax4.set_yscale("log")
        ax4.axhline(1.0, color="gray", lw=0.8, ls=":")
        ax4.set_ylabel(r"$\rho/\bar\rho$")
        # web class markers along the top edge (axis-fraction y), where available
        web_colors = {0: "tab:blue", 1: "tab:green", 2: "tab:orange", 3: "tab:red"}
        for name, y in (("tweb", 0.96), ("vweb", 0.88)):
            lab = t.get(f"env_{name}")
            if lab is None or not np.isfinite(lab).any():
                continue
            ok = np.isfinite(lab)
            ax4.scatter(np.asarray(x)[ok], np.full(int(ok.sum()), y),
                        transform=ax4.get_xaxis_transform(),
                        c=[web_colors[int(v)] for v in lab[ok]], marker="s", s=18,
                        label=f"{name} class (blue=void green=wall orange=fil red=node)")
        ax4.legend(fontsize=8, loc="lower right")
        ax4.set_xlabel(xlabel)
    else:
        ax3.set_xlabel(xlabel)

    for ax in axes_:
        ax.grid(alpha=0.3)
    if xlabel.startswith("redshift"):
        axes_[-1].invert_xaxis()

    outdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    save_figure(fig, outdir / f"subhalo{subfind0}_evolution{tag}.png", dpi=config.TRACK_DPI, bbox_inches="tight")
    plt.close(fig)
    np.savez_compressed(outdir / f"subhalo{subfind0}_branch{tag}.npz",
                        **{k: v for k, v in t.items() if isinstance(v, np.ndarray)})


def main(argv=None):
    def extra(p):
        p.add_argument("--subhalos", dest="subhalo", type=int, nargs="+", metavar="ID",
                       help="SubfindID(s) at --start-snap to track (default: the --n-halos most massive centrals)")
        p.add_argument("--n-halos", dest="top", type=int, default=5, metavar="N",
                       help="if --subhalos is not given: track the N most massive centrals (default 5)")
        p.add_argument("--min-ratio", type=float, default=0.1,
                       help="minimum secondary/main mass ratio for a merger tick (default 0.1)")
        p.add_argument("--no-environment", action="store_true",
                       help="skip sampling the DTFE/PS-DTFE field environment")
        p.add_argument("--max-particles", type=int, default=2_000_000,
                       help="a shape from every k-th particle above this many (default 2000000)")
    parser = make_parser("Track subhalo size/shape/orientation/mergers/environment along "
                         "SubLink main-progenitor branches.", snap_option="--start-snap",
                         snap_help="the snapshot the subhalos are chosen at and followed back from (default 99)")
    extra(parser)
    add_ps_gradient_arg(parser)
    args = parser.parse_args(argv)
    # --data-root for the trees, group catalogues, headers and grids alike
    use_data_root(args.data_root)
    with tempfile.TemporaryDirectory(prefix="halo-track-") as work:
        tracks = tracks_of(halo_table(args, work))

    # '--ps-gradient stored' changes nothing for standard DTFE (its stored V-web IS the mean field): named only for PS
    stored_ps = not mean_field_wanted(args) and args.method != "dtfe"
    if not args.no_environment:
        for t in tracks.values():
            t["env_method"] = args.method + (f", {args.prefix}" if args.prefix else "") + (", raw" if args.raw else "") \
                + (", stored PS gradient" if stored_ps else "")

    outdir = FIGURE_ROOT / args.sim
    # another grid set's environment gets its own files (the default ones keep their names)
    tag = "" if args.no_environment else (f"_{args.prefix.rstrip('.')}" if args.prefix else "") + ("_raw" if args.raw else "") \
        + ("_stored" if stored_ps else "")       # the stored PS V-web (--ps-gradient stored): its own files
    for sid, t in tracks.items():
        plot_one(t, args.sim, sid, args.snap, outdir, tag)
        print(f"    -> {outdir / f'subhalo{sid}_evolution{tag}.png'}")
    print("Done.")


if __name__ == "__main__":
    main()
