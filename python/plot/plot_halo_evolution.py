"""The evolution figures of 'lamina halos' (drawn by plot_halo_tracking.py; this file only draws, lamina computes):

  * subhalo<ID>_filmstrip.png: the halo's particles (its FoF group's for a central) at up to eight snapshots of the
    branch, early to late, in three projections of one frame fixed at the latest shape's axes, with the shadows of the
    iterative ellipsoids within each --shape-radii fraction of R200c (and within R200c), the tidal axes e_1 (fastest
    collapse) and e_3 (slowest: the filament axis) and the spin;
  * subhalo<ID>_deformation.png: the path of the shape in the b/a - c/a plane (triaxiality lines; mergers starred),
    the major and minor axes, the spin and the tidal axes on a sphere in that frame, and with --shape-radii the shape
    against radius at every snapshot, each radius against time, and the twist of the major axis from inside out;
  * subhalo<ID>_tree.png: the whole merger tree above the mass cut, one row per branch, the nodes sized by mass and
    coloured by the environment at them (smoothed density, web class, nearest void in its radius);
  * subhalo<ID>_evolution.gif (or .mp4 where ffmpeg is installed): the filmstrip as an animation, cross-faded between
    snapshots."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from dtfelib import config
from dtfelib.figures import plot_finite, save_figure

# the table's per-halo evolution arrays (those it has)
EVO_KEYS = ("frame", "frame_dirs", "sr_b_over_a", "sr_c_over_a", "sr_major_ckpc", "sr_axes", "sr_n_used",
            "sr_converged", "sr_major_cos", "r_conv_ckpc", "image", "image_n", "image_half_ckpc_h", "sr_shadow_ckpc_h",
            "it_shadow_ckpc_h", "tree_snap", "tree_redshift", "tree_time_gyr", "tree_desc", "tree_subfind", "tree_row", "tree_mass_msun",
            "tree_main", "tree_pos_ckpc_h", "tree_env_smooth", "tree_web_class", "tree_void_x")
PLANES = ((0, 1), (0, 2), (1, 2))
AXIS_NAMES = ("major", "intermediate", "minor")
WEB_NAMES = ("void", "sheet", "filament", "knot")
WEB_COLORS = ("#4c78a8", "#59a14f", "#f28e2b", "#e15759")
DIR_STYLE = {3: ("#ff5a5a", r"tidal $e_1$ (collapse)"), 4: ("#5ab4ff", r"tidal $e_3$ (filament axis)")}


def evolution_of(t, pre) -> dict:
    """The evolution arrays and attributes of one halo of a 'lamina halos' table (empty without any)."""
    e = {k: np.asarray(t[pre + k]) for k in EVO_KEYS if pre + k in t}
    if not e:
        return e
    for k in ("frame_snap", "frame_source"):
        if f"@{pre}{k}" in t:
            e[k] = t[f"@{pre}{k}"]
    for k in ("shape_radii", "env_smooth_mpc"):
        if k in t:
            e[k] = np.asarray(t[k], float)
    return e


def _x_axis(t):
    x = np.asarray(t["redshift"], float)
    if np.isfinite(x).any():
        return x, "redshift z", True
    return np.asarray(t["snap"], float), "snapshot", False


def _shape_at_r200(t):
    """The shape the figures follow: the iterative one within R200c where measured, else the mass tensor's."""
    ex = t.get("_extras", {})
    if "it_b_over_a" in ex and np.isfinite(ex["it_b_over_a"]).any():
        return ex["it_b_over_a"], ex["it_c_over_a"], "iterative, R200c"
    return np.asarray(t["b_over_a"], float), np.asarray(t["c_over_a"], float), "mass tensor"


def _merger_at(t, i):
    """The largest merger ratio recorded at snapshot index i, NaN without one."""
    ms, mr = t.get("_merger_snap", t.get("merger_snap")), t.get("merger_ratio")
    if ms is None or not len(ms):
        return np.nan
    hit = np.asarray(mr, float)[np.asarray(ms) == t["snap"][i]]
    return float(hit.max()) if hit.size else np.nan


def _panel(ax, e, i, pl, attrs, hubble, vmax, image=None, labels=True):
    """One projection of snapshot index i: the image, the ellipsoids' shadows, the tidal axes, the spin."""
    extent = float(attrs.get("image_extent", 1.5))
    half = float(e["image_half_ckpc_h"][i])
    unit = half / extent if attrs.get("image_scale", "r200c") == "r200c" else hubble
    L = half / unit
    img = e["image"][i, pl] if image is None else image
    ax.imshow(np.log10(1.0 + img), origin="lower", extent=(-L, L, -L, L), cmap="magma", vmin=0, vmax=vmax,
              interpolation="nearest")
    a_, b_ = PLANES[pl]
    if "sr_shadow_ckpc_h" in e:
        sh = e["sr_shadow_ckpc_h"][i]
        cols = plt.cm.Greys(np.linspace(0.35, 0.05, sh.shape[0]))
        for k in range(sh.shape[0]):
            a, b, ang = sh[k, pl]
            if np.isfinite(a) and a > 0:
                ax.add_patch(Ellipse((0, 0), 2 * a / unit, 2 * b / unit, angle=np.degrees(ang), fill=False,
                                     color=cols[k], lw=1.0))
    if "it_shadow_ckpc_h" in e:
        a, b, ang = e["it_shadow_ckpc_h"][i, pl]
        if np.isfinite(a) and a > 0:
            ax.add_patch(Ellipse((0, 0), 2 * a / unit, 2 * b / unit, angle=np.degrees(ang), fill=False,
                                 color="#7fe7ff", lw=1.0, ls="--"))
    d = e.get("frame_dirs")
    if d is not None:
        for k, (col, _) in DIR_STYLE.items():
            v = d[i, k]
            if np.all(np.isfinite(v)):
                ax.plot([-0.85 * L * v[a_], 0.85 * L * v[a_]], [-0.85 * L * v[b_], 0.85 * L * v[b_]], color=col, lw=1.4)
        v = d[i, 2]
        if np.all(np.isfinite(v)):
            ax.annotate("", xy=(0.7 * L * v[a_], 0.7 * L * v[b_]), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2))
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)
    if labels:
        ax.set_xlabel(AXIS_NAMES[a_], fontsize=7, labelpad=1)
        ax.set_ylabel(AXIS_NAMES[b_], fontsize=7, labelpad=1)


def _legend_handles(e):
    h = [Line2D([], [], color="0.75", lw=1.0, label="iterative ellipsoids (--shape-radii)")]
    if "it_shadow_ckpc_h" in e:
        h.append(Line2D([], [], color="#7fe7ff", lw=1.0, ls="--", label="iterative ellipsoid, R200c"))
    if "frame_dirs" in e:
        for k, (col, lab) in DIR_STYLE.items():
            if np.isfinite(e["frame_dirs"][:, k]).any():
                h.append(Line2D([], [], color=col, lw=1.4, label=lab))
        h.append(Line2D([], [], color="k", lw=1.2, marker=">", ms=5, label="spin"))
    return h


def _imaged(e, most=None):
    """Snapshot indices with an image, early to late, at most 'most' spread over the branch."""
    have = np.flatnonzero(np.asarray(e["image_n"]) > 0)[::-1]
    if most and len(have) > most:
        have = have[np.unique(np.round(np.linspace(0, len(have) - 1, most)).astype(int))]
    return have


def _unit_text(e, attrs):
    if attrs.get("image_scale", "r200c") == "r200c":
        return f"lengths in R200c of each snapshot (a satellite: its farthest particle); half-width {attrs.get('image_extent', 1.5):g}"
    return "lengths in ckpc (comoving), every snapshot at the latest R200c"


def filmstrip(t, sim, subfind0, snap0, outdir: Path, tag="", attrs=None, most=8):
    e = t.get("_evo", {})
    if "image" not in e:
        return None
    attrs = attrs or {}
    have = _imaged(e, most)
    if not len(have):
        return None
    hubble = float(attrs.get("hubble", 1.0))
    vmax = max(float(np.log10(1.0 + e["image"][i]).max()) for i in have) or 1.0
    fig, axes = plt.subplots(3, len(have), figsize=(2.15 * len(have) + 0.9, 7.2), squeeze=False)
    for c, i in enumerate(have):
        for pl in range(3):
            _panel(axes[pl, c], e, i, pl, attrs, hubble, vmax, labels=(c == 0))
            if c:
                axes[pl, c].set_yticklabels([])
        z = t["redshift"][i]
        head = (f"z = {z:.2f}" if np.isfinite(z) else f"snap {t['snap'][i]}") + f"\nsnap {t['snap'][i]}"
        head += f", {t['mass_msun'][i]:.2g} M$_\\odot$"
        r = _merger_at(t, i)
        if np.isfinite(r):
            head += f"\nmerger 1:{1 / r:.1f}"
        axes[0, c].set_title(head, fontsize=7)
    fig.legend(handles=_legend_handles(e), loc="lower center", ncol=5, fontsize=7, frameon=False)
    fs = e.get("frame_snap", -1)
    fig.suptitle(f"{sim}  subhalo {subfind0} (snap {snap0}) — particles in the frame of the snap-{fs} "
                 f"{e.get('frame_source', 'shape')} axes\n{_unit_text(e, attrs)}", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    path = outdir / f"subhalo{subfind0}_filmstrip{tag}.png"
    save_figure(fig, path, dpi=config.TRACK_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _sphere_xy(v):
    """Longitude and latitude (radians) of unit vectors in the frame, for a Mollweide map."""
    v = np.asarray(v, float)
    return np.arctan2(v[..., 1], v[..., 0]), np.arcsin(np.clip(v[..., 2], -1, 1))


def _resolved(t, e, radii):
    """(n, radii) True where a radius lies outside Power et al.'s convergence radius (or none is known)."""
    n = len(t["snap"])
    if "r_conv_ckpc" not in e or radii is None:
        return np.ones((n, 0 if radii is None else len(radii)), bool)
    r200 = np.asarray(t["r200c_ckpc"], float)[:, None]
    rc = np.asarray(e["r_conv_ckpc"], float)[:, None]
    with np.errstate(invalid="ignore"):
        return ~(np.asarray(radii, float)[None, :] * r200 < rc)


def _region_text(attrs):
    attrs = attrs or {}
    if attrs.get("shape_region", "enclosed") == "shell":
        return f"local shape in ellipsoidal shells of {float(attrs.get('shape_shell_dex', 0.1)):g} dex"
    return "shape within the ellipsoid"


def deformation(t, sim, subfind0, snap0, outdir: Path, tag="", attrs=None):
    e = t.get("_evo", {})
    if "frame_dirs" not in e:
        return None
    attrs = attrs or {}
    x, xlabel, use_z = _x_axis(t)
    q, s, which = _shape_at_r200(t)
    radii = e.get("shape_radii")
    has_r = "sr_b_over_a" in e and np.isfinite(e["sr_b_over_a"]).any()
    panels = ["path", "sphere"] + (["time", "q_r", "s_r", "twist"] if has_r else [])
    ncol = 3 if has_r else 2
    nrow = (len(panels) + ncol - 1) // ncol
    fig = plt.figure(figsize=(5.0 * ncol, 4.3 * nrow))
    zc = np.where(np.isfinite(x), x, np.nan)
    norm = plt.Normalize(np.nanmin(zc), np.nanmax(zc)) if np.isfinite(zc).any() else plt.Normalize(0, 1)
    cmap = plt.cm.viridis_r if use_z else plt.cm.viridis
    mergers = np.array([np.isfinite(_merger_at(t, i)) for i in range(len(t["snap"]))])
    for k, p in enumerate(panels):
        if p == "sphere":
            ax = fig.add_subplot(nrow, ncol, k + 1, projection="mollweide")
        else:
            ax = fig.add_subplot(nrow, ncol, k + 1)
        if p == "path":
            ss = np.linspace(0, 1, 101)
            for T, ls in ((1 / 3, ":"), (2 / 3, "--")):
                ax.plot(np.sqrt(1 - T * (1 - ss ** 2)), ss, color="gray", lw=0.8, ls=ls)
            ax.plot([0, 1], [0, 1], color="k", lw=0.8)
            ax.text(0.55, 0.12, "prolate", fontsize=7, color="gray")
            ax.text(0.9, 0.35, "oblate", fontsize=7, color="gray", rotation=90)
            if has_r:
                for j in range(e["sr_b_over_a"].shape[1]):
                    plot_finite(ax, e["sr_b_over_a"][:, j], e["sr_c_over_a"][:, j], "-", lw=0.7, color="0.7", alpha=0.7)
            ok = np.isfinite(q) & np.isfinite(s)
            ax.plot(q[ok], s[ok], "-", color="0.3", lw=1.0)
            sc = ax.scatter(q[ok], s[ok], c=zc[ok], cmap=cmap, norm=norm, s=28, zorder=3, edgecolor="k", lw=0.3)
            if (mergers & ok).any():
                ax.scatter(q[mergers & ok], s[mergers & ok], marker="*", s=140, facecolor="none", edgecolor="crimson",
                           lw=1.0, zorder=4, label="merger")
                ax.legend(fontsize=7, loc="upper left")
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("b/a")
            ax.set_ylabel("c/a")
            ax.set_title(f"shape path ({which}); dotted T = 1/3, dashed T = 2/3", fontsize=8)
            fig.colorbar(sc, ax=ax, label=xlabel, fraction=0.046)
        elif p == "sphere":
            d = e["frame_dirs"]
            for kk, (mk, col, lab) in enumerate(((("o", "k", "major axis")), ("s", "0.45", "minor axis"),
                                                  ("^", "goldenrod", "spin"), ("x", "#d62728", r"tidal $e_1$"),
                                                  ("+", "#1f77b4", r"tidal $e_3$"))):
                ok = np.isfinite(d[:, kk, 0])
                if not ok.any():
                    continue
                lon, lat = _sphere_xy(d[ok, kk])
                ax.plot(lon, lat, "-", color=col, lw=0.6, alpha=0.6)
                ax.scatter(lon, lat, c=zc[ok], cmap=cmap, norm=norm, marker=mk, s=26, lw=0.9,
                           edgecolor=col if mk not in ("x", "+") else None)
                ax.scatter([], [], marker=mk, facecolor="0.5" if mk not in ("x", "+") else None,
                           edgecolor=col if mk not in ("x", "+") else None, color=col if mk in ("x", "+") else None,
                           label=lab)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=6)
            ax.legend(fontsize=6, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.32))
            ax.set_title(f"directions in the frame (major axis at snap {e.get('frame_snap', '?')} = centre;\n"
                         f"fill: {xlabel}, edge: which direction)", fontsize=8)
        elif p == "time":
            cols = plt.cm.plasma(np.linspace(0.1, 0.85, len(radii)))
            res = _resolved(t, e, radii)
            for j, f in enumerate(radii):
                plot_finite(ax, x, e["sr_b_over_a"][:, j], "o-", ms=3, color=cols[j], label=f"b/a, {f:g} R200c")
                plot_finite(ax, x, e["sr_c_over_a"][:, j], "s--", ms=3, color=cols[j], label=f"c/a, {f:g} R200c")
                bad = ~res[:, j] & np.isfinite(e["sr_b_over_a"][:, j])
                if bad.any():                           # inside the convergence radius: open markers
                    ax.scatter(np.asarray(x)[bad], e["sr_b_over_a"][bad, j], s=22, facecolor="white",
                               edgecolor=cols[j], zorder=3)
                    ax.scatter(np.asarray(x)[bad], e["sr_c_over_a"][bad, j], s=22, marker="s", facecolor="white",
                               edgecolor=cols[j], zorder=3)
            for i in np.flatnonzero(mergers):
                ax.axvline(x[i], color="crimson", lw=0.6, alpha=0.5)
            ax.set_ylim(0, 1.05)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("axis ratio")
            ax.legend(fontsize=6, ncol=2)
            if use_z:
                ax.invert_xaxis()
            ax.set_title(f"{_region_text(attrs)}, each radius over time\n(red: mergers; open: inside the convergence "
                         "radius, Power et al. 2003)", fontsize=8)
        elif p in ("q_r", "s_r"):
            val = e["sr_b_over_a"] if p == "q_r" else e["sr_c_over_a"]
            res = _resolved(t, e, radii)
            for i in range(val.shape[0]):
                if np.isfinite(val[i]).any():
                    col = cmap(norm(zc[i])) if np.isfinite(zc[i]) else "0.5"
                    plot_finite(ax, radii, val[i], "-", lw=1.0, color=col)
                    for good, face in ((res[i], col), (~res[i], "white")):
                        ok = good & np.isfinite(val[i])
                        if ok.any():
                            ax.scatter(np.asarray(radii)[ok], val[i][ok], s=14, facecolor=face, edgecolor=col, zorder=3)
            ax.set_xscale("log")
            ax.set_ylim(0, 1.05)
            ax.set_xlabel(r"$r / R_{200c}$")
            ax.set_ylabel("b/a" if p == "q_r" else "c/a")
            ax.set_title(("b/a" if p == "q_r" else "c/a") + " against radius, coloured by " + xlabel +
                         "\n(open: inside the convergence radius)", fontsize=8)
        elif p == "twist":
            cosv = e["sr_major_cos"]
            out_r = int(np.argmax(radii))
            cols = plt.cm.plasma(np.linspace(0.1, 0.85, len(radii)))
            for j, f in enumerate(radii):
                if j == out_r:
                    continue
                plot_finite(ax, x, np.degrees(np.arccos(np.clip(cosv[:, j], 0, 1))), "o-", ms=3, color=cols[j],
                            label=f"{f:g} R200c")
            for i in np.flatnonzero(mergers):
                ax.axvline(x[i], color="crimson", lw=0.6, alpha=0.5)
            ax.set_ylim(0, 90)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(f"angle to the major axis at {radii[out_r]:g} R200c [deg]")
            ax.legend(fontsize=6)
            if use_z:
                ax.invert_xaxis()
            ax.set_title("twist of the major axis from inside out", fontsize=8)
        if p != "sphere":
            ax.grid(alpha=0.3)
    fig.suptitle(f"{sim}  subhalo {subfind0} (snap {snap0}) — shape and orientation along the branch", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = outdir / f"subhalo{subfind0}_deformation{tag}.png"
    save_figure(fig, path, dpi=config.TRACK_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def tree_diagram(t, sim, subfind0, snap0, outdir: Path, tag="", attrs=None):
    e = t.get("_evo", {})
    if "tree_snap" not in e or not len(e["tree_snap"]):
        return None
    snap_n = e["tree_snap"].astype(float)
    tt = e.get("tree_time_gyr")
    use_time = tt is not None and np.isfinite(tt).all()
    snap = tt.astype(float) if use_time else snap_n        # the x axis: cosmic time where known, else the snapshot
    row = e["tree_row"].astype(float)
    desc = e["tree_desc"].astype(int)
    mass = e["tree_mass_msun"].astype(float)
    main = e["tree_main"].astype(bool)
    views = []
    if "tree_env_smooth" in e and np.isfinite(e["tree_env_smooth"]).any():
        radii = e.get("env_smooth_mpc", np.arange(e["tree_env_smooth"].shape[1], dtype=float))
        j = int(np.argmax(radii))
        with np.errstate(divide="ignore", invalid="ignore"):
            views.append(("env", np.log10(e["tree_env_smooth"][:, j]),
                          rf"$\log_{{10}}\,\rho/\bar\rho$ smoothed {radii[j]:g} Mpc"))
    if "tree_web_class" in e and (e["tree_web_class"] >= 0).any():
        views.append(("web", e["tree_web_class"].astype(float), "web class"))
    if "tree_void_x" in e and np.isfinite(e["tree_void_x"]).any():
        views.append(("void", e["tree_void_x"].astype(float), r"$r / R_v$ of the nearest void"))
    if not views:
        views.append(("mass", np.log10(mass), r"$\log_{10} M\ [M_\odot]$"))
    span = row.max() - row.min()
    h = float(np.clip(1.6 + 0.12 * span, 2.6, 9.0))
    fig, axes = plt.subplots(len(views), 1, figsize=(11, h * len(views) + 0.6), sharex=True, squeeze=False)
    axes = axes[:, 0]
    seg = [((snap[q], row[q]), (snap[desc[q]], row[desc[q]])) for q in range(len(snap)) if desc[q] >= 0]
    on_main = [main[q] and main[desc[q]] for q in range(len(snap)) if desc[q] >= 0]
    size = 4 + 140 * np.sqrt(np.clip(mass / mass[0], 0, None))
    for ax, (kind, val, label) in zip(axes, views):
        ax.add_collection(LineCollection([s for s, m in zip(seg, on_main) if not m], colors="0.6", lw=0.6, zorder=1))
        ax.add_collection(LineCollection([s for s, m in zip(seg, on_main) if m], colors="k", lw=1.8, zorder=1))
        ok = np.isfinite(val) & ((val >= 0) if kind == "web" else True)
        ax.scatter(snap[~ok], row[~ok], s=size[~ok], facecolor="none", edgecolor="0.6", lw=0.5, zorder=2)
        if kind == "web":
            from matplotlib.colors import ListedColormap, BoundaryNorm
            cm = ListedColormap(WEB_COLORS)
            sc = ax.scatter(snap[ok], row[ok], s=size[ok], c=val[ok], cmap=cm, norm=BoundaryNorm(np.arange(-0.5, 4), 4),
                            edgecolor="k", lw=0.3, zorder=3)
            cb = fig.colorbar(sc, ax=ax, ticks=range(4), fraction=0.03, pad=0.01)
            cb.ax.set_yticklabels(WEB_NAMES)
        elif kind == "void":
            from matplotlib.colors import TwoSlopeNorm
            v = np.clip(val[ok], 0, 3)
            sc = ax.scatter(snap[ok], row[ok], s=size[ok], c=v, cmap="RdBu", norm=TwoSlopeNorm(1.0, 0.0, 3.0),
                            edgecolor="k", lw=0.3, zorder=3)
            fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01, label=label)
        else:
            sc = ax.scatter(snap[ok], row[ok], s=size[ok], c=val[ok], cmap="viridis", edgecolor="k", lw=0.3, zorder=3)
            fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01, label=label)
        ax.set_yticks([0])
        ax.set_yticklabels(["main"])
        ax.set_ylim(row.min() - 1, row.max() + 1)
        ax.set_title(label, fontsize=8, loc="left")
        ax.grid(alpha=0.2, axis="x")
    axes[-1].set_xlabel("cosmic time [Gyr]" if use_time else "snapshot")
    if not use_time:
        from matplotlib.ticker import MaxNLocator
        axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    zs = e.get("tree_redshift")
    if zs is not None and np.isfinite(zs).any():
        u, k = np.unique(snap, return_index=True)
        pick = np.unique(np.round(np.linspace(0, len(u) - 1, min(len(u), 8))).astype(int))
        top = axes[0].secondary_xaxis("top")
        top.set_xticks(u[pick])
        top.set_xticklabels([f"{zs[k[i]]:.2g}" for i in pick], fontsize=7)
        top.set_xlabel("redshift", fontsize=8)
    ratio = attrs.get("tree_min_ratio", None) if attrs else None
    cut = f" (branches peaking above {float(ratio):g} of its mass)" if ratio is not None else ""
    fig.suptitle(f"{sim}  subhalo {subfind0} (snap {snap0}) — merger tree{cut}: {len(snap)} progenitors, size ~ "
                 r"$\sqrt{M}$, black: main branch", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = outdir / f"subhalo{subfind0}_tree{tag}.png"
    save_figure(fig, path, dpi=config.TRACK_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def animation(t, sim, subfind0, snap0, outdir: Path, tag="", attrs=None, fmt="gif", fps=8, inbetween=6):
    """The three projections through the branch, early to late, cross-faded over 'inbetween' frames between
    snapshots (the ellipsoids and axes of the nearer snapshot). GIF by Pillow; MP4 where ffmpeg is installed."""
    from matplotlib import animation as anim
    e = t.get("_evo", {})
    if "image" not in e:
        return None
    attrs = attrs or {}
    have = _imaged(e)
    if len(have) < 2:
        return None
    hubble = float(attrs.get("hubble", 1.0))
    vmax = max(float(np.log10(1.0 + e["image"][i]).max()) for i in have) or 1.0
    steps = [(a, b, w) for a, b in zip(have, have[1:]) for w in np.linspace(0, 1, inbetween + 1)[:-1]]
    steps += [(have[-1], have[-1], 0.0)] * (inbetween + 1)        # hold the last snapshot
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    handles = _legend_handles(e)

    def draw(j):
        a, b, w = steps[j]
        near = a if w < 0.5 else b
        for pl, ax in enumerate(axes):
            ax.clear()
            mix = None
            if a != b:      # cross-fade at the nearer snapshot's scale: both images share pixels in the frame
                mix = (1 - w) * e["image"][a, pl] + w * e["image"][b, pl]
            _panel(ax, e, near, pl, attrs, hubble, vmax, image=mix)
        z = t["redshift"][near]
        fig.suptitle(f"{sim} subhalo {subfind0}: " + (f"z = {z:.2f}" if np.isfinite(z) else "")
                     + f" (snap {t['snap'][near]}), M = {t['mass_msun'][near]:.2g} M$_\\odot$", fontsize=9)
        return axes

    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6, frameon=False)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.2, top=0.86, wspace=0.3)
    ani = anim.FuncAnimation(fig, draw, frames=len(steps), blit=False)
    if fmt == "mp4" and anim.writers.is_available("ffmpeg"):
        path = outdir / f"subhalo{subfind0}_evolution{tag}.mp4"
        writer = anim.FFMpegWriter(fps=fps)
    else:
        path = outdir / f"subhalo{subfind0}_evolution{tag}.gif"
        writer = anim.PillowWriter(fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    ani.save(path, writer=writer, dpi=110)
    plt.close(fig)
    return path
