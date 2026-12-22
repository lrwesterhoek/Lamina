"""The evolution figures of 'lamina halos' (drawn by plot_halo_tracking.py; this file only draws, lamina computes):

  * subhalo<ID>_filmstrip_<major_intermediate|major_minor|intermediate_minor>.png: the halo's particles (its FoF group's
    for a central) at up to eight snapshots of the branch, early to late, in one projection of a frame fixed at the
    latest shape's axes, with the shadows of the iterative ellipsoids within each --shape-radii fraction of R200c (and
    within R200c);
  * subhalo<ID>_deformation_path.png: the path of the shape in the b/a - c/a plane; _directions.png: the major and minor
    axes, the spin and the tidal axes on a sphere in that frame; with --shape-radii also _b_over_a_time, _c_over_a_time,
    _b_over_a_radius, _c_over_a_radius (the shape at each radius against time, and against radius at every snapshot) and
    _twist (the major axis from inside out);
  * subhalo<ID>_tree_<density|web|void|mass>.png: the whole merger tree above the mass cut, one row per branch, the nodes
    sized by mass and coloured by the environment at them (smoothed density, web class, nearest void in its radius);
  * subhalo<ID>_evolution.gif (or .mp4 where ffmpeg is installed): the three projections as an animation, cross-faded
    between snapshots, with the tidal axes e_1 (fastest collapse) and e_3 (slowest: the filament axis) and the spin."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from dtfelib import config
from dtfelib import figures as style

# the table's per-halo evolution arrays (those it has)
EVO_KEYS = ("frame", "frame_dirs", "sr_b_over_a", "sr_c_over_a", "sr_major_ckpc", "sr_axes", "sr_n_used",
            "sr_converged", "sr_major_cos", "r_conv_ckpc", "image", "image_n", "image_half_ckpc_h", "sr_shadow_ckpc_h",
            "it_shadow_ckpc_h", "tree_snap", "tree_redshift", "tree_time_gyr", "tree_desc", "tree_subfind", "tree_row", "tree_mass_msun",
            "tree_main", "tree_pos_ckpc_h", "tree_env_smooth", "tree_web_class", "tree_void_x")
PLANES = ((0, 1), (0, 2), (1, 2))
AXIS_NAMES = ("major", "intermediate", "minor")
WEB_NAMES = ("void", "sheet", "filament", "knot")
DIR_COLORS = {3: "#ff5a5a", 4: "#5ab4ff"}       # on the particles: tidal e_1 and e_3
DIR_NAMES = ("long axis", "short axis", "spin", "axis of fastest collapse", "filament axis")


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


def _shape_at_r200(t):
    """(b/a, c/a) the figures follow: the iterative shape within R200c where measured, else the mass tensor's."""
    ex = t.get("_extras", {})
    if "it_b_over_a" in ex and np.isfinite(ex["it_b_over_a"]).any():
        return ex["it_b_over_a"], ex["it_c_over_a"]
    return np.asarray(t["b_over_a"], float), np.asarray(t["c_over_a"], float)


def _merger_at(t, i):
    """The largest merger ratio recorded at snapshot index i, NaN without one."""
    ms, mr = t.get("_merger_snap", t.get("merger_snap")), t.get("merger_ratio")
    if ms is None or not len(ms):
        return np.nan
    hit = np.asarray(mr, float)[np.asarray(ms) == t["snap"][i]]
    return float(hit.max()) if hit.size else np.nan


def _panel(ax, e, i, pl, attrs, hubble, vmax, image=None, directions=False):
    """One projection of snapshot index i: the image and the ellipsoids' shadows, with 'directions' also the tidal axes
    and the spin. Returns the image."""
    extent = float(attrs.get("image_extent", 1.5))
    half = float(e["image_half_ckpc_h"][i])
    unit = half / extent if attrs.get("image_scale", "r200c") == "r200c" else hubble
    L = half / unit
    img = e["image"][i, pl] if image is None else image
    shown = ax.imshow(np.log10(1.0 + img), origin="lower", extent=(-L, L, -L, L), cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
    a_, b_ = PLANES[pl]
    shadows = [(s, "-") for s in e["sr_shadow_ckpc_h"][i]] if "sr_shadow_ckpc_h" in e else []
    if "it_shadow_ckpc_h" in e:
        shadows.append((e["it_shadow_ckpc_h"][i], "--"))
    for sh, ls in shadows:
        a, b, ang = sh[pl]
        if np.isfinite(a) and a > 0:
            ax.add_patch(Ellipse((0, 0), 2 * a / unit, 2 * b / unit, angle=np.degrees(ang), fill=False, color="white", lw=0.8, ls=ls))
    d = e.get("frame_dirs") if directions else None
    if d is not None:
        for k, col in DIR_COLORS.items():
            v = d[i, k]
            if np.all(np.isfinite(v)):
                ax.plot([-0.85 * L * v[a_], 0.85 * L * v[a_]], [-0.85 * L * v[b_], 0.85 * L * v[b_]], color=col, lw=1.4)
        v = d[i, 2]
        if np.all(np.isfinite(v)):
            ax.annotate("", xy=(0.7 * L * v[a_], 0.7 * L * v[b_]), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2))
    ax.set(xlim=(-L, L), ylim=(-L, L), aspect="equal")
    return shown


def _imaged(e, most=None):
    """Snapshot indices with an image, early to late, at most 'most' spread over the branch."""
    have = np.flatnonzero(np.asarray(e["image_n"]) > 0)[::-1]
    if most and len(have) > most:
        have = have[np.unique(np.round(np.linspace(0, len(have) - 1, most)).astype(int))]
    return have


def _axis_label(k, attrs):
    unit = "$R_\\mathrm{200c}$" if attrs.get("image_scale", "r200c") == "r200c" else "kpc"
    return f"{AXIS_NAMES[k]} axis [{unit}]"


def filmstrip(t, sim, subfind0, outdir: Path, tag="", attrs=None, most=8) -> list:
    """One figure per projection: the snapshots in rows of four, on one colour scale."""
    e, attrs = t.get("_evo", {}), attrs or {}
    have = _imaged(e, most) if "image" in e else []
    if not len(have):
        return []
    hubble = float(attrs.get("hubble", 1.0))
    vmax = max(float(np.log10(1.0 + e["image"][i]).max()) for i in have) or 1.0
    ncol, written = min(4, len(have)), []
    nrow = (len(have) + ncol - 1) // ncol
    for pl, (a, b) in enumerate(PLANES):
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol + 1.2, 2.75 * nrow + 0.5), sharex=attrs.get("image_scale", "r200c") == "r200c",
                                 sharey=attrs.get("image_scale", "r200c") == "r200c", squeeze=False, layout="constrained")
        for ax in axes.flat[len(have):]:
            ax.remove()
        for ax, i in zip(axes.flat, have):
            shown = _panel(ax, e, i, pl, attrs, hubble, vmax)
            z = t["redshift"][i]
            ax.set_title(style.at_redshift(z) if np.isfinite(z) else f"snapshot {t['snap'][i]}", fontsize=10)
        fig.supxlabel(_axis_label(a, attrs), fontsize=10)
        fig.supylabel(_axis_label(b, attrs), fontsize=10)
        fig.colorbar(shown, ax=list(axes.flat[:len(have)]), label="log₁₀ (1 + particles per pixel)", aspect=30 if nrow > 1 else 20)
        if config.SHOW_TITLES:
            fig.suptitle(f"subhalo {subfind0} · {sim}", fontsize="medium")
        written.append(style.part(outdir / f"subhalo{subfind0}_filmstrip{tag}.png", f"{AXIS_NAMES[a]}_{AXIS_NAMES[b]}"))
        style.save_figure(fig, written[-1])
    return written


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


def deformation(t, sim, subfind0, outdir: Path, tag="", attrs=None) -> list:
    e, attrs = t.get("_evo", {}), attrs or {}
    if "frame_dirs" not in e:
        return []
    written = []

    def done(fig, ax, name, heading):
        style.title(ax, heading, f"subhalo {subfind0}", sim)
        written.append(style.part(outdir / f"subhalo{subfind0}_deformation{tag}.png", name))
        style.save_figure(fig, written[-1])

    z = np.asarray(t["redshift"], float)
    use_z = np.isfinite(z).any()
    when = z if use_z else np.asarray(t["snap"], float)
    norm = plt.Normalize(np.nanmin(when), np.nanmax(when))
    cmap = plt.get_cmap("magma" if use_z else "magma_r")      # today dark, early times light
    clock = "redshift" if use_z else "snapshot"
    q, s = _shape_at_r200(t)
    mergers = np.array([np.isfinite(_merger_at(t, i)) for i in range(len(t["snap"]))])

    fig, ax = style.map_figure()
    ss = np.linspace(0, 1, 101)
    for T in (1 / 3, 2 / 3):
        ax.plot(np.sqrt(1 - T * (1 - ss ** 2)), ss, color=style.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.plot([0, 1], [0, 1], color=style.INK, lw=0.8)
    ok = np.isfinite(q) & np.isfinite(s)
    ax.plot(q[ok], s[ok], "-", color=style.MUTED, lw=1)
    dots = ax.scatter(q[ok], s[ok], c=when[ok], cmap=cmap, norm=norm, s=36, zorder=3, lw=0)
    if (mergers & ok).any():
        ax.scatter(q[mergers & ok], s[mergers & ok], marker="o", s=120, facecolor="none", edgecolor=style.INK, lw=1, zorder=4,
                   label="with a merger")
        ax.legend(loc="upper left")
    lo = max(0.0, 0.1 * np.floor(10 * min(np.min(q[ok], initial=0.5), np.min(s[ok], initial=0.5)) - 1))
    ax.text(0.98, lo + 0.02, "oblate", color=style.MUTED, ha="right", va="bottom")
    ax.text(lo + 0.07, lo + 0.02, "prolate", color=style.MUTED, va="bottom")
    ax.set(xlim=(lo, 1), ylim=(lo, 1), xlabel="b/a", ylabel="c/a", aspect="equal")
    fig.colorbar(dots, ax=ax, label=clock)
    done(fig, ax, "path", "shape through time")

    fig = plt.figure(figsize=style.MAP)
    ax = fig.add_subplot(projection="mollweide")
    for color, k in zip((*style.COLORS, style.INK), range(len(DIR_NAMES))):
        d = e["frame_dirs"][:, k]
        ok = np.isfinite(d[:, 0])
        if ok.any():                                           # small dots through time, a large one at the last snapshot
            lon, lat = _sphere_xy(d[ok])
            ax.scatter(lon, lat, s=14, lw=0, color=color, alpha=0.6)
            ax.scatter(lon[0], lat[0], s=80, lw=0, color=color, label=DIR_NAMES[k])
    ax.grid(color="#d9d9d9", lw=0.6)
    ax.set(xticklabels=[], yticklabels=[])
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    done(fig, ax, "directions", "directions through time")

    radii = e.get("shape_radii")
    if "sr_b_over_a" not in e or not np.isfinite(e["sr_b_over_a"]).any():
        return written
    resolved = _resolved(t, e, radii)                          # hollow markers: inside the convergence radius
    x, finish = style.times(t["redshift"], t["snap"])
    names = [f"{f:g} $R_\\mathrm{{200c}}$" for f in radii]

    def hollow(ax, at, y, bad, color):
        bad = bad & np.isfinite(y)
        ax.plot(np.asarray(at)[bad], y[bad], "o", mfc="white", mec=color, ms=4, zorder=4)

    for key, label in (("b_over_a", "b/a"), ("c_over_a", "c/a")):
        val = e[f"sr_{key}"]
        fig, ax = style.line_figure()
        for j, color in enumerate(style.shades(len(radii))):
            style.line(ax, x, val[:, j], color=color, label=names[j], ms=4)
            hollow(ax, x, val[:, j], ~resolved[:, j], color)
        finish(ax)
        ax.set(ylabel=f"axis ratio {label}", ylim=(0, 1.05))
        style.legend(ax, title="at")
        done(fig, ax, f"{key}_time", "shape at each radius")

        fig, ax = style.line_figure()
        for i in range(val.shape[0]):
            if np.isfinite(val[i]).any():
                color = cmap(norm(when[i])) if np.isfinite(when[i]) else style.MUTED
                style.line(ax, radii, val[i], color=color, lw=1.2, ms=4)
                hollow(ax, radii, val[i], ~resolved[i], color)
        ax.set_xscale("log")
        ax.set(xlabel="distance from the centre r/$R_\\mathrm{200c}$", ylabel=f"axis ratio {label}", ylim=(0, 1.05))
        style.log_ticks(ax.xaxis)
        fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, label=clock)
        done(fig, ax, f"{key}_radius", "shape against radius")

    outer = int(np.argmax(radii))
    if not np.isfinite(np.delete(e["sr_major_cos"], outer, axis=1)).any():      # no second radius with enough particles
        style.remove_figure(style.part(outdir / f"subhalo{subfind0}_deformation{tag}.png", "twist"))
        return written
    fig, ax = style.line_figure()
    for j, color in enumerate(style.shades(len(radii))):
        if j != outer:
            style.line(ax, x, np.degrees(np.arccos(np.clip(e["sr_major_cos"][:, j], 0, 1))), color=color, label=names[j], ms=4)
    finish(ax)
    ax.set(ylabel=f"angle to the long axis at {names[outer]} [°]", ylim=(0, 90))
    style.legend(ax, title="at")
    done(fig, ax, "twist", "twist of the long axis")
    return written


def tree_diagram(t, sim, subfind0, outdir: Path, tag="", attrs=None) -> list:
    """One figure per environment: time to the right, one row per branch, the main branch thick at the height 0."""
    e = t.get("_evo", {})
    if "tree_snap" not in e or not len(e["tree_snap"]):
        return []
    x, finish = style.times(e.get("tree_redshift", np.full(len(e["tree_snap"]), np.nan)), e["tree_snap"])
    row = e["tree_row"].astype(float)
    desc = e["tree_desc"].astype(int)
    mass = e["tree_mass_msun"].astype(float)
    main = e["tree_main"].astype(bool)
    views = []
    if "tree_env_smooth" in e and np.isfinite(e["tree_env_smooth"]).any():
        radii = e.get("env_smooth_mpc", np.arange(e["tree_env_smooth"].shape[1], dtype=float))
        j = int(np.argmax(radii))
        views.append(("density", e["tree_env_smooth"][:, j], f"{style.MAP_LABELS['density']}, smoothed over {radii[j]:g} Mpc", LogNorm(), "magma"))
    if "tree_web_class" in e and (e["tree_web_class"] >= 0).any():
        web = e["tree_web_class"].astype(float)
        views.append(("web", np.where(web >= 0, web, np.nan), "", BoundaryNorm(np.arange(-0.5, 4), 4), ListedColormap(style.shades(4))))
    if "tree_void_x" in e and np.isfinite(e["tree_void_x"]).any():
        views.append(("void", np.clip(e["tree_void_x"].astype(float), 0, 3), "distance to the nearest void / its radius", plt.Normalize(0, 3), "magma"))
    if not views:
        views.append(("mass", mass, "mass [$M_⊙$]", LogNorm(), "magma"))
    segments = [((x[q], row[q]), (x[desc[q]], row[desc[q]]), main[q] and main[desc[q]]) for q in range(len(x)) if desc[q] >= 0]
    size = 4 + 140 * np.sqrt(np.clip(mass / mass[0], 0, None))
    height = float(np.clip(2.5 + 0.12 * np.ptp(row), 5, 9))
    written = []
    for name, val, label, norm, cmap in views:
        fig, ax = plt.subplots(figsize=(9, height))
        ax.add_collection(LineCollection([s[:2] for s in segments if not s[2]], colors="#b5b5b5", lw=0.8, zorder=1))
        ax.add_collection(LineCollection([s[:2] for s in segments if s[2]], colors=style.INK, lw=1.8, zorder=1))
        ok = np.isfinite(val) & ((val > 0) | (name in ("web", "void")))
        ax.scatter(x[~ok], row[~ok], s=size[~ok], facecolor="white", edgecolor="#b5b5b5", lw=0.8, zorder=2)
        dots = ax.scatter(x[ok], row[ok], s=size[ok], c=val[ok], cmap=cmap, norm=norm, lw=0, zorder=3)
        bar = fig.colorbar(dots, ax=ax, label=label, pad=0.02, aspect=30)
        if name == "web":
            bar.set_ticks(range(4), labels=WEB_NAMES)
        finish(ax)
        ax.set(yticks=[], ylim=(row.min() - 1, row.max() + 1), ylabel="branches of the merger tree")
        style.title(ax, "merger tree", f"subhalo {subfind0}", sim)
        written.append(style.part(outdir / f"subhalo{subfind0}_tree{tag}.png", name))
        style.save_figure(fig, written[-1])
    return written


def animation(t, sim, subfind0, outdir: Path, tag="", attrs=None, fmt="gif", fps=8, inbetween=6) -> list:
    """The three projections through the branch, early to late, cross-faded over 'inbetween' frames between
    snapshots (the ellipsoids and axes of the nearer snapshot). GIF by Pillow; MP4 where ffmpeg is installed."""
    from matplotlib import animation as anim
    e, attrs = t.get("_evo", {}), attrs or {}
    have = _imaged(e) if "image" in e else []
    if len(have) < 2:
        return []
    hubble = float(attrs.get("hubble", 1.0))
    vmax = max(float(np.log10(1.0 + e["image"][i]).max()) for i in have) or 1.0
    steps = [(a, b, w) for a, b in zip(have, have[1:]) for w in np.linspace(0, 1, inbetween + 1)[:-1]]
    steps += [(have[-1], have[-1], 0.0)] * (inbetween + 1)        # hold the last snapshot
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    dirs = e.get("frame_dirs", np.full((1, 5, 3), np.nan))
    handles = [Line2D([], [], color=c, lw=1.4, label=DIR_NAMES[k]) for k, c in DIR_COLORS.items() if np.isfinite(dirs[:, k]).any()]
    if np.isfinite(dirs[:, 2]).any():
        handles.append(Line2D([], [], color="#b5b5b5", lw=1.2, marker=">", ms=5, label="spin"))

    def draw(j):
        a, b, w = steps[j]
        near = a if w < 0.5 else b
        for pl, ax in enumerate(axes):
            ax.clear()
            mix = None
            if a != b:      # cross-fade at the nearer snapshot's scale: both images share pixels in the frame
                mix = (1 - w) * e["image"][a, pl] + w * e["image"][b, pl]
            _panel(ax, e, near, pl, attrs, hubble, vmax, image=mix, directions=True)
            ax.set(xlabel=_axis_label(PLANES[pl][0], attrs), ylabel=_axis_label(PLANES[pl][1], attrs))
        z = t["redshift"][near]
        fig.suptitle(f"subhalo {subfind0} · {sim} · " + (style.at_redshift(z) if np.isfinite(z) else f"snapshot {t['snap'][near]}"),
                     fontsize="medium")
        return axes

    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=3)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.2, top=0.9, wspace=0.3)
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
    return [path]
