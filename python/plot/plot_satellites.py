"""The satellites of the halos of one output, from the merger trees: each satellite's orbit about its host (distance in
units of R200, radial velocity in units of V200) gives its first infall, pericentres and apocentres, its class today
(infalling, first approach, orbiting, backsplash), its mass loss since the peak and whether it was pre-processed in
another group; the satellites that merged into the hosts give measured merging times against Boylan-Kolchin, Ma &
Quataert (2008). Figures: the phase-space diagram (classes, and the median time since infall per cell as Oman et al.
2013 draw it), the census per host-mass bin, the fractions that have been inside and passed a pericentre against
r / R200 today, the mass loss against the time since infall, the pericentres and the first apocentres (Diemer 2017's
splashback radius from apocentres), the merging times, the infall directions against the tidal axes at the host, and
example orbits. 'lamina satellites' measures everything; this script draws its table and keeps it beside the
figures."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dtfelib import config, lamina
from dtfelib import figures as style
from dtfelib.cli import make_parser, add_snaps_arg, add_out_arg, add_list_arg, use_data_root
from dtfelib.figures import save_figure

OUTPUT_DIR = Path(config.figures_path("satellites"))

# lamina satellites' defaults (the GUI's figure set repeats them; only a changed value is passed on)
DEFAULTS = dict(radius="m200m", host_min_particles=1000, min_particles=100, select="peak", x_max=3.0, merged=True,
                web="auto", web_smooth_mpc=3.0, x_edges=(0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3),
                t_edges=(0, 1, 2, 3, 4, 6, 8, 10, 14), mu_edges=(0.003, 0.01, 0.03, 0.1, 0.3, 1), splash_mu_max=0.03,
                n_examples=8, n_boot=200, seed=0, min_count=10)
CLASS_COLORS = ("tab:gray", "tab:orange", "tab:blue", "tab:red")


def lamina_args(args) -> list:
    """The satellites options of the parsed arguments: each one only when it is not lamina's default."""
    a = []
    for k, d in DEFAULTS.items():
        v = getattr(args, k)
        flag = "--" + k.replace("_", "-")
        if k == "merged":
            if not v:
                a.append("--no-merged")
        elif isinstance(d, tuple):
            v = tuple(map(float, v))
            if v != tuple(map(float, d)):
                a += [flag, *map(repr, v)]
        elif isinstance(d, float):
            if abs(float(v) - d) > 1e-6 * max(1.0, abs(d)):
                a += [flag, repr(float(v))]
        elif v != d:
            a += [flag, str(v)]
    if args.mass_edges:
        a += ["--mass-edges", *map(repr, map(float, args.mass_edges))]
    return [str(x) for x in a]


# ---------------------------------------------------------------------------------------------------------- labels

def _mass(m: float) -> str:
    e = int(np.floor(np.log10(m)))
    c = round(m / 10 ** e, 6)
    if c >= 10:
        c, e = c / 10, e + 1
    return f"10^{{{e}}}" if abs(c - 1) < 1e-6 else f"{c:.2g}\\times10^{{{e}}}"


def mass_labels(t) -> list:
    e = np.asarray(t["mass_edges"], float)
    out = [f"${_mass(lo)}$–${_mass(hi)}\\,M_\\odot$" for lo, hi in zip(e[:-1], e[1:])]
    return out + [f"$\\geq{_mass(e[-1])}\\,M_\\odot$", "all hosts"]


def _names(t, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in t[key]]


def _colors(n):
    return plt.cm.viridis(np.linspace(0.1, 0.85, max(n - 1, 1))).tolist()[:n - 1] + ["black"]


def _stat(t, name):
    """The (rows, values, 3) block of one statistic: value, 16% and 84%."""
    names = _names(t, "stat_names")
    off = np.asarray(t["stat_offsets"], int)
    j = names.index(name)
    return np.asarray(t["stat"], float)[:, off[j]:off[j + 1]]


def _rows(t):
    """The host-mass rows with satellites, their labels and colours."""
    ml = mass_labels(t)
    colors = _colors(len(ml))
    n = np.asarray(t["count_satellites"])
    return [r for r in range(len(ml)) if n[r] > 0], ml, colors


def _band(ax, x, s, color, label, lw=1.3, marker="o"):
    """A statistic's values with their bootstrap band, only where finite."""
    v = s[:, 0]
    f = np.isfinite(v)
    if not f.any():
        return False
    ax.plot(x[f], v[f], marker=marker, ms=3.5, lw=lw, color=color, label=label)
    fb = f & np.isfinite(s[:, 1]) & np.isfinite(s[:, 2])
    if fb.any():
        ax.fill_between(x[fb], s[fb, 1], s[fb, 2], color=color, alpha=0.15, lw=0)
    return True


def _empty(ax, what="satellites"):
    ax.text(0.5, 0.5, f"too few {what} for statistics", transform=ax.transAxes, ha="center", va="center",
            color="gray", fontsize=9)


def _centres(e):
    e = np.asarray(e, float)
    return 0.5 * (e[1:] + e[:-1])


def _class_names(t):
    return _names(t, "class_names")


def _r200(t):
    return "R_{200m}" if t["@radius"] == "m200m" else "R_{200c}"


def _legend(ax, **kw):
    """A legend only where something carries a label."""
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kw)


def _finish(fig, title, path):
    style.set_suptitle(fig, title)
    fig.tight_layout()
    save_figure(fig, path, bbox_inches="tight")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------------------------------------- figures

def plot_phase_space(t, title, path):
    """r / R200 against v_r / V200 today: every satellite coloured by class, and the median time since infall per cell
    (Oman, Hudson & Behroozi 2013's diagram)."""
    x, vr, cls = np.asarray(t["sat_x"], float), np.asarray(t["sat_vr"], float), np.asarray(t["sat_class"], int)
    f = np.isfinite(x) & np.isfinite(vr)
    if not f.any():
        return False
    names = _class_names(t)
    R = _r200(t)
    xm, vm = float(t["@ps_x_max"]), float(t["@ps_vr_max"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for c in range(len(names)):
        m = f & (cls == c)
        if m.any():
            a1.scatter(x[m], vr[m], s=6, alpha=0.6, color=CLASS_COLORS[c], label=f"{names[c]} ({int(m.sum())})", lw=0)
    for ax in (a1, a2):
        ax.axvline(1.0, color="k", lw=0.7, ls=":")
        ax.axhline(0.0, color="k", lw=0.5)
        ax.set_xlim(0, xm)
        ax.set_ylim(-vm, vm)
        ax.set_xlabel(f"$r / {R}$")
        ax.set_ylabel(r"$v_r / V_{200}$")
    _legend(a1, fontsize=7, loc="upper right", markerscale=2)
    a1.set_title("satellites today by class", fontsize=9)
    img = np.asarray(t["ps_t_since_infall"], float)[-1]
    if np.isfinite(img).any():
        im = a2.imshow(img.T, origin="lower", extent=(0, xm, -vm, vm), aspect="auto", cmap="magma_r")
        fig.colorbar(im, ax=a2, label="median time since infall (Gyr)")
    a2.set_title("time since infall per cell (Oman et al. 2013), all hosts", fontsize=9)
    return _finish(fig, title, path)


def plot_census(t, title, path):
    """The classes per host-mass bin, the pre-processed fraction, the time since infall per class."""
    rows, ml, colors = _rows(t)
    if not rows:
        return False
    names = _class_names(t)
    cc = np.asarray(t["count_class"], float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    xs = np.arange(len(rows), dtype=float)
    bottom = np.zeros(len(rows))
    for c in range(len(names)):
        frac = np.array([cc[r, c] / max(cc[r].sum(), 1) for r in rows])
        a1.bar(xs, frac, bottom=bottom, color=CLASS_COLORS[c], label=names[c], width=0.7)
        bottom += frac
    pre = _stat(t, "preprocessed")[:, 0]
    first = True
    for i, r in enumerate(rows):
        if np.isfinite(pre[r, 0]):
            a1.plot(xs[i], pre[r, 0], "kD", ms=5, label="pre-processed (of those that fell in)" if first else None)
            first = False
            if np.isfinite(pre[r, 1]):
                a1.plot([xs[i], xs[i]], pre[r, 1:], "k-", lw=1)
    a1.set_xticks(xs)
    a1.set_xticklabels([f"{ml[r]}\n({int(t['count_satellites'][r])} sats, {int(t['count_hosts'][r])} hosts)"
                        for r in rows], fontsize=7)
    a1.set_ylabel("fraction of the satellites")
    a1.set_ylim(0, 1.05)
    _legend(a1, fontsize=7, loc="upper left", framealpha=0.7)
    ts = _stat(t, "t_since_infall")
    for j, c in enumerate((1, 2, 3)):
        v = np.array([ts[r, j] for r in rows])
        err = np.abs(np.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]]))
        err = np.where(np.isfinite(err), err, 0.0)
        a2.errorbar(xs + (j - 1) * 0.15, v[:, 0], yerr=err, fmt="o", ms=5, capsize=2, color=CLASS_COLORS[c],
                    label=names[c])
    a2.set_xticks(xs)
    a2.set_xticklabels([ml[r].replace("–", "–\n") for r in rows], fontsize=7)
    a2.set_ylabel("median time since infall (Gyr)")
    _legend(a2, fontsize=7)
    a2.grid(alpha=0.3)
    return _finish(fig, title, path)


def plot_fractions(t, title, path):
    """Against r / R200 today: the fraction that has been inside R200 (beyond R200: the backsplash fraction) and the
    fraction that has passed a pericentre, per host-mass bin with bootstrap bands over hosts."""
    rows, ml, colors = _rows(t)
    xc = _centres(t["x_edges"])
    ever, peri = _stat(t, "ever_inside"), _stat(t, "peri_passed")
    if not any(np.isfinite(ever[r, :, 0]).any() for r in rows):
        return False
    R = _r200(t)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for r in rows:
        lw = 2.0 if r == len(ml) - 1 else 1.2
        _band(a1, xc, ever[r], colors[r], ml[r], lw)
        _band(a2, xc, peri[r], colors[r], ml[r], lw)
    for ax, lab in ((a1, "fraction ever inside $R_{200}$ (beyond: backsplash)"),
                    (a2, "fraction past a pericentre")):
        ax.axvline(1.0, color="k", lw=0.7, ls=":")
        ax.set_xlabel(f"$r / {R}$ today")
        ax.set_ylabel(lab)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    _legend(a1, fontsize=7)
    return _finish(fig, title, path)


def plot_mass_loss(t, title, path):
    """Median M / M_peak and Vmax / Vmax_peak against the time since infall, per host-mass bin."""
    rows, ml, colors = _rows(t)
    tc = _centres(t["t_edges"])
    mr, vr = _stat(t, "mass_ratio"), _stat(t, "vmax_ratio")
    if not any(np.isfinite(mr[r, :, 0]).any() for r in rows):
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for r in rows:
        lw = 2.0 if r == len(ml) - 1 else 1.2
        _band(a1, tc, mr[r], colors[r], ml[r], lw)
        _band(a2, tc, vr[r], colors[r], ml[r], lw)
    a1.set_ylabel(r"median $M_{\rm sub} / M_{\rm peak}$")
    a2.set_ylabel(r"median $V_{\rm max} / V_{\rm max,peak}$")
    for ax in (a1, a2):
        ax.set_xlabel("time since infall (Gyr)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
    _legend(a1, fontsize=7)
    return _finish(fig, title, path)


def plot_orbits(t, title, path):
    """The first pericentres in units of R200 at that time, the number of pericentres, and the first apocentres'
    percentiles (Diemer 2017: R_sp from the 75th/87th percentile of the first apocentres) per host-mass bin."""
    rows, ml, colors = _rows(t)
    if not rows:
        return False
    R = _r200(t)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4))
    pe = np.asarray(t["peri_edges"], float)
    xp = _stat(t, "x_peri1")
    for r in rows:
        h = np.asarray(t["hist_x_peri1"][r], float)
        if np.isfinite(h).any() and h.sum() > 0:
            a1.stairs(h, pe, color=colors[r], lw=1.8 if r == len(ml) - 1 else 1.1,
                      label=f"{ml[r]}: median {xp[r, 0, 0]:.2f}" if np.isfinite(xp[r, 0, 0]) else ml[r])
    a1.set_xlabel(f"first pericentre $r / {R}$")
    a1.set_ylabel("satellites (density)")
    _legend(a1, fontsize=7)
    a1.grid(alpha=0.3)
    npc = np.asarray(t["count_n_peri"], float)
    k = np.arange(npc.shape[1])
    w = 0.8 / max(len(rows), 1)
    for i, r in enumerate(rows):
        a2.bar(k + (i - (len(rows) - 1) / 2) * w, npc[r] / max(npc[r].sum(), 1), width=w, color=colors[r], label=ml[r])
    a2.set_xticks(k)
    a2.set_xticklabels([str(i) for i in k[:-1]] + [f"{k[-1]}+"])
    a2.set_xlabel("pericentres passed")
    a2.set_ylabel("fraction of the satellites")
    _legend(a2, fontsize=7)
    apo = _stat(t, "x_apo1_pct")
    pct = np.asarray(t["apo_percentiles"], float)
    xs = np.arange(len(rows), dtype=float)
    for j, (p, mk) in enumerate(zip(pct, ("o", "s", "^"))):
        v = np.array([apo[r, j] for r in rows])
        err = np.abs(np.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]]))
        err = np.where(np.isfinite(err), err, 0.0)
        a3.errorbar(xs + (j - 1) * 0.12, v[:, 0], yerr=err, fmt=mk, ms=5, capsize=2, color=f"C{j}",
                    label=f"{p:g}th percentile")
    if not np.isfinite(np.array([apo[r, :, 0] for r in rows])).any():
        _empty(a3, "apocentres")
    a3.axhline(1.0, color="k", lw=0.7, ls=":")
    a3.set_xticks(xs)
    a3.set_xticklabels([ml[r].replace("–", "–\n") for r in rows], fontsize=7)
    a3.set_ylabel(f"first apocentre $r / {R}$ (infall mass ratio < {float(t['@splash_mu_max']):g})")
    _legend(a3, fontsize=7, title="Diemer 2017: $R_{sp}$ from apocentres", title_fontsize=7)
    a3.grid(alpha=0.3)
    return _finish(fig, title, path)


def plot_merging(t, title, path):
    """Merging against Boylan-Kolchin et al. (2008): the fraction merged by now and the fraction their formula has
    merged by now per infall mass ratio (all satellites that fell in, censoring-free), the measured over predicted
    merging time of those that merged, and each merger's measured against predicted time."""
    rows, ml, colors = _rows(t)
    if not rows or len(t["mrg_host"]) == 0:
        return False
    me = np.asarray(t["mu_edges"], float)
    mc = np.sqrt(me[1:] * me[:-1])
    fm, fp, lt = _stat(t, "merged"), _stat(t, "merged_predicted"), _stat(t, "log_tau_ratio")
    last = len(ml) - 1
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4))
    drawn = _band(a1, mc, fm[last], "black", "merged by now (measured)")
    drawn = _band(a1, mc, fp[last], "tab:red", "merged by now (BK08)", marker="s") or drawn
    a1.set_xscale("log")
    a1.set_xlabel(r"infall mass ratio $M_{\rm sat} / M_{\rm host}$")
    a1.set_ylabel("fraction of the satellites that fell in")
    a1.set_ylim(-0.02, 1.02)
    _legend(a1, fontsize=7)
    a1.grid(alpha=0.3)
    if not any([_band(a2, mc, lt[r], colors[r], ml[r], 2.0 if r == last else 1.2) for r in rows]):
        _empty(a2, "mergers")
    a2.axhline(0.0, color="k", lw=0.7, ls=":")
    a2.set_xscale("log")
    a2.set_xlabel(r"infall mass ratio $M_{\rm sat} / M_{\rm host}$")
    a2.set_ylabel(r"median $\log_{10}(\tau_{\rm measured} / \tau_{\rm BK08})$")
    _legend(a2, fontsize=7)
    a2.grid(alpha=0.3)
    tm, tb, mu = (np.asarray(t[k], float) for k in ("mrg_tau_merge_gyr", "mrg_tau_bk08_gyr", "mrg_mu_infall"))
    f = np.isfinite(tm) & np.isfinite(tb) & (tm > 0) & (tb > 0)
    if f.any():
        sc = a3.scatter(tb[f], tm[f], c=np.log10(mu[f]), s=10, cmap="viridis", lw=0)
        fig.colorbar(sc, ax=a3, label=r"$\log_{10}$ infall mass ratio")
        lo, hi = min(tb[f].min(), tm[f].min()), max(tb[f].max(), tm[f].max())
        a3.plot([lo, hi], [lo, hi], "k:", lw=0.8, label="1 : 1")
        a3.set_xscale("log")
        a3.set_yscale("log")
        _legend(a3, fontsize=7)
    a3.set_xlabel(r"$\tau_{\rm BK08}$ (Gyr)")
    a3.set_ylabel("measured infall to merger (Gyr)")
    a3.grid(alpha=0.3, which="both")
    return drawn and _finish(fig, title, path)


def plot_infall(t, title, path):
    """The infall directions against the tidal axes at the host (Libeskind et al. 2014: along e_3, the slowest
    collapse, a filament's axis): |cos| with e_1 and e_3 against isotropy."""
    if t["@web"] != "tidal":
        return False
    rows, ml, colors = _rows(t)
    ce = np.asarray(t["cos_edges"], float)
    h = np.asarray(t["hist_cos_infall"], float)
    cs = _stat(t, "cos_infall")
    last = len(ml) - 1
    if not np.isfinite(h[last]).any():
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for p, (ax, lab) in enumerate(zip(axes, (r"$e_1$ (fastest collapse)", r"$e_3$ (slowest collapse)"))):
        for r in rows:
            if np.isfinite(h[r, p]).any():
                med = cs[r, p, 0]
                ax.stairs(h[r, p], ce, color=colors[r], lw=2.0 if r == last else 1.1,
                          label=f"{ml[r]}: median {med:.2f}" if np.isfinite(med) else ml[r])
        ax.axhline(1.0, color="gray", lw=0.8, ls=":", label="isotropic (median 0.5)")
        ax.set_xlabel(f"|cos| infall direction, {lab}")
        ax.set_ylabel("satellites (density)")
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3)
        _legend(ax, fontsize=7)
    return _finish(fig, title, path)


def plot_examples(t, title, path):
    """Example orbits: r / R200 against time for the heaviest satellites of the most massive host."""
    ex = np.asarray(t["example_x"], float)
    if ex.size == 0 or not np.isfinite(ex).any():
        return False
    tt = np.asarray(t["snap_t_gyr"], float)
    names = _class_names(t)
    sats = np.asarray(t["example_sat"], int)
    host = int(t["@example_host"])
    R = _r200(t)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for e, i in enumerate(sats):
        c = int(t["sat_class"][i])
        mu = t["sat_mu_infall"][i]
        lab = f"{names[c]}" + (f", infall ratio {mu:.3f}" if np.isfinite(mu) else "")
        ax.plot(tt, ex[e], lw=1.3, color=plt.cm.tab10(e % 10), label=lab)
    ax.axhline(1.0, color="k", lw=0.7, ls=":")
    ax.set_xlabel("cosmic time (Gyr)")
    ax.set_ylabel(f"$r / {R}$")
    ax.set_ylim(0, max(3.0, float(np.nanmax(ex)) * 1.05))
    ax.set_title(f"host {int(t['host_subfind'][host])}: $M_{{200}}$ = {t['host_mass_msun'][host]:.2e} Msun", fontsize=9)
    _legend(ax, fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    return _finish(fig, title, path)


def summary(t) -> str:
    cc = np.asarray(t["count_class"])[-1]
    names = _class_names(t)
    pre = _stat(t, "preprocessed")[-1, 0, 0]
    apo = _stat(t, "x_apo1_pct")[-1, :, 0]
    return (f"{int(t['count_satellites'][-1])} satellites of {int(t['count_hosts'][-1])} hosts: "
            + ", ".join(f"{int(n)} {names[c]}" for c, n in enumerate(cc))
            + f"; first apocentres 50/75/87% {apo[0]:.2f}/{apo[1]:.2f}/{apo[2]:.2f} R200; "
            f"pre-processed {pre:.2f}; {int(t['count_merged'][-1])} merged")


def draw(t, base, title) -> list:
    """The figures of one table at '<base>_<suffix>.png'; the suffixes drawn."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    return [suffix for suffix, fn in (("phase_space", plot_phase_space), ("census", plot_census),
                                      ("fractions", plot_fractions), ("mass_loss", plot_mass_loss),
                                      ("orbits", plot_orbits), ("merging", plot_merging), ("infall", plot_infall),
                                      ("examples", plot_examples))
            if fn(t, title, Path(f"{base}_{suffix}.png"))]


# ---------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = make_parser("The satellites' orbits from the merger trees: infall, pericentres, backsplash, mass loss, "
                         "pre-processing and merging times (lamina satellites).")
    add_snaps_arg(parser, help="snapshots (default: --snap)")
    g = parser.add_argument_group("hosts and satellites")
    g.add_argument("--radius", choices=("m200m", "m200c"), default=DEFAULTS["radius"])
    g.add_argument("--host-min-particles", type=int, default=DEFAULTS["host_min_particles"])
    g.add_argument("--min-particles", type=int, default=DEFAULTS["min_particles"])
    g.add_argument("--select", choices=("peak", "now"), default=DEFAULTS["select"])
    g.add_argument("--x-max", type=float, default=DEFAULTS["x_max"])
    g.add_argument("--no-merged", dest="merged", action="store_false")
    add_list_arg(g, "--mass-edges", kind=float, default=None, metavar="MSUN")
    g = parser.add_argument_group("web")
    g.add_argument("--web", choices=("auto", "tidal", "none"), default=DEFAULTS["web"])
    g.add_argument("--web-smooth-mpc", type=float, default=DEFAULTS["web_smooth_mpc"])
    g = parser.add_argument_group("statistics")
    add_list_arg(g, "--x-edges", kind=float, default=list(DEFAULTS["x_edges"]), metavar="X")
    add_list_arg(g, "--t-edges", kind=float, default=list(DEFAULTS["t_edges"]), metavar="GYR")
    add_list_arg(g, "--mu-edges", kind=float, default=list(DEFAULTS["mu_edges"]), metavar="MU")
    g.add_argument("--splash-mu-max", type=float, default=DEFAULTS["splash_mu_max"])
    g.add_argument("--n-examples", type=int, default=DEFAULTS["n_examples"])
    g.add_argument("--n-boot", type=int, default=DEFAULTS["n_boot"])
    g.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    g.add_argument("--min-count", type=int, default=DEFAULTS["min_count"])
    add_out_arg(parser, f"{OUTPUT_DIR}/<sim>")
    args = parser.parse_args(argv)
    style.apply()
    use_data_root(args.data_root)
    lamina.binary()
    snaps = args.snaps if args.snaps else [args.snap]
    out_dir = Path(args.out).expanduser() if args.out else OUTPUT_DIR / args.sim
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = lamina_args(args)
    failed, written = [], []
    for snap in snaps:
        work = out_dir / f".satellites_{snap:03d}.h5"
        print(f"  snapshot {snap:03d}:")
        try:
            lamina.run("satellites", *lamina.output_args(args.sim, snap, "auto", None), "-o", work, *opts)
            t = lamina.read_table(work)
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(f"  snapshot {snap:03d}: {e}")
            work.unlink(missing_ok=True)
            failed.append(snap)
            continue
        z = float(t["@redshift"])
        base = out_dir / f"satellites_{t['@radius']}_z{z:.2f}"
        work.replace(f"{base}.h5")
        title = f"{args.sim}  z = {z:.2f}  ({int(t['@n_satellites'])} satellites of {int(t['@n_hosts'])} hosts)"
        drawn = draw(t, base, title)
        print(f"    {summary(t)}")
        print(f"    -> {base}.h5 and {', '.join(drawn) or 'no'} figures")
        written.append(base)
    print(f"\n{len(written)} snapshot(s) under {out_dir}" + (f"; failed: {failed}" if failed else ""))
    raise SystemExit(1 if failed or not written else 0)


if __name__ == "__main__":
    main()
