"""Render a STACK (python/tools/pointeval_stack.py, point or exact): one slice, the plane through the stack across the
slices, a thick-slab mean of a range of slices, or a movie that flies through every slice. Styled like the
'--sample-points' maps (dtfelib.pointeval: the same colour maps and ranges), at the stack's native resolution.

    python3 plot/plot_pointeval_stack.py STACK --slice 255                      # one slice, every stored field
    python3 plot/plot_pointeval_stack.py STACK --at 37.5 --fields density       # the slice nearest 37.5 along the axis
    python3 plot/plot_pointeval_stack.py STACK --cut v=0.5                      # the plane across the slices at half height
    python3 plot/plot_pointeval_stack.py STACK --project 240 272                # the mean of slices 240..271
    python3 plot/plot_pointeval_stack.py STACK --movie --fields density --every 2   # an mp4 (GIF without ffmpeg)

STACK is the stack folder (<snapdir>/pointeval_stack_<axis><nu>x<slices>, or exact_stack_...). Figures go to
STACK/figures unless -o.
"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import argparse
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dtfelib import pointeval as PE  # noqa: E402
from dtfelib.cli import new_parser  # noqa: E402
from dtfelib.pointstack import PointStack  # noqa: E402

MOVIE_SAMPLE = 16          # slices the movie's fixed colour range is taken from


def style(name: str):
    """(title, colormap, norm kind, colorbar label, lift) for a stack field, as dtfelib.pointeval draws it."""
    if name == "caustic":
        return "Fold caustics", "gray_r", "fold", "on a fold (both parities)", 0.0
    title, cmap, kind, label = PE.STYLES[name]
    lift = 0.0 if (name in PE.NULL_AT_BOTTOM or kind == "signed") else PE.CMAP_LIFT
    return title, cmap, kind, label, lift


def prepare(name: str, data: np.ndarray) -> np.ndarray:
    if name == "caustic":                          # the fold flag: both parity bits
        return ((data.astype(np.int32) & 3) == 3).astype(np.float32)
    return data.astype(np.float32)


def norm_for(name: str, sample: np.ndarray):
    title, cmap_name, kind, label, lift = style(name)
    if kind == "fold":
        import matplotlib.colors as colors
        cmap = plt.get_cmap(cmap_name)
        return cmap, colors.Normalize(vmin=0.0, vmax=1.0)
    return PE.norm_and_cmap(kind, cmap_name, sample, lift=lift)


def draw(data, extent, name, title, xlabel, ylabel, path, cmap=None, norm=None, dpi_px=None):
    """One map at native resolution (dpi so the data area gets one output pixel per sample)."""
    ttl, cmap_name, kind, cb_label, lift = style(name)
    if cmap is None:
        cmap, norm = norm_for(name, data)
    w_in = 8.0
    h_in = max(3.0, min(12.0, w_in * (extent[3] - extent[2]) / max(extent[1] - extent[0], 1e-9) + 1.0))
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    im = ax.imshow(data, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
    ax.set_title(title, fontsize=PE.TITLE_FONTSIZE)
    ax.set_xlabel(xlabel, fontsize=PE.LABEL_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=PE.LABEL_FONTSIZE)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cb_label, fontsize=PE.LABEL_FONTSIZE)
    fig.tight_layout()
    ax_w_in = ax.get_position().width * fig.get_size_inches()[0]
    dpi = max(PE.MIN_DPI, int(np.ceil((dpi_px or data.shape[1]) / max(ax_w_in, 1e-6))))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}  ({data.shape[1]} x {data.shape[0]} samples)")


def zlabel(st: PointStack) -> str:
    z = f"redshift {st.redshift:.2f}" if st.redshift is not None else ""
    return f"{z}, exact cell averages" if st.method == "exact" else z


def main(argv=None) -> int:
    p = new_parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stack", type=Path, help="the stack folder")
    what = p.add_mutually_exclusive_group()
    what.add_argument("--slice", type=int, default=None, metavar="K", help="slice index K (0-based)")
    what.add_argument("--at", type=float, default=None, metavar="W", help="the slice nearest W (box units) along the axis")
    what.add_argument("--cut", default=None, metavar="u=F|v=F",
                      help="the plane through the stack across the slices, at the fraction F of a slice's width (u) "
                           "or height (v)")
    what.add_argument("--project", type=int, nargs=2, default=None, metavar=("K0", "K1"),
                      help="the mean of slices K0..K1-1 (a thick-slab map; the caustic flag is OR-ed)")
    what.add_argument("--movie", action="store_true", help="every written slice as frames of a movie, fixed colour range")
    p.add_argument("--fields", nargs="+", default=None, help="fields to draw (default: all stored; 'speed' from velocity)")
    p.add_argument("--every", type=int, default=1, metavar="N", help="--movie: every N-th slice (default 1)")
    p.add_argument("--fps", type=int, default=24, help="--movie: frames per second (default 24)")
    p.add_argument("--movie-px", type=int, default=1080, help="--movie: frame height in pixels (default 1080)")
    p.add_argument("-o", "--out", type=Path, default=None, help="output folder (default STACK/figures)")
    args = p.parse_args(argv)

    st = PointStack(args.stack)
    out = args.out or (st.path / "figures")
    names = args.fields or [n for n in st.available() if n != "velocity"]
    bad = [n for n in names if n not in st.available()]
    if bad:
        sys.exit(f"not in this stack: {', '.join(bad)} (it holds {', '.join(st.available())})")
    w, u, v = st.axes
    done = st.done()
    print(st)

    if args.movie:
        return movie(st, names, out, args)

    if args.cut is not None:
        try:
            key, frac = args.cut.split("=")
            frac = float(frac)
            assert key in ("u", "v")
        except (ValueError, AssertionError):
            sys.exit("--cut takes u=F or v=F, F a fraction 0..1")
        s = st.side
        if key == "v":
            pos = s["v0"] + frac * (s["v1"] - s["v0"])
            extent, xl, tag = [s["u0"], s["u1"], s["w0"], s["w1"]], f"{u.upper()} [Mpc]", f"{v}{pos:.2f}"
        else:
            pos = s["u0"] + frac * (s["u1"] - s["u0"])
            extent, xl, tag = [s["v0"], s["v1"], s["w0"], s["w1"]], f"{v.upper()} [Mpc]", f"{u}{pos:.2f}"
        if not done.all():
            print(f"  note: {int((~done).sum())} of {st.slices} slices are not written yet; they show as the floor colour")
        for n in names:
            data = prepare(n, st.cut(n, **{key: frac}))
            draw(data, extent, n, f"PS-DTFE {style(n)[0]} ({tag.replace(u, u + ' = ').replace(v, v + ' = ')}, {zlabel(st)})",
                 xl, f"{w.upper()} [Mpc]", out / f"stack_{n}_cut_{tag}.png")
        return 0

    if args.project is not None:
        k0, k1 = args.project
        if not (0 <= k0 < k1 <= st.slices):
            sys.exit(f"--project needs 0 <= K0 < K1 <= {st.slices}")
        c = st.coords
        span = f"{w} {c[k0]:.2f}..{c[k1 - 1]:.2f}"
        for n in names:
            data = prepare(n, st.project(n, k0, k1)) if n != "caustic" else prepare(n, st.project(n, k0, k1))
            draw(data, st.extent, n, f"PS-DTFE {style(n)[0]} (mean of slices {k0}..{k1 - 1}, {span}, {zlabel(st)})",
                 f"{u.upper()} [Mpc]", f"{v.upper()} [Mpc]", out / f"stack_{n}_project_{k0}_{k1}.png")
        return 0

    k = st.index_of(args.at) if args.at is not None else (st.slices // 2 if args.slice is None else args.slice)
    if not (0 <= k < st.slices):
        sys.exit(f"slice {k} is outside 0..{st.slices - 1}")
    if not done[k]:
        sys.exit(f"slice {k} is not written yet ({int(done.sum())} of {st.slices} are)")
    for n in names:
        data = prepare(n, st.slice(n, k))
        draw(data, st.extent, n, f"PS-DTFE {style(n)[0]} ({w} = {st.coords[k]:.3f} Mpc, {zlabel(st)})",
             f"{u.upper()} [Mpc]", f"{v.upper()} [Mpc]", out / f"stack_{n}_slice{k:04d}.png")
    return 0


def movie(st: PointStack, names, out: Path, args) -> int:
    """A fly-through: one frame per written slice (every --every), each field its own movie, a colour range fixed from a
    sample of the slices so the frames compare."""
    from matplotlib import animation
    ks = [k for k in range(0, st.slices, max(1, args.every)) if st.done()[k]]
    if not ks:
        sys.exit("no written slice to show")
    writer_name = "ffmpeg" if shutil.which("ffmpeg") else "pillow"
    ext = "mp4" if writer_name == "ffmpeg" else "gif"
    w, u, v = st.axes
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        sample_ks = ks[:: max(1, len(ks) // MOVIE_SAMPLE)]
        step = max(1, st.nu // 1024)                        # the range from a thinned sample: enough for percentiles
        sample = np.concatenate([prepare(n, st.slice(n, k))[::step, ::step].ravel() for k in sample_ks])
        cmap, norm = norm_for(n, sample)
        h_px = int(args.movie_px)
        fig = plt.figure(figsize=(h_px / 100 * 1.15, h_px / 100), dpi=100)
        ax = fig.add_axes([0.06, 0.07, 0.78, 0.86])
        first = prepare(n, st.slice(n, ks[0]))
        im = ax.imshow(first, origin="lower", extent=st.extent, cmap=cmap, norm=norm, interpolation="antialiased")
        ax.set_xlabel(f"{u.upper()} [Mpc]")
        ax.set_ylabel(f"{v.upper()} [Mpc]")
        cax = fig.add_axes([0.86, 0.07, 0.025, 0.86])
        fig.colorbar(im, cax=cax).set_label(style(n)[3])
        ttl = ax.set_title("")

        def frame(i):
            k = ks[i]
            im.set_data(prepare(n, st.slice(n, k)))
            ttl.set_text(f"PS-DTFE {style(n)[0]}  {w} = {st.coords[k]:7.3f} Mpc  ({zlabel(st)})")
            return im, ttl

        anim = animation.FuncAnimation(fig, frame, frames=len(ks), blit=False)
        path = out / f"stack_{n}_movie.{ext}"
        kw = {"bitrate": -1, "extra_args": ["-pix_fmt", "yuv420p", "-crf", "18"]} if writer_name == "ffmpeg" else {}
        writer = animation.writers[writer_name](fps=args.fps, **kw)
        anim.save(path, writer=writer, dpi=100)
        plt.close(fig)
        print(f"  wrote {path}  ({len(ks)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
