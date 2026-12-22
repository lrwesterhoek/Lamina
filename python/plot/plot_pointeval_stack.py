"""Render a STACK ('lamina stack', point or exact): one slice, the plane through the stack across the
slices, a thick-slab mean of a range of slices, or a movie that flies through every slice. Drawn like the
'--sample-points' maps (dtfelib.pointeval: the same colours and ranges), at the stack's native resolution.

    python3 plot/plot_pointeval_stack.py STACK --slice 255                      # one slice, every stored field
    python3 plot/plot_pointeval_stack.py STACK --at 37.5 --fields density       # the slice nearest 37.5 along the axis
    python3 plot/plot_pointeval_stack.py STACK --cut v=0.5                      # the plane across the slices at half height
    python3 plot/plot_pointeval_stack.py STACK --project 240 272                # the mean of slices 240..271
    python3 plot/plot_pointeval_stack.py STACK --movie --fields density --every 2   # an mp4 (GIF without ffmpeg)

STACK is the stack folder (<snapdir>/pointeval_stack_<axis><nu>x<slices>, or exact_stack_...). Figures go to
STACK/figures unless -o. The maps (slices, cuts, slab means, the fold flag, |v|) are 'lamina pointmaps stack''s.
"""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dtfelib import figures as style  # noqa: E402
from dtfelib import pointeval as PE  # noqa: E402
from dtfelib import lamina  # noqa: E402
from dtfelib.cli import new_parser  # noqa: E402

MOVIE_SAMPLE = 16          # slices the movie's fixed colour range is taken from


STYLES = {**PE.STYLES, "caustic": ("caustic", "fold")}

style.apply()


def heading(name: str) -> str:
    """The field's name over its map."""
    return style.MAP_LABELS[STYLES[name][0]].split(" [")[0]


class Stack:
    """A stack's geometry and its maps from 'lamina pointmaps stack' (the caustic mask comes as the fold flag)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        info = self.maps("--info")
        self.side = json.loads(info["@side_json"])
        self.fields = list(info["@stored"])
        self.slices, self.nu, self.nv = int(info["@n_slices"]), int(info["@nu"]), int(info["@nv"])
        self.method, self.describe = info["@method"], info["@describe"]
        self.coords, self._done = np.asarray(info["coords"]), np.asarray(info["done"]).astype(bool)
        z = self.side.get("redshift")
        self.redshift = None if z is None else float(z)
        self.axes = (self.side["axis"], self.side["u_axis"], self.side["v_axis"])
        self.extent = [self.side["u0"], self.side["u1"], self.side["v0"], self.side["v1"]]

    def maps(self, *args) -> dict:
        with tempfile.TemporaryDirectory(prefix="pointmaps_stack_") as work:
            out = Path(work) / "maps.h5"
            try:
                lamina.run("pointmaps", "stack", self.path, "-o", out, *map(str, args), say=None)
            except RuntimeError as e:
                sys.exit(str(e).replace("lamina pointmaps: ", ""))
            return lamina.read_table(out)

    def available(self) -> list:
        return self.fields

    def done(self) -> np.ndarray:
        return self._done

    def index_of(self, w: float) -> int:
        return int(np.argmin(np.abs(self.coords - float(w))))


def norm_for(name: str, sample: np.ndarray):
    kind = STYLES[name][1]
    return plt.Normalize(0, 1) if kind == "fold" else PE.colour_norm(kind, sample)


def draw(data, extent, name, where, xlabel, ylabel, path):
    """One map at native resolution (dpi so the data area gets one output pixel per sample); 'where' and more: its title."""
    fig, ax = style.map_figure((extent[3] - extent[2]) / max(extent[1] - extent[0], 1e-9))
    style.field_image(ax, data, extent, STYLES[name][0], norm_for(name, data), interpolation="nearest")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    style.title(ax, heading(name), *where)
    style.save_figure(fig, path, PE.native_dpi(ax, data.shape[1]))
    print(f"  wrote {path}  ({data.shape[1]} x {data.shape[0]} samples)")


def about(st: Stack) -> tuple:
    """The title's last parts: the redshift, and what the values are where they are cell averages."""
    return style.at_redshift(st.redshift), "exact cell averages" if st.method == "exact" else ""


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

    st = Stack(args.stack)
    out = args.out or (st.path / "figures")
    avail = st.fields + (["speed"] if "velocity" in st.fields else [])
    names = args.fields or [n for n in avail if n != "velocity"]
    bad = [n for n in names if n not in avail]
    if bad:
        sys.exit(f"not in this stack: {', '.join(bad)} (it holds {', '.join(avail)})")
    w, u, v = st.axes
    done = st.done()
    print(st.describe)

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
            extent, xl, across = [s["u0"], s["u1"], s["w0"], s["w1"]], f"{u} [Mpc]", v
        else:
            pos = s["u0"] + frac * (s["u1"] - s["u0"])
            extent, xl, across = [s["v0"], s["v1"], s["w0"], s["w1"]], f"{v} [Mpc]", u
        if not done.all():
            print(f"  note: {int((~done).sum())} of {st.slices} slices are not written yet; they show as the floor colour")
        t = st.maps("--cut", f"{key}={frac!r}", "--fields", *names)
        for n in names:
            draw(np.asarray(t[n]), extent, n, (f"{across} = {pos:.2f} Mpc", *about(st)), xl, f"{w} [Mpc]",
                 out / f"stack_{n}_cut_{across}{pos:.2f}.png")
        return 0

    if args.project is not None:
        k0, k1 = args.project
        if not (0 <= k0 < k1 <= st.slices):
            sys.exit(f"--project needs 0 <= K0 < K1 <= {st.slices}")
        c = st.coords
        span = f"mean over {w} = {c[k0]:.2f} – {c[k1 - 1]:.2f} Mpc"
        t = st.maps("--mean", k0, k1, "--fields", *names)
        for n in names:
            draw(np.asarray(t[n]), st.extent, n, (span, *about(st)), f"{u} [Mpc]", f"{v} [Mpc]",
                 out / f"stack_{n}_project_{k0}_{k1}.png")
        return 0

    k = st.index_of(args.at) if args.at is not None else (st.slices // 2 if args.slice is None else args.slice)
    if not (0 <= k < st.slices):
        sys.exit(f"slice {k} is outside 0..{st.slices - 1}")
    if not done[k]:
        sys.exit(f"slice {k} is not written yet ({int(done.sum())} of {st.slices} are)")
    t = st.maps("--slice", k, "--fields", *names)
    for n in names:
        draw(np.asarray(t[f"{n}_{k}"]), st.extent, n, (f"{w} = {st.coords[k]:.2f} Mpc", *about(st)), f"{u} [Mpc]", f"{v} [Mpc]",
             out / f"stack_{n}_slice{k:04d}.png")
    return 0


FRAME_BATCH = 16          # the movie's slices read per lamina call


def movie(st: Stack, names, out: Path, args) -> int:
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
        ts = st.maps("--slice", *sample_ks, "--fields", n)
        sample = np.concatenate([np.asarray(ts[f"{n}_{k}"])[::step, ::step].ravel() for k in sample_ks])
        cache = {}

        def frame_data(k, n=n):
            if k not in cache:                              # the next batch of frames, read in one call
                cache.clear()
                i = ks.index(k)
                batch = ks[i:i + FRAME_BATCH]
                tb = st.maps("--slice", *batch, "--fields", n)
                cache.update({kk: np.asarray(tb[f"{n}_{kk}"]) for kk in batch})
            return cache[k]
        norm = norm_for(n, sample)
        h_px = int(args.movie_px)
        fig = plt.figure(figsize=(h_px / 100 * 1.15, h_px / 100), dpi=100)
        ax = fig.add_axes([0.06, 0.07, 0.78, 0.86])
        cax = fig.add_axes([0.86, 0.07, 0.025, 0.86])
        im = style.field_image(ax, frame_data(ks[0]), st.extent, STYLES[n][0], norm, cax=cax)
        ax.set(xlabel=f"{u} [Mpc]", ylabel=f"{v} [Mpc]")

        def frame(i):
            k = ks[i]
            im.set_data(style.drawn_values(frame_data(k), norm))
            style.title(ax, heading(n), f"{w} = {st.coords[k]:7.3f} Mpc", *about(st))
            return im,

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
