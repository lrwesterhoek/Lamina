"""Evaluate a STACK of image planes through the whole box (or a slab or window of it), written as float32 stacks that
dtfelib.pointstack.PointStack and python/plot/plot_pointeval_stack.py read, with the TNG runs' options (--ps-vertex-mass,
the simulation's initial positions, --padding 50, --periodic). Two methods:

  --method point (the default): the phase-space fields at every pixel centre of 'slices' parallel planes, one plane per
      request to the query server (dtfelib.Estimator, '--serve'): the same point evaluation as the pipeline's
      '--sample-points' image plane, for a whole volume.
  --method exact: every pixel is the EXACT AVERAGE of the field over its cell (the Exact deposit of the '_a' grids:
      each tetrahedron clipped analytically against the cell), the cells of a virtual nu x nv x slices grid over the
      box. PS-DTFE runs it a few slices at a time ('--grid-window', '--slices-per-run'), over the same tessellation cache
      as the point method, skipping the partitions that never reach the slices, with '--max-concurrent' partitions in
      flight (default 3: about twice as fast as one at a time, the same bytes). Mass is exact, a caustic's density is
      finite, and the slabs tile the volume, so a mean over slices is the exact slab average.

    DTFE_SIM=TNG100-3-Dark python3 python/tools/pointeval_stack.py --snap 99 --nu 4096 --slices 512 --estimate
    DTFE_SIM=TNG100-3-Dark python3 python/tools/pointeval_stack.py --snap 99 --nu 4096 --slices 512 --max-slices 3
    DTFE_SIM=TNG100-3-Dark python3 python/tools/pointeval_stack.py --snap 99 --nu 4096 --slices 512
    DTFE_SIM=TNG100-3-Dark python3 python/tools/pointeval_stack.py --snap 99 --method exact --nu 4096 --slices 1024 --max-slices 16
    DTFE_SIM=TNG100-3-Dark python3 python/tools/pointeval_stack.py --snap 99 --method exact --grid 2048 --favor speed

--grid N is the whole box as an N^3 grid (512, 1024, 2048 or 4096): N pixels across and one slice per cell along the
axis. --favor (--method exact) picks accuracy, the default (the CPU alone, in double: the reference to the byte, and
since the Dec 2026 CPU deposit also the quicker one on the 2048^3 TNG windows), or speed (the GPU takes about a third of
each run's partitions: its float32 deposit moves a cell by ~3e-5 rms, which no density PDF, power spectrum, void
fraction or stream count shows; now 10-40% slower than accuracy on those windows).

RESUMABLE: every finished slice is flushed to disk and marked in 'done.u8' before the next one starts, so a run that is
stopped (Ctrl-C, a crash, a reboot) continues at the first unfinished slice when the same command is given again, and the
tessellation cache (--cache) makes that restart skip the tessellation build. A stack folder that exists with another
geometry, method or other fields is never overwritten: the run refuses and names the difference.

The first start builds every partition's tessellation into the cache (about as long as a grid run of the snapshot); a
slice then costs the cells near its plane and its pixels. The log prints each slice's time and the ETA; '--max-slices 3'
times a few slices first. On macOS the run keeps the computer awake (caffeinate) while it works.

Output: <snapdir>/pointeval_stack_<axis><nu>x<slices>[_sub]/ (exact_stack_... for --method exact; -o to choose): one file
per field (raw little-endian, C order (slices, nv, nu[, 3])), stack.json (geometry, method, fields, options), done.u8,
stack.log, and server.log (point) or exact.log (exact: the program's log of every run).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python/ on sys.path

import numpy as np  # noqa: E402

from dtfelib import pointstack as PS  # noqa: E402

ICS_NAME = "combined_ics.hdf5"
PS_PADDING = 50.0              # scripts/config.sh PADDING for PS-DTFE: the production runs' value
REFUSED = 3                    # exit status: the stack folder exists with another geometry or other fields
# memory of a request, per point (server records + finalize outputs + the request and reply arrays both sides), for
# --estimate; the records also scale with the streams per point
REC_BYTES = {False: 46, True: 118}       # one stream's packed record, without / with the velocity gradient
POINT_BYTES = 24 + 88 + 24 + 88          # request coordinates + finalize outputs, then the client's copies
# --method exact: the program's memory per WINDOW cell for each stored field (measured: tests at 1024x1024x64, 8-slice
# windows, CPU; the density pass always runs and carries the stream count), and the share of the computer's memory the
# window may take when --slices-per-run is not given (the partitions' tessellations need the rest)
EXACT_CELL_BYTES = {"density": 86, "streams": 0, "caustic": 27, "velocity": 108, "dispTrace": 282, "velDiv": 710}
EXACT_MEMORY_SHARE = 0.30
# stream counts above this are stored as it in streams.u16 and exactly in streams.u16.over (dtfelib.pointstack); the
# environment variable only lowers it, for the tests (a small test box never reaches 65535 streams)
STREAMS_CAP = min(PS.STREAMS_MAX, int(os.environ.get("DTFE_STACK_STREAMS_CAP", PS.STREAMS_MAX)))
EXACT_MAX_SLICES_PER_RUN = 64
# --method exact: partitions in flight in each run, and what the program's memory gate books for each when every partition
# comes from the tessellation cache (DTFE_CACHED_PARTITION_GB). Measured on TNG100-3-Dark z=0, 2048^2 x 32-slice windows,
# M1 Max: 1 / 2 / 3 in flight 364 / 228 / 185 s, peak footprint ~17 / 27 / 30 GB, identical bytes; the tuner's own
# booking (24 GB a partition, a build's) ran them one at a time. A run that still builds partitions keeps that booking.
EXACT_MAX_CONCURRENT = 3
EXACT_CACHED_PARTITION_GB = 6.0
# ... and where a partition that finishes before its turn in the ordered merge waits: in RAM up to this many GB, else it
# holds its thread until its turn (DTFE_MERGE_STAGE_GB, DTFE_MERGE_SPILL=0). The program's own rule spills them to the
# system disk instead: 19-54 GB written per 32-slice window, terabytes over a cube.
EXACT_MERGE_PARK_GB = 8.0
# --method exact, --gpu-split: how each run's partitions are split between the GPU and the CPU. 'share' leaves the program's
# fixed rule of the partition index (--gpu-share auto); 'live' gives the free device each partition (--gpu-share live: both
# stay busy, the split follows the timing); 'plan' lists the GPU's partitions (--gpu-share list:...) from the PREVIOUS run's
# window tetrahedra per partition (a count the program logs, the same on either device), heaviest first, so the GPU gets
# --gpu-tet-share of them: a rule of the data alone, so a rerun of the stack gives the same bytes. The splits each run took
# are kept in gpu_split.json beside the stack (a restarted stack plans from them; a 'list:' value replays any run).
# The defaults from the 2048^3 TNG50/100/300-3 windows (Dec 2026, 32 slices, 3 partitions in flight): a fixed share of 0.4
# (0.33-0.36 of the window's tetrahedra on the GPU) was the fastest on TNG100 and TNG300 and within 4% of 0.3 on TNG50;
# CPU only was 25-30% slower, 0.2 10-17% slower, the GPU alone slower than the CPU alone. A plan aims at that tet share.
EXACT_GPU_SPLIT = "share"
EXACT_GPU_SHARE = "0.4"
# --favor: accuracy (every partition on the CPU, in double: the same bytes as a CPU-only run, the exact field up to the
# float32 output's rounding) or speed (the split above). Measured on the 2048^2 x 32-slice TNG windows (Dec 2026, the CPU
# cell volumes from the faces in projection): accuracy 65 / 94 / 133 s vs speed 82 / 105 / 185 s (TNG100 / TNG300 /
# TNG50; with the earlier r3d clip accuracy took 122 / 141 / 285 s and speed 105 / 126 / 260 s); speed vs accuracy:
# density rms 2.7-3.8e-5, max 0.8-3.5% in a few cells, density PDF bins within 0.1 sigma, P(k) within 2.3e-6, void
# fractions within 6e-7, single-stream and caustic cell counts within 6e-6.
FAVORS = ("speed", "accuracy")
FAVOR_DEFAULT = "accuracy"
# --grid: the usual whole-box resolutions (any N >= 2 is taken)
GRID_SIZES = (512, 1024, 2048, 4096)
NU_DEFAULT, SLICES_DEFAULT = 4096, 512
EXACT_GPU_TET_SHARE = 0.35
# --method exact: the field -> (the program's '--field' and switches, the file it writes, the redshift exponent
# of the velocity unit (dtfelib.io._VELOCITY_SCALE_EXP; the Estimator applies the same to the point method))
EXACT_SOURCES = {
    "density":   ([], "a_den", None),
    "streams":   ([], "a_streams", None),
    "caustic":   (["--ps-caustics"], "causticClass", None),
    "velocity":  (["velocity_a"], "a_vel", 0.5),
    "dispTrace": (["dispersion_a"], "a_velDisp", 1.0),
    "velDiv":    (["gradient_a", "--face-gradient", "--ps-no-mass-flux", "--ps-no-stream-average"], "a_velGrad", 0.5),
}


def _flush(f) -> None:
    """The bytes written so far on the disk before 'done' says they are (F_FULLFSYNC on macOS)."""
    f.flush()
    try:
        import fcntl
        fcntl.fcntl(f.fileno(), fcntl.F_FULLFSYNC)
    except (ImportError, AttributeError, OSError):
        os.fsync(f.fileno())


def _revision() -> str:
    try:
        out = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _header(combined: Path, mpc_unit: float) -> dict:
    """Box (box units), redshift, scale factor and particle count of the snapshot."""
    import h5py
    with h5py.File(combined, "r") as f:
        h = f["Header"].attrs
        npart = h.get("NumPart_Total", h.get("NumPart_ThisFile"))
        z = float(h.get("Redshift", 0.0))
        return {"box": float(h["BoxSize"]) / mpc_unit, "redshift": z, "time": float(h.get("Time", 1.0 / (1.0 + z))),
                "particles": int(np.sum(npart)) if npart is not None else 0}


def _default_cache(near: Path) -> Path:
    """Where the tessellations go, as the launcher's query server keeps them (python/gui/explore.py default_cache_dir):
    beside the data unless that is iCloud Drive or read-only, else the user cache."""
    if near.is_dir() and "Mobile Documents" not in str(near.resolve()) and os.access(near, os.W_OK):
        return near / ".dtfe-tessellation-cache"
    base = Path.home() / ("Library/Caches" if sys.platform == "darwin" else ".cache")
    return base / "DTFE" / "tessellations"


def _gb(b: float) -> str:
    return f"{b / 1e9:,.1f} GB"


def _duration(s: float) -> str:
    s = int(round(s))
    h, m = divmod(s // 60, 60)
    return f"{h} h {m:02d} min" if h else (f"{m} min {s % 60:02d} s" if m else f"{s} s")


class Log:
    """Lines to the terminal and to stack.log."""

    def __init__(self, path: Path | None):
        self.f = open(path, "a") if path else None

    def __call__(self, msg: str = "") -> None:
        print(msg, flush=True)
        if self.f:
            self.f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")
            self.f.flush()


def parse_args(argv=None):
    from dtfelib.cli import new_parser
    p = new_parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--sim", help="simulation under DTFE_DATA_ROOT (default DTFE_SIM); needs --snap")
    src.add_argument("--combined", type=Path, help="an explicit combined_*.hdf5 snapshot instead of --sim/--snap")
    p.add_argument("--snap", type=int, help="snapshot number (with --sim)")
    p.add_argument("--method", choices=("point", "exact"), default="point",
                   help="point (the default): the fields AT every pixel centre, through the query server; exact: the "
                        "exact AVERAGE over every pixel's cell (slab thickness = the slice spacing), by windowed exact "
                        "grid runs of PS-DTFE")
    p.add_argument("--ics", default=None,
                   help="the initial positions (--ps-lagrangian-input): default the simulation's combined_ics.hdf5 "
                        "when it exists, else the snapshot's own InitialCoordinates; 'none' for the latter")
    p.add_argument("--mpc-unit", type=float, default=1000.0,
                   help="input length units per box unit, the binary's --mpc-unit (default 1000, kpc)")
    p.add_argument("--axis", choices=PS.AXES, default="z", help="the stack's axis, perpendicular to the slices (default z: "
                   "x-y slices, as the pipeline's image plane)")
    p.add_argument("--grid", type=int, default=None, metavar="N",
                   help="the whole box as an N^3 grid, N = 512, 1024, 2048 or 4096 (any N >= 2): N pixels across the "
                        "box and one slice per cell along --axis (with --window / --range: the pixels and slices of "
                        "that grid inside them). Instead of --nu and --slices")
    p.add_argument("--nu", type=int, default=None, help="pixels across a slice (default %d); square pixels" % NU_DEFAULT)
    p.add_argument("--slices", type=int, default=None, help="slices across --range (default %d: one per cell of a "
                   "%d^3 grid when the range is the box)" % (SLICES_DEFAULT, SLICES_DEFAULT))
    p.add_argument("--range", type=float, nargs=2, default=None, metavar=("W0", "W1"),
                   help="the stack's extent along --axis in box units (default the whole box)")
    p.add_argument("--window", type=float, nargs=4, default=None, metavar=("U0", "U1", "V0", "V1"),
                   help="each slice's extent in box units (default the whole box; the pipeline's PLANE_WINDOW)")
    p.add_argument("--fields", nargs="+", default=list(PS.DEFAULT_FIELDS), choices=list(PS.FIELDS),
                   help="fields to store (default: %(default)s). Bytes per point: density 4, streams 2 (+12 for a "
                        "count above 65535), caustic 1, velocity 12, dispTrace 4, velDiv 4 (velDiv also makes the "
                        "server's records 2.5x larger)")
    p.add_argument("-o", "--out", type=Path, default=None,
                   help="the stack folder (default <snapdir>/pointeval_stack_<axis><nu>x<slices>, '_sub' added for a "
                        "--range or --window)")
    p.add_argument("--cache", type=Path, default=None,
                   help="the tessellation cache, a local disk with room (~0.15 KB per vertex; default as the launcher's "
                        "query server: <data root>/.dtfe-tessellation-cache)")
    p.add_argument("--partition", type=int, default=None,
                   help="partitions per axis (default: the point method's server chooses for the memory; the exact "
                        "method uses the split already in the tessellation cache, which the point method's server "
                        "wrote, else the program's choice)")
    p.add_argument("--run-mode", choices=("gentle", "balanced", "performance"), default="performance",
                   help="the program's thread budget (default performance: every core, for a night run)")
    p.add_argument("--slices-per-run", type=int, default=0, metavar="K",
                   help="--method exact: slices per PS-DTFE run (default: as many as fit in %d%%%% of the memory, at "
                        "most %d). More slices per run load the partitions fewer times" % (round(100 * EXACT_MEMORY_SHARE),
                                                                                           EXACT_MAX_SLICES_PER_RUN))
    p.add_argument("--max-concurrent", type=int, default=EXACT_MAX_CONCURRENT, metavar="N",
                   help="--method exact: partitions in flight in each PS-DTFE run (default %(default)s; 0 = the "
                        "program's own choice). The outputs are the same bytes for any N")
    p.add_argument("--cached-partition-gb", type=float, default=EXACT_CACHED_PARTITION_GB, metavar="GB",
                   help="--method exact: the memory the program's gate books per partition in flight once every "
                        "partition comes from the cache (DTFE_CACHED_PARTITION_GB; default %(default)g; 0 = the "
                        "program's own booking, a build's, which runs them one at a time on a 64 GB computer)")
    p.add_argument("--favor", choices=FAVORS, default=None,
                   help="--method exact: accuracy (the default: the CPU alone, in double: the exact field to the "
                        "float32 output's rounding, the same bytes on every computer, and the quicker one on the TNG "
                        "windows) or speed (the GPU deposits part of each run, --gpu-split and --gpu-share below; a cell "
                        "moves by ~3e-5 rms, invisible in the statistics; now slower than accuracy). Without --favor, "
                        "a --gpu-split or a nonzero --gpu-share asks for speed")
    p.add_argument("--gpu-split", choices=("share", "live", "plan"), default=None,
                   help="--method exact: how each run splits its partitions between the GPU and the CPU: share (the "
                        "default: the program's fixed rule of the partition index at --gpu-share), live (the free "
                        "device takes each partition; a rerun differs at ~1e-6 of the rms) or plan (from the previous "
                        "run's window tetrahedra per partition, so the GPU gets --gpu-tet-share of them; the same bytes "
                        "on a rerun). Each run's split is logged and kept in gpu_split.json")
    p.add_argument("--gpu-share", default=None, metavar="S",
                   help="--gpu-split share: the program's --gpu-share for every run (default %s; 'auto' = the "
                        "program's own rule). TNG50 ran fastest at 0.3" % EXACT_GPU_SHARE)
    p.add_argument("--gpu-tet-share", type=float, default=EXACT_GPU_TET_SHARE, metavar="F",
                   help="--gpu-split plan: the share of a window's tetrahedra the GPU's partitions should hold (default "
                        "%(default)g; a live run's log gives the machine's own: its GPU partitions' tetrahedra over all)")
    p.add_argument("--padding", type=float, default=PS_PADDING,
                   help="the particles copied around each partition, in mean spacings (default %(default)g, the "
                        "production runs' value; the tessellation cache is keyed on it)")
    p.add_argument("--rows-per-request", type=int, default=0, metavar="R",
                   help="split each slice into requests of R rows (default 0: one request per slice). Smaller requests "
                        "hold less memory in the server")
    p.add_argument("--max-slices", type=int, default=0, metavar="K",
                   help="stop after K more slices (a timing test; the next run goes on from there)")
    p.add_argument("--estimate", action="store_true",
                   help="print the pixels, disk and memory this stack needs and the free disk, then stop")
    p.add_argument("--no-vertex-mass", action="store_true",
                   help="leave out --ps-vertex-mass (the TNG runs pass it: the tetrahedra's masses from the particles)")
    p.add_argument("--no-caffeinate", action="store_true", help="macOS: let the computer sleep while the run works")
    p.add_argument("--binary", type=Path, default=None, help="the PS-DTFE binary (default the repository's)")
    args = p.parse_args(argv)
    if args.grid is not None and (args.nu is not None or args.slices is not None):
        p.error("--grid sets the pixels and the slices: give it instead of --nu and --slices")
    if args.grid is not None and args.grid < 2:
        p.error("--grid must be at least 2")
    if args.favor is None:              # the default, unless a GPU split is asked for by its own options
        asked = args.gpu_split not in (None, "share") or args.gpu_share not in (None, "0")
        args.favor = "speed" if asked else FAVOR_DEFAULT
    if args.favor == "accuracy":
        if args.gpu_split not in (None, "share") or args.gpu_share not in (None, "0"):
            p.error("--favor accuracy runs every partition on the CPU: leave out --gpu-split and --gpu-share")
        args.gpu_split, args.gpu_share = "share", "0"
    else:
        args.gpu_split = args.gpu_split or EXACT_GPU_SPLIT
        args.gpu_share = args.gpu_share or EXACT_GPU_SHARE
    return args


def resolve_inputs(args):
    """(combined snapshot, initial-positions file or None, snapdir, cache-near folder)."""
    from dtfelib.cli import require_sim, snapdir_path, require_data_root, NoSimulation
    if args.combined is not None:
        combined = args.combined.expanduser()
        if not combined.is_file():
            sys.exit(f"snapshot not found: {combined}")
        snapdir = combined.parent
        near = snapdir
        sim_root = snapdir.parent
    else:
        try:
            sim = require_sim(args.sim)
        except NoSimulation as e:
            sys.exit(str(e))
        if args.snap is None:
            sys.exit("--snap is required with --sim / DTFE_SIM")
        snapdir = snapdir_path(sim, args.snap)
        combined = snapdir / f"combined_{args.snap:03d}.hdf5"
        if not combined.is_file():
            sys.exit(f"snapshot not found: {combined}")
        near = require_data_root()
        sim_root = snapdir.parent
    if args.ics == "none":
        ics = None
    elif args.ics:
        ics = Path(args.ics).expanduser()
        if not ics.is_file():
            sys.exit(f"initial positions not found: {ics}")
    else:
        ics = sim_root / ICS_NAME if (sim_root / ICS_NAME).is_file() else None
    return combined, ics, snapdir, near


def geometry(args, box: float) -> dict:
    w, u, v = PS.plane_axes(args.axis)
    u0, u1, v0, v1 = args.window if args.window else (0.0, box, 0.0, box)
    w0, w1 = args.range if args.range else (0.0, box)
    if not (u1 > u0 and v1 > v0 and w1 > w0):
        sys.exit("an empty --window or --range")
    nu, slices = grid_size(args, box, u1 - u0, w1 - w0)
    if nu < 2 or slices < 1:
        sys.exit("--nu must be at least 2 and --slices at least 1" if getattr(args, "grid", None) is None else
                 f"--grid {args.grid}: the --window or --range holds less than 2 pixels or 1 slice of that grid")
    nv = max(2, round(nu * (v1 - v0) / (u1 - u0)))
    return {"axis": args.axis, "u_axis": "xyz"[u], "v_axis": "xyz"[v],
            "u0": u0, "u1": u1, "v0": v0, "v1": v1, "w0": w0, "w1": w1,
            "nu": int(nu), "nv": int(nv), "slices": int(slices),
            "slice_coords": PS.slice_coords(w0, w1, slices).tolist()}


def grid_size(args, box: float, width: float, depth: float) -> tuple[int, int]:
    """(pixels across a slice, slices): --grid N's cells of an N^3 grid of the box inside the window and the range
    (all of them over the whole box), else --nu and --slices (their defaults where not given)."""
    n = getattr(args, "grid", None)
    if n is not None:
        return round(n * width / box), round(n * depth / box)
    return (args.nu if args.nu is not None else NU_DEFAULT), (args.slices if args.slices is not None else SLICES_DEFAULT)


# the sidecar keys that make two stacks the same stack (the rest -- partition, run mode, cache, times -- may differ)
IDENTITY = ("format", "method", "snapshot", "initial_positions", "mpc_unit", "axis", "u0", "u1", "v0", "v1", "w0", "w1",
            "nu", "nv", "slices", "fields", "server_options")
IDENTITY_DEFAULTS = {"method": "point"}       # a sidecar written before the exact method holds a point stack


def differences(have: dict, want: dict) -> list:
    out = []
    for k in IDENTITY:
        a, b = have.get(k, IDENTITY_DEFAULTS.get(k)), want.get(k, IDENTITY_DEFAULTS.get(k))
        if isinstance(a, float) or isinstance(b, float):
            same = a is not None and b is not None and abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
        else:
            same = a == b
        if not same:
            out.append(f"{k}: the folder has {a!r}, this run asks for {b!r}")
    return out


def to_disk(name: str, f, scale_rows: int, nu: int) -> np.ndarray:
    """The stored form of field 'name' from a reply (PointFields), shaped (rows, nu[, 3])."""
    dt = np.dtype(PS.FIELDS[name][1])
    if name == "density":
        a = f.density
    elif name == "streams":
        a = np.minimum(f.streams, STREAMS_CAP)
    elif name == "caustic":
        a = f.caustic & 0xFF
    elif name == "velocity":
        a = f.velocity
    elif name == "dispTrace":
        d = f.dispersion
        a = np.sqrt(np.maximum(d[:, 0] + d[:, 3] + d[:, 5], 0.0))
    elif name == "velDiv":
        g = f.velocity_gradient
        a = g[:, 0, 0] + g[:, 1, 1] + g[:, 2, 2]
    else:
        raise KeyError(name)
    tail = (3,) if PS.FIELDS[name][2] == 3 else ()
    return np.ascontiguousarray(a, dtype=dt).reshape((scale_rows, nu) + tail)


def exact_grid(geo: dict, box: float) -> tuple[list, list]:
    """--method exact: the virtual full grid (cells per axis, x y z) whose cells are the stack's pixels and slabs, and the
    cell offset of the stack in it (x y z); exits when the stack's cells do not tile the box."""
    w, u, v = PS.plane_axes(geo["axis"])
    spans = {w: (geo["w0"], geo["w1"], geo["slices"]), u: (geo["u0"], geo["u1"], geo["nu"]),
             v: (geo["v0"], geo["v1"], geo["nv"])}
    n, c0 = [0, 0, 0], [0, 0, 0]
    for a, (lo, hi, cells) in spans.items():
        d = (hi - lo) / cells
        full, first = box / d, lo / d
        if abs(full - round(full)) > 1e-6 * full or abs(first - round(first)) > 1e-6 * max(1.0, full):
            sys.exit(f"--method exact: the {'xyz'[a]} cells ({cells} over {lo:g}..{hi:g}) do not tile the box "
                     f"({box:g}): choose a --window / --range whose width is a whole number of cells of a grid over "
                     f"the box, starting on one of its cell edges")
        n[a], c0[a] = int(round(full)), int(round(first))
    return n, c0


def exact_cell_bytes(fields: list) -> int:
    return EXACT_CELL_BYTES["density"] + sum(EXACT_CELL_BYTES[f] for f in fields if f != "density")


def physical_memory() -> float:
    try:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 16e9


def exact_slices_per_run(args, fields: list, nu: int, nv: int) -> int:
    if args.slices_per_run > 0:
        return int(args.slices_per_run)
    per_slice = nu * nv * exact_cell_bytes(fields) * 1.25
    return max(1, min(EXACT_MAX_SLICES_PER_RUN, int(EXACT_MEMORY_SHARE * physical_memory() // per_slice)))


def cached_split(cache: Path, combined: Path, ics: Path | None) -> tuple | None:
    """The partition split already in the tessellation cache for this snapshot (the most complete set), as the
    launcher's exact zoom picks it (python/gui/explore_zoom.py exact_partition), or None."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gui"))
        import grids  # the launcher's cache reader (numpy and dtfelib only)
        sets = {t: v for t, v in grids.cached_partition_sets(cache, str(combined), str(ics) if ics else None,
                                                             True).items() if len(t) == 3}
    except Exception:
        return None
    if not sets:
        return None
    return max(sets, key=lambda t: (len(sets[t]) / float(np.prod(t)), len(sets[t])))


def runs_of(todo: list, k: int) -> list:
    """The slices to do, as runs of at most k consecutive slices."""
    out, cur = [], []
    for s in todo:
        if cur and (s != cur[-1] + 1 or len(cur) == k):
            out.append(cur)
            cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    exact = args.method == "exact"
    combined, ics, snapdir, near = resolve_inputs(args)
    head = _header(combined, args.mpc_unit)
    geo = geometry(args, head["box"])
    fields = list(dict.fromkeys(args.fields))           # given order, no repeats
    ns, nv, nu = geo["slices"], geo["nv"], geo["nu"]
    sub = args.range is not None or args.window is not None
    kind = "exact_stack" if exact else "pointeval_stack"
    out = (args.out or snapdir / f"{kind}_{args.axis}{nu}x{ns}{'_sub' if sub else ''}").expanduser()
    cache = (args.cache or _default_cache(near)).expanduser()
    vel_grad = "velDiv" in fields
    server_options = (["--periodic", "--padding", f"{args.padding:g}"]
                      + ([] if args.no_vertex_mass else ["--ps-vertex-mass"]))
    if exact:
        vgrid, voff = exact_grid(geo, head["box"])
        k_run = min(ns, exact_slices_per_run(args, fields, nu, nv))

    pts_slice = nv * nu
    disk = {n: PS.field_bytes(n, ns, nv, nu) for n in fields}
    total = sum(disk.values())
    free = shutil.disk_usage(out.parent if out.parent.exists() else snapdir).free

    print(f"Stack: {ns} slices of {nu} x {nv} pixels along {args.axis} ({geo['u_axis']}{geo['v_axis']} slices), "
          f"{args.axis} {geo['w0']:g}..{geo['w1']:g}, slice spacing {(geo['w1'] - geo['w0']) / ns:.4g}, pixel "
          f"{(geo['u1'] - geo['u0']) / nu:.4g} box units")
    print(f"Method: {'exact cell averages (the pixel x pixel x slice-spacing cell)' if exact else 'point evaluation at pixel centres'}")
    if exact:
        print(f"Favor:  {favor_text(args)}")
    print(f"Snapshot: {combined} (z = {head['redshift']:.3f}, {head['particles']:,} particles, box {head['box']:g})")
    print(f"Pixels: {pts_slice:,} per slice, {pts_slice * ns:,} in all")
    print("Disk:   " + ", ".join(f"{n} {_gb(b)}" for n, b in disk.items()) + f"  = {_gb(total)} in {out}"
          + f" (free there: {_gb(free)})")
    if exact:
        win = k_run * pts_slice * exact_cell_bytes(fields)
        print(f"Runs:   {k_run} slices per PS-DTFE run ({-(-ns // k_run)} runs for the whole stack) on the virtual "
              f"{vgrid[0]} x {vgrid[1]} x {vgrid[2]} grid; a run's window holds about {_gb(win)} beside the "
              f"partitions' tessellations (memory {_gb(physical_memory())}); each run also writes about "
              f"{_gb(k_run * pts_slice * 4 * (6 + 3 * ('velocity' in fields) + 7 * ('dispTrace' in fields) + 9 * vel_grad))}"
              f" of grids into the stack folder before they are copied in")
        split = args.partition and (args.partition,) * 3 or cached_split(cache, combined, ics)
        print(f"Cache:  {cache}: " + (f"partitions {split[0]} x {split[1]} x {split[2]} found" if split and not args.partition
                                      else f"partitions {args.partition} per axis (--partition)" if args.partition
                                      else "no partitions of this snapshot yet: the first run builds them "
                                           f"(about {_gb(head['particles'] * 1.3 * 150)} once)"))
    else:
        rows = args.rows_per_request if 0 < args.rows_per_request < nv else nv
        req_pts = rows * nu
        req_mem = req_pts * (POINT_BYTES + (72 + 72 if vel_grad else 0) + 4 * REC_BYTES[vel_grad])  # ~4 streams/point
        print(f"Server: one request of {req_pts:,} points holds about {_gb(req_mem)} beside the resident tessellations "
              f"(about 4 streams per point; at z = 0 halos raise it); tessellation cache in {cache} "
              f"(about {_gb(head['particles'] * 1.3 * 150)} once)")
    if args.estimate:
        print(f"Time: start with '--max-slices {min(ns, k_run * 2) if exact else 3}': the log gives the time per slice and the ETA "
              "for the rest.")
        return 0

    # ---- the stack folder: create it, or check that it is this stack ----------------------------------------------
    side = {"format": PS.FORMAT, "method": args.method, "snapshot": str(combined),
            "initial_positions": str(ics) if ics else None, "mpc_unit": args.mpc_unit, "box": head["box"],
            "redshift": head["redshift"], **geo, "fields": fields, "server_options": server_options}
    if exact:
        side["virtual_grid"] = vgrid
        side["virtual_offset"] = voff
    sidecar = out / PS.SIDECAR
    if sidecar.is_file():
        try:
            have = json.loads(sidecar.read_text())
        except (OSError, ValueError) as e:
            sys.exit(f"{sidecar} cannot be read ({e}); move the folder away or give another -o")
        diff = differences(have, side)
        if diff:
            print(f"!! {out} holds another stack; it is left as it is. Give another -o, or move it away:")
            for d in diff:
                print(f"   {d}")
            return REFUSED
        side = {**have, **{k: side[k] for k in ("box", "redshift")}}
    else:
        out.mkdir(parents=True, exist_ok=True)
        if free < total + 2e9:
            sys.exit(f"not enough free disk in {out.parent}: the stack needs {_gb(total)} (+2 GB), {_gb(free)} is free")
        for n in fields:
            with open(out / PS.FIELDS[n][0], "wb") as f:
                f.truncate(disk[n])
        with open(out / PS.DONE, "wb") as f:
            f.write(bytes(ns))
            _flush(f)
        side.update({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "revision": _revision(),
                     "field_info": {n: {"file": PS.FIELDS[n][0], "dtype": PS.FIELDS[n][1], "components": PS.FIELDS[n][2],
                                        "unit": PS.FIELDS[n][3], "meaning": PS.meaning(n, args.method)} for n in fields}})
        sidecar.write_text(json.dumps(side, indent=2))
    for n in fields:
        if (out / PS.FIELDS[n][0]).stat().st_size != disk[n]:
            sys.exit(f"{out / PS.FIELDS[n][0]} has the wrong size for this stack; move the folder away or give another -o")

    done = np.fromfile(out / PS.DONE, dtype=np.uint8)
    if done.size != ns:
        sys.exit(f"{out / PS.DONE} holds {done.size} entries for {ns} slices; move the folder away or give another -o")
    todo = [k for k in range(ns) if not done[k]]
    log = Log(out / "stack.log")
    if not todo:
        log(f"{out}: all {ns} slices are written; nothing to do")
        return 0
    if args.max_slices > 0:
        todo = todo[: args.max_slices]

    caffeinate = None
    if sys.platform == "darwin" and not args.no_caffeinate and shutil.which("caffeinate"):
        caffeinate = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    cache.mkdir(parents=True, exist_ok=True)
    log(f"== {out.name}: {len(todo)} of {ns} slices to compute ({ns - int(done.sum()) - len(todo)} left after this run)"
        if args.max_slices > 0 else f"== {out.name}: {len(todo)} of {ns} slices to compute")
    try:
        if exact:
            return run_exact(args, combined, ics, head, geo, fields, out, cache, todo, log, vgrid, voff, k_run)
        return run_point(args, combined, ics, geo, fields, out, cache, todo, log)
    finally:
        if caffeinate is not None and caffeinate.poll() is None:
            caffeinate.terminate()


class SliceWriter:
    """Writes finished slices into the stack's files and marks them done, and logs each one with the ETA."""

    def __init__(self, out: Path, fields: list, geo: dict, todo: list, log):
        self.out, self.fields, self.geo, self.log = out, fields, geo, log
        self.ns, self.nv, self.nu = geo["slices"], geo["nv"], geo["nu"]
        self.handles = {n: open(out / PS.FIELDS[n][0], "r+b") for n in fields}
        self.done_f = open(out / PS.DONE, "r+b")
        self.row_bytes = {n: self.nu * PS.FIELDS[n][2] * np.dtype(PS.FIELDS[n][1]).itemsize for n in fields}
        self.over = None                        # streams.u16.over, opened at its first record
        self.todo_left = len(todo)
        self.times = []

    def write_rows(self, name: str, k: int, r0: int, a: np.ndarray) -> None:
        os.pwrite(self.handles[name].fileno(), np.ascontiguousarray(a).tobytes(),
                  (k * self.nv + r0) * self.row_bytes[name])

    def write_overflow(self, k: int, local, counts) -> None:
        """Slice k's stream counts above STREAMS_CAP, exactly: 'local' their flat indices in the slice (nv x nu)."""
        local = np.asarray(local, dtype=np.int64).reshape(-1)
        if not local.size:
            return
        rec = np.empty(local.size, dtype=PS.OVERFLOW_DTYPE)
        rec["i"] = int(k) * self.nv * self.nu + local
        rec["v"] = np.minimum(np.asarray(counts, dtype=np.int64).reshape(-1), np.iinfo(np.uint32).max)
        if self.over is None:
            self.over = open(self.out / (PS.FIELDS["streams"][0] + PS.OVERFLOW_SUFFIX), "ab")
        self.over.write(rec.tobytes())

    def finish(self, k: int, seconds: float, mean_den: float, max_streams: int, saturated: int, note: str = "") -> None:
        for h in self.handles.values():
            _flush(h)
        if self.over is not None:               # (on the disk before 'done' says the slice is written)
            _flush(self.over)
        os.pwrite(self.done_f.fileno(), b"\x01", k)
        _flush(self.done_f)
        self.times.append(seconds)
        self.todo_left -= 1
        recent = self.times[-10:]
        eta = self.todo_left * sum(recent) / len(recent)
        n_done = int(np.count_nonzero(np.fromfile(self.out / PS.DONE, dtype=np.uint8)))
        coords = self.geo["slice_coords"]
        self.log(f"slice {k + 1}/{self.ns} ({self.geo['axis']} = {coords[k]:.4f}): {seconds:.1f} s{note}, mean density "
                 f"{mean_den:.3g}, max streams {max_streams}"
                 f"{f', {saturated} above {STREAMS_CAP} (exact in the .over file)' if saturated else ''} | "
                 f"{n_done}/{self.ns} written"
                 + (f", ETA {_duration(eta)} (about {time.strftime('%H:%M', time.localtime(time.time() + eta))})"
                    if self.todo_left else ""))

    def close(self) -> None:
        for h in self.handles.values():
            h.close()
        if self.over is not None:
            self.over.close()
        self.done_f.close()

    def summary(self) -> None:
        n_done = int(np.count_nonzero(np.fromfile(self.out / PS.DONE, dtype=np.uint8)))
        t = self.times
        self.log(f"== {n_done}/{self.ns} slices written in {self.out}"
                 + (f"; {len(t)} this run, {_duration(sum(t))} ({sum(t) / len(t):.1f} s per slice)" if t else ""))


def run_point(args, combined, ics, geo, fields, out, cache, todo, log) -> int:
    """--method point: one request per slice (or per --rows-per-request rows) to the query server."""
    nv, nu = geo["nv"], geo["nu"]
    vel_grad = "velDiv" in fields
    rows = args.rows_per_request if 0 < args.rows_per_request < nv else nv
    from dtfelib import Estimator
    kw = dict(phase_space=True, periodic=True, mpc_unit=args.mpc_unit, lagrangian_input=str(ics) if ics else None,
              caustics="caustic" in fields, velocity_gradient=vel_grad, tessellation_cache=str(cache),
              run_mode=args.run_mode, padding=args.padding, verbose=1, progress=True, log_path=str(out / "server.log"),
              options=[] if args.no_vertex_mass else ["--ps-vertex-mass"])
    if args.partition:
        kw["partition"] = int(args.partition)
    if args.binary:
        kw["binary"] = str(args.binary.expanduser().resolve())
    log(f"   starting the query server on {combined.name} (the first start builds every partition into {cache}) ...")
    t0 = time.time()
    try:
        est = Estimator(str(combined), **kw)
    except Exception as e:
        log(f"!! the query server did not start: {e}")
        log(f"   its log: {out / 'server.log'}")
        return 1
    parts = f", {est.n_partitions} partitions ({est.resident} held in memory at once)" if est.n_partitions > 1 else ""
    log(f"   server ready in {_duration(time.time() - t0)}: {est.n_vertices:,} vertices{parts}")

    w_ax, u_ax, v_ax = PS.plane_axes(args.axis)
    u = PS.pixel_coords(geo["u0"], geo["u1"], nu)
    v = PS.pixel_coords(geo["v0"], geo["v1"], nv)
    pts = np.empty((nv * nu, 3), dtype=np.float64)
    pts[:, u_ax] = np.tile(u, nv)
    pts[:, v_ax] = np.repeat(v, nu)
    coords = geo["slice_coords"]
    wr = SliceWriter(out, fields, geo, todo, log)
    rc = 0
    try:
        for k in todo:
            t = time.time()
            pts[:, w_ax] = coords[k]
            saturated, den_sum, max_streams = 0, 0.0, 0
            for r0 in range(0, nv, rows):
                r1 = min(nv, r0 + rows)
                f = est(pts[r0 * nu: r1 * nu])
                if "streams" in fields:
                    big = np.flatnonzero(np.asarray(f.streams).reshape(-1) > STREAMS_CAP)
                    wr.write_overflow(k, r0 * nu + big, np.asarray(f.streams).reshape(-1)[big])
                    saturated += int(big.size)
                den_sum += float(f.density.sum())
                max_streams = max(max_streams, int(f.streams.max()))
                for n in fields:
                    wr.write_rows(n, k, r0, to_disk(n, f, r1 - r0, nu))
                del f
            wr.finish(k, time.time() - t, den_sum / (nv * nu), max_streams, saturated)
    except KeyboardInterrupt:
        log("stopped (Ctrl-C): the finished slices are kept; the same command goes on from the next one")
        rc = 130
    except Exception as e:
        log(f"!! stopped: {e}")
        log(f"   the finished slices are kept; the server's log: {out / 'server.log'}")
        rc = 1
    finally:
        wr.close()
        est.close()
    if rc == 0:
        wr.summary()
    return rc


def plan_gpu_split(prev: dict, share: float, total: int) -> str:
    """--gpu-split plan: the '--gpu-share list:' value for a run from the previous run's window tetrahedra per partition
    (prev: index -> count). Heaviest first (ties by index), each partition goes where the GPU's load stays nearest the
    share of the tetrahedra: GPU while its load over 'share' is at most the CPU's over the rest. A partition the previous
    run did not deposit has no count: it joins the GPU's list when the share is at least one half. A rule of the counts
    alone."""
    share = min(max(share, 0.0), 1.0)
    g = c = 0
    gpu = []
    for pi, n in sorted(prev.items(), key=lambda kv: (-kv[1], kv[0])):
        if share >= 1.0 or (share > 0.0 and g * (1.0 - share) <= c * share):
            gpu.append(pi)
            g += n
        else:
            c += n
    if share >= 0.5:
        gpu += [pi for pi in range(total) if pi not in prev]
    return "list:" + ",".join(str(pi) for pi in sorted(gpu))


def parse_gpu_split(line: str):
    """The program's 'partition deposit seconds' line -> {index: (device 'G'/'C', seconds, window tets or None)}."""
    m = re.search(r"partition deposit seconds[^:]*:\s*(.*)$", line)
    if not m:
        return None
    out = {}
    for tok in m.group(1).split():
        parts = tok.split(":")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1][:1] in "GC":
            out[int(parts[0])] = (parts[1][0], float(parts[1][1:]), int(parts[2]) if len(parts) > 2 else None)
    return out


def exact_command(args, binary: Path, combined: Path, ics, root: Path, fields: list, vgrid: list, window: list,
                  split, cache: Path, gpu_share: str | None = None) -> list:
    """One windowed exact run: the point method's server options (so the cached partitions match), the virtual grid,
    the window in box units, the grids the stored fields come from."""
    grids, switches = ["density_a"], []
    for n in fields:
        for o in EXACT_SOURCES[n][0]:
            dest = switches if o.startswith("--") else grids
            if o not in dest:
                dest.append(o)
    cmd = [str(binary), str(combined), str(root), "--input-format", "105", "--mpc-unit", repr(float(args.mpc_unit)),
           "--grid", *[str(v) for v in vgrid], "--periodic", "--padding", f"{args.padding:g}",
           "--grid-window", *[f"{c:.12g}" for pair in window for c in pair], "--field", *grids, "--exact", *switches]
    if not args.no_vertex_mass:
        cmd.append("--ps-vertex-mass")
    if ics:
        cmd += ["--ps-lagrangian-input", str(ics)]
    cmd += ["--run-mode", args.run_mode, "--tessellation-cache", str(cache)]
    if split:
        cmd += ["--partition", *[str(int(v)) for v in split]]
    if getattr(args, "max_concurrent", 0) > 0:
        cmd += ["--max-concurrent", str(int(args.max_concurrent))]
    if gpu_share:
        cmd += ["--gpu-share", gpu_share]
    return cmd + ["--verbose", "2"]


def read_window(root: Path, name: str, count: list, geo: dict, full: bool = False) -> np.ndarray:
    """Field 'name' of a window run as the stack stores it: (slices, nv, nu[, 3]) in the stack's dtype, the velocities
    in peculiar km/s as the point method's (dtfelib.Estimator: sqrt(a) on velocities, a on the dispersion). 'full':
    the stream counts uncapped, as uint32."""
    w_ax, u_ax, v_ax = PS.plane_axes(geo["axis"])
    sfx, exp = EXACT_SOURCES[name][1], EXACT_SOURCES[name][2]
    path = root.parent / f"{root.name}.{sfx}"
    comps = {"a_vel": 3, "a_velGrad": 9}.get(sfx, 1)
    n = int(np.prod(count)) * comps
    size = path.stat().st_size
    if size not in (4 * n, 8 * n):      # float32, or float64 from a DOUBLE=1 binary
        raise RuntimeError(f"{path.name} holds {size} bytes, not the window's {int(np.prod(count))} x {comps} values")
    raw = np.fromfile(path, dtype=np.float32 if size == 4 * n else np.float64)
    g = raw.reshape(tuple(count) + ((comps,) if comps > 1 else ()))
    g = np.transpose(g, (w_ax, v_ax, u_ax) + ((3,) if comps > 1 else ()))   # x y z -> (w, v, u)
    scale = (1.0 / (1.0 + geo["_redshift"])) ** exp if exp else 1.0
    dt = np.dtype(PS.FIELDS[name][1])
    if name == "density":
        out = g
    elif name == "streams":
        if full:
            return np.ascontiguousarray(np.minimum(np.rint(g), np.iinfo(np.uint32).max), dtype=np.uint32)
        out = np.minimum(np.rint(g), STREAMS_CAP)
    elif name == "caustic":
        out = np.rint(g).astype(np.int64) & 0xFF
    elif name == "velocity":
        out = g * np.float32(scale)
    elif name == "dispTrace":
        out = np.sqrt(np.maximum(g, 0.0) * np.float32(scale))
    elif name == "velDiv":      # the grid's [j*3+i] = dv_j/dx_i: the trace is entries 0, 4, 8
        out = (g[..., 0] + g[..., 4] + g[..., 8]) * np.float32(scale)
    else:
        raise KeyError(name)
    return np.ascontiguousarray(out, dtype=dt)


def favor_text(args) -> str:
    """The exact method's favor, as the plan and the log name it."""
    if args.favor == "accuracy":
        return "accuracy (every partition on the CPU, in double: the exact field to the output's rounding)"
    return (f"speed (GPU split {args.gpu_split}" + (f", share {args.gpu_share}" if args.gpu_split == "share" else "")
            + "; --favor accuracy keeps the CPU alone)")


def run_exact(args, combined, ics, head, geo, fields, out, cache, todo, log, vgrid, voff, k_run) -> int:
    """--method exact: windowed exact grid runs of PS-DTFE, k_run consecutive slices each."""
    binary = (args.binary or Path(__file__).resolve().parents[2] / "PS-DTFE").expanduser().resolve()
    if not binary.is_file():
        log(f"!! {binary} is not built (make PS-DTFE)")
        return 1
    split = (args.partition,) * 3 if args.partition else cached_split(cache, combined, ics)
    geo = dict(geo, _redshift=head["redshift"])
    w_ax, u_ax, v_ax = PS.plane_axes(geo["axis"])
    d = [head["box"] / n for n in vgrid]
    scratch = out / ".exact_run"
    runs = runs_of(todo, k_run)
    log(f"   {len(runs)} PS-DTFE run(s) of up to {k_run} slices on the virtual {vgrid[0]} x {vgrid[1]} x {vgrid[2]} grid, "
        + (f"partitions {split[0]} x {split[1]} x {split[2]} from {cache}" if split else
           f"the program's partitions (none of this snapshot in {cache} yet: the first run builds them)"))
    plog = open(out / "exact.log", "a")
    env = dict(os.environ)
    env.pop("CLICOLOR_FORCE", None)
    if args.cached_partition_gb > 0:        # (an explicit DTFE_CACHED_PARTITION_GB in the environment wins)
        env.setdefault("DTFE_CACHED_PARTITION_GB", f"{args.cached_partition_gb:g}")
    log(f"Favor: {favor_text(args)}")
    if args.max_concurrent != 1:            # several in flight: park early finishers in RAM, never on the disk
        env.setdefault("DTFE_MERGE_STAGE_GB", f"{EXACT_MERGE_PARK_GB:g}")
        env.setdefault("DTFE_MERGE_SPILL", "0")
    wr = SliceWriter(out, fields, geo, todo, log)
    # the GPU split: each run's, by its first slice ('list' replays it; 'tets' plans the next run's under 'plan')
    split_file = out / "gpu_split.json"
    try:
        splits = json.loads(split_file.read_text()) if split_file.exists() else {}
    except (OSError, ValueError):
        splits = {}
    rc = 0
    try:
        for run in runs:
            k0, k1 = run[0], run[-1] + 1
            gpu_share = None
            if args.gpu_split == "share" and args.gpu_share and args.gpu_share != "auto":
                gpu_share = args.gpu_share
            elif args.gpu_split == "live":
                gpu_share = "live"
            elif args.gpu_split == "plan":
                # the run just before this one in the stack (its slices end where these begin), if it was kept
                prev = next((v for v in splits.values() if v.get("k1") == k0 and v.get("tets")), None)
                if prev:
                    gpu_share = plan_gpu_split({int(i): n for i, n in prev["tets"].items()}, args.gpu_tet_share,
                                               int(prev.get("total", 0)))
            # the window, its edges inside the cells (the program snaps them outward to the cell edges)
            window = [[0.0, 0.0] for _ in range(3)]
            count = [0, 0, 0]
            for a, (c_lo, cells) in ((w_ax, (voff[w_ax] + k0, k1 - k0)), (u_ax, (voff[u_ax], geo["nu"])),
                                     (v_ax, (voff[v_ax], geo["nv"]))):
                inset = 0.25 if a == w_ax else 0.5
                window[a] = [(c_lo + inset) * d[a], (c_lo + cells - inset) * d[a]]
                count[a] = cells
            if scratch.exists():
                shutil.rmtree(scratch)
            scratch.mkdir()
            root = scratch / "w"
            cmd = exact_command(args, binary, combined, ics, root, fields, vgrid, window, split, cache, gpu_share)
            plog.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  slices {k0 + 1}..{k1} of {geo['slices']}\n"
                       + " ".join(cmd) + "\n")
            plog.flush()
            t = time.time()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                    bufsize=1, env=env)
            notes = {}
            for line in proc.stdout:
                plog.write(line)
                ls = line.strip()
                if "never reach the window" in ls:
                    m = re.search(r"(\d+) of (\d+) partitions never reach", ls)
                    if m:
                        notes["parts"] = f"{int(m.group(2)) - int(m.group(1))} of {m.group(2)} partitions"
                elif ls.startswith("peak memory (RSS)"):
                    notes["rss"] = ls.split(":", 1)[1].strip()
                elif "reading the particles after all" in ls:
                    notes["build"] = "partitions not cached: built and cached"
                elif "partition deposit seconds" in ls:
                    notes["parts_split"] = parse_gpu_split(ls)
                elif "replays it" in ls:
                    m = re.search(r"'--gpu-share (list:[0-9,]*)' replays it", ls)
                    if m:
                        notes["list"] = m.group(1)
            rc_run = proc.wait()
            plog.flush()
            if rc_run != 0:
                raise RuntimeError(f"PS-DTFE failed ({rc_run}) on slices {k0 + 1}..{k1}; its log: {out / 'exact.log'}")
            run_s = time.time() - t
            stm = read_window(root, "streams", count, geo, full=True)     # the exact counts (uint32)
            data = {n: (np.minimum(stm, STREAMS_CAP).astype(PS.FIELDS[n][1]) if n == "streams"
                        else read_window(root, n, count, geo)) for n in fields}
            den = data["density"] if "density" in data else read_window(root, "density", count, geo)
            log(f"   run of slices {k0 + 1}..{k1}: {run_s:.1f} s"
                + "".join(f", {notes[k]}" for k in ("parts", "build") if k in notes)
                + (f", peak memory {notes['rss']}" if "rss" in notes else ""))
            ps_split = notes.get("parts_split") or {}
            if ps_split:
                tets = {pi: v[2] for pi, v in ps_split.items() if v[2] is not None}
                n_g = sum(n for pi, n in tets.items() if ps_split[pi][0] == "G")
                s_g = sum(v[1] for v in ps_split.values() if v[0] == "G")
                s_c = sum(v[1] for v in ps_split.values() if v[0] == "C")
                total = int(re.search(r"of (\d+)", notes.get("parts", "")).group(1)) if "parts" in notes else 0
                splits[str(k0)] = {"k0": k0, "k1": k1, "mode": args.gpu_split, "asked": gpu_share or "",
                                   "list": notes.get("list", ""), "total": total, "tets": {str(i): n for i, n in tets.items()},
                                   "seconds": {str(i): v[1] for i, v in ps_split.items()}, "run_s": round(run_s, 2)}
                tmp = split_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(splits, indent=1, sort_keys=True))
                tmp.replace(split_file)
                n_all = sum(tets.values())
                log(f"   GPU split ({args.gpu_split}{', planned' if gpu_share and gpu_share.startswith('list:') else ''}): "
                    f"{sum(1 for v in ps_split.values() if v[0] == 'G')} of {len(ps_split)} partitions on the GPU"
                    + (f", {n_g / n_all:.2f} of the window's tetrahedra" if n_all else "")
                    + f"; deposits {s_g:.0f} s GPU, {s_c:.0f} s CPU")
            for i, k in enumerate(range(k0, k1)):
                for n in fields:
                    wr.write_rows(n, k, 0, data[n][i])
                saturated = 0
                if "streams" in fields:
                    big = np.flatnonzero(stm[i].reshape(-1) > STREAMS_CAP)
                    wr.write_overflow(k, big, stm[i].reshape(-1)[big])
                    saturated = int(big.size)
                wr.finish(k, run_s / (k1 - k0), float(den[i].mean(dtype=np.float64)), int(stm[i].max()), saturated,
                          note=" (its run's share)")
            del data, den, stm
            shutil.rmtree(scratch, ignore_errors=True)
    except KeyboardInterrupt:
        log("stopped (Ctrl-C): the finished slices are kept; the same command goes on from the next one")
        rc = 130
    except Exception as e:
        log(f"!! stopped: {e}")
        log(f"   the finished slices are kept; the program's log: {out / 'exact.log'}")
        rc = 1
    finally:
        wr.close()
        plog.close()
        if rc != 0 and scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
    if rc == 0:
        wr.summary()
    return rc


if __name__ == "__main__":
    sys.exit(main())
