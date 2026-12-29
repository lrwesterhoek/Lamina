"""lamina multistream (src/analysis/tools/tool_multistream.cc, sheet_count.cc): the share of the volume with three streams or more,
counted at points, against NumPy, which looks for every tetrahedron around every point.
  * a wave along one axis: the streams at a point are the lattice's steps that cover it.
  * waves along three axes on a lattice, and from a glass: every tetrahedron of the sheet.
  * '--spacing': every second particle a side gives what a box with those alone gives, and a step in between the nearest planes.
  * more points: the same share within its error.
  * another order in the file, first ID, order of the axes in the ID, length unit of the start, and 1 or 4 threads: the same.
  * a lattice whose IDs run tile by tile, half a step off the corner: the same as with plain IDs.
  * with voids; refusals; plot_multistream.py draws the tables.
Usage:  python3 tests/py_lamina_multistream_test.py      (exit 0 = pass; needs ./lamina, h5py, numpy)"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok as check, setup, summary

TMP = Path(setup("lamina_multistream_"))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)

N, BOX, G = 16, 48.0, 32
PLACE = np.array([0.7, 0.9, 0.6])                              # of the point in its cell
PATHS = [[0, a, b, 7] for a, b in ((4, 6), (4, 5), (2, 6), (2, 3), (1, 5), (1, 3))]


def sites(n):
    return np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).astype(float)


def streams(move, g=G):
    """The streams at the g^3 points, for the displacements (n, n, n, 3) of the sites in boxes: tetrahedron by tetrahedron."""
    n = len(move)
    count, q = np.zeros((g,) * 3, int), sites(n)               # (every site beside its neighbours, however far it has moved)
    corner = [(q + b) / n + np.roll(move, -np.array(b), (0, 1, 2)) for b in np.ndindex(2, 2, 2)]
    for path in PATHS:
        for v in np.stack([corner[c].reshape(-1, 3) for c in path], 1) * g - PLACE:
            lo, hi = np.ceil(v.min(0)).astype(int), np.floor(v.max(0)).astype(int)
            if (lo > hi).any():
                continue
            p = np.stack(np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
            edges = (v[1:] - v[0]).T
            if abs(np.linalg.det(edges)) < 1e-14:
                continue
            w = np.linalg.solve(edges, (p - v[0]).T)
            np.add.at(count, tuple((p[(w >= 0).all(0) & (w.sum(0) <= 1)] % g).T), 1)
    return count


def write(path, x, ids=None, box=BOX, order=None, redshift=0.0):
    o = np.arange(len(x)) if order is None else order
    with h5py.File(path, "w") as f:
        f.create_group("Header").attrs.update(BoxSize=box, Redshift=redshift)
        f["PartType1/Coordinates"] = np.mod(x[o], box)
        f["PartType1/ParticleIDs"] = (np.arange(1, len(x) + 1) if ids is None else ids)[o].astype(np.uint64)
    return path


def output(name, density=None, redshift=0.0):
    """The files of an output: its density and the settings that Lamina reads beside it."""
    root = TMP / name
    (np.ones((G,) * 3) if density is None else density).astype(np.float32).tofile(f"{root}.a_den")
    root.with_name(name + ".gui.json").write_text(json.dumps(dict(input_file=str(TMP / "none.hdf5"), dim=3, periodic=True, estimator="ps", mpc_unit=1.0,
                                                                  redshift=redshift, box_mpc=[0, BOX] * 3)))
    return root


def run(root, snap, ics, *more, threads=None):
    env = dict(os.environ, **({"OMP_NUM_THREADS": str(threads)} if threads else {}))
    p = subprocess.run([str(LAMINA), "multistream", str(root), "--snapshot", str(snap), "--ics", str(ics), *map(str, more)], capture_output=True, text=True,
                       env=env)
    return p.returncode, p.stdout + p.stderr


def measured(root, *files, more=(), grid=G, threads=None, table=TMP / "t.h5"):
    Path(table).unlink(missing_ok=True)
    rc, log = run(root, *files, "--grid", grid, "-o", table, *more, threads=threads)
    if rc:
        print(log)
        return None
    with h5py.File(table) as t:
        return {**{k: d[()] for k, d in t.items()}, **{"@" + k: v for k, v in t.attrs.items()}, "log": log}


def same(t, want):
    """Whether a table holds these counts at the points."""
    g = len(want)
    b = (want >= 3).reshape(8, g // 8, 8, g // 8, 8, g // 8).mean((1, 3, 5))
    return t is not None and np.array_equal(t["streams_slice"], want[:, :, g // 2]) and np.allclose(t["volume_fraction"], [(want >= k).mean() for k in t["streams"]]) \
        and np.allclose(t["block_fraction"], b) and np.isclose(t["@mean_streams"], want.mean())


def wave(q, axis, depth, phase=0.3, n=N):
    """A displacement along one axis, in spacings, whose steepest slope is -depth."""
    k = 2 * np.pi / n
    return -depth / k * np.sin(k * (q[..., axis] - phase))


def three_waves(q):
    """Two of them in the box along each axis, bent by three more: neighbours stay well within half a box of each other."""
    return np.stack([wave(q, a, 2.6 - 0.2 * a, 0.3 + a, N / 2) + 0.4 * wave(q[..., ::-1], a, 1.3, 2.0, N / 2) for a in range(3)], -1)


# ---- one wave: the lattice's steps that cover a point ----
root, start = output("box"), write(TMP / "ics.hdf5", sites(N).reshape(-1, 3) * BOX / N)
move = np.zeros((N,) * 3 + (3,))
move[..., 0] = wave(sites(N), 0, 3.0)
at = (np.arange(N + 1) + move[np.arange(N + 1) % N, 0, 0, 0]) / N
point = (np.arange(G) + PLACE[0]) / G
cover = sum((np.minimum(at[1:], at[:-1])[:, None] <= point + s) & (point + s < np.maximum(at[1:], at[:-1])[:, None]) for s in (-1, 0, 1)).sum(0)
t = measured(root, write(TMP / "one.hdf5", (sites(N) + move).reshape(-1, 3) * BOX / N), start)
check("one wave: the streams are the steps of the lattice over the point", same(t, np.broadcast_to(cover[:, None, None], (G,) * 3)) and set(cover) == {1, 3},
      "" if t is None else f"{t['streams_slice'][:, 0]} for {cover}")

# ---- waves along three axes ----
move = three_waves(sites(N))
x = (sites(N) + move).reshape(-1, 3) * BOX / N
snap, want = write(TMP / "now.hdf5", x), streams(move / N)
t = measured(root, snap, start)
check("three waves: every tetrahedron of the sheet", same(t, want) and (want % 2 == 1).all() and want.max() >= 7 and t["@from_lattice"] == 1 and t["@folded_at_start"] == 0,
      "" if t is None else f"{t['volume_fraction'][:4]} for {[(want >= k).mean() for k in (3, 5, 7, 9)]}")
half = np.concatenate([(want[i::2, j::2, k::2] >= 3).mean(keepdims=True).ravel() for i in (0, 1) for j in (0, 1) for k in (0, 1)])
parts = t["block_fraction"].ravel()
check("its two errors: the scatter of the interleaved points and of the parts of the box", np.isclose(t["@points_error"], half.std(ddof=1) / 8 ** 0.5)
      and np.isclose(t["@box_error"], parts.std(ddof=1) / 512 ** 0.5))
fine = measured(root, snap, start, grid=4 * G)
check("64 times more points: the same share", fine is not None and abs(fine["volume_fraction"][0] - t["volume_fraction"][0]) < 4 * t["@points_error"] and fine["@points_error"] < t["@points_error"] / 3,
      "" if fine is None else f"{fine['volume_fraction'][0]} +- {fine['@points_error']} for {t['volume_fraction'][0]} +- {t['@points_error']}")

# ---- fewer particles ----
few = measured(root, snap, start, more=("--spacing", 2 * BOX / N))
check("--spacing: every second particle along each axis", same(few, streams(move[::2, ::2, ::2] / N)) and few["@sites"] == N // 2 and np.isclose(few["@own_spacing_mpc"], BOX / N))
near = np.rint(np.arange(11) * N / 11).astype(int)
between = move[np.ix_(near, near, near)] / N + (np.stack(np.meshgrid(near, near, near, indexing="ij"), -1) / N - sites(11) / 11)
few = measured(root, snap, start, more=("--spacing", BOX / 11))
check("--spacing between the particles' own: the planes nearest to it", same(few, streams(between)))

# ---- what must not matter ----
rng = np.random.default_rng(2)
other = np.arange(N ** 3).reshape((N,) * 3).transpose(2, 0, 1).ravel() + 5_000_000_000            # (an ID that counts along another axis first)
moved = write(TMP / "other.hdf5", x, ids=other, order=rng.permutation(N ** 3))
kpc = write(TMP / "kpc.hdf5", sites(N).reshape(-1, 3) * 1000 / N * BOX, ids=other, box=1000 * BOX, order=rng.permutation(N ** 3))
t = measured(root, moved, kpc, threads=1)
check("another order, first ID, order of the axes, length unit of the start and 1 thread: the same", same(t, want) and t["@from_lattice"] == 1)
check("4 threads: the same", same(measured(root, snap, start, threads=4), want))
q = sites(N).astype(int)
tiled = ((q // 4) @ [16, 4, 1] * 64 + (q % 4) @ [16, 4, 1]).ravel() + 1
jitter = rng.normal(size=(N ** 3, 3)) * 0.4 * BOX / N           # (a start has moved already: here to well beyond its cells)
plain, tiles = ([write(TMP / f"{name}_{k}.hdf5", x0 + 0.5 * BOX / N, ids=i, redshift=0.7) for k, x0 in (("ics", sites(N).reshape(-1, 3) * BOX / N + jitter), ("now", x))]
                for name, i in (("plain", None), ("tiled", tiled)))
t, by_id = measured(root, tiles[1], tiles[0]), measured(root, plain[1], plain[0], table=TMP / "plain.h5")
check("IDs that run tile by tile, half a step off the corner: a lattice, and the same streams", by_id is not None and same(t, streams(move / N + 0.5 / N))
      and same(by_id, streams(move / N + 0.5 / N)) and t["@from_lattice"] == by_id["@from_lattice"] == 1)
five, by_id = (measured(root, *f[::-1], more=("--spacing", BOX / 5), table=TMP / "five.h5") for f in (tiles, plain))
check("the same with fewer of them", five is not None and by_id is not None and np.array_equal(five["streams_slice"], by_id["streams_slice"]) and five["@sites"] == 5)
check("the redshift is that of the snapshot counted", t is not None and t["@redshift"] == 0.7)

# ---- a glass ----
M = 10
glass = sites(N).reshape(-1, 3) + 0.5 + rng.normal(size=(N ** 3, 3)) * 0.3
mixed, bent = rng.permutation(N ** 3), 0.6 * three_waves(glass)
g0, g1 = write(TMP / "glass0.hdf5", glass * BOX / N, ids=mixed), write(TMP / "glass1.hdf5", (glass + bent) * BOX / N, ids=mixed)
cube = np.mod(np.rint(glass / N * M), M).astype(int) @ [M * M, M, 1]
near = np.zeros(M ** 3, int)
for s in range(M ** 3):                                        # the nearest of those in the cube around the site, of all where that is empty
    here = np.flatnonzero(cube == s) if (cube == s).any() else np.arange(N ** 3)
    e = glass[here] / N * M - [s // M ** 2, s // M % M, s % M]
    near[s] = here[np.argmin(((e - M * np.rint(e / M)) ** 2).sum(1))]
off = glass[near] / N - sites(M).reshape(-1, 3) / M
off -= np.rint(off)
want = streams((off + bent[near] / N).reshape((M,) * 3 + (3,)))
t = measured(root, g1, g0, more=("--spacing", BOX / M))
check("a glass: the sheet through the particles that started nearest to the sites", same(t, want) and t["@from_lattice"] == 0 and "glass" in t["log"],
      "" if t is None else f"{t['volume_fraction'][:4]} for {[(want >= k).mean() for k in (3, 5, 7, 9)]}")
check("what the glass itself has folded", np.isclose(t["@folded_at_start"], (streams(off.reshape((M,) * 3 + (3,))) >= 3).mean()))
t, own = measured(root, g1, g0), measured(root, g1, g0, more=("--spacing", BOX / N), table=TMP / "own.h5")
check("a glass by itself: at three times its spacing; closer it warns", t is not None and t["@sites"] == round(N / 3) and "take a --spacing" not in t["log"] and own is not None
      and own["@sites"] == N and own["@folded_at_start"] > 0 and "take a --spacing" in own["log"])
small = write(TMP / "small.hdf5", (sites(14).reshape(-1, 3) + 0.5 + rng.normal(size=(14 ** 3, 3)) * 0.25) * BOX / 14, ids=rng.permutation(14 ** 3))
t = measured(root, small, small)
check("a small glass: no warning about the sites it chose, 2.8 of its spacings apart", t is not None and t["@sites"] == 5 and "take a --spacing" not in t["log"])

# ---- voids ----
c = (sites(G) + 0.5) * BOX / G
r = np.min([np.linalg.norm((c - m + BOX / 2) % BOX - BOX / 2, axis=-1) for m in ((12, 12, 12), (36, 36, 34), (12, 36, 24), (36, 12, 40))], axis=0)
hollow = output("hollow", np.where(r < 5, 0.1 + 0.02 * r, 1.07), redshift=1.0)
v = measured(hollow, snap, start, more=("--voids", "--box-mpc", BOX, "--n-boot", 50), table=TMP / "voids.h5")
if check("voids: a run with a catalogue", v is not None and len(v["void_index"]) >= 1) is not False and v is not None:
    ok = np.isfinite(v["profile_mean"][0])
    check("voids: shares of the volume inside them and in every shell", v["void_inside"].shape == (len(v["void_index"]), 4, 1) and ((v["void_inside"] >= 0) & (v["void_inside"] <= 1)).all()
          and ok.any() and ((v["profile_mean"][0][ok] >= 0) & (v["profile_mean"][0][ok] <= 1)).all() and 0 < v["void_inside"].mean() < 1)
    measured(root, snap, start, more=("--spacing", 2 * BOX / N), table=TMP / "few.h5")
    def draw(*tables, names=()):
        p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_multistream.py"), "--table", *map(str, tables), *(["--name", *names] if names else []),
                            "--out", str(TMP / "figs")], capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
        return p.returncode, p.stdout + p.stderr[-600:], sorted(f.stem for f in (TMP / "figs").glob("*.png"))

    def copy(table, name, **attrs):
        (TMP / name).parent.mkdir(exist_ok=True)
        shutil.copy(TMP / table, TMP / name)
        with h5py.File(TMP / name, "a") as f:
            f.attrs.update(attrs)
        return TMP / name

    rc, log, drawn = draw(TMP / "t.h5", TMP / "few.h5", TMP / "voids.h5", names="aab")
    check("plot_multistream.py draws the tables, and names those that a figure leaves out", rc == 0 and drawn == ["against_spacing", "in_voids", "streams"]
          and "in_voids leaves out a, redshift 0.00, 9.6 Mpc; a, redshift 0.00, 6 Mpc" in log, log + str(drawn))
    rc, log, drawn = draw(copy("few.h5", "p/same.h5", redshift=-0.5, spacing_mpc=1.0), copy("few.h5", "q/same.h5", redshift=-0.3, spacing_mpc=1.01),
                          copy("few.h5", "q/other.h5", redshift=-0.3, spacing_mpc=1.3))
    check("against the redshift, past today too; the older figures go", rc == 0 and drawn == ["against_redshift", "against_spacing", "streams"]
          and "against_redshift leaves out q/other" in log, log + str(drawn))
    rc, log, drawn = draw(copy("few.h5", "p/same.h5", spacing_mpc=1.0, volume_fraction=0), copy("few.h5", "q/same.h5", spacing_mpc=1.01))
    check("one redshift and one spacing: the shares by name", rc == 0 and drawn == ["streams"] and "p/same: " in log and "; q/same: " in log, log + str(drawn))
    copy("voids.h5", "one.h5", voids_stacked=1)
    rc, log, drawn = draw(TMP / "one.h5")
    check("one void has no mean to draw", rc == 0 and drawn == ["streams"], log + str(drawn))
    sys.path[:0] = [str(REPO / "python"), str(REPO / "python/plot")]
    import plot_multistream as plot
    from dtfelib import lamina
    kept = []
    plot.style.finish = lambda fig, ax, path, *title, **_: kept.append((ax, [str(p) for p in title if p])) or Path(path).stem
    tables = [lamina.read_table(f) for f in (TMP / "voids.h5", TMP / "few.h5")]
    tables[0]["profile_lo"], tables[0]["profile_hi"] = np.full((2, 1, len(tables[0]["profile_x"])), np.nan)
    plot.in_voids(tables[:1], ["b"], "b", TMP)
    for z, d, share, t in zip((-0.5, 1.0), (1.31, 1.45), (0.2, 0.01), tables):
        t.update({"@redshift": z, "@spacing_mpc": d, "volume_fraction": np.array([share]), "@box_error": 0.09})
    plot.lines(tables, ["a", "a"], "@redshift", "a", TMP, "x", "", plot.style.redshift_axis)
    plot.lines(tables, ["a", "b"], "@spacing_mpc", "", TMP, "x", "", plot.spacing_axis)
    top, ends = kept[1][0].get_ylim()[1], sorted(kept[1][0].get_xlim())
    check("its axes hold every point with its error, without a band too; one line's name is in the title",
          kept[0][0].get_ylim()[1] >= np.nanmax(tables[0]["profile_mean"]) and top >= 0.29 and ends[0] < 0.5 and ends[1] > 2 and "b" in kept[0][1] and "a" in kept[1][1]
          and [v.get_text() for v in kept[2][0].get_xticklabels()] == ["1.31", "1.45"], str([(k[0].get_ylim(), k[1]) for k in kept]))
    check("its names: folders only where they tell files apart, the redshift where a name is there twice",
          plot.file_names([Path("/x/p/same.h5"), Path("/x/q/same.h5")]) == ["p/same", "q/same"] and plot.file_names([Path("/x/b_0.66"), Path("/x/b_0.33")]) == ["b_0.66", "b_0.33"]
          and plot.file_names([Path("/x/s.h5"), Path("/x/s.hdf5")]) == ["s.h5", "s.hdf5"] and len(set(plot.told_apart(tables, ["a", "a"]))) == 2 and len({plot.look(i) for i in range(16)}) == 4)

other = [write(TMP / f"other_{i}.hdf5", 2 * y, box=2 * BOX) for i, y in enumerate((x, sites(N).reshape(-1, 3) * BOX / N))]
logs = [run(root, *files) for files in ((snap, start), (write(TMP / "x_kpc.hdf5", 1000 * x, box=1000 * BOX), start), other)]
check("a snapshot of another box than the output's: said", all(rc == 0 for rc, _ in logs) and ["the output's" in log for _, log in logs] == [False, False, True]
      and f"is {2 * BOX:.4g} Mpc, the output's {BOX:.4g}" in logs[2][1], logs[2][1][-300:])

# ---- refusals ----
less = write(TMP / "half.hdf5", sites(N).reshape(-1, 3)[::2] * BOX / N)
clump = write(TMP / "clump.hdf5", rng.random((N ** 3, 3)) * BOX / 3)
later = write(TMP / "later.hdf5", rng.random((N ** 3, 3)) * np.where(np.arange(N ** 3) % 2, BOX, BOX / 2)[:, None])      # (half of it in an eighth)
for label, files, more, word in (("another number of particles", (snap, less), (), "different particles"),
                                 ("an ID that is there twice", (write(TMP / "twice.hdf5", x, ids=np.arange(1, N ** 3 + 1) - (np.arange(N ** 3) == 7)), start), (), "twice"),
                                 ("IDs with gaps", (write(TMP / "gaps.hdf5", x, ids=2 * np.arange(N ** 3)), start), (), "consecutive"),
                                 ("a start that does not fill the box", (snap, clump), (), "evenly"), ("a later snapshot for a start", (snap, later), (), "evenly"),
                                 ("a spacing below the particles'", (snap, start), ("--spacing", 0.7 * BOX / N), "fewer particles"),
                                 ("no start", (snap, TMP / "nothing.hdf5"), (), "")):
    rc, log = run(root, *files, *more)
    check(f"refused: {label}", rc == 1 and word in log, log[-300:])
for more in (("--grid", 30), ("--spacing", -1), ("--voids",)):
    rc, log = run(root, snap, start, *more)
    check(f"refused: {' '.join(map(str, more))}", rc == 2 and "error" in log, log[-300:])
side = Path(f"{root}.gui.json")
side.write_text(json.dumps(dict(json.loads(side.read_text()), periodic=False)))
rc, log = run(root, snap, start)
check("refused: grids of a region, or without periodic edges", rc == 1 and "whole periodic box" in log, log[-300:])

sys.exit(summary())
