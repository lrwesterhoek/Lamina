"""lamina stream-velocities (src/analysis/tools/tool_stream_velocities.cc): every stream at chosen points of a PS-DTFE output, on a sheet
folded once along x (three streams in half of the box, one in the rest, each half the mean density), where the density, the velocity
and the start of each stream are known.
  * the table and the printed lines: counts, densities, velocities, starts, the mean by mass and the dispersion.
  * points from a file as from the command line; refusals (outside the box, no snapshot, half a point).
  * plot_stream_velocities.py draws one figure per point.
Usage:  python3 tests/py_lamina_stream_velocities_test.py      (exit 0 = pass; needs ./lamina, ./PS-DTFE, h5py, numpy)"""
import json
import os
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok as check, setup, summary

TMP = Path(setup("lamina_streamvel_"))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
for program in (LAMINA, REPO / "PS-DTFE"):
    if not program.exists():
        print(f"SKIP: {program} not built")
        sys.exit(0)
try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)

N, BOX, UNIT = 32, 40.0, 0.5                    # the files' lengths are in units of 1 / UNIT Mpc
rng = np.random.default_rng(1)
q = (np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5 + rng.uniform(-0.05, 0.05, (N ** 3, 3))) * BOX / N
# the sheet: stretched to twice its length for q < 30, folded back over the last 20 Mpc of that beyond; moved back by 15 Mpc, so that
# nothing has gone further than half the box
x = q.copy()
x[:, 0] = np.where(q[:, 0] < 30, 2 * q[:, 0], 120 - 2 * q[:, 0]) - 15
v = np.stack([10 * q[:, 0] - 200, 3 * q[:, 1] + q[:, 0], np.full(N ** 3, 50.0)], -1)


def streams(p):
    """(starts, velocities) of the streams at p, for x at least 5 Mpc from the folds at x = 5 and 25."""
    a = (p[0] + 15) % BOX / 2
    first = [a, a + 20, 40 - a] if a < 10 else [a]
    s = np.array([[a, p[1], p[2]] for a in first])
    return s, np.stack([10 * s[:, 0] - 200, 3 * s[:, 1] + s[:, 0], np.full(len(s), 50.0)], -1)


def write(path, pos, name="Coordinates", **more):
    o = rng.permutation(N ** 3)
    with h5py.File(path, "w") as f:
        for k, val in (("BoxSize", BOX * UNIT), ("Time", 1.0), ("Redshift", 0.0), ("HubbleParam", 0.7), ("Omega0", 0.3), ("OmegaLambda", 0.7), ("NumFilesPerSnapshot", 1),
                       ("MassTable", np.array([0, 1.0, 0, 0, 0, 0])), ("NumPart_ThisFile", np.array([0, N ** 3, 0, 0, 0, 0], np.int32)),
                       ("NumPart_Total", np.array([0, N ** 3, 0, 0, 0, 0], np.uint32))):
            f.require_group("Header").attrs[k] = val
        f["PartType1/Coordinates"] = np.mod(pos, BOX)[o] * UNIT
        f["PartType1/Velocities"] = v[o]
        f["PartType1/ParticleIDs"] = np.arange(1, N ** 3 + 1, dtype=np.uint64)[o]
    return path


snap, ics = write(TMP / "snap.hdf5", x), write(TMP / "ics.hdf5", q)
root = TMP / "out"
np.ones((16,) * 3, np.float32).tofile(f"{root}.a_den")
Path(f"{root}.gui.json").write_text(json.dumps(dict(input_file=str(snap), input_type=105, lagrangian_file=str(ics), vertex_mass=False, dim=3, periodic=True, estimator="ps",
                                                    mpc_unit=UNIT, redshift=0.0, box_mpc=[0, BOX] * 3)))


def run(*args):
    p = subprocess.run([str(LAMINA), "stream-velocities", *map(str, args)], capture_output=True, text=True, cwd=TMP)
    return p.returncode, p.stdout, p.stderr


at = np.column_stack([np.concatenate([rng.uniform(31, 39, 12), rng.uniform(11, 19, 8)]), rng.uniform(6, 34, (20, 2))])
np.savetxt(TMP / "points.txt", at[1:], fmt="%.12g", header="x y z")
rc, text, log = run("out", "--at", *map(repr, at[0].tolist()), "--points", "points.txt", "-o", TMP / "t.h5", "--cache", TMP / "cache")
check("a run on a relative path", rc == 0, log[-600:])
if rc:
    sys.exit(summary())
with h5py.File(TMP / "t.h5") as f:
    t = {k: d[()] for k, d in f.items()}
off = t["offsets"]
check("three streams where the sheet lies over itself, one elsewhere", np.array_equal(t["streams"], [3] * 12 + [1] * 8) and np.array_equal(np.diff(off), t["streams"])
      and np.allclose(t["points"], at), str(t["streams"]))
worst = np.zeros(5)
for i, p in enumerate(at):
    rows = slice(off[i], off[i + 1])
    o = np.argsort(t["stream_start"][rows, 0])
    s, u = streams(p)
    k = np.argsort(s[:, 0])
    s, u = s[k], u[k]
    if len(o) != len(s):
        worst[:] = np.inf
        break
    rho = t["stream_density"][rows]
    w = np.full(len(s), 1 / len(s))
    m = w @ u
    c = (u - m).T @ ((u - m) * w[:, None])
    worst = np.maximum(worst, [np.abs(rho - 0.5).max(), np.abs(t["stream_start"][rows][o] - s).max(), np.abs(t["stream_velocity"][rows][o] - u).max(),
                               np.abs(t["velocity"][i] - m).max(), np.abs(t["dispersion"][i] - c[np.triu_indices(3)]).max()])
check("each stream's density, start and velocity; their mean and dispersion by mass", (worst < [2e-4, 2e-3, 2e-2, 2e-2, 2]).all(), str(worst))
check("the densities add up to that of the point", np.allclose([t["stream_density"][off[i]:off[i + 1]].sum() for i in range(20)], t["density"], rtol=1e-5))
head = [ln for ln in text.splitlines() if ln.startswith("(")]
check("the printed lines", len(head) == 20 and "3 streams, density 1.5" in head[0] and "1 stream, density 0.5" in head[-1] and len(text.splitlines()) == 20 + 20 + 44, text[:500])

for label, args, code, word in (("a point outside the box (in other units than Mpc)", ("out", "--at", 20000, 5, 5), 1, "outside the box of 40 Mpc"),
                                ("half a point", ("out", "--at", 5, 5), 2, "--at X Y Z"),
                                ("no such output", ("nothing", "--at", 5, 5, 5), 1, "no grids")):
    rc, _, log = run(*args)
    check(f"refused: {label}", rc == code and word in log, log[-300:])

p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_stream_velocities.py"), "--table", str(TMP / "t.h5"), "--axes", "x", "z", "--out", str(TMP / "figs")],
                   capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
check("plot_stream_velocities.py draws a figure per point", p.returncode == 0 and len(list((TMP / "figs").glob("point*.png"))) == 20, p.stderr[-600:])

sys.exit(summary())
