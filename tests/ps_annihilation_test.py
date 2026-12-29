#!/usr/bin/env python3
"""PS-DTFE '--ps-annihilation' (src/CGAL_triangulation/pair_sums.h: the mean of the density squared in every cell).
  A1  waves along x alone, whose streams are slabs of one density each: against the integral along x (1 to 5 streams), the
      Delaunay tessellation and lattice cells, cells pair by pair and from points, with the limit at folds and without
  A2  crossed waves (up to 27 streams): against the density at points spread as the mass is, found in Python
  A3  the same bytes with 1 and 3 threads; a window across the box's edges is that part of the whole box
  A4  curved cells: at least the density squared, that itself where one stream fills a cell evenly
  A5  the files it lists, the memory plan, refusals
Usage: tests/ps_annihilation_test.py [--no-build] [--binary PS-DTFE]"""

import argparse
import os
import re
import shutil
import subprocess
import sys

import h5py
import numpy as np

from ps_test_helpers import DOUBLE, binary, make_cmd, require, run

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "ps_annihilation_test")
BOX = 100.0
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def slabs(snap, cells, cap):
    """(<rho^2>, its part within one stream) of every cell along x, in mean densities squared, for a lattice displaced along x."""
    with h5py.File(snap, "r") as f:
        q = f["PartType1/InitialCoordinates"][:, 0].astype(float)
        x = f["PartType1/Coordinates"][:, 0].astype(float)
    planes = np.unique(q)
    at = np.array([x[q == p][0] for p in planes])
    at = planes + (at - planes + BOX / 2) % BOX - BOX / 2
    planes, at = np.append(planes, planes[0] + BOX), np.append(at, at[0] + BOX)
    lo, hi, rho = np.minimum(at[1:], at[:-1]), np.maximum(at[1:], at[:-1]), np.diff(planes) / np.abs(np.diff(at))
    edges = np.unique(np.concatenate([(np.concatenate([lo, hi]) + 1e-9) % BOX, np.linspace(0, BOX, cells + 1)]))
    mid, wide = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    inside = np.array([(lo + k * BOX < mid[:, None]) & (hi + k * BOX > mid[:, None]) for k in (-1, 0, 1)]).sum(0)
    total, same = (inside @ rho) ** 2, inside @ (rho * np.minimum(rho, cap))
    beyond = inside @ (rho * rho)                       # (the limit is on a stream with itself alone)
    cell = np.minimum((mid / BOX * cells).astype(int), cells - 1)
    mean = [np.bincount(cell, v * wide, cells) / (BOX / cells) for v in (total - beyond + same, same)]
    return mean[0], mean[1], int(inside.sum(1).max())


def at_points(snap, cap, count):
    """((<rho^2> of 6^3 blocks, its error), the same of one stream's part): the density at points that are spread as the mass is, the lattice's cubes
    in 6 tetrahedra each."""
    with h5py.File(snap, "r") as f:
        q, x = (f["PartType1"][name][:].astype(float) for name in ("InitialCoordinates", "Coordinates"))
    n = round(len(q) ** (1 / 3))
    at = q / BOX * n
    at -= np.angle(np.exp(2j * np.pi * at).mean(0)) / (2 * np.pi)
    site = np.rint(at).astype(int) % n
    lattice = np.empty((n, n, n, 3))
    lattice[tuple(site.T)] = q + (x - q + BOX / 2) % BOX - BOX / 2 - np.rint((at - site) / n) * BOX

    def corner(b):
        y = lattice
        for d in range(3):
            if b >> d & 1:
                y = np.roll(y, -1, d).copy()
                y[(slice(None),) * d + (-1,) + (slice(None),) * (2 - d) + (d,)] += BOX
        return y

    c = [corner(b).reshape(-1, 3) for b in range(8)]
    tets = np.concatenate([np.stack([c[b] for b in t], 1) for t in ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7))])
    rng = np.random.default_rng(3)
    det = np.abs(np.linalg.det(tets[:, 1:] - tets[:, :1]))
    of = np.arange(count) % len(tets)                  # (each tetrahedron has the same mass)
    w = np.diff(np.sort(rng.random((count, 3)), 1), axis=1, prepend=0)
    p = (tets[of, 0] + np.einsum("ij,ijk->ik", w, tets[of, 1:] - tets[of, :1])) % BOX
    one = (BOX / n) ** 3 / det[of]
    m = 20                                             # the points in m^3 bins, in their order
    key = np.ravel_multi_index(tuple(np.minimum((p / BOX * m).astype(int), m - 1).T), (m, m, m))
    order = np.argsort(key, kind="stable")
    p, one, first = p[order], one[order], np.searchsorted(key[order], np.arange(m ** 3 + 1))
    rho = np.zeros(count)
    for t, d in zip(tets, det):
        lo, hi = (np.floor(v / BOX * m).astype(int) for v in (t.min(0), t.max(0)))
        inverse = np.linalg.inv(t[1:] - t[0])
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                row = (i % m * m + j % m) * m
                for k0 in range(lo[2] // m, hi[2] // m + 1):         # (a run of bins along z, by periods)
                    a, b = first[row + max(lo[2] - k0 * m, 0)], first[row + min(hi[2] - k0 * m, m - 1) + 1]
                    if a == b:
                        continue
                    w = (p[a:b] + BOX * np.array([i // m, j // m, k0]) - t[0]) @ inverse
                    rho[a + np.flatnonzero((w.min(1) >= -1e-9) & (w.sum(1) <= 1 + 1e-9))] += (BOX / n) ** 3 / d
    block = np.ravel_multi_index(tuple(np.minimum((p / BOX * 6).astype(int), 5).T), (6, 6, 6))
    own = np.minimum(one, cap)
    return [(np.bincount(block, v, 216) * 216 / count, np.sqrt(np.bincount(block, v * v, 216)) * 216 / count) for v in (rho - one + own, own)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--binary", default=None)
    args = ap.parse_args()
    if DOUBLE:
        print("SKIP: --ps-annihilation is of the single-precision build")
        return
    ps = args.binary or binary("PS-DTFE")
    if not args.no_build and not args.binary:
        subprocess.run(make_cmd(), check=True, stdout=subprocess.DEVNULL)
    require(ps)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n PS-DTFE --ps-annihilation: the mean density squared\n" + "=" * 60)

    def snapshot(name, *options):
        path = os.path.join(TMP, name + ".hdf5")
        run([sys.executable, os.path.join(HERE, "generate_ps_test_data.py"), "--out", path, "--box", str(BOX), *map(str, options)], echo=None, quiet=True)
        return path

    def start(snap, tag, *options, **env):
        root = os.path.join(TMP, tag)
        p = subprocess.run([ps, snap, root, "--input-format", "105", "--mpc-unit", "1", "--periodic", *map(str, options)], capture_output=True, text=True,
                           env={**os.environ, **env})
        with open(root + ".log", "w") as f:
            f.write(p.stdout + p.stderr)
        return p

    def grids(snap, tag, *options, names=("a_annihilation", "a_annihilationSame"), **env):
        p = start(snap, tag, *(("--ps-annihilation",) if names[0] == "a_annihilation" else ("--field", "density_a", "--ps-no-diagnostics")), *options, **env)
        if p.returncode:
            print("\n".join("      | " + line for line in (p.stdout + p.stderr).splitlines()[-12:]))
            sys.exit(f"FAIL: the run {tag} failed")
        return [np.fromfile(os.path.join(TMP, f"{tag}.{e}"), np.float32).astype(float) for e in names]

    # A1
    sheet = snapshot("sheet", "--n", 16, "--amplitude-factor", 2.6, "--jitter-frac", 0)
    for tag, grid, cap, options in (("tets", (20, 6, 5), 1e5, ()), ("wide", (7, 2, 2), 1e5, ()), ("limit", (20, 6, 5), 1.5, ()),
                                    ("none", (20, 6, 5), 0, ()), ("cells", (20, 6, 5), 1e5, ("--ps-elements", "lattice-linear", "--ps-subdivide", 1))):
        total, same, streams = slabs(sheet, grid[0], cap or 1e300)
        a, b = (g.reshape(grid) for g in grids(sheet, "a1_" + tag, "--grid", *grid, "--ps-annihilation-cap", cap, "--ps-annihilation-error", 0.01, *options))
        off, own = np.abs(a / total[:, None, None] - 1), np.abs(b / same[:, None, None] - 1).max()
        paired = total > same * (1 + 1e-9)
        check(f"A1 {tag}: the slabs' signal", off[paired].max() < 0.06 and np.sqrt((off[paired] ** 2).mean()) < 0.015 and off[~paired].max() < 1e-5 and own < 1e-5
              and paired.any() and not paired.all(), f"up to {streams} streams, overlaps to {off[paired].max():.1e} (rms {np.sqrt((off[paired] ** 2).mean()):.1e}), "
              f"one stream to {off[~paired].max():.1e}, own streams to {own:.1e}")

    # A2
    waves = snapshot("waves", "--n", 12, "--crossed-waves", "--jitter-frac", 0.05)
    cap = 20.
    cube = ("--ps-elements", "lattice-linear", "--ps-subdivide", 1, "--grid", 24, 24, 24, "--ps-annihilation-error", 0.01, "--ps-annihilation-cap", cap)
    found = grids(waves, "a2", *cube)
    total, same = at_points(waves, cap, 400000)
    for name, grid, points in (("signal", found[0], total), ("one stream's part", found[1], same)):
        block = grid.reshape(6, 4, 6, 4, 6, 4).mean((1, 3, 5)).ravel()       # (blocks of 4 cells a side)
        pull = (block - points[0]) / np.maximum(points[1], 1e-6 * points[0])
        check(f"A2 crossed waves, the {name}", np.abs(pull).max() < 5 and abs(pull.mean()) < 0.35 and np.sqrt((pull ** 2).mean()) < 1.3,
              f"216 blocks against 400000 points: {np.sqrt((pull ** 2).mean()):.2f} sigma rms, {np.abs(pull).max():.1f} at most, {pull.mean():+.2f} on average; "
              f"the box's sum to {block.mean() / points[0].mean() - 1:+.1e}")
    whole = grids(waves, "a2_tets", "--grid", 24, 24, 24, "--ps-annihilation-cap", 0, "--ps-annihilation-error", 0.01)
    den = grids(waves, "a2_den", "--grid", 24, 24, 24, names=("a_den",))[0]
    check("A2 the Delaunay tessellation: never below the mean density squared", (whole[0] > 0.95 * den ** 2).all(),
          f"least {(whole[0] / den ** 2).min():.4f}")

    # (few particles on a fine grid: their tetrahedra are halved, and no half may be left out)
    few = snapshot("few", "--n", 12, "--crossed-waves", "--jitter-frac", 0.05)
    fine, coarse = (grids(few, f"a2_few{n}", "--grid", n, n, n, "--ps-annihilation-cap", 0, "--ps-annihilation-error", 0.01) for n in (48, 12))
    off = [np.abs(x.reshape(12, 4, 12, 4, 12, 4).mean((1, 3, 5)).ravel() / y - 1).max() for x, y in zip(fine, coarse)]
    check("A2 the average of 4^3 fine cells is a coarse one's", max(off) < 0.05, f"{off[0]:.1e}, {off[1]:.1e}")

    # A3
    for threads in (1, 3):
        g = grids(waves, f"a3_{threads}", "--grid", 24, 24, 24, "--ps-annihilation-cap", 0, "--ps-annihilation-error", 0.01, OMP_NUM_THREADS=str(threads))
        check(f"A3 the same bytes with {threads} thread(s)", all((x == y).all() for x, y in zip(g, whole)))
    side = BOX / 24
    part = grids(waves, "a3_window", "--grid", 24, 24, 24, "--ps-annihilation-cap", 0, "--ps-annihilation-error", 0.01, "--grid-window", -3 * side, 6 * side, 20 * side, 27 * side, 2 * side, 5 * side)
    cut = [g.reshape(24, 24, 24)[np.arange(-3, 6) % 24][:, np.arange(20, 27) % 24][:, :, 2:5].ravel() for g in whole]
    check("A3 a window across the box's edges", all(x.size == y.size and np.abs(x / y - 1).max() < 1e-6 for x, y in zip(part, cut)))

    # A4
    curved = ("--ps-elements", "quadratic", "--grid", 16, 16, 16)
    smooth = snapshot("smooth", "--n", 16, "--crossed-waves", "--amplitude-factor", 0.3, "--jitter-frac", 0)
    for name, snap in (("waves", waves), ("smooth", smooth)):
        a, b = grids(snap, f"a4_{name}", *curved)
        d = grids(snap, f"a4_{name}_den", *curved, names=("a_den",))[0]
        if name == "waves":
            check("A4 curved cells: never below the density squared", (a > 0.9 * d ** 2).all() and (a > 1.5 * b).any(),
                  f"least {(a / d ** 2).min():.4f}, mean {a.mean():.4g} against {(d ** 2).mean():.4g}")
        else:
            check("A4 one smooth stream: close to the density squared", (a == b).all() and (a > d ** 2 * (1 - 1e-5)).all() and (a / d ** 2).max() < 1.1, f"most {(a / d ** 2).max():.4f}")

    # A5
    p = start(waves, "a5_list", "--ps-annihilation", "--grid", 16, 16, 16, "--list-outputs")
    named = sorted(set(re.findall(r"^OUTPUT-PLAN \d+ \.(\w+)", p.stdout, re.M)))
    check("A5 the files it lists", p.returncode == 0 and named == ["a_annihilation", "a_annihilationSame"], " ".join(named))
    for way in ((), curved[:2]):
        p = start(waves, "a5_plan", "--ps-annihilation", "--grid", 16, 16, 16, *way, "--auto-tune-report")
        found = re.search(r"^AUTO-TUNE-REPORT .*predicted_gb=([\d.]+)", p.stdout + p.stderr, re.M)
        check(f"A5 the memory plan{' of curved cells' if way else ''}", p.returncode == 0 and found is not None and not os.path.exists(os.path.join(TMP, "a5_plan.a_annihilation")))
    for options in (("--field", "velocity_a"), ("--ps-map",), ("--ps-caustics",), ("--ps-halo-release", "0.5"), ("--ps-annihilation-error", "0"),
                    ("--ps-annihilation-error", "2"), ("--ps-annihilation-cap", "-1")):
        p = start(waves, "a5_no", "--ps-annihilation", "--grid", 8, 8, 8, *options)
        check(f"A5 refuses {' '.join(options)}", p.returncode != 0 and "--ps-annihilation" in p.stdout + p.stderr, "" if p.returncode else "it ran")
    print("-" * 60 + f"\nRESULT: {'PASS' if not failed else f'FAIL ({failed})'}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
