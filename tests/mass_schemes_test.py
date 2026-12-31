#!/usr/bin/env python3
"""NGP, CIC, TSC and PCS of ./DTFE and ./PS-DTFE (src/dtfe/mass_scheme_run.cc) against the B-splines written out in numpy, particle by
particle: density, velocity and scalars, of the whole box and of parts of it, also across its edges, in boxes that are periodic
and that are not, with equal and with own masses. The mass is all on the grid; the bytes are the same on 1, 4 and 12 threads,
and with a small memory budget, whatever becomes of the particle store.

Usage:  python3 tests/mass_schemes_test.py [--no-build]     (exit 0 = pass; needs h5py, numpy)"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

import _engine_boxes
from ps_test_helpers import DOUBLE, binary, make_cmd, require

TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "mass_schemes_test")
SCHEMES = {"ngp": 1, "cic": 2, "tsc": 3, "pcs": 4}
KIND = "<f8" if DOUBLE else "<f4"
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{': ' + detail if detail and (not ok or len(detail) < 100) else ''}", flush=True)


def spline(n, t):
    """The B-spline of n cells' width at the distance t (in cells) from its centre"""
    t = np.abs(t)
    if n == 1:
        return (t <= 0.5).astype(float)
    if n == 2:
        return np.maximum(0, 1 - t)
    if n == 3:
        return np.where(t < 0.5, 0.75 - t ** 2, np.where(t < 1.5, 0.5 * (1.5 - t) ** 2, 0))
    return np.where(t < 1, (4 - 6 * t ** 2 + 3 * t ** 3) / 6, np.where(t < 2, (2 - t) ** 3 / 6, 0))


def reference(box, n, cells, lo, side, periodic, extensive=False):
    """The grids of 'cells' over the box from lo to lo + side"""
    shares = []
    for d in range(3):
        centre = lo[d] + (np.arange(cells[d]) + 0.5) * side[d] / cells[d]
        w = np.zeros((len(box["x"]), cells[d]))
        for shift in range(-2, 3) if periodic else (0,):
            w += spline(n, (box["x"][:, d].astype(float)[:, None] + shift * box["side"][d] - centre) / (side[d] / cells[d]))
        shares.append(w)
    m = box["m"].astype(float)

    def put(q):
        return np.einsum("p,pi,pj,pk->ijk", q, *shares, optimize=["einsum_path", (0, 1), (0, 1), (0, 1)])
    mass, volume = put(m), np.prod(side) / np.prod(cells)
    mean = m.sum() / np.prod(box["side"])
    per = np.divide(1, mass, out=np.zeros_like(mass), where=mass > 0)
    s = box["s"].astype(float)
    return {"a_den": mass / volume / mean, "a_vel": np.stack([put(m * box["v"][:, d].astype(float)) * per for d in range(3)], -1),
            "a_scalar": put(s) / volume if extensive else put(m * s) * per}


def program(tag, box_file, *options, name="DTFE", kinds=("105",), **env):
    for f in os.listdir(TMP):
        if f.startswith(tag + "."):
            os.unlink(os.path.join(TMP, f))
    r = subprocess.run([os.path.abspath(binary(name)), os.path.join(TMP, box_file), os.path.join(TMP, tag), "--mpc-unit", "1", "--input-format", *kinds, *map(str, options)],
                       capture_output=True, text=True, env={**os.environ, "LAMINA_VERBOSE": "1", **env})
    return r.returncode, r.stdout + r.stderr


def of(tag, end, cells):
    return np.fromfile(os.path.join(TMP, f"{tag}.{end}"), KIND).reshape(*cells, -1).squeeze(-1 if end != "a_vel" else ()).astype(float)


def phase_space():
    print("\n>> PS-DTFE: the same loop")
    store = os.path.join(TMP, "store")
    os.makedirs(store)
    fields = ("--field", "density_a", "velocity_a", "scalar_a", "--scalar-dataset", "Tracer")
    edges = ["--box", *[0, _engine_boxes.SIDE] * 3, "--periodic", "--grid", 32]
    for kind in ("clumps", "zoom"):              # (equal masses; two of them)
        box = _engine_boxes.sheet(kind)
        if kind == "clumps":
            box["m"] = np.full(len(box["m"]), 1.0, "f4")
        _engine_boxes.write(os.path.join(TMP, "p.hdf5"), box)
        for scheme, n in SCHEMES.items():
            status, said = program("o", "p.hdf5", *fields, *edges, "--" + scheme, name="PS-DTFE", kinds=("105", "7", "6") if kind == "zoom" else ("105",), LAMINA_SWEEP_ONLY="1")
            want = reference(box, n, (32,) * 3, np.zeros(3), np.full(3, _engine_boxes.SIDE), True)
            off = {end: np.abs(of("o", end, (32,) * 3) - w).max() / np.sqrt(np.mean(w ** 2)) for end, w in want.items()} if status == 0 else {"no grid": 1}
            check(f"PS {scheme.upper()}, {kind}", max(off.values()) < 3e-6, said[-300:] if status else ", ".join(f"{end} {v:.0e}" for end, v in off.items()))
            total = of("o", "a_den", (32,) * 3).mean() if status == 0 else 0
            check("... all of the mass", abs(total - 1) < 1e-7, f"{total - 1:.0e}")

    # a run that could have its particles on disk takes them all at once
    box = _engine_boxes.sheet("folds", 40, 0.15)
    _engine_boxes.write(os.path.join(TMP, "p.hdf5"), box)
    fields = ("--field", "density_a", "velocity_a")
    want = reference(box, 2, (32,) * 3, np.zeros(3), np.full(3, _engine_boxes.SIDE), True)
    for more, env in (((), {}), (("--particle-store", store), dict(LAMINA_MEM_BUDGET_GB="0.08")), ((), dict(LAMINA_MEM_BUDGET_GB="0.004")), (("--interlace",), {})):
        label = " ".join([*more[:1], *(f"{k}={v}" for k, v in env.items())]) or "in memory"
        status, said = program("o", "p.hdf5", *fields, *edges, "--cic", *more, name="PS-DTFE", LAMINA_PARTICLE_STORE_KEEP_GB="0", **env)
        total = of("o", "a_den", (32,) * 3).mean() if status == 0 else 0
        off = np.abs(of("o", "a_den", (32,) * 3) - want["a_den"]).max() if status == 0 and "--interlace" not in more else 0
        check(f"PS CIC, {label}: every particle once", abs(total - 1) < 1e-7 and off < 1e-5, said[-300:] if status else f"{total - 1:.0e}, {off:.0e}")
        if "--particle-store" in more:
            check("... and why there is no store", "particle store: not used" in said and "goes through the whole list of them" in said, said[-600:])
    for more in (("--partition", 2, 2, 2), ("--resume",)):
        status, said = program("o", "p.hdf5", *fields, *edges, "--cic", *more, name="PS-DTFE")
        check(f"PS CIC, {more[0]}: an error", status == 1 and "leave '--partition' and '--resume' out" in said, said[-300:])
    status, said = program("o", "p.hdf5", "--field", "density_a", "dispersion_a", *edges, "--cic", name="PS-DTFE")
    check("PS CIC, 'dispersion_a': no grid of zeros, and said", status == 0 and "makes no velocity dispersion" in said and not [f for f in os.listdir(TMP) if f.startswith("o.a_velDisp")], said[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    if not ap.parse_args().no_build:
        subprocess.run([*make_cmd(), "DTFE", "PS-DTFE"], check=True, stdout=subprocess.DEVNULL)
    require(binary("DTFE"))
    require(binary("PS-DTFE"))
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("=" * 60 + "\n NGP, CIC, TSC and PCS\n" + "=" * 60)
    fields = ("--field", "density_a", "velocity_a", "scalar_a", "--scalar-dataset", "Tracer")
    rng = np.random.default_rng(5)
    side = np.array([100.0, 100.0, 40.0])
    x = np.concatenate([side * rng.random((3000, 3)), (np.array([99.0, 1.0, 20.0]) + 2 * rng.normal(size=(1000, 3))) % side])
    box = _engine_boxes.clean(dict(x=x, v=100 * rng.normal(size=(4000, 3)) + 50, s=3 + rng.random(4000), m=0.5 + rng.random(4000), side=side))
    _engine_boxes.write(os.path.join(TMP, "b.hdf5"), box)
    edges = ["--box", *[v for d in range(3) for v in (0, side[d])]]
    parts = {"the whole box": ((20, 16, 9), None), "a part": ((10, 7, 5), ((0.25, 0.75), (0.125, 0.5), (0.5, 0.875))), "a part across the edges": ((12, 9, 8), ((-0.3125, 0.3125), (0.8125, 1.25), (-0.1875, 0.625))),
             "a grid of 1 x 2 x 3 cells": ((1, 2, 3), None), "more than the box": ((15, 5, 4), ((-0.25, 1.25), (0, 1), (0, 1)))}
    for scheme, n in SCHEMES.items():
        for periodic in (True, False):
            for name, (cells, part) in parts.items():
                if not periodic and name in ("a part across the edges", "more than the box"):
                    continue
                lo, wide = (np.zeros(3), side) if part is None else (side * [a for a, _ in part], side * [b - a for a, b in part])
                options = [*fields, *edges, "--grid", *cells, "--" + scheme, *(["--periodic"] if periodic else []), *([] if part is None else ["--region", *[v for ab in part for v in ab]])]
                label = f"{scheme.upper()}, {name}{'' if periodic else ', not periodic'}"
                status, said = program("o", "b.hdf5", *options, LAMINA_SWEEP_ONLY="1")
                if status:
                    check(label, False, said[-500:])
                    continue
                want = reference(box, n, cells, lo, wide, periodic)
                # (a particle within a float's rounding of the border of two cells may be counted in either: NGP alone jumps there)
                off = {end: np.abs(of("o", end, cells) - w).max() / np.sqrt(np.mean(w ** 2)) for end, w in want.items()}
                check(label, max(off.values()) < 3e-6, ", ".join(f"{end} {v:.0e}" for end, v in off.items()))
                if periodic and part is None:
                    total = of("o", "a_den", cells).mean()
                    check("... all of the mass is on it", abs(total - 1) < 1e-7, f"{total - 1:.0e}")
        status, said = program("o", "b.hdf5", *fields, *edges, "--grid", 20, 16, 9, "--periodic", "--" + scheme, "--scalars-extensive")
        want = reference(box, n, (20, 16, 9), np.zeros(3), side, True, extensive=True)["a_scalar"]
        got = of("o", "a_scalar", (20, 16, 9)) if status == 0 else want * 0
        total = got.sum() * np.prod(side) / got.size / box["s"].astype(float).sum()
        check(f"{scheme.upper()}, '--scalars-extensive': amounts per Mpc^3, all of them", np.abs(got - want).max() / np.sqrt(np.mean(want ** 2)) < 3e-6 and abs(total - 1) < 1e-7, said[-300:] if status else f"{total - 1:.0e}")

    print("\n>> threads, equal masses, a second pass")
    many = _engine_boxes.points("clumps")
    many["m"] = np.full(len(many["m"]), 0.7, "f4")
    _engine_boxes.write(os.path.join(TMP, "m.hdf5"), many)
    for scheme in SCHEMES:
        for more in ((), ("--interlace",), ("--region", -0.2, 0.55, 0.3, 0.7, 0.5, 1.4)):
            made = []
            for threads in (1, 4, 12):
                status, said = program("t", "m.hdf5", *fields, "--box", *[0, _engine_boxes.SIDE] * 3, "--grid", 48, "--periodic", "--" + scheme, *more, OMP_NUM_THREADS=str(threads))
                made.append([open(os.path.join(TMP, "t." + end), "rb").read() for end in ("a_den", "a_vel", "a_scalar")] if status == 0 else said[-300:])
            check(f"{scheme.upper()} {' '.join(map(str, more))}: 1, 4 and 12 threads, the same bytes", isinstance(made[0], list) and made[0] == made[1] == made[2], "" if isinstance(made[0], list) else made[0])
            if not more:
                total = np.frombuffer(made[0][0], KIND).astype(float).mean()
                check("... with equal masses all of the mass", abs(total - 1) < 1e-7, f"{total - 1:.0e}")

    print("\n>> a hair below the box's lower face")
    hair = _engine_boxes.clean(dict(x=side * rng.random((2000, 3)), v=100 * rng.normal(size=(2000, 3)), s=np.ones(2000), m=None, side=side))
    for d in range(3):
        hair["x"][500 * d:500 * d + 500, d] = -1e-20
    _engine_boxes.write(os.path.join(TMP, "h.hdf5"), hair)
    for scheme, n in SCHEMES.items():
        for name, part in (("the whole box", ()), ("two periods along each axis", ("--region", *[0, 2] * 3))):
            status, said = program("o", "h.hdf5", *fields[:3], *edges, "--grid", 20, 16, 8, "--periodic", "--" + scheme, *part)
            total = of("o", "a_den", (20, 16, 8)).mean() if status == 0 else 0
            check(f"{scheme.upper()}, {name}: all of the mass", abs(total - 1) < 1e-7, said[-300:] if status else f"{total - 1:.0e}")

    print("\n>> the memory")
    # (32 planes on each of 4 threads take 0.067 GB, 4 of them 0.008 GB)
    grids = 4 * 512 * 128 ** 2 * np.dtype(KIND).itemsize / 1e9
    budgets = ("8", f"{grids + 0.026:.3f}", "0.05")
    options = ("--field", "density_a", "velocity_a", "--box", *[0, _engine_boxes.SIDE] * 3, "--grid", 512, 128, 128, "--periodic", "--pcs")
    bytes_of = {}
    for budget in budgets:
        env = dict(LAMINA_MEM_BUDGET_GB=budget, OMP_NUM_THREADS="4")
        status, said = program("t", "m.hdf5", *options, "--auto-tune-report", **env)
        plan = dict(w.split("=") for w in said[said.index("AUTO-TUNE-REPORT"):].split()[1:]) if "AUTO-TUNE-REPORT" in said else {}
        fits = budget != "0.05"
        check(f"a budget of {budget} GB: {'planned within it' if fits else 'nothing fits, the least there is'}", plan.get("over_budget") == str(int(not fits)) and float(plan["predicted_gb"]) < grids + (0.036 if budget != "8" else 0.116), said[-300:])
        status, said = program("t", "m.hdf5", *options, **env)
        check("... a warning where it does not fit", status == 0 and ("expect swapping" in said) == (not fits), said[-600:])
        bytes_of[budget] = [open(os.path.join(TMP, "t." + end), "rb").read() for end in ("a_den", "a_vel")] if status == 0 else None
    check("the same bytes with each", bytes_of["8"] is not None and all(b == bytes_of["8"] for b in bytes_of.values()))

    phase_space()
    if failed:
        sys.exit(f"\n   {failed} check(s) failed")
    print("\n   all passed")


if __name__ == "__main__":
    main()
