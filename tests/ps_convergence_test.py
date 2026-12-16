#!/usr/bin/env python3
"""PS-DTFE convergence test: single-stream density profile vs the analytic Zel'dovich solution. Uses the volume-
averaged density_a (--subsamples 3), which converges; the plain field carries per-tetrahedron noise."""

import argparse
import functools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# the suites' temp root, as the shell suites use it: $LAMINA_TEST_TMP, else ${TMPDIR:-/tmp}/dtfe-tests
TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"),
                   "ps_convergence_test")

GRID = 96
BOX = 100.0
AMP = 1.8
SEED = 42
JITTER = 0.02
NSUB = 3
N_SERIES = [16, 24, 32, 48]
FINEST_TOL = 0.008


from ps_test_helpers import make_cmd, binary as test_binary, require, REAL, PRECISION


from ps_test_helpers import run as _run

run = functools.partial(_run, echo=None, quiet=True)   # the generators' stdout stays out of the log


def analytic_single_stream_profile(x, amp):
    q = np.linspace(0.0, 1.0, 400000)
    xb = q + amp / (2 * np.pi) * np.sin(2 * np.pi * q)
    jac = 1.0 + amp * np.cos(2 * np.pi * q)
    ss = jac > 0.0
    xs = np.mod(xb[ss], 1.0)
    rho = 1.0 / jac[ss]
    order = np.argsort(xs)
    return np.interp(x, xs[order], rho[order])


def single_stream_error(den_path, grid, amp):
    d = np.fromfile(den_path, dtype=REAL).astype(np.float64).reshape(grid, grid, grid)
    prof = d.mean(axis=(1, 2)) / d.mean()
    x = (np.arange(grid) + 0.5) / grid
    ana = analytic_single_stream_profile(x, amp)
    sel = ((x > 0.05) & (x < 0.35)) | ((x > 0.65) & (x < 0.95))
    return float(np.mean(np.abs(prof[sel] - ana[sel])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    binary = test_binary("PS-DTFE")

    print("=" * 60)
    print(f" PS-DTFE convergence test (Tier 4.4)  precision={PRECISION}")
    print(f"   grid={GRID}^3  box={BOX} Mpc  AMP={AMP}  N series={N_SERIES}")
    print("=" * 60)

    if not args.no_build and make_cmd():
        run(make_cmd())
    require(binary)

    errors = []
    for n in N_SERIES:
        snap = os.path.join(TMP, f"ps_conv_{n}.hdf5")
        out = os.path.join(TMP, f"ps_conv_{n}_out")
        run([sys.executable, os.path.join(HERE, "generate_ps_test_data.py"),
             "--out", snap, "--n", str(n), "--box", str(BOX), "--amplitude-factor", str(AMP),
             "--jitter-frac", str(JITTER), "--seed", str(SEED)])
        run([binary, snap, out, "--grid", str(GRID), "--periodic",
             "--subsamples", str(NSUB), "--field", "density_a",
             "--input-format", "105", "--mpc-unit", "1", "--verbose", "0"], log=out + ".log")
        err = single_stream_error(out + ".a_den", GRID, AMP)
        errors.append(err)
        print(f"  N={n:>3}^3 ({n**3:>8} particles):  single-stream density_a L1 error = {err:.4f}")

    fails = []
    if errors[-1] > 0.6 * errors[0]:
        fails.append(f"insufficient convergence: finest {errors[-1]:.4f} not < 0.6 * coarsest {errors[0]:.4f}")
    if errors[-1] > FINEST_TOL:
        fails.append(f"finest-N error {errors[-1]:.4f} exceeds {FINEST_TOL} (estimator noise floor)")

    print("-" * 60)
    if fails:
        print("RESULT: FAIL")
        for f in fails:
            print("  - " + f)
        return 1
    print(f"RESULT: PASS  (single-stream density converges: {errors[0]:.4f} -> {errors[-1]:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
