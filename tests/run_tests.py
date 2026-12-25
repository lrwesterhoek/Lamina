#!/usr/bin/env python3

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
# LAMINA_TEST_PRECISION=double runs the suite against ./DTFE-double (tests/precision.sh): its binary grid
# outputs are float64; the text outputs most tests read are precision-free
PRECISION = os.environ.get("LAMINA_TEST_PRECISION", "single")
DTFE_BIN = os.path.join(PROJECT_DIR, "DTFE-double" if PRECISION == "double" else "DTFE")
if sys.platform == "win32":
    # Windows starts no '#!' script: a stand-in ./DTFE (tests/run_tests_check.sh) runs through bash
    _subprocess_run = subprocess.run

    def _run_through_bash(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and os.path.isfile(cmd[0]):
            with open(cmd[0], "rb") as f:
                if f.read(2) == b"#!":
                    cmd = [shutil.which("bash") or "bash", str(cmd[0]).replace("\\", "/"), *cmd[1:]]
        return _subprocess_run(cmd, *args, **kwargs)

    subprocess.run = _run_through_bash
# The run mode and the device, as tests/lib.sh pins them for the shell suites: these tests were written for the
# program's earlier defaults (performance, and the CPU unless '--gpu'). Started by hand, the suite sets them here; a
# value the caller set (tests/ci_suite.sh exports lib.sh's) is kept.
os.environ.setdefault("LAMINA_RUN_MODE", "performance")
os.environ.setdefault("LAMINA_GPU", "0")
# LAMINA_TEST_REFERENCE_DIR: where the regression reference lives (default tests/reference, which CI uses too:
# see test_regression). A folder without one gets a reference written from the run, and the
# regression is then a SKIP, never a pass: it compared nothing (tests/run_tests_check.sh R3)
REFERENCE_DIR = os.environ.get("LAMINA_TEST_REFERENCE_DIR") or os.path.join(SCRIPT_DIR, "reference")
# LAMINA_TEST_REQUIRED=1 (ci_suite.sh's double stage, after building the pair): a missing binary or
# feature is a FAILURE, as with tests/lib.sh's skip_or_fail -- a green stage that ran no
# assertion is worth nothing
REQUIRED = os.environ.get("LAMINA_TEST_REQUIRED") == "1"

VERBOSE = False
PASSED = 0
FAILED = 0
SKIPPED = 0


def log(msg):
    if VERBOSE:
        print(f"  {msg}")


def write_text_input(filepath, particles, box):
    with open(filepath, "w") as f:
        f.write(f"{len(particles)}\n")
        f.write("  ".join(str(b) for b in box) + "\n")
        for p in particles:
            f.write("  ".join(str(v) for v in p) + "\n")


write_positions_input = write_text_input    # identical serialization (positions-only rows)


def read_density_output(filepath):
    values = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line:
                values.append(float(line))
    return values


def run_dtfe(input_file, output_file, grid_size, input_type=111,
             output_type=111, field="density", extra_args=None):
    cmd = [
        DTFE_BIN, input_file, output_file,
        "-i", str(input_type),
        "-o", str(output_type),
        "-g", str(grid_size),
        "-f", field,
        "--mpc-unit", "1",
    ]
    if extra_args:
        cmd.extend(extra_args)

    log(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    output = result.stdout + result.stderr
    if result.returncode != 0:
        log(f"DTFE failed with return code {result.returncode}")
        log(output)
    return result.returncode == 0, output


class AssertionError(Exception):
    pass


def assert_close(actual, expected, tol, msg=""):
    if expected != 0:
        err = abs(actual - expected) / abs(expected)
    else:
        err = abs(actual - expected)
    if err > tol:
        raise AssertionError(
            f"{msg}: expected {expected}, got {actual}, "
            f"error {err:.4e} > tolerance {tol:.4e}")


def report(name, success, msg=""):
    global PASSED, FAILED
    if success:
        PASSED += 1
        print(f"  PASS  {name}")
    else:
        FAILED += 1
        print(f"  FAIL  {name}" + (f" -- {msg}" if msg else ""))


def skip(name, msg, required=True):
    """A test that did not run: counted and said (not just dropped out of the count,
    or printed CREATED). required: a missing binary or feature, which LAMINA_TEST_REQUIRED=1 makes a
    failure; False for what no build provides (the regression's reference in a fresh folder)."""
    global SKIPPED
    if required and REQUIRED:
        report(name, False, f"LAMINA_TEST_REQUIRED=1, but {msg}")
        return
    SKIPPED += 1
    print(f"  SKIP  {name} -- {msg}")


def make_lattice_particles(n_per_dim, box_size, weight=1.0):
    particles = []
    spacing = box_size / n_per_dim
    offset = spacing / 2.0
    for i in range(n_per_dim):
        for j in range(n_per_dim):
            for k in range(n_per_dim):
                x = offset + i * spacing
                y = offset + j * spacing
                z = offset + k * spacing
                particles.append((x, y, z, weight))
    return particles


def make_seeded_random_particles(n, box_size, weight=1.0, seed=42):
    a, c, m = 1664525, 1013904223, 2**32
    state = seed
    particles = []
    for _ in range(n):
        coords = []
        for _ in range(3):
            state = (a * state + c) % m
            coords.append((state / m) * box_size)
        particles.append((*coords, weight))
    return particles


def test_uniform_lattice_density(tmpdir):
    name = "uniform_lattice_density"
    n_per_dim = 6
    box_size = 10.0

    particles = make_lattice_particles(n_per_dim, box_size)
    infile = os.path.join(tmpdir, f"{name}.txt")
    outfile = os.path.join(tmpdir, name)
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    # An OPEN box: the lattice's outer cells reach the dummy points beyond the padding, so the mean depends on the
    # padding; the bound below holds at 5 mean spacings, so the run names it.
    ok, out = run_dtfe(infile, outfile, grid_size=12, input_type=111, extra_args=["--padding", "5"])
    if not ok:
        report(name, False, "DTFE execution failed")
        return

    density = read_density_output(outfile + ".den")
    if not density:
        report(name, False, "No density output")
        return

    mean_den = sum(density) / len(density)
    max_den = max(density)
    min_den = min(density)
    log(f"Mean normalized density: {mean_den:.6f} (expected ~1.0)")
    log(f"Min: {min_den:.6f}, Max: {max_den:.6f}")

    try:
        assert_close(mean_den, 1.0, tol=0.6, msg="Mean normalized density")
        variance = sum((d - mean_den)**2 for d in density) / len(density)
        cv = math.sqrt(variance) / mean_den if mean_den > 0 else 0
        log(f"Coefficient of variation: {cv:.4f}")
        if cv > 1.0:
            raise AssertionError(f"Density too non-uniform: CV = {cv:.4f}")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_weight_scaling_invariance(tmpdir):
    name = "weight_scaling_invariance"
    box_size = 10.0
    particles_w1 = make_seeded_random_particles(200, box_size, weight=1.0)
    particles_w2 = [(x, y, z, 2.0 * w) for x, y, z, w in particles_w1]

    infile1 = os.path.join(tmpdir, f"{name}_w1.txt")
    infile2 = os.path.join(tmpdir, f"{name}_w2.txt")
    outfile1 = os.path.join(tmpdir, f"{name}_w1")
    outfile2 = os.path.join(tmpdir, f"{name}_w2")

    box = (0, box_size, 0, box_size, 0, box_size)
    write_text_input(infile1, particles_w1, box)
    write_text_input(infile2, particles_w2, box)

    ok1, _ = run_dtfe(infile1, outfile1, grid_size=8, input_type=111)
    ok2, _ = run_dtfe(infile2, outfile2, grid_size=8, input_type=111)
    if not ok1 or not ok2:
        report(name, False, "DTFE execution failed")
        return

    den1 = read_density_output(outfile1 + ".den")
    den2 = read_density_output(outfile2 + ".den")

    if len(den1) != len(den2):
        report(name, False, "Output size mismatch")
        return

    max_diff = max(abs(a - b) for a, b in zip(den1, den2))
    log(f"Max difference between w=1 and w=2: {max_diff:.2e}")
    if max_diff > 1e-4:
        report(name, False, f"Density should be weight-invariant: max diff = {max_diff:.2e}")
    else:
        report(name, True)


def test_nonuniform_weight_effect(tmpdir):
    name = "nonuniform_weight_effect"
    box_size = 10.0

    particles = make_lattice_particles(4, box_size, weight=1.0)
    heavy_idx = len(particles) // 2
    x, y, z, _ = particles[heavy_idx]
    particles[heavy_idx] = (x, y, z, 100.0)

    infile = os.path.join(tmpdir, f"{name}.txt")
    outfile = os.path.join(tmpdir, name)
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    ok, _ = run_dtfe(infile, outfile, grid_size=8, input_type=111)
    if not ok:
        report(name, False, "DTFE execution failed")
        return

    density = read_density_output(outfile + ".den")
    if not density:
        report(name, False, "No density output")
        return

    peak = max(density)
    mean = sum(density) / len(density)
    log(f"Peak density: {peak:.4f}, Mean: {mean:.4f}")

    if peak > mean * 1.5:
        report(name, True)
    else:
        report(name, False, f"Expected density peak from heavy particle: peak={peak:.4f} vs mean={mean:.4f}")


def test_reproducibility(tmpdir):
    name = "reproducibility"
    box_size = 10.0
    particles = make_seeded_random_particles(200, box_size)

    infile = os.path.join(tmpdir, f"{name}.txt")
    outfile1 = os.path.join(tmpdir, f"{name}_run1")
    outfile2 = os.path.join(tmpdir, f"{name}_run2")
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    ok1, _ = run_dtfe(infile, outfile1, grid_size=8, input_type=111)
    ok2, _ = run_dtfe(infile, outfile2, grid_size=8, input_type=111)
    if not ok1 or not ok2:
        report(name, False, "DTFE execution failed")
        return

    den1 = read_density_output(outfile1 + ".den")
    den2 = read_density_output(outfile2 + ".den")

    if len(den1) != len(den2):
        report(name, False, f"Output sizes differ: {len(den1)} vs {len(den2)}")
        return

    max_diff = max(abs(a - b) for a, b in zip(den1, den2))
    log(f"Max difference between runs: {max_diff:.2e}")
    if max_diff > 1e-6:
        report(name, False, f"Outputs differ: max diff = {max_diff:.2e}")
    else:
        report(name, True)


def test_grid_resolution_convergence(tmpdir):
    name = "grid_resolution_convergence"
    box_size = 10.0
    particles = make_seeded_random_particles(500, box_size)

    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    means = {}
    for grid in [4, 8, 16, 32]:
        outfile = os.path.join(tmpdir, f"{name}_g{grid}")
        ok, _ = run_dtfe(infile, outfile, grid_size=grid, input_type=111)
        if not ok:
            report(name, False, f"DTFE failed for grid {grid}")
            return
        density = read_density_output(outfile + ".den")
        means[grid] = sum(density) / len(density)
        log(f"Grid {grid:2d}: mean density = {means[grid]:.6f}")

    diff_low = abs(means[4] - means[8])
    diff_high = abs(means[16] - means[32])
    log(f"diff(4,8) = {diff_low:.6f}, diff(16,32) = {diff_high:.6f}")

    if diff_high < diff_low:
        report(name, True)
    else:
        report(name, False,
               f"Not converging: diff(16,32)={diff_high:.6f} >= diff(4,8)={diff_low:.6f}")


def test_density_peak_location(tmpdir):
    name = "density_peak_location"
    box_size = 10.0
    grid_size = 10

    particles = []
    spacing = box_size / 3
    for i in range(3):
        for j in range(3):
            for k in range(3):
                particles.append((
                    spacing * (i + 0.5), spacing * (j + 0.5),
                    spacing * (k + 0.5), 1.0))

    cluster_center = (7.5, 7.5, 7.5)
    state = 123
    a, c, m = 1664525, 1013904223, 2**32
    for _ in range(50):
        coords = []
        for dim in range(3):
            state = (a * state + c) % m
            coords.append(cluster_center[dim] + (state / m - 0.5) * 1.5)
        particles.append((*coords, 1.0))

    infile = os.path.join(tmpdir, f"{name}.txt")
    outfile = os.path.join(tmpdir, name)
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    ok, _ = run_dtfe(infile, outfile, grid_size=grid_size, input_type=111)
    if not ok:
        report(name, False, "DTFE execution failed")
        return

    density = read_density_output(outfile + ".den")
    if not density:
        report(name, False, "No density output")
        return

    peak_idx = density.index(max(density))
    nz = ny = grid_size
    iz = peak_idx % nz
    iy = (peak_idx // nz) % ny
    ix = peak_idx // (ny * nz)
    dx = box_size / grid_size
    peak_pos = (dx * (ix + 0.5), dx * (iy + 0.5), dx * (iz + 0.5))

    log(f"Peak at grid ({ix},{iy},{iz}), position {peak_pos}")
    log(f"Expected near {cluster_center}")

    dist = math.sqrt(sum((a - b)**2 for a, b in zip(peak_pos, cluster_center)))
    if dist > 2 * dx:
        report(name, False,
               f"Peak at {peak_pos}, expected near {cluster_center}, dist={dist:.2f}")
    else:
        report(name, True)


def test_positions_only_input(tmpdir):
    name = "positions_only_input"
    box_size = 10.0
    n_per_dim = 4
    spacing = box_size / n_per_dim

    particles = []
    for i in range(n_per_dim):
        for j in range(n_per_dim):
            for k in range(n_per_dim):
                particles.append((
                    spacing * (i + 0.5), spacing * (j + 0.5),
                    spacing * (k + 0.5)))

    infile = os.path.join(tmpdir, f"{name}.txt")
    outfile = os.path.join(tmpdir, name)
    write_positions_input(infile, particles,
                          (0, box_size, 0, box_size, 0, box_size))

    ok, _ = run_dtfe(infile, outfile, grid_size=8, input_type=112)
    if not ok:
        report(name, False, "DTFE execution failed")
        return

    density = read_density_output(outfile + ".den")
    if not density:
        report(name, False, "No density output")
        return

    if len(density) != 512:
        report(name, False, f"Expected 512 values, got {len(density)}")
        return

    min_den = min(density)
    if min_den < 0:
        report(name, False, f"Negative density: {min_den}")
    else:
        log(f"Output has {len(density)} values, all non-negative")
        report(name, True)


def test_density_positivity(tmpdir):
    name = "density_positivity"
    box_size = 10.0
    particles = make_seeded_random_particles(300, box_size, seed=99)

    infile = os.path.join(tmpdir, f"{name}.txt")
    outfile = os.path.join(tmpdir, name)
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    ok, _ = run_dtfe(infile, outfile, grid_size=16, input_type=111)
    if not ok:
        report(name, False, "DTFE execution failed")
        return

    density = read_density_output(outfile + ".den")
    negatives = [d for d in density if d < 0]
    log(f"{len(density)} values, {len(negatives)} negative")
    if negatives:
        report(name, False,
               f"{len(negatives)} negative values, min={min(negatives):.6e}")
    else:
        report(name, True)


def test_output_size_matches_grid(tmpdir):
    name = "output_size_matches_grid"
    box_size = 10.0
    particles = make_seeded_random_particles(100, box_size)

    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    for grid in [4, 8, 16]:
        outfile = os.path.join(tmpdir, f"{name}_g{grid}")
        ok, _ = run_dtfe(infile, outfile, grid_size=grid, input_type=111)
        if not ok:
            report(f"{name} (grid={grid})", False, "DTFE execution failed")
            return
        density = read_density_output(outfile + ".den")
        expected = grid ** 3
        if len(density) != expected:
            report(name, False,
                   f"Grid {grid}: expected {expected} values, got {len(density)}")
            return

    report(name, True)


def _has_flag(name, flag):
    """True when the built binary's --full-help mentions the given option (feature gate for tests of flags newer than
    the binary; captured, never piped -- see the .sh scripts)."""
    result = subprocess.run([DTFE_BIN, "--full-help"], capture_output=True, text=True)
    binary = os.path.basename(DTFE_BIN)
    if result.returncode != 0:
        report(name, False, f"{binary} --full-help exited with {result.returncode}")
        return False
    if flag not in result.stdout:
        skip(name, f"{binary} has no {flag}")
        return False
    return True


# The gate of the two exact-average tests: '--sampled', the switch that comes with '--exact'. Not '--exact' itself:
# the gate is a substring test, which a longer option name starting with '--exact' would pass too.
EXACT_GATE = "--sampled"


def test_exact_average_lattice(tmpdir):
    """--exact on a PERFECT periodic lattice: every vertex density equals the mean exactly, the linear interpolant is
    the constant 1, so the exact cell integration must return 1 in EVERY grid cell to float rounding (the sampled
    average is only ~1 on average). Gated on the binary knowing the flags (EXACT_GATE)."""
    name = "exact_average_lattice"
    if not _has_flag(name, EXACT_GATE):
        return
    n_per_dim, box_size = 6, 10.0
    particles = make_lattice_particles(n_per_dim, box_size)
    infile = os.path.join(tmpdir, f"{name}.txt")
    outfile = os.path.join(tmpdir, name)
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    ok, out = run_dtfe(infile, outfile, grid_size=12, input_type=111, output_type=101,
                       field="density_a", extra_args=["--periodic", "--exact"])
    if not ok:
        report(name, False, "DTFE execution failed")
        return
    density = _read_float32(outfile + ".a_den")
    if len(density) != 12 ** 3:
        report(name, False, f"expected {12**3} cells, got {len(density)}")
        return
    worst = max(abs(d - 1.0) for d in density)
    log(f"max |density_a - 1| = {worst:.3e}")
    try:
        if worst > 1e-4:
            raise AssertionError(f"exact average on a perfect lattice must be 1 to rounding "
                                 f"(max |v-1| = {worst:.3e})")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_exact_average_convergence(tmpdir):
    """Method-1 sampled '_a' density approaches the --exact grid MONOTONICALLY as --subsamples grows (5, 10, 22: 125,
    1000, 10648 points per cell; Sobol quasi-random sampling: deterministic, no seed involved; the count alone
    selects the sampled average). Gated on the binary knowing the flags (EXACT_GATE)."""
    name = "exact_average_convergence"
    if not _has_flag(name, EXACT_GATE):
        return
    box_size, grid = 10.0, 8
    particles = make_seeded_random_particles(300, box_size, seed=7)
    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    out_exact = os.path.join(tmpdir, f"{name}_exact")
    ok, _ = run_dtfe(infile, out_exact, grid_size=grid, input_type=111, output_type=101,
                     field="density_a", extra_args=["--exact"])
    if not ok:
        report(name, False, "--exact run failed")
        return
    exact = _read_float32(out_exact + ".a_den")

    l1 = []
    for k in (5, 10, 22):
        out_s = os.path.join(tmpdir, f"{name}_s{k}")
        ok, _ = run_dtfe(infile, out_s, grid_size=grid, input_type=111, output_type=101,
                         field="density_a", extra_args=["--subsamples", str(k)])
        if not ok:
            report(name, False, f"sampled run (--subsamples {k}) failed")
            return
        vals = _read_float32(out_s + ".a_den")
        l1.append(sum(abs(a - b) for a, b in zip(vals, exact)) / len(exact))
    log(f"L1 to exact: {l1[0]:.5e} (125) / {l1[1]:.5e} (1000) / {l1[2]:.5e} (10648)")
    try:
        if not (l1[0] > l1[1] > l1[2]):
            raise AssertionError(f"L1 distances not monotone: {l1[0]:.4e}, {l1[1]:.4e}, {l1[2]:.4e}")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


# The standard-DTFE regression: a stored reference CI compares with, on every platform. Not a NON-periodic cloud,
# whose padding-test dummy points sit on a regular lattice against the convex hull: co-spherical ties that CGAL breaks
# differently per platform (rel err ~1.6 Mac vs Linux), so no stored reference could hold.
REGRESSION_REF = "regression_periodic.txt"
REGRESSION_ARGS = ["-i", "111", "-o", "101", "-g", "12", "-f", "density", "density_a", "--mpc-unit", "1",
                   "--periodic", "--exact", "--padding", "5"]
# Per value |new - ref| <= RTOL * |ref| (every density here is >= 0.35, so no absolute floor is needed).
REGRESSION_RTOL = 3e-4


def _write_regression_ref(path, den, den_a):
    with open(path, "w") as f:
        f.write("# tests/run_tests.py test_regression reference: 1000 seeded points (seed 12345), periodic 10^3 box, "
                "a 12^3 grid; columns = density (point sample), density_a (--exact)\n")
        for a, b in zip(den, den_a):
            f.write(f"{a:.9e} {b:.9e}\n")


def _read_regression_ref(path):
    den, den_a = [], []
    with open(path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                a, b = line.split()
                den.append(float(a))
                den_a.append(float(b))
    return den, den_a


def test_regression(tmpdir, update_ref=False):
    name = "regression"
    box_size = 10.0
    particles = make_seeded_random_particles(1000, box_size, weight=1.0, seed=12345)

    infile = os.path.join(tmpdir, f"{name}.txt")
    outfile = os.path.join(tmpdir, name)
    write_text_input(infile, particles, (0, box_size, 0, box_size, 0, box_size))

    ok, out = _run_raw(REGRESSION_ARGS, infile, outfile)
    if not ok:
        report(name, False, "DTFE execution failed")
        log(out)
        return
    den, den_a = list(_read_float32(outfile + ".den")), list(_read_float32(outfile + ".a_den"))
    ref_file = os.path.join(REFERENCE_DIR, REGRESSION_REF)

    if update_ref or not os.path.exists(ref_file):
        os.makedirs(REFERENCE_DIR, exist_ok=True)
        _write_regression_ref(ref_file, den, den_a)
        if update_ref:
            print(f"  UPDATED  {name} (reference file written)")
        else:
            # a reference made from the run under test compares nothing: a SKIP, not a silent drop from the
            # count. Never a failure under LAMINA_TEST_REQUIRED=1: no build can supply the reference. (CI and
            # Docker compare with the stored one; this is a fresh LAMINA_TEST_REFERENCE_DIR.)
            skip(name, f"no reference in {REFERENCE_DIR}: one was written from this run, nothing compared",
                 required=False)
        return

    ref_den, ref_den_a = _read_regression_ref(ref_file)
    msgs = []
    for what, new, ref in (("density", den, ref_den), ("density_a (exact)", den_a, ref_den_a)):
        if len(new) != len(ref):
            msgs.append(f"{what}: {len(new)} values vs {len(ref)} in the reference")
            continue
        rel = [abs(a - b) / abs(b) if b != 0 else abs(a) for a, b in zip(new, ref)]
        worst = max(rel)
        bad = sum(1 for r in rel if r > REGRESSION_RTOL)
        log(f"{what}: max rel err vs reference {worst:.2e} ({bad} of {len(rel)} above {REGRESSION_RTOL:g})")
        if bad:
            k = rel.index(worst)
            msgs.append(f"{what}: {bad}/{len(rel)} values differ by more than {REGRESSION_RTOL:g} relative "
                        f"(worst: cell {k}, {new[k]:.6e} vs {ref[k]:.6e}, rel {worst:.2e})")
    if msgs:
        report(name, False, f"output differs from {ref_file}: " + "; ".join(msgs))
    else:
        report(name, True)


def _read_float32(filepath):
    """a binary grid output in the build's Real type (float32, or float64 for the double pair)"""
    import array
    values = array.array("d" if PRECISION == "double" else "f")
    with open(filepath, "rb") as f:
        values.frombytes(f.read())
    return values


def _run_raw(cmd_tail, input_file, output_file):
    cmd = [DTFE_BIN, input_file, output_file] + cmd_tail
    log(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return result.returncode == 0, result.stdout + result.stderr


def test_raw_binary_reader(tmpdir):
    """Type-121 raw binary reader: the box is 2*NO_DIM floats (a 4-byte read misaligns every
    later block) and weights/velocities must land in their own buffers (read into
    the positions array, they would leave the assigned weight/velocity arrays uninitialized)."""
    name = "raw_binary_reader_121"
    import struct
    box = 10.0
    particles = make_lattice_particles(8, box)
    input_file = os.path.join(tmpdir, "raw121.bin")
    output_file = os.path.join(tmpdir, "out121")
    with open(input_file, "wb") as f:
        f.write(struct.pack("<i", len(particles)))
        f.write(struct.pack("<6f", 0.0, box, 0.0, box, 0.0, box))
        for p in particles:
            f.write(struct.pack("<3f", p[0], p[1], p[2]))
        for p in particles:
            f.write(struct.pack("<f", p[3]))
        for _ in particles:
            f.write(struct.pack("<3f", 10.0, 20.0, 30.0))
    ok, output = _run_raw(["-i", "121", "-o", "101", "-g", "8", "-f", "density", "velocity",
                           "--mpc-unit", "1", "--periodic"], input_file, output_file)
    try:
        if not ok:
            raise AssertionError("DTFE failed on the type-121 raw binary input")
        for v in _read_float32(output_file + ".den"):
            assert_close(v, 1.0, 1e-3, "lattice density")
        for i, v in enumerate(_read_float32(output_file + ".vel")):
            expected = (10.0, 20.0, 30.0)[i % 3]
            if v != expected:
                raise AssertionError(f"velocity component {i}: {v} != {expected}")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_text_reader_zero_velocity(tmpdir):
    """Type-111 text reader: velocities are not part of the x y z w format, so they must come
    out exactly zero (a reader that allocates-and-marks velocity/scalar arrays it never
    fills copies uninitialized memory into every particle)."""
    name = "text_reader_zero_velocity_111"
    box = 10.0
    particles = make_lattice_particles(6, box)
    input_file = os.path.join(tmpdir, "t111.txt")
    output_file = os.path.join(tmpdir, "out111")
    write_text_input(input_file, particles, (0, box, 0, box, 0, box))
    ok, output = _run_raw(["-i", "111", "-o", "101", "-g", "6", "-f", "density", "velocity",
                           "--mpc-unit", "1", "--periodic"], input_file, output_file)
    try:
        if not ok:
            raise AssertionError("DTFE failed on the text input")
        vel = _read_float32(output_file + ".vel")
        nonzero = sum(1 for v in vel if v != 0.0)
        if nonzero:
            raise AssertionError(f"{nonzero}/{len(vel)} velocity components are non-zero")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_gadget_mass_block_skip(tmpdir):
    """Binary Gadget reader: a per-particle mass block must be seeked past when masses are
    not requested ('--input-format 101 5'), else it trips a false 'snapshot file is corrupt'."""
    name = "gadget_mass_block_skip"
    import struct
    box = 10.0
    particles = make_lattice_particles(8, box)
    n = len(particles)
    header = struct.pack("<6i", 0, n, 0, 0, 0, 0) + struct.pack("<6d", 0, 0, 0, 0, 0, 0)
    header += struct.pack("<2d", 1.0, 0.0)              # time, redshift
    header += struct.pack("<2i", 0, 0)                  # flag_sfr, flag_feedback
    header += struct.pack("<6i", 0, n, 0, 0, 0, 0)      # npartTotal
    header += struct.pack("<2i", 0, 1)                  # flag_cooling, num_files
    header += struct.pack("<d", box)                    # BoxSize
    header += b"\x00" * (256 - len(header))

    def block(payload):
        return struct.pack("<i", len(payload)) + payload + struct.pack("<i", len(payload))

    input_file = os.path.join(tmpdir, "massblock.gadget")
    with open(input_file, "wb") as f:
        f.write(block(header))
        f.write(block(b"".join(struct.pack("<3f", p[0], p[1], p[2]) for p in particles)))
        f.write(block(struct.pack(f"<{3 * n}f", *([0.0] * 3 * n))))          # velocities
        f.write(block(struct.pack(f"<{n}I", *range(1, n + 1))))              # ids
        f.write(block(struct.pack(f"<{n}f", *([2.5] * n))))                  # per-particle masses
    try:
        for tail, what in ((["-i", "101"], "masses requested (mass block read)"),
                           (["-i", "101", "5"], "masses unrequested (mass block skipped)")):
            output_file = os.path.join(tmpdir, "outmb")
            ok, output = _run_raw(tail + ["-o", "101", "-g", "8", "-f", "density",
                                          "--mpc-unit", "1", "--periodic"],
                                  input_file, output_file)
            if not ok:
                raise AssertionError(f"DTFE failed with {what}")
            for v in _read_float32(output_file + ".den"):
                assert_close(v, 1.0, 1e-3, what)
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_thin_region_threads(tmpdir):
    """A multi-threaded run on a THIN --region-mpc (the launcher's exact-zoom shape, here 1 x 1 x 2e-5 Mpc) must run
    and match the one-thread run."""
    name = "thin_region_threads"
    box = 100.0
    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, make_seeded_random_particles(4000, box), (0, box, 0, box, 0, box))
    try:
        for threads in (1, 2, 4):
            outfile = os.path.join(tmpdir, f"{name}_t{threads}")
            cmd = [DTFE_BIN, infile, outfile, "-i", "111", "-o", "101", "-g", "16", "16", "1",
                   "-f", "density", "--mpc-unit", "1", "--periodic",
                   "--region-mpc", "40", "41", "40", "41", "50", "50.00002"]
            env = dict(os.environ, OMP_NUM_THREADS=str(threads))
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
            if result.returncode != 0:
                tail = (result.stdout + result.stderr).strip().splitlines()[-1:]
                raise AssertionError(f"DTFE failed with {threads} threads (exit {result.returncode}): {tail}")
        den = _read_float32(os.path.join(tmpdir, f"{name}_t1.den"))
        if len(den) != 16 * 16 or not all(math.isfinite(v) and v > 0 for v in den):
            raise AssertionError(f"one-thread density: {len(den)} values, not all finite and > 0")
        # byte-identical on arm64 clang and GCC; compared to 1e-5 so another CPU's rounding of a
        # per-thread triangulation cannot turn this crash check red
        for threads in (2, 4):
            den_t = _read_float32(os.path.join(tmpdir, f"{name}_t{threads}.den"))
            if len(den_t) != len(den):
                raise AssertionError(f"{threads}-thread .den has {len(den_t)} values, not {len(den)}")
            for v, ref in zip(den_t, den):
                assert_close(v, ref, 1e-5, f"{threads}-thread vs one-thread density")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def _offset_lattice(nx, ny, nz, lx, ly, lz, frac=0.3):
    """a uniform lattice of nx*ny*nz unit-weight particles, offset by 'frac' of a spacing from the cell edges"""
    xs = [(i + frac) * lx / nx for i in range(nx)]
    ys = [(j + frac) * ly / ny for j in range(ny)]
    zs = [(k + frac) * lz / nz for k in range(nz)]
    return [(x, y, z, 1.0) for x in xs for y in ys for z in zs]


def test_mass_assignment_periodic_faces(tmpdir):
    """Periodic CIC/TSC/PCS on a uniform (offset) lattice in a NON-CUBIC box (z twice as long, so its cells are twice
    as tall): every cell is the mean density, at the box faces and at the auto-tuner's partition seams too."""
    name = "mass_assignment_periodic_faces"
    lx, lz = 100.0, 200.0
    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, _offset_lattice(16, 16, 32, lx, lx, lz), (0, lx, 0, lx, 0, lz))
    try:
        for method in ("cic", "tsc", "pcs"):
            outfile = os.path.join(tmpdir, f"{name}_{method}")
            ok, output = _run_raw(["-i", "111", "-o", "101", "-g", "16", "16", "16", "-f", "density",
                                   "--mpc-unit", "1", "--periodic", f"--{method}"], infile, outfile)
            if not ok:
                raise AssertionError(f"DTFE --{method} failed")
            den = _read_float32(outfile + ".a_den")
            if len(den) != 16 ** 3:
                raise AssertionError(f"{method}: {len(den)} cells, not {16 ** 3}")
            worst = max(abs(v - 1.0) for v in den)
            if worst > 1e-4:
                raise AssertionError(f"{method}: a cell is {worst:.4f} off the mean density 1 "
                                     f"(min {min(den):.4f}, max {max(den):.4f})")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_mass_assignment_thin_partitions(tmpdir):
    """'--partition 1 4 4' on an 8^3 grid gives partitions ONE cell thick: the clipped boundary stencil must still
    give the mean density everywhere on a uniform lattice: a TSC edge case for the first cell that also writes cell
    1 of a one-cell grid is a heap overflow."""
    name = "mass_assignment_thin_partitions"
    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, _offset_lattice(8, 8, 8, 100.0, 100.0, 100.0), (0, 100, 0, 100, 0, 100))
    env = dict(os.environ, OMP_NUM_THREADS="1")
    try:
        for method in ("cic", "tsc", "pcs"):
            outfile = os.path.join(tmpdir, f"{name}_{method}")
            cmd = [DTFE_BIN, infile, outfile, "-i", "111", "-o", "101", "-g", "8", "-f", "density",
                   "--mpc-unit", "1", "--periodic", f"--{method}", "--partition", "1", "4", "4"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
            if result.returncode != 0:
                raise AssertionError(f"--{method} on one-cell-thick partitions: exit {result.returncode}")
            den = _read_float32(outfile + ".a_den")
            worst = max(abs(v - 1.0) for v in den)
            if len(den) != 512 or worst > 1e-4:
                raise AssertionError(f"{method}: {len(den)} cells, a cell {worst:.4f} off the mean density 1")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_partition_split_never_empty(tmpdir):
    """More partitions along an axis than half its cells ('--partition 1 5 5' and '1 8 8' on an 8^3 grid), and a cloud
    whose first slab holds every particle ('--partition 4 1 1', the 8^3 lattice squeezed into the first x cell)"""
    name = "partition_split_never_empty"
    lat = os.path.join(tmpdir, f"{name}_lattice.txt")
    write_text_input(lat, _offset_lattice(8, 8, 8, 100.0, 100.0, 100.0), (0, 100, 0, 100, 0, 100))
    squeezed = os.path.join(tmpdir, f"{name}_slab.txt")
    write_text_input(squeezed, [(x / 8.0, y, z, w) for x, y, z, w in _offset_lattice(8, 8, 8, 100.0, 100.0, 100.0)],
                     (0, 100, 0, 100, 0, 100))
    env = dict(os.environ, OMP_NUM_THREADS="1")
    try:
        for infile, label, splits in ((lat, "lattice", (["1", "5", "5"], ["1", "8", "8"])),
                                      (squeezed, "first-slab cloud", (["4", "1", "1"],))):
            for method in ("tsc", "cic", "pcs"):
                ref = None
                for part in [None] + list(splits):
                    tag = "single" if part is None else "_".join(part)
                    outfile = os.path.join(tmpdir, f"{name}_{label[:5]}_{method}_{tag}")
                    cmd = [DTFE_BIN, infile, outfile, "-i", "111", "-o", "101", "-g", "8", "-f", "density",
                           "--mpc-unit", "1", "--periodic", f"--{method}"] + ([] if part is None else ["--partition"] + part)
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
                    if result.returncode != 0:
                        raise AssertionError(f"{label}, --{method} --partition {' '.join(part or [])}: exit {result.returncode}")
                    den = _read_float32(outfile + ".a_den")
                    if len(den) != 512:
                        raise AssertionError(f"{label}, --{method} {tag}: {len(den)} cells, not 512")
                    if ref is None:
                        ref = den
                        continue
                    peak = max(abs(v) for v in ref)
                    worst = max(abs(a - b) for a, b in zip(den, ref)) / peak
                    if worst > 1e-5:
                        raise AssertionError(f"{label}, --{method} --partition {' '.join(part)}: {worst:.2e} of the "
                                             f"peak off the single-domain grid")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_mass_assignment_centroid(tmpdir):
    """A mass-assignment kernel is symmetric about the particle: the centroid of one isolated particle's deposit is
    its position (8 particles at random sub-cell offsets, one per 8^3-cell block)."""
    name = "mass_assignment_centroid"
    import random
    rnd = random.Random(1)
    box, n = 64.0, 16
    dx = box / n
    parts = [(i * 32 + 16 + rnd.uniform(-2, 2), j * 32 + 16 + rnd.uniform(-2, 2), k * 32 + 16 + rnd.uniform(-2, 2), 1.0)
             for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, parts, (0, box, 0, box, 0, box))
    try:
        for method in ("cic", "tsc", "pcs"):
            outfile = os.path.join(tmpdir, f"{name}_{method}")
            ok, output = _run_raw(["-i", "111", "-o", "101", "-g", str(n), "-f", "density", "--mpc-unit", "1",
                                   "--periodic", f"--{method}"], infile, outfile)
            if not ok:
                raise AssertionError(f"DTFE --{method} failed")
            den = _read_float32(outfile + ".a_den")
            for p in parts:
                blk = [int(p[a] // 32) for a in range(3)]
                tot, mom = 0.0, [0.0, 0.0, 0.0]
                for i in range(8):
                    for j in range(8):
                        for k in range(8):
                            c = (blk[0] * 8 + i, blk[1] * 8 + j, blk[2] * 8 + k)
                            v = den[(c[0] * n + c[1]) * n + c[2]]
                            tot += v
                            for a in range(3):
                                mom[a] += v * (c[a] + 0.5) * dx
                off = max(abs(mom[a] / tot - p[a]) / dx for a in range(3))
                if off > 0.01:
                    raise AssertionError(f"{method}: a deposit's centroid is {off:.3f} cells off its particle")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_fractional_region_noncubic(tmpdir):
    """On a non-cubic box, '--region' (box fractions) is the same region as '--region-mpc' in Mpc, and '--padding'
    (box fractions) the same padding as '--padding-mpc': byte-identical grids."""
    name = "fractional_region_noncubic"
    lx, lz = 100.0, 200.0
    infile = os.path.join(tmpdir, f"{name}.txt")
    parts = [(x, y, 2.0 * z, w) for (x, y, z, w) in make_seeded_random_particles(20000, lx, seed=7)]
    write_text_input(infile, parts, (0, lx, 0, lx, 0, lz))
    common = ["-i", "111", "-o", "101", "-g", "16", "-f", "density", "--mpc-unit", "1", "--tsc"]
    pairs = (("region", ["--region", "0", "1", "0", "1", "0.5", "1"],
              ["--region-mpc", "0", "100", "0", "100", "100", "200"]),
             # the region in Mpc here, so only the padding conversion is under test: 5 Mpc in z (not 10) falls
             # inside the 6.25 Mpc TSC reach and drops particles
             ("padding", ["--region-mpc", "25", "75", "25", "75", "50", "150",
                          "--padding", "0.05", "0.05", "0.05", "0.05", "0.05", "0.05"],
              ["--region-mpc", "25", "75", "25", "75", "50", "150",
               "--padding-mpc", "5", "5", "5", "5", "10", "10"]))
    try:
        for what, frac_args, mpc_args in pairs:
            grids = []
            for tag, extra in (("frac", frac_args), ("mpc", mpc_args)):
                outfile = os.path.join(tmpdir, f"{name}_{what}_{tag}")
                ok, output = _run_raw(common + extra, infile, outfile)
                if not ok:
                    raise AssertionError(f"DTFE failed with {' '.join(extra)}")
                with open(outfile + ".a_den", "rb") as f:
                    grids.append(f.read())
            if grids[0] != grids[1]:
                raise AssertionError(f"the box-fraction {what} grids a different volume than the Mpc one")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_hi_reader_species_guard(tmpdir):
    """'--input-format 106' (HI mass from an HDF5 snapshot) is defined for gas only: gas plus stars must be refused.
    A guard testing readParticleSpecies[1] five times would pass gas + stars (species 0 and 4) and take
    the stars in with their raw masses."""
    name = "hi_reader_species_guard"
    try:
        import h5py
        import numpy as np
    except ImportError:
        skip(name, "h5py/numpy not importable", required=False)
        return
    infile = os.path.join(tmpdir, f"{name}.hdf5")
    n = 8
    npart = np.array([n, 0, 0, 0, n, 0], dtype=np.int32)
    with h5py.File(infile, "w") as f:
        h = f.create_group("Header")
        h.attrs.create("NumPart_ThisFile", npart)
        h.attrs.create("NumPart_Total", npart.astype(np.uint32))
        h.attrs.create("MassTable", np.array([1.0, 0, 0, 0, 1.0, 0]))
        h.attrs.create("NumFilesPerSnapshot", np.int32(1))
        h.attrs.create("BoxSize", np.float64(10.0))
        for k, v in (("Time", 1.0), ("Redshift", 0.0), ("Omega0", 0.3), ("OmegaLambda", 0.7), ("HubbleParam", 0.7)):
            h.attrs.create(k, np.float64(v))
        for t in (0, 4):
            f.create_group(f"PartType{t}").create_dataset("Coordinates", data=np.full((n, 3), 5.0, np.float32))
    output_file = os.path.join(tmpdir, "outhi")
    # blocks 3 = positions + masses; species 17 = gas (bit 0) + stars (bit 4)
    ok, output = _run_raw(["-i", "106", "3", "17", "-g", "4", "-f", "density", "--mpc-unit", "1",
                           "--reader-options", os.path.join(tmpdir, "no_such_hi_file.hdf5")], infile, output_file)
    try:
        if ok:
            raise AssertionError("gas + stars through the HI reader exited 0")
        if "also asked for reading other particle species" not in output:
            tail = output.strip().splitlines()[-1:] if output.strip() else []
            raise AssertionError(f"not refused by the species guard: {tail}")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_unreadable_hdf5_input(tmpdir):
    """An input HDF5 cannot read ends the run with the program's own error naming the file and exit 1, not an abort
    (an uncaught H5::FileIException, exit 134): a file that is not HDF5, one cut short (an interrupted download), one
    with a damaged header, and one whose positions are not finite (a NaN coordinate would leave the triangulation
    spinning). Both binaries of the pair."""
    name = "unreadable_hdf5_input"
    try:
        import h5py
        import numpy as np
    except ImportError:
        skip(name, "h5py/numpy not importable", required=False)
        return
    n, box = 8, 10.0
    q = (np.indices((n, n, n)).reshape(3, -1).T + 0.5) * (box / n)

    def snapshot(path, coords):
        npart = np.array([0, len(coords), 0, 0, 0, 0], dtype=np.int32)
        with h5py.File(path, "w") as f:
            h = f.create_group("Header")
            h.attrs.create("NumPart_ThisFile", npart)
            h.attrs.create("NumPart_Total", npart.astype(np.uint32))
            h.attrs.create("MassTable", np.array([0, 1.0, 0, 0, 0, 0]))
            h.attrs.create("NumFilesPerSnapshot", np.int32(1))
            h.attrs.create("BoxSize", np.float64(box))
            for k, v in (("Time", 1.0), ("Redshift", 0.0), ("Omega0", 0.3), ("OmegaLambda", 0.7), ("HubbleParam", 0.7)):
                h.attrs.create(k, np.float64(v))
            g = f.create_group("PartType1")
            g.create_dataset("Coordinates", data=coords.astype(np.float32))
            g.create_dataset("Velocities", data=np.zeros_like(coords, np.float32))
            g.create_dataset("InitialCoordinates", data=q.astype(np.float32))
            g.create_dataset("ParticleIDs", data=np.arange(len(coords), dtype=np.uint64))

    good = os.path.join(tmpdir, "good.hdf5")
    snapshot(good, q)
    data = open(good, "rb").read()
    cases = {}
    cases["junk"] = (b"this is not a snapshot\n" * 64, "is not an HDF5 file")
    cases["cut"] = (data[: len(data) // 2], "cut short or damaged")
    damaged = bytearray(data)
    damaged[800:2300] = b"\xff" * 1500
    cases["damaged"] = (bytes(damaged), "")
    nanq = q.copy()
    nanq[5, 1] = np.nan
    snapshot(os.path.join(tmpdir, "nan.hdf5"), nanq)
    cases["nan"] = (open(os.path.join(tmpdir, "nan.hdf5"), "rb").read(), "1 position coordinate(s) of 512 particles are not finite")
    ps_bin = os.path.join(os.path.dirname(DTFE_BIN), "PS-" + os.path.basename(DTFE_BIN))
    try:
        for label, (content, want) in cases.items():
            path = os.path.join(tmpdir, f"{label}.hdf5")
            with open(path, "wb") as f:
                f.write(content)
            for b in [DTFE_BIN] + ([ps_bin] if os.path.isfile(ps_bin) else []):
                r = subprocess.run([b, path, os.path.join(tmpdir, f"out_{label}"), "-i", "105", "-g", "4", "-f",
                                    "density_a", "--mpc-unit", "1"], capture_output=True, text=True, timeout=120,
                                   stdin=subprocess.DEVNULL)
                out = r.stdout + r.stderr
                if r.returncode != 1 or "~~~ ERROR ~~~" not in out or "terminate called" in out:
                    raise AssertionError(f"{label} ({os.path.basename(b)}): exit {r.returncode}, "
                                         f"{out.strip().splitlines()[-1:]}")
                if want and want not in out:
                    raise AssertionError(f"{label} ({os.path.basename(b)}): no '{want}' in {out.strip().splitlines()[-1:]}")
                if label != "damaged" and path not in out:
                    raise AssertionError(f"{label} ({os.path.basename(b)}): the error does not name the file")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_header_format(tmpdir):
    """'--output-format 100': a command line longer than the header's 760-byte block is shortened in it, the file is whole and
    its id is 1; a scalar gradient has a type of its own (21, a scalar 20)."""
    name = "header_format"
    import struct
    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, make_lattice_particles(8, 10.0), (0, 10, 0, 10, 0, 10))
    real = 8 if PRECISION == "double" else 4
    try:
        for length in (700, 762, 900):         # (macOS takes no path over 1024)
            folder = tmpdir
            while len(folder) < length:
                folder = os.path.join(folder, "d" * min(100, max(1, length - len(folder))))
            os.makedirs(folder)
            ok, output = _run_raw(["-i", "111", "-o", "100", "-g", "4", "-f", "density", "scalar", "scalarGradient",
                                   "--mpc-unit", "1", "--periodic"], infile, os.path.join(folder, "o"))
            if not ok:
                raise AssertionError(f"DTFE failed with an output name of {len(folder)} characters")
            for ext, comps, kind in ((".den", 1, 1), (".scalar", 1, 20), (".scalarGrad", 3, 21)):
                with open(os.path.join(folder, "o" + ext), "rb") as f:
                    data = f.read()
                if len(data) != 8 + 1024 + 8 + 8 + 64 * comps * real + 8:
                    raise AssertionError(f"{ext}: {len(data)} bytes")
                head = data[8:8 + 1024]
                text = head[256:256 + 760].split(b"\0")[0].decode()
                if struct.unpack("<Q", head[1016:])[0] != 1:
                    raise AssertionError(f"{ext}, a command of {length} characters and more: the file id is {head[1016:].hex()}")
                if struct.unpack("<i", head[32:36])[0] != kind:
                    raise AssertionError(f"{ext}: type {struct.unpack('<i', head[32:36])[0]}, not {kind}")
                if infile not in text or not text.endswith(" ;  "):
                    raise AssertionError(f"{ext}: the header's command is {text!r}")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_partition_index_text(tmpdir):
    """'--partition-index' in the text formats: a row for every cell of the partition and no other, its index (112) and its
    position (113) those of the whole grid's cell with that value. The header format keeps the whole grid, the partition grid
    and the index."""
    name = "partition_index_text"
    import struct
    box, grid, split = 100.0, (14, 15, 16), ["2", "1", "2"]
    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, make_seeded_random_particles(4000, box, seed=5), (0, box, 0, box, 0, box))
    common = ["-i", "111", "-f", "density", "--mpc-unit", "1", "--periodic", "-g"] + [str(g) for g in grid]
    try:
        whole = os.path.join(tmpdir, f"{name}_whole")
        if not _run_raw(common + ["-o", "101"], infile, whole)[0]:
            raise AssertionError("the whole run failed")
        ref = _read_float32(whole + ".den")
        rows = 0
        for part in range(4):
            for fmt in (112, 113, 100):
                out = os.path.join(tmpdir, f"{name}_{part}_{fmt}")
                ok, output = _run_raw(common + ["-o", str(fmt), "--partition"] + split + ["--partition-index", str(part)], infile, out)
                if not ok:
                    raise AssertionError(f"format {fmt} failed")
                if fmt == 100:
                    with open(out + ".den", "rb") as f:
                        head = f.read(1032)[8:]
                    if struct.unpack("<4Q", head[:32]) != grid + (14 * 15 * 16,) or struct.unpack("<4i", head[40:56]) != (2, 1, 2, part):
                        raise AssertionError(f"the header holds the grid {struct.unpack('<4Q', head[:32])}, the split and index "
                                             f"{struct.unpack('<4i', head[40:56])}")
                    continue
                with open(out + ".den") as f:
                    lines = [[float(w) for w in line.split()] for line in f]
                if fmt == 112:
                    rows += len(lines)
                for x, y, z, value in lines:
                    c = [x, y, z] if fmt == 112 else [q / box * n - 0.5 for q, n in zip((x, y, z), grid)]
                    i, j, k = (int(round(q)) for q in c)
                    if max(abs(q - r) for q, r in zip(c, (i, j, k))) > 1e-3 or not (0 <= i < 14 and 0 <= j < 15 and 0 <= k < 16):
                        raise AssertionError(f"format {fmt}, partition {part}: {x} {y} {z} is no cell")
                    if abs(value - ref[(i * 15 + j) * 16 + k]) > 1e-4 * abs(value) + 1e-5:
                        raise AssertionError(f"format {fmt}, partition {part}: {value} at cell {i} {j} {k}, the whole run has "
                                             f"{ref[(i * 15 + j) * 16 + k]}")
        if rows != 14 * 15 * 16:
            raise AssertionError(f"the four partitions hold {rows} rows for {14 * 15 * 16} cells")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_poisson(tmpdir):
    """'--poisson n': n^3 random particles and nothing else, with the output name alone or after a snapshot, which is not
    read: the mean density is 1. PS-DTFE refuses it."""
    name = "poisson"
    args = ["--poisson", "20", "--seed", "3", "--periodic", "-g", "8", "-f", "density_a", "--mpc-unit", "1", "-o", "101"]
    infile = os.path.join(tmpdir, f"{name}.txt")
    write_text_input(infile, make_lattice_particles(8, 10.0, weight=2.0), (0, 10, 0, 10, 0, 10))
    try:
        grids = []
        for tag, inputs, extra in (("alone", [], []), ("option", ["--output-file"], []), ("snap", [infile], ["-i", "111"]),
                                   ("split", [], ["--partition", "2", "1", "1"])):
            out = os.path.join(tmpdir, f"{name}_{tag}")
            r = subprocess.run([DTFE_BIN] + inputs + [out] + args + extra, capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                raise AssertionError(f"{tag}: exit {r.returncode}: {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
            grids.append(_read_float32(out + ".a_den"))
            assert_close(sum(grids[-1]) / 512, 1.0, 1e-3, f"{tag}: the mean density")
            worst = max(abs(a - b) for a, b in zip(grids[0], grids[-1]))
            if worst > 1e-5:
                raise AssertionError(f"{tag}: {worst:.2e} off the grid without a snapshot")
        ps_bin = os.path.join(os.path.dirname(DTFE_BIN), "PS-" + os.path.basename(DTFE_BIN))
        if os.path.isfile(ps_bin):
            r = subprocess.run([ps_bin, infile, os.path.join(tmpdir, f"{name}_ps"), "-i", "111"] + args, capture_output=True,
                               text=True, timeout=120)
            if r.returncode == 0 or "no initial positions" not in r.stdout + r.stderr:
                raise AssertionError(f"PS-DTFE did not refuse it: exit {r.returncode}")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_voronoi(tmpdir):
    """'--voronoi': every grid cell holds the mass over the Voronoi volume of the particle nearest to its centre, against
    scipy's Voronoi cells of the periodically copied particles; on a lattice whose cells are all cubes, 1 everywhere;
    too few particles for a tessellation: 0. A redshift cone is refused."""
    name = "voronoi"
    try:
        import numpy as np
        from scipy.spatial import ConvexHull, Voronoi, cKDTree
    except ImportError:
        skip(name, "numpy/scipy not importable", required=False)
        return
    box, n, g = 100.0, 10, 24
    infile = os.path.join(tmpdir, f"{name}.txt")
    parts = [(x, y, z, 1.0 + i % 3) for i, (x, y, z, _) in enumerate(make_seeded_random_particles(n ** 3, box, seed=3))]
    write_text_input(infile, parts, (0, box, 0, box, 0, box))
    x, m = np.array(parts)[:, :3], np.array(parts)[:, 3]
    copies = np.concatenate([x + box * np.array([i, j, k]) for i in (0, -1, 1) for j in (0, -1, 1) for k in (0, -1, 1)])
    vor = Voronoi(copies[((copies > -0.35 * box) & (copies < 1.35 * box)).all(axis=1)])     # (the originals stay first)
    volume = np.array([ConvexHull(vor.vertices[vor.regions[vor.point_region[i]]]).volume for i in range(len(x))])
    centre = (np.stack(np.meshgrid(*[np.arange(g)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * box / g
    want = (m / volume / (m.sum() / box ** 3))[cKDTree(x, boxsize=box).query(centre)[1]]
    lattice = os.path.join(tmpdir, f"{name}_lattice.txt")
    write_text_input(lattice, make_lattice_particles(8, box), (0, box, 0, box, 0, box))
    try:
        assert_close(volume.sum(), box ** 3, 1e-9, "scipy's volumes")
        for tag, extra in (("single", ["-f", "density", "density_a"]), ("split", ["-f", "density_a", "--partition", "2", "1", "2"])):
            out = os.path.join(tmpdir, f"{name}_{tag}")
            ok, output = _run_raw(["-i", "111", "-o", "101", "-g", str(g), "--mpc-unit", "1", "--periodic", "--voronoi"] + extra, infile, out)
            if not ok:
                raise AssertionError(f"DTFE --voronoi failed ({tag})")
            for ext in (".a_den",) + ((".den",) if tag == "single" else ()):
                off = np.abs(np.array(_read_float32(out + ext)) / want - 1.0)
                if off.max() > 1e-4:
                    raise AssertionError(f"{tag}, {ext}: {int((off > 1e-4).sum())} of {g ** 3} cells are not the Voronoi density of "
                                         f"their nearest particle (up to {off.max():.2f} off)")
        ok, output = _run_raw(["-i", "111", "-o", "101", "-g", "16", "-f", "density", "--mpc-unit", "1", "--periodic", "--voronoi"],
                              lattice, os.path.join(tmpdir, f"{name}_lattice"))
        den = np.array(_read_float32(os.path.join(tmpdir, f"{name}_lattice.den"))) if ok else np.zeros(1)
        if not ok or np.abs(den - 1.0).max() > 1e-4:
            raise AssertionError(f"the lattice's density runs from {den.min()} to {den.max()}, not 1")
        # three particles, no cell of the tessellation: a density of 0; and no cone grid
        few, args = os.path.join(tmpdir, f"{name}_few"), ["-i", "111", "-o", "101", "-g", "4", "--mpc-unit", "1", "--voronoi"]
        write_text_input(few + ".txt", parts[:3], (0, box, 0, box, 0, box))
        if not _run_raw(args + ["-f", "density", "--no-padding-test"], few + ".txt", few)[0] or any(_read_float32(few + ".den")):
            raise AssertionError("three particles without a tessellation: not a density of 0")
        ok, output = _run_raw(args + ["--redshift-cone", "5", "40", "30", "150", "10", "350", "--cone-origin", "50", "50", "50"], infile, few)
        if ok or "Conflicting options" not in output:
            raise AssertionError("'--voronoi' with '--redshift-cone' was not refused")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def test_snapshot_part(tmpdir):
    """One file of a snapshot in several, given by its own name, is refused by both binaries (it would be read as the whole
    box) with the name that stands for them all; that name, a file merged from the parts whose header still gives their
    number, and a header without totals are read. The totals' high word counts. Gadget HDF5 and Gadget-2 binary."""
    name = "snapshot_part"
    import struct
    try:
        import h5py
        import numpy as np
    except ImportError:
        skip(name, "h5py/numpy not importable", required=False)
        return
    n, box, parts = 12, 10.0, 3
    q = (np.indices((n, n, n)).reshape(3, -1).T + 0.5) * (box / n)
    x = (q + 0.2 * box / n * np.sin(2 * np.pi * q[:, [1, 2, 0]] / box)) % box

    def hdf5(file, rows, files, total, high=0):
        with h5py.File(os.path.join(tmpdir, file), "w") as f:
            h = f.create_group("Header")
            h.attrs.create("NumPart_ThisFile", np.array([0, len(rows), 0, 0, 0, 0], np.int32))
            if total is not None:
                h.attrs.create("NumPart_Total", np.array([0, total, 0, 0, 0, 0], np.uint32))
                h.attrs.create("NumPart_Total_HighWord", np.array([0, high, 0, 0, 0, 0], np.uint32))
            h.attrs.create("MassTable", np.array([0, 1.0, 0, 0, 0, 0]))
            h.attrs.create("NumFilesPerSnapshot", np.int32(files))
            for k, v in (("BoxSize", box), ("Time", 1.0), ("Redshift", 0.0), ("Omega0", 0.3), ("OmegaLambda", 0.7), ("HubbleParam", 0.7)):
                h.attrs.create(k, np.float64(v))
            g = f.create_group("PartType1")
            for k, v in (("Coordinates", x[rows]), ("InitialCoordinates", q[rows]), ("Velocities", 0 * x[rows])):
                g.create_dataset(k, data=v.astype(np.float32))
            g.create_dataset("ParticleIDs", data=np.asarray(rows, np.uint64))

    def binary(file, rows, files, total):
        header = struct.pack("<6i6d2d2i6i2id", 0, len(rows), 0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0.0, 0, 0,
                             0, total, 0, 0, 0, 0, 0, files, box).ljust(256, b"\0")
        with open(os.path.join(tmpdir, file), "wb") as f:
            for block in (header, x[rows].astype("<f4").tobytes(), np.zeros((len(rows), 3), "<f4").tobytes(), np.asarray(rows, "<u4").tobytes()):
                f.write(struct.pack("<i", len(block)) + block + struct.pack("<i", len(block)))

    every = np.arange(n ** 3)
    for i, rows in enumerate(np.array_split(every, parts)):
        hdf5(f"part_099.{i}.hdf5", rows, parts, n ** 3)
        binary(f"part_004.{i}", rows, parts, n ** 3)
    hdf5("merged.hdf5", every, parts, n ** 3)
    hdf5("no_totals.hdf5", every, parts, 0)
    hdf5("no_total.hdf5", every, parts, None)
    hdf5("high_word.hdf5", every, parts, n ** 3, high=1)
    ps_bin = os.path.join(os.path.dirname(DTFE_BIN), "PS-" + os.path.basename(DTFE_BIN))
    lattice = ["--ps-elements", "lattice-linear", "--ps-lattice-ids"]
    # the file, its options, the name the refusal gives (None: it is read)
    cases = [("part_099.1.hdf5", [], "part_099.%i.hdf5"), ("part_099.%i.hdf5", [], None), ("merged.hdf5", [], None), ("no_totals.hdf5", [], None),
             ("no_total.hdf5", [], None), ("high_word.hdf5", [], "of the 4294969024 particles"),
             ("part_004.0", ["-i", "101"], "part_004.%i"), ("part_004.%i", ["-i", "101"], None)]
    runs = [(DTFE_BIN, *c) for c in cases]
    if os.path.isfile(ps_bin):
        runs += [(ps_bin, *c) for c in cases if not c[1]] + [(ps_bin, "part_099.1.hdf5", lattice, "part_099.%i.hdf5"), (ps_bin, "part_099.%i.hdf5", lattice, None)]
    try:
        for b, file, options, want in runs:
            what = f"{os.path.basename(b)} {file} {' '.join(options)}"
            r = subprocess.run([b, os.path.join(tmpdir, file), os.path.join(tmpdir, "out_part"), "-g", "8", "-f", "density_a", "--mpc-unit", "1",
                                "--periodic", *options], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
            out = r.stdout + r.stderr
            if want is None:
                if r.returncode:
                    raise AssertionError(f"{what}: exit {r.returncode}, {out.strip().splitlines()[-1:]}")
                den = np.fromfile(os.path.join(tmpdir, "out_part.a_den"), "<f8" if PRECISION == "double" else "<f4")
                assert_close(den.mean(), 1.0, 1e-3, what)
            elif r.returncode != 1 or want not in out or "'%i'" not in out:
                raise AssertionError(f"{what}: exit {r.returncode}, not refused with '{want}': {out.strip().splitlines()[-1:]}")
        report(name, True)
    except AssertionError as e:
        report(name, False, str(e))


def main():
    global VERBOSE

    parser = argparse.ArgumentParser(description="DTFE integration tests")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--update-ref", action="store_true",
                        help="Regenerate reference files")
    args = parser.parse_args()
    VERBOSE = args.verbose

    if not os.path.isfile(DTFE_BIN) and PRECISION == "double":
        # a skip, unless the stage built the pair and requires it (LAMINA_TEST_REQUIRED=1)
        print(("FAIL (required): " if REQUIRED else "SKIP: ")
              + f"{DTFE_BIN} is not built (make DTFE PS-DTFE DOUBLE=1 builds the double pair)")
        sys.exit(1 if REQUIRED else 0)
    if not os.path.isfile(DTFE_BIN):
        print(f"ERROR: DTFE binary not found at {DTFE_BIN}")
        print("Build it first with: make DTFE")
        sys.exit(1)

    print(f"Running DTFE tests (binary: {DTFE_BIN})")
    print()

    tmpdir = tempfile.mkdtemp(prefix="dtfe_test_")
    try:
        test_uniform_lattice_density(tmpdir)
        test_reproducibility(tmpdir)
        test_grid_resolution_convergence(tmpdir)
        test_density_peak_location(tmpdir)
        test_positions_only_input(tmpdir)
        test_density_positivity(tmpdir)
        test_output_size_matches_grid(tmpdir)
        test_weight_scaling_invariance(tmpdir)
        test_nonuniform_weight_effect(tmpdir)
        test_raw_binary_reader(tmpdir)
        test_text_reader_zero_velocity(tmpdir)
        test_gadget_mass_block_skip(tmpdir)
        test_thin_region_threads(tmpdir)
        test_mass_assignment_periodic_faces(tmpdir)
        test_mass_assignment_thin_partitions(tmpdir)
        test_partition_split_never_empty(tmpdir)
        test_mass_assignment_centroid(tmpdir)
        test_fractional_region_noncubic(tmpdir)
        test_hi_reader_species_guard(tmpdir)
        test_unreadable_hdf5_input(tmpdir)
        test_header_format(tmpdir)
        test_partition_index_text(tmpdir)
        test_poisson(tmpdir)
        test_voronoi(tmpdir)
        test_snapshot_part(tmpdir)
        test_exact_average_lattice(tmpdir)
        test_exact_average_convergence(tmpdir)
        test_regression(tmpdir, update_ref=args.update_ref)
    finally:
        shutil.rmtree(tmpdir)

    print()
    total = PASSED + FAILED
    print(f"Results: {PASSED}/{total} passed", end="")
    if SKIPPED:
        print(f", {SKIPPED} skipped", end="")
    if FAILED:
        print(f", {FAILED} FAILED")
    else:
        print()

    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
