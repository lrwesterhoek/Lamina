#!/usr/bin/env python3
"""A run in one sweep of the box, or not (src/sweep_only.h): what keeps a run off it, in words; LAMINA_SWEEP_ONLY=1, which makes that
an error; and a sweep that is killed.
  S1  every option that keeps a run off the sweep, by its own reason, in both programs: with the switch the run ends with it and
      leaves no file
  S2  a run that gives the sweep up once it has read its particles
  S3  a run that starts from a kept mean density
  S4  without the switch the run goes on: the log says the reason, and LAMINA_SWEEP_ONLY_LIST has one line for it, two for the two
      passes of '--interlace'
  S5  runs that the switch lets through, and that leave nothing in the list
  S6  a sweep killed in the middle (LAMINA_TEST_EXIT_AFTER_PLANES), its particles in memory or on disk: no file under its final name,
      the progress file stays; the next run takes the leftovers away and makes the same bytes
  S7  LAMINA_VERBOSE=3 says how many exact signs the tessellations took, and how many of them longer numbers gave; those of a tessellation
      that is made again with a wider margin count too
  S8  tests/ci_suite.sh strict, in a tree of stand-ins: a run in another working folder is listed although STRICT_OUT is relative,
      and the stage after it runs without the switch
Usage: tests/sweep_only_test.py [--no-build]"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys

import h5py
import numpy as np

from ps_test_helpers import DOUBLE, binary, make_cmd, require, run

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("LAMINA_TEST_TMP") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "dtfe-tests"), "sweep_only_test")
OFF = "not in one sweep of the box ("
failed = 0


def check(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"   {'PASS' if ok else 'FAIL'}  {label}{'' if not detail else ': ' + detail}", flush=True)


def snapshot(name, *options):
    path = os.path.join(TMP, name + ".hdf5")
    run([sys.executable, os.path.join(HERE, "generate_ps_test_data.py"), "--out", path, "--box", "100", *map(str, options)], echo=None, quiet=True)
    return path


def program(name, snap, tag, *options, periodic=True, **env):
    """The run's status, its files by their endings (bytes) and what it printed."""
    for file in files_of(tag):
        os.unlink(file)
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("LAMINA_SWEEP_ONLY") and k not in ("LAMINA_PS_SWEEP", "LAMINA_STD_SWEEP")},
           "LAMINA_VERBOSE": "3", **env}
    p = subprocess.run([os.path.abspath(binary(name)), snap, os.path.join(TMP, tag), *([] if snap == "none" else ["--input-format", "105", "--mpc-unit", "1"]),
                        *(["--periodic"] if periodic else []), *map(str, options)], capture_output=True, text=True, errors="replace", env=env, stdin=subprocess.DEVNULL)
    files = {}
    for file in files_of(tag):
        with open(file, "rb") as f:
            files[os.path.basename(file)[len(tag):]] = f.read()
    return p.returncode, files, re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + p.stderr)


def files_of(tag):
    return [os.path.join(TMP, f) for f in sorted(os.listdir(TMP)) if f.startswith(tag + ".") and os.path.isfile(os.path.join(TMP, f))]


def outputs(files):
    return [end for end in files if not end.startswith(".runlog")]


def stopped(label, why, name, snap, *options, function="DTFE", **more):
    """The run ends at the switch, for the reason 'why', and leaves no output."""
    status, files, said = program(name, snap, "s", *options, LAMINA_SWEEP_ONLY="1", **more)
    told = " ".join(said.split("LAMINA_SWEEP_ONLY=1 ends this run", 1)[1].split()) if "LAMINA_SWEEP_ONLY=1 ends this run" in said else ""
    check(label, status == 1 and f"in {function}() (" in told and why in told and "run it without that variable" in told and not outputs(files),
          told[:230] if told else f"exit {status}: " + " | ".join(said.splitlines()[-4:])[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    if DOUBLE:
        print("SKIP: the sweep is of the single-precision build")
        return
    if not ap.parse_args().no_build:
        subprocess.run([*make_cmd(), "DTFE"], check=True, stdout=subprocess.DEVNULL)
    os.environ["LAMINA_PARTICLE_STORE_KEEP_GB"] = "0"     # (a full disk is no reason here: the stores are small)
    PS, STD = "PS-DTFE", "DTFE"
    require(binary(PS))
    require(binary(STD))
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(os.path.join(TMP, "cache"))
    print("=" * 60 + "\n One sweep of the box, and what leaves it\n" + "=" * 60)
    few, waves = (snapshot(f"waves{n}", "--n", n, "--crossed-waves", "--jitter-frac", 0.05) for n in (12, 24))
    cache = os.path.join(TMP, "cache")
    points = os.path.join(TMP, "points.dat")
    np.random.default_rng(1).uniform(0, 100, (50, 3)).astype("<f8").tofile(points)

    def field(*names):
        return ("--grid", 16, "--field", *names)
    both, plain = field("density_a", "velocity_a"), field("density")

    shared = [((*field("density_a"), "--sph", 20), {}, "'--sph' puts the particles on the grid"),
              ((*both, "--sampled"), {}, "the averages are sampled: --sampled"),
              ((*both, "--subsamples", 8), {}, "the averages are sampled: "),
              (both, {"LAMINA_EXACT_AVERAGE": "0"}, "LAMINA_EXACT_AVERAGE=0"),
              (both, {"periodic": False}, "the box is not periodic"),
              ((*both, "--resume"), {}, "'--resume' continues a run in partitions"),
              ((*field("gradient_a"), "--per-tet-gradient"), {}, "tetrahedron by tetrahedron")]
    print("\n>> S1: PS-DTFE")
    for options, env, why in [*shared,
                              ((*both, "--partition", 2, 2, 2), {}, "'--partition' splits the box"),
                              ((*both, "--ps-cell-streams", 4), {"LAMINA_CELL_STREAMS_JOIN": "cubes"}, "LAMINA_CELL_STREAMS_JOIN is not 'faces'"),
                              (both, {"LAMINA_PS_SWEEP": "0"}, "LAMINA_PS_SWEEP=0"),
                              ((*both, "--max-concurrent", 2), {}, "'--max-concurrent' counts partitions"),
                              ((*both, "--serve", "--ps-flat-tets"), {}, "'--serve' keeps the tessellation"),
                              ((*both, "--ps-flat-tets"), {}, "'--ps-flat-tets'"),
                              ((*both, "--ps-diagnostics"), {}, "the '.tetTouch' of '--ps-diagnostics'"),
                              ((*plain, "--partition", 2, 2, 2), {}, "'--partition' splits the box"),
                              ((*field("density", "density_a"), "--sampled"), {}, "the averages are sampled: --sampled"),
                              (field("density", "dispersion"), {}, "the values at the cell centres have no 'dispersion'"),
                              ((*both, "--ps-halo-release", 300), {}, "'--ps-halo-release' takes tetrahedra apart"),
                              ((*both, "--ps-caustics", "--ps-caustic-cusps"), {}, "'--ps-caustic-cusps' needs each tetrahedron's neighbours"),
                              ((*field("density_a"), "--ps-map"), {}, "'--ps-map' has a deposit of its own"),
                              *[(both, {k: v}, k) for k, v in (("LAMINA_FLAT_PARTITION", "0"), ("LAMINA_MESH_DEPOSIT", "0"), ("LAMINA_MASS_AUDIT", "1"), ("LAMINA_TEST_NAN_SHARE", "100"),
                                                               ("LAMINA_TEST_EXACT_R3D", "1"), ("LAMINA_DEPOSIT_SLABS", "1"), ("LAMINA_TEST_FX_BOUNDS", "1"), ("LAMINA_TEST_DEGREES", "1"))]]:
        stopped(f"S1 {' '.join(map(str, [*options[2:], *(f'{k}={v}' for k, v in env.items())])).replace(TMP + os.sep, '')}", why, PS, few, *options, **env)
    print("\n>> S1: DTFE")
    for options, env, why in [*shared,
                              ((*both, "--serve"), {}, "'--serve' keeps the tessellation"),
                              ((*both, "--sample-points", points), {}, "'--sample-points' asks for values at points"),
                              ((*field("density_a"), "--voronoi"), {}, "'--voronoi' takes the volumes of Voronoi cells"),
                              ((*both, "--partition", 2, 2, 2), {}, "'--partition' splits the box"),
                              ((*both, "--partition", 2, 2, 2, "--partition-index", 1), {}, "'--partition-index' computes one partition"),
                              ((*both, "--average-method", 2), {}, "the averages are sampled: "),
                              ((*both, "--redshift-cone", 10, 40, 60, 90, 0, 30, "--cone-origin", 0, 0, 0), {"periodic": False}, "the cells of '--redshift-cone' are no boxes"),
                              (both, {"LAMINA_STD_SWEEP": "0"}, "LAMINA_STD_SWEEP=0"),
                              ((*both, "--tessellation-cache", cache), {}, "'--tessellation-cache' keeps the tessellation"),
                              ((*field("scalar_a"), "--approx-phase-space-density"), {}, "'--approx-phase-space-density' tessellates the velocities too"),
                              (field("density_a", "triangulation"), {}, "it makes the density, the velocity, the momentum, the scalars and their gradients alone")]:
        stopped(f"S1 {' '.join(map(str, [*options[2:], *(f'{k}={v}' for k, v in env.items())])).replace(TMP + os.sep, '')}", why, STD, few, *options, **env)

    print("\n>> S2: the run gives the sweep up")
    tight = dict(LAMINA_RAM_GB="64", LAMINA_MEM_BUDGET_GB="0.01")
    stopped("S2 PS-DTFE over the memory budget", "it would take", PS, waves, "--grid", 40, *both[2:], **tight)
    stopped("S2 PS-DTFE with sample points, whose streams are estimated twice before that", "it would take", PS, waves, *both, "--sample-points", points, LAMINA_AUTO_MINN="1000", **tight)
    stopped("S2 DTFE over the memory budget", "one sweep of the whole box would take at least", STD, waves, *both, **tight)
    massless = os.path.join(TMP, "massless.hdf5")
    shutil.copy(waves, massless)
    with h5py.File(massless, "a") as f:
        masses = np.full(len(f["PartType1/ParticleIDs"]), 1., "<f4")
        masses[77] = 0
        f["PartType1"].pop("Masses", None)
        f["PartType1/Masses"] = masses
        f["Header"].attrs["MassTable"] = np.zeros(6)
    stopped("S2 PS-DTFE, a particle without a mass", "the particle with ID 78 has no mass", PS, massless, *both)
    stopped("S2 DTFE, a particle without a mass", "particle 77 (counted from 0, as they are read) has the mass 0", STD, massless, *both)

    print("\n>> S3: runs whose options do not show it")
    kept = os.path.join(TMP, "kept")
    os.makedirs(kept)
    window = ("--grid", 32, "--field", "density_a", "--grid-window", 20, 60, 20, 60, 20, 60, "--partition", 2, 2, 2, "--tessellation-cache", kept)
    status, files, _ = program(PS, waves, "k", *window)
    check("S3 a window whose tessellations are kept", status == 0 and ".a_den" in files)
    stopped("S3 ... its next run, which reads no particles", "the particles are not read: the mean density is a kept one", PS, waves, *window)

    print("\n>> S4: the run goes on, and is listed")
    note = os.path.join(TMP, "list.tsv")
    massless_why = "particle 77 (counted from 0, as they are read) has the mass 0"
    for name, options, why, times in ((PS, (*both, "--partition", 2, 2, 2), "'--partition' splits the box", 1),
                                      (STD, (*both, "--partition", 2, 2, 2), "'--partition' splits the box", 1),
                                      (PS, (*both, "--sampled", "--interlace"), "the averages are sampled: --sampled", 2),
                                      (STD, (*both, "--sampled", "--interlace"), "the averages are sampled: --sampled", 2), (STD, both, massless_why, 1)):
        if os.path.exists(note):
            os.unlink(note)
        snap = massless if why == massless_why else few
        status, files, said = program(name, snap, "l", *options, LAMINA_SWEEP_ONLY_LIST=note)
        with open(note) as f:
            lines = [line.rstrip("\n").split("\t") for line in f]
        told = said.count(OFF + why) if times == 2 or "--partition" in options else said.count(f"does not take this run ({why}): the partitioned way")
        check(f"S4 {name} {' '.join(map(str, options[2:]))}", status == 0 and ".a_den" in files and told == times and len(lines) == times
              and all(place == "DTFE" and reason == why and snap in command for place, reason, command in lines), f"{told} in the log, listed {[line[:2] for line in lines]}")
    os.unlink(note)
    status, _, _ = program(PS, few, "l", *both, "--partition", 2, 2, 2, LAMINA_SWEEP_ONLY="1", LAMINA_SWEEP_ONLY_LIST=note)
    with open(note) as f:
        check("S4 with the switch too it is listed once", status == 1 and len(f.readlines()) == 1)
    os.unlink(note)
    status, _, said = program(PS, few, "l", *field("density_a"), "--sph", 20, LAMINA_SWEEP_ONLY_LIST=os.path.join(TMP, "nowhere", "list.tsv"))
    check("S4 a list that cannot be written ends the run", status == 1 and "LAMINA_SWEEP_ONLY_LIST" in said and "cannot be opened" in " ".join(said.split()), f"exit {status}")

    print("\n>> S5: what the switch lets through")
    store = os.path.join(TMP, "store")
    os.makedirs(store)
    for name, options in ((PS, both), (STD, both), (PS, (*both, "--particle-store", store)), (STD, (*both, "--particle-store", store)), (STD, (*both, "--interlace")),
                          (PS, (*field("density_a", "gradient_a"), "--ps-caustics")), (PS, field("dispersion_a", "momentum_a", "velocityStd_a", "densityGradient_a", "velocityRho_a", "shearRho_a", "scalar_a", "scalarGradient_a")), (PS, field("density", "gradient", "scalar")), (PS, field("density", "velocity", "density_a", "shear_a")), (STD, field("gradient_a", "shear_a")), (STD, field("density_a", "scalar_a")),
                          (STD, field("density", "velocity", "gradient", "scalar")), (STD, (*field("density_a", "momentum_a", "densityGradient_a", "scalar_a", "scalarGradient_a", "density"), "--interlace")),
                          (STD, (*both, "--region", 0, 0.5, 0.75, 1.25, 0, 0.5)), (STD, (*field("density_a", "gradient_a", "velocity"), "--region-mpc", -10, 20, 30, 60, 0, 100, "--interlace")),
                          (STD, (*both, "--particle-fraction", 0.9)), (STD, (*field("density_a"), "--poisson", 24)),
                          (PS, (*both, "--tessellation-cache", cache)), (PS, (*field("density", "density_a"), "--tessellation-cache", cache, "--flat-mesh")),
                          (PS, (*both, "--grid-window", 20, 70, 30, 60, 0, 40)), (PS, (*field("density", "velocity"), "--point-values")),
                          (PS, (*both, "--sample-points", points)), (PS, (*both, "--ps-cell-streams", 4)), (PS, (*both, "--ps-elements", "smooth")), (PS, ("--grid", 16, "--ps-annihilation")),
                          (PS, (*both, "--cic")), (STD, (*both, "--ngp")), (STD, (*both, "--cic")), (STD, (*both, "--tsc", "--region", 0, 0.5, 0.75, 1.25, 0, 0.5)), (STD, (*both, "--pcs", "--interlace"))):
        if os.path.exists(note):
            os.unlink(note)
        status, files, said = program(name, "none" if "--poisson" in options else few if options == both else waves, "t", *options, LAMINA_SWEEP_ONLY="1", LAMINA_SWEEP_ONLY_LIST=note)
        check(f"S5 {name} {' '.join(map(str, options[2:])).replace(TMP + os.sep, '')}", status == 0 and outputs(files) and OFF not in said and not os.path.exists(note), f"exit {status}")
    for more in ((), ("--tessellation-cache", cache)):
        status, _, said = program(PS, waves, "t", "--serve", *more, LAMINA_SWEEP_ONLY="1", LAMINA_SWEEP_ONLY_LIST=note)
        check(f"S5 a server of points{' ' + more[0] if more else ''}: its partitions are tessellated as a sweep's", status == 0 and OFF not in said and not os.path.exists(note), f"exit {status}")

    print("\n>> S6: a sweep killed in the middle")
    for name, more in ((PS, ("--ps-cell-streams", 4)), (STD, ()), (PS, ("--particle-store", store)), (STD, ("--particle-store", store))):
        options = ("--grid", 48, "--field", "density_a", "velocity_a", *more)
        _, whole, _ = program(name, waves, "c", *options)
        status, files, said = program(name, waves, "d", *options, LAMINA_TEST_EXIT_AFTER_PLANES="16")
        half = [end for end in files if ".unfinished." in end]
        check(f"S6 {name}{' with its particles on disk' if store in more else ' with the streams of its cells' if more else ''}: killed after 16 of 48 planes, only unfinished files and the progress are left", status in (-9, 137)
              and len(half) >= 2 and ".runlog.progress" in files and sorted(files) == sorted([*half, ".runlog.progress"]), f"exit {status}, {sorted(files)}")
        p = subprocess.run([os.path.abspath(binary(name)), waves, os.path.join(TMP, "d"), "--input-format", "105", "--mpc-unit", "1", "--periodic", *map(str, options)], capture_output=True)
        after = {os.path.basename(file)[1:]: open(file, "rb").read() for file in files_of("d")}
        check("S6 ... the next run takes them away and makes the grids", p.returncode == 0 and outputs(whole) == outputs(after) and all(after[end] == whole[end] for end in outputs(whole))
              and not os.listdir(store), f"exit {p.returncode}, {sorted(after)}, in the store's folder: {os.listdir(store)}")

    print("\n>> S7: the exact signs")
    lattice = snapshot("lattice", "--n", 24, "--crossed-waves", "--jitter-frac", 0)
    for name in (PS, STD):
        counts = []
        for snap, level in ((lattice, "3"), (waves, "3"), (lattice, "2")):
            _, _, said = program(name, snap, "e", *both, LAMINA_VERBOSE=level)
            counts += re.findall(r"exact signs of the tessellations: (\d+) from whole numbers of a fixed width, (\d+) from longer ones", said)
        check(f"S7 {name}: a lattice asks for many, waves for few; the log at level 2 has none", len(counts) == 2 and int(counts[0][0]) > 24 ** 3 > int(counts[1][0]), str(counts))
    # (a margin of one spacing is too small for every partition: each is tessellated some times, the last with less than the default's)
    asked = []
    for margin in ("3", "1"):
        _, _, said = program(PS, lattice, "e", *both, LAMINA_FLAT_PADDING=margin)
        asked.append([int(n) for n in re.search(r"exact signs of the tessellations: (\d+) from whole numbers of a fixed width, (\d+) from longer ones", said).groups()])
    check("S7 PS-DTFE: the tessellations with too small a margin count too", all(again > 1.5 * once for once, again in zip(*asked)), str(asked))

    print("\n>> S8: the stage 'strict' of tests/ci_suite.sh")
    tree = os.path.join(TMP, "tree")
    for file in ("tests/ci_suite.sh", "tests/lib.sh", "scripts/legacy_env.sh", "scripts/h5py_python.sh"):
        os.makedirs(os.path.dirname(os.path.join(tree, file)), exist_ok=True)
        shutil.copy(os.path.join(HERE, os.pardir, file), os.path.join(tree, file))
    leaving = shlex.join([os.path.abspath(binary(PS)), few, os.path.join(TMP, "u"), "--input-format", "105", "--mpc-unit", "1", "--periodic", *map(str, field("density_a")), "--sph", "20"])
    for suite, does in (("ps_smoke_test", f"mkdir -p elsewhere; cd elsewhere; {leaving}"), ("ps_2d_check", 'echo "the switch: ${LAMINA_SWEEP_ONLY-none}"')):
        with open(os.path.join(tree, "tests", suite + ".sh"), "w") as f:
            f.write("#!/usr/bin/env bash\n" + does + "\n")
        os.chmod(f.name, 0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LAMINA_SWEEP_ONLY")}
    p = subprocess.run(["bash", os.path.join(tree, "tests", "ci_suite.sh"), "strict", "2d"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                       env={**env, "PYTHON": sys.executable, "STRICT_SUITES": "ps_smoke_test", "STRICT_OUT": "lists"})
    check("S8 a suite that starts its run in another folder, STRICT_OUT relative: the run is ended and listed", "FAIL  ps_smoke_test: 1 run(s) leave the sweep" in p.stdout
          and "'--sph' puts the particles on the grid without a tessellation" in p.stdout, " | ".join((p.stdout + p.stderr).splitlines()[:6])[:400])
    check("S8 ... it fails no build, and the next stage runs without the switch", p.returncode == 0 and "the switch: none" in p.stdout, f"exit {p.returncode}")
    print("\n   " + ("ALL PASS" if not failed else f"{failed} FAILED"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
