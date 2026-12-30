#!/usr/bin/env python3
"""The coarse and the fast-read copies that DTFE and PS-DTFE make with their grids ('--coarse-copies', '--fast-read-copies';
src/grid_copies.h) against those that 'lamina coarse' and 'lamina bricks' make of the same grids.
  K1  every way a run makes its grids (standard DTFE's and PS-DTFE's sweep, their partitions, the lattice, grids in memory): the grids are
      those of a run without the copies, the copies are lamina's byte for byte, the run's record vouches for them, lamina finds them up to
      date, and the manifest is then the one of lamina's own copies
  K2  the same where the cells a side are no multiple of a brick's 32, for levels that do not divide each other or the grid
  K3  one thread, many threads, hardly any memory (the planes are read again): the same copies
  K4  'lamina coarse' and 'lamina bricks' make what a run with fewer copies left out, and only that; the copies of an earlier run are not
      taken for a later one's
  K5  a run killed half way leaves no copy under its name, and the next one takes the leftovers away
  K6  a full disk and '--keep-free-gb': the run says which copies it leaves out, and its grids are whole
  K7  what has no copies says so (boxes, text files); wrong values are refused
  K8  a disk that fills up while the run writes: the copies give their room to the run's own files, which are those of a run without copies;
      on a small disk of its own too, where one can be mounted (Linux, root)
  K9  a sweep whose memory is not short reads no plane again
  K10 the memory plan of every way that makes them plane by plane counts them
  K11 a 'lamina coarse' that ends half way leaves the record of the copies that it does not write
Usage: tests/grid_copies_test.py [--no-build]"""
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from _copies import coarse_copies  # noqa: E402
from dtfelib import io as IO  # noqa: E402

TMP = Path(os.environ.get("LAMINA_TEST_TMP", "/tmp/dtfe-tests")) / "grid_copies"
SIX = ["density_a", "velocity_a", "gradient_a", "divergence_a", "shear_a", "vorticity_a"]
STD, PS = ROOT / "DTFE", ROOT / "PS-DTFE"
# (the free memory: whatever else runs, the runs are planned alike)
ENV = {**{k: v for k, v in os.environ.items() if k not in ("LAMINA_PS_SWEEP", "LAMINA_STD_SWEEP", "LAMINA_FREE_DISK_GB")},
       "LAMINA_VERBOSE": "3", "LAMINA_RUN_MODE": "performance", "LAMINA_RAM_GB": "16", "LAMINA_FREE_GB": "12"}
failed = 0


def check(label, ok, note=""):
    global failed
    failed += not ok
    print(f"  {'PASS' if ok else 'FAIL'} {label}{' (' + str(note) + ')' if note != '' and not ok else ''}", flush=True)


def snapshot(name, *options):
    path = TMP / (name + ".hdf5")
    subprocess.run([sys.executable, ROOT / "tests" / "generate_ps_test_data.py", "--out", path, "--box", "100", *map(str, options)], check=True, stdout=subprocess.DEVNULL)
    return path


def in_a_slab(name, like):
    """Random particles in a slab across x in the box of 'like': the tetrahedra across the empty rest reach planes that are written already."""
    rng, path = np.random.default_rng(6), TMP / (name + ".hdf5")
    x = rng.uniform(0, 1, (12000, 3)) * [16, 100, 100] + [74, 0, 0]
    with h5py.File(like) as f, h5py.File(path, "w") as g:
        header = g.create_group("Header")
        for k, v in f["Header"].attrs.items():
            header.attrs[k] = np.where(np.arange(6) == 1, len(x), 0) if k.startswith("NumPart_T") else v
        g["PartType1/Coordinates"], g["PartType1/ParticleIDs"] = x, np.arange(len(x)) + 1
        g["PartType1/Velocities"] = (100 * np.sin(2 * np.pi * x[:, [1, 2, 0]] / 100)).astype("f4")
    return path


def command(binary, snap, out, *options):
    return [str(binary), str(snap), str(out), "--input-format", "105", "--mpc-unit", "1", "--periodic", *map(str, options)]


def run(binary, snap, out, *options, fresh=True, code=0, **env):
    """The run's output root and what it printed."""
    out = TMP / out / "out"
    if fresh:
        shutil.rmtree(out.parent, ignore_errors=True)
    out.parent.mkdir(exist_ok=True)
    p = subprocess.run(command(binary, snap, out, *options), capture_output=True, text=True, env={**ENV, **{k: str(v) for k, v in env.items()}})
    text = p.stdout + p.stderr
    if p.returncode != code:
        print("\n".join("      | " + line for line in text.splitlines()[-15:]))
        check(f"{out.parent.name}: the run ends with {code}", False, p.returncode)
    return out, text


def lamina(step, root, *options):
    p = subprocess.run([ROOT / "lamina", step, root, *map(str, options)], capture_output=True, text=True)
    if p.returncode:
        check(f"lamina {step} {root}", False, p.stdout + p.stderr)
    return p.stdout + p.stderr


def copies(root):
    """The copies in the folders beside the grids: name -> bytes."""
    return {str(f.relative_to(root.parent)): f.read_bytes() for d in root.parent.iterdir() if d.is_dir() for f in d.iterdir() if f.suffix != ".json"}


def grids(root):
    return {f.name: f.read_bytes() for f in root.parent.iterdir() if f.is_file() and not re.search(r"\.(json|txt|log|runlog.*)$", f.name)}


def by_lamina(root, levels):
    """The same grids (contents and times) in another folder, with lamina's copies."""
    other = root.parent.with_name(root.parent.name + "-lamina") / root.name
    shutil.rmtree(other.parent, ignore_errors=True)
    other.parent.mkdir()
    for f in root.parent.iterdir():
        if f.is_file() and not f.name.endswith(".manifest.json"):
            shutil.copy2(f, other.parent)
    if levels:
        lamina("coarse", other, "--levels", *levels)
    lamina("bricks", other, "--all")
    return other


def differences(a, b):
    return sorted(set(a) ^ set(b)) + sorted(k for k in set(a) & set(b) if a[k] != b[k])


def as_lamina(label, root, levels, used, without, but=()):
    """The run's copies are lamina's, and lamina takes them for its own; its grids are the bytes of the run 'without' (but for these)."""
    other = by_lamina(root, levels)
    mine, its = copies(root), copies(other)
    check(f"{label}: lamina's copies byte for byte", bool(mine) and not differences(mine, its), differences(mine, its)[:6])
    a, b = grids(root), grids(without)
    check(f"{label}: the grids of a run without copies", set(a) == set(b) and not set(differences(a, b)) - set(but), differences(a, b)[:6])
    # the run's record before lamina has seen it, then lamina: nothing is made again, and its record is the usual one
    found = {lv: coarse_copies(root, lv) for lv in used}
    check(f"{label}: the run's record vouches for them", all(found.values()) and found == {lv: coarse_copies(other, lv) for lv in used}, found)
    before = {f: f.stat().st_mtime_ns for d in root.parent.iterdir() if d.is_dir() for f in d.iterdir() if f.suffix != ".json"}
    said = (lamina("coarse", root, "--levels", *levels) if levels else "up to date") + lamina("bricks", root, "--all")
    after = {f: f.stat().st_mtime_ns for d in root.parent.iterdir() if d.is_dir() for f in d.iterdir() if f.suffix != ".json"}
    check(f"{label}: up to date for lamina", said.count("up to date") == 2 and before == after, said)
    a, b = (IO.manifest_path(r).read_text() for r in (root, other))
    check(f"{label}: lamina's manifest, and no stamp left beside it", a == b and not list(root.parent.glob("*/*.json")), f"{a}\n{b}")
    shutil.rmtree(other.parent)


def main():
    if "--no-build" not in sys.argv:
        subprocess.run(["make", "DTFE", "PS-DTFE", "lamina"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    for binary in (STD, PS, ROOT / "lamina"):
        if not binary.exists():
            print(f"SKIP: no {binary}")
            return 0
    if os.path.ismount(TMP / "small_disk"):       # (K8's, of a test that was stopped)
        subprocess.run(["umount", TMP / "small_disk"], check=True)
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    waves = snapshot("waves", "--n", 28, "--crossed-waves", "--amplitude-factor", 1.4)
    lattice = snapshot("lattice", "--n", 24, "--crossed-waves", "--amplitude-factor", 1.4, "--jitter-frac", 0)
    two = ["density_a", "velocity_a"]
    std, ps = ["--exact", "--padding", 15], ["--exact", "--padding", 50, "--ps-vertex-mass"]
    in_sweep, in_ps_sweep = "in one sweep along x", "the exact averages in one sweep of the box"

    def both(label, binary, snap, grid, levels, *options, used=None, says=None, but=(), **env):
        """The run with the copies and the one without, against lamina."""
        plain, _ = run(binary, snap, "plain", "--grid", grid, *options, **env)
        root, said = run(binary, snap, "with", "--grid", grid, *options, "--coarse-copies", *levels, "--fast-read-copies", "all", **env)
        if says is not None:
            check(f"{label}: the way it is about", says in said and "does not take this run" not in said and ("With the grids' planes: " in said) == ("sweep" in says), said[-3000:])
        check(f"{label}: the run says what it made", "Made with the grids: " in said and "fast-read copies of" in said, said[-1500:])
        as_lamina(label, root, levels, used or levels, plain, but)
        return said

    for grid, levels, used, k in ((64, (32, 16), None, "K1"), (72, (36, 24, 18, 50), (36, 24, 18), "K2")):
        both(f"{k} DTFE's sweep, {grid}^3", STD, waves, grid, levels, "--field", *SIX, *std, used=used, says=in_sweep)
        both(f"{k} PS-DTFE's sweep, {grid}^3", PS, waves, grid, levels, "--field", *two, *ps, "--ps-caustics", used=used, says=in_ps_sweep, LAMINA_PS_SWEEP=1)
        both(f"{k} PS-DTFE in partitions, {grid}^3", PS, waves, grid, levels, "--field", *SIX, "dispersion_a", *ps, "--ps-caustics", "--partition", 2, 2, 2, used=used,
             says="8 partitions")
    said = both("K1 planes changed after they were written", STD, in_a_slab("slab", waves), 64, (32, 16), "--field", *SIX, *std, says=in_sweep, LAMINA_SWEEP_TASK=4000)
    check("K1 ... and there are some", "planes read back at the end" in said, said[-3000:])
    both("K1 DTFE's sweep with its grids in memory", STD, waves, 64, (32, 16), "--field", *two, "divergence_a", *std, LAMINA_SWEEP_WRITE=0)
    both("K1 DTFE in partitions", STD, waves, 64, (32, 16), "--field", *two, "gradient_a", *std, "--partition", 2, 2, 2, LAMINA_STD_SWEEP=0)
    both("K1 DTFE's samples, averaged and at the cells' centres", STD, waves, 64, (32, 16), "--field", "density", "velocity", "density_a", "velocity_a", "--sampled")
    both("K1 PS-DTFE's values at the cell centres beside averages", PS, waves, 64, (32, 16), "--field", *two, "density", "gradient", *ps, LAMINA_PS_SWEEP=1)
    said = both("K1 PS-DTFE's values at the cell centres, the averages in partitions", PS, waves, 64, (32, 16), "--field", *two, "density", "gradient", *ps,
                LAMINA_MEM_BUDGET_GB=0.01, LAMINA_AUTO_MINN=1000)
    check("K1 ... which they are", "the fields at the cell centres in one sweep" in said and "in partitions instead" in said, said[-3000:])
    both("K1 PS-DTFE's values at the cell centres", PS, waves, 64, (32, 16), "--field", "density", "velocity", LAMINA_PS_SWEEP=1)
    both("K1 PS-DTFE's lattice", PS, lattice, 64, (32, 16), "--field", *two, "dispersion_a", "--exact", "--ps-elements", "lattice-linear", "--ps-caustics",
         but=("out.a_velDisp", "out.a_velDispTensor"))      # (whose last digits are not the same in every run)

    # K3
    for name, binary, more, env in (("DTFE's sweep", STD, ["--field", *SIX, *std], {}), ("PS-DTFE's sweep", PS, ["--field", *two, *ps], {"LAMINA_PS_SWEEP": 1})):
        some = ["--grid", 64, *more, "--coarse-copies", 32, 16, "--fast-read-copies", "all"]
        first, _ = run(binary, waves, "threads", *some, **env, OMP_NUM_THREADS=2)
        want = copies(first)
        for label, other in (("one thread", {"OMP_NUM_THREADS": 1}), ("8 threads", {"OMP_NUM_THREADS": 8}),
                             ("no memory for the planes", {"OMP_NUM_THREADS": 2, "LAMINA_TEST_COPIES_ROOM": 0}),
                             ("memory for some of them", {"OMP_NUM_THREADS": 4, "LAMINA_TEST_COPIES_ROOM": 3e6})):
            root, said = run(binary, waves, "other", *some, **{**env, **other})
            check(f"K3 {name}: the same copies with {label}", len(want) > 5 and not differences(copies(root), want), differences(copies(root), want)[:6])
            if "ROOM" in " ".join(other):
                check(f"K3 {name}: ... which it says", "planes read back at the end" in said)

    # K4
    root, _ = run(STD, waves, "fewer", "--grid", 64, "--field", *SIX, *std, "--coarse-copies", 32, "--fast-read-copies", "main")
    check("K4 '--fast-read-copies main' and one level: these alone", {Path(f).parent.name for f in copies(root)} == {"coarse32", "bricks"}
          and {f for f in copies(root) if f.startswith("bricks")} == {"bricks/out.a_den", "bricks/out.a_vel"}, sorted(copies(root)))
    kept = {f: (root.parent / f).stat().st_mtime_ns for f in copies(root)}
    lamina("coarse", root, "--levels", 32, 16)
    lamina("bricks", root, "--all")
    other = by_lamina(root, (32, 16))
    check("K4 lamina makes the others, and only those", not differences(copies(root), copies(other)) and all((root.parent / f).stat().st_mtime_ns == t for f, t in kept.items()))
    check("K4 ... in one record", IO.manifest_path(root).read_text() == IO.manifest_path(other).read_text())
    # a later run of that name: its own copies count over the manifest's, and what it did not make is made again
    root, _ = run(STD, waves, "fewer", "--grid", 64, "--field", "density_a", "velocity_a", "--exact", "--padding", 20, "--coarse-copies", 32, fresh=False)
    check("K4 a later run's copies count, an earlier one's do not", {"a_den", "a_vel"} <= coarse_copies(root, 32) and not {"a_den", "a_vel"} & coarse_copies(root, 16),
          (coarse_copies(root, 32), coarse_copies(root, 16)))
    for f in root.parent.glob("out.a_vel?*"):
        f.unlink()
    said = lamina("coarse", root, "--levels", 32, 16) + lamina("bricks", root)
    other = by_lamina(root, (32, 16))
    a, b = copies(root), copies(other)
    check("K4 ... and lamina makes these", all(a.get(f) == b[f] for f in b if f.startswith("coarse")) and a["bricks/out.a_den"] == b["bricks/out.a_den"], said)

    # K5
    many = ["--grid", 192, "--field", *SIX, *std, "--coarse-copies", 96, "--fast-read-copies", "main"]
    folder = TMP / "killed"
    folder.mkdir()
    p = subprocess.Popen(command(STD, waves, folder / "out", *many), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**ENV, "OMP_NUM_THREADS": "2"})
    t0 = time.time()
    while time.time() - t0 < 120 and p.poll() is None and not list(folder.glob("bricks/*.unfinished.*")):
        time.sleep(0.01)
    time.sleep(0.3)
    p.send_signal(signal.SIGKILL)
    p.wait()
    left = sorted(str(f.relative_to(folder)) for f in folder.glob("*/*"))
    check("K5 a killed run leaves only unfinished copies", bool(left) and all(".unfinished." in f for f in left), left)
    root, _ = run(STD, waves, "killed", "--grid", 64, "--field", *two, *std, "--coarse-copies", 32, fresh=False)
    left = sorted(str(f.relative_to(folder)) for f in folder.glob("**/*.unfinished.*"))
    check("K5 the next run of that name takes them away", not left and coarse_copies(root, 32) == {"a_den", "a_vel"}, left)

    # K6
    asked = ["--grid", 64, "--field", *two, *std, "--coarse-copies", 32, "--fast-read-copies", "main"]
    plain, _ = run(STD, waves, "plain", *asked[:-4])
    for label, env, more, want, says in (
            ("a full disk", {"LAMINA_FREE_DISK_GB": 0.001}, [], set(), "No coarse or fast-read copies: "),
            ("'--keep-free-gb'", {"LAMINA_FREE_DISK_GB": 50}, ["--keep-free-gb", 49.999], {"coarse32"}, "No fast-read copies: "),
            ("room enough", {"LAMINA_FREE_DISK_GB": 50}, ["--keep-free-gb", 40], {"coarse32", "bricks"}, None)):
        root, said = run(STD, waves, "disk", *asked, *more, **env)
        check(f"K6 {label}: these copies", {Path(f).parent.name for f in copies(root)} == want, sorted(copies(root)))
        check(f"K6 {label}: it says so, and the grids are whole", (says is None or says in said) and ("No " in said and "copies: " in said) == (says is not None)
              and not differences(grids(root), grids(plain)), said[-600:])

    # K7
    for label, options in (("a box", ["--grid", 64, 32, 64]), ("text files", ["--grid", 32, "--output-format", 111])):
        root, said = run(STD, waves, "none", *options, "--field", "density_a", *std, "--coarse-copies", 16)
        check(f"K7 {label}: no copies, and it says why", not copies(root) and "No coarse or fast-read copies: they are made of whole 3D grids" in said, said[-600:])
    for label, options, says in (("a word", ["--fast-read-copies", "some"], "Unknown value 'some' for '--fast-read-copies'"), ("no cells", ["--coarse-copies", 0], "'--coarse-copies' takes")):
        _, said = run(STD, waves, "wrong", "--grid", 32, "--field", "density_a", *std, *options, code=1)
        check(f"K7 {label}: refused", says in said, said[-600:])

    # K8
    points = TMP / "points.bin"
    np.random.default_rng(3).uniform(0, 100, (60000, 3)).tofile(points)
    asked = ["--coarse-copies", 32, 16, "--fast-read-copies", "main"]
    left_out = ("No coarse or fast-read copies: the disk is full, and the grids need the rest of it", "No coarse or fast-read copies: '")
    unfinished = lambda folder: sorted(str(f.relative_to(folder)) for f in folder.glob("**/*.unfinished.*"))  # noqa: E731
    in_parts = ["--field", *two, *std, "--partition", 2, 2, 2]
    for label, binary, snap, more, writes, env in (
            ("DTFE's sweep", STD, waves, ["--field", *two, *std], 60, {}),
            ("PS-DTFE's sweep", PS, waves, ["--field", *two, *ps], 100, {"LAMINA_PS_SWEEP": 1}),
            ("PS-DTFE's lattice", PS, lattice, ["--field", *two, "--exact", "--ps-elements", "lattice-linear"], 100, {}),
            ("DTFE in partitions, at the second grid", STD, waves, in_parts, 2, {"LAMINA_STD_SWEEP": 0}),
            ("DTFE in partitions, at the points", STD, waves, [*in_parts, "--sample-points", points], 4, {"LAMINA_STD_SWEEP": 0})):
        plain, _ = run(binary, snap, "plain", "--grid", 64, *more, **env)
        root, said = run(binary, snap, "full", "--grid", 64, *more, *asked, **env, LAMINA_TEST_DISK_FULL=writes)
        check(f"K8 {label}: the run's files are those of a run without copies", len(grids(plain)) >= 2 and not differences(grids(root), grids(plain)), differences(grids(root), grids(plain)))
        check(f"K8 {label}: the copies have gone, and it says why", not copies(root) and not unfinished(root.parent) and left_out[0] in said, (sorted(copies(root)), said[-600:]))
    small = TMP / "small_disk"
    small.mkdir()
    if sys.platform.startswith("linux") and subprocess.run(["mount", "-t", "tmpfs", "-o", "size=4800k", "tmpfs", small], capture_output=True).returncode == 0:
        try:
            plain, _ = run(STD, waves, "plain", "--grid", 64, "--field", *two, *std)
            for size in (4400, 5200, 6000):          # (KB; the grids take 4.0 MiB, the copies as much and a little more)
                subprocess.run(["mount", "-o", f"remount,size={size}k", small], check=True)
                p = subprocess.run(command(STD, waves, small / "out", "--grid", 64, "--field", *two, *std, *asked), capture_output=True, text=True,
                                   env={**ENV, "LAMINA_FREE_DISK_GB": "50", "OMP_NUM_THREADS": "4"})
                same = p.returncode == 0 and not differences({k: v for k, v in grids(small / "out").items()}, grids(plain))
                check(f"K8 a disk of {size} KB: the grids are whole, the copies left out", same and not copies(small / "out") and not unfinished(small)
                      and any(s in p.stdout for s in left_out), (p.returncode, (p.stdout + p.stderr)[-600:]))
                for f in small.glob("*.*"):
                    f.unlink()
        finally:
            subprocess.run(["umount", small], check=True)
    else:
        print("  SKIP K8 a small disk of its own: none can be mounted here")
    # ... and before it starts: the points that the run has still to write beside its grids need their room too
    for more, want in (([], {"coarse32", "coarse16", "bricks"}), (["--sample-points", points], {"coarse32", "coarse16"})):
        root, said = run(STD, waves, "disk", "--grid", 64, *in_parts, *more, *asked, LAMINA_STD_SWEEP=0, LAMINA_FREE_DISK_GB=1.012)
        check(f"K8 1 GB and 12 MB free, {'5 MB of points' if more else 'no points'} beside the grids: these copies", {Path(f).parent.name for f in copies(root)} == want, (sorted(copies(root)), said[-600:]))

    # K9 (the sweep of standard DTFE hands its planes out a slab of the box at a time, here two whose edges cross a row of bricks)
    slabs = snapshot("slabs", "--n", 40, "--crossed-waves", "--amplitude-factor", 1.4)
    for name, binary, snap, more, env in (("DTFE", STD, slabs, std, {}), ("PS-DTFE", PS, waves, ps, {"LAMINA_PS_SWEEP": 1})):
        _, said = run(binary, snap, "rows", "--grid", 224, "--field", *two, *more, "--coarse-copies", 112, "--fast-read-copies", "main", OMP_NUM_THREADS=2, **env)
        check(f"K9 {name}'s sweep: no plane is read back", "Made with the grids: " in said and "read back" not in said, said[-600:])

    # K10
    def planned(binary, snap, *options, **env):
        _, said = run(binary, snap, "plan", "--grid", 256, *options, "--auto-tune-report", **env)
        found = re.search(r"AUTO-TUNE-REPORT .*?predicted_gb=([0-9.]+).*?fixed_gb=([0-9.]+)", said)
        return [float(x) for x in found.groups()] if found else [0, 0]
    for name, binary, snap, more, env in (
            ("DTFE's sweep", STD, waves, ["--field", *two, *std], {}), ("PS-DTFE's sweep", PS, waves, ["--field", *two, *ps], {"LAMINA_PS_SWEEP": 1}),
            ("PS-DTFE's lattice", PS, lattice, ["--field", *two, "--exact", "--ps-elements", "lattice-linear"], {})):
        # with 2 threads: at least 3 rows of 32 planes of 256^2 cells, 16 bytes each, for the fast-read copies
        least = 3 * 32 * 256 ** 2 * 16 / 2 ** 30
        a, b = (planned(binary, snap, *more, *o, OMP_NUM_THREADS=2, **env) for o in ([], ["--fast-read-copies", "main"]))
        check(f"K10 {name}: {least:.2f} GB more at least", a[0] > 0 and b[0] - a[0] > least - 0.011, (a, b))

    # K11
    root, _ = run(STD, waves, "ends", "--grid", 64, "--field", *two, "divergence_a", *std, "--coarse-copies", 32, 16)
    was = {lv: coarse_copies(root, lv) for lv in (32, 16)}
    (root.parent / "coarse32" / "out.a_velDiv").unlink()
    (root.parent / "coarse32" / "out.a_velDiv.partial").mkdir()      # (it cannot write this one)
    p = subprocess.run([ROOT / "lamina", "coarse", root, "--levels", "32", "16"], capture_output=True, text=True)
    check("K11 'lamina coarse' ends before it is done", p.returncode == 1 and "cannot write" in p.stderr, p.stdout + p.stderr)
    now = {lv: coarse_copies(root, lv) for lv in (32, 16)}
    check("K11 the copies that it was not to write are still recorded", set(was[32]) == set(was[16]) == {"a_den", "a_vel", "a_velDiv"}
          and now == {32: {"a_den", "a_vel"}, 16: {"a_den", "a_vel", "a_velDiv"}}, now)
    (root.parent / "coarse32" / "out.a_velDiv.partial").rmdir()
    said = lamina("coarse", root, "--levels", 32, 16)
    check("K11 the next one makes that copy alone", ": 1 grids at 32^3" in said and coarse_copies(root, 32) == was[32], said)
    shutil.rmtree(TMP)
    print(f"RESULT: {'all checks passed' if not failed else str(failed) + ' failed'}")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
