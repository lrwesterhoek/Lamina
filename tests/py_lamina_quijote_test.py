"""Quijote boxes (lamina quijote, src/analysis/tools/tool_quijote.cc, and the programs' readers) on small boxes in Quijote's own
file format (tests/_quijote_sim.py; no download, no network).
  * formats: the same box as HDF5 compressed with Blosc, plain HDF5 and Gadget's binary formats 1 and 2 in either byte
    order: the converted files hold the same particles (positions over h, velocities and IDs as they were), with the
    header and the numbers Lamina goes by; the neutrinos of a neutrino run left out.
  * initial positions: from the ICs folder; without one from the particles' IDs, for every order of the tiles and of the
    axes: each particle at its own place on the initial grid.
  * parameters: the set's, a hypercube's Cosmo_params.dat (not used when it disagrees with the files), the command
    line's; the size function of 'lamina population' uses them.
  * refusals: a missing file, one cut short, IDs that are there twice or not at all, files of two boxes, an unknown set,
    a compression this program lacks: a message that says which, exit 1, nothing left behind.
  * files that are there already: a file of another box or snapshot, a damaged one, initial positions in another order than
    the snapshots' are never taken for this download's, which --delete-source would then delete; downloaded initial
    conditions that are gone from the download are kept.
  * Gadget binary files that are no whole dark matter snapshot: read for what they have.
  * --snapshots, --keep-numbers, --force, --dry-run, --delete-source (only what was read), several boxes at once; --get,
    --list; TNG's snapshot numbers against python/dtfelib/config.py.
  * programs: PS-DTFE and DTFE on the downloaded files themselves, compressed or binary: the same grids, bit for bit.
  * end to end: scripts/run_ps_dtfe.sh and lamina voids on a converted box, with downloaded and with grid initial positions.
  * app: lamina-app --dump-quijote: what the window asks to download, the job it hands the run panel (run here), the Grids
    tab on the box after it.
Usage:  python3 tests/py_lamina_quijote_test.py   (exit 0 = pass; needs ./lamina, h5py, numpy; ./PS-DTFE, ./DTFE,
./lamina-app and the hdf5plugin package for the parts that use them)"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from _app_golden import AppGolden, plain_env
from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_quijote_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
PS = Path(os.environ.get("PS_DTFE_BIN") or REPO / "PS-DTFE")
DTFE = Path(os.environ.get("DTFE_BIN") or REPO / "DTFE")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)
try:
    import hdf5plugin  # noqa: F401
    BLOSC = True
except ImportError:
    BLOSC = False
import _quijote_sim as Q  # noqa: E402

H, L = 0.6711, 1.0e6
words = AppGolden("py_lamina_quijote_test", TMP)


def run(*argv, env=None, ok=0, timeout=120):
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True, timeout=timeout, env={**os.environ, **(env or {})})
    out = p.stdout + p.stderr
    assert ok is None or p.returncode == ok, f"exit {p.returncode} of {' '.join(map(str, argv))}:\n{out[-1500:]}"
    return out


def quijote(*args, **kw):
    return run(LAMINA, "quijote", *args, **kw)


def refuse(words, *args):
    out = quijote(*args, ok=1)
    assert all(w in out for w in ([words] if isinstance(words, str) else words)), (words, out)
    return out


def source(files):
    """The CDM particles of downloaded HDF5 files, in the files' order."""
    got = {"Coordinates": [], "Velocities": [], "ParticleIDs": []}
    for p in files:
        with h5py.File(p) as f:
            for k in got:
                got[k].append(f["PartType1/" + k][:])
    return {k: np.concatenate(v) for k, v in got.items()}


def converted(path):
    with h5py.File(path) as f:
        assert list(f) == ["Header", "PartType1"], list(f)
        return {k: d[:] for k, d in f["PartType1"].items()}, dict(f["Header"].attrs)


def by_id(d):
    o = np.argsort(d["ParticleIDs"], kind="stable")
    return {k: v[o] for k, v in d.items()}


def sim(out, name):
    return Path(out) / "Quijote" / f"Quijote-{name}"


# ---------------------------------------------------------------- formats
def t_format(name, **kw):
    root = TMP / "fmt" / name
    folder, _ = Q.make(root, n=16, tiles=2, neutrinos=True, **kw)
    out = quijote(folder, "-o", root / "data")
    s = sim(root / "data", "fiducial-0")
    assert sorted(p.name for p in s.iterdir()) == ["combined_ics.hdf5", "quijote.json", "snapdir_050", "snapdir_099"], list(s.iterdir())
    assert "4096 particles of other types (neutrinos) are left out" in out, out
    assert "2^3 tiles of 8^3" in out and "WARNING" not in out, out
    # against the plain box: Q.make draws the same particles whatever the format
    ref = TMP / "fmt" / "reference"
    if not ref.exists():
        Q.make(ref, n=16, tiles=2, blosc=False, neutrinos=True)
    for snap, own, z in (("099", "004", 0.0), ("050", "002", 1.0)):
        d, head = converted(s / f"snapdir_{snap}" / f"combined_{snap}.hdf5")
        r = source(ref / f"fiducial/0/snapdir_{own}/snap_{own}.{i}.hdf5" for i in range(8))
        assert (d["ParticleIDs"] == r["ParticleIDs"]).all() and (d["Velocities"] == r["Velocities"]).all()
        x = (r["Coordinates"].astype("f8") / H).astype("f4")
        np.testing.assert_array_equal(d["Coordinates"], np.where(x >= L / H, 0, x))
        assert abs(head["Redshift"] - z) < 1e-12 and abs(head["BoxSize"] - L / H) < 1e-6 and head["HFreeUnits"] == H
        # the mean density of the box: Omega_m rho_c, h-free
        rho = head["MassTable"][1] * 16 ** 3 / head["BoxSize"] ** 3
        assert abs(rho / (0.3175 * 27.7536627e-9 * H * H) - 1) < 1e-6, rho
        assert list(head["NumPart_Total"]) == [0, 4096, 0, 0, 0, 0] == list(head["NumPart_ThisFile"])
        assert abs(head["OmegaBaryon"] - 0.049) < 1e-12 and head["SpectralIndex"] == 0.9624 and head["Sigma8"] == 0.834
        assert "DarkEnergyW0" not in head
    d, head = converted(s / "combined_ics.hdf5")
    r = by_id(source(ref / f"fiducial/0/ICs/ics.{i}.hdf5" for i in range(8)))
    d = by_id(d)
    assert (d["ParticleIDs"] == np.arange(1, 4097)).all() and abs(head["Redshift"] - 127) < 1e-9
    np.testing.assert_allclose(d["Coordinates"], r["Coordinates"] / H, rtol=1e-6)
    j = json.loads((s / "quijote.json").read_text())
    assert j["set"] == "fiducial" and j["realization"] == "0" and j["particles"] == 4096 and j["box_mpc_h"] == 1000
    assert j["initial_positions"] == "downloaded" and j["lattice"]["tiles_a_side"] == 2 and j["snapshots"]["099"]["quijote_snapshot"] == 4
    assert j["parameters"]["from"] == "the set's", j


def t_blosc():
    if not BLOSC:
        raise Skip("no hdf5plugin package here to write a compressed box with")
    t_format("blosc", blosc=True)


# ---------------------------------------------------------------- the initial grid from the IDs
def t_lattice():
    for n, tiles, inside, among, kind in (
            (16, 1, "xyz", "xyz", "hdf5"), (16, 2, "xyz", "xyz", "binary"), (16, 4, "zyx", "zyx", "hdf5"), (12, 3, "xyz", "xyz", "hdf5"),
            (16, 8, "xyz", "xyz", "hdf5"), (16, 1, "zyx", "xyz", "binary"), (16, 4, "zyx", "xyz", "hdf5"), (16, 2, "yzx", "zxy", "hdf5")):
        root = TMP / "lat" / f"{n}_{tiles}_{inside}_{among}"
        folder, q = Q.make(root, n=n, tiles=tiles, inside=inside, among=among, kind=kind, blosc=False, ics=False, snaps=(4,), nfiles=3)
        out = quijote(folder, "-o", root / "data")
        s = sim(root / "data", "fiducial-0")
        d, head = converted(s / "combined_ics.hdf5")
        assert (d["ParticleIDs"] == np.arange(1, n ** 3 + 1)).all()
        np.testing.assert_allclose(d["Coordinates"], q / H, atol=0.07)           # float32 at 1.5e6
        j = json.loads((s / "quijote.json").read_text())
        assert [j["lattice"][k] for k in ("tiles_a_side", "axes_in_tile", "axes_of_tiles")] == [tiles, inside, among], j["lattice"]
        assert j["initial_positions"] == "lattice" and "velocities 1 of linear theory's" in out, out
        assert ("--ps-lattice-tiles" in out) == (inside == among == "xyz"), out


    # a start file in no order: no guess at the places, though each is in the right tile; the ICs folder settles it
    for n, tiles in ((16, 8), (24, 6)):
        root = TMP / "lat" / f"random_{n}"
        folder, q = Q.make(root, n=n, tiles=tiles, inside="random", blosc=False, snaps=(4,), nfiles=2)
        Path(folder, "ICs").rename(root / "ICs")
        refuse(["no initial positions: no order of the IDs", "Download the run's ICs folder too"], folder, "-o", root / "data")
        (root / "ICs").rename(Path(folder, "ICs"))
        out = quijote(folder, "-o", root / "data")
        d = by_id(converted(sim(root / "data", "fiducial-0") / "combined_ics.hdf5")[0])
        off = (d["Coordinates"] - q / H + L / H / 2) % (L / H) - L / H / 2
        assert np.abs(off).max() < 1e3 and "--ps-lattice-tiles" not in out, out
        assert "lattice" not in json.loads((sim(root / "data", "fiducial-0") / "quijote.json").read_text())
    # both kinds numbered tile by tile; a grid half a cell off; and what the velocities look like at z = 1 and 3
    for neutrinos, tiles in (("tiles", 2), ("tiles", 1), (True, 4)):
        root = TMP / "lat" / f"nu_{neutrinos}_{tiles}"
        folder, q = Q.make(root, "Mnu_p", "1", n=16, tiles=tiles, blosc=False, ics=False, snaps=(4,), nfiles=2, neutrinos=neutrinos)
        out = quijote(folder, "-o", root / "data")
        s = sim(root / "data", "Mnu_p-1")
        d, r = by_id(converted(s / "combined_ics.hdf5")[0]), by_id(converted(s / "snapdir_099/combined_099.hdf5")[0])
        assert (d["ParticleIDs"] == r["ParticleIDs"]).all()
        np.testing.assert_allclose(d["Coordinates"], q / H, atol=0.07)
        between = neutrinos == "tiles" and tiles > 1
        assert ("neutrinos' in between" in out) == between and ("--ps-lattice-tiles" in out) == (not between), out
    for snap, shift, kms in ((0, 0.5, False), (2, 0.5, False), (0, 0.5, True), (2, 0.0, True), (0, 0.0, False)):
        root = TMP / "lat" / f"v_{snap}_{shift}_{kms}"
        folder, _ = Q.make(root, blosc=False, ics=False, snaps=(snap,), nfiles=1, shift=shift, kms=kms)
        out = quijote(folder, "-o", root / "data")
        assert ("look like km/s" in out) == kms and ("velocities 1 of linear theory's" in out) == (not kms), (snap, shift, kms, out)


# ---------------------------------------------------------------- files that are there already
def files(folder):
    return sorted(p.name for p in Path(folder).rglob("*") if p.is_file())


def t_there_already():
    root = TMP / "there"
    # another box under the same name: nothing changed, nothing deleted, with or without --delete-source
    a, _ = Q.make(root / "one", blosc=False, ics=False, snaps=(4,), nfiles=2)
    b, _ = Q.make(root / "two", blosc=False, ics=False, snaps=(4,), nfiles=2, n=12)
    c, _ = Q.make(root / "three", blosc=False, ics=False, snaps=(4,), nfiles=2, amp=0.05)
    quijote(a, "-o", root / "data")
    f = sim(root / "data", "fiducial-0") / "snapdir_099/combined_099.hdf5"
    note = (sim(root / "data", "fiducial-0") / "quijote.json").read_text()
    whole = f.read_bytes()
    for folder, why in ((b, "4096 particles, the download 1728"), (c, "not the download's")):
        refuse(["was not made from this download", why], folder, "-o", root / "data", "--delete-source")
        assert len(files(folder)) == 2 and f.read_bytes() == whole
    assert (sim(root / "data", "fiducial-0") / "quijote.json").read_text() == note
    f.write_bytes(whole[:len(whole) // 3])
    refuse(["was not made from this download", "cannot be read"], a, "-o", root / "data", "--delete-source")
    assert len(files(a)) == 2
    quijote(a, "-o", root / "data", "--force")
    # its own: set up before, deleted now
    out = quijote(a, "-o", root / "data", "--delete-source")
    assert "made from this download" in out and not files(a) and f.is_file(), out
    # two snapshots nearest to the same one of TNG's, one after the other
    d, _ = Q.make(root, "latin_hypercube_LC", "3", blosc=False, ics=False, snaps=(20, 21), nfiles=1, redshifts={20: 0.505, 21: 0.495})
    refuse("are both nearest to TNG's 067", d, "-o", root / "data")
    quijote(d, "-o", root / "data", "--snapshots", "20")
    refuse("it is of z = 0.505, the download of z = 0.495", d, "-o", root / "data", "--snapshots", "21", "--delete-source")
    assert len(files(d)) == 2


def t_ics_kept():
    root = TMP / "ics"
    # initial conditions numbered otherwise than the snapshots: never under the final name, and no better the second time
    a, _ = Q.make(root / "a", blosc=False, snaps=(4,), nfiles=2, tiles=2)
    other, _ = Q.make(root / "b", blosc=False, snaps=(4,), nfiles=2, tiles=4)
    shutil.rmtree(Path(a) / "ICs")
    shutil.copytree(Path(other) / "ICs", Path(a) / "ICs")
    for _ in range(2):
        refuse("number the particles in another order", a, "-o", root / "data", "--delete-source")
        assert files(sim(root / "data", "fiducial-0")) == ["combined_099.hdf5"] and len(files(a)) == 4
    # ... nor where it stands there from before
    good = sim(root / "good", "fiducial-0")
    quijote(other, "-o", root / "good")
    shutil.copy(good / "combined_ics.hdf5", sim(root / "data", "fiducial-0"))
    refuse(["number the particles in another order", "It was there already"], a, "-o", root / "data")
    # ... and set up before from these very files: they go too
    third, _ = Q.make(root / "c", blosc=False, snaps=(4,), nfiles=2)
    quijote(third, "-o", root / "c" / "data")
    quijote(third, "-o", root / "c" / "data", "--delete-source")
    assert not files(third), files(third)
    # downloaded ones outlive their download: --force without them keeps what it cannot make again
    shutil.rmtree(Path(other) / "ICs")
    before, note = (good / "combined_ics.hdf5").read_bytes(), json.loads((good / "quijote.json").read_text())
    out = quijote(other, "-o", root / "good", "--force")
    assert "kept" in out and (good / "combined_ics.hdf5").read_bytes() == before, out
    assert json.loads((good / "quijote.json").read_text()) == note
    quijote(other, "-o", root / "good", "--force", "--lattice-ics")
    assert json.loads((good / "quijote.json").read_text())["initial_positions"] == "lattice"


# ---------------------------------------------------------------- parameters
def t_parameters():
    root = TMP / "par"
    folder, _ = Q.make(root, "latin_hypercube", "12", blosc=False, ics=False, snaps=(4,), omega_m=0.1755, h=0.7737)
    line = "0.1755 0.06681 0.7737 0.8849 0.6641\n"
    s = sim(root / "data", "latin_hypercube-12")

    def attrs(*args):
        out = quijote(folder, "-o", root / "data", "--force", *args)
        return converted(s / "snapdir_099" / "combined_099.hdf5")[1], out
    h, out = attrs()
    assert "OmegaBaryon" not in h and "not known" in out, out
    (Path(folder) / "Cosmo_params.dat").write_text(line)
    h, out = attrs()
    assert (h["OmegaBaryon"], h["SpectralIndex"], h["Sigma8"]) == (0.06681, 0.8849, 0.6641) and "Cosmo_params.dat" in out, out
    h, out = attrs("--omega-b", "0.05", "--w0", "-0.9")
    assert (h["OmegaBaryon"], h["SpectralIndex"], h["DarkEnergyW0"]) == (0.05, 0.8849, -0.9) and "the command line" in out, out
    # what the command line gave then still holds, for another snapshot too
    Q.make(root, "latin_hypercube", "12", blosc=False, ics=False, snaps=(2,), omega_m=0.1755, h=0.7737)
    quijote(folder, "-o", root / "data", "--snapshots", "2")
    h = converted(s / "snapdir_050" / "combined_050.hdf5")[1]
    assert (h["OmegaBaryon"], h["SpectralIndex"], h["Sigma8"], h["DarkEnergyW0"]) == (0.05, 0.8849, 0.6641, -0.9), h
    shutil.rmtree(s)
    shutil.rmtree(Path(folder) / "snapdir_002")
    (Path(folder) / "Cosmo_params.dat").write_text(line.replace("0.1755", "0.3"))
    h, out = attrs()
    assert "OmegaBaryon" not in h and "does not agree with the files" in out, out
    # a separate universe: the files' own Omega_m, not the set's
    folder, _ = Q.make(root, "DC_p", "3", blosc=False, ics=False, snaps=(4,), omega_m=0.3289, h=0.6594)
    out = quijote(folder, "-o", root / "data")
    h = converted(sim(root / "data", "DC_p-3") / "snapdir_099/combined_099.hdf5")[1]
    assert "Omega_b scaled with Omega_m" in out and h["Omega0"] == 0.3289, out
    assert abs(h["OmegaBaryon"] * h["HubbleParam"] ** 2 / (0.049 * 0.6711 ** 2) - 1) < 1e-3, h["OmegaBaryon"]      # as much baryonic matter


# ---------------------------------------------------------------- refusals
def t_refusals():
    root = TMP / "bad"
    good, _ = Q.make(root / "good", blosc=False, snaps=(4,), nfiles=4)

    def bad(name, change, words):
        folder = root / name / "fiducial" / "0"
        shutil.copytree(good, folder)
        change(folder)
        refuse(words, folder, "-o", root / name / "data")
        left = [str(p) for p in (root / name / "data").rglob("*") if p.is_file()]
        assert not left, (name, left)
    snap = "snapdir_004/snap_004.2.hdf5"
    bad("missing", lambda d: (d / snap).unlink(), ["file 2 of 4 is not in", "unfinished download"])

    def cut(d):
        data = (d / snap).read_bytes()
        (d / snap).write_bytes(data[:len(data) // 2])
    bad("cut", cut, ["cannot read", "snap_004.2.hdf5", "interrupted download"])

    def twice(d):
        with h5py.File(d / snap, "r+") as f:
            i = f["PartType1/ParticleIDs"][:]
            i[5] = i[4]
            f["PartType1/ParticleIDs"][:] = i
    bad("twice", twice, "particle IDs are there twice")

    def none(d):
        for i in range(4):
            with h5py.File(d / f"snapdir_004/snap_004.{i}.hdf5", "r+") as f:
                del f["PartType1/ParticleIDs"]
    bad("no_ids", none, "hold no particle IDs")

    def other(d):
        with h5py.File(d / snap, "r+") as f:
            f["Header"].attrs["Time"] = 0.9
    bad("mixed", other, "is of another snapshot than")

    def far(d):
        with h5py.File(d / snap, "r+") as f:
            f["PartType1/Coordinates"][3, 1] = np.nan
    bad("nan", far, "1 coordinates of")

    def outside(d):
        with h5py.File(d / snap, "r+") as f:
            f["PartType1/Coordinates"][3] = [1.9e6, 1.2e6, -0.9e6]
    bad("outside", outside, "3 coordinates of")

    def fast(d):
        with h5py.File(d / snap, "r+") as f:
            f["PartType1/Velocities"][7, 2] = np.nan
    bad("fast", fast, "1 velocities of")

    def binary_cut(d):
        shutil.rmtree(d)
        Q.make(root / "binary_cut", kind="binary", snaps=(4,), nfiles=4)
        p = d / "snapdir_004/snap_004.1"
        p.write_bytes(p.read_bytes()[:20000])
    bad("binary_cut", binary_cut, "snap_004.1")
    refuse("cannot tell which Quijote simulation", shutil.copytree(good, root / "odd" / "somewhere" / "box"), "-o", root / "odd")
    (root / "empty").mkdir()
    refuse("no Quijote box in", root / "empty", "-o", root / "odd")
    refuse("snapshot 003 is not in", good, "-o", root / "odd", "--snapshots", "3,4")
    assert not list((root / "odd").rglob("*.partial")) and not (root / "odd" / "Quijote").exists()


def t_filter():
    if not BLOSC:
        raise Skip("no hdf5plugin package here")
    # a compression this program does not carry: its name and the way out
    root = TMP / "filter"
    folder, _ = Q.make(root, blosc=False, snaps=(4,), nfiles=1, single=True, ics=False)
    p = Path(folder) / "snapdir_004/snap_004.hdf5"
    with h5py.File(p, "r+") as f:
        x = f["PartType1/Coordinates"][:]
        del f["PartType1/Coordinates"]
        f.create_dataset("PartType1/Coordinates", data=x, chunks=(1024, 3), **hdf5plugin.Zfp(reversible=True))
    out = refuse("HDF5_PLUGIN_PATH", folder, "-o", root / "data")
    assert "Coordinates" in out, out


# ---------------------------------------------------------------- options
def t_options():
    root = TMP / "opt"
    a, _ = Q.make(root / "download", "s8_p", "7", blosc=False, snaps=(0, 3, 4))
    Q.make(root / "download", "s8_p", "NCV_1_4", blosc=False, snaps=(4,), ics=False)
    out = quijote(root / "download", "-o", root / "data", "--dry-run")
    assert "combined_099.hdf5" in out and not (root / "data").exists(), out
    # everything below a folder, in one go
    quijote(root / "download", "-o", root / "data")
    s, t = sim(root / "data", "s8_p-7"), sim(root / "data", "s8_p-NCV_1_4")
    assert [p.name for p in sorted(s.glob("snapdir_*"))] == ["snapdir_025", "snapdir_067", "snapdir_099"]
    assert (t / "snapdir_099/combined_099.hdf5").is_file() and (t / "combined_ics.hdf5").is_file()
    f = s / "snapdir_099/combined_099.hdf5"
    before = f.stat().st_mtime_ns
    out = quijote(a, "-o", root / "data", "--snapshots", "4")
    assert "is there already" in out and f.stat().st_mtime_ns == before, out
    assert set(json.loads((s / "quijote.json").read_text())["snapshots"]) == {"025", "067", "099"}
    quijote(a, "-o", root / "data", "--snapshots", "4", "--force")
    assert f.stat().st_mtime_ns != before
    # the data root from the environment; Quijote's own numbers
    run(LAMINA, "quijote", a, "--keep-numbers", "--snapshots", "3", env={"LAMINA_DATA_ROOT": str(root / "keep")})
    assert (sim(root / "keep", "s8_p-7") / "snapdir_003/combined_003.hdf5").is_file()
    # --delete-source: what was read and no more
    (Path(a) / "snapdir_004/notes.txt").write_text("mine")
    quijote(a, "-o", root / "del", "--snapshots", "4", "--delete-source")
    left = sorted(p.relative_to(a).as_posix() for p in Path(a).rglob("*") if p.is_file())
    assert left == ["snapdir_000/" + f"snap_000.{i}.hdf5" for i in range(8)] + \
        ["snapdir_003/" + f"snap_003.{i}.hdf5" for i in range(8)] + ["snapdir_004/notes.txt"], left
    assert (sim(root / "del", "s8_p-7") / "snapdir_099/combined_099.hdf5").is_file()


def t_get():
    j = json.loads(quijote("--get", "fiducial/0", "--into", "/x y/Quijote", "--json"))
    assert j["folders"] == ["/Snapshots/fiducial/0/snapdir_004/"] and j["into"] == "/x y/Quijote/fiducial/0"
    assert 1.4 < j["gigabytes"] < 1.6 and j["url"].startswith("https://app.globus.org/file-manager?origin_id=" + j["collection"])
    assert j["url"].endswith("&origin_path=%2FSnapshots%2Ffiducial%2F0%2F")
    end = '"${HERE}:/x y/Quijote/fiducial/0/snapdir_004/"' if os.name == "nt" else "\"$HERE\":'/x y/Quijote/fiducial/0/snapdir_004/'"
    assert j["commands"][-1].endswith(end), j["commands"]
    j = json.loads(quijote("--get", "Mnu_p/3", "--snapshots", "0,4", "--with-ics", "--json"))
    assert [f.split("/")[-2] for f in j["folders"]] == ["snapdir_000", "snapdir_004", "ICs"]
    out = quijote("--get", "fiducial_HR/5", "-o", "/data")
    assert "/data/Quijote/download/fiducial_HR/5" in out and "Globus Connect Personal" in out, out
    assert "./lamina quijote '/data/Quijote/download/fiducial_HR/5' -o '/data'" in out, out        # (the line after it works as it is)
    out = quijote("--get", "BSQ/1", "--with-ics", "--snapshots", "10")
    assert "/Snapshots/BSQ/1/ICs/" in out and "the snapshots you want of /Snapshots/BSQ/1/" in out, out
    refuse("no set 'nonsense'", "--get", "nonsense/0")
    refuse("set/number", "--get", "fiducial/0;ls")
    out = quijote("--list")
    assert all(w in out for w in ("fiducial_HR", "latin_hypercube", "Mnu_ppp", "004 z = 0"))


def t_numbers():
    sys.path.insert(0, str(REPO / "python"))
    from dtfelib import config
    root = TMP / "numbers"
    folder, _ = Q.make(root, blosc=False, ics=False, snaps=(0, 1, 2, 3, 4), n=8, nfiles=1)
    quijote(folder, "-o", root / "data")
    s = sim(root / "data", "fiducial-0")
    got = {p.name[-3:]: converted(p / f"combined_{p.name[-3:]}.hdf5")[1]["Redshift"] for p in s.glob("snapdir_*")}
    assert len(got) == 5 and all(abs(config.SNAPSHOT_TO_REDSHIFT[k] - z) < 0.02 for k, z in got.items()), got


# ---------------------------------------------------------------- the programs on the downloaded files
def t_programs():
    for e in (PS, DTFE):
        if not e.is_file():
            raise Skip(f"{e} is not built")
    boxes = {"plain": dict(blosc=False), "binary": dict(kind="binary"), "big-endian": dict(kind="binary", fmt=2, order=">")}
    if BLOSC:
        boxes["blosc"] = {}
    grids = {}
    for name, kw in boxes.items():
        root = TMP / "prog" / name
        folder, _ = Q.make(root, n=16, tiles=2, snaps=(4,), **kw)
        ext = "" if kw.get("kind") else ".hdf5"
        snap, ics = f"{folder}/snapdir_004/snap_004.%i{ext}", f"{folder}/ICs/ics.%i{ext}"
        curved = ["--ps-elements", "quadratic", "--ps-lattice-ids", "--ps-lattice-tiles"]
        for label, prog, args in (("delaunay", PS, ["--exact", "--ps-lagrangian-input", ics]),
                                  ("curved", PS, [*curved, "2"]),
                                  ("curved-ics", PS, [*curved, "auto", "--ps-lagrangian-input", ics]),
                                  ("dtfe", DTFE, [])):
            run(prog, snap, root / label, "--grid", "24", "--periodic", "--mpc-unit", "1000", *args, "--field", "density_a", "velocity_a")
            files = sorted(root.glob(label + ".a_*"))
            assert len(files) >= 2, files
            grids[name, label] = {p.suffix: p.read_bytes() for p in files}
        assert grids[name, "curved"] == grids[name, "curved-ics"], name
    for (name, label), g in grids.items():
        assert g == grids["plain", label], (name, label)


def t_binary_files():
    """Gadget binary files that are not a whole snapshot of dark matter: what a run does not need is not asked for."""
    if not DTFE.is_file():
        raise Skip(f"{DTFE} is not built")
    root = TMP / "binary"
    root.mkdir()
    n, box = 16, 1.0e5
    rng = np.random.default_rng(1)
    x = rng.uniform(0, box, (n ** 3, 3)).astype("<f4")
    v, ids, m = rng.normal(0, 100, x.shape).astype("<f4"), np.arange(1, n ** 3 + 1, dtype="<u4"), np.full(n ** 3, 0.5, "<f4")
    gas = rng.uniform(0, box, (500, 3)).astype("<f4")

    def write(name, npart, table, blocks, fmt=1, nfiles=1, total=None):
        head = Q.header(npart[1], n ** 3, nfiles, box, 1.0, table[1], 0.3, 0.7)
        head.update(NumPart_ThisFile=np.array(npart, "i4"), NumPart_Total=np.array(total or npart, "u4"), MassTable=np.array(table, "f8"))
        raw = Q.binary_header(head)
        with open(root / name, "wb") as f:
            for label, data in [(b"HEAD", raw)] + [(k, d.tobytes()) for k, d in blocks]:
                if fmt == 2:
                    f.write(np.array([8], "<i4").tobytes() + label + np.array([len(data) + 8, 8], "<i4").tobytes())
                f.write(np.array([len(data)], "<i4").tobytes() + data + np.array([len(data)], "<i4").tobytes())
        return root / name

    def density(snap, *args, ok=0):
        out = root / "out"
        for p in root.glob("out.*"):
            p.unlink()
        said = run(DTFE, snap, out, "--input-format", "101", *(args or ("--field", "density_a")), "--grid", "16", "--periodic", "--mpc-unit", "1000", ok=ok)
        return np.fromfile(root / "out.a_den", "f4") if ok == 0 else said
    dm = [0, n ** 3, 0, 0, 0, 0]
    pos, vel, idb = (b"POS ", x), (b"VEL ", v), (b"ID  ", ids)
    want = density(write("whole", dm, [0, 0.5, 0, 0, 0, 0], [pos, vel, idb]))
    assert abs(want.mean() - 1) < 0.01

    def same(name, *args, **kw):
        np.testing.assert_allclose(density(write(name, *args, **kw)), want, rtol=1e-5, err_msg=name)
    same("positions", dm, [0, 0.5, 0, 0, 0, 0], [pos])
    assert "ends before its velocities" in density(root / "positions", "--field", "density_a", "velocity_a", ok=1)
    for i, name in enumerate((b"ID  ", b"IDS ", b"id  ", b"ID\0\0", b"PID ", b"what")):
        same(f"id{i}", dm, [0] * 6, [pos, vel, (name, ids), (b"MASS", m)], fmt=2)
    same("mas", dm, [0] * 6, [pos, vel, idb, (b"MAS ", m)], fmt=2)
    same("no_ids", dm, [0] * 6, [pos, vel, (b"MASS", m)], fmt=2)
    # gas too, without energies: a record of something else after the masses, or one cut short
    both = [500, n ** 3, 0, 0, 0, 0]
    all_ = [(b"POS ", np.concatenate([gas, x])), (b"VEL ", np.concatenate([gas, v])), (b"ID  ", np.arange(500 + n ** 3, dtype="<u4")),
            (b"MASS", np.concatenate([np.full(500, 0.1, "<f4"), m]))]
    other = (b"POT ", np.zeros(500 + n ** 3, "<f4"))
    for fmt in (1, 2):
        same(f"after{fmt}", both, [0] * 6, all_ + [other], fmt=fmt)
        p = write(f"cut{fmt}", both, [0] * 6, all_ + [(b"U   ", np.ones(500, "<f4"))], fmt=fmt)
        p.write_bytes(p.read_bytes()[:-1000])
        np.testing.assert_allclose(density(p), want, rtol=1e-5)
        assert "internal energies" in density(p, "15", "1", "--field", "scalar_a", ok=1)
    # one file of a snapshot without particles: its header alone, or with its records of no length
    for fmt in (1, 2):
        half = [[0, 2000, 0, 0, 0, 0], [0] * 6, [0, n ** 3 - 2000, 0, 0, 0, 0], [0] * 6]
        part = [slice(0, 2000), slice(0, 0), slice(2000, None), slice(0, 0)]
        for i in range(4):
            write(f"few{fmt}.{i}", half[i], [0, 0.5, 0, 0, 0, 0], [] if i == 1 else [(k, d[part[i]]) for k, d in (pos, vel, idb)],
                  fmt=fmt, nfiles=4, total=dm)
        np.testing.assert_allclose(density(root / f"few{fmt}.%i"), want, rtol=1e-5)
    # a scalar that a binary file has not: said, not made up
    assert "no gas among" in density(root / "whole", "15", "--field", "scalar_a", ok=1)
    assert "is a binary one" in density(root / "whole", "--field", "density_a", "scalar_a", "--scalar-dataset", "Potential", ok=1)


# ---------------------------------------------------------------- from download to voids
def t_end_to_end():
    for e in (PS, DTFE):
        if not e.is_file():
            raise Skip(f"{e} is not built")
    root = TMP / "e2e"
    folder, _ = Q.make(root / "download", n=24, tiles=2, snaps=(4,), blosc=BLOSC, amp=0.5)
    data = {}
    for k, extra in (("downloaded", []), ("grid", ["--lattice-ics"])):
        out = root / k
        quijote(folder, "-o", out, *extra)
        env = {"LAMINA_DATA_ROOT": str(out), "PYTHON": sys.executable}
        run(shutil.which("bash") or "bash", REPO / "scripts/run_ps_dtfe.sh", "-s", "Quijote-fiducial-0", "-g", "48", "99", env=env, timeout=300)
        s = sim(out, "fiducial-0") / "snapdir_099"
        grids = s / "ps_output"
        data[k] = np.fromfile(f"{grids}.a_den", "f4")
        assert data[k].size == 48 ** 3 and abs(data[k].mean() - 1) < 1e-3, data[k].mean()
        if k == "grid":
            run(LAMINA, "voids", grids, "--smooth-mpc", "80", env=env)
            t = root / "population.h5"
            run(LAMINA, "population", grids, "-o", t, env=env)
            with h5py.File(t) as f:
                a = dict(f.attrs)
            assert (a["omega_m"], a["omega_b"], a["n_s"], a["sigma8"]) == (0.3175, 0.049, 0.9624, 0.834), a
    # the z = 127 positions are a small part of a cell off the grid's: the same density but for that
    r = np.corrcoef(np.log(data["grid"]), np.log(data["downloaded"]))[0, 1]
    assert r > 0.999, r


# ---------------------------------------------------------------- the app
def widget(node, name):
    """The widget with this id, of a window that was dumped."""
    if isinstance(node, dict):
        if node.get("id") == name:
            return node
        node = list(node.values())
    return next((w for v in node if isinstance(v, (dict, list)) for w in [widget(v, name)] if w), None)


def t_app():
    if not APP.is_file():
        raise Skip(f"{APP} is not built")
    root = TMP / "app"
    data = root / "data"
    data.mkdir(parents=True)

    def window(ram=64, **req):
        f = root / "q.json"
        f.write_text(json.dumps({"data_root": str(data), **req}))
        p = subprocess.run([str(APP), "--dump-quijote", str(f)], capture_output=True, text=True, timeout=120,
                           env=plain_env(TMP, LAMINA_REPO=REPO, LAMINA_DATA_ROOT=data, LAMINA_RAM_GB=ram))
        assert p.returncode == 0, p.stderr[-800:]
        return json.loads(p.stdout)
    said = []

    def note(case, d, of="needs"):
        """What the window says, kept for the golden file."""
        said.append(f"{case}: {d['window'][of]}")
        return d["window"][of]
    d = window()
    widget(d["dialog"], "memory")["text"] = "(of this computer)"
    words.say("Quijote window, its rows", d["dialog"])
    # each set with what it changes, from the table's numbers, and how many boxes it has
    sets = {it[1]: it[0] for it in widget(d["dialog"], "set")["items"]}
    assert sets["Om_p"] == "Om_p  (512³, Ωm = 0.3275)" and sets["w_m"] == "w_m  (512³, w = -0.95)" and all("," in t for t in sets.values()), sets
    said += [f"boxes of {s}: " + widget(window(set=s)["dialog"], "runs")["text"] for s in ("fiducial_HR", "Om_p", "Ob_p", "BSQ", "latin_hypercube")]
    # what PS-DTFE needs for a box of this set, from the planner; marked where this computer has less
    need = {}
    for name, ram in (("fiducial", 1000), ("fiducial_HR", 1000), ("fiducial", 8), ("fiducial_HR", 8)):
        text = widget(window(ram=ram, set=name)["dialog"], "memory")["text"]
        gb, of = map(float, re.fullmatch(r"(?:\N{WARNING SIGN}  )?~([\d.,]+) GB of ([\d.,]+) GB for PS-DTFE on a 512³ grid", text).groups())
        assert text.startswith("\N{WARNING SIGN}") == (gb > of) and of < ram, (name, ram, text)
        need[name, ram] = gb, gb > of
    # (with 8 GB the particles go to the disk where that has room for them: hardly more for the finer box then)
    assert need["fiducial_HR", 8][1] and not need["fiducial", 1000][1] and need["fiducial_HR", 8][0] > need["fiducial", 8][0], need
    assert need["fiducial_HR", 1000][0] > 2 * need["fiducial", 1000][0], need
    into = data / "Quijote" / "download"
    def on(d, name):
        b = d["window"]["buttons"][name]
        return b["enabled"] and not b["hidden"]
    assert d["download"]["into"] == str(into / "fiducial" / "0") and "snapdir_004" in note("at first, the download", d), d["window"]
    assert not on(d, "run") and not on(d, "queue") and not on(d, "use") and note("at first", d, "line"), d["window"]
    d = window(run_no="")                                              # no half paths without a number
    assert note("no number", d) and not on(d, "copy") and not on(d, "run"), d["window"]
    d = window(set="Om_p", run_no="4", snapdir_002=True)
    assert all(w in d["window"]["needs"] for w in ("/Om_p/4/snapdir_002", "/Om_p/4/snapdir_004")) and "ICs" not in d["window"]["needs"], d["window"]
    d = window(set="BSQ", run_no="1")
    assert note("a set with other numbers", d) and not on(d, "copy"), d["window"]
    there = (into / "BSQ" / "1").as_posix()            # as Globus names it: '/D/x' for Windows' 'D:/x'
    assert d["window"]["needs"].endswith("into " + (f"/{there[0]}{there[2:]}" if os.name == "nt" else there)), d["window"]
    d = window(data_root="")
    assert note("no data folder", d) and not on(d, "copy"), d["window"]
    d = window(set="fiducial_HR", **{f"snapdir_00{i}": True for i in range(5)}, grab=str(root / "window.png"))
    assert 50 < d["download"]["gb"] < 70 and note("everything of a finer box", d) and not d["cut"], d          # the window grows with its text
    Q.make(into, "Om_p", "4", n=8, blosc=False, snaps=(2, 4), omega_m=0.3275)
    d = window(set="Om_p", run_no="4", run=True)
    assert "snapdir_004" in d["found"] and d["job"]["kind"] == "quijote", d["window"]
    said += ["found: " + d["found"], "the job: " + d["job"]["summary"]]
    assert not d["job"]["problems"], d["job"]
    for st in d["job"]["steps"]:                                    # the run panel's steps, run here
        run(*st["argv"])
    d = window(set="Om_p", run_no="4", use=True)
    assert note("set up", d, "line") and d["use"]["spec"]["sim"] == "Quijote-Om_p-4", d["window"]
    assert d["use"]["spec"]["snapshots"] == [99] and d["use"]["spec"]["data_root"] == str(data), d["use"]
    # what has arrived is set up, whatever is ticked (the ticks go back to z = 0 with each window); a folder that is a link
    Q.make(root / "disk", "h_p", "2", n=8, blosc=False, ics=False, snaps=(2,), h=0.6911)
    (into / "h_p").mkdir()
    (root / "disk/h_p").rename(root / "disk/elsewhere")
    if os.name == "nt": (root / "disk/elsewhere/2").rename(into / "h_p" / "2")      # (links need a right of their own there)
    else: (into / "h_p" / "2").symlink_to(root / "disk/elsewhere/2")
    d = window(set="h_p", run_no="2", run=True)
    box = sim(data, "h_p-2")
    for st in d["job"]["steps"]:
        run(*st["argv"])
    assert [p.name for p in box.glob("snapdir_*")] == ["snapdir_050"], list(box.iterdir())
    # one that stopped half way is not set up
    (box / "quijote.json").unlink()
    d = window(set="h_p", run_no="2")
    assert note("one that stopped half way", d, "line") and not on(d, "use"), d["window"]
    words.say("Quijote window", said)
    # the Data tab does not ask TNG's API for it
    p = subprocess.run([str(LAMINA), "job", "data"], capture_output=True, text=True, timeout=60, env=plain_env(TMP),
                       input=json.dumps([{"data_root": str(data), "sim": "Quijote-Om_p-4", "snapshots": [67], "download_snapshots": True}]))
    errors = [t for level, t in json.loads(p.stdout)[0]["problems"] if level == "error"]
    assert errors
    words.say("Data tab: a Quijote box's snapshot", errors)


check("Blosc-compressed HDF5, as Quijote's snapshots are: every particle, the header, the numbers, neutrinos left out", t_blosc)
check("plain HDF5", lambda: t_format("plain", blosc=False))
check("Gadget binary, format 1, little-endian", lambda: t_format("binary1", kind="binary"))
check("Gadget binary, format 2, big-endian, HDF5 initial conditions", lambda: t_format("binary2", kind="binary", fmt=2, order=">", ics_kind="hdf5"))
check("no ICs folder: each particle's place on the initial grid from its ID, for every order of the tiles and axes", t_lattice)
check("files there already: another box's, damaged ones and other snapshots' are left alone, and so are the downloads", t_there_already)
check("combined_ics.hdf5: never in another order than the snapshots'; downloaded ones are kept", t_ics_kept)
check("the cosmology: the set's, Cosmo_params.dat, the command line's, a separate universe's", t_parameters)
check("refusals: missing, cut short, doubled or absent IDs, mixed files, damaged positions, unknown sets", t_refusals)
check("a compression this program lacks is named, with the way out", t_filter)
check("--dry-run, several boxes, --snapshots, --force, --keep-numbers, --delete-source", t_options)
check("--get and --list", t_get)
check("the snapshots' numbers are TNG's at the same redshifts (dtfelib.config)", t_numbers)
check("PS-DTFE (Delaunay and curved cells) and DTFE on the downloaded files: compressed, plain, binary in either byte order, bit for bit", t_programs)
check("Gadget binary files with other blocks, names, no velocities or no particles: read for what they have", t_binary_files)
check("run_ps_dtfe.sh, lamina voids and population on a converted box; downloaded and grid initial positions agree", t_end_to_end)
words.check("the app's Quijote window: the download, the job, the Grids tab after it", t_app, windows=None)
sys.exit(summary())
