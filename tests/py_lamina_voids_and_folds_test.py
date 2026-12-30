"""The tables that Explore's presets read, made ahead (the Grids tab's "Voids and folds"; EXPLORE_TABLES of lamina run; lamina
explore tables; src/analysis/jobs/preset_needs.cc), on a small Zel'dovich universe at three redshifts, run with the real ./PS-DTFE.
  * the file names are those Explore reads: worked out here again from the files' sizes and dates; the numbers are those of
    void-tree, basins, fold-class, nexus and skeleton-mesh asked for by hand, and of a count over the particles here;
  * a second run makes nothing again; one table gone, or one older than its grid, is made again; a run over one snapshot keeps the others';
  * what cannot be made is left out with the reason (standard DTFE, a window, 2D, one snapshot, no initial conditions, more
    memory than there is), and a table that fails stops no run;
  * the app: the preset and the five ticks, what each asks of a run and of the disk, the reasons of the grey ones, the settings
    kept; "Missing…" beside each menu of presets: what it lists, and the jobs of Make, run; "Make missing files…"; and that the
    presets' own reader finds what a run made; before grids are replaced it asks.
Usage:  python3 tests/py_lamina_voids_and_folds_test.py      (exit 0 = pass; needs ./lamina and ./PS-DTFE, the app part ./lamina-app)"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from _app_golden import plain_env, plain_home
from _harness import REPO, Skip, check, hide_dtfe_runs, setup, summary

TMP = Path(setup("lamina_tables_"))
hide_dtfe_runs(TMP)
plain_home(TMP)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")
for binary in (LAMINA, REPO / "PS-DTFE", REPO / "DTFE"):
    if not binary.exists():
        print(f"SKIP: {binary} not built")
        sys.exit(0)
try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)

H, OM = 0.6774, 0.3089
N, BOX, G = 32, 48.0, 32                    # particles and cells a side, Mpc
ZS = (1.0, 0.5, 0.0)
ROOT, SIM = TMP / "data", "ZEL32-Dark"
CACHE = Path(os.environ["LAMINA_CACHE_DIR"])
TABLES = ("tree", "skeleton", "fold_class", "nexus_class", "fates")
NAMES = {"tree": "Void tree", "skeleton": "Caustic skeleton", "fold_class": "Fold class", "nexus_class": "NEXUS+ class", "fates": "Void fates"}


# ---- the universe ----
def growth(z):
    """Linear growth, 1 now (Carroll, Press & Turner 1992)."""
    def g(z):
        e2 = OM * (1 + z) ** 3 + 1 - OM
        om, ol = OM * (1 + z) ** 3 / e2, (1 - OM) / e2
        return 2.5 * om / (om ** (4 / 7) - ol + (1 + om / 2) * (1 + ol / 70)) / (1 + z)
    return g(z) / g(0)


def write(path, x, z, ids, box=BOX):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["HubbleParam"], h["HFreeUnits"], h["Omega0"], h["OmegaLambda"] = box * 1000, H, H, OM, 1 - OM
        h["Redshift"], h["Time"] = z, 1 / (1 + z)
        h["NumFilesPerSnapshot"] = 1
        for k in ("Cooling", "Entropy_ICs", "Feedback", "Metals", "Sfr", "StellarAge"):
            h["Flag_" + k] = 0
        h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, len(x), 0, 0, 0, 0], np.int32)
        h["MassTable"] = np.array([0, OM * 27.7536627 * H * H * box ** 3 / len(x), 0, 0, 0, 0])
        p = f.create_group("PartType1")
        p["Coordinates"] = (np.mod(x, box) * 1000).astype(np.float32)
        p["Velocities"] = np.zeros_like(x, np.float32)
        p["ParticleIDs"] = ids.astype(np.uint64)


def simulate(sim, rms=2.5, seed=5):
    """A lattice moved along one Gaussian field, further at every snapshot."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(N, 1 / N)
    k = 2 * np.pi / BOX * np.stack(np.meshgrid(f, f, np.fft.rfftfreq(N, 1 / N), indexing="ij"))
    k2 = (k ** 2).sum(0)
    k2[0, 0, 0] = 1
    delta = np.fft.rfftn(rng.standard_normal((N,) * 3)) * k2 ** -0.6 * np.exp(-k2 * (BOX / N) ** 2 / 2)
    psi = np.stack([np.fft.irfftn(1j * k[a] / k2 * delta, s=(N,) * 3, axes=(0, 1, 2)) for a in range(3)], -1).reshape(-1, 3)
    psi *= rms / psi.std()
    q = np.stack(np.meshgrid(*[np.arange(N) * BOX / N] * 3, indexing="ij"), -1).reshape(-1, 3)
    ids = np.arange(1, N ** 3 + 1)
    write(sim / "combined_ics.hdf5", q + growth(127) * psi, 127.0, ids)
    for i, z in enumerate(ZS):
        o = rng.permutation(N ** 3)
        write(sim / f"snapdir_{i:03d}" / f"combined_{i:03d}.hdf5", (q + growth(z) * psi)[o], z, ids[o])


def lamina(*args, env=None, **more):
    e = {k: v for k, v in os.environ.items() if k not in ("LAMINA_DATA_ROOT", "LAMINA_SIM", "EXPLORE_TABLES", "FIELDS")}
    e.update(LAMINA_DATA_ROOT=str(ROOT), LAMINA_REPO=str(REPO), OMP_NUM_THREADS="2", OMP_WAIT_POLICY="passive", **{k: str(v) for k, v in (env or {}).items()})
    p = subprocess.run([str(LAMINA), *map(str, args)], capture_output=True, text=True, env=e, timeout=600, cwd=REPO, **more)
    return p.returncode, p.stdout + p.stderr


def drive(kind, *snaps, sim=SIM, grid=G, **env):
    return lamina("run", kind, "-s", sim, "-g", grid, *snaps,
                  env={"MEAN_FIELD_GRIDS": 0, "FIELDS": "density_a velocity_a", **env})


def grids(n, sim=SIM, prefix="ps_output"):
    return ROOT / sim / f"snapdir_{n:03d}" / prefix


# ---- where Explore reads them ----
def name(kind, first, files, sigma, m):
    """void_tables.cc's name of a table: a hash of its files as they are now, the smoothing length and the cells."""
    key = f"{kind}{version()}"
    for f in files:
        st = os.stat(f)
        key += f"|{os.path.realpath(f)}|{st.st_size}|{st.st_mtime_ns}"
    key += f"|{sigma:.9g}|{m}" + ("|cells" if kind == "fates" else "")
    return CACHE / "tables" / f"{kind}.{Path(first).parent.name}.{sigma:.4g}Mpc.{hashlib.sha1(key.encode()).hexdigest()[:16]}.hdf5"


def version():
    text = (REPO / "src/analysis/voids/void_tables.cc").read_text()
    return int(text.split("constexpr int kVersion = ")[1].split(";")[0])


def expected(n, snaps=(0, 1, 2), sim=SIM, prefix="ps_output"):
    """The files of one snapshot's tables: by the smoothing lengths of docs/output-files.md."""
    den = f"{grids(n, sim, prefix)}.a_den"
    others = [n, *[i for i in sorted(snaps, key=lambda i: ZS[i]) if i != n]]          # (shown first, then the latest first)
    dens = [f"{grids(i, sim, prefix)}.a_den" for i in others]
    parts = [ROOT / sim / f"snapdir_{i:03d}" / f"combined_{i:03d}.hdf5" for i in others]
    fates = max(0.5, round(2 * 3 * (BOX / 110) ** 0.5) / 2)
    return {"tree": [name("tree", den, [den], 10 * BOX / 512, 0), name("tree", den, [den], 5 * BOX / 512, 256)],
            "fates": [name("fates", den, [*dens, *parts], fates, 256)],
            "fold_class": [Path(f"{grids(n, sim, prefix)}.a_foldClass")], "nexus_class": [Path(f"{grids(n, sim, prefix)}.a_nexusClass")]}


def plan(*roots, more=()):
    """{table: (state, bytes, why, files)} of each output, as lamina and the app have it."""
    rc, out = lamina("explore", "tables", *roots, "--root", ROOT, "--plan", *more)
    assert rc == 0, out
    rows = [ln.split("\t") for ln in out.splitlines() if ln.startswith("TABLE\t")]
    return {r[1]: (r[2], int(r[3]), r[4], [Path(x) for x in r[5:]]) for r in rows}


def same_table(a, b):
    """Two HDF5 tables hold the same numbers."""
    with h5py.File(a) as f, h5py.File(b) as g:
        keys = [[], []]
        for x, into in ((f, keys[0]), (g, keys[1])):
            x.visititems(lambda k, o, into=into: into.append(k) if isinstance(o, h5py.Dataset) else None)
        assert sorted(keys[0]) == sorted(keys[1]) and keys[0], (keys, a)
        for k in keys[0]:
            assert np.array_equal(f[k][()], g[k][()], equal_nan=f[k].dtype.kind == "f"), (k, a, b)


ALL = dict(EXPLORE_TABLES="all", PS_CAUSTICS=1)


def t_run():
    simulate(ROOT / SIM)
    rc, log = drive("ps", 0, 1, 2, **ALL)
    assert rc == 0 and "3 processed, 0 skipped, 0 failed" in log, log[-3000:]
    assert "WARNING" not in log and "not made" not in log, log[-3000:]
    for t in TABLES[:-1]:
        assert log.count(f"  {NAMES[t]}: ") == 3, (t, log[-3000:])
    # (the fates once all three are done, one table a snapshot)
    assert log.index("Void fates over 3 snapshots") > log.rindex("NEXUS+ class: ") and log.count("  Void fates of snapdir_") == 3, log[-1500:]
    for n in range(3):
        for t, files in expected(n).items():
            assert all(f.is_file() for f in files), (n, t, files, sorted((CACHE / "tables").iterdir()))
    assert len(list((CACHE / "tables").glob("*.hdf5"))) == 9 and len(list((CACHE / "skeleton").glob("*.hdf5"))) == 3


def t_numbers():
    """The tables are the tools' own at those smoothing lengths, and what a preset draws agrees with the particles."""
    n = 2
    den, where = f"{grids(n)}.a_den", expected(n)
    by_hand = TMP / "by_hand.hdf5"
    for file, args in ((where["tree"][0], ("--smooth-mpc", 10 * BOX / 512)), (where["tree"][1], ("--smooth-mpc", 5 * BOX / 512, "--cells", 256))):
        rc, out = lamina("void-tree", den, "-o", by_hand, "--no-map", *args, env={"LAMINA_SIM": SIM})
        assert rc == 0, out
        same_table(file, by_hand)
    rc, out = lamina("basins", den, f"{grids(1)}.a_den", f"{grids(0)}.a_den", "-o", by_hand, "--smooth-mpc", 2.0, "--cells", 256, "--no-map", env={"LAMINA_SIM": SIM})
    assert rc == 0, out
    same_table(where["fates"][0], by_hand)
    with h5py.File(where["fates"][0]) as f:
        assert np.allclose(f["redshift"][()], [0.0, 0.5, 1.0]), f["redshift"][()]
    skeleton = plan(grids(n))["skeleton"][3][0]
    rc, out = lamina("skeleton-mesh", grids(n), "-o", by_hand)
    assert rc == 0, out
    same_table(skeleton, by_hand)
    # the tree's voids: the minima of the density smoothed here
    rho = np.fromfile(den, np.float32).reshape((G,) * 3).astype(float)
    s = 10 * BOX / 512 / (BOX / G)
    far = np.arange(-int(4 * s + 0.5), int(4 * s + 0.5) + 1)
    weight = np.exp(-0.5 * (far / s) ** 2) / np.exp(-0.5 * (far / s) ** 2).sum()
    smooth = rho / rho.mean() - 1
    for axis in range(3):
        smooth = sum(w * np.roll(smooth, x, axis) for w, x in zip(weight, far))
    around = [np.roll(smooth, (a, b, c), (0, 1, 2)) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    low = smooth < np.min(around, axis=0)
    with h5py.File(where["tree"][0]) as f:
        cells = np.floor(f["pos_mpc"][()] / (BOX / G)).astype(int) % G
        delta = f["delta"][()]
    assert len(cells) == low.sum() > 5 and low[tuple(cells.T)].all(), (len(cells), low.sum())
    assert np.abs(delta - smooth[tuple(cells.T)]).max() < 0.01, np.abs(delta - smooth[tuple(cells.T)]).max()
    # the fold class where nothing has crossed: a cell with one stream lies in matter that has not folded; the class grid's own shares
    fold = np.fromfile(where["fold_class"][0], np.float32).reshape((G,) * 3)
    nexus = np.fromfile(where["nexus_class"][0], np.float32).reshape((G,) * 3)
    streams = np.fromfile(f"{grids(n)}.a_streams", np.float32).reshape((G,) * 3)
    assert set(np.unique(fold)) <= {0, 1, 2, 3} and set(np.unique(nexus)) <= {0, 1, 2, 3}, (np.unique(fold), np.unique(nexus))
    assert (fold[streams <= 1.0] == 0).mean() > 0.9 > (fold[streams > 1.5] == 0).mean(), ((fold[streams <= 1.0] == 0).mean(), (fold[streams > 1.5] == 0).mean())
    assert rho[nexus == 0].mean() < rho.mean() < rho[nexus >= 2].mean()


def files_now():
    return {str(p): p.stat().st_mtime_ns for d in (CACHE / "tables", CACHE / "skeleton", ROOT) for p in d.rglob("*") if p.is_file() and p.suffix != ".runlog"}


def t_again():
    """Nothing twice; what is gone or out of date again, and only that."""
    before = files_now()
    rc, log = drive("ps", 0, 1, 2, **ALL)
    assert rc == 0 and "3 up to date" in log and log.count(": up to date") >= 15, log[-2500:]
    after = files_now()
    made = {k for k in after if after[k] != before.get(k) and ("/tables/" in k or "/skeleton/" in k or "Class" in k)}
    assert not made, made
    assert {t: v[0] for t, v in plan(grids(1)).items()} == dict.fromkeys(TABLES, "ready"), plan(grids(1))
    gone, old = expected(1)["tree"][0], expected(0)["nexus_class"][0]
    gone.unlink()
    os.utime(old, ns=(1, 1))
    assert plan(grids(1))["tree"][0] == "todo" and plan(grids(1))["tree"][3][0] == gone and plan(grids(0))["nexus_class"][0] == "todo"
    # halves of tables, of a program that is gone: one of two days ago, one of now (another machine's, maybe); one of a living program
    ended = subprocess.Popen(["true"])
    ended.wait()
    halves = [CACHE / "tables" / f"{x}.hdf5.{pid}.partial" for x, pid in (("a", ended.pid), ("b", ended.pid), ("c", os.getpid()))]
    for f, ago in zip(halves, (48, 0, 48)):
        f.write_bytes(b"half")
        os.utime(f, (time.time() - 3600 * ago,) * 2)
    # one snapshot: the fates over all three that are there are up to date
    rc, log = drive("ps", 1, **ALL)
    assert [f.exists() for f in halves] == [False, True, True], halves
    [f.unlink() for f in halves[1:]]
    assert rc == 0 and gone.is_file() and "Void fates: up to date" in log and "  Fold class: up to date" in log and "Void tree: up to date" not in log, log[-1500:]
    rc, log = lamina("explore", "tables", grids(0), grids(1), "--root", ROOT, "--make", "nexus_class,fold_class")
    assert rc == 0 and "NEXUS+ class of snapdir_001: up to date" in log and "NEXUS+ class of snapdir_000: up to date" not in log and old.stat().st_mtime_ns > 1, log


def t_left_out():
    """What cannot be made, and why; none of it stops a run."""
    rc, log = drive("dtfe", 2, EXPLORE_TABLES="all")
    assert rc == 0 and "1 processed, 0 skipped, 0 failed" in log and "Fold class: not made, standard DTFE has no streams" in log, log[-2500:]
    assert "Void fates: not made, needs another snapshot" in log and "WARNING" not in log, log[-1500:]
    for t in ("tree", "nexus_class"):
        assert all(f.is_file() for f in expected(2, (2,), prefix="output")[t]), (t, log[-1500:])
    # no initial conditions
    bare = ROOT / "BARE-Dark"
    for n in (1, 2):
        (bare / f"snapdir_{n:03d}").mkdir(parents=True)
        shutil.copy(ROOT / SIM / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5", bare / f"snapdir_{n:03d}")
        for e in ("a_den", "a_streams"):
            shutil.copy(f"{grids(n)}.{e}", f"{grids(n, 'BARE-Dark')}.{e}")
        side = json.loads(Path(f"{grids(n)}.gui.json").read_text()) if Path(f"{grids(n)}.gui.json").is_file() else {}
        side.update(estimator="ps", dim=3, periodic=True, box_mpc=[0, BOX] * 3, redshift=ZS[n], input_file=str(bare / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5"))
        side.pop("lagrangian_input", None)
        Path(f"{grids(n, 'BARE-Dark')}.gui.json").write_text(json.dumps(side))
    got = plan(grids(2, "BARE-Dark"))
    assert got["fold_class"][2] == got["skeleton"][2] == "needs the initial conditions" and got["fates"][0] == "todo" == got["tree"][0], got
    # a window, and two dimensions
    for sim, box, periodic, dim in (("CUT", [0, BOX / 2] * 3, False, 3), ("FLAT", [0, BOX] * 2, True, 2)):
        d = ROOT / sim / "snapdir_002"
        d.mkdir(parents=True)
        np.ones((G,) * dim, np.float32).tofile(d / "ps_output.a_den")
        (d / "ps_output.gui.json").write_text(json.dumps(dict(estimator="ps", dim=dim, periodic=periodic, box_mpc=box, redshift=0.0, input_file="gone.hdf5")))
        why = {v[2] for v in plan(d / "ps_output").values()}
        assert why == {"needs a whole periodic box" if dim == 3 else "needs a 3D output"}, (sim, why)
        rc, log = lamina("explore", "tables", d / "ps_output", "--root", ROOT)
        assert rc == 0 and log.count("not made, ") == 5, (rc, log)


def t_memory():
    """1820^3 particles on 64 GB: the fold class is planned as left out, on 26 GB the skeleton and the fates too (these: 4
    bytes a particle), nothing of 910^3 on 64; so is what is asked for."""
    big = TMP / "big"
    for side, ram, none in ((1820, 64, {"fold_class"}), (1820, 26, {"skeleton", "fold_class", "fates"}), (910, 64, set())):
        fake = big / f"P{side}-Dark" / "snapdir_001" / "combined_001.hdf5"
        fake.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(fake, "w") as f:
            h, count = f.create_group("Header").attrs, side ** 3
            h["NumPart_ThisFile"] = h["NumPart_Total"] = np.array([0, count % 2 ** 32, 0, 0, 0, 0], np.uint32)
            h["NumPart_Total_HighWord"] = np.array([0, count >> 32, 0, 0, 0, 0], np.uint32)
            h["MassTable"], h["NumFilesPerSnapshot"] = np.array([0, 1.0, 0, 0, 0, 0]), 1
            h["BoxSize"], h["Time"], h["Redshift"], h["Omega0"], h["OmegaLambda"], h["HubbleParam"] = 110000.0, 1.0, 0.0, 0.3, 0.7, 0.7
        rc, out = lamina("diskplan", "--tables", "all", "--", str(REPO / "PS-DTFE"), fake, TMP / "fake", "--grid", 1024, "--periodic", "--exact", "--mpc-unit", 1000,
                         "--field", "density_a", "--ps-lagrangian-input", fake, env={"LAMINA_RAM_GB": ram})
        rows = {r[2]: (int(r[1]), r[-1]) for r in (ln.split("\t") for ln in out.splitlines()) if r[0] == "DISK-PLAN" and r[2] in TABLES}
        assert rc == 0 and set(rows) == set(TABLES), out
        assert {t for t in TABLES if rows[t][0] == 0} == {t for t in TABLES if rows[t][1].endswith(" of memory")} == none, (side, ram, rows)
        shutil.copy(fake, big / f"P{side}-Dark" / "combined_ics.hdf5")
        # the Grids tab says it before the run
        spec = dict(data_root=str(big), sim=f"P{side}-Dark", snapshots=[1], grid=1024, fields=["density_a"], tables="all")
        got = app("--dump-tabs", {"tabs": [1], "plan": True, "jobs": {"spec": spec}}, root=big, LAMINA_RAM_GB=ram)["tabs"][0]
        said = [x[0] for x in got["panel"]["checks"] if "skipped, needs" in x[0]]
        assert [x.split(":")[0].split()[-2:] for x in said] == [NAMES[t].split() for t in TABLES if t in none], got["panel"]["checks"]
        tip = ticks(got["page"])["Fold class"][2].splitlines()[-1]
        assert ("Skipped: needs 285 GB of memory" if none else "4.3 GB per snapshot; skipped when short of disk") == tip, tip
    # an output's own: no table that this computer cannot make is offered
    cls = expected(0)["fold_class"][0]
    os.utime(cls, ns=(1, 1))
    rc, out = lamina("explore", "tables", grids(0), "--root", ROOT, "--plan", "--make", "fold_class", env={"LAMINA_RAM_GB": 0.001})
    assert rc == 0 and out.split("\t")[2] == "none" and out.split("\t")[4].startswith("needs ") and " of memory" in out, out
    # short of it for now: left out of a run, a failure where it was asked for by hand
    for strict, want in (((), (0, "Fold class: not made, needs ")), (("--strict",), (1, "WARNING: Fold class not made: needs "))):
        rc, out = lamina("explore", "tables", grids(0), "--root", ROOT, "--make", "fold_class", *strict, env={"LAMINA_FREE_GB": 0.001})
        assert rc == want[0] and want[1] in out and " free" in out, (rc, out)
    assert cls.stat().st_mtime_ns == 1
    rc, out = lamina("explore", "tables", grids(0), "--root", ROOT, "--make", "fold_class", "--strict")
    assert rc == 0 and cls.stat().st_mtime_ns > 1, out


def t_places():
    """Grids outside the data folder, reached through a link, and two that make one table at the same time."""
    far, empty, link = TMP / "far" / SIM, TMP / "empty", TMP / "a link"
    shutil.copytree(ROOT / SIM, far)
    empty.mkdir()
    link.symlink_to(ROOT)
    rows = {r[1]: r for r in (ln.split("\t") for ln in lamina("explore", "tables", far / "snapdir_001" / "ps_output", "--root", empty, "--plan")[1].splitlines())}
    assert rows["fates"][2] == "todo" and not rows["fates"][4], rows
    rc, out = lamina("explore", "tables", link / SIM / "snapdir_001" / "ps_output", "--root", link, "--plan")
    assert {r[1]: (r[2], [Path(x) for x in r[5:] if x.startswith(str(CACHE))]) for r in (ln.split("\t") for ln in out.splitlines())} == {
        t: (v[0], [x for x in v[3] if str(x).startswith(str(CACHE))]) for t, v in plan(grids(1)).items()}, out
    e = dict(os.environ, LAMINA_REPO=str(REPO), OMP_NUM_THREADS="1")
    both = [subprocess.Popen([str(LAMINA), "explore", "tables", str(far / "snapdir_002" / "ps_output"), "--root", str(empty), "--make", "tree,fates"], env=e, cwd=REPO,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(2)]
    said = [p.communicate(timeout=600)[0] for p in both]
    assert [p.returncode for p in both] == [0, 0] and not any("WARNING" in x for x in said), said
    assert not list((CACHE / "tables").glob("*partial*")), list((CACHE / "tables").iterdir())
    shutil.rmtree(far)


def t_failing():
    """A table that fails: a warning, and the run goes on."""
    broken = TMP / "a file, no folder"
    broken.write_text("")
    rc, log = drive("ps", 0, 1, FORCE=1, OUTPUT_PREFIX="second", VOIDS=0, EXPLORE_TABLES="tree nexus_class", LAMINA_CACHE_DIR=broken)
    assert rc == 0 and "2 processed, 0 skipped, 0 failed" in log, log[-2500:]
    assert log.count("WARNING: Void tree not made: ") == 2 and log.count("WARNING: not all tables for Explore were made") == 2, log[-2500:]
    assert log.count("  NEXUS+ class: ") == 2 and expected(1, (0, 1), prefix="second")["nexus_class"][0].is_file(), log[-2500:]
    rc, log = drive("ps", 0, EXPLORE_TABLES="tree walls")
    assert rc == 2 and "EXPLORE_TABLES: unknown table 'walls'" in log, (rc, log[-500:])
    rc, log = lamina("explore", "tables", grids(0), "--make", "walls")
    assert rc == 2 and "unknown table 'walls'" in log, (rc, log)


# ---- what a job asks ----
def job(kind, spec):
    p = subprocess.run([str(LAMINA), "job", kind], input=json.dumps(spec), capture_output=True, text=True, env={**os.environ, "LAMINA_REPO": str(REPO), "LAMINA_FREE_GB": "1000"})
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout)[0]


FIELDS = ["density_a", "velocity_a", "gradient_a", "divergence_a", "shear_a", "vorticity_a"]          # (those of the preset Standard)


def t_jobs():
    """The jobs of the Grids tab hold the tables' names, a run gets them as EXPLORE_TABLES; one of an older version has none."""
    spec = dict(data_root=str(ROOT), sim=SIM, snapshots=[0, 1], grid=G, fields=FIELDS, tables="fates tree")
    got = job("grids", spec)
    assert got["dict"]["tables"] == "fates tree" and got["steps"][0]["env"]["EXPLORE_TABLES"] == "fates tree" and not [x for x in got["problems"] if "fates" in x[1]], got["problems"]
    old = job("grids", {k: v for k, v in spec.items() if k != "tables"})
    assert "tables" not in old["dict"] and "EXPLORE_TABLES" not in old["steps"][0]["env"] and old["memory_key"] == got["memory_key"]
    # one snapshot: its voids are followed into those that have grids already, else there is nothing to follow them into
    alone = [job("grids", {**spec, "snapshots": [1], "output_prefix": x})["problems"] for x in ("ps_output", "new")]
    assert [[x for x in p if "Void fates" in x[1]] for p in alone] == [[], [["warning", "Void fates: tick a second snapshot"]]], alone
    long = job("grids", {**spec, "snapshots": list(range(60))})["problems"]
    assert [x for x in long if "Void fates" in x[1]] == [["info", "Void fates: 3600 passes through the snapshots, after the grids"]], long
    many = job("pipeline", dict(data_root=str(ROOT), sims=[SIM], snapshots=[0, 1, 2], adaptive=True, slice=False, tables="tree fates"))
    env = [st["env"].get("EXPLORE_TABLES") for st in many["steps"]]
    assert many["dict"]["tables"] == "tree fates" and env[0] in ("tree", "tree fates"), env
    own = dict(input_file=str(ROOT / SIM / "snapdir_002" / "combined_002.hdf5"), grid=G, fields=FIELDS, tables="tree fold_class", output_dir=str(TMP), output_name="own")
    whole, cut = (job("custom", {**own, **more})["steps"][-1]["env"] for more in ({}, {"window": [0, 9, 0, 9, 0, 9]}))
    assert (whole["EXPLORE_TABLES"], cut["EXPLORE_TABLES"]) == ("tree fold_class", ""), (whole, cut)
    # on the disk: the class grids are as large as they become, a table of the voids at most what is said
    rc, out = lamina("diskplan", "--tables", "all", "--", str(REPO / "PS-DTFE"), ROOT / SIM / "snapdir_002" / "combined_002.hdf5", grids(2), "--grid", G, "--periodic",
                     "--exact", "--mpc-unit", 1000, "--field", "density_a", "--ps-lagrangian-input", ROOT / SIM / "combined_ics.hdf5")
    rows = {r[2]: int(r[1]) for r in (ln.split("\t") for ln in out.splitlines()) if r[0] == "DISK-PLAN"}
    real = {t: sum(f.stat().st_size for f in files) for t, files in expected(2).items()}
    assert rc == 0 and [rows[t] for t in ("fold_class", "nexus_class")] == [real[t] for t in ("fold_class", "nexus_class")], (out, real)
    assert all(real[t] <= rows[t] for t in ("tree", "fates")) and rows["skeleton"] >= plan(grids(2))["skeleton"][3][0].stat().st_size, (rows, real)
    need = next(ln.split("\t") for ln in out.splitlines() if ln.startswith("DISK-PLAN-NEED"))
    assert int(need[1]) < sum(rows.values()) - rows["tree"], need             # (a full disk leaves them out: no run is refused for them)


# ---- the app ----
def app(option, request, ini=None, root=ROOT, **env):
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    f = TMP / "app.json"
    f.write_text(json.dumps(request))
    p = subprocess.run([str(APP), "--root", str(root), *(["--settings", str(ini)] if ini else []), option, str(f)], capture_output=True, text=True, timeout=300,
                       env=plain_env(TMP, OMP_NUM_THREADS=2, OMP_WAIT_POLICY="passive", LAMINA_CACHE_DIR=CACHE, LAMINA_RHI="none", LAMINA_KEEP_TESS_FREE="0", **env))
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def widgets(node):
    """Every widget of a dump."""
    if isinstance(node, dict):
        if "kind" in node:
            yield node
        for v in node.values():
            yield from widgets(v)
    elif isinstance(node, list):
        for v in node:
            yield from widgets(v)


def ticks(node):
    """{text: (on, enabled, tooltip)} of the ticks in a dump."""
    return {w["text"]: (w["checked"], w["enabled"], w["tip"]) for w in widgets(node) if w["kind"] == "check"}


def t_grids_tab():
    spec = dict(data_root=str(ROOT), sim=SIM, snapshots=[0, 1, 2], grid=G, fields=["density_a"], tables="nexus_class")
    ini = TMP / "grids tab.ini"

    def ask(*do, jobs=None, which=()):
        return app("--dump-tabs", {"tabs": list(which), "do": [{"tab": 1}, *do], **({"jobs": jobs} if jobs else {})}, ini)
    folds, standard = {"preset": ["choose", "grids", "Voids and folds"]}, {"preset": ["choose", "grids", "Standard"]}
    got = ask(standard, folds, standard, folds, {"set": [{"grids_table_fates": False}]}, jobs={"spec": spec}, which=[1])
    did = [d["jobs"]["spec"] for d in got["did"]]
    keys = ("fields", "quality", "grid", "caustics", "keep_tess", "tables")
    of = [tuple(d.get(k, "") for k in keys) for d in did]
    assert of[0][-1] == of[1][-1] == of[3][-1] == "nexus_class" and of[1] == of[3] and not of[1][4], of           # (Standard says nothing of the tables: one's own stay)
    assert of[2] == of[4] == (FIELDS, "exact", of[1][2], True, True, " ".join(TABLES)), of
    assert of[2][:3] == of[1][:3] and of[5][-1] == "tree skeleton fold_class nexus_class", of
    shown = ticks(got["tabs"][0]["page"])
    assert {n: shown[n][:2] for n in NAMES.values()} == {n: (n != "Void fates", True) for n in NAMES.values()}, shown
    # one's own come back too after the preset twice, after another change in between, and to standard DTFE; not over a tick changed since
    size = {"set": [{"grids_grid": str(4 * G)}]}
    dtfe = {**spec, "estimator": "dtfe"}
    for own, do, want in ((spec, [folds, folds, standard], ("ps", "nexus_class")), (spec, [folds, size, standard], ("ps", "nexus_class")),
                          (dtfe, [folds, size, folds, standard], ("dtfe", "nexus_class")),
                          (spec, [folds, {"set": [{"grids_table_tree": False}]}, standard], ("ps", "skeleton fold_class nexus_class fates"))):
        d = app("--dump-tabs", {"tabs": [], "do": [{"tab": 1}, *do], "jobs": {"spec": own}}, TMP / "own.ini")["did"][-1]["jobs"]["spec"]
        assert (d["estimator"], d.get("tables", "")) == want and not d.get("keep_tess") and d["quality"] == of[1][1], (do, d)
    # started again: they are as they were; without streams there is no fold class
    assert ask()["did"][0]["jobs"]["spec"]["tables"] == "tree skeleton fold_class nexus_class"
    shown = ticks(ask(jobs={"spec": {**spec, "estimator": "dtfe"}}, which=[1])["tabs"][0]["page"])
    assert not shown["Fold class"][1] and "Standard DTFE has no streams" in shown["Fold class"][2] and shown["NEXUS+ class"][1], shown


GREY = [{"menu": "map", "id": "a", "name": "Classes", "needs": ["density", "fold_class", "nexus_class"]},
        {"menu": "map", "id": "b", "name": "Potential", "needs": ["potential", "fold_class", "voids"]},
        {"menu": "grid", "id": "c", "name": "Fates", "needs": ["fates", "tree"]},
        {"menu": "zoom", "id": "d", "name": "Folds", "needs": ["tessellation"]}]
WEB = "Cosmic web definitions"            # (the app's own preset, grey without the classes)


def t_missing():
    """The button is there where a preset is grey for want of what can be made; Make queues it, and once made the preset is there."""
    out = str(grids(2))
    for t in ("fold_class", "nexus_class"):
        expected(2)[t][0].unlink()
    shutil.rmtree(CACHE / "tables")
    start = [{"tab": 5}, {"select": out}, *({"add_preset": p} for p in GREY)]
    got = app("--explore-steps", {"steps": [*start, {"dump": True}, {"void_tables": 1}, {"missing": "map", "dialog": str(TMP / "d.png")},
                                            {"missing": "map", "tick": ["Fold class", "Potential"], "make": True}, {"missing": "grid", "tick": ["Void fates", "Void tree"], "make": True},
                                            {"missing": "zoom", "tick": ["Tessellation"], "make": True}]})
    lacks = next(x["presets"]["missing"] for x in got if "presets" in x)
    assert lacks == {"map": [["Classes", "fold_class", "tables", ""], ["Classes", "nexus_class", "tables", ""], ["Potential", "potential", "meanfield", ""],
                             ["Potential", "fold_class", "tables", ""]],
                     "grid": [[WEB, "fold_class", "tables", ""], [WEB, "nexus_class", "tables", ""], ["Fates", "fates", "tables", ""], ["Fates", "tree", "tables", ""]], "zoom": [["Folds", "tessellation", "tables", ""]]}, lacks
    assert [x["ready"] for x in next(x["void_tables"] for x in got if "void_tables" in x)] == [False] * 3
    said = [w.get("title") or w["text"] for w in widgets(next(x["dialog"] for x in got if "dialog" in x)) if w.get("title") or w.get("text")]
    assert [x for x in said if x in ("Classes", "Potential", "Fold class", "NEXUS+ class")] == ["Classes", "Fold class", "NEXUS+ class", "Potential", "Potential", "Fold class"], said
    queue = got[-1]["queue"]
    assert [(q["kind"], q["spec"].get("tables"), q["spec"].get("extra"), q["spec"].get("tessellation")) for q in queue] == [
        ("meanfield", None, "potential", None), ("tables", "fold_class", None, None), ("tables", "fates tree", None, None), ("tables", "", None, True)], queue
    # the jobs of the queue, run: only the preset whose second class was not ticked still lacks something (the caustic classes and one other do for WEB)
    got = app("--explore-steps", {"steps": [*start, *({"job": {"kind": q["kind"], "spec": q["spec"]}} for q in queue), {"rescan": True}, {"select": out}, {"dump": True}, {"void_tables": 1}]})
    now = [x["presets"].get("missing") for x in got if "presets" in x][-1]
    assert now == {"map": [["Classes", "nexus_class", "tables", ""]]} and list(grids(2).parent.glob(".lamina-tessellation-cache/*")), now
    assert all(x["ready"] for x in got[-1]["void_tables"]), got[-1]
    assert {Path(x["file"]).name for x in got[-1]["void_tables"]} == {f.name for t in ("tree", "fates") for f in expected(2)[t]}, got[-1]
    # a preset that would stay grey is not offered: standard DTFE has no fold class
    got = app("--explore-steps", {"steps": [{"tab": 5}, {"select": str(grids(2, prefix="output"))}, {"dump": True}]})
    assert got[-1]["output"].endswith("snapdir_002/output") and WEB not in json.dumps(got[-1]["presets"].get("missing")), got[-1]


def t_again_with_more():
    """A field that only the run can make: its own settings with that field, and what was made from its grids once more after it."""
    out, preset = str(grids(1)), {"menu": "map", "id": "e", "name": "Dispersion", "needs": ["dispersion"]}
    # (the 3D page's own menu has the button too)
    log = Path(out + ".runlog")
    log.write_text(re.sub(r"total wall time   : .*", "total wall time   : 2h 5m 0s", log.read_text()))
    velocity = Path(out + ".a_vel")
    velocity.rename(TMP / "a_vel")
    got = app("--explore-steps", {"steps": [{"tab": 5}, {"select": out}, {"set": {"view": "3d"}}, {"missing": "view3d", "dialog": str(TMP / "d.png")}]})
    (TMP / "a_vel").rename(velocity)
    said = [w["title" if w["kind"] == "group" else "text"] for w in widgets(got[-1]["dialog"]) if w["kind"] in ("label", "check", "group")]
    note = "runs the grids again, about 2.1 h"
    assert said[1:-1] == [x for name in ("Expansion of voids", "Flow out of voids", "Flow into clusters") for x in (name, "Velocity", note)], said
    # it asks before it replaces them; without a yes nothing is queued
    ask = {"missing": "map", "tick": ["Dispersion"], "make": True}
    got = app("--explore-steps", {"steps": [{"tab": 5}, {"select": out}, {"add_preset": preset}, ask, {**ask, "answer": True}]})
    no, yes = got[-2:]
    assert no["queue"] == [] and no["asked"] == yes["asked"] and no["asked"][2] == "Replace", (no, yes)
    assert no["asked"][1].startswith(f"Replace the {G}³ grids of {SIM} snapshot 1 (ps_output, ") and "They stay until the new ones are done. The last run took 2.1 h." in no["asked"][1], no["asked"]
    queue = yes["queue"]
    assert [q["kind"] for q in queue] == ["grids", "tables"] and queue[1]["spec"]["tables"] == "skeleton fold_class nexus_class", queue
    s = queue[0]["spec"]
    assert (s["sim"], s["snapshots"], s["grid"], s["quality"], s["caustics"], s["fields"]) == (SIM, [1], G, "exact", True, ["density_a", "velocity_a", "dispersion_a"]), s
    old = {t: expected(1)[t][0].stat().st_mtime_ns for t in ("fold_class", "nexus_class")}
    app("--explore-steps", {"steps": [{"tab": 5}, {"select": out}, *({"job": {"kind": q["kind"], "spec": q["spec"]}} for q in queue)]})
    assert Path(out + ".a_velDisp").is_file() or list(grids(1).parent.glob("ps_output.a_*isp*")), sorted(grids(1).parent.iterdir())
    got = plan(grids(1))
    assert got["fold_class"][0] == got["nexus_class"][0] == got["skeleton"][0] == "ready", got
    assert all(expected(1)[t][0].stat().st_mtime_ns > old[t] for t in ("nexus_class",)), got
    # the run's own fields and what was made from its grids stay: standard DTFE's, the mean-field extras
    rc, log = drive("dtfe", 1, FIELDS="density_a gradient_a")
    assert rc == 0, log[-1500:]
    ask = {"missing": "map", "tick": ["Velocity"], "make": True, "answer": True}
    got = app("--explore-steps", {"steps": [{"tab": 5}, {"select": str(grids(1, prefix="output"))}, {"add_preset": {**preset, "needs": ["velocity"], "name": "Speed"}}, ask,
                                            {"select": str(grids(2))}, {"add_preset": {**preset, "id": "f"}}, {**ask, "tick": ["Dispersion"]}]})
    own, extra = [x["queue"] for x in got if "queue" in x]
    assert own[0]["spec"]["fields"] == ["density_a", "gradient_a", "velocity_a"] and own[0]["spec"]["estimator"] == "dtfe", own
    assert [q["kind"] for q in extra[len(own):]] == ["grids", "meanfield", "tables"] and extra[len(own) + 1]["spec"]["extra"] == "potential", extra


def main():
    check("lamina run ps over three snapshots with every table: made after each, the fates at the end, under the names Explore reads", t_run)
    check("the tables are those of the tools by hand; the voids are the smoothed density's minima, the classes follow the streams and the density", t_numbers)
    check("a second run makes nothing again; what is gone or older than its grid is made again, alone", t_again)
    check("standard DTFE, a window, 2D, one snapshot, no initial conditions: left out with the reason", t_left_out)
    check("more memory than there is: planned as left out, never offered, a failure only where it was asked for by hand", t_memory)
    check("grids outside the data folder, a data folder reached through a link, one table made by two at once", t_places)
    check("a table that fails stops no run; an unknown one is refused before it starts", t_failing)
    check("a job of the Grids tab: its tables kept, given to the run, planned on the disk", t_jobs)
    check("the Grids tab: the preset, the five ticks, what stays when another preset is chosen, after a restart, without streams", t_grids_tab)
    check("Missing… beside the menus of presets: what it lists, the jobs that it queues, and the presets once those have run", t_missing)
    check("Missing…: a field that only the run can make: the run again with it, then what was made from its grids", t_again_with_more)


if __name__ == "__main__":
    main()
    raise SystemExit(summary())
