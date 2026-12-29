"""lamina box-set (src/analysis/tools/tool_box_set.cc): many boxes with different seeds, run and analysed as one set, on 48^3
boxes whose initial conditions come from a stand-in for monofonIC (a Gaussian field of the seed, written by this test).
  * the plan (--plan) runs nothing; settings that make no box are refused.
  * two boxes: every box's seed, size and tables; the combined table's numbers against the boxes' own catalogues (the
    counts, the mean over the boxes, its error from their scatter) and the errors of the stacked profiles against a
    leave-one-out over the two boxes.
  * --keep: what stays of a box, remembered for the next call; a second call runs nothing again; a third box joins the
    set; other settings are refused, with the ones that differ; too little free disk space stops the set before a box.
  * a box-<seed> folder that holds another simulation is refused and left as it is; so is a damaged set.json; every
    box runs on the first one's mesh, whatever the memory; a profile bin with the voids of one box alone has no error,
    and a first box without profiles does not hide the others'.
  * --pair: the same boxes without dark energy, at the redshifts of equal growth; every change and its error against
    numbers from the two sets' own tables; the settings that make no pair are refused; a partner that moved is said and
    found again. Another matter density and sigma_8 reach lamina twin.
  * plot_box_set.py draws the set and the comparison, one idea a figure, PNG and PDF.
Usage:  python3 tests/py_lamina_box_set_test.py      (exit 0 = pass; needs ./lamina, ./PS-DTFE, h5py, numpy)"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from _harness import REPO, check_ok as check, setup, summary
from _monofonic import stand_in

TMP = Path(setup("lamina_boxset_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
PS = REPO / ("PS-DTFE-double" if os.environ.get("LAMINA_TEST_PRECISION") == "double" else "PS-DTFE")
if not LAMINA.exists() or not PS.exists() or sys.platform == "win32":
    print(f"SKIP: {LAMINA} or {PS} not built, or Windows (the stand-in for monofonIC is a script)")
    sys.exit(0)
try:
    import h5py
    import numpy as np
except ImportError as e:
    print(f"SKIP: needs h5py and numpy ({e})")
    sys.exit(0)

MOCK = stand_in(TMP / "monofonIC")
SET = TMP / "a set"
BASE = ("--box", "70", "--particles", "48", "--redshifts", "1,0", "--smooth-mpc", "4", "--grid", "96", "--pm-steps", "12",
        "--pm-factor", "2", "--min-free-gb", "0.1", "--monofonic", str(MOCK), "--ps-dtfe", str(PS))


def without(*options):
    return [a for o, v in zip(BASE[::2], BASE[1::2]) if o not in options for a in (o, v)]


def box_set(*args, folder=SET, base=BASE, **more):
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}, **more}
    p = subprocess.run([str(LAMINA), "box-set", str(folder), *base, *args], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


def h5(path):
    with h5py.File(path) as f:
        return {k: f[k][...] for k in f if isinstance(f[k], h5py.Dataset)}, dict(f.attrs)


# ---- the plan and the refusals ----
rc, log = box_set("--boxes", "3", "--plan")
check("--plan: says the set, its memory and disk, and runs nothing", rc == 0 and "3 boxes of 70 Mpc/h" in log and "disk:" in log
      and "memory: 0.934 GB of this computer's" in log and not list(SET.glob("box-*")), log[-600:])
rc, log = box_set("--boxes", "1", "--particles", "2048", "--grid", "4096", "--plan", base=without("--particles", "--grid"))
check("--plan: more than the machine's memory is said", rc == 0 and "1 box of 70 Mpc/h" in log and "WARNING: more than this computer's memory: lower --particles" in log, log[-600:])
rc, log = box_set("--boxes", "1", "--particles", "624", "--grid", "256", "--plan", base=without("--particles", "--grid"))
check("--plan: the memory of the initial conditions counts", rc == 0 and "memory: 13.6 GB of" in log, log[-600:])
# memory, disk, the force mesh, then the warnings; a mesh of one cell a particle spacing is warned of, and too little free memory
plan = [box_set("--boxes", "1", "--particles", "624", "--grid", "256", "--plan", base=without("--particles", "--grid", "--pm-factor"), LAMINA_RAM_GB=ram, LAMINA_FREE_GB=free, LAMINA_FREE_DISK_GB="2000")[1]
        for ram, free in (("64", "60"), ("18", "17"), ("18", "10"), ("10", "9"))]
mesh, warned = [w.split("force mesh: ")[-1].split(")")[0] for w in plan], [[x.split(":")[1].strip() for x in w.splitlines() if "WARNING" in x] for w in plan]
check("--plan: the force mesh, from the finest that fits", mesh == ["1872^3 (3 cells per particle spacing"] + 3 * ["624^3 (1 cell per particle spacing"], str(plan))
check("  coarse forces and too little free memory are said, each with what to do", warned[0] == [] and warned[1] == ["coarse forces"] and warned[2] == ["only 10 GB of memory is free now", "coarse forces"]
      and warned[3] == ["more than this computer's memory"], str(warned))
check("  memory, disk, mesh in this order", all(w.index("memory: ") < w.index("disk: ") < w.index("force mesh: ") < (w + "WARNING").index("WARNING") for w in plan), plan[0])
plan = [box_set("--boxes", "1", "--grid", grid, "--smooth-mpc", mpc, "--plan", base=without("--grid", "--smooth-mpc"), LAMINA_FREE_GB=free)[1]
        for grid, mpc, free in (("1024", "4", "60"), ("1024", "4", "20"), ("1024", "0.5,4", "20"), ("1024", "4", "6"), ("256", "4", "20"))]
said = [[x.strip() for x in w.splitlines() if "voids:" in x] for w in plan]
check("  voids that are searched on block averages, only where the memory asks for it", said == [[], ["voids: searched on averages over 2^3 cells, for lack of memory"]] +
      [said[1], ["voids: searched on averages over 4^3 cells, for lack of memory"], []], str(said))
room = [float(box_set("--boxes", "3", "--particles", "624", "--plan", *a, base=without("--particles"))[1].split(" GB a box (")[1].split()[0])
        for a in ((), ("--restart-minutes", "0"))]
check("--restart-minutes 0: a box needs less room on the disk", room[1] < 0.8 * room[0], str(room))
for args, why, word in ((("--boxes", "2", "--restart-minutes", "-1"), "--restart-minutes -1", "--restart-minutes takes"),
                        (("--boxes", "2", "--keep", "some"), "--keep some", "--keep takes"),
                        (("--boxes", "2", "--grid", "16"), "a grid of 16", "--grid takes"),
                        (("--boxes", "2", "--smooth-mpc", "60"), "a smoothing as large as the box", "--smooth-mpc takes"),
                        (("--boxes", "2", "--redshifts", "x"), "a redshift that is no number", "not a number"),
                        (("--boxes", "2", "--redshifts", "0.503,0.5"), "two redshifts with one table name", "at least 0.01 apart"),
                        (("--boxes", "2", "--redshifts", "200"), "a redshift before the start", "too high: the boxes start at z = 127"),
                        (("--boxes", "2", "--redshifts", "0,127", "--plan"), "the start itself, with --plan", "too high"),
                        ((), "no --boxes", "--boxes takes"), (("--combine",), "--combine without a set", "no set to combine")):
    rc, log = box_set(*args, folder=TMP / "bad", base=without(*args))
    check(f"refused: {why}", rc != 0 and word in log and not (TMP / "bad").exists(), log[-300:])
rc, log = box_set("--boxes", "2", "--sim", "Millennium", folder=TMP / "bad", base=())
check("refused: an unknown --sim", rc != 0 and "unknown --sim" in log, log[-300:])

# ---- a first box that fails: the folder keeps its logs and no settings ----
FAILED = TMP / "failed"
first = ("--boxes", "2", "--monofonic", "/bin/false")
rc, log = box_set(*first, folder=FAILED, base=without("--monofonic"))
left = sorted(str(p.relative_to(FAILED)) for p in FAILED.rglob("*") if p.is_file())
check("a first box that fails leaves nothing but its logs", rc == 1 and left == ["box-1001/ics/monofonic.log", "box-1001/logs/twin.log"],
      str(left) + log[-400:])
rc, log = box_set("--boxes", "1", "--particles", "32", "--plan", folder=FAILED, base=without("--particles"))
check("  the same folder takes another set", rc == 0 and "32^3 particles" in log, log[-300:])
# a set.json with a redshift that no box can start from binds nothing
(FAILED / "set.json").write_text(json.dumps({"made_by": "lamina box-set", "sim": "custom", "box_mpc_h": 70.0, "particles": 48, "pm_steps": 12,
                                             "pm_factor": 2, "redshifts": [200.0], "grid": 96, "smooth_mpc": [4.0], "velocity": True,
                                             "seeds": [1001], "keep": "snapshots"}))
rc, log = box_set("--boxes", "2", "--plan", folder=FAILED)
check("  a set.json of z = 200 does not keep the folder", rc == 0 and "2 boxes of 70 Mpc/h" in log, log[-300:])
(FAILED / "set.json").unlink()

# ---- two boxes ----
rc, log = box_set("--boxes", "2", "--keep", "grids")
check("two boxes run through (twin, PS-DTFE, voids, combined)", rc == 0 and "done; the combined tables" in log, log[-900:])
if rc == 0:
    seeds = [1001, 1002]
    js = json.loads((SET / "set.json").read_text())
    tw = [json.loads((SET / f"box-{s}/twin.json").read_text()) for s in seeds]
    check("each box a twin of its own seed, all of one size", js["seeds"] == seeds and [t["seed"] for t in tw] == seeds
          and all(t["code"] == "pm" and t["particles"] == 48 for t in tw), str(js) + str(tw[0]))
    d050 = {s: json.loads((SET / f"box-{s}/snapdir_050/ps_output.gui.json").read_text()) for s in seeds}
    check("the grids lie where Explore looks, numbered as TNG's snapshots, with their settings beside them",
          sorted(p.name for p in (SET / "box-1001").glob("snapdir_*")) == ["snapdir_050", "snapdir_099"]
          and all(abs(d["redshift"] - 1) < 1e-6 and d["elements"] == "quadratic" and abs(d["box_mpc"][1] - 70 / 0.6774) < 1e-9
                  and d["input_file"].endswith(f"box-{s}/output/snapshot_000.hdf5") for s, d in d050.items()), str(d050))
    pos = [h5py.File(SET / f"box-{s}/output/snapshot_001.hdf5")["PartType1/Coordinates"][:] for s in seeds]
    check("the boxes are different ones", np.abs(pos[0] - pos[1]).max() > 1)
    check("--keep grids: snapshots, grids and tables stay, the initial conditions go",
          all((SET / f"box-{s}/output/snapshot_00{i}.hdf5").exists() for s in seeds for i in (0, 1))
          and len(list(SET.glob("box-*/snapdir_*/ps_output.a_den"))) == 4 and not list(SET.glob("box-*/ics/ics.hdf5"))
          and len(list(SET.glob("box-*/tables/z*_s4_voids.h5"))) == 4)
    t, at = h5(SET / "combined/z0.00_s4.h5")
    v = (at["box_mpc"]) ** 3
    n = t["voids_per_box"]
    check("the combined table: two boxes, their seeds, a linear theory beside them", at["n_boxes"] == 2 and list(t["seeds"]) == seeds
          and abs(at["box_mpc"] - 70 / 0.6774) < 1e-6 and n.min() > 5 and t["sf_theory_dn_dlnr"].max() > 0, str(at))
    own = [np.array([(t["r_v"][t["r_v_box"] == b] >= r).sum() for r in t["radii_mpc"]]) / v for b in (0, 1)]
    mean = (own[0] + own[1]) / 2
    err = np.abs(own[0] - own[1]) / 2      # the scatter of two values over sqrt(2)
    check("n(> R) is the mean over the boxes, its error their scatter / sqrt(2)", np.allclose(t["n_cum"], mean, rtol=1e-6)
          and np.allclose(t["n_cum_err"], err, rtol=1e-6, atol=1e-15) and np.allclose(t["n_cum_boxes"], own, rtol=1e-6)
          and np.allclose(t["n_cum_scatter"], err * np.sqrt(2), rtol=1e-6, atol=1e-15), str(t["n_cum"] - mean))
    lnr = np.diff(np.log(t["edges_mpc"]))
    hist = [np.histogram(t["r_v"][t["r_v_box"] == b], t["edges_mpc"])[0] for b in (0, 1)]
    check("dn/dlnR: the voids counted, per ln R and volume", np.array_equal(t["dn_dlnr_count"], hist[0] + hist[1])
          and np.allclose(t["dn_dlnr"], (hist[0] + hist[1]) / 2 / v / lnr, rtol=1e-6)
          and np.allclose(t["dn_dlnr_poisson"], np.sqrt(hist[0] + hist[1]) / 2 / v / lnr, rtol=1e-6))
    cat = [h5(SET / f"box-{s}/tables/z0.00_s4_population.h5") for s in seeds]
    ms = [h5(SET / f"box-{s}/tables/z0.00_s4_multistream.h5") for s in seeds]
    check("the multi-stream volume of each box, from particles three times as far apart", abs(js["multistream_mpc"] / (3 * 70 / 0.6774 / 48) - 1) < 1e-3
          and all(a["spacing_mpc"] == at["multi_stream_spacing_mpc"] and abs(a["spacing_mpc"] / js["multistream_mpc"] - 1) < 1e-3 for _, a in ms) and np.allclose(t["multi_stream_per_box"], [m["volume_fraction"][0] for m, _ in ms])
          and abs(at["multi_stream_mean"] - t["multi_stream_per_box"].mean()) < 1e-12 and 0.01 < at["multi_stream_mean"] < 0.3, str(at) + str(js))
    check("the voids are those of the boxes' own tables", all(len(t["r_v"][t["r_v_box"] == b]) == n[b] for b in (0, 1)), str(n))
    pr = [h5(SET / f"box-{s}/tables/z0.00_s4_profiles.h5") for s in seeds]
    ok = np.isfinite(t["density"]) & (t["density_err"] > 0)
    check("stacked profiles: low inside, rising outwards, with errors", ok.sum() > 20
          and np.nanmean(t["density"][:, :3]) < 0.6 < np.nanmean(t["density"][:, -5:]), str(t["density"][:, ::6]))
    check("the outflow is positive at the voids' edges and near linear theory's",
          np.nanmean(t["v_r"][:, 8:14]) > 0 and 0.3 < np.nanmean(t["v_r"][:, 8:14]) / np.nanmean(t["v_r_linear"][:, 8:14]) < 2.0,
          str(t["v_r"][:, 8:14]) + str(t["v_r_linear"][:, 8:14]))

    log = box_set("--boxes", "3", "--plan", folder=TMP / "timed")[1]
    check("--plan says the time of the boxes made before it", "  time: about " in log and " a box, " in log and " in all" in log, log[-400:])

    # ---- going on ----
    kept = {p: p.stat().st_mtime_ns for p in SET.glob("box-*/**/*") if p.is_file()}
    rc, log = box_set("--boxes", "2")
    check("the same command again, --keep left out, runs nothing and removes nothing", rc == 0 and "the density on" not in log
          and kept == {p: p.stat().st_mtime_ns for p in SET.glob("box-*/**/*") if p.is_file()} and "removed" not in log, log[-400:])
    rc, log = box_set("--boxes", "3", "--grid", "64", base=without("--grid"))
    check("refused: another grid in the same set, named", rc != 0 and "other settings" in log and "grid" in log, log[-400:])
    rc, log = box_set("--boxes", "3", "--min-free-gb", "9999999", base=without("--min-free-gb"))
    check("too little free disk space stops the set before the next box", rc != 0 and "GB is free" in log
          and not (SET / "box-1003/output").exists(), log[-400:])
    rc, log = box_set("--boxes", "3", "--keep", "tables")
    t3, at3 = h5(SET / "combined/z0.00_s4.h5")
    check("a third box joins the set", rc == 0 and at3["n_boxes"] == 3 and list(t3["seeds"]) == [1001, 1002, 1003]
          and np.allclose(t3["n_cum_boxes"][:2], t["n_cum_boxes"]), log[-400:])
    check("--keep tables: no particles and no grids stay, in the earlier boxes either", not list(SET.glob("box-*/output/*.hdf5"))
          and not list(SET.glob("box-*/snapdir_*")) and len(list(SET.glob("box-*/tables/*_voids.h5"))) == 6)
    check("... and it says what it removed", log.count("removed its") == 3 and "--keep tables)" in log, log[-600:])
    (SET / "combined/z0.00_s4.h5").unlink()
    rc, log = box_set("--combine", base=())
    check("--combine makes the tables again from what is there", rc == 0 and np.allclose(h5(SET / "combined/z0.00_s4.h5")[0]["n_cum"], t3["n_cum"]),
          log[-300:])

    # ---- a profile bin with the voids of one box alone, and a first box without profiles ----
    odd = TMP / "odd"
    shutil.copytree(SET, odd)
    lo, hi = t3["profile_edges"][:-1], t3["profile_edges"][1:]
    k = int(np.nonzero(t3["profile_count"])[0][-1])          # the largest voids' bin: box 1002's alone
    for s in (1001, 1003):
        with h5py.File(odd / f"box-{s}/tables/z0.00_s4_profiles.h5", "a") as f:
            r = f["r_mpc"][...]
            f["r_mpc"][...] = np.where((r >= lo[k]) & (r < hi[k]), lo[k - 1] * 1.001, r)
    with h5py.File(odd / "box-1002/tables/z0.00_s4_profiles.h5", "a") as f:
        r = f["r_mpc"][...]
        r[:2] = lo[k] * 1.001
        f["r_mpc"][...] = r
    with h5py.File(odd / "box-1001/tables/z1.00_s4_profiles.h5", "a") as f:
        for name in [d for d in f if f[d].shape[:1] == f["r_mpc"].shape]:
            v = f[name][:0]
            del f[name]
            if name not in ("profile_v_r", "profile_single"):
                f[name] = v
    rc, log = box_set("--combine", base=(), folder=odd)
    if rc == 0:
        o, o1 = h5(odd / "combined/z0.00_s4.h5")[0], h5(odd / "combined/z1.00_s4.h5")[0]
        check("a bin with one box's voids: a mean, and no error rather than 0", o["profile_count"][k] >= 2
              and np.isfinite(o["density"][k]).any() and np.isnan(o["density_err"][k]).all()
              and np.isfinite(o["density_err"][k - 1]).any(), str(o["density_err"][k]))
        check("a first box without a profiled void does not hide the others' velocities", "v_r" in o1 and "single" in o1
              and np.isfinite(o1["v_r_err"]).any(), str(sorted(o1)))
    else:
        check("--combine on the changed tables", False, log[-400:])

    # ---- the same boxes without dark energy ----
    PAIR = TMP / "a set-no-dark-energy"
    RUN = ("--min-free-gb", "0.1", "--monofonic", str(MOCK), "--ps-dtfe", str(PS))
    NODE = ("--pair", str(SET), "--no-dark-energy", *RUN)
    rc, log = box_set("--plan", folder=PAIR, base=NODE)
    check("--pair --plan: the universe, the partner and the outputs that belong together, and runs nothing", rc == 0 and not PAIR.exists()
          and "3 boxes of 70 Mpc/h" in log and "universe: no dark energy; compared with a set (3 boxes done): its z = 1.00 with z = 1.09 here (the same growth), "
          "its z = 0.00 with z = 0.28 here (the same growth)" in log, log[-700:])
    for args, why, word in ((("--pair", str(SET)), "a pair in the same universe", "has the same universe"),
                            (("--pair", str(TMP / "nowhere"), "--no-dark-energy"), "no set at --pair", "no box set in"),
                            (("--pair", str(SET), "--no-dark-energy", "--grid", "64"), "another grid than the partner's", "differ in more than their universe: a set has grid 96, not 64"),
                            (("--pair", str(SET), "--no-dark-energy", "--redshifts", "0.5"), "outputs that match none of the partner's", "no output of this set"),
                            (("--pair", str(SET), "--no-dark-energy", "--match", "age"), "--match age", "--match takes"),
                            (("--pair", str(SET), "--no-dark-energy", "--w0", "-0.9"), "no dark energy and w0", "goes without"),
                            (("--pair", str(SET), "--no-dark-energy", "--pm-factor", "3"), "forces from another mesh than the partner's", "the forces of a set are from a 96^3 mesh, not 144^3"),
                            (("--pair", str(SET), "--no-dark-energy", "--multistream", "8"), "streams counted from other particles", "a set has multistream_mpc 6.459, not 8"),
                            (("--pair", str(SET), "--no-dark-energy", "--multistream", "1"), "streams counted from more particles than there are", "--multistream takes a length in Mpc from the particles' distance (2.15)"),
                            (("--pair", str(SET), "--w0", "-0.2"), "a universe that lamina twin refuses, in its words", "--w0 takes"),
                            (("--pair", str(SET), "--sigma-8", "0.4"), "a growth that is never reached", "is never reached")):
        rc, log = box_set(*args, folder=TMP / "bad", base=RUN)
        check(f"refused: {why}", rc != 0 and word in log and not (TMP / "bad").exists(), log[-300:])
    rc, log = box_set("--pair", str(SET), "--no-dark-energy", "--match", "both", "--plan", folder=TMP / "bad", base=RUN)
    check("--match both: the outputs of equal redshift too", rc == 0 and log.count("(the same growth)") == 2 and "its z = 0.00 with z = 0.00 here (the same redshift)" in log, log[-500:])
    rc, log = box_set("--pair", str(SET), "--w0", "-0.999", "--match", "both", "--plan", folder=TMP / "bad", base=RUN)
    check("  one output for a growth and a redshift that would share a table", rc == 0 and log.count("(the same redshift)") == 2 and "(the same growth)" not in log, log[-500:])
    before = {p: p.stat().st_mtime_ns for p in SET.rglob("*") if p.is_file()}
    rc, log = box_set("--keep", "tables", folder=PAIR, base=NODE)
    check("the pairs run through, and leave the partner as it was", rc == 0 and "3 pairs: multi-stream volume " in log
          and before == {p: p.stat().st_mtime_ns for p in SET.rglob("*") if p.is_file()}, log[-900:])
    names = [f"z{a}_with_z{b}_s4.h5" for a, b in (("0.28", "0.00"), ("1.09", "1.00"))]
    if rc == 0:
        js, tw = json.loads((PAIR / "set.json").read_text()), json.loads((PAIR / "box-1002/twin.json").read_text())
        check("the partner's boxes, in a universe of its own", js["seeds"] == [1001, 1002, 1003] and js["pair"] == "../a set" and js["particles"] == 48
              and js["cosmology"]["Omega_L"] == 0 and tw["cosmology"]["Omega_L"] == 0 and tw["seed"] == 1002 and tw["pm_mesh"] == 96, str(js) + str(tw["cosmology"]))
        # without dark energy the growth is the scale factor itself; with it 2.5 Om E int da / (a E)^3
        a = np.linspace(1e-6, 1, 200001)
        e = np.sqrt(0.3089 / a ** 3 + 0.6911)
        grown = 2.5 * 0.3089 * e * np.concatenate([[0], np.cumsum((lambda f: (f[1:] + f[:-1]) / 2)((a * e) ** -3.0) * np.diff(a))])
        want = [1 / np.interp(1 / (1 + z), a, grown) - 1 for z in (1, 0)]
        check("its outputs are where its matter has grown as far", np.allclose(js["redshifts"], want, atol=2e-5), str(js["redshifts"]) + str(want))
        check("a table for each two outputs", sorted(p.name for p in (PAIR / "pairs").iterdir()) == names)

        def of_box(folder, z, seed):
            """The compared numbers of one box, its voids by size, (sum, voids) of the multi-stream share around them and their single-stream profiles, from its own tables."""
            po, pa = h5(folder / f"box-{seed}/tables/z{z}_s4_population.h5")
            pr, ra = h5(folder / f"box-{seed}/tables/z{z}_s4_profiles.h5")
            ms, ma = h5(folder / f"box-{seed}/tables/z{z}_s4_multistream.h5")
            with h5py.File(folder / f"box-{seed}/tables/z{z}_s4_voids.h5") as f:
                v = {k: f["voids"][k][:] for k in ("distinct", "r_v_cells", "axis_ratios")}
            took = (v["distinct"] > 0) & np.isfinite(v["r_v_cells"]) & (v["axis_ratios"][:, 1] > 0)
            inside = 1 - pr["single_interior"][:, np.isclose(pr["interior_x"], 1)]
            return ([ms["volume_fraction"][0], np.nanmean(ms["void_inside"][:, np.isclose(ms["void_x"], 1)]), pa["n_counted"], np.median(po["r_v"]), -np.median(po["delta_counted"]),
                     np.median(v["axis_ratios"][took, 1]), 1 - ra["single_box"], np.nanmean(inside)],
                    np.histogram(po["r_v"], po["edges_mpc"])[0], (ms["profile_mean"].ravel() * ma["voids_stacked"], ma["voids_stacked"]), pr["profile_single"])

        def ratio(x, y):
            """y / x - 1 of the totals, and its jackknife error."""
            left = np.array([(y.sum() - q) / (x.sum() - p) - 1 for p, q in zip(x, y)])
            return y.sum() / x.sum() - 1, np.sqrt((len(x) - 1) / len(x) * ((left - left.mean()) ** 2).sum())

        t, at = h5(PAIR / "pairs" / names[0])
        A, B = ([of_box(f, z, s) for s in js["seeds"]] for f, z in ((SET, "0.00"), (PAIR, "0.28")))
        x, y = (np.array([b[0] for b in k]).T for k in (A, B))
        both = np.array([ratio(p, q) for p, q in zip(x, y)])
        check("the pairs' table: what is compared", at["n_pairs"] == 3 and at["match"] == "growth" and at["model"] == "no dark energy" and at["model_with"] == "dark energy"
              and abs(at["redshift"] - want[1]) < 2e-5 and at["redshift_with"] == 0 and abs(at["growth"] / at["growth_with"] - 1) < 1e-5 and abs(at["growth_with"] - 0.8159) < 1e-6, str(at))
        check("every number is the boxes' own, its change that of the totals, its error from leaving out one pair",
              np.allclose(t["boxes_with"], x) and np.allclose(t["boxes"], y) and np.allclose(t["change_boxes"], y / x - 1) and np.allclose(t["change"], both[:, 0])
              and np.allclose(t["change_err"], both[:, 1]) and np.allclose(t["change_scatter"], (y / x - 1).std(axis=1, ddof=1)), str(both) + str(t["change"]) + str(t["change_err"]))
        check("more of the volume is multi-stream without dark energy, and the voids are as large", 0.005 < t["change"][0] < 0.15 and abs(t["change"][3]) < 0.02, str(t["change"]))
        n = [np.array([b[1] for b in k]).sum(axis=0) for k in (A, B)]
        check("the voids of each size", np.array_equal(t["dn_dlnr_count_with"], n[0]) and np.array_equal(t["dn_dlnr_count"], n[1]))
        P, Q = ([np.array([b[2][i] for b in k], dtype=float) for i in (0, 1)] for k in (A, B))         # (sums and voids, a row for each box)
        multi = [k[0].sum(axis=0) / k[1].sum() for k in (P, Q)]
        ok = np.isfinite(t["multi_stream_change_err"])       # (no fold at all in the innermost shells)
        P[0][:, ~ok] = multi[0][~ok] = 1
        left = np.array([(Q[0].sum(axis=0) - Q[0][i]) / (Q[1].sum() - Q[1][i]) / ((P[0].sum(axis=0) - P[0][i]) / (P[1].sum() - P[1][i])) - 1 for i in range(3)])
        check("the multi-stream share around the voids, its change and the errors", ok.sum() > 20 and np.allclose(t["multi_stream_with"][ok], multi[0][ok])
              and np.allclose(t["multi_stream"][ok], multi[1][ok]) and np.allclose(t["multi_stream_change"][ok], (multi[1] / multi[0] - 1)[ok])
              and np.allclose(t["multi_stream_change_err"][ok], np.sqrt(2 / 3 * ((left - left.mean(axis=0)) ** 2).sum(axis=0))[ok])
              and abs(at["multi_stream_spacing_mpc"] / js["multistream_mpc"] - 1) < 1e-3, str(t["multi_stream_change"]))
        cells = [np.nanmean(np.concatenate([b[3] for b in k]), axis=0) for k in (A, B)]
        check("the stacks over all voids", np.allclose(t["single_with"][-1], cells[0]) and np.allclose(t["single"][-1], cells[1])
              and np.allclose(t["single_difference"][-1], cells[1] - cells[0]), str(t["single_difference"][-1]))
        # going on, the partner somewhere else, and its --combine
        rc, log = box_set("--boxes", "3", folder=PAIR, base=("--ps-dtfe", str(PS)))
        check("the settings are kept: the same set again runs nothing", rc == 0 and "0 to do" in log and "the density on" not in log and "3 pairs: " in log, log[-400:])
        rc, log = box_set("--boxes", "3", "--match", "both", folder=PAIR, base=("--ps-dtfe", str(PS)))
        check("  --match with outputs that it does not have is refused", rc != 0 and "has no output at z = 1 for --match both" in log, log[-300:])
        # through a link in another folder, where "../a set" is not there
        (TMP / "elsewhere/deep").mkdir(parents=True)
        (TMP / "elsewhere/deep/link").symlink_to(PAIR)
        rc, log = box_set("--combine", folder=TMP / "elsewhere/deep/link", base=())
        check("  and the partner is found through a link to the set", rc == 0 and log.count("against a set at z = ") == 2, log[-400:])
        SET.rename(TMP / "moved")
        rc, log = box_set("--combine", folder=PAIR, base=())
        check("a partner that is not there: said, and the comparison stays", rc == 0 and "not compared with" in log and sorted(p.name for p in (PAIR / "pairs").iterdir()) == names, log[-400:])
        rc, log = box_set("--boxes", "3", "--pair", str(TMP / "moved"), folder=PAIR, base=("--ps-dtfe", str(PS)))
        check("  --pair with its new place", rc == 0 and "against moved at z = 0.00" in log and json.loads((PAIR / "set.json").read_text())["pair"] == "../moved", log[-400:])
        (TMP / "moved").rename(SET)
        # a partner from before the streams were counted
        old = TMP / "old"
        shutil.copytree(SET, old)
        for f in old.glob("box-*/tables/*_multistream.h5"):
            f.unlink()
        (old / "set.json").write_text(json.dumps({k: v for k, v in json.loads((old / "set.json").read_text()).items() if k != "multistream_mpc"}))
        shutil.copytree(PAIR, TMP / "old pair")
        rc, log = box_set("--combine", "--pair", str(old), folder=TMP / "old pair", base=())
        o = h5(TMP / "old pair/pairs" / names[0])[0] if rc == 0 else {}
        check("a partner without a count of its streams: the cells that a fold reaches, and all the rest", rc == 0 and "3 pairs: cells that a fold reaches " in log
              and np.isnan(o["change"][:2]).all() and np.allclose(o["change"][2:], t["change"][2:]) and "multi_stream" not in o, log[-400:])
        # a partner whose settings changed since: this set goes on, only the comparison waits
        kept = json.loads((old / "set.json").read_text())
        box_set("--boxes", "3", "--pair", str(old), folder=TMP / "old pair", base=("--ps-dtfe", str(PS)))
        for change, why in (({"pm_steps": 20}, "the two sets differ in more than their universe: old has pm_steps 20, not 12"), ({"grid": None}, "the settings of the set in ")):
            (old / "set.json").write_text(json.dumps({k: v for k, v in {**kept, **change}.items() if v is not None}))
            rc, log = box_set("--boxes", "3", folder=TMP / "old pair", base=("--ps-dtfe", str(PS)))
            check(f"a partner that changed later ({next(iter(change))}): said, and the set goes on", rc == 0 and "not compared with old: " + why in log and "3 pairs" not in log, log[-400:])
            rc, log = box_set("--boxes", "3", "--pair", str(old), folder=TMP / "old pair", base=("--ps-dtfe", str(PS)))
            check("  refused when it is given with --pair", rc != 0 and why in log, log[-400:])
        (old / "set.json").write_text(json.dumps(kept))
        rc, log = box_set("--plan", folder=TMP / "bad", base=("--pair", str(old), *NODE[2:]))
        check("  the plan says so, and what adds it", rc == 0 and "multi-stream volume: not counted in old, " in log and "--boxes 3 --multistream 6.459" in log, log[-600:])
    else:
        check("the pairs' tables", False, log[-400:])

    # ---- the figures ----
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_box_set.py"), "--set", str(PAIR), "--out", str(TMP / "fig-pair")],
                       capture_output=True, text=True, env={**os.environ, "LAMINA_BIN": str(LAMINA)})
    png = {f.stem for f in (TMP / "fig-pair").glob("*.png")}
    check("plot_box_set.py: what changes between the two sets, as PNG and PDF", p.returncode == 0 and png == {f.stem for f in (TMP / "fig-pair").glob("*.pdf")}
          and {"box_set_z0.28_with_z0.00_s4_" + k for k in ("what_changes", "each_pair", "multistream_by_distance", "change_by_distance")} <= png,
          str(sorted(png)) + p.stderr[-500:])
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_box_set.py"), "--set", str(SET), "--out", str(TMP / "fig")],
                       capture_output=True, text=True, env={**os.environ, "LAMINA_BIN": str(LAMINA)})
    png = {f.stem for f in (TMP / "fig").glob("*.png")}
    check("plot_box_set.py: the figures of both redshifts, each as PNG and PDF", p.returncode == 0 and len(png) >= 6
          and png == {f.stem for f in (TMP / "fig").glob("*.pdf")} and any("z0.00" in f for f in png) and any("z1.00" in f for f in png),
          str(sorted(png)) + p.stderr[-500:])

# ---- one mesh for the set, and folders that are not the set's (small boxes) ----
S2 = TMP / "small"
SMALL = ("--box", "70", "--particles", "32", "--redshifts", "0", "--smooth-mpc", "5", "--grid", "64", "--pm-steps", "6",
         "--min-free-gb", "0.1", "--monofonic", str(MOCK), "--ps-dtfe", str(PS))
rc, log = box_set("--boxes", "1", "--keep", "all", folder=S2, base=SMALL)
if rc == 0:                     # as if the first box had been made on a machine with less memory, on a 2x mesh
    js = json.loads((S2 / "box-1001/twin.json").read_text())
    check("lamina twin's own choice of mesh in the first box: 3x", js["pm_mesh"] == 96, str(js["pm_mesh"]))
    (S2 / "box-1001/twin.json").write_text(json.dumps({**js, "pm_mesh": 64}))
rc2, log2 = box_set("--boxes", "2", folder=S2, base=SMALL)
mesh = json.loads((S2 / "box-1002/twin.json").read_text()).get("pm_mesh") if rc == rc2 == 0 else 0
check("the next box runs on the first one's mesh, whatever would fit", rc == rc2 == 0 and mesh == 64, str(mesh) + log[-300:] + log2[-500:])
check("--keep all is remembered: the initial conditions and grids of both boxes are there",
      len(list(S2.glob("box-*/ics/ics.hdf5"))) == 2 and len(list(S2.glob("box-*/snapdir_099/ps_output.a_den"))) == 2)
state = {p: p.stat().st_mtime_ns for p in S2.glob("box-*/**/*") if p.is_file()}
own = (S2 / "set.json").read_text()
(S2 / "set.json").unlink()
rc, log = box_set("--boxes", "2", folder=S2, base=SMALL)
check("the settings lost and given again the same: the boxes are taken as they are, no file removed for want of a --keep", rc == 0
      and state == {p: p.stat().st_mtime_ns for p in S2.glob("box-*/**/*") if p.is_file()} and "removed" not in log, log[-400:])
js = json.loads((S2 / "box-1002/twin.json").read_text())
(S2 / "box-1002/twin.json").write_text(json.dumps({**js, "cosmology": {**js["cosmology"], "w0": -0.7, "wa": 0.0}}))
rc, log = box_set("--boxes", "2", folder=S2, base=SMALL)
check("refused: a twin with other dark energy in a box's folder", rc != 0 and "another universe: w0 = -0.7, not w0 = -1" in log, log[-300:])
(S2 / "box-1002/twin.json").write_text(json.dumps(js))
state = {p: p.stat().st_mtime_ns for p in S2.glob("box-*/**/*") if p.is_file()}
for text, what, args, word in (
        (None, "the set's settings lost, other ones given: the boxes there are another set's", ("--particles", "40", "--keep", "tables"), "particles 32, not 40"),
        (None, "... another grid", ("--grid", "48", "--keep", "tables"), "tables from a 64^3 grid"),
        (None, "... other redshifts", ("--redshifts", "0.5", "--keep", "tables"), "other output redshifts"),
        ('["a list"]', "a set.json that is not a set's", ("--keep", "tables"), "cannot be read"),
        (own[:60], "a damaged set.json", ("--keep", "tables"), "cannot be read")):
    (S2 / "set.json").unlink() if text is None else (S2 / "set.json").write_text(text)
    rc, log = box_set("--boxes", "2", *args, folder=S2, base=[a for o, v in zip(SMALL[::2], SMALL[1::2]) if o not in args for a in (o, v)])
    check(f"refused, and nothing touched: {what}", rc != 0 and word in log and (text is None) == (not (S2 / "set.json").exists())
          and state == {p: p.stat().st_mtime_ns for p in S2.glob("box-*/**/*") if p.is_file()}, log[-400:])
    (S2 / "set.json").write_text(own)
(S2 / "box-1003/output").mkdir(parents=True)
(S2 / "box-1003/output/snapshot_000.hdf5").write_bytes(b"mine")
rc, log = box_set("--boxes", "3", "--keep", "tables", folder=S2, base=SMALL)
check("refused: a folder of someone's own with a box's name", rc != 0 and "holds other files" in log
      and (S2 / "box-1003/output/snapshot_000.hdf5").read_bytes() == b"mine", log[-300:])

# ---- another matter density and sigma_8, without a partner ----
OTHER = TMP / "other"
for again in (False, True):
    rc, log = box_set("--boxes", "1", *(() if again else ("--omega-m", "0.25", "--sigma-8", "0.7")), folder=OTHER, base=SMALL)
    tw = json.loads((OTHER / "box-1001/twin.json").read_text()) if rc == 0 else {}
    check("--omega-m, --sigma-8: " + ("kept for the next call" if again else "the boxes are lamina twin's in that universe"), rc == 0 and "universe: Omega_m = 0.25, sigma_8 = 0.7" in log
          and tw["cosmology"]["Omega_m"] == 0.25 and tw["cosmology"]["sigma_8"] == 0.7 and tw["zstart"] != 127, log[-500:])

rc, log = box_set("--pair", str(OTHER), "--no-dark-energy", "--plan", folder=TMP / "bad", base=SMALL[-6:])
check("  a partner in that universe: only what is given differs", rc == 0 and "universe: Omega_m = 0.25, sigma_8 = 0.7, no dark energy" in log, log[-500:])
for args, word in ((("--omega-m", "0.25"), "0 to do"), (("--omega-m", "0.26"), "other settings")):
    rc, log = box_set("--boxes", "1", *args, folder=OTHER, base=SMALL)
    check(f"  one of its options given again, {args[1]}: {word}", (rc == 0) == (word == "0 to do") and word in log, log[-300:])

# ---- a set from before the streams were counted: the count is added, all else stays ----
js = json.loads((OTHER / "set.json").read_text())
(OTHER / "set.json").write_text(json.dumps({k: v for k, v in js.items() if k != "multistream_mpc"}))
streams = OTHER / "box-1001/tables/z0.00_s5_multistream.h5"
first = h5(streams)[0]["volume_fraction"]
streams.unlink()
state = {p: p.stat().st_mtime_ns for p in OTHER.glob("box-*/tables/*") if p.is_file()}
rc, log = box_set("--boxes", "1", folder=OTHER, base=SMALL)
check("a set without a count of its streams stays so", rc == 0 and "0 to do" in log and not streams.exists() and "multistream_mpc" not in json.loads((OTHER / "set.json").read_text()), log[-400:])
rc, log = box_set("--boxes", "1", "--multistream", "1", folder=OTHER, base=SMALL)
check("refused: --multistream finer than the particles, before the box is made again", rc != 0 and "--multistream takes" in log and "pm: step" not in log
      and "multistream_mpc" not in json.loads((OTHER / "set.json").read_text()), log[-400:])
rc, log = box_set("--boxes", "1", "--multistream", str(js["multistream_mpc"]), folder=OTHER, base=SMALL)
check("--multistream adds it: the box is made once more, its other tables are left alone", rc == 0 and streams.exists() and np.array_equal(h5(streams)[0]["volume_fraction"], first)
      and state.items() <= {p: p.stat().st_mtime_ns for p in OTHER.glob("box-*/tables/*")}.items() and json.loads((OTHER / "set.json").read_text())["multistream_mpc"] == js["multistream_mpc"], log[-600:])
rc, log = box_set("--boxes", "1", "--multistream", "0", folder=OTHER, base=SMALL)
check("  and is one of the set's settings from then on", rc != 0 and "other settings" in log and "multistream" in log, log[-400:])
rc, log = box_set("--boxes", "1", "--multistream", "50", folder=TMP / "bad", base=SMALL)
check("refused: --multistream too large for the box", rc != 0 and "--multistream takes" in log and not (TMP / "bad").exists(), log[-300:])
rc, log = box_set("--boxes", "1", "--box", "-3", folder=TMP / "bad", base=[a for o, v in zip(SMALL[::2], SMALL[1::2]) if o != "--box" for a in (o, v)])
check("  a box without a size is named as such", rc != 0 and "--box takes a size" in log, log[-300:])
(S2 / "box-1001/tables/z0.00_s5_multistream.h5").unlink()
state = {p: p.stat().st_mtime_ns for p in S2.glob("box-*/**/*") if p.is_file() and p.suffix != ".log"}
rc, log = box_set("--boxes", "2", folder=S2, base=SMALL)
check("a box that kept its files: only the count is made", rc == 0 and (S2 / "box-1001/tables/z0.00_s5_multistream.h5").exists() and "pm: step" not in log
      and state.items() <= {p: p.stat().st_mtime_ns for p in S2.glob("box-*/**/*")}.items(), log[-500:])

# ---- the set in another folder, and boxes that lack one thing ----
MOVED = TMP / "small moved"
S2.rename(MOVED)
one = MOVED / "box-1001"
want = {n: h5(one / f"tables/z0.00_s5_{n}.h5")[0] for n in ("multistream", "population")}
for gone, why in ((["tables/z0.00_s5_multistream.h5"], "the count, in a set that moved with its grids"),
                  (["tables/z0.00_s5_multistream.h5", "ics/complete"], "the count, with initial conditions that were stopped half way"),
                  (["tables/z0.00_s5_voids.h5"], "the copy of the catalogue, its first place gone")):
    if "ics/complete" in gone:
        (one / "ics/ics.hdf5").write_bytes(b"half")
    for f in gone:
        (one / f).unlink()
    if "voids" in gone[0]:
        for f in one.glob("snapdir_099/*voids*.h5"):
            f.unlink()
    rc, log = box_set("--boxes", "2", folder=MOVED, base=SMALL)
    now = {n: h5(one / f"tables/z0.00_s5_{n}.h5")[0] for n in want}
    check("made again, and the same: " + why, rc == 0 and all((one / f).exists() for f in gone) and np.array_equal(now["multistream"]["volume_fraction"], want["multistream"]["volume_fraction"])
          and np.array_equal(now["population"]["r_v"], want["population"]["r_v"]), log[-600:])

sys.exit(summary())
