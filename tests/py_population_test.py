#!/usr/bin/env python3
"""Tests for plot_void_population.py on the tables of 'lamina population' (whose numbers py_lamina_population_test.py checks): the
size function's figures and the arrays kept with them, its own smoothing (--size-smooth), the raw radius (delta08raw), the comparison at
fixed radius; the tags of the files, and which void scripts analyze.py runs.
Usage:  python3 tests/py_population_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import io
import os
import shutil
import subprocess
import sys
import tempfile
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, data_root, setup, summary
from _linear_theory import Linear
from _synthetic import fixed_r_table, snapshot

TMP = Path(setup("population_figs_"))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")    # the box these synthetic tests stand for; a data-tier run sets its own
THREE = ("cumulative", "differential", "against_theory")
REDSHIFTS = {50: 1.0, 99: 0.0}


def statistics(size_rv, **kw):
    """stats_of 'lamina population' of a simulation SYN of two snapshots, 64^3 cells of 1 Mpc of a lognormal field, at 1.5 cells."""
    import plot_void_population as pop
    from dtfelib import cli
    from scipy import ndimage
    if not Path(os.environ.get("LAMINA_BIN") or REPO / "lamina").is_file():
        raise Skip("lamina is not built (make lamina)")
    data, old = TMP / "data", cli._data_root_override
    for s, z in REDSHIFTS.items():
        if not (data / "SYN" / f"snapdir_{s:03d}").is_dir():
            g = ndimage.gaussian_filter(np.random.default_rng(s).standard_normal((64, 64, 64)), 2.0, mode="wrap")
            rho = np.exp(1.2 * g / g.std())
            snapshot(data / "SYN" / f"snapdir_{s:03d}", z, 64.0, density=rho / rho.mean())
    try:
        cli.use_data_root(data)
        with pop.smoothing_cells(mpc=1.5):
            return {s: pop.stats_of(pop.population_table("SYN", s, "ps", None, TMP, Namespace(size_rv=size_rv, keep_overlaps=False), tag=size_rv))
                    for s in REDSHIFTS}
    finally:
        cli.use_data_root(old)


def size_figure(stats, size_rv, stem):
    """size_function_figure's arrays and what it says."""
    import plot_void_population as pop
    (TMP / "sf").mkdir(exist_ok=True)
    with redirect_stdout(io.StringIO()) as said:
        sf = pop.size_function_figure(stats, [50, 99], REDSHIFTS, {s: 64.0 for s in stats}, Namespace(size_rv=size_rv, sim="SYN"), ["ps"], TMP / "sf" / f"{stem}.png")
    assert {f.name for f in (TMP / "sf").glob(f"{stem}_[cda]*")} == {f"{stem}_{k}.{e}" for k in THREE for e in ("png", "pdf")}, list((TMP / "sf").iterdir())
    return sf, said.getvalue()


def t_size_function_figure():
    stats = statistics("crossing")
    sf, said = size_figure(stats, "delta08", "population_size_function")
    assert "no delta08 radius in these catalogues" in said, said[:300]
    assert sf["size_function_rv"] == "crossing" and sf["size_function_model"] == "vdn"
    for s, z in REDSHIFTS.items():
        t = stats[s]["table"]
        assert np.array_equal(sf[f"size_function_{s}_n_cum"], t["sf_n_cum"]) and sf[f"size_function_{s}_ratio_at_median"] == t["@sf_ratio_at_median"] > 0
        assert np.allclose(sf[f"size_function_{s}_theory_dn_dlnr"], Linear().dn_dlnr(sf["size_function_theory_r_mpc"], z), rtol=1e-7, atol=0)
    np.savez_compressed(TMP / "sf.npz", **sf)                               # every value is npz-able


def t_raw_figure():
    import plot_void_population as pop
    stats = statistics("delta08raw")
    sf, said = size_figure(stats, "delta08raw", "population_size_function_delta08raw")
    assert sf["size_function_rv"] == "delta08raw", sf["size_function_rv"]
    for s, st in stats.items():
        assert sf[f"size_function_{s}_n_capped"] == st["n_sf_capped"] and sf[f"size_function_{s}_n_never_below"] == st["n_sf_never_below"]
        assert 0 < st["frac_sf_defined"] < 1 and f"{st['frac_sf_defined']:.0%}" in said, (st["frac_sf_defined"], said[-400:])
    assert "raw density" in said and pop.SIZE_FUNCTION_CAVEAT["delta08raw"] in said, said[-400:]          # why it is not a test


def t_size_smooth():
    """smoothing_cells sets the smoothing of the size function's catalogue, with the production footprint, and puts the process's
    back even on an exception; files of another one than the default carry it."""
    from dtfelib import config, settings
    import plot_void_population as pop
    now = lambda: (config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE, config.SMOOTHING_SIGMA_MPC, settings._param_hash())         # noqa: E731
    saved = now()
    try:
        with pop.smoothing_cells(5.0):
            assert now()[:2] == (5.0, int(config.PRODUCTION_SMOOTHING[1])) and "_s5_" in settings._param_hash() != saved[3], now()
            raise KeyError("inside")
    except KeyError:
        pass
    assert now() == saved, (now(), saved)
    assert [pop.size_smooth_tag(c) for c in (pop.SIZE_SMOOTH_CELLS, 3, 0)] == ["", "_ss3", "_ss0"]
    assert pop.size_smooth_active(5.0) == (float(config.SMOOTHING_SIGMA_CELLS) != 5.0)
    assert not pop.size_smooth_active(0) and not pop.size_smooth_active(config.SMOOTHING_SIGMA_CELLS)


def t_help():
    said = subprocess.run([sys.executable, str(REPO / "python" / "plot" / "plot_void_population.py"), "--help"], capture_output=True, text=True,
                          timeout=120, check=True).stdout
    for option in ("--size-smooth", "delta08raw", "--size-fixed-r", "--fixed-r-smooth-mpc", "--fixed-r-recentre", "--fixed-r-distinct"):
        assert option in said, (option, said[-600:])


def compared(sigmas, samples, box, z=0.0, snap=99, r_range=None):
    """fixed_r_statistics of samples made by hand, per smoothing length the voids' (radii, centres)."""
    import plot_void_population as pop
    work = Path(tempfile.mkdtemp(prefix="fixed_", dir=TMP))
    entries = [{"label": f"s{k}", "sigma_mpc": sigma, "tables": {snap: work / f"{k}.h5"}} for k, (sigma, _) in enumerate(zip(sigmas, samples))]
    for e, (r, at) in zip(entries, samples):
        fixed_r_table(e["tables"][snap], e["sigma_mpc"], box, z, r, at)
    return pop.fixed_r_statistics(entries, {snap: z}, [snap], work, r_range)[snap]


def t_fixed_r_names():
    """The smoothings: the default ones, some in Mpc, a length asked for twice; their tags."""
    from dtfelib import config
    import plot_void_population as pop
    default = pop.fixed_r_smoothings()
    assert [(k, v) for k, v, _ in default] == [("cells", 10.0), ("cells", 5.0), ("cells", 3.0)], default
    with redirect_stdout(io.StringIO()) as said:
        one = pop.fixed_r_smoothings([10.0], [10.0 * config.CELL_SIZE * 1.0002])
    assert len(one) == 1 and "counted once" in said.getvalue(), one
    assert pop.fixed_r_tag(default) == "" and pop.fixed_r_tag(pop.fixed_r_smoothings([3.0], [2.1625])) == "_c3_m2.1625"
    assert pop.fixed_r_tag(default, (6.5, 12.0)) == "_R6.5-12"


def t_fixed_r():
    """What is said of each comparison, for voids drawn from the Vdn function: all three smoothings hold them, 40 per cent of
    them, or one of the three does; the figures of a redshift with a common range and of one without."""
    import plot_void_population as pop
    rng, box, sigmas = np.random.default_rng(7), 400.0, (2.0, 1.0, 0.6)
    r, at = Linear().draw(rng, box, 3.0, 40.0)

    def of(*shares, r=r, at=at, box=box, **kw):
        kept = [rng.uniform(size=r.size) < share for share in shares]
        return compared(sigmas, [(r[k], at[k]) for k in kept], box, **kw)
    good, few, none = of(1, 1, 1), of(1, 1, 1, r_range=(39.0, 40.0)), compared((2.0,), [([1.0, 2.0], np.zeros((2, 3)))], box, 2.0, 33)
    for st, parts in ((good, ("no significant difference", "CONSISTENT with Vdn")), (few, ("too few voids",)), (none, ("no common complete range",)),
                      (of(.4, .4, .4), ("no significant difference", "NOT consistent")), (of(1, 1, .4), ("smoothings disagree", "NOT consistent"))):
        said = pop.fixed_r_verdict(st)
        assert all(p in said for p in parts) and ("NOT" in said) == ("NOT consistent" in parts), said
    # a tenth missing among a few hundred voids shows in the paired test alone
    r, at = Linear().draw(np.random.default_rng(11), 200.0, 3.0, 40.0)
    small = of(1, .9, r=r, at=at, box=200.0)
    assert small["chi2"] <= small["chi2_95"] < small["paired_chi2"] and "smoothings disagree (paired" in pop.fixed_r_verdict(small), pop.fixed_r_verdict(small)
    out = TMP / "fixed_figures"
    out.mkdir()
    with redirect_stdout(io.StringIO()):
        arrays = pop.fixed_r_figure({99: good, 33: none}, [99, 33], "SYN", ["ps"], out / "fixedR.png")
    assert {f.name for f in out.glob("*.png")} == {f"fixedR_z0.00_{k}.png" for k in THREE}, list(out.iterdir())
    assert ["Vdn" in v for v in arrays["fixed_r_verdicts"]] == [True, False] and arrays["fixed_r_99_consistent"]
    assert arrays["fixed_r_99_2_ratio"] == good["per"][2]["ratio"] and "fixed_r_33_edges_mpc" not in arrays


def t_fixed_r_gate():
    """The ellipsoid gate cuts the large voids differently at each smoothing: there is nothing to compare."""
    from dtfelib import config
    import plot_void_population as pop
    saved, config.VOID_GATE = config.VOID_GATE, "ellipsoid"
    try:
        pop.fixed_r_main(Namespace(sim="SYN"), {})
        raise AssertionError("fixed_r_main ran under the ellipsoid gate")
    except SystemExit as e:
        assert "LAMINA_VOID_GATE=none" in str(e), e
    finally:
        config.VOID_GATE = saved


def t_output_tag():
    """The tag names figures and arrays: nothing for PS-DTFE's own grids, else the estimators, or the prefix of a set of another name,
    each once and in order, and whether overlapping voids stay."""
    from dtfelib.names import output_tag
    own, ps, dtfe = ("ps", "ps_output."), ("ps", "ps_mw."), ("dtfe", "output.")
    for used, tag in (((own,), ""), ((dtfe,), "_dtfe"), ((ps,), "_ps_mw"), ((own, dtfe), "_dtfe+ps"), ((dtfe, own, dtfe), "_dtfe+ps"),
                      ((ps, dtfe, ps), "_dtfe+ps_mw"), ((("dtfe", "dtfe_hr."),), "_dtfe_hr"), ((("ps", "output."),), "_output"), ((("dtfe", "ps_output."),), "_ps_output")):
        assert output_tag(used) == tag and output_tag(used, True) == tag + "_overlaps", (used, output_tag(used))


# ---------------------------------------------------------------- analyze.py
def t_analyze_void_scripts():
    """analyze.py registers the void scripts in VOID_SCRIPTS (PLOT_SCRIPTS, the launcher's checklist, unchanged) and
    run_scripts skips a script that is not on disk with a note instead of failing."""
    import analyze
    for name in ("plot_void_population.py", "plot_void_profile_evolution.py", "plot_void_environment.py",
                 "plot_void_fate.py"):
        assert name in analyze.VOID_SCRIPTS, name
    assert not set(analyze.VOID_SCRIPTS) & set(analyze.PLOT_SCRIPTS)
    root = Path(tempfile.mkdtemp(prefix="analyze_voids_"))
    try:
        (root / "plot").mkdir()
        (root / "plot" / "ok.py").write_text("import sys; sys.exit(0)\n")
        results = {}
        buf = io.StringIO()
        with redirect_stdout(buf):
            skipped = analyze.run_scripts(["ok.py", "plot_not_written_yet.py"], root, results)
        assert skipped == ["plot_not_written_yet.py"] and list(results) == ["ok.py"] and results["ok.py"][0] == 0
        assert "not in python/plot (yet): skipped" in buf.getvalue()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_analyze_gate_refusal():
    """'analyze.py plot' under LAMINA_VOID_GATE=ellipsoid at the production smoothing is refused for the GATE, by name
    (smoothing_tag() carries 'gateellipsoid'; LAMINA_SMOOTH_MPC, which is not set, is not blamed)."""
    env = {k: v for k, v in os.environ.items() if k != "LAMINA_SMOOTH_MPC"}
    env.update(LAMINA_SIM="TNG50-3-Dark", LAMINA_VOID_GATE="ellipsoid", LAMINA_ANALYSIS_CACHE=tempfile.mkdtemp(prefix="analyze_gate_cache_"))
    try:
        pr = subprocess.run([sys.executable, str(REPO / "python" / "analyze.py"), "plot"], env=env,
                            capture_output=True, text=True, timeout=120)
    finally:
        shutil.rmtree(env["LAMINA_ANALYSIS_CACHE"], ignore_errors=True)
    assert pr.returncode != 0, (pr.returncode, pr.stdout[-400:])
    assert "refused: LAMINA_VOID_GATE='ellipsoid'" in pr.stderr and "LAMINA_SMOOTH_MPC" not in pr.stderr, pr.stderr[-400:]


# ---------------------------------------------------------------- data-backed
def t_tng100_size_function():
    """TNG100-3-Dark's z = 0 (snapshot 99) table from lamina population (the catalogue beside the grids, built if
    missing): the size function's sample is the distinct voids, and measured / Vdn at its median R_v is finite and
    positive."""
    from dtfelib import cli
    sim = "TNG100-3-Dark"
    if not (cli.sim_dir(sim, data_root()) / "snapdir_099").is_dir():
        raise Skip(f"no {sim} snapdir_099 under {data_root()}")
    if os.environ.get("LAMINA_SIM") != sim:
        raise Skip("the TNG100 frame needs LAMINA_SIM=TNG100-3-Dark (run the data tier with it set)")
    import plot_void_population as pop
    work = Path(tempfile.mkdtemp(prefix="pop_tng100_"))
    try:
        st = pop.stats_of(pop.population_table(sim, 99, "ps", None, work, Namespace(size_rv="delta08",
                                                                                   keep_overlaps=False)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    rv, t = st["_r_v_sf"], st["table"]
    assert rv.size >= 10, rv.size                  # delta08 at z = 0: 25 distinct voids
    ratio, err, cnt = t["@sf_ratio_at_median"], t["@sf_ratio_at_median_err"], t["@sf_ratio_count"]
    assert np.isfinite(ratio) and ratio > 0 and cnt > 0, (ratio, cnt)
    print(f"        TNG100 z=0: {rv.size} distinct voids ({st['rv_sf_definition']}), median R_v "
          f"{np.median(rv):.3g} Mpc, measured/Vdn {ratio:.3f} +- {err:.3f}")


def t_tng100_size_smooth():
    """The --size-smooth tables of TNG100-3-Dark at z = 0 and 1 (snapshots 99, 50; 5 cells, from lamina
    population): the delta08 radius exists for more of the distinct voids than at the production cell count, and
    measured / Vdn at its median is finite."""
    from dtfelib import cli
    sim = "TNG100-3-Dark"
    if not (cli.sim_dir(sim, data_root()) / "snapdir_099").is_dir():
        raise Skip(f"no {sim} snapdir_099 under {data_root()}")
    if os.environ.get("LAMINA_SIM") != sim:
        raise Skip("the TNG100 frame needs LAMINA_SIM=TNG100-3-Dark (run the data tier with it set)")
    import plot_void_population as pop
    work = Path(tempfile.mkdtemp(prefix="pop_tng100_ss_"))
    try:
        for snap, z in ((99, 0.0), (50, 1.0)):
            with pop.smoothing_cells(pop.SIZE_SMOOTH_CELLS):
                st = pop.stats_of(pop.population_table(sim, snap, "ps", None, work,
                                                       Namespace(size_rv="delta08", keep_overlaps=False)))
            rv, t = st["_r_v_sf"], st["table"]
            assert st["rv_sf_definition"] == "delta08" and rv.size >= 10, (st["rv_sf_definition"], rv.size)
            if snap == 99:
                assert st["frac_sf_defined"] > 0.312, st["frac_sf_defined"]
            ratio, err, cnt = t["@sf_ratio_at_median"], t["@sf_ratio_at_median_err"], t["@sf_ratio_count"]
            assert np.isfinite(ratio) and ratio > 0 and cnt > 0, (ratio, cnt)
            print(f"        TNG100 z={z:g} at {pop.SIZE_SMOOTH_CELLS:g} cells: delta08 defined for "
                  f"{st['frac_sf_defined']:.1%} of {st['n_counted']} distinct, {rv.size} in the sample, median "
                  f"{np.median(rv):.3g} Mpc, measured/Vdn {ratio:.3f} +- {err:.3f}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def t_tng100_raw():
    """TNG100-3-Dark z = 0 (LAMINA_DATA_ROOT), lamina population with --size-rv delta08raw: the raw radius is defined
    for >= 90% of the distinct voids (the smoothed delta08: 30%) and its median is 1.5-3 sigma (the smoothed
    delta08's 0.72 sigma follows the smoothing)."""
    from dtfelib import config
    if config.SIMULATION != "TNG100-3-Dark":
        raise Skip("needs LAMINA_SIM=TNG100-3-Dark")
    from dtfelib import cli
    if not (cli.sim_dir("TNG100-3-Dark", data_root()) / "snapdir_099").is_dir():
        raise Skip("no TNG100-3-Dark z = 0 grids")
    import plot_void_population as pop
    work = Path(tempfile.mkdtemp(prefix="sf_tng100_raw_"))
    try:
        st = pop.stats_of(pop.population_table("TNG100-3-Dark", 99, "ps", None, work,
                                               Namespace(size_rv="delta08raw", keep_overlaps=False)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    med = float(np.median(st["_r_v_sf"]))
    assert st["frac_sf_defined"] >= 0.9, st["frac_sf_defined"]
    assert 1.5 < med / st["sigma_mpc"] < 3.0, (med, st["sigma_mpc"])


for name, fn in (("size function: three figures, arrays that are the table's and the model's, a radius that the catalogues lack is said", t_size_function_figure),
                 ("size function with the raw radius: what is defined, never below and capped, and why it is no test", t_raw_figure),
                 ("--size-smooth: its smoothing ends with it, the files' tags", t_size_smooth),
                 ("--help names the size function's options", t_help),
                 ("fixed radius: the smoothings and their tags", t_fixed_r_names),
                 ("fixed radius: the verdicts, the figures where there is a common range", t_fixed_r),
                 ("fixed radius: refused under the ellipsoid gate", t_fixed_r_gate),
                 ("the files' tag for estimators, prefixes and overlaps", t_output_tag),
                 ("analyze.py: the void scripts are registered, a missing script is skipped with a note", t_analyze_void_scripts),
                 ("analyze.py: LAMINA_VOID_GATE=ellipsoid refuses 'plot' for the gate, not the smoothing", t_analyze_gate_refusal),
                 ("TNG100-3-Dark z=0: size-function sample and measured/Vdn at the median R_v", t_tng100_size_function),
                 ("TNG100-3-Dark z=0, 1: the --size-smooth catalogue's delta08 fraction and measured/Vdn", t_tng100_size_smooth),
                 ("TNG100-3-Dark z=0: the raw radius is defined and not the smoothing length", t_tng100_raw)):
    check(name, fn, required=not name.startswith("TNG100"))
sys.exit(summary())
