#!/usr/bin/env python3
"""Tests for plot_void_convergence.py on the tables of 'lamina convergence' (whose numbers py_lamina_convergence_test.py checks) of
five voids made by hand: each question's figures, what is said when its data are missing, the table of the matched voids, another
grid set by --prefix.
Usage:  python3 tests/py_convergence_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import io
import os
import shutil
import subprocess
import sys
import tempfile
from argparse import Namespace
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, data_root, setup, summary
from _synthetic import offsets, snapshot

TMP = Path(setup("convergence_figs_"))
os.environ.setdefault("LAMINA_SIM", "TNG50-4-Dark")    # the box these synthetic tests stand for; a data-tier run sets its own
N, SIGMA = 96, 2.0                                     # cells of 1 Mpc; the smoothing length in Mpc
VOIDS = [(4, (24, 24, 25)), (4.5, (72, 24, 12)), (5, (72, 24, 60)), (6, (24, 72, 72)), (7, (71, 71, 23))]          # width, centre in cells


def voids(seed):
    """rho / rho_bar with 2 per cent of noise and the voids: a dip of 0.8, a ridge at 2.5 times its width s."""
    rho = 1 + 0.02 * np.random.default_rng(seed).standard_normal((N, N, N))
    for s, c in VOIDS:
        r = np.sqrt((offsets(N, c) ** 2).sum(axis=0))
        rho += 0.4 * np.exp(-(r - 2.5 * s) ** 2 / (2 * 1.5 ** 2)) - 0.8 * np.exp(-r ** 2 / (2 * s * s))
    return np.maximum(rho, 0.01)


@lru_cache(maxsize=None)
def lamina_rows(prefix=None):
    """The script's rows (a), the grid and its 2^3 block average, and (c), PS-DTFE against DTFE, for the voids at snapshot 99."""
    import plot_void_convergence as pc
    from dtfelib import config
    if not Path(os.environ.get("LAMINA_BIN") or REPO / "lamina").is_file():
        raise Skip("lamina is not built (make lamina)")
    folder = TMP / "data" / "SYN" / "snapdir_099"
    if not folder.is_dir():
        for name, seed in (("ps_output", 1), ("output", 2), ("ps_mw", 3)):
            snapshot(folder, 0.0, float(N), name, density=voids(seed), velocity=np.zeros((N, N, N, 3)))
    frame = {"BOX_SIZE": float(N), "FIELD_RESOLUTION": N, "CELL_SIZE": 1.0, "SMOOTHING_SIGMA_CELLS": SIGMA, "SMOOTHING_SIGMA_MPC": SIGMA,
             "FOOTPRINT_SIZE": config.footprint_for(SIGMA), "VOID_GATE": "ellipsoid"}        # (the noise's minima are wide)
    saved = {k: getattr(config, k) for k in frame}
    args = Namespace(sim="SYN", method="ps", prefix=prefix, data_root=TMP / "data", match_sigma=1.0, rv_range=[0.5, 50.0], points=60, n_boot=10,
                     velocity=True)
    try:
        for k, v in frame.items():
            setattr(config, k, v)
        with tempfile.TemporaryDirectory(dir=TMP) as work:
            return pc.grid_rows(99, args, [2], work, log=lambda s: None), pc.estimator_rows(99, args, work, log=lambda s: None)
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


def t_known_voids():
    """The five voids at both resolutions and by both estimators, matched one to one: the centres within half a coarse cell a side,
    the radii within 2 per cent; the stack is empty at the centre and full at the wall."""
    grid, est = lamina_rows()
    fine, coarse = grid["levels"]
    assert (fine["n_grid"], coarse["n_grid"]) == (N, N // 2) and fine["r_v"].size == coarse["r_v"].size == est["r_v_dtfe"].size == 5, (fine["r_v"], coarse["r_v"])
    at = est["pos_ps"][np.argsort(est["r_v_ps"])] - 0.5                      # (the wider the void, the larger its radius)
    assert np.abs(at - [c for _, c in VOIDS]).max() <= 1, at
    for m, s, far in ((coarse["match"], coarse["summary"], np.sqrt(3)), (est["match"], est["summary"], np.sqrt(3))):
        assert s["n_matched"] == s["n_mutual"] == 5 and s["frac_ref_unmatched"] == s["frac_test_unmatched"] == 0, s
        assert np.abs(m["ratio"] - 1).max() < 0.02 and m["dist_mpc"].max() <= far, (m["ratio"], m["dist_mpc"])
    for level in (fine, coarse):
        mean = level["stack"]["density"]["mean"].ravel()
        assert level["stack"]["profiled"] == 5 and mean[0] < 0.5 < 1 < level["stack"]["density_max"][0], mean


def t_figure_and_table():
    """draw() with all three rows (the estimator row from a synthetic 'DTFE' match), and with (b) and (c) missing:
    the figures, the not-drawn notes in the summary; the estimator table has one line per reference void."""
    import plot_void_convergence as pc
    grid, est = lamina_rows()
    out = TMP / "conv"
    out.mkdir(parents=True, exist_ok=True)
    args = Namespace(sim="SYN", match_sigma=1.0, rv_range=[2.5, 5.0], crossbox_smooth_mpc=2.1625)
    pc.draw(0.0, grid, est, [], args, SIGMA, out / "full.png")
    pc.draw(1.0, None, None, [], args, SIGMA, out / "empty.png")
    grid_figures = {f"grid_{k}" for k in ("radius", "offset", "sizes", "profile")}
    drawn = {f.stem for f in out.glob("*.png")}
    assert drawn == {f"full_{k}" for k in grid_figures | {f"estimator_{e}" for e in ("radius", "offset", "sizes", "depth")}}, drawn
    assert drawn == {f.stem for f in out.glob("*.pdf")}
    lines = pc.summary_lines(0.0, 99, grid, est, [], SIGMA)
    text = "\n".join(lines)
    assert "(b) no other simulations" in text and "(c) PS-DTFE 5 vs DTFE 5 distinct: matched 5" in text, text
    assert "(c) no snapshot with" in "\n".join(pc.summary_lines(1.0, None, None, None, [], SIGMA))
    pc.estimator_table(est, out / "estimator_voids_099.txt")
    rows = [ln for ln in (out / "estimator_voids_099.txt").read_text().splitlines() if not ln.startswith("#")]
    assert len(rows) == 5 and all(len(r.split()) == 12 for r in rows), rows[:2]


def t_crossbox_and_missing():
    """(b) reads plot_void_crossbox's per-box .npz (a hand-written one) and says when there is none; (c) returns None,
    said, for a snapshot without both estimators' grids (an empty data root)."""
    import plot_void_convergence as pc
    d = TMP / "xb"
    d.mkdir(parents=True, exist_ok=True)
    args = Namespace(crossbox_dir=d, method="ps", crossbox_smooth_mpc=2.1625)
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert pc.load_crossbox(args) == []
    assert "(b) no other simulations" in buf.getvalue(), buf.getvalue()
    rv = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
    np.savez_compressed(d / "crossbox_SYN-1_ps_s2.1625Mpc.npz", sim="SYN-1", sigma_mpc=2.1625, box_mpc=100.0, void_gate="none",
                        snaps=np.array([50, 99]), redshift=np.array([1.0, 0.0]), r_v_concat=np.r_[rv, rv],
                        r_v_count=np.array([5, 5]), r_v_pct=np.tile([5.6, 7.0, 8.4], (2, 1)),
                        pz_target=np.array([0.0]), pz_bins=np.linspace(0.1, 3, 30),
                        pz_density_mean=np.ones((1, 30)), pz_density_lo=np.ones((1, 30)), pz_density_hi=np.ones((1, 30)),
                        pz_count=np.array([5]), resolved_fraction=np.full(2, 0.5), counted_per_mpc3=np.full(2, 5e-6),
                        counted_per_mpc3_err=np.full(2, 2e-6), total_per_mpc3=np.full(2, 1e-5),
                        rv_all_per_mpc3=np.full(2, 8e-6), dn_edges_mpc=np.tile(np.geomspace(0.65, 65, 16), (2, 1)),
                        dn_dlnr=np.full((2, 15), 1e-6), dn_dlnr_err=np.full((2, 15), 5e-7),
                        dn_count=np.ones((2, 15), dtype=np.int64))
    cross = pc.load_crossbox(args)
    assert len(cross) == 1 and cross[0]["sim"] == "SYN-1"
    # a run under the ellipsoid gate reads that gate's per-box files (plot_void_crossbox.sigma_tag's '_gateellipsoid'),
    # and neither takes a file that records the other gate, whatever its name
    from dtfelib import config
    saved_gate, gated = config.VOID_GATE, d / "crossbox_SYN-1_ps_s2.1625Mpc_gateellipsoid.npz"
    try:
        config.VOID_GATE = "ellipsoid"
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert pc.load_crossbox(args) == []
        assert "(b) no other simulations" in buf.getvalue(), buf.getvalue()
        with np.load(d / "crossbox_SYN-1_ps_s2.1625Mpc.npz") as f:
            old = {k: f[k] for k in f.files if k != "void_gate"}     # as before the .npz named its gate
        np.savez_compressed(gated, **old)
        got = pc.load_crossbox(args)
        assert [str(r["sim"]) for r in got] == ["SYN-1"], got
        config.VOID_GATE = "none"
        assert len(pc.load_crossbox(args)) == 1                      # the default run still reads only its own
        shutil.copy(gated, d / "crossbox_SYN-2_ps_s2.1625Mpc.npz")   # an old untagged file: the old gate's voids
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert len(pc.load_crossbox(args)) == 1
        assert "SYN-2" in buf.getvalue() and "void sample 'ellipsoid'" in buf.getvalue(), buf.getvalue()
    finally:
        config.VOID_GATE = saved_gate
        gated.unlink(missing_ok=True)
        (d / "crossbox_SYN-2_ps_s2.1625Mpc.npz").unlink(missing_ok=True)
    rows = pc.mass_summary(cross, 0.0)
    assert len(rows) == 1 and rows[0][1] == 99 and np.allclose(rows[0][2], rv)
    grid, est = lamina_rows()
    pc.draw(0.0, grid, None, cross, Namespace(sim="SYN", match_sigma=1.0, rv_range=[2.5, 5.0],
                                               crossbox_smooth_mpc=2.1625), SIGMA, d / "b.png")
    drawn = {f.stem for f in d.glob("b_*.png")}
    assert drawn == {f"b_{k}" for k in ("grid_radius", "grid_offset", "grid_sizes", "grid_profile", "mass_sizes", "mass_radius",
                                        "mass_evolution", "mass_profile")}, drawn
    root = TMP / "emptyroot"
    (root / "SYN").mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        r = pc.estimator_rows(99, Namespace(sim="SYN", data_root=root, match_sigma=1.0))
    assert r is None and "no figures" in buf.getvalue(), buf.getvalue()


def t_prefix_set():
    """A --prefix run's outputs carry its grid set (the default names unchanged), and row (c)'s side of
    --estimator reads that set (said when it is not there), its table header naming both sets."""
    import plot_void_convergence as pc
    assert pc.set_name("ps", None) == "ps" and pc.set_name("ps", "ps_output") == "ps"
    assert pc.set_name("dtfe", "output.") == "dtfe" and pc.set_name("ps", "ps_mw.") == "ps_mw"
    root = TMP / "emptyroot_prefix"
    (root / "SYN").mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        r = pc.estimator_rows(99, Namespace(sim="SYN", data_root=root, match_sigma=1.0, method="ps", prefix="ps_mw."))
    assert r is None and "(ps_mw and dtfe)" in buf.getvalue(), buf.getvalue()
    grid, est = lamina_rows("ps_mw.")
    out = TMP / "conv_prefix"
    out.mkdir(parents=True, exist_ok=True)
    pc.estimator_table(est, out / "estimator_voids_099_ps_mw.txt")
    assert "grid set ps_mw" in (out / "estimator_voids_099_ps_mw.txt").read_text().splitlines()[0]
    text = "\n".join(pc.summary_lines(0.0, 99, grid, est, [], SIGMA))
    assert "(c) grid sets: PS-DTFE ps_mw, DTFE dtfe" in text and "volume-weighted block means" in text, text


def t_cli():
    """The launcher's contract (K4): the script's help lists its options."""
    pr = subprocess.run([sys.executable, str(REPO / "python" / "plot" / "plot_void_convergence.py"), "--help"],
                        capture_output=True, text=True, timeout=120)
    assert pr.returncode == 0, pr.stderr[-400:]
    for flag in ("--sim", "--redshifts", "--factors", "--match-sigma", "--crossbox-dir", "--no-velocity", "--smooth-mpc"):
        assert flag in pr.stdout, flag


# ---------------------------------------------------------------- data-backed
def t_tng100_grid():
    """TNG100-3-Dark z = 0 (snapshot 99): 'lamina convergence' at the production sigma: the 256^3 block-mean
    catalogue keeps the distinct voids (median R_v ratio within 3% of 1, >= 85% of the native voids matched).
    Catalogues go to a scratch --cache-dir: nothing is written beside the data."""
    from dtfelib import cli, lamina
    import plot_void_convergence as pc
    sim = "TNG100-3-Dark"
    if not (cli.sim_dir(sim, data_root()) / "snapdir_099").is_dir():
        raise Skip(f"no {sim} snapdir_099 under {data_root()}")
    if not lamina.has_grids(sim, 99, "ps", None, data_root()):
        raise Skip(f"no {sim} PS-DTFE grids at snapshot 99")
    with tempfile.TemporaryDirectory(prefix="convergence_tng_") as work:
        path = Path(work) / "c.h5"
        lamina.run("convergence", *lamina.output_args(sim, 99, "ps", None, data_root()), "-o", path, "--factors", 2,
                   "--no-velocity", "--points", 50, "--n-boot", 10, "--cache-dir", work, say=lambda s: None)
        grid = pc.grid_of(lamina.read_table(path))
    s = grid["levels"][1]["summary"]
    assert abs(s["ratio_pct"][1] - 1.0) < 0.03 and s["n_matched"] >= 0.85 * s["n_ref"], s
    print(f"        TNG100 z=0: {s['n_matched']}/{s['n_ref']} matched, R_v ratio {s['ratio_pct'][1]:.3f}")


for name, fn in (("five voids at two resolutions and by two estimators, matched one to one", t_known_voids),
                 ("three rows, missing rows said, the table of the matched voids", t_figure_and_table),
                 ("the other simulations' results read, their absence said; no DTFE grids, no third row", t_crossbox_and_missing),
                 ("a --prefix run's names and its third row carry its grid set", t_prefix_set),
                 ("--help lists the options", t_cli),
                 ("TNG100-3-Dark z=0: 256^3 block-mean catalogue against the native one", t_tng100_grid)):
    check(name, fn, required=not name.startswith("TNG100"))
sys.exit(summary())
