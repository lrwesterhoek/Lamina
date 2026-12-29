#!/usr/bin/env python3
"""Tests for the void-in-cloud criteria (net infall between 2 and 3 R_v, the default; the smoothed Delta(<3 R_v); the raw
Delta(<2 R_v)) on voids whose answer is known: ./lamina environment --centres, and plot_void_environment.py over lamina.
The measures on a random field: tests/py_lamina_analysis_test.py.
Usage:  python3 tests/py_environment_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import io as _io
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check as _check, data_root, setup, summary
from _plain_sums import background, enclosed
from _synthetic import dips, flows, snapshot, tophats

TMP = Path(setup("environment_"))
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
DATA_BACKED = False
N, R = 64, 4.0
# the volume-weighted mean of x over 2 <= x <= 3: int x^3 dx / int x^2 dx
X_MEAN = 0.75 * (81 - 16) / (27 - 8)


def check(name, fn):
    """A missing file is a SKIP in the data-backed tier only (main() sets DATA_BACKED), a FAILURE before it."""
    _check(name, fn, missing=(FileNotFoundError,), data_backed=DATA_BACKED)


def measure(root, criterion, voids, *more):
    """lamina environment around the centres of 'voids' (centre cell, R_v in Mpc): the table and what it printed."""
    from dtfelib import lamina
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    rows = TMP / "centres.txt"
    rows.write_text("".join(" ".join(repr((x + 0.5) / N) for x in c) + f" {float(r)!r}\n" for c, r in voids))
    p = subprocess.run([str(LAMINA), "environment", str(root), "--centres", str(rows), "-o", str(TMP / "out.h5"), "--criterion", criterion, *more],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-600:]
    return lamina.read_table(TMP / "out.h5")


def t_flow():
    """A radial flow v = s r has v_r = s x R_v on every shell, so its mean between 2 and 3 R_v is s R_v (3/4)(3^4 - 2^4) / (3^3 - 2^3);
    over H(z) a R_v it does not depend on the cells' size. Shells beyond half the box: untyped."""
    z, cell = 1.0, 1.5
    a, h, _ = background(z)
    voids = [((16, 16, 16), 5 * cell), ((48, 48, 48), 5 * cell), ((16, 48, 16), 11 * cell)]
    slopes = -0.3 * h * a * cell, 0.2 * h * a * cell
    root = snapshot(TMP / "FLOW/snapdir_050", z, N * cell, density=np.ones((N, N, N)),
                    velocity=flows(N, [(c, s, 17.5) for (c, _), s in zip(voids, slopes)]))
    t = measure(root, "velocity", voids)
    assert list(t["index"]) == [0, 1] and list(t["vic"]) == [1, 0] and list(t["shell"]) == [2, 3], (t["index"], t["vic"])
    assert np.allclose(t["v_shell_norm"], [-0.3 * X_MEAN, 0.2 * X_MEAN], rtol=2e-3), t["v_shell_norm"]        # (11 shells: 2e-3)
    assert np.allclose(t["v_shell_kms"], np.array(slopes) * 5 * X_MEAN, rtol=2e-3), t["v_shell_kms"]


def t_compensation():
    """A void in a dense shell that makes Delta(<2 R_v) = 0.4 is in a cloud, a bare one is not; one whose sphere of 2 R_v is wider
    than the box is not typed. The profile's shells are the ones built."""
    r, ridge = 5, (1.4 * 8 - 0.2) / 7
    rho = tophats(N, [((16, 16, 16), [(0, r, 0.2), (r, 2 * r, ridge)]), ((48, 48, 48), [(0, r, 0.2)])])
    root = snapshot(TMP / "SHELL/snapdir_099", 0, N, density=rho / rho.mean())
    t = measure(root, "density-raw", [((16, 16, 16), r), ((48, 48, 48), r), ((16, 48, 16), 20)])
    assert list(t["index"]) == [0, 1] and list(t["vic"]) == [1, 0], (t["index"], t["vic"])
    d = (1 + t["delta_enclosed"]) * rho.mean() - 1
    assert abs(d[0] - 0.4) < 0.06 and abs(d[1] - ((0.2 + 7) / 8 - 1)) < 0.03, d
    x = t["bins"]
    assert x[-1] == 2 and np.allclose(t["profile"][:, x < 0.7] * rho.mean(), 0.2, rtol=1e-6), t["profile"][:, :4]
    assert np.allclose(t["profile"][0][(x > 1.3) & (x < 1.7)] * rho.mean(), ridge, rtol=1e-6), t["profile"][0]
    assert np.allclose(t["profile_enclosed"], enclosed(x, t["profile"]), atol=1e-4)


def three_voids():
    """Three voids of R_v = 4 cells on which the criteria disagree. A: a dense ridge 4-8, then an underdense shell 8-12, outflow: raw in
    a cloud, smoothed and velocity not. B: bare, infall: the velocity alone. C: dense to 12, infall: all. D, off them, is wide."""
    rho = tophats(N, [((16, 16, 16), [(0, 4, 0.2), (4, 8, 1.6), (8, 12, 0.5)]), ((48, 48, 48), [(0, 4, 0.2)]), ((16, 48, 48), [(0, 4, 0.2), (4, 12, 1.6)])])
    slopes = {(16, 16, 16): 1.0, (48, 48, 48): -1.0, (16, 48, 48): -1.0}
    return rho, flows(N, [(c, s, 14) for c, s in slopes.items()]), [*((c, R) for c in slopes), ((40, 10, 40), 12.0)]


def t_criteria():
    rho, vel, voids = three_voids()
    root = snapshot(TMP / "THREE/snapdir_099", 0, N, density=rho, velocity=vel)
    got = {c: measure(root, c, voids, "--smooth-cells", "0.5") for c in ("velocity", "density-smoothed", "density-raw")}
    v, s, r = got.values()
    assert list(v["index"]) == list(s["index"]) == [0, 1, 2] and list(r["index"]) == [0, 1, 2, 3], "only 2 R_v of D fits in half the box"
    assert [list(t["vic"][:3]) for t in (v, s, r)] == [[0, 1, 1], [0, 0, 1], [1, 0, 1]], [t["vic"] for t in (v, s, r)]
    assert list(s["shell"]) == [0, 3] and list(r["shell"]) == [0, 2]
    assert np.allclose(v["v_shell_kms"], np.array([1, -1, -1]) * R * X_MEAN, rtol=2e-3), v["v_shell_kms"]
    # a cell without a value on B's shells: B is left out, not taken for a void in a void
    vel[58, 48, 48] = np.nan
    snapshot(TMP / "THREE/snapdir_099", 0, N, density=rho, velocity=vel)
    assert list(measure(root, "velocity", voids)["index"]) == [0, 2]


def t_refusals():
    """A criterion without its grid, and one that does not exist."""
    root = snapshot(TMP / "BARE/snapdir_099", 0, N, density=1 + 0.1 * np.random.default_rng(1).random((N, N, N)))
    for criterion, code, word in (("velocity", 1, "velocity grid"), ("density", 2, "criterion")):
        p = subprocess.run([str(LAMINA), "environment", str(root), "-o", str(TMP / "x.h5"), "--criterion", criterion], capture_output=True, text=True)
        assert p.returncode == code and word in p.stderr, (criterion, p.returncode, p.stderr[-300:])


DIPS = (((8, 36, 54), 2.2, 0.85), ((16, 16, 16), 2.0, 0.85), ((20, 48, 30), 1.6, 0.9), ((36, 6, 26), 1.8, 0.8), ((44, 20, 40), 2.5, 0.8))
FLOW = {99: (-1, 1, -1, 1, -1), 50: (-1, 1, 1, 1, -1)}          # into three of the five voids at z = 0, two at z = 1


def figure_files(tag, tracked=True, without=()):
    """The files of plot_void_environment's figures of a set, each a PNG and a PDF; 'without': the ones a
    set has no numbers for."""
    quantities = ("r_v_mpc", "delta_c", "e", "p", "c_over_a", "delta_enclosed", "delta_smoothed_enclosed", "v_shell_norm")
    stems = [f"environment_evolution{tag}_{k}" for k in ("fraction", "radius", "depth", "ellipticity", "prolateness", "outflow")]
    stems += [f"environment_z{z}{tag}_{k}" for z in ("0.00", "1.00") for k in quantities + ("profile", "size", "two_criteria")
              if k not in without]
    stems += [f"environment_tracking{tag}_{k}" for k in ("radius", "depth", "ellipticity", "prolateness") if tracked]
    return [f"{s}.{e}" for s in stems for e in ("pdf", "png")]


def t_script():
    """plot_void_environment.py on two snapshots of five voids: the fractions built in, the types of tracked voids, the files' names
    for each criterion, --factor, --keep-overlaps and grids without velocities."""
    from dtfelib import cli, config, lamina
    import plot_void_environment as pev
    data, tracks = TMP / "data", TMP / "tracks"
    out = Path(config.figures_path("void_environment")) / "SYN" / "s1.5Mpc_f13"
    tracks.mkdir()
    for snap, z in ((50, 1.0), (99, 0.0)):
        snapshot(data / f"SYN/snapdir_{snap:03d}", z, N, density=dips(N, (((50, 50, 10), 3.0, 0.75), *DIPS)), velocity=flows(N, [(c, s, 13) for (c, _, _), s in zip(DIPS, FLOW[snap])]))
    # tracked: a void in a cloud, one that is not, one with neither an R_v of its own nor a void near it
    for k, (c, r_v) in enumerate((((8, 36, 54), 6.0), ((16, 16, 16), 6.0), ((30, 30, 60), np.nan))):
        np.savez(tracks / f"void{k}_track.npz", snap=np.array([99, 50]), redshift=np.array([0.0, 1.0]), r_v=np.array([r_v, 6.0]),
                 r_eff=np.array([np.nan, np.nan]), e=np.array([0.2, 0.1]), p=np.array([0.0, 0.05]), delta_min=np.array([-0.8, -0.5]),
                 center0_frac=(np.asarray(c) + 0.5) / N, catalog_index0=np.int64(k))
    np.savez(tracks / "void0_track_dtfe.npz", snap=np.array([99]))          # another set: not read

    def run(*args, tracked=tracks):
        """(what it printed, the files it added, its numbers)"""
        before = {q: q.stat().st_mtime_ns for q in out.glob("*")}
        text = _io.StringIO()
        with redirect_stdout(text):
            pev.main(["--sim", "SYN", "--data-root", str(data), "--tracking-dir", str(tracked), "--smooth-mpc", "1.5", *args])
        new = sorted(q.name for q in out.iterdir() if before.get(q) != q.stat().st_mtime_ns)
        with np.load(out / next(n for n in new if n.endswith(".npz"))) as z:
            return text.getvalue(), new, {k: z[k] for k in z.files}
    try:
        text, files, z = run()
        assert files == sorted(figure_files("_velocity") + ["environment_stats_velocity.npz"]), files
        assert "by mean v_r(2-3 R_v) < 0" in text and "f_vic = 0.600" in text and "f_vic = 0.400" in text, text[-900:]
        assert "0: S" in text and "1: R" in text and "tracked void 2: no R_v" in text, text[-900:]
        assert "agree velocity/density_smoothed 0.600" in text, text[-900:]
        assert str(z["criterion"]) == "velocity" and list(z["criterion_shell"]) == [2, 3] and list(z["snaps"]) == [50, 99]
        assert np.allclose(z["f_vic"], [0.4, 0.6]) and list(z["n"]) == [5, 5] and list(z["agree_velocity__density_raw_n"]) == [5, 5], z["f_vic"]
        for snap, flow in FLOW.items():
            want = [s < 0 for s in flow]
            assert list(z[f"snap{snap:03d}_index"]) == [0, 1, 2, 3, 4] and list(z[f"snap{snap:03d}_vic"]) == want == list(z[f"snap{snap:03d}_vic_velocity"])
        assert np.allclose(z["f_vic_density_raw"], 1) and np.allclose(z["agree_velocity__density_raw"], [0.4, 0.6]), "the wave makes every surrounding dense"
        assert list(z["tracked_voids"]) == [0, 1] and list(z["tracked_type"]) == ["S", "R"] and z["tracked_measure"][0] < 0 < z["tracked_measure"][1]
        lamina.run("environment", data / "SYN/snapdir_099", "-o", TMP / "own.h5", "--smooth-mpc", "1.5", "--footprint", "13", say=None)
        t = lamina.read_table(TMP / "own.h5")
        for k in ("index", "vic", "delta_enclosed", "delta_smoothed_enclosed", "v_shell_kms", "v_shell_norm", "r_v_mpc", "r_eff_mpc", "delta_c", "e", "p", "c_over_a"):
            assert np.array_equal(z[f"snap099_{k}"], t[k].astype(z[f"snap099_{k}"].dtype)), k
        assert z["r_v_mpc_S_pct"].shape == (2, 3) and np.array_equal(z["r_v_mpc_S_pct"][1], t["r_v_mpc_S_pct"])
        assert float(z["sigma_mpc"]) == 1.5 and list(z["redshift"]) == [1, 0]
        # the raw criterion's files carry no tag; other options do
        text, files, z = run("--criterion", "density-raw", "--keep-overlaps")
        assert files == sorted(figure_files("_overlaps") + ["environment_stats_overlaps.npz"]) and "by raw Delta(<2 R_v) > 0" in text, files
        assert str(z["criterion"]) == "density_raw" and list(z["f_vic"]) == [1, 1]
        for name in ("environment_tracking_x1.5_radius.png", "environment_tracking_x1.5_radius.pdf", "environment_tracking_radius.png"):
            (out / name).write_bytes(b"old")
        for q in data.glob("SYN/*/*.a_vel"):                  # without velocities: no figure of them, nor of a second criterion
            q.unlink()
        alone = ("v_shell_norm", "two_criteria")
        text, files, _ = run("--criterion", "density-raw", "--factor", "1.5", tracked=TMP / "none")
        assert files == sorted(figure_files("_x1.5", tracked=False, without=alone) + ["environment_stats_x1.5.npz"]), files
        left = sorted(q.name for q in out.glob("environment_tracking*") if q.read_bytes() == b"old")
        assert left == ["environment_tracking_radius.png"], f"an earlier figure of this set is left, or another's gone: {left}"
        tag = pev.name_tag
        assert tag({99: "dtfe"}, {99: "output."}, True, 2.0, "delta08") == "_dtfe_overlaps_rvdelta08_velocity"
        assert tag({99: "dtfe"}, {99: "output."}, True, 2.0, "delta08", "density_raw") == "_dtfe_overlaps_rvdelta08"
        assert tag({99: "ps"}, {99: "ps_caustic."}, False, 2.0) == "_ps_caustic_velocity"
        assert tag({99: "ps"}, {99: "ps_output."}, False, 2.0, "crossing", "density_smoothed") == "_density_smoothed"
        assert tag({99: "ps"}, {99: "ps_output."}, False, 2.0, "crossing", "density_raw") == ""
    finally:
        cli.use_data_root(None)


# ---------------------------------------------------------------- data-backed: TNG100-3-Dark
def t_tng100():
    """The three fractions, and the voids' infall against random centres of their sizes (mean flux ~0)."""
    from dtfelib import cli, lamina
    sd = cli.sim_dir("TNG100-3-Dark", data_root()) / "snapdir_099"
    if not any(sd.glob("ps_output.*vel*")):
        raise FileNotFoundError(f"no PS-DTFE velocity in {sd}")
    lamina.run("environment", sd, "--estimator", "ps", "-o", TMP / "tng.h5", say=None)
    e = lamina.read_table(TMP / "tng.h5")
    n, share = e["@n"], [e[f"@f_vic_{c}"] for c in ("velocity", "density_smoothed", "density_raw")]
    r = np.repeat(e["r_v_mpc"], 5)
    (TMP / "random.txt").write_text("".join(f"{x!r} {y!r} {z!r} {v!r}\n" for (x, y, z), v in zip(np.random.default_rng(1).random((r.size, 3)).tolist(), r.tolist())))
    lamina.run("environment", sd, "--estimator", "ps", "--centres", TMP / "random.txt", "-o", TMP / "random.h5", say=None)
    g = lamina.read_table(TMP / "random.h5")
    infall, mean = g["vic"].mean(), np.nanmean(g["v_shell_norm"])
    print(f"    TNG100-3-Dark z = 0: {n} voids, void-in-cloud velocity {share[0]:.3f}, smoothed {share[1]:.3f}, raw {share[2]:.3f}; "
          f"random centres: infall {infall:.3f}, mean v_r/(H a R_v) {mean:+.4f}")
    assert n > 20 and all(0 < f < 1 for f in share) and share[0] > infall + 0.15 and abs(mean) < 0.03, (n, share, infall, mean)


def main():
    global DATA_BACKED
    print("synthetic")
    check("a radial flow's mean velocity between 2 and 3 R_v, in units of H(z) a R_v too; shells wider than the box", t_flow)
    check("a compensated void has Delta(<2 R_v) = 0.4 and sits in a cloud, a bare one not; its profile", t_compensation)
    check("the three criteria on three built voids that they type differently; a missing cell", t_criteria)
    check("refusals: the velocity criterion without velocities, an unknown criterion", t_refusals)
    check("plot_void_environment.py over lamina: built fractions, tracked types, npz keys, names by option", t_script)
    DATA_BACKED = True
    print("data-backed")
    check("TNG100-3-Dark z = 0: the three fractions, the voids' infall against random centres", t_tng100)
    return summary(blank_line=True, show_zero_skips=False)


if __name__ == "__main__":
    sys.exit(main())
