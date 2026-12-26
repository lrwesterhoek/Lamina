#!/usr/bin/env python3
"""The python CLIs' option names: each script's command line in the current names parses to the values given; no
option is guessed from an abbreviation (allow_abbrev=False); LAMINA_SMOOTH_MPC fixes the void smoothing in Mpc; every
figure script takes the box from its --sim, whatever LAMINA_SIM names.
Usage:  python3 tests/py_cli_alias_test.py            (exit 0 = pass)"""

import json
import os
import subprocess
import sys
import tempfile

from _harness import REPO, check, summary

PY = REPO / "python"
SIM = "TNG100-3-Dark"

# the driver run in each child: argparse.ArgumentParser.parse_args raises with the Namespace, so main() stops there;
# each case runs the script afresh (runpy, as __main__)
DRIVER = r'''
import argparse, contextlib, io, json, os, runpy, sys
script, cases = sys.argv[1], json.loads(sys.argv[2])
sys.path[:0] = [os.path.dirname(script), os.path.join(os.path.dirname(script), ".."), os.path.dirname(script) + "/.."]
class Parsed(Exception):
    pass
orig = argparse.ArgumentParser.parse_args
def grab(self, args=None, namespace=None):
    raise Parsed(orig(self, args, namespace))
argparse.ArgumentParser.parse_args = grab
out = []
for argv in cases:
    err, std, ns, code = io.StringIO(), io.StringIO(), None, None
    sys.argv = [script] + argv
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(std):
            runpy.run_path(script, run_name="__main__")
    except Parsed as p:
        ns = {k: (str(v) if not isinstance(v, (int, float, str, bool, list, type(None))) else v)
              for k, v in vars(p.args[0]).items()}
    except SystemExit as e:
        code = e.code
    out.append({"ns": ns, "stderr": err.getvalue(), "stdout": std.getvalue(), "code": code})
print("@@" + json.dumps(out))
'''


def parse(script: str, *cases: list) -> list[dict]:
    """[{'ns', 'stderr', 'stdout', 'code'}] for each argv of 'cases', parsed by python/<script> in one child."""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, LAMINA_SIM=SIM, LAMINA_DATA_ROOT=tmp, MPLBACKEND="Agg", LAMINA_FIGURES_ROOT=tmp)
        env.pop("LAMINA_SMOOTH_MPC", None)
        r = subprocess.run([sys.executable, "-c", DRIVER, str(PY / script), json.dumps([list(c) for c in cases])],
                           capture_output=True, text=True, env=env, cwd=str(PY), timeout=300)
    line = next((l for l in r.stdout.splitlines() if l.startswith("@@")), None)
    assert line, f"{script}: no result ({r.returncode}): {r.stderr[-800:]}"
    return json.loads(line[2:])


# one command line per script in the current names, and the values its parser must give (the Namespace's names: an
# option's dest where it differs, '--estimator' -> method, '--root' -> prefix, '--maps' -> fields, ...; a Path as
# its text). plot_void_crossbox.py has two parsers: the figure's and its per-box worker's ('--worker')
CURRENT = {
    "plot/plot_DTFE.py": [(["--sim", SIM, "--snap", "50", "--estimator", "ps"],
                           {"sim": SIM, "snap": 50, "method": "ps"})],
    "plot/plot_halo_tracking.py": [(["--sim", SIM, "--start-snap", "50", "--subhalos", "1", "2", "--n-halos", "3",
                                     "--estimator", "dtfe"],
                                    {"snap": 50, "subhalo": [1, 2], "top": 3, "method": "dtfe"})],
    "plot/plot_void_tracking.py": [(["--sim", SIM, "--start-snap", "50"], {"snap": 50})],
    "plot/plot_pk_compare.py": [(["--sim", SIM, "--n-bins", "12", "--out", "/x", "--snaps", "1", "2"],
                                 {"nbins": 12, "out": "/x", "snaps": [1, 2]})],
    "plot/plot_void_population.py": [(["--sim", SIM, "--size-rv-definition", "ridge"], {"size_rv": "ridge"})],
    "plot/plot_caustic_skeleton.py": [(["--sim", SIM, "--per-void"], {"voids": True})],
    "plot/plot_void_environment.py": [(["--sim", SIM, "--criterion", "density-raw", "--rv-definition", "delta08"],
                                       {"criterion": "density_raw", "r_v_definition": "delta08"})],
    "plot/plot_void_profile_evolution.py": [(["--sim", SIM, "--rv-range", "2", "4", "--edges", "0", "10", "20"],
                                             {"rv_range": [2.0, 4.0], "edges": [0.0, 10.0, 20.0]})],
    "plot/plot_void_profiles.py": [(["--sim", SIM, "--edges", "0", "4", "30"], {"edges": [0.0, 4.0, 30.0], "fields": ["density", "v_r", "single"]}),
                                   (["--sim", SIM, "--fields", "density", "gas_temperature"], {"fields": ["density", "gas_temperature"]})],
    "plot/plot_void_convergence.py": [(["--sim", SIM, "--redshifts", "0", "1"], {"z": [0.0, 1.0]})],
    "plot/plot_void_crossbox.py": [(["--sims", "A", "B", "--estimator", "dtfe", "--redshifts", "0", "1"],
                                    {"sims": ["A", "B"], "method": "dtfe", "z": [0.0, 1.0]}),
                                   (["--worker", "/x.npz", "--sim", "A", "--estimator", "dtfe", "--smooth-mpc", "2",
                                     "--redshifts", "0"],
                                    {"worker": "/x.npz", "sim": "A", "method": "dtfe", "smooth_mpc": 2.0,
                                     "z": [0.0]})],
    "plot/plot_pointeval.py": [(["--sims", "A", "B", "--snaps", "4", "99", "--maps", "density", "velDiv",
                                 "--estimator", "dtfe", "--smooth-px", "2", "--smooth-derivatives-px", "0"],
                                {"sims": ["A", "B"], "snaps": [4, 99], "fields": ["density", "velDiv"],
                                 "method": "dtfe", "smooth": 2.0, "smooth_derivatives": 0.0})],
    "plot/plot_pointeval_panels.py": [(["--root", "/r", "--plane", "/p.json", "--out", "/o.png", "--panels",
                                        "density", "sheet", "--project", "slab"],
                                       {"prefix": "/r", "plane": "/p.json", "out": "/o.png",
                                        "panels": ["density", "sheet"], "project": "slab"})],
    "analyze.py": [(["export", "--snaps", "099", "050", "--out", "/o", "--sim", SIM],
                    {"mode": "export", "snaps": ["099", "050"], "out": "/o", "sim": SIM})],
}


def t_current(script):
    """One script's command lines of CURRENT parse to the values given."""
    cases = CURRENT[script]
    for (argv, want), r in zip(cases, parse(script, *[argv for argv, _ in cases])):
        assert r["ns"] is not None, f"{script} {argv}: not parsed ({r['code']}): {r['stderr'][-400:]}"
        got = {k: r["ns"].get(k) for k in want}
        assert got == want, f"{script} {argv}: {got} != {want}"


def t_plane_window_spread():
    """'lamina plane --plane-window U0 U1 V0 V1' is the plane's u0, u1, v0, v1: --same-as finds a sidecar with that
    window the same (exit 0) and one with the two ranges swapped different (exit 3)."""
    tool = PY.parent / "lamina"
    if not tool.is_file():
        raise AssertionError("./lamina is not built (make lamina)")
    with tempfile.TemporaryDirectory() as tmp:
        codes = []
        for u1, v1 in ((50.0, 25.0), (25.0, 50.0)):
            side = os.path.join(tmp, f"side_{u1:g}.json")
            with open(side, "w") as f:
                json.dump({"box": 100.0, "planes": 1, "u0": 0.0, "u1": u1, "v0": 0.0, "v1": v1}, f)
            r = subprocess.run([str(tool), "plane", "--same-as", side, "--plane-window", "0", "50", "0", "25"],
                               capture_output=True, text=True, cwd=str(PY), timeout=120)
            codes.append((r.returncode, r.stdout.strip()))
    assert codes == [(0, "same"), (3, "differs")], codes


def t_no_abbreviation():
    """allow_abbrev=False everywhere: a prefix of an option is an error, not a guess."""
    cases = {"plot/plot_pk_compare.py": ["--sim", SIM, "--n-bin", "3"],
             "plot/plot_pointeval.py": ["--sims", "A", "--smooth-p", "1"],
             "plot/plot_halo_tracking.py": ["--sim", SIM, "--start", "50"],
             "analyze.py": ["check", "--sna", "099"]}
    for script, argv in cases.items():
        r = parse(script, argv)[0]
        assert r["code"] == 2 and "unrecognized arguments" in r["stderr"], (script, r)
    lamina = PY.parent / "lamina"          # ./lamina: no prefix of an option either (cli.h kCliStyle)
    if lamina.is_file():
        for argv in (["merge", "-d", "/d", "--sim"], ["plane", "--plane-win", "0", "1", "0", "1"],
                     ["stack", "--sna", "99"]):
            r = subprocess.run([str(lamina), *argv], capture_output=True, text=True, timeout=60)
            assert r.returncode == 2 and "unrecognised option" in r.stderr, (argv, r.returncode, r.stderr)


def t_smooth_mpc_env():
    """LAMINA_SMOOTH_MPC fixes the void smoothing in Mpc: config's smoothing differs from the production one under
    it."""
    probe = "from dtfelib import config; print(config.SMOOTHING_SIGMA_CELLS, config.FOOTPRINT_SIZE)"

    def run(**env):
        e = {k: v for k, v in os.environ.items() if k != "LAMINA_SMOOTH_MPC"}
        e.update(env, LAMINA_SIM=SIM)
        r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=str(PY), env=e,
                           timeout=120)
        assert r.returncode == 0, r.stderr[-500:]
        return r.stdout.strip()
    plain, new = run(), run(LAMINA_SMOOTH_MPC="5.0")
    assert new != plain, (plain, new)


# every figure script imported afresh and '--sim SIM' parsed, with what else it must be given: config's constants of the box
# then, or why there is none
BOX_MORE = {"plot_void_crossbox.py": ["--worker", "/x", "--smooth-mpc", "2"]}
NO_SIM = {f"plot_{k}.py" for k in ("box_set", "explore_figure", "fold_class", "multistream", "pointeval", "pointeval_panels", "pointeval_stack",
                                   "stream_velocities", "zoom")}
BOX_DRIVER = r'''
import argparse, contextlib, glob, io, json, os, runpy, sys
sim, more = sys.argv[1], json.loads(sys.argv[2])
sys.path[:0] = [os.path.abspath("plot"), os.getcwd()]
class Parsed(Exception):
    pass
orig = argparse.ArgumentParser.parse_args
def grab(self, args=None, namespace=None):
    orig(self, args, namespace)
    raise Parsed
argparse.ArgumentParser.parse_args = grab
out = {}
for script in sorted(glob.glob("plot/plot_*.py")):
    for m in [m for m in sys.modules if m.startswith(("dtfelib", "plot_"))]:
        del sys.modules[m]
    name, said = os.path.basename(script), io.StringIO()
    sys.argv = [script, "--sim", sim, *more.get(name, [])]
    try:
        with contextlib.redirect_stderr(said), contextlib.redirect_stdout(said):
            runpy.run_path(script, run_name="__main__")
    except Parsed:
        from dtfelib import config
        out[name] = [config.SIMULATION, config.BOX_SIZE, config.CELL_SIZE * 512, config.SMOOTHING_SIGMA_CELLS,
                     config.FOOTPRINT_SIZE, config.SMOOTHING_SIGMA_MPC]
    except SystemExit:
        out[name] = said.getvalue()[-300:]
    except Exception as e:
        out[name] = f"{type(e).__name__}: {e}"
print("@@" + json.dumps(out))
'''


def t_sim_box():
    """Each figure script's --sim names the simulation of config's box, its cells and the smoothing in them, with LAMINA_SIM
    naming a smaller box and without it; LAMINA_SMOOTH_MPC is in that box's cells."""
    box = 110.71744906997343
    for env, cells, footprint in (({"LAMINA_SIM": "TNG50-4-Dark"}, 10.0, 11), ({}, 10.0, 11),
                                  ({"LAMINA_SIM": "TNG50-4-Dark", "LAMINA_SMOOTH_MPC": "5"}, 5 / (box / 512), 25)):
        with tempfile.TemporaryDirectory() as tmp:
            e = {k: v for k, v in os.environ.items() if k not in ("LAMINA_SMOOTH_MPC", "LAMINA_SIM", "LAMINA_DATA_ROOT")}
            e.update(env, MPLBACKEND="Agg", LAMINA_FIGURES_ROOT=tmp)
            r = subprocess.run([sys.executable, "-c", BOX_DRIVER, SIM, json.dumps(BOX_MORE)], capture_output=True, text=True,
                               env=e, cwd=str(PY), timeout=300)
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("@@")), None)
        assert line, f"no result ({r.returncode}): {r.stderr[-800:]}"
        got = {k: v for k, v in json.loads(line[2:]).items() if k not in NO_SIM}
        want = [SIM, box, box, cells, footprint, cells * box / 512]
        bad = {k: v for k, v in got.items() if isinstance(v, str) or v[0] != SIM or v[4] != footprint
               or max(abs(a / b - 1) for a, b in zip(v[1:], want[1:])) > 1e-9}
        assert len(got) > 30 and not bad, (env, len(got), want, bad)


def main():
    print("python CLI option names")
    for script in CURRENT:
        names = " ".join(dict.fromkeys(a for argv, _ in CURRENT[script] for a in argv if a.startswith("--")))
        check(f"{script}: {names} parse to the values given", lambda s=script: t_current(s))
    check("lamina plane: --plane-window U0 U1 V0 V1 is the plane's u0, u1, v0, v1 (--same-as)",
          t_plane_window_spread)
    check("no abbreviation is guessed (allow_abbrev=False; ./lamina too)", t_no_abbreviation)
    check("LAMINA_SMOOTH_MPC fixes the void smoothing in Mpc", t_smooth_mpc_env)
    check("each figure script's --sim names the box, the cells and the smoothing, whatever LAMINA_SIM says", t_sim_box)
    return summary(blank_line=True, show_zero_skips=False)


if __name__ == "__main__":
    sys.exit(main())
