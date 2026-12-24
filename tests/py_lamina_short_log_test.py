"""The short log of a normal run (--verbose 1, the default) and the whole one (--verbose, LAMINA_VERBOSE):
  * PS-DTFE and DTFE: the same grids to the byte at every level; 'lamina runs log' reads the same record from both logs;
    the short one names every file written, one peak memory (beside the planned one) and nothing of the insides;
  * what a user must know is in the short log too: cells the tessellation does not cover, a method, a store or a file asked for
    and not used, a checkpoint replaced; LAMINA_VERBOSE never takes the header and the summary out of it;
  * lamina stack, twin and box-set: steps on the screen, the details in the run's own log file;
  * -h of both programs: one line per option.
Usage:  python3 tests/py_lamina_short_log_test.py      (exit 0 = pass; needs ./lamina ./PS-DTFE ./DTFE, h5py, numpy)"""
import json
import os
import re
import subprocess
from pathlib import Path

from _harness import REPO, Skip, check, setup, summary
from _monofonic import stand_in

TMP = Path(setup("lamina_short_log_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
ENV = {k: v for k, v in os.environ.items() if k != "LAMINA_VERBOSE"} | {"LAMINA_GPU": "0", "OMP_NUM_THREADS": "2"}
INSIDES = re.compile(r">>>|memory model|before post-proc|canonical vertex|ns/tet|LAMINA_(?!GPU=)|\(internal")


def run(*cmd, code=0, level=None):
    pr = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600, cwd=TMP,
                        stdin=subprocess.DEVNULL, env=ENV | ({"LAMINA_VERBOSE": level} if level else {}))
    assert pr.returncode == code, (cmd, pr.returncode, pr.stdout[-900:])
    return pr.stdout


def snapshot():
    for b in (LAMINA, REPO / "PS-DTFE", REPO / "DTFE"):
        if not b.is_file():
            raise Skip(f"{b} is not built")
    if not (TMP / "demo.hdf5").exists():
        run(LAMINA, "demo-snapshot", "--out", "demo.hdf5")


# what the expected times and memory are taken from (runlog.cc), beside the record's own keys
FACTS = {"engine": r"^ +engine +: (.+)$", "machine": r"^ +machine +: (.+)$", "particles": r"Reading (\d+) particle data from the input file",
         "points": r" (\d+) sample points from '", "loaded": r"--tessellation-cache hit", "wall": r"^ +total wall time +: \S", "peak": r"^ +peak memory \(RSS\) +: [\d.]+ GB"}


def facts(log):
    found = {k: re.search(rx, log, re.M) for k, rx in FACTS.items()}
    return {k: m and (m[1] if m.groups() else True) for k, m in found.items()}


def record(log, name):
    file = TMP / f"{name}.runlog"
    file.write_text(log)
    r = json.loads(run(LAMINA, "runs", "log", file, "--json"))
    for k in ("path", "command", "finished", "finished_text", "wall_seconds", "peak_rss_gb", "footprint_gb", "log_files", "checkpoint_dir", "prefix"):
        r.pop(k)
    r["settings"].pop("output_prefix", None)
    return r


def program(binary, *args):
    snapshot()
    exe, logs, grids = REPO / binary, {}, {}
    for how, more, level in (("short", (), None), ("whole", ("--verbose",), None), ("variable", (), "3")):
        out = TMP / f"{binary}_{how}"
        out.mkdir(exist_ok=True)
        for f in out.iterdir():
            f.unlink()
        logs[how] = run(exe, "demo.hdf5", f"{out.name}/o", "--periodic", "--mpc-unit", 1, "--grid", 24, *args, *more, level=level)
        grids[how] = {f.name: f.read_bytes() for f in out.iterdir()}
    assert grids["short"] and grids["short"] == grids["whole"] == grids["variable"], sorted(grids["short"])
    short, whole = logs["short"], logs["whole"]
    assert record(short, "short") == record(whole, "whole"), (record(short, "short"), record(whole, "whole"))
    assert facts(short) == facts(whole) and facts(short)["engine"].count(",") == 2, (facts(short), facts(whole))
    assert len(short.splitlines()) <= 45 and not INSIDES.search(short), short
    assert short.count("peak memory") == 1 and "total wall time" in short and f"Build: {binary} " in short, short
    planned = more_than_planned(short)
    assert len(planned) == 1 and planned == more_than_planned(whole), (planned, more_than_planned(whole))
    named = re.search(r"^ *files written +: \S+/o(\.\S+)(.*)$", short, re.M)
    assert named and {named[1].strip(","), *named[2].replace(",", " ").split()} == {n[1:] for n in grids["short"]}, (named, sorted(grids["short"]))
    for how in ("whole", "variable"):
        assert INSIDES.search(logs[how]) and len(logs[how].splitlines()) > len(short.splitlines()), logs[how]


def more_than_planned(log):
    """What 'lamina runs' says of the memory of a run with this log that took 90 GB: the planned one is in the log."""
    folder = TMP / "scanned"
    folder.mkdir(exist_ok=True)
    said, n = re.subn(r"(?<=peak memory \(RSS\) : )[\d.]+(?= GB)", "90", log)
    assert n == 1, log
    (folder / "o.runlog").write_text(said)
    return re.findall(r"warning: more memory than planned \(.+\)", run(LAMINA, "runs", "--root", TMP / "none", "--dir", folder))


def not_covered():
    """An open box: DTFE's incomplete cells and PS-DTFE's empty ones; nothing of the kind in the periodic one."""
    snapshot()
    args = ("demo.hdf5", "open", "--mpc-unit", 1, "--grid", 24, "--field", "density_a", "velocity_a")
    split = ("--partition", 2, 2, 2)
    for binary, more, words in (("DTFE", (), r"WARNING ~~~ The density is incomplete in (\d+) grid cells \([\d.]+%\).*'--periodic'.*'open_density\.badGridPoints\*'"),
                                ("PS-DTFE", (), r"grid coverage: \d+/13824 \([\d.]+%\) +-- uncovered cells"),
                                ("PS-DTFE", split, r"grid coverage \d+/13824 \([\d.]+%\) +-- uncovered cells")):
        said = run(REPO / binary, *args, *more)
        found = re.search(words, said)
        assert found, said
        if binary == "DTFE":
            listed = sum(int(f.read_text().split(":")[1].split()[0]) for f in TMP.glob("open_density.badGridPoints*"))
            assert int(found[1]) == listed == int(re.search(words, run(REPO / binary, *args, *split))[1]), (found[1], listed)
        assert not re.search("incomplete|coverage", run(REPO / binary, *args, *more, "--periodic")), binary


def not_as_asked():
    """The sweep, the particle store, the initial positions and the checkpoint: what the run did, not what was asked."""
    snapshot()
    run(LAMINA, "demo-snapshot", "--out", "small.hdf5", "--n", 16)
    args = ("--periodic", "--mpc-unit", 1, "--grid", 16, "--field", "density_a")
    said = run(REPO / "DTFE", "small.hdf5", "o1", *args)
    assert "does not take this run (too few particles)" in said and "in one sweep" not in said and said.count("   memory ") == 1, said
    assert re.search(r"^   partitions +: 1$", said, re.M) and "engine            : CGAL Delaunay" in said, said
    said = run(REPO / "DTFE", "demo.hdf5", "o2", *args)
    assert re.search(r"^   partitions +: the whole box in one sweep$", said, re.M) and "does not take" not in said, said
    said = run(REPO / "PS-DTFE", "demo.hdf5", "o3", *args, "--ps-lagrangian-input", "/nowhere/ics.hdf5", "--partition", 1, 1, 1, "--particle-store", TMP)
    assert re.findall(r"^   initial positions : (.*)$", said, re.M) == ["the snapshot's own ('/nowhere/ics.hdf5' is not read)"], said
    assert "particle store: not used" in said, said
    split = ("--partition", 2, 2, 1, "--max-concurrent", 1)
    stopped = subprocess.run([str(REPO / "PS-DTFE"), "demo.hdf5", "o4", *map(str, (*args, *split))], capture_output=True, text=True, timeout=600, cwd=TMP,
                             env=ENV | {"LAMINA_TEST_EXIT_AFTER_PARTITIONS": "2"})
    assert (TMP / "o4.runlog.checkpoint" / "checkpoint").is_file(), stopped.stdout
    said = run(REPO / "PS-DTFE", "demo.hdf5", "o4", *args, *split)
    assert "an earlier run's checkpoint is in 'o4.runlog.checkpoint'; this run starts over and replaces it" in said, said


def streams_written():
    snapshot()
    said = run(REPO / "PS-DTFE", "demo.hdf5", "streams", "--periodic", "--mpc-unit", 1, "--grid", 16, "--field", "density_a", "velocity_a", "--ps-cell-streams", 4)
    named = re.search(r"^   files written +: streams(\..*)$", said, re.M)[1].split(", ")
    assert sorted(named) == sorted(f.name[len("streams"):] for f in TMP.glob("streams.*")) and ".a_stream_rec" in named, said


def levels():
    """LAMINA_VERBOSE: 1 to 3; any other value leaves the header and the summary in the log. A budget over 1000 GB in digits."""
    snapshot()
    args = (REPO / "PS-DTFE", "demo.hdf5", "level", "--periodic", "--mpc-unit", 1, "--grid", 16, "--field", "density_a")
    for level in ("0", "yes", "9"):
        said = run(*args, level=level)
        assert "RUNNING: " in said and "total wall time" in said and not INSIDES.search(said), (level, said)
    ENV["LAMINA_RAM_GB"] = "3000"
    try:
        said = run(*args)
    finally:
        del ENV["LAMINA_RAM_GB"]
    assert re.search(r"^   memory +: about [\d.]+ GB, memory budget: 1800 GB$", said, re.M), said


def points_and_cache():
    snapshot()
    (TMP / "points.f64").write_bytes(b"\0" * 24 * 5)
    (TMP / "tessellation").mkdir(exist_ok=True)
    out = [run(REPO / "PS-DTFE", "demo.hdf5", f"p{i}", "--periodic", "--mpc-unit", 1, "--grid", 24, "--field", "density_a", *more) for i, more in enumerate((
        ("--sample-points", "points.f64"), *2 * (("--partition", 2, 2, 2, "--tessellation-cache", "tessellation"),)))]
    got = [{k: v for k, v in facts(x).items() if k in ("particles", "points", "loaded")} for x in out]
    n = got[0]["particles"]
    assert int(n) > 0 and got == [{"particles": n, "points": "5", "loaded": None}, {"particles": n, "points": None, "loaded": None},
                                  {"particles": n, "points": None, "loaded": True}], got


def errors():
    snapshot()
    for binary in ("PS-DTFE", "DTFE"):
        said = run(REPO / binary, "nowhere.hdf5", "o", "--grid", 8, code=1)
        assert "There is no snapshot 'nowhere.hdf5'" in said and "unsuccessfully" in said, said
        assert "No output name" in run(REPO / binary, "demo.hdf5", code=1)


def short_help():
    snapshot()
    for binary in ("PS-DTFE", "DTFE"):
        text = run(REPO / binary, "-h")
        wide = [w for w in text.splitlines()[2:] if len(w) > 80]
        assert not wide, wide
        options = re.split(r"^  (?=-)", text, flags=re.M)[1:]
        long = [o for o in options if len(o.split("\n\n")[0].strip().splitlines()) > 1 and "--field" not in o]
        assert not long, long


def stack():
    snapshot()
    args = (LAMINA, "stack", "--combined", "demo.hdf5", "--mpc-unit", 1, "--cache", "cache", "--grid", 12, "--method", "exact", "--no-voids")
    short, whole = run(*args, "-o", "s1"), run(*args, "-o", "s2", "--verbose")
    file = [re.sub(r"^.{19}  ", "", w) for w in (TMP / "s1/stack.log").read_text().splitlines()]
    steps = re.findall(r"^slices (\d+)/12", short, re.M)
    assert steps == [str(i + 1) for i in range(12)] and "peak memory" in short and "max streams" not in short, short
    assert "max streams" in whole and any("max streams" in w for w in file) and any("the sweep's peak memory" in w for w in file), (whole, file)
    for f in ("density.f32", "streams.u16", "caustic.u8", "done.u8"):
        assert (TMP / "s1" / f).read_bytes() == (TMP / "s2" / f).read_bytes(), f


def twin():
    snapshot()
    args = ("--sim", "custom", "--box", 20, "--particles", 16, "--seed", 5, "--code", "pm", "--pm-steps", 3, "--redshifts", 0,
            "--monofonic", stand_in(TMP / "monofonIC"))
    short, whole = run(LAMINA, "twin", "t1", *args), run(LAMINA, "twin", "t2", *args, "--verbose")
    file = (TMP / "t1/pm/run.log").read_text()
    assert len(re.findall(r"^  pm: step \d of \d, a = ", short, re.M)) >= 3 and re.search(r"done; snapshots in \S+, peak memory [\d.]+ GB$", short, re.M), short
    for inner in ("transforms", "ICs read in"):
        assert inner not in short and inner in whole and inner in file, (inner, short, file)
    assert (TMP / "t1/output/snapshot_000.hdf5").exists()
    plan = run(LAMINA, "twin", "t3", *args, "--w0", -0.7, "--plan")
    assert plan.startswith("lamina twin: custom ") and "growth as in LCDM" in plan and not (TMP / "t3").exists(), plan


def box_set():
    snapshot()
    args = ("box-set", "set", "--boxes", 1, "--box", 20, "--particles", 16, "--grid", 32, "--pm-steps", 3, "--smooth-mpc", 6)
    assert run(LAMINA, *args, "--plan").startswith("lamina box-set: 1 box of ")     # (the app leaves this line out)
    said = run(LAMINA, *args, "--min-free-gb", 0, "--monofonic", stand_in(TMP / "monofonIC"))
    logs = {f.name: f.read_text() for f in (TMP / "set/box-1001/logs").iterdir()}
    everything = "".join(logs.values())
    assert "  pm: step 1 of " in said and "RUNNING:" not in said and "\n\n" not in said and said.count("peak memory") == 1, said
    assert "RUNNING:" in everything and "transforms" in everything and INSIDES.search(everything), sorted(logs)


FIELDS = ("--field", "density_a", "velocity_a", "divergence_a")
check("PS-DTFE: the short and the whole log, the same grids and the same record", lambda: program("PS-DTFE", *FIELDS, "--partition", 2, 2, 2))
check("DTFE: the short and the whole log, the same grids and the same record", lambda: program("DTFE", *FIELDS))
check("DTFE, sampled: the same", lambda: program("DTFE", "--field", "density_a", "--sampled"))
check("cells the tessellation does not cover: a warning with their number", not_covered)
check("a sweep, a store or a file that is not used, a checkpoint replaced: the short log says so", not_as_asked)
check("the files of the streams are among those written", streams_written)
check("LAMINA_VERBOSE of another value: the short log; a large budget in digits", levels)
check("PS-DTFE: the short log says how many points there were, and that the tessellation was loaded", points_and_cache)
check("a snapshot that is not there: the error names it", errors)
check("-h: one line per option", short_help)
check("lamina stack: the slices on the screen, the details in stack.log", stack)
check("lamina twin: the steps on the screen, the details in pm/run.log", twin)
check("lamina box-set: the steps on the screen, its programs' whole logs in the box's folder", box_set)
raise SystemExit(summary())
