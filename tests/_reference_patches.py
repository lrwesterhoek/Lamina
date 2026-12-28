"""Where what a job runs leaves the launcher's Python on purpose, applied to the frozen reference (tests/reference/gui) by
the suites that compare against it, so each such change is made once and named here. Only what reaches a run counts: the
commands, the settings, and whether a job may start (any message of level 'error'; the words of a message are the app's
own: _app_golden.py)."""
import dataclasses
import json
import os
import re
from pathlib import Path

from _harness import REPO

import runspec as rs
import runspec_plot as rp

CACHE = None


def apply(tmp):
    """Patch the reference: call once, after importing runspec / runspec_plot. Sets LAMINA_ANALYSIS_CACHE (the analysis cache
    both sides then name) to a folder under 'tmp' unless the suite set one."""
    global CACHE
    if getattr(rs, "_lamina_patched", False):
        return
    rs._lamina_patched = True
    CACHE = Path(os.environ.get("LAMINA_ANALYSIS_CACHE") or Path(tmp) / "analysis cache")   # (a suite's own one kept)
    os.environ["LAMINA_ANALYSIS_CACHE"] = str(CACHE)
    rs.VOID_HALO_OPTS = tuple(_opt("voidhalos", o) for o in rs.VOID_HALO_OPTS)
    rs.FIGURE_SETS = tuple(sorted((_figure_set(fs) for fs in rs.FIGURE_SETS), key=lambda fs: ORDER.index(fs.key)))
    rs.FIGURE_SET.clear()
    rs.FIGURE_SET.update({fs.key: fs for fs in rs.FIGURE_SETS})
    rp.PlotSpec.steps = lambda spec: [_figures_step(spec, _core_step(spec, _maps_step(spec, _voidcat_step(spec, st)))) for st in _py_steps(_with_effect(spec))]
    rp.PlotSpec._set_args = _set_args
    rp.PlotSpec._clean_args = _clean_args
    rp.PlotSpec.problems = _problems
    apply_force()
    apply_stack_memory()
    apply_binary_ps()
    apply_input_problems()
    apply_pipeline()
    apply_data()
    apply_quality()
    apply_names()
    apply_own_file()


def home_place(new, old):
    """The folder in the home folder: the older name where only that is there."""
    home = Path.home()
    return home / (old if (home / old).is_dir() and not (home / new).is_dir() else new)


def apply_names():
    """New folders carry the name Lamina: one's own files go to ~/Lamina/Own files without a data folder, an exact zoom's to
    lamina-zoom-*. A duration is written as in the app's estimates: 1 h 12 min, 3 min 07 s."""
    import results
    import runspec_custom as rc
    short = results.format_duration
    results.format_duration = lambda sec: re.sub(r"h\b", " h", re.sub(r"m\b", " min", re.sub(r"s\b", " s", short(sec))))
    if getattr(rs, "_lamina_names", False):
        return
    rs._lamina_names = True
    old, new = str(rs.CUSTOM_OUT_DEFAULT), home_place("Lamina/Own files", "DTFE-output")
    rs.CUSTOM_OUT_DEFAULT = rc.CUSTOM_OUT_DEFAULT = new
    init = rc.CustomSpec.__init__
    init.__defaults__ = tuple(str(new) if v == old else v for v in init.__defaults__)
    rs._ZOOM_ROOT = re.compile(r"/(lamina|dtfe)-zoom-[^/\s]*/zoom(\s|$)")


def apply_own_file():
    """A job on a file of one's own starts as a Grids job does (its grid, its fields, the caustics) and has the steps after a
    simulation's run too: 'lamina run after', in 3D, without the parts that need the whole periodic box where it has none. (A new
    one leaves the average of the streams' own gradients out as the drivers do; the launcher's settings go on writing them.)"""
    import inspect

    import runspec_custom as rc
    Spec = rc.CustomSpec
    if getattr(Spec, "_lamina_own_file", False):
        return
    Spec._lamina_own_file = True
    apply_split_log()
    start, steps = rs.RunSpec(), Spec.steps
    names = list(inspect.signature(Spec.__init__).parameters)[1:]
    values = dict(zip(names, Spec.__init__.__defaults__, strict=True))
    values.update(grid=start.grid, fields=list(start.fields), caustics=start.caustics)
    Spec.__init__.__defaults__ = tuple(values.values())

    def app_steps(self):
        out = steps(self)
        if self.dim != 3:
            return out
        ps = self.estimator == "ps"
        part = ps and bool(self.window)
        copies = ("--coarse-copies", "--fast-read-copies", "--keep-free-gb")
        if self.grid >= 512 and not part and not any(o in out[-1].argv for o in copies):
            # the run makes the copies that this step would make of its grids
            out[-1].argv.extend(["--coarse-copies", "512", "256"] if ps else [])
            out[-1].argv.extend(["--fast-read-copies", "main", "--keep-free-gb", "100"])
        env = {} if self.periodic and not part else {"MEAN_FIELD_GRIDS": "0", "MEAN_FIELD_EXTRA": "", "TNG_FIELDS": "", "EXPLORE_TABLES": ""}
        env["GRID_SIZE"] = "0" if part else str(self.grid)
        env.update({"VOIDS": "0"} if part else {})
        env["FIELDS"] = " ".join(self.fields if ps else rs.dtfe_fields(self.fields))
        return [*out, rs.Step("extra grids and copies", [str(rs.LAMINA), "run", "after", self.estimator, str(self.output_root())],
                              env, after=out[-1].label)]
    Spec.steps = app_steps


def apply_split_log():
    """... and its log: DTFE and PS-DTFE write two logs in one stream (LAMINA_SPLIT_LOG): 'lamina split-log' in the place of tee puts the whole one
    in the file and shows the short one."""
    export_line = rs._export_line

    def piped(st, log):
        run = rs.shell(st.argv, st.env) + " 2>&1 | "
        if not re.match(r"(PS-)?DTFE", Path(st.argv[0]).name):
            return run + "tee " + rs._q(log)
        return "LAMINA_SPLIT_LOG=1 " + run + rs.shell([str(rs.LAMINA), "split-log", log], {})
    rs.Step.line = lambda st: piped(st, st.tee) if st.tee else rs.shell(st.argv, st.env)
    rs._export_line = lambda st, mark="": export_line(st, mark).replace(rs.shell(st.argv, st.env) + " 2>&1 | tee " + rs._q(st.tee + ".partial"), piped(st, st.tee + ".partial"))


def apply_quality():
    """No job has a choice of its devices beside the Advanced one: an exact deposit in single precision stays on the CPU, and a
    slice stack gets the Device alone, as its share of the partitions. A saved 'favor' changes nothing."""
    if getattr(rs, "_lamina_quality", False):
        return
    rs._lamina_quality = True
    advanced, memory_key, stack = rs.apply_advanced, rs._memory_key, rs.RunSpec.stack_command
    rs.job_favor = lambda spec: "accuracy"
    rs.apply_advanced = lambda mode, spec: dataclasses.replace(advanced(mode, spec), favor="")
    rs._memory_key = lambda spec, ignore: memory_key(spec, (*ignore, "favor"))

    def stack_command(self, snap):
        argv, env = stack(self, snap)
        if "--favor" in argv:
            i = argv.index("--favor")
            argv[i:i + 2] = [] if argv[i + 1] == "accuracy" or "--gpu-share" in argv else ["--gpu-share", "0.4"]
        return argv, env
    rs.RunSpec.stack_command = stack_command


def apply_stack_memory():
    """A stack's slices per run follow the memory budget and the free memory (LAMINA_FREE_GB, set by the suites), as
    'lamina stack' takes them, and one run makes it only where the particles and 32 planes fit in the memory. Memory is
    in the computer's own GB (2^30 bytes)."""
    if getattr(rs, "_lamina_stack_memory", False):
        return
    rs._lamina_stack_memory = True
    sweeps = rs.RunSpec.stack_sweeps
    gib = 2 ** 30

    def budget(self):
        return gib * (rs.job_memory_budget(self) or float(os.environ.get("LAMINA_MEM_BUDGET_GB") or 0))

    def stack_slices_per_run(self):
        per_slice = self.grid ** 2 * ((rs.STACK_CELL_BYTES["density"]
                                       + sum(rs.STACK_CELL_BYTES[n] for n in self.stack_fields if n != "density")) * 1.25
                                      + (12 if "velocity" in self.stack_fields else 4))
        free = os.environ.get("LAMINA_FREE_GB")
        room = [rs.STACK_MEMORY_SHARE * rs.machine_ram_gb() * 1e9,
                0.75 * (float(free) * gib if free else rs.memory_status()["free_gb"] * 1e9), budget(self) or float("inf")]
        return max(1, min(rs.STACK_MAX_SLICES_PER_RUN, self.grid, int(min(room) // per_slice)))

    def particles(self):
        import h5py
        for n in self.snapshots:
            try:
                with h5py.File(self.sim_path() / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5", "r") as h:
                    return int(h["Header"].attrs["NumPart_Total"][1])
            except (OSError, KeyError):
                pass
        return rs.TNG_DM_PER_SIDE.get(self.sim.removesuffix("-Dark"), 0) ** 3

    def stack_sweeps(self):
        room = budget(self) or 0.7 * rs.machine_ram_gb() * 1e9
        return sweeps(self) and 76 * particles(self) + 32 * 18 * self.grid ** 2 <= room
    rs.RunSpec.stack_slices_per_run, rs.RunSpec.stack_sweeps = stack_slices_per_run, stack_sweeps
    refusal = rs._refusal                    # (a stack made in one run has no concurrent triangulations)
    rs._refusal = lambda spec, key, value, deposit: (
        "the stack is made in one run" if key == "max_concurrent" and getattr(spec, "output", "grids") == "stack" and spec.stack_sweeps()
        else refusal(spec, key, value, deposit))


def apply_force():
    """'Start over' also runs a snapshot that is up to date again (FORCE=1 right after the resume knob; the up-to-date
    check came with lamina run, after the launcher). Alone for the job suites, which patch nothing else."""
    if getattr(rs, "_lamina_force", False):
        return
    rs._lamina_force = True
    py_ps_env, py_command = rs.ps_run_env, rs.RunSpec.command
    rs.ps_run_env = lambda spec: _with_force(py_ps_env(spec), spec.start_over)

    def command(self):
        argv, env = py_command(self)
        return argv, _with_force(env, self.start_over)
    rs.RunSpec.command = command


NO_POSITIONS = "no initial positions for snapshot "


def _input_problems(sim_path, snaps, estimator, precision):
    """What stops a run at its start: its program is not built, or its snapshots have no initial positions."""
    import h5py
    name = "PS-DTFE" if estimator == "ps" else "DTFE"
    if precision == "single" and not (rs.REPO_ROOT / name).is_file():
        return [("error", f"{name} is not built")]
    for n in sorted(set(snaps)) if estimator == "ps" and not (sim_path / "combined_ics.hdf5").is_file() else []:
        try:
            with h5py.File(sim_path / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5", "r") as h:
                if not any("InitialCoordinates" in h[g] for g in h if g.startswith("PartType")):
                    return [("error", f"{NO_POSITIONS}{n}")]
        except OSError:
            pass
    return []


def apply_input_problems():
    """A Grids job does not start where the program is not built or a snapshot has no initial positions."""
    if getattr(rs, "_lamina_input_problems", False):
        return
    rs._lamina_input_problems = True
    py = rs.RunSpec.problems

    def problems(self):
        known = rs.root_ok(self.data_root) and self.sim
        return py(self) + _input_problems(self.sim_path() if known else Path("/nonexistent"), self.snapshots, self.estimator,
                                          "" if self.is_stack() else rs.job_precision(self))
    rs.RunSpec.problems = problems


def apply_pipeline():
    """The Pipeline's count is the pipeline's own: the settings of each run log compared with the job's, Start over taken as
    a recompute, and each snapshot of an adaptive job at its planned size. An adaptive job asks for a memory check only where it
    computes something. A simulation without merged snapshots gets no figures; one that is not on this computer keeps its steps
    (a script for another computer)."""
    import subprocess

    import runspec_pipeline as rpl
    Spec = rpl.PipelineSpec
    if getattr(Spec, "_lamina_pipeline", False):
        return
    Spec._lamina_pipeline = True
    py_stale, py_problems, py_steps = Spec.stale, Spec.problems, Spec.steps

    def planned(self):
        return self.adaptive and self.plan_key == self.memory_key()

    def computed(self, sim, nu, snaps):
        """Those of the snapshots that the pipeline's dry run would hand to run_ps_dtfe.sh."""
        argv, env = self.command()
        env.update({"SIMS": sim, "NU": str(nu), "SNAPS": " ".join(map(str, snaps)), "DRY_RUN": "1"})
        pr = subprocess.run(argv, env={**os.environ, "LAMINA_REPO": str(REPO), **env}, capture_output=True, text=True)
        runs = [ln.split() for ln in pr.stdout.splitlines() if ln.startswith("+ env ")]
        return {int(w) for ln in runs for w in ln[ln.index("-g") + 2:]} if pr.returncode == 0 else set()

    def stale(self, sim, nu=None):
        if nu is None and planned(self):
            _, total = py_stale(self, sim)
            at = {n: self.planned_nu(sim, n) or self.nu for n in snapshots(self, sim)}
            return [n for n in at if n in self.stale(sim, at[n])[0]], total
        nu = nu or self.nu
        todo, total = py_stale(self, sim, nu)
        if self.start_over:
            return snapshots(self, sim), total
        kept = [n for n in snapshots(self, sim) if n not in todo]
        more = computed(self, sim, nu, kept) if kept else set()
        return [n for n in snapshots(self, sim) if n in todo or n in more], total

    def snapshots(self, sim):
        files = sorted(rs.sim_dir(sim, self.data_root).glob("snapdir_*/combined_[0-9][0-9][0-9].hdf5"))
        return [int(f.stem.split("_")[1]) for f in files]

    def drawn(self, sim):
        return not rs.sim_dir(sim, self.data_root).is_dir() or bool(snapshots(self, sim))

    def problems(self):
        out = [tuple(p) for p in py_problems(self)
               if not p[1].startswith(("a centre differing from an existing plane", "adaptive plane size: "))]
        unplanned = computes = False
        for sim in self.sims:
            if not rs.sim_dir(sim, self.data_root).is_dir():
                continue
            todo = self.stale(sim)[0]
            computes = computes or bool(todo)
            unplanned = unplanned or self.adaptive and any(not self.planned_nu(sim, n) for n in todo)
            out += _input_problems(rs.sim_dir(sim, self.data_root), todo, "ps", "")
        out += _input_problems(Path("/nonexistent"), [], "ps", rs.job_precision(self))
        if unplanned or self.adaptive and computes and not planned(self):
            out.append(("error", "no memory check of these settings"))
        return out

    def steps(self):
        out = py_steps(self)
        if not self.render or self.plan_only:
            return out
        if not planned(self) or not any(self.plan.get(sim) for sim in self.sims):
            return out[:1] + [step for sim, step in zip(self.sims, out[1:], strict=True) if drawn(self, sim)]
        by_sim = []                                    # a simulation without a plan: its figures alone
        for sim in self.sims:
            n = 2 * len(self.adaptive_groups(sim))
            by_sim += out[:n] or [self._render_step(sim, self.nu, None)] * drawn(self, sim)
            out = out[n:]
        return by_sim
    Spec.stale, Spec.problems, Spec.steps = stale, problems, steps


def apply_data():
    """The Data job downloads what is missing: no download of a snapshot, a group catalogue or the initial conditions whose
    files are all there (as many chunks as the first one's header names, each of them readable), and no word of the API key,
    wget or the simulation's name in a job without a download. The chunks of a full-physics run are deleted with the gas and
    stars that the merge leaves out, as the page says."""
    import runspec_data as rd
    if getattr(rs, "_lamina_data", False):
        return
    rs._lamina_data = True
    steps, problems = rd.DataSpec.steps, rd.DataSpec.problems

    def whole(folder, prefix, count):
        import h5py
        files = sorted(folder.glob(prefix + "*.hdf5"))
        try:
            of = None
            for p in files:
                with h5py.File(p, "r") as h:
                    of = of or int(h["Header"].attrs[count])
            return bool(of) and len(files) >= of
        except (OSError, KeyError):
            return False

    def app_steps(self):
        sp, out, dropped = self.sim_path(), [], set()
        there = {"snapshots": lambda n: whole(sp / f"snapdir_{n:03d}", f"snap_{n:03d}.", "NumFilesPerSnapshot"),
                 "group catalogues": lambda n: whole(sp / f"groups_{n:03d}", f"fof_subhalo_tab_{n:03d}.", "NumFiles")}
        for st in steps(self):
            for what, is_there in there.items():
                if st.label.startswith(f"download {what}"):
                    snaps = st.label.removeprefix(f"download {what}").split()
                    left = [n for n in snaps if not is_there(int(n))]
                    label = f"download {what} {' '.join(left)}" if left else ""
                    dropped.add((st.label, label))
                    st = dataclasses.replace(st, label=label, argv=st.argv[:len(st.argv) - len(snaps)] + left)
            if st.label.startswith("merge snapshots ") and "--delete-chunks" in st.argv and not self.sim.endswith("-Dark"):
                st = dataclasses.replace(st, argv=[*st.argv, "--drop-other-types"])
            if st.label == "download initial conditions" and any(_opens(sp / f) for f in ("ics.hdf5", "snap_ics.hdf5")):
                dropped.add((st.label, ""))
                continue
            if st.label:
                out.append(dataclasses.replace(st, after=dict(dropped).get(st.after, st.after)))
        return out

    def app_problems(self):
        out = problems(self)
        if any(st.label.startswith("download ") for st in self.steps()):
            return out
        return [p for p in out if "API key" not in p[1] and "wget" not in p[1] and "not a TNG run" not in p[1]]
    size = rd.DataSpec.download_bytes

    def app_bytes(self):
        """... and the chunks that are missing of a snapshot that has some, and the initial conditions: 32 bytes a particle."""
        import h5py
        raw, merged = size(self)
        for n in set(self.snapshots) if self.download_snapshots else ():
            files = sorted((self.sim_path() / f"snapdir_{n:03d}").glob(f"snap_{n:03d}.*.hdf5"))
            if files and _opens(files[0]) and not rd.snapshot_state(self.sim_path(), n)["merged"]:
                with h5py.File(files[0], "r") as h:
                    of = int(h["Header"].attrs["NumFilesPerSnapshot"])
                raw += int((rs.dm_particles(self.sim) or 0) * rs.RAW_BYTES_PER_PARTICLE * max(of - len(files), 0) / of)
        if (self.download_ics or self.convert_ics) and not rd.sim_state(self.sim_path())["ics_converted"]:
            ics = (rs.dm_particles(self.sim) or 0) * 32
            raw += ics * (self.download_ics and not any(_opens(self.sim_path() / f) for f in ("ics.hdf5", "snap_ics.hdf5")))
            merged += ics * self.convert_ics
        return raw, merged
    rd.DataSpec.steps, rd.DataSpec.problems, rd.DataSpec.download_bytes = app_steps, app_problems, app_bytes


def _opens(path):
    import h5py
    try:
        h5py.File(path, "r").close()
        return True
    except OSError:
        return False


def apply_binary_ps():
    """PS-DTFE also takes a binary Gadget snapshot, whose initial positions come from a file of their own (it reads the
    particle IDs of either format since Quijote's snapshots; before, only HDF5's)."""
    import runspec_custom as rc
    if getattr(rc, "_lamina_binary_ps", False):
        return
    rc._lamina_binary_ps = True
    py = rc.CustomSpec.problems

    def problems(self):
        out = [tuple(p) for p in py(self)]
        if self.input_type != 101:
            return out
        out = [p for p in out if not p[1].startswith("the phase-space estimator needs a Gadget HDF5 snapshot")]
        if self.estimator == "ps" and Path(self.input_file).expanduser().is_file():
            if self.lagrangian == "file" or self.lagrangian == "separate" and not (
                    self.lagrangian_file and Path(self.lagrangian_file).expanduser().is_file()):
                out.append(("error", "no file of initial positions"))
        return out
    rc.CustomSpec.problems = problems


def _with_force(env, start_over):
    if not start_over or "FORCE" in env:
        return env
    out = {}
    for k, v in env.items():
        out[k] = v
        if k.endswith("_RESUME"):
            out["FORCE"] = "1"
    return out


# The 'voidcat' set runs lamina voids into lamina's cache, LAMINA_CACHE_DIR/voids (lamina's own catalogue, the Runs tab's
# Make missing files…) instead of the launcher's void_cache.py, which built the old Python catalogue nothing reads
# any more. The core figures and the standard-DTFE series go into a folder of their grids.
# The sets stand under headings, and run in that order.
ORDER = [s["key"] for s in json.loads((REPO / "src" / "analysis" / "figure_sets.json").read_text("utf-8"))["sets"]]
FIGURE_SET = {"voidcat": dict(script="lamina voids"), **{key: dict(output="<sim>/<grids>/slices") for key in ("fields", "series")}, "core": dict(output="<sim>/<grids>/<analysis>")}
# The Plots tab's options the app has otherwise: the publication panels a list of ticks, whose 'sheet' goes with one PNG
# per panel only; a box that holds halo tracking's two million particles; what is on disk chosen from a list, not typed.
FIGURE_OPT = {("panels", "panels"): dict(kind="multi", choices=("density", "sheet", "streams")),
              ("pointeval", "fields"): dict(kind="multi", choices=("density", "streams", "speed", "dispTrace", "dispMag", "velDiv", "velShear",
                                                                   "velVort", "denGradMag")),
              ("halotrack", "max_particles"): dict(limits=(1, 2_000_000_000)),
              **{at: dict(kind=kind) for kind, ats in {
                  "snapshot": (("voidtrack", "ref"), ("halotrack", "ref"), ("voidfate", "ref_snap"), ("voidbasins", "ref_snap")),
                  "snapshots": (("voidpairs", "other_snaps"),), "simulation": (("voidbasins", "beside"), ("voidpairs", "other")), "sims": (("crossbox", "sims"),),
                  "run": (("antihalos", "twin"), ("antihalos", "mirror")), "box_set": (("boxset", "folder"),),
                  "file": (("voidbasins", "table"), ("antihalos", "voids"), ("antihalos", "table"))}.items() for at in ats}}
_py_steps, _py_problems, _py_set_args, _py_clean_args = rp.PlotSpec.steps, rp.PlotSpec.problems, rp.PlotSpec._set_args, rp.PlotSpec._clean_args


def _opt(set_key, o):
    return dataclasses.replace(o, **FIGURE_OPT.get((set_key, o.key), {}))


# The field maps are one set with the fields to tick; the job of an older version has no such list and runs as it did.
FIELD_MAPS = ("density", "streams", "speed", "velocity", "divergence", "shear", "dispersion", "dispersion_tensor")


def _figure_set(fs):
    opts = tuple(_opt(fs.key, o) for o in fs.opts)
    if fs.key == "fields":
        opts += (dataclasses.replace(opts[0], key="maps", kind="multi", default="density,streams,speed,dispersion,dispersion_tensor", choices=FIELD_MAPS),)
    return dataclasses.replace(fs, **{**FIGURE_SET.get(fs.key, {}), "opts": opts})


def _maps_step(spec, st):
    """The ticked field maps of the grids: without the hi-res slice's, which are a set of their own."""
    if "maps" not in spec.options.get("fields", {}) or not st.argv[1].endswith("plot_PS_DTFE.py"):
        return st
    argv = [w for w in st.argv if w not in ("--pointeval-only", "--raw")]
    return dataclasses.replace(st, argv=argv + ["--maps", *(rs.words(spec.opt("fields", "maps")) or FIELD_MAPS)])


def _with_effect(spec):
    """The job as the launcher's steps take it: without the sheet where the script has none, and no list for all of them;
    particles in one void only where voids are followed by their particles."""
    if spec.opt("voidtrack", "link") != "particles":
        spec = dataclasses.replace(spec, options={**spec.options, "voidtrack": {**spec.options.get("voidtrack", {}), "exclusive": False}})
    names = rs.words(spec.opt("panels", "panels"))
    if spec.opt("panels", "image"):
        return spec
    names = [n for n in names if n != "sheet"]
    mine = {**spec.options.get("panels", {}), "panels": "" if names == ["density", "streams"] else " ".join(names)}
    return dataclasses.replace(spec, options={**spec.options, "panels": mine})


def _set_args(spec, key):
    """Satellite orbits' host radius goes to its script too (the launcher left it out as the void sets' radius)."""
    radius = spec.opt(key, "radius") if key == "satellites" else "m200m"
    return (["--radius", str(radius)] if radius != "m200m" else []) + _py_set_args(spec, key)


def _clean_args(spec, key, snaps):
    """One of the two runs may have a name of its own, the other keeps its usual one."""
    a = _py_clean_args(spec, key, snaps)
    names = [spec._text(key, "label_a"), spec._text(key, "label_b")] if key == "voidpairs" else []
    return a + ["--labels", *names] if any(names) and "--labels" not in a else a


def _figures_step(spec, st):
    """The figures folder reaches every script, in LAMINA_FIGURES_ROOT (the launcher gave it to seven of them as an option)."""
    if Path(spec.figures_root) == rp.FIGURES_ROOT:
        return st
    argv = list(st.argv)
    for flag in ("--figures-root", "--out"):
        if flag in argv:
            del argv[argv.index(flag):argv.index(flag) + 2]
    env = {**st.env, "LAMINA_FIGURES_ROOT": str(Path(spec.figures_root))}
    if "LAMINA_VOID_GATE" in env:
        env["LAMINA_VOID_GATE"] = env.pop("LAMINA_VOID_GATE")            # (after it)
    return dataclasses.replace(st, argv=argv, env=env)


def _voidcat_step(spec, st):
    a = st.argv
    if len(a) < 3 or a[1] != str(rs.REPO_ROOT / "python" / "lamina voids"):
        return st
    opt = {a[i]: a[i + 1] for i in range(3, len(a) - 1) if a[i].startswith("--")}
    sd = Path(spec.sim_path()) / f"snapdir_{int(opt['--snap']):03d}"
    argv = [str(REPO / "lamina"), "voids"]
    argv += [str(sd / opt["--prefix"])] if "--prefix" in opt else [str(sd), "--estimator", opt["--estimator"]]
    return dataclasses.replace(st, argv=argv + ["--cache-dir", str(Path(os.environ["LAMINA_CACHE_DIR"]) / "voids")])


def _problems(spec):
    """The boxes' common smoothing is always in Mpc, so it is no second one beside the tab's cells. What a set needs on disk
    never stops a job, and the app says it in its own words."""
    out = []
    for kind, text in _py_problems(_with_effect(spec)):
        if text.startswith("the smoothing is given in cells and in Mpc ("):
            names = text[text.index("(") + 1:text.rindex("): use one")].split(", ")
            names = [n for n in names if n != rs.FIGURE_SET["crossbox"].title]
            if not names:
                continue
            text = f"the smoothing is given in cells and in Mpc ({', '.join(names)}): use one"
        if text.startswith("not in this checkout: "):
            names = [n for n in text[len("not in this checkout: "):].split(", ") if n != "lamina voids"]
            if not names:
                continue
            text = "not in this checkout: " + ", ".join(names)
        out.append((kind, text))
    if not any(kind == "error" and ("no simulation" in text or "not found under" in text or "data root" in text or "no figure sets" in text)
               for kind, text in out):
        out += [("later", "no grid of the ticked fields")] if "fields" in spec.sets and _maps_gone(spec) else []
        out += [("later", "not found") for fs in rs.FIGURE_SETS if fs.key in spec.sets for o in fs.opts if _gone(spec, fs.key, o)]
    return out


def _core_step(spec, st):
    """The core figures take the ticked snapshots in every mode, and the tab's estimator and prefix."""
    if not st.argv[1].endswith("analyze.py"):
        return st
    argv = st.argv[:3] + (["--snaps", *(f"{n:03d}" for n in sorted(spec.snapshots))] if spec.snapshots else [])
    argv += (["--estimator", spec.method] if spec.method != "auto" else []) + (["--prefix", spec.prefix] if spec.prefix else [])
    return dataclasses.replace(st, argv=argv + (st.argv[st.argv.index("--only"):] if "--only" in st.argv else []))


def _maps_gone(spec):
    """Whether the snapshots' grids hold none of the fields ticked for the maps."""
    ticked, there = set(rs.words(str(spec.options.get("fields", {}).get("maps", "")))), set()
    dirs = [Path(spec.sim_path()) / f"snapdir_{n:03d}" for n in spec.snapshots] or list(Path(spec.sim_path()).glob("snapdir_*"))
    for sd in dirs:
        if not ticked or not rs.has_grids(sd, spec.method, spec.prefix):
            continue
        ps = spec._snap_estimator(int(sd.name[8:])) == "ps"
        root = spec.prefix or ("ps_output" if ps else "output")
        have = lambda suffix: any((sd / f"{root}.{a}{suffix}").exists() for a in ("a_", ""))      # noqa: E731, B023
        vel = have("vel")
        there |= {k for k, on in {"density": have("den"), "velocity": vel, "speed": vel, "divergence": ps and vel or have("velDiv"),
                                  "shear": ps and vel or have("velShear"), "streams": ps and have("streams"), "dispersion": ps and have("velDisp"),
                                  "dispersion_tensor": ps and have("velDispTensor")}.items() if on}
    return bool(there) and not ticked & there


def _gone(spec, key, o):
    """Whether a simulation, folder or file chosen in a set is not there: the job waits for it."""
    chosen, there = str(spec.opt(key, o.key)).strip(), lambda sim: rs.sim_dir(sim, spec.data_root).is_dir()
    if not chosen or (key in ("voidbasins", "antihalos") and spec.opt(key, "table").strip() and o.key != "table"):
        return o.kind == "sims" and not chosen
    if o.kind == "sims" and chosen == o.default:
        return False
    path = Path(chosen).expanduser()
    return {"simulation": lambda: not there(chosen), "sims": lambda: not all(map(there, rs.words(chosen))), "file": lambda: not path.is_file(),
            "run": lambda: not (path.exists() or there(chosen)), "box_set": lambda: not (path.exists() or there(chosen))}.get(o.kind, lambda: False)()


def apply_app(app_module):
    """The reference window's number boxes take the limits of FIGURE_OPT above, and a job that only lacks initial positions can
    be queued (one before it can download them): call once, after importing app."""
    mw = app_module.MainWindow
    if getattr(mw, "_lamina_patched", False):
        return
    mw._lamina_patched = True
    refresh, figure_page = mw.refresh, mw._figure_page

    def _refresh(self):
        refresh(self)
        said = [self.checks.item(k).text() for k in range(self.checks.count())]
        stops = [t for t in said if t.startswith((app_module.CHECK_ICON["error"], app_module.CHECK_ICON["hint"]))]
        if stops and all(NO_POSITIONS in t for t in stops):
            self.queue_btn.setEnabled(True)

    def _figure_page(self, fs):
        from PySide6.QtCore import QSignalBlocker
        page = figure_page(self, fs)
        for o in fs.opts:
            if o.kind == "int" and o.limits:
                w = self.opt_widgets[(fs.key, o.key)][1]
                with QSignalBlocker(w):
                    w.setRange(*o.limits)
        return page

    mw.refresh, mw._figure_page = _refresh, _figure_page


def apply_setup(setup_module):
    """Setup proposes ~/Lamina for the data, ~/DTFE-data where only that is there."""
    dlg = setup_module.SetupDialog
    if getattr(dlg, "_lamina_patched", False):
        return
    dlg._lamina_patched = True
    apply_names()
    init = dlg.__init__

    def __init__(self, *a, **k):
        init(self, *a, **k)
        if self.root.text() == str(Path.home() / "DTFE-data"):
            self.root.setText(str(home_place("Lamina", "DTFE-data")))
    dlg.__init__ = __init__
