"""Job specifications behind the DTFE / PS-DTFE GUI (app.py)."""
# PipelineSpec, PlotSpec, DataSpec and CustomSpec, with the helpers only they use, live in runspec_pipeline.py,
# runspec_plot.py, runspec_data.py and runspec_custom.py; imported back below (before JOB_KINDS), so every
# runspec.<name> still works.

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]   # (frozen copy under tests/reference/gui)
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from dtfelib.cli import FIGURES_ROOT, find_sims  # noqa: E402  (after the path fix-up)
from dtfelib.cli import sim_dir as _cli_sim_dir  # noqa: E402
from dtfelib import config  # noqa: E402  (python/dtfelib/config.py: only dtfelib.cli at import; its h5py is lazy)

PS_SCRIPT = REPO_ROOT / "scripts" / "run_ps_dtfe.sh"
DTFE_SCRIPT = REPO_ROOT / "scripts" / "run_dtfe.sh"
PIPELINE_SCRIPT = REPO_ROOT / "scripts" / "run_ps_pipeline.sh"
LAMINA = REPO_ROOT / "lamina"         # the analysis program: 'lamina stack' (a Grids job's slice stacks, OUTPUTS),
                                      # 'lamina columns' (their column copies), 'lamina merge' (the Data tab's merges)
PLOT_DIR = REPO_ROOT / "python" / "plot"
# FIGURES_ROOT (dtfelib.cli, = config.LOCAL_FIGURES_ROOT): DTFE_FIGURES_ROOT, else python/figures
LEGACY_FIGURES_ROOT = REPO_ROOT / "python" / "figures"     # an earlier default, saved verbatim in specs


def _current_figures_root(d: dict) -> dict:
    """A saved spec's figures_root with the OLD default (python/figures, stored as a plain path because the
    field saved the default it showed) read as the current default: settings and queued jobs saved with it
    would otherwise keep writing into the repo."""
    root = d.get("figures_root")
    if root and Path(root) == LEGACY_FIGURES_ROOT:
        d = dict(d, figures_root=str(FIGURES_ROOT))
    return d
# The data root is the launcher's own field (its setup asks for it; every job gets it as DTFE_DATA_ROOT). A new job
# starts at DTFE_DATA_ROOT when the launcher was started with one, else at none: an empty root is no folder at all
# (never the working directory), so nothing is found under it and every job refuses to run until one is chosen.
_NO_ROOT = Path("/nonexistent-data-root")       # what sim_dir() puts an empty root's simulations under


def default_data_root() -> str:
    """A new job's data root: $DTFE_DATA_ROOT, else '' (none chosen yet). Read at call time."""
    return os.environ.get("DTFE_DATA_ROOT", "")


def root_ok(data_root) -> bool:
    """Whether 'data_root' names an existing folder ('' names none: Path('') would be the working directory)."""
    return bool(str(data_root).strip()) and Path(data_root).expanduser().is_dir()


def sim_dir(sim: str, data_root) -> Path:
    """dtfelib.cli.sim_dir under the launcher's data root 'data_root' only (never $DTFE_DATA_ROOT behind the
    field's back): an empty one puts the simulation under a folder that does not exist."""
    return _cli_sim_dir(sim, Path(data_root).expanduser() if str(data_root).strip() else _NO_ROOT)


ANALYSIS_PACKAGES = ("numpy", "scipy", "h5py", "matplotlib")


def _has_packages(python: str) -> bool:
    """Whether 'python' finds the analysis packages (located, not imported: a few tens of ms)."""
    code = ("import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in %r) else 1)"
            % (ANALYSIS_PACKAGES,))
    try:
        return subprocess.run([python, "-c", code], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def analysis_python() -> str:
    """The PYTHON rule above; the python3 on PATH (or this interpreter) when none has the packages, so the setup
    check names what is missing."""
    if os.environ.get("PYTHON"):
        return os.environ["PYTHON"]
    venv = Path(sys.prefix) / "bin" / "python3"
    seen = []
    for c in (shutil.which("python3"), str(venv) if venv.exists() else None):
        if c and c not in seen:
            seen.append(c)
            if _has_packages(c):
                return c
    return shutil.which("python3") or sys.executable


PYTHON = analysis_python()

# (name passed to --field, label). run_ps_dtfe.sh takes any subset via FIELDS; run_dtfe.sh the subset it computes
# (DTFE_ALLOWED_FIELDS: no dispersion). Both drivers default to the same analysis set, DEFAULT_FIELDS.
PS_FIELDS = [
    ("density_a", "density"),
    ("velocity_a", "velocity"),
    ("gradient_a", "velocity gradient"),
    ("divergence_a", "divergence"),
    ("shear_a", "shear"),
    ("vorticity_a", "vorticity"),
    ("dispersion_a", "velocity dispersion"),
]
# both drivers' FIELDS default: density, velocity, its divergence and shear (the binaries derive these two from the
# per-tet velocity gradient without writing it). A Grids or Pipeline job passes FIELDS only when its ticks differ,
# so this must stay the scripts' default (tests/py_gui_runspec_test.py checks it against both).
DEFAULT_FIELDS = ["density_a", "velocity_a", "gradient_a", "divergence_a", "shear_a", "vorticity_a"]
PS_DEFAULT_FIELDS = list(DEFAULT_FIELDS)
# run_dtfe.sh's FIELDS default: the same set (it has no PS-only field, so dtfe_fields() keeps it whole)
DTFE_DEFAULT_FIELDS = list(DEFAULT_FIELDS)
# what the standard binary computes (no dispersion: PS only)
DTFE_ALLOWED_FIELDS = ["density_a", "velocity_a", "gradient_a", "divergence_a", "shear_a", "vorticity_a"]


def dtfe_fields(fields) -> list[str]:
    """The ticked fields a standard-DTFE run computes, in the list's order (the velocity dispersion is a
    phase-space field: left out)."""
    return [f for f in DTFE_ALLOWED_FIELDS if f in fields]

# full-resolution grid bytes per cell, roughly (src/auto_tune.cc has the exact model): each field's own grid, and
# the 9-component velocity gradient ONCE for any field derived from it (the binaries deposit it for all of them).
# Not all at once: the deposited grids stay from the deposit to the output, but the derived fields
# (_POST_FIELDS) are made only after the deposit (auto_tune.cc
# autoTuneBytesPerCell's two phases, autoTuneDerivedBytes)
_FIELD_BYTES = {"density_a": 4, "velocity_a": 12, "gradient_a": 0, "divergence_a": 4,
                "shear_a": 20, "vorticity_a": 12, "dispersion_a": 24}
_POST_FIELDS = ("divergence_a", "shear_a", "vorticity_a")
_GRADIENT_BYTES = 36
_FROM_GRADIENT = ("gradient_a", "divergence_a", "shear_a", "vorticity_a")
# ... and a PS-DTFE run that takes the face gradient (face_route_on) keeps more full-resolution grids, per cell
# (src/quantities.h, one Real each): the face sums from the deposit to the normalization, 15 numbers in a periodic box
# (each face's sums held once, by the cell above it: face_velocity_lo 3 axes x 3 components, face_coverage_lo 3,
# face_momentum_lo 3; the launcher's runs are periodic, run_ps_dtfe.sh '--periodic'; 30 in a box that is not, or a
# window); the two grids every face pass makes
# (Quantities::psFaceGradientBegin), the stream average's divergence and the mass flux divergence, written as
# '.a_velDivStreams' and '.a_massFluxDiv' (src/input_output.cc).
_FACE_SUM_BYTES = 15 * 4
_FACE_OUTPUT_BYTES = 2 * 4
_FACE_TWIN_BYTES = {"gradient_a": 36, "shear_a": 20, "vorticity_a": 12}


# ---------------------------------------------------------------------- the two quality modes
# One choice per estimator and job: Exact (first, the default) or Fast. quality_mode() is the ONE place that says what
# a choice implies; each job's mode() asks it and puts the job's Advanced overrides on top (apply_advanced), and every
# command and environment builder, the memory estimate and the checks read only that (and the four accessors of the
# overrides the mode does not hold).
QUALITIES = ("exact", "fast")
QUALITY_DEFAULT = "exact"
QUALITY_NAME = {"exact": "Exact", "fast": "Fast"}
# what each choice is, per estimator, in the launcher's words (the Quality pair's grey line: one line on the left
# pane at its minimum width, so no word wraps alone)
QUALITY_TEXT = {
    "ps": {"exact": "Each tetrahedron's exact share of each cell; exact derivatives of the mean flow.",
           "fast": "One sample per cell: quick, with noisy per-cell values (smooth before use)."},
    "dtfe": {"exact": "The exact cell average.",
             "fast": "A Monte-Carlo mean of the cell; derivatives stay exact."},
}
# PS-DTFE Fast at an Advanced Samples count above one (set by hand, or kept by 'Load settings' of a run made at 3):
# the grey line names no count then (app_tabs._sync_quality)
QUALITY_TEXT_PS_FAST_SAMPLES = "Sampled at the Advanced count per cell axis: a smoother cell average, more time."
# each choice's tooltip on the run tabs (no timing number)
QUALITY_TIP = {"exact": "Slower, exact: the default",
               "fast": "Quicker, less correct: for a first look"}
# PS-DTFE's Exact deposit in 3D (single precision, the Device on Automatic) favors speed or accuracy (the run tabs' row
# under Quality): Speed shares a run split into partitions between the CPU and the GPU at FAVOR_GPU_SHARE (the GPU's
# float32 clip; an unsplit run goes to the GPU the program picks); Accuracy keeps the deposit on the CPU (in double: the
# exact field to the float32 output's rounding, the same bytes on every computer). Accuracy is the default: with the
# cell volumes from the faces in projection (exact_proj.h) the CPU alone is also the quicker one on the TNG windows.
# Speed's cells move by ~3e-5 rms (a few by 1-3%), below anything an analysis sees (density PDF bins within 0.1 sigma,
# P(k) within 3e-6, void fractions within 1e-6, stream and caustic counts within 1e-5).
FAVORS = ("speed", "accuracy")
FAVOR_DEFAULT = "accuracy"
FAVOR_NAME = {"speed": "Speed", "accuracy": "Accuracy"}
FAVOR_TIP = {"speed": "The CPU and the GPU together: the GPU deposits some partitions in float32 (cells ~3e-5 rms\n"
                      "off Accuracy); slower than Accuracy on the TNG windows",
             "accuracy": "The CPU alone, in double precision: the exact field up to the output's rounding,\n"
                         "the same bytes on every computer, and the quicker one on the TNG windows (the default)"}
FAVOR_TEXT = {"speed": "The CPU and the GPU share the deposit: cells within ~3e-5 of Accuracy.",
              "accuracy": "The CPU alone, in double: exact up to the output's rounding, and the quicker one."}
FAVOR_GPU_SHARE = "0.4"              # Speed's --gpu-share: the fastest split on the 2048^3 TNG windows and the 1024^3 box
# What a Grids job writes (its Output row, OUTPUTS): the run scripts' grid files (the whole grid in memory at once), or a
# SLICE STACK: PS-DTFE's exact cell averages of the same N^3 grid, written a few slices at a time by
# 'lamina stack' ('--method exact --grid N') into <snapdir>/exact_stack_z<N>x<N>/ (stack_dir), so a
# 4096^3 field needs a few GB of memory; a stopped stack continues at its first unfinished slice, and Explore's Hi-res
# slice menu opens it. A stack stores its own fields (STACK_FIELDS, the bytes per cell of dtfelib.pointstack.FIELDS;
# the stack tool's three by default) and, ticked, its column copy after it ('lamina columns': x- and y-planes read
# fast; as big again).
OUTPUTS = ("grids", "stack")
OUTPUT_NAME = {"grids": "Grid files", "stack": "Slice stack"}
OUTPUT_TIP = {"grids": "The run scripts' grid files: the whole grid in memory at once (the default)",
              "stack": "PS-DTFE's fields written slice by slice into a stack folder:\n"
                       "4096³ fits in memory, a stopped stack continues, Explore's Hi-res slice opens it"}
# what a stack's pixels hold (the Stack fields group's choice; the words Explore's zoom uses): 'lamina stack --method'
STACK_METHODS = (("exact", "Exact cell averages"), ("point", "Point values"))
STACK_METHOD_TIP = {"exact": "Every pixel the exact average over its cell (mass conserved): PS-DTFE runs on a few "
                             "slices at a time",
                    "point": "The fields AT every pixel's centre, from the snapshot's tessellation: built once (as "
                             "long as a grid run), then each slice is a request"}
STACK_FIELDS = [("density", "density ρ/ρ̄", 4), ("streams", "stream count", 2), ("caustic", "caustics", 1),
                ("velocity", "velocity", 12), ("dispTrace", "velocity dispersion σ", 4), ("velDiv", "divergence", 4)]
STACK_BYTES = {name: b for name, _, b in STACK_FIELDS}
STACK_FILES = {"density": "density.f32", "streams": "streams.u16", "caustic": "caustic.u8",
               "velocity": "velocity.f32", "dispTrace": "dispTrace.f32", "velDiv": "velDiv.f32"}
STACK_DEFAULT_FIELDS = ["density", "streams", "caustic"]     # 'lamina stack''s (dtfelib.pointstack.DEFAULT_FIELDS)
STACK_AXIS = "z"                     # the stack tool's default axis: x-y slices, as the pipeline's image plane
# 'lamina stack''s own numbers (src/analysis/tool_stack.cc) that the launcher's disk check repeats
# (tests/py_gui_runspec_test.py holds them equal): the free disk it keeps beyond a new stack, the window's memory per
# cell for each stored field (with 25% to spare, and the stack tool's own 4 bytes, 12 with the velocity) and the share
# of the memory a run's window takes (its slices per run, at most STACK_MAX_SLICES_PER_RUN), and the grids each run
# writes into the stack folder before they are copied in (4-byte words per cell: 2, + 1 caustic, 3 velocity,
# 7 dispersion, 9 gradient; two runs' at once)
STACK_MARGIN_GB = 2.0
STACK_CELL_BYTES = {"density": 24, "streams": 0, "caustic": 6, "velocity": 46, "dispTrace": 115, "velDiv": 262}
STACK_MEMORY_SHARE = 0.45
STACK_MAX_SLICES_PER_RUN = 128
STACK_COLUMNS_MARGIN_GB = 5.0        # 'lamina columns' keeps this much free
# the Advanced overrides a slice stack does not take (_refusal: the checks list says so); its partitions, concurrent
# partitions, memory budget and device it does (stack_command)
STACK_REFUSED = {"nsub": "a slice stack holds exact cell averages",
                 "face_gradient": "a slice stack takes the face integrals for its divergence",
                 "parallel_triangulation": "not a slice-stack setting",
                 "ordered_merge": "not a slice-stack setting",
                 "precision": "a slice stack runs the single-precision program"}


def stack_state(path) -> dict | None:
    """What a stack folder holds, from its stack.json and done.u8 (a few KB): None when there is no stack there, else
    {'method', 'fields', 'slices', 'nu', 'nv', 'written'} (written: the slices marked done), or {'error': why}."""
    side = Path(path) / "stack.json"
    if not side.is_file():
        return None
    try:
        d = json.loads(side.read_text())
        done = Path(path) / "done.u8"
        written = len(done.read_bytes().replace(b"\x00", b"")) if done.is_file() else 0
        return {"method": d.get("method", "point"), "fields": [str(f) for f in d.get("fields", [])],
                "slices": int(d.get("slices", 0)), "nu": int(d.get("nu", 0)), "nv": int(d.get("nv", 0)),
                "written": written}
    except (OSError, ValueError, TypeError, AttributeError) as e:
        return {"error": str(e) or type(e).__name__}


def favor_applies(spec, deposit: str | None = None) -> bool:
    """Does the job's favor decide its device? PS-DTFE's Exact deposit in 3D at single precision (the double build
    keeps one device), on a GPU build of the program, with no extra options naming the device; the Advanced Device
    row, when it is passed, decides instead (apply_advanced)."""
    if deposit is None:
        deposit = quality_mode(getattr(spec, "quality", QUALITY_DEFAULT)).deposit
    return (getattr(spec, "estimator", "ps") == "ps" and getattr(spec, "dim", 3) != 2 and deposit == "exact"
            and job_precision(spec) == "single" and gpu_built("ps", "single", 3) and not extra_device_flags(spec))


def job_favor(spec) -> str:
    """A job's favor (FAVORS); an unknown value reads as the default."""
    f = getattr(spec, "favor", FAVOR_DEFAULT)
    return f if f in FAVORS else FAVOR_DEFAULT


@dataclass(frozen=True)
class QualityMode:
    """What a job's quality implies (quality_mode): the values its former controls had by default for that cell
    average (but the sampled deposit's count: one point per cell axis, the program's default now), in the
    controls' own terms, which the builders turn into flags and driver knobs."""
    deposit: str                    # the cell average: "exact" (-e, --exact) | "sampled" (-n nsub, --sampled)
    nsub: int                       # the sampled PS-DTFE deposit's points per cell axis (standard DTFE: the binary's)
    gpu: bool | None                # the device: None = Automatic, the program picks (DTFE_GPU=auto, no -m / --gpu);
                                    # a Device override the job passes (apply_advanced): False the CPU, True the GPU
                                    # (CPU + GPU: True with gpu_share 'mixed')
    face_gradient: bool             # PS-DTFE: the face gradient wherever the job qualifies (face_gradient_env)
    vertex_mass: bool               # tetrahedron masses from the particles: a TNG job's (a Custom job has its own)
    parallel_triangulation: bool    # True: the TBB parallel insertion at any size, forced (single-precision
                                    # grids still repeat to the byte; double and the point values move at
                                    # rounding); False: nothing forced, the binary's own rule
    ordered_merge: bool             # PS-DTFE's partitions merged in index order, given (PS_MERGE=index-order)
    gpu_share: str = "auto"         # PS-DTFE's '--gpu-share' (GPU_SHARE) of an exact deposit on the GPU in 3D: "auto"
                                    # (the machine use's share: only performance mixes), "1" (every partition on
                                    # the GPU: a Device GPU override) or "mixed" (both devices in every machine use:
                                    # Device CPU + GPU); set by apply_advanced only where it applies, else "auto"
                                    # (or the Speed favor's share, FAVOR_GPU_SHARE)
    favor: str = ""                 # the job's favor (FAVORS) where it decided the device (apply_advanced), else ""


def quality_mode(quality: str) -> QualityMode:
    """What 'quality' (QUALITIES) implies for a job. Exact: the exact cell average (PS-DTFE's exact deposit and its
    face gradient wherever the job qualifies; standard DTFE's exact cell average)."""
    deposit = "sampled" if quality == "fast" else "exact"
    return QualityMode(deposit=deposit, nsub=1, gpu=None, face_gradient=True, vertex_mass=True,
                       parallel_triangulation=False, ordered_merge=True)


# ---------------------------------------------------------------------- the opt-in Advanced settings
# The launcher's Advanced switch (off by default) brings back some controls the two modes removed, as overrides of a
# job's mode: each run job's 'advanced' dict, keyed by the removed field's name, with the meaning and range that field
# had before the two modes; a key that is absent is Automatic (the mode's own value, nothing new passed).
ADVANCED_KEYS = ("gpu", "nsub", "face_gradient", "partition", "max_concurrent", "mem_budget_gb",
                 "parallel_triangulation", "ordered_merge", "precision")
# the keys QualityMode holds (apply_advanced puts a passed one there); the other four have the accessors
_MODE_KEYS = ("gpu", "nsub", "face_gradient", "parallel_triangulation", "ordered_merge")
ADVANCED_RANGE = {"nsub": (1, 6), "partition": (1, 8), "max_concurrent": (1, 16), "mem_budget_gb": (1, 4096)}
AUTOMATIC = "Automatic"
# each row's title in the Advanced group
ADVANCED_ROW = {"gpu": "Device", "nsub": "Samples per cell axis", "face_gradient": "Velocity derivatives",
                "partition": "Partitions per axis", "max_concurrent": "Concurrent triangulations",
                "mem_budget_gb": "Memory budget (GB)", "parallel_triangulation": "Parallel triangulation",
                "ordered_merge": "Merge order", "precision": "Precision"}
# ... and its name in the one-line list of a job's overrides ('Advanced: Device: CPU; Partitions: 4')
ADVANCED_NAME = {"gpu": "Device", "nsub": "Samples", "face_gradient": "Velocity derivatives",
                 "partition": "Partitions", "max_concurrent": "Concurrent triangulations",
                 "mem_budget_gb": "Memory budget", "parallel_triangulation": "Parallel triangulation",
                 "ordered_merge": "Merge order", "precision": "Precision"}
# the Device row's three values: False the CPU, True the GPU (every partition: '--gpu-share 1' where a share applies),
# DEVICE_MIXED both together (PS-DTFE's exact deposit of a run split into partitions, shared at the program's own
# share in every machine use: '--gpu-share mixed'); a job saved with True or False keeps its meaning
DEVICE_MIXED = "mixed"


def _advanced_value(key, v):
    """A saved override's value in its row's range, normalised (ints, a float budget), or None when it is not one.
    A value that equals Automatic's (the merge in index order, no parallel insertion, single precision) is not an
    override: Automatic has one spelling, the absent key."""
    if key == "gpu":
        return v if isinstance(v, bool) or v == DEVICE_MIXED else None
    if key == "face_gradient":
        return v if isinstance(v, bool) else None
    if key == "parallel_triangulation":
        return True if v is True else None
    if key == "ordered_merge":
        return False if v is False else None
    if key == "precision":
        return "double" if v == "double" else None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    lo, hi = ADVANCED_RANGE[key]
    # the range first: it also drops NaN and the infinities, and an integer beyond the float range (int(v) of a huge
    # float, or a float test of a huge int, would raise)
    if not lo <= v <= hi or v != int(v):
        return None
    return float(v) if key == "mem_budget_gb" else int(v)


def advanced_keys(cls) -> tuple[str, ...]:
    """The override keys a job class takes: all of them, but a Custom job keeps its own Precision row (its
    'precision' field picks the program, as the dimension does)."""
    own = getattr(cls, "__dataclass_fields__", {})
    return tuple(k for k in ADVANCED_KEYS if k not in own)


def clean_advanced(raw, cls=None) -> dict:
    """A saved 'advanced' dict as a job of class 'cls' keeps it: known keys only, each value in its row's range
    (_advanced_value), in ADVANCED_KEYS order; anything else is dropped without an error."""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for k in (advanced_keys(cls) if cls is not None else ADVANCED_KEYS):
        v = _advanced_value(k, raw[k]) if k in raw else None
        if v is not None:
            out[k] = v
    return out


def job_advanced(spec) -> dict:
    """A job's overrides (Grids, Pipeline and Custom jobs, duck-typed), cleaned: what every reader starts from."""
    return clean_advanced(getattr(spec, "advanced", None), type(spec))


def _with_advanced(spec, d: dict) -> dict:
    """A job's to_dict: asdict's with the nested 'advanced' only when the job has an override, so a job without
    one saves the same bytes as a job from before the Advanced settings (its last key: the field is the last one)."""
    d.pop("advanced", None)
    adv = job_advanced(spec)
    if adv:
        d["advanced"] = adv
    return d


def _refusal(spec, key: str, value, deposit: str) -> str:
    """A refused override is not passed: the job builds the Automatic command there (for the Device:
    DTFE_GPU=auto, no -m / --gpu), and the checks list says so ('Automatic applies', advanced_problems)."""
    est, dim = getattr(spec, "estimator", "ps"), getattr(spec, "dim", 3)
    ps = est == "ps"
    if key in STACK_REFUSED and getattr(spec, "output", "grids") == "stack":
        return STACK_REFUSED[key]
    if key == "gpu":
        named = extra_device_flags(spec)
        if value is False and "--gpu" not in named:     # the CPU, also beside a GPU share the extra options give alone
            return ""
        if named:
            return "the extra options name the device"
        if dim == 2:
            return "the 2D programs run on the CPU"
        if not job_gpu_built(spec):
            return f"this build has no GPU ({GPU_BUILD_HINT})"
        if value == DEVICE_MIXED:           # (offered only where all of these hold: advanced_choices)
            if not ps:
                return "standard DTFE runs on one device"
            if job_precision(spec) == "double":
                return "the double-precision deposit is not shared"
            if deposit != "exact":
                return "only the Exact deposit can be shared"
        return ""
    if key == "nsub":
        if not ps:
            return "standard DTFE samples at the program's own count"
        return "Exact uses no samples" if deposit == "exact" else ""
    if key == "face_gradient":
        if not ps:
            return "a PS-DTFE setting"
        if dim == 2:
            return "the 2D programs have no face integrals"
        if getattr(spec, "_extra_names_route", None) and spec._extra_names_route():
            return "the extra options name the route"
        if value and deposit != "exact":
            return "the face integrals need Exact"
        if value and getattr(spec, "halo_release", 0.0) > 0:
            return "the halo release keeps the stream average"
        return ""
    if key == "parallel_triangulation":
        if not ps:
            return "a PS-DTFE setting"
        if dim == 2:
            return "3D only"
        return "" if tbb_built(job_precision(spec), dim) else "this build has no TBB"
    if key == "ordered_merge":
        if not ps:
            return "a PS-DTFE setting"
        if getattr(spec, "_extra_names_merge", None) and spec._extra_names_merge():
            return "the extra options name the merge"
        return ""
    if key == "precision":                                      # (a Custom job has no such key: clean_advanced)
        return "" if binary_built(est, "double", dim) else \
            f"{binary_name(est, 'double', dim)} is not built (Setup builds the pair)"
    return ""                                                   # partitions, concurrency, budget: always passed


def extra_device_flags(spec) -> frozenset:
    """The device options a job's extra options name, as typed ('--gpu', '--gpu-share'; a Custom job's,
    CustomSpec._extra_device_flags; empty for none, and for the other jobs). Where they name any, the tab adds no
    device flag of its own and passes no Device override but the CPU beside a '--gpu-share' alone (_refusal)."""
    flags = getattr(spec, "_extra_device_flags", None)
    return flags() if flags else frozenset()


def apply_advanced(mode: QualityMode, spec) -> QualityMode:
    """The job's mode (quality_mode's answer for its quality) with the overrides it passes (_refusal) of the five
    settings QualityMode holds; the same object when there are none."""
    passed = {k: v for k, v in job_advanced(spec).items()
              if k in _MODE_KEYS and not _refusal(spec, k, v, mode.deposit)}
    if "gpu" in passed:
        device = passed["gpu"]
        passed["gpu"] = device is not False
        if (device is not False and mode.deposit == "exact" and getattr(spec, "estimator", "ps") == "ps"
                and getattr(spec, "dim", 3) != 2):
            passed["gpu_share"] = DEVICE_MIXED if device == DEVICE_MIXED else "1"
    elif favor_applies(spec, mode.deposit):     # the Device on Automatic: the favor decides (Accuracy the CPU)
        favor = job_favor(spec)
        passed["favor"] = favor
        if favor == "accuracy":
            passed["gpu"] = False
        else:
            passed["gpu_share"] = FAVOR_GPU_SHARE
    return replace(mode, **passed) if passed else mode


def job_mixes(spec, m: QualityMode | None = None, reported: str = "") -> bool:
    """Does the job deposit on the CPU and the GPU together? PS-DTFE's exact deposit on the GPU in 3D, single
    precision (the double build keeps one device), whose share mixes: 'mixed' (Device CPU + GPU) in every machine
    use, 'auto' in performance (the machine use's own share)."""
    m = m or spec.mode()
    on_gpu = m.gpu if m.gpu is not None else reported == "gpu"
    if not (getattr(spec, "estimator", "ps") == "ps" and getattr(spec, "dim", 3) != 2 and on_gpu
            and m.deposit == "exact" and job_precision(spec) == "single" and not extra_device_flags(spec)):
        return False
    return (m.gpu_share == DEVICE_MIXED or (m.gpu_share == "auto" and spec.run_mode == "performance")
            or _share_mixes(m.gpu_share))


def _share_mixes(share: str) -> bool:
    """A numeric --gpu-share strictly between 0 and 1 (the Speed favor's): both devices take partitions."""
    try:
        return 0.0 < float(share) < 1.0
    except ValueError:
        return False


def _passed(spec, key: str, automatic):
    """The value of one of the four overrides QualityMode does not hold, where the job passes it (_refusal), else
    'automatic' (none of the four depends on the cell average)."""
    v = job_advanced(spec).get(key)
    return automatic if v is None or _refusal(spec, key, v, "") else v


def job_precision(spec) -> str:
    """The precision a job runs at: a Custom job's own field; a Grids or Pipeline job's Advanced override 'double'
    where the double pair is built, else single (the two-mode TNG jobs' precision)."""
    own = getattr(spec, "precision", None)
    return own if own is not None else _passed(spec, "precision", "single")


def job_gpu_built(spec) -> bool:
    """Is the program a job runs (its estimator, precision and dimension) a GPU build (gpu_built)? The build fact the
    Device row, the 'Runs on' line and a memory check's records (reported_device) read."""
    return gpu_built(getattr(spec, "estimator", "ps"), job_precision(spec), getattr(spec, "dim", 3))


def job_partition(spec) -> int:
    """The partitions per axis a job asks for (PARTITION, --partition); 0 = the binary's auto-tuner plans them."""
    return _passed(spec, "partition", 0)


def job_concurrency(spec) -> int:
    """The triangulations built at once (MAX_CONCURRENT, --max-concurrent); 0 = the auto-tuner's."""
    return _passed(spec, "max_concurrent", 0)


def job_memory_budget(spec) -> float:
    """The auto-tuner's memory budget in GB (DTFE_MEM_BUDGET_GB); 0 = the binary's own, the free memory."""
    return _passed(spec, "mem_budget_gb", 0.0)


def advanced_refused(spec) -> dict[str, str]:
    """{key: why} for each override of the job that is not passed (_refusal), in ADVANCED_KEYS order."""
    adv = job_advanced(spec)
    deposit = spec.mode().deposit if adv else ""
    return {k: why for k, v in adv.items() for why in [_refusal(spec, k, v, deposit)] if why}


def advanced_value_text(key: str, value) -> str:
    """An override's choice in its row's words ('CPU', 'CPU + GPU', 'Exact face integrals', '4'). The velocity
    derivatives' other route is PS-DTFE's stream average (the row is PS-DTFE's: a standard-DTFE job holds it only
    from a PS-DTFE job, and it is not passed there)."""
    if key == "gpu":
        return "CPU + GPU" if value == DEVICE_MIXED else "GPU" if value is True else "CPU"
    if key == "face_gradient":
        return "Exact face integrals" if value else "Stream average"
    if key == "parallel_triangulation":
        return "On"
    if key == "ordered_merge":
        return "Completion order"
    if key == "precision":
        return "Double"
    return f"{value:g}"


def advanced_choices(spec, key: str) -> list[tuple]:
    """A row's choices for this job, (value, text), Automatic (None) first: Device CPU, GPU only on a GPU build of
    the program the job runs, and CPU + GPU where a GPU share applies to it (PS-DTFE in 3D, single precision;
    under Fast it is offered and refused: only the exact deposit is shared)."""
    est, dim, prec = getattr(spec, "estimator", "ps"), getattr(spec, "dim", 3), job_precision(spec)
    gpu = gpu_built(est, prec, dim)
    values = {"gpu": (False,) + ((True,) if gpu else ())
              + ((DEVICE_MIXED,) if gpu and est == "ps" and dim != 2 and prec == "single" else ()),
              "face_gradient": (True, False), "parallel_triangulation": (True,) if tbb_built(prec, dim) else (),
              "ordered_merge": (False,), "precision": ("double",)}.get(key, ())
    return [(None, AUTOMATIC)] + [(v, advanced_value_text(key, v)) for v in values]


def advanced_rows(spec) -> tuple[str, ...]:
    """The rows the Advanced group shows for this job (its tab, estimator, dimension and build): the device in 3D; the samples, the merge order (2D too) for PS-DTFE; the velocity
    derivatives and the parallel insertion for PS-DTFE in 3D."""
    est, dim = getattr(spec, "estimator", "ps"), getattr(spec, "dim", 3)
    ps, three = est == "ps", dim != 2
    shown = {"gpu": three, "nsub": ps, "face_gradient": ps and three, "partition": True, "max_concurrent": True,
             "mem_budget_gb": True, "parallel_triangulation": ps and three, "ordered_merge": ps,
             "precision": getattr(spec, "precision", None) is None and binary_built(est, "double", dim)}
    return tuple(k for k in ADVANCED_KEYS if shown[k])


def _value_words(key: str, value) -> str:
    """An override's value inside a line of text: its choice's words ('CPU + GPU', '4', '40 GB', 'completion
    order')."""
    text = advanced_value_text(key, value)
    if key == "mem_budget_gb":
        return f"{text} GB"
    return text if key == "gpu" or key in ADVANCED_RANGE else text.lower()


def _line_text(key: str, value) -> str:
    """An override in a list of them, in one form for every row: 'Device: CPU', 'Memory budget: 40 GB', 'Merge
    order: completion order'."""
    return f"{ADVANCED_NAME[key]}: {_value_words(key, value)}"


def advanced_text(spec) -> str:
    """A job's overrides on one line, 'Device: CPU; Partitions: 4' ('' for none): the grey line on its tab, the
    folded group's summary, the checks list's info line and a queued job's tooltip."""
    return "; ".join(_line_text(k, v) for k, v in job_advanced(spec).items())


def advanced_count_text(n: int) -> str:
    """How many Advanced settings, in the status line's words: '1 setting in the Advanced group'."""
    return f"{n} setting{'s' if n != 1 else ''} in the Advanced group"


def automatic_text(spec, key: str, checks: dict | None = None) -> str:
    """What a row left on Automatic gives this job now (the grey text beside it): the job's mode without that
    override."""
    est, dim = getattr(spec, "estimator", "ps"), getattr(spec, "dim", 3)
    other = replace(spec, advanced={k: v for k, v in job_advanced(spec).items() if k != key})
    m = other.mode()
    if key == "gpu":
        if not job_gpu_built(other):
            return f"{AUTOMATIC}: the CPU"
        if extra_device_flags(spec):
            return f"{AUTOMATIC}: the extra options name the device"
        reported = reported_device(other, checks)
        return f"{AUTOMATIC}: " + (f"the {reported.upper()}" if reported else "the program picks")
    if key == "nsub":
        if m.deposit == "exact":
            return "Exact uses no samples"
        return f"{AUTOMATIC}: {m.nsub}" if est == "ps" else f"{AUTOMATIC}: the program's own count"
    if key == "face_gradient":
        face = face_gradient_env(other) == "1"
        return f"{AUTOMATIC}: " + ("exact face integrals" if face else "the stream average")
    if key == "parallel_triangulation" and est == "ps" and dim != 2 and not tbb_built(job_precision(other), dim):
        return f"{AUTOMATIC}: the sequential insert (this build has no TBB)"
    return f"{AUTOMATIC}: " + {"partition": "the program plans them", "max_concurrent": "the program plans them",
                               "mem_budget_gb": "the free memory", "parallel_triangulation": "the program's own rule",
                               "ordered_merge": "index order", "precision": "single"}[key]


def keep_run_count(spec, rec):
    """'Load settings' of a sampled PS-DTFE run (rec: a results.RunRecord, duck-typed): its count (RunRecord.nsub,
    the log's) becomes the loaded job's Advanced Samples where the job's Fast takes another -- a run made before
    Fast became one point per cell axis, or at a count of its own."""
    n, (lo, hi) = getattr(rec, "nsub", None), ADVANCED_RANGE["nsub"]
    if (getattr(rec, "estimator", "") != "ps" or rec.exact or not n or not lo <= n <= hi
            or getattr(spec, "estimator", "ps") != "ps" or "nsub" in job_advanced(spec)):
        return
    m = spec.mode()
    if m.deposit == "sampled" and m.nsub != n:
        spec.advanced = dict(spec.advanced, nsub=n)


def advanced_problems(spec) -> list[tuple[str, str]]:
    """The checks list's lines of a job's overrides: one info line naming them; a warning for each one the job
    cannot honour (not passed, so the job runs as on Automatic there, _refusal); and the launcher's warnings before
    the two modes for a passed parallel insertion and a memory budget above this machine's memory."""
    adv = job_advanced(spec)
    if not adv:
        return []
    out = [("info", f"Advanced: {advanced_text(spec)}")]
    refused = advanced_refused(spec)
    for k, why in refused.items():
        out.append(("warning", f"Advanced: {ADVANCED_NAME[k]} set to {_value_words(k, adv[k])} is not passed: {why}; "
                               "Automatic applies"))
    if "parallel_triangulation" in adv and "parallel_triangulation" not in refused:
        out.append(("warning", "parallel triangulation: two identical runs still write the same single-precision "
                               "grids to the byte, but a double-precision job and the point values differ at "
                               "rounding (the stream counts do not)"))
    budget, ram = job_memory_budget(spec), machine_ram_gb()
    if budget and ram and budget > ram:
        out.append(("warning", f"memory budget {budget:g} GB is more than this machine's {ram:.0f} GB: the run may "
                               "swap"))
    return out


def reported_device(spec, checks: dict | None = None) -> str:
    """The device the program reported for this job in a memory check of its current settings: 'gpu' or 'cpu', the
    'device' of the report records (parse_reports) kept under the job's memory_key() in 'checks'."""
    if not checks:
        return ""
    built = job_gpu_built(spec)
    found = {r.get("device") for r in checks.get(spec.memory_key(), {}).values()
             if r.get("gpu_built") == built} - {None, ""}
    return found.pop() if len(found) == 1 else ""


def runs_on_text(spec, checks: dict | None = None) -> str:
    """The run tabs' grey line under the Machine use: where a Grids, Pipeline or Custom job (duck-typed) runs, in
    words."""
    if getattr(spec, "dim", 3) == 2:
        return "Runs on: the CPU (the 2D programs have no GPU)"
    if not job_gpu_built(spec):
        return "Runs on: the CPU (this build has no GPU)"
    m = spec.mode()
    if m.favor == "accuracy":           # the favor, not an override (apply_advanced)
        return "Runs on: the CPU (Accuracy)"
    if m.gpu is not None:               # a Device override the job passes (apply_advanced)
        device = "CPU" if not m.gpu else "CPU and the GPU together" if job_mixes(spec, m) else "GPU"
        return f"Runs on: the {device} (set in Advanced)"
    named, reported = extra_device_flags(spec), reported_device(spec, checks)
    if m.favor == "speed" and reported != "cpu":
        return "Runs on: the CPU and the GPU together (Speed)"
    share = ", with their GPU share" if "--gpu-share" in named else ""
    if reported == "gpu":
        return f"Runs on: the GPU (as the memory check reported{share})"
    if reported:
        return "Runs on: the CPU (as the memory check reported)"
    if "--gpu" in named:                # the tab adds no device flag of its own (CustomSpec._own_command)
        return f"Runs on: the GPU (set in the Extra options{share})"
    return "Runs on: the device the program picks ('Check memory' names it)"


# the precise statement where the job mixes the two devices (the 'Runs on' line's tooltip, runs_on_tip; two lines at
# most)
RUNS_ON_MIXED_TIP = ("A run split into partitions deposits some of them on the CPU and the others on the GPU;\n"
                     "a small or unsplit run deposits on the GPU alone. The program's log says which.")


def runs_on_tip(spec, checks: dict | None = None) -> str:
    """The 'Runs on' line's tooltip where the job mixes the two devices (job_mixes: a Device CPU + GPU, or PS-DTFE's
    Exact in performance on the GPU, on Automatic the GPU the program reported in 'checks'), when the program does;
    '' elsewhere (the line says it all), and for the 2D programs and a build without the GPU."""
    if not job_gpu_built(spec):
        return ""
    reported = reported_device(spec, checks)
    if spec.mode().favor == "speed" and reported != "cpu":     # (the line: 'the CPU and the GPU together (Speed)')
        return RUNS_ON_MIXED_TIP
    return RUNS_ON_MIXED_TIP if job_mixes(spec, reported=reported) else ""


@dataclass
class RunSpec:
    data_root: str = field(default_factory=default_data_root)
    sim: str = ""
    snapshots: list[int] = field(default_factory=list)
    estimator: str = "ps"            # "ps" (run_ps_dtfe.sh) | "dtfe" (run_dtfe.sh)
    quality: str = QUALITY_DEFAULT   # "exact" | "fast" (QUALITIES): what it implies is quality_mode's (mode())
    favor: str = FAVOR_DEFAULT       # "speed" | "accuracy" (FAVORS): PS-DTFE Exact's devices (favor_applies)
    grid: int = 512
    fields: list[str] = field(default_factory=lambda: list(PS_DEFAULT_FIELDS))
    run_mode: str = "balanced"       # DTFE_RUN_MODE, the machine use (RUN_MODES): how hard the run may lean on the
                                     # machine; balanced, the binaries' default outside a batch job
    caustics: bool = True            # --ps-caustics: on, as run_ps_dtfe.sh's default and every
    caustic_cusps: bool = False
    slice_plane: str = ""            # a --sample-points file (hi-res slice); "" = none
    slice_vel_grad: bool = True
    scratch_dir: str = ""
    output_prefix: str = "ps_output"
    tess_cache: str = ""             # TESSELLATION_CACHE: reuse the tessellation across runs (a local folder); "" = none
    start_over: bool = False         # DTFE_RESUME=0 (both drivers): a killed run's checkpoint is NOT resumed, the run
                                     # starts from the beginning and replaces it (the way out of a refused resume --
                                     # other settings, an incomplete checkpoint -- which fails every time)
    output: str = "grids"            # "grids" | "stack" (OUTPUTS): the grid files, or a slice stack per snapshot
    stack_fields: list[str] = field(default_factory=lambda: list(STACK_DEFAULT_FIELDS))   # a stack's (STACK_FIELDS)
    stack_columns: bool = False      # a stack's column copy too, after it ('lamina columns': as big as the stack)
    stack_method: str = "exact"      # what a stack's pixels hold (STACK_METHODS): exact cell averages or point values
    advanced: dict = field(default_factory=dict)   # the Advanced overrides (ADVANCED_KEYS -> value; absent =
                                     # Automatic); saved only when not empty (_with_advanced). The last field

    def __post_init__(self):
        if not self.quality:
            self.quality = QUALITY_DEFAULT
        self.favor = job_favor(self)
        if self.output not in OUTPUTS:              # (a hand-edited setting: the grid files, the default)
            self.output = "grids"
        if self.stack_method not in dict(STACK_METHODS):
            self.stack_method = "exact"
        names = self.stack_fields if isinstance(self.stack_fields, (list, tuple)) else STACK_DEFAULT_FIELDS
        self.stack_fields = [n for n, _, _ in STACK_FIELDS if n in names]     # known ones, in the stack tool's order
        self.advanced = clean_advanced(self.advanced, type(self))

    def is_stack(self) -> bool:
        """Does the job write slice stacks (its Output row), not grid files?"""
        return self.output == "stack"

    def mode(self) -> QualityMode:
        """What this job's quality implies (quality_mode), with the Advanced overrides it passes (apply_advanced)."""
        return apply_advanced(quality_mode(self.quality), self)

    # ------------------------------------------------------------------ data
    def sim_path(self) -> Path:
        return sim_dir(self.sim, self.data_root)

    # ------------------------------------------------------------------ checks
    def problems(self) -> list[tuple[str, str]]:
        """(level, message) pairs, level 'error' (blocks Run) or 'warning'."""
        out: list[tuple[str, str]] = _root_problems(self.data_root)
        if not out and not self.sim:
            out.append(("error", "no simulation selected"))
        elif not out and not self.sim_path().is_dir():
            out.append(("error", f"{self.sim} not found under {Path(self.data_root).expanduser()}"))
        if not self.snapshots:
            out.append(("error", "no snapshots selected"))
        if self.grid < 8 or self.grid > 4096:
            out.append(("error", f"grid {self.grid}^3 is outside 8..4096"))
        if self.is_stack():
            return out + self.stack_problems()
        out += _scratch_problems(self.scratch_dir)
        out += _run_option_problems(self)
        out += advanced_problems(self)
        if self.estimator == "dtfe":
            if not dtfe_fields(self.fields):
                out.append(("error", "no field standard DTFE computes is ticked (the velocity dispersion is PS-DTFE's)"))
            elif "dispersion_a" in self.fields:
                out.append(("info", "the velocity dispersion is a phase-space field: standard DTFE leaves it out"))

        if self.estimator == "ps":
            out += _ps_option_problems(self)
            if self.slice_plane and not Path(self.slice_plane).is_file():
                out.append(("error", f"slice file not found: {self.slice_plane}"))
            if self.output_prefix.strip() == "" or re.search(r"[\s/]", self.output_prefix):
                out.append(("error", "output prefix must be a single word (no spaces or '/')"))
        else:
            if self.slice_plane and not Path(self.slice_plane).is_file():
                out.append(("error", f"slice file not found: {self.slice_plane}"))

        out += _busy_problems()

        # memory: the full-resolution grids are irreducible (partitions share them)
        gb = self.grid_gb()
        slice_pts = plane_points(self.slice_plane) if self.slice_plane else 0
        if not self.scratch_dir and gb + slice_pts * 545e-9 > 40:
            out.append(("warning", f"~{gb:.0f} GB of full-resolution grids"
                                   + (f" + ~{slice_pts * 545e-9:.0f} GB for {slice_pts/1e6:.0f}M slice points"
                                      if slice_pts else "")
                                   + " will not fit next to the triangulation on 64 GB: set a scratch "
                                     "directory (bit-identical results, grids on disk)"
                                   + ("" if self.estimator != "ps" or slice_pts else
                                      ", or write a slice stack (Output), a few slices at a time")))
        return out

    def grid_gb(self) -> float:
        return grids_gb(self.grid, self.fields if self.estimator == "ps" else dtfe_fields(self.fields),
                        job_precision(self), face=face_route_on(self), twins=getattr(self, "stream_twins", ""))

    # ------------------------------------------------------------------ command
    def command(self) -> tuple[list[str], dict[str, str]]:
        """argv of the run script and the environment variables it adds; the quality's settings from mode(), the
        Advanced precision, partitions and concurrency from their accessors (both drivers read these knobs)."""
        m = self.mode()
        env = {"DTFE_DATA_ROOT": str(self.data_root)}
        part, conc = job_partition(self), job_concurrency(self)
        if job_precision(self) == "double":
            env["DTFE_PRECISION"] = "double"
        if part > 0:
            env["PARTITION"] = f"{part} {part} {part}"
        if conc > 0:
            env["MAX_CONCURRENT"] = str(conc)
        if self.scratch_dir:                # both scripts take it (run_dtfe.sh too, so a
            env["SCRATCH_DIR"] = str(Path(self.scratch_dir).expanduser())   # standard run does not keep the grids in RAM)
        env.update(_run_option_env(self))
        # SCALAR_DATASET pinned EMPTY (the drivers' default, read as unset): the Grids tab grids no particle field,
        # and one exported in the login shell would add scalar_a and '--scalar-dataset' behind the command it shows
        env["SCALAR_DATASET"] = ""
        snaps = [str(n) for n in sorted(self.snapshots)]
        if self.estimator == "dtfe":
            argv = [str(DTFE_SCRIPT), "-s", self.sim, "-g", str(self.grid)]
            if dtfe_fields(self.fields) != DTFE_DEFAULT_FIELDS:   # the ticks (a lighter or fuller set); else the script's
                env["FIELDS"] = " ".join(dtfe_fields(self.fields))
            if self.slice_plane:                            # the hi-res slice: the standard interpolant at the points
                env["SAMPLE_POINTS"] = str(self.slice_plane)
                env["PTS_VEL_GRAD"] = "1" if self.slice_vel_grad else "0"
            env.update(gpu_pin_env(m.gpu))                   # the device knob, pinned (-m only switches the GPU ON)
            env["DTFE_RUN_MODE"] = self.run_mode             # the machine use, spelled out (ps_run_env for PS-DTFE)
            # and the cell average, both ways: run_dtfe.sh's default is the exact one, so a
            # 'sampled' job without this would run exact (-e, like -m, only switches it on)
            env["DTFE_EXACT_AVERAGE"] = "1" if m.deposit == "exact" else "0"
            # the start-over tick reaches run_dtfe.sh too (it resumes a killed partitioned run by itself,
            # DTFE_RESUME, the knob both drivers read), spelled out both ways: a stray export cannot leak in
            env["DTFE_RESUME"] = "0" if self.start_over else "1"
            # the Monte-Carlo count and the thread cap, pinned EMPTY (run_dtfe.sh's own defaults: the binary's count,
            # all cores): the Grids tab sets neither for a standard run, so a SUBSAMPLES or THREADS exported in the
            # login shell cannot leak in. An OMP_NUM_THREADS export still reaches the binary (run_dtfe.sh sets it
            # only for a non-empty THREADS)
            env["SUBSAMPLES"] = env["THREADS"] = ""
            # A standard job names no route, so a FACE_GRADIENT=0 exported in the login shell cannot turn it into
            # '--per-tet-gradient', nor a 1 add '--face-gradient' to the command (and the run log) the job shows
            env["FACE_GRADIENT"] = ""
            # ... and the binary's own switch the same way (it reads an empty value as unset): install_gui_app.sh
            # imports every DTFE_* from the login shell, where a DTFE_FACE_GRADIENT=0 would turn the job to the
            # deposit's own gradient behind the command it shows
            env["DTFE_FACE_GRADIENT"] = ""
            if m.gpu:
                argv.append("-m")
            if m.deposit == "exact":
                argv.append("-e")
            return argv + snaps, env
        argv = [str(PS_SCRIPT), "-s", self.sim, "-g", str(self.grid)]
        if m.deposit == "exact":
            # the exact deposit takes no count from the job: no -n, and the count pinned EMPTY (the driver's own
            # default), so a SUBSAMPLES exported in the login shell does not reach the driver, which would note on every
            # run that it is ignored
            env["SUBSAMPLES"] = ""
        else:
            argv += ["-n", str(m.nsub)]
        if m.gpu:
            argv.append("-m")
        if m.deposit == "exact":
            argv.append("-e")
        env.update({
            "FIELDS": " ".join(self.fields),
            "PS_VERTEX_MASS": "1" if m.vertex_mass else "0",
            "PS_CAUSTICS": "1" if self.caustics else "0",
            "PS_CAUSTIC_CUSPS": "1" if self.caustic_cusps else "0",
            "FACE_GRADIENT": face_gradient_env(self),
            # ... and the binary's own switch pinned EMPTY (read as unset), as for a standard job: where
            # FACE_GRADIENT is empty (a job that does not qualify) the driver passes no route flag, and a
            # DTFE_FACE_GRADIENT=1 the launcher imported from the login shell would make the binary refuse the
            # sampled job that keeps the stream average
            "DTFE_FACE_GRADIENT": "",
            "OUTPUT_PREFIX": self.output_prefix,
        })
        env.update(ps_run_env(self))
        env.update(ps_exact_env(m.deposit == "exact"))     # -e only switches it on: pinned both ways
        if self.slice_plane:
            env["SAMPLE_POINTS"] = str(self.slice_plane)
            env["PTS_VEL_GRAD"] = "1" if self.slice_vel_grad else "0"
        return argv + snaps, env

    def shell_line(self) -> str:
        """The equivalent terminal command (repo-relative script, quoted as needed)."""
        return shell(*self.command())

    def memory_key(self) -> str:
        return _memory_key(self, ("snapshots", "tess_cache", "start_over"))

    def check_step(self) -> "Step":
        """The same run_ps_dtfe.sh / run_dtfe.sh call in report mode: the binary's own memory prediction per
        snapshot, nothing computed or written. Both estimators (the standard binary's tuner reports too)."""
        argv, env = self.command()
        env["AUTO_TUNE_REPORT"] = "1"
        return Step(f"memory check {self.sim}", argv, env)

    def steps(self) -> list["Step"]:
        if self.is_stack():
            return self.stack_steps()
        argv, env = self.command()
        return [Step(f"{Path(argv[0]).name} {' '.join(argv[len(argv) - len(self.snapshots):])}", argv, env)]

    # ------------------------------------------------------------------ slice stacks (Output: Slice stack)
    def stack_dir(self, snap: int) -> Path:
        """Where 'lamina stack' writes snapshot 'snap''s stack of this grid (its default folder for '--grid N':
        exact_stack_... or pointeval_stack_..., by the method)."""
        kind = "exact_stack" if self.stack_method == "exact" else "pointeval_stack"
        return self.sim_path() / f"snapdir_{int(snap):03d}" / f"{kind}_{STACK_AXIS}{self.grid}x{self.grid}"

    def stack_bytes(self) -> int:
        """One snapshot's stack on the disk: the grid's cells times the stored fields' bytes (the column copy as much
        again)."""
        return self.grid ** 3 * sum(STACK_BYTES[n] for n in self.stack_fields)

    def stack_sweeps(self) -> bool:
        """One PS-DTFE run makes the whole stack ('lamina stack' run_sweep): exact averages of the density, the stream
        counts and the caustic classes on the CPU, with the split left to the program."""
        m = self.mode()
        return (self.stack_method == "exact" and job_partition(self) == 0 and m.favor != "speed" and not m.gpu
                and set(self.stack_fields) <= {"density", "streams", "caustic"})

    def stack_slices_per_run(self) -> int:
        """The slices each PS-DTFE run of the stack takes ('lamina stack' exact_slices_per_run, from the memory)."""
        per_slice = self.grid ** 2 * ((STACK_CELL_BYTES["density"]
                                       + sum(STACK_CELL_BYTES[n] for n in self.stack_fields if n != "density")) * 1.25
                                      + (12 if "velocity" in self.stack_fields else 4))
        ram = machine_ram_gb() * 1e9 or 16e9
        return max(1, min(STACK_MAX_SLICES_PER_RUN, self.grid, int(STACK_MEMORY_SHARE * ram // per_slice)))

    def stack_run_bytes(self) -> int:
        """The grids a run writes into the stack folder before they are copied in (gone after each run); point values
        are written straight into the stack."""
        if self.stack_method != "exact" or self.stack_sweeps():     # (a sweep writes straight into the stack)
            return 0
        words = (2 + ("caustic" in self.stack_fields) + 3 * ("velocity" in self.stack_fields)
                 + 7 * ("dispTrace" in self.stack_fields) + 9 * ("velDiv" in self.stack_fields))
        return 2 * self.stack_slices_per_run() * self.grid ** 2 * 4 * words

    def stack_plan(self) -> list[dict]:
        """Each snapshot's stack as the job finds it: {'snap', 'dir', 'state' (stack_state), 'status': new | continue |
        complete | other | unreadable, 'left' (bytes still to write), 'columns' (bytes of a column copy to write)}."""
        out, total = [], self.stack_bytes()
        for n in sorted(set(self.snapshots)):
            d = self.stack_dir(n)
            st = stack_state(d)
            row = {"snap": n, "dir": d, "state": st, "left": 0, "columns": 0}
            if st is None:
                row.update(status="new", left=total)
            elif "error" in st:
                row["status"] = "unreadable"
            elif (st["method"] != self.stack_method or (st["slices"], st["nu"], st["nv"]) != (self.grid,) * 3
                  or set(st["fields"]) != set(self.stack_fields)):
                row["status"] = "other"
            else:
                left = st["slices"] - st["written"]
                row.update(status="continue" if left else "complete", left=total * left // max(1, st["slices"]))
            if self.stack_columns and row["status"] in ("new", "continue", "complete"):
                cols = [d / (STACK_FILES[f] + ".cols") for f in self.stack_fields]
                if row["status"] != "complete" or not all(c.is_file() for c in cols):
                    row["columns"] = total
            out.append(row)
        return out

    def stack_fields_of(self, snap: int) -> list[str]:
        """The fields to pass for snapshot 'snap': in the order its stack folder holds them when it holds the same ones
        (the stack tool compares the lists), else in STACK_FIELDS order."""
        st = stack_state(self.stack_dir(snap))
        if st and "error" not in st and set(st["fields"]) == set(self.stack_fields):
            return list(st["fields"])
        return list(self.stack_fields)

    def stack_command(self, snap: int) -> tuple[list[str], dict[str, str]]:
        """'lamina stack''s call for one snapshot's stack: this grid's exact cell averages or point values (its pixel
        centres), along z, with the job's fields, machine use, partitions and tessellation cache (none: the stack
        tool's, '.dtfe-tessellation-cache' beside the data); exact cell averages also the device (the Exact deposit
        row, or a passed Advanced Device) and the concurrent partitions. Point values come from the snapshot's
        tessellation (flat meshes: built at the first start, then mapped), the device the program's pick."""
        m = self.mode()
        exact = self.stack_method == "exact"
        env = {"DTFE_DATA_ROOT": str(self.data_root)}
        env.update(gpu_pin_env(m.gpu if exact else None))
        budget = job_memory_budget(self)
        if budget > 0:
            env["DTFE_MEM_BUDGET_GB"] = f"{budget:g}"
        argv = [str(LAMINA), "stack", "--sim", self.sim, "--snap", str(int(snap)), "--method", self.stack_method,
                "--grid", str(self.grid), "--fields", *self.stack_fields_of(snap), "--run-mode", self.run_mode]
        if not exact:
            part = job_partition(self)
            if part > 0:
                argv += ["--partition", str(part)]
            if self.tess_cache:
                argv += ["--cache", str(Path(self.tess_cache).expanduser())]
            return argv, env
        if m.favor == "speed" or m.gpu:     # Speed, or the Advanced Device: the GPU (alone: '--gpu-share 1') or both
            argv += ["--favor", "speed"] + (["--gpu-share", "1"] if m.gpu and m.gpu_share == "1" else [])
        elif m.gpu is False:                # Accuracy, or the Advanced Device CPU
            argv += ["--favor", "accuracy"]
        part, conc = job_partition(self), job_concurrency(self)
        if part > 0:
            argv += ["--partition", str(part)]
        if conc > 0:
            argv += ["--max-concurrent", str(conc)]
        if self.tess_cache:
            argv += ["--cache", str(Path(self.tess_cache).expanduser())]
        return argv, env

    def stack_steps(self) -> list["Step"]:
        """One stack per snapshot, each followed by its column copy when that is ticked (only after the stack ran)."""
        out = []
        for n in sorted(set(self.snapshots)):
            argv, env = self.stack_command(n)
            label = f"{'exact' if self.stack_method == 'exact' else 'point'} stack {self.sim} {int(n):03d}"
            out.append(Step(label, argv, env))
            if self.stack_columns:
                out.append(Step(f"column copy {self.sim} {int(n):03d}",
                                [str(LAMINA), "columns", str(self.stack_dir(n))], {}, after=label))
        return out

    def stack_problems(self) -> list[tuple[str, str]]:
        """The checks of a slice-stack job (problems() did the data root, simulation, snapshots and grid): PS-DTFE's
        Exact, the fields, the merged snapshots, each snapshot's stack folder (another stack there is never touched),
        and the free disk for all of them."""
        out = _run_option_problems(self) + advanced_problems(self)
        if self.estimator != "ps":
            out.append(("error", "a slice stack is PS-DTFE's: choose PS-DTFE"))
        if self.quality == "fast" and self.stack_method == "exact":
            out.append(("error", "a stack of exact cell averages needs Exact: choose Exact, or Point values"))
        if not self.stack_fields:
            out.append(("error", "no stack fields ticked"))
        if not binary_built("ps"):
            out.append(("error", f"PS-DTFE is not built ({build_hint()})"))
        if not self.sim or not self.snapshots or not root_ok(self.data_root) or not self.sim_path().is_dir():
            return out + _busy_problems()
        missing = [n for n in sorted(set(self.snapshots))
                   if not (self.sim_path() / f"snapdir_{n:03d}" / f"combined_{n:03d}.hdf5").is_file()]
        if missing:
            out.append(("error", "no merged snapshot (combined_NNN.hdf5) for " + _snaps_text(missing)
                                 + ": merge it on the Data tab"))
        plan = self.stack_plan()
        writers = stack_writers()
        for r in plan:
            st, where = r["state"], f"snapshot {r['snap']:03d}: {r['dir'].name}"
            busy = [pid for pid, args in writers
                    if writes_stack(args, self.sim, r["snap"], self.grid, r["dir"], self.stack_method)]
            if busy:            # (two runs of one stack: the same slices twice, and twice the memory)
                out.append(("error", f"{where} is being written now by another run (pid {busy[0]}, started outside "
                                     "this window): wait for it to finish, or stop it first"))
                continue
            if r["status"] == "unreadable":
                out.append(("error", f"{where}: its stack.json cannot be read ({st['error']}); move the folder away"))
            elif r["status"] == "other":
                same = st["method"] == self.stack_method and (st["slices"], st["nu"], st["nv"]) == (self.grid,) * 3
                out.append(("error", f"{where} holds " + (f"other fields ({', '.join(st['fields'])}): tick those to "
                                                         "continue it" if same else "another stack")
                                     + ", or move the folder away (it is never overwritten)"))
            elif r["status"] == "continue":
                out.append(("info", f"{where}: {st['written']} of {st['slices']} slices written; the job continues it"))
            elif r["status"] == "complete":
                out.append(("info", f"{where} is complete: nothing to compute"
                                    + (", only its column copy" if r["columns"] else "")))
        need = sum(r["left"] + r["columns"] for r in plan)
        if need:
            try:
                free = shutil.disk_usage(self.sim_path()).free
            except OSError:
                free = None
            margin = (STACK_MARGIN_GB + STACK_COLUMNS_MARGIN_GB * self.stack_columns) * 1e9
            if free is not None and need + margin > free:
                out.append(("error", f"not enough free disk: the stacks need {_size_gb(need)} more "
                                     f"(+{margin / 1e9:.0f} GB), {_size_gb(free)} is free on the data disk"))
            elif free is not None and need + margin + self.stack_run_bytes() > free:
                out.append(("warning", f"the disk is nearly full: each run also writes about "
                                       f"{_size_gb(self.stack_run_bytes())} of grids into the stack folder before "
                                       "they are copied in, so the last runs may not fit"))
        if self.run_mode != "performance":
            long = ("a large stack is a long run" if self.stack_sweeps()
                    else "a whole stack runs for hours (4096³: a day or more)")
            out.append(("info", f"Machine use {self.run_mode}: {long}; Performance gives it every core"))
        return out + _busy_problems()

    def stack_estimate(self) -> str:
        """The Grids tab's estimate line for a stack job: its size, what is left to write, the free disk."""
        plan = self.stack_plan() if self.sim and root_ok(self.data_root) and self.sim_path().is_dir() else []
        n = len(set(self.snapshots))
        text = (f"slice stack {self.grid}³, {_size_gb(self.stack_bytes())} per snapshot"
                + (" (+ its column copy)" if self.stack_columns else "")
                + (", in one run" if self.stack_sweeps()
                   else f", {self.stack_slices_per_run()} slices per run" if self.stack_method == "exact"
                   else ", point values"))
        if plan:
            need = sum(r["left"] + r["columns"] for r in plan)
            try:
                free = f", {_size_gb(shutil.disk_usage(self.sim_path()).free)} free"
            except OSError:
                free = ""
            text += f"   ·   {_size_gb(need)} to write{free}" if need else "   ·   complete"
            if n == 1:
                text += f"   ·   into snapdir_{plan[0]['snap']:03d}/{plan[0]['dir'].name}"
        return text + f"   ·   {n} snapshot{'s' if n != 1 else ''}"

    def to_dict(self) -> dict:
        return _with_advanced(self, asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "RunSpec":
        """A saved job: unknown keys dropped (a key the launcher does not know leaves its default), bad overrides too
        (__post_init__)."""
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# ---------------------------------------------------------------------- steps and quoting
@dataclass
class Step:
    """One command of a job: what the GUI runs, and shows, for it. tee: also copy the output to
    this file (the run log), exactly as '2>&1 | tee <file>' would."""
    label: str
    argv: list[str]
    env: dict[str, str]
    tee: str = ""
    after: str = ""         # the label of a step that must have exited 0 first (a merge after its download)

    def line(self) -> str:
        return shell(self.argv, self.env) + (f" 2>&1 | tee {_q(self.tee)}" if self.tee else "")


def _q(s: str) -> str:
    return s if re.fullmatch(r"[A-Za-z0-9_./:=+,-]+", s) else "'" + s.replace("'", "'\\''") + "'"


def _display_path(a: str) -> str:
    """Repo files repo-relative, the PATH python3 as 'python3'; everything else verbatim."""
    if a == PYTHON and shutil.which("python3") == a:
        return "python3"
    try:
        if not Path(a).is_absolute():
            return a
        rel = str(Path(a).relative_to(REPO_ROOT))
        return rel if "/" in rel else "./" + rel      # a repo-root binary must not be looked up on PATH
    except ValueError:
        return a


def shell(argv: list[str], env: dict[str, str]) -> str:
    """The terminal command for argv + added environment, runnable from the repository root."""
    return " ".join([f"{k}={_q(v)}" for k, v in env.items()]
                    + [_q(_display_path(argv[0]))] + [_q(_display_path(a)) for a in argv[1:]])


def script_text(steps: list[Step]) -> str:
    """(a step that waits for the one before it: only where that one succeeds)"""
    return "".join(("" if not k else " &&\n" if st.after and st.after == steps[k - 1].label else "\n") + st.line() for k, st in enumerate(steps))


def export_script(steps: list[Step], title: str, slurm: dict | None = None) -> str:
    """The job as a runnable bash script (run from the repository root, as the GUI does), or as a SLURM batch
    job for a cluster (e.g. Hábrók): slurm = {job_name, time, cpus, mem, partition, mail} (empty values are
    left out). Like the GUI, the script goes on after a failed step."""
    if slurm is not None:
        steps = [_cluster_step(st) for st in steps]
    lines = ["#!/usr/bin/env bash"]
    if slurm is not None:
        opts = [("job-name", slurm.get("job_name") or "dtfe"), ("time", slurm.get("time")),
                ("cpus-per-task", slurm.get("cpus")), ("mem", slurm.get("mem")),
                ("partition", slurm.get("partition")), ("output", "%x-%j.log")]
        if slurm.get("mail"):
            opts += [("mail-type", "END,FAIL"), ("mail-user", slurm["mail"])]
        lines += [f"#SBATCH --{k}={v}" for k, v in opts if v not in (None, "", 0)]
    lines += [f"# {title}",
              f"# exported by Lamina on {time.strftime('%Y-%m-%d %H:%M')}: {len(steps)} "
              f"command{'s' if len(steps) != 1 else ''}, run in order from the repository root",
              "# (on another machine: fix REPO and the data paths first)",
              f"REPO={_q(str(REPO_ROOT))}",
              'cd "$REPO" || exit 1']
    if slurm is not None:
        lines.append('export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"   # the binaries use OpenMP')
        lines.append("# machine use: performance on the cluster (the launcher's choice is for this machine)")
    lines += ["set -o pipefail", "failed=0"]
    marks = {}                  # a step that others wait for -> what its failure sets; they are left out then, as the app does
    for st in steps:
        if st.after:
            marks.setdefault(st.after, f"failed_{len(marks) + 1}")
    for st in steps:
        mark = f"{marks[st.label]}=1" if st.label in marks else ""
        lines.append(f"# {st.label}")
        if any(s.label == st.after for s in steps):
            said = _q(f"skipped: {st.label}: '{st.after}' failed")
            lines += [f'if [ -n "${{{marks[st.after]}:-}}" ]; then',
                      f"    echo {said} >&2; failed=$((failed + 1))" + (f"; {mark}" if mark else ""),
                      "else", _export_line(st, mark), "fi"]
        else:
            lines.append(_export_line(st, mark))
    lines += ['[ "$failed" -eq 0 ] || echo "$failed step(s) failed" >&2', 'exit "$failed"', ""]
    return "\n".join(lines)


def _cluster_step(st: Step) -> Step:
    """A step as a SLURM job runs it: its DTFE_RUN_MODE (a driver's knob) and its '--run-mode' value (a Custom step
    runs the binary itself) set to performance, in a copy (the job's own steps stay as they are)."""
    env, argv = dict(st.env), list(st.argv)
    if "DTFE_RUN_MODE" in env:
        env["DTFE_RUN_MODE"] = "performance"
    for i, a in enumerate(argv[:-1]):
        if a == "--run-mode":
            argv[i + 1] = "performance"
    return Step(st.label, argv, env, st.tee, st.after)


def _export_line(st: Step, mark: str = "") -> str:
    """One step of an exported script; 'mark': what a failure sets too."""
    if not st.tee:
        return st.line() + (f" || {{ failed=$((failed + 1)); {mark}; }}" if mark else " || failed=$((failed + 1))")
    log, part = _q(st.tee), _q(st.tee + ".partial")
    failed = _q(st.tee + ".failed")
    return (f"if {shell(st.argv, st.env)} 2>&1 | tee {part}; then\n"
            f"    mv -f {part} {log} && rm -f {failed}\n"
            f"else\n"
            f"    mv -f {part} {failed}; failed=$((failed + 1))" + (f"; {mark}\n" if mark else "\n") +
            "fi")


def _scratch_problems(scratch_dir: str) -> list[tuple[str, str]]:
    if not scratch_dir:
        return []
    sd = Path(scratch_dir).expanduser()
    if not sd.is_dir():
        return [("error", f"scratch directory does not exist: {sd}")]
    if "Mobile Documents" in str(sd.resolve()):
        return [("error", "the scratch directory is on iCloud Drive; the binary refuses it "
                          "(use a local path, e.g. /private/tmp/dtfe-scratch)")]
    return []


def machine_ram_gb() -> float:
    """This machine's physical memory in GB (0 when the OS will not say)."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return 0.0


def _run_option_problems(spec) -> list[tuple[str, str]]:
    """The shared run options: the quality and the machine use (an unknown one is an error; an OMP_NUM_THREADS the
    launcher inherited keeps its thread count in every mode, the binaries' rule) and the tessellation cache folder
    (local, existing: the binary refuses iCloud and does not create it -- the scripts do, the Custom run does not)."""
    out = []
    quality = getattr(spec, "quality", QUALITY_DEFAULT)
    if quality not in QUALITIES:
        out.append(("error", f"Quality: unknown value {quality} (exact or fast)"))
    mode = getattr(spec, "run_mode", "balanced")
    if mode not in RUN_MODES:
        out.append(("error", f"Machine use: unknown value {mode}"))
    if os.environ.get("OMP_NUM_THREADS"):
        out.append(("info", f"OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']} in the launcher's environment keeps "
                            "the thread count whatever the machine use"))
    tc = getattr(spec, "tess_cache", "")
    if tc:
        d = Path(tc).expanduser()
        if "Mobile Documents" in str(d.resolve()):
            out.append(("error", "the tessellation cache is on iCloud Drive; the binary refuses it (use a local "
                                 "folder, e.g. ~/Library/Caches/DTFE/tessellations)"))
        elif not d.is_dir() and isinstance(spec, CustomSpec):
            out.append(("error", f"tessellation cache folder does not exist: {d}"))
    return out


def _run_option_env(spec) -> dict[str, str]:
    """DTFE_MEM_BUDGET_GB (the auto-tuner's budget, an Advanced override: read by the binary itself, through any
    script; unset, the binary's own, the free memory) and TESSELLATION_CACHE (the run scripts' --tessellation-cache
    hook), only when set."""
    env = {}
    budget = job_memory_budget(spec)
    if budget > 0:
        env["DTFE_MEM_BUDGET_GB"] = f"{budget:g}"
    if getattr(spec, "tess_cache", ""):
        env["TESSELLATION_CACHE"] = str(Path(spec.tess_cache).expanduser())
    return env


def gpu_pin_env(gpu: bool | None) -> dict[str, str]:
    """DTFE_GPU for every program or driver the launcher starts, from a job's device (QualityMode.gpu): 'auto' for
    None (Automatic: the program picks its device), '1' for the GPU, '0' for the CPU. Pinned, never left unset:
    install_gui_app.sh imports every DTFE_* from the login shell, and a DTFE_GPU there must not decide."""
    return {"DTFE_GPU": "auto" if gpu is None else "1" if gpu else "0"}


def zoom_gpu(cmd) -> bool | None:
    """The device an exact zoom's run is pinned to (gpu_pin_env, from the command it runs): PS-DTFE's exact cell
    averages on the favor's default device (FAVOR_DEFAULT: Accuracy's CPU, the quicker one), standard DTFE's the
    program's pick (None)."""
    exe = Path(str(cmd[0])).name if cmd else ""
    return False if exe.startswith("PS-DTFE") and FAVOR_DEFAULT == "accuracy" else None


def ps_run_env(spec) -> dict[str, str]:
    """run_ps_dtfe.sh's run switches as a Grids or Pipeline job pins them (spelled out both ways: a stray export
    cannot leak in): the device (gpu_pin_env: 'auto' unless a Device override is passed; -m only switches the GPU
    on), the parallel triangulation and the merge order of its quality (spec.mode()), and the start-over tick."""
    m = spec.mode()
    on = lambda b: "1" if b else "0"
    return {**gpu_pin_env(m.gpu), "PARALLEL_TRIANGULATION": on(m.parallel_triangulation),
            "PS_MERGE": "index-order" if m.ordered_merge else "completion-order",
            "DTFE_RESUME": on(not spec.start_over), "DTFE_RUN_MODE": spec.run_mode, "GPU_SHARE": m.gpu_share}


def ps_exact_env(exact: bool) -> dict[str, str]:
    """run_ps_dtfe.sh's deposit knob, spelled out both ways: DTFE_EXACT_AVERAGE (the knob both drivers read; a login
    export of it must not turn the job's choice around, and without the pin a SUBSAMPLES export would make the
    driver sample)."""
    return {"DTFE_EXACT_AVERAGE": "1" if exact else "0"}


def _root_problems(data_root: str) -> list[tuple[str, str]]:
    if not str(data_root).strip():
        return [("error", "no data root: choose the folder that holds the simulations (the Data root field, or Setup)")]
    root = Path(data_root).expanduser()
    return [] if root.is_dir() else [("error", f"data root not found: {root} (an external disk that is unplugged?)")]


def _busy_problems() -> list[tuple[str, str]]:
    """Another run on the machine is a warning (two production runs do not fit in memory together); a resident
    query server is told with its memory (a 24 GB server beside a large run can make the Mac swap), nothing
    more -- the auto-tuner's budget already starts from the free memory."""
    procs = dtfe_processes()
    out = []
    if procs["runs"]:
        out.append(("warning", "already running: " + ", ".join(f"{name} (pid {pid}{_gb_text(gb)})"
                                                                for pid, name, gb in procs["runs"])
                               + "; two production runs do not fit in memory together"))
    if procs["servers"]:
        out.append(("info", "a tessellation loaded in Explore: " + ", ".join(f"{name} (pid {pid}{_gb_text(gb)})"
                                                                         for pid, name, gb in procs["servers"])
                            + "; a large run has to fit beside it (Unload it on Explore's Zoom tab if it does not)"))
    return out


# ---------------------------------------------------------------------- memory check
# run_ps_dtfe.sh (and run_dtfe.sh) AUTO_TUNE_REPORT=1 prints, per snapshot, what the binary's
# own auto-tuner would decide and how much memory it predicts -- the same model and stream estimate a real run uses.
# The binary itself (a custom-snapshot run) prints the line without 'snap=': it is keyed 0.
_REPORT = re.compile(r"AUTO-TUNE-REPORT (?:snap=(\d+) )?(\w+=.*)$")


def parse_reports(text: str) -> dict[int, dict]:
    """{snapshot: {partition, mc, predicted_gb, budget_gb, ..., over_budget, device}} from report output (the
    script's lines carry 'snap=NNN'; the bare binary's line is snapshot 0)."""
    import results as R
    text = strip_ansi(text)
    out, run_start, pos = {}, 0, 0
    for line in text.splitlines(keepends=True):
        start, pos = pos, pos + len(line)
        if line.startswith("RUNNING: "):
            run_start = start
            continue
        m = _REPORT.search(line.rstrip("\r\n"))
        if not m:
            continue
        rec = {}
        for kv in m.group(2).split():
            k, _, v = kv.partition("=")
            try:
                rec[k] = int(v) if k in ("partition", "mc", "over_budget") else float(v)
            except ValueError:
                pass
        device = R.read_device(text, run_start, start)
        if device:
            rec["device"] = device
        out[int(m.group(1) or 0)] = rec
    return out


def report_split_text(rec: dict, estimator: str, dim: int = 3) -> str:
    """How a report's plan reads: PS-DTFE runs 'mc' of its partitions at a time; standard DTFE runs its
    partitions one after another, each triangulated by 'mc' threads (sub-boxes) at once -- the same report line, two
    meanings of mc (auto_tune.h AutoTuneReport)."""
    p, mc = int(rec.get("partition", 1)), int(rec.get("mc", 1))
    power = "²" if dim == 2 else "³"
    if estimator == "ps":
        return f"{p}{power} partitions, {mc} at a time" if p > 1 else "one tessellation"
    threads = f"{mc} thread{'s' if mc != 1 else ''}"
    return f"{p}{power} partitions one after another, {threads} each" if p > 1 else f"one domain, {threads}"


def _memory_key(spec, ignore: tuple) -> str:
    """The settings that change a run's memory, as a string (check results are kept per key). An Advanced override
    the job does not pass (advanced_refused) is left out: it changes no command, so neither the check's answer."""
    import json
    d = {k: v for k, v in spec.to_dict().items() if k not in ignore}
    if "advanced" in d:
        refused = advanced_refused(spec)
        d["advanced"] = {k: v for k, v in d["advanced"].items() if k not in refused}
        if not d["advanced"]:
            del d["advanced"]
    return json.dumps(d, sort_keys=True)


ADAPTIVE_MIN_NU = 1024          # the adaptive plane size never goes below this


# ---------------------------------------------------------------------- pipeline
POINTEVAL_DERIVATIVE_SMOOTH = 10.0   # == dtfelib.pointeval.DERIVATIVE_SMOOTH (not imported: it pulls in matplotlib)
POINTEVAL_FIELDS = ("density", "streams", "speed", "dispTrace", "dispMag", "velDiv", "velShear", "velVort",
                    "denGradMag")    # == the keys of dtfelib.pointeval.STYLES (plot_pointeval.py --maps)
PLANE_GHOSTING_MIN = 16              # lamina plane: fewer planes across a slab ghost every inclined structure
# the options that only change the figures: they do not enter the memory key
PIPELINE_RENDER_KEYS = ("render", "render_fields", "render_project", "render_smooth", "render_smooth_derivatives",
                        "render_fixed_range", "render_force")
# what run_ps_pipeline.sh reads itself; everything else in command()'s environment is for run_ps_dtfe.sh
# (DTFE_GPU is run_ps_dtfe.sh's knob too: the pipeline's memory check hands it on)
PIPELINE_ONLY_KEYS = ("SIMS", "SNAPS", "NU", "AXIS", "CENTER", "PLANES", "THICKNESS", "SUPERSAMPLE", "PLANE_WINDOW",
                      "GRID_SIZE", "FORCE", "DRY_RUN", "PYTHON")


def face_gradient_applies(spec) -> bool:
    """Does this PS-DTFE job qualify for the face gradient (duck-typed: Grids, Pipeline and Custom jobs)? The binary's
    rule (src/user_options.cc faceGradientBlocker) on its quality's settings (spec.mode()): the exact deposit, no halo
    release, 3D."""
    m = spec.mode()
    return (m.deposit == "exact"
            and not getattr(spec, "halo_release", 0.0) > 0 and getattr(spec, "dim", 3) == 3)


def face_gradient_env(spec) -> str:
    """The velocity gradient's route of a PS-DTFE job, as run_ps_dtfe.sh's FACE_GRADIENT: '1' (--face-gradient) where
    its quality asks for the face gradient (spec.mode()) and the job qualifies, '' (the binary's default, which
    keeps the stream average there and says why in the run log) where it does not qualify."""
    if not spec.mode().face_gradient:
        return "0"
    return "1" if face_gradient_applies(spec) else ""


def face_route_on(spec) -> bool:
    """Does this job's run take the face gradient and keep its full grids (grids_gb)? A PS-DTFE job (duck-typed:
    Grids, Pipeline and Custom; a job without an estimator is the Pipeline's) whose route is the face gradient
    (face_gradient_env '1')."""
    return getattr(spec, "estimator", "ps") == "ps" and face_gradient_env(spec) == "1"


def _quality_problems(spec, derivatives: bool = True) -> list[tuple[str, str]]:
    """What a PS-DTFE job's quality leaves out (Grids, Pipeline and Custom jobs, duck-typed), said before the run."""
    m, out = spec.mode(), []
    if derivatives and any(f in _FROM_GRADIENT for f in spec.fields) and not face_gradient_applies(spec):
        if m.deposit != "exact":
            out.append(("info", "Fast: PS-DTFE's velocity derivatives are the stream average"))
        elif m.face_gradient:
            out.append(("info", "Exact with halo release, or in 2D: the velocity derivatives are the stream average; "
                                "no mass-flux divergence"))
    if m.deposit != "exact" and spec.caustics:
        out.append(("info", "Fast with caustics: the classes are recorded per sample point; some fold cells show "
                            "none"))
    return out


def _ps_option_problems(spec) -> list[tuple[str, str]]:
    """The phase-space run options' checks, shared by the Grids and Pipeline jobs (duck-typed on the option names
    both carry: fields, caustics, caustic_cusps, run_mode; the quality's settings from spec.mode())."""
    m = spec.mode()
    out: list[tuple[str, str]] = []
    if not spec.fields:
        out.append(("error", "no fields selected"))
    if spec.caustic_cusps and not spec.caustics:
        out.append(("error", "caustic cusps need 'caustics' switched on"))
    if spec.caustic_cusps and m.gpu:            # (a Device GPU or CPU + GPU the job passes: not on Automatic)
        out.append(("warning", "caustic cusps are a CPU-deposit pass; the GPU run leaves them to the CPU"))
    out += _quality_problems(spec)
    return out


def _num(v: float) -> str:
    """A float for a script argument that reads back as the same float ('%g' kept six digits, so the
    launcher compared other numbers than the sidecar held): whole numbers plain, others as repr."""
    v = float(v)
    return str(int(v)) if v == int(v) else repr(v)


def words(text) -> list[str]:
    """A free-text list option as typed ('2, 4 8', 'density,velDiv'): its words, commas and spaces alike. The
    scripts take space-separated lists, so each word goes into the command as its own argument."""
    return str(text).replace(",", " ").split()


def grids_gb(grid: int, fields: list[str], precision: str = "single", dim: int = 3, face: bool = False,
             twins: str = "all") -> float:
    """The full-resolution grids a run holds at once at its peak, in GB (roughly: src/auto_tune.cc has the exact
    model): the deposited grids throughout. 'twins': the face gradient's stream-average twins as PS_STREAM_TWINS
    words ('all' the binary's default; 'none' or empty none, and no stream average deposited)."""
    words = set(twins.replace(",", " ").split())
    every = "all" in words
    none = not every and (not words or "none" in words)
    b = 8 + sum(_FIELD_BYTES.get(f, 12) for f in fields if f not in _POST_FIELDS)   # + stream counts/weights
    before, after = 0, sum(_FIELD_BYTES[f] for f in fields if f in _POST_FIELDS)
    if any(f in _FROM_GRADIENT for f in fields):
        face3 = face and dim == 3                           # (the face gradient is 3D only)
        b += _GRADIENT_BYTES                                # (the gradient the derivatives are made from)
        if face3:
            kept = 4 + (4 if not none and (every or "divergence" in words) else 0) + sum(
                _FACE_TWIN_BYTES.get(f, 0) for f in fields if every or f[:-2] in words)
            before = (_FACE_SUM_BYTES + kept
                      + (0 if "velocity_a" in fields else _FIELD_BYTES["velocity_a"]))
            after += kept
    b += max(before, after)
    if precision == "double":
        b *= 2                                              # Real = double: every grid twice the bytes
    return grid ** dim * b / 1e9


PRECISIONS = ("single", "double")
PRECISION_TEXT = {"single": "single precision (the default)",
                  "double": "double precision: positions and fields in float64 from the input read onward, "
                            "about twice the memory"}


DIMS = (3, 2)
DIM_TEXT = {3: "3D", 2: "2D: a snapshot in a plane (two-column coordinates; the 2D programs, CPU only)"}

# The machine use: how hard a run may lean on the machine (both binaries' '--run-mode' and DTFE_RUN_MODE, which the
# drivers hand on). Balanced is the launcher's and the binaries' default (a driver given no mode leaves it to the
# binary); performance is the default inside a batch job (SLURM_JOB_ID or PBS_JOBID set), and a SLURM export names it.
# Each mode's menu text and its item tip (at most two lines).
RUN_MODES = ("gentle", "balanced", "performance")
RUN_MODE_TEXT = {
    "gentle": ("Gentle: the machine stays fully usable",
               "Half the performance cores and short GPU buffers, and on Linux a lower priority:\n"
               "the machine stays usable while the run takes what is left."),
    "balanced": ("Balanced: most of the machine (the default)",
                 "The performance cores less a quarter and short GPU buffers:\n"
                 "the display never waits on the GPU."),
    "performance": ("Performance: the fastest run",
                    "Every core and long GPU buffers; an Exact phase-space run split into partitions\n"
                    "also deposits on the free cores. The programs' default inside a batch job."),
}


def binary_name(estimator: str, precision: str = "single", dim: int = 3) -> str:
    """The binary a job runs: PS-DTFE / DTFE, then '-2d' for the 2D set ('make ... DIM=2') and
    '-double' for the double-precision pair -- the Makefile's names (PS-DTFE-2d-double)."""
    return (("PS-DTFE" if estimator == "ps" else "DTFE") + ("-2d" if dim == 2 else "")
            + ("-double" if precision == "double" else ""))


def binary_built(estimator: str, precision: str = "single", dim: int = 3) -> bool:
    return (REPO_ROOT / binary_name(estimator, precision, dim)).is_file()


def build_hint(precision: str = "single", dim: int = 3) -> str:
    """The make call that builds a pair (the targets are DTFE and PS-DTFE whatever the set)."""
    args = ["make", "DTFE", "PS-DTFE"] + (["DIM=2"] if dim == 2 else []) + (["DOUBLE=1"] if precision == "double" else [])
    return " ".join(args)


def _precision_problems(estimator: str, precision: str, dim: int = 3) -> list[tuple[str, str]]:
    if precision not in PRECISIONS:
        return [("error", f"unknown precision '{precision}' (single or double)")]
    if precision == "double" and not binary_built(estimator, "double", dim):
        gpu = "" if dim == 2 else ", with METAL=1 on Apple Silicon"
        return [("error", f"the double-precision program {binary_name(estimator, 'double', dim)} is not built: "
                          + ("Setup builds the pair (or " if dim == 3 else "build it with ")
                          + f"'{build_hint('double', dim)}'{gpu}" + (")" if dim == 3 else ""))]
    return []


def _plot_env(data_root: str, sim: str) -> dict[str, str]:
    # DTFE_SIM keeps python/dtfelib/config.py (box size, figure names) on the plotted simulation;
    # MPLBACKEND=Agg because several scripts end in plt.show(), which would block a GUI run
    return {"DTFE_DATA_ROOT": str(data_root), "DTFE_SIM": sim, "MPLBACKEND": "Agg"}


# ---------------------------------------------------------------------- figures
@dataclass(frozen=True)
class Opt:
    """One option of a figure set. kind: bool | int | float | choice | text | plane | multi (a checklist of
    'choices', the value a comma-separated string of the ticked ones). limits: a float's (min, max,
    decimals) when the default box."""
    key: str
    label: str
    kind: str
    default: object
    choices: tuple = ()
    help: str = ""
    limits: tuple = ()
    row: str = ""


# analyze.py's core plot scripts (its PLOT_SCRIPTS: kept equal by the runspec test)
CORE_SCRIPTS = ("plot_DTFE.py", "plot_velDiv_den.py", "plot_eigenvalues.py", "plot_shear_triaxial.py",
                "plot_PDF_CDF.py", "plot_contour_filter.py", "plot_shape_filter.py", "plot_ellipses_contour_3D.py",
                "plot_marked_correlation_BBKS.py", "plot_smoothing_comparison.py", "plot_phi_delta.py",
                "plot_tidal_correlation.py")
POINTEVAL_DERIV_SMOOTH = 10.0   # dtfelib.pointeval.DERIVATIVE_SMOOTH (plot_pointeval's own default): the runspec test
DENSITY_LIMITS = (0.0, 1e7, 4)  # rho/rho_bar: TNG100-3-Dark z=0 reaches 2.3e5 (99.99th pct 913); voids go below 0.01


@dataclass(frozen=True)
class FigureSet:
    key: str
    title: str
    script: str             # path under python/
    per: str                # "snapshot" (one call each) | "series" (one call, all) | "sim"
    about: str
    output: str             # where under FIGURES_ROOT the figures land
    common: bool = True     # takes dtfelib's --estimator/--prefix/--smooth
    opts: tuple = ()


_REF = Opt("ref", "Reference snapshot", "int", 99, help="The snapshot the tracking starts from")
_RAW = Opt("raw", "Unaveraged fields", "bool", False,
           help="The raw fields instead of the volume-averaged ones")
_PLANE = Opt("plane", "Image plane", "plane", "",
             help="the plane sidecar (.json) the .pts_* files were evaluated on")
# the common cross-box smoothing (contract G2): python/dtfelib/config.py's, one number for every Python user;
# 2.1625 (10.0002 TNG100-3-Dark cells) while a config predates the constant
CROSSBOX_SMOOTH_MPC = float(getattr(config, "CROSSBOX_SMOOTHING_MPC", 2.1625))
# the void figure sets' common options share one 'Void options' row on each set's page (radius, smoothing, overlaps)
VOID_ROW = "Void options"
# the void scripts' smoothing in Mpc: the same physical scale in every box, the minima window following
_SMOOTH_MPC = Opt("smooth_mpc", "smoothing (Mpc)", "float", 0.0,
                  help=f"0 = the default, 10 cells. E.g. {CROSSBOX_SMOOTH_MPC:g}, TNG100's 10 cells: TNG50, TNG100 and TNG300 then find the same voids; "
                       "the outputs get their own names", limits=(0.0, 100.0, 4), row=VOID_ROW)
_RADIUS = Opt("radius", "radius", "choice", "r_v", ("r_v", "r_eff"),
              help="r_v: the measured radius, where the smoothed density around the void rises back to the mean; "
                   "r_eff: the ellipsoid fit's curvature length, about 1.75 r_v", row=VOID_ROW)
_OVERLAPS = Opt("keep_overlaps", "keep overlapping voids", "bool", False,
                help="also the voids whose centre lies inside the region of a deeper void", row=VOID_ROW)

CROSSBOX_SIMS = "TNG50-3-Dark TNG100-3-Dark TNG300-3-Dark"     # the boxes the launcher's cross-box figure compares

# plot_void_halos.py's options (its DEFAULTS; only a changed value reaches the command)
HALO_ROW, CUT_ROW, SHELL_ROW, BIAS_ROW, CENSUS_ROW, STATS_ROW = (
    "Halos", "Halo cut", "Shells", "Bias", "Census", "Statistics")
VOID_HALO_OPTS = (
    Opt("halos", "kind", "choice", "groups", ("groups", "centrals", "subhalos"),
        help="groups: FoF groups; centrals: each group's central subhalo; subhalos: every subhalo", row=HALO_ROW),
    Opt("mass", "mass", "choice", "default", ("default", "m200c", "m200m", "fof", "subhalo"),
        help="default: M200c for groups, the subhalo mass otherwise; subhalos have only their own mass",
        row=HALO_ROW),
    Opt("halo_source", "from", "choice", "auto", ("auto", "catalogue", "trees"),
        help="auto: the snapshot's group catalogue when it has one, else the merger trees", row=HALO_ROW),
    Opt("min_particles", "min particles", "int", 100, help="halos with fewer particles are left out", row=CUT_ROW),
    Opt("mass_edges", "mass bins (Msun)", "text", "",
        help="lower edges, space-separated, the last bin open; empty: 1, 10 and 100 times the smallest halo",
        row=CUT_ROW),
    Opt("x_max", "out to R", "float", 3.0, help="the outermost shell, in void radii", limits=(0.5, 20.0, 2),
        row=SHELL_ROW),
    Opt("x_bins", "shells", "int", 30, row=SHELL_ROW),
    Opt("hmf_x", "mass function within R", "float", 0.5,
        help="the void mass function counts the halos within this many void radii (of the radius picked beside)",
        limits=(0.1, 10.0, 2), row=SHELL_ROW),
    Opt("hmf_radius", "R", "choice", "crossing", ("crossing", "delta08", "ridge", "r_eff"),
        help="crossing: R_v, the first radius where the smoothed density on the shell is back at the mean; delta08: where "
             "the mean density inside is 0.2 of the mean",
        row=SHELL_ROW),
    Opt("fit_x", "fit to R", "float", 0.0, help="the linear bias fit uses the shells out to here; 0: all",
        limits=(0.0, 20.0, 2), row=BIAS_ROW),
    Opt("bias_min_delta", "min |delta_m|", "float", 0.1,
        help="the per-shell bias only where the matter contrast is at least this far from 0", limits=(0.0, 1.0, 3),
        row=BIAS_ROW),
    Opt("census", "radii (R)", "text", "0.5 1 2", help="the census counts the halos within these radii",
        row=CENSUS_ROW),
    Opt("randoms", "randoms", "int", 10, help="random spheres per void for the census; 0: none", row=CENSUS_ROW),
    Opt("massive", "massive (Msun)", "text", "1e13 1e14",
        help="each void records how far the nearest halo above each of these masses lies", row=CENSUS_ROW),
    Opt("sample", "Voids", "choice", "resolved", ("resolved", "deep"),
        help="deep: only the voids whose centre is below the deep-void threshold"),
    _RADIUS, _OVERLAPS, _SMOOTH_MPC,
    Opt("n_boot", "bootstrap", "int", 200, help="bootstrap resamples over the voids", row=STATS_ROW),
    Opt("min_count", "min voids", "int", 5, help="voids a size bin needs to be stacked", row=STATS_ROW),
    Opt("seed", "seed", "int", 0, help="seed of the bootstrap and the random spheres", row=STATS_ROW),
)

# the halo analyses' options (plot_halo_assembly.py, plot_phase_halos.py: their DEFAULTS; only a changed value reaches
# the command, each option its script's flag of the same name)
_HALO_KIND = lambda dflt: (                                                          # noqa: E731
    Opt("halos", "kind", "choice", dflt, (dflt,) + tuple(k for k in ("groups", "centrals", "subhalos") if k != dflt),
        help="groups: FoF groups; centrals: each group's central subhalo; subhalos: every subhalo", row=HALO_ROW),
    Opt("mass", "mass", "choice", "default", ("default", "m200c", "m200m", "fof", "subhalo"),
        help="default: M200c for groups, the subhalo mass otherwise; subhalos have only their own mass",
        row=HALO_ROW),
    Opt("halo_source", "from", "choice", "auto", ("auto", "catalogue", "trees"),
        help="auto: the snapshot's group catalogue when it has one, else the merger trees", row=HALO_ROW),
    Opt("min_particles", "min particles", "int", 100, help="halos with fewer particles are left out", row=CUT_ROW),
    Opt("mass_edges", "mass bins (Msun)", "text", "",
        help="lower edges, space-separated, the last bin open; empty: 1, 10 and 100 times the smallest halo",
        row=CUT_ROW))
ASSEMBLY_ROW, WEB_ROW = "Assembly", "Environment"
HALO_ASSEMBLY_OPTS = _HALO_KIND("centrals") + (
    Opt("formation_fraction", "formation at M/M0", "float", 0.5,
        help="z_f: where the main branch first falls below this fraction of today's mass", limits=(0.05, 0.95, 2),
        row=ASSEMBLY_ROW),
    Opt("accretion_dlna", "accretion over dln a", "float", 0.405465,
        help="Gamma = dlnM/dlna over this step back in ln a (default ln 1.5)", limits=(0.01, 3.0, 6), row=ASSEMBLY_ROW),
    Opt("major_ratio", "major merger", "float", 0.25, help="the smallest maxpast mass ratio of a major merger",
        limits=(0.01, 1.0, 3), row=ASSEMBLY_ROW),
    Opt("minor_ratio", "minor merger", "float", 0.1, help="the smallest of a minor one", limits=(0.001, 1.0, 3),
        row=ASSEMBLY_ROW),
    Opt("merger_z", "mergers since z", "float", 2.0, help="mergers are counted since this redshift",
        limits=(0.0, 20.0, 2), row=ASSEMBLY_ROW),
    Opt("web", "web class", "choice", "tidal", ("tidal", "caustic", "none"),
        help="tidal: the eigenvalues of the tidal tensor at the halo (Hahn et al. 2007); caustic: the collapse "
             "class of a run with caustics; none", row=WEB_ROW),
    Opt("web_smooth_mpc", "tidal smoothing (Mpc)", "float", 3.0, limits=(0.0, 50.0, 2), row=WEB_ROW),
    Opt("lambda_th", "lambda_th", "float", 0.0, help="the web class's eigenvalue threshold", limits=(-5.0, 5.0, 3),
        row=WEB_ROW),
    Opt("x_edges", "r / R_v bins", "text", "0 0.5 1 1.5 2 3 5",
        help="edges of the nearest-void distance bins, in void radii, the last bin open", row=WEB_ROW),
    Opt("sample", "Voids", "choice", "resolved", ("resolved", "deep"),
        help="deep: only the voids whose centre is below the deep-void threshold"),
    _RADIUS, _OVERLAPS, _SMOOTH_MPC,
    Opt("rank_dex", "rank at fixed mass (dex)", "float", 0.2,
        help="z_f and Gamma ranked among the halos within mass bins this wide", limits=(0.01, 2.0, 3), row=STATS_ROW),
    Opt("n_boot", "bootstrap", "int", 200, help="bootstrap resamples over the halos", row=STATS_ROW),
    Opt("min_count", "min halos", "int", 10, help="halos a bin needs to be stacked", row=STATS_ROW),
    Opt("seed", "seed", "int", 0, row=STATS_ROW),
)
PHASE_ROW, PROFILE_ROW, SPLASH_ROW = "Phase space", "Profiles", "Splashback"
PHASE_HALO_OPTS = _HALO_KIND("groups") + (
    Opt("streams", "stream count", "choice", "streams", ("streams", "cell_streams"),
        help="streams: the run's volume-averaged stream count; cell_streams: the streams found per cell "
             "(--ps-cell-streams or lamina streams)", row=PHASE_ROW),
    Opt("stream_edges", "stream bins", "text", "3 10 30 100",
        help="edges of the multi-stream bins after the single-stream one, the last open", row=PHASE_ROW),
    Opt("particles", "particles", "choice", "auto", ("auto", "yes", "no"),
        help="every particle in its cell for the FoF / non-FoF split (auto: when the chunks are on disk)",
        row=PHASE_ROW),
    Opt("x_max", "out to R200", "float", 3.0, help="the outermost profile shell", limits=(0.5, 20.0, 2),
        row=PROFILE_ROW),
    Opt("x_bins", "shells", "int", 15, row=PROFILE_ROW),
    Opt("profile_min_cells", "min R200 (cells)", "float", 2.0,
        help="profiles only for halos whose R200 spans at least this many grid cells", limits=(0.0, 50.0, 2),
        row=PROFILE_ROW),
    Opt("n_boot", "bootstrap", "int", 200, help="bootstrap resamples over the halos", row=STATS_ROW),
    Opt("min_count", "min halos", "int", 5, help="halos a mass bin needs for its stacked profile", row=STATS_ROW),
    Opt("seed", "seed", "int", 0, row=STATS_ROW),
    Opt("boundary", "boundary", "choice", "steepest", ("steepest", "fraction"),
        help="the phase-space boundary: steepest (where the stream count falls most steeply, the outermost caustic, "
             "found as the density's splashback radius is) or fraction (where the multi-stream fraction falls below "
             "the level)", row=SPLASH_ROW),
    Opt("boundary_level", "fraction level", "float", 0.5, help="the multi-stream fraction of the fraction boundary",
        limits=(0.05, 0.95, 2), row=SPLASH_ROW),
    Opt("log_x_max", "log profiles to R200", "float", 6.0,
        help="the log-spaced profiles (stream count, grid and particle density) from 0.1 R200 out to this",
        limits=(1.5, 20.0, 1), row=SPLASH_ROW),
    Opt("log_bins", "log bins", "int", 60,
        help="log-spaced bins of those profiles (60: about Diemer & Kravtsov 2014's spacing)", row=SPLASH_ROW),
    Opt("sg_window", "slope window", "int", 15,
        help="the Savitzky-Golay window of the log slopes, in bins (odd; 15 as More et al. 2015)", row=SPLASH_ROW),
    Opt("rho_min_particles", "min particles (density)", "int", 1000,
        help="the particles' density profile only for halos with this many particles", row=SPLASH_ROW),
    Opt("dk14", "DK14 fit", "choice", "fixed", ("fixed", "free", "none"),
        help="fit Diemer & Kravtsov's (2014) profile to the stacked densities and take R_sp where it is steepest "
             "(O'Neil et al. 2021): fixed (beta and gamma as Diemer & Kravtsov, alpha from the peak height), free (all "
             "eight parameters) or none", row=SPLASH_ROW),
    Opt("rho_satellites", "satellites (density)", "choice", "keep", ("keep", "remove"),
        help="the particles' density profiles with the satellite subhalos' particles (keep, as the stacked profiles "
             "of Diemer & Kravtsov and More et al.) or without them (the smooth matter, as Mansfield et al. 2017)",
        row=SPLASH_ROW),
    Opt("accretion", "splashback test", "bool", False,
        help="each halo's accretion rate Gamma from the merger trees; the slopes, the splashback radius and the "
             "phase-space boundary per Gamma bin beside the fits of More, Diemer & Kravtsov (2015) and Diemer (2020)",
        row=SPLASH_ROW),
    Opt("gamma", "Gamma", "choice", "dyn", ("dyn", "dlna"),
        help="dyn: over one crossing time (Diemer 2017's Gamma_dyn, what the Diemer 2020 fit takes); dlna: over "
             "ln a = ln 1.5 (More et al. 2015)", row=SPLASH_ROW),
    Opt("gamma_mass", "Gamma from", "choice", "m200m", ("m200m", "subhalo"),
        help="the mass along the main branch: the group's M200m where the subhalo is its central, or SubhaloMass",
        row=SPLASH_ROW),
    Opt("gamma_edges", "Gamma bins", "text", "0.5 1.5 3",
        help="edges of the accretion-rate bins, the first and last open", row=SPLASH_ROW),
)
TORQUE_ROW, IC_ROW = "Tidal torques", "Initial conditions"
TIDAL_TORQUE_OPTS = (
    Opt("halos", "kind", "choice", "groups", ("groups", "centrals"),
        help="groups: every dark matter particle of each FoF group (as Porciani et al. 2002); centrals: each group's "
             "central subhalo, its bound particles", row=HALO_ROW),
    Opt("mass", "mass", "choice", "default", ("default", "fof", "m200c", "m200m", "subhalo"),
        help="the mass of the mass bins; default: the FoF mass for groups, the subhalo mass for centrals (the "
             "Lagrangian radius always takes the particles' own mass)", row=HALO_ROW),
    Opt("min_particles", "min particles", "int", 300,
        help="halos with fewer particles are left out (below about 300 the spin's direction is mostly noise)",
        row=CUT_ROW),
    Opt("mass_edges", "mass bins (Msun)", "text", "",
        help="lower edges, space-separated, the last bin open; empty: 1, 10 and 100 times the smallest halo",
        row=CUT_ROW),
    Opt("tidal_from", "contrast from", "choice", "velocity", ("velocity", "density"),
        help="the initial contrast the tidal tensor comes from: velocity (-div v / (a H f), free of the glass's "
             "sampling noise) or density (the particles' own, cloud in cell)", row=IC_ROW),
    Opt("grid", "grid cells", "int", 0,
        help="cells per side of the initial fields; 0: the largest fast FFT size up to the particles' cube root, at "
             "most 512", row=IC_ROW),
    Opt("smooth_factor", "top-hat / R_L", "float", 1.0,
        help="the tidal tensor's top-hat radius in Lagrangian radii (1: Porciani et al.)", limits=(0.05, 10.0, 2),
        row=TORQUE_ROW),
    Opt("scale_scan", "scan (R_L)", "text", "0.5 0.71 1 1.41 2",
        help="the comparisons also at these top-hat radii, in Lagrangian radii", row=TORQUE_ROW),
    Opt("cos_bins", "cosine bins", "int", 20, help="bins of the cosine distributions", row=STATS_ROW),
    Opt("n_boot", "bootstrap", "int", 200, help="bootstrap resamples over the halos", row=STATS_ROW),
    Opt("min_count", "min halos", "int", 10, help="halos a mass bin needs for its statistics", row=STATS_ROW),
    Opt("seed", "seed", "int", 0, row=STATS_ROW),
)
SAT_ROW, ORBIT_ROW = "Satellites", "Orbits"
SATELLITE_OPTS = (
    Opt("radius", "host radius", "choice", "m200m", ("m200m", "m200c"),
        help="the hosts' R200 and M200: mean density (R200m, where the splashback radius is measured) or critical",
        row=HALO_ROW),
    Opt("host_min_particles", "min particles (host)", "int", 1000,
        help="hosts: FoF centrals whose M200 is at least this many particles", row=CUT_ROW),
    Opt("min_particles", "min particles (satellite)", "int", 100,
        help="satellites: at least this many particles, at their peak or now", row=CUT_ROW),
    Opt("select", "cut on", "choice", "peak", ("peak", "now"),
        help="the satellites' particle cut on their peak mass (the stripped ones stay in) or their mass now",
        row=CUT_ROW),
    Opt("mass_edges", "host-mass bins (Msun)", "text", "",
        help="lower edges, space-separated, the last bin open; empty: 1, 10 and 100 times the smallest host",
        row=CUT_ROW),
    Opt("x_max", "reach (R200)", "float", 3.0,
        help="distinct halos within this many R200 of a more massive host are its satellites too (FoF members always "
             "are): the backsplash halos", limits=(1.0, 10.0, 1), row=SAT_ROW),
    Opt("no_merged", "leave out merged", "bool", False,
        help="leave out the satellites that merged into the hosts (their measured merging times against Boylan-Kolchin "
             "et al. 2008)", row=SAT_ROW),
    Opt("web", "tidal axes", "choice", "auto", ("auto", "tidal", "none"),
        help="the infall directions against the tidal axes at the host (Libeskind et al. 2014); auto: when the "
             "snapshot has a density grid", row=SAT_ROW),
    Opt("web_smooth_mpc", "tidal smoothing (Mpc)", "float", 3.0, help="the tidal tensor's Gaussian smoothing",
        limits=(0.0, 50.0, 1), row=SAT_ROW),
    Opt("x_edges", "r / R200 bins", "text", "0 0.25 0.5 0.75 1 1.25 1.5 2 2.5 3",
        help="edges of the r / R200 bins of the fractions today", row=ORBIT_ROW),
    Opt("t_edges", "infall-time bins (Gyr)", "text", "0 1 2 3 4 6 8 10 14",
        help="edges of the time-since-infall bins of the mass loss", row=ORBIT_ROW),
    Opt("mu_edges", "mass-ratio bins", "text", "0.003 0.01 0.03 0.1 0.3 1",
        help="edges of the infall mass-ratio bins of the merging times", row=ORBIT_ROW),
    Opt("splash_mu_max", "apocentres below ratio", "float", 0.03,
        help="the first apocentres' percentiles take satellites below this infall mass ratio (little dynamical "
             "friction)", limits=(0.0001, 1.0, 4), row=ORBIT_ROW),
    Opt("n_examples", "example orbits", "int", 8, help="example orbits about the most massive host", row=ORBIT_ROW),
    Opt("n_boot", "bootstrap", "int", 200, help="bootstrap resamples over the hosts", row=STATS_ROW),
    Opt("min_count", "min satellites", "int", 10, help="satellites a statistic needs", row=STATS_ROW),
    Opt("seed", "seed", "int", 0, row=STATS_ROW),
)
TRACK_ROW, EVO_ROW = "Additions", "Evolution"

# the void scripts' own options, their defaults the scripts' (the runspec test compares them): only a
# changed value adds its flag, so the exported command shows exactly what runs
RV_DEFINITIONS = ("crossing", "delta08", "ridge")      # dtfelib.catalog.R_V_DEFINITIONS (not imported: launch time)
SIZE_SMOOTH_CELLS = 5.0         # plot_void_population.SIZE_SMOOTH_CELLS
SIZE_FUNCTION_RV = "delta08"    # plot_void_population.SIZE_FUNCTION_RV
FIXED_R_SMOOTH_CELLS = "10 5 3"     # plot_void_population.FIXED_R_SMOOTH_CELLS (the size function at fixed R)
FATE_REF_SNAP = 33             # plot_void_fate.REF_SNAP (z = 2)
CONV_FACTORS = "2 4"            # dtfelib.convergence.DEFAULT_FACTORS
CONV_MATCH_SIGMA = 1.0          # dtfelib.convergence.DEFAULT_MATCH_SIGMA
CONV_RV_RANGE = "2.5 5"         # plot_void_convergence.DEFAULT_RV_RANGE
ENV_FACTOR = 2.0                # dtfelib.classify.ENV_FACTOR
# plot_void_environment.py --criterion: dtfelib.classify.CRITERIA as the script spells them on its command line
# (density_raw inside, in the npz keys and figure tags), the first the default
ENV_CRITERIA = ("velocity", "density-smoothed", "density-raw")
SKELETON_NULL_DRAWS = 50        # plot_caustic_skeleton.NULL_DRAWS
_RV_HELP = ("crossing: where the smoothed density first rises back to the mean; delta08: where the enclosed contrast "
            "reaches -0.8; ridge: the compensation ridge")
_POP_OPTS = (
    Opt("size_rv", "R_v", "choice", SIZE_FUNCTION_RV, (SIZE_FUNCTION_RV,) + tuple(d for d in RV_DEFINITIONS
                                                                                   if d != SIZE_FUNCTION_RV)
        + ("delta08raw",),
        help="the void radius of the size function figure: " + _RV_HELP + " (the default, the theory's radius; "
             "crossing while a catalogue lacks it); delta08raw: the same -0.8 radius on the unsmoothed density",
        row="Size function"),
    Opt("size_smooth", "smoothing (cells)", "float", SIZE_SMOOTH_CELLS,
        help=f"the size function's own catalogue smoothing in grid cells (default {SIZE_SMOOTH_CELLS:g}: at the "
             "production 10 cells the delta08 radius is mostly below the smoothing and undefined); 0 = the "
             "catalogue of the other figures", limits=(0.0, 100.0, 2), row="Size function"),
    # the size function at fixed R: a job step of its own (the script's flag makes ONLY that figure),
    # run with DTFE_VOID_GATE=none in its environment: it needs voids of every size and refuses the ellipsoid gate
    Opt("size_fixed_r", "size function at fixed R", "bool", False,
        help="also the size function at fixed radius: the raw -0.8 radius of the distinct voids from catalogues at "
             "the smoothings beside, against the Vdn model over the radii where every smoothing is complete, at "
             "z = 0, 0.5, 1 and 2 (void_population/<sim>). Its own step, with voids of every size "
             "(DTFE_VOID_GATE=none, shown in the command)",
        row="Fixed R"),
    Opt("fixed_r_smooth", "cells", "text", FIXED_R_SMOOTH_CELLS,
        help=f"the fixed-R catalogues' smoothings in grid cells, space-separated (default {FIXED_R_SMOOTH_CELLS}); "
             "together with the Mpc ones the run uses exactly the smoothings in both boxes (clear this one for the "
             "Mpc ones alone)", row="Fixed R"),
    Opt("fixed_r_smooth_mpc", "Mpc", "text", "",
        help=f"fixed-R smoothings in Mpc, the same scale in every box (e.g. {CROSSBOX_SMOOTH_MPC:g}, the cross-box "
             "smoothing); TNG300-3-Dark has no common range at 10 5 3 cells: use "
             f"{CROSSBOX_SMOOTH_MPC:g} Mpc with 3 2 cells there", row="Fixed R"))
_TRACK_OPTS = (
    Opt("link", "link", "choice", "trees", ("trees", "particles"),
        help="how a void is followed back in time: trees, along the merger-tree tracers; particles, by its member "
             "particles (the earlier void that gave it most of them; reads the combined snapshots once, the links "
             "are then cached)", row="Followed by"),
    Opt("exclusive", "each particle in one void", "bool", False,
        help="with the particle link only: a particle inside several voids' spheres belongs to the one whose centre "
             "is nearest in units of its R_v (the fate figure's partitioned links); at z of 1 and more the spheres "
             "overlap", row="Followed by"))
_FATE_OPTS = (
    Opt("ref_snap", "direct link from snap", "int", FATE_REF_SNAP,
        help=f"also link this snapshot directly to the last one (default {FATE_REF_SNAP}, z = 2); one not among the "
             "linked snapshots adds no direct link", row="Links"),
    Opt("exclusive", "each particle in one void", "bool", False,
        help="a particle inside several voids' spheres goes to the one whose centre is nearest in units of its R_v "
             "(a partition of the matter: overlapping high-z voids cannot both pass half their matter to one "
             "descendant); its files are tagged '_exclusive'", row="Links"))
_CONV_OPTS = (
    Opt("factors", "grid factors", "text", CONV_FACTORS,
        help="block-averaging factors of the grid, space-separated whole numbers (default 2 4: 512 to 256 and 128 "
             "cells)", row="Convergence"),
    Opt("match_sigma", "match (σ)", "float", CONV_MATCH_SIGMA,
        help=f"the radius two voids match within, in smoothing lengths (default {CONV_MATCH_SIGMA:g})",
        limits=(0.0, 100.0, 2), row="Convergence"),
    Opt("rv_range", "stack R_v (σ)", "text", CONV_RV_RANGE,
        help="the stacks' R_v range in smoothing lengths, two numbers lo hi (default 2.5 5)", row="Convergence"))
_ENV_OPTS = (
    Opt("criterion", "criterion", "choice", ENV_CRITERIA[0], ENV_CRITERIA,
        help="what makes a void void-in-cloud: velocity (default): net infall of the shell between 2 and 3 R_v; "
             "density-smoothed: the smoothed density enclosed within 3 R_v above the mean; density-raw: the raw "
             "density enclosed within the factor below", row="Void type"),
    Opt("factor", "within (R_v)", "float", ENV_FACTOR,
        help=f"density-raw only: its raw density contrast is taken within this many R_v (default {ENV_FACTOR:g}, "
             f"Ceccarelli et al. 2013); the default criterion is the infall of the shell between 2 and 3 R_v, "
             f"which this does not change", limits=(0.0, 100.0, 2), row="Void type"),
    Opt("r_v_definition", "R_v", "choice", "crossing", RV_DEFINITIONS,
        help="which void radius: " + _RV_HELP + "; a catalogue without it is rebuilt by the pipeline", row="Void type"))
_EVOL_OPTS = (
    Opt("rv_definition", "Void radius", "choice", "crossing", RV_DEFINITIONS,
        help="the void radius the profiles are scaled by: " + _RV_HELP + "; one the catalogue lacks falls back to "
             "crossing"),)
_SKEL_OPTS = (
    Opt("null_draws", "null draws", "int", SKELETON_NULL_DRAWS,
        help="per-void statistics: realisations of the random-sphere null (one sphere per void at a random cell, "
             f"with its radius), the voids' medians as z-scores against it (default {SKELETON_NULL_DRAWS}; 0 = no "
             "null; another count tags the set)", row="Per void"),
    Opt("sheet_min_density", "walls denser than", "float", 0.0,
        help="per-void statistics: count only the sheet cells denser than this many times the mean (default 0: "
             "every one); the single-fold sheet percolates through the voids, its dense part is the walls",
        limits=DENSITY_LIMITS, row="Per void"),
    Opt("min_component", "min component (cells)", "int", 0,
        help="per-void statistics: the shells and the wall distance on sheet components of at least this many "
             "cells only (default 0: every sheet cell)", row="Sheet components"),
    Opt("min_component_mass", "and mass fraction", "float", 0.0,
        help="per-void statistics: and of at least this fraction of the box's mass (default 0)",
        limits=(0.0, 1.0, 5), row="Sheet components"),
    Opt("all_caustic", "Every snapshot with caustic grids (instead of the selected ones)", "bool", False,
        help="every snapshot of the simulation that has a caustic class grid under this prefix; the snapshot "
             "selection is then not used"))

_BASIN_OPTS = (
    Opt("ref_snap", "voids of snapshot", "int", 0,
        help="the snapshot whose voids are followed (0: the first of the selected ones)", row="Voids"),
    Opt("smooth_mpc", "smoothing (Mpc)", "float", 0.0,
        help="the smoothing length that makes the voids (0: the void catalogue's)", limits=(0.0, 100.0, 4), row="Voids"),
    Opt("beside", "Beside it", "text", "", help="a second simulation, drawn in the same figures (blank: none)"),
    Opt("table", "Redraw a table", "text", "", help="a table these figures were drawn from (.h5): drawn again without measuring"))
_TREE_OPTS = (
    Opt("smooth_mpc", "smoothing (Mpc)", "float", 0.0,
        help="makes the voids, instead of the tab's smoothing (0: the void catalogue's)", limits=(0.0, 100.0, 4), row="Voids"),)
_NEXUS_OPTS = (
    Opt("scales", "Smoothing lengths (Mpc/h)", "text", "", help="blank: 0.5 to 4 in steps of √2"),
    Opt("thresholds", "Thresholds", "text", "", help="node, filament, wall; else automatic"),
    Opt("grid", "Keep the map for Explore", "bool", False, help="a grid as large as the density's, beside it"))
_PAIR_OPTS = (
    Opt("other", "Second run", "text", "", help="its simulation (blank: the selected one, with the grid prefix below)"),
    Opt("other_prefix", "Its grid prefix", "text", "", help="such as ps_curved (blank: the usual grids)"),
    Opt("other_snaps", "Its snapshots", "text", "", help="one for each selected snapshot (blank: the same numbers)"),
    Opt("label_a", "first run", "text", "", help="what the figures call the selected run, such as standard cells", row="Names"),
    Opt("label_b", "second", "text", "", help="what the figures call the second run, such as curved cells", row="Names"),
    Opt("smooth_mpc", "smoothing (Mpc)", "float", 0.0,
        help="the smoothing length that makes the voids (0: the void catalogue's)", limits=(0.0, 100.0, 4), row="Voids"))
_MIRROR_OPTS = (
    Opt("twin", "Twin", "text", "", help="the folder of a lattice twin (blank: the selected simulation)"),
    Opt("mirror", "Inverted twin", "text", "", help="the folder of its mirror, made with lamina twin --invert"),
    Opt("voids", "Void catalogue", "text", "", help="the twin's, its .voids_gatenone.h5 file, to match with the halos (blank: none)"),
    Opt("min_particles", "Particles per halo", "int", 100, help="halos of at least this many particles"),
    Opt("table", "Redraw a table", "text", "", help="a table these figures were drawn from (.h5): drawn again without measuring"))

FIGURE_SETS: tuple[FigureSet, ...] = (
    FigureSet("fields", "Field slice maps", "plot/plot_PS_DTFE.py", "snapshot",
              "Slices through every field grid of a snapshot: density, streams, velocity and "
              "dispersion, plus the point-evaluated maps when a hi-res slice exists.", "fields/<sim>/snapNNN",
              opts=(Opt("pointeval_only", "Only the point-evaluated maps", "bool",
                        False, help="Skips every grid load"), _RAW)),
    FigureSet("series", "Standard-DTFE field series", "plot/plot_DTFE.py", "series",
              "Density, velocity, divergence and shear slices across the selected snapshots "
              "(standard DTFE unless the estimator says otherwise).", "dtfe"),
    FigureSet("pointeval", "Point-evaluated hi-res maps", "plot/plot_pointeval.py", "series",
              "Every point-evaluated field of the hi-res slices (density, streams, speed, "
              "dispersion and, with the velocity gradient, divergence, shear and vorticity) as a "
              "zero-thickness cross-section. Skips figures newer than their data.",
              "fields/<sim>/snapNNN/<plane>", common=False,
              opts=(_PLANE,
                    Opt("fields", "Fields", "text", "", help="the maps to draw, separated by spaces or commas; blank = all available"),
                    Opt("project", "Projection", "choice", "plane", ("plane", "slab"),
                        help="'slab' averages every plane in the file"),
                    Opt("smooth_px", "Smoothing (output pixels)", "float", 0.0),
                    Opt("smooth_deriv", "Gradient maps also smoothed at (output pixels)", "float", POINTEVAL_DERIV_SMOOTH,
                        help="the smoothed variant of the divergence, shear and vorticity maps (0 = none)"),
                    Opt("fixed_range", "Fixed density range of the grid maps", "bool", False),
                    Opt("force", "Re-render up-to-date figures", "bool", False))),
    FigureSet("panels", "Publication panels", "plot/plot_pointeval_panels.py", "snapshot",
              "Projected density, the inverted 'sheet' view and the pointwise stream count of a "
              "hi-res slice, each a figure at publication resolution.",
              "pointeval_panels/<sim>", common=False,
              opts=(_PLANE,
                    Opt("panels", "Panels", "text", "density,sheet,streams"),
                    Opt("project", "Projection", "choice", "plane", ("plane", "slab"),
                        help="'slab' averages every plane in the file"),
                    Opt("vmin", "Density scale minimum (0 = auto)", "float", 0.0,
                        help="rho/rho_bar; auto = the 0.1th percentile, which adapts to each snapshot's contrast",
                        limits=DENSITY_LIMITS),
                    Opt("vmax", "Density scale maximum (0 = auto)", "float", 0.0, help="rho/rho_bar; auto = the 99.99th percentile",
                        limits=DENSITY_LIMITS),
                    Opt("dpi", "Output dpi (0 = native)", "int", 0, help="0 = native: one image pixel per sample"),
                    Opt("image", "Pixel-exact PNGs, one per panel (no axes; for zooming and posters)", "bool", False))),
    FigureSet("voidpop", "Void population", "plot/plot_void_population.py", "sim",
              "Counts, sizes, shapes and depths of all voids at every snapshot with grids.",
              "void_population/<sim>",
              opts=(Opt("panel_selected", "Distribution panels at the selected snapshots", "bool", False,
                        help="default: config.PANEL_SNAPSHOTS"), _OVERLAPS, _SMOOTH_MPC) + _POP_OPTS),
    FigureSet("voidtrack", "Void tracking", "plot/plot_void_tracking.py", "sim",
              "Size, BBKS shape and orientation of the deepest voids followed back in time "
              "through the merger trees.", "void_tracking/<sim>",
              opts=(_REF, Opt("n_voids", "Voids", "int", 5), _RADIUS, _SMOOTH_MPC) + _TRACK_OPTS),
    # the cross-box comparison: several boxes at ONE smoothing in Mpc; it takes the boxes itself
    # (--sims), not the selected simulation
    FigureSet("crossbox", "Void statistics across boxes", "plot/plot_void_crossbox.py", "sim",
              "Resolved fraction, distinct-void density, R_v and stacked profiles of several boxes side by side at "
              "one smoothing length in Mpc. Builds each box's void catalogues first (a minute and about 10 GB "
              "per 512 cubed snapshot) unless only redrawn.", "void_crossbox", common=False,
              opts=(Opt("sims", "Boxes", "text", CROSSBOX_SIMS, help="space-separated simulation names"),
                    Opt("smooth_mpc", "Common smoothing in Mpc", "float", CROSSBOX_SMOOTH_MPC,
                        help=f"{CROSSBOX_SMOOTH_MPC:g} = config.CROSSBOX_SMOOTHING_MPC (2.1625 = 10.0002 TNG100-3-Dark "
                             "cells)",
                        limits=(0.0, 100.0, 4)),
                    Opt("z", "Redshifts of the bottom row", "text", "0 0.5 1", help="space-separated, one figure each"),
                    Opt("n_boot", "Bootstrap resamples (0 = the script's default)", "int", 0),
                    Opt("replot", "Only redraw from the saved results", "bool", False))),
    # the void science figures (contract C5): registered by name with their default
    # arguments (--sim and the common grid options)
    FigureSet("voidevol", "Void profile evolution", "plot/plot_void_profile_evolution.py", "sim",
              "The stacked void density profiles across redshift, with the Hamaus, Sutter and Wandelt (2014) fit.",
              "void_profile_evolution/<sim>", opts=_EVOL_OPTS),
    FigureSet("voidenv", "Void environment", "plot/plot_void_environment.py", "sim",
              "Voids in clouds against voids in voids: by default the infall of the shell between 2 and 3 void "
              "radii (the density within two radii, Ceccarelli et al. 2013, as a choice), and how the two kinds "
              "evolve.", "void_environment/<sim>", opts=_ENV_OPTS),
    FigureSet("voidfate", "Void fate", "plot/plot_void_fate.py", "sim",
              "What becomes of each void between snapshots, linked by its member particles: survives, merges, "
              "splits or vanishes.", "void_fate/<sim>", opts=_FATE_OPTS),
    # the void figures: one thing per figure, each its own PNG and PDF
    FigureSet("voidbasins", "What becomes of the voids", "plot/plot_void_basins.py", "series",
              "How many voids of the first snapshot have merged or been crushed by the later ones, by their size, their "
              "walls and their surroundings, and the same slab of the universe at each time. One figure per question, each as a "
              "PNG and a PDF. Needs two or more snapshots with their particles.", "void_basins/<sim>", opts=_BASIN_OPTS),
    FigureSet("voidtree", "Voids inside voids", "plot/plot_void_tree.py", "snapshot",
              "Which void lies inside which, how dense the walls between them are, and which stand out from the particles' noise.",
              "void_tree/<sim>/snapNNN", opts=_TREE_OPTS),
    FigureSet("nexus", "Cosmic web (NEXUS+)", "plot/plot_nexus.py", "snapshot",
              "What nodes, filaments, walls and voids hold of the mass, the volume and the halos.", "nexus/<sim>/snapNNN", opts=_NEXUS_OPTS),
    FigureSet("voidpairs", "The same voids in two runs", "plot/plot_void_pairs.py", "series",
              "Two sets of grids of one box, such as curved against standard cells, or a universe without dark energy "
              "against one with it: the multi-stream volume in the voids, their shape, and how much each measure of the "
              "same void differs. One figure per question, each as a PNG and a PDF.", "void_pairs/<sim>", opts=_PAIR_OPTS),
    FigureSet("antihalos", "Voids as inverted halos", "plot/plot_anti_halos.py", "sim",
              "A lattice twin beside its inverted universe, in which the matter of every void forms a halo: both maps, "
              "and the voids' density, size, shape and growth against the mass of that halo. One figure per question, "
              "each as a PNG and a PDF.", "anti_halos/<sim>", common=False, opts=_MIRROR_OPTS),
    FigureSet("boxset", "Voids of a box set", "plot/plot_box_set.py", "sim",
              "The voids of many boxes with different seeds together (lamina box-set, or a set of boxes "
              "from the New simulation window): how many there are of each size, how far one box alone is off, and the density and the "
              "outflow around them, with errors from the scatter between the boxes. One figure per question, each as a "
              "PNG and a PDF.", "box_set/<set>", common=False,
              opts=(Opt("folder", "Box set", "text", "", help="the folder of the set (it holds set.json)"),)),
    # the convergence check (contract K4): registered by name, default arguments '--sim SIM' (like
    # every void script it needs DTFE_SIM, which _plot_env sets) plus the common grid options when set
    FigureSet("voidconv", "Void convergence", "plot/plot_void_convergence.py", "sim",
              "Resolution and estimator convergence of the void statistics: abundance, R_v and stacked profiles "
              "at different grid resolutions, and PS-DTFE against standard DTFE on the same voids.",
              "void_convergence/<sim>", opts=_CONV_OPTS),
    # the catalogue itself, for the Runs tab's 'Build void catalogue': the pipeline's cached
    # catalogue of the selected snapshots' grids, as the Explore outlines and the void figures read it
    FigureSet("voidcat", "Void catalogue build", "gui/void_cache.py", "snapshot",
              "Builds the void catalogue of each selected snapshot's grids into the analysis cache (about a minute "
              "and 10 GB at 512 cubed; refused when the memory is not free), so the void figures and the Explore "
              "outlines need not. The estimator and grid prefix are this tab's.", "(no figures)", common=False),
    FigureSet("halotrack", "Halo tracking", "plot/plot_halo_tracking.py", "sim",
              "Mass, shape, orientation, mergers and field environment of subhalos along their "
              "main progenitor branch, and their evolution: a filmstrip of the particles with the ellipsoids and "
              "tidal axes, the shape against radius, the merger tree coloured by environment, an animation. Needs "
              "the merger trees (shapes and images also the group catalogues and snapshots).",
              "halo_tracking/<sim>",
              opts=(_REF, Opt("top", "Most massive centrals", "int", 5),
                    Opt("subhalos", "Subhalo IDs", "text", "",
                        help="SubfindIDs at the reference snapshot, space-separated (replaces the top N)"),
                    Opt("environment", "Field environment", "bool", True),
                    Opt("min_ratio", "Merger ratio to mark", "float", 0.1),
                    Opt("max_particles", "Shape particles (at most)", "int", 2_000_000,
                        help="a halo with more particles is measured from every k-th one"),
                    _RAW,
                    Opt("env_smooth", "smoothed density (Mpc)", "text", "2 5",
                        help="the density smoothed on these radii at the halo along the branch; empty: none",
                        row=TRACK_ROW),
                    Opt("tidal_smooth", "tidal frame (Mpc)", "float", 3.0,
                        help="the tidal tensor on this smoothing at the halo: eigenvalues, web class, the spin and "
                             "shape axes against its axes; 0: none", limits=(0.0, 50.0, 2), row=TRACK_ROW),
                    Opt("voids", "nearest void", "bool", True,
                        help="the nearest void of each snapshot in its radius (builds a catalogue where none is "
                             "cached: about a minute and 10 GB at 512 cubed)", row=TRACK_ROW),
                    Opt("shape_iterative", "iterative shape", "bool", True,
                        help="the shape by the iterative shape tensor within the R200c ellipsoid beside the mass "
                             "tensor's", row=TRACK_ROW),
                    Opt("shape_weight", "shape tensor", "choice", "unweighted", ("unweighted", "reduced"),
                        help="unweighted (Zemp et al. 2011); reduced: weighted by 1 / r^2 (Allgood et al. 2006), "
                             "which makes shapes rounder", row=TRACK_ROW),
                    Opt("shape_radii", "shape radii (R200c)", "text", "0.1 0.25 0.5 1",
                        help="the iterative shape within these fractions of R200c at every snapshot: shape against "
                             "radius, the twist from inside out, the ellipsoids on the filmstrip; empty: none",
                        row=EVO_ROW),
                    Opt("shape_region", "shape at radius", "choice", "shell", ("shell", "enclosed"),
                        help="shell: the local shape in an ellipsoidal shell about each radius (Zemp et al. 2011); "
                             "enclosed: within the whole ellipsoid (mixes in every smaller radius)", row=EVO_ROW),
                    Opt("images", "filmstrip pixels", "int", 128,
                        help="the particles in a frame fixed at the latest shape's axes, three projections of this "
                             "many pixels a side, at every snapshot with particles; 0: none", row=EVO_ROW),
                    Opt("image_scale", "filmstrip scale", "choice", "r200c", ("r200c", "fixed"),
                        help="r200c: each snapshot in its own R200c (the shape fills every panel); fixed: all at the "
                             "latest R200c (the growth shows)", row=EVO_ROW),
                    Opt("tree", "merger tree", "bool", True,
                        help="the whole merger tree as a diagram, its nodes coloured by the environment additions",
                        row=EVO_ROW),
                    Opt("tree_min_ratio", "tree mass cut", "float", 0.001,
                        help="progenitors below this fraction of the halo's mass are left out with theirs",
                        limits=(0.0, 1.0, 4), row=EVO_ROW),
                    Opt("animate", "animation", "choice", "gif", ("none", "gif", "mp4"),
                        help="the filmstrip as an animation, cross-faded between snapshots (mp4 needs ffmpeg, else "
                             "gif)", row=EVO_ROW))),
    FigureSet("voidprof", "Void profiles", "plot/plot_void_profiles.py", "series",
              "Stacked density, radial velocity and single-stream fraction around the voids, in units of each "
              "void's radius, per size bin, at the selected snapshots.", "void_profiles/<sim>",
              opts=(_RADIUS, Opt("sample", "Voids", "choice", "resolved", ("resolved", "deep"),
                                 help="deep: only the voids whose centre is below the deep-void threshold"),
                    Opt("fields", "Fields", "multi", "density,v_r,single",
                        ("density", "v_r", "single", "dispersion", "potential", "tng_dispersion", "tng_potential", "gas_density",
                         "gas_temperature", "gas_metallicity", "gas_magnetic"), help="fields the output lacks are left out"),
                    _OVERLAPS, _SMOOTH_MPC)),
    FigureSet("voidhalos", "Halos around voids", "plot/plot_void_halos.py", "series",
              "Halo number profiles and halo bias around the voids per halo-mass bin beside the matter profile, the "
              "halo mass function inside the voids against the box, and a census of the halos near each void "
              "against random spheres. Needs the group catalogue of each snapshot, or the merger trees.",
              "void_halos/<sim>", opts=VOID_HALO_OPTS),
    FigureSet("haloassembly", "Halo assembly and environment", "plot/plot_halo_assembly.py", "series",
              "Formation redshift, accretion rate and major-merger rate of the halos per mass bin against the "
              "distance to the nearest void and the cosmic-web class, also ranked at fixed mass (assembly bias), and "
              "the median mass histories. Needs the merger trees and the group catalogue (or the trees) of each "
              "snapshot.", "halo_assembly/<sim>", opts=HALO_ASSEMBLY_OPTS),
    FigureSet("phasehalos", "Halos in phase space", "plot/plot_phase_halos.py", "series",
              "Volume and mass by stream count and collapse class, where the halos sit in them, the stream count "
              "around halos in r / R200 with their phase-space boundary, and the single-stream mass against the "
              "mass outside FoF groups. Needs PS-DTFE grids and the group catalogue (the particles for the split).",
              "phase_halos/<sim>", opts=PHASE_HALO_OPTS),
    FigureSet("tidaltorque", "Spin from tidal torques", "plot/plot_tidal_torque.py", "series",
              "Tidal-torque theory halo by halo (Porciani, Dekel & Hoffman 2002): each halo's spin predicted from "
              "its Lagrangian patch in the initial conditions (the inertia tensor and the tidal tensor at the "
              "Lagrangian radius) against the patch's initial spin and the halo's spin at the snapshot, the time "
              "linear growth must run, the scan over smoothing radii and the inertia axes against the tidal axes. "
              "Needs the group catalogue, the snapshot's particle IDs and velocities and the initial conditions.",
              "tidal_torque/<sim>", common=False, opts=TIDAL_TORQUE_OPTS),
    FigureSet("satellites", "Satellite orbits", "plot/plot_satellites.py", "series",
              "The satellites' orbits about their hosts from the merger trees: first infall through R200, pericentres "
              "and apocentres, the class today (infalling, first approach, orbiting, backsplash) in the phase-space "
              "diagram with the time since infall, mass loss, pre-processing in other groups, the first apocentres "
              "(the splashback radius from orbits), the merging times against Boylan-Kolchin et al. (2008) and the "
              "infall directions against the tidal axes. Needs the merger trees (a density grid for the tidal axes).",
              "satellites/<sim>", common=False, opts=SATELLITE_OPTS),
    FigureSet("pk", "Power spectrum", "plot/plot_pk_compare.py", "series",
              "P(k) of the density grids against linear theory, with the cosmic-variance band, and divided by "
              "the same box's early spectrum grown linearly (its random fluctuations cancel there).",
              "power_spectrum/<sim>",
              opts=(Opt("nbins", "k bins (0 = one per fundamental mode)", "int", 40),
                    Opt("ref", "Same-box panel (from the first snapshot)", "bool", True))),
    FigureSet("skeleton", "Caustic skeleton", "plot/plot_caustic_skeleton.py", "series",
              "Walls, filaments and nodes from the collapse classes of a run with caustics on, and per void the "
              "fold fraction around its wall and the distance to the nearest wall.", "caustic_skeleton/<sim>",
              opts=(Opt("voids", "Per-void statistics", "bool", True), _RADIUS, _OVERLAPS, _SMOOTH_MPC) + _SKEL_OPTS),
    FigureSet("core", "Core analysis set", "analyze.py", "series",
              "The core analysis figures (eigenvalues, void shapes, correlations, ...) through "
              "analyze.py: 'compute' fills python/cache from the standard-DTFE grids with the "
              "smoothing of python/dtfelib/config.py, 'plot' draws from that cache, 'export' writes the void "
              "catalogues (CSV + HDF5, under void_catalog/<sim>).", "<analysis>/",
              common=False,
              opts=(Opt("mode", "Mode", "choice", "all", ("all", "compute", "plot", "check", "export")),
                    Opt("only", "Only these scripts", "multi", "", CORE_SCRIPTS,
                        help="tick some to run only those; none ticked = the full core set"))),
)
FIGURE_SET = {fs.key: fs for fs in FIGURE_SETS}


# ---------------------------------------------------------------------- download and merge
DOWNLOAD_SCRIPT = REPO_ROOT / "scripts" / "download_snapshots.sh"
API_KEY_FILE = Path.home() / ".tng_api_key"     # download_snapshots.sh reads it (or TNG_API_KEY)

# DM particles per side of every TNG run (the -Dark twin has the same DM count).
TNG_DM_PER_SIDE = {"TNG50-1": 2160, "TNG50-2": 1080, "TNG50-3": 540, "TNG50-4": 270,
                   "TNG100-1": 1820, "TNG100-2": 910, "TNG100-3": 455,
                   "TNG300-1": 2500, "TNG300-2": 1250, "TNG300-3": 625}
TNG_SIMULATIONS = [f"{run}{suffix}" for run in TNG_DM_PER_SIDE for suffix in ("-Dark", "")]
RAW_BYTES_PER_PARTICLE, MERGED_BYTES_PER_PARTICLE = 64, 52


def _snapshot_ladder() -> dict[int, float]:
    """python/dtfelib/config.py's SNAPSHOT_TO_REDSHIFT, read as data (importing config has side effects)."""
    import ast
    try:
        tree = ast.parse((REPO_ROOT / "python" / "dtfelib" / "config.py").read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "SNAPSHOT_TO_REDSHIFT"
                                                   for t in node.targets):
                return {int(k): float(v) for k, v in ast.literal_eval(node.value).items()}
    except (OSError, SyntaxError, ValueError):
        pass
    return {}


SNAPSHOT_LADDER = _snapshot_ladder()


def dm_particles(sim: str) -> int | None:
    side = TNG_DM_PER_SIDE.get(sim.removesuffix("-Dark"))
    return side ** 3 if side else None


# ---------------------------------------------------------------------- your own snapshot file
CUSTOM_OUT_DEFAULT = Path.home() / "DTFE-output"
DEMO_GENERATOR = REPO_ROOT / "tests" / "generate_ps_test_data.py"
# --input-format types the binary reads (input_output.cc); only Gadget HDF5 carries the particle IDs and
# initial positions a phase-space run needs
INPUT_TYPES = {105: "Gadget HDF5 (.hdf5)", 101: "Gadget binary (type 1/2)",
               111: "Text: x y z mass per line", 112: "Text: x y z per line"}


# the Pipeline, Plots, Data and Custom jobs (each module imports this one: they come in after every name their
# class bodies read, and before JOB_KINDS names them)
from runspec_pipeline import PipelineSpec  # noqa: E402,F401  (re-exported)
from runspec_plot import PlotSpec  # noqa: E402,F401
from runspec_data import DataSpec, api_key_available, data_snapshots, sim_state, snapshot_state  # noqa: E402,F401
from runspec_custom import CustomSpec, demo_spec, snapshot_dim  # noqa: E402,F401


# ---------------------------------------------------------------------- job queue
JOB_KINDS = {"data": DataSpec, "grids": RunSpec, "pipeline": PipelineSpec, "plots": PlotSpec,
             "custom": CustomSpec}
# jobs that hold a triangulation and full grids: never started next to another DTFE run
HEAVY_KINDS = ("grids", "pipeline", "custom")


def _snaps_text(snaps) -> str:
    snaps = sorted(set(snaps))
    return " ".join(f"{n:03d}" for n in snaps[:8]) + (f" (+{len(snaps) - 8})" if len(snaps) > 8 else "")


def job_summary(kind: str, spec) -> str:
    """One line naming what a job does, for the queue list: a run's quality in the launcher's words (Exact or Fast;
    an unknown value reads as Exact, as quality_mode reads it) and its machine use when it is not balanced, the
    default."""
    mode = getattr(spec, "run_mode", "balanced")
    mode = "" if mode == "balanced" else f", {mode}"
    quality = (f", {QUALITY_NAME.get(getattr(spec, 'quality', ''), QUALITY_NAME[QUALITY_DEFAULT])}"
               if kind in ("custom", "grids", "pipeline") else "")
    favor = spec.mode().favor if quality else ""
    if favor:
        quality += f" ({FAVOR_NAME[favor]})"
    if kind == "custom":
        est = "PS-DTFE" if spec.estimator == "ps" else "DTFE"
        cells = "²" if getattr(spec, "dim", 3) == 2 else "³"
        return (f"Custom snapshot · {Path(spec.input_file).name} · {est} {spec.grid}{cells}{quality}{mode} -> "
                f"{spec.output_root()}")
    if kind == "grids":
        est = "PS-DTFE" if spec.estimator == "ps" else "DTFE"
        what = " slice stack" if spec.is_stack() else ""
        return f"Grids · {spec.sim} · {_snaps_text(spec.snapshots)} · {est}{what} {spec.grid}³{quality}{mode}"
    if kind == "pipeline":
        return (f"Pipeline · {', '.join(spec.sims)} · plane {spec.nu}² · grid {spec.grid}³" + quality + mode
                + (" · plan only" if spec.plan_only else " · + figures" if spec.render else ""))
    if kind == "plots":
        names = [FIGURE_SET[k].title for k in spec.sets if k in FIGURE_SET]
        return f"Plots · {spec.sim} · {_snaps_text(spec.snapshots)} · {', '.join(names)}"
    parts = [w for w, on in (("download", spec._downloads()),
                             ("merge", spec.merge_snapshots or spec.merge_groupcats or spec.merge_trees
                              or spec.convert_ics)) if on]
    return f"Data · {spec.sim} · {_snaps_text(spec.snapshots)} · {' + '.join(parts) or 'nothing'}"


@dataclass
class QueuedJob:
    """A job frozen when it was queued: its settings (not its commands -- those are worked out
    when it starts, so a Data job fetches only what is still missing then, and a job queued after
    a download sees the new files). state: waiting | running | done | failed | stopped | skipped."""
    kind: str
    spec: dict
    title: str = ""
    state: str = "waiting"
    note: str = ""

    @classmethod
    def of(cls, kind: str, spec) -> "QueuedJob":
        return cls(kind, spec.to_dict(), job_summary(kind, spec))

    def build(self):
        return JOB_KINDS[self.kind].from_dict(self.spec)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "QueuedJob":
        """A saved queue entry: the keys its job's class does not know are dropped (each such setting keeps its
        default), and so are the bad overrides."""
        job = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if job.kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind {job.kind!r}")
        if isinstance(job.spec, dict):
            cls = JOB_KINDS[job.kind]
            job.spec = {k: v for k, v in job.spec.items() if k in cls.__dataclass_fields__}
            if "advanced" in job.spec:      # the overrides it was queued with, the bad ones dropped (none: no key)
                adv = clean_advanced(job.spec.pop("advanced"), cls)
                if adv:
                    job.spec["advanced"] = adv
        if job.state == "running":          # the window closed during it: it was stopped
            job.state, job.note = "stopped", "interrupted when the window closed"
        return job


def next_waiting(queue: list[QueuedJob]) -> int | None:
    return next((i for i, j in enumerate(queue) if j.state == "waiting"), None)


# ---------------------------------------------------------------------- discovery helpers
def simulations(root) -> list[str]:
    """The simulations with merged snapshots under the data root 'root'; none for an empty root."""
    return find_sims(Path(root).expanduser(), "snapdir_*/combined_*.hdf5") if root_ok(root) else []


def snapshots(sim_path: Path, prefix: str = "ps_output", estimator: str = "ps", done=None) -> list[dict]:
    """Snapshots with a merged file: number, redshift (from the header) and whether outputs exist
    (done(snapdir) -> bool overrides the grid test, e.g. for point-evaluated slices)."""
    out = []
    for f in sorted(Path(sim_path).glob("snapdir_*/combined_[0-9][0-9][0-9].hdf5")):
        n = int(f.stem.split("_")[1])
        out.append({"n": n, "z": _redshift(f),
                    "done": done(f.parent) if done else has_outputs(f.parent, prefix, estimator)})
    return sorted(out, key=lambda s: s["n"])


def has_outputs(snapdir: Path, prefix: str, estimator: str) -> bool:
    """A density grid of the run: PS-DTFE '<prefix>.a_den' (or the unaveraged '.den'); standard DTFE 'output.*',
    what run_dtfe.sh writes for a Grids job (it passes no prefix) and dtfelib's FieldSet reads."""
    if estimator == "ps":
        return (snapdir / f"{prefix}.a_den").exists() or (snapdir / f"{prefix}.den").exists()
    return ((snapdir / "output.a_den").exists() or (snapdir / "output.den").exists()
            or any((snapdir / "output").glob("*.a_den")))


def has_grids(snapdir: Path, method: str, prefix: str) -> bool:
    """Would a figure script's FieldSet(method=..., prefix=...) find grids here?"""
    ps = has_outputs(snapdir, prefix or "ps_output", "ps")
    if method == "ps" or prefix:
        return ps
    dtfe = has_outputs(snapdir, "", "dtfe")
    return dtfe if method == "dtfe" else (ps or dtfe)


def plane_sidecars(sim_path) -> list[Path]:
    """Image-plane sidecars (.json) in dtfelib.pointeval's discovery order."""
    sp = Path(sim_path)
    return sorted(sp.glob("pointeval_plane_*.json")) + sorted(sp.glob("hires_plane_*.json"))


IMAGE_SUFFIXES = (".png", ".pdf", ".jpg", ".jpeg", ".svg")


def figures(roots, since: float | None = None, limit: int = 2000) -> list[Path]:
    """Figure files under roots, newest first; since = only those modified at/after this time."""
    found: dict[Path, float] = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f.lower().endswith(IMAGE_SUFFIXES):
                    path = Path(dirpath) / f
                    try:
                        mt = path.stat().st_mtime
                    except OSError:
                        continue
                    if since is None or mt >= since:
                        found[path.resolve()] = mt
    return sorted(found, key=lambda p: found[p], reverse=True)[:limit]


_Z_CACHE: dict[str, float | None] = {}


def _redshift(path: Path) -> float | None:
    key = f"{path}:{path.stat().st_mtime_ns}"
    if key not in _Z_CACHE:
        try:
            import h5py
            with h5py.File(path, "r") as h:
                _Z_CACHE[key] = float(h["Header"].attrs["Redshift"])
        except Exception:
            _Z_CACHE[key] = None
    return _Z_CACHE[key]


def planes(sim_path: Path) -> list[Path]:
    """--sample-points files next to the snapshots ('lamina plane' output)."""
    return sorted(p for p in Path(sim_path).glob("*plane*.bin") if p.is_file())


def plane_points(path) -> int:
    """Points in a raw float64 x3 --sample-points file (0 if unreadable)."""
    try:
        return Path(path).stat().st_size // 24
    except OSError:
        return 0


def _objdir(estimator: str, precision: str = "single", dim: int = 3) -> Path:
    """The Makefile's object directory of a pair: o / o_ps, o_d / o_ps_d for the double pair, and
    '_2d' before the '_d' for the 2D set (o_2d, o_ps_2d_d)."""
    return REPO_ROOT / (("o_ps" if estimator == "ps" else "o") + ("_2d" if dim == 2 else "")
                        + ("_d" if precision == "double" else ""))


def gpu_built(estimator: str, precision: str = "single", dim: int = 3) -> bool:
    if dim == 2:                    # the GPU kernels deposit tetrahedra into 3D cells: a 2D build is CPU-only
        return False
    objdir = _objdir(estimator, precision)
    return objdir.is_dir() and not (objdir / ".gpu_mode_off").exists()


# the make argument that gives this machine a GPU build, for messages
GPU_BUILD_HINT = "METAL=1 on a Mac"
GPU_BACKENDS = {"metal": "Metal"}


def gpu_backend(estimator: str, precision: str = "single", dim: int = 3) -> str:
    """The GPU backend a pair was built with ('Metal'), from the Makefile's
    .gpu_mode_<mode> stamp; '' for a CPU-only build (every 2D one) or an unbuilt pair."""
    if dim == 2:
        return ""
    objdir = _objdir(estimator, precision)
    for stamp, name in GPU_BACKENDS.items():
        if (objdir / f".gpu_mode_{stamp}").exists():
            return name
    return ""


def gpu_compiler() -> str:
    """The GPU build this machine offers: 'METAL=1' on a Mac (the Metal host needs only the system SDK);
    '' elsewhere -- the GPU code is Metal-only, so the build is then CPU-only."""
    return "METAL=1" if sys.platform == "darwin" else ""


def tbb_built(precision: str = "single", dim: int = 3) -> bool:
    """PS-DTFE was built with the TBB parallel insertion (o_ps/.tbb_1, the Makefile's stamp). The
    parallel insertion is 3D only (CGAL's parallel Delaunay): a 2D build inserts sequentially."""
    return dim == 3 and (_objdir("ps", precision) / ".tbb_1").exists()


_JOBS_CACHE: tuple[float, dict] = (-1e9, {"runs": [], "servers": []})
_SERVE = re.compile(r"(^|\s)--serve(\s|$)")     # the '--serve' token itself, not --serve-resident or a path
_REPORT_RUN = re.compile(r"(^|\s)--auto-tune-report(\s|$)")   # a memory check: the tuner's prediction, no run
# the Explore tab's exact zoom writes into tempfile.mkdtemp(prefix=ZOOM_DIR_PREFIX) / "zoom": its output root
# names it, whatever else its command shares with a Custom-tab run (both may pass --grid-window)
ZOOM_DIR_PREFIX = "dtfe-zoom-"
_ZOOM_ROOT = re.compile(r"/" + re.escape(ZOOM_DIR_PREFIX) + r"[^/\s]*/zoom(\s|$)")


def dtfe_processes(max_age: float = 2.0) -> dict:
    """The DTFE / PS-DTFE binaries alive on this machine (from any terminal), classified once per max_age
      'runs'     [(pid, name, gb)]  jobs that compute and occupy the machine; gb = their resident memory
                                    (None when ps could not say)"""
    global _JOBS_CACHE
    now = time.monotonic()
    if now - _JOBS_CACHE[0] > max_age:
        try:
            # every set: PS-DTFE, DTFE-double, PS-DTFE-2d-double (Linux truncates the name to 15 characters)
            lines = subprocess.run(["pgrep", "-l", "^(PS-)?DTFE(-.*)?$"], capture_output=True, text=True,
                                   timeout=5).stdout.splitlines()
        except (OSError, subprocess.TimeoutExpired):
            lines = []
        names = {int(pid): name for pid, name in (ln.split(None, 1) for ln in lines if " " in ln)}
        _JOBS_CACHE = (now, _classify(names))
    return _JOBS_CACHE[1]


def forget_processes():
    """Drop the cached classification (a check or job of our own just ended: its process must not linger)."""
    global _JOBS_CACHE
    _JOBS_CACHE = (-1e9, {"runs": [], "servers": []})


def running_jobs(max_age: float = 2.0) -> list[tuple[int, str]]:
    """(pid, name) of the DTFE / PS-DTFE binaries COMPUTING on this machine (dtfe_processes()['runs'])."""
    return [(pid, name) for pid, name, _gb in dtfe_processes(max_age)["runs"]]


def running_servers(max_age: float = 2.0) -> list[tuple[int, str, float | None]]:
    """(pid, name, resident GB) of the query servers alive on this machine (dtfe_processes()['servers'])."""
    return list(dtfe_processes(max_age)["servers"])


def _classify(names: dict[int, str]) -> dict:
    """One ps call lists pid, parent, resident set and the full command line (-ww: never truncated; the
    repository path has spaces, so the line is matched, not split); macOS and procps spell it the same. A
    pid gone meanwhile is simply absent; without ps every named binary counts as a run."""
    out = {"runs": [], "servers": []}
    if not names:
        return out
    try:
        text = subprocess.run(["ps", "-ww", "-o", "pid=,ppid=,rss=,args=", "-p", ",".join(map(str, names))],
                              capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        out["runs"] = [(pid, name, None) for pid, name in names.items()]
        return out
    me = os.getpid()
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 3 or not all(v.isdigit() for v in parts[:3]):
            continue
        pid, ppid, rss_kb = int(parts[0]), int(parts[1]), int(parts[2])
        args = parts[3] if len(parts) > 3 else ""
        if pid not in names:
            continue
        kind = _kind(ppid, args, me)
        if kind in ("run", "server"):
            out["runs" if kind == "run" else "servers"].append((pid, names[pid], rss_kb / 1e6))
    return out


def _kind(ppid: int, args: str, me: int) -> str:
    """What a DTFE binary with this parent and command line is: 'run' (occupies the machine), 'server' (a
    query server: resident memory, idle CPU), 'report' (a memory check: the tuner's prediction only),
    'own' (a direct child of this launcher writing into an exact-zoom folder: its exact zoom)."""
    if _SERVE.search(args):              # a server is a server, the launcher's own included (its memory counts)
        return "server"
    if _REPORT_RUN.search(args):
        return "report"
    if ppid == me and _ZOOM_ROOT.search(args):
        return "own"
    return "run"


_STACK_RUNS: tuple[float, list] = (-1e9, [])


def stack_writers(max_age: float = 2.0) -> list[tuple[int, str]]:
    """(pid, command line) of the slice-stack runs ('lamina stack', or an older pointeval_stack.py) alive on this
    machine that this launcher did not start itself (a Terminal's, another launcher's): one ps call, kept for max_age
    seconds."""
    global _STACK_RUNS
    now = time.monotonic()
    if now - _STACK_RUNS[0] > max_age:
        try:
            text = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,args="], capture_output=True, text=True,
                                  timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            text = ""
        _STACK_RUNS = (now, stack_writer_lines(text, os.getpid()))
    return list(_STACK_RUNS[1])


def stack_writer_lines(text: str, me: int) -> list[tuple[int, str]]:
    """The slice-stack processes in ps output ('pid ppid args' lines), but this launcher's own children."""
    out = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if (len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) != me
                and _STACK_PROCESS.match(parts[2])):
            out.append((int(parts[0]), parts[2]))
    return out


# the stack tool: 'lamina stack' (the program by any path, which may hold spaces), or a Python running the stack script
# of a checkout from before the C++ port (the interpreter, any path; macOS's framework 'Python'; its flags; the script)
_STACK_PROCESS = re.compile(r"(?i)^(?:.*?(?:^|/)lamina\s+stack(?:\s|$)"
                            r"|\S*python[\d.]*\s+(?:-\S+\s+)*.*?pointeval_stack\.py(?:\s|$))")


def writes_stack(args: str, sim: str, snap: int, grid: int, folder, method: str = "exact") -> bool:
    """Is this stack command line writing snapshot 'snap''s stack of an N^3 grid of 'sim' by 'method' (its default
    folder), or the folder 'folder' (an explicit -o)? (A command without --method is a point stack: the tool's
    default.)"""
    if str(folder) in args:
        return True
    word = lambda flag, v: re.search(rf"(?:^|\s){flag}(?:\s+|=){v}(?:\s|$)", args)      # noqa: E731
    return bool(word("--sim", re.escape(sim)) and word("--snap", f"0*{int(snap)}") and word("--grid", str(grid))
                and (word("--method", method) if method == "exact" or re.search(r"--method(?:\s|=)", args) else True)
                and not re.search(r"--axis(?:\s+|=)[xy]\b", args)
                and not re.search(r"(?:^|\s)(?:-o|--out)(?:\s|=)", args)
                and not re.search(r"--(?:window|range|nu|slices)(?:\s|=)", args))


def _size_gb(b: float) -> str:
    """Bytes as the launcher's GB (1e9): whole ones from 10 GB, else one decimal."""
    gb = b / 1e9
    return f"{gb:,.0f} GB" if gb >= 10 else f"{gb:.1f} GB" if gb >= 0.05 else "< 0.1 GB"


def _gb_text(gb) -> str:
    return "" if gb is None else f", {gb:.1f} GB"


# ---------------------------------------------------------------------- keep-awake
# the run scripts hold their own power assertion ('caffeinate -i -m -w $$'); run_ps_pipeline.sh runs
# run_ps_dtfe.sh, so it is covered too; 'lamina stack' (a slice stack) holds its own ('caffeinate -i -w <pid>')
SELF_CAFFEINATED = ("run_ps_dtfe.sh", "run_dtfe.sh", "run_ps_pipeline.sh")


def self_caffeinated(step_argv) -> bool:
    """Does this step hold its own power assertion: a run script, or 'lamina stack'?"""
    argv = [str(a) for a in step_argv]
    if any(Path(a).name in SELF_CAFFEINATED for a in argv):
        return True
    return len(argv) > 1 and Path(argv[0]).name == "lamina" and argv[1] == "stack"


def keep_awake_argv(step_argv, pid: int) -> list[str] | None:
    """The command that keeps the Mac awake while process 'pid' (a step the launcher started) lives, or None
    (not macOS, no caffeinate, or a run script that holds its own assertion)."""
    if sys.platform != "darwin" or not pid or self_caffeinated(step_argv):
        return None
    exe = shutil.which("caffeinate")
    return [exe, "-i", "-m", "-w", str(int(pid))] if exe else None


# ---------------------------------------------------------------------- memory and runs started elsewhere
_SWAP = re.compile(r"total = ([\d.]+)([MG])\s+used = ([\d.]+)([MG])")


def memory_status() -> dict:
    """{'free_gb', 'swap_used_gb', 'swap_total_gb'} of this machine now (a value None when the OS will not say;
    the launcher's status strip)."""
    out = {"free_gb": None, "swap_used_gb": None, "swap_total_gb": None}
    if os.environ.get("DTFE_FREE_GB"):
        try:
            out["free_gb"] = float(os.environ["DTFE_FREE_GB"])
        except ValueError:
            pass
    if sys.platform == "darwin":
        try:
            vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
            page = int(re.search(r"page size of (\d+) bytes", vm).group(1))
            pages = {m.group(1): int(m.group(2)) for m in re.finditer(r"^Pages ([\w ]+):\s+(\d+)\.", vm, re.M)}
            if out["free_gb"] is None:
                out["free_gb"] = page * sum(pages.get(k, 0) for k in ("free", "inactive", "speculative",
                                                                        "purgeable")) / 1e9
        except (OSError, subprocess.SubprocessError, AttributeError, ValueError):
            pass
        try:
            sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
            m = _SWAP.search(sw)
            if m:
                unit = {"M": 2**20 / 1e9, "G": 2**30 / 1e9}     # sysctl prints MiB / GiB as M / G
                out["swap_total_gb"] = float(m.group(1)) * unit[m.group(2)]
                out["swap_used_gb"] = float(m.group(3)) * unit[m.group(4)]
        except (OSError, subprocess.SubprocessError):
            pass
        return out
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                info[k] = float(v.split()[0]) * 1024 / 1e9
        if out["free_gb"] is None and "MemAvailable" in info:
            out["free_gb"] = info["MemAvailable"]
        if "SwapTotal" in info:
            out["swap_total_gb"] = info["SwapTotal"]
            out["swap_used_gb"] = info["SwapTotal"] - info.get("SwapFree", 0.0)
    except (OSError, ValueError, IndexError):
        pass
    return out


def memory_text(mem: dict, procs: dict | None = None) -> str:
    """The status strip: 'free 31.2 GB · swap 1.4 of 4.0 GB · PS-DTFE pid 812, 37.1 GB'."""
    bits = []
    if mem.get("free_gb") is not None:
        bits.append(f"free {mem['free_gb']:.1f} GB")
    if mem.get("swap_used_gb") is not None:
        tot = mem.get("swap_total_gb")
        bits.append(f"swap {mem['swap_used_gb']:.1f}" + (f" of {tot:.1f} GB" if tot else " GB"))
    for key, what in (("runs", ""), ("servers", " tessellation")):
        for pid, name, gb in (procs or {}).get(key, []):
            bits.append(f"{name}{what} pid {pid}{_gb_text(gb)}")
    return " · ".join(bits) or "memory: unknown"


# the binary's command line: '<exe> <input> <output root> [--options]'; the paths may hold spaces (an external
# disk's name, 'Mobile Documents'), so the input is matched up to its snapshot suffix and the output root up to the
# next option (the launcher's own Custom runs name the binary by its absolute path, which may hold spaces too)
_ARGV = re.compile(r"^(?P<exe>(?:.*?/)?(?:PS-)?DTFE(?:-[\w-]+)?)\s+(?P<input>.+?\.(?:hdf5|h5|hdf|bin|dat|txt|\d+))"
                   r"\s+(?P<output>.+?)(?=\s+--|\s*$)")
_SNAPDIR = re.compile(r"(?:^|/)snapdir_(\d{3})(?:/|$)")
_ETIME = re.compile(r"^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)$")


def parse_run_args(args: str) -> dict:
    """What a DTFE / PS-DTFE command line says about its run: {'exe', 'input', 'output', 'sim', 'snap'}
    ('' / None where it does not say). sim = the folder above 'snapdir_NNN' (the TNG layout)."""
    m = _ARGV.match(args.strip())
    d = {"exe": "", "input": "", "output": "", "sim": "", "snap": None}
    if not m:
        return d
    d.update(exe=Path(m.group("exe")).name, input=m.group("input"), output=m.group("output").strip())
    for path in (d["output"], d["input"]):
        sm = _SNAPDIR.search(path)
        if sm:
            d["snap"] = int(sm.group(1))
            d["sim"] = Path(path[: sm.start() + (1 if path[sm.start()] == "/" else 0)]).name
            break
    return d


def _etime_seconds(text: str) -> float | None:
    """ps's elapsed time '[[dd-]hh:]mm:ss' -> seconds."""
    m = _ETIME.match(text.strip())
    if not m:
        return None
    dd, hh, mm, ss = (int(g) if g else 0 for g in m.groups())
    return float(((dd * 24 + hh) * 60 + mm) * 60 + ss)


def running_now(progress_files=(), procs: dict | None = None) -> list[dict]:
    """The runs going on this machine, wherever they were started (nohup, a terminal script, this launcher), for
    the launcher's 'Running now' panel: one dict per live DTFE / PS-DTFE run (dtfe_processes() 'runs') with
    its pid, program, resident GB, elapsed seconds (ps)."""
    import results as R
    procs = procs if procs is not None else dtfe_processes(0.0)
    pids = [pid for pid, _n, _g in procs.get("runs", [])]
    info: dict[int, tuple[float | None, str]] = {}
    if pids:
        try:
            text = subprocess.run(["ps", "-ww", "-o", "pid=,etime=,args=", "-p", ",".join(map(str, pids))],
                                  capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            text = ""
        for line in text.splitlines():
            parts = line.split(None, 2)
            if len(parts) >= 2 and parts[0].isdigit():
                info[int(parts[0])] = (_etime_seconds(parts[1]), parts[2] if len(parts) > 2 else "")
    out, seen = [], set()
    for pid, name, gb in procs.get("runs", []):
        elapsed, args = info.get(pid, (None, ""))
        d = parse_run_args(args)
        prog = None
        if d["output"]:
            side = Path(d["output"] + R.PROGRESS_SUFFIX)
            seen.add(str(side))
            prog = R.read_progress(side)
        out.append({"pid": pid, "name": name, "gb": gb, "elapsed_s": elapsed, "sim": d["sim"], "snap": d["snap"],
                    "output": d["output"], "progress": prog, "state": "running"})
    for f in progress_files:
        if str(f) in seen:
            continue
        prog = R.read_progress(f)
        if prog is None or prog.get("state") == "running":
            continue            # a live run that is not a DTFE binary's child we know: its own process row shows it
        output = str(f)[: -len(R.PROGRESS_SUFFIX)]
        d = parse_run_args(f"DTFE x.hdf5 {output}")
        out.append({"pid": prog.get("pid"), "name": "", "gb": None, "elapsed_s": prog.get("elapsed_s"),
                    "sim": d["sim"], "snap": d["snap"], "output": output, "progress": prog, "state": "died"})
    return out


def progress_files(data_root, extra_dirs=()) -> list[Path]:
    """Every progress sidecar '<prefix>.runlog.progress' (C1) under the data root's snapshot folders (per-family
    and flat layout) and in the custom-snapshot output folders."""
    found: list[Path] = []
    if root_ok(data_root):                      # an empty root is none (not the working directory)
        for pattern in ("*/snapdir_*/*.runlog.progress", "*/*/snapdir_*/*.runlog.progress"):
            found += Path(data_root).expanduser().glob(pattern)
    for d in extra_dirs:
        if Path(d).is_dir():
            found += Path(d).glob("*.runlog.progress")
    return sorted(set(found))


# ---------------------------------------------------------------------- progress parsing
_PARTS = re.compile(r"\[partitions (\d+)/(\d+) \| (\d+)%\]\s+elapsed ([^,]+),\s*"
                    r"(?:ETA ~?(\d+h(?: \d+m)?(?: \d+s)?|\d+m(?: \d+s)?|\d+s)|done)")
# wget -nv: one line per file fetched ('... URL:<url> [<bytes>/<bytes>] -> "<path>" [1]')
_WGET = re.compile(r'URL:\S+ \[(\d+)(?:/\d+)?\] -> "([^"]+\.hdf5)"')
_CHUNK = re.compile(r"^\s*\[(\d+)/(\d+)\] ")                  # lamina merge: '  [k/N] ...'
# lines that mean something went wrong although the tool exits 0 (download/merge report, not fail)
PROBLEM = re.compile(r"MISMATCH|Problem: Can't find|Error downloading|Error: |FAILED|NOT deleting")
PROGRESS = re.compile(r"\s*\[partitions \d+/\d+ \| \d+%\][^\n\[]*")   # the fragment to hide in logs
_SNAP = re.compile(r"Processing snapshot (\d+)")
# run_ps_pipeline.sh echoes the run_ps_dtfe.sh call with the snapshots it will compute (it passes no '-m': DTFE_GPU
# reaches run_ps_dtfe.sh in the environment; the pattern takes a ' -m' before the snapshots too)
_PLAN = re.compile(r"^\+ .*run_ps_dtfe\.sh -s (\S+) -g \d+(?: -m)?((?: \d+)+)\s*$")
_SIM = re.compile(r"^== (\S+): snapshots")
# lamina stack, each slice written: '... | 368/4096 written, ETA 20 h 41 min (about 16:52)' (no ETA at the last)
_STACK = re.compile(r"\| (\d+)/(\d+) written(?:, ETA ([^(]+?) \(about (\d{1,2}:\d{2})\))?\s*$")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    return _ANSI.sub("", s)


def parse_progress(text: str) -> dict:
    """The latest partition progress and snapshot seen in a chunk of run-script output."""
    info: dict = {}
    for m in _SNAP.finditer(text):
        info["snapshot"] = int(m.group(1))
    for m in _PARTS.finditer(text):
        info.update(done=int(m.group(1)), total=int(m.group(2)), percent=int(m.group(3)),
                    elapsed=m.group(4).strip(), eta=(m.group(5) or "done").strip())
    if "processed successfully" in text:
        info["snapshot_finished"] = True
    for m in _WGET.finditer(text):
        info["downloaded"] = info.get("downloaded", []) + [(m.group(2), int(m.group(1)))]
    for line in text.splitlines():
        m = _CHUNK.match(line)
        if m:
            info["chunk"] = (int(m.group(1)), int(m.group(2)))
        if PROBLEM.search(line):
            info["problem"] = info.get("problem", 0) + 1
        m = _PLAN.match(line)
        if m:
            info["planned"] = info.get("planned", 0) + len(m.group(2).split())
        m = _SIM.match(line)
        if m:
            info["sim"] = m.group(1)
        m = _STACK.search(line)
        if m:
            info["slices"] = (int(m.group(1)), int(m.group(2)))
            info["slices_eta"] = f"{m.group(3).strip()} ({m.group(4)})" if m.group(3) else ""
    return info
