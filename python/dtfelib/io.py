"""Unified loader for DTFE / PS-DTFE raw field grids: FieldSet hides what differs between the estimators (file
naming, density units, metadata from the combined_*.hdf5 header, PS-only fields, the velocity-gradient family)
and load() auto-tunes eager vs memmap reads. Usage: FieldSet(snapdir).density(units="mean"), .load("velocity")."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The field table: every grid file an output holds, written once in C++ (src/field_table.h) and read here from its
# copy python/dtfelib/field_table.json ('lamina field-table --json'; tests/py_field_table_test.py keeps the two the
# same). Each row: name, group (grid: the run grids FieldSet reads; aux: run grids it leaves out; mean: the four
# mean-field grids; extra: 'lamina meanfield --extra'), suffix, ncomp (3D) / ncomp2d, ps_only, velocity_exp, coarse
# rule, from_density, the word that asks for it, source, unit, label, diverging, log.
def _field_table() -> dict:
    import json
    return json.loads((Path(__file__).with_name("field_table.json")).read_text(encoding="utf-8"))


FIELD_TABLE = _field_table()
_ROWS = FIELD_TABLE["fields"]

# canonical field name -> (file suffix, components, ps_only); the 'a_' averaged prefix is inserted automatically.
# Velocity-gradient family under PS-DTFE: a face-gradient run (the default where it qualifies) stores the MEAN flow's
# grad<v> and writes '.a_velDivStreams' (FieldSet.face_gradient); any other run stores the STREAM AVERAGE <grad v>,
# which differs from standard DTFE's in folds. load(name, mean_field=True) gives the mean-field derivatives for BOTH
# methods (fields.mean_field_derivatives); '--ps-gradient stored' restores the stored grids.
# - hidden_streams: bitmask: bit 1 = multi-stream volume the stream count does not show (a fold thinner than the
#   sampling), bit 2 = mass from a tetrahedron none of whose sub-samples lies in the cell. Single-stream mask =
#   velocity_single_stream; '.unresolved' outputs hold a 0/1 mass flag instead (read as bit 1)
# - caustic: 0/1 fold-caustic cell flag (--ps-caustics): tetrahedra of BOTH orientations overlap the cell. Older grids
#   miss folds thinner than the sampling: read the fold with FieldSet.fold_mask()
# - caustic_class: --ps-caustics: caustic stratification bitmask (bits 0/1 parity = fold, 2-5 collapsed axes, 6
#   umbilic indicator, 7 A3 cusp, 8 A4 swallowtail; per sample); see src/CGAL_triangulation/ps_caustic_class.h and
#   io.caustic_collapse_max / caustic_is_fold
# - tet_touch: --exact: raw count of tetrahedra touching the cell (NOT a stream count; use 'streams')
# - dispersion_tensor: xx,xy,xz,yy,yz,zz
# - divergence, shear, vorticity, gradient: PS: grad<v> (face gradient) or <grad v> (note above)
# - the face gradient: the velocity-gradient family is then the MEAN flow's grad<v> (from exact face sums), and
#   divergence_streams holds the divergence of the stream average <grad v>; gradient/shear/vorticity_streams its
#   gradient, shear and vorticity, each where the run wrote the mean flow's. load(name, stream_average=True) reads them
# - mass_flux_divergence: div(sum_s rho_s v_s) (rho/rho_bar times velocity per Mpc) from exact face momentum sums: by
#   continuity -a d(1+delta)/dt, the rate a region gains or loses mass, caustic sheets included
FIELDS = {r["name"]: (r["suffix"], r["ncomp"], r["ps_only"]) for r in _ROWS if r["group"] == "grid"}

_PREFIX = {"ps": "ps_output.", "dtfe": "output."}

# The velocity-gradient family load(..., mean_field=True) serves (fields.MEAN_FIELD_NAMES, kept here too so that
# importing io never needs scipy).
MEAN_FIELD_NAMES = ("gradient", "divergence", "shear", "vorticity")
# The family load(..., stream_average=True) serves: the stream average <grad v> under either gradient route
STREAM_AVERAGE_NAMES = ("gradient", "divergence", "shear", "vorticity")

# The mean-field divergence, shear, vorticity and gradient of a whole output, each written ONCE from its velocity grid ('lamina meanfield':
# what mean_field() computes, raw u-units per Mpc, the binary's layout and component order) for
# readers to take instead of computing them: '<prefix>.a_velDivMean', '.a_velShearMean', '.a_velVortMean' and
# '.a_velGradMean' beside '<prefix>.a_vel'
# (their own suffixes: a PS output's '.a_velDiv' is the stream average unless the face gradient wrote it), trusted only
# while their record -- written last: the "meanfield" section of '<prefix>.manifest.json' (manifest_section), or the
# '<prefix>.meanfield.json' stamp of before -- names the velocity grid as it is now (size, mtime) and the same box.
MEAN_FIELD_FILES = {r["name"]: r["suffix"][3:] for r in _ROWS if r["group"] == "mean"}   # 'velDivMean' -> 'DivMean'
# The optional extras 'lamina meanfield --extra' (MEAN_FIELD_EXTRA) writes beside them, none by default: name ->
# (file suffix, components, made from the density grid). Each file is the velocity's name with its 'vel' replaced
# ('<prefix>.a_phi'); the same stamp vouches for them, those from the density only while the density grid it records
# is unchanged. The potential phi ((km/s)^2, nabla^2 phi = 3/2 Omega_m H0^2 delta / a), the tidal tensor d_i d_j
# nabla^-2 delta (xx xy xz yy yz zz; its trace delta), the acceleration -grad phi ((km/s)^2/Mpc), the linear-theory
# velocity -a H f grad nabla^-2 delta (km/s), the density gradient grad delta (1/Mpc), the momentum rho/rho_bar v, the
# Q-criterion (|Omega|^2 - |S|^2)/2 and the helicity v . curl v of the velocity gradient, and the Helmholtz parts of
# the velocity: curl-free k (k . v)/k^2 and rotational v minus it (the box mean stays in the rotational part).
EXTRA_FIELDS = {r["name"]: (r["suffix"], r["ncomp"], r["from_density"]) for r in _ROWS if r["group"] == "extra"}
# the options that choose them ('helmholtz' writes both parts)
EXTRA_OPTIONS = {opt: tuple(names) for opt, names in FIELD_TABLE["extra_options"].items()}


def output_estimator(root, streams: bool | None = None) -> str:
    """'ps' or 'dtfe' for the output '<dir>/<prefix>' (root): what its custom-snapshot job recorded
    ('<prefix>.gui.json'), else whether it has a stream-count grid (only the phase-space binary writes one; 'streams'
    says it when the caller knows), else its prefix (the run scripts' ps_*)."""
    import json
    root = Path(root)
    try:
        est = json.loads(Path(str(root) + ".gui.json").read_text()).get("estimator")
    except (OSError, ValueError, AttributeError):
        est = None
    if est in ("ps", "dtfe"):
        return est
    if streams is None:
        streams = any(root.with_name(f"{root.name}.{a}streams").is_file() for a in ("a_", ""))
    return "ps" if streams or root.name.startswith("ps") else "dtfe"


def mean_field_paths(velocity) -> dict:
    """name -> where the mean-field grid of the velocity grid file 'velocity' ('<prefix>.a_vel') is written: beside
    it, '<prefix>.a_velDivMean', '.a_velShearMean', '.a_velVortMean' and '.a_velGradMean'."""
    velocity = Path(velocity)
    out = {nm: velocity.with_name(velocity.name + sfx) for nm, sfx in MEAN_FIELD_FILES.items()}
    base = velocity.name[:-3] if velocity.name.endswith("vel") else velocity.name + "_"
    out.update({nm: velocity.with_name(base + sfx) for nm, (sfx, _, _) in EXTRA_FIELDS.items()})
    return out


def manifest_path(root) -> Path:
    """An output's manifest '<dir>/<prefix>.manifest.json' (src/analysis/manifest.h): how each part of the output was
    made and from what, a section per step: "run", "meanfield", "coarse" (per level), "bricks" (the fast-read copies)."""
    root = Path(root)
    return root.with_name(f"{root.name}.manifest.json")


def manifest_section(root, key: str):
    """One section of the output's manifest (a dict); None when the manifest or the section is missing."""
    import json
    try:
        m = json.loads(manifest_path(root).read_text())
    except (OSError, ValueError):
        return None
    s = m.get(key) if isinstance(m, dict) else None
    return s if isinstance(s, dict) else None


def _root_of_grid(grid_file) -> Path:
    grid_file = Path(grid_file)
    return grid_file.with_name(grid_file.stem)


def mean_field_old_stamp_path(velocity) -> Path:
    """The stamp lamina wrote before the manifest: '<prefix>.meanfield.json' (still read where the manifest has no
    "meanfield" section; removed when lamina writes the section)."""
    velocity = Path(velocity)
    return velocity.with_name(f"{velocity.stem}.meanfield.json")


def mean_field_stamp_path(velocity) -> Path:
    """The file vouching for mean_field_paths(velocity) now: the output's manifest when it has a "meanfield" section,
    else the old stamp '<prefix>.meanfield.json'."""
    root = _root_of_grid(velocity)
    return manifest_path(root) if manifest_section(root, "meanfield") is not None else mean_field_old_stamp_path(velocity)


def _mean_field_record(velocity):
    import json
    s = manifest_section(_root_of_grid(velocity), "meanfield")
    if s is not None:
        return s
    return json.loads(mean_field_old_stamp_path(velocity).read_text())


def run_exact_extras(velocity) -> dict:
    """name -> path of the extras the run wrote itself, exact ('--field momentum_a densityGradient_a': '.a_momentum',
    '.a_denGrad'), while the output's run record lists each file as it is now (size, mtime); {} when none
    (fieldset.cc run_exact_extras)."""
    velocity = Path(velocity)
    out = {}
    try:
        run = manifest_section(_root_of_grid(velocity), "run")
        files = run.get("files") if isinstance(run, dict) else None
        if not isinstance(files, dict):
            return out
        want = mean_field_paths(velocity)
        prefix = Path(_root_of_grid(velocity)).name + "."
        for nm in ("momentum", "density_gradient"):
            p = want.get(nm)
            rec = files.get(p.name[len(prefix):]) if p is not None else None
            if isinstance(rec, dict):
                try:
                    st = p.stat()
                except OSError:
                    continue
                if rec.get("size") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns:
                    out[nm] = p
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return out


def mean_field_files(velocity, box_mpc: float) -> dict:
    """name -> path of the mean-field grids written for the velocity grid file 'velocity' that its stamp vouches for
    (the velocity grid's size and mtime and the box as stamped -- box_mpc <= 0: not checked --, the file present, an
    extra made from the density only while the density grid is as stamped, a field made from the run's own gradient
    grid only while that grid is as stamped), with the extras the run wrote itself (run_exact_extras); {} when none."""
    velocity = Path(velocity)
    run = run_exact_extras(velocity)
    try:
        s = _mean_field_record(velocity)
        st = velocity.stat()
        if s["velocity"] != velocity.name or s["size"] != st.st_size or s["mtime_ns"] != st.st_mtime_ns \
                or (box_mpc > 0 and abs(float(s["box_mpc"]) - float(box_mpc)) > 1e-9 * abs(float(box_mpc))):
            return run
        density_ok = False
        if isinstance(s.get("density"), dict):
            d = s["density"]
            try:
                ds = velocity.with_name(d["name"]).stat()
                density_ok = d["size"] == ds.st_size and d["mtime_ns"] == ds.st_mtime_ns
            except OSError:
                density_ok = False
        gradient_ok, from_gradient = False, ()
        if isinstance(s.get("gradient"), dict):
            g = s["gradient"]
            from_gradient = tuple(g.get("fields", ()))
            try:
                gs = velocity.with_name(g["name"]).stat()
                gradient_ok = g["size"] == gs.st_size and g["mtime_ns"] == gs.st_mtime_ns
            except OSError:
                gradient_ok = False
        want = mean_field_paths(velocity)
        return {**run, **{nm: want[nm] for nm, fname in s["fields"].items()
                          if nm in want and fname == want[nm].name and want[nm].is_file()
                          and (density_ok or not EXTRA_FIELDS.get(nm, ("", 0, False))[2])
                          and (gradient_ok or nm not in from_gradient)}}
    except (OSError, ValueError, KeyError, TypeError):
        return run


# The coarse copies of a 3D output's grids ('lamina coarse'), for the launcher's Explore to show at once while a
# full-resolution plane is read (a z-plane of a 1024^3 grid is a pass over the whole file) and for its 3D view:
# '<dir>/coarse<L>/<prefix>.<suffix>', each grid at L^3 (L = 512, 256), over each block of the full grid's cells: the
# mean (exact for the cell averages a run writes: density, velocity, the face gradient), a bitwise OR for the bitmasks
# and flags, and for the velocity dispersion its
# value over the block's mass: sum rho (sigma^2 + (v - V)(v - V)) / sum rho, V the block's density-weighted velocity
# ('mass'; 'mass-den' without a velocity grid). Trusted file by file only while the level's record -- written last:
# the manifest's "coarse" section with the stamp '<dir>/coarse<L>/<prefix>.coarse.json' over it (a run that made the
# copies itself, '--coarse-copies') -- names the full grid as it is now (size, mtime) and the rule its copy took is today's.
COARSE_LEVELS = tuple(FIELD_TABLE["coarse_levels"])
COARSE_OR = tuple(r["suffix"] for r in _ROWS if r["coarse"] == "or")      # bitmasks and flags: OR over the block
COARSE_MASS = tuple(r["suffix"] for r in _ROWS if r["coarse"] == "mass")  # the dispersion over the block's mass
COARSE_GAS_MASS = tuple(r["suffix"] for r in _ROWS if r["coarse"] == "gas-mass")  # the gas's temperature over its gas


def coarse_mode(suffix: str) -> str:
    """How a grid file's suffix ('a_den', 'causticClass') is coarsened: 'mean', 'or', 'mass' or 'gas-mass'."""
    s = suffix[2:] if suffix.startswith("a_") else suffix
    return "or" if s in COARSE_OR else "mass" if s in COARSE_MASS else "gas-mass" if s in COARSE_GAS_MASS else "mean"


def copy_mode(root, suffix: str) -> str:
    """The rule the copy of '<root>.<suffix>' takes: coarse_mode, the dispersion's 'mass' with the same pass's density
    and velocity grids beside it, 'mass-den' with the density alone, else 'mean'; the velocity's 'mass-vel' (its
    block's momentum over its mass) with the density beside it; 'gas-mass' with the gas's density beside it, else 'mean'."""
    m = coarse_mode(suffix)
    root = Path(root)
    pas = "a_" if suffix.startswith("a_") else ""
    if suffix == f"{pas}vel":       # the velocity: the block's momentum over its mass (sum rho v / sum rho)
        return "mass-vel" if (root.parent / f"{root.name}.{pas}den").is_file() else "mean"
    if m == "gas-mass":
        return m if (root.parent / f"{root.name}.{pas}gasDen").is_file() else "mean"
    if m != "mass":
        return m
    if not (root.parent / f"{root.name}.{pas}den").is_file():
        return "mean"
    return "mass" if (root.parent / f"{root.name}.{pas}vel").is_file() else "mass-den"


def _stamped_mode(suffix: str, rec: dict) -> str:
    """The rule a stamp says a copy took (a copy written before the rules were recorded: the rules of then)."""
    if "mode" in rec:
        return str(rec["mode"])
    s = suffix[2:] if suffix.startswith("a_") else suffix
    return "or" if s in COARSE_OR else "mean"


def _deps_unchanged(root: Path, rec: dict) -> bool:
    """The other full grids a copy was weighted by (its stamp record's 'deps') still as they were."""
    for dep, d in (rec.get("deps") or {}).items():
        try:
            st = (root.parent / f"{root.name}.{dep}").stat()
        except OSError:
            return False
        if st.st_size != d["size"] or st.st_mtime_ns != d["mtime_ns"]:
            return False
    return True


def coarse_dir(root, level: int) -> Path:
    """Where the level-L coarse copies of the output '<dir>/<prefix>' go: '<dir>/coarse<L>'."""
    root = Path(root)
    return root.parent / f"coarse{int(level)}"


def coarse_own_stamp_path(root, level: int) -> Path:
    """The stamp 'coarse<L>/<prefix>.coarse.json' of a run that made copies of its grids itself, or of lamina before the
    manifest ('lamina coarse' moves it into the manifest)."""
    root = Path(root)
    return coarse_dir(root, level) / f"{root.name}.coarse.json"


def _manifest_level(root, level: int):
    c = manifest_section(root, "coarse")
    lv = c.get(str(int(level))) if c is not None else None
    return lv if isinstance(lv, dict) else None


def coarse_stamp_path(root, level: int) -> Path:
    """The file to watch for a change of the level-L copies' record: their stamp where there is one or the manifest's
    "coarse" section has no such level, else the manifest."""
    stamp = coarse_own_stamp_path(root, level)
    return manifest_path(root) if not stamp.is_file() and _manifest_level(root, level) is not None else stamp


def _coarse_record(root, level: int):
    """The level's record: the manifest's, with the files of the stamp (the later one) over it."""
    import json
    old, stamp = _manifest_level(root, level), coarse_own_stamp_path(root, level)
    if old is not None and not stamp.is_file():
        return old
    new = json.loads(stamp.read_text())
    if old is not None and all(old.get(k) == new.get(k) for k in ("prefix", "level", "n", "itemsize")):
        new["files"] = {**old.get("files", {}), **new.get("files", {})}
    return new


def coarse_files(root, level: int) -> dict:
    """suffix -> path of the level-L coarse copies of the output '<dir>/<prefix>' that the stamp vouches for: the full
    grid '<prefix>.<suffix>' still of the size and mtime stamped, the copy present and L^3 x the full grid's components,
    and made by today's rule for it (copy_mode); {} when none."""
    root = Path(root)
    try:
        s = _coarse_record(root, level)
        if int(s["level"]) != int(level) or s["prefix"] != root.name:
            return {}
        n, item = int(s["n"]), int(s["itemsize"])
        out = {}
        for sfx, rec in s["files"].items():
            full = root.parent / f"{root.name}.{sfx}"
            copy = coarse_dir(root, level) / f"{root.name}.{sfx}"
            try:
                st, cst = full.stat(), copy.stat()
            except OSError:
                continue
            ncomp = st.st_size // (n ** 3 * item)
            if (st.st_size == rec["size"] and st.st_mtime_ns == rec["mtime_ns"] and ncomp >= 1
                    and cst.st_size == int(level) ** 3 * ncomp * item
                    and _stamped_mode(sfx, rec) == copy_mode(root, sfx) and _deps_unchanged(root, rec)):
                out[sfx] = copy
        return out
    except (OSError, ValueError, KeyError, TypeError):
        return {}

# Fields the binary writes ONCE, with no 'a_' (averaged) counterpart: the deposit produces a
# single grid for them regardless of the u/a pass (see writeOutputData in src/input_output.cc).
# Without this, averaged=True (the default) would look for a nonexistent 'ps_output.a_caustic'.
_NO_AVG_VARIANT = {"caustic", "caustic_class", "tet_touch"}


# Bit layout of the 'caustic_class' mask, mirroring src/CGAL_triangulation/ps_caustic_class.h.
CAUSTIC_PARITY_POS = 1 << 0
CAUSTIC_PARITY_NEG = 1 << 1
CAUSTIC_COLLAPSE   = (1 << 2, 1 << 3, 1 << 4, 1 << 5)   # indexed by the collapse multiplicity k
CAUSTIC_DEGENERATE  = 1 << 6
CAUSTIC_CUSP        = 1 << 7
CAUSTIC_SWALLOWTAIL = 1 << 8


def caustic_is_cusp(mask):
    """Boolean mask of the A3 CUSP indicator (bit 7) of a 'caustic_class' / '.pts_caustic' grid. Only set when the
    run passed '--ps-caustic-cusps'. A CANDIDATE MAP, not a classification: the gradient it needs is a least-squares
    estimate over neighbouring tetrahedra, at the tessellation's resolution."""
    import numpy as np
    return (np.asarray(mask).astype(np.int64) & CAUSTIC_CUSP) != 0


def caustic_is_swallowtail(mask):
    """Boolean mask of the A4 SWALLOWTAIL indicator (bit 8) of a 'caustic_class' grid (same '--ps-caustic-cusps'
    run). PROXIMITY, not membership: A4 points are isolated, so the bit marks a band along the cusp curve.
    Not a subset of caustic_is_cusp(); OR the two for the whole A3-and-above skeleton."""
    import numpy as np
    return (np.asarray(mask).astype(np.int64) & CAUSTIC_SWALLOWTAIL) != 0


_FOLD_SLAB_CELLS = 16 << 20     # caustic_is_fold's slab size in cells (a module constant: the tests shrink it)


def caustic_is_fold(mask=None, streams=None, hidden=None, tol: float | None = None):
    """Boolean mask of the fold (A2) condition: tetrahedra of BOTH orientations overlap the cell/point. fold =
    (streams > 1 + tol) | (hidden_streams & 1) [| both parity bits of mask]: in a periodic box a point is multi-stream
    exactly where a folded tetrahedron covers it. Periodic runs only; inputs may be memmaps (axis-0 slabs)."""
    import numpy as np
    pair = CAUSTIC_PARITY_POS | CAUSTIC_PARITY_NEG
    if streams is None:
        if mask is None:
            raise ValueError("caustic_is_fold needs a caustic_class mask, or the streams grid (with hidden_streams)")
        if hidden is not None:
            raise ValueError("caustic_is_fold: 'hidden' needs 'streams' too (the union is streams > 1 OR hidden bit 1)")
        m = np.asarray(mask).astype(np.int64)
        return (m & pair) == pair
    tol = STREAM_TOL if tol is None else float(tol)
    shape = np.shape(streams)
    for name, other in (("mask", mask), ("hidden", hidden)):
        if other is not None and np.shape(other) != shape:
            raise ValueError(f"caustic_is_fold: {name} has shape {np.shape(other)}, streams {shape}")

    def part(sl):
        s = np.asarray(streams[sl], dtype=np.float32)
        f = (s - 1.0) > tol                                   # = ~single_stream_mask(s) & not empty
        if hidden is not None:
            f |= (np.rint(np.asarray(hidden[sl], dtype=np.float32)).astype(np.int32) & 1) != 0
        if mask is not None:
            f |= (np.asarray(mask[sl]).astype(np.int64) & pair) == pair
        return f

    if len(shape) == 0:
        return part(())
    out = np.empty(shape, dtype=bool)
    per = max(1, int(np.prod(shape[1:], dtype=np.int64)))
    step = max(1, _FOLD_SLAB_CELLS // per)                    # ~16M cells per slab: ~200 MB of temporaries
    for a in range(0, shape[0], step):
        sl = slice(a, min(a + step, shape[0]))
        out[sl] = part(sl)
    return out


def caustic_collapse_max(mask):
    """Highest collapse multiplicity k present in each cell of a 'caustic_class' grid: 0 = single-stream,
    1 = wall, 2 = filament, 3 = node; -1 where nothing was deposited."""
    import numpy as np
    m = np.asarray(mask).astype(np.int64)
    out = np.full(m.shape, -1, dtype=np.int8)
    for k, bit in enumerate(CAUSTIC_COLLAPSE):
        out = np.where((m & bit) != 0, np.int8(k), out)
    return out

# Velocity-derived fields are stored in Gadget u-units (u = v_pec/sqrt(a)). FieldSet.load() converts them to
# peculiar km/s by scaling with a**exp: 0.5 for first moments, 1.0 for second moments (the dispersion is a
# velocity VARIANCE). At z=0 the factor is exactly 1.0 (bit for bit). NOT listed: caustic, streams, tetTouch are
# dimensionless or density-based.
_VELOCITY_SCALE_EXP = {}
for _r in _ROWS:   # the field table's velocity_exp; the extras made from the density (potential ...) are physical
    if _r["velocity_exp"] is not None:
        _VELOCITY_SCALE_EXP.setdefault(_r["name"], _r["velocity_exp"])
del _r

# Tolerance for comparing 'streams' against an integer multiplicity: '.streams' is a float32 under every deposit,
# so an exact '== 1' test is never correct.
from .names import STREAM_TOL  # noqa: E402  (written once, in names.py)


# ---------------------------------------------------------------- machine awareness
# The Python loader's equivalent of the C++ auto-tune (src/auto_tune.h): FieldSet.load(mode="auto") returns an
# eager ndarray whenever the field fits the budget, else a memmap. Env overrides (also what makes tests
# deterministic): LAMINA_PY_RAM_GB (available-RAM override in GB), LAMINA_PY_LOAD_FRAC (fraction of available RAM
# one eager load may use, default 0.5).

def _available_ram_bytes() -> int:
    """Available (not total) RAM in bytes, best effort across platforms."""
    import os
    env = os.environ.get("LAMINA_PY_RAM_GB")
    if env:
        try:
            v = float(env)
            if v > 0:
                return int(v * 2 ** 30)
        except ValueError:
            pass
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    try:  # macOS: total physical RAM (no portable 'available'; the 0.5 budget absorbs the gap)
        import subprocess
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
        if out.returncode == 0:
            return int(out.stdout.strip())
    except (OSError, ValueError):
        pass
    try:  # Linux
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return int(8e9)  # conservative fallback


def _load_budget_bytes() -> int:
    """Bytes one eager load() may allocate before mode='auto' switches to memmap."""
    import os
    frac = 0.5
    env = os.environ.get("LAMINA_PY_LOAD_FRAC")
    if env:
        try:
            v = float(env)
            if 0 < v <= 1:
                frac = v
        except ValueError:
            pass
    return int(frac * _available_ram_bytes())


# the PS-DTFE run-log header's line on the velocity moments (src/user_options.cc, printed by every PS-DTFE run beside
# the command line): 'velocity moments : volume-weighted (the dispersion mass-weighted)'. A log of an older binary
# has none (tests/reference/gui/results.py _MOMENTS reads it the same way)
_MOMENTS_LINE = r"^\s*velocity moments\s+:\s+volume-weighted"


def run_velocity_weighting(method: str, runlog) -> tuple[str, str]:
    """How the velocity grid of a 'method' run whose log is 'runlog' was deposited: ('volume' | 'mass', why). A coarser
    view must be the mean a coarser run of the SAME deposit gives. A PS log with neither the header line 'velocity
    moments : volume-weighted' nor the flag is an older mass-weighted run; without the log, volume is assumed, and said."""
    import re
    if method != "ps":
        return "volume", "standard DTFE: the volume average"
    log = Path(runlog)
    try:
        raw = log.read_text(errors="replace")
    except OSError:
        return "volume", f"no {log.name}: the volume weighting (PS-DTFE's) assumed"
    if re.search(_MOMENTS_LINE, raw, re.M):
        return "volume", f"{log.name}: its header line 'velocity moments : volume-weighted'"
    if re.search(r"(^|\s)--ps-volume-weighted(\s|$)", raw, re.M):
        return "volume", f"{log.name}: --ps-volume-weighted"
    return "mass", (f"{log.name}: no --ps-volume-weighted and no 'velocity moments' header line "
                    "(an older PS-DTFE run, mass-weighted)")


# the run-log header's line on the velocity gradient's route (src/user_options.cc, printed where a field built on the
# gradient is computed): 'velocity gradient : from EXACT FACE sums, ...' for the face gradient, any other text for the
# stream average of each stream's own gradient (the launcher reads it the same way: tests/reference/gui/results.py _GRADIENT)
_GRADIENT_LINE = r"^\s*velocity gradient\s+:\s+(from EXACT FACE)?"
# the warning of a pass whose face sums found no fixed-point unit: that pass keeps the stream average
# (src/CGAL_triangulation/ps_interpolation.cc), and the warning does not say which pass
_FACE_OFF_FOR_A_PASS = "'--face-gradient' is off for this pass"


def run_face_gradient(runlog) -> bool:
    """Did the PS-DTFE run whose log is 'runlog' take the face gradient? The unaveraged ('_u') grids carry no
    marker, so the route is read from the header's last 'velocity gradient' line ('from EXACT FACE sums'). False
    without the log, without that line, or where a pass's face sums found no fixed-point unit."""
    import re
    try:
        text = Path(runlog).read_text(errors="replace")
    except OSError:
        return False
    if _FACE_OFF_FOR_A_PASS in text:
        return False
    found = re.findall(_GRADIENT_LINE, text, re.M)
    return bool(found) and found[-1] != ""


def _grid_shape_of(path: Path, ncomp: int) -> tuple[int, np.dtype]:
    """(N, dtype) of a raw N^3 x ncomp grid file, from its size alone: float32 (the default
    build) or float64 (a DOUBLE=1 build). The two never collide -- N^3 = 2 M^3 has no integer
    solution -- so the size is unambiguous."""
    size = Path(path).stat().st_size
    for dt in (np.float32, np.float64):
        item = np.dtype(dt).itemsize
        n = round((size / item / ncomp) ** (1 / 3))
        if n > 0 and n ** 3 * ncomp * item == size:
            return n, np.dtype(dt)
    raise ValueError(f"{path}: {size} bytes is not an N^3 x {ncomp} float32 or float64 grid")


@dataclass
class SnapshotMeta:
    box_mpc: float        # comoving box size, h-free Mpc
    redshift: float
    hubble_h: float
    n_particles: int
    particle_mass: float  # 1e10 Msun, h-free
    rho_bar: float        # 1e10 Msun / Mpc^3, h-free (n * m / V)


class FieldSet:
    def __init__(self, snapdir, method: str = "auto", averaged: bool = True,
                 prefix: str | None = None):
        self.snapdir = Path(snapdir)
        if not self.snapdir.is_dir():
            raise FileNotFoundError(f"snapshot directory not found: {self.snapdir}")
        self.averaged = averaged
        if prefix is not None:
            # alternate on-disk prefix (run_ps_dtfe.sh's OUTPUT_PREFIX override), e.g. 'ps_mw'. Only the PS run
            # script writes alternate prefixes, so method 'auto' resolves to 'ps'; pass method='dtfe' for a
            # hand-produced standard-DTFE set.
            prefix = prefix.rstrip(".") + "."
            self.method = "ps" if method == "auto" else method
        else:
            self.method = self._detect_method() if method == "auto" else method
        if self.method not in _PREFIX:
            raise ValueError(f"method must be 'ps', 'dtfe' or 'auto', got {method!r}")
        self.prefix = _PREFIX[self.method] if prefix is None else prefix
        if prefix is not None and not self._has_fields(prefix):
            raise FileNotFoundError(
                f"no grids with prefix {prefix.rstrip('.')!r} in {self.snapdir}")
        self.meta = self._read_meta()
        self._refuse_part()
        self._grid_n: int | None = None

    # ------------------------------------------------------------------ discovery
    def _has_fields(self, prefix: str) -> bool:
        # only real field grids count -- run logs and other same-prefix artifacts (e.g. the
        # ps_output.runlog an aborted run leaves behind) must not trigger detection, or a
        # snapshot with no usable PS grids would be classified 'ps' and then fail to load
        suffixes = {s for s, _, _ in FIELDS.values()}
        return any(p.name[len(prefix):].removeprefix("a_") in suffixes
                   for p in self.snapdir.glob(prefix + "*"))

    def _detect_method(self) -> str:
        ps = self._has_fields("ps_output.")
        dt = self._has_fields("output.")
        if ps and dt:
            # both estimators on disk: default deterministically to PS-DTFE (the primary
            # estimator of this project) rather than erroring -- but say so, loudly.
            print(f"{self.snapdir.name}: PS-DTFE and standard DTFE grids found, PS-DTFE taken")
            return "ps"
        if ps: return "ps"
        if dt: return "dtfe"
        raise FileNotFoundError(f"no grids in {self.snapdir}")

    def _field_path(self, name: str) -> Path:
        if name not in FIELDS:
            raise KeyError(f"unknown field {name!r}; known: {', '.join(FIELDS)}")
        suffix, _, ps_only = FIELDS[name]
        if ps_only and self.method != "ps":
            raise ValueError(f"field {name!r} is only produced by PS-DTFE (method='ps')")
        avg = "a_" if (self.averaged and name not in _NO_AVG_VARIANT) else ""
        return self.snapdir / f"{self.prefix}{avg}{suffix}"

    @property
    def face_gradient(self) -> bool:
        """Did this PS run store the MEAN flow's velocity derivatives itself (the face gradient)? Markers: the
        stream-average divergence '.a_velDivStreams' or the mass flux divergence '.a_massFluxDiv' (each written only
        by the face gradient, unless PS_STREAM_TWINS / PS_MASS_FLUX left it out); else the run log's route decides
        (run_face_gradient), as for the unaveraged grids. Standard DTFE: False. (fieldset.cc FieldSet::face_gradient)"""
        if self.method != "ps":
            return False
        try:
            if self._field_path("divergence_streams").exists():
                return True
            if self.averaged and self._field_path("mass_flux_divergence").exists():
                return True
        except (KeyError, ValueError):
            return False
        return run_face_gradient(self.snapdir / f"{self.prefix}runlog")

    def has(self, name: str, mean_field: bool = False, stream_average: bool = False) -> bool:
        """Is the grid on disk? mean_field=True asks whether load(name, mean_field=True) can serve it (PS-DTFE needs
        the 'velocity' grid); stream_average=True the same for load(name, stream_average=True)."""
        if mean_field and stream_average:
            raise ValueError("mean_field=True and stream_average=True ask for two different quantities: give one")
        if stream_average and self.method == "ps" and self.face_gradient and name in STREAM_AVERAGE_NAMES:
            name = f"{name}_streams"         # the face run stored the mean flow's under the plain name
        if mean_field and self.method == "ps" and name in MEAN_FIELD_NAMES:
            if self.face_gradient:           # the face gradient: the stored grids ARE the mean flow's
                return self._field_path(name).exists()
            return self.has("velocity")
        try:
            return self._field_path(name).exists()
        except (KeyError, ValueError):
            return False

    @property
    def grid_n(self) -> int:
        if self._grid_n is None:
            for probe in ("density", "velocity"):
                p = self._field_path(probe)
                if p.exists():
                    self._grid_n = _grid_shape_of(p, FIELDS[probe][1])[0]
                    break
            else:
                raise FileNotFoundError(f"no density/velocity file to infer grid size in {self.snapdir}")
        return self._grid_n

    def _dtype_of(self, name: str) -> np.dtype:
        """On-disk element type of a field's grid: float32 from the default build, float64
        from a DOUBLE=1 build ('make PS-DTFE DOUBLE=1'). Read from the file size."""
        path = self._field_path(name)
        ncomp = FIELDS[name][1]
        n = self.grid_n
        size = path.stat().st_size
        for dt in (np.float32, np.float64):
            if size == n ** 3 * ncomp * np.dtype(dt).itemsize:
                return np.dtype(dt)
        raise ValueError(f"{path}: {size} bytes is neither {n}^3 x {ncomp} float32 nor float64")

    # ------------------------------------------------------------------ metadata
    def _read_meta(self) -> SnapshotMeta:
        import h5py
        snaps = sorted(self.snapdir.glob("combined_*.hdf5"))
        if not snaps:
            raise FileNotFoundError(f"no combined_*.hdf5 snapshot in {self.snapdir} (needed for units)")
        with h5py.File(snaps[0], "r") as f:
            h = f["Header"].attrs
            box_mpc = float(h["BoxSize"]) / 1000.0          # h-free ckpc -> Mpc (see 'lamina merge')
            npart = int(h["NumPart_ThisFile"][1])
            mass = float(h["MassTable"][1])                  # 1e10 Msun, h-free
            if mass <= 0:                                    # per-particle masses instead of table
                mass = float(f["PartType1/Masses"][0])
            if "HFreeUnits" not in h:
                # combined files from before the units unification copy the raw TNG
                # MassTable (1e10 Msun/h) verbatim; normalize so meta is h-free either way
                mass /= float(h["HubbleParam"])
            return SnapshotMeta(
                box_mpc=box_mpc,
                redshift=float(h["Redshift"]),
                hubble_h=float(h["HubbleParam"]),
                n_particles=npart,
                particle_mass=mass,
                rho_bar=npart * mass / box_mpc ** 3,
            )

    def _refuse_part(self) -> None:
        """Grids of a part of the box ('<prefix>.extent.json', which the programs write beside those) are not the whole box's."""
        import json
        try:
            part = json.loads((self.snapdir / f"{self.prefix}extent.json").read_text())
            sides = [b - a for a, b in zip(part["box_mpc"][::2], part["box_mpc"][1::2])]
        except (OSError, ValueError, LookupError, TypeError):
            return
        if "window" in part or any(abs(s - self.meta.box_mpc) > 1e-4 * self.meta.box_mpc for s in sides):
            how = "--grid-window" if "window" in part else "--region or --box"
            raise ValueError(f"{self.snapdir / self.prefix.rstrip('.')}: grids of a part of the box ({how}): this needs the whole box's")

    # ------------------------------------------------------------------ loading
    @property
    def velocity_scale(self) -> float:
        """sqrt(a): the u-units -> peculiar km/s factor for FIRST velocity moments (second moments scale with a).
        load() applies these per _VELOCITY_SCALE_EXP; exactly 1.0 at z=0."""
        return float(np.sqrt(1.0 / (1.0 + self.meta.redshift)))

    def _scale_factor32(self, name: str) -> np.float32 | None:
        """The in-place u-units -> peculiar-km/s factor for 'name', or None when it is 1
        (z=0, or a field that carries no velocity units)."""
        exp = _VELOCITY_SCALE_EXP.get(name)
        if exp is None:
            return None
        factor = np.float32((1.0 / (1.0 + self.meta.redshift)) ** exp)
        return None if factor == np.float32(1.0) else factor

    def field_nbytes(self, name: str) -> int:
        """On-disk size of a field's grid in bytes, without reading it."""
        return self._field_path(name).stat().st_size

    def _open_memmap(self, name: str) -> np.memmap:
        """Read-only memmap of the raw on-disk grid, reshaped and size-checked."""
        path = self._field_path(name)
        if not path.exists():
            raise FileNotFoundError(f"{path} (field {name!r}, method {self.method!r})")
        ncomp = FIELDS[name][1]
        n = self.grid_n
        dtype = self._dtype_of(name)
        shape = (n, n, n) if ncomp == 1 else (n, n, n, ncomp)
        return np.memmap(path, dtype=dtype, mode="r", shape=shape)

    def load(self, name: str, scaled: bool = True, mode: str = "auto", mean_field: bool = False,
             stream_average: bool = False) -> np.ndarray:
        """Field as stored on disk, shape (N,N,N) or (N,N,N,ncomp), velocity-derived fields converted from Gadget u-units
        to peculiar km/s (scaled=False: raw). mode='auto' reads eagerly within the load budget, else a READ-ONLY memmap
        ('ram' / 'memmap' force either); an over-budget field needing scaling raises MemoryError. mean_field=True /
        stream_average=True: the mean-flow / stream-average velocity derivatives (MEAN_FIELD_NAMES / STREAM_AVERAGE_NAMES)."""
        if mode not in ("auto", "ram", "memmap"):
            raise ValueError(f"mode must be 'auto', 'ram' or 'memmap', got {mode!r}")
        if stream_average:
            if mean_field:
                raise ValueError("mean_field=True and stream_average=True ask for two different quantities: give one")
            if name not in STREAM_AVERAGE_NAMES:
                raise ValueError(f"stream_average=True serves {', '.join(STREAM_AVERAGE_NAMES)}; not {name!r}")
            if self.method == "ps" and self.face_gradient:
                plain, name = name, f"{name}_streams"   # the face run stored the mean flow's under the plain name
                if not self._field_path(name).exists():
                    if not self.averaged:           # (the '_u' pass's face run: face_gradient read its run log)
                        raise FileNotFoundError(
                            f"{self._field_path(name)}: the stream average of {plain!r} comes with the volume-averaged grids only")
                    raise FileNotFoundError(
                        f"{self._field_path(name)}: this run has no stream average of {plain!r}: compute {plain + '_a'!r} again")
        if mean_field:
            if name not in MEAN_FIELD_NAMES:
                raise ValueError(f"mean_field=True serves the velocity-gradient family {', '.join(MEAN_FIELD_NAMES)}; "
                                 f"not {name!r}")
            if self.method == "ps" and not self.face_gradient:
                return self.mean_field(name, scaled=scaled)
            # a PS run with the face gradient stores the mean flow's derivatives itself (exact face sums): read them
            # standard DTFE: the stored grid IS the gradient of its one single-valued velocity field, measured by the
            # estimator itself (cell averages of the interpolant's gradient) -- read it, never re-derive it
        factor = self._scale_factor32(name) if scaled else None
        if mode == "auto":
            mode = "ram" if self.field_nbytes(name) <= _load_budget_bytes() else "memmap"
        if mode == "memmap":
            if factor is not None:
                raise MemoryError(
                    f"field {name!r} ({self.field_nbytes(name) / 2 ** 30:.1f} GB) does not fit in the "
                    f"{_load_budget_bytes() / 2 ** 30:.1f} GB set for loading: use load_slice() or iter_slabs(), "
                    f"or force it with mode='ram'")
            return self._open_memmap(name)
        path = self._field_path(name)
        if not path.exists():
            raise FileNotFoundError(f"{path} (field {name!r}, method {self.method!r})")
        ncomp = FIELDS[name][1]
        data = np.fromfile(path, dtype=self._dtype_of(name))
        n = self.grid_n
        if data.size != n ** 3 * ncomp:
            raise ValueError(f"{path}: {data.size} values != {n}^3 x {ncomp}")
        if factor is not None:
            data *= factor                    # in place: fromfile owns the buffer
        return data.reshape((n, n, n) if ncomp == 1 else (n, n, n, ncomp))

    @property
    def velocity_weighting(self) -> tuple[str, str]:
        """How this output's velocity grid was deposited, and how that is known: ('volume' | 'mass', why), from its
        run log (run_velocity_weighting). A coarser view of it (a block mean, a quiver arrow) must be the mean a
        coarser run of the SAME deposit gives."""
        return run_velocity_weighting(self.method, self.snapdir / f"{self.prefix}runlog")

    def mean_field(self, names, scaled: bool = True):
        """The MEAN-FIELD velocity derivatives computed from this output's 'velocity' grid, for either method
        (fields.mean_field_derivatives). names: one name of MEAN_FIELD_NAMES (returns its grid) or a sequence (returns
        {name: grid}). Units follow load(). Raises MemoryError rather than swap."""
        from . import fields as _fields
        single = isinstance(names, str)
        wanted = (names,) if single else tuple(names)
        for nm in wanted:
            if nm not in MEAN_FIELD_NAMES:
                raise ValueError(f"no mean-field derivative {nm!r}; known: {', '.join(MEAN_FIELD_NAMES)}")
        written = mean_field_files(self._field_path("velocity"), self.meta.box_mpc)
        if all(nm in written for nm in wanted):                           # written once for the whole grid: read
            dt, n = self._dtype_of("velocity"), self.grid_n
            out = {}
            for nm in wanted:
                k = _fields._MF_NCOMP[nm]
                a = np.fromfile(written[nm], dtype=dt)
                if a.size != n ** 3 * k:
                    raise ValueError(f"{written[nm]}: {a.size} values is not a {n}^3 x {k} grid")
                out[nm] = a.reshape((n, n, n, k) if k > 1 else (n, n, n))
            return self._mean_field_scaled(out, wanted, single, scaled)
        vel = self.load("velocity", scaled=False, mode="memmap")          # raw u-units, never materialized whole
        peak = _fields.mean_field_peak_bytes(self.grid_n, wanted, vel.dtype.itemsize)
        if peak > _available_ram_bytes():
            raise MemoryError(f"the mean-field {', '.join(wanted)} of a {self.grid_n}^3 grid needs ~{peak / 2 ** 30:.1f} GB "
                              f"({_available_ram_bytes() / 2 ** 30:.1f} GB free)")
        out = _fields.mean_field_derivatives(vel, self.meta.box_mpc, wanted)
        del vel
        return self._mean_field_scaled(out, wanted, single, scaled)

    def _mean_field_scaled(self, out: dict, wanted: tuple, single: bool, scaled: bool):
        """mean_field()'s answer from its raw grids 'out'."""
        if scaled:
            for nm in out:
                factor = self._scale_factor32(nm)
                if factor is not None:
                    out[nm] *= factor
        return out[wanted[0]] if single else {nm: out[nm] for nm in wanted}

    def load_slice(self, name: str, axis: int = 2, index: int | None = None,
                   scaled: bool = True) -> np.ndarray:
        """One plane of a field, shape (N,N) or (N,N,ncomp), WITHOUT loading the cube: a read-only memmap, copying
        out only the plane. index=None takes the mid-plane. Same scaling as load(). axis=0 planes are contiguous
        on disk; axis 1/2 planes are strided (more read traffic, same bounded memory)."""
        if not 0 <= axis <= 2:
            raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
        n = self.grid_n
        index = n // 2 if index is None else index
        if not 0 <= index < n:
            raise IndexError(f"slice index {index} outside [0, {n})")
        mm = self._open_memmap(name)
        sl = [slice(None)] * 3
        sl[axis] = index
        plane = np.array(mm[tuple(sl)])       # copy out the plane; the memmap is then dropped
        del mm
        if scaled:
            factor = self._scale_factor32(name)
            if factor is not None:
                plane *= factor
        return plane

    def iter_slabs(self, name: str, scaled: bool = True, max_bytes: int | None = None):
        """Stream a field as (start, stop, slab) tuples of axis-0 slabs, each a SCALED, writable ndarray: bounded
        memory at any grid size. A slab stays within max_bytes (default 1/8 of the load budget, at least one
        plane); concatenating every slab reproduces load(name, mode='ram')."""
        mm = self._open_memmap(name)
        n = self.grid_n
        row_bytes = int(np.prod(mm.shape[1:], dtype=np.int64)) * mm.dtype.itemsize
        if max_bytes is None:
            max_bytes = max(_load_budget_bytes() // 8, row_bytes)
        thick = max(1, min(n, int(max_bytes // row_bytes)))
        factor = self._scale_factor32(name) if scaled else None
        for start in range(0, n, thick):
            stop = min(start + thick, n)
            slab = np.array(mm[start:stop])   # copy: writable, detached from the mapping
            if factor is not None:
                slab *= factor
            yield start, stop, slab

    def field_stats(self, name: str, scaled: bool = True) -> dict:
        """Streaming min/max/mean/std of the full (scaled) field at slab-bounded memory:
        the run-summary numbers for any grid size. float64 accumulation."""
        cnt = 0
        s = s2 = 0.0
        mn, mx = np.inf, -np.inf
        for _, _, slab in self.iter_slabs(name, scaled=scaled):
            d = slab.astype(np.float64, copy=False)
            cnt += d.size
            s += float(d.sum())
            s2 += float(np.square(d).sum())
            mn = min(mn, float(d.min()))
            mx = max(mx, float(d.max()))
        mean = s / cnt
        var = max(s2 / cnt - mean * mean, 0.0)
        return {"n": cnt, "min": mn, "max": mx, "mean": mean, "std": var ** 0.5}

    def density(self, units: str = "mean") -> np.ndarray:
        """Density with METHOD-INDEPENDENT units: units='mean' -> rho/rho_bar, 'physical' -> 1e10 Msun/Mpc^3
        (comoving, h-free). The on-disk convention is auto-detected from the grid's own mean; a grid matching
        neither (an outdated standard-DTFE output) triggers a loud warning."""
        raw = self.load("density")
        conv = self._density_convention(raw)
        if units == "mean":
            return raw if conv == "mean" else raw / self.meta.rho_bar
        if units == "physical":
            return raw * self.meta.rho_bar if conv == "mean" else raw
        raise ValueError("units must be 'mean' or 'physical'")

    def _density_convention(self, raw: np.ndarray) -> str:
        """'mean' (grid mean ~1) or 'physical' (grid mean ~rho_bar), detected by sampling."""
        m = float(np.mean(raw.flat[::997], dtype=np.float64))
        if 0.2 < m < 5.0:
            return "mean"
        ratio = m / self.meta.rho_bar
        if 0.2 < ratio < 5.0:
            return "physical"
        # neither convention: stale pre-overhaul grid; pick the closer one in log space but say so
        guess = "mean" if abs(np.log10(max(m, 1e-30))) < abs(np.log10(max(ratio, 1e-30))) else "physical"
        print(f"{self.snapdir.name}: the density's mean is {m:.3e}, not 1 or {self.meta.rho_bar:.3e}: compute this "
              f"snapshot again (read here in units of '{guess}')")
        return guess

    def velocity_single_stream(self) -> np.ndarray:
        """Velocity (N,N,N,3) km/s with NaN wherever the stream multiplicity differs from 1. PS-DTFE only (ValueError
        under method='dtfe'). The mask is a TOLERANCE (|streams - 1| > 1e-3), never an exact float equality; cells with
        bit 1 of 'hidden_streams' set are masked as well. averaged=True uses 'a_streams', False the raw '.streams'."""
        if self.method != "ps":
            raise ValueError("velocity_single_stream() needs PS-DTFE outputs (method='ps'); "
                             "the stream-count field is only produced by PS-DTFE")
        # mode='ram': the NaN masking below WRITES into the array, so it must never be the
        # read-only memmap that mode='auto' returns for over-budget grids. The mask grids are
        # only compared against, so auto (possibly memmap) is fine there.
        vel = self.load("velocity", mode="ram")
        multi = ~single_stream_mask(self.load("streams"),            # THE rule, shared with profiles
                                    self.load("hidden_streams") if self.has("hidden_streams") else None)
        vel[multi] = np.nan
        return vel

    def fold_mask(self) -> np.ndarray:
        """bool (N,N,N): the fold-caustic cells of this PS output (see caustic_is_fold: streams > 1 + tol, or
        '.hidden_streams' bit 1, OR the class mask's fold bits). Use this, never the raw 'caustic' grid, wherever a
        fold fraction is measured. Needs no '--ps-caustics' grid; grids are reduced in slabs from memmaps."""
        if self.method != "ps":
            raise ValueError("fold_mask() needs PS-DTFE outputs (method='ps'): standard DTFE has no streams")
        mask = self.load("caustic_class", mode="memmap") if self.has("caustic_class") else None
        if not self.has("streams"):
            if mask is not None:
                return caustic_is_fold(mask)
            if self.has("caustic"):
                return np.asarray(self.load("caustic", mode="memmap")) > 0.5
            raise FileNotFoundError(f"no streams, caustic_class or caustic grid in {self.snapdir} (prefix {self.prefix})")
        hidden = self.load("hidden_streams", mode="memmap") if self.has("hidden_streams") else None
        return caustic_is_fold(mask, streams=self.load("streams", mode="memmap"), hidden=hidden)

    # ------------------------------------------------------------------ helpers
    def slice(self, field: np.ndarray, axis: int = 2, index: int | None = None) -> np.ndarray:
        """Mid-plane (or given-index) slice; works for scalar and multi-component fields."""
        index = field.shape[axis] // 2 if index is None else index
        sl = [slice(None)] * 3
        sl[axis] = index
        return field[tuple(sl)]

    @property
    def cell_mpc(self) -> float:
        return self.meta.box_mpc / self.grid_n

    def __repr__(self):
        m = self.meta
        pfx = "" if self.prefix == _PREFIX[self.method] else f", prefix={self.prefix!r}"
        return (f"FieldSet({self.snapdir.name}, method={self.method!r}{pfx}, "
                f"grid={self.grid_n}^3, box={m.box_mpc:.2f} Mpc, z={m.redshift:.2f}, "
                f"rho_bar={m.rho_bar:.3f}e10 Msun/Mpc^3)")


def plane_geometry_matches(side: dict, center=None, planes: int = 1, thickness: float = 2.0,
                           supersample: int = 1, window=None) -> bool:
    """Does an image-plane sidecar ('lamina plane''s .json) describe this geometry? run_ps_pipeline.sh
    regenerates a plane whose sidecar differs, and the launcher predicts that. The centre counts only when one is
    given; a sidecar without 'supersample' means K = 1; 'window' is (u0, u1, v0, v1) in Mpc."""
    try:
        box = float(side["box"])
        if center is not None and abs(float(side["center"]) - float(center)) > 1e-9:
            return False
        if int(side.get("planes", 1)) != int(planes) or int(side.get("supersample", 1)) != int(supersample):
            return False
        if int(planes) > 1 and abs(float(side.get("thickness", 0.0)) - float(thickness)) > 1e-9:
            return False
        defaults = (0.0, box, 0.0, box)
        want = [defaults[i] if window is None or window[i] is None else float(window[i]) for i in range(4)]
        have = [float(side.get(k, d)) for k, d in zip(("u0", "u1", "v0", "v1"), defaults)]
        return all(abs(a - b) <= 1e-9 * max(1.0, abs(b)) for a, b in zip(have, want))
    except (KeyError, TypeError, ValueError, IndexError):
        return False


class PointPlane:
    """Point-evaluated image plane: the '<prefix>.pts_*' outputs of a '--sample-points' run on a plane from
    'lamina plane', plus its JSON sidecar. field(name) returns the CENTRAL sampled plane (nv, nu[, c]).
    Units mirror FieldSet.load; derived names (velDiv/velShear/velVort) need '.pts_velGrad'; see available()."""

    #: field -> (file extension, components, u-unit scale exponent as in _VELOCITY_SCALE_EXP)
    _PTS_FIELDS = {
        "density":    (".pts_den",     1, None),
        "streams":    (".pts_streams", 1, None),
        "velocity":   (".pts_vel",     3, 0.5),
        "dispersion": (".pts_velDisp", 6, 1.0),
        "velGrad":    (".pts_velGrad", 9, 0.5),
        "denGrad":    (".pts_denGrad", 3, None),
        # --ps-caustics: per-point caustic mask, same bit layout as the grid 'caustic_class'
        # (both parity bits set = the point sits on a fold). Decode with caustic_collapse_max().
        "caustic":    (".pts_caustic", 1, None),
    }
    _DERIVED = ("speed", "dispTrace", "dispMag", "velDiv", "velShear", "velVort", "denGradMag")

    def __init__(self, prefix, plane_json, redshift: float | None = None,
                 project: str = "plane"):
        import json
        self.prefix = Path(prefix)
        self.side = json.loads(Path(plane_json).read_text())
        self.nu, self.nv = int(self.side["nu"]), int(self.side["nv"])
        self.planes = int(self.side["planes"])
        # KxK sub-samples per output pixel (lamina plane --supersample): averaging the
        # block turns the POINT sample into an estimate of the pixel-AREA average, the
        # quantity the deposit grid reports. 1 = plain point sampling (the default).
        self.supersample = int(self.side.get("supersample", 1))
        # 'plane' = the central sampling plane (a zero-thickness cross-section);
        # 'slab' = mean over all planes, i.e. the slab-VOLUME average when combined with
        # enough planes (see lamina plane --planes; few planes ghost).
        if project not in ("plane", "slab"):
            raise ValueError("project must be 'plane' or 'slab'")
        self.project = project
        # The plane file is generated once and reused for every snapshot, so its sidecar redshift belongs to
        # whichever snapshot defined it. Order: explicit argument > this snapshot's header > sidecar.
        if redshift is not None:
            self.redshift = float(redshift)
        else:
            self.redshift = self._redshift_from_snapdir()
            if self.redshift is None:
                self.redshift = float(self.side.get("redshift", 0.0))
                print(f"{self.prefix.name}: no snapshot beside it, z = {self.redshift:.3f} taken from the slice's own file")
        n_disk = Path(f"{self.prefix}.pts_den").stat().st_size // 8
        k = self.supersample
        if n_disk != self.planes * self.nv * k * self.nu * k:
            raise ValueError(
                f"{self.prefix}.pts_den holds {n_disk} points, the slice has "
                f"{self.planes}x{self.nv * k}x{self.nu * k}: wrong slice file for this run")

    def _redshift_from_snapdir(self) -> float | None:
        """This snapshot's redshift from its own combined_*.hdf5 (the prefix's directory)."""
        try:
            import h5py
        except ImportError:
            return None
        snaps = sorted(self.prefix.parent.glob("combined_*.hdf5"))
        if not snaps:
            return None
        try:
            with h5py.File(snaps[0], "r") as f:
                return float(f["Header"].attrs["Redshift"])
        except (OSError, KeyError):
            return None

    def _scale(self, exp: float | None) -> float:
        return 1.0 if exp is None else float((1.0 / (1.0 + self.redshift)) ** exp)

    def _load(self, name: str) -> np.ndarray:
        ext, comps, exp = self._PTS_FIELDS[name]
        dtype = np.int32 if name in ("streams", "caustic") else np.float64
        k = self.supersample
        raw = np.fromfile(f"{self.prefix}{ext}", dtype=dtype)
        shape = (self.planes, self.nv * k, self.nu * k) + ((comps,) if comps > 1 else ())
        arr = raw.reshape(shape)
        if name == "caustic":
            # A BITMASK must never be averaged: both reductions are a bitwise OR, as the grid merges the same bits
            # across partitions, so a pixel reports "covered by a tetrahedron with these properties".
            arr = np.bitwise_or.reduce(arr, axis=0) if self.project == "slab" \
                  else arr[self.planes // 2]
            if k > 1:
                arr = np.bitwise_or.reduce(arr.reshape(self.nv, k, self.nu, k), axis=(1, 3))
            return arr
        arr = arr.mean(axis=0) if self.project == "slab" else arr[self.planes // 2]
        if k > 1:                                   # average each KxK sub-sample block
            tail = (comps,) if comps > 1 else ()
            arr = arr.reshape((self.nv, k, self.nu, k) + tail).mean(axis=(1, 3))
        s = self._scale(exp)
        return arr if s == 1.0 else arr * s

    def available(self):
        base = [n for n, (ext, _, _) in self._PTS_FIELDS.items()
                if Path(f"{self.prefix}{ext}").is_file()]
        out = list(base)
        if "velocity" in base:
            out.append("speed")
        if "dispersion" in base:
            out += ["dispTrace", "dispMag"]
        if "velGrad" in base:
            out += ["velDiv", "velShear", "velVort"]
        if "denGrad" in base:
            out.append("denGradMag")
        return out

    def field(self, name: str) -> np.ndarray:
        if name in self._PTS_FIELDS:
            return self._load(name)
        if name == "speed":
            v = self._load("velocity")
            return np.sqrt((v ** 2).sum(axis=-1))
        if name == "dispTrace":
            d = self._load("dispersion")                     # xx xy xz yy yz zz
            tr = d[..., 0] + d[..., 3] + d[..., 5]
            return np.sqrt(np.maximum(tr, 0.0))              # 3D velocity dispersion sigma
        if name == "dispMag":
            d = self._load("dispersion")
            xx, xy, xz, yy, yz, zz = (d[..., i] for i in range(6))
            return np.sqrt(xx**2 + yy**2 + zz**2 + 2*(xy**2 + xz**2 + yz**2))
        if name in ("velDiv", "velShear", "velVort"):
            # [d*3+j] = dv_j/dx_d (the binary's layout) -> g[d, j]
            g = self._load("velGrad").reshape(self.nv, self.nu, 3, 3)
            if name == "velDiv":
                return g[..., 0, 0] + g[..., 1, 1] + g[..., 2, 2]
            if name == "velVort":
                wx = g[..., 1, 2] - g[..., 2, 1]             # eps_kij dv_j/dx_i
                wy = g[..., 2, 0] - g[..., 0, 2]
                wz = g[..., 0, 1] - g[..., 1, 0]
                return np.sqrt(wx**2 + wy**2 + wz**2)
            sym = 0.5 * (g + np.swapaxes(g, -1, -2))
            div3 = (g[..., 0, 0] + g[..., 1, 1] + g[..., 2, 2]) / 3.0
            for i in range(3):
                sym[..., i, i] -= div3
            return np.sqrt((sym ** 2).sum(axis=(-1, -2)))
        if name == "denGradMag":
            return np.sqrt((self._load("denGrad") ** 2).sum(axis=-1))
        raise KeyError(f"unknown point field {name!r}; known: "
                       f"{', '.join(list(self._PTS_FIELDS) + list(self._DERIVED))}")

    @property
    def extent(self):
        """[u0, u1, v0, v1] in box units (h-free Mpc) for imshow."""
        return [self.side["u0"], self.side["u1"], self.side["v0"], self.side["v1"]]

    def __repr__(self):
        extra = f", {self.supersample}x{self.supersample} sub-samples" if self.supersample > 1 else ""
        return (f"PointPlane({self.prefix.name}, {self.nu}x{self.nv}x{self.planes}{extra}, "
                f"axis={self.side.get('axis')}, project={self.project}, "
                f"z={self.redshift:.2f}, fields: {', '.join(self.available())})")


def single_stream_mask(streams, hidden=None, tol: float = STREAM_TOL):
    """Boolean (N,N,N): the single-stream cells, |streams - 1| <= tol, and, when 'hidden_streams' is given,
    bit 1 clear. THE one rule: velocity_single_stream masks its complement,
    profiles.sample it."""
    import numpy as np
    s = np.asarray(streams, dtype=np.float32)
    out = np.abs(s - 1.0) <= tol
    if hidden is not None:
        out &= (np.rint(np.asarray(hidden, dtype=np.float32)).astype(np.int32) & 1) == 0
    return out
