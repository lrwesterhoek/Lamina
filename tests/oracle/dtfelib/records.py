"""What the old Python launcher and analysis read of an output's records beside dtfelib.io's own (which this module
hands on): the coarse copies of its grids and what vouches for them, its estimator, an image plane's geometry."""

from __future__ import annotations

import json
from pathlib import Path

from .io import *  # noqa: F401,F403
from .io import (FIELD_TABLE, _ROWS, _VELOCITY_SCALE_EXP, _root_of_grid, manifest_path,  # noqa: F401
                 manifest_section, mean_field_old_stamp_path)


def output_estimator(root, streams: bool | None = None) -> str:
    """'ps' or 'dtfe' for the output '<dir>/<prefix>' (root): what its custom-snapshot job recorded
    ('<prefix>.gui.json'), else whether it has a stream-count grid (only the phase-space binary writes one; 'streams'
    says it when the caller knows), else its prefix (the run scripts' ps_*)."""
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


def mean_field_stamp_path(velocity) -> Path:
    """The file vouching for mean_field_paths(velocity) now: the output's manifest when it has a "meanfield" section,
    else the old stamp '<prefix>.meanfield.json'."""
    root = _root_of_grid(velocity)
    return manifest_path(root) if manifest_section(root, "meanfield") is not None else mean_field_old_stamp_path(velocity)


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
