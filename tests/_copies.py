"""The coarse copies of an output's grids that its records vouch for: the manifest's "coarse" section, a run's own stamp
'coarse<L>/<prefix>.coarse.json' over it."""
import json
from pathlib import Path


def coarse_copies(root, level):
    """The suffixes of the grids whose copy of 'level' cells a side is there whole, made of the grids that are there now."""
    root, folder = Path(root), Path(root).parent / f"coarse{level}"
    manifest, stamp = Path(f"{root}.manifest.json"), folder / f"{root.name}.coarse.json"
    record = json.loads(manifest.read_text()).get("coarse", {}).get(str(level), {}) if manifest.is_file() else {}
    if stamp.is_file():
        own = json.loads(stamp.read_text())
        same = all(record.get(k) == own[k] for k in ("prefix", "level", "n", "itemsize"))
        record = {**own, "files": {**(record["files"] if same else {}), **own["files"]}}

    def as_it_was(suffix, was):
        now = Path(f"{root}.{suffix}")
        return now.is_file() and (now.stat().st_size, now.stat().st_mtime_ns) == (was["size"], was["mtime_ns"])

    def whole(suffix, was):
        copy = folder / f"{root.name}.{suffix}"
        return copy.is_file() and copy.stat().st_size * record["n"] ** 3 == was["size"] * level ** 3
    return {suffix for suffix, was in record.get("files", {}).items()
            if as_it_was(suffix, was) and whole(suffix, was) and all(as_it_was(*d) for d in was.get("deps", {}).items())}
