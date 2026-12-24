"""What each figure of a folder was drawn from (its input files, its settings, the code that draws it), so that a figure
that is up to date is not drawn again. One record a folder, beside the figures: '.drawn.json', {file name: [digest, its
files (one a format)]}."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

RECORD = ".drawn.json"


def files(paths) -> list:
    """[[name, bytes, time written], ...] of those of 'paths' that are there."""
    out = []
    for p in paths:
        try:
            s = os.stat(p)
        except OSError:
            continue
        out.append([Path(p).name, s.st_size, s.st_mtime_ns])
    return out


def code(*sources) -> str:
    """A digest of the source files that are there."""
    h = hashlib.sha1()
    for p in sources:
        try:
            h.update(Path(p).read_bytes())
        except OSError:
            continue
    return h.hexdigest()


def digest(inputs, **settings) -> str:
    """The digest of a figure: its input files (paths) and whatever else decides how it looks."""
    return hashlib.sha1(json.dumps([files(inputs), settings], sort_keys=True, default=str).encode()).hexdigest()


def _read(folder) -> dict:
    try:
        d = json.loads((Path(folder) / RECORD).read_text())
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _write(folder, d: dict) -> None:
    part = Path(folder) / f"{RECORD}.{os.getpid()}"
    part.write_text(json.dumps(d, indent=1, sort_keys=True))
    part.replace(Path(folder) / RECORD)


def current(path, made_from: str) -> bool:
    """Whether the figure at 'path' is there, in every format it was written in, and was drawn from 'made_from' (a digest)."""
    path = Path(path)
    was = _read(path.parent).get(path.name)
    return isinstance(was, list) and was[0] == made_from and path.is_file() and all((path.parent / f).is_file() for f in was[1])


def note(path, made_from: str) -> None:
    """Record that the figure at 'path' was drawn from 'made_from', once all its files are written."""
    path = Path(path)
    if not path.is_file():
        return
    _write(path.parent, {**_read(path.parent), path.name: [made_from, sorted(q.name for q in path.parent.iterdir() if q.stem == path.stem)]})


def forget(path) -> None:
    """Drop the record of the figure at 'path', before it is drawn again: a drawing that is stopped leaves none."""
    path = Path(path)
    d = _read(path.parent)
    if d.pop(path.name, None) is not None:
        _write(path.parent, d)
