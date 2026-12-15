"""Stream multiplicity and caustic class by cosmic-web environment: for every T-web or V-web class (0 void, 1 wall,
2 filament, 3 node, 'other' any other label) the volume and mass fractions and, WITHIN the class, the stream-multiplicity
distribution and the fold / collapse fractions. 'lamina webstreams' sums the cells and the density per class and bin
(its header has the rules: '.streams' is a FLOAT against dtfelib.STREAM_TOL, the bins named by threshold);
table_from_sums turns its table into the fractions, table_text and save_table write them."""

from __future__ import annotations

import json
import math

import numpy as np

WEB_NAMES = ("void", "wall", "filament", "node", "other")
STREAM_BINS = ("empty", "single", "hidden multi", "1 < s <= 3", "3 < s <= 5", "s > 5")
COLLAPSE_BINS = ("none", "k=0", "k=1", "k=2", "k=3")


def _frac(num, den):
    return float(num / den) if den > 0 else None


def table_from_sums(t: dict) -> dict:
    """The table of one output (None where a fraction is undefined) from 'lamina webstreams''s table (lamina.read_table):
    per class its cells, its share of the box's volume and mass, the mean multiplicity in both weightings, the stream
    bins within it and, with a caustic class, the fold fraction and the collapse bins."""
    n, m = np.asarray(t["cells"], dtype=np.int64), np.asarray(t["mass"], dtype=np.float64)
    s_sum, s_mass = np.asarray(t["streams_sum"], dtype=np.float64), np.asarray(t["streams_mass_sum"], dtype=np.float64)
    c, cm = np.asarray(t["collapse_cells"], dtype=np.int64), np.asarray(t["collapse_mass"], dtype=np.float64)
    fold, fold_m = np.asarray(t["fold_cells"], dtype=np.int64), np.asarray(t["fold_mass"], dtype=np.float64)
    with_caustic, mass_weighted = bool(t["@with_caustic"]), bool(t["@mass_weighted"])
    total_n, total_m = int(n.sum()), float(m.sum())
    classes = {}
    for i, name in enumerate(WEB_NAMES):
        cells, mass = int(n[i].sum()), float(m[i].sum())
        if cells == 0 and name == "other":
            continue
        entry = {
            "cells": cells,
            "volume_fraction": _frac(cells, total_n),
            "mass_fraction": _frac(mass, total_m) if mass_weighted else None,
            "mean_streams": _frac(s_sum[i], cells),
            "mean_streams_mass": _frac(s_mass[i], mass) if mass_weighted else None,
            "stream_bins": {b: {"volume": _frac(n[i, j], cells), "mass": _frac(m[i, j], mass) if mass_weighted else None}
                            for j, b in enumerate(STREAM_BINS)},
        }
        if with_caustic:
            entry["fold_fraction"] = {"volume": _frac(fold[i], cells),
                                      "mass": _frac(fold_m[i], mass) if mass_weighted else None}
            entry["collapse"] = {b: {"volume": _frac(c[i, j], cells), "mass": _frac(cm[i, j], mass) if mass_weighted else None}
                                 for j, b in enumerate(COLLAPSE_BINS)}
        else:
            entry["fold_fraction"] = entry["collapse"] = None
        classes[name] = entry
    return {"classes": classes, "stream_bins": list(STREAM_BINS), "collapse_bins": list(COLLAPSE_BINS),
            "total_cells": total_n, "with_caustic": with_caustic, "mass_weighted": mass_weighted,
            "tol": float(t["@tol"])}


def _pct(v) -> str:
    return "   --  " if v is None else f"{100.0 * v:6.2f}%"


def table_text(table: dict, title: str = "") -> str:
    """A fixed-width text rendering: one block per class, the bins in both weightings."""
    lines = []
    if title:
        lines += [title, "=" * len(title)]
    lines.append(f"cells: {table['total_cells']}   tolerance on s: {table['tol']}   "
                 f"mass weights: {'yes' if table['mass_weighted'] else 'no'}   "
                 f"caustic class: {'yes' if table['with_caustic'] else 'no'}")
    head = f"{'class':9s} {'volume':>8s} {'mass':>8s} {'<s>':>7s} {'<s>_m':>7s} | " + " ".join(f"{b:>12s}" for b in STREAM_BINS)
    lines += ["", "per class: its share of the box, the mean multiplicity, then the stream bins WITHIN the class "
                  "(volume-weighted; mass-weighted on the next line)", head, "-" * len(head)]
    for name, e in table["classes"].items():
        sb = e["stream_bins"]
        ms = "   --  " if e["mean_streams"] is None else f"{e['mean_streams']:7.3f}"
        mm = "   --  " if e["mean_streams_mass"] is None else f"{e['mean_streams_mass']:7.3f}"
        lines.append(f"{name:9s} {_pct(e['volume_fraction']):>8s} {_pct(e['mass_fraction']):>8s} {ms:>7s} {mm:>7s} | "
                     + " ".join(f"{_pct(sb[b]['volume']):>12s}" for b in STREAM_BINS))
        lines.append(f"{'  (mass)':9s} {'':>8s} {'':>8s} {'':>7s} {'':>7s} | "
                     + " ".join(f"{_pct(sb[b]['mass']):>12s}" for b in STREAM_BINS))
    if table["with_caustic"]:
        head = f"{'class':9s} {'fold':>8s} {'fold_m':>8s} | " + " ".join(f"{b:>8s}" for b in COLLAPSE_BINS)
        lines += ["", "caustic class within each class: fold (A2) cells, and the collapse multiplicity "
                      "(volume-weighted; mass-weighted on the next line)", head, "-" * len(head)]
        for name, e in table["classes"].items():
            c, f = e["collapse"], e["fold_fraction"]
            lines.append(f"{name:9s} {_pct(f['volume']):>8s} {_pct(f['mass']):>8s} | "
                         + " ".join(f"{_pct(c[b]['volume']):>8s}" for b in COLLAPSE_BINS))
            lines.append(f"{'  (mass)':9s} {'':>8s} {'':>8s} | " + " ".join(f"{_pct(c[b]['mass']):>8s}" for b in COLLAPSE_BINS))
    return "\n".join(lines) + "\n"


def save_table(table: dict, path, title: str = "") -> None:
    """'<path>.json' (the dict, None where undefined) and '<path>.txt' (table_text). The suffix is
    APPENDED: a path named by its redshift ('..._z0.50') must not lose '.50' to with_suffix (z = 0 and
    z = 0.5 would land on one file)."""
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{p}.json").write_text(json.dumps(table, indent=1))
    Path(f"{p}.txt").write_text(table_text(table, title))


def single_stream_fraction(table: dict, weighting: str = "volume") -> dict:
    """{class: fraction of the class that is single-stream (the 'single' bin)}; NaN where undefined."""
    out = {}
    for name, e in table["classes"].items():
        v = e["stream_bins"]["single"][weighting]
        out[name] = math.nan if v is None else v
    return out
