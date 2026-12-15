"""The stream-multiplicity table the Python computed before 'lamina webstreams' (dtfelib.webstreams'
web_classes, stream_bins, collapse_bins, Accumulator and environment_table, unchanged): the reference
tests/py_lamina_webstreams_test.py checks lamina's sums against."""

from __future__ import annotations

import numpy as np

from dtfelib.io import STREAM_TOL, caustic_collapse_max, caustic_is_fold, single_stream_mask
from dtfelib.webstreams import COLLAPSE_BINS, STREAM_BINS, WEB_NAMES

_OTHER = len(WEB_NAMES) - 1


def web_classes(web) -> np.ndarray:
    """int8 labels 0..3 from a (float) web-class grid, rounded; anything else -> 4 ('other')."""
    w = np.rint(np.asarray(web, dtype=np.float32)).astype(np.int16)
    out = np.full(w.shape, _OTHER, dtype=np.int8)
    inside = (w >= 0) & (w <= 3)
    out[inside] = w[inside].astype(np.int8)
    return out


def stream_bins(streams, hidden=None, tol: float = STREAM_TOL) -> np.ndarray:
    """int8 index into STREAM_BINS per cell (see the module docstring for the thresholds)."""
    s = np.asarray(streams, dtype=np.float32)
    out = np.full(s.shape, 3, dtype=np.int8)                 # 1 < s <= 3
    out[s < 1.0 - tol] = 0
    near = np.abs(s - 1.0) <= tol                            # one stream by the count ...
    single = single_stream_mask(s, hidden, tol)              # ... and no hidden bit: THE rule (io.single_stream_mask)
    out[single] = 1
    out[near & ~single] = 2
    out[s > 3.0 + tol] = 4
    out[s > 5.0 + tol] = 5
    return out


def collapse_bins(caustic_class) -> np.ndarray:
    """int8 index into COLLAPSE_BINS: caustic_collapse_max + 1 (-1 'none' -> 0, k -> k + 1)."""
    return (caustic_collapse_max(caustic_class).astype(np.int8) + 1).astype(np.int8)


class Accumulator:
    """Counts and mass sums per (web class, bin); add() slabs, table() the fractions."""

    def __init__(self, with_caustic: bool, tol: float = STREAM_TOL):
        nw, nb, nc = len(WEB_NAMES), len(STREAM_BINS), len(COLLAPSE_BINS)
        self.tol, self.with_caustic = tol, with_caustic
        self.n = np.zeros((nw, nb), dtype=np.int64)         # cells per class and stream bin
        self.m = np.zeros((nw, nb), dtype=np.float64)       # mass (density sum) per class and stream bin
        self.s_sum = np.zeros(nw, dtype=np.float64)         # sum of the multiplicity per class
        self.s_mass = np.zeros(nw, dtype=np.float64)        # mass-weighted sum of the multiplicity
        self.c = np.zeros((nw, nc), dtype=np.int64)         # cells per class and collapse bin
        self.cm = np.zeros((nw, nc), dtype=np.float64)
        self.fold = np.zeros(nw, dtype=np.int64)            # fold cells per class
        self.fold_m = np.zeros(nw, dtype=np.float64)
        self.mass_weighted = False

    def add(self, web, streams, hidden=None, density=None, caustic_class=None):
        w = web_classes(web).ravel()
        b = stream_bins(streams, hidden, self.tol).ravel()
        s = np.asarray(streams, dtype=np.float64).ravel()
        nw, nb = self.n.shape
        self.n += np.bincount(w.astype(np.int64) * nb + b, minlength=nw * nb).reshape(nw, nb)
        self.s_sum += np.bincount(w, weights=s, minlength=nw)
        if density is not None:
            d = np.asarray(density, dtype=np.float64).ravel()
            self.m += np.bincount(w.astype(np.int64) * nb + b, weights=d, minlength=nw * nb).reshape(nw, nb)
            self.s_mass += np.bincount(w, weights=d * s, minlength=nw)
            self.mass_weighted = True
        if self.with_caustic:
            if caustic_class is None:
                raise ValueError("the accumulator was made with_caustic=True: pass the caustic_class slab")
            cb = collapse_bins(caustic_class).ravel()
            nc = self.c.shape[1]
            self.c += np.bincount(w.astype(np.int64) * nc + cb, minlength=nw * nc).reshape(nw, nc)
            fold = caustic_is_fold(caustic_class, streams=streams, hidden=hidden, tol=self.tol).ravel()
            self.fold += np.bincount(w, weights=fold, minlength=nw).astype(np.int64)
            if density is not None:
                self.cm += np.bincount(w.astype(np.int64) * nc + cb, weights=d, minlength=nw * nc).reshape(nw, nc)
                self.fold_m += np.bincount(w, weights=d * fold, minlength=nw)

    @staticmethod
    def _frac(num, den):
        return float(num / den) if den > 0 else None

    def table(self) -> dict:
        total_n, total_m = int(self.n.sum()), float(self.m.sum())
        classes = {}
        for i, name in enumerate(WEB_NAMES):
            cells, mass = int(self.n[i].sum()), float(self.m[i].sum())
            if cells == 0 and name == "other":
                continue
            entry = {
                "cells": cells,
                "volume_fraction": self._frac(cells, total_n),
                "mass_fraction": self._frac(mass, total_m) if self.mass_weighted else None,
                "mean_streams": self._frac(self.s_sum[i], cells),
                "mean_streams_mass": self._frac(self.s_mass[i], mass) if self.mass_weighted else None,
                "stream_bins": {b: {"volume": self._frac(self.n[i, j], cells),
                                    "mass": self._frac(self.m[i, j], mass) if self.mass_weighted else None}
                                for j, b in enumerate(STREAM_BINS)},
            }
            if self.with_caustic:
                entry["fold_fraction"] = {"volume": self._frac(self.fold[i], cells),
                                          "mass": self._frac(self.fold_m[i], mass) if self.mass_weighted else None}
                entry["collapse"] = {b: {"volume": self._frac(self.c[i, j], cells),
                                         "mass": self._frac(self.cm[i, j], mass) if self.mass_weighted else None}
                                     for j, b in enumerate(COLLAPSE_BINS)}
            else:
                entry["fold_fraction"] = entry["collapse"] = None
            classes[name] = entry
        return {"classes": classes, "stream_bins": list(STREAM_BINS), "collapse_bins": list(COLLAPSE_BINS),
                "total_cells": total_n, "with_caustic": self.with_caustic, "mass_weighted": self.mass_weighted,
                "tol": self.tol}


def environment_table(web, streams, hidden=None, density=None, caustic_class=None,
                      tol: float = STREAM_TOL, thickness: int | None = None) -> dict:
    """The table of one output (see the module docstring). Every grid (N,N,N), memmaps welcome;
    'thickness' = planes per slab (default: ~256 MB of float32 per grid)."""
    web = np.asarray(web) if not isinstance(web, np.memmap) else web
    n = web.shape[0]
    if thickness is None:
        plane = int(np.prod(web.shape[1:], dtype=np.int64)) * 4
        thickness = max(1, min(n, (256 << 20) // max(plane, 1)))
    acc = Accumulator(with_caustic=caustic_class is not None, tol=tol)
    for start in range(0, n, thickness):
        stop = min(start + thickness, n)
        sl = slice(start, stop)
        acc.add(web[sl], streams[sl], None if hidden is None else hidden[sl],
                None if density is None else density[sl], None if caustic_class is None else caustic_class[sl])
    return acc.table()
