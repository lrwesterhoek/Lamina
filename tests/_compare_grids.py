#!/usr/bin/env python3
"""Two outputs of the programs, grid by grid: how far NEW is from OLD, in units of the field's rms.

    python tests/_compare_grids.py OLD NEW [--grid N | NX NY NZ] [--limit 1e-4] [--own 1e-3] [--planes] [--field a_den ...]

OLD and NEW are output names as the programs take them ('out/run', of which 'out/run.a_den' is a grid) or two single files. Every grid
file that either has is compared, plane by plane along x, so grids larger than the memory are no trouble. For each: the rms of the
difference and the largest one, both over the rms of OLD's field, the cells that differ, and the plane and the cell where it is worst.
For the density and the stream count also the largest over the cell's own value ('of itself'): their rms comes from the haloes, and a
void far off is a small part of it. --planes prints the rms and the largest difference of every plane that differs at all. Flags and
classes are counted: the share of the cells that differ.
Exit status 1 when a largest difference is above --limit, one 'of itself' above --own or a share of flags above --flags, when a file is
in one only, or when nothing was compared."""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

TABLE = Path(__file__).resolve().parent.parent / "python" / "dtfelib" / "field_table.json"
OWN = ("den", "streams")                                            # (positive ones, whose empty cells count as much as the full)
FLOOR = 1e-6                                                        # (of the mean density, or a stream: less is rounding in a cell that nothing reaches)
FLAGS = ("hidden_streams", "caustic", "causticClass", "tetTouch", "a_hidden_streams")


def fields():
    """The parts a cell of each file has, by the file's ending without its 'a_'"""
    return {f["suffix"].removeprefix("a_"): f["ncomp"] for f in json.loads(TABLE.read_text("utf-8"))["fields"]}


def grids(root, parts):
    """The grid files of an output, by their endings"""
    out = {}
    for path in sorted(glob.glob(glob.escape(root) + ".*")):
        name = path[len(root) + 1:]
        if name.removeprefix("a_") in parts:
            out[name] = path
    return out


def shape_of(path, parts, given):
    size = os.path.getsize(path)
    cells = np.prod(given) if given else None
    for kind in ("<f4", "<f8"):
        values, rest = divmod(size, np.dtype(kind).itemsize * parts)
        n = round(values ** (1 / 3))
        if not rest and values and (values == cells if given else n ** 3 == values):
            return tuple(given) if given else (n, n, n), kind
    sys.exit(f"{path}: {size} bytes are no grid of {'x'.join(map(str, given)) if given else 'as many cells along each axis (give --grid)'} with {parts} number(s) a cell")


def compare(old, new, parts, given, flags):
    """The sums over the planes of one field"""
    shape, kind = shape_of(old, parts, given)
    other, kind2 = shape_of(new, parts, given)
    if shape != other:
        sys.exit(f"{new}: {'x'.join(map(str, other))} cells, {old} has {'x'.join(map(str, shape))}")
    a, b = (np.memmap(p, k, "r", shape=(shape[0], shape[1] * shape[2], parts)) for p, k in ((old, kind), (new, kind2)))
    squares, power, largest, own, cells, where = np.zeros(shape[0]), 0.0, np.zeros(shape[0]), (-1.0, None), 0, [0] * shape[0]
    for i in range(shape[0]):
        u, v = np.asarray(a[i], float), np.asarray(b[i], float)
        with np.errstate(invalid="ignore"):
            d = np.abs(u - v)
        both = np.isnan(u) & np.isnan(v) | (u == v)
        d = np.where(both, 0.0, np.where(np.isfinite(d), d, np.inf))
        power += float(np.square(np.where(np.isfinite(u), u, 0.0)).sum())
        most = d.max(1)
        cells += int((most > 0).sum())
        if flags:
            most = (most > 0) * 1.0
        where[i] = int(np.argmax(most))
        squares[i], largest[i] = float(np.square(d).sum()), float(most[where[i]])
        of_itself = (d / np.maximum(np.abs(u), FLOOR)).max(1)
        j = int(np.argmax(of_itself))
        own = max(own, (float(of_itself[j]), (i, *divmod(j, shape[2]))), key=lambda o: o[0])
    unit = np.sqrt(power / a.size) or 1.0
    k = int(np.argmax(largest))
    return dict(rms=float(np.sqrt(squares.sum() / a.size) / unit), largest=float(largest[k] / unit), own=own, share=cells / (a.size // parts), cells=cells, unit=unit,
                plane=k, cell=(k, *divmod(where[k], shape[2])), planes=[(i, float(np.sqrt(squares[i] / a[0].size) / unit), float(largest[i] / unit)) for i in range(shape[0]) if largest[i] > 0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--grid", type=int, nargs="+", help="cells along each axis, where they are not alike")
    ap.add_argument("--limit", type=float, default=1e-4, help="the largest difference that passes, in the field's rms (default 1e-4)")
    ap.add_argument("--own", type=float, default=1e-3, help="the largest difference of a density or a stream count that passes, in the cell's own value (default 1e-3)")
    ap.add_argument("--flags", type=float, default=0.0, help="the largest share of cells with another flag or class that passes (default 0)")
    ap.add_argument("--field", nargs="+", help="these grids alone, by their endings: a_den a_vel ...")
    ap.add_argument("--planes", action="store_true", help="every plane along x that differs")
    args = ap.parse_args()
    if args.grid and len(args.grid) not in (1, 3):
        ap.error("--grid takes one number or three")
    given = args.grid * 3 if args.grid and len(args.grid) == 1 else args.grid
    parts = fields()
    if os.path.isfile(args.old) and os.path.isfile(args.new):
        name = Path(args.old).name.rsplit(".", 1)[-1]
        if name.removeprefix("a_") not in parts:
            sys.exit(f"{args.old}: no grid's ending ('.a_den', '.a_vel', ...)")
        a, b = {name: args.old}, {name: args.new}
    else:
        a, b = grids(args.old, parts), grids(args.new, parts)
    if args.field:
        a, b = ({k: v for k, v in d.items() if k in args.field} for d in (a, b))
    bad = [f"{name}: in {args.old if name in a else args.new} only" for name in sorted(a.keys() ^ b.keys())]
    print(f"{'grid':20s} {'rms':>9s} {'largest':>9s} {'of itself':>9s} {'cells':>10s}  the worst")
    for name in sorted(a.keys() & b.keys()):
        flags = name in FLAGS
        r = compare(a[name], b[name], parts[name.removeprefix("a_")], given, flags)
        of_itself, there = r["own"] if name.removeprefix("a_") in OWN else (0.0, None)
        over = [f"{r['cells']} cells have another flag"] if flags and r["share"] > args.flags else []
        if not flags and r["largest"] > args.limit:
            over.append(f"{r['largest']:.1e} of its rms off at {r['cell']}")
        if of_itself > args.own:
            over.append(f"{of_itself:.1e} of itself off at {there}")
        bad += [f"{name}: {why}" for why in over]
        own = f"{of_itself:9.1e}" if there else f"{'':9s}"
        print(f"{name:20s} {'' if flags else format(r['rms'], '.1e'):>9s} {'' if flags else format(r['largest'], '.1e'):>9s} {own} {r['cells']:10d}  "
              + (f"plane {r['plane']}, cell {r['cell']}" if r["cells"] else "the same numbers") + ("   <-- over the limit" if over else ""))
        if args.planes:
            for i, rms, most in r["planes"]:
                print(f"{'':12s}plane {i:5d} {rms:9.1e} {most:9.1e}")
    if not a.keys() & b.keys():
        bad.append("nothing to compare")
    print("\n".join(bad) if bad else f"within {args.limit:g} of the fields' rms, densities and stream counts within {args.own:g} of themselves")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
