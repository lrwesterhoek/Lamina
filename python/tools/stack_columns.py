"""Write the COLUMN COPY of a slice stack's fields (dtfelib.pointstack.write_columns), so planes through the stack along
its other two axes read fast: Explore's x- and y-planes of a z-stack, plot_pointeval_stack.py's cuts.

A stack is stored slice by slice, (slices, nv, nu). A plane at fixed v (one row of every slice) reads 'slices' short
runs, which is quick; a plane at fixed u (one value of every row of every slice) touches every disk page of the field's
file, the whole file (69 GB for a 4096 x 4096 x 1024 float32 density). The column copy, '<file>.cols' beside it in
(nu, slices, nv) order, makes that plane one contiguous read. It is a second copy of each field: as big as the field's
file (a 4096^2 x 1024 stack of density, streams and caustic: 120 GB more). Run it once the stack is finished; for a stack
still being written it copies the slices written so far, and the readers ignore the copy once more slices are written
(run it again then).

    python3 python/tools/stack_columns.py "<snapdir>/exact_stack_z4096x1024"
    python3 python/tools/stack_columns.py "<snapdir>/exact_stack_z4096x1024" --fields density --memory 4
    python3 python/tools/stack_columns.py "<snapdir>/exact_stack_z4096x1024" --check
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python/ on sys.path

from dtfelib import pointstack as PS  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stack", help="the stack folder (holding stack.json)")
    ap.add_argument("--fields", nargs="+", help="the fields to copy (default: all the stack holds)")
    ap.add_argument("--memory", type=float, default=2.0, help="GB of slices held at a time (default 2)")
    ap.add_argument("--force", action="store_true", help="write a copy again even when it is current")
    ap.add_argument("--check", action="store_true", help="only say which fields have a current copy, and the space")
    a = ap.parse_args(argv)

    st = PS.PointStack(a.stack)
    names = a.fields or list(st.fields)
    unknown = [n for n in names if n not in st.fields]
    if unknown:
        print(f"the stack has no {', '.join(unknown)}; it holds {', '.join(st.fields)}", file=sys.stderr)
        return 2
    written = int(st.done().sum())
    need = sum(PS.field_bytes(n, st.slices, st.nv, st.nu) for n in names if a.force or not st.columns_ready(n))
    free = shutil.disk_usage(st.path).free
    print(f"{st}\n{written} of {st.slices} slices written")
    for n in names:
        print(f"  {n}: {'current column copy' if st.columns_ready(n) else 'no current column copy'}, "
              f"{PS.field_bytes(n, st.slices, st.nv, st.nu) / 1e9:.1f} GB")
    print(f"to write: {need / 1e9:.1f} GB; free on the disk: {free / 1e9:.1f} GB")
    if a.check or need == 0:
        return 0
    if need > free - 5e9:
        print("not enough free space (keeping 5 GB free); copy fewer fields with --fields", file=sys.stderr)
        return 1
    if written < st.slices:
        print(f"note: only {written} of {st.slices} slices are written; run this again when the stack is finished")
    t0 = time.time()
    last = [0.0]

    def progress(msg):
        if time.time() - last[0] > 10:
            last[0] = time.time()
            print(msg, flush=True)

    took = PS.write_columns(st.path, names, memory=int(a.memory * 1e9), progress=progress, force=a.force)
    for n, s in took.items():
        print(f"  {n}: {s:.0f} s")
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
