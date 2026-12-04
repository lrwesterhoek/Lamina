"""The mean-field velocity divergence and shear of PS-DTFE outputs, written once for the whole grid, so the launcher's
Explore (and dtfelib's FieldSet.mean_field) read them as any grid instead of computing them plane by plane from the
velocity (at 1024^3 every plane was a pass over the 12.9 GB velocity grid).

    python3 python/tools/mean_field_grids.py '<data root>/TNG100/TNG100-3-Dark/snapdir_099/ps_output1024' [...]

Each argument is an output '<snapshot dir>/<prefix>'. Beside its '<prefix>.a_vel' it writes '<prefix>.a_velDivMean'
(N^3) and '<prefix>.a_velShearMean' (N^3 x 5): FieldSet.mean_field's values (the spectral gradient of the velocity
grid on the periodic box; raw u-units per Mpc, the binary's component order), then '<prefix>.meanfield.json', which
makes them trusted while the velocity grid stays as it is (dtfelib.io.mean_field_files). An output whose grids are up
to date is skipped (--force writes them again); standard DTFE and a face-gradient PS run store the mean field
themselves and are skipped. Memory: about 8 cubes of the grid at the peak (34 GB at 1024^3: close the launcher), checked
against what is free first; the shear's components wait in --stage-dir (default: the system's temporary folder;
5 cubes) until they are interleaved into the file.
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python/ on sys.path

import numpy as np  # noqa: E402

from dtfelib import fields as F  # noqa: E402
from dtfelib import io as IO  # noqa: E402
from void_outlines import available_bytes  # noqa: E402  (the catalogue build's reading: DTFE_FREE_GB, psutil, vm_stat)

NAMES = ("divergence", "shear")
SLAB_BYTES = 256 << 20                  # the interleaving's slabs


def _flush(f) -> None:
    """The file's bytes on the disk before the stamp says they are there (F_FULLFSYNC on macOS)."""
    f.flush()
    try:
        import fcntl
        fcntl.fcntl(f.fileno(), fcntl.F_FULLFSYNC)
    except (ImportError, AttributeError, OSError):
        os.fsync(f.fileno())


def _interleave(parts: list, out: Path, n: int, dt: np.dtype) -> None:
    """The (n,n,n) component files 'parts' as one (n,n,n,len(parts)) grid in 'out', a slab of x-layers at a time."""
    k = len(parts)
    step = max(1, SLAB_BYTES // (n * n * k * dt.itemsize))
    srcs = [open(p, "rb") for p in parts]
    try:
        with open(out, "wb") as f:
            for s in range(0, n, step):
                m = min(step, n - s)
                slab = np.empty((m, n, n, k), dtype=dt)
                for c, src in enumerate(srcs):
                    slab[..., c] = np.fromfile(src, dtype=dt, count=m * n * n).reshape(m, n, n)
                slab.tofile(f)
            _flush(f)
    finally:
        for src in srcs:
            src.close()


def write_output(root: Path, stage_dir: str | None, force: bool) -> str:
    """Write one output's grids (or say why not); one line of what was done."""
    if IO.output_estimator(root) != "ps":
        return f"{root}: standard DTFE stores the mean field itself: nothing to do"
    fs = IO.FieldSet(root.parent, method="ps", prefix=root.name)
    if fs.face_gradient:
        return f"{root}: this run stored the mean field itself (the face gradient): nothing to do"
    if not fs.has("velocity"):
        return f"{root}: no velocity grid"
    vel_path = fs._field_path("velocity")
    n, dt, box = fs.grid_n, fs._dtype_of("velocity"), fs.meta.box_mpc
    if not force and all(nm in IO.mean_field_files(vel_path, box) for nm in NAMES):
        return f"{root}: up to date"
    cube = n ** 3 * dt.itemsize
    ncomp = {nm: F._MF_NCOMP[nm] for nm in NAMES}
    peak = F.mean_field_peak_bytes(n, NAMES, dt.itemsize, streamed=True)
    avail = available_bytes()                               # what the other programs leave free now
    avail = IO._available_ram_bytes() if avail is None else avail
    if peak > avail:
        raise SystemExit(f"{root}: needs about {peak / 1e9:.1f} GB of memory and {avail / 1e9:.1f} GB is available "
                         "(close the launcher's Explore, or other programs)")
    stage = Path(stage_dir or tempfile.gettempdir())
    staged_bytes = sum(c for c in ncomp.values() if c > 1) * cube
    if shutil.disk_usage(stage).free < staged_bytes + 1e9:
        raise SystemExit(f"{root}: the stage folder {stage} needs {staged_bytes / 1e9:.1f} GB free (--stage-dir)")
    written_bytes = sum(ncomp.values()) * cube
    if shutil.disk_usage(vel_path.parent).free < written_bytes + 1e9:
        raise SystemExit(f"{root}: {vel_path.parent} needs {written_bytes / 1e9:.1f} GB free")

    paths = IO.mean_field_paths(vel_path)
    IO.mean_field_stamp_path(vel_path).unlink(missing_ok=True)   # nothing old stays trusted while this writes
    partial = {nm: p.with_name(p.name + ".partial") for nm, p in paths.items()}
    t0 = time.perf_counter()
    vel = np.memmap(vel_path, dtype=dt, mode="r", shape=(n, n, n, 3))     # read through the page cache: no copy kept
    with tempfile.TemporaryDirectory(dir=stage, prefix="meanfield_") as tmp:
        parts: dict = {nm: [] for nm in NAMES}
        for nm, c, res in F.mean_field_components(vel, box, NAMES):
            if c is None:                                   # one component: straight into its file
                with open(partial[nm], "wb") as f:
                    res.tofile(f)
                    _flush(f)
            else:                                           # a component of several: staged, interleaved below
                p = Path(tmp) / f"{nm}.{c}"
                res.tofile(p)
                parts[nm].append(p)
            del res
            print(f"  {nm}{'' if c is None else f' [{c}]'}: {time.perf_counter() - t0:.0f} s", flush=True)
        del vel
        for nm, ps in parts.items():
            if ps:
                _interleave(ps, partial[nm], n, dt)
    for nm in NAMES:
        os.replace(partial[nm], paths[nm])
    IO.write_mean_field_stamp(vel_path, box, NAMES)        # last: the grids are complete
    return (f"{root}: wrote {', '.join(p.name for p in paths.values())} ({written_bytes / 1e9:.1f} GB) in "
            f"{time.perf_counter() - t0:.0f} s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outputs", nargs="+", type=Path, help="'<snapshot dir>/<prefix>', e.g. .../snapdir_099/ps_output1024")
    ap.add_argument("--stage-dir", default=None, help="where the shear's components wait (default: the temporary folder)")
    ap.add_argument("--force", action="store_true", help="write grids that are up to date again")
    args = ap.parse_args(argv)
    for root in args.outputs:
        print(write_output(root, args.stage_dir, args.force), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
