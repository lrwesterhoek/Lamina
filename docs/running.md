# Running the programs

Both programs take an input file, an output root and options:

```bash
./DTFE    <input> <output root> --grid N [--periodic] --field <fields...> [options]
./PS-DTFE <input> <output root> --grid N [--periodic] --field <fields...> [options]
```

The input is Gadget HDF5 by default; `--input-format` selects binary Gadget or text (the binary Gadget format is
also recognised by itself). Lengths are in kpc unless `--mpc-unit 1`. `-h` lists the common options, `--full-help`
all of them. The output files are described in [output-files.md](output-files.md).

## Exact and Fast cell averages

Fields whose names end in `_a` (`density_a`, `velocity_a`, ...) are averages over each grid cell; the others are
values at the cell centre. Both programs compute the cell averages in one of two modes:

- **Exact** (`--exact`, the default): standard DTFE integrates its linear interpolant exactly over every cell;
  PS-DTFE gives every cell the exact share of each tetrahedron that overlaps it, and in 3D takes the velocity
  derivatives of the mean flow from exact integrals over the cell faces (`--face-gradient`; `--per-tet-gradient`
  takes each tetrahedron's own).
- **Fast** (`--sampled`): standard DTFE takes a Monte-Carlo average of each cell, and in 3D its velocity derivatives
  stay exact. PS-DTFE deposits at one point per cell: quick, with noisy values per cell, so smooth the grids before
  use; its velocity derivatives are then each stream's own, averaged over the streams.

## Device

On a `METAL=1` build standard DTFE puts its Exact average on the GPU, and PS-DTFE its Fast (sampled) deposit;
standard DTFE's Fast average and point evaluation stay on the CPU. PS-DTFE's Exact deposit stays on the CPU unless
asked: its geometry is in double there, while the GPU's float32 clipping can put a few percent of a thin caustic
tetrahedron's share in the neighbouring cell (measured on TNG100-3, 17 Dec 2026). `--gpu` or `LAMINA_GPU=1` asks for
the GPU, `LAMINA_GPU=0` keeps the CPU. In an Exact PS-DTFE run split into partitions, `--gpu-share` sends a share of
the partitions to the GPU and the rest to the free CPU cores at the same time; given without `--gpu` (other than `0`)
it asks for the GPU too, which is what the launcher's Speed does (`auto`, the default with `--gpu`, splits only in
`performance`). The run log names the device and why.

## Run mode

`--run-mode` sets how hard a run leans on the machine: `performance` takes every core and long GPU buffers,
`balanced` (the default; `performance` inside a SLURM or PBS job) most of the performance cores and short buffers,
so the display never waits on the GPU, and `gentle` half of them. The mode changes no byte of PS-DTFE's
single-precision grids (except through the GPU share) or of standard DTFE's single-precision Exact grids.

## Run times

TNG100-3-Dark at z = 0 (94 million particles, 75 Mpc/h) on a 512^3 grid, on an M1 Max with 64 GB, default run
mode, each program choosing its own plan:

| Program | Mode | Device | Wall time | Peak memory |
|---|---|---|---|---|
| `PS-DTFE` | Exact | GPU | 25 min 50 s | 34.1 GB |
| `PS-DTFE` | Fast | GPU | 9 min 36 s | 26.2 GB |
| `DTFE` | Exact | GPU | 7 min 9 s | 23.8 GB |
| `DTFE` | Fast | CPU | 5 min 54 s | 30.4 GB |

## Memory and long runs

**The automatic split.** Without `--partition` and `--max-concurrent` the program chooses both from the particle
count, the grid, the fields and the machine, and prints its choice and the predicted peak in an `AUTO-TUNE:` line;
options you give always win, and `--partition 1 1 1` keeps one tessellation. The budget is 60% of the RAM
(`LAMINA_MEM_FRACTION`), never more than the other programs leave free less 4 GB (`LAMINA_MEM_BUDGET_GB` sets it
outright). `--auto-tune-report` prints the plan and exits. The `SUMMARY` at the end of a run compares the predicted
peak with the measured one.

**The files a run writes.** `--list-outputs` prints them without reading the input: one
`OUTPUT-PLAN <bytes> <suffix> <values per cell> <cells> sure|maybe` line a file, then the total. `maybe` marks a file
the run may leave out (the caustic strata) or whose size is an upper bound (a text format, a `--grid-window` whose box
the input gives, the per-stream point records). The drivers check the free space with it.

**Freed memory on macOS.** Both programs start with the allocator's cache of freed blocks off (`MallocLargeCache=0`),
hand each partition's tessellation memory back after the partition and release the GPU's buffers at once, so their
peak is the memory they use.

**Out of core.** `--scratch-dir DIR` backs every allocation of 1 GB or more, in practice the full-size grids, with
memory-mapped files on a local disk, so a grid larger than the RAM runs with bit-identical results. DIR must be on a
local, non-synced volume.

**Tessellation cache.** `--tessellation-cache DIR` writes the tessellation and its vertex densities once; later runs
on the same inputs load them, whatever their grid, fields or sample points. Any change that would alter them is a
miss and a rebuild, never a wrong result. A PS-DTFE `--grid-window` run (a zoom, a stack's runs) loads only the
cells within reach of its window from a cached partition that has an occupancy map, with byte-identical grids;
`LAMINA_WINDOW_LOAD=0` loads every cell. A PS-DTFE composite server with `--flat-mesh` answers each partition from a
flat mesh beside its cached tessellation (`<cache file>.flat`: the tetrahedra it owns, their vertices and a cell index
as plain arrays, about half the cache's size), written the first time and mapped from then on: no partition is
reloaded between requests, and the answers are bit-identical. Explore's server and `./lamina stack --method point` use
it (`LAMINA_FLAT_MESH=0`, `--no-flat-mesh` turn it off).

**Positions in double.** PS-DTFE keeps the particles' Eulerian positions in double in the single-precision build
too (since 17 Dec 2026). A float position is off by a few parsec in a 75 Mpc box, and the exact average of a cell
in a caustic depends on the geometry of collapsed tetrahedra at that scale: float positions moved such cells by up to
40% against the double build (needle-like streaks a few cells long). The two builds now agree to float rounding.
A single-precision build's tessellation caches from before (descriptor `format=3`) held float positions and are
built again on first use (the old files can be deleted); a double build's are read as they are.

**Checkpoints and resume.** A partitioned run saves its merged grids and the finished partitions in
`<output root>.runlog.checkpoint`. After a crash, `--resume` computes only the missing partitions, and refuses,
naming what differs, when the build, the inputs, the split or the command line changed. A resumed run equals an
uninterrupted one byte for byte (PS-DTFE merged in index order, standard DTFE at the same thread count).

**Reproducibility.** The single-precision Exact grids are fixed-point sums that do not depend on the order of the
additions: the same at any thread count, on the CPU and the GPU. Fast grids, the unaveraged fields and the
`-double` programs follow the thread count at float rounding.

## Values at any points

`--sample-points FILE` evaluates the fields at arbitrary points (`x y z` per line or raw float64 triples, in Mpc)
and writes one record per point (`.pts_den`, ...). `--serve` keeps the tessellation in memory and answers point
requests on stdin; `dtfelib.Estimator` drives it from Python.
