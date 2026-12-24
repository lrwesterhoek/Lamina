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

PS-DTFE drops a tetrahedron squashed flatter than `|det| < 1e-6 edge^3` (a piece of the sheet at a fold). Its mass
then goes to its neighbours (with `--ps-vertex-mass`) or out of the grid (without it). `--ps-flat-tets` keeps it
instead, thickened along its own normal to twice that tolerance, so its whole mass stays where it lies; the run log
counts them. A few hundred of a few million tetrahedra are this flat; without `--ps-vertex-mass` they held 0.08% of
the mass on a crossed-waves test box.

## A fine map of a cluster

In a cluster's core tens of thousands of streams overlap, each made of tetrahedra as wide as the core. On a fine grid
the exact deposit then spends its time on the cells inside them: hours for a map of 1024 x 1024 cells. `--ps-map`
(PS-DTFE, 3D, on the CPU, `density_a` with its `.a_streams` alone) gives the same grids to float rounding from the
tetrahedra's edges, and visits only the cells under those. Its time goes with a tetrahedron's width in cells and with
the layers along z that it reaches, not with the number of cells in it. So make a map along z on a few cells in depth:

```bash
./PS-DTFE snapshot_000.hdf5 map --mpc-unit 1 --periodic --field density_a --ps-map \
    --grid 25000 25000 50 --grid-window 40 48 45 53 144 152
```

On a zoomed cluster with streams up to 11,800 a cell (2.8 million tetrahedra in the window, 4 cloud cores) the deposit
of a window of 1025 x 1025 cells took 30 s with 3 cells in depth and 90 s with 43, against 505 s for `--exact` with 43;
no cell differed by more than 4 parts in a million. The pass's sums take 32 bytes a cell while it runs.

## Curved cells on the particle lattice

`--ps-elements quadratic` replaces PS-DTFE's Delaunay tessellation with the particles' own starting lattice, for
simulations started from a cubic lattice (N-GenIC-style initial conditions). It cannot run on glass starts: TNG's
z = 127 positions (TNG50-3, TNG100-3, TNG300-3 checked) are a glass, so TNG runs keep the Delaunay tessellation. Every block of 2 x 2 x 2 lattice spacings is one curved
cell through its 27 particles (Hahn & Angulo 2016's tri-quadratic element), cut into straight tetrahedra
(`--ps-subdivide m`, default 2, per spacing and axis) whose exact cell averages fill the grid. The mass stays
exact. On test boxes it is as accurate as linear cells on 2 to 3 times the particles. The rms per-cell density
error was 0.36 against 0.50 for the Delaunay run on a strongly multi-stream Zel'dovich box, 0.08 against 0.19 on a
smoother one, and 0.019 against 0.147 on crossed sine waves.
`--ps-elements lattice-linear` cuts the lattice into straight tetrahedra instead, as a check of this path against
the Delaunay one. `--ps-elements cubic` takes tri-cubic cells of 3 x 3 x 3 spacings through 64 particles (the last
one or two of 2 spacings where n is no multiple of 3). It cuts about 17% more cell pieces than quadratic cells and
took about 20% longer on 256^3 CAMELS particles.

- It needs a periodic box of n^3 particles and `--exact`. It writes `density_a` (with `.a_streams`), `velocity_a`,
  `gradient_a` and the divergence, shear and vorticity (each sub-tetrahedron's own gradient, volume-weighted as the
  velocity; `--face-gradient` is refused), `dispersion_a` (about the mass-weighted mean, as the Delaunay path's) and
  the `--ps-caustics` fold mask (bit 0 / bit 1: a sub-tetrahedron of either orientation in the cell; no
  `.causticClass` strata, no `--ps-caustic-cusps`). On straight lattice cells these equal the Delaunay run's
  (`--per-tet-gradient`) to float rounding. It does not combine with `--partition` (it works in x slabs of its own,
  so the partition planner does not run), `--sample-points`, `--serve` or `--ps-halo-release`. The grid is summed in
  x slabs (`LAMINA_LATTICE_SLAB_GB` gives their size; else they fill what the particles and the grids leave of 70% of
  RAM, up to a quarter of it), and the log says beforehand how much memory the run takes.
- With `--ps-lattice-ids` on a Gadget, Arepo or SWIFT HDF5 snapshot that has no initial positions of its own, the
  particles are read straight onto their lattice sites, 24 bytes a site (36 when its positions are float64), instead of
  into the general particle list (132 bytes a particle at its peak), and the grids are the same: a 910^3 box takes 48 GB
  of a 64 GB machine with 1024^3 grids of the density and velocity (41 with the thinnest slabs), instead of 100.
  `LAMINA_LATTICE_DIRECT=0` goes back to the list.
- Two neighbouring tetrahedra share a face, and a run that writes no more than the density, the stream count, the velocity
  and its gradient (with the divergence, shear and vorticity) cuts each face into the grid once for both. That is 3.8
  times faster than cutting tetrahedron by tetrahedron (on a Mac with an M1 Max, 6 threads: a 910^3 box on a 1024^3 grid
  in 33 minutes instead of 2 h 8, 128^3 particles on a 144^3 grid in 5.4 s instead of 21.1), with the same grids: a
  millionth apart at most in single precision, 1e-9 in double. `dispersion_a`, `--ps-caustics`, `--ps-cell-streams`
  and `--ps-fold-levels` still go tetrahedron by tetrahedron.
- `--grid-window` works as on the Delaunay path (wrapping across the box edge): only the elements that reach the
  window are cut, and the window holds the full run's cells. With no tessellation to build or load this is fast: a
  4 x 4 Mpc/h window one cell thick of a 96^3-particle box took 0.4 s, against 36 s for the whole 96^3 grid. On
  CAMELS 512^3 (a Mac, 20 Dec) a 128^3-cell window wrapping across the box edge took 54 s and held the full run's
  cells; a 5 x 5 Mpc/h patch one cell thick took 11-19 s, nearly all of it reading the snapshot and placing the
  particles (the cut itself 0.3 s). These times are for the cut tetrahedron by tetrahedron, which Explore's zooms still take
  for their dispersion and folds.
- With `--tessellation-cache DIR` the run keeps the placed lattice there (`lattice_<key>.bin`: each site's
  position and velocity in float, 24 bytes a particle, 3.2 GB for 512^3; 36 bytes, with the displacement in double, when
  the snapshot's positions are float64 or the particles did not come straight from it), keyed by the snapshot (its
  size and time), the initial-conditions file, the units, the box and the site options. The next lattice run with
  the same inputs reads that file instead of the snapshot and only cuts: the same cells. On CAMELS the 5 x 5 Mpc/h
  patch then took 3.8 s instead of 11.3 s and 5.2 GB instead of 17.7 GB; the run that writes the file takes about 4 s
  longer. It is skipped when the folder's disk would keep less than 16 GB free (`LAMINA_LATTICE_CACHE_MIN_GB`);
  `LAMINA_LATTICE_CACHE=0` turns it off. A changed snapshot gets a new file; delete old ones by hand.
  Explore's exact zoom on a curved-cell run (the run's `.gui.json`, or the program call in its `.runlog`, names its
  cells and site options, `--ps-lattice-tiles` included) cuts the same cells this way, with no partitions or face
  gradient. It passes its cache folder, so the first zoom of a snapshot reads it and keeps the lattice, and later ones
  read only the kept lattice. With sites from the IDs it reads no initial-conditions file.
- The lattice site of each particle comes from its initial position (it must lie within 0.45 spacings of a site)
  or, with `--ps-lattice-ids`, from its ParticleID (ID - min ID = (i n + j) n + k, as N-GenIC numbers lattice starts). The
  ID route needs no initial-conditions file, and it keeps the displacement already present at the start redshift.
  N-GenIC and 2LPTic number a lattice built by tiling a small grid "glass" tile by tile instead; give the tiles per
  axis (their `GlassTileFac`) with `--ps-lattice-tiles T`. CAMELS' N-body runs need `--ps-lattice-tiles 8` (a 64^3
  grid tiled to 512^3, read from their initial-conditions files). `--ps-lattice-tiles auto` finds the tiling itself:
  it tries each divisor of n on about 100,000 particles and keeps the one whose sites lie closest to the initial
  positions (the log names it), so it needs those positions (`--ps-lagrangian-input` or the snapshot's own).
- `./lamina twin` makes such a run for a TNG box: see [tng.md](tng.md#a-lattice-twin-for-curved-cells).
  A zoom simulation of one of its clusters ([`lamina zoom`](tng.md#zoom-simulations-lamina-zoom)) has particles of
  several sizes and takes the straight cells.
- `--ps-fold-levels L` (default 0) halves a sub-cube again where a fold crosses it. On the tests this closed only
  about 20% of the gap to the curved cell's own limit, and a run with it goes tetrahedron by tetrahedron, 6 to 30 times
  slower; a higher `--ps-subdivide` gains more for far less time. On a smooth Zel'dovich box it changed nothing.
- Quadratic or cubic: measured against a 64 times finer sampling of the same smooth (band-limited) Zel'dovich map,
  48^3 particles on a 48^3 grid, the rms per-cell density error was 0.12 for straight cells, 0.072 / 0.065 for
  quadratic ones at 2 / 4 sub-cubes per spacing and 0.058 / 0.057 for cubic ones, at the same time. On a toy N-body
  box (64^3 particles taken from a 128^3 run, against that run) cubic cells were worse: per-cell error 0.50 straight,
  0.41 quadratic (m = 2 and 4), 0.43 / 0.47 cubic (m = 2 / 4), equal once smoothed over 1-2 cells, and they made more
  false multi-stream volume. On CAMELS at z = 0 with every second particle per axis (256^3, against all 512^3 cut 4
  times per spacing) the per-cell error was 0.85 cubic, 0.72 quadratic and 0.84 straight, and the velocity error
  0.094, 0.077 and 0.094. So cubic cells suit smooth, high-redshift fields; quadratic stays the choice at low
  redshift.
- What was tried and left out, with the numbers: refining only where the cell bends (adaptive subdivision) was no
  faster for the same error, because the per-cell error is the same share of the density from voids to halos, and
  mixed sub-cube sizes leave cracks that count as extra streams. A GPU deposit was not built: on the Mac the GPU
  path for Delaunay cells already ran slower than the CPU's clip, and the GPU has no double precision.
- `--ps-cell-streams K` writes each cell's streams: `<root>.a_stream_n` (uint32 per cell: how many streams) and
  `<root>.a_stream_rec` (per stream, cell by cell, heaviest first: float32 rho_s/rho_bar, the fraction of the cell it
  covers, and its mass-weighted vx vy vz). Past K streams the K-th record holds the rest. A stream is the pieces of
  the sheet in the cell that join across neighbouring sub-cubes with the same orientation, so a fold narrower than a
  sub-cube is not split. The streams' densities and volume fractions add up to `.a_den` and `.a_streams`.
- The sums are doubles added by the threads in any order, so a rerun can differ in the last bits. The Delaunay path
  is order-free.
- The run logs its progress every minute (share of the elements done, time left) and puts it in the progress
  sidecar as phase `lattice`.

## Per-stream values on the Delaunay path

`--ps-cell-streams K` also runs on the Delaunay tessellation, so it works on glass starts such as TNG's. It writes
the same two files as on the lattice (`<root>.a_stream_n`, `<root>.a_stream_rec`; see above). Each tetrahedron's
piece of a cell is one record. At the end, a cell's pieces join into one stream where their tetrahedra share a face
and have the same orientation (folded or not): a stream is a fold-free patch of the sheet that stays connected
inside the cell. The face labels come from the particle IDs (a reader without IDs gets the particles numbered).
`LAMINA_CELL_STREAMS_JOIN=cubes` joins by Lagrangian position instead: pieces whose tetrahedra have their centres in
neighbouring cubes (`LAMINA_CELL_STREAMS_LAG` mean particle spacings, default 0.5; `LAMINA_CELL_STREAMS_ADJ`: 1
across faces, 2 also across edges (the default), 3 also across corners).

- It needs `--exact`, `density_a` and `velocity_a`, and runs the deposit on the CPU (a GPU request falls back with a
  warning). It combines with `--grid-window` and `--partition`, but not with `--serve` or `--sample-points`.
- Memory and time grow with the deposit's pieces (tetrahedra x cells each reaches), so use it with a modest grid
  or a `--grid-window`. The records (40 B each) are kept per x slab of the output grid. Past
  `LAMINA_CELL_STREAMS_GB` (default a quarter of RAM) they spill to `<root>.streams-spill.slab<k>` files in
  `--scratch-dir` (else beside the output), which the run removes at the end, and the end reads them back in groups
  of cells that fit that budget. On a 128^3-particle test box at grid 256 (4 cores, a 2 GB budget) the run took
  119 s instead of 49 s, held 343 million records (13.7 GB, spilled) and peaked at 4.4 GB of RAM. On TNG50-3 at
  grid 512, the middle 1/27 of the box (172^3 cells) took 12 min instead of 4.5 min with the cube join and held 1
  billion records (33 GB then; about 40 GB with the face join).
- The grids (`.a_den`, `.a_vel`, `.a_streams`) are byte-identical to a run without the option; the streams'
  densities and volume fractions add up to them.
- Accuracy, against a 64x finer reference on Zel'dovich test boxes: the face join found the streams that cover at
  least 10% of a cell in 63% (smooth box) and 37% (rough box) of the multi-stream cells; the cube join in 58% and
  32%; straight and curved lattice cells in 46% and 75% (smooth box). On crossed sine waves the face join split
  0.01% of the single-stream cells, the cube join 0.9%. A fold that the particles do not resolve is one stream.
- Both joins leave small fragments, the face join more in the densest cells (where the sheet folds between
  neighbouring particles). Count streams above a volume fraction (0.05 to 0.1) or mass share rather than raw:
  above a volume fraction of 0.05 the face join's mean counts were 1.6, 3.8 and 7.9 where the reference had 2.0,
  3.6 and 6.0 (rough box, cells where the reference's `.a_streams` is 1-2, 2-4 and 4-10); the cube join's 1.4,
  3.0 and 4.1.

## Per-stream maps

At the end of a `--ps-cell-streams` run (lattice or Delaunay) PS-DTFE turns the records into five grids that Explore
shows as fields, in the run's precision and cell order:

| File | Explore field | Holds |
| --- | --- | --- |
| `.a_cellStreams` | streams in the cell (per-stream) | the streams found in the cell (fragments included) |
| `.a_cellStreamsMajor` | streams covering ≥5% of the cell | the streams that cover at least 5% of the cell's volume |
| `.a_stream1Den` | heaviest stream's density | the heaviest stream's mass over the volume it covers, / ρ̄ (log scale) |
| `.a_stream2Den` | second stream's density | the same for the second-heaviest stream; 0 where the cell holds one |
| `.a_stream1Share` | heaviest stream's share | the heaviest stream's share of the cell's mass |

- `.a_cellStreams` is the count found, also past the cap. The other four read the records kept: past K streams
  the K-th record holds the lighter rest, so the 5% count can count that rest as one stream (and at K = 2 the
  second stream's density is the rest's). The 5% floor is the volume fraction the fragments fall under (see the
  accuracy notes above).
- `./lamina streams <root>` makes the maps from an output's `.a_stream_n` and `.a_stream_rec`, for an output written
  before the run made them, or when the run could not (it then warns and keeps the records). It finds the run's cap
  from the files (`--cap K` checks it instead) and its precision from `.a_den` (`--precision` to choose).
- The output plan (`--list-outputs`) lists the records and the maps.

## Device

Standard DTFE makes the Exact grids of a whole periodic box on the CPU, in [one sweep](#standard-dtfe-in-one-sweep). On a
`METAL=1` build its other Exact runs go to the GPU, and so does PS-DTFE's Fast (sampled) deposit;
standard DTFE's Fast average and point evaluation stay on the CPU. PS-DTFE's Exact deposit stays on the CPU unless
asked: its geometry is in double there, while the GPU's float32 clipping can put a few percent of a thin caustic
tetrahedron's share in the neighbouring cell (measured on TNG100-3, 17 Dec 2026). `--gpu` or `LAMINA_GPU=1` asks for
the GPU, `LAMINA_GPU=0` keeps the CPU. In an Exact PS-DTFE run split into partitions, `--gpu-share` sends a share of
the partitions to the GPU and the rest to the free CPU cores at the same time; given without `--gpu` (other than `0`)
it asks for the GPU too, which is what the launcher's Speed does (`auto`, the default with `--gpu`, splits only in
`performance`). The run log names the device and why, and its `SUMMARY` starts with two lines for comparing run times:
`engine`, what made the grids (as in `flat Delaunay, shared faces, CPU`), and `machine`, the processor, its cores and memory.

## Phase-space DTFE's shared faces

A CPU run of PS-DTFE with Exact averages of a periodic box cuts each face between two tetrahedra once, for both, and takes the
rest of the grid from sums along its lines (engine `shared faces`; the tetrahedra come from the program's own Delaunay
tessellation, `flat Delaunay`, the same ones as CGAL's). This holds for the density, the velocity, its face gradient, the
derivatives' stream averages, the stream counts and the caustics. The other ways to run cut every tetrahedron by itself (engine
`cell by cell`), several times slower, with the same grids to single-precision rounding: `--gpu` or a GPU share, `--grid-window`,
the per-tetrahedron gradient, the dispersion, momentum, density-gradient and density-weighted fields, per-stream values,
`--ps-halo-release`, `--ps-caustic-cusps`, the `-double` programs. Where a run needs one of those fields for one figure only, a
run of its own for that field leaves the others fast. Fast averages (`--sampled`) are now the slower choice.

## Standard DTFE in one sweep

For a whole periodic box standard DTFE makes its Exact grids (density, velocity, its gradient, divergence, shear and
vorticity, or a scalar) in one sweep along x instead of partition by partition: small groups of particles are tessellated and
cut into the grid side by side, each face between two tetrahedra once for both, and a plane of the grid is written as soon as
nothing more reaches it. The grids themselves are never in memory: the particles (41 bytes each) and the planes in the making
are. With little free memory it makes the box's slabs one after the other, in smaller groups, for half the memory and some 15% more
time, and if that is not enough on fewer threads. The result equals the partitioned run's to single-precision rounding and does not
depend on the number of threads; groups of another size repeat it at rounding only. A run that needs more takes the partitions
as before: `--partition`, `--gpu`, `--region`, a tessellation cache, the per-tetrahedron gradient, the dispersion, momentum and
density-gradient fields, the `-double` programs, or a grid whose planes do not fit the memory budget even so (the run says so). A
stopped sweep starts again from the beginning; it has no checkpoints.

## Run mode

`--run-mode` sets how hard a run leans on the machine: `performance` takes every core and long GPU buffers,
`balanced` (the default; `performance` inside a SLURM or PBS job) most of the performance cores and short buffers,
so the display never waits on the GPU, and `gentle` half of them. The mode changes no byte of PS-DTFE's
single-precision grids (except through the GPU share) or of standard DTFE's single-precision Exact grids.

## Run times

Measured on 24 December 2026 on an M1 Max with 64 GB, on the CPU, Exact averages, default run mode, each program choosing its
own plan. TNG100-3-Dark has 94 million particles and TNG300-3-Dark 244 million, both at z = 0.

| Program | Snapshot | Result | Wall time | Peak memory |
|---|---|---|---|---|
| `PS-DTFE` | TNG100-3-Dark | 1024³: density, velocity, streams | 5 min 11 s | 20 GB |
| `PS-DTFE` | TNG300-3-Dark | 1024³: density, velocity, streams | 7 min 9 s | 32 GB |
| `DTFE` | TNG300-3-Dark | 1024³: density, divergence | 6 min 32 s | 26 GB |
| `lamina stack` | TNG100-3-Dark | 64 slices of 4096²: density, streams, caustics | 2 min 30 s | 35 GB |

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

**Particles on disk.** A partitioned PS-DTFE run works on a few partitions at a time, but a list of all the particles, 72
bytes each, would stay in memory beside them: 54 GB for the 910³ of TNG100-2, 141 GB for the 1250³ of TNG300-2. When the
run would go over the memory budget with that list, PS-DTFE keeps the particles on disk instead and loads each partition's
share as its turn comes (`--particle-store auto`, the default; the run says so). The grids of a given split are
byte-identical to those of a run with the list in memory; the automatic split itself can differ, because without the list
more memory is left for the partitions, and because it may go beyond 6 an axis, to 12 for the largest sets, where only that
fits. It takes 80 to 95 bytes a particle (165 GB for TNG300-2) in the `--scratch-dir`,
else the output's folder, else `$TMPDIR`: the first with room for all of it beside the run's scratch grids and checkpoint.
It leaves 20 GB free there (`LAMINA_PARTICLE_STORE_KEEP_GB`); with less room it writes the partitions in rounds, each of
which reads the snapshot once more. The files have no name in the folder, so they are gone when the run ends, however it
ends. `--particle-store DIR` always uses the store, in DIR (a local, non-synced volume); `off` never does.
It serves periodic runs of a Gadget HDF5 snapshot on more than one partition; lattice runs, `--interlace`,
scalar fields and `--serve` read the particles into memory as before.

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
additions: the same at any thread count, and at rounding on the CPU and the GPU. PS-DTFE's shared faces add a small block of
tetrahedra at a time before they round, so after a parallel insertion, whose order varies from run to run
(`--parallel-triangulation`, by default from a million particles in one tessellation), they repeat at rounding only. Fast grids, the unaveraged fields and the
`-double` programs follow the thread count at float rounding.

## Values at any points

`--sample-points FILE` evaluates the fields at arbitrary points (`x y z` per line or raw float64 triples, in Mpc)
and writes one record per point (`.pts_den`, ...). `--serve` keeps the tessellation in memory and answers point
requests on stdin; `dtfelib.Estimator` drives it from Python.
