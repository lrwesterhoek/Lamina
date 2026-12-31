# Running the programs

Both programs take an input file, an output root and options:

```bash
./DTFE    <input> <output root> --grid N [--periodic] --field <fields...> [options]
./PS-DTFE <input> <output root> --grid N [--periodic] --field <fields...> [options]
```

The input is Gadget HDF5 by default; `--input-format` selects binary Gadget or text (the binary Gadget format is
also recognised by itself). A snapshot in several files is given with `%i` for the file's number
(`snap_099.%i.hdf5`); one of its files by its own name is refused. Lengths are in kpc unless `--mpc-unit 1`. `-h`
lists the common options, `--full-help` all of them. The log on the screen is short; `--verbose` prints every step.
The log file that the drivers and the app keep beside the grids holds every step, unless `LAMINA_VERBOSE` is set.
The output files are described in [output-files.md](output-files.md).

## Exact and Sampled cell averages

Fields whose names end in `_a` (`density_a`, `velocity_a`, ...) are averages over each grid cell. The others are
[values at the cell centres](#values-at-the-cell-centres). A PS-DTFE run that does not go in one sweep of the box
(`--sampled`, `--partition`, no `--periodic`, the `-double` programs, ...) takes its deposit's values for them
instead, near the averages or these themselves, and its log says so. Both programs compute the cell averages in one
of two modes:

- **Exact** (`--exact`, the default): standard DTFE integrates its linear interpolant exactly over every cell;
  PS-DTFE gives every cell the exact share of each tetrahedron that overlaps it, and in 3D takes the velocity
  derivatives of the mean flow from exact integrals over the cell faces (`--face-gradient`; `--per-tet-gradient`
  takes each tetrahedron's own).
- **Sampled** (`--sampled`): standard DTFE takes a Monte-Carlo average of each cell, and in 3D its velocity derivatives
  stay exact. PS-DTFE deposits at one point per cell: quick, with noisy values per cell, so smooth the grids before
  use; its velocity derivatives are then each stream's own, averaged over the streams.

PS-DTFE drops a tetrahedron squashed flatter than `|det| < 1e-6 edge^3` (a piece of the sheet at a fold). Its mass
then goes to its neighbours (with `--ps-vertex-mass`) or out of the grid (without it). `--ps-flat-tets` keeps it
instead, thickened along its own normal to twice that tolerance, so its whole mass stays where it lies; the `--verbose`
log counts them. A few hundred of a few million tetrahedra are this flat; without `--ps-vertex-mass` they held 0.08% of
the mass on a crossed-waves test box.

`--ps-halo-release D` puts each tetrahedron that is compressed beyond D times the mean density (100 to 1000) whole into
the cell of its centroid (Stuecker et al. 2021). It saves time inside halos and the mass stays exact. It takes no part in
`--sample-points`, and the velocity derivatives are then taken tetrahedron by tetrahedron.

Without `--periodic`, PS-DTFE drops the flat tetrahedra at the edge of the particles: those with a circumradius above
`--ps-alpha-shape` mean particle spacings (3 unless given; 0 keeps them all).

## A fine map of a cluster

In a cluster's core tens of thousands of streams overlap, each made of tetrahedra as wide as the core. On a fine grid
the exact deposit then spends its time on the cells inside them. `--ps-map`
(PS-DTFE, 3D, on the CPU, `density_a` with its `.a_streams` alone) gives the same grids to float rounding from the
tetrahedra's edges, and visits only the cells under those. Its time goes with a tetrahedron's width in cells and with
the layers along z that it reaches, not with the number of cells in it. So make a map along z on a few cells in depth:

```bash
./PS-DTFE snapshot_000.hdf5 map --mpc-unit 1 --periodic --field density_a --ps-map \
    --grid 25000 25000 50 --grid-window 40 48 45 53 144 152
```

On a zoomed cluster with streams up to 11,800 a cell (2.8 million tetrahedra in the window, 1025 x 1025 cells) the
deposit was 6 times faster than `--exact` with 43 cells in depth, and 3 times faster again with 3; no cell differed by
more than 4 parts in a million. The pass's sums take 32 bytes a cell while it runs.

## The annihilation signal

Dark matter that annihilates does so at a rate that goes with the density squared. The square of a cell's mean density
misses the part of it that lies in clumps and folds smaller than the cell. `--ps-annihilation` (PS-DTFE, 3D, a periodic
box, on the CPU) makes that map instead of the fields: the mean of the squared density inside every cell, from the
tetrahedra themselves, after PyPSI (Powell & Abel 2015):

```bash
./PS-DTFE snapshot_000.hdf5 signal --mpc-unit 1 --periodic --ps-lagrangian-input ics.hdf5 \
    --ps-elements quadratic --grid 512 512 512 --ps-annihilation
```

- `.a_annihilation` is <rho^2>/rho_bar^2 and `.a_annihilationSame` the part of it from streams that meet themselves; the
  rest is from streams that cross. Their mean over the box is in the log, beside the density's (1).
- A cell that one stream fills is exact. Where streams overlap, the tetrahedra's common volumes are cut out pair by pair
  when they are few; in a halo, with thousands of pairs a cell, they are sampled at points until the cell's error is
  below `--ps-annihilation-error` (0.03 by default). The points' error has no sign, so the box's sum is better than that.
- At a fold a tetrahedron can be flattened to next to nothing, and its density squared grows without a limit: on a
  128^3 box a single one made a quarter of all that streams give by themselves. Real dark matter is not perfectly cold,
  which limits the density there. So a stream meets itself with at most `--ps-annihilation-cap` mean densities (100,000
  by default, 0 for no limit). The log says how much that leaves out.
- Prefer curved cells, or leave out `--ps-vertex-mass`: unequal densities of neighbouring tetrahedra count as clumps. On
  a 64^3 box the cells below 0.15 of the mean density gave 2.5 times the curved cells' signal with it and 1.6 times
  without. Halo cores depend on the particle number, as everything there does: that box's sum was 3250 with curved cells
  and 5540 with `--ps-vertex-mass`.
- The grid is written a few planes at a time, so its size costs no memory. That 64^3 box took 12 s on 104^3 cells on 4
  cloud cores, and 34 s with curved cells. `--grid-window` works, also across the box's edges.

## Curved cells on the particle lattice

`--ps-elements quadratic` replaces PS-DTFE's Delaunay tessellation with the particles' own starting lattice, for
simulations started from a cubic lattice (N-GenIC-style initial conditions). It cannot run on glass starts: TNG's z =
127 positions (TNG50-3, TNG100-3, TNG300-3 checked) are a glass, so TNG runs keep the Delaunay tessellation or take
[the smooth sheet](#the-smooth-sheet-for-runs-with-few-particles). Every block of 2 x 2 x 2 lattice spacings is one
curved cell through its 27 particles (Hahn & Angulo 2016's tri-quadratic element), cut into straight tetrahedra
(`--ps-subdivide m`, default 2, per spacing and axis) whose exact cell averages fill the grid. The mass stays exact. On
test boxes it is as accurate as linear cells on 2 to 3 times the particles. The rms per-cell density error was 0.36
against 0.50 for the Delaunay run on a strongly multi-stream Zel'dovich box, 0.08 against 0.19 on a smoother one, and
0.019 against 0.147 on crossed sine waves. `--ps-elements lattice-linear` cuts the lattice into straight tetrahedra
instead, as a check of this path against the Delaunay one. `--ps-elements cubic` takes tri-cubic cells of 3 x 3 x 3
spacings through 64 particles (the last one or two of 2 spacings where n is no multiple of 3), which takes about 20%
longer than quadratic cells.

- It needs a periodic box of n^3 particles and `--exact` (or `--point-values`, [below](#values-at-the-cell-centres)).
  It writes `density_a` (with `.a_streams`), `velocity_a`, `gradient_a` and the divergence, shear and vorticity (each
  sub-tetrahedron's own gradient, volume-weighted as the velocity; `--face-gradient` is refused), `dispersion_a`
  (about the mass-weighted mean, as the Delaunay path's) and the `--ps-caustics` fold mask (bit 0 / bit 1: a
  sub-tetrahedron of either orientation in the cell; no `.causticClass` strata, no `--ps-caustic-cusps`). On straight
  lattice cells these equal the Delaunay run's (`--per-tet-gradient`) to float rounding. It does not combine with
  `--partition` (it works in x slabs of its own, so the partition planner does not run), `--sample-points`, `--serve`
  or `--ps-halo-release`.
- No grid is in memory whole. The cells come in the order of their first x layer of the grid, and a layer's sums are kept
  only while cells reach it: then the layer goes into the output files. Where the layers do not fit in half the computer's
  memory, or in what the particles leave of 70% of it (`LAMINA_LATTICE_SLAB_GB`: at most this many GB), the run goes in
  passes over some of them each. The log says how many layers and passes there are, and how much memory the run takes.
- With `--ps-lattice-ids` on a Gadget, Arepo or SWIFT HDF5 snapshot that has no initial positions of its own, the
  particles are read straight onto their lattice sites, 24 bytes a site (36 when its positions are float64), instead
  of into the general particle list (132 bytes a particle at its peak), and the grids are the same.
  `LAMINA_LATTICE_DIRECT=0` goes back to the list.
- Two neighbouring tetrahedra share a face, and the density, the stream count, the velocity and its gradient (with the
  divergence, shear and vorticity) come from the faces, each cut into the grid once for both. That is 3.8
  times faster than cutting tetrahedron by tetrahedron, with the same grids: a
  millionth apart at most in single precision, 1e-9 in double. `--ps-caustics` and `dispersion_a` are worked out beside
  the faces, tetrahedron by tetrahedron but without cutting them, and are 3 times faster too (the caustic mask is the same
  byte for byte). A run with `--ps-cell-streams` or `--ps-fold-levels`,
  or with particles whose velocity is not a finite number (the log says so), cuts tetrahedron by tetrahedron.
- `dispersion_a` of lattice cells (curved or straight) is right to rounding however thin a tetrahedron is, as at a fold or
  in a collapsed halo: its mass and velocities are divided among the cells along its edges, without its volume or its
  velocity gradient. (One pressed into a line or a point, or smaller than about a thousandth of a cell, is first made up
  to 1e-4 of its length or of a cell larger, as for the density.)
- `--grid-window` works as on the Delaunay path (wrapping across the box edge): only the elements that reach the
  window are cut, and the window holds the full run's cells. With no tessellation to build or load this is fast: nearly
  all of the time goes to reading the snapshot and placing the particles. The shared faces bring nothing to a zoom whose
  cells are many times finer than the particles' spacing.
- With `--tessellation-cache DIR` the run keeps the placed lattice there (`lattice_<key>.bin`: each site's position
  and velocity in float, 24 bytes a particle; 36 bytes, with the displacement in double, when the snapshot's positions
  are float64 or the particles did not come straight from it), keyed by the snapshot (its size and time), the
  initial-conditions file, the units, the box and the site options. The next lattice run with the same inputs reads
  that file instead of the snapshot and only cuts: the same cells. It is skipped when the folder's disk would keep
  less than 16 GB free (`LAMINA_LATTICE_CACHE_MIN_GB`); `LAMINA_LATTICE_CACHE=0` turns it off. A changed snapshot gets
  a new file; delete old ones by hand. Explore's exact zoom on a curved-cell run (the run's `.gui.json`, or the
  program call in its `.runlog`, names its cells and site options, `--ps-lattice-tiles` included) cuts the same cells
  this way, with no partitions or face gradient. It passes its cache folder, so the first zoom of a snapshot reads it
  and keeps the lattice, and later ones read only the kept lattice. With sites from the IDs it reads no
  initial-conditions file.
- The lattice site of each particle comes from its initial position (it must lie within 0.45 spacings of a site)
  or, with `--ps-lattice-ids`, from its ParticleID (ID - min ID = (i n + j) n + k, as N-GenIC numbers lattice starts). The
  ID route needs no initial-conditions file, and it keeps the displacement already present at the start redshift.
  N-GenIC and 2LPTic number a lattice built by tiling a small grid "glass" tile by tile instead; give the tiles per
  axis (their `GlassTileFac`) with `--ps-lattice-tiles T`. CAMELS' N-body runs need `--ps-lattice-tiles 8` (a 64^3
  grid tiled to 512^3, read from their initial-conditions files). `--ps-lattice-tiles auto` finds the tiling itself:
  it tries each divisor of n on about 100,000 particles and keeps the one whose sites lie closest to the initial
  positions (the `--verbose` log names it), so it needs those positions (`--ps-lagrangian-input` or the snapshot's own).
- `./lamina dmo` makes such a run for a TNG box: see [tng.md](tng.md#a-dmo-run-for-curved-cells).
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
- What was tried and left out, with the numbers: refining only where the cell bends (adaptive subdivision) was no faster
  for the same error, because the per-cell error is the same share of the density from voids to halos, and mixed
  sub-cube sizes leave cracks that count as extra streams.
- `--ps-cell-streams K` writes each cell's streams: `<root>.a_stream_n` (uint32 per cell: how many streams) and
  `<root>.a_stream_rec` (per stream, cell by cell, heaviest first: float32 rho_s/rho_bar, the fraction of the cell it
  covers, and its mass-weighted vx vy vz). Past K streams the K-th record holds the rest. A stream is the pieces of
  the sheet in the cell that join across neighbouring sub-cubes with the same orientation, so a fold narrower than a
  sub-cube is not split. The streams' densities and volume fractions add up to `.a_den` and `.a_streams`. The pieces are
  kept until their x layers are done (50 bytes each, about a hundred a cell where 2^3 sub-cubes fit into a cell): with
  more of them than the memory planned holds, as haloes can make, the run goes over fewer layers at a time.
- The sums are doubles added by the threads in any order, so a rerun can differ in the last bits. The Delaunay path
  is order-free.
- The run logs its progress every minute (share of the elements done, time left) and puts it in the progress
  sidecar as phase `lattice`.

## The smooth sheet, for runs with few particles

`--ps-elements smooth` joins the particles by smooth curves instead of straight tetrahedra. Where a run has few
particles, as TNG's `-3` runs have in voids, the tetrahedra themselves show in the fields: flat facets of one density
each, with jumps between them. The smooth sheet takes the displacement and the velocity as the most probable smooth
fields through all the particles (kriging, for a field with the spectrum of a cosmological displacement), so it goes
through the particles and bends between them. Inside a halo, where neighbours go their own ways, it misses them by about 5
to 15% of the scatter of their displacements and 20 to 30% of that of their velocities. No smoothing is applied to the
grid, and folds stay sharp. It takes any start that fills the box evenly, a glass too.

```bash
./PS-DTFE combined_099.hdf5 ps_smooth --periodic --mpc-unit 1000 --ps-elements smooth \
    --ps-lagrangian-input combined_ics.hdf5 --field density_a velocity_a --grid 1024
```

It was tested on a simulation of 128^3 particles, spaced as in TNG100-3, against one of the same waves with 256^3 (288^3
cells). The density of a void cell was off by 30% in the median instead of 41%, walls and dense cells improved by as
much, and the divergence in voids was off by 2.1 instead of 2.5 km/s/Mpc. It adds no information: a feature smaller than
about two particle spacings is a smooth guess. Four things come out worse than with the Delaunay tetrahedra: the volume
of void cells that a fold touches (too small), the lowest single cells of a void, cells above 100 times the mean density,
and velocities next to a fold.

TNG100-3 at z = 0 on 1024^3 cells, against TNG100-2: the density of a void cell was off by 27% in the median instead of
34%. The velocities in voids were as good in the median, but their rms error was 6.6 km/s instead of 3.1, all of it from the
1.2% of void cells that a fold of the sheet reaches. The density alone took 35 minutes on a Mac with an M1 Max (6 threads),
5 of them for the sheet, and 27 GB.

- It needs a periodic cubic box, one kind of particles of equal mass, their velocities, HDF5 and the starting positions
  (`--ps-lagrangian-input`, or the snapshot's own `InitialCoordinates`). It writes the fields of the curved cells above and
  refuses what they refuse. The mass stays exact.
- The starting positions are those before anything moved. Initial conditions hold the particles after their first
  displacement (TNG at z = 127), so it is taken out again with their own velocities, in linear theory; without that
  the voids of TNG at z = 0 would come out 6 to 8% too full. The log says how much was taken out, and a run stops when
  the velocities do not fit the density that the positions show (another unit, say). `--ps-starts-as-given` leaves the
  positions as they are, and `InitialCoordinates` in a snapshot are always taken so. With both at hand, the smooth
  sheet reads the `--ps-lagrangian-input` file.
- The sheet is read off on a lattice of `--ps-smooth-sites` sites a particle spacing (2; 1 to 4) and cut like the curved
  cells (`--ps-subdivide`, 2). Memory goes as the cube of the sites: 24 bytes a site beside the solver's own, 18 GB for
  TNG100-3 at 2. `--ps-smooth-sites 1.5` takes 0.42 of that and half the time, and `--ps-subdivide 1` cuts the time
  of the deposit to a quarter; each keeps most of the gain. More than 2 of either brought nothing on a
  whole box. On a grid far finer than the particles, as in a zoom, the straight pieces would show as faint ribs, so
  without `--ps-subdivide` the sheet is cut finer there by itself, up to 16.
- A box of more than 256 particles a side is solved in blocks that overlap by 8 spacings.
- `--ps-caustics` makes the deposit 1.2 to 1.6 times as long and `dispersion_a` 1.8 times; `--ps-cell-streams` and
  `--ps-fold-levels` several times, as with the curved cells.
- `--tessellation-cache` keeps the sheet, and Explore's exact zoom cuts it again in the region, as it does curved cells.
- `scripts/run_ps_dtfe.sh` makes it with `PS_ELEMENTS=smooth` (see [the knobs](tng.md#knobs)).

## Per-stream values on the Delaunay path

`--ps-cell-streams K` also runs on the Delaunay tessellation, so it works on glass starts such as TNG's. It writes
the same two files as on the lattice (`<root>.a_stream_n`, `<root>.a_stream_rec`; see above). Each tetrahedron's
piece of a cell is one record. At the end, a cell's pieces join into one stream where their tetrahedra share a face
and have the same orientation (folded or not): a stream is a fold-free patch of the sheet that stays connected
inside the cell. The face labels come from the particle IDs (a reader without IDs gets the particles numbered).
`LAMINA_CELL_STREAMS_JOIN=cubes` joins by Lagrangian position instead: pieces whose tetrahedra have their centres in
neighbouring cubes (`LAMINA_CELL_STREAMS_LAG` mean particle spacings, default 0.5; `LAMINA_CELL_STREAMS_ADJ`: 1
across faces, 2 also across edges (the default), 3 also across corners).

- It needs `--exact`, `density_a` and `velocity_a`. It combines with `--grid-window` and `--partition`, but not with
  `--serve`, `--sample-points` or `--interlace`.
- A run in [one sweep of the box](#phase-space-dtfe-in-one-sweep), the default where it fits the memory, joins the pieces of
  a few planes at a time, as the planes go out. The tetrahedra that reach planes still to come wait in memory (about 300
  bytes a particle of those partitions, in the run's memory plan), and nothing goes to the disk on the way. The time grows with
  the pieces (tetrahedra x cells each reaches).
- A run in partitions (`--partition`, `LAMINA_CELL_STREAMS_JOIN=cubes`, a box that is not periodic, no room for the sweep)
  finds the same streams, but keeps every piece to the end, so use it with a modest grid
  or a `--grid-window`. The records (40 B each) are kept per x slab of the output grid. Past
  `LAMINA_CELL_STREAMS_GB` (default a quarter of RAM) they spill to `<root>.streams-spill.<i>.slab<k>` files in
  `--scratch-dir` (else beside the output), which the run removes at the end, and the end reads them back in groups
  of cells that fit that budget. A run takes 2 to 3 times as long with them. On a 128^3-particle test box at grid 256
  it held 343 million records, and on the middle 1/27 of TNG50-3 at grid 512 (172^3 cells) 1 billion.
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
| `.a_cellStreams` | streams (pieces) | the streams found in the cell (fragments included) |
| `.a_cellStreamsMajor` | streams covering ≥5% of the cell | the streams that cover at least 5% of the cell's volume |
| `.a_stream1Den` | heaviest stream's density ρ₁/ρ̄ | the heaviest stream's mass over the volume it covers, / ρ̄ (log scale) |
| `.a_stream2Den` | second stream's density ρ₂/ρ̄ | the same for the second-heaviest stream; 0 where the cell holds one |
| `.a_stream1Share` | heaviest stream's share of the cell's mass | the heaviest stream's share of the cell's mass |

- `.a_cellStreams` is the count found, also past the cap. The other four read the records kept: past K streams
  the K-th record holds the lighter rest, so the 5% count can count that rest as one stream (and at K = 2 the
  second stream's density is the rest's). The 5% floor is the volume fraction the fragments fall under (see the
  accuracy notes above).
- `./lamina streams <root>` makes the maps from an output's `.a_stream_n` and `.a_stream_rec`, for an output written
  before the run made them, or when the run could not (it then warns and keeps the records). It finds the run's cap
  from the files (`--cap K` checks it instead) and its precision from `.a_den` (`--precision` to choose).
- The output plan (`--list-outputs`) lists the records and the maps.

## The multi-stream volume

`./lamina multistream <output>` says how much of the box holds three streams of dark matter or more. It counts the streams at
points, so there is no cell size in the answer: more points (`--grid`, 512 along each axis by default) only make it less noisy.

```bash
./lamina multistream grids/ps_output                                     # every particle; of a glass (TNG) those 3 spacings apart
./lamina multistream grids/ps_output --spacing 1.45 -o tng300.h5 --voids   # particles that started 1.45 Mpc apart
python3 python/plot/plot_multistream.py --table tng300.h5 tng100.h5      # tables drawn; --output measures first
```

- **Boxes with different particle numbers**: more particles show smaller folds, so the share grows with them and never settles.
  `--spacing` takes the same detail in every box: the matter's sheet through the particles that started nearest to the sites of
  a lattice of that spacing. Give all boxes one spacing, at least twice the distance between the particles in each and three
  times where the start is a glass (the TNG boxes). One set of waves in a 42 Mpc/h box at z = 0 gave 9.3%, 11.8% and 14.2%
  with 64^3, 128^3 and 256^3 particles, and 7.5% with each of them at twice the spacing of the first (at its own spacing
  9.3%, 9.9% and 10.0%: the coarser force of a run with fewer particles still shows there). At high redshift take three times
  for a lattice too: at z = 2 the first box gave 6 to 7% less than the others at twice its spacing, and within 3% at three times.
  At 1.45 Mpc the dark matter runs of TNG50-3, TNG100-2, TNG100-3, TNG300-2 and TNG300-3 all give 8.0 to 8.2% at z = 0.
- **Two runs of one matter**: few particles hold its smallest folds back, and tree gravity more than the particle mesh
  of `--code pm`. With one set of waves (a 21 Mpc/h box, particles 0.33 Mpc/h apart, counted at three times that) and
  256^3 particles with `--code pm` as the measure, 64^3 with `--code pm` had 97 to 98% of the share at z = 2 and 1, the
  tree 78 to 84% from a lattice and 81 to 87% from a glass, and 91 to 93% with eight times the particles. So TNG300-3
  has less than a `--code pm` run of the same box and seed from an equally strong start: 5% less at z = 0, 10% at z = 1,
  17% at z = 2 (at 1.45 Mpc; TNG300-2 has 2% more than TNG300-3 at z = 0). Compare runs of one solver and one number of
  particles. What such a pair says does not hang on the solver: in a 42 Mpc/h box the share without dark energy was 4.8
  to 5.2% larger with the tree and 4.5 to 4.8% with `--code pm`, that at a = 1.5, 3 and 5 larger than today's by 18, 25
  and 24% and by 17, 24 and 23%.
- **A glass or a lattice**: a glass's particles lie off the sites, which folds the sheet a little sooner. With the same matter and
  sites 1 to 2 Mpc apart it gave 4 to 6% more of the share than a lattice at twice its spacing and 1 to 4% at three times (z = 0);
  7 to 16% and 1 to 9% at z = 2; more with sites further apart. The program warns below three times. It knows a lattice by its
  particles' IDs, which run row by row or tile by tile (2LPTic, N-GenIC); in any other order it takes one for a glass.
- The sheet has six straight tetrahedra to a cube of the lattice. PS-DTFE's cells lie otherwise between the particles: Delaunay
  cells give 4% less of the share and curved cells 5% more (128^3 particles, z = 0). The count uses the output's snapshot and
  initial positions (`--snapshot`, `--ics` for others), not its grids; only the voids come from those.
- **Its errors**: from the points, by the scatter of eight interleaved sets of them, and from the size of the box, by the scatter
  of its 8 x 8 x 8 parts. The second is good to about a factor of two: 34 boxes of 42 Mpc/h scattered by 0.21% where it says
  0.39% (whole boxes have one mean density, their parts do not), 24 boxes of 21 Mpc/h with 32^3 particles by 0.65% where it
  says 0.49%. For two runs from the same initial conditions compare the parts one by one (`block_fraction` in the table): most
  of that scatter is common to both.
- *Folded at the start already*: a glass with too fine a spacing, where two particles have changed places on the lattice.
- The table (`-o`) has the shares with 3, 5, ... 15 streams or more, the errors, a slice, and with `--voids` the share inside each
  void and against the distance from their centres. That curve stacks the voids of which three radii fit in half the box, so a
  smaller box shows smaller voids: compare it between boxes of one size.
- It reads the snapshot in parts and keeps the chosen particles: about 30 bytes for each of these, a fifth of a byte for each
  other one and 4 a point (8 with `--voids`). 256^3 particles at twice their spacing take 7 s on 4 cloud cores.

## Void, wall, filament or halo from the folds

`./lamina fold-class <output>` sorts the matter by how it has folded, after ORIGAMI (Falck, Neyrinck & Szalay 2012):
along how many of three perpendicular axes has a particle crossed another one since the start? None: a void; one: a
wall; two: a filament; three: a halo. It has no smoothing length and no density threshold.

```bash
./lamina fold-class grids/ps_output -o fold_class.h5 --voids
python3 python/plot/plot_fold_class.py --output grids/ps_output --voids     # the same, drawn
```

- It writes `<output>.a_foldClass` (0 to 3, each cell that of the particle nearest to a point in it), which Explore shows
  as *fold class*, and prints each class's share of the mass and the volume. The table (`-o`) has these, a slice, and with
  `--voids` the classes inside the voids and against the distance from their centres. `--particles` keeps each particle's.
- It reads the snapshot and the initial positions the output was made from (`--snapshot`, `--ics` for others): n^3
  particles with consecutive IDs. Every particle is tested along four sets of axes, against all others up to a quarter of
  the box away on the line, and takes the set with the most crossings.
- The TNG boxes start from a glass, not a lattice. There each site of a lattice moves as the particle that started nearest
  to it. On a test box made irregular in this way each share of the mass moved by less than 3% of the box's.
- On a 64^3 box 95% of the particles in friends-of-friends groups of 100 or more came out as halo and 0.02% as void. Fewer
  particles resolve fewer folds: the halo share was 0.52 with 128^3 particles and 0.41 with every eighth of them, so
  compare boxes of one resolution only.
- 256^3 particles take 2 s on 4 cloud cores. It needs about 50 bytes of memory a particle and 4 a grid cell (8 with
  `--voids`).

## Node, filament, wall or void from the density (NEXUS+)

`./lamina nexus <output>` sorts every cell of the box into the cosmic web by the shape of the density around it, after
NEXUS+ (Cautun, van de Weygaert & Jones 2013). It looks with several smoothing lengths at once, so that thin and thick
filaments are both found, and it finds its thresholds from the box itself. It needs only a density grid of a whole periodic
box, from either program.

```bash
./lamina nexus grids/ps_output -o nexus.h5
python3 python/plot/plot_nexus.py --output grids/ps_output          # its figures; --grid keeps the map too
```

In the app: *Cosmic web (NEXUS+)* in the Plots tab.

- It writes `<output>.a_nexusClass` (0 void, 1 wall, 2 filament, 3 node), which Explore shows as *NEXUS+ class*, and prints
  what each environment holds: its share of the volume and of the mass, its density, and how much of it is multi-stream
  (cells with a mean count of 2 or more). The table (`-o`) has these too, with a slice and the curves behind the thresholds.
- **Smoothing** (`--scales`): 0.5 to 4 Mpc/h in steps of √2, without those below a cell. For the filaments and walls the
  logarithm of the density is smoothed, for the nodes the density itself. The second derivatives of the smoothed field give a
  signature of each shape, and a cell keeps its largest over all lengths.
- **Thresholds** (`--thresholds` to give them): a node's is the one at which half of the objects of 5·10¹³ M☉/h or more
  are as dense as a halo that has just formed (`--delta`). A filament's and then a wall's is the signature at which the mass
  they take changes most. That peak is broad: the program prints the range within 1% of its height.
- **Least sizes**: `--min-node` in M☉/h, `--min-filament` and `--min-wall` in (Mpc/h)³ (10 each).
- **Halos** (`--halos`): how many of each mass are in each environment, by the cell their centre is in, for halos of 100
  particles or more. They come from the group catalogue. Where there is none they are friends-of-friends groups of the
  snapshot, each at the densest cell one of its particles is in.
- `lamina fold-class` asks another question: whether the matter itself has folded, particle by particle.

Time and memory on 4 cores: 512³ cells 14 s and 3.6 GB, 1024³ two minutes and 12 GB (16 GB where there is room to keep the
density in memory); on an M1 Max 1024³ takes 35 to 50 s. Friends-of-friends groups are found after the map, when most of that
is free again: up to 52 bytes a particle and 1 a cell, 14 GB for TNG300-3. A box too large for the memory (`--memory-gb`) is
averaged in blocks of 2³, 4³ or 8³ cells (`--coarsen`).

On one 256³ grid and with the same thresholds, 99.8% of the cells get the class that the Julia codes NeoNEXUS and MMFNexus
give them. Each with its own thresholds that is 98.3 and 95.9%, and those two agree in 95.7%. The shares today, for a DTFE
density of 512³ particles and cells in a 200 Mpc/h box, beside those of the papers (Cautun et al. 2013, 2014; other
simulations and cosmologies):

| | node | filament | wall | void |
|---|---|---|---|---|
| mass: Lamina | 8.8% | 54.7% | 21.5% | 15.0% |
| 2013 / 2014 | 8.0 / 11% | 51.3 / 50% | 24.0 / 24% | 16.7 / 15% |
| volume: Lamina | 0.03% | 6.9% | 21.1% | 72.0% |
| 2013 / 2014 | 0.03 / <0.1% | 4.4 / 6% | 16.8 / 18% | 78.8 / 77% |

The volume of the filaments hangs on the settings more than their mass does. Compare it only between maps with the same
`--scales`:

- The widest length sets how thick the thickest filaments come out. With lengths up to 2, 2.8, 4 and 8 Mpc/h the filaments of
  that box hold 4.0, 5.3, 6.9 and 10.6% of the volume, and 49, 52, 55 and 60% of the mass.
- The peak behind each threshold is broad: within 1% of its height the filaments' volume runs from 6 to 10%. With thresholds of
  0.22 and 0.33, where the curves are still at 98 and 95% of their peaks, the volumes are those of the 2013 paper.
- A sharper density moves that peak. For the same box PS-DTFE's density gives 8.1% and cells half as wide 8.9%, at thresholds of
  0.120 and 0.102 instead of 0.151; at 0.151 they give 6.2 and 5.5%. To compare two maps, give both the same `--thresholds`.
- The size of the box does not matter: six boxes of 35 Mpc/h give 7.0% with a scatter of 0.5%. The cosmology of the 2013 paper
  adds 0.5%.

## The engine

The programs run on the CPU. A run's `SUMMARY` has two lines for comparing run times: `engine`, what made the grids (as in
`flat Delaunay, shared faces, CPU`), and `machine`, the processor, its cores and memory. With `--verbose 2` or more a line
`partitions` says which way the run went (`the whole box in one sweep`, or `4 x 4 x 4, 3 at a time`); the short log has it
at the top.

## Phase-space DTFE's shared faces

A run of PS-DTFE with Exact averages of a periodic box cuts each face between two tetrahedra once, for both, and takes
the rest of the grid from sums along its lines (engine `shared faces`; the tetrahedra come from the program's own
Delaunay tessellation, `flat Delaunay`, the same ones as CGAL's). This holds for every Exact field: the density, the
velocity, its face gradient, the derivatives' stream averages, the momentum, the density gradient, the density-weighted
velocity and its derivatives, the dispersion, the scalars and their gradients, the stream counts and the caustics. With
128^3 particles of a 42 Mpc box at z = 0 on a 256^3 grid, a run of density and velocity takes twice as long with the
velocity gradient, the momentum or the density-weighted velocity, three times with the density gradient and three and a
half with the dispersion.

The other ways to run cut every tetrahedron by itself (engine `cell by cell`), three to eight times slower, with the
same grids to single-precision rounding: the gradients of a `--grid-window` that goes in partitions,
`--per-tet-gradient` with any gradient field, a scalar field in partitions, `--ps-cell-streams` in partitions, `--ps-halo-release`,
`--ps-caustic-cusps`, `--ps-diagnostics`, `--ps-map` (a way of its own), a box that is not periodic and the `-double`
programs. In partitions a `--tessellation-cache` without `--flat-mesh` and a field without `_a` keep CGAL's tessellation
and still cut each face once; a partition with a velocity that is not a number goes that way too. One whose sums are too
small for fixed point (velocities of next to nothing) goes by CGAL and cell by cell, and the log says so. Sampled
averages (`--sampled`) are the slower choice.

The dispersion is a small difference of large sums. The shared faces take the velocities relative to the mean of the tetrahedra
nearby, and either way each cell's second moments are taken about its own mean velocity in double precision before the grids are
rounded: a flow of 1000 km/s keeps a dispersion of 1 km/s to better than a thousandth. The tensor is positive semi-definite to
rounding. The tetrahedra cut by themselves take their pieces' mean velocities in single precision: up to 0.2 (km/s)^2 of noise in
the same flow, and more in the cells of a halo core with tetrahedra far smaller than a cell. One sweep of the box adds up in steps of
2^-52 of the mean cell's mass times the square of the fastest velocity: in the voids of a 42 Mpc box, 0.1 to 2 km/s in a cell, the
dispersion is right to 1e-5 of itself, also on 4096³ cells, where a run in partitions has it off by a tenth and more in a quarter of them.

## Standard DTFE in one sweep

For a periodic box, or a part of it (`--region`, `--region-mpc`), standard DTFE makes its Exact grids (density, velocity, momentum, the scalars, the gradients of
the density, the velocity and the scalars, and the divergence, shear and vorticity) and the values at the cell centres
(the fields without `_a`) in one sweep along x instead of partition by partition: small groups of particles are
tessellated and cut into the grid side by side, each face between two tetrahedra once for both, and a plane of the grid
is written as soon as nothing more reaches it. The grids themselves are never in memory: the particles (41 bytes each)
and the planes in the making are, and where the list of particles is too long for the memory it stays on disk
([particles on disk](#memory-and-long-runs)). With little free memory it makes the box's slabs one after the other, at
some 15% more time, and if that is not enough on fewer threads. The result equals the partitioned run's to
single-precision rounding, and its bytes depend neither on the number of threads nor on the memory: the groups are of
about 50,000 particles in every run (of a part of the box with many cells to a particle fewer). Only where not even one
thread has the memory for the densest of them are they smaller, which changes the last digits; the run log says so. The
momentum (the density times the velocity, both linear inside a tetrahedron), and every three components of scalars
beside a velocity, go over the faces once more. `--poisson` and `--particle-fraction` draw their particles first. A part
of the box is made of the particles in it and around it, as far out as the tetrahedra that meet it can reach (the log
says how far; no `--padding` is needed), and its cells are those of the whole box's run. Of a part smaller than about
half the box the positions of all particles are read once, to count them; the velocities and the masses are read only of
the stretches of the snapshot that hold particles near it, and only these particles are kept. What takes the partitions:
`--partition`, a tessellation cache, the per-tetrahedron gradient, sampled averages, a box that is not periodic, the
`-double` programs, or a grid whose planes do not fit the memory budget even so while partitions need less. The
`--verbose 2` log says why, and names a particle that no sweep can take (without a mass, with a value that is not a
number, more than a box length outside the box). A stopped sweep starts again from the beginning; it has no checkpoints.

## NGP, CIC, TSC and PCS

`--ngp`, `--cic`, `--tsc` and `--pcs` (both programs) share each particle's mass out to 1, 2, 3 or 4 cells along each axis,
without a tessellation: of the whole box or of a part of it (`--region`), periodic or not, with `--interlace` too. They make
the density, the velocity (the momentum in a cell over its mass) and the scalar, which is the mean over the mass too; with
`--scalars-extensive` it is an amount that the particles hold, and the grid has the sum per Mpc³. The memory is that of the
particles, of the grids and of some planes to a thread (fewer planes, then fewer threads, where the memory budget is small); the
bytes depend on neither. All particles are in memory at once: `--particle-store` is not used, and PS-DTFE refuses `--partition` and
`--resume`.

## Phase-space DTFE in one sweep

PS-DTFE has such a sweep for the density, the velocity and its gradient, divergence, shear and vorticity (with the
stream counts, the averages of the streams' own gradients, the mass flux and `--ps-caustics`), the dispersion, the
momentum, the gradient of the density, up to three scalars and their gradients, the density-weighted velocity and
its derivatives, and [each cell's streams](#per-stream-values-on-the-delaunay-path), with its own tessellation and shared faces. A run of a periodic box takes it by itself wherever it fits
the memory budget, whatever the number of cells a particle: a partitioned run keeps whole grids in memory, and more for
every partition at work, while the sweep holds the planes in the making and the tetrahedra that wait for theirs. Where
all planes together take no more than that, or less than a quarter of the budget, it holds them all until the end, which
saves cutting the tetrahedra at the ends of the box twice. The grids equal the partitioned run's to single-precision
rounding, and do not depend on the number of threads.

The run plans its memory before it starts, with `--auto-tune-plan` from the snapshot's header alone. With less of it, the
sweep holds fewer planes (the last digits can change) and tessellates some partitions at the ends of the box twice (they do
not). Where the list of particles leaves too little room, they stay [on disk](#memory-and-long-runs) and each partition's
share is read when the sweep reaches it; without the room for them beside the growing output files they are read into memory
after all, with a warning. A run that does not fit goes in partitions, as does one with `--partition`, `--max-concurrent`,
`--ps-flat-tets` or whatever leaves the shared faces: the log says why. A
`--grid-window` is swept as the whole box is. The points of `--sample-points` and the
[compact copies](#memory-and-long-runs) of `--tessellation-cache` come from the tessellations of the sweep, before they are cut
into the grid; points under a `--grid-window` take the partitions outside it too. `--scratch-dir` holds the grids of a
sweep that cannot write its planes straight into the output files (another `--output-format` than 101); every other
sweep has no large grids to put there. A sweep has no checkpoints: a stopped one starts again from the beginning, and
`--resume` continues partitioned runs only. `LAMINA_PS_SWEEP=0` turns it off, `1` takes it whatever memory it needs.

The initial positions may lie in the periodic box as they like, evenly or not:

- A partition looks for the particles that its tetrahedra need as far as the gaps between the initial positions ask for, up to
  the whole box. A tetrahedron as long as half the box, whose particles have moved that far apart, lies where its particles are.
  `--sample-points` and the server of points still take it at its shortest across the box's faces, and may miss points where the
  initial positions lie a whole period or more outside the box: use `--point-values` for such a box.
- In a zoom simulation a partition with far more particles than the others is cut on, until each has a million or two.
- Particles with one and the same initial position are one vertex, with their mass together and their mean position and velocity,
  each weighted by its mass; the log says how many there are.
- A cell that would hold more than 6e7 times the mean density or so many streams has the sweep begin again with coarser sums: in
  steps of 2^-25 of the mean on 4096³ cells, in place of 2^-36.
- A sweep cannot use a particle without mass, or with a velocity, a position or a scalar that is not a finite number: the log
  names its ID, and the run goes in partitions (`--point-values`, a stack and the annihilation signal end there). Particles whose
  initial positions all have the same x, y or z are refused.

## Run mode

`--run-mode` sets how hard a run leans on the computer: `performance` takes every core, `balanced`
(the default; `performance` inside a SLURM or PBS job) most of the performance cores, and `gentle` half of them. The mode
changes no byte of PS-DTFE's single-precision grids or of standard DTFE's single-precision Exact grids.

## Run times

The app shows the expected time of a run before it starts, from the last three similar runs on this computer: the same
engine, made the same way. Their times come from the run logs and from `run-times.jsonl` in Lamina's cache folder. A size
that never ran gets a time scaled from the nearest run, marked *rough*. [Measured runs](tng.md#measured-runs) has a few
examples.

## Memory and long runs

**The automatic split.** Without `--partition` and `--max-concurrent` the program chooses both from the particle
count, the grid, the fields and the computer, and prints its choice and the predicted peak;
options you give always win, and `--partition 1 1 1` keeps one tessellation. The budget is 60% of the RAM
(`LAMINA_MEM_FRACTION`), never more than the other programs leave free less 4 GB (`LAMINA_MEM_BUDGET_GB` sets it
outright). `--auto-tune-report` prints the plan and exits; `--auto-tune-plan` does so from the header, without reading the
particles. The peak memory at the end of a run stands beside the planned one.

**The files a run writes.** `--list-outputs` prints them without reading the input: one
`OUTPUT-PLAN <bytes> <suffix> <values per cell> <cells> sure|maybe` line a file, then the total. `maybe` marks a file
the run may leave out (the caustic strata) or whose size is an upper bound (a text format, a `--grid-window` whose box
the input gives, the per-stream point records). The drivers check the free space with it.

**Freed memory on macOS.** Both programs start with the allocator's cache of freed blocks off (`MallocLargeCache=0`, as
does `lamina nexus`) and hand each partition's tessellation memory back after the partition, so their peak is the memory
they use.

**Out of core.** `--scratch-dir DIR` backs every allocation of 1 GB or more, in practice the full-size grids, with
memory-mapped files on a local disk, so a grid larger than the RAM runs with bit-identical results. DIR must be on a
local, non-synced volume.

**Particles on disk.** A PS-DTFE run, in partitions or in one sweep (`--point-values` and the slices of a stack too), works on a few partitions at a time, but a list of all
the particles, 72 bytes each, would stay in memory beside them. When the
run would go over the memory budget with that list, PS-DTFE keeps the particles on disk instead and loads each partition's
share as its turn comes (`--particle-store auto`, the default; the run says so). The grids of a given split are
byte-identical to those of a run with the list in memory; the automatic split itself can differ, because without the list
more memory is left for the partitions, and because it may go beyond 6 an axis, to 12 for the largest sets, where only that
fits. It takes 70 to 95 bytes a particle (the initial positions of `--ps-lagrangian-input` stay in memory until each
partition's particles are written, or go to disk too where the budget has no room for them beside the grids) in the `--scratch-dir`,
else the output's folder, else `$TMPDIR`: the first with room for all of it beside the run's scratch grids and checkpoint.
It leaves 20 GB free there (`LAMINA_PARTICLE_STORE_KEEP_GB`); with less room it writes the partitions in rounds, each of
which reads the snapshot once more. The files have no name in the folder, so they are gone when the run ends, however it
ends. `--particle-store DIR` always uses the store, in DIR (a local, non-synced volume); `off` never does.
A sweep of more than 4.29e9 particles always works from the store, and goes in partitions where the store cannot serve it.
It serves periodic runs of a Gadget HDF5 snapshot on more than one partition; lattice runs, `--interlace`,
scalar fields and `--serve` read the particles into memory.

Standard DTFE's sweep does the same, with the same option: it writes the particles by layers of the box, 12 bytes each
for the density alone and 24 with the velocity (4 more where their masses differ), and reads the layers that its tasks
have come to. The snapshot is read once, and the grids are byte-identical to those of a run with the list in memory.
Runs with a scalar, `--interlace`, `--poisson` or `--particle-fraction` have the list in memory. `auto` takes the disk
when the list would pass the memory budget, or leave so little of it that the sweep had to go slower. 1250^3 particles
on 1024^3 cells then need some 10 GB of memory for the density and the velocity and 16 GB with the velocity's gradients,
beside 47 GB of disk; a box with much of its mass in one place needs more. Without the room on disk `auto` says so and
reads the particles into memory; a folder that `--particle-store` names ends the run instead.

**Tessellation cache.** `--tessellation-cache DIR` writes the tessellation and its vertex densities once; later runs
on the same inputs load them, whatever their grid, fields or sample points. Any change that would alter them is a
miss and a rebuild, never a wrong result. A PS-DTFE `--grid-window` run (a zoom, a stack's runs) loads only the
cells within reach of its window from a cached partition that has an occupancy map, with byte-identical grids;
`LAMINA_WINDOW_LOAD=0` loads every cell.

**Compact copies.** The sweep of a periodic PS-DTFE box and its server of points keep each partition in the cache as a compact
copy instead (`<cache file>.flat`: the tetrahedra it owns, their vertices and a cell index as plain arrays, 280 to 550 bytes a
particle, more in large partitions and in boxes of a few thousand particles). A grid run writes them as it goes, from the
tessellation it makes anyway, and saves no tessellation file; its grids are those of a run that keeps nothing to rounding,
because the box is cut into other partitions: those whose copies the folder has already, else cubes of some 84 particles a side.
A folder that has CGAL's tessellation of the snapshot, whole or in all its partitions, keeps that: a server loads it, and a sweep
writes nothing. A copy that finds no room beside the run's own files is left out, and the run says so. `--flat-mesh` asks for the
copies in any other run of exact averages in partitions, and beside CGAL's partitions.
`./lamina run ps` passes that option for Explore (`KEEP_TESSELLATION`), but not with a `SCALAR_DATASET`: a file with
particle values serves only programs that ask for the same values, and Explore's server asks for none. The server maps
the files, so no partition is reloaded between requests and `--serve-resident` has nothing to count; a partition without one it
makes from its cached tessellation (`--flat-mesh`), or tessellates itself. The answers are bit-identical to those from the cached
tessellations, with `--ps-vertex-mass` equal to 1e-12; in a box so far from the origin that its float32 coordinates are
coarse the densities are equal to 1e-7, as between two splits. Explore's server and `./lamina stack --method point` use
it (`LAMINA_FLAT_MESH=0`, `--no-flat-mesh` turn it off). A `--grid-window` run whose partitions are there only as
compact copies reads the stretches of each file that reach its window and deposits from those; one with
`--ps-caustic-cusps` builds them again.

**Positions in double.** PS-DTFE keeps the particles' Eulerian positions in double in the single-precision build
too, because the exact average of a cell in a caustic depends on the geometry of collapsed tetrahedra at the scale of
a float position's rounding. The two builds agree to float rounding. Tessellation caches with float positions
(descriptor `format=3`) are built again on first use, and the old files can be deleted.

**Checkpoints and resume.** A partitioned run saves its merged grids and the finished partitions in
`<output root>.runlog.checkpoint`, first after 5 minutes and no more when little is left to compute. After a crash,
`--resume` computes only the missing partitions, and refuses, naming what differs, when the build, the inputs, the split
or the command line changed. PS-DTFE makes its [values at the cell centres](#values-at-the-cell-centres) anew. A resumed
run equals an uninterrupted one byte for byte (PS-DTFE merged in index order, standard DTFE at the same thread count).

**Reproducibility.** The single-precision Exact grids are fixed-point sums that do not depend on the order of the
additions: the same at any thread count. PS-DTFE's shared faces add a small block of tetrahedra at a time before they
round, so after a parallel insertion, whose order varies from run to run (`--parallel-triangulation`, by default from a
million particles in one tessellation), they repeat at rounding only. Sampled grids, the unaveraged fields of
runs in partitions and the `-double` programs follow the thread count at float rounding.

## Values at the cell centres

A cell average holds the mass: summed over the cells it gives the box's. The fields without `_a` are of the other kind, the
fields AT each cell's centre. PS-DTFE makes them for a periodic box in one sweep: what `--sample-points` answers for a list of
all the centres, many times faster and without that list.

```bash
./PS-DTFE snapshot_000.hdf5 points --mpc-unit 1 --periodic --field density velocity --grid 512
```

- The fields are `density`, `velocity`, `gradient`, `divergence`, `shear`, `vorticity`, `scalar` and `scalarGradient`. The
  density is linear between the values at the particles and summed over the streams, in units of the mean; the velocity, the
  scalar and their gradients are the streams' mean; `.streams` counts the streams at the centre. Beside averages there are two
  sweeps, one after the other; the files of `--ps-caustics` are those of the whole cells.
- A run that does not go in one sweep of the box (`--sampled`, `--partition`, a tessellation cache, an open box, the `-double`
  programs, or with the plain `dispersion`) takes its deposit's values instead: one sample a cell, near the average, or the
  average itself where the averages are Exact. The log says which, and why. With `--point-values` such a run stops.
- `--point-values` also takes the lattice elements (`--ps-elements`), without the scalar. It makes no averages, and its
  `.caustic` is 1 where sheets of both orientations overlap at the centre.
- `--ps-vertex-mass` and `--grid-window` work as for the averages. The planes go into the files as they are done.
- Use them for maps, and where another code gives point values. **Do not count mass with them**: a clump smaller than a cell
  shows only if it lies on the centre, so the grid's sum is the box's mass on average only, with a large scatter.

## Values at any points

`--sample-points FILE` evaluates the fields at arbitrary points (`x y z` per line or raw float64 triples, in Mpc)
and writes one record per point (`.pts_den`, ...). `--serve` keeps the tessellation in memory and answers point
requests on stdin; `dtfelib.Estimator` drives it from Python.

- PS-DTFE splits a periodic box by itself and keeps the parts as [compact copies](#memory-and-long-runs) in
  memory, about 600 bytes a particle. With `--tessellation-cache DIR` they go into files and the next start takes half a second.
  The answers are those of CGAL's tessellations (`LAMINA_FLAT_PARTITION=0`), bit-identical but for the two cases named there.
- Seconds for 128^3 particles of a 42 Mpc box at z = 0 on 4 cloud cores: 6.6 until a server answers, then 0.9 for a plane of 2048^2
  points and 1.3 for a million scattered ones.
- One slice of 2048^2 cells straight from that snapshot: 4.6 s with `--field density --grid 2048` and a `--grid-window` one cell thick,
  9 s for the exact averages with `./lamina stack` and a `--range`.

`./lamina stream-velocities <output> --at X Y Z` gives the velocity distribution of the dark matter at a point: every
stream there with its density, its velocity and where its matter started, and their mean and dispersion by mass.
`--points FILE` takes many points, `-o` writes a table, and `python/plot/plot_stream_velocities.py` draws one figure per
point. It uses the tessellation that Explore saved, or builds it. A stream's density is interpolated between the
particles, as Explore's click shows it; codes such as PyPSI give one density to each tetrahedron, so theirs jump from
one to the next (the streams and velocities are the same).
