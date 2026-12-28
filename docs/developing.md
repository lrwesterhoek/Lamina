# Developing

## Layout

| Folder | Holds |
| --- | --- |
| `src/` | The C++ programs: `DTFE.cpp` and `main.cpp`, the tessellation and deposits in `CGAL_triangulation/`, partitioned runs in `dtfe/`, readers in `io/`, the memory planner in `auto_tune/` |
| `metal/` | The Metal GPU kernels (Apple Silicon) |
| `python/dtfelib/` | The Python package: loaders (`FieldSet`, `PointPlane`, `PointStack`), the point server client (`Estimator`), what the figure scripts share; `dtfelib.lamina` runs `./lamina` |
| `src/analysis/` | `./lamina` (C++20): voids and extrema, the analysis tables, slice stacks, coarse copies, hi-res slices, merges, and the app's data side |
| `src/app/` | `./lamina-app`, the desktop app (Qt 6) |
| `python/plot/` | The figure scripts (they draw `./lamina`'s tables); `python/analyze.py` runs them |
| `tests/reference/gui/` | The old Python launcher, kept frozen as the reference for what reaches a run: commands, settings, files, estimates |
| `tests/golden/app/` | The app's texts, menus and order of rows as the tests see them; `tests/write_app_golden.sh` writes them again |
| `tests/oracle/` | The old Python analysis (`dtfelib` modules) and the old launcher's `void_outlines.py`, the reference `./lamina`'s tests compare with; `tests/_harness.py` adds them to `dtfelib` |
| `scripts/` | Install scripts and the IllustrisTNG batch drivers |
| `tests/` | The test suites; `tests/dev/` holds the local tools CI does not run |
| `third_party/` | r3d (exact polyhedron clipping) and metal-cpp |

## Tests

After a build, a quick test of both programs (three suites, no simulation data; it builds nothing):

```bash
make check
```

`tests/ci_suite.sh <stage>` is the one list of suites that CI and the Docker image run: `build` (the single, double
and 2D pairs, CPU-only), `core` (every CPU suite on the single pair, the dtfelib and void suites, the documents
check, the app's suites; `programs` and `analysis` are its two halves, which CI runs side by side), `double`, `2d`,
`oldpy` (every file parses under Python 3.10) and `variants` (builds without TBB, libdeflate and c-blosc, the library
and its demo).

```bash
tests/ci_suite.sh core
```

The suites run `PYTHON` when it is set, else the first `python3` that imports numpy and h5py. On a Metal build
`tests/dtfe_metal_check.sh` compares the GPU with the CPU; do not run the `build` or `all` stage there, as it
rebuilds the programs for the CPU. `tests/dev/battery.sh` runs CI's stages plus the Metal suites on a Mac, and
`tests/dev/ps_scaling_benchmark.sh` times PS-DTFE at 1 to 8 threads.

## Conventions

- **Option names** are lower-case kebab-case, spelled the same in both programs; `ps-` marks exactly what needs
  phase-space streams, so standard DTFE has no `ps-` option.
- **Stored key text is not an option spelling.** The tessellation cache's descriptor, PS-DTFE's globals record and
  the checkpoint's settings key are compared verbatim by later runs: changing a label makes every cache miss and
  every checkpoint refuse.
- **A default run's outputs stay byte-identical** unless a change means to change results: run the old and the new
  binary with the same command and `cmp` every output, on the CPU and the GPU, single and double, one domain and
  split.
- **The deposit loops and the Metal kernels are timed before and after an edit**, old and new binary alternating on
  an idle computer (`LAMINA_GPU_TIMING=1` on the GPU).
- **Kernels and hosts share their parameter blocks** (`ps_kernel_params.h`, `dtfe_deposit_params.h`): plain C++
  that is also valid Metal, the layout pinned by `static_assert`s.
- **Environment variables go through `src/env_knobs.h`**, one rule for every variable.
- **What the docs name exists:** `tests/docs_drift_check.py` checks every option, variable and knob that the README
  and `docs/` name against the code, and the knob tables' defaults against the scripts.
- **No typed number of time, speed, memory or disk in the app's texts**, and one name for each thing:
  `tests/app_words_check.py`.

## How Explore reads its grids

- An x-plane is one block of a grid file, a y-plane a row of each of its layers, a z-plane a pass over all of it. So Explore
  opens an output on an x-plane, loads the grid whole in the background, and shows a plane of the coarse copy meanwhile.
  It reads z-planes from a fast-read copy where there is one.
- Everything is read in small pieces, many at a time. Between them a map that is no longer wanted stops (`cancel.h`), a
  coarse copy goes before the map it stands in for, and a map before the work ahead of it. A map expected at once that is not
  there after a moment (`kLateLookMs`) gets its coarse copy too.
- While nothing else is asked for it works ahead, in memory: the output's other grids, the planes beside the one
  shown, the figure grid's next slice, the whole-cube colour ranges, and then the critical points and the voids (at the next
  smoothing too, once it is stepped). This never changes a map.
- A tessellation kept in compact copies is loaded as soon as *Point values* is chosen on the open Zoom page, or was used on
  the output before. Point values come in short requests, the first of them spread over the region.
- A map whose whole-cube range is not known yet is drawn in provisional colours first. Contours are traced coarsely first.
- The window's thread asks the data disk little, as each question may wait for a disk that is busy: within one step
  (`OneLook`, `src/analysis/util.h`) a file is looked at once. A file that cannot be read now throws `Unread`, and nothing is
  remembered of it.
- When a job starts, and when macOS warns that memory is short, Explore lets go of what it keeps.
- `$LAMINA_CACHE_DIR/explore` keeps the colour ranges, the snapshots' header values and what was learnt of each disk;
  `$LAMINA_CACHE_DIR/flow` keeps the block-averaged velocity grids of the flow lines, the least recently used going first.
- Flow lines move with dx/da = v / (a² H(a)), linear in a between the snapshots and trilinear in space
  (`src/analysis/explore_flow.cc`).
- The grid's tetrahedra often give several critical points for one place. `lamina critical` flags the extra ones
  (`split`) and Explore leaves them out; an extremum of persistence 0.1 or more always stays.
- On Linux the passes over the velocity grid may run on a GPU that Qt can use, where that is measured faster; on macOS
  only with `LAMINA_GPU_SUMS`. `lamina-app --gpu-check` compares the two.

## Developer switches

Tuning and diagnostic variables of the programs, for comparisons and profiling; the user-facing ones are in
[environment.md](environment.md).

| variable | effect | default |
|---|---|---|
| `LAMINA_CACHED_PARTITION_GB` | PS-DTFE `--grid-window` runs whose partitions all come from the tessellation cache: the most the memory gate books per partition in flight, in GB (the tuner's figure is a build's, far larger) | the tuner's |
| `LAMINA_AUTO_MINN` | PS-DTFE: below this many particles one domain unless a split is clearly faster | 2e6 |
| `LAMINA_AUTO_PTS_N`, `LAMINA_AUTO_PTS_VEL_GRAD`, `LAMINA_AUTO_PTS_BOXMEAN` | the points the auto-tuner budgets for and `--list-outputs` counts, their velocity gradients, their streams over the whole box | the file's |
| `LAMINA_DEPOSIT_THREADS`, `LAMINA_PTS_THREADS` | threads of a partition's CPU deposit, of the point evaluation | the cores left |
| `LAMINA_WALK_THREADS` | PS-DTFE GPU deposit: threads of the walk that extracts a partition's tetrahedra for the GPU (`1`: one thread; the records are the same bytes at any count) | the partition's cores |
| `LAMINA_GPU_SLOTS` | PS-DTFE `--gpu-share live`: the most partitions on the GPU path at once; a partition that finds them taken deposits on the CPU | 2 |
| `LAMINA_SNAPSHOT_STREAM` | `0`: PS-DTFE and DTFE read a snapshot's datasets whole instead of straight into the particle list (the same particles, more memory) | on |
| `LAMINA_STREAM_ROWS` | the particles of a snapshot PS-DTFE and DTFE read at a time | 2097152 |
| `LAMINA_PARTICLE_STORE_GB` | the most of the particle store's copies on disk at a time (PS-DTFE: a round, the initial positions come on top; standard DTFE, whose store is one file, does without it where it needs more), in GB | the disk's room |
| `LAMINA_PARTICLE_STORE_SAMPLE` | PS-DTFE: about how many particles stand for all of them in the plans of a run with the particle store | 16000000 |
| `LAMINA_DEPOSIT_SLABS`, `LAMINA_DEPOSIT_NSLABS` | PS-DTFE's CPU deposit in slabs along x (`1` forces, `0` forbids); their number | automatic |
| `LAMINA_SWEEP_TASK` | standard DTFE's sweep: about how many particles a task tessellates (the same grids to rounding) | 200000 |
| `LAMINA_SWEEP_WRITE` | standard DTFE's sweep and PS-DTFE's lattice cells: `0` keeps their grids in memory and writes them at the end (the same bytes) | writes as it goes |
| `LAMINA_TRIANGULATION_THREADS` | forces the parallel insert with this many threads (`1`: sequential) | the rule |
| `LAMINA_OVERLAP` | the look-ahead: `1` forces it, `0` forbids it | with a GPU deposit |
| `LAMINA_GPU_ITEMS` | `0`: the GPU's per-tetrahedron kernels instead of the item kernels (for comparisons) | on |
| `LAMINA_GPU_CHUNK`, `PS_GPU_CHUNK` | the GPU's opening chunk: standard DTFE in work items, PS-DTFE in tetrahedra | automatic |
| `LAMINA_GPU_TIMING` | one timing line per GPU batch or kernel run | off |
| `LAMINA_GPU_CHECKPOINT_CHUNKS`, `LAMINA_GPU_PACE_RECOVER_SEC` | a grid snapshot every n GPU buffers; seconds of clean work before an escalated pace eases | ~10 s of work, 90 |
| `LAMINA_CPU_PROFILE` | `1`: where PS-DTFE's CPU deposit loop spends its time, per pass and per run (changes no output) | off |
| `LAMINA_WINDOW_LOAD_PROFILE` | `1`: the stage times of a `--grid-window` run's cache load | off |
| `LAMINA_MASS_AUDIT` | `1`: PS-DTFE prints its deposit's mass bookkeeping per pass and per run (stderr; changes no output) | off |
| `LAMINA_FACE_CHECK` | `1`: standard DTFE compares the face gradient with the per-tetrahedron one, one `FACE-CHECK` line per sub-domain | off |
| `LAMINA_FLAT_MESH` | `0`: Explore's point values reload the partitions' cached tessellations instead of mapping their compact copies (`--flat-mesh`; the same answers) | 1 |
| `LAMINA_RANGE_TIMES`, `LAMINA_CONTOUR_TIMES` | `1`: Explore prints the stage times of each whole-cube colour range and of each map's contour lines (stderr; changes no output) | off |
| `LAMINA_MAP_TIMES` | `1`: Explore prints for each map it makes the ms of its plane and of its picture (stderr; changes no output) | off |
| `LAMINA_QT_STROKES` | `1`: Explore's contour lines are filled by Qt's painter, not by the app's own filler (slower; the same pixels, but dashed lines start their dashes afresh where they come back into the picture) | off |
| `LAMINA_CACHED_READ` | how Explore reads planes off a grid that the system holds in memory: `1` copies them, `0` maps the file (the same values) | 1 on macOS, else 0 |
| `LAMINA_HALF_SMOOTH` | `0`: Explore's 3D smoothing of 3.3 cells and more goes over every cell, not through a grid of half the cells a side (the same map to 1e-6 of each cell, 1e-5 below 3.7 cells) | on |
| `LAMINA_DIRECT_SMOOTH` | where Explore's 3D smoothing goes over every cell, it sums the neighbours up to this width in cells and uses Fourier transforms above it; `0`: always transforms (the same map to 1e-6 of each cell) | 7 on ARM (arm64), else 3.5 |
| `LAMINA_TIMING` | `1`: `./lamina voids` (and the tools that build catalogues) prints the seconds of each stage, `timing <stage> <s>` on stderr (changes no output) | off |

The app's own (a switch is off unless the default says otherwise):

| variable | effect | default |
|---|---|---|
| `LAMINA_NO_PRELOAD`, `LAMINA_NO_GRID_AHEAD`, `LAMINA_NO_RANGE_AHEAD`, `LAMINA_NO_OVERLAYS_AHEAD` | `1`: no planes, grids, colour ranges, or critical points and voids made ahead | off |
| `LAMINA_NO_QUIET_WORK`; `LAMINA_QUIET_THREADS` | `1`: nothing is made ahead on the app's quiet thread (the next likely maps, overlays, volumes); the threads that work may use | off; half the cores, at most 4 |
| `LAMINA_NO_DERIVED_CUBE`, `LAMINA_NO_DERIVED_LOAD` | `1`: a field computed from the velocity is not kept for the whole box; does not load the velocity grid whole | off |
| `LAMINA_NO_PROVISIONAL`, `LAMINA_NO_QUICK_LINES` | `1`: a map waits for its colour range; contours are traced once, at the screen's detail | off |
| `LAMINA_NO_KEPT_MAPS` | `1`: no finished map is kept to be shown again, and none is made ahead for a click away | a tenth of the memory, at most 6 GB |
| `LAMINA_NO_MAP_AGAIN`, `LAMINA_NO_RECOLOUR`, `LAMINA_NO_GRID_MEMO`, `LAMINA_NO_STROKE_THREAD` | `1`: each change makes the map afresh; new colours too; the figure grid all its panels; the lines, arrows, voids and critical points over a map are painted on the window's thread | off |
| `LAMINA_NO_MMAP`, `LAMINA_NO_BRICKS`, `LAMINA_NO_PLANE_GATHER`, `LAMINA_NO_BLOCK_READS`, `LAMINA_NO_RANGE_FFT` | `1`: a private copy of the grid instead of the mapped file; no fast-read copies; no z-planes gathered from the file cache; the flow lines read whole files; the ranges of smoothed planes by direct sums | off |
| `LAMINA_NO_KEPT_RANGES`, `LAMINA_NO_VALUE_MEMORY`, `LAMINA_NO_DISK_MEMORY` | `1`: colour ranges, header values, the disks' speeds are neither kept between sessions nor read | off |
| `LAMINA_SLOW_DISK` | `1`: every disk counts as slow (only the velocity grid is loaded ahead), `0`: none | measured |
| `LAMINA_GPU_SUMS` | the velocity's derivatives on the GPU: `auto`, `always` or `never` (as `LAMINA_NO_GPU_SUMS=1`) | `never` on macOS, else `auto` |
| `LAMINA_GPU_SUMS_GB`, `LAMINA_GPU_TIMES` | the GPU memory for them, in GB; `1` prints each pass's time | a quarter of the RAM, 60% of a card's own; off |
| `LAMINA_BACKGROUND`, `LAMINA_NO_BACKGROUND_QOS` | `1`: `lamina` runs on a lower priority (macOS: at the utility class) with at most 4 threads, as Explore starts its searches ahead; macOS: `1`: the app's work ahead stays at the app's class | off |
| `LAMINA_FLOW_N` | the cells a side of the flow lines' quick grid | 256 |
| `LAMINA_PAINT_TIMES` | `1` prints each overlay's drawing time | off |
| `LAMINA_NATIVE_FIGURES` | `0`: `python/plot/plot_explore_figure.py` draws *Save image…* | on |
| `LAMINA_NO_PROGRAM_BUILD` | `1`: `scripts/gui.sh` does not rebuild `./PS-DTFE` and `./DTFE` when they are older than `./lamina` | off |

Test hooks, set only by the suites: `LAMINA_TEST_EXACT_R3D=1` (the exact deposit clips with r3d instead of the projection),
`LAMINA_TEST_LATTICE_TETS=1` (curved cells are cut tetrahedron by tetrahedron, not face by face),
`LAMINA_TEST_SHEET_BLOCKS` (the blocks per axis the smooth sheet is solved in),
`LAMINA_TEST_NO_WINDOW_CROP=1` (each partition keeps the whole `--grid-window`), `LAMINA_TEST_CHECK_WINDOW_CROP`,
`LAMINA_TEST_WALK`, `LAMINA_TEST_DEGREES` and `LAMINA_TEST_FX_BOUNDS` (internal consistency checks), `LAMINA_GPU_FAULT_AT`
(a simulated GPU fault), `LAMINA_KEEP_TESS_FREE` (the share of the disk the tessellation kept for Explore leaves free),
`LAMINA_TEST_CACHE_FREE` (the bytes the tessellation cache's disk is taken to have free), `LAMINA_TEST_CACHE_HOLD_S` (the
seconds between a compact copy's claim of its room and its writing), `LAMINA_TEST_COPIES_ROOM` (the bytes a run has for the
planes of its coarse and fast-read copies), `LAMINA_TEST_DISK_FULL=K` (from the K-th write of its grids on, the disk is full as
long as there are such copies in the making) and `LAMINA_PROVISIONAL_BYTES` (the bytes a colour range must read for the map to be
drawn in its own colours first).

## Upstream

The standard program extends Cautun's DTFE public software ([github.com/MariusCautun/DTFE](https://github.com/MariusCautun/DTFE),
[ascl:1105.003](https://ascl.net/1105.003)), whose user guide describes the 2011 options. For the options of the
programs here, use their `--full-help`.
