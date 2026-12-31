# Developing

## Layout

| Folder | Holds |
| --- | --- |
| `src/` | The C++ programs: `DTFE.cpp` and `main.cpp`, the tessellation and deposits in `CGAL_triangulation/`, partitioned runs in `dtfe/`, readers in `io/`, the memory planner in `auto_tune/` |
| `metal/` | The kernels of the zoom simulations' tree solver on the GPU (Metal, Apple Silicon) |
| `python/dtfelib/` | The Python package: loaders (`FieldSet`, `PointPlane`, `PointStack`), the point server client (`Estimator`), what the figure scripts share; `dtfelib.lamina` runs `./lamina` |
| `src/analysis/` | `./lamina` (C++20): voids and extrema, the analysis tables, slice stacks, coarse copies, hi-res slices, merges, and the app's data side. Its folders, each of which includes only those before it: `base/` (files, numbers, text), `runs/` (a machine, runs and their logs), `grids/` (reading, smoothing, transforms), `voids/`, `halos/`, `sim/` (the simulations' solvers and initial conditions), `explore/` (what the app's maps and 3D view are made from), `jobs/` (the app's jobs and queue), `tools/` (one file a command) |
| `src/app/` | `./lamina-app`, the desktop app (Qt 6) |
| `python/plot/` | The figure scripts (they draw `./lamina`'s tables); `python/analyze.py` runs them |
| `tests/golden/app/` | The app's texts, menus and order of rows as the tests see them; `tests/write_app_golden.sh` writes them again |
| `tests/golden/answers/` | What `./lamina` and the app answer (commands, settings, files, estimates, numbers) and small copies of saved figures; the same script writes them again and prints what changed |
| `tests/golden/grids/` | Grids of both programs on small boxes, one file a suite, with rounded numbers; `python tests/<suite>.py --write` adds what is missing, and `--write KEY` replaces an answer (`tests/_grids.py`) |
| `tests/golden/old_files/` | What an earlier version left on disk, to be opened by the next ones (`tests/old_files_test.py`) |
| `scripts/` | Install scripts and the IllustrisTNG batch drivers |
| `tests/` | The test suites; `tests/dev/` holds the local tools CI does not run |
| `third_party/` | r3d (exact polyhedron clipping) and metal-cpp |

## Tests

After a build, a quick test of both programs (three suites, no simulation data; it builds nothing):

```bash
make check
```

`tests/ci_suite.sh <stage>` is the one list of suites that CI and the Docker image run: `build` (the single, double
and 2D pairs), `core` (every CPU suite on the single pair, the dtfelib and void suites, the documents
check, the app's suites; `programs` and `analysis` are its two halves, which CI runs side by side), `double`, `2d`,
`oldpy` (every file parses under Python 3.10), `wheel` (`dtfelib` as `pip install ./python` gives it), `strict` (the
suites once more, with a list of the runs that leave the sweep of the box; it fails no build), `variants`
(builds without TBB, libdeflate and c-blosc, the library and its demo) and `sanitizers` (a build that stops at a memory
error or undefined behaviour, the C++ checks and the quicker suites on it; like `variants` it compiles everything again,
so it wants a checkout of its own). A compiler's warning of a place in the sources stops `build` (`lamina`, `lamina-app`)
and `sanitizers` (the engines). On a push GitHub also builds the four programs on a Mac, and runs none of its suites there.

```bash
tests/ci_suite.sh core
```

The suites run `PYTHON` when it is set, else the first `python3` that imports numpy and h5py. A Python suite runs one check
alone when its command line names it: `python3 tests/py_lamina_explore_tab_test.py t_keys`, or words of the name that the
check prints. `tests/dev/battery.sh` runs CI's stages on a Mac, and `tests/dev/ps_scaling_benchmark.sh` times PS-DTFE at 1
to 8 threads.

## Add a command and its figure

What `lamina multistream` (commit abf5d2c) and `lamina nexus` (5ac6e95) touched:

1. **The command**: `src/analysis/tools/tool_<name>.cc` with `int run_<name>(int argc, char** argv)`. It takes its options
   through `cli.h` (`with_default` and `choice_of` say a default and the words an option takes, `cli_parse` refuses
   the rest) and writes one HDF5 table with `table_io.h`. What another command or the app can use goes into a file of
   its own, in the folder of its subject (`grids/sheet_count.cc`, `voids/void_shares.cc`).
2. **Its place**: a line in `src/analysis/tools/tools.h`, a row with its one-line help in `src/analysis/tools/lamina_main.cc`, the
   files in `LAMINA_NAMES` of the `Makefile`, and in `APP_LAMINA` where the app links them.
3. **Its test**: `tests/py_lamina_<name>_test.py` holds the table to a few lines of NumPy on made-up data, and a
   `step` in `tests/ci_suite.sh` runs it.
4. **Its figure**: `python/plot/plot_<name>.py` draws the table and works out nothing itself. A figure of each
   snapshot leaves its options and its loop to `dtfelib.lamina.figure_job` (`plot_tidal_torque.py`);
   `./lamina <name> --options-json` prints the options it takes from there. A script without `--sim` stands in
   `NO_SIM` of `tests/py_cli_alias_test.py`.
5. **The Plots tab**, if it is to be there: a set in `src/analysis/jobs/figure_sets.json`, with lamina's defaults and
   choices (`tests/py_halo_options_test.py` compares them for the halo figures), and its arguments in
   `src/analysis/jobs/jobs_plot.cc`. The app's stored texts follow with `tests/write_app_golden.sh`.
6. **The documents**: how to run it in `docs/running.md`, its table in `docs/output-files.md`. A change to the numbers
   of a command that exists goes into `CHANGES.md`.

## Conventions

- **Option names** are lower-case kebab-case, spelled the same in both programs; `ps-` marks exactly what needs
  phase-space streams, so standard DTFE has no `ps-` option.
- **Stored key text is not an option spelling.** The tessellation cache's descriptor, PS-DTFE's globals record and
  the checkpoint's settings key are compared verbatim by later runs: changing a label makes every cache miss and
  every checkpoint refuse.
- **A default run's outputs stay byte-identical** unless a change means to change results: run the old and the new
  binary with the same command and `cmp` every output, single and double, one domain and split. Where the last digits
  may change, `python tests/_compare_grids.py OLD NEW` gives each field's rms and largest difference in units of its rms, a
  density's also in units of the cell itself (`--planes`: by plane), and ends with 1 above a limit.
- **The deposit loops are timed before and after an edit**, old and new binary alternating on an idle computer.
- **Environment variables go through `src/env_knobs.h`**, one rule for every variable.
- **A tool of `./lamina` that reads a whole grid asks for its memory first**, with its bytes a cell: `blocks_or_refuse` of
  `src/analysis/base/util.h` refuses with the memory needed and there is, `blocks_that_fit` gives the block average that fits.
  `tests/py_lamina_grid_memory_test.py` measures each tool's peak against its bytes a cell.
- **A command stands in stages**: its options (`options_of`, `problem_of`), a function for each thing it reads, measures
  or compares that returns a small struct, and the writing of its tables apart; `src/analysis/tools/tool_voidhalos.cc` shows it.
  `tests/py_shared_helpers_test.py` allows no function of more than 300 lines and no large circle of includes.
- **What the docs name exists:** `tests/docs_drift_check.py` checks every option, variable and knob that the README
  and `docs/` name against the code, and the knob tables' defaults against the scripts.
- **A main method taken from a paper, a program or a person gets a line in [credits.md](credits.md)**: what Lamina does with
  it, and the work with its volume and page. Small tricks and tools do not; the page stays under 100 entries.
- **No typed number of time, speed, memory or disk in the app's texts**, and one name for each thing:
  `tests/app_words_check.py`.
- **The app's controls come from one place.** `src/app/app_style.h` draws and measures every button, menu, field, tick, slider and
  box, so none gets a height, a font or a style sheet of its own. A row is `beside()` or a `WrapRow`, a page `boxes()`, a form
  `group()` or a `FormLayout`: these hold the gaps and the one column of labels. `tests/py_lamina_app_look_test.py` measures it.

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
  (`OneLook`, `src/analysis/base/util.h`) a file is looked at once. A file that cannot be read now throws `Unread`, and nothing is
  remembered of it.
- When a job starts, and when memory is short, Explore lets go of what it keeps. macOS says when it is short; on Linux and
  Windows the app looks every 1.5 s. All its caches together (`KeptCaches::register_caches`) take at most 60% of the
  memory, and what is quickest to make again goes first.
- `$LAMINA_CACHE_DIR/explore` keeps the colour ranges, the snapshots' header values and what was learnt of each disk;
  `$LAMINA_CACHE_DIR/flow` keeps the block-averaged velocity grids of the flow lines, the least recently used going first.
- Flow lines move with dx/da = v / (a² H(a)), linear in a between the snapshots and trilinear in space
  (`src/analysis/explore/explore_flow.cc`).
- The grid's tetrahedra often give several critical points for one place. `lamina critical` flags the extra ones
  (`split`) and Explore leaves them out; an extremum of persistence 0.1 or more always stays.

## Developer switches

Tuning and diagnostic variables of the programs, for comparisons and profiling; the user-facing ones are in
[environment.md](environment.md). Every one is read through `src/env_knobs.h`, so one rule holds: an empty value is an unset one,
and 0, false, no and off turn a switch off (`LAMINA_NO_PRELOAD=0` leaves the preloading on).

| variable | effect | default |
|---|---|---|
| `LAMINA_CACHED_PARTITION_GB` | PS-DTFE `--grid-window` runs whose partitions all come from the tessellation cache: the most the memory gate books per partition in flight, in GB (the tuner's figure is a build's, far larger) | the tuner's |
| `LAMINA_AUTO_MINN` | PS-DTFE: below this many particles one domain unless a split is clearly faster | 2e6 |
| `LAMINA_AUTO_PTS_N`, `LAMINA_AUTO_PTS_VEL_GRAD`, `LAMINA_AUTO_PTS_BOXMEAN` | the points the auto-tuner budgets for and `--list-outputs` counts, their velocity gradients, their streams over the whole box | the file's |
| `LAMINA_DEPOSIT_THREADS`, `LAMINA_PTS_THREADS` | threads of a partition's deposit, of the point evaluation | the cores left |
| `LAMINA_POINT_RECORDS_GB` | memory for the streams of one request of a point server: more points than fit are taken in parts | a sixth of what is free |
| `LAMINA_SNAPSHOT_STREAM` | `0`: PS-DTFE and DTFE read a snapshot's datasets whole instead of straight into the particle list (the same particles, more memory) | on |
| `LAMINA_STREAM_ROWS` | the particles of a snapshot PS-DTFE and DTFE read at a time | 2097152 |
| `LAMINA_PARTICLE_STORE_GB` | the most of the particle store's copies on disk at a time (PS-DTFE: a round, the initial positions come on top; standard DTFE, whose store is one file, does without it where it needs more), in GB | the disk's room |
| `LAMINA_PARTICLE_STORE_SAMPLE` | PS-DTFE: about how many particles stand for all of them in the plans of a run with the particle store | 16000000 |
| `LAMINA_DEPOSIT_SLABS`, `LAMINA_DEPOSIT_NSLABS` | PS-DTFE's deposit in slabs along x (`1` forces, `0` forbids); their number | automatic |
| `LAMINA_SWEEP_TASK` | standard DTFE's sweep: about how many particles a task tessellates (the same grids to rounding) | 50000; down to 1000 in a part of the box with many cells to a particle |
| `LAMINA_SWEEP_WRITE` | standard DTFE's sweep and PS-DTFE's lattice cells: `0` keeps their grids in memory and writes them at the end (the same bytes) | writes as it goes |
| `LAMINA_TRIANGULATION_THREADS` | forces the parallel insert with this many threads (`1`: sequential) | the rule |
| `LAMINA_CPU_PROFILE` | `1`: where PS-DTFE's deposit loop spends its time, per pass and per run (changes no output) | off |
| `LAMINA_WINDOW_LOAD_PROFILE` | `1`: the stage times of a `--grid-window` run's cache load | off |
| `LAMINA_MASS_AUDIT` | `1`: PS-DTFE prints its deposit's mass bookkeeping per pass and per run (stderr; changes no output) | off |
| `LAMINA_FACE_CHECK` | `1`: standard DTFE compares the face gradient with the per-tetrahedron one, one `FACE-CHECK` line per sub-domain | off |
| `LAMINA_FLAT_MESH` | `0`: Explore's point values reload the partitions' cached tessellations instead of mapping their compact copies (`--flat-mesh`; the same answers) | 1 |
| `LAMINA_RANGE_TIMES`, `LAMINA_CONTOUR_TIMES` | `1`: Explore prints the stage times of each whole-cube colour range and of each map's contour lines (stderr; changes no output) | off |
| `LAMINA_MAP_TIMES` | `1`: Explore prints for each map it makes the ms of its plane and of its picture (stderr; changes no output) | off |
| `LAMINA_HALF_SMOOTH` | `0`: Explore's 3D smoothing of 3.3 cells and more goes over every cell, not through a grid of half the cells a side (the same map to 1e-6 of each cell, 1e-5 below 3.7 cells) | on |
| `LAMINA_DIRECT_SMOOTH` | where Explore's 3D smoothing goes over every cell, it sums the neighbours up to this width in cells and uses Fourier transforms above it; `0`: always transforms (the same map to 1e-6 of each cell) | 7 on ARM (arm64), else 3.5 |
| `LAMINA_TIMING` | `1`: `./lamina voids` (and the tools that build catalogues) prints the seconds of each stage, `timing <stage> <s>` on stderr (changes no output) | off |

The app's own (a switch is off unless the default says otherwise):

| variable | effect | default |
|---|---|---|
| `LAMINA_NO_PRELOAD`, `LAMINA_NO_GRID_AHEAD`, `LAMINA_NO_RANGE_AHEAD`, `LAMINA_NO_OVERLAYS_AHEAD` | `1`: no planes, grids, colour ranges, or critical points and voids made ahead | off |
| `LAMINA_NO_QUIET_WORK`; `LAMINA_QUIET_THREADS` | `1`: nothing is made ahead on the app's quiet thread (the next likely maps, overlays, volumes); the threads that work may use | off; half the cores, at most 4 |
| `LAMINA_NO_DERIVED_LOAD` | `1`: a field computed from the velocity does not load the velocity grid whole | off |
| `LAMINA_NO_PROVISIONAL`, `LAMINA_NO_QUICK_LINES` | `1`: a map waits for its colour range; contours are traced once, at the screen's detail | off |
| `LAMINA_NO_KEPT_MAPS` | `1`: no finished map is kept to be shown again, and none is made ahead for a click away | a tenth of the memory, at most 6 GB |
| `LAMINA_NO_MAP_AGAIN`, `LAMINA_NO_RECOLOUR`, `LAMINA_NO_GRID_MEMO`, `LAMINA_NO_STROKE_THREAD` | `1`: each change makes the map afresh; new colours too; the figure grid all its panels; the lines, arrows, voids and critical points over a map are painted on the window's thread | off |
| `LAMINA_NO_MMAP`, `LAMINA_NO_BRICKS`, `LAMINA_NO_PLANE_GATHER`, `LAMINA_NO_BLOCK_READS` | `1`: a private copy of the grid instead of the mapped file; no fast-read copies; no z-planes gathered from the file cache; the flow lines read whole files | off |
| `LAMINA_NO_KEPT_RANGES` | `1`: colour ranges are neither kept between sessions nor read | off |
| `LAMINA_SLOW_DISK` | `1`: every disk counts as slow (only the velocity grid is loaded ahead), `0`: none | measured |
| `LAMINA_BACKGROUND` | `1`: `lamina` runs on a lower priority (macOS: at the utility class) with at most 4 threads, as Explore starts its searches ahead | off |
| `LAMINA_FLOW_N` | the cells a side of the flow lines' quick grid | 256 |
| `LAMINA_PAINT_TIMES` | `1` prints each overlay's drawing time | off |
| `LAMINA_STEP_LOG` | `1` says each step of `--explore-steps` as it starts | off |
| `LAMINA_NO_PROGRAM_BUILD` | `1`: `scripts/gui.sh` does not rebuild `./PS-DTFE` and `./DTFE` when they are older than `./lamina` | off |

Test hooks, set only by the suites: `LAMINA_TEST_EXACT_R3D=1` (the exact deposit clips with r3d instead of the projection),
`LAMINA_TEST_LATTICE_TETS=1` (curved cells are cut tetrahedron by tetrahedron, not face by face), `LAMINA_TEST_SHEET_BLOCKS`
(the blocks per axis the smooth sheet is solved in), `LAMINA_TEST_NO_WINDOW_CROP=1` (each partition keeps the whole
`--grid-window`), `LAMINA_TEST_CHECK_WINDOW_CROP`, `LAMINA_TEST_DEGREES` and `LAMINA_TEST_FX_BOUNDS` (internal consistency
checks), `LAMINA_GPU_FAULT_AT` (a simulated fault of the tree solver's GPU), `LAMINA_KEEP_TESS_FREE` (the share of the disk the
tessellation kept for Explore leaves free), `LAMINA_TEST_CACHE_FREE` (the bytes the tessellation cache's disk is taken to have
free), `LAMINA_TEST_CACHE_HOLD_S` (the seconds between a compact copy's claim of its room and its writing),
`LAMINA_TEST_COPIES_ROOM` (the bytes a run has for the planes of its coarse and fast-read copies), `LAMINA_TEST_DISK_FULL=K`
(from the K-th write of its grids on, the disk is full as long as there are such copies in the making),
`LAMINA_TEST_WRITE_FAILS=K` (from the K-th write of its grids on, the disk of the output folder is full),
`LAMINA_TEST_STORE_DAMAGE=short` or `count` (the particle store of standard DTFE is cut to half its length, or holds another number
of particles than it notes) and
`LAMINA_PROVISIONAL_BYTES` (the bytes a colour range must read for the map to be drawn in its own colours first).

Which runs still leave the sweep of the box, for partitions or a tessellation by CGAL, and why: `LAMINA_SWEEP_ONLY=1` ends such
a run with an error that names the function where it leaves and the reason, and `LAMINA_SWEEP_ONLY_LIST=FILE` (a whole path) adds a
line for it to FILE (function, reason, command, between tabs), also without the first. `tests/ci_suite.sh strict` runs the suites
with both and prints the runs by reason; with `LAMINA_SWEEP_ONLY=0` it lets them go on, so that the list holds them all,
`STRICT_SUITES="name name"` takes these suites alone, and `STRICT_OUT` is the folder for the logs.
`LAMINA_TEST_EXIT_AFTER_PLANES=K` kills a sweep once K planes of its grid have gone out.
`LAMINA_TEST_PARTITION_POINTS=N` is the most points of one tessellation of PS-DTFE (2^26); one with more than a 64th of that, and more than
four times the mean partition's particles, is cut on; `LAMINA_TEST_MOST_PARTICLES=N` is how many particles PS-DTFE can number in memory (2^32 - 1).
`LAMINA_TEST_LATE_TASK=K` holds the sweep's K-th task back until the other threads can do no more without it, before it adds to the grid.

## Upstream

The standard program extends Cautun's DTFE public software ([github.com/MariusCautun/DTFE](https://github.com/MariusCautun/DTFE),
[ascl:1105.003](https://ascl.net/1105.003)), whose user guide describes the 2011 options. For the options of the
programs here, use their `--full-help`. The other main works Lamina builds on are in
[credits.md](credits.md).
