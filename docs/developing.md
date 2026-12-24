# Developing

## Layout

| Folder | Holds |
| --- | --- |
| `src/` | The C++ programs: `DTFE.cpp` and `main.cpp`, the tessellation and deposits in `CGAL_triangulation/`, partitioned runs in `dtfe/`, readers in `io/`, the memory planner in `auto_tune/` |
| `metal/` | The Metal GPU kernels (Apple Silicon) |
| `python/dtfelib/` | The Python package: loaders (`FieldSet`, `PointPlane`, `PointStack`), the point server client (`Estimator`), what the figure scripts share; `dtfelib.lamina` runs `./lamina` |
| `src/analysis/` | `./lamina` (C++20): voids and extrema, the analysis tables, slice stacks, coarse copies, image planes, merges, and the app's data side |
| `src/app/` | `./lamina-app`, the desktop app (Qt 6) |
| `python/plot/` | The figure scripts (they draw `./lamina`'s tables); `python/analyze.py` runs them |
| `tests/reference/gui/` | The old Python launcher, kept frozen as the reference the app's parity tests compare with |
| `tests/oracle/` | The old Python analysis (`dtfelib` modules) and the launcher's `void_outlines.py`, the reference `./lamina`'s tests compare with; `tests/_harness.py` adds them to `dtfelib` |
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
check, the app's suites), `double`, `2d`, `oldpy` (every file parses under Python 3.10) and `variants` (builds
without TBB, libdeflate and c-blosc, the library and its demo).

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
  an idle machine (`LAMINA_GPU_TIMING=1` on the GPU).
- **Kernels and hosts share their parameter blocks** (`ps_kernel_params.h`, `dtfe_deposit_params.h`): plain C++
  that is also valid Metal, the layout pinned by `static_assert`s.
- **Environment variables go through `src/env_knobs.h`**, one rule for every variable.
- **What the docs name exists:** `tests/docs_drift_check.py` checks every option, variable and knob that the README
  and `docs/` name against the code, and the knob tables' defaults against the scripts.

## Developer switches

Tuning and diagnostic variables of the programs, for comparisons and profiling; the user-facing ones are in
[environment.md](environment.md).

| variable | effect | default |
|---|---|---|
| `LAMINA_CACHED_PARTITION_GB` | PS-DTFE `--grid-window` runs whose partitions all come from the tessellation cache: the most the memory gate books per partition in flight, in GB (the tuner's figure is a build's, far larger) | the tuner's |
| `LAMINA_AUTO_MINN` | PS-DTFE: below this many particles one domain unless a split is clearly faster | 2e6 |
| `LAMINA_AUTO_PTS_N`, `LAMINA_AUTO_PTS_VEL_GRAD`, `LAMINA_AUTO_PTS_BOXMEAN` | the points the auto-tuner budgets for, their velocity gradients, their streams over the whole box | the file's |
| `LAMINA_DEPOSIT_THREADS`, `LAMINA_PTS_THREADS` | threads of a partition's CPU deposit, of the point evaluation | the cores left |
| `LAMINA_WALK_THREADS` | PS-DTFE GPU deposit: threads of the walk that extracts a partition's tetrahedra for the GPU (`1`: one thread; the records are the same bytes at any count) | the partition's cores |
| `LAMINA_GPU_SLOTS` | PS-DTFE `--gpu-share live`: the most partitions on the GPU path at once; a partition that finds them taken deposits on the CPU | 2 |
| `LAMINA_SNAPSHOT_STREAM` | `0`: PS-DTFE and DTFE read a snapshot's datasets whole instead of straight into the particle list (the same particles, more memory) | on |
| `LAMINA_STREAM_ROWS` | the particles of a snapshot PS-DTFE and DTFE read at a time | 2097152 |
| `LAMINA_PARTICLE_STORE_GB` | PS-DTFE: the most of the particle store's copies on disk at a time (a round), in GB; the initial positions come on top | the disk's room |
| `LAMINA_PARTICLE_STORE_SAMPLE` | PS-DTFE: about how many particles stand for all of them in the plans of a run with the particle store | 16000000 |
| `LAMINA_DEPOSIT_SLABS`, `LAMINA_DEPOSIT_NSLABS` | PS-DTFE's CPU deposit in slabs along x (`1` forces, `0` forbids); their number | automatic |
| `LAMINA_SWEEP_TASK` | standard DTFE's sweep: about how many particles a task tessellates (the same grids to rounding) | 200000 |
| `LAMINA_SWEEP_WRITE` | standard DTFE's sweep: `0` keeps its grids in memory and writes them at the end (the same bytes) | writes as it goes |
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
| `LAMINA_FLAT_MESH` | `0`: Explore's point values reload the partitions' cached tessellations instead of mapping their flat meshes (`--flat-mesh`; the same answers) | 1 |
| `LAMINA_RANGE_TIMES`, `LAMINA_CONTOUR_TIMES` | `1`: Explore prints the stage times of each whole-cube colour range and of each map's contour lines (stderr; changes no output) | off |
| `LAMINA_MAP_TIMES` | `1`: Explore prints for each map it makes the ms of its plane and of its picture (stderr; changes no output) | off |
| `LAMINA_QT_STROKES` | `1`: Explore's contour lines are filled by Qt's painter, not by the app's own filler (slower; the same pixels, but dashed lines start their dashes afresh where they come back into the picture) | off |
| `LAMINA_CACHED_READ` | how Explore reads planes off a grid that the system holds in memory: `1` copies them, `0` maps the file (the same values) | 1 on macOS, else 0 |
| `LAMINA_HALF_SMOOTH` | `0`: Explore's 3D smoothing of 3.3 cells and more goes over every cell, not through a grid of half the cells a side (the same map to 1e-6 of each cell, 1e-5 below 3.7 cells) | on |
| `LAMINA_DIRECT_SMOOTH` | where Explore's 3D smoothing goes over every cell, it sums the neighbours up to this width in cells and uses Fourier transforms above it; `0`: always transforms (the same map to 1e-6 of each cell) | 7 on ARM (arm64), else 3.5 |
| `LAMINA_TIMING` | `1`: `./lamina voids` (and the tools that build catalogues) prints the seconds of each stage, `timing <stage> <s>` on stderr (changes no output) | off |

Test hooks, set only by the suites: `LAMINA_TEST_EXACT_R3D=1` (the exact deposit clips with r3d instead of the projection),
`LAMINA_TEST_LATTICE_TETS=1` (curved cells are cut tetrahedron by tetrahedron, not face by face),
`LAMINA_TEST_NO_WINDOW_CROP=1` (each partition keeps the whole `--grid-window`), `LAMINA_TEST_CHECK_WINDOW_CROP`,
`LAMINA_TEST_WALK`, `LAMINA_TEST_DEGREES` and `LAMINA_TEST_FX_BOUNDS` (internal consistency checks), `LAMINA_GPU_FAULT_AT`
(a simulated GPU fault), `LAMINA_KEEP_TESS_FREE` (the share of the disk `keep-tessellation` leaves free).

## Upstream

The standard program extends Cautun's DTFE public software ([github.com/MariusCautun/DTFE](https://github.com/MariusCautun/DTFE),
[ascl:1105.003](https://ascl.net/1105.003)), whose user guide describes the 2011 options. For the options of the
programs here, use their `--full-help`.
