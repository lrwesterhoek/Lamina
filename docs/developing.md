# Developing

## Layout

| Folder | Holds |
| --- | --- |
| `src/` | The C++ programs: `DTFE.cpp` and `main.cpp`, the tessellation and deposits in `CGAL_triangulation/`, partitioned runs in `dtfe/`, readers in `io/`, the memory planner in `auto_tune/` |
| `metal/` | The Metal GPU kernels (Apple Silicon) |
| `python/dtfelib/` | The Python package: loaders, the point server client, analysis |
| `python/gui/` | The PySide6 launcher; Explore is `explore*.py` |
| `src/analysis/` | `./lamina` (C++20): voids and extrema, slice stacks, coarse copies, image planes, merges |
| `python/plot/`, `python/tools/` | Figure scripts, and the void outlines Explore draws without `./lamina` |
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
check), `double`, `2d`, `gui` (the launcher), `oldpy` (every file parses under Python 3.10) and `variants` (builds
without TBB and libdeflate, the library and its demo).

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
  an idle machine (`DTFE_GPU_TIMING=1` on the GPU).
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
| `DTFE_CACHED_PARTITION_GB` | PS-DTFE `--grid-window` runs whose partitions all come from the tessellation cache: the most the memory gate books per partition in flight, in GB (the tuner's figure is a build's, far larger) | the tuner's |
| `DTFE_AUTO_MINN` | PS-DTFE: below this many particles one domain unless a split is clearly faster | 2e6 |
| `DTFE_AUTO_PTS_N`, `DTFE_AUTO_PTS_VEL_GRAD`, `DTFE_AUTO_PTS_BOXMEAN` | the points the auto-tuner budgets for, their velocity gradients, their streams over the whole box | the file's |
| `DTFE_DEPOSIT_THREADS`, `DTFE_PTS_THREADS` | threads of a partition's CPU deposit, of the point evaluation | the cores left |
| `DTFE_WALK_THREADS` | PS-DTFE GPU deposit: threads of the walk that extracts a partition's tetrahedra for the GPU (`1`: one thread; the records are the same bytes at any count) | the partition's cores |
| `DTFE_GPU_SLOTS` | PS-DTFE `--gpu-share live`: the most partitions on the GPU path at once; a partition that finds them taken deposits on the CPU | 2 |
| `DTFE_DEPOSIT_SLABS`, `DTFE_DEPOSIT_NSLABS` | PS-DTFE's CPU deposit in slabs along x (`1` forces, `0` forbids); their number | automatic |
| `DTFE_TRIANGULATION_THREADS` | forces the parallel insert with this many threads (`1`: sequential) | the rule |
| `DTFE_OVERLAP` | the look-ahead: `1` forces it, `0` forbids it | with a GPU deposit |
| `DTFE_GPU_ITEMS` | `0`: the GPU's per-tetrahedron kernels instead of the item kernels (for comparisons) | on |
| `DTFE_GPU_CHUNK`, `PS_GPU_CHUNK` | the GPU's opening chunk: standard DTFE in work items, PS-DTFE in tetrahedra | automatic |
| `DTFE_GPU_TIMING` | one timing line per GPU batch or kernel run | off |
| `DTFE_GPU_CHECKPOINT_CHUNKS`, `DTFE_GPU_PACE_RECOVER_SEC` | a grid snapshot every n GPU buffers; seconds of clean work before an escalated pace eases | ~10 s of work, 90 |
| `DTFE_CPU_PROFILE` | `1`: where PS-DTFE's CPU deposit loop spends its time, per pass and per run (changes no output) | off |
| `DTFE_WINDOW_LOAD_PROFILE` | `1`: the stage times of a `--grid-window` run's cache load | off |
| `DTFE_MASS_AUDIT` | `1`: PS-DTFE prints its deposit's mass bookkeeping per pass and per run (stderr; changes no output) | off |
| `DTFE_FACE_CHECK` | `1`: standard DTFE compares the face gradient with the per-tetrahedron one, one `FACE-CHECK` line per sub-domain | off |
| `LAMINA_FLAT_MESH` | `0`: Explore's point values reload the partitions' cached tessellations instead of mapping their flat meshes (`--flat-mesh`; the same answers) | 1 |
| `LAMINA_TIMING` | `1`: `./lamina voids` (and the tools that build catalogues) prints the seconds of each stage, `timing <stage> <s>` on stderr (changes no output) | off |

Test hooks, set only by the suites: `DTFE_TEST_EXACT_R3D=1` (the exact deposit clips with r3d instead of the projection),
`DTFE_TEST_NO_WINDOW_CROP=1` (each partition keeps the whole `--grid-window`), `DTFE_TEST_CHECK_WINDOW_CROP`,
`DTFE_TEST_WALK`, `DTFE_TEST_DEGREES` and `DTFE_TEST_FX_BOUNDS` (internal consistency checks), `DTFE_GPU_FAULT_AT`
(a simulated GPU fault).

## Upstream

The standard program extends Cautun's DTFE public software ([github.com/MariusCautun/DTFE](https://github.com/MariusCautun/DTFE),
[ascl:1105.003](https://ascl.net/1105.003)), whose user guide describes the 2011 options. For the options of the
programs here, use their `--full-help`.
