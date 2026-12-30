# Environment variables

The programs read these variables; an option on the command line beats its variable. An empty value is the same as
an unset one; a switch is off for `0`, `false`, `no` or `off` (any case) and on for anything else; a three-way switch
is automatic while unset or `auto`. The variables for developers are in
[developing.md](developing.md#developer-switches), the batch drivers' in [tng.md](tng.md#knobs).

Memory in GB is counted as the computer counts it, 64 on a Mac with 64 GB (2^30 bytes); disks and files as the Finder
shows them (10^9 bytes). Free memory is what can be had at once: on macOS all but the apps', wired and compressed
memory of Activity Monitor, on Linux `MemAvailable`.

The older names that start with `DTFE_` are still read when the `LAMINA_` one is unset (`DTFE_CACHE_DIR` for
`LAMINA_ANALYSIS_CACHE`). The older cache folders `~/Library/Caches/DTFE` and `~/.config/dtfe/cache_dir` are used while they
exist.

## The programs

| variable | effect | default |
|---|---|---|
| `LAMINA_GPU` | `lamina zoom` and `lamina dmo --code tree`: `0` makes the tree's forces on the CPU, `1` warns where there is no GPU for them | the GPU, where there is one |
| `LAMINA_RUN_MODE` | the run mode, as `--run-mode` | `balanced` |
| `LAMINA_VERBOSE` | the log, as `--verbose`: `1` short, `2` every step, `3` everything; `lamina stack`, `dmo`, `zoom` and `box-set` show every step from `2` on | short on the screen, everything in a run's log file |
| `LAMINA_EXACT_AVERAGE` | `1` as `--exact`, `0` as `--sampled` | Exact |
| `LAMINA_FACE_GRADIENT` | `1` as `--face-gradient`, `0` as `--per-tet-gradient` | the mode's |
| `LAMINA_RAM_GB` | the RAM the auto-tuner plans with, in GB (it then skips the free-memory cap) | the computer's |
| `LAMINA_FREE_DISK_GB` | the free disk space that `lamina`, the app and the programs' copies of their grids see, in GB (tests) | the disk's |
| `LAMINA_FREE_GB` | the free memory every program and the app see, in GB (the void tools otherwise plan with 60% of the RAM, so that their block average does not change with what else is running) | the system's |
| `LAMINA_MEM_FRACTION` | the auto-tuner's budget as a fraction of the RAM, 0.1 to 0.95 | 0.60 |
| `LAMINA_MEM_BUDGET_GB` | the budget outright, in GB, still capped by the free memory less 4 GB | unset |
| `LAMINA_MERGE_STAGE_GB`, `LAMINA_MERGE_SPILL` | PS-DTFE: a cap on the parked partitions in GB; `1` spills them all to disk, `0` none | the free-memory rule |
| `LAMINA_SPILL_MIN_GB` | the free space a spill leaves on its disk, in GB | 16, 2 in a scratch dir |
| `LAMINA_SCRATCH_MIN_GB` | the smallest allocation `--scratch-dir` backs with a file, in GB | 1 |
| `LAMINA_PARTICLE_STORE_KEEP_GB` | the free space the particle store (`--particle-store`) leaves on its disk, in GB | 20 |
| `LAMINA_CHECKPOINT`, `LAMINA_PROGRESS` | `0` writes no partition checkpoints; no progress file | on |
| `LAMINA_CHECKPOINT_EVERY` | seconds between two partition checkpoints at least, and before the first one | 300 |
| `LAMINA_STD_SWEEP` | standard DTFE's grids of a whole periodic box in one sweep ([running.md](running.md#standard-dtfe-in-one-sweep)): `0` never, `1` also where the memory plan says it does not fit | where it fits |
| `LAMINA_PS_SWEEP` | PS-DTFE's Exact grids in one sweep of the box ([running.md](running.md#phase-space-dtfe-in-one-sweep)): `0` never, `1` also where it does not fit the memory budget | where it fits |
| `LAMINA_FLAT_PARTITION`, `LAMINA_MESH_DEPOSIT` | `0`: PS-DTFE's Exact runs tessellate with CGAL and cut every tetrahedron by itself (the same grids to float rounding, several times slower) | on |
| `LAMINA_FLAT_PADDING` | PS-DTFE: the particles its own tessellation copies around a partition at first, in mean spacings; a partition that needs more gets more | 3, with `--flat-mesh` or `--sample-points` 4 |
| `LAMINA_STACK_SWEEP` | `0`: `lamina stack --method exact` makes its slices in runs of a few each, as with `--window-runs` | on |
| `LAMINA_STACK_PLANES`, `LAMINA_STACK_PARTITIONS` | the planes a sweep of PS-DTFE holds (a stack, a whole grid), and its partitions per axis. A grid's sweep takes at least 16 planes, 24 with the velocity's gradients | what the memory holds, about 96, or all of a small grid; about 72 particles a side, for a grid's sweep about 45 along x and 90 across, with `--flat-mesh` those of the kept copies or about 84 |
| `LAMINA_OUTPUT_WAIT` | seconds to wait for a missing output folder before the rescue copy | 300 |
| `LAMINA_SERVE_BUDGET_GB` | composite `--serve`: the memory for the resident partitions, in GB | the auto-tuner's |
| `OMP_NUM_THREADS` | the thread count, which the run mode keeps | the run mode's |
| `MallocLargeCache` | macOS: `1` keeps the allocator's cache of freed blocks | off |
| `SLURM_JOB_ID`, `PBS_JOBID` | set: the run mode defaults to `performance` | unset |
| `SLURM_CPUS_ON_NODE`, `SLURM_MEM_PER_NODE`, `SLURM_MEM_PER_CPU` | in a Slurm job: the CPUs and memory the programs take at most (with the affinity mask and the job's cgroup limits, the smallest; `./lamina resources` shows them) | the computer's |
| `TMPDIR` | the rescue folder, the merge spills without `--scratch-dir`, and the last place an automatic particle store looks for room | `/tmp`, on Windows `%TEMP%` |
| `NO_COLOR`, `CLICOLOR_FORCE` | no colours; colours through a pipe too | colours on a terminal |

## The app and the figures

| variable | effect | default |
|---|---|---|
| `LAMINA_FIGURES_ROOT` | the folder for the figures; one chosen in the app's Settings comes first | `python/figures` |
| `LAMINA_ANALYSIS_CACHE` | the analysis cache's folder; while it is set, the app's Settings show it and cannot change it | the one chosen in Settings, else `python/cache` |
| `LAMINA_CACHE_DIR` | the folder for what `lamina` and Explore keep (void catalogues and tables, flow grids, caustic skeletons, colour ranges) | `~/Library/Caches/lamina`, on Linux `~/.cache/lamina` |
| `LAMINA_SMOOTH_MPC` | the voids' smoothing in Mpc | 10 cells of a 512³ grid |
| `LAMINA_VOID_GATE` | `ellipsoid` leaves the largest voids out of the void samples ([which](output-files.md#the-void-catalogue)) | `none` |
| `LAMINA_FIGURE_FONTS` | a folder with DejaVu Sans and Serif for the app's figures, when neither the system nor matplotlib has them | |
| `LAMINA_BIN_DIR` | the folder that holds the programs, for `dtfelib.Estimator` | the repository, then `PATH` |
| `LAMINA_PY_RAM_GB`, `LAMINA_PY_LOAD_FRAC` | the RAM `FieldSet.load` sees, in GB; the share of it one grid may take before it is memory-mapped | detected, 0.5 |
| `LAMINA_FATE_CHUNK` | the particles a read of `plot_void_fate.py` and `plot_void_tracking.py --link particles` | 8000000 |
| `LAMINA_GUI_CUBE_GB` | the memory in GB for the grids Explore keeps (all it keeps together: at most 60% of the memory) | half the memory, at least 1.5 |
| `LAMINA_ZOOM_KEEP_GB` | the memory in GB for the zooms you can go back to and the nested zoom's squares | an eighth of the memory |
| `LAMINA_FLOW_CACHE_GB` | the disk space in GB for the flow lines' velocity grids; `0`: none | 5 |
