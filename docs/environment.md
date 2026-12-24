# Environment variables

The programs read these variables; an option on the command line beats its variable. An empty value is the same as
an unset one; a switch is off for `0`, `false`, `no` or `off` (any case) and on for anything else; a three-way switch
is automatic while unset or `auto`. The tuning variables for developers are in
[developing.md](developing.md#developer-switches); the batch drivers' variables are in [tng.md](tng.md); the
launcher's and the analysis scripts' are in [launcher.md](launcher.md).

Every `LAMINA_` variable was called `DTFE_` before 16 Dec 2026; the old name is still read when the new one is unset
(`DTFE_CACHE_DIR` became `LAMINA_ANALYSIS_CACHE`). The caches likewise keep using the old `~/Library/Caches/DTFE` and
`~/.config/dtfe/cache_dir` while they exist.

| variable | effect | default |
|---|---|---|
| `LAMINA_GPU` | the device: `1` as `--gpu`, `0` the CPU, `auto` as unset; `lamina zoom` and `lamina twin --code tree` read it too | the program's pick |
| `LAMINA_RUN_MODE` | the run mode, as `--run-mode` | `balanced` |
| `LAMINA_EXACT_AVERAGE` | `1` as `--exact`, `0` as `--sampled` | Exact |
| `LAMINA_FACE_GRADIENT` | `1` as `--face-gradient`, `0` as `--per-tet-gradient` | the mode's |
| `LAMINA_RAM_GB` | the RAM the auto-tuner plans with, in GB (it then skips the free-memory cap) | the machine's |
| `LAMINA_FREE_GB` | the free memory the auto-tuner, the memory gate and the void tools see, in GB (the void tools otherwise plan with 60% of the RAM, so that their block average does not change with what else is running) | the system's |
| `LAMINA_MEM_FRACTION` | the auto-tuner's budget as a fraction of the RAM, 0.1 to 0.95 | 0.60 |
| `LAMINA_MEM_BUDGET_GB` | the budget outright, in GB, still capped by the free memory less 4 GB | unset |
| `LAMINA_MERGE_STAGE_GB`, `LAMINA_MERGE_SPILL` | PS-DTFE: a cap on the parked partitions in GB; `1` spills them all to disk, `0` none | the free-memory rule |
| `LAMINA_SPILL_MIN_GB` | the free space a spill leaves on its disk, in GB | 16, 2 in a scratch dir |
| `LAMINA_SCRATCH_MIN_GB` | the smallest allocation `--scratch-dir` backs with a file, in GB | 1 |
| `LAMINA_PARTICLE_STORE_KEEP_GB` | PS-DTFE: the free space the particle store (`--particle-store`) leaves on its disk, in GB | 20 |
| `LAMINA_CHECKPOINT`, `LAMINA_PROGRESS` | `0` writes no partition checkpoints; no progress file | on |
| `LAMINA_CHECKPOINT_EVERY` | seconds between two partition checkpoints at least, and before the first one | 300 |
| `LAMINA_STD_SWEEP` | standard DTFE's Exact grids of a whole periodic box in one sweep ([running.md](running.md#standard-dtfe-in-one-sweep)): `0` never, `1` also where the memory plan says it does not fit | where it fits |
| `LAMINA_FLAT_PARTITION`, `LAMINA_MESH_DEPOSIT` | `0`: PS-DTFE's Exact runs tessellate with CGAL and cut every tetrahedron by itself, as before 23 Dec 2026 (the same grids to float rounding, several times slower) | on |
| `LAMINA_FLAT_PADDING` | PS-DTFE: the particles its own tessellation copies around a partition at first, in mean spacings; a partition that needs more gets more | 3 |
| `LAMINA_STACK_SWEEP` | `0`: `lamina stack --method exact` makes its slices in runs of a few each, as with `--window-runs` | on |
| `LAMINA_STACK_PLANES`, `LAMINA_STACK_PARTITIONS` | the planes a stack's sweep holds, and its partitions per axis | the memory's (96 to 32); about 72 particles a side |
| `LAMINA_OUTPUT_WAIT` | seconds to wait for a missing output folder before the rescue copy | 300 |
| `LAMINA_SERVE_BUDGET_GB` | composite `--serve`: the memory for the resident partitions, in GB | the auto-tuner's |
| `OMP_NUM_THREADS` | the thread count, which the run mode keeps | the run mode's |
| `MallocLargeCache` | macOS: `1` keeps the allocator's cache of freed blocks | off |
| `SLURM_JOB_ID`, `PBS_JOBID` | set: the run mode defaults to `performance` | unset |
| `SLURM_CPUS_ON_NODE`, `SLURM_MEM_PER_NODE`, `SLURM_MEM_PER_CPU` | in a Slurm job: the CPUs and memory the programs take at most (with the affinity mask and the job's cgroup limits, the smallest; `./lamina resources` shows them) | the machine's |
| `TMPDIR` | the rescue folder, the merge spills without `--scratch-dir`, and the last place an automatic particle store looks for room | `/tmp`, on Windows `%TEMP%` |
| `NO_COLOR`, `CLICOLOR_FORCE` | no colours; colours through a pipe too | colours on a terminal |

PS-DTFE's `--grid-window` runs load only the cells within reach of the window from a cached partition;
`LAMINA_WINDOW_LOAD=0` loads every cell.
