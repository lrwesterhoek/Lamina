# Environment variables

The programs read these variables; an option on the command line beats its variable. An empty value is the same as
an unset one; a switch is off for `0`, `false`, `no` or `off` (any case) and on for anything else; a three-way switch
is automatic while unset or `auto`. The tuning variables for developers are in
[developing.md](developing.md#developer-switches); the batch drivers' variables are in [tng.md](tng.md); the
launcher's and the analysis scripts' are in [launcher.md](launcher.md).

| variable | effect | default |
|---|---|---|
| `DTFE_GPU` | the device: `1` as `--gpu`, `0` the CPU, `auto` as unset | the program's pick |
| `DTFE_RUN_MODE` | the run mode, as `--run-mode` | `balanced` |
| `DTFE_EXACT_AVERAGE` | `1` as `--exact`, `0` as `--sampled` | Exact |
| `DTFE_FACE_GRADIENT` | `1` as `--face-gradient`, `0` as `--per-tet-gradient` | the mode's |
| `DTFE_RAM_GB` | the RAM the auto-tuner plans with, in GB (it then skips the free-memory cap) | the machine's |
| `DTFE_FREE_GB` | the free memory the auto-tuner, the memory gate and the void tools see, in GB | the system's |
| `DTFE_MEM_FRACTION` | the auto-tuner's budget as a fraction of the RAM, 0.1 to 0.95 | 0.60 |
| `DTFE_MEM_BUDGET_GB` | the budget outright, in GB, still capped by the free memory less 4 GB | unset |
| `DTFE_MERGE_STAGE_GB`, `DTFE_MERGE_SPILL` | PS-DTFE: a cap on the parked partitions in GB; `1` spills them all to disk, `0` none | the free-memory rule |
| `DTFE_SPILL_MIN_GB` | the free space a spill leaves on its disk, in GB | 16, 2 in a scratch dir |
| `DTFE_SCRATCH_MIN_GB` | the smallest allocation `--scratch-dir` backs with a file, in GB | 1 |
| `DTFE_CHECKPOINT`, `DTFE_PROGRESS` | `0` writes no partition checkpoints; no progress file | on |
| `DTFE_OUTPUT_WAIT` | seconds to wait for a missing output folder before the rescue copy | 300 |
| `DTFE_SERVE_BUDGET_GB` | composite `--serve`: the memory for the resident partitions, in GB | the auto-tuner's |
| `OMP_NUM_THREADS` | the thread count, which the run mode keeps | the run mode's |
| `MallocLargeCache` | macOS: `1` keeps the allocator's cache of freed blocks | off |
| `SLURM_JOB_ID`, `PBS_JOBID` | set: the run mode defaults to `performance` | unset |
| `TMPDIR` | the rescue folder, and the merge spills without `--scratch-dir` | `/tmp` |
| `NO_COLOR`, `CLICOLOR_FORCE` | no colours; colours through a pipe too | colours on a terminal |

PS-DTFE's `--grid-window` runs load only the cells within reach of the window from a cached partition;
`DTFE_WINDOW_LOAD=0` loads every cell.
