# IllustrisTNG: drivers, pipeline and slice stacks

For IllustrisTNG snapshots, the scripts work in the folder that holds your simulations, which you name once
(`export LAMINA_DATA_ROOT=/path/to/simulations`, or `-d DIR` for one simulation's folder), and each run names its
simulation (`-s`, `--sim` or `LAMINA_SIM`). A simulation lives in `$LAMINA_DATA_ROOT/TNG100/TNG100-3-Dark/` or
`$LAMINA_DATA_ROOT/TNG100-3-Dark/`; each snapshot is a folder `snapdir_NNN` with the merged `combined_NNN.hdf5` and,
after a run, the outputs `ps_output.*` (PS-DTFE) or `output.*` (standard DTFE) beside their `.runlog`.

## Download and merge

`scripts/download_snapshots.sh` fetches the raw chunks with a TNG API key (`-k KEY`,
`TNG_API_KEY` or a file `~/.tng_api_key`); without snapshot numbers it fetches a ladder of 19 snapshots, and `-c`
(`--groupcats`), `-t` (`--trees`) and `-i` (`--ics`) fetch the group catalogues, the merger trees and the initial
conditions. `./lamina merge` merges the chunks into one h-free file per snapshot (`--ics` writes
`combined_ics.hdf5`, the initial positions PS-DTFE reads; `--add-fields` adds the per-particle datasets to an older
file; `--verify` compares a file with its chunks; `--delete-chunks` removes chunks only after they verify).

```bash
LAMINA_SIM=TNG100-3-Dark scripts/download_snapshots.sh 50 99
```

```bash
./lamina merge --sim-dir /path/to/data/TNG100/TNG100-3-Dark --snaps 50 99
```

## Run an estimator

`scripts/run_ps_dtfe.sh` runs PS-DTFE, `scripts/run_dtfe.sh` standard DTFE; with no snapshot
numbers both run snapshot 99.

```bash
LAMINA_SIM=TNG100-3-Dark scripts/run_ps_dtfe.sh 50 99
```

Both run Exact at 512^3 cells with the density, the velocity and its divergence and shear, `--periodic` and
`--lambda-th 0.3`; standard DTFE with `--padding 15`, PS-DTFE with `--ps-vertex-mass` and `--ps-caustics`. Their
options are `-d DIR`, `-s SIM`, `-g N` (`--grid`), `-n K` (`--subsamples`), `-m` (`--gpu`), `-e` (`--exact`) or
`--sampled`, `--run-mode MODE` and `-h` (`--help`). `SCALAR_DATASET=Potential` grids a per-particle dataset as the
scalar field (`<prefix>.a_scalar`); give such a run its own `OUTPUT_PREFIX` (for PS-DTFE starting with `ps_`).

## The pipeline

`scripts/run_ps_pipeline.sh` runs `run_ps_dtfe.sh` over every snapshot of every simulation in
`SIMS` and evaluates a full-box image plane per snapshot. It skips a snapshot whose outputs are newer than its inputs
and whose run log shows the same settings; `FORCE=1` recomputes everything.

```bash
SIMS=all scripts/run_ps_pipeline.sh
```

## Run logs

A driver writes `<prefix>.runlog.partial` while the program runs and renames it to `<prefix>.runlog`
on success or `<prefix>.runlog.failed` on a failure, so `.runlog` always belongs to the grids on disk. After a
successful rerun, the earlier run's files that this one did not write move to `<prefix>.superseded/<date_time>/`;
nothing is deleted. A driver holds `<prefix>.runlog.lock` while it runs a snapshot and refuses a second driver on it.

## Knobs

The drivers read these environment variables; the command-line options win where both exist.

| knob (environment) | meaning | default |
|---|---|---|
| `LAMINA_DATA_ROOT` | the folder that holds the simulations | none: required (or `-d`) |
| `LAMINA_SIM` (`-s`) | the simulation | none: required |
| `GRID_SIZE` (`-g`) | cells per axis | 512 |
| `PADDING` | the padding of each partition or thread sub-box, in mean spacings | standard 15, PS-DTFE 50 |
| `FIELDS` | the fields | density, velocity, divergence and shear (`_a`) |
| `SCALAR_DATASET` | a per-particle dataset gridded as the scalar; adds `scalar_a` and `density_a` | unset |
| `OUTPUT_PREFIX` | the files' prefix; `run_dtfe.sh` refuses a `ps_*` prefix | `ps_output` (PS-DTFE), `output` |
| `LAMBDA_TH` | the T-web and V-web threshold (`--lambda-th`) | 0.3 |
| `LAMINA_GPU` (`-m`) | the device: `1` the GPU, `0` the CPU, `auto` as unset; passed on | unset: the program's pick |
| `LAMINA_RUN_MODE` (`--run-mode`) | `gentle`, `balanced` or `performance`, handed to the program | unset: its default |
| `LAMINA_EXACT_AVERAGE` (`-e`, `--sampled`) | `1` Exact, `0` Fast | 1 |
| `SUBSAMPLES` (`-n`) | the Fast count k (k^3 points per cell); alone it selects Fast | unset: the program's own |
| `FACE_GRADIENT` | `1` passes `--face-gradient`, `0` `--per-tet-gradient`; empty: the program's route | empty |
| `GPU_SHARE` | PS-DTFE: `--gpu-share`, passed when not `auto` | `auto` |
| `PARTITION`, `MAX_CONCURRENT` | `--partition` and `--max-concurrent` | auto-tuned |
| `THREADS` | the thread count, exported as `OMP_NUM_THREADS` | unset: the run mode's |
| `SCRATCH_DIR` | `--scratch-dir`: the full grids as files on a local disk | off |
| `SAMPLE_POINTS`, `PTS_VEL_GRAD` | a `--sample-points` file for the same run; `1` adds `--pts-vel-grad` | off, 0 |
| `TESSELLATION_CACHE` | a `--tessellation-cache` folder, made if missing | off |
| `PS_VERTEX_MASS`, `PS_CAUSTICS` | PS-DTFE: `--ps-vertex-mass`; `--ps-caustics` | 1, 1 |
| `PS_CAUSTIC_CUSPS` | PS-DTFE: `--ps-caustic-cusps`, with `PS_CAUSTICS` (the deposit then runs on the CPU) | 0 |
| `PS_STREAM_AVERAGE`, `PS_MASS_FLUX` | PS-DTFE: `0` passes `--ps-no-stream-average`; `0` passes `--ps-no-mass-flux` | 1, 1 |
| `COARSE_GRIDS` | PS-DTFE: after a run of 512³ or more, write the grids' 512³ and 256³ coarse copies (`./lamina coarse`, `<snapdir>/coarse512/`, `coarse256/`) that Explore previews from; `0` = not | 1 |
| `VOIDS` | after a run that wrote the density, its void catalogue beside the grids (`./lamina voids`, when built: `<prefix>.voids.h5`, the density's minima and the other fields' extrema, which Explore reads); `0` = not | 1 |
| `PS_MERGE` | PS-DTFE: `--ps-merge`, `index-order` or `completion-order`, always passed | `index-order` |
| `PS_LAGRANGIAN_INPUT` | PS-DTFE: the initial-positions file, passed when it exists | `combined_ics.hdf5` of the sim |
| `PS_LAGRANGIAN_PADDING` | PS-DTFE: `--ps-lagrangian-padding` | unset: the program's 8 |
| `PARALLEL_TRIANGULATION` | PS-DTFE: `1` passes `--parallel-triangulation` | 0 |
| `LAMINA_PRECISION` | `double` runs `DTFE-double` and `PS-DTFE-double` | `single` |
| `LAMINA_RESUME` | `0` starts a killed partitioned run over instead of resuming it | 1 |
| `AUTO_TUNE_REPORT` | `1`: only the auto-tuner's report per snapshot | 0 |
| `DRY_RUN` | `1`: print the commands, run nothing | 0 |
| `SPACE_CHECK` | `0` skips the free-space check | 1 |
| `LAMINA_RUN`, `LAMINA_BIN` | the batch runs through `./lamina run ps`, `run dtfe` or `run pipeline` (the rewrite's drivers: the same options, knobs and logs) when `./lamina` is built; `0` runs the scripts' bash steps instead, `1` refuses to run without lamina; `LAMINA_BIN` names another `lamina` | unset, `./lamina` |
| `PYTHON` | the python with numpy and h5py that the scripts run | the first `python3` that imports both |

The pipeline adds its own knobs and hands the others on to `run_ps_dtfe.sh`:

| pipeline knob | meaning | default |
|---|---|---|
| `SIMS` | the simulations, or `all` | none: required |
| `SNAPS` | only these snapshot numbers | every snapshot on disk |
| `NU` | image-plane pixels across the box | 8192 |
| `AXIS`, `CENTER` | the plane's orientation and its position along the axis | z, the box centre |
| `PLANES`, `THICKNESS` | sampling planes across a slab of this thickness in Mpc | 1, 2 |
| `SUPERSAMPLE` | K x K sub-samples per pixel | 1 |
| `PLANE_WINDOW` | `u0 u1 v0 v1` in Mpc: image only that part of the plane | the whole plane |
| `PTS_VEL_GRAD` | `1`: the velocity gradient at every point too | 1 |
| `FORCE` | `1`: ignore the freshness checks | 0 |

## Slice stacks

`./lamina stack` evaluates the pipeline's image plane at many positions along an axis: `--slices` planes of `--nu` pixels across the box (or a `--range` and `--window` of it), one request per
slice to the query server (the composite server with its tessellation cache and flat meshes, the TNG runs'
`--ps-vertex-mass`, initial positions and `--padding 50`). It writes float32 stacks (`density`, `streams`, `caustic` by default; `velocity`,
`dispTrace`, `velDiv` on request) to `<snapdir>/pointeval_stack_<axis><nu>x<slices>/` and marks each slice in `done.u8`
once it is on the disk, so a stopped run continues where it was. `--estimate` prints the points, disk and memory first;
`--max-slices 3` times a few slices and prints the ETA. `dtfelib.pointstack.PointStack` reads a stack (slices, the plane
across them, thick-slab means) and `python/plot/plot_pointeval_stack.py` draws them or a fly-through movie. A finished
stack with a density gets its void catalogue at the end (`voids.h5` in the stack folder, `./lamina voids`; `--no-voids`
skips it).

`--method exact` stores each pixel's exact cell average instead (the Exact deposit of the `_a` grids over a virtual
`nu x nv x slices` grid, so the slabs tile the volume): PS-DTFE runs `--slices-per-run` slices at a time with
`--grid-window` over the same tessellation cache, skipping the partitions that never reach them, into
`<snapdir>/exact_stack_<axis><nu>x<slices>/`; every window equals the full exact grid's cells. `--grid N` (512, 1024,
2048, 4096 or any size) sets the pixels and the slices of an `N^3` grid of the box at once. `--favor accuracy` (the
default) keeps every partition on the CPU, the field exact to the output's rounding, and is the quicker one on the TNG
boxes; `--favor speed` deposits part of the partitions on the GPU of a GPU build (`--gpu-share 0.4`), which moves the
field by about 3e-5 rms. Explore shows a stack like a grid, along any axis. A plane across the stack's own axis reads
one value of every row of every slice; `./lamina columns <stack folder>` writes each field's column copy
once (`<file>.cols`, as big as the field) so those planes are one contiguous read.

```bash
LAMINA_SIM=TNG100-3-Dark ./lamina stack --snap 99 --nu 4096 --slices 512
LAMINA_SIM=TNG100-3-Dark ./lamina stack --snap 99 --method exact --nu 4096 --slices 1024
LAMINA_SIM=TNG100-3-Dark ./lamina stack --snap 99 --method exact --grid 2048 --favor speed
python3 python/plot/plot_pointeval_stack.py '<data root>/TNG100/TNG100-3-Dark/snapdir_099/pointeval_stack_z4096x512' --slice 255
./lamina columns '<data root>/TNG100/TNG100-3-Dark/snapdir_099/exact_stack_z4096x1024'
```
