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
numbers both run snapshot 99. The scripts hand their arguments to `./lamina run ps` and `./lamina run dtfe` (and the
pipeline's to `run pipeline`), so `./lamina` must be built (`make lamina`, or `scripts/install.sh`).

```bash
LAMINA_SIM=TNG100-3-Dark scripts/run_ps_dtfe.sh 50 99
```

Both run Exact at 512^3 cells with the density, the velocity and its divergence and shear, and `--periodic`;
standard DTFE with `--padding 15`, PS-DTFE with `--ps-vertex-mass` and `--ps-caustics`. Their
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
A run that finished and wrote every file it planned is recorded in `<prefix>.manifest.json` (its program,
arguments, the stamps of its input files and each file's size and time; docs/output-files.md), beside the records
of the mean-field grids and coarse copies. A snapshot whose manifest records the very run a driver would start (the
same build of the program, the same arguments, its input files unchanged and every file as the run left them) is not
run again: the driver says *Up to date* and runs only the steps after it, each of which makes only what is missing
(the mean-field grids, the coarse copies, the void catalogue, the kept tessellation). `FORCE=1` runs it again (the
app's *Start over* tick sets it, with `LAMINA_RESUME=0`); a
killed run's checkpoint is always taken up; a dry run counts such snapshots as up to date.

Before a snapshot starts, a driver checks that its files fit. The program lists every file the run will write, at
its size (`--list-outputs`); `./lamina diskplan` adds what the steps after the run write: the mean-field grids, the
space their step stages in the temporary folder, and the coarse copies. Each disk must have room for its share, or
the snapshot is refused before it starts, with each step's share in the message. A program that lists nothing
leaves the driver's estimate from `GRID_SIZE` and `FIELDS`. The void catalogue, a kept tessellation, a resume checkpoint and
`--scratch-dir` files are not counted.

## Knobs

The drivers read these environment variables; the command-line options win where both exist.

| knob (environment) | meaning | default |
|---|---|---|
| `LAMINA_DATA_ROOT` | the folder that holds the simulations | none: required (or `-d`) |
| `LAMINA_SIM` (`-s`) | the simulation | none: required |
| `GRID_SIZE` (`-g`) | cells per axis | 512 |
| `PADDING` | the padding of each partition or thread sub-box, in mean spacings | standard 15, PS-DTFE 50 |
| `FIELDS` | the fields | density, velocity, gradient, divergence, shear and vorticity (`_a`) |
| `SCALAR_DATASET` | a per-particle dataset gridded as the scalar; adds `scalar_a` and `density_a` | unset |
| `OUTPUT_PREFIX` | the files' prefix; `run_dtfe.sh` refuses a `ps_*` prefix | `ps_output` (PS-DTFE), `output` |
| `LAMINA_GPU` (`-m`) | the device: `1` the GPU, `0` the CPU, `auto` as unset; passed on | unset: the program's pick (PS-DTFE's Exact deposit: the CPU) |
| `LAMINA_RUN_MODE` (`--run-mode`) | `gentle`, `balanced` or `performance`, handed to the program | unset: its default |
| `LAMINA_EXACT_AVERAGE` (`-e`, `--sampled`) | `1` Exact, `0` Fast | 1 |
| `SUBSAMPLES` (`-n`) | the Fast count k (k^3 points per cell); alone it selects Fast | unset: the program's own |
| `FACE_GRADIENT` | `1` passes `--face-gradient`, `0` `--per-tet-gradient`; empty: the program's route | empty |
| `GPU_SHARE` | PS-DTFE: `--gpu-share`, passed when not `auto`; a share other than `0` asks for the GPU (an Exact run stays on the CPU otherwise) | `auto` |
| `PARTITION`, `MAX_CONCURRENT` | `--partition` and `--max-concurrent` | auto-tuned |
| `THREADS` | the thread count, exported as `OMP_NUM_THREADS` | unset: the run mode's |
| `SCRATCH_DIR` | `--scratch-dir`: the full grids as files on a local disk | off |
| `SAMPLE_POINTS`, `PTS_VEL_GRAD` | a `--sample-points` file for the same run; `1` adds `--pts-vel-grad` | off, 0 |
| `TESSELLATION_CACHE` | a `--tessellation-cache` folder, made if missing | off |
| `PS_VERTEX_MASS`, `PS_CAUSTICS` | PS-DTFE: `--ps-vertex-mass`; `--ps-caustics` | 1, 1 |
| `PS_CAUSTIC_CUSPS` | PS-DTFE: `--ps-caustic-cusps`, with `PS_CAUSTICS` (the deposit then runs on the CPU) | 0 |
| `PS_STREAM_TWINS` | PS-DTFE with the face gradient: the stream-average twins written beside the mean flow's grids, any of `divergence gradient shear vorticity`, or `all`; `none` passes `--ps-no-stream-average` (no stream average deposited), else `--ps-stream-twins` | none |
| `PS_DENSITY_WEIGHTED` | PS-DTFE: the density-weighted velocity Σρv/Σρ (Hahn, Angulo & Abel 2015) and its derivatives, any of `velocity divergence shear vorticity`, or `all`: FIELDS gains `velocityRho_a` ... (`.a_velRho`, `.a_velDivRho`, `.a_velShearRho`, `.a_velVortRho`) with `--exact-extras-cpu-only`, so a GPU deposit leaves them out with a note (the derivatives also need the face gradient); a FIELDS that names one is kept as given. No other step makes them: a snapshot recorded without them is run again | none |
| `PS_STREAM_AVERAGE`, `PS_MASS_FLUX` | PS-DTFE: `0` is `PS_STREAM_TWINS=none` (the older switch); `0` passes `--ps-no-mass-flux` | 1, 1 |
| `MEAN_FIELD_GRIDS` | PS-DTFE: after a run, write the mean-field divergence, shear, vorticity and gradient of the velocity, each its own grid in the run's precision (`./lamina meanfield`: `<prefix>.a_velDivMean`, `.a_velShearMean`, `.a_velVortMean`, `.a_velGradMean`, 18 cubes of the grid, 77 GB at 1024³ float32), which Explore and the analysis read instead of computing them; a face-gradient run stores its own; `0` = not | 1 |
| `MEAN_FIELD_EXTRA` | Both drivers: the optional fields written after a run beside the default four, none by default; space- or comma-separated, or `all` (`./lamina meanfield --extra`, each its own grid in the run's precision): `potential` φ ((km/s)², `.a_phi`, from ∇²φ = 3/2 Ω_m H₀² δ / a), `qcriterion` (`.a_velQ`), `helicity` v·(∇×v) (`.a_velHelicity`), `helmholtz` (the velocity's curl-free and rotational parts `.a_velCurlFree`, `.a_velRot`), `tidal` ∂ᵢ∂ⱼ∇⁻²δ (`.a_tidal`, 6 components), `acceleration` −∇φ (`.a_accel`), `velocity_linear` −aHf∇∇⁻²δ (km/s, `.a_velLin`), `momentum` ρ/ρ̄ v (`.a_momentum`), `density_gradient` ∇δ (1/Mpc, `.a_denGrad`); Explore lists each one written. The run deposits `momentum` and `density_gradient` itself, as exact cell averages (FIELDS gains `momentum_a` / `densityGradient_a` with `--exact-extras-cpu-only`), where its exact deposit runs on the CPU (PS-DTFE's density gradient also needs the face gradient); a GPU deposit, a sampled one or a snapshot already up to date without them leaves them to `lamina meanfield`, from the grids (and taking them out of `MEAN_FIELD_EXTRA` later does not run the snapshot again) | (none) |
| `COARSE_GRIDS` | PS-DTFE: after a run of 512³ or more, write the grids' 512³ and 256³ coarse copies (`./lamina coarse`, `<snapdir>/coarse512/`, `coarse256/`) that Explore previews from; `0` = not | 1 |
| `BRICK_GRIDS` | Both drivers: after a run of 512³ or more, fast-read copies of the density and velocity grids (`./lamina bricks`, `<snapdir>/bricks/<prefix>.<suffix>`: 32³ bricks, so Explore reads any x, y or z plane in a fraction of a second; about 16 GB at 1024³ in float32), not where they would leave less than 100 GB of their disk free (the run's log says so); `all` = every grid file, `0` = not | 1 |
| `VOIDS` | after a run that wrote the density, its void catalogue beside the grids (`./lamina voids`, when built: `<prefix>.voids.h5`, the density's minima and the other fields' extrema, which Explore reads); `0` = not | 1 |
| `KEEP_TESSELLATION` | after a run, the tessellation Explore's zoom and point values load, built where the launcher looks for it (`./lamina explore keep-tessellation`: not when it is there already or when it would leave less than 100 GB of its disk free); `0` = not (the Grids tab's *Keep each snapshot's tessellation* tick) | 1 |
| `PS_MERGE` | PS-DTFE: `--ps-merge`, `index-order` or `completion-order`, always passed | `index-order` |
| `PS_LAGRANGIAN_INPUT` | PS-DTFE: the initial-positions file, passed when it exists | `combined_ics.hdf5` of the sim |
| `PS_LAGRANGIAN_PADDING` | PS-DTFE: `--ps-lagrangian-padding` | unset: the program's 8 |
| `PARALLEL_TRIANGULATION` | PS-DTFE: `1` passes `--parallel-triangulation` | 0 |
| `LAMINA_PRECISION` | `double` runs `DTFE-double` and `PS-DTFE-double` | `single` |
| `LAMINA_RESUME` | `0` starts a killed partitioned run over instead of resuming it | 1 |
| `AUTO_TUNE_REPORT` | `1`: only the auto-tuner's report per snapshot | 0 |
| `DRY_RUN` | `1`: print the commands, run nothing | 0 |
| `FORCE` | `1`: run a snapshot again although its manifest records the same run (above, *Run logs*) | 0 |
| `SPACE_CHECK` | `0` skips the free-space check (above, *Run logs*) | 1 |
| `LAMINA_BIN` | the `lamina` the scripts hand their arguments to (`run ps`, `run dtfe`, `run pipeline`); they set `LAMINA_REPO` to their checkout, whose programs it runs | `./lamina` |
| `PYTHON` | the python with h5py that `download_snapshots.sh` checks half-downloaded chunks with | `python3` |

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
| `FORCE` | `1`: ignore the freshness checks, the pipeline's and the drivers' | 0 |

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
`<snapdir>/exact_stack_<axis><nu>x<slices>/`; every window equals the full exact grid's cells. By default a run takes as
many slices as fit in 45% of the memory (and 75% of what is free at the start; about 44 slices of 4096^2 on 64 GB, at
most 128): each partition then loads once for all of them, and the stack stores one run's slices while the next run
computes. With `--favor accuracy` the slices per run change no streams or caustic pixel and almost no density
pixel (a 256^3-particle test: 5 of 1.07 billion one float32 step apart between 8 and 44 slices per run). `--grid N` (512, 1024,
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
