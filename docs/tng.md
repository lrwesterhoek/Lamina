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

## A lattice twin for curved cells

TNG starts from a glass, so its snapshots keep PS-DTFE's Delaunay cells. `./lamina twin <folder>` makes a dark-matter
run of the same box that starts from a cubic lattice, which `--ps-elements quadratic` can read. monofonIC rebuilds TNG's
initial perturbations from the box's GenIC seed (TNG300 2695896, TNG100 5463, TNG50 8458657; `--sim`), and Gadget-4
evolves them (or SWIFT, `--code swift`, or lamina's own particle-mesh code, `--code pm`: hours instead of days, with
softer halo centres; [below](#fast-twins---code-pm)). These are separate programs, found in PATH or given with `--monofonic`,
`--gadget4` and `--swift`. Without them, the command still writes their settings (`ics/monofonic.conf`,
`gadget4/param.txt`, `gadget4/outputs.txt` and the `gadget4/Config.sh` to build Gadget-4 with, or `swift/params.yml`),
`run_twin.sh` and `twin.json`, and prints the run's memory and disk estimate.

```
./lamina twin /path/to/twin300 --sim TNG300 --redshifts-of /path/to/data/TNG300/TNG300-3-Dark --snaps 33,50,99 \
    --check /path/to/data/TNG300/TNG300-3-Dark/ics/combined_ics.hdf5
```

- The app's Grids tab opens the same as a form: *Lattice twin of a TNG box...* beside its Cells row (a snapshot file
  of your own; [launcher.md](launcher.md#the-app)).
- The particle count must be even (default 624, 456 or 540 per axis, the -3 runs' rounded up or down to even):
  monofonIC's NGENIC generator reproduces N-GenIC's field only on an even grid (odd ones had 13 to 28% less
  power than TNG at 5 to 16 fundamental modes). On TNG300 with 624^3 the field
  matched TNG300-3's initial conditions to a correlation of 1.000 on large scales and 0.99 up to 32 fundamental modes;
  seed + 1 gave about 0.
- `--check` compares the twin's initial density with TNG's own IC file and stops (exit 1) when they do not match on
  the largest scales. `--ics-only` stops after the initial conditions, `--reuse-ics` keeps them.
- `gadget4/param.txt` and `swift/params.yml` name their files relative to the twin folder (Gadget-4 reads a value
  only up to its first space, so absolute paths broke in folders like `/Volumes/Samsung T7/...`): start the codes from
  there, as `run_twin.sh` and `lamina twin` do. A stopped Gadget-4 run continues from its restart files (every 2 hours,
  in `output/restartfiles`) with `lamina twin <folder> --continue` and the same options, or by hand with
  `mpirun -np N Gadget4 gadget4/param.txt 1` from the twin folder (on macOS with `OMPI_MCA_shmem=posix`, below).
- On a Slurm cluster (Snellius, Hábrók) `lamina twin` takes the job's tasks, CPUs and memory, starts Gadget-4 with
  `srun`, and stops it with restart files before the job's time limit (exit 75) for the next job to `--continue`;
  `scripts/cluster/twin_gadget4.sbatch` chains the jobs. See [cluster.md](cluster.md).
- The output redshifts come from `--redshifts` or from a TNG folder's snapshots (`--redshifts-of`, `--snaps`).
  Gadget-4 writes each output at the nearest point of its largest-timestep grid, so a snapshot's redshift can be a
  little off the one asked for (a = 0.5 came out as 0.496): its Header/Time holds the real one. The
  `#OUTPUT_NON_SYNCHRONIZED_ALLOWED` line in `gadget4/Config.sh` gives the exact times (untested).
- PS-DTFE then reads each snapshot with `--periodic --mpc-unit 1 --ps-elements quadratic --ps-lattice-ids` (written into
  `twin.json`). monofonIC numbers the lattice in N-GenIC's order, so no `--ps-lattice-tiles` is needed.
- The twin matches TNG's large-scale structure, not its haloes one by one at small scales: TNG's halo catalogues and
  merger trees do not carry over, and Gadget-4's own FoF/SUBFIND would have to make them.

### Speed settings

The defaults are the fastest settings that kept the twin about as close to a high-accuracy run as the old ones,
measured on 64^3 and 128^3 twins at the TNG300 twin's spacing (0.33 Mpc/h) on a Mac's 8 performance cores. Distance
is the rms relative difference of the PS-DTFE density (curved cells) smoothed over 1 Mpc/h at z = 0; two runs that
differ only in rounding land 0.0012 to 0.0019 apart.

| Option | Default | Old behaviour |
| --- | --- | --- |
| `--timesplit on\|off` | on: the mesh force on the largest step, the tree force on each particle's own step | off |
| `--pm-factor N\|auto` | auto: a mesh of 2x the particles per axis when even the worst-case memory leaves a quarter of the machine's free, else 1.5x when the likely use leaves 15%, else 1x | 1x |
| `--rcut` | 4.5 mesh cells (`0`: the code's own, 7.0 in Gadget-4) | 7.0 |
| `--accuracy fast\|standard\|high\|loose` | fast: ErrTolForceAcc 0.01, ErrTolIntAccuracy 0.035, MaxSizeTimestep 0.04 | standard: 0.005, 0.025, 0.025 |
| `--softening` | 1/40 of the mean particle spacing (1/20 with `--accuracy loose`) | 1/40 |
| `--ranks` | the performance cores on a Mac, else the hardware threads | the hardware threads |

| Twin | Settings | Wall time (8 cores) | Distance from `high` |
| --- | --- | --- | --- |
| 128^3 | old (no split, 1x mesh, standard) | about 61 min | |
| 128^3 | new, 2x mesh | 32 min | 0.0044 |
| 128^3 | new, 1x mesh | 34 min | 0.0075 |
| 128^3 | `high` (split, 2x mesh) | 117 min | 0 |
| 64^3 | old | 8.4 min | 0.0042 |
| 64^3 | new, 2x / 1.5x / 1x mesh | 2.9 / 3.0 / 3.3 min | 0.0032 / 0.0029 / 0.0069 |

Looser Gadget-4 runs of the 128^3 twin, for a run that would take too long (the same distance from `high`; FoF haloes of 20
particles and more against `high`'s; the power at the smallest scales against `high`'s):

| Settings | Wall time (8 cores) | Distance | FoF haloes, ratio | Small-scale power |
| --- | --- | --- | --- | --- |
| defaults (`fast`) | 32 min | 0.0044 | 0.993 | 1% low |
| `--softening 0.05` | 25 min | 0.0042 | 1.017 | 3% low |
| `--accuracy loose` (ErrTolForceAcc 0.02, ErrTolIntAccuracy 0.07, MaxSizeTimestep 0.08, softening 1/20) | 15 min | 0.0060 | 1.010 | 4% low |
| `--accuracy loose --softening 0.1` | 10 min | 0.0057 | 1.019 | 9% low |

- Each change alone at 64^3: the time split 1.21x faster, the 2x mesh another 1.34x, RCUT 4.5 another 1.33x, the
  fast tolerances 1.97x on the old settings. Gadget-4's LEAN option changed nothing (same particles, same time);
  HIERARCHICAL_GRAVITY needs `TREEPM_NOTIMESPLIT`; FMM was slower; 10 ranks on a Mac's 8 + 2 cores ran 29% slower.
- `--zstart` stays 127, as TNG. Later starts with 3LPT (`--zstart 49` picks it) ran 13% (z = 49) and 22% (z = 24)
  faster, but raised the multi-stream volume at z = 0 from 42.6% to 43.7% and 44.6% and the 20 to 40 particle FoF
  haloes by 7%, so the twin would no longer match TNG's own start.
- Memory: Gadget-4 held 208 bytes a particle with its gravity tree, plus about 0.35 GB a rank; the mesh (about 12
  bytes a cell) comes while the tree is freed. The 624^3 TNG300 twin needs about 54 GB, so `auto` gives it the 1.5x
  mesh on a 64 GB Mac. Gadget-4 must be rebuilt with the `gadget4/Config.sh` written for each mesh size. `lamina twin`
  warns when the open programs leave less memory free than that (quit them first: the run would swap for days).
- On macOS, Open MPI keeps Gadget-4's memory pool (an MPI shared-memory window) in a file on the disk, so a large run
  would write its working memory there; `lamina twin` and run_twin.sh set `OMPI_MCA_shmem=posix`, which keeps it in
  RAM (Gadget-4 runs the same). That way has 128 names for its memory segments, and a run that is killed keeps its
  names until the Mac restarts: once too few are free, `lamina twin` uses the disk file after all (when the disk has
  room) and says so, and a restart frees them.
- Disk: about 7.8 GB a 624^3 snapshot, plus Gadget-4's restart files, written every 2 hours with the previous set
  kept as a backup: two sets of roughly the particles' memory (an estimate: 20 to 25 GB a set at 624^3).
- SWIFT (`--code swift`, `swift/params.yml`): on the Mac it took 1.6x as long as Gadget-4 with the old settings, and
  its density differed from Gadget-4's high-accuracy run by 0.039 (0.017 with a 2x mesh), so Gadget-4 stays the
  default. run_twin.sh adds the per-particle masses SWIFT's reader needs to the ICs (`lamina twin --swift-ics FILE`
  does it by hand). Lamina reads SWIFT snapshots (box, scale factor and cosmology from SWIFT's header, velocities
  converted to Gadget's convention), with the same PS-DTFE flags.
- Cost of the full twin: the 625^3 initial conditions took 19 s and 12 GB. Scaled from 128^3, the 624^3 run to
  z = 0 should take roughly 3 to 6 days on 8 cores with the defaults (the old settings about twice that). Measured on
  a 64 GB Mac (1.5x mesh, the memory nearly full): z = 127 to 35.6 in 6.5 hours, 93% of it in the tree force
  (202 tree interactions a particle; 89 with a 2x mesh), which put z = 0 at 6 to 10 days. `--code pm` (below) is the
  fast way.

### Fast twins: `--code pm`

`--code pm` evolves the twin inside lamina with a particle-mesh code instead of Gadget-4: one mesh force a step,
80 steps from the start to the last output (`--pm-steps`), with FastPM's step factors (Feng et al. 2016), which keep
the linear growth exact however few the steps. There is no tree, so forces below a few mesh cells are softened: haloes
come out less dense in their centres (the power at the smallest scales 23 to 63% low), while voids, walls, filaments
and the multi-stream volume follow Gadget-4 closely. It needs no other program: the 624^3 TNG300 twin took 95
minutes on a 64 GB Mac (83 steps with its 9 outputs, 60 to 69 s a step with the 3x mesh, 34.8 GB; 6.8 GB a snapshot),
against 6 to 10 days for Gadget-4.

Measured against Gadget-4's high-accuracy runs of the same 64^3 and 128^3 twins (the TNG300 twin's spacing, z = 0;
density: PS-DTFE curved cells, rms relative difference smoothed over 1 Mpc/h; FoF haloes of 20 particles and more):

| Run | Density difference (64^3 / 128^3) | Multi-stream volume | FoF haloes, ratio | 128^3 on 8 cores |
| --- | --- | --- | --- | --- |
| Gadget-4 high | 0 | 42.49% / 40.56% | 1 | 7007 s |
| Gadget-4 fast (its defaults) | 0.0032 / 0.0044 | 42.41% / 40.46% | 0.985 / 0.993 | 1925 s |
| pm (defaults: 3x mesh, mesh moved each step, 80 steps) | 0.0075 / 0.0080 | 42.48% / 40.64% | 0.911 / 0.913 | 31 s |
| pm, 160 steps | 0.0073 / 0.0074 | 42.47% / 40.57% | 0.944 / 0.914 | 57 s |
| pm, 40 steps | 0.0085 / 0.0106 | 42.60% / 40.86% | 0.918 / 0.921 | 16 s |
| pm, mesh fixed on the lattice (`--pm-offset 0`), 40 steps | 0.0126 / 0.0135 | 42.96% / 41.00% | 0.931 / 0.921 | 16 s |
| pm, 2x mesh, mesh moved each step, 40 steps | 0.0106 / 0.0124 | 40.31% / 38.51% | 0.750 / 0.745 | 6 s |

- More steps than 160 change nothing (320: 0.0073 / 0.0074), and a 4x mesh raises the multi-stream volume by 3 points:
  what is left is the missing tree force.
- A long run writes its state every 30 minutes (`--restart-minutes`; `pm/restart.hdf5`, 24 bytes a particle: 5.8 GB at
  624^3, twice that while one replaces the other) and removes it at the end. After a power cut, a Ctrl-C or a batch
  job's time limit, `lamina twin <folder> --code pm --continue` with the same `--sim` goes on from it with the settings
  of the stopped run. A new run in that folder is refused while the file is there.
- On a Mac `lamina twin` keeps the computer awake while it runs (a closed lid still puts it to sleep), and warns when it
  starts on the battery.
- The mesh is a whole multiple of the particles per axis (`--pm-factor 1`, `2` or `3`; auto: 3x when it fits in 60%
  of the memory, with one mesh if two do not fit, else 2x): 1.5x or 2.5x meshes beat against the particle lattice
  (the multi-stream volume of a 64^3 twin rose 5 to 7 points). The 2x mesh loses a quarter of the small haloes.
- The mesh moves by a new quasi-random fraction of a cell every step (`--pm-offset -1`; a number fixes it): with the
  lattice sites on mesh nodes, the cloud-in-cell weights of sites that have moved less than a cell weaken the force
  (a plane wave grew 3% too slowly in position, 6% in velocity); moving the mesh averages that out.
- Until a = 0.1 the force uses only the modes inside the particle lattice's Nyquist cube: on a finer mesh the nearly
  regular lattice aliases into spurious forces (on a 64^3 lattice with tiny displacements the force correlated 0.78
  with the true one on a 2x mesh, 0.998 with the cut).
- No window deconvolution: dividing by the cloud-in-cell windows amplified the lattice's aliased modes. Forces from
  4-point differences of the potential (2 transforms a step instead of 6) ran 2.5x faster but raised the multi-stream
  volume by 2 points, so the force comes from i k in Fourier space.
- Memory: 36 bytes a particle plus 4 bytes a mesh cell per mesh (two meshes when they fit: 4 transforms a step
  instead of 6). The 624^3 twin: 3x mesh (1872^3) with one mesh, 35.6 GB, 61 s a step on a Mac's 10 cores (83% in
  the transforms); 2x with two meshes, 24.9 GB, 14 s a step.
- Checks: a plane wave on a 32^3 lattice follows the Zel'dovich solution to z = 0 within 0.3% in its growth.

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
