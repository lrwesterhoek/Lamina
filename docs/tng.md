# IllustrisTNG: drivers, pipeline and slice stacks

For IllustrisTNG snapshots, the scripts work in the folder that holds your simulations, which you name once
(`export LAMINA_DATA_ROOT=/path/to/simulations`, or `-d DIR` for one simulation's folder), and each run names its
simulation (`-s`, `--sim` or `LAMINA_SIM`). A simulation lives in `$LAMINA_DATA_ROOT/TNG100/TNG100-3-Dark/` or
`$LAMINA_DATA_ROOT/TNG100-3-Dark/`; each snapshot is a folder `snapdir_NNN` with the merged `combined_NNN.hdf5` and,
after a run, the outputs `ps_output.*` (PS-DTFE) or `output.*` (standard DTFE) beside their `.runlog`.

## Where runs go

Every other run lies beside the TNG box it belongs to, in the same shape, so Explore finds it by itself:

| Run | Folder under the data root |
| --- | --- |
| TNG | `TNG300/TNG300-3-Dark/snapdir_099/` |
| A twin (`lamina twin`) | `TNG300/TNG300-twin-624/snapdir_099/` |
| A 1 Gpc box | `Gpc/Gpc-910/snapdir_099/` |
| A cluster zoom (`lamina zoom`) | `TNG300/TNG300-twin-624-zoom-halo1-4x/snapdir_099/` |
| A box of a set (`lamina box-set`) | `TNG300/TNG300-box-set-624/box-1001/snapdir_099/` |
| Quijote (`lamina quijote`) | `Quijote/Quijote-fiducial-0/snapdir_099/` |
| Snapshots of your own (the Grids tab) | `Custom/` |

The app offers these folders by default; `lamina twin` and `lamina box-set` take the folder you give them.

- `snapdir_NNN` has the number of TNG's snapshot at that redshift, so 099 is today in every run and 050 is z = 1. Outputs
  past today are 100, 101 and so on. A run whose output redshifts do not match TNG's one to one (within 3% in 1 + z) keeps
  its own numbers. The particles stay in the run's `output/snapshot_NNN.hdf5` with the run's own numbers.
- Each output has `<prefix>.gui.json` beside it, which names its snapshot, box, redshift and cells. Lengths, gradients and
  the box are in Mpc, as in TNG's outputs.
- `./lamina runs grids <run>` makes the grids of a twin's, zoom's or box's snapshots there, with the PS-DTFE options its
  `twin.json` or `zoom.json` gives, and skips the snapshots that have them (`--snapshots N...`, `--name ps_output512`,
  `--dry-run`; other options go to PS-DTFE). `./lamina runs place <snapshot>` prints the output name a script of your own
  should give to PS-DTFE, and `--settings` writes the `.gui.json`.
- `./lamina runs list` lists the grids of every run by kind of simulation, box, particles, redshift and grid (`--json` for
  a script).

```bash
./lamina runs list --root /path/to/simulations
./lamina runs grids /path/to/simulations/TNG300/TNG300-twin-624 -g 1024
```

## Download and merge

`scripts/download_snapshots.sh` fetches the raw chunks with a TNG API key (the file `~/.tng_api_key`, which the app's
Setup writes, `TNG_API_KEY` or `-k KEY`); without snapshot numbers it fetches a ladder of 19 snapshots, and `-c`
(`--groupcats`), `-t` (`--trees`) and `-i` (`--ics`) fetch the group catalogues, the merger trees and the initial
conditions. `./lamina merge` merges the chunks into one h-free file per snapshot (`--ics` writes `combined_ics.hdf5`,
the initial positions PS-DTFE reads; `--add-fields` adds the per-particle datasets to an older file; `--verify`
compares a file with its chunks; `--delete-chunks` removes chunks only after they verify).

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
leaves the driver's estimate from `GRID_SIZE` and `FIELDS`. The void catalogue, a kept tessellation, a resume checkpoint,
`--scratch-dir` files and a particle store (which looks for room itself) are not counted.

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
| `PARTICLE_STORE` | PS-DTFE: `--particle-store`, passed when not `auto`: `off`, or the local folder that holds the particles of a run too large for the memory | `auto` |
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
| `VOIDS` | after a run that wrote the density, its void catalogue beside the grids (`./lamina voids`, when built: `<prefix>.voids_gatenone.h5`, the density's minima and the other fields' extrema, which Explore reads); `0` = not | 1 |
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
evolves them (or SWIFT, `--code swift`, or lamina's own codes: particle-mesh, `--code pm`, hours instead of days with
softer halo centres, [below](#fast-twins---code-pm); or tree and mesh, `--code tree`, haloes resolved,
[below](#haloes-resolved---code-tree)). monofonIC, Gadget-4 and SWIFT are separate programs, found in PATH or given with `--monofonic`,
`--gadget4` and `--swift`. Without them, the command still writes their settings (`ics/monofonic.conf`,
`gadget4/param.txt`, `gadget4/outputs.txt` and the `gadget4/Config.sh` to build Gadget-4 with, or `swift/params.yml`),
`run_twin.sh` and `twin.json`, and prints the run's memory and disk estimate.

```
./lamina twin /path/to/twin300 --sim TNG300 --redshifts-of /path/to/data/TNG300/TNG300-3-Dark --snaps 33,50,99 \
    --check /path/to/data/TNG300/TNG300-3-Dark/ics/combined_ics.hdf5
```

- The app has the same as a window: *Twin of a TNG Box…* in its Simulations menu
  ([launcher.md](launcher.md#simulations-of-your-own)).
- `--plan` says the memory and the disk the run needs and writes nothing.
- The particle count must be even (default 624, 456 or 540 per axis, the -3 runs' rounded up or down to even):
  monofonIC's NGENIC generator reproduces N-GenIC's field only on an even grid (odd ones had 13 to 28% less
  power than TNG at 5 to 16 fundamental modes). On TNG300 with 624^3 the field
  matched TNG300-3's initial conditions to a correlation of 1.000 on large scales and 0.99 up to 32 fundamental modes;
  seed + 1 gave about 0.
- `--check` compares the twin's initial density with TNG's own IC file and stops (exit 1) when they do not match on
  the largest scales. `--ics-only` stops after the initial conditions, `--reuse-ics` keeps them.
- A folder that holds a twin's snapshots is refused, except with `--continue` (a run that stopped), with `--reuse-ics`
  (the same twin once more; its snapshots are kept as `snapshot_NNN.hdf5.earlier` until the new run is done) and with
  `--ics-only` (its own initial conditions again, for example for a zoom after they were deleted; its settings and
  snapshots stay). So is a folder in which a twin, a zoom or a set of boxes is running at that moment, also one that
  `run_twin.sh` started: two programs would write the same files.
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
- `./lamina runs grids <folder> -g 1024` then runs PS-DTFE on each snapshot with the options in `twin.json` (curved
  cells: `--periodic --ps-elements quadratic --ps-lattice-ids`), into the twin's `snapdir_NNN/`
  ([where runs go](#where-runs-go)). monofonIC numbers the lattice in N-GenIC's order, so no `--ps-lattice-tiles` is needed.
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
minutes on a 64 GB Mac (83 steps with its 9 outputs, 60 to 69 s a step with the 3x mesh), against 6 to 10 days for
Gadget-4. That was the first version, with FFTW, as are the pm times in the table below; the present force is 4 times
faster, 6 until a = 0.1 (Speed, below), which makes it about half an hour (an estimate).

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
  624^3, twice that while one replaces the other) and removes it at the end. On a disk without room for two, the old one
  stays with a warning, and makes room for the new one only when the run stops at a time limit. After a power cut, a Ctrl-C or a batch
  job's time limit, `lamina twin <folder> --code pm --continue` with the same `--sim` goes on from it with the settings
  of the stopped run. A new run in that folder is refused while the file is there.
- On a Mac `lamina twin` keeps the computer awake while it runs (a closed lid still puts it to sleep), and warns when it
  starts on the battery.
- The mesh is a whole multiple of the particles per axis (`--pm-factor 1`, `2` or `3`; auto: 3x when it fits in 65%
  of the memory, else 2x, or 1x if that is too large as well): 1.5x or 2.5x meshes beat against the particle lattice
  (the multi-stream volume of a 64^3 twin rose 5 to 7 points). The 2x mesh loses a quarter of the small haloes.
- The mesh moves by a new quasi-random fraction of a cell every step (`--pm-offset -1`; a number fixes it): with the
  lattice sites on mesh nodes, the cloud-in-cell weights of sites that have moved less than a cell weaken the force
  (a plane wave grew 3% too slowly in position, 6% in velocity); moving the mesh averages that out.
- Until a = 0.1 the force uses only the modes inside the particle lattice's Nyquist cube: on a finer mesh the nearly
  regular lattice aliases into spurious forces (on a 64^3 lattice with tiny displacements the force correlated 0.78
  with the true one on a 2x mesh, 0.998 with the cut).
- No window deconvolution: dividing by the cloud-in-cell windows amplified the lattice's aliased modes. Kept to the
  modes the particles sample, one window brings the density of a 2x mesh 35 to 40% closer to a 4x mesh's, but it
  raises the multi-stream volume of a 128^3 box from 38.2% to 45.1%, past the 3x mesh's 40.2% (Gadget-4: 40.6%), and
  two windows to 53.5%. Forces from
  4-point differences of the potential (2 transforms a step instead of 4) raised the multi-stream
  volume by 2 points, so the force comes from i k in Fourier space.
- Memory: 24 bytes a particle (its displacement and momentum: the force of each axis goes straight into the momentum),
  4 bytes a mesh cell, and 0.2 to 0.5 GB of buffers (more with many threads: 2 GB at 128). The 624^3 twin takes 32.5 GB
  with the 3x mesh (1872^3), 13.9 GB with the 2x mesh.
- Speed: one force a step, on one mesh, slab by slab (`src/analysis/pm_force.cc`): one deposit and the work of 4
  transforms of the whole mesh, with transforms of its own (`batch_fft.cc`: many lines at once in the CPU's vector
  registers). Homebrew's FFTW for Apple Silicon is built without vector instructions; one core of an M1 Max transforms
  1872 points 4.7 times faster here. Until a = 0.1 only the modes in use are transformed. One force on 312^3 particles
  with a 936^3 mesh, M1 Max, 10 threads: 1.7 s (0.12 the deposit, 1.34 the transforms, 0.24 the interpolation) and 1.0 s
  until a = 0.1, against 6.4 s for the first version on one mesh (FFTW, three deposits a step). A whole run of 910^3
  particles with a 1820^3 mesh there: 80 steps in 28 minutes, 10 to 12 s a step until a = 0.1, 18 to 24 s after it. A
  128^3 run on 4 cloud cores: 17 s, against 67 with the first version on two meshes. The snapshots have the same bits
  whatever the number of threads.
- Snapshots are compact: positions rounded to a thousandth of the particle spacing (the power of two below it; each
  dataset's `RoundedTo` holds the step), velocities to 1/16 km/s, and both compressed with HDF5's own shuffle and
  deflate filters, which every HDF5 reader opens. That takes 12 to 12.5 bytes a particle (3 GB at 624^3) instead of 28.
  The initial conditions are compressed too, with positions to float32's own step at the box's size and velocities to
  1/64 km/s (not those `run_twin.sh` makes: it keeps monofonIC's file). `--full-snapshots` writes plain float32 as
  before; a continued run keeps to its twin's choice.
- Checks: a plane wave on a 32^3 lattice follows the Zel'dovich solution to z = 0 within 0.3% in its growth, and on to
  a = 5.

#### A gigaparsec box: `--sim Gpc`

TNG-Cluster takes its 352 clusters from a box of 680 Mpc/h, 1 Gpc across. `--sim Gpc` is a box of that size with a seed
of its own (680910; `--seed` gives another), run with `--code pm` unless another code is given. TNG-Cluster's seed is
not public, so its clusters are not in it.

| `--particles` | A particle | Mesh on a 64 GB Mac | Solver | Disk: initial conditions, each snapshot | PS-DTFE, 1024^3 |
| --- | --- | --- | --- | --- | --- |
| 624 (default) | 1.6e11 Msun | 3x | 33 GB, about 25 minutes (estimated) | 3 GB, 3 GB | 45 GB |
| 910 | 5.3e10 Msun | 2x | 44 GB, 28 minutes | 9.4 GB (30 while they are made), 9.4 GB | 48 GB, 33 minutes |

```
./lamina twin /path/to/gpc910 --sim Gpc --particles 910 --redshifts 1,0
```

- The 910^3 box fits because no list of particles is ever held: the solver keeps 24 bytes a particle, and PS-DTFE reads
  the snapshot straight onto the lattice (another 24 bytes; [running.md](running.md#curved-cells-on-the-particle-lattice)).
- Its mesh is 2x the particles, not 3x (a 2730^3 mesh is 81 GB). On a 128^3 box that lowers the multi-stream volume at
  z = 0 by 2 points (38.2% against 40.2%), changes the density by 4.4, 1.3 and 0.4% (rms) at 1, 2 and 4 particle
  spacings, and loses a quarter of the smallest haloes. Voids of 6 Mpc and more do not feel it.
- Quit the large programs first. The initial conditions need about 37 GB for a minute (monofonIC, 49 bytes a cell).

#### Past today, and continuing a run

Output redshifts below 0 lie in the future: z = 1/a - 1, so -0.5 is a = 2 (11 billion years from now) and -0.8 is
a = 5 (27 billion years). With `--continue`, `--code pm` goes on from the last snapshot in `output/` to the redshifts
after it, with the steps of the run that made it, so a finished twin gets its future without starting over (a run that
was stopped goes on from its restart file instead, see `--restart-minutes`):

```
./lamina twin /path/to/twin300 --sim TNG300 --code pm --continue --redshifts=-0.333333,-0.5,-0.666667
```

- After z = 0 the steps are uniform in log a, as long as the last step before it (`--pm-steps` 80: 76 steps to a = 3).
  The new snapshots take the next numbers, and `twin.json` lists the outputs of both runs.
- Growth stops: dark energy leaves the linear fluctuations 26% larger at a = 2, 33% at a = 3 and at most 40% ever.
- Haloes keep their physical size while the box grows, so in comoving units they shrink as 1/a, and the mesh does not:
  past a = 3 a halo falls below the mesh cells and dissolves slowly. Voids are far larger than the mesh.
- Gadget-4 and SWIFT take redshifts below 0 too (`TimeMax`, `a_end`).
- For the voids 80 steps to z = 0 are enough: a 128^3 TNG300-like twin gone on to a = 2, 3 and 5 at 80 and 320 steps has
  the same density to 0.03% at 1 Mpc/h, and 4x mesh cells instead of 3x change it by 0.1% (40 steps: 0.6%).

#### Which voids survive: `lamina basins`

`lamina basins` follows the voids of one snapshot into others by their particles, forwards or backwards in time:

```
./lamina basins /path/to/grids/snapdir_{008,009,010} -o basins.h5 --ref-snap 008 --smooth-mpc 5
```

- A void is a watershed basin of the density smoothed at `--smooth-mpc` whose minimum is underdense. Its core is the
  particles within one smoothing length of the minimum (`--core`), and its heir in another snapshot is the basin that
  holds most of them.
- Of the voids with the same heir, the one that brings it the most matter lives on (it grows or shrinks, by the comoving
  volume of the basin); the others merged into it. A void is crushed when the density where its core went is no longer
  below the mean, or its core matter fills less volume than before.
- The outputs are snapshot folders (`combined_NNN.hdf5` and a density grid of any size). TNG's own snapshots work as well
  as a twin's: the particles are matched by ID, in any order in the files.
- `lamina fate` answers the same question for the void catalogue's spheres, which overlap at z = 0; the basins do not.
- The table also has the age of the universe at each snapshot, the shares of the voids that merged or were crushed (all,
  and in bins of the void's size and of the density contrast around it at three smoothing lengths, with binomial errors)
  and the same slab of the density at every snapshot. `python3 python/plot/plot_void_basins.py --table basins.h5 --out
  figures` draws them, one figure per question; without `--table` it makes the table too (`--sim`, `--snaps`).

### Haloes resolved: `--code tree`

`--code tree` evolves the twin inside lamina too, with a tree and a mesh: the mesh gives the smooth part of gravity, an
octree the force between particles closer than 3 spacings, and each particle takes time steps of its own. Haloes come
out as Gadget-4 makes them, down to the softening, and it needs no program besides monofonIC. It is slower than
`--code pm`, so it is for boxes up to about 300^3 particles, or a box whose clusters matter; `lamina zoom`
([below](#zoom-simulations-lamina-zoom)) uses the same solver for one cluster of a large box. On Apple silicon the GPU
makes the tree's forces (`LAMINA_GPU=0`: the processor); they are as accurate as the processor's, and a GPU that fails
on the way leaves the rest of the run to the processor.

```bash
./lamina twin /path/to/twin50 --sim TNG50 --particles 270 --redshifts 1,0.5,0 --code tree
```

Against Gadget-4's high-accuracy run of the same 64^3 twin at z = 0 (as in the table of
[Fast twins](#fast-twins---code-pm); the power in the lowest quarter,
the second quarter and the upper half of the wave numbers up to the lattice's Nyquist one):

| Run | Density difference | Multi-stream volume | FoF haloes of 20 / 80 / 320 particles, ratio | Power, difference | Time |
| --- | --- | --- | --- | --- | --- |
| Gadget-4 high | 0 | 42.49% | 1 | 0 | 718 s on 8 Mac cores |
| Gadget-4 fast (its defaults) | 0.0032 | 42.41% | 0.985 / 0.946 / 0.962 | -0.3% / -0.2% / 0.0% | 173 s on 8 Mac cores |
| tree (defaults) | 0.0024 | 42.68% | 1.010 / 0.968 / 1.038 | -0.1% / +0.1% / +0.7% | 69 s on 4 cloud cores |

With 128^3 particles (42 Mpc/h, the same spacing) the default run took under 13 minutes on 4 cloud cores. Its power is within
0.2% of the high-accuracy run's in all three ranges (Gadget-4's defaults: 0.3 to 1.0%), it has 1.004, 0.992 and 0.975
times as many haloes above 20, 80 and 320 particles (0.993, 0.984, 0.962), its density differs by 0.0029 (0.0044) and its
multi-stream volume is 40.75% (40.46%; the high-accuracy run: 40.56%).

- `--accuracy fast` (the default), `standard` and `high` are Gadget-4's tolerances above (force error, step size, largest
  step), `--softening` is 1/40 of the particle spacing, and `--pm-factor` takes a mesh of 2x the particles per axis when
  130 bytes a particle (210 with a GPU) and the mesh (8 bytes a cell) fit in 75% of the memory, else 1.5x or 1x.
- `--w0`, `--wa`, `--no-dark-energy`, `--invert` and redshifts below 0 are as with `--code pm`; the snapshots are plain, 28
  bytes a particle.
- The state goes to `tree/restart.hdf5` every 30 minutes (`--restart-minutes`; 56 bytes a particle) and with every output,
  and is removed at the end. After a power cut, a Ctrl-C or a batch job's time limit the same command with `--continue`
  goes on from it, and refuses other settings.
- The forces of a clustered box differ from the exact ones (an Ewald sum) by 0.05% in the median and 0.5% at the 99th
  percentile with the `standard` tolerances (`tests/treepm_force_check.sh`).

### Many boxes: `lamina box-set`

One box holds few of the largest voids. `lamina box-set` makes a set of boxes of one size with different seeds, takes
each through the twin, PS-DTFE (curved cells) and the void finder, one after the other, and combines their voids, with
errors from the scatter between the boxes:

```
./lamina box-set /path/to/set --boxes 8 --plan          # the memory and the disk it needs
./lamina box-set /path/to/set --boxes 8 --redshifts 1,0
```

- `--sim` (TNG300, TNG100, TNG50 or Gpc: the size and particle count; TNG300 unless given) or `--box` and `--particles`;
  `--first-seed` (1001, the others count up) or `--seeds`; `--smooth-mpc` the voids' smoothing lengths (5.91 Mpc);
  `--grid` the density grid (1024).
- Only one box's grids are on the disk at a time. `--keep` says what stays of each box: `snapshots` (default: the
  particles, 3 GB a redshift at 624^3, and the tables), `tables` (a few MB), `grids` or `all`. A box's seed makes the
  rest again. The set keeps to its last `--keep`; a smaller one, given later, also removes the files of the boxes that
  are done. The set stops before a box that would leave less than `--min-free-gb` (20) free. `--restart-minutes 0` leaves
  the solver's restart files out: a 624^3 box at one redshift then needs 9.8 GB while it runs on a 512^3 grid, not 17.7.
- Every step that is done is skipped: the same command goes on after a stop, and a larger `--boxes` adds boxes. A
  set's settings are fixed by its first run (`set.json`), and its mesh by the first box; others are refused, with the
  ones that differ, and so is a `box-<seed>` folder that holds another simulation.
- `combined/zZ_sS.h5` holds each redshift's and smoothing length's combined tables
  ([output-files.md](output-files.md#box-sets)); `--combine` makes them again from the boxes that are done. The Plots
  tab's *Voids of a box set* draws them, or `python/plot/plot_box_set.py --set /path/to/set`.
- The app has the same as a window: *Set of Boxes…* in its Simulations menu.

### Other dark energy: `--w0`, `--wa`, `--no-dark-energy`

A twin can start from the same initial conditions and expand differently: `--w0` and `--wa` set the dark energy's
equation of state, w(a) = w0 + wa (1 - a) (with `--code pm`, `tree` or `swift`), and `--no-dark-energy` leaves it out,
with no curvature in its place (`--code pm` or `tree`): an Einstein-de Sitter universe with the same matter, whose H today is 37.6
km/s/Mpc.

```bash
./lamina twin /path/to/twin300-w07 --sim TNG300 --redshifts 1,0.5,0 --code pm --w0 -0.7
```

- Omega_m, h, the box and the initial conditions stay the Lambda twin's (copy or link its `ics/ics.hdf5` and pass
  `--reuse-ics`), so every void and halo has its counterpart, and the clustering today differs: `lamina twin` prints
  the run's own sigma_8 (w0 = -0.7: 0.731; w0 = -1.3: 0.865; no dark energy: 1.040; w0 = -0.803, wa = -0.72, the fit
  to DESI, CMB and supernova data of DES-Dovekie: 0.818) and writes it in `twin.json` (`sigma_8_run`).
- For each output it prints the redshift at which the Lambda twin has the same linear growth: comparing there separates
  what dark energy does through the amount of clustering from what it does beyond it.
- Dark energy acts through the expansion rate and the growth factors only (it does not cluster itself), and radiation
  is left out as in the Lambda runs. `w0 + wa` stops at -0.4: above it dark energy would slow the growth before the start.
- The snapshot headers carry `DarkEnergyW0`, `DarkEnergyWa`, `Sigma8` and, without dark energy, `OmegaCurvature` = 0; the
  void profiles, `population`, `spectrum`, `veldiv`, the mean-field tools and Explore's flow lines take H(z), the growth
  and sigma_8 from them. `tidal-torque` refuses such a snapshot; Halofit stays the w = -1 fit.

### A mirror universe: `--invert` and `lamina anti-halos`

`--invert` makes the twin's mirror: the same random field with its sign flipped (monofonIC's `DoInversion`; Pontzen et
al. 2016), so every void starts as the overdensity that collapses into a cluster, and every cluster as a void. Give it
the twin's own options and a folder of its own; `--check` then expects the opposite of TNG's field, and `--reuse-ics`
refuses initial conditions of the other sign.

```bash
./lamina twin /path/to/twin300 --sim TNG300 --code pm --redshifts 9,3,1,0
./lamina twin /path/to/mirror300 --sim TNG300 --code pm --redshifts 9,3,1,0 --invert
./lamina anti-halos /path/to/twin300 /path/to/mirror300 -o anti_halos.h5 [--voids twin300/grids/z0.voids_gatenone.h5]
python3 python/plot/plot_anti_halos.py --twin /path/to/twin300 --mirror /path/to/mirror300 --out figures
```

- `anti-halos` finds the mirror's friends-of-friends haloes (`--link 0.2`, `--min-particles 100`) and follows the same
  particles (the same lattice sites) into the twin, where they fill a void: the anti-halo. Its volume is the part of the
  box nearer to its particles than to any other, sampled at one random point in each cell of a grid (`--grid`, the
  particles per axis). Swap the two folders to get the twin's clusters and the mirror's voids. The two are compared
  at the last time that both have, so a twin that went on past z = 0 can stay as it is.
- Shapes are the ellipsoids with the same second moments as the anti-halo's region, the halo's particles and the
  Lagrangian patch (the particles' lattice sites), for haloes of `--shape-particles` (300) or more. `|cos|` between two
  axes has a median of 0.5 for unrelated directions.
- From the twin's earliest snapshot (z >= 3) the tool fits the strain of each patch: the direction in which it first
  expands most in the twin is the one in which the mirror first contracts most. In a 256^3 pair with TNG300's seed the
  void's long axis and the halo's short axis both follow it (median `|cos|` 0.83 to 0.94), so a void and the cluster of
  the same matter are elongated at right angles.
- The other snapshots of the two folders at the same redshifts give the same particles' history (volume, axes, turning;
  `--no-history` skips it) and the correlation of the two density fields per wave number: -1 while the growth is linear.
  Two runs that do not anticorrelate at the largest scales are refused.
- `--voids` (a catalogue of the twin's density grid: `lamina voids <grids> --box-mpc 302.63 --periodic`) finds the
  anti-halo that holds each void's minimum, beside the volume the anti-haloes fill (random points), and the share of the
  anti-haloes of each mass that hold a minimum and a catalogued void. It also gives the anti-halo that shares most with
  the sphere of R_v (Jaccard index, matched when each is the other's best and above `--min-jaccard 0.2`), beside the
  same catalogue moved at random `--n-random` times.
- Two warnings from that pair (z = 0, the catalogue's 5.9 Mpc smoothing): the ellipsoid's directions match the
  anti-halo's only for voids larger than about 2.5 smoothing lengths (for smaller ones the long axis points across it),
  and a catalogue made with `--gate ellipsoid` leaves out most of the largest voids (of the anti-haloes above 4e14 Msun
  96% hold an underdense minimum, 29% a void of that catalogue): the default gate keeps them.
- A halo's collapse at a linear contrast of 1.686 makes its anti-halo a spherical void of 0.32 times the mean density
  and 1.47 times its Lagrangian radius: the dashed lines in the figures.
- Memory: both runs' positions, a label a grid point, and two meshes of the particles per axis (`--mesh`) for the
  correlation; history snapshots are read one pair at a time.

### Zoom simulations: `lamina zoom`

A twin of a large box holds massive clusters but few particles in each. `lamina zoom` simulates one of them again with
2, 4 or 8 times the particles per axis (8, 64 or 512 times the mass resolution) and leaves the rest of the box in
particles that grow with the distance, so the cluster still feels its surroundings. It needs a finished twin with its
initial conditions, and nothing else: the region, the initial conditions and the N-body run are built in.

```bash
./lamina zoom /path/to/twin1gpc --list
./lamina zoom /path/to/twin1gpc --halo 1 --write-only
./lamina zoom /path/to/twin1gpc --halo 1 --redshifts 1,0.5,0
./lamina zoom /path/to/twin1gpc-zoom-halo1-4x --report
```

- `--list` finds the clusters of the twin's snapshot closest to z = 0 (`--snapshot N` for another): friends-of-friends
  groups at 0.2 spacings, their centres and M200c. `--halo N` takes one of the list, `--mass M` the one closest to a
  mass in Msun, and `--at x,y,z --radius R` any other place, a void or a filament.
- The region is the lattice sites of all particles that end within 5 R200c (`--trace`, or `--radius` in Mpc/h), with two
  sites around them. Around it come shells of particles 2, 4, ... times larger, each at least 6 of its own sides thick.
  `--write-only` says how many particles and how much memory that takes.
- The initial conditions keep the twin's waves exactly (interpolated between its sites with the lattice's own waves) and
  add the smaller ones the finer particles can hold, with the twin's linear power (`--zoom-seed` picks other ones). They
  hold the finest particles as `PartType1`, larger ones as types 2 to 5, and each particle's lattice site
  (`LatticeCoordinates`).
- The run is a tree and mesh solver: the mesh gives the smooth part of gravity and an octree the rest, with time steps for
  each particle (`--mesh`, and `--softening`, 1/60 of each particle's own spacing). It writes a restart file every
  `--restart-minutes` (30), and `--continue` goes on from it. `--code gadget4` writes Gadget-4's settings instead.
- `--report` (also at the end of a run) sets the cluster beside the twin's: mass, radius, density profile and how close
  larger particles come, in `cluster.json` too. Results hold inside the nearest larger particle. At another redshift
  (`--snapshot N`) it follows the cluster's matter back, and compares with the twin's snapshot of that time if it has one.
  `python3 python/plot/plot_zoom.py <zoom folder>` draws both profiles; `--map` adds a map of the cluster's density, the
  mean along the line of sight through the window, which PS-DTFE makes on 2048 cells a side (`--cells`; its option
  `--ps-map`, see [running.md](running.md)), and `--twin-map` the twin's own map of the same place (PS-DTFE on the whole
  twin).
- `PS-DTFE` and `DTFE` read all the particle types of such a snapshot by themselves, and PS-DTFE takes the lattice sites
  in it as its Lagrangian positions. `zoom.json` has the options for a window around the cluster (`ps_dtfe`), and
  `./lamina runs grids <zoom folder>` runs PS-DTFE in that window. Without `--out` the zoom's folder is made beside its
  twin: `<twin>-zoom-halo1-4x`. Curved
  cells (`--ps-elements quadratic`) and `--ps-lattice-ids` need one full lattice and refuse a zoom.
- The tools that read a `snapdir_NNN` folder (`lamina run`, `plane`) take their unit of length and mean density from TNG's
  one-mass snapshots: give a zoom to `PS-DTFE`, `DTFE` or `lamina stack --combined FILE --mpc-unit 1` instead.

Measured on a 1.8e14 Msun cluster of a 42 Mpc/h box (64^3 particles, refined 2x) against the whole box with 128^3
particles and the same small waves: M200c is 0.996 and M500c 1.011 times the whole box's, the mass within 0.2 to 5 Mpc/h of
the centre agrees to 1.4%, and the centre lies 0.012 Mpc/h away. The nearest larger particle is at 5.3 R200c. The zoom
has 0.44 million particles and took 5.4 minutes on 4 cloud cores, the whole box 2.1 million and about 40. The cluster of
the 64^3 twin itself has 0.958 times the whole box's M200c.

A massive one: the heaviest cluster of a 200 Mpc/h box (128^3 particles of 4.8e11 Msun, `--code pm`), refined 4x, has 1.21
million particles of 7.5e9 Msun in the region and 2.2 million larger ones, and took 31 minutes on 4 cloud cores and 0.7 GB:

| Cluster at z = 0 | M200c [Msun] | M500c [Msun] | particles inside R200c |
| --- | --- | --- | --- |
| `--code pm` twin | 1.56e15 | 0.82e15 | 3225 |
| the same twin with `--code tree` | 1.73e15 | 1.14e15 | 3580 |
| `lamina zoom --refine 4` | 1.81e15 | 1.09e15 | 239,682 |

R200c is 2.57 Mpc, the centre lies 0.22 Mpc from the twin's, and the nearest larger particle is at 4.1 R200c.

On a Mac (M1 Max, 64 GB) the heaviest cluster of the 624^3 twin (205 Mpc/h), refined 2x, takes 24 minutes with the GPU and
3 hours without: 11.6 million particles of 5.6e8 Msun in the region and 4.9 million larger ones, 10,400 substeps. The two
runs' M200c (1.53e15 Msun, 2.7 million particles) agree to 0.1%, their M500c to 0.2%.

- Clusters come out lighter in a `--code pm` twin than in the zoom, whose centre is not softened by a mesh: the list is right
  for choosing a cluster, and the zoom gives its mass.
- PS-DTFE triangulates the exact lattice of a zoom about 3 times slower than displaced particles (24 against 7 seconds for 0.44
  million on one thread); the tessellation cache keeps it for the next grid.

## Slice stacks

`./lamina stack` evaluates the pipeline's image plane at many positions along an axis: `--slices` planes of `--nu` pixels across the box (or a `--range` and `--window` of it), one request per
slice to the query server (the composite server with its tessellation cache and flat meshes, the TNG runs'
`--ps-vertex-mass`, initial positions and `--padding 50`). It writes float32 stacks (`density`, `streams`, `caustic` by default; `velocity`,
`dispTrace`, `velDiv` on request) to `<snapdir>/pointeval_stack_<axis><nu>x<slices>/` and marks each slice in `done.u8`
once it is on the disk, so a stopped run continues where it was. `--estimate` prints the points, disk and memory first;
`--max-slices 3` times a few slices and prints the ETA. `dtfelib.pointstack.PointStack` reads a stack (slices, the plane
across them, thick-slab means) and `python/plot/plot_pointeval_stack.py` draws them or a fly-through movie. A finished
stack with a density gets its void catalogue at the end (`voids_gatenone.h5` in the stack folder, `./lamina voids`;
`--no-voids` skips it).

`--method exact` stores each pixel's exact cell average instead (the Exact deposit of the `_a` grids over a virtual
`nu x nv x slices` grid, so the slabs tile the volume), into `<snapdir>/exact_stack_<axis><nu>x<slices>/`. The density,
the stream counts and the caustic classes come from one PS-DTFE run (`--ps-stack`) that sweeps the box along the axis: it
holds 32 to 96 planes in memory, tessellates each partition when the sweep reaches it, cuts every tetrahedron once and
writes a plane as soon as nothing that still comes can reach it, tens of times faster than the window runs below. The slices
equal a full exact grid's to float rounding (densities a few parts in 1e7 at most), the counts and classes are its own. A
sweep neither reads nor writes the tessellation cache, so Explore's first exact zoom afterwards builds it.

The other fields, `--favor speed`, a `--partition` or a `--slices-per-run` of your own, and `--window-runs`
(or `LAMINA_STACK_SWEEP=0`) take PS-DTFE runs of a few slices each instead, with
`--grid-window` over the tessellation cache, skipping the partitions that never reach them; so does a stack for whose
planes the memory is too small. Every window equals the full exact grid's cells. By default a run takes as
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
