# IllustrisTNG: drivers, pipeline and slice stacks

For IllustrisTNG snapshots, the scripts work in the folder that holds your simulations, which you name once
(`export LAMINA_DATA_ROOT=/path/to/simulations`, or `-d DIR` for one simulation's folder), and each run names its
simulation (`-s`, `--sim` or `LAMINA_SIM`). A simulation lives in `$LAMINA_DATA_ROOT/TNG100/TNG100-3-Dark/` or
`$LAMINA_DATA_ROOT/TNG100-3-Dark/`; each snapshot is a folder `snapdir_NNN` with the merged `combined_NNN.hdf5` and,
after a run, the outputs `ps_output.*` (PS-DTFE) or `output.*` (standard DTFE) beside their `.runlog`.

## Where runs go

Every other run lies beside the TNG box it belongs to, in the same shape, so Explore finds it by itself:

| Run | Folder under the data folder |
| --- | --- |
| TNG | `TNG300/TNG300-3-Dark/snapdir_099/` |
| A dark-matter-only (DMO) run (`lamina dmo`) | `TNG300/TNG300-DMO-624/snapdir_099/` |
| A 1 Gpc box | `Gpc/Gpc-910/snapdir_099/` |
| A cluster zoom (`lamina zoom`) | `TNG300/TNG300-DMO-624-zoom-halo1-4x/snapdir_099/` |
| A box of a set (`lamina box-set`) | `TNG300/TNG300-box-set-624/box-1001/snapdir_099/` |
| Quijote (`lamina quijote`) | `Quijote/Quijote-fiducial-0/snapdir_099/` |
| Files of your own (the Grids tab) | `Own files/` (`Custom/` where only that is there) |

The app offers these folders by default; `lamina dmo` and `lamina box-set` take the folder you give them.

- `snapdir_NNN` has the number of TNG's snapshot at that redshift, so 099 is today in every run and 050 is z = 1. Outputs
  past today are 100, 101 and so on. A run whose output redshifts do not match TNG's one to one (within 3% in 1 + z) keeps
  its own numbers. The particles stay in the run's `output/snapshot_NNN.hdf5` with the run's own numbers.
- Each output has `<prefix>.gui.json` beside it, which names its snapshot, box, redshift and cells. Lengths, gradients and
  the box are in Mpc, as in TNG's outputs.
- `./lamina runs grids <run>` makes the grids of a DMO run's, zoom's or box's snapshots there, with the PS-DTFE options
  its `dmo.json` or `zoom.json` gives, and skips the snapshots that have them (`--snapshots N...`, `--name
  ps_output512`, `--dry-run`; other options go to PS-DTFE). Grids of an earlier snapshot in its place (another redshift,
  size or date in the `.gui.json`) are made again, and the void catalogues and mean-field grids made from them move to
  `<prefix>.superseded/`. Where that cannot be told (a run copied with new dates, no `.gui.json`) they are kept and a
  line says so. It stops when the grids there have another grid size, window or cells than asked for: `--force` makes
  them again, `--name` keeps both. `./lamina runs place <snapshot>` prints the output name a script of your own should
  give to PS-DTFE, and `--settings` writes the `.gui.json`.
- `./lamina runs list` lists the grids of every run by kind of simulation, box, particles, redshift and grid (`--json` for
  a script).

```bash
./lamina runs list --root /path/to/simulations
./lamina runs grids /path/to/simulations/TNG300/TNG300-DMO-624 -g 1024
```

## Download and merge

`scripts/download_snapshots.sh` fetches the raw chunks with a TNG API key (the file `~/.tng_api_key`, which the app's
Settings write, `TNG_API_KEY` or `-k KEY`); without snapshot numbers it fetches a ladder of 19 snapshots, and `-c`
(`--groupcats`), `-t` (`--trees`) and `-i` (`--ics`) fetch the group catalogues, the merger trees and the initial
conditions. `-f` (`--tng-fields`) fetches the columns behind [TNG's own fields](#tngs-own-fields) of the snapshots named, which
need no merge. `./lamina merge` merges the chunks into one h-free file per snapshot (`--ics` writes `combined_ics.hdf5`,
the initial positions PS-DTFE reads; `--add-fields` adds the per-particle datasets to an older file; `--verify`
compares a file with its chunks; `--delete-chunks` removes chunks only after they verify, and keeps those of a snapshot
with gas, stars or black holes, which the merged file does not carry, unless `--drop-other-types` is given; `--trees`
merges only when the chunks' numbers have no gap).

```bash
LAMINA_SIM=TNG100-3-Dark scripts/download_snapshots.sh 50 99
```

```bash
./lamina merge --sim-dir /path/to/data/TNG100/TNG100-3-Dark --snaps 50 99
```

## TNG's own fields

`./lamina tng-fields <output>` writes what TNG itself gives for each particle and gas cell as grids beside an output's own,
which Explore lists like any other field:

| File | Field | Holds |
|---|---|---|
| `.a_tngPhi` | TNG's potential φ | (km/s)², of all the matter in the run (of a -Dark run the dark matter alone); the box's mean is taken off, as in Lamina's own potential |
| `.a_tngVelDisp` | TNG's velocity dispersion | (km/s)², the square of `SubfindVelDisp`: the spread, over three axes, of the 64 dark matter particles nearest to each |
| `.a_gasDen` | gas density | over the gas's mean density |
| `.a_gasTemp` | gas temperature | K, by mass; star-forming gas counts as 10^4 K, a convention: its energy is that of TNG's equation of state (TNG's own maps take 10^3 K) |
| `.a_gasMetal` | gas metallicity | the metals' share of the mass over the Sun's (0.0127), by mass |
| `.a_gasB` | magnetic field | µG, physical, the root of the mean square over the cell's volume |

- Gas: TNG's gas cells are the Voronoi cells of their points. Each cell of the grid is sampled at `--samples` points a side
  (four between two gas cells on average, unless given), each sample belongs to the nearest gas cell, and a gas cell's mass is
  shared among its samples. A gas cell without a sample goes whole into the grid cell it is in, so the mass is exact.
- A thick slice, the coarse copies and the 3D view average the temperature and the metallicity by the gas's mass (with `.a_gasDen`
  beside them, else over the volume), the other fields over the volume.
- Potential and dispersion are known at the dark matter particles: they are linear in the Delaunay tetrahedra between these
  and averaged exactly over each cell, as standard DTFE's velocity.
- TNG measures its dispersion over 64 particles, however far apart these are. At a fifth of the mean density their sphere has a
  radius of 1 Mpc in TNG100-3 and a quarter of that in TNG100-1, and the void's own outflow across it counts as dispersion.
  PS-DTFE's `dispersion` is that of the streams in one cell of the grid: near 0 where there is one, as only the flow across the
  cell is left.
- The columns come from the merged file (a -Dark run's full snapshots hold the potential and the dispersion already: nothing
  to download), from the whole chunks while they are there, or from `snapdir_NNN/columns/`, which
  `scripts/download_snapshots.sh --tng-fields` fills with only the columns needed: the gas, and in a full snapshot the
  potential and the dispersion, whose particles' positions come from the merged file. A snapshot whose columns are there is
  skipped, and a stopped download goes on with what is missing.
- `./lamina merge --delete-chunks --drop-other-types` deletes the gas with the chunks: its columns are then fetched apart. In
  the app, tick *TNG's own fields* on the Data tab, which downloads them only where they are missing.
- The potential, the dispersion and the magnetic field exist in TNG's 20 full snapshots
  (2 3 4 6 8 11 13 17 21 25 33 40 50 59 67 72 78 84 91 99). A mini snapshot in between has the other gas fields, that of a
  -Dark run none.
- Their profiles around the voids, beside the output's own `dispersion` or `potential`: `python3
  python/plot/plot_void_profiles.py --fields tng_dispersion dispersion gas_temperature`
  ([what it measures](output-files.md#the-void-catalogue)), or *Fields* of *Void profiles* in the app.
- Grids made of the same files with the same samples are kept (`--force` writes them again); `--fields gas_density,gas_temperature` picks.
  `TNG_FIELDS=all` (or the names; *TNG's own fields* under *More* on the Grids tab) has the run scripts write them after a run,
  and *Make missing files…* on the Runs tab those whose columns are there.

```bash
LAMINA_SIM=TNG100-3 scripts/download_snapshots.sh --tng-fields 99
./lamina tng-fields /path/to/data/TNG100/TNG100-3/snapdir_099/ps_output
```

## Run an estimator

`scripts/run_ps_dtfe.sh` runs PS-DTFE, `scripts/run_dtfe.sh` standard DTFE; with no snapshot
numbers both run snapshot 99. The scripts hand their arguments to `./lamina run ps` and `./lamina run dtfe` (and the
pipeline's to `run pipeline`), so `./lamina` must be built (`make lamina`, or `scripts/install.sh`).

```bash
LAMINA_SIM=TNG100-3-Dark scripts/run_ps_dtfe.sh 50 99
```

Both run Exact at 512^3 cells with the density, the velocity and its gradient, divergence, shear and vorticity, and
`--periodic`; standard DTFE with `--padding 15`, PS-DTFE with `--ps-vertex-mass` and `--ps-caustics`. Their options are
`-d DIR`, `-s SIM`, `-g N` (`--grid`), `-n K` (`--subsamples`), `-e` (`--exact`) or `--sampled`, `--run-mode MODE` and
`-h` (`--help`). `SCALAR_DATASET=Potential` grids a per-particle dataset as the scalar field (`<prefix>.a_scalar`); give
such a run its own `OUTPUT_PREFIX` (for PS-DTFE starting with `ps_`).

## The pipeline

`scripts/run_ps_pipeline.sh` runs `run_ps_dtfe.sh` over every snapshot of every simulation in
`SIMS` and evaluates a full-box hi-res slice per snapshot. It skips a snapshot whose outputs are newer than its inputs,
whose run log shows the same settings (the padding is not compared), and whose grids are still as the run's record says,
made with the initial positions that are there now; `FORCE=1` recomputes everything.

```bash
SIMS=all scripts/run_ps_pipeline.sh
```

## Run logs

The run log holds everything the program says; the screen shows a short version of it. `LAMINA_VERBOSE` sets both. A
driver writes `<prefix>.runlog.partial` while the program runs and renames it to `<prefix>.runlog` on success or
`<prefix>.runlog.failed` on a failure, so `.runlog` always belongs to the grids on disk. After a successful rerun, the
earlier run's files that this one did not write move to `<prefix>.superseded/<date_time>/`; nothing is deleted. The same
goes for a rerun of a file of your own in the app, and for the point values of the snapshots that do not run when their
slice is made again at another place. A driver holds `<prefix>.runlog.lock` while it runs a snapshot and refuses a
second driver on it. A run that finished and wrote every file it planned is recorded in `<prefix>.manifest.json` (its
program, arguments, the stamps of its input files and each file's size and time;
[output-files.md](output-files.md#the-manifest)), beside the records of the mean-field grids and coarse copies. A
snapshot whose manifest records the very run a driver would start (the same build of the program, the same arguments but
for the split into partitions (`--partition`, `--max-concurrent`) and the paddings (`--padding`,
`--ps-lagrangian-padding`), its input files unchanged, every file as the run left them, the velocity gradient of the
same kind, and no field left out that this run would make) is not run again: the driver says *Up to date* and runs only
the steps after it, each of which makes only what is missing (the mean-field grids, the coarse copies, the void
catalogue, the kept tessellation; a smooth sheet that is not there is left to Explore's first exact zoom). The program
makes the coarse and the fast-read copies itself, with its grids; the void search runs beside what is left. `FORCE=1`
runs it again (the app's *Make everything again* tick sets it, with `LAMINA_RESUME=0`); a killed run's checkpoint is
always taken up; a dry run counts such snapshots as up to date.

Before a snapshot starts, a driver checks that its files fit. The program lists every file the run will write, at
its size (`--list-outputs`); `./lamina diskplan` adds what the steps after the run write: the mean-field grids, the
space their step stages in the temporary folder, and the coarse copies. Each disk must have room for its share, or
the snapshot is refused before it starts, with each step's share in the message. A program that lists nothing
leaves the driver's estimate from `GRID_SIZE` and `FIELDS`. The void catalogue, a kept tessellation, a resume checkpoint,
`--scratch-dir` files and a particle store (which looks for room itself) are not counted.

## The analysis

`python/analyze.py` runs the core analysis of one simulation on its grids: `check` (which snapshots have grids),
`compute` (the void catalogue and the field table), `plot` (the core figures), `all` (both, the default), `export`
(the void catalogues as CSV and HDF5), `voids` (the void figures) and `cache` (what the cache holds; `--move DIR`
moves it). The figure scripts in `python/plot/` share the options `--sim`, `--snap`, `--estimator auto|ps|dtfe`,
`--prefix` and `--smooth`; each one's `--help` lists its own. `SHOW_TITLES = False` in `python/dtfelib/config.py`
leaves the titles out, for a paper with captions.

```bash
LAMINA_SIM=TNG100-3-Dark python3 python/analyze.py all
```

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
| `OUTPUT_PREFIX` | the files' prefix; `run_dtfe.sh` refuses a `ps_*` prefix | `ps_output` (PS-DTFE; `ps_smooth` with `PS_ELEMENTS=smooth`), `output` |
| `LAMINA_RUN_MODE` (`--run-mode`) | `gentle`, `balanced` or `performance`, handed to the program | unset: its default |
| `LAMINA_EXACT_AVERAGE` (`-e`, `--sampled`) | `1` Exact, `0` Sampled | 1 |
| `SUBSAMPLES` (`-n`) | the Sampled count k (k^3 points per cell); alone it selects Sampled | unset: the program's own |
| `FACE_GRADIENT` | `1` passes `--face-gradient`, `0` `--per-tet-gradient`; empty: the program's route | empty |
| `PARTITION`, `MAX_CONCURRENT` | `--partition` and `--max-concurrent` | auto-tuned |
| `THREADS` | the thread count, exported as `OMP_NUM_THREADS` | unset: the run mode's |
| `SCRATCH_DIR` | `--scratch-dir`: the full grids as files on a local disk | off |
| `PARTICLE_STORE` | `--particle-store`, passed when not `auto`: `off`, or the local folder that holds the particles of a run too large for the memory | `auto` |
| `SAMPLE_POINTS`, `PTS_VEL_GRAD` | a `--sample-points` file for the same run; `1` adds `--pts-vel-grad` | off, 0 |
| `TESSELLATION_CACHE` | a `--tessellation-cache` folder, made if missing | off |
| `PS_VERTEX_MASS`, `PS_CAUSTICS` | PS-DTFE: `--ps-vertex-mass`; `--ps-caustics` | 1, 1 |
| `PS_ELEMENTS` | PS-DTFE: `smooth` joins the particles by [the smooth sheet](running.md#the-smooth-sheet-for-runs-with-few-particles) (`--ps-elements smooth`) instead of tetrahedra, for runs with few particles. Its grids go beside the others, as `ps_smooth.*`, and `KEEP_TESSELLATION` keeps the sheet instead of a tessellation. Not with `SAMPLE_POINTS` (so in the pipeline only with `NU=0`, without its slice), `PARTITION`, the sampled deposit, `FACE_GRADIENT=1`, `PS_CAUSTIC_CUSPS`, `SCALAR_DATASET` or `PS_DENSITY_WEIGHTED` | `delaunay` |
| `PS_SMOOTH_SITES` | PS-DTFE, with `PS_ELEMENTS=smooth`: `--ps-smooth-sites`; less than 2 takes less memory | unset: the program's 2 |
| `PS_STARTS_AS_GIVEN` | PS-DTFE, with `PS_ELEMENTS=smooth`: `1` = `--ps-starts-as-given`, the initial conditions' own first displacement left in | 0 |
| `PS_CAUSTIC_CUSPS` | PS-DTFE: `--ps-caustic-cusps`, with `PS_CAUSTICS` | 0 |
| `PS_STREAM_TWINS` | PS-DTFE with the face gradient: the stream averages written beside the mean flow's grids, any of `divergence gradient shear vorticity`, or `all` (`--ps-stream-twins`); `none` passes `--ps-no-stream-average` | none |
| `PS_DENSITY_WEIGHTED` | PS-DTFE: the [density-weighted velocity](output-files.md#mean-field-grids) and its derivatives, any of `velocity divergence shear vorticity`, or `all`. `FIELDS` gains `velocityRho_a` ... with `--exact-extras-cpu-only`: a sampled run leaves them out with a note, and the derivatives need the face gradient. A `FIELDS` that names one is kept as given; a snapshot recorded without them is run again | none |
| `PS_STREAM_AVERAGE`, `PS_MASS_FLUX` | PS-DTFE: `0` is `PS_STREAM_TWINS=none` (the older switch); `0` passes `--ps-no-mass-flux` | 1, 1 |
| `MEAN_FIELD_GRIDS` | PS-DTFE: after a run, write the [mean-field derivatives](output-files.md#mean-field-grids) of the velocity that `FIELDS` names and the run did not write itself; `0` = not | 1 |
| `MEAN_FIELD_EXTRA` | both drivers: the [optional fields](output-files.md#mean-field-grids) written after a run, space- or comma-separated, or `all`. `FIELDS` gains `momentum_a` and `densityGradient_a` where the run can write them itself; a snapshot that is up to date without them is not run again | (none) |
| `TNG_FIELDS` | both drivers: those of [TNG's own fields](#tngs-own-fields) written after a run, space- or comma-separated, or `all` for those whose columns are there; beside a snapshot that is up to date too. A -Dark simulation is not asked for gas | (none) |
| `EXPLORE_TABLES` | both drivers: the [tables for Explore's presets](output-files.md#tables-for-explores-presets) made after a run, any of `tree skeleton fold_class nexus_class fates`, or `all`; beside a snapshot that is up to date too. The fates come after the last snapshot | (none) |
| `COARSE_GRIDS` | both drivers: for a run of 512³ or more, the [coarse copies](output-files.md#copies-for-explore); `0` = not | 1 |
| `BRICK_GRIDS` | both drivers: for a run of 512³ or more, the [fast-read copies](output-files.md#copies-for-explore) of the density and velocity grids, not where they would leave less than 100 GB of their disk free; `all` = every grid file, `0` = not | 1 |
| `VOIDS` | after a run that wrote the density, its [void catalogue](output-files.md#the-void-catalogue); `0` = not | 1 |
| `KEEP_TESSELLATION` | `1`: keep the tessellation Explore's point values load (the Grids tab's *Keep a tessellation for zooms*). A PS-DTFE run of exact averages writes it itself, `./lamina explore keep-tessellation` builds what is missing; not when that would leave less than 100 GB of its disk free | 0 |
| `TESSELLATION_FOLDER` | the folder for `KEEP_TESSELLATION`'s tessellations | a hidden folder beside the data |
| `PS_MERGE` | PS-DTFE: `--ps-merge`, `index-order` or `completion-order`, always passed | `index-order` |
| `PS_LAGRANGIAN_INPUT` | PS-DTFE: the initial-positions file, passed when it exists | `combined_ics.hdf5` of the sim |
| `PS_LAGRANGIAN_PADDING` | PS-DTFE: `--ps-lagrangian-padding` | unset: the program's 8 |
| `PARALLEL_TRIANGULATION` | PS-DTFE: `1` passes `--parallel-triangulation` | 0 |
| `LAMINA_PRECISION` | `double` runs `DTFE-double` and `PS-DTFE-double` | `single` |
| `LAMINA_RESUME` | `0` starts a killed partitioned run over instead of resuming it | 1 |
| `AUTO_TUNE_REPORT` | `1`: only the auto-tuner's report per snapshot; `plan`: the same from the header alone, with the bytes each step writes | 0 |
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
| `NU` | the hi-res slice's pixels across the box; `0` = no slice, the grids alone | 8192 |
| `AXIS`, `CENTER` | the plane's orientation and its position along the axis | z, the box centre |
| `PLANES`, `THICKNESS` | sampling planes across a slab of this thickness in Mpc | 1, 2 |
| `SUPERSAMPLE` | K x K sub-samples per pixel | 1 |
| `PLANE_WINDOW` | `u0 u1 v0 v1` in Mpc: image only that part of the plane | the whole plane |
| `PTS_VEL_GRAD` | `1`: the velocity gradient at every point too | 1 |
| `FORCE` | `1`: ignore the freshness checks, the pipeline's and the drivers' | 0 |

## A DMO run for curved cells

TNG starts from a glass, so its snapshots keep PS-DTFE's Delaunay cells. `./lamina dmo <folder>` makes a
dark-matter-only (DMO) run of the same box from a cubic lattice, which `--ps-elements quadratic` can read. monofonIC
rebuilds TNG's initial perturbations from the box's GenIC seed (TNG300 2695896, TNG100 5463, TNG50 8458657; `--sim`),
and one of lamina's own codes evolves them: particle-mesh, `--code pm`, the default, fast and with soft halo centres
([below](#fast-dmo-runs---code-pm)), or tree and mesh, `--code tree`, halos resolved
([below](#halos-resolved---code-tree)); or else Gadget-4 (`--code gadget4`) or SWIFT (`--code swift`). In a folder that
holds a DMO run the default is that run's code. monofonIC, Gadget-4 and SWIFT are separate programs, found in PATH or
given with `--monofonic`, `--gadget4` and `--swift`. Without them, the command still writes their settings
(`ics/monofonic.conf`, `gadget4/param.txt`, `gadget4/outputs.txt` and the `gadget4/Config.sh` to build Gadget-4 with, or
`swift/params.yml`), `run_dmo.sh` and `dmo.json`, and prints the run's memory and disk estimate.

```
./lamina dmo /path/to/dmo300 --sim TNG300 --redshifts-of /path/to/data/TNG300/TNG300-3-Dark --snaps 33,50,99 \
    --check /path/to/data/TNG300/TNG300-3-Dark/ics/combined_ics.hdf5
```

- The app has the same as a window: *New simulation…* in its Simulations menu
  ([launcher.md](launcher.md#simulations-of-your-own)).
- `--plan` says the memory and the disk the run needs and writes nothing.
- The particle count must be even (default 624, 456 or 540 per axis, the -3 runs' rounded up or down to even):
  monofonIC's NGENIC generator reproduces N-GenIC's field only on an even grid (odd ones had 13 to 28% less
  power than TNG at 5 to 16 fundamental modes). On TNG300 with 624^3 the field
  matched TNG300-3's initial conditions to a correlation of 1.000 on large scales and 0.99 up to 32 fundamental modes;
  seed + 1 gave about 0.
- `--check` compares the run's initial density with TNG's own IC file and stops (exit 1) when they do not match on
  the largest scales. `--ics-only` stops after the initial conditions; a later run with the same
  settings starts from them, and with `--reuse-ics` from any that are there with the same matter density and start.
- A folder that holds a DMO run's snapshots is refused, except with `--continue` (a run that stopped), with
  `--reuse-ics` (the same run once more, in the same cosmology; its snapshots are kept as `snapshot_NNN.hdf5.earlier`
  until the new run is done) and with `--ics-only` (its own initial conditions again, for example for a zoom after they
  were deleted; its settings and snapshots stay). So is a folder in which a DMO run, a zoom or a box set is running at
  that moment, also one that `run_dmo.sh` started: two programs would write the same files.
- `gadget4/param.txt` and `swift/params.yml` name their files relative to the run folder (Gadget-4 reads a value
  only up to its first space, so absolute paths broke in folders like `/Volumes/Samsung T7/...`): start the codes from
  there, as `run_dmo.sh` and `lamina dmo` do. A stopped Gadget-4 run continues from its restart files (every 2 hours,
  in `output/restartfiles`) with `lamina dmo <folder> --continue` and the same options, or by hand with
  `mpirun -np N Gadget4 gadget4/param.txt 1` from the run folder (on macOS with `OMPI_MCA_shmem=posix`, below).
- On a Slurm cluster (Snellius, Hábrók) `lamina dmo` takes the job's tasks, CPUs and memory, starts Gadget-4 with
  `srun`, and stops it with restart files before the job's time limit (exit 75) for the next job to `--continue`;
  `scripts/cluster/dmo_gadget4.sbatch` chains the jobs. See [cluster.md](cluster.md).
- The output redshifts come from `--redshifts` or from the snapshots in a TNG folder (`--redshifts-of`); `--snaps` names
  numbers instead, also ones the folder lacks (a redshift that no header there has is interpolated, and it says so).
  Gadget-4 writes each output at the nearest point of its largest-timestep grid, so a snapshot's redshift can be a
  little off the one asked for (a = 0.5 came out as 0.496): its Header/Time holds the real one. The
  `#OUTPUT_NON_SYNCHRONIZED_ALLOWED` line in `gadget4/Config.sh` gives the exact times (untested).
- `./lamina runs grids <folder> -g 1024` then runs PS-DTFE on each snapshot with the options in `dmo.json` (curved
  cells: `--periodic --ps-elements quadratic --ps-lattice-ids`), into the run's `snapdir_NNN/`
  ([where runs go](#where-runs-go)). monofonIC numbers the lattice in N-GenIC's order, so no `--ps-lattice-tiles` is needed.
- Runs made before 2027 were called *twins*: their `twin.json` and `run_twin.sh` work as `dmo.json` and `run_dmo.sh` do,
  and `lamina twin` as `lamina dmo`.
- A DMO run matches TNG's large-scale structure, not its halos one by one at small scales: TNG's halo catalogues and
  merger trees do not carry over, and Gadget-4's own FoF/SUBFIND would have to make them.

### Speed settings

With `--code gadget4` the defaults are the fastest settings that keep the run close to a high-accuracy run (`--accuracy
high`), measured on 64^3 and 128^3 runs whose particles lie 0.33 Mpc/h apart, as in one of TNG300. Distance is the rms
relative difference of the PS-DTFE density (curved cells) smoothed over 1 Mpc/h at z = 0; two runs that differ only in
rounding land 0.0012 to 0.0019 apart. Times are relative to the high-accuracy run of the same size on the same cores.

| Option | Default |
| --- | --- |
| `--timesplit on\|off` | on: the mesh force on the largest step, the tree force on each particle's own step |
| `--pm-factor N\|auto` | auto: a mesh of 2x the particles per axis when even the worst-case memory leaves a quarter of the computer's free, else 1.5x when the likely use leaves 15%, else 1x |
| `--rcut` | 4.5 mesh cells (`0`: the code's own, 7.0 in Gadget-4) |
| `--accuracy fast\|standard\|high\|loose` | fast: ErrTolForceAcc 0.01, ErrTolIntAccuracy 0.035, MaxSizeTimestep 0.04 (standard: 0.005, 0.025, 0.025) |
| `--softening` | 1/40 of the mean particle spacing (1/20 with `--accuracy loose`) |
| `--ranks` | the performance cores on a Mac, else the hardware threads |

| Run | Settings | Time | Distance from `high` |
| --- | --- | --- | --- |
| 128^3 | `high` (split, 2x mesh) | 1 | 0 |
| 128^3 | defaults, 2x mesh | 0.27 | 0.0044 |
| 128^3 | defaults, 1x mesh | 0.29 | 0.0075 |
| 128^3 | no split, 1x mesh, `standard`, RCUT 7 | 0.52 | |
| 64^3 | defaults, 2x / 1.5x / 1x mesh | 0.24 / 0.25 / 0.28 | 0.0032 / 0.0029 / 0.0069 |
| 64^3 | no split, 1x mesh, `standard`, RCUT 7 | 0.70 | 0.0042 |

Looser Gadget-4 settings, for a run that would take too long, measured with 128^3 particles (the same distance from
`high`; FoF halos of 20 particles and more against `high`'s; the power at the smallest scales against `high`'s):

| Settings | Time | Distance | FoF halos, ratio | Small-scale power |
| --- | --- | --- | --- | --- |
| defaults (`fast`) | 0.27 | 0.0044 | 0.993 | 1% low |
| `--softening 0.05` | 0.21 | 0.0042 | 1.017 | 3% low |
| `--accuracy loose` (ErrTolForceAcc 0.02, ErrTolIntAccuracy 0.07, MaxSizeTimestep 0.08, softening 1/20) | 0.13 | 0.0060 | 1.010 | 4% low |
| `--accuracy loose --softening 0.1` | 0.09 | 0.0057 | 1.019 | 9% low |

- Gadget-4's LEAN option changes nothing; HIERARCHICAL_GRAVITY needs `TREEPM_NOTIMESPLIT`; FMM is slower, and so are
  more ranks than performance cores.
- `--zstart` is 127, as TNG. Later starts with 3LPT (`--zstart 49` picks it) are a little faster, but raise the
  multi-stream volume at z = 0 from 42.6% to 43.7% (z = 49) and 44.6% (z = 24) and the 20 to 40 particle FoF halos by 7%.
- Memory: Gadget-4 holds 208 bytes a particle with its gravity tree, and a fixed part a rank; the mesh (about 12
  bytes a cell) comes while the tree is freed. `auto` gives the 624^3 TNG300 DMO run the 1.5x mesh on a 64 GB Mac.
  Gadget-4 must be rebuilt with the `gadget4/Config.sh` written for each mesh size. `lamina dmo` warns when the open
  programs leave less memory free than the run needs (quit them first: the run would swap for days).
- On macOS, Open MPI keeps Gadget-4's memory pool (an MPI shared-memory window) in a file on the disk, so a large run
  would write its working memory there; `lamina dmo` and run_dmo.sh set `OMPI_MCA_shmem=posix`, which keeps it in
  RAM (Gadget-4 runs the same). That way has 128 names for its memory segments, and a run that is killed keeps its
  names until the Mac restarts: once too few are free, `lamina dmo` uses the disk file after all (when the disk has
  room) and says so, and a restart frees them.
- Disk: 32 bytes a particle for a snapshot, plus Gadget-4's restart files, written every 2 hours with the previous set
  kept as a backup: two sets of roughly the particles' memory.
- SWIFT (`--code swift`, `swift/params.yml`) is slower on a Mac, and its density differs from Gadget-4's high-accuracy
  run by 0.039 (0.017 with a 2x mesh). run_dmo.sh adds the per-particle masses SWIFT's reader needs to the ICs
  (`lamina dmo --swift-ics FILE` does it by hand). Lamina reads SWIFT snapshots (box, scale factor and cosmology from
  SWIFT's header, velocities converted to Gadget's convention), with the same PS-DTFE flags.
- `--code pm` (below) is the fast way: Gadget-4 spends nearly all of a large DMO run's time in the tree force.

### Fast DMO runs: `--code pm`

`--code pm` evolves the run inside lamina with a particle-mesh code instead of Gadget-4: one mesh force a step,
80 steps from the start to the last output (`--pm-steps`), with FastPM's step factors (Feng et al. 2016), which keep
the linear growth exact however few the steps. There is no tree, so forces below a few mesh cells are softened: halos
come out less dense in their centres (the power at the smallest scales 23 to 63% low), while voids, walls, filaments
and at z = 0 the multi-stream volume follow Gadget-4 closely. At high redshift, and counted at one spacing in both, it has
more of that volume than the tree, nearer to what many more particles give ([running.md](running.md#the-multi-stream-volume)):
compare it between runs of one solver. It needs no other program.

Measured against Gadget-4's high-accuracy runs from the same initial conditions (64^3 and 128^3 particles, 0.33 Mpc/h
apart, z = 0; density: PS-DTFE curved cells, rms relative difference smoothed over 1 Mpc/h; FoF halos of 20 particles
and more; the time of the 128^3 run as in the tables above, for pm an upper limit):

| Run | Density difference (64^3 / 128^3) | Multi-stream volume | FoF halos, ratio | Time |
| --- | --- | --- | --- | --- |
| Gadget-4 high | 0 | 42.49% / 40.56% | 1 | 1 |
| Gadget-4 fast (its defaults) | 0.0032 / 0.0044 | 42.41% / 40.46% | 0.985 / 0.993 | 0.27 |
| pm (defaults: 3x mesh, mesh moved each step, 80 steps) | 0.0075 / 0.0080 | 42.48% / 40.64% | 0.911 / 0.913 | 0.004 |
| pm, 160 steps | 0.0073 / 0.0074 | 42.47% / 40.57% | 0.944 / 0.914 | 0.008 |
| pm, 40 steps | 0.0085 / 0.0106 | 42.60% / 40.86% | 0.918 / 0.921 | 0.002 |
| pm, mesh fixed on the lattice (`--pm-offset 0`), 40 steps | 0.0126 / 0.0135 | 42.96% / 41.00% | 0.931 / 0.921 | 0.002 |
| pm, 2x mesh, mesh moved each step, 40 steps | 0.0106 / 0.0124 | 40.31% / 38.51% | 0.750 / 0.745 | 0.001 |

- More steps than 160 change nothing (320: 0.0073 / 0.0074), and a 4x mesh raises the multi-stream volume by 3 points:
  what is left is the missing tree force.
- A long run writes its state every 30 minutes (`--restart-minutes`; `pm/restart.hdf5`, 24 bytes a particle, twice that
  while one replaces the other) and removes it at the end. On a disk without room for two, the old one stays with a
  warning, and makes room for the new one only when the run stops at a time limit. After a power cut, a Ctrl-C or a
  batch job's time limit, `lamina dmo <folder> --code pm --continue` with the same `--sim` goes on from it with the
  settings of the stopped run. A new run in that folder is refused while the file is there.
- On a Mac `lamina dmo` keeps the computer awake while it runs (a closed lid still puts it to sleep), and warns when it
  starts on the battery.
- The mesh is a whole multiple of the particles per axis (`--pm-factor 1`, `2` or `3`; auto: 3x when it fits in 65%
  of the memory, else 2x, or 1x if that is too large as well): 1.5x or 2.5x meshes beat against the particle lattice
  (the multi-stream volume of a 64^3 run rose 5 to 7 points). The 2x mesh loses a quarter of the small halos.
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
  4 bytes a mesh cell, and buffers that grow with the number of threads.
  While a snapshot or restart file is written the run also holds the next step's momenta, 12 bytes a particle, where that
  stays within 65% of the memory and twice as much is free. Else it makes the force again after the file. The results are
  the same to the bit.
- Speed: one force a step on one mesh, slab by slab (`src/analysis/sim/pm_force.cc`), with transforms of its own
  (`batch_fft.cc`). Until a = 0.1 only the modes in use are transformed. The snapshots have the same bits whatever the
  number of threads.
- Snapshots are compact: positions rounded to a thousandth of the particle spacing (the power of two below it; each
  dataset's `RoundedTo` holds the step), velocities to 1/16 km/s, and both compressed with HDF5's own shuffle and
  deflate filters, which every HDF5 reader opens. That takes 12 to 12.5 bytes a particle instead of 28. The initial
  conditions are compressed too, with positions to float32's own step at the box's size and velocities to 1/64 km/s
  (not those `run_dmo.sh` makes: it keeps monofonIC's file). `--full-snapshots` writes plain float32; a continued run
  keeps to its first choice.
- Checks: a plane wave on a 32^3 lattice follows the Zel'dovich solution to z = 0 within 0.3% in its growth, and on to
  a = 5.

#### A gigaparsec box: `--sim Gpc`

TNG-Cluster takes its 352 clusters from a box of 680 Mpc/h, 1 Gpc across. `--sim Gpc` is a box of that size with a seed
of its own (680910; `--seed` gives another). TNG-Cluster's seed is not public, so its clusters are not in it.

| `--particles` | A particle | Mesh on a 64 GB Mac |
| --- | --- | --- |
| 624 (default) | 1.6e11 Msun | 3x |
| 910 | 5.3e10 Msun | 2x |

```
./lamina dmo /path/to/gpc910 --sim Gpc --particles 910 --redshifts 1,0
```

- The 910^3 box fits because no list of particles is ever held: the solver keeps 24 bytes a particle, and PS-DTFE reads
  the snapshot straight onto the lattice (another 24 bytes; [running.md](running.md#curved-cells-on-the-particle-lattice)).
- Its mesh is 2x the particles, not 3x. On a 128^3 box that lowers the multi-stream volume at
  z = 0 by 2 points (38.2% against 40.2%), changes the density by 4.4, 1.3 and 0.4% (rms) at 1, 2 and 4 particle
  spacings, and loses a quarter of the smallest halos. Voids of 6 Mpc and more do not feel it.
- Quit the large programs first: the initial conditions alone take 60 bytes a cell (monofonIC).

#### Measured runs

What a run needs on your computer is in the window's *Needs* row and in `--plan`: the memory and the disk, and the time
once a similar run has finished there. For comparison, on a Mac with an M1 Max and 64 GB:

| Run | Memory, at most | Time | Measured, version |
| --- | --- | --- | --- |
| 1 Gpc box of 910^3 to z = 0, 80 steps, 2x mesh: the initial conditions | 45 GB | 4 min | 22 Dec 2026, e58878d |
| the run itself | 44 GB | 28 min | 22 Dec 2026, e58878d |
| its density, velocity and streams on 1024^3 (PS-DTFE, curved cells) | 48 GB | 33 min | 23 Dec 2026, b52dbc3 |
| its voids | 22 GB | 3 min | 22 Dec 2026, e58878d |
| one box of a set: 624^3 as TNG300 to z = 0, 80 steps, 3x mesh, 512^3 grid, two smoothing lengths | | 52 min | 23 Dec 2026, e58878d |
| zoom on the heaviest cluster of the 624^3 TNG300 DMO run, 2x: 16.5 million particles, with the GPU | | 24 min | 23 Dec 2026, 1c132a4 |
| the same without the GPU | | 3 h | 23 Dec 2026, 1c132a4 |
| PS-DTFE, TNG100-3-Dark, 1024^3, density, velocity and streams, Exact on the CPU | 20 GB | 5 min 11 s | 24 Dec 2026, f0d5815 |
| the same of TNG300-3-Dark | 32 GB | 7 min 9 s | 24 Dec 2026, f0d5815 |
| standard DTFE, TNG300-3-Dark, 1024^3, density and divergence, Exact on the CPU | 26 GB | 6 min 32 s | 24 Dec 2026, f0d5815 |
| `lamina stack`, TNG100-3-Dark, 64 slices of 4096^2, density, streams and caustics | 35 GB | 2 min 30 s | 24 Dec 2026, f0d5815 |

#### Past today, and continuing a run

Output redshifts below 0 lie in the future: z = 1/a - 1, so -0.5 is a = 2 (11 billion years from now) and -0.8 is
a = 5 (27 billion years). With `--continue`, `--code pm` goes on from the last snapshot in `output/` to the redshifts
after it, with the steps of the run that made it, so a finished run gets its future without starting over (a run that
was stopped goes on from its restart file instead, see `--restart-minutes`):

```
./lamina dmo /path/to/dmo300 --sim TNG300 --code pm --continue --redshifts=-0.333333,-0.5,-0.666667
```

- After z = 0 the steps are uniform in log a, as long as the last step before it (`--pm-steps` 80: 76 steps to a = 3).
  The new snapshots take the next numbers, and `dmo.json` lists the outputs of both runs.
- Growth stops: dark energy leaves the linear fluctuations 26% larger at a = 2, 33% at a = 3 and at most 40% ever.
- Halos keep their physical size while the box grows, so in comoving units they shrink as 1/a, and the mesh does not:
  past a = 3 a halo falls below the mesh cells and dissolves slowly. Voids are far larger than the mesh.
- Gadget-4 and SWIFT take redshifts below 0 too (`TimeMax`, `a_end`).
- For the voids 80 steps to z = 0 are enough: a 128^3 TNG300-like run gone on to a = 2, 3 and 5 at 80 and 320 steps has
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
  volume of the basin); the others merged into it. A void has collapsed (`crushed` in the table) when the density where its core went is no longer
  below the mean, or its core matter fills less volume than before.
- The outputs are snapshot folders with a density grid of any size, and `combined_NNN.hdf5` beside it or the snapshot the
  grid was made from. TNG's own snapshots work as well as a DMO run's: the particles are matched by ID, in any order in
  the files.
- `lamina fate` answers the same question for the void catalogue's spheres, which overlap at z = 0; the basins do not.
- The table also has the age of the universe at each snapshot, the shares of the voids that merged or collapsed (all,
  and in bins of the void's size, of the density contrast around it at three smoothing lengths and of how much denser than
  its centre its lowest wall is ([below](#voids-inside-voids-lamina-void-tree)), with binomial errors)
  and the same slab of the density at every snapshot. `python3 python/plot/plot_void_basins.py --table basins.h5 --out
  figures` draws them, one figure per question; without `--table` it makes the table too (`--sim`, `--snaps`).
- At each snapshot `core_pos_mpc` is the mean place of a void's core, and `basin_r08_mpc` the radius around a basin's minimum
  inside which the matter has less than a fifth of the mean density. `--cells 256` adds the basin of each cell
  (`cells_label`) and the smoothed contrast there (`cells_delta`), on a grid of at most that many cells a side.

#### Voids inside voids: `lamina void-tree`

`lamina void-tree` says which void of a snapshot lies inside which larger one, how dense the wall between them is, and which
voids stand out from the particles' noise:

```
./lamina void-tree /path/to/grids/snapdir_008 -o void_tree.h5 --csv void_tree.csv --smooth-mpc 5
```

- The voids are the basins of `lamina basins`. Raise the density level like water: two basins meet at the lowest pass
  between them, and the one with the shallower minimum becomes part of the deeper one. That pass is its *wall*; what had
  joined it before lies inside it. `across` is the basin behind the wall, `beside` the one before it: the void itself, or
  one that had joined it. ZOBOV and VIDE build their hierarchies this way, on another density field. A parent is
  not the void it will merge into one day. Most voids that merge have a wall only a per cent or so denser than their centre,
  and about six in ten of them join the void right behind it (`across`); voids that stand out from the noise seldom merge.
- `delta` and `wall` are density contrasts (0 at the mean density), `network_density` and `max_wall` densities in units of
  the mean.
- As the level rises the voids join into one network, within a narrow range of densities. Past it a parent says nothing
  about a void's place, so a void counts as inside another only over a less dense wall (`network_density` in the table;
  `--max-wall` sets another limit, in units of the mean density: VIDE's is 0.2).
- `ratio` is the wall's density over the centre's (the persistence of the void). With `--min-ratio 1.5` the voids with a
  lower wall count as part of the void behind it: the `main_*` columns, whatever `--max-wall` is.
- `above_noise` is the wall's height above the centre in units of the noise that a finite number of particles leaves in the
  smoothed density, and `noise_chance` the share of the voids of pure noise that stand out as much. A box of noise alone,
  without structure, has about `noise_basins` voids. In a real box far fewer voids are accidents of the sampling, and fewer
  still in a simulation begun from a lattice or a glass, whose particles are more even than random points. So a void with
  `noise_chance` times `noise_basins` well below 1 is no accident. The deepest void of the box has no wall: `network_density` stands in for it.
- The particles are counted from the snapshot's header (`--particles` sets another number).
- The density is read off its coarse copy (`lamina coarse`) where that has cells enough, as in `lamina basins`: far less to
  read of a large grid, the numbers equal to the copy's rounding. `--no-map` leaves the map's slab out.
- Volumes and masses come for the void alone and with the voids inside it (`*_all_*`). Places are in the box's own
  coordinates; the map counts from the box's edge, as the other maps do. `--cells` is that of `lamina basins`.
- `python3 python/plot/plot_void_tree.py --table void_tree.h5 --out figures` draws the voids inside voids on a map, one void's
  tree, the number of voids against their walls, how they join into the network, and how they stand out from the noise.

### Halos resolved: `--code tree`

`--code tree` evolves the run inside lamina too, with a tree and a mesh: the mesh gives the smooth part of gravity, an
octree the force between particles closer than 3 spacings, and each particle takes time steps of its own. Halos come
out as Gadget-4 makes them, down to the softening, and it needs no program besides monofonIC. It is slower than
`--code pm`, so it is for boxes up to about 300^3 particles, or a box whose clusters matter; `lamina zoom`
([below](#zoom-simulations-lamina-zoom)) uses the same solver for one cluster of a large box. On Apple silicon the GPU
makes the tree's forces (`LAMINA_GPU=0`: the processor); they are as accurate as the processor's, and a GPU that fails
on the way leaves the rest of the run to the processor.

```bash
./lamina dmo /path/to/dmo50 --sim TNG50 --particles 270 --redshifts 1,0.5,0 --code tree
```

Against Gadget-4's high-accuracy run from the same initial conditions, 64^3 particles, at z = 0 (as in the table of
[Fast DMO runs](#fast-dmo-runs---code-pm); the power in the lowest quarter, the second quarter and the upper half of the
wave numbers up to the lattice's Nyquist one; the time relative, in core hours, the tree's on other cores):

| Run | Density difference | Multi-stream volume | FoF halos of 20 / 80 / 320 particles, ratio | Power, difference | Time |
| --- | --- | --- | --- | --- | --- |
| Gadget-4 high | 0 | 42.49% | 1 | 0 | 1 |
| Gadget-4 fast (its defaults) | 0.0032 | 42.41% | 0.985 / 0.946 / 0.962 | -0.3% / -0.2% / 0.0% | 0.24 |
| tree (defaults) | 0.0024 | 42.68% | 1.010 / 0.968 / 1.038 | -0.1% / +0.1% / +0.7% | 0.05 |

With 128^3 particles (42 Mpc/h, the same spacing) the default run's power is within
0.2% of the high-accuracy run's in all three ranges (Gadget-4's defaults: 0.3 to 1.0%), it has 1.004, 0.992 and 0.975
times as many halos above 20, 80 and 320 particles (0.993, 0.984, 0.962), its density differs by 0.0029 (0.0044) and its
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
each through its DMO run, PS-DTFE (curved cells) and the void finder, one after the other, and combines their voids,
with errors from the scatter between the boxes:

```
./lamina box-set /path/to/set --boxes 8 --plan          # the memory and the disk it needs
./lamina box-set /path/to/set --boxes 8 --redshifts 1,0
```

- `--sim` (TNG300, TNG100, TNG50 or Gpc: the size and particle count; TNG300 unless given) or `--box` and `--particles`;
  `--first-seed` (1001, the others count up) or `--seeds`; `--smooth-mpc` the voids' smoothing lengths (5.91 Mpc);
  `--grid` the density grid (1024).
- Only one box's grids are on the disk at a time. `--keep` says what stays of each box: `snapshots` (default: the
  particles and the tables), `tables`, `grids` or `all`. A box's seed makes the rest again. The set keeps to its last
  `--keep`; a smaller one, given later, also removes the files of the boxes that are done. The set stops before a box
  that would leave less than `--min-free-gb` (20) free. `--restart-minutes 0` leaves the solver's restart files out, so
  a box needs less room while it runs.
- Each box's multi-stream volume is counted with [`lamina multistream`](running.md), from particles that started
  `--multistream` Mpc apart (3 times their distance; 0 leaves it out, as in a box of 24^3 particles or fewer). A set
  from before this was measured takes `--multistream` once: boxes without their snapshot or initial conditions are then
  made again for it.
- Every step that is done is skipped: the same command goes on after a stop, and a larger `--boxes` adds boxes. A
  set's settings are fixed by its first run (`set.json`), and its mesh by the first box; others are refused, with the
  ones that differ, and so is a `box-<seed>` folder that holds another simulation.
- `combined/zZ_sS.h5` holds each redshift's and smoothing length's combined tables
  ([output-files.md](output-files.md#box-sets)); `--combine` makes them again from the boxes that are done. The Plots
  tab's *Voids of a box set* draws them, or `python/plot/plot_box_set.py --set /path/to/set`.
- The app has the same as a window: *New simulation…* in its Simulations menu.

#### The same boxes in another universe: `--pair`

```
./lamina box-set /path/to/set-no-dark-energy --pair /path/to/set --no-dark-energy
```

makes the boxes of `/path/to/set` once more without dark energy, and compares the two sets box by box. Both boxes of a
seed start from the same field, so their difference is the universe's: the scatter between the pairs gives its error, far
below the scatter between the boxes.

- `--no-dark-energy`, `--w0`, `--wa`, `--omega-m` and `--sigma-8` are `lamina dmo`'s ([below](#other-dark-energy---w0---wa---no-dark-energy));
  a set without a partner takes them too. The first set's own files are only read, and its tables are enough.
- Size, particles, mesh, steps, grid and smoothing lengths come from the first set, and `--boxes` counts its boxes that
  are done unless given. Outputs are at the redshifts where the new universe has the first one's linear growth (no dark
  energy: z = 0.28 for z = 0); `--match redshift` takes the same redshifts, `--match both` both.
- `pairs/zZ_with_zZ_sS.h5` holds the changes ([output-files.md](output-files.md#box-sets)): multi-stream volume, number,
  radius, depth and shape of the voids, and the profiles around them. It is written after every box; `--combine` writes it
  again, after the first set grew too. The figures of the new set show them.
- More pairs: a larger `--boxes` for the first set, then for the second.
- In the app: *Also without dark energy* in the window of a box set, which puts the second set beside the first.

### Other dark energy: `--w0`, `--wa`, `--no-dark-energy`

A DMO run can start from the same initial conditions and expand differently: `--w0` and `--wa` set the dark energy's
equation of state, w(a) = w0 + wa (1 - a) (with `--code pm`, `tree` or `swift`), and `--no-dark-energy` leaves it out,
with no curvature in its place (`--code pm` or `tree`): an Einstein-de Sitter universe with the same matter, whose H today is 37.6
km/s/Mpc.

```bash
./lamina dmo /path/to/dmo300-w07 --sim TNG300 --redshifts 1,0.5,0 --code pm --w0 -0.7
```

- Omega_m, h, the box and the initial conditions stay the Lambda run's (copy or link its `ics/ics.hdf5` and pass
  `--reuse-ics`), so every void and halo has its counterpart, and the clustering today differs: `lamina dmo` prints
  the run's own sigma_8 (w0 = -0.7: 0.731; w0 = -1.3: 0.865; no dark energy: 1.040; w0 = -0.803, wa = -0.72, the fit
  to DESI, CMB and supernova data of DES-Dovekie: 0.818) and writes it in `dmo.json` (`sigma_8_run`).
- With `--plan` or `--verbose` it prints for each output the redshift at which the Lambda run has the same linear
  growth: comparing there separates what dark energy does through sigma_8 from what it does beyond it.
- Dark energy acts through the expansion rate and the growth factors only (it does not cluster itself), and radiation
  is left out as in the Lambda runs. `w0 + wa` stops at -0.4: above it dark energy would slow the growth before the start.
- The snapshot headers carry `DarkEnergyW0`, `DarkEnergyWa`, `Sigma8` and, without dark energy, `OmegaCurvature` = 0; the
  void profiles, `population`, `spectrum`, `veldiv`, the mean-field tools and Explore's flow lines, caustic skeleton and
  cluster preset take H(z), the growth and sigma_8 from them. `tidal-torque` refuses such a snapshot; Halofit stays the w = -1 fit.

### Another matter density or sigma_8: `--omega-m`, `--sigma-8`

Voids also change with how much matter there is and how strongly it clusters. `--omega-m` (default 0.3089) and `--sigma-8`
(default 0.8159) make the same box, with the same random phases, in such a universe, with every `--code`; space stays flat,
and h, Omega_b and n_s stay as they are.

```bash
./lamina dmo /path/to/dmo300-om025 --sim TNG300 --redshifts 0 --code pm --omega-m 0.25
./lamina dmo /path/to/dmo300-s104 --sim TNG300 --redshifts 0 --code pm --sigma-8 1.04033
```

- The second has the sigma_8 that a run without dark energy reaches today: what still differs between those two is dark
  energy's own.
- `--sigma-8` is today's, as a cosmological constant would have it. With `--w0`, `--wa` or `--no-dark-energy` beside it the
  matter starts the same and ends at another one (`sigma_8_run` in `dmo.json`).
- The run starts where its matter has grown as far as the usual run's has at z = 127 (Omega_m = 0.25: z = 133.5;
  sigma_8 = 0.9: z = 140.2), and with `--code pm` its first steps change over as far grown too. From z = 127 whatever the
  cosmology, the multi-stream volume at z = 0 came out up to 1.2% off, where leaving out dark energy changes it by 3.8% at
  equal growth. `--zstart` sets another start.
- With `--plan` or `--verbose` it prints for each output the redshift at which the usual run has the same sigma_8.
- The initial conditions are its own: those of a DMO run with another matter density or start are refused.
- `dmo.json` and the snapshot headers carry the matter density and sigma_8, and every tool takes them from there.

### A mirror universe: `--invert` and `lamina anti-halos`

`--invert` makes a DMO run's mirror: the same random field with its sign flipped (monofonIC's `DoInversion`; Pontzen et
al. 2016), so every void starts as the overdensity that collapses into a cluster, and every cluster as a void. Give it
the run's own options and a folder of its own; `--check` then expects the opposite of TNG's field, and `--reuse-ics`
refuses initial conditions of the other sign.

```bash
./lamina dmo /path/to/dmo300 --sim TNG300 --code pm --redshifts 9,3,1,0
./lamina dmo /path/to/mirror300 --sim TNG300 --code pm --redshifts 9,3,1,0 --invert
./lamina anti-halos /path/to/dmo300 /path/to/mirror300 -o anti_halos.h5 [--voids dmo300/grids/z0.voids_gatenone.h5]
python3 python/plot/plot_anti_halos.py --dmo /path/to/dmo300 --mirror /path/to/mirror300 --out figures
```

- `anti-halos` finds the mirror's friends-of-friends halos (`--link 0.2`, `--min-particles 100`) and follows the same
  particles (the same lattice sites) into the DMO run, where they fill a void: the anti-halo. Its volume is the part of
  the box nearer to its particles than to any other, sampled at one random point in each cell of a grid (`--grid`, the
  particles per axis). Swap the two folders to get the run's clusters and the mirror's voids. The two are compared at
  the last time that both have, so a DMO run that went on past z = 0 can stay as it is.
- Shapes are the ellipsoids with the same second moments as the anti-halo's region, the halo's particles and the
  Lagrangian patch (the particles' lattice sites), for halos of `--shape-particles` (300) or more. `|cos|` between two
  axes has a median of 0.5 for unrelated directions.
- From the DMO run's earliest snapshot (z >= 3) the tool fits the strain of each patch: the direction in which it first
  expands most there is the one in which the mirror first contracts most. In a 256^3 pair with TNG300's seed the
  void's long axis and the halo's short axis both follow it (median `|cos|` 0.83 to 0.94), so a void and the cluster of
  the same matter are elongated at right angles.
- The other snapshots of the two folders at the same redshifts give the same particles' history (volume, axes, turning;
  `--no-history` skips it) and the correlation of the two density fields per wave number: -1 while the growth is linear.
  Two runs that do not anticorrelate at the largest scales are refused.
- `--voids` (a catalogue of the run's density grid: `lamina voids <grids> --box-mpc 302.63 --periodic`) finds the
  anti-halo that holds each void's minimum, beside the volume the anti-halos fill (random points), and the share of the
  anti-halos of each mass that hold a minimum and a catalogued void. It also gives the anti-halo that shares most with
  the sphere of R_v (Jaccard index, matched when each is the other's best and above `--min-jaccard 0.2`), beside the
  same catalogue moved at random `--n-random` times. A catalogue of another redshift's grid or of the mirror's is refused.
- Two warnings from that pair (z = 0, the catalogue's 5.9 Mpc smoothing): the ellipsoid's directions match the
  anti-halo's only for voids larger than about 2.5 smoothing lengths (for smaller ones the long axis points across it),
  and a catalogue made with `--gate ellipsoid` leaves out most of the largest voids (of the anti-halos above 4e14 Msun
  96% hold an underdense minimum, 29% a void of that catalogue): the default gate keeps them.
- A halo's collapse at a linear contrast of 1.686 makes its anti-halo a spherical void of 0.32 times the mean density
  and 1.47 times its Lagrangian radius: the dashed lines in the figures.
- Memory: both runs' positions, a label a grid point, and two meshes of the particles per axis (`--mesh`) for the
  correlation; history snapshots are read one pair at a time.

### Zoom simulations: `lamina zoom`

A DMO run of a large box holds massive clusters but few particles in each. `lamina zoom` simulates one of them again
with 2, 4 or 8 times the particles per axis (8, 64 or 512 times the mass resolution) and leaves the rest of the box in
particles that grow with the distance, so the cluster still feels its surroundings. It needs the finished run (the
*parent*) with its initial conditions, and nothing else: the region, the initial conditions and the N-body run are built
in.

```bash
./lamina zoom /path/to/dmo1gpc --list
./lamina zoom /path/to/dmo1gpc --halo 1 --write-only
./lamina zoom /path/to/dmo1gpc --halo 1 --redshifts 1,0.5,0
./lamina zoom /path/to/dmo1gpc-zoom-halo1-4x --report
```

- `--list` finds the clusters in the parent run's snapshot closest to z = 0 (`--snapshot N` for another):
  friends-of-friends groups at 0.2 spacings, their centres and M200c. `--halo N` takes one of the list, `--mass M` the
  one closest to a mass in Msun, and `--at x,y,z --radius R` any other place, a void or a filament.
- The region is the lattice sites of all particles that end within 5 R200c (`--trace`, or `--radius` in Mpc/h), with two
  sites around them. Around it come shells of particles 2, 4, ... times larger, each at least 6 of its own sides thick.
  `--write-only` says how many particles and how much memory that takes.
- The initial conditions keep the parent's waves exactly (interpolated between its sites with the lattice's own waves)
  and add the smaller ones the finer particles can hold, with the parent's linear power (`--zoom-seed` picks other
  ones). They hold the finest particles as `PartType1`, larger ones as types 2 to 5, and each particle's lattice site
  (`LatticeCoordinates`).
- The run is a tree and mesh solver: the mesh gives the smooth part of gravity and an octree the rest, with time steps for
  each particle (`--mesh`, and `--softening`, 1/60 of each particle's own spacing). It writes a restart file every
  `--restart-minutes` (30), and `--continue` goes on from it. `--code gadget4` writes Gadget-4's settings instead.
- `--report` (also at the end of a run) sets the cluster beside the parent run's: mass, radius, density profile and how
  close larger particles come, in `cluster.json` too. Results hold inside the nearest larger particle. At another
  redshift (`--snapshot N`) it follows the cluster's matter back, and compares with the parent's snapshot of that time
  if it has one. `python3 python/plot/plot_zoom.py <zoom folder>` draws both profiles; `--map` adds a map of the
  cluster's density, the mean along the line of sight through the window, which PS-DTFE makes on 2048 cells a side
  (`--cells`; its option `--ps-map`, see [running.md](running.md)), and `--parent-map` the parent's own map of the same
  place (PS-DTFE on its whole box).
- `PS-DTFE` and `DTFE` read all the particle types of such a snapshot by themselves, and PS-DTFE takes the lattice sites
  in it as its Lagrangian positions. `zoom.json` has the options for a window around the cluster (`ps_dtfe`), and
  `./lamina runs grids <zoom folder>` runs PS-DTFE in that window. Without `--out` the zoom's folder is made beside its
  parent: `<parent>-zoom-halo1-4x`. Curved cells (`--ps-elements quadratic`) and `--ps-lattice-ids` need one full
  lattice and refuse a zoom.
- The tools that read a `snapdir_NNN` folder (`lamina run`, `plane`) take their unit of length and mean density from TNG's
  one-mass snapshots: give a zoom to `PS-DTFE`, `DTFE` or `lamina stack --combined FILE --mpc-unit 1` instead.

Measured on a 1.8e14 Msun cluster of a 42 Mpc/h box (64^3 particles, refined 2x) against the whole box with 128^3
particles and the same small waves: M200c is 0.996 and M500c 1.011 times the whole box's, the mass within 0.2 to 5 Mpc/h of
the centre agrees to 1.4%, and the centre lies 0.012 Mpc/h away. The nearest larger particle is at 5.3 R200c. The zoom
has 0.44 million particles, the whole box 2.1 million, and takes a seventh of its time. The cluster of
the 64^3 parent run itself has 0.958 times the whole box's M200c.

A massive one: the heaviest cluster of a 200 Mpc/h box (128^3 particles of 4.8e11 Msun, `--code pm`), refined 4x, has 1.21
million particles of 7.5e9 Msun in the region and 2.2 million larger ones:

| Cluster at z = 0 | M200c [Msun] | M500c [Msun] | particles inside R200c |
| --- | --- | --- | --- |
| the parent, `--code pm` | 1.56e15 | 0.82e15 | 3225 |
| the parent with `--code tree` | 1.73e15 | 1.14e15 | 3580 |
| `lamina zoom --refine 4` | 1.81e15 | 1.09e15 | 239,682 |

R200c is 2.57 Mpc, the centre lies 0.22 Mpc from the parent's, and the nearest larger particle is at 4.1 R200c.

On a Mac (M1 Max, 64 GB) the heaviest cluster of a 624^3 run (205 Mpc/h), refined 2x, is 7 times faster with the GPU
than without ([Measured runs](#measured-runs)): 11.6 million particles of 5.6e8 Msun in the region and 4.9 million
larger ones, 10,400 substeps. The two runs' M200c (1.53e15 Msun, 2.7 million particles) agree to 0.1%, their M500c to
0.2%.

- Clusters come out lighter in a `--code pm` run than in the zoom, whose centre is not softened by a mesh: the list is
  right for choosing a cluster, and the zoom gives its mass.
- PS-DTFE triangulates the exact lattice of a zoom about 3 times slower than displaced particles; the tessellation cache
  keeps it for the next grid.

## Slice stacks

`./lamina stack` makes many slices along an axis: `--slices` planes of `--nu` pixels across the box (or a `--range` and
`--window` of it), with the TNG runs' `--ps-vertex-mass`, initial positions and `--padding 50`. It writes float32 stacks
(`density`, `streams`, `caustic` by default; `velocity`, `dispTrace`, `velDiv` on request) to a folder beside the snapshot
and marks each slice in `done.u8` once it is on the disk, so a stopped run continues where it was; it refuses to when
another snapshot or other initial positions are at their paths by then. `--estimate` prints the points, disk and memory first; `--max-slices 3` times a few
slices and prints the time left. `dtfelib.pointstack.PointStack` reads a stack (slices, the plane across them,
thick-slab means) and `python/plot/plot_pointeval_stack.py` draws them or a fly-through movie. A finished stack with a
density gets its void catalogue at the end (`voids_gatenone.h5` in the stack folder, `./lamina voids`; `--no-voids`
skips it).

There are two methods; without `--method` a stack goes on with its own, and a new one is exact. `--method point` takes
the fields at the pixel centres, as the pipeline's hi-res slice, one request per slice to the query server (the composite
server with its tessellation cache and compact copies), into `<snapdir>/pointeval_stack_<axis><nu>x<slices>/`.

`--method exact` stores each pixel's exact cell average (the Exact deposit of the `_a` grids over a virtual
`nu x nv x slices` grid, so the slabs tile the volume), into `<snapdir>/exact_stack_<axis><nu>x<slices>/`. All fields
come from one PS-DTFE run (`--ps-stack`) that sweeps the box along the axis: it holds 32 to 96 planes in memory,
tessellates each partition when the sweep reaches it, cuts every tetrahedron once and writes a plane as soon as nothing
that still comes can reach it, tens of times faster than the window runs below. The slices equal a full exact grid's to float
rounding (densities a few parts in 1e7 at most, the dispersion's root 4e-6 of its rms), the counts and classes are its own.
Where the memory is too small for the particles too they go to the disk (`--particle-store` of PS-DTFE), and where it cannot
hold 32 planes the sweep makes some rows of all slices at a time, in up to 64 passes, with the same bytes; each thread needs
memory of its own, and the run takes as many as finish first. The log says so, a line tells of each pass with the time left
(the slices are whole only in the last one), and a stopped stack keeps the rows of the passes that are done
(`rows.begun` in its folder says which). A sweep neither reads nor writes the tessellation folder, so Explore's
first exact zoom afterwards builds it.

A `--partition` or a `--slices-per-run` of your own, and `--window-runs` (or `LAMINA_STACK_SWEEP=0`)
take PS-DTFE runs of a few slices each instead, with `--grid-window` over the tessellation cache, skipping the
partitions that never reach them; so does a stack that even 64 passes do not fit into the memory. Every window equals the full
exact grid's cells. By default a run takes as many slices as fit in 45% of the memory (and 75% of what is free at the
start, and `LAMINA_MEM_BUDGET_GB`; at most 128): each partition then loads once for all of them, and the stack stores
one run's slices while the next run computes. The slices per run change no streams or caustic pixel and almost no
density pixel (a 256^3-particle test: 5 of 1.07 billion one float32 step apart between 8 and 44 slices per run). `--grid
N` (512, 1024, 2048, 4096 or any size) sets the pixels and the slices of an `N^3` grid of the box at once. The field is
exact to the output's rounding. Explore shows a stack like a grid, along any axis. A plane across the stack's own axis
reads one value of every row of every slice; `./lamina columns <stack folder>` writes each field's column copy once
(`<file>.cols`, as big as the field) so those planes are one contiguous read.

```bash
LAMINA_SIM=TNG100-3-Dark ./lamina stack --snap 99 --nu 4096 --slices 1024
LAMINA_SIM=TNG100-3-Dark ./lamina stack --snap 99 --grid 2048
LAMINA_SIM=TNG100-3-Dark ./lamina stack --snap 99 --method point --nu 4096 --slices 512
python3 python/plot/plot_pointeval_stack.py '<data folder>/TNG100/TNG100-3-Dark/snapdir_099/pointeval_stack_z4096x512' --slice 255
./lamina columns '<data folder>/TNG100/TNG100-3-Dark/snapdir_099/exact_stack_z4096x1024'
```
