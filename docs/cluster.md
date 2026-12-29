# Running on a Slurm cluster

Lamina's programs run on a Linux cluster as they do on a desktop: `./PS-DTFE`, `./DTFE` and `./lamina` take the CPUs
and memory a batch job gives them, and `lamina dmo`, which makes dark-matter-only (DMO) runs, starts Gadget-4 on the
job's MPI tasks. This page covers the setup (with EESSI, which Snellius and Hábrók both offer), the job scripts in
`scripts/cluster/`, and what changes inside a job. The app is not needed there: build and run from a shell, and copy the
grids back (or export a job from the app, [below](#jobs-from-the-app)).

## Clusters

| | Snellius (SURF) | Hábrók (Groningen) |
| --- | --- | --- |
| Access | Dutch universities: through the institute's SURF contract, or an NWO Small Compute grant | RUG staff and students |
| A CPU node | genoa: 192 cores, 384 GB | regular: 128 cores (2x EPYC 7763), 512 GB |
| Longest job | 5 days | 10 days (regular), 5 (parallel) |
| Scratch | `/scratch-shared`, files older than 2 weeks removed | `/scratch/$USER`, 250 GB, limits on the file count |
| Software | EESSI (`module load EESSI/...`), and SURF's own modules | EESSI by default, the older local stack with `module load 2023.01` |

Snellius counts use in SBU (one core for an hour on a CPU node; a whole-node job pays for the whole node). Check the
sites' own pages for current partitions and limits.

## Setup

On a login node, in your home or project folder:

```bash
git clone <Lamina's repository> ~/Lamina && cd ~/Lamina
scripts/cluster/build.sh fetch                 # monofonIC's and Gadget-4's sources, and CLASS for monofonIC
sbatch -p regular scripts/cluster/build.sbatch # builds ./DTFE ./PS-DTFE ./lamina and monofonIC on a compute node
```

- `scripts/cluster/env.sh` loads the compilers and libraries: EESSI (`LAMINA_EESSI`, default 2025.06) with its foss
  toolchain (`LAMINA_TOOLCHAIN`, default 2025b: GCC 14.3, Open MPI, FFTW) and the newest Boost, CGAL, GSL, HDF5, TBB,
  libdeflate, Blosc and CMake built with it. `LAMINA_MODULES="..."` loads a site's own modules instead. Every job script
  sources it, so runs use the libraries the build used.
- The Makefile finds each library through the modules' `EBROOT<NAME>` folders, and copes with the MPI-enabled HDF5
  that EESSI and EasyBuild stacks ship (it adds MPI's headers; Lamina itself uses no MPI).
- The programs are compiled for the CPU they are built on (`-march=native`; monofonIC always does this), so build on
  a node of the partition you will run on: `build.sbatch` does. `LAMINA_ARCH_FLAGS=-march=x86-64-v3` builds Lamina's
  programs for any recent x86 CPU instead.
- `LAMINA_TOOLS` (default `~/lamina-tools`) holds monofonIC and Gadget-4's sources and `bin/monofonIC`. Gadget-4 is
  built per run (its mesh size is a compile option), by the run's job.
- `./lamina resources` prints what a job gives: CPUs, memory, MPI tasks, nodes and time left, and where each comes from.

## DMO runs

```bash
sbatch -p regular scripts/cluster/dmo_gadget4.sbatch /scratch/$USER/dmo624 --sim TNG300 \
    --redshifts-of /scratch/$USER/TNG300/TNG300-3-Dark --snaps 0,4,17,25,33,40,50,67,99
sbatch -p regular scripts/cluster/dmo_pm.sbatch /scratch/$USER/dmo624-pm --sim TNG300 --redshifts 0
```

- `dmo_gadget4.sbatch` writes the run's settings, builds Gadget-4 for its `gadget4/Config.sh`
  (`scripts/cluster/build.sh gadget4 <Config.sh>`, the program beside it), makes the initial conditions and runs
  Gadget-4 with `srun` on the job's tasks. Shortly before the time limit Gadget-4 stops with restart files,
  `lamina dmo` exits 75 and the script submits the next job (same partition, nodes, tasks, memory and time), which
  goes on with `lamina dmo ... --continue`. `LAMINA_DMO_MAX_JOBS` (default 10) ends the chain. Edit the `#SBATCH`
  lines for your cluster: the template asks for one node, 128 tasks, 300 GB and 5 days.
- `dmo_pm.sbatch` makes the fast particle-mesh run (`--code pm`, [tng.md](tng.md#fast-dmo-runs---code-pm)): one task
  with many threads. A run that does not finish in the job's time stops with a restart file (exit 75) and the next job
  goes on from it, as with Gadget-4.
- `scripts/cluster/grids.sbatch <run> -g 1024 ...` runs PS-DTFE on each of the run's snapshots with the flags in
  `dmo.json` (curved cells), into `<run>/snapdir_NNN/` where Explore finds them
  ([tng.md](tng.md#where-runs-go)), and skips snapshots that have them (`./lamina runs grids`); with other options
  than those grids were made with it stops.

What `lamina dmo` does in a Slurm job:

- Gadget-4 gets the job's MPI tasks (`SLURM_NTASKS`, or `--ranks`) and starts with `srun` (`--launcher auto`; `mpirun`
  outside a job or without srun; `--launcher "srun --mpi=pmix"` or any command, with `{ranks}` where the count goes,
  when the site wants another way). monofonIC and the PM code take the job's CPUs as threads.
- The memory planned (the PM mesh, Gadget-4's `MaxMemSize`) is the job's on each node times its nodes (`--nodes`), not
  the node's; `--memory-gb` plans for a size given, for settings written on a login node with `--write-only`.
- Gadget-4 shares memory among at most 64 ranks: on more than one node with more than 64 ranks a node,
  `gadget4/Config.sh` gets `NUMBER_OF_MPI_LISTENERS_PER_NODE` (one listener rank per island of 64). One node needs none.
- `TimeLimitCPU` in `gadget4/param.txt` is set before each start from the job's time left (Slurm's end time or
  `squeue`), so Gadget-4 stops 2% of it (at least 20 minutes, `--time-reserve` minutes) before the end and writes
  restart files. A `--code pm` run stops in the same way, 2% of the time (at least 5 minutes) before the end.
  For Gadget-4 `--continue` resumes with the same number of ranks (kept in `gadget4/ranks`), keeps the settings
  and logs to `gadget4/run-continue-N.log`.

## Grids, stacks and the pipeline

`./PS-DTFE`, `./DTFE` and `./lamina run ps|dtfe|pipeline` need nothing special in a job: one task with many CPUs
(`--ntasks=1 --cpus-per-task=N`). Inside a batch job they run in the performance mode, take the CPUs the job gives
(the affinity mask, `SLURM_CPUS_ON_NODE` and a container's CPU quota, whichever is smallest) and size their memory to
the job's limit (`SLURM_MEM_PER_NODE` or `SLURM_MEM_PER_CPU`, and the job's cgroup), so they do not plan for the whole
node's memory and get killed. The log's run-mode line says when the job limits them ("limited: this job's 64 of 128
CPUs"). `OMP_NUM_THREADS`, when set, is kept.

Storage: a grid takes 4 bytes a cell for each component, a snapshot 12.5 (`--code pm`) or 32 bytes a particle
(Gadget-4); mind the scratch quota and its file-count limit (the tessellation caches are few, large files), and copy
results off scratch that is cleaned.

## Jobs from the app

File > *Export commands…* writes a SLURM job of the tab's run. On the cluster it runs in `LAMINA_REPO` (else the
folder it was exported from), sources `scripts/cluster/env.sh` when the cluster has modules, prints
`lamina resources`, and leaves the threads to the programs. Fix the data paths in it first (they are this computer's). It
asks 1.25 times the memory the memory check found and twice the time earlier runs point to, or 64 GB and 24 hours where
nothing is known; what you change is remembered per kind of job.

## When something goes wrong

- *Illegal instruction*: the programs were built on another CPU than the one running them. Rebuild with
  `build.sbatch` on the run's partition, or with `LAMINA_ARCH_FLAGS=-march=x86-64-v3`.
- *srun: PMI / PMIx errors* when Gadget-4 starts: pass `--launcher "srun --mpi=pmix"` (or `mpirun`) to `lamina dmo`.
- *Gadget-4: shared memory islands with more than 64 ranks*: the run spans more nodes than the settings were written
  for; write them again with the right `--nodes` and rebuild Gadget-4.
- *Gadget-4 restarts with another rank count*: `--continue` refuses it (restart files are per rank); give the job the
  same tasks.
- *no module for ...* from `env.sh`: try another `LAMINA_TOOLCHAIN`, or name the site's modules in `LAMINA_MODULES`.
