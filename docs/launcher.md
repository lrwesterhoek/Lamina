# The app, Explore and the analysis

## The app

The app (`./lamina-app`, Qt 6) is a window for what the drivers and the programs do from a terminal:

```bash
scripts/gui.sh                    # builds ./lamina and ./lamina-app first when they are missing
scripts/install_gui_app.sh        # Lamina in Applications and on the Desktop (Linux: a .desktop entry)
```

On macOS the installed Lamina asks once for Full Disk Access (iCloud Drive and external drives are protected) and runs
the app inside its own bundle, `~/Library/Application Support/Lamina/Lamina.app`, refreshed from `./lamina-app`
after each rebuild (`--standalone` copies Qt and every library it loads into it instead, through macdeployqt and `scripts/bundle_fixup.py`, so it runs without Homebrew).

It downloads and merges TNG data, runs either program on a TNG snapshot or on any snapshot file, runs the pipeline
and the plot scripts, and shows the grids as maps and in 3D with the voids of the analysis catalogue. Its first
start asks for the data folder, builds the programs if needed and offers a demo run. Each run tab asks for the
Quality (Exact or Fast), under PS-DTFE's Exact on a GPU build the Exact deposit (Speed: the CPU and the GPU together;
Accuracy: the CPU alone), the Grid (a button per usual size, 512 to 4096, or any size) and the Machine use (Gentle,
Balanced or Performance) and shows the commands its choices stand for, which it can export as a bash script or a
SLURM job. The Grids tab's *Output* writes the run scripts' *Grid files* or a *Slice stack*: the same grid's *Exact cell
averages* a few slices at a time (`./lamina stack --method exact --grid N` into `<snapdir>/exact_stack_z<N>x<N>/`), or
its *Point values* at the pixel centres from the snapshot's tessellation (`--method point`, into
`<snapdir>/pointeval_stack_z<N>x<N>/`), so a 4096^3 field needs a few GB of memory, with its own fields (density, stream
count and caustics by default), after a check of the free disk. A stopped stack continues where it was, a tick adds its
column copy, and the bar shows the slices written and the ETA. Explore lists a snapshot's stacks under *Hi-res slice*
and shows them like a grid, along any axis ([tng.md](tng.md#slice-stacks)).

## The analysis

`python/analyze.py` runs the core analysis of one simulation on its grids: `check` (which snapshots have grids),
`compute` (caches the smoothed density, Hessian and void catalogue), `plot` (the core figures), `all` (the default),
`export` (the void catalogues as CSV and HDF5) and `voids` (the void scripts). The figure scripts in `python/plot/`
share one parser (`--sim`, `--snap`, `--estimator auto|ps|dtfe`, `--prefix`, `--smooth`); each one's `--help` lists
its options.

```bash
LAMINA_SIM=TNG100-3-Dark python3 python/analyze.py all
```

## dtfelib

`dtfelib` is the package every script reads the grids through:

```python
from dtfelib import FieldSet

fs = FieldSet("/path/to/data/TNG100/TNG100-3-Dark/snapdir_099")   # the estimator found from the files
rho = fs.density(units="mean")                  # rho/rho_bar for both estimators
v = fs.load("velocity")                         # (N, N, N, 3) in km/s
div = fs.load("divergence", mean_field=True)    # div<v> for both estimators
```

## Mean-field grids

A phase-space output's mean-field divergence and shear are computed from its velocity grid, in Explore one plane at
a time (at 1024^3 every plane is a pass over the 12.9 GB velocity grid). `./lamina meanfield` writes
them once for the whole grid beside the velocity (`<prefix>.a_velDivMean`, `<prefix>.a_velShearMean` and the stamp
`<prefix>.meanfield.json`); Explore and `FieldSet` then read them as grids, until the velocity grid is written again.
A 1024^3 output takes about 17 GB of memory while they are written, 26 GB of disk beside it, and for a while 22 GB in
the temporary folder (`--stage-dir`), where the shear's components wait.

```bash
./lamina meanfield /path/to/data/TNG100/TNG100-3-Dark/snapdir_099/ps_output1024
```

## Explore's zoom and the streams at a point

A drag on the map (or on a figure-grid panel's square) offers one choice: *Magnify* (the picture, instant), *Point
values* (the fields at every point of the region, from the output's tessellation) or *Exact cell averages* (the program
run again on the region). The *Source* group at the top of the *Zoom* tab names the output's snapshot and initial
conditions (*Snapshot…* and *ICs…* when the launcher cannot find them) and the tessellation folder, and says what is
there: "Tessellation: ready, 14 GB", built in part, or not built. *Build tessellation* builds a big snapshot's
tessellation once, as partitions on disk with a flat copy of each that loads in seconds (PS-DTFE's `--flat-mesh`); a
click on the map (the streams at that point) and point values then load it by themselves, as they do a small
snapshot's, which is made in memory. *Unload* gives its memory back.

## Explore and the coarse copies

Explore opens a 3D output on an x-plane, which is one block of each grid file. A z-plane is a pass over the whole file
(about 22 s for a 1024^3 shear grid on an external disk), so once a map is shown Explore loads its grid whole in the
background (the file memory-mapped and read ahead where it fits the `LAMINA_GUI_CUBE_GB` cache, else the map's
component for every cell; `LAMINA_NO_MMAP=1` reads a private copy instead), said by a small 'y and z planes
loading… n%' beside the slice's place; a y- or z-plane asked for meanwhile waits for that load
rather than reading the file again. Until then Explore shows the plane from a coarse copy of the grid, marked as a
preview, and the 3D view averages a coarse copy wherever that gives the same cells.
`./lamina coarse` writes the copies: every grid at 512^3 and 256^3 in `<snapdir>/coarse512/` and
`<snapdir>/coarse256/` (block means, exact for the cell averages a run writes; a bitwise OR for the bitmasks and
flags; the most common class for the web classes; for the velocity dispersion the mass-weighted dispersion of the
block, its cells' own dispersion plus the spread of their mean velocities), with a stamp that vouches for them only while the full grids are
unchanged. `run_ps_dtfe.sh` runs it after each run of 512^3 or more (`COARSE_GRIDS=0`: not); for older outputs:

```bash
./lamina coarse /path/to/data/TNG100/TNG100-3-Dark/snapdir_099/ps_output1024
```

## Flow lines

Explore's *Flow lines* row (under *Compare with*) draws where the matter on the map streams, from the velocity
grids: *streamlines* of the in-plane velocity at the snapshot shown; *path lines*, the trajectories of the matter on
the slice to or from another redshift of the simulation, carried in 3D through the velocity of every snapshot in
between and drawn projected on the slice (faint at the earlier end, an arrow at the later); and *streaklines*, the
matter released from fixed points of the slice (dots) between the two redshifts, as it lies at the later one. Comoving
positions move with dx/da = v / (a² H(a)), that rate interpolated linearly in a between the snapshots and trilinearly
in space (`src/analysis/explore_flow.cc`; on a Zel'dovich flow the path lines follow the exact trajectories from z = 3 to 0 to
about 6% of the distance moved). The velocity is read block-averaged to at most 256³ cells, from the 256³ coarse copy
where there is one; a larger grid without one is a pass over its velocity file once, then kept in
lamina's cache, `$LAMINA_CACHE_DIR/flow` (else `~/Library/Caches/lamina/flow`, `~/.cache/lamina/flow` on Linux). *Save image* draws the lines with the arrows.

*Particle paths* draw the simulation's own dark-matter particles instead of the mean flow: those within half a grid
cell of the slice (inside the window) at the snapshot shown, up to count² of them picked by a hash of their ID, found
by ID in every snapshot file (`combined_NNN.hdf5`, `PartType1`) between it and the other redshift, and drawn through
their positions and velocities there as cubic curves in a (dx/da = v / (a² H), the files' velocity times √a). Where
they part from the path lines, the mean flow smooths over shell crossing. Both ends need a particle file; each file's
IDs are read once per draw, in chunks of 4 million.

## Variables

| variable | meaning | default |
|---|---|---|
| `LAMINA_FIGURES_ROOT` | where every figure goes | `python/figures` |
| `LAMINA_ANALYSIS_CACHE` | the analysis cache's folder | the recorded folder, else `python/cache` |
| `LAMINA_SMOOTH_MPC` | the void smoothing in Mpc | 10 cells |
| `LAMINA_VOID_GATE` | `none` drops the cut's largest-axis clause from the void samples | `ellipsoid` |
| `LAMINA_PY_RAM_GB`, `LAMINA_PY_LOAD_FRAC` | the RAM `FieldSet.load` sees; the share one grid may take before it is memory-mapped | detected, 0.5 |
| `LAMINA_FATE_CHUNK` | the particles per read of `lamina fate --chunk` in `plot_void_fate.py` and `plot_void_tracking.py --link particles` | 8000000 |
| `LAMINA_BIN_DIR` | the folder holding the programs, for `Estimator` | the repository root, then `PATH` |
| `LAMINA_GUI_CUBE_GB` | the memory in GB Explore keeps whole grids in | a quarter of the memory, 1.5 GB to 16 GiB |
