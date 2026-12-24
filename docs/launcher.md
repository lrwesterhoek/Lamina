# The app, Explore and the analysis

## The app

The app (`./lamina-app`, Qt 6) is a window for what the drivers and the programs do from a terminal:

```bash
scripts/gui.sh                    # builds ./lamina and ./lamina-app first when they are missing
scripts/install_gui_app.sh        # Lamina in Applications and on the Desktop (Linux: a .desktop entry)
```

On macOS the installed Lamina asks once for Full Disk Access (iCloud Drive and external drives are protected) and runs
the app inside its own bundle, `~/Library/Application Support/Lamina/Lamina.app`, refreshed from `./lamina-app`
after each rebuild only (a stamp beside the bundle, `Lamina.app.from`, names the build it holds, so a launch with
nothing rebuilt copies and signs nothing; `--standalone` copies Qt and every library it loads into it instead, through macdeployqt and `scripts/bundle_fixup.py`, so it runs without Homebrew).

The panel on the left has one width for every tab: drag its edge and all of them follow, and the next start keeps it
(it stops where a control would be cut off; long rows go on on a next line). It starts narrow, and the window as tall
as the screen allows, so Explore's map gets the most room.

It downloads and merges TNG data, runs either program on a TNG snapshot or on any snapshot file, runs the pipeline
and the plot scripts, and shows the grids as maps and in 3D with the voids of the analysis catalogue. Its first
start asks for the data folder, builds the programs if needed and offers a demo run. Each run tab asks for the
Quality (Exact or Fast), under PS-DTFE's Exact on a GPU build the Exact deposit (Speed: the CPU and the GPU together;
Accuracy: the CPU alone), the Grid (a button per usual size, 512 to 4096, or any size) and the Machine use (Gentle,
Balanced or Performance) and shows the commands its choices stand for, which it can export as a bash script or a
SLURM job ([cluster.md](cluster.md#jobs-from-the-app)). The Grids tab's *Output* writes the run scripts' *Grid files* or a *Slice stack*: the same grid's *Exact cell
averages* slice by slice (`./lamina stack --method exact --grid N` into `<snapdir>/exact_stack_z<N>x<N>/`), or
its *Point values* at the pixel centres from the snapshot's tessellation (`--method point`, into
`<snapdir>/pointeval_stack_z<N>x<N>/`), so a 4096^3 field needs a few GB of memory, with its own fields (density, stream
count and caustics by default), after a check of the free disk. A stopped stack continues where it was, a tick adds its
column copy, and the bar shows the slices written and the ETA. Explore lists a snapshot's stacks under *Hi-res slice*
and shows them like a grid, along any axis ([tng.md](tng.md#slice-stacks)).

On a snapshot file of your own, the Grids tab's PS-DTFE options hold the newer methods ([running.md](running.md)):
*Cells* (Delaunay, the default; *curved cells on the particle lattice*, `--ps-elements quadratic`; or straight lattice
cells, `lattice-linear`) with its sub-cubes per spacing (`--ps-subdivide`), *Lattice sites* (from the initial
positions, from the particle IDs, `--ps-lattice-ids`, or from the IDs with the tiling found, `--ps-lattice-tiles
auto`), *Per-stream values* with the most streams a cell keeps (`--ps-cell-streams K`) and *Thicken flat tetrahedra*
(`--ps-flat-tets`). The checks say before a run what the binary would refuse (curved cells need a periodic n^3
lattice and Exact, and write the density, velocity, its gradient (divergence, shear, vorticity), dispersion and
caustics, in a window too, but no sample points; per-stream values need Exact, the density and velocity,
and a window on a large grid), and these runs stay on the CPU. Explore then lists the per-stream maps as fields
(streams in the cell, those covering ≥5% of it, the two heaviest streams' densities, the heaviest one's share).

The *Figures* tab beside the run panel lists what the last run drew, or every figure (`LAMINA_FIGURES_ROOT`), with a
preview; a figure saved as a PNG and a PDF is one line. *Export…* saves a copy of the selected figure where you like (of
several selected ones, into one folder) and *Export all…* every figure in the list, each as its own file, into one
folder with the subfolders they came from. The box beside them says what the copies are: PNG, PDF or both. A figure
that was saved as an image only becomes a PDF page that holds the image, which the line below the buttons says. Figures
already in the folder are replaced only after a yes. The Figures menu has both exports too.

## Simulations of your own

The *Simulations* menu makes new boxes on this computer; the Data tab's *Not from TNG* row and the button beside the
Cells row open the same windows. A window stays open beside the main one and keeps what you filled in. A line at the
bottom says what is missing, or what the folder holds already: a run that is finished, one that stopped (*Run* goes on
with it, with the settings it was started with, or starts it again when nothing of it was kept yet), the settings of a run that has not started, a run that waits in the
queue or is going, here or in a terminal (it is not started a second time). The rows of the *New simulation* window
show a run's own settings while its folder is chosen, and yours again with another folder; the Zoom window's line names
the zoom that is there. *Run* starts it in the run panel, whose bar
shows how far lamina's own codes are, and for the particle-mesh code the time left; *Add to queue* puts it behind the
other jobs, with these settings. A finished run's next steps are in the window when you choose its folder, and in the
run panel until the next job starts.

- *Twin of a TNG Box…* (`./lamina twin`, [tng.md](tng.md#a-lattice-twin-for-curved-cells)): a TNG box from its own
  seed, started on a cubic lattice, which curved cells need. You choose the box, the particles, the N-body code
  (lamina's particle-mesh code by default, half an hour at 624^3 on a 64 GB Mac; its tree code, slower; or Gadget-4,
  days), the snapshots' redshifts and the folder. TNG's own initial conditions to check against are found under the
  data folder when they are there. *Needs* says the memory and the disk it takes before anything is written
  (`--plan`), and the window says whether it finds monofonIC, which makes the initial conditions. *Write the settings
  only* writes the files for a run by hand.
- *1 Gpc Box…*: a box of TNG-Cluster's size with a seed of its own, of 624^3 particles, or 910^3 for the most that 64
  GB holds.
- *Set of Boxes…* (`./lamina box-set`, [tng.md](tng.md#many-boxes-lamina-box-set)): boxes of one size with different
  seeds, and what stays on the disk of each. The window says how many boxes of a set are done; *Run* makes the rest,
  and a larger number adds boxes. A smaller choice of what to keep also deletes files of the boxes that are done, which
  the window says before you run it.
- *Zoom In on a Cluster…* (`./lamina zoom`, [tng.md](tng.md#zoom-simulations-lamina-zoom)): choose a finished twin or
  1 Gpc box and one of its most massive clusters (*Find clusters*; they are kept for the next time), and simulate it
  again with 2, 4 or 8 times the particles per axis. *Work it out* says the particles, the memory and the disk that
  takes.
- *Quijote Box…* (`./lamina quijote`, [quijote.md](quijote.md)): choose a set, a box and its snapshots; download the
  folders it names with *Open on Globus*, where you sign in and start the transfer (or *Copy as commands* for Globus'
  own program); then *Run* sets what has arrived up as a simulation in the data root.

*Use on the Grids tab* sets the tab for a finished run: a twin's or 1 Gpc box's last snapshot with curved cells and
the lattice sites from the IDs, a zoom's with a window around the cluster, a Quijote box like a TNG simulation. *Draw
its figures* makes a finished zoom's density profile and map again, for example of a zoom that ran in a terminal.

## The analysis

`python/analyze.py` runs the core analysis of one simulation on its grids: `check` (which snapshots have grids),
`compute` (caches the smoothed density, Hessian and void catalogue), `plot` (the core figures), `all` (the default),
`export` (the void catalogues as CSV and HDF5) and `voids` (the void scripts). The figure scripts in `python/plot/`
share one parser (`--sim`, `--snap`, `--estimator auto|ps|dtfe`, `--prefix`, `--smooth`); each one's `--help` lists
its options.

```bash
LAMINA_SIM=TNG100-3-Dark python3 python/analyze.py all
```

Every figure of the Plots tab shows one thing and has the look of a field plot that Explore saves: the same font, frame,
colours and size, one title line, a PNG and a PDF. `dtfelib/figures.py` is that one style. A set of figures shares its
name: `void_profiles_<...>_density.png`, `_v_r.png` and so on. `SHOW_TITLES = False` in `dtfelib/config.py` leaves the
titles out, for a paper with captions.

Three sets are about the voids' fate and their surroundings: *What becomes of the voids* (`plot_void_basins.py`: how many of a
snapshot's voids are gone later, which ones by their size and surroundings, and maps of the same slab at each time), *The
same voids in two runs* (`plot_void_pairs.py`: curved against standard cells, or another dark energy) and *Voids as
inverted halos* (`plot_anti_halos.py`). They keep `lamina`'s table beside the figures, and `--table` draws it again
without measuring.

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

An exact phase-space run takes the face gradient: it writes the mean flow's gradient, divergence, shear and vorticity
itself, from the tessellation (all four are in the default `FIELDS`), and the stream average of each stream's own
derivatives only where the *Stream-average twins* ticks of the Grids and Pipeline tabs ask (`PS_STREAM_TWINS`, none
by default; with none no stream average is deposited, which is a little faster; a twin takes its field's size again on disk).
The *Density-weighted* ticks (`PS_DENSITY_WEIGHTED`, none by default) add the velocity with each stream weighted by its
density, Σρ_s v_s / Σρ_s (Hahn, Angulo & Abel 2015; the run's own velocity weighs the streams at a point equally), and
its divergence, shear and vorticity: `.a_velRho` is the cell's momentum over its mass, the derivatives come from the
momentum and density through the cell faces. The two velocities agree in single-stream cells (up to the density's
variation inside a cell); in multi-stream regions the density-weighted one carries vorticity where each stream's own
has none. They are made by the exact deposit on the CPU only (a run on the GPU leaves them out with a note), and asking
for them runs a snapshot made without them again.
A phase-space run without the face gradient stores the stream average of each derivative; the mean field (the
derivatives of the mean velocity) is a pipeline product of its own. After each PS-DTFE run the driver writes it
(`MEAN_FIELD_GRIDS=1`, the default; the Grids and Pipeline tabs' *Write the mean-field grids* tick; docs/tng.md):
`./lamina meanfield` writes the divergence, shear, vorticity and
full gradient, each its own grid in the velocity grid's precision, beside the velocity (`<prefix>.a_velDivMean`,
`.a_velShearMean`, `.a_velVortMean`, `.a_velGradMean`, then their record in `<prefix>.manifest.json`). Explore, its 3D
view and the analysis tools read them as grids, until the velocity grid is written again; only an output without
them is still computed from the velocity, one plane at a time (at 1024^3 every plane is a pass over the 12.9 GB
velocity grid). For older runs, the Runs tab's *Write mean-field grids* queues the same job, or run it by hand (only
the fields not written yet are written; for a face-gradient run only those its `FIELDS` left out). A pipeline rerun
does not recompute a snapshot only because its grids lack the gradient and vorticity (the default `FIELDS` since 17
Dec): the Runs tab's *Write mean-field grids* (`lamina meanfield`) makes them. A 1024^3 float32 output takes about 14 GB of
memory while they are written and 77 GB of disk beside it (18 cubes).

```bash
./lamina meanfield /path/to/data/TNG100/TNG100-3-Dark/snapdir_099/ps_output1024
```

Optional fields, none written by default, come with them when asked for: the *Extra mean-field fields* ticks of the
Grids and Pipeline tabs and of *Write mean-field grids* (the pipeline's `MEAN_FIELD_EXTRA`, docs/tng.md), or
`--extra` by hand (standard DTFE outputs too; `--no-defaults` writes only these). From the velocity: the Q-criterion
(`.a_velQ`, (|Ω|² − |S|²)/2 of the gradient), the helicity v·(∇×v) (`.a_velHelicity`), both from the run's own
gradient grid where the output has one of the mean flow (standard DTFE, the face gradient), and the Helmholtz split into
the curl-free and rotational velocity (`.a_velCurlFree`, `.a_velRot`; they add up to the velocity). From the density
contrast δ: the potential φ (`.a_phi`, (km/s)², ∇²φ = 3/2 Ω_m H₀² δ / a with the snapshot's cosmology), the tidal
tensor ∂ᵢ∂ⱼ∇⁻²δ (`.a_tidal`, its trace δ), the acceleration −∇φ (`.a_accel`), the linear-theory velocity
−aHf∇∇⁻²δ (`.a_velLin`, km/s, to set beside the velocity), the density gradient ∇δ (`.a_denGrad`) and the momentum
ρ/ρ̄ v (`.a_momentum`). Asked for in a pipeline run, the last two come from the run itself where its exact deposit runs
on the CPU: the cell averages of ρ/ρ̄ v and of ∇(ρ/ρ̄) over each cell, exactly (the binaries' `momentum_a` and
`densityGradient_a`; PS-DTFE's density gradient from the streams' density on the cells' faces, so with the face
gradient), not the product of two cell averages or a spectral derivative; `lamina meanfield` keeps them as the run
wrote them and makes them from the grids where the run did not (a GPU deposit, or a snapshot that is up to date
without them: it is not run again for them). Each is one grid (1, 3 or 6 components) in the run's precision, vouched for by the same stamp
(those from the density only while the density grid is unchanged), and Explore lists each one written. All of them
add 27 cubes: 116 GB at 1024^3 float32.

```bash
./lamina meanfield --extra "potential helmholtz tidal" /path/to/data/TNG100/TNG100-3-Dark/snapdir_099/ps_output1024
```

## Every run in Explore

Explore looks through the whole data root, and through the folders runs on snapshots of your own wrote to. It lists every
run with grids, whatever its folder is called, so nothing has to be opened by hand. The *Simulation* menu has a heading
for each kind: TNG, twins, 1 Gpc boxes, cluster zooms, box sets, Quijote and other simulations, then your own snapshots
and opened files. Within a kind the runs are ordered by box, then particles, finest first; the *Output* menu has the finest
grid first.

*All runs…* below the menus (Ctrl+Shift+L, in the Explore menu) opens a table with a row for each set of grids: kind,
simulation, box, particles, redshift, snapshot, grid, method, output, size, date and folder. A click on a heading sorts
it, the line above it filters by words from any column (`twin 1024 curved`), and a double click shows that run in
Explore. New runs go beside the box they belong to: [where runs go](tng.md#where-runs-go).

## Explore's zoom and the streams at a point

A drag on the map (or on a figure-grid panel's square) offers one choice: *Magnify* (the picture, instant), *Point
values* (the fields at every point of the region, from the output's tessellation) or *Exact cell averages* (the program
run again on the region). The *Source* group at the top of the *Zoom* tab names the output's snapshot and initial
conditions (*Snapshot…* and *ICs…* when the launcher cannot find them) and the tessellation folder, and says what is
there: "Tessellation: ready, 14 GB", built in part, or not built. *Build tessellation* builds a big snapshot's
tessellation once, as partitions on disk with a flat copy of each that loads in seconds (PS-DTFE's `--flat-mesh`); a
click on the map (the streams at that point) and point values then load it by themselves, as they do a small
snapshot's, which is made in memory. *Unload* gives its memory back. A run builds it there already after each snapshot
(the Grids tab's *Keep each snapshot's tessellation for Explore's zoom*, on by default; `KEEP_TESSELLATION=0`: not),
unless it would leave less than 100 GB of that disk free: the run's log then says so and Explore builds it on its first
zoom. `./lamina explore keep-tessellation <output root>` does the same for an older output.
A drag on a *Hi-res slice* (a point-evaluated plane or a stack's) zooms the same way, on the grid slice holding
the plane: the menu goes back to that slice and the region is evaluated at the zoom's cells per side, at least the
hi-res slice's own (up to 4096).

## Explore and the coarse copies

Explore opens a 3D output on an x-plane, which is one block of each grid file. A z-plane is a pass over the whole file
(about 22 s for a 1024^3 shear grid on an external disk), so once a map is shown Explore loads its grid whole in the
background (the file memory-mapped and read ahead where it fits the `LAMINA_GUI_CUBE_GB` cache, else the map's
component for every cell; `LAMINA_NO_MMAP=1` reads a private copy instead), said by a small 'y and z planes
loading… n%' beside the slice's place; a y- or z-plane asked for meanwhile waits for that load
rather than reading the file again. Until then Explore shows the plane from a coarse copy of the grid, marked as a
preview, and the 3D view averages a coarse copy wherever that gives the same cells.

Explore also works ahead while a map is shown, in memory only and never in the way of the map asked for: the output's
other grids load one at a time while nothing else loads, each only while it fits the room left in the cache (never
pushing a kept grid out; 'velocity loading ahead… n%'); the planes either side of the one shown are made, those the
way the slices are moving first (a velocity derivative's in one pass over the velocity grid, eight at a time, and
then its value in every cell of the box, at once, so that every other slice comes from memory; the same numbers to the
rounding, `LAMINA_NO_DERIVED_CUBE=1`: never); and,
once the view has settled for a second, the whole-cube colour ranges a map may want next are found: every velocity
derivative's, the first in the same pass as the plane shown, and the field's at the smoothing a step either side. This
work pauses while a map is being made or waits for its grid to load, so the disk serves that map first. The maps of
stored grids shown lately are kept too (a sixteenth of the cache, at least 256 MB): going back to a field or a slice
seen a moment ago reads nothing again, even when its grid has left the cache for another's. The
maps and colours are the same as without (`LAMINA_NO_PRELOAD=1`, `LAMINA_NO_GRID_AHEAD=1`, `LAMINA_NO_RANGE_AHEAD=1`
turn each off).

A map in the whole cube's colours whose range is not known yet is drawn at once in colours at hand and again in its
own a moment later: after a smoothing change in the range at the nearest smoothing already found, a velocity
derivative not seen before in the plane's own colours (its range is a pass over the velocity grid, several times the
plane's). The map's title says so meanwhile ('colours: … until … is found'); `LAMINA_NO_PROVISIONAL=1` waits for the
range instead. Contour lines on a large map are first traced on at most 256 blocks a side (the detail the Python app
drew), then at the screen's detail; `LAMINA_NO_QUICK_LINES=1` traces only the second. Switching the contours on or
off keeps the map as it is and only traces or drops its lines (`LAMINA_NO_MAP_AGAIN=1` makes the map afresh).
The second drawing of a map first shown in colours at hand colours the same plane again rather than reading and
smoothing it afresh, and so do new colours, a new clip or scale and the planes made ahead before them
(`LAMINA_NO_RECOLOUR=1` makes them afresh). The figure grid keeps what its panels were made from (up to 2 GB, a 32nd of
the memory at most: the planes, their ranges, coloured tiles and contour lines), so a change of one panel makes that one
again (`LAMINA_NO_GRID_MEMO=1`: all of them). When the canvas changes its size or view, a thread strokes the contour
lines again while the ones shown are stretched (`LAMINA_NO_STROKE_THREAD=1`: on the screen's own thread). A smoothed range's 16 planes are smoothed by one 2D
FFT each when the smoothing is wider than 2.5 cells on a periodic box (the cost no longer grows with the width; the
range differs from the direct sums' at rounding level; `LAMINA_NO_RANGE_FFT=1` sums directly), and the range's
percentiles take one pass over the values. A z-plane of a large grid (over 2 GB) not held in memory whose file
is all in the file cache (a grid read a moment ago) is gathered from a mapping of the file, without waiting for the grid's load
(`LAMINA_NO_PLANE_GATHER=1` waits), with the 15 planes beside it in the same pass, so that a held arrow key finds the
next ones ready; a file not cached is still read in one pass, which a disk serves faster. A grid
with a fast-read copy (the Grids and Pipeline tabs' *Keep fast-read copies* tick, `BRICK_GRIDS`; `./lamina bricks`
for an older run) has its z-planes read off the copy instead, a few MB each (`LAMINA_NO_BRICKS=1`: never); such a
grid is then never loaded whole for its planes, except the velocity grid while fields are computed from it. A field
computed from the velocity (divergence, shear, vorticity, gradient where the run wrote no mean-field grid) loads the
velocity grid whole as its map's own load, with its progress shown ('velocity grid loading… n%'): its derivative along
the plane's normal takes every plane of the grid, and every later plane and field computed from it is then quick
(`LAMINA_NO_DERIVED_LOAD=1`: the map reads it itself, as before). On a disk measured slower than 1.5 GB/s (a USB disk;
`LAMINA_SLOW_DISK=1` or `0` decides instead) only that velocity grid is loaded ahead; the other grids are read when a
map asks for them. After a job the output's grids are loaded ahead again. What a whole-file read learnt of its disk
(how many reads side by side it serves best, 1, 2 or 4, and how fast it read) is kept between sessions in
`$LAMINA_CACHE_DIR/explore/disks-v2.tsv` (`LAMINA_NO_DISK_MEMORY=1`: neither kept nor read).

The whole-cube colour ranges found are kept between sessions as well, in `$LAMINA_CACHE_DIR/explore/ranges-v1.tsv`
with the identity (path, time, size) of the files each was read from and of the app: the next session draws a map
in its colours at once, without its 16 planes (a velocity derivative's are a pass over the velocity grid); a grid
written again has its range found afresh (`LAMINA_NO_KEPT_RANGES=1`: neither kept nor read).

When a job starts in the run panel (anything but a download), Explore lets go of its memory for it: the grids and
planes it keeps, the 3D view's volumes, the flow grids and the planes made ahead, so the run's auto-tuner budgets
from that memory; while the job runs the grid cache keeps at most 1 GB and the 3D view none, and a void-catalogue
search stops (a grids, own-snapshot, pipeline or void job; tick *Voids* again to find them). When macOS warns that
memory is short, Explore lets go of the flow grids and 3D volumes and trims its grid cache to 1 GB; at the critical
level it lets go of all of it. The map on screen stays; the status bar says how much went.

Two seconds after the view settles, with no grid loading, Explore also finds the voids (at the committed smoothing)
and then the critical points of the field shown while their ticks are off, one search at a time on a lower priority,
so that ticking them draws at once; `lamina voids` and `lamina critical` keep the results on disk as well. The
critical points hide the grid's split points unless *grid's split points* is ticked: the grid's triangulation
often makes several points of one place. A minimum or maximum within a tenth of the smoothing σ (at least 1.5
cells) of the saddle that closes its persistence pair goes with it; points within a quarter cell of one another are one spot, whose Euler sum (minima
and 2-saddles +1, 1-saddles and maxima -1) says whether anything is there, and if so one point of that sign is kept,
the one whose Hessian agrees with its kind first; then two saddles, or an extremum and a saddle, refined to within
1.5 cells of each other cancel in pairs. An extremum of persistence 0.1 or more (in the persistence cut's units:
ln(1+δ) for the density, else standard deviations) is always kept.
`lamina critical` flags the rest (`split`). The
critical points are found at the map's own smoothing (a 3D Gaussian of the Smoothing length; an unsmoothed map uses
the voids' σ), or at the voids' σ when *smoothed as* says so. Each smoothing is a search of its own (the whole grid
read and smoothed: about a minute at 1024³); while one runs the note under the critical points' rows, and the status
bar, show how far it is and about how long is left, from the `lamina critical: progress F step (s)` lines that
`lamina critical` writes to stderr; a smoothing searched before draws at once. A search
ahead starts only when no DTFE run is going and it fits the free memory with 4 GB to spare, never when it would be a
long one; `LAMINA_NO_OVERLAYS_AHEAD=1` turns it off. On macOS this work ahead (the searches, which the app starts
with `LAMINA_BACKGROUND=1`, and the app's own colour ranges and slices ahead) runs at the utility QoS class, below
the map being made and the clicks, still on the performance cores, except the colour range of the map shown, which
the map waits for; a pass ahead that a map or the shown colour range comes to wait on goes back to the app's own
class for the rest of it. `LAMINA_NO_BACKGROUND_QOS=1` leaves it all at the app's own class.

The mean-field velocity derivatives (divergence, shear, vorticity, gradient) of an output without its mean-field
grids need a pass over the whole velocity grid for each plane and colour range. Where Qt's RHI has a GPU (Metal on macOS, Vulkan on Linux, the app
on a desktop rather than the offscreen platform), those passes may run on it. Once the grid is in memory it is copied
to the GPU in the background in 128 MB slabs, when it fits the GPU's share (a quarter of the RAM on a GPU that shares
it, such as Apple's; 60% of a separate card's own memory; `LAMINA_GPU_SUMS_GB` sets it); the CPU makes the passes
meanwhile. A map's own pass then runs on the GPU when the GPU is idle (a map never waits for it), and is timed
against the CPU's; the work ahead (slices, colour ranges, several planes a pass) runs there only when the GPU is
estimated faster for that many planes (on an M1 Max a kept plane takes ~0.3-0.5 s against the CPU's ~1.1 s, but each
further plane ~0.5 s more, while the CPU's pass of several planes costs about one). Once a single plane is measured
slower on the GPU, its copy is freed and the CPU makes every pass. Quitting stops the GPU's work within a few slabs. The GPU sums in float32
with compensated sums, so a plane agrees with the CPU's to about a millionth of its largest value.
On macOS the GPU makes no sums unless `LAMINA_GPU_SUMS=auto` (the rules above) or `always` asks: on Apple silicon it
made no view faster (an M1 Max at 1024^3: Metal copies the grid on its first use, so the first map it makes takes
12-14 s against the CPU's 0.4 s). `LAMINA_GPU_SUMS=always` puts every pass on the GPU (a grid that does not fit is
then sent slab by slab in each pass), `LAMINA_GPU_SUMS=never` or `LAMINA_NO_GPU_SUMS=1` none; `LAMINA_GPU_TIMES=1` prints each pass's time and
where it ran; `lamina-app --gpu-check` compares the two.
Flow lines are drawn as one polyline per piece of line, split across the cores and kept as a picture while the lines
and the view stay; `LAMINA_PAINT_TIMES=1` prints each overlay's drawing time.

`./lamina coarse` writes the copies: every grid at 512^3 and 256^3 in `<snapdir>/coarse512/` and
`<snapdir>/coarse256/` (block means, exact for the cell averages a run writes; a bitwise OR for the bitmasks and
flags; for the velocity dispersion the mass-weighted dispersion of the
block, its cells' own dispersion plus the spread of their mean velocities), with a stamp that vouches for them only while the full grids are
unchanged. `run_ps_dtfe.sh` runs it after each run of 512^3 or more (`COARSE_GRIDS=0`: not); for older outputs:

```bash
./lamina coarse /path/to/data/TNG100/TNG100-3-Dark/snapdir_099/ps_output1024
```

`./lamina bricks` writes fast-read copies of the density and velocity grids (`BRICK_GRIDS=all`: every grid of the
output) in `<snapdir>/bricks/`: the same bytes regrouped as 32^3 bricks, so an x, y or z plane or a zoom box is a few
short reads instead of a pass over the file (a z-plane of a 1024^3 grid reads ~128 MB of the copy, where the grid file
itself takes all of its 4.3 GB). The output's manifest vouches for each copy only while its grid is unchanged. Both
drivers run it after each run of 512^3 or more (`BRICK_GRIDS=0`: not), unless the copies (~16 GB at 1024^3) would
leave less than 100 GB of the disk free (`--keep-free-gb`); for older outputs (`--all` every grid, `--read` times a read):

```bash
./lamina bricks /path/to/data/TNG100/TNG100-3-Dark/snapdir_099/ps_output1024
```

In the app, the Runs tab's *Make fast-read copies* queues both for the selected run (only the copies still missing;
the fast-read copies keep 100 GB of the disk free). Given several outputs, either command goes on past one that fails
and names it (exit 1).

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
lamina's cache, `$LAMINA_CACHE_DIR/flow` (else `~/Library/Caches/lamina/flow`, `~/.cache/lamina/flow` on Linux). That
folder stays within 5 GB (one simulation's 17-snapshot ladder at 256³ with its density): once a new grid is written,
the least recently used go first, never one used in the last 10 minutes (`LAMINA_FLOW_CACHE_GB` sets the cap, 0 none). *Save image* draws the lines with the arrows, at half their screen thickness by default (the save options' *Flow line
width*, 10-200 %), so the field stays visible, at the same share of the map in a full-resolution file as in the figure; *Name the overlays in the title* adds what is drawn over the field
('· streamlines', '· path lines z = 1.00–0.00 · void outlines').

*Flow resolution* (the row below) reads the velocity finer: 512³, 1024³ and so on up to the grid's own cells. Each
choice shows a snapshot's size (a 1024³ velocity grid is 12.9 GB). At the grid's own cells the lines read the float32
files where they lie, with no copy: the grid Explore already holds, else the file memory-mapped and read through once,
its pages the system's file cache, which macOS gives back under memory pressure (`LAMINA_NO_MMAP=1` reads a private
copy instead; the lines are the same bit for bit).
Every snapshot's fastest speed sets the steps: the first time it is found in one pass over the whole file and kept in
`flow/vmax`. From then on only the parts of the file that the lines pass are read, a small share of it (at 1024³ some
tens to hundreds of MB of the 12.9 GB for a new slice), and streamlines read only the two planes of cells about the
slice; on a z slice those lie in every row of the file, which is then read whole once unless it is in memory or has a
fast-read copy (`LAMINA_NO_BLOCK_READS=1` reads the files whole; the lines are the same bit for bit). At a resolution between
the quick one and the grid's own the averaged grids are held while every snapshot of a path line fits in a third of the
RAM; past that, path lines and streaklines hold only the two snapshots around the time being stepped and read the others
as the lines get there, so each new slice reads them again. Seeds by mass take the quick grid's density. The progress line names the snapshot being read
and the seconds so far. `LAMINA_FLOW_N` sets the quick level (tests).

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
| `LAMINA_NATIVE_FIGURES` | `0` has `python/plot/plot_explore_figure.py` draw every Explore *Save image* (maps and the figure grid); otherwise the app draws it in matplotlib's layout (the script only an SVG when the app was built without Qt SVG, or a TIFF without Qt's TIFF writer) | on |
| `LAMINA_FIGURE_FONTS` | a folder with DejaVu Sans and Serif for the app's own figures, when neither the system nor the analysis Python's matplotlib has them | |
| `LAMINA_ANALYSIS_CACHE` | the analysis cache's folder | the recorded folder, else `python/cache` |
| `LAMINA_SMOOTH_MPC` | the void smoothing in Mpc | 10 cells |
| `LAMINA_VOID_GATE` | `ellipsoid` leaves out of the void samples the largest voids, those with a semi-axis over 10 smoothing lengths or half the box (the default until 22 December 2026) | `none` |
| `LAMINA_PY_RAM_GB`, `LAMINA_PY_LOAD_FRAC` | the RAM `FieldSet.load` sees; the share one grid may take before it is memory-mapped | detected, 0.5 |
| `LAMINA_FATE_CHUNK` | the particles per read of `lamina fate --chunk` in `plot_void_fate.py` and `plot_void_tracking.py --link particles` | 8000000 |
| `LAMINA_BIN_DIR` | the folder holding the programs, for `Estimator` | the repository root, then `PATH` |
| `LAMINA_GUI_CUBE_GB` | the memory in GB Explore keeps whole grids in | half the memory, at least 1.5 GB |
| `LAMINA_FLOW_CACHE_GB` | the size cap in GB of the flow grids kept on disk (0: none) | 5 |
| `LAMINA_NO_KEPT_RANGES` | `1`: whole-cube colour ranges are neither kept between sessions nor read back | unset |
| `LAMINA_SLOW_DISK` | `1`: every disk counts as slow (only the velocity grid loaded ahead), `0`: none does | measured |
| `LAMINA_NO_PROGRAM_BUILD` | `1`: `scripts/gui.sh` does not rebuild `./PS-DTFE` and `./DTFE` when they are older than `./lamina` | unset |
| `LAMINA_NO_DISK_MEMORY` | `1`: what Explore learnt of each disk (readers side by side, read rate) is neither kept between sessions nor read | unset |
| `LAMINA_NO_VALUE_MEMORY` | `1`: snapshot header values (box size, redshift) are read from each HDF5 file on every scan instead of kept in `$LAMINA_CACHE_DIR/explore/values-v1.tsv` (keyed by the file's size and time) | unset |
| `LAMINA_NO_DERIVED_LOAD` | `1`: a field computed from the velocity does not load the velocity grid whole as its own load | unset |
