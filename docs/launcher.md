# Lamina help

Lamina downloads simulations or makes them, computes grids from their particles, draws figures and shows the grids
as maps and in 3D. The tabs on the left follow that order. One run writes an *output*: a set of grids of one snapshot.

## Data

Choose the *Data folder* (*Settings…*) and a *Simulation*, tick snapshots, and tick what to *Get*: *Particles*,
*Group catalogues*, *Merger trees*, *Initial conditions*. *Run* downloads what is missing and merges the parts.
TNG downloads need an API key ([Settings](#settings)). *Delete the chunks after the merge* saves disk space; the merged
files keep no gas, stars or double-precision positions.

*Other simulations* opens the windows for [simulations of your own](#simulations-of-your-own).

## Grids

1. *Input*: a *Simulation* and its snapshots (*Not yet run* ticks those without this output), or your
   [*Own file*](#own-file).
2. *Start from a preset*, or keep the settings you had. *Save as preset…* keeps yours.
3. *Estimator and quality*: the estimator, *Quality*, *Grid* (cells per side) and *Machine use*.
4. *Fields*: only the ticked ones are written.
5. *Run*, or *Add to queue*.

*PS-DTFE (phase space)* follows the dark matter sheet from the initial positions: it also gives the number of streams,
the caustics and the velocity dispersion of the streams. *Standard DTFE* needs the snapshot alone.

*Exact* gives each cell the average of the field over the cell. *Sampled* estimates it from points in the cell
(*Samples per cell axis*) and has noise where there are few points.
*Smooth* is for PS-DTFE in 3D with few particles. Straight tetrahedra show their edges there; Smooth lays the smoothest
sheet through the particles instead and averages that over the cells. What lies between the particles is a smooth guess.
It takes longer and more memory, less with fewer *Sites per spacing*, and has no hi-res slice, slice stack, cusps or
sample points. A simulation's Smooth grids go beside the Exact ones, under the name `ps_smooth`; an own file's take the
place of the Exact ones unless you give them another *Output prefix*
([more](running.md#the-smooth-sheet-for-runs-with-few-particles)).

*Output* > *Slice stack* writes a field slice by slice, for grids larger than the memory. A stopped stack goes on where
it was. Explore shows it under *Hi-res slice*.

*Hi-res slice* adds one sharp slice to a PS-DTFE run. Choose a slice that is there, or *New slice* and its pixels,
normal axis, position and slab. A slab of one plane is a cross-section; 16 or more give a smooth projection.
*Velocity gradient* adds the divergence, shear and vorticity. *Then draw the maps* draws the *Hi-res slice maps* of
the Plots tab.

*More simulations* runs the same settings for the ticked simulations, from the top down. Drag them into another order.

*More* has the output's name, *Start over*, *Show only, run nothing*, *Keep a tessellation for zooms*, the fast-read
copies, the extra [mean-field grids](output-files.md#mean-field-grids), the precision and the memory. *Start over* and
*Show only* hold for one job.

### Own file

Choose a *File* and say what the *Snapshot* group asks: the length unit (the box size stands beside it), a periodic box
or not, and for PS-DTFE the initial positions, in the snapshot or in another file matched by particle ID. *Window*
limits the grid to a part of the box. [running.md](running.md) describes the file formats and all options.

- **Curved cells** follow the dark matter sheet between its particles with curved elements. They need *Exact* and a
  periodic box of n³ particles that started on a cubic lattice. TNG's own runs started from a glass; a twin of a TNG
  box, a 1 Gpc box, a box set and a Quijote box started from a lattice.
- **Halo release** saves time inside halos: a tetrahedron denser than this many times the mean goes whole into the
  cell of its centre. The mass stays exact.
- **Alpha shape** is for a box that is not periodic. It leaves out the flat tetrahedra at the edge of the particles:
  those with a circumradius above this many mean particle spacings.

## Plots

Tick sets under *Maps*, *Voids*, *Halos* and *Statistics*. A grey set lacks data; its tooltip says which.
The *Smoothing* holds for all ticked sets. Maps that are up to date are skipped, unless *Redraw all* is ticked. The
figures go to the Figures folder and show in the *Figures* tab.

## Explore

Choose the *Simulation*, *Redshift* and *Output*. *All runs…* lists every output, and *Open grid file…* in the … menu
opens grids from elsewhere.

Under *Field and slice* you choose the field, the slice axis, the slice and its thickness. A thick slice shows the
mean along the axis, for velocities weighted by mass; flags and classes show one plane only. *Hi-res slice* shows a slice
or stack that was made as one.
*Make column copy* and *Make fast-read copies* appear where slices of a large grid load slowly.

*Save image…* saves the map as you see it; *Save options…* sets the look. A map with voids also gets a table of them.

### Map

Colours, the range (*whole cube*, *this slice* or *fixed*) and the *Smoothing*, a Gaussian σ in Mpc. *3D* smooths the
cube before the slice is taken, otherwise the slice is smoothed. Classes are not smoothed, nor is a box with unequal
sides. Colours, logarithm and fixed range are kept for each field.

*PS derivatives* chooses between ∇⟨v⟩, the gradient of the mean velocity, and ⟨∇v⟩, the mean of the streams' own gradients
([more](output-files.md#mean-field-grids)).

### Overlays

**Voids** are the minima of the density at the voids' own smoothing. Click one for its details.

- **R_v** is the first radius where the mean density on a sphere around the minimum is back at the cosmic mean.
- **The δ = −0.8 radius** is where the mean density inside the sphere rises through a fifth of the cosmic mean.
- **The ellipsoid** has its shape from the curvature of the density at the minimum. It ends where a curve of that shape
  has risen to half the minimum's depth.

**Critical points** are the minima, saddles and maxima of the smoothed field.

- The **persistence** of a minimum is how far its basin fills before it spills into a deeper one, and of a maximum how
  far its peak drops before it joins a higher one: in ln(1+δ) for the density, in σ for other fields.
  *Keep persistence ≥* hides the weaker ones; *Distributions…* shows where to put the limit.
- **Filled** points lie on this slice, **thin** ones within one smoothing length of it.
- They are found at the map's own *Smoothing*, or at the voids'.

**Flow lines**

- **Streamlines** follow the velocity in the slice at this snapshot.
- **Path lines** follow the matter of this slice to or from another redshift.
- **Streaklines** join the matter that left the same points at different times.
- **Particle paths** are those of the simulation's own particles.

*Flow colour* is white, or shows the velocity across the slice or the distance from it, the speed, the direction or the
redshift. *Flow spread* draws more lines where there is more matter (*by mass*), or as many everywhere (*uniform*).

### Compare

*Compare with* shows the difference or the ratio with another output of the same box. Outputs that hold different derivatives
of the velocity are compared in ∇⟨v⟩; where one has no ∇⟨v⟩, the title says which each side is. *Figure grid* shows many
fields, redshifts or outputs side by side. With *Nested zoom* each panel shows a square of the one before.

### Zoom

Draw a rectangle on the map. The kind of zoom says what fills it:

- **Magnify** enlarges the picture.
- **Point values** computes the fields at the pixels, from the tessellation.
- **Exact cell averages** runs the program again on the rectangle, with *per side* cells.

*Back* goes one step back, *Whole slice* leaves the zoom. On another slice, point values are computed again and an
exact zoom is only magnified. A click on the map shows the streams at that point.

Point values and streams need the snapshot's *Tessellation*. A small one is made at once; a large one is built once
and kept in the Tessellation folder. *Keep a tessellation for zooms* on the Grids tab builds it with the run. For an
output of curved cells, point values and streams come from Delaunay cells.

### 3D

*Show in 3D* draws the box as a *volume* or as *planes*. *Opacity*, *Range* and *Shading* set the look, *Detail* the
number of cells. Choose a *Void* for a *Close up*.

A *Preset* shows one thing instead of the map's field. A grey one says what it lacks.

- **Caustic skeleton**: the walls (red) and filaments (blue and green), found in the smoothed initial density and moved
  with the particles to this snapshot.
- **Walls, filaments, nodes**: the matter that has collapsed along one, two or three directions.
- **Multi-stream web**: the number of streams.
- **Voids**: the surfaces where the smoothed density is a fifth of the mean.
- **Folds in voids**: the streams inside the δ = −0.8 radius of the 24 largest voids.
- **Halos**: the 2500 heaviest, coloured by their mass.
- **Flow out of voids**: lines along the velocity from the 24 largest voids, each in its own rest frame.
- **Inside one void**: the chosen *Void*, else the largest, with its flow, skeleton and halos.

## Run panel and queue

The *Checks* say what keeps a run from starting and whether it fits in the memory. The line below them gives the disk
space it takes and the time it may need. *Check memory* reads the snapshot for a better estimate.

*Add to queue* starts the job at once when nothing runs, otherwise after the other jobs. In the *Queue* tab you order,
pause and repeat jobs. After a restart of the app, a queue that waited goes on with *Resume queue*. A job keeps the
settings and folders it was made with.

*View* > *Show commands* shows what a run will do; *File* > *Export commands…* saves it as a script or a job for a
[cluster](cluster.md#jobs-from-the-app).

- *Log*: what the run says.
- *Figures*: the last run's figures, or all. *Export…* copies the selected ones to a folder, as PNG, PDF or both.
- *Running now*: all runs on this computer, also those started outside the app.

## Runs

The *Runs* tab lists every output with its settings, time, memory and size. A double click opens it in Explore.
*Load settings* fills the Grids tab with its settings; *Make missing files…* writes what an older output lacks.

## Settings

*File* > *Settings…* sets:

- the folders. The *Scratch folder* holds large grids during a run instead of the memory. What is in the *Tessellation
  folder* and the *Cache folder* can be made again;
- the programs, with a button to build them;
- the TNG key: a free API key from your account on tng-project.org.

*Run the demo* makes a small test simulation, runs PS-DTFE and opens it in Explore.

## Simulations of your own

The *Simulations* menu has three windows. *Needs* gives the memory and the disk space before you run. *Run* goes on with
one that stopped.

- *New simulation…*: a *Twin of a TNG box* (the same box from its own seed, started on a lattice), a *1 Gpc box*, or a
  *Box set* of many boxes with different seeds. *Particle mesh* is the faster code; *Tree* resolves the halos.
- *Zoom in on a cluster…*: *Find clusters* in a finished simulation, choose one, and run it again with more particles.
- *Quijote box…*: choose a set, a box and its snapshots, and download them with *Open on Globus*. *Run* then sets them up
  as a simulation. See [quijote.md](quijote.md).

*Use on the Grids tab* fills the Grids tab for the finished simulation.

## Keys and mouse

On a Mac, Ctrl is Cmd.

| On the map | |
|---|---|
| Drag | Draw a rectangle to zoom |
| Click | The streams at the point, or a void's details |
| Wheel or pinch | Magnify |
| Middle-button drag, or two-finger scroll | Move the magnified map |
| Double click | Back to the whole map |
| Left, Right | Previous and next slice (with Shift: ten slices) |
| Up, Down | Previous and next field |
| Ctrl+=, Ctrl+- | Zoom in and out |
| Ctrl+Shift+O | Whole slice |
| Ctrl+G | Figure grid |
| Ctrl+S | Save image… |

| In 3D | |
|---|---|
| Drag | Turn |
| Right-button, middle-button or Shift drag | Move |
| Scroll | Zoom |
| Click, double click | Choose a void, go to it |

| Everywhere | |
|---|---|
| Ctrl+R, Ctrl+Shift+R, Ctrl+. | Run, Add to queue, Stop |
| Ctrl+Shift+M | Check memory |
| Ctrl+Shift+C, Ctrl+E | Show commands, Export commands… |
| Ctrl+Shift+L | All runs… |
| Ctrl+O | Open grid file… |
| Ctrl+F | Find in the log |
| Ctrl+, | Settings… |

## From a terminal

`scripts/gui.sh` starts the app and builds it first when needed ([building.md](building.md)). The programs, the
drivers and the figure scripts also run without it: [running.md](running.md) for a snapshot file,
[tng.md](tng.md) for simulations, [output-files.md](output-files.md) for what they write.
