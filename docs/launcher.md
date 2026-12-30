# Lamina help

Lamina downloads simulations or makes them, computes grids from their particles, draws figures and shows the grids
as maps and in 3D. The tabs on the left follow that order. One run writes an *output*: a set of grids of one snapshot.

## Data

Choose the *Data folder* (*Settings…*) and a *Simulation* (those on the disk stand first), tick snapshots, and tick what
to *Get*: *Particles*, *TNG's own fields*, *Group catalogues*, *Merger trees*, *Initial conditions*. PS-DTFE needs the initial
conditions: they are ticked where they are missing. *Run* downloads what is missing and merges the parts.
*TNG's own fields* gets the columns behind TNG's potential, velocity dispersion and gas
([more](tng.md#tngs-own-fields)); a -Dark run has no gas, and its merged full snapshots hold the other two already.
TNG downloads need an API key ([Settings](#settings)). *Delete the chunks after the merge* saves disk space; the merged
files keep no gas, stars or double-precision positions.

*Other simulations* opens the windows for [simulations of your own](#simulations-of-your-own).

## Grids

1. *Input*: a *Simulation* and its snapshots, or your [*Own file*](#own-file). The list shows the size of the grids that
   are there (64³), grey when they are as large as *Grid* asks. *Not yet run* ticks the snapshots without this output.
2. *Start from a preset*, or keep the settings you had. *Save as preset…* keeps all of yours except the input,
   the folders, *Output prefix*, *Make everything again* and the memory settings. *Voids and folds* makes all that the
   presets of Explore and the 3D view read.
3. *Estimator and quality*: the estimator, the *Output* and its *Output prefix* (the files' name), *Quality*, *Grid*
   (cells per side) and *Machine use*.
4. *Fields*: only the ticked ones are written.
5. *Run*, or *Add to queue*.

*PS-DTFE (phase space)* follows the dark matter sheet from the initial positions: it also gives the number of streams,
the *Caustics* and the velocity dispersion of the streams. *Standard DTFE* needs the snapshot alone.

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
normal axis, position and slab. *From Explore* fills in the axis, position, thickness and window of the map that Explore
shows. A slab of one plane is a cross-section; 16 or more give a smooth projection.
*Velocity gradient* adds the divergence, shear and vorticity. *Then draw the maps* draws the *Hi-res slice maps* of
the Plots tab, *Map options…* opens their settings.

*More simulations* runs the same settings for the ticked simulations, from the top down. Drag them into another order.
*Run* there chooses between *the ticked snapshots* and *each one's own missing snapshots*, also those out of date.

*More* has *Make everything again*, *Keep a tessellation for zooms*, the fast-read copies, the extra
[mean-field grids](output-files.md#mean-field-grids), [TNG's own fields](tng.md#tngs-own-fields), the
[tables for Explore's presets](output-files.md#tables-for-explores-presets), the precision and the memory.
*Make everything again* holds for one job: it makes finished grids again and drops the progress of a stopped run.

### Own file

Choose a *File* and say what the *Snapshot* group asks: the length unit (the box size stands beside it), a periodic box
or not, and for PS-DTFE the initial positions, in the snapshot or in another file matched by particle ID. *Window*
limits the grid to a part of the box. [running.md](running.md) describes the file formats and all options.

- **Curved cells** follow the dark matter sheet between its particles with curved elements. They need *Exact* and a
  periodic box of n³ particles that started on a cubic lattice. TNG's own runs started from a glass. Lamina's
  dark-matter-only (DMO) runs of a TNG box, its 1 Gpc boxes and box sets, and the Quijote boxes started from a lattice.
- **Halo release** saves time inside halos: a tetrahedron denser than this many times the mean goes whole into the
  cell of its centre. The mass stays exact.
- **Alpha shape** is for a box that is not periodic. It leaves out the flat tetrahedra at the edge of the particles:
  those with a circumradius above this many mean particle spacings.

## Plots

Tick sets under *Maps*, *Voids*, *Halos* and *Statistics*; a click on such a heading folds it. A grey set lacks data, and
says which: it can be ticked, for instance to queue the figures after the grids they are drawn from. The options of the
chosen set stand under the list. *Shared options* hold for all ticked sets: the *Output prefix* of the grids to draw, from
the menu or typed, and the *Smoothing*, one length for the maps and one for the voids. Maps that are up to date are
skipped, unless *Redraw all* is ticked. The figures go to the Figures folder and show in the *Figures* tab.

## Explore

Choose the *Simulation*, *Redshift* and *Output*. *All runs…* lists every output, and *Open grid file…* in the … menu
opens grids from elsewhere. Explore opens on the output of last time; the menus are complete once the folders have been
searched. New outputs are listed when their job ends; the map stays. The buttons over the picture show the *Map*, a
*Nested zoom*, the *Figure grid* or *3D*.

Under *Field and slice* you choose the field, the slice axis, the slice, by its place in Mpc or its cell, and its
thickness. A thick slice shows the mean along the axis, for velocities weighted by mass; flags and classes show one plane
only. On another grid the slice stays as thick in Mpc, to whole cells. *Hi-res slice* shows a slice or stack that was made
as one; of a slab the *mean of the slab* or its *central plane*.
*Make column copy* and *Make fast-read copies* appear where slices of a large grid load slowly.

A *Preset* on one of the pages below sets the controls for one picture; *none* (in 3D *The map's field*) puts back what
was there. A grey one says what it lacks. *Missing…* beside a menu of presets lists the files that Lamina can make for the
grey ones; *Make* puts those you tick in the queue. A field that only a run writes needs the grids made again: Lamina asks
first, and the old grids stay until the new ones are done.

*Save image…* saves the map as you see it; *Save options…* sets the look. *Margins*: *None* leaves the map alone, as wide
as you type. A map with voids also gets a table of them.

### Display

Colours, the range (*whole cube*, *this slice*, *this zoom* on a zoomed map, or *fixed*) and the *Smoothing*, a Gaussian
σ in Mpc: *in 2D* of the slice, *in 3D* of the cube before the slice is taken. Classes are not smoothed, nor is a box with
unequal sides. Colours, logarithm, clipping and fixed range are kept for each field.

A map can appear before it is finished: as a *coarse preview*, or, until the range of the whole cube is known, in the *colours*
of *this slice's range*. Its title says so, the finished map follows by itself, and *Save image…* waits for it.

The velocity is drawn as arrows. Each is the mean velocity in the slice of the matter in a block of cells, with the speed as
its length and its colour. *Component* has the speed and the velocity along each axis as maps.

*Brightness from density* darkens the colours of another field where there is little matter; the small bar gives the density.

*PS derivatives* chooses between ∇⟨v⟩, the gradient of the mean velocity, and ⟨∇v⟩, the mean of the streams' own gradients
([more](output-files.md#mean-field-grids)).

The presets:

- **Caustic skeleton**: the density in greys with the skeleton's walls and filaments.
- **Expanding and collapsing**: the velocity divergence, red where the matter spreads and blue where it closes in, as bright
  as the matter is dense.
- **Density and streams**: one colour for each stream count, as bright as the matter is dense.
- **Voids**, **Basins of voids**, **Depth**, **Surroundings** and **Expansion of voids**: the density smoothed as the
  voids were found in it, in greys, with its contour lines and the voids in their own shapes, in one colour or shaded by
  what the preset is named after. *Expansion of voids* has the arrows of that name too.
- **Flow out of voids**: streamlines inside the largest voids of the slice, each in that void's own rest frame.
- **Tides around voids**: the same density with the largest voids and the axes of tidal compression. The tides are smoothed
  twice as much as the voids. Both come from the same density, so part of the agreement is built in.

*Void* under the preset, or a click on the map, goes to one void: it stands out, the others step back. With *Flow out of
voids* the streamlines around it are drawn too. *Whole slice* shows them all again.

### Overlays

**Voids** are the minima of the density at the voids' own smoothing. Click one for its details. Under the map, *Go to its
centre* shows the slice through it and *Close up* also magnifies the map around it.

*Voids* chooses how they are drawn:

- **Own shapes**: the basin around each centre, out to where the smoothed contrast is half its centre's. A shallow basin
  that is no void of its own counts to the void behind its lowest wall.
- **Whole basins**: the same from wall to wall.
- **Ellipsoids**: the axis ratios come from the curvature of the density at the minimum, the volume is that of the own
  shape.

*Void arrows* draws the axes of the ellipsoid (*shape*), whose lengths go as 1/√λ of that curvature, or how the void's
matter moves along the axes of its mean velocity gradient, seen from the void (*expansion*): outwards where it empties,
inwards where it is squeezed. *Void shading* colours the voids by their depth, their size, the density of their lowest
wall over that of the centre, the mean contrast within three radii (*surroundings*), the shortest axis over the longest
(*roundness*) or the mean velocity divergence (*expansion*).

The voids follow the contours of the density they were found in; *Show the smoothed density* puts it on the map.

A void's details, and the tables, have these sizes:

- **R** is the radius of the sphere with the volume of its own shape.
- **R_v** is the first radius where the mean density on a sphere around the minimum is back at the cosmic mean.
- **The δ = −0.8 radius** is where the mean density inside the sphere, unsmoothed or smoothed, rises through a fifth of the
  cosmic mean.
- **R_ell** is the radius of the sphere with the volume of the fitted ellipsoid, which ends where a curve of its shape has
  risen to half the minimum's depth.
- **R_eff** is R_ell in the void catalogue, which has it only for ellipsoids that the grid resolves and that are not too
  long.

**Dotted circles** on a map of the streams are the largest ball in each single-stream region.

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
- **Particle paths** are those of the simulation's own particles, taken within half a cell of the slice.

*Flow colour* is white, or shows the velocity across the slice or the distance from it, the speed, the direction or the
redshift. *Flow spread* draws more lines where there is more matter (*by mass*), or as many everywhere (*uniform*).
*Velocity frame*: with *chosen void* the void's own motion, the mean within half its radius, is taken off the velocity of the
streamlines and arrows. With *each void* they are drawn only inside the voids shown, each in its own frame.

**Caustic skeleton** draws the skeleton of the 3D view where the middle of the slice cuts it: walls are lines, filaments
dots. It needs the initial conditions.

**Tides** draws bars along the axis in which the tidal field compresses most: across a wall, towards a void outside it,
around a halo. A stronger tide has a longer and darker bar; a short dark one points out of the slice. The key's bar has
the map's scale: its number is the largest eigenvalue of ∂ᵢ∂ⱼφ without its trace, where ∇²φ = δ.

**Arrows** are those of the vector field shown, over any other field those of the velocity.

### Compare

*Compare with* shows the difference or the ratio with another output of the same box. Outputs that hold different derivatives
of the velocity are compared in ∇⟨v⟩; where one has no ∇⟨v⟩, the title says which each side is.

The panels of the *Figure grid* show fields, redshifts or outputs side by side, each the part of the slice the map was
zoomed to. Another field, redshift or output chosen above goes to the panels that showed the map's last one. *Colour range*
gives panels of one field and component the same colours (*per field*) or each its own (*per panel*). While panels are
read, the grid shows the ones that are there, and in place of the others their last picture or a *coarse* one.

The presets fill the grid with one page:

- **Void through time**: the density around one void at redshifts spread over its run, each panel centred on where the
  void is then, smoothed alike, with the void's own shape there. After it is *merged* or *collapsed*, the panel follows the
  void's own matter.
- **One void, six fields**: density, stream count, velocity in the void's own rest frame, divergence, shear and vorticity.
  At one redshift the colours mean the same for every void; only those of the velocity grow with its radius. Those of the
  divergence end at that of a void without matter.
- **One void from three sides**: cut across x, y and z, in the smoothed density and under it in the full one.
- **Largest voids**: each about its own centre, on one scale and in the same colours.
- **Voids at four smoothings**: the slice smoothed as much as the voids, and 1.5, 2 and 3 times as much, each with the voids
  found in it.
- **Smoothed and full density**: the density the voids were found in beside the full one, of the slice or of one void.
- **Cosmic web definitions**: the density beside its voids, walls, filaments and nodes by three definitions. The *caustic
  class* counts the axes along which the matter there has collapsed, the *fold class* those along which it has crossed
  other matter, and the *NEXUS+ class* goes by the shape of the density, so by its smoothing lengths and thresholds
  ([more](running.md#node-filament-wall-or-void-from-the-density-nexus)). Each title gives the share of the box that is
  void.
- **Cosmologies at equal growth**: the output beside one from the same initial conditions with another cosmology, at
  the redshift where the matter has had as much linear growth. The third column shows the ratio of the smoothed
  densities, and what has folded (two streams or more) in one of the two only.

Those about one void show the one chosen under *Void* or on the map, else a large one. Their axes give the distance from its centre
in comoving Mpc.

### Zoom

Draw a rectangle on the map. The kind of zoom says what fills it:

- **Magnify** enlarges the picture.
- **Point values** computes the fields at the pixels, from the tessellation. A large zoom shows a coarse preview first.
- **Exact cell averages** runs the program again on the rectangle, with *per side* cells.

*Evaluate* computes the part of the map on screen. The steps over the map lead back to a zoom, with its values, until you
zoom elsewhere. On another slice, point values are computed again and an exact zoom is only magnified. A click on the
map shows the streams at that point.

In a *Nested zoom* each panel shows a square of the one before: at first the parts you zoomed on the map. Draw a square on
a panel to move it; *Evaluate* computes all of them.

Point values and streams need the snapshot's *Tessellation*. A small one is made at once; a large one is built once, with
the button here or under the map, and kept in the Tessellation folder. *Keep a tessellation for zooms* on the Grids tab
builds it with the run. For an output of curved cells, point values and streams come from Delaunay cells.

The presets set the zoom and the map:

- **Lowest wall between voids**: the slice through the lowest point of a wall (the cross), with the centres of the voids
  at its two sides (the dots) and their basins. The title compares the smoothed density there with that at the centre of
  the void whose lowest way to a deeper one it is. *Next* goes to a higher wall. Left out are walls that do not stand out
  from the particles' noise, and voids that no one slice shows together, as those across the box's edge.
- **Into the lowest wall**: a nested zoom from that slice to the wall and to its lowest point.
- **One void up close**: the full density around a void, its own shape over it.
- **Into a void**: a nested zoom from the whole slice to a void and to its middle.
- **Into a cluster** and **Streams in a cluster**: nested zooms into one of the heaviest clusters, which *Cluster*
  chooses, in the density and in the stream count.
- **Wall in phase space**: the stream count around a wall of the chosen void, else of the largest. Under it, along the
  dashed line, the velocity of every stream in the void's own rest frame, in the colour of its density. Grey marks three
  streams or more. Drag the line to move it.
- **Box, void, wall, fold**: a nested zoom from the whole slice to the chosen void, else to a large one, to the largest wall
  inside it by the stream count, and to the densest place at that wall's edge. The void has its own shape. *Evaluate*
  gives the point values. A click on the box or the void chooses the void there.

### 3D

The box is drawn as a *volume* or as *planes*. *Opacity*, *Range* and *Shading* set the look, *Detail* the
number of cells. *Void* goes to one void, *Whole box* back.

A field that takes long to read is shown first from a coarse copy, as a *coarse preview*, and a preset first without its
surfaces, lines or halos. Such a picture cannot be saved; the whole one follows by itself.

Below the low end of the *Range* the volume is transparent. Type its ends to give two redshifts the same: a number may lie
outside the values there are, the slider then stays at its end. The grey line gives the share of the volume above the
low end, and how many grid cells each cell of the volume averages. A saved picture names the simulation and the redshift.

The presets show one thing instead of the map's field. The menu under *Preset* chooses one void or cluster, as does a double click
on one in *Folds in voids*, *Flow out of voids* and *Flow into clusters*:

- **Caustic skeleton**: the walls (red) and filaments (blue and green), found in the smoothed initial density and moved
  with the particles to this snapshot.
- **Walls, filaments, nodes**: the matter that has collapsed along one, two or three directions.
- **Multi-stream web**: the number of streams.
- **Voids**: the surfaces where the smoothed density is a fifth of the mean.
- **Separate voids**: each in its own shape, neighbours in other colours. One void is shown between its neighbours.
- **Depth**, **Surroundings** and **Expansion of voids**: the same shapes, coloured by the contrast at the centre, by the
  mean contrast within three radii, or by the mean velocity divergence, with arrows along the axes in which the void's
  matter moves.
- **Folds in voids**: the streams inside the largest voids.
- **Halos**: the heaviest, coloured by their mass.
- **Flow out of voids**: lines along the velocity from the largest voids, each in its own rest frame. One void is shown with
  its skeleton and halos too.
- **Flow into clusters**: lines along the velocity towards the heaviest halos, each in its own rest frame, coloured by the
  infall speed (peculiar: without the Hubble flow). They end at R₂₀₀c, the clear sphere. Without a group catalogue the
  densest peaks take the halos' place.
- **Formation time of walls**: the skeleton's walls, coloured by the redshift at which their matter first folded in linear
  theory. The bright edge is folding now.
- **Fate of voids**: the deep part of every void at this redshift, coloured by what it is at the *Later* one: lives on
  (blue), merged with a larger void (amber) or collapsed (red); of very many voids the largest. It needs a later snapshot of
  the same run with a density grid, and the particles of both. At z = 0 that is a future one, which a DMO run can be
  [run on to](tng.md#past-today-and-continuing-a-run).
- **Voids inside a void**: a large void with the smaller ones inside it that stand out from the particles' noise. A
  ball marks the lowest point of each wall between them, darker the denser that is next to the void's centre. Shown is the
  chosen *Void*, else one with many inside.

## Run panel and queue

The *Checks* say what keeps a run from starting and whether it fits in the memory. A link in a check opens the place
where you solve it, and starts nothing. The line below them gives the disk space it takes and the time it may need.
*Check memory* reads the snapshot for a better estimate; *Stop* ends it.

After a job that made grids or got data, a green box leads on: *Open in Explore* or *Use on the Grids tab*. When a job
fails, a red box says why. It stays until you close it.

*Add to queue* starts the job at once when nothing runs, otherwise after the other jobs. In the *Queue* tab you order,
pause and repeat jobs. After a restart of the app, a queue that waited goes on with *Resume queue*. A job keeps the
settings and folders it was made with.

*Run* > *Dry run* writes in the *Log* what a job of the Grids tab would do, and makes nothing.
*View* > *Show commands* shows what a run will do, *Edit* > *Copy commands* copies it, and *File* > *Export commands…*
saves it as a script or a job for a [cluster](cluster.md#jobs-from-the-app).

- *Log*: what the run says, in short. *Next problem* goes to the next warning or error. *Open log* opens the whole log,
  kept beside the grids.
- *Figures*: the last run's figures, or all; during a run, those it has drawn so far. *Export…* copies the selected ones
  to a folder, as PNG, PDF or both.
- *Running now*: all runs on this computer, also those started outside the app.

## Runs

The *Runs* tab lists every output with its settings, time, memory and size. A double click or Enter opens it in Explore.
*then failed* marks an output whose later run failed: the grids are still those of the run before, unless its tooltip
says otherwise.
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

- *New simulation…*: a *DMO of a TNG box* (the same box in dark matter only, from its own seed, started on a lattice), a
  *1 Gpc box*, or a *Box set* of many boxes with different seeds, *Also without dark energy* if wanted. *Particle mesh*
  is the faster code; *Tree* resolves the halos.
- *Zoom in on a cluster…*: *Find clusters* in a finished simulation, choose one, and run it again with more particles.
- *Quijote box…*: choose a set, a box and its snapshots, and download them with *Open on Globus*. *Memory* says what
  PS-DTFE needs for such a box. *Run* then sets them up as a simulation. See [quijote.md](quijote.md).

*Use on the Grids tab* fills the Grids tab for the finished simulation.

## Keys and mouse

On a Mac, Ctrl is Cmd.

| On the map | |
|---|---|
| Drag | Draw a rectangle to zoom |
| Click | The streams at the point, and the void around it |
| Wheel, pinch or Ctrl+scroll | Magnify what the pointer is on |
| Middle-button drag, or two-finger scroll | Move the magnified map |
| Double click | One step back |
| Left, Right | Previous and next slice (with Shift: ten slices) |
| Up, Down | Previous and next field |
| Ctrl+=, Ctrl+- | Zoom in and out |
| Ctrl+Shift+O | Whole slice |
| Ctrl+[, Ctrl+] | One zoom step back and forward |
| Ctrl+1 to Ctrl+4 | Map, nested zoom, figure grid, 3D |
| Ctrl+G | Figure grid, and back to the map |
| Ctrl+S | Save image… |

| In 3D | |
|---|---|
| Drag | Turn |
| Two-finger scroll, or right-button, middle-button or Shift drag | Move |
| Wheel, pinch or Ctrl+scroll | Zoom in on what the pointer is on |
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
